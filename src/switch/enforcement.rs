//! Single owner of shutdown policy. Callers supply a reason plus an enforcement
//! signal. Cooperative clients receive a fixed deadline; acknowledgements only
//! record progress. The same daemon engine is used in every operating mode.
use super::config::secs;
use super::daemon::{schedule_kill, Daemon};
use super::state::Job;
use crate::protocol::{now_unix, JobState, Reply, RunnerEvent, ShutdownKind, ShutdownRequest, Sig};
use std::time::Duration;

fn record(d: &Daemon, event: &str, job: &Job) {
    if let Err(e) = d.journal.record(event, job) {
        // A failed disk must not leave a noncompliant process holding the GPU.
        eprintln!(
            "gpu-queue: enforcement journal failed: {e}; {} {:?}",
            job.handle, job.end_reason
        );
    }
}

pub fn signal(d: &Daemon, job: &mut Job, sig: Sig) {
    if sig != Sig::Kill && job.is_lease() && job.shutdown.is_none() && job.end_reason.is_some() {
        if let Some(client_grace) = job.shutdown_grace_secs {
            let (grace, tail) = (secs(client_grace), secs(d.config.sigterm_to_sigkill_secs));
            let (end_state, reason) = job.end_reason.as_ref().expect("checked").clone();
            let kind = match end_state {
                JobState::Yielded => ShutdownKind::Yield,
                JobState::Cancelled => ShutdownKind::Cancel,
                _ => ShutdownKind::Limit,
            };
            let shutdown = ShutdownRequest {
                request_id: format!("{}-{}-{}", job.handle, job.runs, now_unix()),
                reason,
                deadline: now_unix() + grace.as_secs_f64(),
                permanent: matches!(end_state, JobState::Failed | JobState::Killed),
                handler_started: false,
                kind,
                checkpoint_dir: None,
            };
            job.shutdown = Some(shutdown.clone());
            // With no allocation left, CPU checkpoint cleanup does not own the GPU.
            if job.police.startup_fired {
                job.state = crate::protocol::JobState::Stopping;
                if let Some(timing) = &mut job.timing {
                    timing.stop(super::state::monotonic_ns());
                }
            }
            record(d, "shutdown_requested", job);
            schedule_kill(job, &[(grace, Sig::Term), (tail, Sig::Kill)]);
            job.shutdown_notice(shutdown);
            return;
        }
    }
    if matches!(sig, Sig::Term | Sig::Kill) {
        if let Some(request) = &mut job.shutdown {
            if !request.permanent {
                request.permanent = true;
                job.end_reason = Some((
                    crate::protocol::JobState::Killed,
                    format!("shutdown deadline exceeded: {}", request.reason),
                ));
            }
        }
        if sig == Sig::Kill {
            match &job.end_reason {
                Some((JobState::Killed, _)) => {}
                Some((_, prev_reason)) => {
                    let msg = format!("forced kill after grace: {prev_reason}");
                    job.end_reason = Some((JobState::Killed, msg));
                }
                None => {
                    job.end_reason = Some((JobState::Killed, "killed".into()));
                }
            }
        }
    }
    record(d, "signal", job);
    job.signal(sig);
    // Notifications alone cannot enforce policy against an unresponsive lease
    // client. Runner sessions already deliver signals to their own child group.
    if matches!(sig, Sig::Term | Sig::Kill) {
        job.signal = Some(sig.number());
        if let (Some(pid), Some(birth)) =
            (job.pid_host.or(Some(job.runner_pid)), job.process_started)
        {
            if let Err(error) = crate::procs::terminate_tree(pid, birth, sig.number()) {
                eprintln!("gpu-queue: signal {}: {error}", job.handle);
                schedule_kill(job, &[(Duration::from_secs(1), sig)]);
            }
        }
    }
}

/// Signals an active running job (lease or runner) to save a checkpoint to disk for an upcoming
/// host restart and exit cleanly before `grace` elapses, after which SIGTERM -> SIGKILL enforces
/// the drain deadline.
pub fn signal_restart(
    d: &Daemon,
    job: &mut Job,
    grace: Duration,
    reason: &str,
    checkpoint_dir: Option<String>,
) {
    // Give SIGTERM-only checkpoint handlers at least 30s in production while keeping fast test configs intact.
    let tail_secs = if d.config.sigterm_to_sigkill_secs >= 1.0 {
        d.config.sigterm_to_sigkill_secs.max(30.0)
    } else {
        d.config.sigterm_to_sigkill_secs
    };
    let tail = secs(tail_secs);
    let deadline = now_unix() + grace.as_secs_f64();
    job.end_reason.get_or_insert((
        JobState::Yielded,
        format!("host restart checkpoint: {reason}"),
    ));
    if job.is_lease() {
        let shutdown = ShutdownRequest {
            request_id: format!("restart-{}-{}-{}", job.handle, job.runs, now_unix()),
            reason: reason.to_string(),
            deadline,
            permanent: false,
            handler_started: false,
            kind: ShutdownKind::Restart,
            checkpoint_dir,
        };
        job.shutdown = Some(shutdown.clone());
        record(d, "restart_checkpoint_requested", job);
        schedule_kill(job, &[(grace, Sig::Term), (tail, Sig::Kill)]);
        job.shutdown_notice(shutdown);
    } else {
        record(d, "restart_checkpoint_requested", job);
        schedule_kill(job, &[(grace, Sig::Term), (tail, Sig::Kill)]);
        job.runner(RunnerEvent::PrepareRestart {
            reason: reason.to_string(),
            deadline,
            checkpoint_dir,
        });
    }
}

/// Signals an active running job (lease or runner) on an external rental that is draining
/// (e.g. `MaxRuntime` expiry or graceful `ManualStop`) so it can finish its active shard/step
/// and flush checkpoints or rsync within `grace` before `SIGKILL` and forced VM teardown.
pub fn signal_rental_drain(d: &Daemon, job: &mut Job, grace: Duration, reason: &str) {
    let grace_secs = grace
        .as_secs_f64()
        .clamp(1.0, crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS as f64);
    let kill_margin = if grace_secs >= 30.0 { 5.0 } else { 0.0 };
    let term_tail = if grace_secs < 10.0 {
        d.config
            .sigterm_to_sigkill_secs
            .min(grace_secs * 0.5)
            .max(0.0)
    } else {
        (grace_secs / 3.0).clamp(15.0, 180.0).min(grace_secs * 0.5)
    };
    let term_delay_secs = (grace_secs - term_tail - kill_margin).max(0.0);

    // Idempotent guard: if an active shutdown notice (e.g. `ShutdownKind::Restart`) or runner
    // kill schedule is already in flight, do not clobber it, overwrite `end_reason`, or reset
    // the kill timer.
    if job.shutdown.is_some() {
        if job.kill.is_none() {
            schedule_kill(
                job,
                &[
                    (Duration::from_secs_f64(term_delay_secs), Sig::Term),
                    (Duration::from_secs_f64(term_tail), Sig::Kill),
                ],
            );
        }
        return;
    }
    if !job.is_lease() && job.kill.is_some() {
        return;
    }

    job.yield_sent = true;

    if job.is_lease() {
        // Advertise the exact `SIGTERM` cutoff as `ShutdownRequest.deadline` so `term_tail`
        // serves as the post-deadline escalation window inside `grace_secs` (matching
        // `enforcement::signal` and `signal_restart`).
        let deadline = now_unix() + term_delay_secs;
        job.end_reason
            .get_or_insert((JobState::Yielded, reason.to_string()));
        let shutdown = ShutdownRequest {
            request_id: format!("rental-drain-{}-{}-{}", job.handle, job.runs, now_unix()),
            reason: reason.to_string(),
            deadline,
            permanent: false,
            handler_started: false,
            kind: ShutdownKind::Yield,
            checkpoint_dir: None,
        };
        job.shutdown = Some(shutdown.clone());
        record(d, "rental_drain_requested", job);
        schedule_kill(
            job,
            &[
                (Duration::from_secs_f64(term_delay_secs), Sig::Term),
                (Duration::from_secs_f64(term_tail), Sig::Kill),
            ],
        );
        job.shutdown_notice(shutdown);
    } else if job.spec.cooperative {
        // Leave `job.end_reason` unset during the cooperative yield window so exit 76 re-queues
        // cleanly via `finish_run` and exit 0 completes as `JobState::Done`. Reaching `SIGKILL`
        // upgrades `job.end_reason` to `JobState::Killed` in `enforcement::signal`.
        record(d, "rental_drain_requested", job);
        schedule_kill(
            job,
            &[
                (Duration::from_secs_f64(term_delay_secs), Sig::Term),
                (Duration::from_secs_f64(term_tail), Sig::Kill),
            ],
        );
        job.runner(RunnerEvent::Yield);
    } else {
        // Non-cooperative runner jobs (e.g. NInfer over ssh_control_socket without --cooperative):
        // emit Yield (writes $GPU_QUEUE_YIELD_FILE if checked), deliver SIGTERM immediately so
        // SIGTERM handlers get the full grace window to finish the active shard and flush/rsync,
        // and schedule SIGKILL right before `force=true` tears down the VM. Leave `end_reason`
        // unset so clean SIGTERM exit 0 records `Done`, uncaught SIGTERM records `Failed`, and
        // hitting `SIGKILL` upgrades to `Killed`.
        let kill_delay = Duration::from_secs_f64((grace_secs - kill_margin).max(1.0));
        record(d, "rental_drain_requested", job);
        job.runner(RunnerEvent::Yield);
        signal(d, job, Sig::Term);
        schedule_kill(job, &[(kill_delay, Sig::Kill)]);
    }
}

/// Immediately force-kills an active job when its external rental is force-released (`force=true`)
/// so local `gpu-run` / lease clients do not hang after the remote VM is terminated.
pub fn signal_rental_force_kill(d: &Daemon, job: &mut Job, reason: &str) {
    job.kill = None;
    if let Some(request) = &mut job.shutdown {
        request.permanent = true;
    }
    job.end_reason = Some((JobState::Killed, reason.to_string()));
    signal(d, job, Sig::Kill);
}

pub fn acknowledge(d: &Daemon, job: &mut Job, request_id: &str) -> Reply {
    match &mut job.shutdown {
        Some(request) if request.request_id == request_id => {
            request.handler_started = true;
            record(d, "shutdown_handler_started", job);
            Reply::ok()
        }
        _ => Reply::error("stale or unknown shutdown request"),
    }
}
