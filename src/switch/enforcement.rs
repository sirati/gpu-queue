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
    if job.shutdown.is_none() && job.end_reason.is_some() {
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
