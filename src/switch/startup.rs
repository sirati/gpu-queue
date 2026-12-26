//! The grant-to-allocation deadline belongs to host enforcement. The daemon
//! supplies admitted jobs; this observer supplies process-tree VRAM evidence.
//! A grant with no allocation by its deadline breaks the GPU usage contract
//! (`super::contract`); one shutting down without an allocation gives up its
//! grant. This fast observer does not wait for the slower SM-activity sample.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::procs;
use crate::protocol::{JobState, Sig};
use crate::switch::card::{self, Heard};
use crate::switch::compute_watchdog::Thresholds;
use crate::switch::config::secs;
use crate::switch::daemon::Daemon;
use crate::switch::state::Job;

fn awaiting_allocation(job: &Job) -> bool {
    !job.is_external()
        && (job.state == JobState::Stopping
            || (job.state == JobState::Running
                && job.retention.is_none()
                && (!job.gate_waiting() || job.shutdown.is_some())
                && (job.kill.is_none() || job.shutdown.is_some())))
}

fn observed(job: &Job) -> bool {
    !job.is_external() && matches!(job.state, JobState::Running | JobState::Stopping)
}

/// Fast polling interval while any grant is awaiting initial VRAM allocation, missing VRAM, or shutting down.
const FAST_INTERVAL: Duration = Duration::from_millis(50);

fn steady_interval(d: &Daemon) -> Duration {
    secs(d.config.gpu_poll_interval_secs * 2.0)
        .clamp(Duration::from_millis(100), Duration::from_millis(500))
}

fn needs_fast_cadence(job: &Job) -> bool {
    !job.is_external()
        && (job.state == JobState::Stopping
            || (awaiting_allocation(job)
                && (!job.police.allocated
                    || job.police.startup_since.is_some()
                    || job.shutdown.is_some())))
}

pub async fn run(d: Arc<Daemon>) {
    let mut changed = d.subscribe();
    let self_pid = std::process::id();
    loop {
        changed.borrow_and_update();
        let (any_observed, any_fast) = d.with(|s| {
            let mut obs = false;
            let mut fast = false;
            for job in s.jobs() {
                if observed(job) {
                    obs = true;
                    if needs_fast_cadence(job) {
                        fast = true;
                    }
                }
            }
            (obs, fast)
        });
        if !any_observed {
            if changed.changed().await.is_err() {
                return;
            }
            continue;
        }
        let observed_at = Instant::now();
        let tick = super::state::monotonic_ns();
        let observation = d.card.compute().await;
        // Every answer is published; only a read the owner applied is acted on, and a host without a card has
        // nothing to observe. Routine `Processes` reads do not mutate `CardState`, so only wake listeners on
        // failure/loss/panic.
        let heard = d.with(|s| card::observe(&d, s, observation));
        let compute = match heard {
            Heard::Unconfigured => return,
            Heard::Read(compute) => Some(compute),
            Heard::Failed(_) | Heard::Panicked(_) | Heard::Superseded => {
                d.notify();
                None
            }
        };
        if let Some(compute) = compute {
            let gpu_pids: Vec<u32> = compute.iter().map(|(pid, _)| *pid).collect();
            let walked = if gpu_pids.is_empty() {
                Ok(std::collections::HashMap::new())
            } else {
                tokio::task::spawn_blocking(move || procs::ancestors_of(&gpu_pids)).await
            };
            if let Ok(ancestors) = walked {
                let (durable_changed, now_fast) = d.with(|s| {
                    let mut durable = false;
                    let mut fast = false;
                    for side in s.sides.values_mut() {
                        for job in side.jobs.values_mut().filter(|job| observed(job)) {
                            // A sample begun before admission cannot prove anything about this grant.
                            let Some(admitted) = job.admitted_at.filter(|at| *at <= observed_at) else {
                                if needs_fast_cadence(job) {
                                    fast = true;
                                }
                                continue;
                            };
                            let prev_state = job.state;
                            let prev_allocated = job.police.allocated;
                            let prev_startup_since = job.police.startup_since.is_some();
                            let prev_startup_fired = job.police.startup_fired;
                            let prev_violations = job.violations.len();
                            let prev_end_reason = job.end_reason.is_some();

                            let mut has_positive = false;
                            let mut has_unknown = false;
                            if let Some(root) = job.pid_host {
                                for &(pid, memory) in &compute {
                                    if procs::is_job_descendant(pid, root, self_pid, &ancestors) {
                                        match memory {
                                            Some(bytes) if bytes > 0 => has_positive = true,
                                            Some(_) => {}
                                            None => has_unknown = true,
                                        }
                                    }
                                }
                            }
                            let allocated = has_positive || has_unknown;
                            let memory_use = job.pid_host.map(|_| {
                                if has_positive {
                                    Some(true)
                                } else if has_unknown {
                                    None
                                } else {
                                    Some(false)
                                }
                            }).flatten();
                            if let Some(timing) = &mut job.timing {
                                timing.memory(tick, memory_use);
                            }
                            if job.state == JobState::Stopping {
                                if has_positive {
                                    job.end_reason = Some((
                                        JobState::Killed,
                                        "GPU allocation after the grant was revoked for shutdown"
                                            .into(),
                                    ));
                                    super::enforcement::signal(&d, job, Sig::Kill);
                                }
                            } else if awaiting_allocation(job) {
                                let limit = secs(Thresholds::of(&d.config).vram);
                                let start = admitted + Duration::from_nanos(job.gate_delay());
                                observe(&d, job, allocated, observed_at, start.min(observed_at), limit);
                            }
                            if job.state != prev_state
                                || job.police.allocated != prev_allocated
                                || job.police.startup_since.is_some() != prev_startup_since
                                || job.police.startup_fired != prev_startup_fired
                                || job.violations.len() != prev_violations
                                || job.end_reason.is_some() != prev_end_reason
                            {
                                durable = true;
                            }
                            if needs_fast_cadence(job) {
                                fast = true;
                            }
                        }
                    }
                    (durable, fast)
                });
                if durable_changed {
                    d.notify();
                    d.keep();
                }
                if any_fast || now_fast {
                    tokio::time::sleep(FAST_INTERVAL).await;
                } else {
                    let deadline = tokio::time::Instant::now() + steady_interval(&d);
                    loop {
                        tokio::select! {
                            _ = tokio::time::sleep_until(deadline) => break,
                            res = changed.changed() => {
                                if res.is_err() {
                                    return;
                                }
                                changed.borrow_and_update();
                                if d.with(|s| !s.jobs().any(observed) || s.jobs().any(needs_fast_cadence)) {
                                    break;
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }
        tokio::time::sleep(if any_fast {
            FAST_INTERVAL
        } else {
            steady_interval(&d)
        })
        .await;
    }
}

fn observe(
    d: &Daemon,
    job: &mut Job,
    allocated: bool,
    now: Instant,
    admitted: Instant,
    limit: Duration,
) {
    if allocated {
        job.police.allocated = true;
        job.police.startup_since = None;
        job.police.startup_fired = false;
        return;
    }
    let since = *job.police.startup_since.get_or_insert_with(|| {
        if job.police.allocated || job.police.used_compute {
            now
        } else {
            admitted
        }
    });
    if now.duration_since(since) >= limit {
        job.police.startup_fired = true;
        if job.shutdown.is_some() {
            job.state = JobState::Stopping;
            if let Some(timing) = &mut job.timing {
                timing.stop(super::state::monotonic_ns());
            }
            return;
        }
        super::contract::violated(d, job, crate::protocol::Rule::NoVram);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{JobSpec, Mode};
    use crate::switch::card_reader::tests::Script;
    use crate::switch::control::tests::{incarnation, reading, register, spec};
    use crate::switch::state::Side;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn steady_allocated_job_does_not_spam_durable_saves_or_card_events() {
        // Use PID 1 (always alive and outside the test binary's own process tree, which `is_job_descendant`
        // excludes just like `procs::job_tree`).
        let target_pid = 1u32;
        let target_birth = procs::started(target_pid).unwrap();

        let script = Script::new();
        script.answers(vec![(target_pid, Some(128 << 20))], Some((24 << 30, 20 << 30)));
        let (d, _dir) = reading(
            serde_json::json!({"startup_idle_secs": 5.0}),
            Some(script.driver()),
            incarnation(1),
        );
        // Open the handle once via sample() so compute() answers with the active generation.
        let initial = d.card.sample().await;
        d.observe(|s| card::observe(&d, s, initial));

        let side = Side::Host(1000);
        let id = register(&d, side, JobSpec { mode: Mode::Exclusive, ..spec(None) });
        d.update(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            job.pid_host = Some(target_pid);
            job.process_started = Some(target_birth);
            job.admitted_at = Some(Instant::now() - Duration::from_secs(1));
        });

        let (mut kept, _) = d.unsaved();
        let mut card_rx = d.subscribe_card();
        kept.borrow_and_update();
        card_rx.borrow_and_update();

        let task = tokio::spawn(run(d.clone()));
        // Initial observation marks job allocated -> triggers one durable keep.
        tokio::time::timeout(Duration::from_secs(2), kept.changed())
            .await
            .expect("first allocation must mark state durable")
            .unwrap();
        kept.borrow_and_update();
        assert!(d.with(|s| s.job(side, id).unwrap().police.allocated));

        // Subsequent steady ticks must NOT trigger durable saves or spurious card_observed wakeups.
        tokio::time::sleep(Duration::from_millis(650)).await;
        assert!(
            !kept.has_changed().unwrap(),
            "steady allocated ticks must not trigger persist DEBOUNCE saves"
        );
        assert!(
            !card_rx.has_changed().unwrap(),
            "routine compute() reads must not wake WatchCard subscribers"
        );

        task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn external_jobs_are_ignored_by_local_startup_observer() {
        let local_pid = 1u32;
        let local_birth = procs::started(local_pid).unwrap();
        let ext_pid = std::process::id();
        let ext_birth = procs::started(ext_pid).unwrap();

        // Only the local job's PID appears on local NVML; the external job's local client PID has 0 local VRAM.
        let script = Script::new();
        script.answers(vec![(local_pid, Some(128 << 20))], Some((24 << 30, 20 << 30)));
        let (d, _dir) = reading(
            serde_json::json!({"startup_idle_secs": 0.1}),
            Some(script.driver()),
            incarnation(1),
        );
        let initial = d.card.sample().await;
        d.observe(|s| card::observe(&d, s, initial));

        let side = Side::Host(1000);
        let ext_id = register(&d, side, JobSpec { mode: Mode::Exclusive, ..spec(None) });
        let t0 = super::super::state::monotonic_ns().saturating_sub(5_000_000_000);
        d.update(|s| {
            let ext = s.job_mut(side, ext_id).unwrap();
            ext.state = JobState::Running;
            ext.assigned_gpu = Some("colab-g4:0".into());
            ext.pid_host = Some(ext_pid);
            ext.process_started = Some(ext_birth);
            ext.admitted_at = Some(Instant::now() - Duration::from_secs(5));
            ext.timing.get_or_insert_with(Default::default).begin(t0);
            assert!(!observed(ext));
            assert!(!awaiting_allocation(ext));
            assert!(!needs_fast_cadence(ext));
            assert!(!ext.starting());
        });

        // Also register a local job so startup::run actively polls local NVML over multiple ticks.
        let local_id = register(&d, side, JobSpec { mode: Mode::Exclusive, ..spec(None) });
        d.update(|s| {
            let local = s.job_mut(side, local_id).unwrap();
            local.state = JobState::Running;
            local.pid_host = Some(local_pid);
            local.process_started = Some(local_birth);
            local.admitted_at = Some(Instant::now() - Duration::from_secs(1));
        });

        let task = tokio::spawn(run(d.clone()));
        // Wait until the local job is observed allocated and let several more ticks elapse past startup_idle_secs.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while !d.with(|s| s.job(side, local_id).unwrap().police.allocated) {
            assert!(tokio::time::Instant::now() < deadline, "local job was never observed");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
        task.abort();

        d.with(|s| {
            let ext = s.job(side, ext_id).unwrap();
            let snap = ext.timing.as_ref().unwrap().snapshot(super::super::state::monotonic_ns());
            assert_eq!(snap.no_vram_seconds, 0.0, "local startup observer must never accrue no_vram on external jobs");
            assert!(ext.police.startup_since.is_none(), "local startup observer must never arm startup_since on external jobs");
            assert!(!ext.police.startup_fired, "local startup observer must never trip startup_fired on external jobs");
            assert!(ext.violations.is_empty(), "local startup observer must never record violations on external jobs");
            assert_eq!(ext.state, JobState::Running);
        });
    }
}
