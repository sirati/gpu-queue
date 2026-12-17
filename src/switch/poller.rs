//! Periodic facts: the card (NVML), the host process tree, each
//! job's processes on the card and its grants' telemetry; and idle policing of our jobs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::gpu::Sample;
use crate::procs;
use crate::switch::card::{self, Heard};
use crate::switch::card_reader::{Answer, Observation};
use crate::protocol::JobState;
use crate::switch::compute_watchdog::Thresholds;
use crate::switch::config::{secs, SwitchConfig};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Conn, Job, JobGpuProcess, NPhase, State};
use crate::switch::telemetry::Reading;

/// True while the daemon needs its active sampling cadence: a live viewer or card watcher is connected, a job is
/// active or waiting, NInfer is transitioning, or the card has not yet produced a readable sample.
fn fast_polling(d: &Daemon) -> bool {
    d.has_live_watchers()
        || d.with(|s| {
            !s.queue_empty()
                || s.jobs().any(|j| {
                    j.state == JobState::Stopping
                        || (j.state == JobState::Queued
                            && j.spec.idle_only
                            && j.place.as_ref().is_some_and(|p| p.told()))
                })
                || !matches!(s.ninfer.phase, NPhase::Idle | NPhase::Serving)
                || !s.view.card.is_readable()
        })
}

/// True when a job owns a live dedicated host process tree whose RAM and CPU usage should be sampled.
/// Multiplexed place sessions (`Conn::MuxClient`) share one orchestrator PID across many queued places,
/// so they are never measured until transferred to a dedicated worker process.
pub(crate) fn job_measures_host(j: &Job) -> bool {
    if matches!(j.state, JobState::Running | JobState::Stopping) {
        return true;
    }
    if j.state == JobState::Queued {
        if matches!(j.conn, Conn::MuxClient { .. }) {
            return false;
        }
        return match &j.place {
            Some(place) => place.told(),
            None => j.is_lease(),
        };
    }
    false
}

/// Collects the root PIDs of active/preparing jobs and NInfer plus any GPU PIDs reported by NVML
/// so the poller can perform a targeted `/proc` walk instead of scanning every process on the host.
fn process_walk_targets(d: &Daemon, sample: &Option<Observation<Sample>>) -> (Vec<u32>, Vec<u32>) {
    let mut gpu_pids: Vec<u32> = Vec::new();
    if let Some(Answer::Read(s)) = sample.as_ref().map(|o| &o.answer) {
        gpu_pids.extend(s.compute.iter().map(|(pid, _)| *pid));
        gpu_pids.extend(s.graphics.iter().map(|(pid, _)| *pid));
        gpu_pids.extend(s.computing.iter().copied());
        gpu_pids.extend(s.utilisation.keys().copied());
    }
    let roots: Vec<u32> = d.with(|s| {
        let mut out: Vec<u32> = s
            .jobs()
            .filter(|j| job_measures_host(j))
            .filter_map(|j| j.pid_host)
            .collect();
        if let Some(pid) = s.ninfer.host_pid {
            out.push(pid);
        }
        out
    });
    (roots, gpu_pids)
}

/// Samples every `gpu_poll_interval_secs` while active or watched, every `gpu_idle_poll_interval_secs` while
/// quiet, and at once whenever a decision waits on the card (at most every `gpu_wanted_poll_interval_secs`). A
/// sample is dated when it starts: it may have missed a later departure. A failed read is published at once,
/// before the process walk; a sample is applied with the walk's tree.
pub async fn run(d: Arc<Daemon>) {
    let active_interval = secs(d.config.gpu_poll_interval_secs.min(1.0));
    let idle_interval = secs(d.config.gpu_idle_poll_interval_secs).max(active_interval);
    let wanted = secs(d.config.gpu_wanted_poll_interval_secs);
    let mut bump = d.subscribe();
    loop {
        let started = Instant::now();
        let tick = super::state::monotonic_ns();
        let sampled = d.card.sample().await;
        let sample = match sampled.answer {
            Answer::Read(_) | Answer::Unconfigured => Some(sampled),
            Answer::Failed(_) | Answer::Panicked(_) => {
                d.observe(|s| card::observe(&d, s, sampled));
                None
            }
        };
        #[cfg(test)]
        d.hooks.before_walk.pass().await;
        let (roots, gpu_pids) = process_walk_targets(&d, &sample);
        let processes = match !roots.is_empty() || !gpu_pids.is_empty() {
            true => tokio::task::spawn_blocking(move || procs::processes_for(&roots, &gpu_pids))
                .await
                .ok(),
            false => Some(procs::Processes::default()),
        };
        if let Some(processes) = processes {
            d.observe(|s| apply(&d, s, sample, processes, started, tick));
        }
        tokio::time::sleep(wanted).await;
        bump.borrow_and_update();
        if fast_polling(&d) {
            let _ = tokio::time::timeout(
                active_interval.saturating_sub(started.elapsed()),
                d.sample_wanted(),
            )
            .await;
            continue;
        }
        loop {
            let remaining = idle_interval.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            tokio::select! {
                _ = tokio::time::sleep(remaining) => break,
                _ = d.sample_wanted() => break,
                _ = d.live_woken() => {
                    let wait = active_interval.saturating_sub(started.elapsed());
                    if !wait.is_zero() {
                        let _ = tokio::time::timeout(wait, d.sample_wanted()).await;
                    }
                    break;
                }
                changed = bump.changed() => {
                    if changed.is_err() {
                        return;
                    }
                    bump.borrow_and_update();
                    if fast_polling(&d) {
                        let wait = active_interval.saturating_sub(started.elapsed());
                        if !wait.is_zero() {
                            let _ = tokio::time::timeout(wait, d.sample_wanted()).await;
                        }
                        break;
                    }
                }
            }
        }
    }
}

/// Minimum interval between CPU tick baselines (50 ms) so rapid wakeups do not divide by tiny deltas.
const MIN_CPU_SAMPLE_NS: u64 = 50_000_000;

/// The walk's tree, then the sample: policing and attribution see a sample only when the card's owner applied
/// it.
fn apply(
    d: &Daemon,
    s: &mut State,
    sample: Option<Observation<Sample>>,
    processes: procs::Processes,
    now: Instant,
    tick: u64,
) {
    let dt_secs = (!processes.births.is_empty())
        .then(|| {
            s.view
                .prev_cpu_tick_ns
                .and_then(|prev| tick.checked_sub(prev))
                .filter(|&ns| ns >= MIN_CPU_SAMPLE_NS)
                .map(|ns| ns as f64 / 1e9)
        })
        .flatten();
    let mut pid_cores: HashMap<u32, f64> = HashMap::new();
    if let Some(dt) = dt_secs {
        let clk_tck = procs::clk_tck();
        for (&pid, &ticks) in &processes.cpu_ticks {
            if let Some(&birth) = processes.births.get(&pid) {
                if let Some(&prev) = s.view.prev_cpu_ticks.get(&(pid, birth)) {
                    let delta = ticks.saturating_sub(prev) as f64;
                    pid_cores.insert(pid, delta / (clk_tck * dt));
                }
            }
        }
    }
    if processes.births.is_empty() {
        s.view.prev_cpu_ticks.clear();
        s.view.prev_cpu_tick_ns = None;
    } else if s
        .view
        .prev_cpu_tick_ns
        .is_none_or(|prev| tick.saturating_sub(prev) >= MIN_CPU_SAMPLE_NS)
    {
        s.view.prev_cpu_ticks.clear();
        for (&pid, &ticks) in &processes.cpu_ticks {
            if let Some(&birth) = processes.births.get(&pid) {
                s.view.prev_cpu_ticks.insert((pid, birth), ticks);
            }
        }
        s.view.prev_cpu_tick_ns = Some(tick);
    }

    let rss_bytes = processes.rss_bytes;
    attribute_host(
        s,
        &processes.parents,
        &processes.births,
        &rss_bytes,
        &pid_cores,
        dt_secs.is_some(),
    );

    s.view.parents = processes.parents;
    s.view.births = processes.births;
    let Some(Heard::Read(sample)) = sample.map(|sample| card::observe(d, s, sample)) else {
        return;
    };
    let parents = std::mem::take(&mut s.view.parents);
    let births = std::mem::take(&mut s.view.births);
    police(d, s, &sample, &parents, now, tick);
    attribute(
        s,
        &sample,
        &parents,
        &births,
        &rss_bytes,
        &pid_cores,
        dt_secs.is_some(),
    );
    record(d, s, &sample, tick, max_gap(&d.config));
    s.view.parents = parents;
    s.view.births = births;
    super::watchman::observe(d, s, &sample, now);
}

/// Update each active or preparing job's live host RSS and CPU core usage from its process tree.
fn attribute_host(
    s: &mut State,
    parents: &HashMap<u32, u32>,
    births: &HashMap<u32, u64>,
    rss_bytes: &HashMap<u32, u64>,
    pid_cores: &HashMap<u32, f64>,
    has_cpu_delta: bool,
) {
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if !job_measures_host(job) {
            job.host_memory_used_bytes = None;
            job.cpu_cores = None;
            continue;
        }
        let Some((root, birth)) = job.pid_host.zip(job.process_started) else {
            job.host_memory_used_bytes = None;
            job.cpu_cores = None;
            continue;
        };
        let owned = tree_while_root_lives(root, birth, parents, births);
        if owned.is_empty() {
            job.host_memory_used_bytes = None;
            job.cpu_cores = None;
            continue;
        }
        let rss = owned
            .iter()
            .filter_map(|pid| rss_bytes.get(pid))
            .copied()
            .fold(0u64, u64::saturating_add);
        job.host_memory_used_bytes = Some(rss);
        if has_cpu_delta {
            let mut total = 0.0;
            let mut any = false;
            for pid in &owned {
                if let Some(&cores) = pid_cores.get(pid) {
                    total += cores;
                    any = true;
                }
            }
            if any {
                job.cpu_cores = Some(total);
            }
        }
        super::nice::reconcile_job(job, &owned);
    }
}

/// The longest interval between two samples that still counts as observed: three polls.
fn max_gap(cfg: &SwitchConfig) -> u64 {
    (cfg.gpu_poll_interval_secs.max(1.0) * 3e9) as u64
}

/// Minimum main-phase GPU telemetry duration (seconds) before exclusive mean power/usage alerts fire.
const MEAN_ALERT_MIN_SECS: f64 = 10.0;

/// Each job in its main `running` phase (not `starting`, not `teardown`) adds the sample to its telemetry,
/// and exclusive jobs are checked against any configured `--mean-power-alert` / `--mean-usage-alert`.
fn record(d: &Daemon, s: &mut State, sample: &Sample, tick: u64, max_gap: u64) {
    let now_ts = crate::protocol::now_unix();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.starting() || job.retention.is_some() {
            continue;
        }
        let Some(window) = job.open_grant() else {
            continue;
        };
        let own: HashSet<u32> = job.gpu_processes.iter().map(|process| process.pid).collect();
        let uses = || own.iter().filter_map(|pid| sample.utilisation.get(pid));
        let reading = Reading {
            card: &sample.figures,
            vram: job.gpu_processes.iter().map(|process| process.bytes).sum(),
            sm: uses().map(|used| used.sm).sum(),
            memory: uses().map(|used| used.memory).sum(),
            shared: sample.computing.iter().any(|pid| !own.contains(pid)),
        };
        job.telemetry.observe(window, tick, &reading, max_gap);
        if job.state == JobState::Running
            && job.spec.mode == crate::protocol::Mode::Exclusive
            && job.kill.is_none()
            && job.end_reason.is_none()
            && (job.spec.mean_power_alert_watts.is_some()
                || job.spec.mean_usage_alert_percent.is_some())
        {
            if let Some(summary) = job.telemetry.summary() {
                if summary.seconds > MEAN_ALERT_MIN_SECS {
                    if let Some(min_w) = job.spec.mean_power_alert_watts {
                        if let Some(mean_w) = summary.power_watts.and_then(|f| f.mean) {
                            if mean_w < min_w {
                                d.t3.record_alert(
                                    job,
                                    crate::protocol::AlertKind::MeanPowerLow,
                                    format!(
                                        "exclusive mean power {mean_w:.0} W fell below alert threshold {min_w:.0} W over {:.0} s",
                                        summary.seconds
                                    ),
                                    d.config.cluster_alert_cooldown_secs,
                                    now_ts,
                                );
                            }
                        }
                    }
                    if let Some(min_u) = job.spec.mean_usage_alert_percent {
                        let mean_u = summary
                            .gpu_utilization
                            .or(summary.process_sm_utilization)
                            .and_then(|f| f.mean);
                        if let Some(mean_u) = mean_u {
                            if mean_u < min_u {
                                d.t3.record_alert(
                                    job,
                                    crate::protocol::AlertKind::MeanUsageLow,
                                    format!(
                                        "exclusive mean utilization {mean_u:.0}% fell below alert threshold {min_u:.0}% over {:.0} s",
                                        summary.seconds
                                    ),
                                    d.config.cluster_alert_cooldown_secs,
                                    now_ts,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Each running or stopping job's processes on the card in this sample, compute and graphics alike, each
/// with its start time from the same read as its place in the tree, so a status view can tell it from a later
/// process given the same pid. A job's tree counts only while its root is the process the job started with:
/// a root's reused pid heads another's tree. Every other job holds none.
fn attribute(
    s: &mut State,
    sample: &Sample,
    parents: &HashMap<u32, u32>,
    births: &HashMap<u32, u64>,
    rss_bytes: &HashMap<u32, u64>,
    pid_cores: &HashMap<u32, f64>,
    has_cpu_delta: bool,
) {
    let processes = sample.processes();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        let prev_cores: HashMap<(u32, u64), f64> = job
            .gpu_processes
            .iter()
            .filter_map(|p| Some(((p.pid, p.birth), p.cpu_cores?)))
            .collect();
        let owned = job
            .pid_host
            .zip(job.process_started)
            .filter(|_| matches!(job.state, JobState::Running | JobState::Stopping))
            .map(|(root, birth)| tree_while_root_lives(root, birth, parents, births))
            .unwrap_or_default();
        job.gpu_processes = processes
            .iter()
            .filter(|(pid, _)| owned.contains(pid))
            .filter_map(|(pid, bytes)| {
                let birth = *births.get(pid)?;
                let cpu_cores = if has_cpu_delta {
                    pid_cores.get(pid).copied()
                } else {
                    prev_cores.get(&(*pid, birth)).copied()
                };
                Some(JobGpuProcess {
                    pid: *pid,
                    birth,
                    bytes: *bytes,
                    ram_bytes: rss_bytes.get(pid).copied(),
                    cpu_cores,
                })
            })
            .collect();
    }
}

/// The job tree of `root` while `root` is still the process born at `birth`; nothing once its pid is another
/// process's.
fn tree_while_root_lives(
    root: u32,
    birth: u64,
    parents: &HashMap<u32, u32>,
    births: &HashMap<u32, u64>,
) -> HashSet<u32> {
    match births.get(&root) == Some(&birth) {
        true => procs::job_tree(root, parents),
        false => HashSet::new(),
    }
}

/// Co-resident SM utilization (%) or card-wide utilization (%) above which another process is
/// taking most of the GPU utilization and a co-resident job's missing per-PID compute samples
/// reflect waiting for GPU execution rather than its own GPU time or idleness.
const CONTENDED_OTHER_SM_PERCENT: u32 = 50;
const CONTENDED_CARD_UTIL_PERCENT: u32 = 75;

/// True when another process is actively computing on the card and taking most of the GPU
/// utilization (`other_sm >= 50%` or card-wide `utilization >= 75%`).
pub(crate) fn is_contended(sample: &Sample, owned: &HashSet<u32>) -> bool {
    if !sample.computing.iter().any(|pid| !owned.contains(pid)) {
        return false;
    }
    let other_sm: u32 = sample
        .utilisation
        .iter()
        .filter(|(pid, _)| !owned.contains(pid))
        .map(|(_, used)| used.sm)
        .fold(0u32, u32::saturating_add);
    other_sm >= CONTENDED_OTHER_SM_PERCENT
        || sample
            .figures
            .utilization
            .is_some_and(|u| u >= CONTENDED_CARD_UTIL_PERCENT)
}

/// Every running job, including lease clients, keeps the GPU usage contract,
/// judged on per-grant sampled evidence. A broken rule stays broken for the grant.
fn police(
    d: &Daemon,
    s: &mut State,
    sample: &Sample,
    parents: &HashMap<u32, u32>,
    now: Instant,
    tick: u64,
) {
    let cfg = &d.config;
    for side in s.sides.values_mut() {
        for job in side.jobs.values_mut() {
            if job.state != JobState::Running {
                continue;
            }
            let Some(root) = job.pid_host else { continue };
            let owned = procs::job_tree(root, parents);
            let own_compute = sample.computes(&owned);
            if job.gate_waiting() {
                continue;
            }
            let contended = !own_compute && is_contended(sample, &owned);
            let use_compute = Some(own_compute);
            if let Some(timing) = &mut job.timing {
                timing.compute_with_contention(tick, use_compute, contended, max_gap(cfg));
            }
            if job.kill.is_some() {
                continue;
            }
            let granted = tick.saturating_sub(
                job.admitted_at
                    .map(|at| now.saturating_duration_since(at).as_nanos() as u64)
                    .unwrap_or(0),
            );
            let limits = Thresholds::of(cfg);
            // An end the queue ordered, or the holder's own failure report, ends the grant's work.
            let working = job.end_reason.is_none();
            for rule in job.police.compute_watchdog.observe_with_contention(
                tick,
                granted.saturating_add(job.gate_delay()),
                use_compute,
                contended,
                working,
                max_gap(cfg),
                &limits,
            ) {
                super::contract::violated(d, job, rule);
            }
            // Fairness yields judge only grants still running their work.
            if job.end_reason.is_some() || job.retention.is_some() {
                continue;
            }
            if own_compute {
                job.police.used_compute = true;
                job.police.idle_since = None;
            } else if contended {
                job.police.idle_since = None;
            } else {
                job.police.idle_since.get_or_insert(now);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_root_whose_pid_is_another_processs_heads_no_tree_of_the_job() {
        let parents = HashMap::from([(101, 100), (102, 101), (201, 200)]);
        let births = HashMap::from([(100, 5), (101, 6), (102, 7), (200, 8), (201, 9)]);
        assert_eq!(
            tree_while_root_lives(100, 5, &parents, &births),
            HashSet::from([100, 101, 102])
        );
        assert!(tree_while_root_lives(100, 4, &parents, &births).is_empty());
        assert!(tree_while_root_lives(300, 5, &parents, &births).is_empty());
    }

    #[test]
    fn is_contended_detects_other_process_taking_most_of_gpu_utilization() {
        use crate::gpu::{Figures, Use};

        let owned = HashSet::from([100u32]);
        let mut s = Sample::default();
        assert!(!is_contended(&s, &owned), "empty card is not contended");

        // Own PID computing at 99%: no other process computing.
        s.computing.insert(100);
        s.utilisation.insert(100, Use { sm: 99, memory: 50 });
        s.figures = Figures { utilization: Some(99), ..Figures::default() };
        assert!(!is_contended(&s, &owned), "own compute alone is not contended");

        // Light co-resident neighbor (25% SM / 35% card): not taking most of the GPU.
        s.computing.clear();
        s.computing.insert(200);
        s.utilisation.clear();
        s.utilisation.insert(200, Use { sm: 25, memory: 10 });
        s.figures = Figures { utilization: Some(35), ..Figures::default() };
        assert!(!is_contended(&s, &owned), "light neighbor must not mask idleness");

        // Co-resident taking >= 50% SM: contended even if card util is 55%.
        s.utilisation.insert(200, Use { sm: 50, memory: 20 });
        s.figures = Figures { utilization: Some(55), ..Figures::default() };
        assert!(is_contended(&s, &owned));

        // Co-resident computing while card util >= 75%: contended even if per-PID sm is lower.
        s.utilisation.insert(200, Use { sm: 20, memory: 10 });
        s.figures = Figures { utilization: Some(75), ..Figures::default() };
        assert!(is_contended(&s, &owned));

        // Multiple other PIDs summing to >= 50% SM: contended.
        s.computing.insert(201);
        s.utilisation.insert(200, Use { sm: 30, memory: 10 });
        s.utilisation.insert(201, Use { sm: 25, memory: 10 });
        s.figures = Figures { utilization: Some(50), ..Figures::default() };
        assert!(is_contended(&s, &owned));
    }

    #[test]
    fn police_excludes_contended_wait_from_gpu_time_idle_and_violations_while_policing_uncontended() {
        use crate::gpu::{Figures, Use};
        use crate::protocol::{JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::Side;
        use std::time::Duration;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        let (d, _dir) = daemon(serde_json::json!({}));
        let shared_spec = |vram| JobSpec {
            mode: Mode::Shared,
            vram,
            expected_runtime_secs: Some(60),
            max_runtime_secs: Some(30),
            ..spec(Some("uid-1000"))
        };
        let (train_id, _rt) = enter(&d, SIDE, shared_spec(4 << 30), false, None);
        let (acc_id, _ra) = enter(&d, SIDE, shared_spec(4 << 30), false, None);
        let (idle_id, _ri) = enter(&d, SIDE, shared_spec(4 << 30), false, None);

        let t0 = Instant::now();
        let tick0 = 100 * S;
        d.with(|s| {
            for (id, pid) in [(train_id, 100u32), (acc_id, 200u32), (idle_id, 300u32)] {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.runs = 1;
                job.pid_host = Some(pid);
                job.admitted_at = Some(t0);
                job.timing.get_or_insert_with(Default::default).begin(tick0);
            }
        });

        let parents = HashMap::new();
        // Phase 1 (60s): train (PID 100) pins 92% SM / 99% card; acc (PID 200) only gets brief bursts at t=5,25,45.
        for sec in 0..=60u64 {
            let mut sample = Sample::default();
            sample.computing.insert(100);
            sample.utilisation.insert(100, Use { sm: 92, memory: 60 });
            if matches!(sec, 5 | 25 | 45) {
                sample.computing.insert(200);
                sample.utilisation.insert(200, Use { sm: 20, memory: 10 });
            }
            sample.figures = Figures { utilization: Some(99), ..Figures::default() };
            let now = t0 + Duration::from_secs(sec);
            let tick = tick0 + sec * S;
            d.with(|s| {
                // Only keep train + acc running in Phase 1; pause idle_id until Phase 2.
                s.job_mut(SIDE, idle_id).unwrap().state = JobState::Queued;
                police(&d, s, &sample, &parents, now, tick);
            });
        }

        d.with(|s| {
            let acc = s.job_mut(SIDE, acc_id).unwrap();
            crate::switch::contract::work_ends(&d, acc);
            let snap = acc.timing.as_ref().unwrap().snapshot(tick0 + 60 * S);
            assert!(
                acc.violations.is_empty(),
                "contended co-resident job must suffer zero contract violations: {:?}",
                acc.violations
            );
            assert!(acc.police.idle_since.is_none(), "contended job must not accumulate idle_since");
            assert!(
                snap.contended_seconds >= 45.0,
                "expected >= 45s contended_seconds, got {}",
                snap.contended_seconds
            );
            assert!(
                snap.gpu_seconds <= 15.0,
                "non-contended gpu_seconds must exclude contended wait (< 15s, not 60s), got {}",
                snap.gpu_seconds
            );
            assert_eq!(snap.no_utilisation_seconds, 0.0);
        });

        // Phase 2 (12s): light neighbor (20% SM / 25% card) does NOT mask genuinely idle PID 300.
        d.with(|s| {
            s.job_mut(SIDE, train_id).unwrap().state = JobState::Done;
            s.job_mut(SIDE, acc_id).unwrap().state = JobState::Done;
            let idle = s.job_mut(SIDE, idle_id).unwrap();
            idle.state = JobState::Running;
            idle.admitted_at = Some(t0);
            idle.timing = Some(Default::default());
            idle.timing.as_mut().unwrap().begin(tick0);
        });
        for sec in 0..=12u64 {
            let mut sample = Sample::default();
            sample.computing.insert(100);
            sample.utilisation.insert(100, Use { sm: 20, memory: 10 });
            sample.figures = Figures { utilization: Some(25), ..Figures::default() };
            let now = t0 + Duration::from_secs(sec);
            let tick = tick0 + sec * S;
            d.with(|s| police(&d, s, &sample, &parents, now, tick));
        }
        d.with(|s| {
            let idle = s.job_mut(SIDE, idle_id).unwrap();
            crate::switch::contract::work_ends(&d, idle);
            let snap = idle.timing.as_ref().unwrap().snapshot(tick0 + 12 * S);
            assert!(
                idle.violations.iter().any(|v| v.rule == crate::protocol::Rule::NoInitialCompute),
                "uncontended idle job must trip NoInitialCompute: {:?}",
                idle.violations
            );
            assert!(
                idle.violations.iter().any(|v| v.rule == crate::protocol::Rule::LowComputeDuty),
                "uncontended idle job must trip LowComputeDuty: {:?}",
                idle.violations
            );
            assert_eq!(snap.contended_seconds, 0.0);
            assert!((snap.gpu_seconds - 12.0).abs() < 1e-6);
            assert!((snap.no_utilisation_seconds - 12.0).abs() < 1e-6);
        });
    }

    #[test]
    fn host_attribution_tracks_running_and_preparing_trees_without_charging_mux_parent() {
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::{MuxNotice, Side};
        use tokio::sync::mpsc;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        let (d, _dir) = daemon(serde_json::json!({}));
        let (run_id, _r1) = enter(&d, SIDE, spec(Some("uid-1000")), false, None);
        let (prep_id, _r2) = enter(&d, SIDE, spec(Some("uid-1000")), true, None);
        let (mux_id, _r3) = enter(&d, SIDE, spec(Some("uid-1000")), true, None);
        let (untold_id, _r4) = enter(&d, SIDE, spec(Some("uid-1000")), true, None);

        let now = Instant::now();
        d.with(|s| {
            let run = s.job_mut(SIDE, run_id).unwrap();
            run.state = JobState::Running;
            run.pid_host = Some(100);
            run.process_started = Some(1000);

            let prep = s.job_mut(SIDE, prep_id).unwrap();
            prep.pid_host = Some(200);
            prep.process_started = Some(2000);
            prep.place.as_mut().unwrap().told_at = Some(10.0);

            let (tx, _rx) = mpsc::unbounded_channel::<MuxNotice>();
            let mux = s.job_mut(SIDE, mux_id).unwrap();
            mux.pid_host = Some(300);
            mux.process_started = Some(3000);
            mux.conn = Conn::MuxClient { client_id: "c1".into(), tx };
            mux.place.as_mut().unwrap().told_at = Some(10.0);

            let untold = s.job_mut(SIDE, untold_id).unwrap();
            untold.pid_host = Some(400);
            untold.process_started = Some(4000);
        });

        let clk = procs::clk_tck() as u64;
        let walk = |t_run_root: u64, t_run_child: u64, t_prep: u64| procs::Processes {
            parents: HashMap::from([(100, 1), (101, 100), (200, 1), (300, 1), (400, 1)]),
            births: HashMap::from([(100, 1000), (101, 1001), (200, 2000), (300, 3000), (400, 4000)]),
            rss_bytes: HashMap::from([
                (100, 500 << 20),
                (101, 700 << 20),
                (200, 350 << 20),
                (300, 999 << 20),
                (400, 888 << 20),
            ]),
            cpu_ticks: HashMap::from([
                (100, t_run_root),
                (101, t_run_child),
                (200, t_prep),
                (300, 1000),
                (400, 1000),
            ]),
        };

        // First poll establishes CPU tick baseline and populates RSS immediately.
        d.with(|s| apply(&d, s, None, walk(10 * clk, 20 * clk, 5 * clk), now, 10 * S));
        // Second poll 1.0s later: running tree uses 1.5 cores (1.0 + 0.5), preparing place uses 0.5 cores.
        d.with(|s| {
            apply(
                &d,
                s,
                None,
                walk(11 * clk, 20 * clk + clk / 2, 5 * clk + clk / 2),
                now + std::time::Duration::from_secs(1),
                11 * S,
            );
            let run = s.job(SIDE, run_id).unwrap();
            assert_eq!(run.host_memory_used_bytes, Some(1200 << 20));
            assert!((run.cpu_cores.unwrap() - 1.5).abs() < 0.05, "{:?}", run.cpu_cores);

            let prep = s.job(SIDE, prep_id).unwrap();
            assert_eq!(prep.host_memory_used_bytes, Some(350 << 20));
            assert!((prep.cpu_cores.unwrap() - 0.5).abs() < 0.05, "{:?}", prep.cpu_cores);

            let mux = s.job(SIDE, mux_id).unwrap();
            assert_eq!(mux.host_memory_used_bytes, None, "mux parent RSS must never be attributed");
            assert_eq!(mux.cpu_cores, None);
            let mux_view = crate::switch::view::own_job_of(s, SIDE, mux);
            assert_eq!(mux_view.host_memory_used_bytes, Some(0));

            let untold = s.job(SIDE, untold_id).unwrap();
            assert_eq!(untold.host_memory_used_bytes, None);
            assert_eq!(untold.cpu_cores, None);
        });
    }

    #[test]
    fn telemetry_measures_only_running_excluding_starting_and_teardown_and_alerts_after_10s() {
        use crate::gpu::{Figures, Sample, Use};
        use crate::protocol::{AlertKind, GpuStartup, JobSpec, JobState, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::gpu_start::Phase;
        use crate::switch::retention::Retention;
        use crate::switch::state::Side;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        let (d, _dir) = daemon(serde_json::json!({}));
        let excl_spec = JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            startup: Some(GpuStartup {
                seconds: 30.0,
                vram: 2 << 30,
                exclusive_vram: 8 << 30,
            }),
            agent_id: Some("T3-11111111-2222-3333-4444-555555555555".into()),
            mean_power_alert_watts: Some(250.0),
            mean_usage_alert_percent: Some(60.0),
            ..spec(Some("uid-1000"))
        };
        let (job_id, _rx) = enter(&d, SIDE, excl_spec, false, None);
        let t0 = Instant::now();
        d.with(|s| {
            let job = s.job_mut(SIDE, job_id).unwrap();
            job.state = JobState::Running;
            job.runs = 1;
            job.pid_host = Some(500);
            job.admitted_at = Some(t0);
            job.gpu_processes = vec![JobGpuProcess {
                pid: 500,
                birth: 1000,
                bytes: Some(2 << 30),
                ram_bytes: None,
                cpu_cores: None,
            }];
            job.gpu_start = Some(Phase::new(2 << 30));
            job.timing.get_or_insert_with(Default::default).begin(100 * S);
        });

        let low_sample = || {
            let mut s = Sample::default();
            s.computing.insert(500);
            s.utilisation.insert(500, Use { sm: 20, memory: 10 });
            s.figures = Figures {
                power_draw: Some(120.0),
                utilization: Some(20),
                ..Figures::default()
            };
            s
        };

        // 1) During `starting` (15 seconds): NO telemetry recorded, NO alerts fired.
        for sec in 0..=15u64 {
            d.with(|s| record(&d, s, &low_sample(), (100 + sec) * S, 5 * S));
        }
        d.with(|s| {
            let job = s.job(SIDE, job_id).unwrap();
            assert!(job.telemetry.summary().is_none(), "starting phase must not be measured");
            assert!(job.alerts.is_empty(), "starting phase must not trigger alerts");
        });

        // 2) Transition to `running`: first 10s (<=10s) must NOT trigger alerts yet.
        d.with(|s| {
            let job = s.job_mut(SIDE, job_id).unwrap();
            job.gpu_start.as_mut().unwrap().set_running_for_test();
        });
        for sec in 16..=25u64 {
            d.with(|s| record(&d, s, &low_sample(), (100 + sec) * S, 5 * S));
        }
        d.with(|s| {
            let job = s.job(SIDE, job_id).unwrap();
            let secs = job.telemetry.summary().unwrap().seconds;
            assert!(secs > 0.0 && secs <= 10.0, "secs={secs}");
            assert!(job.alerts.is_empty(), "alerts must wait for >10s of running telemetry");
        });

        // 3) Past 10s in `running`: both MeanPowerLow and MeanUsageLow fire ONCE and never repeat.
        for sec in 26..=35u64 {
            d.with(|s| record(&d, s, &low_sample(), (100 + sec) * S, 5 * S));
        }
        let secs_before_teardown = d.with(|s| {
            let job = s.job(SIDE, job_id).unwrap();
            let kinds: Vec<AlertKind> = job.alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds.iter().filter(|&&k| k == AlertKind::MeanPowerLow).count(), 1);
            assert_eq!(kinds.iter().filter(|&&k| k == AlertKind::MeanUsageLow).count(), 1);
            job.telemetry.summary().unwrap().seconds
        });

        // 4) Enter `teardown` (retention.is_some()): telemetry must stop accumulating!
        d.with(|s| {
            let job = s.job_mut(SIDE, job_id).unwrap();
            job.retention = Some(Retention::new(120.0, 136 * S, 9999.0).unwrap());
        });
        for sec in 36..=50u64 {
            d.with(|s| record(&d, s, &low_sample(), (100 + sec) * S, 5 * S));
        }
        d.with(|s| {
            let job = s.job(SIDE, job_id).unwrap();
            assert_eq!(
                job.telemetry.summary().unwrap().seconds,
                secs_before_teardown,
                "teardown phase must not be included in job telemetry"
            );
        });
    }

    #[test]
    fn max_priority_orders_strictly_ahead_of_normal_and_requeued() {
        use crate::protocol::JobSpec;
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::{Entry, Side};

        const SIDE: Side = Side::Host(1000);
        let (d, _dir) = daemon(serde_json::json!({}));
        let (normal, _) = enter(&d, SIDE, JobSpec { priority: 10, ..spec(Some("a")) }, false, None);
        let (requeued, _) = enter(&d, SIDE, JobSpec { priority: 10, ..spec(Some("b")) }, true, None);
        let (max0_a, _) = enter(&d, SIDE, JobSpec { max_priority: Some(0), ..spec(Some("c")) }, false, None);
        let (max10, _) = enter(&d, SIDE, JobSpec { max_priority: Some(10), ..spec(Some("d")) }, false, None);
        let (max0_b, _) = enter(&d, SIDE, JobSpec { max_priority: Some(0), ..spec(Some("e")) }, false, None);
        let (max100, _) = enter(&d, SIDE, JobSpec { max_priority: Some(100), ..spec(Some("f")) }, false, None);

        let ordered: Vec<u64> = d.with(|s| {
            s.line()
                .into_iter()
                .filter_map(|(_, e)| match e {
                    Entry::Job(_, id) => Some(id),
                    _ => None,
                })
                .collect()
        });
        assert_eq!(
            ordered,
            vec![max100, max10, max0_a, max0_b, normal, requeued],
            "max<N> must sort highest N first, FIFO on ties, strictly ahead of normal and requeued"
        );
    }
}
