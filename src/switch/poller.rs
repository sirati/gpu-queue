//! Periodic facts: the card (NVML), the host process tree, each
//! job's processes on the card and its grants' telemetry; and idle policing of our jobs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// Fast poll cadence while waiting for a post-departure sample or unattributed VRAM drain.
const DEPARTING_DRAIN_INTERVAL: Duration = Duration::from_millis(50);

/// True while the daemon needs its active sampling cadence: a live viewer or card watcher is connected, a job is
/// active or waiting, NInfer is transitioning, post-departure drain or freshness is pending, or the card has not
/// yet produced a readable sample.
pub(crate) fn fast_polling(d: &Daemon) -> bool {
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
                || s.departing_vram.is_some()
                || !s.view.card.fresh_after(s.left_gpu_at)
                || !s.view.card.is_readable()
        })
}

/// Target cadence between consecutive card samples: `wanted` (default 50 ms) while a post-departure
/// VRAM drain watch or freshness sample is pending, `active_interval` while `fast_polling`, else `idle_interval`.
pub(crate) fn poll_interval(
    d: &Daemon,
    active_interval: Duration,
    idle_interval: Duration,
    wanted: Duration,
) -> Duration {
    let draining = d.with(|s| {
        s.departing_vram.is_some() || !s.view.card.fresh_after(s.left_gpu_at)
    });
    if draining {
        let fast = if wanted.is_zero() {
            DEPARTING_DRAIN_INTERVAL
        } else {
            wanted
        };
        return fast.min(active_interval);
    }
    if fast_polling(d) {
        active_interval
    } else {
        idle_interval
    }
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

/// Minimum spacing between full `/proc/<pid>/task/*/children` host-tree walks for host RAM, CPU
/// core usage, and nice reconciliation. GPU process attribution and root liveness run on every poll
/// using lightweight upward-only `/proc/<pid>/stat` reads (`procs::processes_for_fast`).
const HOST_WALK_INTERVAL: Duration = Duration::from_secs(1);

struct WalkTargets {
    /// Roots needing full descendant tree walks for host RAM/CPU/nice (running, stopping, preparing/ready leases).
    host_roots: Vec<u32>,
    /// Roots needing lightweight per-poll liveness/ppid checks (running/stopping local jobs, NInfer, departing PIDs).
    fast_roots: Vec<u32>,
    /// True when any host-measured job has not yet received an initial host RSS reading.
    need_initial_host: bool,
    /// GPU PIDs reported by the latest NVML sample.
    gpu_pids: Vec<u32>,
}

/// Collects process-walk targets split between 1 Hz full host-tree walks and per-poll fast GPU
/// attribution walks.
fn process_walk_targets(d: &Daemon, sample: &Option<Observation<Sample>>) -> WalkTargets {
    let mut gpu_pids: Vec<u32> = Vec::new();
    if let Some(Answer::Read(s)) = sample.as_ref().map(|o| &o.answer) {
        gpu_pids.extend(s.compute.iter().map(|(pid, _)| *pid));
        gpu_pids.extend(s.graphics.iter().map(|(pid, _)| *pid));
        gpu_pids.extend(s.computing.iter().copied());
        gpu_pids.extend(s.utilisation.keys().copied());
    }
    gpu_pids.sort_unstable();
    gpu_pids.dedup();
    let (host_roots, fast_roots, need_initial_host) = d.with(|s| {
        let mut host: Vec<u32> = Vec::new();
        let mut fast: Vec<u32> = Vec::new();
        let mut need_initial = false;
        for j in s.jobs() {
            if job_measures_host(j) {
                if let Some(pid) = j.pid_host {
                    host.push(pid);
                    if j.host_memory_used_bytes.is_none() {
                        need_initial = true;
                    }
                    if !j.is_external() && matches!(j.state, JobState::Running | JobState::Stopping) {
                        fast.push(pid);
                    }
                }
            }
        }
        if let Some(pid) = s.ninfer.host_pid {
            host.push(pid);
            fast.push(pid);
        }
        if let Some(dep) = &s.departing_vram {
            host.extend(dep.identities.keys().copied());
            fast.extend(dep.identities.keys().copied());
        }
        host.sort_unstable();
        host.dedup();
        fast.sort_unstable();
        fast.dedup();
        (host, fast, need_initial)
    });
    WalkTargets {
        host_roots,
        fast_roots,
        need_initial_host,
        gpu_pids,
    }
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
    let mut last_host_walk: Option<Instant> = None;
    let mut last_host_roots: Vec<u32> = Vec::new();
    let mut last_host_cpu_scan: Option<Instant> = None;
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
        let targets = process_walk_targets(&d, &sample);
        let full_host_walk = if targets.host_roots.is_empty() {
            let had = !last_host_roots.is_empty();
            last_host_roots.clear();
            last_host_walk = None;
            had
        } else {
            last_host_walk.is_none_or(|t| started.saturating_duration_since(t) >= HOST_WALK_INTERVAL)
                || targets.host_roots != last_host_roots
                || targets.need_initial_host
        };
        let (processes, probed_pids) = if full_host_walk {
            last_host_walk = (!targets.host_roots.is_empty()).then_some(started);
            last_host_roots = targets.host_roots.clone();
            let host_roots = targets.host_roots;
            let gpu_pids = targets.gpu_pids;
            let walked = match !host_roots.is_empty() || !gpu_pids.is_empty() {
                true => tokio::task::spawn_blocking(move || procs::processes_for(&host_roots, &gpu_pids))
                    .await
                    .ok(),
                false => Some(procs::Processes::default()),
            };
            (walked, Vec::new())
        } else {
            let fast_roots = targets.fast_roots;
            let gpu_pids = targets.gpu_pids;
            let mut probed = Vec::with_capacity(fast_roots.len() + gpu_pids.len());
            probed.extend_from_slice(&fast_roots);
            probed.extend_from_slice(&gpu_pids);
            let walked = match !fast_roots.is_empty() || !gpu_pids.is_empty() {
                true => tokio::task::spawn_blocking(move || procs::processes_for_fast(&fast_roots, &gpu_pids))
                    .await
                    .ok(),
                false => Some(procs::Processes::default()),
            };
            (walked, probed)
        };
        let host_cpu = if d.config.host_cpu_scan_interval_secs > 0.0
            && last_host_cpu_scan.is_none_or(|t| {
                started.saturating_duration_since(t) >= secs(d.config.host_cpu_scan_interval_secs)
            }) {
            last_host_cpu_scan = Some(started);
            tokio::task::spawn_blocking(procs::host_cpu_snapshot)
                .await
                .ok()
        } else {
            None
        };
        if let Some(processes) = processes {
            d.observe(|s| {
                apply(
                    &d,
                    s,
                    sample,
                    processes,
                    full_host_walk,
                    &probed_pids,
                    host_cpu.as_ref(),
                    started,
                    tick,
                )
            });
        } else if let Some(snap) = host_cpu.as_ref() {
            d.observe(|s| super::watchman::observe_host_cpu(&d, s, snap, started));
        }
        tokio::time::sleep(wanted).await;
        bump.borrow_and_update();
        if fast_polling(&d) {
            let wait = poll_interval(&d, active_interval, idle_interval, wanted)
                .saturating_sub(started.elapsed());
            if !wait.is_zero() {
                let _ = tokio::time::timeout(wait, d.sample_wanted()).await;
            }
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
                        let wait = poll_interval(&d, active_interval, idle_interval, wanted)
                            .saturating_sub(started.elapsed());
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
/// it. On lightweight intermediate ticks (`!full_host_walk`), fresh GPU-PID ancestor links and active root
/// liveness are merged into the cached 1 Hz host process table without walking `/proc/*/task/*/children`.
#[allow(clippy::too_many_arguments)]
fn apply(
    d: &Daemon,
    s: &mut State,
    sample: Option<Observation<Sample>>,
    processes: procs::Processes,
    full_host_walk: bool,
    probed_pids: &[u32],
    host_cpu: Option<&procs::HostCpuSnapshot>,
    now: Instant,
    tick: u64,
) {
    let mut pid_cores: HashMap<u32, f64> = HashMap::new();
    let has_cpu_delta;
    let rss_bytes = processes.rss_bytes;

    if full_host_walk {
        let dt_secs = (!processes.births.is_empty())
            .then(|| {
                s.view
                    .prev_cpu_tick_ns
                    .and_then(|prev| tick.checked_sub(prev))
                    .filter(|&ns| ns >= MIN_CPU_SAMPLE_NS)
                    .map(|ns| ns as f64 / 1e9)
            })
            .flatten();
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
        has_cpu_delta = dt_secs.is_some();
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
        attribute_host(
            s,
            &processes.parents,
            &processes.births,
            &rss_bytes,
            &pid_cores,
            has_cpu_delta,
        );
        s.view.parents = processes.parents;
        s.view.births = processes.births;
    } else {
        has_cpu_delta = false;
        // Remove exited probed roots/GPU PIDs immediately and overlay fresh ancestor/birth links.
        for &pid in probed_pids {
            if !processes.births.contains_key(&pid) {
                s.view.parents.remove(&pid);
                s.view.births.remove(&pid);
            }
        }
        s.view.parents.extend(processes.parents);
        s.view.births.extend(processes.births);
        // Clear host metrics for jobs that stopped being measured between 1 Hz full walks.
        for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
            if !job_measures_host(job) {
                job.ready_memory = None;
                job.host_memory_used_bytes = None;
                job.cpu_cores = None;
            } else if job.state != JobState::Queued || !job.admissible() {
                job.ready_memory = None;
            }
        }
    }

    let Some(Heard::Read(sample)) = sample.map(|sample| card::observe(d, s, sample)) else {
        if let Some(snap) = host_cpu {
            super::watchman::observe_host_cpu(d, s, snap, now);
        }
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
        has_cpu_delta,
    );
    record(d, s, &sample, tick, max_gap(&d.config));
    s.view.parents = parents;
    s.view.births = births;
    super::daemon::observe_unattributed_vram(d, s, &sample, now);
    super::watchman::observe(d, s, &sample, now);
    if let Some(snap) = host_cpu {
        super::watchman::observe_host_cpu(d, s, snap, now);
    }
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
        if job.is_external()
            && matches!(job.state, JobState::Running | JobState::Stopping)
            && !job.gpu_processes.is_empty()
        {
            // Remote worker RAM/CPU cores come from remote provider process telemetry.
            job.ready_memory = None;
            continue;
        }
        if !job_measures_host(job) {
            job.ready_memory = None;
            job.host_memory_used_bytes = None;
            job.cpu_cores = None;
            continue;
        }
        if job.state != JobState::Queued || !job.admissible() {
            job.ready_memory = None;
        }
        let Some((root, birth)) = job.pid_host.zip(job.process_started) else {
            job.ready_memory = None;
            job.host_memory_used_bytes = None;
            job.cpu_cores = None;
            continue;
        };
        let owned = tree_while_root_lives(root, birth, parents, births);
        if let Some(reading) = &mut job.ready_memory {
            if !reading.refresh(&owned, births, rss_bytes) {
                job.ready_memory = None;
            }
        }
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
        if !job.is_external() {
            super::nice::reconcile_job(job, &owned);
        }
    }
}

/// The longest interval between two samples that still counts as observed: three polls.
fn max_gap(cfg: &SwitchConfig) -> u64 {
    (cfg.gpu_poll_interval_secs.max(1.0) * 3e9) as u64
}

/// Minimum main-phase GPU telemetry duration (seconds) before exclusive mean power/usage alerts fire.
const MEAN_ALERT_MIN_SECS: f64 = 10.0;
/// Active GPU compute (VRAM > 0 and utilization > 0) required before the training efficiency clock starts.
pub const TRAIN_EFFICIENCY_START_COMPUTE_SECS: f64 = 1.0;
/// Post-utilization-start warmup seconds excluded from the training efficiency notification (0..30 s).
pub const TRAIN_EFFICIENCY_WINDOW_START_SECS: f64 = 30.0;
/// Post-utilization-start elapsed seconds at which the training efficiency window closes (30..90 s).
pub const TRAIN_EFFICIENCY_WINDOW_END_SECS: f64 = 90.0;
/// Minimum required mean SM utilization (%) for `train` jobs over the 30..90 s window.
const TRAIN_EFFICIENCY_UTIL_MIN_PERCENT: f64 = 99.0;
/// Minimum required mean power fraction of the enforced GPU power cap for `train` jobs.
const TRAIN_EFFICIENCY_POWER_FRACTION: f64 = 0.99;

/// Dedicated per-job accumulator for the `train` efficiency notification:
/// 1. Excludes initial no-VRAM / no-compute startup offset until active compute accumulates >= 1 s
///    (non-contiguous blips accumulate without counting idle gaps between them).
/// 2. Excludes the first 30 s after utilization has started (`[0, 30)` s).
/// 3. Measures ONLY the `[30, 90]` s window after utilization has started (including any stalls
///    inside `[30, 90]` s) and evaluates once `elapsed_secs >= 90.0`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TrainEfficiencyWindow {
    window: Option<u64>,
    at: Option<u64>,
    prev_active: bool,
    active_compute_secs: f64,
    util_started: bool,
    elapsed_secs: f64,
    util_integral: f64,
    util_secs: f64,
    power_integral: f64,
    power_secs: f64,
    cap_integral: f64,
    cap_secs: f64,
}

/// Summary of the `[30, 90]` s post-utilization-start window once complete.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainWindowSummary {
    pub mean_util: Option<f64>,
    pub mean_power_watts: Option<f64>,
    pub mean_power_limit_watts: Option<f64>,
    pub measured_secs: f64,
}

impl TrainEfficiencyWindow {
    pub fn observe(&mut self, window: u64, at: u64, reading: &Reading, max_gap: u64) {
        if at < window
            || self
                .at
                .is_some_and(|previous| self.window == Some(window) && at < previous)
        {
            return;
        }
        if self.window != Some(window) {
            self.window = Some(window);
            self.at = None;
            self.prev_active = false;
        }
        let dt = self
            .at
            .filter(|&previous| at - previous <= max_gap)
            .map(|previous| (at - previous) as f64 / 1_000_000_000.0);
        self.at = Some(at);

        let has_vram = reading.vram.is_none_or(|bytes| bytes > 0);
        let active = has_vram && reading.used();

        if !self.util_started {
            if active && self.prev_active {
                if let Some(dt) = dt {
                    self.active_compute_secs += dt;
                    if self.active_compute_secs >= TRAIN_EFFICIENCY_START_COMPUTE_SECS {
                        self.util_started = true;
                        self.elapsed_secs = self.active_compute_secs;
                    }
                }
            }
            self.prev_active = active;
            return;
        }

        self.prev_active = active;
        let Some(dt) = dt else {
            return;
        };
        let prev_e = self.elapsed_secs;
        let next_e = prev_e + dt;
        self.elapsed_secs = next_e;

        let lo = prev_e.max(TRAIN_EFFICIENCY_WINDOW_START_SECS);
        let hi = next_e.min(TRAIN_EFFICIENCY_WINDOW_END_SECS);
        if hi <= lo {
            return;
        }
        let w = hi - lo;
        let util = reading
            .card
            .utilization
            .map(f64::from)
            .unwrap_or_else(|| f64::from(reading.sm));
        self.util_integral += util * w;
        self.util_secs += w;
        if let Some(p) = reading.card.power_draw.filter(|v| v.is_finite()) {
            self.power_integral += p * w;
            self.power_secs += w;
        }
        if let Some(cap) = reading
            .card
            .power_limit
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            self.cap_integral += cap * w;
            self.cap_secs += w;
        }
    }

    pub fn is_empty(&self) -> bool {
        !self.util_started && self.active_compute_secs == 0.0 && self.elapsed_secs == 0.0
    }

    /// Returns the `[30, 90]` s window summary once `elapsed_secs >= 90.0` with measured data.
    pub fn completed_summary(&self) -> Option<TrainWindowSummary> {
        if !self.util_started || self.elapsed_secs < TRAIN_EFFICIENCY_WINDOW_END_SECS {
            return None;
        }
        let measured_secs = self.util_secs.max(self.power_secs);
        if measured_secs <= 0.0 {
            return None;
        }
        Some(TrainWindowSummary {
            mean_util: (self.util_secs > 0.0).then(|| self.util_integral / self.util_secs),
            mean_power_watts: (self.power_secs > 0.0)
                .then(|| self.power_integral / self.power_secs),
            mean_power_limit_watts: (self.cap_secs > 0.0)
                .then(|| self.cap_integral / self.cap_secs),
            measured_secs,
        })
    }
}

/// Each job in its main `running` phase (not `starting`, not `teardown`) adds the sample to its telemetry,
/// checks `train` jobs for low mean utilization/power over the 30..90 s post-utilization-start window, and
/// checks exclusive jobs against any configured `--mean-power-alert` / `--mean-usage-alert`.
fn record(d: &Daemon, s: &mut State, sample: &Sample, tick: u64, max_gap: u64) {
    let now_ts = crate::protocol::now_unix();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.is_external() || job.starting() || job.retention.is_some() {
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
            && job.spec.category == crate::protocol::Category::Train
            && job.kill.is_none()
            && job.end_reason.is_none()
            && !job.train_efficiency_checked
        {
            job.train_efficiency.observe(window, tick, &reading, max_gap);
        }
        evaluate_telemetry_alerts(d, job, &sample.figures, now_ts, None);
    }
    d.t3.flush_due_suites(now_ts);
}

/// Evaluates host-trusted telemetry alerts for a running job (both local NVML samples and remote
/// provider telemetry forwarded to `gpu-switch`):
/// 1. `TrainLowEfficiency` over the `[30, 90]` s post-utilization-start window for `train` jobs.
/// 2. Explicit `--mean-power-alert` / `--mean-usage-alert` thresholds for exclusive jobs past 10 s.
/// 3. Automatic low-utilization / low-power warnings for exclusive external/remote jobs past
///    `external_low_util_min_secs` (default 90 s), evaluated strictly on `gpu-switch` from raw
///    received telemetry so untrusted remote workers never generate or suppress alerts.
///
/// Returns `true` if `job`'s persisted alert or efficiency-check state changed.
pub(super) fn evaluate_telemetry_alerts(
    d: &Daemon,
    job: &mut super::state::Job,
    figures: &crate::gpu::Figures,
    now_ts: f64,
    device_label: Option<&str>,
) -> bool {
    let mut changed = false;
    if job.state == JobState::Running
        && job.spec.category == crate::protocol::Category::Train
        && job.kill.is_none()
        && job.end_reason.is_none()
        && !job.train_efficiency_checked
        && check_train_efficiency(d, job, figures.power_limit, now_ts)
    {
        changed = true;
    }
    if job.state == JobState::Running
        && job.spec.mode == crate::protocol::Mode::Exclusive
        && job.kill.is_none()
        && job.end_reason.is_none()
    {
        if let Some(summary) = job.telemetry.summary() {
            if summary.seconds > MEAN_ALERT_MIN_SECS {
                if let Some(min_w) = job.spec.mean_power_alert_watts {
                    if let Some(mean_w) = summary.power_watts.and_then(|f| f.mean) {
                        if mean_w < min_w
                            && super::t3_notify::queue_job_alert(
                                job,
                                crate::protocol::AlertKind::MeanPowerLow,
                                format!(
                                    "exclusive mean power {mean_w:.0} W fell below alert threshold {min_w:.0} W over {:.0} s",
                                    summary.seconds
                                ),
                                now_ts,
                            )
                        {
                            changed = true;
                        }
                    }
                }
                if let Some(min_u) = job.spec.mean_usage_alert_percent {
                    let mean_u = summary
                        .gpu_utilization
                        .or(summary.process_sm_utilization)
                        .and_then(|f| f.mean);
                    if let Some(mean_u) = mean_u {
                        if mean_u < min_u
                            && super::t3_notify::queue_job_alert(
                                job,
                                crate::protocol::AlertKind::MeanUsageLow,
                                format!(
                                    "exclusive mean utilization {mean_u:.0}% fell below alert threshold {min_u:.0}% over {:.0} s",
                                    summary.seconds
                                ),
                                now_ts,
                            )
                        {
                            changed = true;
                        }
                    }
                }
            }

            // Automatic host-evaluated warnings for exclusive external/remote GPU jobs (non-train;
            // `train` jobs already run the stricter 99% check via `check_train_efficiency`).
            if job.is_external()
                && job.spec.category != crate::protocol::Category::Train
                && d.config.external_low_util_min_secs > 0.0
                && summary.seconds >= d.config.external_low_util_min_secs
            {
                let already_no_util_budget =
                    job.no_util_budget_warned_run == job.runs && job.no_util_budget_stage > 0;
                let mean_u = summary
                    .gpu_utilization
                    .or(summary.process_sm_utilization)
                    .and_then(|f| f.mean);
                let mean_w = summary.power_watts.and_then(|f| f.mean);
                let power_cap = summary
                    .power_limit_watts
                    .and_then(|f| f.mean)
                    .or(figures.power_limit)
                    .filter(|&cap| cap.is_finite() && cap > 0.0);
                let mem_desc = match summary.memory_utilization {
                    Some(m) => match (m.mean, m.p90) {
                        (Some(mean), Some(p90)) => format!("DRAM mean {mean:.0}% / p90 {p90:.0}%"),
                        (Some(mean), None) => format!("DRAM mean {mean:.0}%"),
                        _ => "DRAM n/a".into(),
                    },
                    None => "DRAM n/a".into(),
                };
                let sm_desc = mean_u
                    .map(|u| format!("SM mean {u:.0}%"))
                    .unwrap_or_else(|| "SM n/a".into());
                let power_desc = match (mean_w, power_cap) {
                    (Some(w), Some(cap)) => {
                        format!("{w:.0} W / {cap:.0} W ({:.0}% of cap)", (w / cap) * 100.0)
                    }
                    (Some(w), None) => format!("{w:.0} W"),
                    _ => "power n/a".into(),
                };
                let device_desc = device_label
                    .or(job.assigned_gpu.as_deref())
                    .unwrap_or("external")
                    .to_string();
                let expected_desc = job
                    .spec
                    .expected_runtime_secs
                    .filter(|&e| e > 0)
                    .map(|e| format!(" (expected {e} s)"))
                    .unwrap_or_default();

                if job.spec.mean_usage_alert_percent.is_none()
                    && !already_no_util_budget
                    && d.config.external_low_util_percent > 0.0
                {
                    if let Some(u) = mean_u {
                        if u < d.config.external_low_util_percent {
                            let body = format!(
                                "remote exclusive GPU low utilization: {sm_desc} fell below {:.0}% over {:.0} s{expected_desc} on {device_desc} ({power_desc}, {mem_desc}). \
                                 Investigate GPU saturation or cancel with `gpu-run cancel {}`.",
                                d.config.external_low_util_percent,
                                summary.seconds,
                                job.handle,
                            );
                            if super::t3_notify::queue_job_alert(
                                job,
                                crate::protocol::AlertKind::MeanUsageLow,
                                body,
                                now_ts,
                            ) {
                                changed = true;
                            }
                        }
                    }
                }

                let skip_idle_power_dup =
                    already_no_util_budget && mean_u.is_some_and(|u| u < 5.0);
                if job.spec.mean_power_alert_watts.is_none() && !skip_idle_power_dup {
                    let target = match power_cap {
                        Some(cap) if d.config.external_low_power_fraction > 0.0 => {
                            Some((
                                cap * d.config.external_low_power_fraction,
                                format!(
                                    "{:.0} W ({:.0}% of cap)",
                                    cap * d.config.external_low_power_fraction,
                                    d.config.external_low_power_fraction * 100.0
                                ),
                            ))
                        }
                        _ if d.config.external_low_power_fallback_watts > 0.0 => Some((
                            d.config.external_low_power_fallback_watts,
                            format!("{:.0} W", d.config.external_low_power_fallback_watts),
                        )),
                        _ => None,
                    };
                    if let (Some(w), Some((min_w, target_desc))) = (mean_w, target) {
                        if w < min_w {
                            let body = format!(
                                "remote exclusive GPU low power: {power_desc} fell below {target_desc} over {:.0} s{expected_desc} on {device_desc} ({sm_desc}, {mem_desc}). \
                                 Investigate stalled/underutilized kernels or cancel with `gpu-run cancel {}`.",
                                summary.seconds,
                                job.handle,
                            );
                            if super::t3_notify::queue_job_alert(
                                job,
                                crate::protocol::AlertKind::MeanPowerLow,
                                body,
                                now_ts,
                            ) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if job.state == JobState::Running && !job.pending_alerts.is_empty() {
        super::t3_notify::flush_job_alerts(d, job, Instant::now(), now_ts, false);
    }
    if changed {
        job.cached_terminal_json = None;
    }
    changed
}

/// Evaluates a `train` job once after 90 s have elapsed since GPU utilization started (>= 1 s of
/// active compute with VRAM allocated), using ONLY the 30 s..90 s window (excluding the initial
/// no-VRAM / no-compute startup offset and the first 30 s of warmup): if mean utilization is below
/// 99% or mean power draw is below 99% of the enforced power cap, queues `TrainLowEfficiency`,
/// marks the efficiency gate evaluated, and flushes any buffered startup alerts together in one
/// combined notification.
fn check_train_efficiency(
    d: &Daemon,
    job: &mut super::state::Job,
    sample_power_limit: Option<f64>,
    now_ts: f64,
) -> bool {
    let Some(summary) = job.train_efficiency.completed_summary() else {
        return false;
    };
    job.train_efficiency_checked = true;
    let mean_u = summary.mean_util;
    let mean_w = summary.mean_power_watts;
    let power_cap = summary
        .mean_power_limit_watts
        .or(sample_power_limit)
        .filter(|&cap| cap.is_finite() && cap > 0.0);
    let power_target = power_cap.map(|cap| cap * TRAIN_EFFICIENCY_POWER_FRACTION);

    let low_util = mean_u.is_some_and(|u| u < TRAIN_EFFICIENCY_UTIL_MIN_PERCENT);
    let low_power = mean_w
        .zip(power_target)
        .is_some_and(|(w, target)| w < target);
    if low_util || low_power {
        let util_desc = match mean_u {
            Some(u) => format!("{u:.1}%/100% (target is >99%)"),
            None => "n/a (target is >99%)".to_string(),
        };
        let power_desc = match (mean_w, power_cap, power_target) {
            (Some(w), Some(cap), Some(target)) => {
                format!("{w:.1} W/{cap:.0} W (target is >{target:.1} W)")
            }
            (Some(w), _, _) => format!("{w:.1} W (power cap unavailable)"),
            _ => "n/a".to_string(),
        };
        let issue = match (low_util, low_power) {
            (true, true) => format!("Low utilisation {util_desc} and low power usage {power_desc}"),
            (true, false) => format!("Low utilisation {util_desc} (power usage {power_desc})"),
            (false, true) => format!("Low power usage {power_desc} (utilisation {util_desc})"),
            (false, false) => unreachable!(),
        };
        let body = format!(
            "{issue} (30s-90s after GPU utilisation started). The human has judged this to be a hard bug that must be investigated immediately. \
             Do not ignore this warning. This warning will not be repeated for this job. \
             The investigation must result in a fix. If no fix is resulting, investigate more till you find what to fix. \
             The human emphasises: 'You must not ignore this message. This is a hard bug. \
             You may investigate yourself, but usually it is best to not get distracted, so spawn a subagent or better T3 subthread'"
        );
        super::t3_notify::queue_job_alert(
            job,
            crate::protocol::AlertKind::TrainLowEfficiency,
            body,
            now_ts,
        );
    }
    if !job.pending_alerts.is_empty() {
        super::t3_notify::flush_job_alerts(d, job, Instant::now(), now_ts, false);
    }
    true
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
        if job.is_external() && matches!(job.state, JobState::Running | JobState::Stopping) {
            // Active external jobs receive their GPU process table from remote provider telemetry.
            continue;
        }
        let prev_cores: HashMap<(u32, u64), f64> = job
            .gpu_processes
            .iter()
            .filter_map(|p| Some(((p.pid, p.birth), p.cpu_cores?)))
            .collect();
        let owned = job
            .pid_host
            .zip(job.process_started)
            .filter(|_| !job.is_external() && matches!(job.state, JobState::Running | JobState::Stopping))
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
            if job.state != JobState::Running || job.is_external() {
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
        d.with(|s| {
            apply(
                &d,
                s,
                None,
                walk(10 * clk, 20 * clk, 5 * clk),
                true,
                &[],
                None,
                now,
                10 * S,
            )
        });
        // Second poll 1.0s later: running tree uses 1.5 cores (1.0 + 0.5), preparing place uses 0.5 cores.
        d.with(|s| {
            apply(
                &d,
                s,
                None,
                walk(11 * clk, 20 * clk + clk / 2, 5 * clk + clk / 2),
                true,
                &[],
                None,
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

    #[test]
    fn train_low_efficiency_alerts_once_after_2min_bypassing_cluster_cooldown() {
        use crate::gpu::{Figures, Sample, Use};
        use crate::protocol::{AlertKind, Category, JobIdentity, JobKind, JobSpec, JobState, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::Side;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        let (d, _dir) = daemon(serde_json::json!({}));
        let make_job = |category: Category, agent: &str, cluster: Option<&str>, pid: u32, name: &str| {
            let sp = JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category,
                agent_id: Some(agent.into()),
                cluster: cluster.map(str::to_string),
                identity: Some(JobIdentity {
                    kind: JobKind::Model,
                    main_name: name.into(),
                    sub_name: Some("pretrain".into()),
                    git_commit: None,
                    git_branch: None,
                }),
                ..spec(Some("uid-1000"))
            };
            let (id, _rx) = enter(&d, SIDE, sp, false, None);
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.runs = 1;
                job.pid_host = Some(pid);
                job.admitted_at = Some(Instant::now());
                job.gpu_processes = vec![JobGpuProcess {
                    pid,
                    birth: 1000,
                    bytes: Some(4 << 30),
                    ram_bytes: None,
                    cpu_cores: None,
                }];
                job.timing.get_or_insert_with(Default::default).begin(100 * S);
            });
            id
        };

        // 1) Healthy train job (>=99% util AND >=99% of 525 W cap = 519.75 W) -> never alerts.
        let healthy = make_job(Category::Train, "T3-train-healthy", None, 501, "doggy-healthy");
        // 2) Non-train (benchmark) job at low util/power -> never alerts.
        let non_train = make_job(Category::Benchmark, "T3-bench-low", None, 502, "doggy-bench");
        // 3) Train job with low util (95%) and healthy power (522 W) in a cluster with active cooldown -> alerts ONCE.
        let low_util = make_job(
            Category::Train,
            "T3-train-low-util",
            Some("train-cluster"),
            503,
            "doggy-low-util",
        );
        // 4) Train job with healthy util (100%) and low power (490 W / 525 W cap) -> alerts ONCE.
        let low_power = make_job(
            Category::Train,
            "T3-train-low-power",
            Some("train-cluster"),
            504,
            "doggy-low-power",
        );

        let sample_for = |pid: u32, util: u32, power_w: f64, cap_w: f64| {
            let mut s = Sample::default();
            s.computing.insert(pid);
            s.utilisation.insert(pid, Use { sm: util, memory: 50 });
            s.figures = Figures {
                power_draw: Some(power_w),
                power_limit: Some(cap_w),
                utilization: Some(util),
                ..Figures::default()
            };
            s
        };

        let feed_job = |job_id: u64, pid: u32, util: u32, power_w: f64, cap_w: f64, secs: u64| {
            let smp = sample_for(pid, util, power_w, cap_w);
            for sec in 0..=secs {
                d.with(|s| {
                    let job = s.job_mut(SIDE, job_id).unwrap();
                    let reading = Reading {
                        card: &smp.figures,
                        vram: Some(4 << 30),
                        sm: util,
                        memory: 50,
                        shared: false,
                    };
                    job.telemetry.observe(100 * S, (100 + sec) * S, &reading, 5 * S);
                    if job.spec.category == Category::Train && !job.train_efficiency_checked {
                        job.train_efficiency
                            .observe(100 * S, (100 + sec) * S, &reading, 5 * S);
                        check_train_efficiency(
                            &d,
                            job,
                            smp.figures.power_limit,
                            crate::protocol::now_unix(),
                        );
                    }
                });
            }
        };

        // Up to 89s after utilization starts: must NOT alert yet.
        feed_job(low_util, 503, 95, 522.0, 525.0, 89);
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "must not fire before 90s after utilization started"
        );

        // At 90s..120s: fires ONCE for low_util, never repeats.
        let smp_low_util = sample_for(503, 95, 522.0, 525.0);
        for sec in 90..=120u64 {
            d.with(|s| {
                let job = s.job_mut(SIDE, low_util).unwrap();
                let reading = Reading {
                    card: &smp_low_util.figures,
                    vram: Some(4 << 30),
                    sm: 95,
                    memory: 50,
                    shared: false,
                };
                job.telemetry
                    .observe(100 * S, (100 + sec) * S, &reading, 5 * S);
                if !job.train_efficiency_checked {
                    job.train_efficiency
                        .observe(100 * S, (100 + sec) * S, &reading, 5 * S);
                    check_train_efficiency(
                        &d,
                        job,
                        smp_low_util.figures.power_limit,
                        crate::protocol::now_unix(),
                    );
                }
            });
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "train-low-util");
            assert!(!log[0].2.contains("doggy-low-util"));
            assert!(log[0].2.starts_with("Low utilisation 95.0%/100% (target is >99%)"));
            assert!(log[0].2.contains("30s-90s after GPU utilisation started"), "{}", log[0].2);
            assert!(log[0].2.contains(
                "The human emphasises: 'You must not ignore this message. This is a hard bug. You may investigate yourself, but usually it is best to not get distracted, so spawn a subagent or better T3 subthread'"
            ));
        }

        // Healthy train job for 120s (99% util, 521 W / 525 W cap = 99.2%): must NOT alert.
        feed_job(healthy, 501, 99, 521.0, 525.0, 120);
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);

        // Non-train job for 120s via full record(): must NOT alert.
        let smp_bench = sample_for(502, 10, 100.0, 525.0);
        d.with(|s| {
            s.job_mut(SIDE, healthy).unwrap().state = JobState::Done;
            s.job_mut(SIDE, low_util).unwrap().state = JobState::Done;
            s.job_mut(SIDE, low_power).unwrap().state = JobState::Queued;
            s.job_mut(SIDE, low_power).unwrap().timing = None;
        });
        for sec in 0..=120u64 {
            d.with(|s| record(&d, s, &smp_bench, (100 + sec) * S, 5 * S));
        }
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);

        // Second train job in the SAME cluster with 100% util but 490 W / 525 W cap (< 519.75 W):
        // MUST STILL alert (never suppressed by cluster cooldown) and fire ONCE via record().
        d.with(|s| {
            s.job_mut(SIDE, non_train).unwrap().state = JobState::Done;
            let lp = s.job_mut(SIDE, low_power).unwrap();
            lp.state = JobState::Running;
            lp.timing.get_or_insert_with(Default::default).begin(300 * S);
        });
        let smp_low_power = sample_for(504, 100, 490.0, 525.0);
        for sec in 0..=110u64 {
            d.with(|s| record(&d, s, &smp_low_power, (300 + sec) * S, 5 * S));
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].0, "train-low-power");
            assert!(log[1].2.starts_with("Low power usage 490.0 W/525 W (target is >519.8 W)"));
            assert!(log[1].2.contains("This warning will not be repeated for this job."));
        }
        d.with(|s| {
            let job = s.job(SIDE, low_power).unwrap();
            assert_eq!(
                job.alerts
                    .iter()
                    .filter(|a| a.kind == AlertKind::TrainLowEfficiency)
                    .count(),
                1
            );
        });

        // 5) Train job with BOTH low util (82%) and low power (380 W / 525 W): fires ONCE with both metrics.
        let both_low = make_job(Category::Train, "T3-train-both-low", None, 505, "doggy-both-low");
        d.with(|s| {
            s.job_mut(SIDE, low_power).unwrap().state = JobState::Done;
            s.job_mut(SIDE, both_low)
                .unwrap()
                .timing
                .as_mut()
                .unwrap()
                .begin(500 * S);
        });
        let smp_both = sample_for(505, 82, 380.0, 525.0);
        for sec in 0..=100u64 {
            d.with(|s| record(&d, s, &smp_both, (500 + sec) * S, 5 * S));
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].0, "train-both-low");
            assert!(log[2].2.starts_with("Low utilisation 82.0%/100% (target is >99%) and low power usage 380.0 W/525 W (target is >519.8 W)"));
        }
    }

    #[test]
    fn train_efficiency_window_excludes_startup_offset_and_first_30s_only_measuring_30_to_90s() {
        use crate::gpu::{Figures, Sample, Use};
        use crate::protocol::{Category, JobIdentity, JobKind, JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::Side;
        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        // 1) Initial 15s no-VRAM/no-compute + brief 0.4s blip, then 30s slow warmup (40% / 200 W),
        //    then 30..90s healthy (100% / 522 W) -> must NOT fire an alert!
        let (d, _dir) = daemon(serde_json::json!({}));
        let make_train = |agent: &str, pid: u32, name: &str| {
            let sp = JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category: Category::Train,
                agent_id: Some(agent.into()),
                identity: Some(JobIdentity {
                    kind: JobKind::Model,
                    main_name: name.into(),
                    sub_name: Some("train".into()),
                    git_commit: None,
                    git_branch: None,
                }),
                ..spec(Some("uid-1000"))
            };
            let (id, _rx) = enter(&d, SIDE, sp, false, None);
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.runs = 1;
                job.pid_host = Some(pid);
                job.admitted_at = Some(Instant::now());
                job.gpu_processes = vec![JobGpuProcess {
                    pid,
                    birth: 1000,
                    bytes: Some(0),
                    ram_bytes: None,
                    cpu_cores: None,
                }];
                job.timing.get_or_insert_with(Default::default).begin(100 * S);
            });
            id
        };

        let make_sample = |pid: u32, util: u32, power_w: f64| {
            let mut s = Sample::default();
            if util > 0 {
                s.computing.insert(pid);
                s.utilisation.insert(pid, Use { sm: util, memory: 50 });
            }
            s.figures = Figures {
                power_draw: Some(power_w),
                power_limit: Some(525.0),
                utilization: Some(util),
                ..Figures::default()
            };
            s
        };

        let warmup_ok = make_train("T3-warmup-ok", 601, "warmup-ok");
        // 0..10s: 0 VRAM, 0% util.
        for sec in 0..10u64 {
            let smp = make_sample(601, 0, 30.0);
            d.with(|s| record(&d, s, &smp, (100 + sec) * S, 5 * S));
        }
        // 10..15s: VRAM allocated, still 0% util + one brief 0.4s blip (must NOT latch yet!).
        d.with(|s| {
            s.job_mut(SIDE, warmup_ok).unwrap().gpu_processes[0].bytes = Some(8 << 30);
        });
        for ms in [10_000u64, 11_000, 12_000, 12_400, 13_000, 14_000] {
            let active = ms == 12_000 || ms == 12_400;
            let smp = make_sample(601, if active { 50 } else { 0 }, if active { 250.0 } else { 40.0 });
            d.with(|s| record(&d, s, &smp, 100 * S + ms * 1_000_000, 5 * S));
        }
        assert!(
            d.with(|s| !s.job(SIDE, warmup_ok).unwrap().train_efficiency.util_started),
            "0.4s blip must not latch util_started before 1 full second of compute"
        );
        // Real compute starts at t=15.0s; remaining 0.6s completes at t=15.6s (elapsed=1.0s).
        // Run slow warmup (40% / 200W) through elapsed=30.0s (t=44.6s).
        for tenth in 0..=296u64 {
            let t_ns = 115 * S + tenth * 100_000_000;
            let smp = make_sample(601, 40, 200.0);
            d.with(|s| record(&d, s, &smp, t_ns, 5 * S));
        }
        // Now 30..90s (t=44.7s..106.0s) runs at 100% / 522 W: must evaluate cleanly with ZERO alert!
        for sec in 45..=106u64 {
            let smp = make_sample(601, 100, 522.0);
            d.with(|s| record(&d, s, &smp, (100 + sec) * S, 5 * S));
        }
        assert!(
            d.with(|s| s.job(SIDE, warmup_ok).unwrap().train_efficiency_checked),
            "must finish checking after 90s post-utilization-start"
        );
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "low util/power during startup offset and first 30s must NOT trigger an alert"
        );

        // 2) Good 0..30s (100% / 525 W) followed by bad 30..90s (80% / 400 W) ->
        //    alert MUST report ONLY the 30..90s figures (80.0% and 400.0 W, NOT 86.7% / 441.7 W)!
        d.with(|s| s.job_mut(SIDE, warmup_ok).unwrap().state = JobState::Done);
        let bad_after_30 = make_train("T3-bad-30-90", 602, "bad-30-90");
        d.with(|s| {
            let j = s.job_mut(SIDE, bad_after_30).unwrap();
            j.gpu_processes[0].bytes = Some(8 << 30);
            j.timing.as_mut().unwrap().begin(300 * S);
        });
        for sec in 0..=30u64 {
            let smp = make_sample(602, 100, 525.0);
            d.with(|s| record(&d, s, &smp, (300 + sec) * S, 5 * S));
        }
        for sec in 31..=90u64 {
            let smp = make_sample(602, 80, 400.0);
            d.with(|s| record(&d, s, &smp, (300 + sec) * S, 5 * S));
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "bad-30-90");
            assert!(
                log[0].2.starts_with("Low utilisation 80.0%/100% (target is >99%) and low power usage 400.0 W/525 W"),
                "notification must report ONLY the 30..90s window average, got: {}",
                log[0].2
            );
        }

        // 3) Mid-window stall (0% util for 15s inside 30..90s) DOES count as 0% and pulls mean to 75%.
        d.with(|s| s.job_mut(SIDE, bad_after_30).unwrap().state = JobState::Done);
        let mid_stall = make_train("T3-mid-stall", 603, "mid-stall");
        d.with(|s| {
            let j = s.job_mut(SIDE, mid_stall).unwrap();
            j.gpu_processes[0].bytes = Some(8 << 30);
            j.timing.as_mut().unwrap().begin(500 * S);
        });
        for sec in 0..=30u64 {
            let smp = make_sample(603, 100, 522.0);
            d.with(|s| record(&d, s, &smp, (500 + sec) * S, 5 * S));
        }
        for sec in 31..=75u64 {
            let smp = make_sample(603, 100, 522.0);
            d.with(|s| record(&d, s, &smp, (500 + sec) * S, 5 * S));
        }
        for sec in 76..=90u64 {
            let smp = make_sample(603, 0, 50.0);
            d.with(|s| record(&d, s, &smp, (500 + sec) * S, 5 * S));
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].0, "mid-stall");
            assert!(
                log[1].2.starts_with("Low utilisation 75.0%/100%"),
                "mid-window 0% stall must count toward 30..90s mean: {}",
                log[1].2
            );
        }
    }

    #[test]
    fn fast_polling_and_poll_interval_stay_fast_during_departing_vram_drain() {
        use crate::switch::control::tests::daemon;
        use crate::switch::state::DepartingVram;

        let mock = crate::roles::nvml_mock();
        let (d, _dir) = daemon(serde_json::json!({ "nvml": mock }));
        let active = secs(d.config.gpu_poll_interval_secs.min(1.0));
        let idle = secs(d.config.gpu_idle_poll_interval_secs).max(active);
        let wanted = secs(d.config.gpu_wanted_poll_interval_secs);

        // Install a readable card sample with an empty queue and no live watchers -> idle polling.
        let t0 = Instant::now();
        let obs = crate::switch::card::tests::sampled(
            Sample {
                memory: Some((32 << 30, 32 << 30)),
                memory_used: Some(0),
                ..Default::default()
            },
            t0,
        );
        d.observe(|s| crate::switch::card::observe(&d, s, obs));
        assert!(!fast_polling(&d));
        assert_eq!(poll_interval(&d, active, idle, wanted), idle);

        // Activate a post-departure VRAM drain watch even with an empty queue -> fast polling at 50 ms.
        d.with(|s| {
            s.departing_vram = Some(DepartingVram {
                handle: "s12775".into(),
                departed_at: t0 + Duration::from_millis(10),
                identities: HashMap::new(),
                all_exited_at: Some(t0 + Duration::from_millis(10)),
                baseline_bytes: 119 << 20,
            });
        });
        assert!(fast_polling(&d));
        assert_eq!(poll_interval(&d, active, idle, wanted), wanted);
        assert_eq!(wanted, Duration::from_millis(50));

        // Clearing departing_vram returns to idle polling once card is fresh.
        d.with(|s| {
            s.departing_vram = None;
        });
        assert!(!fast_polling(&d));
        assert_eq!(poll_interval(&d, active, idle, wanted), idle);

        // Even with departing_vram == None, a stale card after left_gpu_at polls at 50 ms until one fresh sample arrives.
        d.with(|s| {
            s.left_gpu_at = Some(t0 + Duration::from_millis(20));
        });
        assert!(fast_polling(&d));
        assert_eq!(poll_interval(&d, active, idle, wanted), wanted);
    }
}
