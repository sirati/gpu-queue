//! Automated watchman heuristics run on every applied NVML sample (and on `GPU LOST` transitions):
//!
//! 1. **Foreign / unleased GPU processes**: attributes persistent unmanaged NVML compute PIDs (past a
//!    short grace window) to their owning T3 thread via `/proc/<pid>/environ` + ancestor walk, and
//!    steers that thread with PID, VRAM, cmdline, and fix guidance (rate-limited per PID and thread).
//! 2. **Stuck / orphaned leased jobs**: re-escalates every `stuck_job_renotify_secs` while a leased job
//!    stays `<5%` SM util past `IdleCompute30`, and escalates immediately if the job or a live GPU child
//!    is reparented to init / user `systemd` while blocked in `futex` (`futex_do_wait`), giving exact
//!    live GPU PIDs and `kill -9` guidance.
//! 3. **Infinite-spin GPU hangs**: alerts the owning T3 thread (bypassing cluster cooldown, re-alerting
//!    every `infinite_spin_renotify_secs`) when a running job holds `>=95%` SM with `<=1%` DRAM
//!    (`mem_util_p90 <= 1%` and `proc_mem_p90 <= 1%`) and `<220 W` mean power for `>=90s`, or
//!    `>=4x expected_runtime_secs` and `>=180s` with `>=95%` SM and `<=1%` DRAM.
//! 4. **`GPU LOST` one-shot alert**: sends a single per-boot/incarnation T3 notification to the
//!    configured coordination thread when `gpu-switch` transitions into `GPU LOST`, with the NVML
//!    error, active queue count, and the last running job's label + pre-drop telemetry (power, temp,
//!    `hw_thermal_slowdown`).
//! 5. **`NI <= 0` off-GPU CPU starvation watchman**: periodically scans `/proc/<pid>/stat` deltas
//!    every `host_cpu_scan_interval_secs` (default 5s) to catch agent-attributed processes running
//!    at `nice <= 0` (excluding `SCHED_IDLE`, active `Running`/`Stopping` local GPU job trees,
//!    `ninfer`, and daemon/harness binaries) that sustain `>= host_cpu_gpu_busy_pct` (200%) for
//!    `>= host_cpu_gpu_busy_secs` (25s) while a local GPU job is active, or
//!    `>= host_cpu_anytime_pct` (400%) for `>= host_cpu_anytime_secs` (30s) anytime, steering the
//!    owning T3 thread with PIDs, CPU%, thread count, `NI`, cmdline, and concrete `renice`/`nice`
//!    + `OMP_NUM_THREADS` / `pytest` scoping guidance (rate-limited per thread).
//! 6. **Cumulative no-utilisation budget warnings**: tracks per-run uncontended `no_utilisation`
//!    on both local and external running jobs that specify a positive `expected_runtime_secs` (`T`),
//!    excluding an initial pre-first-compute grace capped at `T/8`, and sends immediate escalating
//!    alerts and T3 steers at 25%, 50%, and 100% of `T`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::agent_detect::{
    detect_thread_id_for_pid, is_init_or_user_systemd, normalize_t3_agent_id, read_cmdline,
    read_wchan, t3_thread_id,
};
use crate::gpu::Sample;
use crate::procs;
use crate::protocol::{now_unix, AlertKind, DeviceLoss, JobAlert, JobState, Mode};

use super::config::secs;
use super::daemon::Daemon;
use super::state::{Job, Side, State};
use super::timing::RunNoUtilBreakdown;

const MIB: f64 = (1u64 << 20) as f64;
const STUCK_SM_THRESHOLD: u32 = 5;
const SPIN_SM_THRESHOLD: u32 = 95;
const SPIN_DRAM_THRESHOLD: u32 = 1;
const SPIN_OVER_EXPECTED_MIN_SECS: f64 = 180.0;
const SPIN_OVER_EXPECTED_MULTIPLIER: f64 = 4.0;
const CMDLINE_MAX_CHARS: usize = 160;
const HOST_CPU_CANDIDATE_MIN_PCT: f64 = 25.0;
const HOST_CPU_MIN_DT_SECS: f64 = 0.5;
const HOST_CPU_MAX_DT_SECS: f64 = 60.0;
const HOST_CPU_MAX_PROCS_IN_MSG: usize = 5;
const HOST_CPU_MAX_PIDS_IN_RENICE: usize = 16;

/// Daemon and agent-harness process names excluded from Heuristic 5 (`comm` in Linux `/proc/<pid>/stat`
/// is truncated to 15 bytes, so both truncated and full forms are listed).
const EXCLUDED_DAEMON_COMMS: &[&str] = &[
    "t3",
    "t3code",
    "t3-session-keep",
    "t3-session-keeper",
    "t3-resource-mon",
    "t3-resource-monitor",
    "t3-quic-bridge",
    "agy",
    "antigravity",
    "language_server",
    "claude",
    "codex",
    "gpu-switch",
    "gpu-arbiter",
    "gpu-run",
    "gpu-queue-mux",
    "compile-queue",
    "cute-remote-bro",
    "cute-remote-broker",
    "cute-remote-tun",
    "cute-remote-tunnel",
    "cute-compile-wo",
    "cute-compile-worker",
    "sccache",
    "sccache-dist",
    "nix-daemon",
    "systemd",
    "sshd",
    "oxssh",
    "oxsshd",
];

/// Abstraction over `/proc` lookups so unit tests can drive all heuristics deterministically
/// without touching live host processes.
pub trait ProcProbe {
    fn thread_id_for_pid(&self, pid: u32, parents: &HashMap<u32, u32>) -> Option<String>;
    fn cmdline(&self, pid: u32) -> String;
    fn wchan(&self, pid: u32) -> Option<String>;
    fn is_init_or_systemd(&self, ppid: u32) -> bool;
    fn task_cpu_breakdown(&self, pid: u32) -> Option<procs::TaskCpuBreakdown> {
        let _ = pid;
        None
    }
}

/// Live Linux `/proc` probe used by `gpu-switch`.
pub struct LinuxProcProbe;

impl ProcProbe for LinuxProcProbe {
    fn thread_id_for_pid(&self, pid: u32, parents: &HashMap<u32, u32>) -> Option<String> {
        detect_thread_id_for_pid(pid, parents)
    }

    fn cmdline(&self, pid: u32) -> String {
        read_cmdline(pid)
    }

    fn wchan(&self, pid: u32) -> Option<String> {
        read_wchan(pid)
    }

    fn is_init_or_systemd(&self, ppid: u32) -> bool {
        is_init_or_user_systemd(ppid)
    }

    fn task_cpu_breakdown(&self, pid: u32) -> Option<procs::TaskCpuBreakdown> {
        procs::task_cpu_breakdown(pid)
    }
}

#[derive(Default)]
struct JobWatch {
    run: u32,
    initial_root_ppid: Option<u32>,
    /// Live GPU PIDs seen for this job during the current grant: `(pid, birth) -> vram_bytes`.
    /// Retained while the PID remains in `sample.compute` with the same birth so an orphaned child
    /// reparented to PID 1 / user systemd is still attributed to its job.
    last_gpu_pids: HashMap<(u32, u64), Option<u64>>,
    stuck_low_since: Option<Instant>,
    stuck_last_notified: Option<Instant>,
    stuck_alert_count: u32,
    orphan_last_notified: Option<Instant>,
    orphan_alert_count: u32,
    spin_since: Option<Instant>,
    spin_last_notified: Option<Instant>,
    spin_alert_count: u32,
}

struct HostCpuProcMeta {
    agent_id: Option<String>,
    excluded_by_cmdline: bool,
}

#[derive(Default)]
struct ThreadCpuWatch {
    gpu_busy_since: Option<Instant>,
    anytime_since: Option<Instant>,
    last_alerted: Option<Instant>,
}

struct HotCpuProc {
    pid: u32,
    cpu_pct: f64,
    num_threads: u64,
    nice: i32,
}

#[derive(Default)]
pub struct WatchmanState {
    foreign_seen: HashMap<(u32, u64), Instant>,
    foreign_pid_last_alerted: HashMap<(u32, u64), Instant>,
    foreign_thread_last_alerted: HashMap<String, Instant>,
    jobs: HashMap<(Side, u64), JobWatch>,
    host_cpu_prev_at: Option<Instant>,
    host_cpu_prev_ticks: HashMap<(u32, u64), u64>,
    host_cpu_prev_un_niced_ticks: HashMap<(u32, u64), u64>,
    host_cpu_thread_cache: HashMap<(u32, u64), HostCpuProcMeta>,
    host_cpu_threads: HashMap<String, ThreadCpuWatch>,
    pub gpu_lost_notified: bool,
    alert_seq: u64,
}

/// Runs heuristics 1–3 on an applied NVML sample using live `/proc`.
pub fn observe(d: &Daemon, s: &mut State, sample: &Sample, now: Instant) {
    observe_with(d, s, sample, now, &LinuxProcProbe);
}

/// Runs heuristics 1–3 with an explicit [`ProcProbe`] (used by unit tests).
pub fn observe_with<P: ProcProbe>(
    d: &Daemon,
    s: &mut State,
    sample: &Sample,
    now: Instant,
    probe: &P,
) {
    let mut watchman = std::mem::take(&mut s.view.watchman);
    check_running_jobs(d, s, &mut watchman, sample, now, probe);
    check_foreign_processes(d, s, &mut watchman, sample, now, probe);
    s.view.watchman = watchman;
}

/// Runs heuristic 5 (`NI <= 0` off-GPU host CPU starvation watchman) on a periodic `/proc` snapshot.
pub fn observe_host_cpu(
    d: &Daemon,
    s: &mut State,
    snapshot: &procs::HostCpuSnapshot,
    now: Instant,
) {
    observe_host_cpu_with(d, s, snapshot, now, &LinuxProcProbe);
}

/// Runs heuristic 5 with an explicit [`ProcProbe`] (used by unit tests).
pub fn observe_host_cpu_with<P: ProcProbe>(
    d: &Daemon,
    s: &mut State,
    snapshot: &procs::HostCpuSnapshot,
    now: Instant,
    probe: &P,
) {
    if d.config.host_cpu_scan_interval_secs <= 0.0 || snapshot.clk_tck <= 0.0 {
        return;
    }
    let mut watchman = std::mem::take(&mut s.view.watchman);
    check_host_cpu_starvation(d, s, &mut watchman, snapshot, now, probe);
    s.view.watchman = watchman;
}

/// Heuristic 4: one-shot T3 notification when `gpu-switch` transitions into `GPU LOST`.
/// Must be called BEFORE `s.view.card.known` is replaced with `Known::Lost` so the last readable
/// sample's pre-drop telemetry is still available.
pub fn notify_gpu_lost(d: &Daemon, s: &mut State, loss: &DeviceLoss, cause: &str) {
    if s.view.watchman.gpu_lost_notified {
        return;
    }
    s.view.watchman.gpu_lost_notified = true;

    let Some(target_agent_id) = d
        .config
        .gpu_lost_notify_thread
        .as_deref()
        .and_then(normalize_t3_agent_id)
    else {
        return;
    };

    let mut running_jobs: Vec<&Job> = Vec::new();
    let mut queued_count: usize = 0;
    let mut last_finished: Option<&Job> = None;

    for job in s.sides.values().flat_map(|side| side.jobs.values()) {
        if job.is_external() {
            continue;
        }
        match job.state {
            JobState::Running | JobState::Stopping => running_jobs.push(job),
            JobState::Queued => queued_count += 1,
            _ => {
                if job.runs > 0 {
                    let take = match last_finished {
                        None => true,
                        Some(prev) => {
                            job.finished_at.unwrap_or(0.0) > prev.finished_at.unwrap_or(0.0)
                        }
                    };
                    if take {
                        last_finished = Some(job);
                    }
                }
            }
        }
    }

    let active_queue_count = running_jobs.len() + queued_count;

    // Last readable card-level pre-drop telemetry.
    let card_telemetry = match s.view.card.sample() {
        Some(sample) => {
            let power = sample
                .figures
                .power_draw
                .map(|w| format!("{w:.1} W"))
                .unwrap_or_else(|| "n/a".into());
            let temp = sample
                .figures
                .temperature
                .map(|c| format!("{c} C"))
                .unwrap_or_else(|| "n/a".into());
            let hw_thermal = sample
                .figures
                .throttle
                .as_ref()
                .map(|reasons| {
                    if reasons.iter().any(|r| r.name == "hw_thermal_slowdown") {
                        "ACTIVE"
                    } else {
                        "none"
                    }
                })
                .unwrap_or("n/a");
            format!("card pre-drop: power={power}, temp={temp}, hw_thermal_slowdown={hw_thermal}")
        }
        None => "card pre-drop: no prior readable sample".into(),
    };

    // Last running job(s) and their pre-drop telemetry.
    let job_lines: Vec<String> = if !running_jobs.is_empty() {
        running_jobs.sort_by_key(|j| (j.side, j.id));
        running_jobs
            .iter()
            .map(|job| format_job_predrop(job, "running"))
            .collect()
    } else if let Some(job) = last_finished {
        vec![format_job_predrop(job, "last finished")]
    } else {
        vec!["last job: none".into()]
    };

    let body = format!(
        "GPU LOST detected on gpu-switch (boot {}, loss #{}): {cause}. \
         Active queue: {active_queue_count} ({} running/stopping, {queued_count} queued). \
         {card_telemetry}. {}",
        loss.incarnation.boot_id,
        loss.number,
        running_jobs.len(),
        job_lines.join(" | "),
    );
    let request_id = format!(
        "gpu-switch:gpu-lost:{}:{}",
        loss.incarnation.boot_id, loss.number
    );
    d.t3.steer(
        &target_agent_id,
        request_id,
        "gpu-switch:card".into(),
        "GPU LOST".into(),
        body,
    );
}

fn format_job_predrop(job: &Job, role: &str) -> String {
    let label = job_display_label(job);
    let agent = job.spec.agent_id.as_deref().unwrap_or("unknown");
    let telem = match job.telemetry.summary() {
        Some(summary) => {
            let power = summary
                .power_watts
                .map(|f| match f.mean {
                    Some(mean) => format!("mean {mean:.1} W / peak {:.1} W", f.peak),
                    None => format!("peak {:.1} W", f.peak),
                })
                .unwrap_or_else(|| "n/a".into());
            let temp = summary
                .temperature_celsius
                .map(|f| match f.mean {
                    Some(mean) => format!("mean {mean:.0} C / peak {:.0} C", f.peak),
                    None => format!("peak {:.0} C", f.peak),
                })
                .unwrap_or_else(|| "n/a".into());
            let hw_thermal = summary
                .throttle_seconds
                .get("hw_thermal_slowdown")
                .copied()
                .unwrap_or(0.0);
            format!(
                "power={power}, temp={temp}, hw_thermal_slowdown={hw_thermal:.1}s over {:.1}s",
                summary.seconds
            )
        }
        None => "no job telemetry yet".into(),
    };
    format!(
        "{role} job {} ({label}, mode={}, agent={agent}): {telem}",
        job.handle,
        job.spec.mode.as_str()
    )
}

/// Evaluated cumulative no-utilisation budget state for one running job.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoUtilBudgetEval {
    pub expected_secs: f64,
    pub initial_cap: f64,
    pub excluded_initial: f64,
    pub excess_before: f64,
    pub before_first_compute: f64,
    pub after_first_compute: f64,
    pub countable: f64,
    pub seen_compute: bool,
    /// 0 = below 25%, 1 = >= 25%, 2 = >= 50%, 3 = >= 100%.
    pub crossed_stage: u8,
}

/// Computes countable no-utilisation against requested duration `expected_secs` (`T > 0`),
/// excluding up to `T / 8` of pre-first-compute idle time.
pub fn evaluate_no_util_budget(
    breakdown: RunNoUtilBreakdown,
    expected_secs: u64,
) -> NoUtilBudgetEval {
    let expected = expected_secs as f64;
    let initial_cap = expected / 8.0;
    let excluded_initial = breakdown.before_first_compute.min(initial_cap);
    let excess_before = (breakdown.before_first_compute - initial_cap).max(0.0);
    let countable = excess_before + breakdown.after_first_compute;
    let crossed_stage = if countable >= expected {
        3
    } else if countable >= 0.50 * expected {
        2
    } else if countable >= 0.25 * expected {
        1
    } else {
        0
    };
    NoUtilBudgetEval {
        expected_secs: expected,
        initial_cap,
        excluded_initial,
        excess_before,
        before_first_compute: breakdown.before_first_compute,
        after_first_compute: breakdown.after_first_compute,
        countable,
        seen_compute: breakdown.seen_compute,
        crossed_stage,
    }
}

/// Checks cumulative no-utilisation budget stages (25%, 50%, 100% of requested duration) for a
/// single running job (local or external). Returns `true` when the job's warned stage advances
/// and should be persisted.
pub fn check_job_no_util_budget(d: &Daemon, job: &mut Job, now_ts: f64) -> bool {
    check_job_no_util_budget_with_pids(d, job, now_ts, None)
}

fn check_job_no_util_budget_with_pids(
    d: &Daemon,
    job: &mut Job,
    now_ts: f64,
    extra_gpu_pids: Option<&BTreeMap<u32, Option<u64>>>,
) -> bool {
    if job.state != JobState::Running
        || job.retention.is_some()
        || job.kill.is_some()
        || job.end_reason.is_some()
        || job.gate_waiting()
    {
        return false;
    }
    let Some(expected_secs) = crate::estimate::seconds(job.spec.expected_runtime_secs) else {
        return false;
    };
    if job.no_util_budget_warned_run != job.runs {
        job.no_util_budget_warned_run = job.runs;
        job.no_util_budget_stage = 0;
    }
    let Some(timing) = job.timing.as_ref() else {
        return false;
    };
    let eval = evaluate_no_util_budget(timing.run_no_util_breakdown(), expected_secs);
    if eval.crossed_stage <= job.no_util_budget_stage {
        return false;
    }

    let (kind, pct, stage_label) = match eval.crossed_stage {
        1 => (AlertKind::NoUtilBudget25, 25u8, "1/3 (25%)"),
        2 => (AlertKind::NoUtilBudget50, 50u8, "2/3 (50%)"),
        _ => (AlertKind::NoUtilBudget100, 100u8, "3/3 (100%)"),
    };
    let sample_at = timing
        .last_compute_at()
        .unwrap_or_else(super::state::monotonic_ns);
    let run_gpu_secs = timing.current_run_gpu_seconds(sample_at);

    let grace_detail = if eval.seen_compute {
        if eval.excess_before > 0.0 {
            format!(
                "initial grace excluded {:.1}s (T/8 cap {:.1}s; {:.1}s idle before first compute left {:.1}s excess, plus {:.1}s idle after first compute; first GPU compute observed)",
                eval.excluded_initial,
                eval.initial_cap,
                eval.before_first_compute,
                eval.excess_before,
                eval.after_first_compute,
            )
        } else {
            format!(
                "initial grace excluded {:.1}s (T/8 cap {:.1}s; {:.1}s idle after first compute; first GPU compute observed)",
                eval.excluded_initial,
                eval.initial_cap,
                eval.after_first_compute,
            )
        }
    } else {
        format!(
            "initial grace excluded {:.1}s (T/8 cap {:.1}s; {:.1}s total idle before first compute; no GPU compute observed yet)",
            eval.excluded_initial,
            eval.initial_cap,
            eval.before_first_compute,
        )
    };
    let device = job.assigned_gpu.as_deref().unwrap_or("local");
    let pids_part = if !job.is_external() {
        let mut live_pids: BTreeMap<u32, Option<u64>> = BTreeMap::new();
        for gp in &job.gpu_processes {
            live_pids.insert(gp.pid, gp.bytes);
        }
        if let Some(extra) = extra_gpu_pids {
            for (&pid, &bytes) in extra {
                live_pids.entry(pid).or_insert(bytes);
            }
        }
        format!(
            "; live PID(s): [{}]",
            format_live_pids(&live_pids, job.pid_host)
        )
    } else {
        String::new()
    };
    let text = format!(
        "no-utilisation budget warning {stage_label}: countable no_utilisation reached {:.1}s / {expected_secs}s requested ({:.0}%); \
         {grace_detail}; current run gpu_seconds={run_gpu_secs:.1}s; device={device}{pids_part}. \
         Move off-GPU or CPU work outside the GPU lease, yield or release the GPU between GPU phases, or cancel with `gpu-run cancel {}`.",
        eval.countable,
        (eval.countable / eval.expected_secs) * 100.0,
        job.handle,
    );

    job.no_util_budget_warned_run = job.runs;
    job.no_util_budget_stage = eval.crossed_stage;
    job.cached_terminal_json = None;
    upsert_job_alert(job, kind, text.clone(), now_ts);
    steer_job(
        d,
        job,
        format!("gpu-switch:no-util-budget:{}:{}:{pct}", job.handle, job.runs),
        text,
    );
    true
}

/// Heuristics 2, 3 & 6: cumulative no-utilisation budget warnings, stuck/orphaned leased jobs,
/// and infinite-spin GPU hangs.
fn check_running_jobs<P: ProcProbe>(
    d: &Daemon,
    s: &mut State,
    watchman: &mut WatchmanState,
    sample: &Sample,
    now: Instant,
    probe: &P,
) {
    let compute_map: HashMap<u32, Option<u64>> = sample.compute.iter().copied().collect();
    let parents = &s.view.parents;
    let births = &s.view.births;
    let now_ts = now_unix();

    let mut active_keys: HashSet<(Side, u64)> = HashSet::new();
    let mut persist_needed = false;

    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.state != JobState::Running {
            continue;
        }
        let key = (job.side, job.id);
        active_keys.insert(key);
        if job.is_external() {
            // Keep external running jobs' WatchmanState alive across local NVML polls;
            // external jobs are evaluated by `check_external_spin_hang` on incoming telemetry.
            continue;
        }
        let watch = watchman.jobs.entry(key).or_default();
        if watch.run != job.runs {
            *watch = JobWatch {
                run: job.runs,
                ..JobWatch::default()
            };
        }

        if watch.initial_root_ppid.is_none() {
            watch.initial_root_ppid = job.pid_host.and_then(|root| parents.get(&root).copied());
        }

        // Maintain live GPU PIDs seen during this grant so orphaned children remain attributable.
        watch.last_gpu_pids.retain(|&(pid, birth), _| {
            compute_map.contains_key(&pid)
                && (birth == 0 || births.get(&pid).is_none_or(|&b| b == birth))
        });
        for gp in &job.gpu_processes {
            let birth = if gp.birth != 0 {
                gp.birth
            } else {
                births.get(&gp.pid).copied().unwrap_or(0)
            };
            watch.last_gpu_pids.insert((gp.pid, birth), gp.bytes);
        }

        let mut live_gpu_pids: BTreeMap<u32, Option<u64>> = BTreeMap::new();
        for gp in &job.gpu_processes {
            live_gpu_pids.insert(gp.pid, gp.bytes);
        }
        for (&(pid, _), &bytes) in &watch.last_gpu_pids {
            live_gpu_pids
                .entry(pid)
                .or_insert_with(|| compute_map.get(&pid).copied().flatten().or(bytes));
        }

        // --- Heuristic 6: Cumulative no-utilisation budget warnings (25% / 50% / 100%) ---
        if check_job_no_util_budget_with_pids(d, job, now_ts, Some(&live_gpu_pids)) {
            persist_needed = true;
        }

        if job.starting()
            || job.retention.is_some()
            || job.kill.is_some()
            || job.end_reason.is_some()
            || job.gate_waiting()
        {
            watch.stuck_low_since = None;
            watch.spin_since = None;
            continue;
        }

        let mut owned = job_owned_pids(job, parents, births);
        for gp in &job.gpu_processes {
            owned.insert(gp.pid);
        }
        for &(pid, _) in watch.last_gpu_pids.keys() {
            owned.insert(pid);
        }

        let own_sm: u32 = owned
            .iter()
            .filter_map(|pid| sample.utilisation.get(pid))
            .map(|u| u.sm)
            .fold(0u32, u32::saturating_add);
        let own_mem: u32 = owned
            .iter()
            .filter_map(|pid| sample.utilisation.get(pid))
            .map(|u| u.memory)
            .fold(0u32, u32::saturating_add);
        let contended = own_sm == 0 && super::poller::is_contended(sample, &owned);

        let idle30_broken = job
            .violations
            .iter()
            .any(|v| v.rule == crate::protocol::Rule::IdleCompute30 && v.run == job.runs);

        // --- Heuristic 2: Stuck / orphaned leased-job re-escalation ---
        let renotify = secs(d.config.stuck_job_renotify_secs);
        let mut orphaned_futex: Vec<(u32, String)> = Vec::new();
        if own_sm < STUCK_SM_THRESHOLD && !contended {
            let root_alive = job.pid_host.is_some_and(|root| match job.process_started {
                Some(birth) => births.get(&root) == Some(&birth),
                None => births.contains_key(&root),
            });
            let root_ppid = job.pid_host.and_then(|root| parents.get(&root).copied());
            let root_orphaned = (job.pid_host.is_some() && !root_alive)
                || root_ppid.is_some_and(|pp| {
                    probe.is_init_or_systemd(pp)
                        && (watch.initial_root_ppid.is_some_and(|init_pp| init_pp != pp)
                            || idle30_broken)
                });

            for &gpid in live_gpu_pids.keys() {
                let gpid_ppid = parents.get(&gpid).copied();
                let child_orphaned =
                    job.pid_host != Some(gpid) && gpid_ppid.is_some_and(|pp| probe.is_init_or_systemd(pp));
                if child_orphaned || root_orphaned {
                    let wchan = probe.wchan(gpid).or_else(|| {
                        if root_alive {
                            job.pid_host.and_then(|r| probe.wchan(r))
                        } else {
                            None
                        }
                    });
                    if let Some(w) = wchan.filter(|w| w.contains("futex")) {
                        orphaned_futex.push((gpid, w));
                    }
                }
            }

            if orphaned_futex.is_empty() && live_gpu_pids.is_empty() && root_orphaned && root_alive {
                if let Some(root) = job.pid_host {
                    if let Some(w) = probe.wchan(root).filter(|w| w.contains("futex")) {
                        orphaned_futex.push((root, w));
                    }
                }
            }
        }

        if !orphaned_futex.is_empty() {
            if watch
                .orphan_last_notified
                .is_none_or(|prev| now.saturating_duration_since(prev) >= renotify)
            {
                watch.orphan_last_notified = Some(now);
                watch.stuck_last_notified = Some(now);
                watch.orphan_alert_count += 1;
                let pid_desc = orphaned_futex
                    .iter()
                    .map(|(pid, wchan)| format!("{pid} (wchan={wchan})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let kill_cmd = format_kill_cmd(&live_gpu_pids, &orphaned_futex, job.pid_host);
                let text = format!(
                    "orphaned/reparented GPU job blocked in futex at {own_sm}% SM: live GPU PID(s) [{pid_desc}]. \
                     Run `{kill_cmd}` (or `gpu-run cancel {}`) to release the GPU.",
                    job.handle
                );
                upsert_job_alert(job, AlertKind::StuckOrphaned, text.clone(), now_ts);
                steer_job(
                    d,
                    job,
                    format!(
                        "gpu-switch:stuck-orphan:{}:{}:{}",
                        job.handle, job.runs, watch.orphan_alert_count
                    ),
                    text,
                );
            }
        }

        if own_sm >= STUCK_SM_THRESHOLD || contended {
            watch.stuck_low_since = None;
        } else if idle30_broken {
            let low_since = *watch.stuck_low_since.get_or_insert(now);
            let anchor = watch.stuck_last_notified.unwrap_or(low_since);
            if now.saturating_duration_since(anchor) >= renotify {
                watch.stuck_last_notified = Some(now);
                watch.stuck_alert_count += 1;
                let stuck_secs = now.saturating_duration_since(low_since).as_secs();
                let pids_list = format_live_pids(&live_gpu_pids, job.pid_host);
                let kill_cmd = format_kill_cmd(&live_gpu_pids, &[], job.pid_host);
                let text = format!(
                    "leased job remains stuck at {own_sm}% SM for {stuck_secs}s past idle_compute_30; \
                     live GPU PID(s): [{pids_list}]. Inspect or run `{kill_cmd}` (or `gpu-run cancel {}`).",
                    job.handle
                );
                upsert_job_alert(job, AlertKind::StuckOrphaned, text.clone(), now_ts);
                steer_job(
                    d,
                    job,
                    format!(
                        "gpu-switch:stuck-idle:{}:{}:{}",
                        job.handle, job.runs, watch.stuck_alert_count
                    ),
                    text,
                );
            }
        }

        // --- Heuristic 3: Infinite-spin GPU hang detector ---
        let card_sm = sample.figures.utilization.unwrap_or(0);
        let card_mem = sample.figures.memory_utilization.unwrap_or(0);
        let high_sm =
            own_sm >= SPIN_SM_THRESHOLD || (job.spec.mode == Mode::Exclusive && card_sm >= SPIN_SM_THRESHOLD);
        let low_dram = own_mem <= SPIN_DRAM_THRESHOLD && card_mem <= SPIN_DRAM_THRESHOLD;

        if high_sm && low_dram {
            let spin_since = *watch.spin_since.get_or_insert(now);
            let spin_secs = now.saturating_duration_since(spin_since).as_secs_f64();
            if let Some(summary) = job.telemetry.summary() {
                let mem_p90 = summary.memory_utilization.and_then(|f| f.p90);
                let proc_mem_p90 = summary.process_memory_utilization.and_then(|f| f.p90);
                let mean_power = summary
                    .power_watts
                    .and_then(|f| f.mean)
                    .or(sample.figures.power_draw);
                let dram_flat = mem_p90.is_some_and(|p| p <= SPIN_DRAM_THRESHOLD as f64)
                    && proc_mem_p90.is_some_and(|p| p <= SPIN_DRAM_THRESHOLD as f64);

                let cond_low_power = dram_flat
                    && spin_secs >= d.config.infinite_spin_secs
                    && mean_power.is_some_and(|w| w < d.config.infinite_spin_power_watts);
                let cond_over_expected = dram_flat
                    && spin_secs >= SPIN_OVER_EXPECTED_MIN_SECS
                    && job.spec.expected_runtime_secs.is_some_and(|exp| {
                        exp > 0 && spin_secs >= SPIN_OVER_EXPECTED_MULTIPLIER * (exp as f64)
                    });

                if cond_low_power || cond_over_expected {
                    let spin_renotify = secs(d.config.infinite_spin_renotify_secs);
                    if watch
                        .spin_last_notified
                        .is_none_or(|prev| now.saturating_duration_since(prev) >= spin_renotify)
                    {
                        watch.spin_last_notified = Some(now);
                        watch.spin_alert_count += 1;
                        let power_str = mean_power
                            .map(|w| format!("{w:.0} W"))
                            .unwrap_or_else(|| "n/a".into());
                        let expected_str = job
                            .spec
                            .expected_runtime_secs
                            .map(|e| format!(" (expected {e}s)"))
                            .unwrap_or_default();
                        let pids_list = format_live_pids(&live_gpu_pids, job.pid_host);
                        let kill_cmd = format_kill_cmd(&live_gpu_pids, &[], job.pid_host);
                        let text = format!(
                            "suspected infinite-spin GPU hang: {own_sm}% SM (card {card_sm}%), \
                             DRAM p90={:.0}% (proc p90={:.0}%), mean power={power_str} for {:.0}s{expected_str}; \
                             live GPU PID(s): [{pids_list}]. Run `{kill_cmd}` or `gpu-run cancel {}`.",
                            mem_p90.unwrap_or(0.0),
                            proc_mem_p90.unwrap_or(0.0),
                            spin_secs,
                            job.handle,
                        );
                        upsert_job_alert(job, AlertKind::InfiniteSpinHang, text.clone(), now_ts);
                        // Never suppressed by cluster cooldown: steer directly.
                        steer_job(
                            d,
                            job,
                            format!(
                                "gpu-switch:infinite-spin:{}:{}:{}",
                                job.handle, job.runs, watch.spin_alert_count
                            ),
                            text,
                        );
                    }
                }
            }
        } else {
            watch.spin_since = None;
        }
    }

    watchman.jobs.retain(|k, _| active_keys.contains(k));
    if persist_needed {
        d.keep();
    }
}

/// Host-evaluated Heuristic 3 (infinite-spin GPU hang) for an external/remote running job using
/// raw telemetry received from the remote provider. Never trusts remote-generated alerts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_external_spin_hang(
    d: &Daemon,
    job: &mut Job,
    watchman: &mut WatchmanState,
    figures: &crate::gpu::Figures,
    own_sm: u32,
    own_mem: u32,
    now: Instant,
    now_ts: f64,
    device_label: &str,
) -> bool {
    if job.state != JobState::Running || !job.is_external() {
        return false;
    }
    let key = (job.side, job.id);
    let watch = watchman.jobs.entry(key).or_default();
    if watch.run != job.runs {
        *watch = JobWatch {
            run: job.runs,
            ..JobWatch::default()
        };
    }

    if job.retention.is_some()
        || job.kill.is_some()
        || job.end_reason.is_some()
        || job.gate_waiting()
    {
        watch.spin_since = None;
        return false;
    }

    let card_sm = figures.utilization.unwrap_or(0);
    let card_mem = figures.memory_utilization.unwrap_or(0);
    let high_sm =
        own_sm >= SPIN_SM_THRESHOLD || (job.spec.mode == Mode::Exclusive && card_sm >= SPIN_SM_THRESHOLD);
    let low_dram = figures.memory_utilization.is_some()
        && own_mem <= SPIN_DRAM_THRESHOLD
        && card_mem <= SPIN_DRAM_THRESHOLD;

    if high_sm && low_dram {
        let spin_since = *watch.spin_since.get_or_insert(now);
        let spin_secs = now.saturating_duration_since(spin_since).as_secs_f64();
        if let Some(summary) = job.telemetry.summary() {
            let mem_p90 = summary.memory_utilization.and_then(|f| f.p90);
            let proc_mem_p90 = summary.process_memory_utilization.and_then(|f| f.p90);
            let mean_power = summary
                .power_watts
                .and_then(|f| f.mean)
                .or(figures.power_draw);
            let dram_flat = mem_p90.is_some_and(|p| p <= SPIN_DRAM_THRESHOLD as f64)
                && proc_mem_p90.is_none_or(|p| p <= SPIN_DRAM_THRESHOLD as f64);

            let cond_low_power = dram_flat
                && spin_secs >= d.config.infinite_spin_secs
                && mean_power.is_some_and(|w| w < d.config.infinite_spin_power_watts);
            let cond_over_expected = dram_flat
                && spin_secs >= SPIN_OVER_EXPECTED_MIN_SECS
                && job.spec.expected_runtime_secs.is_some_and(|exp| {
                    exp > 0 && spin_secs >= SPIN_OVER_EXPECTED_MULTIPLIER * (exp as f64)
                });

            if cond_low_power || cond_over_expected {
                let spin_renotify = secs(d.config.infinite_spin_renotify_secs);
                if watch
                    .spin_last_notified
                    .is_none_or(|prev| now.saturating_duration_since(prev) >= spin_renotify)
                {
                    watch.spin_last_notified = Some(now);
                    watch.spin_alert_count += 1;
                    let power_str = mean_power
                        .map(|w| format!("{w:.0} W"))
                        .unwrap_or_else(|| "n/a".into());
                    let expected_str = job
                        .spec
                        .expected_runtime_secs
                        .map(|e| format!(" (expected {e}s)"))
                        .unwrap_or_default();
                    let text = format!(
                        "suspected infinite-spin GPU hang on {device_label}: {own_sm}% SM (card {card_sm}%), \
                         DRAM p90={:.0}%, mean power={power_str} for {:.0}s{expected_str}. \
                         Run `gpu-run cancel {}` to release the remote GPU.",
                        mem_p90.unwrap_or(0.0),
                        spin_secs,
                        job.handle,
                    );
                    job.cached_terminal_json = None;
                    upsert_job_alert(job, AlertKind::InfiniteSpinHang, text.clone(), now_ts);
                    // Never suppressed by cluster cooldown: steer directly.
                    steer_job(
                        d,
                        job,
                        format!(
                            "gpu-switch:infinite-spin:{}:{}:{}",
                            job.handle, job.runs, watch.spin_alert_count
                        ),
                        text,
                    );
                    return true;
                }
            }
        }
    } else {
        watch.spin_since = None;
    }
    false
}

/// Heuristic 1: unmanaged / foreign GPU compute process detection + T3 steering.
fn check_foreign_processes<P: ProcProbe>(
    d: &Daemon,
    s: &State,
    watchman: &mut WatchmanState,
    sample: &Sample,
    now: Instant,
    probe: &P,
) {
    let parents = &s.view.parents;
    let births = &s.view.births;

    let mut managed: HashSet<u32> = HashSet::new();
    for job in s.sides.values().flat_map(|side| side.jobs.values()) {
        if job.is_external() || !matches!(job.state, JobState::Running | JobState::Stopping) {
            continue;
        }
        managed.extend(job_owned_pids(job, parents, births));
        for gp in &job.gpu_processes {
            managed.insert(gp.pid);
        }
        if let Some(watch) = watchman.jobs.get(&(job.side, job.id)) {
            for &(pid, _) in watch.last_gpu_pids.keys() {
                managed.insert(pid);
            }
        }
    }
    managed.extend(s.tree(s.ninfer.host_pid));

    let graphics: HashSet<u32> = sample.graphics.iter().map(|(p, _)| *p).collect();
    let mut foreign: HashMap<(u32, u64), Option<u64>> = HashMap::new();
    for &(pid, mem) in &sample.compute {
        if mem == Some(0) {
            continue;
        }
        if managed.contains(&pid) {
            continue;
        }
        if graphics.contains(&pid) && !sample.computing.contains(&pid) {
            continue;
        }
        let birth = births.get(&pid).copied().unwrap_or(0);
        foreign.insert((pid, birth), mem);
    }

    watchman.foreign_seen.retain(|k, _| foreign.contains_key(k));
    watchman
        .foreign_pid_last_alerted
        .retain(|k, _| foreign.contains_key(k));

    let grace = secs(d.config.foreign_gpu_grace_secs);
    let cooldown = secs(d.config.foreign_gpu_alert_cooldown_secs);
    watchman
        .foreign_thread_last_alerted
        .retain(|_, prev| now.saturating_duration_since(*prev) < cooldown);

    let mut by_thread: BTreeMap<String, Vec<(u32, u64, Option<u64>, u64, String)>> = BTreeMap::new();
    let mut keys: Vec<(u32, u64)> = foreign.keys().copied().collect();
    keys.sort_unstable();

    for key in keys {
        let first_seen = *watchman.foreign_seen.entry(key).or_insert(now);
        let age = now.saturating_duration_since(first_seen);
        if age < grace {
            continue;
        }
        if watchman
            .foreign_pid_last_alerted
            .get(&key)
            .is_some_and(|prev| now.saturating_duration_since(*prev) < cooldown)
        {
            continue;
        }

        let (pid, birth) = key;
        let mem = foreign[&key];
        let cmdline = truncate_text(&probe.cmdline(pid), CMDLINE_MAX_CHARS);

        match probe.thread_id_for_pid(pid, parents) {
            Some(agent_id) if t3_thread_id(&agent_id).is_some() => {
                by_thread
                    .entry(agent_id)
                    .or_default()
                    .push((pid, birth, mem, age.as_secs(), cmdline));
            }
            _ => {
                watchman.foreign_pid_last_alerted.insert(key, now);
                let vram = format_vram(mem);
                eprintln!(
                    "gpu-switch: watchman: persistent unmanaged GPU process pid={pid} ({vram}, {}s, no T3 thread): {cmdline}",
                    age.as_secs()
                );
            }
        }
    }

    for (agent_id, entries) in by_thread {
        if watchman
            .foreign_thread_last_alerted
            .get(&agent_id)
            .is_some_and(|prev| now.saturating_duration_since(*prev) < cooldown)
        {
            continue;
        }
        watchman
            .foreign_thread_last_alerted
            .insert(agent_id.clone(), now);
        for &(pid, birth, _, _, _) in &entries {
            watchman.foreign_pid_last_alerted.insert((pid, birth), now);
        }
        watchman.alert_seq += 1;

        let tid = t3_thread_id(&agent_id).unwrap_or("unknown");
        let first_pid = entries[0].0;
        let proc_list = entries
            .iter()
            .map(|(pid, _, mem, age, cmd)| {
                format!("pid={pid} ({}, {age}s): `{cmd}`", format_vram(*mem))
            })
            .collect::<Vec<_>>()
            .join("; ");
        let body = format!(
            "Unmanaged GPU process(es) running outside gpu-switch leases: {proc_list}. \
             Fix: pass `CUDA_VISIBLE_DEVICES=\"\"` for host/CPU commands and pytest, \
             or acquire a GPU lease via `tools.gpu_admitted` / `tools.kernel_testing` (`gpu-run`)."
        );
        d.t3.steer(
            &agent_id,
            format!("gpu-switch:foreign-gpu:{tid}:{}", watchman.alert_seq),
            format!("foreign:{first_pid}"),
            "unmanaged GPU process".into(),
            body,
        );
    }
}

fn is_excluded_daemon_comm(comm: &str) -> bool {
    EXCLUDED_DAEMON_COMMS.contains(&comm) || comm.starts_with("language_server")
}

fn is_excluded_daemon_cmdline(cmdline: &str) -> bool {
    let mut tokens = cmdline.split_whitespace();
    let Some(first) = tokens.next() else {
        return false;
    };
    let basename = first.rsplit('/').next().unwrap_or(first);
    if is_excluded_daemon_comm(basename) {
        return true;
    }
    if matches!(basename, "node" | "node-MainThread" | "bun" | "deno") {
        for arg in tokens.take(3) {
            if arg.contains("/t3code/")
                || arg.ends_with("/t3code")
                || arg.contains("/claude-code/")
                || arg.contains("@anthropic-ai/claude-code")
                || arg.contains("/codex/")
                || arg.ends_with("/codex")
            {
                return true;
            }
        }
    }
    false
}

/// Heuristic 5: detect sustained `NI <= 0` off-GPU host CPU starvation by T3 agent threads.
fn check_host_cpu_starvation<P: ProcProbe>(
    d: &Daemon,
    s: &State,
    watchman: &mut WatchmanState,
    snapshot: &procs::HostCpuSnapshot,
    now: Instant,
    probe: &P,
) {
    let mut next_ticks: HashMap<(u32, u64), u64> = HashMap::with_capacity(snapshot.procs.len());
    for p in &snapshot.procs {
        next_ticks.insert((p.pid, p.birth), p.cpu_ticks);
    }

    let prev_at = match watchman.host_cpu_prev_at {
        Some(prev) => prev,
        None => {
            watchman.host_cpu_prev_at = Some(now);
            watchman.host_cpu_prev_ticks = next_ticks;
            return;
        }
    };
    let dt = now.saturating_duration_since(prev_at).as_secs_f64();
    if dt < HOST_CPU_MIN_DT_SECS {
        return;
    }
    if dt > HOST_CPU_MAX_DT_SECS {
        // Long gap (e.g. suspend/clock jump): reset baseline and sustained timers cleanly.
        watchman.host_cpu_prev_at = Some(now);
        watchman.host_cpu_prev_ticks = next_ticks;
        watchman.host_cpu_prev_un_niced_ticks.clear();
        for watch in watchman.host_cpu_threads.values_mut() {
            watch.gpu_busy_since = None;
            watch.anytime_since = None;
        }
        return;
    }

    let mut managed: HashSet<u32> = HashSet::new();
    let mut local_gpu_active = false;
    for job in s.sides.values().flat_map(|side| side.jobs.values()) {
        if job.is_external() || !matches!(job.state, JobState::Running | JobState::Stopping) {
            continue;
        }
        local_gpu_active = true;
        managed.extend(job_owned_pids(job, &snapshot.parents, &snapshot.births));
        for gp in &job.gpu_processes {
            managed.insert(gp.pid);
        }
        if let Some(watch) = watchman.jobs.get(&(job.side, job.id)) {
            for &(pid, _) in watch.last_gpu_pids.keys() {
                managed.insert(pid);
            }
        }
    }
    if let Some(ninfer_pid) = s.ninfer.host_pid {
        managed.extend(procs::tree(ninfer_pid, &snapshot.parents));
    }

    let denom = snapshot.clk_tck * dt;
    let mut next_un_niced_ticks: HashMap<(u32, u64), u64> = HashMap::new();
    let mut by_thread: BTreeMap<String, Vec<HotCpuProc>> = BTreeMap::new();

    for p in &snapshot.procs {
        if p.nice > 0 || p.policy == procs::SCHED_IDLE_POLICY {
            continue;
        }
        if managed.contains(&p.pid) || is_excluded_daemon_comm(&p.comm) {
            continue;
        }
        let key = (p.pid, p.birth);
        let Some(&prev_ticks) = watchman.host_cpu_prev_ticks.get(&key) else {
            continue;
        };
        let raw_cpu_pct = (p.cpu_ticks.saturating_sub(prev_ticks) as f64 / denom) * 100.0;
        if !raw_cpu_pct.is_finite() || raw_cpu_pct < HOST_CPU_CANDIDATE_MIN_PCT {
            continue;
        }

        // For multi-threaded processes whose main thread is `NI <= 0`, avoid false positives on
        // processes that push CPU work onto `nice > 0` or `SCHED_IDLE` worker threads.
        let cpu_pct = if p.num_threads > 1 {
            match probe.task_cpu_breakdown(p.pid) {
                Some(tb) if tb.has_niced_or_idle_threads => {
                    let prev_un_niced = watchman.host_cpu_prev_un_niced_ticks.get(&key).copied();
                    next_un_niced_ticks.insert(key, tb.un_niced_ticks);
                    match prev_un_niced {
                        Some(prev) if tb.un_niced_ticks >= prev => {
                            let delta_pct = ((tb.un_niced_ticks - prev) as f64 / denom) * 100.0;
                            delta_pct.min(raw_cpu_pct)
                        }
                        _ if tb.total_ticks > 0 => {
                            raw_cpu_pct * (tb.un_niced_ticks as f64 / tb.total_ticks as f64)
                        }
                        _ => 0.0,
                    }
                }
                _ => raw_cpu_pct,
            }
        } else {
            raw_cpu_pct
        };
        if !cpu_pct.is_finite() || cpu_pct < HOST_CPU_CANDIDATE_MIN_PCT {
            continue;
        }

        let meta = watchman.host_cpu_thread_cache.entry(key).or_insert_with(|| {
            let agent_id = probe
                .thread_id_for_pid(p.pid, &snapshot.parents)
                .filter(|id| t3_thread_id(id).is_some());
            let excluded_by_cmdline = if agent_id.is_some() {
                is_excluded_daemon_cmdline(&probe.cmdline(p.pid))
            } else {
                false
            };
            HostCpuProcMeta {
                agent_id,
                excluded_by_cmdline,
            }
        });
        if meta.excluded_by_cmdline {
            continue;
        }
        let Some(agent_id) = meta.agent_id.as_ref() else {
            continue;
        };
        by_thread.entry(agent_id.clone()).or_default().push(HotCpuProc {
            pid: p.pid,
            cpu_pct,
            num_threads: p.num_threads,
            nice: p.nice,
        });
    }

    // Update tick baselines and prune caches to live processes.
    watchman.host_cpu_prev_at = Some(now);
    watchman.host_cpu_prev_ticks = next_ticks;
    watchman.host_cpu_prev_un_niced_ticks = next_un_niced_ticks;
    watchman
        .host_cpu_thread_cache
        .retain(|&(pid, birth), _| snapshot.births.get(&pid) == Some(&birth));

    let cooldown = secs(d.config.host_cpu_alert_cooldown_secs);
    let busy_dur = secs(d.config.host_cpu_gpu_busy_secs);
    let anytime_dur = secs(d.config.host_cpu_anytime_secs);

    // Clear sustained timers for threads that are no longer hot on this scan.
    for (agent_id, watch) in watchman.host_cpu_threads.iter_mut() {
        if !by_thread.contains_key(agent_id) {
            watch.gpu_busy_since = None;
            watch.anytime_since = None;
        }
    }

    for (agent_id, mut entries) in by_thread {
        let total_cpu_pct: f64 = entries.iter().map(|e| e.cpu_pct).sum();
        let total_threads: u64 = entries.iter().map(|e| e.num_threads).sum();
        let watch = watchman.host_cpu_threads.entry(agent_id.clone()).or_default();

        if local_gpu_active && total_cpu_pct >= d.config.host_cpu_gpu_busy_pct {
            watch.gpu_busy_since.get_or_insert(prev_at);
        } else {
            watch.gpu_busy_since = None;
        }
        if total_cpu_pct >= d.config.host_cpu_anytime_pct {
            watch.anytime_since.get_or_insert(prev_at);
        } else {
            watch.anytime_since = None;
        }

        let busy_elapsed = watch
            .gpu_busy_since
            .map(|since| now.saturating_duration_since(since))
            .filter(|&dur| local_gpu_active && dur >= busy_dur);
        let anytime_elapsed = watch
            .anytime_since
            .map(|since| now.saturating_duration_since(since))
            .filter(|&dur| dur >= anytime_dur);

        let (reason, elapsed_secs) = match (busy_elapsed, anytime_elapsed) {
            (Some(b), _) => ("while a local GPU job is running", b.as_secs()),
            (None, Some(a)) => ("host CPU overload", a.as_secs()),
            (None, None) => continue,
        };

        if watch
            .last_alerted
            .is_some_and(|prev| now.saturating_duration_since(prev) < cooldown)
        {
            continue;
        }
        watch.last_alerted = Some(now);
        watchman.alert_seq += 1;

        entries.sort_by(|a, b| {
            b.cpu_pct
                .total_cmp(&a.cpu_pct)
                .then_with(|| a.pid.cmp(&b.pid))
        });
        let first_pid = entries[0].pid;
        let renice_pids = entries
            .iter()
            .take(HOST_CPU_MAX_PIDS_IN_RENICE)
            .map(|e| e.pid.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let mut proc_parts: Vec<String> = entries
            .iter()
            .take(HOST_CPU_MAX_PROCS_IN_MSG)
            .map(|e| {
                let cmd = truncate_text(&probe.cmdline(e.pid), CMDLINE_MAX_CHARS);
                format!(
                    "pid={} ({:.0}% CPU, {} threads, NI={}): `{cmd}`",
                    e.pid, e.cpu_pct, e.num_threads, e.nice
                )
            })
            .collect();
        if entries.len() > HOST_CPU_MAX_PROCS_IN_MSG {
            proc_parts.push(format!(
                "(+{} more PID(s))",
                entries.len() - HOST_CPU_MAX_PROCS_IN_MSG
            ));
        }

        let tid = t3_thread_id(&agent_id).unwrap_or("unknown");
        let body = format!(
            "Off-GPU NI<=0 CPU starvation ({reason}): {:.0}% total CPU across {} PID(s) / {} thread(s) for {}s: {}. \
             Immediate fix: `renice -n 19 -p {renice_pids}` and `chrt -i -p 0 {first_pid}` (or stop runaway processes). \
             Launch fix: prefix off-GPU scripts/builds with `chrt -i 0 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ...` \
             and scope `pytest` to targeted test files instead of whole-repo runs.",
            total_cpu_pct,
            entries.len(),
            total_threads,
            elapsed_secs,
            proc_parts.join("; "),
        );
        d.t3.steer(
            &agent_id,
            format!("gpu-switch:host-cpu:{tid}:{}", watchman.alert_seq),
            format!("host-cpu:{first_pid}"),
            "NI<=0 host CPU starvation".into(),
            body,
        );
    }

    watchman.host_cpu_threads.retain(|_, watch| {
        watch.gpu_busy_since.is_some()
            || watch.anytime_since.is_some()
            || watch
                .last_alerted
                .is_some_and(|prev| now.saturating_duration_since(prev) < cooldown)
    });
}

fn job_owned_pids(
    job: &Job,
    parents: &HashMap<u32, u32>,
    births: &HashMap<u32, u64>,
) -> HashSet<u32> {
    let Some(root) = job.pid_host else {
        return HashSet::new();
    };
    match job.process_started {
        Some(birth) if births.get(&root) == Some(&birth) => procs::job_tree(root, parents),
        Some(_) => HashSet::new(),
        None => procs::job_tree(root, parents),
    }
}

fn job_display_label(job: &Job) -> String {
    job.spec
        .identity
        .as_ref()
        .map(|id| id.default_label())
        .or_else(|| job.label.clone())
        .unwrap_or_else(|| job.handle.clone())
}

fn steer_job(d: &Daemon, job: &Job, request_id: String, body: String) {
    let Some(agent_id) = job.spec.agent_id.as_deref() else {
        return;
    };
    if t3_thread_id(agent_id).is_none() {
        return;
    }
    d.t3.steer(
        agent_id,
        request_id,
        job.handle.clone(),
        job_display_label(job),
        body,
    );
}

fn upsert_job_alert(job: &mut Job, kind: AlertKind, text: String, now_ts: f64) {
    job.alerts_fired.insert(kind);
    if let Some(existing) = job.alerts.iter_mut().find(|a| a.kind == kind) {
        existing.count = existing.count.saturating_add(1);
        existing.text = text;
        existing.at = now_ts;
    } else {
        job.alerts.push(JobAlert {
            kind,
            text,
            at: now_ts,
            count: 1,
        });
    }
}

fn format_vram(mem: Option<u64>) -> String {
    match mem {
        Some(bytes) => format!("{:.0} MiB", bytes as f64 / MIB),
        None => "unknown VRAM".into(),
    }
}

fn format_live_pids(live_gpu_pids: &BTreeMap<u32, Option<u64>>, root: Option<u32>) -> String {
    if !live_gpu_pids.is_empty() {
        live_gpu_pids
            .iter()
            .map(|(pid, mem)| format!("{pid} ({})", format_vram(*mem)))
            .collect::<Vec<_>>()
            .join(", ")
    } else if let Some(r) = root {
        format!("{r} (root)")
    } else {
        "none".into()
    }
}

fn format_kill_cmd(
    live_gpu_pids: &BTreeMap<u32, Option<u64>>,
    orphaned: &[(u32, String)],
    root: Option<u32>,
) -> String {
    let mut pids: Vec<u32> = if !live_gpu_pids.is_empty() {
        live_gpu_pids.keys().copied().collect()
    } else if !orphaned.is_empty() {
        orphaned.iter().map(|(p, _)| *p).collect()
    } else {
        root.into_iter().collect()
    };
    pids.sort_unstable();
    pids.dedup();
    if pids.is_empty() {
        "kill -9 <pid>".into()
    } else {
        format!(
            "kill -9 {}",
            pids.iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}

fn truncate_text(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{Failure, Figures, ThrottleReason, Use};
    use crate::protocol::{JobIdentity, JobKind, JobSpec, Mode, Rule, ThrottleCause, Violation};
    use crate::switch::card;
    use crate::switch::card_reader::{Answer, Observation};
    use crate::switch::control::tests::{daemon, enter, spec};
    use crate::switch::state::JobGpuProcess;
    use crate::switch::telemetry::Reading;
    use std::time::Duration;

    const SIDE: Side = Side::Host(1000);
    const GIB: u64 = 1 << 30;
    const S: u64 = 1_000_000_000;

    #[derive(Default)]
    struct MockProbe {
        threads: HashMap<u32, String>,
        cmdlines: HashMap<u32, String>,
        wchans: HashMap<u32, String>,
        systemd_pids: HashSet<u32>,
        task_breakdowns: HashMap<u32, procs::TaskCpuBreakdown>,
    }

    impl ProcProbe for MockProbe {
        fn thread_id_for_pid(&self, pid: u32, parents: &HashMap<u32, u32>) -> Option<String> {
            let mut cur = pid;
            for _ in 0..32 {
                if let Some(t) = self.threads.get(&cur) {
                    return Some(t.clone());
                }
                match parents.get(&cur).copied() {
                    Some(p) if p > 1 && p != cur => cur = p,
                    _ => break,
                }
            }
            None
        }

        fn cmdline(&self, pid: u32) -> String {
            self.cmdlines
                .get(&pid)
                .cloned()
                .unwrap_or_else(|| format!("proc-{pid}"))
        }

        fn wchan(&self, pid: u32) -> Option<String> {
            self.wchans.get(&pid).cloned()
        }

        fn is_init_or_systemd(&self, ppid: u32) -> bool {
            ppid == 1 || self.systemd_pids.contains(&ppid)
        }

        fn task_cpu_breakdown(&self, pid: u32) -> Option<procs::TaskCpuBreakdown> {
            self.task_breakdowns.get(&pid).copied()
        }
    }

    fn gpu_proc(pid: u32, birth: u64, bytes: Option<u64>) -> JobGpuProcess {
        JobGpuProcess {
            pid,
            birth,
            bytes,
            ram_bytes: None,
            cpu_cores: None,
        }
    }

    fn running_job(
        d: &Daemon,
        agent: &str,
        cluster: Option<&str>,
        mode: Mode,
        root_pid: u32,
        expected_secs: Option<i64>,
    ) -> u64 {
        let mut sp: JobSpec = spec(None);
        sp.mode = mode;
        sp.vram = if mode == Mode::Shared { GIB } else { 0 };
        sp.agent_id = Some(agent.to_string());
        sp.cluster = cluster.map(str::to_string);
        sp.expected_runtime_secs = expected_secs;
        sp.identity = Some(JobIdentity {
            kind: JobKind::Kernel,
            main_name: "test-kernel".into(),
            sub_name: Some("cell0".into()),
            git_commit: None,
            git_branch: None,
        });
        let (id, _rx) = enter(d, SIDE, sp, false, None);
        d.with(|s| {
            let j = s.job_mut(SIDE, id).unwrap();
            j.state = JobState::Running;
            j.runs = 1;
            j.pid_host = Some(root_pid);
            j.process_started = Some(100);
            j.gpu_start = None;
            j.admitted_at = Some(Instant::now());
        });
        id
    }

    #[test]
    fn foreign_gpu_respects_grace_attributes_thread_and_rate_limits() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let managed_id = running_job(&d, "T3-managed-thread", None, Mode::Shared, 2000, None);
        let stopping_id = running_job(&d, "T3-stopping-thread", None, Mode::Shared, 3000, None);
        d.with(|s| {
            s.job_mut(SIDE, stopping_id).unwrap().state = JobState::Stopping;
            s.view.parents = HashMap::from([
                (2001, 2000), // managed running child
                (3001, 3000), // stopping child
                (5001, 5000), // foreign pytest child under agent shell 5000
                (6000, 1),    // graphics-only non-computing process
            ]);
            s.view.births = HashMap::from([
                (2000, 100),
                (2001, 101),
                (3000, 100),
                (3001, 102),
                (5000, 200),
                (5001, 201),
                (6000, 300),
            ]);
            s.job_mut(SIDE, managed_id).unwrap().gpu_processes = vec![gpu_proc(2001, 101, Some(GIB))];
        });

        let mut probe = MockProbe::default();
        probe
            .threads
            .insert(5000, "T3-4001e036-8372-4390-b9e5-2246b6299dcd".into());
        probe.cmdlines.insert(
            5001,
            "python -m pytest tests/test_something.py".into(),
        );

        let sample = Sample {
            compute: vec![
                (2001, Some(GIB)),
                (3001, Some(512 << 20)),
                (5001, Some(1536 << 20)),
                (6000, Some(64 << 20)),
            ],
            graphics: vec![(6000, Some(64 << 20))],
            computing: HashSet::from([2001]),
            ..Sample::default()
        };

        let t0 = Instant::now();
        // At t0: first seen, under 5s grace -> no alert.
        d.with(|s| observe_with(&d, s, &sample, t0, &probe));
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // At t0 + 4s: still under 5s grace -> no alert.
        d.with(|s| observe_with(&d, s, &sample, t0 + Duration::from_secs(4), &probe));
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // At t0 + 5s: crosses grace -> attributes via ancestor 5000 and steers owning thread.
        d.with(|s| observe_with(&d, s, &sample, t0 + Duration::from_secs(5), &probe));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "4001e036-8372-4390-b9e5-2246b6299dcd");
            assert!(log[0].2.contains("pid=5001"));
            assert!(log[0].2.contains("1536 MiB"));
            assert!(log[0].2.contains("pytest"));
            assert!(log[0].2.contains("CUDA_VISIBLE_DEVICES=\"\""));
            assert!(log[0].2.contains("tools.gpu_admitted"));
            assert!(!log[0].2.contains("2001"));
            assert!(!log[0].2.contains("3001"));
            assert!(!log[0].2.contains("6000"));
        }

        // At t0 + 60s: within 300s cooldown -> rate-limited, no second alert.
        d.with(|s| observe_with(&d, s, &sample, t0 + Duration::from_secs(60), &probe));
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);

        // At t0 + 306s: past cooldown -> re-alerts with a fresh unique request_id.
        d.with(|s| observe_with(&d, s, &sample, t0 + Duration::from_secs(306), &probe));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_ne!(log[0].1, log[1].1);
        }
    }

    #[test]
    fn stuck_job_renotifies_every_300s_past_idle_compute_30_and_resets_when_computing() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let id = running_job(&d, "T3-stuck-thread", None, Mode::Exclusive, 4000, None);
        d.with(|s| {
            s.view.parents = HashMap::from([(4000, 900), (4001, 4000)]);
            s.view.births = HashMap::from([(4000, 100), (4001, 101)]);
            let j = s.job_mut(SIDE, id).unwrap();
            j.gpu_processes = vec![gpu_proc(4001, 101, Some(2 * GIB))];
            j.violations.push(Violation {
                rule: Rule::IdleCompute30,
                run: 1,
                text: "idle for 30s".into(),
                at: 100.0,
            });
        });

        let probe = MockProbe::default();
        let idle_sample = Sample {
            compute: vec![(4001, Some(2 * GIB))],
            utilisation: HashMap::from([(4001, Use { sm: 2, memory: 0 })]),
            ..Sample::default()
        };

        let t0 = Instant::now();
        // t0: starts stuck timer; does not spam immediately (IdleCompute30 just fired).
        d.with(|s| observe_with(&d, s, &idle_sample, t0, &probe));
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // t0 + 299s: still below 300s.
        d.with(|s| observe_with(&d, s, &idle_sample, t0 + Duration::from_secs(299), &probe));
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // t0 + 300s: re-escalates with live GPU child PID and kill -9 guidance.
        d.with(|s| observe_with(&d, s, &idle_sample, t0 + Duration::from_secs(300), &probe));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "stuck-thread");
            assert!(log[0].2.contains("4001"));
            assert!(log[0].2.contains("kill -9 4001"));
        }

        // t0 + 600s: re-escalates a second time with a distinct request_id.
        d.with(|s| observe_with(&d, s, &idle_sample, t0 + Duration::from_secs(600), &probe));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_ne!(log[0].1, log[1].1);
        }

        // Resuming compute (>=5% SM) clears the stuck streak.
        let active_sample = Sample {
            compute: vec![(4001, Some(2 * GIB))],
            computing: HashSet::from([4001]),
            utilisation: HashMap::from([(4001, Use { sm: 45, memory: 20 })]),
            ..Sample::default()
        };
        d.with(|s| observe_with(&d, s, &active_sample, t0 + Duration::from_secs(610), &probe));
        // Even if it goes idle again at +620s, it waits another 300s from +620s.
        d.with(|s| observe_with(&d, s, &idle_sample, t0 + Duration::from_secs(620), &probe));
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 2);
    }

    #[test]
    fn orphaned_gpu_child_in_futex_alerts_immediately_without_false_positive_for_systemd_run() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let orphan_id = running_job(&d, "T3-orphan-thread", None, Mode::Exclusive, 7000, None);
        let systemd_id = running_job(&d, "T3-systemd-thread", None, Mode::Shared, 8000, None);

        let mut probe = MockProbe::default();
        probe.systemd_pids.insert(1769); // user@1000 systemd
        probe.wchans.insert(7001, "futex_do_wait".into());
        probe.wchans.insert(8000, "futex_do_wait".into());
        probe.wchans.insert(8001, "futex_do_wait".into());

        // Tick 0: both jobs alive under their initial parents (7001 under 7000; 8000 under user systemd 1769).
        d.with(|s| {
            s.view.parents = HashMap::from([
                (7000, 6900),
                (7001, 7000),
                (8000, 1769),
                (8001, 8000),
            ]);
            s.view.births = HashMap::from([(7000, 100), (7001, 101), (8000, 100), (8001, 102)]);
            s.job_mut(SIDE, orphan_id).unwrap().gpu_processes = vec![gpu_proc(7001, 101, Some(GIB))];
            s.job_mut(SIDE, systemd_id).unwrap().gpu_processes = vec![gpu_proc(8001, 102, Some(GIB))];
        });
        let sample = Sample {
            compute: vec![(7001, Some(GIB)), (8001, Some(GIB))],
            ..Sample::default()
        };
        let t0 = Instant::now();
        d.with(|s| observe_with(&d, s, &sample, t0, &probe));
        // Neither should fire: 7001 is still under 7000, and 8000 started under systemd with no IdleCompute30.
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // Tick 1 (+1s): 7000 exits and 7001 is reparented to user systemd (1769) while stuck in futex_do_wait.
        // Because 7000 exited, job.gpu_processes becomes empty on the normal tree walk, but watchman retains 7001!
        d.with(|s| {
            s.view.parents.remove(&7000);
            s.view.births.remove(&7000);
            s.view.parents.insert(7001, 1769);
            s.job_mut(SIDE, orphan_id).unwrap().gpu_processes.clear();
        });
        d.with(|s| observe_with(&d, s, &sample, t0 + Duration::from_secs(1), &probe));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "orphan-thread");
            assert!(log[0].2.contains("7001"));
            assert!(log[0].2.contains("futex_do_wait"));
            assert!(log[0].2.contains("kill -9 7001"));
        }
    }

    #[test]
    fn infinite_spin_detects_low_power_90s_and_4x_expected_180s_bypassing_cluster_cooldown() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let id = running_job(
            &d,
            "T3-spin-thread",
            Some("test-cluster"),
            Mode::Exclusive,
            9000,
            Some(30),
        );

        // Pre-populate cluster cooldown so a normal cluster-rate-limited alert would be suppressed.
        d.with(|s| {
            s.view.parents = HashMap::from([(9000, 100)]);
            s.view.births = HashMap::from([(9000, 100)]);
            let j = s.job_mut(SIDE, id).unwrap();
            d.t3.record_alert(
                j,
                AlertKind::MeanPowerLow,
                "prior cluster alert".into(),
                d.config.cluster_alert_cooldown_secs,
                now_unix(),
            );
            j.gpu_processes = vec![gpu_proc(9000, 100, Some(2 * GIB))];
        });
        d.t3.sent_log.lock().unwrap().clear();

        let probe = MockProbe::default();
        let spin_sample = |power_w: f64, dram_pct: u32| Sample {
            compute: vec![(9000, Some(2 * GIB))],
            computing: HashSet::from([9000]),
            utilisation: HashMap::from([(9000, Use { sm: 99, memory: dram_pct })]),
            figures: Figures {
                power_draw: Some(power_w),
                utilization: Some(99),
                memory_utilization: Some(dram_pct),
                temperature: Some(65),
                ..Figures::default()
            },
            ..Sample::default()
        };

        let record_spin_telem = |s: &mut State, sample: &Sample, tick: u64| {
            let j = s.job_mut(SIDE, id).unwrap();
            let reading = Reading {
                card: &sample.figures,
                vram: Some(2 * GIB),
                sm: 99,
                memory: sample.figures.memory_utilization.unwrap_or(0),
                shared: false,
            };
            j.telemetry.observe(1, tick, &reading, 30 * S);
        };

        let t0 = Instant::now();
        let low_power = spin_sample(185.0, 0);
        // Feed telemetry and observe at t0, t0+45s, t0+85s -> still under 90s.
        for &sec in &[0u64, 45, 85] {
            d.with(|s| {
                record_spin_telem(s, &low_power, 1 + sec * S);
                observe_with(&d, s, &low_power, t0 + Duration::from_secs(sec), &probe);
            });
        }
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // At t0 + 90s: fires immediately (NOT suppressed by cluster cooldown!).
        d.with(|s| {
            record_spin_telem(s, &low_power, 1 + 90 * S);
            observe_with(&d, s, &low_power, t0 + Duration::from_secs(90), &probe);
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "spin-thread");
            assert!(log[0].2.contains("infinite-spin"));
            assert!(log[0].2.contains("185 W"));
            assert!(log[0].2.contains("9000"));
        }

        // At t0 + 390s (+300s after first alert): re-notifies with distinct request_id.
        d.with(|s| {
            record_spin_telem(s, &low_power, 1 + 390 * S);
            observe_with(&d, s, &low_power, t0 + Duration::from_secs(390), &probe);
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_ne!(log[0].1, log[1].1);
        }

        // Now test Condition B: high power (340 W >= 220 W), expected=30s -> must NOT fire at 150s (<180s),
        // MUST fire at 180s (>=180s and >=4*30s).
        let id2 = running_job(
            &d,
            "T3-spin-high-power",
            None,
            Mode::Exclusive,
            9100,
            Some(30),
        );
        d.with(|s| {
            s.view.parents.insert(9100, 100);
            s.view.births.insert(9100, 100);
            s.job_mut(SIDE, id2).unwrap().gpu_processes = vec![gpu_proc(9100, 100, Some(2 * GIB))];
        });
        d.t3.sent_log.lock().unwrap().clear();

        let high_power = Sample {
            compute: vec![(9100, Some(2 * GIB))],
            computing: HashSet::from([9100]),
            utilisation: HashMap::from([(9100, Use { sm: 98, memory: 1 })]),
            figures: Figures {
                power_draw: Some(340.0),
                utilization: Some(98),
                memory_utilization: Some(1),
                ..Figures::default()
            },
            ..Sample::default()
        };
        let t1 = t0 + Duration::from_secs(500);
        for &sec in &[0u64, 90, 150] {
            d.with(|s| {
                let j = s.job_mut(SIDE, id2).unwrap();
                let reading = Reading {
                    card: &high_power.figures,
                    vram: Some(2 * GIB),
                    sm: 98,
                    memory: 1,
                    shared: false,
                };
                j.telemetry.observe(1, 1 + sec * S, &reading, 100 * S);
                observe_with(&d, s, &high_power, t1 + Duration::from_secs(sec), &probe);
            });
        }
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        d.with(|s| {
            let j = s.job_mut(SIDE, id2).unwrap();
            let reading = Reading {
                card: &high_power.figures,
                vram: Some(2 * GIB),
                sm: 98,
                memory: 1,
                shared: false,
            };
            j.telemetry.observe(1, 1 + 180 * S, &reading, 100 * S);
            observe_with(&d, s, &high_power, t1 + Duration::from_secs(180), &probe);
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "spin-high-power");
            assert!(log[0].2.contains("expected 30s"));
        }
    }

    #[test]
    fn gpu_lost_notifies_once_via_card_observe_with_predrop_telemetry() {
        let (d, _dir) = daemon(serde_json::json!({
            "gpu_lost_notify_thread": "a18df683-e78a-48b3-b62a-a97fe505c7b9"
        }));
        let running_id = running_job(&d, "T3-owner-thread", None, Mode::Exclusive, 1100, None);
        let _queued1 = enter(&d, SIDE, spec(None), false, None);
        let _queued2 = enter(&d, SIDE, spec(None), false, None);

        let predrop_sample = Sample {
            figures: Figures {
                power_draw: Some(538.5),
                temperature: Some(87),
                utilization: Some(99),
                throttle: Some(vec![ThrottleReason {
                    name: "hw_thermal_slowdown",
                    cause: ThrottleCause::Heat,
                }]),
                ..Figures::default()
            },
            ..Sample::default()
        };

        let t0 = Instant::now();
        d.with(|s| {
            s.view.card = card::CardState::new(true);
            card::observe(
                &d,
                s,
                Observation {
                    read: 1,
                    generation: 1,
                    began: t0,
                    returned: t0 + Duration::from_millis(5),
                    began_unix: 1000.0,
                    returned_unix: 1000.005,
                    answer: Answer::Read(predrop_sample.clone()),
                },
            );
            let j = s.job_mut(SIDE, running_id).unwrap();
            let reading = Reading {
                card: &predrop_sample.figures,
                vram: Some(4 * GIB),
                sm: 99,
                memory: 40,
                shared: false,
            };
            j.telemetry.observe(1, 1, &reading, 30 * S);
            j.telemetry.observe(1, 1 + 12 * S, &reading, 30 * S);
        });

        // Transition Readable -> Lost through card::observe.
        d.with(|s| {
            card::observe(
                &d,
                s,
                Observation::<Sample> {
                    read: 2,
                    generation: 1,
                    began: t0 + Duration::from_secs(1),
                    returned: t0 + Duration::from_secs(1) + Duration::from_millis(5),
                    began_unix: 1001.0,
                    returned_unix: 1001.005,
                    answer: Answer::Failed(Failure::Lost(
                        "nvmlDeviceGetMemoryInfo_v2: NVML: GPU is lost (Xid 79)".into(),
                    )),
                },
            );
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "a18df683-e78a-48b3-b62a-a97fe505c7b9");
            assert!(log[0].1.starts_with("gpu-switch:gpu-lost:"));
            assert!(log[0].2.contains("Xid 79"));
            assert!(log[0].2.contains("Active queue: 3 (1 running/stopping, 2 queued)"));
            assert!(log[0].2.contains("test-kernel"));
            assert!(log[0].2.contains("538.5 W"));
            assert!(log[0].2.contains("87 C"));
            assert!(log[0].2.contains("hw_thermal_slowdown=ACTIVE"));
            assert!(log[0].2.contains("hw_thermal_slowdown=12.0s"));
        }

        // Subsequent Lost observation in the same boot is a one-shot no-op.
        d.with(|s| {
            card::observe(
                &d,
                s,
                Observation::<Sample> {
                    read: 3,
                    generation: 2,
                    began: t0 + Duration::from_secs(2),
                    returned: t0 + Duration::from_secs(2) + Duration::from_millis(5),
                    began_unix: 1002.0,
                    returned_unix: 1002.005,
                    answer: Answer::Failed(Failure::Lost("still lost".into())),
                },
            );
        });
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);
    }

    fn host_proc(
        pid: u32,
        ppid: u32,
        birth: u64,
        cpu_ticks: u64,
        nice: i32,
        policy: u32,
        num_threads: u64,
        comm: &str,
    ) -> procs::HostCpuProc {
        procs::HostCpuProc {
            pid,
            ppid,
            birth,
            cpu_ticks,
            nice,
            policy,
            num_threads,
            comm: comm.to_string(),
        }
    }

    fn host_snapshot(procs_list: Vec<procs::HostCpuProc>) -> procs::HostCpuSnapshot {
        let mut parents = HashMap::new();
        let mut births = HashMap::new();
        for p in &procs_list {
            parents.insert(p.pid, p.ppid);
            births.insert(p.pid, p.birth);
        }
        procs::HostCpuSnapshot {
            procs: procs_list,
            parents,
            births,
            clk_tck: 100.0,
        }
    }

    #[test]
    fn host_cpu_watchman_steers_ni0_hog_while_gpu_running_and_respects_cooldown() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let _gpu_job = running_job(&d, "T3-gpu-owner", None, Mode::Exclusive, 2000, None);

        let mut probe = MockProbe::default();
        probe
            .threads
            .insert(5000, "T3-ce-head-subagent-thread".into());
        probe.cmdlines.insert(
            5001,
            "python3 -u /tmp/cce_sim/exp4_fast_cone.py".into(),
        );

        let t0 = Instant::now();
        // 5001 burns ~960% CPU (960 ticks/s at clk_tck=100) across 31 OpenMP threads at NI=0.
        let snap_at = |step: u64| {
            let mut s = host_snapshot(vec![
                host_proc(2000, 1, 100, step * 5 * 500, -1, 0, 16, "python3.13"),
                host_proc(5000, 1, 200, 0, 0, 0, 1, "bash"),
                host_proc(5001, 5000, 201, step * 5 * 960, 0, 0, 31, "python3"),
            ]);
            s.parents.insert(2000, 1);
            s
        };

        // t=0: baseline.
        d.with(|s| observe_host_cpu_with(&d, s, &snap_at(0), t0, &probe));
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // t=5, 10, 15, 20: below 25s sustained window -> no alert yet.
        for step in 1..=4 {
            d.with(|s| {
                observe_host_cpu_with(
                    &d,
                    s,
                    &snap_at(step),
                    t0 + Duration::from_secs(step * 5),
                    &probe,
                )
            });
            assert!(
                d.t3.sent_log.lock().unwrap().is_empty(),
                "should not fire at step {step}"
            );
        }

        // t=25: crosses 25s threshold -> steers owning T3 thread with PID, CPU%, threads, NI, cmdline, fix.
        d.with(|s| {
            observe_host_cpu_with(&d, s, &snap_at(5), t0 + Duration::from_secs(25), &probe)
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "ce-head-subagent-thread");
            assert!(log[0].1.starts_with("gpu-switch:host-cpu:ce-head-subagent-thread:"));
            assert!(log[0].2.contains("while a local GPU job is running"));
            assert!(log[0].2.contains("pid=5001"));
            assert!(log[0].2.contains("960% CPU"));
            assert!(log[0].2.contains("31 threads"));
            assert!(log[0].2.contains("NI=0"));
            assert!(log[0].2.contains("exp4_fast_cone.py"));
            assert!(log[0].2.contains("renice -n 19 -p 5001"));
            assert!(log[0].2.contains("OMP_NUM_THREADS=2"));
            assert!(!log[0].2.contains("2000"));
        }

        // t=30..t=320: inside 300s per-thread cooldown -> no duplicate alert.
        d.with(|s| {
            observe_host_cpu_with(&d, s, &snap_at(6), t0 + Duration::from_secs(30), &probe)
        });
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);

        // Advance smoothly across cooldown boundary to t=330s (305s after first alert).
        for step in 7..=66 {
            d.with(|s| {
                observe_host_cpu_with(
                    &d,
                    s,
                    &snap_at(step),
                    t0 + Duration::from_secs(step * 5),
                    &probe,
                )
            });
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_ne!(log[0].1, log[1].1);
        }
    }

    #[test]
    fn host_cpu_watchman_aggregates_multi_process_fanout_and_handles_anytime_threshold() {
        let (d, _dir) = daemon(serde_json::json!({}));
        // No local GPU job running!

        let mut probe = MockProbe::default();
        probe.threads.insert(6000, "T3-pytest-fanout".into());
        for pid in 6001..=6005 {
            probe
                .cmdlines
                .insert(pid, "python3 -m pytest tests/".into());
        }

        let t0 = Instant::now();
        // 3 workers * 90% = 270%: below 400% anytime threshold -> must stay silent without GPU job.
        let snap_low = |step: u64| {
            host_snapshot(vec![
                host_proc(6000, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(6001, 6000, 11, step * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6002, 6000, 12, step * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6003, 6000, 13, step * 5 * 90, 0, 0, 1, "python3"),
            ])
        };
        for step in 0..=8 {
            d.with(|s| {
                observe_host_cpu_with(
                    &d,
                    s,
                    &snap_low(step),
                    t0 + Duration::from_secs(step * 5),
                    &probe,
                )
            });
        }
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // Now 5 workers * 90% = 450% (>= 400% anytime threshold) across 30s -> triggers!
        let base_t = t0 + Duration::from_secs(40);
        let snap_high = |k: u64| {
            let offset = 8 * 5 * 90;
            host_snapshot(vec![
                host_proc(6000, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(6001, 6000, 11, offset + k * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6002, 6000, 12, offset + k * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6003, 6000, 13, offset + k * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6004, 6000, 14, k * 5 * 90, 0, 0, 1, "python3"),
                host_proc(6005, 6000, 15, k * 5 * 90, 0, 0, 1, "python3"),
            ])
        };
        // k=1 adds 6004/6005 into baseline (only 6001..6003 had prior ticks = 270%).
        // k=2..k=7 gives 6 consecutive 5s windows (30s) at 450%.
        for k in 1..=6 {
            d.with(|s| {
                observe_host_cpu_with(
                    &d,
                    s,
                    &snap_high(k),
                    base_t + Duration::from_secs(k * 5),
                    &probe,
                )
            });
            assert!(
                d.t3.sent_log.lock().unwrap().is_empty(),
                "must wait full 30s anytime window (k={k})"
            );
        }
        d.with(|s| {
            observe_host_cpu_with(
                &d,
                s,
                &snap_high(7),
                base_t + Duration::from_secs(35),
                &probe,
            )
        });
        let log = d.t3.sent_log.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].0, "pytest-fanout");
        assert!(log[0].2.contains("host CPU overload"));
        assert!(log[0].2.contains("450% total CPU across 5 PID(s)"));
        assert!(log[0].2.contains("renice -n 19 -p 6001 6002 6003 6004 6005"));
    }

    #[test]
    fn host_cpu_watchman_excludes_leased_trees_niced_sched_idle_daemons_and_transient_bursts() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let _run_job = running_job(&d, "T3-gpu-run", None, Mode::Exclusive, 2000, None);
        let stop_id = running_job(&d, "T3-gpu-stop", None, Mode::Shared, 3000, None);
        d.with(|s| {
            s.job_mut(SIDE, stop_id).unwrap().state = JobState::Stopping;
            s.ninfer.host_pid = Some(4000);
        });

        let mut probe = MockProbe::default();
        // Attribute every test root to a T3 thread so any missed exclusion would alert!
        for root in [2000, 3000, 4000, 7000, 7100, 7200, 7300, 7400, 7500] {
            probe.threads.insert(root, format!("T3-thread-{root}"));
        }
        probe
            .cmdlines
            .insert(7401, "/nix/store/xyz-node/bin/node /nix/store/abc/libexec/t3code/dist/bin.mjs serve".into());
        probe
            .cmdlines
            .insert(7501, "python3 -u burst.py".into());

        // 7201 has NI=0 main thread, but all CPU is burned by SCHED_IDLE worker threads.
        let t0 = Instant::now();
        for step in 0..=8u64 {
            probe.task_breakdowns.insert(
                7201,
                procs::TaskCpuBreakdown {
                    un_niced_ticks: 10, // static main thread ticks -> 0 delta
                    total_ticks: 10 + step * 5 * 600,
                    has_niced_or_idle_threads: true,
                },
            );
            // 7501 bursts for 15s (steps 1..3), drops idle on step 4, bursts again steps 5..7 (15s) -> never hits 25s.
            let burst_ticks = match step {
                0 => 0,
                1 => 5 * 500,
                2 => 10 * 500,
                3 => 15 * 500,
                4 => 15 * 500, // idle window resets streak
                5 => 20 * 500,
                6 => 25 * 500,
                7 => 30 * 500,
                _ => 30 * 500,
            };
            let snap = host_snapshot(vec![
                // Running GPU job child at 800% CPU, NI=0 -> excluded.
                host_proc(2000, 1, 100, 0, 0, 0, 1, "python3"),
                host_proc(2001, 2000, 101, step * 5 * 800, 0, 0, 8, "python3"),
                // Stopping GPU job child at 800% CPU, NI=0 -> excluded.
                host_proc(3000, 1, 100, 0, 0, 0, 1, "python3"),
                host_proc(3001, 3000, 102, step * 5 * 800, 0, 0, 8, "python3"),
                // NInfer child at 800% CPU, NI=0 -> excluded.
                host_proc(4000, 1, 100, step * 5 * 800, 0, 0, 8, "vllm"),
                // Nice=19 worker at 800% CPU -> excluded.
                host_proc(7000, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7001, 7000, 11, step * 5 * 800, 19, 0, 8, "python3"),
                // SCHED_IDLE (policy=5, NI=0) at 800% CPU -> excluded.
                host_proc(7100, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7101, 7100, 12, step * 5 * 800, 0, procs::SCHED_IDLE_POLICY, 8, "python3"),
                // Hybrid process (NI=0 main + SCHED_IDLE workers) -> excluded.
                host_proc(7200, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7201, 7200, 13, step * 5 * 600, 0, 0, 9, "python3"),
                // Daemon / harness comm exclusions (`sccache`, `agy`, `compile-queue`, `claude`, `nix-daemon`).
                host_proc(7300, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7301, 7300, 14, step * 5 * 800, 0, 0, 16, "sccache"),
                host_proc(7302, 7300, 15, step * 5 * 800, 0, 0, 16, "agy"),
                host_proc(7303, 7300, 16, step * 5 * 800, 0, 0, 16, "compile-queue"),
                host_proc(7304, 7300, 17, step * 5 * 800, 0, 0, 16, "claude"),
                host_proc(7305, 7300, 18, step * 5 * 800, 0, 0, 16, "nix-daemon"),
                // Node-hosted T3Code harness excluded by cmdline.
                host_proc(7400, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7401, 7400, 19, step * 5 * 800, 0, 0, 16, "node"),
                // Transient bursts (< 25s continuous) -> excluded.
                host_proc(7500, 1, 10, 0, 0, 0, 1, "bash"),
                host_proc(7501, 7500, 20, burst_ticks, 0, 0, 8, "python3"),
            ]);
            d.with(|s| {
                observe_host_cpu_with(
                    &d,
                    s,
                    &snap,
                    t0 + Duration::from_secs(step * 5),
                    &probe,
                )
            });
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "unexpected alerts: {:?}",
            d.t3.sent_log.lock().unwrap()
        );
    }

    fn feed_local_compute(
        d: &Daemon,
        id: u64,
        at_ns: u64,
        used: Option<bool>,
        contended: bool,
        max_gap_ns: u64,
        now: Instant,
        probe: &MockProbe,
    ) {
        let sample = Sample::default();
        d.with(|s| {
            let j = s.job_mut(SIDE, id).unwrap();
            j.timing
                .as_mut()
                .unwrap()
                .compute_with_contention(at_ns, used, contended, max_gap_ns);
            observe_with(d, s, &sample, now, probe);
        });
    }

    fn setup_budget_job(
        d: &Daemon,
        agent: &str,
        cluster: Option<&str>,
        root_pid: u32,
        expected_secs: Option<i64>,
        t0_ns: u64,
    ) -> (u64, String) {
        let id = running_job(d, agent, cluster, Mode::Exclusive, root_pid, expected_secs);
        let handle = d.with(|s| {
            s.view.parents.insert(root_pid, 100);
            s.view.births.insert(root_pid, 100);
            let j = s.job_mut(SIDE, id).unwrap();
            j.timing.get_or_insert_with(Default::default).begin(t0_ns);
            j.gpu_processes = vec![gpu_proc(root_pid, 100, Some(2 * GIB))];
            j.handle.clone()
        });
        (id, handle)
    }

    #[test]
    fn no_util_budget_worked_example_a_first_compute_within_grace_cap() {
        // T = 120s, initial_cap = 15s. First utilization after 5s idle (5 <= 15 -> all 5s excluded),
        // then intermittently busy and idle -> warnings at 30s, 60s, 120s of post-compute idle.
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 1_000 * S;
        let (id, handle) = setup_budget_job(&d, "T3-case-a", None, 4100, Some(120), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();
        let mut cursor = 0u64;

        // 5s pre-compute idle: ticks 0..=5 -> before_first_compute = 5.0s.
        for sec in 0..=5 {
            cursor = sec;
            feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
        }
        // First compute at t=6..=10.
        for sec in 6..=10 {
            cursor = sec;
            feed_local_compute(&d, id, t0_ns + cursor * S, Some(true), false, 3 * S, now, &probe);
        }
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // Helper to advance `idle_secs` of post-compute idle (first tick enters idle, next `idle_secs` accrue).
        let run_idle = |cursor: &mut u64, idle_secs: u64| {
            *cursor += 1;
            feed_local_compute(&d, id, t0_ns + *cursor * S, Some(false), false, 3 * S, now, &probe);
            for _ in 0..idle_secs {
                *cursor += 1;
                feed_local_compute(&d, id, t0_ns + *cursor * S, Some(false), false, 3 * S, now, &probe);
            }
        };
        let run_busy = |cursor: &mut u64, busy_secs: u64| {
            for _ in 0..busy_secs {
                *cursor += 1;
                feed_local_compute(&d, id, t0_ns + *cursor * S, Some(true), false, 3 * S, now, &probe);
            }
        };

        // Intermittent idle: 15s idle, 10s busy, 14s idle -> total post-compute idle = 29s (< 30s).
        run_idle(&mut cursor, 15);
        run_busy(&mut cursor, 10);
        run_idle(&mut cursor, 14);
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        // +1s idle -> total post-compute idle = 30s -> Stage 1 (25%) fires!
        cursor += 1;
        feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "case-a");
            assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle}:1:25"));
            assert!(log[0].2.contains("1/3 (25%)"));
            assert!(log[0].2.contains("30.0s / 120s"));
            assert!(log[0].2.contains("initial grace excluded 5.0s"));
            assert!(log[0].2.contains("T/8 cap 15.0s"));
            assert!(log[0].2.contains("first GPU compute observed"));
            assert!(log[0].2.contains("current run gpu_seconds="));
            assert!(log[0].2.contains("device=local"));
            assert!(log[0].2.contains("4100"));
            assert!(log[0].2.contains(&format!("gpu-run cancel {handle}")));
        }

        // Busy 5s, idle 29s -> total post-compute idle = 59s (< 60s), still 1 warning.
        run_busy(&mut cursor, 5);
        run_idle(&mut cursor, 29);
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);

        // +1s idle -> total post-compute idle = 60s -> Stage 2 (50%) fires!
        cursor += 1;
        feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle}:1:50"));
            assert!(log[1].2.contains("2/3 (50%)"));
            assert!(log[1].2.contains("60.0s / 120s"));
        }

        // Busy 5s, idle 59s -> total post-compute idle = 119s (< 120s), still 2 warnings.
        run_busy(&mut cursor, 5);
        run_idle(&mut cursor, 59);
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 2);

        // +1s idle -> total post-compute idle = 120s -> Stage 3 (100%) fires!
        cursor += 1;
        feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].1, format!("gpu-switch:no-util-budget:{handle}:1:100"));
            assert!(log[2].2.contains("3/3 (100%)"));
            assert!(log[2].2.contains("120.0s / 120s"));
        }

        // Extra idle past 100% does NOT spam further warnings.
        run_idle(&mut cursor, 30);
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 3);
        d.with(|s| {
            let kinds: Vec<AlertKind> = s.job(SIDE, id).unwrap().alerts.iter().map(|a| a.kind).collect();
            assert_eq!(
                kinds,
                vec![
                    AlertKind::NoUtilBudget25,
                    AlertKind::NoUtilBudget50,
                    AlertKind::NoUtilBudget100,
                ]
            );
        });
    }

    #[test]
    fn no_util_budget_worked_example_b_zero_compute_ever() {
        // T = 120s, initial_cap = 15s, job never utilizes GPU -> fires at 45s, 75s, 135s.
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 2_000 * S;
        let (id, handle) = setup_budget_job(&d, "T3-case-b", None, 4200, Some(120), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();

        for sec in 0..=150u64 {
            feed_local_compute(&d, id, t0_ns + sec * S, Some(false), false, 3 * S, now, &probe);
            let count = d.t3.sent_log.lock().unwrap().len();
            let expected_count = if sec < 45 {
                0
            } else if sec < 75 {
                1
            } else if sec < 135 {
                2
            } else {
                3
            };
            assert_eq!(count, expected_count, "unexpected alert count at sec={sec}");
        }

        let log = d.t3.sent_log.lock().unwrap();
        assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle}:1:25"));
        assert!(log[0].2.contains("30.0s / 120s"));
        assert!(log[0].2.contains("initial grace excluded 15.0s"));
        assert!(log[0].2.contains("no GPU compute observed yet"));
        assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle}:1:50"));
        assert!(log[1].2.contains("60.0s / 120s"));
        assert_eq!(log[2].1, format!("gpu-switch:no-util-budget:{handle}:1:100"));
        assert!(log[2].2.contains("120.0s / 120s"));
    }

    #[test]
    fn no_util_budget_worked_example_c_excess_pre_compute_idle_plus_post_compute_idle() {
        // T = 120s, initial_cap = 15s. Job stays idle 25s before first compute (15s excluded, 10s excess),
        // then intermittently idle -> warnings at +20s (30), +50s (60), +110s (120) post-compute idle.
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 3_000 * S;
        let (id, _handle) = setup_budget_job(&d, "T3-case-c", None, 4300, Some(120), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();

        for sec in 0..=25u64 {
            feed_local_compute(&d, id, t0_ns + sec * S, Some(false), false, 3 * S, now, &probe);
        }
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        let mut cursor = 26u64;
        feed_local_compute(&d, id, t0_ns + cursor * S, Some(true), false, 3 * S, now, &probe);

        let mut post_idle = 0u64;
        // Alternate 10s idle + 2s busy blocks, checking exact trigger boundaries at +20, +50, +110.
        while post_idle < 120 {
            cursor += 1;
            feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
            for _ in 0..10 {
                cursor += 1;
                post_idle += 1;
                feed_local_compute(&d, id, t0_ns + cursor * S, Some(false), false, 3 * S, now, &probe);
                let count = d.t3.sent_log.lock().unwrap().len();
                let expected = if post_idle < 20 {
                    0
                } else if post_idle < 50 {
                    1
                } else if post_idle < 110 {
                    2
                } else {
                    3
                };
                assert_eq!(count, expected, "unexpected alert count at post_idle={post_idle}");
            }
            for _ in 0..2 {
                cursor += 1;
                feed_local_compute(&d, id, t0_ns + cursor * S, Some(true), false, 3 * S, now, &probe);
            }
        }

        let log = d.t3.sent_log.lock().unwrap();
        assert_eq!(log.len(), 3);
        assert!(log[0].2.contains("1/3 (25%)"));
        assert!(log[0].2.contains("30.0s / 120s"));
        assert!(log[0].2.contains("10.0s excess"));
        assert!(log[1].2.contains("2/3 (50%)"));
        assert!(log[1].2.contains("60.0s / 120s"));
        assert!(log[2].2.contains("3/3 (100%)"));
        assert!(log[2].2.contains("120.0s / 120s"));
    }

    #[test]
    fn no_util_budget_multi_stage_jump_emits_only_highest_crossed_stage() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 4_000 * S;
        // T = 4s -> initial_cap = 0.5s, 25% = 1.0s, 50% = 2.0s, 100% = 4.0s.
        let (id1, handle1) = setup_budget_job(&d, "T3-jump-mid", None, 4400, Some(4), t0_ns);
        let (id2, handle2) = setup_budget_job(&d, "T3-jump-all", None, 4401, Some(2), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();

        // Establish initial idle sample at t=0, then a single 3s gap jumps id1 directly to 2.5s (>=50%)
        // and id2 (T=2s, cap=0.25s) directly to 2.75s (>=100%).
        feed_local_compute(&d, id1, t0_ns, Some(false), false, 10 * S, now, &probe);
        feed_local_compute(&d, id2, t0_ns, Some(false), false, 10 * S, now, &probe);
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        feed_local_compute(&d, id1, t0_ns + 3 * S, Some(false), false, 10 * S, now, &probe);
        feed_local_compute(&d, id2, t0_ns + 3 * S, Some(false), false, 10 * S, now, &probe);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle1}:1:50"));
            assert!(log[0].2.contains("2/3 (50%)"));
            assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle2}:1:100"));
            assert!(log[1].2.contains("3/3 (100%)"));
        }

        // Next 3s jump moves id1 past 100% -> emits Stage 3 only; Stage 1 never back-fired.
        feed_local_compute(&d, id1, t0_ns + 6 * S, Some(false), false, 10 * S, now, &probe);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].1, format!("gpu-switch:no-util-budget:{handle1}:1:100"));
        }
        d.with(|s| {
            let kinds1: Vec<AlertKind> = s.job(SIDE, id1).unwrap().alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds1, vec![AlertKind::NoUtilBudget50, AlertKind::NoUtilBudget100]);
            let kinds2: Vec<AlertKind> = s.job(SIDE, id2).unwrap().alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds2, vec![AlertKind::NoUtilBudget100]);
        });
    }

    #[test]
    fn no_util_budget_excludes_contention_gate_wait_unestimated_and_ending_jobs() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 5_000 * S;
        let (id_none, _) = setup_budget_job(&d, "T3-none", None, 4500, None, t0_ns);
        let (id_optout, _) = setup_budget_job(&d, "T3-optout", None, 4501, Some(-1), t0_ns);
        let (id_contended, _) = setup_budget_job(&d, "T3-contended", None, 4502, Some(20), t0_ns);
        let (id_gated, _) = setup_budget_job(&d, "T3-gated", None, 4503, Some(20), t0_ns);
        let (id_ending, _) = setup_budget_job(&d, "T3-ending", None, 4504, Some(20), t0_ns);
        let (id_retention, _) = setup_budget_job(&d, "T3-retention", None, 4505, Some(20), t0_ns);
        let (id_killing, _) = setup_budget_job(&d, "T3-killing", None, 4506, Some(20), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();

        d.with(|s| {
            s.job_mut(SIDE, id_gated)
                .unwrap()
                .timing
                .as_mut()
                .unwrap()
                .gate(t0_ns, true);
            s.job_mut(SIDE, id_ending).unwrap().end_reason =
                Some((JobState::Cancelled, "cancelled".into()));
            s.job_mut(SIDE, id_retention).unwrap().retention =
                Some(crate::switch::retention::Retention::new(30.0, t0_ns, 1000.0).unwrap());
            s.job_mut(SIDE, id_killing).unwrap().kill = Some(crate::switch::state::Kill {
                steps: std::collections::VecDeque::new(),
            });
        });

        for sec in 0..=60u64 {
            let at = t0_ns + sec * S;
            feed_local_compute(&d, id_none, at, Some(false), false, 3 * S, now, &probe);
            feed_local_compute(&d, id_optout, at, Some(false), false, 3 * S, now, &probe);
            feed_local_compute(&d, id_contended, at, Some(false), true, 3 * S, now, &probe);
            feed_local_compute(&d, id_gated, at, Some(false), false, 3 * S, now, &probe);
            feed_local_compute(&d, id_ending, at, Some(false), false, 3 * S, now, &probe);
            feed_local_compute(&d, id_retention, at, Some(false), false, 3 * S, now, &probe);
            feed_local_compute(&d, id_killing, at, Some(false), false, 3 * S, now, &probe);
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "none of these ineligible/contended/gated jobs may fire: {:?}",
            d.t3.sent_log.lock().unwrap()
        );
    }

    #[test]
    fn no_util_budget_persists_across_restart_and_resets_on_cooperative_new_turn() {
        let (_base, root) = daemon(serde_json::json!({}));
        let state_dir = root.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();

        let (d1, _u1) = daemon(serde_json::json!({ "state_dir": &state_dir }));
        let t0_ns = 6_000 * S;
        let (id, handle) = setup_budget_job(&d1, "T3-restart-coop", None, 4600, Some(120), t0_ns);
        let probe = MockProbe::default();
        let now = Instant::now();

        // Run 1: 45s zero-compute idle -> fires Stage 1 (25%) at 45s.
        for sec in 0..=45u64 {
            feed_local_compute(&d1, id, t0_ns + sec * S, Some(false), false, 3 * S, now, &probe);
        }
        assert_eq!(d1.t3.sent_log.lock().unwrap().len(), 1);
        crate::switch::persist::save(&d1);

        // Simulate daemon restart into fresh Daemon restoring state.json.
        let (d2, _u2) = daemon(serde_json::json!({ "state_dir": &state_dir }));
        assert_eq!(crate::switch::persist::restore(&d2), Ok(()));
        d2.with(|s| {
            let j = s.job(SIDE, id).unwrap();
            assert_eq!(j.no_util_budget_warned_run, 1);
            assert_eq!(j.no_util_budget_stage, 1);
            let b = j.timing.as_ref().unwrap().run_no_util_breakdown();
            assert!(!b.seen_compute);
            assert!((b.before_first_compute - 45.0).abs() < 1e-6);
        });

        // Continuing Run 1 after restart: 46..=74 must NOT duplicate Stage 1; 75 fires Stage 2 once.
        for sec in 46..=74u64 {
            feed_local_compute(&d2, id, t0_ns + sec * S, Some(false), false, 3 * S, now, &probe);
        }
        assert!(
            d2.t3.sent_log.lock().unwrap().is_empty(),
            "Stage 1 must not re-fire after restart"
        );
        feed_local_compute(&d2, id, t0_ns + 75 * S, Some(false), false, 3 * S, now, &probe);
        {
            let log = d2.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle}:1:50"));
        }

        // Cooperative Turn 2: runs increments + timing.begin resets breakdown & warned stage cleanly.
        let t2_ns = 9_000 * S;
        d2.with(|s| {
            let j = s.job_mut(SIDE, id).unwrap();
            j.timing.as_mut().unwrap().stop(t0_ns + 76 * S);
            j.runs = 2;
            j.timing.as_mut().unwrap().begin(t2_ns);
        });
        for sec in 0..=44u64 {
            feed_local_compute(&d2, id, t2_ns + sec * S, Some(false), false, 3 * S, now, &probe);
        }
        assert_eq!(d2.t3.sent_log.lock().unwrap().len(), 1);
        feed_local_compute(&d2, id, t2_ns + 45 * S, Some(false), false, 3 * S, now, &probe);
        {
            let log = d2.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle}:2:25"));
            assert!(log[1].2.contains("1/3 (25%)"));
        }
        d2.with(|s| {
            let j = s.job(SIDE, id).unwrap();
            let a25 = j.alerts.iter().find(|a| a.kind == AlertKind::NoUtilBudget25).unwrap();
            assert_eq!(a25.count, 2);
        });
    }

    #[test]
    fn no_util_budget_bypasses_suite_sent_live_suppression() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let t0_ns = 7_000 * S;
        let (id, handle) = setup_budget_job(
            &d,
            "T3-suite-thread",
            Some("budget-suite"),
            4700,
            Some(120),
            t0_ns,
        );
        // Trigger a prior cluster alert so `sent_live = true` on `budget-suite`.
        d.with(|s| {
            let j = s.job_mut(SIDE, id).unwrap();
            d.t3.register_job(j);
            d.t3.record_alert(
                j,
                AlertKind::MeanPowerLow,
                "prior suite alert".into(),
                d.config.cluster_alert_cooldown_secs,
                now_unix(),
            );
        });
        d.t3.sent_log.lock().unwrap().clear();

        let probe = MockProbe::default();
        let now = Instant::now();
        for sec in 0..=135u64 {
            feed_local_compute(&d, id, t0_ns + sec * S, Some(false), false, 3 * S, now, &probe);
        }
        let log = d.t3.sent_log.lock().unwrap();
        assert_eq!(log.len(), 3, "all 3 stages must bypass suite sent_live suppression");
        assert_eq!(log[0].0, "suite-thread");
        assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle}:1:25"));
        assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle}:1:50"));
        assert_eq!(log[2].1, format!("gpu-switch:no-util-budget:{handle}:1:100"));
    }
}
