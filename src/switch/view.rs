//! What a viewer may see. Their own jobs in full; any other side's jobs as
//! handle, state, position, mode, VRAM, cooperative, priority.

use std::collections::HashMap;
use std::time::Instant;

use crate::procs::PidNamespace;
use crate::protocol::{
    Counts, GpuProcess, HostMemory, JobState, LineEntry, LineKind, OtherJob, OwnJob, ServeStatus,
    Status,
};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Conn, Entry, Job, NPhase, Side, State};

pub fn serve_word(s: &State, now: Instant) -> &'static str {
    match s.ninfer.phase {
        NPhase::Starting => "STARTING",
        NPhase::Serving => "SERVING",
        NPhase::Stopping if s.ninfer.draining => "DRAINING",
        NPhase::Stopping => "STOPPING",
        NPhase::Releasing if s.ninfer.failed => "FAILED",
        NPhase::Releasing => "STOPPING",
        NPhase::Idle | NPhase::Queued if s.switch_to_ninfer && s.arbiter.is_some() => {
            "SWITCHING_TO_NINFER"
        }
        NPhase::Queued => "WAITING_GPU",
        NPhase::Idle if !s.serve_wanted => "OFF",
        NPhase::Idle if s.arbiter.is_none() => "WAITING_ARBITER",
        NPhase::Idle if s.ninfer.retry_at.is_some_and(|t| t > now) => "FAILED",
        NPhase::Idle if !s.queue_empty() => "RUNNING_JOBS",
        NPhase::Idle => "LINGERING",
    }
}

pub fn serve_status(d: &Daemon, s: &State, now: Instant) -> ServeStatus {
    let next = s.profile_next(&d.config.profile);
    ServeStatus {
        phase: serve_word(s, now).into(),
        profile_current: s.profile_current.clone(),
        profile_pending: if next != s.profile_current {
            next
        } else {
            None
        },
    }
}

struct Line {
    entries: Vec<LineEntry>,
    position: HashMap<(Side, u64), usize>,
    ninfer_at: Option<usize>,
}

fn other_visible(s: &State, viewer: Side, j: &Job) -> bool {
    if let Some(ext_id) = &j.assigned_gpu {
        return s
            .external_gpus
            .get(ext_id)
            .is_some_and(|gpu| gpu.authorized_sides.contains(&viewer));
    }
    if !j.allows_local() {
        return s
            .external_gpus
            .values()
            .any(|gpu| gpu.authorized_sides.contains(&viewer) && gpu.matches_job(j));
    }
    true
}

fn line(s: &State, viewer: Side) -> Line {
    let mut out = Line {
        entries: Vec::new(),
        position: HashMap::new(),
        ninfer_at: None,
    };
    let mut visible_pos = 0usize;
    for (_, entry) in s.line() {
        if let Entry::Job(side, id) = entry {
            if side != viewer
                && s.job(side, id)
                    .is_some_and(|j| !other_visible(s, viewer, j))
            {
                continue;
            }
        }
        visible_pos += 1;
        let position = visible_pos;
        let (kind, job) = match entry {
            Entry::Ninfer => {
                out.ninfer_at = Some(position);
                (LineKind::Ninfer, None)
            }
            Entry::Job(side, id) => {
                out.position.insert((side, id), position);
                if side == viewer {
                    (LineKind::Own, Some(id.to_string()))
                } else {
                    (LineKind::Other, s.job(side, id).map(|j| j.handle.clone()))
                }
            }
        };
        out.entries.push(LineEntry {
            position,
            kind,
            job,
            priority: s.entry_priority(entry),
            max_priority: s.entry_max_priority(entry),
        });
    }
    out
}

fn behind_ninfer(s: &State, l: &Line, job: &Job) -> bool {
    if job.state != JobState::Queued || job.spec.idle_only {
        return false;
    }
    if s.ninfer_owns() {
        return true;
    }
    match (l.ninfer_at, l.position.get(&(job.side, job.id))) {
        (Some(n), Some(p)) => n < *p,
        _ => false,
    }
}

fn count(s: &State, l: &Line, jobs: &[&Job]) -> Counts {
    Counts {
        queued: jobs.iter().filter(|j| j.state == JobState::Queued).count(),
        running: jobs.iter().filter(|j| j.state == JobState::Running).count(),
        waiting: jobs.iter().filter(|j| behind_ninfer(s, l, j)).count(),
    }
}

/// A running job's GPU processes as the requester numbers them: each still the process sampled and inside the
/// requester's pid namespace; any other is left out, never shown by a pid of another namespace. The job is
/// the requester's side's own; no requester namespace shows none.
fn viewed_processes(j: &Job, requester: Option<&PidNamespace>) -> Vec<GpuProcess> {
    j.gpu_processes
        .iter()
        .filter(|_| matches!(j.state, JobState::Running | JobState::Stopping))
        .filter_map(|process| {
            Some(GpuProcess {
                pid: requester?.sees(process.pid, process.birth)?,
                memory_mib: process.bytes.map(|b| b >> 20),
                ram_mib: process.ram_bytes.map(|b| b >> 20),
                cpu_cores: process.cpu_cores,
            })
        })
        .collect()
}

fn own_job(d: Option<&Daemon>, s: &State, l: &Line, j: &Job) -> OwnJob {
    let title_info = d.and_then(|d| d.t3.cached_title(j.spec.agent_id.as_deref()));
    let agent_name = title_info.as_ref().map(|info| info.title.clone());
    let parent_agent_name = title_info
        .as_ref()
        .filter(|info| info.is_subagent)
        .and_then(|info| info.parent.as_ref())
        .and_then(|p| p.title.clone());
    OwnJob {
        startup: j.spec.startup,
        gpu_phase: j.gpu_start.filter(|_| j.starting()).map(|p| p.label().into()),
        requested_vram: j.gpu_start.filter(|_| j.starting()).and_then(|p| p.target()),
        vram_retention_deadline: j.retention.as_ref().map(|r| r.deadline),
        watchdog: j.spec.watchdog,
        terminal_status: j.terminal_status,
        violations: j.violations.clone(),
        alerts: j.alerts.clone(),
        device_lost: j.device_lost.clone(),
        gpu_processes: Vec::new(),
        timing: j
            .timing
            .as_ref()
            .map(|timing| timing.snapshot(super::state::monotonic_ns())),
        telemetry: j.telemetry.summary(),
        expected_runtime_secs: crate::estimate::seconds(j.spec.expected_runtime_secs),
        id: j.id,
        handle: j.handle.clone(),
        state: j.state,
        mode: j.spec.mode,
        vram: j.reserved_vram(),
        host_memory_bytes: j.spec.host_memory_bytes,
        ready_memory_bytes: (j.state == JobState::Queued && j.admissible() && j.counted())
            .then(|| j.ready_charge(std::time::Instant::now())).flatten(),
        host_memory_used_bytes: if j.state.is_terminal() {
            None
        } else if j.state == JobState::Queued
            && j.place.as_ref().is_some_and(|p| p.told())
            && matches!(j.conn, Conn::MuxClient { .. })
        {
            Some(0)
        } else {
            j.host_memory_used_bytes
        },
        cpu_cores: if j.state.is_terminal() {
            None
        } else {
            j.cpu_cores
        },
        category: j.spec.category,
        cooperative: j.spec.cooperative,
        turn_secs: j.spec.turn_secs,
        idle_only: j.spec.idle_only,
        idle_dwell_secs: j.spec.idle_dwell_secs,
        priority: j.spec.priority,
        max_priority: j.spec.max_priority,
        agent_id: j.spec.agent_id.clone(),
        agent_name,
        parent_agent_name,
        identity: j.spec.identity.clone(),
        cluster: j.spec.cluster.clone(),
        mean_power_alert_watts: j.spec.mean_power_alert_watts,
        mean_usage_alert_percent: j.spec.mean_usage_alert_percent,
        position: l.position.get(&(j.side, j.id)).copied(),
        behind_ninfer: behind_ninfer(s, l, j),
        cmd: j.cmd.clone(),
        label: j.label.clone(),
        lease: j.is_lease(),
        cwd: j.cwd.clone(),
        log: j.log.clone(),
        exit_code: j.exit_code,
        signal: j.signal,
        error: j.error.clone(),
        runner_pid: j.runner_pid,
        pid: if j.is_lease() {
            j.pid_host
        } else {
            j.pid_inner
        },
        submitted_at: j.submitted_at,
        started_at: j.started_at,
        finished_at: j.finished_at,
        runs: j.runs,
        preparation: j.place.as_ref().map(super::preparation::Place::view),
        share: Some(j.share.clone()),
        reason: j.reason.clone(),
        blocker: j.blocker.clone(),
        assigned_gpu: j.assigned_gpu_label(),
        execution_target: j.spec.execution_target.clone(),
        turn_receipts: j.turn_receipts.clone(),
    }
}

pub fn own_job_of(s: &State, viewer: Side, j: &Job) -> OwnJob {
    own_job(None, s, &line(s, viewer), j)
}

/// The status `viewer` may see; its own running jobs list their GPU processes as `requester`, the asking
/// process's pid namespace, numbers them.
pub fn status(
    d: &Daemon,
    s: &State,
    viewer: Side,
    requester: Option<&PidNamespace>,
    now: Instant,
) -> Status {
    let l = line(s, viewer);
    let own: Vec<&Job> = s.jobs().filter(|j| j.side == viewer).collect();
    let others: Vec<&Job> = s
        .jobs()
        .filter(|j| j.side != viewer && j.active() && other_visible(s, viewer, j))
        .collect();
    let own_counts = count(s, &l, &own);
    let other_counts = count(s, &l, &others);
    let serve = serve_status(d, s, now);
    let next_cache = s.host_cache_next(d.config.host_context_mib);
    let summary = s.view.card.summary(summary(d, s, &serve.phase, &own_counts, &other_counts, now));
    let host_memory = super::preparation::current_meminfo_kib(d).map(|(total_kib, avail_kib)| {
        HostMemory {
            used_mib: total_kib.saturating_sub(avail_kib) / 1024,
            total_mib: total_kib / 1024,
        }
    });
    Status {
        summary,
        serve,
        serve_wanted: s.serve_wanted,
        owner: if s.ninfer_owns() { "ninfer" } else { "queue" }.into(),
        profiles: d.config.profiles.clone(),
        host_cache_current_mib: s.host_cache_current,
        host_cache_pending_mib: if next_cache != s.host_cache_current {
            next_cache
        } else {
            None
        },
        host_memory,
        gpu_processes: s.view.card.processes(),
        card: super::card::telemetry(d, s),
        device_lost: s.view.card.loss().cloned(),
        jobs: own
            .iter()
            .map(|j| OwnJob {
                gpu_processes: viewed_processes(j, requester),
                ..own_job(Some(d), s, &l, j)
            })
            .collect(),
        other_jobs: others
            .iter()
            .map(|j| OtherJob {
                handle: j.handle.clone(),
                state: j.state,
                position: l.position.get(&(j.side, j.id)).copied(),
                mode: j.spec.mode,
                vram: j.reserved_vram(),
                cooperative: j.spec.cooperative,
                priority: j.spec.priority,
                max_priority: j.spec.max_priority,
            })
            .collect(),
        own: own_counts,
        others: other_counts,
        line: l.entries,
        ninfer_error: if viewer == Side::Container {
            s.ninfer.error.clone()
        } else {
            None
        },
        external_gpus: s
            .external_gpus
            .values()
            .filter(|gpu| gpu.authorized_sides.contains(&viewer))
            .map(|gpu| gpu.view(s, viewer))
            .collect(),
        external_plugins: s
            .external_plugins
            .values()
            .filter(|plugin| plugin.authorized_sides.contains(&viewer))
            .map(|plugin| plugin.view(s, viewer))
            .collect(),
        plugin_tabs: s
            .external_plugin_tabs
            .values()
            .filter(|tab| tab.authorized_sides.contains(&viewer))
            .map(|tab| tab.view())
            .collect(),
    }
}

fn summary(
    d: &Daemon,
    s: &State,
    word: &str,
    own: &Counts,
    other: &Counts,
    now: Instant,
) -> String {
    let queued = format!("queued: {} yours, {} others'", own.queued, other.queued);
    let running = format!("running: {} yours, {} others'", own.running, other.running);
    let waiting = own.queued + other.queued;
    let switchable = own.waiting + other.waiting;
    match word {
        "SERVING" | "STARTING" if waiting == 0 => {
            format!("{word}: NInfer holds the GPU; nothing queued")
        }
        "SERVING" | "STARTING" if switchable == 0 => {
            format!("{word}: NInfer holds the GPU; {queued} (idle-only; waits for 'gpu-run serve off')")
        }
        "SERVING" | "STARTING" => format!(
            "{word}: NInfer holds the GPU; {queued}; NOT running until 'gpu-run switch-gpu'"
        ),
        "DRAINING" | "STOPPING" => format!("{word}: NInfer is handing the GPU back; {queued}"),
        "SWITCHING_TO_NINFER" => format!(
            "SWITCHING_TO_NINFER: waiting for {} GPU-resident job(s) to finish; {waiting} queued, kept in order ({})",
            own.running + other.running,
            crate::switch::control::NINFER_FRONT_GUARANTEE
        ),
        "WAITING_GPU" => format!("WAITING_GPU: NInfer waits in line behind earlier work; {running}; {queued}"),
        "LINGERING" => {
            let left = s
                .empty_since
                .map(|t| d.config.linger_secs - (now - t).as_secs_f64())
                .unwrap_or(d.config.linger_secs)
                .max(0.0)
                .ceil();
            format!("LINGERING: queue empty, starting NInfer in {left}s unless more work arrives")
        }
        "RUNNING_JOBS" => format!(
            "RUNNING_JOBS: the GPU belongs to the line; {running}; {queued}; NInfer returns once it is empty"
        ),
        "OFF" => format!(
            "OFF: serving is off, jobs run in line order without 'switch-gpu'; {running}; {queued}"
        ),
        "FAILED" => format!("FAILED: NInfer failed to serve, retrying; {running}; {queued}"),
        "WAITING_ARBITER" => format!(
            "WAITING_ARBITER: serving is on, gpu-arbiter (NInfer's supervisor) is not connected; {running}; {queued}"
        ),
        _ => word.to_string(),
    }
}
