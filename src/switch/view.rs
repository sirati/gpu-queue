//! What a viewer may see. Their own jobs in full; any other side's jobs as
//! handle, state, position, mode, VRAM, cooperative, priority.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;
use serde_json::value::RawValue;

use crate::procs::PidNamespace;
use crate::protocol::{
    infer_gpu_class, now_unix, Counts, DeviceLoss, ExternalGpuView, ExternalPluginView, GpuProcess,
    HostMemory, JobState, LineEntry, LineKind, OtherJob, OwnJob, PendingWorkView, PluginTabView,
    RestartDrainView, ServeStatus, Status, Telemetry,
};
use crate::switch::daemon::Daemon;
use crate::switch::disks::DisksSnapshot;
use crate::switch::rentals::{LocalGpuCounters, LocalGpuSummary, RentalsSnapshot};
use crate::switch::state::{Conn, Entry, Job, NPhase, Side, SideJobs, State, TerminalJsonCache};
use crate::switch::t3_notify::ThreadTitleInfo;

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
        active_model: s.ninfer.active_model.clone(),
        queued_model: s
            .ninfer
            .queued_model
            .clone()
            .or_else(|| s.ninfer.switch_target_model.clone()),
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
    if !super::external::local_eligible(s, j) {
        return s
            .external_gpus
            .values()
            .any(|gpu| gpu.authorized_sides.contains(&viewer) && gpu.matches_job_constraints(j));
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
    if j.is_external() {
        return j
            .gpu_processes
            .iter()
            .filter(|_| matches!(j.state, JobState::Running | JobState::Stopping))
            .map(|process| GpuProcess {
                pid: process.pid,
                memory_mib: process.bytes.map(|b| b >> 20),
                ram_mib: process.ram_bytes.map(|b| b >> 20),
                cpu_cores: process.cpu_cores,
            })
            .collect();
    }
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

fn own_job_with_title(
    title_info: Option<&ThreadTitleInfo>,
    s: &State,
    l: &Line,
    j: &Job,
) -> OwnJob {
    let agent_name = title_info.map(|info| info.title.clone());
    let parent_agent_name = title_info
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
        prepared_machine: j.prepared_machine_label(),
        execution_target: j.spec.execution_target.clone(),
        turn_receipts: j.turn_receipts.clone(),
    }
}

fn own_job(d: Option<&Daemon>, s: &State, l: &Line, j: &Job) -> OwnJob {
    let title_info = d.and_then(|d| d.t3.cached_title(j.spec.agent_id.as_deref()));
    own_job_with_title(title_info.as_ref(), s, l, j)
}

pub fn own_job_of(s: &State, viewer: Side, j: &Job) -> OwnJob {
    own_job(None, s, &line(s, viewer), j)
}

/// Resolves T3 thread titles once per distinct `agent_id` across a status snapshot so 200+ jobs
/// sharing a handful of agent threads do not repeatedly lock the title cache mutex.
fn lookup_title<'a>(
    d: &Daemon,
    cache: &'a mut HashMap<String, Option<ThreadTitleInfo>>,
    agent_id: Option<&str>,
) -> Option<&'a ThreadTitleInfo> {
    let id = agent_id?;
    if !cache.contains_key(id) {
        let resolved = d.t3.cached_title(Some(id));
        cache.insert(id.to_string(), resolved);
    }
    cache.get(id).and_then(|opt| opt.as_ref())
}

/// Wire representation of one `OwnJob` in `StatusWire`: immutable terminal jobs reuse their
/// pre-serialized JSON bytes via `Arc<Box<RawValue>>` without cloning or re-formatting.
enum OwnJobWire {
    Live(Box<OwnJob>),
    Cached(Arc<Box<RawValue>>),
}

impl Serialize for OwnJobWire {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            OwnJobWire::Live(job) => job.serialize(serializer),
            OwnJobWire::Cached(raw) => raw.as_ref().serialize(serializer),
        }
    }
}

/// Wire-compatible twin of `protocol::Status` whose `jobs` list may reuse pre-serialized JSON for
/// immutable terminal jobs. Serializes identically to `Reply { status: Some(Status), ..Reply::ok() }`.
#[derive(Serialize)]
pub struct StatusWire {
    summary: String,
    serve: ServeStatus,
    serve_wanted: bool,
    owner: String,
    profiles: Vec<String>,
    host_cache_current_mib: Option<u64>,
    host_cache_pending_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_memory: Option<HostMemory>,
    gpu_processes: usize,
    card: Telemetry,
    #[serde(skip_serializing_if = "Option::is_none")]
    device_lost: Option<DeviceLoss>,
    own: Counts,
    others: Counts,
    line: Vec<LineEntry>,
    jobs: Vec<OwnJobWire>,
    other_jobs: Vec<OtherJob>,
    ninfer_error: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    external_gpus: Vec<ExternalGpuView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    external_plugins: Vec<ExternalPluginView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    plugin_tabs: Vec<PluginTabView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    restart_drain: Option<RestartDrainView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pending_work: Vec<PendingWorkView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    local_machine_alias: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rentals: Option<RentalsSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disks: Option<DisksSnapshot>,
}

fn local_machine_alias(d: &Daemon, s: &State) -> String {
    d.config
        .machine_name
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| s.machine_aliases.local_alias().to_string())
}

fn build_local_gpu_summary(
    card: &Telemetry,
    owner: &str,
    sj: Option<&SideJobs>,
    counters: &LocalGpuCounters,
    machine_alias: &str,
) -> LocalGpuSummary {
    let alias = if machine_alias.trim().is_empty() {
        "local".to_string()
    } else {
        crate::cells::printable(machine_alias.trim())
    };
    let active_jobs = sj
        .map(|side_jobs| {
            side_jobs
                .jobs
                .values()
                .filter(|j| {
                    j.assigned_gpu_label()
                        .as_deref()
                        .is_none_or(|g| g == "local")
                        && matches!(j.state, JobState::Running | JobState::Stopping)
                })
                .count()
        })
        .unwrap_or(0);
    let jobs_ran = counters.jobs_ran;
    let jobs_succeeded = counters.jobs_succeeded;
    let jobs_failed = counters.jobs_failed;
    match card {
        Telemetry::Read(c) => {
            let gpu_class = c
                .gpu_class
                .clone()
                .or_else(|| infer_gpu_class(&c.name))
                .unwrap_or_else(|| "local".into());
            let state = if active_jobs > 0 {
                format!("busy({active_jobs})")
            } else if owner.eq_ignore_ascii_case("ninfer") {
                "serving".into()
            } else {
                "ready".into()
            };
            LocalGpuSummary {
                machine_alias: alias.clone(),
                device_alias: format!("{alias}:0"),
                device_ordinal: 0,
                gpu_name: c.name.clone(),
                gpu_class,
                state,
                vram_used_bytes: Some(c.memory_used_mib.saturating_mul(1 << 20)),
                vram_total_bytes: Some(c.memory_total_mib.saturating_mul(1 << 20)),
                gpu_util_pct: Some(c.utilization),
                power_watts: Some(c.power_draw),
                power_limit_watts: Some(c.power_limit),
                temp_c: Some(c.temperature),
                active_jobs,
                jobs_ran,
                jobs_succeeded,
                jobs_failed,
                uptime_secs: None,
                note: None,
            }
        }
        Telemetry::Unavailable { error } => LocalGpuSummary {
            machine_alias: alias.clone(),
            device_alias: format!("{alias}:0"),
            device_ordinal: 0,
            gpu_name: "unavailable".into(),
            gpu_class: "unknown".into(),
            state: "unavailable".into(),
            active_jobs,
            jobs_ran,
            jobs_succeeded,
            jobs_failed,
            note: Some(error.clone()),
            ..Default::default()
        },
    }
}

fn build_rentals_snapshot(
    s: &State,
    viewer: Side,
    card: &Telemetry,
    owner: &str,
    local_alias: &str,
    now_ts: f64,
) -> Option<RentalsSnapshot> {
    if !matches!(viewer, Side::Host(_)) {
        return None;
    }
    let counters = s.rentals.local_counters();
    let local = build_local_gpu_summary(card, owner, s.sides.get(&viewer), &counters, local_alias);
    Some(s.rentals.snapshot_with_local(now_ts, vec![local]))
}

fn build_disks_snapshot(s: &State, viewer: Side, now_ts: f64) -> Option<DisksSnapshot> {
    if !matches!(viewer, Side::Host(_)) {
        return None;
    }
    Some(s.disks.snapshot(now_ts))
}

/// Wire-compatible twin of `Reply { ok: true, status: Some(status), .. }`.
#[derive(Serialize)]
pub struct StatusReplyWire {
    ok: bool,
    status: StatusWire,
}

impl StatusReplyWire {
    pub fn ok(status: StatusWire) -> Self {
        Self { ok: true, status }
    }
}

fn cacheable_terminal(j: &Job) -> bool {
    j.state.is_terminal()
        && j.retention.is_none()
        && j.gpu_start.is_none()
        && j.gpu_processes.is_empty()
}

/// Builds a wire-compatible `StatusWire`, caching serialized JSON on immutable terminal jobs so
/// streaming `WatchStatus` frames avoid cloning and formatting 200 finished jobs on every push.
pub fn status_wire(
    d: &Daemon,
    s: &mut State,
    viewer: Side,
    requester: Option<&PidNamespace>,
    now: Instant,
) -> StatusWire {
    status_wire_at(d, s, viewer, requester, now, now_unix())
}

fn status_wire_at(
    d: &Daemon,
    s: &mut State,
    viewer: Side,
    requester: Option<&PidNamespace>,
    now: Instant,
    now_ts: f64,
) -> StatusWire {
    let l = line(s, viewer);
    let own_ids: Vec<u64> = s
        .sides
        .get(&viewer)
        .map(|sj| sj.jobs.keys().copied().collect())
        .unwrap_or_default();
    let own_counts = {
        let own_refs: Vec<&Job> = s
            .sides
            .get(&viewer)
            .map(|sj| sj.jobs.values().collect())
            .unwrap_or_default();
        count(s, &l, &own_refs)
    };
    let others: Vec<&Job> = s
        .jobs()
        .filter(|j| j.side != viewer && j.active() && other_visible(s, viewer, j))
        .collect();
    let other_counts = count(s, &l, &others);
    let other_jobs: Vec<OtherJob> = others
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
        .collect();
    let serve = serve_status(d, s, now);
    let next_cache = s.host_cache_next(d.config.host_context_mib);
    let summary = s
        .view
        .card
        .summary(summary(d, s, &serve.phase, &own_counts, &other_counts, now));
    let host_memory = super::preparation::current_meminfo_kib(d).map(|(total_kib, avail_kib)| {
        HostMemory {
            used_mib: total_kib.saturating_sub(avail_kib) / 1024,
            total_mib: total_kib / 1024,
        }
    });
    let owner = if s.ninfer_owns() { "ninfer" } else { "queue" }.to_string();
    let host_cache_current_mib = s.host_cache_current;
    let host_cache_pending_mib = if next_cache != s.host_cache_current {
        next_cache
    } else {
        None
    };
    let gpu_processes = s.view.card.processes();
    let card = super::card::telemetry(d, s);
    let device_lost = s.view.card.loss().cloned();
    let ninfer_error = if viewer == Side::Container {
        s.ninfer.error.clone()
    } else {
        None
    };
    let external_gpus: Vec<ExternalGpuView> = s
        .external_gpus
        .values()
        .filter(|gpu| gpu.authorized_sides.contains(&viewer))
        .map(|gpu| gpu.view(s, viewer))
        .collect();
    let external_plugins: Vec<ExternalPluginView> = s
        .external_plugins
        .values()
        .filter(|plugin| plugin.authorized_sides.contains(&viewer))
        .map(|plugin| plugin.view(s, viewer))
        .collect();
    let plugin_tabs: Vec<PluginTabView> = s
        .external_plugin_tabs
        .values()
        .filter(|tab| tab.authorized_sides.contains(&viewer))
        .map(|tab| tab.view())
        .collect();
    let restart_drain = super::durable::restart_drain_view(s);
    let pending_work = super::durable::list_pending(s, viewer);
    let local_alias = local_machine_alias(d, s);
    let rentals = build_rentals_snapshot(s, viewer, &card, &owner, &local_alias, now_ts);
    let disks = build_disks_snapshot(s, viewer, now_ts);

    let title_ver = d.t3.title_version();
    let mut title_cache: HashMap<String, Option<ThreadTitleInfo>> = HashMap::new();
    let mut jobs = Vec::with_capacity(own_ids.len());
    let mut new_caches: Vec<(u64, TerminalJsonCache)> = Vec::new();
    for id in own_ids {
        let Some(j) = s.job(viewer, id) else {
            continue;
        };
        if cacheable_terminal(j) {
            let receipts_len = j.turn_receipts.len();
            let alerts_len = j.alerts.len();
            if let Some(hit) = j.cached_terminal_json.as_ref().filter(|c| {
                c.title_version == title_ver
                    && c.state == j.state
                    && c.runs == j.runs
                    && c.receipts_len == receipts_len
                    && c.alerts_len == alerts_len
            }) {
                // Keep stale-while-revalidate title prefetch alive for missing titles without rebuilding JSON.
                if j.spec.agent_id.is_some() {
                    let _ = lookup_title(d, &mut title_cache, j.spec.agent_id.as_deref());
                }
                jobs.push(OwnJobWire::Cached(Arc::clone(&hit.raw)));
                continue;
            }
            let title_info = lookup_title(d, &mut title_cache, j.spec.agent_id.as_deref());
            let built = own_job_with_title(title_info, s, &l, j);
            let encoded = serde_json::to_string(&built).expect("serializable");
            let raw = Arc::new(RawValue::from_string(encoded).expect("valid json"));
            new_caches.push((
                id,
                TerminalJsonCache {
                    title_version: title_ver,
                    state: j.state,
                    runs: j.runs,
                    receipts_len,
                    alerts_len,
                    raw: Arc::clone(&raw),
                },
            ));
            jobs.push(OwnJobWire::Cached(raw));
        } else {
            let title_info = lookup_title(d, &mut title_cache, j.spec.agent_id.as_deref());
            jobs.push(OwnJobWire::Live(Box::new(OwnJob {
                gpu_processes: viewed_processes(j, requester),
                ..own_job_with_title(title_info, s, &l, j)
            })));
        }
    }
    if let Some(sj) = s.sides.get_mut(&viewer) {
        for (id, entry) in new_caches {
            if let Some(j) = sj.jobs.get_mut(&id) {
                j.cached_terminal_json = Some(entry);
            }
        }
    }

    StatusWire {
        summary,
        serve,
        serve_wanted: s.serve_wanted,
        owner,
        profiles: d.config.profiles.clone(),
        host_cache_current_mib,
        host_cache_pending_mib,
        host_memory,
        gpu_processes,
        card,
        device_lost,
        jobs,
        other_jobs,
        own: own_counts,
        others: other_counts,
        line: l.entries,
        ninfer_error,
        external_gpus,
        external_plugins,
        plugin_tabs,
        restart_drain,
        pending_work,
        local_machine_alias: Some(local_alias),
        rentals,
        disks,
    }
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
    status_at(d, s, viewer, requester, now, now_unix())
}

fn status_at(
    d: &Daemon,
    s: &State,
    viewer: Side,
    requester: Option<&PidNamespace>,
    now: Instant,
    now_ts: f64,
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
    let mut title_cache: HashMap<String, Option<ThreadTitleInfo>> = HashMap::new();
    let owner = if s.ninfer_owns() { "ninfer" } else { "queue" }.to_string();
    let card = super::card::telemetry(d, s);
    let local_alias = local_machine_alias(d, s);
    let rentals = build_rentals_snapshot(s, viewer, &card, &owner, &local_alias, now_ts);
    let disks = build_disks_snapshot(s, viewer, now_ts);
    Status {
        summary,
        serve,
        serve_wanted: s.serve_wanted,
        owner,
        profiles: d.config.profiles.clone(),
        host_cache_current_mib: s.host_cache_current,
        host_cache_pending_mib: if next_cache != s.host_cache_current {
            next_cache
        } else {
            None
        },
        host_memory,
        gpu_processes: s.view.card.processes(),
        card,
        device_lost: s.view.card.loss().cloned(),
        jobs: own
            .iter()
            .map(|j| {
                let title_info = lookup_title(d, &mut title_cache, j.spec.agent_id.as_deref());
                OwnJob {
                    gpu_processes: viewed_processes(j, requester),
                    ..own_job_with_title(title_info, s, &l, j)
                }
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
        restart_drain: super::durable::restart_drain_view(s),
        pending_work: super::durable::list_pending(s, viewer),
        local_machine_alias: Some(local_alias),
        rentals,
        disks,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{Mode, Reply};
    use crate::switch::control::tests::{daemon, enter, spec};
    use crate::switch::t3_notify::ThreadTitleInfo;

    const SIDE: Side = Side::Host(1000);

    #[test]
    fn status_wire_matches_status_and_caches_immutable_terminal_jobs() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let mut sp = spec(Some("uid-1000"));
        sp.mode = Mode::Exclusive;
        sp.vram = 0;
        sp.agent_id = Some("T3-cache-test-thread".into());
        let (done_id, _) = enter(&d, SIDE, sp.clone(), false, None);
        let (queued_id, _) = enter(&d, SIDE, sp, false, None);

        let now = Instant::now();
        let now_ts = 1_800_000_123.0;
        d.with(|s| {
            let job = s.job_mut(SIDE, done_id).unwrap();
            job.state = JobState::Done;
            job.finished_at = Some(1_800_000_000.0);
            job.exit_code = Some(0);
            job.telemetry.seal();
        });

        // 1. Wire reply deserializes identically to `view::status` and populates cache for terminal job.
        let (plain_val, wire_val) = d.with(|s| {
            let plain = Reply {
                ok: true,
                status: Some(status_at(&d, s, SIDE, None, now, now_ts)),
                ..Reply::default()
            };
            let wire = StatusReplyWire::ok(status_wire_at(&d, s, SIDE, None, now, now_ts));
            assert!(
                s.job(SIDE, done_id).unwrap().cached_terminal_json.is_some(),
                "terminal job should populate wire JSON cache"
            );
            assert!(
                s.job(SIDE, queued_id).unwrap().cached_terminal_json.is_none(),
                "queued job must not populate terminal wire cache"
            );
            (
                serde_json::to_value(&plain).unwrap(),
                serde_json::to_value(&wire).unwrap(),
            )
        });
        assert_eq!(wire_val, plain_val);

        // 2. Second call reuses the exact cached Arc pointer.
        let ptr_before = d.with(|s| {
            Arc::as_ptr(&s.job(SIDE, done_id).unwrap().cached_terminal_json.as_ref().unwrap().raw)
        });
        let ptr_after = d.with(|s| {
            let _ = status_wire(&d, s, SIDE, None, now);
            Arc::as_ptr(&s.job(SIDE, done_id).unwrap().cached_terminal_json.as_ref().unwrap().raw)
        });
        assert_eq!(ptr_before, ptr_after, "second status_wire call should reuse cached Arc");

        // 3. Updating T3 title cache bumps title_version and invalidates the cached JSON cleanly.
        d.t3.seed_title(
            "cache-test-thread",
            ThreadTitleInfo {
                thread_id: "cache-test-thread".into(),
                title: "Resolved Agent Name".into(),
                is_subagent: false,
                parent: None,
            },
        );
        let (wire_after_title, plain_after_title) = d.with(|s| {
            let wire = StatusReplyWire::ok(status_wire_at(&d, s, SIDE, None, now, now_ts));
            let plain = Reply {
                ok: true,
                status: Some(status_at(&d, s, SIDE, None, now, now_ts)),
                ..Reply::default()
            };
            (
                serde_json::to_value(&wire).unwrap(),
                serde_json::to_value(&plain).unwrap(),
            )
        });
        assert_eq!(wire_after_title, plain_after_title);
        let decoded: Reply = serde_json::from_value(wire_after_title).unwrap();
        let done_view = decoded
            .status
            .unwrap()
            .jobs
            .into_iter()
            .find(|j| j.id == done_id)
            .unwrap();
        assert_eq!(done_view.agent_name.as_deref(), Some("Resolved Agent Name"));
    }
}
