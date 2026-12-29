//! Reboot-durable pending work queue (`state_dir/pending_work.json`), zero-process T3 completion
//! notifications (`WatchNotify`), and coordinated host-restart draining (`PrepareRestart` +
//! `ReportCheckpoint`).
//!
//! Unlike same-boot checkpoints in tmpfs `runtime_dir/state.json`, `pending_work.json` is written
//! atomically with `fsync` into `state_dir` so deferred jobs, saved PyTorch restart checkpoints,
//! and pending T3 wakes survive machine reboots cleanly while keeping zero idle waiter processes.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::agent_detect::t3_thread_id;
use crate::protocol::{
    now_unix, CheckpointReport, DeferWorkRequest, JobSpec, JobState,
    NotifyWatchView, PendingWorkOrigin, PendingWorkStatus, PendingWorkView, RestartDrainView,
    RunnerEvent, RESTART_EXIT,
};
use crate::saved_file::{self, Optional};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Job, NPhase, Side, State};

const DURABLE_VERSION: u32 = 1;
const DURABLE_FILE: &str = "pending_work.json";
pub const DEFAULT_RESTART_GRACE_SECS: f64 = 120.0;
const MIN_RESTART_GRACE_SECS: f64 = 1.0;
const MAX_RESTART_GRACE_SECS: f64 = 600.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingWork {
    pub work_id: String,
    pub side: Side,
    pub origin: PendingWorkOrigin,
    pub status: PendingWorkStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub cmd: Vec<String>,
    pub cwd: String,
    pub spec: JobSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_meta: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify_thread: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_handle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_job_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_gpu: Option<String>,
    #[serde(default)]
    pub notified_ready: bool,
    pub saved_at: f64,
    pub updated_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_leased: bool,
}

impl PendingWork {
    pub fn to_view(&self) -> PendingWorkView {
        PendingWorkView {
            work_id: self.work_id.clone(),
            origin: self.origin,
            status: self.status,
            label: self.label.clone(),
            cmd: self.cmd.clone(),
            cwd: self.cwd.clone(),
            spec: self.spec.clone(),
            checkpoint_path: self.checkpoint_path.clone(),
            resume_meta: self.resume_meta.clone(),
            notify_thread: self.notify_thread.clone(),
            original_handle: self.original_handle.clone(),
            active_job_id: self.active_job_id,
            ready_gpu: self.ready_gpu.clone(),
            saved_at: self.saved_at,
            updated_at: self.updated_at,
            reason: self.reason.clone(),
            self_leased: self.self_leased,
        }
    }

    pub fn display_label(&self) -> String {
        self.label
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.spec.identity.as_ref().map(|i| i.default_label()))
            .or_else(|| self.original_handle.clone())
            .unwrap_or_else(|| self.work_id.clone())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotifyWatch {
    pub sub_id: u64,
    pub side: Side,
    pub thread_id: String,
    #[serde(default)]
    pub job_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    #[serde(default)]
    pub fail_fast: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub created_at: f64,
    #[serde(default)]
    pub completed_summaries: Vec<String>,
}

impl NotifyWatch {
    pub fn to_view(&self) -> NotifyWatchView {
        NotifyWatchView {
            sub_id: self.sub_id,
            thread_id: self.thread_id.clone(),
            job_ids: self.job_ids.clone(),
            cluster: self.cluster.clone(),
            fail_fast: self.fail_fast,
            message: self.message.clone(),
            created_at: self.created_at,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestartDrain {
    pub reason: String,
    pub requested_at: f64,
    pub deadline: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify_thread: Option<String>,
    #[serde(default)]
    pub ready: bool,
    #[serde(default)]
    pub ready_notified: bool,
    #[serde(default)]
    pub saved_queued_jobs: usize,
    #[serde(default)]
    pub checkpointed_work_ids: Vec<String>,
}

/// Active per-side subscriber pushing `ReadyToLaunch` work items (`gpu-run resume --watch`).
pub struct WorkWatcher {
    pub id: u64,
    pub side: Side,
    pub tx: mpsc::UnboundedSender<PendingWorkView>,
}

/// In-memory durable queue & notification table owned by `State`.
#[derive(Default)]
pub struct DurableState {
    pub next_work_id: u64,
    pub next_sub_id: u64,
    pub next_watcher_id: u64,
    pub items: Vec<PendingWork>,
    pub watches: Vec<NotifyWatch>,
    pub work_watchers: Vec<WorkWatcher>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SavedDurable {
    version: u32,
    next_work_id: u64,
    next_sub_id: u64,
    #[serde(default)]
    items: Vec<PendingWork>,
    #[serde(default)]
    watches: Vec<NotifyWatch>,
}

fn durable_dir(d: &Daemon) -> Option<&Path> {
    d.state_dir().or_else(|| d.checkpoint_dir())
}

fn durable_path(dir: &Path) -> PathBuf {
    dir.join(DURABLE_FILE)
}

fn write_atomic_fsync(dir: &Path, target: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create durable dir {}: {e}", dir.display()))?;
    let tmp = dir.join(format!(
        ".pending_work.{}.{}.tmp",
        std::process::id(),
        super::state::monotonic_ns()
    ));
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("create {}: {e}", tmp.display()))?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    drop(f);
    if let Err(e) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), target.display()));
    }
    if let Ok(df) = std::fs::File::open(dir) {
        let _ = df.sync_all();
    }
    Ok(())
}

/// Atomically persists `PendingWork` and `NotifyWatch` state to `state_dir/pending_work.json`.
pub fn save_durable(d: &Daemon, s: &State) {
    let Some(dir) = durable_dir(d) else {
        return;
    };
    let snapshot = SavedDurable {
        version: DURABLE_VERSION,
        next_work_id: s.durable.next_work_id,
        next_sub_id: s.durable.next_sub_id,
        items: s.durable.items.clone(),
        watches: s.durable.watches.clone(),
    };
    let Ok(bytes) = serde_json::to_vec(&snapshot) else {
        return;
    };
    let target = durable_path(dir);
    if let Err(e) = write_atomic_fsync(dir, &target, &bytes) {
        eprintln!("gpu-switch: saving {}: {e}", target.display());
    }
}

fn decode_durable(bytes: Vec<u8>) -> Result<SavedDurable, String> {
    let saved: SavedDurable = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    match saved.version {
        DURABLE_VERSION => Ok(saved),
        other => Err(format!(
            "pending_work.json version {other}; this gpu-switch reads version {DURABLE_VERSION}"
        )),
    }
}

/// Restores `state_dir/pending_work.json` on startup. When `post_reboot` is true, resets any
/// previously running work items back to `Saved` and sends one T3 wake summary per owning thread.
pub fn restore_durable(d: &Daemon, post_reboot: bool) -> Result<(), String> {
    let Some(dir) = durable_dir(d) else {
        return Ok(());
    };
    let file = durable_path(dir);
    let saved = match saved_file::read(&file).decode(&file, decode_durable) {
        Optional::Present(saved) => saved,
        Optional::Absent => return Ok(()),
        Optional::Failed(err) => return Err(err),
    };

    let mut boot_notices: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut changed = false;

    d.with(|s| {
        s.durable.next_work_id = saved.next_work_id.max(s.durable.next_work_id);
        s.durable.next_sub_id = saved.next_sub_id.max(s.durable.next_sub_id);
        let now_ts = now_unix();
        s.durable.items = saved.items;
        if post_reboot {
            for item in &mut s.durable.items {
                if item.status != PendingWorkStatus::Saved {
                    item.status = PendingWorkStatus::Saved;
                    item.active_job_id = None;
                    item.ready_gpu = None;
                    item.notified_ready = false;
                    item.updated_at = now_ts;
                    changed = true;
                }
                if let Some(tid) = item.notify_thread.as_ref() {
                    let ckpt = item
                        .checkpoint_path
                        .as_deref()
                        .map(|p| format!(" [ckpt: {p}]"))
                        .unwrap_or_default();
                    boot_notices
                        .entry(tid.clone())
                        .or_default()
                        .push(format!("{} ({}){ckpt}", item.work_id, item.display_label()));
                }
            }
            // Drop ephemeral per-job watches from the previous boot; keep cluster watches if saved work matches.
            let saved_clusters: std::collections::HashSet<&str> = s
                .durable
                .items
                .iter()
                .filter_map(|i| i.spec.cluster.as_deref())
                .collect();
            let before = saved.watches.len();
            s.durable.watches = saved
                .watches
                .into_iter()
                .filter(|w| {
                    w.cluster
                        .as_deref()
                        .is_some_and(|c| saved_clusters.contains(c))
                })
                .collect();
            if s.durable.watches.len() != before {
                changed = true;
            }
        } else {
            s.durable.watches = saved.watches;
        }
        if changed {
            save_durable(d, s);
        }
    });

    if post_reboot {
        for (thread_id, entries) in boot_notices {
            let count = entries.len();
            let preview = entries.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
            let extra = if count > 8 {
                format!(" (+{} more)", count - 8)
            } else {
                String::new()
            };
            let req_id = format!(
                "gpu-switch:boot-resume:{}:{}",
                d.incarnation.boot_id, thread_id
            );
            let msg = format!(
                "gpu-switch: host restarted; {count} saved work item(s) ready to resume: {preview}{extra}. Run `gpu-run resume --all` (or `gpu-run pending` to inspect)."
            );
            d.t3.send_direct(&thread_id, req_id, msg);
        }
    }
    Ok(())
}

/// Normalizes a T3 thread target (`"T3-<uuid>"` or raw non-empty UUID) into the raw thread ID.
pub fn parse_t3_thread(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err("T3 thread id must be 1..=256 bytes".into());
    }
    if let Some(tid) = t3_thread_id(trimmed) {
        return Ok(tid.to_string());
    }
    if trimmed == crate::agent_detect::NOT_AN_AGENT {
        return Err("cannot register T3 notification for I_AM_NOT_AN_AGENT".into());
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b':' | b'.' | b'%'))
    {
        return Ok(trimmed.to_string());
    }
    Err(format!("invalid T3 thread id {raw:?}"))
}

fn next_work_id(s: &mut State) -> String {
    s.durable.next_work_id += 1;
    format!("w{}", s.durable.next_work_id)
}

fn notify_work_watchers(s: &mut State, side: Side, view: &PendingWorkView) {
    s.durable.work_watchers.retain(|w| {
        if w.side != side {
            return true;
        }
        w.tx.send(view.clone()).is_ok()
    });
}

/// Registers a zero-process deferred work item persisted to `state_dir/pending_work.json`.
pub fn defer_work(
    d: &Daemon,
    s: &mut State,
    side: Side,
    req: DeferWorkRequest,
) -> Result<PendingWorkView, String> {
    if req.cmd.is_empty() {
        return Err("deferred work requires a non-empty command".into());
    }
    req.spec.validate()?;
    let notify_thread = match req.notify_thread.as_deref() {
        Some(raw) => Some(parse_t3_thread(raw)?),
        None => req
            .spec
            .agent_id
            .as_deref()
            .and_then(t3_thread_id)
            .map(str::to_string),
    };
    let work_id = next_work_id(s);
    let now_ts = now_unix();
    let mut spec = req.spec;
    spec.work_id = Some(work_id.clone());
    let item = PendingWork {
        work_id,
        side,
        origin: PendingWorkOrigin::Deferred,
        status: PendingWorkStatus::Saved,
        label: req.label,
        cmd: req.cmd,
        cwd: req.cwd,
        spec,
        checkpoint_path: req.checkpoint_path,
        resume_meta: req.resume_meta,
        notify_thread,
        original_handle: None,
        active_job_id: None,
        ready_gpu: None,
        notified_ready: false,
        saved_at: now_ts,
        updated_at: now_ts,
        reason: None,
        self_leased: req.self_leased,
    };
    let view = item.to_view();
    s.durable.items.push(item);
    save_durable(d, s);
    d.keep();
    Ok(view)
}

pub fn list_pending(s: &State, side: Side) -> Vec<PendingWorkView> {
    s.durable
        .items
        .iter()
        .filter(|i| i.side == side)
        .map(PendingWork::to_view)
        .collect()
}

pub fn claim_pending(
    d: &Daemon,
    s: &mut State,
    side: Side,
    work_id: &str,
) -> Result<PendingWorkView, String> {
    if s.restart_drain.is_some() {
        return Err("host restart drain is active; run cancel-restart before resuming work".into());
    }
    let item = s
        .durable
        .items
        .iter_mut()
        .find(|i| i.side == side && i.work_id == work_id)
        .ok_or_else(|| format!("unknown pending work {work_id:?}"))?;
    if item.status == PendingWorkStatus::Running {
        return Err(format!("pending work {work_id:?} is already running"));
    }
    item.status = PendingWorkStatus::Running;
    item.updated_at = now_unix();
    let view = item.to_view();
    save_durable(d, s);
    d.keep();
    Ok(view)
}

pub fn cancel_pending(
    d: &Daemon,
    s: &mut State,
    side: Side,
    work_id: &str,
) -> Result<PendingWorkView, String> {
    let pos = s
        .durable
        .items
        .iter()
        .position(|i| i.side == side && i.work_id == work_id)
        .ok_or_else(|| format!("unknown pending work {work_id:?}"))?;
    let removed = s.durable.items.remove(pos).to_view();
    save_durable(d, s);
    d.keep();
    Ok(removed)
}

pub fn attach_work_watcher(
    s: &mut State,
    side: Side,
) -> (u64, Vec<PendingWorkView>, mpsc::UnboundedReceiver<PendingWorkView>) {
    s.durable.next_watcher_id += 1;
    let id = s.durable.next_watcher_id;
    let (tx, rx) = mpsc::unbounded_channel();
    let initial: Vec<PendingWorkView> = s
        .durable
        .items
        .iter()
        .filter(|i| i.side == side && i.status == PendingWorkStatus::ReadyToLaunch)
        .map(PendingWork::to_view)
        .collect();
    s.durable.work_watchers.push(WorkWatcher { id, side, tx });
    (id, initial, rx)
}

pub fn detach_work_watcher(s: &mut State, id: u64) {
    s.durable.work_watchers.retain(|w| w.id != id);
}

/// Associates a newly submitted/resumed job with its `PendingWork` record if `spec.work_id` is set.
pub fn link_active_job(d: &Daemon, s: &mut State, side: Side, job_id: u64, work_id: &str) {
    let mut changed = false;
    if let Some(item) = s
        .durable
        .items
        .iter_mut()
        .find(|i| i.side == side && i.work_id == work_id)
    {
        item.status = PendingWorkStatus::Running;
        item.active_job_id = Some(job_id);
        item.updated_at = now_unix();
        changed = true;
    }
    if changed {
        save_durable(d, s);
    }
}

/// Promotes `Deferred` pending work to `ReadyToLaunch` when a matching GPU is available and no
/// live queued job stands ahead, waking both T3 threads and any connected `WatchPendingWork` clients.
pub fn promote_ready_deferred(d: &Daemon, s: &mut State) {
    if s.restart_drain.is_some() {
        return;
    }
    let local_free = s.running().next().is_none()
        && !s.ninfer_owns()
        && s.ninfer.phase == NPhase::Idle
        && !s
            .jobs()
            .any(|j| j.state == JobState::Queued && super::external::local_eligible(s, j));

    let mut local_slot_taken = s.durable.items.iter().any(|i| {
        i.status == PendingWorkStatus::ReadyToLaunch && i.ready_gpu.as_deref() == Some("local")
    });
    let mut external_slots_taken: std::collections::HashSet<String> = s
        .durable
        .items
        .iter()
        .filter(|i| i.status == PendingWorkStatus::ReadyToLaunch)
        .filter_map(|i| i.ready_gpu.as_ref().filter(|g| g.as_str() != "local").cloned())
        .collect();

    let mut promoted: Vec<(Side, PendingWorkView, Option<(String, String, String)>)> = Vec::new();
    let now_ts = now_unix();

    let mut candidate_indices: Vec<usize> = s
        .durable
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            item.origin == PendingWorkOrigin::Deferred && item.status == PendingWorkStatus::Saved
        })
        .map(|(idx, _)| idx)
        .collect();
    candidate_indices.sort_by(|&a, &b| {
        let ia = &s.durable.items[a];
        let ib = &s.durable.items[b];
        let key = |i: &PendingWork| {
            (
                u8::from(i.spec.idle_only),
                u8::from(i.spec.max_priority.is_none()),
                std::cmp::Reverse(i.spec.max_priority.unwrap_or(0)),
                std::cmp::Reverse(i.spec.priority),
            )
        };
        key(ia)
            .cmp(&key(ib))
            .then_with(|| ia.saved_at.total_cmp(&ib.saved_at))
    });

    for idx in candidate_indices {
        let (side, spec) = {
            let item = &s.durable.items[idx];
            (item.side, item.spec.clone())
        };
        let target_gpu = find_ready_gpu_for_spec(
            s,
            side,
            &spec,
            local_free && !local_slot_taken,
            &external_slots_taken,
        );
        let Some(gpu_label) = target_gpu else {
            continue;
        };
        if gpu_label == "local" {
            if spec.mode == crate::protocol::Mode::Exclusive {
                local_slot_taken = true;
            }
        } else if spec.mode == crate::protocol::Mode::Exclusive {
            external_slots_taken.insert(gpu_label.clone());
        }
        let item = &mut s.durable.items[idx];
        item.status = PendingWorkStatus::ReadyToLaunch;
        item.ready_gpu = Some(gpu_label.clone());
        item.updated_at = now_ts;
        let t3_msg = if !item.notified_ready {
            item.notified_ready = true;
            item.notify_thread.as_ref().map(|tid| {
                let req_id = format!("gpu-switch:ready:{}", item.work_id);
                let label = item.display_label();
                let note = item
                    .spec
                    .notify_message
                    .as_deref()
                    .map(|m| format!(" Note: {m}"))
                    .unwrap_or_default();
                let body = format!(
                    "gpu-switch: deferred work {} ({label}) is ready to run on {gpu_label}. Run `gpu-run resume {}`.{note}",
                    item.work_id, item.work_id
                );
                (tid.clone(), req_id, body)
            })
        } else {
            None
        };
        promoted.push((side, item.to_view(), t3_msg));
    }

    if !promoted.is_empty() {
        save_durable(d, s);
        for (side, view, t3_msg) in promoted {
            notify_work_watchers(s, side, &view);
            if let Some((tid, req_id, body)) = t3_msg {
                d.t3.send_direct(&tid, req_id, body);
            }
        }
    }
}

fn find_ready_gpu_for_spec(
    s: &State,
    side: Side,
    spec: &JobSpec,
    local_free: bool,
    external_slots_taken: &std::collections::HashSet<String>,
) -> Option<String> {
    let target = spec.execution_target.as_ref();
    let allow_local = target.map_or(true, |t| t.allow_local);
    let allow_external = target.is_some_and(|t| t.allow_external);
    let prefer_external = target.is_some_and(|t| t.effective_prefer_external());

    let local_hw_ok = super::external::local_hardware_profile(s)
        .is_none_or(|local| super::external::match_gpu_hardware_spec(&local, spec).is_ok());

    let ext_gpu = if allow_external {
        s.external_gpus
            .values()
            .find(|gpu| {
                gpu.state.admits_new()
                    && gpu.active_conn().is_some()
                    && !external_slots_taken.contains(&gpu.gpu_id)
                    && gpu.matches_spec_constraints(side, spec)
                    && s.external_running(&gpu.gpu_id).next().is_none()
            })
            .map(|gpu| gpu.gpu_id.clone())
    } else {
        None
    };

    if prefer_external {
        if let Some(id) = ext_gpu {
            return Some(id);
        }
    }
    if allow_local && local_free && local_hw_ok {
        return Some("local".into());
    }
    ext_gpu
}

fn format_job_completion_line(job: &Job) -> String {
    let label = job
        .spec
        .identity
        .as_ref()
        .map(|i| i.default_label())
        .or_else(|| job.label.clone())
        .unwrap_or_else(|| job.handle.clone());
    let gpu = job.assigned_gpu.as_deref().unwrap_or("local");
    let mut parts = vec![format!("{} ({label}): {}", job.handle, job.state.as_str())];
    if let Some(code) = job.exit_code {
        parts.push(format!("exit={code}"));
    }
    if let Some(sig) = job.signal {
        parts.push(format!("sig={sig}"));
    }
    parts.push(format!("gpu={gpu}"));
    if let Some(timing) = job.timing.as_ref() {
        let snap = timing.snapshot(super::state::monotonic_ns());
        if snap.gpu_seconds > 0.0 {
            parts.push(format!("gpu_time={:.1}s", snap.gpu_seconds));
        }
    }
    if let Some(telem) = job.telemetry.summary() {
        if let Some(u) = telem.gpu_utilization.and_then(|f| f.mean) {
            parts.push(format!("util={u:.0}%"));
        }
        if let Some(p) = telem.power_watts.and_then(|f| f.mean) {
            parts.push(format!("power={p:.0}W"));
        }
    }
    if let Some(err) = job.error.as_deref().filter(|e| !e.is_empty()) {
        parts.push(format!("error={err}"));
    }
    if !job.log.is_empty() {
        parts.push(format!("log={}", job.log));
    }
    parts.join(", ")
}

/// Registers a zero-process direct T3 completion watch (`Request::WatchNotify`).
pub fn register_watch(
    d: &Daemon,
    s: &mut State,
    side: Side,
    ids: Vec<u64>,
    cluster: Option<String>,
    thread_id: Option<String>,
    message: Option<String>,
    fail_fast: bool,
) -> Result<(NotifyWatchView, bool), String> {
    let cluster = cluster.map(|c| c.trim().to_string()).filter(|c| !c.is_empty());
    if ids.is_empty() && cluster.is_none() {
        return Err("notify requires at least one job ID or --cluster ID".into());
    }
    if ids.len() > 256 {
        return Err("notify accepts at most 256 job IDs per subscription".into());
    }
    if let Some(msg) = message.as_deref() {
        if msg.len() > 1024 {
            return Err("notify message must be at most 1024 bytes".into());
        }
    }

    // Infer T3 thread from explicit argument or from any target job's `agent_id`.
    let resolved_thread = match thread_id.as_deref() {
        Some(raw) => parse_t3_thread(raw)?,
        None => {
            let inferred = ids
                .iter()
                .filter_map(|id| s.job(side, *id))
                .chain(s.jobs().filter(|j| {
                    j.side == side
                        && cluster.is_some()
                        && j.spec.cluster.as_deref() == cluster.as_deref()
                }))
                .find_map(|j| j.spec.agent_id.as_deref().and_then(t3_thread_id))
                .map(str::to_string);
            inferred.ok_or_else(|| {
                "no T3 thread ID found; pass --thread T3-<uuid> or submit jobs from a T3 thread"
                    .to_string()
            })?
        }
    };

    // Deduplicate job IDs preserving order.
    let mut unique_ids = Vec::with_capacity(ids.len());
    for id in ids {
        if !unique_ids.contains(&id) {
            unique_ids.push(id);
        }
    }

    let mut completed_summaries = Vec::new();
    let mut still_active = false;

    for &id in &unique_ids {
        match s.job(side, id) {
            Some(job) if job.state.is_terminal() => {
                completed_summaries.push(format_job_completion_line(job));
            }
            Some(_) => {
                still_active = true;
            }
            None => {
                return Err(format!("unknown job id {id} for your side"));
            }
        }
    }
    if let Some(ref c) = cluster {
        let mut any_in_cluster = false;
        for job in s
            .jobs()
            .filter(|j| j.side == side && j.spec.cluster.as_deref() == Some(c.as_str()))
        {
            any_in_cluster = true;
            if job.state.is_terminal() {
                if !unique_ids.contains(&job.id) {
                    completed_summaries.push(format_job_completion_line(job));
                }
            } else {
                still_active = true;
            }
        }
        if !any_in_cluster && unique_ids.is_empty() {
            // Allow registering ahead of time or against saved pending work in that cluster.
            let has_pending = s
                .durable
                .items
                .iter()
                .any(|i| i.side == side && i.spec.cluster.as_deref() == Some(c.as_str()));
            if has_pending {
                still_active = true;
            } else {
                return Err(format!("no active or pending jobs found for cluster {c:?}"));
            }
        }
    }

    s.durable.next_sub_id += 1;
    let sub_id = s.durable.next_sub_id;
    let watch = NotifyWatch {
        sub_id,
        side,
        thread_id: resolved_thread,
        job_ids: unique_ids,
        cluster,
        fail_fast,
        message,
        created_at: now_unix(),
        completed_summaries,
    };
    let view = watch.to_view();

    if !still_active {
        // All watched jobs are already terminal; deliver immediately without leaving a watch behind.
        deliver_watch_notification(d, &watch, false);
        save_durable(d, s);
        return Ok((view, true));
    }

    s.durable.watches.push(watch);
    save_durable(d, s);
    Ok((view, false))
}

fn deliver_watch_notification(d: &Daemon, watch: &NotifyWatch, failed_fast: bool) {
    let header = if let Some(ref c) = watch.cluster {
        if failed_fast {
            format!("gpu-switch cluster {c} failed fast:")
        } else {
            format!("gpu-switch cluster {c} finished:")
        }
    } else if watch.job_ids.len() == 1 {
        "gpu-switch job finished:".to_string()
    } else if failed_fast {
        format!("gpu-switch batch ({} jobs) failed fast:", watch.job_ids.len())
    } else {
        format!("gpu-switch batch ({} jobs) finished:", watch.job_ids.len())
    };
    let lines = if watch.completed_summaries.is_empty() {
        "- (completed)".to_string()
    } else {
        watch
            .completed_summaries
            .iter()
            .map(|l| format!("- {l}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let note = watch
        .message
        .as_deref()
        .filter(|m| !m.is_empty())
        .map(|m| format!("\nContext: {m}"))
        .unwrap_or_default();
    let body = format!("{header}\n{lines}{note}");
    let req_id = format!("gpu-switch:notify:{}", watch.sub_id);
    d.t3.send_direct(&watch.thread_id, req_id, body);
}

/// Called from `finish_run` and `end_job` whenever a job reaches a terminal state (or suspends for
/// restart). Updates linked `PendingWork`, fires direct T3 completion notifications, and checks
/// whether an active `prepare-restart` drain is now ready.
pub fn on_job_finished(d: &Daemon, s: &mut State, side: Side, job_id: u64) {
    let Some(job_snapshot) = s.job(side, job_id).map(|j| {
        (
            j.handle.clone(),
            j.label.clone(),
            j.cmd.clone(),
            j.cwd.clone(),
            j.spec.clone(),
            j.state,
            j.exit_code,
            j.checkpoint_saved,
            j.self_leased,
            format_job_completion_line(j),
        )
    }) else {
        return;
    };
    let (
        handle,
        label,
        cmd,
        cwd,
        mut spec,
        state,
        exit_code,
        checkpoint_saved,
        self_leased,
        summary_line,
    ) = job_snapshot;
    let work_id = spec.work_id.clone();
    let cluster = spec.cluster.clone();
    let notify_on_complete = spec.notify_on_complete;
    let notify_message = spec.notify_message.clone();
    let agent_id = spec.agent_id.clone();

    let mut durable_changed = false;
    let is_restart_suspend = checkpoint_saved
        || exit_code == Some(RESTART_EXIT)
        || (s.restart_drain.is_some() && state == JobState::Yielded && exit_code != Some(0));

    if let Some(ref wid) = work_id {
        if is_restart_suspend {
            if let Some(item) = s
                .durable
                .items
                .iter_mut()
                .find(|i| i.side == side && i.work_id == *wid)
            {
                item.status = PendingWorkStatus::Saved;
                item.origin = PendingWorkOrigin::RestartSuspended;
                item.active_job_id = None;
                item.ready_gpu = None;
                item.notified_ready = false;
                item.updated_at = now_unix();
                durable_changed = true;
            }
        } else if state.is_terminal() {
            let before = s.durable.items.len();
            s.durable
                .items
                .retain(|i| !(i.side == side && i.work_id == *wid));
            if s.durable.items.len() != before {
                durable_changed = true;
            }
        }
    } else if (checkpoint_saved || exit_code == Some(RESTART_EXIT)) && !cmd.is_empty() {
        // Auto-persist jobs that saved state to their own checkpoint store and exited RESTART_EXIT (77)
        // without explicitly writing GPU_QUEUE_RESTART_SAVED_FILE / ReportCheckpoint.
        let wid = next_work_id(s);
        let now_ts = now_unix();
        spec.work_id = Some(wid.clone());
        let notify_tid = agent_id
            .as_deref()
            .and_then(t3_thread_id)
            .map(str::to_string);
        let reason = s
            .restart_drain
            .as_ref()
            .map(|r| r.reason.clone())
            .or_else(|| Some("exited with RESTART_EXIT (77)".into()));
        s.durable.items.push(PendingWork {
            work_id: wid.clone(),
            side,
            origin: PendingWorkOrigin::RestartSuspended,
            status: PendingWorkStatus::Saved,
            label,
            cmd,
            cwd,
            spec,
            checkpoint_path: None,
            resume_meta: None,
            notify_thread: notify_tid,
            original_handle: Some(handle.clone()),
            active_job_id: None,
            ready_gpu: None,
            notified_ready: false,
            saved_at: now_ts,
            updated_at: now_ts,
            reason,
            self_leased,
        });
        if let Some(job) = s.job_mut(side, job_id) {
            job.spec.work_id = Some(wid.clone());
            job.checkpoint_saved = true;
        }
        if let Some(drain) = &mut s.restart_drain {
            if !drain.checkpointed_work_ids.contains(&wid) {
                drain.checkpointed_work_ids.push(wid.clone());
            }
        }
        eprintln!("gpu-switch: job {handle} exited RESTART_EXIT (77); auto-saved as {wid} for post-restart resume");
        durable_changed = true;
    }

    // Track which `(thread_id)` already got notified by an explicit `NotifyWatch` for this job.
    let mut notified_threads: HashMap<String, bool> = HashMap::new();
    if !is_restart_suspend {
        let mut remaining_watches = Vec::with_capacity(s.durable.watches.len());
        let watches = std::mem::take(&mut s.durable.watches);

        for mut watch in watches {
            if watch.side != side {
                remaining_watches.push(watch);
                continue;
            }
            let matches_id = watch.job_ids.contains(&job_id);
            let matches_cluster = watch.cluster.is_some() && watch.cluster == cluster;
            if !matches_id && !matches_cluster {
                remaining_watches.push(watch);
                continue;
            }
            watch.completed_summaries.push(summary_line.clone());
            durable_changed = true;

            let failed_fast =
                watch.fail_fast && matches!(state, JobState::Failed | JobState::Killed);
            let ids_done = watch
                .job_ids
                .iter()
                .all(|&id| s.job(side, id).is_none_or(|j| j.state.is_terminal()));
            let cluster_done = match watch.cluster.as_deref() {
                Some(c) => {
                    !s.jobs().any(|j| {
                        j.side == side && !j.state.is_terminal() && j.spec.cluster.as_deref() == Some(c)
                    }) && !s.durable.items.iter().any(|i| {
                        i.side == side && i.spec.cluster.as_deref() == Some(c)
                    })
                }
                None => true,
            };

            if failed_fast || (ids_done && cluster_done) {
                notified_threads.insert(watch.thread_id.clone(), true);
                deliver_watch_notification(d, &watch, failed_fast);
            } else {
                remaining_watches.push(watch);
            }
        }
        s.durable.watches = remaining_watches;
    }

    // Deliver standalone `spec.notify_on_complete` unless an explicit watch just notified the same thread.
    if notify_on_complete && state.is_terminal() && !is_restart_suspend {
        if let Some(tid) = agent_id.as_deref().and_then(t3_thread_id) {
            if !notified_threads.contains_key(tid) {
                let note = notify_message
                    .as_deref()
                    .filter(|m| !m.is_empty())
                    .map(|m| format!("\nContext: {m}"))
                    .unwrap_or_default();
                let body = format!("gpu-switch job finished:\n- {summary_line}{note}");
                let req_id = format!("gpu-switch:done:{handle}:{}", now_unix() as u64);
                d.t3.send_direct(tid, req_id, body);
            }
        }
    }

    if durable_changed {
        save_durable(d, s);
    }

    check_restart_ready(d, s);
}

/// Records a checkpoint saved by an active job (either `Lease::report_checkpoint` or
/// `RunnerReport::Checkpoint`) into durable `state_dir/pending_work.json`.
pub fn report_checkpoint(
    d: &Daemon,
    s: &mut State,
    side: Side,
    job_id: u64,
    report: CheckpointReport,
) -> Result<PendingWorkView, String> {
    let ckpt_path = report.checkpoint_path.trim().to_string();
    if ckpt_path.is_empty() || ckpt_path.len() > 4096 {
        return Err("checkpoint_path must be 1..=4096 bytes".into());
    }
    let job_info = {
        let job = s
            .job(side, job_id)
            .ok_or_else(|| format!("unknown job {job_id}"))?;
        if job.state.is_terminal() {
            return Err(format!("job {} is already terminal", job.handle));
        }
        (
            job.handle.clone(),
            job.label.clone(),
            job.cmd.clone(),
            job.cwd.clone(),
            job.spec.clone(),
            job.self_leased,
        )
    };
    let (handle, label, job_cmd, job_cwd, mut spec, job_self_leased) = job_info;
    let self_leased = report.self_leased || job_self_leased;
    let cmd = if report.resume_cmd.is_empty() {
        job_cmd
    } else {
        report.resume_cmd
    };
    let cwd = report.cwd.filter(|c| !c.is_empty()).unwrap_or(job_cwd);
    let notify_thread = spec
        .agent_id
        .as_deref()
        .and_then(t3_thread_id)
        .map(str::to_string);
    let now_ts = now_unix();

    let work_id = if let Some(existing_id) = spec.work_id.clone() {
        if let Some(existing) = s
            .durable
            .items
            .iter_mut()
            .find(|i| i.side == side && i.work_id == existing_id)
        {
            existing.origin = PendingWorkOrigin::RestartSuspended;
            existing.status = PendingWorkStatus::Saved;
            existing.checkpoint_path = Some(ckpt_path.clone());
            if !cmd.is_empty() {
                existing.cmd = cmd.clone();
            }
            if !cwd.is_empty() {
                existing.cwd = cwd.clone();
            }
            if report.resume_meta.is_some() {
                existing.resume_meta = report.resume_meta.clone();
            }
            existing.self_leased = existing.self_leased || self_leased;
            existing.original_handle = Some(handle.clone());
            existing.updated_at = now_ts;
            existing.reason = s
                .restart_drain
                .as_ref()
                .map(|r| r.reason.clone())
                .or_else(|| Some("checkpoint saved".into()));
            existing_id
        } else {
            let wid = next_work_id(s);
            spec.work_id = Some(wid.clone());
            s.durable.items.push(PendingWork {
                work_id: wid.clone(),
                side,
                origin: PendingWorkOrigin::RestartSuspended,
                status: PendingWorkStatus::Saved,
                label,
                cmd,
                cwd,
                spec,
                checkpoint_path: Some(ckpt_path.clone()),
                resume_meta: report.resume_meta,
                notify_thread,
                original_handle: Some(handle.clone()),
                active_job_id: Some(job_id),
                ready_gpu: None,
                notified_ready: false,
                saved_at: now_ts,
                updated_at: now_ts,
                reason: s
                    .restart_drain
                    .as_ref()
                    .map(|r| r.reason.clone())
                    .or_else(|| Some("checkpoint saved".into())),
                self_leased,
            });
            wid
        }
    } else {
        let wid = next_work_id(s);
        spec.work_id = Some(wid.clone());
        s.durable.items.push(PendingWork {
            work_id: wid.clone(),
            side,
            origin: PendingWorkOrigin::RestartSuspended,
            status: PendingWorkStatus::Saved,
            label,
            cmd,
            cwd,
            spec,
            checkpoint_path: Some(ckpt_path.clone()),
            resume_meta: report.resume_meta,
            notify_thread,
            original_handle: Some(handle.clone()),
            active_job_id: Some(job_id),
            ready_gpu: None,
            notified_ready: false,
            saved_at: now_ts,
            updated_at: now_ts,
            reason: s
                .restart_drain
                .as_ref()
                .map(|r| r.reason.clone())
                .or_else(|| Some("checkpoint saved".into())),
            self_leased,
        });
        wid
    };

    let draining = s.restart_drain.is_some();
    if let Some(job) = s.job_mut(side, job_id) {
        job.spec.work_id = Some(work_id.clone());
        job.checkpoint_saved = true;
        if job.end_reason.is_none() && draining {
            job.end_reason = Some((
                JobState::Yielded,
                format!("saved restart checkpoint ({work_id}): {ckpt_path}"),
            ));
        }
    }
    if let Some(drain) = &mut s.restart_drain {
        if !drain.checkpointed_work_ids.contains(&work_id) {
            drain.checkpointed_work_ids.push(work_id.clone());
        }
    }
    save_durable(d, s);
    d.keep();
    let view = s
        .durable
        .items
        .iter()
        .find(|i| i.side == side && i.work_id == work_id)
        .expect("just inserted")
        .to_view();
    eprintln!("gpu-switch: job {handle} recorded checkpoint {work_id} at {ckpt_path}");
    Ok(view)
}

/// Begins a host restart drain: freezes new admissions, stops NInfer, persists queued jobs to
/// durable disk, and signals every active job with `ShutdownKind::Restart`.
pub fn prepare_restart(
    d: &Daemon,
    s: &mut State,
    grace_secs: Option<f64>,
    reason: Option<String>,
    checkpoint_dir: Option<String>,
    notify_thread: Option<String>,
) -> Result<RestartDrainView, String> {
    let grace = grace_secs.unwrap_or(DEFAULT_RESTART_GRACE_SECS);
    if !grace.is_finite() || !(MIN_RESTART_GRACE_SECS..=MAX_RESTART_GRACE_SECS).contains(&grace) {
        return Err(format!(
            "prepare-restart grace_secs must be {MIN_RESTART_GRACE_SECS}..={MAX_RESTART_GRACE_SECS}"
        ));
    }
    let notify_thread = match notify_thread.as_deref() {
        Some(raw) => Some(parse_t3_thread(raw)?),
        None => None,
    };
    let reason = reason
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
        .unwrap_or_else(|| "host restart requested".into());
    let checkpoint_dir = checkpoint_dir
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty());

    let now_ts = now_unix();
    let deadline = now_ts + grace;

    // Stop NInfer if active (or remove from queue) and block new admissions.
    if s.ninfer.phase == NPhase::Queued {
        s.ninfer.phase = NPhase::Idle;
        s.switch_to_ninfer = false;
    } else if s.ninfer_owns() {
        s.switch_requested = true;
        s.switch_to_ninfer = false;
        s.restart_requested = false;
    }

    let mut saved_queued_jobs = 0usize;
    // Per owning T3 thread: (active_handles, saved_queued_summaries, revoked_queued_handles)
    let mut thread_warnings: BTreeMap<String, (Vec<String>, Vec<String>, Vec<String>)> =
        BTreeMap::new();
    let queued_keys: Vec<(Side, u64)> = s
        .jobs()
        .filter(|j| j.state == JobState::Queued)
        .map(|j| (j.side, j.id))
        .collect();

    for (side, id) in queued_keys {
        let Some((handle, label, cmd, cwd, spec, is_lease, self_leased)) = s.job(side, id).map(|j| {
            (
                j.handle.clone(),
                j.label.clone(),
                j.cmd.clone(),
                j.cwd.clone(),
                j.spec.clone(),
                j.is_lease(),
                j.self_leased,
            )
        }) else {
            continue;
        };

        // Persist queued commands (and any job with a resume command) to durable disk.
        let saved_wid = if !cmd.is_empty() {
            let wid = spec.work_id.clone().unwrap_or_else(|| next_work_id(s));
            let mut saved_spec = spec.clone();
            saved_spec.work_id = Some(wid.clone());
            let notify_tid = saved_spec
                .agent_id
                .as_deref()
                .and_then(t3_thread_id)
                .map(str::to_string);
            if !s
                .durable
                .items
                .iter()
                .any(|i| i.side == side && i.work_id == wid)
            {
                s.durable.items.push(PendingWork {
                    work_id: wid.clone(),
                    side,
                    origin: PendingWorkOrigin::RestartSuspended,
                    status: PendingWorkStatus::Saved,
                    label,
                    cmd,
                    cwd,
                    spec: saved_spec,
                    checkpoint_path: None,
                    resume_meta: None,
                    notify_thread: notify_tid,
                    original_handle: Some(handle.clone()),
                    active_job_id: None,
                    ready_gpu: None,
                    notified_ready: false,
                    saved_at: now_ts,
                    updated_at: now_ts,
                    reason: Some(reason.clone()),
                    self_leased,
                });
            }
            saved_queued_jobs += 1;
            Some(wid)
        } else {
            None
        };

        if let Some(tid) = spec.agent_id.as_deref().and_then(t3_thread_id) {
            let entry = thread_warnings.entry(tid.to_string()).or_default();
            if let Some(ref wid) = saved_wid {
                entry.1.push(format!("{handle}->{wid}"));
            } else {
                entry.2.push(handle.clone());
            }
        }

        if let Some(job) = s.job_mut(side, id) {
            if let Some(ref wid) = saved_wid {
                job.spec.work_id = Some(wid.clone());
                job.checkpoint_saved = true;
                if !is_lease {
                    job.runner(RunnerEvent::RestartSuspended {
                        work_id: wid.clone(),
                    });
                }
            }
            if is_lease {
                job.revoke_for_restart(format!("host restart drain: {reason}"));
            }
        }
        super::daemon::end_job(
            d,
            s,
            side,
            id,
            JobState::Yielded,
            format!("suspended to disk for host restart: {reason}"),
        );
    }

    s.restart_drain = Some(RestartDrain {
        reason: reason.clone(),
        requested_at: now_ts,
        deadline,
        checkpoint_dir: checkpoint_dir.clone(),
        notify_thread,
        ready: false,
        ready_notified: false,
        saved_queued_jobs,
        checkpointed_work_ids: Vec::new(),
    });

    // Signal every active running/stopping job to save its state to disk and exit cleanly.
    let active_keys: Vec<(Side, u64)> = s
        .jobs()
        .filter(|j| matches!(j.state, JobState::Running | JobState::Stopping))
        .map(|j| (j.side, j.id))
        .collect();
    let grace_dur = Duration::from_secs_f64(grace);
    for (side, id) in active_keys {
        if let Some((handle, agent_id)) = s
            .job(side, id)
            .map(|j| (j.handle.clone(), j.spec.agent_id.clone()))
        {
            if let Some(tid) = agent_id.as_deref().and_then(t3_thread_id) {
                thread_warnings
                    .entry(tid.to_string())
                    .or_default()
                    .0
                    .push(handle);
            }
        }
        let external = s
            .job(side, id)
            .and_then(|j| j.assigned_gpu.clone().map(|g| (g, j.handle.clone())));
        if let Some((gpu_id, handle)) = external {
            super::external::notify_job_restart_signal(
                s,
                &gpu_id,
                &handle,
                &reason,
                grace,
                deadline,
                checkpoint_dir.clone(),
            );
        }
        if let Some(job) = s.job_mut(side, id) {
            super::enforcement::signal_restart(
                d,
                job,
                grace_dur,
                &reason,
                checkpoint_dir.clone(),
            );
        }
    }

    // Drain/release all registered paid/untrusted external rentals (idle ones tear down immediately
    // instead of leaking across reboot; busy ones drain once active jobs finish checkpointing).
    let released_ext_slots = super::rental_gov::release_all_rentals_for_restart(
        d,
        s,
        &reason,
        grace.ceil().max(1.0) as u64,
        now_ts,
    );
    if released_ext_slots > 0 {
        eprintln!(
            "gpu-switch: prepare-restart emitted graceful ReleaseRental across {released_ext_slots} external GPU slot(s)"
        );
    }

    // Send one advance-warning T3 notice per owning thread with affected active or queued jobs.
    for (tid, (active, saved, revoked)) in thread_warnings {
        let mut parts = Vec::new();
        if !active.is_empty() {
            parts.push(format!(
                "active job(s) signaled to save checkpoints within {grace:.0}s: [{}]",
                active.join(", ")
            ));
        }
        if !saved.is_empty() {
            parts.push(format!(
                "queued job(s) saved to pending_work.json: [{}]",
                saved.join(", ")
            ));
        }
        if !revoked.is_empty() {
            parts.push(format!(
                "queued lease(s) revoked without resume_cmd (re-submit after reboot): [{}]",
                revoked.join(", ")
            ));
        }
        if !parts.is_empty() {
            let req_id = format!("gpu-switch:prepare-restart:{}:{tid}", now_ts as u64);
            let msg = format!(
                "gpu-switch: host restart drain started ({reason}). {}.",
                parts.join("; ")
            );
            d.t3.send_direct(&tid, req_id, msg);
        }
    }

    save_durable(d, s);
    check_restart_ready(d, s);
    d.keep();

    Ok(restart_drain_view(s).expect("restart drain just set"))
}

pub fn cancel_restart(d: &Daemon, s: &mut State) -> Result<(), String> {
    if s.restart_drain.is_none() {
        return Err("no restart drain is active".into());
    }
    s.restart_drain = None;
    d.keep();
    eprintln!("gpu-switch: host restart drain cancelled; admissions resumed");
    Ok(())
}

/// Checks whether an active `prepare-restart` drain has finished draining all active jobs and NInfer.
pub fn check_restart_ready(d: &Daemon, s: &mut State) {
    let active_jobs = s
        .jobs()
        .filter(|j| matches!(j.state, JobState::Running | JobState::Stopping))
        .count();
    let ninfer_busy = !matches!(s.ninfer.phase, NPhase::Idle);

    let to_notify = {
        let Some(drain) = &mut s.restart_drain else {
            return;
        };
        let now_ready = active_jobs == 0 && !ninfer_busy;
        drain.ready = now_ready;
        if now_ready && !drain.ready_notified {
            drain.ready_notified = true;
            let ckpt_n = drain.checkpointed_work_ids.len();
            let q_n = drain.saved_queued_jobs;
            let ids = drain.checkpointed_work_ids.join(", ");
            drain.notify_thread.as_ref().map(|tid| {
                let req_id = format!("gpu-switch:restart-ready:{}", drain.requested_at as u64);
                let ckpt_part = if ckpt_n > 0 {
                    format!("{ckpt_n} active job(s) checkpointed ({ids})")
                } else {
                    "0 active jobs required checkpointing".to_string()
                };
                let msg = format!(
                    "gpu-switch: ready for host restart ({}). {ckpt_part}, {q_n} queued job(s) saved to disk. After restart run `gpu-run resume --all`.",
                    drain.reason
                );
                (tid.clone(), req_id, msg)
            })
        } else {
            None
        }
    };

    if let Some((tid, req_id, msg)) = to_notify {
        save_durable(d, s);
        d.t3.send_direct(&tid, req_id, msg);
    }
}

pub fn restart_drain_view(s: &State) -> Option<RestartDrainView> {
    let drain = s.restart_drain.as_ref()?;
    let pending_handles: Vec<String> = s
        .jobs()
        .filter(|j| matches!(j.state, JobState::Running | JobState::Stopping))
        .map(|j| j.handle.clone())
        .collect();
    let ninfer_busy = !matches!(s.ninfer.phase, NPhase::Idle);
    let ready = drain.ready || (pending_handles.is_empty() && !ninfer_busy);
    Some(RestartDrainView {
        active: true,
        ready,
        reason: drain.reason.clone(),
        requested_at: drain.requested_at,
        deadline: drain.deadline,
        checkpoint_dir: drain.checkpoint_dir.clone(),
        active_jobs_remaining: pending_handles.len(),
        checkpointed_jobs: drain.checkpointed_work_ids.len(),
        saved_queued_jobs: drain.saved_queued_jobs,
        pending_handles,
        checkpointed_work_ids: drain.checkpointed_work_ids.clone(),
    })
}

/// Checks whether a job has exceeded its restart deadline (already enforced via `schedule_kill`,
/// kept here for instant status transitions when NInfer finishes stopping).
pub fn reconcile(d: &Daemon, s: &mut State, _now: Instant) {
    if s.restart_drain.is_some() {
        check_restart_ready(d, s);
    } else {
        promote_ready_deferred(d, s);
    }
}
