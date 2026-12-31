//! gpu-switch's state on disk: one task saves it while gpu-switch serves, after changes and when asked, and the
//! shutdown stops that task and saves last; read at start, so a restart (a rebuild switch) keeps the line and the
//! grants. Restored jobs are detached until their clients resume them.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{oneshot, watch};

use crate::protocol::{JobSpec, JobState, Placement, Sig};
use crate::saved_file::{self, Optional};
use crate::switch::config::secs;
use crate::switch::daemon::Daemon;
use crate::switch::state::*;

const VERSION: u32 = 1;
const FILE: &str = "state.json";
const PREFS_FILE: &str = "prefs.json";
pub(crate) const DEBOUNCE: Duration = Duration::from_millis(100);

/// Reboot-persistent preferences stored in `state_dir/prefs.json` when live checkpoints are split into
/// a tmpfs `runtime_dir`. Written only when one of these fields actually changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SavedPrefs {
    version: u32,
    serve_wanted: bool,
    profile_override: Option<String>,
    host_cache_override: Option<u64>,
    profile_current: Option<String>,
    host_cache_current: Option<u64>,
}

impl SavedPrefs {
    fn from_saved(saved: &Saved) -> SavedPrefs {
        SavedPrefs {
            version: VERSION,
            serve_wanted: saved.serve_wanted,
            profile_override: saved.profile_override.clone(),
            host_cache_override: saved.host_cache_override,
            profile_current: saved.profile_current.clone(),
            host_cache_current: saved.host_cache_current,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Saved {
    version: u32,
    boot_id: String,
    serve_wanted: bool,
    switch_requested: bool,
    restart_requested: bool,
    switch_to_ninfer: bool,
    profile_override: Option<String>,
    host_cache_override: Option<u64>,
    profile_current: Option<String>,
    host_cache_current: Option<u64>,
    ninfer: SavedNinfer,
    sides: Vec<SavedSide>,
    /// What the card's owner keeps across a restart; none from a gpu-switch before card losses.
    #[serde(default)]
    card: Option<super::card::SavedCard>,
    /// Cluster alert rate-limiting / suppressed-alert state across smooth handovers.
    #[serde(default)]
    clusters: std::collections::HashMap<String, super::t3_notify::ClusterState>,
    /// Registered external GPUs preserved across smooth daemon restarts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    external_gpus: Vec<super::external::SavedExternalGpu>,
    /// Machine-scoped rental governance state preserved across smooth daemon restarts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rental_gov: Vec<super::rental_gov::MachineGovernance>,
    /// Recent non-owner consumer T3 thread IDs per normalized `gpu_class` preserved across smooth restarts.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    recent_external_consumers: std::collections::BTreeMap<String, Vec<super::rental_gov::RecentConsumer>>,
    #[serde(default)]
    external_loss_seq: u64,
    #[serde(default)]
    machine_aliases: crate::gpu_display::MachineAliasRegistry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restart_drain: Option<super::durable::RestartDrain>,
}

#[derive(Serialize, Deserialize)]
struct SavedNinfer {
    phase: NPhase,
    key: Placement,
    ns_pid: Option<u32>,
    host_pid: Option<u32>,
    error: Option<String>,
    failed: bool,
    restart: bool,
}

#[derive(Serialize, Deserialize)]
struct SavedSide {
    side: Side,
    prefix: String,
    next_id: u64,
    jobs: Vec<SavedJob>,
}

#[derive(Serialize, Deserialize)]
struct SavedPolice {
    #[serde(default = "super::compute_watchdog::ComputeWatchdog::legacy")]
    compute_watchdog: super::compute_watchdog::ComputeWatchdog,
    #[serde(default)]
    shared_spent: f64,
    #[serde(default)]
    shared_sample_at: Option<u64>,
    #[serde(default)]
    allocated: bool,
    used_compute: bool,
    startup_since: Option<u64>,
    startup_fired: bool,
    idle_since: Option<u64>,
    idle_stage: u8,
    idle_stage_at: Option<u64>,
    #[serde(default)]
    concluded: bool,
    #[serde(default)]
    reported: bool,
}

#[derive(Serialize, Deserialize)]
struct SavedJob {
    #[serde(default)]
    gpu_start: Option<super::gpu_start::Phase>,
    #[serde(default)]
    retention: Option<super::retention::Retention>,
    #[serde(default)]
    settled_vram: Option<u64>,
    #[serde(default)]
    terminal_status: Option<crate::protocol::TerminalStatus>,
    #[serde(default)]
    violations: Vec<crate::protocol::Violation>,
    #[serde(default)]
    alerts: Vec<crate::protocol::JobAlert>,
    #[serde(default)]
    alerts_fired: std::collections::HashSet<crate::protocol::AlertKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_alerts: Vec<(crate::protocol::AlertKind, String)>,
    #[serde(default)]
    train_efficiency_checked: bool,
    #[serde(default)]
    alert_batch_flushed_run: u32,
    #[serde(default)]
    no_util_budget_warned_run: u32,
    #[serde(default)]
    no_util_budget_stage: u8,
    #[serde(default)]
    main_phase_started_at: Option<u64>,
    #[serde(default)]
    run_telem_baseline_secs: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lineage: Vec<(u32, u64)>,
    #[serde(default)]
    device_lost: Vec<crate::protocol::GrantLoss>,
    #[serde(default)]
    timing: Option<super::timing::Timing>,
    /// Kept only while it can still grow: a sealed job's figures are final and were reported, and every save
    /// rewrites the whole state.
    #[serde(default, skip_serializing_if = "super::telemetry::Record::is_empty")]
    telemetry: super::telemetry::Record,
    id: u64,
    handle: String,
    spec: JobSpec,
    /// Saved by gpu-switch builds before shares as none: the side's pool.
    #[serde(default)]
    share: Option<String>,
    cmd: Vec<String>,
    label: Option<String>,
    group: Option<String>,
    lease: bool,
    token: String,
    cwd: String,
    log: String,
    state: JobState,
    exit_code: Option<i32>,
    signal: Option<i32>,
    error: Option<String>,
    runner_pid: u32,
    pid_inner: Option<u32>,
    pid_host: Option<u32>,
    submitted_at: f64,
    started_at: Option<f64>,
    finished_at: Option<f64>,
    /// Written to the history; none before it.
    #[serde(default)]
    archived: bool,
    #[serde(default)]
    entered_ns: Option<u64>,
    key: Placement,
    requeued: bool,
    runs: u32,
    admitted_at: Option<u64>,
    yield_sent: bool,
    end_reason: Option<(JobState, String)>,
    police: SavedPolice,
    #[serde(default)]
    shutdown_grace_secs: Option<f64>,
    #[serde(default)]
    shutdown: Option<crate::protocol::ShutdownRequest>,
    #[serde(default)]
    process_started: Option<u64>,
    kill: Vec<(u64, Sig)>,
    #[serde(default)]
    place: Option<super::preparation::Place>,
    #[serde(default)]
    transferred_from: Option<crate::protocol::ProcessIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    assigned_gpu: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    turn_receipts: Vec<crate::protocol::TurnReceipt>,
    #[serde(default)]
    archived_receipts: usize,
    #[serde(default, skip_serializing_if = "super::poller::TrainEfficiencyWindow::is_empty")]
    train_efficiency: super::poller::TrainEfficiencyWindow,
    #[serde(default)]
    checkpoint_saved: bool,
    #[serde(default)]
    self_leased: bool,
}

/// CLOCK_MONOTONIC instants: the same clock across a restart of this process.
struct Clock {
    now: Instant,
    now_ns: u64,
}

impl Clock {
    fn new() -> Clock {
        Clock {
            now: Instant::now(),
            now_ns: monotonic_ns(),
        }
    }

    fn ns(&self, at: Instant) -> u64 {
        match at.checked_duration_since(self.now) {
            Some(ahead) => self.now_ns + ahead.as_nanos() as u64,
            None => self
                .now_ns
                .saturating_sub((self.now - at).as_nanos() as u64),
        }
    }

    fn instant(&self, ns: u64) -> Instant {
        match ns.checked_sub(self.now_ns) {
            Some(ahead) => self.now + Duration::from_nanos(ahead),
            None => self
                .now
                .checked_sub(Duration::from_nanos(self.now_ns - ns))
                .unwrap_or(self.now),
        }
    }
}

pub fn path(dir: &Path) -> PathBuf {
    dir.join(FILE)
}

pub fn prefs_path(dir: &Path) -> PathBuf {
    dir.join(PREFS_FILE)
}

/// What `d`'s state saves, in the boot of its incarnation.
fn saved(s: &State, boot_id: &str, clusters: std::collections::HashMap<String, super::t3_notify::ClusterState>) -> Saved {
    let clock = Clock::new();
    let ns = |at: Option<Instant>| at.map(|i| clock.ns(i));
    Saved {
        version: VERSION,
        boot_id: boot_id.to_string(),
        serve_wanted: s.serve_wanted,
        switch_requested: s.switch_requested,
        restart_requested: s.restart_requested,
        switch_to_ninfer: s.switch_to_ninfer,
        profile_override: s.profile_override.clone(),
        host_cache_override: s.host_cache_override,
        profile_current: s.profile_current.clone(),
        host_cache_current: s.host_cache_current,
        ninfer: SavedNinfer {
            phase: s.ninfer.phase,
            key: s.ninfer.key,
            ns_pid: s.ninfer.ns_pid,
            host_pid: s.ninfer.host_pid,
            error: s.ninfer.error.clone(),
            failed: s.ninfer.failed,
            restart: s.ninfer.restart,
        },
        sides: s
            .sides
            .iter()
            .map(|(side, sj)| SavedSide {
                side: *side,
                prefix: sj.prefix.clone(),
                next_id: sj.next_id,
                jobs: sj
                    .jobs
                    .values()
                    .map(|j| SavedJob {
                        gpu_start: j.gpu_start,
                        retention: j.retention.clone(),
                        settled_vram: j.settled_vram,
                        terminal_status: j.terminal_status,
                        violations: j.violations.clone(),
                        alerts: j.alerts.clone(),
                        alerts_fired: j.alerts_fired.clone(),
                        pending_alerts: j.pending_alerts.clone(),
                        train_efficiency_checked: j.train_efficiency_checked,
                        alert_batch_flushed_run: j.alert_batch_flushed_run,
                        no_util_budget_warned_run: j.no_util_budget_warned_run,
                        no_util_budget_stage: j.no_util_budget_stage,
                        main_phase_started_at: ns(j.main_phase_started_at),
                        run_telem_baseline_secs: j.run_telem_baseline_secs,
                        lineage: j.lineage.clone(),
                        device_lost: j.device_lost.clone(),
                        id: j.id,
                        handle: j.handle.clone(),
                        spec: j.spec.clone(),
                        share: Some(j.share.clone()),
                        cmd: j.cmd.clone(),
                        label: j.label.clone(),
                        group: j.group.clone(),
                        lease: j.lease,
                        token: j.token.clone(),
                        cwd: j.cwd.clone(),
                        log: j.log.clone(),
                        state: j.state,
                        exit_code: j.exit_code,
                        signal: j.signal,
                        error: j.error.clone(),
                        runner_pid: j.runner_pid,
                        pid_inner: j.pid_inner,
                        pid_host: j.pid_host,
                        submitted_at: j.submitted_at,
                        started_at: j.started_at,
                        finished_at: j.finished_at,
                        archived: j.archived,
                        entered_ns: Some(j.entered_ns),
                        key: j.key,
                        requeued: j.requeued,
                        runs: j.runs,
                        admitted_at: ns(j.admitted_at),
                        yield_sent: j.yield_sent,
                        end_reason: j.end_reason.clone(),
                        shutdown_grace_secs: j.shutdown_grace_secs,
                        shutdown: j.shutdown.clone(),
                        process_started: j.process_started,
                        place: j.place.clone(),
                        transferred_from: j.transferred_from,
                        assigned_gpu: j.assigned_gpu.clone(),
                        turn_receipts: j.turn_receipts.clone(),
                        archived_receipts: j.archived_receipts,
                        train_efficiency: j.train_efficiency.clone(),
                        checkpoint_saved: j.checkpoint_saved,
                        self_leased: j.self_leased,
                        police: SavedPolice {
                            compute_watchdog: j.police.compute_watchdog.clone(),
                            shared_spent: j.police.shared_spent,
                            shared_sample_at: ns(j.police.shared_sample_at),
                            allocated: j.police.allocated,
                            used_compute: j.police.used_compute,
                            startup_since: ns(j.police.startup_since),
                            startup_fired: j.police.startup_fired,
                            idle_since: ns(j.police.idle_since),
                            idle_stage: j.police.idle_stage,
                            idle_stage_at: ns(j.police.idle_stage_at),
                            concluded: j.police.concluded,
                            reported: j.police.reported,
                        },
                        timing: j.timing.clone(),
                        telemetry: j.telemetry.recording().cloned().unwrap_or_default(),
                        kill: j
                            .kill
                            .iter()
                            .flat_map(|k| k.steps.iter().map(|(at, sig)| (clock.ns(*at), *sig)))
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
        card: s.view.card.saved(),
        clusters,
        external_gpus: s.external_gpus.values().map(|g| g.save()).collect(),
        rental_gov: s.rental_gov.values().cloned().collect(),
        recent_external_consumers: s.recent_external_consumers.clone(),
        external_loss_seq: s.external_loss_seq,
        machine_aliases: s.machine_aliases.clone(),
        restart_drain: s.restart_drain.clone(),
    }
}

/// Draws each save's temporary name. With the pid, no two saves of one process and no two live processes of one pid
/// namespace draw the same name; `create_new` refuses a name that exists all the same.
static STAGED: AtomicU64 = AtomicU64::new(0);

/// One save's own temporary file beside the saved state, created exclusively, so no other save writes through it.
struct Staged {
    file: std::fs::File,
    path: PathBuf,
}

impl Staged {
    /// Creates this save's file in `dir`, under a name no other save uses.
    fn create(dir: &Path) -> std::io::Result<Staged> {
        let path = dir.join(format!("{FILE}.{}.{}.tmp", std::process::id(), STAGED.fetch_add(1, Ordering::Relaxed)));
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        Ok(Staged { file, path })
    }

    /// Writes `bytes` through this save's own file, optionally syncs it, and renames it over `target`.
    /// A failure removes the temporary file.
    fn publish(mut self, bytes: &[u8], target: &Path, sync: bool) -> std::io::Result<()> {
        let published = self
            .file
            .write_all(bytes)
            .and_then(|()| if sync { self.file.sync_all() } else { Ok(()) })
            .and_then(|()| std::fs::rename(&self.path, target));
        published.inspect_err(|_| {
            let _ = std::fs::remove_file(&self.path);
        })
    }
}

/// Atomically persist `prefs` to `state_dir/prefs.json` only when they differ from the last written
/// snapshot on disk.
fn save_prefs_if_changed(d: &Daemon, state_dir: &Path, prefs: SavedPrefs) {
    let mut guard = d.saves.last_prefs.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref() == Some(&prefs) {
        return;
    }
    let target = prefs_path(state_dir);
    let text = serde_json::to_vec(&prefs).expect("serializable");
    let written = Staged::create(state_dir).and_then(|staged| staged.publish(&text, &target, true));
    match written {
        Ok(()) => *guard = Some(prefs),
        Err(e) => eprintln!("gpu-switch: saving {}: {e}", target.display()),
    }
}

/// Atomically, so a crash mid-write leaves the previous state. Through a file of this save's own, claimed before the
/// state is read, so every save in flight holds a name in the directory.
/// When `runtime_dir` is distinct from `state_dir`, live same-boot checkpoints go to `runtime_dir/state.json`
/// (in RAM tmpfs, no SSD writes) and only changed reboot-persistent preferences go to `state_dir/prefs.json`.
pub(crate) fn save(d: &Daemon) {
    #[cfg(test)]
    super::service::shutdown::save_entry(d);
    let Some(dir) = d.checkpoint_dir() else {
        return;
    };
    let split = d.split_persistence();
    let target = path(dir);
    let mut prefs_to_save: Option<SavedPrefs> = None;
    let written = Staged::create(dir).and_then(|staged| {
        let clusters = d.t3.snapshot_clusters();
        let snapshot = d.with(|s| saved(s, &d.incarnation.boot_id, clusters));
        if split {
            prefs_to_save = Some(SavedPrefs::from_saved(&snapshot));
        }
        let text = serde_json::to_vec(&snapshot).expect("serializable");
        staged.publish(&text, &target, !split)
    });
    if let Err(e) = written {
        eprintln!("gpu-switch: saving {}: {e}", target.display());
    }
    if let (Some(state_dir), Some(prefs)) = (d.state_dir().filter(|_| split), prefs_to_save) {
        save_prefs_if_changed(d, state_dir, prefs);
    }
    let stopping = d.lifecycle.life() == super::lifecycle::Life::Stopping;
    d.with(|s| {
        if s.rentals_dirty
            && (stopping
                || s.rentals_last_saved
                    .is_none_or(|t| t.elapsed() >= RENTALS_TELEMETRY_SAVE_INTERVAL))
        {
            save_rentals(d, s);
        }
        if s.disks_dirty
            && (stopping
                || s.disks_last_saved
                    .is_none_or(|t| t.elapsed() >= RENTALS_TELEMETRY_SAVE_INTERVAL))
        {
            save_disks(d, s);
        }
    });
}

/// Restore what an earlier gpu-switch of this boot saved (or reboot-persistent preferences after a reboot).
/// A saved state that cannot be read, does not decode or names another version refuses the start, before
/// gpu-switch serves or saves anything; the file stays as it is.
pub fn restore(d: &Daemon) -> Result<(), String> {
    let grace = secs(d.config.reattach_grace_secs);
    if !d.split_persistence() {
        let Some(dir) = d.checkpoint_dir() else {
            return Ok(());
        };
        let file = path(dir);
        let saved = match saved_file::read(&file).decode(&file, decoded) {
            Optional::Present(saved) => saved,
            Optional::Absent => {
                eprintln!("gpu-switch: no saved state at {}; starting empty", file.display());
                super::durable::restore_durable(d, true)?;
                restore_rentals(d, false)?;
                restore_disks(d)?;
                return Ok(());
            }
            Optional::Failed(error) => return Err(error),
        };
        let same_boot = saved.boot_id == d.incarnation.boot_id;
        if same_boot {
            d.t3.restore_clusters(saved.clusters.clone());
        }
        d.with(|s| apply(s, saved, same_boot, grace, d.config.machine_name.as_deref()));
        super::durable::restore_durable(d, !same_boot)?;
        restore_rentals(d, same_boot)?;
        restore_disks(d)?;
        eprintln!("gpu-switch: state restored from {}", file.display());
        return Ok(());
    }

    let runtime_dir = d.runtime_dir().expect("split persistence has runtime_dir");
    let state_dir = d.state_dir().expect("split persistence has state_dir");
    let runtime_file = path(runtime_dir);
    let legacy_file = path(state_dir);
    let prefs_file = prefs_path(state_dir);

    // 1. Primary path: live same-boot checkpoint in tmpfs `runtime_dir/state.json`.
    match saved_file::read(&runtime_file).decode(&runtime_file, decoded) {
        Optional::Present(saved) => {
            let same_boot = saved.boot_id == d.incarnation.boot_id;
            if same_boot {
                d.t3.restore_clusters(saved.clusters.clone());
            }
            d.with(|s| apply(s, saved, same_boot, grace, d.config.machine_name.as_deref()));
            super::durable::restore_durable(d, !same_boot)?;
            restore_rentals(d, same_boot)?;
            restore_disks(d)?;
            // Seed `last_prefs` from disk if `prefs.json` already exists so we do not rewrite it unless changed.
            if let Optional::Present(disk_prefs) = saved_file::read(&prefs_file).decode(&prefs_file, decoded_prefs) {
                *d.saves.last_prefs.lock().unwrap_or_else(|e| e.into_inner()) = Some(disk_prefs);
            }
            eprintln!("gpu-switch: state restored from {}", runtime_file.display());
            return Ok(());
        }
        Optional::Failed(error) => return Err(error),
        Optional::Absent => {}
    }

    // 2. Seamless one-time upgrade migration from legacy `state_dir/state.json`.
    match saved_file::read(&legacy_file).decode(&legacy_file, decoded) {
        Optional::Present(saved) => {
            let same_boot = saved.boot_id == d.incarnation.boot_id;
            if same_boot {
                d.t3.restore_clusters(saved.clusters.clone());
            }
            d.with(|s| apply(s, saved, same_boot, grace, d.config.machine_name.as_deref()));
            super::durable::restore_durable(d, !same_boot)?;
            restore_rentals(d, same_boot)?;
            restore_disks(d)?;
            save(d);
            if runtime_file.exists() && prefs_file.exists() {
                let _ = std::fs::remove_file(&legacy_file);
            }
            eprintln!(
                "gpu-switch: state migrated from {} to {}",
                legacy_file.display(),
                runtime_file.display()
            );
            return Ok(());
        }
        Optional::Failed(error) => return Err(error),
        Optional::Absent => {}
    }

    // 3. Normal post-reboot start (empty tmpfs `runtime_dir`): restore reboot-persistent prefs from `state_dir/prefs.json`.
    match saved_file::read(&prefs_file).decode(&prefs_file, decoded_prefs) {
        Optional::Present(prefs) => {
            d.with(|s| apply_prefs(s, &prefs));
            *d.saves.last_prefs.lock().unwrap_or_else(|e| e.into_inner()) = Some(prefs);
            super::durable::restore_durable(d, true)?;
            restore_rentals(d, false)?;
            restore_disks(d)?;
            eprintln!("gpu-switch: preferences restored from {}", prefs_file.display());
            Ok(())
        }
        Optional::Failed(error) => Err(error),
        Optional::Absent => {
            super::durable::restore_durable(d, true)?;
            restore_rentals(d, false)?;
            restore_disks(d)?;
            eprintln!(
                "gpu-switch: no saved state at {} or {}; starting empty",
                runtime_file.display(),
                prefs_file.display()
            );
            Ok(())
        }
    }
}

/// Telemetry-only save throttle interval for `state_dir/rentals.json`.
const RENTALS_TELEMETRY_SAVE_INTERVAL: Duration = Duration::from_secs(30);

fn rentals_dir(d: &Daemon) -> Option<&Path> {
    d.state_dir().or_else(|| d.checkpoint_dir())
}

/// Atomically persists `s.rentals` to `state_dir/rentals.json` immediately (used on rental
/// registration, state transitions, job admission/completion, unregister, and shutdown).
pub(crate) fn save_rentals(d: &Daemon, s: &mut State) {
    let Some(dir) = rentals_dir(d) else {
        s.rentals_dirty = false;
        return;
    };
    let target = super::rentals::RentalLedger::path(dir);
    if let Err(e) = s.rentals.save_to(&target) {
        eprintln!("gpu-switch: saving {}: {e}", target.display());
    } else {
        s.rentals_last_saved = Some(Instant::now());
        s.rentals_dirty = false;
    }
}

/// Throttled persistence for steady telemetry updates so disk I/O stays <= 1 write / 30 s while
/// shutdown and lifecycle transitions still flush immediately.
pub(crate) fn save_rentals_throttled(d: &Daemon, s: &mut State) {
    s.rentals_dirty = true;
    if s.rentals_last_saved
        .is_none_or(|t| t.elapsed() >= RENTALS_TELEMETRY_SAVE_INTERVAL)
    {
        save_rentals(d, s);
    }
}

/// Flushes `s.rentals` to `state_dir/rentals.json` immediately if any throttled changes are pending.
pub(crate) fn flush_rentals(d: &Daemon) {
    d.with(|s| {
        if s.rentals_dirty {
            save_rentals(d, s);
        }
    });
}

/// Atomically persists `s.disks` to `state_dir/disks.json` immediately.
pub(crate) fn save_disks(d: &Daemon, s: &mut State) {
    let Some(dir) = rentals_dir(d) else {
        s.disks_dirty = false;
        return;
    };
    let target = super::disks::DiskLedger::path(dir);
    if let Err(e) = s.disks.save_to(&target) {
        eprintln!("gpu-switch: saving {}: {e}", target.display());
    } else {
        s.disks_last_saved = Some(Instant::now());
        s.disks_dirty = false;
    }
}

/// Flushes `s.disks` to `state_dir/disks.json` immediately if any throttled changes are pending.
pub(crate) fn flush_disks(d: &Daemon) {
    d.with(|s| {
        if s.disks_dirty {
            save_disks(d, s);
        }
    });
}

/// Restores `state_dir/disks.json` on startup. Unlike GPU rentals, active cloud disks continue
/// to exist and accrue charges in the cloud across host reboots and provider restarts, so active
/// records are preserved until a provider reconciles them via `sync_disks` or `remove_disk`.
fn restore_disks(d: &Daemon) -> Result<(), String> {
    let Some(dir) = rentals_dir(d) else {
        return Ok(());
    };
    let file = super::disks::DiskLedger::path(dir);
    let primary_missing = !file.exists();
    let recovered_from_backup =
        primary_missing && super::disks::DiskLedger::backup_path(&file).exists();
    let ledger = super::disks::DiskLedger::load_from(&file)?;
    d.with(|s| {
        s.disks = ledger;
        s.disks_dirty = false;
        if recovered_from_backup {
            save_disks(d, s);
        }
    });
    Ok(())
}

fn next_rentals_due(d: &Daemon) -> Option<tokio::time::Instant> {
    d.with(|s| {
        if !s.rentals_dirty {
            return None;
        }
        let wait = s
            .rentals_last_saved
            .map(|t| RENTALS_TELEMETRY_SAVE_INTERVAL.saturating_sub(t.elapsed()))
            .unwrap_or(Duration::ZERO);
        Some(tokio::time::Instant::now() + wait)
    })
}

/// Restores `state_dir/rentals.json` on startup, closes any orphaned active rental records
/// whose GPU did not survive a reboot or crash, and seeds persistent local GPU counters once
/// from on-disk job history.
fn restore_rentals(d: &Daemon, same_boot: bool) -> Result<(), String> {
    if d.state_dir().is_none() {
        if let Some(rt) = d.runtime_dir() {
            eprintln!(
                "gpu-switch: WARNING: state_dir is not configured; falling back to runtime_dir {} for {} (rental history will NOT survive reboots)",
                rt.display(),
                super::rentals::RENTALS_FILE,
            );
        }
    }
    let Some(dir) = rentals_dir(d) else {
        return Ok(());
    };
    let file = super::rentals::RentalLedger::path(dir);
    let primary_missing = !file.exists();
    let recovered_from_backup =
        primary_missing && super::rentals::RentalLedger::backup_path(&file).exists();
    let mut ledger = super::rentals::RentalLedger::load_from(&file)?;
    let now_ts = crate::protocol::now_unix();
    let mut need_save = recovered_from_backup;
    d.with(|s| {
        let orphaned: Vec<(String, f64)> = ledger
            .active_rentals()
            .iter()
            .filter(|r| !same_boot || !s.external_gpus.contains_key(&r.wire_gpu_id))
            .map(|r| (r.wire_gpu_id.clone(), r.last_tick_at))
            .collect();
        let reason = if same_boot {
            "daemon restarted while disconnected"
        } else {
            "host rebooted"
        };
        for (wire_id, last_tick) in orphaned {
            let end_ts = if last_tick > 0.0 { last_tick } else { now_ts };
            if ledger
                .on_gpu_unregistered_with_details(&wire_id, None, None, Some(reason), end_ts)
                .is_some()
            {
                need_save = true;
            }
        }
        // Backfill `owner_uid` for active rentals loaded from pre-`owner_uid` ledgers using the
        // restored `ExternalGpu` owner UID so non-root providers can still reconcile them.
        for rec in &mut ledger.active {
            if rec.owner_uid.is_none() {
                if let Some(gpu) = s.external_gpus.get(&rec.wire_gpu_id) {
                    rec.owner_uid = Some(gpu.peer_uid());
                    need_save = true;
                }
            }
        }
        // Seed lifetime local GPU job counters once from persistent on-disk history (and any
        // unarchived in-memory local jobs) so local totals survive reboots and `finished_kept`.
        if !ledger.local_counters().seeded_from_history {
            let seeded = d.history.seed_local_gpu_counters(&s.sides);
            let entry = ledger
                .local_totals
                .entry(super::rentals::LOCAL_GPU_COUNTER_KEY.to_string())
                .or_default();
            if entry.jobs_ran == 0 {
                *entry = seeded;
            } else {
                entry.seeded_from_history = true;
            }
            need_save = true;
        }
        // Keep `machine_aliases` synchronized with any live restored rentals so aliases stay stable.
        for r in ledger.active_rentals() {
            if !r.machine_alias.trim().is_empty() {
                s.machine_aliases.register_machine(
                    &r.provider,
                    &r.raw_instance_id,
                    Some(&r.machine_alias),
                );
            }
        }
        s.rentals = ledger;
        s.rentals_dirty = false;
        if need_save {
            save_rentals(d, s);
        }
    });
    Ok(())
}

/// The saved state, in the version this build writes.
fn decoded(bytes: Vec<u8>) -> Result<Saved, String> {
    let saved: Saved = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    match saved.version {
        VERSION => Ok(saved),
        other => Err(format!("version {other}; this gpu-switch reads version {VERSION}")),
    }
}

/// The reboot-persistent preferences, in the version this build writes.
fn decoded_prefs(bytes: Vec<u8>) -> Result<SavedPrefs, String> {
    let prefs: SavedPrefs = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    match prefs.version {
        VERSION => Ok(prefs),
        other => Err(format!("version {other}; this gpu-switch reads version {VERSION}")),
    }
}

fn apply_prefs(s: &mut State, prefs: &SavedPrefs) {
    s.serve_wanted = prefs.serve_wanted;
    s.profile_override = prefs.profile_override.clone();
    s.host_cache_override = prefs.host_cache_override;
    s.profile_current = prefs.profile_current.clone();
    s.host_cache_current = prefs.host_cache_current;
}

fn apply(
    s: &mut State,
    saved: Saved,
    same_boot: bool,
    grace: Duration,
    machine_name: Option<&str>,
) {
    let clock = Clock::new();
    let at = |ns: Option<u64>| ns.map(|n| clock.instant(n));
    s.serve_wanted = saved.serve_wanted;
    s.profile_override = saved.profile_override;
    s.host_cache_override = saved.host_cache_override;
    s.profile_current = saved.profile_current;
    s.host_cache_current = saved.host_cache_current;
    s.view.card.restore(saved.card, same_boot);
    if s.view.card.loss().is_some() {
        s.view.watchman.gpu_lost_notified = true;
    }
    if !same_boot {
        return;
    }
    s.switch_requested = saved.switch_requested;
    s.restart_requested = saved.restart_requested;
    s.switch_to_ninfer = saved.switch_to_ninfer;
    s.restart_drain = saved.restart_drain;
    s.left_gpu_at = Some(clock.now);
    let n = saved.ninfer;
    s.ninfer.phase = n.phase;
    s.ninfer.key = n.key;
    s.ninfer.ns_pid = n.ns_pid;
    s.ninfer.host_pid = n.host_pid;
    s.ninfer.error = n.error;
    s.ninfer.failed = n.failed;
    s.ninfer.restart = n.restart;
    s.ninfer.link_lost_at = Some(clock.now);
    s.ninfer.stopped_at = (n.phase == NPhase::Releasing).then_some(clock.now);
    let until = clock.now + grace;
    let wall = crate::protocol::now_unix();
    s.external_loss_seq = saved.external_loss_seq;
    s.machine_aliases = saved.machine_aliases;
    if let Some(name) = machine_name.map(str::trim).filter(|n| !n.is_empty()) {
        if s.machine_aliases.local_alias() != name {
            let mut updated = crate::gpu_display::MachineAliasRegistry::new(Some(name));
            for g in &saved.external_gpus {
                let prev = s
                    .machine_aliases
                    .get_alias(&g.provider, &g.instance_id)
                    .map(str::to_string);
                updated.register_machine(&g.provider, &g.instance_id, prev.as_deref());
            }
            s.machine_aliases = updated;
        }
    }
    for saved_gpu in saved.external_gpus {
        let gpu_id = saved_gpu.gpu_id.clone();
        s.machine_aliases
            .register_machine(&saved_gpu.provider, &saved_gpu.instance_id, None);
        s.external_gpus
            .insert(gpu_id, super::external::ExternalGpu::restore(saved_gpu, until));
    }
    s.rental_gov.clear();
    for mut gov in saved.rental_gov {
        super::rental_gov::prune_recent_consumer_list(&mut gov.recent_consumer_agents, wall);
        s.rental_gov
            .insert((gov.provider.clone(), gov.instance_id.clone()), gov);
    }
    s.recent_external_consumers = saved.recent_external_consumers;
    super::rental_gov::prune_recent_external_consumers(&mut s.recent_external_consumers, wall);
    super::rental_gov::sync_active_machines(s);
    for side in saved.sides {
        let jobs = side
            .jobs
            .into_iter()
            .map(|j| {
                let seal_empty_telemetry = j.state.is_terminal()
                    && !((j.state == JobState::Yielded && j.spec.cooperative)
                        || j.state == JobState::Preempted)
                    && j.telemetry.is_empty();
                let job = Job {
                    gpu_start: j.gpu_start,
                    retention: j.retention,
                    settled_vram: j.settled_vram,
                    terminal_status: j.terminal_status,
                    violations: j.violations,
                    alerts: j.alerts,
                    alerts_fired: j.alerts_fired,
                    pending_alerts: j.pending_alerts,
                    train_efficiency_checked: j.train_efficiency_checked,
                    alert_batch_flushed_run: j.alert_batch_flushed_run,
                    no_util_budget_warned_run: j.no_util_budget_warned_run,
                    no_util_budget_stage: j.no_util_budget_stage,
                    main_phase_started_at: at(j.main_phase_started_at),
                    run_telem_baseline_secs: j.run_telem_baseline_secs,
                    lineage: j.lineage,
                    boosted_nice: std::collections::HashMap::new(),
                    device_lost: j.device_lost,
                    gpu_processes: Vec::new(),
                    host_memory_used_bytes: None,
                    ready_memory: None,
                    cpu_cores: None,
                    id: j.id,
                    handle: j.handle,
                    side: side.side,
                    spec: j.spec,
                    share: j.share.unwrap_or_else(|| side.side.pool()),
                    cmd: j.cmd,
                    label: j.label,
                    group: j.group,
                    lease: j.lease,
                    token: j.token,
                    cwd: j.cwd,
                    log: j.log,
                    state: j.state,
                    exit_code: j.exit_code,
                    signal: j.signal,
                    error: j.error,
                    runner_pid: j.runner_pid,
                    conn: Conn::Detached { until },
                    departing: false,
                    pid_inner: j.pid_inner,
                    pid_host: j.pid_host,
                    submitted_at: j.submitted_at,
                    started_at: j.started_at,
                    finished_at: j.finished_at,
                    archived: j.archived,
                    entered_ns: j.entered_ns.unwrap_or_else(|| {
                        let age = ((wall - j.submitted_at).max(0.0) * 1e9) as u64;
                        clock.now_ns.saturating_sub(age)
                    }),
                    key: j.key,
                    requeued: j.requeued,
                    runs: j.runs,
                    admitted_at: at(j.admitted_at),
                    yield_sent: j.yield_sent,
                    kill: (!j.kill.is_empty()).then(|| Kill {
                        steps: j
                            .kill
                            .iter()
                            .map(|(ns, sig)| (clock.instant(*ns), *sig))
                            .collect(),
                    }),
                    end_reason: j.end_reason,
                    shutdown_grace_secs: j.shutdown_grace_secs,
                    shutdown: j.shutdown,
                    process_started: j.process_started,
                    police: Police {
                        compute_watchdog: j.police.compute_watchdog,
                        shared_spent: j.police.shared_spent,
                        shared_sample_at: at(j.police.shared_sample_at),
                        allocated: j.police.allocated,
                        used_compute: j.police.used_compute,
                        startup_since: at(j.police.startup_since),
                        startup_fired: j.police.startup_fired,
                        idle_since: at(j.police.idle_since),
                        idle_stage: j.police.idle_stage,
                        idle_stage_at: at(j.police.idle_stage_at),
                        concluded: j.police.concluded,
                        reported: j.police.reported,
                    },
                    timing: j.timing,
                    telemetry: if seal_empty_telemetry {
                        super::telemetry::Telemetry::Sealed(None)
                    } else {
                        super::telemetry::Telemetry::Recording(j.telemetry)
                    },
                    reason: None,
                    blocker: None,
                    place: j.place,
                    transferred_from: j.transferred_from,
                    assigned_gpu: j.assigned_gpu,
                    turn_receipts: j.turn_receipts,
                    archived_receipts: j.archived_receipts,
                    train_efficiency: j.train_efficiency,
                    checkpoint_saved: j.checkpoint_saved,
                    self_leased: j.self_leased,
                    cached_terminal_json: None,
                };
                (job.id, job)
            })
            .collect();
        s.sides.insert(
            side.side,
            SideJobs {
                prefix: side.prefix,
                next_id: side.next_id,
                jobs,
            },
        );
    }
}

/// Requests for a save now, and how far the ended saves reach. The daemon holds it; only this module reads it.
pub(crate) struct Saves {
    /// Bumped by each `durable` call.
    asked: watch::Sender<u64>,
    /// `asked` as the daemon was built, never read: the saver starts from a clone, so it sees every request since,
    /// also one made before it first ran.
    unanswered: watch::Receiver<u64>,
    /// The requests that the last ended save covered.
    ended: watch::Sender<u64>,
    /// Last reboot-persistent preferences persisted to `state_dir/prefs.json` in split mode.
    last_prefs: Mutex<Option<SavedPrefs>>,
}

impl Saves {
    pub(crate) fn new() -> Saves {
        let (asked, unanswered) = watch::channel(0);
        Saves {
            asked,
            unanswered,
            ended: watch::channel(0).0,
            last_prefs: Mutex::new(None),
        }
    }
}

/// Returns once a save that began after this call has ended: what changed before the call is in that save's snapshot,
/// and on disk unless that save failed, which it prints. The saver answers while gpu-switch serves; the last save
/// answers what it covers.
pub(crate) async fn durable(d: &Daemon) {
    let mut ask = 0;
    d.saves.asked.send_modify(|asked| {
        *asked += 1;
        ask = *asked;
    });
    let _ = d.saves.ended.subscribe().wait_for(|ended| *ended >= ask).await;
}

/// The one task that saves gpu-switch's state while it serves. `finish` ends it and writes the last save.
pub(crate) struct Saver {
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl Saver {
    pub(crate) fn spawn(d: Arc<Daemon>) -> Saver {
        let (stop, stopped) = oneshot::channel();
        Saver { stop, task: tokio::spawn(run(d, stopped)) }
    }

    /// Stops the saver, waits until a save it is writing has ended, then saves once more. Nothing saves after it.
    pub(crate) async fn finish(self, d: &Daemon) {
        let Saver { stop, task } = self;
        let _ = stop.send(());
        let _ = task.await;
        save_covering(d);
        flush_rentals(d);
        flush_disks(d);
    }
}

/// One save, covering every `durable` request made before it began. `ended` advances when the save has ended, also
/// after a failed save, which `save` prints.
fn save_covering(d: &Daemon) {
    let covered = *d.saves.asked.borrow();
    save(d);
    d.saves.ended.send_replace(covered);
}

/// Saves at most every [`DEBOUNCE`] on durable state transitions (`kept`) and at once when asked (`durable`),
/// until stopped (when [`Saver::finish`] writes the final checkpoint covering all accumulated observations).
/// Routine poller observations (`d.observe`) stay in memory and do not trigger periodic background disk writes.
pub(crate) async fn run(d: Arc<Daemon>, mut stopped: oneshot::Receiver<()>) {
    let ((mut kept, _any), mut asked) = (d.unsaved(), d.saves.unanswered.clone());
    let mut rentals_due: Option<tokio::time::Instant> = None;
    loop {
        let first = tokio::select! {
            biased;
            _ = &mut stopped => return,
            changed = asked.changed() => changed.map(|()| Some(Duration::ZERO)),
            changed = kept.changed() => changed.map(|()| Some(DEBOUNCE)),
            () = async {
                match rentals_due {
                    Some(due) => tokio::time::sleep_until(due).await,
                    None => std::future::pending::<()>().await,
                }
            } => Ok(None),
        };
        let Ok(wait) = first else {
            return;
        };
        let Some(wait) = wait else {
            flush_rentals(&d);
            flush_disks(&d);
            rentals_due = None;
            continue;
        };
        let mut due = tokio::time::Instant::now() + wait;
        // A durable request while debouncing brings the save to now.
        loop {
            tokio::select! {
                biased;
                _ = &mut stopped => return,
                _ = tokio::time::sleep_until(due) => break,
                changed = asked.changed() => match changed {
                    Ok(()) => due = tokio::time::Instant::now(),
                    Err(_) => return,
                },
            }
        }
        asked.borrow_and_update();
        kept.borrow_and_update();
        save_covering(&d);
        rentals_due = next_rentals_due(&d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Placement;
    use crate::saved_file::WriteOnly;
    use crate::switch::control::tests::{daemon, register, spec};
    use serde_json::json;
    use std::future::Future;
    use std::sync::mpsc;
    use std::task::{Context, Poll, Waker};

    /// One job as a restore must give it back: its side, id, token and key.
    type Kept = (Side, u64, String, Placement);

    /// `d`'s jobs, in the order the state walks its sides and their jobs.
    fn jobs(d: &Daemon) -> Vec<Kept> {
        d.with(|s| s.jobs().map(|j| (j.side, j.id, j.token.clone(), j.key)).collect::<Vec<_>>())
    }

    /// The jobs a saved snapshot holds, in file order, which is `jobs`'s order.
    fn saved_jobs(bytes: &[u8]) -> Vec<Kept> {
        let saved = serde_json::from_slice::<Saved>(bytes).expect("a whole snapshot");
        saved
            .sides
            .iter()
            .flat_map(|side| side.jobs.iter().map(|job| (side.side, job.id, job.token.clone(), job.key)))
            .collect()
    }

    /// The saves' temporary files in `dir`, by name, sorted.
    fn temporaries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.starts_with(&format!("{FILE}.")) && name.ends_with(".tmp"))
            .collect();
        names.sort();
        names
    }

    /// The runtime of the tests that drive a saver: two workers, so one blocked in a held save leaves the timers
    /// running.
    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
    }

    /// One poll of `future` on this thread, with a waker that wakes nothing: the caller polls again.
    fn polled<F: Future>(future: std::pin::Pin<&mut F>) -> Poll<F::Output> {
        future.poll(&mut Context::from_waker(Waker::noop()))
    }

    /// Whether `ready` holds within 10 s, asked every 20 ms on this thread.
    fn within(mut ready: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if ready() {
                return true;
            }
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// `d`'s state lock, held by a thread of the test until this guard drops, so every exit of the test ends the hold.
    struct Hold {
        release: Option<mpsc::Sender<()>>,
        holder: Option<std::thread::JoinHandle<()>>,
    }

    impl Hold {
        /// Holds `d`'s state lock on a thread of its own; returns once the lock is held.
        fn take(d: &Arc<Daemon>) -> Hold {
            let (held, holding) = mpsc::channel();
            let (release, released) = mpsc::channel::<()>();
            let holder = std::thread::spawn({
                let d = d.clone();
                move || {
                    d.with(|_| {
                        held.send(()).unwrap();
                        let _ = released.recv();
                    })
                }
            });
            let hold = Hold { release: Some(release), holder: Some(holder) };
            holding.recv_timeout(Duration::from_secs(10)).expect("the state lock is held within 10 s");
            hold
        }
    }

    impl Drop for Hold {
        fn drop(&mut self) {
            self.release.take();
            let _ = self.holder.take().map(std::thread::JoinHandle::join);
        }
    }

    /// What the thread that drives `finish` reports, in this order.
    #[derive(Debug, PartialEq)]
    enum Driven {
        Polling,
        FirstPoll { pending: bool },
        Done,
    }

    #[test]
    fn a_save_never_writes_through_a_file_another_save_published() {
        let (d, dir) = daemon(json!({}));
        register(&d, Side::Host(1000), spec(None));
        let older = d.with(|s| serde_json::to_vec(&saved(s, &d.incarnation.boot_id, d.t3.snapshot_clusters())).unwrap());
        register(&d, Side::Host(1000), spec(Some("kernel-a")));
        let newer = d.with(|s| serde_json::to_vec(&saved(s, &d.incarnation.boot_id, d.t3.snapshot_clusters())).unwrap());
        assert!(newer.len() > older.len(), "the newer snapshot is the longer one");
        let target = path(dir.path());
        let p = Staged::create(dir.path()).expect("1. p claims its file");
        let q = Staged::create(dir.path()).expect("1. q claims its file");
        q.publish(&newer, &target, true).expect("2. q publishes");
        assert_eq!(std::fs::read(&target).unwrap(), newer, "2. q's snapshot is published");
        let p_published = p.publish(&older, &target, true);
        let published = std::fs::read(&target).unwrap();
        assert!(
            published == older || published == newer,
            "4. the published file is one whole snapshot, not a mix of two: {} bytes, older {}, newer {}",
            published.len(),
            older.len(),
            newer.len()
        );
        assert_eq!(published, older, "4. the save published last holds the file");
        saved_jobs(&published);
        assert_eq!(p_published.map_err(|e| e.to_string()), Ok(()), "5. p published through its own file");
        assert_eq!(temporaries(dir.path()), Vec::<String>::new(), "5. no temporary file stays");
    }

    #[test]
    fn the_last_save_and_a_durable_request_wait_for_the_save_in_flight() {
        let (d, dir) = daemon(json!({}));
        register(&d, Side::Host(1000), spec(None));
        let rt = runtime();
        let hold = Hold::take(&d);
        let saver = {
            let _entered = rt.enter();
            Saver::spawn(d.clone())
        };
        assert!(
            within(|| temporaries(dir.path()).len() == 1),
            "3. the saver's save claims its temporary file within 10 s and blocks on the held state: {:?}",
            temporaries(dir.path())
        );
        let in_flight = temporaries(dir.path());
        let mut asked = std::pin::pin!(durable(&d));
        assert!(polled(asked.as_mut()).is_pending(), "4. a durable request waits: the save in flight began before it");
        let (report, reports) = mpsc::channel();
        let driver = std::thread::spawn({
            let d = d.clone();
            move || {
                let _ = report.send(Driven::Polling);
                let mut finish = std::pin::pin!(saver.finish(&d));
                let mut pending = polled(finish.as_mut()).is_pending();
                let _ = report.send(Driven::FirstPoll { pending });
                while pending {
                    std::thread::sleep(Duration::from_millis(20));
                    pending = polled(finish.as_mut()).is_pending();
                }
                let _ = report.send(Driven::Done);
            }
        });
        assert_eq!(reports.recv_timeout(Duration::from_secs(10)), Ok(Driven::Polling), "5. the driver of finish starts");
        let mut first_poll = Err(mpsc::TryRecvError::Empty);
        within(|| {
            first_poll = reports.try_recv();
            first_poll.is_ok() || temporaries(dir.path()) != in_flight
        });
        assert_eq!(temporaries(dir.path()), in_flight, "6 (a). no other save claims a file while the save in flight is held");
        assert_eq!(
            first_poll,
            Ok(Driven::FirstPoll { pending: true }),
            "6 (b). finish's first poll returned while the save in flight is held, pending on the saver's end"
        );
        assert!(polled(asked.as_mut()).is_pending(), "6 (c). the durable request still waits");
        drop(hold);
        assert_eq!(
            reports.recv_timeout(Duration::from_secs(10)),
            Ok(Driven::Done),
            "8 (a). finish ends within 10 s of the release"
        );
        assert!(within(|| polled(asked.as_mut()).is_ready()), "8 (b). the durable request is answered within 10 s");
        assert_eq!(saved_jobs(&std::fs::read(path(dir.path())).unwrap()), jobs(&d), "9. the last save holds the state");
        assert_eq!(temporaries(dir.path()), Vec::<String>::new(), "9. no temporary file stays");
        driver.join().unwrap();
    }

    #[test]
    fn a_durable_request_made_before_the_saver_first_runs_is_answered_with_nothing_else_published() {
        let (d, dir) = daemon(json!({}));
        let (kept, any) = d.unsaved();
        assert_eq!(
            (kept.has_changed().ok(), any.has_changed().ok()),
            (Some(false), Some(false)),
            "nothing was published since the daemon was built"
        );
        assert_eq!(
            std::fs::read(path(dir.path())).map_err(|e| e.kind()).err(),
            Some(std::io::ErrorKind::NotFound),
            "nothing is saved yet"
        );
        assert_eq!(temporaries(dir.path()), Vec::<String>::new());
        let rt = runtime();
        let mut asked = std::pin::pin!(durable(&d));
        assert!(polled(asked.as_mut()).is_pending(), "1. the request waits: no saver exists");
        let saver = {
            let _entered = rt.enter();
            Saver::spawn(d.clone())
        };
        assert!(
            within(|| polled(asked.as_mut()).is_ready()),
            "3. the saver answers a request made before it first ran, within 10 s"
        );
        assert_eq!(saved_jobs(&std::fs::read(path(dir.path())).unwrap()), Vec::new(), "4. one whole snapshot");
        assert_eq!(temporaries(dir.path()), Vec::<String>::new(), "4. no temporary file stays");
        rt.block_on(saver.finish(&d));
        assert_eq!(temporaries(dir.path()), Vec::<String>::new(), "5. no temporary file stays");
    }

    #[test]
    fn a_state_that_cannot_be_read_refuses_restore_and_keeps_every_job() {
        let (d, dir) = daemon(json!({}));
        register(&d, Side::Host(1000), spec(None));
        register(&d, Side::Host(1000), spec(Some("kernel-a")));
        save(&d);
        let file = path(dir.path());
        let kept = std::fs::read(&file).unwrap();
        let fault = WriteOnly::at(&file);
        let (successor, _a) = daemon(json!({"state_dir": dir.path()}));
        assert_eq!(
            restore(&successor),
            Err(format!("{}: Permission denied (os error 13)", file.display())),
            "1. a state that cannot be read refuses the restore"
        );
        assert_eq!(jobs(&successor), Vec::new(), "2. the refused restore applied nothing");
        fault.lift();
        assert_eq!(std::fs::read(&file).unwrap(), kept, "3. the file stays as it was");
        let (healthy, _b) = daemon(json!({"state_dir": dir.path()}));
        assert_eq!(restore(&healthy), Ok(()), "4. a healthy restart restores");
        assert_eq!(jobs(&healthy), jobs(&d), "5. it keeps every job");
    }

    #[test]
    fn a_state_that_does_not_decode_or_names_another_version_refuses_restore_and_stays() {
        let (d, dir) = daemon(json!({}));
        register(&d, Side::Host(1000), spec(None));
        save(&d);
        let file = path(dir.path());
        let whole = std::fs::read(&file).unwrap();
        let successor = || daemon(json!({"state_dir": dir.path()}));
        let half = whole[..whole.len() / 2].to_vec();
        std::fs::write(&file, &half).unwrap();
        let undecodable = serde_json::from_slice::<Saved>(&half).map(|_| ()).unwrap_err();
        let (a, _a) = successor();
        assert_eq!(
            restore(&a),
            Err(format!("{}: {undecodable}", file.display())),
            "1 (a). a state that does not decode refuses the restore"
        );
        assert_eq!(jobs(&a), Vec::new(), "1 (a). the refused restore applied nothing");
        assert_eq!(std::fs::read(&file).unwrap(), half, "1 (a). the file stays as it was");
        let mut other: serde_json::Value = serde_json::from_slice(&whole).unwrap();
        other["version"] = json!(VERSION + 1);
        let another = serde_json::to_vec(&other).unwrap();
        std::fs::write(&file, &another).unwrap();
        let (b, _b) = successor();
        assert_eq!(
            restore(&b),
            Err(format!("{}: version {}; this gpu-switch reads version {}", file.display(), VERSION + 1, VERSION)),
            "2 (b). a state of another version refuses the restore"
        );
        assert_eq!(jobs(&b), Vec::new(), "2 (b). the refused restore applied nothing");
        assert_eq!(std::fs::read(&file).unwrap(), another, "2 (b). the file stays as it was");
        std::fs::remove_file(&file).unwrap();
        let (c, _c) = successor();
        assert_eq!(restore(&c), Ok(()), "3 (c). an absent state starts empty");
        assert_eq!(jobs(&c), Vec::new(), "3 (c). nothing to restore");
    }

    #[test]
    fn split_persistence_keeps_live_checkpoints_in_runtime_dir_and_only_writes_changed_prefs_to_state_dir() {
        let (_base, root) = daemon(json!({}));
        let state_dir = root.path().join("state");
        let runtime_dir = root.path().join("runtime");
        let fresh_runtime = root.path().join("runtime-reboot");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&runtime_dir).unwrap();
        std::fs::create_dir_all(&fresh_runtime).unwrap();

        let (d, _unused) = daemon(json!({
            "state_dir": &state_dir,
            "runtime_dir": &runtime_dir,
        }));
        d.update(|s| {
            s.serve_wanted = true;
            s.profile_override = Some("dflash2".into());
        });
        register(&d, Side::Host(1000), spec(None));
        save(&d);

        assert!(path(&runtime_dir).exists(), "live checkpoint lives in runtime_dir");
        assert!(!path(&state_dir).exists(), "state_dir must not get live state.json writes");
        assert!(prefs_path(&state_dir).exists(), "reboot-persistent prefs live in state_dir");
        let prefs_mtime_1 = std::fs::metadata(prefs_path(&state_dir)).unwrap().modified().unwrap();

        // Adding more jobs updates runtime_dir/state.json without rewriting state_dir/prefs.json.
        std::thread::sleep(Duration::from_millis(20));
        register(&d, Side::Host(1000), spec(Some("kernel-b")));
        save(&d);
        let prefs_mtime_2 = std::fs::metadata(prefs_path(&state_dir)).unwrap().modified().unwrap();
        assert_eq!(prefs_mtime_1, prefs_mtime_2, "unchanged prefs must not rewrite prefs.json on SSD");

        // Same-boot restart restores all jobs and prefs from runtime_dir/state.json.
        let (same_boot, _u2) = daemon(json!({
            "state_dir": &state_dir,
            "runtime_dir": &runtime_dir,
        }));
        assert_eq!(restore(&same_boot), Ok(()));
        assert_eq!(jobs(&same_boot), jobs(&d));
        assert!(same_boot.with(|s| s.serve_wanted && s.profile_override.as_deref() == Some("dflash2")));

        // Post-reboot start (empty tmpfs runtime_dir): restores prefs from state_dir/prefs.json.
        let (after_reboot, _u3) = daemon(json!({
            "state_dir": &state_dir,
            "runtime_dir": &fresh_runtime,
        }));
        assert_eq!(restore(&after_reboot), Ok(()));
        assert_eq!(jobs(&after_reboot), Vec::new());
        assert!(after_reboot.with(|s| s.serve_wanted && s.profile_override.as_deref() == Some("dflash2")));
    }

    #[test]
    fn split_persistence_migrates_legacy_state_json_on_first_upgrade() {
        let (_base, root) = daemon(json!({}));
        let state_dir = root.path().join("state");
        let runtime_dir = root.path().join("runtime");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&runtime_dir).unwrap();

        // Simulate pre-upgrade daemon writing state_dir/state.json.
        let (old, _u1) = daemon(json!({ "state_dir": &state_dir }));
        old.update(|s| s.serve_wanted = true);
        register(&old, Side::Host(1000), spec(None));
        save(&old);
        assert!(path(&state_dir).exists());

        // Upgraded daemon with runtime_dir migrates seamlessly on same-boot restart.
        let (new_d, _u2) = daemon(json!({
            "state_dir": &state_dir,
            "runtime_dir": &runtime_dir,
        }));
        assert_eq!(restore(&new_d), Ok(()));
        assert_eq!(jobs(&new_d), jobs(&old), "same-boot upgrade preserves every job");
        assert!(new_d.with(|s| s.serve_wanted));
        assert!(path(&runtime_dir).exists(), "checkpoint moved to runtime_dir");
        assert!(prefs_path(&state_dir).exists(), "prefs written to state_dir");
        assert!(!path(&state_dir).exists(), "obsolete legacy state.json removed from state_dir");
    }

    #[test]
    fn saver_does_not_write_on_poller_observations_alone() {
        let (d, dir) = daemon(json!({}));
        let rt = runtime();
        let saver = {
            let _entered = rt.enter();
            Saver::spawn(d.clone())
        };
        for _ in 0..5 {
            d.observe(|_| {});
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            !path(dir.path()).exists(),
            "routine d.observe() poller ticks must never trigger background state.json writes"
        );
        rt.block_on(saver.finish(&d));
        assert!(path(dir.path()).exists(), "graceful shutdown finish() writes the final snapshot");
    }

    #[test]
    fn split_persistence_reboot_clears_tasks_but_keeps_all_rentals_backfills_and_local_totals() {
        use crate::fixtures::own;
        use crate::process_identity::Instance;
        use crate::protocol::ExternalGpuState;
        use crate::switch::control::tests::reading;
        use crate::switch::rentals::{RentalLedger, RentalRecord, RentalRegistration};

        let (_base, root) = daemon(json!({}));
        let state_dir = root.path().join("state");
        let runtime_boot1 = root.path().join("runtime-boot1");
        let runtime_boot2 = root.path().join("runtime-boot2");
        let runtime_boot3 = root.path().join("runtime-boot3");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&runtime_boot1).unwrap();
        std::fs::create_dir_all(&runtime_boot2).unwrap();
        std::fs::create_dir_all(&runtime_boot3).unwrap();

        let boot = |id: &str| Instance {
            boot_id: id.into(),
            pid: std::process::id(),
            start_ticks: 1,
        };

        // Pre-populate persistent on-disk job history before boot 1 (2 local jobs + 1 external job).
        {
            let hist = crate::switch::history::History::open(&state_dir).unwrap();
            let mut h1 = own(1, JobState::Done);
            h1.submitted_at = 1_790_000_000.0;
            h1.started_at = Some(1_790_000_005.0);
            h1.finished_at = Some(1_790_000_105.0);
            h1.runs = 1;
            let mut h2 = own(2, JobState::Failed);
            h2.submitted_at = 1_790_000_200.0;
            h2.started_at = Some(1_790_000_210.0);
            h2.finished_at = Some(1_790_000_260.0);
            h2.runs = 1;
            let mut ext = own(3, JobState::Done);
            ext.submitted_at = 1_790_000_300.0;
            ext.finished_at = Some(1_790_000_400.0);
            ext.runs = 1;
            ext.assigned_gpu = Some("colab-1:0".into());
            hist.append(vec![
                (Side::Host(1000), h1),
                (Side::Host(1000), h2),
                (Side::Host(1000), ext),
            ])
            .unwrap();
        }

        // Boot 1: restore seeds local_totals from history, then we add live tasks, a closed rental,
        // a historical backfill, an active rental (that will be orphaned on reboot), and 2 new local jobs.
        let (d1, _u1) = reading(
            json!({
                "state_dir": &state_dir,
                "runtime_dir": &runtime_boot1,
            }),
            None,
            boot("boot-uuid-1"),
        );
        assert_eq!(restore(&d1), Ok(()));
        d1.with(|s| {
            let c = s.rentals.local_counters();
            assert!(c.seeded_from_history);
            assert_eq!((c.jobs_ran, c.jobs_succeeded, c.jobs_failed), (2, 1, 1));
        });

        let t0 = 1_800_000_000.0;
        let active_job_id = register(&d1, Side::Host(1000), spec(None));
        let done_local_id = register(&d1, Side::Host(1000), spec(None));
        let fail_local_id = register(&d1, Side::Host(1000), spec(None));
        d1.update(|s| {
            for (id, exit) in [(done_local_id, Some(0)), (fail_local_id, Some(1))] {
                let j = s.job_mut(Side::Host(1000), id).unwrap();
                j.state = JobState::Running;
                j.runs = 1;
                j.started_at = Some(t0);
                crate::switch::daemon::finish_run(&d1, s, Side::Host(1000), id, exit, None);
            }
            // Calling end_job on an already-terminal job must NOT double-count local totals.
            crate::switch::daemon::end_job(
                &d1,
                s,
                Side::Host(1000),
                done_local_id,
                JobState::Killed,
                "duplicate end".into(),
            );

            // Closed past rental.
            let reg_past = RentalRegistration {
                wire_gpu_id: "vast-past-1:0".into(),
                provider: "vast".into(),
                raw_instance_id: "past-1".into(),
                device_ordinal: 0,
                gpu_name: "NVIDIA RTX 4090".into(),
                vram_total_bytes: 24u64 << 30,
                state: ExternalGpuState::Ready,
                ..Default::default()
            };
            s.rentals.on_gpu_registered(reg_past, t0);
            s.rentals.on_gpu_unregistered("vast-past-1:0", Some(1.25), t0 + 100.0);

            // Historical backfill rental.
            s.rentals
                .record_historical(
                    RentalRecord {
                        provider: "nebius".into(),
                        raw_instance_id: "backfill-99".into(),
                        gpu_name: "NVIDIA H100 80GB HBM3".into(),
                        rented_at: t0 - 7200.0,
                        ended_at: Some(t0 - 3600.0),
                        total_spent: Some(2.95),
                        owner_agent_id: Some("T3-hist-agent".into()),
                        ..Default::default()
                    },
                    false,
                )
                .unwrap();

            // Active rental left open when host reboots.
            let reg_orphan = RentalRegistration {
                wire_gpu_id: "colab-orphan-1:0".into(),
                provider: "colab".into(),
                raw_instance_id: "orphan-1".into(),
                device_ordinal: 0,
                gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                vram_total_bytes: 96u64 << 30,
                state: ExternalGpuState::Ready,
                owner_agent_id: Some("T3-orphan-owner".into()),
                ..Default::default()
            };
            s.rentals.on_gpu_registered(reg_orphan, t0 + 200.0);
            s.rentals_dirty = true;
        });

        // Simulate daemon shutdown flush (Saver::finish flushes dirty rentals + state.json).
        let rt = runtime();
        let saver = {
            let _entered = rt.enter();
            Saver::spawn(d1.clone())
        };
        rt.block_on(saver.finish(&d1));
        assert!(RentalLedger::path(&state_dir).exists());
        assert!(!RentalLedger::path(&runtime_boot1).exists());
        assert_eq!(jobs(&d1).len(), 3);
        assert!(d1.with(|s| s.job(Side::Host(1000), active_job_id).is_some()));

        // Boot 2: wiped tmpfs runtime_dir + brand-new boot_id!
        let (d2, _u2) = reading(
            json!({
                "state_dir": &state_dir,
                "runtime_dir": &runtime_boot2,
            }),
            None,
            boot("boot-uuid-2"),
        );
        assert_eq!(restore(&d2), Ok(()));

        // 1. Ephemeral task list cleared completely on reboot.
        assert_eq!(jobs(&d2), Vec::new());

        // 2. Permanent rentals ledger retains past rental + historical backfill + orphaned active
        //    rental (automatically closed with "host rebooted") + exact persistent local totals.
        d2.with(|s| {
            assert!(s.rentals.active_rentals().is_empty());
            assert_eq!(s.rentals.past_rentals().len(), 3);

            let orphan = s
                .rentals
                .past_rentals()
                .iter()
                .find(|r| r.raw_instance_id == "orphan-1")
                .expect("orphaned active rental moved to past_rentals");
            assert_eq!(orphan.state, "released");
            assert_eq!(orphan.note.as_deref(), Some("host rebooted"));
            assert_eq!(orphan.owner_agent_id.as_deref(), Some("T3-orphan-owner"));

            let backfill = s
                .rentals
                .past_rentals()
                .iter()
                .find(|r| r.raw_instance_id == "backfill-99")
                .expect("historical backfill survived reboot");
            assert_eq!(backfill.total_spent, Some(2.95));
            assert_eq!(backfill.owner_agent_id.as_deref(), Some("T3-hist-agent"));

            let past = s
                .rentals
                .past_rentals()
                .iter()
                .find(|r| r.raw_instance_id == "past-1")
                .expect("past rental survived reboot");
            assert_eq!(past.total_spent, Some(1.25));

            let c = s.rentals.local_counters();
            assert!(c.seeded_from_history);
            // 2 from history + 2 from boot 1 = 4 total (2 ok, 2 fail).
            assert_eq!(c.jobs_ran, 4);
            assert_eq!(c.jobs_succeeded, 2);
            assert_eq!(c.jobs_failed, 2);

            // View builds LocalGpuSummary directly from persistent local_totals (not empty s.sides).
            let snap = crate::switch::view::status(&d2, s, Side::Host(1000), None, Instant::now());
            let local_gpu = &snap.rentals.unwrap().local_gpus[0];
            assert_eq!(local_gpu.active_jobs, 0);
            assert_eq!(local_gpu.jobs_ran, 4);
            assert_eq!(local_gpu.jobs_succeeded, 2);
            assert_eq!(local_gpu.jobs_failed, 2);
        });

        // Boot 3: second reboot does NOT double-count seeded history and preserves everything.
        let (d3, _u3) = reading(
            json!({
                "state_dir": &state_dir,
                "runtime_dir": &runtime_boot3,
            }),
            None,
            boot("boot-uuid-3"),
        );
        assert_eq!(restore(&d3), Ok(()));
        d3.with(|s| {
            assert_eq!(s.rentals.past_rentals().len(), 3);
            let c = s.rentals.local_counters();
            assert_eq!((c.jobs_ran, c.jobs_succeeded, c.jobs_failed), (4, 2, 2));
        });
    }

    #[test]
    fn rental_gov_state_survives_smooth_daemon_restart() {
        use crate::protocol::{ExternalGpuRegistration, ExternalGpuState};
        use tokio::sync::mpsc;

        let (d, dir) = daemon(json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;
        let reg = ExternalGpuRegistration::untrusted_opsec(
            "nebius-pers:0",
            "nebius",
            "pers",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            json!({"host": "10.0.0.1"}),
        )
        .with_owner_agent_id("T3-aaaa1111-2222-4333-8444-555555555555")
        .with_max_runtime_secs(Some(1800))
        .with_max_runtime_grace_secs(Some(900))
        .with_idle_timeout_secs(Some(120))
        .with_idle_warn_secs(Some(60))
        .with_provision_started_at(Some(t0))
        .with_state(ExternalGpuState::Ready);

        d.with(|s| {
            crate::switch::external::register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            crate::switch::rental_gov::extend_idle(
                &d,
                s,
                Side::Host(1000),
                "nebius-1",
                300,
                Some("prep".into()),
                t0 + 100.0,
            )
            .unwrap();
            crate::switch::rental_gov::extend_deadline(
                &d,
                s,
                Side::Host(1000),
                "nebius-1",
                Some(600),
                None,
                None,
                t0 + 100.0,
            )
            .unwrap();
        });
        save(&d);

        let (successor, _u) = daemon(json!({ "state_dir": dir.path() }));
        assert_eq!(restore(&successor), Ok(()));
        successor.with(|s| {
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "pers".into()))
                .expect("rental_gov restored across restart");
            assert_eq!(
                gov.owner_agent_id.as_deref(),
                Some("T3-aaaa1111-2222-4333-8444-555555555555")
            );
            assert_eq!(gov.launch_at, t0);
            assert_eq!(gov.deadline_at, Some(t0 + 2400.0));
            assert_eq!(gov.max_runtime_grace_secs, Some(900));
            assert_eq!(gov.effective_max_runtime_grace_secs(), 900);
            assert_eq!(
                s.external_gpus
                    .get("nebius-pers:0")
                    .and_then(|g| g.max_runtime_grace_secs),
                Some(900)
            );
            assert_eq!(gov.idle_timeout_secs, Some(120));
            assert_eq!(gov.idle_warn_secs, Some(60));
            assert_eq!(gov.idle_extended_until, Some(t0 + 400.0));
            assert_eq!(gov.extension_count, 1);
            assert!(gov.ready_observed);
        });
    }

    #[test]
    fn restore_rentals_backfills_missing_owner_uid_for_active_rentals_from_external_gpus() {
        use crate::protocol::{ExternalGpuRegistration, ExternalGpuState};
        use tokio::sync::mpsc;

        let (d, dir) = daemon(json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let gpu_id = "vast-legacy-uid:0";
        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "vast",
            "legacy-uid",
            0,
            "NVIDIA GeForce RTX 5090",
            [12, 0],
            32u64 << 30,
            json!({"host": "10.0.0.2"}),
        )
        .with_owner_agent_id("T3-backfill-uid")
        .with_state(ExternalGpuState::Ready);

        d.with(|s| {
            crate::switch::external::register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            // Simulate a pre-`owner_uid` rentals.json where active record lacks `owner_uid`.
            let rec = s
                .rentals
                .active
                .iter_mut()
                .find(|r| r.wire_gpu_id == gpu_id)
                .unwrap();
            rec.owner_uid = None;
            save_rentals(&d, s);
        });
        save(&d);

        let (successor, _u) = daemon(json!({ "state_dir": dir.path() }));
        assert_eq!(restore(&successor), Ok(()));
        successor.with(|s| {
            let rec = s
                .rentals
                .get_active(gpu_id)
                .expect("active rental survives same-boot restore");
            assert_eq!(
                rec.owner_uid,
                Some(1000),
                "restore_rentals must backfill owner_uid from restored ExternalGpu"
            );
            // Non-root owner (uid 1000) can reconcile cleanly; other non-root uid (2000) is rejected.
            assert!(crate::switch::external::reconcile_rental(
                &successor,
                s,
                2000,
                gpu_id,
                Some(2.0),
                Some(0.50),
            )
            .is_err());
            assert_eq!(
                crate::switch::external::reconcile_rental(
                    &successor,
                    s,
                    1000,
                    gpu_id,
                    Some(2.0),
                    Some(0.50),
                ),
                Ok(true)
            );
        });
    }

    #[test]
    fn rental_gov_warn_only_fields_and_recent_consumers_survive_restart_and_legacy_restores() {
        use crate::protocol::{ExternalGpuRegistration, ExternalGpuState, MachineBilling};
        use crate::switch::rental_gov::{RecentConsumer, MAX_RECENT_CONSUMER_CLASSES};
        use tokio::sync::mpsc;

        let (d, dir) = daemon(json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 600.0;
        let reg = ExternalGpuRegistration::untrusted_opsec(
            "colab-warn:0",
            "colab",
            "warn-inst",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96u64 << 30,
            json!({"host": "10.0.0.7"}),
        )
        .with_owner_agent_id("T3-owner-1111")
        .with_idle_timeout_secs(Some(0))
        .with_idle_warn_secs(Some(240))
        .with_idle_warn_repeat_secs(Some(900))
        .with_idle_notify_agents(vec!["T3-consumer-b1".into(), "T3-consumer-b2".into()])
        .with_billing(Some(MachineBilling {
            account: "acc_colab".into(),
            unit: "CU".into(),
            cost_per_hour: 10.0,
            remaining_budget: Some(100.0),
            spent: Some(5.0),
        }))
        .with_state(ExternalGpuState::Ready);

        let expected_recent = RecentConsumer {
            side: Side::Host(1000),
            thread_id: "consumer-recent-1".to_string(),
            last_seen: t0 + 10.0,
        };

        d.with(|s| {
            crate::switch::external::register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            crate::switch::rental_gov::on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-warn:0",
                Some("T3-consumer-recent-1"),
                t0 + 10.0,
            );
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "warn-inst".into()))
                .unwrap();
            gov.last_idle_warn_at = Some(t0 + 300.0);
            gov.idle_warn_count = 2;
            gov.tier_a_notified_this_episode = true;
        });
        save(&d);

        // 1. Round-trip save/restore preserves all warn-only fields and side-scoped recent_external_consumers.
        let (successor, _u1) = daemon(json!({ "state_dir": dir.path() }));
        assert_eq!(restore(&successor), Ok(()));
        successor.with(|s| {
            let gov = s
                .rental_gov
                .get(&("colab".into(), "warn-inst".into()))
                .expect("rental_gov restored");
            assert_eq!(gov.idle_timeout_secs, None);
            assert_eq!(gov.idle_warn_secs, Some(240));
            assert_eq!(gov.idle_warn_repeat_secs, Some(900));
            assert_eq!(
                gov.idle_notify_agents,
                vec!["T3-consumer-b1".to_string(), "T3-consumer-b2".to_string()]
            );
            assert!(gov.metered_or_untrusted);
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 300.0));
            assert_eq!(gov.idle_warn_count, 2);
            assert!(gov.tier_a_notified_this_episode);
            assert_eq!(gov.recent_consumer_agents, vec![expected_recent.clone()]);
            assert_eq!(
                s.recent_external_consumers.get("rtx_pro_6000"),
                Some(&vec![expected_recent.clone()])
            );
            let gpu = s.external_gpus.get("colab-warn:0").unwrap();
            assert_eq!(gpu.idle_warn_repeat_secs, Some(900));
            assert_eq!(
                gpu.idle_notify_agents,
                vec!["T3-consumer-b1".to_string(), "T3-consumer-b2".to_string()]
            );
        });

        // 1b. Restore prunes expired entries (>24h old), per-class overflow (>8), and >64 classes.
        let stale_ts = t0 - 100_000.0;
        d.with(|s| {
            s.recent_external_consumers.clear();
            s.recent_external_consumers.insert(
                "expired_only".into(),
                vec![RecentConsumer {
                    side: Side::Host(1000),
                    thread_id: "stale-tid".into(),
                    last_seen: stale_ts,
                }],
            );
            // Class with 10 valid entries + 1 expired entry (must prune expired and cap to 8 newest).
            let mut over_cap = vec![RecentConsumer {
                side: Side::Host(1000),
                thread_id: "stale-in-full".into(),
                last_seen: stale_ts,
            }];
            for idx in 0..10u32 {
                over_cap.push(RecentConsumer {
                    side: Side::Host(1000),
                    thread_id: format!("full-{idx}"),
                    last_seen: t0 + 100.0 + idx as f64,
                });
            }
            s.recent_external_consumers
                .insert("class_full".into(), over_cap);
            // Add 69 more classes (total 70 live classes -> oldest 6 evicted down to 64).
            for idx in 0..69usize {
                s.recent_external_consumers.insert(
                    format!("class_{idx:03}"),
                    vec![RecentConsumer {
                        side: Side::Host(1000),
                        thread_id: format!("tid-{idx}"),
                        last_seen: t0 + idx as f64,
                    }],
                );
            }
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "warn-inst".into()))
                .unwrap();
            gov.recent_consumer_agents.push(RecentConsumer {
                side: Side::Host(1000),
                thread_id: "gov-stale".into(),
                last_seen: stale_ts,
            });
        });
        save(&d);
        let (pruned_restored, _u_prune) = daemon(json!({ "state_dir": dir.path() }));
        assert_eq!(restore(&pruned_restored), Ok(()));
        pruned_restored.with(|s| {
            assert!(!s.recent_external_consumers.contains_key("expired_only"));
            assert_eq!(s.recent_external_consumers.len(), MAX_RECENT_CONSUMER_CLASSES);
            for evicted in 0..6usize {
                assert!(
                    !s.recent_external_consumers
                        .contains_key(&format!("class_{evicted:03}")),
                    "oldest class_{evicted:03} should be evicted on restore"
                );
            }
            assert!(s.recent_external_consumers.contains_key("class_006"));
            let full = s
                .recent_external_consumers
                .get("class_full")
                .expect("newest class_full preserved");
            assert_eq!(full.len(), 8);
            assert_eq!(full[0].thread_id, "full-9");
            assert_eq!(full[7].thread_id, "full-2");
            let gov = s
                .rental_gov
                .get(&("colab".into(), "warn-inst".into()))
                .unwrap();
            assert_eq!(gov.recent_consumer_agents, vec![expected_recent]);
        });

        // 2. Legacy snapshot missing all new fields restores cleanly and backfills `metered_or_untrusted`.
        let file = path(dir.path());
        let mut raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        raw.as_object_mut().unwrap().remove("recent_external_consumers");
        for gov_val in raw["rental_gov"].as_array_mut().unwrap() {
            let obj = gov_val.as_object_mut().unwrap();
            for field in [
                "idle_warn_repeat_secs",
                "idle_notify_agents",
                "metered_or_untrusted",
                "last_idle_warn_at",
                "idle_warn_count",
                "idle_episode_consumer_notified",
                "tier_a_notified_this_episode",
                "consumer_last_notified",
                "recent_consumer_agents",
            ] {
                obj.remove(field);
            }
            obj.remove("idle_warn_secs");
        }
        for gpu_val in raw["external_gpus"].as_array_mut().unwrap() {
            let obj = gpu_val.as_object_mut().unwrap();
            obj.remove("idle_warn_repeat_secs");
            obj.remove("idle_notify_agents");
            obj.remove("idle_warn_secs");
        }
        std::fs::write(&file, serde_json::to_vec(&raw).unwrap()).unwrap();

        let (legacy_restored, _u2) = daemon(json!({ "state_dir": dir.path() }));
        assert_eq!(restore(&legacy_restored), Ok(()));
        legacy_restored.with(|s| {
            let gov = s
                .rental_gov
                .get(&("colab".into(), "warn-inst".into()))
                .expect("legacy rental_gov restored");
            assert!(
                gov.metered_or_untrusted,
                "legacy snapshot must backfill metered_or_untrusted from live external_gpus"
            );
            assert_eq!(
                gov.effective_idle_warn_secs(),
                Some(crate::switch::rental_gov::DEFAULT_WARN_ONLY_IDLE_SECS)
            );
            assert_eq!(gov.idle_warn_repeat_secs, None);
            assert!(gov.idle_notify_agents.is_empty());
            assert_eq!(gov.last_idle_warn_at, None);
            assert_eq!(gov.idle_warn_count, 0);
            assert!(!gov.tier_a_notified_this_episode);
            assert!(gov.recent_consumer_agents.is_empty());
            assert!(s.recent_external_consumers.is_empty());
        });
    }
}
