//! Durable GPU rental session ledger (`state_dir/rentals.json`) with exact time-waste
//! accounting (bring-up, job preparation, teardown, active compute, and idle) and
//! time-weighted NVML utilisation/power integration.
//!
//! Tracks both currently active rented GPUs and historical past rentals across daemon
//! restarts, while also providing a [`LocalGpuSummary`] projection for the native `GPUs`
//! overview tab.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::protocol::{
    infer_gpu_class, normalize_gpu_class, ExternalGpuRegistration, ExternalGpuState, JobState,
    MachineBilling, OPSEC_RUNNER,
};
use crate::saved_file::{self, Optional};

/// Filename inside the `gpu-switch` state directory storing the durable rental ledger.
pub const RENTALS_FILE: &str = "rentals.json";

/// Persisted JSON schema version for [`RentalLedger`].
pub const RENTALS_SCHEMA_VERSION: u32 = 1;

/// Default maximum number of closed historical rentals retained on disk.
pub const DEFAULT_MAX_HISTORY: usize = 500;

/// Maximum gap (seconds) across which the last observed active-job NVML utilisation sample
/// is carried forward when a non-telemetry event (such as job completion or live snapshot)
/// arrives after the previous telemetry poll.
const MAX_CARRY_UTIL_SECS: f64 = 30.0;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Terminal outcome of a job that ran on a tracked rental GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RentalJobOutcome {
    Done,
    Yielded,
    Failed,
    Killed,
    Preempted,
    Cancelled,
}

impl RentalJobOutcome {
    /// Maps a terminal [`JobState`] into a [`RentalJobOutcome`]; returns `None` for active states.
    pub fn from_job_state(state: JobState) -> Option<Self> {
        match state {
            JobState::Done => Some(Self::Done),
            JobState::Yielded => Some(Self::Yielded),
            JobState::Failed => Some(Self::Failed),
            JobState::Killed => Some(Self::Killed),
            JobState::Preempted => Some(Self::Preempted),
            JobState::Cancelled => Some(Self::Cancelled),
            JobState::Queued | JobState::Running | JobState::Stopping => None,
        }
    }
}

/// Registration payload consumed by [`RentalLedger::on_gpu_registered`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RentalRegistration {
    pub wire_gpu_id: String,
    pub provider: String,
    pub raw_instance_id: String,
    pub device_ordinal: u32,
    pub gpu_name: String,
    pub gpu_class: Option<String>,
    pub vram_total_bytes: u64,
    pub trusted: bool,
    pub interruptible: bool,
    pub opsec_only: bool,
    /// Optional short machine alias (e.g. `"colab-1"`); auto-assigned if absent/empty.
    pub machine_alias: Option<String>,
    /// Optional short device alias (e.g. `"colab-1:0"`); defaults to `"{machine_alias}:{ordinal}"`.
    pub device_alias: Option<String>,
    pub billing: Option<MachineBilling>,
    /// Optional Unix timestamp when VM/container provisioning started (before registration).
    pub provision_started_at: Option<f64>,
    /// Optional Unix timestamp when billing/rental started.
    pub rented_since: Option<f64>,
    /// Optional Unix timestamp when `gpu-switch` registered the GPU (defaults to `now_ts`).
    pub registered_at: Option<f64>,
    pub state: ExternalGpuState,
    pub note: Option<String>,
}

impl RentalRegistration {
    /// Builds a [`RentalRegistration`] from a wire [`ExternalGpuRegistration`].
    pub fn from_external_registration(reg: &ExternalGpuRegistration, registered_at: f64) -> Self {
        let opsec_only = !reg.trusted
            || (!reg.allowed_runners.is_empty()
                && reg.allowed_runners.iter().all(|r| r == OPSEC_RUNNER));
        Self {
            wire_gpu_id: reg.gpu_id.clone(),
            provider: reg.provider.clone(),
            raw_instance_id: reg.instance_id.clone(),
            device_ordinal: reg.device_ordinal,
            gpu_name: reg.name.clone(),
            gpu_class: reg.gpu_class.clone(),
            vram_total_bytes: reg.vram_total_bytes,
            trusted: reg.trusted,
            interruptible: reg.interruptible,
            opsec_only,
            machine_alias: reg.machine_alias.clone(),
            device_alias: None,
            billing: reg.billing.clone(),
            provision_started_at: reg.provision_started_at,
            rented_since: reg.rented_since,
            registered_at: Some(registered_at),
            state: reg.state,
            note: reg.note.clone(),
        }
    }
}

/// Summary of an owned local GPU displayed alongside active rented GPUs in the `GPUs` tab.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalGpuSummary {
    pub machine_alias: String,
    pub device_alias: String,
    pub device_ordinal: u32,
    pub gpu_name: String,
    pub gpu_class: String,
    pub state: String,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub gpu_util_pct: Option<u32>,
    pub power_watts: Option<f64>,
    pub power_limit_watts: Option<f64>,
    pub temp_c: Option<u32>,
    pub active_jobs: usize,
    pub jobs_ran: u64,
    pub jobs_succeeded: u64,
    pub jobs_failed: u64,
    pub uptime_secs: Option<f64>,
    pub note: Option<String>,
}

/// One active or historical GPU rental session with exact waste, job, spend, and utilisation accounting.
///
/// Time-partition invariant for exclusive workloads:
/// `bringup_secs + teardown_secs + job_prep_secs + effective_compute_secs + idle_secs + unhealthy_secs`
/// sums directly to the rental wall duration (`ended_at.unwrap_or(now) - rented_at`) plus any
/// extra post-unregister `provider_teardown_secs`.
///
/// `job_prep_secs` is strictly separate from `bringup_secs` and equals
/// `in_lease_job_prep_secs + ready_waiting_prep_secs`.
/// `active_job_secs` is the sum of admitted job `gpu_seconds` (which includes in-lease preparation),
/// while `effective_compute_secs` excludes `in_lease_job_prep_secs`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalRecord {
    pub rental_id: String,
    pub machine_alias: String,
    pub device_alias: String,
    pub provider: String,
    pub raw_instance_id: String,
    pub wire_gpu_id: String,
    pub device_ordinal: u32,
    pub gpu_name: String,
    pub gpu_class: String,
    pub vram_total_bytes: u64,
    pub trusted: bool,
    pub interruptible: bool,
    pub opsec_only: bool,
    pub account: Option<String>,
    pub billing_unit: Option<String>,
    pub cost_per_hour: Option<f64>,
    pub total_spent: Option<f64>,
    pub spend_estimated: bool,

    // Lifecycle timestamps (Unix seconds f64)
    pub rented_at: f64,
    pub first_ready_at: Option<f64>,
    pub draining_started_at: Option<f64>,
    pub ended_at: Option<f64>,
    pub state: String,

    // Job counts (`jobs_ran == jobs_succeeded + jobs_failed + jobs_cancelled`;
    // `jobs_preempted` is also counted inside `jobs_failed` and broken out separately).
    pub jobs_ran: u64,
    pub jobs_succeeded: u64,
    pub jobs_failed: u64,
    pub jobs_cancelled: u64,
    pub jobs_preempted: u64,
    pub active_jobs: usize,

    // Separate time-waste and utilisation buckets (seconds)
    pub bringup_secs: f64,
    pub teardown_secs: f64,
    pub cleaning_secs: f64,
    pub draining_secs: f64,
    pub provider_teardown_secs: f64,
    pub job_prep_secs: f64,
    pub in_lease_job_prep_secs: f64,
    pub ready_waiting_prep_secs: f64,
    pub active_job_secs: f64,
    pub effective_compute_secs: f64,
    pub idle_secs: f64,
    pub unhealthy_secs: f64,

    // Time-weighted NVML utilisation and power/energy integrals
    pub util_weighted_sum: f64,
    pub util_sampled_secs: f64,
    pub busy_util_weighted_sum: f64,
    pub busy_util_sampled_secs: f64,
    pub last_gpu_util_pct: Option<u32>,
    pub energy_joules: f64,
    pub power_sampled_secs: f64,
    pub mean_power_watts: Option<f64>,
    pub last_power_watts: Option<f64>,

    // Derived snapshot convenience percentages (0.0..=100.0)
    pub overall_util_pct: Option<f64>,
    pub busy_util_pct: Option<f64>,
    pub duty_pct: Option<f64>,

    pub note: Option<String>,

    // Internal live-tick bookkeeping (serialized so smooth daemon restarts resume seamlessly)
    pub(crate) last_tick_at: f64,
    pub(crate) has_preparing_waiter: bool,
    pub(crate) current_busy_since: Option<f64>,
    pub(crate) busy_wall_secs: f64,
    pub(crate) last_telemetry_at: Option<f64>,
}

impl RentalRecord {
    /// True while this rental has not yet ended.
    pub fn is_active(&self) -> bool {
        self.ended_at.is_none()
    }

    /// Wall-clock rental duration in seconds (`ended_at.unwrap_or(now_ts) - rented_at`, clamped `>= 0`).
    pub fn total_wall_secs(&self, now_ts: f64) -> f64 {
        let end = self.ended_at.unwrap_or(now_ts);
        if !end.is_finite() || !self.rented_at.is_finite() {
            return 0.0;
        }
        (end - self.rented_at).max(0.0)
    }

    /// Time-weighted mean NVML GPU utilisation over all sampled seconds (`util_weighted_sum / util_sampled_secs`).
    pub fn mean_gpu_util_pct(&self) -> Option<f64> {
        (self.util_sampled_secs > 0.0)
            .then(|| (self.util_weighted_sum / self.util_sampled_secs).clamp(0.0, 100.0))
    }

    /// Time-weighted GPU utilisation across the entire rental wall duration (treating unsampled
    /// bring-up, idle, cleaning, and teardown periods as 0% utilisation). Returns `None` if no
    /// NVML utilisation reading was ever observed.
    pub fn overall_util_pct(&self, now_ts: f64) -> Option<f64> {
        if self.util_sampled_secs <= 0.0 {
            return None;
        }
        let denom = self.total_wall_secs(now_ts).max(self.util_sampled_secs);
        (denom > 0.0).then(|| (self.util_weighted_sum / denom).clamp(0.0, 100.0))
    }

    /// Time-weighted mean NVML GPU utilisation strictly during intervals with active jobs.
    pub fn busy_util_pct(&self) -> Option<f64> {
        (self.busy_util_sampled_secs > 0.0)
            .then(|| (self.busy_util_weighted_sum / self.busy_util_sampled_secs).clamp(0.0, 100.0))
    }

    /// Fraction of rental wall time occupied by admitted jobs (`100 * active_job_secs / total_wall_secs`,
    /// clamped to `0..=100`).
    pub fn duty_pct(&self, now_ts: f64) -> Option<f64> {
        let wall = self.total_wall_secs(now_ts);
        (wall > 0.0).then(|| (100.0 * self.active_job_secs / wall).clamp(0.0, 100.0))
    }

    /// Time-weighted mean power draw in watts from NVML telemetry, if available.
    pub fn mean_power_watts(&self) -> Option<f64> {
        if self.power_sampled_secs > 0.0 {
            Some((self.energy_joules / self.power_sampled_secs).max(0.0))
        } else {
            self.mean_power_watts.or(self.last_power_watts)
        }
    }

    /// Effective spend `(amount, is_estimated)` at `now_ts`. Uses exact provider-reported
    /// `total_spent` when present, falling back to `cost_per_hour * wall_secs / 3600` if metered.
    pub fn effective_spent(&self, now_ts: f64) -> Option<(f64, bool)> {
        if let Some(spent) = self.total_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            return Some((spent, self.spend_estimated));
        }
        let rate = self.cost_per_hour.filter(|v| v.is_finite() && *v > 0.0)?;
        let wall = self.total_wall_secs(now_ts);
        Some((rate * (wall / 3600.0), true))
    }

    /// Sum of the three explicitly tracked waste categories (`bringup + job_prep + teardown`).
    pub fn waste_total_secs(&self) -> f64 {
        self.bringup_secs + self.job_prep_secs + self.teardown_secs
    }

    /// Returns a snapshot copy of this record ticked forward to `now_ts` (for active rentals),
    /// including any in-flight job duration and refreshed derived percentages.
    pub fn live_ticked(&self, now_ts: f64) -> RentalRecord {
        let mut copy = self.clone();
        let ref_ts = if copy.is_active() {
            copy.tick_to_non_telemetry(now_ts);
            if copy.active_jobs > 0 {
                if let Some(since) = copy.current_busy_since {
                    let in_flight = (now_ts - since).max(0.0);
                    copy.active_job_secs += in_flight;
                    copy.effective_compute_secs += in_flight;
                }
            }
            if copy.total_spent.is_none() {
                if let Some((est, is_est)) = copy.effective_spent(now_ts) {
                    copy.total_spent = Some(est);
                    copy.spend_estimated = is_est;
                }
            }
            now_ts
        } else {
            copy.ended_at.unwrap_or(now_ts)
        };
        copy.refresh_derived(ref_ts);
        copy
    }

    fn refresh_derived(&mut self, ref_ts: f64) {
        self.job_prep_secs = self.in_lease_job_prep_secs + self.ready_waiting_prep_secs;
        self.teardown_secs = self.cleaning_secs + self.draining_secs + self.provider_teardown_secs;
        self.mean_power_watts = if self.power_sampled_secs > 0.0 {
            Some((self.energy_joules / self.power_sampled_secs).max(0.0))
        } else {
            self.last_power_watts
        };
        self.overall_util_pct = self.overall_util_pct(ref_ts);
        self.busy_util_pct = self.busy_util_pct();
        self.duty_pct = self.duty_pct(ref_ts);
    }

    /// Advances state duration buckets over `[last_tick_at, now_ts]` for non-telemetry events
    /// (state transitions, job admission/completion, unregister, live snapshot).
    fn tick_to_non_telemetry(&mut self, now_ts: f64) {
        if !now_ts.is_finite() || now_ts <= self.last_tick_at {
            return;
        }
        let dt = now_ts - self.last_tick_at;
        self.accumulate_bucket(dt, self.active_jobs, self.has_preparing_waiter);

        // If a job is actively running and we had a recent NVML sample, carry it across
        // bounded sub-poll gaps so short tails before job completion/snapshots stay smooth.
        if self.state == ExternalGpuState::Ready.as_str() && self.active_jobs > 0 {
            let carry_dt = dt.min(MAX_CARRY_UTIL_SECS);
            if let Some(u) = self.last_gpu_util_pct {
                let uf = f64::from(u.min(100));
                self.util_weighted_sum += uf * carry_dt;
                self.util_sampled_secs += carry_dt;
                self.busy_util_weighted_sum += uf * carry_dt;
                self.busy_util_sampled_secs += carry_dt;
            }
            if let Some(w) = self.last_power_watts.filter(|v| v.is_finite() && *v >= 0.0) {
                self.energy_joules += w * carry_dt;
                self.power_sampled_secs += carry_dt;
            }
        }

        self.last_tick_at = now_ts;
        self.refresh_derived(now_ts);
    }

    fn accumulate_bucket(&mut self, dt: f64, active_jobs: usize, has_preparing_waiter: bool) {
        if dt <= 0.0 {
            return;
        }
        match self.state.as_str() {
            "provisioning" => {
                self.bringup_secs += dt;
            }
            "cleaning" => {
                self.cleaning_secs += dt;
                self.teardown_secs =
                    self.cleaning_secs + self.draining_secs + self.provider_teardown_secs;
            }
            "draining" => {
                if active_jobs > 0 {
                    self.busy_wall_secs += dt;
                } else {
                    self.draining_secs += dt;
                    self.teardown_secs =
                        self.cleaning_secs + self.draining_secs + self.provider_teardown_secs;
                }
            }
            "unhealthy" => {
                self.unhealthy_secs += dt;
            }
            "ready" => {
                if active_jobs > 0 {
                    self.busy_wall_secs += dt;
                } else if has_preparing_waiter {
                    self.ready_waiting_prep_secs += dt;
                    self.job_prep_secs =
                        self.in_lease_job_prep_secs + self.ready_waiting_prep_secs;
                } else {
                    self.idle_secs += dt;
                }
            }
            _ => {}
        }
    }
}

/// Aggregate counters and waste/utilisation breakdown across all tracked GPUs and rentals.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalsSummary {
    pub active_local_gpus: usize,
    pub active_rented_gpus: usize,
    pub active_total_gpus: usize,
    pub past_rentals_count: usize,
    pub spend_by_unit: BTreeMap<String, f64>,
    pub active_spend_by_unit: BTreeMap<String, f64>,
    pub total_jobs_ran: u64,
    pub total_jobs_succeeded: u64,
    pub total_jobs_failed: u64,
    pub total_jobs_cancelled: u64,
    pub total_jobs_preempted: u64,
    pub total_wall_secs: f64,
    pub total_active_job_secs: f64,
    pub total_effective_compute_secs: f64,
    pub total_bringup_secs: f64,
    pub total_job_prep_secs: f64,
    pub total_in_lease_job_prep_secs: f64,
    pub total_ready_waiting_prep_secs: f64,
    pub total_teardown_secs: f64,
    pub total_idle_secs: f64,
    pub total_unhealthy_secs: f64,
    pub overall_duty_pct: Option<f64>,
    pub overall_util_pct: Option<f64>,
    pub overall_busy_util_pct: Option<f64>,
    pub total_energy_joules: f64,
}

/// Complete wire and UI snapshot produced by [`RentalLedger::snapshot`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalsSnapshot {
    pub generated_at: f64,
    pub local_gpus: Vec<LocalGpuSummary>,
    pub active_rentals: Vec<RentalRecord>,
    pub past_rentals: Vec<RentalRecord>,
    pub summary: RentalsSummary,
}

/// Durable rental session ledger persisted to `state_dir/rentals.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalLedger {
    pub version: u32,
    pub max_history: usize,
    pub next_rental_seq: u64,
    /// Per-provider sequential machine alias counters (`"colab" -> 1`, `"nebius" -> 2`, ...).
    pub provider_alias_counters: BTreeMap<String, u64>,
    pub active: Vec<RentalRecord>,
    pub history: Vec<RentalRecord>,
}

impl Default for RentalLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl RentalLedger {
    /// Creates an empty ledger with [`DEFAULT_MAX_HISTORY`] retention.
    pub fn new() -> Self {
        Self::with_max_history(DEFAULT_MAX_HISTORY)
    }

    /// Creates an empty ledger with an explicit historical retention bound.
    pub fn with_max_history(max_history: usize) -> Self {
        Self {
            version: RENTALS_SCHEMA_VERSION,
            max_history: max_history.max(1),
            next_rental_seq: 0,
            provider_alias_counters: BTreeMap::new(),
            active: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Canonical ledger path inside `state_dir`.
    pub fn path(state_dir: &Path) -> PathBuf {
        state_dir.join(RENTALS_FILE)
    }

    /// Loads a ledger from `path`. Returns an empty ledger when the file does not exist yet
    /// (`ENOENT`); returns `Err` on unreadable or malformed files or unsupported schema versions.
    pub fn load_from(path: &Path) -> Result<Self, String> {
        match saved_file::read(path).decode(path, decode_ledger) {
            Optional::Present(mut ledger) => {
                if ledger.max_history == 0 {
                    ledger.max_history = DEFAULT_MAX_HISTORY;
                }
                Ok(ledger)
            }
            Optional::Absent => Ok(Self::new()),
            Optional::Failed(err) => Err(err),
        }
    }

    /// Atomically persists this ledger to `path` via write + `fsync` + rename.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("creating rental ledger dir {}: {e}", dir.display()))?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serializing rental ledger: {e}"))?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            ".{RENTALS_FILE}.{}.{seq}.tmp",
            std::process::id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("creating {}: {e}", tmp.display()))?;
        if let Err(e) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("writing {}: {e}", tmp.display()));
        }
        drop(file);
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "renaming {} -> {}: {e}",
                tmp.display(),
                path.display()
            ));
        }
        if let Ok(dir_fd) = std::fs::File::open(dir) {
            let _ = dir_fd.sync_all();
        }
        Ok(())
    }

    pub fn active_rentals(&self) -> &[RentalRecord] {
        &self.active
    }

    pub fn past_rentals(&self) -> &[RentalRecord] {
        &self.history
    }

    pub fn get_active(&self, wire_gpu_id: &str) -> Option<&RentalRecord> {
        self.active.iter().find(|r| r.wire_gpu_id == wire_gpu_id)
    }

    pub fn find_by_rental_id(&self, rental_id: &str) -> Option<&RentalRecord> {
        self.active
            .iter()
            .chain(self.history.iter())
            .find(|r| r.rental_id == rental_id)
    }

    /// Registers a GPU into the active ledger, or updates the existing live rental in place
    /// when the same active `(provider, raw_instance_id, device_ordinal)` (or `wire_gpu_id`)
    /// reconnects or re-registers.
    pub fn on_gpu_registered(
        &mut self,
        reg: RentalRegistration,
        now_ts: f64,
    ) -> &RentalRecord {
        let now_ts = sanitize_ts(now_ts);
        let provider = reg.provider.trim().to_string();
        let raw_instance_id = reg.raw_instance_id.trim().to_string();
        let gpu_class = reg
            .gpu_class
            .as_deref()
            .map(normalize_gpu_class)
            .filter(|c| !c.is_empty())
            .or_else(|| infer_gpu_class(&reg.gpu_name))
            .unwrap_or_else(|| "unknown".into());

        // Deduplicate live reconnects/re-registrations by `(provider, raw_instance_id, ordinal)` or `wire_gpu_id`.
        if let Some(idx) = self.find_active_match(&provider, &raw_instance_id, reg.device_ordinal, &reg.wire_gpu_id) {
            let rec = &mut self.active[idx];
            rec.tick_to_non_telemetry(now_ts);
            rec.wire_gpu_id = reg.wire_gpu_id;
            if !reg.gpu_name.trim().is_empty() {
                rec.gpu_name = reg.gpu_name;
            }
            if gpu_class != "unknown" {
                rec.gpu_class = gpu_class;
            }
            if reg.vram_total_bytes > 0 {
                rec.vram_total_bytes = reg.vram_total_bytes;
            }
            rec.trusted = reg.trusted;
            rec.interruptible = reg.interruptible;
            rec.opsec_only = reg.opsec_only;
            if let Some(alias) = reg.machine_alias.filter(|s| !s.trim().is_empty()) {
                rec.machine_alias = alias.trim().to_string();
            }
            if let Some(alias) = reg.device_alias.filter(|s| !s.trim().is_empty()) {
                rec.device_alias = alias.trim().to_string();
            }
            apply_billing(rec, reg.billing.as_ref());
            if let Some(earliest) = earliest_valid_ts(&[
                Some(rec.rented_at),
                reg.provision_started_at,
                reg.rented_since,
                reg.registered_at,
            ]) {
                rec.rented_at = earliest;
            }
            if let Some(note) = reg.note {
                rec.note = (!note.trim().is_empty()).then_some(note);
            }
            apply_state_transition(rec, reg.state, now_ts);
            rec.refresh_derived(now_ts);
            return &self.active[idx];
        }

        // Brand-new rental record.
        let registered_at = reg
            .registered_at
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(now_ts);
        let rented_at = earliest_valid_ts(&[
            reg.provision_started_at,
            reg.rented_since,
            Some(registered_at),
            Some(now_ts),
        ])
        .unwrap_or(now_ts);

        let machine_alias = self.resolve_machine_alias(
            &provider,
            &raw_instance_id,
            reg.machine_alias.as_deref(),
        );
        let device_alias = reg
            .device_alias
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| format!("{machine_alias}:{}", reg.device_ordinal));

        let rental_id = self.allocate_rental_id(
            &provider,
            &raw_instance_id,
            reg.device_ordinal,
            rented_at,
        );

        // Pre-registration bring-up accounting:
        // - If provider supplied `provision_started_at < now_ts`, that elapsed pre-registration
        //   boot window counts into `bringup_secs` (whether arriving as Provisioning or Ready).
        // - Otherwise, if arriving in `Provisioning` with `rented_at < now_ts`, that elapsed
        //   window also counts into `bringup_secs`.
        let pre_reg_bringup = if let Some(prov_start) = reg
            .provision_started_at
            .filter(|v| v.is_finite() && *v >= 0.0 && *v < now_ts)
        {
            (now_ts - prov_start).max(0.0)
        } else if reg.state == ExternalGpuState::Provisioning && rented_at < now_ts {
            (now_ts - rented_at).max(0.0)
        } else {
            0.0
        };

        let first_ready_at = (reg.state == ExternalGpuState::Ready).then_some(now_ts);
        let draining_started_at = (reg.state == ExternalGpuState::Draining).then_some(now_ts);

        let mut rec = RentalRecord {
            rental_id,
            machine_alias,
            device_alias,
            provider,
            raw_instance_id,
            wire_gpu_id: reg.wire_gpu_id,
            device_ordinal: reg.device_ordinal,
            gpu_name: reg.gpu_name,
            gpu_class,
            vram_total_bytes: reg.vram_total_bytes,
            trusted: reg.trusted,
            interruptible: reg.interruptible,
            opsec_only: reg.opsec_only,
            rented_at,
            first_ready_at,
            draining_started_at,
            ended_at: None,
            state: reg.state.as_str().to_string(),
            bringup_secs: pre_reg_bringup,
            note: reg.note.filter(|n| !n.trim().is_empty()),
            last_tick_at: now_ts,
            ..Default::default()
        };
        apply_billing(&mut rec, reg.billing.as_ref());
        rec.refresh_derived(now_ts);
        self.active.push(rec);
        self.active.last().expect("just pushed")
    }

    /// Records a lifecycle state transition (`Provisioning -> Ready -> Cleaning -> Draining -> Unhealthy`),
    /// integrating elapsed seconds cleanly into `bringup_secs`, `teardown_secs`, `idle_secs`, etc.
    pub fn on_gpu_state_changed(
        &mut self,
        wire_gpu_id: &str,
        new_state: ExternalGpuState,
        now_ts: f64,
    ) -> bool {
        let now_ts = sanitize_ts(now_ts);
        let Some(rec) = self.active.iter_mut().find(|r| r.wire_gpu_id == wire_gpu_id) else {
            return false;
        };
        rec.tick_to_non_telemetry(now_ts);
        apply_state_transition(rec, new_state, now_ts);
        rec.refresh_derived(now_ts);
        true
    }

    /// Integrates one telemetry sample for an active rental:
    /// - Attributes `[last_tick_at, now_ts]` to the active state bucket (using backward-interval
    ///   weighting matching NVML utilisation/power semantics).
    /// - Updates time-weighted overall & busy GPU utilisation and power/energy integrals.
    /// - Updates live provider-reported `total_spent` when supplied.
    /// - Separates `ready_waiting_prep_secs` (rolled into `job_prep_secs`) from empty `idle_secs`.
    #[allow(clippy::too_many_arguments)]
    pub fn on_gpu_telemetry(
        &mut self,
        wire_gpu_id: &str,
        gpu_util_pct: Option<u32>,
        power_watts: Option<f64>,
        total_spent: Option<f64>,
        active_jobs: usize,
        has_preparing_waiter: bool,
        now_ts: f64,
    ) -> bool {
        let now_ts = sanitize_ts(now_ts);
        let Some(rec) = self.active.iter_mut().find(|r| r.wire_gpu_id == wire_gpu_id) else {
            return false;
        };

        let dt = if now_ts > rec.last_tick_at {
            now_ts - rec.last_tick_at
        } else {
            0.0
        };

        // Backward-interval state & occupancy attribution: for `Ready` (and graceful mid-job
        // `Draining`), use the observed `active_jobs` / `has_preparing_waiter` covering
        // `[last_tick_at, now_ts]`.
        rec.accumulate_bucket(dt, active_jobs, has_preparing_waiter);

        if let Some(u) = gpu_util_pct {
            let clamped = u.min(100);
            rec.last_gpu_util_pct = Some(clamped);
            if dt > 0.0 {
                let uf = f64::from(clamped);
                rec.util_weighted_sum += uf * dt;
                rec.util_sampled_secs += dt;
                if active_jobs > 0 {
                    rec.busy_util_weighted_sum += uf * dt;
                    rec.busy_util_sampled_secs += dt;
                }
            }
        }

        if let Some(w) = power_watts.filter(|v| v.is_finite() && *v >= 0.0) {
            rec.last_power_watts = Some(w);
            if dt > 0.0 {
                rec.energy_joules += w * dt;
                rec.power_sampled_secs += dt;
            }
        }

        if let Some(spent) = total_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            rec.total_spent = Some(spent);
            rec.spend_estimated = false;
        }

        // Keep active_jobs & busy-clock synchronized cleanly.
        if rec.active_jobs == 0 && active_jobs > 0 {
            rec.current_busy_since = Some(now_ts);
        } else if rec.active_jobs > 0 && active_jobs == 0 {
            rec.current_busy_since = None;
        }
        rec.active_jobs = active_jobs;
        rec.has_preparing_waiter = has_preparing_waiter && active_jobs == 0;
        if now_ts > rec.last_tick_at {
            rec.last_tick_at = now_ts;
        }
        rec.last_telemetry_at = Some(now_ts);
        rec.refresh_derived(now_ts);
        true
    }

    /// Marks that a job has been admitted onto `wire_gpu_id` at `now_ts`.
    pub fn on_job_admitted(&mut self, wire_gpu_id: &str, now_ts: f64) -> bool {
        let now_ts = sanitize_ts(now_ts);
        let Some(rec) = self.active.iter_mut().find(|r| r.wire_gpu_id == wire_gpu_id) else {
            return false;
        };
        rec.tick_to_non_telemetry(now_ts);
        if rec.active_jobs == 0 {
            rec.current_busy_since = Some(now_ts);
        }
        rec.active_jobs = rec.active_jobs.saturating_add(1);
        rec.has_preparing_waiter = false;
        rec.refresh_derived(now_ts);
        true
    }

    /// Records completion of an admitted job on `wire_gpu_id`, booking its outcome counts,
    /// `gpu_secs` (total grant duration including in-lease prep), and `job_prep_secs`
    /// (in-lease preparation / no-VRAM startup duration, strictly separate from bring-up).
    ///
    /// If the GPU was just unregistered (e.g. abrupt spot preemption where disconnect fires
    /// moments before the job process exits), matches the most recently closed rental for
    /// `wire_gpu_id` within 120 seconds so preempted/failed job metrics are never lost.
    pub fn on_job_finished(
        &mut self,
        wire_gpu_id: &str,
        outcome: RentalJobOutcome,
        gpu_secs: f64,
        job_prep_secs: f64,
        now_ts: f64,
    ) -> bool {
        let now_ts = sanitize_ts(now_ts);
        let (rec, is_active) = match self.active.iter_mut().find(|r| r.wire_gpu_id == wire_gpu_id) {
            Some(r) => (r, true),
            None => match self.history.iter_mut().rev().find(|r| {
                r.wire_gpu_id == wire_gpu_id
                    && r.ended_at
                        .is_some_and(|end| (now_ts - end).abs() <= 120.0)
            }) {
                Some(r) => (r, false),
                None => return false,
            },
        };
        if is_active {
            rec.tick_to_non_telemetry(now_ts);
        }

        let g = sanitize_nonneg(gpu_secs);
        let p = sanitize_nonneg(job_prep_secs);

        rec.jobs_ran = rec.jobs_ran.saturating_add(1);
        match outcome {
            RentalJobOutcome::Done | RentalJobOutcome::Yielded => {
                rec.jobs_succeeded = rec.jobs_succeeded.saturating_add(1);
            }
            RentalJobOutcome::Failed | RentalJobOutcome::Killed => {
                rec.jobs_failed = rec.jobs_failed.saturating_add(1);
            }
            RentalJobOutcome::Preempted => {
                rec.jobs_failed = rec.jobs_failed.saturating_add(1);
                rec.jobs_preempted = rec.jobs_preempted.saturating_add(1);
            }
            RentalJobOutcome::Cancelled => {
                rec.jobs_cancelled = rec.jobs_cancelled.saturating_add(1);
            }
        }

        rec.active_job_secs += g;
        rec.in_lease_job_prep_secs += p;
        rec.effective_compute_secs += (g - p).max(0.0);
        rec.job_prep_secs = rec.in_lease_job_prep_secs + rec.ready_waiting_prep_secs;

        if is_active {
            rec.active_jobs = rec.active_jobs.saturating_sub(1);
            if rec.active_jobs == 0 {
                rec.current_busy_since = None;
            } else {
                // Re-anchor in-flight clock so already-booked job duration is never double-counted.
                rec.current_busy_since = Some(now_ts);
            }
            rec.refresh_derived(now_ts);
        } else {
            let end_ts = rec.ended_at.unwrap_or(now_ts);
            rec.refresh_derived(end_ts);
        }
        true
    }

    /// Closes an active rental on unregister/release, freezing final spend and teardown time
    /// and moving the record into bounded persistent history.
    pub fn on_gpu_unregistered(
        &mut self,
        wire_gpu_id: &str,
        final_spent: Option<f64>,
        now_ts: f64,
    ) -> Option<RentalRecord> {
        self.on_gpu_unregistered_with_details(wire_gpu_id, final_spent, None, None, now_ts)
    }

    /// Extended unregister hook allowing optional provider-supplied teardown time and close note.
    pub fn on_gpu_unregistered_with_details(
        &mut self,
        wire_gpu_id: &str,
        final_spent: Option<f64>,
        provider_teardown_secs: Option<f64>,
        reason: Option<&str>,
        now_ts: f64,
    ) -> Option<RentalRecord> {
        let now_ts = sanitize_ts(now_ts);
        let idx = self
            .active
            .iter()
            .position(|r| r.wire_gpu_id == wire_gpu_id)?;
        let mut rec = self.active.remove(idx);
        rec.tick_to_non_telemetry(now_ts);

        if let Some(extra_td) = provider_teardown_secs.map(sanitize_nonneg) {
            rec.provider_teardown_secs += extra_td;
        }
        if let Some(why) = reason.map(str::trim).filter(|s| !s.is_empty()) {
            rec.note = Some(why.to_string());
        }

        rec.active_jobs = 0;
        rec.current_busy_since = None;
        rec.has_preparing_waiter = false;
        rec.ended_at = Some(now_ts.max(rec.rented_at));
        rec.state = "released".into();

        if let Some(spent) = final_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            rec.total_spent = Some(spent);
            rec.spend_estimated = false;
        } else if rec.total_spent.is_none() {
            if let Some((est, is_est)) = rec.effective_spent(now_ts) {
                rec.total_spent = Some(est);
                rec.spend_estimated = is_est;
            }
        }

        let end_ts = rec.ended_at.unwrap_or(now_ts);
        rec.refresh_derived(end_ts);

        let closed = rec.clone();
        self.history.push(rec);
        self.prune_history();
        Some(closed)
    }

    /// Attaches post-release provider teardown time or settled final spend to an active or
    /// already-closed rental (lookup by `rental_id` or `wire_gpu_id`, preferring newest match).
    pub fn record_provider_teardown(
        &mut self,
        id_or_wire_gpu_id: &str,
        extra_teardown_secs: f64,
        final_spent: Option<f64>,
    ) -> bool {
        let extra = sanitize_nonneg(extra_teardown_secs);
        let rec = self
            .active
            .iter_mut()
            .rev()
            .find(|r| r.rental_id == id_or_wire_gpu_id || r.wire_gpu_id == id_or_wire_gpu_id)
            .or_else(|| {
                self.history.iter_mut().rev().find(|r| {
                    r.rental_id == id_or_wire_gpu_id || r.wire_gpu_id == id_or_wire_gpu_id
                })
            });
        let Some(rec) = rec else {
            return false;
        };
        rec.provider_teardown_secs += extra;
        if let Some(spent) = final_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            rec.total_spent = Some(spent);
            rec.spend_estimated = false;
        }
        let ref_ts = rec.ended_at.unwrap_or(rec.last_tick_at);
        rec.refresh_derived(ref_ts);
        true
    }

    /// Produces a wire/UI snapshot with live-ticked active rentals, newest-first past rentals,
    /// per-unit spend totals, and aggregate waste/utilisation summary.
    pub fn snapshot(&self, now_ts: f64) -> RentalsSnapshot {
        self.snapshot_with_local(now_ts, Vec::new())
    }

    /// Same as [`Self::snapshot`], attaching local GPU summaries for the `GPUs` overview tab.
    pub fn snapshot_with_local(
        &self,
        now_ts: f64,
        local_gpus: Vec<LocalGpuSummary>,
    ) -> RentalsSnapshot {
        let now_ts = sanitize_ts(now_ts);
        let mut active_rentals: Vec<RentalRecord> = self
            .active
            .iter()
            .map(|r| r.live_ticked(now_ts))
            .collect();
        active_rentals.sort_by(|a, b| {
            a.provider
                .cmp(&b.provider)
                .then_with(|| a.device_alias.cmp(&b.device_alias))
                .then_with(|| a.rental_id.cmp(&b.rental_id))
        });

        let mut past_rentals: Vec<RentalRecord> = self
            .history
            .iter()
            .map(|r| {
                let mut copy = r.clone();
                let ref_ts = copy.ended_at.unwrap_or(now_ts);
                copy.refresh_derived(ref_ts);
                copy
            })
            .collect();
        past_rentals.sort_by(|a, b| {
            b.ended_at
                .unwrap_or(b.rented_at)
                .total_cmp(&a.ended_at.unwrap_or(a.rented_at))
                .then_with(|| b.rented_at.total_cmp(&a.rented_at))
                .then_with(|| b.rental_id.cmp(&a.rental_id))
        });

        let summary = compute_summary(&local_gpus, &active_rentals, &past_rentals, now_ts);
        RentalsSnapshot {
            generated_at: now_ts,
            local_gpus,
            active_rentals,
            past_rentals,
            summary,
        }
    }

    fn find_active_match(
        &self,
        provider: &str,
        raw_instance_id: &str,
        device_ordinal: u32,
        wire_gpu_id: &str,
    ) -> Option<usize> {
        self.active.iter().position(|r| {
            (r.provider == provider
                && r.raw_instance_id == raw_instance_id
                && r.device_ordinal == device_ordinal)
                || (!wire_gpu_id.is_empty() && r.wire_gpu_id == wire_gpu_id)
        })
    }

    fn resolve_machine_alias(
        &mut self,
        provider: &str,
        raw_instance_id: &str,
        explicit: Option<&str>,
    ) -> String {
        if let Some(alias) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return alias.to_string();
        }
        // Share the same machine alias across multiple GPU ordinals on one live machine.
        if let Some(existing) = self
            .active
            .iter()
            .find(|r| r.provider == provider && r.raw_instance_id == raw_instance_id)
        {
            return existing.machine_alias.clone();
        }
        let slug = provider_alias_slug(provider);
        let counter = self.provider_alias_counters.entry(slug.clone()).or_insert(0);
        *counter = counter.saturating_add(1);
        format!("{slug}-{counter}")
    }

    fn allocate_rental_id(
        &mut self,
        provider: &str,
        raw_instance_id: &str,
        device_ordinal: u32,
        rented_at: f64,
    ) -> String {
        self.next_rental_seq = self.next_rental_seq.saturating_add(1);
        let sec = rented_at.max(0.0).floor() as u64;
        let base = format!(
            "{}:{}:{}@{sec}",
            provider_alias_slug(provider),
            sanitize_id_segment(raw_instance_id),
            device_ordinal
        );
        let collides = self
            .active
            .iter()
            .chain(self.history.iter())
            .any(|r| r.rental_id == base);
        if collides {
            format!("{base}#{}", self.next_rental_seq)
        } else {
            base
        }
    }

    fn prune_history(&mut self) {
        let cap = self.max_history.max(1);
        if self.history.len() <= cap {
            return;
        }
        // Keep the newest `cap` records by `ended_at` (fallback `rented_at`).
        self.history.sort_by(|a, b| {
            a.ended_at
                .unwrap_or(a.rented_at)
                .total_cmp(&b.ended_at.unwrap_or(b.rented_at))
                .then_with(|| a.rented_at.total_cmp(&b.rented_at))
                .then_with(|| a.rental_id.cmp(&b.rental_id))
        });
        let excess = self.history.len() - cap;
        self.history.drain(..excess);
    }
}

fn compute_summary(
    local_gpus: &[LocalGpuSummary],
    active_rentals: &[RentalRecord],
    past_rentals: &[RentalRecord],
    now_ts: f64,
) -> RentalsSummary {
    let mut s = RentalsSummary {
        active_local_gpus: local_gpus.len(),
        active_rented_gpus: active_rentals.len(),
        active_total_gpus: local_gpus.len() + active_rentals.len(),
        past_rentals_count: past_rentals.len(),
        ..Default::default()
    };

    let mut total_util_weighted = 0.0_f64;
    let mut total_util_wall = 0.0_f64;
    let mut total_busy_util_weighted = 0.0_f64;
    let mut total_busy_util_secs = 0.0_f64;

    for (is_active, r) in active_rentals
        .iter()
        .map(|r| (true, r))
        .chain(past_rentals.iter().map(|r| (false, r)))
    {
        let wall = r.total_wall_secs(now_ts);
        s.total_jobs_ran = s.total_jobs_ran.saturating_add(r.jobs_ran);
        s.total_jobs_succeeded = s.total_jobs_succeeded.saturating_add(r.jobs_succeeded);
        s.total_jobs_failed = s.total_jobs_failed.saturating_add(r.jobs_failed);
        s.total_jobs_cancelled = s.total_jobs_cancelled.saturating_add(r.jobs_cancelled);
        s.total_jobs_preempted = s.total_jobs_preempted.saturating_add(r.jobs_preempted);
        s.total_wall_secs += wall;
        s.total_active_job_secs += r.active_job_secs;
        s.total_effective_compute_secs += r.effective_compute_secs;
        s.total_bringup_secs += r.bringup_secs;
        s.total_job_prep_secs += r.job_prep_secs;
        s.total_in_lease_job_prep_secs += r.in_lease_job_prep_secs;
        s.total_ready_waiting_prep_secs += r.ready_waiting_prep_secs;
        s.total_teardown_secs += r.teardown_secs;
        s.total_idle_secs += r.idle_secs;
        s.total_unhealthy_secs += r.unhealthy_secs;
        s.total_energy_joules += r.energy_joules;

        if r.util_sampled_secs > 0.0 {
            total_util_weighted += r.util_weighted_sum;
            total_util_wall += wall.max(r.util_sampled_secs);
        }
        if r.busy_util_sampled_secs > 0.0 {
            total_busy_util_weighted += r.busy_util_weighted_sum;
            total_busy_util_secs += r.busy_util_sampled_secs;
        }
        if let Some((amt, _)) = r.effective_spent(now_ts) {
            let unit = normalize_billing_unit(r.billing_unit.as_deref());
            *s.spend_by_unit.entry(unit.clone()).or_insert(0.0) += amt;
            if is_active {
                *s.active_spend_by_unit.entry(unit).or_insert(0.0) += amt;
            }
        }
    }

    if s.total_wall_secs > 0.0 {
        s.overall_duty_pct = Some((100.0 * s.total_active_job_secs / s.total_wall_secs).clamp(0.0, 100.0));
    }
    if total_util_wall > 0.0 {
        s.overall_util_pct = Some((total_util_weighted / total_util_wall).clamp(0.0, 100.0));
    }
    if total_busy_util_secs > 0.0 {
        s.overall_busy_util_pct =
            Some((total_busy_util_weighted / total_busy_util_secs).clamp(0.0, 100.0));
    }

    s
}

fn decode_ledger(bytes: Vec<u8>) -> Result<RentalLedger, String> {
    let ledger: RentalLedger = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if ledger.version == 0 || ledger.version > RENTALS_SCHEMA_VERSION {
        return Err(format!(
            "unsupported rentals.json version {}; this build supports up to version {RENTALS_SCHEMA_VERSION}",
            ledger.version
        ));
    }
    Ok(ledger)
}

fn apply_state_transition(rec: &mut RentalRecord, new_state: ExternalGpuState, now_ts: f64) {
    rec.state = new_state.as_str().to_string();
    match new_state {
        ExternalGpuState::Ready => {
            rec.first_ready_at.get_or_insert(now_ts);
        }
        ExternalGpuState::Draining => {
            rec.draining_started_at.get_or_insert(now_ts);
            rec.has_preparing_waiter = false;
        }
        ExternalGpuState::Cleaning | ExternalGpuState::Unhealthy | ExternalGpuState::Provisioning => {
            rec.has_preparing_waiter = false;
        }
    }
}

fn apply_billing(rec: &mut RentalRecord, billing: Option<&MachineBilling>) {
    let Some(b) = billing else {
        return;
    };
    if !b.account.trim().is_empty() {
        rec.account = Some(b.account.trim().to_string());
    }
    if !b.unit.trim().is_empty() {
        rec.billing_unit = Some(normalize_billing_unit(Some(&b.unit)));
    }
    if b.cost_per_hour.is_finite() && b.cost_per_hour >= 0.0 {
        rec.cost_per_hour = Some(b.cost_per_hour);
    }
    if let Some(spent) = b.spent.filter(|v| v.is_finite() && *v >= 0.0) {
        rec.total_spent = Some(spent);
        rec.spend_estimated = false;
    }
}

fn normalize_billing_unit(raw: Option<&str>) -> String {
    let trimmed = raw.unwrap_or("USD").trim();
    if trimmed.is_empty() {
        return "USD".into();
    }
    match trimmed.to_ascii_uppercase().as_str() {
        "USD" | "$" => "USD".into(),
        "EUR" | "€" => "EUR".into(),
        "CU" => "CU".into(),
        _ => trimmed.to_string(),
    }
}

fn provider_alias_slug(provider: &str) -> String {
    let lower = provider.trim().to_ascii_lowercase();
    match lower.as_str() {
        "" => "gpu".into(),
        "google-colab" | "google_colab" | "colab" => "colab".into(),
        "nebius-cloud" | "nebius" => "nebius".into(),
        "vast.ai" | "vast-ai" | "vastai" | "vast" => "vast".into(),
        "google-cloud" | "gcp" => "gcp".into(),
        other => {
            let clean: String = other
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect();
            let trimmed = clean.trim_matches('-');
            if trimmed.is_empty() {
                "gpu".into()
            } else {
                trimmed.chars().take(16).collect()
            }
        }
    }
}

fn sanitize_id_segment(raw: &str) -> String {
    let s: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    if s.is_empty() {
        "inst".into()
    } else {
        s
    }
}

fn sanitize_ts(ts: f64) -> f64 {
    if ts.is_finite() && ts >= 0.0 {
        ts
    } else {
        0.0
    }
}

fn sanitize_nonneg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

fn earliest_valid_ts(candidates: &[Option<f64>]) -> Option<f64> {
    candidates
        .iter()
        .copied()
        .flatten()
        .filter(|v| v.is_finite() && *v > 0.0)
        .reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} to be within {eps} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "gpu-queue-rentals-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_reg(
        provider: &str,
        instance_id: &str,
        ordinal: u32,
        state: ExternalGpuState,
        billing: Option<MachineBilling>,
    ) -> RentalRegistration {
        RentalRegistration {
            wire_gpu_id: format!("{provider}-{instance_id}:{ordinal}"),
            provider: provider.into(),
            raw_instance_id: instance_id.into(),
            device_ordinal: ordinal,
            gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            gpu_class: Some("rtx_pro_6000".into()),
            vram_total_bytes: 96u64 << 30,
            trusted: false,
            interruptible: true,
            opsec_only: true,
            machine_alias: None,
            device_alias: None,
            billing,
            provision_started_at: None,
            rented_since: None,
            registered_at: None,
            state,
            note: None,
        }
    }

    #[test]
    fn full_lifecycle_exact_waste_and_utilisation_accounting() {
        // Timeline (all timestamps relative to t0 = 1_700_000_000.0):
        //   [0,   35]: Provisioning (35s bringup)
        //   [35, 139]: Ready + Job 1 (4s in-lease job-prep @ 0% util + 100s run @ 99% util) -> Done
        //   [139,141]: Cleaning (2s teardown)
        //   [141,149]: Ready + waiting-on-prep (8s ready_waiting_prep)
        //   [149,172]: Ready + Job 2 (3s in-lease job-prep @ 0% util + 20s run @ 80% util) -> Failed
        //   [172,184]: Draining (12s teardown)
        //   t = 184  : Unregistered with final_spent = 18.40 CU
        //
        // Expected exact totals:
        //   wall = 184s
        //   bringup_secs = 35s
        //   teardown_secs = 14s (2s cleaning + 12s draining)
        //   job_prep_secs = 15s (7s in-lease + 8s ready_waiting_prep)
        //   active_job_secs = 127s (104s + 23s)
        //   effective_compute_secs = 120s (100s + 20s)
        //   idle_secs = 0s
        //   jobs_ran = 2, jobs_succeeded = 1, jobs_failed = 1
        //   util_weighted_sum = 99*100 + 80*20 = 11_500
        //   overall_util_pct = 11_500 / 184 = 62.5%
        //   busy_util_pct = 11_500 / 127 = 90.55118...%
        //   duty_pct = 100 * 127 / 184 = 69.021739...%
        let t0 = 1_700_000_000.0;
        let mut ledger = RentalLedger::new();
        let billing = MachineBilling {
            account: "acc_sirati_tw".into(),
            unit: "CU".into(),
            cost_per_hour: 10.0,
            remaining_budget: Some(200.0),
            spent: Some(0.0),
        };
        let mut reg = sample_reg(
            "colab",
            "gpu-g4-s-9988776655443322",
            0,
            ExternalGpuState::Provisioning,
            Some(billing),
        );
        reg.provision_started_at = Some(t0);
        reg.registered_at = Some(t0 + 10.0);
        let wire_id = reg.wire_gpu_id.clone();

        // Register 10s after provisioning began (pre-reg bringup = 10s), still Provisioning.
        let r = ledger.on_gpu_registered(reg, t0 + 10.0);
        assert_eq!(r.machine_alias, "colab-1");
        assert_eq!(r.device_alias, "colab-1:0");
        approx(r.rented_at, t0, 1e-9);
        approx(r.bringup_secs, 10.0, 1e-9);

        // Live snapshot mid-provisioning at t0 + 25s shows 25s bringup.
        let mid_snap = ledger.snapshot(t0 + 25.0);
        assert_eq!(mid_snap.active_rentals.len(), 1);
        approx(mid_snap.active_rentals[0].bringup_secs, 25.0, 1e-9);

        // Enters Ready at t0 + 35s (total bringup = 35s).
        assert!(ledger.on_gpu_state_changed(&wire_id, ExternalGpuState::Ready, t0 + 35.0));

        // Job 1 admitted at t0 + 35s.
        assert!(ledger.on_job_admitted(&wire_id, t0 + 35.0));
        // 4s in-lease job prep at 0% util, 60W.
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(0),
            Some(60.0),
            Some(4.0),
            1,
            false,
            t0 + 39.0,
        ));
        // 100s compute at 99% util, 450W.
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(99),
            Some(450.0),
            Some(14.0),
            1,
            false,
            t0 + 139.0,
        ));
        // Job 1 succeeds (total grant 104s, 4s job-prep).
        assert!(ledger.on_job_finished(
            &wire_id,
            RentalJobOutcome::Done,
            104.0,
            4.0,
            t0 + 139.0,
        ));

        // Post-job Cleaning gate for 2s ([139, 141]).
        assert!(ledger.on_gpu_state_changed(&wire_id, ExternalGpuState::Cleaning, t0 + 139.0));
        assert!(ledger.on_gpu_state_changed(&wire_id, ExternalGpuState::Ready, t0 + 141.0));

        // Ready with 0 active jobs while queued job is preparing for 8s ([141, 149]).
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(0),
            Some(50.0),
            Some(15.0),
            0,
            true,
            t0 + 149.0,
        ));

        // Job 2 admitted at t0 + 149s: 3s prep @ 0% + 20s run @ 80%, then Failed.
        assert!(ledger.on_job_admitted(&wire_id, t0 + 149.0));
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(0),
            Some(60.0),
            Some(15.3),
            1,
            false,
            t0 + 152.0,
        ));
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(80),
            Some(380.0),
            Some(17.2),
            1,
            false,
            t0 + 172.0,
        ));
        assert!(ledger.on_job_finished(
            &wire_id,
            RentalJobOutcome::Failed,
            23.0,
            3.0,
            t0 + 172.0,
        ));

        // Draining for 12s ([172, 184]), then unregistered with final spend 18.40 CU.
        assert!(ledger.on_gpu_state_changed(&wire_id, ExternalGpuState::Draining, t0 + 172.0));
        let closed = ledger
            .on_gpu_unregistered(&wire_id, Some(18.40), t0 + 184.0)
            .expect("closed rental");

        assert_eq!(closed.state, "released");
        assert_eq!(closed.first_ready_at, Some(t0 + 35.0));
        assert_eq!(closed.draining_started_at, Some(t0 + 172.0));
        assert_eq!(closed.ended_at, Some(t0 + 184.0));
        approx(closed.total_wall_secs(t0 + 184.0), 184.0, 1e-9);
        approx(closed.bringup_secs, 35.0, 1e-9);
        approx(closed.cleaning_secs, 2.0, 1e-9);
        approx(closed.draining_secs, 12.0, 1e-9);
        approx(closed.teardown_secs, 14.0, 1e-9);
        approx(closed.in_lease_job_prep_secs, 7.0, 1e-9);
        approx(closed.ready_waiting_prep_secs, 8.0, 1e-9);
        approx(closed.job_prep_secs, 15.0, 1e-9);
        approx(closed.active_job_secs, 127.0, 1e-9);
        approx(closed.effective_compute_secs, 120.0, 1e-9);
        approx(closed.idle_secs, 0.0, 1e-9);
        approx(
            closed.bringup_secs
                + closed.teardown_secs
                + closed.job_prep_secs
                + closed.effective_compute_secs
                + closed.idle_secs,
            184.0,
            1e-9,
        );

        assert_eq!(closed.jobs_ran, 2);
        assert_eq!(closed.jobs_succeeded, 1);
        assert_eq!(closed.jobs_failed, 1);
        assert_eq!(closed.jobs_cancelled, 0);
        assert_eq!(closed.jobs_preempted, 0);
        assert_eq!(closed.total_spent, Some(18.40));
        assert!(!closed.spend_estimated);

        approx(closed.util_weighted_sum, 11_500.0, 1e-9);
        approx(closed.overall_util_pct.unwrap(), 11_500.0 / 184.0, 1e-9);
        approx(closed.busy_util_pct.unwrap(), 11_500.0 / 127.0, 1e-9);
        approx(closed.duty_pct.unwrap(), 100.0 * 127.0 / 184.0, 1e-9);
        assert!(closed.energy_joules > 0.0);
        assert!(closed.mean_power_watts.is_some());

        // Snapshot shows 0 active rentals and 1 historical rental with exact summary.
        let snap = ledger.snapshot(t0 + 200.0);
        assert!(snap.active_rentals.is_empty());
        assert_eq!(snap.past_rentals.len(), 1);
        approx(*snap.summary.spend_by_unit.get("CU").unwrap(), 18.40, 1e-9);
        approx(snap.summary.total_bringup_secs, 35.0, 1e-9);
        approx(snap.summary.total_job_prep_secs, 15.0, 1e-9);
        approx(snap.summary.total_teardown_secs, 14.0, 1e-9);
        approx(snap.summary.overall_util_pct.unwrap(), 11_500.0 / 184.0, 1e-9);
    }

    #[test]
    fn reconnect_same_active_gpu_does_not_duplicate_rental() {
        let t0 = 1_700_010_000.0;
        let mut ledger = RentalLedger::new();
        let reg1 = sample_reg(
            "nebius",
            "computeinstance-e00abc1234567890",
            0,
            ExternalGpuState::Provisioning,
            Some(MachineBilling {
                account: "nebius-eu".into(),
                unit: "USD".into(),
                cost_per_hour: 3.5,
                remaining_budget: Some(100.0),
                spent: Some(0.0),
            }),
        );
        let first_id = ledger.on_gpu_registered(reg1.clone(), t0).rental_id.clone();
        assert_eq!(ledger.active_rentals().len(), 1);
        assert_eq!(ledger.active_rentals()[0].machine_alias, "nebius-1");
        assert_eq!(ledger.active_rentals()[0].device_alias, "nebius-1:0");

        // Reconnect 20s later as Ready (e.g. provider process restarted with same instance).
        let mut reg2 = reg1;
        reg2.state = ExternalGpuState::Ready;
        let second_id = ledger.on_gpu_registered(reg2, t0 + 20.0).rental_id.clone();

        assert_eq!(first_id, second_id);
        assert_eq!(ledger.active_rentals().len(), 1);
        assert!(ledger.past_rentals().is_empty());
        let rec = &ledger.active_rentals()[0];
        assert_eq!(rec.machine_alias, "nebius-1");
        assert_eq!(rec.state, "ready");
        assert_eq!(rec.first_ready_at, Some(t0 + 20.0));
        approx(rec.bringup_secs, 20.0, 1e-9);

        // Second GPU ordinal on the SAME machine shares `nebius-1` as machine_alias -> `nebius-1:1`.
        let reg_ord1 = sample_reg(
            "nebius",
            "computeinstance-e00abc1234567890",
            1,
            ExternalGpuState::Ready,
            None,
        );
        let ord1 = ledger.on_gpu_registered(reg_ord1, t0 + 20.0);
        assert_eq!(ord1.machine_alias, "nebius-1");
        assert_eq!(ord1.device_alias, "nebius-1:1");
        assert_eq!(ledger.active_rentals().len(), 2);
    }

    #[test]
    fn persistence_round_trip_preserves_active_and_past_rentals() {
        let scratch = ScratchDir::new("persist");
        let path = RentalLedger::path(&scratch.0);

        // Missing file loads cleanly as empty ledger.
        let empty = RentalLedger::load_from(&path).unwrap();
        assert!(empty.active_rentals().is_empty());
        assert!(empty.past_rentals().is_empty());

        let t0 = 1_700_020_000.0;
        let mut ledger = RentalLedger::new();

        // Rental 1: closed historical rental.
        let reg1 = sample_reg(
            "vast",
            "offer-4829103",
            0,
            ExternalGpuState::Ready,
            Some(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.2,
                remaining_budget: Some(50.0),
                spent: Some(0.0),
            }),
        );
        let id1 = reg1.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg1, t0);
        ledger.on_job_admitted(&id1, t0);
        ledger.on_gpu_telemetry(&id1, Some(90), Some(300.0), Some(0.10), 1, false, t0 + 300.0);
        ledger.on_job_finished(&id1, RentalJobOutcome::Preempted, 300.0, 5.0, t0 + 300.0);
        ledger.on_gpu_unregistered(&id1, Some(0.12), t0 + 310.0);

        // Rental 2: still active across daemon restart.
        let reg2 = sample_reg(
            "colab",
            "gpu-g4-s-active123",
            0,
            ExternalGpuState::Provisioning,
            Some(MachineBilling {
                account: "acc_primary".into(),
                unit: "CU".into(),
                cost_per_hour: 12.0,
                remaining_budget: Some(90.0),
                spent: Some(0.5),
            }),
        );
        let id2 = reg2.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg2, t0 + 400.0);
        ledger.on_gpu_state_changed(&id2, ExternalGpuState::Ready, t0 + 430.0);
        ledger.on_job_admitted(&id2, t0 + 430.0);
        ledger.on_job_finished(&id2, RentalJobOutcome::Cancelled, 10.0, 2.0, t0 + 440.0);

        ledger.save_to(&path).unwrap();
        let loaded = RentalLedger::load_from(&path).unwrap();
        assert_eq!(loaded, ledger);
        assert_eq!(loaded.active_rentals().len(), 1);
        assert_eq!(loaded.past_rentals().len(), 1);
        assert_eq!(loaded.past_rentals()[0].jobs_preempted, 1);
        assert_eq!(loaded.past_rentals()[0].jobs_failed, 1);
        assert_eq!(loaded.active_rentals()[0].jobs_cancelled, 1);
        assert_eq!(loaded.active_rentals()[0].jobs_failed, 0);
        approx(loaded.active_rentals()[0].bringup_secs, 30.0, 1e-9);
    }

    #[test]
    fn history_pruning_retains_newest_records_at_cap() {
        let mut ledger = RentalLedger::with_max_history(3);
        let t0 = 1_700_030_000.0;
        for i in 0..5u64 {
            let reg = sample_reg(
                "vast",
                &format!("inst-{i}"),
                0,
                ExternalGpuState::Ready,
                None,
            );
            let wire_id = reg.wire_gpu_id.clone();
            let start = t0 + (i as f64) * 100.0;
            ledger.on_gpu_registered(reg, start);
            ledger.on_gpu_unregistered(&wire_id, Some(i as f64), start + 50.0);
        }
        assert_eq!(ledger.past_rentals().len(), 3);
        let snap = ledger.snapshot(t0 + 1000.0);
        let ids: Vec<&str> = snap
            .past_rentals
            .iter()
            .map(|r| r.raw_instance_id.as_str())
            .collect();
        // Newest first: inst-4, inst-3, inst-2.
        assert_eq!(ids, vec!["inst-4", "inst-3", "inst-2"]);
    }

    #[test]
    fn graceful_drain_during_running_job_and_post_unregister_preemption_do_not_corrupt_totals() {
        let t0 = 1_700_040_000.0;
        let mut ledger = RentalLedger::new();

        // Case 1: graceful drain entered while job is still running for 30s, then 10s actual drain teardown.
        let reg1 = sample_reg("nebius", "graceful-1", 0, ExternalGpuState::Ready, None);
        let id1 = reg1.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg1, t0);
        ledger.on_job_admitted(&id1, t0);
        ledger.on_gpu_state_changed(&id1, ExternalGpuState::Draining, t0 + 10.0);
        // Job finishes 30s after Draining began (40s total grant, 2s prep).
        ledger.on_job_finished(&id1, RentalJobOutcome::Yielded, 40.0, 2.0, t0 + 40.0);
        // 10s of empty draining teardown before unregister.
        let closed1 = ledger.on_gpu_unregistered(&id1, None, t0 + 50.0).unwrap();
        approx(closed1.teardown_secs, 10.0, 1e-9);
        approx(closed1.effective_compute_secs, 38.0, 1e-9);
        approx(closed1.job_prep_secs, 2.0, 1e-9);
        assert_eq!(closed1.jobs_succeeded, 1);
        approx(
            closed1.teardown_secs + closed1.effective_compute_secs + closed1.job_prep_secs,
            50.0,
            1e-9,
        );

        // Case 2: abrupt spot preemption unregisters GPU 2s before the job finishes as Preempted.
        let reg2 = sample_reg("colab", "spot-loss-1", 0, ExternalGpuState::Ready, None);
        let id2 = reg2.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg2, t0 + 100.0);
        ledger.on_job_admitted(&id2, t0 + 100.0);
        ledger.on_gpu_unregistered(&id2, Some(1.5), t0 + 160.0);
        assert!(ledger.on_job_finished(&id2, RentalJobOutcome::Preempted, 60.0, 3.0, t0 + 162.0));
        let rec2 = ledger
            .past_rentals()
            .iter()
            .find(|r| r.wire_gpu_id == id2)
            .unwrap();
        assert_eq!(rec2.jobs_ran, 1);
        assert_eq!(rec2.jobs_failed, 1);
        assert_eq!(rec2.jobs_preempted, 1);
        approx(rec2.active_job_secs, 60.0, 1e-9);
        approx(rec2.job_prep_secs, 3.0, 1e-9);
        approx(rec2.effective_compute_secs, 57.0, 1e-9);
    }
}
