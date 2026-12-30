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

/// Sibling crash-recovery backup filename maintained alongside [`RENTALS_FILE`].
pub const RENTALS_BACKUP_FILE: &str = "rentals.json.bak";

/// Persisted JSON schema version for [`RentalLedger`].
pub const RENTALS_SCHEMA_VERSION: u32 = 1;

/// Legacy default historical retention cap from v1 files before unbounded retention.
/// Kept so existing `rentals.json` files containing `"max_history": 500` upgrade cleanly to
/// unbounded (`None`) on load.
pub const DEFAULT_MAX_HISTORY: usize = 500;

/// Canonical key in [`RentalLedger::local_totals`] for the primary local GPU.
pub const LOCAL_GPU_COUNTER_KEY: &str = "local:0";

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_uid: Option<u32>,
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
            owner_agent_id: reg.owner_agent_id.clone(),
            owner_uid: None,
        }
    }
}

/// Persistent lifetime job counters for an owned local GPU (persisted in `state_dir/rentals.json`
/// so totals survive reboots and in-memory `finished_kept` eviction).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalGpuCounters {
    pub jobs_ran: u64,
    pub jobs_succeeded: u64,
    pub jobs_failed: u64,
    pub jobs_cancelled: u64,
    pub active_job_secs: f64,
    pub seeded_from_history: bool,
}

impl LocalGpuCounters {
    /// Records one completed local GPU job outcome and GPU duration.
    pub fn record(&mut self, outcome: RentalJobOutcome, gpu_secs: f64) {
        self.jobs_ran = self.jobs_ran.saturating_add(1);
        match outcome {
            RentalJobOutcome::Done | RentalJobOutcome::Yielded => {
                self.jobs_succeeded = self.jobs_succeeded.saturating_add(1);
            }
            RentalJobOutcome::Failed | RentalJobOutcome::Killed | RentalJobOutcome::Preempted => {
                self.jobs_failed = self.jobs_failed.saturating_add(1);
            }
            RentalJobOutcome::Cancelled => {
                self.jobs_cancelled = self.jobs_cancelled.saturating_add(1);
            }
        }
        self.active_job_secs += sanitize_nonneg(gpu_secs);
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_uid: Option<u32>,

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
    /// Optional retention cap for closed historical rentals. `None` (default) means permanent,
    /// unbounded retention (older rentals are never dropped).
    #[serde(
        default,
        deserialize_with = "deserialize_max_history",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_history: Option<usize>,
    pub next_rental_seq: u64,
    /// Per-provider sequential machine alias counters (`"colab" -> 1`, `"nebius" -> 2`, ...).
    pub provider_alias_counters: BTreeMap<String, u64>,
    /// Persistent lifetime job counters for owned local GPUs (canonical key `"local:0"`).
    #[serde(default)]
    pub local_totals: BTreeMap<String, LocalGpuCounters>,
    pub active: Vec<RentalRecord>,
    pub history: Vec<RentalRecord>,
}

fn deserialize_max_history<'de, D>(deserializer: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<usize>::deserialize(deserializer)?;
    Ok(match raw {
        None | Some(0) | Some(DEFAULT_MAX_HISTORY) => None,
        Some(cap) => Some(cap),
    })
}

impl Default for RentalLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl RentalLedger {
    /// Creates an empty permanent ledger with unbounded historical retention (`max_history: None`).
    pub fn new() -> Self {
        Self::with_max_history(None)
    }

    /// Creates an empty ledger with an optional historical retention bound (`None` = unbounded).
    pub fn with_max_history(max_history: Option<usize>) -> Self {
        Self {
            version: RENTALS_SCHEMA_VERSION,
            max_history: max_history.map(|n| n.max(1)),
            next_rental_seq: 0,
            provider_alias_counters: BTreeMap::new(),
            local_totals: BTreeMap::new(),
            active: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Canonical ledger path inside `state_dir`.
    pub fn path(state_dir: &Path) -> PathBuf {
        state_dir.join(RENTALS_FILE)
    }

    /// Sibling crash-recovery backup path (`<path>.bak`, e.g. `state_dir/rentals.json.bak`).
    pub fn backup_path(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".bak");
        PathBuf::from(os)
    }

    /// Loads a ledger from `path`.
    /// - If `path` is absent (`ENOENT`) and its sibling `.bak` exists, recovers automatically from
    ///   the backup (logging to stderr).
    /// - If neither exists, returns an empty unbounded ledger.
    /// - If `path` (or the fallback `.bak`) exists and is unreadable, corrupt, or unsupported,
    ///   returns `Err` so permanent rental history is never silently wiped.
    pub fn load_from(path: &Path) -> Result<Self, String> {
        match saved_file::read(path).decode(path, decode_ledger) {
            Optional::Present(ledger) => Ok(ledger),
            Optional::Absent => {
                let bak = Self::backup_path(path);
                match saved_file::read(&bak).decode(&bak, decode_ledger) {
                    Optional::Present(ledger) => {
                        eprintln!(
                            "gpu-switch: {} missing; recovered permanent rental ledger from {}",
                            path.display(),
                            bak.display()
                        );
                        Ok(ledger)
                    }
                    Optional::Absent => Ok(Self::new()),
                    Optional::Failed(err) => Err(err),
                }
            }
            Optional::Failed(err) => Err(err),
        }
    }

    /// Atomically persists this ledger to `path` via write + `fsync` + rename.
    /// Before replacing an existing `path`, atomically refreshes the sibling backup
    /// (`rentals.json.bak`) with the prior on-disk file so a crash never loses history.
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

        // Refresh sibling backup atomically if `path` already exists on disk.
        match std::fs::read(path) {
            Ok(prev_bytes) => {
                let bak_path = Self::backup_path(path);
                let bak_seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let bak_tmp = dir.join(format!(
                    ".{RENTALS_BACKUP_FILE}.{}.{bak_seq}.tmp",
                    std::process::id()
                ));
                let bak_res = (|| -> std::io::Result<()> {
                    let mut bak_file = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&bak_tmp)?;
                    bak_file.write_all(&prev_bytes)?;
                    bak_file.sync_all()?;
                    drop(bak_file);
                    std::fs::rename(&bak_tmp, &bak_path)?;
                    Ok(())
                })();
                if let Err(e) = bak_res {
                    let _ = std::fs::remove_file(&bak_tmp);
                    let _ = std::fs::remove_file(&tmp);
                    return Err(format!(
                        "updating rental ledger backup {}: {e}",
                        bak_path.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!(
                    "reading existing {} before backup: {e}",
                    path.display()
                ));
            }
        }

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

    /// Increments the persistent lifetime counters for the primary local GPU (`"local:0"`).
    pub fn on_local_job_finished(&mut self, outcome: RentalJobOutcome, gpu_secs: f64) {
        self.local_totals
            .entry(LOCAL_GPU_COUNTER_KEY.to_string())
            .or_default()
            .record(outcome, gpu_secs);
    }

    /// Returns the persistent lifetime job counters for the primary local GPU (`"local:0"`).
    pub fn local_counters(&self) -> LocalGpuCounters {
        self.local_totals
            .get(LOCAL_GPU_COUNTER_KEY)
            .cloned()
            .unwrap_or_default()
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
            if let Some(owner) = reg.owner_agent_id.filter(|s| !s.trim().is_empty()) {
                rec.owner_agent_id = Some(owner.trim().to_string());
            }
            if let Some(uid) = reg.owner_uid {
                rec.owner_uid = Some(uid);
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
            owner_agent_id: reg
                .owner_agent_id
                .and_then(|s| {
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }),
            owner_uid: reg.owner_uid,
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
            let next = match (rec.total_spent, rec.spend_estimated) {
                (Some(prev), false) => prev.max(spent),
                _ => spent,
            };
            rec.total_spent = Some(next);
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
            None => match self
                .history
                .iter_mut()
                .filter(|r| {
                    r.wire_gpu_id == wire_gpu_id
                        && r.ended_at
                            .is_some_and(|end| (now_ts - end).abs() <= 120.0)
                })
                .max_by(|a, b| {
                    a.ended_at
                        .unwrap_or(a.rented_at)
                        .total_cmp(&b.ended_at.unwrap_or(b.rented_at))
                        .then_with(|| a.rented_at.total_cmp(&b.rented_at))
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
            let next = match (rec.total_spent, rec.spend_estimated) {
                (Some(prev), false) => prev.max(spent),
                _ => spent,
            };
            rec.total_spent = Some(next);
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

    /// Attaches post-release provider teardown time (additive) or settled final spend to an
    /// active or already-closed rental (lookup by `rental_id` or `wire_gpu_id`, preferring
    /// active then the most recently ended closed rental).
    pub fn record_provider_teardown(
        &mut self,
        id_or_wire_gpu_id: &str,
        extra_teardown_secs: f64,
        final_spent: Option<f64>,
    ) -> bool {
        self.record_provider_teardown_authorized(
            id_or_wire_gpu_id,
            0,
            extra_teardown_secs,
            final_spent,
        )
        .unwrap_or(false)
    }

    /// Authorized variant of [`Self::record_provider_teardown`]: enforces fail-closed that
    /// non-root `peer_uid` matches `rec.owner_uid` before mutating an active or closed rental.
    pub fn record_provider_teardown_authorized(
        &mut self,
        id_or_wire_gpu_id: &str,
        peer_uid: u32,
        extra_teardown_secs: f64,
        final_spent: Option<f64>,
    ) -> Result<bool, String> {
        self.apply_provider_teardown_authorized(
            id_or_wire_gpu_id,
            peer_uid,
            Some(extra_teardown_secs),
            final_spent,
            false,
        )
    }

    /// Idempotent reconciliation variant used by `ProviderCmd::ReconcileRental`: enforces
    /// fail-closed that non-root `peer_uid` matches `rec.owner_uid`, applies
    /// `extra_teardown_secs` as cumulative post-release teardown via `max` (safe to retry
    /// without double-counting), and updates `total_spent` when `final_spent` is supplied.
    pub fn reconcile_provider_teardown_authorized(
        &mut self,
        id_or_wire_gpu_id: &str,
        peer_uid: u32,
        extra_teardown_secs: Option<f64>,
        final_spent: Option<f64>,
    ) -> Result<bool, String> {
        self.apply_provider_teardown_authorized(
            id_or_wire_gpu_id,
            peer_uid,
            extra_teardown_secs,
            final_spent,
            true,
        )
    }

    fn find_reconcile_target_mut(&mut self, id_or_wire_gpu_id: &str) -> Option<&mut RentalRecord> {
        if let Some(rec) = self
            .active
            .iter_mut()
            .rev()
            .find(|r| r.rental_id == id_or_wire_gpu_id || r.wire_gpu_id == id_or_wire_gpu_id)
        {
            return Some(rec);
        }
        self.history
            .iter_mut()
            .filter(|r| r.rental_id == id_or_wire_gpu_id || r.wire_gpu_id == id_or_wire_gpu_id)
            .max_by(|a, b| {
                a.ended_at
                    .unwrap_or(a.rented_at)
                    .total_cmp(&b.ended_at.unwrap_or(b.rented_at))
                    .then_with(|| a.rented_at.total_cmp(&b.rented_at))
            })
    }

    fn apply_provider_teardown_authorized(
        &mut self,
        id_or_wire_gpu_id: &str,
        peer_uid: u32,
        extra_teardown_secs: Option<f64>,
        final_spent: Option<f64>,
        idempotent_teardown: bool,
    ) -> Result<bool, String> {
        let Some(rec) = self.find_reconcile_target_mut(id_or_wire_gpu_id) else {
            return Ok(false);
        };
        if peer_uid != 0 && rec.owner_uid != Some(peer_uid) {
            return Err(match rec.owner_uid {
                Some(owner) => format!(
                    "rental {:?} belongs to uid {owner} and cannot be reconciled by uid {peer_uid}",
                    rec.rental_id
                ),
                None => format!(
                    "rental {:?} has no recorded owner_uid and cannot be reconciled by non-root uid {peer_uid}",
                    rec.rental_id
                ),
            });
        }
        if let Some(extra) = extra_teardown_secs.map(sanitize_nonneg) {
            if idempotent_teardown {
                rec.provider_teardown_secs = rec.provider_teardown_secs.max(extra);
            } else {
                rec.provider_teardown_secs += extra;
            }
        }
        if let Some(spent) = final_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            rec.total_spent = Some(spent);
            rec.spend_estimated = false;
        }
        let ref_ts = rec.ended_at.unwrap_or(rec.last_tick_at);
        rec.refresh_derived(ref_ts);
        Ok(true)
    }

    /// Records a historical (already-ended) GPU rental directly into permanent history.
    ///
    /// Validates required identity and timestamp fields, normalizes `gpu_class` and default
    /// aliases/`rental_id`, forces closed terminal state fields, refreshes derived metrics, and
    /// deduplicates by `rental_id` without ever pruning history.
    pub fn record_historical(
        &mut self,
        mut rec: RentalRecord,
        overwrite: bool,
    ) -> Result<RentalRecord, String> {
        rec.provider = rec.provider.trim().to_string();
        rec.raw_instance_id = rec.raw_instance_id.trim().to_string();
        rec.gpu_name = rec.gpu_name.trim().to_string();
        rec.rental_id = rec.rental_id.trim().to_string();
        rec.machine_alias = rec.machine_alias.trim().to_string();
        rec.device_alias = rec.device_alias.trim().to_string();
        rec.wire_gpu_id = rec.wire_gpu_id.trim().to_string();
        rec.account = rec.account.and_then(|s| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        });
        rec.owner_agent_id = rec.owner_agent_id.and_then(|s| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        });
        rec.note = rec.note.and_then(|s| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        });

        if rec.provider.is_empty() {
            return Err("historical rental requires a non-empty provider".into());
        }
        if rec.raw_instance_id.is_empty() {
            return Err("historical rental requires a non-empty raw_instance_id".into());
        }
        if rec.gpu_name.is_empty() {
            return Err("historical rental requires a non-empty gpu_name".into());
        }
        if !rec.rented_at.is_finite() || rec.rented_at <= 0.0 {
            return Err("historical rental requires finite rented_at > 0".into());
        }
        let end_ts = rec
            .ended_at
            .ok_or_else(|| "historical rental requires ended_at".to_string())?;
        if !end_ts.is_finite() || end_ts < rec.rented_at {
            return Err(format!(
                "historical rental ended_at ({end_ts}) must be finite and >= rented_at ({})",
                rec.rented_at
            ));
        }

        if rec.rental_id.is_empty() {
            let sec = rec.rented_at.max(0.0).floor() as u64;
            rec.rental_id = format!(
                "{}:{}:{}@{sec}",
                provider_alias_slug(&rec.provider),
                sanitize_id_segment(&rec.raw_instance_id),
                rec.device_ordinal
            );
        }

        if self.active.iter().any(|r| r.rental_id == rec.rental_id) {
            return Err(format!(
                "rental {:?} is currently active and cannot be recorded as historical",
                rec.rental_id
            ));
        }

        let existing_idx = self
            .history
            .iter()
            .position(|r| r.rental_id == rec.rental_id);
        if existing_idx.is_some() && !overwrite {
            return Err(format!(
                "historical rental {:?} already exists; pass --overwrite to replace it",
                rec.rental_id
            ));
        }

        let normalized_class = normalize_gpu_class(&rec.gpu_class);
        rec.gpu_class = if !normalized_class.is_empty() && normalized_class != "unknown" {
            normalized_class
        } else {
            infer_gpu_class(&rec.gpu_name).unwrap_or_else(|| "unknown".into())
        };

        if rec.machine_alias.is_empty() {
            let reused = existing_idx
                .and_then(|idx| {
                    let existing = self.history[idx].machine_alias.trim();
                    (!existing.is_empty()).then(|| existing.to_string())
                })
                .or_else(|| {
                    self.active
                        .iter()
                        .chain(self.history.iter())
                        .find(|r| {
                            r.provider == rec.provider
                                && r.raw_instance_id == rec.raw_instance_id
                                && !r.machine_alias.trim().is_empty()
                        })
                        .map(|r| r.machine_alias.clone())
                });
            rec.machine_alias = match reused {
                Some(alias) => alias,
                None => self.resolve_machine_alias(&rec.provider, &rec.raw_instance_id, None),
            };
        }
        if rec.device_alias.is_empty() {
            rec.device_alias = format!("{}:{}", rec.machine_alias, rec.device_ordinal);
        }
        if let Some(unit) = rec.billing_unit.take() {
            let trimmed = unit.trim();
            if !trimmed.is_empty() {
                rec.billing_unit = Some(normalize_billing_unit(Some(trimmed)));
            }
        }

        // Preserve summary-level fields supplied by callers that omit internal sub-buckets.
        rec.bringup_secs = sanitize_nonneg(rec.bringup_secs);
        rec.teardown_secs = sanitize_nonneg(rec.teardown_secs);
        rec.cleaning_secs = sanitize_nonneg(rec.cleaning_secs);
        rec.draining_secs = sanitize_nonneg(rec.draining_secs);
        rec.provider_teardown_secs = sanitize_nonneg(rec.provider_teardown_secs);
        rec.job_prep_secs = sanitize_nonneg(rec.job_prep_secs);
        rec.in_lease_job_prep_secs = sanitize_nonneg(rec.in_lease_job_prep_secs);
        rec.ready_waiting_prep_secs = sanitize_nonneg(rec.ready_waiting_prep_secs);
        rec.active_job_secs = sanitize_nonneg(rec.active_job_secs);
        rec.effective_compute_secs = sanitize_nonneg(rec.effective_compute_secs);
        rec.idle_secs = sanitize_nonneg(rec.idle_secs);
        rec.unhealthy_secs = sanitize_nonneg(rec.unhealthy_secs);

        if rec.job_prep_secs > 0.0
            && rec.in_lease_job_prep_secs == 0.0
            && rec.ready_waiting_prep_secs == 0.0
        {
            rec.in_lease_job_prep_secs = rec.job_prep_secs;
        }
        if rec.teardown_secs > 0.0
            && rec.cleaning_secs == 0.0
            && rec.draining_secs == 0.0
            && rec.provider_teardown_secs == 0.0
        {
            rec.provider_teardown_secs = rec.teardown_secs;
        }
        if rec.effective_compute_secs == 0.0 && rec.active_job_secs > 0.0 {
            rec.effective_compute_secs = (rec.active_job_secs - rec.in_lease_job_prep_secs).max(0.0);
        }
        if rec.jobs_ran == 0
            && (rec.jobs_succeeded > 0 || rec.jobs_failed > 0 || rec.jobs_cancelled > 0)
        {
            rec.jobs_ran = rec
                .jobs_succeeded
                .saturating_add(rec.jobs_failed)
                .saturating_add(rec.jobs_cancelled);
        }
        let wall = rec.total_wall_secs(end_ts);
        if rec.util_sampled_secs <= 0.0 {
            if let Some(u) = rec.overall_util_pct.filter(|v| v.is_finite() && *v >= 0.0) {
                if wall > 0.0 {
                    rec.util_sampled_secs = wall;
                    rec.util_weighted_sum = u.clamp(0.0, 100.0) * wall;
                }
            }
        }
        if rec.busy_util_sampled_secs <= 0.0 {
            if let Some(bu) = rec.busy_util_pct.filter(|v| v.is_finite() && *v >= 0.0) {
                let busy_secs = if rec.active_job_secs > 0.0 {
                    rec.active_job_secs
                } else {
                    wall
                };
                if busy_secs > 0.0 {
                    rec.busy_util_sampled_secs = busy_secs;
                    rec.busy_util_weighted_sum = bu.clamp(0.0, 100.0) * busy_secs;
                }
            }
        }
        if rec.power_sampled_secs <= 0.0 && rec.last_power_watts.is_none() {
            if let Some(w) = rec.mean_power_watts.filter(|v| v.is_finite() && *v >= 0.0) {
                rec.last_power_watts = Some(w);
            }
        }

        rec.state = "released".into();
        rec.active_jobs = 0;
        rec.current_busy_since = None;
        rec.has_preparing_waiter = false;
        rec.ended_at = Some(end_ts);
        rec.last_tick_at = end_ts;
        if rec.total_spent.is_none() {
            if let Some((est, is_est)) = rec.effective_spent(end_ts) {
                rec.total_spent = Some(est);
                rec.spend_estimated = is_est;
            }
        }
        rec.refresh_derived(end_ts);

        if let Some(idx) = existing_idx {
            self.history[idx] = rec.clone();
        } else {
            self.history.push(rec.clone());
        }
        Ok(rec)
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
        let Some(cap) = self.max_history.filter(|&n| n > 0) else {
            return;
        };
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
    let prev_unit = rec.billing_unit.clone();
    if !b.account.trim().is_empty() {
        rec.account = Some(b.account.trim().to_string());
    }
    let next_unit = if !b.unit.trim().is_empty() {
        let u = normalize_billing_unit(Some(&b.unit));
        rec.billing_unit = Some(u.clone());
        Some(u)
    } else {
        rec.billing_unit.clone()
    };
    if b.cost_per_hour.is_finite() && b.cost_per_hour >= 0.0 {
        rec.cost_per_hour = Some(b.cost_per_hour);
    }
    if let Some(spent) = b.spent.filter(|v| v.is_finite() && *v >= 0.0) {
        let same_unit = match (&prev_unit, &next_unit) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => true,
        };
        let next = match (rec.total_spent, rec.spend_estimated, same_unit) {
            (Some(prev), false, true) => prev.max(spent),
            _ => spent,
        };
        rec.total_spent = Some(next);
        rec.spend_estimated = false;
    }
}

pub(crate) fn normalize_billing_unit(raw: Option<&str>) -> String {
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
            owner_agent_id: None,
            owner_uid: None,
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
        let mut ledger = RentalLedger::with_max_history(Some(3));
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
    fn default_ledger_is_unbounded_and_retains_over_600_past_rentals() {
        let scratch = ScratchDir::new("unbounded");
        let path = RentalLedger::path(&scratch.0);
        let mut ledger = RentalLedger::new();
        assert_eq!(ledger.max_history, None);

        let t0 = 1_700_050_000.0;
        for i in 0..625u64 {
            let reg = sample_reg(
                "vast",
                &format!("perm-{i}"),
                0,
                ExternalGpuState::Ready,
                None,
            );
            let wire_id = reg.wire_gpu_id.clone();
            let start = t0 + (i as f64) * 10.0;
            ledger.on_gpu_registered(reg, start);
            ledger.on_gpu_unregistered(&wire_id, Some(0.25), start + 5.0);
        }
        assert_eq!(ledger.past_rentals().len(), 625);
        ledger.save_to(&path).unwrap();
        let reloaded = RentalLedger::load_from(&path).unwrap();
        assert_eq!(reloaded.max_history, None);
        assert_eq!(reloaded.past_rentals().len(), 625);
        assert_eq!(reloaded.past_rentals()[0].raw_instance_id, "perm-0");
        assert_eq!(reloaded.past_rentals()[624].raw_instance_id, "perm-624");
    }

    #[test]
    fn legacy_max_history_500_upgrades_to_unbounded_on_load() {
        let scratch = ScratchDir::new("legacy-max-history");
        let path = RentalLedger::path(&scratch.0);
        let legacy_json = serde_json::json!({
            "version": 1,
            "max_history": 500,
            "next_rental_seq": 1,
            "provider_alias_counters": {},
            "active": [],
            "history": []
        });
        std::fs::write(&path, serde_json::to_vec_pretty(&legacy_json).unwrap()).unwrap();

        let mut loaded = RentalLedger::load_from(&path).unwrap();
        assert_eq!(loaded.max_history, None);

        // Also check 0 and null upgrade to None while explicit non-default cap (e.g. 7) stays Some(7).
        let zero_ledger: RentalLedger =
            serde_json::from_str(r#"{"version":1,"max_history":0}"#).unwrap();
        assert_eq!(zero_ledger.max_history, None);
        let null_ledger: RentalLedger =
            serde_json::from_str(r#"{"version":1,"max_history":null}"#).unwrap();
        assert_eq!(null_ledger.max_history, None);
        let capped_ledger: RentalLedger =
            serde_json::from_str(r#"{"version":1,"max_history":7}"#).unwrap();
        assert_eq!(capped_ledger.max_history, Some(7));

        let t0 = 1_700_060_000.0;
        for i in 0..550u64 {
            let reg = sample_reg(
                "colab",
                &format!("legacy-{i}"),
                0,
                ExternalGpuState::Ready,
                None,
            );
            let wire_id = reg.wire_gpu_id.clone();
            let start = t0 + (i as f64) * 10.0;
            loaded.on_gpu_registered(reg, start);
            loaded.on_gpu_unregistered(&wire_id, Some(1.0), start + 5.0);
        }
        assert_eq!(loaded.past_rentals().len(), 550);
    }

    #[test]
    fn owner_agent_id_is_populated_and_preserved_across_reconnects() {
        let t0 = 1_700_065_000.0;
        let mut ledger = RentalLedger::new();
        let mut reg = sample_reg("nebius", "owner-inst-1", 0, ExternalGpuState::Ready, None);
        reg.owner_agent_id = Some("T3-owner-thread-123".into());
        ledger.on_gpu_registered(reg.clone(), t0);
        assert_eq!(
            ledger.active_rentals()[0].owner_agent_id.as_deref(),
            Some("T3-owner-thread-123")
        );

        // Reconnect without owner_agent_id preserves the existing owner.
        let mut reconnect = reg.clone();
        reconnect.owner_agent_id = None;
        ledger.on_gpu_registered(reconnect, t0 + 10.0);
        assert_eq!(
            ledger.active_rentals()[0].owner_agent_id.as_deref(),
            Some("T3-owner-thread-123")
        );

        // Reconnect with a new owner_agent_id updates it cleanly.
        let mut transfer = reg;
        transfer.owner_agent_id = Some("T3-new-owner-456".into());
        ledger.on_gpu_registered(transfer, t0 + 20.0);
        assert_eq!(
            ledger.active_rentals()[0].owner_agent_id.as_deref(),
            Some("T3-new-owner-456")
        );
    }

    #[test]
    fn backup_created_on_save_recovered_when_primary_missing_and_corrupt_primary_errors() {
        let scratch = ScratchDir::new("backup-recovery");
        let path = RentalLedger::path(&scratch.0);
        let bak_path = RentalLedger::backup_path(&path);

        let t0 = 1_700_070_000.0;
        let mut ledger = RentalLedger::new();
        let reg1 = sample_reg("vast", "bak-inst-1", 0, ExternalGpuState::Ready, None);
        let wire1 = reg1.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg1, t0);
        ledger.on_gpu_unregistered(&wire1, Some(1.5), t0 + 30.0);
        ledger.save_to(&path).unwrap();
        assert!(path.exists());
        assert!(!bak_path.exists(), "no prior file existed on very first save");

        let v1_snapshot = ledger.clone();

        // Second save creates/refreshes `.bak` with v1 before updating primary to v2.
        let reg2 = sample_reg("colab", "bak-inst-2", 0, ExternalGpuState::Ready, None);
        let wire2 = reg2.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg2, t0 + 100.0);
        ledger.on_gpu_unregistered(&wire2, Some(2.5), t0 + 160.0);
        ledger.save_to(&path).unwrap();
        assert!(bak_path.exists(), "second save must write sibling .bak");

        // Primary has v2 (2 past rentals); backup has v1 (1 past rental).
        let loaded_primary = RentalLedger::load_from(&path).unwrap();
        assert_eq!(loaded_primary.past_rentals().len(), 2);
        let loaded_bak = RentalLedger::load_from(&bak_path).unwrap();
        assert_eq!(loaded_bak, v1_snapshot);

        // If primary is removed (ENOENT), load_from recovers automatically from `.bak`.
        std::fs::remove_file(&path).unwrap();
        let recovered = RentalLedger::load_from(&path).unwrap();
        assert_eq!(recovered, v1_snapshot);

        // If primary exists and is corrupt, load_from MUST return Err (never silently wipe).
        std::fs::write(&path, b"{not valid json").unwrap();
        let err = RentalLedger::load_from(&path).unwrap_err();
        assert!(err.contains("rentals.json"), "unexpected err: {err}");
    }

    #[test]
    fn local_totals_increment_and_persist_across_round_trip() {
        let scratch = ScratchDir::new("local-totals");
        let path = RentalLedger::path(&scratch.0);
        let mut ledger = RentalLedger::new();
        assert_eq!(ledger.local_counters(), LocalGpuCounters::default());

        ledger.on_local_job_finished(RentalJobOutcome::Done, 120.5);
        ledger.on_local_job_finished(RentalJobOutcome::Yielded, 30.0);
        ledger.on_local_job_finished(RentalJobOutcome::Failed, 15.0);
        ledger.on_local_job_finished(RentalJobOutcome::Killed, 5.0);
        ledger.on_local_job_finished(RentalJobOutcome::Preempted, 10.0);
        ledger.on_local_job_finished(RentalJobOutcome::Cancelled, 2.5);
        ledger
            .local_totals
            .get_mut(LOCAL_GPU_COUNTER_KEY)
            .unwrap()
            .seeded_from_history = true;

        let c = ledger.local_counters();
        assert_eq!(c.jobs_ran, 6);
        assert_eq!(c.jobs_succeeded, 2);
        assert_eq!(c.jobs_failed, 3);
        assert_eq!(c.jobs_cancelled, 1);
        approx(c.active_job_secs, 183.0, 1e-9);
        assert!(c.seeded_from_history);

        ledger.save_to(&path).unwrap();
        let reloaded = RentalLedger::load_from(&path).unwrap();
        assert_eq!(reloaded.local_counters(), c);
    }

    #[test]
    fn record_historical_validates_deduplicates_and_overwrites_without_pruning() {
        let mut ledger = RentalLedger::with_max_history(Some(1));
        let t0 = 1_700_080_000.0;

        // Invalid records fail cleanly.
        assert!(ledger
            .record_historical(RentalRecord::default(), false)
            .is_err());
        assert!(ledger
            .record_historical(
                RentalRecord {
                    provider: "vast".into(),
                    raw_instance_id: "h-1".into(),
                    gpu_name: "NVIDIA RTX 4090".into(),
                    rented_at: t0,
                    ended_at: Some(t0 - 1.0),
                    ..Default::default()
                },
                false
            )
            .is_err());

        // Valid minimal record fills defaults, forces released state, and derives metrics.
        let rec1 = RentalRecord {
            provider: "colab".into(),
            raw_instance_id: "hist-uid-1".into(),
            gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            rented_at: t0,
            ended_at: Some(t0 + 3600.0),
            state: "ready".into(),
            active_jobs: 2,
            billing_unit: Some("CU".into()),
            cost_per_hour: Some(10.0),
            total_spent: Some(10.0),
            jobs_succeeded: 3,
            jobs_failed: 1,
            bringup_secs: 40.0,
            job_prep_secs: 20.0,
            teardown_secs: 15.0,
            active_job_secs: 3000.0,
            overall_util_pct: Some(80.0),
            owner_agent_id: Some("T3-backfill-owner".into()),
            ..Default::default()
        };
        let saved1 = ledger.record_historical(rec1.clone(), false).unwrap();
        assert_eq!(saved1.state, "released");
        assert_eq!(saved1.active_jobs, 0);
        assert_eq!(saved1.gpu_class, "rtx_pro_6000");
        assert_eq!(saved1.machine_alias, "colab-1");
        assert_eq!(saved1.device_alias, "colab-1:0");
        assert!(!saved1.rental_id.is_empty());
        assert_eq!(saved1.jobs_ran, 4);
        approx(saved1.job_prep_secs, 20.0, 1e-9);
        approx(saved1.teardown_secs, 15.0, 1e-9);
        approx(saved1.overall_util_pct.unwrap(), 80.0, 1e-9);
        assert_eq!(saved1.owner_agent_id.as_deref(), Some("T3-backfill-owner"));

        // Duplicate without overwrite fails and explains --overwrite.
        let dup_err = ledger.record_historical(rec1.clone(), false).unwrap_err();
        assert!(dup_err.contains("--overwrite"), "err: {dup_err}");

        // Overwrite replaces in place cleanly.
        let mut updated = rec1;
        updated.total_spent = Some(12.5);
        updated.note = Some("corrected invoice".into());
        let saved_updated = ledger.record_historical(updated, true).unwrap();
        assert_eq!(saved_updated.rental_id, saved1.rental_id);
        assert_eq!(saved_updated.machine_alias, "colab-1");
        assert_eq!(saved_updated.total_spent, Some(12.5));
        assert_eq!(saved_updated.note.as_deref(), Some("corrected invoice"));
        assert_eq!(ledger.past_rentals().len(), 1);

        // Second historical rental is never pruned even though max_history = Some(1).
        let rec2 = RentalRecord {
            provider: "nebius".into(),
            raw_instance_id: "hist-uid-2".into(),
            gpu_name: "NVIDIA H100 80GB HBM3".into(),
            rented_at: t0 + 7200.0,
            ended_at: Some(t0 + 10800.0),
            total_spent: Some(2.80),
            ..Default::default()
        };
        let saved2 = ledger.record_historical(rec2, false).unwrap();
        assert_eq!(saved2.gpu_class, "h100");
        assert_eq!(ledger.past_rentals().len(), 2);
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

    #[test]
    fn monotonic_total_spent_guard_blocks_regression_but_allows_estimates_and_settled_invoices() {
        let t0 = 1_700_090_000.0;
        let mut ledger = RentalLedger::new();
        let mut reg = sample_reg(
            "vast",
            "mono-1",
            0,
            ExternalGpuState::Ready,
            Some(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.8,
                remaining_budget: Some(50.0),
                spent: None,
            }),
        );
        reg.owner_uid = Some(1000);
        let wire_id = reg.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg.clone(), t0);

        // Estimated spend ($0.80) CAN be replaced downward by authoritative telemetry ($0.50).
        {
            let rec = ledger.active.iter_mut().find(|r| r.wire_gpu_id == wire_id).unwrap();
            rec.total_spent = Some(0.80);
            rec.spend_estimated = true;
        }
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(90),
            Some(300.0),
            Some(0.50),
            1,
            false,
            t0 + 60.0,
        ));
        let rec = ledger.get_active(&wire_id).unwrap();
        approx(rec.total_spent.unwrap(), 0.50, 1e-9);
        assert!(!rec.spend_estimated);

        // Authoritative telemetry advances to $1.50.
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(90),
            Some(300.0),
            Some(1.50),
            1,
            false,
            t0 + 120.0,
        ));
        approx(ledger.get_active(&wire_id).unwrap().total_spent.unwrap(), 1.50, 1e-9);

        // Frozen boot-time telemetry ($0.0031) MUST NOT regress authoritative $1.50 downward.
        assert!(ledger.on_gpu_telemetry(
            &wire_id,
            Some(90),
            Some(300.0),
            Some(0.0031),
            1,
            false,
            t0 + 180.0,
        ));
        approx(ledger.get_active(&wire_id).unwrap().total_spent.unwrap(), 1.50, 1e-9);

        // Re-registration `apply_billing` with regressed spent ($0.0031) MUST NOT regress $1.50.
        let mut rereg = reg;
        rereg.billing = Some(MachineBilling {
            account: "vast-main".into(),
            unit: "USD".into(),
            cost_per_hour: 1.8,
            remaining_budget: Some(48.5),
            spent: Some(0.0031),
        });
        ledger.on_gpu_registered(rereg, t0 + 190.0);
        approx(ledger.get_active(&wire_id).unwrap().total_spent.unwrap(), 1.50, 1e-9);

        // Settled invoice via `record_provider_teardown_authorized` CAN authoritatively adjust
        // spend downward (e.g. $1.42) or upward.
        assert_eq!(
            ledger.record_provider_teardown_authorized(&wire_id, 1000, 4.5, Some(1.42)),
            Ok(true)
        );
        let rec = ledger.get_active(&wire_id).unwrap();
        approx(rec.total_spent.unwrap(), 1.42, 1e-9);
        assert!(!rec.spend_estimated);
        approx(rec.provider_teardown_secs, 4.5, 1e-9);
    }

    #[test]
    fn record_provider_teardown_authorized_enforces_owner_uid_on_closed_rental() {
        let t0 = 1_700_095_000.0;
        let mut ledger = RentalLedger::new();
        let mut reg = sample_reg("vast", "auth-closed-1", 0, ExternalGpuState::Ready, None);
        reg.owner_uid = Some(1000);
        let wire_id = reg.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg.clone(), t0);

        // Re-registering without owner_uid preserves existing owner_uid = Some(1000).
        let mut rereg = reg;
        rereg.owner_uid = None;
        ledger.on_gpu_registered(rereg, t0 + 5.0);
        assert_eq!(ledger.get_active(&wire_id).unwrap().owner_uid, Some(1000));

        ledger.on_gpu_unregistered(&wire_id, Some(1.00), t0 + 60.0);
        assert!(ledger.active_rentals().is_empty());
        assert_eq!(ledger.past_rentals().len(), 1);

        // Different non-root UID is rejected without mutating the closed record.
        let err = ledger
            .record_provider_teardown_authorized(&wire_id, 2000, 10.0, Some(9.99))
            .unwrap_err();
        assert!(err.contains("belongs to uid 1000"), "{err}");
        assert!(err.contains("uid 2000"), "{err}");
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 1.00, 1e-9);
        approx(ledger.past_rentals()[0].provider_teardown_secs, 0.0, 1e-9);

        // Owning UID succeeds on closed historical rental.
        assert_eq!(
            ledger.record_provider_teardown_authorized(&wire_id, 1000, 6.5, Some(1.37)),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 1.37, 1e-9);
        approx(ledger.past_rentals()[0].provider_teardown_secs, 6.5, 1e-9);
        approx(ledger.past_rentals()[0].teardown_secs, 6.5, 1e-9);

        // Root (uid 0) is also authorized.
        assert_eq!(
            ledger.record_provider_teardown_authorized(&wire_id, 0, 1.5, Some(1.40)),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 1.40, 1e-9);
        approx(ledger.past_rentals()[0].provider_teardown_secs, 8.0, 1e-9);

        // Unknown ID returns Ok(false).
        assert_eq!(
            ledger.record_provider_teardown_authorized("vast-missing:0", 1000, 1.0, Some(1.0)),
            Ok(false)
        );
    }

    #[test]
    fn on_gpu_unregistered_preserves_monotonic_authoritative_spend_and_replaces_estimates() {
        let t0 = 1_700_096_000.0;
        let mut ledger = RentalLedger::new();

        // Authoritative telemetry at $1.50 cannot be regressed by stale $0.05 on unregister.
        let reg1 = sample_reg(
            "vast",
            "mono-unreg-1",
            0,
            ExternalGpuState::Ready,
            Some(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.8,
                remaining_budget: Some(50.0),
                spent: Some(1.50),
            }),
        );
        let id1 = reg1.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg1, t0);
        let closed1 = ledger
            .on_gpu_unregistered_with_details(&id1, Some(0.05), None, Some("stale close"), t0 + 60.0)
            .unwrap();
        approx(closed1.total_spent.unwrap(), 1.50, 1e-9);
        assert!(!closed1.spend_estimated);

        // Estimated spend ($0.80) CAN be replaced downward by authoritative $0.45 on unregister.
        let reg2 = sample_reg(
            "vast",
            "mono-unreg-2",
            0,
            ExternalGpuState::Ready,
            Some(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.8,
                remaining_budget: Some(50.0),
                spent: None,
            }),
        );
        let id2 = reg2.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg2, t0 + 100.0);
        {
            let rec = ledger.active.iter_mut().find(|r| r.wire_gpu_id == id2).unwrap();
            rec.total_spent = Some(0.80);
            rec.spend_estimated = true;
        }
        let closed2 = ledger
            .on_gpu_unregistered_with_details(&id2, Some(0.45), None, Some("settled"), t0 + 160.0)
            .unwrap();
        approx(closed2.total_spent.unwrap(), 0.45, 1e-9);
        assert!(!closed2.spend_estimated);
    }

    #[test]
    fn reconcile_fail_closed_when_owner_uid_is_none_and_allows_root() {
        let t0 = 1_700_097_000.0;
        let mut ledger = RentalLedger::new();
        let rec = RentalRecord {
            provider: "vast".into(),
            raw_instance_id: "legacy-no-uid".into(),
            wire_gpu_id: "vast-legacy-no-uid:0".into(),
            gpu_name: "NVIDIA RTX 5090".into(),
            rented_at: t0,
            ended_at: Some(t0 + 120.0),
            total_spent: Some(0.50),
            owner_uid: None,
            ..Default::default()
        };
        let saved = ledger.record_historical(rec, false).unwrap();
        assert_eq!(saved.owner_uid, None);

        // Non-root UID must be rejected fail-closed on owner_uid: None without mutating history.
        let err = ledger
            .reconcile_provider_teardown_authorized(
                "vast-legacy-no-uid:0",
                1000,
                Some(5.0),
                Some(9.99),
            )
            .unwrap_err();
        assert!(err.contains("no recorded owner_uid"), "{err}");
        assert!(err.contains("non-root uid 1000"), "{err}");
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 0.50, 1e-9);
        approx(ledger.past_rentals()[0].provider_teardown_secs, 0.0, 1e-9);

        // Additive helper is equally fail-closed for non-root.
        assert!(ledger
            .record_provider_teardown_authorized("vast-legacy-no-uid:0", 1000, 5.0, Some(9.99))
            .is_err());

        // Root (uid 0) is allowed to reconcile legacy owner_uid: None records.
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(
                "vast-legacy-no-uid:0",
                0,
                Some(6.0),
                Some(0.72),
            ),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 0.72, 1e-9);
        approx(ledger.past_rentals()[0].provider_teardown_secs, 6.0, 1e-9);
    }

    #[test]
    fn reconcile_provider_teardown_is_idempotent_via_max() {
        let t0 = 1_700_098_000.0;
        let mut ledger = RentalLedger::new();
        let mut reg = sample_reg("vast", "idem-1", 0, ExternalGpuState::Ready, None);
        reg.owner_uid = Some(1000);
        let wire_id = reg.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg, t0);
        ledger.on_gpu_unregistered(&wire_id, Some(1.00), t0 + 60.0);

        // First reconcile sets provider_teardown_secs = 8.5.
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(&wire_id, 1000, Some(8.5), Some(1.40)),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].provider_teardown_secs, 8.5, 1e-9);
        approx(ledger.past_rentals()[0].teardown_secs, 8.5, 1e-9);

        // Retrying the exact same ReconcileRental does NOT double-count (stays 8.5, not 17.0).
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(&wire_id, 1000, Some(8.5), Some(1.40)),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].provider_teardown_secs, 8.5, 1e-9);

        // Smaller value does not regress teardown; larger cumulative value advances it.
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(&wire_id, 1000, Some(4.0), Some(1.42)),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].provider_teardown_secs, 8.5, 1e-9);
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 1.42, 1e-9);

        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(&wire_id, 1000, Some(11.2), None),
            Ok(true)
        );
        approx(ledger.past_rentals()[0].provider_teardown_secs, 11.2, 1e-9);
        approx(ledger.past_rentals()[0].teardown_secs, 11.2, 1e-9);
        approx(ledger.past_rentals()[0].total_spent.unwrap(), 1.42, 1e-9);
    }

    #[test]
    fn backfilled_older_historical_rental_does_not_shadow_newer_closed_rental() {
        let t0 = 1_700_099_000.0;
        let mut ledger = RentalLedger::new();
        let wire_id = "vast-reused:0";

        // Newer closed rental happened at [t0 + 5000, t0 + 5600].
        let mut reg = sample_reg("vast", "reused", 0, ExternalGpuState::Ready, None);
        reg.owner_uid = Some(1000);
        ledger.on_gpu_registered(reg, t0 + 5000.0);
        let newer = ledger
            .on_gpu_unregistered(wire_id, Some(2.00), t0 + 5600.0)
            .unwrap();

        // Older historical rental with the SAME wire_gpu_id is backfilled AFTER the newer one.
        let older = ledger
            .record_historical(
                RentalRecord {
                    provider: "vast".into(),
                    raw_instance_id: "reused".into(),
                    wire_gpu_id: wire_id.into(),
                    gpu_name: "NVIDIA RTX 5090".into(),
                    rented_at: t0,
                    ended_at: Some(t0 + 600.0),
                    total_spent: Some(0.50),
                    owner_uid: Some(1000),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        assert_eq!(ledger.past_rentals().len(), 2);
        // Backfilled older record sits at the back of `self.history`.
        assert_eq!(ledger.past_rentals()[1].rental_id, older.rental_id);

        // Reconciling by wire_gpu_id MUST update the NEWER closed rental, not the backfilled older one!
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(wire_id, 1000, Some(9.0), Some(2.35)),
            Ok(true)
        );
        let newer_after = ledger.find_by_rental_id(&newer.rental_id).unwrap();
        let older_after = ledger.find_by_rental_id(&older.rental_id).unwrap();
        approx(newer_after.total_spent.unwrap(), 2.35, 1e-9);
        approx(newer_after.provider_teardown_secs, 9.0, 1e-9);
        approx(older_after.total_spent.unwrap(), 0.50, 1e-9);
        approx(older_after.provider_teardown_secs, 0.0, 1e-9);

        // Targeting the older backfilled record by its exact rental_id still works.
        assert_eq!(
            ledger.reconcile_provider_teardown_authorized(
                &older.rental_id,
                1000,
                Some(3.0),
                Some(0.60),
            ),
            Ok(true)
        );
        let older_reconciled = ledger.find_by_rental_id(&older.rental_id).unwrap();
        approx(older_reconciled.total_spent.unwrap(), 0.60, 1e-9);
        approx(older_reconciled.provider_teardown_secs, 3.0, 1e-9);
    }
}
