//! Permanent cross-reboot cloud disk & volume ledger (`state_dir/disks.json`) with
//! crash-safe `.bak` recovery, per-provider spend aggregation, and idle/orphaned billing
//! detection (e.g. stopped Vast.ai instances, detached Vast volumes, unattached Nebius
//! compute disks, and non-auto-delete GCP Hyperdisks that continue billing indefinitely).
//!
//! Unlike GPU registrations (which fail-closed unregister when a provider disconnects so
//! jobs do not dispatch to a dead socket), active rented cloud disks remain visible across
//! provider disconnects and host reboots until a provider confirms removal via `sync_disks`
//! or `remove_disk`.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::protocol::{
    ExternalDiskInfo, ExternalDiskKind, ExternalDiskState, HOURS_PER_MONTH,
};
use crate::saved_file::{self, Optional};

/// Filename inside the `gpu-switch` state directory storing the permanent disk ledger.
pub const DISKS_FILE: &str = "disks.json";

/// Sibling crash-recovery backup filename maintained alongside [`DISKS_FILE`].
pub const DISKS_BACKUP_FILE: &str = "disks.json.bak";

/// Persisted JSON schema version for [`DiskLedger`].
pub const DISKS_SCHEMA_VERSION: u32 = 1;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Aggregated monetary or credit spend total for one billing unit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskSpendTotal {
    pub amount: f64,
    pub estimated: bool,
}

impl DiskSpendTotal {
    pub fn add(&mut self, amount: f64, estimated: bool) {
        if amount.is_finite() && amount > 0.0 {
            self.amount += amount;
        }
        self.estimated |= estimated;
    }
}

/// One active or historical cloud disk/volume record persisted in `state_dir/disks.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskRecord {
    pub disk_id: String,
    pub provider: String,
    pub raw_disk_id: String,
    pub name: String,
    pub kind: ExternalDiskKind,
    /// Lifecycle state: `"provisioning"`, `"attached"`, `"stopped_instance"`, `"detached"`,
    /// `"deleting"`, or `"deleted"`.
    pub state: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_machine_alias: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing_unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_hour: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_gb_month: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_spent: Option<f64>,
    pub spend_estimated: bool,

    // Lifecycle timestamps (Unix seconds f64)
    pub created_at: f64,
    pub last_seen_at: f64,
    pub last_tick_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detached_since: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_at: Option<f64>,

    // Time accounting buckets (seconds)
    pub attached_secs: f64,
    pub stopped_instance_secs: f64,
    pub detached_secs: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_delete: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delete_reason: Option<String>,
}

impl DiskRecord {
    pub fn is_active(&self) -> bool {
        self.deleted_at.is_none() && self.state != "deleted"
    }

    /// True when the disk is detached or bound to a stopped instance and therefore accruing
    /// ongoing storage fees without an active GPU VM.
    pub fn is_idle_billing(&self) -> bool {
        matches!(self.state.as_str(), "stopped_instance" | "detached")
    }

    /// Resolves the effective hourly burn rate in `billing_unit / hour`.
    pub fn effective_cost_per_hour(&self) -> Option<f64> {
        if let Some(r) = self.cost_per_hour {
            if r.is_finite() && r >= 0.0 {
                return Some(r);
            }
        }
        let monthly = self.cost_per_gb_month?;
        if !monthly.is_finite() || monthly < 0.0 {
            return None;
        }
        let gib = (self.size_bytes as f64) / ((1u64 << 30) as f64);
        Some((monthly * gib) / HOURS_PER_MONTH)
    }

    /// Total elapsed wall time from creation until deletion (or `now_ts` while active).
    pub fn total_wall_secs(&self, now_ts: f64) -> f64 {
        let end = self.deleted_at.unwrap_or_else(|| sanitize_ts(now_ts));
        sanitize_nonneg(end - self.created_at)
    }

    /// Total time spent billing while detached or on a stopped instance, including live elapsed
    /// time since `last_tick_at` while active.
    pub fn idle_billing_secs(&self, now_ts: f64) -> f64 {
        let mut total =
            sanitize_nonneg(self.stopped_instance_secs) + sanitize_nonneg(self.detached_secs);
        if self.is_active() && self.is_idle_billing() {
            let dt = sanitize_nonneg(sanitize_ts(now_ts) - self.last_tick_at);
            total += dt;
        }
        total
    }

    /// Effective cumulative spend `(amount, is_estimated)` as of `now_ts`.
    pub fn effective_spent(&self, now_ts: f64) -> Option<(f64, bool)> {
        if let Some(spent) = self.total_spent.filter(|v| v.is_finite() && *v >= 0.0) {
            if self.is_active() {
                let dt = sanitize_nonneg(sanitize_ts(now_ts) - self.last_tick_at);
                if dt > 0.0 {
                    if let Some(rate) = self.effective_cost_per_hour() {
                        if rate > 0.0 {
                            return Some((spent + rate * (dt / 3600.0), self.spend_estimated));
                        }
                    }
                }
            }
            return Some((spent, self.spend_estimated));
        }
        let rate = self.effective_cost_per_hour()?;
        let wall = self.total_wall_secs(now_ts);
        Some((rate * (wall / 3600.0), true))
    }

    fn advance_clock(&mut self, now_ts: f64) {
        let now_ts = sanitize_ts(now_ts);
        if !self.is_active() {
            return;
        }
        let dt = sanitize_nonneg(now_ts - self.last_tick_at);
        if dt <= 0.0 {
            return;
        }
        match self.state.as_str() {
            "attached" | "provisioning" | "deleting" => self.attached_secs += dt,
            "stopped_instance" => self.stopped_instance_secs += dt,
            "detached" => self.detached_secs += dt,
            _ => {}
        }
        if let Some(rate) = self.effective_cost_per_hour() {
            if rate > 0.0 {
                if let Some(prev) = self.total_spent.filter(|v| v.is_finite() && *v >= 0.0) {
                    self.total_spent = Some(prev + rate * (dt / 3600.0));
                    self.spend_estimated = true;
                }
            }
        }
        self.last_tick_at = now_ts;
    }

    fn apply_info(
        &mut self,
        info: ExternalDiskInfo,
        resolved_machine_alias: Option<String>,
        now_ts: f64,
    ) {
        let now_ts = sanitize_ts(now_ts);
        self.advance_clock(now_ts);

        let prev_idle = self.is_idle_billing();
        self.provider = info.provider.trim().to_string();
        if !info.raw_disk_id.trim().is_empty() {
            self.raw_disk_id = info.raw_disk_id.trim().to_string();
        }
        if !info.name.trim().is_empty() {
            self.name = info.name.trim().to_string();
        }
        self.kind = info.kind;
        self.state = info.state.as_str().to_string();
        self.size_bytes = info.size_bytes;
        if info.used_bytes.is_some() {
            self.used_bytes = info.used_bytes;
        }
        self.attached_instance_id = info
            .attached_instance_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.attached_machine_alias = info
            .attached_machine_alias
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or(resolved_machine_alias);
        if info.region.is_some() {
            self.region = info.region.filter(|s| !s.trim().is_empty());
        }
        if info.zone.is_some() {
            self.zone = info.zone.filter(|s| !s.trim().is_empty());
        }
        if info.account.is_some() {
            self.account = info.account.filter(|s| !s.trim().is_empty());
        }
        if info.owner_agent_id.is_some() {
            self.owner_agent_id = info.owner_agent_id.filter(|s| !s.trim().is_empty());
        }
        if let Some(created) = info.created_at.filter(|v| v.is_finite() && *v > 0.0) {
            if created < self.created_at || self.created_at <= 0.0 {
                self.created_at = created;
            }
        }
        if info.auto_delete.is_some() {
            self.auto_delete = info.auto_delete;
        }
        if info.note.is_some() {
            self.note = info.note.filter(|s| !s.trim().is_empty());
        }
        if let Some(billing) = info.billing {
            let unit = billing.unit.trim().to_string();
            if !unit.is_empty() {
                self.billing_unit = Some(unit);
            }
            if let Some(r) = billing.cost_per_hour.filter(|v| v.is_finite() && *v >= 0.0) {
                self.cost_per_hour = Some(r);
            }
            if let Some(m) = billing
                .cost_per_gb_month
                .filter(|v| v.is_finite() && *v >= 0.0)
            {
                self.cost_per_gb_month = Some(m);
            }
            if let Some(spent) = billing.spent.filter(|v| v.is_finite() && *v >= 0.0) {
                self.total_spent = Some(spent);
                self.spend_estimated = false;
            } else if self.total_spent.is_none() {
                if let Some(rate) = self.effective_cost_per_hour() {
                    let wall = sanitize_nonneg(now_ts - self.created_at);
                    self.total_spent = Some(rate * (wall / 3600.0));
                    self.spend_estimated = true;
                }
            }
        }

        let now_idle = self.is_idle_billing();
        if now_idle && !prev_idle {
            self.detached_since = Some(now_ts);
        } else if !now_idle {
            self.detached_since = None;
        }
        self.last_seen_at = now_ts;
        self.last_tick_at = now_ts;
    }
}

/// Aggregate counters and spend breakdown across all active and historical cloud disks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisksSummary {
    pub active_disks: usize,
    pub attached_disks: usize,
    /// Active disks in `stopped_instance` or `detached` state that continue billing indefinitely.
    pub leaking_disks: usize,
    pub past_disks: usize,
    pub active_total_bytes: u64,
    pub leaking_total_bytes: u64,
    /// Aggregate hourly burn rate across all active disks, keyed by billing unit (`"USD"`, etc.).
    pub active_burn_rate_per_hour: BTreeMap<String, f64>,
    /// Aggregate hourly burn rate across `stopped_instance` / `detached` disks only.
    pub leaking_burn_rate_per_hour: BTreeMap<String, f64>,
    /// Combined active + historical disk spend across all providers, keyed by billing unit.
    pub spent_by_unit: BTreeMap<String, DiskSpendTotal>,
    /// Combined active + historical disk spend broken down by `provider -> unit`.
    pub spent_by_provider: BTreeMap<String, BTreeMap<String, DiskSpendTotal>>,
}

/// Point-in-time snapshot serialized inside `Status.disks` for the `Disks` tab and `gpu-run disks`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisksSnapshot {
    pub generated_at: f64,
    pub active_disks: Vec<DiskRecord>,
    pub past_disks: Vec<DiskRecord>,
    pub summary: DisksSummary,
}

/// Permanent cross-reboot disk rental ledger (`state_dir/disks.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskLedger {
    pub version: u32,
    /// Optional retention cap for `history`; `None` (default) retains all historical disks permanently.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_history: Option<usize>,
    pub active: Vec<DiskRecord>,
    pub history: Vec<DiskRecord>,
}

impl Default for DiskLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl DiskLedger {
    pub fn new() -> Self {
        Self {
            version: DISKS_SCHEMA_VERSION,
            max_history: None,
            active: Vec::new(),
            history: Vec::new(),
        }
    }

    pub fn path(state_dir: &Path) -> PathBuf {
        state_dir.join(DISKS_FILE)
    }

    pub fn backup_path(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".bak");
        PathBuf::from(os)
    }

    /// Loads the permanent disk ledger from `path`, automatically recovering from `disks.json.bak`
    /// if `path` is missing (`ENOENT`). Returns `Err` on corrupt/unreadable files so permanent
    /// disk spend history is never silently wiped.
    pub fn load_from(path: &Path) -> Result<Self, String> {
        match saved_file::read(path).decode(path, decode_ledger) {
            Optional::Present(ledger) => Ok(ledger),
            Optional::Absent => {
                let bak = Self::backup_path(path);
                match saved_file::read(&bak).decode(&bak, decode_ledger) {
                    Optional::Present(ledger) => {
                        eprintln!(
                            "gpu-switch: {} missing; recovered permanent disk ledger from {}",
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

    /// Atomically persists this ledger to `path` via write + `fsync` + rename, refreshing the
    /// sibling `disks.json.bak` backup first.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("creating disk ledger dir {}: {e}", dir.display()))?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serializing disk ledger: {e}"))?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{DISKS_FILE}.{}.{seq}.tmp", std::process::id()));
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

        match std::fs::read(path) {
            Ok(prev_bytes) => {
                let bak_path = Self::backup_path(path);
                let bak_seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let bak_tmp = dir.join(format!(
                    ".{DISKS_BACKUP_FILE}.{}.{bak_seq}.tmp",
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
                        "updating disk ledger backup {}: {e}",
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
            return Err(format!("renaming {} -> {}: {e}", tmp.display(), path.display()));
        }
        if let Ok(dir_fd) = std::fs::File::open(dir) {
            let _ = dir_fd.sync_all();
        }
        Ok(())
    }

    pub fn active_disks(&self) -> &[DiskRecord] {
        &self.active
    }

    pub fn past_disks(&self) -> &[DiskRecord] {
        &self.history
    }

    /// Creates or updates one active disk entry in place.
    pub fn upsert_disk(
        &mut self,
        info: ExternalDiskInfo,
        resolved_machine_alias: Option<String>,
        now_ts: f64,
    ) -> &DiskRecord {
        let now_ts = sanitize_ts(now_ts);
        let disk_id = info.disk_id.trim().to_string();
        if let Some(idx) = self.active.iter().position(|d| d.disk_id == disk_id) {
            self.active[idx].apply_info(info, resolved_machine_alias, now_ts);
            return &self.active[idx];
        }

        let created_at = info
            .created_at
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(now_ts);
        let raw_disk_id = if info.raw_disk_id.trim().is_empty() {
            disk_id.clone()
        } else {
            info.raw_disk_id.trim().to_string()
        };
        let name = if info.name.trim().is_empty() {
            raw_disk_id.clone()
        } else {
            info.name.trim().to_string()
        };
        let mut rec = DiskRecord {
            disk_id,
            provider: info.provider.trim().to_string(),
            raw_disk_id,
            name,
            kind: info.kind,
            state: info.state.as_str().to_string(),
            size_bytes: info.size_bytes,
            created_at,
            last_seen_at: now_ts,
            last_tick_at: created_at,
            detached_since: info.state.is_idle_billing().then_some(created_at),
            ..DiskRecord::default()
        };
        // Seed billing/initial elapsed accounting cleanly from `created_at` through `now_ts`.
        rec.apply_info(info, resolved_machine_alias, now_ts);
        // Backfill initial time bucket if the disk already existed before first observation.
        if now_ts > created_at && rec.attached_secs == 0.0 && rec.stopped_instance_secs == 0.0 && rec.detached_secs == 0.0 {
            let initial_dt = sanitize_nonneg(now_ts - created_at);
            match rec.state.as_str() {
                "stopped_instance" => rec.stopped_instance_secs = initial_dt,
                "detached" => rec.detached_secs = initial_dt,
                _ => rec.attached_secs = initial_dt,
            }
        }
        self.active.push(rec);
        self.active.last().expect("just pushed")
    }

    /// Reconciles an authoritative disk list for `provider` (optionally scoped to `account`).
    /// Active disks in the matching scope that are absent from `disks` are closed and moved to
    /// permanent history; returns `(upserted_count, archived_count)`.
    pub fn sync_disks(
        &mut self,
        provider: &str,
        account: Option<&str>,
        disks: Vec<(ExternalDiskInfo, Option<String>)>,
        now_ts: f64,
    ) -> (usize, usize) {
        let now_ts = sanitize_ts(now_ts);
        let provider_norm = provider.trim().to_ascii_lowercase();
        let account_norm = account
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut seen_ids: HashSet<String> = HashSet::with_capacity(disks.len());
        let upserted = disks.len();
        for (info, alias) in disks {
            seen_ids.insert(info.disk_id.trim().to_string());
            self.upsert_disk(info, alias, now_ts);
        }

        let mut remaining = Vec::with_capacity(self.active.len());
        let mut archived = 0usize;
        for mut rec in std::mem::take(&mut self.active) {
            let same_provider = rec.provider.trim().eq_ignore_ascii_case(&provider_norm);
            let same_account = match account_norm.as_deref() {
                Some(acc) => rec.account.as_deref() == Some(acc),
                None => true,
            };
            if same_provider && same_account && !seen_ids.contains(&rec.disk_id) {
                finalize_disk(&mut rec, "absent from provider disk sync", None, now_ts);
                self.push_history(rec);
                archived += 1;
            } else {
                remaining.push(rec);
            }
        }
        self.active = remaining;
        (upserted, archived)
    }

    /// Marks one active disk as deleted and moves it into permanent history.
    pub fn remove_disk(
        &mut self,
        disk_id: &str,
        reason: &str,
        final_spent: Option<f64>,
        now_ts: f64,
    ) -> Option<DiskRecord> {
        let now_ts = sanitize_ts(now_ts);
        let key = disk_id.trim();
        let idx = self.active.iter().position(|d| d.disk_id == key)?;
        let mut rec = self.active.remove(idx);
        finalize_disk(&mut rec, reason, final_spent, now_ts);
        let cloned = rec.clone();
        self.push_history(rec);
        Some(cloned)
    }

    /// Records or updates a completed historical disk entry (for backfilling prior cloud disk
    /// spend across Vast, Nebius, GCP, etc. via `gpu-run disks record-historical`).
    pub fn record_historical(
        &mut self,
        mut record: DiskRecord,
        overwrite: bool,
    ) -> Result<DiskRecord, String> {
        if record.disk_id.trim().is_empty() {
            return Err("historical disk record requires a non-empty disk_id".into());
        }
        if record.provider.trim().is_empty() {
            return Err("historical disk record requires a non-empty provider".into());
        }
        if !record.created_at.is_finite() || record.created_at <= 0.0 {
            return Err("historical disk record requires a positive finite created_at".into());
        }
        let ended = record
            .deleted_at
            .filter(|v| v.is_finite() && *v >= record.created_at)
            .ok_or_else(|| {
                "historical disk record requires deleted_at >= created_at".to_string()
            })?;
        record.disk_id = record.disk_id.trim().to_string();
        record.provider = record.provider.trim().to_string();
        if record.raw_disk_id.trim().is_empty() {
            record.raw_disk_id = record.disk_id.clone();
        }
        if record.name.trim().is_empty() {
            record.name = record.raw_disk_id.clone();
        }
        record.state = "deleted".into();
        record.deleted_at = Some(ended);
        record.last_seen_at = ended;
        record.last_tick_at = ended;
        if record.total_spent.is_none() {
            if let Some(rate) = record.effective_cost_per_hour() {
                let wall = sanitize_nonneg(ended - record.created_at);
                record.total_spent = Some(rate * (wall / 3600.0));
                record.spend_estimated = true;
            }
        }
        if self.active.iter().any(|d| d.disk_id == record.disk_id) {
            return Err(format!(
                "disk_id {:?} is currently active; remove it before recording historical entry",
                record.disk_id
            ));
        }
        if let Some(existing_idx) = self.history.iter().position(|d| d.disk_id == record.disk_id) {
            if !overwrite {
                return Err(format!(
                    "historical disk {:?} already exists (pass --overwrite to replace)",
                    record.disk_id
                ));
            }
            self.history[existing_idx] = record.clone();
        } else {
            self.push_history(record.clone());
        }
        Ok(record)
    }

    fn push_history(&mut self, record: DiskRecord) {
        self.history.push(record);
        if let Some(cap) = self.max_history {
            if self.history.len() > cap {
                let drop_n = self.history.len() - cap;
                self.history.drain(0..drop_n);
            }
        }
    }

    /// Produces a point-in-time [`DisksSnapshot`] sorted with idle-billing (`stopped_instance` /
    /// `detached`) disks first in `active_disks` and newest-deleted first in `past_disks`.
    pub fn snapshot(&self, now_ts: f64) -> DisksSnapshot {
        let now_ts = sanitize_ts(now_ts);
        let mut active_disks: Vec<DiskRecord> = self
            .active
            .iter()
            .map(|r| {
                let mut copy = r.clone();
                copy.advance_clock(now_ts);
                copy
            })
            .collect();
        active_disks.sort_by(|a, b| {
            b.is_idle_billing()
                .cmp(&a.is_idle_billing())
                .then_with(|| b.created_at.total_cmp(&a.created_at))
                .then_with(|| a.disk_id.cmp(&b.disk_id))
        });

        let mut past_disks = self.history.clone();
        past_disks.sort_by(|a, b| {
            let end_a = a.deleted_at.unwrap_or(a.created_at);
            let end_b = b.deleted_at.unwrap_or(b.created_at);
            end_b
                .total_cmp(&end_a)
                .then_with(|| b.created_at.total_cmp(&a.created_at))
                .then_with(|| a.disk_id.cmp(&b.disk_id))
        });

        let mut summary = DisksSummary {
            active_disks: active_disks.len(),
            past_disks: past_disks.len(),
            ..DisksSummary::default()
        };

        for d in &active_disks {
            summary.active_total_bytes = summary.active_total_bytes.saturating_add(d.size_bytes);
            if d.is_idle_billing() {
                summary.leaking_disks += 1;
                summary.leaking_total_bytes =
                    summary.leaking_total_bytes.saturating_add(d.size_bytes);
            } else if d.state == ExternalDiskState::Attached.as_str() {
                summary.attached_disks += 1;
            }
            let unit = d
                .billing_unit
                .as_deref()
                .filter(|u| !u.trim().is_empty())
                .unwrap_or("USD")
                .to_string();
            if let Some(rate) = d.effective_cost_per_hour() {
                if rate > 0.0 {
                    *summary
                        .active_burn_rate_per_hour
                        .entry(unit.clone())
                        .or_insert(0.0) += rate;
                    if d.is_idle_billing() {
                        *summary
                            .leaking_burn_rate_per_hour
                            .entry(unit.clone())
                            .or_insert(0.0) += rate;
                    }
                }
            }
            if let Some((amt, est)) = d.effective_spent(now_ts) {
                if amt > 0.0 {
                    summary
                        .spent_by_unit
                        .entry(unit.clone())
                        .or_default()
                        .add(amt, est);
                    summary
                        .spent_by_provider
                        .entry(d.provider.clone())
                        .or_default()
                        .entry(unit)
                        .or_default()
                        .add(amt, est);
                }
            }
        }

        for d in &past_disks {
            let unit = d
                .billing_unit
                .as_deref()
                .filter(|u| !u.trim().is_empty())
                .unwrap_or("USD")
                .to_string();
            if let Some((amt, est)) = d.effective_spent(now_ts) {
                if amt > 0.0 {
                    summary
                        .spent_by_unit
                        .entry(unit.clone())
                        .or_default()
                        .add(amt, est);
                    summary
                        .spent_by_provider
                        .entry(d.provider.clone())
                        .or_default()
                        .entry(unit)
                        .or_default()
                        .add(amt, est);
                }
            }
        }

        DisksSnapshot {
            generated_at: now_ts,
            active_disks,
            past_disks,
            summary,
        }
    }
}

fn finalize_disk(rec: &mut DiskRecord, reason: &str, final_spent: Option<f64>, now_ts: f64) {
    rec.advance_clock(now_ts);
    if let Some(spent) = final_spent.filter(|v| v.is_finite() && *v >= 0.0) {
        rec.total_spent = Some(spent);
        rec.spend_estimated = false;
    } else if rec.total_spent.is_none() {
        if let Some(rate) = rec.effective_cost_per_hour() {
            let wall = sanitize_nonneg(now_ts - rec.created_at);
            rec.total_spent = Some(rate * (wall / 3600.0));
            rec.spend_estimated = true;
        }
    }
    rec.state = "deleted".into();
    rec.deleted_at = Some(now_ts);
    rec.last_seen_at = now_ts;
    rec.last_tick_at = now_ts;
    let trimmed = reason.trim();
    if !trimmed.is_empty() {
        rec.delete_reason = Some(trimmed.to_string());
    }
}

fn decode_ledger(bytes: Vec<u8>) -> Result<DiskLedger, String> {
    let mut ledger: DiskLedger =
        serde_json::from_slice(&bytes).map_err(|e| format!("parsing disk ledger JSON: {e}"))?;
    if ledger.version == 0 {
        ledger.version = DISKS_SCHEMA_VERSION;
    } else if ledger.version > DISKS_SCHEMA_VERSION {
        return Err(format!(
            "unsupported disk ledger schema version {} (max supported {})",
            ledger.version, DISKS_SCHEMA_VERSION
        ));
    }
    Ok(ledger)
}

fn sanitize_ts(ts: f64) -> f64 {
    if ts.is_finite() && ts > 0.0 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ExternalDiskBilling;

    fn sample_vast_disk(
        id: &str,
        state: ExternalDiskState,
        size_gib: u64,
        created_at: f64,
    ) -> ExternalDiskInfo {
        ExternalDiskInfo {
            disk_id: id.into(),
            provider: "vast".into(),
            raw_disk_id: format!("raw-{id}"),
            name: format!("disk-{id}"),
            kind: ExternalDiskKind::InstanceDisk,
            state,
            size_bytes: size_gib << 30,
            used_bytes: Some((size_gib / 2) << 30),
            attached_instance_id: Some("inst-100".into()),
            attached_machine_alias: None,
            region: Some("US".into()),
            zone: None,
            account: Some("vast-main".into()),
            owner_agent_id: Some("T3-owner-1".into()),
            billing: Some(ExternalDiskBilling {
                unit: "USD".into(),
                cost_per_hour: None,
                cost_per_gb_month: Some(0.15),
                spent: None,
            }),
            created_at: Some(created_at),
            auto_delete: Some(false),
            note: None,
            authorized_sides: vec!["self".into()],
        }
    }

    #[test]
    fn sync_upsert_idle_leak_accounting_and_archive_work_cleanly() {
        let mut ledger = DiskLedger::new();
        let t0 = 1_700_000_000.0;

        // 1. Attached for 1 hour on Vast (100 GiB @ $0.15/GiB-mo).
        let d1 = sample_vast_disk("vast:100:disk", ExternalDiskState::Attached, 100, t0);
        ledger.sync_disks("vast", Some("vast-main"), vec![(d1, Some("vast-1".into()))], t0);

        // 2. After 1 hour, instance stops -> disk enters `stopped_instance` (still billing!).
        let t1 = t0 + 3600.0;
        let d1_stopped =
            sample_vast_disk("vast:100:disk", ExternalDiskState::StoppedInstance, 100, t0);
        ledger.sync_disks(
            "vast",
            Some("vast-main"),
            vec![(d1_stopped, Some("vast-1".into()))],
            t1,
        );

        // 3. Also add a detached GCP Hyperdisk (200 GiB @ $0.08/hr exact).
        let gcp_disk = ExternalDiskInfo {
            disk_id: "gcp:us-central1-a/payload-1".into(),
            provider: "gcp".into(),
            raw_disk_id: "payload-1".into(),
            name: "payload-ro".into(),
            kind: ExternalDiskKind::Hyperdisk,
            state: ExternalDiskState::Detached,
            size_bytes: 200u64 << 30,
            used_bytes: None,
            attached_instance_id: None,
            attached_machine_alias: None,
            region: Some("us-central1".into()),
            zone: Some("us-central1-a".into()),
            account: Some("gcp-opsec".into()),
            owner_agent_id: Some("T3-gcp".into()),
            billing: Some(ExternalDiskBilling {
                unit: "USD".into(),
                cost_per_hour: Some(0.08),
                cost_per_gb_month: None,
                spent: Some(1.60),
            }),
            created_at: Some(t0),
            auto_delete: Some(false),
            note: Some("surviving non-auto-delete payload disk".into()),
            authorized_sides: vec!["self".into()],
        };
        ledger.upsert_disk(gcp_disk, None, t1);

        // 4. Snapshot at t2 = t0 + 3h (2h spent in stopped_instance on Vast!).
        let t2 = t0 + 10_800.0;
        let snap = ledger.snapshot(t2);
        assert_eq!(snap.summary.active_disks, 2);
        assert_eq!(snap.summary.leaking_disks, 2);
        assert_eq!(snap.summary.active_total_bytes, 300u64 << 30);
        assert_eq!(snap.summary.leaking_total_bytes, 300u64 << 30);

        let vast_rec = snap
            .active_disks
            .iter()
            .find(|d| d.disk_id == "vast:100:disk")
            .unwrap();
        assert!((vast_rec.attached_secs - 3600.0).abs() < 1e-6);
        assert!((vast_rec.stopped_instance_secs - 7200.0).abs() < 1e-6);
        assert!(vast_rec.is_idle_billing());
        let expected_vast_3h = (15.0 / 730.0) * 3.0;
        let (vast_spent, vast_est) = vast_rec.effective_spent(t2).unwrap();
        assert!(vast_est);
        assert!((vast_spent - expected_vast_3h).abs() < 1e-6);

        // 5. Vast sync returns empty -> Vast disk archives to permanent history; GCP disk untouched!
        let (upserted, archived) = ledger.sync_disks("vast", Some("vast-main"), vec![], t2);
        assert_eq!(upserted, 0);
        assert_eq!(archived, 1);
        assert_eq!(ledger.active_disks().len(), 1);
        assert_eq!(ledger.active_disks()[0].provider, "gcp");
        assert_eq!(ledger.past_disks().len(), 1);
        assert_eq!(ledger.past_disks()[0].disk_id, "vast:100:disk");
        assert_eq!(ledger.past_disks()[0].state, "deleted");

        let snap2 = ledger.snapshot(t2);
        assert!(snap2.summary.spent_by_provider.contains_key("vast"));
        assert!(snap2.summary.spent_by_provider.contains_key("gcp"));
        let total_usd = snap2.summary.spent_by_unit.get("USD").unwrap().amount;
        assert!(total_usd > 1.70);
    }

    #[test]
    fn persistence_round_trip_and_backup_recovery_preserve_active_and_past_disks() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-disks-test-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = DiskLedger::path(&dir);

        let mut ledger = DiskLedger::new();
        let t0 = 1_700_000_000.0;
        ledger.upsert_disk(
            sample_vast_disk("vast:1:disk", ExternalDiskState::Detached, 50, t0),
            None,
            t0 + 600.0,
        );
        ledger.save_to(&path).unwrap();

        // Second save refreshes `.bak` with the prior state and updates primary.
        ledger.upsert_disk(
            sample_vast_disk("vast:2:disk", ExternalDiskState::Attached, 80, t0 + 600.0),
            Some("vast-2".into()),
            t0 + 1200.0,
        );
        ledger.save_to(&path).unwrap();
        assert!(DiskLedger::backup_path(&path).exists());

        let reloaded = DiskLedger::load_from(&path).unwrap();
        assert_eq!(reloaded.active_disks().len(), 2);

        // Removing primary recovers automatically from `.bak`.
        std::fs::remove_file(&path).unwrap();
        let recovered = DiskLedger::load_from(&path).unwrap();
        assert_eq!(recovered.active_disks().len(), 1);
        assert_eq!(recovered.active_disks()[0].disk_id, "vast:1:disk");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
