//! External GPU provider registry, ACL enforcement, capability matching, telemetry,
//! and fail-closed loss notifications.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::protocol::{
    now_unix, validate_gpu_id_token, Category, DeviceLoss, ExternalGpuJobSummary,
    ExternalGpuRegistration, ExternalGpuState, ExternalGpuView, ExternalPluginView, GpuAssignment,
    GpuLocation, JobState, Mode, PluginTabView, PluginTableColumn, ProviderEvent,
};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Association, Job, Party, Side, State};

/// Live ownership of a registered external GPU slot.
pub enum ProviderOwner {
    Active {
        conn_id: u64,
        peer_uid: u32,
        tx: mpsc::UnboundedSender<ProviderEvent>,
    },
    /// Restored from `state.json` after a smooth daemon restart; waiting for the provider to reconnect.
    Detached {
        peer_uid: u32,
        until: Instant,
    },
}

/// Latest live telemetry snapshot reported by the provider for one external GPU.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalTelemetry {
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub vram_used_bytes: Option<u64>,
    pub power_watts: Option<f64>,
    pub power_limit_watts: Option<f64>,
    pub temp_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_reasons: Option<u64>,
    pub process_count: Option<usize>,
    pub last_telemetry_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spent_usd: Option<f64>,
}

/// Plugin-owned UI tab published over an active `external_provider` session.
#[derive(Debug, Clone)]
pub struct ExternalPluginTab {
    pub conn_id: u64,
    pub peer_uid: u32,
    pub plugin: String,
    pub tab_id: String,
    pub title: String,
    pub authorized_sides: BTreeSet<Side>,
    pub panel: Vec<String>,
    pub columns: Vec<PluginTableColumn>,
    pub running_rows: Vec<Vec<String>>,
    pub body_rows: Vec<Vec<String>>,
    pub warnings: Vec<String>,
    pub updated_at: f64,
}

impl ExternalPluginTab {
    pub fn view(&self) -> PluginTabView {
        PluginTabView {
            tab_id: self.tab_id.clone(),
            plugin: self.plugin.clone(),
            title: self.title.clone(),
            panel: self.panel.clone(),
            columns: self.columns.clone(),
            running_rows: self.running_rows.clone(),
            body_rows: self.body_rows.clone(),
            warnings: self.warnings.clone(),
            updated_at: self.updated_at,
        }
    }
}

/// Latest plugin-level status published by an active `external_provider` connection.
#[derive(Debug, Clone)]
pub struct ExternalPlugin {
    pub conn_id: u64,
    pub peer_uid: u32,
    pub plugin: String,
    pub state: Option<String>,
    pub summary: String,
    pub authorized_sides: BTreeSet<Side>,
    pub watch_runners: Vec<String>,
    pub updated_at: f64,
}

impl ExternalPlugin {
    pub fn view(&self, s: &State, viewer: Side) -> ExternalPluginView {
        let gpus = s
            .external_gpus
            .values()
            .filter(|g| g.active_conn() == Some(self.conn_id) && g.authorized_sides.contains(&viewer))
            .count();
        ExternalPluginView {
            plugin: self.plugin.clone(),
            state: self.state.clone(),
            summary: self.summary.clone(),
            watch_runners: self.watch_runners.clone(),
            gpus,
            updated_at: self.updated_at,
        }
    }
}

/// One registered external GPU slot (e.g. `vast-12345:0`).
pub struct ExternalGpu {
    pub gpu_id: String,
    pub provider: String,
    pub instance_id: String,
    pub device_ordinal: u32,
    pub name: String,
    pub compute_cap: [u32; 2],
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    pub pcie_bw_gbps: Option<f64>,
    pub price_per_hour_usd: Option<f64>,
    pub machine_price_per_hour_usd: Option<f64>,
    pub host_ram_total_bytes: Option<u64>,
    pub rented_since: Option<f64>,
    pub untrusted: bool,
    pub interruptible: bool,
    pub prefer_busy: bool,
    pub authorized_sides: BTreeSet<Side>,
    pub allowed_runners: Vec<String>,
    pub allowed_categories: Option<Vec<Category>>,
    pub state: ExternalGpuState,
    pub note: Option<String>,
    pub endpoint: serde_json::Value,
    pub registered_at: f64,
    pub telemetry: ExternalTelemetry,
    pub owner: ProviderOwner,
}

/// Serializable checkpoint of an external GPU for smooth daemon restarts (`persist.rs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedExternalGpu {
    pub gpu_id: String,
    pub provider: String,
    pub instance_id: String,
    pub device_ordinal: u32,
    pub name: String,
    pub compute_cap: [u32; 2],
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    pub pcie_bw_gbps: Option<f64>,
    pub price_per_hour_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_price_per_hour_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rented_since: Option<f64>,
    #[serde(default = "default_untrusted")]
    pub untrusted: bool,
    pub interruptible: bool,
    pub prefer_busy: bool,
    pub authorized_sides: BTreeSet<Side>,
    pub allowed_runners: Vec<String>,
    pub allowed_categories: Option<Vec<Category>>,
    pub state: ExternalGpuState,
    pub note: Option<String>,
    pub endpoint: serde_json::Value,
    pub registered_at: f64,
    pub telemetry: ExternalTelemetry,
    pub peer_uid: u32,
}

fn default_untrusted() -> bool {
    true
}

impl ExternalGpu {
    pub fn peer_uid(&self) -> u32 {
        match &self.owner {
            ProviderOwner::Active { peer_uid, .. } | ProviderOwner::Detached { peer_uid, .. } => {
                *peer_uid
            }
        }
    }

    pub fn active_conn(&self) -> Option<u64> {
        match &self.owner {
            ProviderOwner::Active { conn_id, .. } => Some(*conn_id),
            ProviderOwner::Detached { .. } => None,
        }
    }

    pub fn detached_until(&self) -> Option<Instant> {
        match &self.owner {
            ProviderOwner::Detached { until, .. } => Some(*until),
            ProviderOwner::Active { .. } => None,
        }
    }

    pub fn send(&self, event: ProviderEvent) {
        if let ProviderOwner::Active { tx, .. } = &self.owner {
            let _ = tx.send(event);
        }
    }

    pub fn assignment(&self) -> GpuAssignment {
        GpuAssignment {
            gpu_id: self.gpu_id.clone(),
            location: GpuLocation::External,
            provider: Some(self.provider.clone()),
            instance_id: Some(self.instance_id.clone()),
            device_ordinal: Some(self.device_ordinal),
            endpoint: Some(self.endpoint.clone()),
        }
    }

    pub fn save(&self) -> SavedExternalGpu {
        SavedExternalGpu {
            gpu_id: self.gpu_id.clone(),
            provider: self.provider.clone(),
            instance_id: self.instance_id.clone(),
            device_ordinal: self.device_ordinal,
            name: self.name.clone(),
            compute_cap: self.compute_cap,
            sm_count: self.sm_count,
            vram_total_bytes: self.vram_total_bytes,
            pcie_bw_gbps: self.pcie_bw_gbps,
            price_per_hour_usd: self.price_per_hour_usd,
            machine_price_per_hour_usd: self.machine_price_per_hour_usd,
            host_ram_total_bytes: self.host_ram_total_bytes,
            rented_since: self.rented_since,
            untrusted: self.untrusted,
            interruptible: self.interruptible,
            prefer_busy: self.prefer_busy,
            authorized_sides: self.authorized_sides.clone(),
            allowed_runners: self.allowed_runners.clone(),
            allowed_categories: self.allowed_categories.clone(),
            state: self.state,
            note: self.note.clone(),
            endpoint: self.endpoint.clone(),
            registered_at: self.registered_at,
            telemetry: self.telemetry.clone(),
            peer_uid: self.peer_uid(),
        }
    }

    pub fn restore(saved: SavedExternalGpu, until: Instant) -> Self {
        Self {
            gpu_id: saved.gpu_id,
            provider: saved.provider,
            instance_id: saved.instance_id,
            device_ordinal: saved.device_ordinal,
            name: saved.name,
            compute_cap: saved.compute_cap,
            sm_count: saved.sm_count,
            vram_total_bytes: saved.vram_total_bytes,
            pcie_bw_gbps: saved.pcie_bw_gbps,
            price_per_hour_usd: saved.price_per_hour_usd,
            machine_price_per_hour_usd: saved.machine_price_per_hour_usd,
            host_ram_total_bytes: saved.host_ram_total_bytes,
            rented_since: saved.rented_since,
            untrusted: saved.untrusted,
            interruptible: saved.interruptible,
            prefer_busy: saved.prefer_busy,
            authorized_sides: saved.authorized_sides,
            allowed_runners: saved.allowed_runners,
            allowed_categories: saved.allowed_categories,
            state: saved.state,
            note: saved.note,
            endpoint: saved.endpoint,
            registered_at: saved.registered_at,
            telemetry: saved.telemetry,
            owner: ProviderOwner::Detached {
                peer_uid: saved.peer_uid,
                until,
            },
        }
    }

    /// True if this GPU slot is live (`Ready` + active provider connection) and satisfies the job's
    /// ACL, runner, category, and hardware constraints (ignoring current occupancy).
    pub fn matches_job(&self, job: &Job) -> bool {
        if !self.state.admits_new() || self.active_conn().is_none() {
            return false;
        }
        if !self.authorized_sides.contains(&job.side) {
            return false;
        }
        let Some(target) = job.spec.execution_target.as_ref() else {
            return false;
        };
        if !target.allow_external {
            return false;
        }
        if self.untrusted && !target.effective_opsec() {
            return false;
        }
        let Some(runner) = target.runner.as_deref() else {
            return false;
        };
        if !self.allowed_runners.iter().any(|allowed| allowed == runner) {
            return false;
        }
        if let Some(cats) = &self.allowed_categories {
            if !cats.contains(&job.spec.category) {
                return false;
            }
        }
        if let Some(pin) = &target.gpu_id {
            if pin != &self.gpu_id {
                return false;
            }
        }
        if let Some(min_cc) = target.min_compute_cap {
            if self.compute_cap < min_cc {
                return false;
            }
        }
        if let Some(exact_cc) = target.exact_compute_cap {
            if self.compute_cap != exact_cc {
                return false;
            }
        }
        if let Some(min_vram) = target.min_vram_bytes {
            if self.vram_total_bytes < min_vram {
                return false;
            }
        }
        if let Some(min_sm) = target.min_sm_count {
            if !self.sm_count.is_some_and(|sm| sm >= min_sm) {
                return false;
            }
        }
        if let Some(min_bw) = target.min_pcie_bw_gbps {
            if !self.pcie_bw_gbps.is_some_and(|bw| bw >= min_bw) {
                return false;
            }
        }
        if let Some(sub) = &target.gpu_name_contains {
            if !self
                .name
                .to_ascii_lowercase()
                .contains(&sub.to_ascii_lowercase())
            {
                return false;
            }
        }
        if job.mode() == Mode::Shared && job.reserved_vram() > self.vram_total_bytes {
            return false;
        }
        true
    }

    /// Declared VRAM currently reserved by running jobs on this external GPU (per-party max for shared groups).
    pub fn reserved_vram_bytes(&self, s: &State) -> u64 {
        let mut by_party: HashMap<Party, u64> = HashMap::new();
        for job in s.external_running(&self.gpu_id) {
            let v = if job.mode() == Mode::Exclusive {
                self.vram_total_bytes
            } else {
                job.reserved_vram()
            };
            by_party
                .entry(job.party())
                .and_modify(|cur| *cur = (*cur).max(v))
                .or_insert(v);
        }
        by_party.values().copied().fold(0u64, u64::saturating_add)
    }

    /// True if `job` can be admitted right now onto this external GPU given its currently running jobs.
    pub fn room_fits(&self, s: &State, job: &Job) -> bool {
        let running: Vec<&Job> = s.external_running(&self.gpu_id).collect();
        if running.iter().any(|r| r.mode() == Mode::Exclusive) {
            return false;
        }
        match job.mode() {
            Mode::Exclusive => running.is_empty(),
            Mode::Shared => {
                let mut by_party: HashMap<Party, u64> = HashMap::new();
                for r in &running {
                    by_party
                        .entry(r.party())
                        .and_modify(|cur| *cur = (*cur).max(r.reserved_vram()))
                        .or_insert(r.reserved_vram());
                }
                let need = job.reserved_vram();
                by_party
                    .entry(job.party())
                    .and_modify(|cur| *cur = (*cur).max(need))
                    .or_insert(need);
                let total: u64 = by_party.values().copied().fold(0u64, u64::saturating_add);
                total <= self.vram_total_bytes
            }
        }
    }

    /// Viewer-safe status projection. Never includes `endpoint`.
    pub fn view(&self, s: &State, viewer: Side) -> ExternalGpuView {
        let running: Vec<&Job> = s.external_running(&self.gpu_id).collect();
        let active_handles = running
            .iter()
            .filter(|j| j.side == viewer || self.authorized_sides.contains(&j.side))
            .map(|j| j.handle.clone())
            .collect();
        let active_job_details = running
            .iter()
            .filter(|j| j.side == viewer || self.authorized_sides.contains(&j.side))
            .map(|j| {
                let name = j
                    .spec
                    .identity
                    .as_ref()
                    .map(|id| id.default_label())
                    .or_else(|| j.label.clone().filter(|l| !l.trim().is_empty()))
                    .unwrap_or_else(|| format!("execution-{}", j.handle));
                ExternalGpuJobSummary {
                    id: j.id,
                    handle: j.handle.clone(),
                    category: j.spec.category,
                    name,
                    runner: j
                        .spec
                        .execution_target
                        .as_ref()
                        .and_then(|t| t.runner.clone()),
                    opsec: j
                        .spec
                        .execution_target
                        .as_ref()
                        .is_some_and(|t| t.effective_opsec()),
                }
            })
            .collect();
        ExternalGpuView {
            gpu_id: self.gpu_id.clone(),
            provider: self.provider.clone(),
            instance_id: self.instance_id.clone(),
            device_ordinal: self.device_ordinal,
            name: self.name.clone(),
            compute_cap: self.compute_cap,
            sm_count: self.sm_count,
            vram_total_bytes: self.vram_total_bytes,
            vram_reserved_bytes: self.reserved_vram_bytes(s),
            pcie_bw_gbps: self.pcie_bw_gbps,
            price_per_hour_usd: self.price_per_hour_usd,
            machine_price_per_hour_usd: self.machine_price_per_hour_usd,
            host_ram_total_bytes: self
                .telemetry
                .host_ram_total_bytes
                .or(self.host_ram_total_bytes),
            host_ram_used_bytes: self.telemetry.host_ram_used_bytes,
            rented_since: self.rented_since,
            spent_usd: self.telemetry.spent_usd,
            untrusted: self.untrusted,
            interruptible: self.interruptible,
            prefer_busy: self.prefer_busy,
            allowed_runners: self.allowed_runners.clone(),
            allowed_categories: self.allowed_categories.clone(),
            state: self.state,
            active_jobs: running.len(),
            active_handles,
            active_job_details,
            gpu_util_pct: self.telemetry.gpu_util_pct,
            mem_util_pct: self.telemetry.mem_util_pct,
            vram_used_bytes: self.telemetry.vram_used_bytes,
            power_watts: self.telemetry.power_watts,
            power_limit_watts: self.telemetry.power_limit_watts,
            temp_c: self.telemetry.temp_c,
            sm_clock_mhz: self.telemetry.sm_clock_mhz,
            throttle_reasons: self.telemetry.throttle_reasons,
            process_count: self.telemetry.process_count,
            note: self.note.clone(),
            registered_at: self.registered_at,
            last_telemetry_at: self.telemetry.last_telemetry_at,
        }
    }
}

/// Validates `authorized_sides` against `peer_uid` fail-closed.
/// Non-root peers may only authorize `"self"` or `"host:<own_uid>"`.
pub fn parse_authorized_sides(peer_uid: u32, tokens: &[String]) -> Result<BTreeSet<Side>, String> {
    let own = Side::Host(peer_uid);
    if tokens.is_empty() {
        return Ok(BTreeSet::from([own]));
    }
    let mut sides = BTreeSet::new();
    for raw in tokens {
        let token = raw.trim();
        let side = if token == "self" {
            own
        } else if token == "container" {
            Side::Container
        } else if let Some(rest) = token.strip_prefix("host:") {
            let uid: u32 = rest
                .parse()
                .map_err(|_| format!("invalid authorized_sides entry {raw:?}: expected \"self\", \"host:<uid>\", or \"container\""))?;
            Side::Host(uid)
        } else {
            return Err(format!(
                "invalid authorized_sides entry {raw:?}: expected \"self\", \"host:<uid>\", or \"container\""
            ));
        };
        if peer_uid != 0 && side != own {
            return Err(format!(
                "non-privileged peer uid {peer_uid} cannot authorize side {raw:?}"
            ));
        }
        sides.insert(side);
    }
    Ok(sides)
}

fn validate_runner_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(format!(
            "allowed_runners entries must be 1..=64 ASCII [A-Za-z0-9._-], not {name:?}"
        ));
    }
    Ok(())
}

/// Validates optional `watch_runners` passed on an `external_provider` handshake.
pub fn validate_watch_runners(runners: &[String]) -> Result<(), String> {
    if runners.len() > 32 {
        return Err("watch_runners may list at most 32 runners".into());
    }
    for r in runners {
        validate_runner_name(r)?;
    }
    Ok(())
}

/// Comparable snapshot of queued/running external demand for one side (`Side::Host(peer_uid)`)
/// and one provider's `watch_runners` filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalDemand {
    pub eligible_queued: usize,
    pub eligible_running_external: usize,
    pub max_vram_bytes: u64,
    pub requested_compute_caps: Vec<[u32; 2]>,
    min_pcie_bw_bits: Option<u64>,
}

impl ExternalDemand {
    pub fn to_event(&self) -> ProviderEvent {
        ProviderEvent::Demand {
            eligible_queued: self.eligible_queued,
            eligible_running_external: self.eligible_running_external,
            max_vram_bytes: self.max_vram_bytes,
            requested_compute_caps: self.requested_compute_caps.clone(),
            min_pcie_bw_gbps: self.min_pcie_bw_bits.map(f64::from_bits),
        }
    }
}

/// Computes the current external-GPU demand strictly for `viewer`'s own jobs matching `watch_runners`.
pub fn compute_demand(s: &State, viewer: Side, watch_runners: &[String]) -> ExternalDemand {
    let mut eligible_queued = 0usize;
    let mut eligible_running_external = 0usize;
    let mut max_vram_bytes = 0u64;
    let mut caps = BTreeSet::<[u32; 2]>::new();
    let mut min_pcie_bw: Option<f64> = None;
    for job in s.jobs().filter(|j| j.side == viewer) {
        let Some(target) = job.spec.execution_target.as_ref() else {
            continue;
        };
        if !target.allow_external {
            continue;
        }
        let Some(runner) = target.runner.as_deref() else {
            continue;
        };
        if !watch_runners.iter().any(|w| w == runner) {
            continue;
        }
        if runner == "opsec" && !target.effective_opsec() {
            continue;
        }
        if job.state == JobState::Queued && !job.spec.idle_only {
            eligible_queued += 1;
            max_vram_bytes = max_vram_bytes
                .max(job.reserved_vram())
                .max(target.min_vram_bytes.unwrap_or(0));
            if let Some(cc) = target.exact_compute_cap.or(target.min_compute_cap) {
                caps.insert(cc);
            }
            if let Some(bw) = target.min_pcie_bw_gbps.filter(|v| v.is_finite() && *v >= 0.0) {
                min_pcie_bw = Some(min_pcie_bw.map_or(bw, |cur| cur.max(bw)));
            }
        } else if matches!(job.state, JobState::Running | JobState::Stopping) && job.is_external() {
            eligible_running_external += 1;
        }
    }
    ExternalDemand {
        eligible_queued,
        eligible_running_external,
        max_vram_bytes,
        requested_compute_caps: caps.into_iter().collect(),
        min_pcie_bw_bits: min_pcie_bw.map(f64::to_bits),
    }
}

/// Maximum gap between remote provider telemetry updates counted as one continuous interval (30 s).
const EXTERNAL_TELEM_MAX_GAP_NS: u64 = 30_000_000_000;

fn validate_registration(
    peer_uid: u32,
    reg: &ExternalGpuRegistration,
) -> Result<BTreeSet<Side>, String> {
    validate_gpu_id_token(&reg.gpu_id, false)?;
    if reg.provider.trim().is_empty() || reg.provider.len() > 64 {
        return Err("provider must be 1..=64 bytes".into());
    }
    if reg.instance_id.trim().is_empty() || reg.instance_id.len() > 128 {
        return Err("instance_id must be 1..=128 bytes".into());
    }
    if reg.name.trim().is_empty() || reg.name.len() > 128 {
        return Err("name must be 1..=128 bytes".into());
    }
    if reg.vram_total_bytes == 0 {
        return Err("vram_total_bytes must be > 0".into());
    }
    if let Some(bw) = reg.pcie_bw_gbps {
        if !bw.is_finite() || bw < 0.0 {
            return Err("pcie_bw_gbps must be a non-negative finite number".into());
        }
    }
    if let Some(price) = reg.price_per_hour_usd {
        if !price.is_finite() || price < 0.0 {
            return Err("price_per_hour_usd must be a non-negative finite number".into());
        }
    }
    if let Some(price) = reg.machine_price_per_hour_usd {
        if !price.is_finite() || price < 0.0 {
            return Err("machine_price_per_hour_usd must be a non-negative finite number".into());
        }
    }
    if let Some(spent) = reg.spent_usd {
        if !spent.is_finite() || spent < 0.0 {
            return Err("spent_usd must be a non-negative finite number".into());
        }
    }
    if let Some(since) = reg.rented_since {
        if !since.is_finite() || since < 0.0 {
            return Err("rented_since must be a non-negative finite unix timestamp".into());
        }
    }
    if reg.allowed_runners.is_empty() {
        return Err("allowed_runners must be non-empty".into());
    }
    for r in &reg.allowed_runners {
        validate_runner_name(r)?;
    }
    if let Some(note) = &reg.note {
        if note.len() > 256 {
            return Err("note must be at most 256 bytes".into());
        }
    }
    parse_authorized_sides(peer_uid, &reg.authorized_sides)
}

/// Registers or updates an external GPU slot owned by `conn_id`.
pub fn register_gpu(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    tx: mpsc::UnboundedSender<ProviderEvent>,
    reg: ExternalGpuRegistration,
) -> Result<(), String> {
    let authorized_sides = validate_registration(peer_uid, &reg)?;
    if let Some(existing) = s.external_gpus.get(&reg.gpu_id) {
        match &existing.owner {
            ProviderOwner::Active { conn_id: owner, .. } if *owner != conn_id => {
                return Err(format!(
                    "gpu_id {:?} is already registered by another provider connection",
                    reg.gpu_id
                ));
            }
            ProviderOwner::Detached {
                peer_uid: prev_uid, ..
            } if peer_uid != 0 && *prev_uid != peer_uid => {
                return Err(format!(
                    "gpu_id {:?} belongs to uid {prev_uid} and cannot be reclaimed by uid {peer_uid}",
                    reg.gpu_id
                ));
            }
            _ => {}
        }
    }
    let (registered_at, mut telemetry) = match s.external_gpus.get(&reg.gpu_id) {
        Some(prev) => (prev.registered_at, prev.telemetry.clone()),
        None => (now_unix(), ExternalTelemetry::default()),
    };
    if reg.host_ram_used_bytes.is_some() {
        telemetry.host_ram_used_bytes = reg.host_ram_used_bytes;
    }
    if reg.host_ram_total_bytes.is_some() {
        telemetry.host_ram_total_bytes = reg.host_ram_total_bytes;
    }
    if reg.spent_usd.is_some() {
        telemetry.spent_usd = reg.spent_usd;
    }
    let gpu_id = reg.gpu_id.clone();
    let gpu = ExternalGpu {
        gpu_id: reg.gpu_id,
        provider: reg.provider,
        instance_id: reg.instance_id,
        device_ordinal: reg.device_ordinal,
        name: reg.name,
        compute_cap: reg.compute_cap,
        sm_count: reg.sm_count,
        vram_total_bytes: reg.vram_total_bytes,
        pcie_bw_gbps: reg.pcie_bw_gbps,
        price_per_hour_usd: reg.price_per_hour_usd,
        machine_price_per_hour_usd: reg.machine_price_per_hour_usd,
        host_ram_total_bytes: reg.host_ram_total_bytes,
        rented_since: reg.rented_since,
        untrusted: reg.untrusted,
        interruptible: reg.interruptible,
        prefer_busy: reg.prefer_busy,
        authorized_sides,
        allowed_runners: reg.allowed_runners,
        allowed_categories: reg.allowed_categories,
        state: reg.state,
        note: reg.note.filter(|n| !n.is_empty()),
        endpoint: reg.endpoint,
        registered_at,
        telemetry,
        owner: ProviderOwner::Active {
            conn_id,
            peer_uid,
            tx,
        },
    };
    s.external_gpus.insert(gpu_id.clone(), gpu);
    d.keep();
    eprintln!("gpu-switch: external GPU {gpu_id} registered (uid {peer_uid})");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn update_telemetry(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    gpu_id: &str,
    state: Option<ExternalGpuState>,
    gpu_util_pct: Option<u32>,
    mem_util_pct: Option<u32>,
    vram_used_bytes: Option<u64>,
    power_watts: Option<f64>,
    power_limit_watts: Option<f64>,
    temp_c: Option<u32>,
    process_count: Option<usize>,
    note: Option<String>,
    host_ram_used_bytes: Option<u64>,
    host_ram_total_bytes: Option<u64>,
    spent_usd: Option<f64>,
    machine_price_per_hour_usd: Option<f64>,
    sm_clock_mhz: Option<u32>,
    throttle_reasons: Option<u64>,
) -> Result<(), String> {
    if let Some(p) = power_watts {
        if !p.is_finite() || p < 0.0 {
            return Err("power_watts must be a non-negative finite number".into());
        }
    }
    if let Some(p) = power_limit_watts {
        if !p.is_finite() || p < 0.0 {
            return Err("power_limit_watts must be a non-negative finite number".into());
        }
    }
    if let Some(spent) = spent_usd {
        if !spent.is_finite() || spent < 0.0 {
            return Err("spent_usd must be a non-negative finite number".into());
        }
    }
    if let Some(price) = machine_price_per_hour_usd {
        if !price.is_finite() || price < 0.0 {
            return Err("machine_price_per_hour_usd must be a non-negative finite number".into());
        }
    }
    if let Some(n) = &note {
        if n.len() > 256 {
            return Err("note must be at most 256 bytes".into());
        }
    }
    let gpu = s
        .external_gpus
        .get_mut(gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {gpu_id:?}"))?;
    if gpu.active_conn() != Some(conn_id) {
        return Err(format!("external gpu_id {gpu_id:?} is owned by another connection"));
    }
    let mut persist = false;
    if let Some(new_state) = state {
        if gpu.state != new_state {
            gpu.state = new_state;
            persist = true;
        }
    }
    if let Some(price) = machine_price_per_hour_usd {
        gpu.machine_price_per_hour_usd = Some(price);
    }
    if let Some(total) = host_ram_total_bytes {
        gpu.host_ram_total_bytes = Some(total);
    }
    if let Some(n) = note {
        gpu.note = if n.is_empty() { None } else { Some(n) };
    }
    let prev_ram_used = gpu.telemetry.host_ram_used_bytes;
    let prev_ram_total = gpu.telemetry.host_ram_total_bytes;
    let prev_spent = gpu.telemetry.spent_usd;
    gpu.telemetry = ExternalTelemetry {
        gpu_util_pct,
        mem_util_pct,
        vram_used_bytes,
        power_watts,
        power_limit_watts,
        temp_c,
        sm_clock_mhz,
        throttle_reasons,
        process_count,
        last_telemetry_at: Some(now_unix()),
        host_ram_used_bytes: host_ram_used_bytes.or(prev_ram_used),
        host_ram_total_bytes: host_ram_total_bytes.or(prev_ram_total),
        spent_usd: spent_usd.or(prev_spent),
    };
    if persist {
        d.keep();
    }
    // Feed remote GPU telemetry into active job(s) running on this external GPU so `status --live`
    // renders live UTIL / MEM / POWER / SM CLOCK / throttle stats and tooltips for remote runs too.
    let has_metrics = gpu_util_pct.is_some()
        || mem_util_pct.is_some()
        || vram_used_bytes.is_some()
        || power_watts.is_some()
        || temp_c.is_some()
        || sm_clock_mhz.is_some()
        || throttle_reasons.is_some();
    if has_metrics {
        let active_keys: Vec<(Side, u64)> = s
            .jobs()
            .filter(|j| j.state == JobState::Running && j.assigned_gpu.as_deref() == Some(gpu_id))
            .map(|j| (j.side, j.id))
            .collect();
        if !active_keys.is_empty() {
            let shared = active_keys.len() > 1;
            let figures = crate::gpu::Figures {
                power_draw: power_watts,
                power_limit: power_limit_watts,
                temperature: temp_c,
                utilization: gpu_util_pct,
                memory_utilization: mem_util_pct,
                sm_clock: sm_clock_mhz,
                throttle: throttle_reasons.map(crate::gpu::throttle_reasons_from_bits),
                energy: None,
            };
            let reading = super::telemetry::Reading {
                card: &figures,
                vram: if shared { None } else { vram_used_bytes },
                sm: gpu_util_pct.unwrap_or(0),
                memory: mem_util_pct.unwrap_or(0),
                shared,
            };
            let at = super::state::monotonic_ns();
            for (side, id) in active_keys {
                if let Some(job) = s.job_mut(side, id) {
                    if let Some(window) = job.open_grant() {
                        job.telemetry
                            .observe(window, at, &reading, EXTERNAL_TELEM_MAX_GAP_NS);
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn drain_gpu(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    gpu_id: &str,
    reason: Option<String>,
) -> Result<(), String> {
    let gpu = s
        .external_gpus
        .get_mut(gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {gpu_id:?}"))?;
    if gpu.active_conn() != Some(conn_id) {
        return Err(format!("external gpu_id {gpu_id:?} is owned by another connection"));
    }
    gpu.state = ExternalGpuState::Draining;
    if let Some(why) = reason.filter(|r| !r.is_empty()) {
        gpu.note = Some(why.chars().take(256).collect());
    }
    d.keep();
    eprintln!("gpu-switch: external GPU {gpu_id} draining");
    Ok(())
}

pub fn unregister_gpu(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    gpu_id: &str,
    reason: &str,
) -> Result<(), String> {
    let owned = s
        .external_gpus
        .get(gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {gpu_id:?}"))?
        .active_conn()
        == Some(conn_id);
    if !owned {
        return Err(format!("external gpu_id {gpu_id:?} is owned by another connection"));
    }
    let why = if reason.trim().is_empty() {
        "unregistered by provider"
    } else {
        reason.trim()
    };
    remove_and_notify(d, s, gpu_id, why);
    Ok(())
}

/// Publishes or updates the live status banner for an external GPU plugin session.
/// Strictly enforces `parse_authorized_sides` fail-closed.
#[allow(clippy::too_many_arguments)]
pub fn update_plugin_status(
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    plugin_name: &str,
    watch_runners: &[String],
    state: Option<String>,
    summary: String,
    authorized_sides: &[String],
) -> Result<(), String> {
    let sides = parse_authorized_sides(peer_uid, authorized_sides)?;
    let state = match state {
        Some(st) => {
            let trimmed = st.trim();
            if trimmed.len() > 32 {
                return Err("plugin state must be at most 32 bytes".into());
            }
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        None => None,
    };
    if summary.len() > 256 {
        return Err("plugin summary must be at most 256 bytes".into());
    }
    let summary = summary.trim().to_string();
    if state.is_none() && summary.is_empty() {
        s.external_plugins.remove(&conn_id);
        return Ok(());
    }
    s.external_plugins.insert(
        conn_id,
        ExternalPlugin {
            conn_id,
            peer_uid,
            plugin: plugin_name.to_string(),
            state,
            summary,
            authorized_sides: sides,
            watch_runners: watch_runners.to_vec(),
            updated_at: now_unix(),
        },
    );
    Ok(())
}

/// Publishes, updates, or removes a plugin-owned UI tab strictly scoped by `authorized_sides`.
#[allow(clippy::too_many_arguments)]
pub fn update_plugin_tab(
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    plugin_name: &str,
    tab_id: String,
    title: String,
    authorized_sides: &[String],
    panel: Vec<String>,
    columns: Vec<PluginTableColumn>,
    running_rows: Vec<Vec<String>>,
    body_rows: Vec<Vec<String>>,
    warnings: Vec<String>,
) -> Result<(), String> {
    let tab_id = tab_id.trim().to_string();
    if tab_id.is_empty()
        || tab_id.len() > 64
        || !tab_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err("tab_id must be 1..=64 ASCII [A-Za-z0-9._-]".into());
    }
    let sides = parse_authorized_sides(peer_uid, authorized_sides)?;
    let title = title.trim().to_string();
    if title.is_empty() {
        s.external_plugin_tabs.remove(&(conn_id, tab_id));
        return Ok(());
    }
    if title.len() > 64 {
        return Err("tab title must be at most 64 bytes".into());
    }
    if panel.len() > 64 || columns.len() > 32 || running_rows.len() > 256 || body_rows.len() > 2000 || warnings.len() > 64 {
        return Err("plugin tab exceeds bounded display limits".into());
    }
    s.external_plugin_tabs.insert(
        (conn_id, tab_id.clone()),
        ExternalPluginTab {
            conn_id,
            peer_uid,
            plugin: plugin_name.to_string(),
            tab_id,
            title,
            authorized_sides: sides,
            panel,
            columns,
            running_rows,
            body_rows,
            warnings,
            updated_at: now_unix(),
        },
    );
    Ok(())
}

/// Fail-closed cleanup when a provider connection drops: immediately unregisters every GPU owned
/// by `conn_id`, clears its plugin status banner and tabs, and notifies all running jobs assigned to them.
pub fn disconnect_provider(d: &Daemon, s: &mut State, conn_id: u64) -> usize {
    s.external_plugins.remove(&conn_id);
    s.external_plugin_tabs.retain(|(owner, _), _| *owner != conn_id);
    let owned: Vec<String> = s
        .external_gpus
        .iter()
        .filter(|(_, gpu)| gpu.active_conn() == Some(conn_id))
        .map(|(id, _)| id.clone())
        .collect();
    for gpu_id in &owned {
        remove_and_notify(d, s, gpu_id, "provider connection closed");
    }
    owned.len()
}

/// Expires restored external GPUs whose provider did not reconnect within `reattach_grace_secs`.
pub fn abandon_detached(d: &Daemon, s: &mut State, now: Instant) {
    let expired: Vec<String> = s
        .external_gpus
        .iter()
        .filter(|(_, gpu)| gpu.detached_until().is_some_and(|until| until <= now))
        .map(|(id, _)| id.clone())
        .collect();
    for gpu_id in expired {
        remove_and_notify(
            d,
            s,
            &gpu_id,
            "provider did not reconnect after gpu-switch restarted",
        );
    }
}

fn remove_and_notify(d: &Daemon, s: &mut State, gpu_id: &str, reason: &str) {
    let Some(gpu) = s.external_gpus.remove(gpu_id) else {
        return;
    };
    let last_good = gpu.telemetry.last_telemetry_at.or(Some(gpu.registered_at));
    let now = now_unix();
    s.external_loss_seq = s.external_loss_seq.saturating_add(1);
    let loss = DeviceLoss {
        incarnation: d.incarnation.clone(),
        // High bit distinguishes external GPU loss sequence numbers from local card loss numbers.
        number: (1u64 << 63) | s.external_loss_seq,
        last_good_began: last_good,
        read_began: now,
        observed: now,
        published: now,
        cause: format!("external GPU {gpu_id} lost: {reason}"),
    };
    let mut affected = Vec::new();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.assigned_gpu.as_deref() != Some(gpu_id) {
            continue;
        }
        if matches!(job.state, JobState::Running | JobState::Stopping) {
            job.end_reason.get_or_insert((
                JobState::Preempted,
                format!("external GPU {gpu_id} preempted: {reason}"),
            ));
        }
        if job.device_lost(&loss) == Association::Marked {
            affected.push((job.side, job.id));
        }
    }
    for (side, id) in affected {
        if let Some(job) = s.job(side, id) {
            if let Err(error) = d.journal.device_lost(job, job.runs, &loss) {
                eprintln!("gpu-queue: {error}");
            }
        }
    }
    d.keep();
    eprintln!("gpu-switch: external GPU {gpu_id} unregistered ({reason})");
}

/// Emits `ProviderEvent::JobAssigned` if `gpu_id` is currently registered.
pub fn notify_assigned(s: &State, gpu_id: &str, handle: &str, mode: Mode, vram: u64) {
    if let Some(gpu) = s.external_gpus.get(gpu_id) {
        gpu.send(ProviderEvent::JobAssigned {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            mode,
            vram,
        });
    }
}

/// Emits `ProviderEvent::JobReleased` if `gpu_id` is currently registered.
pub fn notify_released(s: &State, gpu_id: &str, handle: &str, state: JobState) {
    if let Some(gpu) = s.external_gpus.get(gpu_id) {
        gpu.send(ProviderEvent::JobReleased {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            state,
        });
    }
}

/// Chooses the best matching free external GPU for `job`.
/// When `prefer_busy_only` is true, considers only `prefer_busy` external GPUs.
/// Deterministic tie-break: `prefer_busy` first, then lower `price_per_hour_usd` (if set), then `gpu_id`.
pub fn pick_external_gpu(s: &State, job: &Job, prefer_busy_only: bool) -> Option<String> {
    s.external_gpus
        .values()
        .filter(|gpu| !prefer_busy_only || gpu.prefer_busy)
        .filter(|gpu| gpu.matches_job(job) && gpu.room_fits(s, job))
        .min_by(|a, b| {
            b.prefer_busy
                .cmp(&a.prefer_busy)
                .then_with(|| {
                    let pa = a.price_per_hour_usd.unwrap_or(f64::INFINITY);
                    let pb = b.price_per_hour_usd.unwrap_or(f64::INFINITY);
                    pa.total_cmp(&pb)
                })
                .then_with(|| a.gpu_id.cmp(&b.gpu_id))
        })
        .map(|gpu| gpu.gpu_id.clone())
}

/// Human-readable wait reason for a job that cannot run on the local GPU (`allow_local == false`).
pub fn external_wait_reason(s: &State, job: &Job) -> String {
    let runner = job
        .spec
        .execution_target
        .as_ref()
        .and_then(|t| t.runner.as_deref())
        .unwrap_or("external");
    if let Some(pin) = job
        .spec
        .execution_target
        .as_ref()
        .and_then(|t| t.gpu_id.as_deref())
    {
        return match s.external_gpus.get(pin) {
            Some(gpu) if gpu.authorized_sides.contains(&job.side) => {
                if !gpu.state.admits_new() {
                    format!("waiting for external GPU {pin} (state: {})", gpu.state.as_str())
                } else {
                    format!("waiting for external GPU {pin} to become free")
                }
            }
            _ => format!("waiting for external GPU {pin} to register"),
        };
    }
    let any_matching = s.external_gpus.values().any(|gpu| gpu.matches_job(job));
    if any_matching {
        format!("waiting for a matching external GPU ({runner}) to become free")
    } else {
        format!("waiting for a matching external GPU ({runner}) to register")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ExecutionTarget;

    #[test]
    fn authorized_sides_enforces_peer_uid_boundary() {
        assert_eq!(
            parse_authorized_sides(1000, &[]).unwrap(),
            BTreeSet::from([Side::Host(1000)])
        );
        assert_eq!(
            parse_authorized_sides(1000, &["self".into(), "host:1000".into()]).unwrap(),
            BTreeSet::from([Side::Host(1000)])
        );
        assert!(parse_authorized_sides(1000, &["host:1001".into()]).is_err());
        assert!(parse_authorized_sides(1000, &["container".into()]).is_err());
        assert!(parse_authorized_sides(1000, &["sirati".into()]).is_err());
        assert_eq!(
            parse_authorized_sides(0, &["host:1000".into(), "container".into()]).unwrap(),
            BTreeSet::from([Side::Host(1000), Side::Container])
        );
    }

    #[test]
    fn execution_target_validation_catches_contradictions() {
        assert!(ExecutionTarget::default().validate().is_ok());
        assert!(ExecutionTarget {
            allow_local: false,
            allow_external: false,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ExecutionTarget {
            allow_external: true,
            runner: None,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ExecutionTarget {
            allow_external: true,
            runner: Some("opsec".into()),
            min_compute_cap: Some([9, 0]),
            exact_compute_cap: Some([8, 9]),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ExecutionTarget {
            allow_local: true,
            allow_external: true,
            runner: Some("opsec".into()),
            gpu_id: Some("vast-1:0".into()),
            ..Default::default()
        }
        .validate()
        .is_err());
        let ok = ExecutionTarget {
            allow_local: false,
            allow_external: true,
            runner: Some("opsec".into()),
            gpu_id: Some("vast-1:0".into()),
            min_pcie_bw_gbps: Some(16.0),
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
        assert!(ok.effective_prefer_external());
    }

    #[test]
    fn compute_demand_ignores_opsec_runner_jobs_with_explicit_no_opsec() {
        use std::collections::BTreeMap;
        use std::time::Duration;
        use crate::switch::state::{Conn, Job, SideJobs};
        use crate::protocol::{JobSpec, Mode, Placement};

        let mut s = State::new(Duration::from_secs(1), false);
        let side = Side::Host(1000);
        let mut jobs = BTreeMap::new();
        let make_job = |id: u64, target: ExecutionTarget| Job {
            gpu_start: None,
            retention: None,
            settled_vram: None,
            terminal_status: None,
            violations: Vec::new(),
            alerts: Vec::new(),
            alerts_fired: Default::default(),
            pending_alerts: Vec::new(),
            train_efficiency_checked: false,
            alert_batch_flushed_run: 0,
            main_phase_started_at: None,
            run_telem_baseline_secs: 0.0,
            lineage: Vec::new(),
            boosted_nice: Default::default(),
            device_lost: Vec::new(),
            gpu_processes: Vec::new(),
            host_memory_used_bytes: None,
            ready_memory: None,
            cpu_cores: None,
            timing: None,
            telemetry: Default::default(),
            id,
            handle: format!("s{id}"),
            side,
            spec: JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category: crate::protocol::Category::Test,
                cooperative: false,
                priority: 0,
                max_priority: None,
                max_runtime_secs: None,
                expected_runtime_secs: None,
                watchdog: crate::protocol::WatchdogPolicy::Standard,
                share: None,
                turn_secs: None,
                idle_only: false,
                idle_dwell_secs: None,
                prepare_lead_secs: None,
                startup: None,
                host_memory_bytes: None,
                agent_id: None,
                identity: None,
                cluster: None,
                mean_power_alert_watts: None,
                mean_usage_alert_percent: None,
                execution_target: Some(target),
            },
            share: "host-1000".into(),
            cmd: Vec::new(),
            label: None,
            group: None,
            lease: true,
            token: String::new(),
            cwd: String::new(),
            log: String::new(),
            state: JobState::Queued,
            exit_code: None,
            signal: None,
            error: None,
            runner_pid: 1,
            pid_inner: None,
            pid_host: Some(1),
            submitted_at: 0.0,
            started_at: None,
            finished_at: None,
            archived: false,
            entered_ns: id,
            key: Placement { class: 1, ns: id },
            requeued: false,
            runs: 0,
            admitted_at: None,
            yield_sent: false,
            end_reason: None,
            police: Default::default(),
            shutdown_grace_secs: None,
            shutdown: None,
            process_started: None,
            kill: None,
            departing: false,
            place: None,
            reason: None,
            blocker: None,
            transferred_from: None,
            assigned_gpu: None,
            turn_receipts: Vec::new(),
            archived_receipts: 0,
            train_efficiency: Default::default(),
            cached_terminal_json: None,
            conn: Conn::Detached {
                until: std::time::Instant::now() + std::time::Duration::from_secs(60),
            },
        };
        jobs.insert(
            1,
            make_job(
                1,
                ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(false),
                    ..Default::default()
                },
            ),
        );
        jobs.insert(
            2,
            make_job(
                2,
                ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    ..Default::default()
                },
            ),
        );
        s.sides.insert(
            side,
            SideJobs {
                prefix: "s".into(),
                next_id: 3,
                jobs,
            },
        );
        let demand = compute_demand(&s, side, &["opsec".into()]);
        assert_eq!(demand.eligible_queued, 1);
    }
}

