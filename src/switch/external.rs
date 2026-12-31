//! External GPU provider registry, ACL enforcement, uniform GPU hardware affinity matching,
//! shared-account budget/runway gating, per-process remote telemetry projection, secondary-queue
//! bidirectional relay, and fail-closed loss notifications (`external_gpu_protocol: 2`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::protocol::{
    format_machine_id, infer_gpu_class, normalize_gpu_class, now_unix, validate_gpu_id_token,
    AlertKind, Category, ClassDemand, DeviceLoss, ExternalDiskInfo, ExternalGpuJobSummary,
    ExternalGpuProcess, ExternalGpuRegistration, ExternalGpuState, ExternalGpuTelemetryUpdate,
    ExternalGpuView, ExternalJobAction, ExternalJobEvent, ExternalJobSignal,
    ExternalPluginStatusUpdate, ExternalPluginTabUpdate, ExternalPluginView, GpuAssignment,
    GpuHardwareProfile, GpuLocation, JobAlert, JobState, MachineBilling, Mode, PluginTabView,
    PluginTableColumn, PluginTooltip, ProviderEvent, Sig, DEFAULT_RELOAD_GRACE_SECS,
    MAX_RELOAD_GRACE_SECS, QUEUED_JOB_HANDOVER_FLOOR_SECS,
};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Association, Job, JobGpuProcess, Party, Side, State};

const MIB: u64 = 1 << 20;

/// Why an external GPU slot is currently detached waiting for provider reconnect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetachedReason {
    /// Restored from `state.json` after a smooth `gpu-switch` restart.
    DaemonRestart,
    /// Provider explicitly invoked `PrepareReload` before disconnecting for a hot-swap.
    ProviderReload,
}

/// Live ownership of a registered external GPU slot.
pub enum ProviderOwner {
    Active {
        conn_id: u64,
        peer_uid: u32,
        tx: mpsc::UnboundedSender<ProviderEvent>,
    },
    /// Temporarily detached during a smooth `gpu-switch` restart or graceful provider reload;
    /// waiting for the provider to reclaim ownership via `register_gpu` before `until`.
    Detached {
        peer_uid: u32,
        until: Instant,
        reason: DetachedReason,
        /// Events (`JobReleased`, `JobSignal`, `ReleaseRental`) emitted while detached and
        /// replayed in order as soon as the provider reclaims this slot via `register_gpu`.
        pending_events: Vec<ProviderEvent>,
        /// True if `notify_released` transitioned this slot into `Cleaning` while detached;
        /// stops a stale `state: Ready` re-registration from bypassing post-job cleanup.
        entered_cleaning: bool,
        /// True if rental governance transitioned this slot into `Draining` while detached;
        /// stops a stale `state: Ready` re-registration from reviving a releasing rental.
        entered_draining: bool,
    },
}

/// Latest live telemetry and process snapshot reported by the provider for one external GPU.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_mj: Option<u64>,
    pub process_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processes: Vec<ExternalGpuProcess>,
    pub last_telemetry_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_cpu_cores: Option<f64>,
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
    pub running_tooltips: Vec<Option<PluginTooltip>>,
    pub body_tooltips: Vec<Option<PluginTooltip>>,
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
            running_tooltips: self.running_tooltips.clone(),
            body_tooltips: self.body_tooltips.clone(),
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

/// One registered external GPU slot (e.g. `colab-g4:0`, `vast-12345:0`, `lan-box2:0`).
pub struct ExternalGpu {
    pub gpu_id: String,
    pub provider: String,
    pub instance_id: String,
    pub device_ordinal: u32,
    pub name: String,
    pub gpu_class: String,
    pub compute_cap: [u32; 2],
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    pub pcie_bw_gbps: Option<f64>,
    pub pci_gen: Option<u32>,
    pub gpu_lanes: Option<u32>,
    pub country_code: Option<String>,
    pub region: Option<String>,
    pub billing: Option<MachineBilling>,
    pub host_ram_total_bytes: Option<u64>,
    pub rented_since: Option<f64>,
    pub provision_started_at: Option<f64>,
    pub owner_agent_id: Option<String>,
    pub max_runtime_secs: Option<u64>,
    pub max_runtime_grace_secs: Option<u64>,
    pub idle_timeout_secs: Option<u64>,
    pub idle_warn_secs: Option<u64>,
    pub idle_warn_repeat_secs: Option<u64>,
    pub idle_notify_agents: Vec<String>,
    pub observe_only: bool,
    pub trusted: bool,
    pub interruptible: bool,
    pub prefer_busy: bool,
    pub verify_on_release: bool,
    pub authorized_sides: BTreeSet<Side>,
    pub allowed_runners: Vec<String>,
    pub allowed_categories: Option<Vec<Category>>,
    pub state: ExternalGpuState,
    pub note: Option<String>,
    pub endpoint: serde_json::Value,
    pub registered_at: f64,
    /// Wall Unix timestamp when this slot entered `Cleaning` (for bounded 60s stall watchdog).
    pub cleaning_since_ts: Option<f64>,
    /// Monotonic timestamp when this Ready slot became empty with no normal waiters (for external idle-only filler dwell).
    pub idle_since: Option<Instant>,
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
    #[serde(default)]
    pub gpu_class: String,
    pub compute_cap: [u32; 2],
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    pub pcie_bw_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_gen: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_lanes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub country_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing: Option<MachineBilling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rented_since: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provision_started_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_grace_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_repeat_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub idle_notify_agents: Vec<String>,
    #[serde(default)]
    pub observe_only: bool,
    #[serde(default)]
    pub trusted: bool,
    pub interruptible: bool,
    pub prefer_busy: bool,
    #[serde(default)]
    pub verify_on_release: bool,
    pub authorized_sides: BTreeSet<Side>,
    pub allowed_runners: Vec<String>,
    pub allowed_categories: Option<Vec<Category>>,
    pub state: ExternalGpuState,
    pub note: Option<String>,
    pub endpoint: serde_json::Value,
    pub registered_at: f64,
    pub telemetry: ExternalTelemetry,
    pub peer_uid: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_events: Vec<ProviderEvent>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub entered_cleaning: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub entered_draining: bool,
}

fn format_bytes_short(bytes: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    if bytes >= 1u64 << 30 {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else {
        format!("{} MiB", bytes / MIB)
    }
}

fn format_secs_short(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    if total >= 3_600 {
        format!("{}h{:02}m", total / 3_600, (total % 3_600) / 60)
    } else if total >= 60 {
        format!("{}m{:02}s", total / 60, total % 60)
    } else {
        format!("{total}s")
    }
}

/// Uniform GPU hardware & trust affinity check enforced identically for BOTH the local GPU and
/// every external GPU, operating on a `JobSpec` directly (used by both live jobs and deferred work).
pub fn match_gpu_hardware_spec(
    gpu: &GpuHardwareProfile,
    spec: &crate::protocol::JobSpec,
) -> Result<(), String> {
    let is_opsec = spec
        .execution_target
        .as_ref()
        .is_some_and(|t| t.effective_opsec());
    if !gpu.trusted && !is_opsec {
        return Err(format!("untrusted GPU {} requires --opsec", gpu.gpu_id));
    }
    let allow_interruptible = spec
        .execution_target
        .as_ref()
        .map_or(spec.category != Category::Train, |t| {
            t.effective_allow_interruptible(spec.category)
        });
    if gpu.interruptible && !allow_interruptible {
        return Err(format!(
            "interruptible GPU {} disallowed for {} job (pass --allow-interruptible to override)",
            gpu.gpu_id,
            spec.category.as_str()
        ));
    }
    let allow_china = spec
        .execution_target
        .as_ref()
        .is_some_and(|t| t.effective_allow_china(spec.category));
    if crate::protocol::is_china_location(gpu.country_code.as_deref(), gpu.region.as_deref())
        && !allow_china
    {
        return Err(format!(
            "GPU {} is in China ({}); requires --category inference --allow-china",
            gpu.gpu_id,
            gpu.region
                .as_deref()
                .or(gpu.country_code.as_deref())
                .unwrap_or("CN")
        ));
    }
    let min_target = spec
        .execution_target
        .as_ref()
        .and_then(|t| t.min_vram_bytes)
        .unwrap_or(0);
    let req_vram = spec.vram.max(min_target);
    if req_vram > 0 && gpu.vram_total_bytes > 0 && gpu.vram_total_bytes < req_vram {
        return Err(format!(
            "requires {} VRAM, GPU {} ({}) has {}",
            format_bytes_short(req_vram),
            gpu.gpu_id,
            gpu.gpu_class,
            format_bytes_short(gpu.vram_total_bytes)
        ));
    }
    let Some(target) = spec.execution_target.as_ref() else {
        return Ok(());
    };
    if let Some(pin) = &target.gpu_id {
        if pin != &gpu.gpu_id {
            return Err(format!("pinned to GPU {pin}"));
        }
    }
    if !target.allowed_gpu_classes.is_empty() {
        let gpu_norm = normalize_gpu_class(&gpu.gpu_class);
        let matches_any = target
            .allowed_gpu_classes
            .iter()
            .any(|allowed| normalize_gpu_class(allowed) == gpu_norm);
        if !matches_any {
            return Err(format!(
                "GPU class {} not in allowed [{}]",
                gpu_norm,
                target
                    .allowed_gpu_classes
                    .iter()
                    .map(|c| normalize_gpu_class(c))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    if !target.allowed_compute_caps.is_empty() {
        let ok = gpu
            .compute_cap
            .is_some_and(|cc| target.allowed_compute_caps.contains(&cc));
        if !ok {
            let have = gpu
                .compute_cap
                .map(|cc| format!("{}.{}", cc[0], cc[1]))
                .unwrap_or_else(|| "unknown".into());
            let want = target
                .allowed_compute_caps
                .iter()
                .map(|cc| format!("{}.{}", cc[0], cc[1]))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!("compute cap {have} not in allowed [{want}]"));
        }
    }
    if let Some(min_cc) = target.min_compute_cap {
        if !gpu.compute_cap.is_some_and(|cc| cc >= min_cc) {
            let have = gpu
                .compute_cap
                .map(|cc| format!("{}.{}", cc[0], cc[1]))
                .unwrap_or_else(|| "unknown".into());
            return Err(format!(
                "compute cap {have} < required {}.{}",
                min_cc[0], min_cc[1]
            ));
        }
    }
    if let Some(exact_cc) = target.exact_compute_cap {
        if gpu.compute_cap != Some(exact_cc) {
            let have = gpu
                .compute_cap
                .map(|cc| format!("{}.{}", cc[0], cc[1]))
                .unwrap_or_else(|| "unknown".into());
            return Err(format!(
                "compute cap {have} != required {}.{}",
                exact_cc[0], exact_cc[1]
            ));
        }
    }
    if let Some(min_sm) = target.min_sm_count {
        if !gpu.sm_count.is_some_and(|sm| sm >= min_sm) {
            return Err(format!(
                "SM count {:?} < required {min_sm}",
                gpu.sm_count
            ));
        }
    }
    if let Some(max_sm) = target.max_sm_count {
        if !gpu.sm_count.is_some_and(|sm| sm <= max_sm) {
            return Err(format!(
                "SM count {:?} > max {max_sm}",
                gpu.sm_count
            ));
        }
    }
    if let Some(min_bw) = target.min_pcie_bw_gbps {
        if !gpu.pcie_bw_gbps.is_some_and(|bw| bw >= min_bw) {
            return Err(format!(
                "PCIe bandwidth {:?} GB/s < required {min_bw:.1} GB/s",
                gpu.pcie_bw_gbps
            ));
        }
    }
    if let Some(min_gen) = target.min_pci_gen {
        if !gpu.pci_gen.is_some_and(|g| g >= min_gen) {
            return Err(format!(
                "PCIe gen {:?} < required Gen{min_gen}",
                gpu.pci_gen
            ));
        }
    }
    if let Some(min_lanes) = target.min_gpu_lanes {
        if !gpu.gpu_lanes.is_some_and(|l| l >= min_lanes) {
            return Err(format!(
                "PCIe width {:?} < required x{min_lanes}",
                gpu.gpu_lanes
            ));
        }
    }
    if let Some(min_ram) = target.min_host_ram_bytes.filter(|&b| b > 0) {
        if !gpu.host_ram_total_bytes.is_some_and(|r| r >= min_ram) {
            return Err(format!(
                "host RAM {} < required {}",
                gpu.host_ram_total_bytes
                    .map(format_bytes_short)
                    .unwrap_or_else(|| "unknown".into()),
                format_bytes_short(min_ram)
            ));
        }
    }
    if let Some(sub) = &target.gpu_name_contains {
        if !gpu
            .name
            .to_ascii_lowercase()
            .contains(&sub.to_ascii_lowercase())
        {
            return Err(format!("GPU name {:?} does not match {:?}", gpu.name, sub));
        }
    }
    Ok(())
}

/// Uniform GPU hardware & trust affinity check enforced identically for BOTH the local GPU and
/// every external GPU.
pub fn match_gpu_hardware(gpu: &GpuHardwareProfile, job: &Job) -> Result<(), String> {
    match_gpu_hardware_spec(gpu, &job.spec)
}

/// Builds the `GpuHardwareProfile` of the local GPU from its latest NVML sample (`None` if no sample yet).
pub fn local_hardware_profile(s: &State) -> Option<GpuHardwareProfile> {
    let sample = s.view.card.sample()?;
    let total_bytes = sample
        .first_memory
        .map(|(total, _, _)| total)
        .or_else(|| sample.memory.map(|(total, _)| total))
        .unwrap_or_else(|| sample.card.memory_total_mib.saturating_mul(MIB));
    let gpu_class = sample
        .card
        .gpu_class
        .clone()
        .or_else(|| infer_gpu_class(&sample.card.name))
        .unwrap_or_else(|| "local".into());
    Some(GpuHardwareProfile {
        gpu_id: "local".into(),
        name: sample.card.name.clone(),
        gpu_class,
        compute_cap: sample.card.compute_cap,
        sm_count: sample.card.sm_count,
        vram_total_bytes: total_bytes,
        pcie_bw_gbps: sample.card.pcie_bw_gbps,
        pci_gen: sample.card.pci_gen,
        gpu_lanes: sample.card.gpu_lanes,
        host_ram_total_bytes: super::preparation::read_local_total_ram_bytes(),
        trusted: true,
        interruptible: false,
        country_code: None,
        region: None,
    })
}

/// Checks whether `job` satisfies the local GPU's hardware profile (returns `Ok(())` when no local
/// NVML sample has arrived yet so card-pending handling runs normally).
pub fn local_hardware_match(s: &State, job: &Job) -> Result<(), String> {
    let Some(local) = local_hardware_profile(s) else {
        return Ok(());
    };
    match_gpu_hardware(&local, job)
}

/// True when `job` both permits local execution (`allow_local`) and matches the local GPU's
/// hardware profile (`local_hardware_match`). When false, the job cannot run locally on this host
/// and is treated identically to an external-only (`!allow_local`) job.
pub fn local_eligible(s: &State, job: &Job) -> bool {
    job.allows_local() && local_hardware_match(s, job).is_ok()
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

    /// Sends `event` immediately while `Active`, or buffers it on `Detached` so it replays in
    /// order as soon as the restarted provider reclaims this slot via `register_gpu`.
    pub fn send_or_buffer(&mut self, event: ProviderEvent) {
        match &mut self.owner {
            ProviderOwner::Active { tx, .. } => {
                let _ = tx.send(event);
            }
            ProviderOwner::Detached { pending_events, .. } => {
                pending_events.push(event);
            }
        }
    }

    /// Marks a detached slot as having entered `Draining` via rental governance while offline so
    /// a stale `state: Ready` re-registration cannot revive it.
    pub fn mark_detached_draining(&mut self) {
        if let ProviderOwner::Detached {
            entered_draining, ..
        } = &mut self.owner
        {
            *entered_draining = true;
        }
    }

    pub fn hardware_profile(&self) -> GpuHardwareProfile {
        GpuHardwareProfile {
            gpu_id: self.gpu_id.clone(),
            name: self.name.clone(),
            gpu_class: self.gpu_class.clone(),
            compute_cap: Some(self.compute_cap),
            sm_count: self.sm_count,
            vram_total_bytes: self.vram_total_bytes,
            pcie_bw_gbps: self.pcie_bw_gbps,
            pci_gen: self.pci_gen,
            gpu_lanes: self.gpu_lanes,
            host_ram_total_bytes: self
                .telemetry
                .host_ram_total_bytes
                .or(self.host_ram_total_bytes),
            trusted: self.trusted,
            interruptible: self.interruptible,
            country_code: self.country_code.clone(),
            region: self.region.clone(),
        }
    }

    pub fn machine_id(&self) -> String {
        format_machine_id(&self.provider, &self.instance_id)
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
        let (pending_events, entered_cleaning, entered_draining) = match &self.owner {
            ProviderOwner::Active { .. } => (Vec::new(), false, false),
            ProviderOwner::Detached {
                pending_events,
                entered_cleaning,
                entered_draining,
                ..
            } => (
                pending_events.clone(),
                *entered_cleaning,
                *entered_draining,
            ),
        };
        SavedExternalGpu {
            gpu_id: self.gpu_id.clone(),
            provider: self.provider.clone(),
            instance_id: self.instance_id.clone(),
            device_ordinal: self.device_ordinal,
            name: self.name.clone(),
            gpu_class: self.gpu_class.clone(),
            compute_cap: self.compute_cap,
            sm_count: self.sm_count,
            vram_total_bytes: self.vram_total_bytes,
            pcie_bw_gbps: self.pcie_bw_gbps,
            pci_gen: self.pci_gen,
            gpu_lanes: self.gpu_lanes,
            country_code: self.country_code.clone(),
            region: self.region.clone(),
            billing: self.billing.clone(),
            host_ram_total_bytes: self.host_ram_total_bytes,
            rented_since: self.rented_since,
            provision_started_at: self.provision_started_at,
            owner_agent_id: self.owner_agent_id.clone(),
            max_runtime_secs: self.max_runtime_secs,
            max_runtime_grace_secs: self.max_runtime_grace_secs,
            idle_timeout_secs: self.idle_timeout_secs,
            idle_warn_secs: self.idle_warn_secs,
            idle_warn_repeat_secs: self.idle_warn_repeat_secs,
            idle_notify_agents: self.idle_notify_agents.clone(),
            observe_only: self.observe_only,
            trusted: self.trusted,
            interruptible: self.interruptible,
            prefer_busy: self.prefer_busy,
            verify_on_release: self.verify_on_release,
            authorized_sides: self.authorized_sides.clone(),
            allowed_runners: self.allowed_runners.clone(),
            allowed_categories: self.allowed_categories.clone(),
            state: self.state,
            note: self.note.clone(),
            endpoint: self.endpoint.clone(),
            registered_at: self.registered_at,
            telemetry: self.telemetry.clone(),
            peer_uid: self.peer_uid(),
            pending_events,
            entered_cleaning,
            entered_draining,
        }
    }

    pub fn restore(saved: SavedExternalGpu, until: Instant) -> Self {
        let gpu_class = if saved.gpu_class.trim().is_empty() {
            infer_gpu_class(&saved.name).unwrap_or_else(|| "unknown".into())
        } else {
            normalize_gpu_class(&saved.gpu_class)
        };
        Self {
            gpu_id: saved.gpu_id,
            provider: saved.provider,
            instance_id: saved.instance_id,
            device_ordinal: saved.device_ordinal,
            name: saved.name,
            gpu_class,
            compute_cap: saved.compute_cap,
            sm_count: saved.sm_count,
            vram_total_bytes: saved.vram_total_bytes,
            pcie_bw_gbps: saved.pcie_bw_gbps,
            pci_gen: saved.pci_gen,
            gpu_lanes: saved.gpu_lanes,
            country_code: saved.country_code,
            region: saved.region,
            billing: saved.billing,
            host_ram_total_bytes: saved.host_ram_total_bytes,
            rented_since: saved.rented_since,
            provision_started_at: saved.provision_started_at,
            owner_agent_id: saved.owner_agent_id,
            max_runtime_secs: saved.max_runtime_secs,
            max_runtime_grace_secs: saved.max_runtime_grace_secs,
            idle_timeout_secs: saved.idle_timeout_secs,
            idle_warn_secs: saved.idle_warn_secs,
            idle_warn_repeat_secs: saved.idle_warn_repeat_secs,
            idle_notify_agents: saved.idle_notify_agents,
            observe_only: saved.observe_only,
            trusted: saved.trusted,
            interruptible: saved.interruptible,
            prefer_busy: saved.prefer_busy,
            verify_on_release: saved.verify_on_release,
            authorized_sides: saved.authorized_sides,
            allowed_runners: saved.allowed_runners,
            allowed_categories: saved.allowed_categories,
            state: saved.state,
            note: saved.note,
            endpoint: saved.endpoint,
            registered_at: saved.registered_at,
            cleaning_since_ts: (saved.state == ExternalGpuState::Cleaning).then(now_unix),
            idle_since: None,
            telemetry: saved.telemetry,
            owner: ProviderOwner::Detached {
                peer_uid: saved.peer_uid,
                until,
                reason: DetachedReason::DaemonRestart,
                pending_events: saved.pending_events,
                entered_cleaning: saved.entered_cleaning,
                entered_draining: saved.entered_draining,
            },
        }
    }

    /// Computes maximum remaining runtime in seconds for this machine's billing account,
    /// accounting for total burn rate across all active machines sharing `(provider, account, unit)`.
    /// Returns `None` for owned/unmetered machines (`billing: None`), unbounded accounts
    /// (`remaining_budget: None`), or zero-rate machines.
    pub fn effective_max_runtime_remaining_secs(&self, s: &State) -> Option<f64> {
        let billing = self.billing.as_ref()?;
        let own_rem = billing.remaining_budget?;
        if billing.cost_per_hour <= 0.0 {
            return None;
        }
        // Deduplicate by `(provider, instance_id)` so a 2-GPU machine's machine-level rate counts once.
        let mut by_machine: BTreeMap<(&str, &str), (f64, Option<f64>)> = BTreeMap::new();
        for g in s.external_gpus.values() {
            if g.active_conn().is_none() {
                continue;
            }
            let Some(b) = g.billing.as_ref() else {
                continue;
            };
            if g.provider == self.provider
                && b.account == billing.account
                && b.unit == billing.unit
            {
                by_machine
                    .entry((g.provider.as_str(), g.instance_id.as_str()))
                    .and_modify(|(rate, rem)| {
                        *rate = (*rate).max(b.cost_per_hour);
                        if let Some(r) = b.remaining_budget {
                            *rem = Some(rem.map_or(r, |cur| cur.min(r)));
                        }
                    })
                    .or_insert((b.cost_per_hour, b.remaining_budget));
            }
        }
        if by_machine.is_empty() {
            return billing.max_runtime_remaining_secs();
        }
        let total_rate: f64 = by_machine.values().map(|(r, _)| *r).sum();
        let min_rem = by_machine
            .values()
            .filter_map(|(_, rem)| *rem)
            .fold(own_rem, f64::min);
        if total_rate <= 0.0 {
            return None;
        }
        Some((min_rem.max(0.0) / total_rate) * 3600.0)
    }

    /// True if this GPU's remaining payment-account budget can accommodate `job`'s declared runtime.
    pub fn fits_budget(&self, s: &State, job: &Job) -> Result<(), String> {
        let Some(max_rem) = self.effective_max_runtime_remaining_secs(s) else {
            return Ok(());
        };
        let account = self
            .billing
            .as_ref()
            .map(|b| b.account.as_str())
            .unwrap_or("account");
        if max_rem <= 0.0 {
            return Err(format!(
                "remaining budget exhausted on {} ({account})",
                self.gpu_id
            ));
        }
        if let Some(req) = job.budget_runtime_secs() {
            if (req as f64) > max_rem {
                return Err(format!(
                    "expected runtime ({}) exceeds remaining budget on {} ({} left on {account})",
                    format_secs_short(req as f64),
                    self.gpu_id,
                    format_secs_short(max_rem),
                ));
            }
        }
        Ok(())
    }

    /// True if this GPU satisfies a `JobSpec`'s ACL, runner, category, trust/OpSec, and hardware constraints
    /// (independent of current GPU state, occupancy, or remaining budget).
    pub fn matches_spec_constraints(&self, side: Side, spec: &crate::protocol::JobSpec) -> bool {
        if !self.authorized_sides.contains(&side) {
            return false;
        }
        let Some(target) = spec.execution_target.as_ref() else {
            return false;
        };
        if !target.allow_external {
            return false;
        }
        let wildcard_runner = self.allowed_runners.iter().any(|r| r == "*");
        if !wildcard_runner {
            let Some(runner) = target.runner.as_deref() else {
                return false;
            };
            if !self.allowed_runners.iter().any(|allowed| allowed == runner) {
                return false;
            }
        }
        if let Some(cats) = &self.allowed_categories {
            if !cats.contains(&spec.category) {
                return false;
            }
        }
        match_gpu_hardware_spec(&self.hardware_profile(), spec).is_ok()
    }

    /// True if this GPU satisfies the job's ACL, runner, category, trust/OpSec, and hardware constraints
    /// (independent of current GPU state, occupancy, or remaining budget).
    pub fn matches_job_constraints(&self, job: &Job) -> bool {
        self.matches_spec_constraints(job.side, &job.spec)
    }

    /// True if this GPU slot is live (`Ready` + active provider connection), satisfies constraints,
    /// and has sufficient remaining budget for `job` (ignoring current occupancy).
    pub fn matches_job(&self, s: &State, job: &Job) -> bool {
        self.state.admits_new()
            && self.active_conn().is_some()
            && self.matches_job_constraints(job)
            && self.fits_budget(s, job).is_ok()
    }

    /// True if this slot marks itself as observe-only (monitoring an externally managed
    /// machine that will not accept queued work directly and detaches on release).
    pub fn is_observe_only(&self) -> bool {
        self.observe_only
            || self
                .endpoint
                .get("observe_only")
                .and_then(|v| v.as_bool())
                == Some(true)
    }

    /// True when a `Provisioning` external GPU should accept lookahead preparation while booting.
    /// Defaults to true unless `endpoint.observe_only == true` or
    /// `endpoint.allow_provisioning_lookahead == false`.
    pub fn allows_provisioning_lookahead(&self) -> bool {
        !self.is_observe_only()
            && self
                .endpoint
                .get("allow_provisioning_lookahead")
                .and_then(|v| v.as_bool())
                != Some(false)
    }

    /// True when this GPU slot is connected and eligible to wake queued places ahead of admission:
    /// `Ready`, `Cleaning`, or an actively booting non-observe-only `Provisioning` slot.
    pub fn accepts_lookahead_now(&self) -> bool {
        self.active_conn().is_some()
            && !self.is_observe_only()
            && (self.state.accepts_lookahead()
                || (self.state == ExternalGpuState::Provisioning
                    && self.allows_provisioning_lookahead()))
    }

    /// True if this GPU slot is warm or booting (`Ready`, `Cleaning`, or non-observe-only
    /// `Provisioning` with an active connection), satisfies constraints, and has sufficient
    /// remaining budget for `job`.
    pub fn matches_lookahead(&self, s: &State, job: &Job) -> bool {
        self.accepts_lookahead_now()
            && self.matches_job_constraints(job)
            && self.fits_budget(s, job).is_ok()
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
                    opsec: j.is_opsec(),
                }
            })
            .collect();
        let gov = s
            .rental_gov
            .get(&(self.provider.clone(), self.instance_id.clone()));
        ExternalGpuView {
            gpu_id: self.gpu_id.clone(),
            provider: self.provider.clone(),
            instance_id: self.instance_id.clone(),
            machine_alias: s
                .machine_aliases
                .get_alias(&self.provider, &self.instance_id)
                .map(str::to_string),
            device_ordinal: self.device_ordinal,
            name: self.name.clone(),
            gpu_class: self.gpu_class.clone(),
            compute_cap: self.compute_cap,
            sm_count: self.sm_count,
            vram_total_bytes: self.vram_total_bytes,
            vram_reserved_bytes: self.reserved_vram_bytes(s),
            pcie_bw_gbps: self.pcie_bw_gbps,
            pci_gen: self.pci_gen,
            gpu_lanes: self.gpu_lanes,
            country_code: self.country_code.clone(),
            region: self.region.clone(),
            billing: self.billing.clone(),
            max_runtime_remaining_secs: self.effective_max_runtime_remaining_secs(s),
            host_ram_total_bytes: self
                .telemetry
                .host_ram_total_bytes
                .or(self.host_ram_total_bytes),
            host_ram_used_bytes: self.telemetry.host_ram_used_bytes,
            host_cpu_cores: self.telemetry.host_cpu_cores,
            rented_since: self.rented_since,
            trusted: self.trusted,
            interruptible: self.interruptible,
            prefer_busy: self.prefer_busy,
            verify_on_release: self.verify_on_release,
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
            energy_mj: self.telemetry.energy_mj,
            process_count: self
                .telemetry
                .process_count
                .or_else(|| (!self.telemetry.processes.is_empty()).then_some(self.telemetry.processes.len())),
            processes: self.telemetry.processes.clone(),
            note: self.note.clone(),
            registered_at: self.registered_at,
            last_telemetry_at: self.telemetry.last_telemetry_at,
            owner_agent_id: gov
                .and_then(|g| g.owner_agent_id.clone())
                .or_else(|| self.owner_agent_id.clone()),
            max_runtime_secs: gov
                .and_then(|g| g.max_runtime_secs)
                .or(self.max_runtime_secs),
            max_runtime_grace_secs: gov
                .and_then(|g| g.max_runtime_grace_secs)
                .or(self.max_runtime_grace_secs),
            deadline_at: gov.and_then(|g| g.deadline_at),
            idle_timeout_secs: gov
                .and_then(|g| g.idle_timeout_secs)
                .or(self.idle_timeout_secs),
            idle_warn_secs: match gov {
                Some(g) => g.effective_idle_warn_secs(),
                None => self.idle_warn_secs.filter(|&w| w > 0),
            },
            idle_warn_repeat_secs: match gov {
                Some(g) => {
                    if g.effective_idle_warn_secs().is_none() {
                        None
                    } else if g.idle_timeout_secs.is_none() {
                        g.effective_idle_warn_repeat_secs()
                    } else {
                        g.idle_warn_repeat_secs.filter(|&r| r > 0)
                    }
                }
                None => {
                    if self.idle_warn_secs == Some(0) {
                        None
                    } else {
                        self.idle_warn_repeat_secs.filter(|&r| r > 0)
                    }
                }
            },
            idle_notify_agents: gov
                .map(|g| g.idle_notify_agents.clone())
                .unwrap_or_else(|| self.idle_notify_agents.clone()),
            idle_since: gov.and_then(|g| g.idle_since),
            idle_extended_until: gov.and_then(|g| g.idle_extended_until),
            extension_count: gov.map_or(0, |g| g.extension_count),
            observe_only: gov.map_or_else(|| self.is_observe_only(), |g| g.observe_only),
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
    if name == "*" {
        return Ok(());
    }
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(format!(
            "allowed_runners entries must be \"*\" or 1..=64 ASCII [A-Za-z0-9._-], not {name:?}"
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

fn quantize_decisecs_key(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        0
    } else {
        (secs * 10.0).round() as u64
    }
}

fn quantize_decisecs(secs: f64) -> f64 {
    quantize_decisecs_key(secs) as f64 / 10.0
}

fn quantize_5s_key(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        0
    } else {
        (secs / 5.0).floor() as u64 * 5
    }
}

fn quantize_5s(secs: f64) -> f64 {
    quantize_5s_key(secs) as f64
}

fn class_demand_eq(a: &ClassDemand, b: &ClassDemand) -> bool {
    a.gpu_class == b.gpu_class
        && a.queued == b.queued
        && quantize_decisecs_key(a.estimated_queued_gpu_secs)
            == quantize_decisecs_key(b.estimated_queued_gpu_secs)
        && quantize_decisecs_key(a.estimated_local_ineligible_gpu_secs)
            == quantize_decisecs_key(b.estimated_local_ineligible_gpu_secs)
        && quantize_5s_key(a.oldest_wait_secs) == quantize_5s_key(b.oldest_wait_secs)
        && a.categories == b.categories
        && a.interruptible_eligible_queued == b.interruptible_eligible_queued
        && a.all_allows_china == b.all_allows_china
        && a.min_pci_gen == b.min_pci_gen
        && a.min_gpu_lanes == b.min_gpu_lanes
        && a.min_host_ram_bytes == b.min_host_ram_bytes
}

/// Comparable snapshot of queued/running external demand for one side (`Side::Host(peer_uid)`)
/// and one provider's `watch_runners` filter.
///
/// Floating-point backlog and wait fields are quantized (`0.1s` for calibrated GPU seconds and
/// `5s` floor buckets for wait/elapsed times) so small float jitter or sub-5s clock progression
/// never spams `ProviderEvent::Demand`.
#[derive(Debug, Clone)]
pub struct ExternalDemand {
    pub eligible_queued: usize,
    pub eligible_running_external: usize,
    pub max_vram_bytes: u64,
    pub requested_compute_caps: Vec<[u32; 2]>,
    pub requested_gpu_classes: Vec<String>,
    min_pcie_bw_bits: Option<u64>,
    pub min_pci_gen: Option<u32>,
    pub min_gpu_lanes: Option<u32>,
    pub min_host_ram_bytes: Option<u64>,
    pub requested_categories: Vec<Category>,
    pub interruptible_eligible_queued: usize,
    pub all_demand_allows_china: bool,
    pub idle_only_queued: usize,
    pub max_expected_runtime_secs: Option<u64>,
    pub estimated_queued_gpu_secs: f64,
    pub estimated_local_ineligible_gpu_secs: f64,
    pub estimated_local_backlog_secs: f64,
    pub raw_expected_queued_secs: f64,
    pub demand_by_class: Vec<ClassDemand>,
    pub top_queued_agent_id: Option<String>,
    pub demanding_agent_by_class: BTreeMap<String, String>,
}

impl PartialEq for ExternalDemand {
    fn eq(&self, other: &Self) -> bool {
        self.eligible_queued == other.eligible_queued
            && self.eligible_running_external == other.eligible_running_external
            && self.max_vram_bytes == other.max_vram_bytes
            && self.requested_compute_caps == other.requested_compute_caps
            && self.requested_gpu_classes == other.requested_gpu_classes
            && self.min_pcie_bw_bits == other.min_pcie_bw_bits
            && self.min_pci_gen == other.min_pci_gen
            && self.min_gpu_lanes == other.min_gpu_lanes
            && self.min_host_ram_bytes == other.min_host_ram_bytes
            && self.requested_categories == other.requested_categories
            && self.interruptible_eligible_queued == other.interruptible_eligible_queued
            && self.all_demand_allows_china == other.all_demand_allows_china
            && self.idle_only_queued == other.idle_only_queued
            && self.max_expected_runtime_secs == other.max_expected_runtime_secs
            && quantize_decisecs_key(self.estimated_queued_gpu_secs)
                == quantize_decisecs_key(other.estimated_queued_gpu_secs)
            && quantize_decisecs_key(self.estimated_local_ineligible_gpu_secs)
                == quantize_decisecs_key(other.estimated_local_ineligible_gpu_secs)
            && (self.eligible_queued == 0
                || quantize_decisecs_key(self.estimated_local_backlog_secs)
                    == quantize_decisecs_key(other.estimated_local_backlog_secs))
            && quantize_decisecs_key(self.raw_expected_queued_secs)
                == quantize_decisecs_key(other.raw_expected_queued_secs)
            && self.demand_by_class.len() == other.demand_by_class.len()
            && self
                .demand_by_class
                .iter()
                .zip(other.demand_by_class.iter())
                .all(|(a, b)| class_demand_eq(a, b))
            && self.top_queued_agent_id == other.top_queued_agent_id
            && self.demanding_agent_by_class == other.demanding_agent_by_class
    }
}

impl Eq for ExternalDemand {}

impl ExternalDemand {
    pub fn to_event(&self) -> ProviderEvent {
        ProviderEvent::Demand {
            eligible_queued: self.eligible_queued,
            eligible_running_external: self.eligible_running_external,
            max_vram_bytes: self.max_vram_bytes,
            requested_compute_caps: self.requested_compute_caps.clone(),
            requested_gpu_classes: self.requested_gpu_classes.clone(),
            min_pcie_bw_gbps: self.min_pcie_bw_bits.map(f64::from_bits),
            min_pci_gen: self.min_pci_gen,
            min_gpu_lanes: self.min_gpu_lanes,
            min_host_ram_bytes: self.min_host_ram_bytes,
            requested_categories: self.requested_categories.clone(),
            interruptible_eligible_queued: self.interruptible_eligible_queued,
            all_demand_allows_china: self.all_demand_allows_china,
            idle_only_queued: self.idle_only_queued,
            max_expected_runtime_secs: self.max_expected_runtime_secs,
            estimated_queued_gpu_secs: self.estimated_queued_gpu_secs,
            estimated_local_ineligible_gpu_secs: self.estimated_local_ineligible_gpu_secs,
            estimated_local_backlog_secs: self.estimated_local_backlog_secs,
            raw_expected_queued_secs: self.raw_expected_queued_secs,
            demand_by_class: self.demand_by_class.clone(),
            top_queued_agent_id: self.top_queued_agent_id.clone(),
            demanding_agent_by_class: self.demanding_agent_by_class.clone(),
        }
    }
}

/// Computes the current external-GPU demand strictly for `viewer`'s own jobs matching `watch_runners`,
/// plus the shared local GPU's calibrated backlog.
pub fn compute_demand(s: &State, viewer: Side, watch_runners: &[String]) -> ExternalDemand {
    compute_demand_at(s, viewer, watch_runners, now_unix(), Instant::now())
}

/// Deterministic variant of [`compute_demand`] with explicit wall/monotonic timestamps.
pub fn compute_demand_at(
    s: &State,
    viewer: Side,
    watch_runners: &[String],
    now_ts: f64,
    now: Instant,
) -> ExternalDemand {
    super::preparation::with_profile(s, |profile| {
        let mut eligible_queued = 0usize;
        let mut eligible_running_external = 0usize;
        let mut max_vram_bytes = 0u64;
        let mut caps = BTreeSet::<[u32; 2]>::new();
        let mut classes = BTreeSet::<String>::new();
        let mut categories = BTreeSet::<Category>::new();
        let mut min_pcie_bw: Option<f64> = None;
        let mut min_pci_gen: Option<u32> = None;
        let mut min_gpu_lanes: Option<u32> = None;
        let mut min_host_ram_bytes: Option<u64> = None;
        let mut interruptible_eligible_queued = 0usize;
        let mut all_china = true;
        let mut idle_only_queued = 0usize;
        let mut max_expected_runtime_secs: Option<u64> = None;
        let mut estimated_queued_gpu_secs = 0.0_f64;
        let mut estimated_local_ineligible_gpu_secs = 0.0_f64;
        let mut raw_expected_queued_secs = 0.0_f64;
        let mut by_class = BTreeMap::<String, ClassDemand>::new();
        let mut class_cats = BTreeMap::<String, BTreeSet<Category>>::new();
        let mut class_all_china = BTreeMap::<String, bool>::new();
        type AgentRank = (
            usize,
            bool,
            std::cmp::Reverse<i64>,
            std::cmp::Reverse<i8>,
            u64,
            u64,
        );
        let mut top_agent: Option<(AgentRank, String)> = None;
        let mut agent_by_class = BTreeMap::<String, (AgentRank, String)>::new();
        let line_positions: HashMap<(Side, u64), usize> = s
            .line()
            .into_iter()
            .enumerate()
            .filter_map(|(idx, (_, e))| match e {
                super::state::Entry::Job(side, id) => Some(((side, id), idx + 1)),
                super::state::Entry::Ninfer => None,
            })
            .collect();

        // Calibrated local GPU backlog: remaining GPU seconds on active local job(s) plus
        // local-eligible non-idle queued jobs.
        let mut active_local_rem = 0.0_f64;
        let mut queued_local_secs = 0.0_f64;
        for job in s.jobs() {
            if job.state == JobState::Running && !job.is_external() {
                if job.yield_sent
                    || job.kill.is_some()
                    || job.departing
                    || job.retention.is_some()
                {
                    continue;
                }
                let est = profile.calibrated_gpu_secs(job);
                let elapsed = if let Some(admitted) = job.admitted_at {
                    now.saturating_duration_since(admitted).as_secs_f64()
                } else if let Some(started) = job.started_at.filter(|&st| st > 0.0 && now_ts > st) {
                    now_ts - started
                } else {
                    0.0
                };
                let elapsed_q = quantize_5s(elapsed);
                let rem = if elapsed_q <= est {
                    (est - elapsed_q).max(0.0)
                } else if let Some(exp) =
                    crate::estimate::seconds(job.spec.expected_runtime_secs).map(|v| v as f64)
                {
                    if exp > elapsed_q {
                        elapsed_q.min(exp - elapsed_q)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                active_local_rem = active_local_rem.max(rem);
            } else if job.state == JobState::Queued
                && !job.spec.idle_only
                && local_eligible(s, job)
            {
                queued_local_secs +=
                    profile.calibrated_gpu_secs(job) + QUEUED_JOB_HANDOVER_FLOOR_SECS;
            }
        }

        let watches_any = watch_runners.iter().any(|w| w == "*");
        for job in s.jobs().filter(|j| j.side == viewer) {
            let Some(target) = job.spec.execution_target.as_ref() else {
                continue;
            };
            if !target.allow_external {
                continue;
            }
            let runner = target.runner.as_deref();
            if !watches_any {
                let Some(r) = runner else {
                    continue;
                };
                if !watch_runners.iter().any(|w| w == r) {
                    continue;
                }
            }
            if runner == Some("opsec") && !target.effective_opsec() {
                continue;
            }
            if job.state == JobState::Queued && job.spec.idle_only {
                idle_only_queued += 1;
            } else if job.state == JobState::Queued && !job.spec.idle_only {
                let int_ok = target.effective_allow_interruptible(job.spec.category);
                let cn_ok = target.effective_allow_china(job.spec.category);
                eligible_queued += 1;
                categories.insert(job.spec.category);
                if int_ok {
                    interruptible_eligible_queued += 1;
                }
                all_china &= cn_ok;
                max_vram_bytes = max_vram_bytes.max(job.required_vram_bytes());
                if !target.allowed_compute_caps.is_empty() {
                    for cc in &target.allowed_compute_caps {
                        caps.insert(*cc);
                    }
                } else if let Some(cc) = target.exact_compute_cap.or(target.min_compute_cap) {
                    caps.insert(cc);
                }
                let mut job_classes = BTreeSet::<String>::new();
                for cls in &target.allowed_gpu_classes {
                    let norm = normalize_gpu_class(cls);
                    if !norm.is_empty() {
                        classes.insert(norm.clone());
                        job_classes.insert(norm);
                    }
                }
                if job_classes.is_empty() {
                    job_classes.insert("any".into());
                }
                if let Some(bw) = target.min_pcie_bw_gbps.filter(|v| v.is_finite() && *v >= 0.0) {
                    min_pcie_bw = Some(min_pcie_bw.map_or(bw, |cur| cur.max(bw)));
                }
                if let Some(gen_num) = target.min_pci_gen {
                    min_pci_gen = Some(min_pci_gen.map_or(gen_num, |cur| cur.max(gen_num)));
                }
                if let Some(lanes) = target.min_gpu_lanes {
                    min_gpu_lanes = Some(min_gpu_lanes.map_or(lanes, |cur| cur.max(lanes)));
                }
                if let Some(ram) = target.min_host_ram_bytes {
                    min_host_ram_bytes =
                        Some(min_host_ram_bytes.map_or(ram, |cur| cur.max(ram)));
                }
                if let Some(rt) = job.budget_runtime_secs() {
                    max_expected_runtime_secs =
                        Some(max_expected_runtime_secs.map_or(rt, |cur| cur.max(rt)));
                }
                if let Some(exp) = crate::estimate::seconds(job.spec.expected_runtime_secs) {
                    raw_expected_queued_secs += exp as f64;
                }
                let job_est = profile.calibrated_gpu_secs(job) + QUEUED_JOB_HANDOVER_FLOOR_SECS;
                estimated_queued_gpu_secs += job_est;
                let local_ineligible = !local_eligible(s, job);
                if local_ineligible {
                    estimated_local_ineligible_gpu_secs += job_est;
                }
                let wait_secs = if job.submitted_at > 0.0 && now_ts > job.submitted_at {
                    quantize_5s(now_ts - job.submitted_at)
                } else {
                    0.0
                };
                let agent_opt = job
                    .spec
                    .agent_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let rank: AgentRank = {
                    let pos = line_positions
                        .get(&(job.side, job.id))
                        .copied()
                        .unwrap_or(usize::MAX);
                    let sub_us = if job.submitted_at.is_finite() && job.submitted_at >= 0.0 {
                        (job.submitted_at * 1e6) as u64
                    } else {
                        u64::MAX
                    };
                    (
                        pos,
                        job.spec.max_priority.is_none(),
                        std::cmp::Reverse(job.spec.max_priority.unwrap_or(0)),
                        std::cmp::Reverse(job.spec.priority),
                        sub_us,
                        job.id,
                    )
                };
                if let Some(ref aid) = agent_opt {
                    if top_agent.as_ref().is_none_or(|(best, _)| rank < *best) {
                        top_agent = Some((rank, aid.clone()));
                    }
                }
                for cls in job_classes {
                    if let Some(ref aid) = agent_opt {
                        agent_by_class
                            .entry(cls.clone())
                            .and_modify(|cur| {
                                if rank < cur.0 {
                                    *cur = (rank, aid.clone());
                                }
                            })
                            .or_insert_with(|| (rank, aid.clone()));
                    }
                    let entry = by_class.entry(cls.clone()).or_insert_with(|| ClassDemand {
                        gpu_class: cls.clone(),
                        ..Default::default()
                    });
                    entry.queued += 1;
                    entry.estimated_queued_gpu_secs += job_est;
                    if local_ineligible {
                        entry.estimated_local_ineligible_gpu_secs += job_est;
                    }
                    entry.oldest_wait_secs = entry.oldest_wait_secs.max(wait_secs);
                    if int_ok {
                        entry.interruptible_eligible_queued += 1;
                    }
                    if let Some(gen_num) = target.min_pci_gen {
                        entry.min_pci_gen =
                            Some(entry.min_pci_gen.map_or(gen_num, |cur| cur.max(gen_num)));
                    }
                    if let Some(lanes) = target.min_gpu_lanes {
                        entry.min_gpu_lanes =
                            Some(entry.min_gpu_lanes.map_or(lanes, |cur| cur.max(lanes)));
                    }
                    if let Some(ram) = target.min_host_ram_bytes {
                        entry.min_host_ram_bytes =
                            Some(entry.min_host_ram_bytes.map_or(ram, |cur| cur.max(ram)));
                    }
                    class_cats
                        .entry(cls.clone())
                        .or_default()
                        .insert(job.spec.category);
                    class_all_china
                        .entry(cls)
                        .and_modify(|v| *v &= cn_ok)
                        .or_insert(cn_ok);
                }
            } else if matches!(job.state, JobState::Running | JobState::Stopping)
                && job.is_external()
            {
                eligible_running_external += 1;
            }
        }

        let demand_by_class = by_class
            .into_values()
            .map(|mut c| {
                c.estimated_queued_gpu_secs = quantize_decisecs(c.estimated_queued_gpu_secs);
                c.estimated_local_ineligible_gpu_secs =
                    quantize_decisecs(c.estimated_local_ineligible_gpu_secs);
                c.oldest_wait_secs = quantize_5s(c.oldest_wait_secs);
                if let Some(cats) = class_cats.remove(&c.gpu_class) {
                    c.categories = cats.into_iter().collect();
                }
                c.all_allows_china =
                    c.queued > 0 && class_all_china.get(&c.gpu_class).copied().unwrap_or(false);
                c
            })
            .collect();

        ExternalDemand {
            eligible_queued,
            eligible_running_external,
            max_vram_bytes,
            requested_compute_caps: caps.into_iter().collect(),
            requested_gpu_classes: classes.into_iter().collect(),
            min_pcie_bw_bits: min_pcie_bw.map(f64::to_bits),
            min_pci_gen,
            min_gpu_lanes,
            min_host_ram_bytes,
            requested_categories: categories.into_iter().collect(),
            interruptible_eligible_queued,
            all_demand_allows_china: eligible_queued > 0 && all_china,
            idle_only_queued,
            max_expected_runtime_secs,
            estimated_queued_gpu_secs: quantize_decisecs(estimated_queued_gpu_secs),
            estimated_local_ineligible_gpu_secs: quantize_decisecs(
                estimated_local_ineligible_gpu_secs,
            ),
            estimated_local_backlog_secs: quantize_decisecs(active_local_rem + queued_local_secs),
            raw_expected_queued_secs: quantize_decisecs(raw_expected_queued_secs),
            demand_by_class,
            top_queued_agent_id: top_agent.map(|(_, aid)| aid),
            demanding_agent_by_class: agent_by_class
                .into_iter()
                .map(|(cls, (_, aid))| (cls, aid))
                .collect(),
        }
    })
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
    if let Some(cls) = &reg.gpu_class {
        let norm = normalize_gpu_class(cls);
        if norm.is_empty() || norm.len() > 64 {
            return Err("gpu_class must normalize to 1..=64 bytes".into());
        }
    }
    if reg.vram_total_bytes == 0 {
        return Err("vram_total_bytes must be > 0".into());
    }
    if let Some(bw) = reg.pcie_bw_gbps {
        if !bw.is_finite() || bw < 0.0 {
            return Err("pcie_bw_gbps must be a non-negative finite number".into());
        }
    }
    if reg.pci_gen == Some(0) {
        return Err("pci_gen must be >= 1".into());
    }
    if reg.gpu_lanes == Some(0) {
        return Err("gpu_lanes must be >= 1".into());
    }
    if let Some(cc) = &reg.country_code {
        let t = cc.trim();
        if t.len() < 2 || t.len() > 3 || !t.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Err(format!(
                "country_code must be a 2..=3 letter ISO country code, not {cc:?}"
            ));
        }
    }
    if let Some(region) = &reg.region {
        if region.len() > 128 {
            return Err("region must be at most 128 bytes".into());
        }
    }
    if let Some(billing) = &reg.billing {
        billing.validate()?;
    }
    if let Some(since) = reg.rented_since {
        if !since.is_finite() || since < 0.0 {
            return Err("rented_since must be a non-negative finite unix timestamp".into());
        }
    }
    if let Some(prov_start) = reg.provision_started_at {
        if !prov_start.is_finite() || prov_start < 0.0 {
            return Err("provision_started_at must be a non-negative finite unix timestamp".into());
        }
    }
    if let Some(alias) = &reg.machine_alias {
        if alias.len() > 64 {
            return Err("machine_alias must be at most 64 bytes".into());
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
    reg.validate_governance()?;
    parse_authorized_sides(peer_uid, &reg.authorized_sides)
}

/// Merges incoming billing metadata with a previous snapshot while preserving a monotonic
/// spend floor whenever both share the same normalized billing unit (never clearing `prev.spent`
/// on `spent: None` or regressing downward on stale telemetry / re-registration).
fn merge_billing_monotonic(
    prev: Option<&MachineBilling>,
    incoming: Option<MachineBilling>,
) -> Option<MachineBilling> {
    let mut incoming = incoming?;
    if let Some(prev) = prev {
        let prev_unit = super::rentals::normalize_billing_unit(Some(&prev.unit));
        let inc_unit = super::rentals::normalize_billing_unit(Some(&incoming.unit));
        if prev_unit.eq_ignore_ascii_case(&inc_unit) {
            if let Some(p) = prev.spent.filter(|v| v.is_finite() && *v >= 0.0) {
                incoming.spent = match incoming.spent.filter(|v| v.is_finite() && *v >= 0.0) {
                    Some(n) => Some(p.max(n)),
                    None => Some(p),
                };
            }
        }
    }
    Some(incoming)
}

/// Registers or updates an external GPU slot owned by `conn_id`.
pub fn register_gpu(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    tx: mpsc::UnboundedSender<ProviderEvent>,
    mut reg: ExternalGpuRegistration,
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
    let now_ts = now_unix();
    let is_reregistration = s.external_gpus.contains_key(&reg.gpu_id);
    let (
        registered_at,
        rented_since,
        provision_started_at,
        prev_billing,
        mut telemetry,
        pending_events,
        entered_cleaning,
        entered_draining,
    ) = match s.external_gpus.get_mut(&reg.gpu_id) {
        Some(prev) => {
            let (pending_events, entered_cleaning, entered_draining) = match &mut prev.owner {
                ProviderOwner::Detached {
                    pending_events,
                    entered_cleaning,
                    entered_draining,
                    ..
                } => (
                    std::mem::take(pending_events),
                    *entered_cleaning,
                    *entered_draining,
                ),
                ProviderOwner::Active { .. } => (Vec::new(), false, false),
            };
            (
                prev.registered_at,
                prev.rented_since.or(reg.rented_since),
                prev.provision_started_at.or(reg.provision_started_at),
                prev.billing.clone(),
                prev.telemetry.clone(),
                pending_events,
                entered_cleaning,
                entered_draining,
            )
        }
        None => (
            now_ts,
            reg.rented_since,
            reg.provision_started_at,
            None,
            ExternalTelemetry::default(),
            Vec::new(),
            false,
            false,
        ),
    };
    reg.billing = merge_billing_monotonic(prev_billing.as_ref(), reg.billing);
    // Preserve `Cleaning` / `Draining` transitions that occurred while detached so a restarted
    // provider registering stale `Ready`/`Provisioning` cannot bypass post-job cleanup or revive
    // a releasing rental before processing the replayed events.
    if entered_draining && !matches!(reg.state, ExternalGpuState::Unhealthy) {
        reg.state = ExternalGpuState::Draining;
    } else if entered_cleaning
        && matches!(
            reg.state,
            ExternalGpuState::Ready | ExternalGpuState::Provisioning
        )
    {
        reg.state = ExternalGpuState::Cleaning;
    }
    if reg.host_ram_used_bytes.is_some() {
        telemetry.host_ram_used_bytes = reg.host_ram_used_bytes;
    }
    if reg.host_ram_total_bytes.is_some() {
        telemetry.host_ram_total_bytes = reg.host_ram_total_bytes;
    }
    let gpu_class = reg
        .gpu_class
        .as_deref()
        .map(normalize_gpu_class)
        .filter(|c| !c.is_empty())
        .or_else(|| infer_gpu_class(&reg.name))
        .unwrap_or_else(|| "unknown".into());
    let alias = s.machine_aliases.register_machine(
        &reg.provider,
        &reg.instance_id,
        reg.machine_alias.as_deref(),
    );
    super::rental_gov::on_gpu_registered(s, &reg, registered_at, is_reregistration);
    let mut rental_reg =
        super::rentals::RentalRegistration::from_external_registration(&reg, now_ts);
    rental_reg.machine_alias = Some(alias.clone());
    rental_reg.device_alias = Some(format!("{alias}:{}", reg.device_ordinal));
    rental_reg.owner_uid = Some(peer_uid);
    let gpu_id = reg.gpu_id.clone();
    let owner_agent_id = reg
        .owner_agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    // Replay buffered events onto `tx` before releasing the state lock so they are delivered right
    // after `register_gpu`'s Ack and strictly ahead of any newly scheduled `JobAssigned`.
    let replayed = pending_events.len();
    for ev in pending_events {
        let _ = tx.send(ev);
    }
    let prev_cleaning_since = s
        .external_gpus
        .get(&reg.gpu_id)
        .and_then(|g| g.cleaning_since_ts);
    let cleaning_since_ts = (reg.state == ExternalGpuState::Cleaning)
        .then(|| prev_cleaning_since.unwrap_or(now_ts));
    let country_code = reg
        .country_code
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_uppercase);
    let region = reg
        .region
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let idle_notify_agents =
        super::rental_gov::normalize_idle_notify_agents(&reg.idle_notify_agents);
    let gpu = ExternalGpu {
        gpu_id: reg.gpu_id,
        provider: reg.provider,
        instance_id: reg.instance_id,
        device_ordinal: reg.device_ordinal,
        name: reg.name,
        gpu_class,
        compute_cap: reg.compute_cap,
        sm_count: reg.sm_count,
        vram_total_bytes: reg.vram_total_bytes,
        pcie_bw_gbps: reg.pcie_bw_gbps,
        pci_gen: reg.pci_gen,
        gpu_lanes: reg.gpu_lanes,
        country_code,
        region,
        billing: reg.billing,
        host_ram_total_bytes: reg.host_ram_total_bytes,
        rented_since,
        provision_started_at,
        owner_agent_id,
        max_runtime_secs: reg.max_runtime_secs,
        max_runtime_grace_secs: reg.max_runtime_grace_secs,
        idle_timeout_secs: reg.idle_timeout_secs,
        idle_warn_secs: reg.idle_warn_secs,
        idle_warn_repeat_secs: reg.idle_warn_repeat_secs,
        idle_notify_agents,
        observe_only: reg.observe_only,
        trusted: reg.trusted,
        interruptible: reg.interruptible,
        prefer_busy: reg.prefer_busy,
        verify_on_release: reg.verify_on_release,
        authorized_sides,
        allowed_runners: reg.allowed_runners,
        allowed_categories: reg.allowed_categories,
        state: reg.state,
        note: reg.note.filter(|n| !n.is_empty()),
        endpoint: reg.endpoint,
        registered_at,
        cleaning_since_ts,
        idle_since: None,
        telemetry,
        owner: ProviderOwner::Active {
            conn_id,
            peer_uid,
            tx,
        },
    };
    s.external_gpus.insert(gpu_id.clone(), gpu);
    s.rentals.on_gpu_registered(rental_reg, now_ts);
    super::persist::save_rentals(d, s);
    d.keep();
    if replayed > 0 {
        eprintln!(
            "gpu-switch: external GPU {gpu_id} reclaimed (uid {peer_uid}, alias {alias}, replayed {replayed} buffered event(s))"
        );
    } else {
        eprintln!("gpu-switch: external GPU {gpu_id} registered (uid {peer_uid}, alias {alias})");
    }
    Ok(())
}

pub fn update_telemetry(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    upd: ExternalGpuTelemetryUpdate,
) -> Result<bool, String> {
    update_telemetry_at(d, s, conn_id, upd, super::state::monotonic_ns())
}

pub(crate) fn update_telemetry_at(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    upd: ExternalGpuTelemetryUpdate,
    at: u64,
) -> Result<bool, String> {
    update_telemetry_at_with_now(d, s, conn_id, upd, at, Instant::now())
}

pub(crate) fn update_telemetry_at_with_now(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    upd: ExternalGpuTelemetryUpdate,
    at: u64,
    now: Instant,
) -> Result<bool, String> {
    if let Some(p) = upd.power_watts {
        if !p.is_finite() || p < 0.0 {
            return Err("power_watts must be a non-negative finite number".into());
        }
    }
    if let Some(p) = upd.power_limit_watts {
        if !p.is_finite() || p < 0.0 {
            return Err("power_limit_watts must be a non-negative finite number".into());
        }
    }
    if let Some(cores) = upd.host_cpu_cores {
        if !cores.is_finite() || cores < 0.0 {
            return Err("host_cpu_cores must be a non-negative finite number".into());
        }
    }
    if let Some(billing) = &upd.billing {
        billing.validate()?;
    }
    if let Some(procs) = &upd.processes {
        if procs.len() > 256 {
            return Err("processes may list at most 256 entries".into());
        }
        for p in procs {
            if let Some(cores) = p.cpu_cores {
                if !cores.is_finite() || cores < 0.0 {
                    return Err("process cpu_cores must be a non-negative finite number".into());
                }
            }
            if let Some(name) = &p.name {
                if name.len() > 128 {
                    return Err("process name must be at most 128 bytes".into());
                }
            }
        }
    }
    if let Some(n) = &upd.note {
        if n.len() > 256 {
            return Err("note must be at most 256 bytes".into());
        }
    }
    let gpu_id = upd.gpu_id;
    let sibling_count = {
        let Some(existing) = s.external_gpus.get(&gpu_id) else {
            return Err(format!("unknown external gpu_id {gpu_id:?}"));
        };
        let prov = existing.provider.clone();
        let inst = existing.instance_id.clone();
        s.external_gpus
            .values()
            .filter(|g| g.accepts_lookahead_now() && g.provider == prov && g.instance_id == inst)
            .count()
            .max(1)
    };
    let prev_lookahead = s
        .external_gpus
        .get(&gpu_id)
        .map(|g| super::preparation::external_lookahead_depth(&d.config, g, sibling_count))
        .unwrap_or(0);
    let gpu = s
        .external_gpus
        .get_mut(&gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {gpu_id:?}"))?;
    if gpu.active_conn() != Some(conn_id) {
        return Err(format!("external gpu_id {gpu_id:?} is owned by another connection"));
    }
    let mut persist = false;
    let mut state_transition: Option<ExternalGpuState> = None;
    if let Some(new_state) = upd.state {
        if gpu.state != new_state {
            gpu.state = new_state;
            if new_state == ExternalGpuState::Cleaning {
                gpu.cleaning_since_ts = Some(now_unix());
            } else {
                gpu.cleaning_since_ts = None;
            }
            if new_state != ExternalGpuState::Ready {
                gpu.idle_since = None;
            }
            state_transition = Some(new_state);
            persist = true;
        }
    }
    let upd_spent = if let Some(incoming) = upd.billing {
        let merged = merge_billing_monotonic(gpu.billing.as_ref(), Some(incoming))
            .expect("Some incoming billing merges to Some");
        let spent = merged.spent;
        if gpu.billing.as_ref() != Some(&merged) {
            gpu.billing = Some(merged);
            persist = true;
        }
        spent
    } else {
        None
    };
    if let Some(total) = upd.host_ram_total_bytes {
        gpu.host_ram_total_bytes = Some(total);
    }
    if let Some(n) = upd.note {
        gpu.note = if n.is_empty() { None } else { Some(n) };
    }
    let has_card_metrics = upd.gpu_util_pct.is_some()
        || upd.mem_util_pct.is_some()
        || upd.vram_used_bytes.is_some()
        || upd.power_watts.is_some()
        || upd.power_limit_watts.is_some()
        || upd.temp_c.is_some()
        || upd.sm_clock_mhz.is_some()
        || upd.throttle_reasons.is_some()
        || upd.energy_mj.is_some();
    let updated_processes = upd.processes;
    if has_card_metrics {
        let prev_ram_used = gpu.telemetry.host_ram_used_bytes;
        let prev_ram_total = gpu.telemetry.host_ram_total_bytes;
        let prev_cpu_cores = gpu.telemetry.host_cpu_cores;
        let prev_procs = std::mem::take(&mut gpu.telemetry.processes);
        let next_procs = updated_processes.clone().unwrap_or(prev_procs);
        let next_proc_count = upd
            .process_count
            .or_else(|| updated_processes.as_ref().map(Vec::len));
        gpu.telemetry = ExternalTelemetry {
            gpu_util_pct: upd.gpu_util_pct,
            mem_util_pct: upd.mem_util_pct,
            vram_used_bytes: upd.vram_used_bytes,
            power_watts: upd.power_watts,
            power_limit_watts: upd.power_limit_watts,
            temp_c: upd.temp_c,
            sm_clock_mhz: upd.sm_clock_mhz,
            throttle_reasons: upd.throttle_reasons,
            energy_mj: upd.energy_mj,
            process_count: next_proc_count,
            processes: next_procs,
            last_telemetry_at: Some(now_unix()),
            host_ram_used_bytes: upd.host_ram_used_bytes.or(prev_ram_used),
            host_ram_total_bytes: upd.host_ram_total_bytes.or(prev_ram_total),
            host_cpu_cores: upd.host_cpu_cores.or(prev_cpu_cores),
        };
    } else {
        // State-only / billing-only / metadata-only update: keep the last live NVML reading intact.
        if let Some(procs) = updated_processes.clone() {
            gpu.telemetry.process_count = upd.process_count.or(Some(procs.len()));
            gpu.telemetry.processes = procs;
            gpu.telemetry.last_telemetry_at = Some(now_unix());
        } else if let Some(v) = upd.process_count {
            gpu.telemetry.process_count = Some(v);
        }
        if let Some(v) = upd.host_ram_used_bytes {
            gpu.telemetry.host_ram_used_bytes = Some(v);
        }
        if let Some(v) = upd.host_ram_total_bytes {
            gpu.telemetry.host_ram_total_bytes = Some(v);
        }
        if let Some(v) = upd.host_cpu_cores {
            gpu.telemetry.host_cpu_cores = Some(v);
        }
    }
    let current_procs = gpu.telemetry.processes.clone();
    let new_lookahead =
        super::preparation::external_lookahead_depth(&d.config, gpu, sibling_count);
    let lookahead_grew = new_lookahead > prev_lookahead;
    if persist {
        d.keep();
    }

    // Project remote GPU processes and live NVML telemetry into active job(s) running on this GPU.
    let active_jobs: Vec<(Side, u64, String, Mode)> = s
        .jobs()
        .filter(|j| {
            matches!(j.state, JobState::Running | JobState::Stopping)
                && j.assigned_gpu.as_deref() == Some(gpu_id.as_str())
        })
        .map(|j| (j.side, j.id, j.handle.clone(), j.mode()))
        .collect();
    let now_ts = now_unix();
    let has_preparing_waiter = active_jobs.is_empty() && has_preparing_waiter_for_gpu(s, &gpu_id);
    if has_card_metrics || upd_spent.is_some() || state_transition.is_none() {
        s.rentals.on_gpu_telemetry(
            &gpu_id,
            upd.gpu_util_pct,
            upd.power_watts,
            upd_spent,
            active_jobs.len(),
            has_preparing_waiter,
            now_ts,
        );
    }
    if let Some(new_state) = state_transition {
        if let Some((prov, inst)) = s
            .external_gpus
            .get(&gpu_id)
            .map(|g| (g.provider.clone(), g.instance_id.clone()))
        {
            super::rental_gov::on_gpu_state_changed(s, &prov, &inst, new_state);
        }
        s.rentals.on_gpu_state_changed(&gpu_id, new_state, now_ts);
        super::persist::save_rentals(d, s);
    } else {
        super::persist::save_rentals_throttled(d, s);
    }
    if active_jobs.is_empty() {
        return Ok(lookahead_grew);
    }
    let device_label = s
        .external_gpus
        .get(&gpu_id)
        .and_then(|g| {
            s.machine_aliases
                .get_alias(&g.provider, &g.instance_id)
                .map(|alias| format!("{alias}:{}", g.device_ordinal))
        })
        .unwrap_or_else(|| gpu_id.clone());
    let shared = active_jobs.len() > 1;
    let sole_exclusive = active_jobs.len() == 1 && active_jobs[0].3 == Mode::Exclusive;
    let figures = crate::gpu::Figures {
        power_draw: upd.power_watts,
        power_limit: upd.power_limit_watts,
        temperature: upd.temp_c,
        utilization: upd.gpu_util_pct,
        memory_utilization: upd.mem_util_pct,
        sm_clock: upd.sm_clock_mhz,
        throttle: upd.throttle_reasons.map(crate::gpu::throttle_reasons_from_bits),
        energy: upd.energy_mj,
    };
    let mut watchman = std::mem::take(&mut s.view.watchman);
    let mut job_persist = false;
    for (side, id, handle, _) in active_jobs {
        let matched_procs: Vec<&ExternalGpuProcess> = current_procs
            .iter()
            .filter(|p| {
                p.job_handle.as_deref() == Some(handle.as_str())
                    || (sole_exclusive && p.job_handle.is_none())
            })
            .collect();
        if let Some(job) = s.job_mut(side, id) {
            if updated_processes.is_some() {
                job.gpu_processes = matched_procs
                    .iter()
                    .map(|p| JobGpuProcess {
                        pid: p.pid,
                        birth: 0,
                        bytes: p.vram_bytes,
                        ram_bytes: p.ram_bytes,
                        cpu_cores: p.cpu_cores,
                    })
                    .collect();
                let total_ram: u64 = matched_procs
                    .iter()
                    .filter_map(|p| p.ram_bytes)
                    .fold(0u64, u64::saturating_add);
                if matched_procs.iter().any(|p| p.ram_bytes.is_some()) {
                    job.host_memory_used_bytes = Some(total_ram);
                }
                if matched_procs.iter().any(|p| p.cpu_cores.is_some()) {
                    let total_cores: f64 = matched_procs.iter().filter_map(|p| p.cpu_cores).sum();
                    job.cpu_cores = Some(total_cores);
                }
            }
            if has_card_metrics && job.state == JobState::Running {
                let proc_vram = matched_procs
                    .iter()
                    .any(|p| p.vram_bytes.is_some())
                    .then(|| {
                        matched_procs
                            .iter()
                            .filter_map(|p| p.vram_bytes)
                            .fold(0u64, u64::saturating_add)
                    });
                let proc_sm = matched_procs
                    .iter()
                    .any(|p| p.sm_util_pct.is_some())
                    .then(|| {
                        matched_procs
                            .iter()
                            .filter_map(|p| p.sm_util_pct)
                            .fold(0u32, u32::saturating_add)
                            .min(100)
                    });
                let proc_mem = matched_procs
                    .iter()
                    .any(|p| p.mem_util_pct.is_some())
                    .then(|| {
                        matched_procs
                            .iter()
                            .filter_map(|p| p.mem_util_pct)
                            .fold(0u32, u32::saturating_add)
                            .min(100)
                    });
                let reading = super::telemetry::Reading {
                    card: &figures,
                    vram: proc_vram.or_else(|| (!shared).then_some(upd.vram_used_bytes).flatten()),
                    sm: proc_sm.or(upd.gpu_util_pct).unwrap_or(0),
                    memory: proc_mem.or(upd.mem_util_pct).unwrap_or(0),
                    shared,
                };
                if let Some(window) = job.open_grant() {
                    job.telemetry
                        .observe(window, at, &reading, EXTERNAL_TELEM_MAX_GAP_NS);
                    if !job.gate_waiting()
                        && job.spec.category == crate::protocol::Category::Train
                        && job.kill.is_none()
                        && job.end_reason.is_none()
                        && !job.train_efficiency_checked
                    {
                        job.train_efficiency
                            .observe(window, at, &reading, EXTERNAL_TELEM_MAX_GAP_NS);
                    }
                }
                if !job.gate_waiting() {
                    let has_positive_proc_vram = matched_procs
                        .iter()
                        .any(|p| p.vram_bytes.is_some_and(|b| b > 0));
                    let has_unknown_proc_vram =
                        matched_procs.iter().any(|p| p.vram_bytes.is_none());
                    let has_vram: Option<bool> = if !matched_procs.is_empty() {
                        if has_positive_proc_vram {
                            Some(true)
                        } else if has_unknown_proc_vram {
                            None
                        } else {
                            Some(false)
                        }
                    } else if updated_processes.is_some()
                        || !current_procs.is_empty()
                        || upd.process_count == Some(0)
                    {
                        if !sole_exclusive && current_procs.iter().any(|p| p.job_handle.is_none()) {
                            None
                        } else {
                            Some(false)
                        }
                    } else if !shared {
                        upd.vram_used_bytes.map(|b| b > 0)
                    } else if upd.vram_used_bytes == Some(0) {
                        Some(false)
                    } else {
                        None
                    };
                    let has_compute: Option<bool> = match (proc_sm, upd.gpu_util_pct) {
                        // Card-wide 0% utilization overrides any stale per-process sample (matches Reading::used).
                        (_, Some(0)) => Some(false),
                        (Some(sm), _) if shared => Some(sm > 0),
                        (Some(sm), Some(card_u)) => Some(sm > 0 || card_u > 0),
                        (Some(sm), None) => Some(sm > 0),
                        (None, Some(card_u)) if !shared => Some(card_u > 0),
                        (None, Some(_)) | (None, None) => None,
                    };
                    if let Some(timing) = &mut job.timing {
                        timing.memory_with_gap(at, has_vram, EXTERNAL_TELEM_MAX_GAP_NS);
                        timing.compute_with_contention(
                            at,
                            has_compute,
                            false,
                            EXTERNAL_TELEM_MAX_GAP_NS,
                        );
                    }
                    if super::watchman::check_job_no_util_budget(d, job, now_ts) {
                        job_persist = true;
                    }
                    if super::poller::evaluate_telemetry_alerts(
                        d,
                        job,
                        &figures,
                        now_ts,
                        Some(&device_label),
                    ) {
                        job_persist = true;
                    }
                    if super::watchman::check_external_spin_hang(
                        d,
                        job,
                        &mut watchman,
                        &figures,
                        reading.sm,
                        reading.memory,
                        now,
                        now_ts,
                        &device_label,
                    ) {
                        job_persist = true;
                    }
                    if has_vram == Some(true) || has_unknown_proc_vram {
                        if !job.police.allocated
                            || job.police.startup_since.is_some()
                            || job.police.startup_fired
                        {
                            job_persist = true;
                        }
                        job.police.allocated = true;
                        job.police.startup_since = None;
                        job.police.startup_fired = false;
                    }
                    if has_compute == Some(true) {
                        job.police.used_compute = true;
                    }
                }
            }
        }
    }
    s.view.watchman = watchman;
    d.t3.flush_due_suites(now_ts);
    if job_persist {
        d.keep();
    }
    Ok(lookahead_grew)
}

/// Applies an autonomous secondary-queue event (`preempted`, `killed`, `failed`, `alert`)
/// for a job assigned to `ev.gpu_id`, plus optional atomic GPU state transition.
pub fn report_job_event(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    ev: ExternalJobEvent,
) -> Result<(), String> {
    if ev.reason.trim().is_empty() || ev.reason.len() > 512 {
        return Err("reason must be 1..=512 bytes".into());
    }
    let gpu = s
        .external_gpus
        .get_mut(&ev.gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {:?}", ev.gpu_id))?;
    if gpu.active_conn() != Some(conn_id) {
        return Err(format!(
            "external gpu_id {:?} is owned by another connection",
            ev.gpu_id
        ));
    }
    let mut state_changed = None;
    if let Some(new_state) = ev.gpu_state {
        if gpu.state != new_state {
            gpu.state = new_state;
            if new_state == ExternalGpuState::Cleaning {
                gpu.cleaning_since_ts = Some(now_unix());
            } else {
                gpu.cleaning_since_ts = None;
            }
            if new_state != ExternalGpuState::Ready {
                gpu.idle_since = None;
            }
            state_changed = Some(new_state);
        }
    }
    if let Some(new_state) = state_changed {
        s.rentals
            .on_gpu_state_changed(&ev.gpu_id, new_state, now_unix());
        super::persist::save_rentals(d, s);
    }
    let target_key = s
        .jobs()
        .find(|j| {
            j.active()
                && j.handle == ev.handle
                && j.assigned_gpu.as_deref() == Some(ev.gpu_id.as_str())
        })
        .map(|j| (j.side, j.id));
    let Some((side, id)) = target_key else {
        return Err(format!(
            "no active job {:?} assigned to external gpu_id {:?}",
            ev.handle, ev.gpu_id
        ));
    };
    let Some(job) = s.job_mut(side, id) else {
        return Err(format!("job {:?} vanished", ev.handle));
    };
    let reason = ev.reason.trim().to_string();
    match ev.action {
        ExternalJobAction::Alert => {
            job.alerts.push(JobAlert {
                kind: AlertKind::RemoteAlert,
                text: format!("remote GPU {}: {reason}", ev.gpu_id),
                at: now_unix(),
                count: 1,
            });
            job.cached_terminal_json = None;
        }
        ExternalJobAction::Preempted => {
            let full = format!("external GPU {} preempted: {reason}", ev.gpu_id);
            job.end_reason.get_or_insert((JobState::Preempted, full));
            super::enforcement::signal(d, job, Sig::Term);
        }
        ExternalJobAction::Killed => {
            let full = format!("external GPU {} killed job: {reason}", ev.gpu_id);
            job.end_reason = Some((JobState::Killed, full));
            super::enforcement::signal(d, job, Sig::Term);
        }
        ExternalJobAction::Failed => {
            let full = format!("external GPU {} failed job: {reason}", ev.gpu_id);
            job.end_reason = Some((JobState::Failed, full));
            super::enforcement::signal(d, job, Sig::Term);
        }
    }
    d.keep();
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
    let was_draining = gpu.state == ExternalGpuState::Draining;
    gpu.state = ExternalGpuState::Draining;
    if let Some(why) = reason.filter(|r| !r.is_empty()) {
        gpu.note = Some(why.chars().take(256).collect());
    }
    if !was_draining {
        s.rentals
            .on_gpu_state_changed(gpu_id, ExternalGpuState::Draining, now_unix());
        super::persist::save_rentals(d, s);
    }
    d.keep();
    eprintln!("gpu-switch: external GPU {gpu_id} draining");
    Ok(())
}

pub fn unregister_gpu(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    gpu_id: &str,
    reason: &str,
) -> Result<(), String> {
    let gpu = s
        .external_gpus
        .get(gpu_id)
        .ok_or_else(|| format!("unknown external gpu_id {gpu_id:?}"))?;
    let owned = match &gpu.owner {
        ProviderOwner::Active { conn_id: owner, .. } => *owner == conn_id,
        ProviderOwner::Detached {
            peer_uid: prev_uid, ..
        } => peer_uid == 0 || *prev_uid == peer_uid,
    };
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
pub fn update_plugin_status(
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    plugin_name: &str,
    watch_runners: &[String],
    upd: ExternalPluginStatusUpdate,
) -> Result<(), String> {
    let sides = parse_authorized_sides(peer_uid, &upd.authorized_sides)?;
    let state = match upd.state {
        Some(st) => {
            let trimmed = st.trim();
            if trimmed.len() > 32 {
                return Err("plugin state must be at most 32 bytes".into());
            }
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        None => None,
    };
    if upd.summary.len() > 256 {
        return Err("plugin summary must be at most 256 bytes".into());
    }
    let summary = upd.summary.trim().to_string();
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
pub fn update_plugin_tab(
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    plugin_name: &str,
    upd: ExternalPluginTabUpdate,
) -> Result<(), String> {
    let tab_id = upd.tab_id.trim().to_string();
    if tab_id.is_empty()
        || tab_id.len() > 64
        || !tab_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err("tab_id must be 1..=64 ASCII [A-Za-z0-9._-]".into());
    }
    let sides = parse_authorized_sides(peer_uid, &upd.authorized_sides)?;
    let title = upd.title.trim().to_string();
    if title.is_empty() {
        s.external_plugin_tabs.remove(&(conn_id, tab_id));
        return Ok(());
    }
    if title.len() > 64 {
        return Err("tab title must be at most 64 bytes".into());
    }
    if upd.panel.len() > 64
        || upd.columns.len() > 32
        || upd.running_rows.len() > 256
        || upd.body_rows.len() > 2000
        || upd.running_tooltips.len() > 256
        || upd.body_tooltips.len() > 2000
        || upd.warnings.len() > 64
    {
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
            panel: upd.panel,
            columns: upd.columns,
            running_rows: upd.running_rows,
            body_rows: upd.body_rows,
            running_tooltips: upd.running_tooltips,
            body_tooltips: upd.body_tooltips,
            warnings: upd.warnings,
            updated_at: now_unix(),
        },
    );
    Ok(())
}

/// Reconciles an authoritative cloud disk/volume snapshot for `(provider, account)` in the
/// permanent `state_dir/disks.json` ledger. Active disks absent from `disks` in that scope move
/// to permanent history.
pub fn sync_disks(
    d: &Daemon,
    s: &mut State,
    provider: &str,
    account: Option<&str>,
    disks: Vec<ExternalDiskInfo>,
) -> Result<(usize, usize), String> {
    let provider = provider.trim();
    if provider.is_empty() || provider.len() > 64 {
        return Err("provider must be 1..=64 bytes".into());
    }
    if disks.len() > 1024 {
        return Err("sync_disks may report at most 1024 disks".into());
    }
    let mut resolved = Vec::with_capacity(disks.len());
    for mut disk in disks {
        if disk.provider.trim().is_empty() {
            disk.provider = provider.to_string();
        }
        disk.validate()?;
        let alias = disk
            .attached_instance_id
            .as_deref()
            .and_then(|inst| s.machine_aliases.get_alias(&disk.provider, inst))
            .map(str::to_string);
        resolved.push((disk, alias));
    }
    let res = s.disks.sync_disks(provider, account, resolved, now_unix());
    super::persist::save_disks(d, s);
    Ok(res)
}

/// Creates or updates one active cloud disk/volume in the permanent `state_dir/disks.json` ledger.
pub fn upsert_disk(d: &Daemon, s: &mut State, disk: ExternalDiskInfo) -> Result<(), String> {
    disk.validate()?;
    let alias = disk
        .attached_instance_id
        .as_deref()
        .and_then(|inst| s.machine_aliases.get_alias(&disk.provider, inst))
        .map(str::to_string);
    s.disks.upsert_disk(disk, alias, now_unix());
    super::persist::save_disks(d, s);
    Ok(())
}

/// Marks a cloud disk/volume deleted/deprovisioned and archives it to permanent history.
pub fn remove_disk(
    d: &Daemon,
    s: &mut State,
    disk_id: &str,
    reason: &str,
    final_spent: Option<f64>,
) -> Result<bool, String> {
    if disk_id.trim().is_empty() || disk_id.len() > 256 {
        return Err("disk_id must be 1..=256 bytes".into());
    }
    if let Some(spent) = final_spent {
        if !spent.is_finite() || spent < 0.0 {
            return Err("final_spent must be a non-negative finite number".into());
        }
    }
    let removed = s
        .disks
        .remove_disk(disk_id, reason, final_spent, now_unix())
        .is_some();
    if removed {
        super::persist::save_disks(d, s);
    }
    Ok(removed)
}

/// Attaches settled post-release teardown duration and/or final invoice spend to an active or
/// already-closed rental in `state_dir/rentals.json`, enforcing `peer_uid` ownership fail-closed.
pub fn reconcile_rental(
    d: &Daemon,
    s: &mut State,
    peer_uid: u32,
    gpu_id: &str,
    extra_teardown_secs: Option<f64>,
    final_spent: Option<f64>,
) -> Result<bool, String> {
    let trimmed = gpu_id.trim();
    if trimmed.is_empty() || gpu_id.len() > 256 {
        return Err("gpu_id must be 1..=256 bytes".into());
    }
    if let Some(secs) = extra_teardown_secs {
        if !secs.is_finite() || secs < 0.0 {
            return Err("extra_teardown_secs must be a non-negative finite number".into());
        }
    }
    if let Some(spent) = final_spent {
        if !spent.is_finite() || spent < 0.0 {
            return Err("final_spent must be a non-negative finite number".into());
        }
    }
    if extra_teardown_secs.is_none() && final_spent.is_none() {
        return Err("reconcile_rental requires extra_teardown_secs and/or final_spent".into());
    }
    if let Some(gpu) = s.external_gpus.get(trimmed) {
        if peer_uid != 0 && gpu.peer_uid() != peer_uid {
            return Err(format!(
                "external gpu_id {trimmed:?} belongs to uid {} and cannot be reconciled by uid {peer_uid}",
                gpu.peer_uid()
            ));
        }
    }
    let active_wire_id = s
        .rentals
        .active_rentals()
        .iter()
        .rev()
        .find(|r| r.rental_id == trimmed || r.wire_gpu_id == trimmed)
        .map(|r| r.wire_gpu_id.clone());
    let updated = s.rentals.reconcile_provider_teardown_authorized(
        trimmed,
        peer_uid,
        extra_teardown_secs,
        final_spent,
    )?;
    if updated {
        if let (Some(spent), Some(wire_id)) = (final_spent, active_wire_id) {
            if let Some(gpu) = s.external_gpus.get_mut(&wire_id) {
                if let Some(ref mut billing) = gpu.billing {
                    billing.spent = Some(spent);
                }
            }
        }
        super::persist::save_rentals(d, s);
        d.keep();
    }
    Ok(updated)
}

/// Prepares a graceful external provider hot-swap by moving every GPU currently owned by
/// `conn_id` into `ProviderOwner::Detached` for `grace_secs` (`1..=120` s, default `30` s).
/// Preserves GPU state, active jobs, prepared places, telemetry, billing, rental ledger entries,
/// machine aliases, and rental governance until the restarted provider reclaims each GPU via
/// `register_gpu` or `abandon_detached` expires the grace window fail-closed.
pub fn prepare_reload(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    grace_secs: Option<u64>,
) -> Result<usize, String> {
    prepare_reload_at(d, s, conn_id, peer_uid, grace_secs, Instant::now())
}

pub(crate) fn prepare_reload_at(
    d: &Daemon,
    s: &mut State,
    conn_id: u64,
    peer_uid: u32,
    grace_secs: Option<u64>,
    now: Instant,
) -> Result<usize, String> {
    let grace = grace_secs.unwrap_or(DEFAULT_RELOAD_GRACE_SECS);
    if grace == 0 || grace > MAX_RELOAD_GRACE_SECS {
        return Err(format!(
            "grace_secs must be in 1..={MAX_RELOAD_GRACE_SECS} seconds (got {grace})"
        ));
    }
    let until = now + Duration::from_secs(grace);
    let mut count = 0usize;
    for gpu in s.external_gpus.values_mut() {
        let owned_by_conn = matches!(
            &gpu.owner,
            ProviderOwner::Active {
                conn_id: owner_conn,
                peer_uid: owner_uid,
                ..
            } if *owner_conn == conn_id && *owner_uid == peer_uid
        );
        if owned_by_conn {
            gpu.owner = ProviderOwner::Detached {
                peer_uid,
                until,
                reason: DetachedReason::ProviderReload,
                pending_events: Vec::new(),
                entered_cleaning: false,
                entered_draining: false,
            };
            count += 1;
        }
    }
    d.keep();
    eprintln!(
        "gpu-switch: external provider conn {conn_id} prepared reload for {count} GPU(s) (grace {grace}s)"
    );
    Ok(count)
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

/// Expires detached external GPUs (from smooth `gpu-switch` restarts or graceful provider reloads)
/// whose provider did not reconnect within the grace period.
pub fn abandon_detached(d: &Daemon, s: &mut State, now: Instant) {
    let expired: Vec<(String, DetachedReason)> = s
        .external_gpus
        .iter()
        .filter_map(|(id, gpu)| match &gpu.owner {
            ProviderOwner::Detached { until, reason, .. } if *until <= now => {
                Some((id.clone(), *reason))
            }
            _ => None,
        })
        .collect();
    for (gpu_id, reason) in expired {
        let why = match reason {
            DetachedReason::DaemonRestart => {
                "provider did not reconnect within grace period after gpu-switch restarted"
            }
            DetachedReason::ProviderReload => {
                "provider did not reconnect within reload grace period"
            }
        };
        remove_and_notify(d, s, &gpu_id, why);
    }
}

fn remove_and_notify(d: &Daemon, s: &mut State, gpu_id: &str, reason: &str) {
    let Some(gpu) = s.external_gpus.remove(gpu_id) else {
        return;
    };
    super::rental_gov::on_gpu_unregistered(s, &gpu.provider, &gpu.instance_id);
    let last_good = gpu.telemetry.last_telemetry_at.or(Some(gpu.registered_at));
    let now = now_unix();
    let final_spent = gpu.billing.as_ref().and_then(|b| b.spent);
    s.rentals
        .on_gpu_unregistered_with_details(gpu_id, final_spent, None, Some(reason), now);
    super::persist::save_rentals(d, s);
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
    let remaining_sibling: Option<GpuAssignment> = s
        .external_gpus
        .values()
        .filter(|g| g.provider == gpu.provider && g.instance_id == gpu.instance_id)
        .min_by_key(|g| (g.active_conn().is_none(), g.device_ordinal, g.gpu_id.clone()))
        .map(ExternalGpu::assignment);
    let mut affected = Vec::new();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.state == JobState::Queued {
            if let Some(place) = job.place.as_mut() {
                let same_machine = place.prepared_host()
                    == Some((gpu.provider.as_str(), gpu.instance_id.as_str()));
                let same_gpu = place.prepared_gpu_hint() == Some(gpu_id)
                    || place.target.as_ref().is_some_and(|t| t.gpu_id == gpu_id);
                if same_machine || same_gpu {
                    match &remaining_sibling {
                        Some(sib) => {
                            // Keep machine-level preparation metadata intact while at least one
                            // sibling GPU with the same `(provider, instance_id)` stays registered.
                            if place.prepared_provider.is_none() {
                                place.prepared_provider = Some(gpu.provider.clone());
                            }
                            if place.prepared_instance_id.is_none() {
                                place.prepared_instance_id = Some(gpu.instance_id.clone());
                            }
                            if place.prepared_machine.is_none() {
                                place.prepared_machine = Some(gpu.machine_id());
                            }
                            if place.prepared_gpu_id.as_deref() == Some(gpu_id) {
                                place.prepared_gpu_id = None;
                            }
                            if place.target.as_ref().is_some_and(|t| t.gpu_id == gpu_id) {
                                place.target = Some(sib.clone());
                            }
                        }
                        None => {
                            place.clear_prepared_target();
                        }
                    }
                }
            }
        }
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

/// Emits `ProviderEvent::JobReleased` if `gpu_id` is currently registered, records the finished
/// job in `s.rentals`, and persists `rentals.json`.
/// When `verify_on_release` is set on the GPU and no other jobs remain on it, atomically
/// transitions the GPU from `Ready` to `Cleaning` before the next reconcile admission pass so
/// no queued job can race post-release NVML teardown verification.
#[allow(clippy::too_many_arguments)]
pub fn notify_released(
    d: &Daemon,
    s: &mut State,
    gpu_id: &str,
    handle: &str,
    state: JobState,
    gpu_secs: f64,
    job_prep_secs: f64,
    finished_ts: f64,
) {
    if let Some(outcome) = super::rentals::RentalJobOutcome::from_job_state(state) {
        s.rentals
            .on_job_finished(gpu_id, outcome, gpu_secs, job_prep_secs, finished_ts);
    }
    let no_other_running = s.external_running(gpu_id).next().is_none();
    let mut entered_cleaning = false;
    if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
        if gpu.verify_on_release && gpu.state == ExternalGpuState::Ready && no_other_running {
            gpu.state = ExternalGpuState::Cleaning;
            gpu.cleaning_since_ts = Some(finished_ts);
            gpu.idle_since = None;
            entered_cleaning = true;
            if let ProviderOwner::Detached {
                entered_cleaning: detached_cleaning,
                ..
            } = &mut gpu.owner
            {
                *detached_cleaning = true;
            }
        }
        gpu.send_or_buffer(ProviderEvent::JobReleased {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            state,
            gpu_state: gpu.state,
        });
    }
    if entered_cleaning {
        s.rentals
            .on_gpu_state_changed(gpu_id, ExternalGpuState::Cleaning, finished_ts);
    }
    super::persist::save_rentals(d, s);
}

/// True when any queued external job targeting `gpu_id` (or its machine) is actively preparing
/// (`!admissible()` and told/unparked/unstalled) while this GPU sits empty waiting for it.
fn has_preparing_waiter_for_gpu(s: &State, gpu_id: &str) -> bool {
    let Some(gpu) = s.external_gpus.get(gpu_id) else {
        return false;
    };
    s.jobs().any(|j| {
        if j.state != JobState::Queued || j.admissible() || j.spec.idle_only {
            return false;
        }
        let Some(place) = j.place.as_ref() else {
            return false;
        };
        if !place.told() || place.parked || place.stalled || place.ready.is_some() {
            return false;
        }
        if place.prepared_gpu_hint() == Some(gpu_id) {
            return true;
        }
        if place.prepared_host() == Some((gpu.provider.as_str(), gpu.instance_id.as_str())) {
            return true;
        }
        if j.spec
            .execution_target
            .as_ref()
            .and_then(|t| t.gpu_id.as_deref())
            == Some(gpu_id)
        {
            return true;
        }
        place.prepared_host().is_none() && gpu.matches_lookahead(s, j)
    })
}

/// Pushes a primary -> secondary queue control signal (`yield`, `cancel`, `kill`) immediately to
/// the provider owning `gpu_id`, or buffers it if `gpu_id` is temporarily `Detached`.
pub fn notify_job_signal(
    s: &mut State,
    gpu_id: &str,
    handle: &str,
    signal: ExternalJobSignal,
    reason: &str,
) {
    if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
        gpu.send_or_buffer(ProviderEvent::JobSignal {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            signal,
            reason: reason.to_string(),
            restart: false,
            grace_secs: None,
            deadline_unix: None,
            checkpoint_dir: None,
        });
    }
}

/// Pushes a graceful yield signal with explicit grace window and deadline (e.g. rental
/// `MaxRuntime` or `ManualStop` drain) to the provider owning `gpu_id`, or buffers it if
/// `gpu_id` is temporarily `Detached`.
pub fn notify_job_yield_with_grace(
    s: &mut State,
    gpu_id: &str,
    handle: &str,
    reason: &str,
    grace_secs: f64,
    deadline_unix: f64,
) {
    if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
        gpu.send_or_buffer(ProviderEvent::JobSignal {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            signal: ExternalJobSignal::Yield,
            reason: reason.to_string(),
            restart: false,
            grace_secs: Some(grace_secs),
            deadline_unix: Some(deadline_unix),
            checkpoint_dir: None,
        });
    }
}

/// Pushes a host `prepare-restart` signal to an external GPU provider with explicit wire-additive
/// restart metadata (`restart: true`, `grace_secs`, `deadline_unix`, `checkpoint_dir`) while keeping
/// `signal: ExternalJobSignal::Yield` + `"prepare-restart: ..."` for backward compatibility with
/// un-updated providers.
pub fn notify_job_restart_signal(
    s: &mut State,
    gpu_id: &str,
    handle: &str,
    reason: &str,
    grace_secs: f64,
    deadline_unix: f64,
    checkpoint_dir: Option<String>,
) {
    if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
        gpu.send_or_buffer(ProviderEvent::JobSignal {
            gpu_id: gpu_id.to_string(),
            handle: handle.to_string(),
            signal: ExternalJobSignal::Yield,
            reason: format!("prepare-restart: {reason}"),
            restart: true,
            grace_secs: Some(grace_secs),
            deadline_unix: Some(deadline_unix),
            checkpoint_dir,
        });
    }
}

/// Maximum dwell time (seconds) before an `--idle-only --allow-external` job may fill an
/// empty `prefer_busy` external GPU with no normal waiters.
pub const EXTERNAL_IDLE_DWELL_CAP_SECS: f64 = 2.0;

/// Maximum seconds an active external GPU may remain stuck in `Cleaning` with 0 running jobs
/// before `gpu-switch` marks it `Unhealthy` and alerts the owning agent.
pub const CLEANING_STALL_TIMEOUT_SECS: f64 = 60.0;

/// Transitions any connected external GPU stuck in `Cleaning` for >= [`CLEANING_STALL_TIMEOUT_SECS`]
/// with 0 running jobs to `Unhealthy`, stopping lookahead staging onto the hung slot and alerting
/// the machine's `owner_agent_id` (with string-only T3 emergency metadata).
pub fn check_cleaning_stalls(d: &Daemon, s: &mut State, now_ts: f64) -> usize {
    let stalled: Vec<(String, String, String, String, Option<String>, f64)> = s
        .external_gpus
        .values()
        .filter_map(|g| {
            if g.state != ExternalGpuState::Cleaning || g.active_conn().is_none() {
                return None;
            }
            if s.external_running(&g.gpu_id).next().is_some() {
                return None;
            }
            let since = g.cleaning_since_ts?;
            let elapsed = now_ts - since;
            if elapsed < CLEANING_STALL_TIMEOUT_SECS {
                return None;
            }
            let alias = s
                .machine_aliases
                .get_alias(&g.provider, &g.instance_id)
                .map(str::to_string)
                .unwrap_or_else(|| g.machine_id());
            let owner = s
                .rental_gov
                .get(&(g.provider.clone(), g.instance_id.clone()))
                .and_then(|gov| gov.owner_agent_id.clone())
                .or_else(|| g.owner_agent_id.clone());
            Some((
                g.gpu_id.clone(),
                g.provider.clone(),
                g.instance_id.clone(),
                alias,
                owner,
                elapsed,
            ))
        })
        .collect();
    if stalled.is_empty() {
        return 0;
    }
    for (gpu_id, provider, instance_id, alias, owner, elapsed) in &stalled {
        let secs_u64 = elapsed.max(0.0).round() as u64;
        if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
            gpu.state = ExternalGpuState::Unhealthy;
            gpu.cleaning_since_ts = None;
            gpu.idle_since = None;
            gpu.note = Some(format!("cleaning timed out after {secs_u64}s"));
        }
        s.rentals
            .on_gpu_state_changed(gpu_id, ExternalGpuState::Unhealthy, now_ts);
        eprintln!(
            "gpu-switch: external GPU {gpu_id} ({alias}) stuck in Cleaning for {secs_u64}s; marked Unhealthy"
        );
        if let Some(owner_id) = owner.as_deref() {
            let mut meta = serde_json::Map::new();
            meta.insert("machineAlias".into(), serde_json::Value::String(alias.clone()));
            meta.insert("gpuId".into(), serde_json::Value::String(gpu_id.clone()));
            meta.insert("provider".into(), serde_json::Value::String(provider.clone()));
            meta.insert(
                "instanceId".into(),
                serde_json::Value::String(instance_id.clone()),
            );
            meta.insert(
                "cleaningElapsedSecs".into(),
                serde_json::Value::String(secs_u64.to_string()),
            );
            let emergency_id = format!("gpu-switch:cleaning-stall:{gpu_id}:{}", now_ts as u64);
            let msg = format!(
                "FIRST ACTION: call t3_emergency_ack with emergencyId \"{emergency_id}\".\n\
                 External GPU {alias} ({gpu_id}, provider={provider}) stayed stuck in Cleaning for {secs_u64}s (> {}s limit) with no active job and was marked Unhealthy so queued work does not stall.\n\
                 Inspect the provider or release with: gpu-run rental stop {alias} --force --reason \"cleaning stall\"",
                CLEANING_STALL_TIMEOUT_SECS as u64
            );
            d.t3.send_emergency(
                owner_id,
                emergency_id,
                "cleaning_stall".into(),
                msg,
                super::rental_gov::DEFAULT_ACK_TIMEOUT_SECS,
                serde_json::Value::Object(meta),
            );
        }
    }
    super::persist::save_rentals(d, s);
    d.keep();
    stalled.len()
}

/// Shortest remaining time until any active `Cleaning` GPU hits [`CLEANING_STALL_TIMEOUT_SECS`].
pub fn next_cleaning_deadline(s: &State, now_ts: f64) -> Option<Duration> {
    s.external_gpus
        .values()
        .filter(|g| g.state == ExternalGpuState::Cleaning && g.active_conn().is_some())
        .filter_map(|g| g.cleaning_since_ts)
        .map(|since| Duration::from_secs_f64((since + CLEANING_STALL_TIMEOUT_SECS - now_ts).max(0.0)))
        .min()
}

/// True if any non-idle queued job (admissible, preparing, or waiting) matches `gpu_id`.
/// Used to keep `--idle-only --allow-external` filler work strictly behind all normal work on
/// that external GPU.
pub fn has_normal_waiter_for_gpu(s: &State, gpu_id: &str) -> bool {
    let Some(gpu) = s.external_gpus.get(gpu_id) else {
        return false;
    };
    s.jobs().any(|j| {
        if j.state != JobState::Queued || j.spec.idle_only {
            return false;
        }
        if let Some(place) = j.place.as_ref().filter(|p| p.told() && !p.parked && !p.stalled) {
            if place.prepared_gpu_hint() == Some(gpu_id)
                || place.prepared_host() == Some((gpu.provider.as_str(), gpu.instance_id.as_str()))
            {
                return true;
            }
        }
        gpu.matches_job(s, j)
    })
}

/// Refreshes each external GPU's `idle_since` clock (`Ready`, connected, 0 running jobs, and no
/// normal waiters) and returns the set of external GPU IDs that currently have a normal waiter
/// or are no longer `Ready` (so told external-targeted `idle_only` places on them can be revoked).
pub fn update_external_idle_clocks(s: &mut State, now: Instant) -> BTreeSet<String> {
    let gpu_ids: Vec<String> = s.external_gpus.keys().cloned().collect();
    let mut blocked = BTreeSet::new();
    for gpu_id in gpu_ids {
        let is_free_for_idle = {
            let Some(gpu) = s.external_gpus.get(&gpu_id) else {
                continue;
            };
            gpu.state.admits_new()
                && gpu.active_conn().is_some()
                && s.external_running(&gpu_id).next().is_none()
                && !has_normal_waiter_for_gpu(s, &gpu_id)
        };
        if let Some(gpu) = s.external_gpus.get_mut(&gpu_id) {
            if is_free_for_idle {
                gpu.idle_since.get_or_insert(now);
            } else {
                gpu.idle_since = None;
                blocked.insert(gpu_id);
            }
        }
    }
    blocked
}

/// Chooses the best free external GPU eligible for an `--idle-only --allow-external` filler job.
/// Requires 0 running jobs on that GPU, no normal waiters for that GPU, and continuous external
/// idle dwell (`<= 2s` on `prefer_busy` external GPUs so rented capacity fills gaps immediately).
pub fn pick_external_gpu_for_idle(
    s: &State,
    job: &Job,
    now: Instant,
    default_dwell_secs: f64,
) -> Option<String> {
    if !job.spec.idle_only || !job.allows_external() {
        return None;
    }
    let job_dwell = job
        .spec
        .idle_dwell_secs
        .unwrap_or(default_dwell_secs)
        .max(0.0);
    let prepared_gpu = job.place.as_ref().and_then(|p| p.prepared_gpu_hint());
    let prepared_host = job
        .place
        .as_ref()
        .and_then(|p| p.prepared_host())
        .or_else(|| {
            prepared_gpu
                .and_then(|gid| s.external_gpus.get(gid))
                .map(|g| (g.provider.as_str(), g.instance_id.as_str()))
        });
    let rank = |gpu: &ExternalGpu| {
        let same_machine_rank: u8 =
            if prepared_host == Some((gpu.provider.as_str(), gpu.instance_id.as_str())) {
                0
            } else {
                1
            };
        let same_gpu_hint_rank: u8 = if prepared_gpu == Some(gpu.gpu_id.as_str()) {
            0
        } else {
            1
        };
        let cost = gpu.billing.as_ref().map(|m| m.cost_per_hour).unwrap_or(0.0);
        (same_machine_rank, !gpu.prefer_busy, cost, same_gpu_hint_rank)
    };
    s.external_gpus
        .values()
        .filter(|gpu| {
            if !gpu.matches_job(s, job) || !gpu.room_fits(s, job) {
                return false;
            }
            if s.external_running(&gpu.gpu_id).next().is_some()
                || has_normal_waiter_for_gpu(s, &gpu.gpu_id)
            {
                return false;
            }
            let eff_dwell = if gpu.prefer_busy {
                job_dwell.min(EXTERNAL_IDLE_DWELL_CAP_SECS)
            } else {
                job_dwell
            };
            gpu.idle_since.is_some_and(|since| {
                now.saturating_duration_since(since) >= Duration::from_secs_f64(eff_dwell)
            })
        })
        .min_by(|a, b| {
            let (am, apb, ac, ag) = rank(a);
            let (bm, bpb, bc, bg) = rank(b);
            am.cmp(&bm)
                .then_with(|| apb.cmp(&bpb))
                .then_with(|| ac.total_cmp(&bc))
                .then_with(|| ag.cmp(&bg))
                .then_with(|| a.gpu_id.cmp(&b.gpu_id))
        })
        .map(|gpu| gpu.gpu_id.clone())
}

/// True if another admissible non-idle queued job matches `gpu_id` (used for cooperative yield
/// of a running job on an external GPU).
pub fn has_waiter_for_gpu(s: &State, gpu_id: &str) -> bool {
    let Some(gpu) = s.external_gpus.get(gpu_id) else {
        return false;
    };
    s.line().iter().any(|(_, e)| {
        let super::state::Entry::Job(side, id) = e else {
            return false;
        };
        s.job(*side, *id).is_some_and(|j| {
            j.state == JobState::Queued
                && !j.spec.idle_only
                && j.admissible()
                && gpu.matches_job(s, j)
        })
    })
}

/// Chooses the best matching free external GPU for `job`.
/// When `prefer_busy_only` is true, considers only `prefer_busy` external GPUs.
/// Ranking:
/// 1. `same_machine_rank`: `0` for any free GPU on the exact `(provider, instance_id)` where `job`
///    prepared (enabling zero-WAN sibling-GPU handover across `:0`, `:1`, ..., `:N-1`), `1` otherwise.
/// 2. `prefer_busy` (`true` before `false`).
/// 3. Lower `cost_per_hour` (owned/unmetered = `0.0`).
/// 4. `same_gpu_hint_rank`: `0` if `gpu_id == prepared_gpu_id`, `1` otherwise (late tie-breaker
///    among simultaneously free GPUs on the same machine).
/// 5. Deterministic `gpu_id` order.
pub fn pick_external_gpu(s: &State, job: &Job, prefer_busy_only: bool) -> Option<String> {
    let prepared_gpu = job.place.as_ref().and_then(|p| p.prepared_gpu_hint());
    let prepared_host = job
        .place
        .as_ref()
        .and_then(|p| p.prepared_host())
        .or_else(|| {
            prepared_gpu
                .and_then(|gid| s.external_gpus.get(gid))
                .map(|g| (g.provider.as_str(), g.instance_id.as_str()))
        });
    let rank = |gpu: &ExternalGpu| {
        let same_machine_rank: u8 =
            if prepared_host == Some((gpu.provider.as_str(), gpu.instance_id.as_str())) {
                0
            } else {
                1
            };
        let same_gpu_hint_rank: u8 = if prepared_gpu == Some(gpu.gpu_id.as_str()) {
            0
        } else {
            1
        };
        let cost = gpu.billing.as_ref().map(|m| m.cost_per_hour).unwrap_or(0.0);
        (same_machine_rank, !gpu.prefer_busy, cost, same_gpu_hint_rank)
    };
    s.external_gpus
        .values()
        .filter(|gpu| !prefer_busy_only || gpu.prefer_busy)
        .filter(|gpu| gpu.matches_job(s, job) && gpu.room_fits(s, job))
        .min_by(|a, b| {
            let (am, apb, ac, ag) = rank(a);
            let (bm, bpb, bc, bg) = rank(b);
            am.cmp(&bm)
                .then_with(|| apb.cmp(&bpb))
                .then_with(|| ac.total_cmp(&bc))
                .then_with(|| ag.cmp(&bg))
                .then_with(|| a.gpu_id.cmp(&b.gpu_id))
        })
        .map(|gpu| gpu.gpu_id.clone())
}

/// Human-readable wait reason for a job waiting on external GPU capacity.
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
                if let Err(why) = match_gpu_hardware(&gpu.hardware_profile(), job) {
                    format!("external GPU {pin} incompatible: {why}")
                } else if gpu.detached_until().is_some() {
                    format!("waiting for external GPU {pin} provider to reconnect")
                } else if !gpu.state.admits_new() {
                    format!("waiting for external GPU {pin} (state: {})", gpu.state.as_str())
                } else if let Err(why) = gpu.fits_budget(s, job) {
                    format!("waiting: {why}")
                } else {
                    format!("waiting for external GPU {pin} to become free")
                }
            }
            _ => format!("waiting for external GPU {pin} to register"),
        };
    }
    let any_ready_fitting = s.external_gpus.values().any(|gpu| gpu.matches_job(s, job));
    if any_ready_fitting {
        return format!("waiting for a matching external GPU ({runner}) to become free");
    }
    if let Some(budget_err) = s
        .external_gpus
        .values()
        .filter(|gpu| {
            gpu.state.admits_new()
                && gpu.active_conn().is_some()
                && gpu.matches_job_constraints(job)
        })
        .find_map(|gpu| gpu.fits_budget(s, job).err())
    {
        return format!("waiting: {budget_err}");
    }
    let any_cleaning = s.external_gpus.values().any(|gpu| {
        gpu.state == ExternalGpuState::Cleaning
            && gpu.active_conn().is_some()
            && gpu.matches_job_constraints(job)
            && gpu.fits_budget(s, job).is_ok()
    });
    if any_cleaning {
        format!("waiting for a matching external GPU ({runner}) to finish cleaning")
    } else if s.external_gpus.values().any(|gpu| {
        gpu.detached_until().is_some()
            && gpu.matches_job_constraints(job)
            && gpu.fits_budget(s, job).is_ok()
    }) {
        format!("waiting for a matching external GPU ({runner}) provider to reconnect")
    } else {
        format!("waiting for a matching external GPU ({runner}) to register")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{parse_compute_cap, ExecutionTarget};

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
    fn gpu_class_and_sm_arch_normalization() {
        assert_eq!(
            normalize_gpu_class("NVIDIA RTX PRO 6000 Blackwell Server Edition"),
            "rtx_pro_6000"
        );
        assert_eq!(normalize_gpu_class("NVIDIA GeForce RTX 5090"), "rtx_5090");
        assert_eq!(normalize_gpu_class("RTX-5080"), "rtx_5080");
        assert_eq!(normalize_gpu_class("NVIDIA GB200"), "gb200");
        assert_eq!(normalize_gpu_class("NVIDIA GB300"), "gb300");
        assert_eq!(normalize_gpu_class("NVIDIA B200"), "b200");
        assert_eq!(normalize_gpu_class("NVIDIA B300"), "b300");
        assert_eq!(normalize_gpu_class("NVIDIA H100 80GB HBM3"), "h100");
        assert_eq!(parse_compute_cap("12.0").unwrap(), [12, 0]);
        assert_eq!(parse_compute_cap("sm_120").unwrap(), [12, 0]);
        assert_eq!(parse_compute_cap("sm_120a").unwrap(), [12, 0]);
        assert_eq!(parse_compute_cap("sm_100a").unwrap(), [10, 0]);
        assert_eq!(parse_compute_cap("sm_103a").unwrap(), [10, 3]);
        assert_eq!(parse_compute_cap("sm_90a").unwrap(), [9, 0]);
        assert!(parse_compute_cap("sm_abc").is_err());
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
            runner: Some("opsec".into()),
            min_compute_cap: Some([9, 0]),
            exact_compute_cap: Some([8, 9]),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(ExecutionTarget {
            min_sm_count: Some(180),
            max_sm_count: Some(120),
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
            allowed_gpu_classes: vec!["rtx_5090".into(), "rtx_pro_6000".into()],
            allowed_compute_caps: vec![[12, 0]],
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
        let make_job = |id: u64, target: ExecutionTarget, expected: Option<i64>| Job {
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
            no_util_budget_warned_run: 0,
            no_util_budget_stage: 0,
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
                expected_runtime_secs: expected,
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
                notify_on_complete: false,
                notify_message: None,
                kill_grace_secs: None,
                work_id: None,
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
            checkpoint_saved: false,
            self_leased: false,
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
                Some(600),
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
                    allowed_compute_caps: vec![[12, 0]],
                    ..Default::default()
                },
                Some(1800),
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
        assert_eq!(demand.requested_compute_caps, vec![[12, 0]]);
        assert_eq!(demand.max_expected_runtime_secs, Some(1800));
    }

    #[test]
    fn compute_demand_calibrates_backlog_classes_local_ineligible_and_deduplicates() {
        use std::collections::BTreeMap;
        use std::time::Duration;
        use crate::protocol::{Card, JobSpec, Mode, Placement, WatchdogPolicy};
        use crate::switch::state::{Conn, Job, SideJobs};

        let mut s = State::new(Duration::from_secs(1), true);
        let t_now = Instant::now();
        let now_ts = 20_000.0;
        // Local card is an RTX 5090 (32 GiB).
        crate::switch::card::tests::set_sample(
            &mut s,
            crate::gpu::Sample {
                memory: Some((32 << 30, 32 << 30)),
                card: Card {
                    name: "NVIDIA GeForce RTX 5090".into(),
                    gpu_class: Some("rtx_5090".into()),
                    compute_cap: Some([12, 0]),
                    sm_count: Some(170),
                    memory_total_mib: 32 * 1024,
                    ..Default::default()
                },
                ..Default::default()
            },
            t_now,
        );

        let side = Side::Host(1000);
        let mut jobs = BTreeMap::new();
        let make_job = |id: u64,
                        state: JobState,
                        category: Category,
                        expected: Option<i64>,
                        target: Option<ExecutionTarget>,
                        submitted_at: f64,
                        started_at: Option<f64>,
                        finished_at: Option<f64>,
                        runs: u32,
                        idle_only: bool| Job {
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
            no_util_budget_warned_run: 0,
            no_util_budget_stage: 0,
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
                category,
                cooperative: false,
                priority: 0,
                max_priority: None,
                max_runtime_secs: None,
                expected_runtime_secs: expected,
                watchdog: WatchdogPolicy::Standard,
                share: None,
                turn_secs: None,
                idle_only,
                idle_dwell_secs: None,
                prepare_lead_secs: None,
                startup: None,
                host_memory_bytes: None,
                agent_id: None,
                identity: None,
                cluster: None,
                mean_power_alert_watts: None,
                mean_usage_alert_percent: None,
                execution_target: target,
                notify_on_complete: false,
                notify_message: None,
                kill_grace_secs: None,
                work_id: None,
            },
            share: "host-1000".into(),
            cmd: Vec::new(),
            label: Some("bench_fam".into()),
            group: None,
            lease: true,
            token: String::new(),
            cwd: String::new(),
            log: String::new(),
            state,
            exit_code: None,
            signal: None,
            error: None,
            runner_pid: 1,
            pid_inner: None,
            pid_host: Some(1),
            submitted_at,
            started_at,
            finished_at,
            archived: false,
            entered_ns: id,
            key: Placement { class: 1, ns: id },
            requeued: false,
            runs,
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
            checkpoint_saved: false,
            self_leased: false,
            cached_terminal_json: None,
            conn: Conn::Detached {
                until: t_now + Duration::from_secs(60),
            },
        };

        // Historical Benchmark jobs (exact bucket >= 2 samples: 18s and 22s -> mean = 20.0s).
        jobs.insert(
            1,
            make_job(
                1,
                JobState::Done,
                Category::Benchmark,
                Some(300),
                None,
                10_000.0,
                Some(10_010.0),
                Some(10_028.0),
                1,
                false,
            ),
        );
        jobs.insert(
            2,
            make_job(
                2,
                JobState::Done,
                Category::Benchmark,
                Some(300),
                None,
                10_100.0,
                Some(10_110.0),
                Some(10_132.0),
                1,
                false,
            ),
        );

        // Active local Train job (expected 600s, started 122s ago -> elapsed quantized to 120s -> 480s left).
        jobs.insert(
            3,
            make_job(
                3,
                JobState::Running,
                Category::Train,
                Some(600),
                None,
                now_ts - 130.0,
                Some(now_ts - 122.0),
                None,
                1,
                false,
            ),
        );

        // Local-only queued Test job (expected 100s -> cold-start 3.0 + 1.5 = 4.5s local backlog only).
        jobs.insert(
            4,
            make_job(
                4,
                JobState::Queued,
                Category::Test,
                Some(100),
                None,
                now_ts - 20.0,
                None,
                None,
                0,
                false,
            ),
        );

        // Queued --opsec --gpu-class rtx_pro_6000 with allow_local=true (local-ineligible via local_hardware_match!).
        // Hits Tier 2 exact bucket (20.0s) + 1.5s handover = 21.5s; raw = 300.0; wait = 33s -> 30.0s.
        jobs.insert(
            5,
            make_job(
                5,
                JobState::Queued,
                Category::Benchmark,
                Some(300),
                Some(ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: true,
                    allow_external: true,
                    opsec: Some(true),
                    allowed_gpu_classes: vec!["rtx_pro_6000".into()],
                    ..Default::default()
                }),
                now_ts - 33.0,
                None,
                None,
                0,
                false,
            ),
        );

        // Queued --opsec --gpu-class b200 with allow_local=false (Train 1800s -> 1800.0 + 1.5 = 1801.5s; wait = 12s -> 10.0s).
        jobs.insert(
            6,
            make_job(
                6,
                JobState::Queued,
                Category::Train,
                Some(1800),
                Some(ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    allowed_gpu_classes: vec!["b200".into()],
                    ..Default::default()
                }),
                now_ts - 12.0,
                None,
                None,
                0,
                false,
            ),
        );

        // Queued --opsec without gpu-class (allow_local=true -> local-eligible on RTX 5090, class "any").
        // Eval 100s -> cold-start 12.0 + 1.5 = 13.5s; counts in BOTH external demand AND local backlog!
        jobs.insert(
            7,
            make_job(
                7,
                JobState::Queued,
                Category::Eval,
                Some(100),
                Some(ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: true,
                    allow_external: true,
                    opsec: Some(true),
                    ..Default::default()
                }),
                now_ts - 7.0,
                None,
                None,
                0,
                false,
            ),
        );

        // Idle-only local job must be ignored by both external demand and local backlog.
        jobs.insert(
            8,
            make_job(
                8,
                JobState::Queued,
                Category::Train,
                Some(7200),
                None,
                now_ts - 500.0,
                None,
                None,
                0,
                true,
            ),
        );

        s.sides.insert(
            side,
            SideJobs {
                prefix: "s".into(),
                next_id: 9,
                jobs,
            },
        );

        let d1 = compute_demand_at(&s, side, &["opsec".into()], now_ts, t_now);
        assert_eq!(d1.eligible_queued, 3);
        assert_eq!(d1.requested_gpu_classes, vec!["b200", "rtx_pro_6000"]);
        assert_eq!(d1.raw_expected_queued_secs, 2200.0);
        // 21.5 (rtx_pro_6000) + 1801.5 (b200) + 13.5 (any) = 1836.5
        assert_eq!(d1.estimated_queued_gpu_secs, 1836.5);
        // Only rtx_pro_6000 (hardware-incompatible with local 5090) + b200 (!allow_local) = 1823.0
        assert_eq!(d1.estimated_local_ineligible_gpu_secs, 1823.0);
        // Active local Train (480.0) + local-only Test (4.5) + local-eligible opsec Eval (13.5) = 498.0
        assert_eq!(d1.estimated_local_backlog_secs, 498.0);
        assert_eq!(
            d1.demand_by_class,
            vec![
                ClassDemand {
                    gpu_class: "any".into(),
                    queued: 1,
                    estimated_queued_gpu_secs: 13.5,
                    estimated_local_ineligible_gpu_secs: 0.0,
                    oldest_wait_secs: 5.0,
                    categories: vec![Category::Eval],
                    interruptible_eligible_queued: 1,
                    all_allows_china: false,
                    min_pci_gen: None,
                    min_gpu_lanes: None,
                    min_host_ram_bytes: None,
                },
                ClassDemand {
                    gpu_class: "b200".into(),
                    queued: 1,
                    estimated_queued_gpu_secs: 1801.5,
                    estimated_local_ineligible_gpu_secs: 1801.5,
                    oldest_wait_secs: 10.0,
                    categories: vec![Category::Train],
                    interruptible_eligible_queued: 0,
                    all_allows_china: false,
                    min_pci_gen: None,
                    min_gpu_lanes: None,
                    min_host_ram_bytes: None,
                },
                ClassDemand {
                    gpu_class: "rtx_pro_6000".into(),
                    queued: 1,
                    estimated_queued_gpu_secs: 21.5,
                    estimated_local_ineligible_gpu_secs: 21.5,
                    oldest_wait_secs: 30.0,
                    categories: vec![Category::Benchmark],
                    interruptible_eligible_queued: 1,
                    all_allows_china: false,
                    min_pci_gen: None,
                    min_gpu_lanes: None,
                    min_host_ram_bytes: None,
                },
            ]
        );

        // Deduplication: advancing time by 1.5s stays inside the same 5s buckets -> identical demand!
        let d2 = compute_demand_at(&s, side, &["opsec".into()], now_ts + 1.5, t_now);
        assert_eq!(d1, d2);

        // Advancing by 6.0s crosses 5s wait/elapsed buckets -> demand changes cleanly.
        let d3 = compute_demand_at(&s, side, &["opsec".into()], now_ts + 6.0, t_now);
        assert_ne!(d1, d3);

        // Wire round-trip via ProviderEvent::Demand preserves all calibrated fields.
        let ev = d1.to_event();
        let encoded = serde_json::to_string(&ev).unwrap();
        let decoded: ProviderEvent = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, ev);

        // Agent attribution: set distinct agent IDs on queued external jobs and verify
        // top_queued_agent_id (oldest/highest-priority) and demanding_agent_by_class.
        s.job_mut(side, 5).unwrap().spec.agent_id = Some("T3-agent-pro6000".into());
        s.job_mut(side, 6).unwrap().spec.agent_id = Some("T3-agent-b200".into());
        s.job_mut(side, 7).unwrap().spec.agent_id = Some("T3-agent-any".into());
        let d_agents = compute_demand_at(&s, side, &["opsec".into()], now_ts, t_now);
        assert_ne!(d1, d_agents, "agent attribution change must trigger demand diff");
        assert_eq!(
            d_agents.top_queued_agent_id.as_deref(),
            Some("T3-agent-pro6000")
        );
        assert_eq!(
            d_agents.demanding_agent_by_class,
            BTreeMap::from([
                ("any".into(), "T3-agent-any".into()),
                ("b200".into(), "T3-agent-b200".into()),
                ("rtx_pro_6000".into(), "T3-agent-pro6000".into()),
            ])
        );
        // Giving job 6 max_priority makes it top_queued_agent_id!
        s.job_mut(side, 6).unwrap().spec.max_priority = Some(10);
        let d_prio = compute_demand_at(&s, side, &["opsec".into()], now_ts, t_now);
        assert_eq!(d_prio.top_queued_agent_id.as_deref(), Some("T3-agent-b200"));
        assert_ne!(d_agents, d_prio);

        // When eligible_queued == 0, unrelated local backlog changes must NOT cause ExternalDemand
        // inequality (avoiding spurious ProviderEvent::Demand pushes while idle).
        let mut s_idle = State::new(Duration::from_secs(1), true);
        let d_empty = compute_demand_at(&s_idle, side, &["opsec".into()], now_ts, t_now);
        assert_eq!(d_empty.eligible_queued, 0);
        assert_eq!(d_empty.estimated_local_backlog_secs, 0.0);
        let mut local_only = BTreeMap::new();
        local_only.insert(
            1,
            make_job(
                1,
                JobState::Running,
                Category::Train,
                Some(600),
                None,
                now_ts - 10.0,
                Some(now_ts - 10.0),
                None,
                1,
                false,
            ),
        );
        s_idle.sides.insert(
            side,
            SideJobs {
                prefix: "s".into(),
                next_id: 2,
                jobs: local_only,
            },
        );
        let d_local_busy = compute_demand_at(&s_idle, side, &["opsec".into()], now_ts, t_now);
        assert_eq!(d_local_busy.eligible_queued, 0);
        assert_eq!(d_local_busy.estimated_local_backlog_secs, 590.0);
        assert_eq!(
            d_empty, d_local_busy,
            "local-only backlog changes must not push spurious demand events when eligible_queued == 0"
        );
    }

    #[test]
    fn update_telemetry_drives_external_timing_police_and_view_across_remote_intervals() {
        use crate::protocol::{JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::preparation::Place;

        const S: u64 = 1_000_000_000;
        let side = Side::Host(1000);
        let conn_id = 77u64;
        let gpu_id = "colab-g4:0";
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "colab",
            "g4-vm",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"transport": "ssh"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        d.with(|s| register_gpu(&d, s, conn_id, 1000, tx, reg).unwrap());

        let (id, _job_rx) = enter(
            &d,
            side,
            JobSpec {
                mode: Mode::Exclusive,
                ..spec(Some("uid-1000"))
            },
            false,
            None,
        );
        let t0 = 1_000 * S;
        let handle = d.with(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t0);
            job.place = Some(Place {
                told_at: Some(1_000.0),
                ready_at: Some(1_380.0),
                ..Place::default()
            });
            // Simulate a job restored from a pre-fix state where local startup.rs tripped startup_fired.
            job.police.startup_since = Some(Instant::now());
            job.police.startup_fired = true;
            job.handle.clone()
        });

        let (mut kept, _) = d.unsaved();
        kept.borrow_and_update();

        // Phase 1: 3s remote telemetry cadence with genuine 0 VRAM and 0% util during initial remote startup.
        for offset in [2, 5] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(0)
                .with_utilization(Some(0), Some(0))
                .with_power(Some(50.0), Some(600.0))
                .with_processes(vec![]);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        d.with(|s| {
            let job = s.job(side, id).unwrap();
            let snap = job.timing.as_ref().unwrap().snapshot(t0 + 5 * S);
            assert!((snap.no_vram_seconds - 3.0).abs() < 1e-6);
            assert!((snap.no_utilisation_seconds - 3.0).abs() < 1e-6);
            assert!((snap.preparation_seconds - 5.0).abs() < 1e-6);
            assert!(!job.police.allocated);
        });

        // Phase 2: Remote worker allocates 25.8 GiB VRAM and computes at 100% SM util across 3s updates.
        let active_proc = || {
            vec![ExternalGpuProcess {
                pid: 27241,
                vram_bytes: Some(27_700_000_000),
                ram_bytes: Some(12 << 30),
                cpu_cores: Some(4.0),
                sm_util_pct: Some(100),
                mem_util_pct: Some(65),
                job_handle: Some(handle.clone()),
                name: Some("train".into()),
            }]
        };
        let first_active = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
            .with_vram_used(27_700_000_000)
            .with_utilization(Some(100), Some(65))
            .with_power(Some(604.0), Some(600.0))
            .with_processes(active_proc());
        d.with(|s| update_telemetry_at(&d, s, conn_id, first_active, t0 + 8 * S).unwrap());
        assert!(
            kept.has_changed().unwrap(),
            "first remote VRAM allocation transition must trigger durable persist"
        );
        kept.borrow_and_update();

        for offset in [11, 14, 17] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(27_700_000_000)
                .with_utilization(Some(100), Some(65))
                .with_power(Some(604.0), Some(600.0))
                .with_processes(active_proc());
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        assert!(
            !kept.has_changed().unwrap(),
            "steady active remote ticks must not spam durable persist"
        );

        d.with(|s| {
            let job = s.job(side, id).unwrap();
            assert!(job.police.allocated);
            assert!(job.police.startup_since.is_none());
            assert!(!job.police.startup_fired);
            assert!(job.police.used_compute);
            assert!(!job.starting());
            // Much later snapshot: preparation_seconds remains bounded at 8.0s (not gpu_seconds = 100.0s).
            let snap = job.timing.as_ref().unwrap().snapshot(t0 + 100 * S);
            assert!((snap.preparation_seconds - 8.0).abs() < 1e-6);
            assert!((snap.gpu_seconds - 100.0).abs() < 1e-6);
            assert!((snap.no_vram_seconds - 3.0).abs() < 1e-6);
            assert!((snap.no_utilisation_seconds - 3.0).abs() < 1e-6);

            // Status view reports running (not starting/prep) and bounded host_prep + gpu_init.
            let mut own = crate::switch::view::own_job_of(s, side, job);
            own.timing = Some(snap);
            assert_eq!(crate::status_view::display_state(&own), "running");
            assert!(own.gpu_phase.is_none());
            assert!(
                (crate::status_view::prep_seconds(&own).unwrap() - 388.0).abs() < 1e-6,
                "prep_seconds must freeze at host_prep (380s) + gpu_init (8s)"
            );
        });

        // Phase 3: Remote VRAM stays allocated, but SM util genuinely drops to 0% over 3s intervals.
        let idle_proc = || {
            vec![ExternalGpuProcess {
                pid: 27241,
                vram_bytes: Some(27_700_000_000),
                ram_bytes: Some(12 << 30),
                cpu_cores: Some(1.0),
                sm_util_pct: Some(0),
                mem_util_pct: Some(0),
                job_handle: Some(handle.clone()),
                name: Some("train".into()),
            }]
        };
        for offset in [20, 23, 26] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(27_700_000_000)
                .with_utilization(Some(0), Some(0))
                .with_power(Some(70.0), Some(600.0))
                .with_processes(idle_proc());
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        d.with(|s| {
            let snap = s
                .job(side, id)
                .unwrap()
                .timing
                .as_ref()
                .unwrap()
                .snapshot(t0 + 26 * S);
            assert!((snap.no_vram_seconds - 3.0).abs() < 1e-6);
            assert!((snap.no_utilisation_seconds - 9.0).abs() < 1e-6);
        });

        // Phase 4: Remote process frees VRAM over 3s intervals -> no_vram_seconds resumes accruing.
        for offset in [29, 32] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(0)
                .with_utilization(Some(0), Some(0))
                .with_power(Some(50.0), Some(600.0))
                .with_processes(vec![]);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        d.with(|s| {
            let snap = s
                .job(side, id)
                .unwrap()
                .timing
                .as_ref()
                .unwrap()
                .snapshot(t0 + 32 * S);
            assert!((snap.no_vram_seconds - 6.0).abs() < 1e-6);
            assert!((snap.no_utilisation_seconds - 15.0).abs() < 1e-6);
            assert!((snap.preparation_seconds - 8.0).abs() < 1e-6);
        });
    }

    #[test]
    fn update_telemetry_handles_sole_exclusive_fallback_and_unknown_metrics() {
        use crate::protocol::{JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};

        const S: u64 = 1_000_000_000;
        let side = Side::Host(1000);
        let conn_id = 88u64;
        let gpu_id = "vast-9:0";
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "vast",
            "9",
            0,
            "NVIDIA H100 80GB HBM3",
            [9, 0],
            80u64 << 30,
            serde_json::json!({"transport": "ssh"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        d.with(|s| register_gpu(&d, s, conn_id, 1000, tx, reg).unwrap());

        let (id, _job_rx) = enter(
            &d,
            side,
            JobSpec {
                mode: Mode::Exclusive,
                ..spec(Some("uid-1000"))
            },
            false,
            None,
        );
        let t0 = 500 * S;
        let handle = d.with(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t0);
            job.handle.clone()
        });

        // 1. Sole exclusive fallback when provider omits `processes` (`None`): vram_used_bytes > 0 clears prep
        //    and sets allocated=true; missing gpu_util_pct leaves compute unknown (never accrues no_util).
        for offset in [4, 7] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(20u64 << 30)
                .with_power(Some(350.0), Some(700.0));
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        d.with(|s| {
            let job = s.job(side, id).unwrap();
            let snap = job.timing.as_ref().unwrap().snapshot(t0 + 50 * S);
            assert!(job.police.allocated);
            assert!((snap.preparation_seconds - 4.0).abs() < 1e-6);
            assert_eq!(snap.no_vram_seconds, 0.0);
            assert_eq!(snap.no_utilisation_seconds, 0.0);
        });

        // 2. Matched process with unknown per-process vram_bytes: None never falsely accrues no_vram_seconds.
        for offset in [10, 13] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(0)
                .with_utilization(Some(85), Some(40))
                .with_processes(vec![ExternalGpuProcess {
                    pid: 999,
                    vram_bytes: None,
                    ram_bytes: None,
                    cpu_cores: None,
                    sm_util_pct: Some(85),
                    mem_util_pct: Some(40),
                    job_handle: Some(handle.clone()),
                    name: Some("worker".into()),
                }]);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        d.with(|s| {
            let job = s.job(side, id).unwrap();
            let snap = job.timing.as_ref().unwrap().snapshot(t0 + 13 * S);
            assert_eq!(snap.no_vram_seconds, 0.0);
            assert_eq!(snap.no_utilisation_seconds, 0.0);
            assert!(job.police.used_compute);
        });
    }

    #[test]
    fn prepared_remote_machine_tracks_lifecycle_sibling_unregister_and_same_machine_admission() {
        use crate::protocol::{
            ExecutionTarget, ExternalGpuRegistration, ExternalGpuState, JobSpec, MachineBilling,
            Mode, ReadyFigures,
        };
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::preparation;

        let side = Side::Host(1000);
        let (d, _dir) = daemon(serde_json::json!({
            "preparation_places": 4,
            "preparation_memory_throttle": false,
            "external_preparation_places_per_gpu": 4,
        }));
        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx2, _rx2) = mpsc::unbounded_channel();
        let t0 = Instant::now();

        let make_reg = |gpu_id: &str,
                        provider: &str,
                        instance_id: &str,
                        ord: u32,
                        prefer_busy: bool,
                        cost: Option<f64>| {
            let mut reg = ExternalGpuRegistration::untrusted_opsec(
                gpu_id,
                provider,
                instance_id,
                ord,
                "NVIDIA RTX PRO 6000 Blackwell",
                [12, 0],
                96u64 << 30,
                serde_json::json!({"host": format!("{instance_id}.internal"), "port": 22000 + ord}),
            )
            .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
            reg.prefer_busy = prefer_busy;
            reg.verify_on_release = false;
            reg.billing = cost.map(|c| MachineBilling {
                account: "acc".into(),
                unit: "USD".into(),
                cost_per_hour: c,
                remaining_budget: Some(100.0),
                spent: None,
            });
            reg
        };

        // Machine M has 2 GPUs (`m:0`, `m:1`) with `prefer_busy=false` and cost $4/hr.
        // Machine Other (`a-other:0`) sorts lexicographically earlier, is cheaper ($1/hr), AND has `prefer_busy=true`!
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx1.clone(), make_reg("m:0", "colab", "gpu-g4-s-pair", 0, false, Some(4.0))).unwrap();
            register_gpu(&d, s, 1, 1000, tx1.clone(), make_reg("m:1", "colab", "gpu-g4-s-pair", 1, false, Some(4.0))).unwrap();
            register_gpu(&d, s, 2, 1000, tx2.clone(), make_reg("a-other:0", "vast", "other-1", 0, true, Some(1.0))).unwrap();

            // Verify ExternalGpu::assignment() populates instance_id cleanly.
            let a0 = s.external_gpus.get("m:0").unwrap().assignment();
            assert_eq!(a0.provider.as_deref(), Some("colab"));
            assert_eq!(a0.instance_id.as_deref(), Some("gpu-g4-s-pair"));
            assert_eq!(a0.machine_id().as_deref(), Some("colab-gpu-g4-s-pair"));
            assert_eq!(s.external_gpus.get("m:0").unwrap().machine_id(), "colab-gpu-g4-s-pair");
        });

        let auto_target = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            prefer_external: Some(true),
            opsec: Some(true),
            ..Default::default()
        };

        // Occupy `m:0` and `a-other:0` (and keep `m:1` occupied initially) so lookahead wakes a place on `m:0`.
        let make_job = |target: ExecutionTarget| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            expected_runtime_secs: Some(60),
            execution_target: Some(target),
            ..spec(Some("uid-1000"))
        };
        let (hold_m0, _) = enter(&d, side, make_job(auto_target.clone()), false, None);
        let (hold_m1, _) = enter(&d, side, make_job(auto_target.clone()), false, None);
        let (hold_other, _) = enter(&d, side, make_job(auto_target.clone()), false, None);
        d.with(|s| {
            for (id, gid) in [(hold_m0, "m:0"), (hold_m1, "m:1"), (hold_other, "a-other:0")] {
                let j = s.job_mut(side, id).unwrap();
                j.state = JobState::Running;
                j.assigned_gpu = Some(gid.into());
                j.runs = 1;
            }
        });

        // Enter a hybrid (`auto`) place and record its external preparation on `m:0`.
        let (place_id, _) = enter(&d, side, make_job(auto_target.clone()), true, None);
        d.with(|s| {
            let assign_m0 = s.external_gpus.get("m:0").unwrap().assignment();
            let job = s.job_mut(side, place_id).unwrap();
            let p = job.place.as_mut().unwrap();
            p.told_at = Some(now_unix());
            p.told_instant = Some(t0);
            p.set_prepared_target(Some(assign_m0));

            // 1. Place fields + OwnJob view + JSON + DEVICE column while `preparing`.
            assert_eq!(p.prepared_gpu_id.as_deref(), Some("m:0"));
            assert_eq!(p.prepared_provider.as_deref(), Some("colab"));
            assert_eq!(p.prepared_instance_id.as_deref(), Some("gpu-g4-s-pair"));
            assert_eq!(p.prepared_machine.as_deref(), Some("colab-gpu-g4-s-pair"));
            let own = crate::switch::view::own_job_of(s, side, s.job(side, place_id).unwrap());
            assert_eq!(own.prepared_machine.as_deref(), Some("colab-gpu-g4-s-pair"));
            let json_val = serde_json::to_value(&own).unwrap();
            assert_eq!(json_val["prepared_machine"], "colab-gpu-g4-s-pair");
            let status_view = crate::switch::view::status(&d, s, side, None, t0);
            let panel_text = crate::status_view::panel(&status_view).join("\n");
            assert!(
                panel_text.contains("colab-1")
                    && panel_text.contains("Google Colab")
                    && !panel_text.contains("gpu-g4-s-pair"),
                "{panel_text}"
            );
            let table_text = crate::status_view::jobs(&status_view, false, crate::status_view::Listing::Whole).join("\n");
            let row = table_text
                .lines()
                .find(|l| l.contains(&format!("execution-{}", own.handle)))
                .unwrap_or_else(|| panic!("missing row for {} in:\n{table_text}", own.handle));
            assert!(
                row.contains("preparing")
                    && row.contains("Google Colab")
                    && !row.contains(" auto ")
                    && !row.contains("gpu-g4-s-pair"),
                "preparing remote job must show human provider (no raw UID, not auto): {row}"
            );
            let prov_tip = crate::status_view::cell_tooltip(
                &status_view,
                false,
                &crate::live_config::LivePrefs::default(),
                &crate::status_view::RowKey::Own(own.id),
                crate::live_config::ColId::Provider,
            )
            .expect("provider tooltip");
            let tip_body = prov_tip.lines.join("\n");
            assert!(
                tip_body.contains("colab-1") && tip_body.contains("gpu-g4-s-pair"),
                "provider tooltip must include full instance metadata: {tip_body}"
            );

            // 2. Mark Ready: PROVIDER still shows remote machine (`Google Colab`), not `auto`.
            preparation::ready(
                s.job_mut(side, place_id).unwrap(),
                ReadyFigures {
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    max_runtime_secs: None,
                    shutdown_grace_secs: Some(5.0),
                },
            )
            .unwrap();
            let own_ready = crate::switch::view::own_job_of(s, side, s.job(side, place_id).unwrap());
            assert_eq!(own_ready.prepared_machine.as_deref(), Some("colab-gpu-g4-s-pair"));
            assert_eq!(crate::status_view::display_state(&own_ready), "ready");
            let status_ready = crate::switch::view::status(&d, s, side, None, t0);
            let table_ready = crate::status_view::jobs(&status_ready, false, crate::status_view::Listing::Whole).join("\n");
            let ready_row = table_ready
                .lines()
                .find(|l| l.contains(&format!("execution-{}", own_ready.handle)))
                .unwrap_or_else(|| panic!("missing ready row for {} in:\n{table_ready}", own_ready.handle));
            assert!(
                ready_row.contains("ready")
                    && ready_row.contains("Google Colab")
                    && !ready_row.contains(" auto ")
                    && !ready_row.contains("gpu-g4-s-pair"),
                "ready remote job must show human provider (no raw UID, not auto): {ready_row}"
            );

            // 3. Multi-GPU same-machine admission: free `m:1` AND `a-other:0` while `m:0` stays busy.
            //    Even though `a-other:0` has prefer_busy=true, lower cost, and earlier gpu_id,
            //    `m:1` (same machine as `m:0`) MUST win (same_machine_rank = 0 < 1)!
            s.job_mut(side, hold_m1).unwrap().state = JobState::Done;
            s.job_mut(side, hold_other).unwrap().state = JobState::Done;
            let picked = pick_external_gpu(s, s.job(side, place_id).unwrap(), false);
            assert_eq!(
                picked.as_deref(),
                Some("m:1"),
                "job prepared on m:0 must admit onto free sibling m:1 ahead of cold a-other:0"
            );

            // 4. When BOTH `m:0` and `m:1` on the same machine are free, same_gpu_hint_rank breaks tie to `m:0`.
            s.job_mut(side, hold_m0).unwrap().state = JobState::Done;
            let picked_both = pick_external_gpu(s, s.job(side, place_id).unwrap(), false);
            assert_eq!(
                picked_both.as_deref(),
                Some("m:0"),
                "when both sibling GPUs on the same machine are free, hint tie-breaker prefers m:0"
            );

            // 5. Unregister `m:0` while sibling `m:1` remains registered: machine target MUST be preserved,
            //    stale `prepared_gpu_id` cleared, and `m:1` STILL beats `a-other:0`!
            unregister_gpu(&d, s, 1, 1000, "m:0", "gpu 0 down").unwrap();
            let p_after_m0 = s.job(side, place_id).unwrap().place.as_ref().unwrap();
            assert_eq!(p_after_m0.prepared_gpu_id, None);
            assert_eq!(p_after_m0.prepared_provider.as_deref(), Some("colab"));
            assert_eq!(p_after_m0.prepared_instance_id.as_deref(), Some("gpu-g4-s-pair"));
            assert_eq!(p_after_m0.prepared_machine.as_deref(), Some("colab-gpu-g4-s-pair"));
            assert_eq!(
                p_after_m0.target.as_ref().map(|t| t.gpu_id.as_str()),
                Some("m:1"),
                "replay target retargets to live sibling GPU"
            );
            assert_eq!(
                pick_external_gpu(s, s.job(side, place_id).unwrap(), false).as_deref(),
                Some("m:1"),
                "preserved machine metadata still ranks sibling m:1 ahead of cold a-other:0"
            );

            // 6. Unregister last GPU `m:1` on machine M: ZERO GPUs remain -> ALL prepared fields clear!
            unregister_gpu(&d, s, 1, 1000, "m:1", "machine terminated").unwrap();
            let p_after_m1 = s.job(side, place_id).unwrap().place.as_ref().unwrap();
            assert_eq!(p_after_m1.target, None);
            assert_eq!(p_after_m1.prepared_gpu_id, None);
            assert_eq!(p_after_m1.prepared_provider, None);
            assert_eq!(p_after_m1.prepared_instance_id, None);
            assert_eq!(p_after_m1.prepared_machine, None);
            let own_cleared = crate::switch::view::own_job_of(s, side, s.job(side, place_id).unwrap());
            assert_eq!(own_cleared.prepared_machine, None);
            assert!(serde_json::to_value(&own_cleared).unwrap().get("prepared_machine").is_none());
            // Falls back cleanly to remaining external GPU `a-other:0`.
            assert_eq!(
                pick_external_gpu(s, s.job(side, place_id).unwrap(), false).as_deref(),
                Some("a-other:0")
            );
        });

        // 7. Parking a told external place clears prepared target fields.
        let (park_id, _) = enter(&d, side, make_job(auto_target.clone()), true, None);
        d.with(|s| {
            let assign_other = s.external_gpus.get("a-other:0").unwrap().assignment();
            let j = s.job_mut(side, park_id).unwrap();
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(now_unix());
            p.set_prepared_target(Some(assign_other));
            assert_eq!(j.prepared_machine_label().as_deref(), Some("vast-other-1"));
            preparation::wait(j, "host claim queued".into(), true).unwrap();
            assert!(j.place.as_ref().unwrap().parked);
            assert_eq!(j.place.as_ref().unwrap().prepared_machine, None);
            assert_eq!(j.place.as_ref().unwrap().target, None);
            assert_eq!(j.prepared_machine_label(), None);
        });

        // 8. Multi-GPU `ext_used` / `machine_used` lookahead budget accounting:
        //    Register a 2-GPU machine (128 GiB total, 100 GiB used -> 28 GiB free - 16 GiB reserve = 12 GiB usable ->
        //    6 GiB/GPU -> 1 slot/GPU, 2 slots/machine). Prepare 1 job on :0, then drain :0 while :1 stays Ready:
        //    `:1` becomes sole active GPU (12 GiB / 4 GiB = 3 slots), and the job already staged on the machine
        //    counts as 1 used against `:1` so exactly 2 additional jobs wake (total 3 staged on the machine).
        let (tx3, _rx3) = mpsc::unbounded_channel();
        d.with(|s| {
            // Clear prior queued jobs and `a-other:0` so only the 2-GPU machine participates in lookahead.
            disconnect_provider(&d, s, 2);
            crate::switch::daemon::end_job(&d, s, side, place_id, JobState::Cancelled, "cleanup".into());
            crate::switch::daemon::end_job(&d, s, side, park_id, JobState::Cancelled, "cleanup".into());
            for ord in [0u32, 1u32] {
                let mut reg = make_reg(&format!("pair:{ord}"), "vast", "pair-ram", ord, true, None);
                reg.host_ram_total_bytes = Some(128u64 << 30);
                reg.host_ram_used_bytes = Some(100u64 << 30);
                register_gpu(&d, s, 3, 1000, tx3.clone(), reg).unwrap();
            }
        });
        let ext_only = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: false,
            allow_external: true,
            opsec: Some(true),
            ..Default::default()
        };
        let (busy0, _) = enter(&d, side, make_job(ext_only.clone()), false, None);
        let (busy1, _) = enter(&d, side, make_job(ext_only.clone()), false, None);
        let mut q_ids = Vec::new();
        for _ in 0..5 {
            q_ids.push(enter(&d, side, make_job(ext_only.clone()), true, None).0);
        }
        d.with(|s| {
            s.job_mut(side, busy0).unwrap().state = JobState::Running;
            s.job_mut(side, busy0).unwrap().assigned_gpu = Some("pair:0".into());
            s.job_mut(side, busy1).unwrap().state = JobState::Running;
            s.job_mut(side, busy1).unwrap().assigned_gpu = Some("pair:1".into());

            // Both GPUs Ready: 1 slot each -> 2 places wake (1 on pair:0, 1 on pair:1), both showing machine `vast-pair-ram`.
            preparation::tell(&d, s, t0);
            let woken: Vec<(u64, Option<String>, Option<String>)> = q_ids
                .iter()
                .filter_map(|&id| {
                    let p = s.job(side, id).unwrap().place.as_ref().unwrap();
                    p.told().then(|| (id, p.prepared_gpu_id.clone(), p.prepared_machine.clone()))
                })
                .collect();
            assert_eq!(woken.len(), 2, "2-GPU tight-RAM machine wakes 1 per GPU: {woken:?}");
            assert_eq!(woken[0].1.as_deref(), Some("pair:0"));
            assert_eq!(woken[1].1.as_deref(), Some("pair:1"));
            assert_eq!(woken[0].2.as_deref(), Some("vast-pair-ram"));
            assert_eq!(woken[1].2.as_deref(), Some("vast-pair-ram"));

            // Drain `pair:0`: now `pair:1` is the sole accepting GPU (12 GiB usable -> cap = 3).
            // The 2 jobs ALREADY staged on `vast-pair-ram` (1 hinted `pair:0`, 1 hinted `pair:1`) must BOTH
            // count against `vast-pair-ram`'s budget, so ONLY 1 more job wakes (bringing total staged to 3, not 4!).
            s.external_gpus.get_mut("pair:0").unwrap().state = ExternalGpuState::Draining;
            preparation::tell(&d, s, t0);
            let woken_after_drain: Vec<u64> = q_ids
                .iter()
                .copied()
                .filter(|&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                .collect();
            assert_eq!(
                woken_after_drain.len(),
                3,
                "staged job from draining sibling pair:0 must still count against pair-ram budget: {woken_after_drain:?}"
            );
            assert_eq!(
                s.job(side, woken_after_drain[2])
                    .unwrap()
                    .place
                    .as_ref()
                    .unwrap()
                    .prepared_gpu_id
                    .as_deref(),
                Some("pair:1")
            );
        });
    }

    #[test]
    fn external_telemetry_triggers_all_three_no_util_budget_warnings_and_persists() {
        use crate::protocol::{AlertKind, JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};

        const S: u64 = 1_000_000_000;
        let side = Side::Host(1000);
        let conn_id = 91u64;
        let gpu_id = "vast-budget:0";
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "vast",
            "budget",
            0,
            "NVIDIA H100 80GB HBM3",
            [9, 0],
            80u64 << 30,
            serde_json::json!({"transport": "ssh"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        d.with(|s| register_gpu(&d, s, conn_id, 1000, tx, reg).unwrap());

        let mut job_spec = JobSpec {
            mode: Mode::Exclusive,
            expected_runtime_secs: Some(120),
            agent_id: Some("T3-ext-budget-thread".into()),
            ..spec(Some("uid-1000"))
        };
        job_spec.cluster = Some("ext-budget-suite".into());
        let (id, _job_rx) = enter(&d, side, job_spec, false, None);
        let t0 = 1_000 * S;
        let handle = d.with(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t0);
            job.handle.clone()
        });

        let active_proc = || {
            vec![ExternalGpuProcess {
                pid: 8801,
                vram_bytes: Some(20u64 << 30),
                ram_bytes: None,
                cpu_cores: None,
                sm_util_pct: Some(90),
                mem_util_pct: Some(50),
                job_handle: Some(handle.clone()),
                name: Some("worker".into()),
            }]
        };
        let idle_proc = || {
            vec![ExternalGpuProcess {
                pid: 8801,
                vram_bytes: Some(20u64 << 30),
                ram_bytes: None,
                cpu_cores: None,
                sm_util_pct: Some(0),
                mem_util_pct: Some(0),
                job_handle: Some(handle.clone()),
                name: Some("worker".into()),
            }]
        };

        // 6s initial idle (within T/8 = 15s cap) then first compute at t=9s.
        for offset in [0u64, 3, 6] {
            let upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(20u64 << 30)
                .with_utilization(Some(0), Some(0))
                .with_processes(idle_proc());
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset * S).unwrap());
        }
        let first_compute = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
            .with_vram_used(20u64 << 30)
            .with_utilization(Some(90), Some(50))
            .with_processes(active_proc());
        d.with(|s| update_telemetry_at(&d, s, conn_id, first_compute, t0 + 9 * S).unwrap());
        assert!(d.t3.sent_log.lock().unwrap().is_empty());

        let (mut kept, _) = d.unsaved();
        kept.borrow_and_update();

        // Enter post-compute idle at t=12s (0s accrued yet), then advance in 3s steps through 120s.
        let mut t = 12u64;
        let idle_upd = || {
            ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(20u64 << 30)
                .with_utilization(Some(0), Some(0))
                .with_processes(idle_proc())
        };
        d.with(|s| update_telemetry_at(&d, s, conn_id, idle_upd(), t0 + t * S).unwrap());
        assert!(!kept.has_changed().unwrap());

        for post_idle in (3u64..=126).step_by(3) {
            t += 3;
            d.with(|s| update_telemetry_at(&d, s, conn_id, idle_upd(), t0 + t * S).unwrap());
            let crossed_now = matches!(post_idle, 30 | 60 | 120);
            assert_eq!(
                kept.has_changed().unwrap(),
                crossed_now,
                "persist mismatch at post_idle={post_idle}"
            );
            if crossed_now {
                kept.borrow_and_update();
            }
            let expected_count = if post_idle < 30 {
                0
            } else if post_idle < 60 {
                1
            } else if post_idle < 120 {
                2
            } else {
                3
            };
            assert_eq!(
                d.t3.sent_log.lock().unwrap().len(),
                expected_count,
                "external steer count mismatch at post_idle={post_idle}"
            );
        }

        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[0].0, "ext-budget-thread");
            assert_eq!(log[0].1, format!("gpu-switch:no-util-budget:{handle}:1:25"));
            assert!(log[0].2.contains("1/3 (25%)"));
            assert!(log[0].2.contains("30.0s / 120s"));
            assert!(log[0].2.contains("initial grace excluded 6.0s"));
            assert!(log[0].2.contains("device=vast-budget:0"));
            assert!(!log[0].2.contains("live PID(s):"));
            assert_eq!(log[1].1, format!("gpu-switch:no-util-budget:{handle}:1:50"));
            assert!(log[1].2.contains("2/3 (50%)"));
            assert_eq!(log[2].1, format!("gpu-switch:no-util-budget:{handle}:1:100"));
            assert!(log[2].2.contains("3/3 (100%)"));
        }

        d.with(|s| {
            let job = s.job(side, id).unwrap();
            assert_eq!(job.no_util_budget_stage, 3);
            assert_eq!(job.no_util_budget_warned_run, 1);
            let kinds: Vec<AlertKind> = job.alerts.iter().map(|a| a.kind).collect();
            assert_eq!(
                kinds,
                vec![
                    AlertKind::NoUtilBudget25,
                    AlertKind::NoUtilBudget50,
                    AlertKind::NoUtilBudget100,
                ]
            );
            let own = crate::switch::view::own_job_of(s, side, job);
            let warnings = own.warnings(&handle);
            assert_eq!(warnings.len(), 3);
        });
    }

    #[test]
    fn prepare_reload_validates_grace_guards_uid_and_replays_detached_events() {
        use crate::protocol::{ExecutionTarget, JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};

        let (d, _dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let t0 = Instant::now();
        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx_other, _rx_other) = mpsc::unbounded_channel();

        let make_reg = |gpu_id: &str, inst: &str, ord: u32, verify: bool| {
            ExternalGpuRegistration::untrusted_opsec(
                gpu_id,
                "vast",
                inst,
                ord,
                "NVIDIA H100 80GB HBM3",
                [9, 0],
                80u64 << 30,
                serde_json::json!({"host": "10.0.9.1", "ordinal": ord}),
            )
            .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
            .with_verify_on_release(verify)
            .with_billing(Some(MachineBilling {
                account: "vast-acc".into(),
                unit: "USD".into(),
                cost_per_hour: 1.5,
                remaining_budget: Some(30.0),
                spent: Some(0.5),
            }))
        };

        let target_any = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: false,
            allow_external: true,
            opsec: Some(true),
            ..Default::default()
        };
        let make_job_spec = |pin: Option<&str>| JobSpec {
            mode: Mode::Exclusive,
            expected_runtime_secs: Some(60),
            execution_target: Some(ExecutionTarget {
                gpu_id: pin.map(str::to_string),
                ..target_any.clone()
            }),
            ..spec(Some("uid-1000"))
        };

        // Register two GPUs on conn 1 (uid 1000) and one GPU on conn 2 (uid 1000).
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx1.clone(), make_reg("vast-r:0", "r1", 0, true)).unwrap();
            register_gpu(&d, s, 1, 1000, tx1.clone(), make_reg("vast-r:1", "r1", 1, true)).unwrap();
            register_gpu(
                &d,
                s,
                2,
                1000,
                tx_other.clone(),
                make_reg("vast-other:0", "r2", 0, false),
            )
            .unwrap();
        });

        let (running_id, _) = enter(&d, side, make_job_spec(Some("vast-r:0")), false, None);
        let (queued_idle_id, _) = enter(&d, side, make_job_spec(Some("vast-r:1")), false, None);
        let (place_id, _) = enter(&d, side, make_job_spec(None), true, None);

        let running_handle = d.with(|s| {
            let assign0 = s.external_gpus.get("vast-r:0").unwrap().assignment();
            let job = s.job_mut(side, running_id).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some("vast-r:0".into());
            job.runs = 1;
            let handle = job.handle.clone();

            let pj = s.job_mut(side, place_id).unwrap();
            let p = pj.place.as_mut().unwrap();
            p.told_at = Some(now_unix());
            p.set_prepared_target(Some(assign0));
            handle
        });

        // 1. Grace bounds validation is fail-closed: 0 and > 120 rejected without detaching.
        d.with(|s| {
            assert!(prepare_reload_at(&d, s, 1, 1000, Some(0), t0).is_err());
            assert!(prepare_reload_at(&d, s, 1, 1000, Some(MAX_RELOAD_GRACE_SECS + 1), t0).is_err());
            assert_eq!(s.external_gpus.get("vast-r:0").unwrap().active_conn(), Some(1));
            assert_eq!(s.external_gpus.get("vast-r:1").unwrap().active_conn(), Some(1));
        });

        // 2. Valid prepare_reload detaches ONLY conn 1's GPUs; conn 2 remains Active.
        d.with(|s| {
            let n = prepare_reload_at(&d, s, 1, 1000, Some(10), t0).unwrap();
            assert_eq!(n, 2);
            assert_eq!(s.external_gpus.get("vast-r:0").unwrap().active_conn(), None);
            assert_eq!(
                s.external_gpus.get("vast-r:0").unwrap().detached_until(),
                Some(t0 + Duration::from_secs(10))
            );
            assert_eq!(s.external_gpus.get("vast-r:1").unwrap().active_conn(), None);
            assert_eq!(s.external_gpus.get("vast-other:0").unwrap().active_conn(), Some(2));

            // Disconnecting conn 1 removes 0 GPUs because they are already Detached.
            assert_eq!(disconnect_provider(&d, s, 1), 0);
            assert!(s.external_gpus.contains_key("vast-r:0"));
            assert!(s.external_gpus.contains_key("vast-r:1"));

            // Detached GPUs admit no new work and accept no new lookahead, while keeping
            // prepared places and Status visibility intact.
            let g1 = s.external_gpus.get("vast-r:1").unwrap();
            let q1 = s.job(side, queued_idle_id).unwrap();
            assert!(!g1.matches_job(s, q1));
            assert!(!g1.accepts_lookahead_now());
            assert_eq!(pick_external_gpu(s, q1, false), None);
            assert!(
                external_wait_reason(s, q1).contains("provider to reconnect"),
                "{}",
                external_wait_reason(s, q1)
            );
            let place = s.job(side, place_id).unwrap().place.as_ref().unwrap();
            assert_eq!(place.prepared_gpu_id.as_deref(), Some("vast-r:0"));
            assert_eq!(place.prepared_provider.as_deref(), Some("vast"));
            assert_eq!(place.prepared_instance_id.as_deref(), Some("r1"));

            let view0 = s.external_gpus.get("vast-r:0").unwrap().view(s, side);
            assert_eq!(view0.active_jobs, 1);
            assert_eq!(view0.active_handles, vec![running_handle.clone()]);
            assert_eq!(view0.state, ExternalGpuState::Ready);

            // 3. Wrong non-root peer_uid cannot hijack or unregister a Detached GPU.
            let (tx_bad, _rx_bad) = mpsc::unbounded_channel();
            assert!(
                register_gpu(&d, s, 9, 1001, tx_bad, make_reg("vast-r:0", "r1", 0, true)).is_err()
            );
            assert!(unregister_gpu(&d, s, 9, 1001, "vast-r:0", "hijack").is_err());
            assert!(s.external_gpus.contains_key("vast-r:0"));
        });

        // 4. Signal + job release during Detached transitions GPU to Cleaning and buffers both events.
        d.with(|s| {
            notify_job_signal(
                s,
                "vast-r:0",
                &running_handle,
                ExternalJobSignal::Cancel,
                "cancelled while detached",
            );
            s.job_mut(side, running_id).unwrap().state = JobState::Cancelled;
            notify_released(
                &d,
                s,
                "vast-r:0",
                &running_handle,
                JobState::Cancelled,
                12.0,
                1.0,
                now_unix(),
            );
            assert_eq!(
                s.external_gpus.get("vast-r:0").unwrap().state,
                ExternalGpuState::Cleaning
            );

            // Verify SavedExternalGpu preserves pending_events and entered_cleaning across save/restore.
            let saved = s.external_gpus.get("vast-r:0").unwrap().save();
            assert!(saved.entered_cleaning);
            assert_eq!(saved.pending_events.len(), 2);
            let restored = ExternalGpu::restore(saved, t0 + Duration::from_secs(10));
            assert_eq!(restored.state, ExternalGpuState::Cleaning);

            // Still fails closed against wrong UID without consuming buffered events.
            let (tx_bad, _rx_bad) = mpsc::unbounded_channel();
            assert!(
                register_gpu(&d, s, 9, 1001, tx_bad, make_reg("vast-r:0", "r1", 0, true)).is_err()
            );

            // 5. Original UID reclaims vast-r:0 with stale state=Ready:
            //    - GPU MUST stay in Cleaning (not clobbered to Ready)
            //    - Replayed events arrive in exact causal order: [JobSignal, JobReleased(Cleaning)]
            //    - Zero duplicate active rental records
            let (tx2, mut rx2) = mpsc::unbounded_channel();
            let rentals_before = s.rentals.active_rentals().len();
            register_gpu(&d, s, 3, 1000, tx2, make_reg("vast-r:0", "r1", 0, true)).unwrap();
            assert_eq!(s.rentals.active_rentals().len(), rentals_before);
            let g0 = s.external_gpus.get("vast-r:0").unwrap();
            assert_eq!(g0.active_conn(), Some(3));
            assert_eq!(g0.state, ExternalGpuState::Cleaning);
            assert_eq!(
                s.rentals.get_active("vast-r:0").unwrap().state,
                ExternalGpuState::Cleaning.as_str()
            );

            let ev1 = rx2.try_recv().expect("replayed JobSignal");
            let ev2 = rx2.try_recv().expect("replayed JobReleased");
            assert!(rx2.try_recv().is_err(), "no extra buffered events");
            assert_eq!(
                ev1,
                ProviderEvent::JobSignal {
                    gpu_id: "vast-r:0".into(),
                    handle: running_handle.clone(),
                    signal: ExternalJobSignal::Cancel,
                    reason: "cancelled while detached".into(),
                    restart: false,
                    grace_secs: None,
                    deadline_unix: None,
                    checkpoint_dir: None,
                }
            );
            assert_eq!(
                ev2,
                ProviderEvent::JobReleased {
                    gpu_id: "vast-r:0".into(),
                    handle: running_handle.clone(),
                    state: JobState::Cancelled,
                    gpu_state: ExternalGpuState::Cleaning,
                }
            );

            // After provider finishes NVML cleanup and publishes Ready telemetry, GPU admits work.
            update_telemetry(
                &d,
                s,
                3,
                ExternalGpuTelemetryUpdate::for_gpu("vast-r:0").with_state(ExternalGpuState::Ready),
            )
            .unwrap();
            assert_eq!(
                s.external_gpus.get("vast-r:0").unwrap().state,
                ExternalGpuState::Ready
            );

            // 6. vast-r:1 was NOT reclaimed -> expires fail-closed at t0 + 10s (not at t0 + 9s).
            abandon_detached(&d, s, t0 + Duration::from_secs(9));
            assert!(s.external_gpus.contains_key("vast-r:1"));
            abandon_detached(&d, s, t0 + Duration::from_secs(10));
            assert!(!s.external_gpus.contains_key("vast-r:1"));
            // vast-r:0 (reclaimed) and vast-other:0 (other conn) remain intact.
            assert!(s.external_gpus.contains_key("vast-r:0"));
            assert!(s.external_gpus.contains_key("vast-other:0"));
            // Prepared place on machine r1 stays intact because sibling vast-r:0 is still registered.
            assert_eq!(
                s.job(side, place_id)
                    .unwrap()
                    .place
                    .as_ref()
                    .unwrap()
                    .prepared_instance_id
                    .as_deref(),
                Some("r1")
            );
        });
    }

    #[test]
    fn external_host_evaluated_low_power_catches_job_15854_without_false_positives_on_healthy_runs() {
        use crate::protocol::{Category, JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};

        const S: u64 = 1_000_000_000;
        let (d, _dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let conn_id = 71;
        let gpu_id = "colab-g4-15854:0";
        let (tx, _rx) = mpsc::unbounded_channel();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "colab",
            "colab-g4-15854",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": "10.0.1.5", "ordinal": 0}),
        )
        .with_owner_agent_id("T3-owner-colab");
        d.with(|s| register_gpu(&d, s, conn_id, 1000, tx, reg).unwrap());

        // 1. Job 15854 profile: exclusive benchmark, expected=15s, no explicit mean alert flags,
        //    198 W / 600 W (33% cap), 100% SM, 7% DRAM. Silent at 60s, alerts at 90s to owning agent.
        let job_spec = JobSpec {
            mode: Mode::Exclusive,
            category: Category::Benchmark,
            expected_runtime_secs: Some(15),
            agent_id: Some("T3-belief-kernel-owner".into()),
            ..spec(Some("uid-1000"))
        };
        let (id, _job_rx) = enter(&d, side, job_spec, false, None);
        let t0 = 5_000 * S;
        let handle = d.with(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t0);
            job.handle.clone()
        });

        let feed_sample = |offset_s: u64, power_w: f64, sm: u32, mem: u32| {
            let mut upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(22u64 << 30)
                .with_utilization(Some(sm), Some(mem));
            upd.power_watts = Some(power_w);
            upd.power_limit_watts = Some(600.0);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + offset_s * S).unwrap());
        };

        for sec in (0u64..=60).step_by(3) {
            feed_sample(sec, 198.5, 100, 7);
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "short runs (<90s) must not trigger automatic low-power alert"
        );

        for sec in (63u64..=96).step_by(3) {
            feed_sample(sec, 198.5, 100, 7);
        }
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1, "expected exactly one MeanPowerLow alert: {log:?}");
            assert_eq!(log[0].0, "belief-kernel-owner");
            assert_eq!(log[0].1, format!("gpu-switch:job:{handle}:mean_power_low"));
            assert!(log[0].2.contains("198 W / 600 W") || log[0].2.contains("199 W / 600 W"));
            assert!(log[0].2.contains("330 W"));
            assert!(log[0].2.contains("DRAM mean 7%"));
            assert!(log[0].2.contains("colab-1:0"));
            assert!(log[0].2.contains(&format!("gpu-run cancel {handle}")));
        }
        d.with(|s| {
            let job = s.job(side, id).unwrap();
            let kinds: Vec<AlertKind> = job.alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds, vec![AlertKind::MeanPowerLow]);
        });

        // 2. Healthy Pro 6000 run (475 W / 600 W, 97% SM, 70% DRAM) over 120s -> zero alerts.
        d.with(|s| {
            s.job_mut(side, id).unwrap().state = JobState::Done;
        });
        d.t3.sent_log.lock().unwrap().clear();

        let healthy_spec = JobSpec {
            mode: Mode::Exclusive,
            category: Category::Inference,
            expected_runtime_secs: Some(300),
            agent_id: Some("T3-healthy-owner".into()),
            ..spec(Some("uid-1000"))
        };
        let (hid, _hrx) = enter(&d, side, healthy_spec, false, None);
        let t1 = 10_000 * S;
        d.with(|s| {
            let job = s.job_mut(side, hid).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t1);
        });
        for sec in (0u64..=120).step_by(3) {
            let mut upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(90u64 << 30)
                .with_utilization(Some(97), Some(70));
            upd.power_watts = Some(475.0);
            upd.power_limit_watts = Some(600.0);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t1 + sec * S).unwrap());
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "healthy 475W/97% run must emit zero alerts"
        );
    }

    #[test]
    fn external_host_evaluated_low_util_train_efficiency_and_infinite_spin_route_to_owning_agent() {
        use crate::protocol::{Category, JobSpec, Mode};
        use crate::switch::control::tests::{daemon, enter, spec};

        const S: u64 = 1_000_000_000;
        let (d, _dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let conn_id = 72;
        let gpu_id = "nebius-b200-1:0";
        let (tx, _rx) = mpsc::unbounded_channel();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "nebius",
            "inst-b200-1",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            serde_json::json!({"host": "10.0.2.5", "ordinal": 0}),
        )
        .with_owner_agent_id("T3-owner-nebius");
        d.with(|s| register_gpu(&d, s, conn_id, 1000, tx, reg).unwrap());

        // 1. External `train` job: 85% SM & 700W / 1000W over 30..90s triggers TrainLowEfficiency.
        let train_spec = JobSpec {
            mode: Mode::Exclusive,
            category: Category::Train,
            expected_runtime_secs: Some(600),
            agent_id: Some("T3-train-owner".into()),
            ..spec(Some("uid-1000"))
        };
        let (tid, _trx) = enter(&d, side, train_spec, false, None);
        let t0 = 2_000 * S;
        d.with(|s| {
            let job = s.job_mut(side, tid).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t0);
        });
        for sec in (0u64..=96).step_by(2) {
            let mut upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(80u64 << 30)
                .with_utilization(Some(85), Some(40));
            upd.power_watts = Some(700.0);
            upd.power_limit_watts = Some(1000.0);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t0 + sec * S).unwrap());
        }
        d.with(|s| {
            let job = s.job(side, tid).unwrap();
            assert!(job.train_efficiency_checked);
            let kinds: Vec<AlertKind> = job.alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds, vec![AlertKind::TrainLowEfficiency]);
            s.job_mut(side, tid).unwrap().state = JobState::Done;
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "train-owner");
            assert!(log[0].2.contains("Low utilisation 85.0%"));
            assert!(log[0].2.contains("700.0 W/1000 W"));
        }

        // 2. External non-train low SM utilization (30% SM, 600W/1000W) -> MeanUsageLow at 90s.
        d.t3.sent_log.lock().unwrap().clear();
        let low_u_spec = JobSpec {
            mode: Mode::Exclusive,
            category: Category::Benchmark,
            expected_runtime_secs: Some(300),
            agent_id: Some("T3-low-u-owner".into()),
            ..spec(Some("uid-1000"))
        };
        let (uid, _urx) = enter(&d, side, low_u_spec, false, None);
        let t1 = 4_000 * S;
        d.with(|s| {
            let job = s.job_mut(side, uid).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(Instant::now());
            job.timing.get_or_insert_with(Default::default).begin(t1);
        });
        for sec in (0u64..=96).step_by(3) {
            let mut upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(40u64 << 30)
                .with_utilization(Some(30), Some(15));
            upd.power_watts = Some(600.0);
            upd.power_limit_watts = Some(1000.0);
            d.with(|s| update_telemetry_at(&d, s, conn_id, upd, t1 + sec * S).unwrap());
        }
        d.with(|s| {
            let job = s.job(side, uid).unwrap();
            let kinds: Vec<AlertKind> = job.alerts.iter().map(|a| a.kind).collect();
            assert_eq!(kinds, vec![AlertKind::MeanUsageLow]);
            s.job_mut(side, uid).unwrap().state = JobState::Done;
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, "low-u-owner");
            assert!(log[0].2.contains("SM mean 30%"));
        }

        // 3. External infinite-spin hang (100% SM, 0% DRAM, 180 W for 95s) survives local
        //    watchman observe calls and alerts InfiniteSpinHang directly to owning agent.
        d.t3.sent_log.lock().unwrap().clear();
        let spin_spec = JobSpec {
            mode: Mode::Exclusive,
            category: Category::Benchmark,
            expected_runtime_secs: Some(30),
            agent_id: Some("T3-spin-owner".into()),
            ..spec(Some("uid-1000"))
        };
        let (sid, _srx) = enter(&d, side, spin_spec, false, None);
        let t2 = 6_000 * S;
        let now0 = Instant::now();
        d.with(|s| {
            let job = s.job_mut(side, sid).unwrap();
            job.state = JobState::Running;
            job.assigned_gpu = Some(gpu_id.into());
            job.runs = 1;
            job.admitted_at = Some(now0);
            job.timing.get_or_insert_with(Default::default).begin(t2);
        });
        let local_sample = crate::gpu::Sample::default();
        for sec in (0u64..=96).step_by(3) {
            let mut upd = ExternalGpuTelemetryUpdate::for_gpu(gpu_id)
                .with_vram_used(20u64 << 30)
                .with_utilization(Some(100), Some(0));
            upd.power_watts = Some(180.0);
            upd.power_limit_watts = Some(1000.0);
            let tick_now = now0 + Duration::from_secs(sec);
            d.with(|s| {
                update_telemetry_at_with_now(&d, s, conn_id, upd, t2 + sec * S, tick_now).unwrap();
                // Interleave local NVML watchman observation to verify external spin timer is retained.
                crate::switch::watchman::observe(&d, s, &local_sample, tick_now);
            });
        }
        d.with(|s| {
            let job = s.job(side, sid).unwrap();
            assert!(
                job.alerts.iter().any(|a| a.kind == AlertKind::InfiniteSpinHang),
                "expected InfiniteSpinHang alert, got {:?}",
                job.alerts
            );
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert!(
                log.iter()
                    .any(|(tid, req, body)| tid == "spin-owner"
                        && req.contains("infinite-spin")
                        && body.contains("suspected infinite-spin GPU hang on nebius-1:0")),
                "expected InfiniteSpinHang steer for spin-owner, got {log:?}"
            );
        }
    }

    #[test]
    fn jurisdiction_interruptible_pcie_host_ram_and_demand_policy() {
        use crate::protocol::{ExecutionTarget, JobSpec, Mode, Placement, WatchdogPolicy};
        use crate::switch::state::{Conn, Job, SideJobs};

        let make_spec = |category: Category, target: ExecutionTarget, idle_only: bool| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category,
            cooperative: false,
            priority: 0,
            max_priority: None,
            max_runtime_secs: None,
            expected_runtime_secs: Some(60),
            watchdog: WatchdogPolicy::Standard,
            share: None,
            turn_secs: None,
            idle_only,
            idle_dwell_secs: None,
            prepare_lead_secs: None,
            startup: None,
            host_memory_bytes: None,
            agent_id: Some("T3-owner".into()),
            identity: None,
            cluster: None,
            mean_power_alert_watts: None,
            mean_usage_alert_percent: None,
            execution_target: Some(target),
            notify_on_complete: false,
            notify_message: None,
            kill_grace_secs: None,
            work_id: None,
        };

        let non_china_5090_gen5 = GpuHardwareProfile {
            gpu_id: "vast-be:0".into(),
            name: "NVIDIA GeForce RTX 5090".into(),
            gpu_class: "rtx_5090".into(),
            compute_cap: Some([12, 0]),
            sm_count: Some(170),
            vram_total_bytes: 32u64 << 30,
            pcie_bw_gbps: Some(54.2),
            pci_gen: Some(5),
            gpu_lanes: Some(16),
            host_ram_total_bytes: Some(64u64 << 30),
            trusted: false,
            interruptible: true,
            country_code: Some("BE".into()),
            region: Some("Belgium, BE".into()),
        };
        let non_china_5090_gen4 = GpuHardwareProfile {
            gpu_id: "vast-ca:0".into(),
            pci_gen: Some(4),
            gpu_lanes: Some(8),
            host_ram_total_bytes: Some(64u64 << 30),
            country_code: Some("CA".into()),
            region: Some("Alberta, CA".into()),
            ..non_china_5090_gen5.clone()
        };
        let china_5090 = GpuHardwareProfile {
            gpu_id: "vast-cn:0".into(),
            country_code: Some("CN".into()),
            region: Some("Shanghai, CN".into()),
            ..non_china_5090_gen5.clone()
        };
        let taiwan_5090 = GpuHardwareProfile {
            gpu_id: "vast-tw:0".into(),
            country_code: Some("TW".into()),
            region: Some("Taipei, TW".into()),
            ..non_china_5090_gen5.clone()
        };

        // 1. Engram benchmark requesting PCIe Gen5 x16 + >48G RAM matches BE Gen5 x16 and TW,
        //    skips CA Gen4 x8 (stays on local 5090 instead), and NEVER runs in China.
        let engram_target = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            opsec: Some(true),
            min_pci_gen: Some(5),
            min_gpu_lanes: Some(16),
            min_host_ram_bytes: Some(49u64 << 30),
            ..Default::default()
        };
        let engram_spec = make_spec(Category::Benchmark, engram_target.clone(), false);
        assert!(match_gpu_hardware_spec(&non_china_5090_gen5, &engram_spec).is_ok());
        assert!(match_gpu_hardware_spec(&taiwan_5090, &engram_spec).is_ok());
        assert!(match_gpu_hardware_spec(&non_china_5090_gen4, &engram_spec).is_err());
        assert!(match_gpu_hardware_spec(&china_5090, &engram_spec).is_err());

        // 2. MoE benchmark with no PCIe gen/lanes constraint runs on CA Gen4 x8 too,
        //    still blocked from China.
        let moe_target = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            opsec: Some(true),
            ..Default::default()
        };
        let moe_spec = make_spec(Category::Benchmark, moe_target.clone(), false);
        assert!(match_gpu_hardware_spec(&non_china_5090_gen4, &moe_spec).is_ok());
        assert!(match_gpu_hardware_spec(&china_5090, &moe_spec).is_err());

        // 3. Long Train stays off interruptible Vast GPUs by default; explicit opt-in allows it;
        //    explicit --no-interruptible blocks even Benchmark on interruptible GPUs.
        let train_spec = make_spec(Category::Train, moe_target.clone(), false);
        assert!(match_gpu_hardware_spec(&non_china_5090_gen5, &train_spec).is_err());
        let train_opt_in = make_spec(
            Category::Train,
            ExecutionTarget {
                allow_interruptible: Some(true),
                ..moe_target.clone()
            },
            false,
        );
        assert!(match_gpu_hardware_spec(&non_china_5090_gen5, &train_opt_in).is_ok());
        let bench_no_spot = make_spec(
            Category::Benchmark,
            ExecutionTarget {
                allow_interruptible: Some(false),
                ..moe_target.clone()
            },
            false,
        );
        assert!(match_gpu_hardware_spec(&non_china_5090_gen5, &bench_no_spot).is_err());

        // 4. China is blocked by default even for Inference, and admitted ONLY when BOTH
        //    category == Inference AND allow_china == true.
        let infer_default = make_spec(Category::Inference, moe_target.clone(), false);
        assert!(match_gpu_hardware_spec(&china_5090, &infer_default).is_err());
        let infer_china = make_spec(
            Category::Inference,
            ExecutionTarget {
                allow_china: true,
                ..moe_target.clone()
            },
            false,
        );
        assert!(infer_china.validate().is_ok());
        assert!(match_gpu_hardware_spec(&china_5090, &infer_china).is_ok());
        // Non-Inference with allow_china fails JobSpec::validate() fail-closed.
        let bench_china = make_spec(
            Category::Benchmark,
            ExecutionTarget {
                allow_china: true,
                ..moe_target.clone()
            },
            false,
        );
        assert!(bench_china.validate().is_err());
        assert!(match_gpu_hardware_spec(&china_5090, &bench_china).is_err());

        // 5. QueueDemand aggregates PCIe gen/lanes, host RAM, categories, interruptible count,
        //    all_demand_allows_china, and separates idle_only_queued from eligible_queued.
        let mut s = State::new(Duration::from_secs(1), true);
        let side = Side::Host(1000);
        let mut jobs = BTreeMap::new();
        let wrap = |id: u64, spec: JobSpec| Job {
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
            no_util_budget_warned_run: 0,
            no_util_budget_stage: 0,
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
            spec,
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
            submitted_at: 100.0,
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
            checkpoint_saved: false,
            self_leased: false,
            cached_terminal_json: None,
            conn: Conn::Detached {
                until: Instant::now() + Duration::from_secs(60),
            },
        };
        jobs.insert(1, wrap(1, infer_china.clone()));
        // Idle-only external CoT filler must NOT count in eligible_queued, only in idle_only_queued.
        jobs.insert(
            2,
            wrap(
                2,
                make_spec(
                    Category::Inference,
                    ExecutionTarget {
                        allow_china: true,
                        ..moe_target.clone()
                    },
                    true,
                ),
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
        let d_cn = compute_demand_at(&s, side, &["opsec".into()], 110.0, Instant::now());
        assert_eq!(d_cn.eligible_queued, 1);
        assert_eq!(d_cn.idle_only_queued, 1);
        assert_eq!(d_cn.interruptible_eligible_queued, 1);
        assert!(d_cn.all_demand_allows_china);
        assert_eq!(d_cn.min_pci_gen, None);

        // Adding a non-China Engram benchmark flips all_demand_allows_china to false and raises
        // min_pci_gen/min_gpu_lanes/min_host_ram_bytes dynamically.
        s.sides
            .get_mut(&side)
            .unwrap()
            .jobs
            .insert(3, wrap(3, engram_spec));
        let d_mix = compute_demand_at(&s, side, &["opsec".into()], 110.0, Instant::now());
        assert_eq!(d_mix.eligible_queued, 2);
        assert_eq!(d_mix.idle_only_queued, 1);
        assert_eq!(d_mix.interruptible_eligible_queued, 2);
        assert!(!d_mix.all_demand_allows_china);
        assert_eq!(d_mix.min_pci_gen, Some(5));
        assert_eq!(d_mix.min_gpu_lanes, Some(16));
        assert_eq!(d_mix.min_host_ram_bytes, Some(49u64 << 30));
    }

    #[test]
    fn cleaning_stall_watchdog_marks_gpu_unhealthy_and_alerts_with_string_metadata() {
        let (d, _dir) = crate::switch::control::tests::daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let side = Side::Host(1000);
        let gpu_id = "colab-stuck:0";
        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "colab",
            "inst-stuck",
            0,
            "NVIDIA RTX PRO 6000",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": "127.0.0.1"}),
        )
        .with_owner_agent_id("T3-cleaning-owner")
        .with_state(ExternalGpuState::Ready);
        let t0 = 50_000.0;
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            notify_released(&d, s, gpu_id, "s1", JobState::Done, 10.0, 0.0, t0);
            assert_eq!(s.external_gpus[gpu_id].state, ExternalGpuState::Cleaning);
            assert_eq!(s.external_gpus[gpu_id].cleaning_since_ts, Some(t0));
            // 59s elapsed -> still Cleaning.
            assert_eq!(check_cleaning_stalls(&d, s, t0 + 59.0), 0);
            assert_eq!(s.external_gpus[gpu_id].state, ExternalGpuState::Cleaning);
            // 61s elapsed -> transitioned to Unhealthy with stringified metadata emergency alert.
            assert_eq!(check_cleaning_stalls(&d, s, t0 + 61.0), 1);
            assert_eq!(s.external_gpus[gpu_id].state, ExternalGpuState::Unhealthy);
            assert_eq!(s.external_gpus[gpu_id].cleaning_since_ts, None);
            assert!(s.external_gpus[gpu_id]
                .note
                .as_deref()
                .unwrap_or("")
                .contains("cleaning timed out"));
        });
        let _ = side;
        let emergencies = d.t3.emergency_log.lock().unwrap();
        assert_eq!(emergencies.len(), 1);
        assert_eq!(emergencies[0].thread_id, "cleaning-owner");
        assert_eq!(emergencies[0].reason, "cleaning_stall");
        let meta = emergencies[0]
            .metadata
            .as_object()
            .expect("metadata object");
        for (k, v) in meta {
            assert!(v.is_string(), "metadata {k} must be string, got {v:?}");
        }
    }

    #[test]
    fn reconcile_rental_updates_closed_rental_and_rejects_invalid_or_unauthorized_calls() {
        let (d, _dir) = crate::switch::control::tests::daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let gpu_id = "vast-reconcile-42:0";
        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "vast",
            "42",
            0,
            "NVIDIA GeForce RTX 5090",
            [12, 0],
            32u64 << 30,
            serde_json::json!({"host": "127.0.0.1"}),
        )
        .with_owner_agent_id("T3-reconcile-owner")
        .with_billing(Some(MachineBilling {
            account: "vast-main".into(),
            unit: "USD".into(),
            cost_per_hour: 0.90,
            remaining_budget: Some(25.0),
            spent: Some(0.12),
        }))
        .with_state(ExternalGpuState::Ready);

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            assert_eq!(s.rentals.get_active(gpu_id).unwrap().owner_uid, Some(1000));

            // Active GPU: wrong peer_uid rejected fail-closed.
            let err = reconcile_rental(&d, s, 2000, gpu_id, Some(2.0), Some(0.20)).unwrap_err();
            assert!(err.contains("belongs to uid 1000"), "{err}");

            // Unregister closes the rental into `s.rentals.history`.
            unregister_gpu(&d, s, 1, 1000, gpu_id, "idle timeout").unwrap();
            assert!(s.external_gpus.get(gpu_id).is_none());
            assert_eq!(s.rentals.past_rentals().len(), 1);
            assert_eq!(s.rentals.past_rentals()[0].owner_uid, Some(1000));

            // Input validation failures.
            assert!(reconcile_rental(&d, s, 1000, "", Some(1.0), None).is_err());
            assert!(reconcile_rental(&d, s, 1000, "   ", Some(1.0), None).is_err());
            assert!(reconcile_rental(&d, s, 1000, gpu_id, None, None).is_err());
            assert!(reconcile_rental(&d, s, 1000, gpu_id, Some(f64::NAN), None).is_err());
            assert!(reconcile_rental(&d, s, 1000, gpu_id, Some(-1.0), None).is_err());
            assert!(reconcile_rental(&d, s, 1000, gpu_id, None, Some(f64::INFINITY)).is_err());
            assert!(reconcile_rental(&d, s, 1000, gpu_id, None, Some(-0.01)).is_err());

            // Closed rental: wrong peer_uid rejected without mutating history.
            let err = reconcile_rental(&d, s, 2000, gpu_id, Some(5.0), Some(9.99)).unwrap_err();
            assert!(err.contains("belongs to uid 1000"), "{err}");
            assert!((s.rentals.past_rentals()[0].total_spent.unwrap() - 0.12).abs() < 1e-9);
            assert!((s.rentals.past_rentals()[0].provider_teardown_secs - 0.0).abs() < 1e-9);

            // Owning peer_uid reconciles settled Vast invoice + teardown onto closed history record.
            let updated =
                reconcile_rental(&d, s, 1000, gpu_id, Some(8.5), Some(1.47)).unwrap();
            assert!(updated);
            let hist = &s.rentals.past_rentals()[0];
            assert!((hist.total_spent.unwrap() - 1.47).abs() < 1e-9);
            assert!(!hist.spend_estimated);
            assert!((hist.provider_teardown_secs - 8.5).abs() < 1e-9);
            assert!((hist.teardown_secs - 8.5).abs() < 1e-9);

            // Idempotent retry of ReconcileRental does NOT double-count provider_teardown_secs.
            let retried =
                reconcile_rental(&d, s, 1000, gpu_id, Some(8.5), Some(1.47)).unwrap();
            assert!(retried);
            let hist = &s.rentals.past_rentals()[0];
            assert!((hist.provider_teardown_secs - 8.5).abs() < 1e-9);
            assert!((hist.teardown_secs - 8.5).abs() < 1e-9);
        });
    }

    #[test]
    fn monotonic_billing_preserved_across_spent_none_unit_aliases_rereg_and_active_reconcile() {
        let (d, _dir) = crate::switch::control::tests::daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let gpu_id = "vast-mono-99:0";
        let base_reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "vast",
            "99",
            0,
            "NVIDIA GeForce RTX 5090",
            [12, 0],
            32u64 << 30,
            serde_json::json!({"host": "127.0.0.1"}),
        )
        .with_owner_agent_id("T3-mono-owner")
        .with_billing(Some(MachineBilling {
            account: "vast-main".into(),
            unit: "USD".into(),
            cost_per_hour: 1.20,
            remaining_budget: Some(40.0),
            spent: Some(1.50),
        }))
        .with_state(ExternalGpuState::Ready);

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), base_reg.clone()).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 1.50).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 1.50).abs() < 1e-9);

            // 1. Telemetry with `spent: None` MUST NOT clear the floor on ExternalGpu or RentalRecord.
            let upd_none = ExternalGpuTelemetryUpdate::for_gpu(gpu_id).with_billing(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.20,
                remaining_budget: Some(39.0),
                spent: None,
            });
            update_telemetry(&d, s, 1, upd_none).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 1.50).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 1.50).abs() < 1e-9);

            // 2. Telemetry with aliased unit `"$"` and lower spend MUST NOT regress `"USD"` floor.
            let upd_dollar = ExternalGpuTelemetryUpdate::for_gpu(gpu_id).with_billing(MachineBilling {
                account: "vast-main".into(),
                unit: "$".into(),
                cost_per_hour: 1.20,
                remaining_budget: Some(39.0),
                spent: Some(0.02),
            });
            update_telemetry(&d, s, 1, upd_dollar).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 1.50).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 1.50).abs() < 1e-9);

            // 3. Telemetry with higher spend advances floor (`"usd"` lowercase alias matches `"$"`).
            let upd_higher = ExternalGpuTelemetryUpdate::for_gpu(gpu_id).with_billing(MachineBilling {
                account: "vast-main".into(),
                unit: "usd".into(),
                cost_per_hour: 1.20,
                remaining_budget: Some(38.0),
                spent: Some(2.10),
            });
            update_telemetry(&d, s, 1, upd_higher).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 2.10).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 2.10).abs() < 1e-9);

            // 4. Re-registration with regressed spend or `spent: None` (even with `"$"` unit) keeps 2.10!
            let rereg_low = base_reg.clone().with_billing(Some(MachineBilling {
                account: "vast-main".into(),
                unit: "$".into(),
                cost_per_hour: 1.20,
                remaining_budget: Some(38.0),
                spent: Some(0.0031),
            }));
            register_gpu(&d, s, 1, 1000, tx.clone(), rereg_low).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 2.10).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 2.10).abs() < 1e-9);

            let rereg_none = base_reg.with_billing(Some(MachineBilling {
                account: "vast-main".into(),
                unit: "USD".into(),
                cost_per_hour: 1.20,
                remaining_budget: Some(38.0),
                spent: None,
            }));
            register_gpu(&d, s, 1, 1000, tx, rereg_none).unwrap();
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 2.10).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 2.10).abs() < 1e-9);

            // 5. Active reconcile_rental downward correction (2.10 -> 1.85) syncs BOTH RentalRecord
            //    and ExternalGpu.billing.spent so subsequent unregister_gpu preserves 1.85!
            assert!(reconcile_rental(&d, s, 1000, gpu_id, Some(3.0), Some(1.85)).unwrap());
            assert!((s.external_gpus[gpu_id].billing.as_ref().unwrap().spent.unwrap() - 1.85).abs() < 1e-9);
            assert!((s.rentals.get_active(gpu_id).unwrap().total_spent.unwrap() - 1.85).abs() < 1e-9);

            unregister_gpu(&d, s, 1, 1000, gpu_id, "finished").unwrap();
            let closed = &s.rentals.past_rentals()[0];
            assert!((closed.total_spent.unwrap() - 1.85).abs() < 1e-9);
            assert!(!closed.spend_estimated);
            assert!((closed.provider_teardown_secs - 3.0).abs() < 1e-9);
        });
    }
}
