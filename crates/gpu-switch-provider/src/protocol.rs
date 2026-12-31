//! Canonical `gpu-switch` external GPU provider wire protocol (`external_gpu_protocol: 2`)
//! and uniform GPU hardware affinity helpers.
//!
//! Shared directly between the `gpu-switch` daemon (`gpu-arbiter`) and external GPU provider
//! clients so wire schemas never drift.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Wire protocol version for external GPU providers and dynamic local/external assignment.
pub const EXTERNAL_GPU_PROTOCOL: u64 = 2;

/// Default grace period (seconds) for `ProviderCmd::PrepareReload` when `grace_secs` is omitted.
pub const DEFAULT_RELOAD_GRACE_SECS: u64 = 30;

/// Maximum accepted grace period (seconds) for `ProviderCmd::PrepareReload`.
pub const MAX_RELOAD_GRACE_SECS: u64 = 120;

/// Maximum accepted graceful shutdown window (seconds) for `max_runtime_grace_secs` (24 hours).
pub const MAX_RUNTIME_GRACE_CAP_SECS: u64 = 86_400;

/// First-class runner name for OpSec remote execution jobs.
pub const OPSEC_RUNNER: &str = "opsec";

/// Default host Unix socket path for `gpu-switch`.
pub const DEFAULT_HOST_SOCKET_PATH: &str = "/run/gpu-switch/host.sock";

/// Environment variable overriding the default `gpu-switch` socket path.
pub const HOST_SOCKET_ENV: &str = "GPU_SWITCH_SOCKET";

/// Per-job handover overhead (seconds) added to each queued job's calibrated GPU estimate.
pub const QUEUED_JOB_HANDOVER_FLOOR_SECS: f64 = 1.5;

/// Default cold-start GPU duration estimate (seconds) when a job omits `expected_runtime_secs`.
pub const COLD_START_DEFAULT_SECS: f64 = 10.0;

/// Maximum accepted length in bytes for `ExternalGpuRegistration.note` and
/// `ExternalGpuTelemetryUpdate.note`.
pub const MAX_NOTE_BYTES: usize = 256;

/// Maximum number of agent/thread IDs allowed in `ExternalGpuRegistration.idle_notify_agents`.
pub const MAX_IDLE_NOTIFY_AGENTS: usize = 32;

/// Maximum accepted idle warning or repeat timer (seconds, 1 year) for `idle_warn_secs` and
/// `idle_warn_repeat_secs`.
pub const MAX_IDLE_TIMER_SECS: u64 = 365 * 86_400;

/// Resolves the `gpu-switch` host socket from `$GPU_SWITCH_SOCKET`, falling back to
/// [`DEFAULT_HOST_SOCKET_PATH`].
pub fn default_host_socket_path() -> PathBuf {
    std::env::var_os(HOST_SOCKET_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_HOST_SOCKET_PATH))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Exclusive,
    Shared,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Exclusive => "exclusive",
            Mode::Shared => "shared",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Train,
    Benchmark,
    Accuracy,
    Test,
    Eval,
    Inference,
    #[default]
    Other,
}

impl Category {
    pub const ALL: [Category; 7] = [
        Category::Train,
        Category::Benchmark,
        Category::Accuracy,
        Category::Test,
        Category::Eval,
        Category::Inference,
        Category::Other,
    ];
    pub fn as_str(self) -> &'static str {
        match self {
            Category::Train => "train",
            Category::Benchmark => "benchmark",
            Category::Accuracy => "accuracy",
            Category::Test => "test",
            Category::Eval => "eval",
            Category::Inference => "inference",
            Category::Other => "other",
        }
    }
    pub fn parse(s: &str) -> Option<Category> {
        Category::ALL.into_iter().find(|c| c.as_str() == s)
    }

    /// Cold-start calibration prior (`actual / expected`) when insufficient historical samples exist.
    pub fn cold_start_prior(self) -> f64 {
        match self {
            Category::Train => 1.0,
            Category::Inference => 0.62,
            Category::Other => 0.25,
            Category::Benchmark => 0.13,
            Category::Eval => 0.12,
            Category::Accuracy => 0.04,
            Category::Test => 0.03,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    /// No GPU grant remains; bounded CPU cleanup is still supervised.
    Stopping,
    Running,
    Done,
    /// Ended its turn cleanly via a cooperative yield.
    Yielded,
    /// Preempted while running (e.g. an interruptible external GPU was reclaimed or lost).
    Preempted,
    Failed,
    Cancelled,
    Killed,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        !matches!(
            self,
            JobState::Queued | JobState::Running | JobState::Stopping
        )
    }
    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Stopping => "stopping",
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Yielded => "yielded",
            JobState::Preempted => "preempted",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
            JobState::Killed => "killed",
        }
    }
}

fn default_true() -> bool {
    true
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Whether a job grant is assigned to the local GPU or a registered external GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuLocation {
    Local,
    External,
}

impl GpuLocation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::External => "external",
        }
    }
}

/// Assignment metadata delivered on grant (`RunnerEvent::Go` / `ClientMsg::Granted`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuAssignment {
    pub gpu_id: String,
    pub location: GpuLocation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_ordinal: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<serde_json::Value>,
}

impl GpuAssignment {
    pub fn local() -> Self {
        Self {
            gpu_id: "local".into(),
            location: GpuLocation::Local,
            provider: None,
            instance_id: None,
            device_ordinal: None,
            endpoint: None,
        }
    }

    /// Canonical remote machine display ID for external assignments, matching the `MACHINE`
    /// column of the remote GPU panel. Returns `None` for local assignments.
    pub fn machine_id(&self) -> Option<String> {
        if self.location != GpuLocation::External {
            return None;
        }
        match (self.provider.as_deref(), self.instance_id.as_deref()) {
            (Some(provider), Some(instance_id)) if !instance_id.trim().is_empty() => {
                Some(format_machine_id(provider, instance_id))
            }
            (None, Some(instance_id)) if !instance_id.trim().is_empty() => {
                Some(instance_id.trim().to_string())
            }
            _ => {
                let base = self
                    .gpu_id
                    .rsplit_once(':')
                    .filter(|(_, tail)| {
                        !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit())
                    })
                    .map(|(head, _)| head)
                    .unwrap_or(&self.gpu_id);
                (!base.is_empty()).then(|| base.to_string())
            }
        }
    }
}

/// Optional execution routing and GPU hardware affinity policy on a job/lease.
/// Enforced uniformly against BOTH the local GPU and every registered external GPU.
/// Default (absent) is local-only with no hardware class restriction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionTarget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner: Option<String>,
    #[serde(default = "default_true")]
    pub allow_local: bool,
    #[serde(default)]
    pub allow_external: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer_external: Option<bool>,
    /// Allowed canonical GPU classes (e.g. `["rtx_5090", "rtx_pro_6000"]`); empty means any class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_gpu_classes: Vec<String>,
    /// Allowed CUDA compute capabilities / SM architectures (e.g. `[[12, 0]]` for `sm_120`);
    /// empty means no allowlist restriction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_compute_caps: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_compute_cap: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_compute_cap: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sm_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sm_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pcie_bw_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pci_gen: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gpu_lanes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_host_ram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name_contains: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_id: Option<String>,
    /// First-class OpSec clearance flag: only jobs with effective OpSec (`Some(true)` or `None`
    /// with `runner == "opsec"`) may run on untrusted external devices. OpSec jobs may also run
    /// on trusted devices (including the local GPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opsec: Option<bool>,
    /// Interruptible-GPU tolerance: `None` defaults to `false` for `Category::Train` (keeping
    /// long training on non-interruptible local/dedicated GPUs) and `true` for all other
    /// categories (`test`, `benchmark`, `accuracy`, `eval`, `inference`, `other`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_interruptible: Option<bool>,
    /// Explicit fine-grained opt-in allowing China-located servers (`CN`/`HK`/`MO`), strictly
    /// restricted to `Category::Inference` data-generation workloads (e.g. NInfer / Inkling CoT
    /// and counterfactual distillation). Default `false` (fail-closed for all jobs).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_china: bool,
}

impl Default for ExecutionTarget {
    fn default() -> Self {
        Self {
            runner: None,
            allow_local: true,
            allow_external: false,
            prefer_external: None,
            allowed_gpu_classes: Vec::new(),
            allowed_compute_caps: Vec::new(),
            min_compute_cap: None,
            exact_compute_cap: None,
            min_vram_bytes: None,
            min_sm_count: None,
            max_sm_count: None,
            min_pcie_bw_gbps: None,
            min_pci_gen: None,
            min_gpu_lanes: None,
            min_host_ram_bytes: None,
            gpu_name_contains: None,
            gpu_id: None,
            opsec: None,
            allow_interruptible: None,
            allow_china: false,
        }
    }
}

impl ExecutionTarget {
    /// Whether this target prefers external GPUs when both a `prefer_busy` external GPU and local GPU are free.
    /// Defaults to `true` whenever `allow_external` is true unless explicitly set to `false`.
    pub fn effective_prefer_external(&self) -> bool {
        self.allow_external && self.prefer_external.unwrap_or(self.allow_external)
    }

    /// True when this job is cleared to move onto untrusted external devices (either explicit
    /// `opsec: Some(true)` or `runner == "opsec"` without `opsec: Some(false)`).
    pub fn effective_opsec(&self) -> bool {
        self.opsec
            .unwrap_or_else(|| self.runner.as_deref() == Some(OPSEC_RUNNER))
    }

    /// True when this job is allowed to execute on an interruptible/spot GPU.
    /// Defaults to `false` for `Category::Train` unless explicitly opted in, and `true` otherwise.
    pub fn effective_allow_interruptible(&self, category: Category) -> bool {
        self.allow_interruptible
            .unwrap_or(category != Category::Train)
    }

    /// True when this job is explicitly cleared to run on a China-located GPU (`allow_china` set
    /// AND `category == Category::Inference`).
    pub fn effective_allow_china(&self, category: Category) -> bool {
        self.allow_china && category == Category::Inference
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.allow_local && !self.allow_external {
            return Err(
                "execution_target must allow at least local or external execution".into(),
            );
        }
        if let Some(runner) = &self.runner {
            if runner.is_empty()
                || runner.len() > 64
                || !runner
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                return Err(format!(
                    "execution_target.runner must be 1..=64 ASCII [A-Za-z0-9._-], not {runner:?}"
                ));
            }
        }
        if self.allowed_gpu_classes.len() > 64 {
            return Err("execution_target.allowed_gpu_classes may list at most 64 classes".into());
        }
        for class in &self.allowed_gpu_classes {
            let norm = normalize_gpu_class(class);
            if norm.is_empty() || norm.len() > 64 {
                return Err(format!("invalid gpu class {class:?}"));
            }
        }
        if self.allowed_compute_caps.len() > 32 {
            return Err(
                "execution_target.allowed_compute_caps may list at most 32 entries".into(),
            );
        }
        if let (Some(min_sm), Some(max_sm)) = (self.min_sm_count, self.max_sm_count) {
            if max_sm < min_sm {
                return Err(format!(
                    "execution_target.max_sm_count ({max_sm}) is lower than min_sm_count ({min_sm})"
                ));
            }
        }
        if let Some(bw) = self.min_pcie_bw_gbps {
            if !bw.is_finite() || bw < 0.0 {
                return Err(
                    "execution_target.min_pcie_bw_gbps must be a non-negative finite number".into(),
                );
            }
        }
        if self.min_pci_gen == Some(0) {
            return Err("execution_target.min_pci_gen must be >= 1".into());
        }
        if self.min_gpu_lanes == Some(0) {
            return Err("execution_target.min_gpu_lanes must be >= 1".into());
        }
        if let (Some(min), Some(exact)) = (self.min_compute_cap, self.exact_compute_cap) {
            if exact < min {
                return Err(format!(
                    "execution_target.exact_compute_cap ({}.{}) is lower than min_compute_cap ({}.{})",
                    exact[0], exact[1], min[0], min[1]
                ));
            }
        }
        if let Some(sub) = &self.gpu_name_contains {
            if sub.is_empty() || sub.len() > 128 {
                return Err("execution_target.gpu_name_contains must be 1 to 128 bytes".into());
            }
        }
        if let Some(id) = &self.gpu_id {
            validate_gpu_id_token(id, true)?;
            if id == "local" {
                if !self.allow_local || self.allow_external {
                    return Err(
                        "execution_target.gpu_id=\"local\" requires allow_local=true and allow_external=false"
                            .into(),
                    );
                }
            } else if !self.allow_external || self.allow_local {
                return Err(format!(
                    "execution_target.gpu_id={id:?} requires allow_external=true and allow_local=false"
                ));
            }
        }
        Ok(())
    }
}

/// Normalizes a GPU class token or NVML device name into a canonical lowercase snake_case class
/// (e.g. `"NVIDIA RTX PRO 6000 Blackwell Server Edition"` -> `"rtx_pro_6000"`,
/// `"NVIDIA GeForce RTX 5090"` -> `"rtx_5090"`, `"NVIDIA B200"` -> `"b200"`).
pub fn normalize_gpu_class(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return String::new();
    }
    let compact: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    // Canonical recognition for known NVIDIA SKU families (handles spacing, hyphens, editions, and VRAM suffixes).
    if compact.contains("rtxpro6000") || compact.contains("rtx6000pro") {
        return "rtx_pro_6000".into();
    }
    if compact.contains("rtxpro5000") || compact.contains("rtx5000pro") {
        return "rtx_pro_5000".into();
    }
    if compact.contains("rtxpro4500") || compact.contains("rtx4500pro") {
        return "rtx_pro_4500".into();
    }
    if compact.contains("rtxpro4000") || compact.contains("rtx4000pro") {
        return "rtx_pro_4000".into();
    }
    if compact.contains("rtx6000ada") {
        return "rtx_6000_ada".into();
    }
    if compact.contains("rtxa6000") {
        return "rtx_a6000".into();
    }
    if compact.contains("rtxa5000") {
        return "rtx_a5000".into();
    }
    if compact.contains("rtxa4000") {
        return "rtx_a4000".into();
    }
    if compact.contains("rtx5090") {
        return "rtx_5090".into();
    }
    if compact.contains("rtx5080") {
        return "rtx_5080".into();
    }
    if compact.contains("rtx5070ti") {
        return "rtx_5070_ti".into();
    }
    if compact.contains("rtx5070") {
        return "rtx_5070".into();
    }
    if compact.contains("rtx4090") {
        return "rtx_4090".into();
    }
    if compact.contains("rtx4080") {
        return "rtx_4080".into();
    }
    if compact.contains("rtx3090") {
        return "rtx_3090".into();
    }
    if compact.contains("gb300") {
        return "gb300".into();
    }
    if compact.contains("gb200") {
        return "gb200".into();
    }
    if compact.contains("b300") {
        return "b300".into();
    }
    if compact.contains("b200") {
        return "b200".into();
    }
    if compact.contains("b100") {
        return "b100".into();
    }
    if compact.contains("h200") {
        return "h200".into();
    }
    if compact.contains("h100") {
        return "h100".into();
    }
    if compact.contains("a100") {
        return "a100".into();
    }
    if compact.contains("l40s") {
        return "l40s".into();
    }
    if compact.contains("l40") {
        return "l40".into();
    }
    // Generic slug fallback: drop vendor prefix words and join remaining tokens with `_`.
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty() && !matches!(*t, "nvidia" | "geforce" | "tesla"))
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        compact
    } else {
        tokens.join("_")
    }
}

/// Infers a canonical `gpu_class` from an NVML device name (returns `None` if blank).
pub fn infer_gpu_class(name: &str) -> Option<String> {
    let norm = normalize_gpu_class(name);
    (!norm.is_empty()).then_some(norm)
}

/// Sanitizes an arbitrary identifier segment so it contains only safe `gpu_id` characters
/// (`[A-Za-z0-9._-]`).
pub fn sanitize_gpu_id_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Formats the canonical remote machine display ID (`"<provider>-<instance_id>"`, without
/// duplicating `"<provider>-"` or `"<provider>:"` when `instance_id` already starts with it).
/// Shared between the remote GPU panel's `MACHINE` column and queued remote jobs' `DEVICE` column.
pub fn format_machine_id(provider: &str, instance_id: &str) -> String {
    let prov = provider.trim();
    let inst = instance_id.trim();
    if prov.is_empty()
        || inst.starts_with(&format!("{prov}-"))
        || inst.starts_with(&format!("{prov}:"))
    {
        inst.to_string()
    } else {
        format!("{prov}-{inst}")
    }
}

/// Formats a canonical external `gpu_id` token (`"<provider>-<instance>:<ordinal>"`) guaranteed to
/// pass [`validate_gpu_id_token`].
pub fn format_gpu_id(provider: &str, instance_id: &str, device_ordinal: u32) -> String {
    let prov = sanitize_gpu_id_segment(provider);
    let inst = sanitize_gpu_id_segment(instance_id);
    let suffix = format!(":{device_ordinal}");
    let max_prefix = 128usize.saturating_sub(suffix.len());
    let mut prefix = format!("{prov}-{inst}");
    if prefix.len() > max_prefix {
        prefix.truncate(max_prefix);
    }
    format!("{prefix}{suffix}")
}

/// Truncates a note string cleanly on a UTF-8 char boundary to at most [`MAX_NOTE_BYTES`] bytes.
pub fn truncate_note(note: &str) -> String {
    if note.len() <= MAX_NOTE_BYTES {
        return note.to_string();
    }
    let mut end = MAX_NOTE_BYTES;
    while end > 0 && !note.is_char_boundary(end) {
        end -= 1;
    }
    note[..end].to_string()
}

/// Validates a GPU ID token (`1..=128` printable non-whitespace ASCII bytes).
pub fn validate_gpu_id_token(id: &str, allow_local: bool) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_graphic() && !matches!(b, b',' | b'"' | b'\''))
    {
        return Err(format!(
            "gpu_id must be 1..=128 non-whitespace ASCII characters, not {id:?}"
        ));
    }
    if !allow_local && id == "local" {
        return Err("external gpu_id cannot be \"local\"".into());
    }
    Ok(())
}

/// Parses a CUDA compute capability (`"8.9"`, `"12.0"`) or SM architecture (`"sm_120"`, `"sm_120a"`,
/// `"sm_100a"`, `"sm120"`, `"compute_120"`) into `[major, minor]`.
pub fn parse_compute_cap(text: &str) -> Result<[u32; 2], String> {
    let trimmed = text.trim();
    if let Some((maj, min)) = trimmed.split_once('.') {
        let major: u32 = maj
            .parse()
            .map_err(|_| format!("invalid compute cap major in {text:?}"))?;
        let minor: u32 = min
            .parse()
            .map_err(|_| format!("invalid compute cap minor in {text:?}"))?;
        return Ok([major, minor]);
    }
    let lower = trimmed.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("sm_")
        .or_else(|| lower.strip_prefix("sm"))
        .or_else(|| lower.strip_prefix("compute_"))
        .or_else(|| lower.strip_prefix("compute"));
    if let Some(code) = rest {
        let digits = code.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        if digits.len() >= 2 && digits.bytes().all(|b| b.is_ascii_digit()) {
            let (maj_s, min_s) = digits.split_at(digits.len() - 1);
            let major: u32 = maj_s
                .parse()
                .map_err(|_| format!("invalid SM architecture major in {text:?}"))?;
            let minor: u32 = min_s
                .parse()
                .map_err(|_| format!("invalid SM architecture minor in {text:?}"))?;
            return Ok([major, minor]);
        }
    }
    Err(format!(
        "compute cap / arch must be MAJOR.MINOR or sm_XYZ[a] (e.g. 12.0, sm_120, sm_120a, sm_100a), not {text:?}"
    ))
}

/// Returns true if `country_code` or `region` places a host in China (PRC: `CN`, `HK`, `MO`),
/// without ever false-matching Taiwan (`TW`) or unrelated substrings.
pub fn is_china_location(country_code: Option<&str>, region: Option<&str>) -> bool {
    if let Some(cc) = country_code {
        let upper = cc.trim().to_ascii_uppercase();
        if matches!(upper.as_str(), "CN" | "CHN" | "HK" | "HKG" | "MO" | "MAC") {
            return true;
        }
    }
    if let Some(reg) = region {
        let upper = reg.trim().to_ascii_uppercase();
        if upper.is_empty() {
            return false;
        }
        if upper.contains("CHINA")
            || upper.contains("HONG KONG")
            || upper.contains("HONGKONG")
            || upper.contains("MACAU")
            || upper.contains("MACAO")
        {
            return true;
        }
        for seg in upper.split([',', '/', ';', '(', ')']) {
            let trimmed = seg.trim();
            if matches!(trimmed, "CN" | "CHN" | "HK" | "HKG" | "MO" | "MAC") {
                return true;
            }
        }
    }
    false
}

/// Hardware & trust profile of any GPU (local or external) used for uniform job affinity matching.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuHardwareProfile {
    pub gpu_id: String,
    pub name: String,
    pub gpu_class: String,
    pub compute_cap: Option<[u32; 2]>,
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    pub pcie_bw_gbps: Option<f64>,
    pub pci_gen: Option<u32>,
    pub gpu_lanes: Option<u32>,
    pub host_ram_total_bytes: Option<u64>,
    pub trusted: bool,
    pub interruptible: bool,
    pub country_code: Option<String>,
    pub region: Option<String>,
}

/// Lifecycle state of a registered external GPU slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExternalGpuState {
    Provisioning,
    #[default]
    Ready,
    /// Post-job NVML verification / cleanup gate before admitting the next warm job.
    Cleaning,
    Draining,
    Unhealthy,
}

impl ExternalGpuState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Provisioning => "provisioning",
            Self::Ready => "ready",
            Self::Cleaning => "cleaning",
            Self::Draining => "draining",
            Self::Unhealthy => "unhealthy",
        }
    }

    pub fn admits_new(self) -> bool {
        matches!(self, Self::Ready)
    }

    /// True when the GPU is warm and eligible for place-preparation lookahead.
    pub fn accepts_lookahead(self) -> bool {
        matches!(self, Self::Ready | Self::Cleaning)
    }
}

/// Optional metered billing / budget metadata for a rented remote machine and its payment account.
/// Owned/unmetered remote machines simply omit this (`None`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MachineBilling {
    /// Payment account identifier (e.g. `"acc_sirati_taiwan"`, `"vast-main"`, `"nebius-eu"`).
    pub account: String,
    /// Unit for `cost_per_hour`, `remaining_budget`, and `spent` (e.g. `"USD"`, `"CU"`, `"EUR"`).
    pub unit: String,
    /// Machine cost rate in `unit` per hour (`>= 0.0`).
    pub cost_per_hour: f64,
    /// Remaining balance on `account` in `unit` (`None` if postpaid/unbounded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_budget: Option<f64>,
    /// Cumulative amount spent on this rental/session so far in `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spent: Option<f64>,
}

impl MachineBilling {
    pub fn validate(&self) -> Result<(), String> {
        if self.account.trim().is_empty() || self.account.len() > 128 {
            return Err("billing.account must be 1..=128 bytes".into());
        }
        if self.unit.trim().is_empty() || self.unit.len() > 32 {
            return Err("billing.unit must be 1..=32 bytes".into());
        }
        if !self.cost_per_hour.is_finite() || self.cost_per_hour < 0.0 {
            return Err("billing.cost_per_hour must be a non-negative finite number".into());
        }
        if let Some(rem) = self.remaining_budget {
            if !rem.is_finite() || rem < 0.0 {
                return Err("billing.remaining_budget must be a non-negative finite number".into());
            }
        }
        if let Some(spent) = self.spent {
            if !spent.is_finite() || spent < 0.0 {
                return Err("billing.spent must be a non-negative finite number".into());
            }
        }
        Ok(())
    }

    /// Standalone remaining runway in seconds (`remaining_budget / cost_per_hour * 3600`).
    pub fn max_runtime_remaining_secs(&self) -> Option<f64> {
        let rem = self.remaining_budget?;
        if self.cost_per_hour <= 0.0 {
            return None;
        }
        Some((rem.max(0.0) / self.cost_per_hour) * 3600.0)
    }
}

/// Average hours per calendar month (`365 * 24 / 12`), used to convert `cost_per_gb_month` to an
/// hourly burn rate when a provider omits `cost_per_hour`.
pub const HOURS_PER_MONTH: f64 = 730.0;

/// Lifecycle state of a rented external/cloud disk or storage volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalDiskState {
    /// Disk or volume is being created / provisioned.
    Provisioning,
    /// Attached to an active, running VM / instance.
    #[default]
    Attached,
    /// Attached to a stopped/paused instance (e.g. a stopped Vast.ai instance) where compute
    /// billing stopped but storage billing continues indefinitely until destroyed.
    StoppedInstance,
    /// Unattached standalone volume or orphaned cloud disk (e.g. Vast volume, Nebius compute disk,
    /// GCP non-auto-delete Hyperdisk) continuing to accrue storage charges indefinitely.
    Detached,
    /// Deletion / teardown requested and in progress.
    Deleting,
}

impl ExternalDiskState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Provisioning => "provisioning",
            Self::Attached => "attached",
            Self::StoppedInstance => "stopped_instance",
            Self::Detached => "detached",
            Self::Deleting => "deleting",
        }
    }

    /// True when the disk is not attached to a running VM and is therefore silently burning
    /// storage spend unless cleaned up or intentionally retained.
    pub fn is_idle_billing(self) -> bool {
        matches!(self, Self::StoppedInstance | Self::Detached)
    }
}

/// Storage kind / technology of a rented external/cloud disk or volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalDiskKind {
    /// Container / VM root or instance-bound disk (e.g. Vast.ai `disk_space` allocation).
    InstanceDisk,
    /// Standalone persistent cloud volume (e.g. Vast.ai Volume, NVIDIA persistent volume).
    Volume,
    /// GCP Hyperdisk (e.g. `hyperdisk-balanced` boot or payload/checkpoint disk).
    Hyperdisk,
    /// Cloud network block disk (e.g. Nebius `compute disk`, GCP `pd-balanced`/`pd-ssd`).
    BlockDisk,
    /// Ephemeral local scratch / runtime disk (e.g. Colab runtime storage, local NVMe).
    Ephemeral,
    #[default]
    Other,
}

impl ExternalDiskKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InstanceDisk => "instance_disk",
            Self::Volume => "volume",
            Self::Hyperdisk => "hyperdisk",
            Self::BlockDisk => "block_disk",
            Self::Ephemeral => "ephemeral",
            Self::Other => "other",
        }
    }
}

/// Optional metered storage billing metadata for a rented cloud disk/volume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalDiskBilling {
    /// Currency or credit unit (e.g. `"USD"`, `"EUR"`, `"CU"`).
    pub unit: String,
    /// Explicit hourly storage cost in `unit` per hour (`>= 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_hour: Option<f64>,
    /// Storage tariff in `unit` per GiB-month (`>= 0.0`); used to derive `cost_per_hour` when
    /// `cost_per_hour` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_gb_month: Option<f64>,
    /// Cumulative amount spent on this disk so far in `unit` (`None` if daemon should estimate
    /// from rate * elapsed duration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spent: Option<f64>,
}

impl ExternalDiskBilling {
    pub fn validate(&self) -> Result<(), String> {
        if self.unit.trim().is_empty() || self.unit.len() > 32 {
            return Err("disk billing.unit must be 1..=32 bytes".into());
        }
        if let Some(r) = self.cost_per_hour {
            if !r.is_finite() || r < 0.0 {
                return Err("disk billing.cost_per_hour must be a non-negative finite number".into());
            }
        }
        if let Some(m) = self.cost_per_gb_month {
            if !m.is_finite() || m < 0.0 {
                return Err(
                    "disk billing.cost_per_gb_month must be a non-negative finite number".into(),
                );
            }
        }
        if let Some(s) = self.spent {
            if !s.is_finite() || s < 0.0 {
                return Err("disk billing.spent must be a non-negative finite number".into());
            }
        }
        Ok(())
    }

    /// Resolves the effective hourly burn rate for a disk of `size_bytes`, preferring explicit
    /// `cost_per_hour` and falling back to `cost_per_gb_month * (size_bytes / 1 GiB) / 730.0`.
    pub fn effective_cost_per_hour(&self, size_bytes: u64) -> Option<f64> {
        if let Some(r) = self.cost_per_hour {
            if r.is_finite() && r >= 0.0 {
                return Some(r);
            }
        }
        let monthly = self.cost_per_gb_month?;
        if !monthly.is_finite() || monthly < 0.0 {
            return None;
        }
        let gib = (size_bytes as f64) / ((1u64 << 30) as f64);
        Some((monthly * gib) / HOURS_PER_MONTH)
    }
}

/// Wire snapshot / upsert payload describing one currently provisioned cloud disk or volume
/// reported by an external GPU/cloud provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalDiskInfo {
    /// Canonical globally-unique disk identifier (e.g. `"vast:inst-12345:disk"`,
    /// `"vast:vol-9988"`, `"gcp:us-central1-a/payload-disk"`, `"nebius:disk-u00..."`).
    pub disk_id: String,
    /// Provider slug (e.g. `"vast"`, `"nebius"`, `"gcp"`, `"nvidia"`, `"colab"`).
    pub provider: String,
    /// Provider-native disk / volume / instance ID (shown in hover tooltips & `--json`).
    #[serde(default)]
    pub raw_disk_id: String,
    /// Short human-readable disk name or label.
    #[serde(default)]
    pub name: String,
    /// Storage kind (instance disk, standalone volume, Hyperdisk, network block disk, etc.).
    #[serde(default)]
    pub kind: ExternalDiskKind,
    /// Current attachment / billing lifecycle state.
    #[serde(default)]
    pub state: ExternalDiskState,
    /// Provisioned disk capacity in bytes.
    pub size_bytes: u64,
    /// Optional currently used space in bytes (when reported by the provider/host).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_bytes: Option<u64>,
    /// Raw cloud instance ID this disk is currently attached to (if any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_instance_id: Option<String>,
    /// Optional short machine alias (e.g. `"vast-1"`); resolved by `gpu-switch` from
    /// `attached_instance_id` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_machine_alias: Option<String>,
    /// Cloud region (e.g. `"us-central1"`, `"eu-north1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Cloud availability zone (e.g. `"us-central1-a"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<String>,
    /// Cloud / payment account label (e.g. `"vast-main"`, `"opsec-sa"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
    /// Optional responsible agent / T3 thread ID (e.g. `"T3-<uuid>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    /// Optional metered storage billing metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing: Option<ExternalDiskBilling>,
    /// Unix timestamp (seconds) when the disk was created / started billing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
    /// Whether terminating the attached VM automatically deletes this disk (`Some(false)` flags
    /// persistent disks that survive VM teardown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_delete: Option<bool>,
    /// Optional concise operational note (truncated/bounded to `MAX_NOTE_BYTES`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Viewer side authorization list (`"self"`, `"host"`, `"uid:<N>"`); empty defaults to `["self"]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authorized_sides: Vec<String>,
}

impl ExternalDiskInfo {
    pub fn validate(&self) -> Result<(), String> {
        if self.disk_id.trim().is_empty() || self.disk_id.len() > 256 {
            return Err("disk_id must be 1..=256 bytes".into());
        }
        if self.provider.trim().is_empty() || self.provider.len() > 64 {
            return Err("provider must be 1..=64 bytes".into());
        }
        if self.raw_disk_id.len() > 256 {
            return Err("raw_disk_id must be at most 256 bytes".into());
        }
        if self.name.len() > 128 {
            return Err("name must be at most 128 bytes".into());
        }
        if let Some(ref billing) = self.billing {
            billing.validate()?;
        }
        if let Some(ts) = self.created_at {
            if !ts.is_finite() || ts < 0.0 {
                return Err("created_at must be a non-negative finite timestamp".into());
            }
        }
        if let Some(ref note) = self.note {
            if note.len() > MAX_NOTE_BYTES {
                return Err(format!("note must be at most {MAX_NOTE_BYTES} bytes"));
            }
        }
        Ok(())
    }
}

/// One live GPU process relayed from a remote machine's secondary GPU queue / NVML monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalGpuProcess {
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_handle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Registration payload for one external GPU slot (`external_gpu_protocol: 2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalGpuRegistration {
    pub gpu_id: String,
    pub provider: String,
    pub instance_id: String,
    pub device_ordinal: u32,
    pub name: String,
    /// Canonical GPU class (e.g. `"rtx_pro_6000"`, `"rtx_5090"`, `"b200"`); inferred from `name` if omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_class: Option<String>,
    pub compute_cap: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_bw_gbps: Option<f64>,
    /// PCIe link generation (e.g. `5` for PCIe Gen 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_gen: Option<u32>,
    /// PCIe lane count attached to the GPU (e.g. `16` for x16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_lanes: Option<u32>,
    /// Optional ISO-3166-1 alpha-2 country code (e.g. `"BE"`, `"DE"`, `"US"`, `"CN"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub country_code: Option<String>,
    /// Optional human-readable region / geolocation (e.g. `"Belgium, BE"`, `"eu-west1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Optional metered billing / budget info for rented machines (omit for owned/unmetered hosts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing: Option<MachineBilling>,
    /// Total host RAM of the remote machine in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    /// Currently used host RAM of the remote machine in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_used_bytes: Option<u64>,
    /// Unix timestamp when this remote machine rental began (falls back to `registered_at` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rented_since: Option<f64>,
    /// Optional human-friendly short machine alias requested by the provider (e.g. `"colab-1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_alias: Option<String>,
    /// Optional Unix timestamp when VM/container provisioning started before registration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provision_started_at: Option<f64>,
    /// Responsible owning agent ID (e.g. `"T3-<thread-uuid>"`) for rental governance & alerts.
    /// Required (`1..=128` trimmed bytes) whenever `!trusted || billing.is_some()`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    /// Optional hard maximum runtime limit (seconds) anchored at machine launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_secs: Option<u64>,
    /// Optional graceful shutdown window (seconds, `1..=MAX_RUNTIME_GRACE_CAP_SECS`) on
    /// `max_runtime_secs` expiry before issuing a forced `ReleaseRental`. When omitted,
    /// `gpu-switch` defaults to `600`s for rentals with `max_runtime_secs >= 3600` and `60`s
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_grace_secs: Option<u64>,
    /// Optional idle timeout override (seconds). Flexible rentals default to `600`s in
    /// `gpu-switch`; `Some(0)` explicitly disables auto-idle timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    /// Optional idle warning lead threshold (seconds, strictly `< idle_timeout_secs` when
    /// `idle_timeout_secs > 0`; `Some(0)` explicitly disables idle warnings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_secs: Option<u64>,
    /// Optional repeat interval (seconds) for warn-only idle alerts (`Some(0)` warns once per
    /// continuous idle episode; `None` defaults to `1800`s in `gpu-switch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_repeat_secs: Option<u64>,
    /// Optional consumer agent/thread IDs to notify directly when this machine sits idle
    /// (at most `MAX_IDLE_NOTIFY_AGENTS` entries).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub idle_notify_agents: Vec<String>,
    /// Indicates an externally owned runtime that `ReleaseRental` detaches instead of terminating.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_only: bool,
    /// False (default, fail-closed) for untrusted external hosts (rented clouds): only OpSec jobs may run.
    /// True for trusted external hosts owned/controlled by the user: admits both OpSec and non-OpSec jobs.
    #[serde(default)]
    pub trusted: bool,
    #[serde(default)]
    pub interruptible: bool,
    #[serde(default = "default_true")]
    pub prefer_busy: bool,
    /// When true, releasing the last running job on this GPU atomically transitions it from
    /// `Ready` to `Cleaning` until the provider confirms clean NVML teardown via `state: "ready"`.
    #[serde(default)]
    pub verify_on_release: bool,
    #[serde(default)]
    pub authorized_sides: Vec<String>,
    /// Allowed runner names (e.g. `["opsec"]`, or `["*"]` wildcard to accept any runner).
    pub allowed_runners: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_categories: Option<Vec<Category>>,
    #[serde(default)]
    pub state: ExternalGpuState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub endpoint: serde_json::Value,
}

impl ExternalGpuRegistration {
    /// Fail-closed constructor for an untrusted cloud GPU running OpSec workloads.
    /// Defaults to `trusted: false`, `prefer_busy: true`, `verify_on_release: true`,
    /// `authorized_sides: ["self"]`, and `allowed_runners: ["opsec"]`.
    #[allow(clippy::too_many_arguments)]
    pub fn untrusted_opsec(
        gpu_id: impl Into<String>,
        provider: impl Into<String>,
        instance_id: impl Into<String>,
        device_ordinal: u32,
        name: impl Into<String>,
        compute_cap: [u32; 2],
        vram_total_bytes: u64,
        endpoint: serde_json::Value,
    ) -> Self {
        let name = name.into();
        let gpu_class = infer_gpu_class(&name);
        Self {
            gpu_id: gpu_id.into(),
            provider: provider.into(),
            instance_id: instance_id.into(),
            device_ordinal,
            name,
            gpu_class,
            compute_cap,
            sm_count: None,
            vram_total_bytes,
            pcie_bw_gbps: None,
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: None,
            host_ram_total_bytes: None,
            host_ram_used_bytes: None,
            rented_since: None,
            machine_alias: None,
            provision_started_at: None,
            owner_agent_id: None,
            max_runtime_secs: None,
            max_runtime_grace_secs: None,
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            observe_only: false,
            trusted: false,
            interruptible: false,
            prefer_busy: true,
            verify_on_release: true,
            authorized_sides: vec!["self".into()],
            allowed_runners: vec![OPSEC_RUNNER.into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            note: None,
            endpoint,
        }
    }

    /// Constructor for an owned/trusted remote host GPU (`trusted: true`, `allowed_runners: ["*"]`,
    /// unmetered billing `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn trusted_host(
        gpu_id: impl Into<String>,
        provider: impl Into<String>,
        instance_id: impl Into<String>,
        device_ordinal: u32,
        name: impl Into<String>,
        compute_cap: [u32; 2],
        vram_total_bytes: u64,
        endpoint: serde_json::Value,
    ) -> Self {
        let name = name.into();
        let gpu_class = infer_gpu_class(&name);
        Self {
            gpu_id: gpu_id.into(),
            provider: provider.into(),
            instance_id: instance_id.into(),
            device_ordinal,
            name,
            gpu_class,
            compute_cap,
            sm_count: None,
            vram_total_bytes,
            pcie_bw_gbps: None,
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: None,
            host_ram_total_bytes: None,
            host_ram_used_bytes: None,
            rented_since: None,
            machine_alias: None,
            provision_started_at: None,
            owner_agent_id: None,
            max_runtime_secs: None,
            max_runtime_grace_secs: None,
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            observe_only: false,
            trusted: true,
            interruptible: false,
            prefer_busy: true,
            verify_on_release: false,
            authorized_sides: vec!["self".into()],
            allowed_runners: vec!["*".into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            note: None,
            endpoint,
        }
    }

    pub fn with_gpu_class(mut self, class: impl Into<String>) -> Self {
        let norm = normalize_gpu_class(&class.into());
        self.gpu_class = (!norm.is_empty()).then_some(norm);
        self
    }

    pub fn with_sm_count(mut self, sm_count: Option<u32>) -> Self {
        self.sm_count = sm_count;
        self
    }

    pub fn with_pcie_bw_gbps(mut self, pcie_bw_gbps: Option<f64>) -> Self {
        self.pcie_bw_gbps = pcie_bw_gbps;
        self
    }

    pub fn with_pci_gen(mut self, pci_gen: Option<u32>) -> Self {
        self.pci_gen = pci_gen;
        self
    }

    pub fn with_gpu_lanes(mut self, gpu_lanes: Option<u32>) -> Self {
        self.gpu_lanes = gpu_lanes;
        self
    }

    pub fn with_country_code(mut self, country_code: Option<impl Into<String>>) -> Self {
        self.country_code = country_code
            .map(Into::into)
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty());
        self
    }

    pub fn with_region(mut self, region: Option<impl Into<String>>) -> Self {
        self.region = region
            .map(Into::into)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self
    }

    pub fn with_billing(mut self, billing: Option<MachineBilling>) -> Self {
        self.billing = billing;
        self
    }

    pub fn with_host_ram(mut self, total_bytes: Option<u64>, used_bytes: Option<u64>) -> Self {
        self.host_ram_total_bytes = total_bytes;
        self.host_ram_used_bytes = used_bytes;
        self
    }

    pub fn with_rented_since(mut self, unix_secs: Option<f64>) -> Self {
        self.rented_since = unix_secs;
        self
    }

    pub fn with_machine_alias(mut self, alias: Option<impl Into<String>>) -> Self {
        self.machine_alias = alias.map(Into::into);
        self
    }

    pub fn with_provision_started_at(mut self, unix_secs: Option<f64>) -> Self {
        self.provision_started_at = unix_secs;
        self
    }

    pub fn with_owner_agent_id(mut self, owner_agent_id: impl Into<String>) -> Self {
        self.owner_agent_id = Some(owner_agent_id.into());
        self
    }

    pub fn with_max_runtime_secs(mut self, max_runtime_secs: Option<u64>) -> Self {
        self.max_runtime_secs = max_runtime_secs;
        self
    }

    pub fn with_max_runtime_grace_secs(mut self, max_runtime_grace_secs: Option<u64>) -> Self {
        self.max_runtime_grace_secs = max_runtime_grace_secs;
        self
    }

    pub fn with_idle_timeout_secs(mut self, idle_timeout_secs: Option<u64>) -> Self {
        self.idle_timeout_secs = idle_timeout_secs;
        self
    }

    pub fn with_idle_warn_secs(mut self, idle_warn_secs: Option<u64>) -> Self {
        self.idle_warn_secs = idle_warn_secs;
        self
    }

    pub fn with_idle_warn_repeat_secs(mut self, idle_warn_repeat_secs: Option<u64>) -> Self {
        self.idle_warn_repeat_secs = idle_warn_repeat_secs;
        self
    }

    pub fn with_idle_notify_agents(mut self, agents: Vec<String>) -> Self {
        self.idle_notify_agents = agents;
        self
    }

    pub fn with_observe_only(mut self, observe_only: bool) -> Self {
        self.observe_only = observe_only;
        self
    }

    pub fn with_interruptible(mut self, interruptible: bool) -> Self {
        self.interruptible = interruptible;
        self
    }

    pub fn with_prefer_busy(mut self, prefer_busy: bool) -> Self {
        self.prefer_busy = prefer_busy;
        self
    }

    pub fn with_verify_on_release(mut self, verify_on_release: bool) -> Self {
        self.verify_on_release = verify_on_release;
        self
    }

    pub fn with_authorized_sides(mut self, sides: Vec<String>) -> Self {
        self.authorized_sides = sides;
        self
    }

    pub fn with_allowed_runners(mut self, runners: Vec<String>) -> Self {
        self.allowed_runners = runners;
        self
    }

    pub fn with_allowed_categories(mut self, categories: Option<Vec<Category>>) -> Self {
        self.allowed_categories = categories;
        self
    }

    pub fn with_state(mut self, state: ExternalGpuState) -> Self {
        self.state = state;
        self
    }

    pub fn with_note(mut self, note: Option<impl AsRef<str>>) -> Self {
        self.note = note.map(|n| truncate_note(n.as_ref()));
        self
    }

    /// Fail-closed rental governance validation enforced on both client SDK and daemon.
    pub fn validate_governance(&self) -> Result<(), String> {
        let requires_owner = !self.trusted || self.billing.is_some();
        match self.owner_agent_id.as_deref() {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty()
                    || trimmed.len() > 128
                    || trimmed.chars().any(char::is_control)
                {
                    return Err(format!(
                        "owner_agent_id for GPU {} must be 1..=128 non-empty printable bytes",
                        self.gpu_id
                    ));
                }
            }
            None if requires_owner => {
                return Err(format!(
                    "metered or untrusted GPU {} requires a non-empty owner_agent_id (1..=128 bytes)",
                    self.gpu_id
                ));
            }
            None => {}
        }
        if self.max_runtime_secs == Some(0) {
            return Err(format!(
                "max_runtime_secs for GPU {} must be >= 1 second (or omitted)",
                self.gpu_id
            ));
        }
        if let Some(grace) = self.max_runtime_grace_secs {
            if grace == 0 || grace > MAX_RUNTIME_GRACE_CAP_SECS {
                return Err(format!(
                    "max_runtime_grace_secs for GPU {} must be in 1..={MAX_RUNTIME_GRACE_CAP_SECS} seconds (or omitted)",
                    self.gpu_id
                ));
            }
        }
        if let Some(warn) = self.idle_warn_secs {
            if warn > MAX_IDLE_TIMER_SECS {
                return Err(format!(
                    "idle_warn_secs ({warn}) for GPU {} must be at most {MAX_IDLE_TIMER_SECS} seconds",
                    self.gpu_id
                ));
            }
        }
        if let Some(repeat) = self.idle_warn_repeat_secs {
            if repeat > MAX_IDLE_TIMER_SECS {
                return Err(format!(
                    "idle_warn_repeat_secs ({repeat}) for GPU {} must be at most {MAX_IDLE_TIMER_SECS} seconds",
                    self.gpu_id
                ));
            }
        }
        if let (Some(warn), Some(timeout)) = (self.idle_warn_secs, self.idle_timeout_secs) {
            if timeout > 0 && warn >= timeout {
                return Err(format!(
                    "idle_warn_secs ({warn}) for GPU {} must be strictly less than idle_timeout_secs ({timeout})",
                    self.gpu_id
                ));
            }
        }
        if self.idle_notify_agents.len() > MAX_IDLE_NOTIFY_AGENTS {
            return Err(format!(
                "idle_notify_agents for GPU {} may list at most {MAX_IDLE_NOTIFY_AGENTS} agents",
                self.gpu_id
            ));
        }
        for agent in &self.idle_notify_agents {
            let trimmed = agent.trim();
            let id = trimmed.strip_prefix("T3-").unwrap_or(trimmed);
            if id.is_empty()
                || id.len() > 128
                || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
                || id == "I_AM_NOT_AN_AGENT"
            {
                return Err(format!(
                    "idle_notify_agents entry {agent:?} for GPU {} must be 1..=128 printable non-whitespace non-control bytes and not I_AM_NOT_AN_AGENT",
                    self.gpu_id
                ));
            }
        }
        Ok(())
    }

    /// Fail-closed validation for untrusted cloud GPU registrations: rejects `trusted == true`,
    /// wildcard `"*"` runner permissions, missing `owner_agent_id`, or invalid governance timers.
    pub fn validate_untrusted_opsec(&self) -> Result<(), String> {
        validate_gpu_id_token(&self.gpu_id, false)?;
        if self.trusted {
            return Err(format!(
                "untrusted cloud GPU {} must set trusted=false",
                self.gpu_id
            ));
        }
        if self.allowed_runners.is_empty() {
            return Err(format!(
                "untrusted cloud GPU {} must declare at least one allowed_runner",
                self.gpu_id
            ));
        }
        if self.allowed_runners.iter().any(|r| r == "*") {
            return Err(format!(
                "untrusted cloud GPU {} must not use wildcard allowed_runners=[\"*\"]",
                self.gpu_id
            ));
        }
        if let Some(ref b) = self.billing {
            b.validate()?;
        }
        self.validate_governance()?;
        Ok(())
    }
}

/// Live telemetry, process list, billing, and state update payload for `ProviderCmd::UpdateGpuTelemetry`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExternalGpuTelemetryUpdate {
    pub gpu_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ExternalGpuState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_count: Option<usize>,
    /// Full active GPU process snapshot from the remote secondary queue / NVML monitor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processes: Option<Vec<ExternalGpuProcess>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_cpu_cores: Option<f64>,
    /// Live billing / budget update for this machine's account.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing: Option<MachineBilling>,
    /// Current SM clock in MHz (`nvmlDeviceGetClockInfo(NVML_CLOCK_SM)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<u32>,
    /// Raw NVML clocks event / throttle reasons bitmask (`nvmlDeviceGetCurrentClocksEventReasons`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_reasons: Option<u64>,
    /// Cumulative device energy counter in millijoules (`nvmlDeviceGetTotalEnergyConsumption`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_mj: Option<u64>,
}

impl ExternalGpuTelemetryUpdate {
    pub fn for_gpu(gpu_id: impl Into<String>) -> Self {
        Self {
            gpu_id: gpu_id.into(),
            ..Default::default()
        }
    }

    pub fn with_state(mut self, state: ExternalGpuState) -> Self {
        self.state = Some(state);
        self
    }

    pub fn with_utilization(mut self, gpu_util_pct: Option<u32>, mem_util_pct: Option<u32>) -> Self {
        self.gpu_util_pct = gpu_util_pct;
        self.mem_util_pct = mem_util_pct;
        self
    }

    pub fn with_vram_used(mut self, vram_used_bytes: u64) -> Self {
        self.vram_used_bytes = Some(vram_used_bytes);
        self
    }

    pub fn with_power(mut self, power_watts: Option<f64>, power_limit_watts: Option<f64>) -> Self {
        self.power_watts = power_watts;
        self.power_limit_watts = power_limit_watts;
        self
    }

    pub fn with_temp_c(mut self, temp_c: u32) -> Self {
        self.temp_c = Some(temp_c);
        self
    }

    pub fn with_sm_clock_mhz(mut self, sm_clock_mhz: u32) -> Self {
        self.sm_clock_mhz = Some(sm_clock_mhz);
        self
    }

    pub fn with_throttle_reasons(mut self, throttle_reasons: u64) -> Self {
        self.throttle_reasons = Some(throttle_reasons);
        self
    }

    pub fn with_energy_mj(mut self, energy_mj: u64) -> Self {
        self.energy_mj = Some(energy_mj);
        self
    }

    pub fn with_processes(mut self, processes: Vec<ExternalGpuProcess>) -> Self {
        self.process_count = Some(processes.len());
        self.processes = Some(processes);
        self
    }

    pub fn with_host_ram(mut self, used_bytes: Option<u64>, total_bytes: Option<u64>) -> Self {
        self.host_ram_used_bytes = used_bytes;
        self.host_ram_total_bytes = total_bytes;
        self
    }

    pub fn with_host_cpu_cores(mut self, cores: f64) -> Self {
        self.host_cpu_cores = Some(cores);
        self
    }

    pub fn with_billing(mut self, billing: MachineBilling) -> Self {
        self.billing = Some(billing);
        self
    }

    pub fn with_note(mut self, note: impl AsRef<str>) -> Self {
        self.note = Some(truncate_note(note.as_ref()));
        self
    }
}

/// Autonomous action taken by a remote secondary GPU queue on a running job and relayed to primary `gpu-switch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalJobAction {
    Preempted,
    Killed,
    Failed,
    Alert,
}

/// Payload for `ProviderCmd::ReportJobEvent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalJobEvent {
    pub gpu_id: String,
    pub handle: String,
    pub action: ExternalJobAction,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_state: Option<ExternalGpuState>,
}

/// Control signal pushed from primary `gpu-switch` to a remote secondary GPU queue for an assigned job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalJobSignal {
    Yield,
    Cancel,
    Kill,
}

/// Payload for `ProviderCmd::UpdatePluginStatus`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalPluginStatusUpdate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub authorized_sides: Vec<String>,
}

/// Payload for `ProviderCmd::UpdatePluginTab`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalPluginTabUpdate {
    pub tab_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub authorized_sides: Vec<String>,
    #[serde(default)]
    pub panel: Vec<String>,
    #[serde(default)]
    pub columns: Vec<PluginTableColumn>,
    #[serde(default)]
    pub running_rows: Vec<Vec<String>>,
    #[serde(default)]
    pub body_rows: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub running_tooltips: Vec<Option<PluginTooltip>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_tooltips: Vec<Option<PluginTooltip>>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Provider -> daemon commands on an `external_provider` session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ProviderCmd {
    RegisterGpu(ExternalGpuRegistration),
    UpdateGpuTelemetry(ExternalGpuTelemetryUpdate),
    DrainGpu {
        gpu_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    UnregisterGpu {
        gpu_id: String,
        #[serde(default)]
        reason: String,
    },
    /// Relays an autonomous secondary-queue action (`preempted`, `killed`, `failed`, `alert`)
    /// taken on a remote machine for an assigned job, with optional atomic GPU state update.
    ReportJobEvent(ExternalJobEvent),
    /// Publishes or updates a plugin-level summary row visible in `gpu-run status` / `status --live`
    /// even when 0 remote GPUs are currently registered (strictly scoped by `authorized_sides`).
    UpdatePluginStatus(ExternalPluginStatusUpdate),
    /// Publishes or updates a plugin-owned tab rendered inside `gpu-run status --live`
    /// (strictly scoped by `authorized_sides`; empty `title` removes `tab_id`).
    UpdatePluginTab(ExternalPluginTabUpdate),
    /// Requests a graceful provider hot-swap: moves all GPUs owned by this connection into
    /// `Detached` state for `grace_secs` (`1..=120` s, default `30` s) so a restarted provider
    /// daemon can reclaim them via `register_gpu` without dropping active jobs or prepared places.
    PrepareReload {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grace_secs: Option<u64>,
    },
    /// Publishes an authoritative snapshot of all currently provisioned cloud disks/volumes for
    /// `provider` (optionally scoped to `account`). Previously active disks in that scope absent
    /// from `disks` are closed and moved into permanent history (`state_dir/disks.json`).
    SyncDisks {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        account: Option<String>,
        #[serde(default)]
        disks: Vec<ExternalDiskInfo>,
    },
    /// Creates or updates one active cloud disk/volume in the permanent disk ledger.
    UpsertDisk(ExternalDiskInfo),
    /// Marks a cloud disk/volume as deleted/deprovisioned and archives it to permanent history.
    RemoveDisk {
        disk_id: String,
        #[serde(default)]
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_spent: Option<f64>,
    },
    /// Attaches settled post-release teardown duration and/or final invoice spend to an
    /// active or already-closed rental owned by this provider (`peer_uid`-authorized).
    ///
    /// `extra_teardown_secs` is the cumulative post-release teardown duration in seconds and is
    /// applied idempotently via `max`, so retrying `ReconcileRental` after a dropped socket or
    /// sending an updated cumulative value never double-counts `provider_teardown_secs`.
    /// `final_spent` is the authoritative settled spend for the rental.
    ReconcileRental {
        gpu_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra_teardown_secs: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_spent: Option<f64>,
    },
}

impl ProviderCmd {
    pub fn op_name(&self) -> &'static str {
        match self {
            Self::RegisterGpu(_) => "register_gpu",
            Self::UpdateGpuTelemetry(_) => "update_gpu_telemetry",
            Self::DrainGpu { .. } => "drain_gpu",
            Self::UnregisterGpu { .. } => "unregister_gpu",
            Self::ReportJobEvent(_) => "report_job_event",
            Self::UpdatePluginStatus(_) => "update_plugin_status",
            Self::UpdatePluginTab(_) => "update_plugin_tab",
            Self::PrepareReload { .. } => "prepare_reload",
            Self::SyncDisks { .. } => "sync_disks",
            Self::UpsertDisk(_) => "upsert_disk",
            Self::RemoveDisk { .. } => "remove_disk",
            Self::ReconcileRental { .. } => "reconcile_rental",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PluginAlign {
    #[default]
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginTableColumn {
    pub title: String,
    #[serde(default)]
    pub align: PluginAlign,
}

/// Hover tooltip attached to a row in a [`PluginTabView`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginTooltip {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default)]
    pub lines: Vec<String>,
    #[serde(default)]
    pub wrap: bool,
}

/// Authorized-viewer representation of a plugin-owned UI tab in `Status` / `status --live`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginTabView {
    pub tab_id: String,
    pub plugin: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub panel: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<PluginTableColumn>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub running_rows: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_rows: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub running_tooltips: Vec<Option<PluginTooltip>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_tooltips: Vec<Option<PluginTooltip>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub updated_at: f64,
}

/// Per-GPU-class calibrated backlog summary pushed inside [`ProviderEvent::Demand`] / [`QueueDemand`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassDemand {
    /// Normalized GPU class (e.g. `"rtx_pro_6000"`, `"b200"`, or `"any"` when unspecified).
    pub gpu_class: String,
    #[serde(default)]
    pub queued: usize,
    #[serde(default)]
    pub estimated_queued_gpu_secs: f64,
    #[serde(default)]
    pub estimated_local_ineligible_gpu_secs: f64,
    #[serde(default)]
    pub oldest_wait_secs: f64,
    /// Distinct categories of eligible queued jobs for this GPU class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categories: Vec<Category>,
    /// Number of eligible queued jobs for this class permitted on interruptible GPUs.
    #[serde(default)]
    pub interruptible_eligible_queued: usize,
    /// True only when `queued > 0` and every queued job for this class explicitly opted into China
    /// (`allow_china && category == Inference`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub all_allows_china: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pci_gen: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gpu_lanes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_host_ram_bytes: Option<u64>,
}

/// Reason category carried on [`ProviderEvent::ReleaseRental`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseReason {
    IdleTimeout,
    MaxRuntime,
    ManualStop,
    ForceStop,
    Emergency,
}

/// Aggregated external-GPU demand pushed by `gpu-switch` for the provider's side and `watch_runners`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QueueDemand {
    pub eligible_queued: usize,
    pub eligible_running_external: usize,
    pub max_vram_bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requested_compute_caps: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requested_gpu_classes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pcie_bw_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pci_gen: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gpu_lanes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_host_ram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requested_categories: Vec<Category>,
    /// Number of eligible queued jobs permitted on interruptible GPUs (e.g. excludes non-opted-in `train`).
    #[serde(default)]
    pub interruptible_eligible_queued: usize,
    /// True only when `eligible_queued > 0` and EVERY eligible queued job explicitly opted into
    /// China (`allow_china && category == Inference`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub all_demand_allows_china: bool,
    /// Informational count of queued `--idle-only` jobs allowed to fill idle external GPUs
    /// (excluded from `eligible_queued` so filler work never triggers renting new GPUs).
    #[serde(default)]
    pub idle_only_queued: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expected_runtime_secs: Option<u64>,
    #[serde(default)]
    pub estimated_queued_gpu_secs: f64,
    #[serde(default)]
    pub estimated_local_ineligible_gpu_secs: f64,
    #[serde(default)]
    pub estimated_local_backlog_secs: f64,
    #[serde(default)]
    pub raw_expected_queued_secs: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub demand_by_class: Vec<ClassDemand>,
    /// Oldest / highest-priority eligible queued job's non-empty `agent_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_queued_agent_id: Option<String>,
    /// Normalized `gpu_class` (or `"any"`) -> oldest / highest-priority eligible queued job's
    /// non-empty `agent_id` for that class.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub demanding_agent_by_class: BTreeMap<String, String>,
}

impl QueueDemand {
    pub fn has_queued(&self) -> bool {
        self.eligible_queued > 0
    }

    pub fn is_idle(&self) -> bool {
        self.eligible_queued == 0 && self.eligible_running_external == 0
    }
}

/// Daemon -> provider events on an `external_provider` session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProviderEvent {
    Ack {
        op: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpu_id: Option<String>,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    JobAssigned {
        gpu_id: String,
        handle: String,
        mode: Mode,
        vram: u64,
    },
    JobReleased {
        gpu_id: String,
        handle: String,
        state: JobState,
        /// Current state of `gpu_id` immediately after the release (`cleaning` when
        /// `verify_on_release` gated the GPU on releasing its last running job).
        gpu_state: ExternalGpuState,
    },
    /// Primary -> secondary queue control signal for a running job (yield, cancel, kill).
    JobSignal {
        gpu_id: String,
        handle: String,
        signal: ExternalJobSignal,
        reason: String,
        /// True when triggered by host `prepare-restart` rather than short priority preemption.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        restart: bool,
        /// Explicit checkpoint grace window (seconds) for this signal (e.g. `prepare-restart --grace`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grace_secs: Option<f64>,
        /// Explicit Unix timestamp deadline by which the worker should checkpoint and exit.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline_unix: Option<f64>,
        /// Optional checkpoint directory hint from `prepare-restart --checkpoint-dir`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_dir: Option<String>,
    },
    /// Push demand summary for the provider's own side (`Side::Host(peer_uid)`) and `watch_runners`,
    /// sent once after handshake and thereafter only when the summary tuple changes.
    Demand {
        eligible_queued: usize,
        eligible_running_external: usize,
        max_vram_bytes: u64,
        #[serde(default)]
        requested_compute_caps: Vec<[u32; 2]>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        requested_gpu_classes: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pcie_bw_gbps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pci_gen: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_gpu_lanes: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_host_ram_bytes: Option<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        requested_categories: Vec<Category>,
        #[serde(default)]
        interruptible_eligible_queued: usize,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        all_demand_allows_china: bool,
        #[serde(default)]
        idle_only_queued: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_expected_runtime_secs: Option<u64>,
        #[serde(default)]
        estimated_queued_gpu_secs: f64,
        #[serde(default)]
        estimated_local_ineligible_gpu_secs: f64,
        #[serde(default)]
        estimated_local_backlog_secs: f64,
        #[serde(default)]
        raw_expected_queued_secs: f64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        demand_by_class: Vec<ClassDemand>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_queued_agent_id: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        demanding_agent_by_class: BTreeMap<String, String>,
    },
    /// Machine-scoped rental governance / manual teardown instruction sent to the owning provider.
    ReleaseRental {
        gpu_id: String,
        instance_id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_ids: Vec<String>,
        reason_kind: ReleaseReason,
        reason: String,
        #[serde(default)]
        force: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grace_secs: Option<u64>,
    },
    /// Notifies `watch_ui: true` plugins whether any live viewer (`status --live`) is connected
    /// so plugins only refresh UI tabs while a human is watching (0% idle CPU otherwise).
    UiWatchers {
        active: bool,
    },
}

/// Summary of an active job running on an external GPU slot (shown in the remote machine/GPU panel).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalGpuJobSummary {
    pub id: u64,
    pub handle: String,
    pub category: Category,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner: Option<String>,
    #[serde(default)]
    pub opsec: bool,
}

/// Authorized-viewer representation of an external GPU slot in `Status`. Never carries `endpoint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalGpuView {
    pub gpu_id: String,
    pub provider: String,
    pub instance_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_alias: Option<String>,
    pub device_ordinal: u32,
    pub name: String,
    pub gpu_class: String,
    pub compute_cap: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_count: Option<u32>,
    pub vram_total_bytes: u64,
    #[serde(default)]
    pub vram_reserved_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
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
    /// Computed maximum remaining runtime in seconds across all active machines sharing
    /// `(provider, billing.account, billing.unit)`. `None` for owned/unmetered or unlimited accounts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_remaining_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_cpu_cores: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rented_since: Option<f64>,
    #[serde(default)]
    pub trusted: bool,
    #[serde(default)]
    pub interruptible: bool,
    #[serde(default = "default_true")]
    pub prefer_busy: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub verify_on_release: bool,
    pub allowed_runners: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_categories: Option<Vec<Category>>,
    pub state: ExternalGpuState,
    pub active_jobs: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_handles: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_job_details: Vec<ExternalGpuJobSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_util_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_reasons: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_mj: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processes: Vec<ExternalGpuProcess>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub registered_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_telemetry_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_grace_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_warn_repeat_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub idle_notify_agents: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_since: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_extended_until: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub extension_count: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_only: bool,
}

/// Authorized-viewer representation of an active external GPU plugin session in `Status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalPluginView {
    pub plugin: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_runners: Vec<String>,
    pub gpus: usize,
    pub updated_at: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_id_formatting_and_note_truncation_are_safe() {
        let id = format_gpu_id("colab", "acc/user@example:sess 1", 0);
        assert_eq!(id, "colab-acc-user-example-sess-1:0");
        assert!(validate_gpu_id_token(&id, false).is_ok());

        let long_id = format_gpu_id("gcp", &"a".repeat(200), 7);
        assert!(long_id.len() <= 128);
        assert!(long_id.ends_with(":7"));
        assert!(validate_gpu_id_token(&long_id, false).is_ok());

        // Multi-byte UTF-8 note truncation never splits a char boundary.
        let multi = "é".repeat(200);
        let trunc = truncate_note(&multi);
        assert!(trunc.len() <= MAX_NOTE_BYTES);
        assert_eq!(trunc.len() % 2, 0);
    }

    #[test]
    fn untrusted_opsec_validation_is_fail_closed() {
        let mut reg = ExternalGpuRegistration::untrusted_opsec(
            format_gpu_id("gcp", "vm-1", 0),
            "gcp",
            "vm-1",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            serde_json::json!({"transport": "outbound_phone_home"}),
        );
        assert_eq!(reg.gpu_class.as_deref(), Some("b200"));
        assert!(!reg.trusted);
        assert!(reg.verify_on_release);
        // Fail-closed: missing owner_agent_id on untrusted GPU must be rejected.
        assert!(reg.validate_untrusted_opsec().is_err());

        // Blank/whitespace-only owner_agent_id must also be rejected.
        reg.owner_agent_id = Some("   ".into());
        assert!(reg.validate_untrusted_opsec().is_err());

        // Overlong owner_agent_id (> 128 bytes) must be rejected.
        reg.owner_agent_id = Some("a".repeat(129));
        assert!(reg.validate_untrusted_opsec().is_err());

        // Valid owner_agent_id passes.
        reg = reg.with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        assert!(reg.validate_untrusted_opsec().is_ok());

        // max_runtime_secs == Some(0) is rejected.
        reg = reg.with_max_runtime_secs(Some(0));
        assert!(reg.validate_untrusted_opsec().is_err());
        reg = reg.with_max_runtime_secs(Some(3600));
        assert!(reg.validate_untrusted_opsec().is_ok());

        // max_runtime_grace_secs == Some(0) or > MAX_RUNTIME_GRACE_CAP_SECS is rejected; valid values pass.
        reg = reg.with_max_runtime_grace_secs(Some(0));
        let err = reg.validate_untrusted_opsec().unwrap_err();
        assert!(err.contains("max_runtime_grace_secs"), "{err}");
        reg = reg.with_max_runtime_grace_secs(Some(MAX_RUNTIME_GRACE_CAP_SECS + 1));
        let err = reg.validate_untrusted_opsec().unwrap_err();
        assert!(err.contains("max_runtime_grace_secs"), "{err}");
        reg = reg.with_max_runtime_grace_secs(Some(u64::MAX));
        assert!(reg.validate_untrusted_opsec().is_err());
        reg = reg.with_max_runtime_grace_secs(Some(MAX_RUNTIME_GRACE_CAP_SECS));
        assert!(reg.validate_untrusted_opsec().is_ok());
        reg = reg.with_max_runtime_grace_secs(Some(900));
        assert!(reg.validate_untrusted_opsec().is_ok());

        // idle_warn_secs >= idle_timeout_secs is rejected when idle_timeout_secs > 0.
        reg = reg
            .with_idle_timeout_secs(Some(120))
            .with_idle_warn_secs(Some(120));
        assert!(reg.validate_untrusted_opsec().is_err());
        reg = reg.with_idle_warn_secs(Some(150));
        assert!(reg.validate_untrusted_opsec().is_err());
        reg = reg.with_idle_warn_secs(Some(60));
        assert!(reg.validate_untrusted_opsec().is_ok());

        // Explicit idle_timeout_secs = Some(0) disables auto-idle timeout.
        reg = reg
            .with_idle_timeout_secs(Some(0))
            .with_idle_warn_secs(Some(60));
        assert!(reg.validate_untrusted_opsec().is_ok());

        reg.trusted = true;
        assert!(reg.validate_untrusted_opsec().is_err());

        reg.trusted = false;
        reg.allowed_runners = vec!["*".into()];
        assert!(reg.validate_untrusted_opsec().is_err());

        // Trusted unmetered host may omit owner_agent_id, but metered trusted host requires it.
        let mut trusted = ExternalGpuRegistration::trusted_host(
            format_gpu_id("lan", "box-1", 0),
            "lan",
            "box-1",
            0,
            "NVIDIA GeForce RTX 5090",
            [12, 0],
            32u64 << 30,
            serde_json::json!({"host": "10.0.0.5"}),
        );
        assert!(trusted.validate_governance().is_ok());
        trusted.billing = Some(MachineBilling {
            account: "acc".into(),
            unit: "USD".into(),
            cost_per_hour: 1.0,
            remaining_budget: None,
            spent: None,
        });
        assert!(trusted.validate_governance().is_err());
        trusted = trusted.with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        assert!(trusted.validate_governance().is_ok());
    }

    #[test]
    fn provider_wire_round_trip_and_hardware_parsers() {
        assert_eq!(normalize_gpu_class("NVIDIA RTX PRO 6000 Blackwell Server Edition"), "rtx_pro_6000");
        assert_eq!(normalize_gpu_class("NVIDIA RTX PRO 5000 Blackwell"), "rtx_pro_5000");
        assert_eq!(normalize_gpu_class("NVIDIA RTX PRO 4500 Blackwell"), "rtx_pro_4500");
        assert_eq!(normalize_gpu_class("NVIDIA RTX PRO 4000 Blackwell"), "rtx_pro_4000");
        assert_eq!(normalize_gpu_class("NVIDIA RTX 6000 Ada Generation"), "rtx_6000_ada");
        assert_eq!(normalize_gpu_class("NVIDIA RTX A6000"), "rtx_a6000");
        assert_eq!(normalize_gpu_class("NVIDIA RTX A5000"), "rtx_a5000");
        assert_eq!(normalize_gpu_class("NVIDIA RTX A4000"), "rtx_a4000");
        assert_eq!(normalize_gpu_class("NVIDIA GeForce RTX 5090"), "rtx_5090");
        assert_eq!(normalize_gpu_class("NVIDIA GeForce RTX 4080"), "rtx_4080");
        assert_eq!(normalize_gpu_class("NVIDIA GB200"), "gb200");
        assert_eq!(normalize_gpu_class("NVIDIA GB300"), "gb300");
        assert_eq!(normalize_gpu_class("NVIDIA B200"), "b200");
        assert_eq!(normalize_gpu_class("NVIDIA B300"), "b300");
        assert_eq!(parse_compute_cap("sm_120a").unwrap(), [12, 0]);
        assert_eq!(parse_compute_cap("10.0").unwrap(), [10, 0]);

        let demand_ev = ProviderEvent::Demand {
            eligible_queued: 2,
            eligible_running_external: 1,
            max_vram_bytes: 96u64 << 30,
            requested_compute_caps: vec![[12, 0], [10, 0]],
            requested_gpu_classes: vec!["b200".into(), "rtx_pro_6000".into()],
            min_pcie_bw_gbps: Some(16.0),
            min_pci_gen: Some(5),
            min_gpu_lanes: Some(16),
            min_host_ram_bytes: Some(48u64 << 30),
            requested_categories: vec![Category::Benchmark, Category::Inference],
            interruptible_eligible_queued: 2,
            all_demand_allows_china: false,
            idle_only_queued: 1,
            max_expected_runtime_secs: Some(1800),
            estimated_queued_gpu_secs: 185.0,
            estimated_local_ineligible_gpu_secs: 120.5,
            estimated_local_backlog_secs: 45.0,
            raw_expected_queued_secs: 2400.0,
            demand_by_class: vec![
                ClassDemand {
                    gpu_class: "b200".into(),
                    queued: 1,
                    estimated_queued_gpu_secs: 120.5,
                    estimated_local_ineligible_gpu_secs: 120.5,
                    oldest_wait_secs: 15.0,
                    categories: vec![Category::Benchmark],
                    interruptible_eligible_queued: 1,
                    all_allows_china: false,
                    min_pci_gen: Some(5),
                    min_gpu_lanes: Some(16),
                    min_host_ram_bytes: Some(48u64 << 30),
                },
                ClassDemand {
                    gpu_class: "rtx_pro_6000".into(),
                    queued: 1,
                    estimated_queued_gpu_secs: 64.5,
                    estimated_local_ineligible_gpu_secs: 0.0,
                    oldest_wait_secs: 5.0,
                    categories: vec![Category::Inference],
                    interruptible_eligible_queued: 1,
                    all_allows_china: true,
                    min_pci_gen: None,
                    min_gpu_lanes: None,
                    min_host_ram_bytes: None,
                },
            ],
            top_queued_agent_id: Some("T3-agent-1".into()),
            demanding_agent_by_class: BTreeMap::from([
                ("b200".into(), "T3-agent-1".into()),
                ("rtx_pro_6000".into(), "T3-agent-2".into()),
            ]),
        };
        let encoded = serde_json::to_string(&demand_ev).unwrap();
        let decoded: ProviderEvent = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, demand_ev);

        // ReleaseRental wire round-trip.
        let release_ev = ProviderEvent::ReleaseRental {
            gpu_id: "nebius-b200-node:0".into(),
            instance_id: "b200-node".into(),
            gpu_ids: vec![
                "nebius-b200-node:0".into(),
                "nebius-b200-node:1".into(),
            ],
            reason_kind: ReleaseReason::IdleTimeout,
            reason: "idle for 120s".into(),
            force: true,
            grace_secs: Some(0),
        };
        let rel_enc = serde_json::to_string(&release_ev).unwrap();
        let rel_dec: ProviderEvent = serde_json::from_str(&rel_enc).unwrap();
        assert_eq!(rel_dec, release_ev);

        // Legacy ProviderEvent::Demand wire JSON without calibrated backlog fields decodes cleanly.
        let legacy_json = r#"{"event":"demand","eligible_queued":1,"eligible_running_external":0,"max_vram_bytes":0}"#;
        let legacy: ProviderEvent = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(
            legacy,
            ProviderEvent::Demand {
                eligible_queued: 1,
                eligible_running_external: 0,
                max_vram_bytes: 0,
                requested_compute_caps: Vec::new(),
                requested_gpu_classes: Vec::new(),
                min_pcie_bw_gbps: None,
                min_pci_gen: None,
                min_gpu_lanes: None,
                min_host_ram_bytes: None,
                requested_categories: Vec::new(),
                interruptible_eligible_queued: 0,
                all_demand_allows_china: false,
                idle_only_queued: 0,
                max_expected_runtime_secs: None,
                estimated_queued_gpu_secs: 0.0,
                estimated_local_ineligible_gpu_secs: 0.0,
                estimated_local_backlog_secs: 0.0,
                raw_expected_queued_secs: 0.0,
                demand_by_class: Vec::new(),
                top_queued_agent_id: None,
                demanding_agent_by_class: BTreeMap::new(),
            }
        );

        // China jurisdiction helper matches CN/HK/MO without false-matching Taiwan or unrelated names.
        assert!(is_china_location(Some("CN"), None));
        assert!(is_china_location(Some("cn"), None));
        assert!(is_china_location(Some("HK"), None));
        assert!(is_china_location(Some("MO"), None));
        assert!(is_china_location(None, Some("Shanghai, CN")));
        assert!(is_china_location(None, Some("Beijing, China")));
        assert!(is_china_location(None, Some("Hong Kong, HK")));
        assert!(!is_china_location(Some("TW"), Some("Taiwan, TW")));
        assert!(!is_china_location(Some("BE"), Some("Belgium, BE")));
        assert!(!is_china_location(Some("CA"), Some("Ontario, CA")));
        assert!(!is_china_location(Some("NP"), Some("Nepal, NP")));
        assert!(!is_china_location(None, Some("Macon, US")));
    }

    #[test]
    fn machine_id_formatting_and_gpu_assignment_instance_id_round_trip() {
        assert_eq!(format_machine_id("colab", "g4"), "colab-g4");
        assert_eq!(
            format_machine_id("colab", "gpu-g4-s-1234"),
            "colab-gpu-g4-s-1234"
        );
        assert_eq!(
            format_machine_id("colab", "colab-gpu-g4-s-1234"),
            "colab-gpu-g4-s-1234"
        );
        assert_eq!(format_machine_id("vast", "vast:99"), "vast:99");
        assert_eq!(format_machine_id("owned", "lan-box2"), "owned-lan-box2");
        assert_eq!(format_machine_id("", "box-1"), "box-1");

        let ext = GpuAssignment {
            gpu_id: "colab-gpu-g4-s-1234:1".into(),
            location: GpuLocation::External,
            provider: Some("colab".into()),
            instance_id: Some("gpu-g4-s-1234".into()),
            device_ordinal: Some(1),
            endpoint: Some(serde_json::json!({"host": "10.0.0.1"})),
        };
        assert_eq!(ext.machine_id().as_deref(), Some("colab-gpu-g4-s-1234"));
        let val = serde_json::to_value(&ext).unwrap();
        assert_eq!(val["instance_id"], "gpu-g4-s-1234");
        let decoded: GpuAssignment = serde_json::from_value(val).unwrap();
        assert_eq!(decoded, ext);

        // Legacy JSON without `instance_id` still deserializes and derives machine_id cleanly.
        let legacy: GpuAssignment = serde_json::from_value(serde_json::json!({
            "gpu_id": "vast-42:0",
            "location": "external",
            "provider": "vast"
        }))
        .unwrap();
        assert_eq!(legacy.instance_id, None);
        assert_eq!(legacy.machine_id().as_deref(), Some("vast-42"));

        assert_eq!(GpuAssignment::local().machine_id(), None);
        assert!(serde_json::to_value(GpuAssignment::local())
            .unwrap()
            .get("instance_id")
            .is_none());
    }

    #[test]
    fn plugin_tab_tooltips_round_trip_and_default_when_omitted() {
        let tip = PluginTooltip {
            title: Some("rust_gpu-arbiter-0.1.0".into()),
            lines: vec![
                "Derivation: /nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0.drv"
                    .into(),
                "Hash: p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
            ],
            wrap: false,
        };
        let upd = ExternalPluginTabUpdate {
            tab_id: "compile-queue".into(),
            title: "Compile Queue".into(),
            authorized_sides: vec!["self".into()],
            panel: vec!["summary".into()],
            columns: vec![PluginTableColumn {
                title: "LABEL".into(),
                align: PluginAlign::Left,
            }],
            running_rows: vec![vec!["rust_gpu-arbiter-0.1.0".into()]],
            body_rows: Vec::new(),
            running_tooltips: vec![Some(tip.clone())],
            body_tooltips: Vec::new(),
            warnings: Vec::new(),
        };
        let encoded = serde_json::to_value(&upd).unwrap();
        assert!(encoded.get("running_tooltips").is_some());
        assert!(encoded.get("body_tooltips").is_none());
        let decoded: ExternalPluginTabUpdate = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, upd);

        // Legacy JSON without tooltip fields decodes cleanly with empty tooltip vectors.
        let legacy: PluginTabView = serde_json::from_value(serde_json::json!({
            "tab_id": "legacy",
            "plugin": "test",
            "title": "Legacy",
            "updated_at": 42.0
        }))
        .unwrap();
        assert!(legacy.running_tooltips.is_empty());
        assert!(legacy.body_tooltips.is_empty());
    }

    #[test]
    fn prepare_reload_wire_round_trip() {
        let default_cmd = ProviderCmd::PrepareReload { grace_secs: None };
        assert_eq!(default_cmd.op_name(), "prepare_reload");
        let enc_default = serde_json::to_value(&default_cmd).unwrap();
        assert_eq!(enc_default, serde_json::json!({"op": "prepare_reload"}));
        let dec_default: ProviderCmd = serde_json::from_value(enc_default).unwrap();
        assert_eq!(dec_default, default_cmd);

        let custom_cmd = ProviderCmd::PrepareReload {
            grace_secs: Some(45),
        };
        assert_eq!(custom_cmd.op_name(), "prepare_reload");
        let enc_custom = serde_json::to_value(&custom_cmd).unwrap();
        assert_eq!(
            enc_custom,
            serde_json::json!({"op": "prepare_reload", "grace_secs": 45})
        );
        let dec_custom: ProviderCmd = serde_json::from_value(enc_custom).unwrap();
        assert_eq!(dec_custom, custom_cmd);
    }

    #[test]
    fn external_disk_commands_wire_round_trip_and_rate_derivation() {
        let billing = ExternalDiskBilling {
            unit: "USD".into(),
            cost_per_hour: None,
            cost_per_gb_month: Some(0.15),
            spent: None,
        };
        billing.validate().unwrap();
        let rate = billing.effective_cost_per_hour(100u64 << 30).unwrap();
        assert!((rate - (15.0 / 730.0)).abs() < 1e-9);

        let disk = ExternalDiskInfo {
            disk_id: "vast:inst-42:disk".into(),
            provider: "vast".into(),
            raw_disk_id: "42".into(),
            name: "vast-42-disk".into(),
            kind: ExternalDiskKind::InstanceDisk,
            state: ExternalDiskState::StoppedInstance,
            size_bytes: 100u64 << 30,
            used_bytes: Some(25u64 << 30),
            attached_instance_id: Some("42".into()),
            attached_machine_alias: Some("vast-1".into()),
            region: Some("US".into()),
            zone: None,
            account: Some("vast-main".into()),
            owner_agent_id: Some("T3-owner".into()),
            billing: Some(billing),
            created_at: Some(1_700_000_000.0),
            auto_delete: Some(false),
            note: Some("stopped instance still billing storage".into()),
            authorized_sides: vec!["self".into()],
        };
        disk.validate().unwrap();
        assert!(disk.state.is_idle_billing());

        let sync = ProviderCmd::SyncDisks {
            provider: "vast".into(),
            account: Some("vast-main".into()),
            disks: vec![disk.clone()],
        };
        assert_eq!(sync.op_name(), "sync_disks");
        let dec_sync: ProviderCmd =
            serde_json::from_value(serde_json::to_value(&sync).unwrap()).unwrap();
        assert_eq!(dec_sync, sync);

        let upsert = ProviderCmd::UpsertDisk(disk);
        assert_eq!(upsert.op_name(), "upsert_disk");
        let dec_upsert: ProviderCmd =
            serde_json::from_value(serde_json::to_value(&upsert).unwrap()).unwrap();
        assert_eq!(dec_upsert, upsert);

        let remove = ProviderCmd::RemoveDisk {
            disk_id: "vast:inst-42:disk".into(),
            reason: "instance destroyed".into(),
            final_spent: Some(1.42),
        };
        assert_eq!(remove.op_name(), "remove_disk");
        let dec_remove: ProviderCmd =
            serde_json::from_value(serde_json::to_value(&remove).unwrap()).unwrap();
        assert_eq!(dec_remove, remove);
    }

    #[test]
    fn job_signal_restart_fields_are_wire_additive_and_backward_compatible() {
        let legacy = serde_json::json!({
            "event": "job_signal",
            "gpu_id": "vast-1:0",
            "handle": "s42",
            "signal": "yield",
            "reason": "preempted",
        });
        let dec_legacy: ProviderEvent = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            dec_legacy,
            ProviderEvent::JobSignal {
                gpu_id: "vast-1:0".into(),
                handle: "s42".into(),
                signal: ExternalJobSignal::Yield,
                reason: "preempted".into(),
                restart: false,
                grace_secs: None,
                deadline_unix: None,
                checkpoint_dir: None,
            }
        );
        // Normal non-restart signals omit the optional restart fields cleanly.
        let enc_legacy = serde_json::to_value(&dec_legacy).unwrap();
        assert!(enc_legacy.get("restart").is_none());
        assert!(enc_legacy.get("grace_secs").is_none());
        assert!(enc_legacy.get("deadline_unix").is_none());
        assert!(enc_legacy.get("checkpoint_dir").is_none());

        let restart_ev = ProviderEvent::JobSignal {
            gpu_id: "vast-1:0".into(),
            handle: "s42".into(),
            signal: ExternalJobSignal::Yield,
            reason: "prepare-restart: kernel upgrade".into(),
            restart: true,
            grace_secs: Some(120.0),
            deadline_unix: Some(1_700_000_120.0),
            checkpoint_dir: Some("/var/tmp/ckpts".into()),
        };
        let dec_restart: ProviderEvent =
            serde_json::from_value(serde_json::to_value(&restart_ev).unwrap()).unwrap();
        assert_eq!(dec_restart, restart_ev);
    }

    #[test]
    fn max_runtime_grace_secs_round_trips_and_defaults_when_omitted() {
        let reg = ExternalGpuRegistration::untrusted_opsec(
            format_gpu_id("colab", "g4-long", 0),
            "colab",
            "g4-long",
            0,
            "NVIDIA RTX PRO 6000",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": "10.0.0.1"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
        .with_max_runtime_secs(Some(84_600))
        .with_max_runtime_grace_secs(Some(900));
        reg.validate_untrusted_opsec().unwrap();

        let encoded = serde_json::to_value(&reg).unwrap();
        assert_eq!(encoded["max_runtime_grace_secs"], 900);
        let decoded: ExternalGpuRegistration = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded.max_runtime_grace_secs, Some(900));

        // Omitting max_runtime_grace_secs in JSON decodes cleanly as None and omits the key on re-encode.
        let mut without_grace = serde_json::to_value(&reg).unwrap();
        without_grace
            .as_object_mut()
            .unwrap()
            .remove("max_runtime_grace_secs");
        let legacy: ExternalGpuRegistration = serde_json::from_value(without_grace).unwrap();
        assert_eq!(legacy.max_runtime_grace_secs, None);
        assert!(serde_json::to_value(&legacy)
            .unwrap()
            .get("max_runtime_grace_secs")
            .is_none());

        // ExternalGpuView round-trips max_runtime_grace_secs additively.
        let view_json = serde_json::json!({
            "gpu_id": "colab-g4-long:0",
            "provider": "colab",
            "instance_id": "g4-long",
            "device_ordinal": 0,
            "name": "NVIDIA RTX PRO 6000",
            "gpu_class": "rtx_pro_6000",
            "compute_cap": [12, 0],
            "vram_total_bytes": 96u64 << 30,
            "allowed_runners": ["opsec"],
            "state": "ready",
            "active_jobs": 0,
            "registered_at": 1_700_000_000.0,
            "max_runtime_secs": 84_600,
            "max_runtime_grace_secs": 900
        });
        let view: ExternalGpuView = serde_json::from_value(view_json).unwrap();
        assert_eq!(view.max_runtime_grace_secs, Some(900));
        let reenc = serde_json::to_value(&view).unwrap();
        assert_eq!(reenc["max_runtime_grace_secs"], 900);
    }

    #[test]
    fn reconcile_rental_wire_round_trip() {
        let full = ProviderCmd::ReconcileRental {
            gpu_id: "vast-12345:0".into(),
            extra_teardown_secs: Some(12.5),
            final_spent: Some(1.87),
        };
        assert_eq!(full.op_name(), "reconcile_rental");
        let enc_full = serde_json::to_value(&full).unwrap();
        assert_eq!(
            enc_full,
            serde_json::json!({
                "op": "reconcile_rental",
                "gpu_id": "vast-12345:0",
                "extra_teardown_secs": 12.5,
                "final_spent": 1.87,
            })
        );
        let dec_full: ProviderCmd = serde_json::from_value(enc_full).unwrap();
        assert_eq!(dec_full, full);

        let spend_only = ProviderCmd::ReconcileRental {
            gpu_id: "vast-12345:0".into(),
            extra_teardown_secs: None,
            final_spent: Some(0.95),
        };
        assert_eq!(spend_only.op_name(), "reconcile_rental");
        let enc_spend = serde_json::to_value(&spend_only).unwrap();
        assert_eq!(
            enc_spend,
            serde_json::json!({
                "op": "reconcile_rental",
                "gpu_id": "vast-12345:0",
                "final_spent": 0.95,
            })
        );
        let dec_spend: ProviderCmd = serde_json::from_value(enc_spend).unwrap();
        assert_eq!(dec_spend, spend_only);
    }

    #[test]
    fn idle_warn_repeat_and_notify_agents_validate_and_round_trip() {
        let base = ExternalGpuRegistration::untrusted_opsec(
            format_gpu_id("colab", "g4-warn", 0),
            "colab",
            "g4-warn",
            0,
            "NVIDIA RTX PRO 6000",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": "10.0.0.2"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");

        // Warn-only mode: idle_timeout_secs=Some(0) with idle_warn_secs=Some(300) and repeat/agents.
        let reg = base
            .clone()
            .with_idle_timeout_secs(Some(0))
            .with_idle_warn_secs(Some(300))
            .with_idle_warn_repeat_secs(Some(1800))
            .with_idle_notify_agents(vec![
                "T3-00000000-0000-4000-8000-000000000002".into(),
                "00000000-0000-4000-8000-000000000003".into(),
            ]);
        reg.validate_untrusted_opsec().unwrap();

        let enc = serde_json::to_value(&reg).unwrap();
        assert_eq!(enc["idle_warn_repeat_secs"], 1800);
        assert_eq!(
            enc["idle_notify_agents"],
            serde_json::json!([
                "T3-00000000-0000-4000-8000-000000000002",
                "00000000-0000-4000-8000-000000000003"
            ])
        );
        let dec: ExternalGpuRegistration = serde_json::from_value(enc).unwrap();
        assert_eq!(dec, reg);

        // Explicit opt-out idle_warn_secs=Some(0) and warn-once idle_warn_repeat_secs=Some(0).
        let opt_out = base
            .clone()
            .with_idle_timeout_secs(Some(600))
            .with_idle_warn_secs(Some(0))
            .with_idle_warn_repeat_secs(Some(0));
        opt_out.validate_untrusted_opsec().unwrap();

        let warm_opt_out = base
            .clone()
            .with_idle_timeout_secs(Some(0))
            .with_idle_warn_secs(Some(0))
            .with_idle_warn_repeat_secs(Some(0));
        warm_opt_out.validate_untrusted_opsec().unwrap();

        // Upper bound MAX_IDLE_TIMER_SECS on idle_warn_secs and idle_warn_repeat_secs.
        let at_cap = base
            .clone()
            .with_idle_timeout_secs(Some(0))
            .with_idle_warn_secs(Some(MAX_IDLE_TIMER_SECS))
            .with_idle_warn_repeat_secs(Some(MAX_IDLE_TIMER_SECS));
        at_cap.validate_untrusted_opsec().unwrap();

        for too_big in [MAX_IDLE_TIMER_SECS + 1, u64::MAX] {
            let bad_warn = base
                .clone()
                .with_idle_timeout_secs(Some(0))
                .with_idle_warn_secs(Some(too_big));
            let err = bad_warn.validate_governance().unwrap_err();
            assert!(err.contains("idle_warn_secs"), "{err}");

            let bad_repeat = base
                .clone()
                .with_idle_timeout_secs(Some(0))
                .with_idle_warn_repeat_secs(Some(too_big));
            let err = bad_repeat.validate_governance().unwrap_err();
            assert!(err.contains("idle_warn_repeat_secs"), "{err}");
        }

        // Default fields omit keys cleanly on serialize and default when missing on deserialize.
        let enc_base = serde_json::to_value(&base).unwrap();
        assert!(enc_base.get("idle_warn_repeat_secs").is_none());
        assert!(enc_base.get("idle_notify_agents").is_none());
        let dec_base: ExternalGpuRegistration = serde_json::from_value(enc_base).unwrap();
        assert_eq!(dec_base.idle_warn_repeat_secs, None);
        assert!(dec_base.idle_notify_agents.is_empty());

        // Reject invalid idle_notify_agents entries and > MAX_IDLE_NOTIFY_AGENTS.
        let too_many = base.clone().with_idle_notify_agents(
            (0..=MAX_IDLE_NOTIFY_AGENTS)
                .map(|i| format!("T3-agent-{i}"))
                .collect(),
        );
        assert!(too_many.validate_governance().is_err());

        for bad in [
            "",
            "   ",
            "T3-has space",
            "T3- leading",
            "T3-\ttab",
            "T3-has\nnewline",
            "T3-\x07bell",
            "I_AM_NOT_AN_AGENT",
            "T3-I_AM_NOT_AN_AGENT",
            "T3-",
            "  T3-  ",
        ] {
            let r = base.clone().with_idle_notify_agents(vec![bad.into()]);
            assert!(r.validate_governance().is_err(), "should reject {bad:?}");
        }
        let overlong = base.clone().with_idle_notify_agents(vec!["a".repeat(129)]);
        assert!(overlong.validate_governance().is_err());
        let overlong_prefixed = base
            .clone()
            .with_idle_notify_agents(vec![format!("T3-{}", "a".repeat(129))]);
        assert!(overlong_prefixed.validate_governance().is_err());
        let exact_max = base.clone().with_idle_notify_agents(vec!["a".repeat(128)]);
        assert!(exact_max.validate_governance().is_ok());
        let exact_max_prefixed = base
            .clone()
            .with_idle_notify_agents(vec![format!("T3-{}", "a".repeat(128))]);
        assert!(exact_max_prefixed.validate_governance().is_ok());

        // ExternalGpuView round-trips both new fields additively and defaults when omitted.
        let view_json = serde_json::json!({
            "gpu_id": "colab-g4-warn:0",
            "provider": "colab",
            "instance_id": "g4-warn",
            "device_ordinal": 0,
            "name": "NVIDIA RTX PRO 6000",
            "gpu_class": "rtx_pro_6000",
            "compute_cap": [12, 0],
            "vram_total_bytes": 96u64 << 30,
            "allowed_runners": ["opsec"],
            "state": "ready",
            "active_jobs": 0,
            "registered_at": 1_700_000_000.0,
            "idle_warn_repeat_secs": 900,
            "idle_notify_agents": ["T3-agent-a"]
        });
        let view: ExternalGpuView = serde_json::from_value(view_json).unwrap();
        assert_eq!(view.idle_warn_repeat_secs, Some(900));
        assert_eq!(view.idle_notify_agents, vec!["T3-agent-a".to_string()]);
        let reenc = serde_json::to_value(&view).unwrap();
        assert_eq!(reenc["idle_warn_repeat_secs"], 900);
        assert_eq!(reenc["idle_notify_agents"], serde_json::json!(["T3-agent-a"]));

        let mut legacy_view_json = reenc;
        let obj = legacy_view_json.as_object_mut().unwrap();
        obj.remove("idle_warn_repeat_secs");
        obj.remove("idle_notify_agents");
        let legacy_view: ExternalGpuView = serde_json::from_value(legacy_view_json).unwrap();
        assert_eq!(legacy_view.idle_warn_repeat_secs, None);
        assert!(legacy_view.idle_notify_agents.is_empty());
        let legacy_reenc = serde_json::to_value(&legacy_view).unwrap();
        assert!(legacy_reenc.get("idle_warn_repeat_secs").is_none());
        assert!(legacy_reenc.get("idle_notify_agents").is_none());
    }
}
