//! Wire formats. Every connection carries one JSON object per line in each
//! direction.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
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
}

pub const PRIORITY_MIN: i8 = i8::MIN;
pub const PRIORITY_MAX: i8 = i8::MAX;

/// Parsed priority specification: either a normal `-128..=127` priority or a `max<N>` front-of-queue priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorityArg {
    Normal(i8),
    Max(i64),
}

impl PriorityArg {
    pub fn fields(self) -> (i8, Option<i64>) {
        match self {
            Self::Normal(p) => (p, None),
            Self::Max(m) => (0, Some(m)),
        }
    }
}

/// Parses either a normal integer priority (`-128..=127`) or `max<N>` (e.g. `max0`, `max10`, `max100`).
pub fn parse_priority_arg(text: &str) -> Result<PriorityArg, String> {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("max") {
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "max priority must be 'max' followed by a non-negative integer, not {text:?}"
            ));
        }
        let n = rest
            .parse::<i64>()
            .map_err(|_| format!("max priority must be 'max' followed by a non-negative integer, not {text:?}"))?;
        return Ok(PriorityArg::Max(n));
    }
    let p = trimmed
        .parse::<i8>()
        .ok()
        .filter(|p| (PRIORITY_MIN..=PRIORITY_MAX).contains(p))
        .ok_or_else(|| {
            format!("priority must be {PRIORITY_MIN}..{PRIORITY_MAX} or max<N>, not {text:?}")
        })?;
    Ok(PriorityArg::Normal(p))
}

/// Formats a job's priority for display (`max10`, `idle`, `idle(2)`, or `0`).
pub fn format_priority(priority: i8, max_priority: Option<i64>, idle_only: bool) -> String {
    if let Some(m) = max_priority {
        format!("max{m}")
    } else if idle_only {
        match priority {
            0 => "idle".to_string(),
            p => format!("idle({p})"),
        }
    } else {
        priority.to_string()
    }
}

/// Orthogonal marker for what kind of structured identity a job declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobKind {
    Kernel,
    Experiment,
    Model,
}

impl JobKind {
    pub fn as_str(self) -> &'static str {
        match self {
            JobKind::Kernel => "kernel",
            JobKind::Experiment => "experiment",
            JobKind::Model => "model",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            JobKind::Kernel => "K",
            JobKind::Experiment => "E",
            JobKind::Model => "M",
        }
    }
}

/// Structured job naming and repository metadata, split into dedicated columns in `status --live`.
/// Internally `--kernel-name` / `--experiment-name` / `--model-name` populate `main_name`, and
/// `--measurement-cell` (`NONE` -> `None`) / `--iteration-name` / `--purpose` populate `sub_name`,
/// while `kind` preserves which marker was used orthogonally to `Category`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobIdentity {
    pub kind: JobKind,
    pub main_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_branch: Option<String>,
}

impl JobIdentity {
    pub fn validate(&self, category: Category) -> Result<(), String> {
        if self.main_name.trim().is_empty() {
            return Err("job main name (--kernel-name / --experiment-name / --model-name) must not be empty".into());
        }
        match self.kind {
            JobKind::Kernel => {
                if self.sub_name.as_deref().is_some_and(|s| s.trim().is_empty()) {
                    return Err("--measurement-cell must be non-empty or NONE".into());
                }
            }
            JobKind::Experiment => {
                if self.sub_name.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    return Err("--experiment-name requires a non-empty --iteration-name".into());
                }
            }
            JobKind::Model => {
                if !matches!(category, Category::Inference | Category::Train) {
                    return Err("--model-name with --purpose is allowed only for --category inference or train".into());
                }
                if self.sub_name.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    return Err("--model-name requires a non-empty --purpose".into());
                }
            }
        }
        Ok(())
    }

    /// Synthesizes a compact display label when `--label` / `--name` is omitted.
    pub fn default_label(&self) -> String {
        match &self.sub_name {
            Some(sub) if !sub.is_empty() => format!("{} {sub}", self.main_name),
            _ => self.main_name.clone(),
        }
    }
}

/// Builds a `JobIdentity` from CLI/Python mutually-exclusive identity arguments.
#[allow(clippy::too_many_arguments)]
pub fn build_identity(
    kernel_name: Option<String>,
    measurement_cell: Option<String>,
    experiment_name: Option<String>,
    iteration_name: Option<String>,
    model_name: Option<String>,
    purpose: Option<String>,
    git_commit: Option<String>,
    git_branch: Option<String>,
    category: Category,
) -> Result<Option<JobIdentity>, String> {
    let has_kernel = kernel_name.is_some() || measurement_cell.is_some();
    let has_experiment = experiment_name.is_some() || iteration_name.is_some();
    let has_model = model_name.is_some() || purpose.is_some();
    let count = usize::from(has_kernel) + usize::from(has_experiment) + usize::from(has_model);
    if count > 1 {
        return Err(
            "choose only one job identity form: (--kernel-name + --measurement-cell), \
             (--experiment-name + --iteration-name), or (--model-name + --purpose)"
                .into(),
        );
    }
    let identity = if has_kernel {
        let main_name = kernel_name.ok_or("--measurement-cell requires --kernel-name")?;
        let cell = measurement_cell
            .ok_or("--kernel-name requires --measurement-cell CELL (or NONE if not applicable)")?;
        let sub_name = if cell == "NONE" { None } else { Some(cell) };
        Some(JobIdentity {
            kind: JobKind::Kernel,
            main_name,
            sub_name,
            git_commit,
            git_branch,
        })
    } else if has_experiment {
        let main_name = experiment_name.ok_or("--iteration-name requires --experiment-name")?;
        let sub_name = Some(iteration_name.ok_or("--experiment-name requires --iteration-name")?);
        Some(JobIdentity {
            kind: JobKind::Experiment,
            main_name,
            sub_name,
            git_commit,
            git_branch,
        })
    } else if has_model {
        let main_name = model_name.ok_or("--purpose requires --model-name")?;
        let sub_name = Some(purpose.ok_or("--model-name requires --purpose")?);
        Some(JobIdentity {
            kind: JobKind::Model,
            main_name,
            sub_name,
            git_commit,
            git_branch,
        })
    } else {
        None
    };
    if let Some(id) = &identity {
        id.validate(category)?;
    }
    Ok(identity)
}

/// The watchdog policy a client declares, shown in status. It relaxes nothing: every grant keeps the one GPU
/// usage contract (`switch::contract`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WatchdogPolicy {
    #[default]
    Standard,
    Lenient,
}

impl WatchdogPolicy {
    pub fn is_standard(&self) -> bool {
        *self == Self::Standard
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Lenient => "lenient",
        }
    }
    pub fn parse(word: &str) -> Result<Self, String> {
        match word {
            "standard" => Ok(Self::Standard),
            "lenient" => Ok(Self::Lenient),
            other => Err(format!(
                "unknown watchdog policy {other:?}; use standard or lenient"
            )),
        }
    }
}

/// An exclusive or shared lease may first run a GPU startup phase (`starting` -> `waitVRAM`/`waitEXCL` -> `running`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuStartup {
    pub seconds: f64,
    pub vram: u64,
    pub exclusive_vram: u64,
}

impl GpuStartup {
    pub fn validate(self, mode: Mode, cooperative: bool) -> Result<(), String> {
        if mode == Mode::Exclusive && cooperative {
            return Err("exclusive GPU startup requires a non-cooperative exclusive lease".into());
        }
        if !self.seconds.is_finite() || self.seconds <= 0.0 || self.vram == 0 || self.exclusive_vram == 0 {
            return Err("GPU startup needs positive seconds, startup VRAM and target VRAM".into());
        }
        Ok(())
    }
}

/// What a submit declares; shared by the CLI, the runner and the daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup: Option<GpuStartup>,
    pub mode: Mode,
    /// Declared peak VRAM in bytes; 0 for exclusive.
    pub vram: u64,
    pub category: Category,
    pub cooperative: bool,
    pub priority: i8,
    /// Wall-clock limit on the job's running time, counted by the runner:
    /// SIGTERM at the limit, SIGKILL after a grace period.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_runtime_secs: Option<u64>,
    /// Advisory duration of one GPU admission; -1 explicitly opts out without warning.
    #[serde(default)]
    pub expected_runtime_secs: Option<i64>,
    #[serde(default, skip_serializing_if = "WatchdogPolicy::is_standard")]
    pub watchdog: WatchdogPolicy,
    /// Whose turn a fresh entry takes in the line: a campaign names its own; none joins the side's pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<String>,
    /// A cooperative job's turn: how long it holds the card before it is asked to yield, within the daemon's bound
    /// (`switch::fairness::Turn`). None takes the daemon's defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_secs: Option<f64>,
    /// Opportunistic background tier: never ages over or competes with normal work or NInfer serving, and runs
    /// only after the GPU has stayed continuously empty for `idle_dwell_secs` (or gpu-switch's default dwell).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub idle_only: bool,
    /// Continuous GPU emptiness required before an `idle_only` job is told to prepare or admitted.
    /// None takes gpu-switch's `idle_only_dwell_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_dwell_secs: Option<f64>,
    /// Seconds before predicted GPU admission at which a place is told to prepare.
    /// None takes gpu-switch's `preparation_lead_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepare_lead_secs: Option<f64>,
    /// Declared host RAM required while preparing / waiting for the GPU (bytes).
    /// Used by `gpu-switch` to budget concurrent place wakeups against host memory; None falls back to
    /// `preparation_default_host_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_bytes: Option<u64>,
    /// Front-of-queue `max<N>` priority tier: always placed ahead of non-max jobs, higher `N` first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i64>,
    /// Agent identifier (`"T3-<thread-id>"` or `"I_AM_NOT_AN_AGENT"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Structured job naming and git metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<JobIdentity>,
    /// Cluster identifier (e.g. a campaign ID) for 30-minute per-alert-type steering rate limiting and summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    /// Exclusive-only alert threshold: steer agent if mean power during main `running` phase (>10s) falls below this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_power_alert_watts: Option<f64>,
    /// Exclusive-only alert threshold: steer agent if mean SM utilization (%) during main `running` phase (>10s) falls below this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_usage_alert_percent: Option<f64>,
    /// Optional local/external execution routing policy. None = local GPU only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_target: Option<ExecutionTarget>,
}

/// Wire protocol version for external GPU providers and dynamic local/external assignment.
pub const EXTERNAL_GPU_PROTOCOL: u64 = 2;

fn default_true() -> bool {
    true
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
    pub gpu_name_contains: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_id: Option<String>,
    /// First-class OpSec clearance flag: only jobs with effective OpSec (`Some(true)` or `None`
    /// with `runner == "opsec"`) may run on untrusted external devices. OpSec jobs may also run
    /// on trusted devices (including the local GPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opsec: Option<bool>,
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
            gpu_name_contains: None,
            gpu_id: None,
            opsec: None,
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
            .unwrap_or_else(|| self.runner.as_deref() == Some("opsec"))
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
                return Err(
                    "execution_target.gpu_name_contains must be 1 to 128 bytes".into(),
                );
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
    if compact.contains("rtx3090") {
        return "rtx_3090".into();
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
    if compact.contains("gb300") {
        return "gb300".into();
    }
    if compact.contains("gb200") {
        return "gb200".into();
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
    if compact.contains("rtx6000ada") {
        return "rtx_6000_ada".into();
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
    pub trusted: bool,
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

/// Live telemetry, process list, billing, and state update payload for `ProviderCmd::UpdateGpuTelemetry`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExternalGpuTelemetryUpdate {
    pub gpu_id: String,
    #[serde(default)]
    pub state: Option<ExternalGpuState>,
    #[serde(default)]
    pub gpu_util_pct: Option<u32>,
    #[serde(default)]
    pub mem_util_pct: Option<u32>,
    #[serde(default)]
    pub vram_used_bytes: Option<u64>,
    #[serde(default)]
    pub power_watts: Option<f64>,
    #[serde(default)]
    pub power_limit_watts: Option<f64>,
    #[serde(default)]
    pub temp_c: Option<u32>,
    #[serde(default)]
    pub process_count: Option<usize>,
    /// Full active GPU process snapshot from the remote secondary queue / NVML monitor.
    #[serde(default)]
    pub processes: Option<Vec<ExternalGpuProcess>>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub host_ram_used_bytes: Option<u64>,
    #[serde(default)]
    pub host_ram_total_bytes: Option<u64>,
    #[serde(default)]
    pub host_cpu_cores: Option<f64>,
    /// Live billing / budget update for this machine's account.
    #[serde(default)]
    pub billing: Option<MachineBilling>,
    /// Current SM clock in MHz (`nvmlDeviceGetClockInfo(NVML_CLOCK_SM)`).
    #[serde(default)]
    pub sm_clock_mhz: Option<u32>,
    /// Raw NVML clocks event / throttle reasons bitmask (`nvmlDeviceGetCurrentClocksEventReasons`).
    #[serde(default)]
    pub throttle_reasons: Option<u64>,
    /// Cumulative device energy counter in millijoules (`nvmlDeviceGetTotalEnergyConsumption`).
    #[serde(default)]
    pub energy_mj: Option<u64>,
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
    #[serde(default)]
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
        #[serde(default)]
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
    pub warnings: Vec<String>,
    pub updated_at: f64,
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
    },
    /// Push demand summary for the provider's own side (`Side::Host(peer_uid)`) and `watch_runners`,
    /// sent once after handshake and thereafter only when the summary tuple changes.
    Demand {
        eligible_queued: usize,
        eligible_running_external: usize,
        max_vram_bytes: u64,
        requested_compute_caps: Vec<[u32; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pcie_bw_gbps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_expected_runtime_secs: Option<u64>,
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

/// The longest share name a client may give.
pub const SHARE_MAX: usize = 128;

impl JobSpec {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(startup) = self.startup {
            startup.validate(self.mode, self.cooperative)?;
        }
        if self.mode == Mode::Shared && self.vram == 0 {
            return Err(
                "a --shared job declares its peak VRAM with --vram SIZE (e.g. 12G)".into(),
            );
        }
        if self.max_runtime_secs == Some(0) {
            return Err("the run-time limit must be at least one second".into());
        }
        validate_turn(self.turn_secs, self.cooperative)?;
        validate_idle(self.idle_only, self.idle_dwell_secs)?;
        validate_prepare_lead(self.prepare_lead_secs)?;
        crate::estimate::validate(self.expected_runtime_secs)?;
        if !(PRIORITY_MIN..=PRIORITY_MAX).contains(&self.priority) {
            return Err(format!(
                "priority must be in {PRIORITY_MIN}..={PRIORITY_MAX}"
            ));
        }
        if self.max_priority.is_some() && self.idle_only {
            return Err("max priority (--priority max<N>) cannot be combined with --idle-only".into());
        }
        if let Some(agent) = &self.agent_id {
            crate::agent_detect::validate_agent_id(agent)?;
        }
        if let Some(id) = &self.identity {
            id.validate(self.category)?;
        }
        if self.cluster.as_ref().is_some_and(|c| c.is_empty() || c.len() > 256) {
            return Err("cluster id must be 1 to 256 bytes".into());
        }
        validate_alerts(
            self.mode,
            self.mean_power_alert_watts,
            self.mean_usage_alert_percent,
        )?;
        if let Some(target) = &self.execution_target {
            target.validate()?;
            if self.idle_only && target.allow_external {
                return Err("--idle-only cannot be combined with allow_external".into());
            }
        }
        if self.share.as_ref().is_some_and(|share| {
            share.is_empty()
                || share.len() > SHARE_MAX
                || !share
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        }) {
            return Err(format!(
                "a share is 1 to {SHARE_MAX} bytes of letters, digits, '.', '_' and '-'"
            ));
        }
        Ok(())
    }
}

/// Validates optional exclusive mean power / utilization alert thresholds.
pub fn validate_alerts(
    mode: Mode,
    mean_power_alert_watts: Option<f64>,
    mean_usage_alert_percent: Option<f64>,
) -> Result<(), String> {
    if let Some(watts) = mean_power_alert_watts {
        if mode != Mode::Exclusive {
            return Err("--mean-power-alert is supported for --exclusive jobs only".into());
        }
        if !watts.is_finite() || watts <= 0.0 {
            return Err("--mean-power-alert must be a positive number of watts".into());
        }
    }
    if let Some(pct) = mean_usage_alert_percent {
        if mode != Mode::Exclusive {
            return Err("--mean-usage-alert is supported for --exclusive jobs only".into());
        }
        if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
            return Err("--mean-usage-alert must be a percentage in 0..=100".into());
        }
    }
    Ok(())
}

/// A turn is asked for by a cooperative job only, as a positive number of seconds.
pub fn validate_turn(turn_secs: Option<f64>, cooperative: bool) -> Result<(), String> {
    match turn_secs {
        Some(_) if !cooperative => Err("a turn (--turn-secs) belongs to a cooperative job".into()),
        Some(turn) if !turn.is_finite() || turn <= 0.0 => Err("a turn is a positive number of seconds".into()),
        _ => Ok(()),
    }
}

/// A client that asked for a turn refuses a gpu-switch that echoes none: an older one ignores the request.
pub fn turn_echoed(asked: Option<f64>, echoed: Option<f64>) -> Result<(), String> {
    match (asked, echoed) {
        (Some(_), None) => Err("gpu-switch cannot give a cooperative turn (--turn-secs); upgrade the service".into()),
        _ => Ok(()),
    }
}

/// An idle dwell belongs to an `--idle-only` job only, as a non-negative finite number of seconds.
pub fn validate_idle(idle_only: bool, idle_dwell_secs: Option<f64>) -> Result<(), String> {
    match idle_dwell_secs {
        Some(_) if !idle_only => Err("--idle-dwell-secs requires --idle-only".into()),
        Some(dwell) if !dwell.is_finite() || dwell < 0.0 => {
            Err("idle dwell (--idle-dwell-secs) must be a non-negative finite number of seconds".into())
        }
        _ => Ok(()),
    }
}

/// A client that asked for `--idle-only` refuses a gpu-switch that does not echo it: an older one would treat
/// the request as a normal-priority job.
pub fn idle_echoed(asked: bool, echoed: bool) -> Result<(), String> {
    match (asked, echoed) {
        (true, false) => Err("gpu-switch does not support idle-only scheduling (--idle-only); upgrade the service".into()),
        _ => Ok(()),
    }
}

/// A preparation lead time is a non-negative finite number of seconds.
pub fn validate_prepare_lead(lead_secs: Option<f64>) -> Result<(), String> {
    match lead_secs {
        Some(lead) if !lead.is_finite() || lead < 0.0 => Err(
            "preparation lead time (--prepare-lead-secs) must be a non-negative finite number of seconds"
                .into(),
        ),
        _ => Ok(()),
    }
}

// ---- gpu-run <-> gpu-switch ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Status,
    /// Turns the connection into a push stream of `Status` replies, keeping the daemon's active card sampling
    /// cadence while connected.
    WatchStatus,
    /// Latest cached card observation from the daemon's own NVML poller; issues no extra driver query.
    CardSnapshot,
    /// Turns the connection into a push stream of `CardSnapshot` replies on each daemon card poll, keeping the
    /// daemon's active card sampling cadence while connected.
    WatchCard,
    SwitchGpu,
    /// Hold the line, let the GPU-resident jobs finish, then start NInfer.
    SwitchNinfer,
    /// Change one of the caller's queued jobs by local ID or full handle.
    SetPriority {
        job: String,
        priority: String,
    },
    Cancel {
        id: u64,
    },
    /// Lease client reports its run on an interruptible external GPU was preempted.
    Preempted {
        reason: String,
    },
    Wait {
        id: u64,
    },
    /// The viewer's finished jobs from the history on disk (`switch::history`): job `id`, or the last `limit`
    /// written, the last first.
    History {
        #[serde(default)]
        id: Option<u64>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Kill {
        handle: String,
    },
    SetHostCache {
        mib: u64,
        apply_now: bool,
    },
    SetProfile {
        profile: String,
        apply_now: bool,
    },
    Serve {
        on: bool,
    },
    ServeStatus,
    /// Turns the connection into a runner session.
    Submit(SubmitRequest),
    /// Turns the connection into a lease client: a grant for the peer's own
    /// process tree, held while the connection lasts.
    Lease(LeaseRequest),
    /// Turns the connection into a multiplexed place session holding many places over one socket.
    PlaceMux,
    /// Counts for a lease client's yield decisions, never across-side details.
    Census {
        #[serde(default)]
        group: Option<String>,
    },
    /// Absolute target, or None to request exclusive execution.
    StartupGate { resume: Resume, target: Option<u64> },
    /// Irreversibly release exclusivity for bounded VRAM-only retention.
    RetainVram {
        resume: Resume,
        seconds: f64,
    },
    /// Monotonically shrink a running shared lease's reserved VRAM down to observed/reported peak + headroom.
    SettleVram {
        resume: Resume,
        #[serde(default)]
        peak_bytes: Option<u64>,
        headroom_bytes: u64,
    },
    /// Query the grant's current timing snapshot (preparation, non-contended GPU seconds, idle, and contended wait).
    Timing {
        resume: Resume,
    },
    /// Lease session: give the grant back.
    Release,
    /// Lease session: cleanup has begun for this exact shutdown request.
    ShutdownStarted {
        request_id: String,
    },
    Failed {
        reason: String,
    },
    /// Owner-requested terminal release without success or process signalling.
    Cancelled {
        reason: String,
    },
    /// Lease session, a told place: prepared, with the final figures of its run. Its placed mode,
    /// category, priority, label, watchdog and share stay.
    Ready(ReadyFigures),
    /// Lease session, a told place: why preparation still waits; an empty reason ends the wait. `parked`
    /// only while a large host claim waits in a front-end that holds nothing else.
    PreparationWait {
        reason: String,
        parked: bool,
    },
    /// Lease session, a told place before its `Ready`: the place now belongs to `to`, a live descendant of
    /// its owner. Acknowledged once durable, and again when its previous owner resends it.
    TransferPlace {
        to: ProcessIdentity,
    },
    /// Container socket only: turns the connection into the arbiter link.
    ArbiterAttach,
    /// Host socket only: turns the connection into an external GPU provider session.
    ExternalProvider {
        #[serde(default)]
        provider: Option<String>,
        /// Optional list of runner names to push `ProviderEvent::Demand` updates for (scoped to
        /// the peer UID's own side; zero polling and zero live NVML poller wakeups).
        #[serde(default)]
        watch_runners: Vec<String>,
        /// When true, pushes `ProviderEvent::UiWatchers { active }` whenever live viewers connect
        /// or disconnect so plugin-tab publishers use 0% CPU when nobody has `status --live` open.
        #[serde(default)]
        watch_ui: bool,
    },
}

/// Runner -> daemon, after a successful submit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RunnerReport {
    /// `pid` in the runner's pid namespace.
    Started {
        pid: u32,
    },
    SpawnFailed {
        error: String,
    },
    /// The run failed and its teardown follows; the run ends when its process exits.
    Failed {
        reason: String,
    },
    Finished {
        exit_code: Option<i32>,
        signal: Option<i32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Sig {
    Int,
    Term,
    Kill,
}

impl Sig {
    pub fn number(self) -> i32 {
        match self {
            Sig::Int => libc::SIGINT,
            Sig::Term => libc::SIGTERM,
            Sig::Kill => libc::SIGKILL,
        }
    }
}

/// Daemon -> runner.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RunnerEvent {
    Go {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assignment: Option<GpuAssignment>,
    },
    /// Cancelled while queued: exit without running anything.
    Cancel,
    /// Deliver to the job's process group.
    Signal {
        sig: Sig,
    },
    /// Cooperative job: create `$ML_GPU_YIELD`.
    Yield,
    /// The grant broke a rule of the GPU usage contract; the command keeps running (`switch::contract`).
    Violation {
        violation: Violation,
    },
    /// The card was found lost during one of the job's runs.
    DeviceLost {
        device_lost: GrantLoss,
    },
    /// After `finished`: nothing more, exit.
    Done,
}

/// What a gpu-run runner asks for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitRequest {
    #[serde(default)]
    pub name: Option<String>,
    pub cmd: Vec<String>,
    pub cwd: String,
    pub spec: JobSpec,
    /// The runner's log directory; the daemon names `<dir>/<id>.log` in it.
    pub log_dir: String,
    #[serde(default)]
    pub resume: Option<Resume>,
}

/// A job a client held before gpu-switch restarted: re-attached if gpu-switch
/// kept it, re-registered at its place if the token proves that place.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Resume {
    pub id: u64,
    pub token: String,
    pub key: Placement,
    /// Admitted, and its processes still use the grant.
    pub running: bool,
}

/// What a lease client asks for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup: Option<GpuStartup>,
    #[serde(default)]
    pub category: Category,
    #[serde(default)]
    pub max_runtime_secs: Option<u64>,
    #[serde(default)]
    pub expected_runtime_secs: Option<i64>,
    /// Opt in to typed shutdown with a bounded checkpoint interval.
    #[serde(default)]
    pub shutdown_grace_secs: Option<f64>,
    pub mode: Mode,
    #[serde(default)]
    pub vram: Option<u64>,
    /// Shown to the owner only.
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub priority: i8,
    /// One job's processes: a shared member of a running group never
    /// queues, and the group's VRAM counts once.
    #[serde(default)]
    pub group: Option<String>,
    /// Non-cooperative recovery only. Cooperative continuations use ordinary placement.
    #[serde(default)]
    pub requeued: bool,
    #[serde(default)]
    pub cooperative: bool,
    /// See `JobSpec::turn_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_secs: Option<f64>,
    #[serde(default)]
    pub resume: Option<Resume>,
    #[serde(default, skip_serializing_if = "WatchdogPolicy::is_standard")]
    pub watchdog: WatchdogPolicy,
    /// The line turn a fresh entry takes; see `JobSpec::share`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<String>,
    /// A place: the entry prepares only once gpu-switch tells it, and is admissible once it sent `Ready`.
    /// False is an entry ready on arrival, what every older client asks for.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prepares: bool,
    /// See `JobSpec::idle_only`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub idle_only: bool,
    /// See `JobSpec::idle_dwell_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_dwell_secs: Option<f64>,
    /// See `JobSpec::prepare_lead_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepare_lead_secs: Option<f64>,
    /// See `JobSpec::host_memory_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_bytes: Option<u64>,
    /// See `JobSpec::max_priority`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i64>,
    /// See `JobSpec::agent_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// See `JobSpec::identity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<JobIdentity>,
    /// See `JobSpec::cluster`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    /// See `JobSpec::mean_power_alert_watts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_power_alert_watts: Option<f64>,
    /// See `JobSpec::mean_usage_alert_percent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_usage_alert_percent: Option<f64>,
    /// Explicit job ID of a previously yielded cooperative job to continue under the same task ID
    /// and alert/telemetry history (still using ordinary queue placement).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continue_job: Option<u64>,
    /// Optional local/external execution routing policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_target: Option<ExecutionTarget>,
}

/// Client -> daemon commands inside a `place_mux` session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PlaceMuxCmd {
    Add {
        client_id: String,
        request: LeaseRequest,
    },
    Cancel {
        client_id: String,
        #[serde(default)]
        reason: String,
    },
    Transfer {
        client_id: String,
        to: ProcessIdentity,
    },
}

/// Daemon -> client events inside a `place_mux` session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum PlaceMuxEvent {
    Added {
        client_id: String,
        job: LeaseJob,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        warning: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preparation: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        reregistered: bool,
    },
    Cancelled {
        client_id: String,
    },
    Transferred {
        client_id: String,
        to: ProcessIdentity,
        job: LeaseJob,
    },
    Error {
        client_id: String,
        error: String,
    },
    Prepare {
        client_id: String,
        job_id: u64,
        handle: String,
    },
    Revoked {
        client_id: String,
        reason: String,
    },
    Waiting {
        client_id: String,
        waiting: String,
    },
    Closed {
        client_id: String,
        reason: String,
    },
}

/// A process by its pid and its start time, which tells it from a later process given the same pid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub birth: u64,
}

/// What a told place's `Ready` declares: the final figures of its run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadyFigures {
    pub vram: u64,
    #[serde(default)]
    pub expected_runtime_secs: Option<i64>,
    #[serde(default)]
    pub max_runtime_secs: Option<u64>,
    #[serde(default)]
    pub shutdown_grace_secs: Option<f64>,
}

impl ReadyFigures {
    /// The figures a request placed with.
    pub fn of(request: &LeaseRequest) -> Self {
        Self {
            vram: request.vram.unwrap_or(0),
            expected_runtime_secs: request.expected_runtime_secs,
            max_runtime_secs: request.max_runtime_secs,
            shutdown_grace_secs: request.shutdown_grace_secs,
        }
    }
}

/// A place's preparation as its owner sees it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparationView {
    pub told_at: Option<f64>,
    pub ready_at: Option<f64>,
    pub waiting: Option<String>,
    pub parked: bool,
    /// True while auto-parked after blocking runnable ready jobs for `preparation_stall_secs`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stalled: bool,
}

/// What keeps a waiting entry from the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockerKind {
    /// NInfer owns the GPU, is switching to it, or waits ahead.
    Ninfer,
    /// An exclusive job runs.
    ExclusiveRunning,
    /// An exclusive entry waits ahead and this one may not pass it.
    ExclusiveAhead,
    /// The running jobs leave no room.
    VramRoom,
    /// An untold place: the counted entries ahead fill the line window and its share's floor.
    PreparingAhead,
}

/// The kind of block and the shares of the jobs that block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blocker {
    pub kind: BlockerKind,
    pub shares: Vec<String>,
}

/// Running jobs and waiting exclusives as a lease client's group sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Census {
    /// An exclusive job or NInfer waits in the line.
    pub exclusive_waiting: bool,
    /// Running jobs outside the asking group.
    pub others: usize,
    /// Of those, the ones not cooperative.
    pub non_cooperative_others: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Reply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<Status>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<OwnJob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serve: Option<ServeStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub census: Option<Census>,
    /// `History`'s jobs, the last written first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<Vec<OwnJob>>,
    /// A submitted job's resume token and place in the line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<Resume>,
    /// The daemon's latest cached card sample (`CardSnapshot` / `WatchCard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_snapshot: Option<CardSnapshot>,
    /// External GPU provider protocol version (2), returned on `ExternalProvider` handshake.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_gpu_protocol: Option<u64>,
}

impl Reply {
    pub fn ok() -> Reply {
        Reply {
            ok: true,
            ..Default::default()
        }
    }
    pub fn message(m: impl Into<String>) -> Reply {
        Reply {
            ok: true,
            message: Some(m.into()),
            ..Default::default()
        }
    }
    pub fn error(e: impl Into<String>) -> Reply {
        Reply {
            ok: false,
            error: Some(e.into()),
            ..Default::default()
        }
    }
}

/// What `serve_status` and `serve` reveal: nothing about jobs, requests,
/// sizes or errors.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeStatus {
    pub phase: String,
    pub profile_current: Option<String>,
    pub profile_pending: Option<String>,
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

/// Detailed outcomes preserve the legacy lifecycle state on the wire. No daemon ends a job for a GPU usage
/// contract rule (`Rule`); those variants name the kills of daemons that did, so their records still load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalStatus {
    NoVram,
    NoInitialCompute,
    LowComputeDuty,
    IdleCompute90,
    IdleCompute30,
    NonZeroExit,
    VramRetentionExpired,
}
impl TerminalStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoVram => "killed, no VRAM",
            Self::NoInitialCompute => "killed, no compute in first 3s",
            Self::LowComputeDuty => "killed, compute idle >=50%",
            Self::IdleCompute90 => "killed, no compute >90s",
            Self::IdleCompute30 => "killed, no compute >30s",
            Self::NonZeroExit => "non-zero exit code",
            Self::VramRetentionExpired => "killed, VRAM retention deadline exceeded",
        }
    }
}

impl OwnJob {
    /// What the holder must read about its grants: each broken GPU usage contract rule (deduplicated with xN),
    /// each operational alert, then each card loss.
    pub fn warnings(&self, holder: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut seen_rules: BTreeMap<Rule, (String, usize)> = BTreeMap::new();
        for violation in &self.violations {
            seen_rules
                .entry(violation.rule)
                .and_modify(|(_, count)| *count += 1)
                .or_insert_with(|| (violation.warning(holder), 1));
        }
        for (_, (text, count)) in seen_rules {
            if count > 1 {
                out.push(format!("{text} (x{count})"));
            } else {
                out.push(text);
            }
        }
        for alert in &self.alerts {
            if alert.count > 1 {
                out.push(format!("gpu-queue: ALERT for {holder}: {} (x{})", alert.text, alert.count));
            } else {
                out.push(format!("gpu-queue: ALERT for {holder}: {}", alert.text));
            }
        }
        out.extend(self.device_lost.iter().map(|grant| grant.loss.notice(holder, grant.run)));
        out
    }
}

/// A job of the viewer's own side: everything.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OwnJob {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_phase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup: Option<GpuStartup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_vram: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_retention_deadline: Option<f64>,
    #[serde(default)]
    pub watchdog: WatchdogPolicy,
    #[serde(default)]
    pub terminal_status: Option<TerminalStatus>,
    /// The GPU usage contract's broken rules, once each (`switch::contract`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<Violation>,
    /// Additional operational alerts (e.g. exclusive mean power / usage alerts) recorded for this job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alerts: Vec<JobAlert>,
    /// The card losses linked to its runs, each with its run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub device_lost: Vec<GrantLoss>,
    /// While it runs: its GPU processes, each by its pid on the viewer's side.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_processes: Vec<GpuProcess>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timing: Option<JobTiming>,
    /// The card as sampled while the job held its grants; none before its first sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<JobTelemetry>,
    #[serde(default)]
    pub expected_runtime_secs: Option<u64>,
    pub id: u64,
    pub handle: String,
    pub state: JobState,
    pub mode: Mode,
    pub vram: u64,
    /// Declared host RAM reservation in bytes, if any (for both exclusive and shared jobs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_bytes: Option<u64>,
    /// Live host RAM (RSS) of the job's process tree in bytes while preparing, ready, running, or stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_used_bytes: Option<u64>,
    /// Measured ready-job charge for preparation lookahead, in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_memory_bytes: Option<u64>,
    /// Live CPU core usage of the job's process tree (1.0 = one full core) while active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<f64>,
    pub category: Category,
    pub cooperative: bool,
    /// The turn the daemon grants this cooperative job, if it asked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_secs: Option<f64>,
    /// Opportunistic idle-only tier, echoed when requested.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub idle_only: bool,
    /// Effective idle dwell window in seconds for an `idle_only` job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_dwell_secs: Option<f64>,
    pub priority: i8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i64>,
    /// Agent identifier (`"T3-<thread-id>"` or `"I_AM_NOT_AN_AGENT"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Resolved T3 thread title (and parent thread title if a subagent), when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_agent_name: Option<String>,
    /// Structured job naming and git metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<JobIdentity>,
    /// Cluster identifier, if part of a multi-job cluster.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_power_alert_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_usage_alert_percent: Option<f64>,
    /// 1-based place in the joint line while waiting.
    pub position: Option<usize>,
    /// Waiting behind NInfer's lease: runs only after `switch-gpu`.
    pub behind_ninfer: bool,
    /// gpu-run job: the command. Lease client: empty, see `label`.
    pub cmd: Vec<String>,
    pub label: Option<String>,
    /// A lease client rather than a gpu-run job.
    pub lease: bool,
    pub cwd: String,
    pub log: String,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub error: Option<String>,
    pub runner_pid: u32,
    pub pid: Option<u32>,
    pub submitted_at: f64,
    pub started_at: Option<f64>,
    pub finished_at: Option<f64>,
    pub runs: u32,
    /// A place's preparation; none for an entry ready on arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<PreparationView>,
    /// The share its fresh entry took its turn by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<String>,
    /// Why it waits, as the scheduler last decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocker: Option<Blocker>,
    /// Assigned GPU ID once admitted (`"local"` or an external `gpu_id`); None while queued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned_gpu: Option<String>,
    /// Execution routing target declared by this job (owner-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_target: Option<ExecutionTarget>,
    /// Past yielded or preempted turns recorded for this job ID, shown as receipts in `status` and `status --live`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turn_receipts: Vec<TurnReceipt>,
}

/// Receipt of a completed turn that ended via cooperative yield or preemption while the job keeps its ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnReceipt {
    pub run: u32,
    pub state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<f64>,
    pub finished_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned_gpu: Option<String>,
    /// Non-contended GPU seconds spent during this turn alone.
    pub gpu_seconds: f64,
    /// Cumulative non-contended GPU seconds across all turns up through this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_gpu_seconds: Option<f64>,
    /// Per-turn timing breakdown for this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<JobTiming>,
    /// Telemetry snapshot captured at the end of this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<JobTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct JobTiming {
    pub preparation_seconds: f64,
    pub gpu_seconds: f64,
    pub no_vram_seconds: f64,
    pub no_utilisation_seconds: f64,
    /// Seconds excluded from `gpu_seconds` and `no_utilisation_seconds` while another process
    /// was taking most of the GPU utilization.
    #[serde(default)]
    pub contended_seconds: f64,
}

/// A figure over a job's grants: its mean and its 90th percentile over the sampled intervals, each interval
/// weighted by its length (none before a second sample), and its peak over every sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p90: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99: Option<f64>,
    pub peak: f64,
}

/// A figure's value rounded to whole units, `-` when it has none.
fn whole(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.0}")).unwrap_or_else(|| "-".into())
}

impl Figure {
    /// `mean / p90 / peak` with `unit`, each rounded to whole units.
    fn text(&self, unit: &str) -> String {
        format!("{} / {} / {:.0}{unit}", whole(self.mean), whole(self.p90), self.peak)
    }

    /// `mean/p90` with `unit`, each rounded to whole units.
    pub fn typical(&self, unit: &str) -> String {
        format!("{}/{}{unit}", whole(self.mean), whole(self.p90))
    }
}

/// What a reason NVML gives for limiting the clocks answers to (`gpu::THROTTLE_REASONS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThrottleCause {
    /// The power cap or an external power brake.
    Power,
    /// A temperature limit.
    Heat,
    /// NVML's hardware slowdown, which either too much heat or too much power engages.
    Hardware,
    /// Nothing runs.
    Idle,
    /// A clock setting or another GPU of a sync-boost group.
    Setting,
}

impl ThrottleCause {
    /// Its name in `JobTelemetry::throttle_cause_seconds`.
    pub fn as_str(self) -> &'static str {
        match self {
            ThrottleCause::Power => "power",
            ThrottleCause::Heat => "heat",
            ThrottleCause::Hardware => "hardware",
            ThrottleCause::Idle => "idle",
            ThrottleCause::Setting => "setting",
        }
    }
}

/// What the card's energy counter grew by while a job held its grants, and the span its readings cover.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Energy {
    pub joules: f64,
    pub seconds: f64,
}

/// The card as gpu-switch sampled it while a job used its grants (`switch::telemetry`): from each grant's first use,
/// without idle stretches of more than a second or the idle at its end. The card-wide figures are
/// the job's own only while no other process computed (`shared_seconds`); the `process_*` figures and `vram_mib`
/// are its own processes' alone. A figure the card does not report is absent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct JobTelemetry {
    /// The span the weighted intervals cover, and the samples taken.
    pub seconds: f64,
    pub samples: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_watts: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_watts: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<Energy>,
    /// Percent of each driver sample period in which a kernel ran, and in which device memory was read or written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_utilization: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_utilization: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_celsius: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<Figure>,
    /// The job's processes' utilisation shares summed, as NVML samples each process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_sm_utilization: Option<Figure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_memory_utilization: Option<Figure>,
    /// The device memory the job's processes held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<Figure>,
    /// Seconds each reason limited the clocks, by NVML's reason.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub throttle_seconds: BTreeMap<String, f64>,
    /// Seconds in which a reason of each cause limited the clocks, by `ThrottleCause::as_str`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub throttle_cause_seconds: BTreeMap<String, f64>,
    /// Seconds in which a process other than the job's computed on the card.
    pub shared_seconds: f64,
}

impl JobTelemetry {
    /// Seconds in which a reason of `cause` limited the clocks.
    pub fn throttled(&self, cause: ThrottleCause) -> f64 {
        self.throttle_cause_seconds.get(cause.as_str()).copied().unwrap_or(0.0)
    }

    /// The figures on one line, each as mean / p90 / peak; the ones the card did not report are left out.
    pub fn line(&self) -> String {
        let figure = |name: &str, figure: &Option<Figure>, unit: &str| {
            figure.map(|figure| format!("{name} {}", figure.text(unit)))
        };
        let card = [
            figure("power", &self.power_watts, " W"),
            self.power_limit_watts.map(|limit| format!("cap {:.0} W", limit.peak)),
            self.energy.map(|energy| format!("energy {:.1} kJ", energy.joules / 1000.0)),
            figure("utilisation", &self.gpu_utilization, " %"),
            figure("memory", &self.memory_utilization, " %"),
            figure("temperature", &self.temperature_celsius, " °C"),
            figure("SM clock", &self.sm_clock_mhz, " MHz"),
        ];
        let own = [
            figure("SM", &self.process_sm_utilization, " %"),
            figure("memory", &self.process_memory_utilization, " %"),
            figure("VRAM", &self.vram_mib, " MiB"),
        ];
        let throttled = self
            .throttle_cause_seconds
            .iter()
            .map(|(cause, seconds)| Some(format!("{cause} {seconds:.0} s")));
        let joined = |parts: Vec<Option<String>>| {
            let parts: Vec<String> = parts.into_iter().flatten().collect();
            (!parts.is_empty()).then(|| parts.join(", "))
        };
        let sections = [
            joined(card.into()),
            joined(own.into()).map(|own| format!("its processes: {own}")),
            joined(throttled.collect()).map(|causes| format!("clocks limited by {causes}")),
            Some(format!("others computed {:.0} s", self.shared_seconds)),
        ];
        format!(
            "GPU over {:.0} s, mean / p90 / peak: {}",
            self.seconds,
            sections.into_iter().flatten().collect::<Vec<_>>().join("; ")
        )
    }
}

/// Another side's job: only this.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtherJob {
    pub handle: String,
    pub state: JobState,
    pub position: Option<usize>,
    pub mode: Mode,
    pub vram: u64,
    pub cooperative: bool,
    pub priority: i8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LineKind {
    Own,
    Other,
    Ninfer,
}

/// One waiting ticket of the joint line, in order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineEntry {
    pub position: usize,
    pub kind: LineKind,
    /// Own jobs: the id. Other side: the handle. NInfer: null.
    pub job: Option<String>,
    pub priority: i8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Counts {
    pub queued: usize,
    pub running: usize,
    /// Queued behind NInfer's lease, i.e. waiting for `switch-gpu`.
    pub waiting: usize,
}

/// The first card's live telemetry and hardware profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Card {
    pub name: String,
    /// Watts drawn now (the driver refreshes it about every half second) and the enforced cap.
    pub power_draw: f64,
    pub power_limit: f64,
    /// Degrees Celsius and percent.
    pub temperature: u32,
    pub utilization: u32,
    pub memory_used_mib: u64,
    pub memory_total_mib: u64,
    /// Canonical GPU class inferred from `name` (e.g. `"rtx_5090"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_class: Option<String>,
    /// CUDA compute capability `[major, minor]` (e.g. `[12, 0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<[u32; 2]>,
    /// Streaming multiprocessor (SM) count derived from NVML core count + compute capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_count: Option<u32>,
    /// Peak PCIe link bandwidth in GB/s derived from NVML max link gen and width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_bw_gbps: Option<f64>,
    /// Memory controller utilization percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_utilization: Option<u32>,
    /// Current SM clock in MHz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<u32>,
    /// Raw NVML clocks throttle / event reasons bitmask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_reasons: Option<u64>,
    /// Cumulative device energy counter in millijoules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_mj: Option<u64>,
    /// The figures this card does not support, by field name: each holds its type's default and shows as "n/a".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsupported: Vec<String>,
}

/// The first card as gpu-switch read it last, or why it could not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Telemetry {
    Read(Card),
    Unavailable { error: String },
}

impl Default for Telemetry {
    fn default() -> Telemetry {
        Telemetry::Unavailable {
            error: "gpu-switch has read no card".into(),
        }
    }
}

/// A process on the card in the daemon's latest NVML sample, visible in the requester's pid namespace and
/// excluding processes attributed to another side's gpu-switch jobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardProcess {
    pub pid: u32,
    pub device: u32,
    pub compute: bool,
    pub graphics: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    pub computing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_utilization: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_utilization: Option<u32>,
}

/// One active NVML clock-limiting reason in a card snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardThrottle {
    pub name: String,
    pub cause: String,
}

/// Complete card figures and visible processes from gpu-switch's latest cached NVML sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardSample {
    pub sampled_at: f64,
    #[serde(default)]
    pub uuids: Vec<String>,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_draw_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_watts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_celsius: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_utilization: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_utilization: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_millijoules: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_reasons: Option<Vec<CardThrottle>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_free_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_used_bytes: Option<u64>,
    pub compute_process_count: usize,
    #[serde(default)]
    pub processes: Vec<CardProcess>,
}

/// The card as gpu-switch last sampled it, or why no usable sample stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CardSnapshot {
    Read(CardSample),
    Unavailable { error: String },
    Lost { error: String, loss: DeviceLoss },
}

/// One interval in which gpu-switch found the card lost, identified by the switch process's incarnation and its
/// count within it. The card answered at some moment at or after `last_good_began` and was found lost at
/// `observed`: a conservative observation interval, not the moment of the loss.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceLoss {
    pub incarnation: crate::process_identity::Instance,
    pub number: u64,
    /// The start of the last read whose sample became usable; none when no read since the switch started was.
    pub last_good_began: Option<f64>,
    /// The failed read's start and return.
    pub read_began: f64,
    pub observed: f64,
    /// When gpu-switch applied the loss.
    pub published: f64,
    /// The failure's text.
    pub cause: String,
}

impl DeviceLoss {
    /// Why an entry waits while the card is lost: the same text for the whole loss, which names its cause and not
    /// the latest error.
    pub fn reason(&self) -> String {
        format!(
            "the GPU was found lost at {} ({}); no lease is granted until gpu-switch reads the card again",
            crate::local_time::text(self.observed),
            self.cause
        )
    }

    /// One interval, however often it is heard.
    pub fn same(&self, other: &DeviceLoss) -> bool {
        (&self.incarnation, self.number) == (&other.incarnation, other.number)
    }

    /// What the holder of run `run` reads: the observation interval, which names no moment of loss.
    pub fn notice(&self, holder: &str, run: u32) -> String {
        let read = format!(
            "the read that began at {} failed at {}",
            crate::local_time::text(self.read_began),
            crate::local_time::text(self.observed)
        );
        match self.last_good_began {
            Some(good) => format!(
                "gpu-queue: THE GPU WAS FOUND LOST during run {run} of {holder}: {}. The last usable read began at \
                 {}; {read}. GPU results of this run after {} are suspect.",
                self.cause,
                crate::local_time::text(good),
                crate::local_time::text(good)
            ),
            None => format!(
                "gpu-queue: THE GPU WAS FOUND LOST during run {run} of {holder}: {}. No read since gpu-switch \
                 started gave a usable sample; {read}. GPU results of this run are suspect.",
                self.cause
            ),
        }
    }
}

/// One association of a loss with one run of a job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrantLoss {
    pub run: u32,
    pub loss: DeviceLoss,
}

impl GrantLoss {
    /// The same loss of the same run: one association, however often it is heard.
    pub fn same(&self, other: &GrantLoss) -> bool {
        self.run == other.run && self.loss.same(&other.loss)
    }
}

/// What a lease session can say of a card loss during its grant. Its JSON text is the one serialization of a lease's
/// loss at the binding and receipt boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DeviceLossReport {
    /// The session could report a loss and heard none.
    None,
    /// A connection of the session reached a gpu-switch that does not report losses.
    Unreported,
    Lost(GrantLoss),
}

impl DeviceLossReport {
    pub fn text(&self) -> String {
        serde_json::to_string(self).expect("serializable")
    }
}

/// Host RAM figures from `/proc/meminfo` (`MemTotal - MemAvailable`, `MemTotal`), in MiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemory {
    pub used_mib: u64,
    pub total_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Status {
    pub summary: String,
    pub serve: ServeStatus,
    pub serve_wanted: bool,
    pub owner: String,
    /// Configured profile names.
    pub profiles: Vec<String>,
    pub host_cache_current_mib: Option<u64>,
    pub host_cache_pending_mib: Option<u64>,
    /// Host RAM usage (`MemTotal - MemAvailable`) and total from `/proc/meminfo`, in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory: Option<HostMemory>,
    pub gpu_processes: usize,
    /// The card, as gpu-switch read it at its last poll.
    #[serde(default)]
    pub card: Telemetry,
    /// The card's current loss, typed for programs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_lost: Option<DeviceLoss>,
    pub own: Counts,
    pub others: Counts,
    pub line: Vec<LineEntry>,
    pub jobs: Vec<OwnJob>,
    pub other_jobs: Vec<OtherJob>,
    /// Container side only: NInfer's last error.
    pub ninfer_error: Option<String>,
    /// External GPUs authorized for this viewer, without endpoint credentials.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_gpus: Vec<ExternalGpuView>,
    /// External GPU plugins authorized for this viewer that published a status summary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_plugins: Vec<ExternalPluginView>,
    /// Plugin-owned UI tabs authorized for this viewer, rendered as clickable tabs in `status --live`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugin_tabs: Vec<PluginTabView>,
}

// ---- gpu-switch <-> gpu-arbiter ----

/// Daemon -> arbiter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ArbiterCmd {
    Start {
        profile: Option<String>,
        host_context_mib: Option<u64>,
    },
    Stop {
        drain_timeout_secs: Option<f64>,
    },
}

/// Arbiter -> daemon. Pids are in the arbiter's namespace.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ArbiterEvent {
    Starting {
        pid: u32,
    },
    Serving {
        pid: u32,
    },
    Draining,
    Stopped {
        pid: Option<u32>,
    },
    /// Start failed, or NInfer exited by itself. NInfer is not running.
    Failed {
        error: String,
    },
}

// ---- lease clients ----

/// A line key: lower sorts first. Fresh normal entries are `(1, arrival ns)`,
/// re-queued normal ones `(0, ns)`; `switch-ninfer` puts NInfer at `(0, 0)`;
/// `--idle-only` entries are `(2, ns)`, strictly behind every normal entry and NInfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Placement {
    pub class: u8,
    pub ns: u64,
}

/// What a lease client is told, each its own line.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ClientMsg {
    /// Why it still waits; sent whenever the reason changes.
    Waiting {
        waiting: String,
    },
    /// Admitted: the grant lasts until `release` or EOF.
    Granted {
        granted: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assignment: Option<GpuAssignment>,
    },
    /// Deliver to itself (policing, cross-side kill).
    Signal {
        signal: Sig,
    },
    Shutdown {
        shutdown: ShutdownRequest,
    },
    /// The grant broke a rule of the GPU usage contract; it keeps running (`switch::contract`).
    Violation {
        violation: Violation,
    },
    /// A place is told to prepare: it is among the first places of the line, or of its share.
    Prepare {
        prepare: bool,
    },
    /// A told place was revoked before its grant (for example, normal work or NInfer serving arrived while an
    /// `--idle-only` place was preparing).
    Revoked {
        revoked: String,
    },
    /// A place's transfer is durable: it belongs to this process now.
    Transferred {
        transferred: ProcessIdentity,
    },
    /// The last line of a session the client released or cancelled: every rule its grant broke, the loss linked
    /// to its run, and the card as sampled over its grants. Declared before `DeviceLost`: serde takes the first
    /// variant that parses.
    Violations {
        violations: Vec<Violation>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device_lost: Option<GrantLoss>,
        /// The card as sampled over the job's grants.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        telemetry: Option<JobTelemetry>,
        /// The grant's timing snapshot (excluding contended wait seconds from `gpu_seconds`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timing: Option<JobTiming>,
    },
    /// The card was found lost during the grant.
    DeviceLost {
        device_lost: GrantLoss,
    },
}

/// A rule of the GPU usage contract every grant keeps (`switch::contract`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    NoVram,
    NoInitialCompute,
    LowComputeDuty,
    IdleCompute90,
    IdleCompute30,
    VramRetentionExpired,
}

/// Unified alert classification for per-job deduplication, per-cluster rate limiting, and T3 agent steering.
/// Note: `ResumeNoVram`, `ResumeNoInitialCompute`, and `Unknown` are internal/forward-compat variants and
/// are never serialized into wire `OwnJob.alerts` so older `gpu-run` binaries remain compatible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertKind {
    NoVram,
    NoInitialCompute,
    ResumeNoVram,
    ResumeNoInitialCompute,
    LowComputeDuty,
    IdleCompute90,
    IdleCompute30,
    VramRetentionExpired,
    MeanPowerLow,
    MeanUsageLow,
    TrainLowEfficiency,
    StuckOrphaned,
    InfiniteSpinHang,
    ForeignGpuProcess,
    GpuLost,
    RemoteAlert,
    #[serde(other)]
    Unknown,
}

impl From<Rule> for AlertKind {
    fn from(rule: Rule) -> Self {
        match rule {
            Rule::NoVram => AlertKind::NoVram,
            Rule::NoInitialCompute => AlertKind::NoInitialCompute,
            Rule::LowComputeDuty => AlertKind::LowComputeDuty,
            Rule::IdleCompute90 => AlertKind::IdleCompute90,
            Rule::IdleCompute30 => AlertKind::IdleCompute30,
            Rule::VramRetentionExpired => AlertKind::VramRetentionExpired,
        }
    }
}

impl AlertKind {
    pub fn as_str(self) -> &'static str {
        match self {
            AlertKind::NoVram => "no_vram",
            AlertKind::NoInitialCompute => "no_initial_compute",
            AlertKind::ResumeNoVram => "resume_no_vram",
            AlertKind::ResumeNoInitialCompute => "resume_no_initial_compute",
            AlertKind::LowComputeDuty => "low_compute_duty",
            AlertKind::IdleCompute90 => "idle_compute_90",
            AlertKind::IdleCompute30 => "idle_compute_30",
            AlertKind::VramRetentionExpired => "vram_retention_expired",
            AlertKind::MeanPowerLow => "mean_power_low",
            AlertKind::MeanUsageLow => "mean_usage_low",
            AlertKind::TrainLowEfficiency => "train_low_efficiency",
            AlertKind::StuckOrphaned => "stuck_orphaned",
            AlertKind::InfiniteSpinHang => "infinite_spin_hang",
            AlertKind::ForeignGpuProcess => "foreign_gpu_process",
            AlertKind::GpuLost => "gpu_lost",
            AlertKind::RemoteAlert => "remote_alert",
            AlertKind::Unknown => "unknown",
        }
    }
}

/// A recorded operational alert on a job (such as exclusive mean power/usage falling below threshold).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobAlert {
    pub kind: AlertKind,
    pub text: String,
    pub at: f64,
    #[serde(default = "default_alert_count")]
    pub count: u32,
}

fn default_alert_count() -> u32 {
    1
}

impl Rule {
    /// Whether a grant in its VRAM-only retention phase, which computes no more and frees its VRAM, still keeps
    /// the rule: it still had to compute first, and to end the phase by its deadline.
    pub fn binds_retention(self) -> bool {
        matches!(self, Rule::NoInitialCompute | Rule::VramRetentionExpired)
    }
}

/// A GPU process of one of the viewer's running jobs: its pid as the viewer's side sees it and its memory,
/// unknown where the driver reports none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuProcess {
    pub pid: u32,
    pub memory_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<f64>,
}

/// One broken rule of the GPU usage contract: which rule, in which run of the job (one grant each), its text
/// with the service's limits, and when.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Violation {
    pub rule: Rule,
    pub run: u32,
    pub text: String,
    pub at: f64,
}

impl Violation {
    /// What the holder reads: the run goes on, the fix is the holder's.
    pub fn warning(&self, holder: &str) -> String {
        format!(
            "gpu-queue: GPU USAGE CONTRACT VIOLATED by {holder}: {}. The grant held the GPU without using it, \
             keeping it from everyone else. Nothing was killed and the run's result stands, but this must be fixed: \
             do host work (imports, configuration, compilation, solving, file I/O) before requesting the lease, and \
             release it as soon as the GPU work ends.",
            self.text
        )
    }

    /// The same rule broken in the same grant: one violation, however often it is announced.
    pub fn same(&self, other: &Violation) -> bool {
        (self.rule, self.run) == (other.rule, other.run)
    }
}

/// The deadline is fixed when enforcement starts. An acknowledgement does not renew it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShutdownRequest {
    pub request_id: String,
    pub reason: String,
    pub deadline: f64,
    pub permanent: bool,
    #[serde(default)]
    pub handler_started: bool,
}

/// The job a lease reply names, and how to resume it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseJob {
    #[serde(default)]
    pub startup_protocol: u64,
    /// 2: the service tells the holder of a GPU usage contract breach instead of ending the grant, and answers
    /// the end of a session (release or cancellation) with every rule the grant broke; a failure report does not
    /// end the session.
    #[serde(default)]
    pub contract_protocol: u64,
    #[serde(default)]
    pub vram_retention_protocol: u64,
    /// 1: the service supports monotonic VRAM hot-shrinking (`Request::SettleVram`).
    #[serde(default)]
    pub vram_settle_protocol: u64,
    /// 1: the service supports live grant timing queries (`Request::Timing`) and includes `timing` in release reports.
    #[serde(default)]
    pub timing_protocol: u64,
    #[serde(default)]
    pub cancel_protocol: u64,
    /// The policy the client declared, echoed: clients refuse a daemon that cannot echo it. Every grant keeps
    /// the one GPU usage contract (`switch::contract`), whatever it declared.
    #[serde(default)]
    pub watchdog: WatchdogPolicy,
    /// 1: the service tells the holder of a card loss during its grant, and its final report carries it.
    #[serde(default)]
    pub device_loss_protocol: u64,
    /// The turn granted to the client's request, echoed: a client that asked for one refuses a daemon that cannot
    /// echo it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_secs: Option<f64>,
    /// Echoed for `--idle-only` requests: a client asking for `idle_only` refuses a daemon that does not echo it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub idle_only: bool,
    /// Effective idle dwell window echoed for an `idle_only` request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_dwell_secs: Option<f64>,
    /// 1: the service supports external GPU providers and `execution_target` routing.
    #[serde(default)]
    pub external_gpu_protocol: u64,
    pub id: u64,
    pub handle: String,
    pub resume: Resume,
}

pub fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Parses a numeric job ID or prefixed handle (`"1881"`, `"s1881"`, `"h1881"`, `"c1881"`, `"u1000-1881"`).
pub fn parse_job_id_or_handle(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("job ID must not be empty".into());
    }
    if let Ok(id) = trimmed.parse::<u64>() {
        return Ok(id);
    }
    let digits = trimmed
        .rsplit_once('-')
        .map(|(_, tail)| tail)
        .unwrap_or_else(|| trimmed.trim_start_matches(|c: char| c.is_ascii_alphabetic()));
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(id) = digits.parse::<u64>() {
            return Ok(id);
        }
    }
    Err(format!("invalid job ID or handle: {raw:?}"))
}

/// Python's `vram_bytes` (tools/gpu_exclusive.py:21-25).
pub fn parse_vram(text: &str) -> Option<u64> {
    let t = text.trim();
    let digits_end = t
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_digit() || *c == '.'))
        .map(|(i, _)| i)
        .unwrap_or(t.len());
    let (num, rest) = t.split_at(digits_end);
    let mut parts = num.splitn(2, '.');
    let int = parts.next()?;
    if int.is_empty() || !int.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if let Some(frac) = parts.next() {
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    let lower = rest.to_ascii_lowercase();
    let (unit, suffix) = match lower.chars().next() {
        Some(c @ ('k' | 'm' | 'g' | 't')) => (c, &lower[1..]),
        _ => (' ', lower.as_str()),
    };
    if !matches!(suffix, "" | "b" | "ib") {
        return None;
    }
    let mult: u64 = match unit {
        'k' => 1 << 10,
        'm' => 1 << 20,
        'g' => 1 << 30,
        't' => 1 << 40,
        _ => 1,
    };
    let value: f64 = num.parse().ok()?;
    Some((value * mult as f64) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Q-T3: only a cooperative job names a turn, a positive number of seconds; a client that asked for one refuses
    /// a reply that echoes none.
    #[test]
    fn a_turn_is_a_cooperative_jobs_positive_seconds_and_must_be_echoed() {
        assert_eq!(validate_turn(None, false), Ok(()));
        assert_eq!(validate_turn(Some(600.), true), Ok(()));
        assert!(validate_turn(Some(600.), false).unwrap_err().contains("cooperative"));
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(validate_turn(Some(bad), true).unwrap_err().contains("positive"), "{bad}");
        }
        assert_eq!(turn_echoed(None, None), Ok(()));
        assert_eq!(turn_echoed(Some(600.), Some(300.)), Ok(()));
        assert!(turn_echoed(Some(600.), None).unwrap_err().contains("upgrade the service"));
    }

    #[test]
    fn vram_like_python() {
        assert_eq!(parse_vram("12G"), Some(12 << 30));
        assert_eq!(parse_vram("1536M"), Some(1536 << 20));
        assert_eq!(parse_vram("2.5GiB"), Some(5 << 29));
        assert_eq!(parse_vram("2.5gib"), Some(5 << 29));
        assert_eq!(parse_vram("1000"), Some(1000));
        assert_eq!(parse_vram("1000B"), Some(1000));
        assert_eq!(parse_vram(" 4k "), Some(4096));
        assert_eq!(parse_vram("12GB"), Some(12 << 30));
        for bad in ["", "G", "1.G", ".5G", "12X", "12GiBs", "-1G", "1e3"] {
            assert_eq!(parse_vram(bad), None, "{bad}");
        }
    }
}

#[cfg(test)]
mod place_protocol_tests {
    use super::*;

    #[test]
    fn requests_and_resumes_of_older_clients_are_entries_ready_on_arrival_without_a_share() {
        let old: LeaseRequest = serde_json::from_value(serde_json::json!({
            "mode": "shared", "vram": 1024, "label": "x", "priority": 0, "group": null, "requeued": false,
            "cooperative": false, "category": "other", "expected_runtime_secs": 60,
            "resume": {"id": 3, "token": "ab", "key": {"class": 1, "ns": 7}, "running": false}}))
        .unwrap();
        assert!(!old.prepares && old.share.is_none());
        assert_eq!(old.resume.unwrap().key, Placement { class: 1, ns: 7 });
        let encoded = serde_json::to_value(LeaseRequest { resume: None, ..serde_json::from_value::<LeaseRequest>(
            serde_json::json!({"mode": "exclusive"})).unwrap() })
        .unwrap();
        assert!(encoded.get("prepares").is_none() && encoded.get("share").is_none(), "{encoded}");
        let ready: Request = serde_json::from_value(serde_json::json!({"op": "ready", "vram": 0})).unwrap();
        assert!(matches!(ready, Request::Ready(ReadyFigures { vram: 0, expected_runtime_secs: None, .. })));
        let prepare = serde_json::to_value(ClientMsg::Prepare { prepare: true }).unwrap();
        assert_eq!(prepare, serde_json::json!({"prepare": true}));
        assert!(matches!(serde_json::from_value(prepare).unwrap(), ClientMsg::Prepare { prepare: true }));
    }
}

#[cfg(test)]
mod native_category_tests {
    use super::*;
    #[test]
    fn native_lease_category_roundtrips_and_old_clients_keep_their_default() {
        let minimal = serde_json::json!({"mode": "shared", "vram": 1024});
        let old: LeaseRequest = serde_json::from_value(minimal.clone()).unwrap();
        assert_eq!(old.category, Category::Other);
        let mut typed = minimal;
        typed["category"] = serde_json::json!("accuracy");
        let request: LeaseRequest = serde_json::from_value(typed).unwrap();
        assert_eq!(request.category, Category::Accuracy);
        assert_eq!(
            serde_json::to_value(&request).unwrap()["category"],
            "accuracy"
        );
    }
}

#[cfg(test)]
mod device_loss_tests {
    use super::*;

    fn grant() -> GrantLoss {
        GrantLoss {
            run: 2,
            loss: DeviceLoss {
                incarnation: crate::process_identity::Instance { boot_id: "b".into(), pid: 7, start_ticks: 9 },
                number: 1,
                last_good_began: None,
                read_began: 2.0,
                observed: 3.0,
                published: 4.0,
                cause: "lost".into(),
            },
        }
    }

    #[test]
    fn each_report_is_its_one_text_and_parses_back() {
        assert_eq!(DeviceLossReport::None.text(), r#"{"state":"none"}"#);
        assert_eq!(DeviceLossReport::Unreported.text(), r#"{"state":"unreported"}"#);
        let lost = DeviceLossReport::Lost(grant());
        let text: serde_json::Value = serde_json::from_str(&lost.text()).unwrap();
        assert_eq!((&text["state"], &text["run"], &text["loss"]["observed"]), (&serde_json::json!("lost"), &serde_json::json!(2), &serde_json::json!(3.0)));
        for report in [DeviceLossReport::None, DeviceLossReport::Unreported, lost] {
            assert_eq!(serde_json::from_str::<DeviceLossReport>(&report.text()).unwrap(), report);
        }
        assert!(grant().loss.notice("h", 2).contains("No read since gpu-switch started gave a usable sample"));
    }

    #[test]
    fn a_grants_telemetry_reads_as_one_line_without_the_figures_the_card_did_not_report() {
        let figure = |mean, p90, peak| {
            Some(Figure {
                mean: Some(mean),
                p10: None,
                median: None,
                p90: Some(p90),
                p99: None,
                peak,
            })
        };
        let telemetry = JobTelemetry {
            seconds: 812.4,
            samples: 815,
            power_watts: figure(487.2, 561.0, 575.1),
            power_limit_watts: figure(575.0, 575.0, 575.0),
            energy: Some(Energy { joules: 395_812.0, seconds: 812.9 }),
            gpu_utilization: figure(93.1, 99.0, 100.0),
            memory_utilization: figure(61.0, 80.0, 88.0),
            temperature_celsius: figure(71.4, 74.0, 76.0),
            sm_clock_mhz: Some(Figure {
                mean: None,
                p10: None,
                median: None,
                p90: None,
                p99: None,
                peak: 2850.0,
            }),
            process_sm_utilization: figure(92.0, 99.0, 100.0),
            process_memory_utilization: figure(60.0, 79.0, 87.0),
            vram_mib: figure(29_404.0, 30_096.0, 30_112.0),
            throttle_seconds: BTreeMap::from([("sw_power_cap".into(), 640.2), ("hw_thermal_slowdown".into(), 2.0)]),
            throttle_cause_seconds: BTreeMap::from([("power".into(), 640.2), ("heat".into(), 2.0)]),
            shared_seconds: 0.0,
        };
        assert_eq!(
            telemetry.line(),
            "GPU over 812 s, mean / p90 / peak: power 487 / 561 / 575 W, cap 575 W, energy 395.8 kJ, utilisation 93 / \
             99 / 100 %, memory 61 / 80 / 88 %, temperature 71 / 74 / 76 °C, SM clock - / - / 2850 MHz; its processes: \
             SM 92 / 99 / 100 %, memory 60 / 79 / 87 %, VRAM 29404 / 30096 / 30112 MiB; clocks limited by heat 2 s, \
             power 640 s; others computed 0 s"
        );
        assert_eq!((telemetry.throttled(ThrottleCause::Power), telemetry.throttled(ThrottleCause::Idle)), (640.2, 0.0));
        assert_eq!(telemetry.power_watts.unwrap().typical(" W"), "487/561 W");
        let bare = JobTelemetry { process_sm_utilization: figure(1.0, 2.0, 2.0), ..JobTelemetry::default() };
        assert_eq!(bare.line(), "GPU over 0 s, mean / p90 / peak: its processes: SM 1 / 2 / 2 %; others computed 0 s");
        let older: JobTelemetry =
            serde_json::from_str(r#"{"seconds": 1.0, "samples": 2, "power_watts": {"mean": 5.0, "peak": 6.0}, "shared_seconds": 0.0}"#)
                .unwrap();
        assert_eq!(
            older.power_watts,
            Some(Figure {
                mean: Some(5.0),
                p10: None,
                median: None,
                p90: None,
                p99: None,
                peak: 6.0
            }),
            "a report from before p90"
        );
    }

    #[test]
    fn a_final_report_with_a_loss_parses_as_the_report_and_the_notice_as_the_notice() {
        let report = serde_json::to_string(&ClientMsg::Violations {
            violations: Vec::new(),
            device_lost: Some(grant()),
            telemetry: Some(JobTelemetry { samples: 2, ..JobTelemetry::default() }),
            timing: Some(JobTiming { gpu_seconds: 1.5, contended_seconds: 2.5, ..JobTiming::default() }),
        })
        .unwrap();
        assert!(matches!(
            serde_json::from_str(&report).unwrap(),
            ClientMsg::Violations {
                device_lost: Some(_),
                telemetry: Some(JobTelemetry { samples: 2, .. }),
                timing: Some(JobTiming { .. }),
                ..
            }
        ));
        let notice = serde_json::to_string(&ClientMsg::DeviceLost { device_lost: grant() }).unwrap();
        assert!(matches!(serde_json::from_str(&notice).unwrap(), ClientMsg::DeviceLost { .. }));
        let old: ClientMsg = serde_json::from_str(r#"{"violations": []}"#).unwrap();
        assert!(
            matches!(old, ClientMsg::Violations { device_lost: None, telemetry: None, timing: None, .. }),
            "an old final report"
        );
        let event = serde_json::to_value(RunnerEvent::DeviceLost { device_lost: grant() }).unwrap();
        assert_eq!(event["event"], "device_lost");
    }

    /// `Card` as ed650d4 declared it: its required fields, and unknown ones accepted.
    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    struct OldCard {
        name: String,
        power_draw: f64,
        power_limit: f64,
        temperature: u32,
        utilization: u32,
        memory_used_mib: u64,
        memory_total_mib: u64,
    }

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "snake_case")]
    #[allow(dead_code)]
    enum OldTelemetry {
        Read(OldCard),
        Unavailable { error: String },
    }

    #[test]
    fn a_card_reads_in_both_directions_across_the_unsupported_figures() {
        let old = serde_json::json!({"read": {"name": "g", "power_draw": 1.0, "power_limit": 2.0, "temperature": 3,
            "utilization": 4, "memory_used_mib": 5, "memory_total_mib": 6}});
        let Telemetry::Read(card) = serde_json::from_value::<Telemetry>(old).unwrap() else { panic!() };
        assert!(card.unsupported.is_empty(), "an old status reads with nothing unsupported");
        let new = serde_json::to_value(Telemetry::Read(Card { unsupported: vec!["power_draw".into()], ..card })).unwrap();
        assert!(matches!(serde_json::from_value::<OldTelemetry>(new).unwrap(), OldTelemetry::Read(OldCard { memory_total_mib: 6, .. })));
    }

    #[test]
    fn idle_only_validation_echo_and_revoked_wire_format() {
        assert!(validate_idle(false, None).is_ok());
        assert!(validate_idle(true, None).is_ok());
        assert!(validate_idle(true, Some(0.0)).is_ok());
        assert!(validate_idle(true, Some(15.5)).is_ok());
        assert!(validate_idle(false, Some(5.0)).is_err());
        assert!(validate_idle(true, Some(-0.1)).is_err());
        assert!(validate_idle(true, Some(f64::NAN)).is_err());
        assert!(validate_idle(true, Some(f64::INFINITY)).is_err());

        assert!(idle_echoed(false, false).is_ok());
        assert!(idle_echoed(true, true).is_ok());
        assert!(idle_echoed(true, false).is_err());

        let msg = serde_json::to_string(&ClientMsg::Revoked {
            revoked: "idle-only place revoked: normal job arrived".into(),
        })
        .unwrap();
        assert!(matches!(
            serde_json::from_str::<ClientMsg>(&msg).unwrap(),
            ClientMsg::Revoked { revoked } if revoked.contains("normal job arrived")
        ));

        // Older LeaseRequest JSON without idle fields deserializes with defaults.
        let old: LeaseRequest =
            serde_json::from_value(serde_json::json!({"mode": "exclusive"})).unwrap();
        assert!(!old.idle_only && old.idle_dwell_secs.is_none());
    }

    #[test]
    fn identity_forms_and_priority_arg_parsing() {
        assert_eq!(parse_priority_arg("0").unwrap(), PriorityArg::Normal(0));
        assert_eq!(parse_priority_arg("-10").unwrap(), PriorityArg::Normal(-10));
        assert_eq!(parse_priority_arg("10").unwrap(), PriorityArg::Normal(10));
        assert_eq!(parse_priority_arg("-128").unwrap(), PriorityArg::Normal(-128));
        assert_eq!(parse_priority_arg("127").unwrap(), PriorityArg::Normal(127));
        assert_eq!(parse_priority_arg("max0").unwrap(), PriorityArg::Max(0));
        assert_eq!(parse_priority_arg("max42").unwrap(), PriorityArg::Max(42));
        assert!(parse_priority_arg("max-1").is_err());
        assert!(parse_priority_arg("max").is_err());
        assert!(parse_priority_arg("-129").is_err());
        assert!(parse_priority_arg("128").is_err());
        assert_eq!(format_priority(0, Some(10), false), "max10");
        assert_eq!(format_priority(0, None, true), "idle");
        assert_eq!(format_priority(-2, None, true), "idle(-2)");
        assert_eq!(format_priority(-128, None, true), "idle(-128)");
        assert_eq!(format_priority(5, None, false), "5");
        assert_eq!(format_priority(127, None, false), "127");

        // Kernel with NONE cell
        let k = build_identity(
            Some("moe".into()),
            Some("NONE".into()),
            None,
            None,
            None,
            None,
            Some("abc123456789".into()),
            Some("unqualified/moe".into()),
            Category::Benchmark,
        )
        .unwrap()
        .unwrap();
        assert_eq!(k.kind, JobKind::Kernel);
        assert_eq!(k.main_name, "moe");
        assert_eq!(k.sub_name, None);

        // Experiment
        let e = build_identity(
            None,
            None,
            Some("lr-sweep".into()),
            Some("iter-3".into()),
            None,
            None,
            None,
            None,
            Category::Other,
        )
        .unwrap()
        .unwrap();
        assert_eq!(e.kind, JobKind::Experiment);
        assert_eq!(e.sub_name.as_deref(), Some("iter-3"));

        // Model allowed only for inference or train
        assert!(build_identity(
            None,
            None,
            None,
            None,
            Some("qwen3".into()),
            Some("prefill".into()),
            None,
            None,
            Category::Inference,
        )
        .is_ok());
        assert!(build_identity(
            None,
            None,
            None,
            None,
            Some("qwen3".into()),
            Some("pretrain".into()),
            None,
            None,
            Category::Train,
        )
        .is_ok());
        assert!(build_identity(
            None,
            None,
            None,
            None,
            Some("qwen3".into()),
            Some("bench".into()),
            None,
            None,
            Category::Benchmark,
        )
        .is_err());

        // Mixing two forms rejected
        assert!(build_identity(
            Some("moe".into()),
            Some("NONE".into()),
            Some("exp".into()),
            Some("i1".into()),
            None,
            None,
            None,
            None,
            Category::Benchmark,
        )
        .is_err());
    }
}
