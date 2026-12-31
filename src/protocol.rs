//! Wire formats. Every connection carries one JSON object per line in each
//! direction.

use std::collections::BTreeMap;

pub use gpu_switch_provider::protocol::{
    default_host_socket_path, format_gpu_id, format_machine_id, infer_gpu_class,
    is_china_location, normalize_gpu_class, parse_compute_cap, sanitize_gpu_id_segment,
    truncate_note, validate_gpu_id_token, Category, ClassDemand, ExecutionTarget, ExternalDiskBilling,
    ExternalDiskInfo, ExternalDiskKind, ExternalDiskState, ExternalGpuJobSummary,
    ExternalGpuProcess, ExternalGpuRegistration, ExternalGpuState, ExternalGpuTelemetryUpdate,
    ExternalGpuView, ExternalJobAction, ExternalJobEvent, ExternalJobSignal,
    ExternalPluginStatusUpdate, ExternalPluginTabUpdate, ExternalPluginView, GpuAssignment,
    GpuHardwareProfile, GpuLocation, JobState, MachineBilling, Mode, PluginAlign, PluginTabView,
    PluginTableColumn, PluginTooltip, ProviderCmd, ProviderEvent, QueueDemand, ReleaseReason,
    COLD_START_DEFAULT_SECS, DEFAULT_HOST_SOCKET_PATH, DEFAULT_RELOAD_GRACE_SECS,
    EXTERNAL_GPU_PROTOCOL, HOST_SOCKET_ENV, HOURS_PER_MONTH, MAX_IDLE_NOTIFY_AGENTS,
    MAX_RELOAD_GRACE_SECS, MAX_RUNTIME_GRACE_CAP_SECS, OPSEC_RUNNER,
    QUEUED_JOB_HANDOVER_FLOOR_SECS,
};
use serde::{Deserialize, Serialize};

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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Send a direct T3 thread message when this job completes (zero waiter process required).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub notify_on_complete: bool,
    /// Optional context note included in the T3 completion message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify_message: Option<String>,
    /// Optional per-job `SIGTERM -> SIGKILL` drain grace (seconds, `0..=120`) for `gpu-run submit`
    /// cancel and `max_runtime_secs` timeout enforcement. When unset, falls back to daemon config
    /// `job_kill_grace_secs` (10s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kill_grace_secs: Option<f64>,
    /// Linked persistent `PendingWork` ID (`w<N>`) when resumed from disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_id: Option<String>,
}

/// Maximum allowed per-job graceful drain window (`shutdown_grace_secs` / `kill_grace_secs`).
pub const MAX_SHUTDOWN_GRACE_SECS: f64 = 120.0;

/// Validates a per-job graceful drain window (`shutdown_grace_secs` or `kill_grace_secs`).
pub fn validate_shutdown_grace(grace: Option<f64>) -> Result<(), String> {
    if grace.is_some_and(|s| !s.is_finite() || !(0.0..=MAX_SHUTDOWN_GRACE_SECS).contains(&s)) {
        return Err(format!(
            "shutdown grace must be 0..{} seconds",
            MAX_SHUTDOWN_GRACE_SECS as u64
        ));
    }
    Ok(())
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
        validate_shutdown_grace(self.kill_grace_secs)?;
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
            if target.allow_china && self.category != Category::Inference {
                return Err(format!(
                    "--allow-china is only permitted for inference/data-generation jobs (--category inference), not {}",
                    self.category.as_str()
                ));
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
    /// Subscribe a T3 thread to direct completion notification for one or more jobs (or a cluster)
    /// without keeping any client waiter process alive.
    WatchNotify {
        #[serde(default)]
        ids: Vec<u64>,
        #[serde(default)]
        cluster: Option<String>,
        #[serde(default)]
        thread_id: Option<String>,
        #[serde(default)]
        message: Option<String>,
        #[serde(default)]
        fail_fast: bool,
    },
    /// Queue a job on durable disk (`state_dir/pending_work.json`) with zero live process while waiting.
    DeferWork(DeferWorkRequest),
    /// List caller's own saved/deferred/checkpointed pending work items.
    ListPendingWork,
    /// Claim one saved/ready `PendingWork` item for execution under the caller's UID/environment.
    ClaimPendingWork {
        work_id: String,
    },
    /// Cancel and remove one saved/deferred `PendingWork` item belonging to the caller.
    CancelPendingWork {
        work_id: String,
    },
    /// Push stream of `PendingWorkView` items for the caller's side as they become `ReadyToLaunch`.
    WatchPendingWork,
    /// Host socket only: freeze new GPU admissions, persist queued work to durable disk, and signal
    /// every active GPU process with `ShutdownKind::Restart` so PyTorch/ML jobs checkpoint to disk.
    PrepareRestart {
        #[serde(default)]
        grace_secs: Option<f64>,
        #[serde(default)]
        reason: Option<String>,
        #[serde(default)]
        checkpoint_dir: Option<String>,
        #[serde(default)]
        notify_thread: Option<String>,
    },
    /// Host socket only: abort a pending restart drain and reopen GPU admissions.
    CancelRestart,
    /// Active lease session: report that this process saved a restart checkpoint to disk so
    /// `gpu-switch` records it in durable `pending_work.json` for post-restart resume.
    ReportCheckpoint(CheckpointReport),
    /// Host socket only: backfill or update a historical (already-ended) GPU rental record in
    /// the permanent `state_dir/rentals.json` ledger.
    RecordHistoricalRental {
        record: Box<crate::switch::rentals::RentalRecord>,
        #[serde(default)]
        overwrite: bool,
    },
    /// Host socket only: backfill or update a historical (already-deleted) cloud disk record in
    /// the permanent `state_dir/disks.json` ledger.
    RecordHistoricalDisk {
        record: Box<crate::switch::disks::DiskRecord>,
        #[serde(default)]
        overwrite: bool,
    },
    /// Host socket only: stop or release an active external GPU rental machine.
    RentalStop {
        target: String,
        #[serde(default)]
        reason: Option<String>,
        #[serde(default)]
        force: bool,
        #[serde(default)]
        grace_secs: Option<u64>,
    },
    /// Host socket only: extend the max-runtime deadline of an active external GPU rental machine.
    RentalExtendDeadline {
        target: String,
        #[serde(default)]
        add_secs: Option<u64>,
        #[serde(default)]
        deadline_unix: Option<f64>,
        #[serde(default)]
        reason: Option<String>,
    },
    /// Host socket only: extend the idle timeout window of an active external GPU rental machine
    /// (hard cap 600 seconds / 10 minutes).
    RentalExtendIdle {
        target: String,
        secs: u64,
        #[serde(default)]
        reason: Option<String>,
    },
    /// Host socket only: emergency NInfer handover, escalating local running jobs via
    /// SIGINT -> 60s -> SIGINT -> 30s -> SIGTERM -> 5s -> SIGKILL without touching external jobs.
    EmergencyNinfer {
        #[serde(default)]
        reason: Option<String>,
    },
    /// Host socket only: register or update a reboot-durable consumer notification subscription
    /// for idle external GPUs matching optional provider/class/VRAM filters.
    IdleNotifyAdd {
        thread_id: String,
        #[serde(default)]
        providers: Vec<String>,
        #[serde(default)]
        gpu_classes: Vec<String>,
        #[serde(default)]
        min_vram_bytes: Option<u64>,
        #[serde(default)]
        min_idle_secs: Option<u64>,
        #[serde(default)]
        cooldown_secs: Option<u64>,
        #[serde(default)]
        message: Option<String>,
    },
    /// Host socket only: list reboot-durable idle-GPU consumer notification subscriptions.
    IdleNotifyList {
        #[serde(default)]
        thread_id: Option<String>,
    },
    /// Host socket only: remove one or more reboot-durable idle-GPU consumer notification
    /// subscriptions by ID, thread ID, or all for the caller's side.
    IdleNotifyRemove {
        #[serde(default)]
        sub_id: Option<u64>,
        #[serde(default)]
        thread_id: Option<String>,
        #[serde(default)]
        all: bool,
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
    /// The child process saved a restart checkpoint to disk and reported its manifest.
    Checkpoint(CheckpointReport),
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
    /// Host restart preparation: notify the child to save a checkpoint to disk and exit cleanly.
    PrepareRestart {
        reason: String,
        deadline: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_dir: Option<String>,
    },
    /// Queued job was durably persisted to disk for restart; exit cleanly without running.
    RestartSuspended {
        work_id: String,
    },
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// See `JobSpec::notify_on_complete`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub notify_on_complete: bool,
    /// See `JobSpec::notify_message`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify_message: Option<String>,
    /// See `JobSpec::work_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_id: Option<String>,
    /// Optional command to re-run this job via `gpu-run resume` if `prepare-restart` suspends it
    /// while queued or if it exits `RESTART_EXIT` (77) while running.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resume_cmd: Vec<String>,
    /// Working directory for `resume_cmd` when saved to durable `pending_work.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// True when `resume_cmd` acquires its own `gpu_queue.Lease` / `PlaceWaiter` and must be
    /// spawned directly by `gpu-run resume` without an outer `gpu-run submit` runner wrapper.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_leased: bool,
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
    PreparationWait {
        client_id: String,
        reason: String,
        #[serde(default)]
        parked: bool,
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
    PreparationWaitAck {
        client_id: String,
    },
    Error {
        client_id: String,
        error: String,
    },
    Prepare {
        client_id: String,
        job_id: u64,
        handle: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<GpuAssignment>,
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
    /// Viewer's saved/deferred/checkpointed work items (`ListPendingWork` / `DeferWork`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_work: Option<Vec<PendingWorkView>>,
    /// One claimed `PendingWork` item (`ClaimPendingWork` / `WatchPendingWork` push event).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_work: Option<PendingWorkView>,
    /// Active restart-drain snapshot (`PrepareRestart` / `CancelRestart`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_drain: Option<RestartDrainView>,
    /// Registered direct T3 completion watch (`WatchNotify`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify_watch: Option<NotifyWatchView>,
    /// Registered or updated idle-GPU consumer notification subscription (`IdleNotifyAdd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_notify_sub: Option<IdleNotifySubView>,
    /// Listed idle-GPU consumer notification subscriptions (`IdleNotifyList`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_notify_subs: Option<Vec<IdleNotifySubView>>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_model: Option<String>,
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
    /// True when this job is OpSec-cleared (allowed to run on untrusted external GPUs).
    pub fn is_opsec(&self) -> bool {
        self.execution_target
            .as_ref()
            .is_some_and(ExecutionTarget::effective_opsec)
    }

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
    /// Canonical remote machine display ID where a queued place is currently preparing or ready
    /// (matching the remote GPU panel's `MACHINE` column); None once admitted, terminal, or local.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_machine: Option<String>,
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
    /// Max PCIe link generation reported by NVML (e.g. `5` for PCIe Gen 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_gen: Option<u32>,
    /// Max PCIe link width reported by NVML (e.g. `16` for x16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_lanes: Option<u32>,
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
    /// Active restart-drain state when `gpu-run prepare-restart` is in progress or ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_drain: Option<RestartDrainView>,
    /// Viewer's own disk-backed pending/deferred/checkpointed work items.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_work: Vec<PendingWorkView>,
    /// Short display alias of the local host machine (e.g. `"papa"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_machine_alias: Option<String>,
    /// Live and historical GPU rental accounting snapshot for host viewers (`GPUs` tab / `gpu-run gpus`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rentals: Option<crate::switch::rentals::RentalsSnapshot>,
    /// Live and historical cloud disk/volume accounting snapshot for host viewers (`Disks` tab / `gpu-run disks`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disks: Option<crate::switch::disks::DisksSnapshot>,
}

// ---- gpu-switch <-> gpu-arbiter ----

/// Capability flags exposed on each model in `GET /v1/models`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelCapabilities {
    #[serde(default)]
    pub thinking: bool,
    #[serde(default)]
    pub tool_search: bool,
    #[serde(default)]
    pub vision: bool,
}

/// Per-model serving state exposed on `GET /v1/models` and `GET /v1/models?watch=true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocalModelServingState {
    Serving,
    Queued,
    Inactive,
}

/// Live local serving detail attached to each model in `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelServingDetail {
    pub phase: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<usize>,
    pub in_flight_requests: usize,
    pub held_requests: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_start_at: Option<String>,
}

/// One model entry in the provider-owned `GET /v1/models` catalog response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelCatalogEntry {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub object: String,
    pub display_name: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    pub api_formats: Vec<String>,
    pub capabilities: LocalModelCapabilities,
    pub serving_state: LocalModelServingState,
    pub serving_detail: LocalModelServingDetail,
}

/// Per-model request demand pushed from `gpu-arbiter` to `gpu-switch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArbiterModelDemand {
    pub model: String,
    pub held_requests: usize,
    pub in_flight_requests: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oldest_wait_unix: Option<f64>,
}

/// Daemon -> arbiter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ArbiterCmd {
    Start {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        profile: Option<String>,
        host_context_mib: Option<u64>,
    },
    Stop {
        drain_timeout_secs: Option<f64>,
    },
    /// Live queue/serving status snapshot pushed from `gpu-switch` whenever NInfer state changes.
    Status {
        serve_wanted: bool,
        on_demand: bool,
        phase: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        queued_model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        queue_position: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        estimated_start_at: Option<f64>,
    },
}

/// Arbiter -> daemon. Pids are in the arbiter's namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ArbiterEvent {
    Starting {
        pid: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    Serving {
        pid: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    Draining,
    Stopped {
        pid: Option<u32>,
    },
    /// Start failed, or NInfer exited by itself. NInfer is not running.
    Failed {
        error: String,
    },
    /// Provider-owned model catalog announced by `gpu-arbiter` on attach.
    Catalog {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_model: Option<String>,
        #[serde(default)]
        models: Vec<String>,
    },
    /// Live per-model request demand pushed by `gpu-arbiter` whenever held/in-flight counts change.
    Demand {
        #[serde(default)]
        models: Vec<ArbiterModelDemand>,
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
    /// When external lookahead wakes the place, `target` carries the matching external GPU's
    /// `GpuAssignment` (including `endpoint`) so the client can pre-stage into remote host RAM.
    Prepare {
        prepare: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<GpuAssignment>,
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
    #[serde(rename = "no_util_budget_25")]
    NoUtilBudget25,
    #[serde(rename = "no_util_budget_50")]
    NoUtilBudget50,
    #[serde(rename = "no_util_budget_100")]
    NoUtilBudget100,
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
            AlertKind::NoUtilBudget25 => "no_util_budget_25",
            AlertKind::NoUtilBudget50 => "no_util_budget_50",
            AlertKind::NoUtilBudget100 => "no_util_budget_100",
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

/// Exit code returned by a process that saved its state cleanly for a host restart.
pub const RESTART_EXIT: i32 = 77;

/// Why `gpu-switch` asked an active lease client to shut down or yield.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutdownKind {
    #[default]
    Yield,
    Cancel,
    Limit,
    /// Host restart preparation: save state to disk, call `ReportCheckpoint`, and exit cleanly.
    Restart,
}

impl ShutdownKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yield => "yield",
            Self::Cancel => "cancel",
            Self::Limit => "limit",
            Self::Restart => "restart",
        }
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
    #[serde(default)]
    pub kind: ShutdownKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<String>,
}

/// Origin of a disk-backed `PendingWork` entry in `state_dir/pending_work.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingWorkOrigin {
    Deferred,
    RestartSuspended,
}

impl PendingWorkOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deferred => "deferred",
            Self::RestartSuspended => "restart_suspended",
        }
    }
}

/// Lifecycle state of a disk-backed `PendingWork` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingWorkStatus {
    Saved,
    ReadyToLaunch,
    Running,
}

impl PendingWorkStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Saved => "saved",
            Self::ReadyToLaunch => "ready",
            Self::Running => "running",
        }
    }
}

/// Payload for `Request::DeferWork`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeferWorkRequest {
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
    /// When true, `gpu-run resume` spawns `cmd` directly detached instead of wrapping it in
    /// `gpu-run submit`, avoiding self-deadlock for scripts that acquire their own `gpu_queue.Lease`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_leased: bool,
}

/// Payload for `Request::ReportCheckpoint` / `RunnerReport::Checkpoint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointReport {
    /// Optional lease identity when reporting over an independent authenticated owner connection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<Resume>,
    pub checkpoint_path: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resume_cmd: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_meta: Option<serde_json::Value>,
    /// When true, `gpu-run resume` spawns `resume_cmd` directly detached instead of wrapping it in
    /// `gpu-run submit`, avoiding self-deadlock for scripts that acquire their own `gpu_queue.Lease`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_leased: bool,
}

/// Viewer-facing representation of one disk-backed pending/deferred/checkpointed work item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingWorkView {
    pub work_id: String,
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
    pub saved_at: f64,
    pub updated_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_leased: bool,
}

/// Live status of an active `gpu-run prepare-restart` drain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestartDrainView {
    pub active: bool,
    pub ready: bool,
    pub reason: String,
    pub requested_at: f64,
    pub deadline: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<String>,
    pub active_jobs_remaining: usize,
    pub checkpointed_jobs: usize,
    pub saved_queued_jobs: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_handles: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checkpointed_work_ids: Vec<String>,
}

/// Viewer-facing representation of a registered direct T3 completion watch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotifyWatchView {
    pub sub_id: u64,
    pub thread_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub job_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    pub fail_fast: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub created_at: f64,
}

/// Viewer-facing representation of a reboot-durable idle-GPU consumer notification subscription.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdleNotifySubView {
    pub sub_id: u64,
    pub thread_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub providers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_classes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_vram_bytes: Option<u64>,
    pub min_idle_secs: u64,
    pub cooldown_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub created_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_notified_at: Option<f64>,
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
        let prepare = serde_json::to_value(ClientMsg::Prepare {
            prepare: true,
            target: None,
        })
        .unwrap();
        assert_eq!(prepare, serde_json::json!({"prepare": true}));
        assert!(matches!(
            serde_json::from_value(prepare).unwrap(),
            ClientMsg::Prepare {
                prepare: true,
                target: None
            }
        ));
        let ext_target = GpuAssignment {
            gpu_id: "vast-42:0".into(),
            location: GpuLocation::External,
            provider: Some("vast".into()),
            instance_id: Some("inst-42".into()),
            device_ordinal: Some(0),
            endpoint: Some(serde_json::json!({"host": "10.0.0.42", "port": 22000})),
        };
        let prepare_ext = serde_json::to_value(ClientMsg::Prepare {
            prepare: true,
            target: Some(ext_target.clone()),
        })
        .unwrap();
        assert_eq!(prepare_ext["prepare"], true);
        assert_eq!(prepare_ext["target"]["gpu_id"], "vast-42:0");
        assert_eq!(prepare_ext["target"]["location"], "external");
        assert_eq!(prepare_ext["target"]["endpoint"]["port"], 22000);
        match serde_json::from_value::<ClientMsg>(prepare_ext).unwrap() {
            ClientMsg::Prepare {
                prepare: true,
                target: Some(t),
            } => assert_eq!(t, ext_target),
            other => panic!("unexpected prepare decode: {other:?}"),
        }
        let mux_local = serde_json::to_value(PlaceMuxEvent::Prepare {
            client_id: "c1".into(),
            job_id: 7,
            handle: "s7".into(),
            target: None,
        })
        .unwrap();
        assert!(mux_local.get("target").is_none());
        let mux_ext = serde_json::to_value(PlaceMuxEvent::Prepare {
            client_id: "c2".into(),
            job_id: 8,
            handle: "s8".into(),
            target: Some(ext_target.clone()),
        })
        .unwrap();
        assert_eq!(mux_ext["target"]["gpu_id"], "vast-42:0");
        match serde_json::from_value::<PlaceMuxEvent>(mux_ext).unwrap() {
            PlaceMuxEvent::Prepare {
                client_id,
                job_id,
                handle,
                target,
            } => {
                assert_eq!((client_id.as_str(), job_id, handle.as_str()), ("c2", 8, "s8"));
                assert_eq!(target, Some(ext_target));
            }
            other => panic!("unexpected mux prepare decode: {other:?}"),
        }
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

    #[test]
    fn no_util_budget_alert_kinds_use_exact_snake_case_strings() {
        for (kind, wire) in [
            (AlertKind::NoUtilBudget25, "no_util_budget_25"),
            (AlertKind::NoUtilBudget50, "no_util_budget_50"),
            (AlertKind::NoUtilBudget100, "no_util_budget_100"),
        ] {
            assert_eq!(kind.as_str(), wire);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{wire}\""));
            let roundtrip: AlertKind = serde_json::from_str(&json).unwrap();
            assert_eq!(roundtrip, kind);
        }
    }

    #[test]
    fn place_mux_preparation_wait_roundtrips_and_defaults_parked_false() {
        let cmd = PlaceMuxCmd::PreparationWait {
            client_id: "p1".into(),
            reason: "waiting for host memory: 12 GiB".into(),
            parked: true,
        };
        let encoded = serde_json::to_value(&cmd).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "op": "preparation_wait",
                "client_id": "p1",
                "reason": "waiting for host memory: 12 GiB",
                "parked": true,
            })
        );
        match serde_json::from_value::<PlaceMuxCmd>(encoded).unwrap() {
            PlaceMuxCmd::PreparationWait {
                client_id,
                reason,
                parked,
            } => {
                assert_eq!(client_id, "p1");
                assert_eq!(reason, "waiting for host memory: 12 GiB");
                assert!(parked);
            }
            other => panic!("unexpected PlaceMuxCmd decode: {other:?}"),
        }

        let without_parked = serde_json::json!({
            "op": "preparation_wait",
            "client_id": "p2",
            "reason": "",
        });
        match serde_json::from_value::<PlaceMuxCmd>(without_parked).unwrap() {
            PlaceMuxCmd::PreparationWait {
                client_id,
                reason,
                parked,
            } => {
                assert_eq!(client_id, "p2");
                assert_eq!(reason, "");
                assert!(!parked);
            }
            other => panic!("unexpected default-parked PlaceMuxCmd decode: {other:?}"),
        }

        let ack = PlaceMuxEvent::PreparationWaitAck {
            client_id: "p1".into(),
        };
        let ack_encoded = serde_json::to_value(&ack).unwrap();
        assert_eq!(
            ack_encoded,
            serde_json::json!({
                "event": "preparation_wait_ack",
                "client_id": "p1",
            })
        );
        match serde_json::from_value::<PlaceMuxEvent>(ack_encoded).unwrap() {
            PlaceMuxEvent::PreparationWaitAck { client_id } => assert_eq!(client_id, "p1"),
            other => panic!("unexpected PlaceMuxEvent decode: {other:?}"),
        }
    }

    #[test]
    fn idle_notify_requests_views_and_replies_round_trip() {
        let add = Request::IdleNotifyAdd {
            thread_id: "T3-00000000-0000-4000-8000-000000000001".into(),
            providers: vec!["colab".into(), "vast".into()],
            gpu_classes: vec!["rtx_pro_6000".into()],
            min_vram_bytes: Some(48u64 << 30),
            min_idle_secs: Some(180),
            cooldown_secs: Some(1800),
            message: Some("backfill batch".into()),
        };
        let add_val = serde_json::to_value(&add).unwrap();
        assert_eq!(add_val["op"], "idle_notify_add");
        match serde_json::from_value::<Request>(add_val).unwrap() {
            Request::IdleNotifyAdd {
                thread_id,
                providers,
                gpu_classes,
                min_vram_bytes,
                min_idle_secs,
                cooldown_secs,
                message,
            } => {
                assert_eq!(thread_id, "T3-00000000-0000-4000-8000-000000000001");
                assert_eq!(providers, vec!["colab", "vast"]);
                assert_eq!(gpu_classes, vec!["rtx_pro_6000"]);
                assert_eq!(min_vram_bytes, Some(48u64 << 30));
                assert_eq!(min_idle_secs, Some(180));
                assert_eq!(cooldown_secs, Some(1800));
                assert_eq!(message.as_deref(), Some("backfill batch"));
            }
            other => panic!("unexpected decode: {other:?}"),
        }

        // Minimal IdleNotifyAdd defaults optional fields.
        let minimal_add: Request = serde_json::from_value(serde_json::json!({
            "op": "idle_notify_add",
            "thread_id": "T3-abc"
        }))
        .unwrap();
        assert!(matches!(
            minimal_add,
            Request::IdleNotifyAdd {
                ref thread_id,
                ref providers,
                ref gpu_classes,
                min_vram_bytes: None,
                min_idle_secs: None,
                cooldown_secs: None,
                message: None,
            } if thread_id == "T3-abc" && providers.is_empty() && gpu_classes.is_empty()
        ));

        let list = Request::IdleNotifyList {
            thread_id: Some("T3-abc".into()),
        };
        let list_val = serde_json::to_value(&list).unwrap();
        assert_eq!(list_val["op"], "idle_notify_list");
        assert!(matches!(
            serde_json::from_value::<Request>(list_val).unwrap(),
            Request::IdleNotifyList { thread_id: Some(ref t) } if t == "T3-abc"
        ));
        let list_empty: Request =
            serde_json::from_value(serde_json::json!({"op": "idle_notify_list"})).unwrap();
        assert!(matches!(
            list_empty,
            Request::IdleNotifyList { thread_id: None }
        ));

        let rm = Request::IdleNotifyRemove {
            sub_id: Some(7),
            thread_id: None,
            all: false,
        };
        let rm_val = serde_json::to_value(&rm).unwrap();
        assert_eq!(rm_val["op"], "idle_notify_remove");
        assert!(matches!(
            serde_json::from_value::<Request>(rm_val).unwrap(),
            Request::IdleNotifyRemove {
                sub_id: Some(7),
                thread_id: None,
                all: false,
            }
        ));

        let sub = IdleNotifySubView {
            sub_id: 3,
            thread_id: "00000000-0000-4000-8000-000000000001".into(),
            providers: vec!["colab".into()],
            gpu_classes: Vec::new(),
            min_vram_bytes: Some(48u64 << 30),
            min_idle_secs: 180,
            cooldown_secs: 1800,
            message: None,
            created_at: 1_700_000_000.0,
            last_notified_at: Some(1_700_000_500.0),
        };
        let sub_val = serde_json::to_value(&sub).unwrap();
        assert!(sub_val.get("gpu_classes").is_none());
        assert!(sub_val.get("message").is_none());
        assert_eq!(sub_val["last_notified_at"], 1_700_000_500.0);
        let dec_sub: IdleNotifySubView = serde_json::from_value(sub_val).unwrap();
        assert_eq!(dec_sub, sub);

        let reply = Reply {
            ok: true,
            idle_notify_sub: Some(sub.clone()),
            idle_notify_subs: Some(vec![sub.clone()]),
            ..Reply::default()
        };
        let rep_val = serde_json::to_value(&reply).unwrap();
        let dec_rep: Reply = serde_json::from_value(rep_val).unwrap();
        assert_eq!(dec_rep.idle_notify_sub, Some(sub.clone()));
        assert_eq!(dec_rep.idle_notify_subs, Some(vec![sub]));

        let ok_val = serde_json::to_value(Reply::ok()).unwrap();
        assert!(ok_val.get("idle_notify_sub").is_none());
        assert!(ok_val.get("idle_notify_subs").is_none());
    }
}
