use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Listen {
    /// `host`, `container` or `arbiter`.
    pub name: String,
    /// Bound when no `LISTEN_FDNAMES` fd of that name was passed.
    #[serde(default)]
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchConfig {
    pub listen: Vec<Listen>,
    /// Optional short human-friendly display alias for the local machine (e.g. `"papa"`).
    /// Defaults to the short hostname prefix when omitted.
    #[serde(default)]
    pub machine_name: Option<String>,
    /// The NVIDIA driver's NVML library (`libnvidia-ml.so.1`); none reads no GPU telemetry.
    #[serde(default)]
    pub nvml: Option<PathBuf>,
    #[serde(default = "d_linger")]
    pub linger_secs: f64,
    /// Automatically queue and start NInfer when `gpu-arbiter` reports held requests for a
    /// configured local model even while `serve_wanted` is `false`, and release the GPU again
    /// once idle (or immediately when queued local GPU jobs are waiting and no requests remain).
    #[serde(default)]
    pub on_demand_serving: bool,
    /// Seconds an on-demand NInfer instance (`!serve_wanted`) remains loaded with zero held and
    /// zero in-flight requests before releasing the GPU (default 60s).
    #[serde(default = "d_on_demand_idle")]
    pub on_demand_idle_secs: f64,
    /// Minimum dwell time (seconds) before switching away from a busy serving model when another
    /// configured model has held requests (default 15s). Switches immediately when the active
    /// model has no in-flight or held requests.
    #[serde(default = "d_model_switch_min_dwell")]
    pub model_switch_min_dwell_secs: f64,
    #[serde(default = "d_poll")]
    pub gpu_poll_interval_secs: f64,
    /// Card poll interval while no job is active/queued, NInfer is steady, and no live viewer or card watcher is
    /// connected.
    #[serde(default = "d_idle_poll")]
    pub gpu_idle_poll_interval_secs: f64,
    /// Card samples while an admission waits on one: at most this often.
    #[serde(default = "d_wanted_poll")]
    pub gpu_wanted_poll_interval_secs: f64,
    /// While the card is lost: re-open NVML at most this often, counted from the last failure's return.
    #[serde(default = "d_reopen")]
    pub gpu_reopen_interval_secs: f64,
    /// A read outstanding longer than this makes the card unanswered, never lost: admission waits.
    #[serde(default = "d_read_deadline")]
    pub gpu_read_deadline_secs: f64,
    #[serde(default = "d_grace")]
    pub job_kill_grace_secs: f64,
    #[serde(default)]
    pub profiles: Vec<String>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub host_context_mib: Option<u64>,
    #[serde(default)]
    pub drain_timeout_secs: Option<f64>,
    #[serde(default = "d_backoff_initial")]
    pub restart_backoff_initial_secs: f64,
    #[serde(default = "d_backoff_max")]
    pub restart_backoff_max_secs: f64,
    /// Startup rule: every GPU grant must allocate VRAM within this long.
    #[serde(default = "d_startup")]
    pub startup_idle_secs: f64,
    /// Idle rule: no compute this long after sustained compute breaks the GPU usage contract.
    #[serde(default = "d_idle")]
    pub idle_secs: f64,
    /// SIGINT (kill) -> SIGTERM.
    #[serde(default = "d_int_term")]
    pub sigint_to_sigterm_secs: f64,
    /// SIGTERM -> SIGKILL (all escalations).
    #[serde(default = "d_term_kill")]
    pub sigterm_to_sigkill_secs: f64,
    /// ML_GPU_COOP_MIN_HOLD: a cooperative job yields only after this long.
    #[serde(default = "d_coop")]
    pub coop_min_hold_secs: f64,
    /// The longest turn a cooperative job may ask for (`JobSpec::turn_secs`).
    #[serde(default = "d_coop_max_turn")]
    pub coop_max_turn_secs: f64,
    /// Weighted GPU time of a cooperative shared admission, including yield grace.
    #[serde(default = "d_shared_budget")]
    pub shared_budget_secs: f64,
    #[serde(default = "d_shared_turn")]
    pub shared_turn_secs: f64,
    #[serde(default = "d_shared_idle")]
    pub shared_idle_yield_secs: f64,
    /// How often finished jobs move to the history on disk (`switch::history`), at most.
    #[serde(default = "d_history_interval")]
    pub history_interval_secs: f64,
    /// The finished jobs memory keeps per side, those that finished last; the history keeps every one.
    #[serde(default = "d_finished_kept")]
    pub finished_kept: usize,
    /// Where the persistent state (`secret`, `prefs.json`, `history/`, `failures.jsonl`) lives; else `$STATE_DIRECTORY` (systemd).
    #[serde(default)]
    pub state_dir: Option<PathBuf>,
    /// Where same-boot ephemeral checkpoints (`state.json`) live (e.g. a tmpfs directory such as
    /// `/run/gpu-switch-state` with systemd `RuntimeDirectoryPreserve=yes`) so live queue updates do
    /// not write continuously to the SSD. When unset, `state.json` is kept in `state_dir` (or
    /// `$RUNTIME_DIRECTORY` if `state_dir` is also omitted from config).
    #[serde(default)]
    pub runtime_dir: Option<PathBuf>,
    /// After a restart, or a dropped arbiter link: how long a job's client,
    /// or the arbiter, has to come back.
    #[serde(default = "d_reattach")]
    pub reattach_grace_secs: f64,
    /// N: places are told while fewer than N counted entries stand ahead of them.
    #[serde(default = "d_places")]
    pub preparation_places: usize,
    /// K: and while fewer than K counted entries of their own share do, whatever other shares hold.
    #[serde(default = "d_places_per_share")]
    pub preparation_places_per_share: usize,
    /// Seconds of predicted shadow wait within which an untold normal place is told to prepare.
    #[serde(default = "d_lead_secs")]
    pub preparation_lead_secs: f64,
    /// Hard upper bound on simultaneously preparing/ready queued places when packing shared waves or
    /// pipelining fast GPU jobs. None resolves to `32.max(preparation_places)` (or 0 when both
    /// `preparation_places` and `preparation_places_per_share` are 0).
    #[serde(default)]
    pub preparation_max_jobs: Option<usize>,
    /// Throttle adaptive preparation concurrency down toward `preparation_places` when host
    /// `/proc/meminfo` `MemAvailable` is tight.
    #[serde(default = "d_memory_throttle")]
    pub preparation_memory_throttle: bool,
    /// Assumed host RAM (bytes) per counted place/job when `host_memory_bytes` is omitted.
    #[serde(default = "d_default_host_bytes")]
    pub preparation_default_host_bytes: u64,
    /// Hard ceiling (bytes) on total declared host RAM held across simultaneously told/ready queued places.
    /// None defaults to `min(24 GiB, 30% of MemTotal)` on Linux when wave mode and memory throttling are active.
    #[serde(default)]
    pub preparation_max_host_bytes: Option<u64>,
    /// Minimum free host RAM (bytes) preserved after subtracting preparing-only (not yet Ready) places from
    /// `/proc/meminfo` `MemAvailable`. None defaults to `min(16 GiB, 25% of MemTotal)` when active.
    #[serde(default)]
    pub preparation_host_reserve_bytes: Option<u64>,
    /// Seconds a told, unready, unparked place may continuously block runnable ready jobs before being
    /// auto-parked (`stalled = true`) without cancellation; 0.0 disables auto-parking.
    #[serde(default = "d_stall_secs")]
    pub preparation_stall_secs: f64,
    /// Base number of queued places prepared ahead per active external GPU slot (default 8).
    /// Scales up with reported remote free host RAM up to `external_preparation_max_places_per_gpu`,
    /// and clamps down if remote host RAM is tight. Set to 0 to disable external lookahead.
    #[serde(default = "d_external_places_per_gpu")]
    pub external_preparation_places_per_gpu: usize,
    /// Hard upper bound on simultaneously prepared/ready queued places per external GPU slot when
    /// scaling up from abundant remote host RAM. None resolves to `32.max(external_preparation_places_per_gpu)`.
    #[serde(default)]
    pub external_preparation_max_places_per_gpu: Option<usize>,
    /// Estimated remote host RAM (bytes) per pre-staged external job used to scale external lookahead
    /// depth from reported remote free host RAM (default 4 GiB).
    #[serde(default = "d_external_remote_bytes_per_job")]
    pub external_preparation_remote_bytes_per_job: u64,
    /// Minimum remote free host RAM (bytes) preserved before clamping external lookahead down,
    /// capped at 25% of reported remote host RAM (default 16 GiB).
    #[serde(default = "d_external_remote_ram_reserve_bytes")]
    pub external_preparation_remote_ram_reserve_bytes: u64,
    /// Assumed local host RAM (bytes) while preparing an external-targeted place whose
    /// `host_memory_bytes` is omitted (default 256 MiB, since payloads pre-stage onto remote host RAM).
    #[serde(default = "d_external_local_bytes_per_job")]
    pub external_preparation_local_bytes_per_job: u64,
    /// Default continuous GPU emptiness required before an `--idle-only` job is told to prepare or admitted.
    #[serde(default = "d_idle_only_dwell")]
    pub idle_only_dwell_secs: f64,
    /// Enforce `--agent` and structured job identity rules for jobs started inside agent scopes or systemd
    /// service units. Defaults to `false` unless enabled in service configuration so standalone / test daemons
    /// remain ergonomic.
    #[serde(default)]
    pub require_agent_identity: bool,
    /// Optional base URL of the local T3 Code server (e.g. `http://127.0.0.1:3773`) used to look up agent
    /// titles (`threads:read-title`) and steer agents on alerts/violations (`threads:notify`).
    #[serde(default)]
    pub t3_url: Option<String>,
    /// Optional path to a file containing the scoped T3 bearer token (`threads:notify` + `threads:read-title`).
    #[serde(default)]
    pub t3_token_file: Option<PathBuf>,
    /// Cluster alert rate-limit window in seconds (default 1800 = 30 minutes).
    #[serde(default = "d_cluster_alert_cooldown")]
    pub cluster_alert_cooldown_secs: f64,
    /// Grace window (seconds) before an unmanaged NVML compute process is attributed and steered.
    #[serde(default = "d_foreign_gpu_grace")]
    pub foreign_gpu_grace_secs: f64,
    /// Minimum interval (seconds) between foreign-GPU steering alerts for the same PID or T3 thread.
    #[serde(default = "d_foreign_gpu_cooldown")]
    pub foreign_gpu_alert_cooldown_secs: f64,
    /// Re-escalation interval (seconds) while a leased job stays `<5%` util past `IdleCompute30` or orphaned.
    #[serde(default = "d_stuck_job_renotify")]
    pub stuck_job_renotify_secs: f64,
    /// Continuous spin duration (seconds) at `>=95%` SM, `<=1%` DRAM, and `< infinite_spin_power_watts` before alerting.
    #[serde(default = "d_infinite_spin_secs")]
    pub infinite_spin_secs: f64,
    /// Mean power ceiling (watts) for the 90s infinite-spin GPU hang detector.
    #[serde(default = "d_infinite_spin_power_watts")]
    pub infinite_spin_power_watts: f64,
    /// Re-alert interval (seconds) for an ongoing infinite-spin GPU hang (never suppressed by cluster cooldown).
    #[serde(default = "d_infinite_spin_renotify")]
    pub infinite_spin_renotify_secs: f64,
    /// Optional operator / coordination T3 thread (raw UUID or `T3-<uuid>`) notified once per boot/incarnation
    /// when `gpu-switch` transitions into `GPU LOST`. Set to `null` or `""` to disable.
    #[serde(default = "d_gpu_lost_notify_thread")]
    pub gpu_lost_notify_thread: Option<String>,
    /// Maximum seconds to wait after a local GPU job departs while card-wide unattributed VRAM
    /// (e.g. CUDA VMM `cuMemCreate` handles surviving `cuDevicePrimaryCtxReset_v2` until process exit)
    /// drains back to baseline before admitting exclusive/high-VRAM work; `0.0` disables the wait.
    #[serde(default = "d_departing_vram_drain_timeout")]
    pub departing_vram_drain_timeout_secs: f64,
    /// Maximum seconds to keep waiting for unattributed VRAM drain after all tracked departed PIDs
    /// have already exited (covers asynchronous kernel RM page reclamation without wedging on static
    /// ambient VRAM). Clamped to `departing_vram_drain_timeout_secs`.
    #[serde(default = "d_departing_vram_post_exit_timeout")]
    pub departing_vram_post_exit_timeout_secs: f64,
    /// Headroom (bytes) above the ambient unattributed VRAM baseline below which card VRAM is
    /// considered drained after a local departure (default 512 MiB).
    #[serde(default = "d_departing_vram_slack_bytes")]
    pub departing_vram_slack_bytes: u64,
    /// Interval (seconds) between full `/proc` scans for the Heuristic 5 `NI <= 0` off-GPU host CPU
    /// starvation watchman; `0.0` disables Heuristic 5 (default 5.0).
    #[serde(default = "d_host_cpu_scan_interval")]
    pub host_cpu_scan_interval_secs: f64,
    /// Sustained per-T3-thread `NI <= 0` off-GPU CPU% threshold while a local GPU job is active (default 200%).
    #[serde(default = "d_host_cpu_gpu_busy_pct")]
    pub host_cpu_gpu_busy_pct: f64,
    /// Continuous duration (seconds) at `>= host_cpu_gpu_busy_pct` while a local GPU job is active before steering (default 25s).
    #[serde(default = "d_host_cpu_gpu_busy_secs")]
    pub host_cpu_gpu_busy_secs: f64,
    /// Sustained per-T3-thread `NI <= 0` off-GPU CPU% threshold anytime, even without an active GPU job (default 400%).
    #[serde(default = "d_host_cpu_anytime_pct")]
    pub host_cpu_anytime_pct: f64,
    /// Continuous duration (seconds) at `>= host_cpu_anytime_pct` anytime before steering (default 30s).
    #[serde(default = "d_host_cpu_anytime_secs")]
    pub host_cpu_anytime_secs: f64,
    /// Minimum interval (seconds) between Heuristic 5 CPU-starvation alerts for the same T3 thread (default 300s).
    #[serde(default = "d_host_cpu_alert_cooldown")]
    pub host_cpu_alert_cooldown_secs: f64,
    /// Minimum telemetry duration (seconds) before automatic host-evaluated low-utilization /
    /// low-power alerts fire on exclusive external/remote GPU jobs; `0.0` disables them (default 90s).
    #[serde(default = "d_external_low_util_min_secs")]
    pub external_low_util_min_secs: f64,
    /// Mean GPU SM utilization floor (%) for automatic exclusive external GPU low-utilization alerts (default 50%).
    #[serde(default = "d_external_low_util_percent")]
    pub external_low_util_percent: f64,
    /// Mean power draw floor as a fraction of reported GPU power limit for automatic exclusive
    /// external GPU low-power alerts (default 0.55, e.g. 330 W on a 600 W GPU).
    #[serde(default = "d_external_low_power_fraction")]
    pub external_low_power_fraction: f64,
    /// Fallback mean power floor (watts) for automatic exclusive external GPU low-power alerts
    /// when the remote provider does not report `power_limit_watts` (default 250 W).
    #[serde(default = "d_external_low_power_fallback_watts")]
    pub external_low_power_fallback_watts: f64,
}

fn d_linger() -> f64 {
    60.0
}
fn d_on_demand_idle() -> f64 {
    60.0
}
fn d_model_switch_min_dwell() -> f64 {
    15.0
}
fn d_poll() -> f64 {
    0.25
}
fn d_idle_poll() -> f64 {
    1.0
}
fn d_wanted_poll() -> f64 {
    0.05
}
fn d_reopen() -> f64 {
    10.0
}
fn d_read_deadline() -> f64 {
    2.0
}
fn d_grace() -> f64 {
    10.0
}
fn d_backoff_initial() -> f64 {
    2.0
}
fn d_backoff_max() -> f64 {
    60.0
}
fn d_startup() -> f64 {
    1.0
}
fn d_idle() -> f64 {
    90.0
}
fn d_int_term() -> f64 {
    60.0
}
fn d_term_kill() -> f64 {
    10.0
}
fn d_coop() -> f64 {
    180.0
}
fn d_coop_max_turn() -> f64 {
    3600.0
}
fn d_shared_budget() -> f64 {
    600.0
}
fn d_shared_turn() -> f64 {
    300.0
}
fn d_shared_idle() -> f64 {
    60.0
}
fn d_history_interval() -> f64 {
    10.0
}
fn d_finished_kept() -> usize {
    200
}
fn d_reattach() -> f64 {
    60.0
}
fn d_places() -> usize {
    4
}
fn d_places_per_share() -> usize {
    0
}
fn d_lead_secs() -> f64 {
    45.0
}
fn d_memory_throttle() -> bool {
    true
}
fn d_default_host_bytes() -> u64 {
    2 * (1 << 30)
}
fn d_stall_secs() -> f64 {
    60.0
}
fn d_external_places_per_gpu() -> usize {
    8
}
fn d_external_remote_bytes_per_job() -> u64 {
    4 * (1 << 30)
}
fn d_external_remote_ram_reserve_bytes() -> u64 {
    16 * (1 << 30)
}
fn d_external_local_bytes_per_job() -> u64 {
    256 * (1 << 20)
}
fn d_idle_only_dwell() -> f64 {
    10.0
}
fn d_cluster_alert_cooldown() -> f64 {
    1800.0
}
fn d_foreign_gpu_grace() -> f64 {
    5.0
}
fn d_foreign_gpu_cooldown() -> f64 {
    300.0
}
fn d_stuck_job_renotify() -> f64 {
    300.0
}
fn d_infinite_spin_secs() -> f64 {
    90.0
}
fn d_infinite_spin_power_watts() -> f64 {
    220.0
}
fn d_infinite_spin_renotify() -> f64 {
    300.0
}
fn d_gpu_lost_notify_thread() -> Option<String> {
    Some("T3-a18df683-e78a-48b3-b62a-a97fe505c7b9".to_string())
}
fn d_departing_vram_drain_timeout() -> f64 {
    15.0
}
fn d_departing_vram_post_exit_timeout() -> f64 {
    2.0
}
fn d_departing_vram_slack_bytes() -> u64 {
    512 << 20
}
fn d_host_cpu_scan_interval() -> f64 {
    5.0
}
fn d_host_cpu_gpu_busy_pct() -> f64 {
    200.0
}
fn d_host_cpu_gpu_busy_secs() -> f64 {
    25.0
}
fn d_host_cpu_anytime_pct() -> f64 {
    400.0
}
fn d_host_cpu_anytime_secs() -> f64 {
    30.0
}
fn d_host_cpu_alert_cooldown() -> f64 {
    300.0
}
fn d_external_low_util_min_secs() -> f64 {
    90.0
}
fn d_external_low_util_percent() -> f64 {
    50.0
}
fn d_external_low_power_fraction() -> f64 {
    0.55
}
fn d_external_low_power_fallback_watts() -> f64 {
    250.0
}

pub fn secs(v: f64) -> Duration {
    Duration::from_secs_f64(v.max(0.0))
}

impl SwitchConfig {
    pub fn effective_preparation_max_jobs(&self) -> usize {
        if self.preparation_places == 0 && self.preparation_places_per_share == 0 {
            return 0;
        }
        if let Some(max_jobs) = self.preparation_max_jobs {
            return max_jobs;
        }
        // Respect configs that explicitly lower `preparation_places` below the default (4).
        if self.preparation_places < d_places() {
            return self.preparation_places;
        }
        self.preparation_places.max(32)
    }

    pub fn effective_external_preparation_max_places_per_gpu(&self) -> usize {
        if self.external_preparation_places_per_gpu == 0 {
            return 0;
        }
        self.external_preparation_max_places_per_gpu
            .unwrap_or_else(|| self.external_preparation_places_per_gpu.max(32))
    }

    pub fn load(path: &Path) -> Result<SwitchConfig, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        let c: SwitchConfig =
            serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", path.display()))?;
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<(), String> {
        for l in &self.listen {
            if !["host", "container", "arbiter"].contains(&l.name.as_str()) {
                return Err(format!(
                    "listen name {:?}: must be host, container or arbiter",
                    l.name
                ));
            }
        }
        if let Some(p) = &self.profile {
            if !self.profiles.contains(p) {
                return Err(format!("profile {p:?} is not in profiles"));
            }
        }
        let all = [
            ("linger_secs", self.linger_secs),
            ("on_demand_idle_secs", self.on_demand_idle_secs),
            (
                "model_switch_min_dwell_secs",
                self.model_switch_min_dwell_secs,
            ),
            ("gpu_poll_interval_secs", self.gpu_poll_interval_secs),
            (
                "gpu_wanted_poll_interval_secs",
                self.gpu_wanted_poll_interval_secs,
            ),
            ("job_kill_grace_secs", self.job_kill_grace_secs),
            (
                "restart_backoff_initial_secs",
                self.restart_backoff_initial_secs,
            ),
            ("restart_backoff_max_secs", self.restart_backoff_max_secs),
            ("startup_idle_secs", self.startup_idle_secs),
            ("idle_secs", self.idle_secs),
            ("sigint_to_sigterm_secs", self.sigint_to_sigterm_secs),
            ("sigterm_to_sigkill_secs", self.sigterm_to_sigkill_secs),
            ("coop_min_hold_secs", self.coop_min_hold_secs),
            ("coop_max_turn_secs", self.coop_max_turn_secs),
            ("shared_budget_secs", self.shared_budget_secs),
            ("shared_turn_secs", self.shared_turn_secs),
            ("shared_idle_yield_secs", self.shared_idle_yield_secs),
            ("reattach_grace_secs", self.reattach_grace_secs),
            ("drain_timeout_secs", self.drain_timeout_secs.unwrap_or(0.0)),
            ("preparation_lead_secs", self.preparation_lead_secs),
            ("preparation_stall_secs", self.preparation_stall_secs),
            ("idle_only_dwell_secs", self.idle_only_dwell_secs),
            ("cluster_alert_cooldown_secs", self.cluster_alert_cooldown_secs),
            ("foreign_gpu_grace_secs", self.foreign_gpu_grace_secs),
            (
                "foreign_gpu_alert_cooldown_secs",
                self.foreign_gpu_alert_cooldown_secs,
            ),
            ("stuck_job_renotify_secs", self.stuck_job_renotify_secs),
            ("infinite_spin_secs", self.infinite_spin_secs),
            ("infinite_spin_power_watts", self.infinite_spin_power_watts),
            ("infinite_spin_renotify_secs", self.infinite_spin_renotify_secs),
            (
                "departing_vram_drain_timeout_secs",
                self.departing_vram_drain_timeout_secs,
            ),
            (
                "departing_vram_post_exit_timeout_secs",
                self.departing_vram_post_exit_timeout_secs,
            ),
            ("host_cpu_scan_interval_secs", self.host_cpu_scan_interval_secs),
            ("host_cpu_gpu_busy_pct", self.host_cpu_gpu_busy_pct),
            ("host_cpu_gpu_busy_secs", self.host_cpu_gpu_busy_secs),
            ("host_cpu_anytime_pct", self.host_cpu_anytime_pct),
            ("host_cpu_anytime_secs", self.host_cpu_anytime_secs),
            ("host_cpu_alert_cooldown_secs", self.host_cpu_alert_cooldown_secs),
            ("external_low_util_min_secs", self.external_low_util_min_secs),
            ("external_low_util_percent", self.external_low_util_percent),
            ("external_low_power_fraction", self.external_low_power_fraction),
            (
                "external_low_power_fallback_watts",
                self.external_low_power_fallback_watts,
            ),
        ];
        for (name, v) in all {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be a non-negative number"));
            }
        }
        if self.external_low_util_percent > 100.0 {
            return Err("external_low_util_percent must be <= 100".into());
        }
        if self.external_low_power_fraction > 1.0 {
            return Err("external_low_power_fraction must be <= 1.0".into());
        }
        for (name, v) in [
            ("gpu_poll_interval_secs", self.gpu_poll_interval_secs),
            ("gpu_idle_poll_interval_secs", self.gpu_idle_poll_interval_secs),
            ("gpu_reopen_interval_secs", self.gpu_reopen_interval_secs),
            ("gpu_read_deadline_secs", self.gpu_read_deadline_secs),
            ("history_interval_secs", self.history_interval_secs),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be > 0"));
            }
        }
        if self.preparation_places_per_share > self.preparation_places {
            return Err("preparation_places_per_share must not exceed preparation_places".into());
        }
        if let Some(max_jobs) = self.preparation_max_jobs {
            if max_jobs < self.preparation_places {
                return Err("preparation_max_jobs must not be less than preparation_places".into());
            }
        }
        if let Some(max_ext) = self.external_preparation_max_places_per_gpu {
            if max_ext < self.external_preparation_places_per_gpu {
                return Err(
                    "external_preparation_max_places_per_gpu must not be less than external_preparation_places_per_gpu"
                        .into(),
                );
            }
        }
        if self.external_preparation_remote_bytes_per_job == 0 {
            return Err("external_preparation_remote_bytes_per_job must be > 0".into());
        }
        Ok(())
    }
}
