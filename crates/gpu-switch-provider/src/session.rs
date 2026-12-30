//! Single unified async `external_provider` Unix-socket client for `gpu-switch`
//! (`external_gpu_protocol: 2`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::unix::OwnedWriteHalf;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch, Mutex};

use crate::backend::{JobAssignedEvent, JobReleasedEvent, JobSignalEvent, ReleaseRentalEvent};
use crate::error::ProviderError;
use crate::protocol::{
    infer_gpu_class, normalize_gpu_class, Category, ClassDemand, ExecutionTarget, ExternalDiskInfo,
    ExternalGpuRegistration, ExternalGpuTelemetryUpdate, ExternalJobEvent,
    ExternalPluginStatusUpdate, ExternalPluginTabUpdate, ProviderCmd, ProviderEvent, QueueDemand,
    COLD_START_DEFAULT_SECS, EXTERNAL_GPU_PROTOCOL, OPSEC_RUNNER, QUEUED_JOB_HANDOVER_FLOOR_SECS,
};

const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(15);

/// Configuration for connecting one `external_provider` session to `gpu-switch`.
#[derive(Debug, Clone)]
pub struct ProviderSessionConfig {
    pub socket_path: PathBuf,
    pub provider: String,
    pub watch_runners: Vec<String>,
    pub watch_ui: bool,
    pub command_timeout: Duration,
    /// When true, client-side fail-closed validation rejects any `register_gpu` call with
    /// `trusted == true` or wildcard `allowed_runners: ["*"]` before touching the socket.
    pub enforce_untrusted_registrations: bool,
}

impl ProviderSessionConfig {
    pub fn new(socket_path: impl Into<PathBuf>, provider: impl Into<String>) -> Self {
        Self {
            socket_path: socket_path.into(),
            provider: provider.into(),
            watch_runners: Vec::new(),
            watch_ui: false,
            command_timeout: DEFAULT_COMMAND_TIMEOUT,
            enforce_untrusted_registrations: false,
        }
    }

    pub fn watch_runners(mut self, runners: Vec<String>) -> Self {
        self.watch_runners = runners;
        self
    }

    pub fn watch_opsec(mut self) -> Self {
        self.watch_runners = vec![OPSEC_RUNNER.into()];
        self
    }

    pub fn watch_ui(mut self, enabled: bool) -> Self {
        self.watch_ui = enabled;
        self
    }

    pub fn command_timeout(mut self, timeout: Duration) -> Self {
        self.command_timeout = timeout;
        self
    }

    pub fn enforce_untrusted_registrations(mut self, enforce: bool) -> Self {
        self.enforce_untrusted_registrations = enforce;
        self
    }
}

/// Push events emitted by [`ProviderSession`] on its background reader task.
#[derive(Debug, Clone, PartialEq)]
pub enum ProviderPushEvent {
    JobAssigned(JobAssignedEvent),
    JobReleased(JobReleasedEvent),
    JobSignal(JobSignalEvent),
    ReleaseRental(ReleaseRentalEvent),
    Demand(QueueDemand),
    UiWatchers { active: bool },
    Disconnected(String),
}

/// Receiving half for [`ProviderPushEvent`] items pushed by `gpu-switch`.
pub struct ProviderEventStream {
    rx: mpsc::UnboundedReceiver<ProviderPushEvent>,
}

impl ProviderEventStream {
    pub async fn recv(&mut self) -> Option<ProviderPushEvent> {
        self.rx.recv().await
    }

    pub fn try_recv(&mut self) -> Result<ProviderPushEvent, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}

#[derive(Debug, Clone)]
struct AckMsg {
    op: String,
    gpu_id: Option<String>,
    ok: bool,
    error: Option<String>,
}

/// Live Unix-socket `external_provider` session speaking `external_gpu_protocol: 2`.
pub struct ProviderSession {
    socket_path: PathBuf,
    provider: String,
    command_timeout: Duration,
    enforce_untrusted_registrations: bool,
    writer: Mutex<OwnedWriteHalf>,
    ack_rx: Mutex<mpsc::UnboundedReceiver<AckMsg>>,
    cmd_lock: Mutex<()>,
    alive: Arc<AtomicBool>,
    demand_watch: watch::Receiver<Option<QueueDemand>>,
    ui_watchers: watch::Receiver<bool>,
    reader_task: tokio::task::JoinHandle<()>,
}

impl ProviderSession {
    /// Connects to `gpu-switch`, completes the strict `external_gpu_protocol: 2` handshake, and
    /// spawns the background reader task demultiplexing acks and push events.
    pub async fn connect(
        config: ProviderSessionConfig,
    ) -> Result<(Self, ProviderEventStream), ProviderError> {
        let stream = UnixStream::connect(&config.socket_path).await?;
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        let handshake = json!({
            "op": "external_provider",
            "provider": config.provider,
            "watch_runners": config.watch_runners,
            "watch_ui": config.watch_ui,
        });
        let mut line = serde_json::to_string(&handshake)?;
        line.push('\n');
        write_half.write_all(line.as_bytes()).await?;
        write_half.flush().await?;

        let mut reply_line = String::new();
        let n = reader.read_line(&mut reply_line).await?;
        if n == 0 {
            return Err(ProviderError::Disconnected(
                "gpu-switch closed connection during external_provider handshake".into(),
            ));
        }
        let reply: Value = serde_json::from_str(reply_line.trim())?;
        if !reply.get("ok").and_then(Value::as_bool).unwrap_or(false) {
            let err = reply
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            return Err(ProviderError::HandshakeRejected(err.into()));
        }
        let proto = reply
            .get("external_gpu_protocol")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if proto != EXTERNAL_GPU_PROTOCOL {
            return Err(ProviderError::UnsupportedProtocol {
                got: proto,
                expected: EXTERNAL_GPU_PROTOCOL,
            });
        }

        let (ack_tx, ack_rx) = mpsc::unbounded_channel();
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (demand_tx, demand_watch) = watch::channel(None);
        let (ui_tx, ui_watchers) = watch::channel(false);
        let alive = Arc::new(AtomicBool::new(true));

        let alive_bg = Arc::clone(&alive);
        let reader_task = tokio::spawn(async move {
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf).await {
                    Ok(0) => {
                        alive_bg.store(false, Ordering::SeqCst);
                        let _ = event_tx.send(ProviderPushEvent::Disconnected(
                            "gpu-switch closed provider stream".into(),
                        ));
                        break;
                    }
                    Ok(_) => {
                        let trimmed = buf.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(ev) = serde_json::from_str::<ProviderEvent>(trimmed) else {
                            continue;
                        };
                        match ev {
                            ProviderEvent::Ack {
                                op,
                                gpu_id,
                                ok,
                                error,
                            } => {
                                let _ = ack_tx.send(AckMsg {
                                    op,
                                    gpu_id,
                                    ok,
                                    error,
                                });
                            }
                            ProviderEvent::JobAssigned {
                                gpu_id,
                                handle,
                                mode,
                                vram,
                            } => {
                                let _ = event_tx.send(ProviderPushEvent::JobAssigned(
                                    JobAssignedEvent {
                                        gpu_id,
                                        handle,
                                        mode,
                                        vram,
                                    },
                                ));
                            }
                            ProviderEvent::JobReleased {
                                gpu_id,
                                handle,
                                state,
                                gpu_state,
                            } => {
                                let _ = event_tx.send(ProviderPushEvent::JobReleased(
                                    JobReleasedEvent {
                                        gpu_id,
                                        handle,
                                        state,
                                        gpu_state,
                                    },
                                ));
                            }
                            ProviderEvent::JobSignal {
                                gpu_id,
                                handle,
                                signal,
                                reason,
                                restart,
                                grace_secs,
                                deadline_unix,
                                checkpoint_dir,
                            } => {
                                let _ = event_tx.send(ProviderPushEvent::JobSignal(
                                    JobSignalEvent {
                                        gpu_id,
                                        handle,
                                        signal,
                                        reason,
                                        restart,
                                        grace_secs,
                                        deadline_unix,
                                        checkpoint_dir,
                                    },
                                ));
                            }
                            ProviderEvent::Demand {
                                eligible_queued,
                                eligible_running_external,
                                max_vram_bytes,
                                requested_compute_caps,
                                requested_gpu_classes,
                                min_pcie_bw_gbps,
                                min_pci_gen,
                                min_gpu_lanes,
                                min_host_ram_bytes,
                                requested_categories,
                                interruptible_eligible_queued,
                                all_demand_allows_china,
                                idle_only_queued,
                                max_expected_runtime_secs,
                                estimated_queued_gpu_secs,
                                estimated_local_ineligible_gpu_secs,
                                estimated_local_backlog_secs,
                                raw_expected_queued_secs,
                                demand_by_class,
                                top_queued_agent_id,
                                demanding_agent_by_class,
                            } => {
                                let demand = QueueDemand {
                                    eligible_queued,
                                    eligible_running_external,
                                    max_vram_bytes,
                                    requested_compute_caps,
                                    requested_gpu_classes,
                                    min_pcie_bw_gbps,
                                    min_pci_gen,
                                    min_gpu_lanes,
                                    min_host_ram_bytes,
                                    requested_categories,
                                    interruptible_eligible_queued,
                                    all_demand_allows_china,
                                    idle_only_queued,
                                    max_expected_runtime_secs,
                                    estimated_queued_gpu_secs,
                                    estimated_local_ineligible_gpu_secs,
                                    estimated_local_backlog_secs,
                                    raw_expected_queued_secs,
                                    demand_by_class,
                                    top_queued_agent_id,
                                    demanding_agent_by_class,
                                };
                                let _ = demand_tx.send(Some(demand.clone()));
                                let _ = event_tx.send(ProviderPushEvent::Demand(demand));
                            }
                            ProviderEvent::ReleaseRental {
                                gpu_id,
                                instance_id,
                                gpu_ids,
                                reason_kind,
                                reason,
                                force,
                                grace_secs,
                            } => {
                                let _ = event_tx.send(ProviderPushEvent::ReleaseRental(
                                    ReleaseRentalEvent {
                                        gpu_id,
                                        instance_id,
                                        gpu_ids,
                                        reason_kind,
                                        reason,
                                        force,
                                        grace_secs,
                                    },
                                ));
                            }
                            ProviderEvent::UiWatchers { active } => {
                                let _ = ui_tx.send(active);
                                let _ = event_tx.send(ProviderPushEvent::UiWatchers { active });
                            }
                        }
                    }
                    Err(err) => {
                        alive_bg.store(false, Ordering::SeqCst);
                        let _ = event_tx.send(ProviderPushEvent::Disconnected(format!(
                            "provider stream read error: {err}"
                        )));
                        break;
                    }
                }
            }
        });

        Ok((
            Self {
                socket_path: config.socket_path,
                provider: config.provider,
                command_timeout: config.command_timeout,
                enforce_untrusted_registrations: config.enforce_untrusted_registrations,
                writer: Mutex::new(write_half),
                ack_rx: Mutex::new(ack_rx),
                cmd_lock: Mutex::new(()),
                alive,
                demand_watch,
                ui_watchers,
                reader_task,
            },
            ProviderEventStream { rx: event_rx },
        ))
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn demand_watch(&self) -> watch::Receiver<Option<QueueDemand>> {
        self.demand_watch.clone()
    }

    pub fn latest_demand(&self) -> Option<QueueDemand> {
        self.demand_watch.borrow().clone()
    }

    pub fn ui_watchers(&self) -> watch::Receiver<bool> {
        self.ui_watchers.clone()
    }

    pub fn has_ui_watchers(&self) -> bool {
        *self.ui_watchers.borrow()
    }

    /// Sends one typed [`ProviderCmd`] and waits for its correlated [`ProviderEvent::Ack`].
    pub async fn send_cmd(&self, cmd: &ProviderCmd) -> Result<(), ProviderError> {
        if let ProviderCmd::RegisterGpu(reg) = cmd {
            if self.enforce_untrusted_registrations {
                reg.validate_untrusted_opsec()
                    .map_err(ProviderError::InvalidRegistration)?;
            }
        }
        let _guard = self.cmd_lock.lock().await;
        if !self.is_alive() {
            return Err(ProviderError::Disconnected(
                "session already disconnected".into(),
            ));
        }
        let op_name = cmd.op_name().to_string();
        let mut line = serde_json::to_string(cmd)?;
        line.push('\n');
        {
            let mut w = self.writer.lock().await;
            if let Err(err) = w.write_all(line.as_bytes()).await {
                self.alive.store(false, Ordering::SeqCst);
                return Err(ProviderError::Io(err));
            }
            if let Err(err) = w.flush().await {
                self.alive.store(false, Ordering::SeqCst);
                return Err(ProviderError::Io(err));
            }
        }
        let mut rx = self.ack_rx.lock().await;
        let ack = tokio::time::timeout(self.command_timeout, rx.recv())
            .await
            .map_err(|_| ProviderError::Timeout {
                op: op_name.clone(),
                timeout: self.command_timeout,
            })?
            .ok_or_else(|| {
                self.alive.store(false, Ordering::SeqCst);
                ProviderError::Disconnected(format!(
                    "gpu-switch closed connection before ack for {op_name}"
                ))
            })?;
        if !ack.ok {
            return Err(ProviderError::CommandRejected {
                op: ack.op,
                gpu_id: ack.gpu_id,
                error: ack.error.unwrap_or_else(|| "unknown error".into()),
            });
        }
        Ok(())
    }

    pub async fn register_gpu(&self, reg: &ExternalGpuRegistration) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::RegisterGpu(reg.clone())).await
    }

    pub async fn update_gpu_telemetry(
        &self,
        update: &ExternalGpuTelemetryUpdate,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::UpdateGpuTelemetry(update.clone()))
            .await
    }

    pub async fn drain_gpu(
        &self,
        gpu_id: impl Into<String>,
        reason: Option<String>,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::DrainGpu {
            gpu_id: gpu_id.into(),
            reason,
        })
        .await
    }

    pub async fn unregister_gpu(
        &self,
        gpu_id: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::UnregisterGpu {
            gpu_id: gpu_id.into(),
            reason: reason.into(),
        })
        .await
    }

    pub async fn report_job_event(&self, event: &ExternalJobEvent) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::ReportJobEvent(event.clone()))
            .await
    }

    pub async fn update_plugin_status(
        &self,
        update: &ExternalPluginStatusUpdate,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::UpdatePluginStatus(update.clone()))
            .await
    }

    pub async fn update_plugin_tab(
        &self,
        update: &ExternalPluginTabUpdate,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::UpdatePluginTab(update.clone()))
            .await
    }

    /// Requests a graceful provider hot-swap from `gpu-switch`, detaching all GPUs owned by this
    /// session for `grace_secs` (`1..=120` s, default `30` s) so the restarted provider can
    /// reclaim them via `register_gpu` without dropping active jobs or prepared places.
    pub async fn prepare_reload(&self, grace_secs: Option<u64>) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::PrepareReload { grace_secs })
            .await
    }

    /// Publishes an authoritative snapshot of all currently provisioned cloud disks/volumes for
    /// `provider` (optionally scoped to `account`).
    pub async fn sync_disks(
        &self,
        provider: &str,
        account: Option<&str>,
        disks: &[ExternalDiskInfo],
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::SyncDisks {
            provider: provider.to_string(),
            account: account.map(str::to_string),
            disks: disks.to_vec(),
        })
        .await
    }

    /// Creates or updates one active cloud disk/volume in `gpu-switch`.
    pub async fn upsert_disk(&self, disk: &ExternalDiskInfo) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::UpsertDisk(disk.clone())).await
    }

    /// Marks a cloud disk/volume as deleted/deprovisioned in `gpu-switch`.
    pub async fn remove_disk(
        &self,
        disk_id: impl Into<String>,
        reason: impl Into<String>,
        final_spent: Option<f64>,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::RemoveDisk {
            disk_id: disk_id.into(),
            reason: reason.into(),
            final_spent,
        })
        .await
    }

    /// Attaches settled post-release teardown duration and/or final invoice spend to an active or
    /// already-closed rental in `gpu-switch`.
    ///
    /// `extra_teardown_secs` is the cumulative post-release teardown duration in seconds and is
    /// applied idempotently via `max` (safe to retry without double-counting). `final_spent` is
    /// the authoritative settled spend for the rental.
    pub async fn reconcile_rental(
        &self,
        gpu_id: impl Into<String>,
        extra_teardown_secs: Option<f64>,
        final_spent: Option<f64>,
    ) -> Result<(), ProviderError> {
        self.send_cmd(&ProviderCmd::ReconcileRental {
            gpu_id: gpu_id.into(),
            extra_teardown_secs,
            final_spent,
        })
        .await
    }
}

impl Drop for ProviderSession {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

/// One-shot `{"op":"status"}` query computing the exact same [`QueueDemand`] snapshot as
/// `gpu-switch`'s push demand stream (using [`ExecutionTarget::effective_opsec`]).
///
/// Prefer [`ProviderSession::demand_watch`] for long-lived daemons (zero polling and zero NVML
/// wakeups); use `query_demand` only for one-shot CLI tools or tests.
pub async fn query_demand(
    socket_path: &Path,
    watch_runners: &[String],
) -> Result<QueueDemand, ProviderError> {
    let mut stream = UnixStream::connect(socket_path).await?;
    stream.write_all(b"{\"op\":\"status\"}\n").await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line).await? == 0 {
        return Err(ProviderError::Disconnected(
            "gpu-switch closed connection before status reply".into(),
        ));
    }
    let reply: Value = serde_json::from_str(line.trim())?;
    if !reply.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let err = reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        return Err(ProviderError::CommandRejected {
            op: "status".into(),
            gpu_id: None,
            error: err.into(),
        });
    }

    let mut demand = QueueDemand::default();
    let mut caps = BTreeSet::<[u32; 2]>::new();
    let mut classes = BTreeSet::<String>::new();
    let mut categories = BTreeSet::<Category>::new();
    let mut all_china = true;
    let mut by_class = BTreeMap::<String, ClassDemand>::new();
    let mut class_cats = BTreeMap::<String, BTreeSet<Category>>::new();
    let mut class_all_china = BTreeMap::<String, bool>::new();
    type AgentRank = (usize, bool, std::cmp::Reverse<i64>, std::cmp::Reverse<i8>, u64, u64);
    let mut top_agent: Option<(AgentRank, String)> = None;
    let mut agent_by_class = BTreeMap::<String, (AgentRank, String)>::new();
    let watches_any = watch_runners.is_empty() || watch_runners.iter().any(|w| w == "*");
    let now_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let local_card_obj = reply
        .get("status")
        .and_then(|s| s.get("card"))
        .and_then(|c| c.get("Read").or(Some(c)));
    let local_gpu_class = local_card_obj.and_then(|c| {
        c.get("gpu_class")
            .and_then(Value::as_str)
            .map(normalize_gpu_class)
            .filter(|s| !s.is_empty())
            .or_else(|| c.get("name").and_then(Value::as_str).and_then(infer_gpu_class))
    });
    let local_pci_gen = local_card_obj
        .and_then(|c| c.get("pci_gen"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let local_gpu_lanes = local_card_obj
        .and_then(|c| c.get("gpu_lanes"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let local_host_ram_bytes = reply
        .get("status")
        .and_then(|s| s.get("host_memory"))
        .and_then(|m| m.get("total_mib"))
        .and_then(Value::as_u64)
        .map(|mib| mib << 20);

    let Some(jobs) = reply
        .get("status")
        .and_then(|s| s.get("jobs").or_else(|| s.get("own_jobs")))
        .and_then(Value::as_array)
    else {
        return Ok(demand);
    };

    let cold_est = |job: &Value| -> (Option<f64>, f64) {
        let cat = job
            .get("category")
            .and_then(Value::as_str)
            .and_then(Category::parse)
            .unwrap_or_default();
        let exp = job
            .get("expected_runtime_secs")
            .and_then(Value::as_i64)
            .filter(|v| *v > 0)
            .map(|v| v as f64);
        let est = match exp {
            Some(e) => e * cat.cold_start_prior(),
            None => COLD_START_DEFAULT_SECS,
        };
        (exp, est)
    };
    let local_hw_ok = |target: Option<&ExecutionTarget>| -> bool {
        let Some(t) = target else {
            return true;
        };
        if !t.allow_local {
            return false;
        }
        if t.gpu_id.as_deref().is_some_and(|id| id != "local") {
            return false;
        }
        if !t.allowed_gpu_classes.is_empty() {
            if let Some(ref local_cls) = local_gpu_class {
                if !t
                    .allowed_gpu_classes
                    .iter()
                    .any(|c| normalize_gpu_class(c) == *local_cls)
                {
                    return false;
                }
            }
        }
        if let Some(min_gen) = t.min_pci_gen {
            if let Some(local_gen) = local_pci_gen {
                if local_gen < min_gen {
                    return false;
                }
            }
        }
        if let Some(min_lanes) = t.min_gpu_lanes {
            if let Some(lanes) = local_gpu_lanes {
                if lanes < min_lanes {
                    return false;
                }
            }
        }
        if let Some(min_ram) = t.min_host_ram_bytes {
            if let Some(total) = local_host_ram_bytes {
                if total < min_ram {
                    return false;
                }
            }
        }
        true
    };

    let mut active_local_rem = 0.0_f64;
    let mut queued_local_secs = 0.0_f64;
    let mut raw_expected = 0.0_f64;
    let mut est_queued = 0.0_f64;
    let mut est_local_ineligible = 0.0_f64;

    for job in jobs {
        let state = job.get("state").and_then(Value::as_str).unwrap_or("");
        let idle_only = job
            .get("idle_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let target_opt = job
            .get("execution_target")
            .and_then(|v| serde_json::from_value::<ExecutionTarget>(v.clone()).ok());
        let is_external = job
            .get("assignment")
            .and_then(|a| a.get("location"))
            .and_then(Value::as_str)
            == Some("external")
            || job
                .get("assigned_gpu")
                .and_then(Value::as_str)
                .is_some_and(|g| g != "local");
        let (exp_opt, calibrated) = cold_est(job);

        if state == "running" && !is_external {
            let elapsed = job
                .get("started_at")
                .and_then(Value::as_f64)
                .filter(|&st| st > 0.0 && now_ts > st)
                .map(|st| ((now_ts - st) / 5.0).floor() * 5.0)
                .unwrap_or(0.0);
            let rem = if elapsed <= calibrated {
                (calibrated - elapsed).max(0.0)
            } else if let Some(exp) = exp_opt.filter(|&e| e > elapsed) {
                elapsed.min(exp - elapsed)
            } else {
                0.0
            };
            active_local_rem = active_local_rem.max(rem);
        } else if state == "queued" && !idle_only && local_hw_ok(target_opt.as_ref()) {
            queued_local_secs += calibrated + QUEUED_JOB_HANDOVER_FLOOR_SECS;
        }

        let Some(target) = target_opt else {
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
        if runner == Some(OPSEC_RUNNER) && !target.effective_opsec() {
            continue;
        }
        if state == "queued" && idle_only {
            demand.idle_only_queued += 1;
        } else if state == "queued" && !idle_only {
            let cat = job
                .get("category")
                .and_then(Value::as_str)
                .and_then(Category::parse)
                .unwrap_or_default();
            let int_ok = target.effective_allow_interruptible(cat);
            let cn_ok = target.effective_allow_china(cat);
            demand.eligible_queued += 1;
            categories.insert(cat);
            if int_ok {
                demand.interruptible_eligible_queued += 1;
            }
            all_china &= cn_ok;
            let vram = job.get("vram").and_then(Value::as_u64).unwrap_or(0);
            let min_vram = target.min_vram_bytes.unwrap_or(0);
            demand.max_vram_bytes = demand.max_vram_bytes.max(vram).max(min_vram);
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
                demand.min_pcie_bw_gbps =
                    Some(demand.min_pcie_bw_gbps.map_or(bw, |cur| cur.max(bw)));
            }
            if let Some(gen_num) = target.min_pci_gen {
                demand.min_pci_gen = Some(demand.min_pci_gen.map_or(gen_num, |cur| cur.max(gen_num)));
            }
            if let Some(lanes) = target.min_gpu_lanes {
                demand.min_gpu_lanes =
                    Some(demand.min_gpu_lanes.map_or(lanes, |cur| cur.max(lanes)));
            }
            if let Some(ram) = target.min_host_ram_bytes {
                demand.min_host_ram_bytes =
                    Some(demand.min_host_ram_bytes.map_or(ram, |cur| cur.max(ram)));
            }
            let rt = job
                .get("expected_runtime_secs")
                .and_then(Value::as_i64)
                .filter(|v| *v > 0)
                .map(|v| v as u64)
                .or_else(|| job.get("max_runtime_secs").and_then(Value::as_u64));
            if let Some(secs) = rt {
                demand.max_expected_runtime_secs = Some(
                    demand
                        .max_expected_runtime_secs
                        .map_or(secs, |cur| cur.max(secs)),
                );
            }
            if let Some(exp) = exp_opt {
                raw_expected += exp;
            }
            let job_est = calibrated + QUEUED_JOB_HANDOVER_FLOOR_SECS;
            est_queued += job_est;
            let ineligible = !local_hw_ok(Some(&target));
            if ineligible {
                est_local_ineligible += job_est;
            }
            let wait_secs = job
                .get("submitted_at")
                .and_then(Value::as_f64)
                .filter(|&sub| sub > 0.0 && now_ts > sub)
                .map(|sub| ((now_ts - sub) / 5.0).floor() * 5.0)
                .unwrap_or(0.0);
            let agent_opt = job
                .get("agent_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let rank: AgentRank = {
                let pos = job
                    .get("position")
                    .and_then(Value::as_u64)
                    .map(|p| p as usize)
                    .unwrap_or(usize::MAX);
                let max_prio = job.get("max_priority").and_then(Value::as_i64);
                let prio = job
                    .get("priority")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .clamp(i8::MIN as i64, i8::MAX as i64) as i8;
                let sub_ns = job
                    .get("submitted_at")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| (v * 1e6) as u64)
                    .unwrap_or(u64::MAX);
                let id = job.get("id").and_then(Value::as_u64).unwrap_or(u64::MAX);
                (
                    pos,
                    max_prio.is_none(),
                    std::cmp::Reverse(max_prio.unwrap_or(0)),
                    std::cmp::Reverse(prio),
                    sub_ns,
                    id,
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
                if ineligible {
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
                class_cats.entry(cls.clone()).or_default().insert(cat);
                class_all_china
                    .entry(cls)
                    .and_modify(|v| *v &= cn_ok)
                    .or_insert(cn_ok);
            }
        } else if matches!(state, "running" | "stopping") && is_external {
            demand.eligible_running_external += 1;
        }
    }

    let round_decisecs = |v: f64| -> f64 {
        if !v.is_finite() || v <= 0.0 {
            0.0
        } else {
            (v * 10.0).round() / 10.0
        }
    };
    demand.requested_compute_caps = caps.into_iter().collect();
    demand.requested_gpu_classes = classes.into_iter().collect();
    demand.requested_categories = categories.into_iter().collect();
    demand.all_demand_allows_china = demand.eligible_queued > 0 && all_china;
    demand.estimated_queued_gpu_secs = round_decisecs(est_queued);
    demand.estimated_local_ineligible_gpu_secs = round_decisecs(est_local_ineligible);
    demand.estimated_local_backlog_secs = round_decisecs(active_local_rem + queued_local_secs);
    demand.raw_expected_queued_secs = round_decisecs(raw_expected);
    demand.demand_by_class = by_class
        .into_values()
        .map(|mut c| {
            c.estimated_queued_gpu_secs = round_decisecs(c.estimated_queued_gpu_secs);
            c.estimated_local_ineligible_gpu_secs =
                round_decisecs(c.estimated_local_ineligible_gpu_secs);
            if let Some(cats) = class_cats.remove(&c.gpu_class) {
                c.categories = cats.into_iter().collect();
            }
            c.all_allows_china =
                c.queued > 0 && class_all_china.get(&c.gpu_class).copied().unwrap_or(false);
            c
        })
        .collect();
    demand.top_queued_agent_id = top_agent.map(|(_, aid)| aid);
    demand.demanding_agent_by_class = agent_by_class
        .into_iter()
        .map(|(cls, (_, aid))| (cls, aid))
        .collect();
    Ok(demand)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;

    #[tokio::test]
    async fn query_demand_populates_top_queued_agent_and_demanding_agent_by_class() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-switch-provider-demand-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let sock = dir.join("test.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (r, mut w) = stream.into_split();
            let mut reader = BufReader::new(r);
            let mut req = String::new();
            reader.read_line(&mut req).await.unwrap();
            let reply = json!({
                "ok": true,
                "status": {
                    "card": { "name": "NVIDIA GeForce RTX 5090", "gpu_class": "rtx_5090" },
                    "jobs": [
                        {
                            "id": 10,
                            "state": "queued",
                            "category": "train",
                            "priority": 0,
                            "position": 3,
                            "submitted_at": 1000.0,
                            "agent_id": "T3-older-low-prio",
                            "execution_target": {
                                "runner": "opsec",
                                "allow_local": false,
                                "allow_external": true,
                                "opsec": true,
                                "allowed_gpu_classes": ["b200"]
                            }
                        },
                        {
                            "id": 11,
                            "state": "queued",
                            "category": "train",
                            "priority": 0,
                            "max_priority": 10,
                            "position": 1,
                            "submitted_at": 1010.0,
                            "agent_id": "T3-top-b200",
                            "execution_target": {
                                "runner": "opsec",
                                "allow_local": false,
                                "allow_external": true,
                                "opsec": true,
                                "allowed_gpu_classes": ["b200"]
                            }
                        },
                        {
                            "id": 12,
                            "state": "queued",
                            "category": "eval",
                            "priority": 0,
                            "position": 2,
                            "submitted_at": 1005.0,
                            "agent_id": "T3-any-agent",
                            "execution_target": {
                                "runner": "opsec",
                                "allow_local": true,
                                "allow_external": true,
                                "opsec": true
                            }
                        }
                    ]
                }
            });
            let mut line = serde_json::to_string(&reply).unwrap();
            line.push('\n');
            w.write_all(line.as_bytes()).await.unwrap();
            w.flush().await.unwrap();
        });

        let demand = query_demand(&sock, &["opsec".into()]).await.unwrap();
        server.await.unwrap();
        let _ = std::fs::remove_file(&sock);

        assert_eq!(demand.eligible_queued, 3);
        assert_eq!(demand.top_queued_agent_id.as_deref(), Some("T3-top-b200"));
        assert_eq!(
            demand.demanding_agent_by_class,
            BTreeMap::from([
                ("any".into(), "T3-any-agent".into()),
                ("b200".into(), "T3-top-b200".into()),
            ])
        );
    }
}
