//! Common trait implemented by every external GPU provider backend.
//!
//! Each cloud or host backend (Colab, Vast, Nebius, GCP, NVIDIA Brev/Lepton, owned LAN hosts,
//! etc.) implements [`ExternalGpuBackend`] and plugs into a shared [`crate::hub::ProviderHub`]
//! without duplicating Unix socket framing, protocol handshakes, or reconnect logic.

use std::future::Future;
use std::pin::Pin;

use crate::protocol::{
    ExternalDiskInfo, ExternalGpuRegistration, ExternalGpuState, ExternalJobSignal, JobState, Mode,
    QueueDemand, ReleaseReason,
};

/// Object-safe boxed future alias used by [`ExternalGpuBackend`] (zero proc-macro dependencies).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Delivered when `gpu-switch` assigns a job to one of this backend's registered GPUs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobAssignedEvent {
    pub gpu_id: String,
    pub handle: String,
    pub mode: Mode,
    pub vram: u64,
}

/// Delivered when `gpu-switch` releases a job from one of this backend's registered GPUs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobReleasedEvent {
    pub gpu_id: String,
    pub handle: String,
    pub state: JobState,
    /// Immediate post-release state of `gpu_id` (`Cleaning` when `verify_on_release` gated the
    /// last running job on this slot).
    pub gpu_state: ExternalGpuState,
}

/// Delivered when `gpu-switch` relays a primary -> secondary control signal for an active job.
#[derive(Debug, Clone, PartialEq)]
pub struct JobSignalEvent {
    pub gpu_id: String,
    pub handle: String,
    pub signal: ExternalJobSignal,
    pub reason: String,
    /// True when triggered by host `prepare-restart` rather than short priority preemption.
    pub restart: bool,
    /// Explicit checkpoint grace window (seconds) for this signal, if supplied.
    pub grace_secs: Option<f64>,
    /// Explicit Unix timestamp deadline by which the worker should checkpoint and exit.
    pub deadline_unix: Option<f64>,
    /// Optional checkpoint directory hint from `prepare-restart --checkpoint-dir`.
    pub checkpoint_dir: Option<String>,
}

/// Delivered when `gpu-switch` instructs a provider to stop or release a rented machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseRentalEvent {
    pub gpu_id: String,
    pub instance_id: String,
    pub gpu_ids: Vec<String>,
    pub reason_kind: ReleaseReason,
    pub reason: String,
    pub force: bool,
    pub grace_secs: Option<u64>,
}

/// Uniform API implemented by every external GPU provider backend.
pub trait ExternalGpuBackend: Send + Sync + 'static {
    /// Stable provider identifier matching `ExternalGpuRegistration.provider`
    /// (e.g. `"colab"`, `"vast"`, `"nebius"`, `"gcp"`, `"nvidia"`, `"lan"`).
    fn provider_name(&self) -> &str;

    /// Optional authoritative snapshot of all live GPU slots owned by this backend.
    ///
    /// - Return `Some(regs)` if this backend maintains its own slot registry: on every connect and
    ///   reconnect, the hub replaces its cached slots for [`Self::provider_name`] with `regs`
    ///   (pruning any GPUs that terminated while disconnected).
    /// - Return `None` (default) if this backend manages slots purely via
    ///   [`crate::hub::ProviderHubHandle::register_gpu`] / `unregister_gpu`: the hub preserves and
    ///   re-registers those dynamically tracked slots across reconnects.
    fn snapshot_registrations(&self) -> BoxFuture<'_, Option<Vec<ExternalGpuRegistration>>> {
        Box::pin(async { None })
    }

    /// Optional authoritative snapshot of all currently provisioned cloud disks/volumes owned by
    /// this backend (including attached instance disks, stopped-instance disks, and standalone
    /// detached volumes).
    ///
    /// Return `Some(disks)` to have [`crate::hub::ProviderHub`] call `sync_disks` on connect and
    /// reconnect for [`Self::provider_name`]; return `None` (default) if this backend does not
    /// manage disks or pushes them explicitly via [`crate::hub::ProviderHubHandle::sync_disks`].
    fn snapshot_disks(&self) -> BoxFuture<'_, Option<Vec<ExternalDiskInfo>>> {
        Box::pin(async { None })
    }

    /// Optional compact backend summary fragment combined into the hub's plugin status row.
    fn status_summary(&self) -> BoxFuture<'_, Option<String>> {
        Box::pin(async { None })
    }

    /// Called when `gpu-switch` assigns a job to one of this backend's registered GPUs.
    fn on_job_assigned(&self, _event: JobAssignedEvent) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Called when `gpu-switch` releases a job from one of this backend's registered GPUs.
    ///
    /// When `event.gpu_state == ExternalGpuState::Cleaning` (because `verify_on_release` gated the
    /// slot), returning `Some(ExternalGpuState::Ready)` (clean teardown) or
    /// `Some(ExternalGpuState::Unhealthy)` (dirty/failed teardown) instructs [`crate::hub::ProviderHub`]
    /// to publish the state transition atomically back to `gpu-switch`.
    fn on_job_released(&self, _event: JobReleasedEvent) -> BoxFuture<'_, Option<ExternalGpuState>> {
        Box::pin(async { None })
    }

    /// Called when `gpu-switch` relays a control signal (`yield`, `cancel`, or `kill`) for a job
    /// running on one of this backend's registered GPUs.
    fn on_job_signal(&self, _event: JobSignalEvent) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Called when `gpu-switch` requests teardown or detachment of a rented machine
    /// (idle timeout, max runtime deadline, manual/force stop, or emergency).
    fn on_release_rental(&self, _event: ReleaseRentalEvent) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Called whenever the aggregated external-GPU queue demand changes (zero-polling push).
    fn on_demand(&self, _demand: QueueDemand) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Called when live UI viewer presence (`status --live`) flips on a `watch_ui: true` session.
    fn on_ui_watchers(&self, _active: bool) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Called after a `gpu-switch` session connects (after slot resync) and when it disconnects.
    fn on_connection_state(&self, _connected: bool) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}
