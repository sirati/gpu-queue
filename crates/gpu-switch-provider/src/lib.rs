//! Unified external GPU provider SDK for `gpu-switch` (`external_gpu_protocol: 2`).
//!
//! This crate is the single source of truth for:
//! - Wire types and hardware affinity helpers shared directly with the `gpu-switch` daemon
//!   ([`protocol`]).
//! - The async Unix-socket provider client ([`session::ProviderSession`]) with strict v2
//!   handshake verification, serialized ack correlation, and push-event streaming.
//! - The common [`backend::ExternalGpuBackend`] trait and managed reconnect/routing
//!   [`hub::ProviderHub`] so every cloud or host provider (Colab, Vast, Nebius, GCP, NVIDIA
//!   Brev/Lepton, owned LAN hosts, and plugin tabs) implements one API over one `gpu-switch`
//!   connection with zero duplicated client code.

#![forbid(unsafe_code)]

pub mod backend;
pub mod error;
pub mod hub;
pub mod protocol;
pub mod session;

pub use backend::{
    BoxFuture, ExternalGpuBackend, JobAssignedEvent, JobReleasedEvent, JobSignalEvent,
    ReleaseRentalEvent,
};
pub use error::ProviderError;
pub use hub::{ProviderHub, ProviderHubConfig, ProviderHubHandle, ProviderHubShutdown};
pub use protocol::{
    default_host_socket_path, format_gpu_id, infer_gpu_class, is_china_location,
    normalize_gpu_class, parse_compute_cap, sanitize_gpu_id_segment, truncate_note,
    validate_gpu_id_token, Category, ClassDemand, ExecutionTarget, ExternalDiskBilling, ExternalDiskInfo, ExternalDiskKind,
    ExternalDiskState, ExternalGpuJobSummary, ExternalGpuProcess, ExternalGpuRegistration,
    ExternalGpuState, ExternalGpuTelemetryUpdate, ExternalGpuView, ExternalJobAction,
    ExternalJobEvent, ExternalJobSignal, ExternalPluginStatusUpdate, ExternalPluginTabUpdate,
    ExternalPluginView, GpuAssignment, GpuHardwareProfile, GpuLocation, JobState, MachineBilling,
    Mode, PluginAlign, PluginTabView, PluginTableColumn, PluginTooltip, ProviderCmd, ProviderEvent,
    QueueDemand, ReleaseReason, COLD_START_DEFAULT_SECS, DEFAULT_HOST_SOCKET_PATH,
    DEFAULT_RELOAD_GRACE_SECS, EXTERNAL_GPU_PROTOCOL, HOST_SOCKET_ENV, HOURS_PER_MONTH,
    MAX_RELOAD_GRACE_SECS, MAX_RUNTIME_GRACE_CAP_SECS, OPSEC_RUNNER,
    QUEUED_JOB_HANDOVER_FLOOR_SECS,
};
pub use session::{
    query_demand, ProviderEventStream, ProviderPushEvent, ProviderSession, ProviderSessionConfig,
};
