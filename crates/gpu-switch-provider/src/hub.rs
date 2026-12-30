//! Multi-backend `gpu-switch` provider hub with automatic reconnect, slot resync, and
//! per-GPU event routing.
//!
//! A single daemon (for example `opsec-gpu-provider` hosting Colab, Vast, Nebius, GCP, and
//! NVIDIA backends) registers each [`ExternalGpuBackend`] into one [`ProviderHub`]. The hub
//! maintains one `external_gpu_protocol: 2` session, transparently reconnects across `gpu-switch`
//! smooth reloads, re-registers all live slots and plugin metadata, routes `JobAssigned`,
//! `JobReleased` (including automatic `Cleaning -> Ready/Unhealthy` publication), and `JobSignal`
//! events to the owning backend without blocking other backends, and fans out `Demand` and
//! `UiWatchers` updates.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use crate::backend::{
    ExternalGpuBackend, JobAssignedEvent, JobReleasedEvent, JobSignalEvent, ReleaseRentalEvent,
};
use crate::error::ProviderError;
use crate::protocol::{
    ExternalDiskInfo, ExternalGpuRegistration, ExternalGpuState, ExternalGpuTelemetryUpdate,
    ExternalJobEvent, ExternalPluginStatusUpdate, ExternalPluginTabUpdate, QueueDemand,
};
use crate::session::{ProviderPushEvent, ProviderSession, ProviderSessionConfig};

const DEFAULT_RECONNECT_INITIAL: Duration = Duration::from_millis(250);
const DEFAULT_RECONNECT_MAX: Duration = Duration::from_secs(5);

/// Configuration for [`ProviderHub`].
#[derive(Debug, Clone)]
pub struct ProviderHubConfig {
    pub session: ProviderSessionConfig,
    pub reconnect_initial: Duration,
    pub reconnect_max: Duration,
    pub plugin_authorized_sides: Vec<String>,
}

impl ProviderHubConfig {
    pub fn new(session: ProviderSessionConfig) -> Self {
        Self {
            session,
            reconnect_initial: DEFAULT_RECONNECT_INITIAL,
            reconnect_max: DEFAULT_RECONNECT_MAX,
            plugin_authorized_sides: vec!["self".into()],
        }
    }

    pub fn reconnect_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.reconnect_initial = initial.max(Duration::from_millis(10));
        self.reconnect_max = max.max(self.reconnect_initial);
        self
    }

    pub fn plugin_authorized_sides(mut self, sides: Vec<String>) -> Self {
        self.plugin_authorized_sides = sides;
        self
    }
}

#[derive(Debug, Clone)]
struct TrackedSlot {
    registration: ExternalGpuRegistration,
    synced_session_id: u64,
}

#[derive(Default)]
struct HubSharedInner {
    active_session: Option<(u64, Arc<ProviderSession>)>,
    reloading: bool,
    next_session_id: u64,
    tracked_slots: BTreeMap<String, TrackedSlot>,
    gpu_owner: HashMap<String, String>,
    plugin_status: Option<ExternalPluginStatusUpdate>,
    plugin_tabs: BTreeMap<String, ExternalPluginTabUpdate>,
    synced_disks: BTreeMap<(String, Option<String>), Vec<ExternalDiskInfo>>,
}

impl HubSharedInner {
    fn live_session(&self) -> Option<(u64, Arc<ProviderSession>)> {
        if self.reloading {
            None
        } else {
            self.active_session.clone()
        }
    }
}

struct HubShared {
    enforce_untrusted_registrations: bool,
    plugin_authorized_sides: Vec<String>,
    inner: StdMutex<HubSharedInner>,
    backends: StdMutex<HashMap<String, Arc<dyn ExternalGpuBackend>>>,
    connected_tx: watch::Sender<bool>,
    connected_rx: watch::Receiver<bool>,
    demand_tx: watch::Sender<Option<QueueDemand>>,
    demand_rx: watch::Receiver<Option<QueueDemand>>,
    ui_watchers_tx: watch::Sender<bool>,
    ui_watchers_rx: watch::Receiver<bool>,
    shutdown_tx: watch::Sender<bool>,
    shutdown_rx: watch::Receiver<bool>,
}

/// Signal handle that stops [`ProviderHub::run`] cleanly.
#[derive(Clone)]
pub struct ProviderHubShutdown {
    shutdown_tx: watch::Sender<bool>,
}

impl ProviderHubShutdown {
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }
}

/// Cloneable, thread-safe command and state handle into a running [`ProviderHub`].
///
/// Backends can safely invoke methods on `ProviderHubHandle` from any task, including directly
/// inside [`ExternalGpuBackend`] callbacks, without deadlocking the hub's event loop.
#[derive(Clone)]
pub struct ProviderHubHandle {
    shared: Arc<HubShared>,
}

impl ProviderHubHandle {
    fn current_session(&self) -> Option<(u64, Arc<ProviderSession>)> {
        self.shared.inner.lock().unwrap().live_session()
    }

    pub fn is_connected(&self) -> bool {
        *self.shared.connected_rx.borrow()
    }

    pub fn connected_watch(&self) -> watch::Receiver<bool> {
        self.shared.connected_rx.clone()
    }

    pub fn demand_watch(&self) -> watch::Receiver<Option<QueueDemand>> {
        self.shared.demand_rx.clone()
    }

    pub fn latest_demand(&self) -> Option<QueueDemand> {
        self.shared.demand_rx.borrow().clone()
    }

    pub fn ui_watchers(&self) -> watch::Receiver<bool> {
        self.shared.ui_watchers_rx.clone()
    }

    pub fn has_ui_watchers(&self) -> bool {
        *self.shared.ui_watchers_rx.borrow()
    }

    pub fn tracked_gpu_ids(&self) -> Vec<String> {
        self.shared
            .inner
            .lock()
            .unwrap()
            .tracked_slots
            .keys()
            .cloned()
            .collect()
    }

    /// Registers or updates one external GPU slot, recording it for automatic reconnect resync
    /// and per-GPU event routing.
    pub async fn register_gpu(&self, reg: ExternalGpuRegistration) -> Result<(), ProviderError> {
        if self.shared.enforce_untrusted_registrations {
            reg.validate_untrusted_opsec()
                .map_err(ProviderError::InvalidRegistration)?;
        }
        let gpu_id = reg.gpu_id.clone();
        let provider = reg.provider.clone();
        let session = {
            let mut guard = self.shared.inner.lock().unwrap();
            guard.gpu_owner.insert(gpu_id.clone(), provider);
            guard.tracked_slots.insert(
                gpu_id.clone(),
                TrackedSlot {
                    registration: reg.clone(),
                    synced_session_id: 0,
                },
            );
            guard.live_session()
        };
        let Some((session_id, session)) = session else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; slot cached for reconnect resync".into(),
            ));
        };
        session.register_gpu(&reg).await?;
        let mut guard = self.shared.inner.lock().unwrap();
        if let Some(entry) = guard.tracked_slots.get_mut(&gpu_id) {
            if entry.registration == reg {
                entry.synced_session_id = session_id;
            }
        }
        Ok(())
    }

    /// Publishes live telemetry, state, process list, host RAM, or billing updates for a GPU.
    pub async fn update_gpu_telemetry(
        &self,
        update: ExternalGpuTelemetryUpdate,
    ) -> Result<(), ProviderError> {
        {
            let mut guard = self.shared.inner.lock().unwrap();
            if let Some(entry) = guard.tracked_slots.get_mut(&update.gpu_id) {
                if let Some(st) = update.state {
                    entry.registration.state = st;
                }
                if let Some(ref billing) = update.billing {
                    entry.registration.billing = Some(billing.clone());
                }
                if let Some(total) = update.host_ram_total_bytes {
                    entry.registration.host_ram_total_bytes = Some(total);
                }
                if let Some(used) = update.host_ram_used_bytes {
                    entry.registration.host_ram_used_bytes = Some(used);
                }
                if let Some(ref note) = update.note {
                    entry.registration.note = Some(note.clone());
                }
            }
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.update_gpu_telemetry(&update).await
    }

    /// Marks an external GPU slot as draining in both cached state and `gpu-switch`.
    pub async fn drain_gpu(
        &self,
        gpu_id: impl Into<String>,
        reason: Option<String>,
    ) -> Result<(), ProviderError> {
        let gpu_id = gpu_id.into();
        {
            let mut guard = self.shared.inner.lock().unwrap();
            if let Some(entry) = guard.tracked_slots.get_mut(&gpu_id) {
                entry.registration.state = ExternalGpuState::Draining;
            }
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.drain_gpu(gpu_id, reason).await
    }

    /// Unregisters an external GPU slot and removes it from reconnect resync state.
    pub async fn unregister_gpu(
        &self,
        gpu_id: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<(), ProviderError> {
        let gpu_id = gpu_id.into();
        let reason = reason.into();
        {
            let mut guard = self.shared.inner.lock().unwrap();
            guard.tracked_slots.remove(&gpu_id);
            guard.gpu_owner.remove(&gpu_id);
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; slot removed from reconnect cache".into(),
            ));
        };
        session.unregister_gpu(gpu_id, reason).await
    }

    /// Lists all tracked `gpu_id`s currently belonging to `(provider, instance_id)`.
    pub fn instance_gpu_ids(&self, provider: &str, instance_id: &str) -> Vec<String> {
        self.shared
            .inner
            .lock()
            .unwrap()
            .tracked_slots
            .iter()
            .filter(|(_, slot)| {
                slot.registration.provider == provider
                    && slot.registration.instance_id == instance_id
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Marks every GPU slot belonging to `(provider, instance_id)` as draining in both cached
    /// state and `gpu-switch` (useful for multi-GPU VMs receiving a host preemption warning).
    pub async fn drain_instance(
        &self,
        provider: &str,
        instance_id: &str,
        reason: Option<String>,
    ) -> Result<Vec<String>, ProviderError> {
        let (gpu_ids, session) = {
            let mut guard = self.shared.inner.lock().unwrap();
            let mut ids = Vec::new();
            for (id, slot) in guard.tracked_slots.iter_mut() {
                if slot.registration.provider == provider
                    && slot.registration.instance_id == instance_id
                {
                    slot.registration.state = ExternalGpuState::Draining;
                    ids.push(id.clone());
                }
            }
            (ids, guard.live_session())
        };
        if gpu_ids.is_empty() {
            return Ok(gpu_ids);
        }
        let Some((_, session)) = session else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; instance slots marked draining in reconnect cache"
                    .into(),
            ));
        };
        let mut first_err: Option<ProviderError> = None;
        for gpu_id in &gpu_ids {
            if let Err(err) = session.drain_gpu(gpu_id.clone(), reason.clone()).await {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(gpu_ids)
    }

    /// Unregisters every GPU slot belonging to `(provider, instance_id)` and removes all of them
    /// from reconnect resync state atomically before sending wire unregistrations.
    pub async fn unregister_instance(
        &self,
        provider: &str,
        instance_id: &str,
        reason: impl Into<String>,
    ) -> Result<Vec<String>, ProviderError> {
        let reason = reason.into();
        let (gpu_ids, session) = {
            let mut guard = self.shared.inner.lock().unwrap();
            let ids: Vec<String> = guard
                .tracked_slots
                .iter()
                .filter(|(_, slot)| {
                    slot.registration.provider == provider
                        && slot.registration.instance_id == instance_id
                })
                .map(|(id, _)| id.clone())
                .collect();
            for id in &ids {
                guard.tracked_slots.remove(id);
                guard.gpu_owner.remove(id);
            }
            (ids, guard.live_session())
        };
        if gpu_ids.is_empty() {
            return Ok(gpu_ids);
        }
        let Some((_, session)) = session else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; instance slots removed from reconnect cache".into(),
            ));
        };
        let mut first_err: Option<ProviderError> = None;
        for gpu_id in &gpu_ids {
            if let Err(err) = session.unregister_gpu(gpu_id.clone(), reason.clone()).await {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(gpu_ids)
    }

    /// Relays an autonomous secondary-queue job event (`preempted`, `killed`, `failed`, `alert`).
    pub async fn report_job_event(&self, event: ExternalJobEvent) -> Result<(), ProviderError> {
        if let Some(next_state) = event.gpu_state {
            let mut guard = self.shared.inner.lock().unwrap();
            if let Some(entry) = guard.tracked_slots.get_mut(&event.gpu_id) {
                entry.registration.state = next_state;
            }
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.report_job_event(&event).await
    }

    /// Publishes an explicit plugin-level status row and caches it for reconnect resync.
    pub async fn update_plugin_status(
        &self,
        update: ExternalPluginStatusUpdate,
    ) -> Result<(), ProviderError> {
        {
            let mut guard = self.shared.inner.lock().unwrap();
            guard.plugin_status = Some(update.clone());
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; plugin status cached for reconnect".into(),
            ));
        };
        session.update_plugin_status(&update).await
    }

    /// Collects [`ExternalGpuBackend::status_summary`] from every registered backend and publishes
    /// a unified plugin status row.
    pub async fn refresh_plugin_status(&self, state: Option<String>) -> Result<(), ProviderError> {
        let backends: Vec<(String, Arc<dyn ExternalGpuBackend>)> = {
            let guard = self.shared.backends.lock().unwrap();
            let mut list: Vec<_> = guard
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect();
            list.sort_by(|a, b| a.0.cmp(&b.0));
            list
        };
        let mut parts = Vec::new();
        for (name, backend) in backends {
            if let Some(summary) = backend.status_summary().await {
                let trimmed = summary.trim();
                if !trimmed.is_empty() {
                    parts.push(format!("{name}: {trimmed}"));
                }
            }
        }
        let update = ExternalPluginStatusUpdate {
            state,
            summary: parts.join(" | "),
            authorized_sides: self.shared.plugin_authorized_sides.clone(),
        };
        self.update_plugin_status(update).await
    }

    /// Publishes or removes (empty `title`) a plugin UI tab and caches it for reconnect resync.
    pub async fn update_plugin_tab(
        &self,
        update: ExternalPluginTabUpdate,
    ) -> Result<(), ProviderError> {
        {
            let mut guard = self.shared.inner.lock().unwrap();
            if update.title.trim().is_empty() {
                guard.plugin_tabs.remove(&update.tab_id);
            } else {
                guard
                    .plugin_tabs
                    .insert(update.tab_id.clone(), update.clone());
            }
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; plugin tab cached for reconnect".into(),
            ));
        };
        session.update_plugin_tab(&update).await
    }

    /// Publishes an authoritative snapshot of all live cloud disks/volumes for `(provider, account)`
    /// and caches it for automatic reconnect resync.
    pub async fn sync_disks(
        &self,
        provider: impl Into<String>,
        account: Option<String>,
        disks: Vec<ExternalDiskInfo>,
    ) -> Result<(), ProviderError> {
        let provider = provider.into();
        {
            let mut guard = self.shared.inner.lock().unwrap();
            guard
                .synced_disks
                .insert((provider.clone(), account.clone()), disks.clone());
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected; disk snapshot cached for reconnect".into(),
            ));
        };
        session.sync_disks(&provider, account.as_deref(), &disks).await
    }

    /// Creates or updates one active cloud disk/volume in `gpu-switch`.
    pub async fn upsert_disk(&self, disk: ExternalDiskInfo) -> Result<(), ProviderError> {
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.upsert_disk(&disk).await
    }

    /// Marks a cloud disk/volume as deleted/deprovisioned in `gpu-switch`.
    pub async fn remove_disk(
        &self,
        disk_id: impl Into<String>,
        reason: impl Into<String>,
        final_spent: Option<f64>,
    ) -> Result<(), ProviderError> {
        let disk_id = disk_id.into();
        {
            let mut guard = self.shared.inner.lock().unwrap();
            for list in guard.synced_disks.values_mut() {
                list.retain(|d| d.disk_id != disk_id);
            }
        }
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.remove_disk(disk_id, reason, final_spent).await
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
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session
            .reconcile_rental(gpu_id, extra_teardown_secs, final_spent)
            .await
    }

    /// Requests a graceful hot-swap reload from `gpu-switch`, transitioning all GPUs owned by the
    /// active session into `Detached` state for `grace_secs` (`1..=120` s, default `30` s).
    ///
    /// Invoke this from the daemon's `SIGTERM` handler before exiting so the restarted process can
    /// reclaim all GPUs via `register_gpu` without dropping running jobs or prepared places. Once
    /// `gpu-switch` acknowledges `prepare_reload`, further commands on the old session are blocked
    /// and [`ProviderHub::run`] exits cleanly without attempting to reconnect.
    pub async fn prepare_reload(&self, grace_secs: Option<u64>) -> Result<(), ProviderError> {
        let Some((_, session)) = self.current_session() else {
            return Err(ProviderError::Disconnected(
                "hub not currently connected".into(),
            ));
        };
        session.prepare_reload(grace_secs).await?;
        {
            let mut guard = self.shared.inner.lock().unwrap();
            guard.reloading = true;
        }
        let _ = self.shared.shutdown_tx.send(true);
        Ok(())
    }
}

/// Multi-backend `gpu-switch` external provider orchestrator.
pub struct ProviderHub {
    config: ProviderHubConfig,
    shared: Arc<HubShared>,
}

impl ProviderHub {
    pub fn new(config: ProviderHubConfig) -> Self {
        let (connected_tx, connected_rx) = watch::channel(false);
        let (demand_tx, demand_rx) = watch::channel(None);
        let (ui_watchers_tx, ui_watchers_rx) = watch::channel(false);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let shared = Arc::new(HubShared {
            enforce_untrusted_registrations: config.session.enforce_untrusted_registrations,
            plugin_authorized_sides: config.plugin_authorized_sides.clone(),
            inner: StdMutex::new(HubSharedInner::default()),
            backends: StdMutex::new(HashMap::new()),
            connected_tx,
            connected_rx,
            demand_tx,
            demand_rx,
            ui_watchers_tx,
            ui_watchers_rx,
            shutdown_tx,
            shutdown_rx,
        });
        Self { config, shared }
    }

    /// Registers one [`ExternalGpuBackend`] by its unique [`ExternalGpuBackend::provider_name`].
    pub fn add_backend(
        &mut self,
        backend: Arc<dyn ExternalGpuBackend>,
    ) -> Result<&mut Self, ProviderError> {
        let name = backend.provider_name().trim().to_string();
        if name.is_empty() {
            return Err(ProviderError::BackendConflict(
                "backend provider_name() must not be empty".into(),
            ));
        }
        {
            let mut guard = self.shared.backends.lock().unwrap();
            if guard.contains_key(&name) {
                return Err(ProviderError::BackendConflict(format!(
                    "duplicate backend registered for provider {name:?}"
                )));
            }
            guard.insert(name, backend);
        }
        Ok(self)
    }

    pub fn handle(&self) -> ProviderHubHandle {
        ProviderHubHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn shutdown_handle(&self) -> ProviderHubShutdown {
        ProviderHubShutdown {
            shutdown_tx: self.shared.shutdown_tx.clone(),
        }
    }

    fn all_backends(&self) -> Vec<Arc<dyn ExternalGpuBackend>> {
        let guard = self.shared.backends.lock().unwrap();
        let mut items: Vec<_> = guard
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        items.into_iter().map(|(_, b)| b).collect()
    }

    fn backend_for_gpu(&self, gpu_id: &str) -> Option<Arc<dyn ExternalGpuBackend>> {
        let owner = self
            .shared
            .inner
            .lock()
            .unwrap()
            .gpu_owner
            .get(gpu_id)
            .cloned()?;
        self.shared.backends.lock().unwrap().get(&owner).cloned()
    }

    fn backend_for_release(&self, ev: &ReleaseRentalEvent) -> Option<Arc<dyn ExternalGpuBackend>> {
        let owner = {
            let guard = self.shared.inner.lock().unwrap();
            guard
                .gpu_owner
                .get(&ev.gpu_id)
                .cloned()
                .or_else(|| {
                    ev.gpu_ids
                        .iter()
                        .find_map(|id| guard.gpu_owner.get(id).cloned())
                })
                .or_else(|| {
                    guard
                        .tracked_slots
                        .values()
                        .find(|slot| slot.registration.instance_id == ev.instance_id)
                        .map(|slot| slot.registration.provider.clone())
                })
        }?;
        self.shared.backends.lock().unwrap().get(&owner).cloned()
    }

    /// Runs the connect / resync / event-dispatch / reconnect loop until shutdown is signalled.
    pub async fn run(self) -> Result<(), ProviderError> {
        let mut shutdown_rx = self.shared.shutdown_rx.clone();
        let mut backoff = self.config.reconnect_initial;
        let handle = self.handle();

        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            let connect_res = tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    continue;
                }
                res = ProviderSession::connect(self.config.session.clone()) => res,
            };

            let (session, mut events) = match connect_res {
                Ok(pair) => {
                    backoff = self.config.reconnect_initial;
                    pair
                }
                Err(_) => {
                    tokio::select! {
                        _ = shutdown_rx.changed() => {
                            if *shutdown_rx.borrow() {
                                break;
                            }
                        }
                        _ = tokio::time::sleep(backoff) => {}
                    }
                    backoff = (backoff * 2).min(self.config.reconnect_max);
                    continue;
                }
            };

            let session = Arc::new(session);
            let session_id = {
                let mut guard = self.shared.inner.lock().unwrap();
                guard.next_session_id = guard.next_session_id.wrapping_add(1).max(1);
                guard.next_session_id
            };

            // Resync authoritative backend snapshots + dynamically tracked slots BEFORE publishing
            // `active_session` so concurrent unregister/kill calls cannot race against initial sync.
            if !self.resync_session(session_id, &session).await {
                self.mark_disconnected(session_id).await;
                continue;
            }
            {
                let mut guard = self.shared.inner.lock().unwrap();
                guard.active_session = Some((session_id, Arc::clone(&session)));
            }
            // Flush any slots dynamically added to `tracked_slots` while `resync_session` ran.
            if !self.flush_unsynced_slots(session_id, &session).await {
                self.mark_disconnected(session_id).await;
                if *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            if *shutdown_rx.borrow() {
                self.mark_disconnected(session_id).await;
                return Ok(());
            }

            let _ = self.shared.connected_tx.send(true);
            let mut tasks = JoinSet::new();
            let mut gpu_queues: HashMap<
                String,
                mpsc::UnboundedSender<(Arc<dyn ExternalGpuBackend>, GpuSlotEvent)>,
            > = HashMap::new();
            for backend in self.all_backends() {
                tasks.spawn(async move {
                    backend.on_connection_state(true).await;
                });
            }

            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            gpu_queues.clear();
                            tasks.abort_all();
                            self.mark_disconnected(session_id).await;
                            return Ok(());
                        }
                    }
                    Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
                    ev = events.recv() => {
                        match ev {
                            Some(ProviderPushEvent::JobAssigned(ev)) => {
                                if let Some(backend) = self.backend_for_gpu(&ev.gpu_id) {
                                    let gpu_id = ev.gpu_id.clone();
                                    dispatch_gpu_slot_event(
                                        gpu_id,
                                        backend,
                                        GpuSlotEvent::Assigned(ev),
                                        &mut gpu_queues,
                                        &mut tasks,
                                        &handle,
                                    );
                                }
                            }
                            Some(ProviderPushEvent::JobReleased(ev)) => {
                                {
                                    let mut guard = self.shared.inner.lock().unwrap();
                                    if let Some(entry) = guard.tracked_slots.get_mut(&ev.gpu_id) {
                                        entry.registration.state = ev.gpu_state;
                                    }
                                }
                                if let Some(backend) = self.backend_for_gpu(&ev.gpu_id) {
                                    let gpu_id = ev.gpu_id.clone();
                                    dispatch_gpu_slot_event(
                                        gpu_id,
                                        backend,
                                        GpuSlotEvent::Released(ev),
                                        &mut gpu_queues,
                                        &mut tasks,
                                        &handle,
                                    );
                                }
                            }
                            Some(ProviderPushEvent::JobSignal(ev)) => {
                                if let Some(backend) = self.backend_for_gpu(&ev.gpu_id) {
                                    let gpu_id = ev.gpu_id.clone();
                                    dispatch_gpu_slot_event(
                                        gpu_id,
                                        backend,
                                        GpuSlotEvent::Signal(ev),
                                        &mut gpu_queues,
                                        &mut tasks,
                                        &handle,
                                    );
                                }
                            }
                            Some(ProviderPushEvent::ReleaseRental(ev)) => {
                                if let Some(backend) = self.backend_for_release(&ev) {
                                    let gpu_id = ev.gpu_id.clone();
                                    dispatch_gpu_slot_event(
                                        gpu_id,
                                        backend,
                                        GpuSlotEvent::ReleaseRental(ev),
                                        &mut gpu_queues,
                                        &mut tasks,
                                        &handle,
                                    );
                                }
                            }
                            Some(ProviderPushEvent::Demand(demand)) => {
                                let _ = self.shared.demand_tx.send(Some(demand.clone()));
                                for backend in self.all_backends() {
                                    let d = demand.clone();
                                    tasks.spawn(async move {
                                        backend.on_demand(d).await;
                                    });
                                }
                            }
                            Some(ProviderPushEvent::UiWatchers { active }) => {
                                let _ = self.shared.ui_watchers_tx.send(active);
                                for backend in self.all_backends() {
                                    tasks.spawn(async move {
                                        backend.on_ui_watchers(active).await;
                                    });
                                }
                            }
                            Some(ProviderPushEvent::Disconnected(_)) | None => {
                                break;
                            }
                        }
                    }
                }
            }

            gpu_queues.clear();
            tasks.abort_all();
            self.mark_disconnected(session_id).await;
            if *shutdown_rx.borrow() {
                break;
            }

            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = tokio::time::sleep(backoff) => {}
            }
            backoff = (backoff * 2).min(self.config.reconnect_max);
        }

        Ok(())
    }

    async fn resync_session(&self, session_id: u64, session: &ProviderSession) -> bool {
        let backends = self.all_backends();
        let mut authoritative: Vec<(String, Vec<ExternalGpuRegistration>)> = Vec::new();
        for backend in &backends {
            let expected_provider = backend.provider_name().to_string();
            if let Some(mut regs) = backend.snapshot_registrations().await {
                for reg in &mut regs {
                    if reg.provider.trim().is_empty() {
                        reg.provider = expected_provider.clone();
                    }
                }
                authoritative.push((expected_provider, regs));
            }
        }
        let mut authoritative_disks: Vec<(String, Vec<ExternalDiskInfo>)> = Vec::new();
        for backend in &backends {
            let expected_provider = backend.provider_name().to_string();
            if let Some(mut disks) = backend.snapshot_disks().await {
                for d in &mut disks {
                    if d.provider.trim().is_empty() {
                        d.provider = expected_provider.clone();
                    }
                }
                authoritative_disks.push((expected_provider, disks));
            }
        }

        let (pruned_ids, to_register, cached_status, cached_tabs, cached_disks) = {
            let mut guard = self.shared.inner.lock().unwrap();
            let mut pruned_ids = Vec::new();
            for (provider_name, regs) in authoritative {
                let next_ids: std::collections::HashSet<&str> =
                    regs.iter().map(|r| r.gpu_id.as_str()).collect();
                // Prune any stale slots previously owned by this authoritative backend.
                let stale_ids: Vec<String> = guard
                    .tracked_slots
                    .iter()
                    .filter(|(_, slot)| slot.registration.provider == provider_name)
                    .map(|(id, _)| id.clone())
                    .collect();
                for id in stale_ids {
                    if !next_ids.contains(id.as_str()) {
                        pruned_ids.push(id.clone());
                    }
                    guard.tracked_slots.remove(&id);
                    guard.gpu_owner.remove(&id);
                }
                for reg in regs {
                    let gpu_id = reg.gpu_id.clone();
                    guard.gpu_owner.insert(gpu_id.clone(), reg.provider.clone());
                    guard.tracked_slots.insert(
                        gpu_id,
                        TrackedSlot {
                            registration: reg,
                            synced_session_id: 0,
                        },
                    );
                }
            }
            let regs: Vec<ExternalGpuRegistration> = guard
                .tracked_slots
                .values()
                .filter(|slot| slot.synced_session_id != session_id)
                .map(|slot| slot.registration.clone())
                .collect();
            for (provider_name, disks) in authoritative_disks {
                guard.synced_disks.insert((provider_name, None), disks);
            }
            let status = guard.plugin_status.clone();
            let tabs: Vec<ExternalPluginTabUpdate> = guard.plugin_tabs.values().cloned().collect();
            let disks: Vec<(String, Option<String>, Vec<ExternalDiskInfo>)> = guard
                .synced_disks
                .iter()
                .map(|((p, a), d)| (p.clone(), a.clone(), d.clone()))
                .collect();
            (pruned_ids, regs, status, tabs, disks)
        };

        for stale_id in pruned_ids {
            if matches!(
                session
                    .unregister_gpu(stale_id, "pruned on reconnect")
                    .await,
                Err(ProviderError::Disconnected(_))
                    | Err(ProviderError::Io(_))
                    | Err(ProviderError::Timeout { .. })
            ) {
                return false;
            }
        }

        if !self
            .register_slot_ids(
                session_id,
                session,
                to_register.into_iter().map(|r| r.gpu_id).collect(),
            )
            .await
        {
            return false;
        }

        if let Some(status) = cached_status {
            if matches!(
                session.update_plugin_status(&status).await,
                Err(ProviderError::Disconnected(_))
                    | Err(ProviderError::Io(_))
                    | Err(ProviderError::Timeout { .. })
            ) {
                return false;
            }
        }
        for tab in cached_tabs {
            if matches!(
                session.update_plugin_tab(&tab).await,
                Err(ProviderError::Disconnected(_))
                    | Err(ProviderError::Io(_))
                    | Err(ProviderError::Timeout { .. })
            ) {
                return false;
            }
        }
        for (provider, account, disks) in cached_disks {
            if matches!(
                session
                    .sync_disks(&provider, account.as_deref(), &disks)
                    .await,
                Err(ProviderError::Disconnected(_))
                    | Err(ProviderError::Io(_))
                    | Err(ProviderError::Timeout { .. })
            ) {
                return false;
            }
        }
        true
    }

    /// Registers any slots in `tracked_slots` that were added or modified while `resync_session`
    /// was running before `active_session` was published.
    async fn flush_unsynced_slots(&self, session_id: u64, session: &ProviderSession) -> bool {
        let unsynced_ids: Vec<String> = {
            let guard = self.shared.inner.lock().unwrap();
            guard
                .tracked_slots
                .iter()
                .filter(|(_, slot)| slot.synced_session_id != session_id)
                .map(|(id, _)| id.clone())
                .collect()
        };
        self.register_slot_ids(session_id, session, unsynced_ids)
            .await
    }

    /// Registers each `gpu_id` only if still present in `tracked_slots`, re-checking after the
    /// wire call so a concurrent `unregister_gpu` / `unregister_instance` can never be resurrected.
    async fn register_slot_ids(
        &self,
        session_id: u64,
        session: &ProviderSession,
        gpu_ids: Vec<String>,
    ) -> bool {
        for gpu_id in gpu_ids {
            let reg = {
                let guard = self.shared.inner.lock().unwrap();
                match guard.tracked_slots.get(&gpu_id) {
                    Some(slot) if slot.synced_session_id != session_id => {
                        slot.registration.clone()
                    }
                    _ => continue,
                }
            };
            match session.register_gpu(&reg).await {
                Ok(()) => {
                    let removed_in_flight = {
                        let mut guard = self.shared.inner.lock().unwrap();
                        match guard.tracked_slots.get_mut(&gpu_id) {
                            Some(entry) => {
                                if entry.registration == reg {
                                    entry.synced_session_id = session_id;
                                }
                                false
                            }
                            None => true,
                        }
                    };
                    if removed_in_flight {
                        if matches!(
                            session
                                .unregister_gpu(&gpu_id, "unregistered during resync")
                                .await,
                            Err(ProviderError::Disconnected(_))
                                | Err(ProviderError::Io(_))
                                | Err(ProviderError::Timeout { .. })
                        ) {
                            return false;
                        }
                    }
                }
                Err(ProviderError::Disconnected(_))
                | Err(ProviderError::Io(_))
                | Err(ProviderError::Timeout { .. }) => {
                    return false;
                }
                Err(_) => {
                    // Rejecting one invalid slot must not break sibling slots or reconnect.
                }
            }
        }
        true
    }

    async fn mark_disconnected(&self, session_id: u64) {
        let was_active = {
            let mut guard = self.shared.inner.lock().unwrap();
            if guard
                .active_session
                .as_ref()
                .is_some_and(|(id, _)| *id == session_id)
            {
                guard.active_session = None;
                true
            } else {
                false
            }
        };
        if was_active {
            let _ = self.shared.connected_tx.send(false);
            let mut tasks = JoinSet::new();
            for backend in self.all_backends() {
                tasks.spawn(async move {
                    backend.on_connection_state(false).await;
                });
            }
            while tasks.join_next().await.is_some() {}
        }
    }
}

enum GpuSlotEvent {
    Assigned(JobAssignedEvent),
    Released(JobReleasedEvent),
    Signal(JobSignalEvent),
    ReleaseRental(ReleaseRentalEvent),
}

/// Enqueues a per-`gpu_id` event onto a dedicated FIFO worker task so `JobAssigned`, `JobSignal`,
/// and `JobReleased` for the same GPU execute strictly in wire order while distinct GPUs and
/// distinct cloud backends continue running concurrently.
fn dispatch_gpu_slot_event(
    gpu_id: String,
    backend: Arc<dyn ExternalGpuBackend>,
    event: GpuSlotEvent,
    gpu_queues: &mut HashMap<
        String,
        mpsc::UnboundedSender<(Arc<dyn ExternalGpuBackend>, GpuSlotEvent)>,
    >,
    tasks: &mut JoinSet<()>,
    handle: &ProviderHubHandle,
) {
    let event = match gpu_queues.get(&gpu_id) {
        Some(tx) => match tx.send((Arc::clone(&backend), event)) {
            Ok(()) => return,
            Err(mpsc::error::SendError((_, ev))) => {
                gpu_queues.remove(&gpu_id);
                ev
            }
        },
        None => event,
    };
    let (tx, mut rx) = mpsc::unbounded_channel::<(Arc<dyn ExternalGpuBackend>, GpuSlotEvent)>();
    let _ = tx.send((backend, event));
    gpu_queues.insert(gpu_id, tx);
    let handle_clone = handle.clone();
    tasks.spawn(async move {
        while let Some((backend, ev)) = rx.recv().await {
            match ev {
                GpuSlotEvent::Assigned(ev) => backend.on_job_assigned(ev).await,
                GpuSlotEvent::Signal(ev) => backend.on_job_signal(ev).await,
                GpuSlotEvent::ReleaseRental(ev) => backend.on_release_rental(ev).await,
                GpuSlotEvent::Released(ev) => {
                    let gpu_id = ev.gpu_id.clone();
                    if let Some(next_state) = backend.on_job_released(ev).await {
                        let _ = handle_clone
                            .update_gpu_telemetry(
                                ExternalGpuTelemetryUpdate::for_gpu(gpu_id).with_state(next_state),
                            )
                            .await;
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BoxFuture;
    use crate::protocol::{ProviderCmd, ProviderEvent, ReleaseReason, EXTERNAL_GPU_PROTOCOL};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    struct RecordingBackend {
        name: String,
        releases: StdMutex<Vec<ReleaseRentalEvent>>,
    }

    impl ExternalGpuBackend for RecordingBackend {
        fn provider_name(&self) -> &str {
            &self.name
        }

        fn on_release_rental(&self, event: ReleaseRentalEvent) -> BoxFuture<'_, ()> {
            self.releases.lock().unwrap().push(event);
            Box::pin(async {})
        }
    }

    #[tokio::test]
    async fn provider_hub_routes_release_rental_by_gpu_id_gpu_ids_and_instance_id() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-switch-provider-hub-release-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let sock = dir.join("hub.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();

        let (server_ready_tx, mut server_ready_rx) = mpsc::unbounded_channel::<()>();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (r, mut w) = stream.into_split();
            let mut reader = BufReader::new(r);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let hs = serde_json::json!({
                "ok": true,
                "external_gpu_protocol": EXTERNAL_GPU_PROTOCOL,
            });
            w.write_all(format!("{hs}\n").as_bytes()).await.unwrap();
            w.flush().await.unwrap();

            // Ack two register_gpu commands.
            for _ in 0..2 {
                line.clear();
                reader.read_line(&mut line).await.unwrap();
                let cmd: ProviderCmd = serde_json::from_str(line.trim()).unwrap();
                let gpu_id = match cmd {
                    ProviderCmd::RegisterGpu(reg) => Some(reg.gpu_id),
                    _ => None,
                };
                let ack = ProviderEvent::Ack {
                    op: "register_gpu".into(),
                    gpu_id,
                    ok: true,
                    error: None,
                };
                w.write_all(format!("{}\n", serde_json::to_string(&ack).unwrap()).as_bytes())
                    .await
                    .unwrap();
            }
            w.flush().await.unwrap();
            let _ = server_ready_tx.send(());

            // 1. Direct gpu_id route to colab backend.
            let ev1 = ProviderEvent::ReleaseRental {
                gpu_id: "colab-g4:0".into(),
                instance_id: "g4".into(),
                gpu_ids: vec!["colab-g4:0".into()],
                reason_kind: ReleaseReason::IdleTimeout,
                reason: "idle 600s".into(),
                force: true,
                grace_secs: Some(0),
            };
            // 2. Fallback via gpu_ids to nebius backend.
            let ev2 = ProviderEvent::ReleaseRental {
                gpu_id: "nebius-b200:99".into(),
                instance_id: "other".into(),
                gpu_ids: vec!["nebius-b200:0".into()],
                reason_kind: ReleaseReason::MaxRuntime,
                reason: "max runtime reached".into(),
                force: false,
                grace_secs: Some(60),
            };
            // 3. Fallback via instance_id to nebius backend.
            let ev3 = ProviderEvent::ReleaseRental {
                gpu_id: "unknown:0".into(),
                instance_id: "b200-inst".into(),
                gpu_ids: Vec::new(),
                reason_kind: ReleaseReason::ManualStop,
                reason: "manual stop".into(),
                force: false,
                grace_secs: Some(30),
            };
            for ev in [ev1, ev2, ev3] {
                w.write_all(format!("{}\n", serde_json::to_string(&ev).unwrap()).as_bytes())
                    .await
                    .unwrap();
            }
            w.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
        });

        let colab = Arc::new(RecordingBackend {
            name: "colab".into(),
            releases: StdMutex::new(Vec::new()),
        });
        let nebius = Arc::new(RecordingBackend {
            name: "nebius".into(),
            releases: StdMutex::new(Vec::new()),
        });

        let mut hub = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(&sock, "opsec").enforce_untrusted_registrations(true),
        ));
        hub.add_backend(Arc::clone(&colab) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        hub.add_backend(Arc::clone(&nebius) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle = hub.handle();
        let shutdown = hub.shutdown_handle();
        let mut conn_rx = handle.connected_watch();
        let task = tokio::spawn(hub.run());

        tokio::time::timeout(Duration::from_secs(5), async {
            while !*conn_rx.borrow() {
                conn_rx.changed().await.unwrap();
            }
        })
        .await
        .unwrap();

        let reg_colab = ExternalGpuRegistration::untrusted_opsec(
            "colab-g4:0",
            "colab",
            "g4",
            0,
            "NVIDIA RTX PRO 6000",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": "10.0.0.1"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        let reg_nebius = ExternalGpuRegistration::untrusted_opsec(
            "nebius-b200:0",
            "nebius",
            "b200-inst",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            serde_json::json!({"host": "10.0.0.2"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        handle.register_gpu(reg_colab).await.unwrap();
        handle.register_gpu(reg_nebius).await.unwrap();
        let _ = server_ready_rx.recv().await;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let c_len = colab.releases.lock().unwrap().len();
            let n_len = nebius.releases.lock().unwrap().len();
            if c_len == 1 && n_len == 2 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for ReleaseRental routing: colab={c_len} nebius={n_len}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let c_evs = colab.releases.lock().unwrap().clone();
        let n_evs = nebius.releases.lock().unwrap().clone();
        assert_eq!(c_evs[0].reason_kind, ReleaseReason::IdleTimeout);
        assert!(c_evs[0].force);
        assert_eq!(n_evs[0].reason_kind, ReleaseReason::MaxRuntime);
        assert_eq!(n_evs[0].grace_secs, Some(60));
        assert_eq!(n_evs[1].reason_kind, ReleaseReason::ManualStop);
        assert_eq!(n_evs[1].instance_id, "b200-inst");

        shutdown.shutdown();
        task.await.unwrap().unwrap();
        server.await.unwrap();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn provider_hub_handle_prepare_reload_exits_without_reconnecting() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = std::env::temp_dir().join(format!(
            "gpu-switch-provider-hub-reload-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let sock = dir.join("hub-reload.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();

        let accept_count = Arc::new(AtomicUsize::new(0));
        let accept_count_srv = Arc::clone(&accept_count);
        let saw_reload_grace = Arc::new(StdMutex::new(Vec::<Option<u64>>::new()));
        let saw_reload_srv = Arc::clone(&saw_reload_grace);
        let (stop_srv_tx, mut stop_srv_rx) = watch::channel(false);

        let server = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = stop_srv_rx.changed() => {
                        if *stop_srv_rx.borrow() {
                            break;
                        }
                        continue;
                    }
                    res = listener.accept() => res,
                };
                let Ok((stream, _)) = accepted else { break };
                accept_count_srv.fetch_add(1, Ordering::SeqCst);
                let saw_reload_conn = Arc::clone(&saw_reload_srv);
                tokio::spawn(async move {
                    let (r, mut w) = stream.into_split();
                    let mut reader = BufReader::new(r);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let hs = serde_json::json!({
                        "ok": true,
                        "external_gpu_protocol": EXTERNAL_GPU_PROTOCOL,
                    });
                    let _ = w.write_all(format!("{hs}\n").as_bytes()).await;
                    let _ = w.flush().await;

                    loop {
                        line.clear();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            break;
                        }
                        let cmd: ProviderCmd = serde_json::from_str(line.trim()).unwrap();
                        let ack = match cmd {
                            ProviderCmd::RegisterGpu(reg) => ProviderEvent::Ack {
                                op: "register_gpu".into(),
                                gpu_id: Some(reg.gpu_id),
                                ok: true,
                                error: None,
                            },
                            ProviderCmd::PrepareReload { grace_secs } => {
                                saw_reload_conn.lock().unwrap().push(grace_secs);
                                if grace_secs == Some(0) {
                                    ProviderEvent::Ack {
                                        op: "prepare_reload".into(),
                                        gpu_id: None,
                                        ok: false,
                                        error: Some("grace_secs must be in 1..=120".into()),
                                    }
                                } else {
                                    ProviderEvent::Ack {
                                        op: "prepare_reload".into(),
                                        gpu_id: None,
                                        ok: true,
                                        error: None,
                                    }
                                }
                            }
                            other => ProviderEvent::Ack {
                                op: other.op_name().into(),
                                gpu_id: None,
                                ok: true,
                                error: None,
                            },
                        };
                        if w.write_all(
                            format!("{}\n", serde_json::to_string(&ack).unwrap()).as_bytes(),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                        let _ = w.flush().await;
                    }
                });
            }
        });

        let mut hub = ProviderHub::new(
            ProviderHubConfig::new(ProviderSessionConfig::new(&sock, "opsec"))
                .reconnect_backoff(Duration::from_millis(20), Duration::from_millis(50)),
        );
        hub.add_backend(Arc::new(RecordingBackend {
            name: "vast".into(),
            releases: StdMutex::new(Vec::new()),
        }))
        .unwrap();
        let handle = hub.handle();
        let mut conn_rx = handle.connected_watch();
        let hub_task = tokio::spawn(hub.run());

        tokio::time::timeout(Duration::from_secs(5), async {
            while !*conn_rx.borrow() {
                conn_rx.changed().await.unwrap();
            }
        })
        .await
        .unwrap();

        let reg = ExternalGpuRegistration::untrusted_opsec(
            "vast-reload:0",
            "vast",
            "reload",
            0,
            "NVIDIA H100",
            [9, 0],
            80u64 << 30,
            serde_json::json!({"host": "10.0.0.9"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        handle.register_gpu(reg.clone()).await.unwrap();

        // Rejected prepare_reload returns CommandRejected and keeps hub connected.
        let err = handle.prepare_reload(Some(0)).await.unwrap_err();
        assert!(
            matches!(err, ProviderError::CommandRejected { ref op, .. } if op == "prepare_reload"),
            "unexpected error: {err:?}"
        );
        assert!(handle.is_connected());

        // Valid prepare_reload gets Ack, blocks further writes on old session, and exits hub cleanly.
        handle.prepare_reload(Some(25)).await.unwrap();
        assert!(matches!(
            handle
                .update_gpu_telemetry(ExternalGpuTelemetryUpdate::for_gpu("vast-reload:0"))
                .await,
            Err(ProviderError::Disconnected(_))
        ));
        assert!(matches!(
            handle.register_gpu(reg).await,
            Err(ProviderError::Disconnected(_))
        ));

        tokio::time::timeout(Duration::from_secs(5), hub_task)
            .await
            .expect("hub.run must exit promptly after prepare_reload")
            .unwrap()
            .unwrap();

        // Wait longer than reconnect backoff and verify no reconnect occurred.
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(accept_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            *saw_reload_grace.lock().unwrap(),
            vec![Some(0), Some(25)]
        );

        let _ = stop_srv_tx.send(true);
        server.await.unwrap();
        let _ = std::fs::remove_file(&sock);
    }
}
