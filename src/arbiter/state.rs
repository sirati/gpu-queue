//! What the proxy shares with the NInfer supervisor: whether requests may go
//! upstream, which model is loaded/queued, per-model in-flight/held demand,
//! live `gpu-switch` status, and the abort epoch for drain timeouts.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use crate::arbiter::config::ArbiterConfig;
use crate::protocol::{
    now_unix, ArbiterModelDemand, LocalModelCapabilities, LocalModelCatalogEntry,
    LocalModelServingDetail, LocalModelServingState,
};

pub struct CachedResponse {
    pub status: hyper::StatusCode,
    pub headers: hyper::HeaderMap,
    pub body: bytes::Bytes,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SwitchServeStatus {
    pub serve_wanted: bool,
    pub on_demand: bool,
    pub phase: String,
    pub active_model: Option<String>,
    pub queued_model: Option<String>,
    pub queue_position: Option<usize>,
    pub reason: Option<String>,
    pub estimated_start_at: Option<f64>,
}

impl Default for SwitchServeStatus {
    fn default() -> Self {
        Self {
            serve_wanted: false,
            on_demand: false,
            phase: "OFF".into(),
            active_model: None,
            queued_model: None,
            queue_position: None,
            reason: None,
            estimated_start_at: None,
        }
    }
}

#[derive(Default)]
pub struct Inner {
    /// Proxy may forward upstream: NInfer is serving under a live grant.
    pub ready: bool,
    /// True once `Stop` has begun draining in-flight requests.
    pub draining: bool,
    /// Currently starting, serving, or draining model ID (None when idle or legacy mode).
    pub active_model: Option<String>,
    pub in_flight: usize,
    pub in_flight_by_model: BTreeMap<String, usize>,
    pub held: usize,
    pub held_by_model: BTreeMap<String, usize>,
    pub held_oldest_by_model: BTreeMap<String, f64>,
    pub abort_epoch: u64,
    pub ninfer_pid: Option<u32>,
    pub link_attached: bool,
    pub switch_status: SwitchServeStatus,
}

pub struct Shared {
    pub config: ArbiterConfig,
    inner: Mutex<Inner>,
    bump: watch::Sender<u64>,
    abort: watch::Sender<u64>,
    pub models_cache: Mutex<Option<CachedResponse>>,
}

impl Shared {
    pub fn new(config: ArbiterConfig) -> Arc<Shared> {
        Arc::new(Shared {
            config,
            inner: Mutex::new(Inner::default()),
            bump: watch::channel(0).0,
            abort: watch::channel(0).0,
            models_cache: Mutex::new(None),
        })
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.bump.subscribe()
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut g)
    }

    pub fn update<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        let r = self.with(f);
        self.bump.send_modify(|v| *v = v.wrapping_add(1));
        r
    }

    pub fn set_ready(&self, ready: bool) {
        self.update(|i| {
            i.ready = ready;
            if ready {
                i.draining = false;
            }
        });
    }

    pub fn set_starting(&self, model: Option<String>) {
        self.update(|i| {
            i.ready = false;
            i.draining = false;
            i.active_model = model;
        });
    }

    pub fn set_serving(&self, model: Option<String>) {
        self.update(|i| {
            i.ready = true;
            i.draining = false;
            i.active_model = model;
        });
    }

    pub fn set_draining(&self) {
        self.update(|i| {
            i.ready = false;
            i.draining = true;
        });
    }

    pub fn set_idle(&self) {
        self.update(|i| {
            i.ready = false;
            i.draining = false;
            i.active_model = None;
        });
    }

    pub fn set_link_attached(&self, attached: bool) {
        self.update(|i| i.link_attached = attached);
    }

    pub fn set_switch_status(&self, status: SwitchServeStatus) {
        self.update(|i| i.switch_status = status);
    }

    pub async fn wait_idle(&self) {
        let mut rx = self.bump.subscribe();
        loop {
            rx.borrow_and_update();
            if self.with(|i| i.in_flight == 0) {
                return;
            }
            let _ = rx.changed().await;
        }
    }

    pub fn try_enter(self: &Arc<Self>) -> Option<InFlight> {
        self.try_enter_model(None)
    }

    pub fn try_enter_model(self: &Arc<Self>, model: Option<&str>) -> Option<InFlight> {
        let model_owned = model.map(str::to_string);
        let epoch = self.with(|i| {
            if !i.ready || i.draining {
                return None;
            }
            if let Some(req_model) = model {
                if i.active_model.as_deref() != Some(req_model) {
                    return None;
                }
            }
            i.in_flight += 1;
            if let Some(ref m) = model_owned {
                *i.in_flight_by_model.entry(m.clone()).or_default() += 1;
            }
            Some(i.abort_epoch)
        })?;
        self.bump.send_modify(|v| *v = v.wrapping_add(1));
        Some(InFlight {
            shared: self.clone(),
            epoch,
            model: model_owned,
        })
    }

    /// Wait until NInfer is serving (the requested model when `model` is `Some`), then count
    /// the caller as in flight.
    pub async fn enter(self: &Arc<Self>) -> InFlight {
        self.enter_model(None).await
    }

    pub async fn enter_model(self: &Arc<Self>, model: Option<String>) -> InFlight {
        if let Some(g) = self.try_enter_model(model.as_deref()) {
            return g;
        }
        self.update(|i| {
            i.held += 1;
            if let Some(ref m) = model {
                let count = i.held_by_model.entry(m.clone()).or_default();
                *count += 1;
                i.held_oldest_by_model
                    .entry(m.clone())
                    .or_insert_with(now_unix);
            }
        });
        let _held = Held {
            shared: self.clone(),
            model: model.clone(),
        };
        let mut rx = self.bump.subscribe();
        loop {
            rx.borrow_and_update();
            if let Some(g) = self.try_enter_model(model.as_deref()) {
                return g;
            }
            let _ = rx.changed().await;
        }
    }

    /// Make every request currently in flight give up its upstream exchange.
    pub fn abort_in_flight(&self) {
        // Under the lock, so an entry never pairs a new epoch with the old watch value.
        self.with(|i| {
            i.abort_epoch += 1;
            self.abort.send_replace(i.abort_epoch);
        });
    }

    /// Snapshot of per-model demand to report to `gpu-switch` over `ArbiterEvent::Demand`.
    pub fn demand_snapshot(&self) -> Vec<ArbiterModelDemand> {
        self.with(|i| {
            let mut models = std::collections::BTreeSet::<String>::new();
            for (m, &c) in &i.held_by_model {
                if c > 0 {
                    models.insert(m.clone());
                }
            }
            for (m, &c) in &i.in_flight_by_model {
                if c > 0 {
                    models.insert(m.clone());
                }
            }
            // In legacy single-model mode without explicit `models` catalog, still report demand
            // under the fallback model ID if any request is held/in-flight.
            if models.is_empty() && (i.held > 0 || i.in_flight > 0) {
                let fallback = self
                    .config
                    .ninfer
                    .default_model_id()
                    .map(str::to_string)
                    .unwrap_or_else(|| self.config.ninfer.legacy_model_id());
                return vec![ArbiterModelDemand {
                    model: fallback,
                    held_requests: i.held,
                    in_flight_requests: i.in_flight,
                    oldest_wait_unix: (i.held > 0).then(now_unix),
                }];
            }
            models
                .into_iter()
                .map(|m| {
                    let held_requests = i.held_by_model.get(&m).copied().unwrap_or(0);
                    let in_flight_requests = i.in_flight_by_model.get(&m).copied().unwrap_or(0);
                    let oldest_wait_unix = if held_requests > 0 {
                        i.held_oldest_by_model.get(&m).copied()
                    } else {
                        None
                    };
                    ArbiterModelDemand {
                        model: m,
                        held_requests,
                        in_flight_requests,
                        oldest_wait_unix,
                    }
                })
                .collect()
        })
    }

    /// Builds the provider-owned `/v1/models` JSON payload with live `serving_state` and
    /// `serving_detail` for every configured model (or a single synthesized entry in legacy mode).
    pub fn catalog_json(&self) -> serde_json::Value {
        let data: Vec<LocalModelCatalogEntry> = self.with(|i| {
            let sw = &i.switch_status;
            let entries_for = |id: &str,
                               display_name: String,
                               created_at: String,
                               context_length: Option<u64>,
                               max_output_tokens: Option<u64>,
                               aliases: Vec<String>,
                               api_formats: Vec<String>,
                               capabilities: LocalModelCapabilities|
             -> LocalModelCatalogEntry {
                let in_flight_requests = if self.config.ninfer.has_catalog() {
                    i.in_flight_by_model.get(id).copied().unwrap_or(0)
                } else {
                    i.in_flight
                };
                let held_requests = if self.config.ninfer.has_catalog() {
                    i.held_by_model.get(id).copied().unwrap_or(0)
                } else {
                    i.held
                };
                let is_active = if self.config.ninfer.has_catalog() {
                    i.active_model.as_deref() == Some(id)
                } else {
                    i.ready || i.draining || i.ninfer_pid.is_some()
                };
                let is_switch_active = sw.active_model.as_deref() == Some(id)
                    || (!self.config.ninfer.has_catalog()
                        && matches!(sw.phase.as_str(), "STARTING" | "SERVING" | "DRAINING"));
                let is_switch_queued = sw.queued_model.as_deref() == Some(id)
                    || (!self.config.ninfer.has_catalog()
                        && matches!(
                            sw.phase.as_str(),
                            "WAITING_GPU" | "SWITCHING_TO_NINFER" | "LINGERING"
                        ));

                let (serving_state, detail) = if i.ready && !i.draining && is_active {
                    (
                        LocalModelServingState::Serving,
                        LocalModelServingDetail {
                            phase: "SERVING".into(),
                            reason: "Model loaded and serving requests".into(),
                            queue_position: None,
                            in_flight_requests,
                            held_requests,
                            estimated_start_at: None,
                        },
                    )
                } else if i.draining && is_active {
                    let state = if held_requests > 0 {
                        LocalModelServingState::Queued
                    } else {
                        LocalModelServingState::Inactive
                    };
                    (
                        state,
                        LocalModelServingDetail {
                            phase: "DRAINING".into(),
                            reason: "Draining in-flight requests before releasing local GPU".into(),
                            queue_position: None,
                            in_flight_requests,
                            held_requests,
                            estimated_start_at: None,
                        },
                    )
                } else if (!i.ready && is_active)
                    || (is_switch_active && sw.phase == "STARTING")
                {
                    (
                        LocalModelServingState::Queued,
                        LocalModelServingDetail {
                            phase: "STARTING".into(),
                            reason: "Loading model weights onto local GPU".into(),
                            queue_position: Some(0),
                            in_flight_requests,
                            held_requests,
                            estimated_start_at: sw
                                .estimated_start_at
                                .and_then(crate::local_time::utc_rfc3339),
                        },
                    )
                } else if held_requests > 0 || is_switch_queued {
                    let other_active = i
                        .active_model
                        .as_deref()
                        .filter(|cur| *cur != id)
                        .or_else(|| sw.active_model.as_deref().filter(|cur| *cur != id));
                    let sw_eta = sw
                        .estimated_start_at
                        .and_then(crate::local_time::utc_rfc3339);
                    let (phase, reason, queue_position, estimated_start_at) =
                        if let Some(other) = other_active {
                            (
                                "SWITCHING_MODEL".to_string(),
                                format!("Waiting to switch local GPU from {other} to {id}"),
                                sw.queue_position.or(Some(1)),
                                sw_eta,
                            )
                        } else if !i.link_attached {
                            (
                                "WAITING_SWITCH".to_string(),
                                "Waiting for gpu-switch link".to_string(),
                                None,
                                None,
                            )
                        } else {
                            let phase = if matches!(sw.phase.as_str(), "OFF" | "RUNNING_JOBS") {
                                "WAITING_GPU".to_string()
                            } else {
                                sw.phase.clone()
                            };
                            let reason = sw
                                .reason
                                .clone()
                                .unwrap_or_else(|| "Queued for local GPU".to_string());
                            (phase, reason, sw.queue_position, sw_eta)
                        };
                    (
                        LocalModelServingState::Queued,
                        LocalModelServingDetail {
                            phase,
                            reason,
                            queue_position,
                            in_flight_requests,
                            held_requests,
                            estimated_start_at,
                        },
                    )
                } else {
                    let phase = if !i.link_attached {
                        "DISCONNECTED".to_string()
                    } else if i.active_model.is_some() {
                        "INACTIVE".to_string()
                    } else if sw.phase == "RUNNING_JOBS" {
                        "RUNNING_JOBS".to_string()
                    } else {
                        "OFF".to_string()
                    };
                    let reason = if sw.on_demand || sw.serve_wanted {
                        "No active requests; model will queue on demand".to_string()
                    } else {
                        "No active requests; serving is currently off".to_string()
                    };
                    (
                        LocalModelServingState::Inactive,
                        LocalModelServingDetail {
                            phase,
                            reason,
                            queue_position: None,
                            in_flight_requests,
                            held_requests,
                            estimated_start_at: None,
                        },
                    )
                };

                LocalModelCatalogEntry {
                    id: id.to_string(),
                    kind: "model".into(),
                    object: "model".into(),
                    display_name,
                    created_at,
                    context_length,
                    max_output_tokens,
                    aliases,
                    api_formats,
                    capabilities,
                    serving_state,
                    serving_detail: detail,
                }
            };

            if self.config.ninfer.has_catalog() {
                self.config
                    .ninfer
                    .models
                    .iter()
                    .map(|m| {
                        entries_for(
                            &m.id,
                            m.display_name(),
                            m.created_at().to_string(),
                            m.context_length,
                            m.max_output_tokens,
                            m.aliases.clone(),
                            m.api_formats.clone(),
                            m.capabilities.clone(),
                        )
                    })
                    .collect()
            } else {
                let id = self.config.ninfer.legacy_model_id();
                vec![entries_for(
                    &id,
                    id.clone(),
                    "2026-01-01T00:00:00Z".into(),
                    None,
                    None,
                    Vec::new(),
                    vec!["anthropic".into()],
                    LocalModelCapabilities::default(),
                )]
            }
        });

        let first_id = data.first().map(|m| m.id.clone());
        let last_id = data.last().map(|m| m.id.clone());
        serde_json::json!({
            "object": "list",
            "data": data,
            "has_more": false,
            "first_id": first_id,
            "last_id": last_id,
        })
    }
}

pub struct InFlight {
    shared: Arc<Shared>,
    epoch: u64,
    model: Option<String>,
}

impl InFlight {
    /// Resolves once [`Shared::abort_in_flight`] ran after this request entered.
    pub async fn aborted(&self) {
        let mut rx = self.shared.abort.subscribe();
        if rx.wait_for(|e| *e != self.epoch).await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.shared.update(|i| {
            i.in_flight = i.in_flight.saturating_sub(1);
            if let Some(ref m) = self.model {
                if let Some(c) = i.in_flight_by_model.get_mut(m) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        i.in_flight_by_model.remove(m);
                    }
                }
            }
        });
    }
}

struct Held {
    shared: Arc<Shared>,
    model: Option<String>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.shared.update(|i| {
            i.held = i.held.saturating_sub(1);
            if let Some(ref m) = self.model {
                if let Some(c) = i.held_by_model.get_mut(m) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        i.held_by_model.remove(m);
                        i.held_oldest_by_model.remove(m);
                    }
                }
            }
        });
    }
}
