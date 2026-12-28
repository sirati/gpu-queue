use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::protocol::LocalModelCapabilities;
pub use crate::switch::config::secs;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArbiterConfig {
    pub proxy: ProxyConfig,
    pub ninfer: NinferConfig,
    /// gpu-switch's container socket.
    pub switch_socket: PathBuf,
    #[serde(default = "d_reconnect_initial")]
    pub reconnect_initial_secs: f64,
    #[serde(default = "d_reconnect_max")]
    pub reconnect_max_secs: f64,
    /// NInfer keeps serving this long after the link drops (a restart of
    /// gpu-switch); then it is stopped: no NInfer without a live grant.
    #[serde(default = "d_link_grace")]
    pub link_grace_secs: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProxyConfig {
    /// A TCP listener with the whole API (tests, manual runs).
    #[serde(default)]
    pub listen: Option<SocketAddr>,
    /// Unix socket listeners, each with its own policy.
    #[serde(default)]
    pub listeners: Vec<Listener>,
    #[serde(default = "d_keepalive")]
    pub keepalive_interval_secs: f64,
}

/// A unix socket of the proxy: the `LISTEN_FDNAMES` fd of `name` (systemd),
/// otherwise `path`, bound here.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Listener {
    pub name: String,
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// Octal mode of a socket bound here (default 0660); who reaches it is
    /// then up to its directory.
    #[serde(default)]
    pub mode: Option<String>,
    /// Anthropic Messages only: `POST /v1/messages`, `POST
    /// /v1/messages/count_tokens` and `GET /v1/models`; anything else is 404.
    #[serde(default)]
    pub messages_only: bool,
}

/// One configured local model served by `gpu-arbiter`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModelConfig {
    pub id: String,
    pub path: PathBuf,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default = "d_api_formats")]
    pub api_formats: Vec<String>,
    #[serde(default)]
    pub capabilities: LocalModelCapabilities,
    /// Optional per-model extra arguments appended after `ninfer.args`.
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional per-model profile table overriding `ninfer.profiles`.
    #[serde(default)]
    pub profiles: Option<BTreeMap<String, Vec<String>>>,
    /// Optional per-model default profile when `gpu-switch` does not override it.
    #[serde(default)]
    pub default_profile: Option<String>,
}

impl LocalModelConfig {
    pub fn display_name(&self) -> String {
        self.display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.id.clone())
    }

    pub fn created_at(&self) -> &str {
        self.created_at
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("2026-01-01T00:00:00Z")
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NinferConfig {
    pub executable: PathBuf,
    /// Legacy single-model path. Optional when `models` is non-empty.
    #[serde(default)]
    pub model: Option<PathBuf>,
    /// Multi-model catalog owned by `gpu-arbiter` and served via `GET /v1/models`.
    #[serde(default)]
    pub models: Vec<LocalModelConfig>,
    /// Default model ID when `models` is non-empty (defaults to `models[0].id`).
    #[serde(default)]
    pub default_model: Option<String>,
    pub port: u16,
    #[serde(default)]
    pub args: Vec<String>,
    /// Profile name -> extra args; the daemon names the profile in `start`.
    #[serde(default)]
    pub profiles: BTreeMap<String, Vec<String>>,
    #[serde(default = "d_health_poll")]
    pub health_poll_interval_secs: f64,
    #[serde(default = "d_startup_timeout")]
    pub startup_timeout_secs: f64,
    #[serde(default = "d_stop_timeout")]
    pub stop_timeout_secs: f64,
}

impl NinferConfig {
    pub fn has_catalog(&self) -> bool {
        !self.models.is_empty()
    }

    pub fn default_model_id(&self) -> Option<&str> {
        if self.models.is_empty() {
            return None;
        }
        self.default_model
            .as_deref()
            .filter(|id| !id.is_empty())
            .or_else(|| self.models.first().map(|m| m.id.as_str()))
    }

    pub fn find_model(&self, id: &str) -> Option<&LocalModelConfig> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Resolves a client-requested model string against the configured catalog.
    /// Returns `Ok(None)` in legacy single-model mode (`models` empty).
    /// Returns `Ok(Some(model))` on exact `id` or `aliases` match (or default when omitted).
    /// Returns `Err` when `models` is configured and `requested` matches no configured model/alias.
    pub fn resolve_model(&self, requested: Option<&str>) -> Result<Option<&LocalModelConfig>, String> {
        if self.models.is_empty() {
            return Ok(None);
        }
        let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            let def = self
                .default_model_id()
                .and_then(|id| self.find_model(id))
                .or_else(|| self.models.first())
                .ok_or_else(|| "no local models configured".to_string())?;
            return Ok(Some(def));
        };
        if let Some(m) = self.models.iter().find(|m| m.id == req) {
            return Ok(Some(m));
        }
        if let Some(m) = self
            .models
            .iter()
            .find(|m| m.aliases.iter().any(|a| a == req))
        {
            return Ok(Some(m));
        }
        let known: Vec<&str> = self.models.iter().map(|m| m.id.as_str()).collect();
        Err(format!(
            "unknown local model {req:?}; available models: [{}]",
            known.join(", ")
        ))
    }

    /// Fallback single-model label when `models` is empty (derived from `model` filename stem).
    pub fn legacy_model_id(&self) -> String {
        self.model
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("local")
            .to_string()
    }
}

fn d_api_formats() -> Vec<String> {
    vec!["anthropic".into()]
}
fn d_reconnect_initial() -> f64 {
    1.0
}
fn d_reconnect_max() -> f64 {
    30.0
}
fn d_link_grace() -> f64 {
    30.0
}
fn d_keepalive() -> f64 {
    5.0
}
fn d_health_poll() -> f64 {
    1.0
}
fn d_startup_timeout() -> f64 {
    1800.0
}
fn d_stop_timeout() -> f64 {
    120.0
}

impl Listener {
    pub fn socket_mode(&self) -> Result<Option<u32>, String> {
        match &self.mode {
            None => Ok(None),
            Some(m) => match u32::from_str_radix(m, 8) {
                Ok(v) if v <= 0o777 => Ok(Some(v)),
                _ => Err(format!(
                    "proxy listener {}: mode {m:?} is not an octal mode",
                    self.name
                )),
            },
        }
    }
}

impl ArbiterConfig {
    pub fn load(path: &Path) -> Result<ArbiterConfig, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        let c: ArbiterConfig =
            serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", path.display()))?;
        for (name, v) in [
            ("reconnect_initial_secs", c.reconnect_initial_secs),
            ("reconnect_max_secs", c.reconnect_max_secs),
            ("link_grace_secs", c.link_grace_secs),
            (
                "proxy.keepalive_interval_secs",
                c.proxy.keepalive_interval_secs,
            ),
            (
                "ninfer.health_poll_interval_secs",
                c.ninfer.health_poll_interval_secs,
            ),
            ("ninfer.startup_timeout_secs", c.ninfer.startup_timeout_secs),
            ("ninfer.stop_timeout_secs", c.ninfer.stop_timeout_secs),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be a non-negative number"));
            }
        }
        if c.proxy.keepalive_interval_secs == 0.0 || c.ninfer.health_poll_interval_secs == 0.0 {
            return Err("poll/keepalive intervals must be > 0".into());
        }
        if c.proxy.listen.is_none() && c.proxy.listeners.is_empty() {
            return Err("proxy: no listen address and no listeners".into());
        }
        if c.ninfer.model.is_none() && c.ninfer.models.is_empty() {
            return Err("ninfer: set either model or non-empty models".into());
        }
        let mut seen = HashSet::new();
        for m in &c.ninfer.models {
            if m.id.trim().is_empty() {
                return Err("ninfer.models[].id must be non-empty".into());
            }
            if !seen.insert(m.id.as_str()) {
                return Err(format!("duplicate ninfer model id/alias {:?}", m.id));
            }
            for alias in &m.aliases {
                if alias.trim().is_empty() {
                    return Err(format!("ninfer model {:?} has empty alias", m.id));
                }
                if !seen.insert(alias.as_str()) {
                    return Err(format!("duplicate ninfer model id/alias {:?}", alias));
                }
            }
        }
        if let Some(def) = c.ninfer.default_model.as_deref() {
            if !c.ninfer.models.iter().any(|m| m.id == def) {
                return Err(format!(
                    "ninfer.default_model {def:?} is not listed in ninfer.models"
                ));
            }
        }
        for l in &c.proxy.listeners {
            l.socket_mode()?;
        }
        Ok(c)
    }
}
