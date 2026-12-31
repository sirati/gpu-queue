//! Machine-scoped external GPU rental governance supervisor (`(provider, instance_id)`).
//!
//! Enforces idle timeouts, idle warnings via T3's Emergency Worker API with a rotating
//! anti-habituation bank of message templates, bounded idle extensions (1..=600 s hard cap)
//! with >50% idle re-alerting, launch-anchored max-runtime deadlines, and deduplicated
//! machine-scoped `ProviderEvent::ReleaseRental` teardown across multi-GPU instances.

use std::collections::{BTreeMap, HashSet};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::protocol::{
    ExternalGpuRegistration, ExternalGpuState, JobState, ProviderEvent, ReleaseReason,
};
use crate::switch::daemon::Daemon;
use crate::switch::external::ExternalGpu;
use crate::switch::state::{Side, State};

/// Default idle auto-teardown timeout for untrusted or metered flexible rentals (10 minutes).
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 600;
/// Default idle warning lead threshold (2 minutes; auto-clamped to `min(120, idle_timeout / 2)`).
pub const DEFAULT_IDLE_WARN_SECS: u64 = 120;
/// Default idle warning threshold in warn-only mode (`idle_timeout_secs = 0`) on metered/untrusted machines (5 minutes).
pub const DEFAULT_WARN_ONLY_IDLE_SECS: u64 = 300;
/// Default repeat interval between warn-only idle alerts (30 minutes).
pub const DEFAULT_IDLE_WARN_REPEAT_SECS: u64 = 1800;
/// Hard upper bound on any single `extend-idle` call (10 minutes).
pub const MAX_IDLE_EXTENSION_SECS: u64 = 600;
/// Default acknowledgment timeout sent to T3's Emergency Worker API.
pub const DEFAULT_ACK_TIMEOUT_SECS: u64 = 90;
/// Graceful shutdown window on max-runtime expiry before issuing a forced `ReleaseRental`
/// for short rentals (`max_runtime_secs < LONG_RENTAL_MAX_RUNTIME_THRESHOLD_SECS`).
pub const MAX_RUNTIME_RELEASE_GRACE_SECS: u64 = 60;
/// `max_runtime_secs` threshold (1 hour) at or above which rentals default to
/// [`LONG_RENTAL_MAX_RUNTIME_GRACE_SECS`] unless `max_runtime_grace_secs` is explicitly set.
pub const LONG_RENTAL_MAX_RUNTIME_THRESHOLD_SECS: u64 = 3600;
/// Default graceful shutdown window on max-runtime expiry for long-lived rentals (10 minutes),
/// giving active jobs time to finish a shard and flush checkpoints or throttled rsync.
pub const LONG_RENTAL_MAX_RUNTIME_GRACE_SECS: u64 = 600;
/// Default graceful shutdown window on manual `gpu-run rental stop` without `--force`.
pub const MANUAL_STOP_DEFAULT_GRACE_SECS: u64 = 30;

const IDLE_TEMPLATE_COUNT: usize = 12;
const WARN_ONLY_TEMPLATE_COUNT: usize = 6;
const DEADLINE_TEMPLATE_COUNT: usize = 6;
const RECENT_CONSUMER_TTL_SECS: f64 = 86_400.0;
const MAX_RECENT_CONSUMERS: usize = 8;
const MAX_FALLBACK_RECENT_CONSUMERS: usize = 3;
/// Maximum number of distinct normalized `gpu_class` keys retained in `State::recent_external_consumers`.
pub const MAX_RECENT_CONSUMER_CLASSES: usize = 64;

/// Side-scoped record of a non-owner top-level consumer thread that recently ran an external GPU job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecentConsumer {
    pub side: Side,
    pub thread_id: String,
    pub last_seen: f64,
}

/// Persisted machine-scoped governance state keyed by `(provider, instance_id)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineGovernance {
    pub provider: String,
    pub instance_id: String,
    #[serde(default)]
    pub owner_agent_id: Option<String>,
    /// Earliest known machine start timestamp (`provision_started_at`, `rented_since`, `registered_at`).
    pub launch_at: f64,
    #[serde(default)]
    pub max_runtime_secs: Option<u64>,
    #[serde(default)]
    pub max_runtime_grace_secs: Option<u64>,
    #[serde(default)]
    pub deadline_at: Option<f64>,
    /// Effective idle auto-teardown timeout (`None` disables idle timeout).
    #[serde(default)]
    pub idle_timeout_secs: Option<u64>,
    /// Optional provider-configured idle warning threshold.
    #[serde(default)]
    pub idle_warn_secs: Option<u64>,
    /// Optional provider-configured repeat interval (seconds) for warn-only idle alerts.
    /// `Some(0)` disables repeats (warn once per continuous idle episode).
    #[serde(default)]
    pub idle_warn_repeat_secs: Option<u64>,
    /// Provider-configured Tier B consumer T3 agent/thread IDs to notify when this machine sits idle.
    #[serde(default)]
    pub idle_notify_agents: Vec<String>,
    /// True when the machine is untrusted or has billing configured (enables warn-only default and Tier C fallback).
    #[serde(default)]
    pub metered_or_untrusted: bool,
    #[serde(default)]
    pub observe_only: bool,
    /// Becomes `true` only once at least one slot on `(provider, instance_id)` reaches `Ready`.
    #[serde(default)]
    pub ready_observed: bool,
    /// Wall timestamp when the current continuous idle episode began (`None` when busy or provisioning).
    #[serde(default)]
    pub idle_since: Option<f64>,
    #[serde(default)]
    pub idle_warned: bool,
    /// Wall timestamp of the most recent warn-only idle alert in the current continuous idle episode.
    #[serde(default)]
    pub last_idle_warn_at: Option<f64>,
    /// Number of warn-only idle alerts fired in the current continuous idle episode.
    #[serde(default)]
    pub idle_warn_count: u32,
    /// Distinct raw T3 consumer thread IDs notified during the current continuous idle episode (cleared on `is_busy`).
    #[serde(default)]
    pub idle_episode_consumer_notified: Vec<String>,
    /// True once at least one Tier A durable subscription notified a consumer during the current idle episode.
    #[serde(default)]
    pub tier_a_notified_this_episode: bool,
    /// Per-consumer-thread cooldown timestamps for Tier B/C notifications on this machine.
    #[serde(default)]
    pub consumer_last_notified: BTreeMap<String, f64>,
    /// Most-recent-first side-scoped non-owner top-level consumer threads that ran jobs on this machine
    /// (bounded to `MAX_RECENT_CONSUMERS`, 24h TTL).
    #[serde(default)]
    pub recent_consumer_agents: Vec<RecentConsumer>,
    /// Expiry timestamp of an active manual `extend-idle` window.
    #[serde(default)]
    pub idle_extended_until: Option<f64>,
    /// Bounded auto-release deadline after a >50% idle extension warning.
    #[serde(default)]
    pub post_ext_release_at: Option<f64>,
    #[serde(default)]
    pub extension_count: u32,
    #[serde(default)]
    pub ext_window_start: Option<f64>,
    #[serde(default)]
    pub ext_window_secs: f64,
    #[serde(default)]
    pub ext_window_busy_secs: f64,
    #[serde(default)]
    pub ext_window_idle_secs: f64,
    #[serde(default)]
    pub ext_realerted: bool,
    #[serde(default)]
    pub idle_release_sent: bool,
    #[serde(default)]
    pub deadline_warned: bool,
    #[serde(default)]
    pub deadline_release_sent: bool,
    #[serde(default)]
    pub deadline_release_at: Option<f64>,
    #[serde(default)]
    pub deadline_force_sent: bool,
    #[serde(default)]
    pub last_tick_ts: Option<f64>,
    #[serde(default)]
    pub emergency_seq: u64,
    #[serde(default)]
    pub message_variant_idx: usize,
}

impl MachineGovernance {
    /// Computes the effective idle warning threshold:
    /// - `idle_warn_secs == Some(0)` explicitly disables idle warnings (`None`).
    /// - With auto-teardown (`idle_timeout_secs` enabled), clamps warning strictly below `idle_timeout_secs`.
    /// - In warn-only mode (`idle_timeout_secs` disabled / `None`), uses explicit `idle_warn_secs`,
    ///   or `DEFAULT_WARN_ONLY_IDLE_SECS` (`300`s) on metered/untrusted machines, else `None`.
    pub fn effective_idle_warn_secs(&self) -> Option<u64> {
        if self.idle_warn_secs == Some(0) {
            return None;
        }
        if let Some(timeout) = self.idle_timeout_secs.filter(|&t| t > 0) {
            let default_warn = DEFAULT_IDLE_WARN_SECS.min(timeout / 2);
            let clamped = self
                .idle_warn_secs
                .unwrap_or(default_warn)
                .min(timeout.saturating_sub(1));
            return Some(clamped);
        }
        if let Some(w) = self.idle_warn_secs {
            Some(w)
        } else if self.metered_or_untrusted {
            Some(DEFAULT_WARN_ONLY_IDLE_SECS)
        } else {
            None
        }
    }

    /// Computes the effective repeat interval (seconds) for warn-only idle alerts:
    /// - `Some(0)` -> `None` (warn once per continuous idle episode).
    /// - `Some(r)` -> `Some(r)`.
    /// - `None` -> `Some(DEFAULT_IDLE_WARN_REPEAT_SECS.max(effective_idle_warn_secs().unwrap_or(DEFAULT_WARN_ONLY_IDLE_SECS)))`.
    pub fn effective_idle_warn_repeat_secs(&self) -> Option<u64> {
        match self.idle_warn_repeat_secs {
            Some(0) => None,
            Some(r) => Some(r),
            None => Some(
                DEFAULT_IDLE_WARN_REPEAT_SECS
                    .max(self.effective_idle_warn_secs().unwrap_or(DEFAULT_WARN_ONLY_IDLE_SECS)),
            ),
        }
    }

    /// Computes the effective graceful shutdown window (seconds) on `max_runtime_secs` expiry:
    /// explicit `max_runtime_grace_secs` (when > 0), else `LONG_RENTAL_MAX_RUNTIME_GRACE_SECS`
    /// (`600`s) when `max_runtime_secs >= LONG_RENTAL_MAX_RUNTIME_THRESHOLD_SECS` (`3600`s),
    /// else `MAX_RUNTIME_RELEASE_GRACE_SECS` (`60`s).
    pub fn effective_max_runtime_grace_secs(&self) -> u64 {
        if let Some(secs) = self.max_runtime_grace_secs.filter(|&s| s > 0) {
            return secs.min(crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS);
        }
        if self
            .max_runtime_secs
            .is_some_and(|s| s >= LONG_RENTAL_MAX_RUNTIME_THRESHOLD_SECS)
        {
            LONG_RENTAL_MAX_RUNTIME_GRACE_SECS
        } else {
            MAX_RUNTIME_RELEASE_GRACE_SECS
        }
    }

    /// Computes the warning lead time (seconds) before `deadline_at`.
    pub fn deadline_warn_lead_secs(&self) -> Option<f64> {
        let deadline = self.deadline_at?;
        let span = self
            .max_runtime_secs
            .map(|s| s as f64)
            .unwrap_or_else(|| (deadline - self.launch_at).max(1.0));
        if span >= 120.0 {
            Some(300.0_f64.min((span * 0.2).max(60.0)))
        } else {
            Some(span / 2.0)
        }
    }
}

/// Resolves the effective idle timeout for a registration:
/// - `Some(0)` explicitly disables auto-idle timeout.
/// - `Some(n)` uses the provider's override (shorter or longer).
/// - `None` defaults to `DEFAULT_IDLE_TIMEOUT_SECS` (600s) for untrusted or metered rentals,
///   and `None` (disabled) for trusted unmetered hosts.
pub fn resolve_idle_timeout(reg: &ExternalGpuRegistration) -> Option<u64> {
    match reg.idle_timeout_secs {
        Some(0) => None,
        Some(secs) => Some(secs),
        None => (!reg.trusted || reg.billing.is_some()).then_some(DEFAULT_IDLE_TIMEOUT_SECS),
    }
}

fn earliest_launch_at(
    provision_started_at: Option<f64>,
    rented_since: Option<f64>,
    registered_at: f64,
) -> f64 {
    let mut best = registered_at;
    for ts in [provision_started_at, rented_since].into_iter().flatten() {
        if ts.is_finite() && ts > 0.0 && ts < best {
            best = ts;
        }
    }
    best
}

fn reg_observe_only(reg: &ExternalGpuRegistration) -> bool {
    reg.observe_only
        || reg
            .endpoint
            .get("observe_only")
            .and_then(|v| v.as_bool())
            == Some(true)
}

fn normalized_owner_agent(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn normalized_raw_tid(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == crate::agent_detect::NOT_AN_AGENT {
        return None;
    }
    let tid = crate::agent_detect::t3_thread_id(trimmed)
        .unwrap_or(trimmed)
        .trim();
    (!tid.is_empty() && tid != crate::agent_detect::NOT_AN_AGENT).then(|| tid.to_string())
}

/// Normalizes and deduplicates provider-configured `idle_notify_agents` (preserving order and
/// ignoring empty entries or `I_AM_NOT_AN_AGENT`).
pub fn normalize_idle_notify_agents(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for entry in raw {
        let trimmed = entry.trim();
        let Some(tid) = normalized_raw_tid(trimmed) else {
            continue;
        };
        if seen.insert(tid) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn upsert_recent_consumer(list: &mut Vec<RecentConsumer>, side: Side, tid: &str, now_ts: f64) {
    list.retain(|existing| {
        !(existing.side == side && existing.thread_id == tid)
            && existing.last_seen.is_finite()
            && (now_ts - existing.last_seen) <= RECENT_CONSUMER_TTL_SECS
    });
    list.insert(
        0,
        RecentConsumer {
            side,
            thread_id: tid.to_string(),
            last_seen: now_ts,
        },
    );
    list.truncate(MAX_RECENT_CONSUMERS);
}

/// Prunes non-finite and expired (`> RECENT_CONSUMER_TTL_SECS`) entries from a single recent-consumer
/// list and caps it to `MAX_RECENT_CONSUMERS` (keeping newest). Returns `true` if modified.
pub(crate) fn prune_recent_consumer_list(list: &mut Vec<RecentConsumer>, now_ts: f64) -> bool {
    if !now_ts.is_finite() {
        return false;
    }
    let before_len = list.len();
    list.retain(|c| c.last_seen.is_finite() && (now_ts - c.last_seen) <= RECENT_CONSUMER_TTL_SECS);
    if list.len() > MAX_RECENT_CONSUMERS {
        list.sort_by(|a, b| b.last_seen.total_cmp(&a.last_seen));
        list.truncate(MAX_RECENT_CONSUMERS);
    }
    list.len() != before_len
}

/// Prunes non-finite and expired (`> RECENT_CONSUMER_TTL_SECS`) entries across all `gpu_class`
/// keys, caps each key to `MAX_RECENT_CONSUMERS`, removes empty keys, and evicts oldest keys
/// (by maximum `last_seen` per key, tie-breaking by key) down to `MAX_RECENT_CONSUMER_CLASSES`.
/// Returns `true` if `map` was modified.
pub fn prune_recent_external_consumers(
    map: &mut BTreeMap<String, Vec<RecentConsumer>>,
    now_ts: f64,
) -> bool {
    if !now_ts.is_finite() {
        return false;
    }
    let mut modified = false;
    for list in map.values_mut() {
        if prune_recent_consumer_list(list, now_ts) {
            modified = true;
        }
    }
    let before_keys = map.len();
    map.retain(|_, list| !list.is_empty());
    if map.len() != before_keys {
        modified = true;
    }
    if map.len() > MAX_RECENT_CONSUMER_CLASSES {
        let mut key_ages: Vec<(String, f64)> = map
            .iter()
            .map(|(k, list)| {
                let max_ts = list
                    .iter()
                    .map(|c| c.last_seen)
                    .fold(f64::NEG_INFINITY, f64::max);
                (k.clone(), max_ts)
            })
            .collect();
        key_ages.sort_by(|(ka, ta), (kb, tb)| ta.total_cmp(tb).then_with(|| ka.cmp(kb)));
        let evict_count = map.len() - MAX_RECENT_CONSUMER_CLASSES;
        for (k, _) in key_ages.into_iter().take(evict_count) {
            map.remove(&k);
        }
        modified = true;
    }
    modified
}

/// Records the owning top-level consumer T3 thread ID whenever an external GPU job is admitted,
/// feeding Tier C automatic recent-consumer backfill notifications across the machine and its
/// normalized `gpu_class`. Container callers are ignored because they cannot receive host T3 notices.
pub fn on_external_job_admitted(
    d: &Daemon,
    s: &mut State,
    side: Side,
    gpu_id: &str,
    agent_id: Option<&str>,
    now_ts: f64,
) {
    if side == Side::Container || !now_ts.is_finite() {
        return;
    }
    let Some((provider, instance_id, gpu_class, gpu_owner)) =
        s.external_gpus.get(gpu_id).map(|g| {
            let cls = crate::protocol::normalize_gpu_class(&g.gpu_class);
            (
                g.provider.clone(),
                g.instance_id.clone(),
                (!cls.is_empty()).then_some(cls),
                g.owner_agent_id.clone(),
            )
        })
    else {
        return;
    };
    let Some(raw_agent) = agent_id.map(str::trim).filter(|a| !a.is_empty()) else {
        return;
    };
    if raw_agent == crate::agent_detect::NOT_AN_AGENT {
        return;
    }
    let Some(raw_tid) = crate::agent_detect::t3_thread_id(raw_agent) else {
        return;
    };

    let resolved_tid = match d.t3.cached_title(Some(raw_agent)) {
        Some(info) if info.is_subagent => {
            let Some(parent_tid) = info
                .parent
                .as_ref()
                .and_then(|p| normalized_raw_tid(&p.thread_id))
            else {
                return;
            };
            if parent_tid.starts_with("thread:delegated-task:") {
                return;
            }
            parent_tid
        }
        _ => {
            if raw_tid.starts_with("thread:delegated-task:") {
                return;
            }
            raw_tid.to_string()
        }
    };

    let key = (provider, instance_id);
    let owner_tid = s
        .rental_gov
        .get(&key)
        .and_then(|g| g.owner_agent_id.as_deref())
        .or(gpu_owner.as_deref())
        .and_then(normalized_raw_tid);
    if owner_tid.as_deref() == Some(resolved_tid.as_str()) {
        return;
    }

    if let Some(gov) = s.rental_gov.get_mut(&key) {
        upsert_recent_consumer(&mut gov.recent_consumer_agents, side, &resolved_tid, now_ts);
    }
    if let Some(cls) = gpu_class {
        let entry = s.recent_external_consumers.entry(cls).or_default();
        upsert_recent_consumer(entry, side, &resolved_tid, now_ts);
    }
    prune_recent_external_consumers(&mut s.recent_external_consumers, now_ts);
}

/// Updates or initializes machine-scoped governance on GPU registration / re-registration.
pub fn on_gpu_registered(
    s: &mut State,
    reg: &ExternalGpuRegistration,
    registered_at: f64,
    is_reregistration: bool,
) {
    let key = (reg.provider.clone(), reg.instance_id.clone());
    let cand_launch = earliest_launch_at(reg.provision_started_at, reg.rented_since, registered_at);
    let resolved_idle = resolve_idle_timeout(reg);
    let obs = reg_observe_only(reg);
    let owner = normalized_owner_agent(reg.owner_agent_id.as_deref());
    let metered_or_untrusted = !reg.trusted || reg.billing.is_some();
    let notify_agents = normalize_idle_notify_agents(&reg.idle_notify_agents);

    match s.rental_gov.get_mut(&key) {
        None => {
            let deadline_at = reg.max_runtime_secs.map(|secs| cand_launch + secs as f64);
            s.rental_gov.insert(
                key,
                MachineGovernance {
                    provider: reg.provider.clone(),
                    instance_id: reg.instance_id.clone(),
                    owner_agent_id: owner,
                    launch_at: cand_launch,
                    max_runtime_secs: reg.max_runtime_secs,
                    max_runtime_grace_secs: reg.max_runtime_grace_secs,
                    deadline_at,
                    idle_timeout_secs: resolved_idle,
                    idle_warn_secs: reg.idle_warn_secs,
                    idle_warn_repeat_secs: reg.idle_warn_repeat_secs,
                    idle_notify_agents: notify_agents,
                    metered_or_untrusted,
                    observe_only: obs,
                    ready_observed: reg.state == ExternalGpuState::Ready,
                    idle_since: None,
                    idle_warned: false,
                    last_idle_warn_at: None,
                    idle_warn_count: 0,
                    idle_episode_consumer_notified: Vec::new(),
                    tier_a_notified_this_episode: false,
                    consumer_last_notified: BTreeMap::new(),
                    recent_consumer_agents: Vec::new(),
                    idle_extended_until: None,
                    post_ext_release_at: None,
                    extension_count: 0,
                    ext_window_start: None,
                    ext_window_secs: 0.0,
                    ext_window_busy_secs: 0.0,
                    ext_window_idle_secs: 0.0,
                    ext_realerted: false,
                    idle_release_sent: false,
                    deadline_warned: false,
                    deadline_release_sent: false,
                    deadline_release_at: None,
                    deadline_force_sent: false,
                    last_tick_ts: None,
                    emergency_seq: 0,
                    message_variant_idx: 0,
                },
            );
        }
        Some(gov) => {
            if !is_reregistration && cand_launch < gov.launch_at {
                let delta = gov.launch_at - cand_launch;
                gov.launch_at = cand_launch;
                if let Some(dl) = gov.deadline_at.as_mut() {
                    *dl -= delta;
                }
            }
            if owner.is_some() {
                gov.owner_agent_id = owner;
            }
            if reg.max_runtime_secs != gov.max_runtime_secs {
                gov.max_runtime_secs = reg.max_runtime_secs;
                gov.max_runtime_grace_secs = reg.max_runtime_grace_secs;
                gov.deadline_at = reg.max_runtime_secs.map(|secs| gov.launch_at + secs as f64);
                gov.deadline_warned = false;
                gov.deadline_release_sent = false;
                gov.deadline_release_at = None;
                gov.deadline_force_sent = false;
            } else if is_reregistration || reg.max_runtime_grace_secs.is_some() {
                gov.max_runtime_grace_secs = reg.max_runtime_grace_secs;
            }
            let prev_auto_teardown = gov.idle_timeout_secs.filter(|&t| t > 0).is_some();
            let next_auto_teardown = resolved_idle.filter(|&t| t > 0).is_some();
            if prev_auto_teardown != next_auto_teardown {
                gov.idle_warned = false;
                gov.last_idle_warn_at = None;
                gov.idle_warn_count = 0;
            }
            gov.idle_timeout_secs = resolved_idle;
            if is_reregistration || reg.idle_warn_secs.is_some() {
                gov.idle_warn_secs = reg.idle_warn_secs;
            }
            if is_reregistration || reg.idle_warn_repeat_secs.is_some() {
                gov.idle_warn_repeat_secs = reg.idle_warn_repeat_secs;
            }
            if is_reregistration || !notify_agents.is_empty() {
                gov.idle_notify_agents = notify_agents;
            }
            if is_reregistration {
                gov.metered_or_untrusted = metered_or_untrusted;
            } else {
                gov.metered_or_untrusted |= metered_or_untrusted;
            }
            gov.observe_only = obs;
            if reg.state == ExternalGpuState::Ready {
                gov.ready_observed = true;
            }
        }
    }
}

/// Marks `ready_observed = true` when a telemetry update transitions a slot to `Ready`.
pub fn on_gpu_state_changed(
    s: &mut State,
    provider: &str,
    instance_id: &str,
    state: ExternalGpuState,
) {
    if state == ExternalGpuState::Ready {
        if let Some(gov) = s
            .rental_gov
            .get_mut(&(provider.to_string(), instance_id.to_string()))
        {
            gov.ready_observed = true;
        }
    }
}

/// Removes machine governance state once the last slot of `(provider, instance_id)` unregisters.
pub fn on_gpu_unregistered(s: &mut State, provider: &str, instance_id: &str) {
    let any_remaining = s
        .external_gpus
        .values()
        .any(|g| g.provider == provider && g.instance_id == instance_id);
    if !any_remaining {
        s.rental_gov
            .remove(&(provider.to_string(), instance_id.to_string()));
    }
}

/// Refreshes active machine governance entries after checkpoint restore so legacy checkpoints
/// immediately have accurate `metered_or_untrusted` flags before the first reconcile tick.
pub(crate) fn sync_active_machines(s: &mut State) {
    ensure_entries_for_active_machines(s);
}

/// Ensures every registered external machine has a `MachineGovernance` record (e.g. after restoring
/// a legacy checkpoint saved before governance existed) and refreshes `metered_or_untrusted` from
/// live `s.external_gpus` so checkpoints restored from older daemons never stay `false` on a
/// metered or untrusted machine.
fn ensure_entries_for_active_machines(s: &mut State) {
    let mut active_keys: HashSet<(String, String)> = HashSet::new();
    let mut metered_by_key: BTreeMap<(String, String), bool> = BTreeMap::new();
    let mut missing: BTreeMap<(String, String), MachineGovernance> = BTreeMap::new();
    for g in s.external_gpus.values() {
        let key = (g.provider.clone(), g.instance_id.clone());
        let is_metered = !g.trusted || g.billing.is_some();
        active_keys.insert(key.clone());
        metered_by_key
            .entry(key.clone())
            .and_modify(|m| *m |= is_metered)
            .or_insert(is_metered);
        if s.rental_gov.contains_key(&key) {
            continue;
        }
        let launch_at = earliest_launch_at(g.provision_started_at, g.rented_since, g.registered_at);
        let resolved_idle = match g.idle_timeout_secs {
            Some(0) => None,
            Some(secs) => Some(secs),
            None => is_metered.then_some(DEFAULT_IDLE_TIMEOUT_SECS),
        };
        let notify_agents = normalize_idle_notify_agents(&g.idle_notify_agents);
        missing
            .entry(key)
            .and_modify(|gov| {
                if launch_at < gov.launch_at {
                    gov.launch_at = launch_at;
                    gov.deadline_at = gov.max_runtime_secs.map(|secs| gov.launch_at + secs as f64);
                }
                if gov.max_runtime_grace_secs.is_none() {
                    gov.max_runtime_grace_secs = g.max_runtime_grace_secs;
                }
                if gov.idle_warn_secs.is_none() {
                    gov.idle_warn_secs = g.idle_warn_secs;
                }
                if gov.idle_warn_repeat_secs.is_none() {
                    gov.idle_warn_repeat_secs = g.idle_warn_repeat_secs;
                }
                if gov.idle_notify_agents.is_empty() && !notify_agents.is_empty() {
                    gov.idle_notify_agents = notify_agents.clone();
                }
                gov.metered_or_untrusted |= is_metered;
                if g.state == ExternalGpuState::Ready {
                    gov.ready_observed = true;
                }
            })
            .or_insert_with(|| MachineGovernance {
                provider: g.provider.clone(),
                instance_id: g.instance_id.clone(),
                owner_agent_id: normalized_owner_agent(g.owner_agent_id.as_deref()),
                launch_at,
                max_runtime_secs: g.max_runtime_secs,
                max_runtime_grace_secs: g.max_runtime_grace_secs,
                deadline_at: g.max_runtime_secs.map(|secs| launch_at + secs as f64),
                idle_timeout_secs: resolved_idle,
                idle_warn_secs: g.idle_warn_secs,
                idle_warn_repeat_secs: g.idle_warn_repeat_secs,
                idle_notify_agents: notify_agents,
                metered_or_untrusted: is_metered,
                observe_only: g.is_observe_only(),
                ready_observed: g.state == ExternalGpuState::Ready,
                idle_since: None,
                idle_warned: false,
                last_idle_warn_at: None,
                idle_warn_count: 0,
                idle_episode_consumer_notified: Vec::new(),
                tier_a_notified_this_episode: false,
                consumer_last_notified: BTreeMap::new(),
                recent_consumer_agents: Vec::new(),
                idle_extended_until: None,
                post_ext_release_at: None,
                extension_count: 0,
                ext_window_start: None,
                ext_window_secs: 0.0,
                ext_window_busy_secs: 0.0,
                ext_window_idle_secs: 0.0,
                ext_realerted: false,
                idle_release_sent: false,
                deadline_warned: false,
                deadline_release_sent: false,
                deadline_release_at: None,
                deadline_force_sent: false,
                last_tick_ts: None,
                emergency_seq: 0,
                message_variant_idx: 0,
            });
    }
    s.rental_gov.retain(|k, _| active_keys.contains(k));
    for (k, gov) in s.rental_gov.iter_mut() {
        if let Some(&is_metered) = metered_by_key.get(k) {
            gov.metered_or_untrusted = is_metered;
        }
    }
    s.rental_gov.extend(missing);
}

struct MachineFacts {
    alias: String,
    provider: String,
    instance_id: String,
    primary_gpu_id: String,
    gpu_ids: Vec<String>,
    gpu_name: String,
    gpu_class: String,
    vram_total_bytes: u64,
    slot_count: usize,
    account: Option<String>,
    spend_summary: String,
    observe_only: bool,
    has_ready_job_slot: bool,
    ready_slots_auth: Vec<(u32, Vec<Side>)>,
}

impl MachineFacts {
    fn side_authorized_for_ready_slot(&self, side: Side) -> bool {
        match side {
            Side::Host(0) => !self.ready_slots_auth.is_empty(),
            Side::Host(uid) => self
                .ready_slots_auth
                .iter()
                .any(|(peer_uid, sides)| *peer_uid == uid || sides.contains(&side)),
            Side::Container => false,
        }
    }
}

fn collect_machine_facts(
    s: &State,
    provider: &str,
    instance_id: &str,
    launch_at: f64,
    now_ts: f64,
    observe_only: bool,
) -> Option<MachineFacts> {
    let mut slots: Vec<&ExternalGpu> = s
        .external_gpus
        .values()
        .filter(|g| g.provider == provider && g.instance_id == instance_id)
        .collect();
    if slots.is_empty() {
        return None;
    }
    slots.sort_by(|a, b| {
        a.device_ordinal
            .cmp(&b.device_ordinal)
            .then_with(|| a.gpu_id.cmp(&b.gpu_id))
    });
    let primary = slots[0];
    let alias = s
        .machine_aliases
        .get_alias(provider, instance_id)
        .map(str::to_string)
        .unwrap_or_else(|| primary.machine_id());
    let gpu_ids: Vec<String> = slots.iter().map(|g| g.gpu_id.clone()).collect();
    let gpu_class = crate::protocol::normalize_gpu_class(&primary.gpu_class);
    let vram_total_bytes = slots
        .iter()
        .map(|g| g.vram_total_bytes)
        .max()
        .unwrap_or(primary.vram_total_bytes);
    let ready_slots_auth: Vec<(u32, Vec<Side>)> = slots
        .iter()
        .filter(|g| {
            g.state == ExternalGpuState::Ready
                && !g.is_observe_only()
                && g.active_conn().is_some()
        })
        .map(|g| (g.peer_uid(), g.authorized_sides.iter().copied().collect()))
        .collect();
    let has_ready_job_slot = !ready_slots_auth.is_empty();
    let billing = slots.iter().find_map(|g| g.billing.as_ref());
    let account = billing.map(|b| b.account.clone());
    let spend_summary = match billing {
        Some(b) => {
            let (spent, est_tag) = match b.spent {
                Some(sp) => (sp, ""),
                None => {
                    let hrs = (now_ts - launch_at).max(0.0) / 3600.0;
                    (hrs * b.cost_per_hour, " est")
                }
            };
            format!(
                "{spent:.2} {unit}{est_tag} @ {rate:.2} {unit}/hr",
                unit = b.unit,
                rate = b.cost_per_hour
            )
        }
        None => "unmetered".into(),
    };
    Some(MachineFacts {
        alias,
        provider: provider.to_string(),
        instance_id: instance_id.to_string(),
        primary_gpu_id: primary.gpu_id.clone(),
        gpu_ids,
        gpu_name: primary.name.clone(),
        gpu_class,
        vram_total_bytes,
        slot_count: slots.len(),
        account,
        spend_summary,
        observe_only,
        has_ready_job_slot,
        ready_slots_auth,
    })
}

fn machine_is_busy(s: &State, provider: &str, instance_id: &str) -> bool {
    let slots: Vec<&ExternalGpu> = s
        .external_gpus
        .values()
        .filter(|g| g.provider == provider && g.instance_id == instance_id)
        .collect();
    if slots.is_empty() {
        return false;
    }
    // 1. Any sibling slot has an active job (Running or Stopping).
    if slots
        .iter()
        .any(|g| s.external_running(&g.gpu_id).next().is_some())
    {
        return true;
    }
    let machine_id = slots[0].machine_id();
    // 2. Any queued job is currently preparing or ready for this machine, OR
    // 3. Any eligible queued job (`state == Queued && !idle_only`) matches any `Ready`/`Cleaning` slot.
    s.jobs().any(|job| {
        if job.state != JobState::Queued {
            return false;
        }
        if let Some(place) = job.place.as_ref() {
            if place.told() && !place.parked && !place.stalled {
                if place.prepared_host() == Some((provider, instance_id))
                    || place.prepared_machine.as_deref() == Some(machine_id.as_str())
                    || place
                        .prepared_gpu_hint()
                        .is_some_and(|gid| slots.iter().any(|g| g.gpu_id == gid))
                {
                    return true;
                }
            }
        }
        if job.spec.idle_only {
            return false;
        }
        slots.iter().any(|g| {
            matches!(g.state, ExternalGpuState::Ready | ExternalGpuState::Cleaning)
                && g.matches_job_constraints(job)
        })
    })
}

/// Signals every active job (`Running | Stopping`) assigned to any slot on
/// `(provider, instance_id)` when the machine is releasing.
/// - When `!force`: emits `ProviderEvent::JobSignal { signal: Yield, grace_secs, deadline_unix }`
///   and calls `enforcement::signal_rental_drain` on the local lease/runner client.
/// - When `force`: emits `ProviderEvent::JobSignal { signal: Kill }` and calls
///   `enforcement::signal_rental_force_kill` so local clients do not hang after VM teardown.
#[allow(clippy::too_many_arguments)]
fn signal_machine_jobs_for_release(
    d: &Daemon,
    s: &mut State,
    provider: &str,
    instance_id: &str,
    reason: &str,
    force: bool,
    grace_secs: Option<u64>,
    now_ts: f64,
) {
    let machine_gpu_ids: HashSet<String> = s
        .external_gpus
        .values()
        .filter(|g| g.provider == provider && g.instance_id == instance_id)
        .map(|g| g.gpu_id.clone())
        .collect();
    if machine_gpu_ids.is_empty() {
        return;
    }
    let active: Vec<(Side, u64, String, String)> = s
        .jobs()
        .filter(|j| matches!(j.state, JobState::Running | JobState::Stopping))
        .filter_map(|j| {
            let gpu_id = j.assigned_gpu.as_ref()?;
            machine_gpu_ids
                .contains(gpu_id)
                .then(|| (j.side, j.id, gpu_id.clone(), j.handle.clone()))
        })
        .collect();
    if active.is_empty() {
        return;
    }
    if force {
        for (side, id, gpu_id, handle) in active {
            super::external::notify_job_signal(
                s,
                &gpu_id,
                &handle,
                crate::protocol::ExternalJobSignal::Kill,
                reason,
            );
            if let Some(job) = s.job_mut(side, id) {
                super::enforcement::signal_rental_force_kill(d, job, reason);
            }
        }
    } else {
        if s.restart_drain.is_some() {
            return;
        }
        let grace = grace_secs
            .unwrap_or(MAX_RUNTIME_RELEASE_GRACE_SECS)
            .clamp(1, crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS);
        let grace_f64 = grace as f64;
        let deadline_unix = now_ts + grace_f64;
        let grace_dur = Duration::from_secs(grace);
        for (side, id, gpu_id, handle) in active {
            let already_restarting = s.job(side, id).is_some_and(|j| {
                j.shutdown
                    .as_ref()
                    .is_some_and(|req| req.kind == crate::protocol::ShutdownKind::Restart)
            });
            if already_restarting {
                continue;
            }
            super::external::notify_job_yield_with_grace(
                s,
                &gpu_id,
                &handle,
                reason,
                grace_f64,
                deadline_unix,
            );
            if let Some(job) = s.job_mut(side, id) {
                super::enforcement::signal_rental_drain(d, job, grace_dur, reason);
            }
        }
    }
}

/// Marks all sibling slots of `(provider, instance_id)` as `Draining`, optionally signals active
/// jobs running on those slots, and emits ONE deduplicated `ProviderEvent::ReleaseRental` on the
/// owning provider channel.
#[allow(clippy::too_many_arguments)]
fn emit_machine_release(
    d: &Daemon,
    s: &mut State,
    provider: &str,
    instance_id: &str,
    reason_kind: ReleaseReason,
    reason: String,
    force: bool,
    grace_secs: Option<u64>,
    now_ts: f64,
    signal_active_jobs: bool,
) -> usize {
    if signal_active_jobs {
        signal_machine_jobs_for_release(
            d,
            s,
            provider,
            instance_id,
            &reason,
            force,
            grace_secs,
            now_ts,
        );
    }
    let mut slot_keys: Vec<(u32, String)> = s
        .external_gpus
        .values()
        .filter(|g| g.provider == provider && g.instance_id == instance_id)
        .map(|g| (g.device_ordinal, g.gpu_id.clone()))
        .collect();
    if slot_keys.is_empty() {
        return 0;
    }
    slot_keys.sort();
    let gpu_ids: Vec<String> = slot_keys.iter().map(|(_, id)| id.clone()).collect();
    let primary_gpu_id = gpu_ids[0].clone();

    let mut any_state_changed = false;
    let mut any_sent_active = false;
    let mut notified_conns: HashSet<u64> = HashSet::new();
    let event = ProviderEvent::ReleaseRental {
        gpu_id: primary_gpu_id,
        instance_id: instance_id.to_string(),
        gpu_ids: gpu_ids.clone(),
        reason_kind,
        reason,
        force,
        grace_secs,
    };

    for gpu_id in &gpu_ids {
        if let Some(gpu) = s.external_gpus.get_mut(gpu_id) {
            if gpu.state != ExternalGpuState::Draining {
                gpu.state = ExternalGpuState::Draining;
                any_state_changed = true;
            }
            gpu.mark_detached_draining();
            if let Some(conn_id) = gpu.active_conn() {
                if notified_conns.insert(conn_id) {
                    gpu.send(event.clone());
                    any_sent_active = true;
                }
            }
        }
    }
    if !any_sent_active {
        if let Some(primary) = s.external_gpus.get_mut(&gpu_ids[0]) {
            primary.send_or_buffer(event);
        }
    }
    if any_state_changed {
        for gpu_id in &gpu_ids {
            s.rentals
                .on_gpu_state_changed(gpu_id, ExternalGpuState::Draining, now_ts);
        }
        super::persist::save_rentals(d, s);
    }
    d.keep();
    gpu_ids.len()
}

/// Emits one deduplicated non-force `ProviderEvent::ReleaseRental` per registered paid/untrusted
/// external machine (`!observe_only && (!trusted || billing.is_some())`) during `prepare-restart`,
/// so idle paid rentals tear down immediately instead of leaking across reboot and busy rentals
/// drain cleanly after active jobs finish checkpointing within `grace_secs`.
pub fn release_all_rentals_for_restart(
    d: &Daemon,
    s: &mut State,
    reason: &str,
    grace_secs: u64,
    now_ts: f64,
) -> usize {
    let mut machines: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    for g in s.external_gpus.values() {
        if g.observe_only || (g.trusted && g.billing.is_none()) {
            continue;
        }
        let key = (g.provider.clone(), g.instance_id.clone());
        if seen.insert(key.clone()) {
            machines.push(key);
        }
    }
    machines.sort();
    let mut released_slots = 0usize;
    let release_reason = format!("host restart drain: {reason}");
    for (provider, instance_id) in machines {
        released_slots += emit_machine_release(
            d,
            s,
            &provider,
            &instance_id,
            ReleaseReason::ManualStop,
            release_reason.clone(),
            false,
            Some(grace_secs),
            now_ts,
            false,
        );
    }
    released_slots
}

fn format_duration_compact(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    if total >= 3600 {
        format!("{}h{}m{}s", total / 3600, (total % 3600) / 60, total % 60)
    } else if total >= 60 {
        format!("{}m{}s", total / 60, total % 60)
    } else {
        format!("{total}s")
    }
}

fn build_emergency_metadata(facts: &MachineFacts) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("machineAlias".into(), serde_json::Value::String(facts.alias.clone()));
    obj.insert("gpuId".into(), serde_json::Value::String(facts.primary_gpu_id.clone()));
    obj.insert("gpuIds".into(), serde_json::Value::String(facts.gpu_ids.join(",")));
    obj.insert("provider".into(), serde_json::Value::String(facts.provider.clone()));
    obj.insert("instanceId".into(), serde_json::Value::String(facts.instance_id.clone()));
    if let Some(ref acc) = facts.account {
        obj.insert("account".into(), serde_json::Value::String(acc.clone()));
    }
    obj.insert("gpuModel".into(), serde_json::Value::String(facts.gpu_name.clone()));
    obj.insert("gpuCount".into(), serde_json::Value::String(facts.slot_count.to_string()));
    obj.insert("observeOnly".into(), serde_json::Value::String(facts.observe_only.to_string()));
    serde_json::Value::Object(obj)
}

/// Formats one of 12 genuinely distinct idle rental emergency messages (anti-habituation bank).
#[allow(clippy::too_many_arguments)]
fn render_idle_emergency_message(
    variant_idx: usize,
    emergency_id: &str,
    facts: &MachineFacts,
    idle_secs: f64,
    remaining_secs: f64,
    ext_idle_summary: Option<&str>,
) -> String {
    let alias = &facts.alias;
    let prov = &facts.provider;
    let acct_part = facts
        .account
        .as_deref()
        .map(|a| format!("account {a}"))
        .unwrap_or_else(|| "unmetered account".into());
    let hw = format!("{}x {}", facts.slot_count, facts.gpu_name);
    let spend = &facts.spend_summary;
    let idle_str = format_duration_compact(idle_secs);
    let rem_str = format_duration_compact(remaining_secs);
    let ext_line = ext_idle_summary
        .map(|s| format!(" Prior extension telemetry: {s}."))
        .unwrap_or_default();
    let stop_cmd = format!(
        "gpu-run rental stop {alias} --reason \"idle done\" (add --force for immediate kill)"
    );
    let extend_idle_cmd = format!(
        "gpu-run rental extend-idle {alias} --secs 300 --reason \"still needed\" (hard cap 600s / 10 min)"
    );
    let extend_dl_cmd = format!(
        "gpu-run rental extend-deadline {alias} --secs 1800 --reason \"more time needed\""
    );

    match variant_idx % IDLE_TEMPLATE_COUNT {
        0 => format!(
            "FIRST ACTION: call t3_emergency_ack with emergencyId \"{emergency_id}\" immediately, or T3 will escalate through the Emergency Worker hierarchy up to local NInfer.\n\
             Idle rental alert on {alias} ({prov}, {acct_part}): {hw}, spend {spend}. Idle for {idle_str}; automatic teardown in {rem_str}.{ext_line}\n\
             Commands:\n\
             - Stop now: {stop_cmd}\n\
             - Extend idle: {extend_idle_cmd}\n\
             - Extend deadline: {extend_dl_cmd}"
        ),
        1 => format!(
            "Money is burning on idle GPU rental {alias} ({spend}; {prov}, {acct_part}, {hw}).\n\
             Mandatory step 1: invoke t3_emergency_ack(emergencyId=\"{emergency_id}\") before anything else so T3 stops escalating up to local NInfer.\n\
             Status: idle {idle_str}, auto-teardown in {rem_str}.{ext_line}\n\
             Pick an action now:\n\
             1) Release: {stop_cmd}\n\
             2) Hold idle window: {extend_idle_cmd}\n\
             3) Push deadline: {extend_dl_cmd}"
        ),
        2 => format!(
            "Countdown {rem_str} until {alias} auto-terminates (already idle {idle_str}).{ext_line}\n\
             Acknowledge first: call t3_emergency_ack with emergencyId \"{emergency_id}\" as your very first tool call, or T3 continues escalating through the Emergency Worker chain to local NInfer.\n\
             Host details: provider={prov}, {acct_part}, hardware={hw}, cost={spend}.\n\
             Remediation: {stop_cmd} | {extend_idle_cmd} | {extend_dl_cmd}"
        ),
        3 => format!(
            "[RENTAL IDLE] {alias} | {prov} ({acct_part}) | {hw} | {spend}\n\
             Idle: {idle_str} | Teardown in: {rem_str}.{ext_line}\n\
             Required first step: call t3_emergency_ack using emergencyId \"{emergency_id}\" now; skipping ack triggers Emergency Worker escalation up to local NInfer.\n\
             Next steps:\n\
             * Tear down: {stop_cmd}\n\
             * Buy idle grace: {extend_idle_cmd}\n\
             * Move max runtime: {extend_dl_cmd}"
        ),
        4 => format!(
            "Are you still using {alias}? It has sat idle for {idle_str} with {rem_str} left before teardown ({hw} on {prov}, {acct_part}, {spend}).{ext_line}\n\
             Before deciding, run t3_emergency_ack with emergencyId \"{emergency_id}\" as your first action to halt T3 Emergency Worker escalation up to local NInfer.\n\
             Then either stop it ({stop_cmd}), extend idle ({extend_idle_cmd}), or extend runtime deadline ({extend_dl_cmd})."
        ),
        5 => format!(
            "ACTION REQUIRED FOR {alias}: call t3_emergency_ack(emergencyId=\"{emergency_id}\") first, otherwise T3 escalates all the way through the Emergency Worker hierarchy to local NInfer.\n\
             Fact sheet: provider {prov}, {acct_part}, {hw}, spend {spend}, idle {idle_str}, auto-release in {rem_str}.{ext_line}\n\
             Stop: {stop_cmd}\n\
             Extend idle: {extend_idle_cmd}\n\
             Extend deadline: {extend_dl_cmd}"
        ),
        6 => format!(
            "gpu-switch idle watchdog tripped on {alias} after {idle_str} with no jobs or matching queued work ({rem_str} until automatic release).{ext_line}\n\
             Billing: {spend} ({prov}, {acct_part}, {hw}).\n\
             Step 1 (mandatory): call t3_emergency_ack with emergencyId \"{emergency_id}\" immediately so T3 does not escalate to the Emergency Worker hierarchy and local NInfer.\n\
             Step 2: run {stop_cmd}, or {extend_idle_cmd}, or {extend_dl_cmd}."
        ),
        7 => format!(
            "Rental {alias} ({hw}, {prov}, {acct_part}) is sitting unused.\n\
             Very first action: call t3_emergency_ack with emergencyId \"{emergency_id}\", or escalation continues up through T3 Emergency Workers to local NInfer.\n\
             Meter: {spend}. Idle duration: {idle_str}. Teardown countdown: {rem_str}.{ext_line}\n\
             Options: (a) {stop_cmd}; (b) {extend_idle_cmd}; (c) {extend_dl_cmd}."
        ),
        8 => format!(
            "URGENT: acknowledge emergencyId \"{emergency_id}\" via t3_emergency_ack as your first call, otherwise T3 keeps escalating through the Emergency Worker ladder up to local NInfer.\n\
             Machine {alias} ({prov}, {acct_part}) running {hw} at {spend} has been idle for {idle_str} and will be released in {rem_str}.{ext_line}\n\
             To stop: {stop_cmd}\n\
             To keep warm briefly: {extend_idle_cmd}\n\
             To push runtime limit: {extend_dl_cmd}"
        ),
        9 => format!(
            "Machine: {alias} ({prov}, {acct_part})\n\
             GPUs: {hw} | Spend: {spend}\n\
             Idle: {idle_str} | Auto-stop in: {rem_str}.{ext_line}\n\
             Acknowledge immediately by calling t3_emergency_ack with emergencyId \"{emergency_id}\" as your very first action, or T3 will escalate via Emergency Workers to local NInfer.\n\
             Commands: {stop_cmd} ; {extend_idle_cmd} ; {extend_dl_cmd}"
        ),
        10 => format!(
            "No active or queued GPU work is using {alias} ({hw}, {prov}, {acct_part}, {spend}). Idle time reached {idle_str}; teardown triggers in {rem_str}.{ext_line}\n\
             First call t3_emergency_ack with emergencyId \"{emergency_id}\" right now so T3 stops Emergency Worker escalation up to local NInfer.\n\
             Shutdown command: {stop_cmd}\n\
             Idle extension command: {extend_idle_cmd}\n\
             Deadline extension command: {extend_dl_cmd}"
        ),
        _ => format!(
            "Unutilized rental notice for {alias}: {idle_str} idle, {rem_str} before automatic release ({hw} on {prov}, {acct_part}, {spend}).{ext_line}\n\
             Do not skip ack: call t3_emergency_ack with emergencyId \"{emergency_id}\" as your very first action or T3 escalates through the Emergency Worker chain up to local NInfer.\n\
             Choose one:\n\
             - {stop_cmd}\n\
             - {extend_idle_cmd}\n\
             - {extend_dl_cmd}"
        ),
    }
}

/// Formats one of 6 genuinely distinct max-runtime deadline emergency messages.
fn render_deadline_emergency_message(
    variant_idx: usize,
    emergency_id: &str,
    facts: &MachineFacts,
    remaining_secs: f64,
) -> String {
    let alias = &facts.alias;
    let prov = &facts.provider;
    let acct_part = facts
        .account
        .as_deref()
        .map(|a| format!("account {a}"))
        .unwrap_or_else(|| "unmetered account".into());
    let hw = format!("{}x {}", facts.slot_count, facts.gpu_name);
    let spend = &facts.spend_summary;
    let rem_str = format_duration_compact(remaining_secs);
    let stop_cmd = format!(
        "gpu-run rental stop {alias} --reason \"finished\" (add --force for immediate kill)"
    );
    let extend_idle_cmd = format!(
        "gpu-run rental extend-idle {alias} --secs 300 --reason \"active prep\" (hard cap 600s / 10 min)"
    );
    let extend_dl_cmd = format!(
        "gpu-run rental extend-deadline {alias} --secs 1800 --reason \"still training\""
    );

    match variant_idx % DEADLINE_TEMPLATE_COUNT {
        0 => format!(
            "FIRST ACTION: call t3_emergency_ack with emergencyId \"{emergency_id}\" immediately, or T3 will escalate through the Emergency Worker hierarchy up to local NInfer.\n\
             Max-runtime deadline approaching on {alias} ({prov}, {acct_part}): {hw}, spend {spend}. Time remaining before automatic release: {rem_str}.\n\
             Commands:\n\
             - Extend deadline: {extend_dl_cmd}\n\
             - Stop rental now: {stop_cmd}\n\
             - Extend idle window: {extend_idle_cmd}"
        ),
        1 => format!(
            "Rental {alias} hits its max runtime in {rem_str} ({hw}, {prov}, {acct_part}, {spend}).\n\
             Mandatory first call: t3_emergency_ack(emergencyId=\"{emergency_id}\") to halt T3 Emergency Worker escalation up to local NInfer.\n\
             If work is still running, extend now with: {extend_dl_cmd}\n\
             Otherwise release cleanly: {stop_cmd} (idle grace helper: {extend_idle_cmd})"
        ),
        2 => format!(
            "[RENTAL DEADLINE] {alias} | {prov} ({acct_part}) | {hw} | {spend} | remaining: {rem_str}\n\
             Call t3_emergency_ack with emergencyId \"{emergency_id}\" as your very first action; without ack T3 escalates through the Emergency Worker chain to local NInfer.\n\
             Actions: {extend_dl_cmd} | {stop_cmd} | {extend_idle_cmd}"
        ),
        3 => format!(
            "Runtime limit warning: {alias} ({hw} on {prov}, {acct_part}, {spend}) will start draining in {rem_str} unless extended.\n\
             Step 1: call t3_emergency_ack with emergencyId \"{emergency_id}\" immediately so T3 does not escalate up to local NInfer.\n\
             Step 2: run {extend_dl_cmd} to keep it, {stop_cmd} to end early, or {extend_idle_cmd} for idle buffer."
        ),
        4 => format!(
            "Acknowledge first: invoke t3_emergency_ack with emergencyId \"{emergency_id}\" right now, or T3 continues escalating through the Emergency Worker hierarchy to local NInfer.\n\
             Host {alias} ({prov}, {acct_part}, {hw}, spend {spend}) has {rem_str} left before max-runtime teardown.\n\
             Extend deadline: {extend_dl_cmd}\n\
             Stop now: {stop_cmd}\n\
             Extend idle: {extend_idle_cmd}"
        ),
        _ => format!(
            "Machine: {alias} ({prov}, {acct_part}) | Hardware: {hw} | Spend: {spend}\n\
             Max-runtime remaining: {rem_str} before graceful release and forced kill.\n\
             Required very first action: call t3_emergency_ack with emergencyId \"{emergency_id}\" so T3 stops escalating via Emergency Workers up to local NInfer.\n\
             Commands: {extend_dl_cmd} ; {stop_cmd} ; {extend_idle_cmd}"
        ),
    }
}

fn format_vram_gib(bytes: u64) -> String {
    const GIB: u64 = 1 << 30;
    if bytes == 0 {
        "unknown GiB".into()
    } else if bytes.is_multiple_of(GIB) {
        format!("{} GiB", bytes / GIB)
    } else {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    }
}

fn format_notified_consumers_note(notified_consumers: &[String]) -> String {
    if notified_consumers.is_empty() {
        "No consumer threads notified (subscribe backfill workers with `gpu-run idle-notify add`)."
            .into()
    } else {
        let joined = notified_consumers
            .iter()
            .map(|tid| format!("T3-{tid}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("Notified idle-GPU consumer thread(s): {joined}.")
    }
}

/// Formats one of 6 genuinely distinct warn-only idle emergency messages (used when
/// `idle_timeout_secs = 0` / warn-only mode disables automatic teardown).
#[allow(clippy::too_many_arguments)]
fn render_warn_only_idle_emergency_message(
    variant_idx: usize,
    emergency_id: &str,
    facts: &MachineFacts,
    idle_secs: f64,
    warn_count: u32,
    repeat_secs: Option<u64>,
    notified_consumers: &[String],
) -> String {
    let alias = &facts.alias;
    let prov = &facts.provider;
    let acct_part = facts
        .account
        .as_deref()
        .map(|a| format!("account {a}"))
        .unwrap_or_else(|| "unmetered account".into());
    let hw = format!("{}x {}", facts.slot_count, facts.gpu_name);
    let spend = &facts.spend_summary;
    let idle_str = format_duration_compact(idle_secs);
    let repeat_note = match repeat_secs {
        Some(r) => format!(
            "next reminder in {} if still idle",
            format_duration_compact(r as f64)
        ),
        None => "final reminder for this idle episode (repeats disabled)".into(),
    };
    let consumer_note = format_notified_consumers_note(notified_consumers);
    let stop_cmd = format!(
        "gpu-run rental stop {alias} --reason \"idle done\" (add --force for immediate kill)"
    );
    let extend_idle_cmd = format!(
        "gpu-run rental extend-idle {alias} --secs 300 --reason \"still needed\" (snoozes warn-only alerts up to 600s)"
    );
    let extend_dl_cmd = format!(
        "gpu-run rental extend-deadline {alias} --secs 1800 --reason \"more time needed\""
    );

    match variant_idx % WARN_ONLY_TEMPLATE_COUNT {
        0 => format!(
            "FIRST ACTION: call t3_emergency_ack with emergencyId \"{emergency_id}\" immediately, or T3 will escalate through the Emergency Worker hierarchy up to local NInfer.\n\
             Warn-only idle alert #{warn_count} on {alias} ({prov}, {acct_part}): {hw}, spend {spend}. Idle for {idle_str}. Auto-teardown is DISABLED (idle_timeout_secs = 0 / warn-only mode); {repeat_note}.\n\
             {consumer_note}\n\
             Commands:\n\
             - Stop rental: {stop_cmd}\n\
             - Snooze idle alert: {extend_idle_cmd}\n\
             - Extend deadline: {extend_dl_cmd}"
        ),
        1 => format!(
            "Warm-pool GPU {alias} has sat idle for {idle_str} (warning #{warn_count}; {hw}, {prov}, {acct_part}, {spend}) with auto-teardown DISABLED (warn-only mode, idle_timeout_secs = 0).\n\
             Mandatory step 1: invoke t3_emergency_ack(emergencyId=\"{emergency_id}\") first so T3 stops escalating up to local NInfer.\n\
             Repeat cadence: {repeat_note}. {consumer_note}\n\
             Actions:\n\
             1) Release machine: {stop_cmd}\n\
             2) Snooze warning: {extend_idle_cmd}\n\
             3) Push deadline: {extend_dl_cmd}"
        ),
        2 => format!(
            "[IDLE WARN-ONLY #{warn_count}] {alias} | {prov} ({acct_part}) | {hw} | {spend}\n\
             Idle: {idle_str} | Auto-teardown: DISABLED (idle_timeout_secs = 0) | {repeat_note}.\n\
             Required first step: call t3_emergency_ack using emergencyId \"{emergency_id}\" now; skipping ack triggers Emergency Worker escalation up to local NInfer.\n\
             Consumers: {consumer_note}\n\
             Remediation: {stop_cmd} | {extend_idle_cmd} | {extend_dl_cmd}"
        ),
        3 => format!(
            "ACTION REQUIRED FOR {alias}: call t3_emergency_ack(emergencyId=\"{emergency_id}\") first, otherwise T3 escalates through the Emergency Worker chain to local NInfer.\n\
             Metered/external machine {alias} ({hw} on {prov}, {acct_part}, {spend}) is unused for {idle_str} (warn #{warn_count}; auto-teardown disabled in warn-only mode / idle_timeout_secs = 0; {repeat_note}).\n\
             {consumer_note}\n\
             Stop: {stop_cmd}\n\
             Snooze: {extend_idle_cmd}\n\
             Deadline: {extend_dl_cmd}"
        ),
        4 => format!(
            "Are you still feeding work to {alias}? Reminder #{warn_count}: idle for {idle_str} ({hw}, {prov}, {acct_part}, {spend}). Because auto-teardown is disabled (warn-only mode, idle_timeout_secs = 0), this host will keep running until stopped ({repeat_note}).\n\
             Before taking action, call t3_emergency_ack with emergencyId \"{emergency_id}\" as your very first tool call to halt Emergency Worker escalation up to local NInfer.\n\
             {consumer_note}\n\
             Options: {stop_cmd} ; {extend_idle_cmd} ; {extend_dl_cmd}"
        ),
        _ => format!(
            "Machine: {alias} ({prov}, {acct_part}) | GPUs: {hw} | Spend: {spend}\n\
             Status: idle {idle_str} (alert #{warn_count}, warn-only mode with idle_timeout_secs = 0 — no automatic teardown; {repeat_note}).\n\
             Acknowledge immediately by calling t3_emergency_ack with emergencyId \"{emergency_id}\" as your first call, or T3 escalates via Emergency Workers to local NInfer.\n\
             {consumer_note}\n\
             Commands:\n\
             * {stop_cmd}\n\
             * {extend_idle_cmd}\n\
             * {extend_dl_cmd}"
        ),
    }
}

enum ConsumerNoticeTier<'a> {
    Subscription {
        sub_id: u64,
        custom_message: Option<&'a str>,
    },
    Configured,
    RecentFallback,
}

/// Formats an actionable direct T3 notice sent via `send_direct` (never Emergency escalation) to
/// consumer threads when a job-accepting external GPU sits idle.
fn render_consumer_idle_notice(
    facts: &MachineFacts,
    idle_secs: f64,
    idle_timeout_secs: Option<u64>,
    deadline_at: Option<f64>,
    now_ts: f64,
    tier: ConsumerNoticeTier<'_>,
) -> String {
    let alias = &facts.alias;
    let prov = &facts.provider;
    let acct_part = facts
        .account
        .as_deref()
        .map(|a| format!("account {a}"))
        .unwrap_or_else(|| "unmetered".into());
    let hw = format!("{}x {}", facts.slot_count, facts.gpu_name);
    let vram = format_vram_gib(facts.vram_total_bytes);
    let gpu_class = &facts.gpu_class;
    let spend = &facts.spend_summary;
    let idle_str = format_duration_compact(idle_secs);

    let mut lifecycle_parts = Vec::new();
    match idle_timeout_secs {
        Some(timeout) => {
            let rem = (timeout as f64 - idle_secs).max(0.0);
            lifecycle_parts.push(format!(
                "auto-teardown in {}",
                format_duration_compact(rem)
            ));
        }
        None => {
            lifecycle_parts.push("warn-only mode (auto-teardown disabled)".into());
        }
    }
    if let Some(dl) = deadline_at {
        let rem = (dl - now_ts).max(0.0);
        lifecycle_parts.push(format!(
            "max-runtime remaining {}",
            format_duration_compact(rem)
        ));
    }
    let lifecycle = lifecycle_parts.join("; ");

    let custom_line = match tier {
        ConsumerNoticeTier::Subscription {
            custom_message: Some(msg),
            ..
        } if !msg.trim().is_empty() => format!("\nNote: {}", msg.trim()),
        _ => String::new(),
    };

    let footer = match tier {
        ConsumerNoticeTier::Subscription { sub_id, .. } => {
            format!("Unsubscribe: `gpu-run idle-notify remove {sub_id}`.")
        }
        ConsumerNoticeTier::Configured => {
            format!("Configured via provider idle_notify_agents for {alias}.")
        }
        ConsumerNoticeTier::RecentFallback => {
            format!(
                "Automatic recent-consumer notice for `{gpu_class}`; customize filters or subscribe explicitly with `gpu-run idle-notify add`."
            )
        }
    };

    format!(
        "gpu-switch idle GPU available: {alias} ({prov}, {acct_part}) — {hw} ({vram}, class `{gpu_class}`), {spend}, idle {idle_str} ({lifecycle}).{custom_line}\n\
         Submit work with `--allow-external --opsec` (or `--idle-only` for backfill, e.g. `--gpu-class {gpu_class}`).\n\
         {footer}"
    )
}

fn slot_matches_idle_sub(g: &ExternalGpu, sub: &crate::switch::durable::IdleNotifySub) -> bool {
    if g.state != ExternalGpuState::Ready || g.is_observe_only() || g.active_conn().is_none() {
        return false;
    }
    let authorized = match sub.side {
        Side::Host(0) => true,
        Side::Host(uid) => g.peer_uid() == uid || g.authorized_sides.contains(&sub.side),
        Side::Container => false,
    };
    if !authorized {
        return false;
    }
    if !sub.providers.is_empty()
        && !sub
            .providers
            .iter()
            .any(|p| p.eq_ignore_ascii_case(&g.provider))
    {
        return false;
    }
    if !sub.gpu_classes.is_empty() {
        let cls = crate::protocol::normalize_gpu_class(&g.gpu_class);
        if !sub
            .gpu_classes
            .iter()
            .any(|c| crate::protocol::normalize_gpu_class(c) == cls)
        {
            return false;
        }
    }
    if let Some(min_vram) = sub.min_vram_bytes {
        if g.vram_total_bytes < min_vram {
            return false;
        }
    }
    true
}

fn machine_matches_idle_sub(
    s: &State,
    provider: &str,
    instance_id: &str,
    sub: &crate::switch::durable::IdleNotifySub,
) -> bool {
    s.external_gpus
        .values()
        .any(|g| g.provider == provider && g.instance_id == instance_id && slot_matches_idle_sub(g, sub))
}

fn record_episode_consumer_notified(gov: &mut MachineGovernance, tid: &str) {
    if !gov.idle_episode_consumer_notified.iter().any(|x| x == tid) {
        gov.idle_episode_consumer_notified.push(tid.to_string());
    }
}

/// Dispatches Tier B (`gov.idle_notify_agents`) or Tier C (recent-consumer fallback) direct T3
/// notices when an owner idle warning fires on a job-accepting machine.
#[allow(clippy::too_many_arguments)]
fn dispatch_tier_b_or_c_consumers(
    d: &Daemon,
    gov: &mut MachineGovernance,
    facts: &MachineFacts,
    idle_secs: f64,
    idle_timeout_secs: Option<u64>,
    now_ts: f64,
    cooldown_secs: f64,
    any_tier_a_matched_machine: bool,
    class_recent_consumers: &[RecentConsumer],
    notified_this_tick: &mut HashSet<String>,
) -> bool {
    if !facts.has_ready_job_slot {
        return false;
    }
    let owner_tid = gov
        .owner_agent_id
        .as_deref()
        .and_then(normalized_raw_tid);
    let prune_horizon = RECENT_CONSUMER_TTL_SECS.max(cooldown_secs);
    gov.consumer_last_notified
        .retain(|_, ts| ts.is_finite() && (now_ts - *ts) <= prune_horizon);

    let mut dirty = false;
    if !gov.idle_notify_agents.is_empty() {
        let targets: Vec<String> = gov
            .idle_notify_agents
            .iter()
            .filter_map(|raw| normalized_raw_tid(raw))
            .collect();
        for tid in targets {
            if owner_tid.as_deref() == Some(tid.as_str()) {
                continue;
            }
            if notified_this_tick.contains(&tid) {
                continue;
            }
            if gov
                .consumer_last_notified
                .get(&tid)
                .is_some_and(|&prev| prev.is_finite() && now_ts - prev < cooldown_secs)
            {
                continue;
            }
            let msg = render_consumer_idle_notice(
                facts,
                idle_secs,
                idle_timeout_secs,
                gov.deadline_at,
                now_ts,
                ConsumerNoticeTier::Configured,
            );
            let req_id = format!(
                "gpu-switch:idle-notify:tier-b:{}:{}:{}",
                facts.alias, tid, now_ts as u64
            );
            d.t3.send_direct(&tid, req_id, msg);
            gov.consumer_last_notified.insert(tid.clone(), now_ts);
            record_episode_consumer_notified(gov, &tid);
            notified_this_tick.insert(tid);
            dirty = true;
        }
    } else if !any_tier_a_matched_machine
        && !gov.tier_a_notified_this_episode
        && gov.metered_or_untrusted
    {
        let tier_c_cooldown = cooldown_secs.max(DEFAULT_IDLE_WARN_REPEAT_SECS as f64);
        let mut selected: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let candidates = gov
            .recent_consumer_agents
            .iter()
            .chain(class_recent_consumers.iter());
        for c in candidates {
            if selected.len() >= MAX_FALLBACK_RECENT_CONSUMERS {
                break;
            }
            if !c.last_seen.is_finite() || (now_ts - c.last_seen) > RECENT_CONSUMER_TTL_SECS {
                continue;
            }
            if !facts.side_authorized_for_ready_slot(c.side) {
                continue;
            }
            let Some(raw_tid) = normalized_raw_tid(&c.thread_id) else {
                continue;
            };
            let resolved_tid = match d.t3.cached_title(Some(&format!("T3-{raw_tid}"))) {
                Some(info) if info.is_subagent => {
                    let Some(parent_tid) = info
                        .parent
                        .as_ref()
                        .and_then(|p| normalized_raw_tid(&p.thread_id))
                    else {
                        continue;
                    };
                    if parent_tid.starts_with("thread:delegated-task:") {
                        continue;
                    }
                    parent_tid
                }
                _ => {
                    if raw_tid.starts_with("thread:delegated-task:") {
                        continue;
                    }
                    raw_tid
                }
            };
            if owner_tid.as_deref() == Some(resolved_tid.as_str()) {
                continue;
            }
            if notified_this_tick.contains(&resolved_tid) || !seen.insert(resolved_tid.clone()) {
                continue;
            }
            if gov
                .consumer_last_notified
                .get(&resolved_tid)
                .is_some_and(|&prev| prev.is_finite() && now_ts - prev < tier_c_cooldown)
            {
                continue;
            }
            selected.push(resolved_tid);
        }
        for tid in selected {
            let msg = render_consumer_idle_notice(
                facts,
                idle_secs,
                idle_timeout_secs,
                gov.deadline_at,
                now_ts,
                ConsumerNoticeTier::RecentFallback,
            );
            let req_id = format!(
                "gpu-switch:idle-notify:tier-c:{}:{}:{}",
                facts.alias, tid, now_ts as u64
            );
            d.t3.send_direct(&tid, req_id, msg);
            gov.consumer_last_notified.insert(tid.clone(), now_ts);
            record_episode_consumer_notified(gov, &tid);
            notified_this_tick.insert(tid);
            dirty = true;
        }
    }
    dirty
}

/// Evaluates all active external GPU machines against idle and max-runtime governance policies.
/// Called on every `daemon::reconcile` tick.
pub fn tick(d: &Daemon, s: &mut State, now_ts: f64) {
    let mut dirty = prune_recent_external_consumers(&mut s.recent_external_consumers, now_ts);
    ensure_entries_for_active_machines(s);
    if s.rental_gov.is_empty() {
        if dirty {
            d.keep();
        }
        return;
    }

    let restart_draining = s.restart_drain.is_some();
    let keys: Vec<(String, String)> = s.rental_gov.keys().cloned().collect();
    let mut releases_to_emit: Vec<(String, String, ReleaseReason, String, bool, Option<u64>)> =
        Vec::new();
    let mut durable_dirty = false;

    for (provider, instance_id) in keys {
        let (has_ready, all_draining_or_unhealthy) = {
            let mut any_slot = false;
            let mut has_ready = false;
            let mut all_done = true;
            for g in s
                .external_gpus
                .values()
                .filter(|g| g.provider == provider && g.instance_id == instance_id)
            {
                any_slot = true;
                if g.state == ExternalGpuState::Ready {
                    has_ready = true;
                }
                if !matches!(
                    g.state,
                    ExternalGpuState::Draining | ExternalGpuState::Unhealthy
                ) {
                    all_done = false;
                }
            }
            if !any_slot {
                continue;
            }
            (has_ready, all_done)
        };

        let is_busy = machine_is_busy(s, &provider, &instance_id);
        let facts_snapshot = {
            let gov = s
                .rental_gov
                .get(&(provider.clone(), instance_id.clone()))
                .expect("checked");
            collect_machine_facts(s, &provider, &instance_id, gov.launch_at, now_ts, gov.observe_only)
        };
        let Some(facts) = facts_snapshot else {
            continue;
        };
        let class_recent_consumers: Vec<RecentConsumer> = s
            .recent_external_consumers
            .get(&facts.gpu_class)
            .cloned()
            .unwrap_or_default();
        let matching_sub_indices: Vec<usize> = s
            .durable
            .idle_subs
            .iter()
            .enumerate()
            .filter(|(_, sub)| machine_matches_idle_sub(s, &provider, &instance_id, sub))
            .map(|(idx, _)| idx)
            .collect();
        let any_tier_a_matched_machine = !matching_sub_indices.is_empty();

        // Phase 1: Update machine idle/busy tracking and extension integration.
        let (ready_and_idle, idle_since_snap, is_snoozed, idle_timeout_snap, deadline_at_snap) = {
            let gov = s
                .rental_gov
                .get_mut(&(provider.clone(), instance_id.clone()))
                .expect("checked");

            if prune_recent_consumer_list(&mut gov.recent_consumer_agents, now_ts) {
                dirty = true;
            }

            if has_ready && !gov.ready_observed {
                gov.ready_observed = true;
                dirty = true;
            }

            let prev_ts = gov.last_tick_ts.unwrap_or(now_ts);
            gov.last_tick_ts = Some(now_ts);

            // Integrate busy vs idle seconds inside any active manual idle extension window.
            if let (Some(win_start), Some(win_end)) = (gov.ext_window_start, gov.idle_extended_until)
            {
                let seg_start = prev_ts.max(win_start);
                let seg_end = now_ts.min(win_end);
                let seg_dt = (seg_end - seg_start).max(0.0);
                if seg_dt > 0.0 {
                    if is_busy {
                        gov.ext_window_busy_secs += seg_dt;
                    } else {
                        gov.ext_window_idle_secs += seg_dt;
                    }
                }
            }

            if gov.ready_observed && !all_draining_or_unhealthy {
                if is_busy {
                    if gov.idle_since.is_some()
                        || gov.idle_warned
                        || gov.idle_release_sent
                        || gov.post_ext_release_at.is_some()
                        || gov.last_idle_warn_at.is_some()
                        || gov.idle_warn_count > 0
                        || !gov.idle_episode_consumer_notified.is_empty()
                        || gov.tier_a_notified_this_episode
                    {
                        gov.idle_since = None;
                        gov.idle_warned = false;
                        gov.idle_release_sent = false;
                        gov.post_ext_release_at = None;
                        gov.last_idle_warn_at = None;
                        gov.idle_warn_count = 0;
                        gov.idle_episode_consumer_notified.clear();
                        gov.tier_a_notified_this_episode = false;
                        dirty = true;
                    }
                    if gov
                        .idle_extended_until
                        .is_some_and(|until| now_ts >= until)
                    {
                        gov.idle_extended_until = None;
                        gov.ext_window_start = None;
                        gov.ext_window_secs = 0.0;
                        gov.ext_window_busy_secs = 0.0;
                        gov.ext_window_idle_secs = 0.0;
                        gov.ext_realerted = false;
                        dirty = true;
                    }
                } else {
                    if gov.idle_since.is_none() {
                        gov.idle_since = Some(now_ts);
                        gov.idle_warned = false;
                        gov.idle_release_sent = false;
                        gov.last_idle_warn_at = None;
                        gov.idle_warn_count = 0;
                        gov.idle_episode_consumer_notified.clear();
                        gov.tier_a_notified_this_episode = false;
                        dirty = true;
                    }
                    // In warn-only mode (`idle_timeout_secs` disabled), `idle_extended_until` acts
                    // purely as a snooze window; clear it cleanly on expiry without auto-release.
                    if gov.idle_timeout_secs.filter(|&t| t > 0).is_none()
                        && gov
                            .idle_extended_until
                            .is_some_and(|ext_until| now_ts >= ext_until)
                    {
                        gov.idle_extended_until = None;
                        gov.ext_window_start = None;
                        gov.ext_window_secs = 0.0;
                        gov.ext_window_busy_secs = 0.0;
                        gov.ext_window_idle_secs = 0.0;
                        gov.ext_realerted = false;
                        gov.post_ext_release_at = None;
                        dirty = true;
                    }
                }
            }

            (
                gov.ready_observed && !all_draining_or_unhealthy && !is_busy,
                gov.idle_since,
                gov.idle_extended_until.is_some(),
                gov.idle_timeout_secs.filter(|&t| t > 0),
                gov.deadline_at,
            )
        };

        // Phase 2: Tier A durable consumer idle-availability subscriptions (`s.durable.idle_subs`).
        let mut notified_this_tick: HashSet<String> = HashSet::new();
        let mut tier_a_notified_list: Vec<String> = Vec::new();
        if ready_and_idle && facts.has_ready_job_slot && !is_snoozed && !restart_draining {
            let idle_secs = (now_ts - idle_since_snap.unwrap_or(now_ts)).max(0.0);
            let mkey = crate::switch::durable::IdleNotifySub::machine_key(&provider, &instance_id);
            for sub_idx in matching_sub_indices {
                let sub = &mut s.durable.idle_subs[sub_idx];
                let min_idle_secs = sub.min_idle_secs.max(1);
                let cooldown_secs = sub.cooldown_secs.max(1);
                if idle_secs < min_idle_secs as f64 {
                    continue;
                }
                if sub
                    .last_notified_by_machine
                    .get(&mkey)
                    .is_some_and(|&prev| prev.is_finite() && now_ts - prev < cooldown_secs as f64)
                {
                    continue;
                }
                if notified_this_tick.insert(sub.thread_id.clone()) {
                    let msg = render_consumer_idle_notice(
                        &facts,
                        idle_secs,
                        idle_timeout_snap,
                        deadline_at_snap,
                        now_ts,
                        ConsumerNoticeTier::Subscription {
                            sub_id: sub.sub_id,
                            custom_message: sub.message.as_deref(),
                        },
                    );
                    let req_id = format!(
                        "gpu-switch:idle-notify:sub{}:{}:{}",
                        sub.sub_id, facts.alias, now_ts as u64
                    );
                    d.t3.send_direct(&sub.thread_id, req_id, msg);
                    tier_a_notified_list.push(sub.thread_id.clone());
                }
                sub.last_notified_by_machine.insert(mkey.clone(), now_ts);
                sub.prune_stale_history(now_ts);
                durable_dirty = true;
            }
        }

        // Phase 3: Owner idle governance (auto-teardown OR warn-only) + Tier B/C consumer routing + deadline.
        let gov = s
            .rental_gov
            .get_mut(&(provider.clone(), instance_id.clone()))
            .expect("checked");

        if !tier_a_notified_list.is_empty() {
            gov.tier_a_notified_this_episode = true;
            for tid in &tier_a_notified_list {
                record_episode_consumer_notified(gov, tid);
                gov.consumer_last_notified.insert(tid.clone(), now_ts);
            }
            dirty = true;
        }

        if ready_and_idle {
            if let Some(idle_timeout) = gov.idle_timeout_secs.filter(|&t| t > 0) {
                // ---- Auto-teardown mode ----
                let post_ext_grace = gov
                    .effective_idle_warn_secs()
                    .unwrap_or_else(|| DEFAULT_IDLE_WARN_SECS.min(idle_timeout / 2))
                    .min(120);

                if let Some(ext_until) = gov.idle_extended_until {
                    let ext_start = gov
                        .ext_window_start
                        .unwrap_or(ext_until - gov.ext_window_secs);
                    let elapsed_in_ext = (now_ts - ext_start).max(0.0);
                    let reached_80_pct = gov.ext_window_secs > 0.0
                        && elapsed_in_ext >= gov.ext_window_secs * 0.8;
                    let expired = now_ts >= ext_until;

                    if !gov.ext_realerted
                        && (reached_80_pct || expired)
                        && gov.ext_window_idle_secs > gov.ext_window_busy_secs
                    {
                        let tracked =
                            (gov.ext_window_idle_secs + gov.ext_window_busy_secs).max(1e-6);
                        let idle_pct = ((gov.ext_window_idle_secs / tracked) * 100.0)
                            .round()
                            .clamp(0.0, 100.0) as u32;
                        let ext_secs_u64 = gov.ext_window_secs.round().max(1.0) as u64;
                        let summary =
                            format!("idle {idle_pct}% of the last {ext_secs_u64}s extension");
                        let release_at = ext_until + (post_ext_grace as f64);
                        gov.ext_realerted = true;
                        gov.idle_warned = true;
                        gov.last_idle_warn_at = Some(now_ts);
                        gov.post_ext_release_at = Some(release_at);
                        gov.emergency_seq = gov.emergency_seq.saturating_add(1);
                        let variant = gov.message_variant_idx;
                        gov.message_variant_idx = gov.message_variant_idx.wrapping_add(1);
                        let emergency_id = format!(
                            "gpu-switch:rental-idle:{}:{}",
                            facts.alias, gov.emergency_seq
                        );
                        let idle_secs = (now_ts - gov.idle_since.unwrap_or(now_ts)).max(0.0);
                        let remaining = (release_at - now_ts).max(0.0);
                        let msg = render_idle_emergency_message(
                            variant,
                            &emergency_id,
                            &facts,
                            idle_secs,
                            remaining,
                            Some(&summary),
                        );
                        if let Some(owner) = gov.owner_agent_id.as_deref() {
                            d.t3.send_emergency(
                                owner,
                                emergency_id,
                                "rental_idle_extension".into(),
                                msg,
                                DEFAULT_ACK_TIMEOUT_SECS,
                                build_emergency_metadata(&facts),
                            );
                        }
                        dirty = true;
                    } else if expired && !gov.ext_realerted {
                        // Extension finished with <=50% idle (machine was mostly used):
                        // clear extension state and resume normal idle countdown.
                        gov.idle_extended_until = None;
                        gov.ext_window_start = None;
                        gov.ext_window_secs = 0.0;
                        gov.ext_window_busy_secs = 0.0;
                        gov.ext_window_idle_secs = 0.0;
                        gov.post_ext_release_at = None;
                        dirty = true;
                    }

                    if let Some(release_at) = gov.post_ext_release_at {
                        if !gov.idle_release_sent && now_ts >= release_at {
                            gov.idle_release_sent = true;
                            let idle_secs = (now_ts - gov.idle_since.unwrap_or(now_ts)).max(0.0);
                            releases_to_emit.push((
                                provider.clone(),
                                instance_id.clone(),
                                ReleaseReason::IdleTimeout,
                                format!(
                                    "idle timeout exceeded after extension ({} idle)",
                                    format_duration_compact(idle_secs)
                                ),
                                true,
                                Some(0),
                            ));
                            dirty = true;
                        }
                    }
                }

                // Normal (non-extended) idle warning & auto-release.
                if gov.idle_extended_until.is_none() {
                    let idle_since = gov.idle_since.unwrap_or(now_ts);
                    let idle_secs = (now_ts - idle_since).max(0.0);
                    let release_at = idle_since + idle_timeout as f64;

                    if let Some(effective_warn) = gov.effective_idle_warn_secs() {
                        if !gov.idle_warned && idle_secs >= effective_warn as f64 {
                            let cooldown = gov
                                .effective_idle_warn_repeat_secs()
                                .unwrap_or(DEFAULT_IDLE_WARN_REPEAT_SECS)
                                as f64;
                            if !restart_draining
                                && dispatch_tier_b_or_c_consumers(
                                    d,
                                    gov,
                                    &facts,
                                    idle_secs,
                                    Some(idle_timeout),
                                    now_ts,
                                    cooldown,
                                    any_tier_a_matched_machine,
                                    &class_recent_consumers,
                                    &mut notified_this_tick,
                                )
                            {
                                dirty = true;
                            }
                            gov.idle_warned = true;
                            gov.last_idle_warn_at = Some(now_ts);
                            gov.emergency_seq = gov.emergency_seq.saturating_add(1);
                            let variant = gov.message_variant_idx;
                            gov.message_variant_idx = gov.message_variant_idx.wrapping_add(1);
                            let emergency_id = format!(
                                "gpu-switch:rental-idle:{}:{}",
                                facts.alias, gov.emergency_seq
                            );
                            let remaining = (release_at - now_ts).max(0.0);
                            let msg = render_idle_emergency_message(
                                variant,
                                &emergency_id,
                                &facts,
                                idle_secs,
                                remaining,
                                None,
                            );
                            if let Some(owner) = gov.owner_agent_id.as_deref() {
                                d.t3.send_emergency(
                                    owner,
                                    emergency_id,
                                    "rental_idle".into(),
                                    msg,
                                    DEFAULT_ACK_TIMEOUT_SECS,
                                    build_emergency_metadata(&facts),
                                );
                            }
                            dirty = true;
                        }
                    }

                    if !gov.idle_release_sent && now_ts >= release_at {
                        gov.idle_release_sent = true;
                        releases_to_emit.push((
                            provider.clone(),
                            instance_id.clone(),
                            ReleaseReason::IdleTimeout,
                            format!(
                                "machine idle for {} (limit {}s)",
                                format_duration_compact(idle_secs),
                                idle_timeout
                            ),
                            true,
                            Some(0),
                        ));
                        dirty = true;
                    }
                }
            } else if gov.idle_extended_until.is_none() {
                // ---- Warn-only mode (`idle_timeout_secs` disabled; never emits ReleaseReason::IdleTimeout) ----
                if let Some(warn_secs) = gov.effective_idle_warn_secs() {
                    let idle_since = gov.idle_since.unwrap_or(now_ts);
                    let idle_secs = (now_ts - idle_since).max(0.0);
                    let repeat_secs = gov.effective_idle_warn_repeat_secs();
                    let first_due = (!gov.idle_warned || gov.last_idle_warn_at.is_none())
                        && idle_secs >= warn_secs as f64;
                    let repeat_due = gov.idle_warned
                        && repeat_secs.is_some_and(|rep| {
                            gov.last_idle_warn_at
                                .is_some_and(|last| now_ts - last >= rep as f64)
                        });
                    if first_due || repeat_due {
                        let cooldown =
                            repeat_secs.unwrap_or(DEFAULT_IDLE_WARN_REPEAT_SECS) as f64;
                        if !restart_draining
                            && dispatch_tier_b_or_c_consumers(
                                d,
                                gov,
                                &facts,
                                idle_secs,
                                None,
                                now_ts,
                                cooldown,
                                any_tier_a_matched_machine,
                                &class_recent_consumers,
                                &mut notified_this_tick,
                            )
                        {
                            dirty = true;
                        }
                        gov.idle_warned = true;
                        gov.last_idle_warn_at = Some(now_ts);
                        gov.idle_warn_count = gov.idle_warn_count.saturating_add(1);
                        gov.emergency_seq = gov.emergency_seq.saturating_add(1);
                        let variant = gov.message_variant_idx;
                        gov.message_variant_idx = gov.message_variant_idx.wrapping_add(1);
                        let emergency_id = format!(
                            "gpu-switch:rental-idle-warn:{}:{}",
                            facts.alias, gov.emergency_seq
                        );
                        let msg = render_warn_only_idle_emergency_message(
                            variant,
                            &emergency_id,
                            &facts,
                            idle_secs,
                            gov.idle_warn_count,
                            repeat_secs,
                            &gov.idle_episode_consumer_notified,
                        );
                        if let Some(owner) = gov.owner_agent_id.as_deref() {
                            d.t3.send_emergency(
                                owner,
                                emergency_id,
                                "rental_idle_warn".into(),
                                msg,
                                DEFAULT_ACK_TIMEOUT_SECS,
                                build_emergency_metadata(&facts),
                            );
                        }
                        dirty = true;
                    }
                }
            }
        }

        // ---- Max-runtime deadline governance (launch-anchored; runs even while busy/provisioning/draining) ----
        if let Some(deadline_at) = gov.deadline_at {
            let remaining = deadline_at - now_ts;
            if let Some(warn_lead) = gov.deadline_warn_lead_secs() {
                if !gov.deadline_warned && remaining <= warn_lead {
                    gov.deadline_warned = true;
                    gov.emergency_seq = gov.emergency_seq.saturating_add(1);
                    let variant = gov.message_variant_idx;
                    gov.message_variant_idx = gov.message_variant_idx.wrapping_add(1);
                    let emergency_id = format!(
                        "gpu-switch:rental-deadline:{}:{}",
                        facts.alias, gov.emergency_seq
                    );
                    let msg = render_deadline_emergency_message(
                        variant,
                        &emergency_id,
                        &facts,
                        remaining.max(0.0),
                    );
                    if let Some(owner) = gov.owner_agent_id.as_deref() {
                        d.t3.send_emergency(
                            owner,
                            emergency_id,
                            "rental_deadline".into(),
                            msg,
                            DEFAULT_ACK_TIMEOUT_SECS,
                            build_emergency_metadata(&facts),
                        );
                    }
                    dirty = true;
                }
            }

            let grace_secs = gov.effective_max_runtime_grace_secs();
            if !gov.deadline_release_sent && now_ts >= deadline_at {
                gov.deadline_release_sent = true;
                gov.deadline_release_at = Some(now_ts);
                releases_to_emit.push((
                    provider.clone(),
                    instance_id.clone(),
                    ReleaseReason::MaxRuntime,
                    format!("max runtime deadline reached (grace {grace_secs}s)"),
                    false,
                    Some(grace_secs),
                ));
                dirty = true;
            }

            let force_at = gov.deadline_release_at.unwrap_or(deadline_at) + grace_secs as f64;
            if gov.deadline_release_sent && !gov.deadline_force_sent && now_ts >= force_at {
                gov.deadline_force_sent = true;
                releases_to_emit.push((
                    provider.clone(),
                    instance_id.clone(),
                    ReleaseReason::MaxRuntime,
                    "max runtime grace period elapsed; forcing release".into(),
                    true,
                    Some(0),
                ));
                dirty = true;
            }
        }
    }

    for (provider, instance_id, reason_kind, reason, force, grace_secs) in releases_to_emit {
        emit_machine_release(
            d,
            s,
            &provider,
            &instance_id,
            reason_kind,
            reason,
            force,
            grace_secs,
            now_ts,
            true,
        );
    }
    if durable_dirty {
        super::durable::save_durable(d, s);
    }
    if dirty {
        d.keep();
    }
}

/// Computes the shortest duration until the next governance alert or teardown threshold so
/// `daemon::run` wakes promptly without busy polling.
pub fn next_deadline(s: &State, now_ts: f64) -> Option<Duration> {
    let mut earliest: Option<f64> = None;
    let mut consider = |ts: f64| {
        if ts.is_finite() {
            earliest = Some(earliest.map_or(ts, |cur| cur.min(ts)));
        }
    };

    for gov in s.rental_gov.values() {
        let machine_active = s.external_gpus.values().any(|g| {
            g.provider == gov.provider
                && g.instance_id == gov.instance_id
                && !matches!(
                    g.state,
                    ExternalGpuState::Draining | ExternalGpuState::Unhealthy
                )
        });

        if machine_active && gov.ready_observed {
            if let Some(idle_since) = gov.idle_since {
                if let Some(idle_timeout) = gov.idle_timeout_secs.filter(|&t| t > 0) {
                    if let Some(ext_until) = gov.idle_extended_until {
                        if !gov.ext_realerted {
                            let ext_start = gov
                                .ext_window_start
                                .unwrap_or(ext_until - gov.ext_window_secs);
                            if gov.ext_window_secs > 0.0 {
                                consider(ext_start + gov.ext_window_secs * 0.8);
                            }
                            consider(ext_until);
                        }
                        if let Some(release_at) = gov.post_ext_release_at {
                            if !gov.idle_release_sent {
                                consider(release_at);
                            }
                        }
                    } else {
                        if !gov.idle_warned {
                            if let Some(effective_warn) = gov.effective_idle_warn_secs() {
                                consider(idle_since + effective_warn as f64);
                            }
                        }
                        if !gov.idle_release_sent {
                            consider(idle_since + idle_timeout as f64);
                        }
                    }
                } else {
                    // Warn-only mode (`idle_timeout_secs` disabled).
                    if let Some(ext_until) = gov.idle_extended_until {
                        consider(ext_until);
                    } else if let Some(warn_secs) = gov.effective_idle_warn_secs() {
                        if !gov.idle_warned || gov.last_idle_warn_at.is_none() {
                            consider(idle_since + warn_secs as f64);
                        } else if let (Some(repeat_secs), Some(last_warn)) =
                            (gov.effective_idle_warn_repeat_secs(), gov.last_idle_warn_at)
                        {
                            consider(last_warn + repeat_secs as f64);
                        }
                    }
                }

                // Tier A durable consumer idle-notification subscriptions.
                if s.restart_drain.is_none() && gov.idle_extended_until.is_none() {
                    let mkey = crate::switch::durable::IdleNotifySub::machine_key(
                        &gov.provider,
                        &gov.instance_id,
                    );
                    for sub in &s.durable.idle_subs {
                        if !machine_matches_idle_sub(s, &gov.provider, &gov.instance_id, sub) {
                            continue;
                        }
                        let min_idle_secs = sub.min_idle_secs.max(1);
                        let cooldown_secs = sub.cooldown_secs.max(1);
                        let min_idle_due = idle_since + min_idle_secs as f64;
                        let due = match sub
                            .last_notified_by_machine
                            .get(&mkey)
                            .copied()
                            .filter(|t| t.is_finite())
                        {
                            Some(last) => min_idle_due.max(last + cooldown_secs as f64),
                            None => min_idle_due,
                        };
                        consider(due);
                    }
                }
            }
        }

        if let Some(deadline_at) = gov.deadline_at {
            if !gov.deadline_warned {
                if let Some(lead) = gov.deadline_warn_lead_secs() {
                    consider(deadline_at - lead);
                }
            }
            if !gov.deadline_release_sent {
                consider(deadline_at);
            } else if !gov.deadline_force_sent {
                let grace_secs = gov.effective_max_runtime_grace_secs();
                consider(gov.deadline_release_at.unwrap_or(deadline_at) + grace_secs as f64);
            }
        }
    }

    earliest.map(|ts| Duration::try_from_secs_f64((ts - now_ts).max(0.0)).unwrap_or(Duration::MAX))
}

/// Resolves an active external machine `(provider, instance_id, alias)` by `machine_alias`,
/// `device_alias`, `gpu_id`, `machine_id`, or `instance_id`, enforcing host UID authorization.
pub fn resolve_machine_target(
    s: &State,
    viewer: Side,
    target: &str,
) -> Result<(String, String, String), String> {
    let Side::Host(uid) = viewer else {
        return Err("rental governance commands are only allowed on the host socket".into());
    };
    let q = target.trim();
    if q.is_empty() {
        return Err("rental target must not be empty".into());
    }

    let mut matched: BTreeMap<(String, String), String> = BTreeMap::new();
    for g in s.external_gpus.values() {
        if uid != 0 && g.peer_uid() != uid && !g.authorized_sides.contains(&viewer) {
            continue;
        }
        let alias = s
            .machine_aliases
            .get_alias(&g.provider, &g.instance_id)
            .map(str::to_string)
            .unwrap_or_else(|| g.machine_id());
        let dev_alias = format!("{alias}:{}", g.device_ordinal);
        if g.gpu_id == q
            || dev_alias == q
            || alias == q
            || g.machine_id() == q
            || g.instance_id == q
        {
            matched.insert((g.provider.clone(), g.instance_id.clone()), alias);
        }
    }

    match matched.len() {
        0 => Err(format!("no active external rental matching {q:?}")),
        1 => {
            let ((provider, instance_id), alias) = matched.into_iter().next().expect("len == 1");
            Ok((provider, instance_id, alias))
        }
        _ => {
            let names: Vec<String> = matched.into_values().collect();
            Err(format!(
                "ambiguous rental target {q:?}; matches [{}]",
                names.join(", ")
            ))
        }
    }
}

/// Handles `Request::RentalStop`.
#[allow(clippy::too_many_arguments)]
pub fn stop_machine(
    d: &Daemon,
    s: &mut State,
    viewer: Side,
    target: &str,
    reason: Option<String>,
    force: bool,
    grace_secs: Option<u64>,
    now_ts: f64,
) -> Result<String, String> {
    let (provider, instance_id, alias) = resolve_machine_target(s, viewer, target)?;
    let why = reason
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if force {
                "manual force stop".into()
            } else {
                "manual stop".into()
            }
        });
    let (reason_kind, eff_grace) = if force {
        (ReleaseReason::ForceStop, Some(0))
    } else {
        (
            ReleaseReason::ManualStop,
            Some(grace_secs.unwrap_or(MANUAL_STOP_DEFAULT_GRACE_SECS)),
        )
    };
    let obs = s
        .rental_gov
        .get(&(provider.clone(), instance_id.clone()))
        .map(|g| g.observe_only)
        .unwrap_or(false);
    let slots = emit_machine_release(
        d,
        s,
        &provider,
        &instance_id,
        reason_kind,
        why.clone(),
        force,
        eff_grace,
        now_ts,
        true,
    );
    let verb = if obs {
        "detaching observe-only rental"
    } else if force {
        "force-stopping rental"
    } else {
        "stopping rental"
    };
    let grace_note = match eff_grace {
        Some(0) => "immediate".to_string(),
        Some(g) => format!("grace {g}s"),
        None => "default grace".to_string(),
    };
    eprintln!("gpu-switch: {verb} {alias} ({slots} GPU slot(s), {grace_note}): {why}");
    Ok(format!(
        "{verb} {alias} ({slots} GPU slot(s), {grace_note}): {why}"
    ))
}

/// Handles `Request::RentalExtendDeadline`.
#[allow(clippy::too_many_arguments)]
pub fn extend_deadline(
    d: &Daemon,
    s: &mut State,
    viewer: Side,
    target: &str,
    add_secs: Option<u64>,
    deadline_unix: Option<f64>,
    reason: Option<String>,
    now_ts: f64,
) -> Result<String, String> {
    match (add_secs, deadline_unix) {
        (Some(_), Some(_)) | (None, None) => {
            return Err("specify exactly one of add_secs or deadline_unix".into());
        }
        (Some(0), None) => {
            return Err("add_secs must be greater than 0".into());
        }
        (None, Some(u)) if !u.is_finite() || u <= now_ts => {
            return Err("deadline_unix must be a finite Unix timestamp in the future".into());
        }
        _ => {}
    }

    ensure_entries_for_active_machines(s);
    let (provider, instance_id, alias) = resolve_machine_target(s, viewer, target)?;
    let gov = s
        .rental_gov
        .get_mut(&(provider, instance_id))
        .ok_or_else(|| format!("governance state missing for {alias}"))?;

    let new_deadline = match (add_secs, deadline_unix) {
        (Some(add), None) => gov.deadline_at.unwrap_or(now_ts).max(now_ts) + add as f64,
        (None, Some(until)) => until,
        _ => unreachable!(),
    };
    gov.deadline_at = Some(new_deadline);
    gov.deadline_warned = false;
    gov.deadline_release_sent = false;
    gov.deadline_release_at = None;
    gov.deadline_force_sent = false;
    d.keep();

    let rem = format_duration_compact((new_deadline - now_ts).max(0.0));
    let why_suffix = reason
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .map(|r| format!(" ({r})"))
        .unwrap_or_default();
    eprintln!(
        "gpu-switch: extended rental deadline for {alias} to {:.0} ({rem} remaining){why_suffix}",
        new_deadline
    );
    Ok(format!(
        "extended deadline for {alias}: new deadline {:.0} ({rem} remaining){why_suffix}",
        new_deadline
    ))
}

/// Handles `Request::RentalExtendIdle`.
#[allow(clippy::too_many_arguments)]
pub fn extend_idle(
    d: &Daemon,
    s: &mut State,
    viewer: Side,
    target: &str,
    secs: u64,
    reason: Option<String>,
    now_ts: f64,
) -> Result<String, String> {
    if secs == 0 || secs > MAX_IDLE_EXTENSION_SECS {
        return Err(
            "idle extension must be between 1 and 600 seconds (max 10 minutes)".into(),
        );
    }

    ensure_entries_for_active_machines(s);
    let (provider, instance_id, alias) = resolve_machine_target(s, viewer, target)?;
    let gov = s
        .rental_gov
        .get_mut(&(provider, instance_id))
        .ok_or_else(|| format!("governance state missing for {alias}"))?;

    let ext_until = now_ts + secs as f64;
    gov.idle_extended_until = Some(ext_until);
    gov.extension_count = gov.extension_count.saturating_add(1);
    gov.ext_window_start = Some(now_ts);
    gov.ext_window_secs = secs as f64;
    gov.ext_window_busy_secs = 0.0;
    gov.ext_window_idle_secs = 0.0;
    gov.ext_realerted = false;
    gov.idle_release_sent = false;
    gov.post_ext_release_at = None;
    gov.last_tick_ts = Some(now_ts);
    let ext_num = gov.extension_count;
    d.keep();

    let why_suffix = reason
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .map(|r| format!(" ({r})"))
        .unwrap_or_default();
    eprintln!(
        "gpu-switch: extended idle window for {alias} by {secs}s (extension #{ext_num}, until {:.0}){why_suffix}",
        ext_until
    );
    Ok(format!(
        "extended idle window for {alias} by {secs}s (extension #{ext_num}, until {:.0}){why_suffix}",
        ext_until
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        ClientMsg, ExecutionTarget, ExternalJobSignal, JobSpec, MachineBilling, Mode, RunnerEvent,
        ShutdownKind, Sig,
    };
    use crate::switch::control::tests::{daemon, enter, spec, submit};
    use crate::switch::external::{register_gpu, update_telemetry_at};
    use crate::protocol::ExternalGpuTelemetryUpdate;
    use tokio::sync::mpsc;

    const TEST_OWNER: &str = "T3-11111111-2222-4333-8444-555555555555";
    const TEST_OWNER_TID: &str = "11111111-2222-4333-8444-555555555555";
    const SIDE: Side = Side::Host(1000);

    fn b200_slot(
        inst: &str,
        ord: u32,
        state: ExternalGpuState,
        idle_timeout: Option<u64>,
        idle_warn: Option<u64>,
        max_runtime: Option<u64>,
        prov_start: Option<f64>,
    ) -> ExternalGpuRegistration {
        ExternalGpuRegistration::untrusted_opsec(
            format!("nebius-{inst}:{ord}"),
            "nebius",
            inst,
            ord,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            serde_json::json!({"host": format!("{inst}.internal"), "ordinal": ord}),
        )
        .with_owner_agent_id(TEST_OWNER)
        .with_state(state)
        .with_idle_timeout_secs(idle_timeout)
        .with_idle_warn_secs(idle_warn)
        .with_max_runtime_secs(max_runtime)
        .with_provision_started_at(prov_start)
        .with_billing(Some(MachineBilling {
            account: "nebius-main".into(),
            unit: "USD".into(),
            cost_per_hour: 64.0,
            remaining_budget: Some(500.0),
            spent: Some(12.5),
        }))
    }

    #[test]
    fn all_rotating_emergency_message_banks_are_distinct_and_complete() {
        let facts = MachineFacts {
            alias: "nebius-1".into(),
            provider: "nebius".into(),
            instance_id: "b200-node".into(),
            primary_gpu_id: "nebius-b200-node:0".into(),
            gpu_ids: (0..8).map(|i| format!("nebius-b200-node:{i}")).collect(),
            gpu_name: "NVIDIA B200".into(),
            gpu_class: "b200".into(),
            vram_total_bytes: 180u64 << 30,
            slot_count: 8,
            account: Some("nebius-main".into()),
            spend_summary: "12.50 USD @ 64.00 USD/hr".into(),
            observe_only: false,
            has_ready_job_slot: true,
            ready_slots_auth: vec![(1000, vec![Side::Host(1000)])],
        };

        let mut idle_msgs = HashSet::new();
        for idx in 0..IDLE_TEMPLATE_COUNT {
            let eid = format!("gpu-switch:rental-idle:nebius-1:{}", idx + 1);
            let msg = render_idle_emergency_message(
                idx,
                &eid,
                &facts,
                125.0,
                475.0,
                Some("idle 88% of the last 300s extension"),
            );
            assert!(msg.contains("t3_emergency_ack"), "variant {idx}: {msg}");
            assert!(msg.contains(&eid), "variant {idx}: {msg}");
            assert!(msg.contains("nebius-1"), "variant {idx}: {msg}");
            assert!(msg.contains("nebius-main"), "variant {idx}: {msg}");
            assert!(msg.contains("8x NVIDIA B200"), "variant {idx}: {msg}");
            assert!(msg.contains("12.50 USD @ 64.00 USD/hr"), "variant {idx}: {msg}");
            assert!(msg.contains("idle 88% of the last 300s extension"), "variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental stop nebius-1"), "variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental extend-idle nebius-1"), "variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental extend-deadline nebius-1"), "variant {idx}: {msg}");
            idle_msgs.insert(msg);
        }
        assert_eq!(idle_msgs.len(), IDLE_TEMPLATE_COUNT);
        let meta = build_emergency_metadata(&facts);
        let obj = meta.as_object().expect("metadata must be JSON object");
        for (k, v) in obj {
            assert!(
                v.is_string(),
                "T3 EmergencyMetadata requires Record<string, string>, but {k} was {v:?}"
            );
        }
        assert_eq!(obj["gpuCount"], "8");
        assert_eq!(obj["observeOnly"], "false");
        assert_eq!(
            obj["gpuIds"],
            (0..8)
                .map(|i| format!("nebius-b200-node:{i}"))
                .collect::<Vec<_>>()
                .join(",")
        );

        let mut dl_msgs = HashSet::new();
        for idx in 0..DEADLINE_TEMPLATE_COUNT {
            let eid = format!("gpu-switch:rental-deadline:nebius-1:{}", idx + 1);
            let msg = render_deadline_emergency_message(idx, &eid, &facts, 240.0);
            assert!(msg.contains("t3_emergency_ack"), "dl variant {idx}: {msg}");
            assert!(msg.contains(&eid), "dl variant {idx}: {msg}");
            assert!(msg.contains("nebius-1"), "dl variant {idx}: {msg}");
            assert!(msg.contains("nebius-main"), "dl variant {idx}: {msg}");
            assert!(msg.contains("8x NVIDIA B200"), "dl variant {idx}: {msg}");
            assert!(msg.contains("12.50 USD @ 64.00 USD/hr"), "dl variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental stop nebius-1"), "dl variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental extend-idle nebius-1"), "dl variant {idx}: {msg}");
            assert!(msg.contains("gpu-run rental extend-deadline nebius-1"), "dl variant {idx}: {msg}");
            dl_msgs.insert(msg);
        }
        assert_eq!(dl_msgs.len(), DEADLINE_TEMPLATE_COUNT);
    }

    #[test]
    fn provisioning_excluded_from_idle_clock_and_max_runtime_anchored_at_launch() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let launch_ts = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "boot-vm",
            0,
            ExternalGpuState::Provisioning,
            Some(120),
            Some(60),
            Some(600),
            Some(launch_ts),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, tx, reg).unwrap());

        // Advance 400s while still Provisioning: idle_since must stay None and NO idle emergency fires.
        d.with(|s| {
            tick(&d, s, launch_ts + 100.0);
            tick(&d, s, launch_ts + 400.0);
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "boot-vm".into()))
                .unwrap();
            assert!(!gov.ready_observed);
            assert_eq!(gov.idle_since, None);
            assert!(!gov.idle_warned);
            // launch_at is anchored at provision_started_at, so deadline_at == launch_ts + 600.0.
            assert_eq!(gov.launch_at, launch_ts);
            assert_eq!(gov.deadline_at, Some(launch_ts + 600.0));
        });
        assert!(d.t3.emergency_log.lock().unwrap().is_empty());

        // At launch + 490s (110s <= 120s lead for 600s max_runtime), deadline warning fires even while Provisioning.
        d.with(|s| tick(&d, s, launch_ts + 490.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].reason, "rental_deadline");
            assert_eq!(log[0].thread_id, TEST_OWNER_TID);
        }

        // Transition to Ready at launch + 500s -> idle clock begins ONLY now!
        d.with(|s| {
            update_telemetry_at(
                &d,
                s,
                1,
                ExternalGpuTelemetryUpdate::for_gpu("nebius-boot-vm:0")
                    .with_state(ExternalGpuState::Ready),
                1_000_000_000,
            )
            .unwrap();
            tick(&d, s, launch_ts + 500.0);
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "boot-vm".into()))
                .unwrap();
            assert!(gov.ready_observed);
            assert_eq!(gov.idle_since, Some(launch_ts + 500.0));
        });

        // At launch + 600s -> max_runtime graceful ReleaseRental (force=false, grace_secs=Some(60)).
        d.with(|s| tick(&d, s, launch_ts + 600.0));
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                gpu_id,
                instance_id,
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(gpu_id, "nebius-boot-vm:0");
                assert_eq!(instance_id, "boot-vm");
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(!force);
                assert_eq!(grace_secs, Some(60));
            }
            other => panic!("unexpected event: {other:?}"),
        }

        // Still registered at launch + 660s -> follow-up forced ReleaseRental (force=true, grace_secs=Some(0)).
        d.with(|s| tick(&d, s, launch_ts + 660.0));
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(force);
                assert_eq!(grace_secs, Some(0));
            }
            other => panic!("unexpected event: {other:?}"),
        }
        // Only one follow-up force event is ever emitted.
        d.with(|s| tick(&d, s, launch_ts + 720.0));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn eight_gpu_sibling_machine_idles_only_when_all_eight_idle_and_emits_single_release() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // Register 8x B200 with short 120s idle timeout / 60s warn.
        d.with(|s| {
            for ord in 0..8u32 {
                let reg = b200_slot(
                    "8xb200",
                    ord,
                    ExternalGpuState::Ready,
                    Some(120),
                    Some(60),
                    None,
                    Some(t0),
                );
                register_gpu(&d, s, 1, 1000, tx.clone(), reg).unwrap();
            }
        });

        // Run a single job on slot 5 of 8 -> entire 8-GPU machine must stay NON-idle!
        let (job_id, _) = enter(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                execution_target: Some(ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    allowed_gpu_classes: vec!["b200".into()],
                    ..Default::default()
                }),
                ..spec(Some("uid-1000"))
            },
            false,
            None,
        );
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-8xb200:5".into());
            tick(&d, s, t0 + 10.0);
            tick(&d, s, t0 + 300.0);
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "8xb200".into()))
                .unwrap();
            assert_eq!(gov.idle_since, None);
        });
        assert!(d.t3.emergency_log.lock().unwrap().is_empty());
        assert!(rx.try_recv().is_err());

        // Finish job on slot 5, but add a matching queued B200 job -> machine still NOT idle.
        let (queued_b200, _) = enter(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                execution_target: Some(ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    allowed_gpu_classes: vec!["b200".into()],
                    ..Default::default()
                }),
                ..spec(Some("uid-1000"))
            },
            false,
            None,
        );
        d.with(|s| {
            s.job_mut(SIDE, job_id).unwrap().state = JobState::Done;
            tick(&d, s, t0 + 400.0);
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "8xb200".into()))
                .unwrap();
            assert_eq!(gov.idle_since, None);
        });

        // Cancel the queued job -> all 8 GPUs idle + no matching queued work -> idle clock starts at t0 + 500.
        d.with(|s| {
            s.job_mut(SIDE, queued_b200).unwrap().state = JobState::Cancelled;
            tick(&d, s, t0 + 500.0);
            tick(&d, s, t0 + 559.0);
        });
        assert!(d.t3.emergency_log.lock().unwrap().is_empty());

        // At +60s idle (t0 + 560s): 1 emergency alert fires with t3_emergency_ack + rental commands.
        d.with(|s| tick(&d, s, t0 + 560.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].reason, "rental_idle");
            assert_eq!(log[0].ack_timeout_secs, 90);
            assert!(log[0].message.contains("t3_emergency_ack"));
            assert!(log[0].message.contains(&log[0].emergency_id));
            assert!(log[0].message.contains("8x NVIDIA B200"));
            assert!(log[0].message.contains("gpu-run rental stop"));
            assert!(log[0].message.contains("gpu-run rental extend-idle"));
            assert!(log[0].message.contains("gpu-run rental extend-deadline"));
        }

        // At +120s idle (t0 + 620s): all 8 slots become Draining and ONE deduplicated ReleaseRental is emitted.
        d.with(|s| {
            tick(&d, s, t0 + 620.0);
            for ord in 0..8u32 {
                assert_eq!(
                    s.external_gpus
                        .get(&format!("nebius-8xb200:{ord}"))
                        .unwrap()
                        .state,
                    ExternalGpuState::Draining
                );
            }
        });
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                gpu_id,
                instance_id,
                gpu_ids,
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(gpu_id, "nebius-8xb200:0");
                assert_eq!(instance_id, "8xb200");
                assert_eq!(gpu_ids.len(), 8);
                assert_eq!(gpu_ids[0], "nebius-8xb200:0");
                assert_eq!(gpu_ids[7], "nebius-8xb200:7");
                assert_eq!(reason_kind, ReleaseReason::IdleTimeout);
                assert!(force);
                assert_eq!(grace_secs, Some(0));
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(
            rx.try_recv().is_err(),
            "8-GPU machine must emit strictly ONE deduplicated ReleaseRental"
        );
    }

    #[test]
    fn extend_idle_cap_over_50pct_idle_realerts_with_different_wording_then_releases() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // Default flexible rental (idle_timeout_secs=None -> 600s, idle_warn_secs=None -> 120s).
        let reg = b200_slot("colab-flex", 0, ExternalGpuState::Ready, None, None, None, Some(t0));
        d.with(|s| register_gpu(&d, s, 1, 1000, tx, reg).unwrap());

        // Start idle at t0, trigger default 120s warning at t0 + 120.
        d.with(|s| {
            tick(&d, s, t0);
            tick(&d, s, t0 + 119.0);
            assert!(d.t3.emergency_log.lock().unwrap().is_empty());
            tick(&d, s, t0 + 120.0);
        });
        let first_msg = {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].reason, "rental_idle");
            log[0].message.clone()
        };

        // Hard cap validation: 0s and 601s MUST fail; 300s and 600s succeed.
        d.with(|s| {
            let err0 = extend_idle(&d, s, SIDE, "nebius-1", 0, None, t0 + 130.0).unwrap_err();
            assert!(err0.contains("1 and 600"));
            let err601 = extend_idle(&d, s, SIDE, "nebius-1", 601, None, t0 + 130.0).unwrap_err();
            assert!(err601.contains("1 and 600"));
            extend_idle(
                &d,
                s,
                SIDE,
                "nebius-1",
                300,
                Some("loading weights".into()),
                t0 + 130.0,
            )
            .unwrap();
        });

        // Advance through 80% of 300s extension (240s elapsed -> t0 + 370s) while remaining idle:
        // >50% idle across the extension triggers a DIFFERENTLY WORDED emergency re-alert!
        d.with(|s| {
            tick(&d, s, t0 + 250.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
            tick(&d, s, t0 + 370.0);
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].reason, "rental_idle_extension");
            assert_ne!(log[1].message, first_msg, "re-alert must use next rotating template");
            assert_ne!(log[1].emergency_id, log[0].emergency_id);
            assert!(
                log[1].message.contains("idle 100% of the last 300s extension"),
                "{}",
                log[1].message
            );
        }

        // Still idle past ext_until (t0 + 430) + min(120, 120) = t0 + 550 -> auto-release!
        d.with(|s| {
            tick(&d, s, t0 + 549.0);
            assert!(rx.try_recv().is_err());
            tick(&d, s, t0 + 550.0);
        });
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::IdleTimeout);
                assert!(force);
                assert_eq!(grace_secs, Some(0));
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn extend_deadline_pushes_expiry_and_reregistration_preserves_rented_since_and_extensions() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let mut reg = b200_slot(
            "rereg-vm",
            0,
            ExternalGpuState::Ready,
            Some(600),
            Some(120),
            Some(1000),
            None,
        );
        reg.rented_since = Some(t0);
        d.with(|s| register_gpu(&d, s, 1, 1000, tx.clone(), reg.clone()).unwrap());

        // Warn at t0 + 820 (180s <= 200s lead), then extend deadline by 600s (to t0 + 1600).
        d.with(|s| {
            tick(&d, s, t0 + 820.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
            extend_deadline(
                &d,
                s,
                SIDE,
                "nebius-1",
                Some(600),
                None,
                Some("longer epoch".into()),
                t0 + 830.0,
            )
            .unwrap();
            extend_idle(&d, s, SIDE, "nebius-1", 600, None, t0 + 830.0).unwrap();
        });

        // Original deadline t0 + 1000 must NOT trigger release after extension.
        d.with(|s| tick(&d, s, t0 + 1050.0));
        assert!(rx.try_recv().is_err());

        // Re-register existing gpu_id with updated owner_agent_id & idle_timeout_secs, SAME max_runtime_secs:
        // must preserve original rented_since, launch_at, extended deadline_at, and active idle extension!
        let mut rereg = reg;
        rereg.owner_agent_id = Some("T3-99999999-9999-4999-8999-999999999999".into());
        rereg.idle_timeout_secs = Some(300);
        rereg.idle_warn_secs = Some(90);
        rereg.rented_since = Some(t0 + 999.0);
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, rereg).unwrap();
            let gpu = s.external_gpus.get("nebius-rereg-vm:0").unwrap();
            assert_eq!(gpu.rented_since, Some(t0), "original rented_since preserved");
            assert_eq!(
                gpu.owner_agent_id.as_deref(),
                Some("T3-99999999-9999-4999-8999-999999999999")
            );
            let gov = s
                .rental_gov
                .get(&("nebius".into(), "rereg-vm".into()))
                .unwrap();
            assert_eq!(gov.launch_at, t0);
            assert_eq!(gov.deadline_at, Some(t0 + 1600.0));
            assert_eq!(gov.idle_timeout_secs, Some(300));
            assert_eq!(gov.idle_warn_secs, Some(90));
            assert_eq!(gov.idle_extended_until, Some(t0 + 1430.0));
            assert_eq!(gov.extension_count, 1);
            assert_eq!(
                gov.owner_agent_id.as_deref(),
                Some("T3-99999999-9999-4999-8999-999999999999")
            );
        });
    }

    #[test]
    fn prepare_restart_releases_idle_paid_rentals_and_skips_observe_only_and_trusted_lan() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx_vast, mut rx_vast) = mpsc::unbounded_channel();
        let (tx_obs, mut rx_obs) = mpsc::unbounded_channel();
        let (tx_lan, mut rx_lan) = mpsc::unbounded_channel();
        let t0 = 1_700_000_000.0;

        // 1. Multi-GPU paid Vast VM (2 idle slots on one instance -> ONE deduplicated ReleaseRental).
        let mut vast0 = b200_slot("vm1", 0, ExternalGpuState::Ready, Some(600), Some(120), None, None);
        vast0.gpu_id = "vast-vm1:0".into();
        vast0.provider = "vast".into();
        vast0.rented_since = Some(t0);
        let mut vast1 = b200_slot("vm1", 1, ExternalGpuState::Ready, Some(600), Some(120), None, None);
        vast1.gpu_id = "vast-vm1:1".into();
        vast1.provider = "vast".into();
        vast1.rented_since = Some(t0);

        // 2. Observe-only external GPU (must NOT receive ReleaseRental).
        let mut obs = b200_slot("obs1", 0, ExternalGpuState::Ready, None, None, None, None);
        obs.gpu_id = "colab-obs:0".into();
        obs.provider = "colab".into();
        obs.observe_only = true;
        obs.rented_since = Some(t0);

        // 3. Trusted unbilled LAN GPU (must NOT receive ReleaseRental).
        let mut lan = b200_slot("box1", 0, ExternalGpuState::Ready, None, None, None, None);
        lan.gpu_id = "lan-box:0".into();
        lan.provider = "lan".into();
        lan.trusted = true;
        lan.billing = None;
        lan.rented_since = Some(t0);

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx_vast.clone(), vast0).unwrap();
            register_gpu(&d, s, 1, 1000, tx_vast, vast1).unwrap();
            register_gpu(&d, s, 2, 1000, tx_obs, obs).unwrap();
            register_gpu(&d, s, 3, 1000, tx_lan, lan).unwrap();

            let released = release_all_rentals_for_restart(&d, s, "kernel upgrade", 120, t0 + 10.0);
            assert_eq!(released, 2, "only the 2 paid Vast slots should be marked draining/released");
            assert_eq!(s.external_gpus["vast-vm1:0"].state, ExternalGpuState::Draining);
            assert_eq!(s.external_gpus["vast-vm1:1"].state, ExternalGpuState::Draining);
            assert_eq!(s.external_gpus["colab-obs:0"].state, ExternalGpuState::Ready);
            assert_eq!(s.external_gpus["lan-box:0"].state, ExternalGpuState::Ready);
        });

        let ev = rx_vast.try_recv().expect("vast received ReleaseRental");
        assert!(rx_vast.try_recv().is_err(), "multi-GPU machine gets ONE deduplicated ReleaseRental");
        assert!(rx_obs.try_recv().is_err(), "observe_only must not receive ReleaseRental");
        assert!(rx_lan.try_recv().is_err(), "trusted unbilled LAN host must not receive ReleaseRental");
        match ev {
            ProviderEvent::ReleaseRental {
                instance_id,
                gpu_ids,
                reason_kind,
                reason,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(instance_id, "vm1");
                assert_eq!(gpu_ids, vec!["vast-vm1:0", "vast-vm1:1"]);
                assert_eq!(reason_kind, ReleaseReason::ManualStop);
                assert!(!force, "restart release must be graceful (non-force)");
                assert_eq!(grace_secs, Some(120));
                assert!(reason.contains("host restart drain: kernel upgrade"), "{reason}");
            }
            other => panic!("expected ReleaseRental, got {other:?}"),
        }
    }

    fn opsec_spec(cooperative: bool) -> JobSpec {
        JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            cooperative,
            execution_target: Some(ExecutionTarget {
                runner: Some("opsec".into()),
                allow_local: false,
                allow_external: true,
                opsec: Some(true),
                ..Default::default()
            }),
            ..spec(Some("uid-1000"))
        }
    }

    #[test]
    fn max_runtime_grace_defaults_to_60s_short_600s_long_and_respects_override_across_rereg() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // 1. Short rental (< 3600s) -> 60s default grace.
        let short_reg = b200_slot(
            "short-vm",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(600),
            Some(t0),
        );
        // 2. Long rental (>= 3600s, e.g. 23h30m Colab = 84_600s) -> 600s default grace.
        let long_reg = b200_slot(
            "colab-23h30m",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        );
        // 3. Explicit override max_runtime_grace_secs = Some(900) overrides both.
        let custom_reg = b200_slot(
            "custom-grace",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        )
        .with_max_runtime_grace_secs(Some(900));

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), short_reg).unwrap();
            register_gpu(&d, s, 1, 1000, tx.clone(), long_reg).unwrap();
            register_gpu(&d, s, 1, 1000, tx.clone(), custom_reg.clone()).unwrap();

            assert_eq!(
                s.rental_gov[&("nebius".into(), "short-vm".into())]
                    .effective_max_runtime_grace_secs(),
                MAX_RUNTIME_RELEASE_GRACE_SECS
            );
            assert_eq!(
                s.rental_gov[&("nebius".into(), "colab-23h30m".into())]
                    .effective_max_runtime_grace_secs(),
                LONG_RENTAL_MAX_RUNTIME_GRACE_SECS
            );
            assert_eq!(
                s.rental_gov[&("nebius".into(), "custom-grace".into())]
                    .effective_max_runtime_grace_secs(),
                900
            );
            let view = s.external_gpus["nebius-custom-grace:0"].view(s, SIDE);
            assert_eq!(view.max_runtime_grace_secs, Some(900));

            // Re-registering preserves explicit override.
            register_gpu(&d, s, 1, 1000, tx.clone(), custom_reg.clone()).unwrap();
            assert_eq!(
                s.rental_gov[&("nebius".into(), "custom-grace".into())]
                    .effective_max_runtime_grace_secs(),
                900
            );

            // Sibling slot joining with max_runtime_grace_secs = None does NOT clear existing override.
            let sibling_reg = b200_slot(
                "custom-grace",
                1,
                ExternalGpuState::Ready,
                Some(0),
                None,
                Some(84_600),
                Some(t0),
            );
            register_gpu(&d, s, 1, 1000, tx.clone(), sibling_reg).unwrap();
            assert_eq!(
                s.rental_gov[&("nebius".into(), "custom-grace".into())]
                    .max_runtime_grace_secs,
                Some(900)
            );

            // Re-registering existing slot with max_runtime_grace_secs = None reverts to default (600s).
            let revert_reg = custom_reg.with_max_runtime_grace_secs(None);
            register_gpu(&d, s, 1, 1000, tx, revert_reg).unwrap();
            assert_eq!(
                s.rental_gov[&("nebius".into(), "custom-grace".into())]
                    .max_runtime_grace_secs,
                None
            );
            assert_eq!(
                s.rental_gov[&("nebius".into(), "custom-grace".into())]
                    .effective_max_runtime_grace_secs(),
                LONG_RENTAL_MAX_RUNTIME_GRACE_SECS
            );
            let reverted_view = s.external_gpus["nebius-custom-grace:0"].view(s, SIDE);
            assert_eq!(reverted_view.max_runtime_grace_secs, None);
        });

        // Late tick (+15s after short deadline): force_at anchors at deadline_release_at + 60s.
        d.with(|s| tick(&d, s, t0 + 615.0));
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                instance_id,
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(instance_id, "short-vm");
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(!force);
                assert_eq!(grace_secs, Some(60));
            }
            other => panic!("unexpected event: {other:?}"),
        }
        // At t0 + 660 (deadline + 60s), only 45s elapsed since release_at (t0 + 615) -> NO force yet!
        d.with(|s| {
            tick(&d, s, t0 + 660.0);
            assert_eq!(
                next_deadline(s, t0 + 660.0),
                Some(Duration::from_secs(15)),
                "next_deadline must anchor force_at to deadline_release_at + grace_secs"
            );
        });
        assert!(rx.try_recv().is_err());

        // At t0 + 675 (deadline_release_at + 60s) -> force=true fires.
        d.with(|s| tick(&d, s, t0 + 675.0));
        match rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                instance_id,
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(instance_id, "short-vm");
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(force);
                assert_eq!(grace_secs, Some(0));
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn max_runtime_signals_active_lease_with_yield_600s_grace_then_force_kills() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, mut prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "colab-lease",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        let (job_id, mut client_rx) = enter(&d, SIDE, opsec_spec(true), false, None);
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-colab-lease:0".into());
            j.shutdown_grace_secs = Some(30.0);
        });

        // Hit deadline at t0 + 84_600.0 (23h30m).
        let deadline_ts = t0 + 84_600.0;
        let before = std::time::Instant::now();
        let now_before = crate::protocol::now_unix();
        d.with(|s| tick(&d, s, deadline_ts));

        // 1. Lease client receives ShutdownRequest { kind: Yield, permanent: false, deadline }.
        //    `deadline` equals `now_unix() + term_delay_secs` (~415s, matching when SIGTERM fires),
        //    so `term_tail` (~180s) serves as the post-deadline escalation window inside 600s grace.
        match client_rx.try_recv().unwrap() {
            ClientMsg::Shutdown { shutdown } => {
                assert_eq!(shutdown.kind, ShutdownKind::Yield);
                assert!(!shutdown.permanent);
                assert!(
                    shutdown.reason.contains("max runtime deadline reached (grace 600s)"),
                    "{}",
                    shutdown.reason
                );
                let delta = shutdown.deadline - now_before;
                assert!(
                    (413.0..=417.0).contains(&delta),
                    "lease deadline should match SIGTERM delay (~415s), got delta={delta}"
                );
            }
            other => panic!("expected ClientMsg::Shutdown, got {other:?}"),
        }
        assert!(client_rx.try_recv().is_err());

        // 2. Kill schedule gives ~415s yield window, ~180s SIGTERM flush tail, SIGKILL at ~595s.
        d.with(|s| {
            let j = s.job(SIDE, job_id).unwrap();
            assert!(j.yield_sent);
            assert_eq!(j.end_reason.as_ref().map(|(st, _)| *st), Some(JobState::Yielded));
            let steps: Vec<_> = j.kill.as_ref().expect("kill scheduled").steps.iter().collect();
            assert_eq!(steps.len(), 2);
            assert_eq!(steps[0].1, Sig::Term);
            assert_eq!(steps[1].1, Sig::Kill);
            let term_delay = steps[0].0.saturating_duration_since(before).as_secs_f64();
            let kill_delay = steps[1].0.saturating_duration_since(before).as_secs_f64();
            assert!((414.0..=417.0).contains(&term_delay), "term_delay={term_delay}");
            assert!((594.0..=597.0).contains(&kill_delay), "kill_delay={kill_delay}");
        });

        // 3. Provider receives JobSignal::Yield (grace_secs=600) AND ReleaseRental (force=false, grace_secs=600).
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::JobSignal {
                gpu_id,
                signal,
                restart,
                grace_secs,
                deadline_unix,
                checkpoint_dir,
                ..
            } => {
                assert_eq!(gpu_id, "nebius-colab-lease:0");
                assert_eq!(signal, ExternalJobSignal::Yield);
                assert!(!restart);
                assert_eq!(grace_secs, Some(600.0));
                assert_eq!(deadline_unix, Some(deadline_ts + 600.0));
                assert_eq!(checkpoint_dir, None);
            }
            other => panic!("expected ProviderEvent::JobSignal(Yield), got {other:?}"),
        }
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(!force);
                assert_eq!(grace_secs, Some(600));
            }
            other => panic!("expected ProviderEvent::ReleaseRental(force=false), got {other:?}"),
        }
        assert!(prov_rx.try_recv().is_err());

        // 4. Before deadline_release_at + 600s, force=true does NOT fire.
        d.with(|s| tick(&d, s, deadline_ts + 599.0));
        assert!(prov_rx.try_recv().is_err());
        assert!(client_rx.try_recv().is_err());

        // 5. At deadline_release_at + 600s, remaining active job receives Sig::Kill + ExternalJobSignal::Kill + ReleaseRental(force=true).
        d.with(|s| tick(&d, s, deadline_ts + 600.0));
        match client_rx.try_recv().unwrap() {
            ClientMsg::Signal { signal } => assert_eq!(signal, Sig::Kill),
            other => panic!("expected ClientMsg::Signal(Kill), got {other:?}"),
        }
        d.with(|s| {
            let j = s.job(SIDE, job_id).unwrap();
            assert_eq!(j.end_reason.as_ref().map(|(st, _)| *st), Some(JobState::Killed));
            assert!(j.kill.is_none());
        });
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::JobSignal { signal, .. } => {
                assert_eq!(signal, ExternalJobSignal::Kill);
            }
            other => panic!("expected ProviderEvent::JobSignal(Kill), got {other:?}"),
        }
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::MaxRuntime);
                assert!(force);
                assert_eq!(grace_secs, Some(0));
            }
            other => panic!("expected ProviderEvent::ReleaseRental(force=true), got {other:?}"),
        }
    }

    #[test]
    fn max_runtime_signals_cooperative_runner_with_yield_and_sigterm_flush_tail() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, mut prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "colab-coop",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        let (job_id, mut runner_rx) = submit(&d, SIDE, opsec_spec(true));
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-colab-coop:0".into());
            // Ensure runner with shutdown_grace_secs set is NOT swallowed by lease-only branch.
            j.shutdown_grace_secs = Some(30.0);
        });

        let before = std::time::Instant::now();
        d.with(|s| tick(&d, s, t0 + 84_600.0));

        // Runner immediately gets Yield (no immediate SIGTERM yet).
        match runner_rx.try_recv().unwrap() {
            RunnerEvent::Yield => {}
            other => panic!("expected RunnerEvent::Yield, got {other:?}"),
        }
        assert!(runner_rx.try_recv().is_err());

        // Scheduled SIGTERM at ~415s (180s flush tail) and SIGKILL at ~595s (5s before force=true).
        // `end_reason` stays None so exit 76 re-queues cleanly via `finish_run`.
        d.with(|s| {
            let j = s.job(SIDE, job_id).unwrap();
            assert!(j.yield_sent);
            assert!(j.shutdown.is_none());
            assert!(
                j.end_reason.is_none(),
                "cooperative runner must leave end_reason unset during grace so exit 76 re-queues"
            );
            let steps: Vec<_> = j.kill.as_ref().expect("kill scheduled").steps.iter().collect();
            assert_eq!(steps.len(), 2);
            assert_eq!(steps[0].1, Sig::Term);
            assert_eq!(steps[1].1, Sig::Kill);
            let term_delay = steps[0].0.saturating_duration_since(before).as_secs_f64();
            let kill_delay = steps[1].0.saturating_duration_since(before).as_secs_f64();
            assert!((414.0..=417.0).contains(&term_delay), "term_delay={term_delay}");
            assert!((594.0..=597.0).contains(&kill_delay), "kill_delay={kill_delay}");
        });

        // Drain initial provider events (Yield + ReleaseRental force=false), then verify force=true delivers Sig::Kill.
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::JobSignal {
                signal: ExternalJobSignal::Yield,
                grace_secs: Some(g),
                ..
            } if (g - 600.0).abs() < 1e-6
        ));
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::ReleaseRental { force: false, grace_secs: Some(600), .. }
        ));

        d.with(|s| tick(&d, s, t0 + 84_600.0 + 600.0));
        match runner_rx.try_recv().unwrap() {
            RunnerEvent::Signal { sig } => assert_eq!(sig, Sig::Kill),
            other => panic!("expected RunnerEvent::Signal(Kill), got {other:?}"),
        }
    }

    #[test]
    fn max_runtime_signals_non_cooperative_runner_with_immediate_sigterm_and_full_grace() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, mut prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "colab-noncoop",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        let (job_id, mut runner_rx) = submit(&d, SIDE, opsec_spec(false));
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-colab-noncoop:0".into());
            // Verify non-lease runner with shutdown_grace_secs still receives immediate SIGTERM!
            j.shutdown_grace_secs = Some(30.0);
        });

        let before = std::time::Instant::now();
        d.with(|s| tick(&d, s, t0 + 84_600.0));

        // Synchronously inside tick(): Yield followed immediately by Signal(Term).
        match runner_rx.try_recv().unwrap() {
            RunnerEvent::Yield => {}
            other => panic!("expected RunnerEvent::Yield, got {other:?}"),
        }
        match runner_rx.try_recv().unwrap() {
            RunnerEvent::Signal { sig } => assert_eq!(sig, Sig::Term),
            other => panic!("expected immediate RunnerEvent::Signal(Term), got {other:?}"),
        }
        assert!(runner_rx.try_recv().is_err());

        // end_reason remains None during SIGTERM grace (clean exit 0 -> Done, uncaught SIGTERM -> Failed,
        // SIGKILL -> Killed), and SIGKILL is scheduled at ~595s (full flush window).
        d.with(|s| {
            let j = s.job(SIDE, job_id).unwrap();
            assert!(j.yield_sent);
            assert!(j.shutdown.is_none());
            assert!(j.end_reason.is_none());
            let steps: Vec<_> = j.kill.as_ref().expect("kill scheduled").steps.iter().collect();
            assert_eq!(steps.len(), 1);
            assert_eq!(steps[0].1, Sig::Kill);
            let kill_delay = steps[0].0.saturating_duration_since(before).as_secs_f64();
            assert!((594.0..=597.0).contains(&kill_delay), "kill_delay={kill_delay}");
        });

        // Provider gets Yield (grace=600) + ReleaseRental(force=false, grace=600), NO duplicate Kill!
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::JobSignal {
                signal: ExternalJobSignal::Yield,
                grace_secs: Some(g),
                ..
            } if (g - 600.0).abs() < 1e-6
        ));
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::ReleaseRental { force: false, grace_secs: Some(600), .. }
        ));
        assert!(prov_rx.try_recv().is_err());

        // At grace expiry (force=true): Runner gets Sig::Kill, end_reason becomes Killed, provider gets Kill + ReleaseRental(force=true).
        d.with(|s| tick(&d, s, t0 + 84_600.0 + 600.0));
        match runner_rx.try_recv().unwrap() {
            RunnerEvent::Signal { sig } => assert_eq!(sig, Sig::Kill),
            other => panic!("expected RunnerEvent::Signal(Kill), got {other:?}"),
        }
        d.with(|s| {
            let j = s.job(SIDE, job_id).unwrap();
            assert_eq!(j.end_reason.as_ref().map(|(st, _)| *st), Some(JobState::Killed));
        });
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::JobSignal {
                signal: ExternalJobSignal::Kill,
                ..
            }
        ));
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::ReleaseRental { force: true, grace_secs: Some(0), .. }
        ));
    }

    #[test]
    fn prepare_restart_does_not_double_signal_or_overwrite_shutdown_kind_restart() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, mut prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "restart-vm",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(600),
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        let (job_id, mut client_rx) = enter(&d, SIDE, opsec_spec(true), false, None);
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-restart-vm:0".into());
        });

        d.with(|s| {
            crate::switch::durable::prepare_restart(
                &d,
                s,
                Some(120.0),
                Some("kernel upgrade".into()),
                None,
                None,
            )
            .unwrap();
        });

        // Lease client gets exactly ONE ShutdownRequest with ShutdownKind::Restart.
        match client_rx.try_recv().unwrap() {
            ClientMsg::Shutdown { shutdown } => {
                assert_eq!(shutdown.kind, ShutdownKind::Restart);
            }
            other => panic!("expected ShutdownKind::Restart, got {other:?}"),
        }
        assert!(
            client_rx.try_recv().is_err(),
            "prepare_restart must not double-signal active lease"
        );

        // Provider gets ONE restart JobSignal + ONE ReleaseRental (no duplicate Yield signal).
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::JobSignal {
                signal, restart, ..
            } => {
                assert_eq!(signal, ExternalJobSignal::Yield);
                assert!(restart);
            }
            other => panic!("expected restart JobSignal, got {other:?}"),
        }
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::ManualStop);
                assert!(!force);
                assert_eq!(grace_secs, Some(120));
            }
            other => panic!("expected ReleaseRental, got {other:?}"),
        }
        assert!(prov_rx.try_recv().is_err());

        // Even if MaxRuntime deadline ticks while restart_drain is active, ShutdownKind::Restart is NOT overwritten!
        d.with(|s| {
            tick(&d, s, t0 + 600.0);
            let j = s.job(SIDE, job_id).unwrap();
            assert_eq!(
                j.shutdown.as_ref().map(|req| req.kind),
                Some(ShutdownKind::Restart)
            );
        });
        assert!(
            client_rx.try_recv().is_err(),
            "MaxRuntime drain must not send second shutdown notice over active ShutdownKind::Restart"
        );
    }

    #[test]
    fn manual_stop_and_force_stop_signal_active_jobs_cleanly() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, mut prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "manual-vm",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            None,
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        let (lease_id, mut lease_rx) = enter(&d, SIDE, opsec_spec(true), false, None);
        d.with(|s| {
            let j = s.job_mut(SIDE, lease_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("nebius-manual-vm:0".into());
            j.shutdown_grace_secs = Some(30.0);
        });

        // Graceful ManualStop with 90s grace signals active lease + emits JobSignal::Yield + ReleaseRental.
        d.with(|s| {
            stop_machine(
                &d,
                s,
                SIDE,
                "nebius-1",
                Some("rotating host".into()),
                false,
                Some(90),
                t0 + 10.0,
            )
            .unwrap();
        });
        match lease_rx.try_recv().unwrap() {
            ClientMsg::Shutdown { shutdown } => {
                assert_eq!(shutdown.kind, ShutdownKind::Yield);
                assert!(!shutdown.permanent);
                assert_eq!(shutdown.reason, "rotating host");
            }
            other => panic!("expected ClientMsg::Shutdown, got {other:?}"),
        }
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::JobSignal {
                signal,
                grace_secs,
                deadline_unix,
                ..
            } => {
                assert_eq!(signal, ExternalJobSignal::Yield);
                assert_eq!(grace_secs, Some(90.0));
                assert_eq!(deadline_unix, Some(t0 + 100.0));
            }
            other => panic!("expected JobSignal(Yield), got {other:?}"),
        }
        match prov_rx.try_recv().unwrap() {
            ProviderEvent::ReleaseRental {
                reason_kind,
                force,
                grace_secs,
                ..
            } => {
                assert_eq!(reason_kind, ReleaseReason::ManualStop);
                assert!(!force);
                assert_eq!(grace_secs, Some(90));
            }
            other => panic!("expected ReleaseRental(ManualStop), got {other:?}"),
        }

        // Direct ForceStop on a fresh lease with shutdown_grace_secs immediately sends Sig::Kill (never swallowed!).
        let (lease2_id, mut lease2_rx) = enter(&d, SIDE, opsec_spec(true), false, None);
        d.with(|s| {
            s.job_mut(SIDE, lease_id).unwrap().state = JobState::Done;
            let j2 = s.job_mut(SIDE, lease2_id).unwrap();
            j2.state = JobState::Running;
            j2.assigned_gpu = Some("nebius-manual-vm:0".into());
            j2.shutdown_grace_secs = Some(30.0);
            stop_machine(
                &d,
                s,
                SIDE,
                "nebius-1",
                Some("emergency kill".into()),
                true,
                None,
                t0 + 20.0,
            )
            .unwrap();
        });
        match lease2_rx.try_recv().unwrap() {
            ClientMsg::Signal { signal } => assert_eq!(signal, Sig::Kill),
            other => panic!("expected immediate ClientMsg::Signal(Kill) on ForceStop, got {other:?}"),
        }
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::JobSignal {
                signal: ExternalJobSignal::Kill,
                ..
            }
        ));
        assert!(matches!(
            prov_rx.try_recv().unwrap(),
            ProviderEvent::ReleaseRental {
                reason_kind: ReleaseReason::ForceStop,
                force: true,
                grace_secs: Some(0),
                ..
            }
        ));
    }

    #[test]
    fn cooperative_runner_exit_76_requeues_during_max_runtime_grace_and_sigkill_records_killed() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (prov_tx, _prov_rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = b200_slot(
            "colab-requeue",
            0,
            ExternalGpuState::Ready,
            Some(0),
            None,
            Some(84_600),
            Some(t0),
        );
        d.with(|s| register_gpu(&d, s, 1, 1000, prov_tx, reg).unwrap());

        // 1. Cooperative runner exits 76 during MaxRuntime grace -> re-queues cleanly in `finish_run`.
        let (coop_id, mut coop_rx) = submit(&d, SIDE, opsec_spec(true));
        d.with(|s| {
            let j = s.job_mut(SIDE, coop_id).unwrap();
            j.state = JobState::Running;
            j.runs = 1;
            j.assigned_gpu = Some("nebius-colab-requeue:0".into());
        });
        d.with(|s| tick(&d, s, t0 + 84_600.0));
        assert!(matches!(coop_rx.try_recv().unwrap(), RunnerEvent::Yield));

        // Second `signal_rental_drain` call is idempotent (does not reset kill timer or emit duplicate Yield).
        d.with(|s| {
            let first_deadline = s.job(SIDE, coop_id).unwrap().kill.as_ref().unwrap().steps[0].0;
            let j = s.job_mut(SIDE, coop_id).unwrap();
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j,
                Duration::from_secs(60),
                "duplicate drain",
            );
            assert_eq!(j.kill.as_ref().unwrap().steps[0].0, first_deadline);
        });
        assert!(coop_rx.try_recv().is_err());

        // Exit 76 triggers cooperative yield re-queue onto another GPU!
        d.with(|s| {
            crate::switch::daemon::finish_run(&d, s, SIDE, coop_id, Some(76), None);
            let j = s.job(SIDE, coop_id).unwrap();
            assert_eq!(j.state, JobState::Queued, "cooperative exit 76 must re-queue");
            assert_eq!(j.assigned_gpu, None);
            assert!(j.kill.is_none());
            assert_eq!(j.turn_receipts.last().unwrap().state, JobState::Yielded);
        });

        // 2. Cooperative runner finishing cleanly with exit 0 during grace records `JobState::Done`.
        let (done_id, _done_rx) = submit(&d, SIDE, opsec_spec(true));
        d.with(|s| {
            let j = s.job_mut(SIDE, done_id).unwrap();
            j.state = JobState::Running;
            j.runs = 1;
            j.assigned_gpu = Some("nebius-colab-requeue:0".into());
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j,
                Duration::from_secs(600),
                "max runtime deadline reached",
            );
            crate::switch::daemon::finish_run(&d, s, SIDE, done_id, Some(0), None);
            let j = s.job(SIDE, done_id).unwrap();
            assert_eq!(j.state, JobState::Done);
            assert!(j.error.is_none());
        });

        // 2b. Non-cooperative runner exiting 0 after SIGTERM completes as `Done`, while uncaught
        //     SIGTERM death (`exit=None, sig=Some(15)`) records `Failed` (never `Yielded`).
        let (nc_done_id, _nc_done_rx) = submit(&d, SIDE, opsec_spec(false));
        let (nc_term_id, _nc_term_rx) = submit(&d, SIDE, opsec_spec(false));
        d.with(|s| {
            let j_done = s.job_mut(SIDE, nc_done_id).unwrap();
            j_done.state = JobState::Running;
            j_done.runs = 1;
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j_done,
                Duration::from_secs(600),
                "max runtime deadline reached",
            );
            crate::switch::daemon::finish_run(&d, s, SIDE, nc_done_id, Some(0), None);
            assert_eq!(s.job(SIDE, nc_done_id).unwrap().state, JobState::Done);

            let j_term = s.job_mut(SIDE, nc_term_id).unwrap();
            j_term.state = JobState::Running;
            j_term.runs = 1;
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j_term,
                Duration::from_secs(600),
                "max runtime deadline reached",
            );
            crate::switch::daemon::finish_run(&d, s, SIDE, nc_term_id, None, Some(15));
            assert_eq!(s.job(SIDE, nc_term_id).unwrap().state, JobState::Failed);
        });

        // 3. Runner hitting scheduled `Sig::Kill` (even with `job.shutdown == None` and/or prior
        //    `end_reason == Yielded`) MUST end as `JobState::Killed`, never `JobState::Yielded`.
        let (kill_none_id, mut kill_none_rx) = submit(&d, SIDE, opsec_spec(true));
        let (kill_yielded_id, mut kill_yielded_rx) = submit(&d, SIDE, opsec_spec(false));
        d.with(|s| {
            let j1 = s.job_mut(SIDE, kill_none_id).unwrap();
            j1.state = JobState::Running;
            j1.runs = 1;
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j1,
                Duration::from_secs(60),
                "max runtime",
            );
            assert!(j1.shutdown.is_none());
            assert!(j1.end_reason.is_none());
            crate::switch::enforcement::signal(&d, j1, Sig::Kill);
            assert_eq!(j1.end_reason.as_ref().map(|(st, _)| *st), Some(JobState::Killed));
            crate::switch::daemon::finish_run(&d, s, SIDE, kill_none_id, None, Some(9));
            assert_eq!(s.job(SIDE, kill_none_id).unwrap().state, JobState::Killed);

            // Runner with prior `Yielded` end_reason (e.g. `signal_restart`) upgraded to `Killed` on `Sig::Kill`.
            let j2 = s.job_mut(SIDE, kill_yielded_id).unwrap();
            j2.state = JobState::Running;
            j2.runs = 1;
            j2.end_reason = Some((JobState::Yielded, "host restart checkpoint: reboot".into()));
            assert!(j2.shutdown.is_none());
            crate::switch::enforcement::signal(&d, j2, Sig::Kill);
            assert_eq!(j2.end_reason.as_ref().map(|(st, _)| *st), Some(JobState::Killed));
            assert!(j2
                .end_reason
                .as_ref()
                .unwrap()
                .1
                .contains("host restart checkpoint: reboot"));
            crate::switch::daemon::finish_run(&d, s, SIDE, kill_yielded_id, None, Some(9));
            assert_eq!(s.job(SIDE, kill_yielded_id).unwrap().state, JobState::Killed);
        });
        // Verify signals were delivered to both runners.
        let mut saw_kill_1 = false;
        while let Ok(ev) = kill_none_rx.try_recv() {
            if matches!(ev, RunnerEvent::Signal { sig: Sig::Kill }) {
                saw_kill_1 = true;
            }
        }
        assert!(saw_kill_1);
        assert!(matches!(
            kill_yielded_rx.try_recv().unwrap(),
            RunnerEvent::Signal { sig: Sig::Kill }
        ));
    }

    #[test]
    fn huge_max_runtime_grace_is_clamped_without_panicking() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (job_id, _rx) = enter(&d, SIDE, opsec_spec(true), false, None);
        let before = std::time::Instant::now();
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            // Crafted / corrupted huge Duration must clamp cleanly to MAX_RUNTIME_GRACE_CAP_SECS (86_400s).
            crate::switch::enforcement::signal_rental_drain(
                &d,
                j,
                Duration::from_secs(u64::MAX),
                "corrupted grace",
            );
            let steps: Vec<_> = j.kill.as_ref().expect("kill scheduled").steps.iter().collect();
            assert_eq!(steps.len(), 2);
            let kill_delay = steps[1].0.saturating_duration_since(before).as_secs_f64();
            assert!(
                kill_delay <= crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS as f64 + 2.0,
                "kill_delay must be clamped to <= 86400s, got {kill_delay}"
            );
            assert!(
                kill_delay >= (crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS as f64 - 10.0),
                "kill_delay should be near 86395s, got {kill_delay}"
            );
        });

        let gov = MachineGovernance {
            provider: "vast".into(),
            instance_id: "huge".into(),
            owner_agent_id: None,
            launch_at: 1000.0,
            max_runtime_secs: Some(3600),
            max_runtime_grace_secs: Some(u64::MAX),
            deadline_at: Some(4600.0),
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            metered_or_untrusted: false,
            observe_only: false,
            ready_observed: true,
            idle_since: None,
            idle_warned: false,
            last_idle_warn_at: None,
            idle_warn_count: 0,
            idle_episode_consumer_notified: Vec::new(),
            tier_a_notified_this_episode: false,
            consumer_last_notified: BTreeMap::new(),
            recent_consumer_agents: Vec::new(),
            idle_extended_until: None,
            post_ext_release_at: None,
            extension_count: 0,
            ext_window_start: None,
            ext_window_secs: 0.0,
            ext_window_busy_secs: 0.0,
            ext_window_idle_secs: 0.0,
            ext_realerted: false,
            idle_release_sent: false,
            deadline_warned: false,
            deadline_release_sent: false,
            deadline_release_at: None,
            deadline_force_sent: false,
            last_tick_ts: None,
            emergency_seq: 0,
            message_variant_idx: 0,
        };
        assert_eq!(
            gov.effective_max_runtime_grace_secs(),
            crate::protocol::MAX_RUNTIME_GRACE_CAP_SECS
        );
    }

    fn colab_warm_pool_reg(
        gpu_id: &str,
        inst: &str,
        idle_warn: Option<u64>,
        idle_warn_repeat: Option<u64>,
        notify_agents: Vec<String>,
    ) -> ExternalGpuRegistration {
        ExternalGpuRegistration::untrusted_opsec(
            gpu_id,
            "colab",
            inst,
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96u64 << 30,
            serde_json::json!({"host": format!("{inst}.colab.internal"), "ordinal": 0}),
        )
        .with_owner_agent_id(TEST_OWNER)
        .with_state(ExternalGpuState::Ready)
        .with_idle_timeout_secs(Some(0))
        .with_idle_warn_secs(idle_warn)
        .with_idle_warn_repeat_secs(idle_warn_repeat)
        .with_idle_notify_agents(notify_agents)
        .with_billing(Some(MachineBilling {
            account: "acc_thesirati97".into(),
            unit: "CU".into(),
            cost_per_hour: 10.0,
            remaining_budget: Some(250.0),
            spent: Some(42.0),
        }))
    }

    fn direct_sent_log(d: &Daemon) -> Vec<(String, String, String)> {
        let em_ids: HashSet<String> = d
            .t3
            .emergency_log
            .lock()
            .unwrap()
            .iter()
            .map(|e| e.emergency_id.clone())
            .collect();
        d.t3.sent_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, req_id, _)| !em_ids.contains(req_id))
            .cloned()
            .collect()
    }

    #[test]
    fn warn_only_colab_defaults_repeat_rotation_busy_reset_and_extend_idle_snooze() {
        let facts = MachineFacts {
            alias: "colab-2".into(),
            provider: "colab".into(),
            instance_id: "g4-pro6000".into(),
            primary_gpu_id: "colab-g4-pro6000:0".into(),
            gpu_ids: vec!["colab-g4-pro6000:0".into()],
            gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            gpu_class: "rtx_pro_6000".into(),
            vram_total_bytes: 96u64 << 30,
            slot_count: 1,
            account: Some("acc_thesirati97".into()),
            spend_summary: "42.00 CU @ 10.00 CU/hr".into(),
            observe_only: false,
            has_ready_job_slot: true,
            ready_slots_auth: vec![(1000, vec![Side::Host(1000)])],
        };
        let mut bank = HashSet::new();
        for idx in 0..WARN_ONLY_TEMPLATE_COUNT {
            let eid = format!("gpu-switch:rental-idle-warn:colab-2:{}", idx + 1);
            let msg = render_warn_only_idle_emergency_message(
                idx,
                &eid,
                &facts,
                305.0,
                (idx + 1) as u32,
                Some(1800),
                &[],
            );
            assert!(msg.contains("t3_emergency_ack"), "warn-only {idx}: {msg}");
            assert!(msg.contains(&eid), "warn-only {idx}: {msg}");
            assert!(msg.contains("idle_timeout_secs = 0"), "warn-only {idx}: {msg}");
            assert!(msg.contains("colab-2"), "warn-only {idx}: {msg}");
            assert!(msg.contains("acc_thesirati97"), "warn-only {idx}: {msg}");
            assert!(msg.contains("42.00 CU @ 10.00 CU/hr"), "warn-only {idx}: {msg}");
            assert!(msg.contains(&format!("#{}", idx + 1)), "warn-only {idx}: {msg}");
            assert!(msg.contains("gpu-run idle-notify add"), "warn-only {idx}: {msg}");
            assert!(msg.contains("gpu-run rental stop colab-2"), "warn-only {idx}: {msg}");
            assert!(msg.contains("gpu-run rental extend-idle colab-2"), "warn-only {idx}: {msg}");
            assert!(
                msg.contains("gpu-run rental extend-deadline colab-2"),
                "warn-only {idx}: {msg}"
            );
            bank.insert(msg);
        }
        assert_eq!(bank.len(), WARN_ONLY_TEMPLATE_COUNT);

        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;
        let reg = colab_warm_pool_reg("colab-warm:0", "warm-1", None, None, Vec::new());
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            let gov = &s.rental_gov[&("colab".into(), "warm-1".into())];
            assert_eq!(gov.idle_timeout_secs, None);
            assert!(gov.metered_or_untrusted);
            assert_eq!(gov.effective_idle_warn_secs(), Some(DEFAULT_WARN_ONLY_IDLE_SECS));
            assert_eq!(
                gov.effective_idle_warn_repeat_secs(),
                Some(DEFAULT_IDLE_WARN_REPEAT_SECS)
            );
        });

        // Start idle at t0; before 300s no alert fires and next_deadline points to t0 + 300.
        d.with(|s| {
            tick(&d, s, t0);
            assert_eq!(next_deadline(s, t0 + 100.0), Some(Duration::from_secs(200)));
            tick(&d, s, t0 + 299.0);
        });
        assert!(d.t3.emergency_log.lock().unwrap().is_empty());

        // At t0 + 300s: first warn-only alert fires with reason="rental_idle_warn" and count #1.
        d.with(|s| {
            tick(&d, s, t0 + 300.0);
            assert_eq!(
                next_deadline(s, t0 + 300.0),
                Some(Duration::from_secs(DEFAULT_IDLE_WARN_REPEAT_SECS))
            );
        });
        let first_msg = {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].reason, "rental_idle_warn");
            assert_eq!(log[0].thread_id, TEST_OWNER_TID);
            assert!(log[0].message.contains("#1"), "{}", log[0].message);
            assert!(log[0].message.contains("idle_timeout_secs = 0"));
            log[0].message.clone()
        };

        // Before 1800s repeat elapses: silent. At t0 + 2100s (+1800s): 2nd rotating template fires!
        d.with(|s| {
            tick(&d, s, t0 + 2099.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
            tick(&d, s, t0 + 2100.0);
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].reason, "rental_idle_warn");
            assert_ne!(log[1].message, first_msg, "repeat alert must rotate template");
            assert!(log[1].message.contains("#2"), "{}", log[1].message);
        }

        // Advance 6+ hours idle across multiple repeats: ZERO ReleaseRental events are ever emitted!
        for step in 1..=6u64 {
            d.with(|s| tick(&d, s, t0 + 2100.0 + (step * 3600) as f64));
        }
        assert!(
            rx.try_recv().is_err(),
            "warn-only mode must NEVER emit ReleaseRental even after hours idle"
        );
        d.with(|s| {
            assert_eq!(s.external_gpus["colab-warm:0"].state, ExternalGpuState::Ready);
        });

        // Running job resets idle_warned, last_idle_warn_at, idle_warn_count, and episode consumer list.
        let (job_id, _jrx) = enter(&d, SIDE, opsec_spec(false), false, None);
        let t_busy = t0 + 30_000.0;
        d.with(|s| {
            let j = s.job_mut(SIDE, job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("colab-warm:0".into());
            tick(&d, s, t_busy);
            let gov = &s.rental_gov[&("colab".into(), "warm-1".into())];
            assert_eq!(gov.idle_since, None);
            assert!(!gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, None);
            assert_eq!(gov.idle_warn_count, 0);
            assert!(gov.idle_episode_consumer_notified.is_empty());
        });

        // Finish job, start fresh idle episode, snooze via extend_idle(300): suppresses warn-only
        // until snooze expires, then warns cleanly WITHOUT auto-release!
        let t_idle2 = t_busy + 100.0;
        let em_before = d.t3.emergency_log.lock().unwrap().len();
        d.with(|s| {
            s.job_mut(SIDE, job_id).unwrap().state = JobState::Done;
            tick(&d, s, t_idle2);
            extend_idle(&d, s, SIDE, "colab-1", 300, Some("prepping next batch".into()), t_idle2 + 200.0)
                .unwrap();
            // Snooze runs until t_idle2 + 500 -> at t_idle2 + 400 (past 300s warn threshold), still snoozed!
            assert_eq!(next_deadline(s, t_idle2 + 400.0), Some(Duration::from_secs(100)));
            tick(&d, s, t_idle2 + 400.0);
        });
        assert_eq!(
            d.t3.emergency_log.lock().unwrap().len(),
            em_before,
            "extend-idle must snooze warn-only alerts until expiry"
        );
        d.with(|s| tick(&d, s, t_idle2 + 500.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), em_before + 1);
            assert_eq!(log.last().unwrap().reason, "rental_idle_warn");
            assert!(log.last().unwrap().message.contains("#1"));
        }
        assert!(rx.try_recv().is_err(), "extend-idle in warn-only mode must never auto-release");
    }

    #[test]
    fn warn_only_explicit_thresholds_warn_once_opt_out_and_trusted_unmetered_silent() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // 1. Explicit warn=60s + repeat=300s.
        let r_custom = colab_warm_pool_reg("colab-custom:0", "custom-1", Some(60), Some(300), Vec::new());
        // 2. Warn-once: warn=60s + repeat=Some(0).
        let r_once = colab_warm_pool_reg("colab-once:0", "once-1", Some(60), Some(0), Vec::new());
        // 3. Explicit opt-out: idle_warn_secs = Some(0) (even with idle_warn_repeat_secs = Some(900)).
        let r_optout =
            colab_warm_pool_reg("colab-optout:0", "optout-1", Some(0), Some(900), Vec::new());
        // 4. Trusted unmetered host (idle_timeout_secs = None, idle_warn_secs = None): silent by default.
        let mut r_lan = ExternalGpuRegistration::untrusted_opsec(
            "lan-box:0",
            "lan",
            "box-1",
            0,
            "NVIDIA RTX 5090",
            [12, 0],
            32u64 << 30,
            serde_json::json!({"host": "lan-box"}),
        )
        .with_owner_agent_id(TEST_OWNER)
        .with_state(ExternalGpuState::Ready);
        r_lan.trusted = true;
        r_lan.billing = None;

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), r_custom).unwrap();
            register_gpu(&d, s, 1, 1000, tx.clone(), r_once).unwrap();
            register_gpu(&d, s, 1, 1000, tx.clone(), r_optout).unwrap();
            register_gpu(&d, s, 1, 1000, tx, r_lan).unwrap();

            assert_eq!(s.external_gpus["colab-custom:0"].view(s, SIDE).idle_warn_secs, Some(60));
            assert_eq!(
                s.external_gpus["colab-custom:0"].view(s, SIDE).idle_warn_repeat_secs,
                Some(300)
            );
            assert_eq!(s.external_gpus["colab-once:0"].view(s, SIDE).idle_warn_secs, Some(60));
            assert_eq!(s.external_gpus["colab-once:0"].view(s, SIDE).idle_warn_repeat_secs, None);
            assert_eq!(
                s.external_gpus["colab-optout:0"].view(s, SIDE).idle_warn_secs,
                None,
                "idle_warn_secs=Some(0) opt-out must project as None in ExternalGpuView"
            );
            assert_eq!(
                s.external_gpus["colab-optout:0"]
                    .view(s, SIDE)
                    .idle_warn_repeat_secs,
                None,
                "idle_warn_repeat_secs must project as None when effective_idle_warn_secs() is None"
            );
            assert_eq!(s.external_gpus["lan-box:0"].view(s, SIDE).idle_warn_secs, None);
            assert_eq!(
                s.external_gpus["lan-box:0"]
                    .view(s, SIDE)
                    .idle_warn_repeat_secs,
                None
            );

            tick(&d, s, t0);
            tick(&d, s, t0 + 59.0);
        });
        assert!(d.t3.emergency_log.lock().unwrap().is_empty());

        // At +60s: custom-1 and once-1 both fire once; optout-1 and lan-box stay silent.
        d.with(|s| tick(&d, s, t0 + 60.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            let ids: HashSet<&str> = log
                .iter()
                .map(|e| e.metadata["instanceId"].as_str().unwrap())
                .collect();
            assert_eq!(ids, HashSet::from(["custom-1", "once-1"]));
        }

        // At +360s (+300s after first warn): ONLY custom-1 repeats; once-1 never repeats!
        d.with(|s| tick(&d, s, t0 + 360.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].metadata["instanceId"], "custom-1");
            assert!(log[2].message.contains("#2"));
        }

        // Even hours later, optout-1, once-1, and lan-box produce zero alerts and zero releases.
        d.with(|s| tick(&d, s, t0 + 10_000.0));
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 4);
            assert_eq!(log[3].metadata["instanceId"], "custom-1");
        }
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn tier_a_idle_notify_sub_filtering_auth_cooldown_observe_only_and_next_deadline() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // Register a 96 GiB Colab RTX PRO 6000 (owned by uid 1000) and an observe-only slot.
        let r_colab = colab_warm_pool_reg("colab-sub:0", "sub-1", Some(0), None, Vec::new());
        let mut r_obs = colab_warm_pool_reg("colab-obs:0", "obs-1", Some(0), None, Vec::new());
        r_obs.observe_only = true;

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), r_colab).unwrap();
            register_gpu(&d, s, 1, 1000, tx, r_obs).unwrap();

            // 1. Matching authorized subscriber (uid 1000, colab, rtx_pro_6000, >= 80 GiB, min_idle 120s, cooldown 600s).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-sub-match-1",
                vec!["colab".into()],
                vec!["rtx_pro_6000".into()],
                Some(80u64 << 30),
                Some(120),
                Some(600),
                Some("wake Inkling backfill".into()),
            )
            .unwrap();
            // 2. Provider mismatch (vast only).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-sub-wrong-prov",
                vec!["vast".into()],
                vec![],
                None,
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            // 3. GPU class mismatch (h100 only).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-sub-wrong-class",
                vec![],
                vec!["h100".into()],
                None,
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            // 4. Min VRAM mismatch (120 GiB > 96 GiB).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-sub-high-vram",
                vec![],
                vec![],
                Some(120u64 << 30),
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            // 5. Unauthorized side (uid 2000 cannot receive notices for uid 1000's GPU).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(2000),
                "T3-sub-unauth-uid",
                vec![],
                vec![],
                None,
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            // 6. Root (Side::Host(0)) IS authorized even when peer_uid == 1000.
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(0),
                "T3-sub-root",
                vec!["colab".into()],
                vec![],
                None,
                Some(180),
                Some(600),
                None,
            )
            .unwrap();

            // Tick at t0: idle starts; next_deadline must point to min(120s, 180s) = 120s!
            tick(&d, s, t0);
            assert_eq!(next_deadline(s, t0 + 20.0), Some(Duration::from_secs(100)));
            tick(&d, s, t0 + 119.0);
        });
        assert!(direct_sent_log(&d).is_empty());

        // At t0 + 120s: ONLY sub-match-1 fires (and ONLY for colab-sub:0, never observe-only colab-obs:0!).
        d.with(|s| {
            tick(&d, s, t0 + 120.0);
            // Next wakeup must be sub-root at t0 + 180s (60s away).
            assert_eq!(next_deadline(s, t0 + 120.0), Some(Duration::from_secs(60)));
        });
        {
            let sent = direct_sent_log(&d);
            assert_eq!(sent.len(), 1);
            assert_eq!(sent[0].0, "sub-match-1");
            assert!(sent[0].2.contains("colab-1"));
            assert!(sent[0].2.contains("96 GiB"));
            assert!(sent[0].2.contains("rtx_pro_6000"));
            assert!(sent[0].2.contains("wake Inkling backfill"));
            assert!(sent[0].2.contains("--allow-external --opsec"));
            assert!(sent[0].2.contains("gpu-run idle-notify remove 1"));
            assert!(d.t3.emergency_log.lock().unwrap().is_empty(), "Tier A must never use Emergency");
        }

        // At t0 + 180s: sub-root fires; sub-match-1 is still on 600s cooldown (next due at t0 + 720s).
        d.with(|s| {
            tick(&d, s, t0 + 180.0);
            assert_eq!(
                next_deadline(s, t0 + 180.0),
                Some(Duration::from_secs(540)),
                "next_deadline must reflect sub-match-1 cooldown expiry at t0 + 720s"
            );
            tick(&d, s, t0 + 719.0);
        });
        assert_eq!(direct_sent_log(&d).len(), 2);

        // At t0 + 720s: sub-match-1 cooldown elapsed -> notifies again!
        d.with(|s| tick(&d, s, t0 + 720.0));
        let sent = direct_sent_log(&d);
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[2].0, "sub-match-1");
    }

    #[test]
    fn tier_b_idle_notify_agents_deduped_against_owner_and_tier_a_via_send_direct() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // Warm-pool machine with Tier B idle_notify_agents containing owner, Tier A thread, and Tier B thread (duplicated).
        let reg_warn_only = colab_warm_pool_reg(
            "colab-tierb:0",
            "tierb-1",
            Some(120),
            Some(600),
            vec![
                TEST_OWNER.into(),
                "T3-tier-a-shared".into(),
                "T3-tier-b-only".into(),
                "tier-b-only".into(),
            ],
        );
        // Auto-teardown machine with Tier B idle_notify_agents too.
        let reg_auto = b200_slot(
            "auto-tierb",
            0,
            ExternalGpuState::Ready,
            Some(300),
            Some(120),
            None,
            Some(t0),
        )
        .with_idle_notify_agents(vec![TEST_OWNER.into(), "T3-auto-consumer".into()]);

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_warn_only).unwrap();
            register_gpu(&d, s, 1, 1000, tx, reg_auto).unwrap();
            // Tier A subscribes T3-tier-a-shared to colab at 120s (same tick as warn-only fires!).
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-tier-a-shared",
                vec!["colab".into()],
                vec![],
                None,
                Some(120),
                Some(600),
                None,
            )
            .unwrap();

            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
        });

        let sent = direct_sent_log(&d);
        let recipients: Vec<&str> = sent.iter().map(|(tid, _, _)| tid.as_str()).collect();
        // tier-a-shared once (Tier A), tier-b-only once (Tier B on colab), auto-consumer once (Tier B on nebius).
        // TEST_OWNER must NEVER appear in direct_sent_log!
        assert_eq!(recipients.len(), 3, "sent={sent:?}");
        assert!(recipients.contains(&"tier-a-shared"));
        assert!(recipients.contains(&"tier-b-only"));
        assert!(recipients.contains(&"auto-consumer"));
        assert!(!recipients.contains(&TEST_OWNER_TID));

        // Owner emergency alerts fired for both machines, and warn-only owner message lists notified consumers.
        let ems = d.t3.emergency_log.lock().unwrap();
        assert_eq!(ems.len(), 2);
        let warn_em = ems.iter().find(|e| e.reason == "rental_idle_warn").unwrap();
        assert!(
            warn_em.message.contains("T3-tier-a-shared") && warn_em.message.contains("T3-tier-b-only"),
            "warn-only owner alert should summarize notified consumers: {}",
            warn_em.message
        );
        let auto_em = ems.iter().find(|e| e.reason == "rental_idle").unwrap();
        assert_eq!(auto_em.thread_id, TEST_OWNER_TID);
    }

    #[test]
    fn tier_c_recent_consumer_fallback_resolves_subagent_skips_uncached_delegated_survives_rotation_and_suppressed_by_tier_a_or_b() {
        use crate::switch::t3_notify::{ThreadTitleInfo, ThreadTitleParent};

        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // Seed subagent -> parent resolution for one delegated subagent; leave another uncached.
        d.t3.seed_title(
            "thread:delegated-task:cached-child",
            ThreadTitleInfo {
                thread_id: "thread:delegated-task:cached-child".into(),
                title: "Child Worker".into(),
                is_subagent: true,
                parent: Some(ThreadTitleParent {
                    thread_id: "parent-inkling".into(),
                    title: Some("Inkling 2 Mini".into()),
                }),
            },
        );

        let reg1 = colab_warm_pool_reg("colab-rot1:0", "rot-1", Some(120), Some(1800), Vec::new());
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg1).unwrap();

            // Record various admissions:
            // - owner, I_AM_NOT_AN_AGENT, and Side::Container (ignored)
            on_external_job_admitted(&d, s, SIDE, "colab-rot1:0", Some(TEST_OWNER), t0 - 10.0);
            on_external_job_admitted(
                &d,
                s,
                SIDE,
                "colab-rot1:0",
                Some("I_AM_NOT_AN_AGENT"),
                t0 - 9.0,
            );
            on_external_job_admitted(
                &d,
                s,
                Side::Container,
                "colab-rot1:0",
                Some("T3-container-caller"),
                t0 - 8.5,
            );
            // - uncached delegated subagent (must be skipped!)
            on_external_job_admitted(
                &d,
                s,
                SIDE,
                "colab-rot1:0",
                Some("T3-thread:delegated-task:uncached-child"),
                t0 - 8.0,
            );
            // - stale consumer (> 24h old -> ignored at fallback time)
            on_external_job_admitted(
                &d,
                s,
                SIDE,
                "colab-rot1:0",
                Some("T3-stale-consumer"),
                t0 - 90_000.0,
            );
            // - 4 fresh consumers (including cached subagent resolving to `parent-inkling`):
            //   only top 3 most-recent (`c4`, `c3`, `parent-inkling`) should be notified!
            on_external_job_admitted(&d, s, SIDE, "colab-rot1:0", Some("T3-c1-oldest"), t0 - 500.0);
            on_external_job_admitted(
                &d,
                s,
                SIDE,
                "colab-rot1:0",
                Some("T3-thread:delegated-task:cached-child"),
                t0 - 300.0,
            );
            on_external_job_admitted(&d, s, SIDE, "colab-rot1:0", Some("T3-c3"), t0 - 200.0);
            on_external_job_admitted(&d, s, SIDE, "colab-rot1:0", Some("T3-c4-newest"), t0 - 100.0);

            let class_list = s.recent_external_consumers.get("rtx_pro_6000").unwrap();
            assert_eq!(class_list[0].thread_id, "c4-newest");
            assert_eq!(class_list[0].side, SIDE);
            assert_eq!(class_list[1].thread_id, "c3");
            assert_eq!(class_list[2].thread_id, "parent-inkling");
            assert_eq!(class_list[3].thread_id, "c1-oldest");
            assert!(
                !class_list.iter().any(|c| {
                    c.thread_id.contains("uncached-child")
                        || c.thread_id == TEST_OWNER_TID
                        || c.thread_id == "container-caller"
                        || c.side == Side::Container
                }),
                "uncached delegated child, container caller, and owner must never enter recent consumers: {class_list:?}"
            );

            // Machine rotation: unregister colab-rot1:0, register brand-new colab-rot2:0 of same class!
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "colab-rot1:0", "rotated")
                .unwrap();
            let reg2 = colab_warm_pool_reg("colab-rot2:0", "rot-2", Some(120), Some(1800), Vec::new());
            register_gpu(&d, s, 1, 1000, tx.clone(), reg2).unwrap();
            assert!(
                s.rental_gov[&("colab".into(), "rot-2".into())]
                    .recent_consumer_agents
                    .is_empty(),
                "new rotated machine has no machine-local consumer history yet"
            );

            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
        });

        let sent = direct_sent_log(&d);
        let recipients: Vec<&str> = sent.iter().map(|(tid, _, _)| tid.as_str()).collect();
        assert_eq!(
            recipients,
            vec!["c4-newest", "c3", "parent-inkling"],
            "Tier C must survive machine rotation via recent_external_consumers[gpu_class] and cap at 3"
        );
        assert!(sent[0].2.contains("gpu-run idle-notify add"));

        // Verify Tier C is suppressed when a Tier A subscriber matches the machine (even with higher min_idle_secs).
        let sent_before = direct_sent_log(&d).len();
        d.with(|s| {
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "colab-rot2:0", "rotated")
                .unwrap();
            let reg3 = colab_warm_pool_reg("colab-rot3:0", "rot-3", Some(120), Some(1800), Vec::new());
            register_gpu(&d, s, 1, 1000, tx.clone(), reg3).unwrap();
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                Side::Host(1000),
                "T3-explicit-tier-a",
                vec!["colab".into()],
                vec![],
                None,
                Some(600), // higher than warn_secs (120s)!
                Some(1800),
                None,
            )
            .unwrap();
            tick(&d, s, t0 + 1000.0);
            tick(&d, s, t0 + 1120.0);
        });
        assert_eq!(
            direct_sent_log(&d).len(),
            sent_before,
            "Tier C fallback must be suppressed whenever ANY Tier A subscriber matches the machine"
        );

        // Verify Tier C is also suppressed when Tier B idle_notify_agents is configured (even if it only lists owner).
        d.with(|s| {
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "colab-rot3:0", "rotated")
                .unwrap();
            s.durable.idle_subs.clear();
            let reg4 = colab_warm_pool_reg(
                "colab-rot4:0",
                "rot-4",
                Some(120),
                Some(1800),
                vec![TEST_OWNER.into()],
            );
            register_gpu(&d, s, 1, 1000, tx, reg4).unwrap();
            tick(&d, s, t0 + 2000.0);
            tick(&d, s, t0 + 2120.0);
        });
        assert_eq!(
            direct_sent_log(&d).len(),
            sent_before,
            "Tier C fallback must be suppressed when Tier B idle_notify_agents is configured"
        );
    }

    #[test]
    fn warn_only_extend_idle_after_warn_one_before_and_past_next_repeat() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = colab_warm_pool_reg("colab-snooze:0", "snooze-1", Some(120), Some(1800), Vec::new());
        d.with(|s| register_gpu(&d, s, 1, 1000, tx, reg).unwrap());

        // Idle starts at t0; warn #1 fires at t0 + 120.
        d.with(|s| {
            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
        });
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);

        // 1. Extend-idle AFTER warn #1 that expires BEFORE the next repeat (t0 + 1920):
        //    snooze t0 + 200 -> t0 + 500; when snooze expires at t0 + 500, no premature warn #2,
        //    and next_deadline resumes targeting t0 + 1920 (1420s away).
        d.with(|s| {
            extend_idle(&d, s, SIDE, "colab-1", 300, Some("brief pause".into()), t0 + 200.0)
                .unwrap();
            assert_eq!(next_deadline(s, t0 + 250.0), Some(Duration::from_secs(250)));
            tick(&d, s, t0 + 499.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
            tick(&d, s, t0 + 500.0);
            let gov = &s.rental_gov[&("colab".into(), "snooze-1".into())];
            assert_eq!(gov.idle_extended_until, None);
            assert_eq!(gov.idle_warn_count, 1);
            assert_eq!(next_deadline(s, t0 + 500.0), Some(Duration::from_secs(1420)));
            tick(&d, s, t0 + 1919.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
            tick(&d, s, t0 + 1920.0);
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].reason, "rental_idle_warn");
            assert!(log[1].message.contains("#2"));
        }

        // 2. Extend-idle AFTER warn #2 that snoozes PAST the next repeat time (t0 + 3720):
        //    snooze t0 + 3500 -> t0 + 4100; suppressed at t0 + 3720, fires cleanly at t0 + 4100.
        d.with(|s| {
            extend_idle(&d, s, SIDE, "colab-1", 600, Some("snooze past repeat".into()), t0 + 3500.0)
                .unwrap();
            tick(&d, s, t0 + 3720.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 2);
            assert_eq!(next_deadline(s, t0 + 3720.0), Some(Duration::from_secs(380)));
            tick(&d, s, t0 + 4100.0);
            let gov = &s.rental_gov[&("colab".into(), "snooze-1".into())];
            assert_eq!(gov.idle_extended_until, None);
            assert_eq!(gov.idle_warn_count, 3);
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 4100.0));
            assert_eq!(next_deadline(s, t0 + 4100.0), Some(Duration::from_secs(1800)));
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].reason, "rental_idle_warn");
            assert!(log[2].message.contains("#3"));
        }
        assert!(rx.try_recv().is_err(), "warn-only snooze must never emit ReleaseRental");
    }

    #[test]
    fn reregistration_mode_switches_and_legacy_checkpoint_recovery_without_spin() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // 1. Start in auto-teardown mode (timeout=600, warn=120); fire normal rental_idle at t0 + 120.
        let reg_auto = b200_slot(
            "mode-sw",
            0,
            ExternalGpuState::Ready,
            Some(600),
            Some(120),
            None,
            Some(t0),
        );
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_auto.clone()).unwrap();
            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
            let gov = &s.rental_gov[&("nebius".into(), "mode-sw".into())];
            assert!(gov.idle_warned);
            assert_eq!(
                gov.last_idle_warn_at,
                Some(t0 + 120.0),
                "auto-teardown rental_idle must record last_idle_warn_at"
            );
        });
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 1);
        assert_eq!(d.t3.emergency_log.lock().unwrap()[0].reason, "rental_idle");

        // Switch auto-teardown -> warn-only mid-idle via re-registration: warn state resets cleanly.
        let reg_warn_only = reg_auto
            .clone()
            .with_idle_timeout_secs(Some(0))
            .with_idle_warn_secs(Some(120))
            .with_idle_warn_repeat_secs(Some(1800));
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_warn_only).unwrap();
            let gov = &s.rental_gov[&("nebius".into(), "mode-sw".into())];
            assert_eq!(gov.idle_timeout_secs, None);
            assert!(!gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, None);
            assert_eq!(gov.idle_warn_count, 0);
            assert_eq!(gov.idle_since, Some(t0));
            tick(&d, s, t0 + 150.0);
            let gov = &s.rental_gov[&("nebius".into(), "mode-sw".into())];
            assert!(gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 150.0));
            assert_eq!(gov.idle_warn_count, 1);
            assert_eq!(next_deadline(s, t0 + 150.0), Some(Duration::from_secs(1800)));
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert_eq!(log[1].reason, "rental_idle_warn");
        }

        // Switch warn-only -> auto-teardown mid-idle via re-registration: warn state resets so owner
        // gets a rental_idle countdown before teardown at t0 + 600.
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_auto).unwrap();
            let gov = &s.rental_gov[&("nebius".into(), "mode-sw".into())];
            assert_eq!(gov.idle_timeout_secs, Some(600));
            assert!(!gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, None);
            assert_eq!(gov.idle_warn_count, 0);
            tick(&d, s, t0 + 200.0);
            let gov = &s.rental_gov[&("nebius".into(), "mode-sw".into())];
            assert!(gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 200.0));
            tick(&d, s, t0 + 600.0);
        });
        {
            let log = d.t3.emergency_log.lock().unwrap();
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].reason, "rental_idle");
        }
        assert!(matches!(
            rx.try_recv().unwrap(),
            ProviderEvent::ReleaseRental {
                reason_kind: ReleaseReason::IdleTimeout,
                ..
            }
        ));

        // 2. Auto-teardown extension re-alert also records last_idle_warn_at.
        let reg_ext = b200_slot(
            "ext-ts",
            0,
            ExternalGpuState::Ready,
            Some(600),
            Some(120),
            None,
            Some(t0),
        );
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_ext).unwrap();
            tick(&d, s, t0);
            extend_idle(&d, s, SIDE, "nebius-ext-ts:0", 200, None, t0 + 10.0).unwrap();
            tick(&d, s, t0 + 171.0);
            let gov = &s.rental_gov[&("nebius".into(), "ext-ts".into())];
            assert!(gov.ext_realerted);
            assert!(gov.idle_warned);
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 171.0));
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "nebius-ext-ts:0", "done")
                .unwrap();
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "nebius-mode-sw:0", "done")
                .unwrap();
        });

        // 3a. Legacy checkpoint recovery in warn-only mode with repeats enabled:
        //     `idle_warned = true, last_idle_warn_at = None` recovers without spinning.
        let reg_leg_rep =
            colab_warm_pool_reg("colab-leg-rep:0", "leg-rep", Some(120), Some(1800), Vec::new());
        let em_before_rep = d.t3.emergency_log.lock().unwrap().len();
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg_leg_rep).unwrap();
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "leg-rep".into()))
                .unwrap();
            gov.idle_since = Some(t0);
            gov.idle_warned = true;
            gov.last_idle_warn_at = None;
            assert_eq!(next_deadline(s, t0 + 50.0), Some(Duration::from_secs(70)));
            tick(&d, s, t0 + 50.0);
            assert_eq!(d.t3.emergency_log.lock().unwrap().len(), em_before_rep);
            tick(&d, s, t0 + 120.0);
            let gov = &s.rental_gov[&("colab".into(), "leg-rep".into())];
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 120.0));
            assert_eq!(gov.idle_warn_count, 1);
            assert_eq!(next_deadline(s, t0 + 120.0), Some(Duration::from_secs(1800)));
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "colab-leg-rep:0", "done")
                .unwrap();
        });
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), em_before_rep + 1);

        // 3b. Legacy checkpoint recovery in one-shot warn-only mode (`idle_warn_repeat_secs = Some(0)`):
        //     recovers cleanly, fires once, then next_deadline returns None with zero spin.
        let reg_leg_once =
            colab_warm_pool_reg("colab-leg-once:0", "leg-once", Some(120), Some(0), Vec::new());
        let em_before_once = d.t3.emergency_log.lock().unwrap().len();
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg_leg_once).unwrap();
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "leg-once".into()))
                .unwrap();
            gov.idle_since = Some(t0);
            gov.idle_warned = true;
            gov.last_idle_warn_at = None;
            assert_eq!(next_deadline(s, t0 + 50.0), Some(Duration::from_secs(70)));
            tick(&d, s, t0 + 120.0);
            let gov = &s.rental_gov[&("colab".into(), "leg-once".into())];
            assert_eq!(gov.last_idle_warn_at, Some(t0 + 120.0));
            assert_eq!(gov.idle_warn_count, 1);
            assert_eq!(next_deadline(s, t0 + 120.0), None);
            tick(&d, s, t0 + 5_000.0);
        });
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), em_before_once + 1);
    }

    #[test]
    fn tier_c_repeats_after_cooldown_floor_cross_uid_isolation_pruning_and_cold_cache_reresolution()
    {
        use crate::switch::t3_notify::{ThreadTitleInfo, ThreadTitleParent};

        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx2, _rx2) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        // 1. Tier C fires again on warn-only repeat after 1800s floor even when owner repeat is 60s.
        let reg_fast =
            colab_warm_pool_reg("colab-fast:0", "fast-1", Some(120), Some(60), Vec::new());
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx1.clone(), reg_fast).unwrap();
            on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-fast:0",
                Some("T3-repeat-c"),
                t0 - 10.0,
            );
            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
            let gov = &s.rental_gov[&("colab".into(), "fast-1".into())];
            assert!(!gov.tier_a_notified_this_episode);
            assert_eq!(gov.idle_episode_consumer_notified, vec!["repeat-c".to_string()]);
        });
        assert_eq!(direct_sent_log(&d).len(), 1);
        assert_eq!(direct_sent_log(&d)[0].0, "repeat-c");

        // At t0 + 180 (+60s): owner warn #2 fires, but Tier C enforces 1800s floor!
        d.with(|s| tick(&d, s, t0 + 180.0));
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 2);
        assert_eq!(
            direct_sent_log(&d).len(),
            1,
            "Tier C must enforce 1800s cooldown floor even when idle_warn_repeat_secs is 60s"
        );

        // At t0 + 1920 (+1800s since first Tier C notice): owner warn #3 AND Tier C fires again!
        d.with(|s| tick(&d, s, t0 + 1920.0));
        assert_eq!(d.t3.emergency_log.lock().unwrap().len(), 3);
        let sent_after_repeat = direct_sent_log(&d);
        assert_eq!(sent_after_repeat.len(), 2);
        assert_eq!(sent_after_repeat[1].0, "repeat-c");

        // Verify tier_a_notified_this_episode suppresses Tier C even if Tier A sub is later removed,
        // and clears cleanly when the machine becomes busy again.
        d.with(|s| {
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "fast-1".into()))
                .unwrap();
            gov.tier_a_notified_this_episode = true;
            // Advance past another 1800s cooldown: owner warns, but Tier C stays suppressed.
            tick(&d, s, t0 + 3800.0);
        });
        assert_eq!(direct_sent_log(&d).len(), 2);
        let (busy_job_id, _busy_rx) = enter(&d, SIDE, opsec_spec(false), false, None);
        d.with(|s| {
            let j = s.job_mut(SIDE, busy_job_id).unwrap();
            j.state = JobState::Running;
            j.assigned_gpu = Some("colab-fast:0".into());
            tick(&d, s, t0 + 3810.0);
            assert!(
                !s.rental_gov[&("colab".into(), "fast-1".into())].tier_a_notified_this_episode,
                "is_busy must clear tier_a_notified_this_episode"
            );
            s.job_mut(SIDE, busy_job_id).unwrap().state = JobState::Done;
        });

        // Clean up first machine before testing cross-UID isolation + cold-cache re-resolution.
        d.with(|s| {
            crate::switch::external::unregister_gpu(&d, s, 1, 1000, "colab-fast:0", "done")
                .unwrap();
            s.recent_external_consumers.clear();
        });

        // 2. Cross-UID ACL isolation + deduplication by (side, thread_id) + cold-cache UUID subagent re-resolution.
        let reg_u1000 =
            colab_warm_pool_reg("colab-u1000:0", "u1000-1", Some(120), Some(1800), Vec::new());
        let reg_u2000 =
            colab_warm_pool_reg("colab-u2000:0", "u2000-1", Some(120), Some(1800), Vec::new());
        let sent_before_acl = direct_sent_log(&d).len();
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx1, reg_u1000).unwrap();
            register_gpu(&d, s, 2, 2000, tx2, reg_u2000).unwrap();

            // Root (Host(0)) consumer (authorized for any ready slot).
            on_external_job_admitted(
                &d,
                s,
                Side::Host(0),
                "colab-u2000:0",
                Some("T3-root-consumer"),
                t0 - 14.0,
            );
            // Same thread_id admitted by Host(1000) AND Host(2000) (deduped by (side, thread_id)).
            on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-u1000:0",
                Some("T3-dual-side-tid"),
                t0 - 13.0,
            );
            on_external_job_admitted(
                &d,
                s,
                Side::Host(2000),
                "colab-u2000:0",
                Some("T3-dual-side-tid"),
                t0 - 12.0,
            );

            // Cold-cache UUID subagents admitted while d.t3 title cache is empty:
            // - subagent -> real parent thread
            // - orphan subagent -> parent None (must be skipped)
            // - owner subagent -> parent == TEST_OWNER_TID (must be skipped)
            on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-u1000:0",
                Some("T3-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"),
                t0 - 11.0,
            );
            on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-u1000:0",
                Some("T3-bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"),
                t0 - 10.0,
            );
            on_external_job_admitted(
                &d,
                s,
                Side::Host(1000),
                "colab-u1000:0",
                Some("T3-cccccccc-dddd-4eee-8fff-000000000000"),
                t0 - 9.0,
            );
            // Most-recent uid 2000 consumer on uid 2000's GPU (evaluated before root-consumer;
            // MUST be rejected by cross-UID ACL for uid 1000's GPU).
            on_external_job_admitted(
                &d,
                s,
                Side::Host(2000),
                "colab-u2000:0",
                Some("T3-uid2000-only"),
                t0 - 8.0,
            );

            // Remove uid 2000's GPU so only uid 1000's GPU is active during tick.
            crate::switch::external::unregister_gpu(&d, s, 2, 2000, "colab-u2000:0", "done")
                .unwrap();

            // Warm title cache BEFORE dispatch so cold-cache UUIDs resolve to their parents.
            d.t3.seed_title(
                "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
                ThreadTitleInfo {
                    thread_id: "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee".into(),
                    title: "Cold Subagent".into(),
                    is_subagent: true,
                    parent: Some(ThreadTitleParent {
                        thread_id: "T3-resolved-parent".into(),
                        title: Some("Parent".into()),
                    }),
                },
            );
            d.t3.seed_title(
                "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff",
                ThreadTitleInfo {
                    thread_id: "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff".into(),
                    title: "Orphan Subagent".into(),
                    is_subagent: true,
                    parent: None,
                },
            );
            d.t3.seed_title(
                "cccccccc-dddd-4eee-8fff-000000000000",
                ThreadTitleInfo {
                    thread_id: "cccccccc-dddd-4eee-8fff-000000000000".into(),
                    title: "Owner Subagent".into(),
                    is_subagent: true,
                    parent: Some(ThreadTitleParent {
                        thread_id: TEST_OWNER.into(),
                        title: Some("Owner".into()),
                    }),
                },
            );

            tick(&d, s, t0);
            tick(&d, s, t0 + 120.0);
        });

        let new_sent: Vec<String> = direct_sent_log(&d)[sent_before_acl..]
            .iter()
            .map(|(tid, _, _)| tid.clone())
            .collect();
        assert_eq!(
            new_sent,
            vec![
                "resolved-parent".to_string(),
                "dual-side-tid".to_string(),
                "root-consumer".to_string(),
            ],
            "Tier C must enforce cross-UID ACLs, preserve (side, tid) entries, and re-resolve cold-cache subagents: {new_sent:?}"
        );

        // 3. Global TTL + 64-class cap pruning (direct helper + tick() pruning).
        let mut map: BTreeMap<String, Vec<RecentConsumer>> = BTreeMap::new();
        map.insert(
            "expired_class".into(),
            vec![RecentConsumer {
                side: Side::Host(1000),
                thread_id: "old".into(),
                last_seen: t0 - 90_000.0,
            }],
        );
        map.insert(
            "nan_class".into(),
            vec![RecentConsumer {
                side: Side::Host(1000),
                thread_id: "nan".into(),
                last_seen: f64::NAN,
            }],
        );
        // Two oldest live classes sharing the exact same timestamp (tie-break evicts "cls_a" before "cls_b").
        map.insert(
            "cls_a".into(),
            vec![RecentConsumer {
                side: Side::Host(1000),
                thread_id: "ta".into(),
                last_seen: t0 - 5_000.0,
            }],
        );
        map.insert(
            "cls_b".into(),
            vec![RecentConsumer {
                side: Side::Host(1000),
                thread_id: "tb".into(),
                last_seen: t0 - 5_000.0,
            }],
        );
        for i in 0..MAX_RECENT_CONSUMER_CLASSES {
            map.insert(
                format!("cls_live_{i:02}"),
                vec![RecentConsumer {
                    side: Side::Host(1000),
                    thread_id: format!("t{i}"),
                    last_seen: t0 - 1_000.0 + i as f64,
                }],
            );
        }
        assert!(prune_recent_external_consumers(&mut map, t0));
        assert!(!prune_recent_external_consumers(&mut map, t0));
        assert_eq!(map.len(), MAX_RECENT_CONSUMER_CLASSES);
        assert!(!map.contains_key("expired_class"));
        assert!(!map.contains_key("nan_class"));
        assert!(!map.contains_key("cls_a"));
        assert!(!map.contains_key("cls_b"));

        // Verify tick() prunes stale recent_external_consumers when >24h elapses.
        d.with(|s| {
            assert!(!s.recent_external_consumers.is_empty());
            tick(&d, s, t0 + 100_000.0);
            assert!(
                s.recent_external_consumers.is_empty(),
                "tick() must globally prune expired recent_external_consumers entries"
            );
        });
    }

    #[test]
    fn overlapping_tier_a_subscriptions_dedup_send_direct_and_avoid_next_deadline_spin() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = colab_warm_pool_reg("colab-ovl:0", "ovl-1", Some(0), None, Vec::new());
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                SIDE,
                "T3-overlap-thread",
                vec!["colab".into()],
                vec![],
                None,
                Some(60),
                Some(300),
                Some("by provider".into()),
            )
            .unwrap();
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                SIDE,
                "T3-overlap-thread",
                vec![],
                vec!["rtx_pro_6000".into()],
                None,
                Some(60),
                Some(600),
                Some("by gpu class".into()),
            )
            .unwrap();

            tick(&d, s, t0);
            tick(&d, s, t0 + 60.0);

            let mkey = crate::switch::durable::IdleNotifySub::machine_key("colab", "ovl-1");
            assert_eq!(
                s.durable.idle_subs[0].last_notified_by_machine.get(&mkey),
                Some(&(t0 + 60.0))
            );
            assert_eq!(
                s.durable.idle_subs[1].last_notified_by_machine.get(&mkey),
                Some(&(t0 + 60.0)),
                "overlapping sub must still stamp last_notified_by_machine so next_deadline does not spin"
            );
            assert_eq!(
                next_deadline(s, t0 + 60.0),
                Some(Duration::from_secs(300)),
                "next_deadline must advance to shortest cooldown, never spin at 0s"
            );
            assert!(
                s.rental_gov[&("colab".into(), "ovl-1".into())].tier_a_notified_this_episode
            );
        });
        assert_eq!(
            direct_sent_log(&d).len(),
            1,
            "overlapping Tier A subscriptions for the same thread on one machine must send only 1 send_direct"
        );

        // Defensive `.max(1)` prevents 0-second spin even if a loaded subscription has 0 timers.
        d.with(|s| {
            s.durable.idle_subs.truncate(1);
            s.durable.idle_subs[0].min_idle_secs = 0;
            s.durable.idle_subs[0].cooldown_secs = 0;
            s.durable.idle_subs[0].last_notified_by_machine.clear();
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "ovl-1".into()))
                .unwrap();
            gov.idle_since = Some(t0 + 500.0);
            assert_eq!(next_deadline(s, t0 + 500.0), Some(Duration::from_secs(1)));
            tick(&d, s, t0 + 501.0);
            assert_eq!(next_deadline(s, t0 + 501.0), Some(Duration::from_secs(1)));
        });
        assert_eq!(direct_sent_log(&d).len(), 2);
    }

    #[test]
    fn detached_slot_and_restart_drain_suppress_consumer_notifications_and_tier_a_deadlines() {
        use crate::switch::durable::RestartDrain;
        use crate::switch::external::{DetachedReason, ProviderOwner};

        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = colab_warm_pool_reg(
            "colab-det:0",
            "det-1",
            Some(120),
            Some(1800),
            vec!["T3-det-tier-b".into()],
        );
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), reg.clone()).unwrap();
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                SIDE,
                "T3-det-tier-a",
                vec!["colab".into()],
                vec![],
                None,
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            // Detach slot (active_conn() == None).
            let gpu = s.external_gpus.get_mut("colab-det:0").unwrap();
            gpu.owner = ProviderOwner::Detached {
                peer_uid: 1000,
                until: std::time::Instant::now() + Duration::from_secs(300),
                reason: DetachedReason::DaemonRestart,
                pending_events: Vec::new(),
                entered_cleaning: false,
                entered_draining: false,
            };

            tick(&d, s, t0);
            // Tier A (60s) must NOT schedule on detached slot; only owner warn (120s) schedules.
            assert_eq!(next_deadline(s, t0), Some(Duration::from_secs(120)));
            tick(&d, s, t0 + 60.0);
            tick(&d, s, t0 + 120.0);
        });
        assert!(
            direct_sent_log(&d).is_empty(),
            "detached slot (active_conn == None) must suppress Tier A and Tier B/C consumer notices"
        );

        // Re-attach slot and activate restart_drain: Tier A deadlines + Tier A/B/C notices suppressed.
        let t1 = t0 + 500.0;
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            let gov = s
                .rental_gov
                .get_mut(&("colab".into(), "det-1".into()))
                .unwrap();
            gov.idle_since = Some(t1);
            gov.idle_warned = false;
            gov.last_idle_warn_at = None;
            gov.idle_warn_count = 0;
            gov.tier_a_notified_this_episode = false;
            s.restart_drain = Some(RestartDrain {
                reason: "upgrade".into(),
                requested_at: t1,
                deadline: t1 + 120.0,
                checkpoint_dir: None,
                notify_thread: None,
                ready: false,
                ready_notified: false,
                saved_queued_jobs: 0,
                checkpointed_work_ids: Vec::new(),
            });

            // Tier A (60s) skipped during restart_drain; only owner warn (120s) schedules.
            assert_eq!(next_deadline(s, t1), Some(Duration::from_secs(120)));
            tick(&d, s, t1 + 60.0);
            tick(&d, s, t1 + 120.0);
        });
        assert!(
            direct_sent_log(&d).is_empty(),
            "restart_drain.is_some() must suppress Tier A and Tier B/C consumer notifications"
        );

        // Clearing restart_drain immediately restores Tier A scheduling & notification.
        d.with(|s| {
            s.restart_drain = None;
            assert_eq!(next_deadline(s, t1 + 125.0), Some(Duration::ZERO));
            tick(&d, s, t1 + 125.0);
        });
        assert_eq!(direct_sent_log(&d).len(), 1);
        assert_eq!(direct_sent_log(&d)[0].0, "det-tier-a");
    }

    #[test]
    fn multi_gpu_sibling_slot_registration_and_legacy_sync_preserve_idle_warn_secs() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let slot0 = b200_slot(
            "dual-warn",
            0,
            ExternalGpuState::Ready,
            Some(0),
            Some(90),
            None,
            Some(t0),
        )
        .with_idle_warn_repeat_secs(Some(600));
        let slot1 = b200_slot(
            "dual-warn",
            1,
            ExternalGpuState::Ready,
            Some(0),
            None,
            None,
            Some(t0),
        );

        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx.clone(), slot0.clone()).unwrap();
            // Sibling slot 1 joining with idle_warn_secs = None must NOT clobber slot 0's Some(90).
            register_gpu(&d, s, 1, 1000, tx.clone(), slot1).unwrap();
            let gov = &s.rental_gov[&("nebius".into(), "dual-warn".into())];
            assert_eq!(gov.idle_warn_secs, Some(90));
            assert_eq!(gov.idle_warn_repeat_secs, Some(600));

            // Re-registering slot 0 with idle_warn_secs = None DOES clear it back to default.
            register_gpu(&d, s, 1, 1000, tx, slot0.with_idle_warn_secs(None)).unwrap();
            let gov = &s.rental_gov[&("nebius".into(), "dual-warn".into())];
            assert_eq!(gov.idle_warn_secs, None);
            assert_eq!(gov.effective_idle_warn_secs(), Some(DEFAULT_WARN_ONLY_IDLE_SECS));

            // Rebuilding governance from active slots merges idle_warn_secs across sibling slots
            // regardless of which slot appears first.
            s.rental_gov.clear();
            s.external_gpus.get_mut("nebius-dual-warn:0").unwrap().idle_warn_secs = None;
            s.external_gpus.get_mut("nebius-dual-warn:1").unwrap().idle_warn_secs = Some(75);
            sync_active_machines(s);
            assert_eq!(
                s.rental_gov[&("nebius".into(), "dual-warn".into())].idle_warn_secs,
                Some(75)
            );
        });
    }

    #[test]
    fn next_deadline_handles_extreme_timer_values_and_unready_idle_since_without_panic() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let (tx, _rx) = mpsc::unbounded_channel();
        let t0 = crate::protocol::now_unix().floor() - 60.0;

        let reg = colab_warm_pool_reg("colab-max:0", "max-1", Some(300), None, Vec::new());
        d.with(|s| {
            register_gpu(&d, s, 1, 1000, tx, reg).unwrap();
            let key = ("colab".into(), "max-1".into());
            {
                let gov = s.rental_gov.get_mut(&key).unwrap();
                gov.idle_warn_secs = Some(u64::MAX);
                gov.idle_since = Some(t0);
                gov.ready_observed = true;
            }
            // At Unix epoch ~1.8e9, `(t0 + 2^64) - t0` rounds to `2^64 - 2048` in f64 (fits in Duration);
            // at `now_ts = 0.0`, `(0.0 + 2^64) - 0.0 == 2^64` overflows `Duration::try_from_secs_f64`
            // and clamps to `Duration::MAX`. Neither case may panic.
            let huge_warn = next_deadline(s, t0).expect("warn-only extreme deadline");
            assert!(huge_warn >= Duration::from_secs(u64::MAX - 4096));
            {
                let gov = s.rental_gov.get_mut(&key).unwrap();
                gov.idle_since = Some(0.0);
            }
            assert_eq!(next_deadline(s, 0.0), Some(Duration::MAX));

            // Also verify auto-teardown mode with u64::MAX timeout and warnings opted out.
            {
                let gov = s.rental_gov.get_mut(&key).unwrap();
                gov.idle_since = Some(t0);
                gov.idle_timeout_secs = Some(u64::MAX);
                gov.idle_warn_secs = Some(0);
            }
            let huge_timeout = next_deadline(s, t0).expect("auto-teardown extreme deadline");
            assert!(huge_timeout >= Duration::from_secs(u64::MAX - 4096));
            {
                let gov = s.rental_gov.get_mut(&key).unwrap();
                gov.idle_since = Some(0.0);
            }
            assert_eq!(next_deadline(s, 0.0), Some(Duration::MAX));

            // Unready machine (`ready_observed = false`) with stale `idle_since` must NOT schedule
            // idle-timeout, warn-only, or Tier A deadlines (prevents 0-second spin).
            {
                let gov = s.rental_gov.get_mut(&key).unwrap();
                gov.ready_observed = false;
                gov.idle_timeout_secs = None;
                gov.idle_warn_secs = Some(60);
                gov.idle_since = Some(t0 - 1_000.0);
            }
            crate::switch::durable::add_idle_notify_sub(
                &d,
                s,
                SIDE,
                "T3-unready-sub",
                vec!["colab".into()],
                vec![],
                None,
                Some(60),
                Some(600),
                None,
            )
            .unwrap();
            assert_eq!(next_deadline(s, t0), None);
        });
    }
}
