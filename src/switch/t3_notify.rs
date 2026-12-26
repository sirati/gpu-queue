//! T3 Code agent title lookup (`threads:read-title`), alert steering (`threads:notify`), per-job
//! alert deduplication and batching (2 min for training, 10 s for non-training), and suite/cluster-wide
//! single-message coalescing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

use crate::agent_detect::t3_thread_id;
use crate::protocol::{AlertKind, Category, JobAlert, JobKind, JobState, Mode};
use crate::switch::daemon::Daemon;
use crate::switch::state::{Job, Side, State};

const TITLE_CACHE_TTL: Duration = Duration::from_secs(300);
const TITLE_CACHE_EXPIRE: Duration = Duration::from_secs(1200);
const TITLE_CACHE_MAX_ENTRIES: usize = 512;
const INFLIGHT_EXPIRE: Duration = Duration::from_secs(60);
const CLUSTER_PRUNE_INTERVAL: Duration = Duration::from_secs(60);
const CLUSTER_MAX_INACTIVE: usize = 512;
const EXPLICIT_CLUSTER_IDLE_EXPIRE_SECS: f64 = 7.0 * 86_400.0;
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
/// Per-job startup alert batching delay for non-training jobs (and post-2-min training resumes).
pub const NON_TRAIN_ALERT_BATCH_SECS: f64 = 10.0;
/// Fallback wall-clock delay for stalled training jobs that never accumulate telemetry.
pub const TRAIN_STALLED_ALERT_BATCH_SECS: f64 = 120.0;
/// Upper safety bound waiting for `check_train_efficiency` when telemetry stalls mid-run.
const TRAIN_EFFICIENCY_WAIT_FALLBACK_SECS: f64 = 135.0;
/// Grace window so exclusive `--mean-power-alert` / `--mean-usage-alert` (>10 s telemetry)
/// coalesce into the same 10-second non-train startup batch.
const MEAN_ALERT_COALESCE_FALLBACK_SECS: f64 = 13.0;
/// Suite/cluster coalescing window when multiple concurrent jobs in a suite are active.
pub const SUITE_COALESCE_SECS: f64 = 10.0;

/// Resolved T3 thread identity returned by `GET /api/orchestration/threads/{threadId}/title`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadTitleInfo {
    #[serde(rename = "threadId")]
    pub thread_id: String,
    pub title: String,
    #[serde(rename = "isSubagent", default)]
    pub is_subagent: bool,
    #[serde(default)]
    pub parent: Option<ThreadTitleParent>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadTitleParent {
    #[serde(rename = "threadId")]
    pub thread_id: String,
    #[serde(default)]
    pub title: Option<String>,
}

impl ThreadTitleInfo {
    /// Human-readable agent label including parent thread name when this is a subagent.
    pub fn display(&self) -> String {
        if self.is_subagent {
            if let Some(parent) = &self.parent {
                if let Some(parent_title) = parent.title.as_deref().filter(|s| !s.is_empty()) {
                    return format!("{parent_title} -> subagent {}", self.title);
                }
            }
            return format!("subagent {}", self.title);
        }
        self.title.clone()
    }
}

/// Logical suite or cluster key for coalescing alerts from associated jobs into a single message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteIdentity {
    /// Map key scoped to `(agent_id, suite)`.
    pub key: String,
    /// Human-readable name shown in the combined suite message.
    pub display_name: String,
    /// True when explicitly declared via `--cluster` (never expires while daemon holds state).
    pub explicit_cluster: bool,
}

/// Maps a job to its suite/cluster grouping for T3 alert coalescing.
/// - Explicit `--cluster` always groups all jobs of `(agent_id, cluster)`.
/// - Kernel suites (`JobKind::Kernel`) without `--cluster` group by `(agent_id, kernel, main_name, rev)`.
/// - Non-training experiment/model sweeps without `--cluster` group by `(agent_id, kind, main_name, rev)`.
/// - Non-cooperative training sweeps without `--cluster` group by `(agent_id, train, main_name, rev)`.
/// - Cooperative standalone training jobs (without `--cluster`) return `None` because they already
///   keep one task ID and alert history across cooperative yields.
pub fn alert_suite_key(job: &Job) -> Option<SuiteIdentity> {
    let agent_id = job.spec.agent_id.as_deref()?;
    t3_thread_id(agent_id)?;
    if let Some(cluster) = job.spec.cluster.as_deref().filter(|c| !c.trim().is_empty()) {
        return Some(SuiteIdentity {
            key: format!("{agent_id}\0cluster:{cluster}"),
            display_name: cluster.to_string(),
            explicit_cluster: true,
        });
    }
    let id = job.spec.identity.as_ref()?;
    let rev = id
        .git_commit
        .as_deref()
        .or(id.git_branch.as_deref())
        .unwrap_or("");
    if id.kind == JobKind::Kernel {
        return Some(SuiteIdentity {
            key: format!("{agent_id}\0suite:kernel:{}:{rev}", id.main_name),
            display_name: id.main_name.clone(),
            explicit_cluster: false,
        });
    }
    if job.spec.category != Category::Train {
        return Some(SuiteIdentity {
            key: format!(
                "{agent_id}\0suite:{}:{}:{rev}",
                id.kind.as_str(),
                id.main_name
            ),
            display_name: id.main_name.clone(),
            explicit_cluster: false,
        });
    }
    if !job.spec.cooperative {
        return Some(SuiteIdentity {
            key: format!("{agent_id}\0suite:train:{}:{rev}", id.main_name),
            display_name: id.main_name.clone(),
            explicit_cluster: false,
        });
    }
    None
}

/// Per-cluster / per-suite alert tracking stored across smooth handovers.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterState {
    /// Active (queued/running/stopping) jobs belonging to this suite/cluster.
    #[serde(default)]
    pub active_jobs: HashSet<(Side, u64)>,
    /// Legacy cooldown map retained for backward compatibility with older snapshots.
    #[serde(default)]
    pub last_steered: HashMap<AlertKind, f64>,
    /// Extra alerts suppressed after the suite's single live message was sent.
    /// Maps `AlertKind -> (representative_text, count)`.
    #[serde(default)]
    pub suppressed: BTreeMap<AlertKind, (String, u32)>,
    /// Agent ID associated with this suite/cluster.
    #[serde(default)]
    pub agent_id: Option<String>,
    /// Human-readable display name for this cluster or suite.
    #[serde(default)]
    pub display_name: Option<String>,
    /// True when backed by an explicit `--cluster`.
    #[serde(default)]
    pub explicit_cluster: bool,
    /// True once this suite/cluster has already delivered its single live T3 alert message.
    #[serde(default)]
    pub sent_live: bool,
    /// Alerts currently coalescing before the suite's single live send.
    #[serde(default)]
    pub pending_batch: BTreeMap<AlertKind, (String, u32)>,
    /// Distinct jobs that contributed alerts to `pending_batch`.
    #[serde(default)]
    pub pending_jobs: HashSet<(Side, u64)>,
    /// Representative handle and label for `pending_batch`.
    #[serde(default)]
    pub sample_handle: Option<String>,
    #[serde(default)]
    pub sample_label: Option<String>,
    /// Unix timestamp when `pending_batch` becomes due for delivery.
    #[serde(default)]
    pub batch_due_at: Option<f64>,
    /// Last unix timestamp of activity (register, alert, or finish) in this suite.
    #[serde(default)]
    pub last_activity: f64,
}

/// Background request handled by the T3 notifier task.
#[derive(Debug, Clone)]
pub enum NotifyTask {
    ResolveTitle {
        thread_id: String,
    },
    Steer {
        thread_id: String,
        request_id: String,
        job_handle: String,
        job_label: String,
        body: String,
    },
    /// Direct non-alert event notification (job completion, deferred work ready, restart ready).
    Direct {
        thread_id: String,
        request_id: String,
        message: String,
    },
    /// High-priority emergency worker alert (`POST /api/orchestration/threads/{threadId}/emergency`).
    Emergency {
        thread_id: String,
        emergency_id: String,
        reason: String,
        message: String,
        ack_timeout_secs: u64,
        metadata: serde_json::Value,
    },
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub struct RecordedEmergency {
    pub thread_id: String,
    pub emergency_id: String,
    pub reason: String,
    pub message: String,
    pub ack_timeout_secs: u64,
    pub metadata: serde_json::Value,
}

/// Shared handle held by `Daemon` for non-blocking T3 title lookups, steering notifications,
/// and per-job / per-suite alert batching and deduplication.
pub struct T3Notifier {
    tx: Option<mpsc::UnboundedSender<NotifyTask>>,
    titles: Arc<Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>>,
    title_version: Arc<AtomicU64>,
    inflight_fetches: Mutex<HashMap<String, Instant>>,
    clusters: Mutex<HashMap<String, ClusterState>>,
    last_prune: Mutex<Option<Instant>>,
    #[cfg(test)]
    pub sent_log: Arc<Mutex<Vec<(String, String, String)>>>,
    #[cfg(test)]
    pub emergency_log: Arc<Mutex<Vec<RecordedEmergency>>>,
}

fn insert_title_bounded(
    titles: &Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>,
    version: &AtomicU64,
    thread_id: String,
    info: ThreadTitleInfo,
) {
    let now = Instant::now();
    let mut guard = titles.lock().unwrap_or_else(|e| e.into_inner());
    let changed = guard
        .get(&thread_id)
        .is_none_or(|(_, prev)| prev != &info);
    guard.insert(thread_id, (now, info));
    if guard.len() > TITLE_CACHE_MAX_ENTRIES / 2 {
        guard.retain(|_, (at, _)| now.saturating_duration_since(*at) < TITLE_CACHE_EXPIRE);
    }
    if guard.len() > TITLE_CACHE_MAX_ENTRIES {
        let mut by_age: Vec<(Instant, String)> = guard
            .iter()
            .map(|(k, (at, _))| (*at, k.clone()))
            .collect();
        by_age.sort_by_key(|(at, _)| *at);
        let drop_n = guard.len() - TITLE_CACHE_MAX_ENTRIES;
        for (_, key) in by_age.into_iter().take(drop_n) {
            guard.remove(&key);
        }
    }
    if changed {
        version.fetch_add(1, Ordering::Release);
    }
}

impl T3Notifier {
    pub fn disabled() -> Self {
        Self {
            tx: None,
            titles: Arc::new(Mutex::new(HashMap::new())),
            title_version: Arc::new(AtomicU64::new(0)),
            inflight_fetches: Mutex::new(HashMap::new()),
            clusters: Mutex::new(HashMap::new()),
            last_prune: Mutex::new(None),
            #[cfg(test)]
            sent_log: Arc::new(Mutex::new(Vec::new())),
            #[cfg(test)]
            emergency_log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Monotonic counter incremented whenever a resolved T3 thread title is added or changes.
    pub fn title_version(&self) -> u64 {
        self.title_version.load(Ordering::Acquire)
    }

    pub fn spawn(base_url: Option<String>, token_file: Option<PathBuf>) -> Self {
        let titles: Arc<Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let title_version = Arc::new(AtomicU64::new(0));
        let inflight_fetches = Mutex::new(HashMap::new());
        let clusters = Mutex::new(HashMap::new());
        let last_prune = Mutex::new(None);
        #[cfg(test)]
        let sent_log = Arc::new(Mutex::new(Vec::new()));
        #[cfg(test)]
        let emergency_log = Arc::new(Mutex::new(Vec::new()));

        let Some(url) = base_url.filter(|u| !u.trim().is_empty()) else {
            return Self {
                tx: None,
                titles,
                title_version,
                inflight_fetches,
                clusters,
                last_prune,
                #[cfg(test)]
                sent_log,
                #[cfg(test)]
                emergency_log,
            };
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<NotifyTask>();
        let titles_bg = Arc::clone(&titles);
        let version_bg = Arc::clone(&title_version);
        let url_bg = url.trim_end_matches('/').to_string();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                while let Some(task) = rx.recv().await {
                    let token = token_file.as_deref().and_then(read_token);
                    let Some(token) = token else {
                        continue;
                    };
                    match task {
                        NotifyTask::ResolveTitle { thread_id } => {
                            if let Some(info) = fetch_title(&url_bg, &token, &thread_id).await {
                                insert_title_bounded(&titles_bg, &version_bg, thread_id, info);
                            }
                        }
                        NotifyTask::Steer {
                            thread_id,
                            request_id,
                            job_handle,
                            job_label,
                            body,
                        } => {
                            let info =
                                lookup_or_fetch(&titles_bg, &version_bg, &url_bg, &token, &thread_id)
                                    .await;
                            let who = info
                                .as_ref()
                                .map(ThreadTitleInfo::display)
                                .unwrap_or_else(|| format!("T3-{thread_id}"));
                            let full_msg = format!(
                                "gpu-switch alert for {who} ({job_handle}, {job_label}): {body}"
                            );
                            eprintln!("gpu-switch: warning ({who}): {job_handle} {body}");
                            if let Err(err) =
                                post_notification(&url_bg, &token, &thread_id, &request_id, &full_msg)
                                    .await
                            {
                                eprintln!(
                                    "gpu-switch: T3 notify for {thread_id} ({job_handle}) failed: {err}"
                                );
                            }
                        }
                        NotifyTask::Direct {
                            thread_id,
                            request_id,
                            message,
                        } => {
                            eprintln!("gpu-switch: T3 direct notify ({thread_id}): {message}");
                            if let Err(err) =
                                post_notification(&url_bg, &token, &thread_id, &request_id, &message)
                                    .await
                            {
                                eprintln!(
                                    "gpu-switch: T3 direct notify for {thread_id} failed: {err}"
                                );
                            }
                        }
                        NotifyTask::Emergency {
                            thread_id,
                            emergency_id,
                            reason,
                            message,
                            ack_timeout_secs,
                            metadata,
                        } => {
                            eprintln!(
                                "gpu-switch: T3 emergency ({thread_id}, {emergency_id}, {reason}): {message}"
                            );
                            if let Err(err) = post_emergency(
                                &url_bg,
                                &token,
                                &thread_id,
                                &emergency_id,
                                &reason,
                                &message,
                                ack_timeout_secs,
                                &metadata,
                            )
                            .await
                            {
                                eprintln!(
                                    "gpu-switch: T3 emergency for {thread_id} ({emergency_id}) failed: {err}"
                                );
                            }
                        }
                    }
                }
            });
        }
        Self {
            tx: Some(tx),
            titles,
            title_version,
            inflight_fetches,
            clusters,
            last_prune,
            #[cfg(test)]
            sent_log,
            #[cfg(test)]
            emergency_log,
        }
    }

    pub fn register_job(&self, job: &Job) {
        let Some(suite) = alert_suite_key(job) else {
            return;
        };
        let now_ts = crate::protocol::now_unix();
        let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(suite.key).or_default();
        entry.active_jobs.insert((job.side, job.id));
        if entry.agent_id.is_none() {
            entry.agent_id = job.spec.agent_id.clone();
        }
        if entry.display_name.is_none() {
            entry.display_name = Some(suite.display_name);
        }
        entry.explicit_cluster |= suite.explicit_cluster;
        entry.last_activity = now_ts;
    }

    /// Immediately records and delivers a single alert (used by direct callers/tests).
    pub fn record_alert(
        &self,
        job: &mut Job,
        kind: AlertKind,
        text: String,
        cooldown_secs: f64,
        now_ts: f64,
    ) -> bool {
        if !queue_job_alert(job, kind, text, now_ts) {
            return false;
        }
        let items = std::mem::take(&mut job.pending_alerts);
        self.deliver_job_batch(job, items, cooldown_secs, now_ts)
    }

    /// Delivers a flushed batch of alerts from one job, either directly (for standalone jobs) or
    /// through its suite/cluster single-message deduplicator.
    pub fn deliver_job_batch(
        &self,
        job: &Job,
        items: Vec<(AlertKind, String)>,
        cooldown_secs: f64,
        now_ts: f64,
    ) -> bool {
        if items.is_empty() {
            return false;
        }
        let Some(agent_id) = job.spec.agent_id.clone() else {
            return false;
        };
        if t3_thread_id(&agent_id).is_none() {
            return false;
        }
        let job_label = job_display_label(job);

        let Some(suite) = alert_suite_key(job) else {
            let (req_id, body) = format_standalone_batch(job, &items, now_ts);
            self.steer(&agent_id, req_id, job.handle.clone(), job_label, body);
            return true;
        };

        let to_send = {
            let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(suite.key.clone()).or_default();
            if entry.agent_id.is_none() {
                entry.agent_id = Some(agent_id.clone());
            }
            if entry.display_name.is_none() {
                entry.display_name = Some(suite.display_name.clone());
            }
            entry.explicit_cluster |= suite.explicit_cluster;
            if !entry.explicit_cluster
                && entry.sent_live
                && entry.active_jobs.is_empty()
                && entry.last_activity > 0.0
                && now_ts - entry.last_activity > cooldown_secs
            {
                entry.sent_live = false;
                entry.suppressed.clear();
            }
            entry.last_activity = now_ts;

            if entry.sent_live {
                for (kind, text) in items {
                    entry
                        .suppressed
                        .entry(kind)
                        .and_modify(|(_, count)| *count = count.saturating_add(1))
                        .or_insert((text, 1));
                }
                return false;
            }

            for (kind, text) in items {
                entry
                    .pending_batch
                    .entry(kind)
                    .and_modify(|(_, count)| *count = count.saturating_add(1))
                    .or_insert((text, 1));
            }
            entry.pending_jobs.insert((job.side, job.id));
            entry.sample_handle.get_or_insert_with(|| job.handle.clone());
            entry.sample_label.get_or_insert_with(|| job_label.clone());

            let other_active = entry
                .active_jobs
                .iter()
                .any(|&key| key != (job.side, job.id));
            if !other_active {
                take_suite_dispatch(&suite.key, entry, now_ts, false)
            } else {
                let due = *entry
                    .batch_due_at
                    .get_or_insert(now_ts + SUITE_COALESCE_SECS);
                if now_ts >= due {
                    take_suite_dispatch(&suite.key, entry, now_ts, true)
                } else {
                    None
                }
            }
        };

        if let Some((agent, req_id, handle, label, body)) = to_send {
            self.steer(&agent, req_id, handle, label, body);
            return true;
        }
        false
    }

    /// Flushes any suite/cluster pending alert batch whose coalescing window has elapsed (or whose
    /// active jobs have all finished).
    pub fn flush_due_suites(&self, now_ts: f64) {
        let dispatches = {
            let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (key, entry) in guard.iter_mut() {
                if entry.sent_live || entry.pending_batch.is_empty() {
                    continue;
                }
                let due = entry.batch_due_at.is_some_and(|at| now_ts >= at)
                    || entry.active_jobs.is_empty();
                if due {
                    let more_active = !entry.active_jobs.is_empty();
                    if let Some(msg) = take_suite_dispatch(key, entry, now_ts, more_active) {
                        out.push(msg);
                    }
                }
            }
            out
        };
        for (agent, req_id, handle, label, body) in dispatches {
            self.steer(&agent, req_id, handle, label, body);
        }
    }

    /// Removes a finished job from its suite/cluster active set and flushes the suite's single
    /// pending message immediately if it was the last active job and the suite has not alerted yet.
    /// Once a suite has sent its live alert (`sent_live == true`), finishing jobs never emit
    /// additional messages (avoiding spam across waves or suite completion).
    pub fn finish_job(&self, job: &Job, now_ts: f64) {
        let Some(suite) = alert_suite_key(job) else {
            return;
        };
        let to_send = {
            let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = guard.get_mut(&suite.key) else {
                return;
            };
            entry.active_jobs.remove(&(job.side, job.id));
            entry.last_activity = now_ts;
            if !entry.sent_live && !entry.pending_batch.is_empty() && entry.active_jobs.is_empty() {
                take_suite_dispatch(&suite.key, entry, now_ts, false)
            } else {
                None
            }
        };
        if let Some((agent, req_id, handle, label, body)) = to_send {
            self.steer(&agent, req_id, handle, label, body);
        }
    }

    pub fn snapshot_clusters(&self) -> HashMap<String, ClusterState> {
        self.clusters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn restore_clusters(&self, restored: HashMap<String, ClusterState>) {
        *self.clusters.lock().unwrap_or_else(|e| e.into_inner()) = restored;
    }

    /// Evicts stale inactive suite/cluster entries and expired title/fetch cache entries so
    /// long-running daemons never leak unbounded map entries into memory or `state.json`.
    pub fn prune_stale(&self, now_ts: f64, cooldown_secs: f64) {
        let non_explicit_ttl = cooldown_secs.max(3600.0);
        let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, entry| {
            if !entry.active_jobs.is_empty() || !entry.pending_batch.is_empty() {
                return true;
            }
            if entry.last_activity <= 0.0 || now_ts <= entry.last_activity {
                return true;
            }
            let idle = now_ts - entry.last_activity;
            if entry.explicit_cluster {
                idle <= EXPLICIT_CLUSTER_IDLE_EXPIRE_SECS
            } else {
                idle <= non_explicit_ttl
            }
        });
        let inactive_count = guard
            .values()
            .filter(|e| e.active_jobs.is_empty() && e.pending_batch.is_empty())
            .count();
        if inactive_count > CLUSTER_MAX_INACTIVE {
            let mut inactive: Vec<(f64, String)> = guard
                .iter()
                .filter(|(_, e)| e.active_jobs.is_empty() && e.pending_batch.is_empty())
                .map(|(k, e)| (e.last_activity, k.clone()))
                .collect();
            inactive.sort_by(|a, b| a.0.total_cmp(&b.0));
            let drop_n = inactive_count - CLUSTER_MAX_INACTIVE;
            for (_, key) in inactive.into_iter().take(drop_n) {
                guard.remove(&key);
            }
        }
        drop(guard);

        let now = Instant::now();
        self.inflight_fetches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, prev| now.saturating_duration_since(*prev) < INFLIGHT_EXPIRE);
        self.titles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, (at, _)| now.saturating_duration_since(*at) < TITLE_CACHE_EXPIRE);
    }

    pub fn maybe_prune_stale(&self, now: Instant, now_ts: f64, cooldown_secs: f64) {
        let should_prune = {
            let mut last = self.last_prune.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_none_or(|prev| now.saturating_duration_since(prev) >= CLUSTER_PRUNE_INTERVAL)
            {
                *last = Some(now);
                true
            } else {
                false
            }
        };
        if should_prune {
            self.prune_stale(now_ts, cooldown_secs);
        }
    }

    /// Returns cached title info for `agent_id` (stale-while-revalidate; triggers at most one
    /// background fetch per 15s on cache miss or expiry so live views never spam T3).
    pub fn cached_title(&self, agent_id: Option<&str>) -> Option<ThreadTitleInfo> {
        let tid = agent_id.and_then(t3_thread_id)?;
        let stale_or_cached = {
            let guard = self.titles.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .get(tid)
                .map(|(at, info)| (at.elapsed() < TITLE_CACHE_TTL, info.clone()))
        };
        if let Some((true, info)) = stale_or_cached {
            return Some(info);
        }
        let should_fetch = {
            let mut inflight = self
                .inflight_fetches
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            if inflight.len() > 64 {
                inflight.retain(|_, prev| now.saturating_duration_since(*prev) < INFLIGHT_EXPIRE);
            }
            match inflight.get(tid) {
                Some(&prev) if now.duration_since(prev) < Duration::from_secs(15) => false,
                _ => {
                    inflight.insert(tid.to_string(), now);
                    true
                }
            }
        };
        if should_fetch {
            if let Some(tx) = &self.tx {
                let _ = tx.send(NotifyTask::ResolveTitle {
                    thread_id: tid.to_string(),
                });
            }
        }
        stale_or_cached.map(|(_, info)| info)
    }

    /// Pre-warms the title cache for a newly submitted agent job.
    pub fn prefetch(&self, agent_id: Option<&str>) {
        let _ = self.cached_title(agent_id);
    }

    /// Enqueues a T3 steering notification (and records it in `sent_log` under `#[cfg(test)]`).
    pub fn steer(
        &self,
        agent_id: &str,
        request_id: String,
        job_handle: String,
        job_label: String,
        body: String,
    ) {
        let Some(tid) = t3_thread_id(agent_id) else {
            return;
        };
        #[cfg(test)]
        {
            self.sent_log.lock().unwrap().push((
                tid.to_string(),
                request_id.clone(),
                body.clone(),
            ));
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(NotifyTask::Steer {
                thread_id: tid.to_string(),
                request_id,
                job_handle,
                job_label,
                body,
            });
        }
    }

    /// Enqueues a direct T3 message (completion, ready-to-resume, or restart-ready) to a raw
    /// T3 thread UUID (also accepting `"T3-<uuid>"`).
    pub fn send_direct(&self, thread_id: &str, request_id: String, message: String) {
        let tid = t3_thread_id(thread_id).unwrap_or(thread_id).trim();
        if tid.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.sent_log.lock().unwrap().push((
                tid.to_string(),
                request_id.clone(),
                message.clone(),
            ));
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(NotifyTask::Direct {
                thread_id: tid.to_string(),
                request_id,
                message,
            });
        }
    }

    /// Enqueues a high-priority T3 Emergency Worker alert to `agent_or_thread_id` (accepting
    /// `"T3-<uuid>"` or raw `"<uuid>"`). Ignores empty IDs and `I_AM_NOT_AN_AGENT`.
    pub fn send_emergency(
        &self,
        agent_or_thread_id: &str,
        emergency_id: String,
        reason: String,
        message: String,
        ack_timeout_secs: u64,
        metadata: serde_json::Value,
    ) {
        let trimmed = agent_or_thread_id.trim();
        if trimmed.is_empty() || trimmed == crate::agent_detect::NOT_AN_AGENT {
            return;
        }
        let tid = t3_thread_id(trimmed).unwrap_or(trimmed).trim();
        if tid.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.sent_log.lock().unwrap().push((
                tid.to_string(),
                emergency_id.clone(),
                message.clone(),
            ));
            self.emergency_log.lock().unwrap().push(RecordedEmergency {
                thread_id: tid.to_string(),
                emergency_id: emergency_id.clone(),
                reason: reason.clone(),
                message: message.clone(),
                ack_timeout_secs,
                metadata: metadata.clone(),
            });
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(NotifyTask::Emergency {
                thread_id: tid.to_string(),
                emergency_id,
                reason,
                message,
                ack_timeout_secs,
                metadata,
            });
        }
    }

    #[cfg(test)]
    pub fn seed_title(&self, thread_id: &str, info: ThreadTitleInfo) {
        insert_title_bounded(
            &self.titles,
            &self.title_version,
            thread_id.to_string(),
            info,
        );
    }
}

fn job_display_label(job: &Job) -> String {
    job.spec
        .identity
        .as_ref()
        .map(|id| id.default_label())
        .or_else(|| job.label.clone())
        .unwrap_or_else(|| job.handle.clone())
}

fn format_standalone_batch(
    job: &Job,
    items: &[(AlertKind, String)],
    now_ts: f64,
) -> (String, String) {
    if items.len() == 1 {
        let (kind, text) = &items[0];
        let req_id = format!("gpu-switch:job:{}:{}", job.handle, kind.as_str());
        return (req_id, text.clone());
    }
    let req_id = format!(
        "gpu-switch:job:{}:batch:r{}:{}",
        job.handle, job.runs, now_ts as u64
    );
    let lines = items
        .iter()
        .map(|(_, text)| format!("- {text}"))
        .collect::<Vec<_>>()
        .join("\n");
    (req_id, format!("Multiple alerts:\n{lines}"))
}

fn take_suite_dispatch(
    suite_key: &str,
    entry: &mut ClusterState,
    now_ts: f64,
    more_active: bool,
) -> Option<(String, String, String, String, String)> {
    let agent_id = entry.agent_id.clone()?;
    if entry.pending_batch.is_empty() {
        return None;
    }
    let batch = std::mem::take(&mut entry.pending_batch);
    let jobs = std::mem::take(&mut entry.pending_jobs);
    let sample_handle = entry
        .sample_handle
        .take()
        .unwrap_or_else(|| "suite".to_string());
    let sample_label = entry
        .sample_label
        .take()
        .or_else(|| entry.display_name.clone())
        .unwrap_or_else(|| sample_handle.clone());
    entry.batch_due_at = None;
    entry.sent_live = true;
    for &kind in batch.keys() {
        entry.last_steered.insert(kind, now_ts);
    }

    let display_name = entry
        .display_name
        .as_deref()
        .unwrap_or(&sample_label)
        .to_string();
    let total_alerts: u32 = batch.values().map(|(_, count)| *count).sum();
    let job_count = jobs.len().max(1);
    let body = if batch.len() == 1 && total_alerts == 1 && job_count == 1 && !more_active {
        batch.into_values().next().unwrap().0
    } else {
        let summary = format_dedup_summary(&batch);
        let tag = if entry.explicit_cluster {
            if job_count > 1 {
                format!("[cluster {display_name}, {job_count} jobs]")
            } else {
                format!("[cluster {display_name}]")
            }
        } else if job_count > 1 {
            format!("[suite {display_name}, {job_count} jobs]")
        } else {
            format!("[suite {display_name}]")
        };
        let tail = if more_active || job_count > 1 {
            " (further alerts in this suite are deduplicated)"
        } else {
            ""
        };
        format!("{tag} {summary}{tail}")
    };
    let handle = if job_count > 1 {
        format!(
            "{}:{display_name}",
            if entry.explicit_cluster { "cluster" } else { "suite" }
        )
    } else {
        sample_handle
    };
    let req_id = format!(
        "gpu-switch:suite:{}:{}",
        suite_key.replace('\0', ":"),
        now_ts as u64
    );
    Some((agent_id, req_id, handle, sample_label, body))
}

/// Records an alert once per `(job, kind)` and buffers it in `job.pending_alerts` until the job's
/// batch window elapses (2 min for training, 10 s for non-training, or job end).
/// Returns `true` if newly queued (not previously fired for this job).
pub fn queue_job_alert(job: &mut Job, kind: AlertKind, text: String, now_ts: f64) -> bool {
    if !job.alerts_fired.insert(kind) {
        return false;
    }
    // Store operational alerts on `job.alerts` so status / wait --report include them.
    // Never push contract rules or internal resume variants into `OwnJob.alerts` so older
    // `gpu-run` binaries remain wire-compatible.
    if matches!(
        kind,
        AlertKind::MeanPowerLow | AlertKind::MeanUsageLow | AlertKind::TrainLowEfficiency
    ) {
        job.alerts.push(JobAlert {
            kind,
            text: text.clone(),
            at: now_ts,
            count: 1,
        });
    }
    job.pending_alerts.push((kind, text));
    true
}

/// True when `job.pending_alerts` is ready to flush into a single batched T3 notification.
pub fn should_flush_job_alerts(job: &Job, now: Instant, ending: bool) -> bool {
    if job.pending_alerts.is_empty() {
        return false;
    }
    if ending {
        // If a cooperative or preempted training job ends a turn before its efficiency check,
        // carry startup alerts into the next turn so they still batch together with the check.
        if matches!(job.state, JobState::Yielded | JobState::Preempted)
            && job.spec.category == Category::Train
            && !job.train_efficiency_checked
        {
            return false;
        }
        return true;
    }
    if job.runs > 0 && job.alert_batch_flushed_run == job.runs {
        return true;
    }
    let telem_secs = job.telemetry.summary().map_or(0.0, |s| s.seconds);
    let run_telem_secs = (telem_secs - job.run_telem_baseline_secs).max(0.0);
    let wall_elapsed = if job.starting() {
        let startup_est = job.spec.startup.map_or(0.0, |p| p.seconds);
        job.admitted_at.map_or(0.0, |t| {
            (now.saturating_duration_since(t).as_secs_f64() - startup_est).max(0.0)
        })
    } else {
        job.main_phase_started_at
            .or(job.admitted_at)
            .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64())
    };

    if job.spec.category == Category::Train && !job.train_efficiency_checked {
        if telem_secs < 1.0 && wall_elapsed >= TRAIN_STALLED_ALERT_BATCH_SECS {
            return true;
        }
        return wall_elapsed >= TRAIN_EFFICIENCY_WAIT_FALLBACK_SECS;
    }

    if job.spec.category == Category::Train && job.train_efficiency_checked && job.runs <= 1 {
        return true;
    }

    // Non-training jobs (or training resume turns after the 2-minute check already ran):
    // wait 10 s into this run's main phase so startup + mean alerts arrive together in one reminder.
    let has_mean_alerts = job.spec.mode == Mode::Exclusive
        && (job.spec.mean_power_alert_watts.is_some()
            || job.spec.mean_usage_alert_percent.is_some());
    if has_mean_alerts
        && run_telem_secs >= 1.0
        && run_telem_secs <= NON_TRAIN_ALERT_BATCH_SECS
        && wall_elapsed < MEAN_ALERT_COALESCE_FALLBACK_SECS
    {
        return false;
    }
    wall_elapsed.max(run_telem_secs) >= NON_TRAIN_ALERT_BATCH_SECS
}

/// Flushes `job.pending_alerts` as one combined notification if the batch window is ready (or job is ending).
pub fn flush_job_alerts(
    d: &Daemon,
    job: &mut Job,
    now: Instant,
    now_ts: f64,
    ending: bool,
) -> bool {
    if !should_flush_job_alerts(job, now, ending) {
        return false;
    }
    let items = std::mem::take(&mut job.pending_alerts);
    job.alert_batch_flushed_run = job.runs;
    d.t3.deliver_job_batch(job, items, d.config.cluster_alert_cooldown_secs, now_ts)
}

/// Periodic sweep (called from `daemon::reconcile` and `poller::record`) that flushes any due
/// per-job alert batches and any due suite/cluster coalescing windows.
pub fn flush_due(d: &Daemon, s: &mut State, now: Instant, now_ts: f64) {
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.state == JobState::Running && !job.pending_alerts.is_empty() {
            flush_job_alerts(d, job, now, now_ts, false);
        }
    }
    d.t3.flush_due_suites(now_ts);
    d.t3.maybe_prune_stale(now, now_ts, d.config.cluster_alert_cooldown_secs);
}

/// Formats deduplicated alert summaries without repeating text: `<text>` for 1, `<text> xN` for N > 1.
pub fn format_dedup_summary(alerts: &BTreeMap<AlertKind, (String, u32)>) -> String {
    alerts
        .values()
        .map(|(text, count)| {
            if *count > 1 {
                format!("{text} x{count}")
            } else {
                text.clone()
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn read_token(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn percent_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn parse_http_host_port(base_url: &str) -> Result<(String, String), String> {
    let stripped = base_url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// T3 URLs are supported locally, got {base_url:?}"))?;
    let authority = stripped.split('/').next().unwrap_or(stripped);
    let addr = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok((authority.to_string(), addr))
}

async fn http_request(
    base_url: &str,
    method: Method,
    path: &str,
    token: &str,
    body: Option<String>,
) -> Result<(u16, Vec<u8>), String> {
    let (host, addr) = parse_http_host_port(base_url)?;
    let stream = tokio::time::timeout(HTTP_TIMEOUT, TcpStream::connect(&addr))
        .await
        .map_err(|_| "connect timeout".to_string())?
        .map_err(|e| format!("connect {addr}: {e}"))?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io)
        .await
        .map_err(|e| format!("http handshake: {e}"))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("Host", host)
        .header("Authorization", format!("Bearer {token}"));
    let payload = if let Some(b) = body {
        builder = builder.header("Content-Type", "application/json");
        Full::new(Bytes::from(b))
    } else {
        Full::new(Bytes::new())
    };
    let req = builder
        .body(payload)
        .map_err(|e| format!("build request: {e}"))?;
    let resp = tokio::time::timeout(HTTP_TIMEOUT, sender.send_request(req))
        .await
        .map_err(|_| "response timeout".to_string())?
        .map_err(|e| format!("send request: {e}"))?;
    let status = resp.status().as_u16();
    let collected = tokio::time::timeout(HTTP_TIMEOUT, resp.into_body().collect())
        .await
        .map_err(|_| "body timeout".to_string())?
        .map_err(|e| format!("read body: {e}"))?
        .to_bytes()
        .to_vec();
    Ok((status, collected))
}

async fn fetch_title(base_url: &str, token: &str, thread_id: &str) -> Option<ThreadTitleInfo> {
    let path = format!(
        "/api/orchestration/threads/{}/title",
        percent_encode_segment(thread_id)
    );
    let (status, bytes) = http_request(base_url, Method::GET, &path, token, None)
        .await
        .ok()?;
    if status != 200 {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

async fn lookup_or_fetch(
    cache: &Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>,
    version: &AtomicU64,
    base_url: &str,
    token: &str,
    thread_id: &str,
) -> Option<ThreadTitleInfo> {
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, info)) = guard.get(thread_id) {
            if at.elapsed() < TITLE_CACHE_TTL {
                return Some(info.clone());
            }
        }
    }
    let info = fetch_title(base_url, token, thread_id).await?;
    insert_title_bounded(cache, version, thread_id.to_string(), info.clone());
    Some(info)
}

async fn post_notification(
    base_url: &str,
    token: &str,
    thread_id: &str,
    request_id: &str,
    message: &str,
) -> Result<(), String> {
    let path = format!(
        "/api/orchestration/threads/{}/messages",
        percent_encode_segment(thread_id)
    );
    let body = serde_json::json!({
        "message": message,
        "clientRequestId": request_id,
        "mode": "auto",
    })
    .to_string();
    let (status, bytes) = http_request(base_url, Method::POST, &path, token, Some(body)).await?;
    if (200..300).contains(&status) {
        Ok(())
    } else {
        Err(format!(
            "HTTP {status}: {}",
            String::from_utf8_lossy(&bytes)
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn post_emergency(
    base_url: &str,
    token: &str,
    thread_id: &str,
    emergency_id: &str,
    reason: &str,
    message: &str,
    ack_timeout_secs: u64,
    metadata: &serde_json::Value,
) -> Result<(), String> {
    let path = format!(
        "/api/orchestration/threads/{}/emergency",
        percent_encode_segment(thread_id)
    );
    let body = serde_json::json!({
        "emergencyId": emergency_id,
        "source": "gpu-switch",
        "reason": reason,
        "message": message,
        "ackTimeoutSecs": ack_timeout_secs,
        "metadata": metadata,
    })
    .to_string();
    let (status, bytes) = http_request(base_url, Method::POST, &path, token, Some(body)).await?;
    if (200..300).contains(&status) {
        return Ok(());
    }
    let resp_text = String::from_utf8_lossy(&bytes);
    // Fall back to /messages only on HTTP 404 when an older T3 server lacks the /emergency route
    // (never when the thread itself was not found).
    if status == 404 && !resp_text.contains("thread_not_found") {
        return post_notification(base_url, token, thread_id, emergency_id, message).await;
    }
    Err(format!("HTTP {status}: {resp_text}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_summary_formats_counts_without_repeating_text() {
        let mut map = BTreeMap::new();
        map.insert(AlertKind::MeanPowerLow, ("mean power 120 W < 250 W".into(), 10));
        map.insert(AlertKind::NoVram, ("no GPU VRAM allocation within 1 s".into(), 1));
        let text = format_dedup_summary(&map);
        assert_eq!(
            text,
            "no GPU VRAM allocation within 1 s; mean power 120 W < 250 W x10"
        );
    }

    #[test]
    fn thread_title_info_displays_subagent_and_parent() {
        let top = ThreadTitleInfo {
            thread_id: "t1".into(),
            title: "GPU Queue".into(),
            is_subagent: false,
            parent: None,
        };
        assert_eq!(top.display(), "GPU Queue");
        let sub = ThreadTitleInfo {
            thread_id: "t2".into(),
            title: "Run kernel tests".into(),
            is_subagent: true,
            parent: Some(ThreadTitleParent {
                thread_id: "t1".into(),
                title: Some("GPU Queue".into()),
            }),
        };
        assert_eq!(sub.display(), "GPU Queue -> subagent Run kernel tests");
    }

    #[test]
    fn training_job_batches_startup_violations_until_2min_check_in_one_message() {
        use crate::gpu::{Figures, Sample, Use};
        use crate::protocol::{JobIdentity, JobSpec, Rule};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::state::JobGpuProcess;
        use crate::switch::telemetry::Reading;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;

        let (d, _dir) = daemon(serde_json::json!({}));
        let sp = JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Train,
            cooperative: true,
            agent_id: Some("T3-train-batch".into()),
            identity: Some(JobIdentity {
                kind: JobKind::Experiment,
                main_name: "d384_bf16".into(),
                sub_name: Some("step100".into()),
                git_commit: Some("aaa111".into()),
                git_branch: Some("main".into()),
            }),
            ..spec(Some("uid-1000"))
        };
        let (id, _rx) = enter(&d, SIDE, sp, false, None);
        let t0 = Instant::now();
        d.with(|s| {
            let job = s.job_mut(SIDE, id).unwrap();
            job.state = JobState::Running;
            job.runs = 1;
            job.pid_host = Some(500);
            job.admitted_at = Some(t0);
            job.main_phase_started_at = Some(t0);
            job.gpu_processes = vec![JobGpuProcess {
                pid: 500,
                birth: 1000,
                bytes: Some(4 << 30),
                ram_bytes: None,
                cpu_cores: None,
            }];
            job.timing.get_or_insert_with(Default::default).begin(100 * S);
            // Fire both 1s NoVram and 3s NoInitialCompute at startup.
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
        });

        // Must NOT send at t = 1s, 3s, 10s, or 119s while training job is actively computing toward 2 min.
        let low_sample = {
            let mut smp = Sample::default();
            smp.computing.insert(500);
            smp.utilisation.insert(500, Use { sm: 92, memory: 50 });
            smp.figures = Figures {
                power_draw: Some(480.0),
                power_limit: Some(525.0),
                utilization: Some(92),
                ..Figures::default()
            };
            smp
        };
        for sec in 0..=120u64 {
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                let reading = Reading {
                    card: &low_sample.figures,
                    vram: Some(4 << 30),
                    sm: 92,
                    memory: 50,
                    shared: false,
                };
                job.telemetry.observe(100 * S, (100 + sec) * S, &reading, 5 * S);
                flush_due(
                    &d,
                    s,
                    t0 + Duration::from_secs(sec),
                    1_800_000_000.0 + sec as f64,
                );
            });
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "startup violations for a training run must wait until the 2-minute test"
        );

        // At 121s (>120s), the 2-minute efficiency check triggers and flushes all 3 alerts in ONE message.
        d.with(|s| {
            let job = s.job_mut(SIDE, id).unwrap();
            let reading = Reading {
                card: &low_sample.figures,
                vram: Some(4 << 30),
                sm: 92,
                memory: 50,
                shared: false,
            };
            job.telemetry.observe(100 * S, (100 + 121) * S, &reading, 5 * S);
            job.train_efficiency_checked = true;
            queue_job_alert(
                job,
                AlertKind::TrainLowEfficiency,
                "Low utilisation 92.0%/100% (target is >99%)".into(),
                1_800_000_121.0,
            );
            flush_job_alerts(&d, job, t0 + Duration::from_secs(121), 1_800_000_121.0, false);
        });
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1, "expected exactly 1 combined message, got {log:?}");
            assert_eq!(log[0].0, "train-batch");
            assert!(log[0].2.contains("no GPU VRAM allocation"), "{}", log[0].2);
            assert!(log[0].2.contains("no GPU compute in the first 3 s"), "{}", log[0].2);
            assert!(log[0].2.contains("Low utilisation 92.0%/100%"), "{}", log[0].2);
        }
    }

    #[test]
    fn non_train_batches_startup_violations_for_10s_and_short_job_flushes_once_on_end() {
        use crate::protocol::{JobSpec, Rule};
        use crate::switch::control::tests::{daemon, enter, spec};

        const SIDE: Side = Side::Host(1000);
        let (d, _dir) = daemon(serde_json::json!({}));
        let sp = JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            agent_id: Some("T3-bench-batch".into()),
            ..spec(Some("uid-1000"))
        };
        let (id, _rx) = enter(&d, SIDE, sp.clone(), false, None);
        let t0 = Instant::now();
        d.with(|s| {
            let job = s.job_mut(SIDE, id).unwrap();
            job.state = JobState::Running;
            job.runs = 1;
            job.admitted_at = Some(t0);
            job.main_phase_started_at = Some(t0);
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
            flush_due(&d, s, t0 + Duration::from_secs(9), 1_800_000_009.0);
        });
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "non-train startup alerts must wait 10s"
        );
        d.with(|s| flush_due(&d, s, t0 + Duration::from_secs(10), 1_800_000_010.0));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1, "expected 1 combined reminder at 10s: {log:?}");
            assert!(log[0].2.contains("no GPU VRAM allocation"));
            assert!(log[0].2.contains("no GPU compute in the first 3 s"));
        }

        // Short job ending at 4s flushes all alerts together in 1 message immediately on finish.
        d.t3.sent_log.lock().unwrap().clear();
        let (short_id, _rx2) = enter(&d, SIDE, sp, false, None);
        d.with(|s| {
            let job = s.job_mut(SIDE, short_id).unwrap();
            job.state = JobState::Running;
            job.runs = 1;
            job.admitted_at = Some(t0);
            job.main_phase_started_at = Some(t0);
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
            crate::switch::contract::violated(&d, job, Rule::LowComputeDuty);
            job.state = JobState::Done;
            flush_job_alerts(&d, job, t0 + Duration::from_secs(4), 1_800_000_004.0, true);
        });
        let log = d.t3.sent_log.lock().unwrap();
        assert_eq!(log.len(), 1, "short finished job must send 1 combined reminder");
        assert!(log[0].2.contains("no GPU VRAM allocation"));
        assert!(log[0].2.contains("no GPU compute in the first 3 s"));
        assert!(log[0].2.contains("idle for at least half"));
    }

    #[test]
    fn resume_startup_violations_fire_once_separately_and_never_enter_own_job_alerts() {
        use crate::gpu::Figures;
        use crate::protocol::{JobIdentity, JobSpec, Rule};
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::telemetry::Reading;

        const SIDE: Side = Side::Host(1000);
        const S: u64 = 1_000_000_000;
        let (d, _dir) = daemon(serde_json::json!({}));
        let sp = JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Train,
            cooperative: true,
            agent_id: Some("T3-coop-resume".into()),
            identity: Some(JobIdentity {
                kind: JobKind::Experiment,
                main_name: "d384_nvfp4".into(),
                sub_name: Some("step0".into()),
                git_commit: Some("bbb222".into()),
                git_branch: Some("main".into()),
            }),
            ..spec(Some("uid-1000"))
        };
        let (id, _rx) = enter(&d, SIDE, sp, false, None);
        let t0 = Instant::now();
        // Run 1: startup violations + 200s healthy telemetry -> 1 batched message at 2 min.
        d.with(|s| {
            let job = s.job_mut(SIDE, id).unwrap();
            job.state = JobState::Running;
            job.runs = 1;
            job.admitted_at = Some(t0);
            job.main_phase_started_at = Some(t0);
            job.run_telem_baseline_secs = 0.0;
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
            let figs = Figures {
                power_draw: Some(522.0),
                power_limit: Some(525.0),
                utilization: Some(100),
                ..Figures::default()
            };
            let reading = Reading {
                card: &figs,
                vram: Some(4 << 30),
                sm: 100,
                memory: 60,
                shared: false,
            };
            for sec in 0..=200u64 {
                job.telemetry.observe(100 * S, (100 + sec) * S, &reading, 5 * S);
            }
            job.train_efficiency_checked = true;
            flush_job_alerts(&d, job, t0 + Duration::from_secs(200), 1_800_000_200.0, false);
        });
        assert_eq!(d.t3.sent_log.lock().unwrap().len(), 1);
        d.t3.sent_log.lock().unwrap().clear();

        // Run 2 (first resume): cumulative telemetry is already 200s, so run_telem_baseline_secs=200.0
        // ensures resume violations wait 10s into Run 2 and arrive in ONE combined resume message.
        let t2 = t0 + Duration::from_secs(300);
        d.with(|s| {
            let job = s.job_mut(SIDE, id).unwrap();
            job.runs = 2;
            job.admitted_at = Some(t2);
            job.main_phase_started_at = Some(t2);
            job.run_telem_baseline_secs = job.telemetry.summary().unwrap().seconds;
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
            flush_due(&d, s, t2 + Duration::from_secs(3), 1_800_000_303.0);
        });
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "resume alerts must still wait 10s even when prior turn accumulated 200s telemetry"
        );
        d.with(|s| flush_due(&d, s, t2 + Duration::from_secs(10), 1_800_000_310.0));
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1, "first resume must send 1 combined message: {log:?}");
            assert!(log[0].2.contains("on resume (run 2): no GPU VRAM"), "{}", log[0].2);
            assert!(log[0].2.contains("on resume (run 2): no GPU compute"), "{}", log[0].2);
        }
        d.t3.sent_log.lock().unwrap().clear();

        // Run 3 (second resume): ResumeNoVram and ResumeNoInitialCompute already fired -> 0 messages!
        let t3 = t0 + Duration::from_secs(600);
        d.with(|s| {
            {
                let job = s.job_mut(SIDE, id).unwrap();
                job.runs = 3;
                job.admitted_at = Some(t3);
                job.main_phase_started_at = Some(t3);
                job.run_telem_baseline_secs = job.telemetry.summary().unwrap().seconds;
                crate::switch::contract::violated(&d, job, Rule::NoVram);
                crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
            }
            flush_due(&d, s, t3 + Duration::from_secs(15), 1_800_000_615.0);
            // Wire compatibility: OwnJob.alerts must never serialize resume_no_vram / resume_no_initial_compute.
            let job = s.job(SIDE, id).unwrap();
            let view = crate::switch::view::own_job_of(s, SIDE, job);
            let encoded = serde_json::to_string(&view.alerts).unwrap();
            assert!(!encoded.contains("resume_no_vram"), "{encoded}");
            assert!(!encoded.contains("resume_no_initial_compute"), "{encoded}");
        });
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "subsequent resumes must not repeat resume startup alerts"
        );
    }

    #[test]
    fn kernel_testing_suite_of_100_jobs_sends_strictly_one_message() {
        use crate::protocol::{JobIdentity, JobSpec, Rule};
        use crate::switch::control::tests::{daemon, enter, spec};

        const SIDE: Side = Side::Host(1000);
        let (d, _dir) = daemon(serde_json::json!({}));

        // (A) 100 parallel jobs in an explicit kernel testing cluster -> strictly 1 combined message.
        let mut ids = Vec::new();
        for i in 0..100usize {
            let sp = JobSpec {
                mode: Mode::Shared,
                vram: 1 << 30,
                category: Category::Accuracy,
                agent_id: Some("T3-kernel-agent".into()),
                cluster: Some("geistattn-abc123-suite1".into()),
                identity: Some(JobIdentity {
                    kind: JobKind::Kernel,
                    main_name: "geistattn".into(),
                    sub_name: Some(format!("cell_{i}")),
                    git_commit: Some("abc123".into()),
                    git_branch: Some("main".into()),
                }),
                ..spec(Some("uid-1000"))
            };
            let (id, _rx) = enter(&d, SIDE, sp, false, None);
            d.with(|s| {
                let job = s.job(SIDE, id).unwrap();
                d.t3.register_job(job);
            });
            ids.push(id);
        }

        let t0 = Instant::now();
        let ts0 = 1_800_000_000.0;
        // Wave 1 (first 20 jobs) violate and finish within 5s: coalesced during 10s suite window.
        for (idx, &id) in ids[..20].iter().enumerate() {
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.runs = 1;
                job.admitted_at = Some(t0);
                job.main_phase_started_at = Some(t0);
                crate::switch::contract::violated(&d, job, Rule::NoVram);
                crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
                job.state = JobState::Done;
                let ts = ts0 + (idx as f64) * 0.2;
                flush_job_alerts(&d, job, t0 + Duration::from_secs(2), ts, true);
                d.t3.finish_job(job, ts);
            });
        }
        assert!(
            d.t3.sent_log.lock().unwrap().is_empty(),
            "while remaining suite jobs are active, suite waits its 10s coalesce window"
        );
        // After 10s window elapses -> 1 single coalesced message with x20 counts!
        d.t3.flush_due_suites(ts0 + 11.0);
        {
            let log = d.t3.sent_log.lock().unwrap();
            assert_eq!(log.len(), 1, "expected 1 message for wave 1: {log:?}");
            assert!(log[0].2.contains("x20"), "expected x20 count: {}", log[0].2);
        }

        // Remaining 80 jobs all violate and finish -> ZERO additional messages (not even at suite end!).
        for (idx, &id) in ids[20..].iter().enumerate() {
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.runs = 1;
                job.admitted_at = Some(t0);
                job.main_phase_started_at = Some(t0);
                crate::switch::contract::violated(&d, job, Rule::NoVram);
                crate::switch::contract::violated(&d, job, Rule::LowComputeDuty);
                job.state = JobState::Done;
                let ts = ts0 + 20.0 + idx as f64;
                flush_job_alerts(&d, job, t0 + Duration::from_secs(20), ts, true);
                d.t3.finish_job(job, ts);
            });
        }
        d.t3.flush_due_suites(ts0 + 500.0);
        assert_eq!(
            d.t3.sent_log.lock().unwrap().len(),
            1,
            "100-job kernel cluster must produce strictly 1 T3 message total"
        );

        // (B) 100 sequential kernel jobs WITHOUT --cluster on the same git_commit -> strictly 1 message;
        // then a new git_commit alerts once again.
        d.t3.sent_log.lock().unwrap().clear();
        for i in 0..100usize {
            let sp = JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category: Category::Benchmark,
                agent_id: Some("T3-seq-kernel-agent".into()),
                cluster: None,
                identity: Some(JobIdentity {
                    kind: JobKind::Kernel,
                    main_name: "rwkv7-layer".into(),
                    sub_name: Some(format!("cell_{i}")),
                    git_commit: Some("commit_v1".into()),
                    git_branch: Some("main".into()),
                }),
                ..spec(Some("uid-1000"))
            };
            let (id, _rx) = enter(&d, SIDE, sp, false, None);
            d.with(|s| {
                let job = s.job_mut(SIDE, id).unwrap();
                d.t3.register_job(job);
                job.state = JobState::Running;
                job.runs = 1;
                job.admitted_at = Some(t0);
                job.main_phase_started_at = Some(t0);
                crate::switch::contract::violated(&d, job, Rule::NoVram);
                crate::switch::contract::violated(&d, job, Rule::NoInitialCompute);
                job.state = JobState::Done;
                let ts = ts0 + 1000.0 + (i as f64) * 5.0;
                flush_job_alerts(&d, job, t0 + Duration::from_secs(4), ts, true);
                d.t3.finish_job(job, ts);
            });
        }
        assert_eq!(
            d.t3.sent_log.lock().unwrap().len(),
            1,
            "100 sequential kernel jobs on the same commit must produce strictly 1 message"
        );

        // New git commit on the same kernel alerts again once.
        let sp_v2 = JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            agent_id: Some("T3-seq-kernel-agent".into()),
            cluster: None,
            identity: Some(JobIdentity {
                kind: JobKind::Kernel,
                main_name: "rwkv7-layer".into(),
                sub_name: Some("cell_0".into()),
                git_commit: Some("commit_v2".into()),
                git_branch: Some("main".into()),
            }),
            ..spec(Some("uid-1000"))
        };
        let (id_v2, _rx) = enter(&d, SIDE, sp_v2, false, None);
        d.with(|s| {
            let job = s.job_mut(SIDE, id_v2).unwrap();
            d.t3.register_job(job);
            job.state = JobState::Running;
            job.runs = 1;
            job.admitted_at = Some(t0);
            job.main_phase_started_at = Some(t0);
            crate::switch::contract::violated(&d, job, Rule::NoVram);
            job.state = JobState::Done;
            flush_job_alerts(&d, job, t0 + Duration::from_secs(4), ts0 + 2000.0, true);
            d.t3.finish_job(job, ts0 + 2000.0);
        });
        assert_eq!(
            d.t3.sent_log.lock().unwrap().len(),
            2,
            "new git commit must be treated as a new suite and alert once"
        );
    }

    #[test]
    fn stale_inactive_clusters_and_titles_are_bounded() {
        let notifier = T3Notifier::disabled();
        let ts0 = 1_800_000_000.0;
        {
            let mut clusters = notifier.clusters.lock().unwrap();
            // Old non-explicit cluster (idle 2h > 1h floor) -> should be pruned.
            clusters.insert(
                "old-auto".into(),
                ClusterState {
                    last_activity: ts0 - 7200.0,
                    active_jobs: HashSet::new(),
                    explicit_cluster: false,
                    ..ClusterState::default()
                },
            );
            // Active cluster -> must be kept even with old last_activity.
            clusters.insert(
                "still-active".into(),
                ClusterState {
                    last_activity: ts0 - 999_999.0,
                    active_jobs: HashSet::from([(Side::Host(1000), 1)]),
                    explicit_cluster: false,
                    ..ClusterState::default()
                },
            );
            // Recent explicit cluster (idle 2h < 7d) -> must be kept.
            clusters.insert(
                "recent-explicit".into(),
                ClusterState {
                    last_activity: ts0 - 7200.0,
                    active_jobs: HashSet::new(),
                    explicit_cluster: true,
                    ..ClusterState::default()
                },
            );
            // Ancient explicit cluster (idle 10d > 7d) -> should be pruned.
            clusters.insert(
                "ancient-explicit".into(),
                ClusterState {
                    last_activity: ts0 - 10.0 * 86_400.0,
                    active_jobs: HashSet::new(),
                    explicit_cluster: true,
                    ..ClusterState::default()
                },
            );
        }
        notifier.prune_stale(ts0, 600.0);
        let clusters = notifier.clusters.lock().unwrap();
        assert!(!clusters.contains_key("old-auto"));
        assert!(!clusters.contains_key("ancient-explicit"));
        assert!(clusters.contains_key("still-active"));
        assert!(clusters.contains_key("recent-explicit"));
        drop(clusters);

        // Title cache stays bounded at TITLE_CACHE_MAX_ENTRIES and bumps title_version.
        let v0 = notifier.title_version();
        for i in 0..(TITLE_CACHE_MAX_ENTRIES + 40) {
            let tid = format!("tid-{i}");
            notifier.seed_title(
                &tid,
                ThreadTitleInfo {
                    thread_id: tid.clone(),
                    title: format!("Thread {i}"),
                    is_subagent: false,
                    parent: None,
                },
            );
        }
        assert!(notifier.title_version() > v0);
        assert!(notifier.titles.lock().unwrap().len() <= TITLE_CACHE_MAX_ENTRIES);
    }

    #[tokio::test]
    async fn post_emergency_sends_exact_payload_headers_and_handles_404_fallback() {
        use hyper::server::conn::http1 as server_http1;
        use hyper::service::service_fn;
        use hyper::{Response, StatusCode};
        use tokio::net::TcpListener;

        #[derive(Debug, Clone)]
        struct CapturedReq {
            method: String,
            path: String,
            auth: Option<String>,
            content_type: Option<String>,
            body: serde_json::Value,
        }

        async fn start_mock(
            emergency_status: StatusCode,
            emergency_body: &'static str,
        ) -> (String, Arc<Mutex<Vec<CapturedReq>>>, tokio::task::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let captured = Arc::new(Mutex::new(Vec::new()));
            let cap_bg = Arc::clone(&captured);
            let task = tokio::spawn(async move {
                for _ in 0..4 {
                    let Ok(Ok((stream, _))) =
                        tokio::time::timeout(Duration::from_secs(3), listener.accept()).await
                    else {
                        break;
                    };
                    let cap_conn = Arc::clone(&cap_bg);
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                            let cap_req = Arc::clone(&cap_conn);
                            async move {
                                let method = req.method().as_str().to_string();
                                let path = req.uri().path().to_string();
                                let auth = req
                                    .headers()
                                    .get("authorization")
                                    .and_then(|v| v.to_str().ok())
                                    .map(str::to_string);
                                let content_type = req
                                    .headers()
                                    .get("content-type")
                                    .and_then(|v| v.to_str().ok())
                                    .map(str::to_string);
                                let bytes = req.into_body().collect().await.unwrap().to_bytes();
                                let body: serde_json::Value =
                                    serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
                                cap_req.lock().unwrap().push(CapturedReq {
                                    method,
                                    path: path.clone(),
                                    auth,
                                    content_type,
                                    body,
                                });
                                let (status, resp_body) = if path.ends_with("/emergency") {
                                    (emergency_status, emergency_body)
                                } else {
                                    (StatusCode::OK, r#"{"ok":true}"#)
                                };
                                Ok::<_, hyper::Error>(
                                    Response::builder()
                                        .status(status)
                                        .body(Full::new(Bytes::from_static(resp_body.as_bytes())))
                                        .unwrap(),
                                )
                            }
                        });
                        let _ = server_http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            });
            (format!("http://{addr}"), captured, task)
        }

        // 1. Primary path: /emergency returns 200 OK with exact JSON contract + Bearer header.
        let (url, cap, srv) = start_mock(StatusCode::OK, r#"{"ok":true}"#).await;
        let meta = serde_json::json!({
            "machineAlias": "colab-1",
            "gpuId": "colab-g4:0",
            "provider": "colab",
            "account": "acc_thesirati97"
        });
        post_emergency(
            &url,
            "secret-tok-123",
            "thread-uuid-1",
            "gpu-switch:rental-idle:colab-1:1",
            "rental_idle",
            "Call t3_emergency_ack immediately",
            90,
            &meta,
        )
        .await
        .expect("emergency POST succeeds");
        {
            let reqs = cap.lock().unwrap();
            assert_eq!(reqs.len(), 1);
            assert_eq!(reqs[0].method, "POST");
            assert_eq!(reqs[0].path, "/api/orchestration/threads/thread-uuid-1/emergency");
            assert_eq!(reqs[0].auth.as_deref(), Some("Bearer secret-tok-123"));
            assert_eq!(reqs[0].content_type.as_deref(), Some("application/json"));
            assert_eq!(reqs[0].body["emergencyId"], "gpu-switch:rental-idle:colab-1:1");
            assert_eq!(reqs[0].body["source"], "gpu-switch");
            assert_eq!(reqs[0].body["reason"], "rental_idle");
            assert_eq!(reqs[0].body["message"], "Call t3_emergency_ack immediately");
            assert_eq!(reqs[0].body["ackTimeoutSecs"], 90);
            assert_eq!(reqs[0].body["metadata"], meta);
        }
        srv.abort();

        // 2. Older T3 server returning 404 without "thread_not_found" falls back to /messages.
        let (url2, cap2, srv2) =
            start_mock(StatusCode::NOT_FOUND, r#"{"error":"route not found"}"#).await;
        post_emergency(
            &url2,
            "tok-fallback",
            "thread-uuid-2",
            "gpu-switch:rental-idle:colab-1:2",
            "rental_idle",
            "Fallback body",
            90,
            &meta,
        )
        .await
        .expect("fallback POST to /messages succeeds");
        {
            let reqs = cap2.lock().unwrap();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].path, "/api/orchestration/threads/thread-uuid-2/emergency");
            assert_eq!(reqs[1].path, "/api/orchestration/threads/thread-uuid-2/messages");
            assert_eq!(reqs[1].auth.as_deref(), Some("Bearer tok-fallback"));
            assert_eq!(
                reqs[1].body["clientRequestId"],
                "gpu-switch:rental-idle:colab-1:2"
            );
            assert_eq!(reqs[1].body["message"], "Fallback body");
        }
        srv2.abort();

        // 3. HTTP 404 with "thread_not_found" must NOT fall back to /messages.
        let (url3, cap3, srv3) =
            start_mock(StatusCode::NOT_FOUND, r#"{"error":"thread_not_found"}"#).await;
        let err = post_emergency(
            &url3,
            "tok-nf",
            "missing-thread",
            "gpu-switch:rental-idle:colab-1:3",
            "rental_idle",
            "Should not fallback",
            90,
            &meta,
        )
        .await;
        assert!(err.is_err());
        assert_eq!(cap3.lock().unwrap().len(), 1);
        srv3.abort();
    }
}
