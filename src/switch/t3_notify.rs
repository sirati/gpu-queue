//! T3 Code agent title lookup (`threads:read-title`), alert steering (`threads:notify`), per-job
//! alert deduplication, and per-cluster 30-minute rate limiting with deduplicated final summaries.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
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
use crate::protocol::{now_unix, AlertKind, JobAlert};
use crate::switch::state::{Job, Side};

const TITLE_CACHE_TTL: Duration = Duration::from_secs(300);
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);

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

/// Per-cluster alert tracking stored in `State`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterState {
    /// Active (queued/running/stopping) jobs belonging to this cluster.
    #[serde(default)]
    pub active_jobs: HashSet<(Side, u64)>,
    /// Last unix timestamp when an alert of `AlertKind` was steered live for this cluster.
    #[serde(default)]
    pub last_steered: HashMap<AlertKind, f64>,
    /// Extra alerts suppressed by the 30-minute per-cluster cooldown, accumulated for the final summary.
    /// Maps `AlertKind -> (representative_text, count)`.
    #[serde(default)]
    pub suppressed: BTreeMap<AlertKind, (String, u32)>,
    /// Agent ID associated with this cluster (for delivering the final cluster summary).
    #[serde(default)]
    pub agent_id: Option<String>,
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
}

/// Shared handle held by `Daemon` for non-blocking T3 title lookups, steering notifications,
/// and per-cluster alert rate limiting / final summaries.
pub struct T3Notifier {
    tx: Option<mpsc::UnboundedSender<NotifyTask>>,
    titles: Arc<Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>>,
    inflight_fetches: Mutex<HashMap<String, Instant>>,
    clusters: Mutex<HashMap<String, ClusterState>>,
    #[cfg(test)]
    pub sent_log: Arc<Mutex<Vec<(String, String, String)>>>,
}

impl T3Notifier {
    pub fn disabled() -> Self {
        Self {
            tx: None,
            titles: Arc::new(Mutex::new(HashMap::new())),
            inflight_fetches: Mutex::new(HashMap::new()),
            clusters: Mutex::new(HashMap::new()),
            #[cfg(test)]
            sent_log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn spawn(base_url: Option<String>, token_file: Option<PathBuf>) -> Self {
        let titles: Arc<Mutex<HashMap<String, (Instant, ThreadTitleInfo)>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let inflight_fetches = Mutex::new(HashMap::new());
        let clusters = Mutex::new(HashMap::new());
        #[cfg(test)]
        let sent_log = Arc::new(Mutex::new(Vec::new()));

        let Some(url) = base_url.filter(|u| !u.trim().is_empty()) else {
            return Self {
                tx: None,
                titles,
                inflight_fetches,
                clusters,
                #[cfg(test)]
                sent_log,
            };
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<NotifyTask>();
        let titles_bg = Arc::clone(&titles);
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
                                titles_bg
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .insert(thread_id, (Instant::now(), info));
                            }
                        }
                        NotifyTask::Steer {
                            thread_id,
                            request_id,
                            job_handle,
                            job_label,
                            body,
                        } => {
                            let info = lookup_or_fetch(&titles_bg, &url_bg, &token, &thread_id).await;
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
                    }
                }
            });
        }
        Self {
            tx: Some(tx),
            titles,
            inflight_fetches,
            clusters,
            #[cfg(test)]
            sent_log,
        }
    }

    pub fn register_job(&self, side: Side, id: u64, cluster: Option<&str>, agent_id: Option<&str>) {
        let Some(cluster) = cluster else {
            return;
        };
        let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(cluster.to_string()).or_default();
        entry.active_jobs.insert((side, id));
        if entry.agent_id.is_none() {
            entry.agent_id = agent_id.map(str::to_string);
        }
    }

    pub fn record_alert(
        &self,
        job: &mut Job,
        kind: AlertKind,
        text: String,
        cooldown_secs: f64,
        now_ts: f64,
    ) -> bool {
        let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
        record_alert(self, &mut guard, job, kind, text, cooldown_secs, now_ts)
    }

    pub fn finish_job(&self, side: Side, id: u64, cluster: Option<&str>) {
        let Some(cluster_name) = cluster else {
            return;
        };
        let (agent_id, summary) = {
            let mut guard = self.clusters.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = guard.get_mut(cluster_name) else {
                return;
            };
            entry.active_jobs.remove(&(side, id));
            if !entry.active_jobs.is_empty() || entry.suppressed.is_empty() {
                return;
            }
            let summary = format_dedup_summary(&entry.suppressed);
            let agent_id = entry.agent_id.clone();
            entry.suppressed.clear();
            (agent_id, summary)
        };
        if let Some(agent_id) = agent_id {
            let req_id = format!(
                "gpu-switch:cluster-summary:{cluster_name}:{}",
                now_unix() as u64
            );
            self.steer(
                &agent_id,
                req_id,
                format!("cluster:{cluster_name}"),
                cluster_name.to_string(),
                format!("Cluster {cluster_name} finished with extra alerts: {summary}"),
            );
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

    /// Returns cached title info for `agent_id` (stale-while-revalidate; triggers at most one
    /// background fetch per 15s on cache miss or expiry so 10 Hz live views never spam T3).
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

    #[cfg(test)]
    pub fn seed_title(&self, thread_id: &str, info: ThreadTitleInfo) {
        self.titles
            .lock()
            .unwrap()
            .insert(thread_id.to_string(), (Instant::now(), info));
    }
}

/// Records an alert on a job, enforces once-per-`(job, alert_kind)` deduplication and per-cluster
/// 30-minute rate limiting, and dispatches T3 steering when allowed.
/// Returns `true` if a live steer was emitted immediately.
pub fn record_alert(
    notifier: &T3Notifier,
    clusters: &mut HashMap<String, ClusterState>,
    job: &mut Job,
    kind: AlertKind,
    text: String,
    cooldown_secs: f64,
    now_ts: f64,
) -> bool {
    // Each (job, alert_kind) can only fire and steer once.
    if !job.alerts_fired.insert(kind) {
        return false;
    }
    // Store operational (non-contract-Rule) alerts on `job.alerts` so status / wait --report include them.
    if matches!(kind, AlertKind::MeanPowerLow | AlertKind::MeanUsageLow) {
        job.alerts.push(JobAlert {
            kind,
            text: text.clone(),
            at: now_ts,
            count: 1,
        });
    }
    let job_label = job
        .spec
        .identity
        .as_ref()
        .map(|id| id.default_label())
        .or_else(|| job.label.clone())
        .unwrap_or_else(|| job.handle.clone());
    let Some(agent_id) = job.spec.agent_id.clone() else {
        return false;
    };
    if t3_thread_id(&agent_id).is_none() {
        return false;
    }

    if let Some(cluster_name) = job.spec.cluster.clone() {
        let cluster = clusters.entry(cluster_name.clone()).or_default();
        if cluster.agent_id.is_none() {
            cluster.agent_id = Some(agent_id.clone());
        }
        let recently_steered = cluster
            .last_steered
            .get(&kind)
            .is_some_and(|&prev| now_ts - prev < cooldown_secs);
        if recently_steered {
            cluster
                .suppressed
                .entry(kind)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((text, 1));
            return false;
        }
        cluster.last_steered.insert(kind, now_ts);
        let req_id = format!(
            "gpu-switch:cluster:{cluster_name}:{}:{}",
            kind.as_str(),
            job.handle
        );
        notifier.steer(
            &agent_id,
            req_id,
            job.handle.clone(),
            job_label,
            format!("[cluster {cluster_name}] {text}"),
        );
        return true;
    }

    let req_id = format!("gpu-switch:job:{}:{}", job.handle, kind.as_str());
    notifier.steer(&agent_id, req_id, job.handle.clone(), job_label, text);
    true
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
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(thread_id.to_string(), (Instant::now(), info.clone()));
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
}
