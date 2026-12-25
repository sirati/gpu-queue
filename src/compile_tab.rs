//! Built-in Compile Queue tab for `gpu-run status --live`.
//!
//! Queries both the local `doggy-compile` daemon (over its user-scoped abstract Unix socket) and the
//! local `cute-remote-broker` HTTP status server (`127.0.0.1:17420` by default, or
//! `$CUTE_REMOTE_COMPILE_STATUS_URL`), rendering local jobs, host-memory claims, and Hetzner/local
//! remote compile devices + jobs into a standard `PluginTabView`.
//!
//! Runs strictly on demand inside `gpu-run status --live`, using 0% CPU when no live viewer is open,
//! and returns `None` if neither service is reachable (e.g. inside an isolated container).

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use bytes::Bytes;
use http_body_util::Full;
use hyper::header::HeaderValue;
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::net::TcpStream;

use crate::compiler;
use crate::compiler::client::{Client, Deadline, Failure};
use crate::http::collect_limited;
use crate::protocol::{now_unix, PluginAlign, PluginTabView, PluginTableColumn};
use crate::status_view::{Align, Table};

pub const COMPILE_TAB_ID: &str = "compile-queue";
const DEFAULT_BROKER_ADDR: &str = "127.0.0.1:17420";
const FETCH_TIMEOUT: Duration = Duration::from_millis(350);
const HTTP_BODY_LIMIT: usize = 4 * 1024 * 1024;
const MAX_RECENT_REMOTE: usize = 30;

/// Reusable single-threaded fetcher for the Compile Queue live tab.
pub struct CompileTabClient {
    rt: tokio::runtime::Runtime,
    state_dir: Option<PathBuf>,
    broker_addr: Option<String>,
    broker_explicit: bool,
}

impl CompileTabClient {
    pub fn new() -> Result<Self, String> {
        let state_dir = state_dir_from_env();
        let (broker_addr, broker_explicit) = broker_addr_from_env();
        if state_dir.is_none() && broker_addr.is_none() {
            return Err("compile tab disabled".into());
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("compile tab runtime: {e}"))?;
        Ok(Self {
            rt,
            state_dir,
            broker_addr,
            broker_explicit,
        })
    }

    pub fn fetch(&self) -> Option<PluginTabView> {
        let owns_compile_state = self.state_dir.as_deref().is_some_and(|dir| {
            std::fs::metadata(dir)
                .map(|m| m.uid() == unsafe { libc::getuid() })
                .unwrap_or(false)
        });
        let probe_broker = if self.broker_explicit || owns_compile_state {
            self.broker_addr.as_deref()
        } else {
            None
        };
        if self.state_dir.is_none() && probe_broker.is_none() {
            return None;
        }
        self.rt.block_on(async {
            let local_fut = async {
                match self.state_dir.as_deref() {
                    Some(dir) => fetch_local(dir).await,
                    None => None,
                }
            };
            let broker_fut = fetch_broker(probe_broker);
            let (local, (status, jobs, exec)) = tokio::join!(local_fut, broker_fut);
            build_compile_tab(
                local.as_ref(),
                status.as_ref(),
                jobs.as_ref(),
                exec.as_ref(),
                now_unix(),
            )
        })
    }
}

fn state_dir_from_env() -> Option<PathBuf> {
    match std::env::var("GPU_QUEUE_COMPILE_STATE_DIR") {
        Ok(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed == "off" || trimmed == "none" {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Err(_) => Some(compiler::default_state()),
    }
}

fn broker_addr_from_env() -> (Option<String>, bool) {
    let raw = std::env::var("CUTE_REMOTE_COMPILE_STATUS_URL").ok();
    match raw {
        None => (Some(DEFAULT_BROKER_ADDR.to_string()), false),
        Some(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed == "off" || trimmed == "none" {
                return (None, true);
            }
            let stripped = trimmed
                .strip_prefix("http://")
                .or_else(|| trimmed.strip_prefix("https://"))
                .unwrap_or(trimmed);
            let host_port = stripped.split('/').next().unwrap_or("").trim();
            if host_port.is_empty() {
                (None, true)
            } else if host_port.contains(':') {
                (Some(host_port.to_string()), true)
            } else {
                (Some(format!("{host_port}:80")), true)
            }
        }
    }
}

async fn fetch_local(state_dir: &Path) -> Option<Value> {
    let client = Client::new(state_dir).ok()?;
    let deadline = Deadline::after(FETCH_TIMEOUT);
    match client.live_status(deadline).await {
        Ok(v) => Some(v),
        Err(Failure::Refused(_)) => client.health(Deadline::after(FETCH_TIMEOUT)).await.ok(),
        Err(_) => None,
    }
}

async fn fetch_broker(addr: Option<&str>) -> (Option<Value>, Option<Value>, Option<Value>) {
    let Some(addr) = addr else {
        return (None, None, None);
    };
    let status = http_get_json(addr, "/status").await;
    if status.is_none() {
        return (None, None, None);
    }
    let (jobs, exec) = tokio::join!(
        http_get_json(addr, "/v1/jobs"),
        http_get_json(addr, "/v1/exec"),
    );
    (status, jobs, exec)
}

async fn http_get_json(addr: &str, path: &str) -> Option<Value> {
    tokio::time::timeout(FETCH_TIMEOUT, async {
        let stream = TcpStream::connect(addr).await.ok()?;
        let _ = stream.set_nodelay(true);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .ok()?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut req = Request::builder()
            .method(Method::GET)
            .uri(path)
            .body(Full::new(Bytes::new()))
            .ok()?;
        req.headers_mut()
            .insert("host", HeaderValue::from_str(addr).ok()?);
        let resp = sender.send_request(req).await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body = collect_limited(resp.into_body(), HTTP_BODY_LIMIT)
            .await
            .ok()?;
        serde_json::from_slice(&body).ok()
    })
    .await
    .ok()
    .flatten()
}

fn fmt_bytes(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1}G", bytes as f64 / (1u64 << 30) as f64)
    } else if bytes >= 1 << 20 {
        format!("{}M", bytes >> 20)
    } else if bytes == 0 {
        "-".into()
    } else {
        format!("{}K", bytes >> 10)
    }
}

fn fmt_secs(secs: f64) -> String {
    let s = secs.max(0.0);
    if s >= 3600.0 {
        let total = s.round() as u64;
        format!("{}h{:02}m", total / 3600, (total % 3600) / 60)
    } else if s >= 60.0 {
        let total = s.round() as u64;
        format!("{}m{:02}s", total / 60, total % 60)
    } else {
        format!("{s:.1}s")
    }
}

fn short_id(id: &str) -> String {
    if id.chars().count() <= 14 {
        id.to_string()
    } else {
        id.chars().take(14).collect()
    }
}

fn basename_or(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
        .to_string()
}

fn claim_is_granted(c: &Value) -> bool {
    c["granted"]
        .as_bool()
        .unwrap_or_else(|| c["state"].as_str() == Some("granted"))
}

/// Pure projection from `doggy-compile` + `cute-remote-broker` JSON into a `PluginTabView`.
pub fn build_compile_tab(
    local: Option<&Value>,
    broker_status: Option<&Value>,
    broker_jobs: Option<&Value>,
    broker_exec: Option<&Value>,
    now_secs: f64,
) -> Option<PluginTabView> {
    if local.is_none() && broker_status.is_none() {
        return None;
    }

    let mut panel: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    if let Some(loc) = local {
        let running = loc["running"].as_u64().unwrap_or(0);
        let queued = loc["queued_total"]
            .as_u64()
            .or_else(|| loc["queued_jobs"].as_array().map(|a| a.len() as u64))
            .unwrap_or(0);
        let draining = loc["draining"].as_bool().unwrap_or(false);
        if draining {
            warnings.push("compile-queue: daemon is draining".into());
        }
        let res = &loc["resources"];
        let cores_total = res["cores"].as_array().map(|a| a.len()).unwrap_or(0);
        let cores_used = res["assigned_cores"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        let idle_slots = res["idle_slots"].as_u64().unwrap_or(0);
        let avail_mem = res["available_memory_bytes"].as_u64().unwrap_or(0);
        let cap_mem = res["memory_capacity_bytes"].as_u64().unwrap_or(0);
        let reserved_mem = res["reserved_memory_bytes"].as_u64().unwrap_or(0);
        let hm = &loc["host_memory"];
        let claims = hm["claims"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        let granted_claims = claims
            .iter()
            .filter(|c| claim_is_granted(c))
            .count();
        let waiting_claims = claims.len().saturating_sub(granted_claims);
        let hm_reserved = hm["reserved_bytes"]
            .as_u64()
            .or_else(|| hm["claimed_bytes"].as_u64())
            .unwrap_or(0);

        let drain_tag = if draining { " [DRAINING]" } else { "" };
        panel.push(format!(
            "local compile-queue{drain_tag}: running {running}, queued {queued}, cores {cores_used}/{cores_total} (idle slots {idle_slots}), RAM avail {}/{} (reserved {}, claims {granted_claims}g/{waiting_claims}w {})",
            fmt_bytes(avail_mem),
            fmt_bytes(cap_mem),
            fmt_bytes(reserved_mem),
            fmt_bytes(hm_reserved),
        ));
    }

    if let Some(st) = broker_status {
        let mlir_run = st["async_running"].as_u64().unwrap_or(0);
        let mlir_q = st["async_queued"].as_u64().unwrap_or(0);
        let exec_run = st["exec_running"].as_u64().unwrap_or(0);
        let exec_q = st["exec_queued"].as_u64().unwrap_or(0);
        let headroom = st["headroom"]["headroom_gb"].as_f64();
        let avail_gb = st["headroom"]["available_gb"].as_f64();
        let spill = st["headroom"]["spillover_allowed"].as_bool();
        let mem_part = match (avail_gb, headroom, spill) {
            (Some(a), Some(h), Some(sp)) => format!(
                ", local avail {a:.1}G / headroom {h:.1}G (spillover {})",
                if sp { "on" } else { "off" }
            ),
            _ => String::new(),
        };
        panel.push(format!(
            "remote-compile-broker: mlir {mlir_run} run / {mlir_q} queued, exec {exec_run} run / {exec_q} queued{mem_part}"
        ));

        if let Some(backends) = st["backends"].as_array() {
            if !backends.is_empty() {
                let mut tbl = Table::new(&[
                    ("COMPILE DEVICE", Align::Left),
                    ("TIER", Align::Left),
                    ("STATE", Align::Left),
                    ("WORKERS", Align::Right),
                    ("LOAD (1m/5m)", Align::Right),
                    ("AVAIL RAM", Align::Right),
                    ("AVG COMPILE", Align::Right),
                    ("DONE (M/E)", Align::Right),
                    ("ERR (M/E)", Align::Right),
                ]);
                for b in backends {
                    let name = b["name"].as_str().unwrap_or("-").to_string();
                    let tier = b["tier"].as_str().unwrap_or("-").to_string();
                    let healthy = b["healthy"].as_bool().unwrap_or(false);
                    if !healthy {
                        warnings.push(format!("compile device {name} ({tier}) is unhealthy"));
                    }
                    let state = if healthy { "healthy" } else { "down" }.to_string();
                    let in_flight = b["in_flight"].as_u64().unwrap_or(0);
                    let max_w = b["max_workers"].as_u64().unwrap_or(0);
                    let workers = format!("{in_flight}/{max_w}");
                    let load = b["remote_loadavg"]
                        .as_array()
                        .and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)))
                        .map(|(l1, l5)| format!("{l1:.1}/{l5:.1}"))
                        .unwrap_or_else(|| "-".into());
                    let ram = b["remote_mem_avail_gb"]
                        .as_f64()
                        .map(|g| format!("{g:.1} GiB"))
                        .unwrap_or_else(|| "-".into());
                    let avg = b["avg_compile_secs"]
                        .as_f64()
                        .filter(|v| *v > 0.0)
                        .map(|s| format!("{s:.1}s"))
                        .unwrap_or_else(|| "-".into());
                    let done = format!(
                        "{}/{}",
                        b["completed"].as_u64().unwrap_or(0),
                        b["exec_completed"].as_u64().unwrap_or(0)
                    );
                    let errs = format!(
                        "{}/{}",
                        b["errors"].as_u64().unwrap_or(0),
                        b["exec_errors"].as_u64().unwrap_or(0)
                    );
                    tbl.row(vec![
                        Some(name),
                        Some(tier),
                        Some(state),
                        Some(workers),
                        Some(load),
                        Some(ram),
                        Some(avg),
                        Some(done),
                        Some(errs),
                    ]);
                }
                panel.extend(tbl.lines());
            }
        }
    }

    let columns = vec![
        PluginTableColumn { title: "ID".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "SOURCE".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "STATE".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "DEVICE".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "TYPE".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "PRIO".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "RAM".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "ELAPSED".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "LABEL / TARGET".into(), align: PluginAlign::Left },
    ];

    let mut running_rows: Vec<Vec<String>> = Vec::new();
    let mut body_rows: Vec<Vec<String>> = Vec::new();

    // 1. Local doggy-compile jobs & host memory claims
    if let Some(loc) = local {
        if let Some(rjobs) = loc["running_jobs"].as_array() {
            for j in rjobs {
                let id = short_id(j["job_id"].as_str().unwrap_or("-"));
                let offloaded = j["offloaded"].as_bool().unwrap_or(false);
                let state = if offloaded { "offloaded" } else { "running" }.to_string();
                let device = j["cpu"]
                    .as_u64()
                    .map(|c| format!("local:cpu{c}"))
                    .unwrap_or_else(|| "local".into());
                let kind = j["execution_class"]
                    .as_str()
                    .unwrap_or("compile")
                    .to_string();
                let prio = j["priority"]
                    .as_i64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "0".into());
                let ram = fmt_bytes(j["memory_bytes"].as_u64().unwrap_or(0));
                let elapsed = j["elapsed_seconds"]
                    .as_f64()
                    .map(fmt_secs)
                    .unwrap_or_else(|| "-".into());
                let label = j["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        let party = j["party"].as_str().unwrap_or("");
                        let grp = j["group_id"].as_str().unwrap_or("");
                        if party.is_empty() {
                            grp.to_string()
                        } else {
                            format!("{party} ({grp})")
                        }
                    });
                running_rows.push(vec![
                    id,
                    "local".into(),
                    state,
                    device,
                    kind,
                    prio,
                    ram,
                    elapsed,
                    label,
                ]);
            }
        } else if let Some(subqueues) = loc["subqueues"].as_array() {
            // Fallback when talking to an older doggy-compile daemon without `live_status`.
            for sq in subqueues {
                let run = sq["running"].as_u64().unwrap_or(0);
                let grp = sq["group_id"].as_str().unwrap_or("-");
                let party = sq["party"].as_str().unwrap_or("-");
                let prio = sq["priority"]
                    .as_i64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "0".into());
                let limit = sq["concurrency_limit"].as_u64().unwrap_or(0);
                let row = vec![
                    short_id(grp),
                    "local".into(),
                    if run > 0 { format!("running({run})") } else { "queued".into() },
                    "local".into(),
                    "group".into(),
                    prio,
                    "-".into(),
                    "-".into(),
                    format!("{party} (limit {limit})"),
                ];
                if run > 0 {
                    running_rows.push(row);
                } else {
                    body_rows.push(row);
                }
            }
        }

        if let Some(qjobs) = loc["queued_jobs"].as_array() {
            for j in qjobs {
                let id = short_id(j["job_id"].as_str().unwrap_or("-"));
                let kind = j["execution_class"]
                    .as_str()
                    .unwrap_or("compile")
                    .to_string();
                let prio = j["priority"]
                    .as_i64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "0".into());
                let ram = fmt_bytes(j["memory_bytes"].as_u64().unwrap_or(0));
                let elapsed = j["pending_seconds"]
                    .as_f64()
                    .map(fmt_secs)
                    .unwrap_or_else(|| "-".into());
                let label = j["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        let party = j["party"].as_str().unwrap_or("");
                        let grp = j["group_id"].as_str().unwrap_or("");
                        if party.is_empty() {
                            grp.to_string()
                        } else {
                            format!("{party} ({grp})")
                        }
                    });
                body_rows.push(vec![
                    id,
                    "local".into(),
                    "queued".into(),
                    "local".into(),
                    kind,
                    prio,
                    ram,
                    elapsed,
                    label,
                ]);
            }
        }

        if let Some(claims) = loc["host_memory"]["claims"].as_array() {
            for c in claims {
                let id = short_id(
                    c["id"]
                        .as_str()
                        .or_else(|| c["claim_id"].as_str())
                        .unwrap_or("-"),
                );
                let granted = claim_is_granted(c);
                let state = if granted { "granted" } else { "waiting" }.to_string();
                let purpose = match c["purpose"].as_str() {
                    Some("host_only") | None => "host_ram",
                    Some("gpu_place") => "gpu_ram",
                    Some(other) => other,
                }
                .to_string();
                let prio = c["priority"]
                    .as_i64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "0".into());
                let ram = fmt_bytes(c["memory_bytes"].as_u64().unwrap_or(0));
                let elapsed = c["pending_seconds"]
                    .as_f64()
                    .map(fmt_secs)
                    .unwrap_or_else(|| "-".into());
                let label = c["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| c["party"].as_str().map(str::to_string))
                    .unwrap_or_else(|| "-".into());
                let row = vec![
                    id,
                    "claim".into(),
                    state,
                    "local".into(),
                    purpose,
                    prio,
                    ram,
                    elapsed,
                    label,
                ];
                if granted {
                    running_rows.push(row);
                } else {
                    body_rows.push(row);
                }
            }
        }
    }

    // 2. Remote broker MLIR + exec jobs
    let mut remote_recent: Vec<(f64, Vec<String>)> = Vec::new();
    let collect_remote = |val: Option<&Value>,
                          source: &str,
                          kind: &str,
                          running_rows: &mut Vec<Vec<String>>,
                          body_rows: &mut Vec<Vec<String>>,
                          recent: &mut Vec<(f64, Vec<String>)>| {
        let Some(jobs) = val.and_then(|v| v["jobs"].as_array()) else {
            return;
        };
        for j in jobs {
            let id = short_id(j["job_id"].as_str().unwrap_or("-"));
            let state = j["state"].as_str().unwrap_or("unknown");
            let backend = j["backend"].as_str().unwrap_or("-").to_string();
            let prio = j["priority"]
                .as_i64()
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into());
            let ram = j["cpus"]
                .as_u64()
                .map(|c| format!("{c}c"))
                .unwrap_or_else(|| "-".into());
            let elapsed = if let Some(ms) = j["compile_ms"].as_f64().or_else(|| j["elapsed_ms"].as_f64()) {
                fmt_secs(ms / 1000.0)
            } else if let Some(started) = j["started_at"].as_f64() {
                let end = j["finished_at"].as_f64().unwrap_or(now_secs);
                fmt_secs((end - started).max(0.0))
            } else if let Some(created) = j["created_at"].as_f64() {
                fmt_secs((now_secs - created).max(0.0))
            } else {
                "-".into()
            };
            let label = j["out_path"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(basename_or)
                .or_else(|| {
                    j["label"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .or_else(|| {
                    j["error"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|e| format!("err: {e}"))
                })
                .unwrap_or_else(|| {
                    if let Some(code) = j["exit_code"].as_i64() {
                        format!("exit {code}")
                    } else {
                        "-".into()
                    }
                });
            let row = vec![
                id,
                source.into(),
                state.into(),
                backend,
                kind.into(),
                prio,
                ram,
                elapsed,
                label,
            ];
            match state {
                "running" => running_rows.push(row),
                "queued" => body_rows.push(row),
                _ => {
                    let ts = j["finished_at"]
                        .as_f64()
                        .or_else(|| j["started_at"].as_f64())
                        .or_else(|| j["created_at"].as_f64())
                        .unwrap_or(0.0);
                    recent.push((ts, row));
                }
            }
        }
    };

    collect_remote(
        broker_jobs,
        "remote",
        "mlir",
        &mut running_rows,
        &mut body_rows,
        &mut remote_recent,
    );
    collect_remote(
        broker_exec,
        "remote",
        "exec",
        &mut running_rows,
        &mut body_rows,
        &mut remote_recent,
    );
    remote_recent.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, row) in remote_recent.into_iter().take(MAX_RECENT_REMOTE) {
        body_rows.push(row);
    }

    Some(PluginTabView {
        tab_id: COMPILE_TAB_ID.into(),
        plugin: "compile-queue".into(),
        title: "Compile Queue".into(),
        panel,
        columns,
        running_rows,
        body_rows,
        warnings,
        updated_at: now_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn builds_joint_local_and_remote_compile_tab() {
        let local = json!({
            "running": 1,
            "queued_total": 1,
            "draining": false,
            "resources": {
                "cores": [0, 1, 2, 3],
                "assigned_cores": [0],
                "idle_slots": 3,
                "available_memory_bytes": 48u64 << 30,
                "memory_capacity_bytes": 96u64 << 30,
                "reserved_memory_bytes": 4u64 << 30
            },
            "running_jobs": [
                {
                    "job_id": "compile-alpha-1",
                    "group_id": "grp-1",
                    "party": "engram",
                    "priority": 5,
                    "execution_class": "compile",
                    "memory_bytes": 2u64 << 30,
                    "elapsed_seconds": 12.5,
                    "offloaded": false,
                    "cpu": 0,
                    "label": "cute_gemm_f16"
                }
            ],
            "queued_jobs": [
                {
                    "job_id": "compile-beta-2",
                    "group_id": "grp-1",
                    "party": "engram",
                    "priority": 0,
                    "execution_class": "compile",
                    "memory_bytes": 2u64 << 30,
                    "pending_seconds": 4.2,
                    "label": "cute_attn_bwd"
                }
            ],
            "host_memory": {
                "reserved_bytes": 6u64 << 30,
                "claims": [
                    {
                        "id": "claim-9",
                        "party": "train",
                        "priority": 10,
                        "purpose": "gpu_place",
                        "memory_bytes": 6u64 << 30,
                        "granted": true,
                        "pending_seconds": 0.1,
                        "label": "d384-prep"
                    }
                ]
            }
        });
        let broker_status = json!({
            "async_running": 1,
            "async_queued": 0,
            "exec_running": 0,
            "exec_queued": 1,
            "headroom": {
                "available_gb": 50.0,
                "headroom_gb": 32.0,
                "spillover_allowed": true
            },
            "backends": [
                {
                    "name": "hetzner1",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 1,
                    "max_workers": 20,
                    "remote_loadavg": [3.5, 2.1, 1.8],
                    "remote_mem_avail_gb": 110.4,
                    "avg_compile_secs": 18.2,
                    "completed": 42,
                    "exec_completed": 7,
                    "errors": 0,
                    "exec_errors": 0
                },
                {
                    "name": "hetzner2",
                    "tier": "remote",
                    "healthy": false,
                    "in_flight": 0,
                    "max_workers": 20,
                    "completed": 10,
                    "exec_completed": 0,
                    "errors": 2,
                    "exec_errors": 0
                }
            ]
        });
        let broker_jobs = json!({
            "jobs": [
                {
                    "job_id": "job-rem-1",
                    "backend": "hetzner1",
                    "state": "running",
                    "started_at": 90.0,
                    "out_path": "/tmp/foo/kernel_sm120.so"
                },
                {
                    "job_id": "job-rem-old",
                    "backend": "hetzner1",
                    "state": "done",
                    "finished_at": 80.0,
                    "compile_ms": 14300.0,
                    "out_path": "/tmp/foo/prev.so"
                }
            ]
        });
        let broker_exec = json!({
            "jobs": [
                {
                    "job_id": "exec-rem-2",
                    "backend": "hetzner1",
                    "state": "queued",
                    "cpus": 4,
                    "created_at": 95.0,
                    "label": "ptxas-lower"
                }
            ]
        });

        let tab = build_compile_tab(
            Some(&local),
            Some(&broker_status),
            Some(&broker_jobs),
            Some(&broker_exec),
            100.0,
        )
        .expect("tab built");
        assert_eq!(tab.tab_id, COMPILE_TAB_ID);
        assert_eq!(tab.title, "Compile Queue");
        let panel_text = tab.panel.join("\n");
        assert!(panel_text.contains("local compile-queue: running 1, queued 1"), "{panel_text}");
        assert!(panel_text.contains("COMPILE DEVICE"), "{panel_text}");
        assert!(panel_text.contains("hetzner1") && panel_text.contains("1/20"), "{panel_text}");
        assert!(panel_text.contains("hetzner2") && panel_text.contains("down"), "{panel_text}");
        assert!(tab.warnings.iter().any(|w| w.contains("hetzner2")), "{:?}", tab.warnings);
        // Running rows: local compile + granted claim + running remote MLIR
        assert_eq!(tab.running_rows.len(), 3, "{:?}", tab.running_rows);
        // Body rows: local queued compile + remote queued exec + recent done remote MLIR
        assert_eq!(tab.body_rows.len(), 3, "{:?}", tab.body_rows);

        let frame = crate::status_view::plugin_tab_frame(&tab);
        assert!(frame.header.contains("COMPILE") || frame.header.contains("SOURCE"), "{}", frame.header);
        assert_eq!(frame.running_rows.len(), 3);
        assert_eq!(frame.body_rows.len(), 4); // 3 rows + 1 warning
    }

    #[test]
    fn renders_health_schema_host_memory_claims_as_granted_ram_claims() {
        let local = json!({
            "running": 0,
            "draining": false,
            "resources": {
                "cores": [0, 1, 2, 3],
                "assigned_cores": [],
                "idle_slots": 4,
                "available_memory_bytes": 48u64 << 30,
                "memory_capacity_bytes": 96u64 << 30,
                "reserved_memory_bytes": 2u64 << 30
            },
            "host_memory": {
                "claimed_bytes": 5u64 << 30,
                "granted": 2,
                "pending": 1,
                "claims": [
                    {
                        "claim_id": "abc12345-6789-0000-0000-000000000001",
                        "party": "moe-audit",
                        "priority": -10,
                        "purpose": "host_only",
                        "memory_bytes": 1u64 << 30,
                        "state": "granted",
                        "label": "obj-p3-finalize"
                    },
                    {
                        "claim_id": "def67890-1234-0000-0000-000000000002",
                        "party": "geistattn",
                        "priority": 0,
                        "purpose": "gpu_place",
                        "memory_bytes": 4u64 << 30,
                        "state": "granted",
                        "label": "geist-timing"
                    },
                    {
                        "claim_id": "fed00000-1234-0000-0000-000000000003",
                        "party": "moe-audit",
                        "priority": -10,
                        "purpose": "host_only",
                        "memory_bytes": 2u64 << 30,
                        "state": "pending",
                        "pending_seconds": 3.5,
                        "label": "obj-discover"
                    }
                ]
            }
        });
        let tab = build_compile_tab(Some(&local), None, None, None, 100.0).expect("tab built");
        let panel_text = tab.panel.join("\n");
        assert!(panel_text.contains("claims 2g/1w 5.0G"), "{panel_text}");
        assert_eq!(tab.running_rows.len(), 2, "{:?}", tab.running_rows);
        assert_eq!(tab.body_rows.len(), 1, "{:?}", tab.body_rows);
        assert_eq!(tab.running_rows[0][0], "abc12345-6789-");
        assert_eq!(tab.running_rows[0][2], "granted");
        assert_eq!(tab.running_rows[0][4], "host_ram");
        assert_eq!(tab.running_rows[1][2], "granted");
        assert_eq!(tab.running_rows[1][4], "gpu_ram");
        assert_eq!(tab.body_rows[0][2], "waiting");
        assert_eq!(tab.body_rows[0][4], "host_ram");
    }

    #[test]
    fn returns_none_when_no_compile_services_reachable() {
        assert!(build_compile_tab(None, None, None, None, 100.0).is_none());
    }
}
