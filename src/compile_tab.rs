//! Built-in Compile Queue tab for `gpu-run status --live`.
//!
//! Queries the local `doggy-compile` daemon (over its user-scoped abstract Unix socket), the
//! local `cute-remote-broker` HTTP status server (`127.0.0.1:17420` by default, or
//! `$CUTE_REMOTE_COMPILE_STATUS_URL`), and `/run/nix-active-builds` (or `$NIX_ACTIVE_BUILDS_DIR`),
//! rendering local jobs, host-memory claims, Hetzner/local remote compile devices + jobs, and
//! running/queued Nix builds into a standard `PluginTabView` with per-row hover tooltips.
//!
//! Runs strictly on demand inside `gpu-run status --live`, using 0% CPU when no live viewer is open,
//! and returns `None` if no compile/Nix build data is reachable.

use std::collections::HashSet;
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
use crate::nix_builds::{
    self, ActiveNixBuild, NixBuildKind,
};
use crate::protocol::{now_unix, PluginAlign, PluginTabView, PluginTableColumn, PluginTooltip};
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
    nix_builds_dir: PathBuf,
}

impl CompileTabClient {
    pub fn new() -> Result<Self, String> {
        let state_dir = state_dir_from_env();
        let (broker_addr, broker_explicit) = broker_addr_from_env();
        let nix_builds_dir = nix_builds::active_builds_dir();
        if state_dir.is_none() && broker_addr.is_none() && !nix_builds_dir.exists() {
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
            nix_builds_dir,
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
        let local_nix = nix_builds::read_live_builds(&self.nix_builds_dir, now_unix());
        if self.state_dir.is_none() && probe_broker.is_none() && local_nix.is_empty() {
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
            build_compile_tab_with_nix(
                local.as_ref(),
                status.as_ref(),
                jobs.as_ref(),
                exec.as_ref(),
                &local_nix,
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
    crate::duration_fmt::compact_5(secs)
}

fn fmt_secs_detailed(secs: f64) -> String {
    crate::duration_fmt::detailed(secs)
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

fn non_empty_str(v: &Value) -> Option<&str> {
    v.as_str().map(str::trim).filter(|s| !s.is_empty())
}

fn parse_pid_from_job_id(job_id: &str) -> Option<u32> {
    let tail = job_id
        .strip_prefix("nix-r-")
        .or_else(|| job_id.strip_prefix("nix-l-"))
        .or_else(|| job_id.strip_prefix("nix-"))?;
    let pid: u32 = tail.parse().ok()?;
    (pid > 0).then_some(pid)
}

fn clean_drv_name(raw: &str) -> String {
    let stripped = nix_builds::strip_nix_hashes_in_text(raw.trim());
    stripped
        .strip_suffix(".drv")
        .unwrap_or(&stripped)
        .trim()
        .to_string()
}

fn extract_drv_identity(
    j: &Value,
    matched: Option<&ActiveNixBuild>,
) -> (Option<String>, Option<String>, Option<String>) {
    let mut drv_path = non_empty_str(&j["drv_path"])
        .map(str::to_string)
        .or_else(|| {
            matched
                .map(|b| b.drv_path.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        });
    let mut drv_hash = non_empty_str(&j["drv_hash"])
        .map(str::to_string)
        .or_else(|| {
            matched
                .map(|b| b.drv_hash.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        });
    let mut drv_name = non_empty_str(&j["drv_name"])
        .map(clean_drv_name)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            matched
                .map(|b| clean_drv_name(&b.drv_name))
                .filter(|s| !s.is_empty())
        });

    if let Some(ref dp) = drv_path {
        if let Some((h, n)) = nix_builds::parse_drv_path(dp) {
            if drv_hash.is_none() {
                drv_hash = Some(h);
            }
            if drv_name.is_none() {
                drv_name = Some(n);
            }
        }
    }

    if drv_path.is_none() || drv_hash.is_none() || drv_name.is_none() {
        if let Some(label) = non_empty_str(&j["label"]) {
            if let Some((token, h, n)) = nix_builds::find_drv_in_text(label) {
                if drv_path.is_none() {
                    drv_path = Some(token);
                }
                if drv_hash.is_none() {
                    drv_hash = Some(h);
                }
                if drv_name.is_none() {
                    drv_name = Some(n);
                }
            }
        }
    }

    (drv_path, drv_hash, drv_name)
}

fn format_nix_table_label(
    drv_name: Option<&str>,
    step_label: Option<&str>,
    caller_label: Option<&str>,
    raw_label: Option<&str>,
) -> String {
    let chosen = if let Some(dn) = drv_name.filter(|s| !s.is_empty()) {
        match step_label.filter(|s| !s.is_empty()) {
            Some(sl) if sl != dn && !dn.contains(sl) => format!("{dn} ({sl})"),
            _ => dn.to_string(),
        }
    } else if let Some(rl) = raw_label.filter(|s| !s.is_empty()) {
        rl.to_string()
    } else if let Some(sl) = step_label.filter(|s| !s.is_empty()) {
        sl.to_string()
    } else if let Some(cl) = caller_label.filter(|s| !s.is_empty()) {
        cl.to_string()
    } else {
        "-".to_string()
    };
    let cleaned = nix_builds::strip_nix_hashes_in_text(&chosen);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "-".into()
    } else {
        trimmed.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_nix_tooltip(
    title: String,
    drv_path: Option<&str>,
    drv_hash: Option<&str>,
    backend: &str,
    machine_uri: Option<&str>,
    raw_state: &str,
    phase: Option<&str>,
    caller_label: Option<&str>,
    step_label: Option<&str>,
    system: Option<&str>,
    features: &[String],
    cpus: f64,
    slots: Option<u64>,
    rss_bytes: u64,
    procs: Option<u64>,
    runnable: Option<u64>,
    pid: Option<u32>,
    elapsed: &str,
) -> PluginTooltip {
    let mut lines: Vec<String> = Vec::new();
    if let Some(dp) = drv_path.filter(|s| !s.is_empty()) {
        lines.push(format!("Derivation: {dp}"));
    }
    if let Some(dh) = drv_hash.filter(|s| !s.is_empty()) {
        lines.push(format!("Hash: {dh}"));
    }
    match machine_uri.filter(|s| !s.is_empty()) {
        Some(uri) => lines.push(format!("Builder: {backend} ({uri})")),
        None => lines.push(format!("Builder: {backend}")),
    }
    match phase.filter(|p| !p.is_empty() && *p != raw_state) {
        Some(ph) => lines.push(format!("State: {raw_state} (phase: {ph})")),
        None => lines.push(format!("State: {raw_state}")),
    }
    if let Some(cl) = caller_label.filter(|s| !s.is_empty()) {
        lines.push(format!("Caller: {cl}"));
    }
    if let Some(sl) = step_label.filter(|s| !s.is_empty()) {
        lines.push(format!("Step: {sl}"));
    }
    if system.is_some() || !features.is_empty() {
        let mut sys_line = format!("System: {}", system.unwrap_or("-"));
        if !features.is_empty() {
            sys_line.push_str(&format!(" (features: {})", features.join(", ")));
        }
        lines.push(sys_line);
    }
    let mut res_parts: Vec<String> = Vec::new();
    if cpus > 0.0 {
        res_parts.push(format!("{cpus:.1}c"));
    } else if let Some(s) = slots.filter(|s| *s > 0) {
        res_parts.push(format!("{s}c"));
    }
    if rss_bytes > 0 {
        res_parts.push(format!("RAM {}", fmt_bytes(rss_bytes)));
    }
    if let Some(p) = procs {
        res_parts.push(format!("{p} procs"));
    }
    if let Some(r) = runnable {
        res_parts.push(format!("{r} runnable"));
    }
    if let Some(p) = pid.filter(|p| *p > 0) {
        res_parts.push(format!("pid {p}"));
    }
    if elapsed != "-" && !elapsed.is_empty() {
        res_parts.push(format!("elapsed {elapsed}"));
    }
    if !res_parts.is_empty() {
        lines.push(format!("Resources: {}", res_parts.join(", ")));
    }
    PluginTooltip {
        title: Some(title),
        lines,
        wrap: false,
    }
}

struct NixRowEntry {
    row: Vec<String>,
    tooltip: PluginTooltip,
}

fn backend_for_active_build(b: &ActiveNixBuild) -> String {
    match b.kind {
        NixBuildKind::Remote => b
            .machine_uri
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(nix_builds::backend_from_machine_uri)
            .unwrap_or_else(|| "remote".into()),
        NixBuildKind::Local => "local".into(),
        NixBuildKind::Queued => "-".into(),
    }
}

fn match_local_nix_build(
    j: &Value,
    local_nix_builds: &[ActiveNixBuild],
    matched_indices: &HashSet<usize>,
    want_queued: bool,
) -> Option<usize> {
    let (_, b_hash, b_name) = extract_drv_identity(j, None);
    let b_pid = j["pid"]
        .as_u64()
        .and_then(|p| u32::try_from(p).ok())
        .filter(|p| *p > 0)
        .or_else(|| non_empty_str(&j["job_id"]).and_then(parse_pid_from_job_id));
    let b_backend = non_empty_str(&j["backend"]);

    let kind_ok = |kind: NixBuildKind| -> bool {
        if want_queued {
            kind == NixBuildKind::Queued
        } else {
            matches!(kind, NixBuildKind::Remote | NixBuildKind::Local)
        }
    };

    if let Some(ref h) = b_hash {
        if let Some((idx, _)) = local_nix_builds.iter().enumerate().find(|(idx, b)| {
            !matched_indices.contains(idx) && kind_ok(b.kind) && b.drv_hash == *h
        }) {
            return Some(idx);
        }
    }

    if let Some(pid) = b_pid {
        if let Some((idx, _)) = local_nix_builds.iter().enumerate().find(|(idx, b)| {
            !matched_indices.contains(idx)
                && kind_ok(b.kind)
                && (b.pid == pid || (b.kind == NixBuildKind::Local && b.daemon_pid == pid))
        }) {
            return Some(idx);
        }
    }

    if let Some(ref name) = b_name {
        if let Some((idx, _)) = local_nix_builds.iter().enumerate().find(|(idx, b)| {
            if matched_indices.contains(idx) || !kind_ok(b.kind) || clean_drv_name(&b.drv_name) != *name {
                return false;
            }
            if want_queued {
                true
            } else {
                let lb = backend_for_active_build(b);
                b_backend.is_none_or(|bb| bb == lb)
            }
        }) {
            return Some(idx);
        }
    }

    None
}

fn is_syncing_nix_phase(phase: Option<&str>) -> bool {
    let Some(p) = phase.map(str::trim) else {
        return false;
    };
    p.eq_ignore_ascii_case("connecting")
        || p.eq_ignore_ascii_case("uploading")
        || p.eq_ignore_ascii_case("upload-wait")
        || p.eq_ignore_ascii_case("downloading")
        || p.eq_ignore_ascii_case("syncing")
}

fn is_syncing_nix_job(raw_state: &str, phase: Option<&str>) -> bool {
    raw_state.trim().eq_ignore_ascii_case("syncing") || is_syncing_nix_phase(phase)
}

fn syncing_nix_type(phase: Option<&str>) -> String {
    let Some(p) = phase.map(str::trim) else {
        return "sync".into();
    };
    if p.eq_ignore_ascii_case("uploading") || p.eq_ignore_ascii_case("upload-wait") {
        "upload".into()
    } else if p.eq_ignore_ascii_case("downloading") {
        "download".into()
    } else if p.eq_ignore_ascii_case("connecting") {
        "connect".into()
    } else {
        "sync".into()
    }
}

fn collect_nix_rows(
    broker_status: Option<&Value>,
    local_nix_builds: &[ActiveNixBuild],
    now_secs: f64,
) -> (Vec<NixRowEntry>, Vec<NixRowEntry>, Vec<NixRowEntry>) {
    let mut running_entries: Vec<NixRowEntry> = Vec::new();
    let mut syncing_entries: Vec<NixRowEntry> = Vec::new();
    let mut queued_entries: Vec<NixRowEntry> = Vec::new();
    let mut matched_local: HashSet<usize> = HashSet::new();
    let mut seen_active_hashes: HashSet<String> = HashSet::new();
    let mut seen_queued_hashes: HashSet<String> = HashSet::new();

    // 1. Active & syncing Nix builds from cute-remote-broker (enriched with local /run/nix-active-builds).
    if let Some(nix_jobs) = broker_status.and_then(|st| st["nix_jobs"].as_array()) {
        for j in nix_jobs {
            let matched_idx = match_local_nix_build(j, local_nix_builds, &matched_local, false);
            let matched = matched_idx.map(|idx| {
                matched_local.insert(idx);
                &local_nix_builds[idx]
            });

            let id = short_id(non_empty_str(&j["job_id"]).unwrap_or("-"));
            let raw_state = non_empty_str(&j["state"]).unwrap_or("running");
            let phase = non_empty_str(&j["phase"])
                .or_else(|| matched.and_then(|b| b.phase.as_deref()).filter(|s| !s.is_empty()));
            let syncing = is_syncing_nix_job(raw_state, phase);
            let state_cell = phase.unwrap_or(raw_state).to_string();

            let machine_uri = non_empty_str(&j["machine_uri"])
                .or_else(|| matched.and_then(|b| b.machine_uri.as_deref()).filter(|s| !s.is_empty()));
            let backend = non_empty_str(&j["backend"])
                .map(str::to_string)
                .or_else(|| matched.map(backend_for_active_build))
                .or_else(|| machine_uri.map(nix_builds::backend_from_machine_uri))
                .unwrap_or_else(|| "-".into());

            let cpus = if syncing {
                0.0
            } else {
                j["cpus"].as_f64().unwrap_or(0.0)
            };
            let kind = if syncing {
                syncing_nix_type(phase)
            } else if cpus > 0.0 {
                format!("build({cpus:.1}c)")
            } else {
                "build".to_string()
            };
            let rss = if syncing {
                0
            } else {
                j["rss_bytes"].as_u64().unwrap_or(0)
            };
            let slots = if syncing {
                None
            } else {
                j["slots"].as_u64().filter(|s| *s > 0)
            };
            let ram = if syncing {
                "-".into()
            } else if rss > 0 {
                fmt_bytes(rss)
            } else if let Some(s) = slots {
                format!("{s}c")
            } else {
                "-".into()
            };
            let elapsed_secs = j["elapsed_secs"]
                .as_f64()
                .or_else(|| j["started_at"].as_f64().map(|s| (now_secs - s).max(0.0)))
                .or_else(|| matched.map(|b| (now_secs - b.started_at).max(0.0)));
            let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
            let elapsed_detail = elapsed_secs
                .map(fmt_secs_detailed)
                .unwrap_or_else(|| "-".into());

            let (drv_path, drv_hash, drv_name) = extract_drv_identity(j, matched);
            if let Some(ref h) = drv_hash {
                seen_active_hashes.insert(h.clone());
            }

            let step_label = non_empty_str(&j["step_label"]).map(nix_builds::strip_nix_hashes_in_text);
            let caller_label =
                non_empty_str(&j["caller_label"]).map(nix_builds::strip_nix_hashes_in_text);
            let raw_label = non_empty_str(&j["label"]);

            let label_cell = format_nix_table_label(
                drv_name.as_deref(),
                step_label.as_deref(),
                caller_label.as_deref(),
                raw_label,
            );

            let system = non_empty_str(&j["system"])
                .or_else(|| matched.and_then(|b| b.system.as_deref()).filter(|s| !s.is_empty()));
            let features: Vec<String> = j["features"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .or_else(|| matched.map(|b| b.features.clone()))
                .unwrap_or_default();
            let procs = j["procs"].as_u64();
            let runnable = j["runnable"].as_u64();
            let pid = j["pid"]
                .as_u64()
                .and_then(|p| u32::try_from(p).ok())
                .filter(|p| *p > 0)
                .or_else(|| matched.map(|b| b.pid))
                .or_else(|| non_empty_str(&j["job_id"]).and_then(parse_pid_from_job_id));

            let tip_title = drv_name
                .clone()
                .unwrap_or_else(|| label_cell.clone());
            let tooltip = build_nix_tooltip(
                tip_title,
                drv_path.as_deref(),
                drv_hash.as_deref(),
                &backend,
                machine_uri,
                raw_state,
                phase,
                caller_label.as_deref(),
                step_label.as_deref(),
                system,
                &features,
                cpus,
                slots,
                rss,
                procs,
                runnable,
                pid,
                &elapsed_detail,
            );

            let entry = NixRowEntry {
                row: vec![
                    id,
                    "nix".into(),
                    state_cell,
                    backend,
                    kind,
                    "-".into(),
                    ram,
                    elapsed,
                    label_cell,
                ],
                tooltip,
            };
            if syncing {
                syncing_entries.push(entry);
            } else {
                running_entries.push(entry);
            }
        }
    }

    // 2. Unmatched live Remote/Local Nix builds directly from /run/nix-active-builds.
    for (idx, b) in local_nix_builds.iter().enumerate() {
        if matched_local.contains(&idx)
            || !matches!(b.kind, NixBuildKind::Remote | NixBuildKind::Local)
        {
            continue;
        }
        if !b.drv_hash.is_empty() && seen_active_hashes.contains(&b.drv_hash) {
            continue;
        }
        if !b.drv_hash.is_empty() {
            seen_active_hashes.insert(b.drv_hash.clone());
        }
        let id = match b.kind {
            NixBuildKind::Remote => short_id(&format!("nix-r-{}", b.pid)),
            NixBuildKind::Local => short_id(&format!("nix-l-{}", b.daemon_pid)),
            NixBuildKind::Queued => unreachable!(),
        };
        let backend = backend_for_active_build(b);
        let raw_state = if b.state.trim().is_empty() {
            "running"
        } else {
            b.state.trim()
        };
        let phase = b.phase.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let syncing = is_syncing_nix_job(raw_state, phase);
        let state_cell = phase.unwrap_or(raw_state).to_string();
        let kind = if syncing {
            syncing_nix_type(phase)
        } else {
            "build".into()
        };
        let elapsed_secs = (now_secs - b.started_at).max(0.0);
        let elapsed = fmt_secs(elapsed_secs);
        let elapsed_detail = fmt_secs_detailed(elapsed_secs);
        let clean_name = {
            let n = clean_drv_name(&b.drv_name);
            if n.is_empty() {
                nix_builds::parse_drv_path(&b.drv_path)
                    .map(|(_, parsed)| parsed)
                    .unwrap_or_else(|| clean_drv_name(&b.drv_path))
            } else {
                n
            }
        };
        let label_cell = format_nix_table_label(Some(&clean_name), None, None, None);
        let tooltip = build_nix_tooltip(
            clean_name.clone(),
            (!b.drv_path.is_empty()).then_some(b.drv_path.as_str()),
            (!b.drv_hash.is_empty()).then_some(b.drv_hash.as_str()),
            &backend,
            b.machine_uri.as_deref(),
            raw_state,
            phase,
            None,
            None,
            b.system.as_deref(),
            &b.features,
            0.0,
            None,
            0,
            None,
            None,
            Some(b.pid),
            &elapsed_detail,
        );
        let entry = NixRowEntry {
            row: vec![
                id,
                "nix".into(),
                state_cell,
                backend,
                kind,
                "-".into(),
                "-".into(),
                elapsed,
                label_cell,
            ],
            tooltip,
        };
        if syncing {
            syncing_entries.push(entry);
        } else {
            running_entries.push(entry);
        }
    }

    // 3. Queued Nix builds from cute-remote-broker (`nix_queued_jobs`).
    if let Some(nix_queued) = broker_status.and_then(|st| st["nix_queued_jobs"].as_array()) {
        for j in nix_queued {
            let matched_idx = match_local_nix_build(j, local_nix_builds, &matched_local, true);
            let matched = matched_idx.map(|idx| {
                matched_local.insert(idx);
                &local_nix_builds[idx]
            });

            let (drv_path, drv_hash, drv_name) = extract_drv_identity(j, matched);
            if let Some(ref h) = drv_hash {
                if seen_active_hashes.contains(h) || seen_queued_hashes.contains(h) {
                    continue;
                }
                seen_queued_hashes.insert(h.clone());
            }

            let id = short_id(
                non_empty_str(&j["job_id"]).unwrap_or_else(|| {
                    matched
                        .map(|_| "nix-q")
                        .unwrap_or("nix-q")
                }),
            );
            let id = if id == "nix-q" {
                if let Some(ref h) = drv_hash {
                    short_id(&format!("nix-q-{}", &h[..h.len().min(8)]))
                } else {
                    id
                }
            } else {
                id
            };

            let raw_state = non_empty_str(&j["state"]).unwrap_or("queued");
            let phase = non_empty_str(&j["phase"])
                .or_else(|| matched.and_then(|b| b.phase.as_deref()).filter(|s| !s.is_empty()));
            let state_cell = phase.unwrap_or(raw_state).to_string();
            let backend = non_empty_str(&j["backend"])
                .unwrap_or("-")
                .to_string();
            let elapsed_secs = j["elapsed_secs"]
                .as_f64()
                .or_else(|| j["started_at"].as_f64().map(|s| (now_secs - s).max(0.0)))
                .or_else(|| matched.map(|b| (now_secs - b.started_at).max(0.0)));
            let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
            let elapsed_detail = elapsed_secs
                .map(fmt_secs_detailed)
                .unwrap_or_else(|| "-".into());

            let step_label = non_empty_str(&j["step_label"]).map(nix_builds::strip_nix_hashes_in_text);
            let caller_label =
                non_empty_str(&j["caller_label"]).map(nix_builds::strip_nix_hashes_in_text);
            let raw_label = non_empty_str(&j["label"]);

            let label_cell = format_nix_table_label(
                drv_name.as_deref(),
                step_label.as_deref(),
                caller_label.as_deref(),
                raw_label,
            );

            let system = non_empty_str(&j["system"])
                .or_else(|| matched.and_then(|b| b.system.as_deref()).filter(|s| !s.is_empty()));
            let features: Vec<String> = j["features"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .or_else(|| matched.map(|b| b.features.clone()))
                .unwrap_or_default();
            let pid = j["pid"]
                .as_u64()
                .and_then(|p| u32::try_from(p).ok())
                .filter(|p| *p > 0)
                .or_else(|| matched.map(|b| b.pid));

            let tip_title = drv_name
                .clone()
                .unwrap_or_else(|| label_cell.clone());
            let tooltip = build_nix_tooltip(
                tip_title,
                drv_path.as_deref(),
                drv_hash.as_deref(),
                &backend,
                None,
                raw_state,
                phase,
                caller_label.as_deref(),
                step_label.as_deref(),
                system,
                &features,
                0.0,
                None,
                0,
                None,
                None,
                pid,
                &elapsed_detail,
            );

            queued_entries.push(NixRowEntry {
                row: vec![
                    id,
                    "nix".into(),
                    state_cell,
                    backend,
                    "build".into(),
                    "-".into(),
                    "-".into(),
                    elapsed,
                    label_cell,
                ],
                tooltip,
            });
        }
    }

    // 4. Unmatched live Queued Nix builds from /run/nix-active-builds.
    for (idx, b) in local_nix_builds.iter().enumerate() {
        if matched_local.contains(&idx) || b.kind != NixBuildKind::Queued {
            continue;
        }
        if !b.drv_hash.is_empty()
            && (seen_active_hashes.contains(&b.drv_hash)
                || seen_queued_hashes.contains(&b.drv_hash))
        {
            continue;
        }
        if !b.drv_hash.is_empty() {
            seen_queued_hashes.insert(b.drv_hash.clone());
        }
        let id = if !b.drv_hash.is_empty() {
            short_id(&format!("nix-q-{}", &b.drv_hash[..b.drv_hash.len().min(8)]))
        } else {
            short_id(&format!("nix-q-{}", b.daemon_pid))
        };
        let raw_state = if b.state.trim().is_empty() {
            "queued"
        } else {
            b.state.trim()
        };
        let phase = b.phase.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let state_cell = phase.unwrap_or(raw_state).to_string();
        let elapsed_secs = (now_secs - b.started_at).max(0.0);
        let elapsed = fmt_secs(elapsed_secs);
        let elapsed_detail = fmt_secs_detailed(elapsed_secs);
        let clean_name = {
            let n = clean_drv_name(&b.drv_name);
            if n.is_empty() {
                nix_builds::parse_drv_path(&b.drv_path)
                    .map(|(_, parsed)| parsed)
                    .unwrap_or_else(|| clean_drv_name(&b.drv_path))
            } else {
                n
            }
        };
        let label_cell = format_nix_table_label(Some(&clean_name), None, None, None);
        let tooltip = build_nix_tooltip(
            clean_name.clone(),
            (!b.drv_path.is_empty()).then_some(b.drv_path.as_str()),
            (!b.drv_hash.is_empty()).then_some(b.drv_hash.as_str()),
            "-",
            None,
            raw_state,
            phase,
            None,
            None,
            b.system.as_deref(),
            &b.features,
            0.0,
            None,
            0,
            None,
            None,
            Some(b.pid),
            &elapsed_detail,
        );
        queued_entries.push(NixRowEntry {
            row: vec![
                id,
                "nix".into(),
                state_cell,
                "-".into(),
                "build".into(),
                "-".into(),
                "-".into(),
                elapsed,
                label_cell,
            ],
            tooltip,
        });
    }

    (running_entries, syncing_entries, queued_entries)
}

/// Pure projection from `doggy-compile` + `cute-remote-broker` JSON into a `PluginTabView`.
pub fn build_compile_tab(
    local: Option<&Value>,
    broker_status: Option<&Value>,
    broker_jobs: Option<&Value>,
    broker_exec: Option<&Value>,
    now_secs: f64,
) -> Option<PluginTabView> {
    build_compile_tab_with_nix(local, broker_status, broker_jobs, broker_exec, &[], now_secs)
}

/// Pure projection from `doggy-compile`, `cute-remote-broker`, and `/run/nix-active-builds`
/// records into a `PluginTabView` with per-row hover tooltips.
pub fn build_compile_tab_with_nix(
    local: Option<&Value>,
    broker_status: Option<&Value>,
    broker_jobs: Option<&Value>,
    broker_exec: Option<&Value>,
    local_nix_builds: &[ActiveNixBuild],
    now_secs: f64,
) -> Option<PluginTabView> {
    if local.is_none() && broker_status.is_none() && local_nix_builds.is_empty() {
        return None;
    }

    let (nix_running_entries, nix_syncing_entries, nix_queued_entries) =
        collect_nix_rows(broker_status, local_nix_builds, now_secs);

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
        let granted_claims = claims.iter().filter(|c| claim_is_granted(c)).count();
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
        let has_nix_jobs = st.get("nix_jobs").and_then(Value::as_array).is_some();
        let nix_sync = st["nix_syncing"]
            .as_u64()
            .unwrap_or(0)
            .max(nix_syncing_entries.len() as u64);
        let nix_run = if st.get("nix_syncing").is_some() || !has_nix_jobs {
            st["nix_running"]
                .as_u64()
                .unwrap_or(0)
                .max(nix_running_entries.len() as u64)
        } else {
            nix_running_entries.len() as u64
        };
        let nix_queued = st["nix_queued"]
            .as_u64()
            .unwrap_or(0)
            .max(nix_queued_entries.len() as u64);
        let nix_cores = st["nix_cpu_cores"].as_f64().unwrap_or(0.0);
        let nix_part = if nix_run > 0 || nix_sync > 0 || nix_queued > 0 {
            if nix_sync > 0 {
                format!(", nix {nix_run} run / {nix_sync} upload / {nix_queued} queued ({nix_cores:.1}c)")
            } else {
                format!(", nix {nix_run} run / {nix_queued} queued ({nix_cores:.1}c)")
            }
        } else {
            String::new()
        };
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
            "remote-compile-broker: mlir {mlir_run} run / {mlir_q} queued, exec {exec_run} run / {exec_q} queued{nix_part}{mem_part}"
        ));

        if let Some(backends) = st["backends"].as_array() {
            if !backends.is_empty() {
                let mut tbl = Table::new(&[
                    ("COMPILE DEVICE", Align::Left),
                    ("TIER", Align::Left),
                    ("STATE", Align::Left),
                    ("WORKERS", Align::Right),
                    ("NIX / EXT", Align::Right),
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
                    let ext_occ = b["external_occupied_slots"].as_u64().unwrap_or(0);
                    let max_w = b["max_workers"].as_u64().unwrap_or(0);
                    let workers = if ext_occ > 0 {
                        format!("{in_flight}+{ext_occ}/{max_w}")
                    } else {
                        format!("{in_flight}/{max_w}")
                    };
                    let nix_n = b["nix_running"].as_u64().unwrap_or(0);
                    let nix_s = b["nix_syncing"].as_u64().unwrap_or(0);
                    let nix_c = b["nix_cpu_cores"].as_f64().unwrap_or(0.0);
                    let nix_occ = b["nix_occupied_slots"].as_u64().unwrap_or(0);
                    let ext_c = b["external_cpu_cores"].as_f64().unwrap_or(0.0);
                    let mut nix_ext = if nix_n > 0 && ext_occ > nix_occ && ext_c > nix_c + 0.5 {
                        format!("{nix_n} ({nix_c:.1}c) +ext")
                    } else if nix_n > 0 {
                        format!("{nix_n} ({nix_c:.1}c)")
                    } else if ext_occ > 0 {
                        format!("ext {ext_c:.1}c")
                    } else {
                        String::new()
                    };
                    if nix_s > 0 {
                        if nix_ext.is_empty() {
                            nix_ext = format!("{nix_s}up");
                        } else {
                            nix_ext.push_str(&format!(" +{nix_s}up"));
                        }
                    }
                    if nix_ext.is_empty() {
                        nix_ext = "-".into();
                    }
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
                        .map(fmt_secs)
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
                        Some(nix_ext),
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
    } else if !nix_running_entries.is_empty()
        || !nix_syncing_entries.is_empty()
        || !nix_queued_entries.is_empty()
    {
        let upload_part = if !nix_syncing_entries.is_empty() {
            format!(" / {} upload", nix_syncing_entries.len())
        } else {
            String::new()
        };
        panel.push(format!(
            "nix-active-builds: nix {} run{upload_part} / {} queued (0.0c)",
            nix_running_entries.len(),
            nix_queued_entries.len(),
        ));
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
    let mut running_tooltips: Vec<Option<PluginTooltip>> = Vec::new();
    let mut body_rows: Vec<Vec<String>> = Vec::new();
    let mut body_tooltips: Vec<Option<PluginTooltip>> = Vec::new();

    // Syncing Nix transfers (uploading / downloading / connecting) sit right below the running
    // divider, before queued rows, without inflating active CPU builds.
    for entry in nix_syncing_entries {
        body_rows.push(entry.row);
        body_tooltips.push(Some(entry.tooltip));
    }

    // 1. Local doggy-compile jobs & host memory claims
    if let Some(loc) = local {
        if let Some(rjobs) = loc["running_jobs"].as_array() {
            for j in rjobs {
                let full_id = j["job_id"].as_str().unwrap_or("-");
                let id = short_id(full_id);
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
                let elapsed_secs = j["elapsed_seconds"].as_f64();
                let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
                let elapsed_detail = elapsed_secs
                    .map(fmt_secs_detailed)
                    .unwrap_or_else(|| "-".into());
                let party = j["party"].as_str().unwrap_or("");
                let grp = j["group_id"].as_str().unwrap_or("");
                let label = j["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        if party.is_empty() {
                            grp.to_string()
                        } else {
                            format!("{party} ({grp})")
                        }
                    });
                let mut tip_lines = vec![
                    format!("Job ID: {full_id}"),
                    format!("State: {state}"),
                    format!("Backend: {device}"),
                    format!("Type: {kind} (priority {prio})"),
                ];
                if !party.is_empty() {
                    tip_lines.push(format!("Party: {party}"));
                }
                if !grp.is_empty() {
                    tip_lines.push(format!("Group: {grp}"));
                }
                tip_lines.push(format!("RAM: {ram}, elapsed {elapsed_detail}"));
                if let Some(lbl) = non_empty_str(&j["label"]) {
                    tip_lines.push(format!("Label: {lbl}"));
                }
                let tip = PluginTooltip {
                    title: Some(if label.is_empty() { full_id.to_string() } else { label.clone() }),
                    lines: tip_lines,
                    wrap: false,
                };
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
                running_tooltips.push(Some(tip));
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
                let state = if run > 0 {
                    format!("running({run})")
                } else {
                    "queued".into()
                };
                let tip = PluginTooltip {
                    title: Some(grp.to_string()),
                    lines: vec![
                        format!("Group: {grp}"),
                        format!("Party: {party}"),
                        format!("State: {state}"),
                        format!("Priority: {prio}, limit {limit}"),
                    ],
                    wrap: false,
                };
                let row = vec![
                    short_id(grp),
                    "local".into(),
                    state,
                    "local".into(),
                    "group".into(),
                    prio,
                    "-".into(),
                    "-".into(),
                    format!("{party} (limit {limit})"),
                ];
                if run > 0 {
                    running_rows.push(row);
                    running_tooltips.push(Some(tip));
                } else {
                    body_rows.push(row);
                    body_tooltips.push(Some(tip));
                }
            }
        }

        if let Some(qjobs) = loc["queued_jobs"].as_array() {
            for j in qjobs {
                let full_id = j["job_id"].as_str().unwrap_or("-");
                let id = short_id(full_id);
                let kind = j["execution_class"]
                    .as_str()
                    .unwrap_or("compile")
                    .to_string();
                let prio = j["priority"]
                    .as_i64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "0".into());
                let ram = fmt_bytes(j["memory_bytes"].as_u64().unwrap_or(0));
                let elapsed_secs = j["pending_seconds"].as_f64();
                let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
                let elapsed_detail = elapsed_secs
                    .map(fmt_secs_detailed)
                    .unwrap_or_else(|| "-".into());
                let party = j["party"].as_str().unwrap_or("");
                let grp = j["group_id"].as_str().unwrap_or("");
                let label = j["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        if party.is_empty() {
                            grp.to_string()
                        } else {
                            format!("{party} ({grp})")
                        }
                    });
                let mut tip_lines = vec![
                    format!("Job ID: {full_id}"),
                    "State: queued".into(),
                    "Backend: local".into(),
                    format!("Type: {kind} (priority {prio})"),
                ];
                if !party.is_empty() {
                    tip_lines.push(format!("Party: {party}"));
                }
                if !grp.is_empty() {
                    tip_lines.push(format!("Group: {grp}"));
                }
                tip_lines.push(format!("RAM: {ram}, elapsed {elapsed_detail}"));
                if let Some(lbl) = non_empty_str(&j["label"]) {
                    tip_lines.push(format!("Label: {lbl}"));
                }
                let tip = PluginTooltip {
                    title: Some(if label.is_empty() { full_id.to_string() } else { label.clone() }),
                    lines: tip_lines,
                    wrap: false,
                };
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
                body_tooltips.push(Some(tip));
            }
        }

        if let Some(claims) = loc["host_memory"]["claims"].as_array() {
            for c in claims {
                let full_id = c["id"]
                    .as_str()
                    .or_else(|| c["claim_id"].as_str())
                    .unwrap_or("-");
                let id = short_id(full_id);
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
                let elapsed_secs = c["pending_seconds"].as_f64();
                let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
                let elapsed_detail = elapsed_secs
                    .map(fmt_secs_detailed)
                    .unwrap_or_else(|| "-".into());
                let party = c["party"].as_str().unwrap_or("");
                let label = c["label"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| c["party"].as_str().map(str::to_string))
                    .unwrap_or_else(|| "-".into());
                let mut tip_lines = vec![
                    format!("Claim ID: {full_id}"),
                    format!("State: {state}"),
                    format!("Backend: local ({purpose})"),
                    format!("Priority: {prio}"),
                ];
                if !party.is_empty() {
                    tip_lines.push(format!("Party: {party}"));
                }
                tip_lines.push(format!("RAM: {ram}, elapsed {elapsed_detail}"));
                if let Some(lbl) = non_empty_str(&c["label"]) {
                    tip_lines.push(format!("Label: {lbl}"));
                }
                let tip = PluginTooltip {
                    title: Some(if label == "-" { full_id.to_string() } else { label.clone() }),
                    lines: tip_lines,
                    wrap: false,
                };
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
                    running_tooltips.push(Some(tip));
                } else {
                    body_rows.push(row);
                    body_tooltips.push(Some(tip));
                }
            }
        }
    }

    // 2. Remote broker MLIR + exec jobs
    let mut remote_recent: Vec<(f64, Vec<String>, PluginTooltip)> = Vec::new();
    let collect_remote = |val: Option<&Value>,
                          source: &str,
                          kind: &str,
                          running_rows: &mut Vec<Vec<String>>,
                          running_tooltips: &mut Vec<Option<PluginTooltip>>,
                          body_rows: &mut Vec<Vec<String>>,
                          body_tooltips: &mut Vec<Option<PluginTooltip>>,
                          recent: &mut Vec<(f64, Vec<String>, PluginTooltip)>| {
        let Some(jobs) = val.and_then(|v| v["jobs"].as_array()) else {
            return;
        };
        for j in jobs {
            let full_id = j["job_id"].as_str().unwrap_or("-");
            let id = short_id(full_id);
            let state = j["state"].as_str().unwrap_or("unknown");
            let backend = j["backend"].as_str().unwrap_or("-").to_string();
            let prio = j["priority"]
                .as_i64()
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into());
            let cpus = j["cpus"].as_u64();
            let ram = cpus
                .map(|c| format!("{c}c"))
                .unwrap_or_else(|| "-".into());
            let elapsed_secs = if let Some(ms) =
                j["compile_ms"].as_f64().or_else(|| j["elapsed_ms"].as_f64())
            {
                Some(ms / 1000.0)
            } else if let Some(started) = j["started_at"].as_f64() {
                let end = j["finished_at"].as_f64().unwrap_or(now_secs);
                Some((end - started).max(0.0))
            } else if let Some(created) = j["created_at"].as_f64() {
                Some((now_secs - created).max(0.0))
            } else {
                None
            };
            let elapsed = elapsed_secs.map(fmt_secs).unwrap_or_else(|| "-".into());
            let elapsed_detail = elapsed_secs
                .map(fmt_secs_detailed)
                .unwrap_or_else(|| "-".into());
            let out_path = non_empty_str(&j["out_path"]);
            let raw_label = non_empty_str(&j["label"]);
            let err_msg = non_empty_str(&j["error"]);
            let exit_code = j["exit_code"].as_i64();
            let label = out_path
                .map(basename_or)
                .or_else(|| raw_label.map(str::to_string))
                .or_else(|| err_msg.map(|e| format!("err: {e}")))
                .unwrap_or_else(|| {
                    if let Some(code) = exit_code {
                        format!("exit {code}")
                    } else {
                        "-".into()
                    }
                });

            let mut tip_lines = vec![
                format!("Job ID: {full_id}"),
                format!("State: {state} ({kind})"),
                format!("Backend: {backend}"),
            ];
            if prio != "-" {
                tip_lines.push(format!("Priority: {prio}"));
            }
            tip_lines.push(format!("RAM: {ram}, elapsed {elapsed_detail}"));
            if let Some(op) = out_path {
                tip_lines.push(format!("Output: {op}"));
            }
            if let Some(rl) = raw_label {
                tip_lines.push(format!("Label: {rl}"));
            }
            if let Some(e) = err_msg {
                tip_lines.push(format!("Error: {e}"));
            }
            if let Some(code) = exit_code {
                tip_lines.push(format!("Exit code: {code}"));
            }
            let tip = PluginTooltip {
                title: Some(if label == "-" { full_id.to_string() } else { label.clone() }),
                lines: tip_lines,
                wrap: false,
            };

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
                "running" => {
                    running_rows.push(row);
                    running_tooltips.push(Some(tip));
                }
                "queued" => {
                    body_rows.push(row);
                    body_tooltips.push(Some(tip));
                }
                _ => {
                    let ts = j["finished_at"]
                        .as_f64()
                        .or_else(|| j["started_at"].as_f64())
                        .or_else(|| j["created_at"].as_f64())
                        .unwrap_or(0.0);
                    recent.push((ts, row, tip));
                }
            }
        }
    };

    collect_remote(
        broker_jobs,
        "remote",
        "mlir",
        &mut running_rows,
        &mut running_tooltips,
        &mut body_rows,
        &mut body_tooltips,
        &mut remote_recent,
    );
    collect_remote(
        broker_exec,
        "remote",
        "exec",
        &mut running_rows,
        &mut running_tooltips,
        &mut body_rows,
        &mut body_tooltips,
        &mut remote_recent,
    );

    // 3. Running Nix builds (pinned in running_rows) & Queued Nix builds (in body_rows before recent history)
    for entry in nix_running_entries {
        running_rows.push(entry.row);
        running_tooltips.push(Some(entry.tooltip));
    }
    for entry in nix_queued_entries {
        body_rows.push(entry.row);
        body_tooltips.push(Some(entry.tooltip));
    }

    remote_recent.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, row, tip) in remote_recent.into_iter().take(MAX_RECENT_REMOTE) {
        body_rows.push(row);
        body_tooltips.push(Some(tip));
    }

    Some(PluginTabView {
        tab_id: COMPILE_TAB_ID.into(),
        plugin: "compile-queue".into(),
        title: "Compile Queue".into(),
        panel,
        columns,
        running_rows,
        body_rows,
        running_tooltips,
        body_tooltips,
        warnings,
        updated_at: now_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::{LiveLayout, Window};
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
        assert_eq!(tab.running_tooltips.len(), 3);
        // Body rows: local queued compile + remote queued exec + recent done remote MLIR
        assert_eq!(tab.body_rows.len(), 3, "{:?}", tab.body_rows);
        assert_eq!(tab.body_tooltips.len(), 3);

        // Non-Nix rows expose full untruncated IDs/paths in tooltips.
        let local_tip = tab.running_tooltips[0].as_ref().unwrap().lines.join("\n");
        assert!(local_tip.contains("compile-alpha-1") && local_tip.contains("engram"), "{local_tip}");
        let claim_tip = tab.running_tooltips[1].as_ref().unwrap().lines.join("\n");
        assert!(claim_tip.contains("claim-9") && claim_tip.contains("d384-prep"), "{claim_tip}");
        let mlir_tip = tab.running_tooltips[2].as_ref().unwrap().lines.join("\n");
        assert!(mlir_tip.contains("/tmp/foo/kernel_sm120.so"), "{mlir_tip}");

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
    fn renders_remote_nix_jobs_and_external_cpu_occupancy() {
        let broker_status = json!({
            "async_running": 0,
            "async_queued": 0,
            "exec_running": 0,
            "exec_queued": 0,
            "nix_running": 2,
            "nix_cpu_cores": 12.1,
            "backends": [
                {
                    "name": "hetzner3",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 1,
                    "external_occupied_slots": 11,
                    "nix_occupied_slots": 11,
                    "max_workers": 12,
                    "nix_running": 1,
                    "nix_cpu_cores": 11.1,
                    "external_cpu_cores": 11.1,
                    "remote_loadavg": [21.6, 19.9, 16.4],
                    "remote_mem_avail_gb": 107.3,
                    "avg_compile_secs": 86.2,
                    "completed": 1066,
                    "exec_completed": 137,
                    "errors": 0,
                    "exec_errors": 0
                },
                {
                    "name": "matthias-spider",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 0,
                    "external_occupied_slots": 8,
                    "nix_occupied_slots": 1,
                    "max_workers": 24,
                    "nix_running": 1,
                    "nix_cpu_cores": 1.0,
                    "external_cpu_cores": 16.0,
                    "remote_loadavg": [18.0, 17.5, 16.0],
                    "remote_mem_avail_gb": 50.9,
                    "avg_compile_secs": 59.2,
                    "completed": 1994,
                    "exec_completed": 1454,
                    "errors": 0,
                    "exec_errors": 0
                }
            ],
            "nix_jobs": [
                {
                    "job_id": "nix-2335918",
                    "backend": "hetzner3",
                    "state": "running",
                    "cpus": 11.1,
                    "slots": 11,
                    "rss_bytes": 536870912u64,
                    "elapsed_secs": 1091.2,
                    "label": "make -j12 (winedbg/gdbproxy.o) [shared-vulkan-base]"
                },
                {
                    "job_id": "nix-r-3439172",
                    "backend": "matthias-spider",
                    "state": "syncing",
                    "cpus": 1.0,
                    "slots": 1,
                    "rss_bytes": 0u64,
                    "elapsed_secs": 12.4,
                    "label": "sirati-nixos#t3code-macos"
                }
            ]
        });

        let tab = build_compile_tab(None, Some(&broker_status), None, None, 200.0)
            .expect("tab built");
        let panel_text = tab.panel.join("\n");
        assert!(panel_text.contains("nix 1 run / 1 upload / 0 queued (12.1c)"), "{panel_text}");
        assert!(panel_text.contains("1+11/12"), "{panel_text}");
        assert!(panel_text.contains("1 (11.1c)"), "{panel_text}");
        assert!(panel_text.contains("0+8/24"), "{panel_text}");
        assert!(panel_text.contains("1 (1.0c) +ext"), "{panel_text}");
        assert_eq!(tab.running_rows.len(), 1, "{:?}", tab.running_rows);
        assert_eq!(tab.running_rows[0][0], "nix-2335918");
        assert_eq!(tab.running_rows[0][1], "nix");
        assert_eq!(tab.running_rows[0][2], "running");
        assert_eq!(tab.running_rows[0][3], "hetzner3");
        assert_eq!(tab.running_rows[0][4], "build(11.1c)");
        assert_eq!(tab.running_rows[0][6], "512M");
        assert_eq!(tab.body_rows.len(), 1, "{:?}", tab.body_rows);
        assert_eq!(tab.body_rows[0][0], "nix-r-3439172");
        assert_eq!(tab.body_rows[0][2], "syncing");
        assert_eq!(tab.body_rows[0][3], "matthias-spider");
        assert_eq!(tab.body_rows[0][4], "sync");
        assert_eq!(tab.body_rows[0][6], "-");
        assert_eq!(tab.body_rows[0][8], "sirati-nixos#t3code-macos");
    }

    #[test]
    fn hides_nix_hashes_in_table_shows_queued_builds_and_exposes_full_hash_in_hover_tooltips() {
        let h_run = "p9ca193bmnrag1rn6n0y5lkcb7xf4r99";
        let h_local_only = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let h_queued_broker = "0123456789abcdfghijklmnpqrsvwxyz";
        let h_queued_local = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let drv_run = format!("/nix/store/{h_run}-rust_gpu-arbiter-0.1.0.drv");
        let drv_local_only = format!("/nix/store/{h_local_only}-clippy-gpu-arbiter.drv");
        let drv_q_broker = format!("/nix/store/{h_queued_broker}-rust_tokio-1.55.0.drv");
        let drv_q_local = format!("/nix/store/{h_queued_local}-rust_ratatui-0.30.2.drv");

        let broker_status = json!({
            "async_running": 0,
            "async_queued": 0,
            "exec_running": 0,
            "exec_queued": 0,
            "nix_running": 1,
            "nix_queued": 1,
            "nix_cpu_cores": 8.5,
            "nix_jobs": [
                {
                    "job_id": "nix-4401",
                    "backend": "hetzner3",
                    "state": "running",
                    "phase": "building",
                    "cpus": 8.5,
                    "slots": 8,
                    "rss_bytes": 2u64 << 30,
                    "procs": 14,
                    "runnable": 6,
                    "pid": 4401,
                    "elapsed_secs": 42.3,
                    "drv_path": drv_run,
                    "drv_hash": h_run,
                    "drv_name": "rust_gpu-arbiter-0.1.0",
                    "step_label": "rustc: clap_builder",
                    "caller_label": "nix-unit-ctl test gpu-arbiter",
                    "machine_uri": "ssh-ng://sirati@hetzner3",
                    "system": "x86_64-linux",
                    "features": ["big-parallel"]
                }
            ],
            "nix_queued_jobs": [
                {
                    "job_id": "nix-q-tok",
                    "state": "queued",
                    "phase": "queued",
                    "elapsed_secs": 9.1,
                    "drv_path": drv_q_broker,
                    "drv_hash": h_queued_broker,
                    "drv_name": "rust_tokio-1.55.0",
                    "system": "x86_64-linux",
                    "label": drv_q_broker
                }
            ]
        });

        let local_nix = vec![
            // Duplicate of broker's running build (must not duplicate row!).
            ActiveNixBuild {
                kind: NixBuildKind::Remote,
                pid: 4401,
                daemon_pid: 9001,
                client_pid: Some(9000),
                drv_path: drv_run.clone(),
                drv_hash: h_run.into(),
                drv_name: "rust_gpu-arbiter-0.1.0".into(),
                machine_uri: Some("ssh-ng://sirati@hetzner3".into()),
                sandbox_path: None,
                system: Some("x86_64-linux".into()),
                features: vec!["big-parallel".into()],
                state: "running".into(),
                phase: Some("building".into()),
                started_at: 150.0,
                updated_at: 199.0,
            },
            // Extra live remote build not yet matched by broker (must appear!).
            ActiveNixBuild {
                kind: NixBuildKind::Remote,
                pid: 4402,
                daemon_pid: 9002,
                client_pid: None,
                drv_path: drv_local_only.clone(),
                drv_hash: h_local_only.into(),
                drv_name: "clippy-gpu-arbiter".into(),
                machine_uri: Some("ssh-ng://sirati@hetzner2".into()),
                sandbox_path: None,
                system: Some("x86_64-linux".into()),
                features: Vec::new(),
                state: "running".into(),
                phase: Some("uploading".into()),
                started_at: 190.0,
                updated_at: 199.0,
            },
            // Extra queued build directly from /run/nix-active-builds.
            ActiveNixBuild {
                kind: NixBuildKind::Queued,
                pid: 4403,
                daemon_pid: 9003,
                client_pid: None,
                drv_path: drv_q_local.clone(),
                drv_hash: h_queued_local.into(),
                drv_name: "rust_ratatui-0.30.2".into(),
                machine_uri: None,
                sandbox_path: None,
                system: Some("x86_64-linux".into()),
                features: vec!["kvm".into()],
                state: "queued".into(),
                phase: Some("queued".into()),
                started_at: 195.0,
                updated_at: 199.0,
            },
        ];

        let tab = build_compile_tab_with_nix(
            None,
            Some(&broker_status),
            None,
            None,
            &local_nix,
            200.0,
        )
        .expect("tab built");

        let panel_text = tab.panel.join("\n");
        assert!(panel_text.contains("nix 1 run / 1 upload / 2 queued (8.5c)"), "{panel_text}");

        assert_eq!(tab.running_rows.len(), 1, "{:?}", tab.running_rows);
        assert_eq!(tab.body_rows.len(), 3, "{:?}", tab.body_rows);
        assert_eq!(tab.running_tooltips.len(), 1);
        assert_eq!(tab.body_tooltips.len(), 3);

        // Table rows MUST NEVER contain any 32-char Nix derivation hash or `/nix/store/`.
        let frame = crate::status_view::plugin_tab_frame(&tab);
        for row in frame.running_rows.iter().chain(&frame.body_rows) {
            for hash in [h_run, h_local_only, h_queued_broker, h_queued_local] {
                assert!(!row.contains(hash), "row leaked 32-char Nix hash {hash}: {row}");
            }
            assert!(!row.contains("/nix/store/"), "row leaked /nix/store/: {row}");
            assert!(!row.contains(".drv"), "row leaked .drv suffix: {row}");
        }

        // Clean hashless derivation names + non-redundant step label + live phase.
        assert_eq!(tab.running_rows[0][2], "building");
        assert_eq!(tab.running_rows[0][8], "rust_gpu-arbiter-0.1.0 (rustc: clap_builder)");
        assert_eq!(tab.body_rows[0][2], "uploading");
        assert_eq!(tab.body_rows[0][3], "hetzner2");
        assert_eq!(tab.body_rows[0][4], "upload");
        assert_eq!(tab.body_rows[0][6], "-");
        assert_eq!(tab.body_rows[0][8], "clippy-gpu-arbiter");
        assert_eq!(tab.body_rows[1][2], "queued");
        assert_eq!(tab.body_rows[1][8], "rust_tokio-1.55.0");
        assert_eq!(tab.body_rows[2][2], "queued");
        assert_eq!(tab.body_rows[2][8], "rust_ratatui-0.30.2");

        // Hovering pinned running rows and scrolled body rows resolves full derivation + 32-char hash tooltips.
        let rows = 24;
        let tab_bar_rows = 1;
        let layout = LiveLayout::compute_with_tabs(&frame, rows, tab_bar_rows);
        assert!(layout.pin_running);
        let table_start = layout.header_y + layout.header_rows;

        let run0_tip = crate::status_view::plugin_tab_hover_tooltip(
            &tab,
            &frame,
            Window::default(),
            rows,
            tab_bar_rows,
            10,
            table_start as u16,
        )
        .expect("hover on pinned running row 0");
        assert_eq!(run0_tip.title.as_deref(), Some("rust_gpu-arbiter-0.1.0"));
        let run0_text = run0_tip.lines.join("\n");
        assert!(run0_text.contains(&format!("Derivation: {drv_run}")), "{run0_text}");
        assert!(run0_text.contains(&format!("Hash: {h_run}")), "{run0_text}");
        assert!(run0_text.contains("Builder: hetzner3 (ssh-ng://sirati@hetzner3)"), "{run0_text}");
        assert!(run0_text.contains("State: running (phase: building)"), "{run0_text}");
        assert!(run0_text.contains("Caller: nix-unit-ctl test gpu-arbiter"), "{run0_text}");
        assert!(run0_text.contains("Step: rustc: clap_builder"), "{run0_text}");
        assert!(run0_text.contains("14 procs") && run0_text.contains("6 runnable"), "{run0_text}");

        let body_start = table_start + layout.pinned_rows;
        let queued1_tip = crate::status_view::plugin_tab_hover_tooltip(
            &tab,
            &frame,
            Window { top: 2, left: 0 },
            rows,
            tab_bar_rows,
            10,
            body_start as u16,
        )
        .expect("hover on scrolled body row 2");
        assert_eq!(queued1_tip.title.as_deref(), Some("rust_ratatui-0.30.2"));
        let queued1_text = queued1_tip.lines.join("\n");
        assert!(queued1_text.contains(&format!("Derivation: {drv_q_local}")), "{queued1_text}");
        assert!(queued1_text.contains(&format!("Hash: {h_queued_local}")), "{queued1_text}");
        assert!(queued1_text.contains("features: kvm"), "{queued1_text}");
    }

    #[test]
    fn syncing_nix_rows_stay_below_running_divider_and_never_inflate_nix_run() {
        let broker_status = json!({
            "async_running": 0,
            "async_queued": 0,
            "exec_running": 0,
            "exec_queued": 0,
            "nix_running": 1,
            "nix_syncing": 4,
            "nix_queued": 1,
            "nix_cpu_cores": 1.8,
            "backends": [
                {
                    "name": "hetzner3",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 2,
                    "external_occupied_slots": 2,
                    "nix_occupied_slots": 2,
                    "max_workers": 12,
                    "nix_running": 2,
                    "nix_syncing": 5,
                    "nix_cpu_cores": 1.8,
                    "external_cpu_cores": 1.8,
                    "remote_loadavg": [3.0, 2.5, 2.0],
                    "remote_mem_avail_gb": 100.0,
                    "avg_compile_secs": 20.0,
                    "completed": 10,
                    "exec_completed": 1,
                    "errors": 0,
                    "exec_errors": 0
                },
                {
                    "name": "matthias-spider",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 0,
                    "external_occupied_slots": 0,
                    "nix_occupied_slots": 0,
                    "max_workers": 32,
                    "nix_running": 0,
                    "nix_syncing": 5,
                    "nix_cpu_cores": 0.0,
                    "external_cpu_cores": 0.0,
                    "remote_loadavg": [1.0, 1.0, 1.0],
                    "remote_mem_avail_gb": 64.0,
                    "avg_compile_secs": 15.0,
                    "completed": 50,
                    "exec_completed": 5,
                    "errors": 0,
                    "exec_errors": 0
                }
            ],
            "nix_jobs": [
                {
                    "job_id": "nix-8001",
                    "backend": "hetzner3",
                    "state": "running",
                    "phase": "building",
                    "cpus": 1.8,
                    "slots": 2,
                    "rss_bytes": 256u64 << 20,
                    "elapsed_secs": 40.0,
                    "drv_name": "active-crate"
                },
                {
                    "job_id": "nix-r-9001",
                    "backend": "matthias-spider",
                    "state": "syncing",
                    "phase": "uploading",
                    "cpus": 0.0,
                    "slots": 0,
                    "elapsed_secs": 12.0,
                    "drv_name": "uploading-crate"
                },
                {
                    "job_id": "nix-r-9002",
                    "backend": "matthias-spider",
                    "state": "syncing",
                    "phase": "upload-wait",
                    "cpus": 0.0,
                    "slots": 0,
                    "elapsed_secs": 9.0,
                    "drv_name": "waiting-crate"
                },
                {
                    "job_id": "nix-r-9003",
                    "backend": "matthias-spider",
                    "state": "syncing",
                    "phase": "downloading",
                    "cpus": 0.0,
                    "slots": 0,
                    "elapsed_secs": 4.0,
                    "drv_name": "downloading-crate"
                },
                {
                    "job_id": "nix-r-9004",
                    "backend": "matthias-spider",
                    "state": "syncing",
                    "phase": "connecting",
                    "cpus": 0.0,
                    "slots": 0,
                    "elapsed_secs": 1.0,
                    "drv_name": "connecting-crate"
                }
            ],
            "nix_queued_jobs": [
                {
                    "job_id": "nix-q-1",
                    "state": "queued",
                    "phase": "queued",
                    "elapsed_secs": 2.0,
                    "drv_name": "queued-crate"
                }
            ]
        });

        let tab = build_compile_tab(None, Some(&broker_status), None, None, 200.0)
            .expect("tab built");
        let panel_text = tab.panel.join("\n");
        assert!(panel_text.contains("nix 1 run / 4 upload / 1 queued (1.8c)"), "{panel_text}");
        assert!(panel_text.contains("2 (1.8c) +5up"), "{panel_text}");
        assert!(panel_text.contains("0/32") && panel_text.contains("5up"), "{panel_text}");

        // Only the actively building Nix row sits above the running divider.
        assert_eq!(tab.running_rows.len(), 1, "{:?}", tab.running_rows);
        assert_eq!(tab.running_rows[0][0], "nix-8001");
        assert_eq!(tab.running_rows[0][2], "building");
        assert_eq!(tab.running_rows[0][4], "build(1.8c)");

        // Syncing rows appear below the running divider right before queued rows, with RAM = "-".
        assert_eq!(tab.body_rows.len(), 5, "{:?}", tab.body_rows);
        assert_eq!(tab.body_rows[0][2], "uploading");
        assert_eq!(tab.body_rows[0][4], "upload");
        assert_eq!(tab.body_rows[0][6], "-");
        assert_eq!(tab.body_rows[1][2], "upload-wait");
        assert_eq!(tab.body_rows[1][4], "upload");
        assert_eq!(tab.body_rows[1][6], "-");
        assert_eq!(tab.body_rows[2][2], "downloading");
        assert_eq!(tab.body_rows[2][4], "download");
        assert_eq!(tab.body_rows[2][6], "-");
        assert_eq!(tab.body_rows[3][2], "connecting");
        assert_eq!(tab.body_rows[3][4], "connect");
        assert_eq!(tab.body_rows[3][6], "-");
        assert_eq!(tab.body_rows[4][2], "queued");
        assert_eq!(tab.body_rows[4][8], "queued-crate");
    }

    #[test]
    fn returns_none_when_no_compile_services_reachable() {
        assert!(build_compile_tab(None, None, None, None, 100.0).is_none());
    }

    #[test]
    fn compile_tab_table_elapsed_stays_at_most_five_symbols_and_tooltips_are_detailed() {
        let local = json!({
            "running": 1,
            "queued_total": 1,
            "draining": false,
            "resources": {
                "cores": [0, 1],
                "assigned_cores": [0],
                "idle_slots": 1,
                "available_memory_bytes": 16u64 << 30,
                "memory_capacity_bytes": 32u64 << 30,
                "reserved_memory_bytes": 2u64 << 30
            },
            "running_jobs": [
                {
                    "job_id": "local-long",
                    "group_id": "g",
                    "party": "p",
                    "priority": 0,
                    "execution_class": "compile",
                    "memory_bytes": 1u64 << 30,
                    "elapsed_seconds": 91_381.0,
                    "cpu": 0,
                    "label": "long-local-build"
                }
            ],
            "queued_jobs": [
                {
                    "job_id": "local-q",
                    "group_id": "g",
                    "party": "p",
                    "priority": 0,
                    "execution_class": "compile",
                    "memory_bytes": 1u64 << 30,
                    "pending_seconds": 601.0,
                    "label": "queued-local-build"
                }
            ],
            "host_memory": {
                "reserved_bytes": 1u64 << 30,
                "claims": [
                    {
                        "id": "claim-1",
                        "party": "train",
                        "priority": 0,
                        "purpose": "host_only",
                        "memory_bytes": 1u64 << 30,
                        "granted": true,
                        "pending_seconds": 61.0,
                        "label": "claim-lbl"
                    }
                ]
            }
        });
        let broker_status = json!({
            "async_running": 1,
            "async_queued": 0,
            "exec_running": 0,
            "exec_queued": 0,
            "nix_running": 1,
            "nix_cpu_cores": 4.0,
            "backends": [
                {
                    "name": "hetzner1",
                    "tier": "remote",
                    "healthy": true,
                    "in_flight": 1,
                    "max_workers": 12,
                    "avg_compile_secs": 601.0,
                    "completed": 10,
                    "exec_completed": 1,
                    "errors": 0,
                    "exec_errors": 0
                }
            ],
            "nix_jobs": [
                {
                    "job_id": "nix-long",
                    "backend": "hetzner1",
                    "state": "running",
                    "phase": "building",
                    "cpus": 4.0,
                    "slots": 4,
                    "elapsed_secs": 1091.0,
                    "drv_name": "big-drv"
                }
            ]
        });
        let broker_jobs = json!({
            "jobs": [
                {
                    "job_id": "rem-long",
                    "backend": "hetzner1",
                    "state": "running",
                    "started_at": 1_000.0,
                    "out_path": "/tmp/k.so"
                }
            ]
        });

        let tab = build_compile_tab(
            Some(&local),
            Some(&broker_status),
            Some(&broker_jobs),
            None,
            1_000.0 + 36_601.0,
        )
        .expect("tab built");

        // Panel AVG COMPILE cell uses compact_5 (`10m01`).
        assert!(tab.panel.join("\n").contains("10m01"), "{:?}", tab.panel);

        // Every ELAPSED cell across running_rows and body_rows is <= 5 ASCII symbols.
        for row in tab.running_rows.iter().chain(&tab.body_rows) {
            let elapsed = &row[7];
            assert!(
                elapsed.is_ascii() && elapsed.len() <= 5,
                "ELAPSED cell exceeded 5 symbols: {elapsed:?} in {row:?}"
            );
        }

        // Verify compact table values & exact detailed tooltip durations.
        assert_eq!(tab.running_rows[0][7], "1d01h");
        assert!(
            tab.running_tooltips[0]
                .as_ref()
                .unwrap()
                .lines
                .join("\n")
                .contains("elapsed 1d 1h23m01s"),
            "{:?}",
            tab.running_tooltips[0]
        );
        assert_eq!(tab.running_rows[1][7], "1m01s");
        assert!(
            tab.running_tooltips[1]
                .as_ref()
                .unwrap()
                .lines
                .join("\n")
                .contains("elapsed 1m01s"),
            "{:?}",
            tab.running_tooltips[1]
        );
        assert_eq!(tab.running_rows[2][7], "10h10");
        assert!(
            tab.running_tooltips[2]
                .as_ref()
                .unwrap()
                .lines
                .join("\n")
                .contains("elapsed 10h10m01s"),
            "{:?}",
            tab.running_tooltips[2]
        );
        assert_eq!(tab.running_rows[3][7], "18m11");
        assert!(
            tab.running_tooltips[3]
                .as_ref()
                .unwrap()
                .lines
                .join("\n")
                .contains("elapsed 18m11s"),
            "{:?}",
            tab.running_tooltips[3]
        );
        assert_eq!(tab.body_rows[0][7], "10m01");
        assert!(
            tab.body_tooltips[0]
                .as_ref()
                .unwrap()
                .lines
                .join("\n")
                .contains("elapsed 10m01s"),
            "{:?}",
            tab.body_tooltips[0]
        );
    }
}
