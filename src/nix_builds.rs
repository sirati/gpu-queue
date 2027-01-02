//! Shared decentralized Nix active-build tracking state, pure derivation/hash helpers,
//! SSH config builder alias resolution, and liveness-validated state directory reader.
//!
//! State files live under `/run/nix-active-builds` (or `$NIX_ACTIVE_BUILDS_DIR`):
//! - `remote-<tracker_pid>.json`: active remote build tracked by `nix-build-tracker build-hook`
//! - `local-<daemon_pid>.json`: active local build tracked by `nix-pre-build-hook`
//! - `queued-<drv_hash>.json`: postponed build waiting for a remote builder slot

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

/// Default runtime directory holding active Nix build state JSON files.
pub const DEFAULT_NIX_ACTIVE_BUILDS_DIR: &str = "/run/nix-active-builds";

/// Nix `ActivityType` / `ResultType` constants from `nix/util/logging.hh` (Nix 2.35).
pub const NIX_ACT_COPY_PATH: u64 = 100;
pub const NIX_ACT_COPY_PATHS: u64 = 103;
pub const NIX_ACT_BUILD: u64 = 105;
pub const NIX_RES_BUILD_LOG_LINE: u64 = 101;
pub const NIX_RES_SET_PHASE: u64 = 104;

fn is_non_remote_builder_source_uri(uri: &str) -> bool {
    let lower = uri.trim().to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower == "local"
        || lower.starts_with("local?")
        || lower.starts_with("file://")
        || lower.starts_with('/')
        || lower == "daemon"
        || lower.starts_with("unix://")
        || lower.starts_with("s3://")
}

/// Parses a Nix `--log-format internal-json` (`@nix {...}`) stderr line emitted by
/// `nix __build-remote` and returns the new remote-build phase (`"connecting"`,
/// `"upload-wait"`, `"uploading"`, `"building"`, or `"downloading"`), if any.
///
/// Uses `current_phase` to prevent backwards transitions (e.g. a `copying path` line during
/// output download never overwrites `"downloading"` back to `"uploading"`).
pub fn detect_phase_from_nix_log(
    trimmed: &str,
    current_phase: Option<&str>,
) -> Option<&'static str> {
    let payload = trimmed.strip_prefix("@nix ")?;
    let parsed = serde_json::from_str::<serde_json::Value>(payload).ok();
    let action = parsed
        .as_ref()
        .and_then(|v| v.get("action"))
        .and_then(|s| s.as_str());
    let act_type = parsed
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|t| t.as_u64());
    let fields = parsed
        .as_ref()
        .and_then(|v| v.get("fields"))
        .and_then(|f| f.as_array());

    let text_owned: String;
    let haystack = if let Some(ref v) = parsed {
        let mut parts = Vec::new();
        for key in ["text", "msg", "raw_msg"] {
            if let Some(s) = v.get(key).and_then(|s| s.as_str()).filter(|s| !s.is_empty()) {
                parts.push(s);
            }
        }
        if parts.is_empty() {
            ""
        } else {
            text_owned = parts.join(" ");
            &text_owned
        }
    } else {
        payload
    };
    let lower = haystack.to_ascii_lowercase();
    let is_building = current_phase == Some("building");
    let is_downloading = current_phase == Some("downloading");

    // 1. Explicit download markers (never regress once downloading).
    if lower.contains("copying outputs") {
        return Some("downloading");
    }
    if action == Some("start") && act_type == Some(NIX_ACT_COPY_PATH) {
        if is_downloading {
            return Some("downloading");
        }
        let src_store = fields.and_then(|f| f.get(1)).and_then(|v| v.as_str());
        let dst_store = fields.and_then(|f| f.get(2)).and_then(|v| v.as_str());
        if dst_store == Some("local")
            && src_store.is_some_and(|s| !is_non_remote_builder_source_uri(s))
        {
            return Some("downloading");
        }
        if is_building
            && lower.contains(" from '")
            && !lower.contains(" to '")
            && !lower.contains(" from 'http://")
            && !lower.contains(" from 'https://")
            && !lower.contains(" from 'local'")
            && !lower.contains(" from 'local?")
            && !lower.contains(" from 'file://")
            && !lower.contains(" from '/")
            && !lower.contains(" from 's3://")
        {
            return Some("downloading");
        }
    }

    // 2. Building markers (actBuild start, build log lines, stdenv setPhase, or text).
    if !is_downloading {
        if action == Some("start") && act_type == Some(NIX_ACT_BUILD) {
            return Some("building");
        }
        if action == Some("setPhase") {
            return Some("building");
        }
        if action == Some("result")
            && matches!(act_type, Some(NIX_RES_BUILD_LOG_LINE | NIX_RES_SET_PHASE))
        {
            return Some("building");
        }
        if lower.contains("building '") || lower.contains("building \"") {
            return Some("building");
        }
    }

    // 3. Upload-wait, uploading, and connecting markers (never regress from building/downloading).
    if !is_building && !is_downloading {
        if lower.contains("waiting for the upload lock") {
            return Some("upload-wait");
        }
        if lower.contains("copying dependencies") || lower.contains("hogging the upload lock") {
            return Some("uploading");
        }
        if action == Some("start") && act_type == Some(NIX_ACT_COPY_PATH) {
            let src_store = fields.and_then(|f| f.get(1)).and_then(|v| v.as_str());
            if src_store == Some("local")
                || lower.contains(" to '")
                || (fields.is_none()
                    && lower.contains("copying path")
                    && !lower.contains(" from '"))
            {
                return Some("uploading");
            }
        }
        if lower.contains("copying path") && lower.contains(" to '") {
            return Some("uploading");
        }
        if action == Some("start")
            && act_type == Some(NIX_ACT_COPY_PATHS)
            && lower.contains("copying ")
        {
            return Some("uploading");
        }
        if lower.contains("connecting to '")
            && matches!(current_phase, None | Some("connecting"))
        {
            return Some("connecting");
        }
    }

    None
}

/// Environment variable overriding [`DEFAULT_NIX_ACTIVE_BUILDS_DIR`].
pub const NIX_ACTIVE_BUILDS_DIR_ENV: &str = "NIX_ACTIVE_BUILDS_DIR";

/// Maximum age (seconds) for heartbeat/fallback liveness checks on `Local` and `Queued` records.
pub const STALE_BUILD_SECS: f64 = 30.0;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NixBuildKind {
    Remote,
    Local,
    Queued,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveNixBuild {
    pub kind: NixBuildKind,
    pub pid: u32,
    pub daemon_pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_pid: Option<u32>,
    pub drv_path: String,
    pub drv_hash: String,
    pub drv_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<String>,
    pub state: String, // "running" | "queued"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>, // "connecting" | "upload-wait" | "uploading" | "building" | "downloading" | "queued"
    pub started_at: f64,
    pub updated_at: f64,
}

/// Resolves the active Nix builds state directory from `$NIX_ACTIVE_BUILDS_DIR`, falling back to
/// [`DEFAULT_NIX_ACTIVE_BUILDS_DIR`].
pub fn active_builds_dir() -> PathBuf {
    std::env::var(NIX_ACTIVE_BUILDS_DIR_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_NIX_ACTIVE_BUILDS_DIR))
}

fn is_nix_hash_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

fn is_nix_store_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'_' | b'?' | b'=' | b'-')
}

/// Parses a Nix derivation or store path into `(hash, clean_name)`.
///
/// Accepts:
/// - `/nix/store/<32-char>-<name>.drv`
/// - `/nix/store/<32-char>-<name>`
/// - `<32-char>-<name>.drv`
/// - `<32-char>-<name>`
///
/// Returns `(hash, clean_name)` with any trailing `.drv` removed from `clean_name`.
pub fn parse_drv_path(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rest = trimmed.strip_prefix("/nix/store/").unwrap_or(trimmed);
    if rest.contains('/') {
        return None;
    }
    let bytes = rest.as_bytes();
    if bytes.len() <= 33 {
        return None;
    }
    if !bytes[..32].iter().all(|&b| is_nix_hash_byte(b)) || bytes[32] != b'-' {
        return None;
    }
    let hash = &rest[..32];
    let name_raw = &rest[33..];
    let clean_name = name_raw.strip_suffix(".drv").unwrap_or(name_raw);
    if clean_name.is_empty() {
        return None;
    }
    Some((hash.to_string(), clean_name.to_string()))
}

/// Replaces every `/nix/store/<32-char>-<name>[.drv]` and standalone `<32-char>-<name>.drv` token
/// in `text` with just `<name>`, preserving all surrounding text.
pub fn strip_nix_hashes_in_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // Case 1: `/nix/store/<32-char>-<name>[.drv]`
        if text[i..].starts_with("/nix/store/") {
            let hash_start = i + "/nix/store/".len();
            if hash_start + 33 < len
                && bytes[hash_start..hash_start + 32]
                    .iter()
                    .all(|&b| is_nix_hash_byte(b))
                && bytes[hash_start + 32] == b'-'
            {
                let name_start = hash_start + 33;
                let mut name_end = name_start;
                while name_end < len && is_nix_store_name_byte(bytes[name_end]) {
                    name_end += 1;
                }
                // Keep trailing sentence period outside the store name.
                while name_end > name_start && bytes[name_end - 1] == b'.' {
                    name_end -= 1;
                }
                if name_end > name_start {
                    let raw_name = &text[name_start..name_end];
                    let clean_name = raw_name.strip_suffix(".drv").unwrap_or(raw_name);
                    if !clean_name.is_empty() {
                        out.push_str(clean_name);
                        i = name_end;
                        continue;
                    }
                }
            }
        }

        // Case 2: standalone `<32-char>-<name>.drv` at a non-alphanumeric token boundary.
        let boundary_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if boundary_ok
            && i + 33 < len
            && bytes[i..i + 32].iter().all(|&b| is_nix_hash_byte(b))
            && bytes[i + 32] == b'-'
        {
            let name_start = i + 33;
            let mut name_end = name_start;
            while name_end < len && is_nix_store_name_byte(bytes[name_end]) {
                name_end += 1;
            }
            while name_end > name_start && bytes[name_end - 1] == b'.' {
                name_end -= 1;
            }
            if name_end > name_start {
                let raw_name = &text[name_start..name_end];
                if let Some(clean_name) = raw_name.strip_suffix(".drv") {
                    if !clean_name.is_empty() {
                        out.push_str(clean_name);
                        i = name_end;
                        continue;
                    }
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Extracts the first `/nix/store/<32-char>-<name>[.drv]` or standalone `<32-char>-<name>.drv`
/// token found inside `text`, returning `(token, hash, clean_name)`.
pub fn find_drv_in_text(text: &str) -> Option<(String, String, String)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if text[i..].starts_with("/nix/store/") {
            let hash_start = i + "/nix/store/".len();
            if hash_start + 33 < len
                && bytes[hash_start..hash_start + 32]
                    .iter()
                    .all(|&b| is_nix_hash_byte(b))
                && bytes[hash_start + 32] == b'-'
            {
                let name_start = hash_start + 33;
                let mut name_end = name_start;
                while name_end < len && is_nix_store_name_byte(bytes[name_end]) {
                    name_end += 1;
                }
                while name_end > name_start && bytes[name_end - 1] == b'.' {
                    name_end -= 1;
                }
                if name_end > name_start {
                    let raw_name = &text[name_start..name_end];
                    let clean_name = raw_name.strip_suffix(".drv").unwrap_or(raw_name);
                    if !clean_name.is_empty() {
                        return Some((
                            text[i..name_end].to_string(),
                            text[hash_start..hash_start + 32].to_string(),
                            clean_name.to_string(),
                        ));
                    }
                }
            }
        }

        let boundary_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if boundary_ok
            && i + 33 < len
            && bytes[i..i + 32].iter().all(|&b| is_nix_hash_byte(b))
            && bytes[i + 32] == b'-'
        {
            let name_start = i + 33;
            let mut name_end = name_start;
            while name_end < len && is_nix_store_name_byte(bytes[name_end]) {
                name_end += 1;
            }
            while name_end > name_start && bytes[name_end - 1] == b'.' {
                name_end -= 1;
            }
            if name_end > name_start {
                let raw_name = &text[name_start..name_end];
                if let Some(clean_name) = raw_name.strip_suffix(".drv") {
                    if !clean_name.is_empty() {
                        return Some((
                            format!("/nix/store/{}", &text[i..name_end]),
                            text[i..i + 32].to_string(),
                            clean_name.to_string(),
                        ));
                    }
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }

    None
}

/// Extracts the bare host or IP from a Nix builder URI such as
/// `ssh-ng://sirati@[2a01:4f9:3a:1114::2]`, `ssh-ng://sirati@88.99.68.229`, or
/// `oxssh://sirati@10.210.1.16:2323?ssh-key=...`.
pub fn extract_host_from_uri(uri: &str) -> String {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let after_scheme = match trimmed.split_once("://") {
        Some((_, rest)) => rest,
        None => trimmed,
    };
    let authority = after_scheme
        .split(['?', '/'])
        .next()
        .unwrap_or("")
        .trim();
    let host_port = match authority.rsplit_once('@') {
        Some((_, hp)) => hp,
        None => authority,
    };
    if let Some(rest) = host_port.strip_prefix('[') {
        if let Some((v6, _)) = rest.split_once(']') {
            return v6.trim().to_string();
        }
    }
    let colon_count = host_port.bytes().filter(|&b| b == b':').count();
    if colon_count == 1 {
        if let Some((host, _port)) = host_port.split_once(':') {
            return host.trim().to_string();
        }
    }
    host_port.trim().to_string()
}

fn alias_rank(alias: &str) -> (u8, u8, usize) {
    let lower = alias.to_ascii_lowercase();
    let suffix_penalty = if lower.ends_with("-rescue")
        || lower.ends_with("-nointernet")
        || lower.ends_with("-dev")
    {
        2
    } else if lower.ends_with("-v6") {
        1
    } else {
        0
    };
    let case_penalty = u8::from(alias.chars().any(|c| c.is_ascii_uppercase()));
    (suffix_penalty, case_penalty, alias.len())
}

/// Parses an OpenSSH config file into a lowercase `hostname -> preferred Host alias` map.
pub fn parse_ssh_config_hostnames(content: &str) -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut current_hosts: Vec<String> = Vec::new();

    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (key, val) = if let Some(idx) = line.find(|c: char| c.is_ascii_whitespace() || c == '=') {
            let k = &line[..idx];
            let v = line[idx..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '=');
            (k, v.trim())
        } else {
            continue;
        };
        if key.eq_ignore_ascii_case("host") {
            current_hosts = val
                .split_whitespace()
                .filter(|h| !h.contains('*') && !h.contains('?') && !h.starts_with('!'))
                .map(str::to_string)
                .collect();
        } else if key.eq_ignore_ascii_case("match") {
            current_hosts.clear();
        } else if key.eq_ignore_ascii_case("hostname") && !val.is_empty() && !current_hosts.is_empty()
        {
            let target = val
                .trim_matches('"')
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_ascii_lowercase();
            if target.is_empty() {
                continue;
            }
            for alias in &current_hosts {
                if alias.eq_ignore_ascii_case(&target) {
                    continue;
                }
                match map.get(&target) {
                    None => {
                        map.insert(target.clone(), alias.clone());
                    }
                    Some(existing) => {
                        if alias_rank(alias) < alias_rank(existing) {
                            map.insert(target.clone(), alias.clone());
                        }
                    }
                }
            }
        }
    }

    map
}

fn cached_ssh_config_map() -> BTreeMap<String, String> {
    static CACHE: OnceLock<Mutex<Option<(PathBuf, Option<SystemTime>, BTreeMap<String, String>)>>> =
        OnceLock::new();
    let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
        return BTreeMap::new();
    };
    let path = PathBuf::from(home).join(".ssh").join("config");
    let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some((cached_path, cached_mtime, cached_map)) = guard.as_ref() {
            if cached_path == &path && cached_mtime == &mtime {
                return cached_map.clone();
            }
        }
    }
    let parsed = fs::read_to_string(&path)
        .map(|content| parse_ssh_config_hostnames(&content))
        .unwrap_or_default();
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((path, mtime, parsed.clone()));
    }
    parsed
}

/// Resolves a Nix builder `machine_uri` to a clean backend name using an explicit SSH `HostName -> Host` map.
pub fn backend_from_machine_uri_with_ssh_map(
    uri: &str,
    ssh_map: &BTreeMap<String, String>,
) -> String {
    let host = extract_host_from_uri(uri);
    if host.is_empty() {
        return "-".into();
    }
    if let Some(alias) = ssh_map.get(&host.to_ascii_lowercase()) {
        return alias.clone();
    }
    host
}

/// Resolves a Nix builder `machine_uri` to a clean backend alias (mapping IPs/hostnames via
/// `~/.ssh/config` when readable, falling back to the extracted host part).
pub fn backend_from_machine_uri(uri: &str) -> String {
    let ssh_map = cached_ssh_config_map();
    backend_from_machine_uri_with_ssh_map(uri, &ssh_map)
}

/// Extracts `daemon_pid` from a Nix sandbox path basename like `nix-<pid>-<rand>`.
pub fn parse_daemon_pid_from_sandbox(sandbox_path: &str) -> Option<u32> {
    let base = Path::new(sandbox_path).file_name()?.to_str()?;
    let rest = base.strip_prefix("nix-")?;
    let (pid_str, tail) = rest.split_once('-')?;
    if tail.is_empty() {
        return None;
    }
    let pid: u32 = pid_str.parse().ok()?;
    (pid > 0).then_some(pid)
}

/// Parses `client_pid` from raw `/proc/<daemon_pid>/cmdline` bytes (e.g. `nix-daemon 9113\0`).
pub fn parse_client_pid_from_cmdline(cmdline: &[u8]) -> Option<u32> {
    let text = String::from_utf8_lossy(cmdline);
    let mut tokens = text
        .split(|c: char| c == '\0' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty());
    let first = tokens.next()?;
    let bin = Path::new(first)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(first);
    if bin != "nix-daemon" {
        return None;
    }
    let second = tokens.next()?;
    let pid: u32 = second.parse().ok()?;
    (pid > 0).then_some(pid)
}

/// Resolves the `nix-daemon` client PID by reading `/proc/<daemon_pid>/cmdline`.
pub fn resolve_client_pid(daemon_pid: u32) -> Option<u32> {
    if daemon_pid == 0 {
        return None;
    }
    let bytes = fs::read(format!("/proc/{daemon_pid}/cmdline")).ok()?;
    parse_client_pid_from_cmdline(&bytes)
}

/// Checks whether Linux process `pid` exists and is not a zombie (`Z`) or dead (`X`/`x`).
pub fn proc_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let Some(close_paren) = stat.rfind(')') else {
        return false;
    };
    let Some(state) = stat[close_paren + 1..].trim_start().chars().next() else {
        return false;
    };
    !matches!(state, 'Z' | 'X' | 'x')
}

/// Atomically writes `data` to `dir/filename` with explicit `0o644` permissions regardless of umask.
pub fn write_atomic_public(dir: &Path, filename: &str, data: &[u8]) -> io::Result<()> {
    if !dir.exists() {
        fs::create_dir_all(dir)?;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o755));
    }
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{filename}.{}.{seq}.tmp", std::process::id());
    let tmp_path = dir.join(tmp_name);
    let res = (|| -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o644)
            .open(&tmp_path)?;
        file.write_all(data)?;
        file.set_permissions(fs::Permissions::from_mode(0o644))?;
        drop(file);
        fs::rename(&tmp_path, dir.join(filename))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

fn kind_sort_rank(kind: NixBuildKind) -> u8 {
    match kind {
        NixBuildKind::Remote => 0,
        NixBuildKind::Local => 1,
        NixBuildKind::Queued => 2,
    }
}

/// Reads and liveness-validates all active Nix builds in `dir` (`remote-*.json`, `local-*.json`,
/// `queued-*.json`), deduplicating queued builds against live running builds and returning a
/// deterministically sorted list.
pub fn read_live_builds(dir: &Path, now_secs: f64) -> Vec<ActiveNixBuild> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut remote_map: BTreeMap<u32, ActiveNixBuild> = BTreeMap::new();
    let mut local_map: BTreeMap<u32, ActiveNixBuild> = BTreeMap::new();
    let mut queued_candidates: Vec<ActiveNixBuild> = Vec::new();

    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !name.ends_with(".json")
            || !(name.starts_with("remote-")
                || name.starts_with("local-")
                || name.starts_with("queued-"))
        {
            continue;
        }
        if let Some(pid_str) = name
            .strip_prefix("remote-")
            .and_then(|s| s.strip_suffix(".json"))
        {
            if let Ok(pid) = pid_str.parse::<u32>() {
                if pid == 0 || !Path::new(&format!("/proc/{pid}")).exists() {
                    continue;
                }
            }
        }
        let Ok(bytes) = fs::read(entry.path()) else {
            continue;
        };
        let Ok(build) = serde_json::from_slice::<ActiveNixBuild>(&bytes) else {
            continue;
        };
        match build.kind {
            NixBuildKind::Remote => {
                if proc_is_alive(build.pid) {
                    let replace = remote_map
                        .get(&build.pid)
                        .is_none_or(|prev| build.updated_at >= prev.updated_at);
                    if replace {
                        remote_map.insert(build.pid, build);
                    }
                }
            }
            NixBuildKind::Local => {
                let sandbox_live = build
                    .sandbox_path
                    .as_deref()
                    .is_some_and(|p| !p.is_empty() && Path::new(p).exists());
                let daemon_recent = proc_is_alive(build.daemon_pid)
                    && (now_secs - build.updated_at) <= STALE_BUILD_SECS;
                if sandbox_live || daemon_recent {
                    let replace = local_map
                        .get(&build.daemon_pid)
                        .is_none_or(|prev| build.updated_at >= prev.updated_at);
                    if replace {
                        local_map.insert(build.daemon_pid, build);
                    }
                }
            }
            NixBuildKind::Queued => {
                if proc_is_alive(build.daemon_pid)
                    && (now_secs - build.updated_at) <= STALE_BUILD_SECS
                {
                    queued_candidates.push(build);
                }
            }
        }
    }

    let mut active_hashes: HashSet<String> = HashSet::new();
    let mut out: Vec<ActiveNixBuild> = Vec::new();

    for b in remote_map.into_values() {
        if !b.drv_hash.is_empty() {
            active_hashes.insert(b.drv_hash.clone());
        }
        out.push(b);
    }
    for b in local_map.into_values() {
        if !b.drv_hash.is_empty() {
            active_hashes.insert(b.drv_hash.clone());
        }
        out.push(b);
    }

    let mut queued_dedup: BTreeMap<String, ActiveNixBuild> = BTreeMap::new();
    for b in queued_candidates {
        if !b.drv_hash.is_empty() && active_hashes.contains(&b.drv_hash) {
            continue;
        }
        let key = if !b.drv_hash.is_empty() {
            b.drv_hash.clone()
        } else if !b.drv_path.is_empty() {
            b.drv_path.clone()
        } else {
            format!("daemon-{}", b.daemon_pid)
        };
        let replace = queued_dedup
            .get(&key)
            .is_none_or(|prev| b.updated_at >= prev.updated_at);
        if replace {
            queued_dedup.insert(key, b);
        }
    }
    out.extend(queued_dedup.into_values());

    out.sort_by(|a, b| {
        kind_sort_rank(a.kind)
            .cmp(&kind_sort_rank(b.kind))
            .then_with(|| a.started_at.total_cmp(&b.started_at))
            .then_with(|| a.drv_name.cmp(&b.drv_name))
            .then_with(|| a.drv_hash.cmp(&b.drv_hash))
            .then_with(|| a.pid.cmp(&b.pid))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gpu-arbiter-nix-builds-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_store_and_bare_drv_paths() {
        assert_eq!(
            parse_drv_path("/nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0.drv"),
            Some((
                "p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                "rust_gpu-arbiter-0.1.0".into(),
            ))
        );
        assert_eq!(
            parse_drv_path("/nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0"),
            Some((
                "p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                "rust_gpu-arbiter-0.1.0".into(),
            ))
        );
        assert_eq!(
            parse_drv_path("p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0.drv"),
            Some((
                "p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                "rust_gpu-arbiter-0.1.0".into(),
            ))
        );
        assert_eq!(
            parse_drv_path("p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0"),
            Some((
                "p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                "rust_gpu-arbiter-0.1.0".into(),
            ))
        );
        assert_eq!(parse_drv_path("/nix/store/short-foo.drv"), None);
        assert_eq!(
            parse_drv_path("/nix/store/P9CA193BMNRAG1RN6N0Y5LKCB7XF4R99-foo.drv"),
            None
        );
        assert_eq!(
            parse_drv_path("/nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-.drv"),
            None
        );
        assert_eq!(parse_drv_path("/tmp/not-nix/foo.drv"), None);
    }

    #[test]
    fn strips_nix_hashes_in_free_text_while_preserving_surrounding_text() {
        let h1 = "p9ca193bmnrag1rn6n0y5lkcb7xf4r99";
        let h2 = "0123456789abcdfghijklmnpqrsvwxyz";

        assert_eq!(
            strip_nix_hashes_in_text(&format!(
                "building '/nix/store/{h1}-rust_gpu-arbiter-0.1.0.drv' on 'hetzner3'"
            )),
            "building 'rust_gpu-arbiter-0.1.0' on 'hetzner3'"
        );
        assert_eq!(
            strip_nix_hashes_in_text(&format!("/nix/store/{h1}-my-pkg-1.2.3/bin/tool")),
            "my-pkg-1.2.3/bin/tool"
        );
        assert_eq!(
            strip_nix_hashes_in_text(&format!("queued {h2}-clippy-gpu-arbiter.drv (x86_64)")),
            "queued clippy-gpu-arbiter (x86_64)"
        );
        assert_eq!(
            strip_nix_hashes_in_text(&format!(
                "both /nix/store/{h1}-first.drv and {h2}-second.drv."
            )),
            "both first and second."
        );
        // Must not corrupt 64-char sha256 or ordinary text without Nix drv pattern.
        let sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789-foo.drv";
        assert_eq!(strip_nix_hashes_in_text(sha), sha);
        assert_eq!(
            strip_nix_hashes_in_text("make -j12 (winedbg/gdbproxy.o) [shared-vulkan-base]"),
            "make -j12 (winedbg/gdbproxy.o) [shared-vulkan-base]"
        );
        // Non-ASCII UTF-8 preserved cleanly.
        assert_eq!(
            strip_nix_hashes_in_text(&format!("über /nix/store/{h1}-pkg.drv — ok")),
            "über pkg — ok"
        );
    }

    #[test]
    fn maps_builder_uris_using_ssh_config_aliases() {
        let cfg = r#"
Host Hetzner1
  HostName 138.201.120.175

Host hetzner1
  HostName 138.201.120.175

Match host * exec "test -z $SSH_TTY"
  IdentityAgent ~/.1password/agent.sock

Host hetzner2
  HostName 88.99.68.229

Host hetzner2-rescue
  HostName 88.99.68.229
  Port 22222

Host hetzner3
  HostName 2a01:4f9:3a:1114::2

Host hetzner3-rescue
  HostName 2a01:4f9:3a:1114::2
  Port 22222

Host matthias-spider
  HostName 10.210.1.16
"#;
        let map = parse_ssh_config_hostnames(cfg);
        assert_eq!(
            backend_from_machine_uri_with_ssh_map("ssh-ng://sirati@[2a01:4f9:3a:1114::2]", &map),
            "hetzner3"
        );
        assert_eq!(
            backend_from_machine_uri_with_ssh_map("ssh-ng://sirati@88.99.68.229", &map),
            "hetzner2"
        );
        assert_eq!(
            backend_from_machine_uri_with_ssh_map(
                "oxssh://sirati@10.210.1.16:2323?ssh-key=/etc/nix/builder-keys/id_ed25519",
                &map
            ),
            "matthias-spider"
        );
        assert_eq!(
            backend_from_machine_uri_with_ssh_map("ssh-ng://sirati@138.201.120.175", &map),
            "hetzner1"
        );
        assert_eq!(
            backend_from_machine_uri_with_ssh_map("ssh-ng://sirati@unknown-builder.example", &map),
            "unknown-builder.example"
        );
    }

    #[test]
    fn parses_sandbox_daemon_pid_and_daemon_client_cmdline() {
        assert_eq!(
            parse_daemon_pid_from_sandbox("/nix/var/nix/builds/nix-9167-3849120"),
            Some(9167)
        );
        assert_eq!(parse_daemon_pid_from_sandbox("/tmp/not-a-sandbox"), None);
        assert_eq!(parse_client_pid_from_cmdline(b"nix-daemon 9113\0"), Some(9113));
        assert_eq!(
            parse_client_pid_from_cmdline(b"/nix/store/abc-nix/bin/nix-daemon\09113\0"),
            Some(9113)
        );
        assert_eq!(parse_client_pid_from_cmdline(b"nix-daemon --daemon\0"), None);
    }

    #[test]
    fn read_live_builds_validates_liveness_and_dedups_queued_against_running() {
        let dir = unique_temp_dir("liveness");
        let self_pid = std::process::id();
        let dead_pid = 4_194_300u32; // beyond normal Linux pid_max
        let now = 1_000.0;

        let sandbox = dir.join("nix-sandbox-live");
        fs::create_dir_all(&sandbox).unwrap();

        let h_running = "p9ca193bmnrag1rn6n0y5lkcb7xf4r99";
        let h_queued = "0123456789abcdfghijklmnpqrsvwxyz";
        let h_stale = "11111111111111111111111111111111";
        let h_local = "22222222222222222222222222222222";

        // 1. Live remote build (current test PID is alive).
        let remote_live = ActiveNixBuild {
            kind: NixBuildKind::Remote,
            pid: self_pid,
            daemon_pid: self_pid,
            client_pid: None,
            drv_path: format!("/nix/store/{h_running}-rust_gpu-arbiter-0.1.0.drv"),
            drv_hash: h_running.into(),
            drv_name: "rust_gpu-arbiter-0.1.0".into(),
            machine_uri: Some("ssh-ng://sirati@hetzner3".into()),
            sandbox_path: None,
            system: Some("x86_64-linux".into()),
            features: vec!["big-parallel".into()],
            state: "running".into(),
            phase: Some("building".into()),
            started_at: now - 20.0,
            updated_at: now - 10.0,
        };
        write_atomic_public(
            &dir,
            &format!("remote-{self_pid}.json"),
            &serde_json::to_vec(&remote_live).unwrap(),
        )
        .unwrap();

        // 2. Dead remote build (must be filtered out).
        let remote_dead = ActiveNixBuild {
            pid: dead_pid,
            drv_hash: "33333333333333333333333333333333".into(),
            drv_name: "dead-remote".into(),
            ..remote_live.clone()
        };
        write_atomic_public(
            &dir,
            &format!("remote-{dead_pid}.json"),
            &serde_json::to_vec(&remote_dead).unwrap(),
        )
        .unwrap();

        // 3. Live local build kept alive by existing sandbox_path even when updated_at > 30s ago.
        let local_live = ActiveNixBuild {
            kind: NixBuildKind::Local,
            pid: dead_pid,
            daemon_pid: dead_pid,
            client_pid: None,
            drv_path: format!("/nix/store/{h_local}-local-long-build.drv"),
            drv_hash: h_local.into(),
            drv_name: "local-long-build".into(),
            machine_uri: None,
            sandbox_path: Some(sandbox.to_string_lossy().into_owned()),
            system: None,
            features: Vec::new(),
            state: "running".into(),
            phase: Some("building".into()),
            started_at: now - 500.0,
            updated_at: now - 500.0,
        };
        write_atomic_public(
            &dir,
            &format!("local-{dead_pid}.json"),
            &serde_json::to_vec(&local_live).unwrap(),
        )
        .unwrap();

        // 4. Queued record sharing h_running with remote_live (must be deduplicated away!).
        let queued_dup = ActiveNixBuild {
            kind: NixBuildKind::Queued,
            pid: self_pid,
            daemon_pid: self_pid,
            client_pid: None,
            drv_path: format!("/nix/store/{h_running}-rust_gpu-arbiter-0.1.0.drv"),
            drv_hash: h_running.into(),
            drv_name: "rust_gpu-arbiter-0.1.0".into(),
            machine_uri: None,
            sandbox_path: None,
            system: Some("x86_64-linux".into()),
            features: Vec::new(),
            state: "queued".into(),
            phase: Some("queued".into()),
            started_at: now - 30.0,
            updated_at: now - 2.0,
        };
        write_atomic_public(
            &dir,
            &format!("queued-{h_running}.json"),
            &serde_json::to_vec(&queued_dup).unwrap(),
        )
        .unwrap();

        // 5. Fresh queued record (must be kept).
        let queued_live = ActiveNixBuild {
            drv_path: format!("/nix/store/{h_queued}-queued-crate.drv"),
            drv_hash: h_queued.into(),
            drv_name: "queued-crate".into(),
            started_at: now - 15.0,
            updated_at: now - 5.0,
            ..queued_dup.clone()
        };
        write_atomic_public(
            &dir,
            &format!("queued-{h_queued}.json"),
            &serde_json::to_vec(&queued_live).unwrap(),
        )
        .unwrap();

        // 6. Stale queued record (> 30s old, must be filtered out).
        let queued_stale = ActiveNixBuild {
            drv_path: format!("/nix/store/{h_stale}-stale-crate.drv"),
            drv_hash: h_stale.into(),
            drv_name: "stale-crate".into(),
            started_at: now - 60.0,
            updated_at: now - 45.0,
            ..queued_dup
        };
        write_atomic_public(
            &dir,
            &format!("queued-{h_stale}.json"),
            &serde_json::to_vec(&queued_stale).unwrap(),
        )
        .unwrap();

        let live = read_live_builds(&dir, now);
        assert_eq!(live.len(), 3, "expected remote + local + 1 queued: {live:?}");
        assert_eq!(live[0].kind, NixBuildKind::Remote);
        assert_eq!(live[0].drv_name, "rust_gpu-arbiter-0.1.0");
        assert_eq!(live[1].kind, NixBuildKind::Local);
        assert_eq!(live[1].drv_name, "local-long-build");
        assert_eq!(live[2].kind, NixBuildKind::Queued);
        assert_eq!(live[2].drv_name, "queued-crate");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn full_nix_235_remote_build_phase_transitions() {
        let mut phase = Some("connecting");

        let step = |line: &str, phase: &mut Option<&'static str>| {
            if let Some(next) = detect_phase_from_nix_log(line, *phase) {
                *phase = Some(next);
            }
            *phase
        };

        assert_eq!(
            step(
                r#"@nix {"action":"start","id":1,"level":4,"parent":0,"text":"connecting to 'oxssh://sirati@10.210.1.16:2323'","type":0}"#,
                &mut phase
            ),
            Some("connecting")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":2,"level":4,"parent":1,"text":"waiting for the upload lock to 'oxssh://sirati@10.210.1.16:2323'","type":0}"#,
                &mut phase
            ),
            Some("upload-wait")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":3,"level":4,"parent":1,"text":"copying dependencies to 'oxssh://sirati@10.210.1.16:2323'","type":0}"#,
                &mut phase
            ),
            Some("uploading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/aaa-dep","local","oxssh://sirati@10.210.1.16:2323"],"id":4,"level":3,"parent":3,"text":"copying path '/nix/store/aaa-dep' to 'oxssh://sirati@10.210.1.16:2323'","type":100}"#,
                &mut phase
            ),
            Some("uploading")
        );
        // Remote Worker empty actBuilds(104)/actCopyPaths(103) and cache.nixos.org substitute queries stay uploading.
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":5,"level":0,"parent":1,"text":"","type":104}"#,
                &mut phase
            ),
            Some("uploading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":6,"level":0,"parent":1,"text":"","type":103}"#,
                &mut phase
            ),
            Some("uploading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/bbb-sub","https://cache.nixos.org","local"],"id":7,"level":3,"parent":6,"text":"copying path '/nix/store/bbb-sub' from 'https://cache.nixos.org'","type":100}"#,
                &mut phase
            ),
            Some("uploading")
        );
        // Remote local/file substituter copies (e.g. disk-nix -> nix-hot on matthias-spider) must stay uploading.
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/bbb-disk","local?root=/home/sirati/.local/state/cute-tmpfs/disk-nix&read-only=true&trusted=true","local"],"id":71,"level":3,"parent":6,"text":"copying path '/nix/store/bbb-disk' from 'local?root=/home/sirati/.local/state/cute-tmpfs/disk-nix&read-only=true&trusted=true'","type":100}"#,
                &mut phase
            ),
            Some("uploading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/bbb-file","file:///nix/cache","local"],"id":72,"level":3,"parent":6,"text":"copying path '/nix/store/bbb-file' from 'file:///nix/cache'","type":100}"#,
                &mut phase
            ),
            Some("uploading")
        );
        // actBuild (type 105) flips to building.
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/ccc-pkg.drv","",1,1],"id":8,"level":3,"parent":1,"text":"building '/nix/store/ccc-pkg.drv'","type":105}"#,
                &mut phase
            ),
            Some("building")
        );
        // copying outputs flips to downloading, and subsequent copy paths do NOT revert to uploading.
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":9,"level":4,"parent":1,"text":"copying outputs from 'oxssh://sirati@10.210.1.16:2323'","type":0}"#,
                &mut phase
            ),
            Some("downloading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":10,"level":3,"parent":1,"text":"copying 1 paths","type":103}"#,
                &mut phase
            ),
            Some("downloading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","fields":["/nix/store/ddd-out","oxssh://sirati@10.210.1.16:2323","local"],"id":11,"level":3,"parent":1,"text":"copying path '/nix/store/ddd-out' from 'oxssh://sirati@10.210.1.16:2323'","type":100}"#,
                &mut phase
            ),
            Some("downloading")
        );
        assert_eq!(
            step(
                r#"@nix {"action":"start","id":12,"level":3,"parent":1,"text":"copying path '/nix/store/ddd-out' from 'oxssh://sirati@10.210.1.16:2323' to 'local'","type":100}"#,
                &mut phase
            ),
            Some("downloading")
        );
    }

    #[test]
    fn detects_building_from_act_build_type_log_lines_and_set_phase_without_text() {
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"start","fields":["/nix/store/ccc-pkg.drv","",1,1],"id":8,"level":3,"parent":1,"text":"","type":105}"#,
                Some("uploading")
            ),
            Some("building")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"start","id":8,"level":3,"parent":1,"type":105}"#,
                Some("uploading")
            ),
            Some("building")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"result","fields":["compiling foo v0.1.0"],"id":8,"type":101}"#,
                Some("uploading")
            ),
            Some("building")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"result","fields":["buildPhase"],"id":8,"type":104}"#,
                Some("uploading")
            ),
            Some("building")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"setPhase","phase":"configurePhase"}"#,
                Some("uploading")
            ),
            Some("building")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"result","fields":["trailing"],"id":8,"type":101}"#,
                Some("downloading")
            ),
            None
        );
    }

    #[test]
    fn detects_upload_and_download_from_copy_path_when_talkative_lines_absent() {
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"start","fields":["/nix/store/aaa-dep","local","ssh-ng://hetzner3"],"id":4,"level":3,"parent":1,"text":"copying path '/nix/store/aaa-dep' to 'ssh-ng://hetzner3'","type":100}"#,
                Some("connecting")
            ),
            Some("uploading")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"msg","level":3,"msg":"somebody is hogging the upload lock for 'oxssh://matthias-spider:2323', continuing..."}"#,
                Some("upload-wait")
            ),
            Some("uploading")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"start","fields":["/nix/store/ddd-out","oxssh://sirati@10.210.1.16:2323","local"],"id":11,"level":3,"parent":1,"text":"copying path '/nix/store/ddd-out' from 'oxssh://sirati@10.210.1.16:2323'","type":100}"#,
                Some("building")
            ),
            Some("downloading")
        );
        assert_eq!(
            detect_phase_from_nix_log(
                r#"@nix {"action":"start","id":12,"level":3,"parent":1,"text":"copying path '/nix/store/bbb-disk' from 'local?root=/tmp/disk-nix'","type":100}"#,
                Some("building")
            ),
            None
        );
        assert_eq!(
            detect_phase_from_nix_log("building '/nix/store/foo.drv'", Some("uploading")),
            None
        );
    }
}
