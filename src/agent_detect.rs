//! Agent identity validation, client-side `T3CODE_THREAD_ID` discovery, and daemon-side cgroup /
//! ancestry inspection for enforcing `--agent` in agent scopes and systemd service units.

use std::collections::HashMap;
use std::fs;

/// Explicit opt-out string for non-agent systemd services / daemons.
pub const NOT_AN_AGENT: &str = "I_AM_NOT_AN_AGENT";
/// Required prefix for T3 Code agent thread identifiers.
pub const T3_PREFIX: &str = "T3-";
pub const AGENT_ID_MAX: usize = 256;

/// Validates an `--agent` value. Accepts `"I_AM_NOT_AN_AGENT"` or `"T3-<id>"`.
pub fn validate_agent_id(raw: &str) -> Result<(), String> {
    if raw == NOT_AN_AGENT {
        return Ok(());
    }
    if let Some(rest) = raw.strip_prefix(T3_PREFIX) {
        if rest.is_empty() || raw.len() > AGENT_ID_MAX {
            return Err(format!(
                "--agent with {T3_PREFIX} prefix must include a non-empty thread ID (at most {AGENT_ID_MAX} bytes)"
            ));
        }
        if rest.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err("--agent thread ID must not contain whitespace or control characters".into());
        }
        return Ok(());
    }
    Err(format!(
        "--agent must be {NOT_AN_AGENT:?} or start with {T3_PREFIX:?} followed by a T3 thread ID"
    ))
}

/// Extracts the raw T3 thread ID (without `"T3-"`) when `agent_id` identifies a T3 agent.
pub fn t3_thread_id(agent_id: &str) -> Option<&str> {
    agent_id.strip_prefix(T3_PREFIX).filter(|s| !s.is_empty())
}

/// Client-side auto-detection: reads `T3CODE_THREAD_ID` from the current process environment or
/// walks readable ancestor `/proc/<pid>/environ` files (for child processes that stripped env).
pub fn detect_client_agent_id() -> Option<String> {
    if let Ok(val) = std::env::var("T3CODE_THREAD_ID") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(format!("{T3_PREFIX}{trimmed}"));
        }
    }
    let mut pid = crate::procs::parent(std::process::id())?;
    for _ in 0..32 {
        if pid <= 1 {
            break;
        }
        if let Some(id) = read_t3_thread_id_from_proc(pid) {
            return Some(format!("{T3_PREFIX}{id}"));
        }
        match crate::procs::parent(pid) {
            Some(p) if p != pid => pid = p,
            _ => break,
        }
    }
    None
}

/// Normalizes a raw T3 thread ID or `T3-<id>` string into `T3-<id>`, ignoring empty strings,
/// control/whitespace characters, and `I_AM_NOT_AN_AGENT`.
pub fn normalize_t3_agent_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == NOT_AN_AGENT {
        return None;
    }
    let normalized = if trimmed.starts_with(T3_PREFIX) {
        trimmed.to_string()
    } else {
        format!("{T3_PREFIX}{trimmed}")
    };
    validate_agent_id(&normalized).ok()?;
    t3_thread_id(&normalized)?;
    Some(normalized)
}

/// Parses `T3CODE_THREAD_ID` (preferred) or `ML_GPU_AGENT` from raw NUL-delimited `/proc/<pid>/environ` bytes.
pub fn parse_t3_agent_from_environ(bytes: &[u8]) -> Option<String> {
    let mut fallback: Option<String> = None;
    for entry in bytes.split(|&b| b == 0) {
        if let Some(rest) = entry.strip_prefix(b"T3CODE_THREAD_ID=") {
            if let Ok(s) = std::str::from_utf8(rest) {
                if let Some(agent) = normalize_t3_agent_id(s) {
                    return Some(agent);
                }
            }
        } else if fallback.is_none() {
            if let Some(rest) = entry.strip_prefix(b"ML_GPU_AGENT=") {
                if let Ok(s) = std::str::from_utf8(rest) {
                    fallback = normalize_t3_agent_id(s);
                }
            }
        }
    }
    fallback
}

/// Daemon-side attribution of a PID (walking `pid` and up to 32 ancestors) to its owning T3 agent ID
/// (`T3-<thread-id>`) via `/proc/<cur>/environ` (`T3CODE_THREAD_ID` or `ML_GPU_AGENT`).
pub fn detect_thread_id_for_pid(pid: u32, parents: &HashMap<u32, u32>) -> Option<String> {
    let mut cur = pid;
    for _ in 0..32 {
        if cur <= 1 {
            break;
        }
        if let Ok(bytes) = fs::read(format!("/proc/{cur}/environ")) {
            if let Some(agent) = parse_t3_agent_from_environ(&bytes) {
                return Some(agent);
            }
        }
        let next = parents
            .get(&cur)
            .copied()
            .or_else(|| crate::procs::parent(cur));
        match next {
            Some(p) if p > 1 && p != cur => cur = p,
            _ => break,
        }
    }
    None
}

/// Reads `/proc/<pid>/cmdline` (joining NUL-separated argv with spaces), falling back to `/proc/<pid>/comm`.
pub fn read_cmdline(pid: u32) -> String {
    if let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) {
        let joined: Vec<&str> = raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .filter_map(|s| std::str::from_utf8(s).ok())
            .collect();
        if !joined.is_empty() {
            return joined.join(" ");
        }
    }
    fs::read_to_string(format!("/proc/{pid}/comm"))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}

/// Reads `/proc/<pid>/wchan` (trimmed), returning `None` when unreadable, empty, or `"0"`.
pub fn read_wchan(pid: u32) -> Option<String> {
    let text = fs::read_to_string(format!("/proc/{pid}/wchan")).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "0" {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// True when `ppid` is init (PID 1) or a user `systemd` manager (`/proc/<ppid>/comm == "systemd"`).
pub fn is_init_or_user_systemd(ppid: u32) -> bool {
    if ppid == 1 {
        return true;
    }
    fs::read_to_string(format!("/proc/{ppid}/comm"))
        .map(|s| s.trim() == "systemd")
        .unwrap_or(false)
}

/// True when `pid` is a shared session/terminal multiplexer or interactive login shell that
/// should not link unrelated sibling runs as one cooperative job supervisor.
fn is_supervisor_boundary(pid: u32) -> bool {
    if pid <= 1 || is_init_or_user_systemd(pid) || is_agent_process(pid) {
        return true;
    }
    let comm = fs::read_to_string(format!("/proc/{pid}/comm"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if matches!(
        comm.as_str(),
        "sshd" | "tmux" | "tmux: server" | "screen" | "login" | "su" | "sudo"
    ) {
        return true;
    }
    if matches!(comm.as_str(), "bash" | "sh" | "zsh" | "fish" | "dash") {
        let cg = fs::read_to_string(format!("/proc/{pid}/cgroup")).unwrap_or_default();
        // Keep shell wrapper scripts running inside a dedicated `.service` unit, but stop at
        // interactive terminal/agent-scope shells.
        if classify_from_signals(&cg, false) != PeerOrigin::SystemdService {
            return true;
        }
    }
    false
}

/// Captures `(pid, birth_ticks)` starting at `pid` and walking up to 16 supervisor ancestors,
/// stopping before init, user `systemd`, agent processes, multiplexers, and interactive shells.
/// Used to correlate cooperative yield + retry turns from the same process or supervisor tree.
pub fn capture_supervisor_lineage(pid: u32) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    let Some(birth) = crate::procs::started(pid) else {
        return out;
    };
    out.push((pid, birth));
    let mut cur = pid;
    for _ in 0..16 {
        let Some(parent) = crate::procs::parent(cur) else {
            break;
        };
        if parent == cur || is_supervisor_boundary(parent) {
            break;
        }
        let Some(pbirth) = crate::procs::started(parent) else {
            break;
        };
        out.push((parent, pbirth));
        cur = parent;
    }
    out
}

fn read_t3_thread_id_from_proc(pid: u32) -> Option<String> {
    let bytes = fs::read(format!("/proc/{pid}/environ")).ok()?;
    for entry in bytes.split(|&b| b == 0) {
        if let Some(rest) = entry.strip_prefix(b"T3CODE_THREAD_ID=") {
            if let Ok(s) = std::str::from_utf8(rest) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

/// Classification of a connecting peer process on Linux.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerOrigin {
    /// Inside a T3 / agent systemd scope or descended from a known agent process.
    AgentProcess,
    /// Inside a systemd `.service` unit (neither an interactive session scope nor a T3 agent scope).
    SystemdService,
    /// Interactive user shell or other non-service scope.
    Interactive,
}

/// Known agent executable basenames / command markers.
const AGENT_COMMS: &[&str] = &[
    "agy",
    "claude",
    "codex",
    "t3-session-keeper",
    "t3code",
];

/// Classifies a connecting peer PID on Linux using `/proc/<pid>/cgroup` and its process ancestry.
pub fn classify_peer(pid: u32) -> PeerOrigin {
    let cgroup = fs::read_to_string(format!("/proc/{pid}/cgroup")).unwrap_or_default();
    let mut cur = pid;
    let mut ancestor_agent = false;
    for _ in 0..32 {
        if cur <= 1 {
            break;
        }
        if is_agent_process(cur) {
            ancestor_agent = true;
            break;
        }
        match crate::procs::parent(cur) {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    classify_from_signals(&cgroup, ancestor_agent)
}

fn is_agent_process(pid: u32) -> bool {
    if let Ok(comm) = fs::read_to_string(format!("/proc/{pid}/comm")) {
        let name = comm.trim();
        if AGENT_COMMS.iter().any(|&a| name == a) {
            return true;
        }
    }
    if let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) {
        let mut parts = raw.split(|&b| b == 0).filter(|s| !s.is_empty());
        if let Some(argv0) = parts.next().and_then(|s| std::str::from_utf8(s).ok()) {
            let base = argv0.rsplit('/').next().unwrap_or(argv0);
            if AGENT_COMMS.iter().any(|&a| base == a) {
                return true;
            }
        }
        // Check if node is running the t3code server/proxy or claude/codex JS entrypoints.
        for arg in parts.take(4) {
            if let Ok(s) = std::str::from_utf8(arg) {
                if s.contains("t3code/apps/server")
                    || s.contains("/t3-session-keeper")
                    || s.contains("/claude-code/")
                    || s.contains("/antigravity-cli")
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Pure classification helper for testing and daemon checks.
pub fn classify_from_signals(cgroup_text: &str, ancestor_agent: bool) -> PeerOrigin {
    if ancestor_agent {
        return PeerOrigin::AgentProcess;
    }
    for line in cgroup_text.lines() {
        let path = line.rsplit(':').next().unwrap_or(line).trim();
        let lower = path.to_ascii_lowercase();
        if lower.contains("app-t3code")
            || lower.contains("t3code-acp-")
            || lower.contains("t3code.service")
            || lower.contains("claude-agent")
            || lower.contains("codex-agent")
        {
            return PeerOrigin::AgentProcess;
        }
    }
    for line in cgroup_text.lines() {
        let path = line.rsplit(':').next().unwrap_or(line).trim();
        let leaf = path.rsplit('/').next().unwrap_or(path);
        if leaf.ends_with(".service")
            && !leaf.starts_with("user@")
            && leaf != "init.scope"
            && leaf != "sshd.service"
            && !leaf.starts_with("getty@")
            && !leaf.starts_with("serial-getty@")
            && !leaf.starts_with("tmux")
        {
            return PeerOrigin::SystemdService;
        }
    }
    PeerOrigin::Interactive
}

/// Enforces agent identity and structured job identity rules for a submission/lease.
pub fn enforce_policy(
    origin: PeerOrigin,
    agent_id: Option<&str>,
    has_identity: bool,
) -> Result<(), String> {
    if let Some(id) = agent_id {
        validate_agent_id(id)?;
    }
    match (origin, agent_id) {
        (PeerOrigin::AgentProcess, None) => {
            return Err(
                "this GPU job runs inside an agent scope/process and requires --agent T3-<thread-uuid> \
                 (or T3CODE_THREAD_ID in the environment)"
                    .into(),
            );
        }
        (PeerOrigin::AgentProcess, Some(id)) if id == NOT_AN_AGENT => {
            return Err(format!(
                "{NOT_AN_AGENT} is not permitted from an agent scope/process; pass --agent T3-<thread-uuid>"
            ));
        }
        (PeerOrigin::SystemdService, None) => {
            return Err(format!(
                "GPU jobs started from a systemd service require --agent T3-<thread-uuid> or --agent {NOT_AN_AGENT}"
            ));
        }
        _ => {}
    }
    if agent_id.and_then(t3_thread_id).is_some() && !has_identity {
        return Err(
            "agent GPU jobs must identify their work using one of: \
             (--kernel-name NAME --measurement-cell CELL|NONE), \
             (--experiment-name NAME --iteration-name ITER), or \
             (--model-name NAME --purpose PURPOSE for train/inference only)"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_agent_id_formats() {
        assert!(validate_agent_id("I_AM_NOT_AN_AGENT").is_ok());
        assert!(validate_agent_id("T3-574e40d1-ab0e-4641-a0c9-afc8c74017d6").is_ok());
        assert!(validate_agent_id("T3-thread:delegated-task:123").is_ok());
        assert!(validate_agent_id("T3-").is_err());
        assert!(validate_agent_id("i_am_not_an_agent").is_err());
        assert!(validate_agent_id("574e40d1-ab0e-4641-a0c9-afc8c74017d6").is_err());
        assert!(validate_agent_id("T3-has space").is_err());
    }

    #[test]
    fn classifies_cgroups_and_enforces_agent_policy() {
        let t3_cg = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-t3code.slice/app-t3code-agents.slice/t3code-acp-bbfd3ec8.scope\n";
        let svc_cg = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/my-campaign.service\n";
        let term_cg = "0::/user.slice/user-1000.slice/session-2.scope\n";

        assert_eq!(classify_from_signals(t3_cg, false), PeerOrigin::AgentProcess);
        assert_eq!(classify_from_signals(term_cg, true), PeerOrigin::AgentProcess);
        assert_eq!(classify_from_signals(svc_cg, false), PeerOrigin::SystemdService);
        assert_eq!(classify_from_signals(term_cg, false), PeerOrigin::Interactive);

        // Agent scope requires T3-* AND structured identity.
        assert!(enforce_policy(PeerOrigin::AgentProcess, None, true).is_err());
        assert!(enforce_policy(PeerOrigin::AgentProcess, Some(NOT_AN_AGENT), true).is_err());
        assert!(enforce_policy(PeerOrigin::AgentProcess, Some("T3-abc"), false).is_err());
        assert!(enforce_policy(PeerOrigin::AgentProcess, Some("T3-abc"), true).is_ok());

        // Systemd unit requires either T3-* (with identity) or I_AM_NOT_AN_AGENT.
        assert!(enforce_policy(PeerOrigin::SystemdService, None, false).is_err());
        assert!(enforce_policy(PeerOrigin::SystemdService, Some(NOT_AN_AGENT), false).is_ok());
        assert!(enforce_policy(PeerOrigin::SystemdService, Some("T3-abc"), false).is_err());
        assert!(enforce_policy(PeerOrigin::SystemdService, Some("T3-abc"), true).is_ok());

        // Interactive shell without agent is allowed without structured identity.
        assert!(enforce_policy(PeerOrigin::Interactive, None, false).is_ok());
        // Interactive shell explicitly passing T3-* still requires structured identity.
        assert!(enforce_policy(PeerOrigin::Interactive, Some("T3-abc"), false).is_err());
        assert!(enforce_policy(PeerOrigin::Interactive, Some("T3-abc"), true).is_ok());
    }

    #[test]
    fn parses_t3_agent_from_environ_with_precedence() {
        let env1 = b"PATH=/usr/bin\0T3CODE_THREAD_ID=4001e036-8372-4390-b9e5-2246b6299dcd\0ML_GPU_AGENT=T3-other\0";
        assert_eq!(
            parse_t3_agent_from_environ(env1).as_deref(),
            Some("T3-4001e036-8372-4390-b9e5-2246b6299dcd")
        );

        let env2 = b"PATH=/usr/bin\0ML_GPU_AGENT=T3-a18df683-e78a-48b3-b62a-a97fe505c7b9\0";
        assert_eq!(
            parse_t3_agent_from_environ(env2).as_deref(),
            Some("T3-a18df683-e78a-48b3-b62a-a97fe505c7b9")
        );

        let env3 = b"ML_GPU_AGENT=I_AM_NOT_AN_AGENT\0";
        assert_eq!(parse_t3_agent_from_environ(env3), None);

        assert_eq!(
            normalize_t3_agent_id("a18df683-e78a-48b3-b62a-a97fe505c7b9").as_deref(),
            Some("T3-a18df683-e78a-48b3-b62a-a97fe505c7b9")
        );
        assert_eq!(normalize_t3_agent_id(""), None);
        assert_eq!(normalize_t3_agent_id(NOT_AN_AGENT), None);
    }
}
