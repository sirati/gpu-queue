//! Host-exclusive window: a short-lived host-bound exclusive GPU timing check holds off new compile launches and
//! host-memory grants while freezing running compile cells (or stopping unconfined compiles) and pausing other
//! granted host-memory claim trees. The window is bound to its owner's (pid, birth) and capped at `MAX_HOLD_SECS`,
//! and ends on release, owner exit, timeout, daemon drain, or handover.
use super::watch::Reply;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Health capability naming host-exclusive admission.
pub const CAPABILITY: &str = "host_exclusivity";
/// Hard server-side upper bound on a single host-exclusive hold, in seconds.
pub const MAX_HOLD_SECS: f64 = 15.0;

/// Parse and validate an exclusivity identifier (same alphabet and length bound as a claim or protection id).
pub fn parse_id(request: &Value) -> Result<&str, String> {
    request["exclusivity_id"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        .ok_or_else(|| "invalid host exclusivity identity".into())
}

/// Parse optional `max_secs`, defaulting to `MAX_HOLD_SECS` and rejecting non-positive or oversized holds.
pub fn parse_max_secs(request: &Value) -> Result<f64, String> {
    match request.get("max_secs") {
        None | Some(Value::Null) => Ok(MAX_HOLD_SECS),
        Some(value) => value
            .as_f64()
            .filter(|secs| secs.is_finite() && *secs > 0.0 && *secs <= MAX_HOLD_SECS)
            .ok_or_else(|| format!("host exclusivity max_secs must be positive and at most {MAX_HOLD_SECS} s")),
    }
}

/// `pid` and every living ancestor up to PID 1, bounded so a corrupt parent chain cannot loop.
pub fn ancestors(pid: u32) -> BTreeSet<u32> {
    let mut chain = BTreeSet::new();
    let mut current = pid;
    for _ in 0..64 {
        if current == 0 || !chain.insert(current) {
            break;
        }
        match crate::procs::parent(current) {
            Some(parent) if parent != current && parent > 1 => current = parent,
            _ => break,
        }
    }
    chain
}

/// The active host-exclusive holder and every job/process it quieted.
pub struct Holder {
    pub id: String,
    pub owner_pid: u32,
    pub owner_birth: u64,
    pub label: String,
    pub party: String,
    pub acquired_at: f64,
    pub max_secs: f64,
    pub frozen_jobs: BTreeSet<String>,
    pub stopped_processes: BTreeMap<u32, u64>,
}

impl Holder {
    pub fn alive(&self) -> bool {
        crate::procs::living(self.owner_pid) == Some(self.owner_birth)
    }

    pub fn expired(&self, now: f64) -> bool {
        now - self.acquired_at >= self.max_secs
    }

    pub fn status(&self) -> Value {
        json!({
            "exclusive": true,
            "exclusivity_id": self.id,
            "owner_pid": self.owner_pid,
            "label": self.label,
            "party": self.party,
            "max_secs": self.max_secs,
            "frozen_compiles": self.frozen_jobs.len(),
            "stopped_processes": self.stopped_processes.len(),
        })
    }
}

/// A queued requester waiting for the active host-exclusive window to end.
pub struct Waiter {
    pub id: String,
    pub owner_pid: u32,
    pub owner_birth: u64,
    pub label: String,
    pub party: String,
    pub max_secs: f64,
    pub reply: Reply,
}

impl Waiter {
    pub fn live(&self) -> bool {
        !self.reply.is_closed() && crate::procs::living(self.owner_pid) == Some(self.owner_birth)
    }
}

/// Host-exclusivity state owned by the compiler engine actor (never persisted across restarts).
#[derive(Default)]
pub struct Exclusivity {
    pub holder: Option<Holder>,
    pub waiters: VecDeque<Waiter>,
    pub cgroup_root: Option<std::path::PathBuf>,
}

impl Drop for Exclusivity {
    fn drop(&mut self) {
        self.waiters.clear();
        if let Some(holder) = self.holder.take() {
            if let Some(root) = &self.cgroup_root {
                for id in &holder.frozen_jobs {
                    let _ = std::fs::write(root.join(format!("job-{id}")).join("cgroup.freeze"), "0");
                }
            }
            for (&pid, &birth) in &holder.stopped_processes {
                if crate::procs::living(pid) == Some(birth) {
                    unsafe {
                        libc::kill(pid as i32, libc::SIGCONT);
                    }
                }
            }
        }
    }
}

impl Exclusivity {
    pub fn active(&self) -> bool {
        self.holder.is_some()
    }

    pub fn prune_waiters(&mut self) {
        self.waiters.retain(Waiter::live);
    }

    pub fn park(&mut self, waiter: Waiter) {
        self.waiters
            .retain(|existing| !(existing.id == waiter.id && existing.owner_pid == waiter.owner_pid && existing.owner_birth == waiter.owner_birth));
        self.waiters.push_back(waiter);
    }

    pub fn health(&self) -> Value {
        json!({
            "holder": self.holder.as_ref().map(Holder::status),
            "waiting": self.waiters.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_id_and_max_secs_enforce_bounds() {
        assert_eq!(parse_id(&json!({"exclusivity_id": "win-1"})).as_deref(), Ok("win-1"));
        assert!(parse_id(&json!({"exclusivity_id": ""})).is_err());
        assert!(parse_id(&json!({"exclusivity_id": "bad/id"})).is_err());
        assert_eq!(parse_max_secs(&json!({})), Ok(MAX_HOLD_SECS));
        assert_eq!(parse_max_secs(&json!({"max_secs": 10.0})), Ok(10.0));
        assert!(parse_max_secs(&json!({"max_secs": 0.0})).is_err());
        assert!(parse_max_secs(&json!({"max_secs": MAX_HOLD_SECS + 1.0})).is_err());
    }

    #[test]
    fn ancestors_includes_self() {
        let pid = std::process::id();
        assert!(ancestors(pid).contains(&pid));
    }
}
