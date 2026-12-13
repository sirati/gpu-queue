//! Dynamic CPU niceness boost (`-1`) for running exclusive GPU jobs that use fewer than half the
//! host's logical CPU cores. Restores original niceness as soon as core usage reaches half the host
//! cores, the job enters teardown, or the grant ends.

use std::collections::HashSet;
use std::fs;
use std::sync::OnceLock;

use crate::protocol::{JobState, Mode};
use crate::switch::state::Job;

/// Logical CPU count on this host (cached once).
pub fn host_cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

/// Pure decision predicate for whether an exclusive job qualifies for nice `-1`.
pub fn should_boost(
    state: JobState,
    mode: Mode,
    in_teardown: bool,
    cpu_cores: Option<f64>,
    total_cores: usize,
) -> bool {
    if state != JobState::Running || mode != Mode::Exclusive || in_teardown {
        return false;
    }
    let half = (total_cores.max(1) as f64) * 0.5;
    cpu_cores.unwrap_or(0.0) < half
}

/// Reads the current nice value of thread/process `tid` via `getpriority(PRIO_PROCESS, tid)`.
fn get_nice(tid: u32) -> Option<i32> {
    // SAFETY: errno is thread-local and cleared before calling getpriority, which may legitimately return -1.
    unsafe {
        *libc::__errno_location() = 0;
        let prio = libc::getpriority(libc::PRIO_PROCESS, tid as libc::id_t);
        if prio == -1 && *libc::__errno_location() != 0 {
            None
        } else {
            Some(prio)
        }
    }
}

/// Sets the nice value of thread/process `tid`. Ignores `EPERM` / `ESRCH` (e.g. unprivileged tests or exited tid).
fn set_nice(tid: u32, nice: i32) -> bool {
    // SAFETY: setpriority is a standard POSIX syscall with value arguments.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, nice) == 0 }
}

/// Lists all thread IDs of `pids` via `/proc/<pid>/task`.
fn task_tids(pids: &HashSet<u32>) -> Vec<u32> {
    let mut tids = Vec::new();
    for &pid in pids {
        let dir = format!("/proc/{pid}/task");
        match fs::read_dir(&dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    if let Some(tid) = entry
                        .file_name()
                        .to_str()
                        .and_then(|s| s.parse::<u32>().ok())
                    {
                        tids.push(tid);
                    }
                }
            }
            Err(_) => tids.push(pid),
        }
    }
    tids
}

/// Reconciles CPU niceness for `job` against its verified `owned` process tree.
pub fn reconcile_job(job: &mut Job, owned: &HashSet<u32>) {
    let boost = should_boost(
        job.state,
        job.spec.mode,
        job.retention.is_some(),
        job.cpu_cores,
        host_cores(),
    );
    if !boost {
        restore_job(job);
        return;
    }
    if owned.is_empty() {
        return;
    }
    let tids = task_tids(owned);
    let live: HashSet<u32> = tids.iter().copied().collect();
    // Drop already-exited tids from our restore map.
    job.boosted_nice.retain(|tid, _| live.contains(tid));
    for tid in tids {
        if job.boosted_nice.contains_key(&tid) {
            continue;
        }
        if let Some(cur) = get_nice(tid) {
            // Only boost processes currently at normal or lower priority (>= 0); never worsen nicer processes.
            if cur >= 0 && set_nice(tid, -1) {
                job.boosted_nice.insert(tid, cur);
            }
        }
    }
}

/// Restores any tids previously boosted for `job` back to their saved original niceness.
pub fn restore_job(job: &mut Job) {
    if job.boosted_nice.is_empty() {
        return;
    }
    for (tid, orig) in job.boosted_nice.drain() {
        // Only restore if the tid is still at -1 so we don't clobber external renicing or reused tids.
        if get_nice(tid) == Some(-1) {
            let _ = set_nice(tid, orig);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_predicate_requires_running_exclusive_below_half_cores() {
        assert!(should_boost(JobState::Running, Mode::Exclusive, false, Some(0.0), 32));
        assert!(should_boost(JobState::Running, Mode::Exclusive, false, Some(15.9), 32));
        assert!(should_boost(JobState::Running, Mode::Exclusive, false, None, 32));
        assert!(!should_boost(JobState::Running, Mode::Exclusive, false, Some(16.0), 32));
        assert!(!should_boost(JobState::Running, Mode::Exclusive, false, Some(24.0), 32));
        assert!(!should_boost(JobState::Running, Mode::Exclusive, true, Some(1.0), 32));
        assert!(!should_boost(JobState::Running, Mode::Shared, false, Some(1.0), 32));
        assert!(!should_boost(JobState::Queued, Mode::Exclusive, false, Some(1.0), 32));
        assert!(!should_boost(JobState::Done, Mode::Exclusive, false, Some(1.0), 32));
    }
}
