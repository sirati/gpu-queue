//! Dynamic CPU priority boost (`SCHED_OTHER`, nice `-5`) for running exclusive GPU jobs that use
//! fewer than half the host's logical CPU cores. Elevates `SCHED_IDLE` / `SCHED_BATCH` worker
//! threads back to `SCHED_OTHER`, re-applies if externally drifted, and restores original policy
//! and niceness as soon as core usage reaches half the host cores, the job enters teardown, or the
//! grant ends.

use std::collections::HashSet;
use std::fs;
use std::sync::OnceLock;

use crate::protocol::{JobState, Mode};
use crate::switch::state::Job;

/// Target niceness for qualifying exclusive local GPU jobs (matches `system76-scheduler` `games`,
/// giving ~3x weight over `NI=0` and ~208x over `NI=19` while staying below `pipewire` `-6`).
pub const BOOST_NICE: i32 = -5;

const IOPRIO_WHO_PROCESS: i32 = 1;
const IOPRIO_CLASS_NONE: i32 = 0;
const IOPRIO_CLASS_BE: i32 = 2;
const IOPRIO_CLASS_IDLE: i32 = 3;
/// Target I/O priority (`IOPRIO_CLASS_BE`, level 0) shielding exclusive GPU leases from background
/// ext4/storage bursts without starving kernel or RT I/O.
pub const BOOST_IOPRIO: i32 = IOPRIO_CLASS_BE << 13;

/// Original `(sched_policy, nice, ioprio)` recorded before boosting a thread so restoration is lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedPriority {
    pub policy: i32,
    pub nice: i32,
    pub ioprio: Option<i32>,
}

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

/// Pure decision predicate for whether an exclusive job qualifies for the CPU priority boost.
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

fn is_normal_or_background_policy(policy: i32) -> bool {
    matches!(
        policy,
        libc::SCHED_OTHER | libc::SCHED_BATCH | libc::SCHED_IDLE
    )
}

/// Reads the current scheduling policy of thread/process `tid` (stripping `SCHED_RESET_ON_FORK`).
fn get_policy(tid: u32) -> Option<i32> {
    // SAFETY: sched_getscheduler takes a pid_t value argument.
    let raw = unsafe { libc::sched_getscheduler(tid as libc::pid_t) };
    if raw < 0 {
        None
    } else {
        Some(raw & !libc::SCHED_RESET_ON_FORK)
    }
}

/// Sets a non-RT scheduling policy (`SCHED_OTHER` / `SCHED_BATCH` / `SCHED_IDLE`) on `tid`.
fn set_policy(tid: u32, policy: i32) -> bool {
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: sched_setscheduler with valid non-RT policy and zero priority.
    unsafe { libc::sched_setscheduler(tid as libc::pid_t, policy, &param) == 0 }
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

fn ioprio_class(ioprio: i32) -> i32 {
    (ioprio >> 13) & 0x7
}

fn ioprio_data(ioprio: i32) -> i32 {
    ioprio & 0x1fff
}

/// True when `ioprio` is strictly lower priority than `IOPRIO_CLASS_BE` level 0 (never worsens RT or BE-0).
fn should_boost_ioprio(ioprio: i32) -> bool {
    match ioprio_class(ioprio) {
        IOPRIO_CLASS_NONE | IOPRIO_CLASS_IDLE => true,
        IOPRIO_CLASS_BE => ioprio_data(ioprio) > 0,
        _ => false,
    }
}

fn get_ioprio(tid: u32) -> Option<i32> {
    // SAFETY: Linux ioprio_get(IOPRIO_WHO_PROCESS, tid) takes integer value arguments.
    let raw = unsafe { libc::syscall(libc::SYS_ioprio_get, IOPRIO_WHO_PROCESS, tid as libc::pid_t) };
    if raw < 0 {
        None
    } else {
        Some(raw as i32)
    }
}

fn set_ioprio(tid: u32, ioprio: i32) -> bool {
    // SAFETY: Linux ioprio_set(IOPRIO_WHO_PROCESS, tid, ioprio) takes integer value arguments.
    unsafe {
        libc::syscall(
            libc::SYS_ioprio_set,
            IOPRIO_WHO_PROCESS,
            tid as libc::pid_t,
            ioprio,
        ) == 0
    }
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

/// Reconciles CPU scheduling policy and niceness for `job` against its verified `owned` process tree.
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
            // Re-assert if an external daemon (e.g. system76-scheduler) drifted policy, nice, or ioprio.
            if get_policy(tid).is_some_and(|p| p != libc::SCHED_OTHER && is_normal_or_background_policy(p)) {
                let _ = set_policy(tid, libc::SCHED_OTHER);
            }
            if get_nice(tid).is_some_and(|n| n > BOOST_NICE) {
                let _ = set_nice(tid, BOOST_NICE);
            }
            if get_ioprio(tid).is_some_and(should_boost_ioprio) {
                let _ = set_ioprio(tid, BOOST_IOPRIO);
            }
            continue;
        }
        let Some(cur_policy) = get_policy(tid) else {
            continue;
        };
        if !is_normal_or_background_policy(cur_policy) {
            continue;
        }
        let Some(cur_nice) = get_nice(tid) else {
            continue;
        };
        let cur_ioprio = get_ioprio(tid);
        let needs_policy = cur_policy != libc::SCHED_OTHER;
        // Only lower niceness for processes at normal/background priority (>= 0); never worsen nicer processes.
        let needs_nice = cur_nice >= 0;
        let needs_ioprio = cur_ioprio.is_some_and(should_boost_ioprio);
        if !needs_policy && !needs_nice && !needs_ioprio {
            continue;
        }
        let mut changed = false;
        if needs_policy && set_policy(tid, libc::SCHED_OTHER) {
            changed = true;
        }
        if needs_nice && set_nice(tid, BOOST_NICE) {
            changed = true;
        }
        let saved_ioprio = if needs_ioprio && set_ioprio(tid, BOOST_IOPRIO) {
            changed = true;
            cur_ioprio
        } else {
            None
        };
        if changed {
            job.boosted_nice.insert(
                tid,
                SavedPriority {
                    policy: cur_policy,
                    nice: cur_nice,
                    ioprio: saved_ioprio,
                },
            );
        }
    }
}

/// Restores any tids previously boosted for `job` back to their saved original policy, niceness, and ioprio.
pub fn restore_job(job: &mut Job) {
    if job.boosted_nice.is_empty() {
        return;
    }
    for (tid, orig) in job.boosted_nice.drain() {
        // Only restore if the tid is still at our boosted settings so we don't clobber external renicing or reused tids.
        let cur_nice = get_nice(tid);
        let cur_policy = get_policy(tid);
        if orig.nice >= 0 && cur_nice == Some(BOOST_NICE) {
            let _ = set_nice(tid, orig.nice);
        }
        if orig.policy != libc::SCHED_OTHER && cur_policy == Some(libc::SCHED_OTHER) {
            let _ = set_policy(tid, orig.policy);
        }
        if let Some(orig_io) = orig.ioprio {
            if get_ioprio(tid) == Some(BOOST_IOPRIO) {
                let _ = set_ioprio(tid, orig_io);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_predicate_requires_running_exclusive_below_half_cores() {
        assert_eq!(BOOST_NICE, -5);
        assert_eq!(BOOST_IOPRIO, 2 << 13);
        assert!(should_boost_ioprio(0));
        assert!(should_boost_ioprio(3 << 13));
        assert!(should_boost_ioprio((2 << 13) | 4));
        assert!(!should_boost_ioprio(2 << 13));
        assert!(!should_boost_ioprio(1 << 13));
        assert!(is_normal_or_background_policy(libc::SCHED_OTHER));
        assert!(is_normal_or_background_policy(libc::SCHED_BATCH));
        assert!(is_normal_or_background_policy(libc::SCHED_IDLE));
        assert!(!is_normal_or_background_policy(libc::SCHED_FIFO));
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
