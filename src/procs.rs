//! Host process facts from world-readable /proc files.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::MetadataExt;
use std::sync::OnceLock;

/// `_IO(0xb7, 0x2)`: a namespace's parent, as a new descriptor (ioctl_ns(2)).
const NS_GET_PARENT: u64 = 0xb702;

/// A pid namespace, as this process reads `/proc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidNamespace {
    /// The one this process reads `/proc` in: it holds every process `/proc` lists, each by the pid read there.
    /// Knowing it takes no namespace file, which only a process allowed to trace the other may open.
    Reading,
    /// One below it: its depth and its identity (the device and inode of its `ns/pid` file).
    Nested { depth: usize, identity: (u64, u64) },
}

impl PidNamespace {
    /// The pid namespace `pid` lives in.
    pub fn of(pid: u32) -> Option<PidNamespace> {
        match nspid(pid)?.len().checked_sub(1)? {
            0 => Some(PidNamespace::Reading),
            depth => Some(PidNamespace::Nested {
                depth,
                identity: identity(&namespace_file(pid)?)?,
            }),
        }
    }

    /// The pid this namespace gives the process `pid` that started at `birth`: none once that process has
    /// ended (the pid may be another process's by now), and none for a process outside this namespace.
    pub fn sees(&self, pid: u32, birth: u64) -> Option<u32> {
        let alive = || started(pid) == Some(birth);
        match *self {
            PidNamespace::Reading => alive().then_some(pid),
            PidNamespace::Nested {
                depth,
                identity: own,
            } => {
                let pids = nspid(pid).filter(|_| alive())?;
                let above = pids.len().checked_sub(1 + depth)?;
                let namespace = ancestor(namespace_file(pid)?, above)?;
                let seen = pids.get(depth).copied();
                seen.filter(|_| identity(&namespace) == Some(own) && alive())
            }
        }
    }
}

fn namespace_file(pid: u32) -> Option<File> {
    File::open(format!("/proc/{pid}/ns/pid")).ok()
}

/// The namespace `levels` above the one `namespace` refers to.
fn ancestor(namespace: File, levels: usize) -> Option<File> {
    (0..levels).try_fold(namespace, |namespace, _| {
        // SAFETY: NS_GET_PARENT on a namespace descriptor returns a new descriptor, or -1.
        let parent = unsafe { libc::ioctl(namespace.as_raw_fd(), NS_GET_PARENT as _) };
        // SAFETY: a descriptor the kernel just opened for this call, owned by nothing else.
        (parent >= 0).then(|| unsafe { File::from_raw_fd(parent) })
    })
}

fn identity(namespace: &File) -> Option<(u64, u64)> {
    namespace.metadata().ok().map(|m| (m.dev(), m.ino()))
}

/// pid -> parent pid, from `/proc/<pid>/stat`.
pub fn parents() -> HashMap<u32, u32> {
    processes().parents
}

/// Every process's parent, start time, resident memory and CPU ticks, each read from one pass of its stat file,
/// so a process's place in the tree and its resource counters belong to the same process.
#[derive(Debug, Default)]
pub struct Processes {
    pub parents: HashMap<u32, u32>,
    pub births: HashMap<u32, u64>,
    pub rss_bytes: HashMap<u32, u64>,
    pub cpu_ticks: HashMap<u32, u64>,
}

/// System page size in bytes (`_SC_PAGESIZE`).
pub fn page_size() -> u64 {
    // SAFETY: sysconf(_SC_PAGESIZE) is thread-safe and returns > 0 on Linux.
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if n > 0 { n as u64 } else { 4096 }
}

/// Kernel scheduler clock ticks per second (`_SC_CLK_TCK`).
pub fn clk_tck() -> f64 {
    // SAFETY: sysconf(_SC_CLK_TCK) is thread-safe and returns > 0 on Linux.
    let n = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if n > 0 { n as f64 } else { 100.0 }
}

/// Linux `SCHED_IDLE` scheduling policy number (`/proc/<pid>/stat` field 41).
pub const SCHED_IDLE_POLICY: u32 = 5;

/// One user-space process row captured from a lightweight full `/proc/<pid>/stat` scan.
#[derive(Debug, Clone)]
pub struct HostCpuProc {
    pub pid: u32,
    pub ppid: u32,
    pub birth: u64,
    pub cpu_ticks: u64,
    pub nice: i32,
    pub policy: u32,
    pub num_threads: u64,
    pub comm: String,
}

/// Periodic host-wide CPU snapshot used by the `NI <= 0` starvation watchman.
#[derive(Debug, Clone, Default)]
pub struct HostCpuSnapshot {
    pub procs: Vec<HostCpuProc>,
    pub parents: HashMap<u32, u32>,
    pub births: HashMap<u32, u64>,
    pub clk_tck: f64,
}

/// Thread-level CPU tick breakdown for a multi-threaded process whose main thread is `NI <= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskCpuBreakdown {
    /// Cumulative `utime + stime` across live threads with `nice <= 0 && policy != SCHED_IDLE`.
    pub un_niced_ticks: u64,
    /// Cumulative `utime + stime` across all live threads in `/proc/<pid>/task`.
    pub total_ticks: u64,
    /// True when at least one live thread runs with `nice > 0` or `SCHED_IDLE`.
    pub has_niced_or_idle_threads: bool,
}

/// Parses `(comm, ppid, birth, utime + stime, nice, num_threads, policy)` from one `/proc/<pid>/stat` line.
fn parse_host_cpu_stat(stat: &str) -> Option<(&str, u32, u64, u64, i32, u64, u32)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    if close <= open {
        return None;
    }
    let comm = &stat[open + 1..close];
    let tail = stat.get(close + 2..)?;
    let mut fields = tail.split_whitespace();
    // Fields after `(comm) `: 0=state, 1=ppid, 11=utime, 12=stime, 16=nice, 17=num_threads, 19=starttime, 38=policy.
    let ppid: u32 = fields.nth(1)?.parse().ok()?;
    let utime: u64 = fields.nth(9)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    let nice: i32 = fields.nth(3)?.parse().ok()?;
    let num_threads: u64 = fields.next()?.parse::<i64>().ok()?.max(1) as u64;
    let birth: u64 = fields.nth(1)?.parse().ok()?;
    let policy: u32 = fields.nth(18).and_then(|v| v.parse().ok()).unwrap_or(0);
    Some((
        comm,
        ppid,
        birth,
        utime.saturating_add(stime),
        nice,
        num_threads,
        policy,
    ))
}

/// Reads `/proc/<pid>/stat` for every numeric PID in `/proc` using reusable buffers, returning
/// complete host parent/birth maps plus user-space process CPU ticks, nice value, policy, and thread count.
pub fn host_cpu_snapshot() -> HostCpuSnapshot {
    use std::fmt::Write as _;
    let mut out = HostCpuSnapshot {
        clk_tck: clk_tck(),
        ..HostCpuSnapshot::default()
    };
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return out;
    };
    let mut path = String::with_capacity(48);
    let mut buffer = Vec::with_capacity(4096);
    for e in dir.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
            continue;
        };
        path.clear();
        let _ = write!(path, "/proc/{pid}/stat");
        let Ok(read) = read_proc_line(std::path::Path::new(path.as_str()), &mut buffer) else {
            continue;
        };
        let Ok(stat) = std::str::from_utf8(read) else {
            continue;
        };
        let Some((comm, ppid, birth, cpu_ticks, nice, num_threads, policy)) =
            parse_host_cpu_stat(stat)
        else {
            continue;
        };
        out.parents.insert(pid, ppid);
        out.births.insert(pid, birth);
        // Skip kernel threads (`kthreadd` PID 2 and its children).
        if pid != 2 && ppid != 2 {
            out.procs.push(HostCpuProc {
                pid,
                ppid,
                birth,
                cpu_ticks,
                nice,
                policy,
                num_threads,
                comm: comm.to_string(),
            });
        }
    }
    out
}

/// Inspects `/proc/<pid>/task/*/stat` to separate un-niced (`nice <= 0 && policy != SCHED_IDLE`)
/// threads from `nice > 0` or `SCHED_IDLE` worker threads.
pub fn task_cpu_breakdown(pid: u32) -> Option<TaskCpuBreakdown> {
    use std::fmt::Write as _;
    let dir = std::fs::read_dir(format!("/proc/{pid}/task")).ok()?;
    let mut path = String::with_capacity(64);
    let mut buffer = Vec::with_capacity(4096);
    let mut parsed = 0usize;
    let mut un_niced_ticks = 0u64;
    let mut total_ticks = 0u64;
    let mut has_niced_or_idle_threads = false;
    for entry in dir.flatten() {
        let tid_os = entry.file_name();
        let Some(tid_str) = tid_os.to_str() else {
            continue;
        };
        if !tid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        path.clear();
        let _ = write!(path, "/proc/{pid}/task/{tid_str}/stat");
        let Ok(read) = read_proc_line(std::path::Path::new(path.as_str()), &mut buffer) else {
            continue;
        };
        let Ok(stat) = std::str::from_utf8(read) else {
            continue;
        };
        let Some((_, _, _, ticks, nice, _, policy)) = parse_host_cpu_stat(stat) else {
            continue;
        };
        parsed += 1;
        total_ticks = total_ticks.saturating_add(ticks);
        if nice > 0 || policy == SCHED_IDLE_POLICY {
            has_niced_or_idle_threads = true;
        } else {
            un_niced_ticks = un_niced_ticks.saturating_add(ticks);
        }
    }
    (parsed > 0).then_some(TaskCpuBreakdown {
        un_niced_ticks,
        total_ticks,
        has_niced_or_idle_threads,
    })
}

pub fn processes() -> Processes {
    let mut out = Processes::default();
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return out;
    };
    let page = page_size();
    let mut path = String::with_capacity(48);
    let mut buffer = Vec::with_capacity(4096);
    for e in dir.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
            continue;
        };
        if let Ok((ppid, birth, cpu_ticks, rss_pages, _)) = stat_into(pid, &mut path, &mut buffer) {
            out.parents.insert(pid, ppid);
            out.births.insert(pid, birth);
            out.cpu_ticks.insert(pid, cpu_ticks);
            out.rss_bytes.insert(pid, rss_pages.saturating_mul(page));
        }
    }
    out
}

/// True when the running kernel exposes `/proc/<pid>/task/<tid>/children` (`CONFIG_PROC_CHILDREN`).
fn proc_children_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: SYS_gettid always returns the current thread ID on Linux.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        if tid <= 0 {
            return false;
        }
        File::open(format!("/proc/self/task/{tid}/children")).is_ok()
    })
}

/// Read child PIDs from `/proc/<pid>/task/*/children`, appending to `out`.
/// When `num_threads == 1`, reads `/proc/<pid>/task/<pid>/children` directly without opening the
/// `/proc/<pid>/task` directory (halving syscalls for single-threaded processes).
/// Returns `Ok(())` on success (including `ENOENT`/`ESRCH` for exiting processes),
/// or `Err(())` if a permission or kernel error prevents targeted traversal (caller falls back
/// to a full `/proc` walk).
fn append_children(
    pid: u32,
    num_threads: u64,
    path: &mut String,
    buffer: &mut Vec<u8>,
    out: &mut Vec<u32>,
    budget: &mut usize,
) -> Result<(), ()> {
    use std::fmt::Write as _;
    if num_threads <= 1 {
        if *budget == 0 {
            return Err(());
        }
        *budget -= 1;
        path.clear();
        let _ = write!(path, "/proc/{pid}/task/{pid}/children");
        match read_whole(std::path::Path::new(path.as_str()), buffer) {
            Ok(bytes) => {
                if let Ok(text) = std::str::from_utf8(bytes) {
                    for tok in text.split_whitespace() {
                        if let Ok(child) = tok.parse::<u32>() {
                            out.push(child);
                        }
                    }
                }
                return Ok(());
            }
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOENT | libc::ESRCH)) => return Ok(()),
            Err(_) => return Err(()),
        }
    }
    path.clear();
    let _ = write!(path, "/proc/{pid}/task");
    let dir = match std::fs::read_dir(path.as_str()) {
        Ok(d) => d,
        Err(e) if matches!(e.raw_os_error(), Some(libc::ENOENT | libc::ESRCH)) => return Ok(()),
        Err(_) => return Err(()),
    };
    for entry in dir.flatten() {
        if *budget == 0 {
            return Err(());
        }
        *budget -= 1;
        let tid_os = entry.file_name();
        let Some(tid_str) = tid_os.to_str() else {
            continue;
        };
        path.clear();
        let _ = write!(path, "/proc/{pid}/task/{tid_str}/children");
        match read_whole(std::path::Path::new(path.as_str()), buffer) {
            Ok(bytes) => {
                if let Ok(text) = std::str::from_utf8(bytes) {
                    for tok in text.split_whitespace() {
                        if let Ok(child) = tok.parse::<u32>() {
                            out.push(child);
                        }
                    }
                }
            }
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOENT | libc::ESRCH)) => {}
            Err(_) => return Err(()),
        }
    }
    Ok(())
}

/// Targeted `/proc` snapshot covering:
/// 1. Every live descendant of every PID in `roots` (plus this daemon's own process tree, so
///    [`job_tree`] excludes daemon helpers identically to [`processes`]), discovered via
///    `/proc/<pid>/task/*/children`.
/// 2. Every PID in `extra_pids` and its parent chain up to PID 1 (for GPU process attribution).
///
/// Falls back seamlessly to a full [`processes`] walk if `/proc/*/task/*/children` is unavailable,
/// unreadable, or exceeds the task-read budget.
pub fn processes_for(roots: &[u32], extra_pids: &[u32]) -> Processes {
    if roots.is_empty() && extra_pids.is_empty() {
        return Processes::default();
    }
    if !proc_children_available() {
        return processes();
    }
    let Some(targeted) = try_processes_for(roots, extra_pids) else {
        return processes();
    };
    targeted
}

/// Lightweight `/proc` snapshot for high-frequency GPU polls: reads only `/proc/<pid>/stat` for each
/// PID in `roots` and the upward ancestor chain of each PID in `extra_pids` (no `/task/*/children`
/// enumeration). Sufficient for GPU process attribution, policing, watchman, and root liveness checks
/// between slower 1 Hz full host-tree walks.
pub fn processes_for_fast(roots: &[u32], extra_pids: &[u32]) -> Processes {
    const MAX_ANCESTOR_DEPTH: usize = 64;

    if roots.is_empty() && extra_pids.is_empty() {
        return Processes::default();
    }
    let mut out = Processes::default();
    let page = page_size();
    let mut path = String::with_capacity(48);
    let mut buffer = Vec::with_capacity(4096);
    let mut visited: HashSet<u32> = HashSet::with_capacity(roots.len() + extra_pids.len() * 4);

    for &root in roots {
        if root == 0 || !visited.insert(root) {
            continue;
        }
        if let Ok((ppid, birth, cpu_ticks, rss_pages, _)) = stat_into(root, &mut path, &mut buffer) {
            out.parents.insert(root, ppid);
            out.births.insert(root, birth);
            out.cpu_ticks.insert(root, cpu_ticks);
            out.rss_bytes.insert(root, rss_pages.saturating_mul(page));
        }
    }

    for &start_pid in extra_pids {
        let mut cur = start_pid;
        for _ in 0..MAX_ANCESTOR_DEPTH {
            if cur == 0 || !visited.insert(cur) {
                break;
            }
            match stat_into(cur, &mut path, &mut buffer) {
                Ok((ppid, birth, cpu_ticks, rss_pages, _)) => {
                    out.parents.insert(cur, ppid);
                    out.births.insert(cur, birth);
                    out.cpu_ticks.insert(cur, cpu_ticks);
                    out.rss_bytes.insert(cur, rss_pages.saturating_mul(page));
                    if ppid <= 1 || ppid == cur {
                        break;
                    }
                    cur = ppid;
                }
                Err(_) => break,
            }
        }
    }

    out
}

fn try_processes_for(roots: &[u32], extra_pids: &[u32]) -> Option<Processes> {
    const MAX_TASK_READS: usize = 2048;
    const MAX_ANCESTOR_DEPTH: usize = 64;

    let mut out = Processes::default();
    let page = page_size();
    let mut path = String::with_capacity(64);
    let mut buffer = Vec::with_capacity(4096);
    let mut visited: HashSet<u32> = HashSet::new();
    let mut stack: Vec<u32> = Vec::with_capacity(roots.len() + 8);
    let mut children_buf: Vec<u32> = Vec::new();
    let mut budget = MAX_TASK_READS;

    for &root in roots {
        if visited.insert(root) {
            stack.push(root);
        }
    }
    let own = std::process::id();
    if visited.insert(own) {
        stack.push(own);
    }

    while let Some(pid) = stack.pop() {
        if let Ok((ppid, birth, cpu_ticks, rss_pages, num_threads)) =
            stat_into(pid, &mut path, &mut buffer)
        {
            out.parents.insert(pid, ppid);
            out.births.insert(pid, birth);
            out.cpu_ticks.insert(pid, cpu_ticks);
            out.rss_bytes.insert(pid, rss_pages.saturating_mul(page));
            children_buf.clear();
            append_children(
                pid,
                num_threads,
                &mut path,
                &mut buffer,
                &mut children_buf,
                &mut budget,
            )
            .ok()?;
            for &child in &children_buf {
                if visited.insert(child) {
                    stack.push(child);
                }
            }
        }
    }

    for &start_pid in extra_pids {
        let mut cur = start_pid;
        for _ in 0..MAX_ANCESTOR_DEPTH {
            if cur == 0 || !visited.insert(cur) {
                break;
            }
            match stat_into(cur, &mut path, &mut buffer) {
                Ok((ppid, birth, cpu_ticks, rss_pages, _)) => {
                    out.parents.insert(cur, ppid);
                    out.births.insert(cur, birth);
                    out.cpu_ticks.insert(cur, cpu_ticks);
                    out.rss_bytes.insert(cur, rss_pages.saturating_mul(page));
                    if ppid <= 1 || ppid == cur {
                        break;
                    }
                    cur = ppid;
                }
                Err(_) => break,
            }
        }
    }

    Some(out)
}

/// Parent links along the upward ancestor chain of each PID in `pids`, without scanning `/proc`.
pub fn ancestors_of(pids: &[u32]) -> HashMap<u32, u32> {
    const MAX_DEPTH: usize = 64;
    let mut parents = HashMap::with_capacity(pids.len().saturating_mul(4));
    if pids.is_empty() {
        return parents;
    }
    let mut path = String::with_capacity(48);
    let mut buffer = Vec::with_capacity(4096);
    for &start_pid in pids {
        let mut cur = start_pid;
        for _ in 0..MAX_DEPTH {
            if cur == 0 || parents.contains_key(&cur) {
                break;
            }
            match stat_into(cur, &mut path, &mut buffer) {
                Ok((ppid, _, _, _, _)) => {
                    parents.insert(cur, ppid);
                    if ppid <= 1 || ppid == cur {
                        break;
                    }
                    cur = ppid;
                }
                Err(_) => break,
            }
        }
    }
    parents
}

/// True when `pid` is `root` or a descendant of `root` in `parents`, and is NOT in `exclude`'s
/// process tree. Equivalent to `job_tree(root, full_parents).contains(&pid)` when `parents`
/// contains the ancestor chain of `pid` (as returned by [`ancestors_of`]).
pub fn is_job_descendant(pid: u32, root: u32, exclude: u32, parents: &HashMap<u32, u32>) -> bool {
    const MAX_DEPTH: usize = 64;
    let mut cur = pid;
    let mut saw_root = false;
    for _ in 0..MAX_DEPTH {
        if cur == exclude {
            return false;
        }
        if cur == root {
            saw_root = true;
        }
        let Some(&ppid) = parents.get(&cur) else {
            break;
        };
        if ppid == 0 || ppid == cur {
            break;
        }
        cur = ppid;
    }
    saw_root
}

/// Why a process's fact could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unread {
    /// Proven: the kernel answered ESRCH or ENOENT for the process, or its pid now names a process of another birth.
    Gone,
    /// Any other failure, naming where it happened.
    Failed(String),
}

/// The one classification of an errno met while reading a process: only ESRCH and ENOENT prove it gone.
fn unread(at: &str, error: std::io::Error) -> Unread {
    match error.raw_os_error() {
        Some(libc::ESRCH | libc::ENOENT) => Unread::Gone,
        _ => Unread::Failed(format!("{at}: {error}")),
    }
}

/// The whole of the file at `path`, read into `buffer`: one read takes a /proc file whole and one finds its end, where
/// `fs::read_to_string` asks its size and then probes the unknown size of a /proc file in small growing reads.
pub fn read_whole<'b>(path: &std::path::Path, buffer: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
    use std::io::Read;
    let mut file = File::open(path)?;
    let mut filled = 0;
    loop {
        if filled == buffer.len() {
            buffer.resize((2 * buffer.len()).max(4096), 0);
        }
        match file.read(&mut buffer[filled..]) {
            Ok(0) => return Ok(&buffer[..filled]),
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Single-read fast path for single-line `/proc/<pid>/stat` files: Linux `single_open` returns the
/// complete line ending in `\n` in one `read(2)` when the buffer is large enough, halving syscall
/// overhead compared to probing for EOF. Falls back to reading until EOF if the line fills the
/// buffer or does not end in `\n`.
pub(crate) fn read_proc_line<'b>(path: &std::path::Path, buffer: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
    use std::io::Read;
    if buffer.len() < 4096 {
        buffer.resize(4096, 0);
    }
    let mut file = File::open(path)?;
    let mut filled = 0;
    loop {
        if filled == buffer.len() {
            buffer.resize(2 * buffer.len(), 0);
        }
        match file.read(&mut buffer[filled..]) {
            Ok(0) => return Ok(&buffer[..filled]),
            Ok(read) => {
                filled += read;
                if filled < buffer.len() && buffer[filled - 1] == b'\n' {
                    return Ok(&buffer[..filled]);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// The parent, start time, CPU ticks (`utime + stime`), RSS pages, and thread count of `pid`,
/// reusing caller-owned `path` and `buffer` with no per-PID heap allocations.
fn stat_into(pid: u32, path: &mut String, buffer: &mut Vec<u8>) -> Result<(u32, u64, u64, u64, u64), Unread> {
    use std::fmt::Write as _;
    path.clear();
    let _ = write!(path, "/proc/{pid}/stat");
    let read = read_proc_line(std::path::Path::new(path.as_str()), buffer).map_err(|error| unread(path, error))?;
    let stat = std::str::from_utf8(read).map_err(|error| Unread::Failed(format!("{path}: {error}")))?;
    let tail = stat
        .rfind(')')
        .and_then(|end| stat.get(end + 2..))
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let mut fields = tail.split_whitespace();
    // Fields after `(comm) `: 0=state, 1=ppid, 11=utime, 12=stime, 17=num_threads, 19=starttime, 21=rss (pages).
    let ppid: u32 = fields
        .nth(1)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let utime: u64 = fields
        .nth(9)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let stime: u64 = fields
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let num_threads: u64 = fields
        .nth(4)
        .and_then(|v| v.parse::<i64>().ok())
        .map(|n| n.max(1) as u64)
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let birth: u64 = fields
        .nth(1)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    let rss_pages: u64 = fields
        .nth(1)
        .and_then(|v| v.parse::<i64>().ok())
        .map(|pages| pages.max(0) as u64)
        .ok_or_else(|| Unread::Failed(format!("{path}: unparsable")))?;
    Ok((ppid, birth, utime.saturating_add(stime), rss_pages, num_threads))
}

/// What `parse` takes from the fields of `/proc/<pid>/stat` after its command name, its state first, from one read.
fn stat_fields<T>(pid: u32, parse: impl FnOnce(&[&str]) -> Option<T>) -> Result<T, Unread> {
    let at = format!("/proc/{pid}/stat");
    let mut buffer = Vec::new();
    let read = read_whole(std::path::Path::new(&at), &mut buffer).map_err(|error| unread(&at, error))?;
    let stat = std::str::from_utf8(read).map_err(|error| Unread::Failed(format!("{at}: {error}")))?;
    let fields: Option<Vec<&str>> = stat.rfind(')').and_then(|end| stat.get(end + 2..)).map(|tail| tail.split_whitespace().collect());
    fields.and_then(|fields| parse(&fields)).ok_or_else(|| Unread::Failed(format!("{at}: unparsable")))
}

/// The parent and the start time of `pid`, from one read of `/proc/<pid>/stat`.
fn stat(pid: u32) -> Result<(u32, u64), Unread> {
    stat_fields(pid, |fields| Some((fields.get(1)?.parse().ok()?, fields.get(19)?.parse().ok()?)))
}

/// The start time of `pid` while it is not a zombie, from one read of `/proc/<pid>/stat`: what `started` and `alive`
/// together answer.
pub fn living(pid: u32) -> Option<u64> {
    stat_fields(pid, |fields| Some((!zombie(fields), fields.get(19)?.parse::<u64>().ok()?)))
        .ok()
        .and_then(|(living, birth)| living.then_some(birth))
}

fn zombie(fields: &[&str]) -> bool {
    fields.first().is_some_and(|state| state.starts_with('Z'))
}

/// The parent and the start time of `pid`, from one read of `/proc/<pid>/stat`.
fn lineage(pid: u32) -> Option<(u32, u64)> {
    stat(pid).ok()
}

/// The parent pid and kernel start ticks of `pid`, read together from `/proc/<pid>/stat`.
pub fn parent_and_birth(pid: u32) -> Option<(u32, u64)> {
    lineage(pid)
}

pub fn parent(pid: u32) -> Option<u32> {
    lineage(pid).map(|(parent, _)| parent)
}

/// `NSpid:` of `/proc/<pid>/status`: the pid in each namespace, outermost first.
pub fn nspid(pid: u32) -> Option<Vec<u32>> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find(|l| l.starts_with("NSpid:"))?;
    line["NSpid:".len()..]
        .split_whitespace()
        .map(|p| p.parse().ok())
        .collect()
}

/// `VmHWM:` of `/proc/<pid>/status`: the largest resident set the process has had, in bytes.
pub fn high_water(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: u64 = line["VmHWM:".len()..].split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

/// What one read of `/proc/<pid>/status` counts of a process, in bytes: kernel counters, no page-table walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resident {
    /// `RssAnon:`, its resident anonymous pages, each counted whole however many processes share it.
    pub anonymous: u64,
    /// `VmHWM:`, the largest resident set it has had.
    pub high_water: u64,
}

/// The resident counters of `pid`; none for a process gone or without an address space.
pub fn resident(pid: u32) -> Option<Resident> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = status.lines().find(|l| l.starts_with(name))?;
        line[name.len()..].split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
    };
    Some(Resident { anonymous: field("RssAnon:")?, high_water: field("VmHWM:")? })
}

/// `Pss_Anon:` of `/proc/<pid>/smaps_rollup`, in bytes: its anonymous pages, a page its sharers share divided between
/// them. The kernel walks the process's page tables for it, a cost that grows with its resident set.
pub fn proportional_anonymous(pid: u32) -> Option<u64> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).ok()?;
    let kib: u64 = text.lines().find_map(|line| line.strip_prefix("Pss_Anon:")?.split_whitespace().next()?.parse().ok())?;
    kib.checked_mul(1024)
}

/// When the running system booted, in whole seconds since the Unix epoch: `btime` of `/proc/stat`.
pub fn booted_at() -> Option<u64> {
    std::fs::read_to_string("/proc/stat").ok()?.lines().find_map(|line| line.strip_prefix("btime ")?.trim().parse().ok())
}

/// Host pid of `parent`'s child whose innermost pid is `inner`.
pub fn child_by_inner_pid(parent: u32, inner: u32) -> Option<u32> {
    parents()
        .into_iter()
        .filter(|(_, p)| *p == parent)
        .map(|(pid, _)| pid)
        .find(|pid| nspid(*pid).and_then(|v| v.last().copied()) == Some(inner))
}

/// `root` and all its descendants.
pub fn tree(root: u32, parents: &HashMap<u32, u32>) -> HashSet<u32> {
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for (pid, ppid) in parents {
        children.entry(*ppid).or_default().push(*pid);
    }
    let mut out = HashSet::new();
    let mut stack = vec![root];
    while let Some(p) = stack.pop() {
        if out.insert(p) {
            stack.extend(children.get(&p).into_iter().flatten().copied());
        }
    }
    out
}

pub fn alive(pid: u32) -> bool {
    stat_fields(pid, |fields| Some(!zombie(fields))).unwrap_or(false)
}

pub fn username(uid: u32) -> Option<String> {
    let mut buf = vec![0u8; 4096];
    let mut pw: libc::passwd = unsafe { std::mem::zeroed() };
    let mut result: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: getpwuid_r with a caller-owned buffer.
    let rc = unsafe {
        libc::getpwuid_r(
            uid,
            &mut pw,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut result,
        )
    };
    if rc != 0 || result.is_null() {
        return None;
    }
    // SAFETY: pw_name points into buf, NUL-terminated.
    let name = unsafe { std::ffi::CStr::from_ptr(pw.pw_name) };
    Some(name.to_string_lossy().into_owned())
}

/// Linux starttime is stable for one process, including across daemon restarts.
pub fn started(pid: u32) -> Option<u64> {
    lineage(pid).map(|(_, birth)| birth)
}

/// Kill a verified process tree using pidfds, never reused integer PIDs.
pub fn terminate_tree(root: u32, birth: u64, sig: i32) -> Result<(), String> {
    use std::os::fd::OwnedFd;
    if started(root) != Some(birth) {
        return Ok(());
    }
    let parents = parents();
    let mut targets = Vec::new();
    for pid in job_tree(root, &parents) {
        let before = started(pid);
        let raw = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if raw < 0 {
            continue;
        }
        let descriptor = unsafe { OwnedFd::from_raw_fd(raw as i32) };
        if before.is_some() && before == started(pid) && started(root) == Some(birth) {
            targets.push(descriptor);
        }
    }
    for descriptor in targets {
        let rc = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                descriptor.as_raw_fd(),
                sig,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        if rc < 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
            return Err(std::io::Error::last_os_error().to_string());
        }
    }
    Ok(())
}

/// The manager and its helpers never belong to a submitted job's GPU tree.
pub fn job_tree(root: u32, parents: &HashMap<u32, u32>) -> HashSet<u32> {
    let mut owned = tree(root, parents);
    for pid in tree(std::process::id(), parents) {
        owned.remove(&pid);
    }
    owned
}

/// A process as it was recorded: its pid and its start time, which no later process given the same pid shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    pub birth: u64,
}

impl Process {
    /// The process `pid` names as this reads it, or why it cannot be read.
    pub fn read(pid: u32) -> Result<Process, Unread> {
        stat(pid).map(|(_, birth)| Process { pid, birth })
    }

    /// The process `pid` names as this reads it.
    pub fn now(pid: u32) -> Option<Process> {
        Process::read(pid).ok()
    }

    /// Whether its pid still names it.
    fn named(&self) -> bool {
        started(self.pid) == Some(self.birth)
    }

    /// Whether it still runs: its pid names it on both sides of the read that finds it has not ended, so that read
    /// was of this process.
    pub fn running(&self) -> bool {
        self.named() && alive(self.pid) && self.named()
    }

    /// A descriptor that refers to this process alone until it is waited for: opened before its pid is read to
    /// still name this birth, so it never refers to a later process given the same pid (Gone when it does).
    pub fn open(&self) -> Result<Pidfd, Unread> {
        let opened = pidfd_open(self.pid)?;
        let (_, birth) = stat(self.pid)?;
        (birth == self.birth).then_some(opened).ok_or(Unread::Gone)
    }

    /// A descriptor for this process, as `open` gives it.
    pub fn pidfd(&self) -> Option<Pidfd> {
        self.open().ok()
    }

    /// Its `0::` cgroup path: `open`, then the read of /proc/<pid>/cgroup, then `exists` through the descriptor. A pid
    /// cannot be reused while the process the descriptor refers to exists, zombie included, so the read was of it.
    pub fn cgroup(&self) -> Result<String, Unread> {
        let pidfd = self.open()?;
        let at = format!("/proc/{}/cgroup", self.pid);
        let lines = std::fs::read_to_string(&at).map_err(|error| unread(&at, error))?;
        let path = lines
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .map(str::to_owned)
            .ok_or_else(|| Unread::Failed(format!("{at}: no unified cgroup")))?;
        pidfd.exists()?;
        Ok(path)
    }

    /// Sends `sig` to this process alone; false once it has been waited for, whichever process its pid names by then.
    pub fn signal(&self, sig: i32) -> bool {
        self.pidfd().is_some_and(|pidfd| pidfd.signal(sig))
    }
}

/// A descriptor for whatever process `pid` names now.
fn pidfd_open(pid: u32) -> Result<Pidfd, Unread> {
    // SAFETY: pidfd_open returns a new descriptor, or -1.
    let raw = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    (raw >= 0)
        // SAFETY: a descriptor the kernel just opened for this call, owned by nothing else.
        .then(|| Pidfd {
            descriptor: unsafe { std::os::fd::OwnedFd::from_raw_fd(raw as i32) },
            pid,
        })
        .ok_or_else(|| unread(&format!("pidfd_open({pid})"), std::io::Error::last_os_error()))
}

/// A descriptor for one process (pidfd_open(2)): what is sent through it reaches that process, or the process group
/// it leads, and never a later process given the same pid.
pub struct Pidfd {
    descriptor: std::os::fd::OwnedFd,
    /// The pid the process had when the descriptor was obtained, which the descriptor's errors name.
    pid: u32,
}

impl Pidfd {
    /// Sends `sig` to the process; false once it has been waited for.
    pub fn signal(&self, sig: i32) -> bool {
        self.send(sig, 0).is_ok()
    }

    /// Sends `sig` to the process group the process leads: the group it created, which its members keep after it
    /// has ended. False when it leads none or none of the group is left.
    pub fn signal_group(&self, sig: i32) -> bool {
        self.send(sig, libc::PIDFD_SIGNAL_PROCESS_GROUP).is_ok()
    }

    /// Whether the process still exists (a zombie does): Gone on ESRCH, Failed on any other error.
    pub fn exists(&self) -> Result<(), Unread> {
        self.send(0, 0).map_err(|error| unread(&format!("pidfd_send_signal({}, 0)", self.pid), error))
    }

    fn send(&self, sig: i32, scope: libc::c_uint) -> std::io::Result<()> {
        // SAFETY: pidfd_send_signal on a descriptor this value owns, with no siginfo.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.descriptor.as_raw_fd(),
                sig,
                std::ptr::null::<libc::siginfo_t>(),
                scope,
            )
        };
        (rc == 0).then_some(()).ok_or_else(std::io::Error::last_os_error)
    }
}

/// The process at the other end of a connected Unix socket: a descriptor for it, which holds the pid the descriptor
/// named when it was obtained, or why none was obtained.
pub struct Peer(Result<Pidfd, Unread>);

impl Peer {
    /// `SO_PEERPIDFD` of `socket`, then the descriptor's `Pid:` from `/proc/self/fdinfo/<fd>`: Gone on ESRCH or on
    /// `Pid: -1` (a peer already reaped), Failed on any other error and on `Pid: 0` (a peer outside this pid
    /// namespace).
    pub fn of(socket: std::os::fd::BorrowedFd<'_>) -> Peer {
        Peer(Self::obtained(socket))
    }

    fn obtained(socket: std::os::fd::BorrowedFd<'_>) -> Result<Pidfd, Unread> {
        let mut raw: libc::c_int = -1;
        let mut length = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        // SAFETY: getsockopt into a caller-owned int of the length it is given.
        let rc = unsafe {
            libc::getsockopt(
                socket.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERPIDFD,
                (&mut raw as *mut libc::c_int).cast(),
                &mut length,
            )
        };
        let descriptor = (rc == 0)
            // SAFETY: a descriptor the kernel just opened for this call, owned by nothing else.
            .then(|| unsafe { std::os::fd::OwnedFd::from_raw_fd(raw) })
            .ok_or_else(|| unread("SO_PEERPIDFD", std::io::Error::last_os_error()))?;
        let at = format!("/proc/self/fdinfo/{}", descriptor.as_raw_fd());
        let fdinfo = std::fs::read_to_string(&at).map_err(|error| unread(&at, error))?;
        let pid: i64 = fdinfo
            .lines()
            .find_map(|line| line.strip_prefix("Pid:"))
            .and_then(|pid| pid.trim().parse().ok())
            .ok_or_else(|| Unread::Failed(format!("{at}: no Pid: line")))?;
        match pid {
            -1 => Err(Unread::Gone),
            named => u32::try_from(named)
                .ok()
                .filter(|pid| *pid > 0)
                .map(|pid| Pidfd { descriptor, pid })
                .ok_or_else(|| Unread::Failed(format!("{at}: Pid: {named}, a process outside this pid namespace"))),
        }
    }

    /// The sender: the acquisition's error, or its birth read from /proc/<pid>/stat and then `Pidfd::exists` through
    /// the descriptor. A pid cannot be reused while the descriptor's process exists, zombie included, so the birth
    /// read was the sender's.
    pub fn process(&self) -> Result<Process, Unread> {
        let pidfd = self.0.as_ref().map_err(Unread::clone)?;
        let process = Process::read(pidfd.pid)?;
        pidfd.exists()?;
        Ok(process)
    }
}

#[cfg(test)]
impl Peer {
    /// pidfd_open(pid): the kernel object SO_PEERPIDFD gives, as a connection takes it at accept; ESRCH: Gone.
    pub fn opened(pid: u32) -> Peer {
        Peer(pidfd_open(pid))
    }

    pub fn failed(unread: Unread) -> Peer {
        Peer(Err(unread))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    /// A file is read whole whatever the buffer held before and however many reads it takes.
    #[test]
    fn a_file_is_read_whole_into_a_reused_buffer() {
        let directory = std::env::temp_dir().join(format!("procs-read-whole-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("file");
        let long: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &long).unwrap();
        let mut buffer = Vec::new();
        assert_eq!(read_whole(&path, &mut buffer).unwrap(), &long[..], "(a) longer than the first buffer");
        std::fs::write(&path, b"short").unwrap();
        assert_eq!(read_whole(&path, &mut buffer).unwrap(), b"short", "(b) none of the longer content remains");
        let own = read_whole(std::path::Path::new("/proc/self/stat"), &mut buffer).unwrap().to_vec();
        assert!(own.starts_with(format!("{} (", std::process::id()).as_bytes()), "(c) a /proc file");
        assert!(read_whole(&directory.join("missing"), &mut buffer).is_err(), "(d) a missing file is an error");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// A process lives with its birth until it is a zombie; one gone, or a pid never used, lives with none.
    #[test]
    fn a_process_lives_with_its_birth_until_it_is_a_zombie() {
        let own = std::process::id();
        assert_eq!(living(own), started(own), "(a) this process");
        assert!(living(own).is_some());
        let mut child = Command::new("true").spawn().unwrap();
        let pid = child.id();
        let birth = started(pid).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while alive(pid) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!((alive(pid), started(pid)), (false, Some(birth)), "(b) an unreaped exit is a zombie");
        assert_eq!(living(pid), None, "(b) a zombie does not live");
        child.wait().unwrap();
        assert_eq!(living(pid), None, "(c) a reaped process does not live");
        assert_eq!(living(u32::MAX), None, "(c) nor does a pid never used");
    }

    #[test]
    fn a_namespace_sees_its_own_process_while_it_lives_and_nothing_deeper_sees_it() {
        let own = std::process::id();
        let birth = started(own).unwrap();
        let namespace = PidNamespace::of(own).unwrap();
        assert_eq!(namespace, PidNamespace::Reading);
        assert_eq!(namespace.sees(own, birth), Some(own));
        assert_eq!(
            namespace.sees(own, birth + 1),
            None,
            "another process given the same pid"
        );
        let deeper = PidNamespace::Nested {
            depth: 1,
            identity: identity(&namespace_file(own).unwrap()).unwrap(),
        };
        assert_eq!(deeper.sees(own, birth), None);
        assert_eq!(namespace.sees(u32::MAX, birth), None);
    }

    #[test]
    fn the_reading_namespace_numbers_another_users_process_without_its_namespace_file() {
        let unreadable = processes().births.into_iter().find(|(pid, birth)| {
            nspid(*pid).is_some_and(|pids| pids.len() == 1)
                && matches!(
                    std::fs::read_link(format!("/proc/{pid}/ns/pid")),
                    Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied
                )
                && living(*pid) == Some(*birth)
        });
        let Some((pid, birth)) = unreadable else {
            eprintln!("no process here hides its namespace file; nothing to check");
            return;
        };
        assert_eq!(PidNamespace::of(pid), Some(PidNamespace::Reading));
        assert_eq!(PidNamespace::Reading.sees(pid, birth), Some(pid));
    }

    #[test]
    fn the_snapshot_gives_each_process_its_parent_and_start_time_together() {
        let own = std::process::id();
        let snapshot = processes();
        assert_eq!(snapshot.parents.get(&own).copied(), parent(own));
        assert_eq!(snapshot.births.get(&own).copied(), started(own));
        assert_eq!(snapshot.parents.len(), snapshot.births.len());
    }

    /// A process in a pid namespace of its own, and its pid as this process numbers it.
    fn nested() -> (Child, u32) {
        let unshared = Command::new("unshare")
            .args([
                "--user",
                "--map-root-user",
                "--pid",
                "--fork",
                "--kill-child",
                "sleep",
                "30",
            ])
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let child = parents()
                .into_iter()
                .find(|(_, parent)| *parent == unshared.id())
                .map(|(pid, _)| pid);
            match child {
                Some(pid) => return (unshared, pid),
                None if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                None => panic!("unshare started no process"),
            }
        }
    }

    fn ends_within(process: Process, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while process.running() {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }

    #[test]
    fn a_recorded_process_is_signalled_only_while_its_pid_names_it() {
        use std::os::unix::process::ExitStatusExt;
        let mut sleeper = Command::new("sleep").arg("30").spawn().unwrap();
        let recorded = Process::now(sleeper.id()).unwrap();
        let another = Process {
            birth: recorded.birth + 1,
            ..recorded
        };
        assert!(!another.running(), "another process given the same pid");
        assert!(!another.signal(libc::SIGKILL));
        assert!(sleeper.try_wait().unwrap().is_none());
        assert!(recorded.running());
        assert!(recorded.signal(libc::SIGKILL));
        assert_eq!(sleeper.wait().unwrap().signal(), Some(libc::SIGKILL));
        assert!(!recorded.running());
        assert!(!recorded.signal(libc::SIGKILL), "waited for");
    }

    /// A shell leading a group of its own, running `script`, and the process whose pid the script prints first.
    fn group_with_member(script: &str) -> (Child, Process) {
        use std::io::{BufRead, BufReader};
        use std::os::unix::process::CommandExt;
        let mut leader = Command::new("sh")
            .args(["-c", script])
            .process_group(0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(leader.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        (leader, Process::now(line.trim().parse().unwrap()).unwrap())
    }

    #[test]
    fn a_group_is_signalled_through_its_leader_even_after_the_leader_was_waited_for() {
        let (mut leader, member) = group_with_member("sleep 30 & echo $!");
        let pidfd = Process::now(leader.id()).unwrap().pidfd().unwrap();
        leader.wait().unwrap();
        assert!(!pidfd.signal(0), "the leader was waited for");
        assert!(member.running());
        assert!(pidfd.signal_group(libc::SIGKILL));
        assert!(ends_within(member, Duration::from_secs(10)));
    }

    #[test]
    fn a_process_that_leads_no_group_signals_none_and_spares_the_group_it_is_in() {
        let (mut leader, member) = group_with_member("sleep 30 & echo $!; wait");
        assert!(!member.pidfd().unwrap().signal_group(libc::SIGKILL));
        assert!(member.running());
        assert!(leader.try_wait().unwrap().is_none());
        let group = Process::now(leader.id()).unwrap().pidfd().unwrap();
        assert!(group.signal_group(libc::SIGKILL));
        leader.wait().unwrap();
        assert!(ends_within(member, Duration::from_secs(10)));
    }

    /// The `0::` line of this process's own cgroup file.
    fn own_cgroup() -> String {
        std::fs::read_to_string("/proc/self/cgroup")
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .unwrap()
            .to_owned()
    }

    #[test]
    fn a_cgroup_is_read_for_the_identity_that_holds_the_pid() {
        let mut sleeper = Command::new("sleep").arg("60").spawn().unwrap();
        let recorded = Process::read(sleeper.id()).unwrap();
        assert_eq!(recorded.cgroup(), Ok(own_cgroup()), "a child inherits its parent's cgroup");
        let another = Process {
            birth: recorded.birth + 1,
            ..recorded
        };
        assert_eq!(another.cgroup(), Err(Unread::Gone), "a birth read and found different");
        sleeper.kill().unwrap();
        sleeper.wait().unwrap();
        assert_eq!(recorded.cgroup(), Err(Unread::Gone), "ESRCH from pidfd_open");
        assert_eq!(Process::read(recorded.pid), Err(Unread::Gone), "ENOENT from the stat read");
    }

    #[test]
    fn processes_walk_reads_rss_and_cpu_ticks_alongside_parent_and_birth() {
        let pid = std::process::id();
        let all = processes();
        let (expected_ppid, expected_birth) = stat(pid).unwrap();
        assert_eq!(all.parents.get(&pid), Some(&expected_ppid));
        assert_eq!(all.births.get(&pid), Some(&expected_birth));
        let rss = all.rss_bytes.get(&pid).copied().unwrap_or(0);
        assert!(rss > 0, "current process must have non-zero RSS, got {rss}");
        assert!(all.cpu_ticks.contains_key(&pid));
    }

    #[test]
    fn targeted_processes_for_and_ancestors_of_match_full_walk_for_child_tree() {
        let mut child = Command::new("sh")
            .args(["-c", "sleep 30 & echo $!; wait"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut reader = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        std::io::BufRead::read_line(&mut reader, &mut line).unwrap();
        let grandchild: u32 = line.trim().parse().unwrap();
        let child_pid = child.id();

        let targeted = processes_for(&[child_pid], &[grandchild]);
        assert!(targeted.parents.contains_key(&child_pid));
        assert_eq!(targeted.parents.get(&grandchild), Some(&child_pid));
        assert!(targeted.births.contains_key(&child_pid));
        assert!(targeted.births.contains_key(&grandchild));
        assert!(targeted.rss_bytes.get(&child_pid).copied().unwrap_or(0) > 0);
        assert!(targeted.cpu_ticks.contains_key(&grandchild));

        // Wait briefly for `exec sleep 30` in the forked grandchild to finish swapping its `mm_struct`
        // so `/proc/<grandchild>/statm` reports non-zero RSS even under heavy parallel test load.
        let fast = {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            loop {
                let sample = processes_for_fast(&[child_pid], &[grandchild]);
                if sample.rss_bytes.get(&grandchild).copied().unwrap_or(0) > 0
                    || std::time::Instant::now() >= deadline
                {
                    break sample;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        assert_eq!(fast.parents.get(&grandchild), Some(&child_pid));
        assert!(fast.births.contains_key(&child_pid));
        assert!(fast.births.contains_key(&grandchild));
        assert!(fast.rss_bytes.get(&grandchild).copied().unwrap_or(0) > 0);

        let ancestors = ancestors_of(&[grandchild]);
        assert_eq!(ancestors.get(&grandchild), Some(&child_pid));
        // Synthetic exclude PID not in the chain (0 is never a real process).
        assert!(is_job_descendant(grandchild, child_pid, 0, &ancestors));
        assert!(is_job_descendant(child_pid, child_pid, 0, &ancestors));
        assert!(!is_job_descendant(grandchild, 999_999_999, 0, &ancestors));
        // Excluding `child_pid` itself or our test process excludes `grandchild`.
        assert!(!is_job_descendant(grandchild, child_pid, child_pid, &ancestors));
        assert!(!is_job_descendant(grandchild, child_pid, std::process::id(), &ancestors));

        // SAFETY: killing the test's own spawned grandchild and shell immediately so cleanup is instant.
        unsafe { libc::kill(grandchild as libc::c_int, libc::SIGKILL) };
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn parse_host_cpu_stat_extracts_comm_nice_threads_birth_and_policy() {
        let line = "4242 (python3 (sim)) R 1000 4242 1000 0 -1 4194304 10 0 0 0 1234 56 0 0 20 0 31 0 54668335 100000 500 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 4 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
        let parsed = parse_host_cpu_stat(line).unwrap();
        assert_eq!(parsed.0, "python3 (sim)");
        assert_eq!(parsed.1, 1000);
        assert_eq!(parsed.2, 54668335);
        assert_eq!(parsed.3, 1290);
        assert_eq!(parsed.4, 0);
        assert_eq!(parsed.5, 31);
        assert_eq!(parsed.6, 0);

        // Verify SCHED_IDLE (policy=5) and nice=19 parsing.
        let idle_line = "99 (worker) S 1 99 1 0 -1 0 0 0 0 0 100 20 0 0 39 19 4 0 77777 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 5 0\n";
        let idle = parse_host_cpu_stat(idle_line).unwrap();
        assert_eq!(idle.0, "worker");
        assert_eq!(idle.3, 120);
        assert_eq!(idle.4, 19);
        assert_eq!(idle.5, 4);
        assert_eq!(idle.6, SCHED_IDLE_POLICY);

        // Live self snapshot must include our own PID.
        let snap = host_cpu_snapshot();
        let own = std::process::id();
        assert!(snap.parents.contains_key(&own));
        assert!(snap.births.contains_key(&own));
        assert!(snap.procs.iter().any(|p| p.pid == own));
    }

    #[test]
    #[ignore = "needs a process of another user, which a build sandbox does not have; run with --ignored"]
    fn a_refused_final_check_is_failed_not_gone() {
        let init = Process::read(1).unwrap();
        assert!(init.open().is_ok(), "pidfd_open needs no permission");
        let refused = init.cgroup();
        assert_eq!(
            refused,
            Err(Unread::Failed("pidfd_send_signal(1, 0): Operation not permitted (os error 1)".into())),
            "the final check failed, and the process is not gone"
        );
    }

    #[test]
    #[ignore = "needs unprivileged user namespaces; run with --ignored"]
    fn a_nested_namespace_numbers_its_own_processes_and_a_sibling_sees_none_of_them() {
        let ((mut a, inner), (mut b, sibling)) = (nested(), nested());
        let birth = started(inner).unwrap();
        let ours = PidNamespace::of(std::process::id()).unwrap();
        assert_eq!(ours.sees(inner, birth), Some(inner));
        assert_eq!(PidNamespace::of(inner).unwrap().sees(inner, birth), Some(1));
        assert_eq!(PidNamespace::of(sibling).unwrap().sees(inner, birth), None);
        let own = std::process::id();
        assert_eq!(
            PidNamespace::of(inner)
                .unwrap()
                .sees(own, started(own).unwrap()),
            None
        );
        for unshared in [&mut a, &mut b] {
            unshared.kill().unwrap();
            unshared.wait().unwrap();
        }
    }
}
