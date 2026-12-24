//! Sampling never owns queue state and never holds a GPU grant.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::time::Duration;

/// Adaptive cadence for `compile-queue`'s background resource sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerMode {
    /// No compiles queued/running, no host-memory claims, no protections, no exclusivity, not draining.
    /// Reads only `/proc/meminfo` and `/proc/stat` every 2 s (skips `/proc/<pid>/stat` completely).
    Idle,
    /// Only already-granted host-memory claims exist (no compiles queued/running, no pending claims,
    /// no protections, no exclusivity). Walks `/proc/<pid>/stat` at 1 Hz to track granted claim RSS.
    Quiet,
    /// Active compiles, queued groups, pending claims, protections, exclusivity, or draining: 250 ms.
    Active,
}

impl SamplerMode {
    pub fn interval(self) -> Duration {
        match self {
            SamplerMode::Idle => Duration::from_secs(2),
            SamplerMode::Quiet => Duration::from_secs(1),
            SamplerMode::Active => Duration::from_millis(250),
        }
    }

    pub fn include_processes(self) -> bool {
        !matches!(self, SamplerMode::Idle)
    }
}

#[derive(Clone, Default, Debug)]
pub struct Snapshot {
    pub available: u64,
    pub capacity: u64,
    pub idle: usize,
    pub cores: Vec<usize>,
    pub processes: BTreeMap<u32, (u32, u64)>,
    pub groups: BTreeMap<u32, (u32, u64)>,
}
impl Snapshot {
    pub fn group_members(&self, leader: u32) -> Vec<(u32, u64)> {
        if leader == 0 {
            return Vec::new();
        }
        self.groups
            .iter()
            .filter(|(_, (group, _))| *group == leader)
            .map(|(&pid, &(_, birth))| (pid, birth))
            .collect()
    }

    /// The sample's processes by parent, indexed in one pass for any number of descendant queries.
    pub fn process_tree(&self) -> ProcessTree<'_> {
        let mut children: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (&pid, &(parent, _)) in &self.processes {
            children.entry(parent).or_default().push(pid);
        }
        ProcessTree { sample: self, children }
    }
}

/// A sample's process tree: a query visits only the processes it returns, never the whole table.
pub struct ProcessTree<'a> {
    sample: &'a Snapshot,
    children: BTreeMap<u32, Vec<u32>>,
}
impl ProcessTree<'_> {
    /// `roots` and every process of the sample that descends from one of them.
    pub fn descendants(&self, roots: impl IntoIterator<Item = u32>) -> BTreeSet<u32> {
        let mut owned = BTreeSet::new();
        let mut frontier: Vec<u32> = roots.into_iter().collect();
        while let Some(pid) = frontier.pop() {
            if owned.insert(pid) {
                frontier.extend(self.children.get(&pid).into_iter().flatten());
            }
        }
        owned
    }

    /// The resident memory of `roots` and their descendants, as the sample read it.
    pub fn rss(&self, roots: impl IntoIterator<Item = u32>) -> u64 {
        self.descendants(roots)
            .iter()
            .filter_map(|pid| self.sample.processes.get(pid))
            .map(|(_, rss)| rss)
            .sum()
    }
}
#[derive(Default)]
pub struct Sampler {
    previous: BTreeMap<usize, (u64, u64)>,
    /// Holds `/proc/stat` or each process's stat file in turn, reused across samples.
    buffer: Vec<u8>,
    /// Reusable `/proc/<pid>/stat` path buffer so scanning never allocates per PID.
    path: String,
}
impl Sampler {
    pub fn sample(&mut self) -> Result<Snapshot, String> {
        self.sample_with_processes(true)
    }

    /// Samples host memory, CPU idle capacity, and optionally every process in `/proc`.
    /// When `include_processes` is `false` (daemon completely idle), skips `/proc/<pid>/stat`
    /// while keeping memory/capacity and `/proc/stat` CPU counters fresh.
    pub fn sample_with_processes(&mut self, include_processes: bool) -> Result<Snapshot, String> {
        let mut affinity: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // Tokio tasks can move between runtime threads. The service leader's
        // affinity is the stable scheduling boundary, independent of that move.
        if unsafe {
            libc::sched_getaffinity(
                libc::getpid(),
                std::mem::size_of_val(&affinity),
                &mut affinity,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let cores: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
            .filter(|&i| unsafe { libc::CPU_ISSET(i, &affinity) })
            .collect();
        let (available, capacity) = memory()?;
        let stat_bytes = crate::procs::read_whole(std::path::Path::new("/proc/stat"), &mut self.buffer)
            .map_err(|e| e.to_string())?;
        let stat = std::str::from_utf8(stat_bytes).map_err(|e| e.to_string())?;
        let mut next = BTreeMap::new();
        let mut idle = 0.0;
        for line in stat.lines() {
            let mut fields = line.split_whitespace();
            let Some(cpu) = fields
                .next()
                .and_then(|s| s.strip_prefix("cpu"))
                .and_then(|s| s.parse::<usize>().ok())
            else {
                continue;
            };
            if cpu >= libc::CPU_SETSIZE as usize || !unsafe { libc::CPU_ISSET(cpu, &affinity) } {
                continue;
            }
            let mut values = [0u64; 8];
            let mut count = 0usize;
            for tok in fields.take(8) {
                if let Ok(v) = tok.parse::<u64>() {
                    values[count] = v;
                    count += 1;
                }
            }
            if count < 5 {
                continue;
            }
            let total: u64 = values[..count].iter().sum();
            let free = values[3] + values[4];
            if let Some((old_total, old_free)) = self.previous.get(&cpu) {
                if total > *old_total {
                    idle += (free.saturating_sub(*old_free) as f64 / (total - old_total) as f64)
                        .clamp(0.0, 1.0);
                }
            }
            next.insert(cpu, (total, free));
        }
        self.previous = next;
        let mut processes = BTreeMap::new();
        let mut groups = BTreeMap::new();
        if include_processes {
            let page_size = crate::procs::page_size();
            for entry in fs::read_dir("/proc").map_err(|e| e.to_string())?.flatten() {
                let Some(pid) = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.parse::<u32>().ok())
                else {
                    continue;
                };
                self.path.clear();
                let _ = write!(&mut self.path, "/proc/{pid}/stat");
                let read =
                    crate::procs::read_proc_line(std::path::Path::new(&self.path), &mut self.buffer);
                if let Some(stat) = read.ok().and_then(|bytes| std::str::from_utf8(bytes).ok()) {
                    if let Some((_, tail)) = stat.rsplit_once(')') {
                        let mut it = tail.split_whitespace();
                        if let (Some(state), Some(parent_s), Some(group_s), Some(birth_s), Some(rss_s)) = (
                            it.next(),
                            it.next(),
                            it.next(),
                            it.nth(16),
                            it.nth(1),
                        ) {
                            if !matches!(state, "Z" | "X") {
                                if let (Ok(group), Ok(birth)) = (group_s.parse(), birth_s.parse()) {
                                    groups.insert(pid, (group, birth));
                                }
                            }
                            if let (Ok(parent), Ok(rss)) = (parent_s.parse(), rss_s.parse::<u64>()) {
                                processes.insert(pid, (parent, rss * page_size));
                            }
                        }
                    }
                }
            }
        }
        Ok(Snapshot {
            available,
            capacity,
            // Fractional spare capacity must make progress too. Flooring e.g.
            // 0.9 idle cores to zero can starve every short compilation forever.
            idle: idle.ceil() as usize,
            cores,
            processes,
            groups,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_spawn_pid_never_claims_process_group_zero() {
        let sample = Snapshot {
            groups: BTreeMap::from([(50, (0, 123)), (51, (30, 456))]),
            ..Snapshot::default()
        };
        assert!(sample.group_members(0).is_empty());
        assert_eq!(sample.group_members(30), vec![(51, 456)]);
    }

    /// The descendants of roots are every process whose parent chain reaches one of them, at any depth and in any
    /// table order, the roots themselves included even when the sample does not list them.
    #[test]
    fn a_tree_query_finds_every_descendant_and_only_those() {
        let sample = Snapshot {
            processes: BTreeMap::from([
                (10, (1, 100)),
                (11, (10, 20)),
                (12, (11, 3)),
                (5, (12, 4)),
                (20, (1, 1000)),
                (21, (20, 7)),
                (31, (30, 50)),
            ]),
            ..Snapshot::default()
        };
        let tree = sample.process_tree();
        assert_eq!(tree.descendants([10]), BTreeSet::from([10, 11, 12, 5]), "a child listed before its parent is found");
        assert_eq!(tree.descendants([11, 21]), BTreeSet::from([11, 12, 5, 21]));
        assert_eq!(tree.descendants([30]), BTreeSet::from([30, 31]), "an unlisted root keeps its listed children");
        assert_eq!(tree.descendants(None), BTreeSet::new());
        assert_eq!(tree.rss([10]), 127);
        assert_eq!(tree.rss([30]), 50, "an unlisted root counts nothing itself");
        assert_eq!(tree.rss(None), 0);
    }

    #[test]
    fn sample_with_processes_false_skips_proc_walk_while_keeping_memory_and_cores() {
        let mut sampler = Sampler::default();
        let idle = sampler.sample_with_processes(false).unwrap();
        assert!(idle.capacity > 0);
        assert!(idle.available > 0);
        assert!(!idle.cores.is_empty());
        assert!(idle.processes.is_empty());
        assert!(idle.groups.is_empty());

        let full = sampler.sample_with_processes(true).unwrap();
        let me = std::process::id();
        assert!(full.processes.contains_key(&me));
        assert!(full.groups.contains_key(&me));
        assert!(full.processes[&me].1 > 0, "current process RSS should be non-zero");
    }
}

fn read_u64_file(path: &std::path::Path) -> Option<u64> {
    let mut file = fs::File::open(path).ok()?;
    let mut buf = [0u8; 64];
    let n = file.read(&mut buf).ok()?;
    std::str::from_utf8(&buf[..n]).ok()?.trim().parse::<u64>().ok()
}

fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut available = None;
    let mut capacity = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            capacity = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        }
        if available.is_some() && capacity.is_some() {
            break;
        }
    }
    (available, capacity)
}

/// Current RAM headroom, respecting all service cgroup ceilings.
pub fn memory() -> Result<(u64, u64), String> {
    let (avail_kib, cap_kib) = {
        let mut buf = [0u8; 4096];
        let mut file = fs::File::open("/proc/meminfo").map_err(|e| e.to_string())?;
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        let parsed = std::str::from_utf8(&buf[..n])
            .ok()
            .map(parse_meminfo)
            .unwrap_or((None, None));
        if parsed.0.is_some() && parsed.1.is_some() {
            parsed
        } else {
            let full = fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
            parse_meminfo(&full)
        }
    };
    let mut available = avail_kib.ok_or("no MemAvailable")? * 1024;
    let mut capacity = cap_kib.ok_or("no MemTotal")? * 1024;
    // Respect the current service cgroup, including parent memory ceilings.
    let mut cg_buf = [0u8; 512];
    if let Ok(mut cg_file) = fs::File::open("/proc/self/cgroup") {
        if let Ok(n) = cg_file.read(&mut cg_buf) {
            if let Ok(cgroup) = std::str::from_utf8(&cg_buf[..n]) {
                if let Some(relative) = cgroup.lines().find_map(|line| line.strip_prefix("0::")) {
                    let base = std::path::Path::new("/sys/fs/cgroup");
                    let path = base.join(relative.trim_start_matches('/'));
                    for parent in path.ancestors().take_while(|p| p.starts_with(base)) {
                        // Skip reading `memory.current` when `memory.max` is unset ("max").
                        if let Some(max) = read_u64_file(&parent.join("memory.max")) {
                            if let Some(used) = read_u64_file(&parent.join("memory.current")) {
                                available = available.min(max.saturating_sub(used));
                                capacity = capacity.min(max);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((available, capacity))
}
