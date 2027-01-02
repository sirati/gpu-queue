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

/// Minimum configured swap size below which swap-pressure heuristics do not trigger.
pub const SWAP_PRESSURE_MIN_TOTAL: u64 = 1 << 30;

/// True when configured swap is at least [`SWAP_PRESSURE_MIN_TOTAL`] and free swap
/// is below `min(20% of swap_total, 4 GiB)`.
pub fn swap_pressure(swap_total: u64, swap_free: u64) -> bool {
    swap_total >= SWAP_PRESSURE_MIN_TOTAL && swap_free < (swap_total / 5).min(4 << 30)
}

/// True when configured swap is at least [`SWAP_PRESSURE_MIN_TOTAL`] and free swap
/// is below `min(5% of swap_total, 1 GiB)`.
pub fn acute_swap_exhaustion(swap_total: u64, swap_free: u64) -> bool {
    swap_total >= SWAP_PRESSURE_MIN_TOTAL && swap_free < (swap_total / 20).min(1 << 30)
}

#[derive(Clone, Default, Debug)]
pub struct Snapshot {
    pub available: u64,
    pub capacity: u64,
    pub swap_total: u64,
    pub swap_free: u64,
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
        let (available, capacity, swap_total, swap_free) = memory_with_swap()?;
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
            swap_total,
            swap_free,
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
        assert!(idle.swap_free <= idle.swap_total);
        assert!(full.swap_free <= full.swap_total);
    }

    #[test]
    fn parse_meminfo_extracts_ram_and_swap_bytes() {
        const KIB: u64 = 1024;
        let full = "\
MemTotal:       96333224 kB
MemFree:         2000000 kB
MemAvailable:    9332326 kB
Buffers:          100000 kB
SwapTotal:      33554432 kB
SwapFree:            104 kB
";
        assert_eq!(
            parse_meminfo(full),
            (
                Some(9_332_326 * KIB),
                Some(96_333_224 * KIB),
                Some(33_554_432 * KIB),
                Some(104 * KIB),
            )
        );

        let no_swap_lines = "\
MemTotal:       16777216 kB
MemAvailable:    8388608 kB
";
        assert_eq!(
            parse_meminfo(no_swap_lines),
            (Some(8_388_608 * KIB), Some(16_777_216 * KIB), None, None)
        );

        let zero_swap = "\
MemTotal:       16777216 kB
MemAvailable:    8388608 kB
SwapTotal:             0 kB
SwapFree:              0 kB
";
        assert_eq!(
            parse_meminfo(zero_swap),
            (Some(8_388_608 * KIB), Some(16_777_216 * KIB), Some(0), Some(0))
        );

        assert_eq!(parse_meminfo("MemTotal: 100 kB\n"), (None, Some(100 * KIB), None, None));
    }

    #[test]
    fn swap_pressure_and_acute_swap_exhaustion_thresholds() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Default / swap-disabled / sub-1 GiB swap never triggers pressure heuristics.
        assert!(!swap_pressure(0, 0));
        assert!(!acute_swap_exhaustion(0, 0));
        assert!(!swap_pressure(512 * MIB, 0));
        assert!(!acute_swap_exhaustion(512 * MIB, 0));
        assert!(!swap_pressure(SWAP_PRESSURE_MIN_TOTAL - 1, 0));
        assert!(!acute_swap_exhaustion(SWAP_PRESSURE_MIN_TOTAL - 1, 0));

        // 1 GiB boundary: 20% = 214_748_364 B, 5% = 53_687_091 B.
        let p_1g = GIB / 5;
        let a_1g = GIB / 20;
        assert!(swap_pressure(GIB, p_1g - 1));
        assert!(!swap_pressure(GIB, p_1g));
        assert!(acute_swap_exhaustion(GIB, a_1g - 1));
        assert!(!acute_swap_exhaustion(GIB, a_1g));

        // 10 GiB swap (percentage-bound): pressure < 2 GiB, acute < 512 MiB.
        assert!(swap_pressure(10 * GIB, 2 * GIB - 1));
        assert!(!swap_pressure(10 * GIB, 2 * GIB));
        assert!(acute_swap_exhaustion(10 * GIB, 512 * MIB - 1));
        assert!(!acute_swap_exhaustion(10 * GIB, 512 * MIB));

        // 32 GiB swap (absolute-cap-bound): pressure < 4 GiB, acute < 1 GiB.
        assert!(swap_pressure(32 * GIB, 4 * GIB - 1));
        assert!(!swap_pressure(32 * GIB, 4 * GIB));
        assert!(acute_swap_exhaustion(32 * GIB, GIB - 1));
        assert!(!acute_swap_exhaustion(32 * GIB, GIB));
        assert!(swap_pressure(32 * GIB, 104 * 1024));
        assert!(acute_swap_exhaustion(32 * GIB, 104 * 1024));
    }

    #[test]
    fn memory_with_swap_returns_consistent_ram_and_swap() {
        let (available, capacity, swap_total, swap_free) = memory_with_swap().unwrap();
        assert!(capacity > 0);
        assert!(available > 0);
        assert!(swap_free <= swap_total);
    }

    #[test]
    fn cgroup_swap_max_never_masks_host_swap_pressure_or_exhaustion() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1024;

        let root = std::env::temp_dir().join(format!(
            "resources-swap-cgroup-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let cgroup_base = root.join("cgroup");
        let slice_dir = cgroup_base.join("app.slice");
        let service_dir = slice_dir.join("doggy-compile.service");
        fs::create_dir_all(&service_dir).unwrap();

        let cgroup_file = root.join("self_cgroup");
        fs::write(&cgroup_file, "0::/app.slice/doggy-compile.service\n").unwrap();

        // Ancestor memory.max still clamps RAM available and capacity.
        fs::write(slice_dir.join("memory.max"), format!("{}\n", 64 * GIB)).unwrap();
        fs::write(slice_dir.join("memory.current"), format!("{}\n", 40 * GIB)).unwrap();
        fs::write(service_dir.join("memory.max"), "max\n").unwrap();
        fs::write(service_dir.join("memory.current"), format!("{}\n", 2 * GIB)).unwrap();

        let meminfo_path = root.join("meminfo");
        let swap_max_values = [
            "max".to_owned(),
            "0".to_owned(),
            (512 * MIB).to_string(),
            (2 * GIB).to_string(),
        ];

        for host_swap_free in [0u64, 512 * MIB] {
            let meminfo = format!(
                "MemTotal:       {} kB\n\
                 MemAvailable:   {} kB\n\
                 SwapTotal:      {} kB\n\
                 SwapFree:       {} kB\n",
                (96 * GIB) / KIB,
                (48 * GIB) / KIB,
                (32 * GIB) / KIB,
                host_swap_free / KIB,
            );
            fs::write(&meminfo_path, &meminfo).unwrap();

            for swap_max in &swap_max_values {
                // Set memory.swap.max on both the service cgroup and its ancestor slice.
                fs::write(service_dir.join("memory.swap.max"), format!("{swap_max}\n")).unwrap();
                fs::write(service_dir.join("memory.swap.current"), "0\n").unwrap();
                fs::write(slice_dir.join("memory.swap.max"), format!("{swap_max}\n")).unwrap();
                fs::write(slice_dir.join("memory.swap.current"), "0\n").unwrap();

                let (available, capacity, swap_total, swap_free) =
                    memory_with_swap_from(&meminfo_path, &cgroup_file, &cgroup_base).unwrap();
                assert_eq!(available, 24 * GIB, "RAM headroom stays clamped by memory.max");
                assert_eq!(capacity, 64 * GIB, "RAM capacity stays clamped by memory.max");
                assert_eq!(
                    swap_total,
                    32 * GIB,
                    "memory.swap.max={swap_max} must not shrink host swap_total"
                );
                assert_eq!(
                    swap_free,
                    host_swap_free,
                    "memory.swap.max={swap_max} must not mask host swap_free"
                );
                assert!(
                    swap_pressure(swap_total, swap_free),
                    "memory.swap.max={swap_max} must not hide swap_pressure"
                );
                assert!(
                    acute_swap_exhaustion(swap_total, swap_free),
                    "memory.swap.max={swap_max} must not hide acute_swap_exhaustion"
                );
            }
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_meminfo_prefix_trims_short_read_and_falls_back_past_4096_bytes() {
        use std::fmt::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1024;

        // Short read (n < 4096) truncated mid-line on SwapFree without a trailing newline must
        // drop the incomplete line instead of misparsing a truncated number.
        let short_midline = "\
MemTotal:       96333224 kB
MemAvailable:    9332326 kB
SwapTotal:      33554432 kB
SwapFree:            104";
        assert!(short_midline.len() < 4096);
        assert_eq!(
            parse_meminfo_prefix(short_midline.as_bytes()),
            (
                Some(9_332_326 * KIB),
                Some(96_333_224 * KIB),
                Some(33_554_432 * KIB),
                None,
            )
        );

        // If all four fields precede the incomplete trailing line, trimming keeps them intact.
        let short_trailing_other = "\
MemTotal:       96333224 kB
MemAvailable:    9332326 kB
SwapTotal:      33554432 kB
SwapFree:         524288 kB
DirectMap4k:      1234";
        assert!(short_trailing_other.len() < 4096);
        assert_eq!(
            parse_meminfo_prefix(short_trailing_other.as_bytes()),
            (
                Some(9_332_326 * KIB),
                Some(96_333_224 * KIB),
                Some(33_554_432 * KIB),
                Some(524_288 * KIB),
            )
        );
        assert_eq!(parse_meminfo_prefix(b""), (None, None, None, None));
        assert_eq!(
            parse_meminfo_prefix(b"MemTotal: 100 kB"),
            (None, None, None, None)
        );

        let root = std::env::temp_dir().join(format!(
            "resources-meminfo-fallback-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();

        // Case 1: SwapTotal and SwapFree appear completely past byte 4096.
        let mut padded = format!(
            "MemTotal:       {} kB\nMemAvailable:   {} kB\n",
            (64 * GIB) / KIB,
            (16 * GIB) / KIB,
        );
        for i in 0..200 {
            let _ = writeln!(&mut padded, "PaddingField{i:03}:       12345 kB");
        }
        assert!(padded.len() > 4096);
        let _ = writeln!(&mut padded, "SwapTotal:      {} kB", (32 * GIB) / KIB);
        let _ = writeln!(&mut padded, "SwapFree:       {} kB", (512 * MIB) / KIB);

        assert_eq!(parse_meminfo_prefix(&padded.as_bytes()[..4096]).2, None);
        assert_eq!(parse_meminfo_prefix(&padded.as_bytes()[..4096]).3, None);

        let path_past = root.join("meminfo_past_4096");
        fs::write(&path_past, &padded).unwrap();
        assert_eq!(
            read_meminfo_fields(&path_past).unwrap(),
            (
                Some(16 * GIB),
                Some(64 * GIB),
                Some(32 * GIB),
                Some(512 * MIB),
            )
        );

        // Case 2: SwapFree straddles the 4096-byte prefix boundary mid-number.
        let mut straddle = format!(
            "MemTotal:       {} kB\nMemAvailable:   {} kB\nSwapTotal:      {} kB\n",
            (64 * GIB) / KIB,
            (16 * GIB) / KIB,
            (32 * GIB) / KIB,
        );
        while straddle.len() + 40 < 4096 {
            let _ = writeln!(&mut straddle, "PadLine:               12345678 kB");
        }
        let pad_chars = 4096usize.saturating_sub(straddle.len() + "SwapFree:      524".len());
        if pad_chars > 0 {
            straddle.push_str(&"X".repeat(pad_chars.saturating_sub(1)));
            straddle.push('\n');
        }
        let _ = writeln!(&mut straddle, "SwapFree:      524288 kB");
        assert!(straddle.len() > 4096);
        assert_eq!(
            parse_meminfo_prefix(&straddle.as_bytes()[..4096]).3,
            None,
            "straddling SwapFree line must be trimmed from the 4096-byte prefix"
        );

        let path_straddle = root.join("meminfo_straddle_4096");
        fs::write(&path_straddle, &straddle).unwrap();
        assert_eq!(
            read_meminfo_fields(&path_straddle).unwrap(),
            (
                Some(16 * GIB),
                Some(64 * GIB),
                Some(32 * GIB),
                Some(512 * MIB),
            )
        );

        let _ = fs::remove_dir_all(&root);
    }
}

fn read_u64_file(path: &std::path::Path) -> Option<u64> {
    let mut file = fs::File::open(path).ok()?;
    let mut buf = [0u8; 64];
    let n = file.read(&mut buf).ok()?;
    std::str::from_utf8(&buf[..n]).ok()?.trim().parse::<u64>().ok()
}

fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
    let mut available = None;
    let mut capacity = None;
    let mut swap_total = None;
    let mut swap_free = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            capacity = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            swap_total = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("SwapFree:") {
            swap_free = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v.saturating_mul(1024));
        }
        if available.is_some() && capacity.is_some() && swap_total.is_some() && swap_free.is_some()
        {
            break;
        }
    }
    (available, capacity, swap_total, swap_free)
}

/// Parses a possibly truncated prefix of `/proc/meminfo`, dropping any incomplete
/// trailing line whenever `prefix` does not end with `'\n'`.
fn parse_meminfo_prefix(prefix: &[u8]) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
    let slice = if prefix.ends_with(b"\n") {
        prefix
    } else {
        prefix
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(&prefix[..0], |pos| &prefix[..=pos])
    };
    std::str::from_utf8(slice)
        .ok()
        .map(parse_meminfo)
        .unwrap_or((None, None, None, None))
}

fn read_meminfo_fields(
    path: &std::path::Path,
) -> Result<(Option<u64>, Option<u64>, Option<u64>, Option<u64>), String> {
    let mut buf = [0u8; 4096];
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let n = file.read(&mut buf).map_err(|e| e.to_string())?;
    let parsed = parse_meminfo_prefix(&buf[..n]);
    if parsed.0.is_some()
        && parsed.1.is_some()
        && parsed.2.is_some()
        && parsed.3.is_some()
    {
        Ok(parsed)
    } else {
        let full = fs::read_to_string(path).map_err(|e| e.to_string())?;
        Ok(parse_meminfo(&full))
    }
}

fn memory_with_swap_from(
    meminfo_path: &std::path::Path,
    cgroup_file: &std::path::Path,
    cgroup_base: &std::path::Path,
) -> Result<(u64, u64, u64, u64), String> {
    let (avail_bytes, cap_bytes, swap_total_bytes, swap_free_bytes) =
        read_meminfo_fields(meminfo_path)?;
    let mut available = avail_bytes.ok_or("no MemAvailable")?;
    let mut capacity = cap_bytes.ok_or("no MemTotal")?;
    // Report host /proc/meminfo swap directly without clamping to ancestor cgroup
    // memory.swap.max, so a 0 or small cgroup swap ceiling cannot mask host swap exhaustion.
    let swap_total = swap_total_bytes.unwrap_or(0);
    let swap_free = swap_free_bytes.unwrap_or(0).min(swap_total);
    // Respect the current service cgroup, including parent memory ceilings.
    let mut cg_buf = [0u8; 512];
    if let Ok(mut cg_file) = fs::File::open(cgroup_file) {
        if let Ok(n) = cg_file.read(&mut cg_buf) {
            if let Ok(cgroup) = std::str::from_utf8(&cg_buf[..n]) {
                if let Some(relative) = cgroup.lines().find_map(|line| line.strip_prefix("0::")) {
                    let path = cgroup_base.join(relative.trim_start_matches('/'));
                    for parent in path.ancestors().take_while(|p| p.starts_with(cgroup_base)) {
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
    Ok((available, capacity, swap_total, swap_free))
}

/// Current RAM headroom (respecting service cgroup `memory.max` ceilings) and host swap headroom
/// in bytes from `/proc/meminfo`. Returns `(available, capacity, swap_total, swap_free)`.
pub fn memory_with_swap() -> Result<(u64, u64, u64, u64), String> {
    memory_with_swap_from(
        std::path::Path::new("/proc/meminfo"),
        std::path::Path::new("/proc/self/cgroup"),
        std::path::Path::new("/sys/fs/cgroup"),
    )
}

/// Current RAM headroom, respecting all service cgroup ceilings.
pub fn memory() -> Result<(u64, u64), String> {
    let (available, capacity, _, _) = memory_with_swap()?;
    Ok((available, capacity))
}
