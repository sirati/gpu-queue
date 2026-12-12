//! Places: GPU-line entries that prepare only once told, at the front of the line, and are admissible once
//! prepared. On a GPU with known VRAM, shared jobs that fit together pack into the same GPU wave (Wave 0
//! for immediate backfill alongside running shared jobs, Wave 1 for the next full GPU combination, Wave 2
//! for the next combination after that, ...). Lookahead uses observed GPU runtimes and preparation times
//! from recent completed jobs so conservative `expected_runtime_secs` upper bounds do not starve the GPU,
//! bounded by `preparation_max_jobs`, host `/proc/meminfo` pressure, and a ready-buffer cap.
//! Telling is never taken back.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::protocol::{
    now_unix, Blocker, BlockerKind, Category, ClientMsg, JobSpec, JobState, Mode, PreparationView,
    ProcessIdentity, ReadyFigures,
};
use crate::switch::config::{secs, SwitchConfig};
use crate::switch::daemon::Daemon;
use crate::switch::room::{self, Holder};
use crate::switch::state::{Entry, Job, NPhase, Party, Side, State};

/// Maximum recent samples kept per workload bucket when estimating observed GPU and prep durations.
const SAMPLE_WINDOW: usize = 16;
/// Floor on historical GPU duration estimates so instantaneous exits cannot cause runaway pipelining.
const MIN_OBSERVED_GPU_SECS: f64 = 0.25;
const GIB: u64 = 1 << 30;

/// A place's preparation, kept with its job and saved with it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Place {
    pub told_at: Option<f64>,
    /// The figures of its `Ready`, once it is prepared.
    pub ready: Option<ReadyFigures>,
    pub ready_at: Option<f64>,
    /// Why its preparation waits, while it does.
    pub waiting: Option<String>,
    pub parked: bool,
    /// Auto-parked after blocking runnable ready jobs for `preparation_stall_secs`; never persisted across
    /// restarts so a reattached place gets a fresh grace window.
    #[serde(skip)]
    pub stalled: bool,
    /// Monotonic instant when this told unready place began continuously blocking a runnable ready job.
    #[serde(skip)]
    pub blocking_since: Option<Instant>,
}

impl Place {
    pub fn told(&self) -> bool {
        self.told_at.is_some()
    }
    pub fn view(&self) -> PreparationView {
        PreparationView {
            told_at: self.told_at,
            ready_at: self.ready_at,
            waiting: self.waiting.clone(),
            parked: self.parked,
            stalled: self.stalled,
        }
    }
    /// Why an unprepared place waits, at its 1-based line position.
    pub fn reason(&self, position: usize) -> String {
        match (self.told(), &self.waiting, self.parked, self.stalled) {
            (false, _, _, _) => format!("placed: position {position}"),
            (true, Some(waiting), true, _) => format!("parked: {waiting}"),
            (true, Some(waiting), false, true) => format!("stalled: {waiting}"),
            (true, None, _, true) => {
                "stalled: preparation timed out blocking ready jobs".into()
            }
            (true, Some(waiting), false, false) => format!("preparing: waiting: {waiting}"),
            (true, None, _, false) => "preparing".into(),
        }
    }
}

/// Predicted shadow time until a queued entry can enter the GPU.
#[derive(Debug, Clone, Copy)]
enum Horizon {
    Secs(f64),
    Unknown,
}

impl Horizon {
    fn add(self, secs: Option<f64>) -> Self {
        match (self, secs) {
            (Horizon::Secs(a), Some(b)) => Horizon::Secs(a + b.max(0.0)),
            _ => Horizon::Unknown,
        }
    }

    fn max_with(self, other: Horizon) -> Self {
        match (self, other) {
            (Horizon::Secs(a), Horizon::Secs(b)) => Horizon::Secs(a.max(b)),
            _ => Horizon::Unknown,
        }
    }
}

/// One telling decision, as the journal records it.
pub struct Telling {
    pub counted_ahead: usize,
    pub counted_share_ahead: usize,
    pub places: usize,
    pub per_share: usize,
    pub wave: usize,
    pub shadow_wait_secs: Option<f64>,
    pub prepare_lead_secs: f64,
}

impl Telling {
    /// Whether a recorded decision obeyed the rule: the line window or the share floor told it.
    pub fn obeyed(record: &serde_json::Value) -> Result<(), String> {
        let field = |name: &str| {
            record[name]
                .as_u64()
                .ok_or_else(|| format!("a told record lacks {name}: {record}"))
        };
        let (ahead, share_ahead) = (field("counted_ahead")?, field("counted_share_ahead")?);
        let (places, per_share) = (field("preparation_places")?, field("preparation_places_per_share")?);
        match ahead < places || share_ahead < per_share {
            true => Ok(()),
            false => Err(format!(
                "told with {ahead} counted entries ahead (N = {places}) and {share_ahead} of its share (K = {per_share}): {record}"
            )),
        }
    }
}

type ExactKey = (String, Category, Mode, String, Option<i64>);
type CatExpKey = (String, Category, Mode, Option<i64>);
type CatKey = (String, Category, Mode);

fn label_family(label: Option<&str>) -> String {
    label
        .and_then(|s| s.split_whitespace().next())
        .unwrap_or("")
        .to_string()
}

fn percentile(samples: &[(f64, f64)], pct: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut recent: Vec<(f64, f64)> = samples.to_vec();
    recent.sort_by(|a, b| a.0.total_cmp(&b.0));
    let start = recent.len().saturating_sub(SAMPLE_WINDOW);
    let mut vals: Vec<f64> = recent[start..].iter().map(|&(_, v)| v).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (((vals.len() - 1) as f64) * pct.clamp(0.0, 1.0)).round() as usize;
    vals.get(idx).copied()
}

/// Recent observed GPU runtimes and pre-GPU preparation times across completed jobs in `State`.
#[derive(Default)]
struct RuntimeProfile {
    gpu_exact: HashMap<ExactKey, Vec<(f64, f64)>>,
    gpu_cat_exp: HashMap<CatExpKey, Vec<(f64, f64)>>,
    gpu_cat: HashMap<CatKey, Vec<(f64, f64)>>,
    prep_exact: HashMap<ExactKey, Vec<(f64, f64)>>,
    prep_cat_exp: HashMap<CatExpKey, Vec<(f64, f64)>>,
    prep_cat: HashMap<CatKey, Vec<(f64, f64)>>,
    prep_global: Vec<(f64, f64)>,
}

impl RuntimeProfile {
    fn from_state(s: &State) -> Self {
        let mut p = Self::default();
        for j in s.jobs() {
            let fam = label_family(j.label.as_deref());
            let exact = (
                j.share.clone(),
                j.spec.category,
                j.spec.mode,
                fam,
                j.spec.expected_runtime_secs,
            );
            let cat_exp = (
                j.share.clone(),
                j.spec.category,
                j.spec.mode,
                j.spec.expected_runtime_secs,
            );
            let cat = (j.share.clone(), j.spec.category, j.spec.mode);
            if j.state == JobState::Done && j.runs > 0 {
                if let (Some(st), Some(fin)) = (j.started_at, j.finished_at) {
                    let wall = fin - st;
                    let timed = j
                        .timing
                        .as_ref()
                        .map(|t| t.snapshot(0).gpu_seconds)
                        .filter(|&g| g.is_finite() && g > 0.0);
                    let dur = timed.unwrap_or(wall);
                    if dur.is_finite() && dur > 0.0 {
                        let sample = (fin, dur.max(MIN_OBSERVED_GPU_SECS));
                        p.gpu_exact.entry(exact.clone()).or_default().push(sample);
                        p.gpu_cat_exp.entry(cat_exp.clone()).or_default().push(sample);
                        p.gpu_cat.entry(cat.clone()).or_default().push(sample);
                    }
                }
            }
            if let Some(place) = &j.place {
                if let (Some(told), Some(ready)) = (place.told_at, place.ready_at) {
                    let dur = ready - told;
                    if dur.is_finite() && dur >= 0.0 {
                        let sample = (ready, dur);
                        p.prep_exact.entry(exact).or_default().push(sample);
                        p.prep_cat_exp.entry(cat_exp).or_default().push(sample);
                        p.prep_cat.entry(cat).or_default().push(sample);
                        p.prep_global.push(sample);
                    }
                }
            }
        }
        p
    }

    fn observed_gpu_secs(&self, j: &Job) -> Option<f64> {
        let fam = label_family(j.label.as_deref());
        let exact = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            fam,
            j.spec.expected_runtime_secs,
        );
        if let Some(v) = self.gpu_exact.get(&exact).and_then(|s| percentile(s, 0.5)) {
            return Some(v);
        }
        let cat_exp = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            j.spec.expected_runtime_secs,
        );
        if let Some(v) = self.gpu_cat_exp.get(&cat_exp).and_then(|s| percentile(s, 0.5)) {
            return Some(v);
        }
        let cat = (j.share.clone(), j.spec.category, j.spec.mode);
        if let Some(samples) = self.gpu_cat.get(&cat).filter(|s| s.len() >= 2) {
            return percentile(samples, 0.5);
        }
        None
    }

    fn est_gpu_secs(&self, j: &Job) -> Option<f64> {
        self.observed_gpu_secs(j)
            .or_else(|| crate::estimate::seconds(j.spec.expected_runtime_secs).map(|s| s as f64))
    }

    fn observed_prep_p80(&self, j: &Job) -> Option<f64> {
        let fam = label_family(j.label.as_deref());
        let exact = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            fam,
            j.spec.expected_runtime_secs,
        );
        if let Some(v) = self.prep_exact.get(&exact).and_then(|s| percentile(s, 0.8)) {
            return Some(v);
        }
        let cat_exp = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            j.spec.expected_runtime_secs,
        );
        if let Some(v) = self.prep_cat_exp.get(&cat_exp).and_then(|s| percentile(s, 0.8)) {
            return Some(v);
        }
        let cat = (j.share.clone(), j.spec.category, j.spec.mode);
        if let Some(samples) = self.prep_cat.get(&cat).filter(|s| s.len() >= 2) {
            return percentile(samples, 0.8);
        }
        if self.prep_global.len() >= 2 {
            return percentile(&self.prep_global, 0.8);
        }
        None
    }

    fn effective_lead(&self, cfg: &SwitchConfig, j: &Job) -> f64 {
        if let Some(explicit) = j.spec.prepare_lead_secs {
            return explicit;
        }
        if cfg.preparation_lead_secs <= 0.0 {
            return 0.0;
        }
        let Some(p80) = self.observed_prep_p80(j) else {
            return cfg.preparation_lead_secs;
        };
        let margin = 3.0_f64.min(cfg.preparation_lead_secs * 0.5);
        let adaptive = p80 * 1.35 + margin;
        let max_lead = (cfg.preparation_lead_secs * 2.0).max(90.0);
        // Never shrink below the configured lead window, and expand automatically if observed
        // pre-GPU preparation takes longer than `preparation_lead_secs`.
        cfg.preparation_lead_secs.max(adaptive).min(max_lead)
    }
}

/// Minimum age before re-reading `/proc/meminfo` (avoids repeated reads on back-to-back reconcile/status ticks).
const MEMINFO_CACHE_TTL: Duration = Duration::from_millis(250);

fn read_meminfo_kib() -> Option<(u64, u64)> {
    use std::io::Read;
    use std::sync::Mutex;

    static CACHE: Mutex<Option<(Instant, (u64, u64))>> = Mutex::new(None);
    let now = Instant::now();
    if let Some((at, cached)) = *CACHE.lock().unwrap_or_else(|e| e.into_inner()) {
        if now.saturating_duration_since(at) < MEMINFO_CACHE_TTL {
            return Some(cached);
        }
    }
    // `MemTotal`, `MemFree`, and `MemAvailable` are the first 3 lines (~90 bytes) of `/proc/meminfo`.
    // Reading into a stack buffer performs a single `read(2)` syscall with zero heap allocations.
    let mut file = std::fs::File::open("/proc/meminfo").ok()?;
    let mut buf = [0u8; 512];
    let n = file.read(&mut buf).ok()?;
    let text = std::str::from_utf8(&buf[..n]).ok()?;
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
        if total.is_some() && avail.is_some() {
            break;
        }
    }
    let parsed = (total?, avail?);
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((now, parsed));
    Some(parsed)
}

pub(crate) fn current_meminfo_kib(d: &Daemon) -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some(m) = *d.hooks.meminfo_kib.lock().unwrap_or_else(|e| e.into_inner()) {
        return Some(m);
    }
    #[cfg(not(test))]
    let _ = d;
    read_meminfo_kib()
}

/// Host-RAM telling guard: enforces a ceiling on total declared host RAM held across all counted
/// queued jobs (`Preparing + Ready`) plus a free-RAM reserve against `MemAvailable` subtracting
/// only `Preparing` (not yet `Ready`) jobs so already-allocated `Ready` RSS is never double-counted.
#[derive(Debug, Clone, Copy)]
struct HostRamBudget {
    max_host_bytes: Option<u64>,
    reserve_bytes: Option<u64>,
    avail_bytes: Option<u64>,
}

impl HostRamBudget {
    fn new(cfg: &SwitchConfig, wave_mode: bool, meminfo_kib: Option<(u64, u64)>) -> Self {
        let meminfo_bytes = meminfo_kib
            .map(|(tot, avail)| (tot.saturating_mul(1024), avail.saturating_mul(1024)));
        let auto_active = wave_mode && cfg.preparation_memory_throttle;
        let max_host_bytes = cfg.preparation_max_host_bytes.or_else(|| {
            auto_active
                .then(|| meminfo_bytes.map(|(tot, _)| (24 * GIB).min((tot / 10).saturating_mul(3))))
                .flatten()
        });
        let reserve_bytes = cfg.preparation_host_reserve_bytes.or_else(|| {
            auto_active
                .then(|| meminfo_bytes.map(|(tot, _)| (16 * GIB).min(tot / 4)))
                .flatten()
        });
        Self {
            max_host_bytes,
            reserve_bytes,
            avail_bytes: meminfo_bytes.map(|(_, avail)| avail),
        }
    }

    fn allows(
        &self,
        eff_counted: usize,
        next_bytes: u64,
        total_told_bytes: u64,
        total_preparing_bytes: u64,
    ) -> bool {
        // Wave 1's first job (head of the line) always wakes so a single large job cannot starve.
        if eff_counted == 0 {
            return true;
        }
        if let Some(max_host) = self.max_host_bytes {
            if total_told_bytes.saturating_add(next_bytes) > max_host {
                return false;
            }
        }
        if let (Some(reserve), Some(avail)) = (self.reserve_bytes, self.avail_bytes) {
            if avail.saturating_sub(total_preparing_bytes) < reserve.saturating_add(next_bytes) {
                return false;
            }
        }
        true
    }
}

fn host_memory_cap_from(
    base_places: usize,
    max_jobs: usize,
    throttle: bool,
    meminfo: Option<(u64, u64)>,
) -> usize {
    if !throttle || max_jobs <= base_places {
        return max_jobs;
    }
    let Some((total_kib, avail_kib)) = meminfo else {
        return max_jobs;
    };
    if total_kib == 0 {
        return max_jobs;
    }
    const GIB_KIB: f64 = 1024.0 * 1024.0;
    let ratio = avail_kib as f64 / total_kib as f64;
    let avail_gib = avail_kib as f64 / GIB_KIB;
    if ratio >= 0.25 || avail_gib >= 24.0 {
        return max_jobs;
    }
    if ratio <= 0.10 && avail_gib <= 8.0 {
        return base_places.max(1);
    }
    let frac_ratio = ((ratio - 0.10) / 0.15).clamp(0.0, 1.0);
    let frac_gib = ((avail_gib - 8.0) / 16.0).clamp(0.0, 1.0);
    let frac = frac_ratio.max(frac_gib);
    let span = (max_jobs - base_places) as f64;
    base_places + (span * frac).round() as usize
}

/// An open queued GPU wave packed from consecutive line entries that execute together.
struct OpenWave {
    index: usize,
    is_shared: bool,
    vram: u64,
    /// VRAM still held by running jobs when this shared wave starts early via `vram_releases`.
    still_running_vram: u64,
    parties: HashSet<Party>,
    start: Horizon,
    finish: Horizon,
    has_counted: bool,
    has_untold: bool,
    unparked_jobs: usize,
    ready_jobs: usize,
}

fn close_wave(
    open: &mut Option<OpenWave>,
    counted_waves: &mut usize,
    ready_waves: &mut usize,
    untold_wave_ahead: &mut bool,
    prev_finish: &mut Horizon,
    prev_still_running_vram: &mut u64,
) {
    if let Some(w) = open.take() {
        if w.has_counted {
            *counted_waves += 1;
        }
        if w.unparked_jobs > 0 && w.ready_jobs == w.unparked_jobs {
            *ready_waves += 1;
        }
        if w.has_untold {
            *untold_wave_ahead = true;
        }
        *prev_finish = w.finish;
        *prev_still_running_vram = w.still_running_vram;
    }
}

/// Tells every untold place admitted by the wave pipeline or its share floor, in line order, gated by
/// calibrated shadow-time proximity (`preparation_lead_secs` / adaptive observed prep time /
/// `JobSpec::prepare_lead_secs`); returns, for each place left untold, the shares of the counted entries
/// ahead of it. On a GPU with known VRAM, shared jobs that fit together share the same wave position
/// (Wave 0 for immediate shared backfill alongside running jobs, Wave 1 for the next full GPU combination,
/// Wave 2 for the next combination after that, ...) and prepare together up to `effective_max_jobs`.
/// Idle-only places never enter the normal lookahead window: at most one is told at a time, and only when
/// nothing stands ahead of it and the GPU has remained continuously idle (`State::idle_since`) for its dwell
/// window.
pub fn tell(d: &Daemon, s: &mut State, now: Instant) -> HashMap<(Side, u64), Blocker> {
    let (places, per_share) = (d.config.preparation_places, d.config.preparation_places_per_share);
    let fresh_card = if s.view.card.fresh_after(s.left_gpu_at) {
        match super::card::usable(d, s) {
            super::card::Usable::Card(Some(card)) => Some(card),
            _ => None,
        }
    } else {
        None
    };
    let known_card = fresh_card.or_else(|| match super::card::usable(d, s) {
        super::card::Usable::Card(Some(card)) => Some(card),
        _ => None,
    });
    let foreign_card = fresh_card.filter(|card| {
        super::daemon::foreign_busy(s, Some(card), &HashSet::new()) > 0
    });
    let foreign_active = foreign_card.is_some();

    let has_untold_normal = s.line().iter().any(|(_, entry)| match *entry {
        Entry::Job(side, id) => s.job(side, id).is_some_and(|j| {
            !j.spec.idle_only && j.place.as_ref().is_some_and(|place| !place.told())
        }),
        Entry::Ninfer => false,
    });
    let profile = if has_untold_normal {
        RuntimeProfile::from_state(s)
    } else {
        RuntimeProfile::default()
    };

    let ninfer_holds_indefinitely = s.ninfer_owns()
        && !s.switch_requested
        && !matches!(s.ninfer.phase, NPhase::Stopping | NPhase::Releasing);
    let running_exclusive = s.running().any(|j| j.mode() == Mode::Exclusive);
    let running_count = s.running().count();
    let running_groups: HashSet<Party> = s
        .running()
        .filter(|j| j.mode() == Mode::Shared && j.retention.is_none() && j.group.is_some())
        .map(Job::party)
        .collect();

    let running_horizon = super::backfill::RunningHorizon::of(s);
    let mut backfill_window = 0.0_f64;
    let mut finish_window = 0.0_f64;
    let mut any_running_unknown = false;
    let mut party_remaining: HashMap<Party, Option<f64>> = HashMap::new();
    for j in s.running() {
        if let Some(r) = running_horizon.backfill_remaining(&d.config, j, now) {
            backfill_window = backfill_window.max(r);
        }
        let hist_gpu = if has_untold_normal {
            profile.observed_gpu_secs(j)
        } else {
            None
        };
        let rem = running_horizon.finish_remaining_with_estimate(&d.config, j, now, hist_gpu);
        match rem {
            Some(r) => finish_window = finish_window.max(r),
            None => any_running_unknown = true,
        }
        party_remaining
            .entry(j.party())
            .and_modify(|cur| match (*cur, rem) {
                (Some(a), Some(b)) => *cur = Some(a.max(b)),
                _ => *cur = None,
            })
            .or_insert(rem);
    }

    let running_all_finish = if ninfer_holds_indefinitely {
        Horizon::Unknown
    } else if running_count == 0 {
        Horizon::Secs(0.0)
    } else if any_running_unknown {
        Horizon::Unknown
    } else {
        Horizon::Secs(finish_window)
    };

    let (avail_now, wave_capacity, vram_releases) =
        if let Some((card, (total, free))) = fresh_card.and_then(|c| c.memory.map(|m| (c, m))) {
            let mut parties: HashMap<Party, Holder> = HashMap::new();
            for j in s.running() {
                if j.retention.is_some() {
                    parties
                        .entry(j.party())
                        .or_insert(Holder {
                            declared: 0,
                            actual: None,
                        })
                        .actual = None;
                    continue;
                }
                let tree = s.tree(j.pid_host);
                let mut actual = 0u64;
                let mut unverified = false;
                for (pid, mem) in &card.compute {
                    if tree.contains(pid) {
                        match mem {
                            Some(m) => actual += m,
                            None => {
                                unverified = true;
                                break;
                            }
                        }
                    }
                }
                let holder = parties.entry(j.party()).or_insert(Holder {
                    declared: 0,
                    actual: Some(0),
                });
                holder.declared = holder.declared.max(j.join_reservation());
                if unverified {
                    holder.actual = None;
                } else {
                    holder.actual = holder.actual.map(|a| a + actual);
                }
            }
            let others: Vec<Holder> = parties.values().copied().collect();
            let used = total.saturating_sub(free);
            let avail = room::available(total, used, &others);
            let all_attr = others.iter().all(|h| h.actual.is_some());
            let attr_actual: u64 = others
                .iter()
                .filter_map(|h| h.actual)
                .fold(0u64, u64::saturating_add);
            let foreign_used = if foreign_active && all_attr {
                used.saturating_sub(attr_actual)
            } else {
                0
            };
            let cap = total.saturating_sub(foreign_used);
            let releases = if !any_running_unknown && all_attr && running_count > 0 {
                let mut v: Vec<(f64, u64)> = parties
                    .into_iter()
                    .filter_map(|(party, holder)| {
                        let rem = party_remaining.get(&party).copied().flatten()?;
                        let actual = holder.actual?;
                        Some((rem, holder.declared.max(actual)))
                    })
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                Some(v)
            } else {
                None
            };
            (Some(avail), Some(cap), releases)
        } else if let Some((total, _)) = known_card.and_then(|c| c.memory) {
            // Card sample is momentarily stale after a job departure: never treat VRAM as infinite.
            // Use the conservative declared reservation of still-running parties against the card total.
            let mut declared_by_party: HashMap<Party, u64> = HashMap::new();
            for j in s.running() {
                if j.retention.is_some() {
                    continue;
                }
                declared_by_party
                    .entry(j.party())
                    .and_modify(|d| *d = (*d).max(j.join_reservation()))
                    .or_insert(j.join_reservation());
            }
            let running_declared: u64 = declared_by_party
                .values()
                .copied()
                .fold(0u64, u64::saturating_add);
            let avail = total as i128 - running_declared as i128;
            let releases = if !any_running_unknown && running_count > 0 {
                let mut v: Vec<(f64, u64)> = declared_by_party
                    .into_iter()
                    .filter_map(|(party, declared)| {
                        let rem = party_remaining.get(&party).copied().flatten()?;
                        Some((rem, declared))
                    })
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                Some(v)
            } else {
                None
            };
            (Some(avail), Some(total), releases)
        } else {
            (None, None, None)
        };

    let wave_mode = wave_capacity.is_some();
    let meminfo_kib = current_meminfo_kib(d);
    let host_budget = HostRamBudget::new(&d.config, wave_mode, meminfo_kib);
    let effective_max_jobs = if wave_mode {
        host_memory_cap_from(
            places,
            d.config.effective_preparation_max_jobs(),
            d.config.preparation_memory_throttle,
            meminfo_kib,
        )
    } else {
        places
    };
    let max_ready_jobs = (effective_max_jobs / 2).max(4);

    let job_host_bytes = |j: &Job| {
        j.spec
            .host_memory_bytes
            .unwrap_or(d.config.preparation_default_host_bytes)
    };
    let mut total_told_host_bytes = 0u64;
    let mut total_preparing_host_bytes = 0u64;
    let mut any_ready_normal_queued = false;
    for (_, entry) in s.line() {
        let Entry::Job(side, id) = entry else {
            continue;
        };
        let Some(j) = s.job(side, id) else {
            continue;
        };
        if j.spec.idle_only {
            continue;
        }
        if j.admissible() {
            any_ready_normal_queued = true;
        }
        if j.counted() {
            let hb = job_host_bytes(j);
            total_told_host_bytes = total_told_host_bytes.saturating_add(hb);
            if !j.admissible() {
                total_preparing_host_bytes = total_preparing_host_bytes.saturating_add(hb);
            }
        }
    }
    let mut has_stalled_ahead = false;
    let mut host_ram_blocked_ahead = false;
    let mut untold_wave_ahead = false;

    let mut counted = 0usize;
    let mut by_share: HashMap<String, usize> = HashMap::new();
    let mut ahead: BTreeSet<String> = BTreeSet::new();
    // While foreign GPU compute blocks exclusive entries, shared places count only non-foreign-blocked
    // entries ahead of them so blocked exclusives do not prevent shared places from preparing and skipping ahead.
    let mut shared_counted = 0usize;
    let mut shared_by_share: HashMap<String, usize> = HashMap::new();
    let mut shared_ahead: BTreeSet<String> = BTreeSet::new();
    let mut ready_jobs_ahead = 0usize;
    let mut counted_waves_ahead = 0usize;
    let mut ready_waves_ahead = 0usize;
    let mut next_wave_index = 1usize;
    let mut exclusive_barrier = s.switch_to_ninfer;
    let mut backfill_avail = avail_now;
    let mut wave0_parties: HashSet<Party> = running_groups.clone();
    let mut prev_finish = running_all_finish;
    let mut prev_still_running_vram = 0u64;
    let mut open_wave: Option<OpenWave> = None;
    let mut told = Vec::new();
    let mut untold = HashMap::new();
    for (_, entry) in s.line() {
        let Entry::Job(side, id) = entry else {
            counted += 1;
            if !foreign_active || s.switch_to_ninfer {
                shared_counted += 1;
                exclusive_barrier = true;
                close_wave(
                    &mut open_wave,
                    &mut counted_waves_ahead,
                    &mut ready_waves_ahead,
                    &mut untold_wave_ahead,
                    &mut prev_finish,
                    &mut prev_still_running_vram,
                );
                counted_waves_ahead += 1;
                next_wave_index += 1;
                prev_finish = Horizon::Unknown;
                prev_still_running_vram = 0;
            }
            continue;
        };
        let Some(job) = s.job(side, id) else { continue };
        let share_ahead = by_share.get(&job.share).copied().unwrap_or(0);
        let shared_share_ahead = shared_by_share.get(&job.share).copied().unwrap_or(0);
        let waiting_untold = job.place.as_ref().is_some_and(|place| !place.told());
        let job_stalled = job.place.as_ref().is_some_and(|place| place.stalled);
        let job_parked = job
            .place
            .as_ref()
            .is_some_and(|place| place.parked || place.stalled);
        let job_ready = job.admissible();
        let next_host_bytes = job_host_bytes(job);
        let shared_bypass = foreign_active && !job.spec.idle_only && job.mode() == Mode::Shared;
        let (eff_counted, eff_share_ahead) = if shared_bypass {
            (shared_counted, shared_share_ahead)
        } else {
            (counted, share_ahead)
        };
        let job_foreign_blocked = foreign_card.is_some_and(|card| {
            job.mode() == Mode::Exclusive && job.spec.startup.is_none()
                && super::daemon::foreign_busy(s, Some(card), &s.tree(job.pid_host)) > 0
        });
        let declared_expected = crate::estimate::seconds(job.spec.expected_runtime_secs).map(|s| s as f64);
        let est_gpu = if has_untold_normal {
            profile.est_gpu_secs(job)
        } else {
            declared_expected
        };
        let need = job.reserved_vram();
        let party = job.party();
        let same_running_group = job.mode() == Mode::Shared && running_groups.contains(&party);

        let mut in_wave0 = false;
        let mut wave_index = 0usize;
        let mut shadow_wait = Horizon::Unknown;
        let mut opens_new_wave: Option<(bool, Horizon, u64, u64)> = None;
        let mut joins_open_wave = false;
        let mut wave0_extra_vram = 0u64;

        if job.spec.idle_only {
            // Idle-only jobs never participate in normal wave packing.
        } else if ninfer_holds_indefinitely || s.switch_to_ninfer {
            shadow_wait = Horizon::Unknown;
            wave_index = next_wave_index;
        } else if job_parked {
            // Parked places are already told and do not consume wave capacity or delay later waves.
            wave_index = open_wave.as_ref().map_or(next_wave_index, |w| w.index);
        } else if job_foreign_blocked {
            shadow_wait = open_wave
                .as_ref()
                .map_or(prev_finish, |w| w.finish)
                .max_with(running_all_finish);
            wave_index = next_wave_index;
        } else if job.spec.startup.is_some_and(|plan| {
            !exclusive_barrier && open_wave.is_none() && !running_exclusive
                && !s.running().any(|holder| holder.starting() || holder.spec.cooperative)
                && backfill_avail.is_none_or(|avail| avail >= plan.vram as i128)
        }) {
            // Prepare for the shared grant now, while preserving the exclusive wave behind it.
            shadow_wait = Horizon::Secs(0.0);
            wave_index = next_wave_index;
            opens_new_wave = Some((false, shadow_wait, wave_capacity.unwrap_or(0), 0));
        } else if same_running_group && s.running().all(|holder| holder.allows_join(job, now)) {
            in_wave0 = true;
            wave_index = 0;
            shadow_wait = Horizon::Secs(0.0);
        } else if job.mode() == Mode::Exclusive {
            let start = open_wave
                .as_ref()
                .map_or(prev_finish, |w| w.finish)
                .max_with(running_all_finish);
            shadow_wait = start;
            wave_index = next_wave_index;
            opens_new_wave = Some((false, start, wave_capacity.unwrap_or(0), 0));
        } else {
            let extra0 = if wave0_parties.contains(&party) { 0 } else { need };
            let fits_backfill_vram = backfill_avail.is_none_or(|avail| avail >= extra0 as i128);
            let fits_backfill_time = !exclusive_barrier
                || declared_expected.is_some_and(|exp| exp <= backfill_window);
            if running_count > 0 && !running_exclusive && fits_backfill_vram && fits_backfill_time
                && s.running().all(|holder| holder.allows_join(job, now)) {
                in_wave0 = true;
                wave_index = 0;
                wave0_extra_vram = extra0;
                shadow_wait = Horizon::Secs(0.0);
            } else if let Some(w) = open_wave.as_ref().filter(|w| w.is_shared) {
                let extra = if w.parties.contains(&party) { 0 } else { need };
                if wave_capacity.is_none_or(|cap| w.vram.saturating_add(extra) <= cap) {
                    joins_open_wave = true;
                    wave_index = w.index;
                    shadow_wait = w.start;
                } else {
                    // Close current shared wave and open the next shared wave.
                    let (start, still_running) =
                        if w.still_running_vram > 0 && wave_capacity.is_some_and(|cap| w.still_running_vram.saturating_add(need) > cap) {
                            (w.finish.max_with(running_all_finish), 0)
                        } else {
                            (w.finish, w.still_running_vram)
                        };
                    shadow_wait = start;
                    wave_index = next_wave_index;
                    opens_new_wave = Some((true, start, still_running.saturating_add(need), still_running));
                }
            } else if running_count > 0
                && !running_exclusive
                && !exclusive_barrier
                && open_wave.is_none()
                && counted_waves_ahead == 0
            {
                if let (Some(avail), Some(releases)) = (backfill_avail, vram_releases.as_ref()) {
                    let mut acc = avail;
                    let mut found = None;
                    for &(rem, freed) in releases {
                        acc += freed as i128;
                        if acc >= need as i128 {
                            found = Some((rem, acc));
                            break;
                        }
                    }
                    if let Some((rem, acc)) = found {
                        let still_running = wave_capacity
                            .map(|cap| (cap as i128 - acc).max(0) as u64)
                            .unwrap_or(0);
                        shadow_wait = Horizon::Secs(rem);
                        wave_index = next_wave_index;
                        opens_new_wave = Some((
                            true,
                            Horizon::Secs(rem),
                            still_running.saturating_add(need),
                            still_running,
                        ));
                    } else {
                        let start = prev_finish.max_with(running_all_finish);
                        shadow_wait = start;
                        wave_index = next_wave_index;
                        opens_new_wave = Some((true, start, need, 0));
                    }
                } else {
                    let start = prev_finish.max_with(running_all_finish);
                    shadow_wait = start;
                    wave_index = next_wave_index;
                    opens_new_wave = Some((true, start, need, 0));
                }
            } else {
                let prev_end = open_wave.as_ref().map_or(prev_finish, |w| w.finish);
                let prev_still = open_wave
                    .as_ref()
                    .map_or(prev_still_running_vram, |w| w.still_running_vram);
                let (start, still_running) = if prev_still > 0
                    && wave_capacity.is_some_and(|cap| prev_still.saturating_add(need) > cap)
                {
                    (prev_end.max_with(running_all_finish), 0)
                } else {
                    (prev_end, prev_still)
                };
                shadow_wait = start;
                wave_index = next_wave_index;
                opens_new_wave = Some((true, start, still_running.saturating_add(need), still_running));
            }
        }

        // Compute waves ahead of this job's wave (if this job opens a new wave after an open one,
        // the currently open wave stands ahead of it).
        let (waves_ahead_for_job, ready_waves_for_job) = if in_wave0 {
            (0, 0)
        } else if opens_new_wave.is_some() {
            if let Some(w) = open_wave.as_ref() {
                (
                    counted_waves_ahead + usize::from(w.has_counted),
                    ready_waves_ahead + usize::from(w.unparked_jobs > 0 && w.ready_jobs == w.unparked_jobs),
                )
            } else {
                (counted_waves_ahead, ready_waves_ahead)
            }
        } else {
            (counted_waves_ahead, ready_waves_ahead)
        };

        let lead = if has_untold_normal && !job.spec.idle_only {
            profile.effective_lead(&d.config, job)
        } else {
            job.spec
                .prepare_lead_secs
                .unwrap_or(d.config.preparation_lead_secs)
        };
        let tells = if job.spec.idle_only {
            let dwell = secs(job.spec.idle_dwell_secs.unwrap_or(d.config.idle_only_dwell_secs));
            let dwelled = s
                .idle_since
                .is_some_and(|since| now.saturating_duration_since(since) >= dwell);
            waiting_untold && counted == 0 && dwelled && (places > 0 || per_share > 0)
        } else {
            let proximity_ok = match shadow_wait {
                Horizon::Secs(w) => w <= lead,
                Horizon::Unknown => {
                    !ninfer_holds_indefinitely
                        && !s.switch_to_ninfer
                        && lead > 0.0
                        && if wave_mode {
                            waves_ahead_for_job == 0
                        } else {
                            eff_counted == 0
                        }
                }
            };
            let share_floor = eff_share_ahead < per_share;
            let cap_ok = eff_counted < effective_max_jobs || share_floor;
            let host_ram_ok = host_budget.allows(
                eff_counted,
                next_host_bytes,
                total_told_host_bytes,
                total_preparing_host_bytes,
            );
            let has_untold_wave_before_job = if in_wave0 {
                false
            } else if opens_new_wave.is_some() {
                untold_wave_ahead || open_wave.as_ref().is_some_and(|w| w.has_untold)
            } else {
                untold_wave_ahead
            };
            // Non-Wave-0 telling stays monotonic in queue order: a later job must not leapfrog
            // an earlier untold job blocked by host RAM, or wake a later wave ahead of an untold
            // earlier wave (except Wave 0 EASY backfill, an explicit per-share floor, or an
            // explicit per-job `--prepare-lead-secs` override whose true shadow wait is within
            // its longer preparation lead).
            let explicit_lead_override = job.spec.prepare_lead_secs.is_some();
            let fifo_order_ok = in_wave0
                || (!host_ram_blocked_ahead
                    && (!has_untold_wave_before_job || share_floor || explicit_lead_override));
            let stalled_drain_hold = has_stalled_ahead && any_ready_normal_queued;
            let ready_brake = wave_mode
                && !in_wave0
                && waves_ahead_for_job >= 1
                && ready_waves_for_job >= 2
                && ready_jobs_ahead >= max_ready_jobs
                && eff_share_ahead >= per_share;
            if waiting_untold
                && !job_parked
                && !job_foreign_blocked
                && !in_wave0
                && proximity_ok
                && !host_ram_ok
            {
                host_ram_blocked_ahead = true;
            }
            waiting_untold
                && cap_ok
                && host_ram_ok
                && proximity_ok
                && fifo_order_ok
                && !ready_brake
                && !stalled_drain_hold
        };
        if tells {
            if !job.spec.idle_only {
                total_told_host_bytes = total_told_host_bytes.saturating_add(next_host_bytes);
                total_preparing_host_bytes =
                    total_preparing_host_bytes.saturating_add(next_host_bytes);
            }
            let shadow_wait_secs = if job.spec.idle_only {
                None
            } else {
                match shadow_wait {
                    Horizon::Secs(w) => Some(w),
                    Horizon::Unknown => None,
                }
            };
            told.push((
                side,
                id,
                Telling {
                    counted_ahead: eff_counted,
                    counted_share_ahead: eff_share_ahead,
                    places: effective_max_jobs,
                    per_share,
                    wave: wave_index,
                    shadow_wait_secs,
                    prepare_lead_secs: lead,
                },
            ));
        } else if waiting_untold {
            let shares_set = if shared_bypass { &shared_ahead } else { &ahead };
            untold.insert(
                (side, id),
                Blocker {
                    kind: BlockerKind::PreparingAhead,
                    shares: shares_set.iter().cloned().collect(),
                },
            );
        }

        let is_counted_now = tells || job.counted();
        if job_stalled {
            has_stalled_ahead = true;
        }
        if is_counted_now {
            counted += 1;
            *by_share.entry(job.share.clone()).or_default() += 1;
            ahead.insert(job.share.clone());
            if !job_foreign_blocked {
                shared_counted += 1;
                *shared_by_share.entry(job.share.clone()).or_default() += 1;
                shared_ahead.insert(job.share.clone());
                if job_ready {
                    ready_jobs_ahead += 1;
                }
            }
        }

        // Advance wave packing for all non-idle, non-parked, non-foreign-blocked jobs (even untold ones,
        // so later jobs see the true wave structure and shadow start time ahead of them).
        if !job.spec.idle_only
            && !job_parked
            && !job_foreign_blocked
            && !ninfer_holds_indefinitely
            && !s.switch_to_ninfer
        {
            if in_wave0 {
                if !same_running_group {
                    wave0_parties.insert(party);
                    if let Some(avail) = &mut backfill_avail {
                        *avail -= wave0_extra_vram as i128;
                    }
                    let end = Horizon::Secs(0.0).add(est_gpu);
                    prev_finish = prev_finish.max_with(end);
                    if let Some(w) = &mut open_wave {
                        w.finish = w.finish.max_with(end);
                    }
                }
            } else if joins_open_wave {
                if let Some(w) = &mut open_wave {
                    if w.parties.insert(party) {
                        w.vram = w.vram.saturating_add(need);
                    }
                    w.finish = w.finish.max_with(w.start.add(est_gpu));
                    w.has_counted |= is_counted_now;
                    w.has_untold |= !is_counted_now;
                    w.unparked_jobs += 1;
                    if job_ready {
                        w.ready_jobs += 1;
                    }
                }
            } else if let Some((is_shared, start, init_vram, still_running)) = opens_new_wave {
                close_wave(
                    &mut open_wave,
                    &mut counted_waves_ahead,
                    &mut ready_waves_ahead,
                    &mut untold_wave_ahead,
                    &mut prev_finish,
                    &mut prev_still_running_vram,
                );
                if !is_shared {
                    exclusive_barrier = true;
                }
                let mut parties = HashSet::new();
                parties.insert(party);
                let idx = next_wave_index;
                next_wave_index += 1;
                let finish = start.add(est_gpu);
                open_wave = Some(OpenWave {
                    index: idx,
                    is_shared,
                    vram: init_vram,
                    still_running_vram: still_running,
                    parties,
                    start,
                    finish,
                    has_counted: is_counted_now,
                    has_untold: !is_counted_now,
                    unparked_jobs: 1,
                    ready_jobs: usize::from(job_ready),
                });
            }
        }
    }
    let mut records = Vec::new();
    for (side, id, telling) in &told {
        let job = s.job_mut(*side, *id).expect("waiting job");
        job.place.as_mut().expect("a place").told_at = Some(now_unix());
        d.keep();
        records.push(super::journal::Journal::told_entry(job, telling));
    }
    // The pass's decisions are durable before any place hears them.
    #[cfg(test)]
    d.hooks.preparation.acknowledge();
    if let Err(error) = d.journal.told(records) {
        eprintln!("gpu-queue: {error}");
    }
    for (side, id, _) in told {
        let job = s.job(side, id).expect("waiting job");
        prepare(job);
        eprintln!("gpu-switch: place {} told", job.handle);
    }
    untold
}

/// Tells the place's client to prepare: at telling, and again to a client that reattached.
pub fn prepare(job: &Job) {
    job.send_client(ClientMsg::Prepare { prepare: true });
}

/// The told place of `job`, or why there is none.
fn told(job: &mut Job) -> Result<&mut Place, String> {
    let id = job.id;
    let state = job.state;
    let place = job
        .place
        .as_mut()
        .filter(|place| place.told())
        .ok_or_else(|| "this request is for a told place".to_string())?;
    if state != JobState::Queued {
        return Err(format!("job {id} is no longer queued: {}", state.as_str()));
    }
    Ok(place)
}

/// A told place is prepared, with the final figures of its run; a repeated identical `Ready` changes nothing.
pub fn ready(job: &mut Job, figures: ReadyFigures) -> Result<(), String> {
    let spec = JobSpec {
        vram: figures.vram,
        expected_runtime_secs: figures.expected_runtime_secs,
        max_runtime_secs: figures.max_runtime_secs,
        ..job.spec.clone()
    };
    let place = told(job)?;
    match &place.ready {
        Some(earlier) if *earlier == figures => return Ok(()),
        Some(_) => return Err("a place's Ready figures cannot change".into()),
        None => {}
    }
    spec.validate()?;
    if figures
        .shutdown_grace_secs
        .is_some_and(|s| !s.is_finite() || !(0.0..=60.0).contains(&s))
    {
        return Err("shutdown grace must be 0..60 seconds".into());
    }
    place.ready = Some(figures.clone());
    place.ready_at = Some(now_unix());
    place.waiting = None;
    place.parked = false;
    place.stalled = false;
    place.blocking_since = None;
    job.spec = spec;
    job.shutdown_grace_secs = figures.shutdown_grace_secs;
    Ok(())
}

/// The place now belongs to `to`, a live descendant of its owner: the identities `State::owned_lease`
/// authenticates become `to`'s. Only a told place before its `Ready` is transferred, by its owner, the
/// session's peer. A transfer its previous owner sends again, naming the current owner, changes nothing.
pub fn transfer(job: &mut Job, requester: u32, to: ProcessIdentity) -> Result<(), String> {
    let owner = ProcessIdentity {
        pid: job.runner_pid,
        birth: job.process_started.unwrap_or(0),
    };
    if owner == to && job.transferred_from.is_some_and(|from| from.pid == requester) {
        return Ok(());
    }
    if requester != owner.pid {
        return Err("a place is transferred by its owner".into());
    }
    let unready = job
        .place
        .as_ref()
        .is_some_and(|place| place.told() && place.ready.is_none());
    if !unready {
        return Err("only a told place before its Ready is transferred".into());
    }
    if job.state != JobState::Queued {
        return Err(format!("job {} is no longer queued: {}", job.id, job.state.as_str()));
    }
    let live = crate::procs::living(to.pid) == Some(to.birth);
    if !live || to.pid == owner.pid || !descends(to.pid, owner.pid) {
        return Err("a place is transferred only to a live descendant of its owner".into());
    }
    job.transferred_from = Some(owner);
    job.runner_pid = to.pid;
    job.pid_host = Some(to.pid);
    job.process_started = Some(to.birth);
    Ok(())
}

fn descends(mut pid: u32, root: u32) -> bool {
    let mut seen = BTreeSet::new();
    while seen.insert(pid) {
        if pid == root {
            return true;
        }
        let Some(parent) = crate::procs::parent(pid) else {
            return false;
        };
        pid = parent;
    }
    false
}

/// The place's new owner, to its previous owner when that one resumes: a resume attaches nothing then.
pub fn transferred_from(job: &Job, peer: u32) -> Option<ProcessIdentity> {
    job.transferred_from
        .filter(|from| from.pid == peer && crate::procs::started(peer) == Some(from.birth))
        .map(|_| ProcessIdentity {
            pid: job.runner_pid,
            birth: job.process_started.unwrap_or(0),
        })
}

/// Why a told place's preparation waits; an empty reason ends the wait.
pub fn wait(job: &mut Job, reason: String, parked: bool) -> Result<(), String> {
    let place = told(job)?;
    let reason: String = reason.lines().next().unwrap_or("").chars().take(200).collect();
    place.parked = parked && !reason.is_empty();
    if reason.is_empty() {
        place.stalled = false;
        place.blocking_since = None;
    }
    place.waiting = (!reason.is_empty()).then_some(reason);
    Ok(())
}

/// What a lease reply says of a place, after a resume or reconnect too.
pub fn summary(job: &Job) -> Option<serde_json::Value> {
    job.place.as_ref().map(|place| {
        serde_json::json!({"told": place.told(), "ready": place.ready.is_some(), "parked": place.parked})
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_memory_cap_scales_down_only_when_available_ram_is_tight() {
        const GIB: u64 = 1024 * 1024;
        // 91 GiB host with 46 GiB available -> full max_jobs (16).
        assert_eq!(host_memory_cap_from(4, 16, true, Some((91 * GIB, 46 * GIB))), 16);
        // 91 GiB host with 24 GiB available -> still full 16.
        assert_eq!(host_memory_cap_from(4, 16, true, Some((91 * GIB, 24 * GIB))), 16);
        // 91 GiB host with 16 GiB available (~17.5%) -> throttles smoothly (~10).
        let mid = host_memory_cap_from(4, 16, true, Some((91 * GIB, 16 * GIB)));
        assert!((8..=12).contains(&mid), "expected mid throttle, got {mid}");
        // 91 GiB host with 7 GiB available (<10% and <8 GiB) -> throttles to base_places (4).
        assert_eq!(host_memory_cap_from(4, 16, true, Some((91 * GIB, 7 * GIB))), 4);
        // Throttle disabled -> always full max_jobs.
        assert_eq!(host_memory_cap_from(4, 16, false, Some((91 * GIB, 4 * GIB))), 16);
    }

    #[test]
    fn percentile_uses_most_recent_window_sorted_by_timestamp() {
        let mut samples = Vec::new();
        for i in 0..20 {
            // Earlier 10 samples are slow (100s), later 10 samples are fast (1s).
            let val = if i < 10 { 100.0 } else { 1.0 };
            samples.push((i as f64, val));
        }
        // Last 16 samples contain 6 slow and 10 fast -> median is 1.0s, p80 is 100.0s.
        assert_eq!(percentile(&samples, 0.5), Some(1.0));
        assert_eq!(percentile(&samples, 0.8), Some(100.0));
    }

    #[test]
    fn host_ram_budget_enforces_ceiling_and_reserve_without_double_counting_ready() {
        const GIB_KIB: u64 = 1024 * 1024;
        let cfg: SwitchConfig = serde_json::from_value(serde_json::json!({"listen": []})).unwrap();

        // 91 GiB host with 30 GiB available -> max_host = min(24G, 30%*91G) = 24G, reserve = min(16G, 25%*91G) = 16G.
        let b91 = HostRamBudget::new(&cfg, true, Some((91 * GIB_KIB, 30 * GIB_KIB)));
        assert_eq!(b91.max_host_bytes, Some(24 * GIB));
        assert_eq!(b91.reserve_bytes, Some(16 * GIB));

        // 40 GiB host -> max_host = 12 GiB (30%), reserve = 10 GiB (25%).
        let b40 = HostRamBudget::new(&cfg, true, Some((40 * GIB_KIB, 20 * GIB_KIB)));
        assert_eq!(b40.max_host_bytes, Some(12 * GIB));
        assert_eq!(b40.reserve_bytes, Some(10 * GIB));

        // Wave 1 head job (eff_counted == 0) always wakes regardless of declared size.
        assert!(b91.allows(0, 64 * GIB, 0, 0));

        // 30 GiB avail, 16 GiB reserve -> 14 GiB preparing headroom: 12 GiB preparing + 4 GiB next exceeds reserve.
        assert!(!b91.allows(3, 4 * GIB, 12 * GIB, 12 * GIB));
        // Once those 12 GiB are Ready (already reflected in Linux MemAvailable), total_preparing is 0:
        // 12 + 4 = 16 <= 24 max_host AND 30 - 0 >= 16 + 4 = 20 -> allowed!
        assert!(b91.allows(3, 4 * GIB, 12 * GIB, 0));
        // Total told ceiling (24 GiB) still blocks when total_told + next > 24 GiB even with 0 preparing.
        assert!(!b91.allows(6, 4 * GIB, 24 * GIB, 0));

        // With throttle disabled and no explicit overrides, automatic limits stay off.
        let cfg_off: SwitchConfig = serde_json::from_value(serde_json::json!({
            "listen": [],
            "preparation_memory_throttle": false
        }))
        .unwrap();
        let off = HostRamBudget::new(&cfg_off, true, Some((91 * GIB_KIB, 10 * GIB_KIB)));
        assert_eq!(off.max_host_bytes, None);
        assert_eq!(off.reserve_bytes, None);
        assert!(off.allows(5, 8 * GIB, 40 * GIB, 40 * GIB));
    }
}
