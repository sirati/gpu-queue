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
    now_unix, Blocker, BlockerKind, Category, ClientMsg, ExternalGpuState, GpuAssignment,
    GpuLocation, JobSpec, JobState, Mode, PreparationView, ProcessIdentity, ReadyFigures,
    COLD_START_DEFAULT_SECS,
};
use crate::switch::config::{secs, SwitchConfig};
use crate::switch::daemon::Daemon;
use crate::switch::external::ExternalGpu;
use crate::switch::room::{self, Holder};
use crate::switch::state::{Entry, Job, NPhase, Party, Side, State};

/// Maximum recent samples kept per workload bucket when estimating observed GPU and prep durations.
const SAMPLE_WINDOW: usize = 16;
/// Maximum recent samples kept for Tier 4 share+category calibration ratios (`actual / expected`).
const RATIO_SAMPLE_WINDOW: usize = 32;
/// Floor on historical GPU duration estimates so instantaneous exits cannot cause runaway pipelining.
const MIN_OBSERVED_GPU_SECS: f64 = 0.25;
/// Expected delay from GPU admission until a historically-settling shared job shrinks VRAM via `settle_vram`.
const DEFAULT_SETTLE_DELAY_SECS: f64 = 2.0;
/// If a running shared job has not called `settle_vram` within this elapsed window, fail closed and keep its
/// full declared VRAM rather than predicting a late settle.
const MAX_RUNNING_SETTLE_WAIT_SECS: f64 = 10.0;
/// Short shadow drain window for a `retention.is_some()` teardown job still holding measured NVML VRAM.
const TEARDOWN_DRAIN_SECS: f64 = 1.0;
const TIME_EPS: f64 = 1e-6;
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
    /// Optional external GPU target hint assigned when external lookahead told this place.
    /// Persisted in `state.json` so reattaching clients receive the same target on replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<GpuAssignment>,
    /// Hint GPU ID assigned when external lookahead woke this place (e.g. `"colab-g4:0"`).
    /// Cleared if that specific GPU unregisters while sibling GPUs on the same machine remain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_gpu_id: Option<String>,
    /// Provider name of the remote machine where this place is preparing or staged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_provider: Option<String>,
    /// Instance ID of the remote machine where this place is preparing or staged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_instance_id: Option<String>,
    /// Canonical remote machine display ID (`format_machine_id(provider, instance_id)`),
    /// matching the remote GPU panel's `MACHINE` column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_machine: Option<String>,
    /// Auto-parked after blocking runnable ready jobs for `preparation_stall_secs`; never persisted across
    /// restarts so a reattached place gets a fresh grace window.
    #[serde(skip)]
    pub stalled: bool,
    /// Monotonic instant when this place was told in the current daemon incarnation (for deterministic
    /// elapsed-preparation checks; falls back to `told_at` across daemon restarts).
    #[serde(skip)]
    pub told_instant: Option<Instant>,
    /// Monotonic instant when this told unready place began continuously blocking a runnable ready job.
    #[serde(skip)]
    pub blocking_since: Option<Instant>,
    /// True if this place was told for Wave 0 immediate/EASY-backfill behind an exclusive barrier,
    /// so it does not trigger `last_told_local_pos` proximity bypass for earlier exclusive waiters.
    #[serde(skip)]
    pub told_in_wave0: bool,
}

impl Place {
    pub fn told(&self) -> bool {
        self.told_at.is_some()
    }
    pub fn set_prepared_target(&mut self, target: Option<GpuAssignment>) {
        self.target = target;
        match self
            .target
            .as_ref()
            .filter(|t| t.location == GpuLocation::External)
        {
            Some(t) => {
                self.prepared_gpu_id = Some(t.gpu_id.clone());
                self.prepared_provider = t.provider.clone();
                self.prepared_instance_id = t.instance_id.clone();
                self.prepared_machine = t.machine_id();
            }
            None => {
                self.prepared_gpu_id = None;
                self.prepared_provider = None;
                self.prepared_instance_id = None;
                self.prepared_machine = None;
            }
        }
    }
    pub fn clear_prepared_target(&mut self) {
        self.target = None;
        self.prepared_gpu_id = None;
        self.prepared_provider = None;
        self.prepared_instance_id = None;
        self.prepared_machine = None;
    }
    /// True when this place has an active external preparation target or machine assignment.
    pub fn is_external_prepared(&self) -> bool {
        self.prepared_machine.is_some()
            || self.prepared_instance_id.is_some()
            || self.prepared_gpu_id.is_some()
            || self
                .target
                .as_ref()
                .is_some_and(|t| t.location == GpuLocation::External)
    }
    /// Remote `(provider, instance_id)` where this place is preparing or staged, falling back to
    /// legacy persisted `target` fields when `prepared_*` were absent on disk.
    pub fn prepared_host(&self) -> Option<(&str, &str)> {
        match (
            self.prepared_provider.as_deref(),
            self.prepared_instance_id.as_deref(),
        ) {
            (Some(provider), Some(instance_id)) => Some((provider, instance_id)),
            _ => self
                .target
                .as_ref()
                .filter(|t| t.location == GpuLocation::External)
                .and_then(|t| Some((t.provider.as_deref()?, t.instance_id.as_deref()?))),
        }
    }
    /// Specific remote GPU ID hinted at telling time, if still active. When machine-level
    /// `prepared_*` fields are populated, `prepared_gpu_id` is authoritative (so clearing it when
    /// `:0` unregisters does not fall back to a retargeted sibling `target`).
    pub fn prepared_gpu_hint(&self) -> Option<&str> {
        if self.prepared_gpu_id.is_some()
            || self.prepared_provider.is_some()
            || self.prepared_instance_id.is_some()
            || self.prepared_machine.is_some()
        {
            self.prepared_gpu_id.as_deref()
        } else {
            self.target
                .as_ref()
                .filter(|t| t.location == GpuLocation::External)
                .map(|t| t.gpu_id.as_str())
        }
    }
    /// Canonical remote machine display ID (`format_machine_id(provider, instance_id)`), falling
    /// back to `target.machine_id()` for legacy checkpoints restored without `prepared_machine`.
    pub fn prepared_machine_id(&self) -> Option<String> {
        self.prepared_machine
            .clone()
            .or_else(|| {
                match (
                    self.prepared_provider.as_deref(),
                    self.prepared_instance_id.as_deref(),
                ) {
                    (Some(p), Some(i)) if !i.trim().is_empty() => {
                        Some(crate::protocol::format_machine_id(p, i))
                    }
                    _ => None,
                }
            })
            .or_else(|| self.target.as_ref().and_then(GpuAssignment::machine_id))
    }
    pub fn told_age_secs(&self, now: Instant, now_ts: f64) -> Option<f64> {
        if let Some(inst) = self.told_instant {
            Some(now.saturating_duration_since(inst).as_secs_f64())
        } else {
            self.told_at.map(|ts| (now_ts - ts).max(0.0))
        }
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
                "stalled: preparation timed out blocking queued jobs".into()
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

    fn min_with(self, other: Horizon) -> Self {
        match (self, other) {
            (Horizon::Secs(a), Horizon::Secs(b)) => Horizon::Secs(a.min(b)),
            (Horizon::Secs(a), Horizon::Unknown) | (Horizon::Unknown, Horizon::Secs(a)) => {
                Horizon::Secs(a)
            }
            (Horizon::Unknown, Horizon::Unknown) => Horizon::Unknown,
        }
    }

    fn is_before(self, other: Horizon) -> bool {
        match (self, other) {
            (Horizon::Secs(a), Horizon::Secs(b)) => a + TIME_EPS < b,
            (Horizon::Secs(_), Horizon::Unknown) => true,
            (Horizon::Unknown, _) => false,
        }
    }

    fn same_secs(self, other: Horizon) -> bool {
        match (self, other) {
            (Horizon::Secs(a), Horizon::Secs(b)) => (a - b).abs() <= TIME_EPS,
            _ => false,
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
    pub target: Option<GpuAssignment>,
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
type VramKey = (String, Category, String, u64);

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

fn recent_mean(samples: &[(f64, f64)], min_samples: usize, window: usize) -> Option<f64> {
    if samples.len() < min_samples {
        return None;
    }
    let mut recent: Vec<(f64, f64)> = samples.to_vec();
    recent.sort_by(|a, b| a.0.total_cmp(&b.0));
    let start = recent.len().saturating_sub(window);
    let slice = &recent[start..];
    let sum: f64 = slice.iter().map(|&(_, v)| v).sum();
    Some(sum / slice.len() as f64)
}

fn recent_median(samples: &[(f64, f64)], min_samples: usize, window: usize) -> Option<f64> {
    if samples.len() < min_samples {
        return None;
    }
    let mut recent: Vec<(f64, f64)> = samples.to_vec();
    recent.sort_by(|a, b| a.0.total_cmp(&b.0));
    let start = recent.len().saturating_sub(window);
    let mut vals: Vec<f64> = recent[start..].iter().map(|&(_, v)| v).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) * 0.5)
    }
}

/// Zero-allocation fingerprint of the state fields `RuntimeProfile::from_state` depends on.
/// Avoids rebuilding 7 HashMaps and cloning hundreds of strings on every steady reconcile tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProfileFingerprint {
    jobs: usize,
    finished: usize,
    ready: usize,
    settled_running: usize,
    digest: u64,
}

impl ProfileFingerprint {
    fn of(s: &State) -> Self {
        let mut jobs = 0usize;
        let mut finished = 0usize;
        let mut ready = 0usize;
        let mut settled_running = 0usize;
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            digest ^= v;
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for j in s.jobs() {
            jobs += 1;
            mix(j.id);
            mix(j.runs as u64);
            mix(j.state as u64);
            if matches!(j.state, JobState::Done | JobState::Yielded) && j.runs > 0 {
                finished += 1;
                mix(j.finished_at.unwrap_or(0.0).to_bits());
                mix(j.started_at.unwrap_or(0.0).to_bits());
                mix(j.spec.expected_runtime_secs.unwrap_or(0) as u64);
                mix(j.settled_vram.unwrap_or(0));
            } else if j.state == JobState::Running && j.spec.mode == Mode::Shared && j.spec.vram > 0 {
                if let Some(sv) = j.settled_vram {
                    settled_running += 1;
                    mix(sv);
                    mix(j.telemetry.vram_peak_bytes().unwrap_or(0));
                }
            }
            if let Some(place) = &j.place {
                if let (Some(told), Some(r)) = (place.told_at, place.ready_at) {
                    ready += 1;
                    mix(told.to_bits());
                    mix(r.to_bits());
                }
            }
        }
        Self {
            jobs,
            finished,
            ready,
            settled_running,
            digest,
        }
    }
}

/// Recent observed GPU runtimes, pre-GPU preparation times, and settled VRAM reservations across jobs in `State`.
#[derive(Default)]
pub(crate) struct RuntimeProfile {
    gpu_exact: HashMap<ExactKey, Vec<(f64, f64)>>,
    gpu_cat_exp: HashMap<CatExpKey, Vec<(f64, f64)>>,
    gpu_cat: HashMap<CatKey, Vec<(f64, f64)>>,
    gpu_cat_ratios: HashMap<CatKey, Vec<(f64, f64)>>,
    prep_exact: HashMap<ExactKey, Vec<(f64, f64)>>,
    prep_cat_exp: HashMap<CatExpKey, Vec<(f64, f64)>>,
    prep_cat: HashMap<CatKey, Vec<(f64, f64)>>,
    prep_global: Vec<(f64, f64)>,
    settled_vram: HashMap<VramKey, Vec<(f64, Option<u64>)>>,
}

/// Ensures `s.cached_profile` matches the current structural fingerprint of `s`.
pub(crate) fn refresh_profile(s: &mut State) {
    let fp = ProfileFingerprint::of(s);
    if s.cached_profile.as_ref().is_none_or(|(prev, _)| *prev != fp) {
        let built = RuntimeProfile::from_state(s);
        s.cached_profile = Some((fp, built));
    }
}

/// Runs `f` with an up-to-date `RuntimeProfile`, borrowing `s.cached_profile` with zero
/// allocations when its fingerprint matches `s`.
pub(crate) fn with_profile<R>(s: &State, f: impl FnOnce(&RuntimeProfile) -> R) -> R {
    let fp = ProfileFingerprint::of(s);
    if let Some((prev, prof)) = s.cached_profile.as_ref() {
        if *prev == fp {
            return f(prof);
        }
    }
    let built = RuntimeProfile::from_state(s);
    f(&built)
}

impl RuntimeProfile {
    pub(crate) fn from_state(s: &State) -> Self {
        let mut p = Self::default();
        let now_ts = now_unix();
        for j in s.jobs() {
            let fam = label_family(j.label.as_deref());
            let exact = (
                j.share.clone(),
                j.spec.category,
                j.spec.mode,
                fam.clone(),
                j.spec.expected_runtime_secs,
            );
            let cat_exp = (
                j.share.clone(),
                j.spec.category,
                j.spec.mode,
                j.spec.expected_runtime_secs,
            );
            let cat = (j.share.clone(), j.spec.category, j.spec.mode);
            if matches!(j.state, JobState::Done | JobState::Yielded) && j.runs > 0 {
                if let (Some(st), Some(fin)) = (j.started_at, j.finished_at) {
                    let wall = fin - st;
                    let timed = j
                        .timing
                        .as_ref()
                        .and_then(|t| t.last_run_gpu_seconds(j.runs))
                        .filter(|&g| g.is_finite() && g > 0.0);
                    let dur = timed.unwrap_or(wall);
                    if dur.is_finite() && dur > 0.0 {
                        let clamped = dur.max(MIN_OBSERVED_GPU_SECS);
                        let sample = (fin, clamped);
                        p.gpu_exact.entry(exact.clone()).or_default().push(sample);
                        p.gpu_cat_exp.entry(cat_exp.clone()).or_default().push(sample);
                        p.gpu_cat.entry(cat.clone()).or_default().push(sample);
                        if let Some(exp) = crate::estimate::seconds(j.spec.expected_runtime_secs) {
                            let ratio = clamped / (exp as f64);
                            if ratio.is_finite() && ratio > 0.0 {
                                p.gpu_cat_ratios
                                    .entry(cat.clone())
                                    .or_default()
                                    .push((fin, ratio));
                            }
                        }
                    }
                }
                if j.spec.mode == Mode::Shared && j.spec.vram > 0 {
                    let vram_key = (j.share.clone(), j.spec.category, fam.clone(), j.spec.vram);
                    let settled = j
                        .settled_vram
                        .map(|sv| sv.max(j.telemetry.vram_peak_bytes().unwrap_or(0)));
                    p.settled_vram
                        .entry(vram_key)
                        .or_default()
                        .push((j.finished_at.unwrap_or(0.0), settled));
                }
            } else if j.state == JobState::Running
                && j.spec.mode == Mode::Shared
                && j.spec.vram > 0
            {
                if let Some(sv) = j.settled_vram {
                    let vram_key = (j.share.clone(), j.spec.category, fam.clone(), j.spec.vram);
                    let eff = sv.max(j.telemetry.vram_peak_bytes().unwrap_or(0));
                    p.settled_vram
                        .entry(vram_key)
                        .or_default()
                        .push((now_ts, Some(eff)));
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

    /// Conservative (p80) post-settle VRAM reservation for shared workloads that consistently call
    /// `settle_vram`. Returns `None` if fewer than half of recent runs in the exact workload bucket
    /// settled or if the p80 settled size is not smaller than `j.spec.vram`.
    fn observed_settled_vram(&self, j: &Job) -> Option<u64> {
        if j.spec.mode != Mode::Shared || j.spec.vram == 0 {
            return None;
        }
        let key = (
            j.share.clone(),
            j.spec.category,
            label_family(j.label.as_deref()),
            j.spec.vram,
        );
        let samples = self.settled_vram.get(&key)?;
        if samples.is_empty() {
            return None;
        }
        let mut recent = samples.clone();
        recent.sort_by(|a, b| a.0.total_cmp(&b.0));
        let start = recent.len().saturating_sub(SAMPLE_WINDOW);
        let window = &recent[start..];
        let mut settled: Vec<u64> = window.iter().filter_map(|&(_, v)| v).collect();
        if settled.is_empty() || settled.len().saturating_mul(2) < window.len() {
            return None;
        }
        settled.sort_unstable();
        let idx = (((settled.len() - 1) as f64) * 0.8).round() as usize;
        let p80 = settled[idx];
        (p80 < j.spec.vram).then_some(p80)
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

    fn train_gpu_secs(&self, j: &Job) -> Option<f64> {
        let expected = crate::estimate::seconds(j.spec.expected_runtime_secs).map(|s| s as f64);
        let is_continued = if matches!(j.state, JobState::Running | JobState::Stopping) {
            j.runs > 1
        } else {
            j.runs > 0
        };
        let observed = if is_continued {
            let own_last_run = j
                .timing
                .as_ref()
                .and_then(|t| t.last_run_gpu_seconds(j.runs))
                .filter(|&g| g.is_finite() && g > 0.0)
                .or_else(|| {
                    j.turn_receipts
                        .last()
                        .map(|r| r.gpu_seconds)
                        .filter(|&g| g.is_finite() && g > 0.0)
                })
                .or_else(|| match (j.started_at, j.finished_at) {
                    (Some(st), Some(fin)) if fin > st && (fin - st).is_finite() => Some(fin - st),
                    _ => None,
                });
            let bucket_obs = self.observed_gpu_secs(j);
            match (own_last_run, bucket_obs) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            }
        } else {
            None
        };
        match (expected, is_continued) {
            (Some(exp), true) => Some(observed.map_or(exp, |obs| exp.max(obs))),
            (Some(exp), false) => Some(exp),
            (None, true) => observed,
            (None, false) => self.observed_gpu_secs(j),
        }
    }

    /// Calibrated shadow-timeline GPU runtime estimate (seconds) for both queued and running jobs:
    /// 1. `Category::Train`: face value `expected` (or `max(expected, observed)` on continued runs).
    /// 2. Exact bucket `(share, category, mode, label_family, expected)` (`>= 1` sample): recent mean.
    /// 3. Category+expected bucket `(share, category, mode, expected)` (`>= 2` samples): recent mean.
    /// 4. Share+category ratio `(share, category, mode)` (`>= 4` samples):
    ///    `expected * median(actual / expected)` over recent samples.
    /// 5. Cold-start fallback (`< 4` ratio samples): `observed_gpu_secs` or declared `expected_runtime_secs`.
    pub(crate) fn shadow_est_gpu_secs(&self, j: &Job) -> Option<f64> {
        if j.spec.category == Category::Train {
            return self.train_gpu_secs(j);
        }
        let expected = crate::estimate::seconds(j.spec.expected_runtime_secs).map(|s| s as f64);

        // Tier 2: Exact bucket `(share, category, mode, label_family, expected)` with >= 1 sample.
        let fam = label_family(j.label.as_deref());
        let exact = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            fam,
            j.spec.expected_runtime_secs,
        );
        if let Some(mean) = self
            .gpu_exact
            .get(&exact)
            .and_then(|s| recent_mean(s, 1, SAMPLE_WINDOW))
        {
            return Some(mean);
        }

        // Tier 3: Category+expected bucket `(share, category, mode, expected)` with >= 2 samples.
        let cat_exp = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            j.spec.expected_runtime_secs,
        );
        if let Some(mean) = self
            .gpu_cat_exp
            .get(&cat_exp)
            .and_then(|s| recent_mean(s, 2, SAMPLE_WINDOW))
        {
            return Some(mean);
        }

        // Tier 4: Share+category ratio `(share, category, mode)` with >= 4 samples:
        // `expected * median(actual / expected)` over last 32 samples (when expected > 0).
        if let Some(exp) = expected {
            let cat = (j.share.clone(), j.spec.category, j.spec.mode);
            if let Some(med_ratio) = self
                .gpu_cat_ratios
                .get(&cat)
                .and_then(|s| recent_median(s, 4, RATIO_SAMPLE_WINDOW))
            {
                return Some((exp * med_ratio).max(MIN_OBSERVED_GPU_SECS));
            }
        }

        // Tier 5: Cold-start fallback preserving existing observed/declared behavior when < 4 ratio samples exist.
        self.observed_gpu_secs(j).or(expected)
    }

    /// 5-tier calibrated per-job GPU runtime estimate (seconds, before handover floor):
    /// 1. `Category::Train`: declared `expected_runtime_secs` at face value (`1.0x`), or
    ///    `max(expected, observed)` on continued runs (`runs > 0` queued / `runs > 1` running).
    /// 2. Exact bucket `(share, category, mode, label_family, expected)` with `>= 2` samples:
    ///    mean of last 16 samples.
    /// 3. Category+expected bucket `(share, category, mode, expected)` with `>= 2` samples:
    ///    mean of last 16 samples.
    /// 4. Share+category bucket `(share, category, mode)` with `>= 4` samples:
    ///    `expected * median(actual / expected)` over last 32 samples (when `expected > 0`).
    /// 5. Cold-start fallback: `expected * category_prior`, or `10.0s` when `expected` is omitted.
    pub(crate) fn calibrated_gpu_secs(&self, j: &Job) -> f64 {
        let expected = crate::estimate::seconds(j.spec.expected_runtime_secs).map(|s| s as f64);

        // Tier 1: Category::Train — face value (1.0x) on fresh runs, or max(expected, observed)
        // on continued runs so short yields never shrink multi-hour training demand.
        if j.spec.category == Category::Train {
            return self.train_gpu_secs(j).unwrap_or(COLD_START_DEFAULT_SECS);
        }

        // Tier 2: Exact bucket `(share, category, mode, label_family, expected)` with >= 2 samples.
        let fam = label_family(j.label.as_deref());
        let exact = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            fam,
            j.spec.expected_runtime_secs,
        );
        if let Some(mean) = self
            .gpu_exact
            .get(&exact)
            .and_then(|s| recent_mean(s, 2, SAMPLE_WINDOW))
        {
            return mean;
        }

        // Tier 3: Category+expected bucket `(share, category, mode, expected)` with >= 2 samples.
        let cat_exp = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            j.spec.expected_runtime_secs,
        );
        if let Some(mean) = self
            .gpu_cat_exp
            .get(&cat_exp)
            .and_then(|s| recent_mean(s, 2, SAMPLE_WINDOW))
        {
            return mean;
        }

        // Tier 4: Share+category bucket `(share, category, mode)` with >= 4 samples:
        // `expected * median(actual / expected)` over last 32 samples (when expected > 0).
        if let Some(exp) = expected {
            let cat = (j.share.clone(), j.spec.category, j.spec.mode);
            if let Some(med_ratio) = self
                .gpu_cat_ratios
                .get(&cat)
                .and_then(|s| recent_median(s, 4, RATIO_SAMPLE_WINDOW))
            {
                return exp * med_ratio;
            }
        }

        // Tier 5: Cold-start fallback.
        match expected {
            Some(exp) => exp * j.spec.category.cold_start_prior(),
            None => COLD_START_DEFAULT_SECS,
        }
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

    fn observed_prep_exact_p80(&self, j: &Job) -> Option<f64> {
        let fam = label_family(j.label.as_deref());
        let exact = (
            j.share.clone(),
            j.spec.category,
            j.spec.mode,
            fam,
            j.spec.expected_runtime_secs,
        );
        self.prep_exact.get(&exact).and_then(|s| percentile(s, 0.8))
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
        let max_lead = (cfg.preparation_lead_secs * 6.0).max(300.0);
        // Never shrink below the configured lead window, and expand automatically if observed
        // pre-GPU preparation takes longer than `preparation_lead_secs`.
        cfg.preparation_lead_secs.max(adaptive).min(max_lead)
    }
}

/// Minimum age before re-reading `/proc/meminfo` (avoids repeated reads on back-to-back reconcile/status ticks).
const MEMINFO_CACHE_TTL: Duration = Duration::from_millis(250);

/// Parsed RAM and swap figures from `/proc/meminfo`, all in KiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemInfoKib {
    pub total_kib: u64,
    pub avail_kib: u64,
    pub swap_total_kib: u64,
    pub swap_free_kib: u64,
}

fn parse_meminfo_fields(text: &str) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
    let mut total = None;
    let mut avail = None;
    let mut swap_total = None;
    let mut swap_free = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            swap_total = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("SwapFree:") {
            swap_free = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
        if total.is_some() && avail.is_some() && swap_total.is_some() && swap_free.is_some() {
            break;
        }
    }
    (total, avail, swap_total, swap_free)
}

fn parse_meminfo_complete_buf(buf: &[u8]) -> Option<MemInfoKib> {
    let slice = if buf.ends_with(b"\n") {
        buf
    } else {
        let end = buf.iter().rposition(|&b| b == b'\n')?;
        &buf[..=end]
    };
    let text = std::str::from_utf8(slice).ok()?;
    let (total_kib, avail_kib, swap_total_kib, swap_free_kib) = parse_meminfo_fields(text);
    let swap_total_kib = swap_total_kib?;
    let swap_free_kib = swap_free_kib?.min(swap_total_kib);
    Some(MemInfoKib {
        total_kib: total_kib?,
        avail_kib: avail_kib?,
        swap_total_kib,
        swap_free_kib,
    })
}

fn parse_meminfo_kib(text: &str) -> Option<MemInfoKib> {
    let (total_kib, avail_kib, swap_total_kib, swap_free_kib) = parse_meminfo_fields(text);
    let swap_total_kib = swap_total_kib.unwrap_or(0);
    let swap_free_kib = swap_free_kib.unwrap_or(0).min(swap_total_kib);
    Some(MemInfoKib {
        total_kib: total_kib?,
        avail_kib: avail_kib?,
        swap_total_kib,
        swap_free_kib,
    })
}

fn read_meminfo_full_kib() -> Option<MemInfoKib> {
    use std::io::Read;
    use std::sync::Mutex;

    static CACHE: Mutex<Option<(Instant, MemInfoKib)>> = Mutex::new(None);
    let now = Instant::now();
    if let Some((at, cached)) = *CACHE.lock().unwrap_or_else(|e| e.into_inner()) {
        if now.saturating_duration_since(at) < MEMINFO_CACHE_TTL {
            return Some(cached);
        }
    }
    // `MemTotal`, `MemAvailable`, `SwapTotal`, and `SwapFree` normally sit within the first ~500
    // bytes of `/proc/meminfo` (~1.7 KiB total). Reading into a 2048-byte stack buffer performs a
    // single `read(2)` syscall with zero heap allocations on standard kernels, falling back to a
    // full read if any field is beyond 2 KiB or omitted (treating absent swap lines as 0).
    let mut file = std::fs::File::open("/proc/meminfo").ok()?;
    let mut buf = [0u8; 2048];
    let n = file.read(&mut buf).ok()?;
    let parsed = match parse_meminfo_complete_buf(&buf[..n]) {
        Some(m) => m,
        None => {
            drop(file);
            let text = std::fs::read_to_string("/proc/meminfo").ok()?;
            parse_meminfo_kib(&text)?
        }
    };
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((now, parsed));
    Some(parsed)
}

fn read_meminfo_kib() -> Option<(u64, u64)> {
    read_meminfo_full_kib().map(|m| (m.total_kib, m.avail_kib))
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

pub(crate) fn current_meminfo_full_kib(d: &Daemon) -> Option<MemInfoKib> {
    #[cfg(test)]
    {
        let mem_hook = *d.hooks.meminfo_kib.lock().unwrap_or_else(|e| e.into_inner());
        let swap_hook = *d.hooks.swapinfo_kib.lock().unwrap_or_else(|e| e.into_inner());
        match (mem_hook, swap_hook) {
            (Some((total_kib, avail_kib)), Some((swap_total_kib, swap_free_kib))) => {
                return Some(MemInfoKib {
                    total_kib,
                    avail_kib,
                    swap_total_kib,
                    swap_free_kib,
                });
            }
            (Some((total_kib, avail_kib)), None) => {
                return Some(MemInfoKib {
                    total_kib,
                    avail_kib,
                    swap_total_kib: 0,
                    swap_free_kib: 0,
                });
            }
            (None, Some((swap_total_kib, swap_free_kib))) => {
                let (total_kib, avail_kib) = read_meminfo_kib()?;
                return Some(MemInfoKib {
                    total_kib,
                    avail_kib,
                    swap_total_kib,
                    swap_free_kib,
                });
            }
            (None, None) => {}
        }
    }
    #[cfg(not(test))]
    let _ = d;
    read_meminfo_full_kib()
}

/// Returns this host's total physical RAM in bytes from cached `/proc/meminfo`.
pub(crate) fn read_local_total_ram_bytes() -> Option<u64> {
    read_meminfo_kib().map(|(total_kib, _)| total_kib.saturating_mul(1024))
}

/// Host-RAM telling guard: enforces a ceiling on total host RAM held across all counted local
/// queued jobs (`Preparing + Ready`) plus a free-RAM reserve against `MemAvailable` subtracting
/// only the remaining *unallocated* headroom (`declared.saturating_sub(rss)`) of `Preparing`
/// (not yet `Ready`) jobs so RSS already reflected in `/proc/meminfo` `MemAvailable` is never
/// double-counted, plus `/proc/meminfo` swap-pressure and acute-swap-exhaustion gates. External
/// lookahead is decoupled from `max_host_bytes` and checks `external_reserve_bytes` and
/// `swap_pressure` against local `MemAvailable`/swap to protect the local host against OOM.
#[derive(Debug, Clone, Copy)]
struct HostRamBudget {
    max_host_bytes: Option<u64>,
    reserve_bytes: Option<u64>,
    external_reserve_bytes: Option<u64>,
    avail_bytes: Option<u64>,
    swap_pressure: bool,
    acute_swap_pressure: bool,
}

impl HostRamBudget {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(cfg: &SwitchConfig, wave_mode: bool, meminfo_kib: Option<(u64, u64)>) -> Self {
        Self::new_with_swap(cfg, wave_mode, meminfo_kib, None)
    }

    fn new_with_swap(
        cfg: &SwitchConfig,
        wave_mode: bool,
        meminfo_kib: Option<(u64, u64)>,
        swapinfo_kib: Option<(u64, u64)>,
    ) -> Self {
        let meminfo_bytes = meminfo_kib
            .map(|(tot, avail)| (tot.saturating_mul(1024), avail.saturating_mul(1024)));
        let swapinfo_bytes = swapinfo_kib
            .map(|(tot, free)| (tot.saturating_mul(1024), free.saturating_mul(1024)));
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
        let external_reserve_bytes = cfg.preparation_host_reserve_bytes.or_else(|| {
            cfg.preparation_memory_throttle
                .then(|| meminfo_bytes.map(|(tot, _)| (16 * GIB).min(tot / 4)))
                .flatten()
        });
        let (swap_pressure, acute_swap_pressure) = if cfg.preparation_memory_throttle {
            match swapinfo_bytes {
                Some((swap_total, swap_free)) if swap_total >= GIB => (
                    swap_free < (swap_total / 5).min(4 * GIB),
                    swap_free < (swap_total / 20).min(GIB),
                ),
                _ => (false, false),
            }
        } else {
            (false, false)
        };
        Self {
            max_host_bytes,
            reserve_bytes,
            external_reserve_bytes,
            avail_bytes: meminfo_bytes.map(|(_, avail)| avail),
            swap_pressure,
            acute_swap_pressure,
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
        if self.swap_pressure {
            return false;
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

    /// Empty-GPU backup wakeups bypass `max_host_bytes` (so e.g. a second large job can overlap
    /// behind a slow/stuck head) while strictly enforcing `reserve_bytes` against live
    /// `MemAvailable` and halting under acute swap exhaustion so host RAM never OOMs.
    fn allows_reserve_only(&self, next_bytes: u64, total_preparing_bytes: u64) -> bool {
        if self.acute_swap_pressure {
            return false;
        }
        if let (Some(reserve), Some(avail)) = (self.reserve_bytes, self.avail_bytes) {
            if avail.saturating_sub(total_preparing_bytes) < reserve.saturating_add(next_bytes) {
                return false;
            }
        }
        true
    }

    /// External lookahead bypasses the local `max_host_bytes` ceiling (payloads pre-stage into
    /// abundant remote host RAM) while still enforcing `reserve_bytes` against local `MemAvailable`
    /// and pausing speculative depth under local swap pressure so the local host never OOMs, even
    /// if local NVML wave mode is inactive.
    fn allows_external_reserve_only(&self, next_bytes: u64, total_preparing_bytes: u64) -> bool {
        if self.swap_pressure {
            return false;
        }
        if let (Some(reserve), Some(avail)) = (self.external_reserve_bytes, self.avail_bytes) {
            if avail.saturating_sub(total_preparing_bytes) < reserve.saturating_add(next_bytes) {
                return false;
            }
        }
        true
    }
}

/// Computes how many queued places may be prepared ahead for one active external GPU slot.
/// Uses `external_preparation_places_per_gpu` (default 8) as the baseline, scales up with
/// reported remote free host RAM (`host_ram_total_bytes - host_ram_used_bytes`) up to
/// `effective_external_preparation_max_places_per_gpu()` (default 32), clamps down when remote
/// host RAM is tight (keeping at least 1 slot when enabled so an idle paid GPU is not starved),
/// and caps `Provisioning` slots at the base depth while booting.
pub(crate) fn external_lookahead_depth(
    cfg: &SwitchConfig,
    gpu: &ExternalGpu,
    sibling_gpus_on_machine: usize,
) -> usize {
    let base = cfg.external_preparation_places_per_gpu;
    if base == 0 || !gpu.accepts_lookahead_now() {
        return 0;
    }
    let max_places = cfg
        .effective_external_preparation_max_places_per_gpu()
        .max(base);
    let ceiling = if gpu.state == ExternalGpuState::Provisioning {
        base
    } else {
        max_places
    };
    let remote_total = gpu
        .telemetry
        .host_ram_total_bytes
        .or(gpu.host_ram_total_bytes)
        .filter(|&t| t > 0);
    let Some(total) = remote_total else {
        return base.min(ceiling);
    };
    let used = gpu.telemetry.host_ram_used_bytes.unwrap_or(0);
    let free = total.saturating_sub(used);
    let reserve = cfg
        .external_preparation_remote_ram_reserve_bytes
        .min(total / 4);
    let usable = free.saturating_sub(reserve);
    let usable_per_gpu = usable / (sibling_gpus_on_machine.max(1) as u64);
    let per_job = cfg.external_preparation_remote_bytes_per_job.max(1);
    let ram_slots = (usable_per_gpu / per_job) as usize;
    ram_slots.clamp(1, ceiling)
}

/// Elapsed preparation time after which an empty GPU (`running == 0`, zero ready jobs) wakes
/// additional backup jobs/waves in line order so a slow or hung head cannot starve an idle card.
fn empty_gpu_backup_secs(cfg: &SwitchConfig) -> Option<f64> {
    if cfg.preparation_stall_secs <= 0.0 || cfg.preparation_lead_secs <= 0.0 {
        return None;
    }
    Some((cfg.preparation_stall_secs / 10.0).min(5.0).clamp(1.0, 5.0))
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

/// A running or shadow-scheduled GPU occupancy interval tracked by `ShadowGpu`.
#[derive(Debug, Clone)]
struct ShadowGrant {
    party: Party,
    start: Horizon,
    entry_vram: u64,
    /// Optional hot-settle drop `(at_horizon, settled_vram)` where `settled_vram < entry_vram`.
    settle: Option<(Horizon, u64)>,
    finish: Horizon,
    is_exclusive: bool,
    /// True for jobs currently running on the card or Wave 0 EASY-backfill grants ahead of an exclusive barrier.
    is_wave0_or_running: bool,
}

/// Event-based shadow timeline of GPU VRAM occupancy across running and queued jobs.
struct ShadowGpu {
    card_cap: Option<u64>,
    foreign_active: bool,
    /// Persistent non-job card VRAM (e.g. display/unattributed residual) present at `t = 0`.
    overhead_vram: u64,
    /// Running jobs plus Wave-0 EASY-backfill grants (used for Wave-0 checks only).
    wave0: Vec<ShadowGrant>,
    /// Active non-expired grants at/after `shared_fifo_floor` (pruned as time advances so `len` stays
    /// bounded by the number of concurrent jobs that fit on the card, never growing with queue length).
    frontier: Vec<ShadowGrant>,
    /// Latest completion horizon across every grant ever pushed.
    max_finish: Horizon,
    /// Latest completion horizon across every exclusive grant ever pushed.
    max_exclusive_finish: Horizon,
}

impl ShadowGpu {
    fn new(
        card_cap: Option<u64>,
        foreign_active: bool,
        overhead_vram: u64,
        running_grants: Vec<ShadowGrant>,
    ) -> Self {
        let mut s = Self {
            card_cap,
            foreign_active,
            overhead_vram,
            wave0: Vec::with_capacity(running_grants.len()),
            frontier: Vec::with_capacity(running_grants.len()),
            max_finish: Horizon::Secs(0.0),
            max_exclusive_finish: Horizon::Secs(0.0),
        };
        for g in running_grants {
            s.push(g);
        }
        s
    }

    fn all_finish(&self) -> Horizon {
        self.max_finish
    }

    fn push(&mut self, grant: ShadowGrant) {
        self.max_finish = self.max_finish.max_with(grant.finish);
        if grant.is_exclusive {
            self.max_exclusive_finish = self.max_exclusive_finish.max_with(grant.finish);
        }
        if grant.is_wave0_or_running {
            if self.card_cap.is_some() || grant.is_exclusive {
                self.wave0.push(grant.clone());
            }
        }
        if grant.is_exclusive {
            // An exclusive grant starts at/after every earlier grant's finish, so earlier frontier entries
            // are finished before it starts (unless this is a running/startup grant alongside Wave 0).
            if !grant.is_wave0_or_running {
                self.frontier.clear();
            }
            self.frontier.push(grant);
        } else if self.card_cap.is_some() {
            self.frontier.push(grant);
        }
    }

    fn prune_frontier(&mut self, floor: Horizon) {
        let Horizon::Secs(t_floor) = floor else {
            return;
        };
        self.frontier.retain(|g| match g.finish {
            Horizon::Secs(f) => f > t_floor + TIME_EPS,
            Horizon::Unknown => true,
        });
    }

    /// Checks whether a shared job (`entry_need`, `party`) fits on the shadow GPU at time `t`.
    /// Returns `(exclusive_blocked, fits)`.
    fn fits_at(&self, t: f64, entry_need: u64, party: &Party, wave0_only: bool) -> (bool, bool) {
        let grants = if wave0_only { &self.wave0 } else { &self.frontier };
        let Some(cap) = self.card_cap else {
            for g in grants {
                if !g.is_exclusive {
                    continue;
                }
                let started = match g.start {
                    Horizon::Secs(s) => s <= t + TIME_EPS,
                    Horizon::Unknown => false,
                };
                let not_finished = match g.finish {
                    Horizon::Secs(f) => f > t + TIME_EPS,
                    Horizon::Unknown => true,
                };
                if started && not_finished {
                    return (true, false);
                }
            }
            return (false, true);
        };
        let mut same_party = false;
        let mut other_parties_count = 0usize;
        let mut others_vram = 0u64;
        // Only lease groups (`Party::Group`) can share a party across distinct grants; track them in a tiny Vec.
        let mut group_vram: Vec<(&Party, u64)> = Vec::new();
        for g in grants {
            let started = match g.start {
                Horizon::Secs(s) => s <= t + TIME_EPS,
                Horizon::Unknown => false,
            };
            let not_finished = match g.finish {
                Horizon::Secs(f) => f > t + TIME_EPS,
                Horizon::Unknown => true,
            };
            if !started || !not_finished {
                continue;
            }
            if g.is_exclusive {
                return (true, false);
            }
            if &g.party == party {
                same_party = true;
                continue;
            }
            let vram = match g.settle {
                Some((Horizon::Secs(ts), sv)) if t + TIME_EPS >= ts => sv,
                _ => g.entry_vram,
            };
            match &g.party {
                Party::Alone(_, _) => {
                    other_parties_count += 1;
                    others_vram = others_vram.saturating_add(vram);
                }
                Party::Group(_, _) => {
                    if let Some((_, cur)) = group_vram.iter_mut().find(|(p, _)| *p == &g.party) {
                        *cur = (*cur).max(vram);
                    } else {
                        group_vram.push((&g.party, vram));
                    }
                }
            }
        }
        if same_party {
            return (false, true);
        }
        for (_, v) in group_vram {
            other_parties_count += 1;
            others_vram = others_vram.saturating_add(v);
        }
        if !self.foreign_active && other_parties_count == 0 {
            return (false, true);
        }
        let fits = self
            .overhead_vram
            .saturating_add(others_vram)
            .saturating_add(entry_need)
            <= cap;
        (false, fits)
    }

    /// Earliest shadow time `>= min_start` at which a shared job (`entry_need`, `party`) fits in VRAM.
    fn earliest_shared_start(
        &self,
        min_start: Horizon,
        entry_need: u64,
        party: &Party,
        wave0_only: bool,
    ) -> Horizon {
        let mut t0 = match min_start {
            Horizon::Secs(t) => t,
            Horizon::Unknown => return Horizon::Unknown,
        };
        if !wave0_only {
            match self.max_exclusive_finish {
                Horizon::Unknown => return Horizon::Unknown,
                Horizon::Secs(f) if f > t0 => t0 = f,
                Horizon::Secs(_) => {}
            }
        }
        if self.card_cap.is_none() {
            if !wave0_only {
                return Horizon::Secs(t0);
            }
            let (excl, fits) = self.fits_at(t0, entry_need, party, true);
            return if !excl && fits {
                Horizon::Secs(t0)
            } else {
                Horizon::Unknown
            };
        }
        // Fast path: check `t0` first without allocating/sorting candidate times.
        let (excl0, fits0) = self.fits_at(t0, entry_need, party, wave0_only);
        if !excl0 && fits0 {
            return Horizon::Secs(t0);
        }
        let grants = if wave0_only { &self.wave0 } else { &self.frontier };
        let mut times = Vec::with_capacity(grants.len() * 2);
        for g in grants {
            if let Some((Horizon::Secs(ts), _)) = g.settle {
                if ts > t0 + TIME_EPS {
                    times.push(ts);
                }
            }
            if let Horizon::Secs(tf) = g.finish {
                if tf > t0 + TIME_EPS {
                    times.push(tf);
                }
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        times.dedup_by(|a, b| (*a - *b).abs() <= TIME_EPS);
        for t in times {
            let (excl, fits) = self.fits_at(t, entry_need, party, wave0_only);
            if !excl && fits {
                return Horizon::Secs(t);
            }
        }
        Horizon::Unknown
    }
}

/// An open queued GPU wave packed from consecutive line entries that execute concurrently.
struct OpenWave {
    index: usize,
    is_shared: bool,
    start: Horizon,
    /// Earliest completion time of any job in this wave (marks when the next wave can start replacing it).
    earliest_finish: Horizon,
    /// Steady-state (settled) VRAM sum for `Horizon::Unknown` wave packing.
    unknown_settled_vram: u64,
    parties: HashSet<Party>,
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
    }
}

/// Builds the predicted hot-settle transition for a queued shared job starting at `start`.
fn queued_settle_event(
    start: Horizon,
    est_gpu: Option<f64>,
    entry_need: u64,
    observed_settled: Option<u64>,
) -> Option<(Horizon, u64)> {
    let settled = observed_settled.filter(|&sv| sv < entry_need)?;
    let Horizon::Secs(ts) = start else {
        return None;
    };
    let delay = match est_gpu {
        Some(g) => DEFAULT_SETTLE_DELAY_SECS.min(g * 0.5).max(0.1),
        None => DEFAULT_SETTLE_DELAY_SECS,
    };
    if est_gpu.is_some_and(|g| delay + TIME_EPS >= g) {
        return None;
    }
    Some((Horizon::Secs(ts + delay), settled))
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
    let has_untold_normal = s.line().iter().any(|(_, entry)| match *entry {
        Entry::Job(side, id) => s.job(side, id).is_some_and(|j| {
            !j.spec.idle_only && j.place.as_ref().is_some_and(|place| !place.told())
        }),
        Entry::Ninfer => false,
    });
    if has_untold_normal {
        refresh_profile(s);
    }
    let cached_profile = if has_untold_normal {
        s.cached_profile.take()
    } else {
        None
    };
    let empty_profile = RuntimeProfile::default();
    let profile = cached_profile
        .as_ref()
        .map(|(_, p)| p)
        .unwrap_or(&empty_profile);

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
    struct RunningPartyInfo {
        remaining: Option<f64>,
        is_exclusive: bool,
        all_retention: bool,
        /// Predicted post-settle VRAM and settle time when all jobs in the party are unsettled shared jobs
        /// from a workload bucket that consistently settles.
        settle_hint: Option<(f64, u64)>,
        can_settle: bool,
    }
    let mut party_info: HashMap<Party, RunningPartyInfo> = HashMap::new();
    for j in s.running() {
        if let Some(r) = running_horizon.backfill_remaining(&d.config, j, now) {
            backfill_window = backfill_window.max(r);
        }
        let hist_gpu = if has_untold_normal {
            profile.shadow_est_gpu_secs(j)
        } else {
            None
        };
        let rem = running_horizon.finish_remaining_with_estimate(&d.config, j, now, hist_gpu);
        match rem {
            Some(r) => finish_window = finish_window.max(r),
            None => any_running_unknown = true,
        }
        let is_excl = j.mode() == Mode::Exclusive || j.exclusive_starting();
        let is_ret = j.retention.is_some();
        let elapsed = j
            .admitted_at
            .map(|a| now.saturating_duration_since(a).as_secs_f64())
            .unwrap_or(0.0);
        let settle_hint = if has_untold_normal
            && !is_excl
            && !is_ret
            && j.settled_vram.is_none()
            && elapsed < MAX_RUNNING_SETTLE_WAIT_SECS
        {
            profile.observed_settled_vram(j).and_then(|sv| {
                let delay = (DEFAULT_SETTLE_DELAY_SECS - elapsed).max(0.25);
                if rem.is_none_or(|r| delay + TIME_EPS < r) {
                    Some((delay, sv))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let job_can_settle = settle_hint.is_some();
        party_info
            .entry(j.party())
            .and_modify(|info| {
                info.remaining = match (info.remaining, rem) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                info.is_exclusive |= is_excl;
                info.all_retention &= is_ret;
                info.can_settle &= job_can_settle;
                if info.can_settle {
                    if let (Some((d1, v1)), Some((d2, v2))) = (info.settle_hint, settle_hint) {
                        info.settle_hint = Some((d1.max(d2), v1.max(v2)));
                    }
                } else {
                    info.settle_hint = None;
                }
            })
            .or_insert(RunningPartyInfo {
                remaining: rem,
                is_exclusive: is_excl,
                all_retention: is_ret,
                settle_hint,
                can_settle: job_can_settle,
            });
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

    let (avail_now, wave_capacity, overhead_vram, running_grants) =
        if let Some((card, (total, free))) = fresh_card.and_then(|c| c.memory.map(|m| (c, m))) {
            let mut parties: HashMap<Party, Holder> = HashMap::new();
            for j in s.running() {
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
                if j.retention.is_none() {
                    holder.declared = holder.declared.max(j.join_reservation());
                }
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
            let unattr_declared: u64 = others
                .iter()
                .filter(|h| h.actual.is_none())
                .map(|h| h.declared)
                .fold(0u64, u64::saturating_add);
            let foreign_used = if foreign_active && all_attr {
                used.saturating_sub(attr_actual)
            } else {
                0
            };
            let cap = total.saturating_sub(foreign_used);
            let residual_used = used.saturating_sub(attr_actual);
            let overhead = if foreign_active && all_attr {
                0
            } else if all_attr {
                residual_used
            } else {
                residual_used.saturating_sub(unattr_declared)
            };
            let mut grants = Vec::with_capacity(parties.len());
            for (party, holder) in parties {
                let Some(info) = party_info.get(&party) else {
                    continue;
                };
                let entry_vram = if info.is_exclusive {
                    cap
                } else {
                    match holder.actual {
                        Some(a) => holder.declared.max(a),
                        None => holder.declared,
                    }
                };
                let finish = if info.all_retention {
                    Horizon::Secs(if entry_vram > 0 { TEARDOWN_DRAIN_SECS } else { 0.0 })
                } else {
                    match info.remaining {
                        Some(r) => Horizon::Secs(r),
                        None => Horizon::Unknown,
                    }
                };
                let settle = if !info.is_exclusive && !info.all_retention {
                    holder.actual.and_then(|actual| {
                        let (delay, sv) = info.settle_hint?;
                        let target = sv.max(actual);
                        (target < entry_vram).then_some((Horizon::Secs(delay), target))
                    })
                } else {
                    None
                };
                grants.push(ShadowGrant {
                    party,
                    start: Horizon::Secs(0.0),
                    entry_vram,
                    settle,
                    finish,
                    is_exclusive: info.is_exclusive,
                    is_wave0_or_running: true,
                });
            }
            (Some(avail), Some(cap), overhead, grants)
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
            let mut grants = Vec::with_capacity(party_info.len());
            for (party, info) in &party_info {
                let declared = declared_by_party.get(party).copied().unwrap_or(0);
                let entry_vram = if info.is_exclusive { total } else { declared };
                let finish = if info.all_retention {
                    Horizon::Secs(0.0)
                } else {
                    match info.remaining {
                        Some(r) => Horizon::Secs(r),
                        None => Horizon::Unknown,
                    }
                };
                let settle = if !info.is_exclusive && !info.all_retention {
                    info.settle_hint.and_then(|(delay, sv)| {
                        (sv < entry_vram).then_some((Horizon::Secs(delay), sv))
                    })
                } else {
                    None
                };
                grants.push(ShadowGrant {
                    party: party.clone(),
                    start: Horizon::Secs(0.0),
                    entry_vram,
                    settle,
                    finish,
                    is_exclusive: info.is_exclusive,
                    is_wave0_or_running: true,
                });
            }
            (Some(avail), Some(total), 0, grants)
        } else {
            let mut grants = Vec::with_capacity(party_info.len());
            for (party, info) in &party_info {
                let finish = if info.all_retention {
                    Horizon::Secs(0.0)
                } else {
                    match info.remaining {
                        Some(r) => Horizon::Secs(r),
                        None => Horizon::Unknown,
                    }
                };
                grants.push(ShadowGrant {
                    party: party.clone(),
                    start: Horizon::Secs(0.0),
                    entry_vram: 0,
                    settle: None,
                    finish,
                    is_exclusive: info.is_exclusive,
                    is_wave0_or_running: true,
                });
            }
            (None, None, 0, grants)
        };

    let mut shadow = ShadowGpu::new(wave_capacity, foreign_active, overhead_vram, running_grants);

    let wave_mode = wave_capacity.is_some();
    let meminfo = current_meminfo_full_kib(d);
    let meminfo_kib = meminfo.map(|m| (m.total_kib, m.avail_kib));
    let swapinfo_kib = meminfo.map(|m| (m.swap_total_kib, m.swap_free_kib));
    let host_budget = HostRamBudget::new_with_swap(&d.config, wave_mode, meminfo_kib, swapinfo_kib);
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
    let external_job_local_bytes = |j: &Job| {
        j.spec
            .host_memory_bytes
            .unwrap_or(d.config.external_preparation_local_bytes_per_job)
    };
    let is_external_targeted = |j: &Job| {
        !super::external::local_eligible(s, j)
            || j.place.as_ref().is_some_and(Place::is_external_prepared)
    };
    let now_ts = now_unix();
    let line = s.line();
    let mut total_told_host_bytes = 0u64;
    let mut total_preparing_host_bytes = 0u64;
    let mut total_active_preparing_host_bytes = 0u64;
    let mut total_ready_local = 0usize;
    let mut preparing_local_count = 0usize;
    let mut min_preparing_age_secs = f64::INFINITY;
    let mut last_told_local_pos: Option<usize> = None;
    for (line_pos, (_, entry)) in line.iter().enumerate() {
        let Entry::Job(side, id) = *entry else {
            continue;
        };
        let Some(j) = s.job(side, id) else {
            continue;
        };
        if j.spec.idle_only {
            continue;
        }
        let ext_targeted = is_external_targeted(j);
        if j.admissible() && !ext_targeted {
            total_ready_local += 1;
        }
        if !ext_targeted
            && j.place.as_ref().is_some_and(|p| {
                p.told()
                    && !p.parked
                    && !p.stalled
                    && !(p.told_in_wave0 && running_count > 0 && !running_exclusive)
                    && (p.ready.is_some() || j.spec.prepare_lead_secs.is_none())
            })
        {
            last_told_local_pos = Some(line_pos);
        }
        if j.counted() {
            if ext_targeted {
                if !j.admissible() {
                    let hb = external_job_local_bytes(j);
                    let remaining_prep = hb.saturating_sub(j.host_memory_used_bytes.unwrap_or(0));
                    total_preparing_host_bytes =
                        total_preparing_host_bytes.saturating_add(remaining_prep);
                    total_active_preparing_host_bytes =
                        total_active_preparing_host_bytes.saturating_add(remaining_prep);
                }
            } else {
                let used = j.host_memory_used_bytes.unwrap_or(0);
                let (told_hb, remaining_prep) = if j.admissible() {
                    let measured = j.ready_charge(now).filter(|&b| b > 0);
                    let hb = match (measured, j.spec.host_memory_bytes) {
                        (Some(m), Some(declared)) => m.max(declared),
                        (Some(m), None) => m,
                        (None, _) => job_host_bytes(j),
                    };
                    (hb, 0)
                } else {
                    let hb = job_host_bytes(j);
                    (hb.max(used), hb.saturating_sub(used))
                };
                total_told_host_bytes = total_told_host_bytes.saturating_add(told_hb);
                if !j.admissible() {
                    total_preparing_host_bytes =
                        total_preparing_host_bytes.saturating_add(remaining_prep);
                    if j.place.as_ref().is_none_or(|p| p.waiting.is_none()) {
                        total_active_preparing_host_bytes =
                            total_active_preparing_host_bytes.saturating_add(remaining_prep);
                    }
                    if let Some(age) = j.place.as_ref().and_then(|p| p.told_age_secs(now, now_ts)) {
                        preparing_local_count += 1;
                        min_preparing_age_secs = min_preparing_age_secs.min(age);
                    }
                }
            }
        }
    }
    let any_ready_normal_queued = total_ready_local > 0;
    let empty_gpu_backup_threshold = empty_gpu_backup_secs(&d.config);
    let backup_burst = places.min(4).max(2);
    let mut empty_gpu_backup_remaining = if running_count == 0
        && !any_ready_normal_queued
        && !ninfer_holds_indefinitely
        && !s.switch_to_ninfer
        && !foreign_active
        && preparing_local_count > 0
        && empty_gpu_backup_threshold
            .is_some_and(|threshold| min_preparing_age_secs >= threshold)
    {
        backup_burst
    } else {
        0
    };
    let mut backup_wave: Option<usize> = None;
    let mut has_stalled_ahead = false;
    let mut host_ram_blocked_ahead = false;
    let mut untold_wave_ahead = false;

    // External GPU lookahead state: scales per GPU from reported remote host RAM, decoupled from
    // local `max_host_bytes` and `max_ready_jobs`, while still protecting local RAM via `reserve_bytes`.
    let external_lookahead_enabled = !s.external_gpus.is_empty()
        && d.config.external_preparation_places_per_gpu > 0
        && (places > 0 || per_share > 0);
    let mut ext_capacity: HashMap<String, usize> = HashMap::new();
    let mut ext_used: HashMap<String, usize> = HashMap::new();
    let mut machine_capacity: HashMap<(String, String), usize> = HashMap::new();
    let mut machine_used: HashMap<(String, String), usize> = HashMap::new();
    if external_lookahead_enabled {
        let mut sibling_counts: HashMap<(&str, &str), usize> = HashMap::new();
        for gpu in s.external_gpus.values().filter(|g| g.accepts_lookahead_now()) {
            *sibling_counts
                .entry((gpu.provider.as_str(), gpu.instance_id.as_str()))
                .or_default() += 1;
        }
        for gpu in s.external_gpus.values().filter(|g| g.accepts_lookahead_now()) {
            let siblings = sibling_counts
                .get(&(gpu.provider.as_str(), gpu.instance_id.as_str()))
                .copied()
                .unwrap_or(1);
            let cap = external_lookahead_depth(&d.config, gpu, siblings);
            if cap > 0 {
                ext_capacity.insert(gpu.gpu_id.clone(), cap);
                ext_used.insert(gpu.gpu_id.clone(), 0);
                let host = (gpu.provider.clone(), gpu.instance_id.clone());
                *machine_capacity.entry(host.clone()).or_default() += cap;
                machine_used.entry(host).or_default();
            }
        }
        // Credit already-told/ready queued places with an explicit external machine/target first.
        // Multi-GPU machines share one host-RAM lookahead budget: count each staged job against its
        // machine's total budget and credit the hinted GPU if it accepts lookahead, otherwise credit
        // the least-filled accepting sibling GPU on that same `(provider, instance_id)`.
        for (_, entry) in s.line() {
            let Entry::Job(side, id) = entry else {
                continue;
            };
            let Some(job) = s.job(side, id) else { continue };
            if !job.allows_external() || job.spec.idle_only {
                continue;
            }
            let Some(place) = job
                .place
                .as_ref()
                .filter(|p| p.told() && !p.parked && !p.stalled && p.is_external_prepared())
            else {
                continue;
            };
            let hinted_gpu = place.prepared_gpu_hint();
            let host: Option<(String, String)> = place
                .prepared_host()
                .map(|(p, i)| (p.to_string(), i.to_string()))
                .or_else(|| {
                    hinted_gpu
                        .and_then(|gid| s.external_gpus.get(gid))
                        .map(|g| (g.provider.clone(), g.instance_id.clone()))
                });
            let Some(host) = host else {
                continue;
            };
            if !machine_capacity.contains_key(&host) {
                continue;
            }
            if let Some(m_used) = machine_used.get_mut(&host) {
                *m_used = m_used.saturating_add(1);
            }
            if let Some(gid) = hinted_gpu.filter(|gid| ext_used.contains_key(*gid)) {
                if let Some(used) = ext_used.get_mut(gid) {
                    *used = used.saturating_add(1);
                }
            } else if let Some(sib_id) = s
                .external_gpus
                .values()
                .filter(|g| {
                    g.provider == host.0
                        && g.instance_id == host.1
                        && ext_used.contains_key(&g.gpu_id)
                })
                .min_by_key(|g| {
                    (
                        ext_used.get(&g.gpu_id).copied().unwrap_or(0),
                        g.device_ordinal,
                        g.gpu_id.clone(),
                    )
                })
                .map(|g| g.gpu_id.clone())
            {
                if let Some(used) = ext_used.get_mut(&sib_id) {
                    *used = used.saturating_add(1);
                }
            }
        }
        // Credit already-told allow_external places without an explicit external machine/target
        // (e.g. legacy or locally-woken hybrid places) against the least-filled matching external GPU.
        for (_, entry) in s.line() {
            let Entry::Job(side, id) = entry else {
                continue;
            };
            let Some(job) = s.job(side, id) else { continue };
            if !job.allows_external() || job.spec.idle_only {
                continue;
            }
            let Some(place) = job
                .place
                .as_ref()
                .filter(|p| p.told() && !p.parked && !p.stalled)
            else {
                continue;
            };
            if place.is_external_prepared() {
                continue;
            }
            if let Some((gpu_id, host)) = s
                .external_gpus
                .values()
                .filter(|g| {
                    let used = ext_used.get(&g.gpu_id).copied().unwrap_or(0);
                    let cap = ext_capacity.get(&g.gpu_id).copied().unwrap_or(0);
                    let m_key = (g.provider.clone(), g.instance_id.clone());
                    let m_used = machine_used.get(&m_key).copied().unwrap_or(0);
                    let m_cap = machine_capacity.get(&m_key).copied().unwrap_or(0);
                    used < cap && m_used < m_cap && g.matches_lookahead(s, job)
                })
                .min_by_key(|g| {
                    (
                        ext_used.get(&g.gpu_id).copied().unwrap_or(0),
                        g.gpu_id.clone(),
                    )
                })
                .map(|g| (g.gpu_id.clone(), (g.provider.clone(), g.instance_id.clone())))
            {
                if let Some(used) = ext_used.get_mut(&gpu_id) {
                    *used = used.saturating_add(1);
                }
                if let Some(m_used) = machine_used.get_mut(&host) {
                    *m_used = m_used.saturating_add(1);
                }
            }
        }
    }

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
    let mut wave0_fifo_floor = 0.0_f64;
    let mut shared_fifo_floor = Horizon::Secs(0.0);
    let mut open_wave: Option<OpenWave> = None;
    let mut told: Vec<(Side, u64, Telling)> = Vec::new();
    let mut untold: HashMap<(Side, u64), Blocker> = HashMap::new();
    let mut already_told: HashSet<(Side, u64)> = HashSet::new();

    let run_external_pass = |prefer_external_only: bool,
                             told: &mut Vec<(Side, u64, Telling)>,
                             untold: &mut HashMap<(Side, u64), Blocker>,
                             already_told: &mut HashSet<(Side, u64)>,
                             ext_used: &mut HashMap<String, usize>,
                             machine_used: &mut HashMap<(String, String), usize>,
                             total_preparing_host_bytes: &mut u64| {
        if ext_capacity.is_empty() {
            return;
        }
        for (_, entry) in s.line() {
            let Entry::Job(side, id) = entry else {
                continue;
            };
            if already_told.contains(&(side, id)) {
                continue;
            }
            let Some(job) = s.job(side, id) else { continue };
            if job.spec.idle_only || !job.allows_external() {
                continue;
            }
            let waiting_untold = job.place.as_ref().is_some_and(|p| !p.told());
            if !waiting_untold {
                continue;
            }
            let can_run_local = super::external::local_eligible(s, job);
            if prefer_external_only && can_run_local && !job.prefers_external() {
                continue;
            }
            let require_prefer_busy = prefer_external_only && can_run_local;
            let matching_gpu = s
                .external_gpus
                .values()
                .filter(|g| {
                    let used = ext_used.get(&g.gpu_id).copied().unwrap_or(0);
                    let cap = ext_capacity.get(&g.gpu_id).copied().unwrap_or(0);
                    let m_key = (g.provider.clone(), g.instance_id.clone());
                    let m_used = machine_used.get(&m_key).copied().unwrap_or(0);
                    let m_cap = machine_capacity.get(&m_key).copied().unwrap_or(0);
                    used < cap
                        && m_used < m_cap
                        && (!require_prefer_busy || g.prefer_busy)
                        && g.matches_lookahead(s, job)
                })
                .min_by_key(|g| {
                    let state_rank: u8 = if g.state.admits_new() && g.room_fits(s, job) {
                        0
                    } else if g.state.admits_new() {
                        1
                    } else if g.state == ExternalGpuState::Cleaning {
                        2
                    } else {
                        3
                    };
                    let used = ext_used.get(&g.gpu_id).copied().unwrap_or(0);
                    (state_rank, !g.prefer_busy, used, g.gpu_id.clone())
                });
            let Some(gpu) = matching_gpu else {
                continue;
            };
            let gpu_id = gpu.gpu_id.clone();
            let host_key = (gpu.provider.clone(), gpu.instance_id.clone());
            let used_on_gpu = ext_used.get(&gpu_id).copied().unwrap_or(0);
            let cap = ext_capacity.get(&gpu_id).copied().unwrap_or(0);
            let is_free_now = gpu.state.admits_new() && gpu.room_fits(s, job);
            let next_local_bytes = external_job_local_bytes(job);
            // Anti-starvation guarantee mirroring local Wave 1 (`eff_counted == 0`):
            // - Always wake the first job (`used_on_gpu == 0`) for an external GPU so an unrelated
            //   large local preparing job (e.g. 10-24 GiB) can never leave a rented GPU idle.
            // - Also allow pre-staging a second handover job (`used_on_gpu == 1`) as long as live
            //   host `MemAvailable` stays above a 4 GiB acute-OOM floor and local swap is not
            //   acutely exhausted.
            // - Beyond 2 prepared/preparing jobs on that GPU, strictly enforce `external_reserve_bytes`
            //   and `swap_pressure` so deep speculative lookahead (#3..#32) pauses when local host
            //   RAM or swap is tight.
            let allow_host_ram = if used_on_gpu == 0 {
                true
            } else if used_on_gpu == 1
                && !host_budget.acute_swap_pressure
                && host_budget
                    .avail_bytes
                    .is_none_or(|avail| avail >= (4 * GIB).saturating_add(next_local_bytes))
            {
                true
            } else {
                host_budget
                    .allows_external_reserve_only(next_local_bytes, *total_preparing_host_bytes)
            };
            if !allow_host_ram {
                if !can_run_local {
                    untold.insert(
                        (side, id),
                        Blocker {
                            kind: BlockerKind::PreparingAhead,
                            shares: Vec::new(),
                        },
                    );
                }
                continue;
            }
            let target = gpu.assignment();
            *total_preparing_host_bytes =
                total_preparing_host_bytes.saturating_add(next_local_bytes);
            if let Some(used) = ext_used.get_mut(&gpu_id) {
                *used = used.saturating_add(1);
            }
            if let Some(m_used) = machine_used.get_mut(&host_key) {
                *m_used = m_used.saturating_add(1);
            }
            already_told.insert((side, id));
            untold.remove(&(side, id));
            told.push((
                side,
                id,
                Telling {
                    counted_ahead: 0,
                    counted_share_ahead: 0,
                    places: cap,
                    per_share,
                    wave: 0,
                    shadow_wait_secs: is_free_now.then_some(0.0),
                    prepare_lead_secs: job
                        .spec
                        .prepare_lead_secs
                        .unwrap_or(d.config.preparation_lead_secs),
                    target: Some(target),
                },
            ));
        }
    };

    // Pass 1 (external-priority lookahead): mirror `schedule_at`'s Pass 1 by waking external-only
    // places and `prefer_external` places matching `prefer_busy` external GPUs with `target` hints
    // before local lookahead runs, keeping paid external capacity fed with 0 ms pre-staging.
    let ext_prep_before = total_preparing_host_bytes;
    run_external_pass(
        true,
        &mut told,
        &mut untold,
        &mut already_told,
        &mut ext_used,
        &mut machine_used,
        &mut total_preparing_host_bytes,
    );
    total_active_preparing_host_bytes = total_active_preparing_host_bytes
        .saturating_add(total_preparing_host_bytes.saturating_sub(ext_prep_before));

    // Pass 2 (local GPU wave lookahead): skips external-only and already external-targeted places
    // so external pre-staging never trips local `max_host_bytes` or `max_ready_jobs`.
    let mut bypassed_excl_gpu = Horizon::Secs(0.0);
    let mut earliest_bypassed_prep_rem: Option<f64> = None;
    for (line_pos, (_, entry)) in line.iter().enumerate() {
        let Entry::Job(side, id) = *entry else {
            counted += 1;
            if !foreign_active || s.switch_to_ninfer {
                shared_counted += 1;
                exclusive_barrier = true;
                close_wave(
                    &mut open_wave,
                    &mut counted_waves_ahead,
                    &mut ready_waves_ahead,
                    &mut untold_wave_ahead,
                );
                counted_waves_ahead += 1;
                next_wave_index += 1;
                shared_fifo_floor = Horizon::Unknown;
                shadow.push(ShadowGrant {
                    party: Party::Alone(Side::Container, 0),
                    start: shadow.all_finish(),
                    entry_vram: wave_capacity.unwrap_or(0),
                    settle: None,
                    finish: Horizon::Unknown,
                    is_exclusive: true,
                    is_wave0_or_running: false,
                });
            }
            continue;
        };
        let Some(job) = s.job(side, id) else { continue };
        if is_external_targeted(job) || already_told.contains(&(side, id)) {
            continue;
        }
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
            job.mode() == Mode::Exclusive
                && job.spec.startup.is_none()
                && super::daemon::foreign_busy(s, Some(card), &s.tree(job.pid_host)) > 0
        });
        let declared_expected =
            crate::estimate::seconds(job.spec.expected_runtime_secs).map(|s| s as f64);
        let est_gpu = if has_untold_normal {
            profile.shadow_est_gpu_secs(job)
        } else {
            declared_expected
        };
        let need = job.reserved_vram();
        let observed_settled = if has_untold_normal {
            profile.observed_settled_vram(job)
        } else {
            None
        };
        let settled_or_entry = observed_settled.unwrap_or(need);
        let party = job.party();
        let same_running_group = job.mode() == Mode::Shared && running_groups.contains(&party);

        let mut in_wave0 = false;
        let mut wave_index = 0usize;
        let mut shadow_wait = Horizon::Unknown;
        let mut opens_new_wave: Option<(bool, Horizon)> = None;
        let mut joins_open_wave = false;
        let mut scheduled_grant: Option<ShadowGrant> = None;
        let mut slow_prep_bypass: Option<(Horizon, f64)> = None;

        if job.spec.idle_only {
            // Idle-only jobs never participate in normal wave packing.
        } else if ninfer_holds_indefinitely || s.switch_to_ninfer {
            shadow_wait = Horizon::Unknown;
            wave_index = next_wave_index;
        } else if job_parked {
            // Parked places are already told and do not consume wave capacity or delay later waves.
            wave_index = open_wave.as_ref().map_or(next_wave_index, |w| w.index);
        } else if job_foreign_blocked {
            shadow_wait = shadow.all_finish().max_with(running_all_finish);
            wave_index = next_wave_index;
        } else if job.spec.mode == Mode::Exclusive
            && job.spec.startup.is_some_and(|plan| {
                !exclusive_barrier
                    && open_wave.is_none()
                    && !running_exclusive
                    && !s
                        .running()
                        .any(|holder| holder.exclusive_starting() || holder.spec.cooperative)
                    && backfill_avail.is_none_or(|avail| avail >= plan.vram as i128)
            })
        {
            // Prepare for the shared grant now, while preserving the exclusive wave behind it.
            shadow_wait = Horizon::Secs(0.0);
            wave_index = next_wave_index;
            opens_new_wave = Some((false, shadow_wait));
            scheduled_grant = Some(ShadowGrant {
                party: party.clone(),
                start: Horizon::Secs(0.0),
                entry_vram: wave_capacity.unwrap_or(0),
                settle: None,
                finish: Horizon::Secs(0.0).add(est_gpu),
                is_exclusive: true,
                is_wave0_or_running: false,
            });
        } else if same_running_group && s.running().all(|holder| holder.allows_join(job, now)) {
            in_wave0 = true;
            wave_index = 0;
            shadow_wait = Horizon::Secs(0.0);
        } else if job.mode() == Mode::Exclusive {
            let start = shadow.all_finish().max_with(running_all_finish);
            shadow_wait = start;
            wave_index = next_wave_index;
            opens_new_wave = Some((false, start));
            let is_preparing = job
                .place
                .as_ref()
                .is_some_and(|p| p.told() && p.ready.is_none() && !p.parked && !p.stalled);
            if is_preparing {
                let told_age = job
                    .place
                    .as_ref()
                    .and_then(|p| p.told_age_secs(now, now_ts))
                    .unwrap_or(0.0);
                let prep_rem = if has_untold_normal {
                    profile
                        .observed_prep_p80(job)
                        .map(|p80| (p80 - told_age).max(0.0))
                } else {
                    None
                };
                let late_for_slot = match (prep_rem, start) {
                    (Some(rem), Horizon::Secs(sw)) => rem > sw + 5.0,
                    _ => false,
                };
                let late_on_empty_gpu = running_count == 0
                    && !any_ready_normal_queued
                    && empty_gpu_backup_threshold
                        .is_some_and(|threshold| told_age >= threshold);
                if late_for_slot || late_on_empty_gpu {
                    let rem_for_race = if late_on_empty_gpu && !late_for_slot {
                        f64::INFINITY
                    } else {
                        prep_rem.unwrap_or(f64::INFINITY)
                    };
                    slow_prep_bypass = Some((start, rem_for_race));
                }
            }
            if slow_prep_bypass.is_none() {
                scheduled_grant = Some(ShadowGrant {
                    party: party.clone(),
                    start,
                    entry_vram: wave_capacity.unwrap_or(0),
                    settle: None,
                    finish: start.add(est_gpu),
                    is_exclusive: true,
                    is_wave0_or_running: false,
                });
            }
        } else {
            // Shared job: first check Wave 0 (immediate join or EASY backfill beside running shared jobs,
            // including shortly after currently running jobs settle VRAM while still within `backfill_window`).
            let can_join_running = running_count > 0
                && !running_exclusive
                && s.running().all(|holder| holder.allows_join(job, now));
            let wave0_barrier = exclusive_barrier || open_wave.is_some();
            let wave0_start = if can_join_running {
                if !wave0_barrier {
                    // Without an exclusive or earlier VRAM-blocked barrier ahead, only immediate t = 0
                    // fits are Wave 0; later fits go through the normal shadow timeline as Wave 1+.
                    let (excl, fits0) = shadow.fits_at(0.0, need, &party, true);
                    (!excl && fits0).then_some(0.0)
                } else if let Some(exp) = declared_expected {
                    // Behind an exclusive or VRAM-blocked barrier: EASY backfill fits if the job enters
                    // at `t_bf` (0.0 or a settle/departure before the running workload finishes) and
                    // completes within `backfill_window`.
                    match shadow.earliest_shared_start(
                        Horizon::Secs(wave0_fifo_floor),
                        need,
                        &party,
                        true,
                    ) {
                        Horizon::Secs(t_bf)
                            if t_bf + exp <= backfill_window + TIME_EPS
                                && (t_bf <= TIME_EPS
                                    || any_running_unknown
                                    || t_bf + TIME_EPS < finish_window) =>
                        {
                            Some(t_bf)
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(t_bf) = wave0_start {
                in_wave0 = true;
                wave_index = 0;
                shadow_wait = Horizon::Secs(t_bf);
                let start = Horizon::Secs(t_bf);
                scheduled_grant = Some(ShadowGrant {
                    party: party.clone(),
                    start,
                    entry_vram: need,
                    settle: queued_settle_event(start, est_gpu, need, observed_settled),
                    finish: start.add(est_gpu),
                    is_exclusive: false,
                    is_wave0_or_running: true,
                });
            } else {
                // Non-Wave-0 shared job: schedule onto the exact event-based shadow timeline,
                // monotonic in line order (`shared_fifo_floor`).
                let start = shadow.earliest_shared_start(shared_fifo_floor, need, &party, false);
                shadow_wait = start;
                let can_join_open = if let Some(w) = open_wave.as_ref().filter(|w| w.is_shared) {
                    match (w.start, start) {
                        (Horizon::Unknown, Horizon::Unknown) => {
                            w.parties.contains(&party)
                                || wave_capacity.is_none_or(|cap| {
                                    w.unknown_settled_vram.saturating_add(need) <= cap
                                })
                        }
                        (Horizon::Secs(_), Horizon::Secs(_)) => {
                            start.same_secs(w.start) || start.is_before(w.earliest_finish)
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if can_join_open {
                    joins_open_wave = true;
                    wave_index = open_wave.as_ref().unwrap().index;
                } else {
                    wave_index = next_wave_index;
                    opens_new_wave = Some((true, start));
                }
                scheduled_grant = Some(ShadowGrant {
                    party: party.clone(),
                    start,
                    entry_vram: need,
                    settle: queued_settle_event(start, est_gpu, need, observed_settled),
                    finish: start.add(est_gpu),
                    is_exclusive: false,
                    is_wave0_or_running: false,
                });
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
                    ready_waves_ahead
                        + usize::from(w.unparked_jobs > 0 && w.ready_jobs == w.unparked_jobs),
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
        let effective_shadow_wait = match (earliest_bypassed_prep_rem, shadow_wait) {
            (Some(head_rem), Horizon::Secs(sw)) if waiting_untold && !job.spec.idle_only => {
                let my_prep = if has_untold_normal {
                    profile.observed_prep_exact_p80(job)
                } else {
                    None
                };
                let can_beat_head = match my_prep {
                    Some(p80) => p80 + TIME_EPS < head_rem,
                    None => true,
                };
                if can_beat_head {
                    Horizon::Secs(sw)
                } else {
                    match bypassed_excl_gpu {
                        Horizon::Secs(b) => Horizon::Secs(sw + b),
                        Horizon::Unknown => Horizon::Unknown,
                    }
                }
            }
            _ => shadow_wait,
        };
        let tells = if job.spec.idle_only {
            let dwell = secs(
                job.spec
                    .idle_dwell_secs
                    .unwrap_or(d.config.idle_only_dwell_secs),
            );
            let dwelled = s
                .idle_since
                .is_some_and(|since| now.saturating_duration_since(since) >= dwell);
            waiting_untold && counted == 0 && dwelled && (places > 0 || per_share > 0)
        } else {
            let ahead_of_told_local = !ninfer_holds_indefinitely
                && !s.switch_to_ninfer
                && lead > 0.0
                && last_told_local_pos.is_some_and(|last| line_pos < last);
            let proximity_ok = ahead_of_told_local
                || match effective_shadow_wait {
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
            // Hold untold followers behind an already-stalled local head while >=2 ready jobs
            // remain, or under acute swap exhaustion (where `compile-queue` pauses compiles so
            // letting `eff_counted == 0` bypass would cascade-wake a new job every stall window).
            let stalled_drain_hold =
                has_stalled_ahead && (total_ready_local >= 2 || host_budget.acute_swap_pressure);
            // Never let the ready-buffer brake split a shared wave that already started preparing.
            let ready_brake = wave_mode
                && !in_wave0
                && !joins_open_wave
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
            let normal_tells = waiting_untold
                && cap_ok
                && host_ram_ok
                && proximity_ok
                && fifo_order_ok
                && !ready_brake
                && !stalled_drain_hold;
            let backup_eligible = !normal_tells
                && waiting_untold
                && !job_parked
                && !job_foreign_blocked
                && cap_ok
                && !stalled_drain_hold
                && (empty_gpu_backup_remaining > 0 || backup_wave == Some(wave_index))
                && host_budget
                    .allows_reserve_only(next_host_bytes, total_active_preparing_host_bytes);
            if backup_eligible && empty_gpu_backup_remaining > 0 {
                empty_gpu_backup_remaining -= 1;
                if job.mode() == Mode::Shared {
                    backup_wave = Some(wave_index);
                }
            }
            normal_tells || backup_eligible
        };
        if tells {
            if !job.spec.idle_only {
                total_told_host_bytes = total_told_host_bytes.saturating_add(next_host_bytes);
                total_preparing_host_bytes =
                    total_preparing_host_bytes.saturating_add(next_host_bytes);
                total_active_preparing_host_bytes =
                    total_active_preparing_host_bytes.saturating_add(next_host_bytes);
            }
            let shadow_wait_secs = if job.spec.idle_only {
                None
            } else {
                match effective_shadow_wait {
                    Horizon::Secs(w) => Some(w),
                    Horizon::Unknown => None,
                }
            };
            already_told.insert((side, id));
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
                    target: None,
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

        // Advance shadow timeline and wave tracking for all non-idle, non-parked, non-foreign-blocked jobs
        // (even untold ones, so later jobs see the true wave structure and shadow start time ahead of them).
        if !job.spec.idle_only
            && !job_parked
            && !job_foreign_blocked
            && !ninfer_holds_indefinitely
            && !s.switch_to_ninfer
        {
            if let Some((bypass_start, rem_for_race)) = slow_prep_bypass {
                shared_fifo_floor = shared_fifo_floor.max_with(bypass_start);
                shadow.prune_frontier(shared_fifo_floor);
                bypassed_excl_gpu = bypassed_excl_gpu.add(est_gpu);
                earliest_bypassed_prep_rem = Some(
                    earliest_bypassed_prep_rem.map_or(rem_for_race, |cur| cur.min(rem_for_race)),
                );
            } else if let Some(grant) = scheduled_grant {
                let grant_finish = grant.finish;
                let grant_start = grant.start;
                let grant_exclusive = grant.is_exclusive;
                shadow.push(grant);
                if in_wave0 {
                    if let Horizon::Secs(t_bf) = grant_start {
                        wave0_fifo_floor = wave0_fifo_floor.max(t_bf);
                        if t_bf <= TIME_EPS {
                            if let Some(avail) = &mut backfill_avail {
                                *avail -= need as i128;
                            }
                        }
                    }
                } else if grant_exclusive {
                    shared_fifo_floor = shared_fifo_floor.max_with(grant_finish);
                    shadow.prune_frontier(shared_fifo_floor);
                } else {
                    shared_fifo_floor = shared_fifo_floor.max_with(grant_start);
                    shadow.prune_frontier(shared_fifo_floor);
                }
            }
            if joins_open_wave {
                if let Some(w) = &mut open_wave {
                    if w.parties.insert(party) {
                        w.unknown_settled_vram =
                            w.unknown_settled_vram.saturating_add(settled_or_entry);
                    }
                    w.earliest_finish = w.earliest_finish.min_with(shadow_wait.add(est_gpu));
                    w.has_counted |= is_counted_now;
                    w.has_untold |= !is_counted_now;
                    w.unparked_jobs += 1;
                    if job_ready {
                        w.ready_jobs += 1;
                    }
                }
            } else if let Some((is_shared, start)) = opens_new_wave {
                close_wave(
                    &mut open_wave,
                    &mut counted_waves_ahead,
                    &mut ready_waves_ahead,
                    &mut untold_wave_ahead,
                );
                if !is_shared {
                    exclusive_barrier = true;
                }
                let mut parties = HashSet::new();
                parties.insert(party);
                let idx = next_wave_index;
                next_wave_index += 1;
                open_wave = Some(OpenWave {
                    index: idx,
                    is_shared,
                    start,
                    earliest_finish: start.add(est_gpu),
                    unknown_settled_vram: if is_shared {
                        settled_or_entry
                    } else {
                        wave_capacity.unwrap_or(0)
                    },
                    parties,
                    has_counted: is_counted_now,
                    has_untold: !is_counted_now,
                    unparked_jobs: 1,
                    ready_jobs: usize::from(job_ready),
                });
            }
        }
    }
    // Pass 3 (external spillover lookahead): wake any remaining untold `allow_external` places
    // (such as `prefer_external = false` jobs when local waves are full/busy) onto matching
    // external GPUs with remaining lookahead budget.
    run_external_pass(
        false,
        &mut told,
        &mut untold,
        &mut already_told,
        &mut ext_used,
        &mut machine_used,
        &mut total_preparing_host_bytes,
    );
    // Pass 4 (external idle-only filler lookahead): when a Ready external GPU has no active jobs,
    // no normal waiters, no normal preparing places, and has satisfied external idle dwell, wake
    // at most 1 matching untold `--idle-only --allow-external` place (e.g. NInfer / Inkling CoT)
    // to pre-stage and fill idle gaps without blocking or displacing normal jobs.
    if !ext_capacity.is_empty() {
        let mut ext_idle_told_gpus: HashSet<String> = HashSet::new();
        for (_, entry) in s.line() {
            let Entry::Job(side, id) = entry else {
                continue;
            };
            let Some(job) = s.job(side, id) else { continue };
            if !job.spec.idle_only || !job.allows_external() {
                continue;
            }
            if let Some(gid) = job
                .place
                .as_ref()
                .filter(|p| p.told() && !p.parked && !p.stalled)
                .and_then(|p| p.prepared_gpu_hint())
            {
                ext_idle_told_gpus.insert(gid.to_string());
            }
        }
        for (_, entry) in s.line() {
            let Entry::Job(side, id) = entry else {
                continue;
            };
            if already_told.contains(&(side, id)) {
                continue;
            }
            let Some(job) = s.job(side, id) else { continue };
            if !job.spec.idle_only || !job.allows_external() {
                continue;
            }
            let waiting_untold = job.place.as_ref().is_some_and(|p| !p.told());
            if !waiting_untold {
                continue;
            }
            let Some(gpu_id) = super::external::pick_external_gpu_for_idle(
                s,
                job,
                now,
                d.config.idle_only_dwell_secs,
            ) else {
                continue;
            };
            if ext_used.get(&gpu_id).copied().unwrap_or(0) > 0
                || ext_idle_told_gpus.contains(&gpu_id)
            {
                continue;
            }
            let Some(gpu) = s.external_gpus.get(&gpu_id) else {
                continue;
            };
            let next_local_bytes = external_job_local_bytes(job);
            if !host_budget
                .allows_external_reserve_only(next_local_bytes, total_preparing_host_bytes)
            {
                continue;
            }
            let target = gpu.assignment();
            let cap = ext_capacity.get(&gpu_id).copied().unwrap_or(1);
            total_preparing_host_bytes =
                total_preparing_host_bytes.saturating_add(next_local_bytes);
            ext_idle_told_gpus.insert(gpu_id);
            already_told.insert((side, id));
            untold.remove(&(side, id));
            told.push((
                side,
                id,
                Telling {
                    counted_ahead: 0,
                    counted_share_ahead: 0,
                    places: cap,
                    per_share,
                    wave: 0,
                    shadow_wait_secs: Some(0.0),
                    prepare_lead_secs: job
                        .spec
                        .prepare_lead_secs
                        .unwrap_or(d.config.preparation_lead_secs),
                    target: Some(target),
                },
            ));
        }
    }
    let mut records = Vec::new();
    for (side, id, telling) in &told {
        let job = s.job_mut(*side, *id).expect("waiting job");
        let place = job.place.as_mut().expect("a place");
        place.told_at = Some(now_unix());
        place.told_instant = Some(now);
        place.set_prepared_target(telling.target.clone());
        place.told_in_wave0 = telling.target.is_none() && !job.spec.idle_only && telling.wave == 0;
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
    if let Some(cp) = cached_profile {
        s.cached_profile = Some(cp);
    }
    untold
}

/// Tells the place's client to prepare: at telling, and again to a client that reattached.
pub fn prepare(job: &Job) {
    let target = job.place.as_ref().and_then(|place| place.target.clone());
    job.send_client(ClientMsg::Prepare {
        prepare: true,
        target,
    });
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
    crate::protocol::validate_shutdown_grace(figures.shutdown_grace_secs)?;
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
    let mut lineage = crate::agent_detect::capture_supervisor_lineage(to.pid);
    for entry in &job.lineage {
        if !lineage.contains(entry) {
            lineage.push(*entry);
        }
    }
    job.lineage = lineage;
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
    let was_inactive = place.parked || place.stalled;
    let reason: String = reason.lines().next().unwrap_or("").chars().take(200).collect();
    place.parked = parked && !reason.is_empty();
    if place.parked {
        place.clear_prepared_target();
    }
    if reason.is_empty() {
        place.stalled = false;
        place.blocking_since = None;
    }
    if was_inactive && !place.parked && !place.stalled {
        // Refresh monotonic backup clock on unpark while leaving `told_at` untouched for prep telemetry.
        place.told_instant = Some(Instant::now());
    }
    place.waiting = (!reason.is_empty()).then_some(reason);
    Ok(())
}

/// What a lease reply says of a place, after a resume or reconnect too.
pub fn summary(job: &Job) -> Option<serde_json::Value> {
    job.place.as_ref().map(|place| {
        let mut summary = serde_json::json!({
            "told": place.told(),
            "ready": place.ready.is_some(),
            "parked": place.parked,
        });
        if let Some(target) = &place.target {
            summary["target"] = serde_json::json!(target);
        }
        if let Some(machine) = place.prepared_machine_id() {
            summary["prepared_machine"] = serde_json::json!(machine);
        }
        summary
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
        assert_eq!(off.external_reserve_bytes, None);
        assert!(off.allows(5, 8 * GIB, 40 * GIB, 40 * GIB));
        assert!(off.allows_external_reserve_only(8 * GIB, 40 * GIB));

        // External reserve guard is decoupled from local max_host_bytes AND stays active even when
        // wave_mode is false (no local NVML), halting only when local MemAvailable drops below reserve.
        let ext_no_wave = HostRamBudget::new(&cfg, false, Some((91 * GIB_KIB, 20 * GIB_KIB)));
        assert_eq!(ext_no_wave.max_host_bytes, None);
        assert_eq!(ext_no_wave.external_reserve_bytes, Some(16 * GIB));
        assert!(ext_no_wave.allows_external_reserve_only(256 << 20, 3 * GIB));
        assert!(!ext_no_wave.allows_external_reserve_only(2 * GIB, 3 * GIB));
    }

    #[test]
    fn external_lookahead_depth_scales_with_remote_host_ram_and_caps_provisioning() {
        use crate::switch::external::{ExternalGpu, ExternalTelemetry, ProviderOwner};
        use std::collections::BTreeSet;
        use tokio::sync::mpsc;

        let cfg: SwitchConfig = serde_json::from_value(serde_json::json!({"listen": []})).unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let make_gpu = |state: ExternalGpuState,
                        host_ram_total_bytes: Option<u64>,
                        host_ram_used_bytes: Option<u64>,
                        endpoint: serde_json::Value| ExternalGpu {
            gpu_id: "vast-1:0".into(),
            provider: "vast".into(),
            instance_id: "inst-1".into(),
            device_ordinal: 0,
            name: "NVIDIA RTX PRO 6000".into(),
            gpu_class: "rtx_pro_6000".into(),
            compute_cap: [12, 0],
            sm_count: Some(188),
            vram_total_bytes: 96 * GIB,
            pcie_bw_gbps: Some(64.0),
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: None,
            host_ram_total_bytes,
            rented_since: None,
            provision_started_at: None,
            owner_agent_id: None,
            max_runtime_secs: None,
            max_runtime_grace_secs: None,
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            observe_only: false,
            trusted: false,
            interruptible: false,
            prefer_busy: true,
            verify_on_release: true,
            authorized_sides: BTreeSet::from([Side::Host(1000)]),
            allowed_runners: vec!["opsec".into()],
            allowed_categories: None,
            state,
            note: None,
            endpoint,
            registered_at: 0.0,
            cleaning_since_ts: None,
            idle_since: None,
            telemetry: ExternalTelemetry {
                host_ram_total_bytes,
                host_ram_used_bytes,
                ..Default::default()
            },
            owner: ProviderOwner::Active {
                conn_id: 1,
                peer_uid: 1000,
                tx: tx.clone(),
            },
        };

        // Unknown remote host RAM: defaults to external_preparation_places_per_gpu (8).
        let ready_unknown = make_gpu(ExternalGpuState::Ready, None, None, serde_json::json!({}));
        assert_eq!(external_lookahead_depth(&cfg, &ready_unknown, 1), 8);
        let cleaning_unknown =
            make_gpu(ExternalGpuState::Cleaning, None, None, serde_json::json!({}));
        assert_eq!(external_lookahead_depth(&cfg, &cleaning_unknown, 1), 8);
        let prov_unknown =
            make_gpu(ExternalGpuState::Provisioning, None, None, serde_json::json!({}));
        assert_eq!(external_lookahead_depth(&cfg, &prov_unknown, 1), 8);

        // Abundant remote RAM (Colab G4 168 GiB, 18 GiB used): Ready scales to 32, Provisioning caps at 8.
        let g4_ready = make_gpu(
            ExternalGpuState::Ready,
            Some(168 * GIB),
            Some(18 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &g4_ready, 1), 32);
        let g4_prov = make_gpu(
            ExternalGpuState::Provisioning,
            Some(168 * GIB),
            Some(18 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &g4_prov, 1), 8);

        // Multi-GPU host shares machine-level remote RAM across sibling GPUs:
        // 128 GiB total - 20 GiB used - 16 GiB reserve = 92 GiB usable -> 46 GiB/GPU -> 11 slots/GPU.
        let pair_gpu = make_gpu(
            ExternalGpuState::Ready,
            Some(128 * GIB),
            Some(20 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &pair_gpu, 2), 11);

        // Tight remote RAM clamps down below baseline 8, keeping at least 1 slot when ready.
        let tight = make_gpu(
            ExternalGpuState::Ready,
            Some(32 * GIB),
            Some(16 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &tight, 1), 2);
        let very_tight = make_gpu(
            ExternalGpuState::Ready,
            Some(32 * GIB),
            Some(28 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &very_tight, 1), 1);

        // Observe-only, disabled provisioning lookahead, Draining, and Unhealthy accept 0 lookahead.
        let obs_prov = make_gpu(
            ExternalGpuState::Provisioning,
            Some(168 * GIB),
            Some(10 * GIB),
            serde_json::json!({"observe_only": true}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &obs_prov, 1), 0);
        let no_prov = make_gpu(
            ExternalGpuState::Provisioning,
            Some(168 * GIB),
            Some(10 * GIB),
            serde_json::json!({"allow_provisioning_lookahead": false}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &no_prov, 1), 0);
        let draining = make_gpu(
            ExternalGpuState::Draining,
            Some(168 * GIB),
            Some(10 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &draining, 1), 0);
        let unhealthy = make_gpu(
            ExternalGpuState::Unhealthy,
            Some(168 * GIB),
            Some(10 * GIB),
            serde_json::json!({}),
        );
        assert_eq!(external_lookahead_depth(&cfg, &unhealthy, 1), 0);

        // Config disable (`external_preparation_places_per_gpu = 0`) returns 0.
        let cfg_zero: SwitchConfig = serde_json::from_value(serde_json::json!({
            "listen": [],
            "external_preparation_places_per_gpu": 0
        }))
        .unwrap();
        assert_eq!(external_lookahead_depth(&cfg_zero, &g4_ready, 1), 0);
    }

    #[test]
    fn calibrated_gpu_secs_applies_five_tier_lookup() {
        use std::collections::BTreeMap;
        use crate::protocol::{Placement, TurnReceipt, WatchdogPolicy};
        use crate::switch::state::{Conn, SideJobs};

        let side = Side::Host(1000);
        let make_job = |id: u64,
                        state: JobState,
                        category: Category,
                        mode: Mode,
                        label: Option<&str>,
                        expected: Option<i64>,
                        runs: u32,
                        dur: Option<(f64, f64)>| Job {
            gpu_start: None,
            retention: None,
            settled_vram: None,
            terminal_status: None,
            violations: Vec::new(),
            alerts: Vec::new(),
            alerts_fired: Default::default(),
            pending_alerts: Vec::new(),
            train_efficiency_checked: false,
            alert_batch_flushed_run: 0,
            no_util_budget_warned_run: 0,
            no_util_budget_stage: 0,
            main_phase_started_at: None,
            run_telem_baseline_secs: 0.0,
            lineage: Vec::new(),
            boosted_nice: Default::default(),
            device_lost: Vec::new(),
            gpu_processes: Vec::new(),
            host_memory_used_bytes: None,
            ready_memory: None,
            cpu_cores: None,
            timing: None,
            telemetry: Default::default(),
            id,
            handle: format!("s{id}"),
            side,
            spec: JobSpec {
                mode,
                vram: if mode == Mode::Shared { 8 * GIB } else { 0 },
                category,
                cooperative: false,
                priority: 0,
                max_priority: None,
                max_runtime_secs: None,
                expected_runtime_secs: expected,
                watchdog: WatchdogPolicy::Standard,
                share: None,
                turn_secs: None,
                idle_only: false,
                idle_dwell_secs: None,
                prepare_lead_secs: None,
                startup: None,
                host_memory_bytes: None,
                agent_id: None,
                identity: None,
                cluster: None,
                mean_power_alert_watts: None,
                mean_usage_alert_percent: None,
                execution_target: None,
                notify_on_complete: false,
                notify_message: None,
                kill_grace_secs: None,
                work_id: None,
            },
            share: "host-1000".into(),
            cmd: Vec::new(),
            label: label.map(str::to_string),
            group: None,
            lease: true,
            token: String::new(),
            cwd: String::new(),
            log: String::new(),
            state,
            exit_code: None,
            signal: None,
            error: None,
            runner_pid: 1,
            pid_inner: None,
            pid_host: Some(1),
            submitted_at: 1000.0,
            started_at: dur.map(|(st, _)| st),
            finished_at: dur.map(|(_, fin)| fin),
            archived: false,
            entered_ns: id,
            key: Placement { class: 1, ns: id },
            requeued: false,
            runs,
            admitted_at: None,
            yield_sent: false,
            end_reason: None,
            police: Default::default(),
            shutdown_grace_secs: None,
            shutdown: None,
            process_started: None,
            kill: None,
            departing: false,
            place: None,
            reason: None,
            blocker: None,
            transferred_from: None,
            assigned_gpu: None,
            turn_receipts: Vec::new(),
            archived_receipts: 0,
            train_efficiency: Default::default(),
            checkpoint_saved: false,
            self_leased: false,
            cached_terminal_json: None,
            conn: Conn::Detached {
                until: Instant::now() + Duration::from_secs(60),
            },
        };

        let mut s = State::new(Duration::from_secs(1), false);
        let mut jobs = BTreeMap::new();
        let mut next_id = 1u64;

        // Seed completed Train runs (300s) — fresh Train jobs must STILL use face-value expected (1.0x).
        for i in 0..3 {
            let t = 1000.0 + (i as f64) * 400.0;
            jobs.insert(
                next_id,
                make_job(
                    next_id,
                    JobState::Done,
                    Category::Train,
                    Mode::Exclusive,
                    Some("train_run"),
                    Some(3600),
                    1,
                    Some((t, t + 300.0)),
                ),
            );
            next_id += 1;
        }

        // Seed Tier 2 exact bucket: 20 completed Benchmark runs for "kernel_a", expected=600.
        // Oldest 4 took 100s; newest 16 took 20s -> mean of last 16 must be 20.0s.
        for i in 0..20 {
            let t = 2000.0 + (i as f64) * 200.0;
            let dur = if i < 4 { 100.0 } else { 20.0 };
            jobs.insert(
                next_id,
                make_job(
                    next_id,
                    JobState::Done,
                    Category::Benchmark,
                    Mode::Exclusive,
                    Some("kernel_a cell0"),
                    Some(600),
                    1,
                    Some((t, t + dur)),
                ),
            );
            next_id += 1;
        }

        // Seed Tier 3 cat_exp bucket: 1 run for "eval_single" (expected=500, dur=40) and
        // 1 run for "eval_other" (expected=500, dur=60) -> neither hits Tier 2 (<2),
        // but together Tier 3 has 2 samples -> mean = 50.0s.
        jobs.insert(
            next_id,
            make_job(
                next_id,
                JobState::Done,
                Category::Eval,
                Mode::Exclusive,
                Some("eval_single"),
                Some(500),
                1,
                Some((6000.0, 6040.0)),
            ),
        );
        next_id += 1;
        jobs.insert(
            next_id,
            make_job(
                next_id,
                JobState::Done,
                Category::Eval,
                Mode::Exclusive,
                Some("eval_other"),
                Some(500),
                1,
                Some((6100.0, 6160.0)),
            ),
        );
        next_id += 1;

        // Seed Tier 4 share+category bucket: 36 completed Accuracy runs with distinct expectations.
        // Oldest 4 have ratio 1.0; newest 32 have alternating ratios 0.2 and 0.3 -> median = 0.25.
        for i in 0..36 {
            let t = 7000.0 + (i as f64) * 200.0;
            let exp = 100 + i as i64 * 10;
            let ratio = if i < 4 {
                1.0
            } else if i % 2 == 0 {
                0.2
            } else {
                0.3
            };
            let dur = (exp as f64) * ratio;
            jobs.insert(
                next_id,
                make_job(
                    next_id,
                    JobState::Done,
                    Category::Accuracy,
                    Mode::Exclusive,
                    Some(&format!("acc_{i}")),
                    Some(exp),
                    1,
                    Some((t, t + dur)),
                ),
            );
            next_id += 1;
        }

        // Only 3 samples in Inference -> below Tier 4 threshold (>=4), must hit Tier 5 cold-start!
        for i in 0..3 {
            let t = 15000.0 + (i as f64) * 200.0;
            jobs.insert(
                next_id,
                make_job(
                    next_id,
                    JobState::Done,
                    Category::Inference,
                    Mode::Exclusive,
                    Some(&format!("inf_{i}")),
                    Some(100 + i as i64 * 50),
                    1,
                    Some((t, t + 10.0)),
                ),
            );
            next_id += 1;
        }

        s.sides.insert(
            side,
            SideJobs {
                prefix: "s".into(),
                next_id,
                jobs,
            },
        );
        let profile = RuntimeProfile::from_state(&s);

        // Tier 1: Train fresh queued (runs=0) -> 1.0x declared expected (ignores 300s history).
        let train_fresh = make_job(
            900,
            JobState::Queued,
            Category::Train,
            Mode::Exclusive,
            Some("train_run"),
            Some(3600),
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&train_fresh) - 3600.0).abs() < 1e-6);

        // Tier 1: Train continued (runs=1, prior turn observed 2400s > expected 1800s) -> 2400s.
        let mut train_cont_long = make_job(
            901,
            JobState::Queued,
            Category::Train,
            Mode::Exclusive,
            Some("train_cont"),
            Some(1800),
            1,
            None,
        );
        train_cont_long.turn_receipts.push(TurnReceipt {
            run: 1,
            state: JobState::Yielded,
            started_at: Some(100.0),
            finished_at: 2500.0,
            assigned_gpu: None,
            gpu_seconds: 2400.0,
            cumulative_gpu_seconds: Some(2400.0),
            timing: None,
            telemetry: None,
            exit_code: None,
            signal: None,
            error: None,
        });
        assert!((profile.calibrated_gpu_secs(&train_cont_long) - 2400.0).abs() < 1e-6);

        // Tier 1: Train continued with shorter prior turn (600s < expected 1800s) -> max = 1800s.
        train_cont_long.turn_receipts[0].gpu_seconds = 600.0;
        assert!((profile.calibrated_gpu_secs(&train_cont_long) - 1800.0).abs() < 1e-6);

        // Tier 1: Running first-turn Train job (runs=1, state=Running) is NOT continued -> 1.0x.
        let train_running_t1 = make_job(
            902,
            JobState::Running,
            Category::Train,
            Mode::Exclusive,
            Some("train_run"),
            Some(1200),
            1,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&train_running_t1) - 1200.0).abs() < 1e-6);

        // Tier 2: Exact bucket >=2 samples -> mean of last 16 (20.0s, ignoring oldest 4 at 100s).
        let bench_exact = make_job(
            903,
            JobState::Queued,
            Category::Benchmark,
            Mode::Exclusive,
            Some("kernel_a cell9"),
            Some(600),
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&bench_exact) - 20.0).abs() < 1e-6);

        // Tier 3: Category+expected bucket >=2 samples -> mean(40, 60) = 50.0s.
        let eval_cat_exp = make_job(
            904,
            JobState::Queued,
            Category::Eval,
            Mode::Exclusive,
            Some("eval_brand_new"),
            Some(500),
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&eval_cat_exp) - 50.0).abs() < 1e-6);

        // Tier 4: Share+category >=4 samples -> expected * median(last 32 ratios) = 200 * 0.25 = 50.0s.
        let acc_ratio = make_job(
            905,
            JobState::Queued,
            Category::Accuracy,
            Mode::Exclusive,
            Some("acc_new"),
            Some(200),
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&acc_ratio) - 50.0).abs() < 1e-6);

        // Tier 5: Cold-start priors for every category (Inference has only 3 samples < 4).
        let cases = [
            (Category::Inference, 100, 62.0),
            (Category::Other, 100, 25.0),
            (Category::Benchmark, 100, 13.0),
            (Category::Eval, 100, 12.0),
            (Category::Accuracy, 100, 4.0),
            (Category::Test, 100, 3.0),
        ];
        for (cat, exp, want) in cases {
            // Use Mode::Shared so Accuracy/Benchmark/Eval/Inference don't hit the Exclusive buckets above.
            let j = make_job(
                910,
                JobState::Queued,
                cat,
                Mode::Shared,
                Some("cold_start"),
                Some(exp),
                0,
                None,
            );
            assert!(
                (profile.calibrated_gpu_secs(&j) - want).abs() < 1e-6,
                "category {cat:?}: got {}, want {want}",
                profile.calibrated_gpu_secs(&j)
            );
        }

        // Tier 5: Omitted (`None`) or opt-out (`Some(-1)`) expected falls back to 10.0s.
        let omitted = make_job(
            920,
            JobState::Queued,
            Category::Other,
            Mode::Shared,
            Some("no_exp"),
            None,
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&omitted) - 10.0).abs() < 1e-6);
        let opt_out = make_job(
            921,
            JobState::Queued,
            Category::Test,
            Mode::Shared,
            Some("opt_out"),
            Some(-1),
            0,
            None,
        );
        assert!((profile.calibrated_gpu_secs(&opt_out) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn preparing_host_ram_deducts_live_rss_without_double_counting() {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        const MIB: u64 = 1 << 20;
        let mock = crate::roles::nvml_mock();
        let (d, _dir) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": true
        }));
        let obs = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d.observe(|s| crate::switch::card::observe(&d, s, obs));

        // Match live papa: 91 GiB host, 24.8 GiB MemAvailable -> max_host = 24 GiB, reserve = 16 GiB.
        let avail_24_8_kib = 24 * GIB_KIB + (819 * 1024);
        *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, avail_24_8_kib));

        let side = Side::Host(1000);
        let excl = |expected: i64, host_bytes: u64| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            expected_runtime_secs: Some(expected),
            host_memory_bytes: Some(host_bytes),
            ..spec(Some("uid-1000"))
        };

        // Two preparing geistattn jobs declaring 7.9 GiB + 7.1 GiB = 15.0 GiB, having already
        // allocated 7.0 GiB + 6.0 GiB = 13.0 GiB RSS (leaving only 2.0 GiB unallocated headroom).
        let g1 = enter(&d, side, excl(10, 7900 * MIB), true, None).0;
        let g2 = enter(&d, side, excl(10, 7100 * MIB), true, None).0;
        let mut follow = Vec::new();
        for _ in 0..5 {
            follow.push(enter(&d, side, excl(1, 2 * GIB), true, None).0);
        }

        let now = Instant::now();
        d.with(|s| {
            for (id, rss) in [(g1, 7000 * MIB), (g2, 6000 * MIB)] {
                let j = s.job_mut(side, id).unwrap();
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(now_unix());
                p.told_instant = Some(now);
                j.host_memory_used_bytes = Some(rss);
            }
            tell(&d, s, now);
            let told_follow: Vec<u64> = follow
                .iter()
                .copied()
                .filter(|&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                .collect();
            // Remaining prep is ~2.0 GiB -> 24.8 - 2.0 = 22.8 GiB headroom above 0 (6.8 GiB above 16 GiB reserve).
            // Three 2 GiB jobs fit (6.0 <= 6.8 GiB, total_told = ~21 GiB <= 24 GiB), while the 4th stops
            // cleanly before breaching the 16 GiB reserve!
            assert_eq!(
                told_follow,
                follow[..3],
                "live RSS of preparing jobs must not be double-counted against MemAvailable"
            );
        });

        // Contrast: when host_memory_used_bytes is None (0 RSS allocated yet), full 15.0 GiB is still
        // pending so 24.8 - 15.0 = 9.8 < 16 + 2 -> subsequent jobs stay safely asleep.
        let (d_none, _dir2) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": true
        }));
        let obs2 = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d_none.observe(|s| crate::switch::card::observe(&d_none, s, obs2));
        *d_none.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, avail_24_8_kib));
        let n1 = enter(&d_none, side, excl(10, 7900 * MIB), true, None).0;
        let n2 = enter(&d_none, side, excl(10, 7100 * MIB), true, None).0;
        let n3 = enter(&d_none, side, excl(1, 2 * GIB), true, None).0;
        d_none.with(|s| {
            for id in [n1, n2] {
                let p = s.job_mut(side, id).unwrap().place.as_mut().unwrap();
                p.told_at = Some(now_unix());
                p.told_instant = Some(now);
            }
            tell(&d_none, s, now);
            assert!(
                !s.job(side, n3).unwrap().place.as_ref().unwrap().told(),
                "unallocated preparing jobs with None RSS must still reserve full declared host RAM"
            );
        });
    }

    #[test]
    fn adaptive_effective_lead_expands_past_90s_up_to_300s_while_keeping_floor() {
        use crate::switch::control::tests::{daemon, enter, spec};

        let (d, _dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let mk = |cat: Category, exp: i64| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: cat,
            expected_runtime_secs: Some(exp),
            ..spec(Some("uid-1000"))
        };

        // Seed live geistattn-mxfp8 prep times: 77.2s, 99.6s, 120.7s -> p80 = 120.7s.
        for (i, prep_s) in [77.2_f64, 99.6, 120.7].into_iter().enumerate() {
            let id = enter(&d, side, mk(Category::Benchmark, 200), true, None).0;
            d.with(|s| {
                let j = s.job_mut(side, id).unwrap();
                j.label = Some(format!("geistattn-mxfp8 run{i}"));
                j.state = JobState::Done;
                j.runs = 1;
                j.started_at = Some(1000.0 + i as f64 * 300.0);
                j.finished_at = Some(1050.0 + i as f64 * 300.0);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(1000.0 + i as f64 * 300.0 - prep_s);
                p.ready_at = Some(1000.0 + i as f64 * 300.0);
            });
        }
        // Seed extreme 260s prep bucket -> hits 300s cap under default 45s lead, 354s under 60s lead.
        let extreme_seed = enter(&d, side, mk(Category::Eval, 200), true, None).0;
        d.with(|s| {
            let j = s.job_mut(side, extreme_seed).unwrap();
            j.label = Some("huge-compile seed".into());
            j.state = JobState::Done;
            j.runs = 1;
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(2000.0);
            p.ready_at = Some(2260.0);
        });
        // Seed short 10s prep bucket -> must remain at configured preparation_lead_secs floor (45s).
        let short_seed = enter(&d, side, mk(Category::Test, 60), true, None).0;
        d.with(|s| {
            let j = s.job_mut(side, short_seed).unwrap();
            j.label = Some("rmsnorm seed".into());
            j.state = JobState::Done;
            j.runs = 1;
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(3000.0);
            p.ready_at = Some(3010.0);
        });

        let q_geist = enter(&d, side, mk(Category::Benchmark, 200), true, None).0;
        let q_extreme = enter(&d, side, mk(Category::Eval, 200), true, None).0;
        let q_short = enter(&d, side, mk(Category::Test, 60), true, None).0;
        d.with(|s| {
            s.job_mut(side, q_geist).unwrap().label = Some("geistattn-mxfp8 next".into());
            s.job_mut(side, q_extreme).unwrap().label = Some("huge-compile next".into());
            s.job_mut(side, q_short).unwrap().label = Some("rmsnorm next".into());
            let profile = RuntimeProfile::from_state(s);

            let cfg45: SwitchConfig =
                serde_json::from_value(serde_json::json!({"listen": []})).unwrap();
            let lead_geist = profile.effective_lead(&cfg45, s.job(side, q_geist).unwrap());
            let want_geist = 120.7 * 1.35 + 3.0;
            assert!(
                (lead_geist - want_geist).abs() < 1e-6 && lead_geist > 90.0,
                "geistattn lead must expand past 90s cap to ~{want_geist}, got {lead_geist}"
            );
            let lead_extreme = profile.effective_lead(&cfg45, s.job(side, q_extreme).unwrap());
            assert!(
                (lead_extreme - 300.0).abs() < 1e-6,
                "default 45s lead ceiling must be max(45*6, 300) = 300s, got {lead_extreme}"
            );
            let lead_short = profile.effective_lead(&cfg45, s.job(side, q_short).unwrap());
            assert!(
                (lead_short - 45.0).abs() < 1e-6,
                "short-prep workload must keep 45s floor, got {lead_short}"
            );

            let cfg60: SwitchConfig = serde_json::from_value(serde_json::json!({
                "listen": [],
                "preparation_lead_secs": 60.0
            }))
            .unwrap();
            let lead_extreme60 = profile.effective_lead(&cfg60, s.job(side, q_extreme).unwrap());
            assert!(
                (lead_extreme60 - (260.0 * 1.35 + 3.0)).abs() < 1e-6,
                "60s lead ceiling is 360s so 354s must not clamp at 300s, got {lead_extreme60}"
            );
        });
    }

    #[test]
    fn shadow_est_gpu_secs_ratio_calibration_wakes_overestimated_queue_in_time() {
        use crate::switch::control::tests::{daemon, enter, spec};

        let mock = crate::roles::nvml_mock();
        let (d, _dir) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_memory_throttle": false
        }));
        let obs = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d.observe(|s| crate::switch::card::observe(&d, s, obs));

        let side = Side::Host(1000);
        let bench = |exp: i64| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            expected_runtime_secs: Some(exp),
            ..spec(Some("uid-1000"))
        };

        // Seed 4 completed Benchmark Exclusive jobs with distinct labels/expectations, all at 0.15x actual/expected.
        for (i, exp) in [100_i64, 150, 200, 250].into_iter().enumerate() {
            let id = enter(&d, side, bench(exp), false, None).0;
            d.with(|s| {
                let j = s.job_mut(side, id).unwrap();
                j.label = Some(format!("hist_kernel_{i} run"));
                j.state = JobState::Done;
                j.runs = 1;
                let st = 1000.0 + i as f64 * 500.0;
                j.started_at = Some(st);
                j.finished_at = Some(st + (exp as f64) * 0.15);
            });
        }

        // Running job declares 120s (new label) admitted 3s ago -> calibrated total = 18s -> 15s remaining!
        let t0 = Instant::now();
        let running = enter(&d, side, bench(120), false, None).0;
        d.with(|s| {
            let j = s.job_mut(side, running).unwrap();
            j.label = Some("bench_p1_runway run".into());
            j.state = JobState::Running;
            j.runs = 1;
            j.admitted_at = Some(t0);
        });

        // Queue 5 new Benchmark jobs declaring 60s each -> calibrated 9s each:
        // pos 1: 15s, pos 2: 24s, pos 3: 33s, pos 4: 42s (all <= 45s lead!), pos 5: 51s (> 45s).
        let mut queued = Vec::new();
        for i in 0..5 {
            let id = enter(&d, side, bench(60), true, None).0;
            d.with(|s| {
                s.job_mut(side, id).unwrap().label = Some(format!("new_bench_{i} case"));
            });
            queued.push(id);
        }

        d.with(|s| {
            tell(&d, s, t0 + Duration::from_secs(3));
            let told: Vec<u64> = queued
                .iter()
                .copied()
                .filter(|&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                .collect();
            assert_eq!(
                told,
                queued[..4],
                "calibrated ratio (0.15x) must wake pos=1..4 (shadow_wait=15..42s <= 45s) and hold pos=5 (51s)"
            );
        });

        // Category::Train remains at face value expected; cold-start (<4 ratio samples) preserves declared expected.
        let train_id = enter(
            &d,
            side,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category: Category::Train,
                expected_runtime_secs: Some(300),
                ..spec(Some("uid-1000"))
            },
            true,
            None,
        )
        .0;
        let cold_id = enter(
            &d,
            side,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                category: Category::Eval,
                expected_runtime_secs: Some(180),
                ..spec(Some("uid-1000"))
            },
            true,
            None,
        )
        .0;
        d.with(|s| {
            let profile = RuntimeProfile::from_state(s);
            assert_eq!(profile.shadow_est_gpu_secs(s.job(side, train_id).unwrap()), Some(300.0));
            assert_eq!(profile.shadow_est_gpu_secs(s.job(side, cold_id).unwrap()), Some(180.0));
        });
    }

    #[test]
    fn slow_preparing_head_interleaved_untold_and_empty_gpu_pipeline_avoid_idle_gaps() {
        use crate::switch::control::tests::{daemon, enter, spec};

        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let excl = |share: &str, cat: Category, exp: i64, host_bytes: Option<u64>| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: cat,
            expected_runtime_secs: Some(exp),
            host_memory_bytes: host_bytes,
            ..spec(Some(share))
        };

        // 4a) Fair-share interleaving inserts an untold place strictly ahead of already-told/ready places:
        //     must pass proximity_ok immediately while places behind last_told_local_pos still wait on shadow_wait.
        let (d_a, _dir_a) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_memory_throttle": false
        }));
        let obs_a = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d_a.observe(|s| crate::switch::card::observe(&d_a, s, obs_a));
        let t0 = Instant::now();
        let holder = enter(&d_a, side, excl("h", Category::Train, 300, None), false, None).0;
        d_a.with(|s| {
            let j = s.job_mut(side, holder).unwrap();
            j.state = JobState::Running;
            j.runs = 1;
            j.admitted_at = Some(t0);
        });
        let p_head = enter(&d_a, side, excl("a", Category::Benchmark, 60, None), true, None).0;
        let p_ready_behind = enter(&d_a, side, excl("a", Category::Benchmark, 60, None), true, None).0;
        let p_tail = enter(&d_a, side, excl("a", Category::Benchmark, 60, None), true, None).0;
        d_a.with(|s| {
            for id in [p_head, p_ready_behind] {
                let p = s.job_mut(side, id).unwrap().place.as_mut().unwrap();
                p.told_at = Some(now_unix());
                p.told_instant = Some(t0);
                p.ready = Some(ReadyFigures {
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    max_runtime_secs: None,
                    shutdown_grace_secs: None,
                });
                p.ready_at = Some(now_unix());
            }
        });
        // Share "b" interleaves strictly ahead of p_ready_behind (line order: p_head, p_interleaved, p_ready_behind, p_tail).
        let p_interleaved = enter(&d_a, side, excl("b", Category::Benchmark, 60, None), true, None).0;
        d_a.with(|s| {
            let order: Vec<u64> = s
                .line()
                .into_iter()
                .filter_map(|(_, e)| match e {
                    Entry::Job(_, id) => Some(id),
                    Entry::Ninfer => None,
                })
                .collect();
            assert_eq!(order, vec![p_head, p_interleaved, p_ready_behind, p_tail]);
            tell(&d_a, s, t0 + Duration::from_secs(10));
            assert!(
                s.job(side, p_interleaved).unwrap().place.as_ref().unwrap().told(),
                "untold place interleaved ahead of already-told/ready places must wake immediately"
            );
            assert!(
                !s.job(side, p_tail).unwrap().place.as_ref().unwrap().told(),
                "untold place behind last_told_local_pos must still obey shadow_wait > lead"
            );
        });

        // 4b) Slow-preparing exclusive head (p80=120s, est_gpu=55s) must NOT push fast jobs (0.8s GPU, 6s prep)
        //     behind it out past lead on shadow, while identical slow-prep jobs still respect sequential shadow_wait.
        let (d_b, _dir_b) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_memory_throttle": false
        }));
        let obs_b = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d_b.observe(|s| crate::switch::card::observe(&d_b, s, obs_b));
        for i in 0..2 {
            let g_seed = enter(&d_b, side, excl("uid-1000", Category::Benchmark, 200, None), true, None).0;
            let r_seed = enter(&d_b, side, excl("uid-1000", Category::Test, 60, None), true, None).0;
            d_b.with(|s| {
                let g = s.job_mut(side, g_seed).unwrap();
                g.label = Some(format!("geistattn seed{i}"));
                g.state = JobState::Done;
                g.runs = 1;
                g.started_at = Some(1000.0 + i as f64 * 300.0);
                g.finished_at = Some(1055.0 + i as f64 * 300.0);
                let gp = g.place.as_mut().unwrap();
                gp.told_at = Some(880.0 + i as f64 * 300.0);
                gp.ready_at = Some(1000.0 + i as f64 * 300.0);

                let r = s.job_mut(side, r_seed).unwrap();
                r.label = Some(format!("rmsnorm seed{i}"));
                r.state = JobState::Done;
                r.runs = 1;
                r.started_at = Some(2000.0 + i as f64 * 50.0);
                r.finished_at = Some(2000.8 + i as f64 * 50.0);
                let rp = r.place.as_mut().unwrap();
                rp.told_at = Some(1994.0 + i as f64 * 50.0);
                rp.ready_at = Some(2000.0 + i as f64 * 50.0);
            });
        }
        let slow_head = enter(&d_b, side, excl("uid-1000", Category::Benchmark, 200, None), true, None).0;
        let mut fast_behind = Vec::new();
        for i in 0..4 {
            let id = enter(&d_b, side, excl("uid-1000", Category::Test, 60, None), true, None).0;
            d_b.with(|s| s.job_mut(side, id).unwrap().label = Some(format!("rmsnorm q{i}")));
            fast_behind.push(id);
        }
        d_b.with(|s| {
            let j = s.job_mut(side, slow_head).unwrap();
            j.label = Some("geistattn head".into());
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(now_unix() - 10.0);
            p.told_instant = Some(t0);
            tell(&d_b, s, t0 + Duration::from_secs(10));
            let told_fast: Vec<u64> = fast_behind
                .iter()
                .copied()
                .filter(|&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                .collect();
            assert_eq!(
                told_fast, fast_behind,
                "slow-preparing exclusive head (prep_rem=110s) must not block fast jobs behind it on shadow"
            );
        });

        // 4c) Empty-GPU backup threshold + multi-job pipeline burst + relaxed stalled_drain_hold.
        let cfg60: SwitchConfig = serde_json::from_value(serde_json::json!({
            "listen": [],
            "preparation_stall_secs": 60.0
        }))
        .unwrap();
        assert_eq!(empty_gpu_backup_secs(&cfg60), Some(5.0));
        let cfg30: SwitchConfig = serde_json::from_value(serde_json::json!({
            "listen": [],
            "preparation_stall_secs": 30.0
        }))
        .unwrap();
        assert_eq!(empty_gpu_backup_secs(&cfg30), Some(3.0));

        // Empty-GPU zero-ready burst: slow head with 13 GiB (exceeding 24 GiB ceiling with 2nd big job)
        // wakes up to 4 backups together at 5s instead of 1-by-1 every 15s.
        const GIB_KIB: u64 = 1024 * 1024;
        let (d_burst, _dir_burst) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": true
        }));
        *d_burst.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 72 * GIB_KIB));
        let obs_burst = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d_burst.observe(|s| crate::switch::card::observe(&d_burst, s, obs_burst));
        let b_head = enter(&d_burst, side, excl("uid-1000", Category::Benchmark, 600, Some(13 * GIB)), true, None).0;
        let b_big = enter(&d_burst, side, excl("uid-1000", Category::Benchmark, 600, Some(13 * GIB)), true, None).0;
        let b_fast: Vec<u64> = (0..4)
            .map(|_| enter(&d_burst, side, excl("uid-1000", Category::Test, 60, Some(1 * GIB)), true, None).0)
            .collect();
        d_burst.with(|s| {
            let p = s.job_mut(side, b_head).unwrap().place.as_mut().unwrap();
            p.told_at = Some(now_unix() - 5.0);
            p.told_instant = Some(t0);
            tell(&d_burst, s, t0 + Duration::from_secs(5));
            let woke: Vec<u64> = std::iter::once(b_big)
                .chain(b_fast.iter().copied())
                .filter(|&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                .collect();
            assert_eq!(
                woke,
                vec![b_big, b_fast[0], b_fast[1], b_fast[2]],
                "empty-GPU zero-ready backup must wake a multi-job burst (4) at 5s instead of 1-at-a-time"
            );
            assert!(
                !s.job(side, b_fast[3]).unwrap().place.as_ref().unwrap().told(),
                "5th backup stays asleep until next interval"
            );
        });

        // Stalled head holds untold job while >=2 ready jobs exist, but releases once only 1 ready job remains
        // so the ready buffer never drains to 0!
        let (d_c, _dir_c) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": false
        }));
        let obs_c = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            Instant::now(),
        );
        d_c.observe(|s| crate::switch::card::observe(&d_c, s, obs_c));
        let stalled_head = enter(&d_c, side, excl("uid-1000", Category::Benchmark, 10, None), true, None).0;
        let untold_next = enter(&d_c, side, excl("uid-1000", Category::Benchmark, 10, None), true, None).0;
        let ready_1 = enter(&d_c, side, excl("uid-1000", Category::Benchmark, 10, None), false, None).0;
        let ready_2 = enter(&d_c, side, excl("uid-1000", Category::Benchmark, 10, None), false, None).0;
        d_c.with(|s| {
            let p = s.job_mut(side, stalled_head).unwrap().place.as_mut().unwrap();
            p.told_at = Some(now_unix() - 65.0);
            p.told_instant = Some(t0);
            p.stalled = true;
            tell(&d_c, s, t0 + Duration::from_secs(65));
            assert!(
                !s.job(side, untold_next).unwrap().place.as_ref().unwrap().told(),
                "stalled_drain_hold keeps untold job asleep while >=2 ready local jobs remain"
            );
            // Drain ready_1 so only 1 ready job (ready_2) remains -> untold_next wakes before hitting 0 ready!
            s.job_mut(side, ready_1).unwrap().state = JobState::Done;
            let _ = ready_2;
            tell(&d_c, s, t0 + Duration::from_secs(66));
            assert!(
                s.job(side, untold_next).unwrap().place.as_ref().unwrap().told(),
                "stalled_drain_hold must release once total_ready_local < 2 so the ready buffer never drains to 0"
            );
        });
    }

    #[test]
    fn empty_gpu_backup_discounts_waiting_headroom_but_charges_active_heads_and_reserve() {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let head1_bytes = (123 * GIB) / 10; // 12.3 GiB
        let head2_bytes = (101 * GIB) / 10; // 10.1 GiB
        let mk_head = |host_bytes: u64| JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            expected_runtime_secs: Some(600),
            host_memory_bytes: Some(host_bytes),
            max_priority: Some(1),
            ..spec(Some("uid-1000"))
        };
        let mk_small = || JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Test,
            expected_runtime_secs: Some(30),
            host_memory_bytes: Some(2 * GIB),
            ..spec(Some("uid-1000"))
        };

        let stalled_place = Place {
            told_at: Some(1.0),
            stalled: true,
            ..Default::default()
        };
        assert_eq!(
            stalled_place.reason(1),
            "stalled: preparation timed out blocking queued jobs"
        );

        // Case 1a: 91 GiB host, 19 GiB MemAvailable (16 GiB reserve), two unparked max1 heads
        // declaring 12.3 GiB + 10.1 GiB with 0M RSS and explicit waiting reasons.
        let t0 = Instant::now();
        let (d_wait, _dir_wait) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": true
        }));
        *d_wait.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 19 * GIB_KIB));
        let obs_wait = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            t0,
        );
        d_wait.observe(|s| crate::switch::card::observe(&d_wait, s, obs_wait));

        let h1 = enter(&d_wait, side, mk_head(head1_bytes), true, None).0;
        let h2 = enter(&d_wait, side, mk_head(head2_bytes), true, None).0;
        let s1 = enter(&d_wait, side, mk_small(), true, None).0;
        let s2 = enter(&d_wait, side, mk_small(), true, None).0;

        d_wait.with(|s| {
            for id in [h1, h2] {
                let j = s.job_mut(side, id).unwrap();
                j.host_memory_used_bytes = Some(0);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(now_unix());
                p.told_instant = Some(t0);
                p.waiting = Some("waiting for host memory".into());
            }
            // Before 5s backup threshold, normal allows() still charges total_preparing_host_bytes.
            tell(&d_wait, s, t0 + Duration::from_secs(4));
            assert!(!s.job(side, s1).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, s2).unwrap().place.as_ref().unwrap().told());

            // At t=5s, empty-GPU backup discounts explicitly-waiting unallocated headroom:
            // s1 fits (19 - 0 >= 16 + 2), while s2 stays asleep (19 - 2 < 16 + 2).
            tell(&d_wait, s, t0 + Duration::from_secs(5));
            assert!(
                s.job(side, s1).unwrap().place.as_ref().unwrap().told(),
                "one 2 GiB backup must wake at t=5s when waiting heads have not allocated headroom"
            );
            assert!(
                !s.job(side, s2).unwrap().place.as_ref().unwrap().told(),
                "second 2 GiB backup must stay asleep to protect the 16 GiB host-RAM reserve"
            );
        });

        // Case 1b: if a preparing head has waiting == None (actively allocating), it still charges
        // its full 12.3 GiB remaining headroom at t=5s so reserve_bytes is not breached prematurely.
        let (d_active, _dir_active) = daemon(serde_json::json!({
            "nvml": mock,
            "preparation_lead_secs": 45.0,
            "preparation_stall_secs": 60.0,
            "preparation_memory_throttle": true
        }));
        *d_active.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 19 * GIB_KIB));
        let obs_active = crate::switch::card::tests::sampled(
            crate::gpu::Sample {
                memory: Some((32 * GIB, 32 * GIB)),
                ..Default::default()
            },
            t0,
        );
        d_active.observe(|s| crate::switch::card::observe(&d_active, s, obs_active));

        let a1 = enter(&d_active, side, mk_head(head1_bytes), true, None).0;
        let a2 = enter(&d_active, side, mk_head(head2_bytes), true, None).0;
        let b1 = enter(&d_active, side, mk_small(), true, None).0;
        let b2 = enter(&d_active, side, mk_small(), true, None).0;

        d_active.with(|s| {
            for (id, waiting) in [(a1, None), (a2, Some("waiting for host memory".into()))] {
                let j = s.job_mut(side, id).unwrap();
                j.host_memory_used_bytes = Some(0);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(now_unix());
                p.told_instant = Some(t0);
                p.waiting = waiting;
            }
            tell(&d_active, s, t0 + Duration::from_secs(5));
            assert!(
                !s.job(side, b1).unwrap().place.as_ref().unwrap().told(),
                "active head with waiting == None must still charge 12.3 GiB at t=5s"
            );
            assert!(!s.job(side, b2).unwrap().place.as_ref().unwrap().told());
        });

        // Case 1c: unparking a long-parked place refreshes told_instant (fresh 5s empty-GPU backup
        // grace) without altering told_at telemetry.
        d_wait.with(|s| {
            let j = s.job_mut(side, h1).unwrap();
            let old_told_at = 1234.5;
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(old_told_at);
            p.told_instant = Some(t0 - Duration::from_secs(300));
            wait(j, "waiting for host memory".into(), true).unwrap();
            assert!(j.place.as_ref().unwrap().parked);
            wait(j, String::new(), false).unwrap();
            let p = j.place.as_ref().unwrap();
            assert!(!p.parked);
            assert_eq!(p.told_at, Some(old_told_at), "unpark must preserve told_at telemetry");
            assert!(
                p.told_instant.unwrap().elapsed() < Duration::from_secs(5),
                "unpark must refresh told_instant so empty-GPU backup does not fire at 0 ms"
            );
        });
    }

    #[test]
    fn parse_meminfo_kib_parses_swap_and_handles_missing_and_truncated_buffers() {
        let sample = "\
MemTotal:       96329592 kB
MemFree:          512000 kB
MemAvailable:    9332326 kB
Buffers:          102400 kB
Cached:          8192000 kB
SwapCached:       204800 kB
SwapTotal:      33554428 kB
SwapFree:            104 kB
";
        let expected = MemInfoKib {
            total_kib: 96_329_592,
            avail_kib: 9_332_326,
            swap_total_kib: 33_554_428,
            swap_free_kib: 104,
        };
        assert_eq!(parse_meminfo_kib(sample), Some(expected));
        assert_eq!(parse_meminfo_complete_buf(sample.as_bytes()), Some(expected));

        // Absent SwapTotal/SwapFree lines trigger fallback in complete_buf and default to 0 in full parse.
        let no_swap = "MemTotal:       96329592 kB\nMemAvailable:   30000000 kB\n";
        assert_eq!(parse_meminfo_complete_buf(no_swap.as_bytes()), None);
        assert_eq!(
            parse_meminfo_kib(no_swap),
            Some(MemInfoKib {
                total_kib: 96_329_592,
                avail_kib: 30_000_000,
                swap_total_kib: 0,
                swap_free_kib: 0,
            })
        );

        // A mid-line truncated stack buffer must return None rather than misparsing partial digits.
        let truncated =
            "MemTotal: 96329592 kB\nMemAvailable: 30000000 kB\nSwapTotal: 33554428 kB\nSwapFree: 12";
        assert_eq!(parse_meminfo_complete_buf(truncated.as_bytes()), None);

        // Swap lines located past the 2048-byte stack buffer miss complete_buf and succeed on full parse.
        let mut padded =
            String::from("MemTotal:       96329592 kB\nMemAvailable:   30000000 kB\n");
        for i in 0..80 {
            padded.push_str(&format!("PaddingField{i:02}:       123456 kB\n"));
        }
        padded.push_str("SwapTotal:      33554428 kB\nSwapFree:        4194304 kB\n");
        assert!(padded.len() > 2048);
        assert_eq!(parse_meminfo_complete_buf(&padded.as_bytes()[..2048]), None);
        assert_eq!(
            parse_meminfo_kib(&padded),
            Some(MemInfoKib {
                total_kib: 96_329_592,
                avail_kib: 30_000_000,
                swap_total_kib: 33_554_428,
                swap_free_kib: 4_194_304,
            })
        );

        // SwapFree exceeding SwapTotal is clamped to SwapTotal for parity with compiler::resources.
        let clamped_swap = "\
MemTotal:       96329592 kB
MemAvailable:   30000000 kB
SwapTotal:       2097152 kB
SwapFree:        4194304 kB
";
        let expected_clamped = MemInfoKib {
            total_kib: 96_329_592,
            avail_kib: 30_000_000,
            swap_total_kib: 2_097_152,
            swap_free_kib: 2_097_152,
        };
        assert_eq!(
            parse_meminfo_complete_buf(clamped_swap.as_bytes()),
            Some(expected_clamped)
        );
        assert_eq!(parse_meminfo_kib(clamped_swap), Some(expected_clamped));

        // Missing SwapTotal with non-zero SwapFree clamps swap_free_kib to 0 in full parse.
        let free_without_total = "\
MemTotal:       96329592 kB
MemAvailable:   30000000 kB
SwapFree:        4194304 kB
";
        assert_eq!(
            parse_meminfo_complete_buf(free_without_total.as_bytes()),
            None
        );
        assert_eq!(
            parse_meminfo_kib(free_without_total),
            Some(MemInfoKib {
                total_kib: 96_329_592,
                avail_kib: 30_000_000,
                swap_total_kib: 0,
                swap_free_kib: 0,
            })
        );

        // Missing MemTotal or MemAvailable returns None.
        assert_eq!(
            parse_meminfo_kib("MemTotal: 96329592 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"),
            None
        );
        assert_eq!(
            parse_meminfo_kib("MemAvailable: 30000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"),
            None
        );
    }

    #[test]
    fn host_ram_budget_swap_pressure_and_acute_swap_pressure_gates() {
        const GIB_KIB: u64 = 1024 * 1024;
        const MIB_KIB: u64 = 1024;
        let cfg: SwitchConfig = serde_json::from_value(serde_json::json!({"listen": []})).unwrap();
        let ram = Some((91 * GIB_KIB, 60 * GIB_KIB));

        // No swap or swap < 1 GiB never trips swap pressure.
        let no_swap = HostRamBudget::new_with_swap(&cfg, true, ram, Some((0, 0)));
        assert!(!no_swap.swap_pressure);
        assert!(!no_swap.acute_swap_pressure);
        let tiny_swap = HostRamBudget::new_with_swap(&cfg, true, ram, Some((512 * MIB_KIB, 0)));
        assert!(!tiny_swap.swap_pressure);
        assert!(!tiny_swap.acute_swap_pressure);

        // 10 GiB swap: pressure threshold = 2 GiB (swap_total / 5), acute threshold = 512 MiB (swap_total / 20).
        let b10_ok =
            HostRamBudget::new_with_swap(&cfg, true, ram, Some((10 * GIB_KIB, 2 * GIB_KIB)));
        assert!(!b10_ok.swap_pressure);
        assert!(!b10_ok.acute_swap_pressure);
        let b10_press = HostRamBudget::new_with_swap(
            &cfg,
            true,
            ram,
            Some((10 * GIB_KIB, 2 * GIB_KIB - 1)),
        );
        assert!(b10_press.swap_pressure);
        assert!(!b10_press.acute_swap_pressure);
        let b10_acute_edge = HostRamBudget::new_with_swap(
            &cfg,
            true,
            ram,
            Some((10 * GIB_KIB, 512 * MIB_KIB)),
        );
        assert!(b10_acute_edge.swap_pressure);
        assert!(!b10_acute_edge.acute_swap_pressure);
        let b10_acute = HostRamBudget::new_with_swap(
            &cfg,
            true,
            ram,
            Some((10 * GIB_KIB, 512 * MIB_KIB - 1)),
        );
        assert!(b10_acute.swap_pressure);
        assert!(b10_acute.acute_swap_pressure);

        // 32 GiB swap: pressure capped at 4 GiB, acute capped at 1 GiB.
        let b32_ok =
            HostRamBudget::new_with_swap(&cfg, true, ram, Some((32 * GIB_KIB, 4 * GIB_KIB)));
        assert!(!b32_ok.swap_pressure);
        assert!(!b32_ok.acute_swap_pressure);
        assert!(b32_ok.allows(1, 2 * GIB, 4 * GIB, 0));
        assert!(b32_ok.allows_reserve_only(2 * GIB, 0));
        assert!(b32_ok.allows_external_reserve_only(256 << 20, 0));

        // Moderate swap pressure (2 GiB free of 32 GiB): speculative local + external pause,
        // while Wave 1 head (eff_counted == 0) and empty-GPU backup (allows_reserve_only) stay open.
        let b32_press =
            HostRamBudget::new_with_swap(&cfg, true, ram, Some((32 * GIB_KIB, 2 * GIB_KIB)));
        assert!(b32_press.swap_pressure);
        assert!(!b32_press.acute_swap_pressure);
        assert!(b32_press.allows(0, 8 * GIB, 0, 0));
        assert!(!b32_press.allows(1, 2 * GIB, 4 * GIB, 0));
        assert!(b32_press.allows_reserve_only(2 * GIB, 0));
        assert!(!b32_press.allows_external_reserve_only(256 << 20, 0));

        // Exact 1 GiB boundary is not acute; 104 KiB (near-OOM exhaustion) is acute and halts
        // allows_reserve_only while still preserving Wave 1 head anti-starvation.
        let b32_1g =
            HostRamBudget::new_with_swap(&cfg, true, ram, Some((32 * GIB_KIB, GIB_KIB)));
        assert!(b32_1g.swap_pressure);
        assert!(!b32_1g.acute_swap_pressure);
        let b32_acute = HostRamBudget::new_with_swap(&cfg, true, ram, Some((32 * GIB_KIB, 104)));
        assert!(b32_acute.swap_pressure);
        assert!(b32_acute.acute_swap_pressure);
        assert!(b32_acute.allows(0, 8 * GIB, 0, 0));
        assert!(!b32_acute.allows(1, 2 * GIB, 4 * GIB, 0));
        assert!(!b32_acute.allows_reserve_only(2 * GIB, 0));
        assert!(!b32_acute.allows_external_reserve_only(256 << 20, 0));

        // Swap gating remains active when wave_mode is false (no local NVML).
        let b_no_wave = HostRamBudget::new_with_swap(&cfg, false, ram, Some((32 * GIB_KIB, 104)));
        assert!(b_no_wave.swap_pressure);
        assert!(b_no_wave.acute_swap_pressure);
        assert!(!b_no_wave.allows_external_reserve_only(256 << 20, 0));

        // Disabling preparation_memory_throttle disables swap gating.
        let cfg_off: SwitchConfig = serde_json::from_value(serde_json::json!({
            "listen": [],
            "preparation_memory_throttle": false
        }))
        .unwrap();
        let off = HostRamBudget::new_with_swap(&cfg_off, true, ram, Some((32 * GIB_KIB, 0)));
        assert!(!off.swap_pressure);
        assert!(!off.acute_swap_pressure);
        assert!(off.allows(2, 4 * GIB, 8 * GIB, 0));
        assert!(off.allows_reserve_only(4 * GIB, 0));
        assert!(off.allows_external_reserve_only(4 * GIB, 0));
    }

    #[test]
    fn tell_swap_pressure_gates_local_speculative_and_empty_gpu_backup_with_anti_starvation() {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let t0 = Instant::now();
        let mk_job = || JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Test,
            expected_runtime_secs: Some(10),
            host_memory_bytes: Some(2 * GIB),
            ..spec(Some("uid-1000"))
        };
        let setup = |swap_hook: Option<(u64, u64)>| {
            let (d, dir) = daemon(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 60 * GIB_KIB));
            *d.hooks.swapinfo_kib.lock().unwrap() = swap_hook;
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            d.observe(|s| crate::switch::card::observe(&d, s, obs));
            (d, dir)
        };

        // When only meminfo_kib is hooked (swapinfo_kib == None), swap defaults to (0, 0) and
        // existing speculative telling is unaffected.
        let (d_default, _dir0) = setup(None);
        assert_eq!(
            current_meminfo_full_kib(&d_default),
            Some(MemInfoKib {
                total_kib: 91 * GIB_KIB,
                avail_kib: 60 * GIB_KIB,
                swap_total_kib: 0,
                swap_free_kib: 0,
            })
        );
        let d0 = enter(&d_default, side, mk_job(), true, None).0;
        let d1 = enter(&d_default, side, mk_job(), true, None).0;
        let d2 = enter(&d_default, side, mk_job(), true, None).0;
        d_default.with(|s| {
            tell(&d_default, s, t0);
            assert!(s.job(side, d0).unwrap().place.as_ref().unwrap().told());
            assert!(s.job(side, d1).unwrap().place.as_ref().unwrap().told());
            assert!(s.job(side, d2).unwrap().place.as_ref().unwrap().told());
        });

        // Moderate swap pressure (2 GiB free of 32 GiB): Wave 1 head wakes at t0 while speculative
        // followers pause; at t0+5s empty-GPU backup still unblocks followers (!acute_swap_pressure).
        let (d_mod, _dir1) = setup(Some((32 * GIB_KIB, 2 * GIB_KIB)));
        let m0 = enter(&d_mod, side, mk_job(), true, None).0;
        let m1 = enter(&d_mod, side, mk_job(), true, None).0;
        let m2 = enter(&d_mod, side, mk_job(), true, None).0;
        d_mod.with(|s| {
            tell(&d_mod, s, t0);
            assert!(
                s.job(side, m0).unwrap().place.as_ref().unwrap().told(),
                "Wave 1 head must still wake under moderate swap pressure"
            );
            assert!(
                !s.job(side, m1).unwrap().place.as_ref().unwrap().told(),
                "speculative follower must pause under moderate swap pressure"
            );
            assert!(!s.job(side, m2).unwrap().place.as_ref().unwrap().told());

            tell(&d_mod, s, t0 + Duration::from_secs(5));
            assert!(
                s.job(side, m1).unwrap().place.as_ref().unwrap().told(),
                "empty-GPU backup must still unblock under non-acute swap pressure"
            );
            assert!(s.job(side, m2).unwrap().place.as_ref().unwrap().told());
        });

        // Acute swap exhaustion (104 KiB free of 32 GiB): Wave 1 head still wakes for
        // anti-starvation, but both speculative telling and empty-GPU backup stay halted.
        let (d_acute, _dir2) = setup(Some((32 * GIB_KIB, 104)));
        let a0 = enter(&d_acute, side, mk_job(), true, None).0;
        let a1 = enter(&d_acute, side, mk_job(), true, None).0;
        let a2 = enter(&d_acute, side, mk_job(), true, None).0;
        d_acute.with(|s| {
            tell(&d_acute, s, t0);
            assert!(
                s.job(side, a0).unwrap().place.as_ref().unwrap().told(),
                "Wave 1 head must still wake under acute swap pressure"
            );
            assert!(!s.job(side, a1).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, a2).unwrap().place.as_ref().unwrap().told());

            tell(&d_acute, s, t0 + Duration::from_secs(5));
            assert!(
                !s.job(side, a1).unwrap().place.as_ref().unwrap().told(),
                "empty-GPU backup must halt under acute swap exhaustion"
            );
            assert!(!s.job(side, a2).unwrap().place.as_ref().unwrap().told());
        });
    }

    #[test]
    fn tell_swap_pressure_gates_external_lookahead_and_used_on_gpu_1() {
        use crate::protocol::ExecutionTarget;
        use crate::switch::control::tests::{daemon, enter, spec};
        use crate::switch::external::{ExternalGpu, ExternalTelemetry, ProviderOwner};
        use tokio::sync::mpsc;

        const GIB_KIB: u64 = 1024 * 1024;
        let side = Side::Host(1000);
        let t0 = Instant::now();
        let ext_spec = || JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            expected_runtime_secs: Some(60),
            execution_target: Some(ExecutionTarget {
                runner: Some("opsec".into()),
                allow_local: false,
                allow_external: true,
                ..Default::default()
            }),
            ..spec(Some("uid-1000"))
        };

        let run_case = |swap_hook: Option<(u64, u64)>| -> usize {
            let (d, _dir) = daemon(serde_json::json!({
                "preparation_places": 4,
                "preparation_memory_throttle": true
            }));
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 60 * GIB_KIB));
            *d.hooks.swapinfo_kib.lock().unwrap() = swap_hook;
            let (tx, _rx) = mpsc::unbounded_channel();
            d.with(|s| {
                s.external_gpus.insert(
                    "vast-swap:0".into(),
                    ExternalGpu {
                        gpu_id: "vast-swap:0".into(),
                        provider: "vast".into(),
                        instance_id: "inst-swap".into(),
                        device_ordinal: 0,
                        name: "NVIDIA RTX PRO 6000".into(),
                        gpu_class: "rtx_pro_6000".into(),
                        compute_cap: [12, 0],
                        sm_count: Some(188),
                        vram_total_bytes: 96 * GIB,
                        pcie_bw_gbps: Some(64.0),
                        pci_gen: None,
                        gpu_lanes: None,
                        country_code: None,
                        region: None,
                        billing: None,
                        host_ram_total_bytes: Some(168 * GIB),
                        rented_since: None,
                        provision_started_at: None,
                        owner_agent_id: None,
                        max_runtime_secs: None,
                        max_runtime_grace_secs: None,
                        idle_timeout_secs: None,
                        idle_warn_secs: None,
                        idle_warn_repeat_secs: None,
                        idle_notify_agents: Vec::new(),
                        observe_only: false,
                        trusted: false,
                        interruptible: false,
                        prefer_busy: true,
                        verify_on_release: true,
                        authorized_sides: BTreeSet::from([side]),
                        allowed_runners: vec!["opsec".into()],
                        allowed_categories: None,
                        state: ExternalGpuState::Ready,
                        note: None,
                        endpoint: serde_json::json!({}),
                        registered_at: 0.0,
                        cleaning_since_ts: None,
                        idle_since: None,
                        telemetry: ExternalTelemetry {
                            host_ram_total_bytes: Some(168 * GIB),
                            host_ram_used_bytes: Some(18 * GIB),
                            ..Default::default()
                        },
                        owner: ProviderOwner::Active {
                            conn_id: 1,
                            peer_uid: 1000,
                            tx,
                        },
                    },
                );
            });
            let ids: Vec<u64> = (0..4)
                .map(|_| enter(&d, side, ext_spec(), true, None).0)
                .collect();
            d.with(|s| {
                tell(&d, s, t0);
                ids.iter()
                    .filter(|&&id| s.job(side, id).unwrap().place.as_ref().unwrap().told())
                    .count()
            })
        };

        // Healthy swap: all 4 external places wake.
        assert_eq!(run_case(None), 4);
        // Moderate swap pressure: used_on_gpu == 0 and used_on_gpu == 1 wake, deeper lookahead pauses.
        assert_eq!(run_case(Some((32 * GIB_KIB, 2 * GIB_KIB))), 2);
        // Acute swap exhaustion: only used_on_gpu == 0 wakes (anti-starvation), used_on_gpu == 1 halts.
        assert_eq!(run_case(Some((32 * GIB_KIB, 104))), 1);
    }

    #[test]
    fn ready_local_job_retains_explicit_host_memory_bytes_floor_while_undeclared_uses_ready_charge()
    {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        const MIB: u64 = 1 << 20;
        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let t0 = Instant::now();

        let setup_with_holder = || {
            let (d, dir) = daemon(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": true
            }));
            // 91 GiB host, 60 GiB available -> max_host = 24 GiB, reserve = 16 GiB.
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 60 * GIB_KIB));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            d.observe(|s| crate::switch::card::observe(&d, s, obs));
            let holder = enter(
                &d,
                side,
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(20),
                    ..spec(Some("holder"))
                },
                false,
                None,
            )
            .0;
            d.with(|s| {
                let j = s.job_mut(side, holder).unwrap();
                j.state = JobState::Running;
                j.runs = 1;
                j.admitted_at = Some(t0);
            });
            (d, dir)
        };
        let shared = |host_bytes: Option<u64>| JobSpec {
            mode: Mode::Shared,
            vram: 4 * GIB,
            category: Category::Train,
            expected_runtime_secs: Some(10),
            host_memory_bytes: host_bytes,
            ..spec(Some("uid-1000"))
        };
        let mark_ready = |s: &mut State, id: u64, rss: u64| {
            let j = s.job_mut(side, id).unwrap();
            j.host_memory_used_bytes = Some(rss);
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(now_unix());
            p.told_instant = Some(t0);
            p.ready = Some(ReadyFigures {
                vram: 4 * GIB,
                expected_runtime_secs: Some(10),
                max_runtime_secs: None,
                shutdown_grace_secs: None,
            });
            p.ready_at = Some(now_unix());
        };

        // Explicit host_memory_bytes = 9.5 GiB on Ready jobs must not collapse to 2.8 GiB RSS:
        // two Ready jobs hold 19.0 GiB so a 3rd 9.5 GiB job (28.5 > 24 GiB) stays asleep.
        let (d_floor, _dir1) = setup_with_holder();
        let r0 = enter(&d_floor, side, shared(Some(9728 * MIB)), true, None).0;
        let r1 = enter(&d_floor, side, shared(Some(9728 * MIB)), true, None).0;
        let r2 = enter(&d_floor, side, shared(Some(9728 * MIB)), true, None).0;
        d_floor.with(|s| {
            mark_ready(s, r0, 2800 * MIB);
            mark_ready(s, r1, 2800 * MIB);
            tell(&d_floor, s, t0);
            assert!(
                !s.job(side, r2).unwrap().place.as_ref().unwrap().told(),
                "Ready jobs with explicit 9.5 GiB host_memory_bytes must keep their declared floor"
            );
        });

        // If a Ready job's measured RSS exceeds its explicit host_memory_bytes, charge max(measured, declared).
        let (d_over, _dir2) = setup_with_holder();
        let o0 = enter(&d_over, side, shared(Some(4 * GIB)), true, None).0;
        let o1 = enter(&d_over, side, shared(Some(8 * GIB)), true, None).0;
        d_over.with(|s| {
            mark_ready(s, o0, 18 * GIB);
            tell(&d_over, s, t0);
            assert!(
                !s.job(side, o1).unwrap().place.as_ref().unwrap().told(),
                "Ready job exceeding declared 4 GiB with 18 GiB RSS must charge 18 GiB"
            );
        });

        // Undeclared host_memory_bytes: None on a Ready job uses measured ready_charge (1 GiB < 2 GiB default),
        // letting a 23 GiB follower fit (1 + 23 <= 24 GiB), whereas explicit Some(2 GiB) blocks it (2 + 23 > 24 GiB).
        let (d_undec, _dir3) = setup_with_holder();
        let u0 = enter(&d_undec, side, shared(None), true, None).0;
        let u1 = enter(&d_undec, side, shared(Some(23 * GIB)), true, None).0;
        d_undec.with(|s| {
            mark_ready(s, u0, GIB);
            tell(&d_undec, s, t0);
            assert!(
                s.job(side, u1).unwrap().place.as_ref().unwrap().told(),
                "undeclared Ready job must use its measured ready_charge (1 GiB) without defaulting to 2 GiB"
            );
        });

        let (d_decl, _dir4) = setup_with_holder();
        let c0 = enter(&d_decl, side, shared(Some(2 * GIB)), true, None).0;
        let c1 = enter(&d_decl, side, shared(Some(23 * GIB)), true, None).0;
        d_decl.with(|s| {
            mark_ready(s, c0, GIB);
            tell(&d_decl, s, t0);
            assert!(
                !s.job(side, c1).unwrap().place.as_ref().unwrap().told(),
                "explicit host_memory_bytes = 2 GiB on Ready job must floor 1 GiB RSS up to 2 GiB"
            );
        });
    }

    #[test]
    fn tell_stalled_head_under_acute_swap_pressure_holds_followers_without_cascade() {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let t0 = Instant::now();
        let mk_job = || JobSpec {
            mode: Mode::Exclusive,
            vram: 0,
            category: Category::Benchmark,
            expected_runtime_secs: Some(10),
            host_memory_bytes: Some(2 * GIB),
            ..spec(Some("uid-1000"))
        };
        let setup = |avail_gib: u64, swap_hook: Option<(u64, u64)>| {
            let (d, dir) = daemon(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, avail_gib * GIB_KIB));
            *d.hooks.swapinfo_kib.lock().unwrap() = swap_hook;
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            d.observe(|s| crate::switch::card::observe(&d, s, obs));
            (d, dir)
        };

        // Acute swap exhaustion (104 KiB free of 32 GiB), empty GPU, total_ready_local == 0:
        // j0 wakes as Wave 1 head; once j0 is marked `stalled` after 60s (while compile-queue
        // pauses compiles), `tell()` must hold j1 and j2 asleep instead of cascade-waking j1 via
        // the `eff_counted == 0` anti-starvation escape hatch.
        let (d_acute, _dir1) = setup(60, Some((32 * GIB_KIB, 104)));
        let a0 = enter(&d_acute, side, mk_job(), true, None).0;
        let a1 = enter(&d_acute, side, mk_job(), true, None).0;
        let a2 = enter(&d_acute, side, mk_job(), true, None).0;
        d_acute.with(|s| {
            tell(&d_acute, s, t0);
            assert!(s.job(side, a0).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, a1).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, a2).unwrap().place.as_ref().unwrap().told());

            let p0 = s.job_mut(side, a0).unwrap().place.as_mut().unwrap();
            p0.waiting = Some("paused by acute host swap exhaustion".into());
            p0.stalled = true;
            assert_eq!(
                p0.reason(1),
                "stalled: paused by acute host swap exhaustion"
            );

            let untold = tell(&d_acute, s, t0 + Duration::from_secs(60));
            assert!(
                !s.job(side, a1).unwrap().place.as_ref().unwrap().told(),
                "stalled head under acute_swap_pressure must hold j1 asleep rather than cascade-waking via eff_counted == 0"
            );
            assert!(!s.job(side, a2).unwrap().place.as_ref().unwrap().told());
            assert_eq!(
                s.job(side, a1).unwrap().place.as_ref().unwrap().reason(2),
                "placed: position 2"
            );
            assert_eq!(
                untold.get(&(side, a1)).map(|b| b.kind),
                Some(BlockerKind::PreparingAhead)
            );
        });

        // Once swap recovers (!acute_swap_pressure), the empty-GPU stall bypass resumes and wakes j1.
        *d_acute.hooks.swapinfo_kib.lock().unwrap() = Some((32 * GIB_KIB, 8 * GIB_KIB));
        d_acute.with(|s| {
            tell(&d_acute, s, t0 + Duration::from_secs(61));
            assert!(
                s.job(side, a1).unwrap().place.as_ref().unwrap().told(),
                "after acute swap exhaustion clears, empty-GPU stall bypass must wake j1"
            );
        });

        // Non-acute moderate swap pressure (2 GiB free of 32 GiB): empty-GPU stall bypass wakes j1
        // via eff_counted == 0 while swap_pressure still holds j2 asleep.
        let (d_mod, _dir2) = setup(60, Some((32 * GIB_KIB, 2 * GIB_KIB)));
        let m0 = enter(&d_mod, side, mk_job(), true, None).0;
        let m1 = enter(&d_mod, side, mk_job(), true, None).0;
        let m2 = enter(&d_mod, side, mk_job(), true, None).0;
        d_mod.with(|s| {
            tell(&d_mod, s, t0);
            assert!(s.job(side, m0).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, m1).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, m2).unwrap().place.as_ref().unwrap().told());

            s.job_mut(side, m0).unwrap().place.as_mut().unwrap().stalled = true;
            tell(&d_mod, s, t0 + Duration::from_secs(60));
            assert!(
                s.job(side, m1).unwrap().place.as_ref().unwrap().told(),
                "under non-acute swap pressure, empty-GPU stall bypass must still wake j1"
            );
            assert!(
                !s.job(side, m2).unwrap().place.as_ref().unwrap().told(),
                "moderate swap pressure must still hold j2 asleep behind woken j1"
            );
        });

        // Normal swap (!acute_swap_pressure) with low RAM (< 16 GiB reserve) and total_ready_local == 0:
        // existing empty-GPU stall bypass still wakes j1 via eff_counted == 0 while holding j2.
        let (d_normal, _dir3) = setup(13, Some((32 * GIB_KIB, 8 * GIB_KIB)));
        let n0 = enter(&d_normal, side, mk_job(), true, None).0;
        let n1 = enter(&d_normal, side, mk_job(), true, None).0;
        let n2 = enter(&d_normal, side, mk_job(), true, None).0;
        d_normal.with(|s| {
            tell(&d_normal, s, t0);
            assert!(s.job(side, n0).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, n1).unwrap().place.as_ref().unwrap().told());
            assert!(!s.job(side, n2).unwrap().place.as_ref().unwrap().told());

            s.job_mut(side, n0).unwrap().place.as_mut().unwrap().stalled = true;
            tell(&d_normal, s, t0 + Duration::from_secs(60));
            assert!(
                s.job(side, n1).unwrap().place.as_ref().unwrap().told(),
                "under normal swap, empty-GPU stall bypass must still wake j1 via eff_counted == 0"
            );
            assert!(
                !s.job(side, n2).unwrap().place.as_ref().unwrap().told(),
                "second follower stays asleep below 16 GiB reserve"
            );
        });
    }

    #[test]
    fn ready_local_job_with_zero_host_memory_bytes_uses_measured_ready_charge() {
        use crate::switch::control::tests::{daemon, enter, spec};

        const GIB_KIB: u64 = 1024 * 1024;
        let mock = crate::roles::nvml_mock();
        let side = Side::Host(1000);
        let t0 = Instant::now();

        let setup_with_holder = || {
            let (d, dir) = daemon(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": true
            }));
            // 91 GiB host, 60 GiB available -> max_host = 24 GiB, reserve = 16 GiB.
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 60 * GIB_KIB));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            d.observe(|s| crate::switch::card::observe(&d, s, obs));
            let holder = enter(
                &d,
                side,
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(20),
                    ..spec(Some("holder"))
                },
                false,
                None,
            )
            .0;
            d.with(|s| {
                let j = s.job_mut(side, holder).unwrap();
                j.state = JobState::Running;
                j.runs = 1;
                j.admitted_at = Some(t0);
            });
            (d, dir)
        };
        let shared = |host_bytes: Option<u64>| JobSpec {
            mode: Mode::Shared,
            vram: 4 * GIB,
            category: Category::Train,
            expected_runtime_secs: Some(10),
            host_memory_bytes: host_bytes,
            ..spec(Some("uid-1000"))
        };
        let mark_ready = |s: &mut State, id: u64, rss: u64| {
            let j = s.job_mut(side, id).unwrap();
            j.host_memory_used_bytes = Some(rss);
            let p = j.place.as_mut().unwrap();
            p.told_at = Some(now_unix());
            p.told_instant = Some(t0);
            p.ready = Some(ReadyFigures {
                vram: 4 * GIB,
                expected_runtime_secs: Some(10),
                max_runtime_secs: None,
                shutdown_grace_secs: None,
            });
            p.ready_at = Some(now_unix());
        };

        // Explicit host_memory_bytes = Some(0) with 18 GiB measured ready_charge must charge
        // max(18 GiB, 0) = 18 GiB (never under-charging as 0 or 2 GiB default):
        // a 7 GiB follower exceeds 24 GiB (18 + 7 = 25 > 24) and stays asleep, while a 6 GiB
        // follower fits exactly (18 + 6 = 24 <= 24) and wakes.
        let (d_block, _dir1) = setup_with_holder();
        let z0 = enter(&d_block, side, shared(Some(0)), true, None).0;
        let z1 = enter(&d_block, side, shared(Some(7 * GIB)), true, None).0;
        d_block.with(|s| {
            mark_ready(s, z0, 18 * GIB);
            assert_eq!(s.job(side, z0).unwrap().ready_charge(t0), Some(18 * GIB));
            tell(&d_block, s, t0);
            assert!(
                !s.job(side, z1).unwrap().place.as_ref().unwrap().told(),
                "Ready job with host_memory_bytes: Some(0) and 18 GiB ready_charge must charge 18 GiB and block a 7 GiB follower"
            );
        });

        let (d_fit, _dir2) = setup_with_holder();
        let f0 = enter(&d_fit, side, shared(Some(0)), true, None).0;
        let f1 = enter(&d_fit, side, shared(Some(6 * GIB)), true, None).0;
        d_fit.with(|s| {
            mark_ready(s, f0, 18 * GIB);
            tell(&d_fit, s, t0);
            assert!(
                s.job(side, f1).unwrap().place.as_ref().unwrap().told(),
                "Ready job with host_memory_bytes: Some(0) and 18 GiB ready_charge must charge exactly 18 GiB and allow a 6 GiB follower"
            );
        });

        // Explicit host_memory_bytes = Some(0) with 1 GiB measured ready_charge (< 2 GiB default)
        // must charge max(1 GiB, 0) = 1 GiB: a 23 GiB follower fits (1 + 23 <= 24) while a 24 GiB
        // follower exceeds 24 GiB (1 + 24 > 24).
        let (d_small_fit, _dir3) = setup_with_holder();
        let s0 = enter(&d_small_fit, side, shared(Some(0)), true, None).0;
        let s1 = enter(&d_small_fit, side, shared(Some(23 * GIB)), true, None).0;
        d_small_fit.with(|s| {
            mark_ready(s, s0, GIB);
            tell(&d_small_fit, s, t0);
            assert!(
                s.job(side, s1).unwrap().place.as_ref().unwrap().told(),
                "Ready job with host_memory_bytes: Some(0) and 1 GiB ready_charge must charge 1 GiB without defaulting to 2 GiB"
            );
        });

        let (d_small_block, _dir4) = setup_with_holder();
        let b0 = enter(&d_small_block, side, shared(Some(0)), true, None).0;
        let b1 = enter(&d_small_block, side, shared(Some(24 * GIB)), true, None).0;
        d_small_block.with(|s| {
            mark_ready(s, b0, GIB);
            tell(&d_small_block, s, t0);
            assert!(
                !s.job(side, b1).unwrap().place.as_ref().unwrap().told(),
                "Ready job with host_memory_bytes: Some(0) and 1 GiB ready_charge must not under-charge as 0"
            );
        });
    }
}
