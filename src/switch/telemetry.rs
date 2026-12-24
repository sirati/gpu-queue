//! A job's card figures over the time it used its grants. Each sample is weighted by the interval before it, since
//! NVML's power and utilisation readings average the period before the read; an interval counts only inside one
//! grant and no longer than the poll's gap bound, and a peak counts every sample. A figure's 90th percentile comes
//! from the seconds spent at each of its values, rounded to the figure's quantum. The energy counter's growth counts
//! inside one grant across any gap: the counter itself spans it.
//!
//! Only use counts (`Reading::used`): a grant's figures start with its first sample that shows the job using the
//! card; samples that show no use are held back and count only once use resumes within `IDLE_KEPT`, so a longer idle
//! stretch, and the idle at a grant's end, leave every figure.
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::OnceLock;

use serde::{Deserialize, Deserializer, Serialize};

use crate::gpu::Figures;
use crate::protocol::{Energy, Figure, JobTelemetry};

const MIB: f64 = (1u64 << 20) as f64;

/// The longest stretch without use, from one sample that shows use to the next, that still counts.
const IDLE_KEPT: u64 = 1_000_000_000;

/// The value step a figure's percentile is exact to.
trait Step {
    const STEP: f64;
}

#[derive(Clone, Default)]
struct Watt;
#[derive(Clone, Default)]
struct Percent;
#[derive(Clone, Default)]
struct Celsius;
#[derive(Clone, Default)]
struct Mhz;
/// Device memory, in MiB.
#[derive(Clone, Default)]
struct VramMib;

impl Step for Watt {
    const STEP: f64 = 1.0;
}
impl Step for Percent {
    const STEP: f64 = 1.0;
}
impl Step for Celsius {
    const STEP: f64 = 1.0;
}
impl Step for Mhz {
    const STEP: f64 = 1.0;
}
impl Step for VramMib {
    const STEP: f64 = 16.0;
}

/// One sample as one job holding a grant sees it.
pub struct Reading<'a> {
    pub card: &'a Figures,
    /// The device memory its processes hold; unknown where the driver does not report a process's.
    pub vram: Option<u64>,
    /// Its processes' utilisation shares, summed.
    pub sm: u32,
    pub memory: u32,
    /// Whether a process other than its own computes.
    pub shared: bool,
}

impl Reading<'_> {
    /// Whether the sample shows the job using the card: the card computes (or does not say), and the job's own
    /// processes do or no other process does. A use the driver attributes to no process counts as the job's, the
    /// best a shared card allows. The card's figure decides first: a process's last utilisation sample stays
    /// recent for a while after it stops.
    pub(crate) fn used(&self) -> bool {
        self.card.utilization.is_none_or(|utilization| utilization > 0) && (self.sm > 0 || !self.shared)
    }
}

fn seconds(ns: u64) -> f64 {
    ns as f64 / 1_000_000_000.0
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(bound = "")]
struct Weighted<S: Step> {
    seconds: f64,
    integral: f64,
    peak: Option<f64>,
    /// Seconds spent at each value, in steps of `S`.
    #[serde(default, deserialize_with = "steps")]
    spent: BTreeMap<i64, f32>,
    #[serde(skip)]
    step: PhantomData<S>,
}

/// A step of a figure, as a map key: JSON writes it as a string, and a record read through its flattened sums
/// (`Record::totals`) hands it over as one, so it reads back from a string as well as from a number.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct StepKey(i64);

impl<'de> Deserialize<'de> for StepKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<StepKey, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = StepKey;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a step, as an integer or its decimal text")
            }
            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<StepKey, E> {
                Ok(StepKey(value))
            }
            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<StepKey, E> {
                i64::try_from(value).map(StepKey).map_err(E::custom)
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<StepKey, E> {
                value.parse().map(StepKey).map_err(E::custom)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

fn steps<'de, D: Deserializer<'de>>(deserializer: D) -> Result<BTreeMap<i64, f32>, D::Error> {
    let keyed = BTreeMap::<StepKey, f32>::deserialize(deserializer)?;
    Ok(keyed.into_iter().map(|(StepKey(step), seconds)| (step, seconds)).collect())
}

impl<S: Step> Weighted<S> {
    fn observe(&mut self, value: Option<f64>, interval: Option<f64>) {
        let Some(value) = value else { return };
        self.peak = Some(self.peak.map_or(value, |peak| peak.max(value)));
        if let Some(seconds) = interval {
            self.seconds += seconds;
            self.integral += value * seconds;
            *self.spent.entry((value / S::STEP).round() as i64).or_default() += seconds as f32;
        }
    }

    /// The least value at which at least `share` of the weighted time was spent at it or below.
    fn percentile(&self, share: f64) -> Option<f64> {
        let total: f64 = self.spent.values().map(|&seconds| f64::from(seconds)).sum();
        let mut below = 0.0;
        self.spent
            .iter()
            .find(|(_, &seconds)| {
                below += f64::from(seconds);
                below >= share * total
            })
            .map(|(&step, _)| step as f64 * S::STEP)
    }

    fn figure(&self) -> Option<Figure> {
        self.peak.map(|peak| Figure {
            mean: (self.seconds > 0.0).then(|| self.integral / self.seconds),
            p10: self.percentile(0.1),
            median: self.percentile(0.5),
            p90: self.percentile(0.9),
            p99: self.percentile(0.99),
            peak,
        })
    }

    fn merge(&mut self, other: Weighted<S>) {
        self.seconds += other.seconds;
        self.integral += other.integral;
        self.peak = self.peak.into_iter().chain(other.peak).reduce(f64::max);
        for (step, seconds) in other.spent {
            *self.spent.entry(step).or_default() += seconds;
        }
    }
}

/// The energy counter's growth over the samples counted.
#[derive(Clone, Default, Serialize, Deserialize)]
struct Counter {
    joules: f64,
    seconds: f64,
}

impl Counter {
    fn energy(&self) -> Option<Energy> {
        (self.seconds > 0.0).then_some(Energy {
            joules: self.joules,
            seconds: self.seconds,
        })
    }

    fn merge(&mut self, other: Counter) {
        self.joules += other.joules;
        self.seconds += other.seconds;
    }
}

/// What counted samples add up to.
#[derive(Clone, Default, Serialize, Deserialize)]
struct Totals {
    samples: u64,
    seconds: f64,
    power: Weighted<Watt>,
    power_limit: Weighted<Watt>,
    utilization: Weighted<Percent>,
    memory_utilization: Weighted<Percent>,
    temperature: Weighted<Celsius>,
    sm_clock: Weighted<Mhz>,
    process_sm: Weighted<Percent>,
    process_memory: Weighted<Percent>,
    vram: Weighted<VramMib>,
    energy: Counter,
    throttle: BTreeMap<String, f64>,
    #[serde(default)]
    throttle_causes: BTreeMap<String, f64>,
    shared: f64,
}

impl Totals {
    /// Adds one sample: weighted by `interval` (none for a grant's first), with the energy counter's `grown`.
    fn add(&mut self, reading: &Reading, interval: Option<f64>, grown: Option<Counter>) {
        self.samples += 1;
        let card = reading.card;
        self.power.observe(card.power_draw, interval);
        self.power_limit.observe(card.power_limit, interval);
        self.utilization.observe(card.utilization.map(f64::from), interval);
        self.memory_utilization.observe(card.memory_utilization.map(f64::from), interval);
        self.temperature.observe(card.temperature.map(f64::from), interval);
        self.sm_clock.observe(card.sm_clock.map(f64::from), interval);
        self.process_sm.observe(Some(f64::from(reading.sm)), interval);
        self.process_memory.observe(Some(f64::from(reading.memory)), interval);
        self.vram.observe(reading.vram.map(|bytes| bytes as f64 / MIB), interval);
        self.energy.merge(grown.unwrap_or_default());
        let Some(interval) = interval else { return };
        self.seconds += interval;
        let reasons = card.throttle.iter().flatten();
        for reason in reasons.clone() {
            *self.throttle.entry(reason.name.to_string()).or_default() += interval;
        }
        for cause in reasons.map(|reason| reason.cause.as_str()).collect::<BTreeSet<_>>() {
            *self.throttle_causes.entry(cause.to_string()).or_default() += interval;
        }
        self.shared += if reading.shared { interval } else { 0.0 };
    }

    fn merge(&mut self, other: Totals) {
        self.samples += other.samples;
        self.seconds += other.seconds;
        self.power.merge(other.power);
        self.power_limit.merge(other.power_limit);
        self.utilization.merge(other.utilization);
        self.memory_utilization.merge(other.memory_utilization);
        self.temperature.merge(other.temperature);
        self.sm_clock.merge(other.sm_clock);
        self.process_sm.merge(other.process_sm);
        self.process_memory.merge(other.process_memory);
        self.vram.merge(other.vram);
        self.energy.merge(other.energy);
        for (reason, seconds) in other.throttle {
            *self.throttle.entry(reason).or_default() += seconds;
        }
        for (cause, seconds) in other.throttle_causes {
            *self.throttle_causes.entry(cause).or_default() += seconds;
        }
        self.shared += other.shared;
    }

    fn summary(&self) -> Option<JobTelemetry> {
        (self.samples > 0).then(|| JobTelemetry {
            seconds: self.seconds,
            samples: self.samples,
            power_watts: self.power.figure(),
            power_limit_watts: self.power_limit.figure(),
            energy: self.energy.energy(),
            gpu_utilization: self.utilization.figure(),
            memory_utilization: self.memory_utilization.figure(),
            temperature_celsius: self.temperature.figure(),
            sm_clock_mhz: self.sm_clock.figure(),
            process_sm_utilization: self.process_sm.figure(),
            process_memory_utilization: self.process_memory.figure(),
            vram_mib: self.vram.figure(),
            throttle_seconds: self.throttle.clone(),
            throttle_cause_seconds: self.throttle_causes.clone(),
            shared_seconds: self.shared,
        })
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Record {
    /// The start of the grant the last sample was in, and the sample's time.
    window: Option<u64>,
    at: Option<u64>,
    /// The energy counter's last reading in this grant: its time and millijoules.
    #[serde(default)]
    energy_at: Option<(u64, u64)>,
    /// When this grant's last sample that showed use was read; none before its first.
    #[serde(default)]
    used_at: Option<u64>,
    #[serde(flatten)]
    totals: Totals,
    /// The samples since `used_at` that showed no use, while they may still count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    idle: Option<Totals>,
    /// Cached summary computed from `totals`; invalidated whenever `totals` changes.
    #[serde(skip)]
    cached_summary: OnceLock<Option<JobTelemetry>>,
}

impl Record {
    /// Adds the sample read at `at` to the grant that began at `window`; a sample read before the grant began is
    /// not its. A sample showing use counts, with the idle samples since the last one if use resumed within
    /// `IDLE_KEPT`; one showing no use waits for that, and before the grant's first use, or past the bound, it
    /// never counts.
    pub fn observe(&mut self, window: u64, at: u64, reading: &Reading, max_gap: u64) {
        if at < window || self.at.is_some_and(|previous| self.window == Some(window) && at < previous) {
            return;
        }
        if self.window != Some(window) {
            *self = Record { window: Some(window), totals: std::mem::take(&mut self.totals), ..Record::default() };
        }
        let interval = self
            .at
            .filter(|&previous| at - previous <= max_gap)
            .map(|previous| seconds(at - previous));
        self.at = Some(at);
        let mut sample = Totals::default();
        sample.add(reading, interval, self.grown(at, reading.card.energy));
        let resumed = self.used_at.is_some_and(|used_at| at - used_at <= IDLE_KEPT);
        match reading.used() {
            true => {
                let idle = self.idle.take().filter(|_| resumed);
                self.totals.merge(idle.unwrap_or_default());
                self.totals.merge(sample);
                self.used_at = Some(at);
                self.cached_summary = OnceLock::new();
            }
            false if resumed => self.idle.get_or_insert_default().merge(sample),
            false => self.idle = None,
        }
    }

    /// The energy counter's growth since its last reading in this grant; a reading below the last (a driver
    /// reload) restarts the count from it.
    fn grown(&mut self, at: u64, millijoules: Option<u64>) -> Option<Counter> {
        let millijoules = millijoules?;
        let before = self.energy_at.replace((at, millijoules));
        let (then, before) = before.filter(|&(_, before)| millijoules >= before)?;
        Some(Counter { joules: (millijoules - before) as f64 / 1000.0, seconds: seconds(at - then) })
    }

    /// No sample counted yet.
    pub fn is_empty(&self) -> bool {
        self.totals.samples == 0
    }

    /// The figures so far; none before the first counted sample.
    pub fn summary(&self) -> Option<JobTelemetry> {
        self.cached_summary
            .get_or_init(|| self.totals.summary())
            .clone()
    }
}

/// A job's telemetry: recorded while the job may still hold a grant, then only its figures, so the finished
/// history keeps no distributions.
#[derive(Clone)]
pub enum Telemetry {
    Recording(Record),
    Sealed(Option<JobTelemetry>),
}

impl Default for Telemetry {
    fn default() -> Telemetry {
        Telemetry::Recording(Record::default())
    }
}

impl Telemetry {
    /// As `Record::observe`; a sealed job holds no grant.
    pub fn observe(&mut self, window: u64, at: u64, reading: &Reading, max_gap: u64) {
        if let Telemetry::Recording(record) = self {
            record.observe(window, at, reading, max_gap);
        }
    }

    pub fn summary(&self) -> Option<JobTelemetry> {
        match self {
            Telemetry::Recording(record) => record.summary(),
            Telemetry::Sealed(summary) => summary.clone(),
        }
    }

    /// The job never holds a grant again: only its figures are kept.
    pub fn seal(&mut self) {
        if let Telemetry::Recording(record) = self {
            *self = Telemetry::Sealed(record.summary());
        }
    }

    /// The record while it can still grow.
    pub fn recording(&self) -> Option<&Record> {
        match self {
            Telemetry::Recording(record) => Some(record),
            Telemetry::Sealed(_) => None,
        }
    }

    /// Peak observed NVML VRAM in bytes across active and buffered samples so far.
    pub fn vram_peak_bytes(&self) -> Option<u64> {
        let peak_mib = match self {
            Telemetry::Recording(record) => match (
                record.totals.vram.peak,
                record.idle.as_ref().and_then(|idle| idle.vram.peak),
            ) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
            Telemetry::Sealed(summary) => summary
                .as_ref()
                .and_then(|s| s.vram_mib.as_ref())
                .map(|v| v.peak),
        }?;
        if !peak_mib.is_finite() || peak_mib <= 0.0 {
            return None;
        }
        Some((peak_mib * MIB).ceil() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::ThrottleReason;
    use crate::protocol::ThrottleCause;
    const S: u64 = 1_000_000_000;
    const GAP: u64 = 3 * S;
    const IDLE: ThrottleReason = ThrottleReason { name: "gpu_idle", cause: ThrottleCause::Idle };
    const POWER_CAP: ThrottleReason = ThrottleReason { name: "sw_power_cap", cause: ThrottleCause::Power };

    fn card(power: f64, energy: u64, throttle: Vec<ThrottleReason>) -> Figures {
        Figures {
            power_draw: Some(power),
            power_limit: Some(575.0),
            temperature: Some(70),
            utilization: Some(90),
            memory_utilization: Some(40),
            sm_clock: Some(2_700),
            throttle: Some(throttle),
            energy: Some(energy),
        }
    }

    fn reading(card: &Figures, sm: u32, shared: bool) -> Reading<'_> {
        Reading {
            card,
            vram: Some(2 << 30),
            sm,
            memory: sm / 2,
            shared,
        }
    }

    #[test]
    fn each_sample_weighs_the_interval_before_it_and_the_first_counts_only_its_peak() {
        let mut record = Record::default();
        let (idle, busy) = (card(100.0, 1_000, vec![IDLE]), card(500.0, 1_500, vec![POWER_CAP]));
        record.observe(S, S, &reading(&idle, 0, false), GAP);
        record.observe(S, 2 * S, &reading(&busy, 80, false), GAP);
        record.observe(S, 5 * S, &reading(&idle, 20, true), GAP);
        let summary = record.summary().unwrap();
        assert_eq!((summary.samples, summary.seconds), (3, 4.0));
        assert_eq!(
            summary.power_watts,
            Some(Figure {
                mean: Some((500.0 + 3.0 * 100.0) / 4.0),
                p10: Some(100.0),
                median: Some(100.0),
                p90: Some(500.0),
                p99: Some(500.0),
                peak: 500.0,
            })
        );
        assert_eq!(
            summary.process_sm_utilization,
            Some(Figure {
                mean: Some((80.0 + 3.0 * 20.0) / 4.0),
                p10: Some(20.0),
                median: Some(20.0),
                p90: Some(80.0),
                p99: Some(80.0),
                peak: 80.0,
            })
        );
        assert_eq!(
            summary.vram_mib,
            Some(Figure {
                mean: Some(2048.0),
                p10: Some(2048.0),
                median: Some(2048.0),
                p90: Some(2048.0),
                p99: Some(2048.0),
                peak: 2048.0,
            })
        );
        assert_eq!(summary.throttle_seconds, BTreeMap::from([("gpu_idle".into(), 3.0), ("sw_power_cap".into(), 1.0)]));
        assert_eq!(summary.throttle_cause_seconds, BTreeMap::from([("idle".into(), 3.0), ("power".into(), 1.0)]));
        assert_eq!(summary.shared_seconds, 3.0);
        assert_eq!(
            summary.energy,
            Some(Energy { joules: 0.5, seconds: 1.0 }),
            "a reading below the last restarts the count from it"
        );
    }

    #[test]
    fn a_gap_beyond_the_bound_weighs_nothing_and_a_new_grant_starts_its_own_intervals() {
        let mut record = Record::default();
        let figures = |energy| card(400.0, energy, Vec::new());
        record.observe(S, S, &reading(&figures(10_000), 50, false), GAP);
        record.observe(S, 2 * S, &reading(&figures(10_400), 50, false), GAP);
        record.observe(S, 10 * S, &reading(&figures(13_600), 50, false), GAP);
        record.observe(20 * S, 21 * S, &reading(&figures(20_000), 50, false), GAP);
        record.observe(20 * S, 22 * S, &reading(&figures(20_400), 50, false), GAP);
        let summary = record.summary().unwrap();
        assert_eq!((summary.samples, summary.seconds), (5, 2.0));
        assert_eq!(summary.energy, Some(Energy { joules: 4.0, seconds: 10.0 }), "the counter spans the gap, not the break between grants");
    }

    #[test]
    fn a_sample_from_before_the_grant_or_out_of_order_is_not_its_and_unsupported_figures_stay_absent() {
        let mut record = Record::default();
        assert!(record.summary().is_none());
        let figures = Figures { power_draw: Some(300.0), ..Figures::default() };
        record.observe(5 * S, 4 * S, &reading(&figures, 10, false), GAP);
        assert!(record.summary().is_none());
        record.observe(5 * S, 6 * S, &reading(&figures, 10, false), GAP);
        record.observe(5 * S, 5 * S + 1, &reading(&figures, 99, false), GAP);
        let summary = record.summary().unwrap();
        assert_eq!(summary.samples, 1);
        assert_eq!(
            summary.power_watts,
            Some(Figure {
                mean: None,
                p10: None,
                median: None,
                p90: None,
                p99: None,
                peak: 300.0,
            })
        );
        assert_eq!((summary.sm_clock_mhz, summary.energy, summary.gpu_utilization), (None, None, None));
        assert!(summary.throttle_seconds.is_empty());
    }

    #[test]
    fn the_ninetieth_percentile_weighs_time_not_samples() {
        let mut record = Record::default();
        let watts = |power| card(power, 0, Vec::new());
        record.observe(S, S, &reading(&watts(100.0), 0, false), u64::MAX);
        record.observe(S, S + 9 * S + S / 2, &reading(&watts(100.0), 0, false), u64::MAX);
        for step in 1..=5 {
            record.observe(S, 10 * S + S / 2 + step * S / 10, &reading(&watts(500.4), 0, false), u64::MAX);
        }
        let power = record.summary().unwrap().power_watts.unwrap();
        assert_eq!((power.p90, power.peak), (Some(100.0), 500.4), "9.5 s at 100 W, five samples over 0.5 s at 500 W");
        let mut steps = Record::default();
        steps.observe(0, 0, &reading(&watts(0.0), 0, false), GAP);
        for watt in 1..=10 {
            steps.observe(0, watt * S, &reading(&watts(watt as f64), 0, false), GAP);
        }
        assert_eq!(steps.summary().unwrap().power_watts.unwrap().p90, Some(9.0), "the least value 9 s of 10 reach");
    }

    #[test]
    fn a_cause_counts_once_for_all_its_reasons_at_once() {
        let mut record = Record::default();
        let heat = |name| ThrottleReason { name, cause: ThrottleCause::Heat };
        let hot = card(
            450.0,
            0,
            vec![
                ThrottleReason { name: "hw_slowdown", cause: ThrottleCause::Hardware },
                heat("sw_thermal_slowdown"),
                heat("hw_thermal_slowdown"),
            ],
        );
        record.observe(S, S, &reading(&hot, 90, false), GAP);
        record.observe(S, 3 * S, &reading(&hot, 90, false), GAP);
        let summary = record.summary().unwrap();
        assert_eq!(summary.throttle_cause_seconds, BTreeMap::from([("hardware".into(), 2.0), ("heat".into(), 2.0)]));
        assert_eq!(summary.throttle_seconds.values().sum::<f64>(), 6.0, "each reason its own seconds");
    }

    /// A card that computes nothing.
    fn unused(power: f64, energy: u64) -> Figures {
        Figures { utilization: Some(0), ..card(power, energy, vec![IDLE]) }
    }

    /// Q-U1: a grant counts from its first sample showing use; an idle stretch of at most a second between uses
    /// counts, a longer one leaves every figure and the energy, and so does the idle at the end.
    #[test]
    fn only_the_time_the_job_uses_the_card_counts() {
        let mut record = Record::default();
        let busy = |energy| card(500.0, energy, vec![POWER_CAP]);
        record.observe(S, S, &reading(&unused(30.0, 0), 0, false), GAP);
        record.observe(S, 2 * S, &reading(&unused(30.0, 100), 0, false), GAP);
        assert!(record.summary().is_none(), "(a) nothing before the first use");
        record.observe(S, 3 * S, &reading(&busy(1_100), 80, false), GAP);
        record.observe(S, 3 * S + S / 2, &reading(&unused(30.0, 1_200), 0, false), GAP);
        record.observe(S, 4 * S, &reading(&busy(1_700), 80, false), GAP);
        let short = record.summary().unwrap();
        assert_eq!((short.samples, short.seconds), (3, 2.0), "(b) a half-second gap counts: {short:?}");
        for step in 1..=4 {
            record.observe(S, 4 * S + step * S / 2, &reading(&unused(30.0, 1_700 + step * 1_000), 0, false), GAP);
        }
        assert_eq!(record.summary().unwrap().samples, 3, "(c) idle samples wait");
        record.observe(S, 6 * S + S / 2, &reading(&busy(5_800), 80, false), GAP);
        let long = record.summary().unwrap();
        assert_eq!((long.samples, long.seconds), (4, 2.5), "(d) the two-second stretch left: {long:?}");
        let energy = long.energy.unwrap();
        assert!((energy.joules - 1.7).abs() < 1e-9 && energy.seconds == 2.5, "(d) and its energy: {energy:?}");
        record.observe(S, 7 * S, &reading(&unused(30.0, 5_900), 0, false), GAP);
        let ended = record.summary().unwrap();
        assert_eq!(ended.samples, 4, "(e) the idle at the end never counts");
        assert_eq!(ended.power_watts.unwrap().peak, 500.0);
        assert_eq!(ended.throttle_cause_seconds, BTreeMap::from([("idle".into(), 0.5), ("power".into(), 2.0)]));
    }

    /// Q-U2: use needs a computing card (or one that does not say), and is the job's when its own processes
    /// compute or no other process does.
    #[test]
    fn use_is_the_jobs_own_or_one_no_other_process_claims() {
        let (busy, idle) = (card(400.0, 0, Vec::new()), unused(30.0, 0));
        let silent = Figures { utilization: None, ..idle.clone() };
        assert!(reading(&busy, 0, false).used(), "(a) the card computes and no other process does");
        assert!(!reading(&busy, 0, true).used(), "(b) another process computes");
        assert!(reading(&busy, 30, true).used(), "(c) its own processes compute beside another's");
        assert!(!reading(&idle, 0, false).used(), "(d) an idle card");
        assert!(!reading(&idle, 30, false).used(), "(e) a process's stale sample over an idle card");
        assert!(reading(&silent, 0, false).used() && !reading(&silent, 0, true).used(), "(f) a card that does not say");
        assert!(reading(&silent, 30, true).used(), "(f)");
    }

    /// Q-U3: a new grant drops the idle held from the last and starts at its own first use.
    #[test]
    fn a_new_grant_drops_the_last_grants_trailing_idle() {
        let mut record = Record::default();
        let busy = card(400.0, 0, Vec::new());
        record.observe(S, S, &reading(&busy, 50, false), GAP);
        record.observe(S, S + S / 2, &reading(&unused(30.0, 0), 0, false), GAP);
        record.observe(2 * S, 2 * S + S / 4, &reading(&unused(30.0, 0), 0, false), GAP);
        record.observe(2 * S, 2 * S + S / 2, &reading(&busy, 50, false), GAP);
        let summary = record.summary().unwrap();
        assert_eq!((summary.samples, summary.seconds), (2, 0.25), "{summary:?}");
        assert_eq!(summary.power_watts.unwrap().peak, 400.0);
    }

    /// Q-U4: a record the state saved reads back the same, its sums flattened as every earlier gpu-switch saved
    /// them, the idle it holds back included.
    #[test]
    fn a_saved_record_reads_back_whole() {
        let mut record = Record::default();
        record.observe(S, S, &reading(&card(500.0, 1_000, vec![POWER_CAP]), 80, false), GAP);
        record.observe(S, 2 * S, &reading(&card(580.0, 1_500, vec![POWER_CAP]), 80, false), GAP);
        record.observe(S, 2 * S + S / 2, &reading(&unused(30.0, 1_600), 0, false), GAP);
        let saved = serde_json::to_value(&record).unwrap();
        assert!(saved["power"]["spent"].is_object() && saved.get("totals").is_none(), "(a) the earlier shape: {saved}");
        let read: Record = serde_json::from_value(saved.clone()).unwrap();
        assert_eq!(serde_json::to_value(&read).unwrap(), saved, "(b) read back whole");
        let mut resumed = read.clone();
        resumed.observe(S, 3 * S, &reading(&card(580.0, 1_700, vec![POWER_CAP]), 80, false), GAP);
        assert_eq!(resumed.summary().unwrap().samples, 4, "(c) the idle it held back counts once use resumes");
    }

    #[test]
    fn a_sealed_telemetry_keeps_its_figures_and_neither_grows_nor_is_saved() {
        let mut telemetry = Telemetry::default();
        let figures = card(300.0, 0, Vec::new());
        telemetry.observe(S, S, &reading(&figures, 40, false), GAP);
        telemetry.observe(S, 2 * S, &reading(&figures, 40, false), GAP);
        let before = telemetry.summary();
        assert!(telemetry.recording().is_some());
        telemetry.seal();
        telemetry.observe(S, 3 * S, &reading(&figures, 99, false), GAP);
        assert_eq!(telemetry.summary(), before);
        assert!(telemetry.recording().is_none());
        let mut empty = Telemetry::default();
        empty.seal();
        assert_eq!(empty.summary(), None);
    }

    #[test]
    fn cached_record_summary_matches_and_invalidates_on_new_observations() {
        let mut record = Record::default();
        assert_eq!(record.summary(), None);
        let first = card(300.0, 1_000, vec![IDLE]);
        let second = card(500.0, 2_000, vec![POWER_CAP]);
        record.observe(S, S, &reading(&first, 50, false), GAP);
        let s1 = record.summary().unwrap();
        assert_eq!(s1.samples, 1);
        // Second call hits the cache and returns the identical summary.
        assert_eq!(record.summary().unwrap(), s1);
        record.observe(S, 2 * S, &reading(&second, 95, false), GAP);
        let s2 = record.summary().unwrap();
        assert_eq!(s2.samples, 2);
        assert_eq!(s2.power_watts.unwrap().peak, 500.0);
        assert_eq!(record.summary().unwrap(), s2);
    }
}
