//! Per-grant sampled compute policy. Unknown samples never prove idleness.
use super::config::SwitchConfig;
use crate::protocol::Rule;
use serde::{Deserialize, Serialize};

const SECOND: u64 = 1_000_000_000;

/// What the GPU usage contract tolerates: one set of limits for every grant, whatever watchdog policy its
/// client still declares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Seconds a running grant may hold no VRAM allocation.
    pub vram: f64,
    first_compute: u64,
    idle: f64,
    sustained_idle: f64,
}

impl Thresholds {
    pub fn of(config: &SwitchConfig) -> Self {
        Self {
            vram: config.startup_idle_secs,
            first_compute: 3 * SECOND,
            idle: 30.0,
            sustained_idle: config.idle_secs,
        }
    }
    /// Seconds within which a running grant must first compute.
    pub fn first_compute_secs(&self) -> u64 {
        self.first_compute / SECOND
    }
    /// The broken rule, as the grant's holder reads it.
    pub fn describe(&self, rule: Rule) -> String {
        match rule {
            Rule::NoVram => format!("no GPU VRAM allocation within {} s of the grant", self.vram),
            Rule::NoInitialCompute => {
                format!("no GPU compute in the first {} s of the grant", self.first_compute / SECOND)
            }
            Rule::LowComputeDuty => "the GPU was idle for at least half of the grant".into(),
            Rule::IdleCompute30 => format!("no GPU compute for more than {} s", self.idle),
            Rule::IdleCompute90 => {
                format!("no GPU compute for more than {} s", self.sustained_idle)
            }
            Rule::VramRetentionExpired => "VRAM retained past its declared deadline".into(),
        }
    }
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct ComputeWatchdog {
    previous: Option<(u64, bool)>,
    busy_since: Option<u64>,
    idle_since: Option<u64>,
    ever_busy: bool,
    sustained: bool,
    measured: u64,
    idle: u64,
    /// The span the duty rule covers has ended and was judged.
    #[serde(default)]
    duty_judged: bool,
    /// Nanoseconds before first observed compute during which a co-resident process saturated the GPU.
    #[serde(default)]
    contended_ns: u64,
    /// Timestamp of the last contended sample, for integrating contiguous startup contention.
    #[serde(default)]
    last_contended_at: Option<u64>,
}

impl ComputeWatchdog {
    pub(super) fn pause_for_gate(&mut self) {
        self.previous = None;
        self.last_contended_at = None;
        self.idle_since = None;
        self.busy_since = None;
    }

    /// Old checkpoints cannot prove historic duty or a continuous-compute streak.
    /// Preserve their old 90-second idle policy until the next grant.
    pub fn legacy() -> Self {
        Self {
            ever_busy: true,
            sustained: true,
            ..Self::default()
        }
    }

    /// `working`: the grant still does its own work, false once the queue ordered it to end or its holder reported
    /// a failure.
    pub fn observe(
        &mut self,
        at: u64,
        granted: u64,
        activity: Option<bool>,
        working: bool,
        max_gap: u64,
        limits: &Thresholds,
    ) -> Vec<Rule> {
        self.observe_with_contention(at, granted, activity, false, working, max_gap, limits)
    }

    /// Like [`ComputeWatchdog::observe`], additionally accepting `contended`: true when this job showed
    /// no per-PID SM activity while another process was actively computing and saturating card SM.
    /// Contended samples cannot prove idleness, do not accrue duty `measured`/`idle` or idle streaks,
    /// and pause the 3 s `NoInitialCompute` startup clock.
    pub fn observe_with_contention(
        &mut self,
        at: u64,
        granted: u64,
        activity: Option<bool>,
        contended: bool,
        working: bool,
        max_gap: u64,
        limits: &Thresholds,
    ) -> Vec<Rule> {
        let mut broken = Vec::new();
        if !working {
            // Its shutdown is not its work: no later sample counts for the duty rule.
            broken.extend(self.end_span());
        }
        if contended {
            if !self.ever_busy {
                let prev = match (self.last_contended_at, self.previous.map(|(t, _)| t)) {
                    (Some(c), _) => Some(c),
                    (None, Some(u)) => Some(u),
                    (None, None) => Some(granted),
                };
                if let Some(prev) = prev.filter(|&p| at >= p && at - p <= max_gap) {
                    self.contended_ns = self.contended_ns.saturating_add(at - prev);
                }
                self.last_contended_at = Some(at);
            }
            self.previous = None;
            self.busy_since = None;
            self.idle_since = None;
            return broken;
        }
        self.last_contended_at = None;
        let Some(busy) = activity else {
            self.previous = None;
            self.busy_since = None;
            self.idle_since = None;
            return broken;
        };
        let started = at.saturating_sub(granted).saturating_sub(self.contended_ns);
        // Compute first seen after the deadline breaks the rule too; the grant goes on and is judged further.
        if !self.ever_busy
            && (started > limits.first_compute || !busy && started >= limits.first_compute)
        {
            broken.push(Rule::NoInitialCompute);
        }
        let previous = self.previous.replace((at, busy));
        let connected = previous.is_some_and(|(prev, _)| at >= prev && at - prev <= max_gap);
        if !connected {
            self.busy_since = None;
            self.idle_since = None;
        }
        if let Some((prev, was_busy)) = previous.filter(|_| connected) {
            let warm = granted.saturating_add(6 * SECOND);
            let duration = at.saturating_sub(prev.max(warm));
            // Integrate the previous valid observation across its bounded interval.
            // Dropping transitions would let alternating busy/idle evade the ratio.
            self.measured += duration;
            if !was_busy {
                self.idle += duration;
            }
        }
        if busy {
            self.ever_busy = true;
            self.idle_since = None;
            let since = *self.busy_since.get_or_insert(at);
            if at.saturating_sub(since) > 90 * SECOND {
                // Sustained compute ends the span the duty rule covers.
                broken.extend(self.end_span());
                self.sustained = true;
            }
        } else {
            self.busy_since = None;
            let since = *self.idle_since.get_or_insert(at);
            let limit = if self.sustained {
                limits.sustained_idle
            } else {
                limits.idle
            };
            if at.saturating_sub(since) as f64 > limit * SECOND as f64 {
                broken.push(if self.sustained {
                    Rule::IdleCompute90
                } else {
                    Rule::IdleCompute30
                });
            }
        }
        broken
    }

    /// Ends the span the duty rule covers and judges it over everything measured, once: the span ends when the
    /// grant stops working or first computes for 90 s without a pause, whichever comes first. Part of the span
    /// proves nothing about the duty of the whole, so the rule is never judged before the span ends.
    pub fn end_span(&mut self) -> Option<Rule> {
        let open = !self.sustained && !self.duty_judged;
        self.duty_judged = true;
        (open && self.measured > 0 && self.idle as u128 * 2 >= self.measured as u128)
            .then_some(Rule::LowComputeDuty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn limits() -> Thresholds {
        Thresholds::of(&serde_json::from_str::<SwitchConfig>(r#"{"listen":[]}"#).unwrap())
    }
    fn observed(
        w: &mut ComputeWatchdog,
        second: u64,
        busy: Option<bool>,
        working: bool,
    ) -> Vec<Rule> {
        w.observe(second * SECOND, 0, busy, working, 2 * SECOND, &limits())
    }
    fn sample(w: &mut ComputeWatchdog, second: u64, busy: Option<bool>) -> Vec<Rule> {
        observed(w, second, busy, true)
    }
    /// A sample once the queue ordered the grant to end.
    fn after_end_order(w: &mut ComputeWatchdog, second: u64, busy: Option<bool>) -> Vec<Rule> {
        observed(w, second, busy, false)
    }
    /// The duty verdict if the span ended now.
    fn verdict_now(w: &ComputeWatchdog) -> Option<Rule> {
        w.clone().end_span()
    }
    #[test]
    fn legacy_grants_do_not_acquire_retroactive_startup_or_ratio_failures() {
        let mut w = ComputeWatchdog::legacy();
        for t in 500..=590 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(
            sample(&mut w, 591, Some(false)),
            [Rule::IdleCompute90]
        );
        assert_eq!(w.end_span(), None);
    }

    #[test]
    fn initial_deadline_is_three_seconds() {
        let mut w = ComputeWatchdog::default();
        for t in 0..3 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(
            sample(&mut w, 3, Some(false)),
            [Rule::NoInitialCompute]
        );
    }
    #[test]
    fn late_first_compute_cannot_erase_the_startup_violation() {
        let mut w = ComputeWatchdog::default();
        assert_eq!(sample(&mut w, 0, Some(false)), []);
        assert_eq!(
            sample(&mut w, 4, Some(true)),
            [Rule::NoInitialCompute]
        );
    }

    #[test]
    fn ratio_excludes_first_six_seconds_and_triggers_at_half() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=8 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        for t in 9..=11 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(verdict_now(&w), None);
        assert_eq!(sample(&mut w, 12, Some(false)), []);
        assert_eq!(verdict_now(&w), Some(Rule::LowComputeDuty));
    }
    #[test]
    fn alternating_activity_cannot_evade_the_half_idle_rule() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=6 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        assert_eq!(sample(&mut w, 7, Some(false)), []);
        assert_eq!(verdict_now(&w), None);
        assert_eq!(sample(&mut w, 8, Some(true)), []);
        assert_eq!(verdict_now(&w), Some(Rule::LowComputeDuty));
    }
    #[test]
    fn an_idle_sample_at_the_end_of_the_warm_up_is_not_the_grants_duty() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=4 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        for t in 5..=6 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        for t in 7..=40 {
            assert_eq!(sample(&mut w, t, Some(true)), [], "second {t}");
        }
        assert_eq!(verdict_now(&w), None);
    }
    #[test]
    fn sustained_compute_ends_the_phase_the_duty_rule_judges() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=6 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        // Idle 29 of every 30 seconds keeps within the 30-second idle rule.
        for block in 0..4 {
            let start = 7 + 30 * block;
            for t in start..start + 29 {
                assert_eq!(sample(&mut w, t, Some(false)), [], "second {t}");
            }
            assert_eq!(sample(&mut w, start + 29, Some(true)), []);
        }
        for t in 127..217 {
            assert_eq!(sample(&mut w, t, Some(true)), [], "second {t}");
        }
        assert_eq!(sample(&mut w, 217, Some(true)), [Rule::LowComputeDuty]);
        assert_eq!(sample(&mut w, 218, Some(true)), []);
        assert_eq!(verdict_now(&w), None);
    }
    #[test]
    fn the_duty_span_is_judged_once() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=6 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        for t in 7..=9 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(w.end_span(), Some(Rule::LowComputeDuty));
        assert_eq!(w.end_span(), None);
        // A restart keeps the span ended.
        let mut w: ComputeWatchdog =
            serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
        for t in 10..=20 {
            assert_eq!(sample(&mut w, t, Some(false)), [], "second {t}");
        }
        assert_eq!(w.end_span(), None);
    }
    #[test]
    fn an_order_to_end_ends_the_duty_span_before_later_samples_count() {
        let dozed = || {
            let mut w = ComputeWatchdog::default();
            for t in 0..=2 {
                assert_eq!(sample(&mut w, t, Some(true)), []);
            }
            for t in 3..=8 {
                assert_eq!(sample(&mut w, t, Some(false)), []);
            }
            w
        };
        let mut w = dozed();
        assert_eq!(
            after_end_order(&mut w, 9, Some(true)),
            [Rule::LowComputeDuty]
        );
        for t in 10..=30 {
            assert_eq!(after_end_order(&mut w, t, Some(true)), [], "second {t}");
        }
        assert_eq!(w.end_span(), None);
        // An unknown sample at the order does not defer it.
        let mut w = dozed();
        assert_eq!(after_end_order(&mut w, 9, None), [Rule::LowComputeDuty]);
    }
    #[test]
    fn a_state_saved_before_the_duty_span_flag_keeps_its_span_open() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=6 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        for t in 7..=9 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        let mut saved = serde_json::to_value(&w).unwrap();
        saved
            .as_object_mut()
            .unwrap()
            .remove("duty_judged")
            .unwrap();
        let mut w: ComputeWatchdog = serde_json::from_value(saved).unwrap();
        assert_eq!(w.end_span(), Some(Rule::LowComputeDuty));
    }

    #[test]
    fn short_compute_gets_thirty_second_idle_limit() {
        let mut w = ComputeWatchdog::default();
        // Build a busy history large enough to avoid the separate ratio rule.
        for t in 0..=80 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        for t in 81..=111 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(
            sample(&mut w, 112, Some(false)),
            [Rule::IdleCompute30]
        );
    }
    #[test]
    fn sustained_compute_earns_only_ninety_second_idle_rule() {
        let mut w = ComputeWatchdog::default();
        for t in 0..=91 {
            assert_eq!(sample(&mut w, t, Some(true)), []);
        }
        // Restart retains the allowance and accumulated evidence.
        let mut w: ComputeWatchdog =
            serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
        for t in 92..=182 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(
            sample(&mut w, 183, Some(false)),
            [Rule::IdleCompute90]
        );
    }
    #[test]
    fn unknown_and_missing_samples_neither_prove_idle_nor_continuity() {
        let mut w = ComputeWatchdog::default();
        assert_eq!(sample(&mut w, 0, Some(true)), []);
        assert_eq!(sample(&mut w, 90, Some(true)), []);
        assert!(!w.sustained);
        assert_eq!(sample(&mut w, 91, None), []);
        assert_eq!(sample(&mut w, 200, Some(false)), []);
    }
    #[test]
    fn a_missed_first_compute_leaves_the_later_rules_in_force() {
        let mut w = ComputeWatchdog::default();
        for t in 0..3 {
            assert_eq!(sample(&mut w, t, Some(false)), []);
        }
        assert_eq!(sample(&mut w, 3, Some(false)), [Rule::NoInitialCompute]);
        assert_eq!(sample(&mut w, 4, Some(true)), [Rule::NoInitialCompute]);
        for t in 5..=20 {
            assert_eq!(sample(&mut w, t, Some(true)), [], "second {t}");
        }
        for t in 21..=35 {
            assert_eq!(sample(&mut w, t, Some(false)), [], "second {t}");
        }
        assert_eq!(verdict_now(&w), None);
        assert_eq!(sample(&mut w, 36, Some(false)), []);
        assert_eq!(verdict_now(&w), Some(Rule::LowComputeDuty));
    }
    #[test]
    fn each_broken_rule_reads_with_the_service_limits() {
        let limits = limits();
        assert_eq!(
            limits.describe(Rule::NoVram),
            "no GPU VRAM allocation within 1 s of the grant"
        );
        assert_eq!(
            limits.describe(Rule::NoInitialCompute),
            "no GPU compute in the first 3 s of the grant"
        );
        assert_eq!(
            limits.describe(Rule::LowComputeDuty),
            "the GPU was idle for at least half of the grant"
        );
        assert_eq!(
            limits.describe(Rule::IdleCompute30),
            "no GPU compute for more than 30 s"
        );
    }

    #[test]
    fn contended_samples_pause_startup_clock_and_suppress_duty_and_idle_violations() {
        let mut w = ComputeWatchdog::default();
        let limits = limits();
        // Contended from grant t=0..5s: must pause the 3s startup clock.
        for t in 0..=5 {
            assert_eq!(
                w.observe_with_contention(t * SECOND, 0, Some(false), true, true, 2 * SECOND, &limits),
                [],
                "contended startup second {t}"
            );
        }
        // First compute at t=6s -> effective uncontended startup is 1s <= 3s -> no NoInitialCompute.
        assert_eq!(
            w.observe_with_contention(6 * SECOND, 0, Some(true), false, true, 2 * SECOND, &limits),
            []
        );
        // 45s contended wait interspersed with brief compute bursts: no IdleCompute30 and no LowComputeDuty.
        for t in 7..=52 {
            assert_eq!(
                w.observe_with_contention(t * SECOND, 0, Some(false), true, true, 2 * SECOND, &limits),
                [],
                "contended run second {t}"
            );
        }
        assert_eq!(
            w.observe_with_contention(53 * SECOND, 0, Some(true), false, true, 2 * SECOND, &limits),
            []
        );
        assert_eq!(w.end_span(), None);

        // Contended startup followed by 3s of uncontended idle STILL trips NoInitialCompute.
        let mut w2 = ComputeWatchdog::default();
        for t in 0..=5 {
            assert_eq!(
                w2.observe_with_contention(t * SECOND, 0, Some(false), true, true, 2 * SECOND, &limits),
                []
            );
        }
        assert_eq!(
            w2.observe_with_contention(6 * SECOND, 0, Some(false), false, true, 2 * SECOND, &limits),
            []
        );
        assert_eq!(
            w2.observe_with_contention(7 * SECOND, 0, Some(false), false, true, 2 * SECOND, &limits),
            []
        );
        assert_eq!(
            w2.observe_with_contention(8 * SECOND, 0, Some(false), false, true, 2 * SECOND, &limits),
            [Rule::NoInitialCompute]
        );

        // Legacy snapshots missing contended_ns / last_contended_at deserialize cleanly.
        let mut saved = serde_json::to_value(&w2).unwrap();
        saved.as_object_mut().unwrap().remove("contended_ns").unwrap();
        saved.as_object_mut().unwrap().remove("last_contended_at").unwrap();
        let _: ComputeWatchdog = serde_json::from_value(saved).unwrap();
    }
}
