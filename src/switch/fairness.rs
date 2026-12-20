//! Cooperative fairness is accounted by admitted party, not by process count.
//! Cooperative shared and exclusive work both participate in the turn/budget policy.
use super::{config::SwitchConfig, daemon::Daemon, state::State};
use crate::protocol::{JobSpec, JobState, Mode, RunnerEvent, Sig};
use std::collections::HashSet;
use std::time::Instant;

/// When a cooperative job is asked to yield: after its own turn when it asked for one, else after the configured
/// defaults. Its budget then covers the turn and the grace, so the budget never ends a granted turn early.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    /// Held this long, it yields to a waiting entry while every running job is cooperative.
    pub min_hold: f64,
    /// Held this long as the sole party, it yields to a waiting entry.
    pub turn: f64,
    /// Its weighted GPU time and grace reach this, it yields.
    pub budget: f64,
}

impl Turn {
    /// Grants the turn a new entry asks for, at most the daemon's bound, once as it enters the line: its spec keeps
    /// the granted turn. Returns the warning for a request above the bound.
    pub fn grant(spec: &mut JobSpec, config: &SwitchConfig) -> Option<String> {
        let asked = spec.turn_secs.filter(|&turn| turn > config.coop_max_turn_secs)?;
        spec.turn_secs = Some(config.coop_max_turn_secs);
        Some(format!("the turn of {asked} s is capped at gpu-switch's longest turn, {} s", config.coop_max_turn_secs))
    }

    /// The thresholds of a cooperative job whose yield grace is `grace`.
    pub fn of(spec: &JobSpec, config: &SwitchConfig, grace: f64) -> Self {
        match spec.turn_secs {
            Some(turn) => Self { min_hold: turn, turn, budget: config.shared_budget_secs.max(turn + grace) },
            None => Self {
                min_hold: config.coop_min_hold_secs,
                turn: config.shared_turn_secs,
                budget: config.shared_budget_secs,
            },
        }
    }
}

fn reason(
    mode: Mode,
    spent: f64,
    held: f64,
    idle: f64,
    others: usize,
    waiting: bool,
    budget: f64,
    turn: f64,
    idle_limit: f64,
    grace: f64,
) -> Option<&'static str> {
    if others == 0 && waiting && held >= turn {
        Some(match mode {
            Mode::Exclusive => "exclusive GPU turn ended with another job waiting",
            Mode::Shared => "shared GPU turn ended with a blocked job waiting",
        })
    } else if others == 0 && waiting && idle >= idle_limit {
        Some(match mode {
            Mode::Exclusive => "exclusive GPU idle turn ended with another job waiting",
            Mode::Shared => "shared GPU idle turn ended with a blocked job waiting",
        })
    } else if spent + grace >= budget {
        Some(match mode {
            Mode::Exclusive => "cooperative exclusive GPU budget exhausted",
            Mode::Shared => "weighted shared GPU budget exhausted",
        })
    } else {
        None
    }
}

pub fn reconcile(d: &Daemon, s: &mut State, now: Instant) {
    let parties: HashSet<_> = s.running().map(|j| j.party()).collect();
    let exclusive_waiting = s.exclusive_waiting();
    let shared_vram_waiting = s.shared_vram_waiting();
    let any_waiting = s.any_waiting();
    for side in s.sides.values_mut() {
        for job in side.jobs.values_mut() {
            if job.state != JobState::Running
                || job.is_external()
                || !job.spec.cooperative
                || job.retention.is_some()
                || job.yield_sent
                || job.kill.is_some()
            {
                continue;
            }
            let Some(admitted) = job.admitted_at else {
                continue;
            };
            let mode = job.mode();
            let waiting = match mode {
                Mode::Exclusive => any_waiting,
                Mode::Shared => exclusive_waiting || shared_vram_waiting,
            };
            let others = parties.len().saturating_sub(1);
            let previous = job.police.shared_sample_at.replace(now).unwrap_or(admitted);
            job.police.shared_spent += now.saturating_duration_since(previous).as_secs_f64()
                / 1.25_f64.powf(others as f64);
            let idle = job
                .police
                .idle_since
                .map(|at| now.saturating_duration_since(at).as_secs_f64())
                .unwrap_or(0.0);
            let grace = job
                .shutdown_grace_secs
                .unwrap_or(d.config.job_kill_grace_secs);
            let turn = Turn::of(&job.spec, &d.config, grace);
            if let Some(reason) = reason(
                mode,
                job.police.shared_spent,
                now.saturating_duration_since(admitted).as_secs_f64(),
                idle,
                others,
                waiting,
                turn.budget,
                turn.turn,
                d.config.shared_idle_yield_secs,
                grace,
            ) {
                job.yield_sent = true;
                if job.shutdown_grace_secs.is_some() {
                    job.end_reason = Some((JobState::Yielded, reason.into()));
                    super::enforcement::signal(d, job, Sig::Int);
                } else {
                    job.runner(RunnerEvent::Yield);
                }
                d.keep();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{reason, Mode, Turn};
    use crate::switch::control::tests::spec;

    fn config(max: f64) -> super::SwitchConfig {
        serde_json::from_value(serde_json::json!({"listen": [], "coop_min_hold_secs": 180, "shared_turn_secs": 300,
            "shared_budget_secs": 600, "coop_max_turn_secs": max}))
        .unwrap()
    }

    /// Q-T1: a job that names no turn keeps the configured thresholds; one that names a turn waits for it in both
    /// waiter arms, and its budget covers the turn and its grace.
    #[test]
    fn a_named_turn_sets_both_waiter_arms_and_floors_the_budget() {
        let config = config(3600.);
        let default = spec(None);
        assert_eq!(Turn::of(&default, &config, 30.), Turn { min_hold: 180., turn: 300., budget: 600. }, "(a)");
        let short = crate::protocol::JobSpec { turn_secs: Some(60.), ..spec(None) };
        assert_eq!(Turn::of(&short, &config, 30.), Turn { min_hold: 60., turn: 60., budget: 600. }, "(b) budget stays");
        let long = crate::protocol::JobSpec { turn_secs: Some(1200.), ..spec(None) };
        assert_eq!(Turn::of(&long, &config, 30.), Turn { min_hold: 1200., turn: 1200., budget: 1230. }, "(c)");
    }

    /// Q-T2: a turn is granted as asked up to the bound, capped above it with a warning naming both.
    #[test]
    fn a_turn_is_granted_up_to_the_bound_and_capped_above_it() {
        let config = config(900.);
        let mut none = spec(None);
        assert_eq!((Turn::grant(&mut none, &config), none.turn_secs), (None, None), "(a)");
        let mut within = crate::protocol::JobSpec { turn_secs: Some(900.), ..spec(None) };
        assert_eq!((Turn::grant(&mut within, &config), within.turn_secs), (None, Some(900.)), "(b) the bound itself");
        let mut above = crate::protocol::JobSpec { turn_secs: Some(1800.), ..spec(None) };
        let warning = Turn::grant(&mut above, &config);
        assert_eq!(above.turn_secs, Some(900.), "(c) capped");
        assert_eq!(warning.as_deref(), Some("the turn of 1800 s is capped at gpu-switch's longest turn, 900 s"));
    }

    #[test]
    fn sole_holder_yields_for_turn_or_idle_only_with_waiter() {
        for mode in [Mode::Shared, Mode::Exclusive] {
            assert!(reason(mode, 0., 301., 0., 0, true, 600., 300., 60., 30.).is_some());
            assert!(reason(mode, 0., 70., 61., 0, true, 600., 300., 60., 30.).is_some());
            assert!(reason(mode, 0., 301., 61., 0, false, 600., 300., 60., 30.).is_none());
            assert!(reason(mode, 0., 301., 61., 1, true, 600., 300., 60., 30.).is_none());
        }
    }

    #[test]
    fn budget_reserves_cleanup_time_without_a_waiter() {
        for mode in [Mode::Shared, Mode::Exclusive] {
            assert!(reason(mode, 569., 0., 0., 2, false, 600., 300., 60., 30.).is_none());
            assert!(reason(mode, 570., 0., 0., 2, false, 600., 300., 60., 30.).is_some());
        }
    }
}
