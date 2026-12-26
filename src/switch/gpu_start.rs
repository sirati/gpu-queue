//! GPU startup phase for exclusive and shared leases (`starting` -> `waitVRAM`/`waitEXCL` -> `running`).
//! The owner asks for absolute reservations, so a replay after lost acknowledgement is safe.
use super::{
    card,
    daemon::{self, Daemon},
    state::{monotonic_ns, Job, Side, State},
};
use crate::protocol::{JobState, Mode, Reply, Resume};
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Stage {
    Starting,
    Memory(u64),
    ExclusiveWait,
    #[serde(alias = "Exclusive")]
    Running,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Phase {
    pub reserved: u64,
    stage: Stage,
    since: u64,
    paused: u64,
}

impl Phase {
    pub fn new(reserved: u64) -> Self {
        Self {
            reserved,
            stage: Stage::Starting,
            since: monotonic_ns(),
            paused: 0,
        }
    }
    pub fn label(self) -> &'static str {
        match self.stage {
            Stage::Starting => "starting",
            Stage::Memory(_) => "waitVRAM",
            Stage::ExclusiveWait => "waitEXCL",
            Stage::Running => "running",
        }
    }
    pub fn target(self) -> Option<u64> {
        match self.stage {
            Stage::Memory(bytes) => Some(bytes),
            _ => None,
        }
    }
    fn waiting(self) -> bool {
        matches!(self.stage, Stage::Memory(_) | Stage::ExclusiveWait)
    }
    fn transition(&mut self, stage: Stage) {
        let now = monotonic_ns();
        if self.waiting() {
            self.paused += now.saturating_sub(self.since);
        }
        self.since = now;
        self.stage = stage;
    }
    #[cfg(test)]
    pub(crate) fn set_running_for_test(&mut self) {
        self.transition(Stage::Running);
    }
}

impl Job {
    pub(super) fn starting(&self) -> bool {
        self.state == JobState::Running
            && self.retention.is_none()
            && !self.is_external()
            && self.gpu_start.is_some_and(|p| p.stage != Stage::Running)
    }
    pub(super) fn gate_waiting(&self) -> bool {
        self.starting() && self.gpu_start.is_some_and(Phase::waiting)
    }
    pub(super) fn gate_delay(&self) -> u64 {
        self.gpu_start.map_or(0, |p| p.paused)
    }
    pub(super) fn allows_join(&self, candidate: &Job, now: std::time::Instant) -> bool {
        // Shared jobs in their startup phase never block other shared jobs from joining.
        if !self.starting() || self.spec.mode == Mode::Shared {
            return true;
        }
        if self.gate_waiting() || candidate.spec.cooperative || candidate.spec.mode != Mode::Shared
        {
            return false;
        }
        let Some(seconds) = crate::estimate::seconds(candidate.spec.expected_runtime_secs) else {
            return false;
        };
        let elapsed = now
            .saturating_duration_since(self.admitted_at.unwrap_or(now))
            .saturating_sub(Duration::from_nanos(self.gate_delay()))
            .as_secs_f64();
        self.spec
            .startup
            .is_some_and(|p| p.seconds - elapsed <= seconds as f64 / 2.0)
    }
    pub(super) fn join_reservation(&self) -> u64 {
        if self.starting() {
            self.reserved_vram()
                .max(self.spec.startup.map_or(0, |p| p.exclusive_vram))
        } else {
            self.reserved_vram()
        }
    }
}

fn step(
    d: &Daemon,
    s: &mut State,
    side: Side,
    pid: u32,
    resume: &Resume,
    target: Option<u64>,
) -> Result<bool, String> {
    let job = s.owned_lease(side, pid, resume, "GPU startup")?;
    if job.is_external() {
        return Ok(true);
    }
    if job.retention.is_some() {
        return Err("teardown is irreversible".into());
    }
    let mut phase = job.gpu_start.ok_or("lease has no GPU startup")?;
    let plan = job.spec.startup.ok_or("missing GPU startup declaration")?;
    let is_shared = job.spec.mode == Mode::Shared;
    let required = target.unwrap_or(plan.exclusive_vram);
    let request = match target {
        Some(bytes) => Stage::Memory(bytes),
        None if is_shared => Stage::Memory(required),
        None => Stage::ExclusiveWait,
    };
    if phase.stage == Stage::Running {
        return target
            .is_none()
            .then_some(true)
            .ok_or("already in running phase".into());
    }
    if phase.waiting() && phase.stage != request {
        return Err("another startup gate is pending".into());
    }
    if let Some(bytes) = target {
        if bytes < phase.reserved {
            return Err("startup VRAM can only grow".into());
        }
        if bytes == phase.reserved {
            return Ok(true);
        }
    }
    let party = job.party();
    let now = std::time::Instant::now();
    daemon::reconcile_departing_vram(d, s, now);
    let mut ready = false;
    let mut need_card_sample = false;
    if let card::Usable::Card(sample) = card::usable(d, s) {
        if sample
            .and_then(|g| g.memory)
            .is_some_and(|(total, _)| required > total)
        {
            return Err("VRAM request exceeds GPU capacity".into());
        }
        let need_alone = target.is_none() && !is_shared;
        let departing_blocked = need_alone && daemon::departing_vram_wait(d, s, sample).is_some();
        let alone = !need_alone
            || (s.running().count() == 1
                && !s.ninfer_owns()
                && !s.jobs().any(|j| j.state == JobState::Stopping)
                && daemon::foreign_busy(s, sample, &Default::default()) == 0
                && !departing_blocked);
        need_card_sample = departing_blocked || !s.view.card.fresh_after(s.left_gpu_at);
        ready = s.view.card.fresh_after(s.left_gpu_at)
            && alone
            && daemon::replacement_fits(s, sample, party, required);
    }
    if !ready && need_card_sample {
        d.want_sample();
    }
    if ready || !phase.waiting() {
        let job = s.job_mut(side, resume.id).unwrap();
        if phase.waiting() || !ready {
            if let Some(timing) = &mut job.timing {
                timing.gate(monotonic_ns(), !ready);
            }
            job.police.compute_watchdog.pause_for_gate();
            job.police.startup_since = None;
        }
        if ready {
            phase.reserved = required;
            phase.transition(if target.is_some() {
                Stage::Starting
            } else {
                Stage::Running
            });
            if target.is_none() {
                job.main_phase_started_at = Some(std::time::Instant::now());
            }
        } else {
            phase.transition(request);
        }
        job.gpu_start = Some(phase);
        d.keep();
        d.notify();
    }
    Ok(ready)
}

#[cfg(test)]
pub(crate) fn step_for_test(
    d: &Daemon,
    s: &mut State,
    side: Side,
    pid: u32,
    resume: &Resume,
    target: Option<u64>,
) -> Result<bool, String> {
    step(d, s, side, pid, resume, target)
}

/// Long-poll on daemon state changes. Bound each reply below owner_update's
/// socket timeout so the client can check cancellation and survive handover.
pub(super) async fn gate(
    d: &Daemon,
    side: Side,
    pid: u32,
    resume: &Resume,
    target: Option<u64>,
) -> Reply {
    let mut changes = d.subscribe();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    loop {
        changes.borrow_and_update();
        match d.with(|s| step(d, s, side, pid, resume, target)) {
            Ok(true) => return Reply::message("true"),
            Err(e) => return Reply::error(e),
            Ok(false) => {}
        }
        if !matches!(
            tokio::time::timeout_at(deadline, changes.changed()).await,
            Ok(Ok(()))
        ) {
            return Reply::message("false");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{GpuStartup, JobSpec, JobState, Mode};
    use crate::switch::control::tests::{daemon, enter, spec};
    use crate::switch::state::Side;

    #[test]
    fn shared_job_supports_starting_and_allows_other_shared_to_join() {
        const SIDE: Side = Side::Host(1000);
        let (d, _dir) = daemon(serde_json::json!({}));
        let shared_start = JobSpec {
            mode: Mode::Shared,
            vram: 4 << 30,
            startup: Some(GpuStartup {
                seconds: 20.0,
                vram: 1 << 30,
                exclusive_vram: 4 << 30,
            }),
            ..spec(Some("uid-1000"))
        };
        shared_start.validate().expect("shared startup spec must validate");
        let (id, _rx) = enter(&d, SIDE, shared_start, false, None);
        let (other_id, _rx2) = enter(&d, SIDE, spec(Some("uid-1000")), false, None);
        let now = std::time::Instant::now();
        d.with(|s| {
            {
                let job = s.job_mut(SIDE, id).unwrap();
                job.state = JobState::Running;
                job.gpu_start = Some(Phase::new(1 << 30));
            }
            {
                let job = s.job(SIDE, id).unwrap();
                let candidate = s.job(SIDE, other_id).unwrap();
                assert!(job.starting());
                assert_eq!(job.gpu_start.unwrap().label(), "starting");
                assert!(
                    job.allows_join(candidate, now),
                    "a starting shared job must not block other shared jobs from joining"
                );
            }
            s.job_mut(SIDE, id)
                .unwrap()
                .gpu_start
                .as_mut()
                .unwrap()
                .transition(Stage::Memory(4 << 30));
            {
                let job = s.job(SIDE, id).unwrap();
                let candidate = s.job(SIDE, other_id).unwrap();
                assert_eq!(job.gpu_start.unwrap().label(), "waitVRAM");
                assert!(
                    job.allows_join(candidate, now),
                    "a waitVRAM shared job must not block other shared jobs from joining"
                );
            }
            s.job_mut(SIDE, id)
                .unwrap()
                .gpu_start
                .as_mut()
                .unwrap()
                .transition(Stage::Running);
            let job = s.job(SIDE, id).unwrap();
            assert!(!job.starting());
            assert_eq!(job.gpu_start.unwrap().label(), "running");
        });
    }
}
