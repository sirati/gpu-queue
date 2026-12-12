//! Shared GPU startup belongs to one admitted exclusive lease. The owner asks
//! for absolute reservations, so a replay after lost acknowledgement is safe.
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
    Exclusive,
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
            Stage::Exclusive => "running",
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
}

impl Job {
    pub(super) fn starting(&self) -> bool {
        self.state == JobState::Running
            && self.retention.is_none()
            && self.gpu_start.is_some_and(|p| p.stage != Stage::Exclusive)
    }
    pub(super) fn gate_waiting(&self) -> bool {
        self.starting() && self.gpu_start.is_some_and(Phase::waiting)
    }
    pub(super) fn gate_delay(&self) -> u64 {
        self.gpu_start.map_or(0, |p| p.paused)
    }
    pub(super) fn allows_join(&self, candidate: &Job, now: std::time::Instant) -> bool {
        if !self.starting() {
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
    if job.retention.is_some() {
        return Err("teardown is irreversible".into());
    }
    let mut phase = job.gpu_start.ok_or("lease has no shared GPU startup")?;
    let request = target.map_or(Stage::ExclusiveWait, Stage::Memory);
    if phase.stage == Stage::Exclusive {
        return target
            .is_none()
            .then_some(true)
            .ok_or("already exclusive".into());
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
    let plan = job.spec.startup.ok_or("missing GPU startup declaration")?;
    let required = target.unwrap_or(plan.exclusive_vram);
    let party = job.party();
    let mut ready = false;
    if let card::Usable::Card(sample) = card::usable(d, s) {
        if sample
            .and_then(|g| g.memory)
            .is_some_and(|(total, _)| required > total)
        {
            return Err("VRAM request exceeds GPU capacity".into());
        }
        let alone = s.running().count() == 1
            && !s.ninfer_owns()
            && !s.jobs().any(|j| j.state == JobState::Stopping)
            && daemon::foreign_busy(s, sample, &Default::default()) == 0;
        ready = s.view.card.fresh_after(s.left_gpu_at)
            && (target.is_some() || alone)
            && daemon::replacement_fits(s, sample, party, required);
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
                Stage::Exclusive
            });
        } else {
            phase.transition(request);
        }
        job.gpu_start = Some(phase);
        d.keep();
        d.notify();
    }
    Ok(ready)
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
