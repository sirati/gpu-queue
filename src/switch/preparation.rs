//! Places: GPU-line entries that prepare only once told, at the front of the line, and are admissible once
//! prepared. A place is told while fewer than N counted entries stand ahead of it (the line window), or fewer
//! than K counted entries of its own share (the share floor). Counted are the waiting entries that arrived
//! ready and the told places that are not parked; a parked place waits for a large host claim in a process
//! that holds nothing. Telling is never taken back.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::protocol::{
    now_unix, Blocker, BlockerKind, ClientMsg, JobSpec, JobState, Mode, PreparationView,
    ProcessIdentity, ReadyFigures,
};
use crate::switch::config::secs;
use crate::switch::daemon::Daemon;
use crate::switch::state::{Conn, Entry, Job, Side, State};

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
        }
    }
    /// Why an unprepared place waits, at its 1-based line position.
    pub fn reason(&self, position: usize) -> String {
        match (self.told(), &self.waiting, self.parked) {
            (false, _, _) => format!("placed: position {position}"),
            (true, Some(waiting), true) => format!("parked: {waiting}"),
            (true, Some(waiting), false) => format!("preparing: waiting: {waiting}"),
            (true, None, _) => "preparing".into(),
        }
    }
}

/// One telling decision, as the journal records it.
pub struct Telling {
    pub counted_ahead: usize,
    pub counted_share_ahead: usize,
    pub places: usize,
    pub per_share: usize,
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

/// Tells every untold place the line window or its share floor admits, in line order; returns, for each place
/// left untold, the shares of the counted entries ahead of it. Idle-only places never enter the normal lookahead
/// window: at most one is told at a time, and only when nothing stands ahead of it and the GPU has remained
/// continuously idle (`State::idle_since`) for its dwell window.
pub fn tell(d: &Daemon, s: &mut State, now: Instant) -> HashMap<(Side, u64), Blocker> {
    let (places, per_share) = (d.config.preparation_places, d.config.preparation_places_per_share);
    let foreign_card = if s.view.card.fresh_after(s.left_gpu_at) {
        match super::card::usable(d, s) {
            super::card::Usable::Card(Some(card))
                if super::daemon::foreign_busy(s, Some(card), &HashSet::new()) > 0 =>
            {
                Some(card)
            }
            _ => None,
        }
    } else {
        None
    };
    let foreign_active = foreign_card.is_some();
    let mut counted = 0usize;
    let mut by_share: HashMap<String, usize> = HashMap::new();
    let mut ahead: BTreeSet<String> = BTreeSet::new();
    // While foreign GPU compute blocks exclusive entries, shared places count only non-foreign-blocked
    // entries ahead of them so blocked exclusives do not prevent shared places from preparing and skipping ahead.
    let mut shared_counted = 0usize;
    let mut shared_by_share: HashMap<String, usize> = HashMap::new();
    let mut shared_ahead: BTreeSet<String> = BTreeSet::new();
    let mut told = Vec::new();
    let mut untold = HashMap::new();
    for (_, entry) in s.line() {
        let Entry::Job(side, id) = entry else {
            counted += 1;
            if !foreign_active || s.switch_to_ninfer {
                shared_counted += 1;
            }
            continue;
        };
        let Some(job) = s.job(side, id) else { continue };
        let share_ahead = by_share.get(&job.share).copied().unwrap_or(0);
        let shared_share_ahead = shared_by_share.get(&job.share).copied().unwrap_or(0);
        let waiting_untold = job.place.as_ref().is_some_and(|place| !place.told());
        let shared_bypass = foreign_active && !job.spec.idle_only && job.mode() == Mode::Shared;
        let (eff_counted, eff_share_ahead) = if shared_bypass {
            (shared_counted, shared_share_ahead)
        } else {
            (counted, share_ahead)
        };
        let tells = if job.spec.idle_only {
            let dwell = secs(job.spec.idle_dwell_secs.unwrap_or(d.config.idle_only_dwell_secs));
            let dwelled = s
                .idle_since
                .is_some_and(|since| now.saturating_duration_since(since) >= dwell);
            waiting_untold && counted == 0 && dwelled && (places > 0 || per_share > 0)
        } else {
            waiting_untold && (eff_counted < places || eff_share_ahead < per_share)
        };
        if tells {
            told.push((
                side,
                id,
                Telling {
                    counted_ahead: eff_counted,
                    counted_share_ahead: eff_share_ahead,
                    places,
                    per_share,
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
        if tells || job.counted() {
            counted += 1;
            *by_share.entry(job.share.clone()).or_default() += 1;
            ahead.insert(job.share.clone());
            let job_foreign_blocked = foreign_card.is_some_and(|card| {
                job.mode() == Mode::Exclusive
                    && super::daemon::foreign_busy(s, Some(card), &s.tree(job.pid_host)) > 0
            });
            if !job_foreign_blocked {
                shared_counted += 1;
                *shared_by_share.entry(job.share.clone()).or_default() += 1;
                shared_ahead.insert(job.share.clone());
            }
        }
    }
    let mut records = Vec::new();
    for (side, id, telling) in &told {
        let job = s.job_mut(*side, *id).expect("waiting job");
        job.place.as_mut().expect("a place").told_at = Some(now_unix());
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
    if let Conn::Client(tx) = &job.conn {
        let _ = tx.send(ClientMsg::Prepare { prepare: true });
    }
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
    place.waiting = (!reason.is_empty()).then_some(reason);
    Ok(())
}

/// What a lease reply says of a place, after a resume or reconnect too.
pub fn summary(job: &Job) -> Option<serde_json::Value> {
    job.place.as_ref().map(|place| {
        serde_json::json!({"told": place.told(), "ready": place.ready.is_some(), "parked": place.parked})
    })
}
