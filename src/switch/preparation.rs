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
use crate::switch::room::{self, Holder};
use crate::switch::state::{Entry, Job, NPhase, Party, Side, State};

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

/// Tells every untold place the line window or its share floor admits, in line order, gated by shadow-time
/// proximity (`preparation_lead_secs` / `JobSpec::prepare_lead_secs`); returns, for each place left untold, the
/// shares of the counted entries ahead of it. Idle-only places never enter the normal lookahead window: at most
/// one is told at a time, and only when nothing stands ahead of it and the GPU has remained continuously idle
/// (`State::idle_since`) for its dwell window.
pub fn tell(d: &Daemon, s: &mut State, now: Instant) -> HashMap<(Side, u64), Blocker> {
    let (places, per_share) = (d.config.preparation_places, d.config.preparation_places_per_share);
    let usable_card = if s.view.card.fresh_after(s.left_gpu_at) {
        match super::card::usable(d, s) {
            super::card::Usable::Card(Some(card)) => Some(card),
            _ => None,
        }
    } else {
        None
    };
    let foreign_card = usable_card.filter(|card| {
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

    let now_ns = super::state::monotonic_ns();
    let mut backfill_window = 0.0_f64;
    let mut any_running_unknown = false;
    let mut party_remaining: HashMap<Party, Option<f64>> = HashMap::new();
    for j in s.running() {
        let rem = if let Some(retention) = &j.retention {
            Some(retention.deadline_ns.saturating_sub(now_ns) as f64 / 1e9)
        } else {
            crate::estimate::seconds(j.spec.expected_runtime_secs).and_then(|expected| {
                let elapsed = now.saturating_duration_since(j.admitted_at?).as_secs_f64();
                Some((expected as f64 - elapsed).max(0.0))
            })
        };
        match rem {
            Some(r) => backfill_window = backfill_window.max(r),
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
        Horizon::Secs(backfill_window)
    };

    let (avail_now, card_total, vram_releases) =
        match usable_card.and_then(|card| card.memory.map(|m| (card, m))) {
            Some((card, (total, free))) => {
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
                    holder.declared = holder.declared.max(j.reserved_vram());
                    if unverified {
                        holder.actual = None;
                    } else {
                        holder.actual = holder.actual.map(|a| a + actual);
                    }
                }
                let others: Vec<Holder> = parties.values().copied().collect();
                let used = total.saturating_sub(free);
                let avail = room::available(total, used, &others);
                let all_attr = !any_running_unknown && others.iter().all(|h| h.actual.is_some());
                let releases = if all_attr && running_count > 0 {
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
                (Some(avail), Some(total), releases)
            }
            None => (None, None, None),
        };

    let mut counted = 0usize;
    let mut by_share: HashMap<String, usize> = HashMap::new();
    let mut ahead: BTreeSet<String> = BTreeSet::new();
    // While foreign GPU compute blocks exclusive entries, shared places count only non-foreign-blocked
    // entries ahead of them so blocked exclusives do not prevent shared places from preparing and skipping ahead.
    let mut shared_counted = 0usize;
    let mut shared_by_share: HashMap<String, usize> = HashMap::new();
    let mut shared_ahead: BTreeSet<String> = BTreeSet::new();
    let mut exclusive_barrier = s.switch_to_ninfer;
    let mut backfill_avail = avail_now;
    let mut wave_start = running_all_finish;
    let mut wave_finish = running_all_finish;
    let mut wave_vram = 0u64;
    let mut wave_is_shared = false;
    let mut told = Vec::new();
    let mut untold = HashMap::new();
    for (_, entry) in s.line() {
        let Entry::Job(side, id) = entry else {
            counted += 1;
            if !foreign_active || s.switch_to_ninfer {
                shared_counted += 1;
                exclusive_barrier = true;
                wave_is_shared = false;
                wave_vram = 0;
                wave_start = Horizon::Unknown;
                wave_finish = Horizon::Unknown;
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
        let job_foreign_blocked = foreign_card.is_some_and(|card| {
            job.mode() == Mode::Exclusive
                && super::daemon::foreign_busy(s, Some(card), &s.tree(job.pid_host)) > 0
        });
        let job_expected = crate::estimate::seconds(job.spec.expected_runtime_secs).map(|s| s as f64);
        let need = job.reserved_vram();
        let same_running_group = job.mode() == Mode::Shared && running_groups.contains(&job.party());
        let mut starts_now_as_shared = false;
        let mut vram_release_start: Option<(f64, i128)> = None;
        let shadow_wait = if ninfer_holds_indefinitely || s.switch_to_ninfer {
            Horizon::Unknown
        } else if same_running_group {
            Horizon::Secs(0.0)
        } else if job.mode() == Mode::Exclusive {
            wave_finish
        } else {
            let fits_backfill_vram = backfill_avail.is_none_or(|avail| avail >= need as i128);
            let fits_backfill_time = !exclusive_barrier
                || job_expected.is_some_and(|exp| exp <= backfill_window);
            if running_count > 0 && !running_exclusive && fits_backfill_vram && fits_backfill_time {
                starts_now_as_shared = true;
                Horizon::Secs(0.0)
            } else if wave_is_shared
                && card_total.is_none_or(|tot| wave_vram.saturating_add(need) <= tot)
            {
                wave_start
            } else if running_count > 0
                && !running_exclusive
                && !exclusive_barrier
                && !wave_is_shared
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
                        vram_release_start = Some((rem, acc));
                        Horizon::Secs(rem)
                    } else {
                        wave_finish
                    }
                } else {
                    wave_finish
                }
            } else {
                wave_finish
            }
        };
        let lead = job
            .spec
            .prepare_lead_secs
            .unwrap_or(d.config.preparation_lead_secs);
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
                    !ninfer_holds_indefinitely && !s.switch_to_ninfer && lead > 0.0 && eff_counted == 0
                }
            };
            waiting_untold && (eff_counted < places || eff_share_ahead < per_share) && proximity_ok
        };
        if tells {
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
                    places,
                    per_share,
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
            if job.mode() == Mode::Exclusive && !job.spec.idle_only && !job_foreign_blocked {
                exclusive_barrier = true;
                wave_is_shared = false;
                wave_vram = 0;
            }
        }
        if tells || job.counted() {
            counted += 1;
            *by_share.entry(job.share.clone()).or_default() += 1;
            ahead.insert(job.share.clone());
            if !job_foreign_blocked {
                shared_counted += 1;
                *shared_by_share.entry(job.share.clone()).or_default() += 1;
                shared_ahead.insert(job.share.clone());
                if !job.spec.idle_only && !ninfer_holds_indefinitely && !s.switch_to_ninfer {
                    if same_running_group {
                        // Same-group shared member joins immediately; its group's VRAM is already counted.
                    } else if starts_now_as_shared {
                        if let Some(avail) = &mut backfill_avail {
                            *avail -= need as i128;
                        }
                        wave_finish = wave_finish.max_with(Horizon::Secs(0.0).add(job_expected));
                    } else if job.mode() == Mode::Exclusive {
                        exclusive_barrier = true;
                        wave_is_shared = false;
                        wave_vram = 0;
                        wave_start = wave_finish;
                        wave_finish = wave_finish.add(job_expected);
                    } else if wave_is_shared
                        && card_total.is_none_or(|tot| wave_vram.saturating_add(need) <= tot)
                    {
                        wave_vram = wave_vram.saturating_add(need);
                        wave_finish = wave_finish.max_with(wave_start.add(job_expected));
                    } else if let Some((rem, acc)) = vram_release_start {
                        wave_is_shared = true;
                        wave_start = Horizon::Secs(rem);
                        wave_finish = wave_finish.max_with(Horizon::Secs(rem).add(job_expected));
                        wave_vram = card_total
                            .map(|tot| (tot as i128 - acc).max(0) as u64)
                            .unwrap_or(0)
                            .saturating_add(need);
                    } else {
                        wave_is_shared = true;
                        wave_start = wave_finish;
                        wave_vram = need;
                        wave_finish = wave_start.add(job_expected);
                    }
                }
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
