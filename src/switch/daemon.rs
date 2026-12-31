//! Owner state, the line, and the reconcile step. Every event mutates
//! [`State`] under one lock and wakes [`run`], which turns the state into
//! actions: admissions, signals, `start`/`stop` to the arbiter.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{watch, Notify};

use crate::gpu::{Driver, Nvml};
use crate::process_identity::Instance;
use crate::protocol::{
    now_unix, ArbiterCmd, Blocker, BlockerKind, Census, JobState, Mode, Placement, RunnerEvent, Sig,
};
use crate::switch::config::{secs, SwitchConfig};
use crate::switch::room::{self, Holder};
use crate::switch::state::*;
use crate::switch::token::Secret;

pub struct Daemon {
    pub config: SwitchConfig,
    pub config_path: PathBuf,
    pub secret: Secret,
    state_dir: Option<PathBuf>,
    runtime_dir: Option<PathBuf>,
    state: Mutex<State>,
    bump: watch::Sender<u64>,
    /// Bumped whenever a card observation is applied, so `WatchCard` subscribers wake only on fresh card reads.
    card_bump: watch::Sender<u64>,
    /// Active streaming viewers (`WatchStatus`, `WatchCard`) that keep the daemon's active card sampling cadence.
    live_watchers: AtomicUsize,
    /// Broadcasts `true` while at least one live viewer is attached, `false` otherwise.
    live_watch_state: watch::Sender<bool>,
    /// Wakes an idle poller immediately when the first live viewer connects.
    live_notify: Notify,
    /// Bumped by a change worth saving at once; an observation bumps only `bump`.
    kept: watch::Sender<u64>,
    /// `kept` and `bump` as the daemon was built, never read: the saver starts from them, so it sees every change
    /// since, also one published before it first ran.
    unsaved: (watch::Receiver<u64>, watch::Receiver<u64>),
    /// The saves' requests and how far the ended saves reach (persist).
    pub(crate) saves: super::persist::Saves,
    sample: Notify,
    pub journal: super::journal::Journal,
    /// The finished jobs on disk (`super::history`).
    pub history: super::history::History,
    /// The card, reached through NVML; unconfigured when the configuration names no NVML library.
    pub card: Arc<super::card_reader::CardReader>,
    /// This switch process in its boot: what identifies the losses it publishes.
    pub incarnation: Instance,
    /// Serving, then stopping: published by the service before it saves and before its runtime drops.
    pub lifecycle: super::lifecycle::Lifecycle,
    /// Non-blocking T3 Code agent title lookup, steering notifications, and cluster alert rate limiter.
    pub t3: super::t3_notify::T3Notifier,
    #[cfg(test)]
    pub hooks: super::hooks::Hooks,
}

impl Daemon {
    /// The daemon of `config`, reading the card through NVML from its configured library. It never fails because
    /// of NVML: a library that cannot open is a lost card.
    pub fn new(config: SwitchConfig, config_path: PathBuf) -> Result<Arc<Daemon>, String> {
        let driver = config
            .nvml
            .clone()
            .map(|library| Box::new(Nvml::new(library)) as Box<dyn Driver>);
        Daemon::reading(config, config_path, driver, Instance::current()?)
    }

    /// The daemon of `config` reading the card through `driver`, as incarnation `incarnation`; no driver is a host
    /// without a card.
    pub fn reading(
        config: SwitchConfig,
        config_path: PathBuf,
        driver: Option<Box<dyn Driver>>,
        incarnation: Instance,
    ) -> Result<Arc<Daemon>, String> {
        let backoff = secs(config.restart_backoff_initial_secs);
        let state_dir = config.state_dir.clone().or_else(|| {
            std::env::var_os("STATE_DIRECTORY").and_then(|dirs| std::env::split_paths(&dirs).next())
        });
        let runtime_dir = config.runtime_dir.clone().or_else(|| {
            if config.state_dir.is_none() {
                std::env::var_os("RUNTIME_DIRECTORY")
                    .and_then(|dirs| std::env::split_paths(&dirs).next())
            } else {
                None
            }
        });
        let secret = Secret::load_or_create(state_dir.as_deref())?;
        let journal_dir = state_dir.clone().unwrap_or_else(|| {
            config_path
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .join("gpu-queue-state")
        });
        let journal = super::journal::Journal::open(&journal_dir)?;
        let history = super::history::History::open(&journal_dir)?;
        let card = Arc::new(super::card_reader::CardReader::new(
            driver,
            secs(config.gpu_reopen_interval_secs),
        ));
        let t3 = super::t3_notify::T3Notifier::spawn(
            config.t3_url.clone(),
            config.t3_token_file.clone(),
        );
        let (bump, observed) = watch::channel(0);
        let (card_bump, _) = watch::channel(0);
        let (kept, worth_keeping) = watch::channel(0);
        let (live_watch_state, _) = watch::channel(false);
        let mut initial_state = State::new(backoff, card.configured());
        initial_state.machine_aliases =
            crate::gpu_display::MachineAliasRegistry::new(config.machine_name.as_deref());
        Ok(Arc::new(Daemon {
            config,
            config_path,
            secret,
            state_dir,
            runtime_dir,
            state: Mutex::new(initial_state),
            bump,
            card_bump,
            live_watchers: AtomicUsize::new(0),
            live_watch_state,
            live_notify: Notify::new(),
            kept,
            unsaved: (worth_keeping, observed),
            saves: super::persist::Saves::new(),
            sample: Notify::new(),
            journal,
            history,
            card,
            incarnation,
            lifecycle: super::lifecycle::Lifecycle::new(),
            t3,
            #[cfg(test)]
            hooks: Default::default(),
        }))
    }

    pub fn state_dir(&self) -> Option<&std::path::Path> {
        self.state_dir.as_deref()
    }

    pub fn runtime_dir(&self) -> Option<&std::path::Path> {
        self.runtime_dir.as_deref()
    }

    /// Directory where same-boot live checkpoints (`state.json`) are written (`runtime_dir` when set,
    /// otherwise `state_dir`).
    pub fn checkpoint_dir(&self) -> Option<&std::path::Path> {
        self.runtime_dir.as_deref().or(self.state_dir.as_deref())
    }

    /// True when same-boot checkpoints live in a separate `runtime_dir` (e.g. tmpfs) from persistent
    /// `state_dir`, so SSD writes happen only for `prefs.json` changes, `history/`, and `failures.jsonl`.
    pub fn split_persistence(&self) -> bool {
        match (self.runtime_dir.as_deref(), self.state_dir.as_deref()) {
            (Some(rt), Some(st)) => rt != st,
            _ => false,
        }
    }

    /// A decision waits on a card sample newer than the last one.
    pub fn want_sample(&self) {
        self.sample.notify_one();
    }

    /// Until someone wants a card sample.
    pub async fn sample_wanted(&self) {
        self.sample.notified().await;
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut g)
    }

    /// Mutate and wake the reconcile loop and every waiter; the change is saved shortly after.
    pub fn update<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        let r = self.observe(f);
        self.keep();
        r
    }

    /// A change worth saving at once: the short save debounce (`persist`).
    pub fn keep(&self) {
        self.kept.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// Wake the reconcile loop, live status watchers, and the periodic observed-state saver.
    pub fn notify(&self) {
        self.bump.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// Mutate with what a poll observed and wake the reconcile loop and every waiter; the observation is saved
    /// with the next change worth keeping or by the periodic save (`persist`), so a poll ten times a second does
    /// not write the state as often.
    pub fn observe<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        let r = self.with(f);
        self.notify();
        r
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.bump.subscribe()
    }

    /// Subscribes only to durable state changes (`d.keep()`), avoiding 10 Hz NVML observation wakes.
    pub fn subscribe_kept(&self) -> watch::Receiver<u64> {
        self.kept.subscribe()
    }

    /// Announces that a card observation was applied, waking `WatchCard` subscribers.
    pub fn card_observed(&self) {
        self.card_bump.send_modify(|v| *v = v.wrapping_add(1));
    }

    pub fn subscribe_card(&self) -> watch::Receiver<u64> {
        self.card_bump.subscribe()
    }

    /// Registers a live viewer (`WatchStatus` or `WatchCard`) until the returned guard is dropped. The first
    /// viewer wakes an idle poller immediately so live streams receive samples at the active cadence.
    pub fn watch_live(self: &Arc<Self>) -> LiveWatch {
        if self.live_watchers.fetch_add(1, Ordering::AcqRel) == 0 {
            self.live_notify.notify_one();
            self.live_watch_state.send_replace(true);
        }
        LiveWatch { daemon: self.clone() }
    }

    pub fn has_live_watchers(&self) -> bool {
        self.live_watchers.load(Ordering::Acquire) > 0
    }

    pub fn subscribe_live_watchers(&self) -> watch::Receiver<bool> {
        self.live_watch_state.subscribe()
    }

    /// Until a live viewer connects while none was active.
    pub async fn live_woken(&self) {
        self.live_notify.notified().await;
    }

    /// The changes worth keeping and the observations, each as unseen since the daemon was built: the saver's, so
    /// a change published before the saver first runs still wakes it.
    pub fn unsaved(&self) -> (watch::Receiver<u64>, watch::Receiver<u64>) {
        self.unsaved.clone()
    }

    pub async fn wait_for<T>(&self, mut f: impl FnMut(&mut State) -> Option<T>) -> T {
        let mut rx = self.bump.subscribe();
        loop {
            rx.borrow_and_update();
            if let Some(v) = self.with(&mut f) {
                return v;
            }
            if rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }
}

/// Active live-viewer registration on [`Daemon`]; dropping it releases the viewer's claim on fast polling.
pub struct LiveWatch {
    daemon: Arc<Daemon>,
}

impl Drop for LiveWatch {
    fn drop(&mut self) {
        if self.daemon.live_watchers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.daemon.live_watch_state.send_replace(false);
        }
    }
}

/// Earliest-waiting configured model with held requests in `gpu-arbiter`.
fn pick_demanded_model(s: &State) -> Option<String> {
    s.ninfer
        .demand
        .iter()
        .filter(|d| d.held_requests > 0)
        .min_by(|a, b| {
            let ta = a.oldest_wait_unix.unwrap_or(f64::INFINITY);
            let tb = b.oldest_wait_unix.unwrap_or(f64::INFINITY);
            ta.total_cmp(&tb).then_with(|| a.model.cmp(&b.model))
        })
        .map(|d| d.model.clone())
}

fn has_any_demand(s: &State) -> bool {
    s.ninfer
        .demand
        .iter()
        .any(|d| d.held_requests > 0 || d.in_flight_requests > 0)
}

fn active_model_busy(s: &State) -> bool {
    let Some(active) = s.ninfer.active_model.as_deref() else {
        return has_any_demand(s);
    };
    s.ninfer
        .demand
        .iter()
        .any(|d| d.model == active && (d.held_requests > 0 || d.in_flight_requests > 0))
}

fn other_demanded_model(s: &State) -> Option<String> {
    let active = s.ninfer.active_model.as_deref()?;
    s.ninfer
        .demand
        .iter()
        .filter(|d| d.held_requests > 0 && d.model != active)
        .min_by(|a, b| {
            let ta = a.oldest_wait_unix.unwrap_or(f64::INFINITY);
            let tb = b.oldest_wait_unix.unwrap_or(f64::INFINITY);
            ta.total_cmp(&tb).then_with(|| a.model.cmp(&b.model))
        })
        .map(|d| d.model.clone())
}

/// Returns the shortest upcoming daemon timer deadline (machine-scoped rental governance,
/// detached external GPU grace windows, and on-demand local LLM idle/switch timers) so
/// `daemon::run` wakes promptly without busy polling.
fn next_deadline(cfg: &SwitchConfig, s: &State, now: Instant, now_ts: f64) -> Option<Duration> {
    let mut earliest = super::rental_gov::next_deadline(s, now_ts);
    if let Some(rem) = super::external::next_cleaning_deadline(s, now_ts) {
        earliest = Some(earliest.map_or(rem, |cur| cur.min(rem)));
    }
    for until in s
        .external_gpus
        .values()
        .filter_map(super::external::ExternalGpu::detached_until)
    {
        let rem = until.saturating_duration_since(now);
        earliest = Some(earliest.map_or(rem, |cur| cur.min(rem)));
    }
    if let Some(idle_since) = s.ninfer.demand_idle_since {
        let deadline = idle_since + secs(cfg.on_demand_idle_secs);
        let rem = deadline.saturating_duration_since(now);
        earliest = Some(earliest.map_or(rem, |cur| cur.min(rem)));
    }
    if s.ninfer.phase == NPhase::Serving && other_demanded_model(s).is_some() {
        if let Some(since) = s.ninfer.serving_since {
            let deadline = since + secs(cfg.model_switch_min_dwell_secs);
            let rem = deadline.saturating_duration_since(now);
            earliest = Some(earliest.map_or(rem, |cur| cur.min(rem)));
        }
    }
    earliest
}

pub async fn run(d: Arc<Daemon>) {
    let mut rx = d.subscribe();
    let fast_tick = Duration::from_millis(100);
    let steady_tick = Duration::from_millis(250);
    let idle_tick = Duration::from_secs(1);
    loop {
        rx.borrow_and_update();
        let now = Instant::now();
        let wait = d.with(|s| {
            reconcile(&d, s, now);
            let needs_fast = s.departing_vram.is_some()
                || s.restart_drain.is_some()
                || !matches!(s.ninfer.phase, NPhase::Idle | NPhase::Serving)
                || s.external_gpus.values().any(|g| g.detached_until().is_some())
                || s.jobs().any(|j| {
                    j.kill.is_some()
                        || j.retention.is_some()
                        || j.gpu_start.is_some()
                        || j.state == JobState::Stopping
                        || j.detached().is_some()
                });
            let mut wait = if needs_fast {
                fast_tick
            } else if s.queue_empty()
                && s.all_running().next().is_none()
                && !s.serve_wanted
                && !has_any_demand(s)
                && s.ninfer.demand_idle_since.is_none()
                && !s.jobs().any(|j| j.state == JobState::Queued)
            {
                idle_tick
            } else {
                steady_tick
            };
            if let Some(deadline_wait) = next_deadline(&d.config, s, now, now_unix()) {
                wait = wait.min(deadline_wait.max(Duration::from_millis(25)));
            }
            wait
        });
        let _ = tokio::time::timeout(wait, rx.changed()).await;
    }
}

/// The arbiter link has been down longer than the arbiter keeps NInfer.
fn link_gone(s: &State, now: Instant, grace: Duration) -> bool {
    s.arbiter.is_none() && s.ninfer.link_lost_at.is_none_or(|at| now - at >= grace)
}

/// Jobs whose clients did not come back after a restart of gpu-switch.
fn abandon_detached(d: &Arc<Daemon>, s: &mut State, now: Instant) {
    let gone: Vec<(Side, u64, JobState)> = s
        .jobs()
        .filter(|j| j.active() && !j.departing && j.detached().is_some_and(|until| until <= now))
        .map(|j| (j.side, j.id, j.state))
        .collect();
    for (side, id, state) in gone {
        let (end, why) = match state {
            JobState::Queued => (JobState::Cancelled, "its client did not come back"),
            _ => (
                JobState::Failed,
                "its client did not come back after gpu-switch restarted",
            ),
        };
        if state == JobState::Queued {
            end_job(d, s, side, id, end, why.into());
        } else {
            let job = s.job_mut(side, id).expect("collected job");
            job.departing = true;
            job.end_reason.get_or_insert((end, why.into()));
            super::enforcement::signal(d, job, Sig::Term);
            d.keep();
            let d = d.clone();
            tokio::spawn(async move {
                super::departure::settle(&d, side, id).await;
                d.update(|s| finish_run(&d, s, side, id, None, None));
            });
        }
    }
}

fn reconcile(d: &Arc<Daemon>, s: &mut State, now: Instant) {
    super::fairness::reconcile(d, s, now);
    super::runtime::reconcile(d, s);
    super::retention::reconcile(d, s);
    super::t3_notify::flush_due(d, s, now, now_unix());
    let cfg = &d.config;
    let grace = secs(cfg.reattach_grace_secs);
    // Scheduled signals, yield requests.
    let exclusive_waiting = s.exclusive_waiting();
    let shared_vram_waiting = s.shared_vram_waiting();
    let any_waiting = s.any_waiting();
    let all_cooperative = s.running().all(|j| j.spec.cooperative);
    let mut ext_signals: Vec<(String, String, crate::protocol::ExternalJobSignal, String)> =
        Vec::new();
    let ext_waiters: HashSet<String> = s
        .external_gpus
        .keys()
        .filter(|gpu_id| super::external::has_waiter_for_gpu(s, gpu_id))
        .cloned()
        .collect();
    for side in s.sides.values_mut() {
        for job in side.jobs.values_mut() {
            let mut due = Vec::new();
            if let Some(kill) = &mut job.kill {
                while kill.steps.front().is_some_and(|(t, _)| *t <= now) {
                    due.push(kill.steps.pop_front().expect("front").1);
                }
            }
            for sig in due {
                super::enforcement::signal(d, job, sig);
                if sig == Sig::Kill {
                    if let Some(gpu_id) = job.assigned_gpu.clone() {
                        let why = job
                            .end_reason
                            .as_ref()
                            .map(|(_, r)| r.clone())
                            .unwrap_or_else(|| "killed".into());
                        ext_signals.push((
                            gpu_id,
                            job.handle.clone(),
                            crate::protocol::ExternalJobSignal::Kill,
                            why,
                        ));
                    }
                }
            }
            // tools/gpu_cooperative.py: yield only if that frees the card for a waiting entry.
            // `--idle-only` fillers yield immediately (`min_hold = 0`) by default when a normal
            // waiter arrives, or honor an explicit `--turn-secs` floor (e.g. cold model load + 1 shard).
            let grace = job.shutdown_grace_secs.unwrap_or(cfg.job_kill_grace_secs);
            let min_hold = if job.spec.idle_only {
                secs(job.spec.turn_secs.unwrap_or(0.0))
            } else {
                secs(super::fairness::Turn::of(&job.spec, cfg, grace).min_hold)
            };
            let waiter = if let Some(gpu_id) = job.assigned_gpu.as_deref() {
                ext_waiters.contains(gpu_id)
            } else {
                match job.mode() {
                    Mode::Exclusive => any_waiting,
                    Mode::Shared => exclusive_waiting || shared_vram_waiting,
                }
            };
            let cooperative_ok = job.is_external() || all_cooperative;
            if job.state == JobState::Running
                && job.spec.cooperative
                && job.retention.is_none()
                && !job.yield_sent
                && waiter
                && cooperative_ok
                && job.admitted_at.is_some_and(|t| now - t >= min_hold)
            {
                job.yield_sent = true;
                let why = match job.mode() {
                    Mode::Exclusive => "cooperative yield to a waiting job",
                    Mode::Shared => "cooperative yield to a waiting blocked job",
                };
                if let Some(gpu_id) = job.assigned_gpu.clone() {
                    ext_signals.push((
                        gpu_id,
                        job.handle.clone(),
                        crate::protocol::ExternalJobSignal::Yield,
                        why.into(),
                    ));
                }
                if job.shutdown_grace_secs.is_some() {
                    job.end_reason = Some((JobState::Yielded, why.into()));
                    super::enforcement::signal(d, job, Sig::Int);
                } else {
                    job.runner(RunnerEvent::Yield);
                }
                d.keep();
            }
        }
    }
    for (gpu_id, handle, sig, why) in ext_signals {
        super::external::notify_job_signal(s, &gpu_id, &handle, sig, &why);
    }

    abandon_detached(d, s, now);
    super::external::abandon_detached(d, s, now);
    let empty = s.queue_empty();
    s.empty_since = if empty {
        Some(s.empty_since.unwrap_or(now))
    } else {
        None
    };

    match s.ninfer.phase {
        NPhase::Idle => {
            let demanded = if cfg.on_demand_serving {
                pick_demanded_model(s)
            } else {
                None
            };
            let arbiter_ready = s.restart_drain.is_none()
                && s.arbiter.is_some()
                && s.ninfer.retry_at.is_none_or(|t| now >= t);
            let lingered = empty
                && (s.skip_linger
                    || s.empty_since
                        .is_some_and(|t| now - t >= secs(cfg.linger_secs)));
            let want_on_demand = arbiter_ready && demanded.is_some();
            let want_persistent =
                arbiter_ready && s.serve_wanted && (lingered || s.switch_to_ninfer);
            if want_on_demand || want_persistent {
                s.ninfer.key = if s.switch_to_ninfer {
                    // Ahead of every waiter, fresh or re-queued.
                    Placement { class: 0, ns: 0 }
                } else {
                    Placement {
                        class: 1,
                        ns: monotonic_ns(),
                    }
                };
                if !s.ninfer.catalog_models.is_empty() {
                    s.ninfer.queued_model = demanded
                        .or_else(|| pick_demanded_model(s))
                        .or_else(|| s.ninfer.default_model.clone());
                } else {
                    s.ninfer.queued_model = None;
                }
                s.ninfer.phase = NPhase::Queued;
                s.skip_linger = false;
                d.keep();
                eprintln!("gpu-switch: NInfer queued");
            }
        }
        NPhase::Queued => {
            let demanded = pick_demanded_model(s);
            let still_wanted = s.serve_wanted || (cfg.on_demand_serving && demanded.is_some());
            if !still_wanted || s.arbiter.is_none() || s.restart_drain.is_some() {
                s.ninfer.phase = NPhase::Idle;
                s.ninfer.queued_model = None;
                d.keep();
            } else if !s.ninfer.catalog_models.is_empty() {
                if let Some(model) = demanded {
                    s.ninfer.queued_model = Some(model);
                } else if s.ninfer.queued_model.is_none() {
                    s.ninfer.queued_model = s.ninfer.default_model.clone();
                }
            }
        }
        NPhase::Starting | NPhase::Serving => {
            let on_demand_active = cfg.on_demand_serving && !s.serve_wanted;
            if on_demand_active && s.ninfer.phase == NPhase::Serving && !has_any_demand(s) {
                s.ninfer.demand_idle_since.get_or_insert(now);
            } else {
                s.ninfer.demand_idle_since = None;
            }
            let on_demand_release = on_demand_active
                && s.ninfer.phase == NPhase::Serving
                && !has_any_demand(s)
                && (!empty
                    || s.ninfer.demand_idle_since.is_some_and(|t| {
                        now.saturating_duration_since(t) >= secs(cfg.on_demand_idle_secs)
                    }));
            let model_switch_target = if s.ninfer.phase == NPhase::Serving
                && !s.switch_requested
                && !s.restart_requested
                && s.restart_drain.is_none()
                && !on_demand_release
            {
                other_demanded_model(s).filter(|_| {
                    !active_model_busy(s)
                        || s.ninfer.serving_since.is_some_and(|t| {
                            now.saturating_duration_since(t)
                                >= secs(cfg.model_switch_min_dwell_secs)
                        })
                })
            } else {
                None
            };
            let stop = (!s.serve_wanted && !cfg.on_demand_serving)
                || on_demand_release
                || model_switch_target.is_some()
                || s.switch_requested
                || s.restart_requested
                || s.restart_drain.is_some();
            if link_gone(s, now, grace) {
                // The arbiter stops NInfer itself when its link stays down.
                s.ninfer.phase = NPhase::Releasing;
                s.ninfer.stopped_at = Some(now);
                s.ninfer.restart = false;
                s.ninfer.switch_target_model = None;
                s.ninfer.demand_idle_since = None;
                d.keep();
            } else if stop && s.arbiter.is_some() {
                let in_place_switch = model_switch_target.is_some() && (s.serve_wanted || empty);
                let in_place_restart = s.restart_requested
                    && (s.serve_wanted || (cfg.on_demand_serving && has_any_demand(s)))
                    && !s.switch_requested
                    && s.restart_drain.is_none();
                s.ninfer.restart = in_place_switch || in_place_restart;
                if let Some(next_model) = model_switch_target {
                    s.ninfer.switch_target_model = Some(next_model);
                } else if in_place_restart {
                    s.ninfer.switch_target_model = s.ninfer.active_model.clone();
                } else {
                    s.ninfer.switch_target_model = None;
                }
                s.switch_requested = false;
                s.restart_requested = false;
                s.ninfer.phase = NPhase::Stopping;
                s.ninfer.draining = false;
                s.ninfer.demand_idle_since = None;
                if let Some(a) = &s.arbiter {
                    let _ = a.tx.send(ArbiterCmd::Stop {
                        drain_timeout_secs: cfg.drain_timeout_secs,
                    });
                }
                d.keep();
                eprintln!("gpu-switch: stopping NInfer");
            }
        }
        NPhase::Stopping => {
            if link_gone(s, now, grace) {
                s.ninfer.phase = NPhase::Releasing;
                s.ninfer.stopped_at = Some(now);
                s.ninfer.restart = false;
                s.ninfer.switch_target_model = None;
                d.keep();
            }
        }
        NPhase::Releasing => {
            let restart = s.ninfer.restart
                && (s.serve_wanted
                    || (cfg.on_demand_serving
                        && (s.ninfer.switch_target_model.is_some()
                            || pick_demanded_model(s).is_some())))
                && s.arbiter.is_some()
                && !s.ninfer.failed
                && s.restart_drain.is_none();
            match (ninfer_off_gpu(d, s), restart) {
                (false, _) => d.want_sample(),
                // A restart starts work: it asks the card again, at the decision.
                (true, true) if !matches!(super::card::usable(d, s), super::card::Usable::Card(_)) => {
                    d.want_sample()
                }
                (true, restart) => {
                    let ninfer_pid = s.ninfer.host_pid;
                    s.ninfer.restart = false;
                    s.ninfer.host_pid = None;
                    s.ninfer.ns_pid = None;
                    match restart {
                        true => {
                            if let Some(target) = s.ninfer.switch_target_model.take() {
                                s.ninfer.queued_model = Some(target);
                            }
                            start_ninfer(d, s);
                        }
                        false => {
                            s.ninfer.switch_target_model = None;
                            s.ninfer.queued_model = None;
                            s.ninfer.active_model = None;
                            s.ninfer.serving_since = None;
                            s.ninfer.demand_idle_since = None;
                            s.ninfer.phase = NPhase::Idle;
                            s.ninfer.failed = false;
                            s.left_gpu_at = Some(now);
                            let root = ninfer_pid.and_then(|pid| {
                                s.view
                                    .births
                                    .get(&pid)
                                    .copied()
                                    .or_else(|| crate::procs::started(pid))
                                    .map(|birth| (pid, birth))
                            });
                            record_departing_vram(d, s, "NInfer".into(), None, root, &[], now);
                            d.keep();
                            eprintln!("gpu-switch: NInfer off the GPU, it belongs to the line");
                        }
                    }
                }
            }
        }
    }
    if let Some((why, _)) = idle_hard_blocker(d, s) {
        s.idle_since = None;
        if revoke_idle_places(d, s, why.reason()) {
            d.keep();
        }
    } else if idle_card_pending(d, s).is_some() {
        s.idle_since = None;
    } else {
        s.idle_since = Some(s.idle_since.unwrap_or(now));
    }
    let now_ts = now_unix();
    super::external::check_cleaning_stalls(d, s, now_ts);
    let blocked_ext_idle = super::external::update_external_idle_clocks(s, now);
    if revoke_external_idle_places(d, s, &blocked_ext_idle) {
        d.keep();
    }
    schedule_at(d, s, now);
    super::durable::reconcile(d, s, now);
    super::rental_gov::tick(d, s, now_ts);
    push_arbiter_status(d, s, now, now_ts);
}

fn estimate_ninfer_start_at(s: &State, now_ts: f64) -> Option<f64> {
    if s.ninfer.phase != NPhase::Queued {
        return None;
    }
    let mut running_end: Option<f64> = None;
    for j in s.running() {
        let exp = j.spec.expected_runtime_secs.filter(|&e| e > 0)? as f64;
        let end = j
            .started_at
            .map(|st| (st + exp).max(now_ts))
            .unwrap_or(now_ts + exp);
        running_end = Some(running_end.map_or(end, |cur| cur.max(end)));
    }
    let mut ahead_secs = 0.0f64;
    for (_, entry) in s.line() {
        if entry == Entry::Ninfer {
            break;
        }
        if let Entry::Job(side, id) = entry {
            if let Some(j) = s.job(side, id) {
                if j.spec.idle_only || !super::external::local_eligible(s, j) {
                    continue;
                }
                let exp = j.spec.expected_runtime_secs.filter(|&e| e > 0)? as f64;
                ahead_secs += exp;
            }
        }
    }
    let eta = match running_end {
        Some(end) => end + ahead_secs,
        None if ahead_secs > 0.0 => now_ts + ahead_secs,
        None => return None,
    };
    Some((eta / 5.0).ceil() * 5.0)
}

fn push_arbiter_status(d: &Daemon, s: &mut State, now: Instant, now_ts: f64) {
    if s.arbiter.is_none() {
        return;
    }
    let phase = super::view::serve_word(s, now).to_string();
    let line = s.line();
    let queue_position = match s.ninfer.phase {
        NPhase::Queued => line
            .iter()
            .position(|(_, e)| *e == Entry::Ninfer)
            .map(|idx| idx + 1),
        NPhase::Starting => Some(0),
        _ => None,
    };
    let reason = match s.ninfer.phase {
        NPhase::Queued => {
            let running = s.running().count();
            let ahead = queue_position.map(|p| p.saturating_sub(1)).unwrap_or(0);
            if running > 0 {
                Some(format!("Waiting for {running} local GPU job(s) to finish"))
            } else if ahead > 0 {
                Some(format!(
                    "Queued at position {} behind {ahead} local GPU job(s)",
                    queue_position.unwrap_or(ahead + 1)
                ))
            } else {
                Some("Queued for local GPU".into())
            }
        }
        NPhase::Starting => Some("Loading model weights onto local GPU".into()),
        NPhase::Serving => Some("Model loaded and serving requests".into()),
        NPhase::Stopping | NPhase::Releasing => Some("Releasing local GPU".into()),
        NPhase::Idle => None,
    };
    let queued_model = match s.ninfer.phase {
        NPhase::Queued => s.ninfer.queued_model.clone(),
        NPhase::Starting | NPhase::Serving => s
            .ninfer
            .switch_target_model
            .clone()
            .or_else(|| other_demanded_model(s)),
        NPhase::Stopping | NPhase::Releasing => s
            .ninfer
            .switch_target_model
            .clone()
            .or_else(|| s.ninfer.queued_model.clone()),
        NPhase::Idle if s.serve_wanted && !s.ninfer.catalog_models.is_empty() => {
            pick_demanded_model(s).or_else(|| s.ninfer.default_model.clone())
        }
        NPhase::Idle => None,
    };
    let estimated_start_at = estimate_ninfer_start_at(s, now_ts);
    let cmd = ArbiterCmd::Status {
        serve_wanted: s.serve_wanted,
        on_demand: d.config.on_demand_serving,
        phase,
        active_model: s.ninfer.active_model.clone(),
        queued_model,
        queue_position,
        reason,
        estimated_start_at,
    };
    if s.ninfer.last_pushed_status.as_ref() != Some(&cmd) {
        if let Some(a) = &s.arbiter {
            let _ = a.tx.send(cmd.clone());
        }
        s.ninfer.last_pushed_status = Some(cmd);
    }
}

fn start_ninfer(d: &Daemon, s: &mut State) {
    s.idle_since = None;
    let profile = s.profile_next(&d.config.profile);
    let host_cache = s.host_cache_next(d.config.host_context_mib);
    let model = if !s.ninfer.catalog_models.is_empty() {
        s.ninfer
            .queued_model
            .take()
            .or_else(|| s.ninfer.switch_target_model.take())
            .or_else(|| pick_demanded_model(s))
            .or_else(|| s.ninfer.default_model.clone())
    } else {
        s.ninfer.queued_model = None;
        s.ninfer.switch_target_model = None;
        None
    };
    s.ninfer.active_model = model.clone();
    s.ninfer.serving_since = None;
    s.ninfer.demand_idle_since = None;
    s.profile_current = profile.clone();
    s.host_cache_current = host_cache;
    s.switch_requested = false;
    s.switch_to_ninfer = false;
    s.restart_requested = false;
    s.ninfer.phase = NPhase::Starting;
    s.ninfer.failed = false;
    s.ninfer.draining = false;
    if let Some(a) = &s.arbiter {
        let _ = a.tx.send(ArbiterCmd::Start {
            model,
            profile,
            host_context_mib: host_cache,
        });
    }
    d.keep();
    eprintln!("gpu-switch: NInfer admitted, start sent");
}

/// NInfer is off the GPU only on a usable sample taken after it stopped that no longer lists its pid, whether or
/// not its pid is known; on a host without a card at once.
fn ninfer_off_gpu(d: &Daemon, s: &State) -> bool {
    match super::card::usable(d, s) {
        super::card::Usable::Card(card) if s.view.card.fresh_after(s.ninfer.stopped_at) => {
            card.is_none_or(|g| s.ninfer.host_pid.is_none_or(|pid| !g.lists(pid)))
        }
        _ => false,
    }
}

/// Compute pids on the card that belong to no job of ours and no NInfer,
/// minus idle graphics/compute clients (as tools/_gpu_card.py:22-30).
/// `except`: the candidate's own tree. No card, on a host without one: none.
pub(crate) fn foreign_busy(
    s: &State,
    card: Option<&crate::gpu::Sample>,
    except: &HashSet<u32>,
) -> usize {
    let Some(g) = card else { return 0 };
    let mut ours: HashSet<u32> = except.clone();
    for j in s.running() {
        ours.extend(s.tree(j.pid_host));
    }
    ours.extend(s.tree(s.ninfer.host_pid));
    let graphics: HashSet<u32> = g.graphics.iter().map(|(p, _)| *p).collect();
    g.compute
        .iter()
        .filter(|(_, memory)| *memory != Some(0))
        .map(|(p, _)| *p)
        .filter(|p| !ours.contains(p))
        .filter(|p| !(graphics.contains(p) && !g.computing.contains(p)))
        .count()
}

/// Card-wide VRAM in bytes reported as used by `nvmlDeviceGetMemoryInfo_v2` (`memory.used`,
/// excluding NVIDIA's `memory.reserved`) that is not accounted for by any process in
/// `sample.compute` or `sample.graphics`.
/// Falls back to `total - free` only when `memory_used` and `first_memory` are absent
/// (e.g. unit-test mocks). Returns `None` when memory telemetry is absent or any listed process
/// reports unavailable memory.
pub(crate) fn unattributed_vram_bytes(sample: &crate::gpu::Sample) -> Option<u64> {
    let used = sample
        .memory_used
        .or_else(|| sample.first_memory.map(|(_, _, used)| used))
        .or_else(|| sample.memory.map(|(total, free)| total.saturating_sub(free)))?;
    let mut attributed = 0u64;
    for (_, mem) in sample.processes() {
        let bytes = mem?;
        attributed = attributed.saturating_add(bytes);
    }
    Some(used.saturating_sub(attributed))
}

/// Updates the steady-state ambient unattributed VRAM baseline when no post-departure drain is active.
/// Only updates when the card is genuinely idle (no local running or stopping jobs, NInfer does not
/// own the card, and no compute processes are listed). Never lowers the baseline while jobs run,
/// because NVML per-process `usedGpuMemory` counts shared CUDA context/RM memory per process and
/// can drive `memory.used - sum(process_vram)` down toward 0 MiB during active compute.
fn update_ambient_unattributed_vram(s: &mut State, sample: &crate::gpu::Sample) {
    if s.departing_vram.is_some() {
        return;
    }
    let Some(unattr) = unattributed_vram_bytes(sample) else {
        return;
    };
    let has_stopping = s
        .jobs()
        .any(|j| j.state == JobState::Stopping && j.assigned_gpu.is_none());
    if s.running().next().is_none()
        && !has_stopping
        && !s.ninfer_owns()
        && sample.compute.is_empty()
    {
        s.ambient_unattributed_vram = Some(unattr);
    }
}

/// Host `(pid, birth)` identities currently owning an active `Queued` or `Running` job
/// (optionally excluding the job currently departing). Reusable worker processes (such as
/// `pytest` / `kernel_testing` multi-lease workers) that re-enter the queue are not exiting
/// and must not keep the post-departure drain gate open for the live-PID timeout.
fn active_job_identities(s: &State, exclude: Option<(Side, u64)>) -> HashSet<(u32, u64)> {
    let mut active = HashSet::new();
    for j in s.jobs() {
        if exclude == Some((j.side, j.id)) {
            continue;
        }
        let owns_live_pid = match j.state {
            JobState::Running => true,
            // For `gpu-run` jobs (`!j.is_lease()`), `pid_host` on a re-queued yielded/preempted
            // job is the previous turn's exiting child rather than a persistent queued worker.
            JobState::Queued => j.is_lease() || j.runs == 0,
            _ => false,
        };
        if !owns_live_pid {
            continue;
        }
        if let Some((pid, birth)) = j.pid_host.zip(j.process_started) {
            active.insert((pid, birth));
            if s.view.births.get(&pid) == Some(&birth) {
                for desc in crate::procs::job_tree(pid, &s.view.parents) {
                    if let Some(&desc_birth) = s.view.births.get(&desc) {
                        active.insert((desc, desc_birth));
                    }
                }
            }
        }
    }
    active
}

/// Starts or updates the post-departure unattributed-VRAM drain watch when a local GPU holder leaves.
fn record_departing_vram(
    d: &Daemon,
    s: &mut State,
    handle: String,
    departing: Option<(Side, u64)>,
    root: Option<(u32, u64)>,
    gpu_pids: &[(u32, u64)],
    now: Instant,
) {
    if !d.card.configured() {
        return;
    }
    d.want_sample();
    if d.config.departing_vram_drain_timeout_secs <= 0.0 {
        return;
    }
    let mut candidates: HashMap<u32, u64> = HashMap::new();
    if let Some((root_pid, root_birth)) = root {
        candidates.insert(root_pid, root_birth);
        for pid in crate::procs::job_tree(root_pid, &s.view.parents) {
            if let Some(&birth) = s.view.births.get(&pid) {
                candidates.insert(pid, birth);
            }
        }
    }
    for &(pid, birth) in gpu_pids {
        candidates.insert(pid, birth);
    }
    let active = active_job_identities(s, departing);
    let has_walk = !s.view.births.is_empty();
    let identities: HashMap<u32, u64> = candidates
        .into_iter()
        .filter(|&(pid, birth)| {
            !active.contains(&(pid, birth))
                && if has_walk {
                    match s.view.births.get(&pid) {
                        Some(&seen) => seen == birth,
                        None => crate::procs::started(pid) == Some(birth),
                    }
                } else {
                    crate::procs::started(pid) == Some(birth)
                }
        })
        .collect();
    let baseline_bytes = s.ambient_unattributed_vram.unwrap_or(0);
    match &mut s.departing_vram {
        Some(existing) => {
            existing.handle = handle;
            existing.departed_at = now;
            existing.identities.extend(identities);
            existing
                .identities
                .retain(|pid, birth| !active.contains(&(*pid, *birth)));
            if existing.identities.is_empty() {
                existing.all_exited_at.get_or_insert(now);
            } else {
                existing.all_exited_at = None;
            }
            existing.baseline_bytes = existing.baseline_bytes.min(baseline_bytes);
        }
        None => {
            let all_exited_at = identities.is_empty().then_some(now);
            s.departing_vram = Some(super::state::DepartingVram {
                handle,
                departed_at: now,
                identities,
                all_exited_at,
                baseline_bytes,
            });
        }
    }
}

/// Reconciles any active post-departure unattributed-VRAM watch against the current card sample and
/// process walk. Only clears on a sample begun after `departed_at` (or on cardless/lost hosts or
/// once bounded drain timeouts expire).
pub(crate) fn reconcile_departing_vram(d: &Daemon, s: &mut State, now: Instant) {
    if s.departing_vram.is_none() {
        return;
    }
    if d.config.departing_vram_drain_timeout_secs <= 0.0 {
        s.departing_vram = None;
        return;
    }
    let active = active_job_identities(s, None);
    if !active.is_empty() {
        if let Some(dep) = s.departing_vram.as_mut() {
            dep.identities
                .retain(|pid, birth| !active.contains(&(*pid, *birth)));
            if dep.identities.is_empty() {
                dep.all_exited_at.get_or_insert(now);
            }
        }
    }
    let (departed_at, baseline_bytes) = {
        let dep = s.departing_vram.as_ref().expect("checked");
        (dep.departed_at, dep.baseline_bytes)
    };
    let sample = match super::card::usable(d, s) {
        super::card::Usable::Card(None) | super::card::Usable::Lost(_) => {
            s.departing_vram = None;
            return;
        }
        super::card::Usable::Unanswered(_) => return,
        super::card::Usable::Card(Some(sample)) => {
            if !s.view.card.fresh_after(Some(departed_at)) {
                return;
            }
            sample.clone()
        }
    };
    let Some(unattr) = unattributed_vram_bytes(&sample) else {
        s.departing_vram = None;
        return;
    };
    let excess = unattr.saturating_sub(baseline_bytes);
    if excess <= d.config.departing_vram_slack_bytes {
        s.departing_vram = None;
        update_ambient_unattributed_vram(s, &sample);
        return;
    }
    let has_walk = !s.view.births.is_empty();
    let births = &s.view.births;
    let dep = s.departing_vram.as_mut().expect("checked");
    dep.identities.retain(|pid, birth| {
        !active.contains(&(*pid, *birth))
            && if has_walk {
                births.get(pid) == Some(birth)
            } else {
                crate::procs::started(*pid) == Some(*birth)
            }
    });
    if dep.identities.is_empty() {
        let exited_at = *dep.all_exited_at.get_or_insert(now);
        let post_exit_limit = secs(
            d.config
                .departing_vram_post_exit_timeout_secs
                .min(d.config.departing_vram_drain_timeout_secs),
        );
        if now.saturating_duration_since(exited_at) >= post_exit_limit {
            eprintln!(
                "gpu-switch: {} of unattributed GPU VRAM persisted {:.1}s after {} exited; adopting as baseline and releasing admission gate",
                mib(excess),
                now.saturating_duration_since(exited_at).as_secs_f64(),
                dep.handle
            );
            s.ambient_unattributed_vram = Some(unattr);
            s.departing_vram = None;
            return;
        }
    }
    let drain_limit = secs(d.config.departing_vram_drain_timeout_secs);
    if now.saturating_duration_since(dep.departed_at) >= drain_limit {
        let mut live: Vec<u32> = dep.identities.keys().copied().collect();
        live.sort_unstable();
        eprintln!(
            "gpu-switch: {} of unattributed GPU VRAM still present {:.1}s after {} left (live pids: {:?}); releasing admission gate",
            mib(excess),
            now.saturating_duration_since(dep.departed_at).as_secs_f64(),
            dep.handle,
            live
        );
        s.departing_vram = None;
    }
}

/// Called from the poller after applying a card sample and fresh process walk.
pub(crate) fn observe_unattributed_vram(
    d: &Daemon,
    s: &mut State,
    sample: &crate::gpu::Sample,
    now: Instant,
) {
    reconcile_departing_vram(d, s, now);
    if s.departing_vram.is_none() && s.view.card.fresh_after(s.left_gpu_at) {
        update_ambient_unattributed_vram(s, sample);
    }
}

/// Returns a human-readable wait reason when a recently departed local GPU holder still leaves
/// unattributed VRAM above baseline on `card`, blocking exclusive admission/promotion.
pub(crate) fn departing_vram_wait(
    d: &Daemon,
    s: &State,
    card: Option<&crate::gpu::Sample>,
) -> Option<String> {
    let dep = s.departing_vram.as_ref()?;
    let sample = card?;
    let unattr = unattributed_vram_bytes(sample)?;
    let excess = unattr.saturating_sub(dep.baseline_bytes);
    if excess <= d.config.departing_vram_slack_bytes {
        return None;
    }
    if dep.identities.is_empty() {
        Some(format!(
            "waiting for {} of unattributed GPU VRAM to drain after {} left",
            mib(excess),
            dep.handle
        ))
    } else {
        let mut pids: Vec<u32> = dep.identities.keys().copied().collect();
        pids.sort_unstable();
        let pid_list = pids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        Some(format!(
            "waiting for {} of unattributed GPU VRAM to drain after {} left (exiting pid {pid_list})",
            mib(excess),
            dep.handle
        ))
    }
}

/// Outcome of checking VRAM room for a shared candidate.
struct RoomCheck {
    admitted: Result<(), String>,
    /// True when `need` exceeds the VRAM left by foreign GPU processes even if all running managed jobs exited.
    blocked_by_foreign: bool,
}

/// The room rule against the running jobs and any foreign GPU compute processes (see room.rs), on the usable
/// sample `card`; on a host without a card, admit. When foreign compute processes occupy the card or unattributed
/// VRAM is draining after a departure, a shared job is not alone and must fit in the remaining free VRAM even with
/// zero managed jobs running.
fn room_for(
    d: &Daemon,
    s: &State,
    card: Option<&crate::gpu::Sample>,
    need: u64,
    foreign: usize,
) -> RoomCheck {
    if s.running().next().is_none() && foreign == 0 && departing_vram_wait(d, s, card).is_none() {
        return RoomCheck { admitted: Ok(()), blocked_by_foreign: false };
    }
    check_room(s, card, need, foreign, None)
}

pub(super) fn replacement_fits(s: &State, card: Option<&crate::gpu::Sample>, party: Party, bytes: u64) -> bool {
    check_room(s, card, 0, 0, Some((party, bytes))).admitted.is_ok()
}

fn check_room(
    s: &State, card: Option<&crate::gpu::Sample>, need: u64, foreign: usize,
    replacement: Option<(Party, u64)>,
) -> RoomCheck {
    let Some(g) = card else {
        return RoomCheck {
            admitted: Ok(()),
            blocked_by_foreign: false,
        };
    };
    let Some((total, free)) = g.memory else {
        return RoomCheck {
            admitted: Err("waiting for a GPU sample".into()),
            blocked_by_foreign: false,
        };
    };
    let mut parties: HashMap<Party, Holder> = HashMap::new();
    for j in s.running() {
        if j.retention.is_some() {
            // Only card-wide actual free memory accounts for retained VRAM.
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
        for (pid, mem) in &g.compute {
            if tree.contains(pid) {
                match mem {
                    Some(m) => actual += m,
                    // tools/_gpu_card.py:79-80: unverifiable means no.
                    None => {
                        return RoomCheck {
                            admitted: Err("GPU memory of a running job cannot be verified".into()),
                            blocked_by_foreign: false,
                        }
                    }
                }
            }
        }
        let holder = parties.entry(j.party()).or_insert(Holder {
            declared: 0,
            actual: Some(0),
        });
        let reservation = match &replacement {
            Some((party, bytes)) if *party == j.party() => *bytes,
            _ => j.join_reservation(),
        };
        holder.declared = holder.declared.max(reservation);
        holder.actual = holder.actual.map(|a| a + actual);
    }
    let others: Vec<Holder> = parties.into_values().collect();
    let used = total.saturating_sub(free);
    let avail_signed = room::available(total, used, &others);
    let fits = if foreign > 0 || others.is_empty() {
        avail_signed >= need as i128
    } else {
        room::admits(total, used, &others, false, need)
    };
    if fits {
        return RoomCheck {
            admitted: Ok(()),
            blocked_by_foreign: false,
        };
    }
    let avail = avail_signed.max(0) as u64;
    let has_unattr = others.iter().any(|h| h.actual.is_none());
    let attr_actual: u64 = others
        .iter()
        .filter_map(|h| h.actual)
        .fold(0u64, u64::saturating_add);
    let free_without_managed = total.saturating_sub(used.saturating_sub(attr_actual));
    let blocked_by_foreign = foreign > 0 && !has_unattr && need > free_without_managed;
    let why = match (others.len(), foreign) {
        (0, 0) => match &s.departing_vram {
            Some(dep) => format!(
                "waiting for {} of VRAM while unattributed VRAM drains after {} left: {} available",
                mib(need),
                dep.handle,
                mib(avail)
            ),
            None => format!(
                "waiting for {} of VRAM: {} available",
                mib(need),
                mib(avail)
            ),
        },
        (0, n) => format!(
            "waiting for {} of VRAM beside {n} foreign GPU process(es): {} available",
            mib(need),
            mib(avail)
        ),
        (m, 0) => format!(
            "waiting for {} of VRAM beside {m} job(s): {} available",
            mib(need),
            mib(avail)
        ),
        (m, n) => format!(
            "waiting for {} of VRAM beside {m} job(s) and {n} foreign GPU process(es): {} available",
            mib(need),
            mib(avail)
        ),
    };
    RoomCheck {
        admitted: Err(why),
        blocked_by_foreign,
    }
}

/// Checks whether a ready shared job (`need`) fits on the card while still leaving enough VRAM for
/// unparked preparing shared places ahead of it (`preparing_vram`). On a cardless host, admits.
/// When `backfill_fits` is true and the currently running jobs already leave less VRAM than
/// `preparing_vram` (so the preparing place must wait for the running jobs anyway), EASY backfill
/// within the running horizon is allowed because it adds zero delay to the preparing place.
fn fits_beside_preparing_shared(
    s: &State,
    card: Option<&crate::gpu::Sample>,
    need: u64,
    preparing_vram: u64,
    backfill_fits: bool,
) -> Result<(), String> {
    if preparing_vram == 0 {
        return Ok(());
    }
    let Some(g) = card else {
        return Ok(());
    };
    let Some((total, free)) = g.memory else {
        return Err("waiting for a GPU sample".into());
    };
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
        for (pid, mem) in &g.compute {
            if tree.contains(pid) {
                match mem {
                    Some(m) => actual += m,
                    None => {
                        return Err("GPU memory of a running job cannot be verified".into());
                    }
                }
            }
        }
        let holder = parties.entry(j.party()).or_insert(Holder {
            declared: 0,
            actual: Some(0),
        });
        holder.declared = holder.declared.max(j.join_reservation());
        holder.actual = holder.actual.map(|a| a + actual);
    }
    let others: Vec<Holder> = parties.into_values().collect();
    let used = total.saturating_sub(free);
    let avail = room::available(total, used, &others);
    if avail >= need.saturating_add(preparing_vram) as i128
        || (backfill_fits && avail < preparing_vram as i128)
    {
        Ok(())
    } else {
        Err("waiting behind a shared job preparing for the GPU".into())
    }
}

fn mib(b: u64) -> String {
    format!("{} MiB", b >> 20)
}

/// Formats an idle dwell duration for status / wait messages.
fn format_dwell(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if (secs - secs.round()).abs() < 1e-6 {
        format!("{}s", secs.round() as u64)
    } else {
        format!("{secs:.1}s")
    }
}

/// Hard idle blockers: anything active, wanted, queued (non-idle), lost card, or foreign GPU compute.
/// When present, the GPU is not idle, `State::idle_since` resets, and preparing idle-only places are revoked.
fn idle_hard_blocker(d: &Daemon, s: &State) -> Option<(Wait, Option<Blocker>)> {
    if let super::card::Usable::Lost(text) = super::card::usable(d, s) {
        return Some((Wait::Event(text), None));
    }
    if s.serve_wanted || s.ninfer.phase != NPhase::Idle || s.switch_to_ninfer {
        let why = if s.ninfer_owns() {
            "idle-only: NInfer holds the GPU"
        } else if s.switch_to_ninfer {
            "idle-only: the GPU is switching to NInfer"
        } else {
            "idle-only: NInfer serving is enabled"
        };
        return Some((
            Wait::Event(why.into()),
            Holders::blocker(BlockerKind::Ninfer, &[]),
        ));
    }
    let running: Vec<&Job> = s
        .jobs()
        .filter(|j| matches!(j.state, JobState::Running | JobState::Stopping) && !j.is_external())
        .collect();
    if !running.is_empty() {
        let exclusive_shares: Vec<String> = running
            .iter()
            .filter(|j| j.mode() == Mode::Exclusive)
            .map(|j| j.share.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let all_shares: Vec<String> = running
            .iter()
            .map(|j| j.share.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let blocker = if !exclusive_shares.is_empty() {
            Holders::blocker(BlockerKind::ExclusiveRunning, &exclusive_shares)
        } else {
            Holders::blocker(BlockerKind::VramRoom, &all_shares)
        };
        return Some((
            Wait::Event(format!(
                "idle-only: waiting for {} job(s) on the GPU to finish",
                running.len()
            )),
            blocker,
        ));
    }
    let normal_queued: Vec<&Job> = s
        .jobs()
        .filter(|j| {
            j.state == JobState::Queued
                && !j.spec.idle_only
                && super::external::local_eligible(s, j)
        })
        .collect();
    if !normal_queued.is_empty() {
        let shares: Vec<String> = normal_queued
            .iter()
            .map(|j| j.share.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        return Some((
            Wait::Event(format!(
                "idle-only: waiting for {} normal queued job(s)",
                normal_queued.len()
            )),
            Holders::blocker(BlockerKind::PreparingAhead, &shares),
        ));
    }
    if let super::card::Usable::Card(card) = super::card::usable(d, s) {
        if s.view.card.fresh_after(s.left_gpu_at) {
            let n = foreign_busy(s, card, &HashSet::new());
            if n > 0 {
                return Some((
                    Wait::Card(format!(
                        "idle-only: waiting for {n} foreign GPU process(es) to exit"
                    )),
                    None,
                ));
            }
        }
    }
    None
}

/// Soft idle blockers: the card has not yet answered or has not produced a sample newer than the last departure.
/// Prevents starting/completing idle dwell without spuriously revoking an already-preparing place.
fn idle_card_pending(d: &Daemon, s: &State) -> Option<String> {
    match super::card::usable(d, s) {
        super::card::Usable::Unanswered(text) => Some(text),
        super::card::Usable::Card(_) if !s.view.card.fresh_after(s.left_gpu_at) => {
            Some("waiting for a GPU sample after the last job left".into())
        }
        super::card::Usable::Card(card) => departing_vram_wait(d, s, card),
        super::card::Usable::Lost(_) => None,
    }
}

/// Immediately revokes every queued local idle-only place that was already told to prepare
/// (leaving external-targeted idle-only places intact so local GPU work does not disrupt remote
/// idle fillers) so its client aborts CPU prep and releases host memory at once.
fn revoke_idle_places(d: &Daemon, s: &mut State, reason: String) -> bool {
    let doomed: Vec<(Side, u64)> = s
        .jobs()
        .filter(|j| {
            j.state == JobState::Queued
                && j.spec.idle_only
                && j.place
                    .as_ref()
                    .is_some_and(|p| p.told() && !p.is_external_prepared())
        })
        .map(|j| (j.side, j.id))
        .collect();
    if doomed.is_empty() {
        return false;
    }
    let why = format!("idle-only place revoked: {reason}");
    for (side, id) in doomed {
        if let Some(job) = s.job_mut(side, id) {
            job.send_client(crate::protocol::ClientMsg::Revoked {
                revoked: why.clone(),
            });
            if matches!(job.conn, Conn::Client(_)) {
                super::control::hang_up(job);
            } else if matches!(job.conn, Conn::MuxClient { .. }) {
                job.conn = Conn::Client(tokio::sync::mpsc::unbounded_channel().0);
            }
            eprintln!("gpu-switch: revoking idle-only place {}: {why}", job.handle);
        }
        end_job(d, s, side, id, JobState::Cancelled, why.clone());
    }
    true
}

/// Immediately revokes any told external-targeted `--idle-only` place whose prepared external GPU
/// is now in `blocked_gpus` (normal job arrived, active job started, or GPU left `Ready`).
fn revoke_external_idle_places(
    d: &Daemon,
    s: &mut State,
    blocked_gpus: &std::collections::BTreeSet<String>,
) -> bool {
    if blocked_gpus.is_empty() {
        return false;
    }
    let doomed: Vec<(Side, u64, String)> = s
        .jobs()
        .filter_map(|j| {
            if j.state != JobState::Queued || !j.spec.idle_only {
                return None;
            }
            let place = j.place.as_ref().filter(|p| p.told() && p.is_external_prepared())?;
            let gid = place.prepared_gpu_hint()?;
            blocked_gpus
                .contains(gid)
                .then(|| (j.side, j.id, gid.to_string()))
        })
        .collect();
    if doomed.is_empty() {
        return false;
    }
    for (side, id, gid) in doomed {
        let why = format!("idle-only place revoked: external GPU {gid} is no longer idle");
        if let Some(job) = s.job_mut(side, id) {
            job.send_client(crate::protocol::ClientMsg::Revoked {
                revoked: why.clone(),
            });
            if matches!(job.conn, Conn::Client(_)) {
                super::control::hang_up(job);
            } else if matches!(job.conn, Conn::MuxClient { .. }) {
                job.conn = Conn::Client(tokio::sync::mpsc::unbounded_channel().0);
            }
            eprintln!("gpu-switch: revoking external idle-only place {}: {why}", job.handle);
        }
        end_job(d, s, side, id, JobState::Cancelled, why);
    }
    true
}

fn admit(d: &Daemon, s: &mut State, side: Side, id: u64, now: Instant) {
    s.idle_since = None;
    let Some(job) = s.job_mut(side, id) else {
        return;
    };
    job.assigned_gpu = None;
    if let Some(place) = &mut job.place {
        place.clear_prepared_target();
    }
    job.state = JobState::Running;
    job.started_at = Some(now_unix());
    job.runs += 1;
    job.admitted_at = Some(now);
    job.timing
        .get_or_insert_with(Default::default)
        .begin(monotonic_ns());
    job.police = Police::default();
    job.settled_vram = None;
    job.gpu_start = job.spec.startup.map(|plan| super::gpu_start::Phase::new(plan.vram));
    job.main_phase_started_at = job.gpu_start.is_none().then_some(now);
    job.run_telem_baseline_secs = job.telemetry.summary().map_or(0.0, |s| s.seconds);
    job.gpu_processes = Vec::new();
    job.terminal_status = None;
    job.shutdown = None;
    job.yield_sent = false;
    job.reason = None;
    job.blocker = None;
    job.requeued = false;
    job.cached_terminal_json = None;
    job.go();
    d.keep();
    eprintln!("gpu-switch: job {} admitted", job.handle);
}

fn admit_external(d: &Daemon, s: &mut State, side: Side, id: u64, gpu_id: String, now: Instant) {
    let Some(assignment) = s.external_gpus.get_mut(&gpu_id).map(|g| {
        g.idle_since = None;
        g.assignment()
    }) else {
        return;
    };
    let (handle, mode, vram, agent_id) = {
        let Some(job) = s.job_mut(side, id) else {
            return;
        };
        job.assigned_gpu = Some(gpu_id.clone());
        if let Some(place) = &mut job.place {
            place.clear_prepared_target();
        }
        job.state = JobState::Running;
        job.started_at = Some(now_unix());
        job.runs += 1;
        job.admitted_at = Some(now);
        job.timing
            .get_or_insert_with(Default::default)
            .begin(monotonic_ns());
        job.police = Police::default();
        job.settled_vram = None;
        job.gpu_start = None;
        job.main_phase_started_at = Some(now);
        job.run_telem_baseline_secs = job.telemetry.summary().map_or(0.0, |s| s.seconds);
        job.gpu_processes = Vec::new();
        job.terminal_status = None;
        job.shutdown = None;
        job.yield_sent = false;
        job.reason = None;
        job.blocker = None;
        job.requeued = false;
        job.cached_terminal_json = None;
        job.go_with(Some(assignment));
        (
            job.handle.clone(),
            job.spec.mode,
            job.reserved_vram(),
            job.spec.agent_id.clone(),
        )
    };
    let admitted_ts = now_unix();
    super::external::notify_assigned(s, &gpu_id, &handle, mode, vram);
    super::rental_gov::on_external_job_admitted(
        d,
        s,
        side,
        &gpu_id,
        agent_id.as_deref(),
        admitted_ts,
    );
    s.rentals.on_job_admitted(&gpu_id, admitted_ts);
    super::persist::save_rentals(d, s);
    d.keep();
    eprintln!("gpu-switch: job {handle} admitted on external GPU {gpu_id}");
}

/// True when the local GPU has no known blocker for `job` and is only waiting for a brief
/// post-departure or startup NVML sample confirmation (`!fresh_after(left_gpu_at)`). Prevents
/// Pass 3 from immediately spilling a `prefer_local` job onto a paid external GPU during the
/// short NVML settle window after a local job exits.
fn local_sample_pending_for(d: &Daemon, s: &State, job: &Job) -> bool {
    if !super::external::local_eligible(s, job) {
        return false;
    }
    if s.ninfer_owns() || (s.switch_to_ninfer && s.ninfer.phase == NPhase::Queued) {
        return false;
    }
    let waiting_for_sample = match super::card::usable(d, s) {
        super::card::Usable::Card(Some(card)) => {
            !s.view.card.fresh_after(s.left_gpu_at)
                || departing_vram_wait(d, s, Some(card)).is_some()
        }
        super::card::Usable::Unanswered(reason) => reason == "waiting for a GPU sample",
        super::card::Usable::Card(None) | super::card::Usable::Lost(_) => false,
    };
    if !waiting_for_sample {
        return false;
    }
    match job.mode() {
        Mode::Exclusive => s.running().next().is_none(),
        Mode::Shared => !s.running().any(|r| r.mode() == Mode::Exclusive),
    }
}

/// Scans waiting admissible jobs in line order and assigns eligible external-capable jobs to matching free
/// external GPUs. When `prefer_external_only` is true (Pass 1, before local admission), assigns any
/// local-ineligible job (`!allow_local` or `local_hardware_match.is_err()`) onto any matching external GPU
/// without requiring `prefer_external` or `prefer_busy`, and assigns local-eligible `prefer_external` jobs
/// onto `prefer_busy` external GPUs. When false (Pass 3, after local admission), spills any remaining
/// `allow_external` job onto any matching free external GPU.
fn admit_external_pass(d: &Daemon, s: &mut State, now: Instant, prefer_external_only: bool) {
    if s.external_gpus.is_empty() {
        return;
    }
    let line = s.line();
    for (_, entry) in line {
        let Entry::Job(side, id) = entry else {
            continue;
        };
        let picked = {
            let Some(job) = s.job(side, id) else {
                continue;
            };
            if job.state != JobState::Queued
                || !job.admissible()
                || job.detached().is_some()
                || job.spec.idle_only
                || !job.allows_external()
            {
                continue;
            }
            let can_run_local = super::external::local_eligible(s, job);
            if prefer_external_only && can_run_local && !job.prefers_external() {
                continue;
            }
            if !prefer_external_only
                && can_run_local
                && !job.prefers_external()
                && local_sample_pending_for(d, s, job)
            {
                continue;
            }
            let prefer_busy_only = prefer_external_only && can_run_local;
            super::external::pick_external_gpu(s, job, prefer_busy_only)
        };
        if let Some(gpu_id) = picked {
            admit_external(d, s, side, id, gpu_id, now);
        }
    }
}

/// Pass 4: assigns queued admissible `--idle-only --allow-external` filler jobs onto free,
/// dwelled external GPUs that have 0 running jobs and no normal waiters.
fn admit_external_idle_pass(d: &Daemon, s: &mut State, now: Instant) {
    if s.external_gpus.is_empty() {
        return;
    }
    let line = s.line();
    for (_, entry) in line {
        let Entry::Job(side, id) = entry else {
            continue;
        };
        let picked = {
            let Some(job) = s.job(side, id) else {
                continue;
            };
            if job.state != JobState::Queued
                || !job.admissible()
                || job.detached().is_some()
                || !job.spec.idle_only
                || !job.allows_external()
            {
                continue;
            }
            super::external::pick_external_gpu_for_idle(s, job, now, d.config.idle_only_dwell_secs)
        };
        if let Some(gpu_id) = picked {
            admit_external(d, s, side, id, gpu_id, now);
        }
    }
}

/// The running jobs as admission weighs them, recomputed after each admission.
struct Holders {
    count: usize,
    exclusive: bool,
    /// The shares of every running job, and of the running exclusive jobs.
    shares: Vec<String>,
    exclusive_shares: Vec<String>,
}

impl Holders {
    fn of(s: &State) -> Holders {
        let shares = |exclusive_only: bool| {
            s.running()
                .filter(|j| !exclusive_only || j.mode() == Mode::Exclusive)
                .map(|j| j.share.clone())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect()
        };
        Holders {
            count: s.running().count(),
            exclusive: s.running().any(|j| j.mode() == Mode::Exclusive),
            shares: shares(false),
            exclusive_shares: shares(true),
        }
    }
    fn blocker(kind: BlockerKind, shares: &[String]) -> Option<Blocker> {
        Some(Blocker {
            kind,
            shares: shares.to_vec(),
        })
    }
}

/// Admit fitting jobs in line order. A blocked waiter does not prevent a later
/// shared job from using spare capacity within the running workload's remaining
/// horizon. An admitted exclusive remains exclusive. When the GPU is free
/// (`running == 0`) and earlier entries in the line are not yet ready, the next
/// already-ready non-idle entry in line order takes the GPU immediately while the
/// unready entries keep their places at the head of the line. While the GPU is
/// already busy (`running > 0`), unparked unready places still enforce line
/// barriers (an unparked exclusive place enforces the EASY backfill horizon; an
/// unparked shared place reserves its VRAM against crowding by later shared jobs).
#[cfg(test)]
fn schedule(d: &Daemon, s: &mut State) {
    schedule_at(d, s, Instant::now());
}

fn schedule_at(d: &Daemon, s: &mut State, now: Instant) {
    reconcile_departing_vram(d, s, now);
    if s.departing_vram.is_none() && s.view.card.fresh_after(s.left_gpu_at) {
        if let super::card::Usable::Card(Some(sample)) = super::card::usable(d, s) {
            let sample = sample.clone();
            update_ambient_unattributed_vram(s, &sample);
        }
    }
    if s.restart_drain.is_some() {
        return;
    }
    admit_members(d, s, now);
    super::external::update_external_idle_clocks(s, now);
    let untold = super::preparation::tell(d, s, now);
    // Pass 1: assign prefer_external jobs to free prefer_busy external GPUs before local admission.
    admit_external_pass(d, s, now, true);
    // Pass 2: normal local GPU admission for allow_local jobs.
    if admit_pass(d, s, now, &untold, true) {
        if s.running().next().is_none() {
            let untold = super::preparation::tell(d, s, now);
            admit_pass(d, s, now, &untold, false);
        } else {
            admit_pass(d, s, now, &untold, false);
        }
    }
    // Pass 3: spill any remaining allow_external jobs onto still-free matching external GPUs.
    admit_external_pass(d, s, now, false);
    // Pass 4: fill free dwelled external GPUs (with no normal waiters) using `--idle-only` jobs.
    admit_external_idle_pass(d, s, now);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StallTick {
    Preserve,
    ResetAll,
    Evaluate,
}

fn admit_pass(
    d: &Daemon,
    s: &mut State,
    now: Instant,
    untold: &HashMap<(Side, u64), Blocker>,
    check_stall: bool,
) -> bool {
    let line = s.line();
    let switching = s.switch_to_ninfer && s.ninfer.phase == NPhase::Queued;
    let fixed = if s.ninfer_owns() {
        Some("NInfer holds the GPU; NOT running until 'gpu-run switch-gpu'")
    } else if switching {
        Some("the GPU is switching to NInfer; NOT running until 'gpu-run switch-gpu'")
    } else {
        None
    };
    let stall_limit = d.config.preparation_stall_secs;
    let stall_tick = if !check_stall {
        StallTick::Preserve
    } else if fixed.is_some() || matches!(super::card::usable(d, s), super::card::Usable::Lost(_))
    {
        StallTick::ResetAll
    } else if matches!(super::card::usable(d, s), super::card::Usable::Card(_))
        && s.view.card.fresh_after(s.left_gpu_at)
    {
        StallTick::Evaluate
    } else {
        StallTick::Preserve
    };
    let ninfer = || Holders::blocker(BlockerKind::Ninfer, &[]);
    let mut reasons: Vec<(Entry, Wait, Option<Blocker>)> = Vec::new();
    // Why every later entry waits once one is reached that holds the line.
    let mut blocked = s.ninfer_owns().then(ninfer);
    // What the first un-admitted entry waits for (keeps later exclusive entries in line order).
    let mut exclusive_ahead: Option<Option<Blocker>> = None;
    // What the first managed-blocked entry waits for (enforces backfill horizon on later shared jobs).
    // Entries blocked by a foreign GPU compute process do not set this, so fitting shared jobs skip them
    // instead of idling the GPU while the unmanaged foreign process runs.
    let mut shared_horizon: Option<Option<Blocker>> = None;
    let mut ready_exclusive_ahead = false;
    let mut ready_shared_horizon = false;
    let mut stalled_ahead = false;
    let mut prep_blocking_exclusives: Vec<(Side, u64)> = Vec::new();
    let mut prep_blocking_shared_vram: Vec<(Side, u64)> = Vec::new();
    let mut prep_blocking_shared_overflow: Vec<(Side, u64)> = Vec::new();
    let mut prep_empty_gpu_local: Vec<(Side, u64)> = Vec::new();
    let mut has_untold_local_waiter = false;
    let mut actively_blocking: HashSet<(Side, u64)> = HashSet::new();
    let mut preparing_shared_vram = 0u64;
    let mut preparing_shared_blocker: Option<Blocker> = None;
    let mut preparing_shared_parties: HashSet<Party> = HashSet::new();
    let known_card_total = s.view.card.sample().and_then(|c| c.memory.map(|(tot, _)| tot));
    let mut holders = Holders::of(s);
    for (pos, (_, entry)) in line.iter().enumerate() {
        if let Entry::Job(side, id) = *entry {
            if let Some(job) = s.job(side, id) {
                let local_incompatible = if !job.allows_local() {
                    Some(None)
                } else if let Err(why) = super::external::local_hardware_match(s, job) {
                    Some(Some(why))
                } else {
                    None
                };
                if let Some(hw_err) = local_incompatible {
                    if let Some(place) = job.place.as_ref().filter(|_| !job.admissible()) {
                        let reason = Wait::Event(place.reason(pos + 1));
                        reasons.push((*entry, reason, untold.get(&(side, id)).cloned()));
                    } else if job.detached().is_some() {
                        reasons.push((
                            *entry,
                            Wait::Event(
                                "waiting for its client to come back after gpu-switch restarted"
                                    .into(),
                            ),
                            None,
                        ));
                    } else if job.allows_external() {
                        reasons.push((
                            *entry,
                            Wait::Event(super::external::external_wait_reason(s, job)),
                            None,
                        ));
                    } else {
                        reasons.push((
                            *entry,
                            Wait::Event(format!(
                                "local GPU incompatible: {}",
                                hw_err.unwrap_or_else(|| "local execution disallowed".into())
                            )),
                            None,
                        ));
                    }
                    continue;
                }
            }
            if let Some(job) = s.job(side, id).filter(|j| !j.admissible()) {
                if let Some(place) = job.place.as_ref() {
                    if job.spec.idle_only && !place.told() {
                        let (reason, blocker) = if let Some((why, blocker)) = idle_hard_blocker(d, s) {
                            (why, blocker)
                        } else if let Some(why) = idle_card_pending(d, s) {
                            (Wait::Card(why), None)
                        } else {
                            let dwell = secs(
                                job.spec
                                    .idle_dwell_secs
                                    .unwrap_or(d.config.idle_only_dwell_secs),
                            );
                            let dwelled = s
                                .idle_since
                                .is_some_and(|since| now.saturating_duration_since(since) >= dwell);
                            if !dwelled {
                                (
                                    Wait::Event(format!(
                                        "idle-only: waiting for GPU to stay idle for {}",
                                        format_dwell(dwell)
                                    )),
                                    None,
                                )
                            } else {
                                (
                                    Wait::Event(place.reason(pos + 1)),
                                    untold.get(&(side, id)).cloned(),
                                )
                            }
                        };
                        reasons.push((*entry, reason, blocker));
                        continue;
                    }
                    if !job.spec.idle_only {
                        if !place.told() {
                            if job.detached().is_none() {
                                has_untold_local_waiter = true;
                            }
                        } else if !place.parked
                            && !place.stalled
                            && !place.is_external_prepared()
                        {
                            prep_empty_gpu_local.push((side, id));
                        }
                    }
                    if place.stalled {
                        stalled_ahead = true;
                    } else if !job.spec.idle_only && !place.parked && (place.told() || !stalled_ahead) {
                        match job.mode() {
                            Mode::Exclusive => {
                                let usable_card = if s.view.card.fresh_after(s.left_gpu_at) {
                                    match super::card::usable(d, s) {
                                        super::card::Usable::Card(Some(card)) => Some(card),
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                let foreign_blocked = usable_card.is_some_and(|card| {
                                    foreign_busy(s, Some(card), &s.tree(job.pid_host)) > 0
                                });
                                if place.told() && !foreign_blocked {
                                    prep_blocking_exclusives.push((side, id));
                                }
                                if exclusive_ahead.is_none() || shared_horizon.is_none() {
                                    let ahead_blocker = Holders::blocker(
                                        BlockerKind::ExclusiveAhead,
                                        &[job.share.clone()],
                                    );
                                    if exclusive_ahead.is_none() {
                                        exclusive_ahead = Some(ahead_blocker.clone());
                                    }
                                    if shared_horizon.is_none() && !foreign_blocked {
                                        shared_horizon = Some(ahead_blocker);
                                    }
                                }
                            }
                            Mode::Shared => {
                                if exclusive_ahead.is_none() {
                                    exclusive_ahead = Some(Holders::blocker(
                                        BlockerKind::PreparingAhead,
                                        &[job.share.clone()],
                                    ));
                                }
                                let pvram = job.reserved_vram();
                                if pvram > 0 && preparing_shared_parties.insert(job.party()) {
                                    if known_card_total.is_none_or(|tot| {
                                        preparing_shared_vram.saturating_add(pvram) <= tot
                                    }) {
                                        preparing_shared_vram =
                                            preparing_shared_vram.saturating_add(pvram);
                                        if place.told() {
                                            prep_blocking_shared_vram.push((side, id));
                                        }
                                        if preparing_shared_blocker.is_none() {
                                            preparing_shared_blocker = Holders::blocker(
                                                BlockerKind::PreparingAhead,
                                                &[job.share.clone()],
                                            );
                                        }
                                    } else {
                                        if place.told() {
                                            prep_blocking_shared_overflow.push((side, id));
                                            prep_blocking_shared_vram.push((side, id));
                                        }
                                        if shared_horizon.is_none() {
                                            shared_horizon = Some(Holders::blocker(
                                                BlockerKind::PreparingAhead,
                                                &[job.share.clone()],
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let reason = Wait::Event(place.reason(pos + 1));
                    reasons.push((*entry, reason, untold.get(&(side, id)).cloned()));
                    continue;
                }
            }
        }
        let is_idle_only = matches!(
            *entry,
            Entry::Job(side, id) if s.job(side, id).is_some_and(|j| j.spec.idle_only)
        );
        let behind = || match (fixed, is_idle_only) {
            (Some(_), true) => "idle-only: NInfer holds the GPU".to_string(),
            (Some(t), false) => t.to_string(),
            (None, _) => format!("position {} in line", pos + 1),
        };
        // Every entry asks the card at its verdict; a lost card's text comes before every other reason. Decide on a
        // usable sample newer than the last departure, or a fast successor could be admitted beside processes the
        // sample never saw.
        let card = match (super::card::usable(d, s), blocked.clone()) {
            (super::card::Usable::Lost(text), _) => {
                reasons.push((*entry, Wait::Event(text), None));
                continue;
            }
            (_, Some(blocker)) => {
                reasons.push((*entry, Wait::Event(behind()), blocker));
                continue;
            }
            (super::card::Usable::Unanswered(text), None) => {
                reasons.push((*entry, Wait::Card(text), None));
                blocked = Some(None);
                continue;
            }
            (super::card::Usable::Card(_), None) if !s.view.card.fresh_after(s.left_gpu_at) => {
                reasons.push((
                    *entry,
                    Wait::Card("waiting for a GPU sample after the last job left".into()),
                    None,
                ));
                blocked = Some(None);
                continue;
            }
            (super::card::Usable::Card(card), None) => card,
        };
        let running = holders.count;
        match *entry {
            Entry::Ninfer => {
                let foreign = foreign_busy(s, card, &HashSet::new());
                let draining = departing_vram_wait(d, s, card);
                match (running, foreign, draining) {
                    (0, 0, None) => {
                        start_ninfer(d, s);
                        blocked = Some(ninfer());
                    }
                    (_, n, _) if n > 0 => {
                        reasons.push((
                            Entry::Ninfer,
                            Wait::Card(format!("waiting for {n} foreign GPU process(es) to exit")),
                            None,
                        ));
                        if switching {
                            blocked = Some(ninfer());
                        } else if exclusive_ahead.is_none() {
                            exclusive_ahead = Some(ninfer());
                            ready_exclusive_ahead = true;
                        }
                    }
                    (0, 0, Some(why)) => {
                        reasons.push((Entry::Ninfer, Wait::Card(why), None));
                        blocked = Some(ninfer());
                    }
                    _ => {
                        reasons.push((
                            Entry::Ninfer,
                            Wait::Event(format!("waiting for {running} job(s) on the GPU to finish")),
                            None,
                        ));
                        blocked = Some(ninfer());
                    }
                }
            }
            Entry::Job(side, id) => {
                let (mode, vram, root, detached, share, idle_only, idle_dwell_secs, party) = match s.job(side, id) {
                    Some(j) => (
                        j.mode(),
                        j.reserved_vram(),
                        j.pid_host,
                        j.detached().is_some(),
                        j.share.clone(),
                        j.spec.idle_only,
                        j.spec.idle_dwell_secs,
                        j.party(),
                    ),
                    None => continue,
                };
                let room = Holders::blocker(BlockerKind::VramRoom, &holders.shares);
                let exclusive = Holders::blocker(BlockerKind::ExclusiveRunning, &holders.exclusive_shares);
                let foreign = foreign_busy(s, card, &s.tree(root));
                let idle_check = if idle_only {
                    if let Some((why, blocker)) = idle_hard_blocker(d, s) {
                        Err((why, blocker, false))
                    } else if let Some(why) = idle_card_pending(d, s) {
                        Err((Wait::Card(why), None, false))
                    } else if running > 0 {
                        Err((
                            Wait::Event(format!(
                                "idle-only: waiting for {running} job(s) on the GPU to finish"
                            )),
                            match holders.exclusive {
                                true => exclusive.clone(),
                                false => room.clone(),
                            },
                            false,
                        ))
                    } else {
                        let dwell = secs(idle_dwell_secs.unwrap_or(d.config.idle_only_dwell_secs));
                        let dwelled = s
                            .idle_since
                            .is_some_and(|since| now.saturating_duration_since(since) >= dwell);
                        if !dwelled {
                            Err((
                                Wait::Event(format!(
                                    "idle-only: waiting for GPU to stay idle for {}",
                                    format_dwell(dwell)
                                )),
                                None,
                                false,
                            ))
                        } else {
                            Ok(())
                        }
                    }
                } else {
                    Ok(())
                };
                let candidate = s.job(side, id).unwrap();
                let startup = candidate.spec.startup;
                let verdict = idle_check.and_then(|()| match mode {
                    _ if detached => Err((
                        Wait::Event(
                            "waiting for its client to come back after gpu-switch restarted".into(),
                        ),
                        None,
                        false,
                    )),
                    Mode::Exclusive
                        if exclusive_ahead.is_some()
                            && (running > 0 || ready_exclusive_ahead) =>
                    {
                        Err((
                            Wait::Event("waiting behind an earlier job".into()),
                            exclusive_ahead.clone().flatten(),
                            foreign > 0,
                        ))
                    }
                    Mode::Exclusive if startup.is_some() && !holders.exclusive
                        && !s.running().any(|j| j.exclusive_starting() || j.spec.cooperative) =>
                    {
                        let plan = startup.unwrap();
                        check_room(s, card, plan.vram, foreign, None).admitted
                            .map_err(|why| (Wait::Card(why), room, false))
                    }
                    Mode::Exclusive if foreign > 0 => Err((
                        Wait::Card(format!(
                            "waiting for {foreign} foreign GPU process(es) to exit"
                        )),
                        None,
                        true,
                    )),
                    Mode::Exclusive if running > 0 => Err((
                        Wait::Event(format!("waiting for {running} job(s) on the GPU to finish")),
                        match holders.exclusive {
                            true => exclusive,
                            false => room,
                        },
                        false,
                    )),
                    Mode::Exclusive => match departing_vram_wait(d, s, card) {
                        Some(why) => Err((Wait::Card(why), None, false)),
                        None => Ok(()),
                    },
                    Mode::Shared if !s.running().all(|j| j.allows_join(candidate, now)) => Err((
                        Wait::Event("waiting for exclusive GPU startup".into()), room, false,
                    )),
                    Mode::Shared
                        if shared_horizon.is_some()
                            && (running > 0 || ready_shared_horizon)
                            && !super::backfill::fits(&d.config, s, side, id, now) =>
                    {
                        if !idle_only
                            && stall_tick == StallTick::Evaluate
                            && !ready_shared_horizon
                            && !holders.exclusive
                            && room_for(d, s, card, vram, foreign).admitted.is_ok()
                        {
                            actively_blocking.extend(prep_blocking_exclusives.iter().copied());
                            actively_blocking.extend(prep_blocking_shared_overflow.iter().copied());
                        }
                        let why = if running == 0 {
                            "waiting behind an earlier job"
                        } else {
                            "expected runtime does not fit the running jobs' remaining time"
                        };
                        Err((
                            Wait::Event(why.into()),
                            shared_horizon.clone().flatten(),
                            false,
                        ))
                    }
                    Mode::Shared if holders.exclusive => Err((
                        Wait::Event("waiting for an exclusive job on the GPU to finish".into()),
                        exclusive,
                        false,
                    )),
                    Mode::Shared => {
                        let admit_vram = startup.map_or(vram, |p| p.vram);
                        let check = room_for(d, s, card, admit_vram, foreign);
                        check
                            .admitted
                            .map_err(|why| {
                                let blocker = if holders.count == 0 { None } else { room };
                                (Wait::Card(why), blocker, check.blocked_by_foreign)
                            })
                            .and_then(|()| {
                                if holders.count > 0
                                    && preparing_shared_vram > 0
                                    && !preparing_shared_parties.contains(&party)
                                {
                                    fits_beside_preparing_shared(
                                        s,
                                        card,
                                        admit_vram,
                                        preparing_shared_vram,
                                        super::backfill::fits(&d.config, s, side, id, now),
                                    )
                                    .map_err(|why| {
                                        if !idle_only
                                            && stall_tick == StallTick::Evaluate
                                            && !ready_shared_horizon
                                        {
                                            actively_blocking
                                                .extend(prep_blocking_shared_vram.iter().copied());
                                        }
                                        (Wait::Event(why), preparing_shared_blocker.clone(), false)
                                    })
                                } else {
                                    Ok(())
                                }
                            })
                    }
                });
                match verdict {
                    Ok(()) => {
                        admit(d, s, side, id, now);
                        holders = Holders::of(s);
                        if mode == Mode::Exclusive && startup.is_none() {
                            blocked = Some(Holders::blocker(BlockerKind::ExclusiveRunning, &[share]));
                        }
                    }
                    Err((why, blocker, foreign_blocked)) => {
                        let (why, blocker) = match (fixed, idle_only) {
                            (Some(t), false) => (Wait::Event(t.to_string()), ninfer()),
                            _ => (why, blocker),
                        };
                        let ahead_blocker = match mode {
                            Mode::Exclusive => Holders::blocker(BlockerKind::ExclusiveAhead, &[share]),
                            Mode::Shared => blocker.clone(),
                        };
                        if exclusive_ahead.is_none() {
                            exclusive_ahead = Some(ahead_blocker.clone());
                        }
                        if !idle_only {
                            ready_exclusive_ahead = true;
                        }
                        if shared_horizon.is_none() && !foreign_blocked && !idle_only {
                            shared_horizon = Some(ahead_blocker);
                        }
                        if !foreign_blocked && !idle_only {
                            ready_shared_horizon = true;
                        }
                        reasons.push((Entry::Job(side, id), why, blocker));
                    }
                }
            }
        }
    }
    if stall_tick == StallTick::Evaluate
        && fixed.is_none()
        && !s.switch_to_ninfer
        && !s.ninfer_owns()
        && holders.count == 0
        && has_untold_local_waiter
        && !prep_empty_gpu_local.is_empty()
    {
        if let super::card::Usable::Card(card) = super::card::usable(d, s) {
            if foreign_busy(s, card, &HashSet::new()) == 0
                && departing_vram_wait(d, s, card).is_none()
            {
                actively_blocking.extend(prep_empty_gpu_local.iter().copied());
            }
        }
    }
    let mut newly_stalled = false;
    match stall_tick {
        StallTick::Preserve => {}
        StallTick::ResetAll => {
            for side_jobs in s.sides.values_mut() {
                for job in side_jobs.jobs.values_mut() {
                    if let Some(place) = &mut job.place {
                        place.blocking_since = None;
                    }
                }
            }
        }
        StallTick::Evaluate => {
            let limit = secs(stall_limit);
            for side_jobs in s.sides.values_mut() {
                for job in side_jobs.jobs.values_mut() {
                    let key = (job.side, job.id);
                    let Some(place) = &mut job.place else {
                        continue;
                    };
                    if job.state == JobState::Queued
                        && stall_limit > 0.0
                        && actively_blocking.contains(&key)
                        && place.told()
                        && place.ready.is_none()
                        && !place.parked
                        && !place.stalled
                    {
                        let since = *place.blocking_since.get_or_insert(now);
                        let elapsed = now.saturating_duration_since(since);
                        if elapsed >= limit {
                            place.stalled = true;
                            place.blocking_since = None;
                            newly_stalled = true;
                            eprintln!(
                                "gpu-switch: place {} auto-parked after stalling queued waiters for {:.1}s",
                                job.handle,
                                elapsed.as_secs_f64()
                            );
                        }
                    } else {
                        place.blocking_since = None;
                    }
                }
            }
        }
    }
    if newly_stalled {
        return true;
    }
    if reasons.iter().any(|(_, why, _)| matches!(why, Wait::Card(_))) {
        d.want_sample();
    }
    for (entry, why, blocker) in reasons {
        if let Entry::Job(side, id) = entry {
            if let Some(j) = s.job_mut(side, id) {
                j.waiting(why.reason(), blocker);
            }
        }
    }
    false
}

/// A shared lease whose group already runs joins it at once: the group's room
/// is reserved, and its process may wait on that member (tools/_gpu_room.py).
/// It needs no departure freshness, but it asks the card before each admission: a member stays queued unless the
/// card is usable, and the line walk gives it its reason.
fn admit_members(d: &Daemon, s: &mut State, now: Instant) {
    let running: HashSet<Party> = s
        .running()
        .filter(|j| j.mode() == Mode::Shared && j.retention.is_none() && j.group.is_some())
        .map(Job::party)
        .collect();
    let members: Vec<(Side, u64)> = s
        .jobs()
        .filter(|j| {
            j.state == JobState::Queued
                && j.mode() == Mode::Shared
                && super::external::local_eligible(s, j)
                && j.admissible()
                && j.detached().is_none()
                && running.contains(&j.party())
                && s.running().all(|holder| holder.allows_join(j, now))
        })
        .map(|j| (j.side, j.id))
        .collect();
    for (side, id) in members {
        match super::card::usable(d, s) {
            super::card::Usable::Card(_) => admit(d, s, side, id, now),
            super::card::Usable::Unanswered(_) | super::card::Usable::Lost(_) => {}
        }
    }
}

/// Counts for a lease client of `group` on `side`: no across-side details.
pub fn census(s: &State, side: Side, group: Option<&str>) -> Census {
    let own = group.map(|g| Party::Group(side, g.to_string()));
    let mut others: HashMap<Party, bool> = HashMap::new();
    for j in s.running().filter(|j| Some(j.party()) != own) {
        *others.entry(j.party()).or_insert(true) &= j.spec.cooperative;
    }
    Census {
        exclusive_waiting: s.exclusive_waiting(),
        others: others.len(),
        non_cooperative_others: others.values().filter(|cooperative| !**cooperative).count(),
    }
}

/// Why an entry waits: a card fact (a newer sample may admit it) or an event.
enum Wait {
    Card(String),
    Event(String),
}

impl Wait {
    fn reason(self) -> String {
        match self {
            Wait::Card(why) | Wait::Event(why) => why,
        }
    }
}

/// A waiting entry as a fresh entry's placement sees it; NInfer has no share.
pub struct Waiting<'a> {
    pub key: Placement,
    pub priority: i8,
    pub share: Option<&'a str>,
}

/// Where a new entry of priority `p` and share `share` sorts (`place_in`).
/// Idle-only entries live strictly in class 2, behind every normal entry and NInfer,
/// with priority/share ordering only among themselves.
pub fn placement(
    s: &State,
    entries: &[(Placement, Entry)],
    spec: &crate::protocol::JobSpec,
    share: &str,
    entered_ns: u64,
) -> Placement {
    if spec.max_priority.is_some() {
        return Placement { class: 1, ns: entered_ns };
    }
    let line: Vec<Waiting> = entries.iter().copied()
        .filter(|(key, _)| if spec.idle_only { key.class == 2 } else { key.class < 2 })
        .map(|(key, e)| Waiting {
            key,
            priority: s.entry_priority(e),
            share: s.entry_share(e),
        })
        .collect();
    let class = if spec.idle_only { 2 } else { 1 };
    place_in_class(&line, class, spec.priority, share, entered_ns)
}

/// Propagate a priority edit through the existing line. The pass rule reads
/// backwards, so only entries whose original walk could touch the changed
/// interval need a new key. Earlier arrivals never depend on later ones.
pub(super) fn reposition(
    s: &mut State, side: Side, id: u64, original_rank: (u8, std::cmp::Reverse<i64>, Placement),
) {
    let target = s.job(side, id).unwrap();
    let start = (target.entered_ns, side, id);
    let idle = target.spec.idle_only;
    let mut line = s.line();
    let mut later: Vec<_> = s.jobs()
        .filter(|j| j.state == JobState::Queued && j.spec.idle_only == idle)
        .map(|j| (j.entered_ns, j.side, j.id))
        .filter(|order| *order >= start)
        .collect();
    later.sort_unstable();
    let mut right = None;
    for (at, owner, job_id) in later {
        let entry = Entry::Job(owner, job_id);
        let job = s.job(owner, job_id).unwrap();
        let old = job.key;
        let rank = s.line_rank(old, entry);
        // Max tiers use arrival time alone. A later fresh entry beyond an
        // unchanged predecessor sees identical pass counts and share totals.
        let prior = |e| match e {
            Entry::Ninfer => !idle,
            Entry::Job(o, i) => {
                let j = s.job(o, i).unwrap();
                j.spec.idle_only == idle && (j.entered_ns, o, i) < (at, owner, job_id)
            }
        };
        if let Some(bound) = right {
            if !job.requeued && (job.spec.max_priority.is_some() ||
                line.iter().rev().any(|&(k, e)| {
                    let r = s.line_rank(k, e);
                    bound < r && r < rank && prior(e)
                })) {
                continue;
            }
        }
        let preceding: Vec<_> = line.iter().copied().filter(|&(_, e)| prior(e)).collect();
        let key = if job.requeued {
            requeue_key(s, &preceding, idle, at)
        } else {
            placement(s, &preceding, &job.spec, &job.share, at)
        };
        let new_rank = s.line_rank(key, entry);
        let limit = original_rank.max(rank).max(new_rank);
        right = Some(right.map_or(limit, |r| limit.max(r)));
        if key != old {
            line.retain(|&(_, e)| e != entry);
            let index = line.partition_point(|&(k, e)| s.line_rank(k, e) <= new_rank);
            line.insert(index, (key, entry));
            let job = s.job_mut(owner, job_id).unwrap();
            job.key = key;
            job.reason = None;
            job.blocker = None;
        }
    }
}

/// One backward walk from the back of the line. A fresh entry of priority p passes a waiting entry e of
/// priority q while either holds:
/// - priority: e is not re-queued (class 0), q < p, and fewer than p - q entries of level q were passed;
/// - turn: e is a fresh job entry, q = p, of another share, with more entries of its share ahead of it
///   than the new entry's share has waiting.
/// It stops at the first entry neither lets it pass. So shares of one priority take turns, a fresh entry
/// never passes a higher priority or a re-queued entry, and with one share this is the priority rule alone.
/// Fresh entries are class 1.
pub fn place_in(line: &[Waiting], p: i8, share: &str, now: u64) -> Placement {
    place_in_class(line, 1, p, share, now)
}

fn place_in_class(line: &[Waiting], class: u8, p: i8, share: &str, now: u64) -> Placement {
    let back = Placement { class, ns: now };
    let mut counted = std::collections::HashMap::<Option<&str>, usize>::new();
    let ahead: Vec<usize> = line
        .iter()
        .map(|e| {
            let n = counted.entry(e.share).or_default();
            *n += 1;
            *n - 1
        })
        .collect();
    let waiting = counted.get(&Some(share)).copied().unwrap_or(0);
    const PRIORITY_LEVELS: usize =
        (crate::protocol::PRIORITY_MAX as i16 - crate::protocol::PRIORITY_MIN as i16 + 1) as usize;
    let mut used = [0usize; PRIORITY_LEVELS];
    let mut idx = line.len();
    while idx > 0 {
        let e = &line[idx - 1];
        let q = e.priority;
        let level = usize::from(q.abs_diff(crate::protocol::PRIORITY_MIN));
        let by_priority = e.key.class != 0 && q < p && used[level] < usize::from(p.abs_diff(q));
        let by_turn = e.key.class == class
            && q == p
            && e.share.is_some_and(|other| other != share)
            && ahead[idx - 1] > waiting;
        if !(by_priority || by_turn) {
            break;
        }
        used[level] += usize::from(by_priority);
        idx -= 1;
    }
    // A key strictly between line[idx-1] and line[idx]; pass one fewer if
    // there is no integer gap. The key is the gap's middle, not the integer
    // just below line[idx]: that would leave no gap behind the new entry, and
    // a later entry the walk stops at the same place would land one further.
    while idx < line.len() {
        let b = line[idx].key;
        let floor = idx
            .checked_sub(1)
            .map(|a| line[a].key)
            .filter(|a| a.class == b.class)
            .map_or(0, |a| a.ns + 1);
        if floor < b.ns {
            return Placement {
                class: b.class,
                ns: floor + (b.ns - floor) / 2,
            };
        }
        idx += 1;
    }
    back
}

/// Key of a re-queued entry: right behind the head, after every entry
/// re-queued before it, before every fresh waiter (tools/_gpu_line.py:3-6,
/// GPU_LOCK_RECIPE.md "Queue order"). Idle-only re-queues stay in class 2,
/// never promoting into class 0 ahead of normal work.
pub fn behind_head(s: &State, idle_only: bool) -> Placement {
    requeue_key(s, &s.line(), idle_only, monotonic_ns())
}

fn requeue_key(s: &State, entries: &[(Placement, Entry)], idle_only: bool, at: u64) -> Placement {
    let line: Vec<(Placement, bool)> = entries.iter().copied()
        .filter(|(k, _)| if idle_only { k.class == 2 } else { k.class < 2 })
        .map(|(k, e)| {
            let requeued = match e {
                Entry::Job(side, id) => s.job(side, id).is_some_and(|j| j.requeued),
                Entry::Ninfer => false,
            };
            (k, requeued)
        })
        .collect();
    let mut idx = 1.min(line.len());
    while idx < line.len() && line[idx].1 {
        idx += 1;
    }
    let default_class = if idle_only { 2 } else { 0 };
    after_in_class(
        &line.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
        idx,
        default_class,
        at,
    )
}

/// A key sorting after `keys[idx-1]` and before `keys[idx]`, or the first
/// gap further back.
#[cfg_attr(not(test), allow(dead_code))]
fn after(keys: &[Placement], idx: usize) -> Placement {
    after_in_class(keys, idx, 0, monotonic_ns())
}

fn after_in_class(keys: &[Placement], mut idx: usize, default_class: u8, at: u64) -> Placement {
    loop {
        let a = idx.checked_sub(1).map(|i| keys[i]);
        let b = keys.get(idx).copied();
        let c = match (a, b) {
            (None, None) => {
                return Placement {
                    class: default_class,
                    ns: at,
                }
            }
            (None, Some(b)) if b.ns > 0 => Some(Placement {
                class: b.class,
                ns: b.ns - 1,
            }),
            (None, Some(_)) => None,
            (Some(a), None) => {
                return Placement {
                    class: a.class,
                    ns: a.ns + 1,
                }
            }
            (Some(a), Some(b)) => {
                let c = Placement {
                    class: a.class,
                    ns: a.ns + 1,
                };
                (c < b).then_some(c)
            }
        };
        if let Some(c) = c {
            return c;
        }
        idx += 1;
    }
}

/// Schedule signals for a running job: `(delay from the previous, signal)`.
pub fn schedule_kill(job: &mut Job, steps: &[(Duration, Sig)]) {
    let now = Instant::now();
    let mut acc = Duration::ZERO;
    let mut q = VecDeque::new();
    for (delay, sig) in steps {
        acc += *delay;
        q.push_back((now + acc, *sig));
    }
    job.kill = Some(Kill { steps: q });
}

/// A run ended: decide the job's state, or re-queue a cooperative yield.
pub fn finish_run(
    d: &Daemon,
    s: &mut State,
    side: Side,
    id: u64,
    exit: Option<i32>,
    sig: Option<i32>,
) {
    let (external, handle, pid_host, process_started, gpu_pids) = match s.job(side, id) {
        Some(job) => (
            job.assigned_gpu.clone(),
            job.handle.clone(),
            job.pid_host,
            job.process_started,
            job.gpu_processes
                .iter()
                .map(|p| (p.pid, p.birth))
                .collect::<Vec<_>>(),
        ),
        None => return,
    };
    if external.is_none() {
        let now = Instant::now();
        s.left_gpu_at = Some(now);
        record_departing_vram(
            d,
            s,
            handle.clone(),
            Some((side, id)),
            pid_host.zip(process_started),
            &gpu_pids,
            now,
        );
    }
    let Some(job) = s.job_mut(side, id) else {
        return;
    };
    let was_terminal = job.state.is_terminal();
    let job_runs = job.runs;
    run_ended(d, job);
    if let Some(place) = &mut job.place {
        place.clear_prepared_target();
    }
    let finished_ts = now_unix();
    let (rental_gpu_secs, rental_prep_secs) = external_run_rental_durations(job, finished_ts);
    let assigned_label = external.clone().or_else(|| Some("local".into()));
    let yielded = job.spec.cooperative && exit == Some(76) && job.end_reason.is_none();
    let restart_saved = job.checkpoint_saved || exit == Some(crate::protocol::RESTART_EXIT);
    if job.end_reason.is_none()
        && exit.is_some_and(|code| code != 0)
        && !yielded
        && !restart_saved
    {
        job.terminal_status = Some(crate::protocol::TerminalStatus::NonZeroExit);
    }
    job.exit_code = exit;
    job.signal = sig.or(job.signal);
    job.kill = None;
    if yielded {
        job.record_turn_receipt(
            JobState::Yielded,
            finished_ts,
            assigned_label,
            Some("cooperative yield (exit 76)".into()),
        );
        // Flush any buffered alerts for non-training jobs or training jobs past the efficiency check;
        // pre-check training jobs carry their buffered startup alerts into the next turn.
        if job.spec.category != crate::protocol::Category::Train || job.train_efficiency_checked {
            super::t3_notify::flush_job_alerts(d, job, Instant::now(), finished_ts, true);
        }
        // The previous turn is still running here, so it cannot count as
        // a waiter when placing its successor.
        let entered_ns = monotonic_ns();
        let job = s.job(side, id).expect("ending job");
        let key = placement(s, &s.line(), &job.spec, &job.share, entered_ns);
        let job = s.job_mut(side, id).expect("ending job");
        job.state = JobState::Queued;
        job.assigned_gpu = None;
        job.entered_ns = entered_ns;
        job.key = key;
        job.requeued = false;
        job.main_phase_started_at = None;
        eprintln!("gpu-switch: job {} yielded (76), re-queued", job.handle);
        if let Some(gpu_id) = external {
            super::external::notify_released(
                d,
                s,
                &gpu_id,
                &handle,
                JobState::Yielded,
                rental_gpu_secs,
                rental_prep_secs,
                finished_ts,
            );
        }
        return;
    }
    let runner_preempted = !job.is_lease()
        && matches!(&job.conn, Conn::Runner(tx) if !tx.is_closed())
        && job
            .end_reason
            .as_ref()
            .is_some_and(|(st, _)| *st == JobState::Preempted);
    if runner_preempted {
        let (_, why) = job.end_reason.take().expect("preempted reason");
        job.record_turn_receipt(
            JobState::Preempted,
            finished_ts,
            assigned_label,
            Some(why.clone()),
        );
        if job.spec.category != crate::protocol::Category::Train || job.train_efficiency_checked {
            super::t3_notify::flush_job_alerts(d, job, Instant::now(), finished_ts, true);
        }
        // Preserve `job.key` and `job.entered_ns` so a preempted job does not lose its place in line.
        job.state = JobState::Queued;
        job.assigned_gpu = None;
        job.requeued = true;
        job.exit_code = None;
        job.signal = None;
        job.error = None;
        job.terminal_status = None;
        job.yield_sent = false;
        job.main_phase_started_at = None;
        eprintln!(
            "gpu-switch: job {} preempted ({why}), re-queued at original position",
            job.handle
        );
        if let Some(gpu_id) = external {
            super::external::notify_released(
                d,
                s,
                &gpu_id,
                &handle,
                JobState::Preempted,
                rental_gpu_secs,
                rental_prep_secs,
                finished_ts,
            );
        }
        return;
    }
    let (state, error) = match job.end_reason.take() {
        Some((st, why)) => (st, Some(why)),
        None if restart_saved => (
            JobState::Yielded,
            Some("saved restart checkpoint to disk".into()),
        ),
        None if exit == Some(0) => (JobState::Done, None),
        None if job.is_lease() && exit.is_none() && sig.is_none() => (JobState::Done, None),
        None => (
            JobState::Failed,
            Some(format!("process exited: code {exit:?}, signal {sig:?}")),
        ),
    };
    if matches!(state, JobState::Yielded | JobState::Preempted) {
        job.record_turn_receipt(state, finished_ts, assigned_label, error.clone());
    }
    job.state = state;
    if error.is_some() {
        job.error = error;
    }
    job.finished_at = Some(finished_ts);
    super::t3_notify::flush_job_alerts(d, job, Instant::now(), finished_ts, true);
    if !matches!(state, JobState::Done | JobState::Yielded | JobState::Preempted) {
        if let Err(error) = d.journal.record("terminal_failure", job) {
            eprintln!("gpu-queue: {error}");
        }
    }
    job.runner(RunnerEvent::Done);
    job.cached_terminal_json = None;
    job.gpu_processes.clear();
    job.gpu_processes.shrink_to_fit();
    job.boosted_nice.clear();
    job.boosted_nice.shrink_to_fit();
    job.ready_memory = None;
    job.host_memory_used_bytes = None;
    job.cpu_cores = None;
    if !((state == JobState::Yielded && job.spec.cooperative) || state == JobState::Preempted) {
        job.telemetry.seal();
        job.pending_alerts.clear();
        job.pending_alerts.shrink_to_fit();
        job.lineage.clear();
        job.lineage.shrink_to_fit();
    }
    eprintln!(
        "gpu-switch: job {} {}: exit {exit:?} signal {sig:?}",
        job.handle,
        state.as_str()
    );
    d.t3.finish_job(job, finished_ts);
    if let Some(gpu_id) = external {
        super::external::notify_released(
            d,
            s,
            &gpu_id,
            &handle,
            state,
            rental_gpu_secs,
            rental_prep_secs,
            finished_ts,
        );
    } else if !was_terminal && job_runs > 0 {
        if let Some(outcome) = super::rentals::RentalJobOutcome::from_job_state(state) {
            s.rentals.on_local_job_finished(outcome, rental_gpu_secs);
            super::persist::save_rentals_throttled(d, s);
        }
    }
    super::durable::on_job_finished(d, s, side, id);
}

/// Extracts `(gpu_secs, in_lease_job_prep_secs)` for the run that just ended (`run_ended` already
/// stopped `job.timing`), avoiding counting un-polled fast jobs as 100% job-prep waste.
fn external_run_rental_durations(job: &Job, finished_ts: f64) -> (f64, f64) {
    let turn = job
        .timing
        .as_ref()
        .and_then(|t| t.last_run_timing(job.runs));
    let gpu_secs = turn
        .as_ref()
        .map(|t| t.gpu_seconds)
        .unwrap_or_else(|| {
            job.started_at
                .map(|st| (finished_ts - st).max(0.0))
                .unwrap_or(0.0)
        });
    let observed_any_telemetry = job.police.allocated || job.telemetry.summary().is_some();
    let job_prep_secs = if observed_any_telemetry {
        turn.as_ref()
            .map(|t| t.preparation_seconds)
            .unwrap_or(0.0)
            .min(gpu_secs)
    } else {
        0.0
    };
    (gpu_secs, job_prep_secs)
}

/// The run stops holding its grant: its timing stops, niceness restores, and the contract judges its working phase.
fn run_ended(d: &Daemon, job: &mut Job) {
    if let Some(timing) = &mut job.timing {
        timing.stop(monotonic_ns());
    }
    super::nice::restore_job(job);
    super::contract::work_ends(d, job);
}

/// End a job that never runs again (cancelled, connection gone).
pub fn end_job(d: &Daemon, s: &mut State, side: Side, id: u64, state: JobState, error: String) {
    let (
        was_running,
        was_local,
        job_runs,
        external,
        handle,
        pid_host,
        process_started,
        gpu_pids,
        rental_gpu_secs,
        rental_prep_secs,
        finished_ts,
    ) = {
        let Some(job) = s.job_mut(side, id) else {
            return;
        };
        if job.state.is_terminal() {
            return;
        }
        run_ended(d, job);
        if let Some(place) = &mut job.place {
            place.clear_prepared_target();
        }
        let was_running = matches!(job.state, JobState::Running | JobState::Stopping);
        let job_runs = job.runs;
        let external = job.assigned_gpu.clone();
        let was_local = external.is_none()
            && (was_running
                || job
                    .turn_receipts
                    .last()
                    .and_then(|r| r.assigned_gpu.as_deref())
                    .is_none_or(|g| g == "local"));
        let handle = job.handle.clone();
        let pid_host = job.pid_host;
        let process_started = job.process_started;
        let gpu_pids: Vec<(u32, u64)> = job.gpu_processes.iter().map(|p| (p.pid, p.birth)).collect();
        let finished_ts = now_unix();
        let (rental_gpu_secs, rental_prep_secs) =
            if was_running || (was_local && job_runs > 0) {
                external_run_rental_durations(job, finished_ts)
            } else {
                (0.0, 0.0)
            };
        job.state = state;
        job.error = Some(error);
        job.finished_at = Some(finished_ts);
        job.kill = None;
        super::t3_notify::flush_job_alerts(d, job, Instant::now(), finished_ts, true);
        job.telemetry.seal();
        job.cached_terminal_json = None;
        job.gpu_processes.clear();
        job.gpu_processes.shrink_to_fit();
        job.boosted_nice.clear();
        job.boosted_nice.shrink_to_fit();
        job.pending_alerts.clear();
        job.pending_alerts.shrink_to_fit();
        job.lineage.clear();
        job.lineage.shrink_to_fit();
        job.ready_memory = None;
        job.host_memory_used_bytes = None;
        job.cpu_cores = None;
        if let Err(error) = d.journal.record("terminal_failure", job) {
            eprintln!("gpu-queue: {error}");
        }
        d.t3.finish_job(job, finished_ts);
        (
            was_running,
            was_local,
            job_runs,
            external,
            handle,
            pid_host,
            process_started,
            gpu_pids,
            rental_gpu_secs,
            rental_prep_secs,
            finished_ts,
        )
    };
    if was_running {
        if let Some(gpu_id) = external {
            super::external::notify_released(
                d,
                s,
                &gpu_id,
                &handle,
                state,
                rental_gpu_secs,
                rental_prep_secs,
                finished_ts,
            );
        } else {
            let now = Instant::now();
            s.left_gpu_at = Some(now);
            record_departing_vram(
                d,
                s,
                handle,
                Some((side, id)),
                pid_host.zip(process_started),
                &gpu_pids,
                now,
            );
        }
    }
    if was_local && job_runs > 0 {
        if let Some(outcome) = super::rentals::RentalJobOutcome::from_job_state(state) {
            s.rentals.on_local_job_finished(outcome, rental_gpu_secs);
            super::persist::save_rentals_throttled(d, s);
        }
    }
    super::durable::on_job_finished(d, s, side, id);
    d.keep();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(ns: u64) -> Placement {
        Placement { class: 1, ns }
    }

    /// Entries of one share, `a`.
    fn alone(line: &[(Placement, i8)]) -> Vec<Waiting<'static>> {
        line.iter()
            .map(|&(key, priority)| Waiting {
                key,
                priority,
                share: Some("a"),
            })
            .collect()
    }

    #[test]
    fn skip_rule() {
        // Keys fall in the middle of the gap the walk stopped at.
        let line = alone(&[(k(10), 0), (k(20), 0), (k(30), 0), (k(40), 0)]);
        assert_eq!(place_in(&line, 0, "a", 99), k(99));
        // Priority 2 passes two priority-0 entries, not a third.
        assert_eq!(place_in(&line, 2, "a", 99), k(25));
        // Any waiting entry may be passed, the first too.
        assert_eq!(place_in(&line, 10, "a", 99), k(5));
        // Levels counted separately: one priority-1 and two priority-0.
        let line = alone(&[(k(10), 0), (k(20), 0), (k(30), 0), (k(40), 1), (k(50), 0)]);
        assert_eq!(place_in(&line, 2, "a", 99), k(25));
        // Priority 0 passes negative priorities too: p - q for every q < p.
        let line = alone(&[(k(10), 0), (k(20), -1), (k(30), -3)]);
        assert_eq!(place_in(&line, 0, "a", 99), k(15));
        // Equal priority is never passed.
        let line = alone(&[(k(10), 0), (k(20), 3), (k(30), 0)]);
        assert_eq!(place_in(&line, 3, "a", 99), k(25));
        // No integer gap: one fewer.
        let line = alone(&[(k(10), 0), (k(11), 0), (k(30), 0)]);
        assert_eq!(place_in(&line, 2, "a", 99), k(21));
        // A re-queued entry (class 0) ahead of a fresh one.
        let line = alone(&[(Placement { class: 0, ns: 99 }, 0), (k(5), 0)]);
        assert_eq!(place_in(&line, 1, "a", 200), k(2));
        // Re-queued: right behind the head, or one further on no gap.
        assert_eq!(after(&[k(10), k(20)], 1), k(11));
        assert_eq!(after(&[k(10), k(11), k(20)], 1), k(12));
        assert_eq!(after(&[k(10)], 1), k(11));
        // switch-ninfer's key sorts first of all.
        assert!(Placement { class: 0, ns: 0 } < Placement { class: 0, ns: 1 });
    }

    /// A line built by placing entries one after another, each named by its share and its number in it.
    #[derive(Default)]
    struct Placed {
        entries: Vec<(Placement, i8, Option<String>, String)>,
        clock: u64,
    }
    impl Placed {
        fn place(&mut self, share: &str, priority: i8) -> Placement {
            let line: Vec<Waiting> = self
                .entries
                .iter()
                .map(|(key, priority, share, _)| Waiting {
                    key: *key,
                    priority: *priority,
                    share: share.as_deref(),
                })
                .collect();
            self.clock += 1000;
            let key = place_in(&line, priority, share, self.clock);
            let number = self.entries.iter().filter(|e| e.2.as_deref() == Some(share)).count();
            self.insert(key, priority, Some(share.into()), format!("{share}{number}"));
            key
        }
        fn insert(&mut self, key: Placement, priority: i8, share: Option<String>, name: String) {
            assert!(self.entries.iter().all(|e| e.0 != key), "keys stay distinct");
            self.entries.push((key, priority, share, name));
            self.entries.sort_by_key(|e| e.0);
        }
        fn names(&self) -> Vec<&str> {
            self.entries.iter().map(|e| e.3.as_str()).collect()
        }
    }

    #[test]
    fn shares_of_one_priority_take_turns() {
        let mut line = Placed::default();
        for _ in 0..4 {
            line.place("A", 0);
        }
        line.place("B", 0);
        assert_eq!(line.names(), ["A0", "B0", "A1", "A2", "A3"]);
        line.place("B", 0);
        assert_eq!(line.names(), ["A0", "B0", "A1", "B1", "A2", "A3"]);
        line.place("C", 0);
        assert_eq!(line.names(), ["A0", "B0", "C0", "A1", "B1", "A2", "A3"]);
    }

    #[test]
    fn a_turn_never_passes_a_higher_priority_and_priority_passes_at_most_p_minus_q() {
        let mut line = Placed::default();
        for _ in 0..3 {
            line.place("A", 5);
        }
        line.place("B", -10);
        assert_eq!(line.names(), ["A0", "A1", "A2", "B0"]);
        let mut line = Placed::default();
        for _ in 0..20 {
            line.place("A", 0);
        }
        line.place("B", 5);
        assert_eq!(line.names().iter().position(|n| *n == "B0"), Some(15), "B passes exactly five");
        line.place("B", 5);
        assert_eq!(line.names().iter().position(|n| *n == "B1"), Some(16), "the second B stops behind the first");
        // Full i8 span: +127 passes exactly 255 entries at -128 without overflow and stops at the 256th.
        let mut wide = Placed::default();
        for _ in 0..260 {
            wide.place("A", i8::MIN);
        }
        wide.place("B", i8::MAX);
        assert_eq!(
            wide.names().iter().position(|n| *n == "B0"),
            Some(5),
            "+127 passes exactly 255 entries at -128"
        );
    }

    #[test]
    fn a_fresh_entry_never_passes_a_requeued_entry_or_a_forced_ninfer_and_passes_ninfer_only_by_priority() {
        let requeued = Placement { class: 0, ns: 7 };
        let forced = Placement { class: 0, ns: 0 };
        for head in [requeued, forced] {
            let line = [Waiting { key: head, priority: -10, share: None }, Waiting { key: k(50), priority: 0, share: Some("A") }];
            let key = place_in(&line, 10, "B", 99);
            assert!(key > head && key.class == 1, "{head:?} -> {key:?}");
        }
        let ordinary = [Waiting { key: k(50), priority: 0, share: None }];
        assert_eq!(place_in(&ordinary, 0, "B", 99), k(99), "no turn passes NInfer");
        assert_eq!(place_in(&ordinary, 1, "B", 99), k(25), "priority does");
    }

    #[test]
    fn a_departed_entry_leaves_a_gap_the_next_placement_falls_strictly_inside() {
        let mut line = Placed::default();
        for _ in 0..3 {
            line.place("A", 0);
        }
        line.entries.remove(1);
        let key = line.place("B", 0);
        assert!(line.entries[0].0 < key && key < line.entries[2].0, "{:?}", line.names());
        assert_eq!(line.names(), ["A0", "B0", "A2"]);
    }

    /// Where `key` sorts in `line`: how many entries precede it.
    fn rank(line: &[(Placement, i8)], key: Placement) -> usize {
        assert!(line.iter().all(|(other, _)| *other != key), "a placement takes a free key");
        line.iter().filter(|(other, _)| *other < key).count()
    }

    /// `place_in` at d179805, before shares: the oracle for one share. It took the integer just below its
    /// successor, so its keys differ; where they sort does not.
    fn place_in_d179805(line: &[(Placement, i8)], p: i8, now: u64) -> Placement {
        let back = Placement { class: 1, ns: now };
        const PRIORITY_LEVELS: usize =
            (crate::protocol::PRIORITY_MAX as i16 - crate::protocol::PRIORITY_MIN as i16 + 1) as usize;
        let mut used = [0usize; PRIORITY_LEVELS];
        let mut idx = line.len();
        while idx > 0 {
            let q = line[idx - 1].1;
            if q >= p {
                break;
            }
            let level = usize::from(q.abs_diff(crate::protocol::PRIORITY_MIN));
            if used[level] >= usize::from(p.abs_diff(q)) {
                break;
            }
            used[level] += 1;
            idx -= 1;
        }
        while idx < line.len() {
            let b = line[idx].0;
            if b.ns > 0 {
                let c = Placement {
                    class: b.class,
                    ns: b.ns - 1,
                };
                if idx == 0 || line[idx - 1].0 < c {
                    return c;
                }
            }
            idx += 1;
        }
        back
    }

    #[test]
    fn with_one_share_every_placement_is_the_priority_rule_and_stops_before_requeued_entries() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        for case in 0..20_000 {
            let requeued = if case % 2 == 0 { 0 } else { random(3) };
            let wide = case % 4 >= 2;
            let (span, offset): (u64, i16) = if wide { (256, 128) } else { (21, 10) };
            let mut ns = 1 + random(3);
            let mut line = Vec::new();
            for _ in 0..requeued {
                line.push((Placement { class: 0, ns }, (random(span) as i16 - offset) as i8));
                ns += 1 + random(3);
            }
            for _ in 0..random(12) {
                line.push((k(ns), (random(span) as i16 - offset) as i8));
                ns += 1 + random(3);
            }
            let p = (random(span) as i16 - offset) as i8;
            let now = ns + 1000;
            let fresh: Vec<_> = line.iter().copied().filter(|(key, _)| key.class == 1).collect();
            let placed = place_in(&alone(&line), p, "a", now);
            assert_eq!(
                rank(&line, placed),
                rank(&line, place_in_d179805(&fresh, p, now)),
                "{line:?} at {p}"
            );
            if requeued == 0 {
                assert_eq!(rank(&line, placed), rank(&line, place_in_d179805(&line, p, now)));
            }
        }
    }

    /// Places in the line: telling, preparation, parking and the share floor (S-1).
    mod places {
        use super::*;
        use crate::protocol::{ClientMsg, JobSpec, ReadyFigures};
        use crate::switch::control::tests::{daemon, enter, spec, StateDir};
        use tokio::sync::mpsc::UnboundedReceiver;

        const SIDE: Side = Side::Host(1000);

        struct Line {
            d: Arc<Daemon>,
            dir: StateDir,
            clients: Vec<UnboundedReceiver<ClientMsg>>,
        }
        impl Line {
            fn new(config: serde_json::Value) -> Line {
                let (d, dir) = daemon(config);
                Line { d, dir, clients: Vec::new() }
            }
            fn enter(&mut self, spec: JobSpec, prepares: bool) -> u64 {
                let (id, client) = enter(&self.d, SIDE, spec, prepares, None);
                self.clients.push(client);
                id
            }
            fn place(&mut self, share: &str) -> u64 {
                self.enter(spec(Some(share)), true)
            }
            fn schedule(&self) {
                self.d.with(|s| schedule(&self.d, s));
            }
            fn job<R>(&self, id: u64, f: impl FnOnce(&Job) -> R) -> R {
                self.d.with(|s| f(s.job(SIDE, id).expect("job")))
            }
            fn told(&self, id: u64) -> bool {
                self.job(id, |j| j.place.as_ref().is_some_and(|p| p.told()))
            }
            fn told_ids(&self, ids: &[u64]) -> Vec<u64> {
                ids.iter().copied().filter(|id| self.told(*id)).collect()
            }
            fn state(&self, id: u64) -> JobState {
                self.job(id, |j| j.state)
            }
            fn ready(&self, id: u64) -> Result<(), String> {
                let vram = self.job(id, |j| j.spec.vram);
                self.d.update(|s| {
                    crate::switch::preparation::ready(
                        s.job_mut(SIDE, id).unwrap(),
                        ReadyFigures { vram, expected_runtime_secs: Some(60), max_runtime_secs: None, shutdown_grace_secs: Some(5.0) },
                    )
                })
            }
            fn wait(&self, id: u64, reason: &str, parked: bool) -> Result<(), String> {
                self.d.update(|s| crate::switch::preparation::wait(s.job_mut(SIDE, id).unwrap(), reason.into(), parked))
            }
            fn order(&self) -> Vec<u64> {
                self.d.with(|s| {
                    s.line()
                        .into_iter()
                        .filter_map(|(_, e)| match e {
                            Entry::Job(_, id) => Some(id),
                            Entry::Ninfer => None,
                        })
                        .collect()
                })
            }
            /// The told records the journal kept.
            fn told_records(&self) -> Vec<serde_json::Value> {
                std::fs::read_to_string(self.dir.path().join("failures.jsonl"))
                    .unwrap_or_default()
                    .lines()
                    .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                    .filter(|record| record["event"] == "told")
                    .collect()
            }
        }
        fn exclusive(share: &str) -> JobSpec {
            JobSpec { mode: Mode::Exclusive, vram: 0, ..spec(Some(share)) }
        }

        fn starter() -> JobSpec {
            JobSpec {
                startup: Some(crate::protocol::GpuStartup {
                    seconds: 10.0, vram: 2 << 30, exclusive_vram: 20 << 30,
                }),
                ..exclusive("a")
            }
        }

        #[test]
        fn shared_startup_join_bounds_and_cooperative_exclusion() {
            for (seconds, gib, cooperative, allowed) in [
                (Some(20), 8, false, true),
                (Some(19), 8, false, false),
                (Some(21), 9, false, false),
                (None, 1, false, false),
                (Some(60), 1, true, false),
            ] {
                let mut line = Line::new(serde_json::json!({"nvml": crate::roles::nvml_mock()}));
                let obs = crate::switch::card::tests::sampled(
                    crate::gpu::Sample {
                        memory: Some((32 << 30, 28 << 30)),
                        ..Default::default()
                    }, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));
                let a = line.enter(starter(), false);
                let b = line.enter(JobSpec {
                    expected_runtime_secs: seconds, vram: gib << 30, cooperative,
                    ..spec(Some("a"))
                }, false);
                line.schedule();
                assert!(line.job(a, Job::starting));
                assert_eq!(line.state(b) == JobState::Running, allowed, "{seconds:?}, {gib}, {cooperative}");
            }
            for cooperative in [true, false] {
                let mut line = Line::new(serde_json::json!({}));
                line.enter(JobSpec { cooperative, ..spec(Some("a")) }, false);
                line.schedule();
                let a = line.enter(starter(), false);
                let b = line.enter(starter(), false);
                line.schedule();
                assert_eq!(line.job(a, Job::starting), !cooperative);
                assert_eq!(line.state(b), JobState::Queued);
            }
        }

        #[test]
        fn the_first_n_places_are_told_and_an_admission_tells_the_next() {
            let mut line = Line::new(serde_json::json!({}));
            let places: Vec<u64> = (0..6).map(|_| line.place("a")).collect();
            line.schedule();
            assert_eq!(line.told_ids(&places), places[..4]);
            assert!(matches!(
                line.clients[0].try_recv(),
                Ok(ClientMsg::Prepare {
                    prepare: true,
                    target: None
                })
            ));
            assert!(line.clients[4].try_recv().is_err() || line.job(places[4], |j| j.reason.clone()).unwrap().starts_with("placed: position"));
            line.ready(places[0]).unwrap();
            line.schedule();
            assert_eq!(line.state(places[0]), JobState::Running);
            line.schedule();
            assert_eq!(line.told_ids(&places), places[..5], "telling is never taken back; the fifth is told");
            for record in line.told_records() {
                crate::switch::preparation::Telling::obeyed(&record).unwrap();
            }
            assert_eq!(line.told_records().len(), 5);
        }

        #[test]
        fn next_ready_entry_takes_free_gpu_while_busy_gpu_keeps_preparing_barriers() {
            // 1) GPU free, POS 1 preparing exclusive, POS 2 ready shared (60s), POS 3 ready shared (60s),
            //    POS 4 ready shared (300s), POS 5 ready exclusive:
            //    POS 2 takes the free GPU immediately, POS 3 EASY-backfills within POS 2's 60s horizon,
            //    POS 4 (300s > 60s) and POS 5 (exclusive) wait, and POS 1 keeps its head slot once ready.
            let mut line = Line::new(serde_json::json!({}));
            let excl_place = line.enter(exclusive("a"), true);
            let ready_shared_1 = line.enter(spec(Some("b")), false);
            let ready_shared_2 = line.enter(spec(Some("c")), false);
            let long_shared = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..spec(Some("d"))
                },
                false,
            );
            let ready_excl = line.enter(exclusive("e"), false);
            line.schedule();
            assert!(line.told(excl_place));
            assert_eq!(line.state(excl_place), JobState::Queued, "an unready place is never admitted");
            assert_eq!(
                line.state(ready_shared_1),
                JobState::Running,
                "next ready entry takes the free GPU when POS 1 is not ready"
            );
            assert_eq!(
                line.state(ready_shared_2),
                JobState::Running,
                "fitting ready shared job packs within the running horizon"
            );
            assert_eq!(
                line.state(long_shared),
                JobState::Queued,
                "once GPU is busy, unparked preparing exclusive still enforces backfill horizon"
            );
            assert_eq!(
                line.job(long_shared, |j| j.blocker.clone()),
                Some(Blocker { kind: BlockerKind::ExclusiveAhead, shares: vec!["a".into()] })
            );
            assert_eq!(line.state(ready_excl), JobState::Queued);
            // Once excl_place is ready and the running jobs finish, excl_place kept POS 1 and runs next.
            line.ready(excl_place).unwrap();
            line.d.with(|s| {
                s.job_mut(SIDE, ready_shared_1).unwrap().state = JobState::Done;
                s.job_mut(SIDE, ready_shared_2).unwrap().state = JobState::Done;
            });
            line.schedule();
            assert_eq!(line.state(excl_place), JobState::Running, "POS 1 keeps head-of-line priority once ready");
            assert_eq!(line.state(long_shared), JobState::Queued);
            assert_eq!(line.state(ready_excl), JobState::Queued);

            // 2) GPU free, POS 1 preparing exclusive (or shared), POS 2 ready exclusive, POS 3 ready shared:
            //    POS 2 (next ready in line) takes the free GPU ahead of POS 3.
            for head_spec in [exclusive("a"), spec(Some("a"))] {
                let mut line = Line::new(serde_json::json!({}));
                let head_place = line.enter(head_spec, true);
                let ready_excl = line.enter(exclusive("b"), false);
                let ready_shared = line.enter(spec(Some("c")), false);
                line.schedule();
                assert!(line.told(head_place));
                assert_eq!(line.state(head_place), JobState::Queued);
                assert_eq!(
                    line.state(ready_excl),
                    JobState::Running,
                    "ready exclusive at POS 2 takes free GPU ahead of POS 3 when POS 1 is not ready"
                );
                assert_eq!(line.state(ready_shared), JobState::Queued);
            }

            // 3) GPU busy with a shared job: a parked exclusive place lets a non-fitting ready shared job pass,
            //    whereas an unparked preparing exclusive blocks it.
            let mut line = Line::new(serde_json::json!({}));
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(20),
                    ..spec(Some("h"))
                },
                false,
            );
            line.schedule();
            assert_eq!(line.state(holder), JobState::Running);
            let parked_excl = line.enter(exclusive("a"), true);
            let long_shared = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..spec(Some("b"))
                },
                false,
            );
            line.schedule();
            assert!(line.told(parked_excl));
            assert_eq!(line.state(long_shared), JobState::Queued);
            line.wait(parked_excl, "waiting for host memory: 12884901888 bytes", true).unwrap();
            line.schedule();
            assert_eq!(line.state(long_shared), JobState::Running, "parked exclusive lets long shared pass");

            // 4) admit_members skips an unready group member.
            let line = Line::new(serde_json::json!({}));
            let (running, _a) = enter(&line.d, SIDE, spec(Some("g")), false, Some("group"));
            let (member, _b) = enter(&line.d, SIDE, spec(Some("g")), true, Some("group"));
            line.schedule();
            assert_eq!(line.state(running), JobState::Running);
            line.schedule();
            assert!(line.told(member));
            assert_eq!(line.state(member), JobState::Queued, "admit_members skips an unready place");
        }

        #[test]
        fn entries_ready_on_arrival_are_admitted_as_before_and_count_towards_telling() {
            let mut line = Line::new(serde_json::json!({}));
            let holder = line.enter(exclusive("a"), false);
            line.schedule();
            assert_eq!(line.state(holder), JobState::Running);
            let waiting: Vec<u64> = (0..4).map(|_| line.enter(exclusive("a"), false)).collect();
            let place = line.place("a");
            line.schedule();
            assert!(waiting.iter().all(|id| line.state(*id) == JobState::Queued));
            assert!(!line.told(place), "four counted entries of its own share stand ahead");
            assert_eq!(line.job(place, |j| j.reason.clone()).as_deref(), Some("placed: position 5"));
            let blocker = line.job(place, |j| j.blocker.clone()).unwrap();
            assert_eq!((blocker.kind, blocker.shares), (BlockerKind::PreparingAhead, vec!["a".to_string()]));
        }

        #[test]
        fn parked_places_count_for_nothing_and_count_again_once_unparked() {
            let mut line = Line::new(serde_json::json!({}));
            let places: Vec<u64> = (0..20).map(|_| line.place("a")).collect();
            line.schedule();
            assert_eq!(line.told_ids(&places).len(), 4);
            for parking in 0..10 {
                line.wait(places[parking], "waiting for host memory: 12884901888 bytes", true).unwrap();
                line.schedule();
                assert_eq!(line.told_ids(&places).len(), 5 + parking, "each parked place gives its count to the next");
            }
            assert_eq!(line.job(places[0], |j| j.reason.clone()).as_deref(), Some("parked: waiting for host memory: 12884901888 bytes"));
            line.wait(places[10], "waiting for host memory: 2147483648 bytes", false).unwrap();
            line.schedule();
            assert_eq!(line.told_ids(&places).len(), 14, "an unparked waiting place stays counted");
            assert_eq!(line.job(places[10], |j| j.reason.clone()).as_deref(), Some("preparing: waiting: waiting for host memory: 2147483648 bytes"));
            line.wait(places[0], "", false).unwrap();
            line.schedule();
            assert_eq!(line.told_ids(&places).len(), 14, "an unparked place is counted again; none is told while N or more are");
            assert!(line.told_records().iter().all(|r| crate::switch::preparation::Telling::obeyed(r).is_ok()));
        }

        #[test]
        fn a_new_share_is_told_whatever_parked_places_or_an_old_clients_backlog_stand_ahead() {
            let mut line = Line::new(serde_json::json!({}));
            let parked: Vec<u64> = (0..4).map(|_| line.place("a")).collect();
            line.schedule();
            for id in &parked {
                line.wait(*id, "large claim", true).unwrap();
            }
            let newcomer = line.place("b");
            line.schedule();
            assert!(line.told(newcomer));
            let mut line = Line::new(serde_json::json!({"preparation_lead_secs": 120.0}));
            let backlog: Vec<u64> = (0..100).map(|_| line.enter(exclusive("uid-1000"), false)).collect();
            let campaign = line.place("kernel-x");
            assert_eq!(line.order()[..3], [backlog[0], campaign, backlog[1]]);
            line.schedule();
            assert!(line.told(campaign), "entries behind a place never delay it");
        }

        #[test]
        fn later_arrivals_ahead_of_told_places_are_told_and_telling_is_never_taken_back() {
            let mut line = Line::new(serde_json::json!({}));
            let a: Vec<u64> = (0..4).map(|_| line.place("a")).collect();
            line.schedule();
            let b: Vec<u64> = (0..4).map(|_| line.enter(JobSpec { priority: 4, ..spec(Some("b")) }, true)).collect();
            assert_eq!(line.order(), [b.clone(), a.clone()].concat(), "the higher-priority places pass them");
            line.schedule();
            assert_eq!(line.told_ids(&[a.clone(), b.clone()].concat()).len(), 8, "all eight are told");
            let ninth = line.place("a");
            line.schedule();
            assert!(!line.told(ninth));
            line.wait(a[0], "large claim", true).unwrap();
            line.schedule();
            line.wait(a[0], "", false).unwrap();
            line.schedule();
            assert!(!line.told(ninth), "a parked place that unparks is counted again");
            assert_eq!(line.told_ids(&[a, b].concat()).len(), 8, "no told place is displaced");
        }

        #[test]
        fn the_share_floor_tells_each_shares_first_places_whatever_stands_ahead() {
            let mut line = Line::new(serde_json::json!({"preparation_places": 4, "preparation_places_per_share": 2}));
            let x: Vec<u64> = (0..4).map(|_| line.place("x")).collect();
            line.schedule();
            assert_eq!(line.told_ids(&x), x, "X0-X3 are told");
            let y: Vec<u64> = (0..6).map(|_| line.place("y")).collect();
            assert_eq!(line.order(), [x[0], y[0], x[1], y[1], x[2], y[2], x[3], y[3], y[4], y[5]]);
            line.schedule();
            assert_eq!(line.told_ids(&y), y[..2], "Y0 and Y1 by the line window");
            for id in &y[..2] {
                line.ready(*id).unwrap();
            }
            line.schedule();
            assert!(y[..2].iter().all(|id| line.state(*id) == JobState::Running));
            line.schedule();
            assert_eq!(line.told_ids(&y), y[..4], "Y2 by the window, Y3 by the floor alone");
            let records = line.told_records();
            let record = |id: u64| {
                let handle = line.job(id, |j| j.handle.clone());
                records.iter().find(|r| r["handle"] == handle).unwrap().clone()
            };
            assert_eq!(record(y[2])["counted_ahead"], 3);
            assert_eq!(record(y[3])["counted_ahead"], 5, "only the floor told Y3");
            assert_eq!(record(y[3])["counted_share_ahead"], 1);
            for id in &y[2..4] {
                line.ready(*id).unwrap();
            }
            line.schedule();
            line.schedule();
            for id in &y[4..] {
                line.ready(*id).unwrap();
            }
            line.schedule();
            assert!(y.iter().all(|id| line.state(*id) == JobState::Running), "every Y entry is admitted");
            assert!(x.iter().all(|id| line.state(*id) == JobState::Queued), "while X's told places still wait");
            for record in line.told_records() {
                crate::switch::preparation::Telling::obeyed(&record).unwrap();
            }
            // The priority case: a third Y place told by the floor alone.
            let mut line = Line::new(serde_json::json!({"preparation_places_per_share": 2}));
            let x: Vec<u64> = (0..4).map(|_| line.place("x")).collect();
            let y: Vec<u64> = (0..2).map(|_| line.enter(JobSpec { priority: -10, ..spec(Some("y")) }, true)).collect();
            line.schedule();
            assert_eq!(line.told_ids(&x), x);
            assert_eq!(line.told_ids(&y), y, "the floor tells both");
            let passing = line.enter(JobSpec { priority: -9, ..spec(Some("y")) }, true);
            assert_eq!(line.order(), [x.clone(), vec![y[0], passing, y[1]]].concat());
            line.schedule();
            assert!(line.told(passing), "three Y places are told by the floor alone");
            // One share alone gets the whole window; parked places count for neither condition.
            let mut line = Line::new(serde_json::json!({}));
            let alone: Vec<u64> = (0..6).map(|_| line.place("a")).collect();
            line.schedule();
            assert_eq!(line.told_ids(&alone), alone[..4]);
            let mut line = Line::new(serde_json::json!({"preparation_places_per_share": 2}));
            let lead: Vec<u64> = (0..4).map(|_| line.place("x")).collect();
            line.schedule();
            let parking: Vec<u64> = (0..4).map(|_| line.place("y")).collect();
            line.schedule();
            assert_eq!(line.told_ids(&parking), parking[..2]);
            for id in &parking[..2] {
                line.wait(*id, "large claim", true).unwrap();
            }
            line.schedule();
            assert!(line.told(parking[2]) && line.told(parking[3]), "a share whose K places park tells its next places");
            assert_eq!(line.told_ids(&lead), lead);
        }

        #[test]
        fn a_config_whose_floor_exceeds_its_window_is_refused() {
            let dir = StateDir::new();
            let path = dir.path().join("switch.json");
            std::fs::write(&path, br#"{"listen":[],"preparation_places":2,"preparation_places_per_share":3}"#).unwrap();
            let refused = crate::switch::config::SwitchConfig::load(&path).unwrap_err();
            assert!(refused.contains("preparation_places_per_share"), "{refused}");
            std::fs::write(&path, br#"{"listen":[]}"#).unwrap();
            let defaults = crate::switch::config::SwitchConfig::load(&path).unwrap();
            assert_eq!(
                (
                    defaults.preparation_places,
                    defaults.preparation_places_per_share,
                    defaults.preparation_lead_secs
                ),
                (4, 0, 45.0)
            );
            std::fs::write(&path, br#"{"listen":[],"preparation_lead_secs":-1.0}"#).unwrap();
            let neg = crate::switch::config::SwitchConfig::load(&path).unwrap_err();
            assert!(neg.contains("preparation_lead_secs"), "{neg}");
        }

        #[test]
        fn preparation_requests_are_for_told_places_and_ready_figures_are_final() {
            let mut line = Line::new(serde_json::json!({"preparation_places": 1, "preparation_places_per_share": 1}));
            let told = line.place("a");
            let untold = line.place("a");
            let ready = line.enter(spec(Some("b")), false);
            line.schedule();
            assert!(line.told(told) && !line.told(untold));
            assert!(line.ready(untold).unwrap_err().contains("told place"));
            assert!(line.wait(untold, "claim", false).unwrap_err().contains("told place"));
            assert!(line.ready(ready).unwrap_err().contains("told place"));
            let invalid = ReadyFigures { vram: 0, expected_runtime_secs: Some(60), max_runtime_secs: None, shutdown_grace_secs: None };
            let refused = line.d.update(|s| crate::switch::preparation::ready(s.job_mut(SIDE, told).unwrap(), invalid));
            assert!(refused.unwrap_err().contains("--vram"), "a shared place declares its VRAM");
            line.ready(told).unwrap();
            line.ready(told).unwrap();
            let changed = ReadyFigures { vram: 2 << 30, expected_runtime_secs: Some(60), max_runtime_secs: None, shutdown_grace_secs: Some(5.0) };
            let refused = line.d.update(|s| crate::switch::preparation::ready(s.job_mut(SIDE, told).unwrap(), changed));
            assert!(refused.unwrap_err().contains("cannot change"));
            line.job(told, |j| assert_eq!((j.spec.expected_runtime_secs, j.shutdown_grace_secs), (Some(60), Some(5.0))));
        }

        #[test]
        fn a_preparing_exclusive_place_is_no_waiting_exclusive() {
            let mut line = Line::new(serde_json::json!({}));
            let place = line.enter(exclusive("a"), true);
            line.schedule();
            assert!(line.told(place));
            assert!(!line.d.with(|s| census(s, SIDE, None).exclusive_waiting));
            line.ready(place).unwrap();
            assert!(line.d.with(|s| census(s, SIDE, None).exclusive_waiting));
        }

        #[test]
        fn places_survive_a_restore() {
            let mut line = Line::new(serde_json::json!({}));
            let ready = line.place("a");
            let parked = line.place("a");
            let untold: Vec<u64> = (0..4).map(|_| line.place("a")).collect();
            line.schedule();
            line.ready(ready).unwrap();
            line.wait(parked, "large claim", true).unwrap();
            crate::switch::persist::save(&line.d);
            let (successor, _other) = daemon(serde_json::json!({"state_dir": line.dir.path()}));
            crate::switch::persist::restore(&successor).expect("the saved state restores");
            successor.with(|s| {
                let place = |id: u64| s.job(SIDE, id).unwrap().place.clone().unwrap();
                assert!(place(ready).told() && place(ready).ready.is_some());
                assert!(place(parked).parked && place(parked).waiting.as_deref() == Some("large claim"));
                assert!(!place(untold[3]).told());
                assert_eq!(s.job(SIDE, ready).unwrap().share, "a");
            });
        }

        #[test]
        fn an_open_grants_telemetry_survives_a_restore_and_a_finished_jobs_is_not_saved() {
            let mut line = Line::new(serde_json::json!({}));
            let running = line.enter(exclusive("a"), false);
            let finished = line.enter(exclusive("a"), false);
            line.schedule();
            assert_eq!((line.state(running), line.state(finished)), (JobState::Running, JobState::Queued));
            let figures = crate::gpu::Figures { power_draw: Some(400.0), ..Default::default() };
            let reading = crate::switch::telemetry::Reading { card: &figures, vram: Some(1 << 30), sm: 50, memory: 20, shared: false };
            let (before, sealed) = line.d.update(|s| {
                let job = s.job_mut(SIDE, running).unwrap();
                let window = job.open_grant().expect("a running grant is open");
                job.telemetry.observe(window, window + 1, &reading, u64::MAX);
                job.telemetry.observe(window, window + 1_000_000_000, &reading, u64::MAX);
                let ending = s.job_mut(SIDE, finished).unwrap();
                ending.telemetry.observe(1, 2, &reading, u64::MAX);
                end_job(&line.d, s, SIDE, finished, JobState::Cancelled, "left".into());
                let sealed = s.job(SIDE, finished).unwrap().telemetry.recording().is_none();
                (s.job(SIDE, running).unwrap().telemetry.summary(), sealed)
            });
            assert_eq!(before.as_ref().map(|summary| summary.samples), Some(2));
            assert!(sealed, "the finished history keeps only figures");
            crate::switch::persist::save(&line.d);
            let (successor, _other) = daemon(serde_json::json!({"state_dir": line.dir.path()}));
            crate::switch::persist::restore(&successor).expect("the saved state restores");
            successor.with(|s| {
                assert_eq!(s.job(SIDE, running).unwrap().telemetry.summary(), before);
                assert_eq!(s.job(SIDE, finished).unwrap().telemetry.summary(), None, "reported, not saved");
            });
        }

        /// The calling thread's CPU time: what the work it runs costs, however loaded the host is.
        /// Scheduling and showing 1,000 places of 7 shares costs under 50 ms of the test thread's CPU time; both run
        /// on that thread alone. Arriving in turn, the places keep their arrival order. The window (N = 4) tells
        /// places 1-4 and the share floor (K = 2) places 5-14, each share's first two; the other 986 wait untold
        /// behind all seven shares. No place is ready, so none is admitted.
        #[test]
        fn a_thousand_places_are_scheduled_and_shown_within_fifty_milliseconds() {
            let mut line = Line::new(serde_json::json!({"preparation_places_per_share": 2}));
            let places: Vec<u64> = (0..1000).map(|index| line.place(&format!("share-{}", index % 7))).collect();
            let (cpu, wall) = (crate::posix_clock::thread_cpu(), Instant::now());
            line.schedule();
            let status = line.d.with(|s| crate::switch::view::status(&line.d, s, SIDE, None, Instant::now()));
            let (cpu, wall) = (crate::posix_clock::thread_cpu() - cpu, wall.elapsed());
            eprintln!("a thousand places: scheduled and shown in {cpu:?} of CPU time, {wall:?} of wall time");
            assert!(cpu < Duration::from_millis(50), "{cpu:?} of CPU time ({wall:?} of wall time)");
            assert_eq!(status.jobs.len(), 1000);
            let shown: HashMap<u64, _> = status.jobs.iter().map(|job| (job.id, job)).collect();
            assert_eq!(shown.len(), 1000, "the status shows 1,000 distinct entries");
            for (index, id) in places.iter().enumerate() {
                assert_eq!((shown[id].state, shown[id].position), (JobState::Queued, Some(index + 1)));
            }
            let (told, placed): (Vec<u64>, Vec<u64>) = places
                .iter()
                .copied()
                .partition(|id| shown[id].preparation.as_ref().is_some_and(|place| place.told_at.is_some()));
            assert_eq!(told, places[..14], "the window tells four, the share floor each share's first two");
            assert_eq!(placed, places[14..]);
            for id in &told {
                assert_eq!((shown[id].reason.as_deref(), &shown[id].blocker), (Some("preparing"), &None));
            }
            let ahead = Blocker {
                kind: BlockerKind::PreparingAhead,
                shares: (0..7).map(|share| format!("share-{share}")).collect(),
            };
            for (index, id) in placed.iter().enumerate() {
                let reason = format!("placed: position {}", index + 15);
                assert_eq!((shown[id].reason.as_ref(), shown[id].blocker.as_ref()), (Some(&reason), Some(&ahead)));
            }
            assert_eq!(line.told_records().len(), 14);
        }

        #[test]
        fn status_shows_each_entrys_share_reason_and_blocker() {
            // NInfer owning the GPU.
            let mut line = Line::new(serde_json::json!({}));
            let waiting = line.enter(spec(Some("y")), false);
            line.d.with(|s| s.ninfer.phase = NPhase::Serving);
            line.schedule();
            let own = line.d.with(|s| crate::switch::view::own_job_of(s, SIDE, s.job(SIDE, waiting).unwrap()));
            assert_eq!(own.share.as_deref(), Some("y"));
            assert!(own.reason.unwrap().starts_with("NInfer holds the GPU"));
            assert_eq!(own.blocker.unwrap().kind, BlockerKind::Ninfer);
            // A foreign exclusive job running.
            let mut line = Line::new(serde_json::json!({}));
            let holder = line.enter(exclusive("x"), false);
            line.schedule();
            let shared = line.enter(spec(Some("y")), false);
            line.schedule();
            assert_eq!(line.state(holder), JobState::Running);
            let blocker = line.job(shared, |j| j.blocker.clone()).unwrap();
            assert_eq!((blocker.kind, blocker.shares), (BlockerKind::ExclusiveRunning, vec!["x".to_string()]));
            // A foreign exclusive entry ahead.
            let mut line = Line::new(serde_json::json!({}));
            let running = line.enter(spec(Some("z")), false);
            line.schedule();
            let ahead = line.enter(exclusive("x"), false);
            let behind = line.enter(JobSpec { expected_runtime_secs: None, ..spec(Some("y")) }, false);
            line.schedule();
            assert_eq!(line.state(running), JobState::Running);
            assert_eq!(line.job(ahead, |j| j.blocker.clone()).unwrap().kind, BlockerKind::VramRoom);
            let blocker = line.job(behind, |j| j.blocker.clone()).unwrap();
            assert_eq!((blocker.kind, blocker.shares), (BlockerKind::ExclusiveAhead, vec!["x".to_string()]));
            // A fitting foreign shared lease sets none.
            let fitting = line.enter(spec(Some("y")), false);
            line.d.with(|s| s.job_mut(SIDE, ahead).unwrap().state = JobState::Cancelled);
            line.schedule();
            assert_eq!(line.state(fitting), JobState::Running);
            assert_eq!(line.job(fitting, |j| j.blocker.clone()), None);
        }

        #[test]
        fn a_foreign_vram_shortage_is_a_vram_room_blocker() {
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({"nvml": mock}));
            // A configured card starts unread: an initial sample with no foreign process admits the holder.
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(&line, crate::gpu::Sample { memory: Some((24 << 30, 24 << 30)), ..Default::default() });
            let holder = line.enter(JobSpec { vram: 20 << 30, ..spec(Some("x")) }, false);
            line.schedule();
            assert_eq!(line.state(holder), JobState::Running);
            observe(
                &line,
                crate::gpu::Sample {
                    compute: vec![(std::process::id(), Some(20 << 30))],
                    memory: Some((24 << 30, 4 << 30)),
                    ..Default::default()
                },
            );
            let short = line.enter(JobSpec { vram: 8 << 30, ..spec(Some("y")) }, false);
            line.schedule();
            assert_eq!(line.state(short), JobState::Queued);
            let blocker = line.job(short, |j| j.blocker.clone()).unwrap();
            assert_eq!((blocker.kind, blocker.shares), (BlockerKind::VramRoom, vec!["x".to_string()]));
        }

        #[test]
        fn a_fabricated_told_record_that_meets_neither_condition_is_rejected() {
            let record = |ahead: u64, share: u64| serde_json::json!({"event":"told","counted_ahead":ahead,
                "counted_share_ahead":share,"preparation_places":4,"preparation_places_per_share":2});
            assert!(crate::switch::preparation::Telling::obeyed(&record(3, 3)).is_ok());
            assert!(crate::switch::preparation::Telling::obeyed(&record(5, 1)).is_ok());
            assert!(crate::switch::preparation::Telling::obeyed(&record(4, 2)).is_err());
            assert!(crate::switch::preparation::Telling::obeyed(&serde_json::json!({"event":"told"})).is_err());
        }

        #[test]
        fn long_exclusive_holder_delays_place_wakeup_until_remaining_within_lead_time() {
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..exclusive("holder")
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            let default_place = line.enter(exclusive("a"), true);
            let custom_behind = line.enter(
                JobSpec {
                    prepare_lead_secs: Some(120.0),
                    ..exclusive("b")
                },
                true,
            );

            // At t0 + 100s (remaining 200s): neither wakes.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(100)));
            assert!(!line.told(default_place));
            assert!(!line.told(custom_behind));

            // At t0 + 180s (remaining 120s): default_place (60s) is still ahead and untold,
            // so custom_behind's true shadow wait is 180s (> 120s) and it must not leapfrog POS 1.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(180)));
            assert!(!line.told(default_place));
            assert!(!line.told(custom_behind));

            // At t0 + 239s (remaining 61s): custom_behind's true shadow wait is 61 + 60 = 121s (> 120s),
            // so both are still asleep.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(239)));
            assert!(!line.told(default_place));
            assert!(!line.told(custom_behind));

            // At t0 + 240s (remaining 60s): custom_behind's true shadow wait is 60 + 60 = 120s (<= 120s),
            // so its explicit `--prepare-lead-secs 120` wakes on schedule while default_place (45s) stays asleep.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(240)));
            assert!(!line.told(default_place));
            assert!(line.told(custom_behind));

            // At t0 + 255s (remaining 45s): default 45s wakes on time.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(255)));
            assert!(line.told(default_place));
            assert!(line.told(custom_behind));

            // A custom 120s lead place at POS 1 wakes at remaining = 120s (t0 + 180s), not at 121s.
            let mut line_custom = Line::new(serde_json::json!({}));
            let h2 = line_custom.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..exclusive("holder")
                },
                false,
            );
            line_custom.d.with(|s| schedule_at(&line_custom.d, s, t0));
            assert_eq!(line_custom.state(h2), JobState::Running);
            let custom_head = line_custom.enter(
                JobSpec {
                    prepare_lead_secs: Some(120.0),
                    ..exclusive("b")
                },
                true,
            );
            line_custom.d.with(|s| schedule_at(&line_custom.d, s, t0 + Duration::from_secs(179)));
            assert!(!line_custom.told(custom_head));
            line_custom.d.with(|s| schedule_at(&line_custom.d, s, t0 + Duration::from_secs(180)));
            assert!(line_custom.told(custom_head));

            for record in line.told_records().into_iter().chain(line_custom.told_records()) {
                crate::switch::preparation::Telling::obeyed(&record).unwrap();
            }
        }

        #[test]
        fn early_finish_of_exclusive_holder_immediately_wakes_queued_place() {
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..exclusive("holder")
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            let place = line.enter(exclusive("a"), true);
            let t1 = t0 + Duration::from_secs(10);
            line.d.with(|s| schedule_at(&line.d, s, t1));
            assert!(!line.told(place), "remaining 290s > 45s keeps place asleep");

            line.d.with(|s| {
                finish_run(&line.d, s, SIDE, holder, Some(0), None);
                schedule_at(&line.d, s, t1);
            });
            assert!(line.told(place), "early holder completion wakes queued place immediately");
        }

        #[test]
        fn easy_backfill_wakes_short_fitting_shared_place_behind_exclusive_and_keeps_long_asleep() {
            const GIB: u64 = 1 << 30;
            const HOLDER_PID: u32 = 2_000_000_000;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({"nvml": mock}));
            let t0 = Instant::now();
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            let running_shared = line.enter(
                JobSpec {
                    vram: 10 * GIB,
                    expected_runtime_secs: Some(300),
                    ..spec(Some("r"))
                },
                false,
            );
            line.d.with(|s| {
                s.job_mut(SIDE, running_shared).unwrap().pid_host = Some(HOLDER_PID);
                schedule_at(&line.d, s, t0);
            });
            assert_eq!(line.state(running_shared), JobState::Running);

            observe(
                &line,
                crate::gpu::Sample {
                    compute: vec![(HOLDER_PID, Some(10 * GIB))],
                    memory: Some((32 * GIB, 22 * GIB)),
                    ..Default::default()
                },
            );

            // Queue behind the 300s running shared job (22 GiB free):
            // 1) exclusive place (blocked until 300s -> asleep, sets exclusive_barrier)
            // 2) short shared place (8 GiB, 120s <= 300s) -> wakes immediately for EASY backfill
            // 3) oversized shared place (20 GiB > remaining 14 GiB, 60s) -> stays asleep
            // 4) long shared place (4 GiB, 400s > 300s) -> stays asleep
            let excl = line.enter(exclusive("s"), true);
            let short_fit = line.enter(
                JobSpec {
                    vram: 8 * GIB,
                    expected_runtime_secs: Some(120),
                    ..spec(Some("s"))
                },
                true,
            );
            let too_big = line.enter(
                JobSpec {
                    vram: 20 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("s"))
                },
                true,
            );
            let long_shared = line.enter(
                JobSpec {
                    vram: 4 * GIB,
                    expected_runtime_secs: Some(400),
                    ..spec(Some("s"))
                },
                true,
            );

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert!(!line.told(excl), "exclusive waits 299s > 45s");
            assert!(line.told(short_fit), "short fitting shared place wakes immediately for EASY backfill");
            assert!(!line.told(too_big), "oversized shared place does not fit remaining backfill VRAM");
            assert!(!line.told(long_shared), "long shared place exceeds backfill window behind exclusive");
        }

        #[test]
        fn unknown_duration_exclusive_wakes_only_head_and_ninfer_serving_wakes_none_until_switch() {
            // Unknown-duration running exclusive wakes only position 0 (eff_counted == 0).
            let mut line = Line::new(serde_json::json!({}));
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: None,
                    ..exclusive("holder")
                },
                false,
            );
            line.schedule();
            assert_eq!(line.state(holder), JobState::Running);
            let places: Vec<u64> = (0..4).map(|_| line.enter(exclusive("a"), true)).collect();
            line.schedule();
            assert_eq!(line.told_ids(&places), vec![places[0]], "only head wakes behind unknown-duration exclusive");

            // NInfer serving wakes 0 places until switch_requested = true.
            let mut line = Line::new(serde_json::json!({}));
            line.d.with(|s| {
                s.serve_wanted = true;
                s.ninfer.phase = NPhase::Serving;
            });
            let places: Vec<u64> = (0..4).map(|_| line.enter(exclusive("a"), true)).collect();
            line.schedule();
            assert!(line.told_ids(&places).is_empty(), "NInfer serving wakes 0 places");

            line.d.with(|s| {
                s.switch_requested = true;
            });
            line.schedule();
            assert_eq!(
                line.told_ids(&places),
                vec![places[0]],
                "switch_requested allows head exclusive place to wake (remaining 0s <= 45s)"
            );
        }

        #[test]
        fn untold_exclusive_place_blocks_long_shared_and_coop_jobs_while_allowing_fitting_backfill() {
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..spec(Some("holder"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            // Exclusive place stays untold (remaining 290s > 45s) yet must still enforce shared_horizon.
            let excl = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(7200),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let long_coop = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(3961),
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let unknown_shared = line.enter(
                JobSpec {
                    expected_runtime_secs: None,
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let short_fit = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(120),
                    ..spec(Some("uid-1000"))
                },
                false,
            );

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(10)));
            assert!(!line.told(excl), "exclusive place stays untold at 290s remaining");
            assert_eq!(line.state(long_coop), JobState::Queued, "long coop must not jump untold exclusive");
            assert_eq!(line.state(unknown_shared), JobState::Queued, "unknown-estimate shared must not jump untold exclusive");
            assert_eq!(
                line.job(long_coop, |j| j.blocker.clone()),
                Some(Blocker { kind: BlockerKind::ExclusiveAhead, shares: vec!["uid-1000".into()] })
            );
            assert_eq!(line.state(short_fit), JobState::Running, "short shared still EASY-backfills within 290s");
        }

        #[test]
        fn cooperative_turn_caps_backfill_horizon_and_wakes_head_exclusive_without_deadlock() {
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let running_coop = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(3961),
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(running_coop), JobState::Running);

            // Queue exclusive place + jobs behind it at t0 + 200s (400s until turn=600, 3761s until expected=3961).
            let excl = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(7200),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let coop_450 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(450),
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let place_500 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(500),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let short_300 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(300),
                    ..spec(Some("uid-1000"))
                },
                false,
            );

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(200)));
            assert!(!line.told(excl), "400s until turn end > 45s lead");
            assert_eq!(line.state(coop_450), JobState::Queued, "450s exceeds remaining 400s of 600s turn");
            assert!(!line.told(place_500), "500s shared place must not wake past 400s turn horizon");
            assert_eq!(line.state(short_300), JobState::Running, "300s fits remaining 400s of turn");

            // Even while non-coop short_300 shares the GPU (others=1, all_cooperative=false), coop_450 stays blocked.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(201)));
            assert_eq!(line.state(coop_450), JobState::Queued, "non-coop companion must not inflate coop turn horizon");

            // Finish short_300, then verify excl wakes 45s before turn=600 (breaking exclusive_waiting deadlock).
            line.d.with(|s| {
                finish_run(&line.d, s, SIDE, short_300, Some(0), None);
                schedule_at(&line.d, s, t0 + Duration::from_secs(554));
            });
            assert!(!line.told(excl), "46s until turn end > 45s lead");

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(555)));
            assert!(line.told(excl), "45s before cooperative turn end wakes head exclusive place");

            // Once yield_sent is true, even a 1s shared job cannot backfill.
            let tiny = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(1),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| {
                s.job_mut(SIDE, running_coop).unwrap().yield_sent = true;
                schedule_at(&line.d, s, t0 + Duration::from_secs(556));
            });
            assert_eq!(line.state(tiny), JobState::Queued, "yielding job offers zero backfill horizon");

            // Unknown-estimate cooperative job still wakes head exclusive 45s before turn end without authorizing backfill.
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let unknown_coop = line.enter(
                JobSpec {
                    expected_runtime_secs: None,
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(unknown_coop), JobState::Running);
            let excl = line.enter(exclusive("uid-1000"), true);
            let short = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(10),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(100)));
            assert!(!line.told(excl), "unknown-estimate coop still uses turn=600 (500s > 45s)");
            assert_eq!(line.state(short), JobState::Queued, "unknown-estimate running job never authorizes backfill");
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(555)));
            assert!(line.told(excl), "unknown-estimate coop wakes head exclusive 45s before turn end");
        }

        #[test]
        fn cooperative_exclusive_holder_wakes_shared_and_exclusive_places_before_turn_and_ignores_idle_only() {
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let running_coop_excl = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(7200),
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..exclusive("uid-1000")
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(running_coop_excl), JobState::Running);

            // An idle-only waiter does not count as any_waiting or any_queued.
            let idle = line.enter(
                JobSpec {
                    idle_only: true,
                    idle_dwell_secs: Some(0.0),
                    ..spec(Some("bg"))
                },
                false,
            );
            assert!(!line.d.with(|s| s.any_waiting()));
            assert!(!line.d.with(|s| s.any_queued()));
            assert_eq!(line.state(idle), JobState::Queued);

            // A shared place queued behind the cooperative exclusive holder wakes 45s before turn=600.
            let shared_place = line.enter(spec(Some("uid-1000")), true);
            assert!(line.d.with(|s| s.any_queued()));
            assert!(!line.d.with(|s| s.any_waiting()), "unprepared shared place is not yet admissible");
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(554)));
            assert!(!line.told(shared_place), "46s until turn end > 45s lead");
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(555)));
            assert!(line.told(shared_place), "45s before coop exclusive turn end wakes waiting shared place");
            line.ready(shared_place).unwrap();
            assert!(line.d.with(|s| s.any_waiting()), "ready shared place triggers cooperative exclusive yield");

            // Unknown-estimate cooperative exclusive holder also wakes a waiting exclusive place at turn - 45s.
            let mut line = Line::new(serde_json::json!({}));
            let t0 = Instant::now();
            let unknown_coop_excl = line.enter(
                JobSpec {
                    expected_runtime_secs: None,
                    cooperative: true,
                    turn_secs: Some(600.0),
                    ..exclusive("uid-1000")
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(unknown_coop_excl), JobState::Running);
            let next_excl = line.enter(exclusive("uid-1000"), true);
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(554)));
            assert!(!line.told(next_excl));
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(555)));
            assert!(line.told(next_excl));
        }

        #[test]
        fn shared_wave_packing_tells_entire_wave1_together_and_defers_wave2_until_lead() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_max_jobs": 16,
                "preparation_memory_throttle": false
            }));
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            // 8 shared 4 GiB places fill Wave 1 (32 GiB); next 8 fill Wave 2 (32 GiB); then 1 exclusive (Wave 3).
            let shared4 = || JobSpec {
                mode: Mode::Shared,
                vram: 4 * GIB,
                category: crate::protocol::Category::Test,
                expected_runtime_secs: Some(120),
                ..spec(Some("uid-1000"))
            };
            let mut wave1 = Vec::new();
            let mut wave2 = Vec::new();
            for _ in 0..8 {
                wave1.push(line.enter(shared4(), true));
            }
            for _ in 0..8 {
                wave2.push(line.enter(shared4(), true));
            }
            let wave3 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(120),
                    ..exclusive("uid-1000")
                },
                true,
            );

            line.schedule();
            assert_eq!(
                line.told_ids(&wave1),
                wave1,
                "all 8 fitting shared jobs in Wave 1 must prepare together, not be cut at 4"
            );
            assert!(
                line.told_ids(&wave2).is_empty(),
                "Wave 2 (eta=120s > 45s) must stay asleep while Wave 1 is expected to run 120s"
            );
            assert!(!line.told(wave3), "Wave 3 stays asleep");

            // Now record 1 fast completion for this exact workload (prep=10s, gpu=1.0s): Wave 2's
            // calibrated eta drops from 120s to 1.0s (<= lead), so ALL 8 of Wave 2 wake!
            let probe = line.enter(shared4(), true);
            line.d.with(|s| {
                let j = s.job_mut(SIDE, probe).unwrap();
                j.state = JobState::Done;
                j.runs = 1;
                j.started_at = Some(1000.0);
                j.finished_at = Some(1001.0);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(990.0);
                p.ready_at = Some(1000.0);
            });
            line.schedule();
            assert_eq!(
                line.told_ids(&wave2),
                wave2,
                "after observing 1.0s GPU runtime, all 8 jobs in Wave 2 wake together (total 16 <= max_jobs)"
            );
            assert!(!line.told(wave3), "Wave 3 hits preparation_max_jobs=16 ceiling");
        }

        #[test]
        fn running_shared_staggered_departures_prepare_parallel_replacements_not_serial() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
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
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            // 5 running 6 GiB shared jobs (30 GiB on a 32 GiB card) finishing at staggered times:
            // 5s, 8s, 11s, 14s, 18s from `t_now`.
            let t_now = Instant::now();
            let remaining = [5u64, 8, 11, 14, 18];
            let mut running = Vec::new();
            for &rem in &remaining {
                let id = line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 6 * GIB,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(rem as i64),
                        ..spec(Some("uid-1000"))
                    },
                    false,
                );
                running.push(id);
            }
            line.d.with(|s| schedule_at(&line.d, s, t_now));
            for &id in &running {
                assert_eq!(line.state(id), JobState::Running);
            }

            // Queue 10 more 6 GiB shared places with 22s runtime:
            // Wave 1 (5 replacements) enters at [5, 8, 11, 14, 18]s -> ALL 5 fit in parallel within lead=45s!
            // Wave 2 (next 5) enters at [27, 30, 33, 36, 40]s -> ALL 5 also within lead=45s!
            // With the old bug, `vram_releases` serialized them at [5, 27, 49, 71, 93]s, leaving 3..10 asleep!
            let mut queued = Vec::new();
            for _ in 0..10 {
                queued.push(line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 6 * GIB,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(22),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            // Add an 11th job whose earliest slot is 27+22 = 49s > 45s lead.
            let distant = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(22),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line.d.with(|s| schedule_at(&line.d, s, t_now));
            assert_eq!(
                line.told_ids(&queued),
                queued,
                "all 10 queued replacements (5 at t=5..18s and 5 at t=27..40s) must prepare in parallel"
            );
            assert!(
                !line.told(distant),
                "11th job (shadow_wait=49s > 45s lead) must stay asleep"
            );
        }

        #[test]
        fn observed_settled_vram_packs_full_concurrent_shared_wave_and_wakes_backfill() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": false
            }));
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let obs = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            // Seed 2 completed 8 GiB shared jobs that settled via `settle_vram` down to 3 GiB.
            for i in 0..2 {
                let id = line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Accuracy,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line.d.with(|s| {
                    let j = s.job_mut(SIDE, id).unwrap();
                    j.label = Some(format!("moe-headroom case{i}"));
                    j.state = JobState::Done;
                    j.runs = 1;
                    j.started_at = Some(1000.0 + i as f64 * 200.0);
                    j.finished_at = Some(1120.0 + i as f64 * 200.0);
                    j.settled_vram = Some(3 * GIB);
                });
            }

            // Queue 12 identical 8 GiB shared places (120s runtime) on a 32 GiB card:
            // Raw declared VRAM only fits 4 (4*8 = 32 GiB), whereas after settling to 3 GiB,
            // 9 jobs fit concurrently (8*3 + 8 = 32 GiB, while the 10th needs 9*3 + 8 = 35 > 32 GiB
            // and must wait 120s for the first jobs to finish).
            let mut places = Vec::new();
            for i in 0..12 {
                let id = line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Accuracy,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line.d.with(|s| {
                    s.job_mut(SIDE, id).unwrap().label = Some(format!("moe-headroom q{i}"));
                });
                places.push(id);
            }
            line.schedule();
            assert_eq!(
                line.told_ids(&places),
                places[..9],
                "settled-VRAM packing must wake all 9 concurrently fitting jobs (8*3G + 8G = 32G) and defer 10..12"
            );

            // Part B: non-settling workload (settled_vram = None) must NEVER over-prepare beyond raw declared VRAM.
            let mut line_non_settling = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": false
            }));
            observe(
                &line_non_settling,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            for i in 0..2 {
                let id = line_non_settling.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line_non_settling.d.with(|s| {
                    let j = s.job_mut(SIDE, id).unwrap();
                    j.label = Some(format!("unsettled-kernel case{i}"));
                    j.state = JobState::Done;
                    j.runs = 1;
                    j.started_at = Some(1000.0 + i as f64 * 200.0);
                    j.finished_at = Some(1120.0 + i as f64 * 200.0);
                    j.settled_vram = None;
                });
            }
            let mut ns_places = Vec::new();
            for i in 0..8 {
                let id = line_non_settling.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line_non_settling.d.with(|s| {
                    s.job_mut(SIDE, id).unwrap().label = Some(format!("unsettled-kernel q{i}"));
                });
                ns_places.push(id);
            }
            line_non_settling.schedule();
            assert_eq!(
                line_non_settling.told_ids(&ns_places),
                ns_places[..4],
                "non-settling workloads must pack strictly by declared VRAM (4*8G = 32G)"
            );

            // Part C: EASY backfill behind running unsettled jobs from a historically-settling bucket.
            let mut line_bf = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": false
            }));
            observe(
                &line_bf,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let seed = line_bf.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 8 * GIB,
                    category: crate::protocol::Category::Accuracy,
                    expected_runtime_secs: Some(120),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line_bf.d.with(|s| {
                let j = s.job_mut(SIDE, seed).unwrap();
                j.label = Some("moe-headroom seed".into());
                j.state = JobState::Done;
                j.runs = 1;
                j.started_at = Some(1000.0);
                j.finished_at = Some(1120.0);
                j.settled_vram = Some(3 * GIB);
            });
            let t0 = Instant::now();
            // 4 running 8 GiB jobs fill 32 GiB declared, leaving 0 GiB at t=0,
            // but they just started (elapsed=1s) and will settle to 3 GiB each (total 12 GiB -> 20 GiB free!).
            for i in 0..4 {
                let id = line_bf.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Accuracy,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    false,
                );
                line_bf.d.with(|s| {
                    s.job_mut(SIDE, id).unwrap().label = Some(format!("moe-headroom run{i}"));
                });
            }
            line_bf.d.with(|s| schedule_at(&line_bf.d, s, t0));
            // Exclusive barrier at POS 1, followed by 2 short (60s <= 119s) shared places.
            let excl = line_bf.enter(
                JobSpec {
                    expected_runtime_secs: Some(120),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let mut bf_places = Vec::new();
            for i in 0..2 {
                let id = line_bf.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        category: crate::protocol::Category::Accuracy,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line_bf.d.with(|s| {
                    s.job_mut(SIDE, id).unwrap().label = Some(format!("moe-headroom bf{i}"));
                });
                bf_places.push(id);
            }
            line_bf.d.with(|s| schedule_at(&line_bf.d, s, t0 + Duration::from_secs(1)));
            assert!(!line_bf.told(excl), "exclusive barrier waits 119s > 45s lead");
            assert_eq!(
                line_bf.told_ids(&bf_places),
                bf_places,
                "both short shared backfill places must wake immediately as the 4 running jobs are about to settle"
            );
        }

        #[test]
        fn teardown_retention_draining_vram_still_allows_parallel_shared_wave_preparation() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": false
            }));
            let obs0 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs0));

            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(120),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| {
                s.job_mut(SIDE, holder).unwrap().pid_host = Some(4242);
                schedule_at(&line.d, s, t0);
            });
            assert_eq!(line.state(holder), JobState::Running);

            // Holder enters teardown while NVML still shows 18 GiB allocated by its PID (14 GiB free).
            line.d.with(|s| {
                let j = s.job_mut(SIDE, holder).unwrap();
                j.retention = Some(
                    crate::switch::retention::Retention::new(30.0, monotonic_ns(), now_unix())
                        .unwrap(),
                );
            });
            let obs1 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 14 * GIB)),
                    compute: vec![(4242, Some(18 * GIB))],
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs1));

            // 5 queued 6 GiB shared places (30 GiB total): 2 fit right now in 14 GiB, and the other 3
            // fit as soon as teardown finishes draining (~1s), so ALL 5 must wake together!
            let mut places = Vec::new();
            for _ in 0..5 {
                places.push(line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 6 * GIB,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(2)));
            assert_eq!(
                line.told_ids(&places),
                places,
                "draining teardown VRAM must not hide freeing room from the remaining 3 shared places"
            );
        }

        #[test]
        fn slow_preparing_head_on_empty_gpu_wakes_backup_respecting_ram_reserve_and_lets_it_run_immediately() {
            const GIB: u64 = 1 << 30;
            const GIB_KIB: u64 = 1024 * 1024;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *line.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 72 * GIB_KIB));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            let t0 = Instant::now();
            let big_spec = || JobSpec {
                expected_runtime_secs: Some(600),
                host_memory_bytes: Some(13 * GIB),
                ..exclusive("uid-1000")
            };
            let p1 = line.enter(big_spec(), true);
            let p2 = line.enter(big_spec(), true);
            let p3 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(5),
                    host_memory_bytes: Some(1 * GIB),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let p4 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(600),
                    host_memory_bytes: Some(1 * GIB),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let p5 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(600),
                    host_memory_bytes: Some(1 * GIB),
                    ..exclusive("uid-1000")
                },
                true,
            );
            let p6 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(600),
                    host_memory_bytes: Some(1 * GIB),
                    ..exclusive("uid-1000")
                },
                true,
            );

            // At t=0: GPU is empty; p1 wakes, p2 stays untold (600s > 45s lead and 13+13 > 24G ceiling).
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert!(line.told(p1));
            assert!(!line.told(p2));
            assert!(!line.told(p3));

            // At t=4s (< 5s backup threshold): still only p1 preparing.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(4)));
            assert!(!line.told(p2));
            assert!(!line.told(p3));

            // At t=5s: GPU still empty with zero ready jobs -> backup burst (places.min(4).max(2) = 4)
            // wakes p2..p5 despite 24G ceiling and 600s shadow_wait because 72 GiB available clears the
            // 16 GiB reserve; p6 stays untold beyond the burst cap.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(5)));
            assert!(line.told(p2), "slow head on empty GPU must wake p2 backup after 5s");
            assert!(line.told(p3), "backup burst wakes multiple jobs so fast jobs pipeline");
            assert!(line.told(p4));
            assert!(line.told(p5));
            assert!(!line.told(p6), "backup burst caps at 4 per 5s interval");

            // At t=9s (p2..p5 age=4s < 5s): p6 still untold.
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(9)));
            assert!(!line.told(p6));

            // When p2 finishes preparing, it immediately takes the empty GPU ahead of slow p1.
            line.ready(p2).unwrap();
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(9)));
            assert_eq!(line.state(p2), JobState::Running);
            assert_eq!(line.state(p1), JobState::Queued);

            // Tight-RAM reserve check: with 30 GiB available and 13 GiB head preparing, 13 GiB p2 would
            // breach the 16 GiB reserve (30 - 13 = 17 < 16 + 13), so the 1 GiB p3 wakes instead!
            let mut tight = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *tight.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 30 * GIB_KIB));
            let obs2 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            tight.d.observe(|s| crate::switch::card::observe(&tight.d, s, obs2));
            let q1 = tight.enter(big_spec(), true);
            let q2 = tight.enter(big_spec(), true);
            let q3 = tight.enter(
                JobSpec {
                    expected_runtime_secs: Some(5),
                    host_memory_bytes: Some(1 * GIB),
                    ..exclusive("uid-1000")
                },
                true,
            );
            tight.d.with(|s| schedule_at(&tight.d, s, t0));
            assert!(tight.told(q1));
            assert!(!tight.told(q2));
            assert!(!tight.told(q3));
            tight.d.with(|s| schedule_at(&tight.d, s, t0 + Duration::from_secs(4)));
            assert!(!tight.told(q2));
            assert!(!tight.told(q3));
            tight.d.with(|s| schedule_at(&tight.d, s, t0 + Duration::from_secs(5)));
            assert!(!tight.told(q2), "p2 would breach 16 GiB host-RAM reserve");
            assert!(tight.told(q3), "small job fitting reserve rescues the empty GPU");
        }

        #[test]
        fn large_shared_wave_not_truncated_at_16_and_not_split_by_ready_brake() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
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
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(10),
                    ..spec(Some("holder"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            // 2 Ready exclusive waves ahead (10s each -> total 30s <= 45s lead).
            let e1 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(10),
                    ..exclusive("uid-1000")
                },
                false,
            );
            let e2 = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(10),
                    ..exclusive("uid-1000")
                },
                false,
            );
            assert_eq!(line.state(e1), JobState::Queued);
            assert_eq!(line.state(e2), JobState::Queued);

            // Wave 3: 20 shared 1.5 GiB places (30 GiB total <= 32 GiB card).
            // First 16 arrive and become Ready (total 18 Ready jobs ahead >= max_ready_jobs=16).
            let mut wave3 = Vec::new();
            for _ in 0..16 {
                wave3.push(line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: GIB + GIB / 2,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert_eq!(line.told_ids(&wave3), wave3);
            for &id in &wave3 {
                line.ready(id).unwrap();
            }

            // Now 4 more 1.5 GiB shared places arrive in the SAME Wave 3 (20 * 1.5 = 30 GiB <= 32 GiB).
            // Neither the old max_jobs=16 default nor ready_brake may split Wave 3!
            let mut rest = Vec::new();
            for _ in 0..4 {
                rest.push(line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: GIB + GIB / 2,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(2)));
            assert_eq!(
                line.told_ids(&rest),
                rest,
                "remaining 4 shared places in the same fitting Wave 3 must wake without truncation or mid-wave ready_brake"
            );
        }

        #[test]
        fn adaptive_runtime_and_prep_time_pipeline_fast_jobs_ignoring_inflated_expected_secs() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            // Seed 1 completed fast job declaring 600s that took 12s to prepare and 0.6s on GPU.
            let seed = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line.d.with(|s| {
                let j = s.job_mut(SIDE, seed).unwrap();
                j.label = Some("engram-lookups case0".into());
                j.state = JobState::Done;
                j.runs = 1;
                j.started_at = Some(1000.0);
                j.finished_at = Some(1000.6);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(988.0);
                p.ready_at = Some(1000.0);
            });

            // Queue 36 identical 24 GiB shared places declaring 600s (1 job per wave on 32 GiB card).
            let mut places = Vec::new();
            for i in 0..36 {
                let id = line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 24 * GIB,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(600),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line.d.with(|s| s.job_mut(SIDE, id).unwrap().label = Some(format!("engram-lookups case{}", i + 1)));
                places.push(id);
            }

            line.schedule();
            assert_eq!(
                line.told_ids(&places).len(),
                32,
                "adaptive pipeline must ignore inflated 600s and wake up to default preparation_max_jobs=32"
            );

            // Ready-buffer brake: start a long Train job (not affected by Test history!) and mark 8 places Ready;
            // verify remaining untold places stay asleep even if max_jobs were higher.
            let mut line2 = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_max_jobs": 20,
                "preparation_memory_throttle": false
            }));
            observe(
                &line2,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let t0 = Instant::now();
            let train = line2.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    category: crate::protocol::Category::Train,
                    expected_runtime_secs: Some(450),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            // Seed 3 fast Test completions: must NOT contaminate Category::Train!
            for i in 0..3 {
                let done_test = line2.enter(
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        category: crate::protocol::Category::Test,
                        expected_runtime_secs: Some(450),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                );
                line2.d.with(|s| {
                    let j = s.job_mut(SIDE, done_test).unwrap();
                    j.state = JobState::Done;
                    j.runs = 1;
                    j.started_at = Some(500.0 + i as f64);
                    j.finished_at = Some(500.6 + i as f64);
                    let p = j.place.as_mut().unwrap();
                    p.told_at = Some(488.0 + i as f64);
                    p.ready_at = Some(500.0 + i as f64);
                });
            }
            line2.d.with(|s| schedule_at(&line2.d, s, t0));
            assert_eq!(line2.state(train), JobState::Running);
            let behind_train = line2.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line2.d.with(|s| schedule_at(&line2.d, s, t0 + Duration::from_secs(10)));
            assert!(
                !line2.told(behind_train),
                "fast Test history must not override a running Train job's remaining time"
            );
        }

        #[test]
        fn lindy_survival_and_stale_departure_card_prevent_over_preparation() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            // Seed 1 fast job (prep=10s -> adaptive lead ~16.5s, gpu=0.6s, exp=600s).
            let seed = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line.d.with(|s| {
                let j = s.job_mut(SIDE, seed).unwrap();
                j.state = JobState::Done;
                j.runs = 1;
                j.started_at = Some(1000.0);
                j.finished_at = Some(1000.6);
                let p = j.place.as_mut().unwrap();
                p.told_at = Some(990.0);
                p.ready_at = Some(1000.0);
            });

            // Start an unexpectedly slow job of the same workload, already running for 60s (> lead 16.5s).
            let t0 = Instant::now();
            let slow = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(slow), JobState::Running);

            let waiter = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    category: crate::protocol::Category::Test,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(60)));
            assert!(
                !line.told(waiter),
                "Lindy survival (elapsed 60s > adaptive lead ~16.5s) must stop waking behind a slow run"
            );

            // Stale-card check: a 24 GiB shared job runs on a 32 GiB card; right after another job leaves
            // (left_gpu_at set so sample is stale), a 24 GiB queued place must NOT assume infinite VRAM!
            let mut line2 = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            observe(
                &line2,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let t1 = Instant::now();
            let holder = line2.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(300),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line2.d.with(|s| schedule_at(&line2.d, s, t1));
            assert_eq!(line2.state(holder), JobState::Running);
            // Mark a departure after the card sample so fresh_after(left_gpu_at) is false.
            line2.d.with(|s| s.left_gpu_at = Some(Instant::now() + Duration::from_secs(1)));
            let big_waiter = line2.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(300),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let small_fit = line2.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line2.d.with(|s| schedule_at(&line2.d, s, t1 + Duration::from_secs(2)));
            assert!(
                !line2.told(big_waiter),
                "stale card after departure must still enforce 32G - 24G = 8G so 24G waiter stays asleep"
            );
            assert!(
                line2.told(small_fit),
                "6 GiB shared place still fits conservatively in 32G - 24G = 8G and wakes as Wave 0"
            );
        }

        #[test]
        fn preparing_shared_place_reserves_vram_against_crowding_ready_shared_and_coop_shared_yields_to_vram_waiter() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "coop_min_hold_secs": 180.0,
                "shared_turn_secs": 300.0,
                "preparation_memory_throttle": false
            }));
            let observe = |line: &Line, sample: crate::gpu::Sample| {
                let observation = crate::switch::card::tests::sampled(sample, Instant::now());
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));
            };
            observe(
                &line,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );

            // 1a) On a FREE 32 GiB GPU, if POS 1 (24 GiB shared place) is still preparing and POS 2
            //     (9 GiB ready shared) is already ready, POS 2 takes the free GPU immediately.
            let mut line_empty = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            observe(
                &line_empty,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let empty_big = line_empty.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let empty_ready = line_empty.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 9 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let t0 = Instant::now();
            line_empty.d.with(|s| schedule_at(&line_empty.d, s, t0));
            assert!(line_empty.told(empty_big));
            assert_eq!(
                line_empty.state(empty_ready),
                JobState::Running,
                "on an empty GPU, ready POS 2 takes the GPU immediately when POS 1 is not ready"
            );

            // 1b) While the GPU is BUSY with a 6 GiB shared job (leaving 26 GiB free on a 32 GiB card),
            //     a preparing 24 GiB shared place at POS 1 reserves its 24 GiB against a 9 GiB ready
            //     cooperative job (6 + 24 + 9 = 39 > 32), while a 2 GiB ready shared job (6 + 24 + 2 = 32)
            //     still coexists alongside both!
            let holder = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("holder"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);
            let big_place = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let crowding_coop = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 9 * GIB,
                    cooperative: true,
                    expected_runtime_secs: Some(720),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert!(line.told(big_place));
            assert_eq!(
                line.state(crowding_coop),
                JobState::Queued,
                "while GPU is busy, 9 GiB shared job must not crowd out preparing 24 GiB shared place"
            );

            // A 2 GiB ready shared job (6 + 24 + 2 = 32 <= 32) still fits beside holder and big_place!
            let mut line_fit = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            observe(
                &line_fit,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let holder_fit = line_fit.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("holder"))
                },
                false,
            );
            line_fit.d.with(|s| schedule_at(&line_fit.d, s, t0));
            assert_eq!(line_fit.state(holder_fit), JobState::Running);
            let big_p = line_fit.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(600),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let small_ready = line_fit.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 2 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line_fit.d.with(|s| schedule_at(&line_fit.d, s, t0 + Duration::from_secs(1)));
            assert!(line_fit.told(big_p));
            assert_eq!(
                line_fit.state(small_ready),
                JobState::Running,
                "2 GiB ready shared job still coexists beside 6 GiB holder and preparing 24 GiB shared place (32 <= 32)"
            );

            // 2) Cooperative shared job running (10 GiB) with a ready 24 GiB shared waiter blocked on
            //    VramRoom: cooperative shared MUST yield at min_hold (180s) instead of starving it!
            let mut line_coop = Line::new(serde_json::json!({
                "nvml": mock,
                "coop_min_hold_secs": 180.0,
                "shared_turn_secs": 300.0,
                "preparation_memory_throttle": false
            }));
            observe(
                &line_coop,
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
            );
            let coop = line_coop.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 10 * GIB,
                    cooperative: true,
                    expected_runtime_secs: Some(720),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line_coop.d.with(|s| reconcile(&line_coop.d, s, t0));
            assert_eq!(line_coop.state(coop), JobState::Running);
            let blocked_shared = line_coop.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line_coop.d.with(|s| reconcile(&line_coop.d, s, t0 + Duration::from_secs(10)));
            assert_eq!(line_coop.state(blocked_shared), JobState::Queued);
            assert!(
                line_coop.d.with(|s| s.shared_vram_waiting()),
                "24 GiB waiter blocked beside 10 GiB running shared job sets shared_vram_waiting"
            );
            assert!(!line_coop.job(coop, |j| j.yield_sent), "must not yield before min_hold");
            line_coop.d.with(|s| reconcile(&line_coop.d, s, t0 + Duration::from_secs(181)));
            assert!(
                line_coop.job(coop, |j| j.yield_sent),
                "cooperative shared job must yield at min_hold to a VRAM-blocked shared waiter"
            );
        }

        #[test]
        fn host_ram_budget_caps_heavy_places_without_double_counting_ready_places() {
            const GIB: u64 = 1 << 30;
            const GIB_KIB: u64 = 1024 * 1024;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": true
            }));
            *line.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 30 * GIB_KIB));
            let observation = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((64 * GIB, 64 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, observation));

            // 10 shared 4 GiB-VRAM places each declaring 4 GiB host RAM.
            // With 91 GiB total / 30 GiB avail -> max_host=24 GiB, reserve=16 GiB -> 14 GiB preparing headroom.
            // Must tell 3 (12 GiB <= 14 GiB), holding the 4th (16 GiB > 14 GiB).
            let mut ids = Vec::new();
            for _ in 0..10 {
                ids.push(line.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: Some(60),
                        host_memory_bytes: Some(4 * GIB),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            let t0 = Instant::now();
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(
                line.told_ids(&ids),
                ids[..3],
                "30 GiB avail with 16 GiB reserve allows 3 x 4 GiB preparing places (12 GiB)"
            );

            // Once those 3 places send Ready, their RSS is already reflected in MemAvailable (e.g. drops to 22 GiB).
            // Without double-counting Ready places against MemAvailable, total_preparing is 0 so the 4th wakes!
            for &id in &ids[..3] {
                line.ready(id).unwrap();
            }
            // Start an exclusive holder so the Ready places stay queued while we test telling the 4th.
            let mut line_ready = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": true
            }));
            *line_ready.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 30 * GIB_KIB));
            let obs2 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((64 * GIB, 64 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line_ready.d.observe(|s| crate::switch::card::observe(&line_ready.d, s, obs2));
            let holder = line_ready.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(20),
                    ..spec(Some("holder"))
                },
                false,
            );
            line_ready.d.with(|s| schedule_at(&line_ready.d, s, t0));
            assert_eq!(line_ready.state(holder), JobState::Running);

            let mut queued = Vec::new();
            for _ in 0..8 {
                queued.push(line_ready.enter(
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: Some(60),
                        host_memory_bytes: Some(4 * GIB),
                        ..spec(Some("uid-1000"))
                    },
                    true,
                ));
            }
            line_ready.d.with(|s| schedule_at(&line_ready.d, s, t0 + Duration::from_secs(1)));
            assert_eq!(line_ready.told_ids(&queued), queued[..3]);

            // Mark first 3 Ready and set MemAvailable to 22 GiB (simulating 8 GiB actual RSS allocated).
            // total_told = 12 GiB, total_preparing = 0 -> 22 - 0 = 22 >= 16 + 4 = 20 -> 4th wakes (16 GiB),
            // 5th would be 22 - 4 = 18 < 20 -> stays asleep!
            for &id in &queued[..3] {
                line_ready.ready(id).unwrap();
            }
            *line_ready.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 22 * GIB_KIB));
            line_ready.d.with(|s| schedule_at(&line_ready.d, s, t0 + Duration::from_secs(2)));
            assert_eq!(
                line_ready.told_ids(&queued),
                queued[..4],
                "Ready places must not be double-counted against MemAvailable; 4th wakes while 5th stays asleep"
            );

            // With plenty of MemAvailable (60 GiB), 16 x 4 GiB caps at 6 (24 GiB max_host), while
            // 16 x 1 GiB pipelines all 16 (16 GiB <= 24 GiB), and a 32 GiB head job still wakes.
            *line_ready.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 60 * GIB_KIB));
            line_ready.d.with(|s| schedule_at(&line_ready.d, s, t0 + Duration::from_secs(3)));
            assert_eq!(
                line_ready.told_ids(&queued),
                queued[..6],
                "24 GiB hard ceiling caps 4 GiB places at 6"
            );

            let mut line_big = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": true
            }));
            *line_big.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 12 * GIB_KIB));
            let obs3 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((64 * GIB, 64 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line_big.d.observe(|s| crate::switch::card::observe(&line_big.d, s, obs3));
            let huge_head = line_big.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    host_memory_bytes: Some(32 * GIB),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            line_big.d.with(|s| schedule_at(&line_big.d, s, t0));
            assert!(
                line_big.told(huge_head),
                "head job (eff_counted == 0) must still wake even if larger than max_host_bytes"
            );
        }

        #[test]
        fn stalled_places_auto_park_past_untold_and_drain_ready_jobs_without_cancellation() {
            // 1) Free GPU AB-BA immunity: POS 1..4 preparing exclusives, POS 5 untold, POS 6..7 ready exclusives.
            //    Because the GPU is free, r1 takes it IMMEDIATELY (0s stall wait), r2 runs next when r1 finishes,
            //    and p1 reclaims POS 1 as soon as it becomes Ready!
            let mut free_line = Line::new(serde_json::json!({
                "preparation_places": 4,
                "preparation_max_jobs": 4,
                "preparation_stall_secs": 60.0
            }));
            let short_excl = || JobSpec {
                expected_runtime_secs: Some(10),
                ..exclusive("uid-1000")
            };
            let fp1 = free_line.enter(short_excl(), true);
            let fp2 = free_line.enter(short_excl(), true);
            let fp3 = free_line.enter(short_excl(), true);
            let fp4 = free_line.enter(short_excl(), true);
            let fp5 = free_line.enter(short_excl(), true);
            let fr1 = free_line.enter(short_excl(), false);
            let fr2 = free_line.enter(short_excl(), false);

            let t0 = Instant::now();
            free_line.d.with(|s| schedule_at(&free_line.d, s, t0));
            assert_eq!(free_line.told_ids(&[fp1, fp2, fp3, fp4, fp5]), vec![fp1, fp2, fp3, fp4]);
            assert_eq!(free_line.state(fr1), JobState::Running, "fr1 takes free GPU immediately when head is unready");
            assert_eq!(free_line.state(fr2), JobState::Queued);
            free_line.d.with(|s| finish_run(&free_line.d, s, SIDE, fr1, Some(0), None));
            free_line.d.with(|s| schedule_at(&free_line.d, s, t0 + Duration::from_secs(5)));
            assert_eq!(free_line.state(fr2), JobState::Running, "fr2 takes free GPU while fp1..fp4 are still preparing");
            free_line.ready(fp1).unwrap();
            free_line.d.with(|s| finish_run(&free_line.d, s, SIDE, fr2, Some(0), None));
            free_line.d.with(|s| schedule_at(&free_line.d, s, t0 + Duration::from_secs(10)));
            assert_eq!(free_line.state(fp1), JobState::Running, "fp1 kept POS 1 and runs immediately once Ready");

            // 2) Busy shared GPU stall backstop: a shared holder runs (`exp=10s`), POS 1..4 are told
            //    exclusive places stuck waiting on host RAM, POS 5 is untold, POS 6..7 are Ready shared jobs
            //    (`exp=60s`, exceeding holder's 10s horizon). At 60s, ALL FOUR stalled places auto-park
            //    simultaneously without cancellation, p5 stays untold while Ready jobs drain, and r1/r2 enter!
            let mut line = Line::new(serde_json::json!({
                "preparation_places": 4,
                "preparation_max_jobs": 4,
                "preparation_stall_secs": 60.0
            }));
            let holder = line.enter(
                JobSpec {
                    expected_runtime_secs: Some(10),
                    ..spec(Some("holder"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            let p1 = line.enter(short_excl(), true);
            let p2 = line.enter(short_excl(), true);
            let p3 = line.enter(short_excl(), true);
            let p4 = line.enter(short_excl(), true);
            let p5 = line.enter(short_excl(), true);
            let r1 = line.enter(spec(Some("uid-1000")), false);
            let r2 = line.enter(spec(Some("uid-1000")), false);

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert_eq!(line.told_ids(&[p1, p2, p3, p4, p5]), vec![p1, p2, p3, p4]);
            assert_eq!(line.state(r1), JobState::Queued);

            // At 30s, clients report non-parked host-RAM waits: must NOT stall yet.
            for &id in &[p1, p2, p3, p4] {
                line.wait(id, "waiting for host memory: 2 GiB", false).unwrap();
            }
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(31)));
            assert_eq!(line.state(r1), JobState::Queued);
            assert!(!line.job(p1, |j| j.place.as_ref().unwrap().stalled));

            // At 60s, ALL FOUR stalled places auto-park simultaneously (no 4x60s cascade),
            // p5 stays untold while Ready jobs drain, and r1 + r2 enter beside holder on the same tick!
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(61)));
            for &id in &[p1, p2, p3, p4] {
                assert!(line.job(id, |j| j.place.as_ref().unwrap().stalled), "p{id} must stall");
                assert_eq!(line.state(id), JobState::Queued, "stalled place must never be cancelled");
            }
            assert!(!line.told(p5), "untold p5 must NOT wake while Ready backlog drains");
            assert_eq!(line.state(r1), JobState::Running, "r1 must bypass stalled p1..p4 and untold p5");
            assert_eq!(line.state(r2), JobState::Running, "r2 also shares beside holder");

            // Repeated non-empty preparation_wait while stalled must NOT flap/clear stalled.
            line.wait(p1, "still waiting for host memory: 2 GiB", false).unwrap();
            assert!(line.job(p1, |j| j.place.as_ref().unwrap().stalled));

            // Host RAM freed! p1 sends Ready (clears stalled), p2 clears its wait (clears stalled).
            line.ready(p1).unwrap();
            assert!(!line.job(p1, |j| j.place.as_ref().unwrap().stalled));
            line.wait(p2, "", false).unwrap();
            assert!(!line.job(p2, |j| j.place.as_ref().unwrap().stalled));

            // Finish shared jobs -> p1 kept POS 1 and runs immediately!
            line.d.with(|s| {
                finish_run(&line.d, s, SIDE, holder, Some(0), None);
                finish_run(&line.d, s, SIDE, r1, Some(0), None);
                finish_run(&line.d, s, SIDE, r2, Some(0), None);
            });
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(70)));
            assert_eq!(line.state(p1), JobState::Running, "p1 must reclaim POS 1 once Ready");
        }

        #[test]
        fn stall_timer_ignores_busy_gpu_and_handles_shared_vram_stall() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": false
            }));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            let t0 = Instant::now();
            // 1) Running exclusive job occupies GPU for 120s: told place at POS 1 must NOT stall while exclusive holds the GPU.
            let holder = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(20),
                    ..spec(Some("holder"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            let p1 = line.enter(exclusive("uid-1000"), true);
            let r1 = line.enter(exclusive("uid-1000"), false);
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert!(line.told(p1));
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(120)));
            assert!(
                !line.job(p1, |j| j.place.as_ref().unwrap().stalled),
                "place must not stall while an exclusive job holds the GPU"
            );

            // Once holder finishes at t=120s, GPU is free and r1 takes it IMMEDIATELY (no 60s wait, p1 never stalls).
            line.d.with(|s| finish_run(&line.d, s, SIDE, holder, Some(0), None));
            let obs2 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs2));
            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(120)));
            assert!(!line.job(p1, |j| j.place.as_ref().unwrap().stalled));
            assert_eq!(line.state(r1), JobState::Running, "r1 immediately takes the free GPU while p1 prepares");

            // 2) While a 6 GiB shared holder runs on a 32 GiB GPU, a preparing 24 GiB shared place blocking
            //    a Ready 24 GiB shared job (`exp=120s > holder 60s`) stalls at 60s and lets sr join!
            let mut line_sh = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": false
            }));
            let obs_sh = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line_sh.d.observe(|s| crate::switch::card::observe(&line_sh.d, s, obs_sh));
            let sh_holder = line_sh.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("holder"))
                },
                false,
            );
            line_sh.d.with(|s| schedule_at(&line_sh.d, s, t0));
            assert_eq!(line_sh.state(sh_holder), JobState::Running);
            let sp = line_sh.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            let sr = line_sh.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 24 * GIB,
                    expected_runtime_secs: Some(120),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line_sh.d.with(|s| schedule_at(&line_sh.d, s, t0 + Duration::from_secs(1)));
            assert!(line_sh.told(sp));
            assert_eq!(line_sh.state(sr), JobState::Queued);
            line_sh.d.with(|s| schedule_at(&line_sh.d, s, t0 + Duration::from_secs(60)));
            assert!(!line_sh.job(sp, |j| j.place.as_ref().unwrap().stalled));
            assert_eq!(line_sh.state(sr), JobState::Queued);
            line_sh.d.with(|s| schedule_at(&line_sh.d, s, t0 + Duration::from_secs(61)));
            assert!(line_sh.job(sp, |j| j.place.as_ref().unwrap().stalled));
            assert_eq!(line_sh.state(sr), JobState::Running);
        }

        #[test]
        fn teardown_retention_does_not_authorize_backfill_past_ready_exclusive_while_head_shared_still_joins() {
            const GIB: u64 = 1 << 30;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            let t0 = Instant::now();
            let holder = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(holder), JobState::Running);

            // Top two ready exclusive jobs at POS 1 and POS 2, with a ready shared job (exp=60s)
            // and an untold shared place behind them.
            let e1 = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(392),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let e2 = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(392),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let sh_behind = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let sh_place = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                true,
            );

            // Exclusive holder enters a 300s teardown window (cleanup safety deadline).
            line.d.with(|s| {
                let job = s.job_mut(SIDE, holder).unwrap();
                job.retention = Some(
                    crate::switch::retention::Retention::new(300.0, monotonic_ns(), now_unix())
                        .unwrap(),
                );
                schedule_at(&line.d, s, t0 + Duration::from_secs(5));
            });

            assert_eq!(line.state(e1), JobState::Queued);
            assert_eq!(line.state(e2), JobState::Queued);
            assert_eq!(
                line.state(sh_behind),
                JobState::Queued,
                "300s teardown deadline must not let a later shared job jump ahead of ready exclusive e1/e2"
            );
            assert!(
                !line.told(sh_place),
                "300s teardown deadline must not wake later shared places for Wave 0 backfill behind e1/e2"
            );

            // Once teardown finishes 2s later, e1 immediately takes the GPU.
            line.d.with(|s| {
                s.job_mut(SIDE, holder).unwrap().state = JobState::Done;
                schedule_at(&line.d, s, t0 + Duration::from_secs(7));
            });
            assert_eq!(line.state(e1), JobState::Running);
            assert_eq!(line.state(sh_behind), JobState::Queued);

            // Conversely, when a shared job IS at POS 1 (ahead of any exclusive waiter), it still
            // joins a tearing-down job immediately as intended.
            let mut line2 = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": false
            }));
            let obs2 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line2.d.observe(|s| crate::switch::card::observe(&line2.d, s, obs2));
            let h2 = line2.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line2.d.with(|s| schedule_at(&line2.d, s, t0));
            let sh_head = line2.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: 6 * GIB,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            let e_after = line2.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line2.d.with(|s| {
                let job = s.job_mut(SIDE, h2).unwrap();
                job.retention = Some(
                    crate::switch::retention::Retention::new(300.0, monotonic_ns(), now_unix())
                        .unwrap(),
                );
                schedule_at(&line2.d, s, t0 + Duration::from_secs(5));
            });
            assert_eq!(
                line2.state(sh_head),
                JobState::Running,
                "head-of-line shared job (POS 1) must still join a tearing-down exclusive job"
            );
            assert_eq!(line2.state(e_after), JobState::Queued);
        }

        #[test]
        fn untold_heavy_or_distant_places_keep_true_duration_and_block_out_of_order_waking() {
            const GIB: u64 = 1 << 30;
            const GIB_KIB: u64 = 1024 * 1024;
            let mock = crate::roles::nvml_mock();
            let mut line = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_memory_throttle": true
            }));
            // 91 GiB host with 61 GiB free (30 GiB used), matching the live incident.
            *line.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 61 * GIB_KIB));
            let obs = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now(),
            );
            line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));

            let t0 = Instant::now();
            // Running exclusive job with 10s left (within 45s lead).
            let running = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(10),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            line.d.with(|s| schedule_at(&line.d, s, t0));
            assert_eq!(line.state(running), JobState::Running);

            // POS 1: direct ready 10s exclusive (2 GiB default host mem).
            let pos1_direct = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(10),
                    ..spec(Some("uid-1000"))
                },
                false,
            );
            // POS 2: heavy 43 GiB exclusive place (2365s) — exceeds 24 GiB ceiling behind POS 1.
            let pos2_heavy = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(2365),
                    host_memory_bytes: Some(43 * GIB),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            // POS 3: small 2 GiB exclusive place (60s) behind POS 2.
            let pos3_small_excl = line.enter(
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    host_memory_bytes: Some(2 * GIB),
                    ..spec(Some("uid-1000"))
                },
                true,
            );
            // POS 4: tiny 1.5 GiB shared place (900s) way behind POS 2.
            let pos4_small_shared = line.enter(
                JobSpec {
                    mode: Mode::Shared,
                    vram: GIB,
                    expected_runtime_secs: Some(900),
                    host_memory_bytes: Some(GIB + GIB / 2),
                    ..spec(Some("uid-1000"))
                },
                true,
            );

            line.d.with(|s| schedule_at(&line.d, s, t0 + Duration::from_secs(1)));
            assert_eq!(line.state(pos1_direct), JobState::Queued);
            assert!(!line.told(pos2_heavy), "43 GiB place behind POS 1 waits for head slot");
            assert!(
                !line.told(pos3_small_excl),
                "POS 3 must never wake out of order ahead of untold POS 2"
            );
            assert!(
                !line.told(pos4_small_shared),
                "POS 4 must never wake out of order ahead of untold POS 2"
            );

            // Even if POS 2 had a short duration (5s) and only failed host_ram_ok (26 GiB > 24 GiB),
            // POS 3 (2 GiB) still must NOT leapfrog and steal POS 2's host RAM budget.
            line.d.with(|s| {
                let j = s.job_mut(SIDE, pos2_heavy).unwrap();
                j.spec.expected_runtime_secs = Some(5);
                j.spec.host_memory_bytes = Some(26 * GIB);
                schedule_at(&line.d, s, t0 + Duration::from_secs(2));
            });
            assert!(!line.told(pos2_heavy));
            assert!(
                !line.told(pos3_small_excl),
                "small later job must not steal host-RAM budget ahead of host-RAM-blocked POS 2"
            );
            assert!(!line.told(pos4_small_shared));

            // Once running finishes and pos1_direct takes the GPU, pos2_heavy becomes POS 1 (eff_counted == 0)
            // and immediately wakes on the post-admission tell pass via the Wave 1 head exemption!
            line.d.with(|s| {
                s.job_mut(SIDE, running).unwrap().state = JobState::Done;
                schedule_at(&line.d, s, t0 + Duration::from_secs(3));
                schedule_at(&line.d, s, t0 + Duration::from_secs(3));
            });
            assert_eq!(line.state(pos1_direct), JobState::Running);
            assert!(line.told(pos2_heavy), "heavy job wakes immediately once it reaches POS 1");
            assert!(!line.told(pos3_small_excl), "POS 3 waits while POS 2 consumes the 24 GiB ceiling");
        }

        #[test]
        fn empty_gpu_stall_auto_parks_unparked_heads_and_wakes_single_replacement_on_same_tick() {
            const GIB: u64 = 1 << 30;
            const GIB_KIB: u64 = 1024 * 1024;
            let mock = crate::roles::nvml_mock();
            let head1_bytes = (123 * GIB) / 10; // 12.3 GiB
            let head2_bytes = (101 * GIB) / 10; // 10.1 GiB
            let max1_head = |host_bytes: u64| JobSpec {
                expected_runtime_secs: Some(600),
                host_memory_bytes: Some(host_bytes),
                max_priority: Some(1),
                ..exclusive("uid-1000")
            };
            let small_job = || JobSpec {
                expected_runtime_secs: Some(30),
                host_memory_bytes: Some(2 * GIB),
                ..exclusive("uid-1000")
            };

            // Case 1: 91 GiB host, 19 GiB MemAvailable (16 GiB reserve), two max1 unparked heads
            // with 0M RSS and explicit waiting reasons. At t=5s, one 2 GiB job wakes (19 - 0 >= 16 + 2)
            // while the second stays asleep (19 - 2 < 16 + 2).
            let t0 = Instant::now();
            let mut case1 = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *case1.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 19 * GIB_KIB));
            let obs1 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            case1.d.observe(|s| crate::switch::card::observe(&case1.d, s, obs1));

            let c1_h1 = case1.enter(max1_head(head1_bytes), true);
            let c1_h2 = case1.enter(max1_head(head2_bytes), true);
            let c1_r1 = case1.enter(small_job(), true);
            let c1_r2 = case1.enter(small_job(), true);
            case1.d.with(|s| {
                for id in [c1_h1, c1_h2] {
                    let j = s.job_mut(SIDE, id).unwrap();
                    j.host_memory_used_bytes = Some(0);
                    let p = j.place.as_mut().unwrap();
                    p.told_at = Some(now_unix());
                    p.told_instant = Some(t0);
                    p.waiting = Some("waiting for host memory".into());
                }
                schedule_at(&case1.d, s, t0 + Duration::from_secs(5));
            });
            assert!(case1.told(c1_r1), "first 2 GiB backup wakes at t=5s against waiting heads");
            assert!(!case1.told(c1_r2), "second 2 GiB backup stays asleep to honor 16 GiB reserve");
            case1.ready(c1_r1).unwrap();
            case1.d.with(|s| schedule_at(&case1.d, s, t0 + Duration::from_secs(6)));
            assert_eq!(case1.state(c1_r1), JobState::Running);

            // Case 2: 91 GiB host, 13 GiB MemAvailable (< 16 GiB reserve), two max1 unparked heads
            // with 0M RSS and waiting == None that never park. At t=5s nothing wakes; at t=60s
            // (preparation_stall_secs) both heads auto-park (stalled == true, keeping POS 1-2, NOT
            // cancelled) and ONE 2 GiB replacement wakes immediately on the same tick (eff_counted == 0),
            // becomes Ready, and takes the empty GPU. Once a head sends Ready (or clears wait), it
            // clears stalled and reclaims POS 1 after the replacement finishes.
            let mut case2 = Line::new(serde_json::json!({
                "nvml": mock,
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0,
                "preparation_memory_throttle": true
            }));
            *case2.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 13 * GIB_KIB));
            let obs2 = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            case2.d.observe(|s| crate::switch::card::observe(&case2.d, s, obs2));

            let h1 = case2.enter(max1_head(head1_bytes), true);
            let h2 = case2.enter(max1_head(head2_bytes), true);
            let r1 = case2.enter(small_job(), true);
            let r2 = case2.enter(small_job(), true);
            case2.d.with(|s| {
                for id in [h1, h2] {
                    let j = s.job_mut(SIDE, id).unwrap();
                    j.host_memory_used_bytes = Some(0);
                    let p = j.place.as_mut().unwrap();
                    p.told_at = Some(now_unix());
                    p.told_instant = Some(t0);
                    p.waiting = None;
                }
                schedule_at(&case2.d, s, t0);
            });
            assert!(!case2.told(r1));
            assert!(!case2.told(r2));

            // At t=5s and t=59s: MemAvailable < reserve_bytes and stall timer has not elapsed.
            case2.d.with(|s| schedule_at(&case2.d, s, t0 + Duration::from_secs(5)));
            assert!(!case2.told(r1), "must not breach 16 GiB reserve at t=5s");
            assert!(!case2.told(r2));
            case2.d.with(|s| schedule_at(&case2.d, s, t0 + Duration::from_secs(59)));
            assert!(!case2.job(h1, |j| j.place.as_ref().unwrap().stalled));
            assert!(!case2.job(h2, |j| j.place.as_ref().unwrap().stalled));
            assert!(!case2.told(r1));

            // At t=60s: BOTH heads auto-park without cancellation, keeping POS 1-2, and ONE 2 GiB
            // replacement wakes on the same tick via eff_counted == 0.
            case2.d.with(|s| schedule_at(&case2.d, s, t0 + Duration::from_secs(60)));
            for id in [h1, h2] {
                assert!(case2.job(id, |j| j.place.as_ref().unwrap().stalled), "head {id} must auto-park at 60s");
                assert_eq!(case2.state(id), JobState::Queued, "auto-parked head must never be cancelled");
                assert_eq!(
                    case2.job(id, |j| j.reason.clone()),
                    Some("stalled: preparation timed out blocking queued jobs".into())
                );
            }
            assert_eq!(case2.order(), vec![h1, h2, r1, r2], "stalled heads keep POS 1-2");
            assert!(case2.told(r1), "one 2 GiB replacement must wake immediately on the same tick");
            assert!(!case2.told(r2), "second 2 GiB job stays asleep below 16 GiB reserve");

            // Replacement becomes Ready and takes the empty GPU immediately.
            case2.ready(r1).unwrap();
            case2.d.with(|s| schedule_at(&case2.d, s, t0 + Duration::from_secs(61)));
            assert_eq!(case2.state(r1), JobState::Running);
            assert_eq!(case2.state(h1), JobState::Queued);
            assert_eq!(case2.state(h2), JobState::Queued);

            // h1 sends Ready and h2 clears its wait: both clear stalled; once r1 finishes, h1
            // reclaims POS 1 and runs immediately.
            case2.ready(h1).unwrap();
            assert!(!case2.job(h1, |j| j.place.as_ref().unwrap().stalled));
            case2.wait(h2, "", false).unwrap();
            assert!(!case2.job(h2, |j| j.place.as_ref().unwrap().stalled));

            case2.d.with(|s| finish_run(&case2.d, s, SIDE, r1, Some(0), None));
            let obs_after = crate::switch::card::tests::sampled(
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                Instant::now() + Duration::from_millis(1),
            );
            case2.d.observe(|s| crate::switch::card::observe(&case2.d, s, obs_after));
            case2.d.with(|s| schedule_at(&case2.d, s, t0 + Duration::from_secs(65)));
            assert_eq!(case2.state(h1), JobState::Running, "h1 must reclaim POS 1 once Ready");
            assert_eq!(case2.state(h2), JobState::Queued);
        }

        #[test]
        fn empty_gpu_stall_guardrails_respect_no_waiters_foreign_departing_ninfer_and_external() {
            const GIB: u64 = 1 << 30;
            const GIB_KIB: u64 = 1024 * 1024;
            let mock = crate::roles::nvml_mock();
            let t0 = Instant::now();
            let head_spec = || JobSpec {
                expected_runtime_secs: Some(600),
                host_memory_bytes: Some((123 * GIB) / 10),
                max_priority: Some(1),
                ..exclusive("uid-1000")
            };
            let small_spec = || JobSpec {
                expected_runtime_secs: Some(30),
                host_memory_bytes: Some(2 * GIB),
                ..exclusive("uid-1000")
            };
            let setup_line = |cfg: serde_json::Value, sample: crate::gpu::Sample, at: Instant| {
                let line = Line::new(cfg);
                *line.d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 13 * GIB_KIB));
                let obs = crate::switch::card::tests::sampled(sample, at);
                line.d.observe(|s| crate::switch::card::observe(&line.d, s, obs));
                line
            };
            let base_cfg = || {
                serde_json::json!({
                    "nvml": mock,
                    "preparation_lead_secs": 45.0,
                    "preparation_stall_secs": 60.0,
                    "preparation_memory_throttle": true
                })
            };
            let mark_told = |line: &Line, id: u64| {
                line.d.with(|s| {
                    let j = s.job_mut(SIDE, id).unwrap();
                    j.host_memory_used_bytes = Some(0);
                    let p = j.place.as_mut().unwrap();
                    p.told_at = Some(now_unix());
                    p.told_instant = Some(t0);
                });
            };

            // 1) No untold local job waits (only told heads, plus idle-only and detached untold jobs):
            //    must NOT auto-park.
            let mut no_waiter = setup_line(
                base_cfg(),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            let nw_h1 = no_waiter.enter(head_spec(), true);
            let nw_h2 = no_waiter.enter(head_spec(), true);
            let nw_idle = no_waiter.enter(
                JobSpec {
                    idle_only: true,
                    ..small_spec()
                },
                true,
            );
            let nw_detached = no_waiter.enter(small_spec(), true);
            mark_told(&no_waiter, nw_h1);
            mark_told(&no_waiter, nw_h2);
            no_waiter.d.with(|s| {
                s.job_mut(SIDE, nw_detached).unwrap().conn = Conn::Detached {
                    until: t0 + Duration::from_secs(300),
                };
                schedule_at(&no_waiter.d, s, t0);
                schedule_at(&no_waiter.d, s, t0 + Duration::from_secs(65));
            });
            assert!(!no_waiter.told(nw_idle));
            assert!(!no_waiter.told(nw_detached));
            assert!(
                !no_waiter.job(nw_h1, |j| j.place.as_ref().unwrap().stalled),
                "head must not auto-park without a non-idle non-detached untold local waiter"
            );
            assert!(!no_waiter.job(nw_h2, |j| j.place.as_ref().unwrap().stalled));

            // 2) Foreign GPU process holds the card: must NOT auto-park.
            let mut foreign = setup_line(
                base_cfg(),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 28 * GIB)),
                    compute: vec![(999_999, Some(4 * GIB))],
                    ..Default::default()
                },
                t0,
            );
            let fg_h1 = foreign.enter(head_spec(), true);
            let fg_u1 = foreign.enter(small_spec(), true);
            mark_told(&foreign, fg_h1);
            foreign.d.with(|s| {
                schedule_at(&foreign.d, s, t0);
                schedule_at(&foreign.d, s, t0 + Duration::from_secs(65));
            });
            assert!(!foreign.told(fg_u1));
            assert!(
                !foreign.job(fg_h1, |j| j.place.as_ref().unwrap().stalled),
                "head must not auto-park while a foreign GPU process occupies the card"
            );

            // 3) Departing VRAM wait active on the card: must NOT auto-park.
            let mut dep = setup_line(
                serde_json::json!({
                    "nvml": mock,
                    "preparation_lead_secs": 45.0,
                    "preparation_stall_secs": 60.0,
                    "preparation_memory_throttle": true,
                    "departing_vram_drain_timeout_secs": 120.0,
                    "departing_vram_post_exit_timeout_secs": 120.0
                }),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 24 * GIB)),
                    ..Default::default()
                },
                t0 + Duration::from_millis(10),
            );
            let dep_h1 = dep.enter(head_spec(), true);
            let dep_u1 = dep.enter(small_spec(), true);
            mark_told(&dep, dep_h1);
            dep.d.with(|s| {
                s.view.births.insert(999_998, 42);
                s.departing_vram = Some(DepartingVram {
                    handle: "j0".into(),
                    departed_at: t0,
                    identities: HashMap::from([(999_998, 42)]),
                    all_exited_at: None,
                    baseline_bytes: 0,
                });
                schedule_at(&dep.d, s, t0 + Duration::from_millis(20));
                schedule_at(&dep.d, s, t0 + Duration::from_secs(65));
            });
            assert!(!dep.told(dep_u1));
            assert!(
                !dep.job(dep_h1, |j| j.place.as_ref().unwrap().stalled),
                "head must not auto-park while departing unattributed VRAM is draining"
            );

            // 4) NInfer holds the card: must NOT auto-park.
            let mut ninfer = setup_line(
                base_cfg(),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            let nf_h1 = ninfer.enter(head_spec(), true);
            let nf_u1 = ninfer.enter(small_spec(), true);
            mark_told(&ninfer, nf_h1);
            ninfer.d.with(|s| {
                s.ninfer.phase = NPhase::Serving;
                schedule_at(&ninfer.d, s, t0);
                schedule_at(&ninfer.d, s, t0 + Duration::from_secs(65));
            });
            assert!(!ninfer.told(nf_u1));
            assert!(
                !ninfer.job(nf_h1, |j| j.place.as_ref().unwrap().stalled),
                "head must not auto-park while NInfer holds the card"
            );

            // 4b) `switch_to_ninfer` requested even while `ninfer.phase == NPhase::Idle`:
            //     `tell()` refuses local wakeups while switching, so empty-GPU stall must NOT auto-park.
            let mut sw_nf = setup_line(
                base_cfg(),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            let swn_h1 = sw_nf.enter(head_spec(), true);
            let swn_u1 = sw_nf.enter(small_spec(), true);
            mark_told(&sw_nf, swn_h1);
            sw_nf.d.with(|s| {
                s.ninfer.phase = NPhase::Idle;
                s.switch_to_ninfer = true;
                schedule_at(&sw_nf.d, s, t0);
                schedule_at(&sw_nf.d, s, t0 + Duration::from_secs(65));
            });
            assert!(!sw_nf.told(swn_u1));
            assert!(
                !sw_nf.job(swn_h1, |j| j.place.as_ref().unwrap().stalled),
                "head must not auto-park while switch_to_ninfer is pending in NPhase::Idle"
            );

            // 5) Externally-prepared place must NOT auto-park even when the local empty-GPU stall
            //    fires on the same tick for a local preparing head blocking an untold local job.
            let mut ext = setup_line(
                base_cfg(),
                crate::gpu::Sample {
                    memory: Some((32 * GIB, 32 * GIB)),
                    ..Default::default()
                },
                t0,
            );
            let ext_place = ext.enter(head_spec(), true);
            let local_head = ext.enter(head_spec(), true);
            let local_untold = ext.enter(small_spec(), true);
            mark_told(&ext, ext_place);
            mark_told(&ext, local_head);
            ext.d.with(|s| {
                s.job_mut(SIDE, ext_place)
                    .unwrap()
                    .place
                    .as_mut()
                    .unwrap()
                    .set_prepared_target(Some(crate::protocol::GpuAssignment {
                        gpu_id: "vast-1:0".into(),
                        location: crate::protocol::GpuLocation::External,
                        provider: Some("vast".into()),
                        instance_id: Some("inst-1".into()),
                        device_ordinal: Some(0),
                        endpoint: Some("tcp://127.0.0.1:9000".into()),
                    }));
                schedule_at(&ext.d, s, t0);
                schedule_at(&ext.d, s, t0 + Duration::from_secs(60));
            });
            assert!(
                !ext.job(ext_place, |j| j.place.as_ref().unwrap().stalled),
                "externally-prepared place must never be auto-parked by empty-GPU local stall"
            );
            assert!(
                ext.job(local_head, |j| j.place.as_ref().unwrap().stalled),
                "local preparing head on the same tick must still auto-park"
            );
            assert!(
                ext.told(local_untold),
                "untold local waiter wakes immediately once local_head auto-parks"
            );
        }
    }

    /// The gate: every admission path asks the card at its decision (PLAN-L §3.3; T-4, T-9, T-10, T-11, T-16, T-17).
    mod gate {
        use super::*;
        use crate::protocol::{ClientMsg, JobSpec, Telemetry};
        use crate::switch::card::tests::{known, readable_began};
        use crate::switch::card::{self as owner, Heard, Usable};
        use crate::switch::card::tests::next_loss;
        use crate::switch::card_reader::tests::{lost, timeout, unknown, Act, Call, Script};
        use crate::switch::card_reader::Observation;
        use crate::switch::control::tests::{daemon, enter, incarnation, reading, spec, StateDir};
        use tokio::sync::mpsc::UnboundedReceiver;

        const SIDE: Side = Side::Host(1000);

        fn block<F: std::future::Future>(future: F) -> F::Output {
            tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(future)
        }

        fn exclusive(share: &str) -> JobSpec {
            JobSpec { mode: Mode::Exclusive, vram: 0, ..spec(Some(share)) }
        }

        /// A daemon reading a scripted card, with the clients of the entries a test made.
        struct Gate {
            d: Arc<Daemon>,
            script: Script,
            _dir: StateDir,
            clients: Vec<UnboundedReceiver<ClientMsg>>,
        }

        impl Gate {
            fn new(config: serde_json::Value) -> Gate {
                let script = Script::new();
                let (d, dir) = reading(config, Some(script.driver()), incarnation(1));
                Gate { d, script, _dir: dir, clients: Vec::new() }
            }
            fn readable(config: serde_json::Value) -> Gate {
                let gate = Gate::new(config);
                assert_eq!(gate.read(), Heard::Read(()));
                gate
            }
            fn publish<T: owner::Reading>(&self, observation: Observation<T>) -> Heard<()> {
                self.d.observe(|s| owner::observe(&self.d, s, observation)).map_value()
            }
            fn read(&self) -> Heard<()> {
                self.publish(block(self.d.card.sample()))
            }
            async fn read_now(&self) -> Heard<()> {
                self.publish(self.d.card.sample().await)
            }
            fn lose(&self) -> String {
                self.script.then(Call::Sample, Act::Fail(lost()));
                assert_eq!(self.read(), Heard::Failed(lost()));
                self.d.with(|s| s.view.card.loss().unwrap().reason())
            }
            fn enter(&mut self, spec: JobSpec, group: Option<&str>) -> u64 {
                let (id, client) = enter(&self.d, SIDE, spec, false, group);
                self.clients.push(client);
                id
            }
            fn schedule(&self) {
                self.d.with(|s| schedule(&self.d, s));
            }
            fn state(&self, id: u64) -> JobState {
                self.d.with(|s| s.job(SIDE, id).unwrap().state)
            }
            fn reason(&self, id: u64) -> Option<String> {
                self.d.with(|s| s.job(SIDE, id).unwrap().reason.clone())
            }
            fn usable(&self) -> String {
                self.d.with(|s| match owner::usable(&self.d, s) {
                    Usable::Card(card) => format!("card {}", card.is_some()),
                    Usable::Unanswered(text) | Usable::Lost(text) => text,
                })
            }
            /// No client of the test's entries heard a grant.
            fn none_granted(&mut self) -> bool {
                self.clients.iter_mut().all(|client| {
                    std::iter::from_fn(|| client.try_recv().ok()).all(|msg| !matches!(msg, ClientMsg::Granted { .. }))
                })
            }
        }

        #[test]
        fn while_lost_nothing_is_granted_and_every_entry_waits_with_the_loss_text() {
            // (a) an idle loss and an exclusive job; (b) a shared job with nothing running.
            let mut gate = Gate::readable(serde_json::json!({}));
            let reason = gate.lose();
            assert!(reason.contains(lost().text()) && reason.contains("found lost at 20"), "{reason}");
            let ids = [gate.enter(exclusive("a"), None), gate.enter(spec(Some("b")), None)];
            gate.schedule();
            for id in ids {
                assert_eq!((gate.state(id), gate.reason(id)), (JobState::Queued, Some(reason.clone())));
            }
            assert!(gate.none_granted());
            // (c) a shared job beside a running one with spare VRAM; (d) a member of a running group; (g) a
            // departure, then the loss.
            let mut gate = Gate::readable(serde_json::json!({}));
            let running = gate.enter(spec(Some("c")), Some("group"));
            gate.schedule();
            assert_eq!(gate.state(running), JobState::Running);
            gate.clients.clear();
            let reason = gate.lose();
            let ids = [gate.enter(spec(Some("c")), None), gate.enter(spec(Some("c")), Some("group"))];
            gate.schedule();
            for id in ids {
                assert_eq!((gate.state(id), gate.reason(id)), (JobState::Queued, Some(reason.clone())));
            }
            gate.d.with(|s| finish_run(&gate.d, s, SIDE, running, Some(0), None));
            gate.schedule();
            for id in ids {
                assert_eq!(gate.reason(id), Some(reason.clone()), "the loss text, not the departure's");
            }
            assert!(gate.none_granted());
            // (e) NInfer's line entry; (f) NInfer releasing with a restart and an unknown host pid.
            let gate = Gate::readable(serde_json::json!({}));
            let (tx, mut arbiter) = tokio::sync::mpsc::unbounded_channel();
            gate.d.with(|s| {
                s.serve_wanted = true;
                s.arbiter = Some(Arbiter { conn: 1, tx, host_pid: 1 });
                s.ninfer.phase = NPhase::Queued;
            });
            gate.lose();
            gate.schedule();
            assert_eq!(gate.d.with(|s| s.ninfer.phase), NPhase::Queued);
            gate.d.with(|s| {
                s.ninfer.phase = NPhase::Releasing;
                s.ninfer.restart = true;
                s.ninfer.host_pid = None;
                s.ninfer.stopped_at = Some(Instant::now());
                reconcile(&gate.d, s, Instant::now());
            });
            assert_eq!(gate.d.with(|s| s.ninfer.phase), NPhase::Releasing, "while lost, NInfer stays releasing");
            while let Ok(cmd) = arbiter.try_recv() {
                assert!(
                    !matches!(cmd, ArbiterCmd::Start { .. }),
                    "no start is sent while GPU is lost, got {cmd:?}"
                );
            }
        }

        #[test]
        fn a_group_member_stays_queued_while_the_card_is_unanswered() {
            // (h) after an unanswered read.
            let mut gate = Gate::readable(serde_json::json!({}));
            let leader = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            assert_eq!(gate.state(leader), JobState::Running);
            gate.clients.clear();
            gate.script.then(Call::Sample, Act::Fail(timeout()));
            gate.read();
            let member = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            let failed = format!("waiting for a GPU sample: the last read failed: {}", timeout().text());
            assert_eq!((gate.state(member), gate.reason(member)), (JobState::Queued, Some(failed)));
            // (i) while a read is outstanding past the deadline.
            let mut gate = Gate::readable(serde_json::json!({"gpu_read_deadline_secs": 0.2}));
            let leader = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            assert_eq!(gate.state(leader), JobState::Running);
            gate.clients.clear();
            gate.script.then(Call::Compute, Act::Hold);
            let card = gate.d.card.clone();
            let inflight = std::thread::spawn(move || block(card.compute()));
            let held = block(gate.script.held(Call::Compute));
            std::thread::sleep(Duration::from_millis(250));
            let member = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            assert_eq!(gate.state(member), JobState::Queued);
            assert!(gate.reason(member).unwrap().starts_with("waiting for a GPU read outstanding "));
            gate.script.release(held, Act::Answer);
            gate.publish(inflight.join().unwrap());
            // (j) at a configured start, before the first sample: a group restored running.
            let mut gate = Gate::new(serde_json::json!({}));
            let leader = gate.enter(spec(Some("g")), Some("group"));
            gate.d.with(|s| s.job_mut(SIDE, leader).unwrap().state = JobState::Running);
            let member = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            assert_eq!((gate.state(member), gate.reason(member)), (JobState::Queued, Some("waiting for a GPU sample".into())));
            assert!(gate.none_granted());
        }

        #[test]
        fn an_unanswered_read_refuses_the_old_sample_and_the_next_good_read_admits() {
            let mut gate = Gate::readable(serde_json::json!({}));
            let leader = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            gate.script.then(Call::Sample, Act::Fail(timeout()));
            assert_eq!(gate.read(), Heard::Failed(timeout()));
            let member = gate.enter(spec(Some("g")), Some("group"));
            gate.schedule();
            assert_eq!((gate.state(leader), gate.state(member)), (JobState::Running, JobState::Queued));
            assert_eq!(gate.script.count(Call::Close), 0, "an unanswered read closes nothing");
            assert_eq!(gate.read(), Heard::Read(()), "a read begun after the failure returned");
            gate.schedule();
            assert_eq!(gate.state(member), JobState::Running);
            let mut gate = Gate::readable(serde_json::json!({}));
            gate.script.then(Call::Sample, Act::Fail(timeout()));
            gate.read();
            let job = gate.enter(exclusive("x"), None);
            gate.schedule();
            assert_eq!(gate.state(job), JobState::Queued);
            gate.read();
            gate.schedule();
            assert_eq!(gate.state(job), JobState::Running);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_held_read_inside_the_deadline_never_closes_admission_and_counts_from_its_dispatch() {
            let gate = Gate::new(serde_json::json!({"gpu_read_deadline_secs": 3600}));
            gate.read_now().await;
            gate.script.then(Call::Sample, Act::Hold);
            let dispatched = Instant::now();
            let read = tokio::spawn({
                let card = gate.d.card.clone();
                async move { card.sample().await }
            });
            let held = gate.script.held(Call::Sample).await;
            assert_eq!(gate.usable(), "card true", "a held read inside the deadline closes nothing");
            gate.script.release(held, Act::Answer);
            let observation = read.await.unwrap();
            assert!(observation.began >= dispatched && observation.began < observation.returned);
            let began = observation.began;
            gate.publish(observation);
            assert_eq!(gate.d.with(|s| readable_began(s)), Some(began), "the sample is valid from its dispatch");
            assert_eq!(gate.usable(), "card true");
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_read_held_past_the_deadline_closes_admission_and_status_until_a_success_or_its_failure_is_applied() {
            let gate = Gate::new(serde_json::json!({"gpu_read_deadline_secs": 0.2}));
            gate.read_now().await;
            for (release, under_the_lock) in [
                (Act::Answer, "card true"),
                (Act::Fail(timeout()), "waiting for gpu-switch to apply a failed GPU read"),
            ] {
                gate.script.then(Call::Sample, Act::Hold);
                gate.script.pause("sample");
                let read = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.sample().await }
                });
                let held = gate.script.held(Call::Sample).await;
                tokio::time::sleep(Duration::from_millis(250)).await;
                let closed = gate.usable();
                assert!(closed.starts_with("waiting for a GPU read outstanding "), "{closed}");
                let telemetry = gate.d.with(|s| owner::telemetry(&gate.d, s));
                assert!(matches!(&telemetry, Telemetry::Unavailable { error } if error.starts_with(&closed)), "{telemetry:?}");
                let (paused, answered) = gate.d.with(|s| {
                    gate.script.release(held, release.clone());
                    let paused = tokio::task::block_in_place(|| {
                        tokio::runtime::Handle::current().block_on(gate.script.paused())
                    });
                    let answered = match owner::usable(&gate.d, s) {
                        Usable::Card(_) => "card true".to_string(),
                        Usable::Unanswered(text) | Usable::Lost(text) => text,
                    };
                    (paused, answered)
                });
                assert_eq!(answered, under_the_lock);
                paused.release();
                gate.publish(read.await.unwrap());
                assert_eq!(gate.usable(), match release {
                    Act::Answer => "card true".to_string(),
                    _ => format!("waiting for a GPU sample: the last read failed: {}", timeout().text()),
                });
            }
        }

        /// A runtime whose one blocking thread a test can occupy.
        fn narrow() -> tokio::runtime::Runtime {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .max_blocking_threads(1)
                .enable_all()
                .build()
                .unwrap()
        }

        /// Occupies the runtime's one blocking thread until the answered sender is used.
        fn occupy(runtime: &tokio::runtime::Runtime) -> std::sync::mpsc::Sender<()> {
            let (occupied, occupying) = std::sync::mpsc::channel();
            let (free, freed) = std::sync::mpsc::channel::<()>();
            runtime.spawn_blocking(move || {
                occupied.send(()).unwrap();
                let _ = freed.recv();
            });
            occupying.recv().unwrap();
            free
        }

        #[test]
        fn a_read_waiting_for_a_blocked_pool_is_outstanding_from_its_dispatch() {
            let gate = Gate::new(serde_json::json!({"gpu_read_deadline_secs": 0.2}));
            let runtime = narrow();
            runtime.block_on(gate.read_now());
            let free = occupy(&runtime);
            let dispatched = Instant::now();
            let read = runtime.spawn({
                let card = gate.d.card.clone();
                async move { card.sample().await }
            });
            // The task has started and the reader registered its read: the read is outstanding from then.
            let registered = loop {
                match gate.d.card.pending().outstanding {
                    Some(since) => break since,
                    None => std::thread::sleep(Duration::from_millis(1)),
                }
            };
            assert!(registered >= dispatched);
            assert_eq!(gate.script.count(Call::Sample), 1, "registered, its blocking call waits for the pool");
            std::thread::sleep(Duration::from_millis(250).saturating_sub(registered.elapsed()));
            assert_eq!(gate.d.card.pending().outstanding, Some(registered));
            assert_eq!(gate.script.count(Call::Sample), 1, "the read still waits for the pool");
            assert!(gate.usable().starts_with("waiting for a GPU read outstanding "));
            free.send(()).unwrap();
            gate.publish(runtime.block_on(read).unwrap());
            assert_eq!(gate.usable(), "card true");
        }

        #[test]
        fn a_slow_process_walk_keeps_admission_open_and_its_late_publication_is_accepted() {
            let gate = Gate::new(serde_json::json!({"gpu_read_deadline_secs": 0.2}));
            let runtime = narrow();
            runtime.block_on(gate.read_now());
            let first = gate.d.with(|s| readable_began(s)).unwrap();
            gate.d.hooks.before_walk.arm();
            let poller = runtime.spawn(super::super::super::poller::run(gate.d.clone()));
            let reached = runtime.block_on(gate.d.hooks.before_walk.reached());
            let free = occupy(&runtime);
            reached.release();
            std::thread::sleep(Duration::from_millis(250));
            assert_eq!(gate.usable(), "card true", "the walk is no card read");
            free.send(()).unwrap();
            runtime.block_on(gate.d.wait_for(|s| readable_began(s).filter(|began| *began > first)));
            poller.abort();
            let _ = runtime.block_on(poller);
        }

        #[test]
        fn a_failed_sample_is_published_before_the_poller_dispatches_its_walk() {
            let gate = Gate::new(serde_json::json!({}));
            let runtime = narrow();
            runtime.block_on(gate.read_now());
            gate.d.hooks.before_walk.arm();
            gate.script.then(Call::Sample, Act::Fail(timeout()));
            let poller = runtime.spawn(super::super::super::poller::run(gate.d.clone()));
            let reached = runtime.block_on(gate.d.hooks.before_walk.reached());
            assert_eq!(gate.d.with(|s| known(s)), "unread");
            assert!(!gate.d.card.pending().failed, "published and acknowledged before the walk");
            reached.release();
            poller.abort();
            let _ = runtime.block_on(poller);
        }

        #[test]
        fn a_pass_held_at_its_journal_write_asks_the_card_at_the_grant_after_it() {
            for case in ["deadline", "lost", "timeout"] {
                let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
                let mut gate = Gate::new(serde_json::json!({"gpu_read_deadline_secs": 0.2}));
                runtime.block_on(gate.read_now());
                let (place, _client) = enter(&gate.d, SIDE, spec(Some("p")), true, None);
                let ready = gate.enter(spec(Some("r")), None);
                let failure = match case {
                    "deadline" => None,
                    "lost" => Some(lost()),
                    _ => Some(timeout()),
                };
                gate.script.then(Call::Compute, Act::Hold);
                failure.iter().for_each(|_| gate.script.pause("compute"));
                let read = runtime.spawn({
                    let card = gate.d.card.clone();
                    async move { card.compute().await }
                });
                let held = runtime.block_on(gate.script.held(Call::Compute));
                gate.d.hooks.preparation.arm();
                let journal = gate.d.journal.hold();
                let pass = std::thread::spawn({
                    let d = gate.d.clone();
                    move || d.with(|s| schedule(&d, s))
                });
                let reached = runtime.block_on(gate.d.hooks.preparation.reached());
                let (held, paused, refused) = match failure {
                    None => {
                        std::thread::sleep(Duration::from_millis(250));
                        (Some(held), None, "waiting for a GPU read outstanding ")
                    }
                    Some(failure) => {
                        gate.script.release(held, Act::Fail(failure));
                        let paused = runtime.block_on(gate.script.paused());
                        let pending = gate.d.card.pending();
                        assert!(pending.outstanding.is_none() && pending.failed, "{case}: no longer outstanding but pending");
                        (None, Some(paused), "waiting for gpu-switch to apply a failed GPU read")
                    }
                };
                drop(journal);
                reached.release();
                pass.join().unwrap();
                assert!(gate.d.with(|s| s.job(SIDE, place).unwrap().place.as_ref().unwrap().told()), "{case}");
                assert_eq!(gate.state(ready), JobState::Queued, "{case}: the grant after the write is refused");
                assert!(gate.reason(ready).unwrap().starts_with(refused), "{case}: {:?}", gate.reason(ready));
                held.into_iter().for_each(|held| gate.script.release(held, Act::Answer));
                paused.into_iter().for_each(|paused| paused.release());
                gate.publish(runtime.block_on(read).unwrap());
            }
        }

        #[test]
        fn an_unconfigured_daemon_admits_without_a_sample_settles_at_once_and_shows_the_default_card() {
            let (d, _dir) = daemon(serde_json::json!({}));
            let (job, _client) = enter(&d, SIDE, exclusive("a"), false, None);
            d.with(|s| schedule(&d, s));
            assert_eq!(d.with(|s| s.job(SIDE, job).unwrap().state), JobState::Running);
            block(super::super::super::departure::settle(&d, SIDE, job));
            d.with(|s| {
                let job = s.job(SIDE, job).unwrap();
                assert_eq!((job.state, job.end_reason.is_none()), (JobState::Running, true), "settled at once, no kill");
            });
            let journal = std::fs::read_to_string(_dir.path().join("failures.jsonl")).unwrap_or_default();
            assert!(!journal.contains("unclean_release"));
            d.with(|s| finish_run(&d, s, SIDE, job, Some(0), None));
            let (shared, _other) = enter(&d, SIDE, spec(Some("b")), false, None);
            d.with(|s| schedule(&d, s));
            assert_eq!(d.with(|s| s.job(SIDE, shared).unwrap().state), JobState::Running);
            let status = d.with(|s| crate::switch::view::status(&d, s, SIDE, None, Instant::now()));
            assert_eq!((status.card, status.gpu_processes), (Telemetry::default(), 0));
            assert!(status.summary.starts_with("OFF: serving is off"), "{}", status.summary);
            d.with(|s| finish_run(&d, s, SIDE, shared, Some(0), None));
            let (tx, mut arbiter) = tokio::sync::mpsc::unbounded_channel();
            d.with(|s| {
                s.serve_wanted = true;
                s.arbiter = Some(Arbiter { conn: 1, tx, host_pid: 1 });
                s.ninfer.phase = NPhase::Queued;
                schedule(&d, s);
            });
            assert!(matches!(arbiter.try_recv(), Ok(ArbiterCmd::Start { .. })), "NInfer starts without a sample");
        }

        /// The service in process (PLAN-L L-7, T-12): the real poller, reconcile loop and allocation observer on a
        /// scripted card. Every wait is an event wait.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_service_in_process_tells_a_holder_and_a_waiter_of_a_loss_and_grants_again_after_recovery() {
            let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0, "startup_idle_secs": 3600}));
            let tasks = [
                tokio::spawn(super::super::super::poller::run(gate.d.clone())),
                tokio::spawn(super::super::run(gate.d.clone())),
                tokio::spawn(super::super::super::startup::run(gate.d.clone())),
            ];
            async fn heard(client: &mut UnboundedReceiver<ClientMsg>, wanted: impl Fn(&ClientMsg) -> bool) -> ClientMsg {
                loop {
                    let msg = client.recv().await.expect("the session's channel");
                    if wanted(&msg) {
                        return msg;
                    }
                }
            }
            let (first, mut holder) = enter(&gate.d, SIDE, exclusive("a"), false, None);
            heard(&mut holder, |msg| matches!(msg, ClientMsg::Granted { .. })).await;
            let (second, mut waiter) = enter(&gate.d, SIDE, exclusive("b"), false, None);
            gate.script.always(Call::Sample, Act::Fail(lost()));
            let ClientMsg::DeviceLost { device_lost } = heard(&mut holder, |msg| matches!(msg, ClientMsg::DeviceLost { .. })).await else {
                unreachable!()
            };
            assert_eq!(device_lost.run, 1);
            let reason = device_lost.loss.reason();
            heard(&mut waiter, |msg| matches!(msg, ClientMsg::Waiting { waiting } if *waiting == reason)).await;
            let status = gate.d.with(|s| crate::switch::view::status(&gate.d, s, SIDE, None, Instant::now()));
            assert!(status.summary.starts_with("GPU LOST, found at "), "{}", status.summary);
            assert_eq!(status.device_lost, Some(device_lost.loss));
            gate.script.always(Call::Sample, Act::Answer);
            gate.d.wait_for(|s| (known(s) == "readable").then_some(())).await;
            crate::switch::departure::settle(&gate.d, SIDE, first).await;
            gate.d.update(|s| {
                drop(s.job_mut(SIDE, first).unwrap().final_report());
                finish_run(&gate.d, s, SIDE, first, None, None)
            });
            heard(&mut waiter, |msg| matches!(msg, ClientMsg::Granted { .. })).await;
            assert_eq!(gate.state(second), JobState::Running);
            tasks.iter().for_each(tokio::task::JoinHandle::abort);
        }

        /// Startup during a loss, persistence and recovery (PLAN-L §3.5, §3.6; T-5, T-8, T-16 (c)).
        mod restore {
            use super::*;
            use crate::process_identity::Instance;

            fn successor(gate: &Gate, config: serde_json::Value, incarnation: Instance) -> Gate {
                let script = Script::new();
                let mut config = config;
                config["state_dir"] = serde_json::json!(gate.d.state_dir().expect("a state directory"));
                let (d, dir) = reading(config, Some(script.driver()), incarnation);
                crate::switch::persist::restore(&d).expect("the saved state restores");
                Gate { d, script, _dir: dir, clients: Vec::new() }
            }

            fn another_boot() -> Instance {
                Instance { boot_id: "another boot".into(), ..incarnation(9) }
            }

            fn records(dir: &std::path::Path, event: &str) -> Vec<serde_json::Value> {
                std::fs::read_to_string(dir.join("failures.jsonl"))
                    .unwrap_or_default()
                    .lines()
                    .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                    .filter(|record| record["event"] == event)
                    .collect()
            }

            fn identity(gate: &Gate, id: u64) -> Vec<(u64, u64)> {
                gate.d.with(|s| {
                    s.job(SIDE, id).unwrap().device_lost.iter().map(|grant| (grant.loss.incarnation.start_ticks, grant.loss.number)).collect()
                })
            }

            #[test]
            fn a_configured_nvml_that_cannot_open_is_a_lost_card_and_the_daemon_runs() {
                let (d, _dir) = daemon(serde_json::json!({"nvml": "/nonexistent/libnvidia-ml.so.1"}));
                let heard = d.observe(|s| owner::observe(&d, s, block(d.card.sample()))).map_value();
                assert!(matches!(&heard, Heard::Failed(crate::gpu::Failure::Lost(text)) if text.starts_with("nvmlInit_v2")), "{heard:?}");
                let (job, _client) = enter(&d, SIDE, exclusive("a"), false, None);
                d.with(|s| schedule(&d, s));
                let reason = d.with(|s| s.job(SIDE, job).unwrap().reason.clone()).unwrap();
                assert!(reason.starts_with("the GPU was found lost at "), "{reason}");
                let status = d.with(|s| crate::switch::view::status(&d, s, SIDE, None, Instant::now()));
                assert!(status.summary.starts_with("GPU LOST, found at "), "the summary names the loss: {}", status.summary);
                assert!(status.summary.ends_with("NInfer returns once it is empty") || status.summary.contains("OFF: "), "{}", status.summary);
                assert_eq!(status.device_lost, d.with(|s| s.view.card.loss().cloned()));
                assert!(matches!(&status.card, Telemetry::Unavailable { error } if error.starts_with("found lost at ")), "{:?}", status.card);
            }

            /// The role of the recovery test above, whose stderr its parent counts: twenty polls of a lost card that
            /// answers as another device.
            #[test]
            #[ignore]
            fn a_lost_card_that_answers_as_another_device() {
                if std::env::var_os("GQ_IDENTITY_ROLE").is_none_or(|role| role.is_empty()) {
                    return;
                }
                let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
                let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                runtime.block_on(gate.read_now());
                gate.script.then(Call::Sample, Act::Fail(lost()));
                runtime.block_on(gate.read_now());
                gate.script.identity(&["GPU-b"]);
                for _ in 0..20 {
                    runtime.block_on(gate.read_now());
                }
                assert_eq!(gate.d.with(|s| known(s)), "lost");
            }

            #[test]
            fn an_absent_card_on_the_real_reader_admits_no_exclusive_job() {
                let mock = crate::switch::control::tests::StateDir::new();
                let role = crate::roles::Role::start(
                    "switch::daemon::tests::gate::restore::the_real_reader_on_an_absent_card",
                    &[("NINFER_MOCK_GPU_DIR", mock.path().as_os_str())],
                );
                assert!(role.wait().success());
            }

            /// The role of the test above, in its own process: the mock's control directory is process-wide.
            #[test]
            #[ignore]
            fn the_real_reader_on_an_absent_card() {
                let Some(mock) = std::env::var_os("NINFER_MOCK_GPU_DIR").map(std::path::PathBuf::from) else {
                    return;
                };
                std::fs::write(mock.join("absent"), "").unwrap();
                let (d, _state) = daemon(serde_json::json!({"nvml": crate::roles::nvml_mock()}));
                let heard = d.observe(|s| owner::observe(&d, s, block(d.card.sample()))).map_value();
                assert_eq!(heard, Heard::Failed(crate::gpu::Failure::Lost("NVML reports no GPU".into())));
                let (job, _client) = enter(&d, SIDE, exclusive("a"), false, None);
                d.with(|s| schedule(&d, s));
                assert_eq!(d.with(|s| s.job(SIDE, job).unwrap().state), JobState::Queued);
            }

            #[test]
            fn a_healthy_configured_start_admits_nothing_before_its_first_sample_and_admits_on_it() {
                let mut gate = Gate::new(serde_json::json!({}));
                let job = gate.enter(exclusive("a"), None);
                gate.schedule();
                assert_eq!((gate.state(job), gate.reason(job)), (JobState::Queued, Some("waiting for a GPU sample".into())));
                gate.read();
                gate.schedule();
                assert_eq!(gate.state(job), JobState::Running);
            }

            #[test]
            fn a_restored_running_lease_is_marked_by_a_lost_first_read_and_a_restored_loss_keeps_its_one_association() {
                let mut before = Gate::readable(serde_json::json!({}));
                let lease = before.enter(spec(Some("l")), None);
                before.schedule();
                crate::switch::persist::save(&before.d);
                // (c) a restored running lease and a lost first read.
                let after = successor(&before, serde_json::json!({}), incarnation(2));
                assert_eq!(after.d.with(|s| known(s)), "unread");
                after.lose();
                assert_eq!(identity(&after, lease), [(2, 1)]);
                // (d) a saved loss of this boot restores lost, with its identity and times.
                crate::switch::persist::save(&after.d);
                let loss = after.d.with(|s| s.view.card.loss().cloned()).unwrap();
                let third = successor(&after, serde_json::json!({}), incarnation(3));
                assert_eq!(third.d.with(|s| s.view.card.loss().cloned()), Some(loss.clone()));
                third.script.then(Call::Sample, Act::Fail(lost()));
                assert_eq!(third.read(), Heard::Failed(lost()));
                assert_eq!(identity(&third, lease), [(2, 1)], "the restored run keeps its one association");
                // T-16 (c): compute before the first open answers the restored loss.
                let fourth = successor(&third, serde_json::json!({}), incarnation(4));
                let early = block(fourth.d.card.compute());
                assert_eq!(early.generation, 0);
                assert_eq!(fourth.publish(early), Heard::Failed(crate::gpu::Failure::Lost(loss.cause.clone())));
            }

            #[test]
            fn an_unconfigured_start_restores_nothing_and_a_new_boot_starts_unread() {
                let before = Gate::readable(serde_json::json!({}));
                before.lose();
                crate::switch::persist::save(&before.d);
                // (f) the same boot with no NVML: unconfigured, and an exclusive job runs without a sample.
                let (d, _dir) = reading(serde_json::json!({"state_dir": before._dir.path()}), None, incarnation(2));
                crate::switch::persist::restore(&d).expect("the saved state restores");
                let (job, _client) = enter(&d, SIDE, exclusive("a"), false, None);
                d.with(|s| schedule(&d, s));
                assert_eq!(d.with(|s| (known(s), s.job(SIDE, job).unwrap().state)), ("unconfigured", JobState::Running));
                // (g) a new boot: unread, then admission on the first sample.
                let mut after = successor(&before, serde_json::json!({}), another_boot());
                assert_eq!(after.d.with(|s| known(s)), "unread");
                let job = after.enter(exclusive("b"), None);
                after.read();
                after.schedule();
                assert_eq!(after.state(job), JobState::Running);
            }

            #[test]
            fn a_loss_takes_the_short_save_and_an_older_snapshot_restores_its_jobs_unread() {
                let mut gate = Gate::readable(serde_json::json!({}));
                let lease = gate.enter(spec(Some("l")), None);
                gate.schedule();
                let (mut kept, _) = gate.d.unsaved();
                kept.borrow_and_update();
                gate.lose();
                assert!(kept.has_changed().unwrap(), "the transition requested the short save");
                crate::switch::persist::save(&gate.d);
                let after = successor(&gate, serde_json::json!({}), incarnation(2));
                assert_eq!(after.d.with(|s| s.view.card.loss().cloned()), gate.d.with(|s| s.view.card.loss().cloned()));
                // A snapshot of a gpu-switch before card losses: no card, no associations, no report flag.
                let file = crate::switch::persist::path(gate._dir.path());
                let mut old: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
                old.as_object_mut().unwrap().remove("card");
                for side in old["sides"].as_array_mut().unwrap() {
                    for job in side["jobs"].as_array_mut().unwrap() {
                        job.as_object_mut().unwrap().remove("device_lost");
                        job["police"].as_object_mut().unwrap().remove("reported");
                    }
                }
                std::fs::write(&file, serde_json::to_vec(&old).unwrap()).unwrap();
                let older = successor(&gate, serde_json::json!({}), incarnation(3));
                assert_eq!(older.d.with(|s| known(s)), "unread");
                assert_eq!(older.state(lease), JobState::Running, "its jobs restore");
            }

            /// The saver of `gate`'s daemon, first run after everything the test published: polled once, then again
            /// once the short debounce has passed. What the state file then holds.
            fn saved_at_the_short_debounce(gate: &Gate) -> serde_json::Value {
                use std::future::Future;
                let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
                runtime.block_on(async {
                    let (_stop, stopped) = tokio::sync::oneshot::channel();
                    let mut saver = std::pin::pin!(crate::switch::persist::run(gate.d.clone(), stopped));
                    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                    assert!(saver.as_mut().poll(&mut cx).is_pending(), "the saver waits for its debounce");
                    tokio::time::sleep(crate::switch::persist::DEBOUNCE).await;
                    assert!(saver.as_mut().poll(&mut cx).is_pending(), "the saver saved and waits again");
                });
                let file = crate::switch::persist::path(gate.d.state_dir().unwrap());
                serde_json::from_slice(&std::fs::read(file).expect("the saver saved the state")).unwrap()
            }

            fn saved_loss(gate: &Gate) -> serde_json::Value {
                serde_json::to_value(gate.d.with(|s| s.view.card.loss().cloned()).unwrap()).unwrap()
            }

            #[test]
            fn a_first_read_loss_published_before_the_saver_first_runs_takes_the_short_save() {
                let gate = Gate::new(serde_json::json!({}));
                gate.lose();
                assert_eq!(saved_at_the_short_debounce(&gate)["card"]["loss"], saved_loss(&gate));
            }

            #[test]
            fn a_same_boot_restore_then_a_first_read_loss_before_the_saver_first_runs_takes_the_short_save() {
                let mut before = Gate::readable(serde_json::json!({}));
                let lease = before.enter(spec(Some("l")), None);
                before.schedule();
                crate::switch::persist::save(&before.d);
                let after = successor(&before, serde_json::json!({}), incarnation(2));
                assert_eq!(after.d.with(|s| known(s)), "unread");
                after.lose();
                let saved = saved_at_the_short_debounce(&after);
                assert_eq!(saved["card"]["loss"], saved_loss(&after));
                let handle = after.d.with(|s| s.job(SIDE, lease).unwrap().handle.clone());
                let sides = saved["sides"].as_array().unwrap();
                let jobs = sides.iter().flat_map(|side| side["jobs"].as_array().unwrap());
                let job = jobs.into_iter().find(|job| job["handle"] == handle.as_str()).unwrap();
                assert_eq!(job["device_lost"][0]["loss"], saved_loss(&after), "the restored run's mark is saved");
            }

            #[test]
            fn a_crash_before_the_snapshot_publishes_a_new_loss_of_the_new_incarnation() {
                let mut first = Gate::readable(serde_json::json!({}));
                let lease = first.enter(spec(Some("l")), None);
                first.schedule();
                crate::switch::persist::save(&first.d);
                let file = crate::switch::persist::path(first._dir.path());
                let before = std::fs::read(&file).unwrap();
                first.lose();
                assert_eq!(identity(&first, lease), [(1, 1)]);
                std::fs::write(&file, before).unwrap();
                let second = successor(&first, serde_json::json!({}), incarnation(2));
                second.lose();
                assert_eq!(identity(&second, lease), [(2, 1)]);
                let pairs: Vec<(u64, u64)> = records(first._dir.path(), "card_lost")
                    .iter()
                    .map(|record| (record["loss"]["incarnation"]["start_ticks"].as_u64().unwrap(), record["loss"]["number"].as_u64().unwrap()))
                    .collect();
                assert_eq!(pairs, [(1, 1), (2, 1)], "the journal holds both pairs");
            }

            #[test]
            fn an_association_survives_an_unconfigured_start_and_a_later_incarnation_counts_from_one() {
                let mut first = Gate::readable(serde_json::json!({}));
                let lease = first.enter(spec(Some("l")), None);
                first.schedule();
                first.lose();
                crate::switch::persist::save(&first.d);
                let (unconfigured, _dir) = reading(serde_json::json!({"state_dir": first._dir.path()}), None, incarnation(2));
                crate::switch::persist::restore(&unconfigured).expect("the saved state restores");
                let kept = unconfigured.with(|s| s.job(SIDE, lease).unwrap().device_lost.clone());
                assert_eq!(kept.len(), 1, "the job record keeps it");
                crate::switch::persist::save(&unconfigured);
                let third = successor(&first, serde_json::json!({}), incarnation(3));
                assert_eq!(identity(&third, lease), [(1, 1)], "and so does the snapshot");
                third.read();
                third.d.with(|s| finish_run(&third.d, s, SIDE, lease, Some(0), None));
                third.read();
                let mut third = third;
                let next = third.enter(spec(Some("n")), None);
                third.schedule();
                assert_eq!(third.state(next), JobState::Running);
                third.lose();
                assert_eq!(identity(&third, next), [(3, 1)], "a loss under I3 is (I3, 1)");
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn the_card_is_read_again_on_the_same_identity_and_stays_lost_on_another_or_an_unknown_answer() {
                let mut gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                gate.read_now().await;
                let (_running, _client) = enter(&gate.d, SIDE, spec(Some("r")), false, None);
                gate.schedule();
                gate.d.with(|s| finish_run(&gate.d, s, SIDE, _running, Some(0), None));
                let stale = {
                    gate.script.then(Call::Compute, Act::Hold);
                    let card = gate.d.card.clone();
                    let held = tokio::spawn(async move { card.compute().await });
                    (held, gate.script.held(Call::Compute).await)
                };
                gate.script.then(Call::Sample, Act::Fail(lost()));
                gate.read_now().await;
                let job = gate.enter(exclusive("q"), None);
                gate.script.release(stale.1, Act::Answer);
                let stale = stale.0.await.unwrap();
                assert_eq!(gate.read_now().await, Heard::Read(()), "re-opened on the same identity");
                assert_eq!(records(gate._dir.path(), "card_read_again").len(), 1);
                gate.schedule();
                assert_eq!(gate.state(job), JobState::Running, "admitted on the recovery sample, with no second");
                assert_eq!(gate.publish(stale), Heard::Superseded, "a success of the retired generation");
                assert_eq!(gate.d.with(|s| known(s)), "readable");
                // Another identity, or an unknown answer, keeps the card lost; each change of the error is logged once.
                let log = crate::switch::control::tests::StateDir::new();
                let role = crate::roles::Role::logged(
                    "switch::daemon::tests::gate::restore::a_lost_card_that_answers_as_another_device",
                    &[("GQ_IDENTITY_ROLE", std::ffi::OsStr::new("1"))],
                    &log.path().join("role.log"),
                );
                assert!(role.wait().success());
                let written = std::fs::read_to_string(log.path().join("role.log")).unwrap();
                assert_eq!(written.matches("gpu-switch: the GPU is still lost: the GPU answers as another device").count(), 1, "{written}");
                for answer in ["another identity", "unknown"] {
                    let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                    gate.read_now().await;
                    gate.script.then(Call::Sample, Act::Fail(lost()));
                    gate.read_now().await;
                    match answer {
                        "another identity" => gate.script.identity(&["GPU-b"]),
                        _ => gate.script.always(Call::Open, Act::Fail(unknown())),
                    }
                    for _ in 0..20 {
                        gate.read_now().await;
                        assert_eq!(gate.d.with(|s| known(s)), "lost", "{answer}");
                    }
                    assert_eq!(gate.d.with(|s| next_loss(s)), 2, "{answer}: no second loss");
                    let latest = gate.d.with(|s| crate::switch::card::tests::latest(s));
                    match answer {
                        "another identity" => assert!(latest.starts_with("the GPU answers as another device"), "{latest}"),
                        _ => assert_eq!(latest, unknown().text()),
                    }
                }
            }
        }

        /// Marking the open grants at a loss (PLAN-L §3.4; T-6, T-7, T-15, T-17 (a)).
        mod marks {
            use super::*;
            use crate::protocol::{GrantLoss, RunnerEvent, Rule};
            use crate::switch::control::tests::submit;

            fn journal(gate: &Gate) -> Vec<serde_json::Value> {
                std::fs::read_to_string(gate._dir.path().join("failures.jsonl"))
                    .unwrap_or_default()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect()
            }

            fn events<'a>(records: &'a [serde_json::Value], event: &str) -> Vec<&'a serde_json::Value> {
                records.iter().filter(|record| record["event"] == event).collect()
            }

            fn associations(gate: &Gate, id: u64) -> Vec<GrantLoss> {
                gate.d.with(|s| s.job(SIDE, id).unwrap().device_lost.clone())
            }

            #[test]
            fn a_loss_marks_each_open_grant_once_with_its_run_and_tells_its_holder() {
                let mut gate = Gate::readable(serde_json::json!({}));
                let lease = gate.enter(spec(Some("l")), None);
                let (runner, mut events_of_runner) = submit(&gate.d, SIDE, spec(Some("r")));
                gate.schedule();
                let stopping = gate.enter(spec(Some("s")), None);
                gate.schedule();
                gate.d.with(|s| s.job_mut(SIDE, stopping).unwrap().state = JobState::Stopping);
                let queued = gate.enter(exclusive("q"), None);
                gate.schedule();
                assert_eq!((gate.state(lease), gate.state(runner), gate.state(queued)), (JobState::Running, JobState::Running, JobState::Queued));
                gate.lose();
                let loss = gate.d.with(|s| s.view.card.loss().cloned()).unwrap();
                assert_eq!((loss.number, &loss.incarnation), (1, &incarnation(1)));
                assert!(loss.last_good_began.is_some_and(|good| good <= loss.read_began));
                assert!(loss.read_began <= loss.observed && loss.observed <= loss.published);
                for id in [lease, runner] {
                    assert_eq!(associations(&gate, id), [GrantLoss { run: 1, loss: loss.clone() }]);
                }
                for id in [stopping, queued] {
                    assert!(associations(&gate, id).is_empty(), "a stopping and a queued job hold no grant");
                }
                let heard: Vec<ClientMsg> = std::iter::from_fn(|| gate.clients[0].try_recv().ok()).collect();
                assert!(heard.iter().any(|msg| matches!(msg, ClientMsg::DeviceLost { device_lost } if device_lost.loss == loss)));
                let told: Vec<RunnerEvent> = std::iter::from_fn(|| events_of_runner.try_recv().ok()).collect();
                assert!(told.iter().any(|event| matches!(event, RunnerEvent::DeviceLost { device_lost } if device_lost.run == 1)));
                let own = gate.d.with(|s| crate::switch::view::own_job_of(s, SIDE, s.job(SIDE, lease).unwrap()));
                assert_eq!(own.device_lost.len(), 1);
                assert_eq!(own.warnings("holder").last().unwrap(), &loss.notice("holder", 1));
                let records = journal(&gate);
                assert_eq!(events(&records, "card_lost").len(), 1);
                assert_eq!(events(&records, "card_lost")[0]["marked"].as_array().unwrap().len(), 2);
                assert_eq!(events(&records, "device_lost").len(), 2, "one per affected run");
                gate.d.with(|s| {
                    let job = s.job_mut(SIDE, lease).unwrap();
                    assert!(job.police.concluded);
                    crate::switch::contract::violated(&gate.d, job, Rule::NoVram);
                    assert!(job.violations.is_empty(), "no rule is judged over a span a loss ended");
                });
                // The associations survive a save and a restore, and a reattached holder hears them again.
                crate::switch::persist::save(&gate.d);
                let (successor, _other) = reading(
                    serde_json::json!({"state_dir": gate._dir.path()}),
                    Some(Script::new().driver()),
                    incarnation(2),
                );
                crate::switch::persist::restore(&successor).expect("the saved state restores");
                let (tx, mut reattached) = tokio::sync::mpsc::unbounded_channel();
                successor.with(|s| {
                    let job = s.job_mut(SIDE, lease).unwrap();
                    assert_eq!(job.device_lost, [GrantLoss { run: 1, loss: loss.clone() }]);
                    job.conn = Conn::Client(tx);
                    job.replay_notices();
                });
                assert!(matches!(reattached.try_recv(), Ok(ClientMsg::DeviceLost { device_lost }) if device_lost.loss == loss));
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_departure_that_meets_the_lost_card_concludes_without_a_kill() {
                for released in [false, true] {
                    let mut gate = Gate::new(serde_json::json!({}));
                    gate.read_now().await;
                    let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
                    let id = gate.enter(spec(Some("l")), None);
                    gate.d.with(|s| {
                        let job = s.job_mut(SIDE, id).unwrap();
                        job.pid_host = Some(child.id());
                        job.process_started = crate::procs::started(child.id());
                    });
                    gate.schedule();
                    assert_eq!(gate.state(id), JobState::Running);
                    if released {
                        gate.d.with(|s| drop(s.job_mut(SIDE, id).unwrap().final_report()));
                    }
                    gate.script.then(Call::Compute, Act::Fail(lost()));
                    crate::switch::departure::settle(&gate.d, SIDE, id).await;
                    let records = journal(&gate);
                    assert!(events(&records, "unclean_release").is_empty(), "released {released}");
                    assert!(gate.d.with(|s| s.job(SIDE, id).unwrap().end_reason.is_none()), "no Killed end");
                    assert!(child.try_wait().unwrap().is_none(), "the child was not killed");
                    let lost = events(&records, "card_lost");
                    match released {
                        false => assert_eq!(associations(&gate, id).len(), 1, "after EOF the grant is marked"),
                        true => {
                            assert!(associations(&gate, id).is_empty(), "the grant ended at its final report");
                            assert_eq!(lost[0]["released"].as_array().unwrap().len(), 1, "listed as released");
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn each_run_of_a_cooperative_job_takes_its_own_association_and_an_open_grant_keeps_its_first() {
                let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                gate.read_now().await;
                let (cooperative, _runner) = submit(&gate.d, SIDE, JobSpec { cooperative: true, ..spec(Some("c")) });
                let (steady, _other) = submit(&gate.d, SIDE, spec(Some("s")));
                gate.schedule();
                gate.script.then(Call::Sample, Act::Fail(lost()));
                gate.read_now().await;
                gate.d.with(|s| finish_run(&gate.d, s, SIDE, cooperative, Some(76), None));
                assert_eq!(gate.state(cooperative), JobState::Queued, "it yielded and is re-queued");
                assert_eq!(gate.read_now().await, Heard::Read(()), "recovered");
                gate.schedule();
                assert_eq!(gate.state(cooperative), JobState::Running);
                gate.script.then(Call::Sample, Act::Fail(lost()));
                gate.read_now().await;
                let numbers = |id| associations(&gate, id).iter().map(|grant| (grant.run, grant.loss.number)).collect::<Vec<_>>();
                assert_eq!(numbers(cooperative), [(1, 1), (2, 2)], "two runs, two losses of one incarnation");
                assert_eq!(numbers(steady), [(1, 1)], "one grant open across two losses keeps its first");
                let records = journal(&gate);
                let further = events(&records, "device_lost")
                    .into_iter()
                    .filter(|record| record["handle"] == gate.d.with(|s| s.job(SIDE, steady).unwrap().handle.clone()))
                    .count();
                assert_eq!(further, 2, "the further interval is journalled for the open grant");
                assert_eq!(events(&records, "card_lost")[1]["already_marked"].as_array().unwrap().len(), 1);
            }

            #[test]
            fn a_panel_loss_seen_by_a_sample_and_an_absent_card_seen_by_departure_each_mark_the_open_grant() {
                let mock = crate::switch::control::tests::StateDir::new();
                let role = crate::roles::Role::start(
                    "switch::daemon::tests::gate::marks::the_real_reader_marks_on_the_mock",
                    &[("NINFER_MOCK_GPU_DIR", mock.path().as_os_str())],
                );
                assert!(role.wait().success());
            }

            /// The role of the test above, in its own process: the mock's control directory is process-wide.
            #[test]
            #[ignore]
            fn the_real_reader_marks_on_the_mock() {
                let Some(mock) = std::env::var_os("NINFER_MOCK_GPU_DIR").map(std::path::PathBuf::from) else {
                    return;
                };
                let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
                for (control, text, departure) in [("fail", "nvmlDeviceGetName", false), ("absent", "", true)] {
                    let (d, _state) = daemon(serde_json::json!({"nvml": crate::roles::nvml_mock()}));
                    let publish = |observation| d.observe(|s| owner::observe(&d, s, observation)).map_value();
                    assert_eq!(publish(runtime.block_on(d.card.sample())), Heard::Read(()));
                    let (id, _client) = enter(&d, SIDE, spec(Some("m")), false, None);
                    d.with(|s| schedule(&d, s));
                    assert_eq!(d.with(|s| s.job(SIDE, id).unwrap().state), JobState::Running);
                    std::fs::write(mock.join(control), text).unwrap();
                    match departure {
                        false => drop(publish(runtime.block_on(d.card.sample()))),
                        true => runtime.block_on(crate::switch::departure::settle(&d, SIDE, id)),
                    }
                    let marked = d.with(|s| s.job(SIDE, id).unwrap().device_lost.clone());
                    assert_eq!(marked.len(), 1, "{control}: {marked:?}");
                    std::fs::remove_file(mock.join(control)).unwrap();
                }
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn the_marks_and_the_save_request_precede_the_close_of_the_lost_handle() {
                let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                gate.read_now().await;
                let (lease, _client) = enter(&gate.d, SIDE, spec(Some("l")), false, None);
                gate.schedule();
                let (mut kept, _) = gate.d.unsaved();
                kept.borrow_and_update();
                gate.script.then(Call::Sample, Act::Fail(lost()));
                gate.script.then(Call::Close, Act::Hold);
                gate.read_now().await;
                let closing = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.sample().await }
                });
                let held = gate.script.held(Call::Close).await;
                assert_eq!(associations(&gate, lease).len(), 1, "marked before the close");
                let status = gate.d.with(|s| crate::switch::view::status(&gate.d, s, SIDE, None, Instant::now()));
                assert!(status.summary.starts_with("GPU LOST, found at "), "the summary before the close: {}", status.summary);
                assert!(kept.has_changed().unwrap(), "the short save was requested before the close");
                assert_eq!(gate.script.count(Call::Open), 1, "no open while the close is held");
                gate.script.release(held, Act::Answer);
                assert_eq!(closing.await.unwrap().generation, 2);
            }
        }

        /// Publication races (PLAN-L §3.3, T-16, T-17 (d)): real observations, completed in a forced order by the
        /// scripted reader's barrier and published in a forced order by the completion pause.
        mod races {
            use super::*;
            use crate::switch::card_reader::tests::Paused;
            use crate::switch::card_reader::{Answer, Processes};
            use crate::gpu::{Failure, Sample};

            async fn compute(gate: &Gate, act: Act) -> (tokio::task::JoinHandle<Observation<Processes>>, Paused) {
                gate.script.then(Call::Compute, act);
                gate.script.pause("compute");
                let read = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.compute().await }
                });
                (read, gate.script.paused().await)
            }

            async fn sample(gate: &Gate, act: Act) -> (tokio::task::JoinHandle<Observation<Sample>>, Paused) {
                gate.script.then(Call::Sample, act);
                gate.script.pause("sample");
                let read = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.sample().await }
                });
                (read, gate.script.paused().await)
            }

            async fn taken<T>(read: (tokio::task::JoinHandle<Observation<T>>, Paused)) -> Observation<T> {
                read.1.release();
                read.0.await.unwrap()
            }

            fn loss_count(gate: &Gate) -> u64 {
                gate.d.with(|s| s.view.card.loss().map_or(0, |loss| loss.number))
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_sample_and_a_later_failure_in_each_publication_order_end_closed() {
                for (first, failure) in [("sample", timeout()), ("failure", timeout()), ("failure", lost())] {
                    let gate = Gate::new(serde_json::json!({}));
                    gate.read_now().await;
                    let success = taken(sample(&gate, Act::Answer).await).await;
                    let failed = taken(compute(&gate, Act::Fail(failure.clone())).await).await;
                    assert!(failed.returned > success.began);
                    match first {
                        "sample" => {
                            assert_eq!(gate.publish(success), Heard::Read(()));
                            assert_eq!(gate.d.with(|s| known(s)), "readable");
                            gate.publish(failed);
                        }
                        _ => {
                            gate.publish(failed);
                            let heard = gate.publish(success);
                            let expected = match failure {
                                Failure::Lost(_) => Heard::Failed(failure.clone()),
                                Failure::Unanswered(_) => Heard::Superseded,
                            };
                            assert_eq!(heard, expected);
                        }
                    }
                    assert!(matches!(gate.d.with(|s| known(s)), "unread" | "lost"), "both orders end closed");
                    assert_ne!(gate.usable(), "card true");
                }
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_loss_seen_first_by_compute_discards_the_sample_that_held_the_handle_and_recovers_only_on_a_new_generation() {
                let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                gate.read_now().await;
                gate.script.then(Call::Sample, Act::Hold);
                let holding = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.sample().await }
                });
                let held = gate.script.held(Call::Sample).await;
                let (read, paused) = compute(&gate, Act::Fail(lost())).await;
                paused.release();
                gate.publish(read.await.unwrap());
                gate.script.release(held, Act::Answer);
                let stale = holding.await.unwrap();
                assert_eq!(stale.generation, 1);
                assert_eq!(gate.publish(stale), Heard::Failed(lost()), "its later success is discarded");
                assert_eq!((gate.d.with(|s| known(s)), gate.script.count(Call::Close)), ("lost", 0), "the held read kept it open");
                let after = gate.d.card.sample().await;
                assert_eq!(after.generation, 2, "a sample after the retirement reads a new generation, never the retired one");
                let order = gate.script.order();
                assert_eq!(order[order.len() - 3..], [Call::Close, Call::Open, Call::Sample], "the next due sample closes, then opens");
                assert_eq!(gate.publish(after), Heard::Read(()));
                assert_eq!(gate.d.with(|s| known(s)), "readable");
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn compute_before_the_first_open_is_discarded_and_certifies_nothing() {
                let gate = Gate::new(serde_json::json!({}));
                let early = gate.d.card.compute().await;
                assert_eq!(early.generation, 0);
                assert_eq!(gate.publish(early), Heard::Superseded);
                gate.script.then(Call::Open, Act::Hold);
                let opening = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.sample().await }
                });
                let held = gate.script.held(Call::Open).await;
                assert_eq!(gate.publish(gate.d.card.compute().await), Heard::Superseded);
                assert_eq!(gate.d.with(|s| known(s)), "unread");
                gate.script.release(held, Act::Answer);
                gate.publish(opening.await.unwrap());
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_second_failure_of_an_applied_loss_keeps_admission_closed_through_the_recovery_until_discarded() {
                let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                gate.read_now().await;
                gate.script.then(Call::Compute, Act::Hold);
                let second = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.compute().await }
                });
                let held = gate.script.held(Call::Compute).await;
                gate.script.then(Call::Compute, Act::Fail(lost()));
                gate.publish(gate.d.card.compute().await);
                gate.script.pause("compute");
                gate.script.release(held, Act::Fail(timeout()));
                let paused = gate.script.paused().await;
                assert_eq!(gate.read_now().await, Heard::Read(()), "every call on the handle returned: close, re-open");
                assert_eq!(gate.usable(), "waiting for gpu-switch to apply a failed GPU read");
                paused.release();
                assert_eq!(gate.publish(second.await.unwrap()), Heard::Superseded);
                assert_eq!((gate.d.with(|s| known(s)), gate.usable()), ("readable", "card true".to_string()));
                assert_eq!(loss_count(&gate), 0, "recovered: no loss stands");
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn two_failures_and_a_sample_published_b_a_s_discard_the_sample() {
                let gate = Gate::new(serde_json::json!({}));
                gate.read_now().await;
                let a = compute(&gate, Act::Fail(timeout())).await;
                let s = sample(&gate, Act::Answer).await;
                gate.script.then(Call::Compute, Act::Hold);
                let b = tokio::spawn({
                    let card = gate.d.card.clone();
                    async move { card.compute().await }
                });
                let held = gate.script.held(Call::Compute).await;
                gate.script.release(held, Act::Fail(timeout()));
                let b = b.await.unwrap();
                let (a, s) = (taken(a).await, taken(s).await);
                assert!(a.returned < s.began && s.began < b.returned);
                gate.publish(b);
                gate.publish(a);
                assert_eq!(gate.publish(s), Heard::Superseded);
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_loss_and_its_replay_in_either_order_publish_one_loss_with_the_originals_times() {
                for replay_first in [true, false] {
                    let gate = Gate::new(serde_json::json!({}));
                    gate.read_now().await;
                    let poll = sample(&gate, Act::Answer).await;
                    let original = taken(compute(&gate, Act::Fail(lost())).await).await;
                    let replay = gate.d.card.compute().await;
                    assert_eq!((replay.read, replay.began, replay.returned), (original.read, original.began, original.returned));
                    let (first, second) = match replay_first {
                        true => (replay, original.clone()),
                        false => (original.clone(), replay),
                    };
                    gate.publish(first);
                    gate.publish(second);
                    let loss = gate.d.with(|s| s.view.card.loss().cloned()).unwrap();
                    assert_eq!((loss.number, loss.read_began, loss.observed), (1, original.began_unix, original.returned_unix));
                    assert_eq!(gate.d.card.registered(), 0, "no pending entry remains");
                    gate.publish(taken(poll).await);
                    assert_eq!(gate.d.with(|s| next_loss(s)), 2, "one loss in each run");
                }
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_late_unanswered_read_of_a_lost_generation_never_replaces_the_loss_or_the_recovery() {
                for run in ["unanswered first", "loss first", "held through the recovery"] {
                    let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                    gate.read_now().await;
                    gate.script.then(Call::Compute, Act::Hold);
                    gate.script.pause("compute");
                    let late = tokio::spawn({
                        let card = gate.d.card.clone();
                        async move { card.compute().await }
                    });
                    let held = gate.script.held(Call::Compute).await;
                    let l = compute(&gate, Act::Fail(lost())).await;
                    gate.script.release(held, Act::Fail(timeout()));
                    let u_paused = gate.script.paused().await;
                    let replay = gate.d.card.sample().await;
                    assert!(matches!(replay.answer, Answer::Failed(Failure::Lost(_))));
                    let l = taken(l).await;
                    assert_eq!((replay.read, replay.returned), (l.read, l.returned), "the replay is L's, not the later U's");
                    u_paused.release();
                    let u = late.await.unwrap();
                    assert!(u.returned > l.returned);
                    match run {
                        "unanswered first" => {
                            gate.publish(u);
                            assert_eq!(gate.d.with(|s| known(s)), "unread");
                            assert_eq!(gate.usable(), "waiting for gpu-switch to apply a failed GPU read", "L keeps it closed");
                            gate.publish(l);
                            assert_eq!(gate.d.with(|s| known(s)), "lost");
                        }
                        "loss first" => {
                            gate.publish(l);
                            assert_eq!(gate.publish(u), Heard::Failed(lost()), "rule 1 discards U");
                            assert_eq!(gate.d.card.registered(), 0, "rule 6 removed U's entry");
                        }
                        _ => {
                            gate.publish(l);
                            assert_eq!(gate.read_now().await, Heard::Read(()), "closed and recovered");
                            assert_eq!(gate.usable(), "waiting for gpu-switch to apply a failed GPU read", "U keeps it closed");
                            assert_eq!(gate.publish(u), Heard::Superseded);
                            assert_eq!((gate.d.with(|s| known(s)), gate.usable()), ("readable", "card true".to_string()));
                        }
                    }
                    gate.publish(replay);
                    assert_eq!(gate.d.with(|s| next_loss(s)), 2, "{run}: one loss");
                }
            }

            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn a_withheld_loss_and_its_replay_open_nothing_until_either_copy_is_acknowledged() {
                for replay_first in [true, false] {
                    let gate = Gate::new(serde_json::json!({"gpu_reopen_interval_secs": 0}));
                    gate.read_now().await;
                    let original = compute(&gate, Act::Fail(lost())).await;
                    let replay = sample(&gate, Act::Answer).await;
                    assert_eq!(gate.script.count(Call::Open), 1, "no open before any acknowledgement");
                    let (original, replay) = (taken(original).await, taken(replay).await);
                    match replay_first {
                        true => drop(gate.publish(replay)),
                        false => drop(gate.publish(original)),
                    }
                    assert_eq!(gate.read_now().await, Heard::Read(()));
                    let order = gate.script.order();
                    assert_eq!(order[order.len() - 3..], [Call::Close, Call::Open, Call::Sample]);
                    assert_eq!((gate.script.count(Call::Close), gate.script.count(Call::Open)), (1, 2));
                }
            }
        }

        mod idle_only {
            use super::*;
            use crate::protocol::{ClientMsg, JobSpec, ReadyFigures};
            use crate::switch::control::tests::{daemon, enter, spec};

            const SIDE: Side = Side::Host(1000);

            fn idle_spec(priority: i8, dwell: Option<f64>) -> JobSpec {
                JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    priority,
                    idle_only: true,
                    idle_dwell_secs: dwell,
                    ..spec(Some("bg"))
                }
            }

            #[test]
            fn idle_only_tier_stays_in_class_2_never_ages_and_requeues_behind_normal_work() {
                let (d, _dir) = daemon(serde_json::json!({}));
                let (idle_hi, _rx1) = enter(&d, SIDE, idle_spec(10, Some(5.0)), false, None);
                let (normal_lo, _rx2) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        priority: -10,
                        ..spec(Some("fg"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    let order: Vec<u64> = s
                        .line()
                        .into_iter()
                        .filter_map(|(_, e)| match e {
                            Entry::Job(_, id) => Some(id),
                            Entry::Ninfer => None,
                        })
                        .collect();
                    assert_eq!(order, [normal_lo, idle_hi], "normal -10 always precedes idle-only +10");
                    assert_eq!(s.job(SIDE, normal_lo).unwrap().key.class, 1);
                    assert_eq!(s.job(SIDE, idle_hi).unwrap().key.class, 2);

                    // Removing normal job: only idle-only queued -> queue_empty() is true and exclusive_waiting() is false.
                    s.job_mut(SIDE, normal_lo).unwrap().state = JobState::Done;
                    assert!(s.queue_empty(), "queued idle-only jobs must not block NInfer linger");
                    assert!(!s.exclusive_waiting(), "queued idle-only exclusive must not force cooperative yields");

                    // Normal behind_head when only idle-only is queued lands in class 0 (ahead of class 2).
                    let normal_rq = behind_head(s, false);
                    assert_eq!(normal_rq.class, 0);
                    assert!(normal_rq < s.job(SIDE, idle_hi).unwrap().key);

                    // Idle-only behind_head stays in class 2, never promoting to class 0.
                    let idle_rq = behind_head(s, true);
                    assert_eq!(idle_rq.class, 2);

                    // Once an idle-only job is running, queue_empty() becomes false.
                    s.job_mut(SIDE, idle_hi).unwrap().state = JobState::Running;
                    assert!(!s.queue_empty());
                });
            }

            #[test]
            fn idle_only_place_dwells_tells_one_and_revokes_immediately_on_normal_or_serve_arrival() {
                let (d, _dir) = daemon(serde_json::json!({"idle_only_dwell_secs": 10.0}));
                let t0 = Instant::now();

                // Normal job holds the GPU initially.
                let (fg, _fg_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        ..spec(Some("fg"))
                    },
                    false,
                    None,
                );
                d.with(|s| reconcile(&d, s, t0));
                assert_eq!(d.with(|s| s.job(SIDE, fg).unwrap().state), JobState::Running);

                // Two idle-only places arrive while fg runs: neither is told despite preparation_places == 4.
                let (p1, mut rx1) = enter(&d, SIDE, idle_spec(0, Some(10.0)), true, None);
                let (p2, mut rx2) = enter(&d, SIDE, idle_spec(0, Some(10.0)), true, None);
                d.with(|s| reconcile(&d, s, t0 + Duration::from_secs(1)));
                d.with(|s| {
                    assert!(s.idle_since.is_none());
                    assert!(!s.job(SIDE, p1).unwrap().place.as_ref().unwrap().told());
                    assert!(!s.job(SIDE, p2).unwrap().place.as_ref().unwrap().told());
                });

                // Foreground job finishes -> dwell clock starts at t = 2s.
                d.with(|s| finish_run(&d, s, SIDE, fg, Some(0), None));
                let t_empty = t0 + Duration::from_secs(2);
                d.with(|s| reconcile(&d, s, t_empty));
                d.with(|s| {
                    assert_eq!(s.idle_since, Some(t_empty));
                    assert!(!s.job(SIDE, p1).unwrap().place.as_ref().unwrap().told());
                });

                // At t = 7s (5s elapsed < 10s dwell): still not told.
                d.with(|s| reconcile(&d, s, t_empty + Duration::from_secs(5)));
                assert!(!d.with(|s| s.job(SIDE, p1).unwrap().place.as_ref().unwrap().told()));

                // A brief normal job arrives mid-dwell at t = 8s and exits at t = 9s: resets dwell clock!
                let (brief, _br_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        ..spec(Some("fg2"))
                    },
                    false,
                    None,
                );
                d.with(|s| reconcile(&d, s, t_empty + Duration::from_secs(6)));
                assert_eq!(d.with(|s| s.job(SIDE, brief).unwrap().state), JobState::Running);
                assert!(d.with(|s| s.idle_since.is_none()));
                d.with(|s| finish_run(&d, s, SIDE, brief, Some(0), None));
                let t_reset = t_empty + Duration::from_secs(7);
                d.with(|s| reconcile(&d, s, t_reset));
                // 9s after reset (< 10s): still NOT told.
                d.with(|s| reconcile(&d, s, t_reset + Duration::from_secs(9)));
                assert!(!d.with(|s| s.job(SIDE, p1).unwrap().place.as_ref().unwrap().told()));

                // 10s continuous idle after reset: p1 IS told, p2 stays untold (at most one at a time).
                let t_tell = t_reset + Duration::from_secs(10);
                d.with(|s| reconcile(&d, s, t_tell));
                d.with(|s| {
                    assert!(s.job(SIDE, p1).unwrap().place.as_ref().unwrap().told());
                    assert!(!s.job(SIDE, p2).unwrap().place.as_ref().unwrap().told());
                });
                let mut saw_prepare = false;
                while let Ok(msg) = rx1.try_recv() {
                    if matches!(
                        msg,
                        ClientMsg::Prepare {
                            prepare: true,
                            target: None
                        }
                    ) {
                        saw_prepare = true;
                    }
                }
                assert!(saw_prepare, "p1 must receive Prepare once dwelled");
                while let Ok(msg) = rx2.try_recv() {
                    assert!(!matches!(msg, ClientMsg::Prepare { .. }), "p2 must not be told while p1 prepares");
                }

                // A normal job arrives while p1 is preparing: p1 is IMMEDIATELY revoked and normal job is admitted!
                let (fg3, _fg3_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        ..spec(Some("fg3"))
                    },
                    false,
                    None,
                );
                d.with(|s| reconcile(&d, s, t_tell + Duration::from_secs(1)));
                d.with(|s| {
                    assert_eq!(s.job(SIDE, p1).unwrap().state, JobState::Cancelled);
                    assert_eq!(s.job(SIDE, fg3).unwrap().state, JobState::Running);
                    // Late Ready on revoked place is refused.
                    let late = crate::switch::preparation::ready(
                        s.job_mut(SIDE, p1).unwrap(),
                        ReadyFigures {
                            vram: 0,
                            expected_runtime_secs: Some(60),
                            max_runtime_secs: None,
                            shutdown_grace_secs: Some(5.0),
                        },
                    );
                    assert!(late.is_err());
                });
                let mut saw_revoked = false;
                while let Ok(msg) = rx1.try_recv() {
                    if matches!(msg, ClientMsg::Revoked { .. }) {
                        saw_revoked = true;
                    }
                }
                assert!(saw_revoked, "p1 must receive ClientMsg::Revoked immediately");

                // Finish fg3, dwell again -> p2 is told; then serve_wanted turns on -> p2 is revoked immediately!
                d.with(|s| finish_run(&d, s, SIDE, fg3, Some(0), None));
                let t_p2_start = t_tell + Duration::from_secs(2);
                d.with(|s| reconcile(&d, s, t_p2_start));
                d.with(|s| reconcile(&d, s, t_p2_start + Duration::from_secs(10)));
                assert!(d.with(|s| s.job(SIDE, p2).unwrap().place.as_ref().unwrap().told()));
                d.with(|s| {
                    s.serve_wanted = true;
                    reconcile(&d, s, t_p2_start + Duration::from_secs(11));
                });
                assert_eq!(d.with(|s| s.job(SIDE, p2).unwrap().state), JobState::Cancelled);
                let mut p2_revoked = false;
                while let Ok(msg) = rx2.try_recv() {
                    if matches!(msg, ClientMsg::Revoked { .. }) {
                        p2_revoked = true;
                    }
                }
                assert!(p2_revoked, "p2 must receive ClientMsg::Revoked when serve_wanted turns on");
            }
        }

        mod foreign_shared_bypass {
            use super::*;
            use crate::protocol::{JobSpec, ReadyFigures};
            use crate::switch::control::tests::{daemon, enter, spec};

            const SIDE: Side = Side::Host(1000);
            const GIB: u64 = 1 << 30;
            const FOREIGN_PID: u32 = 999_999;

            fn observe(d: &Arc<Daemon>, sample: crate::gpu::Sample) {
                let obs = crate::switch::card::tests::sampled(sample, Instant::now());
                d.observe(|s| crate::switch::card::observe(d, s, obs));
            }

            fn foreign_sample(total: u64, foreign_used: u64, other_compute: &[(u32, u64)]) -> crate::gpu::Sample {
                let mut compute = vec![(FOREIGN_PID, Some(foreign_used))];
                let mut used = foreign_used;
                for &(pid, mem) in other_compute {
                    compute.push((pid, Some(mem)));
                    used += mem;
                }
                crate::gpu::Sample {
                    compute,
                    memory: Some((total, total.saturating_sub(used))),
                    ..Default::default()
                }
            }

            #[test]
            fn shared_jobs_skip_foreign_blocked_exclusives_when_vram_fits_and_respect_free_vram() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                // Foreign Python process holds 18 GiB of 32 GiB (14 GiB free).
                observe(&d, foreign_sample(32 * GIB, 18 * GIB, &[]));

                let (excl, _rx_e) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("excl"))
                    },
                    false,
                    None,
                );
                let (too_big, _rx_big) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 20 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("big"))
                    },
                    false,
                    None,
                );
                let (fits1, _rx_f1) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        cooperative: true,
                        expected_runtime_secs: None,
                        ..spec(Some("s1"))
                    },
                    false,
                    None,
                );
                let (fits2, _rx_f2) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("s2"))
                    },
                    false,
                    None,
                );
                let (fits3, _rx_f3) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("s3"))
                    },
                    false,
                    None,
                );
                let now = Instant::now();
                d.with(|s| schedule_at(&d, s, now));
                d.with(|s| {
                    assert_eq!(s.job(SIDE, excl).unwrap().state, JobState::Queued);
                    assert!(
                        s.job(SIDE, excl)
                            .unwrap()
                            .reason
                            .as_deref()
                            .is_some_and(|r| r.contains("foreign GPU process")),
                        "{:?}",
                        s.job(SIDE, excl).unwrap().reason
                    );
                    assert_eq!(
                        s.job(SIDE, too_big).unwrap().state,
                        JobState::Queued,
                        "20 GiB shared job must not be admitted into 14 GiB free VRAM"
                    );
                    assert!(
                        s.job(SIDE, too_big)
                            .unwrap()
                            .reason
                            .as_deref()
                            .is_some_and(|r| r.contains("foreign GPU process")),
                        "{:?}",
                        s.job(SIDE, too_big).unwrap().reason
                    );
                    assert_eq!(
                        s.job(SIDE, fits1).unwrap().state,
                        JobState::Running,
                        "8 GiB shared job skips foreign-blocked exclusive and oversized shared jobs"
                    );
                    assert_eq!(
                        s.job(SIDE, fits2).unwrap().state,
                        JobState::Queued,
                        "only 6 GiB remain after 18 GiB foreign + 8 GiB s1"
                    );
                    assert_eq!(
                        s.job(SIDE, fits3).unwrap().state,
                        JobState::Queued,
                        "s2 fits without s1 (8 <= 14 GiB), so s3 waits behind s2 without a runtime horizon"
                    );
                    assert!(
                        !s.exclusive_waiting(),
                        "foreign-blocked exclusive must not force cooperative shared jobs to yield"
                    );
                });

                // Cancel s2 (leaving only excl and too_big ahead of s3): s3 skips both and runs on the remaining 6 GiB!
                d.with(|s| {
                    s.job_mut(SIDE, fits2).unwrap().state = JobState::Cancelled;
                    schedule_at(&d, s, now + Duration::from_secs(1));
                });
                d.with(|s| {
                    assert_eq!(
                        s.job(SIDE, fits3).unwrap().state,
                        JobState::Running,
                        "4 GiB shared job skips foreign-blocked exclusive even on a later tick while s1 is already running"
                    );
                    assert!(
                        s.job(SIDE, excl)
                            .unwrap()
                            .reason
                            .as_deref()
                            .is_some_and(|r| r.contains("foreign GPU process")),
                        "exclusive still reports foreign GPU process while foreign remains on the card"
                    );
                });

                // Foreign Python exits: exclusive immediately re-engages normal horizon blocking and exclusive_waiting!
                observe(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((32 * GIB, 20 * GIB)),
                        ..Default::default()
                    },
                );
                let (late, _rx_late) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("late"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    s.job_mut(SIDE, too_big).unwrap().state = JobState::Cancelled;
                    schedule_at(&d, s, now + Duration::from_secs(2));
                });
                d.with(|s| {
                    assert!(s.exclusive_waiting(), "once foreign exits, exclusive_waiting becomes true");
                    assert_eq!(
                        s.job(SIDE, late).unwrap().state,
                        JobState::Queued,
                        "once foreign exits, normal backfill horizon blocks shared jobs behind exclusive"
                    );
                    assert!(
                        s.job(SIDE, excl)
                            .unwrap()
                            .reason
                            .as_deref()
                            .is_some_and(|r| r.contains("on the GPU to finish")),
                        "{:?}",
                        s.job(SIDE, excl).unwrap().reason
                    );
                });
            }

            #[test]
            fn shared_skips_foreign_blocked_ninfer_but_respects_switch_ninfer_and_idle_only() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                observe(&d, foreign_sample(32 * GIB, 12 * GIB, &[]));

                let (shared, _rx_s) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 8 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("s"))
                    },
                    false,
                    None,
                );
                let (idle, _rx_i) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 2 * GIB,
                        idle_only: true,
                        idle_dwell_secs: Some(0.0),
                        expected_runtime_secs: None,
                        ..spec(Some("bg"))
                    },
                    false,
                    None,
                );
                let now = Instant::now();
                d.with(|s| {
                    s.serve_wanted = true;
                    s.ninfer.phase = NPhase::Queued;
                    s.ninfer.key = Placement { class: 0, ns: 1 };
                    s.switch_to_ninfer = false;
                    schedule_at(&d, s, now);
                });
                d.with(|s| {
                    assert_eq!(
                        s.job(SIDE, shared).unwrap().state,
                        JobState::Running,
                        "shared job skips queued NInfer when NInfer is blocked by foreign GPU process"
                    );
                    assert_eq!(
                        s.job(SIDE, idle).unwrap().state,
                        JobState::Queued,
                        "idle-only shared job must still wait while foreign GPU process is on the card"
                    );
                });

                // With explicit switch_to_ninfer, queued NInfer retains its barrier even with foreign processes.
                let (blocked_shared, _rx_b) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: None,
                        ..spec(Some("s2"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    s.switch_to_ninfer = true;
                    s.ninfer.key = Placement { class: 0, ns: 0 };
                    schedule_at(&d, s, now + Duration::from_secs(1));
                });
                d.with(|s| {
                    assert_eq!(s.job(SIDE, blocked_shared).unwrap().state, JobState::Queued);
                });
            }

            #[test]
            fn shared_places_are_told_past_foreign_blocked_exclusive_places() {
                let mock = crate::roles::nvml_mock();
                let (d, dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "preparation_places": 2,
                    "preparation_places_per_share": 2
                }));
                *d.hooks.meminfo_kib.lock().unwrap() = Some((91 << 20, 60 << 20));
                observe(&d, foreign_sample(32 * GIB, 8 * GIB, &[]));

                let excl_spec = || JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    expected_runtime_secs: Some(60),
                    ..spec(Some("s"))
                };
                let (e1, _r1) = enter(&d, SIDE, excl_spec(), true, None);
                let (e2, _r2) = enter(&d, SIDE, excl_spec(), true, None);
                let (e3, _r3) = enter(&d, SIDE, excl_spec(), true, None);
                let (sh, _rs) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 0,
                        expected_runtime_secs: None,
                        ..spec(Some("s"))
                    },
                    true,
                    None,
                );
                let now = Instant::now();
                d.with(|s| schedule_at(&d, s, now));
                d.with(|s| {
                    assert!(s.job(SIDE, e1).unwrap().place.as_ref().unwrap().told());
                    assert!(s.job(SIDE, e2).unwrap().place.as_ref().unwrap().told());
                    assert!(
                        !s.job(SIDE, e3).unwrap().place.as_ref().unwrap().told(),
                        "third exclusive place stays untold under limit 2"
                    );
                    assert!(
                        s.job(SIDE, sh).unwrap().place.as_ref().unwrap().told(),
                        "shared place is told despite foreign-blocked exclusives ahead"
                    );
                });
                let journal = std::fs::read_to_string(dir.path().join("failures.jsonl")).unwrap();
                let mut told_count = 0usize;
                for line in journal.lines() {
                    let record: serde_json::Value = serde_json::from_str(line).unwrap();
                    if record["event"] == "told" {
                        crate::switch::preparation::Telling::obeyed(&record).unwrap();
                        told_count += 1;
                    }
                }
                assert_eq!(told_count, 3, "e1, e2, and sh must each have a valid told record");
                // Once ready with 6 GiB (<= 24 GiB free), the shared place skips all exclusives and starts.
                d.with(|s| {
                    crate::switch::preparation::ready(
                        s.job_mut(SIDE, sh).unwrap(),
                        ReadyFigures {
                            vram: 6 * GIB,
                            expected_runtime_secs: None,
                            max_runtime_secs: None,
                            shutdown_grace_secs: None,
                        },
                    )
                    .unwrap();
                    schedule_at(&d, s, now + Duration::from_secs(1));
                });
                assert_eq!(d.with(|s| s.job(SIDE, sh).unwrap().state), JobState::Running);
            }

            #[test]
            fn stale_sample_after_departure_does_not_trigger_foreign_bypass() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "preparation_places": 1,
                    "preparation_places_per_share": 1
                }));
                // Sample lists PID 999999 (as if a managed job had just exited before the next poll).
                observe(&d, foreign_sample(32 * GIB, 8 * GIB, &[]));
                let now = Instant::now();
                d.with(|s| s.left_gpu_at = Some(now));

                let (e1, _re) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("s"))
                    },
                    false,
                    None,
                );
                let (sh_place, _rs) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 0,
                        expected_runtime_secs: None,
                        ..spec(Some("s"))
                    },
                    true,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, now);
                    assert_eq!(s.job(SIDE, e1).unwrap().state, JobState::Queued);
                    assert!(
                        s.exclusive_waiting(),
                        "stale sample before left_gpu_at must not suppress exclusive_waiting"
                    );
                    assert!(
                        !s.job(SIDE, sh_place).unwrap().place.as_ref().unwrap().told(),
                        "stale sample before left_gpu_at must not treat departed job as foreign in preparation::tell"
                    );
                });
            }
        }

        mod departing_vram_guard {
            use super::*;
            use crate::protocol::{GpuStartup, JobSpec};
            use crate::switch::control::tests::{daemon, enter, spec};
            use crate::switch::state::JobGpuProcess;

            const SIDE: Side = Side::Host(1000);
            const MIB: u64 = 1 << 20;
            const GIB: u64 = 1 << 30;

            fn observe_at(d: &Arc<Daemon>, sample: crate::gpu::Sample, at: Instant) {
                let obs = crate::switch::card::tests::sampled(sample, at);
                d.observe(|s| crate::switch::card::observe(d, s, obs));
            }

            #[test]
            fn exclusive_waits_for_departed_unattributed_vmm_vram_and_admits_when_drained() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let baseline = 10 * MIB;

                // Idle baseline: 10 MiB unattributed VRAM.
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - baseline)),
                        ..Default::default()
                    },
                    t0,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.ambient_unattributed_vram), Some(baseline));

                // Job A (like s5018) runs exclusive with PID 1715850 using 20,066 MiB.
                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(600),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                let (job_b, _rb) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(120),
                        ..spec(Some("b"))
                    },
                    false,
                    None,
                );
                let (shared_behind, _rs) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: Some(30),
                        ..spec(Some("s"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    assert_eq!(a.state, JobState::Running);
                    a.pid_host = Some(1715850);
                    a.process_started = Some(999);
                    a.gpu_processes = vec![JobGpuProcess {
                        pid: 1715850,
                        birth: 999,
                        bytes: Some(20_066 * MIB),
                        ram_bytes: None,
                        cpu_cores: None,
                    }];
                    s.view.births.insert(1715850, 999);
                });

                // Even if a pre-release sample catches cuDevicePrimaryCtxReset_v2 leaving 5.36 GiB
                // unattributed while job_a has no compute PID, ambient baseline must NOT rise.
                let leaked_used = baseline + 5_488 * MIB;
                d.with(|s| {
                    s.job_mut(SIDE, job_a).unwrap().gpu_processes.clear();
                });
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - leaked_used)),
                        ..Default::default()
                    },
                    t0 + Duration::from_millis(50),
                );
                d.with(|s| schedule_at(&d, s, t0 + Duration::from_millis(50)));
                assert_eq!(d.with(|s| s.ambient_unattributed_vram), Some(baseline));

                // job_a finishes/yields while PID 1715850 is still exiting in kernel exit_mmap().
                d.with(|s| {
                    finish_run(&d, s, SIDE, job_a, Some(76), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // Fresh post-departure sample shows 0 compute PIDs, 5.36 GiB unattributed, PID 1715850 alive.
                let t1 = departed + Duration::from_millis(20);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - leaked_used)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    let b = s.job(SIDE, job_b).unwrap();
                    assert_eq!(b.state, JobState::Queued, "job_b must wait for unattributed VRAM drain");
                    let reason = b.reason.as_deref().unwrap_or("");
                    assert!(
                        reason.contains("unattributed GPU VRAM to drain") && reason.contains("1715850"),
                        "unexpected wait reason: {reason:?}"
                    );
                    assert_eq!(
                        s.job(SIDE, shared_behind).unwrap().state,
                        JobState::Queued,
                        "shared job behind job_b must not jump ahead during brief VMM drain"
                    );
                });

                // 3.5 s later (> 2 s post-exit timeout, < 15 s live drain timeout), PID 1715850 still alive: still waits.
                let t2 = departed + Duration::from_millis(3500);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - leaked_used)),
                        ..Default::default()
                    },
                    t2,
                );
                d.with(|s| schedule_at(&d, s, t2));
                assert_eq!(d.with(|s| s.job(SIDE, job_b).unwrap().state), JobState::Queued);

                // 4.0 s later: PID 1715850 exits and RM releases the 5.36 GiB -> job_b admits immediately.
                let t3 = departed + Duration::from_millis(4000);
                d.with(|s| {
                    s.view.births.remove(&1715850);
                });
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - baseline)),
                        ..Default::default()
                    },
                    t3,
                );
                d.with(|s| schedule_at(&d, s, t3));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.job(SIDE, job_b).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn clean_departure_with_live_cpu_process_admits_immediately() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let baseline = 10 * MIB;

                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - baseline)),
                        ..Default::default()
                    },
                    t0,
                );
                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                let (job_b, _rb) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("b"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    a.pid_host = Some(222_222);
                    a.process_started = Some(777);
                    s.view.births.insert(222_222, 777);
                    finish_run(&d, s, SIDE, job_a, Some(0), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // First fresh sample after departure: PID 222_222 stays alive on CPU, card VRAM is clean.
                let t1 = departed + Duration::from_millis(15);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - baseline)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.job(SIDE, job_b).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn shared_admission_respects_departing_unattributed_vram() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                let t0 = Instant::now();
                let total = 32 * GIB;

                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total)),
                        ..Default::default()
                    },
                    t0,
                );
                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    a.pid_host = Some(333_333);
                    a.process_started = Some(888);
                    s.view.births.insert(333_333, 888);
                    finish_run(&d, s, SIDE, job_a, Some(0), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                let (big_shared, _rbig) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 28 * GIB,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("big"))
                    },
                    false,
                    None,
                );
                let (small_shared, _rsm) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Shared,
                        vram: 4 * GIB,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("sm"))
                    },
                    false,
                    None,
                );

                // 6 GiB unattributed VRAM leaves 26 GiB free: 28 GiB shared must wait!
                let t1 = departed + Duration::from_millis(20);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, 26 * GIB)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    let big = s.job(SIDE, big_shared).unwrap();
                    assert_eq!(big.state, JobState::Queued);
                    assert!(
                        big.reason
                            .as_deref()
                            .is_some_and(|r| r.contains("unattributed VRAM drains")),
                        "{:?}",
                        big.reason
                    );
                    assert_eq!(
                        s.job(SIDE, small_shared).unwrap().state,
                        JobState::Queued,
                        "small_shared waits behind big_shared when running == 0"
                    );
                });

                // Once the 6 GiB drains, 28 GiB shared admits cleanly.
                let t2 = departed + Duration::from_secs(2);
                d.with(|s| {
                    s.view.births.remove(&333_333);
                });
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total)),
                        ..Default::default()
                    },
                    t2,
                );
                d.with(|s| schedule_at(&d, s, t2));
                assert_eq!(d.with(|s| s.job(SIDE, big_shared).unwrap().state), JobState::Running);
            }

            #[test]
            fn exclusive_startup_promotion_waits_for_departing_unattributed_vram() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({"nvml": mock}));
                let t0 = Instant::now();
                let total = 32 * GIB;

                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total)),
                        ..Default::default()
                    },
                    t0,
                );
                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    a.pid_host = Some(444_444);
                    a.process_started = Some(555);
                    s.view.births.insert(444_444, 555);
                    finish_run(&d, s, SIDE, job_a, Some(0), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // Exclusive job with small 2 GiB startup (target 20 GiB) starts while 6 GiB is draining.
                let (starter_id, _rs) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        startup: Some(GpuStartup {
                            seconds: 10.0,
                            vram: 2 * GIB,
                            exclusive_vram: 20 * GIB,
                        }),
                        ..spec(Some("starter"))
                    },
                    true,
                    None,
                );
                let pid = std::process::id();
                let resume = d.with(|s| {
                    let j = s.job_mut(SIDE, starter_id).unwrap();
                    j.lease = true;
                    j.runner_pid = pid;
                    j.pid_host = Some(pid);
                    j.process_started = crate::procs::started(pid);
                    j.place = None;
                    crate::protocol::Resume {
                        id: starter_id,
                        token: j.token.clone(),
                        key: j.key,
                        running: false,
                    }
                });

                let t1 = departed + Duration::from_millis(20);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, 26 * GIB)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                assert!(d.with(|s| s.job(SIDE, starter_id).unwrap().starting()));

                // Promotion to exclusive must wait while departing 6 GiB unattributed VRAM remains,
                // even though 20 GiB <= 26 GiB free!
                let promoted = d.with(|s| {
                    crate::switch::gpu_start::step_for_test(&d, s, SIDE, pid, &resume, None)
                });
                assert_eq!(promoted, Ok(false), "promotion must wait until departing VMM VRAM drains");

                // Once drained, promotion succeeds immediately.
                let t2 = departed + Duration::from_millis(500);
                d.with(|s| {
                    s.view.births.remove(&444_444);
                });
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total)),
                        ..Default::default()
                    },
                    t2,
                );
                let promoted_after = d.with(|s| {
                    crate::switch::gpu_start::step_for_test(&d, s, SIDE, pid, &resume, None)
                });
                assert_eq!(promoted_after, Ok(true));
            }

            #[test]
            fn departing_vram_post_exit_and_live_timeouts_prevent_deadlock() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "departing_vram_drain_timeout_secs": 10.0,
                    "departing_vram_post_exit_timeout_secs": 2.0
                }));
                let t0 = Instant::now();
                let total = 32 * GIB;

                // Case A: departed PID already exited, 4 GiB unattributed persists -> clears after 2s post-exit
                // timeout and adopts 4 GiB as ambient baseline.
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total)),
                        ..Default::default()
                    },
                    t0,
                );
                let (a1, _ra1) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a1"))
                    },
                    false,
                    None,
                );
                let (b1, _rb1) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("b1"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, a1).unwrap();
                    a.pid_host = None;
                    a.process_started = None;
                    finish_run(&d, s, SIDE, a1, Some(0), None);
                    assert!(
                        s.departing_vram
                            .as_ref()
                            .is_some_and(|dep| dep.identities.is_empty()),
                        "Case A simulates an already-exited departed process"
                    );
                });
                let dep1 = d.with(|s| s.left_gpu_at.unwrap());

                let t1 = dep1 + Duration::from_secs(1);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, 28 * GIB)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                assert_eq!(d.with(|s| s.job(SIDE, b1).unwrap().state), JobState::Queued);

                let t2 = dep1 + Duration::from_millis(2100);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, 28 * GIB)),
                        ..Default::default()
                    },
                    t2,
                );
                d.with(|s| schedule_at(&d, s, t2));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.ambient_unattributed_vram, Some(4 * GIB));
                    assert_eq!(s.job(SIDE, b1).unwrap().state, JobState::Running);
                });

                // Case B: departed PID stays alive with +4 GiB excess above the new 4 GiB baseline (8 GiB used) ->
                // stays blocked past post_exit_timeout (5s), then releases at drain_timeout (10.1s).
                let (b2, _rb2) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("b2"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    let b = s.job_mut(SIDE, b1).unwrap();
                    b.pid_host = Some(555_555);
                    b.process_started = Some(1234);
                    s.view.births.insert(555_555, 1234);
                    finish_run(&d, s, SIDE, b1, Some(0), None);
                });
                let dep2 = d.with(|s| s.left_gpu_at.unwrap());

                let t3 = dep2 + Duration::from_secs(5);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, 24 * GIB)),
                        ..Default::default()
                    },
                    t3,
                );
                d.with(|s| schedule_at(&d, s, t3));
                assert_eq!(d.with(|s| s.job(SIDE, b2).unwrap().state), JobState::Queued);

                let t4 = dep2 + Duration::from_millis(10_100);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, 24 * GIB)),
                        ..Default::default()
                    },
                    t4,
                );
                d.with(|s| schedule_at(&d, s, t4));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.job(SIDE, b2).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn stopping_job_context_reset_does_not_raise_ambient_baseline() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({ "nvml": mock }));
                let t0 = Instant::now();
                let total = 32 * GIB;

                // Idle card has 512 MiB ambient unattributed VRAM.
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - 512 * MIB)),
                        ..Default::default()
                    },
                    t0,
                );
                let (a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("stopping_a"))
                    },
                    false,
                    None,
                );
                let (b, _rb) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("waiting_b"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let job = s.job_mut(SIDE, a).unwrap();
                    job.state = JobState::Stopping;
                });

                // While job A is Stopping, it resets its primary CUDA context so compute is empty,
                // while 5 GiB of cuMemCreate VMM handles remain live before finish_run.
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - 5 * GIB - 512 * MIB)),
                        ..Default::default()
                    },
                    t0 + Duration::from_millis(50),
                );
                assert_eq!(
                    d.with(|s| s.ambient_unattributed_vram),
                    Some(512 * MIB),
                    "Stopping job must not raise ambient unattributed baseline"
                );

                // finish_run records baseline 512 MiB, so B stays gated until the 5 GiB drains.
                d.with(|s| finish_run(&d, s, SIDE, a, Some(0), None));
                let dep = d.with(|s| s.left_gpu_at.unwrap());
                let t1 = dep + Duration::from_millis(50);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - 5 * GIB - 512 * MIB)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                assert_eq!(d.with(|s| s.job(SIDE, b).unwrap().state), JobState::Queued);
            }

            #[test]
            fn memory_reserved_is_excluded_from_unattributed_vram_and_clears_with_zero_stall() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({ "nvml": mock }));
                assert_eq!(d.config.departing_vram_slack_bytes, 512 * MIB);
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let reserved = 499 * MIB;

                // Exact live RTX 5090 snapshot: total=32607 MiB, free=23498 MiB, used=8611 MiB,
                // reserved=499 MiB, compute_procs=4246 + 4246 = 8492 MiB.
                // Unattributed VRAM must be 8611 - 8492 = 119 MiB (NOT 32607 - 23498 - 8492 = 617 MiB).
                let live_sample = crate::gpu::Sample {
                    compute: vec![(1001, Some(4_246 * MIB)), (1002, Some(4_246 * MIB))],
                    memory: Some((total, 23_498 * MIB)),
                    memory_used: Some(8_611 * MIB),
                    first_memory: Some((total, 23_498 * MIB, 8_611 * MIB)),
                    ..Default::default()
                };
                assert_eq!(unattributed_vram_bytes(&live_sample), Some(119 * MIB));

                // Even on a freshly started daemon with no prior idle baseline (ambient == None),
                // a clean departure leaving 119 MiB overhead + 499 MiB memory.reserved clears immediately.
                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                let (job_b, _rb) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("b"))
                    },
                    false,
                    None,
                );
                observe_at(&d, live_sample, t0);
                d.with(|s| {
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    a.state = JobState::Running;
                    a.pid_host = Some(2_099_911);
                    a.process_started = Some(4242);
                    s.view.births.insert(2_099_911, 4242);
                    assert_eq!(s.ambient_unattributed_vram, None);
                    finish_run(&d, s, SIDE, job_a, Some(0), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // First fresh sample after departure: 119 MiB driver overhead + 499 MiB memory.reserved.
                let t1 = departed + Duration::from_millis(50);
                let clean_after = crate::gpu::Sample {
                    compute: Vec::new(),
                    memory: Some((total, total - reserved - 119 * MIB)),
                    memory_used: Some(119 * MIB),
                    first_memory: Some((total, total - reserved - 119 * MIB, 119 * MIB)),
                    ..Default::default()
                };
                observe_at(&d, clean_after, t1);
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.ambient_unattributed_vram, Some(119 * MIB));
                    assert_eq!(s.job(SIDE, job_b).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn running_jobs_with_overlapping_nvml_vram_never_lower_ambient_baseline() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({ "nvml": mock }));
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let reserved = 499 * MIB;
                let idle_overhead = 266 * MIB;

                // Idle card establishes 266 MiB ambient baseline.
                let idle_sample = crate::gpu::Sample {
                    compute: Vec::new(),
                    memory: Some((total, total - reserved - idle_overhead)),
                    memory_used: Some(idle_overhead),
                    first_memory: Some((total, total - reserved - idle_overhead, idle_overhead)),
                    ..Default::default()
                };
                observe_at(&d, idle_sample.clone(), t0);
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.ambient_unattributed_vram), Some(idle_overhead));

                let (job_a, _ra) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("a"))
                    },
                    false,
                    None,
                );
                let (job_b, _rb) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("b"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let a = s.job_mut(SIDE, job_a).unwrap();
                    assert_eq!(a.state, JobState::Running);
                    a.pid_host = Some(300_001);
                    a.process_started = Some(1111);
                    a.gpu_processes = vec![JobGpuProcess {
                        pid: 300_001,
                        birth: 1111,
                        bytes: Some(8_700 * MIB),
                        ram_bytes: None,
                        cpu_cores: None,
                    }];
                    s.view.births.insert(300_001, 1111);
                });

                // While running, shared CUDA context/RM memory makes per-process NVML sum (8700 MiB)
                // exceed card memory.used (8611 MiB), producing unattr = 0 MiB.
                // Baseline MUST remain 266 MiB (never lowered toward 0 MiB).
                let t_run = t0 + Duration::from_millis(100);
                let overlapping_running = crate::gpu::Sample {
                    compute: vec![(300_001, Some(4_350 * MIB)), (300_002, Some(4_350 * MIB))],
                    memory: Some((total, 23_498 * MIB)),
                    memory_used: Some(8_611 * MIB),
                    first_memory: Some((total, 23_498 * MIB, 8_611 * MIB)),
                    ..Default::default()
                };
                assert_eq!(unattributed_vram_bytes(&overlapping_running), Some(0));
                observe_at(&d, overlapping_running.clone(), t_run);
                d.with(|s| {
                    observe_unattributed_vram(&d, s, &overlapping_running, t_run);
                    schedule_at(&d, s, t_run);
                    assert_eq!(
                        s.ambient_unattributed_vram,
                        Some(idle_overhead),
                        "active jobs must never shrink ambient_unattributed_vram below idle baseline"
                    );
                });

                // Departure returns to normal idle overhead + slight desktop jitter (+150 MiB):
                // excess is 150 MiB <= 512 MiB slack, so job_b admits immediately with 0 stall.
                d.with(|s| finish_run(&d, s, SIDE, job_a, Some(0), None));
                let departed = d.with(|s| s.left_gpu_at.unwrap());
                let t1 = departed + Duration::from_millis(50);
                let jittered_idle = crate::gpu::Sample {
                    compute: Vec::new(),
                    memory: Some((total, total - reserved - (idle_overhead + 150 * MIB))),
                    memory_used: Some(idle_overhead + 150 * MIB),
                    first_memory: Some((
                        total,
                        total - reserved - (idle_overhead + 150 * MIB),
                        idle_overhead + 150 * MIB,
                    )),
                    ..Default::default()
                };
                observe_at(&d, jittered_idle, t1);
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.job(SIDE, job_b).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn persistent_worker_requeuing_next_lease_is_pruned_and_never_stalls_15s() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "departing_vram_drain_timeout_secs": 15.0,
                    "departing_vram_post_exit_timeout_secs": 2.0
                }));
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let reserved = 499 * MIB;
                let baseline = 119 * MIB;

                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((total, total - reserved - baseline)),
                        memory_used: Some(baseline),
                        ..Default::default()
                    },
                    t0,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.ambient_unattributed_vram), Some(baseline));

                // Persistent worker PID 2099911 (with live helper child 2099912) runs lease s1.
                let (lease_1, _r1) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("worker"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let j1 = s.job_mut(SIDE, lease_1).unwrap();
                    assert_eq!(j1.state, JobState::Running);
                    j1.pid_host = Some(2_099_911);
                    j1.process_started = Some(4242);
                    s.view.parents.insert(2_099_912, 2_099_911);
                    s.view.births.insert(2_099_911, 4242);
                    s.view.births.insert(2_099_912, 4243);
                    finish_run(&d, s, SIDE, lease_1, Some(0), None);
                    let dep = s.departing_vram.as_ref().expect("departing watch active");
                    assert!(dep.identities.contains_key(&2_099_911));
                    assert!(dep.identities.contains_key(&2_099_912));
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // 31 ms later, the SAME persistent worker PID 2099911 re-queues with lease s2.
                let (lease_2, _r2) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("worker"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    let j2 = s.job_mut(SIDE, lease_2).unwrap();
                    j2.pid_host = Some(2_099_911);
                    j2.process_started = Some(4242);
                });

                // Even if an unexpected >512 MiB static unattributed excess (e.g. +900 MiB) is present,
                // reconciling prunes PID 2099911 (and its live child 2099912) from dep.identities so
                // admission does NOT stall for 15.0s and releases once post_exit_timeout (2.0s) passes.
                let t1 = departed + Duration::from_millis(50);
                let high_static = crate::gpu::Sample {
                    compute: Vec::new(),
                    memory: Some((total, total - reserved - (baseline + 900 * MIB))),
                    memory_used: Some(baseline + 900 * MIB),
                    ..Default::default()
                };
                observe_at(&d, high_static.clone(), t1);
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    let dep = s.departing_vram.as_ref().expect("waiting for post_exit_timeout");
                    assert!(
                        dep.identities.is_empty(),
                        "re-queued persistent worker PID must be pruned from dep.identities: {:?}",
                        dep.identities
                    );
                    assert_eq!(s.job(SIDE, lease_2).unwrap().state, JobState::Queued);
                });

                let t2 = t1 + Duration::from_millis(2_050);
                observe_at(&d, high_static, t2);
                d.with(|s| schedule_at(&d, s, t2));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(
                        s.job(SIDE, lease_2).unwrap().state,
                        JobState::Running,
                        "persistent worker must admit without waiting for the 15s live-PID timeout"
                    );
                });

                // Also verify that if a second lease from the same worker is ALREADY queued when the
                // current lease finishes, record_departing_vram excludes that worker PID immediately.
                let (lease_3, _r3) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        ..spec(Some("worker"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    let j3 = s.job_mut(SIDE, lease_3).unwrap();
                    j3.pid_host = Some(2_099_911);
                    j3.process_started = Some(4242);
                    finish_run(&d, s, SIDE, lease_2, Some(0), None);
                    let dep = s.departing_vram.as_ref().expect("departing watch active");
                    assert!(
                        dep.identities.is_empty(),
                        "already-queued persistent worker PID must be excluded at record time: {:?}",
                        dep.identities
                    );
                });
            }

            #[test]
            fn genuine_multi_gib_vmm_leak_from_exiting_process_still_blocks_exclusive_admission() {
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({ "nvml": mock }));
                let t0 = Instant::now();
                let total = 32_607 * MIB;
                let reserved = 499 * MIB;
                let baseline = 119 * MIB;

                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - reserved - baseline)),
                        memory_used: Some(baseline),
                        first_memory: Some((total, total - reserved - baseline, baseline)),
                        ..Default::default()
                    },
                    t0,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.ambient_unattributed_vram), Some(baseline));

                let (leaker, _rl) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(600),
                        ..spec(Some("leaker"))
                    },
                    false,
                    None,
                );
                let (geist_suite, _rg) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(300),
                        ..spec(Some("geist_suite"))
                    },
                    false,
                    None,
                );
                d.with(|s| {
                    schedule_at(&d, s, t0);
                    let j = s.job_mut(SIDE, leaker).unwrap();
                    assert_eq!(j.state, JobState::Running);
                    j.pid_host = Some(1_800_001);
                    j.process_started = Some(9001);
                    s.view.births.insert(1_800_001, 9001);
                    finish_run(&d, s, SIDE, leaker, Some(0), None);
                });
                let departed = d.with(|s| s.left_gpu_at.unwrap());

                // Actually exiting PID 1800001 leaves 4 GiB of real unattributed VMM VRAM
                // (`memory.used - attributed = baseline + 4 GiB`).
                let leaked_used = baseline + 4 * GIB;
                let t1 = departed + Duration::from_secs(3);
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - reserved - leaked_used)),
                        memory_used: Some(leaked_used),
                        first_memory: Some((total, total - reserved - leaked_used, leaked_used)),
                        ..Default::default()
                    },
                    t1,
                );
                d.with(|s| schedule_at(&d, s, t1));
                d.with(|s| {
                    let g = s.job(SIDE, geist_suite).unwrap();
                    assert_eq!(
                        g.state,
                        JobState::Queued,
                        "4 GiB real VMM leak from exiting process must block exclusive admission past 2s"
                    );
                    let reason = g.reason.as_deref().unwrap_or("");
                    assert!(
                        reason.contains("unattributed GPU VRAM to drain")
                            && reason.contains("1800001"),
                        "unexpected wait reason: {reason:?}"
                    );
                });

                // Once PID 1800001 finishes exiting and RM reclaims the 4 GiB, geist_suite admits at once.
                let t2 = departed + Duration::from_secs(4);
                d.with(|s| {
                    s.view.births.remove(&1_800_001);
                });
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        compute: Vec::new(),
                        memory: Some((total, total - reserved - baseline)),
                        memory_used: Some(baseline),
                        first_memory: Some((total, total - reserved - baseline, baseline)),
                        ..Default::default()
                    },
                    t2,
                );
                d.with(|s| schedule_at(&d, s, t2));
                d.with(|s| {
                    assert!(s.departing_vram.is_none());
                    assert_eq!(s.job(SIDE, geist_suite).unwrap().state, JobState::Running);
                });
            }

            #[test]
            fn external_lookahead_decoupled_from_local_max_host_and_ready_brakes_but_honors_local_reserve() {
                use crate::protocol::{
                    ExecutionTarget, ExternalGpuRegistration, ExternalGpuState, ReadyFigures,
                };
                use tokio::sync::mpsc;

                const GIB_KIB: u64 = 1024 * 1024;
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "preparation_places": 4,
                    "preparation_max_jobs": 8,
                    "preparation_memory_throttle": true,
                }));
                let t0 = Instant::now();
                // 91 GiB host with 40 GiB available -> local max_host_bytes=24 GiB, reserve=16 GiB.
                *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 40 * GIB_KIB));
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((32 * GIB, 32 * GIB)),
                        ..Default::default()
                    },
                    t0,
                );

                // Occupy the local GPU with a 600s exclusive job.
                let (local_hold, _rl) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(600),
                        ..spec(Some("local_hold"))
                    },
                    false,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.job(SIDE, local_hold).unwrap().state), JobState::Running);

                // Register a 168 GiB remote-RAM external GPU (lookahead depth = 32) and occupy it.
                let (prov_tx, _prov_rx) = mpsc::unbounded_channel();
                let uid = match SIDE {
                    Side::Host(u) => u,
                    Side::Container => 1000,
                };
                d.with(|s| {
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        1,
                        uid,
                        prov_tx,
                        ExternalGpuRegistration {
                            gpu_id: "vast-ram:0".into(),
                            provider: "vast".into(),
                            instance_id: "inst-ram".into(),
                            device_ordinal: 0,
                            name: "NVIDIA RTX PRO 6000".into(),
                            gpu_class: Some("rtx_pro_6000".into()),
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
                            host_ram_used_bytes: Some(10 * GIB),
                            rented_since: None,
                            machine_alias: None,
                            provision_started_at: None,
                            owner_agent_id: Some("T3-00000000-0000-4000-8000-000000000001".into()),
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
                            authorized_sides: vec!["self".into()],
                            allowed_runners: vec!["opsec".into()],
                            allowed_categories: None,
                            state: ExternalGpuState::Ready,
                            note: None,
                            endpoint: serde_json::json!({"host": "10.0.0.88", "port": 22088}),
                        },
                    )
                    .unwrap();
                });
                let ext_target = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    ..Default::default()
                };
                let (ext_hold, _re) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(600),
                        execution_target: Some(ext_target.clone()),
                        ..spec(Some("ext_hold"))
                    },
                    false,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.job(SIDE, ext_hold).unwrap().state), JobState::Running);

                // Enqueue 20 external places (exceeding local max_host_bytes=24 GiB if charged 2 GiB
                // and exceeding local preparation_max_jobs=8 / max_ready_jobs=4): all 20 must wake
                // with target=vast-ram:0.
                let mut ext_ids = Vec::new();
                let mut ext_rxs = Vec::new();
                for i in 0..20 {
                    let (id, rx) = enter(
                        &d,
                        SIDE,
                        JobSpec {
                            mode: Mode::Exclusive,
                            vram: 0,
                            expected_runtime_secs: Some(30),
                            execution_target: Some(ext_target.clone()),
                            ..spec(Some(&format!("ext_{i}")))
                        },
                        true,
                        None,
                    );
                    ext_ids.push(id);
                    ext_rxs.push(rx);
                }
                d.with(|s| schedule_at(&d, s, t0));
                for (i, (&id, rx)) in ext_ids.iter().zip(ext_rxs.iter_mut()).enumerate() {
                    let tgt = d.with(|s| {
                        s.job(SIDE, id)
                            .unwrap()
                            .place
                            .as_ref()
                            .unwrap()
                            .target
                            .as_ref()
                            .map(|t| t.gpu_id.clone())
                    });
                    assert_eq!(tgt.as_deref(), Some("vast-ram:0"), "place {i} must wake with target");
                    let mut saw_prepare = false;
                    while let Ok(msg) = rx.try_recv() {
                        if let ClientMsg::Prepare {
                            prepare: true,
                            target: Some(t),
                        } = msg
                        {
                            assert_eq!(t.gpu_id, "vast-ram:0");
                            saw_prepare = true;
                        }
                    }
                    assert!(saw_prepare, "place {i} must receive Prepare with target");
                }

                // Mark 18 external places Ready (simulating remote pre-staging) and enqueue 4 more:
                // local max_ready_jobs brake (4) must NOT block them.
                d.with(|s| {
                    for &id in &ext_ids[..18] {
                        let job = s.job_mut(SIDE, id).unwrap();
                        crate::switch::preparation::ready(
                            job,
                            ReadyFigures {
                                vram: 0,
                                expected_runtime_secs: Some(30),
                                max_runtime_secs: None,
                                shutdown_grace_secs: Some(5.0),
                            },
                        )
                        .unwrap();
                    }
                });
                let mut more_ids = Vec::new();
                for i in 20..24 {
                    let (id, _rx) = enter(
                        &d,
                        SIDE,
                        JobSpec {
                            mode: Mode::Exclusive,
                            vram: 0,
                            expected_runtime_secs: Some(30),
                            execution_target: Some(ext_target.clone()),
                            ..spec(Some(&format!("ext_{i}")))
                        },
                        true,
                        None,
                    );
                    more_ids.push(id);
                }
                d.with(|s| schedule_at(&d, s, t0));
                for &id in &more_ids {
                    assert!(
                        d.with(|s| s.job(SIDE, id).unwrap().place.as_ref().unwrap().told()),
                        "local max_ready_jobs must not throttle external lookahead"
                    );
                }

                // Tighten local host MemAvailable below reserve (15 GiB < 16 GiB reserve):
                // new external places MUST pause so papa never OOMs!
                *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 15 * GIB_KIB));
                let (oom_guard_id, _rx_oom) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(30),
                        execution_target: Some(ext_target.clone()),
                        ..spec(Some("ext_oom_guard"))
                    },
                    true,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert!(
                    !d.with(|s| s.job(SIDE, oom_guard_id).unwrap().place.as_ref().unwrap().told()),
                    "local MemAvailable below reserve_bytes must halt external lookahead to protect papa"
                );

                // Restore local MemAvailable above reserve: guarded place wakes immediately!
                *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 40 * GIB_KIB));
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(
                    d.with(|s| s
                        .job(SIDE, oom_guard_id)
                        .unwrap()
                        .place
                        .as_ref()
                        .unwrap()
                        .target
                        .as_ref()
                        .map(|t| t.gpu_id.clone())),
                    Some("vast-ram:0".into())
                );
            }

            #[test]
            fn idle_external_gpu_wakes_immediately_despite_large_local_preparing_job() {
                use crate::protocol::{
                    ExecutionTarget, ExternalGpuRegistration, ExternalGpuState,
                };
                use tokio::sync::mpsc;

                const GIB_KIB: u64 = 1024 * 1024;
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "preparation_places": 4,
                    "preparation_max_jobs": 8,
                    "preparation_memory_throttle": true,
                }));
                let t0 = Instant::now();
                // 92 GiB host with 26 GiB available (16 GiB reserve).
                *d.hooks.meminfo_kib.lock().unwrap() = Some((92 * GIB_KIB, 26 * GIB_KIB));
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((32 * GIB, 32 * GIB)),
                        ..Default::default()
                    },
                    t0,
                );

                // Occupy local GPU (20 s remaining, within lead window), and enqueue a local
                // preparing job declaring 12 GiB host RAM so
                // `avail (26 GiB) - total_preparing_host_bytes (12 GiB) = 14 GiB < 16 GiB reserve`.
                let (local_hold, _rl) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(20),
                        ..spec(Some("local_hold"))
                    },
                    false,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(d.with(|s| s.job(SIDE, local_hold).unwrap().state), JobState::Running);

                let (local_prep, _rlp) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(300),
                        host_memory_bytes: Some(12 * GIB),
                        ..spec(Some("local_big_prep"))
                    },
                    true,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert!(d.with(|s| s.job(SIDE, local_prep).unwrap().place.as_ref().unwrap().told()));

                // Register an IDLE paid external GPU (`active_jobs == 0`, `used == 0`).
                let (prov_tx, _prov_rx) = mpsc::unbounded_channel();
                let uid = match SIDE {
                    Side::Host(u) => u,
                    Side::Container => 1000,
                };
                d.with(|s| {
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        1,
                        uid,
                        prov_tx,
                        ExternalGpuRegistration {
                            gpu_id: "colab-idle:0".into(),
                            provider: "colab".into(),
                            instance_id: "inst-idle".into(),
                            device_ordinal: 0,
                            name: "NVIDIA RTX PRO 6000".into(),
                            gpu_class: Some("rtx_pro_6000".into()),
                            compute_cap: [12, 0],
                            sm_count: Some(188),
                            vram_total_bytes: 96 * GIB,
                            pcie_bw_gbps: Some(64.0),
                            pci_gen: None,
                            gpu_lanes: None,
                            country_code: None,
                            region: None,
                            billing: None,
                            host_ram_total_bytes: Some(176 * GIB),
                            host_ram_used_bytes: Some(4 * GIB),
                            rented_since: None,
                            machine_alias: None,
                            provision_started_at: None,
                            owner_agent_id: Some("T3-00000000-0000-4000-8000-000000000001".into()),
                            max_runtime_secs: None,
                            max_runtime_grace_secs: None,
                            idle_timeout_secs: None,
                            idle_warn_secs: None,
                            idle_warn_repeat_secs: None,
                            idle_notify_agents: Vec::new(),
                            observe_only: false,
                            trusted: false,
                            interruptible: true,
                            prefer_busy: true,
                            verify_on_release: true,
                            authorized_sides: vec!["self".into()],
                            allowed_runners: vec!["opsec".into()],
                            allowed_categories: None,
                            state: ExternalGpuState::Ready,
                            note: None,
                            endpoint: serde_json::json!({"host": "10.0.0.99", "port": 22099}),
                        },
                    )
                    .unwrap();
                });

                // Submit 3 external-only jobs: job #1 (`used == 0`) and handover job #2 (`used == 1`,
                // `avail >= 4 GiB`) MUST wake immediately so the rented GPU never sits idle; job #3
                // (`used >= 2`) must pause under the 16 GiB local reserve guard with Blocker::HostMemory.
                let ext_target = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    allowed_gpu_classes: vec!["rtx_pro_6000".into()],
                    opsec: Some(true),
                    ..Default::default()
                };
                let (e1, _re1) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(30),
                        host_memory_bytes: Some(256 << 20),
                        execution_target: Some(ext_target.clone()),
                        ..spec(Some("ext_1"))
                    },
                    true,
                    None,
                );
                let (e2, _re2) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(30),
                        host_memory_bytes: Some(256 << 20),
                        execution_target: Some(ext_target.clone()),
                        ..spec(Some("ext_2"))
                    },
                    true,
                    None,
                );
                let (e3, _re3) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(30),
                        host_memory_bytes: Some(256 << 20),
                        execution_target: Some(ext_target),
                        ..spec(Some("ext_3"))
                    },
                    true,
                    None,
                );
                d.with(|s| schedule_at(&d, s, t0));
                assert!(
                    d.with(|s| s.job(SIDE, e1).unwrap().place.as_ref().unwrap().told()),
                    "head external job for idle rented GPU must wake immediately despite large local preparing job"
                );
                assert!(
                    d.with(|s| s.job(SIDE, e2).unwrap().place.as_ref().unwrap().told()),
                    "second handover external job must wake while host MemAvailable >= 4 GiB"
                );
                assert!(
                    !d.with(|s| s.job(SIDE, e3).unwrap().place.as_ref().unwrap().told()),
                    "deep speculative lookahead (#3+) still honors local 16 GiB reserve guard"
                );
            }

            #[test]
            fn local_hardware_incompatible_allow_local_jobs_behave_like_external_only() {
                use crate::protocol::{
                    Card, ExecutionTarget, ExternalGpuRegistration, ExternalGpuState, ReadyFigures,
                };
                use tokio::sync::mpsc;

                const GIB_KIB: u64 = 1024 * 1024;
                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "preparation_places": 2,
                    "preparation_max_jobs": 4,
                    "preparation_memory_throttle": true,
                }));
                let t0 = Instant::now();
                // 91 GiB host with 70 GiB available -> local max_host_bytes=24 GiB, reserve=16 GiB
                // (54 GiB preparing headroom, so 12 x 4 GiB = 48 GiB exceeds local max_host_bytes
                // while staying within local reserve_bytes).
                *d.hooks.meminfo_kib.lock().unwrap() = Some((91 * GIB_KIB, 70 * GIB_KIB));
                // Local card is an RTX 5090 (32 GiB).
                observe_at(
                    &d,
                    crate::gpu::Sample {
                        memory: Some((32 * GIB, 32 * GIB)),
                        card: Card {
                            name: "NVIDIA GeForce RTX 5090".into(),
                            gpu_class: Some("rtx_5090".into()),
                            compute_cap: Some([12, 0]),
                            sm_count: Some(170),
                            memory_total_mib: 32 * 1024,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    t0,
                );

                // Register an RTX PRO 6000 external GPU with `prefer_busy: false` so Pass 1 would
                // reject any job still treated as local-eligible.
                let (prov_tx, _prov_rx) = mpsc::unbounded_channel();
                let uid = match SIDE {
                    Side::Host(u) => u,
                    Side::Container => 1000,
                };
                d.with(|s| {
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        1,
                        uid,
                        prov_tx,
                        ExternalGpuRegistration {
                            gpu_id: "vast-6000:0".into(),
                            provider: "vast".into(),
                            instance_id: "inst-6000".into(),
                            device_ordinal: 0,
                            name: "NVIDIA RTX PRO 6000 Blackwell".into(),
                            gpu_class: Some("rtx_pro_6000".into()),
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
                            host_ram_used_bytes: Some(10 * GIB),
                            rented_since: None,
                            machine_alias: None,
                            provision_started_at: None,
                            owner_agent_id: Some("T3-00000000-0000-4000-8000-000000000001".into()),
                            max_runtime_secs: None,
                            max_runtime_grace_secs: None,
                            idle_timeout_secs: None,
                            idle_warn_secs: None,
                            idle_warn_repeat_secs: None,
                            idle_notify_agents: Vec::new(),
                            observe_only: false,
                            trusted: false,
                            interruptible: false,
                            prefer_busy: false,
                            verify_on_release: false,
                            authorized_sides: vec!["self".into()],
                            allowed_runners: vec!["opsec".into()],
                            allowed_categories: None,
                            state: ExternalGpuState::Ready,
                            note: None,
                            endpoint: serde_json::json!({"host": "10.0.0.60", "port": 22060}),
                        },
                    )
                    .unwrap();
                });

                // Submit a place with `allow_local: true`, `prefer_external: Some(false)`,
                // `allowed_gpu_classes: ["rtx_pro_6000"]` (no `--external-only`).
                let pro6000_target = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: true,
                    allow_external: true,
                    prefer_external: Some(false),
                    opsec: Some(true),
                    allowed_gpu_classes: vec!["rtx_pro_6000".into()],
                    ..Default::default()
                };
                let (place_id, _place_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        execution_target: Some(pro6000_target.clone()),
                        ..spec(Some("pro6000_place"))
                    },
                    true,
                    None,
                );

                // Even before admission, local queue queries must treat this job as external-only.
                d.with(|s| {
                    assert!(s.queue_empty());
                    assert!(!s.exclusive_waiting());
                    assert!(!s.exclusive_queued());
                    assert!(!s.any_waiting());
                    assert!(!s.any_queued());
                    assert!(idle_hard_blocker(&d, s).is_none());
                });

                // Pass 1 external lookahead wakes it immediately with target="vast-6000:0" despite
                // `allow_local: true`, `prefer_external: Some(false)`, and `prefer_busy: false`.
                d.with(|s| schedule_at(&d, s, t0));
                assert_eq!(
                    d.with(|s| s
                        .job(SIDE, place_id)
                        .unwrap()
                        .place
                        .as_ref()
                        .unwrap()
                        .target
                        .as_ref()
                        .map(|t| t.gpu_id.clone())),
                    Some("vast-6000:0".into())
                );

                // Mark it Ready and simulate a stale local sample (`left_gpu_at > sample`) so
                // `local_sample_pending_for` would hold back a truly local-eligible job.
                // Pass 1 `admit_external_pass` must still admit it immediately onto vast-6000:0!
                d.with(|s| {
                    let job = s.job_mut(SIDE, place_id).unwrap();
                    crate::switch::preparation::ready(
                        job,
                        ReadyFigures {
                            vram: 0,
                            expected_runtime_secs: Some(60),
                            max_runtime_secs: None,
                            shutdown_grace_secs: Some(5.0),
                        },
                    )
                    .unwrap();
                    s.left_gpu_at = Some(t0 + Duration::from_secs(1));
                });
                d.with(|s| admit_external_pass(&d, s, t0 + Duration::from_secs(2), true));
                assert_eq!(d.with(|s| s.job(SIDE, place_id).unwrap().state), JobState::Running);
                assert_eq!(
                    d.with(|s| s.job(SIDE, place_id).unwrap().assigned_gpu.clone()),
                    Some("vast-6000:0".into())
                );

                // While vast-6000:0 is occupied, enqueue 12 more `allow_local: true, gpu_class: rtx_pro_6000`
                // places (exceeding local max_jobs=4 and local max_host_bytes=24G if charged 4G each):
                // all 12 wake via external lookahead and never set local `any_ready_normal_queued` or
                // consume local host budget.
                let mut more_ids = Vec::new();
                for i in 0..12 {
                    let (id, _rx) = enter(
                        &d,
                        SIDE,
                        JobSpec {
                            mode: Mode::Exclusive,
                            vram: 0,
                            expected_runtime_secs: Some(30),
                            host_memory_bytes: Some(4 * GIB),
                            execution_target: Some(pro6000_target.clone()),
                            ..spec(Some(&format!("pro6000_ext_{i}")))
                        },
                        true,
                        None,
                    );
                    more_ids.push(id);
                }
                d.with(|s| {
                    s.left_gpu_at = None;
                    schedule_at(&d, s, t0 + Duration::from_secs(3));
                });
                for &id in &more_ids {
                    assert_eq!(
                        d.with(|s| s
                            .job(SIDE, id)
                            .unwrap()
                            .place
                            .as_ref()
                            .unwrap()
                            .target
                            .as_ref()
                            .map(|t| t.gpu_id.clone())),
                        Some("vast-6000:0".into()),
                        "local-hardware-incompatible allow_local=true place {id} must wake via external lookahead"
                    );
                }
            }

            #[test]
            fn multi_gpu_same_machine_handover_admits_onto_free_sibling_and_clears_prepared_target() {
                use crate::protocol::{
                    ExecutionTarget, ExternalGpuRegistration, ExternalGpuState, ReadyFigures,
                };
                use tokio::sync::mpsc;

                let (d, _dir) = daemon(serde_json::json!({
                    "preparation_places": 4,
                    "preparation_memory_throttle": false,
                }));
                let t0 = Instant::now();
                let uid = match SIDE {
                    Side::Host(u) => u,
                    Side::Container => 1000,
                };
                let (tx_m, _rx_m) = mpsc::unbounded_channel();
                let (tx_o, _rx_o) = mpsc::unbounded_channel();

                let make_reg = |gpu_id: &str, provider: &str, inst: &str, ord: u32| {
                    let mut reg = ExternalGpuRegistration::untrusted_opsec(
                        gpu_id,
                        provider,
                        inst,
                        ord,
                        "NVIDIA RTX PRO 6000 Blackwell",
                        [12, 0],
                        96 * GIB,
                        serde_json::json!({"host": format!("{inst}.internal"), "port": 22000 + ord}),
                    )
                    .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
                    reg.verify_on_release = false;
                    reg
                };

                d.with(|s| {
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        1,
                        uid,
                        tx_m.clone(),
                        make_reg("m-host:0", "colab", "gpu-g4-s-multi", 0),
                    )
                    .unwrap();
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        1,
                        uid,
                        tx_m.clone(),
                        make_reg("m-host:1", "colab", "gpu-g4-s-multi", 1),
                    )
                    .unwrap();
                    crate::switch::external::register_gpu(
                        &d,
                        s,
                        2,
                        uid,
                        tx_o.clone(),
                        make_reg("a-other:0", "vast", "other-cold", 0),
                    )
                    .unwrap();
                });

                let ext_only = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    ..Default::default()
                };
                let make_spec = |gpu_id: Option<&str>| {
                    let mut t = ext_only.clone();
                    t.gpu_id = gpu_id.map(str::to_string);
                    JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        expected_runtime_secs: Some(60),
                        execution_target: Some(t),
                        ..spec(Some("uid-1000"))
                    }
                };

                // Occupy all 3 GPUs initially.
                let (h0, _) = enter(&d, SIDE, make_spec(Some("m-host:0")), false, None);
                let (h1, _) = enter(&d, SIDE, make_spec(Some("m-host:1")), false, None);
                let (ho, _) = enter(&d, SIDE, make_spec(Some("a-other:0")), false, None);
                d.with(|s| schedule_at(&d, s, t0));
                for id in [h0, h1, ho] {
                    assert_eq!(d.with(|s| s.job(SIDE, id).unwrap().state), JobState::Running);
                }

                // Queue a place that can run on any external GPU; wake it onto m-host:0 explicitly
                // (or via lookahead) and verify `prepared_machine` is `colab-gpu-g4-s-multi`.
                let (p_id, _p_rx) = enter(&d, SIDE, make_spec(None), true, None);
                d.with(|s| {
                    // Make a-other:0 Draining briefly so lookahead assigns m-host:0.
                    s.external_gpus.get_mut("a-other:0").unwrap().state = ExternalGpuState::Draining;
                    schedule_at(&d, s, t0);
                    let job = s.job(SIDE, p_id).unwrap();
                    let p = job.place.as_ref().unwrap();
                    assert_eq!(p.prepared_gpu_id.as_deref(), Some("m-host:0"));
                    assert_eq!(p.prepared_machine.as_deref(), Some("colab-gpu-g4-s-multi"));
                    assert_eq!(job.prepared_machine_label().as_deref(), Some("colab-gpu-g4-s-multi"));

                    // Bring a-other:0 back to Ready, mark p_id Ready, and free BOTH m-host:1 and a-other:0
                    // while m-host:0 stays busy!
                    s.external_gpus.get_mut("a-other:0").unwrap().state = ExternalGpuState::Ready;
                    crate::switch::preparation::ready(
                        s.job_mut(SIDE, p_id).unwrap(),
                        ReadyFigures {
                            vram: 0,
                            expected_runtime_secs: Some(60),
                            max_runtime_secs: None,
                            shutdown_grace_secs: Some(5.0),
                        },
                    )
                    .unwrap();
                    finish_run(&d, s, SIDE, h1, Some(0), None);
                    finish_run(&d, s, SIDE, ho, Some(0), None);
                    schedule_at(&d, s, t0 + Duration::from_secs(1));

                    let admitted = s.job(SIDE, p_id).unwrap();
                    assert_eq!(admitted.state, JobState::Running);
                    assert_eq!(
                        admitted.assigned_gpu.as_deref(),
                        Some("m-host:1"),
                        "ready job prepared on m-host:0 must immediately admit onto free sibling m-host:1 ahead of a-other:0"
                    );
                    assert_eq!(admitted.prepared_machine_label(), None);
                    let p_after = admitted.place.as_ref().unwrap();
                    assert_eq!(p_after.target, None);
                    assert_eq!(p_after.prepared_gpu_id, None);
                    assert_eq!(p_after.prepared_provider, None);
                    assert_eq!(p_after.prepared_instance_id, None);
                    assert_eq!(p_after.prepared_machine, None);
                });
            }

            #[test]
            fn external_idle_only_filler_runs_while_local_trains_and_yields_immediately_to_normal() {
                use crate::protocol::{
                    Category, ExecutionTarget, ExternalGpuRegistration, ExternalGpuState,
                };
                use tokio::sync::mpsc;

                let mock = crate::roles::nvml_mock();
                let (d, _dir) = daemon(serde_json::json!({
                    "nvml": mock,
                    "idle_only_dwell_secs": 30.0,
                    "coop_min_hold_secs": 60.0,
                }));
                let t0 = Instant::now();
                observe_at(&d, crate::gpu::Sample::default(), t0);

                // Register a prefer_busy interruptible Vast RTX 5090 (non-China).
                let (prov_tx, _prov_rx) = mpsc::unbounded_channel();
                let uid = match SIDE {
                    Side::Host(u) => u,
                    Side::Container => 1000,
                };
                let reg = ExternalGpuRegistration::untrusted_opsec(
                    "vast-5090:0",
                    "vast",
                    "inst-5090",
                    0,
                    "NVIDIA GeForce RTX 5090",
                    [12, 0],
                    32 * GIB,
                    serde_json::json!({"host": "10.0.0.50", "port": 22050}),
                )
                .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
                .with_pci_gen(Some(5))
                .with_gpu_lanes(Some(16))
                .with_country_code(Some("BE"))
                .with_state(ExternalGpuState::Ready);
                d.with(|s| {
                    crate::switch::external::register_gpu(&d, s, 1, uid, prov_tx, reg).unwrap();
                });

                // 1. Start a local long Train job on papa:0 (local GPU is busy).
                let (local_train, _) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        category: Category::Train,
                        expected_runtime_secs: Some(3600),
                        ..spec(Some("local_train"))
                    },
                    false,
                    None,
                );
                // 2. Submit a cooperative `--idle-only --allow-external` Inference CoT filler.
                let filler_target = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: true,
                    allow_external: true,
                    opsec: Some(true),
                    allow_china: true,
                    ..Default::default()
                };
                let (filler, _filler_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        category: Category::Inference,
                        cooperative: true,
                        idle_only: true,
                        idle_dwell_secs: Some(30.0),
                        expected_runtime_secs: Some(300),
                        execution_target: Some(filler_target),
                        ..spec(Some("cot_filler"))
                    },
                    false,
                    None,
                );

                // At t0: local train runs on local GPU; external idle clock starts; filler waits.
                d.with(|s| reconcile(&d, s, t0));
                assert_eq!(d.with(|s| s.job(SIDE, local_train).unwrap().state), JobState::Running);
                assert_eq!(d.with(|s| s.job(SIDE, local_train).unwrap().assigned_gpu.clone()), None);
                assert_eq!(d.with(|s| s.job(SIDE, filler).unwrap().state), JobState::Queued);

                // At t0 + 3s (> 2s prefer_busy external dwell cap, even though job dwell is 30s and
                // local GPU is actively training!): filler MUST admit onto vast-5090:0.
                let t1 = t0 + Duration::from_secs(3);
                d.with(|s| reconcile(&d, s, t1));
                assert_eq!(d.with(|s| s.job(SIDE, filler).unwrap().state), JobState::Running);
                assert_eq!(
                    d.with(|s| s.job(SIDE, filler).unwrap().assigned_gpu.clone()).as_deref(),
                    Some("vast-5090:0")
                );

                // 3. Normal Benchmark arrives 1s later (well below 60s coop_min_hold_secs):
                //    cooperative `--idle-only` filler MUST yield IMMEDIATELY (`min_hold = 0`).
                let bench_target = ExecutionTarget {
                    runner: Some("opsec".into()),
                    allow_local: false,
                    allow_external: true,
                    opsec: Some(true),
                    ..Default::default()
                };
                let (bench, _bench_rx) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        category: Category::Benchmark,
                        expected_runtime_secs: Some(30),
                        execution_target: Some(bench_target),
                        ..spec(Some("kernel_bench"))
                    },
                    false,
                    None,
                );
                let t2 = t1 + Duration::from_secs(1);
                d.with(|s| reconcile(&d, s, t2));
                assert!(
                    d.with(|s| s.job(SIDE, filler).unwrap().yield_sent),
                    "cooperative idle-only filler on external GPU must yield immediately when normal benchmark arrives"
                );
                assert_eq!(d.with(|s| s.job(SIDE, bench).unwrap().state), JobState::Queued);

                // 4. An idle-only filler declaring `--turn-secs 45` holds its short turn floor
                //    (protecting 15-25s model cold-load + 1 small shard) before yielding, and
                //    `cancel` honors per-job `kill_grace_secs: Some(90.0)` instead of 10s.
                d.with(|s| {
                    finish_run(&d, s, SIDE, filler, Some(0), None);
                    end_job(&d, s, SIDE, bench, JobState::Cancelled, "done".into());
                    // Re-mark external GPU Ready after verify_on_release Cleaning.
                    s.external_gpus.get_mut("vast-5090:0").unwrap().state = ExternalGpuState::Ready;
                });
                let (turn_filler, _) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        category: Category::Inference,
                        cooperative: true,
                        turn_secs: Some(45.0),
                        idle_only: true,
                        idle_dwell_secs: Some(2.0),
                        expected_runtime_secs: Some(300),
                        kill_grace_secs: Some(90.0),
                        execution_target: Some(ExecutionTarget {
                            runner: Some("opsec".into()),
                            allow_local: false,
                            allow_external: true,
                            opsec: Some(true),
                            ..Default::default()
                        }),
                        ..spec(Some("inkling_filler"))
                    },
                    false,
                    None,
                );
                let t3 = t2 + Duration::from_secs(1);
                d.with(|s| reconcile(&d, s, t3));
                let t4 = t3 + Duration::from_secs(3);
                d.with(|s| reconcile(&d, s, t4));
                assert_eq!(d.with(|s| s.job(SIDE, turn_filler).unwrap().state), JobState::Running);

                let (bench2, _) = enter(
                    &d,
                    SIDE,
                    JobSpec {
                        mode: Mode::Exclusive,
                        category: Category::Benchmark,
                        expected_runtime_secs: Some(30),
                        execution_target: Some(ExecutionTarget {
                            runner: Some("opsec".into()),
                            allow_local: false,
                            allow_external: true,
                            opsec: Some(true),
                            ..Default::default()
                        }),
                        ..spec(Some("kernel_bench_2"))
                    },
                    false,
                    None,
                );
                // At +20s (< 45s explicit turn_secs): must NOT yield yet.
                d.with(|s| reconcile(&d, s, t4 + Duration::from_secs(20)));
                assert!(
                    !d.with(|s| s.job(SIDE, turn_filler).unwrap().yield_sent),
                    "idle-only filler with explicit --turn-secs 45 must not yield during cold load"
                );
                // At +46s (>= 45s explicit turn_secs): MUST yield now.
                d.with(|s| reconcile(&d, s, t4 + Duration::from_secs(46)));
                assert!(
                    d.with(|s| s.job(SIDE, turn_filler).unwrap().yield_sent),
                    "idle-only filler with explicit --turn-secs 45 must yield once turn_secs elapses"
                );
                assert_eq!(d.with(|s| s.job(SIDE, bench2).unwrap().state), JobState::Queued);
            }
        }
    }
}
