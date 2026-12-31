use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use tokio::sync::mpsc;

/// Cached serialized JSON for an immutable terminal `OwnJob`, keyed so any state/title mutation
/// automatically invalidates the entry.
#[derive(Clone)]
pub struct TerminalJsonCache {
    pub title_version: u64,
    pub state: JobState,
    pub runs: u32,
    pub receipts_len: usize,
    pub alerts_len: usize,
    pub raw: Arc<Box<RawValue>>,
}

use crate::protocol::{
    ArbiterCmd, ClientMsg, JobSpec, JobState, Mode, Placement, RunnerEvent, Sig,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Side {
    Host(u32),
    Container,
}

impl Side {
    /// The share of work that names none: its user's pool, or the container's. The OS session would not do:
    /// `gpu-run submit` starts each runner in a session of its own, and so does a campaign for each worker.
    pub fn pool(self) -> String {
        match self {
            Side::Host(uid) => format!("uid-{uid}"),
            Side::Container => "container".into(),
        }
    }
}

/// A process on the card, as the host numbers it, with the start time that tells it from a later process
/// given the same pid, its VRAM in bytes (unknown as None), and its host RSS/CPU cores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JobGpuProcess {
    pub pid: u32,
    pub birth: u64,
    pub bytes: Option<u64>,
    pub ram_bytes: Option<u64>,
    pub cpu_cores: Option<f64>,
}

pub struct SideJobs {
    pub prefix: String,
    pub next_id: u64,
    pub jobs: BTreeMap<u64, Job>,
}

/// What a multiplexed place session hears for one of its active places.
pub enum MuxNotice {
    Msg {
        client_id: String,
        job_id: u64,
        handle: String,
        msg: ClientMsg,
    },
    Closed {
        client_id: String,
        reason: String,
    },
}

/// Who acts on a job's grant: a gpu-run runner, a lease client itself, or a multiplexed place session;
/// after a restart of gpu-switch, nobody until the client resumes it.
pub enum Conn {
    Runner(mpsc::UnboundedSender<RunnerEvent>),
    Client(mpsc::UnboundedSender<ClientMsg>),
    MuxClient {
        client_id: String,
        tx: mpsc::UnboundedSender<MuxNotice>,
    },
    Detached { until: Instant },
}

/// Signals still to send, at absolute times.
pub struct Kill {
    pub steps: VecDeque<(Instant, Sig)>,
}

#[derive(Default)]
pub struct Police {
    pub compute_watchdog: super::compute_watchdog::ComputeWatchdog,
    pub allocated: bool,
    pub used_compute: bool,
    pub startup_since: Option<Instant>,
    pub startup_fired: bool,
    pub idle_since: Option<Instant>,
    /// 0 none, 1 SIGINT sent, 2 SIGTERM sent, 3 SIGKILL sent.
    pub idle_stage: u8,
    pub idle_stage_at: Option<Instant>,
    pub shared_spent: f64,
    pub shared_sample_at: Option<Instant>,
    /// The holder ended its session and was answered with the grant's violations, or the card was lost under the
    /// grant; nothing after is judged.
    pub concluded: bool,
    /// The grant's final report was taken: the grant ended for its holder.
    pub reported: bool,
}

/// How a loss reached a job (`Job::device_lost`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Association {
    /// The open grant's run is linked to the loss, and its holder is told.
    Marked,
    /// The open grant's run already has a loss from an earlier interval: it keeps its first.
    AlreadyMarked,
    /// The grant ended at its final report.
    Ended,
    /// The job holds no grant.
    NotHeld,
}

/// What ends a grant for its holder: its run's broken rules and its loss, at the final report's snapshot, and the
/// card as sampled over its grants.
pub struct FinalReport {
    pub violations: Vec<crate::protocol::Violation>,
    pub device_lost: Option<crate::protocol::GrantLoss>,
    pub telemetry: Option<crate::protocol::JobTelemetry>,
    pub timing: Option<crate::protocol::JobTiming>,
}

pub struct Job {
    pub(super) gpu_start: Option<super::gpu_start::Phase>,
    pub retention: Option<super::retention::Retention>,
    /// Monotonically shrunk VRAM reservation after `Request::SettleVram` on a running shared lease.
    pub settled_vram: Option<u64>,
    pub terminal_status: Option<crate::protocol::TerminalStatus>,
    /// The GPU usage contract's broken rules, once each (`super::contract`).
    pub violations: Vec<crate::protocol::Violation>,
    /// Additional operational alerts recorded on this job (e.g. mean power/usage alerts).
    pub alerts: Vec<crate::protocol::JobAlert>,
    /// Alert kinds already fired for this job (each `(job, alert_kind)` can only trigger/steer once).
    pub alerts_fired: HashSet<crate::protocol::AlertKind>,
    /// Buffered alerts waiting for this job's batch window (2 min for train, 10 s for non-train, or job end).
    pub pending_alerts: Vec<(crate::protocol::AlertKind, String)>,
    /// True once the 2-minute training efficiency check has been evaluated for this job (persists across yields).
    pub train_efficiency_checked: bool,
    /// Run number whose initial startup alert batch window has already flushed.
    pub alert_batch_flushed_run: u32,
    /// Run number for which `no_util_budget_stage` was recorded.
    pub no_util_budget_warned_run: u32,
    /// Highest cumulative no-utilisation budget warning stage fired during
    /// `no_util_budget_warned_run` (0 = none, 1 = 25%, 2 = 50%, 3 = 100%).
    pub no_util_budget_stage: u8,
    /// Monotonic instant when the job entered its main `running` phase (after any `starting` phase).
    pub main_phase_started_at: Option<Instant>,
    /// Cumulative telemetry seconds recorded before the current run began (for per-run batch windows).
    pub run_telem_baseline_secs: f64,
    /// `(pid, birth_ticks)` starting at peer PID and walking supervisor ancestors for cooperative continuation.
    pub lineage: Vec<(u32, u64)>,
    /// Thread IDs whose CPU policy/niceness were boosted while this exclusive job used < half the
    /// host cores, mapped to their original `(policy, nice)` for restoration.
    pub boosted_nice: HashMap<u32, super::nice::SavedPriority>,
    /// The card losses linked to its runs, one association per run (`super::card`).
    pub device_lost: Vec<crate::protocol::GrantLoss>,
    /// The GPU processes of the job's tree in the latest card sample (`super::poller`).
    pub gpu_processes: Vec<JobGpuProcess>,
    /// Live host RAM (RSS) of the job's process tree in bytes (`super::poller`).
    pub host_memory_used_bytes: Option<u64>,
    /// Live only. Never restore a proportional reading across daemon handover.
    pub(super) ready_memory: Option<super::ready_memory::Reading>,
    /// Live CPU core usage of the job's process tree (`super::poller`).
    pub cpu_cores: Option<f64>,
    pub timing: Option<super::timing::Timing>,
    /// The card as sampled while it held its grants (`super::poller`); sealed once it never runs again.
    pub telemetry: super::telemetry::Telemetry,
    pub id: u64,
    pub handle: String,
    pub side: Side,
    pub spec: JobSpec,
    /// The share a fresh entry of this job took its turn by: `spec.share`, or the side's pool.
    pub share: String,
    pub cmd: Vec<String>,
    pub label: Option<String>,
    /// A lease client's job: its shared members never queue.
    pub group: Option<String>,
    /// A lease client rather than a gpu-run job.
    pub lease: bool,
    /// Lets the client resume the job after gpu-switch restarts.
    pub token: String,
    pub cwd: String,
    pub log: String,
    pub state: JobState,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub error: Option<String>,
    /// SO_PEERCRED pid of the runner or the lease client (host namespace).
    pub runner_pid: u32,
    pub conn: Conn,
    /// Teardown was started after the client's reattachment window expired.
    pub departing: bool,
    pub pid_inner: Option<u32>,
    /// Root of the job's process tree on the host.
    pub pid_host: Option<u32>,
    pub submitted_at: f64,
    pub started_at: Option<f64>,
    pub finished_at: Option<f64>,
    /// Finished and written to the history (`super::history`): it may leave memory.
    pub archived: bool,
    /// When this turn entered the queue, independent of its sorted position.
    pub entered_ns: u64,
    /// Place in the line while queued.
    pub key: Placement,
    /// Re-queued after a yield: behind the head, before fresh waiters.
    pub requeued: bool,
    pub runs: u32,
    pub admitted_at: Option<Instant>,
    pub yield_sent: bool,
    pub kill: Option<Kill>,
    /// How the run ends if it ends now: set by cancel, kill and policing.
    pub end_reason: Option<(JobState, String)>,
    pub police: Police,
    pub shutdown_grace_secs: Option<f64>,
    pub shutdown: Option<crate::protocol::ShutdownRequest>,
    /// Process birth identity, fencing enforcement against PID reuse.
    pub process_started: Option<u64>,
    /// The scheduler's current waiting reason; a lease client hears each change, unless it is a told place
    /// still preparing.
    pub reason: Option<String>,
    /// What the scheduler found blocking it, with `reason`.
    pub blocker: Option<crate::protocol::Blocker>,
    /// A place (`super::preparation`); none for an entry ready on arrival.
    pub place: Option<super::preparation::Place>,
    /// The owner a place was transferred from: its resent transfer is acknowledged again, and its resume
    /// is answered with the place's new owner.
    pub transferred_from: Option<crate::protocol::ProcessIdentity>,
    /// Assigned external GPU ID when admitted to an external GPU; None for local GPU or queued jobs.
    pub assigned_gpu: Option<String>,
    /// Past yielded or preempted turns recorded for this job ID (capped at `MAX_TURN_RECEIPTS`).
    pub turn_receipts: Vec<crate::protocol::TurnReceipt>,
    /// Number of entries in `turn_receipts` already written to `history/<side>/*.jsonl`.
    pub archived_receipts: usize,
    /// Post-utilization-start 30 s..90 s window accumulator for `train` efficiency notifications.
    pub train_efficiency: super::poller::TrainEfficiencyWindow,
    /// True once this job recorded a durable checkpoint to disk (`ReportCheckpoint` / restart suspend).
    pub checkpoint_saved: bool,
    /// True when this job's `cmd` acquires its own `gpu_queue.Lease` / `PlaceWaiter` and must be
    /// spawned directly on `gpu-run resume` without an outer `gpu-run submit` wrapper.
    pub self_leased: bool,
    /// Cached serialized `OwnJob` JSON once terminal (ephemeral; invalidated on state/title change).
    pub cached_terminal_json: Option<TerminalJsonCache>,
}

/// Maximum past turn receipts retained in memory per job ID.
const MAX_TURN_RECEIPTS: usize = 64;

/// Jobs that count as one: a lease group, or a job on its own.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Party {
    Group(Side, String),
    Alone(Side, u64),
}

impl Job {
    /// Effective scheduling mode: a job in bounded VRAM teardown (`retention.is_some()`) releases
    /// exclusivity so fitting shared jobs may join while VRAM drains. External status and history
    /// views report `self.spec.mode` so exclusive jobs stay listed as exclusive.
    pub fn mode(&self) -> Mode {
        match self.retention {
            Some(_) => Mode::Shared,
            None if self.starting() => Mode::Shared,
            None => self.spec.mode,
        }
    }

    pub fn reserved_vram(&self) -> u64 {
        match self.retention {
            Some(_) => 0,
            None if self.starting() => self.gpu_start.unwrap().reserved,
            None => self.settled_vram.unwrap_or(self.spec.vram),
        }
    }

    /// True only when an exclusive job is still in its pre-exclusive GPU startup phase.
    pub(super) fn exclusive_starting(&self) -> bool {
        self.spec.mode == Mode::Exclusive && self.starting()
    }

    pub fn party(&self) -> Party {
        match &self.group {
            Some(group) => Party::Group(self.side, group.clone()),
            None => Party::Alone(self.side, self.id),
        }
    }

    pub fn active(&self) -> bool {
        !self.state.is_terminal()
    }

    /// The scheduler may admit it: it arrived ready, or it is a place that sent `Ready`.
    pub fn admissible(&self) -> bool {
        self.place.as_ref().is_none_or(|place| place.ready.is_some())
    }

    /// It counts towards the places told: it arrived ready, or it is a told place that is neither parked nor
    /// auto-parked (`stalled`).
    pub fn counted(&self) -> bool {
        self.place
            .as_ref()
            .is_none_or(|place| place.told() && !place.parked && !place.stalled)
    }

    pub fn is_lease(&self) -> bool {
        self.lease
    }

    pub fn is_external(&self) -> bool {
        self.assigned_gpu.is_some()
    }

    pub fn allows_local(&self) -> bool {
        self.spec
            .execution_target
            .as_ref()
            .is_none_or(|t| t.allow_local)
    }

    pub fn allows_external(&self) -> bool {
        self.spec
            .execution_target
            .as_ref()
            .is_some_and(|t| t.allow_external)
    }

    pub fn prefers_external(&self) -> bool {
        self.spec
            .execution_target
            .as_ref()
            .is_some_and(|t| t.effective_prefer_external())
    }

    /// True when this job is OpSec-cleared (allowed to run on untrusted external GPUs as well as
    /// trusted GPUs including the local GPU).
    pub fn is_opsec(&self) -> bool {
        self.spec
            .execution_target
            .as_ref()
            .is_some_and(|t| t.effective_opsec())
    }

    /// Minimum total VRAM required on the GPU where this job runs (applies to both Shared and Exclusive).
    pub fn required_vram_bytes(&self) -> u64 {
        let min_target = self
            .spec
            .execution_target
            .as_ref()
            .and_then(|t| t.min_vram_bytes)
            .unwrap_or(0);
        self.spec.vram.max(min_target)
    }

    /// Runtime in seconds required for one turn / run when checking against a metered device's
    /// remaining budget (`None` when the job did not declare a positive runtime estimate or limit).
    pub fn budget_runtime_secs(&self) -> Option<u64> {
        let expected = self
            .spec
            .expected_runtime_secs
            .filter(|&s| s > 0)
            .map(|s| s as u64);
        if self.spec.cooperative {
            self.spec
                .turn_secs
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| s.ceil() as u64)
                .or(expected)
                .or(self.spec.max_runtime_secs)
        } else {
            expected.or(self.spec.max_runtime_secs)
        }
    }

    /// Assigned GPU label for owner status views: None while queued/never run, `"local"` or external `gpu_id` while running or after finishing a run.
    pub fn assigned_gpu_label(&self) -> Option<String> {
        if let Some(id) = &self.assigned_gpu {
            Some(id.clone())
        } else if matches!(self.state, JobState::Running | JobState::Stopping)
            || (self.state.is_terminal() && self.runs > 0)
        {
            Some("local".into())
        } else {
            None
        }
    }

    /// Canonical remote machine display ID where a queued place is currently preparing or ready
    /// (pre-staged into remote host RAM); None once admitted, terminal, untold, parked, or local.
    pub fn prepared_machine_label(&self) -> Option<String> {
        if self.state != JobState::Queued {
            return None;
        }
        self.place
            .as_ref()
            .filter(|p| p.told() && !p.parked)
            .and_then(|p| p.prepared_machine_id())
    }

    /// Appends a receipt for a turn that just ended via cooperative yield or preemption.
    pub fn record_turn_receipt(
        &mut self,
        state: JobState,
        finished_at: f64,
        assigned_gpu: Option<String>,
        error: Option<String>,
    ) {
        if self.runs == 0 {
            return;
        }
        let turn_timing = self
            .timing
            .as_ref()
            .and_then(|t| t.last_run_timing(self.runs));
        let cumulative_gpu = self.timing.as_ref().map(|t| t.snapshot(0).gpu_seconds);
        let wall_fallback = self
            .started_at
            .map(|st| (finished_at - st).max(0.0))
            .unwrap_or(0.0);
        let gpu_seconds = turn_timing
            .as_ref()
            .map(|t| t.gpu_seconds)
            .unwrap_or(wall_fallback);
        let receipt = crate::protocol::TurnReceipt {
            run: self.runs,
            state,
            started_at: self.started_at,
            finished_at,
            assigned_gpu,
            gpu_seconds,
            cumulative_gpu_seconds: cumulative_gpu,
            timing: turn_timing,
            telemetry: self.telemetry.summary(),
            exit_code: self.exit_code,
            signal: self.signal,
            error,
        };
        if let Some(existing) = self.turn_receipts.iter_mut().find(|r| r.run == receipt.run) {
            *existing = receipt;
            return;
        }
        if self.turn_receipts.len() >= MAX_TURN_RECEIPTS {
            let drop_n = self.turn_receipts.len() + 1 - MAX_TURN_RECEIPTS;
            self.turn_receipts.drain(..drop_n);
            self.archived_receipts = self.archived_receipts.saturating_sub(drop_n);
        }
        self.turn_receipts.push(receipt);
    }

    /// Waiting for its client to resume it, until when.
    pub fn detached(&self) -> Option<Instant> {
        match self.conn {
            Conn::Detached { until } => Some(until),
            _ => None,
        }
    }

    pub fn send_client(&self, msg: ClientMsg) {
        match &self.conn {
            Conn::Client(tx) => {
                let _ = tx.send(msg);
            }
            Conn::MuxClient { client_id, tx } => {
                let _ = tx.send(MuxNotice::Msg {
                    client_id: client_id.clone(),
                    job_id: self.id,
                    handle: self.handle.clone(),
                    msg,
                });
            }
            Conn::Runner(_) | Conn::Detached { .. } => {}
        }
    }

    pub fn go(&self) {
        let assignment = self
            .spec
            .execution_target
            .as_ref()
            .map(|_| crate::protocol::GpuAssignment::local());
        self.go_with(assignment);
    }

    pub fn go_with(&self, assignment: Option<crate::protocol::GpuAssignment>) {
        match &self.conn {
            Conn::Runner(tx) => {
                let _ = tx.send(RunnerEvent::Go { assignment });
            }
            Conn::Client(_) | Conn::MuxClient { .. } => {
                self.send_client(ClientMsg::Granted {
                    granted: true,
                    assignment,
                });
            }
            Conn::Detached { .. } => {}
        }
    }

    pub fn signal(&self, sig: Sig) {
        match &self.conn {
            Conn::Runner(tx) => {
                let _ = tx.send(RunnerEvent::Signal { sig });
            }
            Conn::Client(_) | Conn::MuxClient { .. } => {
                self.send_client(ClientMsg::Signal { signal: sig });
            }
            Conn::Detached { .. } => {}
        }
    }

    pub fn shutdown_notice(&self, request: crate::protocol::ShutdownRequest) {
        self.send_client(ClientMsg::Shutdown { shutdown: request });
    }

    pub fn revoke_for_restart(&mut self, reason: String) {
        self.send_client(ClientMsg::Revoked {
            revoked: reason.clone(),
        });
        super::control::hang_up_with_reason(self, &reason);
    }

    /// The holder reports that its run failed, before its own teardown: the run ends when it releases or exits.
    pub fn failure_reported(&mut self, reason: &str) {
        self.end_reason
            .get_or_insert((JobState::Failed, reason.chars().take(4096).collect()));
    }

    /// The rules the current grant broke: what a releasing lease client is answered.
    pub fn grant_violations(&self) -> Vec<crate::protocol::Violation> {
        self.violations
            .iter()
            .filter(|violation| violation.run == self.runs)
            .cloned()
            .collect()
    }

    /// Every recorded violation and every loss association again, for a holder that reattached; it ignores those
    /// it heard.
    pub fn replay_notices(&self) {
        for violation in self
            .violations
            .iter()
            .filter(|v| self.runs == 0 || v.run == self.runs)
        {
            self.violation_notice(violation.clone());
        }
        for grant in self
            .device_lost
            .iter()
            .filter(|g| self.runs == 0 || g.run == self.runs)
        {
            self.loss_notice(grant.clone());
        }
    }

    /// Links `loss` to the open grant's run: a grant is open while it runs and before its final report. Its holder is
    /// told, and no rule is judged over a span that a hardware loss ended.
    pub fn device_lost(&mut self, loss: &crate::protocol::DeviceLoss) -> Association {
        let open = self.state == JobState::Running;
        let linked = self.device_lost.iter().any(|grant| grant.run == self.runs);
        match (open, self.police.reported, linked) {
            (false, _, _) => Association::NotHeld,
            (true, true, _) => Association::Ended,
            (true, false, true) => Association::AlreadyMarked,
            (true, false, false) => {
                let grant = crate::protocol::GrantLoss {
                    run: self.runs,
                    loss: loss.clone(),
                };
                self.device_lost.push(grant.clone());
                self.police.concluded = true;
                self.loss_notice(grant);
                Association::Marked
            }
        }
    }

    /// The start of the open grant being timed: it runs and its final report was not taken.
    pub fn open_grant(&self) -> Option<u64> {
        self.timing
            .as_ref()
            .and_then(super::timing::Timing::window)
            .filter(|_| !self.police.reported)
    }

    /// The grant ends for its holder: one snapshot of its run's broken rules and its loss, after which nothing is
    /// judged and no later loss is linked.
    pub fn final_report(&mut self) -> FinalReport {
        self.police.reported = true;
        self.police.concluded = true;
        let at = monotonic_ns();
        FinalReport {
            violations: self.grant_violations(),
            device_lost: self.device_lost.iter().find(|grant| grant.run == self.runs).cloned(),
            telemetry: self.telemetry.summary(),
            timing: self.timing.as_ref().map(|timing| timing.snapshot(at)),
        }
    }

    /// The holder hears of a card loss linked to one of its runs: a lease client itself, a gpu-run job through its
    /// runner.
    fn loss_notice(&self, device_lost: crate::protocol::GrantLoss) {
        match &self.conn {
            Conn::Runner(tx) => {
                let _ = tx.send(RunnerEvent::DeviceLost { device_lost });
            }
            Conn::Client(_) | Conn::MuxClient { .. } => {
                self.send_client(ClientMsg::DeviceLost { device_lost });
            }
            Conn::Detached { .. } => {}
        }
    }

    /// The holder hears of each broken contract rule: a lease client itself, a gpu-run job through its runner.
    pub fn violation_notice(&self, violation: crate::protocol::Violation) {
        match &self.conn {
            Conn::Runner(tx) => {
                let _ = tx.send(RunnerEvent::Violation { violation });
            }
            Conn::Client(_) | Conn::MuxClient { .. } => {
                self.send_client(ClientMsg::Violation { violation });
            }
            Conn::Detached { .. } => {}
        }
    }

    pub fn runner(&self, ev: RunnerEvent) {
        if let Conn::Runner(tx) = &self.conn {
            let _ = tx.send(ev);
        }
    }

    /// Before its `Ready`, a told place hears only replays, signals and shutdown requests.
    pub fn waiting(&mut self, why: String, blocker: Option<crate::protocol::Blocker>) {
        let preparing = self
            .place
            .as_ref()
            .is_some_and(|place| place.told() && place.ready.is_none());
        if self.reason.as_ref() != Some(&why) && !preparing {
            self.send_client(ClientMsg::Waiting {
                waiting: why.clone(),
            });
        }
        self.reason = Some(why);
        self.blocker = blocker;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NPhase {
    /// Not in the line.
    Idle,
    /// Waiting in the line.
    Queued,
    Starting,
    Serving,
    /// `stop` sent.
    Stopping,
    /// NInfer stopped; waiting for its pid to leave the GPU.
    Releasing,
}

pub struct Ninfer {
    pub phase: NPhase,
    pub key: Placement,
    pub draining: bool,
    pub ns_pid: Option<u32>,
    pub host_pid: Option<u32>,
    pub error: Option<String>,
    pub failed: bool,
    pub retry_at: Option<Instant>,
    pub backoff: Duration,
    /// After the stop, start again without letting the line in (`--apply-now`).
    pub restart: bool,
    pub stopped_at: Option<Instant>,
    /// The arbiter link dropped (or gpu-switch restarted): NInfer keeps the
    /// GPU for `reattach_grace_secs` while the arbiter reconnects.
    pub link_lost_at: Option<Instant>,
    /// Currently starting, serving, or stopping model ID (None in legacy single-model mode).
    pub active_model: Option<String>,
    /// Model ID queued to start next when NInfer wins the GPU.
    pub queued_model: Option<String>,
    /// Default model ID announced by `gpu-arbiter` on attach.
    pub default_model: Option<String>,
    /// Ordered list of model IDs announced by `gpu-arbiter` on attach.
    pub catalog_models: Vec<String>,
    /// Live per-model request demand reported by `gpu-arbiter`.
    pub demand: Vec<crate::protocol::ArbiterModelDemand>,
    /// When an on-demand NInfer instance (`!serve_wanted`) first became completely idle.
    pub demand_idle_since: Option<Instant>,
    /// When the currently loaded model entered `NPhase::Serving`.
    pub serving_since: Option<Instant>,
    /// Target model ID for an in-place restart/model switch across `Stopping -> Releasing -> Starting`.
    pub switch_target_model: Option<String>,
    /// Last `ArbiterCmd::Status` pushed to `gpu-arbiter`, for change-based deduplication.
    pub last_pushed_status: Option<ArbiterCmd>,
}

pub struct Arbiter {
    pub conn: u64,
    pub tx: mpsc::UnboundedSender<ArbiterCmd>,
    pub host_pid: u32,
}

pub struct View {
    /// What the switch knows of the card (`super::card`).
    pub card: super::card::CardState,
    pub parents: HashMap<u32, u32>,
    /// Start times of the processes read in the same walk as `parents`.
    pub births: HashMap<u32, u64>,
    /// Previous per-process CPU ticks (`(pid, birth) -> utime + stime`) and monotonic timestamp (ns).
    pub prev_cpu_ticks: HashMap<(u32, u64), u64>,
    pub prev_cpu_tick_ns: Option<u64>,
    /// Automated watchman tracking state (foreign GPU PIDs, stuck/orphaned escalations, spin hangs, GPU LOST).
    pub watchman: super::watchman::WatchmanState,
}

/// Tracks recently departed local GPU work while card-wide unattributed VRAM (such as CUDA VMM
/// `cuMemCreate` physical handles surviving `cuDevicePrimaryCtxReset_v2` until process exit)
/// drains back to baseline before admitting exclusive or high-VRAM work.
#[derive(Debug, Clone)]
pub struct DepartingVram {
    /// Human-readable label of the most recently departed holder (e.g. `"s5018"` or `"NInfer"`).
    pub handle: String,
    /// Monotonic instant when the holder left the GPU.
    pub departed_at: Instant,
    /// Host `(pid, birth_ticks)` identities of departed process trees still alive when last sampled.
    pub identities: HashMap<u32, u64>,
    /// Monotonic instant when all tracked `identities` were first observed exited.
    pub all_exited_at: Option<Instant>,
    /// Pre-departure ambient unattributed card VRAM baseline (bytes).
    pub baseline_bytes: u64,
}

/// One waiting entry of the line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    Job(Side, u64),
    Ninfer,
}

pub struct State {
    pub serve_wanted: bool,
    pub switch_requested: bool,
    pub restart_requested: bool,
    /// `switch-ninfer`: NInfer's entry goes to the front of the line.
    pub switch_to_ninfer: bool,
    pub ninfer: Ninfer,
    pub arbiter: Option<Arbiter>,
    pub next_conn: u64,
    pub sides: BTreeMap<Side, SideJobs>,
    pub view: View,
    pub empty_since: Option<Instant>,
    /// When the GPU last became completely idle for `--idle-only` work (serving OFF, no non-idle jobs, no
    /// running/stopping jobs, card usable and fresh with no foreign compute processes).
    pub idle_since: Option<Instant>,
    pub skip_linger: bool,
    /// Last time a job or NInfer left the GPU: admissions need a newer sample.
    pub left_gpu_at: Option<Instant>,
    /// Active post-departure unattributed-VRAM drain watch (ephemeral, never persisted across restarts).
    pub departing_vram: Option<DepartingVram>,
    /// Observed ambient card-wide unattributed VRAM (`used - sum(processes)` in bytes) when steady.
    pub ambient_unattributed_vram: Option<u64>,
    pub profile_override: Option<String>,
    pub host_cache_override: Option<u64>,
    pub profile_current: Option<String>,
    pub host_cache_current: Option<u64>,
    /// External GPUs registered over provider sessions, keyed by `gpu_id`.
    pub external_gpus: BTreeMap<String, super::external::ExternalGpu>,
    /// Active external GPU plugin status entries, keyed by provider `conn_id`.
    pub external_plugins: BTreeMap<u64, super::external::ExternalPlugin>,
    /// Plugin-owned UI tabs, keyed by `(conn_id, tab_id)`.
    pub external_plugin_tabs: BTreeMap<(u64, String), super::external::ExternalPluginTab>,
    /// Monotonic sequence number for external GPU loss events.
    pub external_loss_seq: u64,
    /// Deterministic short machine alias registry (`papa`, `colab-1`, ...), persisted in `state.json`.
    pub machine_aliases: crate::gpu_display::MachineAliasRegistry,
    /// Durable GPU rental session ledger (`state_dir/rentals.json`).
    pub rentals: super::rentals::RentalLedger,
    /// Permanent cross-reboot cloud disk/volume rental ledger (`state_dir/disks.json`).
    pub disks: super::disks::DiskLedger,
    /// Machine-scoped rental governance state keyed by `(provider, instance_id)`.
    pub rental_gov: BTreeMap<(String, String), super::rental_gov::MachineGovernance>,
    /// Recent non-owner top-level consumer T3 thread IDs per normalized `gpu_class`
    /// (most-recent-first side-scoped `RecentConsumer` records), persisted in `state.json`.
    pub recent_external_consumers: BTreeMap<String, Vec<super::rental_gov::RecentConsumer>>,
    /// Monotonic timestamp of the last `rentals.json` flush (used to throttle telemetry-only writes).
    pub rentals_last_saved: Option<Instant>,
    /// True when `rentals` has unflushed telemetry changes pending the next throttled or shutdown save.
    pub rentals_dirty: bool,
    /// Monotonic timestamp of the last `disks.json` flush.
    pub disks_last_saved: Option<Instant>,
    /// True when `disks` has unflushed changes pending the next throttled or shutdown save.
    pub disks_dirty: bool,
    /// Reboot-durable pending work queue and zero-process T3 completion watches (`state_dir/pending_work.json`).
    pub durable: super::durable::DurableState,
    /// Active `gpu-run prepare-restart` drain freezing admissions until all jobs and NInfer exit.
    pub restart_drain: Option<super::durable::RestartDrain>,
    /// Cached preparation `RuntimeProfile`, keyed by a zero-allocation structural fingerprint so
    /// steady reconcile ticks do not rebuild 7 HashMaps over all kept jobs.
    pub(crate) cached_profile: Option<(
        super::preparation::ProfileFingerprint,
        super::preparation::RuntimeProfile,
    )>,
}

impl State {
    /// The state of a daemon whose card is `configured`, or a host without one.
    pub fn new(backoff: Duration, configured: bool) -> State {
        State {
            serve_wanted: false,
            switch_requested: false,
            restart_requested: false,
            switch_to_ninfer: false,
            ninfer: Ninfer {
                phase: NPhase::Idle,
                key: Placement { class: 1, ns: 0 },
                draining: false,
                ns_pid: None,
                host_pid: None,
                error: None,
                failed: false,
                retry_at: None,
                backoff,
                restart: false,
                stopped_at: None,
                link_lost_at: None,
                active_model: None,
                queued_model: None,
                default_model: None,
                catalog_models: Vec::new(),
                demand: Vec::new(),
                demand_idle_since: None,
                serving_since: None,
                switch_target_model: None,
                last_pushed_status: None,
            },
            arbiter: None,
            next_conn: 1,
            sides: BTreeMap::new(),
            view: View {
                card: super::card::CardState::new(configured),
                parents: HashMap::new(),
                births: HashMap::new(),
                prev_cpu_ticks: HashMap::new(),
                prev_cpu_tick_ns: None,
                watchman: super::watchman::WatchmanState::default(),
            },
            empty_since: None,
            idle_since: None,
            skip_linger: false,
            left_gpu_at: None,
            departing_vram: None,
            ambient_unattributed_vram: None,
            profile_override: None,
            host_cache_override: None,
            profile_current: None,
            host_cache_current: None,
            external_gpus: BTreeMap::new(),
            external_plugins: BTreeMap::new(),
            external_plugin_tabs: BTreeMap::new(),
            external_loss_seq: 0,
            machine_aliases: crate::gpu_display::MachineAliasRegistry::default(),
            rentals: super::rentals::RentalLedger::new(),
            disks: super::disks::DiskLedger::new(),
            rental_gov: BTreeMap::new(),
            recent_external_consumers: BTreeMap::new(),
            rentals_last_saved: None,
            rentals_dirty: false,
            disks_last_saved: None,
            disks_dirty: false,
            durable: super::durable::DurableState::default(),
            restart_drain: None,
            cached_profile: None,
        }
    }

    pub fn job(&self, side: Side, id: u64) -> Option<&Job> {
        self.sides.get(&side)?.jobs.get(&id)
    }

    pub fn job_mut(&mut self, side: Side, id: u64) -> Option<&mut Job> {
        self.sides.get_mut(&side)?.jobs.get_mut(&id)
    }

    /// A healthy running lease, asked about by its authenticated owner.
    pub fn owned_lease(
        &mut self,
        side: Side,
        peer_pid: u32,
        resume: &crate::protocol::Resume,
        what: &str,
    ) -> Result<&mut Job, String> {
        let job = self.job_mut(side, resume.id).ok_or("no such GPU lease")?;
        if !job.lease
            || job.runner_pid != peer_pid
            || job.token != resume.token
            || job.process_started != crate::procs::started(peer_pid)
        {
            return Err(format!("{what} requires the authenticated lease owner"));
        }
        if job.state != JobState::Running
            || job.kill.is_some()
            || job.end_reason.is_some()
            || job.shutdown.is_some()
            || job.departing
        {
            return Err(format!("{what} requires a healthy running lease"));
        }
        Ok(job)
    }

    /// An active lease (including one already shutting down or checkpointing for restart),
    /// authenticated by its owner PID, token, and process birth time.
    pub fn authenticate_active_lease(
        &self,
        side: Side,
        peer_pid: u32,
        resume: &crate::protocol::Resume,
        what: &str,
    ) -> Result<u64, String> {
        let job = self.job(side, resume.id).ok_or("no such GPU lease")?;
        if !job.lease
            || job.runner_pid != peer_pid
            || job.token != resume.token
            || job.process_started != crate::procs::started(peer_pid)
        {
            return Err(format!("{what} requires the authenticated lease owner"));
        }
        if job.state.is_terminal() {
            return Err(format!("{what} requires an active lease"));
        }
        Ok(job.id)
    }

    pub fn jobs(&self) -> impl Iterator<Item = &Job> {
        self.sides.values().flat_map(|s| s.jobs.values())
    }

    /// The GPU belongs to NInfer from its admission until it is off the card.
    pub fn ninfer_owns(&self) -> bool {
        matches!(
            self.ninfer.phase,
            NPhase::Starting | NPhase::Serving | NPhase::Stopping | NPhase::Releasing
        )
    }

    /// Waiting entries in line order. Any job with `max_priority: Some(m)` sorts strictly ahead of
    /// non-max entries (higher `m` first, ties broken by FIFO `key`), followed by normal/requeued/idle entries.
    pub fn line(&self) -> Vec<(Placement, Entry)> {
        let mut v: Vec<_> = self.jobs()
            .filter(|j| j.state == JobState::Queued)
            .map(|j| (j.key, Entry::Job(j.side, j.id)))
            .collect();
        if self.ninfer.phase == NPhase::Queued {
            v.push((self.ninfer.key, Entry::Ninfer));
        }
        v.sort_by_key(|&(key, entry)| self.line_rank(key, entry));
        v
    }

    pub(super) fn line_rank(&self, key: Placement, entry: Entry) -> (u8, std::cmp::Reverse<i64>, Placement) {
        let (tier, priority) = match entry {
            Entry::Ninfer => (u8::from(!self.switch_to_ninfer), i64::MAX),
            _ => match self.entry_max_priority(entry) {
                Some(m) => (0, m),
                None => (1, 0),
            },
        };
        (tier, std::cmp::Reverse(priority), key)
    }

    pub fn entry_max_priority(&self, e: Entry) -> Option<i64> {
        match e {
            Entry::Job(side, id) => self.job(side, id).and_then(|j| j.spec.max_priority),
            Entry::Ninfer => None,
        }
    }

    pub fn entry_priority(&self, e: Entry) -> i8 {
        match e {
            Entry::Job(side, id) => self.job(side, id).map(|j| j.spec.priority).unwrap_or(0),
            Entry::Ninfer => 0,
        }
    }

    /// The share a waiting entry took its turn by; NInfer has none.
    pub fn entry_share(&self, e: Entry) -> Option<&str> {
        match e {
            Entry::Job(side, id) => self.job(side, id).map(|j| j.share.as_str()),
            Entry::Ninfer => None,
        }
    }

    /// An admissible non-idle exclusive entry or NInfer waits in the line and is not blocked by a foreign GPU
    /// compute process; a place still preparing, an `--idle-only` job, or an exclusive entry that cannot run
    /// while a foreign process holds the card does not count (yielding managed jobs would not free the card).
    /// A sample taken before `left_gpu_at` may still list a just-departed managed job, so ignore stale samples.
    pub fn exclusive_waiting(&self) -> bool {
        let card = self
            .view
            .card
            .fresh_after(self.left_gpu_at)
            .then(|| self.view.card.sample())
            .flatten();
        self.line().iter().any(|(_, e)| {
            self.entry_mode(*e) == Mode::Exclusive
                && match e {
                    Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                        !j.spec.idle_only
                            && super::external::local_eligible(self, j)
                            && j.admissible()
                            && super::daemon::foreign_busy(self, card, &self.tree(j.pid_host)) == 0
                    }),
                    Entry::Ninfer => super::daemon::foreign_busy(self, card, &HashSet::new()) == 0,
                }
        })
    }

    /// Any non-idle, non-parked exclusive entry (ready, preparing, or untold) or NInfer waits in the line and
    /// is not blocked by a foreign GPU compute process. Unlike [`State::exclusive_waiting`], this includes
    /// unready places so backfill horizons and preparation lookahead do not deadlock with `place_lead_time`.
    pub fn exclusive_queued(&self) -> bool {
        let card = self
            .view
            .card
            .fresh_after(self.left_gpu_at)
            .then(|| self.view.card.sample())
            .flatten();
        self.line().iter().any(|(_, e)| {
            self.entry_mode(*e) == Mode::Exclusive
                && match e {
                    Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                        !j.spec.idle_only
                            && super::external::local_eligible(self, j)
                            && !j.place.as_ref().is_some_and(|p| p.parked)
                            && super::daemon::foreign_busy(self, card, &self.tree(j.pid_host)) == 0
                    }),
                    Entry::Ninfer => super::daemon::foreign_busy(self, card, &HashSet::new()) == 0,
                }
        })
    }

    /// An admissible non-idle shared entry waits specifically because running jobs do not leave
    /// enough VRAM room for it (`BlockerKind::VramRoom`), so yielding cooperative shared jobs
    /// frees the card for it.
    pub fn shared_vram_waiting(&self) -> bool {
        self.line().iter().any(|(_, e)| match e {
            Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                !j.spec.idle_only
                    && super::external::local_eligible(self, j)
                    && j.mode() == Mode::Shared
                    && j.admissible()
                    && j.blocker
                        .as_ref()
                        .is_some_and(|b| b.kind == crate::protocol::BlockerKind::VramRoom)
            }),
            Entry::Ninfer => false,
        })
    }

    /// Any non-idle, non-parked shared entry (ready, preparing, or untold) whose declared VRAM
    /// cannot fit beside the currently running shared jobs (or is already marked `VramRoom`).
    pub fn shared_vram_queued(&self) -> bool {
        if self.shared_vram_waiting() {
            return true;
        }
        let Some((total, _)) = self.view.card.sample().and_then(|c| c.memory) else {
            return false;
        };
        let mut running_by_party: HashMap<Party, u64> = HashMap::new();
        for j in self.running() {
            if j.retention.is_some() {
                continue;
            }
            running_by_party
                .entry(j.party())
                .and_modify(|v| *v = (*v).max(j.reserved_vram()))
                .or_insert(j.reserved_vram());
        }
        if running_by_party.is_empty() {
            return false;
        }
        let used: u64 = running_by_party
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        let free = total.saturating_sub(used);
        self.line().iter().any(|(_, e)| match e {
            Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                !j.spec.idle_only
                    && super::external::local_eligible(self, j)
                    && j.mode() == Mode::Shared
                    && !j.place.as_ref().is_some_and(|p| p.parked)
                    && !running_by_party.contains_key(&j.party())
                    && j.reserved_vram() > free
            }),
            Entry::Ninfer => false,
        })
    }

    /// An admissible non-idle entry (exclusive, shared, or NInfer) waits in the line and is not blocked by a
    /// foreign GPU compute process. Used by cooperative exclusive jobs, which block every waiting job
    /// regardless of mode.
    pub fn any_waiting(&self) -> bool {
        let card = self
            .view
            .card
            .fresh_after(self.left_gpu_at)
            .then(|| self.view.card.sample())
            .flatten();
        self.line().iter().any(|(_, e)| match e {
            Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                !j.spec.idle_only
                    && super::external::local_eligible(self, j)
                    && j.admissible()
                    && (j.mode() == Mode::Shared
                        || super::daemon::foreign_busy(self, card, &self.tree(j.pid_host)) == 0)
            }),
            Entry::Ninfer => super::daemon::foreign_busy(self, card, &HashSet::new()) == 0,
        })
    }

    /// Any non-idle, non-parked entry (ready, preparing, or untold; exclusive, shared, or NInfer) waits in the
    /// line and is not blocked by a foreign GPU compute process. Used by cooperative exclusive preparation
    /// lookahead so waiting places wake within `prepare_lead_secs` before the turn ends.
    pub fn any_queued(&self) -> bool {
        let card = self
            .view
            .card
            .fresh_after(self.left_gpu_at)
            .then(|| self.view.card.sample())
            .flatten();
        self.line().iter().any(|(_, e)| match e {
            Entry::Job(side, id) => self.job(*side, *id).is_some_and(|j| {
                !j.spec.idle_only
                    && super::external::local_eligible(self, j)
                    && !j.place.as_ref().is_some_and(|p| p.parked)
                    && (j.mode() == Mode::Shared
                        || super::daemon::foreign_busy(self, card, &self.tree(j.pid_host)) == 0)
            }),
            Entry::Ninfer => super::daemon::foreign_busy(self, card, &HashSet::new()) == 0,
        })
    }

    pub fn entry_mode(&self, e: Entry) -> Mode {
        match e {
            Entry::Job(side, id) => self.job(side, id).map(Job::mode).unwrap_or(Mode::Exclusive),
            Entry::Ninfer => Mode::Exclusive,
        }
    }

    /// No local-GPU running job and no non-idle local-eligible queued job; queued `--idle-only` jobs
    /// and external-only / local-hardware-incompatible jobs never block NInfer linger or keep the
    /// local card poller in its active 10 Hz cadence.
    pub fn queue_empty(&self) -> bool {
        !self.jobs().any(|j| {
            (j.state == JobState::Running && !j.is_external())
                || (j.state == JobState::Queued
                    && !j.spec.idle_only
                    && super::external::local_eligible(self, j))
        })
    }

    /// Jobs currently holding the local GPU.
    pub fn running(&self) -> impl Iterator<Item = &Job> {
        self.jobs()
            .filter(|j| j.state == JobState::Running && !j.is_external())
    }

    /// Jobs currently running on any GPU (local or external).
    pub fn all_running(&self) -> impl Iterator<Item = &Job> {
        self.jobs().filter(|j| j.state == JobState::Running)
    }

    /// Jobs currently holding one specific external GPU (including `Stopping` teardown until exit).
    pub fn external_running<'a>(&'a self, gpu_id: &'a str) -> impl Iterator<Item = &'a Job> {
        self.jobs().filter(move |j| {
            matches!(j.state, JobState::Running | JobState::Stopping)
                && j.assigned_gpu.as_deref() == Some(gpu_id)
        })
    }

    /// Host pids of a job's process tree, from the last poll.
    pub fn tree(&self, root: Option<u32>) -> HashSet<u32> {
        root.map(|r| crate::procs::job_tree(r, &self.view.parents))
            .unwrap_or_default()
    }

    pub fn profile_next(&self, default: &Option<String>) -> Option<String> {
        self.profile_override.clone().or_else(|| default.clone())
    }

    pub fn host_cache_next(&self, default: Option<u64>) -> Option<u64> {
        self.host_cache_override.or(default)
    }
}

pub fn monotonic_ns() -> u64 {
    crate::posix_clock::monotonic().as_nanos() as u64
}

/// The monotonic deadline of a positive, finite, representable duration.
pub fn deadline_after(now_ns: u64, seconds: f64, what: &str) -> Result<u64, String> {
    let duration = Duration::try_from_secs_f64(seconds)
        .map_err(|_| format!("{what} requires positive finite seconds"))?;
    let nanos =
        u64::try_from(duration.as_nanos()).map_err(|_| format!("{what} duration is too large"))?;
    if nanos == 0 {
        return Err(format!("{what} requires positive finite seconds"));
    }
    now_ns
        .checked_add(nanos)
        .ok_or_else(|| format!("{what} deadline is too large"))
}
