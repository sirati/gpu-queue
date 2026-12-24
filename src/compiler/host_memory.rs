//! Atomic host RAM admission, independent of compiler slots and CPU affinity.
//! Claims and compiler demand take turns by party: the party holding the least
//! RAM goes next.
//! Only the channel actor mutates claims. Durable PID birth identities survive
//! handover and cannot be kept alive by recycled PIDs or forked token holders.
use super::{
    budget::{Budget, Lending},
    clock::Clock,
    decision::{self, Counted, Decision, Decisions, Entry, Gpu, GpuTurn, Persisting, Phase, Record, Subject},
    fairness::{self, Shares},
    model::Purpose,
    party::{self, Attribution},
    precedence::{self, At, Candidate, Catalogue, Class, Figures, Registration, Head, Lacks, Precedence, RequestId, Standing, Work},
    protection::Protection,
    resources::{ProcessTree, Snapshot},
    store::{Operation, Store},
    watch::{Reply, Watches},
};
use crate::procs::{Peer, Process, Unread};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// A requester or a named worker that is proven gone.
const OWNER_GONE: &str = "host memory owner is gone";
/// Why a requester's or a named worker's identity is unknown, as a request's answer says it.
fn unread_owner(unread: Unread) -> String {
    match unread {
        Unread::Gone => OWNER_GONE.to_owned(),
        Unread::Failed(error) => format!("host memory owner's identity cannot be read: {error}"),
    }
}

// Old clients re-send acquisitions under a 30 s request deadline.
const ACQUIRE_HOLD: std::time::Duration = std::time::Duration::from_secs(20);
/// How long, in seconds, a granted claim's estimate stands before its processes are read exactly again.
const EXACT_EVERY: f64 = 60.0;
/// How long a granted `handoff: true` claim may wait for transfer before automatic withdrawal.
pub const HANDOFF_TTL_SECS: f64 = 15.0;

/// An asynchronous event to push to a persistent `host_memory_mux` connection.
#[derive(Clone, Debug)]
pub struct MuxEvent {
    pub mux_id: u64,
    pub payload: Value,
}

/// Current state of an engine-internal `ExecutionClass::Host` claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InternalClaimState {
    Pending,
    Granted { bytes: u64 },
    Failed(String),
    Missing,
}

fn parse_claim_id(request: &Value) -> Result<&str, String> {
    request["claim_id"]
        .as_str()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 128
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        })
        .ok_or_else(|| "invalid host memory claim identity".into())
}

fn parse_gpu_place_handle(value: &Value) -> Result<Option<String>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let handle = value.as_str().ok_or("invalid gpu_place_handle")?;
    if handle.is_empty()
        || handle.len() > 64
        || !handle
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("invalid gpu_place_handle".into());
    }
    Ok(Some(handle.to_owned()))
}
/// A protection request's id: the shape a claim's id takes.
fn protection_id(request: &Value) -> Result<&str, String> {
    request["protection_id"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        .ok_or_else(|| "invalid host memory protection identity".into())
}

/// Twice the error bound of a process's `RssAnon`: `/proc/<pid>/status` reads the kernel's per-CPU counter without
/// the CPUs' local counts, each of which the kernel folds in once it reaches a batch of max(32, 2 x CPUs) pages, so
/// one read is off by less than CPUs x batch pages; an estimate compares two reads. The configured CPUs are at
/// least the online ones the kernel's batch is sized by.
fn counter_error() -> u64 {
    static ERROR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ERROR.get_or_init(|| {
        // SAFETY: sysconf has no preconditions.
        let (cpus, page) = unsafe { (libc::sysconf(libc::_SC_NPROCESSORS_CONF), libc::sysconf(libc::_SC_PAGESIZE)) };
        let (cpus, page) = (cpus.max(1) as u64, page.max(4096) as u64);
        2 * cpus * (2 * cpus).max(32) * page
    })
}
/// Once the processes first seen since every granted claim was last read exactly share this much anonymous memory,
/// every granted claim is read exactly again: their forks may have lowered its processes' Pss_Anon by at most that.
const SHARING_FORK: u64 = 64 << 20;

/// One process's anonymous memory as last read exactly: its `Pss_Anon`, and its `RssAnon` read just after it.
#[derive(Clone, Copy, Debug)]
struct Reading {
    proportional: u64,
    resident: u64,
}
/// A granted claim's processes, by pid and birth, as last read exactly, and when, on the contract clock.
#[derive(Clone, Debug, Default)]
struct Readings {
    at: f64,
    processes: BTreeMap<(u32, u64), Reading>,
}
/// Each process's high-water mark one measurement read: pid, birth and bytes.
type HighWaters = Vec<(u32, u64, u64)>;
/// A claim's processes as one tick measured them.
struct Measured {
    /// Their anonymous memory: each process's exact `Pss_Anon`, or its estimate (`measure`); what the claim reports.
    anonymous: u64,
    /// The same less the counter's error bound for each estimated process (`counter_error`): what admission charges,
    /// never above the true figure.
    charged: u64,
    high_waters: HighWaters,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Identity {
    pid: u32,
    birth: u64,
}
impl Identity {
    /// The process `pid` names now: a worker a request names by pid.
    fn new(pid: u32) -> Result<Self, String> {
        Process::read(pid).map(Self::from).map_err(unread_owner)
    }
    /// The process a transfer names: `{pid, birth}`.
    fn named(value: &Value) -> Result<Self, String> {
        serde_json::from_value(value.clone())
            .map_err(|_| "a host memory transfer names its target as {pid, birth}".into())
    }
    fn alive(&self) -> bool {
        crate::procs::living(self.pid) == Some(self.birth)
    }
}
impl From<Process> for Identity {
    fn from(process: Process) -> Self {
        Self {
            pid: process.pid,
            birth: process.birth,
        }
    }
}
/// A claim, its party of type `P`: the party it was registered with, or, saved by generation 19 or earlier, none.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Claim<P = String> {
    id: String,
    owner: Identity,
    bytes: u64,
    label: String,
    order: u64,
    granted: bool,
    baseline_anonymous: u64,
    failure: Option<String>,
    retiring: bool,
    workers: BTreeMap<u32, Identity>,
    #[serde(default)]
    priority: i8,
    #[serde(default)]
    requested_at: f64,
    #[serde(default)]
    observed: Observed,
    /// Unknown for claims of gen-16 clients and for state they saved.
    #[serde(default)]
    purpose: Option<Purpose>,
    /// The owner before the last transfer: its resent transfer is answered again, anything else it asks
    /// is refused.
    #[serde(default)]
    previous_owner: Option<Identity>,
    /// The unit of the process that registered it, read once at its registration; never changed.
    party: P,
    /// Monotonically shrunk reservation after the owner called `host_memory_settle`, if any.
    #[serde(default)]
    settled_bytes: Option<u64>,
    /// Live-adjusted reservation applied while pending via `host_memory_resize`, if any.
    /// Kept separate from `bytes` so re-sent client acquisitions and handover checks still match
    /// the original declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resized_bytes: Option<u64>,
    /// Verified told GPU-place handle tying a `gpu_place` claim to `Class::Gpu`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gpu_place_handle: Option<String>,
    /// True while held by an orchestrator (or internal host task) solely for handoff to a child worker.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    handoff: bool,
    /// Wall-clock deadline by which a granted handoff claim must be transferred before withdrawal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    handoff_deadline: Option<f64>,
    /// Persistent `host_memory_mux` connection that registered this claim; cleared once transferred.
    #[serde(skip)]
    mux_id: Option<u64>,
}
impl<P> Claim<P> {
    /// Active reservation charged by admission: the settled cap once settled, else any live pending
    /// resize, otherwise the upfront declaration.
    fn effective_bytes(&self) -> u64 {
        self.settled_bytes
            .or(self.resized_bytes)
            .unwrap_or(self.bytes)
    }
    fn has_told_place(&self) -> bool {
        self.gpu_place_handle
            .as_deref()
            .is_some_and(|handle| !handle.trim().is_empty())
    }
    fn class(&self) -> Class {
        Class::of_claim(self.effective_bytes(), self.purpose, self.has_told_place())
    }
    /// The claim with `party` as its party.
    fn with<Q>(self, party: Q) -> Claim<Q> {
        Claim {
            id: self.id,
            owner: self.owner,
            bytes: self.bytes,
            label: self.label,
            order: self.order,
            granted: self.granted,
            baseline_anonymous: self.baseline_anonymous,
            failure: self.failure,
            retiring: self.retiring,
            workers: self.workers,
            priority: self.priority,
            requested_at: self.requested_at,
            observed: self.observed,
            purpose: self.purpose,
            previous_owner: self.previous_owner,
            party,
            settled_bytes: self.settled_bytes,
            resized_bytes: self.resized_bytes,
            gpu_place_handle: self.gpu_place_handle,
            handoff: self.handoff,
            handoff_deadline: self.handoff_deadline,
            mux_id: self.mux_id,
        }
    }
}
impl Claim<Option<String>> {
    /// The claim with its party: the saved one, or, for a claim saved without one, the unit of the first readable of
    /// its recorded processes, each read with its saved pid and birth: its owner, its workers by pid, its previous
    /// owner. A process proven gone is passed over; one that cannot be read refuses the restore; a claim none of
    /// whose processes is readable is `unit-unknown`, an ending claim the first tick drops.
    fn attributed(self, attribution: &Attribution) -> Result<Claim, String> {
        let party = match self.party.clone() {
            Some(saved) => saved,
            None => std::iter::once(&self.owner)
                .chain(self.workers.values())
                .chain(self.previous_owner.iter())
                .find_map(|identity| match attribution.party(identity.pid, identity.birth) {
                    Err(Unread::Gone) => None,
                    Ok(party) => Some(Ok(party)),
                    Err(Unread::Failed(error)) => Some(Err(format!(
                        "host memory claim {} saved without a party: process {} cannot be read: {error}",
                        self.id, identity.pid
                    ))),
                })
                .unwrap_or_else(|| Ok(party::UNIT_UNKNOWN.to_owned()))?,
        };
        Ok(self.with(party))
    }
}
impl Claim {
    /// Its request: its registration.
    fn request(&self) -> RequestId {
        RequestId::Claim(Registration { claim: self.id.clone(), order: self.order })
    }
    /// One tick's view of a granted claim: what admission charges it, and its processes' high-water marks.
    fn observe(&mut self, anonymous: u64, high_waters: &HighWaters) {
        self.observed
            .charged(anonymous.saturating_sub(self.baseline_anonymous));
        for &(pid, birth, bytes) in high_waters {
            self.observed.high_water(pid, birth, bytes);
        }
        self.observed.retire(high_waters);
    }
}
/// What admission saw of a granted claim at its ticks, and what its releasing process reported of itself.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Observed {
    /// The largest growth over the grant-time baseline that admission charged.
    peak: Option<u64>,
    /// Each observed process's largest resident set, while it is in the claim's tree.
    processes: Vec<HighWater>,
    /// The largest resident sets of the observed processes that have left the claim's tree, summed: a process's mark
    /// is final once it has left, so it is kept only in this sum.
    #[serde(default)]
    ended: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct HighWater {
    pid: u32,
    birth: u64,
    bytes: u64,
}
impl Observed {
    fn charged(&mut self, bytes: u64) {
        self.peak = Some(self.peak.unwrap_or(0).max(bytes));
    }
    fn high_water(&mut self, pid: u32, birth: u64, bytes: u64) {
        match self
            .processes
            .iter_mut()
            .find(|process| process.pid == pid && process.birth == birth)
        {
            Some(process) => process.bytes = process.bytes.max(bytes),
            None => self.processes.push(HighWater { pid, birth, bytes }),
        }
    }
    /// Folds the marks of the processes no longer in the claim's tree, `live` being its processes now, into `ended`.
    fn retire(&mut self, live: &HighWaters) {
        let ended = &mut self.ended;
        self.processes.retain(|process| {
            let stays = live.iter().any(|&(pid, birth, _)| (pid, birth) == (process.pid, process.birth));
            if !stays {
                *ended = ended.saturating_add(process.bytes);
            }
            stays
        });
    }
    fn report(&self, declared: u64, settled: Option<u64>) -> Value {
        super::contract::claim_report(super::contract::Claim {
            declared,
            settled,
            peak: self.peak,
            high_water: (!self.processes.is_empty() || self.ended > 0)
                .then(|| self.processes.iter().fold(self.ended, |sum, p| sum.saturating_add(p.bytes))),
        })
    }
}
/// RAM demand in party share order. A compiler party asks for the ready ordinary jobs its slot and group limits
/// allow; on equal holdings, short compilations go before long-held claims.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Turn {
    Compiler { order: (usize, usize), bytes: u64, priority: i8 },
    Claim(u64, String),
}
/// Granted claim owners and every ancestor of theirs in the sample, indexed once per pass so overlap checks avoid
/// scanning every claim per waiter.
struct GrantedOwners {
    owners: BTreeSet<u32>,
    ancestors: BTreeSet<u32>,
}
impl GrantedOwners {
    fn of(claims: &BTreeMap<String, Claim>, sample: &Snapshot) -> Self {
        let mut index = Self {
            owners: BTreeSet::new(),
            ancestors: BTreeSet::new(),
        };
        for claim in claims.values().filter(|c| c.granted && !c.handoff) {
            index.add(claim.owner.pid, sample);
        }
        index
    }
    fn add(&mut self, pid: u32, sample: &Snapshot) {
        self.owners.insert(pid);
        let mut cur = pid;
        while self.ancestors.insert(cur) {
            let Some(&(parent, _)) = sample.processes.get(&cur) else {
                break;
            };
            cur = parent;
        }
    }
    fn overlaps(&self, owner: u32, sample: &Snapshot) -> bool {
        if self.owners.is_empty() {
            return false;
        }
        if self.ancestors.contains(&owner) {
            return true;
        }
        let mut stack = [0u32; 32];
        stack[0] = owner;
        let mut depth = 1usize;
        let mut overflow: Option<BTreeSet<u32>> = None;
        let mut cur = owner;
        while let Some(&(parent, _)) = sample.processes.get(&cur) {
            if self.owners.contains(&parent) {
                return true;
            }
            let novel = match &mut overflow {
                Some(seen) => seen.insert(parent),
                None if depth < stack.len() => {
                    if stack[..depth].contains(&parent) {
                        false
                    } else {
                        stack[depth] = parent;
                        depth += 1;
                        true
                    }
                }
                None => {
                    let mut seen: BTreeSet<u32> = stack.into_iter().collect();
                    let novel = seen.insert(parent);
                    overflow = Some(seen);
                    novel
                }
            };
            if !novel {
                break;
            }
            cur = parent;
        }
        false
    }
}
#[derive(Clone, Default, Serialize, Deserialize)]
struct Claims<P = String> {
    boot: String,
    sequence: u64,
    claims: BTreeMap<String, Claim<P>>,
    /// The live protections (`super::protection`); generations before 25 neither save nor read them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    protections: BTreeMap<String, Protection>,
}
pub struct HostMemory {
    path: PathBuf,
    state: Claims,
    allocated: BTreeMap<String, u64>,
    /// Each granted claim's processes as last read exactly.
    readings: BTreeMap<String, Readings>,
    /// The processes, by pid and birth, of the last tick's sample: one not among them is first seen.
    seen: BTreeSet<(u32, u64)>,
    /// The shared anonymous memory (`RssAnon` less `Pss_Anon`) of the processes first seen since every granted claim
    /// was last read exactly.
    unaccounted: u64,
    /// Restore gave claims saved without a party their party, which activation saves before the engine serves.
    migrated: bool,
    watches: Watches,
    /// Memory the last tick left for claims, after every grant it made.
    admissible: Option<u64>,
    /// What this tick's `open` found admissible.
    opened: Option<Opened>,
    /// The work counted in this tick's projection.
    live: BTreeSet<Work>,
    /// What this tick's GPU pass decided for each pending GPU-place claim.
    gpu: BTreeMap<String, Gpu>,
    /// Newly settled events waiting to be pushed to active `host_memory_mux` connections.
    mux_events: Vec<MuxEvent>,
    precedence: Precedence,
    clock: Clock,
    store: Store,
}
/// What running compiles charge the budget as a tick opens: their unused caps, and the lending they hold beside the
/// overcommit budget the instance lends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Compiles {
    pub reserved: u64,
    pub lending: Lending,
}

/// What a tick's `open` found: the budget the aged head is judged by, and S, what would be admissible once the
/// service's own work that ends has ended.
#[derive(Clone, Copy, Debug, Default)]
pub struct Opened {
    pub left: Budget,
    pub serviceable: u64,
}
impl HostMemory {
    /// The saved claims, a claim saved without a party given one (`Claim::attributed`); it writes nothing.
    pub async fn restore(
        directory: &std::path::Path,
        boot: &str,
        clock: Clock,
        store: Store,
        attribution: &Attribution,
    ) -> Result<Self, String> {
        let path = directory.join("host-memory.json");
        let mut saved: Claims<Option<String>> = match crate::saved_file::read_async(&path).await {
            crate::saved_file::Optional::Present(bytes) => match serde_json::from_slice(&bytes) {
                Ok(saved) => saved,
                Err(_) if Self::of_an_earlier_boot(&path)? => Claims::default(),
                Err(error) => return Err(format!("{}: {error}", path.display())),
            },
            crate::saved_file::Optional::Absent => Claims::default(),
            crate::saved_file::Optional::Failed(error) => return Err(error),
        };
        if saved.boot != boot {
            saved = Claims {
                boot: boot.into(),
                ..Claims::default()
            };
        }
        let migrated = saved.claims.values().any(|claim| claim.party.is_none());
        let claims = saved
            .claims
            .into_iter()
            .map(|(id, claim)| Ok((id, claim.attributed(attribution)?)))
            .collect::<Result<_, String>>()?;
        let state = Claims {
            boot: saved.boot,
            sequence: saved.sequence,
            claims,
            protections: saved.protections,
        };
        Ok(Self {
            path,
            state,
            allocated: BTreeMap::new(),
            readings: BTreeMap::new(),
            seen: BTreeSet::new(),
            unaccounted: 0,
            migrated,
            watches: Watches::default(),
            admissible: None,
            opened: None,
            live: BTreeSet::new(),
            gpu: BTreeMap::new(),
            mux_events: Vec::new(),
            precedence: Precedence::default(),
            clock,
            store,
        })
    }
    /// Saves the parties restore migrated, under operation `claims` `migrate`, once: restore's last step, after the
    /// service holds authority and before it serves.
    pub async fn activated(&mut self) -> Result<(), String> {
        match std::mem::take(&mut self.migrated) {
            true => self.save(Operation::new("claims", "migrate")).await,
            false => Ok(()),
        }
    }
    /// Whether the file at `path` was last written before this boot: claims of an earlier boot are discarded, so a
    /// file a crash of the host left undecodable restores no claim.
    fn of_an_earlier_boot(path: &std::path::Path) -> Result<bool, String> {
        let modified = std::fs::metadata(path)
            .and_then(|metadata| metadata.modified())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let booted = crate::procs::booted_at().ok_or("the boot time in /proc/stat cannot be read")?;
        Ok(modified < std::time::UNIX_EPOCH + std::time::Duration::from_secs(booted))
    }
    /// The claims replaced in place, unsynced: they live for one boot (`Store::replace`).
    async fn save(&self, operation: Operation) -> Result<(), String> {
        self.store.replace(operation, &self.path, &serde_json::to_value(&self.state).map_err(|e| e.to_string())?).await
    }
    /// A request's change, applied and then saved; a copy of the claims before it is put back when the change was
    /// refused or not saved.
    async fn committed<T>(
        &mut self,
        subject: String,
        change: impl FnOnce(&mut Claims) -> Result<T, String>,
    ) -> Result<T, String> {
        let kept = self.state.clone();
        let saved = match change(&mut self.state) {
            Ok(answer) => self.save(Operation::new("claims", subject)).await.map(|()| answer),
            Err(refused) => Err(refused),
        };
        if saved.is_err() {
            self.state = kept;
        }
        saved
    }
    /// The claim `id`, when `requester`, by pid and birth, is its live owner.
    fn owned(&self, id: &str, requester: &Identity) -> Result<&Claim, String> {
        let claim = self
            .state
            .claims
            .get(id)
            .ok_or("unknown or released host memory claim")?;
        if claim.owner != *requester || !claim.owner.alive() {
            return Err(match &claim.previous_owner {
                Some(previous) if previous == requester => {
                    format!("host memory claim was transferred to {}", claim.owner.pid)
                }
                _ => "host memory claim belongs to a different process identity".into(),
            });
        }
        Ok(claim)
    }
    fn status(claim: &Claim) -> Value {
        let mut status = json!({"claim_id":claim.id,"state":if claim.failure.is_some() {"failed"} else if claim.granted {"granted"} else {"pending"},
            "error":claim.failure,"memory_bytes":claim.bytes,"effective_memory_bytes":claim.effective_bytes(),"settled_bytes":claim.settled_bytes,
            "owner_pid":claim.owner.pid,"label":claim.label,"priority":claim.priority,
            "purpose":claim.purpose,"worker_pids":claim.workers.keys().collect::<Vec<_>>()});
        if let Some(resized) = claim.resized_bytes {
            status["resized_bytes"] = json!(resized);
        }
        if let Some(handle) = &claim.gpu_place_handle {
            status["gpu_place_handle"] = json!(handle);
        }
        if claim.handoff {
            status["handoff"] = json!(true);
            status["handoff_deadline"] = json!(claim.handoff_deadline);
        }
        for (key, value) in claim
            .observed
            .report(claim.bytes, claim.settled_bytes.or(claim.resized_bytes))
            .as_object()
            .into_iter()
            .flatten()
        {
            status[key] = value.clone();
        }
        status
    }
    pub fn health(&self, sample: Option<&Snapshot>) -> Value {
        json!({"protocol":1,"granted":self.state.claims.values().filter(|c|c.granted).count(),
            "pending":self.state.claims.values().filter(|c|!c.granted && c.failure.is_none()).count(),
            "claimed_bytes":self.state.claims.values().filter(|c|c.granted).fold(0u64,|n,c|n.saturating_add(c.effective_bytes())),"parked_waits":self.watches.len(),
            "unallocated_bytes":sample.map(|s|self.reserved(s)),
            "admissible_bytes":self.admissible,
            "protections":self.state.protections.values().map(Protection::status).collect::<Vec<_>>(),
            "claims":self.state.claims.values().map(|claim| {
                let mut status = Self::status(claim);
                status["party"] = json!(claim.party);
                status["order"] = json!(claim.order);
                if !claim.granted && claim.failure.is_none() {
                    status["pending_seconds"] = json!((claim.requested_at > 0.0)
                        .then(|| self.clock.wall() - claim.requested_at));
                    status["waiting"] = json!(self.admissible.map(|left| self.waiting(claim, left)));
                }
                status
            }).collect::<Vec<_>>()})
    }
    /// Why a pending claim waits.
    fn waiting(&self, claim: &Claim, left: u64) -> String {
        let id = claim.request();
        let serviceable = self.opened.unwrap_or_default().serviceable;
        let class = claim.class();
        let aged = precedence::aged_for(class, claim.requested_at, self.clock.wall());
        let bytes = claim.effective_bytes();
        let gpu = self.gpu.get(&claim.id).map(|decision| match decision {
            Gpu::Head { .. } => format!("first GPU-place claim: {bytes} bytes reserved until the service's own work frees them"),
            Gpu::BehindGpuHead => "GPU-place claim: behind the GPU head".into(),
            Gpu::Granted | Gpu::EndedInVain { .. } | Gpu::GivingWay | Gpu::NotServiceable => {
                "GPU-place claim: memory held outside the service's work keeps it waiting; nothing reserved".into()
            }
        });
        if let Some(gpu) = gpu {
            return gpu;
        }
        match (self.precedence.head().filter(|head| head.id == id), class.waiting()) {
            (Some(head), _) => format!("aged head, party {}'s turn: {} bytes reserved", head.party, head.bytes),
            (None, _) if aged && bytes <= serviceable && !self.precedence.gives_way(&id) => {
                "aged: waits for its party's turn".into()
            }
            (None, Some(large)) => large.into(),
            (None, None) => format!(
                "waiting for RAM: needs {bytes} bytes, {left} bytes left for claims after headroom, granted claims' unused declarations and compilations"
            ),
        }
    }
    /// The claim a claim request names: of its ID and its registration order.
    fn registered(&self, id: &RequestId) -> Option<&Claim> {
        match id {
            RequestId::Claim(registration) => self.state.claims.get(&registration.claim).filter(|claim| claim.order == registration.order),
            RequestId::Compile { .. } => None,
        }
    }
    pub fn reserved(&self, _sample: &Snapshot) -> u64 {
        self.state
            .claims
            .values()
            .filter(|c| c.granted)
            .fold(0u64, |sum, claim| {
                let allocated = self
                    .allocated
                    .get(&claim.id)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(claim.baseline_anonymous);
                sum.saturating_add(claim.effective_bytes().saturating_sub(allocated))
            })
    }
    /// The claim's live owner and workers, and their descendants in the sample.
    fn tree(claim: &Claim, processes: &ProcessTree) -> BTreeSet<u32> {
        let owner = Some(&claim.owner).filter(|owner| owner.alive()).map(|owner| owner.pid);
        let workers = claim.workers.values().filter(|p| p.alive()).map(|p| p.pid);
        processes.descendants(owner.into_iter().chain(workers))
    }
    /// The anonymous memory of a claim's processes, with each one's high-water mark; none when a process cannot be
    /// read or its pid names a process of another birth, and the claim then gets no allocation credit.
    ///
    /// PSS counts fork-shared anonymous pages once, unlike summed RSS, but reading it walks a process's page tables.
    /// Every process is read exactly (`Pss_Anon`, then `RssAnon`) when `exact` or once `EXACT_EVERY` has passed since
    /// the last such reading, and a process not in `readings` (one that joined the tree) is read exactly alone;
    /// otherwise its `Pss_Anon` is its exact one moved by the `RssAnon` it gained or lost since, a counter read, and
    /// admission charges that less the counter's error bound (`counter_error`), so the counter's error never raises
    /// a charge.
    /// Without a fork, PSS moves with RSS (private faults and frees) or rises beside it (copy-on-write breaks, a
    /// sharer's exit or exec), so the estimate is never above it; what a fork takes from the other processes' PSS,
    /// inside the tree or out, is less than its child's shared anonymous memory, which `sharing_fork` counts.
    fn measure(tree: &BTreeSet<u32>, sample: Option<&Snapshot>, readings: &mut Readings, exact: bool, now: f64) -> Option<Measured> {
        let members = tree
            .iter()
            .map(|&pid| {
                sample
                    .and_then(|s| s.groups.get(&pid).map(|(_, birth)| *birth))
                    .or_else(|| crate::procs::started(pid))
                    .map(|birth| (pid, birth))
            })
            .collect::<Option<Vec<_>>>()?;
        let all = exact || now - readings.at >= EXACT_EVERY;
        let mut measured = Measured { anonymous: 0, charged: 0, high_waters: Vec::with_capacity(members.len()) };
        let mut fresh = BTreeMap::new();
        for &(pid, birth) in &members {
            let known = readings.processes.get(&(pid, birth)).copied().filter(|_| !all);
            let proportional = match known {
                Some(_) => 0,
                None => crate::procs::proportional_anonymous(pid)?,
            };
            let resident = crate::procs::resident(pid)?;
            if crate::procs::started(pid) != Some(birth) {
                return None;
            }
            let (anonymous, charged) = match known {
                Some(reading) => {
                    let estimate = reading.proportional.saturating_add(resident.anonymous).saturating_sub(reading.resident);
                    (estimate, estimate.saturating_sub(counter_error()))
                }
                None => {
                    fresh.insert((pid, birth), Reading { proportional, resident: resident.anonymous });
                    (proportional, proportional)
                }
            };
            measured.anonymous = measured.anonymous.saturating_add(anonymous);
            measured.charged = measured.charged.saturating_add(charged);
            measured.high_waters.push((pid, birth, resident.high_water));
        }
        match all {
            true => *readings = Readings { at: now, processes: fresh },
            false => readings.processes.extend(fresh),
        }
        Some(measured)
    }
    /// Whether the processes first seen since every granted claim was last read exactly now share `SHARING_FORK` of
    /// anonymous memory. A page `k` processes map loses each of them 1/k - 1/(k+1) of its share when a fork adds a
    /// mapper, 1/(k+1) for all of them together, and is k/(k+1) of the child's `RssAnon` less its `Pss_Anon`; so
    /// the forks behind the processes counted lowered every claim's processes' `Pss_Anon` by less than the count. A
    /// process that `exec`ed shares nothing, so only forks that kept their parent's memory count. Processes the
    /// service runs (its compiles, `exec`ed) are not read, nor are those that cannot be (gone, or another user's,
    /// which cannot share a page with this user's). The first sample shows nothing first seen: every claim is then
    /// read exactly anyway, having no readings.
    fn sharing_fork(&mut self, sample: &Snapshot) -> bool {
        let current: BTreeSet<(u32, u64)> = sample.groups.iter().map(|(&pid, &(_, birth))| (pid, birth)).collect();
        let service = std::process::id();
        if !self.seen.is_empty() {
            for &(pid, _) in current.difference(&self.seen) {
                if Self::descends(pid, service, |p| sample.processes.get(&p).map(|(parent, _)| *parent)) {
                    continue;
                }
                let proportional = crate::procs::proportional_anonymous(pid);
                if let (Some(proportional), Some(resident)) = (proportional, crate::procs::resident(pid)) {
                    self.unaccounted = self.unaccounted.saturating_add(resident.anonymous.saturating_sub(proportional));
                }
            }
        }
        self.seen = current;
        let forked = self.unaccounted >= SHARING_FORK;
        if forked {
            self.unaccounted = 0;
        }
        forked
    }
    fn descends(mut pid: u32, root: u32, parent: impl Fn(u32) -> Option<u32>) -> bool {
        let mut seen = BTreeSet::new();
        while seen.insert(pid) {
            if pid == root {
                return true;
            }
            let Some(next) = parent(pid) else {
                return false;
            };
            pid = next;
        }
        false
    }
    pub fn empty(&self) -> bool {
        self.state.claims.is_empty()
    }
    pub fn has_pending(&self) -> bool {
        self.state
            .claims
            .values()
            .any(|c| !c.granted && c.failure.is_none())
    }
    pub async fn request(
        &mut self,
        request: &Value,
        peer: &Peer,
        sample: Option<&Snapshot>,
        headroom: u64,
        attribution: &Attribution,
    ) -> Result<Value, String> {
        let requester = Identity::from(peer.process().map_err(unread_owner)?);
        match request["op"].as_str() {
            Some("host_memory_protect") => return self.protect(request, &requester, attribution).await,
            Some("host_memory_unprotect") => return self.unprotect(request, &requester).await,
            Some("host_memory_resize") => {
                return self.resize_pending(request, sample, headroom).await.map(|(answer, _)| answer);
            }
            _ => {}
        }
        let id = parse_claim_id(request)?;
        match request["op"].as_str().unwrap_or("") {
            "host_memory_acquire" | "host_memory_wait" | "host_memory_register" => {
                self.register_claim(request, &requester, sample, headroom, attribution, false, None)
                    .await
            }
            "host_memory_status" => Ok(Self::status(self.owned(id, &requester)?)),
            "host_memory_transfer" => self.transfer(id, &requester, Identity::named(&request["to"])?, sample).await,
            "host_memory_track" => {
                let claim = self.owned(id, &requester)?;
                if claim.handoff {
                    return Err("handoff host memory claim must be transferred before registering workers".into());
                }
                if !claim.granted {
                    return Err("host memory must be granted before registering workers".into());
                }
                let worker = request["worker_pid"]
                    .as_u64()
                    .and_then(|p| u32::try_from(p).ok())
                    .ok_or("invalid host memory worker")?;
                let identity = Identity::new(worker)?;
                if worker == requester.pid || !Self::descends(worker, requester.pid, crate::procs::parent) {
                    return Err(
                        "host memory worker must be a descendant of its authenticated owner".into(),
                    );
                }
                self.committed(format!("track {id}"), |state| {
                    state.claims.get_mut(id).unwrap().workers.insert(worker, identity);
                    Ok(())
                })
                .await?;
                Ok(Self::status(self.owned(id, &requester)?))
            }
            "host_memory_settle" => {
                let (tree, baseline, current_effective) = {
                    let claim = self.owned(id, &requester)?;
                    if claim.handoff {
                        return Err("handoff host memory claim must be transferred before settling its reservation".into());
                    }
                    if !claim.granted {
                        return Err("host memory must be granted before settling its reservation".into());
                    }
                    let tree = match sample {
                        Some(sample) => Self::tree(claim, &sample.process_tree()),
                        None => {
                            let mut direct = BTreeSet::new();
                            if claim.owner.alive() {
                                direct.insert(claim.owner.pid);
                            }
                            for worker in claim.workers.values() {
                                if worker.alive() {
                                    direct.insert(worker.pid);
                                }
                            }
                            direct
                        }
                    };
                    (tree, claim.baseline_anonymous, claim.effective_bytes())
                };
                let headroom_bytes = request["headroom_bytes"]
                    .as_u64()
                    .ok_or("invalid host memory headroom_bytes")?;
                let now = self.clock.monotonic();
                let mut readings = self.readings.remove(id).unwrap_or_default();
                let measured = Self::measure(&tree, sample, &mut readings, true, now);
                self.readings.insert(id.to_owned(), readings);
                let Some(measured) = measured else {
                    return Err("host memory usage cannot be measured to settle reservation".into());
                };
                let allocated = measured.charged.saturating_sub(baseline);
                let next = current_effective.min(allocated.saturating_add(headroom_bytes));
                self.allocated.insert(id.to_owned(), measured.charged);
                self.committed(format!("settle {id}"), |state| {
                    let claim = state.claims.get_mut(id).unwrap();
                    claim.observe(measured.anonymous, &measured.high_waters);
                    claim.settled_bytes = Some(next);
                    Ok(())
                })
                .await?;
                Ok(Self::status(self.owned(id, &requester)?))
            }
            "host_memory_abandon" => {
                if !self.state.claims.contains_key(id) {
                    return Ok(json!({"released":true}));
                }
                self.owned(id, &requester)?;
                self.committed(format!("abandon {id}"), |state| {
                    state.claims.get_mut(id).unwrap().retiring = true;
                    Ok(())
                })
                .await?;
                Ok(json!({"retiring":true}))
            }
            "host_memory_release" => {
                // Release is idempotent after an interrupted RPC response.
                if !self.state.claims.contains_key(id) {
                    return Ok(json!({"released":true}));
                }
                let claim = self.owned(id, &requester)?;
                if claim.workers.values().any(Identity::alive) {
                    return Err(
                        "join all registered workers before releasing their host memory claim"
                            .into(),
                    );
                }
                let mut claim = self
                    .committed(format!("release {id}"), |state| Ok(state.claims.remove(id).expect("owned claim")))
                    .await?;
                // The releasing owner's own final high-water mark, read after its last allocation.
                if let Some(bytes) = request["high_water_bytes"].as_u64() {
                    claim
                        .observed
                        .high_water(claim.owner.pid, claim.owner.birth, bytes);
                }
                self.watches
                    .resolve(id, Err("host memory claim was released".into()));
                let mut answer = claim
                    .observed
                    .report(claim.bytes, claim.settled_bytes.or(claim.resized_bytes));
                answer["released"] = json!(true);
                answer["claim_id"] = json!(claim.id);
                answer["settled_bytes"] = json!(claim.settled_bytes);
                if let Some(resized) = claim.resized_bytes {
                    answer["resized_bytes"] = json!(resized);
                }
                answer["effective_memory_bytes"] = json!(claim.effective_bytes());
                Ok(answer)
            }
            _ => Err("unknown host memory operation".into()),
        }
    }
    /// Shared registration implementation for normal claims, `handoff: true` claims, and `host_memory_mux`.
    #[allow(clippy::too_many_arguments)]
    async fn register_claim(
        &mut self,
        request: &Value,
        requester: &Identity,
        sample: Option<&Snapshot>,
        headroom: u64,
        attribution: &Attribution,
        force_handoff: bool,
        mux_id: Option<u64>,
    ) -> Result<Value, String> {
        let id = parse_claim_id(request)?;
        let bytes = request["memory_bytes"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or("host memory claim must be positive bytes")?;
        let label = request["label"]
            .as_str()
            .unwrap_or("")
            .chars()
            .take(200)
            .collect::<String>();
        let priority = party::priority(request)?;
        let purpose: Option<Purpose> = serde_json::from_value(request["purpose"].clone())
            .map_err(|_| "a host memory claim's purpose is gpu_place or host_only")?;
        let gpu_place_handle = parse_gpu_place_handle(&request["gpu_place_handle"])?;
        let handoff = force_handoff || request["handoff"].as_bool().unwrap_or(false);
        if let Some(claim) = self.state.claims.get(id) {
            self.owned(id, requester)?;
            if claim.bytes != bytes
                || claim.label != label
                || claim.priority != priority
                || claim.purpose != purpose
                || claim.gpu_place_handle != gpu_place_handle
                || claim.handoff != handoff
                || (mux_id.is_some() && claim.mux_id != mux_id)
            {
                return Err("conflicting host memory claim".into());
            }
            return Ok(Self::status(claim));
        }
        if !handoff
            && self
                .state
                .claims
                .values()
                .any(|c| !c.handoff && c.owner == *requester && c.owner.alive())
        {
            return Err("one aggregate host memory claim per process; release it before requesting another".into());
        }
        if sample
            .is_some_and(|s| s.capacity > 0 && bytes > s.capacity.saturating_sub(headroom))
        {
            return Err("host memory requirement exceeds host/cgroup capacity after required headroom".into());
        }
        let party = attribution.party(requester.pid, requester.birth).map_err(|unread| match unread {
            Unread::Gone => OWNER_GONE.to_owned(),
            Unread::Failed(error) => format!("host memory owner's cgroup cannot be read: {error}"),
        })?;
        let owner = requester.clone();
        let requested_at = self.clock.wall();
        self.committed(format!("register {id}"), |state| {
            state.sequence = state
                .sequence
                .checked_add(1)
                .ok_or("host memory sequence exhausted")?;
            let claim = Claim {
                id: id.into(),
                owner,
                bytes,
                label,
                priority,
                order: state.sequence,
                granted: false,
                baseline_anonymous: 0,
                failure: None,
                retiring: false,
                workers: BTreeMap::new(),
                requested_at,
                observed: Observed::default(),
                purpose,
                previous_owner: None,
                party,
                settled_bytes: None,
                resized_bytes: None,
                gpu_place_handle,
                handoff,
                handoff_deadline: None,
                mux_id,
            };
            let result = Self::status(&claim);
            state.claims.insert(id.into(), claim);
            Ok(result)
        })
        .await
    }
    /// Drains newly settled mux events produced by `open` / `serve` / `close`.
    pub fn drain_mux_events(&mut self) -> Vec<MuxEvent> {
        std::mem::take(&mut self.mux_events)
    }
    /// Persists the current claims catalogue immediately.
    pub async fn persist(&self, operation: Operation) -> Result<(), String> {
        self.save(operation).await
    }
    /// Registers a `handoff: true` claim owned by persistent `host_memory_mux` connection `mux_id`.
    #[allow(clippy::too_many_arguments)]
    pub async fn register_mux(
        &mut self,
        mux_id: u64,
        request: &Value,
        peer: &Peer,
        sample: Option<&Snapshot>,
        headroom: u64,
        attribution: &Attribution,
    ) -> Result<Value, String> {
        let requester = Identity::from(peer.process().map_err(unread_owner)?);
        self.register_claim(request, &requester, sample, headroom, attribution, true, Some(mux_id))
            .await
    }
    /// Cancels a pending or un-transferred handoff claim owned by `mux_id`.
    pub async fn cancel_mux(&mut self, mux_id: u64, id: &str, peer: &Peer) -> Result<(), String> {
        let requester = Identity::from(peer.process().map_err(unread_owner)?);
        let Some(claim) = self.state.claims.get(id) else {
            return Ok(());
        };
        if claim.mux_id != Some(mux_id) || (!claim.handoff && claim.granted) {
            return Err("host memory claim does not belong to this mux session or was already transferred".into());
        }
        self.owned(id, &requester)?;
        self.committed(format!("cancel mux {id}"), |state| {
            state.claims.remove(id);
            Ok(())
        })
        .await?;
        self.allocated.remove(id);
        self.readings.remove(id);
        self.watches
            .resolve(id, Err("host memory claim was cancelled".into()));
        Ok(())
    }
    /// Transfers a granted handoff claim belonging to `mux_id` to `(target_pid, target_birth)`.
    pub async fn transfer_mux(
        &mut self,
        mux_id: u64,
        id: &str,
        peer: &Peer,
        target_pid: u32,
        target_birth: u64,
        sample: Option<&Snapshot>,
    ) -> Result<Value, String> {
        let requester = Identity::from(peer.process().map_err(unread_owner)?);
        let to = Identity {
            pid: target_pid,
            birth: target_birth,
        };
        let claim = self
            .state
            .claims
            .get(id)
            .ok_or("unknown or released host memory claim")?;
        if claim.previous_owner.as_ref() == Some(&requester) && claim.owner == to {
            return Ok(Self::status(claim));
        }
        if claim.mux_id != Some(mux_id) {
            return Err("host memory claim does not belong to this mux session".into());
        }
        self.transfer(id, &requester, to, sample).await
    }
    /// Withdraws all claims (pending OR still `handoff == true`) belonging to `mux_id` when a mux socket closes.
    /// Already-transferred claims have `mux_id == None` and remain untouched.
    pub fn withdraw_mux(&mut self, mux_id: u64, _now: f64) -> Vec<String> {
        let ids: Vec<String> = self
            .state
            .claims
            .iter()
            .filter(|(_, claim)| claim.mux_id == Some(mux_id) && (!claim.granted || claim.handoff))
            .map(|(id, _)| id.clone())
            .collect();
        for id in &ids {
            self.state.claims.remove(id);
            self.allocated.remove(id);
            self.readings.remove(id);
            self.watches
                .resolve(id, Err("host memory mux session closed".into()));
        }
        ids
    }
    /// Registers an engine-internal `handoff: true` `HostOnly` claim for a ready `ExecutionClass::Host` job.
    #[allow(clippy::too_many_arguments)]
    pub async fn register_internal_host_task(
        &mut self,
        id: String,
        owner_pid: u32,
        owner_birth: u64,
        bytes: u64,
        label: String,
        party: String,
        priority: i8,
    ) -> Result<(), String> {
        let requested_at = self.clock.wall();
        let owner = Identity {
            pid: owner_pid,
            birth: owner_birth,
        };
        self.committed(format!("register host task {id}"), |state| {
            state.sequence = state
                .sequence
                .checked_add(1)
                .ok_or("host memory sequence exhausted")?;
            let claim = Claim {
                id: id.clone(),
                owner,
                bytes,
                label: label.chars().take(200).collect(),
                priority,
                order: state.sequence,
                granted: false,
                baseline_anonymous: 0,
                failure: None,
                retiring: false,
                workers: BTreeMap::new(),
                requested_at,
                observed: Observed::default(),
                purpose: Some(Purpose::HostOnly),
                previous_owner: None,
                party,
                settled_bytes: None,
                resized_bytes: None,
                gpu_place_handle: None,
                handoff: true,
                handoff_deadline: None,
                mux_id: None,
            };
            state.claims.insert(id, claim);
            Ok(())
        })
        .await
    }
    /// Inspects the current state of an engine-internal host-task claim.
    pub fn internal_claim_state(&self, id: &str) -> InternalClaimState {
        match self.state.claims.get(id) {
            None => InternalClaimState::Missing,
            Some(claim) if claim.failure.is_some() => {
                InternalClaimState::Failed(claim.failure.clone().unwrap_or_default())
            }
            Some(claim) if claim.granted => InternalClaimState::Granted {
                bytes: claim.effective_bytes(),
            },
            Some(_) => InternalClaimState::Pending,
        }
    }
    /// Attaches a freshly spawned `ExecutionClass::Host` child process as the owner of its granted internal claim.
    pub async fn attach_internal_owner(
        &mut self,
        id: &str,
        pid: u32,
        birth: u64,
        sample: Option<&Snapshot>,
    ) -> Result<(), String> {
        let to = Identity { pid, birth };
        let now = self.clock.monotonic();
        let tree = match sample {
            Some(s) => s.process_tree().descendants([pid]),
            None => BTreeSet::from([pid]),
        };
        let mut readings = Readings::default();
        let baseline = Self::measure(&tree, sample, &mut readings, true, now)
            .map_or(0, |measured| measured.anonymous);
        self.committed(format!("attach host task {id}"), |state| {
            let claim = state
                .claims
                .get_mut(id)
                .ok_or("internal host task claim missing")?;
            claim.previous_owner = Some(std::mem::replace(&mut claim.owner, to));
            claim.handoff = false;
            claim.handoff_deadline = None;
            claim.mux_id = None;
            claim.baseline_anonymous = baseline;
            Ok(())
        })
        .await?;
        self.allocated.insert(id.to_owned(), baseline);
        self.readings.insert(id.to_owned(), readings);
        Ok(())
    }
    /// Removes an engine-internal host-task claim (staged or completed), returning its observed report if present.
    pub async fn withdraw_internal(&mut self, id: &str) -> Result<Option<Value>, String> {
        if !self.state.claims.contains_key(id) {
            self.allocated.remove(id);
            self.readings.remove(id);
            return Ok(None);
        }
        let claim = self
            .committed(format!("withdraw host task {id}"), |state| {
                Ok(state.claims.remove(id))
            })
            .await?;
        self.allocated.remove(id);
        self.readings.remove(id);
        self.watches
            .resolve(id, Err("host task claim withdrawn".into()));
        Ok(claim.map(|c| {
            c.observed
                .report(c.bytes, c.settled_bytes.or(c.resized_bytes))
        }))
    }
    /// Synchronously removes staged un-spawned internal host-task claims (used during `drain`).
    pub fn withdraw_internal_sync(&mut self, ids: &[String]) -> bool {
        let mut removed = false;
        for id in ids {
            if self.state.claims.remove(id).is_some() {
                self.allocated.remove(id);
                self.readings.remove(id);
                self.watches
                    .resolve(id, Err("host task claim withdrawn".into()));
                removed = true;
            }
        }
        removed
    }
    /// Adjusts the pending effective reservation of matching waiting claims in place without cancelling
    /// them, preserving `bytes` (original declaration for client replay/handover compatibility), `order`,
    /// `requested_at`, `owner`, `party`, and `priority`. Returns `(response, should_tick)`.
    pub async fn resize_pending(
        &mut self,
        request: &Value,
        sample: Option<&Snapshot>,
        headroom: u64,
    ) -> Result<(Value, bool), String> {
        let memory_bytes = request["memory_bytes"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or("host_memory_resize requires positive memory_bytes")?;
        if sample.is_some_and(|s| s.capacity > 0 && memory_bytes > s.capacity.saturating_sub(headroom)) {
            return Err(
                "host memory requirement exceeds host/cgroup capacity after required headroom".into(),
            );
        }
        let opt_str = |key: &str| -> Result<Option<String>, String> {
            match &request[key] {
                Value::Null => Ok(None),
                Value::String(s) => Ok(Some(s.clone())),
                _ => Err(format!("host_memory_resize {key} must be a string")),
            }
        };
        let opt_bool = |key: &str, default: bool| -> Result<bool, String> {
            match &request[key] {
                Value::Null => Ok(default),
                Value::Bool(b) => Ok(*b),
                _ => Err(format!("host_memory_resize {key} must be a boolean")),
            }
        };
        let claim_id = opt_str("claim_id")?;
        if claim_id.as_deref() == Some("") {
            return Err("host_memory_resize claim_id must not be empty".into());
        }
        let claim_ids: Option<BTreeSet<String>> = match &request["claim_ids"] {
            Value::Null => None,
            Value::Array(items) => {
                let mut set = BTreeSet::new();
                for item in items {
                    let s = item
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or("host_memory_resize claim_ids must be non-empty strings")?;
                    set.insert(s.to_owned());
                }
                if set.is_empty() {
                    return Err("host_memory_resize claim_ids must not be empty".into());
                }
                Some(set)
            }
            _ => return Err("host_memory_resize claim_ids must be an array of strings".into()),
        };
        let label_prefix = opt_str("label_prefix")?;
        let label_contains = opt_str("label_contains")?;
        let party = opt_str("party")?;
        let all = opt_bool("all", false)?;
        let only_shrink = opt_bool("only_shrink", false)?;
        let dry_run = opt_bool("dry_run", false)?;
        let include_items = opt_bool("include_items", true)?;
        if claim_id.is_none()
            && claim_ids.is_none()
            && label_prefix.is_none()
            && label_contains.is_none()
            && party.is_none()
            && !all
        {
            return Err(
                "host_memory_resize requires at least one selector (claim_id, claim_ids, label_prefix, label_contains, party, or all=true)"
                    .into(),
            );
        }
        if let Some(exact) = claim_id.as_deref() {
            match self.state.claims.get(exact) {
                None => return Err("unknown or released host memory claim".into()),
                Some(c) if c.granted => {
                    return Err(
                        "host memory claim is already granted; use host_memory_settle to shrink a granted claim"
                            .into(),
                    );
                }
                Some(c) if c.failure.is_some() => {
                    return Err("host memory claim has already failed".into());
                }
                Some(_) => {}
            }
        }
        let matches = |claim: &Claim| -> bool {
            claim_id.as_deref().is_none_or(|id| claim.id == id)
                && claim_ids.as_ref().is_none_or(|ids| ids.contains(&claim.id))
                && label_prefix
                    .as_deref()
                    .is_none_or(|prefix| claim.label.starts_with(prefix))
                && label_contains
                    .as_deref()
                    .is_none_or(|substr| claim.label.contains(substr))
                && party.as_deref().is_none_or(|p| claim.party == p)
        };
        let mut skipped_granted = 0usize;
        let mut selected: Vec<(u64, String)> = Vec::new();
        for claim in self.state.claims.values() {
            if !matches(claim) {
                continue;
            }
            if claim.granted {
                skipped_granted += 1;
                continue;
            }
            if claim.failure.is_some() {
                continue;
            }
            selected.push((claim.order, claim.id.clone()));
        }
        selected.sort();
        let mut updates: Vec<(String, u64)> = Vec::new();
        let mut items: Vec<Value> = Vec::new();
        let mut before_total = 0u64;
        let mut after_total = 0u64;
        let mut resized = 0usize;
        let mut unchanged = 0usize;
        for (_, id) in &selected {
            let claim = &self.state.claims[id];
            let before = claim.effective_bytes();
            let after = if only_shrink && memory_bytes >= before {
                before
            } else {
                memory_bytes
            };
            let changed = after != before;
            before_total = before_total.saturating_add(before);
            after_total = after_total.saturating_add(after);
            if changed {
                resized += 1;
                updates.push((id.clone(), after));
            } else {
                unchanged += 1;
            }
            if include_items {
                items.push(json!({
                    "claim_id": claim.id,
                    "label": claim.label,
                    "party": claim.party,
                    "order": claim.order,
                    "declared_bytes": claim.bytes,
                    "before_bytes": before,
                    "after_bytes": after,
                    "changed": changed,
                }));
            }
        }
        if !dry_run && !updates.is_empty() {
            let count = updates.len();
            self.committed(format!("resize {count} pending claims"), |state| {
                for (id, after) in updates {
                    if let Some(claim) = state.claims.get_mut(&id) {
                        claim.resized_bytes = (after != claim.bytes).then_some(after);
                    }
                }
                Ok(())
            })
            .await?;
        }
        let mut answer = json!({
            "dry_run": dry_run,
            "matched": selected.len(),
            "resized": resized,
            "unchanged": unchanged,
            "skipped_granted": skipped_granted,
            "before_effective_bytes": before_total,
            "after_effective_bytes": after_total,
            "saved_bytes": before_total.saturating_sub(after_total),
            "ticked": false,
        });
        if include_items {
            answer["claims"] = Value::Array(items);
        }
        Ok((answer, !dry_run && resized > 0))
    }
    /// Adjusts a staged pending engine-internal `ExecutionClass::Host` claim in place.
    pub async fn resize_internal(&mut self, id: &str, new_bytes: u64) -> Result<bool, String> {
        let Some(claim) = self.state.claims.get(id) else {
            return Ok(false);
        };
        if claim.granted || claim.failure.is_some() || claim.effective_bytes() == new_bytes {
            return Ok(false);
        }
        self.committed(format!("resize internal host task {id}"), |state| {
            if let Some(claim) = state.claims.get_mut(id) {
                claim.resized_bytes = (new_bytes != claim.bytes).then_some(new_bytes);
            }
            Ok(())
        })
        .await?;
        Ok(true)
    }
    /// Returns the waiting reason for a staged pending internal claim, if known.
    pub fn claim_waiting_reason(&self, id: &str) -> Option<String> {
        let claim = self.state.claims.get(id)?;
        if claim.granted || claim.failure.is_some() {
            return None;
        }
        self.admissible.map(|left| self.waiting(claim, left))
    }
    /// Registers the requester for protection from the host running out of memory (`super::protection`): it
    /// reserves nothing and is answered at once. Re-registering the same id from its owner answers it again.
    async fn protect(&mut self, request: &Value, requester: &Identity, attribution: &Attribution) -> Result<Value, String> {
        let id = protection_id(request)?;
        let label: String = request["label"].as_str().unwrap_or("").chars().take(200).collect();
        if let Some(protection) = self.state.protections.get(id) {
            return match protection.owner_pid == requester.pid && protection.owner_birth == requester.birth {
                true => Ok(protection.status()),
                false => Err("host memory protection belongs to a different process identity".into()),
            };
        }
        let party = attribution.party(requester.pid, requester.birth).map_err(|unread| match unread {
            Unread::Gone => OWNER_GONE.to_owned(),
            Unread::Failed(error) => format!("host memory owner's cgroup cannot be read: {error}"),
        })?;
        let protection = Protection {
            id: id.into(),
            owner_pid: requester.pid,
            owner_birth: requester.birth,
            label,
            party,
            registered_at: self.clock.wall(),
        };
        let status = protection.status();
        self.committed(format!("protect {id}"), |state| {
            state.protections.insert(id.into(), protection);
            Ok(status)
        })
        .await
    }
    /// Ends the requester's protection `id`; idempotent once it is gone.
    async fn unprotect(&mut self, request: &Value, requester: &Identity) -> Result<Value, String> {
        let id = protection_id(request)?;
        let Some(protection) = self.state.protections.get(id) else {
            return Ok(json!({"protection_id": id, "protected": false}));
        };
        if protection.owner_pid != requester.pid || protection.owner_birth != requester.birth {
            return Err("host memory protection belongs to a different process identity".into());
        }
        self.committed(format!("unprotect {id}"), |state| {
            state.protections.remove(id);
            Ok(json!({"protection_id": id, "protected": false}))
        })
        .await
    }
    /// Whether a protection lives.
    pub fn protecting(&self) -> bool {
        !self.state.protections.is_empty()
    }
    /// Root PIDs (owner and registered workers) for each currently granted non-handoff host-memory claim.
    pub fn granted_claim_roots(&self) -> Vec<Vec<u32>> {
        self.state
            .claims
            .values()
            .filter(|claim| claim.granted && !claim.handoff)
            .map(|claim| {
                let mut roots = Vec::with_capacity(1 + claim.workers.len());
                roots.push(claim.owner.pid);
                roots.extend(claim.workers.keys().copied());
                roots
            })
            .collect()
    }
    /// The owner gives its claim to `to`, a live descendant that owns no claim. The transfer is durable before
    /// it is answered. A resent transfer from the previous owner naming the current one is answered again.
    async fn transfer(
        &mut self,
        id: &str,
        requester: &Identity,
        to: Identity,
        sample: Option<&Snapshot>,
    ) -> Result<Value, String> {
        let claim = self
            .state
            .claims
            .get(id)
            .ok_or("unknown or released host memory claim")?;
        if claim.previous_owner.as_ref() == Some(requester) && claim.owner == to {
            return Ok(Self::status(claim));
        }
        let was_handoff = claim.handoff;
        let granted = claim.granted;
        let deadline = claim.handoff_deadline;
        self.owned(id, requester)?;
        if was_handoff && !granted {
            return Err("handoff host memory claim must be granted before transfer".into());
        }
        if was_handoff && deadline.is_some_and(|d| self.clock.wall() >= d) {
            return Err("handoff claim expired before transfer".into());
        }
        if to.pid == requester.pid || !to.alive() || !Self::descends(to.pid, requester.pid, crate::procs::parent) {
            return Err(
                "a host memory claim is transferred only to a live descendant of its owner".into(),
            );
        }
        if self
            .state
            .claims
            .values()
            .any(|c| !c.handoff && c.owner.pid == to.pid && c.owner.alive())
        {
            return Err("the transfer's target already owns a host memory claim".into());
        }
        let mut baseline = None;
        let mut fresh_readings = None;
        if was_handoff {
            let now = self.clock.monotonic();
            let tree = match sample {
                Some(s) => s.process_tree().descendants([to.pid]),
                None => BTreeSet::from([to.pid]),
            };
            let mut readings = Readings::default();
            let measured = Self::measure(&tree, sample, &mut readings, true, now)
                .map_or(0, |m| m.anonymous);
            baseline = Some(measured);
            fresh_readings = Some(readings);
        }
        let status = self
            .committed(format!("transfer {id}"), |state| {
                let claim = state.claims.get_mut(id).expect("owned claim");
                claim.previous_owner = Some(std::mem::replace(&mut claim.owner, to));
                if claim.handoff {
                    claim.handoff = false;
                    claim.handoff_deadline = None;
                    claim.mux_id = None;
                    claim.baseline_anonymous = baseline.unwrap_or(0);
                }
                Ok(Self::status(claim))
            })
            .await?;
        if let (Some(baseline), Some(readings)) = (baseline, fresh_readings) {
            self.allocated.insert(id.to_owned(), baseline);
            self.readings.insert(id.to_owned(), readings);
        }
        Ok(status)
    }
    /// Registers the claim and answers once it is decided. Clients re-send
    /// host_memory_acquire until granted under a 30 s request deadline, so a
    /// pending answer is held at most ACQUIRE_HOLD instead of their polling.
    pub async fn wait(
        &mut self,
        request: &Value,
        peer: &Peer,
        sample: Option<&Snapshot>,
        headroom: u64,
        attribution: &Attribution,
        reply: Reply,
    ) {
        let answer = self.request(request, peer, sample, headroom, attribution).await;
        match answer
            .as_ref()
            .ok()
            .filter(|status| status["state"] == "pending")
            .and_then(|status| status["claim_id"].as_str())
        {
            Some(id) => {
                let deadline = (request["op"] == "host_memory_acquire")
                    .then(|| std::time::Instant::now() + ACQUIRE_HOLD);
                self.watches.park(id, reply, deadline)
            }
            None => {
                let _ = reply.send(answer);
            }
        }
    }
    /// The tick's first phase: ended claims retire, allocations are sampled, and the budget is computed once, signed. `fresh` is a reading of available memory taken now, beside the
    /// sample's; `charged` is what running compiles charge the budget; `compiles` are the running compiles the
    /// service's projection counts. Returns the budget the aged head is judged by and S, what the service's own work
    /// can free.
    #[allow(clippy::too_many_arguments)]
    pub async fn open(
        &mut self,
        sample: &Snapshot,
        fresh: u64,
        charged: Compiles,
        headroom: u64,
        compiles: Vec<Counted>,
        record: &mut Record,
    ) -> Result<Opened, String> {
        let mut changed = false;
        let mut ended: Vec<(String, &'static str)> = Vec::new();
        let mut ended_mux: Vec<(u64, String, &'static str)> = Vec::new();
        let protections = self.state.protections.len();
        self.state.protections.retain(|_, protection| protection.alive());
        changed |= self.state.protections.len() != protections;
        let wall = self.clock.wall();
        self.state.claims.retain(|id, claim| {
            let expired = claim.granted
                && claim.handoff
                && claim.handoff_deadline.is_some_and(|deadline| wall >= deadline);
            if expired {
                if let Some(mux_id) = claim.mux_id {
                    ended_mux.push((mux_id, id.clone(), "handoff claim expired before transfer"));
                }
                ended.push((id.clone(), "handoff claim expired before transfer"));
                changed = true;
                return false;
            }
            let keep = (claim.owner.alive() && !claim.retiring)
                || (claim.granted && claim.workers.values().any(Identity::alive));
            if !keep {
                if let Some(mux_id) = claim.mux_id {
                    ended_mux.push((mux_id, id.clone(), "host memory claim ended before admission"));
                }
                ended.push((id.clone(), "host memory claim ended before admission"));
            }
            changed |= !keep;
            keep
        });
        // Only granted non-handoff claims are measured: a pending claim's figure is read once, as its grant's baseline,
        // and a granted handoff claim reserves its full declaration without measuring its orchestrator's RSS.
        let processes = sample.process_tree();
        let trees: BTreeMap<String, BTreeSet<u32>> = self
            .state
            .claims
            .iter()
            .filter(|(_, claim)| claim.granted && !claim.handoff)
            .map(|(id, claim)| (id.clone(), Self::tree(claim, &processes)))
            .collect();
        let forked = self.sharing_fork(sample);
        let now = self.clock.monotonic();
        self.readings.retain(|id, _| trees.contains_key(id));
        self.allocated = BTreeMap::new();
        for (id, tree) in &trees {
            let readings = self.readings.entry(id.clone()).or_default();
            let charged = match Self::measure(tree, Some(sample), readings, forked, now) {
                Some(measured) => {
                    self.state.claims.get_mut(id).expect("a granted claim").observe(measured.anonymous, &measured.high_waters);
                    measured.charged
                }
                None => 0,
            };
            self.allocated.insert(id.clone(), charged);
        }
        record.available = fresh.min(sample.available);
        record.compiler_reserved = charged.reserved;
        record.minimum_ram = headroom;
        record.claims_unused = self.reserved(sample);
        record.overcommit = charged.lending.lent;
        record.lending = charged.lending.held;
        record.own_work = compiles;
        record.own_work.extend(self.state.claims.values().filter(|c| c.granted && c.purpose == Some(Purpose::HostOnly)).map(
            |claim| Counted::Claim {
                grant: Registration {
                    claim: claim.id.clone(),
                    order: claim.order,
                },
                bytes: claim.effective_bytes(),
            },
        ));
        self.live = record.live();
        self.precedence.settle(&self.live);
        let own = record.own();
        let mut decided = Vec::new();
        let left = self.gpu_pass(sample, headroom, own, record, &mut decided);
        let opened = Opened {
            left,
            serviceable: decision::serviceable(left, own),
        };
        record.left = opened.left;
        record.serviceable = opened.serviceable;
        self.opened = Some(opened);
        self.settle(Operation::new("claims", "open"), changed || !decided.is_empty(), ended, ended_mux, decided).await?;
        Ok(opened)
    }
    /// The GPU pass, before every other admission: pending GPU-place claims in request order, each granted if it
    /// fits the budget at its turn. The first that does not fit but whose bytes the service's own work can free
    /// (at most that budget plus `own`), and that is not giving way, is the GPU head: its bytes are reserved,
    /// and later claims are granted only from what is left after them. Returns what the pass leaves.
    fn gpu_pass(
        &mut self,
        sample: &Snapshot,
        headroom: u64,
        own: u64,
        record: &mut Record,
        decided: &mut Vec<String>,
    ) -> Budget {
        let mut pending: Vec<(At, u64, String)> = self
            .state
            .claims
            .values()
            .filter(|c| !c.granted && c.failure.is_none() && c.class() == Class::Gpu)
            .map(|c| (At(c.requested_at), c.order, c.id.clone()))
            .collect();
        pending.sort();
        let mut budget = record.budget();
        let mut head = false;
        self.gpu = BTreeMap::new();
        if !pending.is_empty() {
            let mut granted = GrantedOwners::of(&self.state.claims, sample);
            let mut processes = None;
            for (_, _, id) in pending {
                if let Some(refusal) = self.refusal(&id, sample, headroom, &granted) {
                    self.state.claims.get_mut(&id).unwrap().failure = Some(refusal.into());
                    decided.push(id);
                    continue;
                }
                let bytes = self.state.claims[&id].effective_bytes();
                let request = self.state.claims[&id].request();
                let decision = self.precedence.gpu_turn(&request, bytes, budget, own, head, &self.live);
                record.gpu.push(GpuTurn {
                    claim: id.clone(),
                    order: self.state.claims[&id].order,
                    bytes,
                    budget,
                    decision: decision.clone(),
                });
                match &decision {
                    Gpu::Granted => {
                        budget = budget.less(bytes);
                        let owner = self.state.claims[&id].owner.pid;
                        let handoff = self.state.claims[&id].handoff;
                        self.grant(&id, sample, &mut processes);
                        if !handoff {
                            granted.add(owner, sample);
                        }
                        decided.push(id.clone());
                    }
                    Gpu::Head { .. } => {
                        budget = budget.less(bytes);
                        record.gpu_reserved = bytes;
                        head = true;
                    }
                    Gpu::EndedInVain { .. } | Gpu::GivingWay | Gpu::BehindGpuHead | Gpu::NotServiceable => {}
                }
                self.gpu.insert(id, decision);
            }
        }
        if !head {
            self.precedence.no_gpu();
        }
        budget
    }
    /// The aged head of an earlier tick, if any.
    pub fn head(&self) -> Option<&Head> {
        self.precedence.head()
    }
    pub fn gives_way(&self, id: &RequestId) -> bool {
        self.precedence.gives_way(id)
    }
    /// The requests giving way after their head ended in vain.
    pub fn giving_way(&self) -> impl Iterator<Item = &RequestId> {
        self.precedence.giving_way()
    }
    /// A compile ran ahead into the aged head's bytes: the head waits for it too.
    pub fn ran_ahead(&mut self, work: Work) {
        self.precedence.ran_ahead(work)
    }
    /// Asks precedence for the aged head among the engine's compile candidates and the claims that are
    /// candidates: pending, aged for their class, at most S and not giving way. `compile` is how a compile head of an
    /// earlier tick stands, as the engine reports it; a compile head it does not report is no longer pending.
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &mut self,
        sample: &Snapshot,
        headroom: u64,
        compiles: Vec<Candidate>,
        compile: Option<Standing>,
        draining: bool,
        now: f64,
        record: &mut Record,
    ) {
        let opened = self.opened.unwrap_or_default();
        let mut candidates = compiles;
        let granted = GrantedOwners::of(&self.state.claims, sample);
        candidates.extend(self.state.claims.values().filter_map(|claim| {
            let class = claim.class();
            let bytes = claim.effective_bytes();
            if claim.granted
                || claim.failure.is_some()
                || class == Class::Gpu
                || bytes > opened.serviceable
                || !precedence::aged_for(class, claim.requested_at, now)
            {
                return None;
            }
            let id = claim.request();
            if self.precedence.gives_way(&id) || self.refusal(&claim.id, sample, headroom, &granted).is_some() {
                return None;
            }
            Some(Candidate {
                id,
                party: claim.party.clone(),
                eligible_at: At(claim.requested_at),
                catalogue: Catalogue::Claim { order: claim.order },
                bytes,
                lacks: Lacks::Nothing,
            })
        }));
        let standing = self.precedence.head().map(|head| match &head.id {
            RequestId::Claim(_) => Standing::of(
                self.registered(&head.id).is_some_and(|claim| self.waits(claim, u64::MAX, sample, headroom, &granted)),
                self.registered(&head.id).map_or(head.bytes, Claim::effective_bytes),
                Lacks::Nothing,
            ),
            RequestId::Compile { .. } => compile.clone().unwrap_or(Standing::Ended {
                bytes: head.bytes,
                capacity: None,
            }),
        });
        let figures = Figures {
            left: opened.left,
            serviceable: opened.serviceable,
            live: &self.live,
            draining,
        };
        record.draining = draining;
        record.aged = self.precedence.choose(figures, candidates, standing);
    }
    /// Whether a claim is pending, non-GPU, at most `serviceable` and would not be refused: what a claim head's
    /// standing requires.
    fn waits(&self, claim: &Claim, serviceable: u64, sample: &Snapshot, headroom: u64, granted: &GrantedOwners) -> bool {
        !claim.granted
            && claim.failure.is_none()
            && claim.class() != Class::Gpu
            && claim.effective_bytes() <= serviceable
            && self.refusal(&claim.id, sample, headroom, granted).is_none()
    }
    /// The tick's serving phase: a fitting claim head is granted at once, any other head reserves its bytes, and
    /// ordinary claims and compiler turns are served by party share from what is left. Returns the budget for
    /// the launches that follow: the turns' bytes go back to them.
    pub async fn serve(
        &mut self,
        sample: &Snapshot,
        headroom: u64,
        turns: Shares<Turn>,
        compile_slots: usize,
        record: &mut Record,
    ) -> Result<Budget, String> {
        let mut budget = self.opened.unwrap_or_default().left;
        let mut decided = Vec::new();
        let mut changed = false;
        let mut processes = None;
        let head = self.precedence.head().map(|head| (head.id.clone(), head.bytes, head.fits));
        match head {
            Some((RequestId::Claim(Registration { claim, order }), bytes, true)) => {
                record.admitted.push(Entry::Granted {
                    phase: Persisting::Serve,
                    claim: claim.clone(),
                    order,
                    party: self.state.claims[&claim].party.clone(),
                    class: Class::of(bytes, None),
                    bytes,
                    budget,
                    head: true,
                });
                budget = budget.less(bytes);
                self.grant(&claim, sample, &mut processes);
                self.precedence.served();
                changed = true;
                decided.push(claim);
            }
            Some((request, bytes, _)) => {
                record.admitted.push(Entry::Reserved { request, bytes, budget });
                budget = budget.less(bytes);
                record.aged_reserved = bytes;
            }
            None => {}
        }
        let mut shares = turns;
        self.wait_by_share(&mut shares, Class::Ordinary);
        let (served, kept) = self.share_pass(
            sample,
            headroom,
            shares,
            compile_slots,
            &mut budget,
            Persisting::Serve,
            &mut processes,
            record,
            &mut decided,
        );
        record.admitted.push(Entry::Returned { bytes: kept, budget });
        budget = budget.plus(kept);
        self.settle(Operation::new("claims", "serve"), changed || served, Vec::new(), Vec::new(), decided).await?;
        Ok(budget)
    }
    /// After the tick's ordinary launches, claims of the class `phase` admits still pending are offered what is
    /// left, by party share: ordinary claims what the ordinary launches left (`Persisting::Close`), large claims what
    /// every smaller request left (`Persisting::LargeClose`). `held` is each party's holding of running compiles.
    /// Returns what the pass leaves.
    pub async fn close(
        &mut self,
        sample: &Snapshot,
        headroom: u64,
        held: BTreeMap<String, u128>,
        phase: Persisting,
        mut budget: Budget,
        record: &mut Record,
    ) -> Result<Budget, String> {
        let mut shares = Shares::new(held);
        let mut decided = Vec::new();
        let mut processes = None;
        self.wait_by_share(&mut shares, Phase::from(phase).class());
        let (changed, _) = self.share_pass(
            sample,
            headroom,
            shares,
            0,
            &mut budget,
            phase,
            &mut processes,
            record,
            &mut decided,
        );
        self.admissible = Some(budget.floor());
        let operation = Operation::new("claims", format!("{phase:?}"));
        self.settle(operation, changed, Vec::new(), Vec::new(), decided).await?;
        Ok(budget)
    }
    /// Granted claims count towards their party's holding; pending claims of `class` other than the aged head
    /// wait for their turn.
    fn wait_by_share(&self, shares: &mut Shares<Turn>, class: Class) {
        let head = self.precedence.head().map(|head| &head.id);
        for claim in self.state.claims.values() {
            let party = &claim.party;
            let is_head = head == Some(&claim.request());
            match (claim.granted, &claim.failure) {
                (true, _) => shares.grant(party, fairness::charge(claim.effective_bytes(), claim.priority)),
                (false, None) if claim.class() == class && !is_head => {
                    shares.wait(party, Turn::Claim(claim.order, claim.id.clone()))
                }
                (false, _) => {}
            }
        }
    }
    /// Why a pending claim is refused: its process tree overlaps a granted claim's, or it exceeds the capacity.
    fn refusal(&self, id: &str, sample: &Snapshot, headroom: u64, granted: &GrantedOwners) -> Option<&'static str> {
        let claim = &self.state.claims[id];
        let overlaps = !claim.handoff && granted.overlaps(claim.owner.pid, sample);
        match (
            overlaps,
            claim.effective_bytes() > sample.capacity.saturating_sub(headroom) && sample.capacity > 0,
        ) {
            (true, _) => Some("overlapping process-tree host memory claims are forbidden; declare one aggregate claim"),
            (false, true) => Some("host memory requirement exceeds host/cgroup capacity after required headroom"),
            (false, false) => None,
        }
    }
    /// Grants the pending claim `id`, its processes read exactly as the baseline its growth is charged from.
    /// A `handoff: true` claim reserves its full declaration without measuring its orchestrator's RSS and sets
    /// its transfer deadline.
    fn grant<'a>(&mut self, id: &str, sample: &'a Snapshot, processes: &mut Option<ProcessTree<'a>>) {
        let now = self.clock.monotonic();
        let wall = self.clock.wall();
        let claim = self.state.claims.get_mut(id).expect("a pending claim");
        claim.granted = true;
        if claim.handoff {
            claim.baseline_anonymous = 0;
            claim.handoff_deadline = Some(wall + HANDOFF_TTL_SECS);
            self.allocated.remove(id);
            self.readings.remove(id);
            return;
        }
        let tree = processes.get_or_insert_with(|| sample.process_tree());
        let mut readings = Readings::default();
        let baseline = Self::measure(&Self::tree(claim, tree), Some(sample), &mut readings, true, now)
            .map_or(0, |measured| measured.anonymous);
        claim.baseline_anonymous = baseline;
        self.allocated.insert(id.to_owned(), baseline);
        self.readings.insert(id.to_owned(), readings);
    }
    /// Serves the turns in party share order from `budget`. Returns whether any claim was decided, and the
    /// bytes the compiler turns kept.
    #[allow(clippy::too_many_arguments)]
    fn share_pass<'a>(
        &mut self,
        sample: &'a Snapshot,
        headroom: u64,
        mut shares: Shares<Turn>,
        mut compile_slots: usize,
        budget: &mut Budget,
        phase: Persisting,
        processes: &mut Option<ProcessTree<'a>>,
        record: &mut Record,
        decided: &mut Vec<String>,
    ) -> (bool, u64) {
        let mut changed = false;
        let mut kept = 0u64;
        let mut granted = GrantedOwners::of(&self.state.claims, sample);
        while let Some((party, turn)) = shares.next() {
            let id = match turn {
                // Compiler admission follows this phase and finds the RAM its
                // turn kept from claims.
                Turn::Compiler { bytes, priority, .. } => {
                    if compile_slots > 0 && budget.fits(bytes) {
                        record.admitted.push(Entry::Turn { party: party.clone(), bytes, budget: *budget });
                        *budget = budget.less(bytes);
                        kept += bytes;
                        compile_slots -= 1;
                        shares.grant(&party, fairness::charge(bytes, priority));
                    }
                    continue;
                }
                Turn::Claim(_, id) => id,
            };
            if let Some(refusal) = self.refusal(&id, sample, headroom, &granted) {
                self.state.claims.get_mut(&id).unwrap().failure = Some(refusal.into());
                changed = true;
                decided.push(id);
                continue;
            }
            let claim = &self.state.claims[&id];
            let bytes = claim.effective_bytes();
            if !budget.fits(bytes) {
                // A large claim next in turn must not block smaller claims
                // that can fit in the currently available RAM.  Keep the
                // pending claim ordered for a later tick, while continuing the
                // scan so admission makes progress without overcommitting RAM.
                continue;
            }
            let (priority, owner, handoff) = (claim.priority, claim.owner.pid, claim.handoff);
            record.admitted.push(Entry::Granted {
                phase,
                claim: id.clone(),
                order: claim.order,
                party: party.clone(),
                class: Class::of(bytes, None),
                bytes,
                budget: *budget,
                head: false,
            });
            *budget = budget.less(bytes);
            self.grant(&id, sample, processes);
            if !handoff {
                granted.add(owner, sample);
            }
            shares.grant(&party, fairness::charge(bytes, priority));
            changed = true;
            decided.push(id);
        }
        (changed, kept)
    }
    /// Every pending claim's decision.
    pub fn decisions(&self) -> BTreeMap<Subject, Decisions> {
        let serviceable = self.opened.unwrap_or_default().serviceable;
        let head = self.precedence.head();
        self.state
            .claims
            .values()
            .filter(|claim| !claim.granted && claim.failure.is_none())
            .map(|claim| {
                let id = claim.request();
                let decision = match (head.filter(|head| head.id == id), self.gpu.get(&claim.id)) {
                    (Some(head), _) => Decision::head(head.fits),
                    (None, Some(gpu)) => Decision::gpu(gpu),
                    (None, None) => Decision::waiting(
                        claim.class(),
                        claim.effective_bytes(),
                        serviceable,
                        self.precedence.gives_way(&id),
                    ),
                };
                (Subject::from(&id), Decisions::One(decision))
            })
            .collect()
    }
    /// The aged head and the turn, as health shows them.
    pub fn heads(&self) -> Value {
        let aged = self.precedence.head().map(|head| {
            json!({"request":head.id,"party":head.party,"bytes":head.bytes,"fits":head.fits,"reserves":true})
        });
        let gpu = self.precedence.gpu_head().and_then(|id| {
            let claim = self.registered(id)?;
            Some(json!({"request":id,"party":claim.party,"bytes":claim.effective_bytes(),"reserves":true}))
        });
        json!({"gpu":gpu,"aged":aged,"turn":self.precedence.turn()})
    }
    /// Decisions become durable, then their waiters learn them.
    async fn settle(
        &mut self,
        operation: Operation,
        changed: bool,
        ended: Vec<(String, &'static str)>,
        ended_mux: Vec<(u64, String, &'static str)>,
        decided: Vec<String>,
    ) -> Result<(), String> {
        if changed {
            self.save(operation).await?;
        }
        // Waiters learn an outcome only once it is durable.
        for (id, reason) in ended {
            self.watches.resolve(&id, Err(reason.into()));
        }
        for (mux_id, id, reason) in ended_mux {
            self.mux_events.push(MuxEvent {
                mux_id,
                payload: json!({"event": "failed", "claim_id": id, "error": reason}),
            });
        }
        for id in decided {
            let claim = &self.state.claims[&id];
            let status = Self::status(claim);
            self.watches.resolve(&id, Ok(status));
            if let Some(mux_id) = claim.mux_id {
                let payload = if claim.granted {
                    json!({
                        "event": "granted",
                        "claim_id": claim.id,
                        "handoff_deadline": claim.handoff_deadline,
                    })
                } else if let Some(error) = &claim.failure {
                    json!({
                        "event": "failed",
                        "claim_id": claim.id,
                        "error": error,
                    })
                } else {
                    continue;
                };
                self.mux_events.push(MuxEvent { mux_id, payload });
            }
        }
        self.answer_expired(std::time::Instant::now());
        self.watches.prune();
        Ok(())
    }
    /// Moves a claim's request `seconds` into the past.
    #[cfg(test)]
    pub fn backdate(&mut self, id: &str, seconds: f64) {
        self.state.claims.get_mut(id).unwrap().requested_at -= seconds;
    }
    /// A held acquisition is answered with its still-pending state.
    fn answer_expired(&mut self, now: std::time::Instant) {
        for (id, reply) in self.watches.expire(now) {
            let status = self.state.claims.get(&id).map(Self::status);
            let _ =
                reply.send(status.ok_or_else(|| "host memory claim ended before admission".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decision::Journal, party::Units, store};
    use crate::process_identity::Instance;
    use super::*;
    /// The unit this process and every `Owner` are in, unless a test places one elsewhere.
    const SHARED: &str = "/user.slice/test.slice/host-memory-tests.scope";
    /// Where the tests' processes are, by pid and birth; this process is in `SHARED`.
    fn units() -> &'static Units {
        static UNITS: std::sync::OnceLock<Units> = std::sync::OnceLock::new();
        UNITS.get_or_init(|| {
            let units = Units::default();
            let own = std::process::id();
            units.place(own, crate::procs::started(own).unwrap(), SHARED);
            units
        })
    }
    fn attribution() -> Attribution {
        Attribution::reading(units().reader())
    }
    struct Owner(std::process::Child);
    impl Owner {
        /// A `sleep` in `SHARED`.
        fn new() -> Self {
            let owner = Self(std::process::Command::new("sleep").arg("60").spawn().unwrap());
            owner.place(SHARED);
            owner
        }
        fn birth(&self) -> u64 {
            crate::procs::started(self.pid()).unwrap()
        }
        /// It is in the cgroup `path` from now on.
        fn place(&self, path: &str) {
            units().place(self.pid(), self.birth(), path);
        }
        fn pid(&self) -> u32 {
            self.0.id()
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    /// A state directory of its own: tests running at once in one process never share one.
    fn directory() -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "host-memory-{}-{}-{}",
            std::process::id(),
            crate::protocol::now_unix().to_bits(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }
    fn sample(owners: &[u32]) -> Snapshot {
        Snapshot {
            available: 1000,
            capacity: 1000,
            processes: owners
                .iter()
                .map(|p| (*p, (std::process::id(), 0)))
                .collect(),
            ..Snapshot::default()
        }
    }
    /// One admission tick with no compile candidates, every phase in order; each compiler turn's job launches,
    /// as the engine's launches would. `journal` writes its record as the engine's does, and every record so far
    /// must replay.
    #[allow(clippy::too_many_arguments)]
    async fn tick(
        m: &mut HostMemory,
        journal: &mut Journal,
        s: &Snapshot,
        compiler_reserved: u64,
        headroom: u64,
        turns: Shares<Turn>,
    ) -> Result<(), String> {
        let now = crate::protocol::now_unix();
        let mut record = journal.begin(now);
        let charged = Compiles { reserved: compiler_reserved, lending: Lending::default() };
        m.open(s, u64::MAX, charged, headroom, Vec::new(), &mut record).await?;
        m.choose(s, headroom, Vec::new(), None, false, now, &mut record);
        let mut budget = m.serve(s, headroom, turns, usize::MAX, &mut record).await?;
        record.persisted(Persisting::Serve, 0.0, budget);
        let kept: Vec<(String, u64)> = record
            .admitted
            .iter()
            .filter_map(|entry| match entry {
                Entry::Turn { party, bytes, .. } => Some((party.clone(), *bytes)),
                _ => None,
            })
            .collect();
        for (party, bytes) in kept {
            record.admitted.push(Entry::Launched {
                phase: decision::Launching::Launch,
                group: party.clone(),
                job: party,
                class: Class::of(bytes, None),
                bytes,
                expected: bytes,
                lent: 0,
                budget,
                reserved: 0,
                head: false,
                ahead: None,
                admitted_at: 0.0,
                declared: Some(60),
                settled_at: 0.0,
                running: true,
            });
            record.slots += 1;
            budget = budget.less(bytes);
        }
        record.left_after_launch = budget.floor();
        let budget = m.close(s, headroom, BTreeMap::new(), Persisting::Close, budget, &mut record).await?;
        record.persisted(Persisting::Close, 0.0, budget);
        let left = m.close(s, headroom, BTreeMap::new(), Persisting::LargeClose, budget, &mut record).await?;
        record.persisted(Persisting::LargeClose, 0.0, left);
        journal.finish(record, m.decisions());
        decision::replays(journal)
    }
    /// A request and its sender's descriptor, as a connection posts them.
    type Asked = (Value, Peer);
    fn acquire(pid: u32, id: &str, bytes: u64) -> Asked {
        (json!({"op":"host_memory_acquire","claim_id":id,"memory_bytes":bytes,"label":"fixture batch"}), Peer::opened(pid))
    }
    fn operation(pid: u32, id: &str, op: &str) -> Asked {
        (json!({"op":op,"claim_id":id}), Peer::opened(pid))
    }
    impl HostMemory {
        /// `request` of a request with its sender.
        async fn asked(&mut self, (request, peer): &Asked, sample: Option<&Snapshot>, headroom: u64) -> Result<Value, String> {
            self.request(request, peer, sample, headroom, &attribution()).await
        }
        /// `wait` of a request with its sender.
        async fn waited(&mut self, (request, peer): &Asked, sample: Option<&Snapshot>, headroom: u64, reply: Reply) {
            self.wait(request, peer, sample, headroom, &attribution(), reply).await
        }
    }
    #[tokio::test]
    async fn aggregate_claims_are_atomic_and_never_consume_cpu_slots() {
        let a = Owner::new();
        let b = Owner::new();
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let s = sample(&[a.pid(), b.pid()]);
        m.asked(&acquire(a.pid(), "a", 600), Some(&s), 100)
            .await
            .unwrap();
        m.asked(&acquire(b.pid(), "b", 400), Some(&s), 100)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 400, 100, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(
            !m.state.claims["a"].granted,
            "compiler RAM reservations count, even with no CPU admission"
        );
        assert!(m.state.claims["b"].granted);
        assert!(
            s.cores.is_empty() && s.idle == 0,
            "RAM claims do not require compiler cores"
        );
        m.asked(
            &operation(b.pid(), "b", "host_memory_release"),
            Some(&s),
            100,
        )
        .await
        .unwrap();
        tick(&mut m, &mut journal, &s, 0, 100, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.state.claims["a"].granted);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn a_waiting_claim_is_answered_when_admission_decides_it() {
        let a = Owner::new();
        let b = Owner::new();
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let s = sample(&[a.pid(), b.pid()]);
        let wait = |pid, id, bytes| {
            let mut request = acquire(pid, id, bytes);
            request.0["op"] = json!("host_memory_wait");
            request
        };
        let (reply, mut granted) = tokio::sync::oneshot::channel();
        m.waited(&wait(a.pid(), "a", 600), Some(&s), 0, reply).await;
        let (reply, mut released) = tokio::sync::oneshot::channel();
        m.waited(&wait(b.pid(), "b", 600), Some(&s), 0, reply).await;
        assert!(granted.try_recv().is_err() && released.try_recv().is_err());
        tick(&mut m, &mut journal, &s, 500, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(
            granted.try_recv().is_err(),
            "a claim that does not fit stays parked"
        );
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert_eq!(granted.try_recv().unwrap().unwrap()["state"], "granted");
        let (reply, mut held) = tokio::sync::oneshot::channel();
        m.waited(&acquire(b.pid(), "b", 600), Some(&s), 0, reply)
            .await;
        assert!(
            held.try_recv().is_err(),
            "a re-sent acquisition is held, not polled"
        );
        m.answer_expired(std::time::Instant::now() + ACQUIRE_HOLD);
        assert_eq!(held.try_recv().unwrap().unwrap()["state"], "pending");
        let (reply, mut held) = tokio::sync::oneshot::channel();
        m.waited(&acquire(b.pid(), "b", 600), Some(&s), 0, reply)
            .await;
        m.asked(&operation(b.pid(), "b", "host_memory_release"), Some(&s), 0)
            .await
            .unwrap();
        assert!(released
            .try_recv()
            .unwrap()
            .unwrap_err()
            .contains("released"));
        assert!(held.try_recv().unwrap().unwrap_err().contains("released"));
        let (reply, answered) = tokio::sync::oneshot::channel();
        m.waited(&wait(a.pid(), "a", 600), Some(&s), 0, reply).await;
        assert_eq!(answered.await.unwrap().unwrap()["state"], "granted");
        assert_eq!(m.watches.len(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn a_large_pending_claim_does_not_block_later_fitting_claims() {
        let a = Owner::new();
        let b = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid(), b.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(a.pid(), "large", 700), Some(&s), 0)
            .await
            .unwrap();
        m.asked(&acquire(b.pid(), "small", 400), Some(&s), 0)
            .await
            .unwrap();

        // The large claim cannot fit after compiler reservations, but the
        // later claim can.  It must be granted without exceeding capacity.
        tick(&mut m, &mut journal, &s, 400, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(!m.state.claims["large"].granted);
        assert!(m.state.claims["small"].granted);
        assert_eq!(m.reserved(&s), 400);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn a_later_small_party_is_not_queued_behind_a_whole_campaign() {
        let campaign = [Owner::new(), Owner::new(), Owner::new()];
        let small = Owner::new();
        let dir = directory();
        let mut s = sample(&[
            campaign[0].pid(),
            campaign[1].pid(),
            campaign[2].pid(),
            small.pid(),
        ]);
        let owners: Vec<_> = campaign
            .iter()
            .map(|o| (o.pid(), 100))
            .chain([(small.pid(), 200)])
            .collect();
        attributed(&mut s, &owners);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        for (i, owner) in campaign.iter().enumerate() {
            m.asked(&acquire(owner.pid(), &format!("c{i}"), 300), Some(&s), 0)
                .await
                .unwrap();
        }
        m.asked(&acquire(small.pid(), "small", 300), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 400, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.state.claims["c0"].granted);
        assert!(
            m.state.claims["small"].granted,
            "the party holding no RAM goes before the campaign's second claim"
        );
        assert!(!m.state.claims["c1"].granted && !m.state.claims["c2"].granted);
        assert_eq!(m.health(Some(&s))["claims"][3]["party"], driven(200));
        std::fs::remove_dir_all(dir).unwrap();
    }
    /// Each claim owner was spawned by its party's driver, in the driver's unit.
    fn attributed(sample: &mut Snapshot, owners: &[(u32, u32)]) {
        for &(owner, driver) in owners {
            sample.processes.insert(owner, (driver, 0));
            units().place(owner, crate::procs::started(owner).unwrap(), &driven(driver));
        }
    }
    /// The unit of driver `driver`.
    fn driven(driver: u32) -> String {
        format!("/user.slice/test.slice/driver-{driver}.service")
    }
    #[tokio::test]
    async fn a_priority_party_holds_a_weighted_share() {
        let owners = [Owner::new(), Owner::new(), Owner::new(), Owner::new()];
        let dir = directory();
        let mut s = sample(&owners.iter().map(Owner::pid).collect::<Vec<_>>());
        let drivers = [100, 200, 100, 200];
        let pairs: Vec<_> = owners.iter().map(Owner::pid).zip(drivers).collect();
        attributed(&mut s, &pairs);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let claim = |owner: &Owner, id: &str, bytes: u64, priority: i8| {
            let mut request = acquire(owner.pid(), id, bytes);
            request.0["priority"] = json!(priority);
            request
        };
        m.asked(&claim(&owners[0], "ordinary-held", 100, 0), Some(&s), 0)
            .await
            .unwrap();
        m.asked(&claim(&owners[1], "urgent-held", 500, 10), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 200, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        m.asked(&claim(&owners[2], "ordinary-next", 200, 0), Some(&s), 0)
            .await
            .unwrap();
        m.asked(&claim(&owners[3], "urgent-next", 200, 10), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 200, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(
            m.state.claims["urgent-next"].granted,
            "500 bytes at priority 10 weigh less than 100 bytes at priority 0"
        );
        assert!(!m.state.claims["ordinary-next"].granted);
        assert!(m
            .asked(&claim(&owners[3], "urgent-next", 200, 0), Some(&s), 0)
            .await
            .unwrap_err()
            .contains("conflicting"));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn a_compiler_party_holding_less_ram_is_not_starved_by_claims() {
        let a = Owner::new();
        let b = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid(), b.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let none = || Shares::new(BTreeMap::new());
        m.asked(&acquire(a.pid(), "held", 300), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 400, 0, none()).await.unwrap();
        m.asked(&acquire(b.pid(), "next", 300), Some(&s), 0)
            .await
            .unwrap();
        let mut compilers = none();
        compilers.wait("compiles", Turn::Compiler { order: (0, 0), bytes: 300, priority: 0 });
        tick(&mut m, &mut journal, &s, 400, 0, compilers)
            .await
            .unwrap();
        assert!(
            !m.state.claims["next"].granted,
            "RAM freed for a party holding none goes to its compilation first"
        );
        let mut compilers = Shares::new(BTreeMap::from([(
            "compiles".to_owned(),
            fairness::charge(300, 0),
        )]));
        compilers.wait("compiles", Turn::Compiler { order: (0, 0), bytes: 300, priority: 0 });
        tick(&mut m, &mut journal, &s, 100, 0, compilers)
            .await
            .unwrap();
        assert!(
            m.state.claims["next"].granted,
            "a claim is granted from RAM left after the compiler's turn"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn identities_are_authenticated_and_handover_preserves_claims() {
        let a = Owner::new();
        let b = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid(), b.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(a.pid(), "a", 600), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m
            .asked(&acquire(a.pid(), "b", 1), Some(&s), 0)
            .await
            .unwrap_err()
            .contains("aggregate"));
        assert!(m
            .asked(&operation(b.pid(), "a", "host_memory_release"), Some(&s), 0)
            .await
            .is_err());
        drop(m);
        let m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(m.state.claims["a"].granted);
        assert_eq!(m.reserved(&s), 600);
        let m = HostMemory::restore(&dir, "different-boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(m.empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
    /// Q-O3: a protection is its owner's while it lives: answered at once and again to its owner, refused to another
    /// process, beside a claim of the same process, saved with the claims and read back, gone once its owner exits
    /// or across a reboot.
    #[tokio::test]
    async fn a_protection_lives_with_its_owner_and_is_saved() {
        let (a, b) = (Owner::new(), Owner::new());
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let s = sample(&[a.pid(), b.pid()]);
        let protect = |pid: u32, id: &str| -> Asked {
            (json!({"op":"host_memory_protect","protection_id":id,"label":"qad"}), Peer::opened(pid))
        };
        let status = m.asked(&protect(a.pid(), "p"), Some(&s), 0).await.unwrap();
        assert_eq!((&status["protected"], &status["owner_pid"], &status["label"]), (&json!(true), &json!(a.pid()), &json!("qad")));
        assert_eq!(m.asked(&protect(a.pid(), "p"), Some(&s), 0).await.unwrap(), status, "(a) answered again");
        assert!(m.asked(&protect(b.pid(), "p"), Some(&s), 0).await.unwrap_err().contains("different process"), "(b)");
        m.asked(&acquire(a.pid(), "claim", 100), Some(&s), 0).await.unwrap();
        assert!(m.protecting() && m.health(Some(&s))["protections"][0]["protection_id"] == "p", "(c) beside a claim");
        drop(m);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(m.protecting(), "(d) saved and read back");
        drop(a);
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new())).await.unwrap();
        assert!(!m.protecting(), "(e) gone with its owner");
        m.asked(&protect(b.pid(), "q"), Some(&s), 0).await.unwrap();
        drop(m);
        let m = HostMemory::restore(&dir, "another-boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(!m.protecting(), "(f) not across a reboot");
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn impossible_claims_fail_before_any_preparation() {
        let a = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        assert!(m
            .asked(&acquire(a.pid(), "a", 901), Some(&s), 100)
            .await
            .unwrap_err()
            .contains("capacity"));
        m.asked(&acquire(a.pid(), "a", 901), None, 100)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 0, 100, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        let state = m
            .asked(
                &operation(a.pid(), "a", "host_memory_status"),
                Some(&s),
                100,
            )
            .await
            .unwrap();
        assert_eq!(state["state"], "failed");
        assert_eq!(m.reserved(&s), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn tracked_workers_must_join_before_release_or_abandoned_cleanup() {
        let mut worker = Owner::new();
        let owner = std::process::id();
        let dir = directory();
        let s = sample(&[worker.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner, "a", 600), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        let mut track = operation(owner, "a", "host_memory_track");
        track.0["worker_pid"] = json!(worker.pid());
        m.asked(&track, Some(&s), 0).await.unwrap();
        assert!(m
            .asked(&operation(owner, "a", "host_memory_release"), Some(&s), 0)
            .await
            .unwrap_err()
            .contains("join"));
        m.asked(&operation(owner, "a", "host_memory_abandon"), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(!m.empty());
        worker.0.kill().unwrap();
        worker.0.wait().unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
    const MIB: u64 = 1 << 20;

    /// A Python owner that runs `script` once its directory holds `go`; the script writes `done` when it has
    /// allocated what it holds, and the owner then waits for `stop`.
    struct Allocating {
        owner: std::process::Child,
        directory: PathBuf,
    }
    impl Allocating {
        fn new(directory: &std::path::Path, script: &str) -> Self {
            let program = std::env::var("PATH")
                .unwrap()
                .split(':')
                .map(|p| PathBuf::from(p).join("python3"))
                .find(|p| p.is_file())
                .unwrap();
            let code = format!(
                "import pathlib, time\npathlib.Path('ready').write_text('')\nwhile not pathlib.Path('go').exists(): time.sleep(0.005)\n{script}\n\
                 pathlib.Path('done').write_text('')\nwhile not pathlib.Path('stop').exists(): time.sleep(0.01)"
            );
            let owner = std::process::Command::new(program)
                .args(["-S", "-c", &code])
                .current_dir(directory)
                .spawn()
                .unwrap();
            units().place(owner.id(), crate::procs::started(owner.id()).unwrap(), SHARED);
            Self {
                owner,
                directory: directory.to_owned(),
            }
        }
        fn pid(&self) -> u32 {
            self.owner.id()
        }
        /// Returns once its interpreter has started and waits for `go`.
        fn ready(&self) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while !self.directory.join("ready").exists() {
                assert!(std::time::Instant::now() < deadline, "the owner never started");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        fn run(&self) {
            std::fs::write(self.directory.join("go"), b"").unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while !self.directory.join("done").exists() {
                assert!(std::time::Instant::now() < deadline, "the owner never allocated");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
    impl Drop for Allocating {
        fn drop(&mut self) {
            let _ = self.owner.kill();
            let _ = self.owner.wait();
        }
    }
    fn roomy(owners: &[u32]) -> Snapshot {
        Snapshot {
            available: 64 << 30,
            capacity: 64 << 30,
            ..sample(owners)
        }
    }
    async fn ticks(m: &mut HostMemory, journal: &mut Journal, s: &Snapshot, count: usize) {
        for _ in 0..count {
            tick(m, journal, s, 0, 0, Shares::new(BTreeMap::new()))
                .await
                .unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
    }

    #[tokio::test]
    async fn the_observed_peak_is_what_admission_charged_above_the_grant_time_baseline() {
        let dir = directory();
        let owner = Allocating::new(&dir, "held = bytearray(b'x') * (300 << 20)");
        let s = roomy(&[owner.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner.pid(), "a", 1000 * MIB), Some(&s), 0)
            .await
            .unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        let pending = m
            .asked(&operation(owner.pid(), "a", "host_memory_status"), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(pending["state"], "granted");
        owner.run();
        ticks(&mut m, &mut journal, &s, 4).await;
        let status = m
            .asked(&operation(owner.pid(), "a", "host_memory_status"), Some(&s), 0)
            .await
            .unwrap();
        let peak = status["observed_peak_bytes"].as_u64().unwrap();
        assert!((300 * MIB..=310 * MIB).contains(&peak), "{status}");
        let warnings = status["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), 1, "300 of 1,000 is used within its declaration: {status}");
        assert!(warnings[0]
            .as_str()
            .unwrap()
            .starts_with(&format!("declared {} bytes; observed high-water", 1000 * MIB)));
        let health = m.health(Some(&s));
        assert_eq!(health["claims"][0]["observed_peak_bytes"], peak);
        assert_eq!(health["protocol"], 1);
        drop(owner);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_release_carries_the_owners_final_high_water_mark_and_labels_its_figures_observed() {
        let dir = directory();
        let owner = Allocating::new(
            &dir,
            "burst = bytearray(b'x') * (600 << 20)\ndel burst\nheld = bytearray(b'x') * (100 << 20)\n\
             line = next(l for l in open('/proc/self/status') if l.startswith('VmHWM:'))\n\
             pathlib.Path('hwm').write_text(str(int(line.split()[1]) * 1024))",
        );
        let s = roomy(&[owner.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner.pid(), "a", 400 * MIB), Some(&s), 0)
            .await
            .unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        owner.run();
        ticks(&mut m, &mut journal, &s, 1).await;
        let reported: u64 = std::fs::read_to_string(dir.join("hwm"))
            .unwrap()
            .parse()
            .unwrap();
        let mut release = operation(owner.pid(), "a", "host_memory_release");
        release.0["high_water_bytes"] = json!(reported);
        let answer = m.asked(&release, Some(&s), 0).await.unwrap();
        assert_eq!(answer["released"], true);
        let high_water = answer["observed_high_water_bytes"].as_u64().unwrap();
        assert!(high_water >= 600 * MIB, "{answer}");
        assert!(
            answer["observed_peak_bytes"].as_u64().is_some(),
            "a process that peaks between ticks can be missed, so the figures are labelled observed: {answer}"
        );
        assert!(m.empty());
        assert_eq!(
            m.asked(&release, Some(&s), 0).await.unwrap(),
            json!({"released":true}),
            "a repeated release still answers released"
        );
        drop(owner);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn transfer(pid: u32, id: &str, to: u32) -> Asked {
        let mut request = operation(pid, id, "host_memory_transfer");
        request.0["to"] = json!({"pid": to, "birth": crate::procs::started(to).unwrap()});
        request
    }

    #[tokio::test]
    async fn a_claim_is_transferred_only_to_a_live_descendant_that_owns_no_claim() {
        let owner = std::process::id();
        let child = Owner::new();
        let claimant = Owner::new();
        let dir = directory();
        let s = sample(&[child.pid(), claimant.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner, "a", 300), Some(&s), 0).await.unwrap();
        m.asked(&acquire(claimant.pid(), "b", 300), Some(&s), 0)
            .await
            .unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        let sibling = m
            .asked(&transfer(claimant.pid(), "b", child.pid()), Some(&s), 0)
            .await
            .unwrap_err();
        assert!(sibling.contains("live descendant"), "{sibling}");
        let owning = m
            .asked(&transfer(owner, "a", claimant.pid()), Some(&s), 0)
            .await
            .unwrap_err();
        assert!(owning.contains("already owns"), "{owning}");
        let foreign = m
            .asked(&transfer(child.pid(), "a", child.pid()), Some(&s), 0)
            .await
            .unwrap_err();
        assert!(foreign.contains("different process identity"), "{foreign}");
        let moved = m
            .asked(&transfer(owner, "a", child.pid()), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(moved["owner_pid"], child.pid());
        assert_eq!(moved["state"], "granted");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_transfer_saved_before_its_answer_is_answered_again_by_a_successor() {
        let owner = std::process::id();
        let child = Owner::new();
        let dir = directory();
        let s = sample(&[child.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner, "a", 300), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        m.asked(&transfer(owner, "a", child.pid()), Some(&s), 0)
            .await
            .unwrap();
        // The connection closed before the answer; a successor restores the saved transfer.
        drop(m);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let resent = m
            .asked(&transfer(owner, "a", child.pid()), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(resent["owner_pid"], child.pid(), "the resent transfer succeeds");
        for op in ["host_memory_status", "host_memory_release", "host_memory_track"] {
            let refused = m
                .asked(&operation(owner, "a", op), Some(&s), 0)
                .await
                .unwrap_err();
            assert_eq!(refused, format!("host memory claim was transferred to {}", child.pid()), "{op}");
        }
        let again = m
            .asked(&acquire(owner, "a", 300), Some(&s), 0)
            .await
            .unwrap_err();
        assert!(again.contains("transferred to"), "{again}");
        let released = m
            .asked(&operation(child.pid(), "a", "host_memory_release"), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(released["released"], true);
        assert!(m.empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_claim_shows_its_declared_purpose_and_claims_of_every_purpose_are_served_alike() {
        let owners = [Owner::new(), Owner::new(), Owner::new(), Owner::new()];
        let dir = directory();
        let s = sample(&owners.iter().map(Owner::pid).collect::<Vec<_>>());
        let declared = |owner: &Owner, id: &str, bytes: u64, purpose: Value| {
            let mut request = acquire(owner.pid(), id, bytes);
            request.0["purpose"] = purpose;
            request
        };
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let placed = m
            .asked(&declared(&owners[0], "placed", 100, json!("gpu_place")), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(placed["purpose"], "gpu_place");
        let host = m
            .asked(&declared(&owners[1], "host", 100, json!("host_only")), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(host["purpose"], "host_only");
        let unknown = m
            .asked(&acquire(owners[2].pid(), "unknown", 100), Some(&s), 0)
            .await
            .unwrap();
        assert!(unknown["purpose"].is_null(), "gen-16 clients declare none");
        let conflicting = m
            .asked(&declared(&owners[0], "placed", 100, json!("host_only")), Some(&s), 0)
            .await
            .unwrap_err();
        assert!(conflicting.contains("conflicting"), "{conflicting}");
        assert!(m
            .asked(&declared(&owners[3], "bad", 100, json!("gpu")), Some(&s), 0)
            .await
            .unwrap_err()
            .contains("purpose"));
        let health = m.health(Some(&s));
        let purposes: BTreeMap<String, Value> = health["claims"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["claim_id"].as_str().unwrap().to_owned(), c["purpose"].clone()))
            .collect();
        assert_eq!(purposes["placed"], "gpu_place");
        assert_eq!(purposes["host"], "host_only");
        assert!(purposes["unknown"].is_null());
        std::fs::remove_dir_all(&dir).unwrap();

        // The same requests with every purpose, none and mixed are granted in the same order at the same ticks.
        let assignments: [[Value; 4]; 4] = [
            [json!("gpu_place"), json!("gpu_place"), json!("gpu_place"), json!("gpu_place")],
            [json!("host_only"), json!("host_only"), json!("host_only"), json!("host_only")],
            [Value::Null, Value::Null, Value::Null, Value::Null],
            [json!("gpu_place"), Value::Null, json!("host_only"), json!("gpu_place")],
        ];
        let mut outcomes = Vec::new();
        for purposes in assignments {
            let dir = directory();
            let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
            let mut journal = Journal::new(Instance::default());
            for ((owner, purpose), (id, bytes)) in owners
                .iter()
                .zip(purposes)
                .zip([("w", 300), ("x", 500), ("y", 200), ("z", 400)])
            {
                m.asked(&declared(owner, id, bytes, purpose), Some(&s), 0)
                    .await
                    .unwrap();
            }
            let mut granted = Vec::new();
            for reserved in [600, 300, 0] {
                tick(&mut m, &mut journal, &s, reserved, 0, Shares::new(BTreeMap::new()))
                    .await
                    .unwrap();
                granted.push(
                    m.state
                        .claims
                        .values()
                        .filter(|c| c.granted)
                        .map(|c| c.id.clone())
                        .collect::<Vec<_>>(),
                );
            }
            outcomes.push(granted);
            std::fs::remove_dir_all(dir).unwrap();
        }
        assert!(outcomes.windows(2).all(|pair| pair[0] == pair[1]), "{outcomes:?}");
        assert_ne!(outcomes[0][0], outcomes[0][2], "the replay grants something along the way");
    }

    #[tokio::test]
    async fn a_claim_saved_by_generation_16_restores_with_no_purpose() {
        let owner = Owner::new();
        let dir = directory();
        let birth = crate::procs::started(owner.pid()).unwrap();
        std::fs::write(
            dir.join("host-memory.json"),
            serde_json::to_vec(&json!({"boot":"boot","sequence":1,"claims":{"a":{
                "id":"a","owner":{"pid":owner.pid(),"birth":birth},"bytes":600,"label":"gen 16","order":1,
                "granted":true,"baseline_anonymous":0,"failure":null,"retiring":false,"workers":{},
                "priority":0,"requested_at":0.0}}}))
            .unwrap(),
        )
        .unwrap();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let s = sample(&[owner.pid()]);
        let status = m
            .asked(&operation(owner.pid(), "a", "host_memory_status"), Some(&s), 0)
            .await
            .unwrap();
        assert_eq!(status["state"], "granted");
        assert!(status["purpose"].is_null());
        assert!(status["observed_peak_bytes"].is_null());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn dead_owner_does_not_leave_a_stale_ram_reservation() {
        let mut owner = Owner::new();
        let dir = directory();
        let s = sample(&[owner.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner.pid(), "a", 600), Some(&s), 0)
            .await
            .unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        owner.0.kill().unwrap();
        owner.0.wait().unwrap();
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An 8 GiB GPU-place claim gpu-8 of `owner`, registered.
    async fn place(m: &mut HostMemory, owner: &Owner, s: &Snapshot) {
        let mut request = acquire(owner.pid(), "gpu-8", 8 << 30);
        request.0["purpose"] = json!("gpu_place");
        m.asked(&request, Some(s), 0).await.unwrap();
    }
    /// gpu-8 released, then registered again under its ID.
    async fn replace(m: &mut HostMemory, owner: &Owner, s: &Snapshot) {
        m.asked(&operation(owner.pid(), "gpu-8", "host_memory_release"), Some(s), 0)
            .await
            .unwrap();
        place(m, owner, s).await;
    }
    /// One tick with nothing else pending; every record of `journal` so far must replay.
    async fn quiet_tick(m: &mut HostMemory, journal: &mut Journal, s: &Snapshot) {
        tick(m, journal, s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
    }
    /// The ticks `journal` wrote, each with the subjects it listed.
    fn listed(journal: &Journal) -> Vec<(u64, Vec<Subject>)> {
        journal
            .history
            .iter()
            .filter(|(_, written)| *written)
            .map(|(record, _)| (record.tick, record.decisions.iter().map(|decided| decided.subject.clone()).collect()))
            .collect()
    }
    /// An instance that grants gpu-8 at three consecutive ticks, releasing it and registering it again before the
    /// second and the third: `history`'s ticks, each written, each listing the admission of that tick's registration.
    async fn regrant(instance: Instance, owner: &Owner, s: &Snapshot) -> Journal {
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(instance);
        place(&mut m, owner, s).await;
        quiet_tick(&mut m, &mut journal, s).await;
        for _ in 0..2 {
            replace(&mut m, owner, s).await;
            quiet_tick(&mut m, &mut journal, s).await;
            assert!(m.state.claims["gpu-8"].granted);
        }
        std::fs::remove_dir_all(dir).unwrap();
        journal
    }

    #[tokio::test]
    async fn a_gpu_claim_registered_again_at_consecutive_ticks_lists_each_registrations_admission() {
        // Review round 6's finding 1, with registrations as subjects: each registration of gpu-8 is admitted once and
        // listed once; the replay carries every tick's admission, a GPU-place claim's grant by the share pass among them.
        let owner = Owner::new();
        let s = roomy(&[owner.pid()]);
        let journal = regrant(Instance::default(), &owner, &s).await;
        let gpu = |order| Subject::Claim(precedence::Registration { claim: "gpu-8".into(), order });
        assert_eq!(listed(&journal), vec![(1, vec![gpu(1)]), (2, vec![gpu(2)]), (3, vec![gpu(3)])]);
        decision::replays(&journal).unwrap();
    }

    #[tokio::test]
    async fn a_gpu_claim_granted_again_after_a_silent_tick_lists_its_admission_again() {
        let owner = Owner::new();
        let s = roomy(&[owner.pid()]);
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        place(&mut m, &owner, &s).await;
        quiet_tick(&mut m, &mut journal, &s).await;
        // Released, it is pending nowhere at tick 2, which writes nothing; registered again, tick 3 grants it.
        m.asked(&operation(owner.pid(), "gpu-8", "host_memory_release"), Some(&s), 0)
            .await
            .unwrap();
        quiet_tick(&mut m, &mut journal, &s).await;
        for _ in 0..2 {
            place(&mut m, &owner, &s).await;
            quiet_tick(&mut m, &mut journal, &s).await;
            m.asked(&operation(owner.pid(), "gpu-8", "host_memory_release"), Some(&s), 0)
                .await
                .unwrap();
        }
        let gpu = |order| Subject::Claim(precedence::Registration { claim: "gpu-8".into(), order });
        assert_eq!(listed(&journal), vec![(1, vec![gpu(1)]), (3, vec![gpu(2)]), (4, vec![gpu(3)])]);
        decision::replays(&journal).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn gpu_claims_granted_by_two_instances_replay_merged() {
        // Two instances each grant their gpu-8 at three consecutive ticks; merged tick by tick, each instance's
        // records carry only its own admissions.
        let owner = Owner::new();
        let s = roomy(&[owner.pid()]);
        let first = regrant(Instance::default(), &owner, &s).await;
        let second = regrant(Instance { pid: 2, ..Instance::default() }, &owner, &s).await;
        let written = |journal: &Journal| -> Vec<Record> {
            journal.history.iter().filter(|(_, written)| *written).map(|(record, _)| record.clone()).collect()
        };
        let merged: Vec<Record> = written(&first).into_iter().zip(written(&second)).flat_map(|(a, b)| [a, b]).collect();
        assert_eq!(merged.len(), 6);
        decision::check(&merged).unwrap();
    }

    /// Each claim's ID, owner, order and grant.
    fn catalogue(m: &HostMemory) -> Vec<(String, Identity, u64, bool)> {
        m.state.claims.values().map(|c| (c.id.clone(), c.owner.clone(), c.order, c.granted)).collect()
    }

    #[tokio::test]
    async fn a_failed_catalogue_read_refuses_restore_and_keeps_every_claim() {
        let (a, b, e) = (Owner::new(), Owner::new(), Owner::new());
        let dir = directory();
        let s = sample(&[a.pid(), b.pid(), e.pid()]);
        let (unit_w, unit_u, unit_v) = ("/user.slice/test.slice/w.scope", "/user.slice/test.slice/u.scope", "/user.slice/test.slice/v.scope");
        a.place(unit_w);
        b.place(unit_u);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(a.pid(), "c", 600), Some(&s), 0).await.unwrap();
        m.asked(&acquire(b.pid(), "d", 600), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        let path = dir.join("host-memory.json");
        // c as generation 19 saved it, d as this generation saves it; b moves to another unit.
        let mut saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((&saved["claims"]["c"]["party"], &saved["claims"]["d"]["party"]), (&json!(unit_w), &json!(unit_u)));
        saved["claims"]["c"].as_object_mut().unwrap().remove("party");
        std::fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
        b.place(unit_v);
        let (bytes, kept) = (std::fs::read(&path).unwrap(), catalogue(&m));
        let owner = |o: &Owner| Identity::new(o.pid()).unwrap();
        assert_eq!((kept.clone(), m.state.sequence), (vec![("c".into(), owner(&a), 1, true), ("d".into(), owner(&b), 2, false)], 2));
        drop(m);

        let fault = store::Unreadable::at(&path);
        let refused = match HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await {
            Ok(m) => panic!("the faulted restore answered Ok with {} claims and sequence {}", m.state.claims.len(), m.state.sequence),
            Err(refused) => refused,
        };
        assert_eq!(refused, format!("{}: Permission denied (os error 13)", path.display()));
        fault.lift();
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "the saved catalogue is intact");

        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert_eq!((catalogue(&m), m.state.sequence), (kept, 2), "the healthy restore keeps every claim and the sequence");
        let parties = (m.state.claims["c"].party.clone(), m.state.claims["d"].party.clone());
        assert_eq!(parties, (unit_w.to_owned(), unit_u.to_owned()), "d keeps its party; c, saved without one, takes a's unit");
        m.activated().await.unwrap();
        assert_eq!(saved_party(&dir, "c"), json!(unit_w), "activation saves the migrated party");
        let retried = m.asked(&acquire(b.pid(), "d", 600), Some(&s), 0).await.unwrap();
        assert_eq!((&retried["claim_id"], m.state.claims["d"].party.as_str()), (&json!("d"), unit_u), "the keyed retry finds d, its party U");
        let resent = m.asked(&acquire(a.pid(), "c", 600), Some(&s), 0).await.unwrap();
        assert_eq!(resent["state"], "granted", "the keyed retry finds its claim");
        let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((saved["claims"].as_object().unwrap().len(), &saved["sequence"]), (2, &json!(2)));
        m.asked(&acquire(e.pid(), "f", 100), Some(&s), 0).await.unwrap();
        assert_eq!(m.state.claims["f"].order, 3, "the restored instance kept the sequence");
        std::fs::remove_dir_all(dir).unwrap();

        let fresh = directory();
        let mut m = HostMemory::restore(&fresh, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(m.empty() && m.state.sequence == 0, "an absent catalogue restores empty, as today");
        m.asked(&acquire(a.pid(), "g", 100), Some(&s), 0).await.unwrap();
        assert_eq!(m.state.claims["g"].order, 1);
        std::fs::remove_dir_all(fresh).unwrap();
    }

    /// What a restart or a hand-over successor must restore: each claim's ID, owner, order, grant and previous owner,
    /// and the sequence.
    type Kept = (Vec<(String, Identity, u64, bool, Option<Identity>)>, u64);
    fn kept(m: &HostMemory) -> Kept {
        let claims = m.state.claims.values().map(|c| (c.id.clone(), c.owner.clone(), c.order, c.granted, c.previous_owner.clone()));
        (claims.collect(), m.state.sequence)
    }
    /// The state a successor restores from `dir`.
    async fn restored(dir: &std::path::Path) -> Kept {
        kept(&HostMemory::restore(dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap())
    }
    /// The saved file's claims and sequence, or null when nothing is saved.
    fn saved(dir: &std::path::Path) -> Value {
        std::fs::read(dir.join("host-memory.json")).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or(Value::Null)
    }

    #[tokio::test]
    async fn a_registration_whose_save_is_not_published_is_undone_and_its_retry_is_saved() {
        let a = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid()]);
        let store = Store::default();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), store.clone(), &attribution()).await.unwrap();
        let mut hold = store.hold(Operation::new("claims", "register c"));
        let mut unwritable = None;
        let register = acquire(a.pid(), "c", 600);
        let (refused, ()) = tokio::join!(m.asked(&register, Some(&s), 0), async {
            hold.entered().await;
            unwritable = Some(store::Mode::set(&dir, 0o500));
            hold.release();
        });
        drop(unwritable);
        let refused = refused.unwrap_err();
        assert!(refused.contains("Permission denied"), "the staging write fails before any rename: {refused}");
        let pending = m.asked(&acquire(a.pid(), "c", 600), Some(&s), 0).await.unwrap();
        assert_eq!(pending["state"], "pending");
        let file = saved(&dir);
        assert_eq!(file["claims"]["c"]["order"], 1, "the file's claims holds c with order 1: {file}");
        assert_eq!(file["sequence"], 1);
        assert_eq!(restored(&dir).await, kept(&m), "a successor restores the instance's claims at its last answer");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_transfer_whose_save_is_not_published_is_undone_and_its_retry_is_saved() {
        let owner = std::process::id();
        let child = Owner::new();
        let dir = directory();
        let s = sample(&[child.pid()]);
        let store = Store::default();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), store.clone(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner, "c", 300), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        let mut hold = store.hold(Operation::new("claims", "transfer c"));
        let mut unwritable = None;
        let moving = transfer(owner, "c", child.pid());
        let (refused, ()) = tokio::join!(m.asked(&moving, Some(&s), 0), async {
            hold.entered().await;
            unwritable = Some(store::Mode::set(&dir, 0o500));
            hold.release();
        });
        drop(unwritable);
        assert!(refused.is_err(), "the transfer answers an error: {refused:?}");
        let status = m.asked(&operation(owner, "c", "host_memory_status"), Some(&s), 0).await;
        assert_eq!(status.map(|status| status["owner_pid"].clone()), Ok(json!(owner)), "o still owns c");
        let moved = m.asked(&transfer(owner, "c", child.pid()), Some(&s), 0).await.unwrap();
        assert_eq!(moved["owner_pid"], child.pid());
        assert_eq!(saved(&dir)["claims"]["c"]["owner"]["pid"], child.pid(), "the file's owner is k");
        assert_eq!(restored(&dir).await, kept(&m), "a successor restores the instance's claims at its last answer");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_claim_publication_syncs_nothing_and_is_compact() {
        let a = Owner::new();
        let dir = directory();
        let s = sample(&[a.pid()]);
        let store = Store::default();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), store.clone(), &attribution()).await.unwrap();
        let unreadable = store::Mode::set(&dir, 0o300);
        let pending = m.asked(&acquire(a.pid(), "c", 600), Some(&s), 0).await;
        drop(unreadable);
        assert_eq!(pending.unwrap()["state"], "pending", "a directory that cannot be opened for a sync takes the publication");
        let file = saved(&dir);
        assert_eq!((&file["claims"]["c"]["order"], &file["sequence"]), (&json!(1), &json!(1)), "{file}");
        let text = std::fs::read_to_string(dir.join("host-memory.json")).unwrap();
        assert_eq!(text.lines().count(), 1, "compact JSON on one line: {text}");
        assert_eq!(store.serving(), Ok(()));
        assert_eq!(restored(&dir).await, kept(&m), "a successor restores the instance's claims at its last answer");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_stopped_store_refuses_every_claim_publication() {
        let (o, mut e, f) = (Owner::new(), Owner::new(), Owner::new());
        let dir = directory();
        let s = sample(&[o.pid(), e.pid(), f.pid()]);
        let store = Store::default();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), store.clone(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(o.pid(), "c", 600), Some(&s), 0).await.unwrap();
        m.asked(&acquire(e.pid(), "d", 600), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        assert!(m.state.claims["c"].granted && !m.state.claims["d"].granted);
        // A durable record of the same store that cannot be synced stops it for the claims too.
        let durable = dir.join("durable");
        std::fs::create_dir(&durable).unwrap();
        let unreadable = store::Mode::set(&durable, 0o300);
        let stopped = store.publish(Operation::new("test", "durable"), &durable.join("record.json"), &json!({})).await;
        drop(unreadable);
        let stopped = stopped.unwrap_err().to_string();
        assert!(stopped.contains("could not be synced"), "{stopped}");
        let before = kept(&m);
        let release = m.asked(&operation(o.pid(), "c", "host_memory_release"), Some(&s), 0).await;
        assert_eq!(release, Err(stopped.clone()), "a release's publication is refused before it runs");
        let refused = m.asked(&acquire(f.pid(), "g", 100), Some(&s), 0).await;
        assert_eq!(refused, Err(stopped.clone()), "a registration's publication is refused before it runs");
        let answered = kept(&m);
        assert_eq!(answered, before, "the refused requests changed neither the claims nor the sequence");
        e.0.kill().unwrap();
        e.0.wait().unwrap();
        let opened = tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new())).await;
        assert_eq!(opened, Err(stopped), "open drops d, and its save is refused");
        let file = saved(&dir);
        assert!(file["claims"]["c"] != Value::Null && file["claims"]["d"] != Value::Null, "the file holds c and d: {file}");
        assert_eq!(restored(&dir).await, answered, "a successor restores the claims of the instance's last answer");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_request_without_a_readable_sender_is_refused_by_its_reason() {
        let dir = directory();
        let s = sample(&[]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let registration = |peer| (json!({"op":"host_memory_acquire","claim_id":"c","memory_bytes":100,"label":"fixture batch"}), peer);
        let unread = [
            (Peer::failed(Unread::Gone), "host memory owner is gone"),
            (Peer::failed(Unread::Failed("x".into())), "host memory owner's identity cannot be read: x"),
        ];
        for (peer, refusal) in unread {
            assert_eq!(m.asked(&registration(peer), Some(&s), 0).await, Err(refusal.into()));
            assert!(m.empty() && m.state.sequence == 0, "no claim exists and the sequence is unchanged");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    /// The party `id` has in the saved file.
    fn saved_party(dir: &std::path::Path, id: &str) -> Value {
        saved(dir)["claims"][id]["party"].clone()
    }

    #[tokio::test]
    async fn a_registration_whose_owner_cannot_be_read_is_refused() {
        let (gone, failed) = (Owner::new(), Owner::new());
        units().refuse(gone.pid(), gone.birth(), Unread::Gone);
        units().refuse(failed.pid(), failed.birth(), Unread::Failed("x".into()));
        let dir = directory();
        let s = sample(&[gone.pid(), failed.pid()]);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let refused = m.asked(&acquire(gone.pid(), "c", 100), Some(&s), 0).await;
        assert_eq!(refused, Err("host memory owner is gone".into()));
        let refused = m.asked(&acquire(failed.pid(), "d", 100), Some(&s), 0).await;
        assert_eq!(refused, Err("host memory owner's cgroup cannot be read: x".into()));
        assert!(m.empty() && m.state.sequence == 0, "no claim exists and the sequence is unchanged");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Pids no process has: above the kernel's pid_max.
    fn unused_pid(offset: u32) -> u32 {
        let maximum: u32 = std::fs::read_to_string("/proc/sys/kernel/pid_max").unwrap().trim().parse().unwrap();
        maximum + 1000 + offset
    }
    /// A claim as generation 19 saved it: no party.
    fn generation_19(id: &str, owner: (u32, u64), granted: bool, workers: &[(u32, u64)], previous: Option<(u32, u64)>) -> Value {
        let identity = |(pid, birth): (u32, u64)| json!({"pid": pid, "birth": birth});
        let workers: serde_json::Map<String, Value> = workers.iter().map(|&worker| (worker.0.to_string(), identity(worker))).collect();
        json!({"id":id,"owner":identity(owner),"bytes":600,"label":"generation 19","order":1,"granted":granted,"baseline_anonymous":0,
            "failure":null,"retiring":false,"workers":workers,"priority":0,"requested_at":0.0,"observed":{"peak":null,"processes":[]},
            "purpose":null,"previous_owner":previous.map(identity)})
    }
    /// Writes `claims` as generation 19's catalogue in `dir`; returns its bytes.
    fn saved_by_generation_19(dir: &std::path::Path, claims: &[Value]) -> Vec<u8> {
        let claims: serde_json::Map<String, Value> = claims.iter().map(|claim| (claim["id"].as_str().unwrap().to_owned(), claim.clone())).collect();
        let bytes = serde_json::to_vec(&json!({"boot":"boot","sequence":claims.len(),"claims":claims})).unwrap();
        std::fs::write(dir.join("host-memory.json"), &bytes).unwrap();
        bytes
    }
    /// A restore of `dir` whose processes are read in `units`.
    async fn migrating(dir: &std::path::Path, units: &Units) -> Result<HostMemory, String> {
        HostMemory::restore(dir, "boot", Clock::system(), Store::default(), &Attribution::reading(units.reader())).await
    }

    #[tokio::test]
    async fn a_claim_saved_without_a_party_takes_its_current_owners_unit() {
        let (owner, previous) = ((unused_pid(100), 7), (unused_pid(50), 3));
        let dir = directory();
        let bytes = saved_by_generation_19(&dir, &[generation_19("c", owner, false, &[], Some(previous))]);
        let units = Units::default();
        units.place(owner.0, owner.1, "/u.scope");
        units.place(previous.0, previous.1, "/v.scope");
        let mut m = migrating(&dir, &units).await.unwrap();
        assert_eq!(m.state.claims["c"].party, "/u.scope");
        assert_eq!(std::fs::read(dir.join("host-memory.json")).unwrap(), bytes, "restore writes nothing");
        m.activated().await.unwrap();
        assert_eq!(saved_party(&dir, "c"), json!("/u.scope"), "activation saves the migrated party");
        let saved = std::fs::read(dir.join("host-memory.json")).unwrap();
        units.place(owner.0, owner.1, "/w.scope");
        let mut again = migrating(&dir, &units).await.unwrap();
        assert_eq!(again.state.claims["c"].party, "/u.scope", "a saved party is read, never migrated again");
        again.activated().await.unwrap();
        assert_eq!(std::fs::read(dir.join("host-memory.json")).unwrap(), saved, "the second activation writes nothing");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn repeated_transfers_migrate_to_the_current_owners_unit() {
        let (current, previous) = ((unused_pid(200), 9), (unused_pid(150), 8));
        let dir = directory();
        saved_by_generation_19(&dir, &[generation_19("c", current, true, &[], Some(previous))]);
        let units = Units::default();
        units.place(current.0, current.1, "/u.scope");
        units.place(previous.0, previous.1, "/a.scope");
        assert_eq!(migrating(&dir, &units).await.unwrap().state.claims["c"].party, "/u.scope");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_claim_whose_owner_is_gone_migrates_to_its_first_readable_identity() {
        let units = Units::default();
        let worker = (unused_pid(1), 11);
        let previous = (unused_pid(2), 12);
        units.place(worker.0, worker.1, "/w.scope");
        units.place(previous.0, previous.1, "/v.scope");
        let dir = directory();
        saved_by_generation_19(&dir, &[
            generation_19("a", (unused_pid(3), 13), true, &[worker], None),
            generation_19("b", (unused_pid(4), 14), false, &[], Some(previous)),
            generation_19("c", (unused_pid(5), 15), false, &[], None),
        ]);
        let mut m = migrating(&dir, &units).await.unwrap();
        let party = |m: &HostMemory, id: &str| m.state.claims[id].party.clone();
        assert_eq!(party(&m, "a"), "/w.scope", "(a) a granted claim's live worker");
        assert_eq!(party(&m, "b"), "/v.scope", "(b) its previous owner");
        assert_eq!(party(&m, "c"), party::UNIT_UNKNOWN, "(c) nothing readable");
        let mut journal = Journal::new(Instance::default());
        tick(&mut m, &mut journal, &sample(&[]), 0, 0, Shares::new(BTreeMap::new())).await.unwrap();
        assert!(!m.state.claims.contains_key("c"), "(c) the first open drops it");
        std::fs::remove_dir_all(dir).unwrap();

        let live = Owner::new();
        units.refuse(live.pid(), live.birth(), Unread::Failed("x".into()));
        let dir = directory();
        saved_by_generation_19(&dir, &[generation_19("d", (live.pid(), live.birth()), false, &[], None)]);
        let refused = migrating(&dir, &units).await.err().unwrap();
        assert!(refused.contains("claim d") && refused.contains(&live.pid().to_string()) && refused.ends_with("x"), "(d) {refused}");
        std::fs::remove_dir_all(dir).unwrap();

        let working = Owner::new();
        units.refuse(working.pid(), working.birth(), Unread::Failed("y".into()));
        let dir = directory();
        saved_by_generation_19(&dir, &[generation_19("e", (unused_pid(6), 16), true, &[(working.pid(), working.birth())], None)]);
        let refused = migrating(&dir, &units).await.err().unwrap();
        assert!(refused.contains("claim e") && refused.contains(&working.pid().to_string()) && refused.ends_with("y"), "(e) {refused}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_reused_owner_pid_never_lends_its_unit() {
        let (pid, previous) = (unused_pid(100), (unused_pid(50), 3));
        let units = Units::default();
        units.place(pid, 9, "/x.scope");
        units.place(previous.0, previous.1, "/v.scope");
        let dir = directory();
        saved_by_generation_19(&dir, &[generation_19("c", (pid, 7), false, &[], Some(previous))]);
        assert_eq!(migrating(&dir, &units).await.unwrap().state.claims["c"].party, "/v.scope", "not /x.scope");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A sample in which each `(pid, parent)` is a process with its birth.
    fn family(available: u64, processes: &[(u32, u32)]) -> Snapshot {
        Snapshot {
            available,
            capacity: available,
            processes: processes.iter().map(|&(pid, parent)| (pid, (parent, 0))).collect(),
            groups: processes.iter().map(|&(pid, _)| (pid, (pid, crate::procs::started(pid).unwrap()))).collect(),
            ..Snapshot::default()
        }
    }

    #[tokio::test]
    async fn a_pending_claim_is_not_measured() {
        let dir = directory();
        let owner = Owner::new();
        let s = Snapshot { available: 100, ..sample(&[owner.pid()]) };
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner.pid(), "a", 600), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        assert!(!m.state.claims["a"].granted);
        assert!(!m.readings.contains_key("a") && !m.allocated.contains_key("a"), "a pending claim's processes are not read");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_granted_claim_is_estimated_from_its_counters_and_read_exactly_again_a_minute_on() {
        let dir = directory();
        let owner = Allocating::new(&dir, "held = bytearray(b'x') * (64 << 20)");
        owner.ready();
        let s = roomy(&[owner.pid()]);
        let (manual, clock) = super::super::clock::Manual::new();
        let mut m = HostMemory::restore(&dir, "boot", clock, Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        m.asked(&acquire(owner.pid(), "a", 1000 * MIB), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 1).await;
        assert!(m.state.claims["a"].granted);
        let (granted_at, baseline) = (m.readings["a"].at, m.state.claims["a"].baseline_anonymous);
        let exact = crate::procs::proportional_anonymous(owner.pid()).unwrap();
        assert!(baseline.abs_diff(exact) <= MIB, "the grant reads its baseline exactly: {baseline} against {exact}");
        owner.run();
        manual.advance(1.0);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert_eq!(m.readings["a"].at, granted_at, "an unchanged tree is estimated");
        let (estimated, exact) = (m.allocated["a"], crate::procs::proportional_anonymous(owner.pid()).unwrap());
        assert!(estimated <= exact, "admission's figure stays at or below the exact one: {estimated} against {exact}");
        assert!(exact - estimated <= counter_error() + 4 * MIB, "it follows private growth less the counter's error: {estimated} against {exact}");
        assert!(estimated + counter_error() >= baseline + 60 * MIB, "it charges the growth: {estimated} over {baseline}");
        let peak = m.state.claims["a"].observed.peak.unwrap();
        assert!(peak.abs_diff(exact - baseline) <= 4 * MIB, "the reported peak is the unbiased estimate: {peak}");
        manual.advance(EXACT_EVERY);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert!(m.readings["a"].at >= granted_at + EXACT_EVERY, "a minute on, the claim is read exactly");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An owner that holds 160 MiB and forks a child keeping it, which lives as long as the owner; and that child. The
    /// child shares the 160 MiB with one other process: half of it is its `RssAnon` less its `Pss_Anon`.
    fn sharing(dir: &std::path::Path) -> (Allocating, u32) {
        let owner = Allocating::new(
            dir,
            "held = bytearray(b'x') * (160 << 20)\nimport os\nchild = os.fork()\nif child == 0:\n    parent = os.getppid()\n    \
             while os.getppid() == parent: time.sleep(0.05)\n    os._exit(0)\npathlib.Path('child').write_text(str(child))",
        );
        owner.run();
        let child = std::fs::read_to_string(dir.join("child")).unwrap().trim().parse().unwrap();
        (owner, child)
    }

    #[tokio::test]
    async fn forks_first_seen_sharing_64_mib_read_the_claims_exactly_and_a_joining_member_is_read_alone() {
        let dir = directory();
        let service = std::process::id();
        let owner = Owner::new();
        let (manual, clock) = super::super::clock::Manual::new();
        let mut m = HostMemory::restore(&dir, "boot", clock, Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let mut processes = vec![(owner.pid(), service)];
        let s = family(64 << 30, &processes);
        m.asked(&acquire(owner.pid(), "a", 1000 * MIB), Some(&s), 0).await.unwrap();
        ticks(&mut m, &mut journal, &s, 2).await;
        assert!(m.state.claims["a"].granted);
        let step = |m: &mut HostMemory, processes: &[(u32, u32)]| {
            manual.advance(1.0);
            (m.readings["a"].at, family(64 << 30, processes))
        };
        let small = Owner::new();
        processes.push((small.pid(), 1));
        let (before, s) = step(&mut m, &processes);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert_eq!(m.readings["a"].at, before, "a new process that shares nothing is no fork to read for");
        let fresh_dir = directory();
        let fresh = Allocating::new(&fresh_dir, "held = bytearray(b'x') * (80 << 20)");
        fresh.run();
        processes.push((fresh.pid(), 1));
        let (before, s) = step(&mut m, &processes);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert_eq!(m.readings["a"].at, before, "nor is a large one that shares nothing");
        let own_dir = directory();
        let (own, own_child) = sharing(&own_dir);
        processes.push((own_child, service));
        let (before, s) = step(&mut m, &processes);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert_eq!(m.readings["a"].at, before, "nor a fork of the service's own");
        let shared_dir = directory();
        let (sharer, shared_child) = sharing(&shared_dir);
        processes.push((shared_child, 1));
        let (before, s) = step(&mut m, &processes);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert!(m.readings["a"].at > before, "a fork first seen keeping 160 MiB of its parent's reads every claim exactly");
        let child = Owner::new();
        processes.push((child.pid(), owner.pid()));
        let (before, s) = step(&mut m, &processes);
        ticks(&mut m, &mut journal, &s, 1).await;
        assert_eq!(m.readings["a"].at, before, "a member joining the tree, sharing nothing, is read alone");
        assert!(m.readings["a"].processes.keys().any(|(pid, _)| *pid == child.pid()), "the member has its exact reading");
        drop((fresh, own, sharer));
        for directory in [fresh_dir, own_dir, shared_dir, dir] {
            std::fs::remove_dir_all(directory).unwrap();
        }
    }

    #[tokio::test]
    async fn an_undecodable_claims_file_of_an_earlier_boot_restores_empty_and_one_of_this_boot_is_refused() {
        let dir = directory();
        let path = dir.join("host-memory.json");
        std::fs::write(&path, b"{\"boot\":\"bo").unwrap();
        let refused = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.err();
        assert!(refused.as_deref().is_some_and(|error| error.contains("host-memory.json")), "{refused:?}");
        let booted = crate::procs::booted_at().unwrap();
        let before = std::time::UNIX_EPOCH + std::time::Duration::from_secs(booted - 60);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(before).unwrap();
        let m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert!(m.empty() && m.state.sequence == 0, "a torn file of an earlier boot holds no claim of this one");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_process_that_left_the_tree_keeps_its_mark_only_in_the_sum() {
        let mut observed = Observed::default();
        for (pid, bytes) in [(1, 10), (2, 20), (3, 30)] {
            observed.high_water(pid, 7, bytes);
        }
        observed.retire(&vec![(2, 7, 20)]);
        assert_eq!((observed.processes.len(), observed.ended), (1, 40), "the ended marks are one sum");
        observed.high_water(2, 7, 25);
        observed.retire(&vec![(2, 7, 25)]);
        assert_eq!(observed.report(1 << 30, None)["observed_high_water_bytes"], 65, "the report sums the ended and the live marks");
        let saved: Observed = serde_json::from_value(json!({"peak": null, "processes": []})).unwrap();
        assert_eq!(saved.ended, 0, "a claim saved before the sum restores with none");
    }

    #[tokio::test]
    async fn a_large_pending_claim_backlog_stays_fast_and_still_refuses_overlaps() {
        const GIB: u64 = 1 << 30;
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let now = crate::protocol::now_unix();
        let mut processes = BTreeMap::from([(1u32, (0u32, 0u64)), (100u32, (1u32, 0u64))]);
        let make = |id: String, pid: u32, order: u64, granted: bool, party: String| Claim {
            id,
            owner: Identity { pid, birth: 1 },
            bytes: 2 * GIB,
            label: String::new(),
            order,
            granted,
            baseline_anonymous: 0,
            failure: None,
            retiring: false,
            workers: BTreeMap::new(),
            priority: 0,
            requested_at: now - 60.0,
            observed: Observed::default(),
            purpose: Some(Purpose::HostOnly),
            previous_owner: None,
            party,
            settled_bytes: None,
            resized_bytes: None,
            gpu_place_handle: None,
            handoff: false,
            handoff_deadline: None,
            mux_id: None,
        };
        let mut order = 0u64;
        for i in 0..20u32 {
            let parent = 9_000 + i;
            let pid = 10_000 + i;
            processes.insert(parent, (100, 0));
            processes.insert(pid, (parent, 0));
            order += 1;
            let id = format!("granted-{i}");
            m.live.insert(Work::Claim(Registration { claim: id.clone(), order }));
            m.state.claims.insert(id.clone(), make(id, pid, order, true, format!("p{}", i % 4)));
        }
        for i in 0..3_000u32 {
            let pid = 20_000 + i;
            processes.insert(pid, (100, 0));
            order += 1;
            let id = format!("pending-{i}");
            m.state.claims.insert(id.clone(), make(id, pid, order, false, format!("p{}", i % 4)));
        }
        // One pending claim descending from a granted owner and one ancestor of a granted owner must both be refused.
        processes.insert(30_001, (10_005, 0));
        order += 1;
        m.state.claims.insert("child-overlap".into(), make("child-overlap".into(), 30_001, order, false, "p0".into()));
        order += 1;
        m.state.claims.insert("parent-overlap".into(), make("parent-overlap".into(), 9_010, order, false, "p1".into()));
        let s = Snapshot {
            available: 50 * GIB,
            capacity: 90 * GIB,
            processes,
            ..Snapshot::default()
        };
        m.opened = Some(Opened { left: Budget::of(0), serviceable: 40 * GIB });
        let mut record = Record::default();
        // First tick refuses both overlapping claims and persists the refusals.
        m.choose(&s, 10 * GIB, Vec::new(), None, false, now, &mut record);
        let budget = m.serve(&s, 10 * GIB, Shares::new(BTreeMap::new()), 0, &mut record).await.unwrap();
        let budget = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::Close, budget, &mut record).await.unwrap();
        let _ = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::LargeClose, budget, &mut record).await.unwrap();
        assert!(
            m.state.claims["child-overlap"].failure.as_deref().is_some_and(|e| e.contains("overlapping")),
            "descendant of a granted claim must be refused"
        );
        assert!(
            m.state.claims["parent-overlap"].failure.as_deref().is_some_and(|e| e.contains("overlapping")),
            "ancestor of a granted claim must be refused"
        );
        assert!(m.state.claims["pending-0"].failure.is_none(), "sibling claim must not be refused");
        // A steady-state tick scanning all 3,000 pending claims across choose/serve/close stays well within 50 ms.
        let mut record = Record::default();
        let started = std::time::Instant::now();
        m.choose(&s, 10 * GIB, Vec::new(), None, false, now, &mut record);
        let budget = m.serve(&s, 10 * GIB, Shares::new(BTreeMap::new()), 0, &mut record).await.unwrap();
        let budget = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::Close, budget, &mut record).await.unwrap();
        let _ = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::LargeClose, budget, &mut record).await.unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "3,000 pending claims across choose/serve/close took {elapsed:?}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn settling_a_granted_claim_frees_unused_reservation_and_persists() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let dir = directory();
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let a = Owner::new();
        let b = Owner::new();
        let mut processes = BTreeMap::new();
        for pid in [a.pid(), b.pid()] {
            processes.insert(pid, (std::process::id(), crate::procs::started(pid).unwrap()));
        }
        let s = Snapshot {
            available: 20 * GIB,
            capacity: 64 * GIB,
            processes,
            ..Snapshot::default()
        };
        // Claim A declares 9 GiB (actually uses ~0 MiB above its baseline) and is granted when 10 GiB is free.
        let mut req_a = acquire(a.pid(), "a", 9 * GIB);
        req_a.0["purpose"] = json!("host_only");
        m.asked(&req_a, Some(&s), 10 * GIB).await.unwrap();
        let mut record = Record::default();
        let opened = m.open(&s, 20 * GIB, Compiles::default(), 10 * GIB, Vec::new(), &mut record).await.unwrap();
        assert_eq!(opened.left, Budget::of(10 * GIB));
        m.choose(&s, 10 * GIB, Vec::new(), None, false, 100.0, &mut record);
        let budget = m.serve(&s, 10 * GIB, Shares::new(BTreeMap::new()), 0, &mut record).await.unwrap();
        let _ = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::Close, budget, &mut record).await.unwrap();
        assert_eq!(m.asked(&operation(a.pid(), "a", "host_memory_status"), Some(&s), 10 * GIB).await.unwrap()["state"], "granted");

        // Claim B asks for 4 GiB: cannot fit while A holds 9 GiB unused (only ~1 GiB left).
        let mut req_b = acquire(b.pid(), "b", 4 * GIB);
        req_b.0["purpose"] = json!("host_only");
        m.asked(&req_b, Some(&s), 10 * GIB).await.unwrap();
        let mut record = Record::default();
        m.open(&s, 20 * GIB, Compiles::default(), 10 * GIB, Vec::new(), &mut record).await.unwrap();
        assert!(record.claims_unused >= 8 * GIB, "before settle, A locks ~9 GiB unused: {}", record.claims_unused);
        m.choose(&s, 10 * GIB, Vec::new(), None, false, 101.0, &mut record);
        let budget = m.serve(&s, 10 * GIB, Shares::new(BTreeMap::new()), 0, &mut record).await.unwrap();
        let _ = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::Close, budget, &mut record).await.unwrap();
        assert_eq!(m.asked(&operation(b.pid(), "b", "host_memory_status"), Some(&s), 10 * GIB).await.unwrap()["state"], "pending");

        // Ungranted B cannot settle.
        let mut bad = operation(b.pid(), "b", "host_memory_settle");
        bad.0["headroom_bytes"] = json!(512 * MIB);
        assert!(m.asked(&bad, Some(&s), 10 * GIB).await.is_err());

        // Granted A settles with 512 MiB headroom: unused reservation drops from ~9 GiB to <= 512 MiB while
        // memory_bytes stays 9 GiB (original declaration preserved).
        let mut settle = operation(a.pid(), "a", "host_memory_settle");
        settle.0["headroom_bytes"] = json!(512 * MIB);
        let settled = m.asked(&settle, Some(&s), 10 * GIB).await.unwrap();
        assert_eq!(settled["memory_bytes"], 9 * GIB);
        let eff = settled["effective_memory_bytes"].as_u64().unwrap();
        assert!(eff <= 600 * MIB, "settled effective reservation should be near 512 MiB, got {eff}");
        assert_eq!(settled["settled_bytes"], eff);

        // Monotonic: settling again with a larger headroom never raises effective_memory_bytes.
        let mut wider = operation(a.pid(), "a", "host_memory_settle");
        wider.0["headroom_bytes"] = json!(2 * GIB);
        let again = m.asked(&wider, Some(&s), 10 * GIB).await.unwrap();
        assert_eq!(again["effective_memory_bytes"], eff);

        // Next tick sees the freed RAM immediately and grants pending B (4 GiB)!
        let mut record = Record::default();
        m.open(&s, 20 * GIB, Compiles::default(), 10 * GIB, Vec::new(), &mut record).await.unwrap();
        assert!(
            record.claims_unused <= eff,
            "after settle, claims_unused drops to <= settled effective reservation ({eff}): {}",
            record.claims_unused
        );
        m.choose(&s, 10 * GIB, Vec::new(), None, false, 102.0, &mut record);
        let budget = m.serve(&s, 10 * GIB, Shares::new(BTreeMap::new()), 0, &mut record).await.unwrap();
        let _ = m.close(&s, 10 * GIB, BTreeMap::new(), Persisting::Close, budget, &mut record).await.unwrap();
        assert_eq!(m.asked(&operation(b.pid(), "b", "host_memory_status"), Some(&s), 10 * GIB).await.unwrap()["state"], "granted");

        // Persists across daemon restore.
        let restored = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        assert_eq!(restored.state.claims["a"].settled_bytes, Some(eff));
        assert_eq!(restored.state.claims["a"].bytes, 9 * GIB);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn verified_gpu_place_handle_activates_gpu_pass_fast_lane_and_replays() {
        const GIB: u64 = 1 << 30;
        let dir = directory();
        let ordinary_owner = Owner::new();
        let gpu_owner = Owner::new();
        let large_owner = Owner::new();
        let s = Snapshot {
            available: 5 * GIB,
            capacity: 64 * GIB,
            processes: [ordinary_owner.pid(), gpu_owner.pid(), large_owner.pid()]
                .into_iter()
                .map(|p| (p, (std::process::id(), 0)))
                .collect(),
            ..Snapshot::default()
        };
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());

        // Plain gpu_place without gpu_place_handle stays Class::Ordinary.
        let mut plain = acquire(ordinary_owner.pid(), "plain-gpu", 4 * GIB);
        plain.0["purpose"] = json!("gpu_place");
        m.asked(&plain, Some(&s), 0).await.unwrap();
        assert_eq!(m.state.claims["plain-gpu"].class(), Class::Ordinary);

        // Verified gpu_place with gpu_place_handle and <= LARGE_REQUEST becomes Class::Gpu (served first in gpu_pass).
        let mut verified = acquire(gpu_owner.pid(), "told-gpu", 4 * GIB);
        verified.0["purpose"] = json!("gpu_place");
        verified.0["gpu_place_handle"] = json!("s1");
        m.asked(&verified, Some(&s), 0).await.unwrap();
        assert_eq!(m.state.claims["told-gpu"].class(), Class::Gpu);

        // Verified gpu_place > LARGE_REQUEST stays Class::Large.
        let mut large = acquire(large_owner.pid(), "large-gpu", 12 * GIB);
        large.0["purpose"] = json!("gpu_place");
        large.0["gpu_place_handle"] = json!("s2");
        m.asked(&large, Some(&s), 0).await.unwrap();
        assert_eq!(m.state.claims["large-gpu"].class(), Class::Large);

        // Tick has 5 GiB available: told-gpu (4 GiB) is granted in gpu_pass ahead of earlier plain-gpu (4 GiB).
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.state.claims["told-gpu"].granted, "verified gpu_place claim is granted first in gpu_pass");
        assert!(!m.state.claims["plain-gpu"].granted, "unverified gpu_place stays ordinary behind it");
        assert!(!m.state.claims["large-gpu"].granted, "large gpu_place stays Class::Large");
        assert_eq!(journal.history.last().unwrap().0.gpu.len(), 1);
        assert_eq!(journal.history.last().unwrap().0.gpu[0].claim, "told-gpu");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn handoff_claims_support_multi_claim_pid_exclude_rss_transfer_expire_and_withdraw_mux() {
        const GIB: u64 = 1 << 30;
        let dir = directory();
        let (manual, clock) = super::super::clock::Manual::new();
        let own = std::process::id();
        let child1 = Owner::new();
        let child2 = Owner::new();
        let s = Snapshot {
            available: 10 * GIB,
            capacity: 64 * GIB,
            processes: BTreeMap::from([
                (own, (1, 0)),
                (child1.pid(), (own, 0)),
                (child2.pid(), (own, 0)),
            ]),
            ..Snapshot::default()
        };
        let mut m = HostMemory::restore(&dir, "boot", clock, Store::default(), &attribution()).await.unwrap();
        let mut journal = Journal::new(Instance::default());
        let peer = Peer::opened(own);

        // Same PID registers 3 handoff claims simultaneously via mux 1.
        for (id, bytes) in [("h1", 4 * GIB), ("h2", 4 * GIB), ("h3", 4 * GIB)] {
            let req = json!({
                "op": "register",
                "claim_id": id,
                "memory_bytes": bytes,
                "label": id,
                "purpose": "host_only",
            });
            m.register_mux(1, &req, &peer, Some(&s), 0, &attribution())
                .await
                .unwrap();
        }
        // Tick grants h1 and h2 (8 GiB <= 10 GiB); h3 stays pending.
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.state.claims["h1"].granted && m.state.claims["h1"].handoff);
        assert!(m.state.claims["h2"].granted && m.state.claims["h2"].handoff);
        assert!(!m.state.claims["h3"].granted);
        let events = m.drain_mux_events();
        assert_eq!(events.len(), 2, "two granted mux events pushed: {events:?}");
        assert!(events.iter().all(|e| e.mux_id == 1 && e.payload["event"] == "granted"));

        // Granted handoff claims are excluded from GrantedOwners and RSS measurement, reserving full memory_bytes.
        let owners = GrantedOwners::of(&m.state.claims, &s);
        assert!(owners.owners.is_empty(), "handoff claims excluded from GrantedOwners");
        assert!(!m.allocated.contains_key("h1") && !m.readings.contains_key("h1"));
        assert_eq!(m.reserved(&s), 8 * GIB);

        // Transfer h1 to child1: clears handoff, mux_id, handoff_deadline and sets child1 as owner.
        let moved = m
            .transfer_mux(1, "h1", &peer, child1.pid(), child1.birth(), Some(&s))
            .await
            .unwrap();
        assert_eq!(moved["owner_pid"], child1.pid());
        assert!(!m.state.claims["h1"].handoff);
        assert_eq!(m.state.claims["h1"].handoff_deadline, None);
        assert_eq!(m.state.claims["h1"].mux_id, None);
        assert!(GrantedOwners::of(&m.state.claims, &s).owners.contains(&child1.pid()));

        // Advance past HANDOFF_TTL_SECS: un-transferred granted h2 expires and emits a failed mux event!
        manual.advance(HANDOFF_TTL_SECS + 1.0);
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(!m.state.claims.contains_key("h2"), "un-transferred handoff claim expired");
        assert!(m.state.claims.contains_key("h1"), "transferred claim stays alive");
        assert!(m.state.claims["h3"].granted, "freed RAM grants h3");
        let events = m.drain_mux_events();
        assert!(events.iter().any(|e| e.payload["claim_id"] == "h2" && e.payload["event"] == "failed" && e.payload["error"].as_str().is_some_and(|s| s.contains("expired"))));
        assert!(events.iter().any(|e| e.payload["claim_id"] == "h3" && e.payload["event"] == "granted"));

        // Register a pending h4 on mux 1, then close mux 1: withdraws granted-handoff h3 and pending h4,
        // while keeping already-transferred h1 intact!
        let req4 = json!({"op": "register", "claim_id": "h4", "memory_bytes": 4 * GIB, "label": "h4", "purpose": "host_only"});
        m.register_mux(1, &req4, &peer, Some(&s), 0, &attribution())
            .await
            .unwrap();
        let withdrawn = m.withdraw_mux(1, m.clock.wall());
        assert_eq!(withdrawn.len(), 2);
        assert!(withdrawn.contains(&"h3".to_owned()) && withdrawn.contains(&"h4".to_owned()));
        assert!(m.state.claims.contains_key("h1"), "already-transferred h1 untouched by withdraw_mux");
        assert!(!m.state.claims.contains_key("h3") && !m.state.claims.contains_key("h4"));
        drop(child2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn pending_claims_can_be_resized_in_place_without_breaking_replay_or_order() {
        const GIB: u64 = 1 << 30;
        let a = Owner::new();
        let b = Owner::new();
        let c = Owner::new();
        let dir = directory();
        let s = Snapshot {
            available: 4 * GIB,
            capacity: 32 * GIB,
            processes: BTreeMap::from([
                (a.pid(), (std::process::id(), 0)),
                (b.pid(), (std::process::id(), 0)),
                (c.pid(), (std::process::id(), 0)),
            ]),
            ..Snapshot::default()
        };
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution())
            .await
            .unwrap();
        let mut journal = Journal::new(Instance::default());

        let mut req_a = acquire(a.pid(), "prep-a", 12 * GIB);
        req_a.0["label"] = json!("candidate-prepare:moe");
        req_a.0["purpose"] = json!("host_only");
        let mut req_b = acquire(b.pid(), "prep-b", 6 * GIB);
        req_b.0["label"] = json!("candidate-prepare:gdn2");
        req_b.0["purpose"] = json!("host_only");
        let mut req_c = acquire(c.pid(), "trace-c", 2 * GIB);
        req_c.0["label"] = json!("trace:small");
        req_c.0["purpose"] = json!("host_only");

        m.asked(&req_a, Some(&s), 0).await.unwrap();
        m.asked(&req_b, Some(&s), 0).await.unwrap();
        m.asked(&req_c, Some(&s), 0).await.unwrap();

        let order_a = m.state.claims["prep-a"].order;
        let requested_a = m.state.claims["prep-a"].requested_at;
        let party_a = m.state.claims["prep-a"].party.clone();
        assert_eq!(m.state.claims["prep-a"].class(), Class::Large);

        // First tick grants only trace-c (2 GiB <= 4 GiB); prep-a (12 GiB) and prep-b (6 GiB) stay pending.
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(!m.state.claims["prep-a"].granted);
        assert!(!m.state.claims["prep-b"].granted);
        assert!(m.state.claims["trace-c"].granted);

        // Refuses empty selector and refuses explicit granted claim_id.
        assert!(m
            .resize_pending(&json!({"op": "host_memory_resize", "memory_bytes": GIB}), Some(&s), 0)
            .await
            .is_err());
        assert!(m
            .resize_pending(
                &json!({"op": "host_memory_resize", "claim_id": "trace-c", "memory_bytes": GIB}),
                Some(&s),
                0
            )
            .await
            .unwrap_err()
            .contains("already granted"));

        // Dry-run matches both candidate-prepare claims without mutating state.
        let (dry, should_tick) = m
            .resize_pending(
                &json!({
                    "op": "host_memory_resize",
                    "label_prefix": "candidate-prepare:",
                    "memory_bytes": GIB,
                    "only_shrink": true,
                    "dry_run": true
                }),
                Some(&s),
                0,
            )
            .await
            .unwrap();
        assert!(!should_tick);
        assert_eq!(dry["matched"], 2);
        assert_eq!(dry["resized"], 2);
        assert_eq!(dry["saved_bytes"], 16 * GIB);
        assert_eq!(m.state.claims["prep-a"].effective_bytes(), 12 * GIB);

        // Live resize lowers both to 1 GiB, preserving order, requested_at, party, and original bytes.
        let (live, should_tick) = m
            .resize_pending(
                &json!({
                    "op": "host_memory_resize",
                    "label_prefix": "candidate-prepare:",
                    "memory_bytes": GIB,
                    "only_shrink": true
                }),
                Some(&s),
                0,
            )
            .await
            .unwrap();
        assert!(should_tick);
        assert_eq!(live["resized"], 2);
        assert_eq!(m.state.claims["prep-a"].order, order_a);
        assert_eq!(m.state.claims["prep-a"].requested_at, requested_a);
        assert_eq!(m.state.claims["prep-a"].party, party_a);
        assert_eq!(m.state.claims["prep-a"].bytes, 12 * GIB);
        assert_eq!(m.state.claims["prep-a"].effective_bytes(), GIB);
        assert_eq!(
            m.state.claims["prep-a"].class(),
            Class::Ordinary,
            "resizing below LARGE_REQUEST promotes from Class::Large to Class::Ordinary"
        );

        // Re-sending host_memory_acquire with the original 12 GiB declaration still succeeds!
        let replayed = m.asked(&req_a, Some(&s), 0).await.unwrap();
        assert_eq!(replayed["memory_bytes"], 12 * GIB);
        assert_eq!(replayed["effective_memory_bytes"], GIB);
        assert_eq!(replayed["resized_bytes"], GIB);

        // Survives restore before admission.
        drop(m);
        let mut m = HostMemory::restore(&dir, "boot", Clock::system(), Store::default(), &attribution())
            .await
            .unwrap();
        assert_eq!(m.state.claims["prep-a"].effective_bytes(), GIB);

        // Next tick immediately grants both prep-a and prep-b inside the remaining 2 GiB!
        tick(&mut m, &mut journal, &s, 0, 0, Shares::new(BTreeMap::new()))
            .await
            .unwrap();
        assert!(m.state.claims["prep-a"].granted);
        assert!(m.state.claims["prep-b"].granted);
        assert_eq!(m.health(Some(&s))["claimed_bytes"], 4 * GIB);
        assert!(m.reserved(&s) <= 4 * GIB && m.reserved(&s) >= 4 * GIB - (16 << 20));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
