//! Native host-memory claims. No Python admission state or process wrappers. Every exchange of a claim's own
//! operations is a scheduling snapshot (`Deadline::snapshot`); its teardown shares one cleanup deadline.
use super::client::{blocking, CancelToken, Client, Deadline, Failure};
use super::model::Purpose;
use crate::outage::Outage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Claims above this are in the large class: admission serves them after ordinary requests and reserves memory for
/// them only after a long wait (`LARGE_AGED_SECS`), and a GPU place waiting on one parks.
pub const LARGE_REQUEST: u64 = super::contract::LARGE_REQUEST;

/// How long a claim's final cleanup may take in all: release, a failed acquisition's release and the abandon
/// of a dropped claim share it. Past it nothing more is sent; the service withdraws a claim whose owner and
/// workers are gone, so process lifetime stays the fallback.
pub const CLEANUP_PATIENCE: Duration = Duration::from_secs(10);

/// The environment variable through which a front-end hands its granted claim to the program it executes.
pub const HANDOVER: &str = "HOST_MEMORY_CLAIM";

/// A granted claim as a front-end hands it on.
#[derive(Debug, Serialize, Deserialize)]
pub struct Handover {
    pub claim_id: String,
    pub memory_bytes: u64,
    pub state_dir: PathBuf,
}
impl Handover {
    pub fn of_environment() -> Result<Self, String> {
        let text = std::env::var(HANDOVER).map_err(|_| format!("{HANDOVER} is not set"))?;
        serde_json::from_str(&text).map_err(|e| format!("{HANDOVER}: {e}"))
    }
}

/// Where a waiting claim reports its wait: the GPU place its holder has been told to prepare for.
pub trait PreparationWait {
    /// Why preparation waits, or an empty reason once it no longer does. `parked` holds only while a large
    /// claim waits, in a process that holds nothing else.
    fn preparation_wait(&mut self, reason: &str, parked: bool) -> Result<(), String>;
}

/// A claim acquired without a GPU place reports its wait to nobody.
pub struct Unplaced;
impl PreparationWait for Unplaced {
    fn preparation_wait(&mut self, _reason: &str, _parked: bool) -> Result<(), String> {
        Ok(())
    }
}

pub struct HostMemoryClaim {
    client: Client,
    id: String,
    bytes: u64,
    label: String,
    priority: i8,
    purpose: Option<Purpose>,
    gpu_place_handle: Option<String>,
    owner: u32,
    attempted: bool,
    checked: bool,
    granted: bool,
    released: bool,
    /// Fixed when the claim's final cleanup begins; every later cleanup step spends what remains of it, and no
    /// answer clears or renews it.
    cleanup: Option<Deadline>,
}
/// Whether a health answer proves host-memory protocol 1: `Some(true)` if it does, `Some(false)` if it
/// explicitly lacks protocol 1, and `None` if an older brief reply omitted `host_memory` and named no capability
/// that implies it.
fn host_memory_supported(health: &Value) -> Option<bool> {
    if health["host_memory"]["protocol"] == 1 {
        return Some(true);
    }
    if health.get("host_memory").is_some() {
        return Some(false);
    }
    if health["capabilities"]
        .as_array()
        .is_some_and(|caps| caps.iter().any(|cap| cap == "transfer"))
    {
        return Some(true);
    }
    None
}

impl HostMemoryClaim {
    /// `purpose` none is unknown, what every gen-16 client declares.
    pub fn new(
        client: Client,
        bytes: u64,
        label: String,
        priority: i8,
        purpose: Option<Purpose>,
    ) -> Result<Self, String> {
        if bytes == 0 {
            return Err("host memory claim must be positive bytes".into());
        }
        if std::env::var_os("COMPILE_QUEUE_JOB").is_some() {
            return Err(
                "compilations cannot acquire preparation RAM or wait for another admission".into(),
            );
        }
        let id = std::fs::read_to_string("/proc/sys/kernel/random/uuid")
            .map_err(|e| e.to_string())?
            .trim()
            .to_owned();
        Ok(Self {
            client,
            id,
            bytes,
            label: label.chars().take(200).collect(),
            priority,
            purpose,
            gpu_place_handle: None,
            owner: std::process::id(),
            attempted: false,
            checked: false,
            granted: false,
            released: false,
            cleanup: None,
        })
    }
    /// The granted claim a front-end handed on, now held by this process: checked to be granted, owned by
    /// this process and of the stated bytes.
    pub async fn inherited(handover: &Handover) -> Result<Self, Failure> {
        let client = Client::new(&handover.state_dir)?;
        let status = client
            .request(
                json!({"op":"host_memory_status","claim_id":handover.claim_id}),
                Deadline::snapshot(),
            )
            .await?;
        let own = std::process::id();
        if status["state"] != "granted"
            || status["owner_pid"] != own
            || status["memory_bytes"] != handover.memory_bytes
        {
            return Err(Failure::Refused(format!(
                "inherited host memory claim {} is not a granted claim of {} bytes owned by pid {own}: {status}",
                handover.claim_id, handover.memory_bytes
            )));
        }
        Ok(Self {
            client,
            id: handover.claim_id.clone(),
            bytes: handover.memory_bytes,
            label: status["label"].as_str().unwrap_or("").to_owned(),
            priority: super::party::priority(&status).map_err(Failure::Refused)?,
            purpose: serde_json::from_value(status["purpose"].clone())
                .map_err(|e| Failure::Refused(e.to_string()))?,
            gpu_place_handle: status["gpu_place_handle"].as_str().map(str::to_owned),
            owner: own,
            attempted: true,
            checked: true,
            granted: true,
            released: false,
            cleanup: None,
        })
    }
    /// What a front-end hands to the program it executes.
    pub fn handover(&self) -> Handover {
        Handover {
            claim_id: self.id.clone(),
            memory_bytes: self.bytes,
            state_dir: self.client.state().to_owned(),
        }
    }
    /// Gives the claim to `pid`, a live descendant of this process that owns no claim. The service saves the
    /// transfer before it answers, and answers a resent transfer again, so a reply lost to a restart is safe.
    /// This process holds the claim no longer. Its capability probe and the transfer share one snapshot deadline.
    pub async fn transfer(&mut self, pid: u32) -> Result<(), Failure> {
        self.check().map_err(Failure::Invalid)?;
        let birth = crate::procs::started(pid)
            .ok_or_else(|| Failure::Invalid(format!("transfer target {pid} is gone")))?;
        let deadline = Deadline::snapshot();
        self.client.require(&["transfer"], deadline).await?;
        self.client
            .request(
                json!({"op":"host_memory_transfer","claim_id":self.id,"to":{"pid":pid,"birth":birth}}),
                deadline,
            )
            .await?;
        self.owner = pid;
        Ok(())
    }
    pub fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    /// Attaches the verified GPU place handle from `GPU_QUEUE_PLACE` so a `GpuPlace` claim
    /// (`<= LARGE_REQUEST`) takes the `Class::Gpu` fast-lane.
    pub fn with_gpu_place_handle(mut self, handle: Option<String>) -> Self {
        self.gpu_place_handle = handle.filter(|h| !h.trim().is_empty());
        self
    }
    /// The claim's declaration under `op`: one of the acquisition operations.
    fn declaration(&self, op: &str) -> Value {
        let mut value = json!({"op":op,"claim_id":self.id,"memory_bytes":self.bytes,"label":self.label,
            "priority":self.priority,"purpose":self.purpose});
        if let Some(handle) = &self.gpu_place_handle {
            value["gpu_place_handle"] = json!(handle);
        }
        value
    }
    fn check(&self) -> Result<(), String> {
        if self.owner != std::process::id() {
            return Err("only the original process may operate its host memory claim".into());
        }
        if self.released {
            return Err("host memory claim was already released".into());
        }
        Ok(())
    }
    /// Checks that the service offers every capability in `required` and host-memory protocol 1, in one brief
    /// health exchange. A later `acquire` needs no second health check.
    pub async fn require(&mut self, required: &[&str], deadline: Deadline) -> Result<Value, Failure> {
        let health = self.client.require(required, deadline).await?;
        self.verify_host_memory(&health, deadline).await?;
        Ok(health)
    }
    async fn verify_host_memory(&mut self, health: &Value, deadline: Deadline) -> Result<(), Failure> {
        let supported = match host_memory_supported(health) {
            Some(supported) => supported,
            None => self.client.health(deadline).await?["host_memory"]["protocol"] == 1,
        };
        if !supported {
            return Err(Failure::Refused(
                "native daemon does not support host memory admission; use the updated service"
                    .into(),
            ));
        }
        self.checked = true;
        Ok(())
    }
    /// Registers the claim without waiting for it; the answer carries the
    /// daemon's warnings about the request.
    pub async fn register(&mut self) -> Result<Value, Failure> {
        self.check().map_err(Failure::Invalid)?;
        self.attempted = true;
        self.client
            .request(self.declaration("host_memory_register"), Deadline::snapshot())
            .await
    }
    /// Returns once the daemon grants the claim. Call before allocating
    /// preparation inputs; the daemon answers, the claim never polls. `cancel` ends the capability check and
    /// the wait; the claim stays registered for its owner's cleanup.
    pub async fn acquire(&mut self, cancel: &CancelToken) -> Result<(), Failure> {
        self.check().map_err(Failure::Invalid)?;
        if !self.checked {
            let deadline = Deadline::snapshot();
            let health = cancel
                .or_cancelled(self.client.brief_health(deadline))
                .await?;
            cancel
                .or_cancelled(self.verify_host_memory(&health, deadline))
                .await?;
        }
        self.attempted = true;
        // Every reissue carries the whole declaration from this owner, as the daemon requires of a replay.
        let status = self
            .client
            .waiting(self.declaration("host_memory_wait"), cancel)
            .await?;
        if status["state"] != "granted" {
            return Err(Failure::Refused(
                status["error"]
                    .as_str()
                    .unwrap_or("host memory admission failed")
                    .into(),
            ));
        }
        self.granted = true;
        Ok(())
    }
    /// A front-end's acquisition: reports the claim's wait to `place` (parked only for a large claim), waits
    /// for the grant as `acquire` does, and reports that preparation no longer waits. Lines the place has not
    /// read stay its own. A place that fails ends the acquisition as a refusal; its holder reads the place's
    /// own failure.
    pub async fn acquire_reporting(
        &mut self,
        place: &mut dyn PreparationWait,
        cancel: &CancelToken,
    ) -> Result<(), Failure> {
        place
            .preparation_wait(
                &format!("waiting for host memory: {} bytes", self.bytes),
                self.bytes > LARGE_REQUEST,
            )
            .map_err(Failure::Refused)?;
        self.acquire(cancel).await?;
        place.preparation_wait("", false).map_err(Failure::Refused)
    }
    pub async fn track_worker(&self, pid: u32) -> Result<(), Failure> {
        self.check().map_err(Failure::Invalid)?;
        if !self.granted {
            return Err(Failure::Invalid(
                "acquire host memory before registering workers".into(),
            ));
        }
        self.client
            .request(
                json!({"op":"host_memory_track","claim_id":self.id,"worker_pid":pid}),
                Deadline::snapshot(),
            )
            .await?;
        Ok(())
    }
    /// Monotonically shrinks this granted claim's active reservation to its live allocated memory plus
    /// `headroom_bytes`, freeing unused reservation immediately for compiles and waiting claims while keeping
    /// the original declaration intact for reporting.
    pub async fn settle(&self, headroom_bytes: u64) -> Result<Value, Failure> {
        self.check().map_err(Failure::Invalid)?;
        if !self.granted {
            return Err(Failure::Invalid(
                "acquire host memory before settling its reservation".into(),
            ));
        }
        self.client
            .request(
                json!({"op":"host_memory_settle","claim_id":self.id,"headroom_bytes":headroom_bytes}),
                Deadline::snapshot(),
            )
            .await
    }
    /// Releases the claim with this process's final high-water mark. The answer carries what admission
    /// observed of the claim; a claim never registered has none. The release begins the claim's final cleanup
    /// and spends its one cleanup deadline. No answer, granted or refused, clears or renews that deadline: a
    /// later release and the abandon of the dropped claim spend what remains of it, and nothing is sent once
    /// it has passed.
    pub async fn release(&mut self) -> Result<Option<Value>, Failure> {
        if self.released {
            return Ok(None);
        }
        self.check().map_err(Failure::Invalid)?;
        let mut answer = None;
        if self.attempted {
            let deadline = self.cleanup();
            answer = Some(
                self.client
                    .request(
                        json!({"op":"host_memory_release","claim_id":self.id,
                        "high_water_bytes":crate::procs::high_water(std::process::id())}),
                        deadline,
                    )
                    .await?,
            );
        }
        self.released = true;
        Ok(answer)
    }
    /// The claim's cleanup deadline, fixed by the first cleanup step that asks for it and never renewed.
    fn cleanup(&mut self) -> Deadline {
        *self
            .cleanup
            .get_or_insert_with(|| Deadline::after(CLEANUP_PATIENCE))
    }
}
impl Drop for HostMemoryClaim {
    /// A dropped claim the service still holds is abandoned, which marks it retiring; the service still waits
    /// for its registered workers. The abandon runs on the synchronous facade within what remains of the
    /// cleanup deadline, so nothing is sent once it has passed, and the claim and its error are logged once.
    fn drop(&mut self) {
        if self.owner == std::process::id() && self.attempted && !self.released {
            let client = self.client.clone();
            let abandon = json!({"op":"host_memory_abandon","claim_id":self.id});
            let deadline = self.cleanup();
            let abandoned = blocking(async move { client.request(abandon, deadline).await })
                .and_then(|answer| answer.map_err(|failure| failure.to_string()));
            if let Err(error) = abandoned {
                eprintln!(
                    "host memory claim {} remains bound to its process lifetime: {error}",
                    self.id
                );
            }
        }
    }
}

/// The environment variable through which a front-end hands its protection to the program it executes.
pub const PROTECTION_HANDOVER: &str = "HOST_MEMORY_PROTECTION";

/// A protection as a front-end hands it on.
#[derive(Debug, Serialize, Deserialize)]
pub struct ProtectionHandover {
    pub protection_id: String,
    pub state_dir: PathBuf,
}
impl ProtectionHandover {
    pub fn of_environment() -> Result<Self, String> {
        let text = std::env::var(PROTECTION_HANDOVER).map_err(|_| format!("{PROTECTION_HANDOVER} is not set"))?;
        serde_json::from_str(&text).map_err(|e| format!("{PROTECTION_HANDOVER}: {e}"))
    }
}

/// This process's protection from the host running out of memory (`super::protection`): it reserves nothing and
/// is answered at once. While it lives the compile service ends its own compiles before available memory runs out,
/// and the host's OOM killer takes compiles first. It ends at `release` or when this process exits.
pub struct HostMemoryProtection {
    client: Client,
    state: PathBuf,
    id: String,
    label: String,
    protected: bool,
}
impl HostMemoryProtection {
    pub fn new(state: &std::path::Path, label: String) -> Result<Self, Failure> {
        let id = std::fs::read_to_string("/proc/sys/kernel/random/uuid")
            .map_err(|e| Failure::Invalid(e.to_string()))?
            .trim()
            .to_owned();
        Ok(Self { client: Client::new(state)?, state: state.to_owned(), id, label: label.chars().take(200).collect(), protected: false })
    }
    /// The protection a front-end handed to this process, now held by it: registering it again from its owner
    /// answers its status, which another process is refused.
    pub async fn inherited(handover: &ProtectionHandover) -> Result<Self, Failure> {
        let mut protection = Self {
            client: Client::new(&handover.state_dir)?,
            state: handover.state_dir.clone(),
            id: handover.protection_id.clone(),
            label: String::new(),
            protected: false,
        };
        let status = protection.protect().await?;
        protection.label = status["label"].as_str().unwrap_or("").to_owned();
        Ok(protection)
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    /// What a front-end hands to the program it executes.
    pub fn handover(&self) -> ProtectionHandover {
        ProtectionHandover { protection_id: self.id.clone(), state_dir: self.state.clone() }
    }
    /// Registers the protection; a compile service without the `oom_protection` capability is unavailable.
    pub async fn protect(&mut self) -> Result<Value, Failure> {
        self.client.require(&["oom_protection"], Deadline::snapshot()).await?;
        let status = self
            .client
            .request(json!({"op":"host_memory_protect","protection_id":self.id,"label":self.label}), Deadline::snapshot())
            .await?;
        self.protected = true;
        Ok(status)
    }
    /// Ends the protection; idempotent.
    pub async fn release(&mut self) -> Result<(), Failure> {
        if self.protected {
            self.client
                .request(json!({"op":"host_memory_unprotect","protection_id":self.id}), Deadline::after(CLEANUP_PATIENCE))
                .await?;
            self.protected = false;
        }
        Ok(())
    }
}

/// A short-lived host-exclusive window (`super::exclusivity`): while held, the compile service starts no new
/// compiles or host-memory grants, freezes running compile cells (or stops unconfined compiles), and pauses other
/// granted host-memory claim trees. Ends on `release`, owner exit, or `max_secs`.
pub struct HostExclusivity {
    client: Client,
    id: String,
    label: String,
    max_secs: f64,
    held: bool,
    checked: bool,
}
impl HostExclusivity {
    pub fn new(state: &std::path::Path, label: String, max_secs: f64) -> Result<Self, Failure> {
        if !max_secs.is_finite() || max_secs <= 0.0 || max_secs > super::exclusivity::MAX_HOLD_SECS {
            return Err(Failure::Invalid(format!(
                "host exclusivity max_secs must be positive and at most {} s",
                super::exclusivity::MAX_HOLD_SECS
            )));
        }
        let id = std::fs::read_to_string("/proc/sys/kernel/random/uuid")
            .map_err(|e| Failure::Invalid(e.to_string()))?
            .trim()
            .to_owned();
        Ok(Self {
            client: Client::new(state)?,
            id,
            label: label.chars().take(200).collect(),
            max_secs,
            held: false,
            checked: false,
        })
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    /// Acquires host exclusivity, waiting if another process currently holds it; requires the
    /// `host_exclusivity` capability.
    pub async fn acquire(&mut self, cancel: &CancelToken) -> Result<Value, Failure> {
        if !self.checked {
            cancel
                .or_cancelled(self.client.require(&[super::exclusivity::CAPABILITY], Deadline::snapshot()))
                .await?;
            self.checked = true;
        }
        let status = self
            .client
            .waiting(
                json!({
                    "op": "host_exclusive_acquire",
                    "exclusivity_id": self.id,
                    "label": self.label,
                    "max_secs": self.max_secs,
                }),
                cancel,
            )
            .await?;
        if status["exclusive"] != true {
            return Err(Failure::Refused("host exclusivity acquisition failed".into()));
        }
        self.held = true;
        Ok(status)
    }
    /// Releases host exclusivity, thawing frozen compiles and resuming paused processes; idempotent.
    pub async fn release(&mut self) -> Result<(), Failure> {
        if self.held {
            self.client
                .request(
                    json!({"op": "host_exclusive_release", "exclusivity_id": self.id}),
                    Deadline::after(CLEANUP_PATIENCE),
                )
                .await?;
            self.held = false;
        }
        Ok(())
    }
}
impl Drop for HostExclusivity {
    fn drop(&mut self) {
        if self.held {
            let client = self.client.clone();
            let release = json!({"op": "host_exclusive_release", "exclusivity_id": self.id});
            let deadline = Deadline::after(std::time::Duration::from_secs(2));
            let _ = blocking(async move { client.request(release, deadline).await });
            self.held = false;
        }
    }
}

const MUX_SOURCE: &str = "compile-queue";
const MUX_OPERATION: &str = "host_memory_mux";
const MUX_PROTOCOL_LIMIT: usize = 16 * 1024 * 1024;
const MUX_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const MUX_COMMAND_TIMEOUT: Duration = Duration::from_secs(60);
const MUX_POLL_SLICE_MS: i32 = 50;

fn mux_unavailable(reason: impl Into<String>) -> Failure {
    Failure::Unavailable(Outage::new(MUX_SOURCE, MUX_OPERATION, reason))
}

fn verify_peer_uid(fd: RawFd) -> Result<(), Failure> {
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(mux_unavailable(format!(
            "SO_PEERCRED failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    if cred.uid != unsafe { libc::getuid() } {
        return Err(mux_unavailable(
            "compile-queue daemon belongs to another user",
        ));
    }
    Ok(())
}

fn send_all_nosignal(fd: RawFd, bytes: &[u8], timeout: Duration) -> Result<(), Failure> {
    let deadline = Instant::now() + timeout;
    let mut written = 0usize;
    while written < bytes.len() {
        let slice = &bytes[written..];
        let rc = unsafe {
            libc::send(
                fd,
                slice.as_ptr().cast(),
                slice.len(),
                libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT,
            )
        };
        if rc > 0 {
            written += rc as usize;
            continue;
        }
        if rc == 0 {
            return Err(mux_unavailable(
                "compile-queue closed host_memory_mux during write",
            ));
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EAGAIN) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(mux_unavailable("timed out writing to host_memory_mux"));
                }
                let wait_ms = remaining.as_millis().min(i32::MAX as u128).max(1) as i32;
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLOUT,
                    revents: 0,
                };
                let polled = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
                if polled < 0 {
                    let poll_err = std::io::Error::last_os_error();
                    if poll_err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(mux_unavailable(format!(
                        "host_memory_mux poll failed: {poll_err}"
                    )));
                }
                if polled == 0 {
                    return Err(mux_unavailable("timed out writing to host_memory_mux"));
                }
                if pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                    return Err(mux_unavailable(
                        "host_memory_mux socket closed during write",
                    ));
                }
            }
            _ => {
                return Err(mux_unavailable(format!(
                    "host_memory_mux write failed: {err}"
                )))
            }
        }
    }
    Ok(())
}

fn recv_exact(
    fd: RawFd,
    out: &mut Vec<u8>,
    count: usize,
    deadline: Instant,
) -> Result<(), Failure> {
    let mut rem = count;
    while rem > 0 {
        let start = out.len();
        out.resize(start + rem, 0);
        let rc = unsafe {
            libc::recv(
                fd,
                out[start..].as_mut_ptr().cast(),
                rem,
                libc::MSG_DONTWAIT,
            )
        };
        if rc > 0 {
            let n = rc as usize;
            out.truncate(start + n);
            rem -= n;
            continue;
        }
        out.truncate(start);
        if rc == 0 {
            return Err(mux_unavailable("compile-queue closed host_memory_mux"));
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EAGAIN) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(mux_unavailable("timed out reading from host_memory_mux"));
                }
                let wait_ms = remaining
                    .as_millis()
                    .min(MUX_POLL_SLICE_MS as u128)
                    .max(1) as i32;
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let polled = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
                if polled < 0 {
                    let poll_err = std::io::Error::last_os_error();
                    if poll_err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(mux_unavailable(format!(
                        "host_memory_mux poll failed: {poll_err}"
                    )));
                }
            }
            _ => {
                return Err(mux_unavailable(format!(
                    "host_memory_mux read failed: {err}"
                )))
            }
        }
    }
    Ok(())
}

/// Persistent blocking client for `compile-queue`'s `host_memory_mux` stream. One orchestrator
/// connection holds any number of pending or granted-handoff claims, receives asynchronous
/// `granted`/`failed` events, and transfers granted claims to spawned descendant workers.
pub struct HostClaimMux {
    stream: UnixStream,
    state_dir: PathBuf,
    pending_events: VecDeque<Value>,
}

impl HostClaimMux {
    pub fn connect(state_dir: &Path) -> Result<Self, Failure> {
        let canonical = std::fs::canonicalize(state_dir).map_err(|e| {
            mux_unavailable(format!(
                "compile-queue state dir {}: {e}",
                state_dir.display()
            ))
        })?;
        let addr = super::endpoint(&canonical).map_err(mux_unavailable)?;
        let mut attempts = 0u32;
        let stream = loop {
            match UnixStream::connect_addr(&addr) {
                Ok(stream) => break stream,
                Err(e)
                    if matches!(e.raw_os_error(), Some(libc::EAGAIN | libc::EINTR))
                        && attempts < 5 =>
                {
                    attempts += 1;
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(e) => {
                    return Err(mux_unavailable(format!(
                        "cannot connect to compile-queue for {}: {e}",
                        canonical.display()
                    )));
                }
            }
        };
        verify_peer_uid(stream.as_raw_fd())?;
        let mux = Self {
            stream,
            state_dir: canonical,
            pending_events: VecDeque::new(),
        };
        mux.write_json(
            &json!({"protocol": 1, "op": "host_memory_mux"}),
            MUX_HANDSHAKE_TIMEOUT,
        )?;
        let reply = mux.read_reply_line(Instant::now() + MUX_HANDSHAKE_TIMEOUT)?;
        let proto_ok = reply
            .get("value")
            .and_then(|v| v.get("protocol"))
            .and_then(Value::as_u64)
            == Some(1);
        if reply.get("ok").and_then(Value::as_bool) != Some(true) || !proto_ok {
            let reason = reply
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("compile-queue does not support host_memory_mux protocol 1");
            return Err(mux_unavailable(reason));
        }
        Ok(mux)
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    pub fn fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }

    pub fn close(self) {
        drop(self.stream);
    }

    pub fn inherited_close(self) {
        let Self {
            stream,
            state_dir,
            pending_events,
        } = self;
        drop(state_dir);
        drop(pending_events);
        let fd = stream.as_raw_fd();
        unsafe {
            libc::close(fd);
        }
        std::mem::forget(stream);
    }

    fn write_json(&self, value: &Value, timeout: Duration) -> Result<(), Failure> {
        let mut encoded = serde_json::to_vec(value)
            .map_err(|e| Failure::Invalid(format!("host_memory_mux encode failed: {e}")))?;
        encoded.push(b'\n');
        send_all_nosignal(self.stream.as_raw_fd(), &encoded, timeout)
    }

    /// Reads exactly one newline-delimited JSON line without consuming bytes past `\n` from the
    /// kernel socket buffer, so external `poll`/`select` on `self.fd()` still sees queued events.
    fn read_json_line(
        &self,
        token: Option<&CancelToken>,
        timeout: Option<Duration>,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<Value>, Failure> {
        let fd = self.stream.as_raw_fd();
        let wait_deadline = timeout.map(|limit| Instant::now() + limit);
        let mut line = Vec::new();
        let mut line_deadline: Option<Instant> = None;
        let mut peek_buf = [0u8; 4096];
        loop {
            if token.is_some_and(CancelToken::cancelled) {
                return Err(Failure::Cancelled);
            }
            check().map_err(Failure::Refused)?;

            let poll_ms = if !line.is_empty() {
                let deadline = *line_deadline.get_or_insert_with(|| Instant::now() + MUX_COMMAND_TIMEOUT);
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(mux_unavailable("timed out reading host_memory_mux line"));
                }
                remaining
                    .as_millis()
                    .min(MUX_POLL_SLICE_MS as u128)
                    .max(1) as i32
            } else if let Some(deadline) = wait_deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    0
                } else {
                    remaining
                        .as_millis()
                        .min(MUX_POLL_SLICE_MS as u128)
                        .max(1) as i32
                }
            } else {
                MUX_POLL_SLICE_MS
            };

            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let polled = unsafe { libc::poll(&mut pfd, 1, poll_ms) };
            if polled < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(mux_unavailable(format!("host_memory_mux poll failed: {err}")));
            }
            if polled == 0 {
                if line.is_empty()
                    && wait_deadline.is_some_and(|deadline| Instant::now() >= deadline)
                {
                    return Ok(None);
                }
                continue;
            }
            if pfd.revents & libc::POLLNVAL != 0 {
                return Err(mux_unavailable(
                    "host_memory_mux socket descriptor is invalid",
                ));
            }

            let peeked = unsafe {
                libc::recv(
                    fd,
                    peek_buf.as_mut_ptr().cast(),
                    peek_buf.len(),
                    libc::MSG_PEEK | libc::MSG_DONTWAIT,
                )
            };
            if peeked == 0 {
                return Err(mux_unavailable("compile-queue closed host_memory_mux"));
            }
            if peeked < 0 {
                let err = std::io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(libc::EINTR) => continue,
                    Some(libc::EAGAIN) => {
                        if line.is_empty()
                            && wait_deadline.is_some_and(|deadline| Instant::now() >= deadline)
                        {
                            return Ok(None);
                        }
                        continue;
                    }
                    _ => {
                        return Err(mux_unavailable(format!(
                            "host_memory_mux read failed: {err}"
                        )))
                    }
                }
            }

            let available = peeked as usize;
            let active_deadline =
                *line_deadline.get_or_insert_with(|| Instant::now() + MUX_COMMAND_TIMEOUT);
            if let Some(pos) = peek_buf[..available].iter().position(|&b| b == b'\n') {
                let take = pos + 1;
                if line.len() + take > MUX_PROTOCOL_LIMIT {
                    return Err(mux_unavailable("host_memory_mux line exceeds 16 MiB limit"));
                }
                recv_exact(fd, &mut line, take, active_deadline)?;
                let value: Value = serde_json::from_slice(&line).map_err(|e| {
                    mux_unavailable(format!("invalid host_memory_mux JSON: {e}"))
                })?;
                return Ok(Some(value));
            }

            if line.len() + available > MUX_PROTOCOL_LIMIT {
                return Err(mux_unavailable("host_memory_mux line exceeds 16 MiB limit"));
            }
            recv_exact(fd, &mut line, available, active_deadline)?;
        }
    }

    fn read_reply_line(&self, deadline: Instant) -> Result<Value, Failure> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        self.read_json_line(None, Some(remaining), &|| Ok(()))?
            .ok_or_else(|| mux_unavailable("timed out waiting for host_memory_mux reply"))
    }

    pub fn register(
        &mut self,
        claim_id: Option<String>,
        memory_bytes: u64,
        label: &str,
        priority: i8,
        purpose: Option<Purpose>,
        gpu_place_handle: Option<&str>,
    ) -> Result<String, Failure> {
        if memory_bytes == 0 {
            return Err(Failure::Invalid(
                "host memory claim must be positive bytes".into(),
            ));
        }
        let id = match claim_id {
            Some(id) if !id.is_empty() => id,
            Some(_) => return Err(Failure::Invalid("claim_id must not be empty".into())),
            None => std::fs::read_to_string("/proc/sys/kernel/random/uuid")
                .map_err(|e| Failure::Invalid(e.to_string()))?
                .trim()
                .to_owned(),
        };
        let mut req = json!({
            "op": "register",
            "claim_id": id,
            "memory_bytes": memory_bytes,
            "label": label.chars().take(200).collect::<String>(),
            "priority": priority,
            "purpose": purpose,
        });
        if let Some(handle) = gpu_place_handle {
            req["gpu_place_handle"] = json!(handle);
        }
        self.write_json(&req, MUX_COMMAND_TIMEOUT)?;
        let deadline = Instant::now() + MUX_COMMAND_TIMEOUT;
        loop {
            let value = self.read_reply_line(deadline)?;
            match value.get("event").and_then(Value::as_str) {
                Some("registered")
                    if value.get("claim_id").and_then(Value::as_str) == Some(id.as_str()) =>
                {
                    return Ok(id);
                }
                Some("error")
                    if value.get("claim_id").and_then(Value::as_str) == Some(id.as_str())
                        || value
                            .get("claim_id")
                            .and_then(Value::as_str)
                            .map_or(true, str::is_empty) =>
                {
                    return Err(Failure::Refused(
                        value["error"]
                            .as_str()
                            .unwrap_or("host_memory_mux register failed")
                            .into(),
                    ));
                }
                _ => self.pending_events.push_back(value),
            }
        }
    }

    pub fn cancel(&mut self, claim_id: &str) -> Result<(), Failure> {
        if claim_id.is_empty() {
            return Err(Failure::Invalid("claim_id must not be empty".into()));
        }
        self.write_json(
            &json!({"op": "cancel", "claim_id": claim_id}),
            MUX_COMMAND_TIMEOUT,
        )?;
        let deadline = Instant::now() + MUX_COMMAND_TIMEOUT;
        loop {
            let value = self.read_reply_line(deadline)?;
            match value.get("event").and_then(Value::as_str) {
                Some("cancelled")
                    if value.get("claim_id").and_then(Value::as_str) == Some(claim_id) =>
                {
                    self.pending_events
                        .retain(|ev| ev.get("claim_id").and_then(Value::as_str) != Some(claim_id));
                    return Ok(());
                }
                Some("error")
                    if value.get("claim_id").and_then(Value::as_str) == Some(claim_id)
                        || value
                            .get("claim_id")
                            .and_then(Value::as_str)
                            .map_or(true, str::is_empty) =>
                {
                    return Err(Failure::Refused(
                        value["error"]
                            .as_str()
                            .unwrap_or("host_memory_mux cancel failed")
                            .into(),
                    ));
                }
                _ => {
                    if value.get("claim_id").and_then(Value::as_str) != Some(claim_id) {
                        self.pending_events.push_back(value);
                    }
                }
            }
        }
    }

    pub fn next_event(
        &mut self,
        token: Option<&CancelToken>,
        timeout: Option<Duration>,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<Value>, Failure> {
        if token.is_some_and(CancelToken::cancelled) {
            return Err(Failure::Cancelled);
        }
        check().map_err(Failure::Refused)?;
        if let Some(event) = self.pending_events.pop_front() {
            return Ok(Some(event));
        }
        self.read_json_line(token, timeout, check)
    }

    pub fn transfer(&mut self, claim_id: &str, pid: u32) -> Result<Handover, Failure> {
        if claim_id.is_empty() {
            return Err(Failure::Invalid("claim_id must not be empty".into()));
        }
        let birth = crate::procs::started(pid)
            .ok_or_else(|| Failure::Invalid(format!("transfer target {pid} is gone")))?;
        self.write_json(
            &json!({
                "op": "transfer",
                "claim_id": claim_id,
                "target_pid": pid,
                "target_birth": birth,
            }),
            MUX_COMMAND_TIMEOUT,
        )?;
        let deadline = Instant::now() + MUX_COMMAND_TIMEOUT;
        loop {
            let value = self.read_reply_line(deadline)?;
            match value.get("event").and_then(Value::as_str) {
                Some("transferred")
                    if value.get("claim_id").and_then(Value::as_str) == Some(claim_id) =>
                {
                    self.pending_events
                        .retain(|ev| ev.get("claim_id").and_then(Value::as_str) != Some(claim_id));
                    let handover: Handover = serde_json::from_value(value["handover"].clone())
                        .map_err(|e| {
                            mux_unavailable(format!("invalid host_memory_mux handover: {e}"))
                        })?;
                    return Ok(handover);
                }
                Some("error")
                    if value.get("claim_id").and_then(Value::as_str) == Some(claim_id)
                        || value
                            .get("claim_id")
                            .and_then(Value::as_str)
                            .map_or(true, str::is_empty) =>
                {
                    return Err(Failure::Refused(
                        value["error"]
                            .as_str()
                            .unwrap_or("host_memory_mux transfer failed")
                            .into(),
                    ));
                }
                _ => self.pending_events.push_back(value),
            }
        }
    }
}
