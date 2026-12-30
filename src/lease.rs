//! Blocking native lease client. This module owns the wire session, not queue
//! policy. A caller receives a typed shutdown notification plus an explicit
//! acknowledgement API. All enforcement remains in the existing daemon engine.
use crate::notices::{Capability, Notice, Notices};
use crate::protocol::{
    CheckpointReport, ClientMsg, DeviceLossReport, JobTiming, LeaseJob, LeaseRequest,
    PendingWorkView, PlaceMuxCmd, PlaceMuxEvent, ProcessIdentity, ReadyFigures, Request,
    ShutdownKind, ShutdownRequest,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub struct Lease {
    owner_pid: u32,
    socket: std::path::PathBuf,
    identity: crate::protocol::Resume,
    retention_supported: bool,
    settle_supported: Arc<AtomicBool>,
    timing_supported: Arc<AtomicBool>,
    cancel_supported: bool,
    writer_fd: RawFd,
    stream: Arc<UnixStream>,
    writer: Arc<Mutex<()>>,
    connected: Arc<AtomicBool>,
    released: Arc<AtomicBool>,
    /// The requests the session's outcome depends on (a failure report, the release or cancellation that ended
    /// it), in order, sent again to a service that went away before handling them.
    decisive: Arc<Mutex<Vec<Request>>>,
    /// The attached service answers the end of a session with every rule the grant broke
    /// (`contract_protocol`); a reattachment, also to an upgraded service, renews it.
    answers_release: Arc<AtomicBool>,
    /// Ends the watcher; set once the release answer arrived or was waited for.
    stop: Arc<AtomicBool>,
    pub pending: Arc<Mutex<Option<ShutdownRequest>>>,
    pub notices: Arc<Mutex<Notices>>,
    watcher: Option<JoinHandle<()>>,
    pub id: u64,
    pub handle: String,
    pub assignment: Option<crate::protocol::GpuAssignment>,
}

/// What a lease update means for the session.
#[derive(Clone, Copy, PartialEq)]
enum Update {
    Notice,
    /// The session's outcome depends on it; a service that went away first hears it again.
    Decisive,
    /// Decisive, and it ends the session.
    Ending,
}

struct ReadStream {
    stream: Arc<UnixStream>,
    prefix: Cursor<Vec<u8>>,
}
impl Read for ReadStream {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let size = self.prefix.read(bytes)?;
        if size > 0 {
            return Ok(size);
        }
        (&*self.stream).read(bytes)
    }
}

fn send(mut stream: &UnixStream, request: &Request) -> Result<(), String> {
    let mut line = serde_json::to_vec(request).map_err(|e| e.to_string())?;
    line.push(b'\n');
    stream.write_all(&line).map_err(|e| e.to_string())
}

enum SessionError {
    Retry(String),
    Refused(String),
    Interrupted(String),
    /// The resuming process gave its place away; the place belongs to this process now.
    Transferred(ProcessIdentity),
    /// gpu-switch revoked an idle-only place while it was preparing or waiting for its grant.
    Revoked(String),
}

impl SessionError {
    fn reason(self) -> String {
        match self {
            Self::Retry(reason)
            | Self::Refused(reason)
            | Self::Interrupted(reason)
            | Self::Revoked(reason) => reason,
            Self::Transferred(owner) => format!("the place was transferred to pid {}", owner.pid),
        }
    }
}

/// Why a lease session ended before its grant.
#[derive(Debug, Clone)]
pub enum PlaceError {
    /// gpu-switch is unreachable, lacks the protocol the request needs, or did not come back within the
    /// reattachment window: an outage of the authority, never a verdict.
    Unavailable(String),
    Refused(String),
    Interrupted(String),
    /// gpu-switch lost a told place and registered it again untold: what was prepared holds no place.
    Lost,
    /// gpu-switch revoked an idle-only place while it was preparing or waiting for its grant.
    Revoked(String),
}

impl PlaceError {
    pub fn reason(&self) -> String {
        match self {
            Self::Unavailable(reason)
            | Self::Refused(reason)
            | Self::Interrupted(reason)
            | Self::Revoked(reason) => reason.clone(),
            Self::Lost => "gpu-switch lost the told place and registered it again untold".into(),
        }
    }
}

impl From<SessionError> for PlaceError {
    fn from(error: SessionError) -> Self {
        match error {
            SessionError::Retry(reason) => Self::Unavailable(reason),
            SessionError::Interrupted(reason) => Self::Interrupted(reason),
            SessionError::Revoked(reason) => Self::Revoked(reason),
            other => Self::Refused(other.reason()),
        }
    }
}

fn read_checked(
    reader: &mut BufReader<ReadStream>,
    line: &mut String,
    check: &impl Fn() -> Result<(), String>,
) -> Result<usize, SessionError> {
    loop {
        check().map_err(SessionError::Interrupted)?;
        match reader.read_line(line) {
            Ok(size) => return Ok(size),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(error) => return Err(SessionError::Retry(error.to_string())),
        }
    }
}

// Match the runner's retained-state reattachment window. No fallback queue and
// no fresh submission are allowed after a grant has been issued.
const RESUME_PATIENCE: Duration = Duration::from_secs(600);
type Opened = (Arc<UnixStream>, BufReader<ReadStream>, LeaseJob, serde_json::Value);

fn open(
    socket: &Path,
    request: &LeaseRequest,
    check: &impl Fn() -> Result<(), String>,
) -> Result<Opened, SessionError> {
    check().map_err(SessionError::Interrupted)?;
    let io = |error: std::io::Error| SessionError::Retry(error.to_string());
    let stream = Arc::new(UnixStream::connect(socket).map_err(io)?);
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .map_err(io)?;
    stream
        .set_write_timeout(Some(Duration::from_secs(1)))
        .map_err(io)?;
    send(&stream, &Request::Lease(request.clone())).map_err(SessionError::Retry)?;
    let mut reader = BufReader::new(ReadStream {
        stream: stream.clone(),
        prefix: Cursor::new(Vec::new()),
    });
    let mut line = String::new();
    if read_checked(&mut reader, &mut line, check)? == 0 {
        return Err(SessionError::Retry(
            "daemon disconnected before lease reply".into(),
        ));
    }
    let reply: serde_json::Value = serde_json::from_str(&line)
        .map_err(|error| SessionError::Refused(format!("invalid lease reply: {error}")))?;
    if reply["ok"] != true {
        return Err(SessionError::Refused(format!(
            "GPU queue refused lease: {}",
            reply["error"]
        )));
    }
    if let Ok(owner) = serde_json::from_value::<ProcessIdentity>(reply["transferred"].clone()) {
        return Err(SessionError::Transferred(owner));
    }
    if let Some(reason) = reply["revoked"].as_str() {
        return Err(SessionError::Revoked(reason.to_owned()));
    }
    if let Some(warning) = reply["warning"].as_str() {
        eprintln!("gpu-queue: warning: {warning}");
    }
    if request.category != crate::protocol::Category::Other && reply["lease_category_protocol"] != 1
    {
        return Err(SessionError::Refused(
            "daemon does not support native lease task categories; upgrade it before using a category".into(),
        ));
    }
    if request.max_runtime_secs.is_some() && reply["lease_runtime_protocol"] != 1 {
        return Err(SessionError::Refused(
            "daemon does not support native lease runtime limits; upgrade it before using a limit"
                .into(),
        ));
    }
    if request.shutdown_grace_secs.is_some() && reply["shutdown_protocol"] != 1 {
        return Err(SessionError::Refused(
            "daemon does not support cooperative shutdown; upgrade it before using this API".into(),
        ));
    }
    let job: LeaseJob = serde_json::from_value(reply["job"].clone())
        .map_err(|error| SessionError::Refused(format!("invalid lease reply: {error}")))?;
    if request.startup.is_some() && job.startup_protocol != 1 {
        return Err(SessionError::Refused("gpu-switch lacks shared GPU startup".into()));
    }
    Ok((stream, reader, job, reply))
}

fn reconnect(
    socket: &Path,
    request: &LeaseRequest,
    check: &impl Fn() -> Result<(), String>,
) -> Result<Opened, SessionError> {
    if request.resume.is_none() {
        return Err(SessionError::Refused("lease reply missing resume token".into()));
    }
    let deadline = Instant::now() + RESUME_PATIENCE;
    let mut wait = Duration::from_millis(50);
    loop {
        check().map_err(SessionError::Interrupted)?;
        // Bound a server that accepts a socket but never replies as well.
        let bounded = || {
            check()?;
            if Instant::now() >= deadline {
                Err("reattachment timed out".into())
            } else {
                Ok(())
            }
        };
        match open(socket, request, &bounded) {
            Ok(opened) => return Ok(opened),
            Err(SessionError::Retry(error)) => {
                if Instant::now() >= deadline {
                    return Err(SessionError::Retry(error));
                }
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_millis(100));
            }
            Err(error) => return Err(error),
        }
    }
}

fn replace(
    stream: &Arc<UnixStream>,
    reader: &mut BufReader<ReadStream>,
    next: Arc<UnixStream>,
    next_reader: BufReader<ReadStream>,
) -> Result<(), String> {
    // Keep the descriptor stable across reconnects so the post-fork child can
    // close its inherited session without locking or releasing the parent grant.
    if unsafe { libc::dup3(next.as_raw_fd(), stream.as_raw_fd(), libc::O_CLOEXEC) } < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    *reader = BufReader::new(ReadStream {
        stream: stream.clone(),
        prefix: Cursor::new(next_reader.buffer().to_vec()),
    });
    Ok(())
}

/// One authenticated owner request that answers with a scalar value in `Reply::message`.
fn owner_update<T: std::str::FromStr>(
    socket: &Path,
    request: &Request,
    what: &str,
) -> Result<T, SessionError> {
    let stream = UnixStream::connect(socket).map_err(|e| SessionError::Retry(e.to_string()))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| SessionError::Retry(e.to_string()))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| SessionError::Retry(e.to_string()))?;
    send(&stream, request).map_err(SessionError::Retry)?;
    let mut reply = String::new();
    let size = BufReader::new(stream)
        .read_line(&mut reply)
        .map_err(|e| SessionError::Retry(e.to_string()))?;
    if size == 0 {
        return Err(SessionError::Retry(format!(
            "daemon disconnected before {what} acknowledgement"
        )));
    }
    let reply: crate::protocol::Reply =
        serde_json::from_str(&reply).map_err(|e| match e.is_eof() {
            true => SessionError::Retry(e.to_string()),
            false => SessionError::Refused(e.to_string()),
        })?;
    if !reply.ok {
        return Err(SessionError::Refused(
            reply.error.unwrap_or_else(|| format!("{what} refused")),
        ));
    }
    reply
        .message
        .ok_or_else(|| SessionError::Refused(format!("{what} acknowledgement missing value")))?
        .parse()
        .map_err(|_| SessionError::Refused(format!("invalid {what} value")))
}

/// Prints a notice the first time the holder hears it.
fn hear(notices: &Mutex<Notices>, notice: Notice, holder: &str) {
    let heard = notices.lock().unwrap_or_else(|e| e.into_inner()).hear(notice, holder);
    heard.into_iter().for_each(|text| eprintln!("{text}"));
}

/// A lease session between its placement and its grant.
struct Session {
    socket: PathBuf,
    request: LeaseRequest,
    stream: Arc<UnixStream>,
    reader: BufReader<ReadStream>,
    job: LeaseJob,
    /// Lines read while waiting for something else, still to be read.
    kept: VecDeque<String>,
    /// gpu-switch told this place to prepare.
    told: bool,
    /// Optional external GPU target hint received on `ClientMsg::Prepare` (or preparation summary).
    prepare_target: Option<crate::protocol::GpuAssignment>,
    /// Why the last preparation report failed.
    failure: Option<PlaceError>,
    /// What a told place last declared, declared again to a gpu-switch that comes back without it.
    waiting: Option<(String, bool)>,
    ready: Option<ReadyFigures>,
    /// What the session heard, and whether every connection could report a card loss.
    notices: Notices,
    /// Cached revocation reason once `ClientMsg::Revoked` has been observed on this session.
    revoked: Option<String>,
}

/// How a reattachment ended.
enum Reattached {
    Attached,
    /// This process had given the place away: it belongs to that process.
    Transferred(ProcessIdentity),
}

impl Session {
    /// Non-blocking inspection of already-buffered and kernel-queued session messages for a `Revoked` notice.
    /// Preserves every non-revocation complete line in `self.kept` and any partial trailing bytes in `self.reader`'s
    /// `prefix`. Does not treat bare EOF as revocation, so daemon restarts still reattach normally.
    fn poll_revoked(&mut self) -> Option<String> {
        if let Some(reason) = &self.revoked {
            return Some(reason.clone());
        }
        for line in &self.kept {
            if let Ok(ClientMsg::Revoked { revoked }) = serde_json::from_str::<ClientMsg>(line) {
                self.revoked = Some(revoked.clone());
                return Some(revoked);
            }
        }
        let mut pending = Vec::new();
        pending.extend_from_slice(self.reader.buffer());
        let dummy = BufReader::new(ReadStream {
            stream: self.stream.clone(),
            prefix: Cursor::new(Vec::new()),
        });
        let old = std::mem::replace(&mut self.reader, dummy);
        let inner = old.into_inner();
        let pos = inner.prefix.position() as usize;
        let slice = inner.prefix.get_ref();
        if pos < slice.len() {
            pending.extend_from_slice(&slice[pos..]);
        }
        drop(inner);

        struct BlockingGuard<'a>(&'a UnixStream);
        impl Drop for BlockingGuard<'_> {
            fn drop(&mut self) {
                let _ = self.0.set_nonblocking(false);
            }
        }
        if self.stream.set_nonblocking(true).is_ok() {
            let _guard = BlockingGuard(&self.stream);
            let mut buf = [0u8; 4096];
            loop {
                match (&*self.stream).read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => pending.extend_from_slice(&buf[..n]),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }

        let mut start = 0usize;
        while let Some(rel) = pending[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel + 1;
            let line = String::from_utf8_lossy(&pending[start..end]).into_owned();
            start = end;
            if let Ok(ClientMsg::Revoked { revoked }) = serde_json::from_str::<ClientMsg>(&line) {
                self.revoked = Some(revoked);
            } else {
                self.kept.push_back(line);
            }
        }
        let tail = pending[start..].to_vec();
        self.reader = BufReader::new(ReadStream {
            stream: self.stream.clone(),
            prefix: Cursor::new(tail),
        });
        self.revoked.clone()
    }

    /// The next line, reattaching across a restart of gpu-switch.
    fn line(&mut self, check: &impl Fn() -> Result<(), String>) -> Result<String, PlaceError> {
        if let Some(line) = self.kept.pop_front() {
            return Ok(line);
        }
        if let Some(reason) = &self.revoked {
            return Err(PlaceError::Revoked(reason.clone()));
        }
        loop {
            let mut line = String::new();
            match read_checked(&mut self.reader, &mut line, check) {
                Ok(0) | Err(SessionError::Retry(_)) => match self.reattach(check)? {
                    Reattached::Attached => continue,
                    Reattached::Transferred(owner) => {
                        return Err(PlaceError::Refused(format!(
                            "the place was transferred to pid {}",
                            owner.pid
                        )))
                    }
                },
                Err(error) => return Err(error.into()),
                Ok(_) => return Ok(line),
            }
        }
    }

    /// Sends `request`, reattaching first if gpu-switch went away; what a told place declared is declared
    /// again by the reattachment itself.
    fn send(&mut self, request: &Request, check: &impl Fn() -> Result<(), String>) -> Result<(), PlaceError> {
        if let Some(reason) = self.poll_revoked() {
            return Err(PlaceError::Revoked(reason));
        }
        match send(&self.stream, request) {
            Ok(()) => Ok(()),
            Err(_) => {
                if let Some(reason) = self.poll_revoked() {
                    return Err(PlaceError::Revoked(reason));
                }
                match self.reattach(check)? {
                    Reattached::Attached => Ok(()),
                    Reattached::Transferred(owner) => Err(PlaceError::Refused(format!(
                        "the place was transferred to pid {}",
                        owner.pid
                    ))),
                }
            }
        }
    }

    /// Resumes the session. A told place that gpu-switch registered again untold is lost; one it kept
    /// declares its wait again, and its `Ready` if gpu-switch did not keep it.
    fn reattach(&mut self, check: &impl Fn() -> Result<(), String>) -> Result<Reattached, PlaceError> {
        let (next, next_reader, job, reply) = match reconnect(&self.socket, &self.request, check) {
            Ok(opened) => opened,
            Err(SessionError::Transferred(owner)) => return Ok(Reattached::Transferred(owner)),
            Err(error) => return Err(error.into()),
        };
        replace(&self.stream, &mut self.reader, next, next_reader).map_err(PlaceError::Unavailable)?;
        self.request.resume = Some(job.resume.clone());
        self.notices.connected(job.device_loss_protocol);
        self.job = job;
        if self.told && reply["reregistered"] == true {
            return Err(PlaceError::Lost);
        }
        if self.prepare_target.is_none() {
            self.prepare_target = reply["preparation"]
                .get("target")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
        }
        let waiting = self.waiting.clone().map(|(reason, parked)| Request::PreparationWait { reason, parked });
        let ready = self
            .ready
            .clone()
            .filter(|_| reply["preparation"]["ready"] != true)
            .map(Request::Ready);
        for request in waiting.iter().chain(ready.iter()) {
            send(&self.stream, request).map_err(PlaceError::Unavailable)?;
        }
        Ok(Reattached::Attached)
    }

    /// A refusal gpu-switch answered on the session.
    fn refusal(line: &str) -> Option<PlaceError> {
        let value: serde_json::Value = serde_json::from_str(line).ok()?;
        (value["ok"] == false).then(|| {
            PlaceError::Refused(value["error"].as_str().unwrap_or("GPU queue refused the request").into())
        })
    }

    /// The granted session becomes the lease its watcher keeps.
    fn lease(
        self,
        notify: impl Fn(ShutdownRequest) + Send + 'static,
        assignment: Option<crate::protocol::GpuAssignment>,
    ) -> Lease {
        let Session {
            socket,
            mut request,
            stream,
            mut reader,
            job,
            notices,
            ..
        } = self;
        let id = job.id;
        let handle = job.handle.clone();
        let cancel_supported = job.cancel_protocol == 1;
        let answers_release = Arc::new(AtomicBool::new(job.contract_protocol == 2));
        let retention_supported = job.vram_retention_protocol == 2;
        let settle_supported = Arc::new(AtomicBool::new(job.vram_settle_protocol == 1));
        let timing_supported = Arc::new(AtomicBool::new(job.timing_protocol == 1));
        let mut line = String::new();
        request.resume.as_mut().expect("resume token").running = true;
        let identity = request.resume.clone().expect("resume token");
        let client_socket = socket.clone();
        let writer_fd = stream.as_raw_fd();
        let writer = Arc::new(Mutex::new(()));
        let connected = Arc::new(AtomicBool::new(true));
        let released = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(Mutex::new(None));
        let notices = Arc::new(Mutex::new(notices));
        let heard = notices.clone();
        let holder = request.label.clone().unwrap_or_else(|| format!("job {}", job.id));
        let stop = Arc::new(AtomicBool::new(false));
        let ending = stop.clone();
        let ended = released.clone();
        let decisive = Arc::new(Mutex::new(Vec::<Request>::new()));
        let decided = decisive.clone();
        let state = pending.clone();
        let watch_stream = stream.clone();
        let watch_writer = writer.clone();
        let watch_connected = connected.clone();
        let answering = answers_release.clone();
        let settling = settle_supported.clone();
        let timing_cap = timing_supported.clone();
        let watcher = std::thread::spawn(move || {
            loop {
                line.clear();
                let check = || {
                    if stop.load(Ordering::Acquire) {
                        Err("lease released".into())
                    } else {
                        Ok(())
                    }
                };
                if read_checked(&mut reader, &mut line, &check).unwrap_or(0) == 0 {
                    watch_connected.store(false, Ordering::Release);
                    // A released session ends at its EOF, unless the service owes it an answer: then the
                    // service went away first, and the resumed one is asked again.
                    if ended.load(Ordering::Acquire) && !answering.load(Ordering::Acquire) {
                        return;
                    }
                    let resumed = reconnect(&socket, &request, &check).map_err(SessionError::reason).and_then(
                        |(next, next_reader, job, _)| {
                            let _guard = watch_writer.lock().unwrap_or_else(|e| e.into_inner());
                            check()?;
                            replace(&watch_stream, &mut reader, next, next_reader)?;
                            answering.store(job.contract_protocol == 2, Ordering::Release);
                            settling.store(job.vram_settle_protocol == 1, Ordering::Release);
                            timing_cap.store(job.timing_protocol == 1, Ordering::Release);
                            heard.lock().unwrap_or_else(|e| e.into_inner()).connected(job.device_loss_protocol);
                            watch_connected.store(true, Ordering::Release);
                            request.resume = Some(job.resume);
                            // The local process is already admitted. Never let a later
                            // reconnect represent it as a fresh queued acquisition.
                            request.resume.as_mut().expect("resume token").running = true;
                            let resent = decided
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .iter()
                                .try_for_each(|request| send(&watch_stream, request));
                            // A connection that took them only in part is ended, so the next read
                            // reattaches and sends them again.
                            if resent.is_err() {
                                let _ = watch_stream.shutdown(std::net::Shutdown::Both);
                            }
                            Ok(())
                        },
                    );
                    match resumed {
                        Ok(()) => continue,
                        Err(_) if ended.load(Ordering::Acquire) => return,
                        Err(reason) => {
                            eprintln!("gpu-queue: GPU queue reattachment failed: {reason}");
                            notify(ShutdownRequest {
                                request_id: "authority-lost".into(),
                                reason: format!("GPU queue reattachment failed: {reason}"),
                                deadline: crate::protocol::now_unix(),
                                permanent: true,
                                handler_started: false,
                                kind: ShutdownKind::Limit,
                                checkpoint_dir: None,
                            });
                            unsafe {
                                libc::kill(std::process::id() as i32, libc::SIGTERM);
                            }
                            return;
                        }
                    }
                }
                match serde_json::from_str::<ClientMsg>(&line) {
                    Ok(ClientMsg::Shutdown { shutdown }) => {
                        let mut pending = state.lock().unwrap_or_else(|e| e.into_inner());
                        let duplicate =
                            pending.as_ref().is_some_and(|request: &ShutdownRequest| {
                                request.request_id == shutdown.request_id
                            });
                        *pending = Some(shutdown.clone());
                        drop(pending);
                        // Replaying a retained request must not interrupt its own
                        // checkpoint callback or start a second callback.
                        if !duplicate {
                            notify(shutdown);
                        }
                    }
                    Ok(ClientMsg::Signal { signal }) => unsafe {
                        libc::kill(std::process::id() as i32, signal.number());
                    },
                    Ok(ClientMsg::Violation { violation }) => {
                        hear(&heard, Notice::Violation(violation), &holder);
                    }
                    Ok(ClientMsg::DeviceLost { device_lost }) => {
                        hear(&heard, Notice::DeviceLost(device_lost), &holder);
                    }
                    // The final report: what it carries is printed once, also if its notice was heard first.
                    Ok(ClientMsg::Violations { violations, device_lost, telemetry, timing }) => {
                        let notices = violations.into_iter().map(Notice::Violation);
                        for notice in notices.chain(device_lost.map(Notice::DeviceLost)) {
                            hear(&heard, notice, &holder);
                        }
                        let mut guard = heard.lock().unwrap_or_else(|e| e.into_inner());
                        guard.telemetry = telemetry;
                        guard.timing = timing;
                        return;
                    }
                    _ => {}
                }
            }
        });
        Lease {
            owner_pid: std::process::id(),
            socket: client_socket,
            identity,
            retention_supported,
            settle_supported,
            timing_supported,
            cancel_supported,
            writer_fd,
            stream,
            writer,
            connected,
            released,
            decisive,
            answers_release,
            stop: ending,
            pending,
            notices,
            watcher: Some(watcher),
            id,
            handle,
            assignment,
        }
    }
}


/// Placed in the line, not yet told to prepare.
pub struct Placed(Session);

/// Told to prepare (a place), or ready on arrival.
pub struct Told(Session);

/// A told place handed to another process across an exec or a fork: its session descriptor, which stays
/// open without close-on-exec, and the bytes read from it but not consumed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaceHandover {
    pub fd: RawFd,
    pub socket: PathBuf,
    pub job: LeaseJob,
    pub request: LeaseRequest,
    pub unread: Vec<u8>,
    /// The session's capability history, which the inheriting process's notices continue. A hand-over that carries
    /// none, written by a `gpu-run` that kept none, is unreported.
    #[serde(default)]
    pub capability: Capability,
    /// Optional external GPU target hint assigned when external lookahead woke this place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<crate::protocol::GpuAssignment>,
}

/// The environment variable through which `gpu-run place` hands its told place to the program it executes.
pub const PLACE_HANDOVER: &str = "GPU_QUEUE_PLACE";

impl Placed {
    /// Waits until gpu-switch tells the place to prepare, reporting each change of its waiting reason. An
    /// entry ready on arrival is told at once, and nothing is read, so a grant already sent stays unread.
    pub fn told(
        self,
        check: &impl Fn() -> Result<(), String>,
        report: &mut dyn FnMut(&str),
    ) -> Result<Told, PlaceError> {
        let mut session = self.0;
        if !session.request.prepares {
            return Ok(Told(session));
        }
        loop {
            let line = session.line(check)?;
            match serde_json::from_str::<ClientMsg>(&line) {
                Ok(ClientMsg::Prepare {
                    prepare: true,
                    target,
                }) => {
                    session.told = true;
                    session.prepare_target = target;
                    return Ok(Told(session));
                }
                Ok(ClientMsg::Revoked { revoked }) => return Err(PlaceError::Revoked(revoked)),
                Ok(ClientMsg::Waiting { waiting }) => report(&waiting),
                _ => {
                    if let Some(refused) = Session::refusal(&line) {
                        return Err(refused);
                    }
                }
            }
        }
    }
}

impl Told {
    /// The place gpu-switch handed this process (`PLACE_HANDOVER`), as one of its processes left it,
    /// returning typed [`PlaceError`] on failure. When `handover.fd < 0`, reconnects and resumes the
    /// transferred place by its resume token instead of adopting an inherited socket descriptor.
    pub fn inherited_place_checked(
        mut handover: PlaceHandover,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Told, PlaceError> {
        if handover.fd < 0 {
            handover.request.resume = Some(handover.job.resume.clone());
            let (stream, reader, job, reply) =
                reconnect(&handover.socket, &handover.request, check)?;
            if reply["reregistered"] == true {
                return Err(PlaceError::Lost);
            }
            handover.request.resume = Some(job.resume.clone());
            let notices = Notices::of(job.device_loss_protocol);
            let prepare_target = handover.target.or_else(|| {
                reply["preparation"]
                    .get("target")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
            });
            return Ok(Told(Session {
                socket: handover.socket,
                request: handover.request,
                stream,
                reader,
                notices,
                job,
                kept: VecDeque::new(),
                told: true,
                prepare_target,
                failure: None,
                waiting: None,
                ready: None,
                revoked: None,
            }));
        }
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(handover.fd, &mut stat) } != 0
            || stat.st_mode & libc::S_IFMT != libc::S_IFSOCK
        {
            return Err(PlaceError::Refused(format!(
                "the handed-over place descriptor {} is not a socket",
                handover.fd
            )));
        }
        // SAFETY: the descriptor is this process's, handed over open for exactly this session.
        let stream = unsafe { UnixStream::from_raw_fd(handover.fd) };
        if unsafe { libc::fcntl(handover.fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            return Err(PlaceError::Refused(
                std::io::Error::last_os_error().to_string(),
            ));
        }
        stream
            .set_read_timeout(Some(Duration::from_millis(100)))
            .map_err(|e| PlaceError::Refused(e.to_string()))?;
        stream
            .set_write_timeout(Some(Duration::from_secs(1)))
            .map_err(|e| PlaceError::Refused(e.to_string()))?;
        let stream = Arc::new(stream);
        let reader = BufReader::new(ReadStream {
            stream: stream.clone(),
            prefix: Cursor::new(handover.unread),
        });
        Ok(Told(Session {
            socket: handover.socket,
            request: handover.request,
            stream,
            reader,
            notices: Notices::inherited(handover.capability),
            job: handover.job,
            kept: VecDeque::new(),
            told: true,
            prepare_target: handover.target,
            failure: None,
            waiting: None,
            ready: None,
            revoked: None,
        }))
    }

    /// The place gpu-switch handed this process (`PLACE_HANDOVER`), as one of its processes left it,
    /// returning typed [`PlaceError`] on failure.
    pub fn inherited_place(handover: PlaceHandover) -> Result<Told, PlaceError> {
        Self::inherited_place_checked(handover, &|| Ok(()))
    }

    /// The place gpu-switch handed this process (`PLACE_HANDOVER`), as one of its processes left it.
    pub fn inherited(handover: PlaceHandover) -> Result<Told, String> {
        Self::inherited_place(handover).map_err(|error| error.reason())
    }

    /// The place for another process: its descriptor stays open and is no longer closed on exec, with every
    /// byte read from it but not consumed.
    pub fn handover(self) -> PlaceHandover {
        let Session {
            socket,
            request,
            stream,
            reader,
            job,
            kept,
            notices,
            revoked,
            prepare_target,
            ..
        } = self.0;
        let mut unread: Vec<u8> = kept.into_iter().flat_map(String::into_bytes).collect();
        if let Some(reason) = revoked {
            let mut line = serde_json::to_vec(&ClientMsg::Revoked { revoked: reason }).expect("serializable");
            line.push(b'\n');
            unread.extend_from_slice(&line);
        }
        unread.extend_from_slice(reader.buffer());
        let rest = reader.into_inner();
        unread.extend_from_slice(&rest.prefix.get_ref()[rest.prefix.position() as usize..]);
        drop(rest);
        let stream = Arc::try_unwrap(stream).expect("the session holds its stream alone");
        let fd = stream.into_raw_fd();
        unsafe {
            libc::fcntl(fd, libc::F_SETFD, 0);
        }
        PlaceHandover {
            fd,
            socket,
            job,
            request,
            unread,
            capability: notices.capability(),
            target: prepare_target,
        }
    }

    /// Optional external GPU target hint assigned when external lookahead woke this place.
    pub fn target(&self) -> Option<&crate::protocol::GpuAssignment> {
        self.0.prepare_target.as_ref()
    }

    /// The live session descriptor for `select`/`poll` wakeups while preparing (pair with [`Told::revoked`]).
    pub fn fd(&self) -> RawFd {
        self.0.stream.as_raw_fd()
    }

    /// Non-blocking check for whether gpu-switch revoked this told place (returns the reason if revoked).
    pub fn revoked(&mut self) -> Option<String> {
        self.0.poll_revoked()
    }

    /// Why the last preparation report through `PreparationWait` failed.
    pub fn failure(&self) -> Option<&PlaceError> {
        self.0.failure.as_ref()
    }

    pub fn job(&self) -> &LeaseJob {
        &self.0.job
    }

    pub fn request(&self) -> &LeaseRequest {
        &self.0.request
    }

    pub fn socket(&self) -> &Path {
        &self.0.socket
    }

    /// Why preparation waits; an empty reason ends the wait. Reads nothing, so every line stays unread.
    pub fn preparation_wait(&mut self, reason: &str, parked: bool) -> Result<(), PlaceError> {
        self.preparation_wait_checked(reason, parked, &|| Ok(()))
    }

    /// Like [`Told::preparation_wait`], consulting `check` while reattaching across a restart.
    pub fn preparation_wait_checked(
        &mut self,
        reason: &str,
        parked: bool,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<(), PlaceError> {
        self.0.waiting = Some((reason.to_owned(), parked));
        let request = Request::PreparationWait {
            reason: reason.to_owned(),
            parked,
        };
        self.0.send(&request, check)
    }

    /// Gives the place to `to_pid`, a live descendant of this process, before its `Ready`. Returns once
    /// gpu-switch acknowledged it durably: on this session, or by answering this process's resume with the
    /// place's new owner. Lines read meanwhile stay unread for the new owner.
    pub fn transfer(&mut self, to_pid: u32) -> Result<(), PlaceError> {
        if let Some(reason) = self.0.poll_revoked() {
            return Err(PlaceError::Revoked(reason));
        }
        let to = ProcessIdentity {
            pid: to_pid,
            birth: crate::procs::started(to_pid)
                .ok_or_else(|| PlaceError::Refused(format!("transfer target {to_pid} is gone")))?,
        };
        let request = Request::TransferPlace { to };
        let check = || Ok(());
        let mut sent = send(&self.0.stream, &request).is_ok();
        loop {
            let mut line = String::new();
            let read = match sent {
                true => read_checked(&mut self.0.reader, &mut line, &check),
                false => {
                    if let Some(reason) = self.0.poll_revoked() {
                        return Err(PlaceError::Revoked(reason));
                    }
                    Ok(0)
                }
            };
            match read {
                Ok(0) | Err(SessionError::Retry(_)) => {
                    if let Some(reason) = self.0.poll_revoked() {
                        return Err(PlaceError::Revoked(reason));
                    }
                    match self.0.reattach(&check)? {
                        Reattached::Transferred(owner) if owner == to => return Ok(()),
                        Reattached::Transferred(owner) => {
                            return Err(PlaceError::Refused(format!(
                                "the place was transferred to pid {}, not {to_pid}",
                                owner.pid
                            )))
                        }
                        Reattached::Attached => {
                            sent = send(&self.0.stream, &request).is_ok();
                        }
                    }
                }
                Err(error) => return Err(error.into()),
                Ok(_) => match serde_json::from_str::<ClientMsg>(&line) {
                    Ok(ClientMsg::Transferred { transferred }) if transferred == to => return Ok(()),
                    Ok(ClientMsg::Revoked { revoked }) => return Err(PlaceError::Revoked(revoked)),
                    _ => {
                        if let Some(refused) = Session::refusal(&line) {
                            return Err(refused);
                        }
                        self.0.kept.push_back(line);
                    }
                },
            }
        }
    }

    /// Sends a place's `Ready` with the final figures of its run, then waits for the grant. An entry ready
    /// on arrival sends nothing and ignores `ready`.
    pub fn granted(
        self,
        ready: ReadyFigures,
        notify: impl Fn(ShutdownRequest) + Send + 'static,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Lease, PlaceError> {
        let mut session = self.0;
        if let Some(reason) = session.poll_revoked() {
            return Err(PlaceError::Revoked(reason));
        }
        if session.request.startup.is_some() && session.job.startup_protocol != 1 {
            return Err(PlaceError::Unavailable("gpu-switch lacks shared GPU startup".into()));
        }
        if session.request.prepares {
            session.ready = Some(ready.clone());
            session.send(&Request::Ready(ready), check)?;
        }
        loop {
            let line = session.line(check)?;
            match serde_json::from_str::<ClientMsg>(&line) {
                Ok(ClientMsg::Granted {
                    granted: true,
                    assignment,
                }) => return Ok(session.lease(notify, assignment)),
                Ok(ClientMsg::Revoked { revoked }) => return Err(PlaceError::Revoked(revoked)),
                _ => {
                    if let Some(refused) = Session::refusal(&line) {
                        return Err(refused);
                    }
                }
            }
        }
    }

    /// In a forked child only: closes the inherited descriptor without a word to gpu-switch, so the
    /// parent's place stays the parent's.
    pub fn inherited_close(self) {
        let fd = self.0.stream.as_raw_fd();
        std::mem::forget(self);
        unsafe {
            libc::close(fd);
        }
    }

    /// Ends the place before its grant.
    pub fn leave(mut self, reason: &str) -> Result<(), PlaceError> {
        if self.0.poll_revoked().is_some() {
            let _ = self.0.stream.shutdown(std::net::Shutdown::Both);
            return Ok(());
        }
        match self.0.send(
            &Request::Cancelled {
                reason: reason.to_owned(),
            },
            &|| Ok(()),
        ) {
            Ok(()) | Err(PlaceError::Revoked(_)) => {
                let _ = self.0.stream.shutdown(std::net::Shutdown::Both);
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

impl crate::compiler::memory_client::PreparationWait for Told {
    fn preparation_wait(&mut self, reason: &str, parked: bool) -> Result<(), String> {
        Told::preparation_wait(self, reason, parked).map_err(|error| {
            let reason = error.reason();
            self.0.failure = Some(error);
            reason
        })
    }
}

impl Lease {
    pub fn acquire(
        socket: &Path,
        request: LeaseRequest,
        notify: impl Fn(ShutdownRequest) + Send + 'static,
    ) -> Result<Self, String> {
        Self::acquire_checked(socket, request, notify, || Ok(()))
    }

    /// Places, waits to be told (at once for an entry ready on arrival), and waits for the grant.
    pub fn acquire_checked(
        socket: &Path,
        request: LeaseRequest,
        notify: impl Fn(ShutdownRequest) + Send + 'static,
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::acquire_place_checked(socket, request, notify, check).map_err(|error| error.reason())
    }

    /// Places, waits to be told (at once for an entry ready on arrival), and waits for the grant,
    /// preserving typed [`PlaceError`] outcomes (e.g. `Unavailable` on missing daemon capabilities).
    pub fn acquire_place_checked(
        socket: &Path,
        request: LeaseRequest,
        notify: impl Fn(ShutdownRequest) + Send + 'static,
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Self, PlaceError> {
        let ready = ReadyFigures::of(&request);
        Self::place(socket, request, &check)
            .and_then(|placed| placed.told(&check, &mut |_| {}))
            .and_then(|told| told.granted(ready, notify, &check))
    }

    /// Enters the line. A place needs a gpu-switch that speaks the preparation protocol; without one it is
    /// refused before any `Ready`.
    pub fn place(
        socket: &Path,
        request: LeaseRequest,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Placed, PlaceError> {
        let mut request = request;
        let (stream, reader, job, reply) = open(socket, &request, check)?;
        if request.prepares && reply["preparation_protocol"] != 1 {
            return Err(PlaceError::Unavailable(
                "gpu-switch does not tell places when to prepare (preparation_protocol); update it".into(),
            ));
        }
        crate::protocol::idle_echoed(request.idle_only, job.idle_only)
            .map_err(PlaceError::Unavailable)?;
        if request
            .execution_target
            .as_ref()
            .is_some_and(|t| t.allow_external || !t.allow_local)
            && job.external_gpu_protocol < 1
        {
            return Err(PlaceError::Unavailable(
                "gpu-switch does not support external GPU routing (execution_target); upgrade the service".into(),
            ));
        }
        if job.watchdog != request.watchdog {
            return Err(PlaceError::Refused(format!(
                "gpu-switch cannot apply the {} watchdog policy; upgrade the service",
                request.watchdog.as_str()
            )));
        }
        crate::protocol::turn_echoed(request.turn_secs, job.turn_secs).map_err(PlaceError::Refused)?;
        request.resume = Some(job.resume.clone());
        Ok(Placed(Session {
            socket: socket.to_owned(),
            request,
            stream,
            reader,
            notices: Notices::of(job.device_loss_protocol),
            job,
            kept: VecDeque::new(),
            told: false,
            prepare_target: None,
            failure: None,
            waiting: None,
            ready: None,
            revoked: None,
        }))
    }

    /// Wait for an absolute reservation. Idempotent across lost acknowledgements.
    pub fn reserve_startup_vram(&self, total_bytes: u64) -> Result<(), String> {
        self.startup_gate(Some(total_bytes), || Ok(()))
    }

    pub fn begin_exclusive(&self) -> Result<(), String> {
        self.startup_gate(None, || Ok(()))
    }

    pub(crate) fn startup_gate(&self, target: Option<u64>, mut check: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        let request = Request::StartupGate { resume: self.identity.clone(), target };
        loop {
            check()?;
            if self.owner_rpc::<bool>(&request, "GPU startup")? {
                return Ok(());
            }
        }
    }

    /// Begin bounded no-compute VRAM teardown: releases exclusivity for admission so fitting shared
    /// jobs can already join while VRAM shrinks, while keeping the job's declared `mode` in status
    /// and history and displaying its state as `teardown`. Returns the fixed Unix deadline.
    pub fn begin_teardown(&self, seconds: f64) -> Result<f64, String> {
        self.retain_vram(seconds)
    }

    /// End exclusivity permanently for a fixed no-compute VRAM retention phase (alias for
    /// [`Lease::begin_teardown`]).
    /// The independent authenticated RPC needs no session writer lock.
    pub fn retain_vram(&self, seconds: f64) -> Result<f64, String> {
        if !self.retention_supported {
            return Err("daemon lacks bounded VRAM retention support".into());
        }
        let resume = self.identity.clone();
        self.owner_rpc(&Request::RetainVram { resume, seconds }, "VRAM retention")
    }

    /// Monotonically shrink a running shared lease's reserved VRAM down to observed/reported peak + headroom.
    /// Returns the effective reserved VRAM in bytes (`0` for exclusive or retained leases).
    pub fn settle_vram(&self, peak_bytes: Option<u64>, headroom_bytes: u64) -> Result<u64, String> {
        if !self.settle_supported.load(Ordering::Acquire) {
            return Err("daemon lacks VRAM settle support".into());
        }
        let resume = self.identity.clone();
        self.owner_rpc(
            &Request::SettleVram {
                resume,
                peak_bytes,
                headroom_bytes,
            },
            "VRAM settle",
        )
    }

    /// Query the grant's current timing snapshot (`preparation_seconds`, non-contended `gpu_seconds`,
    /// `no_vram_seconds`, `no_utilisation_seconds`, `contended_seconds`). After release, returns the
    /// final timing snapshot if received from the daemon.
    pub fn current_timing(&self) -> Result<JobTiming, String> {
        if self.is_released() {
            if let Some(timing) = self
                .notices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .timing
                .clone()
            {
                return Ok(timing);
            }
            return Err("lease released".into());
        }
        if !self.timing_supported.load(Ordering::Acquire) {
            return Err("daemon lacks grant timing query support".into());
        }
        let resume = self.identity.clone();
        let text: String = self.owner_rpc(&Request::Timing { resume }, "grant timing")?;
        serde_json::from_str::<JobTiming>(&text)
            .map_err(|e| format!("invalid grant timing reply: {e}"))
    }

    /// Report that this active lease saved a checkpoint to disk (typically in response to
    /// `ShutdownKind::Restart`) so `gpu-switch` records it durably in `state_dir/pending_work.json`
    /// for post-restart resume. Uses an independent authenticated owner RPC so it never races the
    /// lease watcher thread.
    pub fn report_checkpoint(&self, mut report: CheckpointReport) -> Result<PendingWorkView, String> {
        report.resume = Some(self.identity.clone());
        let text: String =
            self.owner_rpc(&Request::ReportCheckpoint(report), "report checkpoint")?;
        serde_json::from_str::<PendingWorkView>(&text)
            .map_err(|e| format!("invalid report_checkpoint reply: {e}"))
    }

    fn owner_rpc<T: std::str::FromStr>(&self, request: &Request, what: &str) -> Result<T, String> {
        self.check_owner()?;
        if self.is_released() {
            return Err("lease released".into());
        }
        let deadline = Instant::now() + RESUME_PATIENCE;
        loop {
            if self.is_released() {
                return Err("lease released".into());
            }
            match owner_update(&self.socket, request, what) {
                Ok(value) => return Ok(value),
                Err(SessionError::Retry(error)) => {
                    if Instant::now() >= deadline {
                        return Err(error);
                    }
                    // Idempotent owner RPCs (same identity/parameters): retrying a lost
                    // acknowledgement cannot renew retention or grow a settled reservation.
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(error) => return Err(error.reason()),
            }
        }
    }

    pub fn shutdown_started(&self, request_id: &str) -> Result<(), String> {
        self.check_owner()?;
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        match &*pending {
            Some(request) if request.request_id == request_id => {
                drop(pending);
                self.send_active(
                    &Request::ShutdownStarted {
                        request_id: request_id.into(),
                    },
                    Update::Notice,
                )?;
                if let Some(request) = self
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    if request.request_id == request_id {
                        request.handler_started = true;
                    }
                }
                Ok(())
            }
            _ => Err("stale or unknown shutdown request".into()),
        }
    }

    /// The session's card loss: the first association heard, else unreported if a connection reached a gpu-switch
    /// that cannot report one, else none.
    pub fn device_loss(&self) -> DeviceLossReport {
        self.notices.lock().unwrap_or_else(|e| e.into_inner()).report()
    }

    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    pub fn cancel(&self, reason: String) -> Result<(), String> {
        self.check_owner()?;
        if !self.cancel_supported {
            return Err("daemon lacks explicit lease cancellation; upgrade it".into());
        }
        if reason.trim().is_empty() {
            return Err("cancellation requires a reason".into());
        }
        self.send_active(&Request::Cancelled { reason }, Update::Ending)
    }

    /// Report that this lease's run on an interruptible external GPU was preempted, ending the turn
    /// as `preempted` so the rerun keeps the same ID and queue place.
    pub fn preempted(&self, reason: String) -> Result<(), String> {
        self.check_owner()?;
        let reason = if reason.trim().is_empty() {
            "external GPU preempted".into()
        } else {
            reason
        };
        self.send_active(&Request::Preempted { reason }, Update::Ending)
    }

    /// Report the run failed. The grant stays held, and judged, until the release that ends the session.
    pub fn fail(&self, reason: String) -> Result<(), String> {
        self.check_owner()?;
        self.send_active(&Request::Failed { reason }, Update::Decisive)
    }

    fn send_active(&self, request: &Request, update: Update) -> Result<(), String> {
        let deadline = Instant::now() + RESUME_PATIENCE;
        loop {
            let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            if self.released.load(Ordering::Acquire) {
                return Err("lease released".into());
            }
            if self.connected.load(Ordering::Acquire) {
                match send(&self.stream, request) {
                    Ok(()) => {
                        // Recorded under the writer lock, so no reattachment comes between the
                        // send and the record of what it must send again.
                        if update != Update::Notice {
                            self.decisive.lock().unwrap_or_else(|e| e.into_inner()).push(request.clone());
                        }
                        if update == Update::Ending {
                            self.released.store(true, Ordering::Release);
                        }
                        return Ok(());
                    }
                    Err(_) => self.connected.store(false, Ordering::Release),
                }
            }
            drop(guard);
            if Instant::now() >= deadline {
                return Err("GPU queue reattachment timed out while sending lease update".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub fn release(&mut self) {
        if self.owner_pid != std::process::id() {
            return;
        }
        if self.released.load(Ordering::Acquire) && self.watcher.is_none() {
            return;
        }
        // Complete the release through the resumed authority instead of leaving
        // a detached retained grant behind when teardown races a restart.
        if !self.released.load(Ordering::Acquire) {
            let _ = self.send_active(&Request::Release, Update::Ending);
        }
        self.released.store(true, Ordering::Release);
        // The answer lists every rule the grant broke; the watcher ends on it, reattaching to ask again if the
        // service went away first, as patient as any other lease update.
        let answered = Instant::now() + RESUME_PATIENCE;
        while self.answers_release.load(Ordering::Acquire)
            && self.watcher.as_ref().is_some_and(|watcher| !watcher.is_finished())
            && Instant::now() < answered
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.stop.store(true, Ordering::Release);
        let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        drop(guard);
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }

    pub fn check_owner(&self) -> Result<(), String> {
        if self.owner_pid == std::process::id() {
            Ok(())
        } else {
            Err("a forked child must acquire its own GPU lease".into())
        }
    }

    /// In the post-fork child only: close duplicated descriptors without
    /// shutdown(2), release messages, mutex acquisition or joining vanished threads.
    pub fn inherited_close(self) -> Result<(), String> {
        if self.owner_pid == std::process::id() {
            return Err("inherited_close is only valid in a forked child".into());
        }
        let inherited = std::mem::ManuallyDrop::new(self);
        unsafe {
            libc::close(inherited.writer_fd);
        }
        Ok(())
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Summary of one place registered in a [`PlaceMux`] session.
#[derive(Debug, Clone)]
pub struct PlaceMuxAdded {
    pub client_id: String,
    pub job: LeaseJob,
    pub told: bool,
    pub target: Option<crate::protocol::GpuAssignment>,
}

#[derive(Clone)]
struct TrackedPlace {
    request: LeaseRequest,
    told: bool,
    target: Option<crate::protocol::GpuAssignment>,
    waiting: Option<(String, bool)>,
}

enum MuxOpenError {
    Retry(String),
    Unavailable(String),
    Refused(String),
    Interrupted(String),
}

impl From<MuxOpenError> for PlaceError {
    fn from(error: MuxOpenError) -> Self {
        match error {
            MuxOpenError::Retry(reason) | MuxOpenError::Unavailable(reason) => {
                PlaceError::Unavailable(reason)
            }
            MuxOpenError::Refused(reason) => PlaceError::Refused(reason),
            MuxOpenError::Interrupted(reason) => PlaceError::Interrupted(reason),
        }
    }
}

fn send_mux(mut stream: &UnixStream, cmd: &PlaceMuxCmd) -> Result<(), String> {
    let mut line = serde_json::to_vec(cmd).map_err(|e| e.to_string())?;
    line.push(b'\n');
    stream.write_all(&line).map_err(|e| e.to_string())
}

fn open_mux(
    socket: &Path,
    check: &impl Fn() -> Result<(), String>,
) -> Result<(Arc<UnixStream>, BufReader<ReadStream>, bool), MuxOpenError> {
    check().map_err(MuxOpenError::Interrupted)?;
    let io = |error: std::io::Error| MuxOpenError::Retry(error.to_string());
    let stream = Arc::new(UnixStream::connect(socket).map_err(io)?);
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .map_err(io)?;
    stream
        .set_write_timeout(Some(Duration::from_secs(1)))
        .map_err(io)?;
    send(&stream, &Request::PlaceMux).map_err(MuxOpenError::Retry)?;
    let mut reader = BufReader::new(ReadStream {
        stream: stream.clone(),
        prefix: Cursor::new(Vec::new()),
    });
    let mut line = String::new();
    let read = read_checked(&mut reader, &mut line, check).map_err(|err| match err {
        SessionError::Retry(r) => MuxOpenError::Retry(r),
        SessionError::Interrupted(r) => MuxOpenError::Interrupted(r),
        other => MuxOpenError::Refused(other.reason()),
    })?;
    if read == 0 {
        return Err(MuxOpenError::Retry(
            "daemon disconnected before place_mux reply".into(),
        ));
    }
    let reply: serde_json::Value = serde_json::from_str(&line)
        .map_err(|error| MuxOpenError::Refused(format!("invalid place_mux reply: {error}")))?;
    if reply["ok"] != true || reply["place_mux_protocol"] != 1 {
        if reply["ok"] == false
            && reply["error"]
                .as_str()
                .is_some_and(|e| e.contains("CAP_KILL"))
        {
            return Err(MuxOpenError::Refused(
                reply["error"]
                    .as_str()
                    .unwrap_or("place_mux refused")
                    .into(),
            ));
        }
        return Err(MuxOpenError::Unavailable(
            "gpu-switch does not support multiplexed places (place_mux_protocol); upgrade the service"
                .into(),
        ));
    }
    let supports_preparation_wait = reply["place_mux_wait_protocol"] == 1;
    Ok((stream, reader, supports_preparation_wait))
}

fn mux_event_client_id(event: &PlaceMuxEvent) -> &str {
    match event {
        PlaceMuxEvent::Added { client_id, .. }
        | PlaceMuxEvent::Cancelled { client_id }
        | PlaceMuxEvent::Transferred { client_id, .. }
        | PlaceMuxEvent::PreparationWaitAck { client_id }
        | PlaceMuxEvent::Error { client_id, .. }
        | PlaceMuxEvent::Prepare { client_id, .. }
        | PlaceMuxEvent::Revoked { client_id, .. }
        | PlaceMuxEvent::Waiting { client_id, .. }
        | PlaceMuxEvent::Closed { client_id, .. } => client_id,
    }
}

/// Stable Linux `epoll` descriptor wrapping a replaceable socket plus an `eventfd`
/// for buffered/pending events. Callers register `fd()` once in their own `epoll`/
/// `select`/`poll` loop and never lose notifications when `reconnect_all()` replaces
/// the underlying socket via `dup3` or when `BufReader` / `pending_events` already
/// holds unread events.
struct ReadyFd {
    epfd: OwnedFd,
    wake: OwnedFd,
    wake_signaled: bool,
}

impl ReadyFd {
    fn new(stream_fd: RawFd) -> Result<Self, String> {
        let epfd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if epfd < 0 {
            return Err(format!("epoll_create1: {}", std::io::Error::last_os_error()));
        }
        let epfd = unsafe { OwnedFd::from_raw_fd(epfd) };
        let wake = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if wake < 0 {
            return Err(format!("eventfd: {}", std::io::Error::last_os_error()));
        }
        let wake = unsafe { OwnedFd::from_raw_fd(wake) };
        let ready = Self {
            epfd,
            wake,
            wake_signaled: false,
        };
        ready.add_fd(ready.wake.as_raw_fd(), libc::EPOLLIN as u32)?;
        ready.watch(stream_fd)?;
        Ok(ready)
    }

    fn add_fd(&self, fd: RawFd, events: u32) -> Result<(), String> {
        let mut ev = libc::epoll_event {
            events,
            u64: fd as u64,
        };
        let rc = unsafe { libc::epoll_ctl(self.epfd.as_raw_fd(), libc::EPOLL_CTL_ADD, fd, &mut ev) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                let mod_rc = unsafe {
                    libc::epoll_ctl(self.epfd.as_raw_fd(), libc::EPOLL_CTL_MOD, fd, &mut ev)
                };
                if mod_rc == 0 {
                    return Ok(());
                }
            }
            return Err(format!("epoll_ctl: {err}"));
        }
        Ok(())
    }

    fn watch(&self, stream_fd: RawFd) -> Result<(), String> {
        self.add_fd(
            stream_fd,
            (libc::EPOLLIN | libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32,
        )
    }

    fn set_buffered(&mut self, buffered: bool) {
        if buffered && !self.wake_signaled {
            let one: u64 = 1;
            let rc = unsafe {
                libc::write(
                    self.wake.as_raw_fd(),
                    (&one as *const u64).cast(),
                    std::mem::size_of::<u64>(),
                )
            };
            if rc == std::mem::size_of::<u64>() as isize {
                self.wake_signaled = true;
            }
        } else if !buffered && self.wake_signaled {
            let mut val: u64 = 0;
            let _ = unsafe {
                libc::read(
                    self.wake.as_raw_fd(),
                    (&mut val as *mut u64).cast(),
                    std::mem::size_of::<u64>(),
                )
            };
            self.wake_signaled = false;
        }
    }

    fn as_raw_fd(&self) -> RawFd {
        self.epfd.as_raw_fd()
    }
}

/// Client for gpu-switch's multiplexed place session (`Request::PlaceMux`): holds many queued
/// places on one Unix socket connection, reattaches across daemon restarts, and transfers told
/// places to live child processes via `fd = -1` resume handovers.
pub struct PlaceMux {
    socket: PathBuf,
    stream: Arc<UnixStream>,
    reader: BufReader<ReadStream>,
    ready: ReadyFd,
    supports_preparation_wait: bool,
    tracked: HashMap<String, TrackedPlace>,
    pending_events: VecDeque<PlaceMuxEvent>,
}

impl PlaceMux {
    pub fn connect(socket: &Path) -> Result<Self, PlaceError> {
        let (stream, reader, supports_preparation_wait) = open_mux(socket, &|| Ok(()))?;
        let ready = ReadyFd::new(stream.as_raw_fd()).map_err(PlaceError::Unavailable)?;
        let mut mux = Self {
            socket: socket.to_owned(),
            stream,
            reader,
            ready,
            supports_preparation_wait,
            tracked: HashMap::new(),
            pending_events: VecDeque::new(),
        };
        mux.sync_ready();
        Ok(mux)
    }

    fn has_buffered(&self) -> bool {
        !self.reader.buffer().is_empty()
            || (self.reader.get_ref().prefix.position() as usize)
                < self.reader.get_ref().prefix.get_ref().len()
    }

    fn sync_ready(&mut self) {
        let buffered = !self.pending_events.is_empty() || self.has_buffered();
        self.ready.set_buffered(buffered);
    }

    fn note_event(&mut self, event: &PlaceMuxEvent) {
        match event {
            PlaceMuxEvent::Prepare {
                client_id, target, ..
            } => {
                if let Some(entry) = self.tracked.get_mut(client_id) {
                    entry.told = true;
                    if target.is_some()
                        && !entry.waiting.as_ref().is_some_and(|(_, parked)| *parked)
                    {
                        entry.target = target.clone();
                    }
                }
            }
            PlaceMuxEvent::Revoked { client_id, .. } | PlaceMuxEvent::Closed { client_id, .. } => {
                self.tracked.remove(client_id);
            }
            _ => {}
        }
    }

    fn note_restored_event(
        restored: &mut HashMap<String, TrackedPlace>,
        pending_events: &mut VecDeque<PlaceMuxEvent>,
        active_cid: &str,
        active_told: bool,
        event: PlaceMuxEvent,
    ) {
        let other_cid = mux_event_client_id(&event);
        match &event {
            PlaceMuxEvent::Prepare { target, .. } => {
                if restored.get(other_cid).is_some_and(|e| e.told)
                    || (other_cid == active_cid && active_told)
                {
                    return;
                }
                if let Some(e) = restored.get_mut(other_cid) {
                    e.told = true;
                    if target.is_some() && !e.waiting.as_ref().is_some_and(|(_, parked)| *parked) {
                        e.target = target.clone();
                    }
                }
            }
            PlaceMuxEvent::Revoked { .. } | PlaceMuxEvent::Closed { .. } => {
                restored.remove(other_cid);
            }
            _ => {}
        }
        pending_events.push_back(event);
    }

    fn note_and_buffer(&mut self, event: PlaceMuxEvent) {
        if let PlaceMuxEvent::Prepare { client_id, .. } = &event {
            if self.tracked.get(client_id).is_some_and(|e| e.told) {
                return;
            }
        }
        self.note_event(&event);
        self.pending_events.push_back(event);
    }

    fn read_event(
        &mut self,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<PlaceMuxEvent, SessionError> {
        let mut line = String::new();
        if read_checked(&mut self.reader, &mut line, check)? == 0 {
            return Err(SessionError::Retry(
                "daemon disconnected from place_mux session".into(),
            ));
        }
        serde_json::from_str(&line)
            .map_err(|error| SessionError::Refused(format!("invalid place_mux event: {error}")))
    }

    fn reconnect_all(&mut self, check: &impl Fn() -> Result<(), String>) -> Result<(), PlaceError> {
        self.reconnect_all_skip(check, None)
    }

    fn reconnect_all_skip(
        &mut self,
        check: &impl Fn() -> Result<(), String>,
        skip_wait_replay_for: Option<&str>,
    ) -> Result<(), PlaceError> {
        let deadline = Instant::now() + RESUME_PATIENCE;
        let mut wait = Duration::from_millis(50);
        'outer: loop {
            check().map_err(PlaceError::Interrupted)?;
            let bounded = || {
                check()?;
                if Instant::now() >= deadline {
                    Err("place_mux reattachment timed out".into())
                } else {
                    Ok(())
                }
            };
            let (next, next_reader, supports_preparation_wait) = match open_mux(&self.socket, &bounded) {
                Ok(opened) => opened,
                Err(MuxOpenError::Retry(error)) => {
                    if Instant::now() >= deadline {
                        return Err(PlaceError::Unavailable(error));
                    }
                    std::thread::sleep(wait);
                    wait = (wait * 2).min(Duration::from_millis(100));
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            replace(&self.stream, &mut self.reader, next, next_reader)
                .map_err(PlaceError::Unavailable)?;
            self.ready
                .watch(self.stream.as_raw_fd())
                .map_err(PlaceError::Unavailable)?;
            self.supports_preparation_wait = supports_preparation_wait;

            let mut entries: Vec<(String, TrackedPlace)> = self.tracked.drain().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut restored: HashMap<String, TrackedPlace> = HashMap::new();
            let mut retry_reconnect = false;
            for idx in 0..entries.len() {
                let (client_id, mut entry) = entries[idx].clone();
                let cmd = PlaceMuxCmd::Add {
                    client_id: client_id.clone(),
                    request: entry.request.clone(),
                };
                if send_mux(&self.stream, &cmd).is_err() {
                    self.tracked.extend(restored.drain());
                    self.tracked.extend(entries.drain(idx..));
                    retry_reconnect = true;
                    break;
                }
                let mut added_entry: Option<TrackedPlace> = None;
                loop {
                    match self.read_event(&bounded) {
                        Ok(PlaceMuxEvent::Added {
                            client_id: cid,
                            job,
                            reregistered,
                            ..
                        }) if cid == client_id => {
                            let was_told = entry.told;
                            entry.request.resume = Some(job.resume.clone());
                            entries[idx].1.request.resume = Some(job.resume.clone());
                            if was_told && reregistered {
                                let _ = send_mux(
                                    &self.stream,
                                    &PlaceMuxCmd::Cancel {
                                        client_id: client_id.clone(),
                                        reason: "told place lost across restart".into(),
                                    },
                                );
                                loop {
                                    match self.read_event(&bounded) {
                                        Ok(PlaceMuxEvent::Cancelled { client_id: c })
                                            if c == client_id =>
                                        {
                                            break;
                                        }
                                        Ok(other) => {
                                            if mux_event_client_id(&other) != client_id {
                                                Self::note_restored_event(
                                                    &mut restored,
                                                    &mut self.pending_events,
                                                    &client_id,
                                                    entry.told,
                                                    other,
                                                );
                                            }
                                        }
                                        Err(_) => break,
                                    }
                                }
                                self.pending_events.push_back(PlaceMuxEvent::Revoked {
                                    client_id: client_id.clone(),
                                    reason: PlaceError::Lost.reason(),
                                });
                            } else {
                                added_entry = Some(entry);
                            }
                            break;
                        }
                        Ok(PlaceMuxEvent::Revoked {
                            client_id: cid,
                            reason,
                        }) if cid == client_id => {
                            self.pending_events.push_back(PlaceMuxEvent::Revoked {
                                client_id: client_id.clone(),
                                reason,
                            });
                            break;
                        }
                        Ok(PlaceMuxEvent::Error {
                            client_id: cid,
                            error,
                        }) if cid == client_id => {
                            self.pending_events.push_back(PlaceMuxEvent::Closed {
                                client_id: client_id.clone(),
                                reason: error,
                            });
                            break;
                        }
                        Ok(other) => {
                            Self::note_restored_event(
                                &mut restored,
                                &mut self.pending_events,
                                &client_id,
                                entry.told,
                                other,
                            );
                        }
                        Err(SessionError::Retry(_)) => {
                            self.tracked.extend(restored.drain());
                            self.tracked.extend(entries.drain(idx..));
                            retry_reconnect = true;
                            break;
                        }
                        Err(error) => {
                            self.tracked.extend(restored.drain());
                            self.tracked.extend(entries.drain(idx..));
                            return Err(error.into());
                        }
                    }
                }
                if retry_reconnect {
                    break;
                }
                if let Some(mut entry) = added_entry {
                    if entry.told
                        && self.supports_preparation_wait
                        && skip_wait_replay_for != Some(client_id.as_str())
                    {
                        if let Some((reason, parked)) = entry.waiting.clone() {
                            let wait_cmd = PlaceMuxCmd::PreparationWait {
                                client_id: client_id.clone(),
                                reason,
                                parked,
                            };
                            if send_mux(&self.stream, &wait_cmd).is_err() {
                                self.tracked.extend(restored.drain());
                                self.tracked.extend(entries.drain(idx..));
                                retry_reconnect = true;
                                break;
                            }
                            let mut keep_entry = true;
                            loop {
                                match self.read_event(&bounded) {
                                    Ok(PlaceMuxEvent::PreparationWaitAck { client_id: cid })
                                        if cid == client_id =>
                                    {
                                        break;
                                    }
                                    Ok(PlaceMuxEvent::Revoked {
                                        client_id: cid,
                                        reason,
                                    }) if cid == client_id => {
                                        self.pending_events.push_back(PlaceMuxEvent::Revoked {
                                            client_id: cid,
                                            reason,
                                        });
                                        self.drain_restored_wait_reply(
                                            &client_id,
                                            &mut restored,
                                            &bounded,
                                        );
                                        keep_entry = false;
                                        break;
                                    }
                                    Ok(PlaceMuxEvent::Closed {
                                        client_id: cid,
                                        reason,
                                    }) if cid == client_id => {
                                        self.pending_events.push_back(PlaceMuxEvent::Closed {
                                            client_id: cid,
                                            reason,
                                        });
                                        self.drain_restored_wait_reply(
                                            &client_id,
                                            &mut restored,
                                            &bounded,
                                        );
                                        keep_entry = false;
                                        break;
                                    }
                                    Ok(PlaceMuxEvent::Error {
                                        client_id: cid,
                                        error,
                                    }) if cid == client_id || cid.is_empty() => {
                                        entry.waiting = None;
                                        self.pending_events.push_back(PlaceMuxEvent::Error {
                                            client_id: cid,
                                            error,
                                        });
                                        break;
                                    }
                                    Ok(other) => {
                                        Self::note_restored_event(
                                            &mut restored,
                                            &mut self.pending_events,
                                            &client_id,
                                            entry.told,
                                            other,
                                        );
                                    }
                                    Err(SessionError::Retry(_)) => {
                                        self.tracked.extend(restored.drain());
                                        self.tracked.extend(entries.drain(idx..));
                                        retry_reconnect = true;
                                        keep_entry = false;
                                        break;
                                    }
                                    Err(error) => {
                                        self.tracked.extend(restored.drain());
                                        self.tracked.extend(entries.drain(idx..));
                                        return Err(error.into());
                                    }
                                }
                            }
                            if retry_reconnect {
                                break;
                            }
                            if keep_entry {
                                restored.insert(client_id, entry);
                            }
                        } else {
                            restored.insert(client_id, entry);
                        }
                    } else {
                        restored.insert(client_id, entry);
                    }
                }
            }
            if retry_reconnect {
                if Instant::now() >= deadline {
                    return Err(PlaceError::Unavailable(
                        "place_mux reattachment timed out".into(),
                    ));
                }
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_millis(100));
                continue 'outer;
            }
            self.tracked = restored;
            return Ok(());
        }
    }

    pub fn add(
        &mut self,
        client_id: String,
        request: LeaseRequest,
    ) -> Result<PlaceMuxAdded, PlaceError> {
        let res = self.add_inner(client_id, request);
        self.sync_ready();
        res
    }

    fn add_inner(
        &mut self,
        client_id: String,
        mut request: LeaseRequest,
    ) -> Result<PlaceMuxAdded, PlaceError> {
        request.prepares = true;
        let cmd = PlaceMuxCmd::Add {
            client_id: client_id.clone(),
            request: request.clone(),
        };
        let check = || Ok(());
        if let Err(err) = send_mux(&self.stream, &cmd) {
            if !self.tracked.is_empty() {
                self.reconnect_all(&check)?;
                send_mux(&self.stream, &cmd).map_err(PlaceError::Unavailable)?;
            } else {
                return Err(PlaceError::Unavailable(err));
            }
        }
        loop {
            match self.read_event(&check) {
                Ok(PlaceMuxEvent::Added {
                    client_id: cid,
                    job,
                    warning,
                    preparation,
                    ..
                }) if cid == client_id => {
                    if let Some(warning) = warning {
                        eprintln!("gpu-queue: warning: {warning}");
                    }
                    if request.startup.is_some() && job.startup_protocol != 1 {
                        return Err(PlaceError::Unavailable("gpu-switch lacks shared GPU startup".into()));
                    }
                    crate::protocol::idle_echoed(request.idle_only, job.idle_only)
                        .map_err(PlaceError::Unavailable)?;
                    if job.watchdog != request.watchdog {
                        return Err(PlaceError::Refused(format!(
                            "gpu-switch cannot apply the {} watchdog policy; upgrade the service",
                            request.watchdog.as_str()
                        )));
                    }
                    crate::protocol::turn_echoed(request.turn_secs, job.turn_secs)
                        .map_err(PlaceError::Refused)?;
                    let told = preparation
                        .as_ref()
                        .and_then(|p| p["told"].as_bool())
                        .unwrap_or(false);
                    let target: Option<crate::protocol::GpuAssignment> = preparation
                        .as_ref()
                        .and_then(|p| p.get("target"))
                        .and_then(|v| serde_json::from_value(v.clone()).ok());
                    request.resume = Some(job.resume.clone());
                    self.tracked.insert(
                        client_id.clone(),
                        TrackedPlace {
                            request,
                            told,
                            target: target.clone(),
                            waiting: None,
                        },
                    );
                    return Ok(PlaceMuxAdded {
                        client_id,
                        job,
                        told,
                        target,
                    });
                }
                Ok(PlaceMuxEvent::Error {
                    client_id: cid,
                    error,
                }) if cid == client_id || cid.is_empty() => {
                    return Err(PlaceError::Refused(error));
                }
                Ok(PlaceMuxEvent::Revoked {
                    client_id: cid,
                    reason,
                }) if cid == client_id => {
                    return Err(PlaceError::Revoked(reason));
                }
                Ok(other) => self.note_and_buffer(other),
                Err(error) => return Err(error.into()),
            }
        }
    }

    pub fn cancel(&mut self, client_id: &str, reason: &str) -> Result<(), PlaceError> {
        let res = self.cancel_inner(client_id, reason);
        self.sync_ready();
        res
    }

    fn cancel_inner(&mut self, client_id: &str, reason: &str) -> Result<(), PlaceError> {
        let cmd = PlaceMuxCmd::Cancel {
            client_id: client_id.to_owned(),
            reason: reason.to_owned(),
        };
        let check = || Ok(());
        if let Err(err) = send_mux(&self.stream, &cmd) {
            self.tracked.remove(client_id);
            self.pending_events
                .retain(|ev| mux_event_client_id(ev) != client_id);
            if !self.tracked.is_empty() {
                self.reconnect_all(&check)?;
                return Ok(());
            }
            return Err(PlaceError::Unavailable(err));
        }
        loop {
            match self.read_event(&check) {
                Ok(PlaceMuxEvent::Cancelled { client_id: cid }) if cid == client_id => {
                    self.tracked.remove(client_id);
                    self.pending_events
                        .retain(|ev| mux_event_client_id(ev) != client_id);
                    return Ok(());
                }
                Ok(PlaceMuxEvent::Error {
                    client_id: cid,
                    error,
                }) if cid == client_id || cid.is_empty() => {
                    return Err(PlaceError::Refused(error));
                }
                Ok(other) => {
                    if mux_event_client_id(&other) != client_id {
                        self.note_and_buffer(other);
                    }
                }
                Err(error) => {
                    self.tracked.remove(client_id);
                    self.pending_events
                        .retain(|ev| mux_event_client_id(ev) != client_id);
                    return Err(error.into());
                }
            }
        }
    }

    pub fn transfer(
        &mut self,
        client_id: &str,
        to_pid: u32,
    ) -> Result<PlaceHandover, PlaceError> {
        let res = self.transfer_inner(client_id, to_pid);
        self.sync_ready();
        res
    }

    fn transfer_inner(
        &mut self,
        client_id: &str,
        to_pid: u32,
    ) -> Result<PlaceHandover, PlaceError> {
        if !self.tracked.contains_key(client_id) {
            return Err(PlaceError::Refused(format!(
                "unknown place_mux client_id {client_id:?}"
            )));
        }
        let birth = crate::procs::started(to_pid)
            .ok_or_else(|| PlaceError::Refused(format!("transfer target {to_pid} is gone")))?;
        let to = ProcessIdentity { pid: to_pid, birth };
        let cmd = PlaceMuxCmd::Transfer {
            client_id: client_id.to_owned(),
            to,
        };
        let check = || Ok(());
        if let Err(err) = send_mux(&self.stream, &cmd) {
            self.reconnect_all(&check)?;
            if !self.tracked.contains_key(client_id) {
                return Err(PlaceError::Lost);
            }
            send_mux(&self.stream, &cmd).map_err(|_| PlaceError::Unavailable(err))?;
        }
        loop {
            match self.read_event(&check) {
                Ok(PlaceMuxEvent::Transferred {
                    client_id: cid,
                    job,
                    ..
                }) if cid == client_id => {
                    let mut entry = self.tracked.remove(client_id).ok_or_else(|| {
                        PlaceError::Refused(format!("unknown place_mux client_id {client_id:?}"))
                    })?;
                    self.pending_events
                        .retain(|ev| mux_event_client_id(ev) != client_id);
                    entry.request.resume = Some(job.resume.clone());
                    let capability = Notices::of(job.device_loss_protocol).capability();
                    return Ok(PlaceHandover {
                        fd: -1,
                        socket: self.socket.clone(),
                        job,
                        request: entry.request,
                        unread: Vec::new(),
                        capability,
                        target: entry.target,
                    });
                }
                Ok(PlaceMuxEvent::Error {
                    client_id: cid,
                    error,
                }) if cid == client_id || cid.is_empty() => {
                    return Err(PlaceError::Refused(error));
                }
                Ok(PlaceMuxEvent::Revoked {
                    client_id: cid,
                    reason,
                }) if cid == client_id => {
                    self.tracked.remove(client_id);
                    return Err(PlaceError::Revoked(reason));
                }
                Ok(PlaceMuxEvent::Closed {
                    client_id: cid,
                    reason,
                }) if cid == client_id => {
                    self.tracked.remove(client_id);
                    return Err(PlaceError::Refused(reason));
                }
                Ok(other) => self.note_and_buffer(other),
                Err(error) => return Err(error.into()),
            }
        }
    }

    pub fn preparation_wait(
        &mut self,
        client_id: &str,
        reason: &str,
        parked: bool,
    ) -> Result<(), PlaceError> {
        self.preparation_wait_checked(client_id, reason, parked, &|| Ok(()))
    }

    /// Report why a told multiplexed place's preparation waits; an empty reason clears the wait.
    ///
    /// Note: if `check` interrupts this call after the command has been written to the mux stream,
    /// the daemon's `PreparationWaitAck` may remain in flight for `client_id` (harmless to
    /// `next_event()`, or close the `PlaceMux` session rather than issuing a second wait call for
    /// the same `client_id` on an interrupted stream).
    pub fn preparation_wait_checked(
        &mut self,
        client_id: &str,
        reason: &str,
        parked: bool,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<(), PlaceError> {
        let res = self.preparation_wait_inner(client_id, reason, parked, check);
        self.sync_ready();
        res
    }

    fn drain_post_revoke_wait_reply(
        &mut self,
        client_id: &str,
        check: &impl Fn() -> Result<(), String>,
    ) {
        let deadline = Instant::now() + Duration::from_secs(2);
        let bounded = || {
            check()?;
            if Instant::now() >= deadline {
                Err("post-revoke wait reply drain timed out".into())
            } else {
                Ok(())
            }
        };
        loop {
            match self.read_event(&bounded) {
                Ok(
                    PlaceMuxEvent::Error { client_id: cid, .. }
                    | PlaceMuxEvent::PreparationWaitAck { client_id: cid },
                ) if cid == client_id => break,
                Ok(other) => self.note_and_buffer(other),
                Err(_) => break,
            }
        }
    }

    fn drain_restored_wait_reply(
        &mut self,
        client_id: &str,
        restored: &mut HashMap<String, TrackedPlace>,
        check: &impl Fn() -> Result<(), String>,
    ) {
        let deadline = Instant::now() + Duration::from_secs(2);
        let bounded = || {
            check()?;
            if Instant::now() >= deadline {
                Err("post-revoke wait reply drain timed out".into())
            } else {
                Ok(())
            }
        };
        loop {
            match self.read_event(&bounded) {
                Ok(
                    PlaceMuxEvent::Error { client_id: cid, .. }
                    | PlaceMuxEvent::PreparationWaitAck { client_id: cid },
                ) if cid == client_id => break,
                Ok(other) => Self::note_restored_event(
                    restored,
                    &mut self.pending_events,
                    client_id,
                    true,
                    other,
                ),
                Err(_) => break,
            }
        }
    }

    fn ensure_tracked_after_reconnect(&mut self, client_id: &str) -> Result<(), PlaceError> {
        if self.tracked.contains_key(client_id) {
            return Ok(());
        }
        if let Some(pos) = self.pending_events.iter().position(|ev| {
            mux_event_client_id(ev) == client_id
                && matches!(
                    ev,
                    PlaceMuxEvent::Revoked { .. } | PlaceMuxEvent::Closed { .. }
                )
        }) {
            let lost_reason = PlaceError::Lost.reason();
            match self.pending_events.remove(pos) {
                Some(PlaceMuxEvent::Revoked { reason, .. }) if reason == lost_reason => {
                    return Err(PlaceError::Lost);
                }
                Some(PlaceMuxEvent::Revoked { reason, .. }) => {
                    return Err(PlaceError::Revoked(reason));
                }
                Some(PlaceMuxEvent::Closed { reason, .. }) => {
                    return Err(PlaceError::Refused(reason));
                }
                _ => {}
            }
        }
        Err(PlaceError::Lost)
    }

    fn preparation_wait_inner(
        &mut self,
        client_id: &str,
        reason: &str,
        parked: bool,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<(), PlaceError> {
        const UNSUPPORTED: &str =
            "gpu-switch does not support place_mux preparation_wait (place_mux_wait_protocol); upgrade the service";
        if !self.tracked.contains_key(client_id) {
            return Err(PlaceError::Refused(format!(
                "unknown place_mux client_id {client_id:?}"
            )));
        }
        if !self.supports_preparation_wait {
            return Err(PlaceError::Unavailable(UNSUPPORTED.into()));
        }
        // Mirror `switch::preparation::wait` normalization so `entry.waiting` and `entry.target`
        // agree with daemon state on empty or leading-newline reasons.
        let norm_reason: String = reason.lines().next().unwrap_or("").chars().take(200).collect();
        let norm_parked = parked && !norm_reason.is_empty();
        let cmd = PlaceMuxCmd::PreparationWait {
            client_id: client_id.to_owned(),
            reason: norm_reason.clone(),
            parked: norm_parked,
        };
        'send: loop {
            check().map_err(PlaceError::Interrupted)?;
            if send_mux(&self.stream, &cmd).is_err() {
                self.reconnect_all_skip(check, Some(client_id))?;
                self.ensure_tracked_after_reconnect(client_id)?;
                if !self.supports_preparation_wait {
                    return Err(PlaceError::Unavailable(UNSUPPORTED.into()));
                }
                continue 'send;
            }
            loop {
                match self.read_event(check) {
                    Ok(PlaceMuxEvent::PreparationWaitAck { client_id: cid })
                        if cid == client_id =>
                    {
                        if let Some(entry) = self.tracked.get_mut(client_id) {
                            // Keep `Some(("", false))` on unpark so reconnect replays it and
                            // clears any stale persisted `parked: true` if the daemon crashes
                            // before flushing the debounced state save.
                            entry.waiting = Some((norm_reason.clone(), norm_parked));
                            if norm_parked {
                                entry.target = None;
                            }
                        }
                        return Ok(());
                    }
                    Ok(PlaceMuxEvent::Error {
                        client_id: cid,
                        error,
                    }) if cid == client_id || cid.is_empty() => {
                        return Err(PlaceError::Refused(error));
                    }
                    Ok(PlaceMuxEvent::Revoked {
                        client_id: cid,
                        reason,
                    }) if cid == client_id => {
                        self.tracked.remove(client_id);
                        self.drain_post_revoke_wait_reply(client_id, check);
                        return Err(PlaceError::Revoked(reason));
                    }
                    Ok(PlaceMuxEvent::Closed {
                        client_id: cid,
                        reason,
                    }) if cid == client_id => {
                        self.tracked.remove(client_id);
                        self.drain_post_revoke_wait_reply(client_id, check);
                        return Err(PlaceError::Refused(reason));
                    }
                    Ok(other) => self.note_and_buffer(other),
                    Err(SessionError::Retry(_)) => {
                        self.reconnect_all_skip(check, Some(client_id))?;
                        self.ensure_tracked_after_reconnect(client_id)?;
                        if !self.supports_preparation_wait {
                            return Err(PlaceError::Unavailable(UNSUPPORTED.into()));
                        }
                        continue 'send;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }

    pub fn next_event(
        &mut self,
        timeout: Option<Duration>,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<PlaceMuxEvent>, PlaceError> {
        let res = self.next_event_inner(timeout, check);
        self.sync_ready();
        res
    }

    fn next_event_inner(
        &mut self,
        timeout: Option<Duration>,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<PlaceMuxEvent>, PlaceError> {
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            check().map_err(PlaceError::Interrupted)?;
            if let Some(event) = self.pending_events.pop_front() {
                return Ok(Some(event));
            }
            if !self.has_buffered() {
                let mut polled_once = false;
                loop {
                    check().map_err(PlaceError::Interrupted)?;
                    let slice_ms: libc::c_int = match deadline {
                        Some(dl) => {
                            let rem = dl.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                if polled_once {
                                    return Ok(None);
                                }
                                0
                            } else {
                                rem.min(Duration::from_millis(50)).as_millis().max(1) as libc::c_int
                            }
                        }
                        None => 50,
                    };
                    let mut pfd = libc::pollfd {
                        fd: self.stream.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    let rc = unsafe { libc::poll(&mut pfd, 1, slice_ms) };
                    polled_once = true;
                    if rc > 0 {
                        if pfd.revents & libc::POLLNVAL != 0 {
                            return Err(PlaceError::Unavailable(
                                "place_mux socket descriptor closed".into(),
                            ));
                        }
                        break;
                    }
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(PlaceError::Unavailable(err.to_string()));
                    }
                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                        return Ok(None);
                    }
                }
            }
            match self.read_event(check) {
                Ok(event) => {
                    if let PlaceMuxEvent::Prepare { client_id, .. } = &event {
                        if self.tracked.get(client_id).is_some_and(|e| e.told) {
                            continue;
                        }
                    }
                    self.note_event(&event);
                    return Ok(Some(event));
                }
                Err(SessionError::Retry(err)) => {
                    if self.tracked.is_empty() {
                        return Err(PlaceError::Unavailable(err));
                    }
                    self.reconnect_all(check)?;
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    pub fn fd(&self) -> RawFd {
        self.ready.as_raw_fd()
    }

    pub fn close(self) {
        drop(self);
    }

    /// In a forked child only: closes the inherited descriptors without a word to gpu-switch,
    /// so the parent's multiplexed places stay alive.
    pub fn inherited_close(self) {
        let fd = self.stream.as_raw_fd();
        let epfd = self.ready.epfd.as_raw_fd();
        let wake = self.ready.wake.as_raw_fd();
        std::mem::forget(self);
        unsafe {
            libc::close(fd);
            libc::close(epfd);
            libc::close(wake);
        }
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    #[test]
    fn missing_or_truncated_acknowledgements_are_retryable() {
        let directory = std::env::temp_dir().join(format!(
            "gpu-retention-ack-{}-{}",
            std::process::id(),
            crate::protocol::now_unix()
        ));
        std::fs::create_dir(&directory).unwrap();
        for (index, answer) in [b"".as_slice(), b"{\"ok\":true".as_slice()]
            .into_iter()
            .enumerate()
        {
            let socket = directory.join(index.to_string());
            let listener = UnixListener::bind(&socket).unwrap();
            let worker = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = String::new();
                BufReader::new(stream.try_clone().unwrap())
                    .read_line(&mut request)
                    .unwrap();
                stream.write_all(answer).unwrap();
            });
            let identity = crate::protocol::Resume {
                id: 1,
                token: "token".into(),
                key: crate::protocol::Placement { class: 1, ns: 0 },
                running: true,
            };
            assert!(matches!(
                owner_update::<f64>(
                    &socket,
                    &Request::RetainVram {
                        resume: identity,
                        seconds: 10.0
                    },
                    "VRAM retention"
                ),
                Err(SessionError::Retry(_))
            ));
            worker.join().unwrap();
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[cfg(test)]
mod place_tests {
    use super::*;
    use crate::protocol::{Category, Mode, WatchdogPolicy};
    use serde_json::{json, Value};
    use std::os::unix::net::UnixListener;

    /// A gpu-switch that answers each connection with `script`, in turn: what it heard is returned.
    fn fake(
        name: &str,
        scripts: Vec<Box<dyn FnOnce(&mut BufReader<UnixStream>, &mut UnixStream) + Send>>,
    ) -> (PathBuf, std::thread::JoinHandle<()>) {
        let directory = std::env::temp_dir().join(format!(
            "gpu-place-{name}-{}-{}",
            std::process::id(),
            crate::protocol::now_unix().to_bits()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let socket = directory.join("switch.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let serving = std::thread::spawn(move || {
            for script in scripts {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                script(&mut reader, &mut stream);
            }
        });
        (socket, serving)
    }

    fn heard(reader: &mut BufReader<UnixStream>) -> Value {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or(Value::Null)
    }

    fn reply(preparation_protocol: bool) -> Value {
        let mut reply = json!({"ok": true, "lease_protocol": 2, "job": {"id": 7, "handle": "s7",
            "resume": {"id": 7, "token": "ab", "key": {"class": 1, "ns": 9}, "running": false}}});
        if preparation_protocol {
            reply["preparation_protocol"] = json!(1);
        }
        reply
    }

    fn write(stream: &mut UnixStream, lines: &[Value]) {
        let text: String = lines.iter().map(|line| format!("{line}\n")).collect();
        stream.write_all(text.as_bytes()).unwrap();
    }

    fn request(prepares: bool) -> LeaseRequest {
        LeaseRequest {
            category: Category::Other,
            max_runtime_secs: None,
            expected_runtime_secs: Some(60),
            shutdown_grace_secs: None,
            mode: Mode::Shared,
            vram: Some(1 << 30),
            label: Some("place test".into()),
            priority: 0,
            group: None,
            requeued: false,
            cooperative: false,
            turn_secs: None,
            resume: None,
            watchdog: WatchdogPolicy::Standard,
            share: Some("kernel-test".into()),
            prepares,
            idle_only: false,
            idle_dwell_secs: None,
            prepare_lead_secs: None,
            startup: None,
            host_memory_bytes: None,
            max_priority: None,
            agent_id: None,
            identity: None,
            cluster: None,
            mean_power_alert_watts: None,
            mean_usage_alert_percent: None,
            continue_job: None,
            execution_target: None,
            notify_on_complete: false,
            notify_message: None,
            work_id: None,
            resume_cmd: Vec::new(),
            cwd: None,
            self_leased: false,
        }
    }

    #[test]
    fn an_entry_ready_on_arrival_keeps_a_grant_sent_with_an_old_format_reply() {
        let (socket, serving) = fake(
            "old-reply",
            vec![Box::new(|reader, stream| {
                assert_eq!(heard(reader)["op"], "lease");
                write(stream, &[reply(false), json!({"granted": true})]);
                assert_eq!(heard(reader)["op"], "release");
            })],
        );
        let mut lease = Lease::acquire(&socket, request(false), |_| {}).unwrap();
        assert_eq!(lease.id, 7);
        lease.release();
        serving.join().unwrap();
    }

    #[test]
    fn a_place_is_refused_by_a_gpu_switch_without_places_before_any_ready() {
        let (socket, serving) = fake(
            "old-daemon",
            vec![Box::new(|reader, stream| {
                assert_eq!(heard(reader)["prepares"], true);
                write(stream, &[reply(false)]);
                assert_eq!(heard(reader), Value::Null, "the client said nothing more, no Ready");
            })],
        );
        let refused = Lease::place(&socket, request(true), &|| Ok(())).err().unwrap();
        assert!(matches!(refused, PlaceError::Unavailable(_)), "{refused:?}");
        serving.join().unwrap();
    }

    #[test]
    fn unread_lines_of_a_told_place_survive_its_hand_over() {
        let (socket, serving) = fake(
            "unread",
            vec![Box::new(|reader, stream| {
                heard(reader);
                write(stream, &[reply(true), json!({"waiting": "placed: position 2"}), json!({"prepare": true}),
                    json!({"granted": true})]);
                assert_eq!(heard(reader)["op"], "preparation_wait");
                assert_eq!(heard(reader)["op"], "ready");
                assert_eq!(heard(reader)["op"], "release");
            })],
        );
        let mut reasons = Vec::new();
        let told = Lease::place(&socket, request(true), &|| Ok(()))
            .unwrap()
            .told(&|| Ok(()), &mut |reason| reasons.push(reason.to_owned()))
            .unwrap();
        assert_eq!(reasons, ["placed: position 2"]);
        let mut told = told;
        told.preparation_wait("waiting for host memory: 1 bytes", false).unwrap();
        let handover = told.handover();
        assert!(String::from_utf8_lossy(&handover.unread).contains("\"granted\":true"));
        assert_eq!(unsafe { libc::fcntl(handover.fd, libc::F_GETFD) } & libc::FD_CLOEXEC, 0, "it survives an exec");
        let fd = handover.fd;
        let told = Told::inherited(serde_json::from_str(&serde_json::to_string(&handover).unwrap()).unwrap()).unwrap();
        assert_ne!(unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC, 0, "an adopted place closes on exec");
        // The grant was read before the hand-over, and gpu-switch sends nothing after the Ready: the adopter
        // is granted from the bytes the hand-over carried.
        let mut lease = told
            .granted(ReadyFigures::of(&request(true)), |_| {}, &|| Ok(()))
            .unwrap();
        lease.release();
        serving.join().unwrap();
    }

    #[test]
    fn a_told_place_registered_again_untold_is_lost_and_a_kept_one_declares_its_wait_again() {
        let (socket, serving) = fake(
            "lost",
            vec![
                Box::new(|reader, stream| {
                    heard(reader);
                    write(stream, &[reply(true), json!({"prepare": true})]);
                }),
                Box::new(|reader, stream| {
                    assert_eq!(heard(reader)["resume"]["id"], 7);
                    let mut kept = reply(true);
                    kept["preparation"] = json!({"told": true, "ready": false, "parked": true});
                    write(stream, &[kept]);
                    let resent = heard(reader);
                    assert_eq!((resent["op"].clone(), resent["parked"].clone()), (json!("preparation_wait"), json!(true)));
                }),
                Box::new(|reader, stream| {
                    heard(reader);
                    let mut again = reply(true);
                    again["reregistered"] = json!(true);
                    write(stream, &[again]);
                }),
            ],
        );
        let mut told = Lease::place(&socket, request(true), &|| Ok(()))
            .unwrap()
            .told(&|| Ok(()), &mut |_| {})
            .unwrap();
        // gpu-switch went away after the first connection: the report reattaches and is declared again.
        std::thread::sleep(Duration::from_millis(100));
        told.preparation_wait("waiting for host memory: 12884901888 bytes", true).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let lost = told.preparation_wait("", false).unwrap_err();
        assert!(matches!(lost, PlaceError::Lost), "{lost:?}");
        assert_eq!(crate::front_end::place_exit(&lost), crate::front_end::PLACE_LOST);
        serving.join().unwrap();
    }

    #[test]
    fn a_transfer_acknowledged_by_the_resume_of_its_sender_is_done() {
        let child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let to = ProcessIdentity { pid: child.id(), birth: crate::procs::started(child.id()).unwrap() };
        let (socket, serving) = fake(
            "transfer",
            vec![
                Box::new(|reader, stream| {
                    heard(reader);
                    write(stream, &[reply(true), json!({"prepare": true})]);
                    assert_eq!(heard(reader)["op"], "transfer_place");
                    // Saved, then replaced before it answered.
                }),
                Box::new(move |reader, stream| {
                    let resume = heard(reader);
                    assert_eq!(resume["resume"]["id"], 7);
                    write(stream, &[json!({"ok": true, "transferred": to})]);
                }),
            ],
        );
        let mut told = Lease::place(&socket, request(true), &|| Ok(()))
            .unwrap()
            .told(&|| Ok(()), &mut |_| {})
            .unwrap();
        told.transfer(child.id()).unwrap();
        serving.join().unwrap();
        let mut child = child;
        child.kill().unwrap();
        child.wait().unwrap();
    }

    /// `reply` declaring card-loss protocol `protocol`, or none as an ed650d4 switch.
    fn declaring(mut reply: Value, protocol: Option<u64>) -> Value {
        if let Some(protocol) = protocol {
            reply["job"]["device_loss_protocol"] = json!(protocol);
        }
        reply
    }

    #[test]
    fn a_lease_reply_without_the_loss_capability_reports_unreported() {
        let (socket, serving) = fake(
            "loss-unreported",
            vec![Box::new(|reader, stream| {
                assert_eq!(heard(reader)["op"], "lease");
                write(stream, &[reply(false), json!({"granted": true})]);
                assert_eq!(heard(reader)["op"], "release");
            })],
        );
        let mut lease = Lease::acquire(&socket, request(false), |_| {}).unwrap();
        assert_eq!(lease.device_loss(), DeviceLossReport::Unreported);
        assert_eq!(lease.device_loss().text(), r#"{"state":"unreported"}"#);
        lease.release();
        serving.join().unwrap();
    }

    #[test]
    fn a_reattachment_that_changes_the_capability_leaves_the_session_unreported_from_then_on() {
        for (first, second) in [(Some(1), None), (None, Some(1))] {
            // Before the grant: the first connection ends unanswered, and the session reattaches.
            let (socket, serving) = fake(
                "loss-pre-grant",
                vec![
                    Box::new(move |reader, stream| {
                        heard(reader);
                        write(stream, &[declaring(reply(false), first)]);
                    }),
                    Box::new(move |reader, stream| {
                        assert!(heard(reader)["resume"].is_object());
                        write(stream, &[declaring(reply(false), second), json!({"granted": true})]);
                        assert_eq!(heard(reader)["op"], "release");
                    }),
                ],
            );
            let mut lease = Lease::acquire(&socket, request(false), |_| {}).unwrap();
            assert_eq!(lease.device_loss(), DeviceLossReport::Unreported, "{first:?} then {second:?}");
            lease.release();
            serving.join().unwrap();
            // After the grant: the watcher reconnects; a notice after the reply shows that it read the reply.
            let (socket, serving) = fake(
                "loss-watcher",
                vec![
                    Box::new(move |reader, stream| {
                        heard(reader);
                        write(stream, &[declaring(reply(false), first), json!({"granted": true})]);
                    }),
                    Box::new(move |reader, stream| {
                        assert_eq!(heard(reader)["resume"]["running"], true);
                        let violation = json!({"violation": {"rule": "no_vram", "run": 1, "text": "t", "at": 1.0}});
                        write(stream, &[declaring(reply(false), second), violation]);
                        assert_eq!(heard(reader)["op"], "release");
                    }),
                ],
            );
            let mut lease = Lease::acquire(&socket, request(false), |_| {}).unwrap();
            while lease.notices.lock().unwrap().warnings.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(lease.device_loss(), DeviceLossReport::Unreported, "{first:?} then {second:?}");
            lease.release();
            serving.join().unwrap();
        }
    }

    /// A place whose first connection declares `first` and whose pre-grant reattachment declares `second`, handed
    /// over as `gpu-run place` hands it to the program it executes, then granted to the inheriting session: the
    /// told session's report, and the inherited lease's. `name` is the calling test's own fake gpu-switch.
    fn handed_over(name: &str, first: Option<u64>, second: Option<u64>) -> (DeviceLossReport, DeviceLossReport) {
        let (socket, serving) = fake(
            name,
            vec![
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "lease");
                    write(stream, &[declaring(reply(true), first)]);
                }),
                Box::new(move |reader, stream| {
                    assert!(heard(reader)["resume"].is_object());
                    write(stream, &[declaring(reply(true), second), json!({"prepare": true})]);
                    assert_eq!(heard(reader)["op"], "ready");
                    write(stream, &[json!({"granted": true})]);
                    assert_eq!(heard(reader)["op"], "release");
                }),
            ],
        );
        let told = Lease::place(&socket, request(true), &|| Ok(())).unwrap().told(&|| Ok(()), &mut |_| {}).unwrap();
        let before = told.0.notices.report();
        // The hand-over crosses an exec as its JSON text, as in `GPU_QUEUE_PLACE`.
        let text = serde_json::to_string(&told.handover()).unwrap();
        let inherited = Told::inherited(serde_json::from_str(&text).unwrap()).unwrap();
        let mut lease = inherited.granted(ReadyFigures::of(&request(true)), |_| {}, &|| Ok(())).unwrap();
        let after = lease.device_loss();
        lease.release();
        serving.join().unwrap();
        (before, after)
    }

    #[test]
    fn a_handed_over_place_whose_session_reached_a_switch_without_the_capability_stays_unreported() {
        let (before, after) = handed_over("loss-handover-unreported", None, Some(1));
        assert_eq!(before, DeviceLossReport::Unreported, "the reattachment to protocol 1 is counted");
        assert_eq!(after, DeviceLossReport::Unreported, "the same session reached a switch without the capability");
    }

    #[test]
    fn a_handed_over_place_whose_every_connection_reports_reports_none() {
        let reports = handed_over("loss-handover-reportable", Some(1), Some(1));
        assert_eq!(reports, (DeviceLossReport::None, DeviceLossReport::None));
    }

    #[test]
    fn a_hand_over_without_a_capability_history_is_unreported() {
        let mut text = serde_json::to_value(PlaceHandover {
            fd: -1,
            socket: "switch.sock".into(),
            job: serde_json::from_value(declaring(reply(true), Some(1))["job"].clone()).unwrap(),
            request: request(true),
            unread: Vec::new(),
            capability: Capability::Reportable,
            target: None,
        })
        .unwrap();
        text.as_object_mut().unwrap().remove("capability");
        let handover: PlaceHandover = serde_json::from_value(text).unwrap();
        assert_eq!(handover.capability, Capability::Unreported, "an ed650d4 gpu-run's hand-over kept no history");
    }

    #[test]
    fn idle_only_place_and_lease_are_refused_by_old_daemon_without_echo() {
        let mut req = request(true);
        req.idle_only = true;
        req.idle_dwell_secs = Some(5.0);
        let (socket, serving) = fake(
            "old-idle",
            vec![
                Box::new(|reader, stream| {
                    let sent = heard(reader);
                    assert_eq!(sent["idle_only"], true);
                    write(stream, &[reply(true)]);
                }),
                Box::new(|reader, stream| {
                    let sent = heard(reader);
                    assert_eq!(sent["idle_only"], true);
                    write(stream, &[reply(true)]);
                }),
            ],
        );
        let err = Lease::place(&socket, req.clone(), &|| Ok(())).err().unwrap();
        assert!(matches!(err, PlaceError::Unavailable(_)), "{err:?}");
        assert_eq!(crate::front_end::place_exit(&err), crate::front_end::UNAVAILABLE);

        let mut direct = req;
        direct.prepares = false;
        let err = Lease::acquire_place_checked(&socket, direct, |_| {}, || Ok(())).err().unwrap();
        assert!(matches!(err, PlaceError::Unavailable(_)), "{err:?}");
        serving.join().unwrap();
    }

    #[test]
    fn revoked_idle_place_is_detected_nonblocking_and_eof_is_not_revocation() {
        let mut req = request(true);
        req.idle_only = true;
        let mut idle_reply = reply(true);
        idle_reply["job"]["idle_only"] = json!(true);
        let idle_reply_clone = idle_reply.clone();
        let (socket, serving) = fake(
            "revoked",
            vec![
                // Connection 1: Prepare, Waiting, then Revoked + close.
                Box::new(move |reader, stream| {
                    heard(reader);
                    write(
                        stream,
                        &[
                            idle_reply,
                            json!({"prepare": true}),
                            json!({"waiting": "something"}),
                            json!({"revoked": "idle-only place revoked: normal job arrived"}),
                        ],
                    );
                }),
                // Connection 2: Prepare, then bare EOF (daemon restart), NOT revocation.
                Box::new(move |reader, stream| {
                    heard(reader);
                    write(stream, &[idle_reply_clone, json!({"prepare": true})]);
                }),
            ],
        );
        let mut told = Lease::place(&socket, req.clone(), &|| Ok(()))
            .unwrap()
            .told(&|| Ok(()), &mut |_| {})
            .unwrap();
        assert!(told.fd() >= 0);
        assert_eq!(
            told.revoked().as_deref(),
            Some("idle-only place revoked: normal job arrived")
        );
        // Repeated check returns the cached reason, and preparation_wait / granted map to PlaceError::Revoked (74).
        let err = told.preparation_wait("loading", false).unwrap_err();
        assert!(matches!(err, PlaceError::Revoked(ref r) if r.contains("normal job arrived")), "{err:?}");
        assert_eq!(crate::front_end::place_exit(&err), crate::front_end::PLACE_LOST);
        assert!(crate::front_end::place_outage(&err).is_none());
        let err = told
            .granted(ReadyFigures::of(&req), |_| {}, &|| Ok(()))
            .err()
            .unwrap();
        assert!(matches!(err, PlaceError::Revoked(ref r) if r.contains("normal job arrived")), "{err:?}");

        // Bare EOF must NOT be treated as revoked (so daemon restarts still reattach).
        let mut told2 = Lease::place(&socket, req, &|| Ok(()))
            .unwrap()
            .told(&|| Ok(()), &mut |_| {})
            .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(told2.revoked(), None);
        serving.join().unwrap();
    }

    #[test]
    fn place_mux_preparation_wait_checks_protocol_buffers_events_and_replays_across_reconnect() {
        let mux_job = |id: u64, handle: &str| {
            json!({
                "id": id,
                "handle": handle,
                "resume": {"id": id, "token": "tok", "key": {"class": 1, "ns": id}, "running": false},
            })
        };
        let ext_target = json!({
            "gpu_id": "vast-7:0",
            "location": "external",
            "provider": "vast",
            "instance_id": "inst-7",
            "device_ordinal": 0,
        });

        // 1) Old daemon without place_mux_wait_protocol: connect succeeds, preparation_wait returns Unavailable.
        let (old_socket, old_serving) = fake(
            "mux-wait-old",
            vec![Box::new(move |reader, stream| {
                assert_eq!(heard(reader)["op"], "place_mux");
                write(stream, &[json!({"ok": true, "place_mux_protocol": 1})]);
                let add = heard(reader);
                assert_eq!(add["op"], "add");
                write(
                    stream,
                    &[json!({
                        "event": "added",
                        "client_id": "p1",
                        "job": mux_job(1, "s1"),
                        "preparation": {"told": true, "ready": false, "parked": false},
                    })],
                );
                // Client must not send preparation_wait to an old daemon; it closes cleanly.
                assert_eq!(heard(reader), Value::Null);
            })],
        );
        let mut old_mux = PlaceMux::connect(&old_socket).unwrap();
        old_mux.add("p1".into(), request(true)).unwrap();
        let err = old_mux
            .preparation_wait("p1", "waiting", true)
            .unwrap_err();
        assert!(matches!(err, PlaceError::Unavailable(ref m) if m.contains("place_mux_wait_protocol")), "{err:?}");
        old_mux.close();
        old_serving.join().unwrap();

        // 2) Full flow: buffers sibling Prepare, clears target on park, replays wait across reconnect, detects Lost.
        let ext_target_conn1 = ext_target.clone();
        let (socket, serving) = fake(
            "mux-wait-full",
            vec![
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({
                            "ok": true,
                            "place_mux_protocol": 1,
                            "place_mux_wait_protocol": 1,
                        })],
                    );
                    assert_eq!(heard(reader)["op"], "add");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p1",
                            "job": mux_job(1, "s1"),
                            "preparation": {
                                "told": true,
                                "ready": false,
                                "parked": false,
                                "target": ext_target_conn1,
                            },
                        })],
                    );
                    assert_eq!(heard(reader)["op"], "add");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p2",
                            "job": mux_job(2, "s2"),
                            "preparation": {"told": false, "ready": false, "parked": false},
                        })],
                    );
                    let wait1 = heard(reader);
                    assert_eq!(wait1["op"], "preparation_wait");
                    assert_eq!(wait1["client_id"], "p1");
                    assert_eq!(wait1["parked"], true);
                    // Emit sibling Prepare before PreparationWaitAck to verify buffering + ReadyFd wakeup.
                    write(
                        stream,
                        &[
                            json!({"event": "prepare", "client_id": "p2", "job_id": 2, "handle": "s2"}),
                            json!({"event": "preparation_wait_ack", "client_id": "p1"}),
                        ],
                    );
                    // Next command triggers disconnect before ack so reconnect_all runs.
                    let wait2 = heard(reader);
                    assert_eq!(wait2["op"], "preparation_wait");
                    assert_eq!(wait2["reason"], "");
                    assert_eq!(wait2["parked"], false);
                }),
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({
                            "ok": true,
                            "place_mux_protocol": 1,
                            "place_mux_wait_protocol": 1,
                        })],
                    );
                    // reconnect_all_skip restores p1 WITHOUT replaying its stale parked wait
                    // (since preparation_wait_inner will immediately resend the authoritative unpark),
                    // then restores p2.
                    let add1 = heard(reader);
                    assert_eq!(add1["op"], "add");
                    assert_eq!(add1["client_id"], "p1");
                    write(
                        stream,
                        &[
                            json!({
                                "event": "added",
                                "client_id": "p1",
                                "job": mux_job(1, "s1"),
                                "preparation": {"told": true, "ready": false, "parked": true},
                            }),
                            json!({"event": "prepare", "client_id": "p1", "job_id": 1, "handle": "s1"}),
                        ],
                    );
                    let add2 = heard(reader);
                    assert_eq!(add2["op"], "add");
                    assert_eq!(add2["client_id"], "p2");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p2",
                            "job": mux_job(2, "s2"),
                            "preparation": {"told": true, "ready": false, "parked": false},
                        })],
                    );
                    // Retried unpark command arrives directly after reconnect completes (no stale parked replay).
                    let retried = heard(reader);
                    assert_eq!(retried["op"], "preparation_wait");
                    assert_eq!(retried["client_id"], "p1");
                    assert_eq!(retried["reason"], "");
                    assert_eq!(retried["parked"], false);
                    write(
                        stream,
                        &[json!({"event": "preparation_wait_ack", "client_id": "p1"})],
                    );
                    // Next command disconnects and reconnect loses p1 via reregistered: true.
                    let wait3 = heard(reader);
                    assert_eq!(wait3["op"], "preparation_wait");
                }),
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({
                            "ok": true,
                            "place_mux_protocol": 1,
                            "place_mux_wait_protocol": 1,
                        })],
                    );
                    let add1 = heard(reader);
                    assert_eq!(add1["client_id"], "p1");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p1",
                            "job": mux_job(1, "s1"),
                            "reregistered": true,
                        })],
                    );
                    let cancel1 = heard(reader);
                    assert_eq!(cancel1["op"], "cancel");
                    assert_eq!(cancel1["client_id"], "p1");
                    write(stream, &[json!({"event": "cancelled", "client_id": "p1"})]);
                    let add2 = heard(reader);
                    assert_eq!(add2["client_id"], "p2");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p2",
                            "job": mux_job(2, "s2"),
                            "preparation": {"told": true, "ready": false, "parked": false},
                        })],
                    );
                }),
            ],
        );
        let mut mux = PlaceMux::connect(&socket).unwrap();
        let unknown_err = mux.preparation_wait("missing", "w", true).unwrap_err();
        assert!(matches!(unknown_err, PlaceError::Refused(_)), "{unknown_err:?}");

        let added1 = mux.add("p1".into(), request(true)).unwrap();
        assert!(added1.told);
        assert!(added1.target.is_some());
        mux.add("p2".into(), request(true)).unwrap();

        mux.preparation_wait("p1", "waiting for host memory", true).unwrap();
        assert!(mux.tracked.get("p1").unwrap().target.is_none());
        assert_eq!(
            mux.tracked.get("p1").unwrap().waiting,
            Some(("waiting for host memory".into(), true))
        );

        // ReadyFd must be signaled for the buffered Prepare event of p2.
        let mut pfd = libc::pollfd {
            fd: mux.fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        assert!(unsafe { libc::poll(&mut pfd, 1, 50) } > 0);
        let ev = mux.next_event(Some(Duration::from_millis(50)), &|| Ok(())).unwrap();
        assert!(matches!(ev, Some(PlaceMuxEvent::Prepare { ref client_id, .. }) if client_id == "p2"), "{ev:?}");

        // Unpark across disconnect: skips stale parked replay and sends only the authoritative unpark.
        mux.preparation_wait("p1", "", false).unwrap();
        assert_eq!(
            mux.tracked.get("p1").unwrap().waiting,
            Some((String::new(), false))
        );

        // Lost told place across disconnect returns PlaceError::Lost.
        let lost = mux.preparation_wait("p1", "again", false).unwrap_err();
        assert!(matches!(lost, PlaceError::Lost), "{lost:?}");

        mux.close();
        serving.join().unwrap();

        // 3) Post-ack unpark replay across disconnect (plus second disconnect mid-wait-replay),
        //    buffered Prepare target-resurrection immunity, newline normalization, and concurrent
        //    Revoked stray-Error draining.
        let ext_target_buf = ext_target.clone();
        let (edge_socket, edge_serving) = fake(
            "mux-wait-edges",
            vec![
                // Conn 1: add p1 (untold), add p2 (told) -> p1 receives Prepare(ext) buffered while
                // p2 is added -> p1 parks (clearing target) -> p1 unparks with "\nignored" (normalized
                // to ("", false)) -> disconnect triggers reconnect_all via next_event().
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({"ok": true, "place_mux_protocol": 1, "place_mux_wait_protocol": 1})],
                    );
                    assert_eq!(heard(reader)["client_id"], "p1");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p1",
                            "job": mux_job(1, "s1"),
                            "preparation": {"told": false, "ready": false, "parked": false},
                        })],
                    );
                    assert_eq!(heard(reader)["client_id"], "p2");
                    write(
                        stream,
                        &[
                            json!({
                                "event": "prepare",
                                "client_id": "p1",
                                "job_id": 1,
                                "handle": "s1",
                                "target": ext_target_buf,
                            }),
                            json!({
                                "event": "added",
                                "client_id": "p2",
                                "job": mux_job(2, "s2"),
                                "preparation": {"told": true, "ready": false, "parked": false},
                            }),
                        ],
                    );
                    let park = heard(reader);
                    assert_eq!(park["op"], "preparation_wait");
                    assert_eq!(park["client_id"], "p1");
                    assert_eq!(park["reason"], "waiting");
                    assert_eq!(park["parked"], true);
                    write(stream, &[json!({"event": "preparation_wait_ack", "client_id": "p1"})]);

                    let norm_unpark = heard(reader);
                    assert_eq!(norm_unpark["op"], "preparation_wait");
                    assert_eq!(norm_unpark["client_id"], "p1");
                    assert_eq!(norm_unpark["reason"], "");
                    assert_eq!(norm_unpark["parked"], false);
                    write(stream, &[json!({"event": "preparation_wait_ack", "client_id": "p1"})]);

                    // Disconnect before next_event reads anything -> triggers reconnect_all!
                }),
                // Conn 2: reconnect_all restores p1, sends replayed unpark ("", false), then
                // drops mid-wait-replay to test retry inside reconnect_all!
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({"ok": true, "place_mux_protocol": 1, "place_mux_wait_protocol": 1})],
                    );
                    assert_eq!(heard(reader)["client_id"], "p1");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p1",
                            "job": mux_job(1, "s1"),
                            "preparation": {"told": true, "ready": false, "parked": true},
                        })],
                    );
                    let replay = heard(reader);
                    assert_eq!(replay["op"], "preparation_wait");
                    assert_eq!(replay["client_id"], "p1");
                    assert_eq!(replay["reason"], "");
                    assert_eq!(replay["parked"], false);
                    // Drop connection right before sending ack!
                }),
                // Conn 3: reconnect_all retries, replays unpark ("", false) for p1, restores p2,
                // then tests concurrent Revoked + stray Error drain + client_id reuse.
                Box::new(move |reader, stream| {
                    assert_eq!(heard(reader)["op"], "place_mux");
                    write(
                        stream,
                        &[json!({"ok": true, "place_mux_protocol": 1, "place_mux_wait_protocol": 1})],
                    );
                    assert_eq!(heard(reader)["client_id"], "p1");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p1",
                            "job": mux_job(1, "s1"),
                            "preparation": {"told": true, "ready": false, "parked": true},
                        })],
                    );
                    let replay = heard(reader);
                    assert_eq!(replay["op"], "preparation_wait");
                    assert_eq!(replay["client_id"], "p1");
                    assert_eq!(replay["reason"], "");
                    assert_eq!(replay["parked"], false);
                    write(stream, &[json!({"event": "preparation_wait_ack", "client_id": "p1"})]);

                    assert_eq!(heard(reader)["client_id"], "p2");
                    write(
                        stream,
                        &[
                            json!({
                                "event": "added",
                                "client_id": "p2",
                                "job": mux_job(2, "s2"),
                                "preparation": {"told": true, "ready": false, "parked": false},
                            }),
                            json!({"event": "waiting", "client_id": "p2", "waiting": "ok"}),
                        ],
                    );

                    // Concurrent Revoked arrives right before daemon replies Error to p2's PreparationWait.
                    let w_rev = heard(reader);
                    assert_eq!(w_rev["op"], "preparation_wait");
                    assert_eq!(w_rev["client_id"], "p2");
                    write(
                        stream,
                        &[
                            json!({"event": "revoked", "client_id": "p2", "reason": "host restart"}),
                            json!({"event": "error", "client_id": "p2", "error": "unknown place_mux client_id"}),
                        ],
                    );

                    // Reusing client_id "p2" in add() must succeed without matching the drained Error.
                    let readd = heard(reader);
                    assert_eq!(readd["op"], "add");
                    assert_eq!(readd["client_id"], "p2");
                    write(
                        stream,
                        &[json!({
                            "event": "added",
                            "client_id": "p2",
                            "job": mux_job(3, "s3"),
                            "preparation": {"told": false, "ready": false, "parked": false},
                        })],
                    );
                }),
            ],
        );

        let mut edge = PlaceMux::connect(&edge_socket).unwrap();
        edge.add("p1".into(), request(true)).unwrap();
        edge.add("p2".into(), request(true)).unwrap();
        // Prepare(ext) for p1 was buffered while adding p2, setting told=true and target=Some(ext).
        assert!(edge.tracked.get("p1").unwrap().target.is_some());

        edge.preparation_wait("p1", "waiting\nsecond line", true).unwrap();
        assert!(edge.tracked.get("p1").unwrap().target.is_none());
        // Popping the buffered Prepare event must NOT resurrect the cleared external target.
        let popped = edge.next_event(Some(Duration::from_millis(50)), &|| Ok(())).unwrap();
        assert!(matches!(popped, Some(PlaceMuxEvent::Prepare { ref client_id, .. }) if client_id == "p1"));
        assert!(
            edge.tracked.get("p1").unwrap().target.is_none(),
            "popping buffered Prepare must not resurrect cleared target after park"
        );

        // Leading-newline reason normalizes to ("", false), unparking p1 cleanly.
        edge.preparation_wait("p1", "\nignored", true).unwrap();
        assert_eq!(
            edge.tracked.get("p1").unwrap().waiting,
            Some((String::new(), false))
        );

        // next_event hits EOF on Conn 1, drops mid-unpark-replay on Conn 2, succeeds on Conn 3.
        let ev = edge.next_event(Some(Duration::from_secs(2)), &|| Ok(())).unwrap();
        assert!(matches!(ev, Some(PlaceMuxEvent::Waiting { ref client_id, .. }) if client_id == "p2"), "{ev:?}");

        // Concurrent Revoked drains the daemon's stray Error reply so reusing "p2" in add() works.
        let rev = edge.preparation_wait("p2", "waiting", true).unwrap_err();
        assert!(matches!(rev, PlaceError::Revoked(ref r) if r == "host restart"), "{rev:?}");
        let readded = edge.add("p2".into(), request(true)).unwrap();
        assert_eq!(readded.job.id, 3);

        edge.close();
        edge_serving.join().unwrap();
    }
}
