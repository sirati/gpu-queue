//! Lean standalone stdio multiplexer and wait front-end for `compile-queue` and `gpu-switch`.
//! Links only `std`, `libc`, `serde`, `serde_json`, and `sha2` with a single-threaded `libc::poll` loop
//! so steady-state RSS stays around 1-2 MiB.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, RawFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{SocketAddr, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
const EXIT_USAGE: u8 = 2;
#[allow(dead_code)]
const EXIT_PLACE_LOST: u8 = 74;
#[allow(dead_code)]
const EXIT_UNAVAILABLE: u8 = 75;
#[allow(dead_code)]
const EXIT_CANCELLED: u8 = 125;
#[allow(dead_code)]
const EXIT_NOT_EXECUTABLE: u8 = 126;
#[allow(dead_code)]
const EXIT_NOT_FOUND: u8 = 127;

const PROTOCOL_LIMIT: usize = 16 * 1024 * 1024;
const HTTP_RESPONSE_LIMIT: usize = 64 * 1024 * 1024;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const POLL_INTERVAL_MS: libc::c_int = 100;

static TERMINATED: AtomicBool = AtomicBool::new(false);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

const USAGE: &str = "\
usage: gpu-queue-mux <subcommand> [options]

subcommands:
  serve [--state-dir PATH] [--gpu-socket PATH]
      Long-lived stdio JSON-lines multiplexer for compile-queue host_memory_mux,
      gpu-switch place_mux, and compile-queue group_wait.

  wait-group --group-id G [--state-dir PATH] [--cancel-file PATH]
             [--outage-file PATH] [--result-env VAR] [-- ARGV...]
      Wait for a compile-queue group, then exec ARGV in place (or print result JSON).

  wait-http (--unix-sock PATH | --tcp HOST:PORT) (--get URL_PATH | --post URL_PATH [--body-file FILE])
            [--cancel-file PATH] [--timeout-secs SECS] [--result-file FILE] [-- ARGV...]
      Wait for an HTTP/1.1 response over a Unix domain or TCP socket, then exec ARGV in place
      (or write the body to stdout).

  wait-remote [--rpc-sock PATH]
              (--job-id ID | --exec-id ID | --submit-job-file FILE | --submit-exec-file FILE
               | --submit-jobs-file FILE | --submit-execs-file FILE)
              [--cancel-file PATH] [--timeout-secs SECS] [--result-file FILE] [-- ARGV...]
      Submit and/or await cute-remote-broker jobs or execs over its push-RPC Unix socket
      with zero polling (~1.5 MiB RSS), cancel pending remote work on SIGTERM or --cancel-file,
      write the result JSON, and optionally exec ARGV in place.";

extern "C" fn handle_term_signal(_sig: libc::c_int) {
    TERMINATED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handle_term_signal as *const () as libc::sighandler_t;
        // Omit SA_RESTART so libc::poll wakes immediately with EINTR.
        action.sa_flags = 0;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
        libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
    }
}

fn reset_signals_for_exec() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
        libc::signal(libc::SIGTERM, libc::SIG_DFL);
        libc::signal(libc::SIGINT, libc::SIG_DFL);
    }
}

fn terminated() -> bool {
    TERMINATED.load(Ordering::SeqCst)
}

fn exec_failure_code(error: &io::Error) -> u8 {
    match error.kind() {
        ErrorKind::NotFound => EXIT_NOT_FOUND,
        _ => EXIT_NOT_EXECUTABLE,
    }
}

fn exec_argv(argv: &[OsString], envs: &[(&str, &str)]) -> ExitCode {
    reset_signals_for_exec();
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let error = cmd.exec();
    eprintln!("gpu-queue-mux: exec {:?}: {error}", argv[0]);
    ExitCode::from(exec_failure_code(&error))
}

/// Reads `/proc/<pid>/stat` and returns the process start time (field 22) if the process is live
/// and not a zombie, matching `gpu_arbiter::procs::living`.
fn proc_birth(pid: u32) -> Option<u64> {
    let path = format!("/proc/{pid}/stat");
    let mut file = File::open(&path).ok()?;
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 4096];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    let stat = std::str::from_utf8(&buf).ok()?;
    let end = stat.rfind(')')?;
    let tail = stat.get(end + 2..)?;
    let mut fields = tail.split_whitespace();
    let state = fields.next()?;
    if state.starts_with('Z') {
        return None;
    }
    // Index 0 after ") " is state; index 19 is starttime (field 22 overall).
    // After consuming index 0 via next(), index 19 is nth(18).
    fields.nth(18)?.parse::<u64>().ok()
}

fn default_state_dir() -> PathBuf {
    PathBuf::from(format!("/var/tmp/rust-compile-{}", unsafe { libc::getuid() }))
}

fn default_gpu_socket() -> PathBuf {
    match std::env::var_os("GPU_SWITCH_SOCKET") {
        Some(val) if !val.is_empty() => PathBuf::from(val),
        _ => PathBuf::from("/run/gpu-switch/host.sock"),
    }
}

/// Matches `gpu_arbiter::compiler::endpoint` exactly.
fn compile_endpoint(canonical_state: &Path) -> Result<SocketAddr, String> {
    let digest = Sha256::digest(canonical_state.as_os_str().as_bytes());
    let mut suffix = String::with_capacity(24);
    for b in &digest[..12] {
        let _ = write!(suffix, "{b:02x}");
    }
    let name = format!("rust-compile-{}-{suffix}", unsafe { libc::getuid() });
    SocketAddr::from_abstract_name(name.as_bytes()).map_err(|e| e.to_string())
}

fn verify_peer_uid(stream: &UnixStream) -> Result<(), String> {
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(format!("SO_PEERCRED failed: {}", io::Error::last_os_error()));
    }
    if cred.uid != unsafe { libc::getuid() } {
        return Err("compile-queue daemon belongs to another user".into());
    }
    Ok(())
}

fn connect_compile_queue(state_dir: &Path) -> Result<(UnixStream, PathBuf), String> {
    let canonical = std::fs::canonicalize(state_dir)
        .map_err(|e| format!("compile-queue state dir {}: {e}", state_dir.display()))?;
    let addr = compile_endpoint(&canonical)?;
    let mut attempts = 0u32;
    let stream = loop {
        match UnixStream::connect_addr(&addr) {
            Ok(s) => break s,
            Err(e)
                if matches!(e.raw_os_error(), Some(libc::EAGAIN | libc::EINTR))
                    && attempts < 5 =>
            {
                attempts += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                return Err(format!(
                    "cannot connect to compile-queue for {}: {e}",
                    canonical.display()
                ));
            }
        }
    };
    verify_peer_uid(&stream)?;
    Ok((stream, canonical))
}

fn generate_claim_id() -> String {
    if let Ok(uuid) = std::fs::read_to_string("/proc/sys/kernel/random/uuid") {
        let trimmed = uuid.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return trimmed.to_owned();
        }
    }
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("mux-{}-{seq}", std::process::id())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| format!("path {} names no file", path.display()))?;
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id(),
        seq
    ));
    let written = (|| -> io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
        Ok(())
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written.map_err(|e| format!("write {}: {e}", path.display()))
}

#[derive(Serialize)]
struct Outage<'a> {
    source: &'a str,
    operation: &'a str,
    reason: &'a str,
}

fn write_outage_file(path: Option<&Path>, source: &str, operation: &str, reason: &str) {
    let Some(path) = path else {
        return;
    };
    let outage = Outage {
        source,
        operation,
        reason,
    };
    match serde_json::to_vec(&outage) {
        Ok(mut bytes) => {
            bytes.push(b'\n');
            if let Err(err) = atomic_write(path, &bytes) {
                eprintln!("gpu-queue-mux: {err}");
            }
        }
        Err(err) => eprintln!("gpu-queue-mux: serialize outage: {err}"),
    }
}

#[derive(Serialize)]
struct ClaimHandover<'a> {
    claim_id: &'a str,
    memory_bytes: u64,
    state_dir: &'a Path,
}

struct LineConn {
    stream: UnixStream,
    read_buf: Vec<u8>,
    write_buf: Vec<u8>,
    write_pos: usize,
}

enum ReadStep {
    Open,
    Closed,
    Error(String),
}

impl LineConn {
    fn from_nonblocking(stream: UnixStream, initial_read: Vec<u8>) -> Result<Self, String> {
        stream
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking: {e}"))?;
        Ok(Self {
            stream,
            read_buf: initial_read,
            write_buf: Vec::new(),
            write_pos: 0,
        })
    }

    fn fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }

    fn has_pending_write(&self) -> bool {
        self.write_pos < self.write_buf.len()
    }

    fn has_complete_line(&self) -> bool {
        self.read_buf.contains(&b'\n')
    }

    fn poll_events(&self) -> libc::c_short {
        if self.has_pending_write() {
            libc::POLLIN | libc::POLLOUT
        } else {
            libc::POLLIN
        }
    }

    fn queue_json(&mut self, value: &Value) -> Result<(), String> {
        let mut encoded = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        encoded.push(b'\n');
        self.write_buf.extend_from_slice(&encoded);
        self.flush_nonblocking()
    }

    fn flush_nonblocking(&mut self) -> Result<(), String> {
        while self.write_pos < self.write_buf.len() {
            match self.stream.write(&self.write_buf[self.write_pos..]) {
                Ok(0) => return Err("socket closed during write".into()),
                Ok(n) => self.write_pos += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => return Err(format!("socket write error: {e}")),
            }
        }
        if self.write_pos == self.write_buf.len() {
            self.write_buf.clear();
            self.write_pos = 0;
        } else if self.write_pos > 65536 {
            self.write_buf.drain(..self.write_pos);
            self.write_pos = 0;
        }
        Ok(())
    }

    fn read_nonblocking(&mut self) -> ReadStep {
        let mut chunk = [0u8; 8192];
        loop {
            match self.stream.read(&mut chunk) {
                Ok(0) => return ReadStep::Closed,
                Ok(n) => {
                    if self.read_buf.len() + n > PROTOCOL_LIMIT {
                        return ReadStep::Error("protocol line exceeds 16 MiB limit".into());
                    }
                    self.read_buf.extend_from_slice(&chunk[..n]);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return ReadStep::Open,
                Err(e) => return ReadStep::Error(format!("socket read error: {e}")),
            }
        }
    }

    fn take_lines(&mut self) -> Vec<Vec<u8>> {
        let mut lines = Vec::new();
        let mut start = 0usize;
        while let Some(rel) = self.read_buf[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel;
            let mut line = self.read_buf[start..end].to_vec();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            lines.push(line);
            start = end + 1;
        }
        if start > 0 {
            self.read_buf.drain(..start);
        }
        lines
    }
}

fn perform_handshake(
    mut stream: UnixStream,
    handshake_req: &Value,
) -> Result<(LineConn, Value), String> {
    stream
        .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    stream
        .set_write_timeout(Some(HANDSHAKE_TIMEOUT))
        .map_err(|e| format!("set_write_timeout: {e}"))?;
    let mut req_bytes = serde_json::to_vec(handshake_req).map_err(|e| e.to_string())?;
    req_bytes.push(b'\n');
    stream
        .write_all(&req_bytes)
        .map_err(|e| format!("handshake write failed: {e}"))?;

    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 4096];
    let nl_pos = loop {
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            break pos;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err("daemon disconnected before handshake reply".into()),
            Ok(n) => {
                if buf.len() + n > PROTOCOL_LIMIT {
                    return Err("handshake reply exceeds protocol limit".into());
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("handshake read failed: {e}")),
        }
    };
    let reply: Value = serde_json::from_slice(&buf[..nl_pos])
        .map_err(|e| format!("invalid handshake JSON: {e}"))?;
    let tail = buf[nl_pos + 1..].to_vec();
    stream
        .set_read_timeout(None)
        .map_err(|e| format!("clear read timeout: {e}"))?;
    stream
        .set_write_timeout(None)
        .map_err(|e| format!("clear write timeout: {e}"))?;
    let conn = LineConn::from_nonblocking(stream, tail)?;
    Ok((conn, reply))
}

// ---------------------------------------------------------------------------
// Subcommand 1: serve
// ---------------------------------------------------------------------------

struct ClaimEntry {
    memory_bytes: u64,
    registered: bool,
}

struct PlaceEntry {
    request: Value,
    job: Option<Value>,
    registered: bool,
}

struct GroupWait {
    id: u64,
    group_id: String,
    conn: LineConn,
}

#[derive(Clone, Copy)]
enum PollTarget {
    Stdin,
    ClaimMux,
    PlaceMux,
    GroupWait(u64),
}

struct ServeState {
    state_dir: PathBuf,
    canonical_state_dir: Option<PathBuf>,
    gpu_socket: PathBuf,
    claim_mux: Option<LineConn>,
    place_mux: Option<LineConn>,
    claims: HashMap<String, ClaimEntry>,
    places: HashMap<String, PlaceEntry>,
    group_waits: Vec<GroupWait>,
    stdin_buf: Vec<u8>,
}

impl ServeState {
    fn new(state_dir: PathBuf, gpu_socket: PathBuf) -> Self {
        Self {
            state_dir,
            canonical_state_dir: None,
            gpu_socket,
            claim_mux: None,
            place_mux: None,
            claims: HashMap::new(),
            places: HashMap::new(),
            group_waits: Vec::new(),
            stdin_buf: Vec::new(),
        }
    }

    fn emit(&self, value: &Value) -> io::Result<()> {
        let mut line = serde_json::to_vec(value)
            .map_err(|e| io::Error::new(ErrorKind::Other, e.to_string()))?;
        line.push(b'\n');
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(&line)?;
        lock.flush()
    }

    fn ensure_claim_mux(&mut self) -> Result<(), String> {
        if self.claim_mux.is_some() {
            return Ok(());
        }
        let (stream, canonical) = connect_compile_queue(&self.state_dir)?;
        let (conn, reply) =
            perform_handshake(stream, &json!({"protocol": 1, "op": "host_memory_mux"}))?;
        let proto_ok = if let Some(val_proto) = reply.get("value").and_then(|v| v.get("protocol")) {
            val_proto.as_u64() == Some(1)
        } else {
            reply.get("protocol").and_then(|v| v.as_u64()) == Some(1)
        };
        if reply.get("ok").and_then(|v| v.as_bool()) != Some(true) || !proto_ok {
            let reason = reply
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("compile-queue does not support host_memory_mux protocol 1");
            return Err(reason.to_owned());
        }
        self.canonical_state_dir = Some(canonical);
        self.claim_mux = Some(conn);
        Ok(())
    }

    fn ensure_place_mux(&mut self) -> Result<(), String> {
        if self.place_mux.is_some() {
            return Ok(());
        }
        let stream = UnixStream::connect(&self.gpu_socket).map_err(|e| {
            format!(
                "cannot connect to gpu-switch at {}: {e}",
                self.gpu_socket.display()
            )
        })?;
        let (conn, reply) = perform_handshake(stream, &json!({"op": "place_mux"}))?;
        let ok = reply.get("ok").and_then(|v| v.as_bool()) == Some(true)
            && reply.get("place_mux_protocol").and_then(|v| v.as_u64()) == Some(1);
        if !ok {
            let reason = reply
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("gpu-switch does not support place_mux_protocol 1");
            return Err(reason.to_owned());
        }
        self.place_mux = Some(conn);
        Ok(())
    }

    fn on_claim_mux_disconnect(&mut self, reason: &str) -> io::Result<()> {
        self.claim_mux = None;
        let ids: Vec<String> = self.claims.drain().map(|(id, _)| id).collect();
        for claim_id in ids {
            self.emit(&json!({
                "event": "claim_failed",
                "claim_id": claim_id,
                "error": reason,
            }))?;
        }
        Ok(())
    }

    fn on_place_mux_disconnect(&mut self, reason: &str) -> io::Result<()> {
        self.place_mux = None;
        let ids: Vec<String> = self.places.drain().map(|(id, _)| id).collect();
        for client_id in ids {
            self.emit(&json!({
                "event": "place_closed",
                "client_id": client_id,
                "reason": reason,
            }))?;
        }
        Ok(())
    }

    fn handle_stdin_line(&mut self, raw: &[u8]) -> io::Result<()> {
        let trimmed = match std::str::from_utf8(raw) {
            Ok(s) => s.trim(),
            Err(e) => {
                return self.emit(&json!({
                    "event": "error",
                    "op": Value::Null,
                    "code": "invalid",
                    "error": format!("non-UTF-8 command: {e}"),
                }));
            }
        };
        if trimmed.is_empty() {
            return Ok(());
        }
        let cmd: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return self.emit(&json!({
                    "event": "error",
                    "op": Value::Null,
                    "code": "invalid",
                    "error": format!("invalid JSON command: {e}"),
                }));
            }
        };
        let op = cmd.get("op").and_then(|v| v.as_str()).unwrap_or("");
        match op {
            "ping" => self.emit(&json!({"event": "pong"})),
            "claim_register" => self.cmd_claim_register(&cmd),
            "claim_cancel" => self.cmd_claim_cancel(&cmd),
            "claim_transfer" => self.cmd_claim_transfer(&cmd),
            "place_add" => self.cmd_place_add(&cmd),
            "place_cancel" => self.cmd_place_cancel(&cmd),
            "place_transfer" => self.cmd_place_transfer(&cmd),
            "group_wait" => self.cmd_group_wait(&cmd),
            other => self.emit(&json!({
                "event": "error",
                "op": other,
                "code": "invalid",
                "error": format!("unknown op: {other:?}"),
            })),
        }
    }

    fn cmd_claim_register(&mut self, cmd: &Value) -> io::Result<()> {
        let claim_id = match cmd.get("claim_id").and_then(|v| v.as_str()) {
            Some(s) if !s.is_empty() => s.to_owned(),
            _ => generate_claim_id(),
        };
        let Some(memory_bytes) = cmd.get("memory_bytes").and_then(|v| v.as_u64()) else {
            return self.emit(&json!({
                "event": "error",
                "op": "claim_register",
                "claim_id": claim_id,
                "code": "invalid",
                "error": "claim_register requires integer memory_bytes",
            }));
        };
        let label = cmd
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let priority = cmd.get("priority").and_then(|v| v.as_i64()).unwrap_or(0);
        let purpose = cmd.get("purpose").cloned().unwrap_or(Value::Null);
        let gpu_place_handle = cmd.get("gpu_place_handle").cloned().unwrap_or(Value::Null);

        if let Err(err) = self.ensure_claim_mux() {
            return self.emit(&json!({
                "event": "error",
                "op": "claim_register",
                "claim_id": claim_id,
                "code": "unavailable",
                "error": err,
            }));
        }

        let req = json!({
            "op": "register",
            "claim_id": claim_id,
            "memory_bytes": memory_bytes,
            "label": label,
            "priority": priority,
            "purpose": purpose,
            "gpu_place_handle": gpu_place_handle,
        });
        let write_res = self
            .claim_mux
            .as_mut()
            .expect("connected")
            .queue_json(&req);
        if let Err(err) = write_res {
            if self.claims.is_empty() {
                self.claim_mux = None;
                let retry = self.ensure_claim_mux().and_then(|()| {
                    self.claim_mux
                        .as_mut()
                        .expect("connected")
                        .queue_json(&req)
                });
                if let Err(retry_err) = retry {
                    self.claim_mux = None;
                    return self.emit(&json!({
                        "event": "error",
                        "op": "claim_register",
                        "claim_id": claim_id,
                        "code": "unavailable",
                        "error": retry_err,
                    }));
                }
            } else {
                self.on_claim_mux_disconnect(&err)?;
                return self.emit(&json!({
                    "event": "error",
                    "op": "claim_register",
                    "claim_id": claim_id,
                    "code": "unavailable",
                    "error": err,
                }));
            }
        }
        self.claims.entry(claim_id).or_insert(ClaimEntry {
            memory_bytes,
            registered: false,
        });
        Ok(())
    }

    fn cmd_claim_cancel(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(claim_id) = cmd.get("claim_id").and_then(|v| v.as_str()) else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": Value::Null,
                "error": "claim_cancel requires claim_id",
            }));
        };
        let Some(conn) = self.claim_mux.as_mut() else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": "host_memory_mux is not connected",
            }));
        };
        if let Err(err) = conn.queue_json(&json!({"op": "cancel", "claim_id": claim_id})) {
            self.on_claim_mux_disconnect(&err)?;
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": err,
            }));
        }
        Ok(())
    }

    fn cmd_claim_transfer(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(claim_id) = cmd.get("claim_id").and_then(|v| v.as_str()) else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": Value::Null,
                "error": "claim_transfer requires claim_id",
            }));
        };
        let Some(pid_u64) = cmd.get("pid").and_then(|v| v.as_u64()) else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": "claim_transfer requires integer pid",
            }));
        };
        let Ok(pid) = u32::try_from(pid_u64) else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": format!("invalid pid: {pid_u64}"),
            }));
        };
        let Some(birth) = proc_birth(pid) else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": format!("transfer target pid {pid} is gone or unreadable"),
            }));
        };
        let Some(conn) = self.claim_mux.as_mut() else {
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": "host_memory_mux is not connected",
            }));
        };
        let req = json!({
            "op": "transfer",
            "claim_id": claim_id,
            "target_pid": pid,
            "target_birth": birth,
        });
        if let Err(err) = conn.queue_json(&req) {
            self.on_claim_mux_disconnect(&err)?;
            return self.emit(&json!({
                "event": "claim_error",
                "claim_id": claim_id,
                "error": err,
            }));
        }
        Ok(())
    }

    fn cmd_place_add(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(client_id) = cmd
            .get("client_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        else {
            return self.emit(&json!({
                "event": "error",
                "op": "place_add",
                "client_id": Value::Null,
                "code": "invalid",
                "error": "place_add requires non-empty client_id",
            }));
        };
        let Some(req_val) = cmd.get("request").filter(|v| v.is_object()) else {
            return self.emit(&json!({
                "event": "error",
                "op": "place_add",
                "client_id": client_id,
                "code": "invalid",
                "error": "place_add requires request object",
            }));
        };
        if self.places.contains_key(client_id) {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": format!("duplicate active client_id: {client_id}"),
            }));
        }
        if let Err(err) = self.ensure_place_mux() {
            return self.emit(&json!({
                "event": "error",
                "op": "place_add",
                "client_id": client_id,
                "code": "unavailable",
                "error": err,
            }));
        }
        let mut request = req_val.clone();
        if let Some(obj) = request.as_object_mut() {
            obj.insert("prepares".into(), json!(true));
        }
        let wire = json!({
            "op": "add",
            "client_id": client_id,
            "request": request,
        });
        let write_res = self
            .place_mux
            .as_mut()
            .expect("connected")
            .queue_json(&wire);
        if let Err(err) = write_res {
            if self.places.is_empty() {
                self.place_mux = None;
                let retry = self.ensure_place_mux().and_then(|()| {
                    self.place_mux
                        .as_mut()
                        .expect("connected")
                        .queue_json(&wire)
                });
                if let Err(retry_err) = retry {
                    self.place_mux = None;
                    return self.emit(&json!({
                        "event": "error",
                        "op": "place_add",
                        "client_id": client_id,
                        "code": "unavailable",
                        "error": retry_err,
                    }));
                }
            } else {
                self.on_place_mux_disconnect(&err)?;
                return self.emit(&json!({
                    "event": "error",
                    "op": "place_add",
                    "client_id": client_id,
                    "code": "unavailable",
                    "error": err,
                }));
            }
        }
        self.places.insert(
            client_id.to_owned(),
            PlaceEntry {
                request,
                job: None,
                registered: false,
            },
        );
        Ok(())
    }

    fn cmd_place_cancel(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(client_id) = cmd.get("client_id").and_then(|v| v.as_str()) else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": Value::Null,
                "error": "place_cancel requires client_id",
            }));
        };
        let reason = cmd.get("reason").and_then(|v| v.as_str()).unwrap_or("");
        let Some(conn) = self.place_mux.as_mut() else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": "place_mux is not connected",
            }));
        };
        let wire = json!({
            "op": "cancel",
            "client_id": client_id,
            "reason": reason,
        });
        if let Err(err) = conn.queue_json(&wire) {
            self.on_place_mux_disconnect(&err)?;
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": err,
            }));
        }
        Ok(())
    }

    fn cmd_place_transfer(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(client_id) = cmd.get("client_id").and_then(|v| v.as_str()) else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": Value::Null,
                "error": "place_transfer requires client_id",
            }));
        };
        let Some(pid_u64) = cmd.get("pid").and_then(|v| v.as_u64()) else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": "place_transfer requires integer pid",
            }));
        };
        let Ok(pid) = u32::try_from(pid_u64) else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": format!("invalid pid: {pid_u64}"),
            }));
        };
        let Some(birth) = proc_birth(pid) else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": format!("transfer target pid {pid} is gone or unreadable"),
            }));
        };
        let Some(conn) = self.place_mux.as_mut() else {
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": "place_mux is not connected",
            }));
        };
        let wire = json!({
            "op": "transfer",
            "client_id": client_id,
            "to": {"pid": pid, "birth": birth},
        });
        if let Err(err) = conn.queue_json(&wire) {
            self.on_place_mux_disconnect(&err)?;
            return self.emit(&json!({
                "event": "place_error",
                "client_id": client_id,
                "error": err,
            }));
        }
        Ok(())
    }

    fn cmd_group_wait(&mut self, cmd: &Value) -> io::Result<()> {
        let Some(group_id) = cmd
            .get("group_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        else {
            return self.emit(&json!({
                "event": "group_error",
                "group_id": Value::Null,
                "error": "group_wait requires non-empty group_id",
            }));
        };
        let (stream, canonical) = match connect_compile_queue(&self.state_dir) {
            Ok(pair) => pair,
            Err(err) => {
                return self.emit(&json!({
                    "event": "group_error",
                    "group_id": group_id,
                    "error": err,
                }));
            }
        };
        self.canonical_state_dir = Some(canonical);
        let mut conn = match LineConn::from_nonblocking(stream, Vec::new()) {
            Ok(c) => c,
            Err(err) => {
                return self.emit(&json!({
                    "event": "group_error",
                    "group_id": group_id,
                    "error": err,
                }));
            }
        };
        let wire = json!({"protocol": 1, "op": "group_wait", "group_id": group_id});
        if let Err(err) = conn.queue_json(&wire) {
            return self.emit(&json!({
                "event": "group_error",
                "group_id": group_id,
                "error": err,
            }));
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        self.group_waits.push(GroupWait {
            id,
            group_id: group_id.to_owned(),
            conn,
        });
        Ok(())
    }

    fn handle_claim_mux_line(&mut self, raw: &[u8]) -> io::Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        let ev: Value = match serde_json::from_slice(raw) {
            Ok(v) => v,
            Err(e) => {
                return self.emit(&json!({
                    "event": "claim_error",
                    "claim_id": Value::Null,
                    "error": format!("invalid host_memory_mux JSON: {e}"),
                }));
            }
        };
        match ev.get("event").and_then(|v| v.as_str()) {
            Some("registered") => {
                let cid = ev.get("claim_id").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(entry) = self.claims.get_mut(cid) {
                    entry.registered = true;
                    if let Some(bytes) = ev
                        .get("status")
                        .and_then(|s| s.get("memory_bytes"))
                        .and_then(|v| v.as_u64())
                    {
                        entry.memory_bytes = bytes;
                    }
                }
                let status = ev.get("status").cloned().unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "claim_registered",
                    "claim_id": cid,
                    "status": status,
                }))
            }
            Some("granted") => {
                let cid = ev.get("claim_id").and_then(|v| v.as_str()).unwrap_or("");
                let handoff_deadline = ev.get("handoff_deadline").cloned().unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "claim_granted",
                    "claim_id": cid,
                    "handoff_deadline": handoff_deadline,
                }))
            }
            Some("failed") => {
                let cid = ev.get("claim_id").and_then(|v| v.as_str()).unwrap_or("");
                self.claims.remove(cid);
                let error = ev
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!("claim failed"));
                self.emit(&json!({
                    "event": "claim_failed",
                    "claim_id": cid,
                    "error": error,
                }))
            }
            Some("cancelled") => {
                let cid = ev.get("claim_id").and_then(|v| v.as_str()).unwrap_or("");
                self.claims.remove(cid);
                self.emit(&json!({
                    "event": "claim_cancelled",
                    "claim_id": cid,
                }))
            }
            Some("transferred") => {
                let cid = ev.get("claim_id").and_then(|v| v.as_str()).unwrap_or("");
                let entry = self.claims.remove(cid);
                let handover_str = if let Some(h) = ev.get("handover").filter(|v| v.is_object()) {
                    serde_json::to_string(h).unwrap_or_default()
                } else if let Some(s) = ev.get("handover").and_then(|v| v.as_str()) {
                    s.to_owned()
                } else {
                    let memory_bytes = ev
                        .get("memory_bytes")
                        .and_then(|v| v.as_u64())
                        .or_else(|| entry.map(|e| e.memory_bytes))
                        .unwrap_or(0);
                    let state_dir = self
                        .canonical_state_dir
                        .as_deref()
                        .unwrap_or(&self.state_dir);
                    let h = ClaimHandover {
                        claim_id: cid,
                        memory_bytes,
                        state_dir,
                    };
                    serde_json::to_string(&h).unwrap_or_default()
                };
                self.emit(&json!({
                    "event": "claim_transferred",
                    "claim_id": cid,
                    "handover": handover_str,
                }))
            }
            Some("error") => {
                let cid_val = ev.get("claim_id").cloned().unwrap_or(Value::Null);
                if let Some(cid) = cid_val.as_str() {
                    if self.claims.get(cid).is_some_and(|e| !e.registered) {
                        self.claims.remove(cid);
                    }
                }
                let error = ev
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!("claim error"));
                self.emit(&json!({
                    "event": "claim_error",
                    "claim_id": cid_val,
                    "error": error,
                }))
            }
            _ if ev.get("ok").and_then(|v| v.as_bool()) == Some(false) => {
                let cid_val = ev.get("claim_id").cloned().unwrap_or(Value::Null);
                if let Some(cid) = cid_val.as_str() {
                    if self.claims.get(cid).is_some_and(|e| !e.registered) {
                        self.claims.remove(cid);
                    }
                }
                let error = ev
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!("claim error"));
                self.emit(&json!({
                    "event": "claim_error",
                    "claim_id": cid_val,
                    "error": error,
                }))
            }
            _ => Ok(()),
        }
    }

    fn handle_place_mux_line(&mut self, raw: &[u8]) -> io::Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        let ev: Value = match serde_json::from_slice(raw) {
            Ok(v) => v,
            Err(e) => {
                return self.emit(&json!({
                    "event": "place_error",
                    "client_id": Value::Null,
                    "error": format!("invalid place_mux JSON: {e}"),
                }));
            }
        };
        match ev.get("event").and_then(|v| v.as_str()) {
            Some("added") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                let job_opt = ev.get("job").filter(|v| v.is_object()).cloned();
                let job_id = ev
                    .get("job_id")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| job_opt.as_ref().and_then(|j| j.get("id")).cloned())
                    .unwrap_or(Value::Null);
                let handle = ev
                    .get("handle")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| job_opt.as_ref().and_then(|j| j.get("handle")).cloned())
                    .unwrap_or(Value::Null);
                let told = ev
                    .get("told")
                    .and_then(|v| v.as_bool())
                    .or_else(|| {
                        ev.get("preparation")
                            .and_then(|p| p.get("told"))
                            .and_then(|v| v.as_bool())
                    })
                    .unwrap_or(false);
                if let Some(entry) = self.places.get_mut(cid) {
                    entry.registered = true;
                    if let Some(job) = job_opt {
                        if let Some(resume) = job.get("resume").filter(|v| !v.is_null()) {
                            if let Some(obj) = entry.request.as_object_mut() {
                                obj.insert("resume".into(), resume.clone());
                            }
                        }
                        entry.job = Some(job);
                    }
                }
                self.emit(&json!({
                    "event": "place_added",
                    "client_id": cid,
                    "job_id": job_id,
                    "handle": handle,
                    "told": told,
                }))
            }
            Some("prepare") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                let saved_job = self.places.get(cid).and_then(|e| e.job.as_ref());
                let job_id = ev
                    .get("job_id")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| saved_job.and_then(|j| j.get("id")).cloned())
                    .unwrap_or(Value::Null);
                let handle = ev
                    .get("handle")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .or_else(|| saved_job.and_then(|j| j.get("handle")).cloned())
                    .unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "place_prepare",
                    "client_id": cid,
                    "job_id": job_id,
                    "handle": handle,
                }))
            }
            Some("revoked") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                self.places.remove(cid);
                let reason = ev
                    .get("reason")
                    .filter(|v| !v.is_null())
                    .or_else(|| ev.get("revoked"))
                    .cloned()
                    .unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "place_revoked",
                    "client_id": cid,
                    "reason": reason,
                }))
            }
            Some("waiting") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                let waiting = ev.get("waiting").cloned().unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "place_waiting",
                    "client_id": cid,
                    "waiting": waiting,
                }))
            }
            Some("closed") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                self.places.remove(cid);
                let reason = ev.get("reason").cloned().unwrap_or(Value::Null);
                self.emit(&json!({
                    "event": "place_closed",
                    "client_id": cid,
                    "reason": reason,
                }))
            }
            Some("cancelled") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                self.places.remove(cid);
                self.emit(&json!({
                    "event": "place_cancelled",
                    "client_id": cid,
                }))
            }
            Some("transferred") => {
                let cid = ev.get("client_id").and_then(|v| v.as_str()).unwrap_or("");
                let entry = self.places.remove(cid);
                let job = ev
                    .get("job")
                    .filter(|v| v.is_object())
                    .cloned()
                    .or_else(|| entry.as_ref().and_then(|e| e.job.clone()))
                    .unwrap_or(Value::Null);
                let mut saved_request = entry
                    .map(|e| e.request)
                    .unwrap_or_else(|| json!({"prepares": true}));
                if let Some(resume) = job.get("resume").filter(|v| !v.is_null()) {
                    if let Some(obj) = saved_request.as_object_mut() {
                        obj.insert("resume".into(), resume.clone());
                    }
                }
                // `gpu_arbiter::notices::Capability` is a snake_case unit enum: "reportable" | "unreported".
                let capability = if job
                    .get("device_loss_protocol")
                    .and_then(|v| v.as_u64())
                    == Some(1)
                {
                    "reportable"
                } else {
                    "unreported"
                };
                let handover_obj = json!({
                    "fd": -1,
                    "socket": self.gpu_socket.to_string_lossy(),
                    "job": job,
                    "request": saved_request,
                    "unread": [],
                    "capability": capability,
                });
                let handover_str = serde_json::to_string(&handover_obj).unwrap_or_default();
                self.emit(&json!({
                    "event": "place_transferred",
                    "client_id": cid,
                    "handover": handover_str,
                }))
            }
            Some("error") => {
                let cid_val = ev.get("client_id").cloned().unwrap_or(Value::Null);
                if let Some(cid) = cid_val.as_str() {
                    if self.places.get(cid).is_some_and(|e| !e.registered) {
                        self.places.remove(cid);
                    }
                }
                let error = ev
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!("place error"));
                self.emit(&json!({
                    "event": "place_error",
                    "client_id": cid_val,
                    "error": error,
                }))
            }
            _ if ev.get("ok").and_then(|v| v.as_bool()) == Some(false) => {
                let cid_val = ev.get("client_id").cloned().unwrap_or(Value::Null);
                if let Some(cid) = cid_val.as_str() {
                    if self.places.get(cid).is_some_and(|e| !e.registered) {
                        self.places.remove(cid);
                    }
                }
                let error = ev
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!("place error"));
                self.emit(&json!({
                    "event": "place_error",
                    "client_id": cid_val,
                    "error": error,
                }))
            }
            _ => Ok(()),
        }
    }

    fn drain_buffered_mux_lines(&mut self) -> io::Result<()> {
        if self
            .claim_mux
            .as_ref()
            .is_some_and(LineConn::has_complete_line)
        {
            let lines = self.claim_mux.as_mut().expect("present").take_lines();
            for line in lines {
                self.handle_claim_mux_line(&line)?;
            }
        }
        if self
            .place_mux
            .as_ref()
            .is_some_and(LineConn::has_complete_line)
        {
            let lines = self.place_mux.as_mut().expect("present").take_lines();
            for line in lines {
                self.handle_place_mux_line(&line)?;
            }
        }
        Ok(())
    }

    fn run(mut self) -> ExitCode {
        install_signal_handlers();
        let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(16);
        let mut targets: Vec<PollTarget> = Vec::with_capacity(16);
        let mut stdin_chunk = [0u8; 4096];

        loop {
            if terminated() {
                return ExitCode::SUCCESS;
            }
            if let Err(e) = self.drain_buffered_mux_lines() {
                return stdout_error_exit(e);
            }

            pollfds.clear();
            targets.clear();
            pollfds.push(libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: libc::POLLIN,
                revents: 0,
            });
            targets.push(PollTarget::Stdin);

            if let Some(conn) = &self.claim_mux {
                pollfds.push(libc::pollfd {
                    fd: conn.fd(),
                    events: conn.poll_events(),
                    revents: 0,
                });
                targets.push(PollTarget::ClaimMux);
            }
            if let Some(conn) = &self.place_mux {
                pollfds.push(libc::pollfd {
                    fd: conn.fd(),
                    events: conn.poll_events(),
                    revents: 0,
                });
                targets.push(PollTarget::PlaceMux);
            }
            for gw in &self.group_waits {
                pollfds.push(libc::pollfd {
                    fd: gw.conn.fd(),
                    events: gw.conn.poll_events(),
                    revents: 0,
                });
                targets.push(PollTarget::GroupWait(gw.id));
            }

            let rc = unsafe {
                libc::poll(
                    pollfds.as_mut_ptr(),
                    pollfds.len() as libc::nfds_t,
                    -1,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                eprintln!("gpu-queue-mux: poll failed: {err}");
                return ExitCode::FAILURE;
            }

            for idx in 0..pollfds.len() {
                let revents = pollfds[idx].revents;
                if revents == 0 {
                    continue;
                }
                match targets[idx] {
                    PollTarget::Stdin => {
                        if revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                            let n = unsafe {
                                libc::read(
                                    libc::STDIN_FILENO,
                                    stdin_chunk.as_mut_ptr().cast(),
                                    stdin_chunk.len(),
                                )
                            };
                            if n == 0 {
                                if !self.stdin_buf.is_empty() {
                                    let tail = std::mem::take(&mut self.stdin_buf);
                                    let _ = self.handle_stdin_line(&tail);
                                }
                                return ExitCode::SUCCESS;
                            }
                            if n < 0 {
                                let err = io::Error::last_os_error();
                                if matches!(
                                    err.kind(),
                                    ErrorKind::Interrupted | ErrorKind::WouldBlock
                                ) {
                                    continue;
                                }
                                return ExitCode::SUCCESS;
                            }
                            let n = n as usize;
                            if self.stdin_buf.len() + n > PROTOCOL_LIMIT {
                                self.stdin_buf.clear();
                                if let Err(e) = self.emit(&json!({
                                    "event": "error",
                                    "op": Value::Null,
                                    "code": "invalid",
                                    "error": "stdin command exceeds 16 MiB limit",
                                })) {
                                    return stdout_error_exit(e);
                                }
                                continue;
                            }
                            self.stdin_buf.extend_from_slice(&stdin_chunk[..n]);
                            let mut lines = Vec::new();
                            let mut start = 0usize;
                            while let Some(rel) =
                                self.stdin_buf[start..].iter().position(|&b| b == b'\n')
                            {
                                let end = start + rel;
                                let mut line = self.stdin_buf[start..end].to_vec();
                                if line.last() == Some(&b'\r') {
                                    line.pop();
                                }
                                lines.push(line);
                                start = end + 1;
                            }
                            if start > 0 {
                                self.stdin_buf.drain(..start);
                            }
                            for line in lines {
                                if let Err(e) = self.handle_stdin_line(&line) {
                                    return stdout_error_exit(e);
                                }
                            }
                        }
                    }
                    PollTarget::ClaimMux => {
                        if revents & libc::POLLOUT != 0 {
                            let flush_err = self
                                .claim_mux
                                .as_mut()
                                .and_then(|c| c.flush_nonblocking().err());
                            if let Some(err) = flush_err {
                                if let Err(e) = self.on_claim_mux_disconnect(&err) {
                                    return stdout_error_exit(e);
                                }
                                continue;
                            }
                        }
                        if revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                            let Some((step, lines)) = self.claim_mux.as_mut().map(|c| {
                                let step = c.read_nonblocking();
                                let lines = c.take_lines();
                                (step, lines)
                            }) else {
                                continue;
                            };
                            for line in lines {
                                if let Err(e) = self.handle_claim_mux_line(&line) {
                                    return stdout_error_exit(e);
                                }
                            }
                            match step {
                                ReadStep::Open => {}
                                ReadStep::Closed => {
                                    if let Err(e) = self.on_claim_mux_disconnect(
                                        "compile-queue host_memory_mux disconnected",
                                    ) {
                                        return stdout_error_exit(e);
                                    }
                                }
                                ReadStep::Error(err) => {
                                    if let Err(e) = self.on_claim_mux_disconnect(&err) {
                                        return stdout_error_exit(e);
                                    }
                                }
                            }
                        }
                    }
                    PollTarget::PlaceMux => {
                        if revents & libc::POLLOUT != 0 {
                            let flush_err = self
                                .place_mux
                                .as_mut()
                                .and_then(|c| c.flush_nonblocking().err());
                            if let Some(err) = flush_err {
                                if let Err(e) = self.on_place_mux_disconnect(&err) {
                                    return stdout_error_exit(e);
                                }
                                continue;
                            }
                        }
                        if revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                            let Some((step, lines)) = self.place_mux.as_mut().map(|c| {
                                let step = c.read_nonblocking();
                                let lines = c.take_lines();
                                (step, lines)
                            }) else {
                                continue;
                            };
                            for line in lines {
                                if let Err(e) = self.handle_place_mux_line(&line) {
                                    return stdout_error_exit(e);
                                }
                            }
                            match step {
                                ReadStep::Open => {}
                                ReadStep::Closed => {
                                    if let Err(e) = self.on_place_mux_disconnect(
                                        "gpu-switch place_mux disconnected",
                                    ) {
                                        return stdout_error_exit(e);
                                    }
                                }
                                ReadStep::Error(err) => {
                                    if let Err(e) = self.on_place_mux_disconnect(&err) {
                                        return stdout_error_exit(e);
                                    }
                                }
                            }
                        }
                    }
                    PollTarget::GroupWait(gw_id) => {
                        let Some(pos) = self.group_waits.iter().position(|g| g.id == gw_id) else {
                            continue;
                        };
                        if revents & libc::POLLOUT != 0 {
                            if let Err(err) = self.group_waits[pos].conn.flush_nonblocking() {
                                let gw = self.group_waits.remove(pos);
                                if let Err(e) = self.emit(&json!({
                                    "event": "group_error",
                                    "group_id": gw.group_id,
                                    "error": err,
                                })) {
                                    return stdout_error_exit(e);
                                }
                                continue;
                            }
                        }
                        if revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                            let step = self.group_waits[pos].conn.read_nonblocking();
                            let lines = self.group_waits[pos].conn.take_lines();
                            if let Some(first_line) = lines.into_iter().next() {
                                let gw = self.group_waits.remove(pos);
                                let emit_res = match serde_json::from_slice::<Value>(&first_line) {
                                    Ok(reply)
                                        if reply.get("ok").and_then(|v| v.as_bool())
                                            == Some(true) =>
                                    {
                                        self.emit(&json!({
                                            "event": "group_done",
                                            "group_id": gw.group_id,
                                            "value": reply.get("value").cloned().unwrap_or(Value::Null),
                                        }))
                                    }
                                    Ok(reply) => self.emit(&json!({
                                        "event": "group_error",
                                        "group_id": gw.group_id,
                                        "error": reply
                                            .get("error")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("group_wait failed"),
                                    })),
                                    Err(err) => self.emit(&json!({
                                        "event": "group_error",
                                        "group_id": gw.group_id,
                                        "error": format!("invalid group_wait reply JSON: {err}"),
                                    })),
                                };
                                if let Err(e) = emit_res {
                                    return stdout_error_exit(e);
                                }
                            } else {
                                match step {
                                    ReadStep::Open => {}
                                    ReadStep::Closed => {
                                        let gw = self.group_waits.remove(pos);
                                        if let Err(e) = self.emit(&json!({
                                            "event": "group_error",
                                            "group_id": gw.group_id,
                                            "error": "compile-queue disconnected before group_wait reply",
                                        })) {
                                            return stdout_error_exit(e);
                                        }
                                    }
                                    ReadStep::Error(err) => {
                                        let gw = self.group_waits.remove(pos);
                                        if let Err(e) = self.emit(&json!({
                                            "event": "group_error",
                                            "group_id": gw.group_id,
                                            "error": err,
                                        })) {
                                            return stdout_error_exit(e);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn stdout_error_exit(err: io::Error) -> ExitCode {
    if err.kind() == ErrorKind::BrokenPipe {
        ExitCode::SUCCESS
    } else {
        eprintln!("gpu-queue-mux: stdout write failed: {err}");
        ExitCode::FAILURE
    }
}

fn run_serve(args: &[OsString]) -> ExitCode {
    let mut state_dir = default_state_dir();
    let mut gpu_socket = default_gpu_socket();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].to_string_lossy();
        match flag.as_ref() {
            "--state-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("gpu-queue-mux serve: --state-dir needs a value");
                    return ExitCode::from(EXIT_USAGE);
                };
                state_dir = PathBuf::from(val);
            }
            "--gpu-socket" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("gpu-queue-mux serve: --gpu-socket needs a value");
                    return ExitCode::from(EXIT_USAGE);
                };
                gpu_socket = PathBuf::from(val);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("gpu-queue-mux serve: unknown option {other}");
                return ExitCode::from(EXIT_USAGE);
            }
        }
        i += 1;
    }
    ServeState::new(state_dir, gpu_socket).run()
}

// ---------------------------------------------------------------------------
// Subcommand 2: wait-group
// ---------------------------------------------------------------------------

struct WaitGroupArgs {
    group_id: String,
    state_dir: PathBuf,
    cancel_file: Option<PathBuf>,
    outage_file: Option<PathBuf>,
    result_env: Option<String>,
    argv: Vec<OsString>,
}

fn parse_wait_group(args: &[OsString]) -> Result<WaitGroupArgs, String> {
    let mut group_id: Option<String> = None;
    let mut state_dir = default_state_dir();
    let mut cancel_file = None;
    let mut outage_file = None;
    let mut result_env = None;
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].to_string_lossy();
        match flag.as_ref() {
            "--" => {
                i += 1;
                break;
            }
            "--group-id" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--group-id needs a value")?
                    .to_string_lossy()
                    .into_owned();
                if val.is_empty() {
                    return Err("--group-id cannot be empty".into());
                }
                group_id = Some(val);
            }
            "--state-dir" => {
                i += 1;
                state_dir = PathBuf::from(args.get(i).ok_or("--state-dir needs a value")?);
            }
            "--cancel-file" => {
                i += 1;
                cancel_file = Some(PathBuf::from(
                    args.get(i).ok_or("--cancel-file needs a value")?,
                ));
            }
            "--outage-file" => {
                i += 1;
                outage_file = Some(PathBuf::from(
                    args.get(i).ok_or("--outage-file needs a value")?,
                ));
            }
            "--result-env" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--result-env needs a value")?
                    .to_string_lossy()
                    .into_owned();
                if val.is_empty() || val.contains(['=', '\0']) {
                    return Err(format!("invalid --result-env variable name: {val:?}"));
                }
                result_env = Some(val);
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    let Some(group_id) = group_id else {
        return Err("--group-id is required".into());
    };
    let argv = args[i..].to_vec();
    Ok(WaitGroupArgs {
        group_id,
        state_dir,
        cancel_file,
        outage_file,
        result_env,
        argv,
    })
}

fn cancelled(cancel_file: Option<&Path>) -> bool {
    terminated() || cancel_file.is_some_and(Path::exists)
}

fn run_wait_group(args: &[OsString]) -> ExitCode {
    if args
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let parsed = match parse_wait_group(args) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("gpu-queue-mux wait-group: {err}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    install_signal_handlers();

    let outage_exit = |reason: &str| -> ExitCode {
        write_outage_file(parsed.outage_file.as_deref(), "compile-queue", "wait", reason);
        eprintln!("gpu-queue-mux wait-group: {reason}");
        ExitCode::from(EXIT_UNAVAILABLE)
    };

    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    let (stream, _) = match connect_compile_queue(&parsed.state_dir) {
        Ok(pair) => pair,
        Err(err) => return outage_exit(&err),
    };
    let mut conn = match LineConn::from_nonblocking(stream, Vec::new()) {
        Ok(c) => c,
        Err(err) => return outage_exit(&err),
    };
    let wire = json!({
        "protocol": 1,
        "op": "group_wait",
        "group_id": parsed.group_id,
    });
    if let Err(err) = conn.queue_json(&wire) {
        return outage_exit(&err);
    }

    let reply_line = loop {
        if cancelled(parsed.cancel_file.as_deref()) {
            return ExitCode::from(EXIT_CANCELLED);
        }
        let mut pfd = libc::pollfd {
            fd: conn.fd(),
            events: conn.poll_events(),
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, POLL_INTERVAL_MS) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return outage_exit(&format!("poll failed: {err}"));
        }
        if rc == 0 {
            continue;
        }
        if pfd.revents & libc::POLLOUT != 0 {
            if let Err(err) = conn.flush_nonblocking() {
                return outage_exit(&err);
            }
        }
        if pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            let step = conn.read_nonblocking();
            if let Some(line) = conn.take_lines().into_iter().next() {
                break line;
            }
            match step {
                ReadStep::Open => {}
                ReadStep::Closed => {
                    return outage_exit("compile-queue disconnected before reply");
                }
                ReadStep::Error(err) => return outage_exit(&err),
            }
        }
    };

    // Close the compile-queue socket before exec or output.
    drop(conn);

    let reply: Value = match serde_json::from_slice(&reply_line) {
        Ok(v) => v,
        Err(err) => return outage_exit(&format!("invalid JSON reply from compile-queue: {err}")),
    };
    if reply.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let reason = reply
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("compile-queue refused wait");
        eprintln!("gpu-queue-mux wait-group: {reason}");
        return ExitCode::FAILURE;
    }

    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    let value = reply.get("value").cloned().unwrap_or(Value::Null);
    let value_json = match serde_json::to_string(&value) {
        Ok(s) => s,
        Err(err) => return outage_exit(&format!("serialize group result: {err}")),
    };

    if parsed.argv.is_empty() {
        let mut stdout = io::stdout().lock();
        if let Err(err) = writeln!(stdout, "{value_json}").and_then(|()| stdout.flush()) {
            eprintln!("gpu-queue-mux wait-group: stdout write failed: {err}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    match parsed.result_env.as_deref() {
        Some(var) => exec_argv(&parsed.argv, &[(var, &value_json)]),
        None => exec_argv(&parsed.argv, &[]),
    }
}

// ---------------------------------------------------------------------------
// Subcommand 3: wait-http
// ---------------------------------------------------------------------------

enum HttpMethod {
    Get(String),
    Post(String),
}

enum HttpTarget {
    Unix(PathBuf),
    Tcp(String),
}

enum ByteStream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl ByteStream {
    fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Unix(s) => s.set_nonblocking(nonblocking),
            Self::Tcp(s) => s.set_nonblocking(nonblocking),
        }
    }
}

impl AsRawFd for ByteStream {
    fn as_raw_fd(&self) -> RawFd {
        match self {
            Self::Unix(s) => s.as_raw_fd(),
            Self::Tcp(s) => s.as_raw_fd(),
        }
    }
}

impl Read for ByteStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Unix(s) => s.read(buf),
            Self::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for ByteStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Unix(s) => s.write(buf),
            Self::Tcp(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Unix(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
        }
    }
}

struct WaitHttpArgs {
    target: HttpTarget,
    method: HttpMethod,
    body_file: Option<PathBuf>,
    cancel_file: Option<PathBuf>,
    timeout: Option<Duration>,
    result_file: Option<PathBuf>,
    argv: Vec<OsString>,
}

fn validate_url_path(path: &str) -> Result<(), String> {
    if !path.starts_with('/') {
        return Err(format!("URL path must start with '/': {path:?}"));
    }
    if path.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(format!("URL path contains invalid whitespace/control bytes: {path:?}"));
    }
    Ok(())
}

fn parse_wait_http(args: &[OsString]) -> Result<WaitHttpArgs, String> {
    let mut unix_sock: Option<PathBuf> = None;
    let mut tcp_addr: Option<String> = None;
    let mut get_path: Option<String> = None;
    let mut post_path: Option<String> = None;
    let mut body_file: Option<PathBuf> = None;
    let mut cancel_file: Option<PathBuf> = None;
    let mut timeout: Option<Duration> = None;
    let mut result_file: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].to_string_lossy();
        match flag.as_ref() {
            "--" => {
                i += 1;
                break;
            }
            "--unix-sock" => {
                i += 1;
                unix_sock = Some(PathBuf::from(
                    args.get(i).ok_or("--unix-sock needs a value")?,
                ));
            }
            "--tcp" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--tcp needs a HOST:PORT value")?
                    .to_string_lossy()
                    .into_owned();
                if val.is_empty() || val.bytes().any(|b| b <= 0x20 || b == 0x7f) {
                    return Err(format!("invalid --tcp address: {val:?}"));
                }
                tcp_addr = Some(val);
            }
            "--get" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--get needs a URL path")?
                    .to_string_lossy()
                    .into_owned();
                validate_url_path(&val)?;
                get_path = Some(val);
            }
            "--post" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--post needs a URL path")?
                    .to_string_lossy()
                    .into_owned();
                validate_url_path(&val)?;
                post_path = Some(val);
            }
            "--body-file" => {
                i += 1;
                body_file = Some(PathBuf::from(
                    args.get(i).ok_or("--body-file needs a value")?,
                ));
            }
            "--cancel-file" => {
                i += 1;
                cancel_file = Some(PathBuf::from(
                    args.get(i).ok_or("--cancel-file needs a value")?,
                ));
            }
            "--timeout-secs" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--timeout-secs needs a value")?
                    .to_string_lossy()
                    .into_owned();
                let secs: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid --timeout-secs: {raw:?}"))?;
                if !secs.is_finite() || secs <= 0.0 {
                    return Err("--timeout-secs must be a positive finite number".into());
                }
                timeout = Some(Duration::from_secs_f64(secs));
            }
            "--result-file" => {
                i += 1;
                result_file = Some(PathBuf::from(
                    args.get(i).ok_or("--result-file needs a value")?,
                ));
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    let target = match (unix_sock, tcp_addr) {
        (Some(p), None) => HttpTarget::Unix(p),
        (None, Some(a)) => HttpTarget::Tcp(a),
        (Some(_), Some(_)) => return Err("specify either --unix-sock or --tcp, not both".into()),
        (None, None) => return Err("specify either --unix-sock PATH or --tcp HOST:PORT".into()),
    };
    let method = match (get_path, post_path) {
        (Some(p), None) => {
            if body_file.is_some() {
                return Err("--body-file requires --post".into());
            }
            HttpMethod::Get(p)
        }
        (None, Some(p)) => HttpMethod::Post(p),
        (Some(_), Some(_)) => return Err("specify either --get or --post, not both".into()),
        (None, None) => return Err("specify either --get URL_PATH or --post URL_PATH".into()),
    };
    let argv = args[i..].to_vec();
    Ok(WaitHttpArgs {
        target,
        method,
        body_file,
        cancel_file,
        timeout,
        result_file,
        argv,
    })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

struct HttpHead {
    status: u16,
    body_start: usize,
    content_length: Option<usize>,
    chunked: bool,
}

fn parse_http_head(raw: &[u8]) -> Result<Option<HttpHead>, String> {
    let mut offset = 0usize;
    loop {
        let Some(rel_end) = find_subslice(&raw[offset..], b"\r\n\r\n") else {
            return Ok(None);
        };
        let header_block = &raw[offset..offset + rel_end];
        let body_start = offset + rel_end + 4;
        let header_str = std::str::from_utf8(header_block)
            .map_err(|e| format!("non-UTF-8 HTTP response headers: {e}"))?;
        let mut lines = header_str.split("\r\n");
        let status_line = lines.next().ok_or("empty HTTP status line")?;
        let mut parts = status_line.split_whitespace();
        let version = parts.next().ok_or("missing HTTP version")?;
        if !version.starts_with("HTTP/1.") {
            return Err(format!("unsupported HTTP version: {version}"));
        }
        let code_str = parts.next().ok_or("missing HTTP status code")?;
        let status: u16 = code_str
            .parse()
            .map_err(|_| format!("invalid HTTP status code: {code_str}"))?;

        // Skip 1xx interim responses (e.g. 100 Continue) except 101.
        if (100..=199).contains(&status) && status != 101 {
            offset = body_start;
            continue;
        }

        let mut content_length: Option<usize> = None;
        let mut chunked = false;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let Some((name, val)) = line.split_once(':') else {
                return Err(format!("malformed HTTP header line: {line}"));
            };
            let name = name.trim();
            let val = val.trim();
            if name.eq_ignore_ascii_case("transfer-encoding") {
                for token in val.split(',') {
                    if token.trim().eq_ignore_ascii_case("chunked") {
                        chunked = true;
                    }
                }
            } else if name.eq_ignore_ascii_case("content-length") {
                let len: usize = val
                    .parse()
                    .map_err(|_| format!("invalid Content-Length: {val}"))?;
                if let Some(prev) = content_length {
                    if prev != len {
                        return Err("conflicting Content-Length headers".into());
                    }
                }
                content_length = Some(len);
            }
        }
        if chunked {
            content_length = None;
        }
        return Ok(Some(HttpHead {
            status,
            body_start,
            content_length,
            chunked,
        }));
    }
}

fn try_decode_chunked(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(rel_crlf) = find_subslice(&data[pos..], b"\r\n") else {
            return Ok(None);
        };
        let size_line = std::str::from_utf8(&data[pos..pos + rel_crlf])
            .map_err(|_| "non-UTF-8 chunk size line")?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            return Err("empty chunk size".into());
        }
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid chunk size: {hex_part:?}"))?;
        pos += rel_crlf + 2;
        if chunk_size == 0 {
            let rest = &data[pos..];
            if rest.starts_with(b"\r\n") || find_subslice(rest, b"\r\n\r\n").is_some() {
                return Ok(Some(out));
            }
            return Ok(None);
        }
        if out.len().saturating_add(chunk_size) > HTTP_RESPONSE_LIMIT {
            return Err("chunked HTTP response body exceeds size limit".into());
        }
        let chunk_end = pos
            .checked_add(chunk_size)
            .and_then(|end| end.checked_add(2))
            .ok_or("chunk size overflow")?;
        if data.len() < chunk_end {
            return Ok(None);
        }
        if &data[pos + chunk_size..chunk_end] != b"\r\n" {
            return Err("missing CRLF after chunk payload".into());
        }
        out.extend_from_slice(&data[pos..pos + chunk_size]);
        pos = chunk_end;
    }
}

fn extract_http_body(raw: &[u8], head: &HttpHead, eof: bool) -> Result<Option<Vec<u8>>, String> {
    if head.status == 204 || head.status == 304 {
        return Ok(Some(Vec::new()));
    }
    let body_raw = &raw[head.body_start..];
    if head.chunked {
        match try_decode_chunked(body_raw)? {
            Some(decoded) => Ok(Some(decoded)),
            None if eof => Err("truncated chunked HTTP response".into()),
            None => Ok(None),
        }
    } else if let Some(len) = head.content_length {
        if body_raw.len() >= len {
            Ok(Some(body_raw[..len].to_vec()))
        } else if eof {
            Err(format!(
                "truncated HTTP response: got {} of {} Content-Length bytes",
                body_raw.len(),
                len
            ))
        } else {
            Ok(None)
        }
    } else if eof {
        Ok(Some(body_raw.to_vec()))
    } else {
        Ok(None)
    }
}

fn run_wait_http(args: &[OsString]) -> ExitCode {
    if args
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let parsed = match parse_wait_http(args) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("gpu-queue-mux wait-http: {err}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    install_signal_handlers();

    let deadline = parsed.timeout.map(|d| Instant::now() + d);
    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    let host_header = match &parsed.target {
        HttpTarget::Unix(_) => "localhost",
        HttpTarget::Tcp(addr) => addr.as_str(),
    };
    let req_bytes = match &parsed.method {
        HttpMethod::Get(url_path) => format!(
            "GET {url_path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n\r\n"
        )
        .into_bytes(),
        HttpMethod::Post(url_path) => {
            let body = match &parsed.body_file {
                Some(path) => match std::fs::read(path) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        eprintln!(
                            "gpu-queue-mux wait-http: cannot read body file {}: {err}",
                            path.display()
                        );
                        return ExitCode::FAILURE;
                    }
                },
                None => Vec::new(),
            };
            let mut req = format!(
                "POST {url_path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .into_bytes();
            req.extend_from_slice(&body);
            req
        }
    };

    let mut stream = match &parsed.target {
        HttpTarget::Unix(path) => match UnixStream::connect(path) {
            Ok(s) => ByteStream::Unix(s),
            Err(err) => {
                eprintln!(
                    "gpu-queue-mux wait-http: cannot connect to {}: {err}",
                    path.display()
                );
                return ExitCode::from(EXIT_UNAVAILABLE);
            }
        },
        HttpTarget::Tcp(addr) => match TcpStream::connect(addr) {
            Ok(s) => ByteStream::Tcp(s),
            Err(err) => {
                eprintln!("gpu-queue-mux wait-http: cannot connect to {addr}: {err}");
                return ExitCode::from(EXIT_UNAVAILABLE);
            }
        },
    };
    if let Err(err) = stream.set_nonblocking(true) {
        eprintln!("gpu-queue-mux wait-http: set_nonblocking: {err}");
        return ExitCode::from(EXIT_UNAVAILABLE);
    }

    let mut write_pos = 0usize;
    let mut raw_resp: Vec<u8> = Vec::with_capacity(4096);
    let mut head: Option<HttpHead> = None;
    let mut chunk = [0u8; 8192];

    let (status, body) = loop {
        if cancelled(parsed.cancel_file.as_deref()) {
            return ExitCode::from(EXIT_CANCELLED);
        }
        let timeout_ms: libc::c_int = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    eprintln!("gpu-queue-mux wait-http: timed out");
                    return ExitCode::from(EXIT_UNAVAILABLE);
                }
                dl.duration_since(now)
                    .as_millis()
                    .min(POLL_INTERVAL_MS as u128)
                    .max(1) as libc::c_int
            }
            None => POLL_INTERVAL_MS,
        };

        let events = if write_pos < req_bytes.len() {
            libc::POLLIN | libc::POLLOUT
        } else {
            libc::POLLIN
        };
        let mut pfd = libc::pollfd {
            fd: stream.as_raw_fd(),
            events,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            eprintln!("gpu-queue-mux wait-http: poll failed: {err}");
            return ExitCode::from(EXIT_UNAVAILABLE);
        }
        if rc == 0 {
            continue;
        }
        if pfd.revents & libc::POLLOUT != 0 {
            while write_pos < req_bytes.len() {
                match stream.write(&req_bytes[write_pos..]) {
                    Ok(0) => {
                        eprintln!("gpu-queue-mux wait-http: socket closed during request write");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                    Ok(n) => write_pos += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => {
                        eprintln!("gpu-queue-mux wait-http: request write failed: {e}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            }
        }
        if pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            let mut eof = false;
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => {
                        if raw_resp.len() + n > HTTP_RESPONSE_LIMIT {
                            eprintln!("gpu-queue-mux wait-http: response exceeds 64 MiB limit");
                            return ExitCode::from(EXIT_UNAVAILABLE);
                        }
                        raw_resp.extend_from_slice(&chunk[..n]);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => {
                        eprintln!("gpu-queue-mux wait-http: response read failed: {e}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            }
            if head.is_none() {
                match parse_http_head(&raw_resp) {
                    Ok(parsed_head) => head = parsed_head,
                    Err(err) => {
                        eprintln!("gpu-queue-mux wait-http: {err}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            }
            if let Some(ref h) = head {
                match extract_http_body(&raw_resp, h, eof) {
                    Ok(Some(body)) => break (h.status, body),
                    Ok(None) => {}
                    Err(err) => {
                        eprintln!("gpu-queue-mux wait-http: {err}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            } else if eof {
                eprintln!("gpu-queue-mux wait-http: server disconnected before HTTP headers");
                return ExitCode::from(EXIT_UNAVAILABLE);
            }
        }
    };

    drop(stream);

    if !(200..=299).contains(&status) {
        let snippet = String::from_utf8_lossy(&body[..body.len().min(200)]);
        let snippet = snippet.trim();
        if snippet.is_empty() {
            eprintln!("gpu-queue-mux wait-http: HTTP {status}");
        } else {
            eprintln!("gpu-queue-mux wait-http: HTTP {status}: {snippet}");
        }
        return if matches!(status, 502 | 503 | 504) {
            ExitCode::from(EXIT_UNAVAILABLE)
        } else {
            ExitCode::FAILURE
        };
    }

    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    if let Some(result_file) = parsed.result_file.as_deref() {
        if let Err(err) = atomic_write(result_file, &body) {
            eprintln!("gpu-queue-mux wait-http: {err}");
            return ExitCode::FAILURE;
        }
    }

    if parsed.argv.is_empty() {
        let mut stdout = io::stdout().lock();
        if let Err(err) = stdout.write_all(&body).and_then(|()| stdout.flush()) {
            eprintln!("gpu-queue-mux wait-http: stdout write failed: {err}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    exec_argv(&parsed.argv, &[])
}

// ---------------------------------------------------------------------------
// Subcommand 4: wait-remote (cute-remote-broker push-RPC waiter)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum RemoteKind {
    Job,
    Exec,
}

enum RemoteWork {
    WaitExisting {
        kind: RemoteKind,
        ids: Vec<String>,
        single: bool,
    },
    SubmitFiles {
        kind: RemoteKind,
        specs: Vec<Value>,
        single: bool,
    },
}

struct WaitRemoteArgs {
    rpc_sock: PathBuf,
    work: RemoteWork,
    cancel_file: Option<PathBuf>,
    timeout: Option<Duration>,
    result_file: Option<PathBuf>,
    argv: Vec<OsString>,
}

fn default_remote_rpc_sock() -> PathBuf {
    if let Ok(v) = std::env::var("CUTE_REMOTE_RPC_SOCKET") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("/run/user/{}", unsafe { libc::getuid() }));
    PathBuf::from(runtime_dir).join("cute-remote-compile-rpc.sock")
}

fn is_terminal_remote_job(state: &str) -> bool {
    matches!(
        state,
        "ok" | "compiler_diagnostic_error" | "fallback_needed" | "cancelled" | "error"
    )
}

fn is_terminal_remote_exec(state: &str) -> bool {
    matches!(state, "ok" | "failed" | "timeout" | "cancelled" | "error")
}

fn is_terminal_remote(kind: RemoteKind, state: &str) -> bool {
    match kind {
        RemoteKind::Job => is_terminal_remote_job(state),
        RemoteKind::Exec => is_terminal_remote_exec(state),
    }
}

fn read_json_spec_object(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    if !val.is_object() {
        return Err(format!("{} must contain a JSON object", path.display()));
    }
    Ok(val)
}

fn read_json_spec_array(path: &Path) -> Result<Vec<Value>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{} must contain a JSON array of spec objects", path.display()))?;
    for (idx, item) in arr.iter().enumerate() {
        if !item.is_object() {
            return Err(format!(
                "{} element {idx} must be a JSON object",
                path.display()
            ));
        }
    }
    Ok(arr.clone())
}

fn parse_wait_remote(args: &[OsString]) -> Result<WaitRemoteArgs, String> {
    let mut rpc_sock: Option<PathBuf> = None;
    let mut job_ids: Vec<String> = Vec::new();
    let mut exec_ids: Vec<String> = Vec::new();
    let mut submit_job_file: Option<PathBuf> = None;
    let mut submit_exec_file: Option<PathBuf> = None;
    let mut submit_jobs_file: Option<PathBuf> = None;
    let mut submit_execs_file: Option<PathBuf> = None;
    let mut cancel_file: Option<PathBuf> = None;
    let mut timeout: Option<Duration> = None;
    let mut result_file: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].to_string_lossy();
        match flag.as_ref() {
            "--" => {
                i += 1;
                break;
            }
            "--rpc-sock" => {
                i += 1;
                rpc_sock = Some(PathBuf::from(
                    args.get(i).ok_or("--rpc-sock needs a value")?,
                ));
            }
            "--job-id" => {
                i += 1;
                let id = args
                    .get(i)
                    .ok_or("--job-id needs a value")?
                    .to_string_lossy()
                    .into_owned();
                if id.is_empty() {
                    return Err("--job-id must not be empty".into());
                }
                job_ids.push(id);
            }
            "--exec-id" => {
                i += 1;
                let id = args
                    .get(i)
                    .ok_or("--exec-id needs a value")?
                    .to_string_lossy()
                    .into_owned();
                if id.is_empty() {
                    return Err("--exec-id must not be empty".into());
                }
                exec_ids.push(id);
            }
            "--submit-job-file" => {
                i += 1;
                submit_job_file = Some(PathBuf::from(
                    args.get(i).ok_or("--submit-job-file needs a value")?,
                ));
            }
            "--submit-exec-file" => {
                i += 1;
                submit_exec_file = Some(PathBuf::from(
                    args.get(i).ok_or("--submit-exec-file needs a value")?,
                ));
            }
            "--submit-jobs-file" => {
                i += 1;
                submit_jobs_file = Some(PathBuf::from(
                    args.get(i).ok_or("--submit-jobs-file needs a value")?,
                ));
            }
            "--submit-execs-file" => {
                i += 1;
                submit_execs_file = Some(PathBuf::from(
                    args.get(i).ok_or("--submit-execs-file needs a value")?,
                ));
            }
            "--cancel-file" => {
                i += 1;
                cancel_file = Some(PathBuf::from(
                    args.get(i).ok_or("--cancel-file needs a value")?,
                ));
            }
            "--timeout-secs" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--timeout-secs needs a value")?
                    .to_string_lossy()
                    .into_owned();
                let secs: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid --timeout-secs: {raw:?}"))?;
                if !secs.is_finite() || secs <= 0.0 {
                    return Err("--timeout-secs must be a positive finite number".into());
                }
                timeout = Some(Duration::from_secs_f64(secs));
            }
            "--result-file" => {
                i += 1;
                result_file = Some(PathBuf::from(
                    args.get(i).ok_or("--result-file needs a value")?,
                ));
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }

    let modes = usize::from(!job_ids.is_empty())
        + usize::from(!exec_ids.is_empty())
        + usize::from(submit_job_file.is_some())
        + usize::from(submit_exec_file.is_some())
        + usize::from(submit_jobs_file.is_some())
        + usize::from(submit_execs_file.is_some());
    if modes != 1 {
        return Err(
            "specify exactly one of --job-id, --exec-id, --submit-job-file, --submit-exec-file, --submit-jobs-file, or --submit-execs-file"
                .into(),
        );
    }

    let work = if !job_ids.is_empty() {
        let single = job_ids.len() == 1;
        RemoteWork::WaitExisting {
            kind: RemoteKind::Job,
            ids: job_ids,
            single,
        }
    } else if !exec_ids.is_empty() {
        let single = exec_ids.len() == 1;
        RemoteWork::WaitExisting {
            kind: RemoteKind::Exec,
            ids: exec_ids,
            single,
        }
    } else if let Some(path) = submit_job_file {
        RemoteWork::SubmitFiles {
            kind: RemoteKind::Job,
            specs: vec![read_json_spec_object(&path)?],
            single: true,
        }
    } else if let Some(path) = submit_exec_file {
        RemoteWork::SubmitFiles {
            kind: RemoteKind::Exec,
            specs: vec![read_json_spec_object(&path)?],
            single: true,
        }
    } else if let Some(path) = submit_jobs_file {
        RemoteWork::SubmitFiles {
            kind: RemoteKind::Job,
            specs: read_json_spec_array(&path)?,
            single: false,
        }
    } else {
        let path = submit_execs_file.unwrap();
        RemoteWork::SubmitFiles {
            kind: RemoteKind::Exec,
            specs: read_json_spec_array(&path)?,
            single: false,
        }
    };

    Ok(WaitRemoteArgs {
        rpc_sock: rpc_sock.unwrap_or_else(default_remote_rpc_sock),
        work,
        cancel_file,
        timeout,
        result_file,
        argv: args[i..].to_vec(),
    })
}

fn push_rpc_line(out: &mut VecDeque<u8>, payload: &Value) -> Result<(), String> {
    let bytes = serde_json::to_vec(payload).map_err(|e| format!("serialize RPC: {e}"))?;
    out.extend(bytes);
    out.push_back(b'\n');
    Ok(())
}

fn flush_remote_cancels(
    stream: &mut UnixStream,
    kind: RemoteKind,
    pending_ids: &HashSet<String>,
    next_req_id: &mut u64,
) {
    if pending_ids.is_empty() {
        return;
    }
    let op = match kind {
        RemoteKind::Job => "cancel_job",
        RemoteKind::Exec => "cancel_exec",
    };
    let mut out = VecDeque::new();
    for jid in pending_ids {
        let req_id = *next_req_id;
        *next_req_id += 1;
        let _ = push_rpc_line(&mut out, &json!({"req_id": req_id, "op": op, "job_id": jid}));
    }
    let deadline = Instant::now() + Duration::from_millis(500);
    while !out.is_empty() && Instant::now() < deadline {
        let mut pfd = libc::pollfd {
            fd: stream.as_raw_fd(),
            events: libc::POLLOUT,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
        if rc <= 0 {
            continue;
        }
        let (front, _) = out.as_slices();
        match stream.write(front) {
            Ok(0) => break,
            Ok(n) => {
                out.drain(..n);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted || e.kind() == ErrorKind::WouldBlock => {}
            Err(_) => break,
        }
    }
}

fn run_wait_remote(args: &[OsString]) -> ExitCode {
    if args
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let parsed = match parse_wait_remote(args) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("gpu-queue-mux wait-remote: {err}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    install_signal_handlers();

    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    let (kind, single) = match &parsed.work {
        RemoteWork::WaitExisting { kind, single, .. } => (*kind, *single),
        RemoteWork::SubmitFiles { kind, single, .. } => (*kind, *single),
    };

    // Fast path for empty batch submission.
    if let RemoteWork::SubmitFiles { specs, single: false, .. } = &parsed.work {
        if specs.is_empty() {
            let empty_body = serde_json::to_vec(&json!({
                "jobs": {},
                "order": [],
                "missing": [],
                "submit_errors": [],
            }))
            .unwrap();
            return finish_wait_remote(&parsed, &empty_body);
        }
    }

    let mut stream = match UnixStream::connect(&parsed.rpc_sock) {
        Ok(s) => s,
        Err(err) => {
            eprintln!(
                "gpu-queue-mux wait-remote: cannot connect to {}: {err}",
                parsed.rpc_sock.display()
            );
            return ExitCode::from(EXIT_UNAVAILABLE);
        }
    };
    if let Err(err) = stream.set_nonblocking(true) {
        eprintln!("gpu-queue-mux wait-remote: set_nonblocking: {err}");
        return ExitCode::from(EXIT_UNAVAILABLE);
    }

    let mut write_buf: VecDeque<u8> = VecDeque::new();
    let mut read_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut next_req_id: u64 = 1;

    let mut pending_submits: HashMap<u64, usize> = HashMap::new();
    let mut pending_ids: HashSet<String> = HashSet::new();
    let mut ordered_ids: Vec<Option<String>> = Vec::new();
    let mut completed: HashMap<String, Value> = HashMap::new();
    let mut missing: Vec<String> = Vec::new();
    let mut submit_errors: Vec<Value> = Vec::new();
    let mut waiting_subscribe_req: Option<u64> = None;

    match &parsed.work {
        RemoteWork::WaitExisting { ids, .. } => {
            for id in ids {
                ordered_ids.push(Some(id.clone()));
                pending_ids.insert(id.clone());
            }
            let req_id = next_req_id;
            next_req_id += 1;
            waiting_subscribe_req = Some(req_id);
            let sub = match kind {
                RemoteKind::Job => json!({
                    "req_id": req_id,
                    "op": "subscribe",
                    "job_ids": ids,
                    "exec_ids": [],
                    "all_events": false,
                    "status_updates": false,
                }),
                RemoteKind::Exec => json!({
                    "req_id": req_id,
                    "op": "subscribe",
                    "job_ids": [],
                    "exec_ids": ids,
                    "all_events": false,
                    "status_updates": false,
                }),
            };
            if let Err(err) = push_rpc_line(&mut write_buf, &sub) {
                eprintln!("gpu-queue-mux wait-remote: {err}");
                return ExitCode::FAILURE;
            }
        }
        RemoteWork::SubmitFiles { specs, .. } => {
            ordered_ids.resize(specs.len(), None);
            let op = match kind {
                RemoteKind::Job => "submit_job",
                RemoteKind::Exec => "submit_exec",
            };
            for (idx, spec) in specs.iter().enumerate() {
                let req_id = next_req_id;
                next_req_id += 1;
                pending_submits.insert(req_id, idx);
                if let Err(err) = push_rpc_line(
                    &mut write_buf,
                    &json!({"req_id": req_id, "op": op, "spec": spec}),
                ) {
                    eprintln!("gpu-queue-mux wait-remote: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let done_event = match kind {
        RemoteKind::Job => "job_done",
        RemoteKind::Exec => "exec_done",
    };
    let missing_event = match kind {
        RemoteKind::Job => "job_missing",
        RemoteKind::Exec => "exec_missing",
    };
    let deadline = parsed.timeout.map(|d| Instant::now() + d);
    let mut chunk = [0u8; 8192];

    loop {
        if pending_submits.is_empty() && waiting_subscribe_req.is_none() && pending_ids.is_empty() {
            break;
        }
        if cancelled(parsed.cancel_file.as_deref()) {
            flush_remote_cancels(&mut stream, kind, &pending_ids, &mut next_req_id);
            return ExitCode::from(EXIT_CANCELLED);
        }
        let timeout_ms: libc::c_int = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    eprintln!("gpu-queue-mux wait-remote: timed out");
                    flush_remote_cancels(&mut stream, kind, &pending_ids, &mut next_req_id);
                    return ExitCode::from(EXIT_UNAVAILABLE);
                }
                dl.duration_since(now)
                    .as_millis()
                    .min(POLL_INTERVAL_MS as u128)
                    .max(1) as libc::c_int
            }
            None => POLL_INTERVAL_MS,
        };

        let events = if !write_buf.is_empty() {
            libc::POLLIN | libc::POLLOUT
        } else {
            libc::POLLIN
        };
        let mut pfd = libc::pollfd {
            fd: stream.as_raw_fd(),
            events,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            eprintln!("gpu-queue-mux wait-remote: poll failed: {err}");
            return ExitCode::from(EXIT_UNAVAILABLE);
        }
        if rc == 0 {
            continue;
        }
        if pfd.revents & libc::POLLOUT != 0 {
            while !write_buf.is_empty() {
                let (front, _) = write_buf.as_slices();
                match stream.write(front) {
                    Ok(0) => {
                        eprintln!("gpu-queue-mux wait-remote: broker disconnected during write");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                    Ok(n) => {
                        write_buf.drain(..n);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => {
                        eprintln!("gpu-queue-mux wait-remote: write failed: {e}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            }
        }
        if pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            let mut eof = false;
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => {
                        if read_buf.len() + n > HTTP_RESPONSE_LIMIT {
                            eprintln!("gpu-queue-mux wait-remote: RPC frame exceeds 64 MiB limit");
                            return ExitCode::from(EXIT_UNAVAILABLE);
                        }
                        read_buf.extend_from_slice(&chunk[..n]);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => {
                        eprintln!("gpu-queue-mux wait-remote: read failed: {e}");
                        return ExitCode::from(EXIT_UNAVAILABLE);
                    }
                }
            }
            while let Some(nl) = read_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = read_buf.drain(..=nl).collect();
                let trimmed = match std::str::from_utf8(&line) {
                    Ok(s) => s.trim(),
                    Err(_) => continue,
                };
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                match msg.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "reply" => {
                        let req_id = msg.get("req_id").and_then(|v| v.as_u64()).unwrap_or(0);
                        let ok = msg.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                        if waiting_subscribe_req == Some(req_id) {
                            waiting_subscribe_req = None;
                            if !ok {
                                let err = msg
                                    .get("error")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("subscribe failed");
                                eprintln!("gpu-queue-mux wait-remote: {err}");
                                return ExitCode::from(EXIT_UNAVAILABLE);
                            }
                        } else if let Some(idx) = pending_submits.remove(&req_id) {
                            if ok {
                                let data = msg.get("data").cloned().unwrap_or(Value::Null);
                                if let Some(jid) = data.get("job_id").and_then(|v| v.as_str()) {
                                    let jid_s = jid.to_string();
                                    ordered_ids[idx] = Some(jid_s.clone());
                                    let st = data.get("state").and_then(|v| v.as_str()).unwrap_or("");
                                    if is_terminal_remote(kind, st) {
                                        completed.insert(jid_s, data);
                                    } else if !completed.contains_key(&jid_s) {
                                        pending_ids.insert(jid_s);
                                    }
                                } else {
                                    submit_errors.push(json!({
                                        "index": idx,
                                        "error": "broker reply missing job_id",
                                    }));
                                }
                            } else {
                                let err = msg
                                    .get("error")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("submit failed");
                                submit_errors.push(json!({"index": idx, "error": err}));
                            }
                        }
                    }
                    "event" => {
                        let ev = msg.get("event").and_then(|v| v.as_str()).unwrap_or("");
                        let data = msg.get("data").cloned().unwrap_or(Value::Null);
                        if ev == done_event {
                            if let Some(jid) = data.get("job_id").and_then(|v| v.as_str()) {
                                pending_ids.remove(jid);
                                completed.insert(jid.to_string(), data);
                            }
                        } else if ev == missing_event {
                            if let Some(jid) = data.get("job_id").and_then(|v| v.as_str()) {
                                if pending_ids.remove(jid) {
                                    missing.push(jid.to_string());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if eof
                && !(pending_submits.is_empty()
                    && waiting_subscribe_req.is_none()
                    && pending_ids.is_empty())
            {
                eprintln!("gpu-queue-mux wait-remote: broker disconnected before completion");
                return ExitCode::from(EXIT_UNAVAILABLE);
            }
        }
    }

    drop(stream);

    if cancelled(parsed.cancel_file.as_deref()) {
        return ExitCode::from(EXIT_CANCELLED);
    }

    let output_value = if single {
        if !submit_errors.is_empty() {
            let err = submit_errors[0]
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("submit failed");
            eprintln!("gpu-queue-mux wait-remote: {err}");
            return ExitCode::from(EXIT_UNAVAILABLE);
        }
        if !missing.is_empty() {
            eprintln!("gpu-queue-mux wait-remote: unknown id {}", missing[0]);
            return ExitCode::FAILURE;
        }
        let Some(Some(jid)) = ordered_ids.first() else {
            eprintln!("gpu-queue-mux wait-remote: missing job id");
            return ExitCode::FAILURE;
        };
        match completed.remove(jid) {
            Some(val) => val,
            None => {
                eprintln!("gpu-queue-mux wait-remote: missing result for {jid}");
                return ExitCode::from(EXIT_UNAVAILABLE);
            }
        }
    } else {
        let mut jobs_obj = serde_json::Map::new();
        for (k, v) in completed {
            jobs_obj.insert(k, v);
        }
        let order: Vec<Value> = ordered_ids
            .into_iter()
            .map(|o| o.map(Value::String).unwrap_or(Value::Null))
            .collect();
        json!({
            "jobs": jobs_obj,
            "order": order,
            "missing": missing,
            "submit_errors": submit_errors,
        })
    };

    let body = match serde_json::to_vec(&output_value) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("gpu-queue-mux wait-remote: serialize result: {err}");
            return ExitCode::FAILURE;
        }
    };
    finish_wait_remote(&parsed, &body)
}

fn finish_wait_remote(parsed: &WaitRemoteArgs, body: &[u8]) -> ExitCode {
    if let Some(result_file) = parsed.result_file.as_deref() {
        if let Err(err) = atomic_write(result_file, body) {
            eprintln!("gpu-queue-mux wait-remote: {err}");
            return ExitCode::FAILURE;
        }
    }
    if parsed.argv.is_empty() {
        let mut stdout = io::stdout().lock();
        if let Err(err) = stdout
            .write_all(body)
            .and_then(|()| stdout.write_all(b"\n"))
            .and_then(|()| stdout.flush())
        {
            eprintln!("gpu-queue-mux wait-remote: stdout write failed: {err}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    exec_argv(&parsed.argv, &[])
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let Some((subcmd, rest)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(EXIT_USAGE);
    };
    match subcmd.to_string_lossy().as_ref() {
        "serve" => run_serve(rest),
        "wait-group" => run_wait_group(rest),
        "wait-http" => run_wait_http(rest),
        "wait-remote" => run_wait_remote(rest),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("gpu-queue-mux: unknown subcommand {other:?}\n{USAGE}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}
