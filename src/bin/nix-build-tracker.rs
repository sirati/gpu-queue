//! Transparent Nix `build-hook` and `pre-build-hook` wrapper that records live Nix builds
//! into `/run/nix-active-builds` (or `$NIX_ACTIVE_BUILDS_DIR`) with zero disruption to Nix.
//!
//! Invocations:
//! - `nix-pre-build-hook <DRV_PATH> [SANDBOX_PATH]`
//! - `nix-build-tracker pre-build-hook [--state-dir DIR] <DRV_PATH> [SANDBOX_PATH]`
//! - `nix-build-tracker build-hook [--state-dir DIR] --real-hook <BIN> [ARGS...] <VERBOSITY>`

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::process::{parent_id, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use gpu_arbiter::nix_builds::{
    active_builds_dir, detect_phase_from_nix_log, parse_daemon_pid_from_sandbox, parse_drv_path,
    resolve_client_pid, write_atomic_public, ActiveNixBuild, NixBuildKind,
};
use gpu_arbiter::protocol::now_unix;

const MAX_NIX_STR_LEN: usize = 16 * 1024 * 1024;
const MAX_NIX_FEATURES: usize = 4096;

static CHILD_PID: AtomicI32 = AtomicI32::new(0);
static RECEIVED_SIGNAL: AtomicI32 = AtomicI32::new(0);

extern "C" fn forward_signal_handler(sig: libc::c_int) {
    RECEIVED_SIGNAL.store(sig, Ordering::Relaxed);
    let pid = CHILD_PID.load(Ordering::Relaxed);
    if pid > 0 {
        unsafe {
            libc::kill(pid, sig);
        }
    }
}

fn install_signal_handlers() {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = forward_signal_handler as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
    }
}

fn reraise_default_signal(sig: i32) -> ! {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(sig, &sa, std::ptr::null_mut());
        libc::raise(sig);
    }
    std::process::exit(128 + sig);
}

fn fallback_drv_name(drv_path: &str) -> String {
    let base = Path::new(drv_path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(drv_path);
    base.strip_suffix(".drv").unwrap_or(base).to_string()
}

fn parse_drv_or_fallback(drv_path: &str) -> (String, String) {
    parse_drv_path(drv_path).unwrap_or_else(|| (String::new(), fallback_drv_name(drv_path)))
}

fn write_active_build(dir: &Path, filename: &str, build: &ActiveNixBuild) {
    if let Ok(bytes) = serde_json::to_vec(build) {
        let _ = write_atomic_public(dir, filename, &bytes);
    }
}

fn read_existing_started_at(path: &Path) -> Option<f64> {
    let bytes = fs::read(path).ok()?;
    let rec: ActiveNixBuild = serde_json::from_slice(&bytes).ok()?;
    Some(rec.started_at)
}

fn remove_queued_if_owned(dir: &Path, drv_hash: &str, daemon_pid: u32) {
    if drv_hash.is_empty() {
        return;
    }
    let path = dir.join(format!("queued-{drv_hash}.json"));
    let Ok(bytes) = fs::read(&path) else {
        return;
    };
    if let Ok(rec) = serde_json::from_slice::<ActiveNixBuild>(&bytes) {
        if rec.daemon_pid == daemon_pid {
            let _ = fs::remove_file(&path);
        }
    }
}

use std::time::{Duration, SystemTime};

const PRUNE_LOCAL_REMOTE_AGE: Duration = Duration::from_secs(30);
const PRUNE_QUEUED_AGE: Duration = Duration::from_secs(120);

fn parse_pid_filename(name: &str) -> Option<u32> {
    let stem = name.strip_suffix(".json")?;
    let pid_str = stem
        .strip_prefix("local-")
        .or_else(|| stem.strip_prefix("remote-"))?;
    let pid: u32 = pid_str.parse().ok()?;
    (pid > 0).then_some(pid)
}

fn prune_stale_tracker_files(dir: &Path, keep_daemon_pid: u32) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for ent in entries.flatten() {
        let file_name = ent.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if name.starts_with('.') || !name.ends_with(".json") {
            continue;
        }
        if let Some(pid) = parse_pid_filename(name) {
            if pid == keep_daemon_pid || Path::new(&format!("/proc/{pid}")).exists() {
                continue;
            }
            let old_enough = ent
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mt| now.duration_since(mt).ok())
                .is_some_and(|age| age >= PRUNE_LOCAL_REMOTE_AGE);
            if old_enough {
                let _ = fs::remove_file(ent.path());
            }
        } else if name.starts_with("queued-") {
            let old_enough = ent
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mt| now.duration_since(mt).ok())
                .is_some_and(|age| age >= PRUNE_QUEUED_AGE);
            if old_enough {
                let _ = fs::remove_file(ent.path());
            }
        }
    }
}

fn run_pre_build_hook(args: &[String]) {
    let mut state_dir: Option<PathBuf> = None;
    let mut positional: Vec<&str> = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if positional.is_empty() && arg == "--state-dir" {
            if let Some(dir) = args.get(idx + 1) {
                if !dir.trim().is_empty() {
                    state_dir = Some(PathBuf::from(dir));
                }
                idx += 2;
                continue;
            }
        } else if positional.is_empty() && arg.starts_with("--state-dir=") {
            if let Some(dir) = arg.strip_prefix("--state-dir=") {
                if !dir.trim().is_empty() {
                    state_dir = Some(PathBuf::from(dir));
                }
            }
            idx += 1;
            continue;
        }
        positional.push(arg);
        idx += 1;
    }

    let Some(&drv_path) = positional.first() else {
        return;
    };
    if drv_path.trim().is_empty() {
        return;
    }
    let sandbox_path = positional
        .get(1)
        .copied()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let dir = state_dir.unwrap_or_else(active_builds_dir);
    let (drv_hash, drv_name) = parse_drv_or_fallback(drv_path);
    let daemon_pid = sandbox_path
        .as_deref()
        .and_then(parse_daemon_pid_from_sandbox)
        .unwrap_or_else(parent_id);
    let client_pid = resolve_client_pid(daemon_pid);
    let now = now_unix();

    let record = ActiveNixBuild {
        kind: NixBuildKind::Local,
        pid: daemon_pid,
        daemon_pid,
        client_pid,
        drv_path: drv_path.to_string(),
        drv_hash: drv_hash.clone(),
        drv_name,
        machine_uri: None,
        sandbox_path,
        system: None,
        features: Vec::new(),
        state: "running".into(),
        phase: Some("building".into()),
        started_at: now,
        updated_at: now,
    };

    write_active_build(&dir, &format!("local-{daemon_pid}.json"), &record);
    if !drv_hash.is_empty() {
        let _ = fs::remove_file(dir.join(format!("queued-{drv_hash}.json")));
    }
    prune_stale_tracker_files(&dir, daemon_pid);
}

#[derive(Debug, Clone)]
struct PendingTry {
    needed_system: String,
    drv_path: String,
    required_features: Vec<String>,
}

struct SharedHookState {
    pending_try: Mutex<Option<PendingTry>>,
    accepted: AtomicBool,
}

enum ReadOutcome<T> {
    Ok(T),
    Passthrough,
    Eof,
}

struct NixStdinForwarder {
    stdin: io::Stdin,
    out: ChildStdin,
    buf: Vec<u8>,
    forwarded: usize,
    cursor: usize,
    shared: Arc<SharedHookState>,
}

impl NixStdinForwarder {
    fn new(out: ChildStdin, shared: Arc<SharedHookState>) -> Self {
        Self {
            stdin: io::stdin(),
            out,
            buf: Vec::with_capacity(4096),
            forwarded: 0,
            cursor: 0,
            shared,
        }
    }

    fn ensure(&mut self, needed: usize, check_accepted: bool) -> io::Result<ReadOutcome<()>> {
        let mut tmp = [0u8; 8192];
        while self.buf.len().saturating_sub(self.cursor) < needed {
            if check_accepted && self.shared.accepted.load(Ordering::Acquire) {
                return Ok(ReadOutcome::Passthrough);
            }
            let n = self.stdin.read(&mut tmp)?;
            if n == 0 {
                return Ok(ReadOutcome::Eof);
            }
            self.buf.extend_from_slice(&tmp[..n]);
            if check_accepted && self.shared.accepted.load(Ordering::Acquire) {
                return Ok(ReadOutcome::Passthrough);
            }
        }
        Ok(ReadOutcome::Ok(()))
    }

    fn read_u64(&mut self, check_accepted: bool) -> io::Result<ReadOutcome<u64>> {
        match self.ensure(8, check_accepted)? {
            ReadOutcome::Ok(()) => {}
            ReadOutcome::Passthrough => return Ok(ReadOutcome::Passthrough),
            ReadOutcome::Eof => return Ok(ReadOutcome::Eof),
        }
        let bytes: [u8; 8] = self.buf[self.cursor..self.cursor + 8]
            .try_into()
            .expect("8 bytes available");
        self.cursor += 8;
        Ok(ReadOutcome::Ok(u64::from_le_bytes(bytes)))
    }

    fn read_nix_string(&mut self, check_accepted: bool) -> io::Result<ReadOutcome<String>> {
        let len_u64 = match self.read_u64(check_accepted)? {
            ReadOutcome::Ok(v) => v,
            ReadOutcome::Passthrough => return Ok(ReadOutcome::Passthrough),
            ReadOutcome::Eof => return Ok(ReadOutcome::Eof),
        };
        if len_u64 > MAX_NIX_STR_LEN as u64 {
            return Ok(ReadOutcome::Passthrough);
        }
        let len = len_u64 as usize;
        let pad = (8 - (len % 8)) % 8;
        let total = len + pad;
        match self.ensure(total, check_accepted)? {
            ReadOutcome::Ok(()) => {}
            ReadOutcome::Passthrough => return Ok(ReadOutcome::Passthrough),
            ReadOutcome::Eof => return Ok(ReadOutcome::Eof),
        }
        let s = String::from_utf8_lossy(&self.buf[self.cursor..self.cursor + len]).into_owned();
        self.cursor += total;
        Ok(ReadOutcome::Ok(s))
    }

    fn forward_through_cursor(&mut self) -> io::Result<()> {
        if self.cursor > self.forwarded {
            self.out.write_all(&self.buf[self.forwarded..self.cursor])?;
            self.out.flush()?;
            self.forwarded = self.cursor;
        }
        if self.forwarded > 0 {
            self.buf.drain(..self.forwarded);
            self.cursor -= self.forwarded;
            self.forwarded = 0;
        }
        Ok(())
    }

    fn flush_remaining(&mut self) -> io::Result<()> {
        if self.forwarded < self.buf.len() {
            self.out.write_all(&self.buf[self.forwarded..])?;
            self.out.flush()?;
            self.forwarded = self.buf.len();
        }
        Ok(())
    }

    fn run_passthrough(mut self) {
        if self.flush_remaining().is_err() {
            return;
        }
        let mut tmp = [0u8; 16384];
        loop {
            match self.stdin.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if self.out.write_all(&tmp[..n]).is_err() {
                        break;
                    }
                    if self.out.flush().is_err() {
                        break;
                    }
                }
            }
        }
    }

    fn run(mut self) {
        // Phase 1: Nix HookInstance settings framing: (u64 tag == 1, key, val)*, (u64 tag == 0).
        loop {
            let tag = match self.read_u64(false) {
                Ok(ReadOutcome::Ok(t)) => t,
                Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            };
            match tag {
                0 => {
                    if self.forward_through_cursor().is_err() {
                        return;
                    }
                    break;
                }
                1 => {
                    match self.read_nix_string(false) {
                        Ok(ReadOutcome::Ok(_key)) => {}
                        Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                        Ok(ReadOutcome::Eof) | Err(_) => {
                            let _ = self.flush_remaining();
                            return;
                        }
                    }
                    match self.read_nix_string(false) {
                        Ok(ReadOutcome::Ok(_val)) => {}
                        Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                        Ok(ReadOutcome::Eof) | Err(_) => {
                            let _ = self.flush_remaining();
                            return;
                        }
                    }
                    if self.forward_through_cursor().is_err() {
                        return;
                    }
                }
                _ => return self.run_passthrough(),
            }
        }

        // Phase 2: `try` command loop until `# accept` flips us into raw passthrough.
        loop {
            if self.shared.accepted.load(Ordering::Acquire) {
                return self.run_passthrough();
            }
            let cmd = match self.read_nix_string(true) {
                Ok(ReadOutcome::Ok(c)) => c,
                Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            };
            if cmd != "try" {
                return self.run_passthrough();
            }
            match self.read_u64(true) {
                Ok(ReadOutcome::Ok(_am_willing)) => {}
                Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            }
            let needed_system = match self.read_nix_string(true) {
                Ok(ReadOutcome::Ok(s)) => s,
                Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            };
            let drv_path = match self.read_nix_string(true) {
                Ok(ReadOutcome::Ok(s)) => s,
                Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            };
            let num_features = match self.read_u64(true) {
                Ok(ReadOutcome::Ok(n)) if (n as usize) <= MAX_NIX_FEATURES => n as usize,
                Ok(ReadOutcome::Ok(_)) | Ok(ReadOutcome::Passthrough) => {
                    return self.run_passthrough();
                }
                Ok(ReadOutcome::Eof) | Err(_) => {
                    let _ = self.flush_remaining();
                    return;
                }
            };
            let mut required_features = Vec::with_capacity(num_features);
            for _ in 0..num_features {
                match self.read_nix_string(true) {
                    Ok(ReadOutcome::Ok(f)) => required_features.push(f),
                    Ok(ReadOutcome::Passthrough) => return self.run_passthrough(),
                    Ok(ReadOutcome::Eof) | Err(_) => {
                        let _ = self.flush_remaining();
                        return;
                    }
                }
            }
            if let Ok(mut guard) = self.shared.pending_try.lock() {
                *guard = Some(PendingTry {
                    needed_system,
                    drv_path,
                    required_features,
                });
            }
            if self.forward_through_cursor().is_err() {
                return;
            }
        }
    }
}

fn forward_stderr<R: Read>(
    child_stderr: R,
    shared: Arc<SharedHookState>,
    state_dir: PathBuf,
    self_pid: u32,
    daemon_pid: u32,
    client_pid: Option<u32>,
) {
    let mut reader = BufReader::new(child_stderr);
    let stderr = io::stderr();
    let mut line_buf: Vec<u8> = Vec::with_capacity(512);
    let mut expecting_machine_uri = false;
    let mut active_remote: Option<ActiveNixBuild> = None;
    let mut last_queued_hash: Option<String> = None;
    let remote_filename = format!("remote-{self_pid}.json");

    loop {
        line_buf.clear();
        match reader.read_until(b'\n', &mut line_buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }

        let line_str = String::from_utf8_lossy(&line_buf);
        let trimmed = line_str.trim();

        if expecting_machine_uri {
            expecting_machine_uri = false;
            let machine_uri = (!trimmed.is_empty()).then(|| trimmed.to_string());
            let pending = shared
                .pending_try
                .lock()
                .ok()
                .and_then(|mut g| g.take());
            if let Some(t) = pending {
                let (drv_hash, drv_name) = parse_drv_or_fallback(&t.drv_path);
                if !drv_hash.is_empty() {
                    let _ = fs::remove_file(state_dir.join(format!("queued-{drv_hash}.json")));
                }
                let now = now_unix();
                let record = ActiveNixBuild {
                    kind: NixBuildKind::Remote,
                    pid: self_pid,
                    daemon_pid,
                    client_pid,
                    drv_path: t.drv_path,
                    drv_hash,
                    drv_name,
                    machine_uri,
                    sandbox_path: None,
                    system: (!t.needed_system.is_empty()).then_some(t.needed_system),
                    features: t.required_features,
                    state: "running".into(),
                    phase: Some("connecting".into()),
                    started_at: now,
                    updated_at: now,
                };
                write_active_build(&state_dir, &remote_filename, &record);
                active_remote = Some(record);
            }
        } else if trimmed == "# accept" {
            shared.accepted.store(true, Ordering::Release);
            expecting_machine_uri = true;
        } else if trimmed == "# postpone" {
            let pending = shared
                .pending_try
                .lock()
                .ok()
                .and_then(|mut g| g.take());
            if let Some(t) = pending {
                let (drv_hash, drv_name) = parse_drv_or_fallback(&t.drv_path);
                if !drv_hash.is_empty() {
                    let filename = format!("queued-{drv_hash}.json");
                    let path = state_dir.join(&filename);
                    let now = now_unix();
                    let started_at = read_existing_started_at(&path).unwrap_or(now);
                    let record = ActiveNixBuild {
                        kind: NixBuildKind::Queued,
                        pid: self_pid,
                        daemon_pid,
                        client_pid,
                        drv_path: t.drv_path,
                        drv_hash: drv_hash.clone(),
                        drv_name,
                        machine_uri: None,
                        sandbox_path: None,
                        system: (!t.needed_system.is_empty()).then_some(t.needed_system),
                        features: t.required_features,
                        state: "queued".into(),
                        phase: Some("queued".into()),
                        started_at,
                        updated_at: now,
                    };
                    write_active_build(&state_dir, &filename, &record);
                    last_queued_hash = Some(drv_hash);
                }
            }
        } else if trimmed == "# decline" || trimmed == "# decline-permanently" {
            let pending = shared
                .pending_try
                .lock()
                .ok()
                .and_then(|mut g| g.take());
            let drv_hash = pending
                .as_ref()
                .and_then(|t| parse_drv_path(&t.drv_path).map(|(h, _)| h))
                .or_else(|| last_queued_hash.take())
                .unwrap_or_default();
            remove_queued_if_owned(&state_dir, &drv_hash, daemon_pid);
        } else if trimmed.starts_with("@nix ") {
            if let Some(ref mut rec) = active_remote {
                if let Some(new_phase) =
                    detect_phase_from_nix_log(trimmed, rec.phase.as_deref())
                {
                    if rec.phase.as_deref() != Some(new_phase) {
                        rec.phase = Some(new_phase.to_string());
                        rec.updated_at = now_unix();
                        write_active_build(&state_dir, &remote_filename, rec);
                    }
                }
            }
        }

        let mut lock = stderr.lock();
        if lock.write_all(&line_buf).is_err() || lock.flush().is_err() {
            break;
        }
    }
}

struct RemoteCleanupGuard {
    path: PathBuf,
}

impl Drop for RemoteCleanupGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn run_build_hook(args: &[String]) -> ! {
    let mut state_dir: Option<PathBuf> = None;
    let mut real_hook_bin: Option<String> = None;
    let mut real_hook_args: Vec<String> = Vec::new();

    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--state-dir" {
            if let Some(dir) = args.get(idx + 1) {
                if !dir.trim().is_empty() {
                    state_dir = Some(PathBuf::from(dir));
                }
                idx += 2;
                continue;
            }
        } else if let Some(dir) = arg.strip_prefix("--state-dir=") {
            if !dir.trim().is_empty() {
                state_dir = Some(PathBuf::from(dir));
            }
            idx += 1;
            continue;
        } else if arg == "--real-hook" {
            if let Some(bin) = args.get(idx + 1) {
                real_hook_bin = Some(bin.clone());
                real_hook_args.extend(args[idx + 2..].iter().cloned());
                break;
            }
        }
        idx += 1;
    }

    let Some(real_hook_bin) = real_hook_bin else {
        eprintln!(
            "usage: nix-build-tracker build-hook [--state-dir DIR] --real-hook <BIN> [ARGS...]"
        );
        std::process::exit(2);
    };

    let state_dir = state_dir.unwrap_or_else(active_builds_dir);
    let self_pid = std::process::id();
    let daemon_pid = parent_id();
    let client_pid = resolve_client_pid(daemon_pid);

    install_signal_handlers();

    // Child inherits FD 1 (stdout) and extra FDs (including Nix HookInstance builderOut FDs 4 & 5)
    // untouched while stdin (FD 0) and stderr (FD 2) are transparently intercepted.
    let mut child = match Command::new(&real_hook_bin)
        .args(&real_hook_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("nix-build-tracker: failed to spawn {real_hook_bin}: {e}");
            std::process::exit(127);
        }
    };

    let child_pid = child.id() as i32;
    CHILD_PID.store(child_pid, Ordering::SeqCst);
    let pending_sig = RECEIVED_SIGNAL.load(Ordering::SeqCst);
    if pending_sig != 0 {
        unsafe {
            libc::kill(child_pid, pending_sig);
        }
    }

    let cleanup = RemoteCleanupGuard {
        path: state_dir.join(format!("remote-{self_pid}.json")),
    };

    let shared = Arc::new(SharedHookState {
        pending_try: Mutex::new(None),
        accepted: AtomicBool::new(false),
    });

    let child_stdin = child.stdin.take().expect("piped stdin");
    let child_stderr = child.stderr.take().expect("piped stderr");

    let shared_in = Arc::clone(&shared);
    let _stdin_thread = thread::spawn(move || {
        NixStdinForwarder::new(child_stdin, shared_in).run();
    });

    let shared_err = Arc::clone(&shared);
    let state_dir_err = state_dir.clone();
    let stderr_thread = thread::spawn(move || {
        forward_stderr(
            child_stderr,
            shared_err,
            state_dir_err,
            self_pid,
            daemon_pid,
            client_pid,
        );
    });

    let status = child.wait();
    CHILD_PID.store(0, Ordering::SeqCst);
    let _ = stderr_thread.join();
    drop(cleanup);

    match status {
        Ok(st) => {
            if let Some(code) = st.code() {
                std::process::exit(code);
            }
            if let Some(sig) = st.signal() {
                reraise_default_signal(sig);
            }
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("nix-build-tracker: wait failed: {e}");
            std::process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let argv0_base = args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");

    if argv0_base == "nix-pre-build-hook" {
        run_pre_build_hook(&args[1..]);
        return;
    }

    match args.get(1).map(String::as_str) {
        Some("pre-build-hook") => {
            run_pre_build_hook(&args[2..]);
        }
        Some("build-hook") => {
            run_build_hook(&args[2..]);
        }
        _ => {
            eprintln!(
                "usage:\n  nix-pre-build-hook <DRV_PATH> [SANDBOX_PATH]\n  nix-build-tracker pre-build-hook [--state-dir DIR] <DRV_PATH> [SANDBOX_PATH]\n  nix-build-tracker build-hook [--state-dir DIR] --real-hook <BIN> [ARGS...]"
            );
            std::process::exit(2);
        }
    }
}
