//! gpu-switch from the caller's side, blocking: one request per connection,
//! and the submit path that starts a detached runner. Shared by the CLI and
//! the MCP server.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::protocol::{CardSample, CardSnapshot, JobSpec, OwnJob, Reply, Request, Status};
use crate::runner::SPEC_ENV;

pub fn request(socket: &Path, req: &Request) -> Result<Reply, String> {
    let mut stream = UnixStream::connect(socket).map_err(|e| unreachable(socket, e))?;
    stream
        .write_all(&line_of(req))
        .map_err(|e| format!("writing to gpu-switch: {e}"))?;
    let mut reply = String::new();
    BufReader::new(stream)
        .read_line(&mut reply)
        .map_err(|e| format!("reading from gpu-switch: {e}"))?;
    reply_of(&reply)
}

/// Like `request`, but connecting, sending and the whole answer share one deadline, `timeout` from now; a
/// daemon that does not accept (its backlog full) is an error at once. Not for a caller inside a tokio
/// runtime: it runs one of its own.
pub fn request_within(socket: &Path, req: &Request, timeout: Duration) -> Result<Reply, String> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(|e| format!("gpu-switch connection: {e}"))?;
    runtime.block_on(async {
        let exchanged = async {
            let mut stream = tokio::net::UnixStream::connect(socket)
                .await
                .map_err(|e| unreachable(socket, e))?;
            stream
                .write_all(&line_of(req))
                .await
                .map_err(|e| format!("writing to gpu-switch: {e}"))?;
            let mut reply = String::new();
            tokio::io::BufReader::new(stream)
                .read_line(&mut reply)
                .await
                .map_err(|e| format!("reading from gpu-switch: {e}"))?;
            reply_of(&reply)
        };
        tokio::time::timeout(timeout, exchanged)
            .await
            .map_err(|_| {
                format!(
                    "gpu-switch gave no answer within {} s",
                    timeout.as_secs_f64()
                )
            })?
    })
}

fn unreachable(socket: &Path, error: std::io::Error) -> String {
    format!("cannot reach gpu-switch at {}: {error}", socket.display())
}

/// A request as the daemon reads it: one line of JSON.
fn line_of(req: &Request) -> Vec<u8> {
    let mut line = serde_json::to_vec(req).expect("serializable");
    line.push(b'\n');
    line
}

/// The daemon's answer line as a reply; no line at all means it closed the connection.
fn reply_of(line: &str) -> Result<Reply, String> {
    if line.is_empty() {
        return Err("gpu-switch closed the connection".into());
    }
    serde_json::from_str(line).map_err(|e| format!("bad reply from gpu-switch: {e}"))
}

pub fn checked(reply: Reply) -> Result<Reply, String> {
    if reply.ok {
        Ok(reply)
    } else {
        Err(reply.error.unwrap_or_else(|| "request failed".into()))
    }
}

pub fn get_status(socket: &Path) -> Result<Status, String> {
    status_of(request(socket, &Request::Status)?)
}

/// `get_status`, or an error when the daemon does not answer within `timeout`.
pub fn get_status_within(socket: &Path, timeout: Duration) -> Result<Status, String> {
    status_of(request_within(socket, &Request::Status, timeout)?)
}

fn status_of(reply: Reply) -> Result<Status, String> {
    checked(reply)?
        .status
        .ok_or_else(|| "reply without status".into())
}

/// Streams status snapshots over a persistent connection to gpu-switch (`WatchStatus`), keeping the daemon at
/// its active sampling rate while connected without adding NVML queries. Falls back to persistent-connection
/// `Status` polling if the daemon predates `watch_status`, and reconnects on daemon restarts until `on_status`
/// returns `false`.
pub fn watch_status(
    socket: &Path,
    timeout: Duration,
    fallback_refresh: Duration,
    mut on_status: impl FnMut(Result<Status, String>) -> bool,
) {
    const RECONNECT_WAIT: Duration = Duration::from_millis(250);
    loop {
        let mut stream = match connect_with_timeout(socket, timeout) {
            Ok(stream) => stream,
            Err(error) => {
                if !on_status(Err(error)) {
                    return;
                }
                std::thread::sleep(RECONNECT_WAIT);
                continue;
            }
        };
        if let Err(error) = stream.write_all(&line_of(&Request::WatchStatus)) {
            if !on_status(Err(format!("writing to gpu-switch: {error}"))) {
                return;
            }
            std::thread::sleep(RECONNECT_WAIT);
            continue;
        }
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        let first = match reader.read_line(&mut line) {
            Ok(_) => reply_of(&line),
            Err(error) => Err(read_error(error, timeout)),
        };
        match first {
            Ok(reply) if reply.ok => match status_of(reply) {
                Ok(status) => {
                    let mut last_line = line.clone();
                    let mut last_status = status.clone();
                    if !on_status(Ok(status)) {
                        return;
                    }
                    loop {
                        line.clear();
                        let next = match reader.read_line(&mut line) {
                            Ok(_) if !line.is_empty() && line == last_line => {
                                Ok(last_status.clone())
                            }
                            Ok(_) => reply_of(&line).and_then(status_of).map(|s| {
                                last_line.clear();
                                last_line.push_str(&line);
                                last_status = s.clone();
                                s
                            }),
                            Err(error) => Err(read_error(error, timeout)),
                        };
                        match next {
                            Ok(status) => {
                                if !on_status(Ok(status)) {
                                    return;
                                }
                            }
                            Err(error) => {
                                if !on_status(Err(error)) {
                                    return;
                                }
                                break;
                            }
                        }
                    }
                }
                Err(error) => {
                    if !on_status(Err(error)) {
                        return;
                    }
                }
            },
            Ok(reply) if unsupported_op(&reply) => {
                // Pre-watch_status daemon: reuse this single connection for Status queries.
                let mut stream = reader.into_inner();
                let mut reader = BufReader::new(match stream.try_clone() {
                    Ok(cloned) => cloned,
                    Err(error) => {
                        if !on_status(Err(format!("gpu-switch socket: {error}"))) {
                            return;
                        }
                        std::thread::sleep(RECONNECT_WAIT);
                        continue;
                    }
                });
                let request_bytes = line_of(&Request::Status);
                loop {
                    let began = Instant::now();
                    if let Err(error) = stream.write_all(&request_bytes) {
                        if !on_status(Err(format!("writing to gpu-switch: {error}"))) {
                            return;
                        }
                        break;
                    }
                    line.clear();
                    let next = match reader.read_line(&mut line) {
                        Ok(_) => reply_of(&line).and_then(status_of),
                        Err(error) => Err(read_error(error, timeout)),
                    };
                    match next {
                        Ok(status) => {
                            if !on_status(Ok(status)) {
                                return;
                            }
                        }
                        Err(error) => {
                            if !on_status(Err(error)) {
                                return;
                            }
                            break;
                        }
                    }
                    std::thread::sleep(fallback_refresh.saturating_sub(began.elapsed()));
                }
            }
            Ok(reply) => {
                let error = reply.error.unwrap_or_else(|| "request failed".into());
                if !on_status(Err(error)) {
                    return;
                }
            }
            Err(error) => {
                if !on_status(Err(error)) {
                    return;
                }
            }
        }
        std::thread::sleep(RECONNECT_WAIT);
    }
}

/// Why a service-backed card observation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CardError {
    /// gpu-switch is unreachable, timed out, disconnected, or predates card snapshots.
    Unavailable(String),
    /// gpu-switch answered that the card is currently unavailable or lost.
    Card(String),
    /// The caller's interrupt check stopped the wait.
    Interrupted(String),
}

impl CardError {
    pub fn reason(&self) -> &str {
        match self {
            CardError::Unavailable(s) | CardError::Card(s) | CardError::Interrupted(s) => s,
        }
    }
}

fn connect_with_timeout(socket: &Path, timeout: Duration) -> Result<UnixStream, String> {
    let stream = UnixStream::connect(socket).map_err(|e| unreachable(socket, e))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("gpu-switch socket timeout: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("gpu-switch socket timeout: {e}"))?;
    Ok(stream)
}

fn read_error(error: std::io::Error, timeout: Duration) -> String {
    match error.kind() {
        ErrorKind::WouldBlock | ErrorKind::TimedOut => {
            format!("gpu-switch gave no answer within {} s", timeout.as_secs_f64())
        }
        _ => format!("reading from gpu-switch: {error}"),
    }
}

fn unsupported_op(reply: &Reply) -> bool {
    !reply.ok
        && reply
            .error
            .as_deref()
            .is_some_and(|e| e.contains("bad request") || e.contains("unknown variant"))
}

fn sample_from_snapshot(snapshot: CardSnapshot) -> Result<CardSample, CardError> {
    match snapshot {
        CardSnapshot::Read(sample) => Ok(sample),
        CardSnapshot::Unavailable { error } | CardSnapshot::Lost { error, .. } => {
            Err(CardError::Card(error))
        }
    }
}

fn parse_card_reply(line: &str, op: &str, check_upgrade: bool) -> Result<CardSnapshot, CardError> {
    let reply = reply_of(line).map_err(CardError::Unavailable)?;
    if check_upgrade && unsupported_op(&reply) {
        return Err(CardError::Unavailable(format!(
            "gpu-switch does not support {op}; upgrade the service"
        )));
    }
    if !reply.ok {
        return Err(CardError::Card(
            reply.error.unwrap_or_else(|| format!("{op} failed")),
        ));
    }
    reply.card_snapshot.ok_or_else(|| {
        CardError::Unavailable(match check_upgrade {
            true => "gpu-switch reply lacked card_snapshot; upgrade the service".into(),
            false => "gpu-switch reply lacked card_snapshot".into(),
        })
    })
}

/// Reads gpu-switch's latest cached card sample without triggering an extra NVML query.
pub fn card_snapshot(socket: &Path, timeout: Duration) -> Result<CardSample, CardError> {
    let mut stream = connect_with_timeout(socket, timeout).map_err(CardError::Unavailable)?;
    stream
        .write_all(&line_of(&Request::CardSnapshot))
        .map_err(|e| CardError::Unavailable(format!("writing to gpu-switch: {e}")))?;
    let mut line = String::new();
    BufReader::new(stream)
        .read_line(&mut line)
        .map_err(|e| CardError::Unavailable(read_error(e, timeout)))?;
    sample_from_snapshot(parse_card_reply(&line, "card_snapshot", true)?)
}

/// Persistent subscription to gpu-switch's card poll stream (`WatchCard`). Holding one keeps the daemon at its
/// active sampling rate without adding NVML queries; dropping it closes the connection and releases that claim.
pub struct CardStream {
    reader: BufReader<UnixStream>,
    initial: Option<CardSnapshot>,
    timeout: Duration,
}

impl CardStream {
    pub fn connect(socket: &Path, timeout: Duration) -> Result<Self, CardError> {
        let mut stream = connect_with_timeout(socket, timeout).map_err(CardError::Unavailable)?;
        stream
            .write_all(&line_of(&Request::WatchCard))
            .map_err(|e| CardError::Unavailable(format!("writing to gpu-switch: {e}")))?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| CardError::Unavailable(read_error(e, timeout)))?;
        let initial = parse_card_reply(&line, "watch_card", true)?;
        Ok(Self {
            reader,
            initial: Some(initial),
            timeout,
        })
    }

    /// Reads the next pushed card sample within `timeout` (or the stream's default timeout), calling `check`
    /// periodically so Python signal handlers can interrupt the wait.
    pub fn next_sample(
        &mut self,
        timeout: Option<Duration>,
        check: &impl Fn() -> Result<(), String>,
    ) -> Result<CardSample, CardError> {
        check().map_err(CardError::Interrupted)?;
        if let Some(first) = self.initial.take() {
            return sample_from_snapshot(first);
        }
        let limit = timeout.unwrap_or(self.timeout);
        let deadline = Instant::now() + limit;
        let mut line = String::new();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(CardError::Unavailable(format!(
                    "gpu-switch gave no card sample within {} s",
                    limit.as_secs_f64()
                )));
            }
            let slice = remaining.min(Duration::from_millis(100));
            let _ = self.reader.get_ref().set_read_timeout(Some(slice));
            match self.reader.read_line(&mut line) {
                Ok(0) => {
                    return Err(CardError::Unavailable(
                        "gpu-switch closed the card stream".into(),
                    ))
                }
                Ok(_) if line.ends_with('\n') => {
                    return sample_from_snapshot(parse_card_reply(&line, "watch_card", false)?);
                }
                Ok(_) => {
                    // Partial line before EOF or next read; continue until newline.
                    check().map_err(CardError::Interrupted)?;
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    check().map_err(CardError::Interrupted)?;
                }
                Err(error) => {
                    return Err(CardError::Unavailable(format!(
                        "reading from gpu-switch: {error}"
                    )))
                }
            }
        }
    }
}

/// The viewer's job `id`: as status shows it, or from the history on disk once gpu-switch no longer holds it.
pub fn find_job(socket: &Path, id: u64) -> Result<OwnJob, String> {
    match get_status(socket)?.jobs.into_iter().find(|j| j.id == id) {
        Some(job) => Ok(job),
        None => archived(socket, id),
    }
}

/// Job `id` from the history on disk.
fn archived(socket: &Path, id: u64) -> Result<OwnJob, String> {
    let reply = request(socket, &Request::History { id: Some(id), limit: None })?;
    match (reply.ok, reply.job) {
        (true, Some(job)) => Ok(job),
        _ => Err(reply.error.unwrap_or_else(|| format!("no job {id}"))),
    }
}

/// Queue `cmd` and return gpu-switch's reply. The runner is this binary
/// re-executed: env and umask carry over unchanged, cwd is `cwd` when given.
/// setsid detaches it from the caller's session and terminal.
pub fn submit(
    socket: &Path,
    spec: &JobSpec,
    cmd: &[OsString],
    cwd: Option<&Path>,
) -> Result<Reply, String> {
    submit_named(socket, spec, cmd, cwd, None)
}

pub fn submit_named(
    socket: &Path,
    spec: &JobSpec,
    cmd: &[OsString],
    cwd: Option<&Path>,
    name: Option<&str>,
) -> Result<Reply, String> {
    submit_named_with_env(socket, spec, cmd, cwd, name, &[])
}

pub fn submit_named_with_env(
    socket: &Path,
    spec: &JobSpec,
    cmd: &[OsString],
    cwd: Option<&Path>,
    name: Option<&str>,
    extra_env: &[(&str, &str)],
) -> Result<Reply, String> {
    let mut runner = std::process::Command::new("/proc/self/exe");
    runner
        .arg0("gpu-run-runner")
        .arg("__runner")
        .arg(socket)
        .arg("--")
        .args(cmd)
        .env(SPEC_ENV, serde_json::to_string(spec).expect("serializable"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    runner.env_remove(crate::runner::NAME_ENV);
    if let Some(name) = name {
        runner.env(crate::runner::NAME_ENV, name);
    }
    for (k, v) in extra_env {
        runner.env(k, v);
    }
    if let Some(cwd) = cwd {
        runner.current_dir(cwd);
    }
    // SAFETY: setsid is async-signal-safe.
    unsafe {
        runner.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = runner
        .spawn()
        .map_err(|e| format!("starting runner: {e}"))?;
    let mut out = String::new();
    // The runner closes its stdout once registered (or on failure).
    child
        .stdout
        .take()
        .expect("piped")
        .read_to_string(&mut out)
        .map_err(|e| format!("reading runner: {e}"))?;
    // A long-lived caller (the MCP server) reaps the runner when it ends.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    let reply: Reply = serde_json::from_str(out.trim())
        .map_err(|_| "runner exited before registering with gpu-switch".to_string())?;
    checked(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::time::Instant;

    #[test]
    fn a_daemon_that_never_answers_is_an_error_within_the_timeout() {
        let dir = std::env::temp_dir().join(format!("client-silent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("gpu-switch.sock");
        let listening = UnixListener::bind(&socket).unwrap();
        let started = Instant::now();
        let error = get_status_within(&socket, Duration::from_millis(200)).unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(error, "gpu-switch gave no answer within 0.2 s");
        drop(listening);
        std::fs::remove_file(&socket).unwrap();
        // A daemon that trickles an answer it never ends keeps no read alive past the deadline.
        let socket = dir.join("trickling.sock");
        let listening = UnixListener::bind(&socket).unwrap();
        let trickling = std::thread::spawn(move || {
            let (mut connection, _) = listening.accept().unwrap();
            let until = Instant::now() + Duration::from_secs(2);
            while Instant::now() < until && connection.write_all(b" ").is_ok() {
                std::thread::sleep(Duration::from_millis(20));
            }
            listening
        });
        let started = Instant::now();
        let error = get_status_within(&socket, Duration::from_millis(300)).unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(error, "gpu-switch gave no answer within 0.3 s");
        drop(trickling.join().unwrap());
        std::fs::remove_file(&socket).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn watch_status_falls_back_to_persistent_status_on_older_daemon() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!("client-fallback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("gpu-switch.sock");
        let listening = UnixListener::bind(&socket).unwrap();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_srv = accepts.clone();
        let status_json = serde_json::json!({
            "ok": true,
            "status": {
                "summary": "OFF",
                "serve": {"phase": "OFF", "profile_current": null, "profile_pending": null},
                "serve_wanted": false,
                "owner": "queue",
                "profiles": [],
                "host_cache_current_mib": null,
                "host_cache_pending_mib": null,
                "gpu_processes": 0,
                "own": {"queued": 0, "running": 0, "waiting": 0},
                "others": {"queued": 0, "running": 0, "waiting": 0},
                "line": [],
                "jobs": [],
                "other_jobs": [],
                "ninfer_error": null
            }
        });
        let server = std::thread::spawn(move || {
            let (stream, _) = listening.accept().unwrap();
            accepts_srv.fetch_add(1, Ordering::SeqCst);
            let mut writer = stream.try_clone().unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                let req: serde_json::Value = serde_json::from_str(&line).unwrap();
                let reply = match req["op"].as_str() {
                    Some("watch_status") => {
                        serde_json::json!({"ok": false, "error": "bad request: unknown variant `watch_status`"})
                    }
                    Some("status") => status_json.clone(),
                    _ => serde_json::json!({"ok": false, "error": "unexpected"}),
                };
                if writeln!(writer, "{reply}").is_err() {
                    break;
                }
                line.clear();
            }
        });

        let mut received = 0usize;
        watch_status(
            &socket,
            Duration::from_secs(2),
            Duration::from_millis(10),
            |frame| {
                let status = frame.expect("fallback status succeeds");
                assert_eq!(status.summary, "OFF");
                received += 1;
                received < 3
            },
        );
        server.join().unwrap();
        assert_eq!(received, 3);
        assert_eq!(
            accepts.load(Ordering::SeqCst),
            1,
            "fallback reuses the one persistent socket without reconnecting"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
