//! Integration tests for `nix-build-tracker` (`build-hook` binary framing, `# postpone` / `# accept`
//! / `# decline`, `@nix` phase updates, FD 4 & FD 5 inheritance, signal forwarding & cleanup) and
//! `pre-build-hook` (both subcommand and `nix-pre-build-hook` symlink invocation, `0644` permissions,
//! empty stdout, fail-open on unwritable directories).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpu_arbiter::nix_builds::{ActiveNixBuild, NixBuildKind};

const TRACKER: &str = env!("CARGO_BIN_EXE_nix-build-tracker");

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gpu-arbiter-tracker-test-{tag}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn encode_nix_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_nix_string(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    encode_nix_u64(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
    let pad = (8 - (bytes.len() % 8)) % 8;
    buf.resize(buf.len() + pad, 0);
}

fn encode_settings(settings: &[(&str, &str)]) -> Vec<u8> {
    let mut buf = Vec::new();
    for &(k, v) in settings {
        encode_nix_u64(&mut buf, 1);
        encode_nix_string(&mut buf, k);
        encode_nix_string(&mut buf, v);
    }
    encode_nix_u64(&mut buf, 0);
    buf
}

fn encode_try(am_willing: u64, system: &str, drv_path: &str, features: &[&str]) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_nix_string(&mut buf, "try");
    encode_nix_u64(&mut buf, am_willing);
    encode_nix_string(&mut buf, system);
    encode_nix_string(&mut buf, drv_path);
    encode_nix_u64(&mut buf, features.len() as u64);
    for &f in features {
        encode_nix_string(&mut buf, f);
    }
    buf
}

fn make_pipe() -> (OwnedFd, OwnedFd) {
    let mut fds = [0i32; 2];
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    assert_eq!(rc, 0, "pipe2 failed");
    unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
}

fn dup_high_cloexec(fd: &OwnedFd, min_fd: i32) -> OwnedFd {
    let new_fd = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, min_fd) };
    assert!(new_fd >= min_fd, "fcntl F_DUPFD_CLOEXEC failed");
    unsafe { OwnedFd::from_raw_fd(new_fd) }
}

fn read_build_json(path: &Path) -> ActiveNixBuild {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn assert_mode_0644(path: &Path) {
    let mode = fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o644, "expected 0644 on {}, got {:o}", path.display(), mode);
}

#[test]
fn build_hook_tracks_postpone_accept_phases_fd4_fd5_and_exit_cleanup() {
    let dir = unique_temp_dir("build-hook-full");
    let state_dir = dir.join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let mock_hook_path = dir.join("mock-build-remote.py");
    let mock_script = r##"
import os, struct, sys

def read_exact(n):
    out = bytearray()
    while len(out) < n:
        chunk = os.read(0, n - len(out))
        if not chunk:
            raise EOFError("unexpected EOF on stdin")
        out.extend(chunk)
    return bytes(out)

def read_u64():
    return struct.unpack("<Q", read_exact(8))[0]

def read_str():
    n = read_u64()
    data = read_exact(n)
    pad = (8 - (n % 8)) % 8
    if pad:
        read_exact(pad)
    return data.decode("utf-8")

assert sys.argv[1:] == ["--fake-arg", "2"], f"unexpected args: {sys.argv[1:]}"

# 1. Settings
settings = {}
while True:
    tag = read_u64()
    if tag == 0:
        break
    assert tag == 1, f"bad tag {tag}"
    k = read_str()
    v = read_str()
    settings[k] = v
assert settings["builders"] == "ssh-ng://sirati@hetzner3"

# 2. First try -> postpone
assert read_str() == "try"
assert read_u64() == 1
sys1 = read_str()
drv1 = read_str()
nf1 = read_u64()
feats1 = [read_str() for _ in range(nf1)]
assert sys1 == "x86_64-linux"
assert feats1 == ["big-parallel", "kvm"]
sys.stderr.write("# postpone\n")
sys.stderr.flush()

# 3. Second try -> accept
assert read_str() == "try"
assert read_u64() == 1
sys2 = read_str()
drv2 = read_str()
nf2 = read_u64()
feats2 = [read_str() for _ in range(nf2)]
assert drv2 == drv1
sys.stderr.write("# accept\nssh-ng://sirati@hetzner3\n")
sys.stderr.flush()

# 4. Verify raw post-accept passthrough bytes on FD 0
post = read_exact(16)
assert post == b"POST_ACCEPT_DATA", f"unexpected post-accept bytes: {post!r}"

# 5. Emit @nix phase log lines one by one, synchronized via FD 0 acks
phases = [
    '@nix {"action":"start","text":"waiting for the upload lock to \'ssh-ng://sirati@hetzner3\'"}\n',
    '@nix {"action":"start","text":"copying dependencies to \'ssh-ng://sirati@hetzner3\'"}\n',
    '@nix {"action":"start","text":"building \'' + drv2 + '\' on \'ssh-ng://sirati@hetzner3\'"}\n',
    '@nix {"action":"start","text":"copying outputs from \'ssh-ng://sirati@hetzner3\'"}\n',
]
for line in phases:
    sys.stderr.write(line)
    sys.stderr.flush()
    ack = read_exact(4)
    assert ack == b"NEXT", f"unexpected ack: {ack!r}"

# 6. Verify FD 4 and FD 5 inherited cleanly across nix-build-tracker
fd4_msg = os.read(4, 64)
assert fd4_msg == b"ping-fd4\n", f"bad fd4 payload: {fd4_msg!r}"
os.write(5, b"pong-fd5:" + fd4_msg)
os.close(5)

# 7. Exit with distinctive non-zero code to verify propagation
sys.exit(42)
"##;
    fs::write(&mock_hook_path, mock_script).unwrap();

    let (pipe4_rd, pipe4_wr) = make_pipe();
    let (pipe5_rd, pipe5_wr) = make_pipe();
    let child_fd4 = dup_high_cloexec(&pipe4_rd, 10);
    let child_fd5 = dup_high_cloexec(&pipe5_wr, 11);
    let raw_child_fd4 = child_fd4.as_raw_fd();
    let raw_child_fd5 = child_fd5.as_raw_fd();

    let mut cmd = Command::new(TRACKER);
    cmd.args([
        "build-hook",
        "--state-dir",
        state_dir.to_str().unwrap(),
        "--real-hook",
        "python3",
        "-u",
        mock_hook_path.to_str().unwrap(),
        "--fake-arg",
        "2",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    unsafe {
        cmd.pre_exec(move || {
            if libc::dup2(raw_child_fd4, 4) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::dup2(raw_child_fd5, 5) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().expect("spawn nix-build-tracker");
    let tracker_pid = child.id();

    // Close child-side pipe ends in parent so EOF behaves normally.
    drop(child_fd4);
    drop(child_fd5);
    drop(pipe4_rd);
    drop(pipe5_wr);

    let mut pipe4_writer = std::fs::File::from(pipe4_wr);
    let mut pipe5_reader = std::fs::File::from(pipe5_rd);

    let mut stdin = child.stdin.take().unwrap();
    let mut stderr_reader = BufReader::new(child.stderr.take().unwrap());

    let drv_hash = "p9ca193bmnrag1rn6n0y5lkcb7xf4r99";
    let drv_name = "rust_gpu-arbiter-0.1.0";
    let drv_path = format!("/nix/store/{drv_hash}-{drv_name}.drv");
    let queued_path = state_dir.join(format!("queued-{drv_hash}.json"));
    let remote_path = state_dir.join(format!("remote-{tracker_pid}.json"));

    // Send settings + first `try` in a single coalesced write to also test buffer splitting.
    let mut initial_wire = encode_settings(&[("builders", "ssh-ng://sirati@hetzner3")]);
    initial_wire.extend_from_slice(&encode_try(
        1,
        "x86_64-linux",
        &drv_path,
        &["big-parallel", "kvm"],
    ));
    stdin.write_all(&initial_wire).unwrap();
    stdin.flush().unwrap();

    // Expect `# postpone` and `queued-<hash>.json` written with 0644.
    let mut line = String::new();
    stderr_reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "# postpone");
    assert!(queued_path.exists(), "queued file must exist after # postpone");
    assert_mode_0644(&queued_path);
    let q_rec = read_build_json(&queued_path);
    assert_eq!(q_rec.kind, NixBuildKind::Queued);
    assert_eq!(q_rec.drv_path, drv_path);
    assert_eq!(q_rec.drv_hash, drv_hash);
    assert_eq!(q_rec.drv_name, drv_name);
    assert_eq!(q_rec.state, "queued");
    assert_eq!(q_rec.phase.as_deref(), Some("queued"));
    assert_eq!(q_rec.system.as_deref(), Some("x86_64-linux"));
    assert_eq!(q_rec.features, vec!["big-parallel", "kvm"]);

    // Send second `try` -> expect `# accept\nssh-ng://sirati@hetzner3\n`.
    let try2 = encode_try(1, "x86_64-linux", &drv_path, &["big-parallel", "kvm"]);
    stdin.write_all(&try2).unwrap();
    stdin.flush().unwrap();

    line.clear();
    stderr_reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "# accept");
    line.clear();
    stderr_reader.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "ssh-ng://sirati@hetzner3");

    // Queued file deleted; remote file written with 0644 and exact metadata.
    assert!(
        !queued_path.exists(),
        "queued file must be deleted on # accept"
    );
    assert!(remote_path.exists(), "remote file must exist after # accept");
    assert_mode_0644(&remote_path);
    let r_rec = read_build_json(&remote_path);
    assert_eq!(r_rec.kind, NixBuildKind::Remote);
    assert_eq!(r_rec.pid, tracker_pid);
    assert_eq!(r_rec.drv_path, drv_path);
    assert_eq!(r_rec.drv_hash, drv_hash);
    assert_eq!(r_rec.drv_name, drv_name);
    assert_eq!(
        r_rec.machine_uri.as_deref(),
        Some("ssh-ng://sirati@hetzner3")
    );
    assert_eq!(r_rec.state, "running");
    assert_eq!(r_rec.phase.as_deref(), Some("connecting"));
    assert_eq!(r_rec.system.as_deref(), Some("x86_64-linux"));
    assert_eq!(r_rec.features, vec!["big-parallel", "kvm"]);

    // Verify raw post-accept passthrough on stdin.
    stdin.write_all(b"POST_ACCEPT_DATA").unwrap();
    stdin.flush().unwrap();

    // Verify each `@nix` log line updates `remote-<pid>.json` phase cleanly.
    for expected_phase in ["upload-wait", "uploading", "building", "downloading"] {
        line.clear();
        stderr_reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("@nix "), "expected @nix line, got {line:?}");
        let rec = read_build_json(&remote_path);
        assert_eq!(
            rec.phase.as_deref(),
            Some(expected_phase),
            "phase mismatch after {line:?}"
        );
        stdin.write_all(b"NEXT").unwrap();
        stdin.flush().unwrap();
    }

    // Verify FD 4 and FD 5 round-trip directly through the wrapped hook.
    pipe4_writer.write_all(b"ping-fd4\n").unwrap();
    drop(pipe4_writer);
    let mut fd5_out = String::new();
    pipe5_reader.read_to_string(&mut fd5_out).unwrap();
    assert_eq!(fd5_out, "pong-fd5:ping-fd4\n");

    drop(stdin);
    let status = child.wait().unwrap();
    assert_eq!(status.code(), Some(42), "must propagate child exit code");
    assert!(
        !remote_path.exists(),
        "remote state file must be unlinked on exit"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn build_hook_decline_removes_queued_and_sigterm_cleans_up_remote() {
    let dir = unique_temp_dir("build-hook-sig");
    let state_dir = dir.join("state");
    fs::create_dir_all(&state_dir).unwrap();

    // Part 1: postpone then decline removes queued-<hash>.json.
    let decline_script = dir.join("decline-hook.py");
    fs::write(
        &decline_script,
        r##"
import os, struct, sys
def read_exact(n):
    out = bytearray()
    while len(out) < n:
        c = os.read(0, n - len(out))
        if not c: raise EOFError()
        out.extend(c)
    return bytes(out)
def read_u64(): return struct.unpack("<Q", read_exact(8))[0]
def read_str():
    n = read_u64()
    d = read_exact(n)
    p = (8 - (n % 8)) % 8
    if p: read_exact(p)
    return d.decode()
while read_u64() != 0:
    read_str(); read_str()
for resp in ("# postpone\n", "# decline\n"):
    assert read_str() == "try"
    read_u64(); read_str(); read_str()
    for _ in range(read_u64()): read_str()
    sys.stderr.write(resp); sys.stderr.flush()
"##,
    )
    .unwrap();

    let h = "0123456789abcdfghijklmnpqrsvwxyz";
    let drv = format!("/nix/store/{h}-decline-test.drv");
    let queued_path = state_dir.join(format!("queued-{h}.json"));

    let mut child = Command::new(TRACKER)
        .args([
            "build-hook",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--real-hook",
            "python3",
            "-u",
            decline_script.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut wire = encode_settings(&[]);
    wire.extend_from_slice(&encode_try(1, "x86_64-linux", &drv, &[]));
    stdin.write_all(&wire).unwrap();
    stdin.flush().unwrap();

    let mut line = String::new();
    stderr.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "# postpone");
    assert!(queued_path.exists());

    stdin
        .write_all(&encode_try(1, "x86_64-linux", &drv, &[]))
        .unwrap();
    stdin.flush().unwrap();
    line.clear();
    stderr.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "# decline");
    assert!(
        !queued_path.exists(),
        "# decline must remove queued file owned by this daemon"
    );
    assert!(child.wait().unwrap().success());

    // Part 2: SIGTERM forwards cleanly to child and unlinks remote-<pid>.json.
    let term_script = dir.join("term-hook.py");
    fs::write(
        &term_script,
        r##"
import os, signal, struct, sys, time
def read_exact(n):
    out = bytearray()
    while len(out) < n:
        c = os.read(0, n - len(out))
        if not c: raise EOFError()
        out.extend(c)
    return bytes(out)
def read_u64(): return struct.unpack("<Q", read_exact(8))[0]
def read_str():
    n = read_u64()
    d = read_exact(n)
    p = (8 - (n % 8)) % 8
    if p: read_exact(p)
    return d.decode()
while read_u64() != 0:
    read_str(); read_str()
assert read_str() == "try"
read_u64(); read_str(); read_str()
for _ in range(read_u64()): read_str()
sys.stderr.write("# accept\nssh-ng://sirati@hetzner2\n")
sys.stderr.flush()
time.sleep(30)
"##,
    )
    .unwrap();

    let mut child2 = Command::new(TRACKER)
        .args([
            "build-hook",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--real-hook",
            "python3",
            "-u",
            term_script.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let tracker_pid2 = child2.id();
    let remote_path2 = state_dir.join(format!("remote-{tracker_pid2}.json"));

    let mut stdin2 = child2.stdin.take().unwrap();
    let mut stderr2 = BufReader::new(child2.stderr.take().unwrap());
    let mut wire2 = encode_settings(&[]);
    wire2.extend_from_slice(&encode_try(1, "x86_64-linux", &drv, &[]));
    stdin2.write_all(&wire2).unwrap();
    stdin2.flush().unwrap();

    line.clear();
    stderr2.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "# accept");
    line.clear();
    stderr2.read_line(&mut line).unwrap();
    assert_eq!(line.trim(), "ssh-ng://sirati@hetzner2");
    assert!(remote_path2.exists());

    let rc = unsafe { libc::kill(tracker_pid2 as i32, libc::SIGTERM) };
    assert_eq!(rc, 0);

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(_st) = child2.try_wait().unwrap() {
            break;
        }
        assert!(Instant::now() < deadline, "tracker did not exit on SIGTERM");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !remote_path2.exists(),
        "remote state file must be unlinked on SIGTERM exit"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pre_build_hook_writes_0644_local_json_clears_queued_and_fails_open() {
    let dir = unique_temp_dir("pre-build-hook");
    let state_dir = dir.join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let h = "p9ca193bmnrag1rn6n0y5lkcb7xf4r99";
    let drv_path = format!("/nix/store/{h}-local-crate-1.2.3.drv");
    let sandbox_path = "/nix/var/nix/builds/nix-424242-987654";

    // Pre-seed a queued file for this derivation hash to verify pre-build-hook clears it.
    let queued_file = state_dir.join(format!("queued-{h}.json"));
    fs::write(&queued_file, b"{}").unwrap();

    // 1. Subcommand invocation (`nix-build-tracker pre-build-hook`)
    let out = Command::new(TRACKER)
        .args([
            "pre-build-hook",
            "--state-dir",
            state_dir.to_str().unwrap(),
            &drv_path,
            sandbox_path,
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "pre-build-hook must exit 0");
    assert!(
        out.stdout.is_empty(),
        "pre-build-hook must output nothing on stdout: {:?}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !queued_file.exists(),
        "pre-build-hook must remove queued-<hash>.json"
    );

    let local_file = state_dir.join("local-424242.json");
    assert!(local_file.exists());
    assert_mode_0644(&local_file);
    let rec = read_build_json(&local_file);
    assert_eq!(rec.kind, NixBuildKind::Local);
    assert_eq!(rec.daemon_pid, 424242);
    assert_eq!(rec.drv_path, drv_path);
    assert_eq!(rec.drv_hash, h);
    assert_eq!(rec.drv_name, "local-crate-1.2.3");
    assert_eq!(rec.sandbox_path.as_deref(), Some(sandbox_path));
    assert_eq!(rec.state, "running");
    assert_eq!(rec.phase.as_deref(), Some("building"));

    // 2. Symlink `argv[0] == nix-pre-build-hook` invocation with `NIX_ACTIVE_BUILDS_DIR`
    let symlink_path = dir.join("nix-pre-build-hook");
    symlink(TRACKER, &symlink_path).unwrap();
    let h2 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let drv2 = format!("/nix/store/{h2}-symlink-pkg.drv");
    let sandbox2 = "/nix/var/nix/builds/nix-515151-11111";
    let out2 = Command::new(&symlink_path)
        .env("NIX_ACTIVE_BUILDS_DIR", &state_dir)
        .args([&drv2, sandbox2])
        .output()
        .unwrap();
    assert!(out2.status.success());
    assert!(out2.stdout.is_empty());
    let local_file2 = state_dir.join("local-515151.json");
    assert!(local_file2.exists());
    assert_mode_0644(&local_file2);
    let rec2 = read_build_json(&local_file2);
    assert_eq!(rec2.drv_hash, h2);
    assert_eq!(rec2.drv_name, "symlink-pkg");
    assert_eq!(rec2.daemon_pid, 515151);

    // 3. Fail-open on unwritable directory: exits 0, empty stdout.
    let out3 = Command::new(&symlink_path)
        .env("NIX_ACTIVE_BUILDS_DIR", "/proc/definitely-unwritable-dir/sub")
        .args([&drv2, sandbox2])
        .output()
        .unwrap();
    assert!(out3.status.success(), "pre-build-hook must fail open with exit 0");
    assert!(out3.stdout.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
