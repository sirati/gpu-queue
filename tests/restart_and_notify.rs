//! Integration tests for direct T3 notifications (`--notify-t3`, `gpu-run notify`),
//! disk-backed processless pending work (`gpu-run defer`, `pending`, `resume`), and
//! coordinated host-restart draining (`gpu-run prepare-restart`, `cancel-restart`,
//! `Lease::report_checkpoint`, and post-reboot recovery).

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{wait_until, Harness, Opts, Who, GPU_RUN};
use gpu_arbiter::lease::Lease;
use gpu_arbiter::protocol::{
    Category, CheckpointReport, LeaseRequest, Mode, Reply, Request, ShutdownKind, WatchdogPolicy,
    RESTART_EXIT,
};
use serde_json::{json, Value};

const T: Duration = Duration::from_secs(12);

#[derive(Debug, Clone)]
struct RecordedT3Post {
    path: String,
    body: Value,
}

struct MockT3Server {
    url: String,
    token_file: std::path::PathBuf,
    posts: Arc<Mutex<Vec<RecordedT3Post>>>,
}

impl MockT3Server {
    fn start(dir: &std::path::Path) -> Self {
        std::fs::create_dir_all(dir).unwrap();
        let token_file = dir.join("t3-token");
        std::fs::write(&token_file, "test-t3-secret-token\n").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let posts: Arc<Mutex<Vec<RecordedT3Post>>> = Arc::new(Mutex::new(Vec::new()));
        let posts_srv = posts.clone();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let posts_conn = posts_srv.clone();
                std::thread::spawn(move || {
                    let mut stream = stream;
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_len = 0usize;
                    while let Ok(n) = stream.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let headers = String::from_utf8_lossy(&raw[..pos]);
                                for line in headers.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().unwrap_or(0);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(hend) = header_end {
                            if raw.len() >= hend + content_len {
                                break;
                            }
                        }
                    }
                    if let Some(hend) = header_end {
                        let head = String::from_utf8_lossy(&raw[..hend]);
                        let path = head
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("")
                            .to_string();
                        let body_slice = &raw[hend..raw.len().min(hend + content_len)];
                        if let Ok(body) = serde_json::from_slice::<Value>(body_slice) {
                            posts_conn.lock().unwrap().push(RecordedT3Post { path, body });
                        }
                    }
                    let resp = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
                    let _ = stream.write_all(resp);
                });
            }
        });

        Self {
            url: format!("http://{addr}"),
            token_file,
            posts,
        }
    }

    fn posts(&self) -> Vec<RecordedT3Post> {
        self.posts.lock().unwrap().clone()
    }
}

fn gpu_run(h: &Harness, who: Who, args: &[&str]) -> std::process::Output {
    let state = h.dir.join(match who {
        Who::Host => "state-host",
        Who::Cont => "state-cont",
    });
    std::process::Command::new(GPU_RUN)
        .arg("--socket")
        .arg(h.sock(who))
        .args(args)
        .env("XDG_STATE_HOME", &state)
        .env("XDG_RUNTIME_DIR", &state)
        .env("NINFER_MOCK_GPU_DIR", &h.gpu_dir)
        .env_remove("GPU_QUEUE_WORK_ID")
        .env_remove("GPU_QUEUE_CHECKPOINT_PATH")
        .env_remove("GPU_QUEUE_RESUME_FILE")
        .output()
        .expect("run gpu-run")
}

fn lease_req(label: &str, grace: f64) -> LeaseRequest {
    LeaseRequest {
        startup: None,
        category: Category::Train,
        max_runtime_secs: None,
        expected_runtime_secs: Some(60),
        shutdown_grace_secs: Some(grace),
        mode: Mode::Exclusive,
        vram: Some(0),
        label: Some(label.into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: false,
        turn_secs: None,
        resume: None,
        watchdog: WatchdogPolicy::Lenient,
        share: None,
        prepares: false,
        idle_only: false,
        idle_dwell_secs: None,
        prepare_lead_secs: None,
        host_memory_bytes: None,
        max_priority: None,
        agent_id: Some("T3-lease-owner-thread".into()),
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
fn direct_t3_completion_notify_and_batch_cluster_watch() {
    let t3_dir = std::env::temp_dir().join(format!("ga-t3-mock-{}", std::process::id()));
    let t3 = MockT3Server::start(&t3_dir);
    let h = Harness::start(
        "t3-notify",
        Opts {
            arbiter: false,
            switch: json!({
                "t3_url": t3.url,
                "t3_token_file": t3.token_file,
            }),
            ..Opts::default()
        },
    );

    // 1. Standalone `--notify-t3 --notify-message` on `gpu-run submit` delivers a direct T3 message.
    let out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--agent",
            "T3-alpha-thread",
            "--notify-t3",
            "--notify-message",
            "alpha eval finished",
            "--",
            "/bin/sh",
            "-c",
            "echo ok",
        ],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let id1: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    h.wait_job_state(Who::Host, id1, "done");

    wait_until("direct T3 completion message for alpha-thread", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/alpha-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("alpha eval finished") && m.contains("done"))
        })
    });

    // 2. Multi-job barrier watch via `gpu-run notify <id1>,<id2> --thread T3-beta-thread` (zero waiter!).
    let mut blocker = Lease::acquire(h.sock(Who::Host), lease_req("blocker", 5.0), |_| {}).unwrap();
    let j2_out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--cluster",
            "wave-batch",
            "--",
            "/bin/sh",
            "-c",
            "echo j2",
        ],
    );
    let j3_out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--cluster",
            "wave-batch",
            "--",
            "/bin/sh",
            "-c",
            "echo j3",
        ],
    );
    assert!(j2_out.status.success() && j3_out.status.success());
    let id2: u64 = String::from_utf8_lossy(&j2_out.stdout).trim().parse().unwrap();
    let id3: u64 = String::from_utf8_lossy(&j3_out.stdout).trim().parse().unwrap();

    let notify_out = gpu_run(
        &h,
        Who::Host,
        &[
            "notify",
            &format!("{id2},{id3}"),
            "--thread",
            "T3-beta-thread",
            "--message",
            "wave barrier complete",
        ],
    );
    assert!(
        notify_out.status.success(),
        "{}",
        String::from_utf8_lossy(&notify_out.stderr)
    );
    assert!(
        !t3.posts()
            .iter()
            .any(|p| p.path.contains("/threads/beta-thread/messages")),
        "barrier watch must not fire while jobs are still queued"
    );

    blocker.release();
    h.wait_job_state(Who::Host, id2, "done");
    h.wait_job_state(Who::Host, id3, "done");

    wait_until("batch barrier T3 notification delivered", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/beta-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("wave barrier complete"))
        })
    });

    // 3. Cluster `--fail-fast` notifies immediately when one job fails while another is queued.
    let mut blocker2 = Lease::acquire(h.sock(Who::Host), lease_req("blocker2", 5.0), |_| {}).unwrap();
    let jf_out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--cluster",
            "ff-cluster",
            "--",
            "/bin/sh",
            "-c",
            "exit 42",
        ],
    );
    let js_out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--cluster",
            "ff-cluster",
            "--",
            "/bin/sh",
            "-c",
            "sleep 2",
        ],
    );
    assert!(jf_out.status.success() && js_out.status.success());
    let ff_notify = gpu_run(
        &h,
        Who::Host,
        &[
            "notify",
            "--cluster",
            "ff-cluster",
            "--thread",
            "T3-gamma-thread",
            "--fail-fast",
        ],
    );
    assert!(ff_notify.status.success());
    blocker2.release();

    wait_until("fail-fast cluster notification delivered", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/gamma-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("failed fast") && m.contains("exit=42"))
        })
    });

    let _ = std::fs::remove_dir_all(&t3_dir);
}

#[test]
fn disk_backed_defer_pending_watch_and_resume_lifecycle() {
    let t3_dir = std::env::temp_dir().join(format!("ga-t3-defer-{}", std::process::id()));
    let t3 = MockT3Server::start(&t3_dir);
    let h = Harness::start(
        "defer-resume",
        Opts {
            arbiter: false,
            switch: json!({
                "t3_url": t3.url,
                "t3_token_file": t3.token_file,
            }),
            ..Opts::default()
        },
    );

    // Hold the GPU so deferred work waits durably on disk with zero process alive.
    let mut blocker = Lease::acquire(h.sock(Who::Host), lease_req("hold-for-defer", 5.0), |_| {}).unwrap();
    let marker = h.dir.join("deferred_ran.txt");

    let defer_out = gpu_run(
        &h,
        Who::Host,
        &[
            "defer",
            "--exclusive",
            "--expected-secs",
            "10",
            "--name",
            "deferred-eval",
            "--agent",
            "T3-defer-thread",
            "--notify-t3",
            "--notify-message",
            "deferred run done",
            "--",
            "/bin/sh",
            "-c",
            &format!("echo \"$GPU_QUEUE_WORK_ID\" > '{}'", marker.display()),
        ],
    );
    assert!(
        defer_out.status.success(),
        "{}",
        String::from_utf8_lossy(&defer_out.stderr)
    );
    let work_id = String::from_utf8_lossy(&defer_out.stdout).trim().to_string();
    assert_eq!(work_id, "w1");

    // Verify durable file exists on disk and pending lists it as `saved`.
    assert!(h.dir.join("switch-state/pending_work.json").is_file());
    let pending_out = gpu_run(&h, Who::Host, &["pending", "--json"]);
    assert!(pending_out.status.success());
    let items: Vec<Value> = serde_json::from_slice(&pending_out.stdout).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["work_id"], "w1");
    assert_eq!(items[0]["status"], "saved");
    assert_eq!(items[0]["origin"], "deferred");

    // Container side must NOT see host's pending work.
    let cont_pending = gpu_run(&h, Who::Cont, &["pending", "--json"]);
    assert!(cont_pending.status.success());
    let cont_items: Vec<Value> = serde_json::from_slice(&cont_pending.stdout).unwrap();
    assert!(cont_items.is_empty(), "container must not see host pending work: {cont_items:?}");

    // Subscribe via WatchPendingWork before releasing blocker to verify zero-polling push wakeup.
    let mut watch_stream = UnixStream::connect(h.sock(Who::Host)).unwrap();
    watch_stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut line = serde_json::to_vec(&Request::WatchPendingWork).unwrap();
    line.push(b'\n');
    watch_stream.write_all(&line).unwrap();
    let mut watch_reader = BufReader::new(watch_stream);
    let mut hello = String::new();
    watch_reader.read_line(&mut hello).unwrap();
    let hello_reply: Reply = serde_json::from_str(&hello).unwrap();
    assert!(hello_reply.ok);

    // Release blocker -> w1 promotes to `ready`, pushes over WatchPendingWork, and sends T3 wake!
    blocker.release();
    let mut push_line = String::new();
    watch_reader.read_line(&mut push_line).unwrap();
    let pushed: Reply = serde_json::from_str(&push_line).unwrap();
    let ready_item = pushed.claimed_work.expect("pushed ReadyToLaunch item");
    assert_eq!(ready_item.work_id, "w1");
    assert_eq!(ready_item.ready_gpu.as_deref(), Some("local"));

    wait_until("T3 ready wake sent for deferred work", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/defer-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("deferred work w1") && m.contains("ready to run"))
        })
    });

    // Resume w1 -> runs with GPU_QUEUE_WORK_ID=w1, completes, removes w1 from pending_work, notifies T3.
    let resume_out = gpu_run(&h, Who::Host, &["resume", "w1"]);
    assert!(
        resume_out.status.success(),
        "{}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    wait_until("deferred job wrote marker", T, || marker.is_file());
    assert_eq!(std::fs::read_to_string(&marker).unwrap().trim(), "w1");

    wait_until("pending_work cleared after completion", T, || {
        let out = gpu_run(&h, Who::Host, &["pending", "--json"]);
        let v: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap_or_default();
        v.is_empty()
    });
    wait_until("T3 completion message sent for resumed deferred job", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/defer-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("deferred run done"))
        })
    });

    let _ = std::fs::remove_dir_all(&t3_dir);
}

#[test]
fn prepare_restart_checkpoints_active_lease_saves_queued_and_recovers_post_reboot() {
    let t3_dir = std::env::temp_dir().join(format!("ga-t3-restart-{}", std::process::id()));
    let t3 = MockT3Server::start(&t3_dir);
    let mut h = Harness::start(
        "prepare-restart",
        Opts {
            arbiter: false,
            switch: json!({
                "t3_url": t3.url,
                "t3_token_file": t3.token_file,
            }),
            ..Opts::default()
        },
    );

    // Container socket must be refused on prepare-restart and cancel-restart.
    let cont_refused = gpu_run(&h, Who::Cont, &["prepare-restart"]);
    assert!(!cont_refused.status.success());
    assert!(
        String::from_utf8_lossy(&cont_refused.stderr).contains("host socket"),
        "{}",
        String::from_utf8_lossy(&cont_refused.stderr)
    );

    // 1. Acquire an active lease that listens for ShutdownKind::Restart.
    let restart_req: Arc<Mutex<Option<(ShutdownKind, Option<String>)>>> = Arc::new(Mutex::new(None));
    let restart_slot = restart_req.clone();
    let mut active_lease = Lease::acquire(
        h.sock(Who::Host),
        lease_req("active-torch-train", 15.0),
        move |req| {
            *restart_slot.lock().unwrap() = Some((req.kind, req.checkpoint_dir));
        },
    )
    .expect("active lease granted");

    // 2. Queue a second command behind the active lease.
    let resumed_queued_marker = h.dir.join("queued_resumed.txt");
    let q_out = gpu_run(
        &h,
        Who::Host,
        &[
            "submit",
            "--exclusive",
            "--expected-secs",
            "10",
            "--name",
            "queued-eval",
            "--agent",
            "T3-queued-owner",
            "--",
            "/bin/sh",
            "-c",
            &format!("echo ran > '{}'", resumed_queued_marker.display()),
        ],
    );
    assert!(q_out.status.success());
    let queued_id: u64 = String::from_utf8_lossy(&q_out.stdout).trim().parse().unwrap();

    // 3. Trigger `gpu-run prepare-restart` (non-blocking first so we can drive the active lease).
    let ckpt_dir = h.dir.join("restart-ckpts");
    let prep_out = gpu_run(
        &h,
        Who::Host,
        &[
            "prepare-restart",
            "--grace",
            "15",
            "--reason",
            "nixos kernel upgrade",
            "--checkpoint-dir",
            &ckpt_dir.display().to_string(),
            "--thread",
            "T3-ops-thread",
            "--json",
        ],
    );
    assert!(
        prep_out.status.success(),
        "{}",
        String::from_utf8_lossy(&prep_out.stderr)
    );
    let drain: Value = serde_json::from_slice(&prep_out.stdout).unwrap();
    assert_eq!(drain["active"], true);
    assert_eq!(drain["ready"], false);
    assert_eq!(drain["active_jobs_remaining"], 1);
    assert_eq!(drain["saved_queued_jobs"], 1);

    // Queued job should have been suspended to disk immediately.
    h.wait_job_state(Who::Host, queued_id, "yielded");

    // New live submissions must be refused while restart drain is active.
    let blocked_submit = gpu_run(
        &h,
        Who::Host,
        &["submit", "--exclusive", "--expected-secs", "5", "--", "true"],
    );
    assert!(!blocked_submit.status.success());
    assert!(
        String::from_utf8_lossy(&blocked_submit.stderr).contains("restart drain is active"),
        "{}",
        String::from_utf8_lossy(&blocked_submit.stderr)
    );

    // 4. Active lease receives ShutdownKind::Restart with checkpoint_dir, saves & reports checkpoint!
    wait_until("active lease received ShutdownKind::Restart", T, || {
        restart_req.lock().unwrap().is_some()
    });
    let (kind, dir_hint) = restart_req.lock().unwrap().clone().unwrap();
    assert_eq!(kind, ShutdownKind::Restart);
    assert_eq!(dir_hint.as_deref(), Some(ckpt_dir.to_str().unwrap()));

    let active_resume_marker = h.dir.join("active_resumed.txt");
    let fake_ckpt_file = ckpt_dir.join("manifest.json");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(&fake_ckpt_file, r#"{"format_version":1}"#).unwrap();

    let reported = active_lease
        .report_checkpoint(CheckpointReport {
            resume: None,
            checkpoint_path: fake_ckpt_file.display().to_string(),
            resume_cmd: vec![
                "/bin/sh".into(),
                "-c".into(),
                format!(
                    "printf '%s|%s' \"$GPU_QUEUE_CHECKPOINT_PATH\" \"$GPU_QUEUE_WORK_ID\" > '{}'",
                    active_resume_marker.display()
                ),
            ],
            cwd: Some(h.dir.display().to_string()),
            resume_meta: Some(json!({"step": 1234})),
            self_leased: false,
        })
        .expect("report_checkpoint succeeds");
    assert_eq!(
        reported.checkpoint_path.as_deref(),
        Some(fake_ckpt_file.to_str().unwrap())
    );
    let ckpt_work_id = reported.work_id.clone();

    // Release active lease -> drain becomes ready and sends T3 notification to ops-thread!
    active_lease.release();
    wait_until("restart drain became ready", T, || {
        let st = h.status(Who::Host);
        st["restart_drain"]["ready"] == true
    });
    wait_until("ops-thread notified ready for restart", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/ops-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("ready for host restart") && m.contains(&ckpt_work_id))
        })
    });

    // 5. Simulate a full host reboot: stop gpu-switch, delete state.json (tmpfs wiped on reboot),
    //    keep ONLY state_dir/pending_work.json, then restart gpu-switch!
    h.stop_switch();
    let state_json = h.dir.join("switch-state/state.json");
    if state_json.exists() {
        std::fs::remove_file(&state_json).unwrap();
    }
    assert!(h.dir.join("switch-state/pending_work.json").is_file());
    h.start_switch();

    // Post-reboot startup must send ONE T3 summary to each owning thread.
    wait_until("post-reboot T3 summary sent to lease-owner-thread", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/lease-owner-thread/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("host restarted") && m.contains(&ckpt_work_id))
        })
    });
    wait_until("post-reboot T3 summary sent to queued-owner", T, || {
        t3.posts().iter().any(|p| {
            p.path.contains("/threads/queued-owner/messages")
                && p.body["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("host restarted") && m.contains("queued-eval"))
        })
    });

    // `gpu-run pending --json` shows both saved items after reboot.
    let pending_after = gpu_run(&h, Who::Host, &["pending", "--json"]);
    assert!(pending_after.status.success());
    let after_items: Vec<Value> = serde_json::from_slice(&pending_after.stdout).unwrap();
    assert_eq!(after_items.len(), 2, "{after_items:?}");

    // `gpu-run resume --all` resumes BOTH the queued job and the checkpointed active job!
    let resume_all = gpu_run(&h, Who::Host, &["resume", "--all"]);
    assert!(
        resume_all.status.success(),
        "{}",
        String::from_utf8_lossy(&resume_all.stderr)
    );
    let expected_active = format!("{}|{}", fake_ckpt_file.display(), ckpt_work_id);
    wait_until("both post-reboot jobs ran", T, || {
        resumed_queued_marker.is_file()
            && std::fs::read_to_string(&active_resume_marker)
                .is_ok_and(|got| got == expected_active)
    });
    let got = std::fs::read_to_string(&active_resume_marker).unwrap();
    assert_eq!(got, expected_active);
    wait_until("pending_work empty after all resumed jobs finish", T, || {
        let out = gpu_run(&h, Who::Host, &["pending", "--json"]);
        let v: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap_or_default();
        v.is_empty()
    });

    let _ = std::fs::remove_dir_all(&t3_dir);
    let _ = RESTART_EXIT;
}

#[test]
fn cancel_restart_reopens_admissions() {
    let h = Harness::start("cancel-restart", Opts { arbiter: false, ..Opts::default() });
    let mut lease = Lease::acquire(h.sock(Who::Host), lease_req("hold-cancel", 10.0), |_| {}).unwrap();

    let prep = gpu_run(&h, Who::Host, &["prepare-restart", "--grace", "10"]);
    assert!(prep.status.success());
    let blocked = gpu_run(
        &h,
        Who::Host,
        &["submit", "--exclusive", "--expected-secs", "5", "--", "true"],
    );
    assert!(!blocked.status.success());

    let cancel = gpu_run(&h, Who::Host, &["cancel-restart"]);
    assert!(
        cancel.status.success(),
        "{}",
        String::from_utf8_lossy(&cancel.stderr)
    );
    lease.release();

    let ok_submit = gpu_run(
        &h,
        Who::Host,
        &["submit", "--exclusive", "--expected-secs", "5", "--", "true"],
    );
    assert!(
        ok_submit.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_submit.stderr)
    );
    let id: u64 = String::from_utf8_lossy(&ok_submit.stdout).trim().parse().unwrap();
    h.wait_job_state(Who::Host, id, "done");
}
