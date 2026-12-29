//! Places over gpu-switch's lease socket, across restarts of gpu-switch: what a place hears, and what a
//! reattaching client is told of its preparation.
mod common;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use common::{Harness, Opts, Who};
use serde_json::{json, Value};

const T: Duration = Duration::from_secs(10);

/// A lease session spoken line by line, as a client of the protocol would.
struct Session {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
}

impl Session {
    fn open(h: &Harness, request: &Value) -> (Session, Value) {
        let writer = UnixStream::connect(h.sock(Who::Host)).unwrap();
        writer.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let mut session = Session {
            reader: BufReader::new(writer.try_clone().unwrap()),
            writer,
        };
        let mut request = request.clone();
        request["op"] = json!("lease");
        session.send(&request);
        let reply = session.next(T).expect("lease reply");
        (session, reply)
    }
    fn send(&mut self, line: &Value) {
        let mut bytes = serde_json::to_vec(line).unwrap();
        bytes.push(b'\n');
        self.writer.write_all(&bytes).unwrap();
    }
    fn next(&mut self, within: Duration) -> Option<Value> {
        let deadline = Instant::now() + within;
        let mut line = String::new();
        while Instant::now() < deadline {
            match self.reader.read_line(&mut line) {
                Ok(0) => return None,
                Ok(_) => return Some(serde_json::from_str(&line).unwrap()),
                Err(_) => continue,
            }
        }
        None
    }
    /// The first line `wanted` accepts, within the timeout.
    fn until(&mut self, what: &str, wanted: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + T;
        while Instant::now() < deadline {
            if let Some(line) = self.next(deadline - Instant::now()).filter(|line| wanted(line)) {
                return line;
            }
        }
        panic!("no {what} line");
    }
    /// Lines that arrive within `within`.
    fn quiet(&mut self, within: Duration) -> Vec<Value> {
        let deadline = Instant::now() + within;
        let mut heard = Vec::new();
        while let Some(line) = self.next(deadline.saturating_duration_since(Instant::now())) {
            heard.push(line);
        }
        heard
    }
}

fn place() -> Value {
    json!({"mode": "shared", "vram": 1 << 30, "expected_runtime_secs": 60, "prepares": true,
           "share": "kernel-places", "label": "place"})
}

fn ready() -> Value {
    json!({"op": "ready", "vram": 1 << 30, "expected_runtime_secs": 60, "max_runtime_secs": null, "shutdown_grace_secs": 5})
}

fn resumed(reply: &Value) -> Value {
    let mut request = place();
    request["resume"] = reply["job"]["resume"].clone();
    request
}

fn restart(h: &mut Harness) {
    h.stop_switch();
    h.start_switch();
}

#[test]
fn a_place_hears_prepare_once_told_and_nothing_else_before_its_ready() {
    let h = Harness::start("places-told", Opts { arbiter: false, ..Opts::default() });
    let (mut session, reply) = Session::open(&h, &place());
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["preparation_protocol"], 1);
    assert_eq!(reply["preparation"], json!({"told": false, "ready": false, "parked": false}));
    session.until("prepare", |line| line["prepare"] == true);
    let job = h.wait_status(Who::Host, "the place shows its preparation", |s| {
        s["jobs"][0]["preparation"]["told_at"].is_number()
    })["jobs"][0]
        .clone();
    assert_eq!(job["share"], "kernel-places");
    assert_eq!(job["reason"], "preparing");
    session.send(&json!({"op": "preparation_wait", "reason": "waiting for host memory: 2147483648 bytes", "parked": false}));
    let heard = session.quiet(Duration::from_millis(500));
    assert!(heard.iter().all(|line| line.get("waiting").is_none()), "a preparing place hears no waiting reasons: {heard:?}");
    h.wait_status(Who::Host, "its wait is shown", |s| {
        s["jobs"][0]["reason"] == "preparing: waiting: waiting for host memory: 2147483648 bytes"
    });
    session.send(&json!({"op": "preparation_wait", "reason": "", "parked": false}));
    session.send(&ready());
    session.until("granted", |line| line["granted"] == true);
}

#[test]
fn requests_for_a_told_place_are_refused_on_an_entry_ready_on_arrival() {
    let h = Harness::start("places-refused", Opts { arbiter: false, ..Opts::default() });
    let mut request = place();
    request["prepares"] = json!(false);
    let (mut session, reply) = Session::open(&h, &request);
    assert!(reply.get("preparation").is_none());
    session.until("granted", |line| line["granted"] == true);
    session.send(&ready());
    let refused = session.until("refusal", |line| line["ok"] == false);
    assert!(refused["error"].as_str().unwrap().contains("told place"), "{refused}");
}

#[test]
fn a_reattaching_place_hears_prepare_again_until_it_is_ready() {
    let mut h = Harness::start("places-replay", Opts { arbiter: false, ..Opts::default() });
    let (mut session, reply) = Session::open(&h, &place());
    session.until("prepare", |line| line["prepare"] == true);
    let id = reply["job"]["id"].as_u64().unwrap();
    let before = h.job(Who::Host, id);
    h.run_ok(Who::Host, &["priority", &id.to_string(), "max7"]);
    // gpu-switch restarts before the client's Ready reached it; the client's connection stays open.
    restart(&mut h);
    drop(session);
    let (mut session, again) = Session::open(&h, &resumed(&reply));
    assert_eq!(again["ok"], true, "{again}");
    assert_eq!(again["preparation"], json!({"told": true, "ready": false, "parked": false}));
    assert!(again.get("reregistered").is_none());
    let after = h.job(Who::Host, id);
    assert_eq!(after["max_priority"], 7);
    assert_eq!(after["preparation"]["told_at"], before["preparation"]["told_at"]);
    session.until("prepare replayed", |line| line["prepare"] == true);
    session.send(&ready());
    session.send(&ready());
    session.until("granted", |line| line["granted"] == true);
}

#[test]
fn a_place_that_sent_ready_or_waits_on_a_large_claim_is_told_so_after_a_restart() {
    let mut h = Harness::start("places-ready", Opts { arbiter: false, ..Opts::default() });
    // An exclusive lease holds the GPU, so the prepared place stays in line.
    let (mut holder, _) = Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 30}));
    holder.until("granted", |line| line["granted"] == true);
    let (mut session, reply) = Session::open(&h, &place());
    session.until("prepare", |line| line["prepare"] == true);
    session.send(&ready());
    h.wait_status(Who::Host, "the place is ready", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| j["preparation"]["ready_at"].is_number())
    });
    let (mut waiting, waiting_reply) = Session::open(&h, &place());
    waiting.until("prepare", |line| line["prepare"] == true);
    waiting.send(&json!({"op": "preparation_wait", "reason": "waiting for host memory: 12884901888 bytes", "parked": true}));
    h.wait_status(Who::Host, "the second place is parked", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| j["preparation"]["parked"] == true)
    });
    // The holder's grant is kept, detached, through the restart, so the GPU stays held.
    restart(&mut h);
    drop((session, waiting));
    let (mut session, again) = Session::open(&h, &resumed(&reply));
    assert_eq!(again["preparation"], json!({"told": true, "ready": true, "parked": false}));
    let (mut waiting, waiting_again) = Session::open(&h, &resumed(&waiting_reply));
    assert_eq!(waiting_again["preparation"], json!({"told": true, "ready": false, "parked": true}));
    waiting.until("prepare replayed", |line| line["prepare"] == true);
    waiting.send(&json!({"op": "preparation_wait", "reason": "", "parked": false}));
    waiting.send(&ready());
    let heard = session.quiet(Duration::from_millis(300));
    assert!(heard.iter().all(|line| line.get("prepare").is_none()), "a ready place hears no Prepare again");
}

fn gpu_run_place(h: &Harness, args: &[&str]) -> std::process::Command {
    let mut command = h.gpu_run(Who::Host);
    command.arg("place").args(args).env_remove("GPU_QUEUE_PLACE");
    command
}

#[test]
fn gpu_run_place_executes_its_program_in_its_own_process_once_told() {
    let h = Harness::start("places-front-end", Opts { arbiter: false, ..Opts::default() });
    let output = gpu_run_place(&h, &["--shared", "--vram", "1G", "--expected-secs", "60", "--share", "kernel-x",
        "--label", "front-end", "--", "/bin/sh", "-c", "echo \"$$ $GPU_QUEUE_PLACE\""])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    let (_, handover) = text.trim().split_once(' ').unwrap();
    let handover: Value = serde_json::from_str(handover).unwrap();
    assert!(handover["fd"].as_i64().unwrap() > 2);
    assert_eq!(handover["request"]["prepares"], true);
    assert_eq!(handover["request"]["share"], "kernel-x");
    assert_eq!(handover["request"]["label"], "front-end");
    // The program held the place and left: the place ends with it.
    h.wait_status(Who::Host, "the place ended with its program", |s| {
        s["jobs"].as_array().unwrap().iter().all(|j| j["state"] != "queued")
    });
}

#[test]
fn gpu_run_place_exits_125_on_its_cancel_file_and_2_on_a_usage_error() {
    let h = Harness::start("places-cancel", Opts { arbiter: false, ..Opts::default() });
    let (mut holder, _) = Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 60}));
    holder.until("granted", |line| line["granted"] == true);
    // Four counted entries of the user's pool stand ahead, so the pool's place stays untold.
    let _waiting: Vec<_> = (0..4)
        .map(|_| Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 60})))
        .collect();
    let cancel = h.dir.join("cancel-pending.json");
    let mut front_end = gpu_run_place(&h, &["--exclusive", "--expected-secs", "60", "--cancel-file",
        cancel.to_str().unwrap(), "--", "true"])
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    h.wait_status(Who::Host, "the place waits untold", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| {
            j["reason"].as_str().is_some_and(|r| r.starts_with("placed: position"))
        })
    });
    std::fs::write(&cancel, b"{}").unwrap();
    let written = Instant::now();
    let status = loop {
        if let Some(status) = front_end.try_wait().unwrap() {
            break status;
        }
        assert!(written.elapsed() < Duration::from_secs(1), "the front-end outlived its cancel file");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(125));
    let usage = gpu_run_place(&h, &["--exclusive", "--", ]).output().unwrap();
    assert_eq!(usage.status.code(), Some(2));
    let unknown = gpu_run_place(&h, &["--exclusive", "--bogus", "--", "true"]).output().unwrap();
    assert_eq!(unknown.status.code(), Some(2));
}

#[test]
fn gpu_run_place_exits_75_without_a_gpu_switch_or_one_without_places() {
    let dir = std::env::temp_dir().join(format!("places-outage-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let place = |socket: &std::path::Path| {
        std::process::Command::new(common::GPU_RUN)
            .args(["--socket", socket.to_str().unwrap(), "place", "--exclusive", "--expected-secs", "60", "--", "true"])
            .env("XDG_CONFIG_HOME", dir.join("config"))
            .env("XDG_STATE_HOME", dir.join("state"))
            .env_remove("GPU_QUEUE_PLACE")
            .output()
            .unwrap()
    };
    assert_eq!(place(&dir.join("absent.sock")).status.code(), Some(75));
    // A gpu-switch of an earlier build: it answers the lease without a preparation protocol.
    let socket = dir.join("old.sock");
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let old = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line).unwrap();
        let reply = json!({"ok": true, "lease_protocol": 2, "job": {"id": 1, "handle": "s1",
            "resume": {"id": 1, "token": "ab", "key": {"class": 1, "ns": 1}, "running": false}}});
        (&stream).write_all(format!("{reply}\n").as_bytes()).unwrap();
        line
    });
    let output = place(&socket);
    assert_eq!(output.status.code(), Some(75), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(old.join().unwrap().contains("\"prepares\":true"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn place_mux_transfers_resumes_fd_neg_one_and_cancels_untransferred_on_disconnect() {
    use gpu_arbiter::lease::{PlaceError, PlaceMux, Told};
    use gpu_arbiter::protocol::{Category, LeaseRequest, Mode, PlaceMuxEvent, WatchdogPolicy};
    use std::process::{Command, Stdio};

    let h = Harness::start("places-mux", Opts { arbiter: false, ..Opts::default() });
    let mut mux = PlaceMux::connect(h.sock(Who::Host)).unwrap();
    let req = |label: &str| LeaseRequest {
        category: Category::Other,
        max_runtime_secs: None,
        expected_runtime_secs: Some(60),
        shutdown_grace_secs: Some(5.0),
        mode: Mode::Shared,
        vram: Some(1 << 30),
        label: Some(label.into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: false,
        turn_secs: None,
        resume: None,
        watchdog: WatchdogPolicy::Standard,
        share: Some("mux-test".into()),
        prepares: true,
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
    };

    let added1 = mux.add("p1".into(), req("mux-p1")).unwrap();
    let added2 = mux.add("p2".into(), req("mux-p2")).unwrap();
    assert_ne!(added1.job.id, added2.job.id);

    let mut prepared = std::collections::HashSet::new();
    let deadline = Instant::now() + T;
    while prepared.len() < 2 && Instant::now() < deadline {
        if let Some(PlaceMuxEvent::Prepare { client_id, .. }) = mux
            .next_event(Some(Duration::from_millis(500)), &|| Ok(()))
            .unwrap()
        {
            prepared.insert(client_id);
        }
    }
    assert!(prepared.contains("p1") && prepared.contains("p2"), "prepared: {prepared:?}");

    // Spawn a live child role waiting on stdin for the fd=-1 handover JSON.
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "place_mux_child_resume_role", "--ignored", "--nocapture"])
        .env("GQ_PLACE_MUX_CHILD", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let handover = mux.transfer("p1", child.id()).unwrap();
    assert_eq!(handover.fd, -1, "place_mux transfer emits fd=-1 resume handover");
    assert!(handover.request.resume.is_some());

    // Closing mux cancels untransferred p2, while transferred p1 stays queued/detached.
    mux.close();
    h.wait_status(Who::Host, "p2 cancelled on mux disconnect", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| {
            j["id"] == added2.job.id && j["state"] == "cancelled"
        })
    });
    h.wait_status(Who::Host, "p1 remains queued after mux disconnect", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| {
            j["id"] == added1.job.id && j["state"] == "queued"
        })
    });

    // Previous owner (parent) cannot resume the transferred place.
    let err = Told::inherited_place(handover.clone()).err().unwrap();
    assert!(matches!(err, PlaceError::Refused(_)), "{err:?}");

    // Hand the fd=-1 handover JSON to the live child; child resumes, sends Ready, gets Granted, and releases.
    {
        let mut stdin = child.stdin.take().unwrap();
        let line = format!("{}\n", serde_json::to_string(&handover).unwrap());
        stdin.write_all(line.as_bytes()).unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "child failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    h.wait_status(Who::Host, "transferred p1 completed as done", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| {
            j["id"] == added1.job.id && j["state"] == "done"
        })
    });
}

#[test]
#[ignore]
fn place_mux_child_resume_role() {
    if std::env::var_os("GQ_PLACE_MUX_CHILD").is_none() {
        return;
    }
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
    let handover: gpu_arbiter::lease::PlaceHandover = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(handover.fd, -1);
    let ready = gpu_arbiter::protocol::ReadyFigures::of(&handover.request);
    let told = gpu_arbiter::lease::Told::inherited_place(handover).unwrap();
    let mut lease = told.granted(ready, |_| {}, &|| Ok(())).unwrap();
    lease.release();
}

#[test]
fn place_lead_time_delays_wakeup_behind_long_exclusive_holder_and_cli_override_wakes_early() {
    let h = Harness::start(
        "places-lead",
        Opts {
            arbiter: false,
            switch: json!({"preparation_lead_secs": 20.0}),
            ..Opts::default()
        },
    );
    let (mut holder, _) = Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 300}));
    holder.until("granted", |line| line["granted"] == true);

    // Default lead (20s) stays asleep behind the 300s exclusive holder.
    let (mut delayed, _) = Session::open(
        &h,
        &json!({"mode": "exclusive", "expected_runtime_secs": 60, "prepares": true, "share": "lead-a"}),
    );
    let heard = delayed.quiet(Duration::from_millis(500));
    assert!(
        heard.iter().all(|line| line.get("prepare").is_none()),
        "default-lead place must stay asleep behind 300s holder: {heard:?}"
    );

    // CLI `--prepare-lead-secs 400` overrides lead time and wakes immediately behind the 300s holder.
    let output = gpu_run_place(
        &h,
        &[
            "--exclusive",
            "--expected-secs",
            "60",
            "--share",
            "lead-b",
            "--prepare-lead-secs",
            "400",
            "--",
            "/bin/sh",
            "-c",
            "echo woken",
        ],
    )
    .output()
    .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "woken");

    // Releasing the exclusive holder early immediately wakes the delayed place.
    holder.send(&json!({"op": "release"}));
    delayed.until("prepare after early release", |line| line["prepare"] == true);
}

#[test]
fn preparing_exclusive_place_is_not_starved_by_cooperative_lease_and_wakes_before_coop_turn_ends() {
    let h = Harness::start(
        "places-no-starve",
        Opts {
            arbiter: false,
            switch: json!({
                "preparation_lead_secs": 0.6,
                "coop_min_hold_secs": 1.2,
                "shared_turn_secs": 1.2,
                "shared_budget_secs": 1.5,
                "job_kill_grace_secs": 0.2
            }),
            ..Opts::default()
        },
    );
    // 1) Exclusive holder exits; next exclusive place at POS 1 is not ready yet while a ready-on-arrival
    //    cooperative shared lease sits at POS 2: coop takes the free GPU immediately, a second coop lease
    //    behind excl_place does NOT jump in while coop runs, excl_place prepares and sends Ready, coop
    //    yields at its turn, and excl_place immediately takes the GPU (not starved).
    let (mut first, _) = Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 7200}));
    first.until("granted", |line| line["granted"] == true);
    let (mut excl_place, _) = Session::open(
        &h,
        &json!({"mode": "exclusive", "expected_runtime_secs": 7200, "prepares": true}),
    );
    let (mut coop, _) = Session::open(
        &h,
        &json!({
            "mode": "shared",
            "vram": 1 << 30,
            "expected_runtime_secs": 3961,
            "cooperative": true,
            "turn_secs": 1.2,
            "shutdown_grace_secs": 0.2
        }),
    );
    let (mut coop2, _) = Session::open(
        &h,
        &json!({
            "mode": "shared",
            "vram": 1 << 30,
            "expected_runtime_secs": 3961,
            "cooperative": true,
            "turn_secs": 1.2,
            "shutdown_grace_secs": 0.2
        }),
    );
    first.send(&json!({"op": "release"}));
    excl_place.until("prepare", |line| line["prepare"] == true);
    coop.until("ready POS 2 takes free GPU while POS 1 prepares", |line| line["granted"] == true);
    let heard = coop2.quiet(Duration::from_millis(300));
    assert!(
        heard.iter().all(|line| line.get("granted").is_none()),
        "second long coop lease must not pile onto busy GPU behind preparing exclusive: {heard:?}"
    );
    excl_place.send(&json!({
        "op": "ready",
        "vram": 0,
        "expected_runtime_secs": 7200,
        "max_runtime_secs": null,
        "shutdown_grace_secs": 5
    }));
    coop.until("coop yields at turn to ready exclusive POS 1", |line| line.get("shutdown").is_some());
    coop.send(&json!({"op": "release"}));
    excl_place.until("exclusive granted immediately after coop yields", |line| line["granted"] == true);
    excl_place.send(&json!({"op": "release"}));

    // 2) Now coop2 runs (expected=3961, turn=1.2s); a new exclusive place behind it
    //    must wake ~0.6s before turn=1.2s (NOT wait 3960s) and cause coop2 to yield.
    coop2.until("coop2 granted", |line| line["granted"] == true);
    let (mut next_excl, _) = Session::open(
        &h,
        &json!({"mode": "exclusive", "expected_runtime_secs": 7200, "prepares": true}),
    );
    next_excl.until("prepare before coop turn ends", |line| line["prepare"] == true);
    next_excl.send(&json!({
        "op": "ready",
        "vram": 0,
        "expected_runtime_secs": 7200,
        "max_runtime_secs": null,
        "shutdown_grace_secs": 5
    }));
    coop2.until("coop2 shutdown yield", |line| line.get("shutdown").is_some());
    coop2.send(&json!({"op": "release"}));
    next_excl.until("next exclusive granted", |line| line["granted"] == true);
    next_excl.send(&json!({"op": "release"}));
}

#[test]
fn cooperative_exclusive_lease_wakes_waiting_shared_place_before_turn_ends() {
    let h = Harness::start(
        "places-coop-excl",
        Opts {
            arbiter: false,
            switch: json!({
                "preparation_lead_secs": 0.6,
                "coop_min_hold_secs": 1.2,
                "shared_turn_secs": 1.2,
                "shared_budget_secs": 1.5,
                "job_kill_grace_secs": 0.2
            }),
            ..Opts::default()
        },
    );
    let (mut coop_excl, _) = Session::open(
        &h,
        &json!({
            "mode": "exclusive",
            "expected_runtime_secs": 7200,
            "cooperative": true,
            "turn_secs": 1.2,
            "shutdown_grace_secs": 0.2
        }),
    );
    coop_excl.until("coop exclusive granted", |line| line["granted"] == true);

    let (mut shared_place, _) = Session::open(&h, &place());
    shared_place.until("shared place prepared before coop exclusive turn ends", |line| line["prepare"] == true);
    shared_place.send(&ready());
    coop_excl.until("coop exclusive shutdown yield", |line| line.get("shutdown").is_some());
    coop_excl.send(&json!({"op": "release"}));
    shared_place.until("shared place granted after yield", |line| line["granted"] == true);
    shared_place.send(&json!({"op": "release"}));
}

#[test]
fn place_mux_fd_stays_registered_in_caller_epoll_across_gpu_switch_restart() {
    use gpu_arbiter::lease::PlaceMux;
    use gpu_arbiter::protocol::{Category, LeaseRequest, Mode, PlaceMuxEvent, WatchdogPolicy};
    use std::os::fd::{FromRawFd, OwnedFd};

    let mut h = Harness::start(
        "places-mux-epoll-restart",
        Opts {
            arbiter: false,
            switch: json!({"preparation_lead_secs": 45.0}),
            ..Opts::default()
        },
    );
    // Hold the GPU with a long exclusive lease so the muxed place stays untold across restart.
    let (mut holder, holder_reply) =
        Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 300}));
    holder.until("holder granted", |line| line["granted"] == true);

    let mut mux = PlaceMux::connect(h.sock(Who::Host)).unwrap();
    let outer_epfd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    assert!(outer_epfd >= 0);
    let outer_epfd = unsafe { OwnedFd::from_raw_fd(outer_epfd) };
    let mut reg = libc::epoll_event {
        events: libc::EPOLLIN as u32,
        u64: 1,
    };
    assert_eq!(
        unsafe { libc::epoll_ctl(std::os::fd::AsRawFd::as_raw_fd(&outer_epfd), libc::EPOLL_CTL_ADD, mux.fd(), &mut reg) },
        0
    );

    let added = mux
        .add(
            "p-restart".into(),
            LeaseRequest {
                category: Category::Other,
                max_runtime_secs: None,
                expected_runtime_secs: Some(60),
                shutdown_grace_secs: Some(5.0),
                mode: Mode::Exclusive,
                vram: Some(0),
                label: Some("mux-epoll-restart".into()),
                priority: 0,
                group: None,
                requeued: false,
                cooperative: false,
                turn_secs: None,
                resume: None,
                watchdog: WatchdogPolicy::Standard,
                share: Some("mux-epoll".into()),
                prepares: true,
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
            },
        )
        .unwrap();
    assert!(!added.told, "place stays untold behind 300s exclusive holder");

    let wait_outer = |timeout_ms: i32| -> i32 {
        let mut out = [libc::epoll_event { events: 0, u64: 0 }; 4];
        unsafe {
            libc::epoll_wait(
                std::os::fd::AsRawFd::as_raw_fd(&outer_epfd),
                out.as_mut_ptr(),
                out.len() as i32,
                timeout_ms,
            )
        }
    };

    // Drain any initial Waiting event before restart so EOF is the next event on the socket.
    while let Some(ev) = mux.next_event(Some(Duration::ZERO), &|| Ok(())).unwrap() {
        assert!(!matches!(ev, PlaceMuxEvent::Prepare { .. }), "must stay untold before release: {ev:?}");
    }

    // Restart gpu-switch: caller's outer epoll sees EOF, calls non-blocking next_event(0),
    // which transparently reconnects and re-registers all places without changing mux.fd().
    restart(&mut h);
    assert!(wait_outer(5000) > 0, "outer epoll must wake on daemon disconnect");
    // Drain non-blocking (triggers reconnect_all inside PlaceMux, plus any replayed Waiting event).
    while let Some(ev) = mux.next_event(Some(Duration::ZERO), &|| Ok(())).unwrap() {
        assert!(!matches!(ev, PlaceMuxEvent::Prepare { .. }), "must stay untold after restart: {ev:?}");
    }

    // Reattach holder and release it so gpu-switch tells "p-restart" on the NEW socket.
    drop(holder);
    let mut resume_req = json!({"mode": "exclusive", "expected_runtime_secs": 300});
    resume_req["resume"] = holder_reply["job"]["resume"].clone();
    let (mut holder, _) = Session::open(&h, &resume_req);
    holder.send(&json!({"op": "release"}));

    // The caller NEVER re-registered mux.fd() in outer_epfd, yet outer_epfd MUST wake when Prepare arrives!
    let mut got_prepare = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !got_prepare && Instant::now() < deadline {
        assert!(
            wait_outer(2000) > 0,
            "outer epoll MUST wake for Prepare after PlaceMux reconnect across gpu-switch restart"
        );
        while let Some(ev) = mux.next_event(Some(Duration::ZERO), &|| Ok(())).unwrap() {
            if matches!(ev, PlaceMuxEvent::Prepare { ref client_id, .. } if client_id == "p-restart") {
                got_prepare = true;
            }
        }
    }
    assert!(got_prepare, "never received Prepare via caller epoll after gpu-switch restart");
}

#[test]
fn shared_wave_packing_and_adaptive_fast_pipelining_on_mock_gpu() {
    const GIB: u64 = 1 << 30;
    let h = Harness::start(
        "places-wave-adaptive",
        Opts {
            arbiter: false,
            gpu_total_mib: Some(32 * 1024),
            switch: json!({
                "preparation_lead_secs": 45.0,
                "preparation_memory_throttle": false
            }),
            ..Opts::default()
        },
    );

    // Part 1: 6 shared 5 GiB places (30 GiB <= 32 GiB) are all Wave 1 (Position 1) and wake together,
    // while the 7th shared 5 GiB place overflows into Wave 2 (eta=120s > 45s) and stays asleep.
    let shared5 = json!({
        "mode": "shared",
        "vram": 5 * GIB,
        "category": "test",
        "expected_runtime_secs": 120,
        "prepares": true,
        "share": "wave-pack",
        "label": "wave-pack-suite"
    });
    let mut wave1 = Vec::new();
    for _ in 0..6 {
        let (s, _) = Session::open(&h, &shared5);
        wave1.push(s);
    }
    let (mut wave2_first, _) = Session::open(&h, &shared5);
    for (i, s) in wave1.iter_mut().enumerate() {
        s.until(&format!("wave1[{i}] prepare"), |line| line["prepare"] == true);
    }
    let heard = wave2_first.quiet(Duration::from_millis(400));
    assert!(
        heard.iter().all(|line| line.get("prepare").is_none()),
        "Wave 2 place must stay asleep while Wave 1 expects 120s: {heard:?}"
    );
    drop(wave2_first);
    drop(wave1);

    // Part 2: 24 GiB shared jobs declaring expected_runtime_secs=600 (1 job per wave on 32 GiB card).
    // Run 1 job that finishes quickly (~0.1s), then queue 8 more: adaptive history must ignore 600s
    // and wake all 8 immediately (past the old N=4 cap!).
    let big_req = json!({
        "mode": "shared",
        "vram": 24 * GIB,
        "category": "test",
        "expected_runtime_secs": 600,
        "prepares": true,
        "share": "fast-overdeclared",
        "label": "overdeclared-suite case"
    });
    let big_ready = json!({
        "op": "ready",
        "vram": 24 * GIB,
        "expected_runtime_secs": 600,
        "max_runtime_secs": null,
        "shutdown_grace_secs": 5
    });
    let (mut first, _) = Session::open(&h, &big_req);
    first.until("first prepare", |line| line["prepare"] == true);
    std::thread::sleep(Duration::from_millis(150));
    first.send(&big_ready);
    first.until("first granted", |line| line["granted"] == true);
    std::thread::sleep(Duration::from_millis(100));
    first.send(&json!({"op": "release"}));
    drop(first);

    // Wait for gpu-switch to record the first job as Done before submitting the burst.
    h.wait_status(Who::Host, "first overdeclared job done", |s| {
        s["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|j| j["label"] == "overdeclared-suite case" && j["state"] == "done")
    });

    let mut burst = Vec::new();
    for _ in 0..8 {
        let (s, _) = Session::open(&h, &big_req);
        burst.push(s);
    }
    for (i, s) in burst.iter_mut().enumerate() {
        s.until(&format!("burst[{i}] prepare"), |line| line["prepare"] == true);
    }
}

#[test]
fn stalled_place_auto_parks_lets_ready_lease_run_and_recovers_on_ready() {
    let h = Harness::start(
        "places-stall-autopark",
        Opts {
            arbiter: false,
            switch: json!({
                "preparation_places": 2,
                "preparation_max_jobs": 2,
                "preparation_stall_secs": 0.4
            }),
            ..Opts::default()
        },
    );

    // While a shared holder occupies the GPU (`expected=10s`), a preparing exclusive place at POS 1
    // blocks a longer ready shared lease (`expected=120s`); after `preparation_stall_secs`, it
    // auto-parks without cancellation, lets the ready shared lease join, and recovers POS 1 on Ready.
    let (mut holder, _) = Session::open(
        &h,
        &json!({
            "mode": "shared",
            "vram": 1 << 30,
            "category": "test",
            "expected_runtime_secs": 10,
            "prepares": false,
            "label": "shared-holder"
        }),
    );
    holder.until("holder granted", |line| line["granted"] == true);

    let place_req = json!({
        "mode": "exclusive",
        "vram": 0,
        "category": "test",
        "expected_runtime_secs": 30,
        "prepares": true,
        "host_memory_bytes": 4u64 << 30,
        "label": "stalled-place"
    });
    let ready_req = json!({
        "mode": "shared",
        "vram": 1 << 30,
        "category": "test",
        "expected_runtime_secs": 120,
        "prepares": false,
        "label": "ready-behind-stall"
    });

    let (mut stalled_sess, stalled_reply) = Session::open(&h, &place_req);
    let stalled_id = stalled_reply["job"]["id"].as_u64().unwrap();
    stalled_sess.until("place told", |line| line["prepare"] == true);
    stalled_sess.send(&json!({
        "op": "preparation_wait",
        "reason": "waiting for host memory: 4 GiB",
        "parked": false
    }));

    let (mut ready_sess, _) = Session::open(&h, &ready_req);
    // Within ~0.4s, stalled_sess auto-parks without cancellation and ready_sess joins beside holder!
    ready_sess.until("ready granted after stall", |line| line["granted"] == true);
    h.wait_status(Who::Host, "place marked stalled in status", |s| {
        s["jobs"].as_array().unwrap().iter().any(|j| {
            j["id"] == stalled_id
                && j["state"] == "queued"
                && j["preparation"]["stalled"] == true
        })
    });

    // Stalled place now finishes preparing and sends Ready; once shared holders release, it is granted cleanly.
    stalled_sess.send(&json!({
        "op": "ready",
        "vram": 0,
        "expected_runtime_secs": 30,
        "max_runtime_secs": null,
        "shutdown_grace_secs": 5
    }));
    holder.send(&json!({"op": "release"}));
    drop(holder);
    ready_sess.send(&json!({"op": "release"}));
    drop(ready_sess);

    stalled_sess.until("recovered place granted", |line| line["granted"] == true);
    stalled_sess.send(&json!({"op": "release"}));
}

#[test]
fn free_gpu_admits_next_ready_place_in_line_when_head_is_still_preparing() {
    let h = Harness::start(
        "places-free-gpu-ready",
        Opts {
            arbiter: false,
            switch: json!({
                "preparation_lead_secs": 45.0,
                "preparation_stall_secs": 60.0
            }),
            ..Opts::default()
        },
    );

    let (mut holder, _) = Session::open(&h, &json!({"mode": "exclusive", "expected_runtime_secs": 10}));
    holder.until("holder granted", |line| line["granted"] == true);

    let excl_place = json!({
        "mode": "exclusive",
        "vram": 0,
        "expected_runtime_secs": 10,
        "prepares": true
    });
    let (mut pos1, _) = Session::open(&h, &excl_place);
    let (mut pos2, _) = Session::open(&h, &excl_place);
    let (mut pos3, _) = Session::open(&h, &excl_place);
    pos1.until("pos1 told", |line| line["prepare"] == true);
    pos2.until("pos2 told", |line| line["prepare"] == true);
    pos3.until("pos3 told", |line| line["prepare"] == true);

    // POS 2 and POS 3 finish preparing before POS 1.
    let ready_msg = json!({
        "op": "ready",
        "vram": 0,
        "expected_runtime_secs": 10,
        "max_runtime_secs": null,
        "shutdown_grace_secs": 5
    });
    pos2.send(&ready_msg);
    pos3.send(&ready_msg);

    // Holder finishes -> GPU is free while POS 1 is still preparing -> POS 2 gets the GPU immediately!
    holder.send(&json!({"op": "release"}));
    drop(holder);
    pos2.until("pos2 takes free GPU ahead of preparing pos1", |line| line["granted"] == true);

    // POS 1 finishes preparing while POS 2 runs; once POS 2 releases, POS 1 (head) runs ahead of POS 3!
    pos1.send(&ready_msg);
    pos2.send(&json!({"op": "release"}));
    drop(pos2);
    pos1.until("pos1 kept POS 1 and runs ahead of pos3", |line| line["granted"] == true);
    pos1.send(&json!({"op": "release"}));
    drop(pos1);

    pos3.until("pos3 runs last", |line| line["granted"] == true);
    pos3.send(&json!({"op": "release"}));
}
