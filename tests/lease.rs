//! Lease clients: processes holding a grant for themselves, in the same
//! line as gpu-run jobs. Driven through `ninfer-mock lease-client`.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use common::*;
use serde_json::{json, Value};

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    seen: Vec<String>,
}

impl Client {
    fn start(h: &Harness, who: Who, args: &[&str]) -> Client {
        let mut child = Command::new(MOCK)
            .arg("lease-client")
            // Ordinary fixtures represent GPU users. Deadline tests override these.
            .args(["--mem", "1", "--sm", "50"])
            .args(args)
            .env("GPU_SWITCH_SOCKET", h.sock(who))
            .env("NINFER_MOCK_GPU_DIR", &h.gpu_dir)
            .env_remove("GPU_SWITCH_GRANTED")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx.send(l);
            }
        });
        let stdin = child.stdin.take();
        Client {
            child,
            stdin,
            lines: rx,
            seen: Vec::new(),
        }
    }

    fn pid(&self) -> i32 {
        self.child.id() as i32
    }

    /// The first line (seen or new) satisfying `f`.
    fn find(&mut self, timeout: Duration, f: impl Fn(&str) -> bool) -> Option<String> {
        if let Some(l) = self.seen.iter().find(|l| f(l)) {
            return Some(l.clone());
        }
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(l) => {
                    self.seen.push(l.clone());
                    if f(&l) {
                        return Some(l);
                    }
                }
                Err(_) => return None,
            }
        }
    }

    fn json(&mut self, timeout: Duration, key: &str) -> Option<Value> {
        self.find(timeout, |l| {
            serde_json::from_str::<Value>(l).is_ok_and(|v| v.get(key).is_some())
        })
        .map(|l| serde_json::from_str(&l).unwrap())
    }

    fn granted(&mut self, timeout: Duration) -> bool {
        self.find(timeout, |l| l == "granted").is_some()
    }

    fn release(&mut self) {
        if let Some(mut s) = self.stdin.take() {
            let _ = writeln!(s);
        }
        assert!(self
            .find(Duration::from_secs(10), |l| l == "released")
            .is_some());
        let _ = self.child.wait();
    }

    fn exited(&mut self) -> std::process::ExitStatus {
        self.child.wait().unwrap()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const T: Duration = Duration::from_secs(10);

#[test]
fn estimates_warn_only_when_omitted_and_accept_explicit_unknown_in_both_modes() {
    let h = Harness::start("estimate-warnings", Opts::default());
    for mode in [vec!["--exclusive"], vec!["--shared", "--vram", "1048576"]] {
        for estimate in [None, Some("-1"), Some("60"), Some("0"), Some("-2")] {
            let mut args = mode.clone();
            if let Some(value) = estimate {
                args.extend(["--expected-secs", value]);
            }
            let mut client = Client::start(&h, Who::Host, &args);
            let reply = client.json(T, "ok").unwrap();
            if matches!(estimate, Some("0" | "-2")) {
                assert_eq!(reply["ok"], false, "{reply}");
                assert!(!client.exited().success());
                continue;
            }
            assert_eq!(reply["ok"], true, "{reply}");
            assert_eq!(reply["warning"].is_string(), estimate.is_none(), "{reply}");
            assert!(client.granted(T));
            client.release();
        }
    }
}

#[test]
fn status_reports_independent_job_timings_instead_of_age() {
    let h = Harness::start("status-timing", Opts::default());
    let mut client = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "60"]);
    assert!(client.granted(T));
    std::thread::sleep(Duration::from_millis(200));
    let claim = h.gpu_dir.join(client.pid().to_string());
    std::fs::write(&claim, "mem=1 sm=0 type=C").unwrap();
    std::thread::sleep(Duration::from_millis(300));
    std::fs::write(&claim, "mem=0 sm=0 type=C").unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let job = h.job(Who::Host, 1);
    assert_eq!(job["expected_runtime_secs"], 60);
    assert!(
        job["timing"]["gpu_seconds"].as_f64().unwrap() >= 0.7,
        "{job}"
    );
    assert!(
        job["timing"]["no_vram_seconds"].as_f64().unwrap() > 0.05,
        "{job}"
    );
    assert!(
        job["timing"]["no_utilisation_seconds"].as_f64().unwrap() > 0.05,
        "{job}"
    );
    let output = h.run_ok(Who::Host, &["status"]);
    assert!(!output.split_whitespace().any(|tok| tok == "AGE"));
    assert!(output.contains("PREP") && output.contains("NO-VRAM") && output.contains("NO-UTIL"));
    client.release();
    let done = h.wait_job_state(Who::Host, 1, "done");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(done["timing"], h.job(Who::Host, 1)["timing"]);
}

/// The grant idles 0.3 s, computes 0.6 s, then idles 0.3 s: its figures cover only the 0.6 s it used the card.
#[test]
fn status_reports_the_card_and_the_jobs_processes_as_sampled_over_its_grant() {
    let h = Harness::start("status-telemetry", Opts::default());
    let mut client = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "60"]);
    assert!(client.granted(T));
    std::thread::sleep(Duration::from_millis(300));
    let claim = h.gpu_dir.join(client.pid().to_string());
    std::fs::write(&claim, "mem=512 sm=80 type=C").unwrap();
    std::thread::sleep(Duration::from_millis(600));
    std::fs::write(&claim, "mem=512 sm=0 type=C").unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let job = h.job(Who::Host, 1);
    let telemetry = &job["telemetry"];
    assert!(telemetry["samples"].as_u64().unwrap() >= 3, "sampled again and again, however slow a loaded host's polls: {job}");
    let seconds = telemetry["seconds"].as_f64().unwrap();
    assert!((0.3..1.0).contains(&seconds), "the 0.6 s of use, not the 1.2 s grant: {job}");
    assert_eq!(
        (&telemetry["power_watts"]["peak"], &telemetry["power_limit_watts"]["peak"]),
        (&json!(580.25), &json!(600.0)),
        "{job}"
    );
    let power = telemetry["power_watts"]["mean"].as_f64().unwrap();
    assert!((power - 580.25).abs() < 1e-6, "busy throughout what counts; the idle 35.5 W never counts: {job}");
    assert_eq!(telemetry["power_watts"]["p90"], json!(580.0), "{job}");
    assert_eq!(
        (&telemetry["process_sm_utilization"]["peak"], &telemetry["process_memory_utilization"]["peak"]),
        (&json!(80.0), &json!(40.0)),
        "{job}"
    );
    assert_eq!(
        (&telemetry["vram_mib"]["peak"], &telemetry["sm_clock_mhz"]["peak"]),
        (&json!(512.0), &json!(2700.0)),
        "{job}"
    );
    let throttled = |reason: &str| telemetry["throttle_seconds"][reason].as_f64();
    assert_eq!(throttled("gpu_idle"), None, "the idle stretches left: {job}");
    assert!(
        (throttled("sw_power_cap").unwrap() - seconds).abs() < 1e-6,
        "the mock limits every computing interval by its power cap: {job}"
    );
    assert_eq!(telemetry["throttle_cause_seconds"]["power"].as_f64(), throttled("sw_power_cap"), "{job}");
    let energy = &telemetry["energy"];
    let (joules, seconds) = (energy["joules"].as_f64().unwrap(), energy["seconds"].as_f64().unwrap());
    assert!((joules - 100.0 * seconds).abs() < 5.0, "the mock's steady 100 W: {job}");
    assert_eq!(telemetry["shared_seconds"], json!(0.0), "{job}");
    let output = h.run_ok(Who::Host, &["status", "1"]);
    assert!(
        output.contains("GPU over ") && output.contains("mean / p90 / peak: power ") && output.contains("its processes: SM "),
        "{output}"
    );
    let panel = h.run_ok(Who::Host, &["status"]);
    let row = panel.lines().find(|line| line.trim_start().starts_with("1 ") && line.contains(" W ")).unwrap_or_default();
    assert!(panel.contains("POWER MEAN/P90") && row.contains("/80 %"), "job 1's row in the job table: {panel}");
    client.release();
    let done = h.wait_job_state(Who::Host, 1, "done");
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(done["telemetry"], h.job(Who::Host, 1)["telemetry"], "frozen at the release");
}

#[test]
fn fitting_shared_job_backfills_past_shared_and_exclusive_waiters_within_longest_remaining_estimate(
) {
    let h = Harness::start(
        "backfill-horizon",
        Opts {
            gpu_total_mib: Some(32768),
            ..Opts::default()
        },
    );
    let mut first = Client::start(
        &h,
        Who::Host,
        &[
            "--shared",
            "--vram",
            &(27_u64 << 30).to_string(),
            "--expected-secs",
            "60",
        ],
    );
    assert!(first.granted(T));
    let mut second = Client::start(
        &h,
        Who::Host,
        &[
            "--shared",
            "--vram",
            &(1_u64 << 30).to_string(),
            "--expected-secs",
            "120",
        ],
    );
    assert!(second.granted(T));
    let mut large = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            &(13_u64 << 30).to_string(),
            "--expected-secs",
            "30",
        ],
    );
    large.json(T, "waiting").expect("large job blocked on VRAM");
    let mut exclusive = Client::start(&h, Who::Cont, &["--exclusive", "--expected-secs", "60"]);
    exclusive
        .json(T, "waiting")
        .expect("exclusive waits for the GPU");
    let mut long = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            &(1_u64 << 30).to_string(),
            "--expected-secs",
            "180",
        ],
    );
    let wait = long.json(T, "waiting").unwrap();
    assert!(
        wait["waiting"]
            .as_str()
            .unwrap()
            .contains("expected runtime"),
        "{wait}"
    );
    let mut small = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            &(1536_u64 << 20).to_string(),
            "--expected-secs",
            "90",
        ],
    );
    assert!(
        small.granted(T),
        "must fit the longest remaining estimate, not the shortest"
    );
    assert!(!large.granted(Duration::from_millis(50)));
    assert!(!exclusive.granted(Duration::from_millis(50)));
    assert!(!long.granted(Duration::from_millis(50)));
    small.release();
    drop(long);
    drop(exclusive);
    drop(large);
    second.release();
    first.release();
}

#[test]
fn expired_or_unknown_estimates_do_not_authorise_backfill() {
    for estimate in ["1", "0", "-1"] {
        let h = Harness::start(
            "backfill-no-horizon",
            Opts {
                gpu_total_mib: Some(32768),
                ..Opts::default()
            },
        );
        let mut args = vec!["--shared", "--vram", "28991029248"];
        if estimate != "0" {
            args.extend(["--expected-secs", estimate]);
        }
        let mut running = Client::start(&h, Who::Host, &args);
        assert!(running.granted(T));
        if estimate == "1" {
            std::thread::sleep(Duration::from_millis(1100));
        }
        let mut exclusive = Client::start(&h, Who::Cont, &["--exclusive", "--expected-secs", "1"]);
        exclusive.json(T, "waiting").unwrap();
        let mut small = Client::start(
            &h,
            Who::Cont,
            &["--shared", "--vram", "1048576", "--expected-secs", "1"],
        );
        let waiting = small.json(T, "waiting").unwrap();
        assert!(waiting["waiting"]
            .as_str()
            .unwrap()
            .contains("expected runtime"));
        assert!(!small.granted(Duration::from_millis(100)));
        drop(small);
        drop(exclusive);
        running.release();
    }
}

#[test]
fn expired_reattachment_reclaims_live_gpu_work_before_next_exclusive() {
    let mut h = Harness::start(
        "expired-reattachment",
        Opts {
            switch: json!({"reattach_grace_secs": 0.2}),
            ..Opts::default()
        },
    );
    let mut abandoned = Client::start(&h, Who::Host, &["--exclusive"]);
    assert!(abandoned.granted(T));
    wait_until("allocation visible", T, || !h.gpu_pids().is_empty());
    h.stop_switch();
    h.start_switch();
    let mut next = Client::start(&h, Who::Cont, &["--exclusive"]);
    assert!(next.granted(T));
    assert!(!gpu_arbiter::procs::alive(abandoned.pid() as u32));
    let reason = h.wait_job_state(Who::Host, 1, "failed");
    assert!(reason["error"]
        .as_str()
        .unwrap()
        .contains("did not come back"));
    next.release();
}

#[test]
fn native_shared_policy_requests_cleanup_for_budget_and_sole_holder_turn() {
    for (name, policy, waiter, expected) in [
        (
            "native-budget",
            json!({"shared_budget_secs": 0.5}),
            false,
            "budget",
        ),
        (
            "native-turn",
            json!({"shared_turn_secs": 0.3}),
            true,
            "turn",
        ),
    ] {
        let mut config = json!({"coop_min_hold_secs": 1000});
        config
            .as_object_mut()
            .unwrap()
            .extend(policy.as_object().unwrap().clone());
        let h = Harness::start(
            name,
            Opts {
                switch: config,
                ..Opts::default()
            },
        );
        let mut shared = Client::start(
            &h,
            Who::Host,
            &[
                "--shared",
                "--vram",
                "1048576",
                "--cooperative",
                "--shutdown-grace",
                "0.1",
            ],
        );
        assert!(shared.granted(T));
        let mut exclusive = waiter.then(|| Client::start(&h, Who::Cont, &["--exclusive"]));
        let shutdown = shared
            .json(T, "shutdown")
            .expect("Rust fairness requested cleanup");
        assert!(
            shutdown["shutdown"]["reason"]
                .as_str()
                .unwrap()
                .contains(expected),
            "{shutdown}"
        );
        assert_eq!(shutdown["shutdown"]["permanent"], false);
        shared.release();
        h.wait_job_state(Who::Host, 1, "yielded");
        if let Some(exclusive) = &mut exclusive {
            assert!(exclusive.granted(T));
            exclusive.release();
        }
    }
}

/// A cooperative lease that names its turn is asked to yield to a waiting exclusive job only after that turn,
/// however short the daemon's own; the grant echoes the turn.
#[test]
fn a_cooperative_lease_yields_after_the_turn_it_named() {
    let h = Harness::start(
        "named-turn",
        Opts {
            switch: json!({"coop_min_hold_secs": 0.2, "shared_turn_secs": 0.2, "coop_max_turn_secs": 30}),
            ..Opts::default()
        },
    );
    let mut shared = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", "1048576", "--cooperative", "--shutdown-grace", "0.1", "--turn-secs", "2.5"],
    );
    let reply = shared.json(T, "job").expect("the lease reply");
    assert_eq!(reply["job"]["turn_secs"], 2.5, "(a) the grant echoes the turn: {reply}");
    assert!(reply.get("warning").is_none_or(|w| !w.as_str().unwrap().contains("capped")), "{reply}");
    assert!(shared.granted(T));
    let granted = Instant::now();
    let mut exclusive = Client::start(&h, Who::Cont, &["--exclusive"]);
    assert!(
        shared.json(Duration::from_millis(1500), "shutdown").is_none(),
        "(b) no yield at the daemon's 0.2 s turn"
    );
    let shutdown = shared.json(T, "shutdown").expect("(c) a yield once the turn ends");
    assert!(granted.elapsed() >= Duration::from_secs_f64(2.4), "(c) not before 2.5 s: {:?}", granted.elapsed());
    assert_eq!(shutdown["shutdown"]["permanent"], false, "{shutdown}");
    shared.release();
    h.wait_job_state(Who::Host, 1, "yielded");
    assert!(exclusive.granted(T));
    exclusive.release();
    assert_eq!(h.job(Who::Host, 1)["turn_secs"], 2.5, "(d) status shows the turn");
}

/// A turn above the daemon's bound is granted capped, with a warning; the capped turn is what the yield waits for.
#[test]
fn a_turn_above_the_daemons_bound_is_capped_with_a_warning() {
    let h = Harness::start(
        "capped-turn",
        Opts { switch: json!({"coop_min_hold_secs": 100, "shared_turn_secs": 100, "coop_max_turn_secs": 0.5}), ..Opts::default() },
    );
    let mut shared = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", "1048576", "--cooperative", "--shutdown-grace", "0.1", "--turn-secs", "3600"],
    );
    let reply = shared.json(T, "job").expect("the lease reply");
    assert_eq!(reply["job"]["turn_secs"], 0.5, "(a) granted at the bound: {reply}");
    assert!(reply["warning"].as_str().is_some_and(|w| w.contains("capped at gpu-switch's longest turn, 0.5 s")), "(a) {reply}");
    assert!(shared.granted(T));
    let mut exclusive = Client::start(&h, Who::Cont, &["--exclusive"]);
    assert!(shared.json(T, "shutdown").is_some(), "(b) the capped turn ends, not the daemon's 100 s");
    shared.release();
    assert!(exclusive.granted(T));
    exclusive.release();
}

/// A named turn's admission is never ended by the shared budget before the turn and its grace are over.
#[test]
fn the_shared_budget_covers_a_named_turn() {
    let h = Harness::start("turn-budget", Opts { switch: json!({"shared_budget_secs": 0.5}), ..Opts::default() });
    let mut shared = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", "1048576", "--cooperative", "--shutdown-grace", "0.1", "--turn-secs", "2"],
    );
    assert!(shared.granted(T));
    let granted = Instant::now();
    assert!(shared.json(Duration::from_millis(1200), "shutdown").is_none(), "(a) not at the 0.5 s budget");
    let shutdown = shared.json(T, "shutdown").expect("(b) the budget once the turn and grace are over");
    assert!(granted.elapsed() >= Duration::from_secs_f64(1.9), "{:?}", granted.elapsed());
    assert!(shutdown["shutdown"]["reason"].as_str().unwrap().contains("budget"), "{shutdown}");
    shared.release();
}

#[test]
fn cooperative_exclusive_lease_yields_to_shared_waiter_after_its_turn_and_at_budget() {
    let h = Harness::start(
        "coop-excl-lease",
        Opts {
            switch: json!({"coop_min_hold_secs": 0.2, "shared_turn_secs": 0.2, "shared_budget_secs": 0.5, "coop_max_turn_secs": 30}),
            ..Opts::default()
        },
    );
    // 1) Cooperative exclusive lease yields to a waiting shared lease after its named turn.
    let mut excl = Client::start(
        &h,
        Who::Host,
        &["--exclusive", "--cooperative", "--shutdown-grace", "0.1", "--turn-secs", "1.2"],
    );
    let reply = excl.json(T, "job").expect("exclusive coop lease reply");
    assert_eq!(reply["job"]["turn_secs"], 1.2, "{reply}");
    assert!(excl.granted(T));
    let job = h.job(Who::Host, 1);
    assert_eq!(job["mode"], "exclusive", "{job}");
    assert_eq!(job["cooperative"], true, "{job}");
    assert_eq!(job["turn_secs"], 1.2, "{job}");
    let granted = Instant::now();
    let mut waiter = Client::start(&h, Who::Cont, &["--shared", "--vram", "1048576"]);
    assert!(
        excl.json(Duration::from_millis(600), "shutdown").is_none(),
        "must hold its named turn before yielding"
    );
    let shutdown = excl.json(T, "shutdown").expect("yield to waiting shared lease");
    assert!(granted.elapsed() >= Duration::from_secs_f64(1.1), "{:?}", granted.elapsed());
    assert_eq!(shutdown["shutdown"]["permanent"], false, "{shutdown}");
    excl.release();
    let yielded_excl = h.wait_job_state(Who::Host, 1, "yielded");
    assert!(
        yielded_excl["error"]
            .as_str()
            .unwrap()
            .contains("exclusive GPU turn ended with another job waiting"),
        "{yielded_excl}"
    );
    assert!(waiter.granted(T));
    waiter.release();

    // 2) With no waiter, cooperative exclusive lease still respects its budget.
    let mut solo = Client::start(
        &h,
        Who::Host,
        &["--exclusive", "--cooperative", "--shutdown-grace", "0.1"],
    );
    assert!(solo.granted(T));
    let shutdown = solo.json(T, "shutdown").expect("budget yield without waiter");
    assert!(
        shutdown["shutdown"]["reason"].as_str().unwrap().contains("budget"),
        "{shutdown}"
    );
    assert_eq!(shutdown["shutdown"]["permanent"], false, "{shutdown}");
    solo.release();
    h.wait_job_state(Who::Host, 2, "yielded");
}

fn own_jobs(h: &Harness, who: Who) -> Vec<Value> {
    h.status(who)["jobs"].as_array().unwrap().clone()
}

#[test]
fn grant_on_connect_then_release() {
    let h = Harness::start("lease-grant", Opts::default());
    let mut c = Client::start(&h, Who::Host, &["--exclusive", "--label", "train-x"]);
    let ok = c.json(T, "ok").unwrap();
    assert_eq!(ok["ok"], true);
    assert_eq!(ok["lease_protocol"], 2);
    assert_eq!(ok["job"]["id"], 1);
    assert!(ok["job"]["handle"].as_str().unwrap().ends_with('1'));
    let g = c.json(T, "granted").unwrap();
    assert_eq!(g, json!({"granted": true, "lease_protocol": 2}));
    assert!(c.granted(T));
    let jobs = own_jobs(&h, Who::Host);
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0]["lease"], true);
    assert_eq!(jobs[0]["label"], "train-x");
    assert_eq!(jobs[0]["state"], "running");
    assert_eq!(jobs[0]["pid"], c.pid());
    c.release();
    h.wait_job_state(Who::Host, 1, "done");
}

#[test]
fn refused_request_carries_the_protocol_marker() {
    let h = Harness::start("lease-bad", Opts::default());
    let mut c = Client::start(&h, Who::Cont, &["--shared"]);
    let r = c.json(T, "ok").unwrap();
    assert_eq!(r["ok"], false);
    assert_eq!(r["lease_protocol"], 2);
    assert!(r["error"].as_str().unwrap().contains("--vram"));
    assert!(!c.exited().success());
}

#[test]
fn waits_behind_ninfer_until_switch_gpu() {
    let h = Harness::start("lease-ninfer", Opts::default());
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    let mut c = Client::start(
        &h,
        Who::Cont,
        &["--shared", "--vram", &(1u64 << 30).to_string()],
    );
    let w = c.json(T, "waiting").unwrap();
    assert_eq!(
        w["waiting"],
        "NInfer holds the GPU; NOT running until 'gpu-run switch-gpu'"
    );
    assert_eq!(w["lease_protocol"], 2);
    assert!(!c.granted(Duration::from_millis(500)));
    assert_eq!(h.status(Who::Host)["others"]["waiting"], 1);
    h.run_ok(Who::Host, &["switch-gpu"]);
    assert!(c.granted(T));
    assert_eq!(h.word(), "RUNNING_JOBS");
    c.release();
    h.wait_word("SERVING");
    assert_eq!(h.starts().len(), 2);
}

#[test]
fn shared_room_by_max_of_declared_and_observed() {
    let h = Harness::start(
        "lease-room",
        Opts {
            gpu_total_mib: Some(10000),
            ..Opts::default()
        },
    );
    let m = |mib: u64| (mib << 20).to_string();
    let mut a = Client::start(
        &h,
        Who::Host,
        &[
            "--shared",
            "--vram",
            &m(6000),
            "--mem",
            "2000",
            "--sm",
            "50",
        ],
    );
    assert!(a.granted(T));
    wait_until("on the card", T, || !h.gpu_pids().is_empty());
    std::thread::sleep(Duration::from_millis(200));
    let mut fits = Client::start(
        &h,
        Who::Cont,
        &["--shared", "--vram", &m(4000), "--hold-ms", "10"],
    );
    assert!(fits.granted(T), "10000 - max(6000, 2000) = 4000 fits");
    assert!(fits.exited().success());
    h.wait_job_state(Who::Cont, 1, "done");
    let mut big = Client::start(&h, Who::Cont, &["--shared", "--vram", &m(4001)]);
    let w = big
        .find(T, |l| l.contains("\"waiting\"") && l.contains("VRAM"))
        .expect("waits for room");
    assert!(
        w.contains("4001 MiB of VRAM beside 1 job(s): 4000 MiB available"),
        "{w}"
    );
    assert!(!big.granted(Duration::from_millis(400)));
    a.release();
    assert!(big.granted(T));
    big.release();
}

#[test]
fn dropped_connection_frees_the_grant() {
    let h = Harness::start("lease-drop", Opts::default());
    let mut a = Client::start(&h, Who::Host, &["--exclusive"]);
    assert!(a.granted(T));
    let mut b = Client::start(&h, Who::Cont, &["--exclusive"]);
    let w = b.json(T, "waiting").unwrap();
    assert!(
        w["waiting"].as_str().unwrap().contains("job(s) on the GPU"),
        "{w}"
    );
    a.child.kill().unwrap();
    assert!(b.granted(T), "a dead client's grant is gone");
    h.wait_job_state(Who::Host, 1, "done");
    b.release();
}

#[test]
fn signals_go_to_the_client() {
    let h = Harness::start(
        "lease-signal",
        Opts {
            switch: json!({"startup_idle_secs": 0.5, "sigint_to_sigterm_secs": 0.3, "sigterm_to_sigkill_secs": 0.3}),
            ..Opts::default()
        },
    );
    // Cross-side kill: the client delivers SIGINT to itself and dies.
    let mut c = Client::start(&h, Who::Cont, &["--exclusive", "--sm", "50"]);
    assert!(c.granted(T));
    wait_until("on the card", T, || !h.gpu_pids().is_empty());
    let handle = own_jobs(&h, Who::Cont)[0]["handle"]
        .as_str()
        .unwrap()
        .to_string();
    h.run_ok(Who::Host, &["kill", &handle]);
    let s = c.json(T, "signal").unwrap();
    assert_eq!(s, json!({"signal": "INT", "lease_protocol": 2}));
    let st = c.exited();
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&st),
        Some(libc::SIGINT)
    );
    let j = h.wait_job_state(Who::Cont, 1, "killed");
    assert!(j["error"].as_str().unwrap().starts_with("killed by "));
}

fn rules(j: &Value) -> Vec<Value> {
    j["violations"]
        .as_array()
        .map(|all| all.iter().map(|v| v["rule"].clone()).collect())
        .unwrap_or_default()
}

#[test]
fn allocation_deadline_tells_lease_clients_in_both_modes() {
    for mode in ["exclusive", "shared"] {
        let h = Harness::start(&format!("lease-startup-{mode}"), Opts::default());
        let args = match mode {
            "shared" => vec![
                "--shared",
                "--vram",
                "1073741824",
                "--mem",
                "0",
                "--sm",
                "0",
            ],
            _ => vec!["--exclusive", "--mem", "0", "--sm", "0"],
        };
        let mut c = Client::start(&h, Who::Host, &args);
        assert!(c.granted(T));
        let started = Instant::now();
        let notice = c.json(T, "violation").expect("typed violation");
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(notice["violation"]["rule"], "no_vram");
        assert_eq!(
            notice["violation"]["text"],
            "no GPU VRAM allocation within 1 s of the grant"
        );
        assert_eq!(h.job(Who::Host, 1)["state"], "running");
        c.release();
        let j = h.wait_job_state(Who::Host, 1, "done");
        assert!(j["terminal_status"].is_null(), "{j:#}");
        assert_eq!(rules(&j), [json!("no_vram")]);
    }
}

#[test]
fn allocation_deadline_is_not_suppressed_by_another_shared_holder() {
    let h = Harness::start("lease-startup-shared", Opts::default());
    let mut busy = Client::start(&h, Who::Host, &["--shared", "--vram", "1073741824"]);
    assert!(busy.granted(T));
    let mut empty = Client::start(
        &h,
        Who::Host,
        &[
            "--shared",
            "--vram",
            "1073741824",
            "--mem",
            "0",
            "--sm",
            "0",
        ],
    );
    assert!(empty.granted(T));
    let notice = empty.json(T, "violation").expect("typed violation");
    assert_eq!(notice["violation"]["rule"], "no_vram");
    assert_eq!(rules(&h.job(Who::Host, 2)), [json!("no_vram")]);
    assert!(rules(&h.job(Who::Host, 1)).is_empty());
    empty.release();
    busy.release();
}

#[test]
fn allocated_lease_clients_are_told_of_idle_compute_in_both_modes() {
    for mode in ["exclusive", "shared"] {
        let h = Harness::start(
            &format!("lease-idle-{mode}"),
            Opts {
                switch: json!({"idle_secs": 0.3}),
                ..Opts::default()
            },
        );
        let args = match mode {
            "shared" => vec![
                "--shared",
                "--vram",
                "1073741824",
                "--mem",
                "100",
                "--sm",
                "0",
            ],
            _ => vec!["--exclusive", "--mem", "100", "--sm", "0"],
        };
        let mut c = Client::start(&h, Who::Host, &args);
        assert!(c.granted(T));
        let notice = c.json(T, "violation").expect("typed violation");
        assert_eq!(notice["violation"]["rule"], "no_initial_compute");
        assert_eq!(
            notice["violation"]["text"],
            "no GPU compute in the first 3 s of the grant"
        );
        assert!(c.json(Duration::from_millis(500), "signal").is_none());
        c.release();
        let j = h.wait_job_state(Who::Host, 1, "done");
        assert_eq!(rules(&j), [json!("no_initial_compute")]);
    }
}

#[test]
fn a_client_inside_a_gpu_run_job_takes_no_grant() {
    let h = Harness::start("lease-nested", Opts::default());
    let id = h.submit(
        Who::Host,
        EXCL,
        &[
            "sh",
            "-c",
            &format!("{MOCK} lease-client --exclusive --hold-ms 200"),
        ],
    );
    assert_eq!(
        h.wait_job(Who::Host, id),
        0,
        "it would deadlock behind its own job otherwise"
    );
    let log = h.run_ok(Who::Host, &["logs", &id.to_string()]);
    assert_eq!(log.trim(), format!("nested {id}"));
    assert_eq!(own_jobs(&h, Who::Host).len(), 1, "no lease job was created");
}

#[test]
fn other_side_sees_a_lease_like_any_job() {
    let h = Harness::start("lease-cross", Opts::default());
    let two_g = (2u64 << 30).to_string();
    let mut c = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", &two_g, "--label", "SECRET-LABEL"],
    );
    assert!(c.granted(T));
    let cont = h.run_ok(Who::Cont, &["status", "--json"]);
    assert!(
        !cont.contains("SECRET-LABEL"),
        "labels stay with the owner: {cont}"
    );
    let s: Value = serde_json::from_str(&cont).unwrap();
    assert_eq!(s["others"]["running"], 1);
    assert!(s["jobs"].as_array().unwrap().is_empty());
    let o = &s["other_jobs"][0];
    assert_eq!(o["handle"], format!("{}1", host_prefix()));
    assert_eq!(o["mode"], "shared");
    assert_eq!(o["vram"], 2u64 << 30);
    assert_eq!(o["state"], "running");
    // A gpu-run job behind an exclusive lease sees it as a running job.
    let mut ex = Client::start(&h, Who::Cont, &["--exclusive"]);
    let w = ex.json(T, "waiting").unwrap();
    assert!(
        w["waiting"]
            .as_str()
            .unwrap()
            .contains("1 job(s) on the GPU"),
        "{w}"
    );
    c.release();
    assert!(ex.granted(T));
    let host = h.status(Who::Host);
    assert_eq!(host["others"]["running"], 1);
    ex.release();
}

fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn census(h: &Harness, who: Who, group: &str) -> Value {
    let mut stream = std::os::unix::net::UnixStream::connect(h.sock(who)).unwrap();
    writeln!(stream, "{}", json!({"op": "census", "group": group})).unwrap();
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply).unwrap();
    serde_json::from_str::<Value>(&reply).unwrap()["census"].clone()
}

#[test]
fn a_shared_member_of_a_running_group_never_queues_and_counts_once() {
    let h = Harness::start(
        "lease-group",
        Opts {
            gpu_total_mib: Some(10000),
            ..Opts::default()
        },
    );
    let m = |mib: u64| (mib << 20).to_string();
    let shared = |vram: u64, mem: &str, group: &str| {
        vec![
            "--shared".to_string(),
            "--vram".into(),
            m(vram),
            "--mem".into(),
            mem.into(),
            "--sm".into(),
            "50".into(),
            "--group".into(),
            group.into(),
        ]
    };
    let mut a = Client::start(&h, Who::Host, &strs(&shared(6000, "2000", "job-a")));
    assert!(a.granted(T));
    wait_until("on the card", T, || !h.gpu_pids().is_empty());
    let mut blocker = Client::start(&h, Who::Cont, &["--exclusive"]);
    blocker.json(T, "waiting").unwrap();
    let mut member = Client::start(&h, Who::Host, &strs(&shared(6000, "1000", "job-a")));
    assert!(
        member.granted(T),
        "a member passes the waiting exclusive and ignores room"
    );
    drop(blocker);
    wait_until("both on the card", T, || h.gpu_pids().len() == 2);
    std::thread::sleep(Duration::from_millis(200));
    let mut beside = Client::start(&h, Who::Cont, &["--shared", "--vram", &m(3000)]);
    assert!(
        beside.granted(T),
        "the group counts once: 10000 - max(6000, 3000) = 4000 >= 3000"
    );
    beside.release();
    member.release();
    a.release();
}

#[test]
fn a_requeued_lease_goes_behind_the_head_before_fresh_waiters() {
    let h = Harness::start("lease-requeued", Opts::default());
    let mut holder = Client::start(&h, Who::Host, &["--exclusive", "--label", "holder"]);
    assert!(holder.granted(T));
    let mut first = Client::start(&h, Who::Host, &["--exclusive", "--label", "first"]);
    first.json(T, "waiting").unwrap();
    let mut fresh = Client::start(&h, Who::Host, &["--exclusive", "--label", "fresh"]);
    fresh.json(T, "waiting").unwrap();
    let mut again = Client::start(
        &h,
        Who::Host,
        &["--exclusive", "--label", "again", "--requeued"],
    );
    again.json(T, "waiting").unwrap();
    let mut yielded = Client::start(
        &h,
        Who::Host,
        &["--exclusive", "--label", "yielded", "--cooperative", "--requeued"],
    );
    yielded.json(T, "waiting").unwrap();
    let positions: Vec<(String, u64)> = own_jobs(&h, Who::Host)
        .iter()
        .filter(|j| j["state"] == "queued")
        .map(|j| {
            (
                j["label"].as_str().unwrap().to_string(),
                j["position"].as_u64().unwrap(),
            )
        })
        .collect();
    let at = |label: &str| positions.iter().find(|(l, _)| l == label).unwrap().1;
    assert_eq!(
        (at("first"), at("again"), at("fresh"), at("yielded")),
        (1, 2, 3, 4),
        "{positions:?}"
    );
    holder.release();
    first.release();
    again.release();
    fresh.release();
    yielded.release();
}

#[test]
fn census_counts_other_parties_and_waiting_exclusives() {
    let h = Harness::start("lease-census", Opts::default());
    let gib = (1u64 << 30).to_string();
    let mut mine = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", &gib, "--group", "mine"],
    );
    assert!(mine.granted(T));
    let mut sibling = Client::start(
        &h,
        Who::Host,
        &["--shared", "--vram", &gib, "--group", "mine"],
    );
    assert!(sibling.granted(T));
    let mut coop = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            &gib,
            "--group",
            "theirs",
            "--cooperative",
        ],
    );
    assert!(coop.granted(T));
    assert_eq!(
        census(&h, Who::Host, "mine"),
        json!({"exclusive_waiting": false, "others": 1, "non_cooperative_others": 0})
    );
    let mut timed = Client::start(&h, Who::Host, &["--exclusive"]);
    timed.json(T, "waiting").unwrap();
    assert_eq!(
        census(&h, Who::Cont, "theirs"),
        json!({"exclusive_waiting": true, "others": 1, "non_cooperative_others": 1})
    );
    coop.release();
    sibling.release();
    mine.release();
    assert!(timed.granted(T));
    timed.release();
}

/// The container side's only job, killed by the host side: the queue's own way to end a grant.
fn kill_the_container_job(h: &Harness) -> u64 {
    let job = own_jobs(h, Who::Cont).remove(0);
    h.run_ok(Who::Host, &["kill", job["handle"].as_str().unwrap()]);
    job["id"].as_u64().unwrap()
}

#[test]
fn shutdown_acknowledgement_does_not_extend_the_deadline() {
    let h = Harness::start(
        "shutdown-deadline",
        Opts {
            switch: json!({"sigterm_to_sigkill_secs": 0.1}),
            ..Opts::default()
        },
    );
    h.wait_word("OFF");
    let mut client = Client::start(
        &h,
        Who::Cont,
        &[
            "--exclusive",
            "--shutdown-grace",
            "0.4",
            "--ack-shutdown",
            "--ignore-int",
            "--ignore-term",
        ],
    );
    assert!(client.granted(T));
    let start = Instant::now();
    kill_the_container_job(&h);
    let notice = client.json(T, "shutdown").expect("typed shutdown");
    assert_eq!(notice["shutdown"]["permanent"], true);
    assert!(notice["shutdown"]["reason"]
        .as_str()
        .unwrap()
        .starts_with("killed by "));
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(client.exited().signal(), Some(9));
    assert!(start.elapsed() >= Duration::from_millis(500));
    assert!(start.elapsed() < Duration::from_secs(2));
    let journal = std::fs::read_to_string(h.dir.join("switch-state/failures.jsonl")).unwrap();
    let events: Vec<Value> = journal
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(events
        .iter()
        .any(|entry| entry["event"] == "shutdown_handler_started"));
    assert!(events
        .iter()
        .any(|entry| entry["event"] == "shutdown_requested"));
}

#[test]
fn cooperative_cleanup_preserves_the_permanent_failure_reason() {
    let h = Harness::start("shutdown-cleanup", Opts::default());
    h.wait_word("OFF");
    let mut client = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            "1000000",
            "--shutdown-grace",
            "2",
            "--ack-shutdown",
        ],
    );
    assert!(client.granted(T));
    let id = kill_the_container_job(&h);
    let notice = client.json(T, "shutdown").expect("typed shutdown");
    client.release();
    h.wait_job_state(Who::Cont, id, "killed");
    let job = h.job(Who::Cont, id);
    assert_eq!(job["error"], notice["shutdown"]["reason"]);
}

#[test]
fn zero_vram_after_prior_use_is_also_reported() {
    let h = Harness::start(
        "zero-after-use",
        Opts {
            switch: json!({"startup_idle_secs": 0.2}),
            ..Opts::default()
        },
    );
    h.wait_word("OFF");
    let mut client = Client::start(&h, Who::Host, &["--exclusive"]);
    assert!(client.granted(T));
    std::thread::sleep(Duration::from_millis(300));
    std::fs::write(
        h.gpu_dir.join(client.pid().to_string()),
        "mem=0 sm=0 type=C",
    )
    .unwrap();
    let notice = client.json(T, "violation").expect("typed violation");
    assert_eq!(notice["violation"]["rule"], "no_vram");
    client.release();
    assert_eq!(rules(&h.wait_job_state(Who::Host, 1, "done")), [json!("no_vram")]);
}

#[test]
fn zero_vram_cleanup_does_not_keep_a_gpu_grant() {
    let h = Harness::start(
        "shutdown-no-grant",
        Opts {
            switch: json!({"startup_idle_secs": 0.15}),
            ..Opts::default()
        },
    );
    h.wait_word("OFF");
    let mut stopped = Client::start(
        &h,
        Who::Cont,
        &[
            "--exclusive",
            "--mem",
            "0",
            "--sm",
            "0",
            "--shutdown-grace",
            "2",
        ],
    );
    assert!(stopped.granted(T));
    let id = kill_the_container_job(&h);
    stopped.json(T, "shutdown").expect("shutdown request");
    h.wait_job_state(Who::Cont, id, "stopping");
    let mut next = Client::start(&h, Who::Host, &["--exclusive"]);
    assert!(
        next.granted(Duration::from_secs(1)),
        "CPU cleanup blocked a GPU grant"
    );
    stopped.release();
    next.release();
}

#[test]
fn shutdown_cleanup_cannot_reallocate_the_gpu_after_revocation() {
    let h = Harness::start(
        "shutdown-reallocate",
        Opts {
            switch: json!({"startup_idle_secs": 0.15}),
            ..Opts::default()
        },
    );
    h.wait_word("OFF");
    let mut stopped = Client::start(
        &h,
        Who::Cont,
        &[
            "--exclusive",
            "--mem",
            "0",
            "--sm",
            "0",
            "--shutdown-grace",
            "2",
        ],
    );
    assert!(stopped.granted(T));
    let id = kill_the_container_job(&h);
    stopped.json(T, "shutdown").expect("shutdown request");
    h.wait_job_state(Who::Cont, id, "stopping");
    std::fs::write(
        h.gpu_dir.join(stopped.pid().to_string()),
        "mem=1 sm=50 type=C",
    )
    .unwrap();
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(stopped.exited().signal(), Some(9));
    let job = h.wait_job_state(Who::Cont, id, "killed");
    assert!(job["error"].as_str().unwrap().contains("grant was revoked"));
}

/// A lease session the test process holds itself, read line by line.
struct Session {
    stream: UnixStream,
    lines: std::io::Lines<BufReader<UnixStream>>,
}

impl Session {
    /// An exclusive lease, once granted, and the job its reply names.
    fn granted(h: &Harness) -> (Session, Value) {
        let stream = UnixStream::connect(h.sock(Who::Host)).unwrap();
        let lines = BufReader::new(stream.try_clone().unwrap()).lines();
        let mut session = Session { stream, lines };
        let lease = json!({"op": "lease", "mode": "exclusive", "label": "", "priority": 0, "group": null,
                           "requeued": false, "cooperative": false, "expected_runtime_secs": -1});
        session.send(lease);
        let job = session.next()["job"].clone();
        while session.next()["granted"] != true {}
        (session, job)
    }

    fn send(&self, message: Value) {
        writeln!(&self.stream, "{message}").unwrap();
    }

    fn next(&mut self) -> Value {
        serde_json::from_str(&self.lines.next().unwrap().unwrap()).unwrap()
    }

    /// The answer to a release: each rule the grant broke, with its run.
    fn release(&mut self) -> Vec<(Value, Value)> {
        self.send(json!({"op": "release"}));
        let answer = loop {
            let line = self.next();
            if line.get("violations").is_some() {
                break line;
            }
        };
        answer["violations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| (v["rule"].clone(), v["run"].clone()))
            .collect()
    }
}

#[test]
fn the_answer_to_a_release_lists_every_rule_the_grant_broke() {
    let h = Harness::start("release-answer", Opts::default());
    let (mut session, job) = Session::granted(&h);
    assert_eq!(job["contract_protocol"], 2);
    // The test process holds no VRAM: its grant breaks the startup rule and is told so.
    assert_eq!(session.next()["violation"]["rule"], "no_vram");
    let rules = session.release();
    assert_eq!(rules[0], (json!("no_vram"), json!(1)), "{rules:?}");
    let j = h.wait_job_state(Who::Host, 1, "done");
    assert_eq!(
        j["violations"].as_array().unwrap().len(),
        rules.len(),
        "{j:#}"
    );
}

/// A lease whose holder, the test process, holds VRAM and computes as the mock nvidia-smi reports it. Its GPU use
/// ends before its session does: the service ends a departed holder whose processes keep GPU memory.
struct Computing {
    claim: std::path::PathBuf,
    session: Session,
}

impl Computing {
    /// An exclusive lease, once granted, whose holder then computes; and the job its reply names.
    fn granted(h: &Harness) -> (Computing, Value) {
        let (session, job) = Session::granted(h);
        let claim = h.gpu_dir.join(std::process::id().to_string());
        let computing = Computing { claim, session };
        computing.computes(50);
        (computing, job)
    }

    fn computes(&self, sm: u32) {
        std::fs::write(&self.claim, format!("mem=1 sm={sm} type=C")).unwrap();
    }

    /// The answer to a release, given once the holder has left the GPU.
    fn release(mut self) -> Vec<(Value, Value)> {
        self.leaves_gpu();
        self.session.release()
    }

    fn leaves_gpu(&self) {
        let _ = std::fs::remove_file(&self.claim);
    }
}

impl Drop for Computing {
    fn drop(&mut self) {
        self.leaves_gpu();
    }
}

/// A lease that computes past the first-compute deadline, then dozes past the warm-up: idle for everything the
/// duty rule measured.
fn dozing_lease(h: &Harness) -> (Computing, Value) {
    let (computing, job) = Computing::granted(h);
    std::thread::sleep(Duration::from_secs(4));
    computing.computes(0);
    std::thread::sleep(Duration::from_secs(4));
    assert!(
        rules(&h.job(Who::Host, 1)).is_empty(),
        "the duty rule is judged only when the grant stops working"
    );
    (computing, job)
}

#[test]
fn the_answer_to_a_release_carries_the_duty_judged_over_the_whole_grant() {
    let h = Harness::start("release-duty", Opts::default());
    let (computing, _) = dozing_lease(&h);
    assert_eq!(computing.release(), [(json!("low_compute_duty"), json!(1))]);
}

#[test]
fn a_failure_report_ends_the_span_the_duty_rule_judges() {
    let h = Harness::start("failed-duty", Opts::default());
    let (computing, _) = dozing_lease(&h);
    computing
        .session
        .send(json!({"op": "failed", "reason": "the test's work failed"}));
    // Its teardown computes again: that is not its work and must not dilute what it idled.
    computing.computes(50);
    std::thread::sleep(Duration::from_secs(4));
    assert_eq!(computing.release(), [(json!("low_compute_duty"), json!(1))]);
}

#[test]
fn vram_retention_begins_once_the_duty_is_judged() {
    let h = Harness::start("retention-duty", Opts::default());
    let (computing, job) = dozing_lease(&h);
    let control = UnixStream::connect(h.sock(Who::Host)).unwrap();
    writeln!(
        &control,
        "{}",
        json!({"op": "retain_vram", "seconds": 30, "resume": job["resume"]})
    )
    .unwrap();
    let reply: Value =
        serde_json::from_str(&BufReader::new(&control).lines().next().unwrap().unwrap()).unwrap();
    assert_eq!(reply["ok"], true, "{reply:#}");
    assert_eq!(rules(&h.job(Who::Host, 1)), [json!("low_compute_duty")]);
    assert_eq!(computing.release(), [(json!("low_compute_duty"), json!(1))]);
}

#[test]
fn watch_status_streams_and_adaptive_idle_polling_scales_with_watchers() {
    use gpu_arbiter::client::{card_snapshot, watch_status};

    let h = Harness::start(
        "watch-adaptive",
        Opts {
            switch: json!({
                "gpu_poll_interval_secs": 0.05,
                "gpu_idle_poll_interval_secs": 2.0
            }),
            ..Opts::default()
        },
    );
    // Wait until the daemon has produced its initial readable sample.
    wait_until("initial card sample", T, || {
        card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).is_ok()
    });
    // Settle past the initial startup tick into idle cadence.
    std::thread::sleep(Duration::from_millis(150));
    let first = card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let second = card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    assert_eq!(
        first.sampled_at, second.sampled_at,
        "card_snapshot reads cached data without triggering extra NVML queries while idle"
    );

    // Connect two concurrent WatchStatus streams; both receive pushed frames at active cadence.
    let sock1 = h.sock(Who::Host).to_path_buf();
    let sock2 = h.sock(Who::Host).to_path_buf();
    let collect = |sock: std::path::PathBuf| {
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let mut frames = 0usize;
            watch_status(
                &sock,
                Duration::from_secs(2),
                Duration::from_millis(100),
                |frame| {
                    assert!(frame.is_ok(), "{frame:?}");
                    frames += 1;
                    frames < 5 && started.elapsed() < Duration::from_secs(2)
                },
            );
            (frames, started.elapsed())
        })
    };
    let t1 = collect(sock1);
    let t2 = collect(sock2);
    let (f1, d1) = t1.join().unwrap();
    let (f2, d2) = t2.join().unwrap();
    assert!(f1 >= 5 && d1 < Duration::from_millis(1200), "stream 1: {f1} frames in {d1:?}");
    assert!(f2 >= 5 && d2 < Duration::from_millis(1200), "stream 2: {f2} frames in {d2:?}");

    // Once both watchers close, the daemon drops back to the 2.0 s idle cadence.
    std::thread::sleep(Duration::from_millis(150));
    let after1 = card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    std::thread::sleep(Duration::from_millis(350));
    let after2 = card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    assert_eq!(
        after1.sampled_at, after2.sampled_at,
        "daemon returned to idle cadence after all watchers disconnected"
    );
}

#[test]
fn card_snapshot_and_watch_card_share_cached_samples_and_enforce_privacy() {
    use gpu_arbiter::client::{card_snapshot, CardStream};

    let h = Harness::start("card-privacy", Opts::default());
    let mut holder = Client::start(
        &h,
        Who::Host,
        &["--exclusive", "--mem", "256", "--sm", "80"],
    );
    assert!(holder.granted(T));
    let pid = holder.pid() as u32;
    wait_until("holder visible in host card snapshot", T, || {
        card_snapshot(h.sock(Who::Host), Duration::from_secs(2))
            .is_ok_and(|s| s.processes.iter().any(|p| p.pid == pid && p.computing))
    });

    let host_snap = card_snapshot(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    assert_eq!(host_snap.name, "Mock GPU");
    assert_eq!(host_snap.uuids, ["GPU-00000000-0000-0000-0000-00000000c0de"]);
    assert_eq!(host_snap.compute_process_count, 1);
    assert_eq!(host_snap.gpu_utilization, Some(100));
    assert_eq!(host_snap.memory_utilization, Some(50));
    assert_eq!(host_snap.sm_clock_mhz, Some(2_700));
    assert!(host_snap.energy_millijoules.is_some_and(|e| e > 0));
    assert!(host_snap.memory_total_bytes.is_some_and(|b| b > 0));
    assert!(host_snap.memory_used_bytes.is_some_and(|b| b >= 256 << 20));
    let proc_info = host_snap.processes.iter().find(|p| p.pid == pid).unwrap();
    assert!(proc_info.compute && proc_info.computing);
    assert_eq!(proc_info.memory_bytes, Some(256 << 20));
    assert_eq!(proc_info.sm_utilization, Some(80));
    assert_eq!(proc_info.memory_utilization, Some(40));

    // Container side sees card figures and process count, never host job PIDs.
    let cont_snap = card_snapshot(h.sock(Who::Cont), Duration::from_secs(2)).unwrap();
    assert_eq!(cont_snap.name, "Mock GPU");
    assert_eq!(cont_snap.compute_process_count, 1);
    assert!(
        !cont_snap.processes.iter().any(|p| p.pid == pid),
        "container side must not see host job PID {pid}: {:?}",
        cont_snap.processes
    );

    // WatchCard streams fresh samples from the daemon's poller.
    let mut stream = CardStream::connect(h.sock(Who::Host), Duration::from_secs(2)).unwrap();
    let s1 = stream.next_sample(None, &|| Ok(())).unwrap();
    let s2 = stream.next_sample(None, &|| Ok(())).unwrap();
    assert!(s2.sampled_at >= s1.sampled_at);
    drop(stream);
    holder.release();
}

#[test]
fn idle_only_place_dwells_revokes_on_normal_or_serve_arrival_and_runs_when_idle() {
    let h = Harness::start(
        "idle-place",
        Opts {
            switch: json!({"idle_only_dwell_secs": 0.4}),
            ..Opts::default()
        },
    );

    // Hold the GPU with a normal job first.
    let mut fg = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "60"]);
    assert!(fg.granted(T));

    // Start an idle-only place while the foreground job runs: must NOT be told early.
    let told_marker = h.dir.join("place-told");
    let script = format!("touch {}; sleep 30", told_marker.display());
    let mut place = h
        .gpu_run(Who::Host)
        .args([
            "place",
            "--exclusive",
            "--idle-only",
            "--idle-dwell-secs",
            "0.4",
            "--expected-secs",
            "60",
            "--label",
            "bg-prep",
            "--",
            "sh",
            "-c",
            &script,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Verify status shows the idle-only place as untold and renders PRIO as "idle".
    let place_id = wait_until("idle-only place queued", T, || {
        h.status(Who::Host)["jobs"]
            .as_array()
            .and_then(|jobs| {
                jobs.iter()
                    .find(|j| j["label"] == "bg-prep" && j["state"] == "queued")
                    .and_then(|j| j["id"].as_u64())
            })
            .is_some()
    });
    let _ = place_id;
    let status_json = h.status(Who::Host);
    let place_job = status_json["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["label"] == "bg-prep")
        .unwrap();
    let place_job_id = place_job["id"].as_u64().unwrap();
    assert_eq!(place_job["idle_only"], true, "{place_job}");
    assert_eq!(place_job["idle_dwell_secs"], 0.4, "{place_job}");
    assert!(place_job["preparation"]["told_at"].is_null(), "{place_job}");
    let text_status = h.run_ok(Who::Host, &["status"]);
    assert!(text_status.contains("idle"), "{text_status}");

    std::thread::sleep(Duration::from_millis(300));
    assert!(!told_marker.exists(), "idle-only place must not be told while normal job runs");

    // Release foreground job, then submit a brief normal job mid-dwell (150ms < 400ms): dwell resets.
    fg.release();
    std::thread::sleep(Duration::from_millis(150));
    assert!(!told_marker.exists(), "must not be told before dwell completes");
    let mut brief = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "60"]);
    assert!(brief.granted(T));
    brief.release();
    std::thread::sleep(Duration::from_millis(150));
    assert!(!told_marker.exists(), "dwell must reset after brief normal job");

    // Once the GPU stays continuously empty for 0.4s, the idle-only place is told.
    wait_until("idle-only place told after dwell", Duration::from_secs(5), || {
        told_marker.exists()
    });
    assert!(
        h.job(Who::Host, place_job_id)["preparation"]["told_at"].is_number(),
        "told_at must be set once told"
    );

    // A normal exclusive job arrives while the idle-only place is preparing: immediate revocation + admission!
    let mut fg2 = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "60"]);
    assert!(fg2.granted(Duration::from_secs(3)), "normal job must be admitted immediately");
    let revoked_job = h.wait_job_state(Who::Host, place_job_id, "cancelled");
    assert!(
        revoked_job["error"]
            .as_str()
            .unwrap_or("")
            .contains("idle-only place revoked:"),
        "{revoked_job}"
    );
    let _ = place.kill();
    let _ = place.wait();
    fg2.release();

    // Second check: raw preparing idle-only place gets ClientMsg::Revoked when `serve on` arrives.
    let mut raw_place = Client::start(
        &h,
        Who::Host,
        &[
            "--exclusive",
            "--idle-only",
            "--idle-dwell-secs",
            "0.25",
            "--prepares",
            "--expected-secs",
            "60",
        ],
    );
    let prep = raw_place.json(Duration::from_secs(5), "prepare").unwrap();
    assert_eq!(prep["prepare"], true, "{prep}");
    h.run_ok(Who::Host, &["serve", "on"]);
    let revoked = raw_place.json(Duration::from_secs(3), "revoked").unwrap();
    assert!(
        revoked["revoked"].as_str().unwrap_or("").contains("NInfer"),
        "{revoked}"
    );
    h.wait_word("SERVING");
    h.run_ok(Who::Host, &["serve", "off"]);
    h.wait_word("OFF");
}

#[test]
fn vram_settle_shrinks_shared_reservation_monotonically_admits_waiter_and_survives_restart() {
    use gpu_arbiter::lease::Lease;
    use gpu_arbiter::protocol::{Category, LeaseRequest, Mode, WatchdogPolicy};

    const GIB: u64 = 1 << 30;
    let mut h = Harness::start(
        "vram-settle",
        Opts {
            gpu_total_mib: Some(32768),
            ..Opts::default()
        },
    );

    let shared_req = |vram: u64, label: &str| LeaseRequest {
        category: Category::Other,
        max_runtime_secs: None,
        expected_runtime_secs: Some(60),
        shutdown_grace_secs: Some(5.0),
        mode: Mode::Shared,
        vram: Some(vram),
        label: Some(label.into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: false,
        turn_secs: None,
        resume: None,
        watchdog: WatchdogPolicy::Standard,
        share: None,
        prepares: false,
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

    // 1) Shared lease declares 24 GiB on a 32 GiB card.
    let mut holder = Lease::acquire(
        h.sock(Who::Host),
        shared_req(24 * GIB, "settle-holder"),
        |_| {},
    )
    .expect("holder granted");
    let holder_id = holder.id;
    assert_eq!(h.job(Who::Host, holder_id)["vram"], 24 * GIB);

    // Before NVML sees any allocation and with peak_bytes=None, settle fails closed (keeps 24 GiB).
    assert_eq!(holder.settle_vram(None, GIB).unwrap(), 24 * GIB);

    // A 16 GiB shared waiter cannot fit beside 24 GiB declared.
    let mut waiter = Client::start(
        &h,
        Who::Cont,
        &[
            "--shared",
            "--vram",
            &(16 * GIB).to_string(),
            "--expected-secs",
            "30",
        ],
    );
    waiter.json(T, "waiting").expect("16 GiB waiter blocked behind 24 GiB declaration");

    // Record 4 GiB mock NVML usage for this process and let the poller sample it.
    let claim = h.gpu_dir.join(std::process::id().to_string());
    std::fs::write(&claim, "mem=4096 sm=50 type=C").unwrap();
    wait_until("poller observed 4 GiB", T, || {
        h.job(Who::Host, holder_id)["gpu_processes"]
            .as_array()
            .is_some_and(|procs| procs.iter().any(|p| p["memory_mib"] == 4096))
    });

    // 2) Settle to observed 4 GiB + 1 GiB headroom = 5 GiB -> waiter (16 GiB) is immediately admitted!
    let settled = holder.settle_vram(None, GIB).unwrap();
    assert_eq!(settled, 5 * GIB);
    assert_eq!(h.job(Who::Host, holder_id)["vram"], 5 * GIB);
    assert!(waiter.granted(T), "16 GiB waiter must fit after holder settled to 5 GiB");

    // 3) Monotonicity: a larger peak_bytes never grows the settled reservation back up.
    assert_eq!(holder.settle_vram(Some(10 * GIB), GIB).unwrap(), 5 * GIB);
    assert_eq!(h.job(Who::Host, holder_id)["vram"], 5 * GIB);

    // Release the mock waiter before restart (ninfer-mock does not reattach after daemon restart).
    waiter.release();

    // 4) Smooth handover: settled_vram persists across gpu-switch restart.
    h.stop_switch();
    h.start_switch();
    wait_until("settled vram survived restart", T, || {
        h.job(Who::Host, holder_id)["vram"] == 5 * GIB
    });

    // 5) After retain_vram, settle_vram is a clean no-op returning 0.
    let _deadline = holder.retain_vram(30.0).unwrap();
    assert_eq!(holder.settle_vram(Some(4 * GIB), GIB).unwrap(), 0);

    let _ = std::fs::remove_file(&claim);
    holder.release();

    // 6) Exclusive lease: settle_vram is a clean no-op returning 0.
    let mut excl = Lease::acquire(
        h.sock(Who::Host),
        LeaseRequest {
            mode: Mode::Exclusive,
            vram: Some(0),
            ..shared_req(0, "settle-exclusive")
        },
        |_| {},
    )
    .expect("exclusive granted");
    assert_eq!(excl.settle_vram(Some(4 * GIB), GIB).unwrap(), 0);
    excl.release();
}

#[test]
fn cooperative_native_lease_yield_and_retry_keeps_same_task_id_and_ordinary_placement() {
    use gpu_arbiter::lease::Lease;
    use gpu_arbiter::protocol::{Category, LeaseRequest, Mode, WatchdogPolicy};
    use std::sync::{Arc, Mutex};

    let h = Harness::start(
        "coop-continue",
        Opts {
            switch: json!({
                "coop_min_hold_secs": 0.2,
                "coop_max_turn_secs": 5.0,
                "job_kill_grace_secs": 0.2
            }),
            ..Opts::default()
        },
    );

    let make_coop_req = |continue_job: Option<u64>| LeaseRequest {
        category: Category::Train,
        max_runtime_secs: None,
        expected_runtime_secs: Some(600),
        shutdown_grace_secs: Some(0.3),
        mode: Mode::Exclusive,
        vram: Some(0),
        label: Some("coop-train-loop".into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: true,
        turn_secs: Some(0.3),
        resume: None,
        watchdog: WatchdogPolicy::Standard,
        share: None,
        prepares: false,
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
        continue_job,
        execution_target: None,
        notify_on_complete: false,
        notify_message: None,
        work_id: None,
        resume_cmd: Vec::new(),
        cwd: None,
        self_leased: false,
    };

    // 1) Acquire cooperative exclusive lease (turn 1).
    let yield_seen = Arc::new(Mutex::new(false));
    let yield_flag = yield_seen.clone();
    let mut lease1 = Lease::acquire(h.sock(Who::Host), make_coop_req(None), move |req| {
        if !req.permanent {
            *yield_flag.lock().unwrap() = true;
        }
    })
    .expect("turn 1 granted");
    let first_id = lease1.id;
    let first_handle = lease1.handle.clone();
    assert_eq!(h.job(Who::Host, first_id)["runs"], 1);

    // 2) Queue two waiting jobs (waiter1, then waiter2 in deterministic order). Turn 1 yields to waiter1.
    let mut waiter1 = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "30"]);
    waiter1.json(T, "waiting").expect("waiter1 queued");
    let mut waiter2 = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "30"]);
    waiter2.json(T, "waiting").expect("waiter2 queued");
    wait_until("turn 1 asked to yield", T, || *yield_seen.lock().unwrap());
    lease1.release();
    h.wait_job_state(Who::Host, first_id, "yielded");
    assert!(waiter1.granted(T), "waiter1 must take GPU after yield");

    // 3) Re-enter cooperative lease in same process while waiter1 holds GPU and waiter2 waits:
    //    must keep the SAME task ID & handle, queue BEHIND waiter2 (ordinary placement), and reach runs == 2!
    let sock = h.sock(Who::Host).to_path_buf();
    let retry_thread = std::thread::spawn(move || {
        Lease::acquire(&sock, make_coop_req(None), |_| {}).expect("turn 2 granted")
    });

    // Wait until the continued job is back in queued state under the SAME ID, behind waiter2!
    wait_until("turn 2 queued under same ID", T, || {
        let j = h.job(Who::Host, first_id);
        j["state"] == "queued" && j["position"].as_u64().is_some_and(|p| p >= 2)
    });
    let queued_job = h.job(Who::Host, first_id);
    assert_eq!(queued_job["handle"], first_handle);
    assert_eq!(queued_job["runs"], 1);
    assert_eq!(
        queued_job["position"], 2,
        "continued cooperative job must queue behind waiter2 (ordinary placement): {queued_job}"
    );

    // Release waiter1 -> waiter2 MUST run next, NOT the continued cooperative job!
    waiter1.release();
    assert!(waiter2.granted(T), "waiter2 must run before continued cooperative turn 2");
    waiter2.release();

    let mut lease2 = retry_thread.join().expect("turn 2 thread");
    assert_eq!(lease2.id, first_id, "turn 2 must keep the same job ID");
    assert_eq!(lease2.handle, first_handle, "turn 2 must keep the same handle");
    assert_eq!(h.job(Who::Host, first_id)["runs"], 2, "turn 2 must increment runs to 2");

    // 4) Explicitly passing continue_job for a currently running job must fail cleanly.
    let err = Lease::acquire(h.sock(Who::Host), make_coop_req(Some(first_id)), |_| {});
    assert!(err.is_err(), "continue_job on a running job must be rejected");

    lease2.release();
    h.wait_job_state(Who::Host, first_id, "done");
    assert_eq!(h.job(Who::Host, first_id)["runs"], 2);
}

#[test]
fn cooperative_multi_turn_max_runtime_resets_per_turn() {
    use gpu_arbiter::lease::Lease;
    use gpu_arbiter::protocol::{Category, LeaseRequest, Mode, WatchdogPolicy};
    use std::sync::{Arc, Mutex};

    let h = Harness::start(
        "coop-max-rt",
        Opts {
            switch: json!({
                "coop_min_hold_secs": 0.2,
                "coop_max_turn_secs": 5.0,
                "job_kill_grace_secs": 0.2
            }),
            ..Opts::default()
        },
    );

    let make_req = |turn_secs: f64| LeaseRequest {
        category: Category::Train,
        max_runtime_secs: Some(2),
        expected_runtime_secs: Some(2),
        shutdown_grace_secs: Some(0.5),
        mode: Mode::Exclusive,
        vram: Some(0),
        label: Some("coop-max-rt-train".into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: true,
        turn_secs: Some(turn_secs),
        resume: None,
        watchdog: WatchdogPolicy::Standard,
        share: None,
        prepares: false,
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

    // Turn 1: run ~1.2s (< 2s max_runtime_secs) while holding GPU VRAM + SM compute,
    // then yield cleanly to a waiter.
    let claim = h.gpu_dir.join(std::process::id().to_string());
    let yield_seen = Arc::new(Mutex::new(false));
    let yield_flag = yield_seen.clone();
    let permanent_seen = Arc::new(Mutex::new(false));
    let perm_flag = permanent_seen.clone();
    let mut lease1 = Lease::acquire(h.sock(Who::Host), make_req(1.1), move |req| {
        if req.permanent {
            *perm_flag.lock().unwrap() = true;
        } else {
            *yield_flag.lock().unwrap() = true;
        }
    })
    .expect("turn 1 granted");
    std::fs::write(&claim, "mem=1024 sm=80 type=C").unwrap();
    let job_id = lease1.id;

    let mut waiter = Client::start(&h, Who::Host, &["--exclusive", "--expected-secs", "10"]);
    waiter.json(T, "waiting").expect("waiter queued");
    wait_until("turn 1 asked to yield", T, || *yield_seen.lock().unwrap());
    assert!(!*permanent_seen.lock().unwrap(), "turn 1 must not hit max_runtime_secs");
    let _ = std::fs::remove_file(&claim);
    lease1.release();
    h.wait_job_state(Who::Host, job_id, "yielded");
    assert!(waiter.granted(T));
    waiter.release();

    // Turn 2: continues the SAME job ID (`runs == 2`) with `max_runtime_secs = Some(2)`.
    // Hold for 1.2s so cumulative gpu_seconds (~2.4s) exceeds 2s while Turn 2 stays below 2s:
    // daemon must NOT trigger "GPU runtime limit exceeded: 2 seconds".
    let perm2 = Arc::new(Mutex::new(false));
    let perm2_flag = perm2.clone();
    let mut lease2 = Lease::acquire(h.sock(Who::Host), make_req(3.0), move |req| {
        if req.permanent {
            *perm2_flag.lock().unwrap() = true;
        }
    })
    .expect("turn 2 granted");
    std::fs::write(&claim, "mem=1024 sm=80 type=C").unwrap();
    assert_eq!(lease2.id, job_id);
    assert_eq!(h.job(Who::Host, job_id)["runs"], 2);
    std::thread::sleep(Duration::from_millis(1200));
    assert!(
        !*perm2.lock().unwrap(),
        "turn 2 must not be killed by cumulative Turn 1 + Turn 2 gpu_seconds"
    );
    let _ = std::fs::remove_file(&claim);
    lease2.release();
    h.wait_job_state(Who::Host, job_id, "done");
    let finished = h.job(Who::Host, job_id);
    assert_eq!(finished["runs"], 2);
    assert!(
        finished["timing"]["gpu_seconds"].as_f64().unwrap_or(0.0) >= 2.0,
        "cumulative timing should exceed single-turn limit while finishing cleanly: {finished}"
    );
}
