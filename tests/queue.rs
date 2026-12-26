//! The joint queue: ownership, line order, priorities, privacy, policing.

mod common;

use std::time::{Duration, Instant};

use common::*;
use serde_json::{json, Value};

fn order(h: &Harness) -> Vec<String> {
    std::fs::read_to_string(h.dir.join("order"))
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn mark(label: &str, then: &str) -> Vec<String> {
    vec![
        "sh".into(),
        "-c".into(),
        format!("echo {label} >> order; {then}"),
    ]
}

fn submit_cmd(h: &Harness, who: Who, spec: &[&str], cmd: &[String]) -> u64 {
    let refs: Vec<&str> = cmd.iter().map(String::as_str).collect();
    h.submit(who, spec, &refs)
}

/// An exclusive job that computes until cancelled, holding the line still.
fn blocker(h: &Harness, who: Who) -> u64 {
    let cmd = h.hold("--sm 50");
    let id = h.submit(who, EXCL, &["sh", "-c", &format!("exec {cmd}")]);
    h.wait_job_state(who, id, "running");
    id
}

fn line_kinds(s: &Value) -> Vec<String> {
    s["line"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            format!(
                "{}:{}",
                e["kind"].as_str().unwrap(),
                e["job"].as_str().unwrap_or("-")
            )
        })
        .collect()
}

#[test]
fn off_by_default_and_jobs_run_without_switch() {
    let h = Harness::start("off", Opts::default());
    h.wait_word("OFF");
    let id = h.submit(Who::Host, EXCL, &["true"]);
    assert_eq!(h.wait_job(Who::Host, id), 0);
    let out = h.run_ok(Who::Host, &["switch-gpu"]);
    assert!(out.contains("no switch needed"), "{out}");
    assert!(h.starts().is_empty());
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    assert_eq!(h.starts().len(), 1);
}

#[test]
fn submit_requires_a_mode() {
    let h = Harness::start("mode", Opts::default());
    for (args, needle) in [
        (vec!["submit", "--", "true"], "names its mode"),
        (vec!["submit", "--shared", "--", "true"], "--vram SIZE"),
        (
            vec!["submit", "--shared", "--vram", "12X", "--", "true"],
            "not a VRAM size",
        ),
        (
            vec!["submit", "--exclusive", "--priority", "128", "--", "true"],
            "priority",
        ),
        (
            vec!["submit", "--exclusive", "--priority", "-129", "--", "true"],
            "priority",
        ),
        (
            vec!["submit", "--exclusive", "--category", "nap", "--", "true"],
            "unknown category",
        ),
    ] {
        let out = h.run(Who::Host, &args);
        assert!(!out.status.success(), "{args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(needle), "{args:?}: {err}");
    }
}

#[test]
fn jobs_wait_behind_ninfer_until_switch_then_ninfer_returns() {
    let h = Harness::start("switch", Opts::default());
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    let out = h.run(Who::Host, &["switch-gpu"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("nothing queued"));

    let a = submit_cmd(&h, Who::Host, EXCL, &mark("A", "true"));
    let b = submit_cmd(
        &h,
        Who::Cont,
        &["--shared", "--vram", "1G"],
        &mark("B", "true"),
    );
    let s = h.status(Who::Host);
    assert!(
        s["summary"]
            .as_str()
            .unwrap()
            .contains("NOT running until 'gpu-run switch-gpu'"),
        "{s:#}"
    );
    assert_eq!(s["own"]["waiting"], 1);
    assert_eq!(s["others"]["waiting"], 1);
    assert!(s["jobs"][0]["behind_ninfer"].as_bool().unwrap());
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        order(&h).is_empty(),
        "nothing runs while NInfer owns the GPU"
    );
    let text = h.run_ok(Who::Host, &["status"]);
    assert!(text.contains("waiting"), "{text}");

    h.run_ok(Who::Cont, &["switch-gpu"]);
    assert_eq!(h.wait_job(Who::Host, a), 0);
    assert_eq!(h.wait_job(Who::Cont, b), 0);
    assert_eq!(order(&h), ["A", "B"], "arrival order across sides");
    h.wait_word("SERVING");
    assert_eq!(h.starts().len(), 2);
}

#[test]
fn caller_env_cwd_umask_and_private_lock() {
    let h = Harness::start("env", Opts::default());
    let work = h.dir.join("work dir");
    std::fs::create_dir_all(&work).unwrap();
    let id = h.submit_with(
        Who::Cont,
        &["--shared", "--vram", "1536M"],
        &[
            "sh",
            "-c",
            "env > env.txt; pwd > pwd.txt; umask > umask.txt",
        ],
        |c| {
            c.current_dir(&work).env("GA_TEST_MARKER", "xyz 123");
            with_umask(c, 0o027);
        },
    );
    assert_eq!(h.wait_job(Who::Cont, id), 0);
    let env = std::fs::read_to_string(work.join("env.txt")).unwrap();
    let get = |k: &str| {
        env.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .unwrap_or_else(|| panic!("{k} missing: {env}"))
            .to_string()
    };
    assert_eq!(get("GA_TEST_MARKER"), "xyz 123");
    let state = h.dir.join("state-cont");
    let lock = state.join(format!("gpu-run/{id}/ml-gpu.lock"));
    assert_eq!(get("ML_GPU_LOCK"), lock.display().to_string());
    assert_eq!(get("ML_GPU_LEASE_MODE"), "shared");
    assert_eq!(get("ML_GPU_VRAM"), (1536u64 << 20).to_string());
    assert!(!env.contains("GPU_RUN_SPEC"));
    assert!(
        !lock.parent().unwrap().exists(),
        "private lock dir removed after the job"
    );
    let pwd = std::fs::read_to_string(work.join("pwd.txt")).unwrap();
    assert_eq!(
        pwd.trim(),
        work.canonicalize().unwrap().display().to_string()
    );
    assert_eq!(
        std::fs::read_to_string(work.join("umask.txt"))
            .unwrap()
            .trim(),
        "0027"
    );
    let j = h.job(Who::Cont, id);
    assert_eq!(
        j["log"],
        state
            .join(format!("gpu-run/{id}.log"))
            .display()
            .to_string()
    );
    assert_eq!(j["category"], "other");
}

#[test]
fn shared_jobs_share_and_exclusive_waits() {
    let h = Harness::start("shared", Opts::default());
    let hold = h.hold("--ms 1500 --mem 100 --sm 50");
    let a = h.submit(
        Who::Host,
        &["--shared", "--vram", "1G"],
        &["sh", "-c", &hold],
    );
    let b = h.submit(
        Who::Cont,
        &["--shared", "--vram", "1G"],
        &["sh", "-c", &hold],
    );
    h.wait_job_state(Who::Host, a, "running");
    h.wait_job_state(Who::Cont, b, "running");
    let e = submit_cmd(&h, Who::Host, EXCL, &mark("E", "true"));
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        h.job(Who::Host, e)["state"],
        "queued",
        "exclusive waits for the shared holders"
    );
    assert_eq!(h.job(Who::Host, a)["state"], "running");
    assert_eq!(h.wait_job(Who::Host, e), 0);
    assert_eq!(h.job(Who::Host, a)["state"], "done");
    assert_eq!(h.job(Who::Cont, b)["state"], "done");
}

#[test]
fn both_command_modes_register_their_expected_gpu_duration() {
    let h = Harness::start("command-estimates", Opts::default());
    for mode in [vec!["--exclusive"], vec!["--shared", "--vram", "1G"]] {
        let mut spec = mode;
        spec.extend(["--expected-secs", "12"]);
        let command = h.hold("--ms 150 --mem 100 --sm 50");
        let id = h.submit(Who::Host, &spec, &["sh", "-c", &command]);
        assert_eq!(h.job(Who::Host, id)["expected_runtime_secs"], 12);
        assert_eq!(h.wait_job(Who::Host, id), 0);
    }
}

#[test]
fn cli_estimate_warning_is_on_stderr_and_explicit_unknown_suppresses_it() {
    let h = Harness::start("cli-estimate-warning", Opts::default());
    for mode in [vec!["--exclusive"], vec!["--shared", "--vram", "1G"]] {
        for estimate in [None, Some("-1"), Some("60")] {
            let mut args = vec!["submit"];
            args.extend(mode.clone());
            if let Some(value) = estimate {
                args.extend(["--expected-secs", value]);
            }
            args.extend([
                "--", MOCK, "gpu-hold", "--mem", "1", "--sm", "50", "--ms", "100",
            ]);
            let result = h.run(Who::Host, &args);
            assert!(result.status.success(), "{:?}", result);
            let stdout = String::from_utf8(result.stdout).unwrap();
            let stderr = String::from_utf8(result.stderr).unwrap();
            let id: u64 = stdout
                .trim()
                .parse()
                .expect("stdout remains only the job id");
            assert_eq!(
                stderr.contains("warning: GPU duration estimate omitted"),
                estimate.is_none(),
                "{stderr}"
            );
            assert_eq!(h.wait_job(Who::Host, id), 0);
        }
    }
}

#[test]
fn room_rule_counts_max_of_declared_and_actual() {
    let h = Harness::start(
        "room",
        Opts {
            gpu_total_mib: Some(10000),
            ..Opts::default()
        },
    );
    // Declared 6000, using 2000: occupies 6000; 4000 left.
    let hold = h.hold("--mem 2000 --sm 50");
    let a = h.submit(
        Who::Host,
        &["--shared", "--vram", "6000M"],
        &["sh", "-c", &format!("exec {hold}")],
    );
    h.wait_job_state(Who::Host, a, "running");
    let fits = h.submit(Who::Cont, &["--shared", "--vram", "4000M"], &["true"]);
    assert_eq!(h.wait_job(Who::Cont, fits), 0, "4000M fits beside it");
    let big = h.submit(Who::Cont, &["--shared", "--vram", "4001M"], &["true"]);
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(h.job(Who::Cont, big)["state"], "queued", "4001M does not");
    h.run_ok(Who::Host, &["cancel", &a.to_string()]);
    assert_eq!(
        h.wait_job(Who::Cont, big),
        0,
        "admitted once the card is free"
    );
}

#[test]
fn line_positions_and_fifo_across_sides() {
    let h = Harness::start("fifo", Opts::default());
    let blk = blocker(&h, Who::Host);
    let n1 = submit_cmd(&h, Who::Cont, EXCL, &mark("n1", "true"));
    let s2 = submit_cmd(
        &h,
        Who::Host,
        &["--shared", "--vram", "1G"],
        &mark("s2", "true"),
    );
    let n2 = submit_cmd(&h, Who::Cont, EXCL, &mark("n2", "true"));
    let host = h.status(Who::Host);
    assert_eq!(line_kinds(&host), ["other:n1", "own:2", "other:n2"]);
    assert_eq!(host["jobs"][1]["position"], 2);
    assert_eq!(host["other_jobs"][0]["position"], 1);
    let cont = h.status(Who::Cont);
    let s = host_prefix();
    assert_eq!(
        line_kinds(&cont),
        ["own:1", &format!("other:{s}2"), "own:2"]
    );
    h.run_ok(Who::Host, &["cancel", &blk.to_string()]);
    for (who, id) in [(Who::Cont, n1), (Who::Host, s2), (Who::Cont, n2)] {
        assert_eq!(h.wait_job(who, id), 0);
    }
    assert_eq!(order(&h), ["n1", "s2", "n2"]);
}

#[test]
fn priority_passes_lower_within_its_budget() {
    let h = Harness::start("prio", Opts::default());
    let blk = blocker(&h, Who::Host);
    let a = submit_cmd(&h, Who::Cont, EXCL, &mark("a0", "true"));
    let b = submit_cmd(&h, Who::Host, EXCL, &mark("b0", "true"));
    let c = submit_cmd(&h, Who::Cont, EXCL, &mark("c0", "true"));
    let d = submit_cmd(
        &h,
        Who::Host,
        &["--exclusive", "--priority", "1"],
        &mark("d1", "true"),
    );
    let p = submit_cmd(
        &h,
        Who::Cont,
        &["--exclusive", "--priority", "2"],
        &mark("p2", "true"),
    );
    let hp = host_prefix();
    // d1 passed c0 (its one level-0 pass). p2 passes c0 and b0 (two level-0
    // passes) and d1 (one level-1 pass); never the first ticket, a0.
    let s = h.status(Who::Cont);
    assert_eq!(
        line_kinds(&s),
        [
            "own:1",
            "own:3",
            &format!("other:{hp}2"),
            &format!("other:{hp}3"),
            "own:2"
        ]
    );
    assert_eq!(s["line"][1]["priority"], 2);
    let host = h.status(Who::Host);
    let other: Vec<&Value> = host["other_jobs"].as_array().unwrap().iter().collect();
    assert!(other
        .iter()
        .any(|j| j["handle"] == "n3" && j["priority"] == 2));
    h.run_ok(Who::Host, &["cancel", &blk.to_string()]);
    for (who, id) in [
        (Who::Cont, a),
        (Who::Cont, p),
        (Who::Host, b),
        (Who::Host, d),
        (Who::Cont, c),
    ] {
        assert_eq!(h.wait_job(who, id), 0);
    }
    assert_eq!(order(&h), ["a0", "p2", "b0", "d1", "c0"]);
}

#[test]
fn edit_priority_preserves_identity_and_uses_original_arrival_order() {
    let h = Harness::start("edit-priority", Opts::default());
    let blk = blocker(&h, Who::Host);
    let a = submit_cmd(&h, Who::Host, EXCL, &mark("a", "true"));
    let b = submit_cmd(&h, Who::Host, EXCL, &mark("b", "true"));
    let c = submit_cmd(&h, Who::Host, EXCL, &mark("c", "true"));
    let before = h.job(Who::Host, b);
    let handle = before["handle"].as_str().unwrap();
    let change = |target: &str, value: &str| {
        h.run_ok(Who::Host, &["priority", target, value]);
    };
    change(&c.to_string(), "1");
    assert_eq!(h.job(Who::Host, c)["position"], 2);
    change(&c.to_string(), "1");
    assert_eq!(h.job(Who::Host, c)["position"], 2);
    // A(0), B(0), C(+1) is A C B. Had B entered at +1, both B and C
    // would have passed A. Re-submitting B at the tail would give A C B.
    change(handle, "1");
    assert_eq!(line_kinds(&h.status(Who::Host)), [
        format!("own:{b}"), format!("own:{c}"), format!("own:{a}"),
    ]);
    change(handle, "0");
    assert_eq!(line_kinds(&h.status(Who::Host)), [
        format!("own:{a}"), format!("own:{c}"), format!("own:{b}"),
    ]);
    change(&c.to_string(), "max2");
    assert_eq!(h.job(Who::Host, c)["position"], 1);
    change(handle, "max3");
    assert_eq!(h.job(Who::Host, b)["position"], 1);
    assert!(!h.run(Who::Cont, &["priority", handle, "max9"]).status.success());
    assert!(!h.run(Who::Host, &["priority", handle, "128"]).status.success());
    assert!(!h.run(Who::Host, &["priority", handle, "-129"]).status.success());
    assert!(!h.run(Who::Host, &["priority", &blk.to_string(), "2"]).status.success());
    assert_eq!(h.job(Who::Host, b)["max_priority"], 3);
    change(handle, "127");
    assert_eq!(h.job(Who::Host, b)["priority"], 127);
    assert!(h.job(Who::Host, b)["max_priority"].is_null());
    change(handle, "-128");
    assert_eq!(h.job(Who::Host, b)["priority"], -128);
    change(handle, "-1");
    let after = h.job(Who::Host, b);
    assert_eq!(after["priority"], -1);
    assert!(after["max_priority"].is_null());
    assert_eq!(after["position"], 3);
    assert_eq!(before["runner_pid"], after["runner_pid"]);
    assert_eq!(before["submitted_at"], after["submitted_at"]);
    h.run_ok(Who::Host, &["cancel", &blk.to_string()]);
    for id in [c, a, b] {
        assert_eq!(h.wait_job(Who::Host, id), 0);
    }
    assert_eq!(order(&h), ["c", "a", "b"]);
    assert!(!h.run(Who::Host, &["priority", handle, "1"]).status.success());
}

#[test]
fn cancel_queued_and_running() {
    let h = Harness::start("cancel", Opts::default());
    let a = h.submit(Who::Host, EXCL, &["sleep", "30"]);
    let b = h.submit(Who::Host, EXCL, &["sleep", "30"]);
    h.wait_job_state(Who::Host, a, "running");
    let runner = h.job(Who::Host, b)["runner_pid"].as_i64().unwrap() as i32;
    h.run_ok(Who::Host, &["cancel", &b.to_string()]);
    assert_eq!(h.job(Who::Host, b)["state"], "cancelled");
    wait_until("queued runner exits", Duration::from_secs(5), || {
        !alive(runner)
    });
    wait_until("job pid", Duration::from_secs(5), || {
        !h.job(Who::Host, a)["pid"].is_null()
    });
    let pid = h.job(Who::Host, a)["pid"].as_i64().unwrap() as i32;
    h.run_ok(Who::Host, &["cancel", &a.to_string()]);
    assert_eq!(h.wait_job(Who::Host, a), 128 + libc::SIGTERM);
    assert_eq!(h.job(Who::Host, a)["state"], "cancelled");
    wait_until("job killed", Duration::from_secs(5), || !alive(pid));
    let out = h.run(Who::Cont, &["cancel", &a.to_string()]);
    assert!(
        !out.status.success(),
        "ids are per side: the container has no job {a}"
    );
}

#[test]
fn host_kills_container_job_by_handle() {
    let h = Harness::start(
        "kill",
        Opts {
            switch: json!({"sigint_to_sigterm_secs": 0.3, "sigterm_to_sigkill_secs": 0.3}),
            ..Opts::default()
        },
    );
    let hold = h.hold("--sm 50 --ignore-int --ignore-term");
    let n = h.submit(Who::Cont, EXCL, &["sh", "-c", &format!("exec {hold}")]);
    h.wait_job_state(Who::Cont, n, "running");
    // Its handlers are installed once it shows on the card.
    wait_until("job on the card", Duration::from_secs(5), || {
        !h.gpu_pids().is_empty()
    });
    let out = h.run(Who::Cont, &["kill", &format!("{}1", host_prefix())]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("only the host side"));
    let out = h.run_ok(Who::Host, &["kill", &format!("n{n}")]);
    assert!(out.contains("SIGINT"), "{out}");
    assert_eq!(h.wait_job(Who::Cont, n), 128 + libc::SIGKILL);
    let j = h.job(Who::Cont, n);
    assert_eq!(j["state"], "killed");
    let user = gpu_arbiter::procs::username(unsafe { libc::getuid() }).unwrap();
    assert_eq!(j["error"], format!("killed by {user}"));
    let host = h.run_ok(Who::Host, &["status", "--json"]);
    assert!(
        !host.contains("killed by"),
        "kill reasons stay with the owner"
    );
}

#[test]
fn runner_death_frees_the_slot() {
    let h = Harness::start("runner-death", Opts::default());
    let blk = blocker(&h, Who::Host);
    let q = h.submit(Who::Cont, EXCL, &["sleep", "30"]);
    h.runner(Who::Cont, q).signal(libc::SIGKILL);
    let j = h.wait_job_state(Who::Cont, q, "failed");
    assert!(j["error"]
        .as_str()
        .unwrap()
        .contains("before the job started"));
    assert!(
        h.status(Who::Cont)["line"].as_array().unwrap().is_empty(),
        "its ticket left the line"
    );
    wait_until("blocker on the card", Duration::from_secs(5), || {
        !h.gpu_pids().is_empty()
    });
    h.runner(Who::Host, blk).signal(libc::SIGKILL);
    let j = h.wait_job_state(Who::Host, blk, "killed");
    assert!(j["error"]
        .as_str()
        .unwrap()
        .contains("VRAM remained allocated"));
    let next = h.submit(Who::Cont, EXCL, &["true"]);
    // A lost runner cannot leave GPU work behind after its grant is released.
    assert!(h.gpu_pids().is_empty());
    assert_eq!(h.wait_job(Who::Cont, next), 0);
}

#[test]
fn wait_exit_code_and_logs() {
    let h = Harness::start("logs", Opts::default());
    let a = h.submit(
        Who::Host,
        EXCL,
        &["sh", "-c", "echo out; echo err >&2; exit 7"],
    );
    assert_eq!(h.wait_job(Who::Host, a), 7);
    let j = h.job(Who::Host, a);
    assert_eq!(j["state"], "failed");
    let log = h.run_ok(Who::Host, &["logs", &a.to_string()]);
    assert!(log.contains("out\n") && log.contains("err\n"), "{log:?}");
    let b = h.submit(
        Who::Host,
        EXCL,
        &[
            "sh",
            "-c",
            &format!("echo one; {}; echo two", h.hold("--ms 1100 --sm 50")),
        ],
    );
    h.wait_job_state(Who::Host, b, "running");
    assert_eq!(
        h.run_ok(Who::Host, &["logs", &b.to_string(), "-f"]),
        "one\ntwo\n"
    );
    assert!(!h.run(Who::Cont, &["logs", &a.to_string()]).status.success());
}

const SECRET: &str = "SECRET-MARKER";

#[test]
fn other_side_sees_only_the_allowed_fields() {
    let h = Harness::start("privacy", Opts::default());
    let work = h.dir.join(format!("{SECRET}-cwd"));
    std::fs::create_dir_all(&work).unwrap();
    let hold = h.hold("--sm 50");
    let run = h.submit_with(
        Who::Host,
        &[
            "--shared",
            "--vram",
            "2G",
            "--category",
            "train",
            "--cooperative",
            "--priority",
            "3",
        ],
        &["sh", "-c", &format!("exec {hold} # {SECRET}")],
        |c| {
            c.current_dir(&work).env("SECRET_ENV", SECRET);
        },
    );
    h.wait_job_state(Who::Host, run, "running");
    let blk = h.submit(Who::Host, EXCL, &["true", SECRET]);
    let cont = h.run_ok(Who::Cont, &["status", "--json"]);
    assert!(!cont.contains(SECRET), "{cont}");
    assert!(!cont.contains("train"), "categories are private: {cont}");
    assert!(
        !cont.contains("state-host"),
        "log paths are private: {cont}"
    );
    let s: Value = serde_json::from_str(&cont).unwrap();
    assert!(s["jobs"].as_array().unwrap().is_empty());
    for j in s["other_jobs"].as_array().unwrap() {
        let mut keys: Vec<&String> = j.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "cooperative",
                "handle",
                "mode",
                "position",
                "priority",
                "state",
                "vram"
            ]
        );
    }
    let first = &s["other_jobs"][0];
    assert_eq!(first["handle"], format!("{}{run}", host_prefix()));
    assert_eq!(first["mode"], "shared");
    assert_eq!(first["vram"], 2u64 << 30);
    assert_eq!(first["cooperative"], true);
    assert_eq!(first["priority"], 3);
    assert_eq!(s["others"]["running"], 1);
    assert_eq!(s["others"]["queued"], 1);
    let text = h.run_ok(Who::Cont, &["status"]);
    assert!(!text.contains(SECRET), "{text}");
    // The owner sees everything.
    let own = h.run_ok(Who::Host, &["status", "--json"]);
    assert!(own.contains(SECRET) && own.contains("train"));
    // Serve output names phases and profiles only.
    for out in [
        h.run_ok(Who::Cont, &["serve", "status"]),
        h.run_ok(Who::Cont, &["serve", "on"]),
        h.run_ok(Who::Host, &["serve", "status"]),
        h.run_ok(Who::Host, &["serve", "off"]),
    ] {
        assert!(!out.contains(SECRET), "{out}");
        assert!(
            !out.replace("dflash2", "")
                .chars()
                .any(|c| c.is_ascii_digit()),
            "{out}"
        );
    }
    let _ = blk;
}

fn policing() -> Opts {
    Opts {
        switch: json!({
            "startup_idle_secs": 0.5,
            "idle_secs": 0.5,
            "sigint_to_sigterm_secs": 0.3,
            "sigterm_to_sigkill_secs": 0.3
        }),
        ..Opts::default()
    }
}

fn rules(j: &Value) -> Vec<Value> {
    j["violations"]
        .as_array()
        .map(|all| all.iter().map(|v| v["rule"].clone()).collect())
        .unwrap_or_default()
}

#[test]
fn startup_rule_tells_a_job_that_never_allocates_and_lets_it_finish() {
    let h = Harness::start("startup", policing());
    let hold = h.hold("--ms 1500 --mem 0 --sm 0");
    // Output after the warning must not overwrite it in the log.
    let late_output = "head -c 4096 /dev/zero | tr '\\0' x";
    let id = h.submit(Who::Cont, EXCL, &["sh", "-c", &format!("{hold}; {late_output}")]);
    let waited = h.run(Who::Cont, &["wait", &id.to_string()]);
    assert_eq!(waited.status.code(), Some(0));
    let told = "GPU USAGE CONTRACT VIOLATED by ";
    assert!(String::from_utf8_lossy(&waited.stderr).contains(told), "{waited:?}");
    let j = h.job(Who::Cont, id);
    assert_eq!(j["state"], "done");
    assert!(j["terminal_status"].is_null(), "{j:#}");
    assert_eq!(rules(&j), [json!("no_vram")]);
    assert_eq!(
        j["violations"][0]["text"],
        "no GPU VRAM allocation within 0.5 s of the grant"
    );
    let log = std::fs::read_to_string(j["log"].as_str().unwrap()).unwrap();
    assert!(log.contains(told) && log.contains(&"x".repeat(4096)), "{log}");
    assert!(h.run_ok(Who::Cont, &["status", &id.to_string()]).contains(told));
    // A different shared job's compute does not satisfy this job's deadline.
    let busy = h.hold("--ms 1500 --sm 50");
    let idle = h.hold("--ms 1500 --mem 0 --sm 0");
    let a = h.submit(
        Who::Host,
        &["--shared", "--vram", "1G"],
        &["sh", "-c", &busy],
    );
    let b = h.submit(
        Who::Host,
        &["--shared", "--vram", "1G"],
        &["sh", "-c", &idle],
    );
    assert_eq!(h.wait_job(Who::Host, b), 0);
    assert_eq!(h.wait_job(Who::Host, a), 0);
    assert_eq!(rules(&h.job(Who::Host, b)), [json!("no_vram")]);
    assert!(rules(&h.job(Who::Host, a)).is_empty());
}

#[test]
fn a_broken_rule_stays_broken_when_compute_resumes() {
    let h = Harness::start("idle", policing());
    // Allocates at once but computes only when the test tells it to, after the first-compute deadline.
    let late = h.hold("--ms 9000 --sm 0");
    let id = h.submit(Who::Host, EXCL, &["sh", "-c", &format!("exec {late}")]);
    let deadline = Instant::now() + Duration::from_secs(10);
    let j = loop {
        let j = h.job(Who::Host, id);
        if !rules(&j).is_empty() {
            break j;
        }
        assert!(Instant::now() < deadline, "no violation: {j:#}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(j["state"], "running");
    assert_eq!(rules(&j), [json!("no_initial_compute")]);
    let pid = j["pid"].as_u64().unwrap();
    std::fs::write(h.gpu_dir.join(pid.to_string()), "mem=1 sm=50 type=C").unwrap();
    assert_eq!(h.wait_job(Who::Host, id), 0);
    let j = h.job(Who::Host, id);
    assert_eq!(j["state"], "done");
    assert_eq!(
        rules(&j),
        [json!("no_initial_compute")],
        "resuming compute must not erase a broken rule"
    );
}

#[test]
fn the_duty_rule_judges_the_whole_grant_when_it_ends() {
    let h = Harness::start("duty", policing());
    // Computes long enough that a sample sees it before the first-compute deadline, then dozes.
    let dozes = h.hold("--ms 12000 --sm 50 --sm-ms 2000");
    let id = h.submit(Who::Host, EXCL, &["sh", "-c", &format!("exec {dozes}")]);
    let waited = h.run(Who::Host, &["wait", &id.to_string()]);
    assert_eq!(waited.status.code(), Some(0));
    let told = "GPU USAGE CONTRACT VIOLATED by ";
    assert!(
        String::from_utf8_lossy(&waited.stderr).contains(told),
        "{waited:?}"
    );
    let j = h.job(Who::Host, id);
    assert_eq!(j["state"], "done");
    assert_eq!(rules(&j), [json!("low_compute_duty")]);
    // Judged once the grant's run ended, never on the first seconds measured after the warm-up.
    let judged = j["violations"][0]["at"].as_f64().unwrap() - j["started_at"].as_f64().unwrap();
    assert!(judged >= 12.0, "{j:#}");
    // The runner, whose run already ended, still hears of it and notes it in the job's log.
    let log = j["log"].as_str().unwrap().to_string();
    wait_until(
        "the runner's warning in the log",
        Duration::from_secs(5),
        || std::fs::read_to_string(&log).is_ok_and(|text| text.contains(told)),
    );
}

#[test]
fn an_order_to_end_the_grant_ends_the_span_the_duty_rule_judges() {
    let h = Harness::start(
        "duty-kill",
        Opts {
            switch: json!({
                "startup_idle_secs": 0.5,
                "idle_secs": 0.5,
                "sigint_to_sigterm_secs": 6.0,
                "sigterm_to_sigkill_secs": 0.3
            }),
            ..Opts::default()
        },
    );
    // Dozes after two seconds and computes again once told to stop: what follows the order is its
    // shutdown, not its work.
    let hold = h.hold("--ms 30000 --sm 50 --sm-ms 2000 --busy-on-int");
    let n = h.submit(Who::Cont, EXCL, &["sh", "-c", &format!("exec {hold}")]);
    let j = h.wait_job_state(Who::Cont, n, "running");
    let order_at = j["started_at"].as_f64().unwrap() + 8.5;
    std::thread::sleep(Duration::from_secs_f64((order_at - now()).max(0.0)));
    let ordered = h.run_ok(Who::Host, &["kill", &format!("n{n}")]);
    assert!(ordered.contains("SIGINT"), "{ordered}");
    h.wait_job(Who::Cont, n);
    let j = h.job(Who::Cont, n);
    assert_eq!(j["state"], "killed");
    assert_eq!(rules(&j), [json!("low_compute_duty")]);
}

#[test]
fn a_run_time_limit_ends_the_span_the_duty_rule_judges() {
    let h = Harness::start("duty-timeout", policing());
    // Dozes after two seconds and ignores the runner's SIGTERM at its limit: computing again afterwards is its
    // teardown, not its work.
    let hold = h.hold("--ms 14000 --sm 50 --sm-ms 2000 --ignore-term");
    let id = h.submit(
        Who::Host,
        &["--exclusive", "--timeout", "9"],
        &["sh", "-c", &format!("exec {hold}")],
    );
    let j = h.wait_job_state(Who::Host, id, "running");
    let log = j["log"].as_str().unwrap().to_string();
    wait_until("the run-time limit", Duration::from_secs(15), || {
        std::fs::read_to_string(&log)
            .is_ok_and(|text| text.contains("run-time limit of 9s reached"))
    });
    let pid = h.job(Who::Host, id)["pid"].as_u64().unwrap();
    std::fs::write(h.gpu_dir.join(pid.to_string()), "mem=1 sm=50 type=C").unwrap();
    h.wait_job(Who::Host, id);
    let j = h.job(Who::Host, id);
    assert_eq!(rules(&j), [json!("low_compute_duty")]);
    assert_eq!(j["state"], "failed");
    assert_eq!(j["error"], "run-time limit of 9s reached");
}

#[test]
fn a_run_time_limit_reached_while_gpu_switch_is_down_reaches_it_once_it_is_back() {
    let mut h = Harness::start("timeout-restart", policing());
    // Survives the runner's SIGTERM and exits 0 by itself: only the runner's report makes the run a failure.
    let hold = h.hold("--ms 14000 --sm 50 --ignore-term");
    let id = h.submit(
        Who::Host,
        &["--exclusive", "--timeout", "9"],
        &["sh", "-c", &format!("exec {hold}")],
    );
    let j = h.wait_job_state(Who::Host, id, "running");
    let log = j["log"].as_str().unwrap().to_string();
    let down_at = j["started_at"].as_f64().unwrap() + 7.0;
    std::thread::sleep(Duration::from_secs_f64((down_at - now()).max(0.0)));
    h.stop_switch();
    wait_until("the run-time limit", Duration::from_secs(15), || {
        std::fs::read_to_string(&log)
            .is_ok_and(|text| text.contains("run-time limit of 9s reached"))
    });
    h.start_switch();
    h.wait_job(Who::Host, id);
    let j = h.job(Who::Host, id);
    assert_eq!(j["state"], "failed");
    assert_eq!(j["error"], "run-time limit of 9s reached");
}

#[test]
fn yielded_turn_cannot_cut_between_older_waiters() {
    let h = Harness::start("yield-order", Opts::default());
    let command = mark("turn", "if test ! -f yielded; then touch yielded; while test ! -f release; do sleep .02; done; exit 76; fi");
    let turn = submit_cmd(&h, Who::Host, &["--exclusive", "--cooperative"], &command);
    h.wait_job_state(Who::Host, turn, "running");
    let first = submit_cmd(&h, Who::Host, EXCL, &mark("first", "true"));
    let second = submit_cmd(&h, Who::Host, EXCL, &mark("second", "true"));
    std::fs::write(h.dir.join("release"), "").unwrap();
    for id in [first, second, turn] {
        assert_eq!(h.wait_job(Who::Host, id), 0);
    }
    assert_eq!(order(&h), ["turn", "first", "second", "turn"]);
    assert_eq!(h.job(Who::Host, turn)["runs"], 2);
}

#[test]
fn cooperative_job_yields_to_an_exclusive_waiter_and_requeues() {
    let h = Harness::start(
        "coop",
        Opts {
            switch: json!({"coop_min_hold_secs": 0.3}),
            ..Opts::default()
        },
    );
    let coop = h.hold("--sm 50 --mem 100 --exit-on-yield");
    let c = h.submit(
        Who::Cont,
        &["--shared", "--vram", "1G", "--cooperative"],
        &[
            "sh",
            "-c",
            &format!("echo run >> {}/runs; exec {coop}", h.dir.display()),
        ],
    );
    h.wait_job_state(Who::Cont, c, "running");
    let e = submit_cmd(&h, Who::Host, EXCL, &mark("E", "true"));
    assert_eq!(h.wait_job(Who::Host, e), 0, "the yield freed the card");
    wait_until("second run", Duration::from_secs(10), || {
        std::fs::read_to_string(h.dir.join("runs"))
            .unwrap_or_default()
            .lines()
            .count()
            == 2
    });
    let j = h.wait_job_state(Who::Cont, c, "running");
    assert_eq!(j["runs"], 2);
    h.run_ok(Who::Cont, &["cancel", &c.to_string()]);
}

/// A gpu-run job names its turn: the job's status shows it, an exclusive waiter waits that long, not the daemon's
/// minimum hold, and a turn without --cooperative is a usage error.
#[test]
fn a_gpu_run_job_names_its_cooperative_turn() {
    let h = Harness::start("coop-turn", Opts { switch: json!({"coop_min_hold_secs": 0.2, "shared_turn_secs": 0.2}), ..Opts::default() });
    let refused = h.run(Who::Cont, &["submit", "--shared", "--vram", "1G", "--turn-secs", "2", "--", "true"]);
    assert!(!refused.status.success(), "(a) a turn needs --cooperative");
    assert!(String::from_utf8_lossy(&refused.stderr).contains("cooperative"), "(a) {refused:?}");
    let coop = h.hold("--sm 50 --mem 100 --exit-on-yield");
    let c = h.submit(Who::Cont, &["--shared", "--vram", "1G", "--cooperative", "--turn-secs", "2"], &["sh", "-c", &coop]);
    let running = h.wait_job_state(Who::Cont, c, "running");
    assert_eq!(running["turn_secs"], 2.0, "(b) status shows the turn: {running}");
    assert!(h.run_ok(Who::Cont, &["status", &c.to_string()]).contains("cooperative: true, turn: 2 s"), "(b)");
    let started = Instant::now();
    let e = submit_cmd(&h, Who::Host, EXCL, &mark("E", "true"));
    assert_eq!(h.wait_job(Who::Host, e), 0, "(c) the yield freed the card");
    assert!(started.elapsed() >= Duration::from_secs_f64(1.5), "(c) after the turn: {:?}", started.elapsed());
    h.wait_job_state(Who::Cont, c, "running");
    h.run_ok(Who::Cont, &["cancel", &c.to_string()]);
}

#[test]
fn cooperative_exclusive_job_yields_to_shared_and_exclusive_waiters_and_requeues() {
    let h = Harness::start(
        "coop-excl",
        Opts {
            switch: json!({"coop_min_hold_secs": 0.3, "shared_turn_secs": 0.3}),
            ..Opts::default()
        },
    );
    let coop = h.hold("--sm 50 --mem 100 --exit-on-yield");
    let c = h.submit(
        Who::Cont,
        &["--exclusive", "--cooperative", "--turn-secs", "0.5"],
        &[
            "sh",
            "-c",
            &format!("echo run >> {}/runs; exec {coop}", h.dir.display()),
        ],
    );
    let running = h.wait_job_state(Who::Cont, c, "running");
    assert_eq!(running["mode"], "exclusive");
    assert_eq!(running["cooperative"], true);
    assert_eq!(running["turn_secs"], 0.5);

    // Waiting shared job causes the cooperative exclusive job to yield and requeue.
    let s = submit_cmd(&h, Who::Host, &["--shared", "--vram", "1G"], &mark("S", "true"));
    assert_eq!(h.wait_job(Who::Host, s), 0, "cooperative exclusive yielded to shared waiter");
    wait_until("second run after shared waiter", Duration::from_secs(10), || {
        std::fs::read_to_string(h.dir.join("runs"))
            .unwrap_or_default()
            .lines()
            .count()
            == 2
    });
    h.wait_job_state(Who::Cont, c, "running");

    // Waiting exclusive job also causes it to yield and requeue.
    let e = submit_cmd(&h, Who::Host, EXCL, &mark("E", "true"));
    assert_eq!(h.wait_job(Who::Host, e), 0, "cooperative exclusive yielded to exclusive waiter");
    wait_until("third run after exclusive waiter", Duration::from_secs(10), || {
        std::fs::read_to_string(h.dir.join("runs"))
            .unwrap_or_default()
            .lines()
            .count()
            == 3
    });
    h.run_ok(Who::Cont, &["cancel", &c.to_string()]);
    assert_eq!(order(&h), ["S", "E"]);
}

/// Finished jobs move to the history on disk: memory keeps the `finished_kept` that finished last, and a job it no
/// longer holds is still found by `status ID` and `wait ID`, and listed by `history`, the last finished first, on
/// its own side only. A restart writes nothing twice.
#[test]
fn finished_jobs_move_to_the_history_and_are_found_there() {
    let mut h = Harness::start(
        "history",
        Opts { switch: json!({"history_interval_secs": 0.2, "finished_kept": 1}), ..Opts::default() },
    );
    let ids: Vec<u64> = (0..3)
        .map(|_| {
            let id = h.submit(Who::Host, EXCL, &["true"]);
            assert_eq!(h.wait_job(Who::Host, id), 0);
            id
        })
        .collect();
    let finished_in_memory = |h: &Harness| -> usize {
        h.status(Who::Host)["jobs"].as_array().unwrap().iter().filter(|job| job["state"] == "done").count()
    };
    let listed = |h: &Harness, who: Who| -> Vec<u64> {
        h.run_ok(who, &["history", "--json"]).lines().map(|line| serde_json::from_str::<Value>(line).unwrap()["id"].as_u64().unwrap()).collect()
    };
    // A pass may drop an earlier job before the next pass writes the last: wait for both.
    wait_until("the history passes", Duration::from_secs(10), || {
        finished_in_memory(&h) == 1 && listed(&h, Who::Host).len() == 3
    });
    let first = h.job(Who::Host, ids[0]);
    assert_eq!((&first["id"], &first["state"]), (&json!(ids[0]), &json!("done")), "(a) status ID from the history: {first}");
    assert_eq!(h.wait_job(Who::Host, ids[0]), 0, "(a) wait ID answers from the history");
    assert_eq!(listed(&h, Who::Host), [ids[2], ids[1], ids[0]], "(b) every finished job, the last first");
    assert!(listed(&h, Who::Cont).is_empty(), "(c) the other side's history is not its own");
    assert!(h.run_ok(Who::Host, &["history", "--limit", "1"]).lines().count() == 2, "(d) a header and one row");
    h.stop_switch();
    h.start_switch();
    std::thread::sleep(Duration::from_millis(800));
    assert_eq!(listed(&h, Who::Host).len(), 3, "(e) a restart writes nothing twice");
    assert_eq!(finished_in_memory(&h), 1, "(e) and keeps what memory kept");
}

#[test]
fn ninfer_failure_releases_the_gpu_and_retries() {
    let h = Harness::start(
        "failed",
        Opts {
            model_present: false,
            ..Opts::default()
        },
    );
    h.run_ok(Who::Host, &["serve", "on"]);
    wait_until("FAILED", Duration::from_secs(10), || h.word() == "FAILED");
    let cont = h.status(Who::Cont);
    assert!(
        cont["ninfer_error"]
            .as_str()
            .unwrap()
            .contains("model file missing"),
        "{cont}"
    );
    let id = h.submit(Who::Host, EXCL, &["true"]);
    assert_eq!(
        h.wait_job(Who::Host, id),
        0,
        "a failed NInfer does not hold the GPU"
    );
    std::fs::write(&h.model, b"weights").unwrap();
    h.wait_word("SERVING");
    h.run_ok(Who::Host, &["serve", "off"]);
    h.wait_word("OFF");
}

#[test]
fn profile_and_host_cache_pending_versus_apply_now() {
    let h = Harness::start("profile", Opts::default());
    let msg = h.run_ok(Who::Host, &["set-profile", "dflash2", "--apply-now"]);
    assert!(msg.contains("not serving"), "{msg}");
    assert_eq!(
        h.run_ok(Who::Host, &["serve", "status"]),
        "OFF\nprofile: - current, dflash2 pending (next NInfer start)\n"
    );
    h.run_ok(Who::Host, &["set-profile", "mtp"]);
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    let has = |argv: &[String], a: &str, b: &str| argv.windows(2).any(|w| w[0] == a && w[1] == b);
    assert!(has(&h.starts()[0], "--spec", "mtp"));
    let msg = h.run_ok(Who::Cont, &["set-profile", "dflash2"]);
    assert!(msg.contains("pending"), "{msg}");
    let s = h.status(Who::Cont);
    assert_eq!(s["serve"]["profile_current"], "mtp");
    assert_eq!(s["serve"]["profile_pending"], "dflash2");
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(h.starts().len(), 1);
    let out = h.run(Who::Host, &["set-profile", "nope"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown profile"));
    h.run_ok(Who::Host, &["set-profile", "dflash2", "--apply-now"]);
    wait_until("restart", Duration::from_secs(10), || h.starts().len() == 2);
    assert!(has(&h.starts()[1], "--spec", "dflash2"));
    h.wait_word("SERVING");
    let s = h.status(Who::Host);
    assert_eq!(s["serve"]["profile_current"], "dflash2");
    assert!(s["serve"]["profile_pending"].is_null());
    h.run_ok(Who::Host, &["set-host-cache", "2048"]);
    assert_eq!(h.status(Who::Host)["host_cache_pending_mib"], 2048);
}

#[test]
fn serve_on_during_a_run_starts_after_it() {
    let h = Harness::start("on-mid-run", Opts::default());
    let id = h.submit(Who::Host, EXCL, &["sleep", "1"]);
    h.wait_job_state(Who::Host, id, "running");
    let out = h.run_ok(Who::Host, &["serve", "on"]);
    assert!(
        out.contains("once the queue is empty (RUNNING_JOBS)"),
        "{out}"
    );
    assert!(h.starts().is_empty());
    assert_eq!(h.wait_job(Who::Host, id), 0);
    h.wait_word("SERVING");
    assert_eq!(h.starts().len(), 1);
}

#[test]
fn serve_off_while_serving_stops_ninfer() {
    let h = Harness::start("serve-off", Opts::default());
    h.run_ok(Who::Cont, &["serve", "on"]);
    h.wait_word("SERVING");
    let ninfer = h.ninfer().unwrap();
    let out = h.run_ok(Who::Host, &["serve", "off"]);
    assert!(out.starts_with("serving off: stopping NInfer"), "{out}");
    h.wait_word("OFF");
    assert!(!ninfer.running());
    assert!(h
        .run_ok(Who::Host, &["serve", "off"])
        .starts_with("serving already off"));
    let id = h.submit(Who::Cont, EXCL, &["true"]);
    assert_eq!(h.wait_job(Who::Cont, id), 0);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(h.word(), "OFF");
    assert_eq!(h.starts().len(), 1, "never started again while off");
}

fn complete(h: &Harness, who: Option<Who>, line: &[&str]) -> Vec<String> {
    let mut c = std::process::Command::new(GPU_RUN);
    c.env_remove("GPU_SWITCH_SOCKET")
        .env("XDG_CONFIG_HOME", h.dir.join("config-complete"))
        .env("XDG_STATE_HOME", h.dir.join("state-complete"));
    if let Some(w) = who {
        c.env("GPU_SWITCH_SOCKET", h.sock(w));
    }
    let out = c
        .arg("__complete")
        .arg((line.len() - 1).to_string())
        .args(line)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stderr.is_empty(), "Tab must stay quiet");
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
}

#[test]
fn completion_offers_own_ids_and_other_handles() {
    let h = Harness::start("complete", Opts::default());
    let blk = blocker(&h, Who::Host);
    let queued = h.submit(Who::Host, EXCL, &["true"]);
    let done = h.submit(Who::Cont, EXCL, &["sleep", "30"]);
    let editable = complete(&h, Some(Who::Host), &["gpu-run", "priority", ""]);
    assert_eq!(editable, [queued.to_string()]);
    let ids = complete(&h, Some(Who::Host), &["gpu-run", "cancel", ""]);
    assert_eq!(ids, [blk.to_string(), queued.to_string()]);
    let handles = complete(&h, Some(Who::Host), &["gpu-run", "kill", ""]);
    assert_eq!(handles, [format!("n{done}")]);
    let theirs = complete(&h, Some(Who::Cont), &["gpu-run", "wait", ""]);
    assert_eq!(theirs, [done.to_string()]);
    let host = h.host_sock.display().to_string();
    let via_flag = complete(&h, None, &["gpu-run", "--socket", &host, "kill", "n"]);
    assert_eq!(via_flag, [format!("n{done}")]);
    let profiles = complete(&h, Some(Who::Host), &["gpu-run", "set-profile", ""]);
    assert_eq!(profiles, ["mtp", "dflash2", "--apply-now"]);
    let script = h.run_ok(Who::Host, &["completions", "bash"]);
    assert!(script.contains("complete -o default -F _gpu_run gpu-run"));
    let gone = h.dir.join("nothing.sock").display().to_string();
    assert!(complete(&h, None, &["gpu-run", "--socket", &gone, "kill", ""]).is_empty());
}

#[test]
fn switch_ninfer_lets_resident_jobs_finish_and_keeps_the_line() {
    let h = Harness::start("to-ninfer", Opts::default());
    let resident = h.hold("--ms 1500 --sm 50");
    let r = h.submit(Who::Host, EXCL, &["sh", "-c", &format!("exec {resident}")]);
    h.wait_job_state(Who::Host, r, "running");
    let a = submit_cmd(&h, Who::Cont, EXCL, &mark("A", "true"));
    let b = submit_cmd(
        &h,
        Who::Host,
        &["--shared", "--vram", "1G"],
        &mark("B", "true"),
    );
    let c = submit_cmd(&h, Who::Cont, EXCL, &mark("C", "true"));
    let before = line_kinds(&h.status(Who::Host));
    let out = h.run_ok(Who::Cont, &["switch-ninfer"]);
    assert!(out.starts_with("serving on; switching to NInfer"), "{out}");
    wait_until("switching", Duration::from_secs(5), || {
        h.word() == "SWITCHING_TO_NINFER"
    });
    let s = h.status(Who::Host);
    assert!(
        s["summary"]
            .as_str()
            .unwrap()
            .contains("waiting for 1 GPU-resident job(s) to finish; 3 queued, kept in order"),
        "{s:#}"
    );
    assert_eq!(h.wait_job(Who::Host, r), 0);
    h.wait_word("SERVING");
    assert!(
        order(&h).is_empty(),
        "nothing waiting was admitted before NInfer"
    );
    let host = h.status(Who::Host);
    assert_eq!(line_kinds(&host), before, "waiting order unchanged");
    assert_eq!(host["others"]["waiting"], 2);
    let again = h.run_ok(Who::Host, &["switch-ninfer"]);
    assert!(again.starts_with("NInfer already holds the GPU"), "{again}");
    h.run_ok(Who::Host, &["switch-gpu"]);
    for (who, id) in [(Who::Cont, a), (Who::Host, b), (Who::Cont, c)] {
        assert_eq!(h.wait_job(who, id), 0);
    }
    assert_eq!(order(&h), ["A", "B", "C"]);
    h.wait_word("SERVING");
}

#[test]
fn a_departure_is_sampled_at_once_not_on_the_next_tick() {
    let h = Harness::start(
        "departure",
        Opts {
            switch: json!({"gpu_poll_interval_secs": 60.0}),
            ..Opts::default()
        },
    );
    let hold = h.hold("--ms 1500 --mem 100 --sm 50");
    let first = submit_cmd(&h, Who::Host, EXCL, &mark("A", &format!("exec {hold}")));
    h.wait_job_state(Who::Host, first, "running");
    let second = submit_cmd(&h, Who::Host, EXCL, &mark("B", "true"));
    assert_eq!(h.wait_job(Who::Host, first), 0);
    let left = std::time::Instant::now();
    assert_eq!(h.wait_job(Who::Host, second), 0);
    let gap = left.elapsed();
    assert_eq!(order(&h), ["A", "B"]);
    assert!(
        gap < Duration::from_millis(1500),
        "the successor waited {gap:?}, a poll interval is 60 s"
    );
}

fn queued_positions(h: &Harness) -> Vec<(u64, u64)> {
    h.status(Who::Host)["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|j| j["state"] == "queued")
        .map(|j| (j["id"].as_u64().unwrap(), j["position"].as_u64().unwrap()))
        .collect()
}

#[test]
fn a_restart_keeps_running_and_queued_jobs_in_order() {
    let mut h = Harness::start("restart-kept", Opts::default());
    let hold = h.hold("--ms 2500 --sm 50");
    let running = submit_cmd(&h, Who::Host, EXCL, &mark("A", &format!("exec {hold}")));
    h.wait_job_state(Who::Host, running, "running");
    let queued = submit_cmd(&h, Who::Host, EXCL, &mark("B", "true"));
    assert_eq!(queued_positions(&h), [(queued, 1)]);
    h.stop_switch();
    h.start_switch();
    wait_until("both resumed", Duration::from_secs(10), || {
        h.log("switch.log").matches("resumed by pid").count() >= 2
    });
    assert_eq!(h.job(Who::Host, running)["state"], "running");
    assert_eq!(queued_positions(&h), [(queued, 1)]);
    assert_eq!(h.wait_job(Who::Host, running), 0);
    assert_eq!(h.wait_job(Who::Host, queued), 0);
    assert_eq!(order(&h), ["A", "B"]);
}

/// Every job a saved state holds: each entry of every side's jobs.
fn saved_jobs(saved: &Value) -> Vec<&Value> {
    let sides = saved["sides"].as_array().into_iter().flatten();
    sides.flat_map(|side| side["jobs"].as_array().into_iter().flatten()).collect()
}

#[test]
fn an_unreadable_state_refuses_the_start_and_a_healthy_restart_keeps_every_job() {
    use std::os::unix::fs::PermissionsExt;
    let mut h = Harness::start("restart-refused", Opts::default());
    let a = blocker(&h, Who::Host);
    let b = submit_cmd(&h, Who::Host, EXCL, &mark("B", "true"));
    assert_eq!(queued_positions(&h), [(b, 1)], "1. B waits behind A");
    let state = h.dir.join("switch-state/state.json");
    let expected = [
        (a, "running", h.job(Who::Host, a)["runner_pid"].clone()),
        (b, "queued", h.job(Who::Host, b)["runner_pid"].clone()),
    ];
    let holds = |saved: &Value| {
        let jobs = saved_jobs(saved);
        jobs.len() == 2
            && expected.iter().all(|(id, life, runner)| {
                jobs.iter().any(|job| {
                    job["id"] == *id
                        && job["state"] == *life
                        && job["runner_pid"] == *runner
                        && job["token"].as_str().is_some_and(|token| !token.is_empty())
                })
            })
    };
    let captured = std::cell::RefCell::new(Vec::new());
    wait_until("1a. a saved snapshot holding A running and B queued", Duration::from_secs(10), || {
        let bytes = std::fs::read(&state).unwrap_or_default();
        let whole = serde_json::from_slice::<Value>(&bytes).is_ok_and(|saved| holds(&saved));
        captured.replace(bytes);
        whole
    });
    let snapshot = captured.into_inner();
    h.stop_switch();
    std::fs::write(&state, &snapshot).unwrap();
    let kept = std::fs::read(&state).unwrap();
    assert_eq!(kept, snapshot, "2. the captured snapshot is installed");
    std::fs::set_permissions(&state, std::fs::Permissions::from_mode(0o200)).unwrap();
    assert_eq!(
        std::fs::read(&state).err().map(|e| e.kind()),
        Some(std::io::ErrorKind::PermissionDenied),
        "2. the fault is in place: reading {} fails with EACCES; a root user, or a filesystem that ignores permission \
         bits, cannot run this test",
        state.display()
    );
    let status = h.start_switch_refused(Duration::from_secs(10));
    assert_eq!(status.code(), Some(1), "4. gpu-switch refuses to start");
    let refusal = format!("gpu-switch: {}: Permission denied (os error 13)", state.display());
    assert!(h.log("switch.log").contains(&refusal), "5. the refusal names the file and its error: {refusal}");
    std::fs::set_permissions(&state, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(std::fs::read(&state).unwrap(), kept, "6. the refused start left the file as it was");
    h.start_switch();
    wait_until("7. both resumed", Duration::from_secs(10), || {
        h.log("switch.log").matches("resumed by pid").count() >= 2
    });
    assert_eq!(h.job(Who::Host, a)["state"], "running", "8. A still runs");
    assert_eq!(queued_positions(&h), [(b, 1)], "8. B still waits behind A");
    h.run_ok(Who::Host, &["cancel", &a.to_string()]);
    assert_eq!(h.wait_job(Who::Host, a), 128 + libc::SIGTERM, "9. A ends by the cancel's SIGTERM");
    assert_eq!(h.job(Who::Host, a)["state"], "cancelled", "9. A is cancelled");
    assert_eq!(h.wait_job(Who::Host, b), 0, "10. B runs");
    assert_eq!(order(&h), ["B"], "10. B's command ran once");
}

#[test]
fn an_idle_daemon_polling_the_card_does_not_rewrite_its_state() {
    let h = Harness::start("idle-saves", Opts::default());
    let state = h.dir.join("switch-state/state.json");
    wait_until("the first save", Duration::from_secs(10), || state.exists());
    std::thread::sleep(Duration::from_millis(500));
    // It polls every 50 ms; what a poll observes waits for a change worth keeping or the periodic save.
    let mut writes = 0;
    let mut last = std::fs::metadata(&state).unwrap().modified().unwrap();
    let end = Instant::now() + Duration::from_secs(2);
    while Instant::now() < end {
        let modified = std::fs::metadata(&state).unwrap().modified().unwrap();
        writes += usize::from(modified != last);
        last = modified;
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(writes <= 1, "{writes} writes of the state in 2 s");
}

#[test]
fn lost_state_restores_queue_order_without_inventing_a_running_grant() {
    let mut h = Harness::start("restart-lost", Opts::default());
    let hold = h.hold("--ms 3000 --sm 50");
    let running = submit_cmd(&h, Who::Host, EXCL, &mark("A", &format!("exec {hold}")));
    h.wait_job_state(Who::Host, running, "running");
    submit_cmd(&h, Who::Host, EXCL, &mark("B", "true"));
    h.stop_switch();
    std::fs::remove_file(h.dir.join("switch-state/state.json")).unwrap();
    h.start_switch();
    wait_until(
        "queued job registered again",
        Duration::from_secs(10),
        || h.log("switch.log").contains("registered again"),
    );
    submit_cmd(&h, Who::Host, EXCL, &mark("C", "true"));
    wait_until("all ran", Duration::from_secs(20), || order(&h).len() == 3);
    assert_eq!(order(&h), ["A", "B", "C"], "B kept its place ahead of C");
}

#[test]
fn a_client_cannot_claim_a_running_grant_after_lost_state() {
    use std::io::{BufRead, BufReader, Write};
    let h = Harness::start("forged-running", Opts::default());
    let _blocker = blocker(&h, Who::Host);
    let mut stream = std::os::unix::net::UnixStream::connect(h.sock(Who::Cont)).unwrap();
    writeln!(
        stream,
        "{}",
        json!({"op": "lease", "mode": "exclusive", "resume": {
            "id": 9, "token": "00".repeat(32), "key": {"class": 0, "ns": 1}, "running": true
        }})
    )
    .unwrap();
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line).unwrap();
    let reply: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(reply["ok"], false, "{reply}");
    assert!(reply["error"]
        .as_str()
        .unwrap()
        .contains("retained daemon state"));
    assert_eq!(h.status(Who::Host)["others"]["running"], 0);
}

#[test]
fn a_forged_place_is_not_honoured() {
    use std::io::{BufRead, BufReader, Write};
    let h = Harness::start("forged", Opts::default());
    let mut stream = std::os::unix::net::UnixStream::connect(h.sock(Who::Cont)).unwrap();
    let resume =
        json!({"id": 9, "token": "00".repeat(32), "key": {"class": 0, "ns": 1}, "running": false});
    writeln!(
        stream,
        "{}",
        json!({"op": "lease", "mode": "exclusive", "resume": resume})
    )
    .unwrap();
    let mut reply = String::new();
    BufReader::new(&stream).read_line(&mut reply).unwrap();
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["ok"], true);
    let key = &reply["job"]["resume"]["key"];
    assert_eq!(key["class"], 1, "{reply}");
    assert!(key["ns"].as_u64().unwrap() > 1, "{reply}");
}

#[test]
fn a_proven_place_survives_lost_state() {
    use std::io::{BufRead, BufReader, Write};
    let mut h = Harness::start("proven", Opts::default());
    let _blocker_id = blocker(&h, Who::Host);
    let socket = h.sock(Who::Cont).to_path_buf();
    let lease = |resume: Option<&Value>| {
        let mut stream = std::os::unix::net::UnixStream::connect(&socket).unwrap();
        let mut request = json!({"op": "lease", "mode": "exclusive", "label": "waiter"});
        if let Some(r) = resume {
            request["resume"] = r.clone();
        }
        writeln!(stream, "{request}").unwrap();
        let mut reply = String::new();
        BufReader::new(&stream).read_line(&mut reply).unwrap();
        (stream, serde_json::from_str::<Value>(&reply).unwrap())
    };
    let (waiting, first) = lease(None);
    let resume = first["job"]["resume"].clone();
    assert_eq!(resume["running"], false);
    h.stop_switch();
    drop(waiting);
    std::fs::remove_file(h.dir.join("switch-state/state.json")).unwrap();
    h.start_switch();
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    let (_again, second) = lease(Some(&resume));
    assert_eq!(second["ok"], true, "{second}");
    assert_eq!(second["job"]["resume"]["key"], resume["key"], "{second}");
    h.run_ok(Who::Cont, &["cancel", &second["job"]["id"].to_string()]);
}

#[test]
fn status_names_commands_and_nonzero_exit_are_distinct() {
    let h = Harness::start("named-status", Opts::default());
    let id = h.submit(
        Who::Host,
        &["--exclusive", "--name", "example execution"],
        &["sh", "-c", "exit 7 # private-command-text"],
    );
    assert_eq!(h.wait_job(Who::Host, id), 7);
    let job = h.job(Who::Host, id);
    assert_eq!(job["state"], "failed"); // Historical clients retain this lifecycle.
    assert_eq!(job["terminal_status"], "non_zero_exit");
    assert_eq!(job["label"], "example execution");
    let table = h.run_ok(Who::Host, &["status"]);
    assert!(table.contains("example execution"));
    assert!(table.contains("QUEUED"));
    assert!(table.contains("exit7"), "{table}");
    assert!(!table.contains(" EXIT "), "{table}");
    assert!(!table.contains("private-command-text"));
    let detail = h.run_ok(Who::Host, &["status", &id.to_string()]);
    assert!(!detail.contains("private-command-text"));
    let time = detail
        .lines()
        .find_map(|line| line.strip_prefix("queued: "))
        .unwrap();
    assert_eq!(time.len(), 8);
    assert_eq!(time.as_bytes()[2], b':');
    assert_eq!(time.as_bytes()[5], b':');
    let explicit = h.run_ok(Who::Host, &["status", &id.to_string(), "--command"]);
    assert!(explicit.contains("private-command-text"));
    let explicit = h.run_ok(Who::Host, &["status", "--command"]);
    assert!(explicit.contains("private-command-text"));
    let id = h.submit(Who::Host, EXCL, &["true"]);
    assert_eq!(h.wait_job(Who::Host, id), 0);
    assert!(h.job(Who::Host, id)["label"]
        .as_str()
        .unwrap()
        .starts_with("execution-"));
}

#[test]
fn status_is_one_job_table_beside_the_card_and_each_job_process() {
    let h = Harness::start("status-view", Opts::default());
    let hold = h.hold("--ms 4000 --mem 2048 --sm 50");
    // A graphics-only helper of the job is the queue's too.
    let helper = h.hold("--ms 4000 --mem 64 --sm 0 --type G");
    let running = h.submit(
        Who::Host,
        EXCL,
        &["sh", "-c", &format!("{helper} & exec {hold}")],
    );
    h.wait_job_state(Who::Host, running, "running");
    let waiting = h.submit(Who::Host, EXCL, &["true"]);
    wait_until("running job reports pid", Duration::from_secs(10), || {
        h.job(Who::Host, running)["pid"].is_u64()
    });
    let pid = h.job(Who::Host, running)["pid"].as_u64().unwrap();
    wait_until(
        "the daemon's sample of the job's processes",
        Duration::from_secs(20),
        || {
            h.job(Who::Host, running)["gpu_processes"]
                .as_array()
                .is_some_and(|processes| processes.len() == 2)
        },
    );
    let processes = h.job(Who::Host, running)["gpu_processes"].clone();
    assert_eq!(processes[0]["pid"], pid, "{processes:#}");
    assert_eq!(processes[0]["memory_mib"], 2048, "{processes:#}");
    assert!(processes[0]["ram_mib"].is_u64(), "{processes:#}");
    assert_eq!(processes[1]["memory_mib"], 64, "{processes:#}");
    let helper_pid = processes[1]["pid"].as_u64().unwrap().to_string();
    let out = h.run_ok(Who::Host, &["status"]);
    assert!(
        out.lines()
            .any(|line| line.starts_with("MACHINE") && line.contains("PROVIDER") && line.contains("HOST RAM"))
            && out.lines().any(|line| {
                line.starts_with("local")
                    && line.contains("local trusted")
                    && (line.ends_with("GiB") || line.ends_with("MiB"))
            })
            && out.lines().any(|line| {
                line.starts_with("GPU")
                    && line.contains("MODEL")
                    && line.contains("STATE")
                    && line.contains("POWER")
                    && line.contains("VRAM")
            })
            && out.lines().any(|line| {
                line.starts_with("local:0")
                    && line.contains("Mock GPU")
                    && line.contains("580/600 W")
                    && line.contains("75 C")
                    && line.contains("100 %")
                    && line.contains("2112/32768 MiB")
            }),
        "{out}"
    );
    assert!(
        out.lines()
            .any(|line| line.contains("PID") && line.contains("VRAM") && line.contains("RAM") && line.contains("CORES")),
        "{out}"
    );
    let pid = pid.to_string();
    let row = |pid: &str, memory: &str| {
        out.lines()
            .any(|line| line.trim_start().starts_with(pid) && line.contains(memory))
    };
    assert!(row(&pid, "2048 MiB") && row(&helper_pid, "64 MiB"), "{out}");
    assert!(row("other", "0 MiB"), "{out}");
    assert!(
        out.lines().any(|line| line.trim_start().starts_with("ID ")
            && line.contains("UTIL MEAN/P90  POWER MEAN/P90  KIND  NAME")
            && line.contains("CELL/ITER  GIT  BRANCH  AGENT")
            && line.contains("SUBAGENT")
            && line.contains("MEM-CTRL MEAN/P90  POWER-LIMITED  HEAT-LIMITED  HW-SLOWDOWN  SHARED")),
        "the job table carries each job's telemetry: {out}"
    );
    assert!(
        !out.contains("line:") && !out.contains("your jobs:"),
        "{out}"
    );
    let header = out
        .lines()
        .position(|line| line.trim_start().starts_with("ID "))
        .unwrap();
    let ids: Vec<&str> = out
        .lines()
        .skip(header + 1)
        .map(|line| line.split_whitespace().next().unwrap_or(""))
        .collect();
    assert_eq!(ids, [running.to_string(), waiting.to_string()], "{out}");
    let live = h.run(Who::Host, &["status", "--live"]);
    assert!(!live.status.success());
    assert!(
        String::from_utf8_lossy(&live.stderr).contains("needs a terminal"),
        "{live:?}"
    );
    let id = running.to_string();
    for words in [
        ["status", "--live", id.as_str()],
        ["status", "--json", "--live"],
    ] {
        let refused = h.run(Who::Host, &words);
        assert!(!refused.status.success());
        assert!(
            String::from_utf8_lossy(&refused.stderr).contains("not both"),
            "{refused:?}"
        );
    }
    assert_eq!(h.wait_job(Who::Host, running), 0);
    assert_eq!(h.wait_job(Who::Host, waiting), 0);
}

/// A pseudo-terminal of 24 rows by 80 columns: the end the test reads and types into, and the program's end.
fn pty() -> (std::fs::File, std::os::fd::OwnedFd) {
    use std::os::fd::FromRawFd;
    let (mut master, mut slave) = (0, 0);
    let size = libc::winsize {
        ws_row: 24,
        ws_col: 80,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty fills both descriptors on success.
    let opened = unsafe {
        libc::openpty(
            &mut master,
            &mut slave,
            std::ptr::null_mut(),
            std::ptr::null(),
            &size,
        )
    };
    assert_eq!(opened, 0, "{}", std::io::Error::last_os_error());
    // SAFETY: two descriptors openpty just opened, owned by nothing else.
    unsafe {
        (
            std::fs::File::from_raw_fd(master),
            std::os::fd::OwnedFd::from_raw_fd(slave),
        )
    }
}

/// What the terminal shows within `wait`, read until `done` accepts it.
fn shown_until(terminal: &std::fs::File, wait: Duration, done: impl Fn(&str) -> bool) -> String {
    use std::io::Read;
    use std::os::fd::AsRawFd;
    let end = Instant::now() + wait;
    let mut seen = Vec::new();
    while Instant::now() < end && !done(&String::from_utf8_lossy(&seen)) {
        let mut ready = libc::pollfd {
            fd: terminal.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        if unsafe { libc::poll(&mut ready, 1, 50) } == 1 {
            let mut chunk = [0u8; 4096];
            match (&*terminal).read(&mut chunk) {
                Ok(read) if read > 0 => seen.extend_from_slice(&chunk[..read]),
                _ => break,
            }
        }
    }
    String::from_utf8_lossy(&seen).into_owned()
}

/// Whether the terminal reads lines with echo, as it did before any view took it.
fn cooked(terminal: &std::fs::File) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: termios is plain data that tcgetattr fills.
    let mut attributes: libc::termios = unsafe { std::mem::zeroed() };
    unsafe { libc::tcgetattr(terminal.as_raw_fd(), &mut attributes) };
    attributes.c_lflag & (libc::ICANON | libc::ECHO) == libc::ICANON | libc::ECHO
}

fn exited_within(child: &mut std::process::Child, wait: Duration) -> std::process::ExitStatus {
    let end = Instant::now() + wait;
    loop {
        match child.try_wait().unwrap() {
            Some(status) => return status,
            None if Instant::now() < end => std::thread::sleep(Duration::from_millis(20)),
            None => {
                let _ = child.kill();
                panic!("the live view did not end within {wait:?}");
            }
        }
    }
}

#[test]
fn the_live_view_shows_the_card_ten_times_a_second_and_writes_only_what_changed() {
    use std::io::Write;
    use std::process::Stdio;
    let h = Harness::start("live-dirty", Opts::default());
    let (terminal, program) = pty();
    let mut view = h
        .gpu_run(Who::Host)
        .args(["status", "--live"])
        .stdin(Stdio::from(program.try_clone().unwrap()))
        .stdout(Stdio::from(program.try_clone().unwrap()))
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // Each frame writes only the cells that changed, so a frame's text comes in pieces.
    let first = shown_until(&terminal, Duration::from_secs(20), |seen| {
        seen.contains("Mock GPU")
    });
    assert!(first.contains("Mock GPU"), "{first:?}");
    // Nothing on the card or in the line changes: ten frames a second write next to nothing
    // (a single 80x24 truecolor redraw is >6 KB; even a few host-RAM digit ticks stay well under 1.5 KB).
    let unchanged = shown_until(&terminal, Duration::from_secs(1), |_| false);
    assert!(
        unchanged.len() < 1500,
        "{} bytes: {unchanged:?}",
        unchanged.len()
    );
    // A computing card is shown within a few frames.
    let hold = h.hold("--ms 10000 --sm 50");
    let job = h.submit(
        Who::Host,
        &["--shared", "--vram", "1G"],
        &["sh", "-c", &format!("exec {hold}")],
    );
    let changed = shown_until(&terminal, Duration::from_secs(10), |seen| {
        seen.contains("580")
    });
    assert!(changed.contains("580"), "{changed:?}");
    (&terminal).write_all(b"q").unwrap();
    assert!(exited_within(&mut view, Duration::from_secs(5)).success());
    h.run_ok(Who::Host, &["cancel", &job.to_string()]);
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for ch in chars.by_ref() {
                if ('@'..='~').contains(&ch) {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[test]
fn the_live_view_quits_on_q_esc_and_sigterm_restoring_the_terminal_and_a_split_arrow_is_no_esc() {
    use std::io::Write;
    use std::process::Stdio;
    let h = Harness::start("live-view", Opts::default());
    let (terminal, program) = pty();
    // Each view starts on a drained terminal, so the frame waited for is its own and it is raw by then.
    let live = || {
        shown_until(&terminal, Duration::from_millis(300), |_| false);
        h.gpu_run(Who::Host)
            .args(["status", "--live"])
            .stdin(Stdio::from(program.try_clone().unwrap()))
            .stdout(Stdio::from(program.try_clone().unwrap()))
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    };
    let drawn = |seen: &str| strip_ansi(seen).contains("q quit");
    assert!(cooked(&terminal));

    let mut view = live();
    let entered = shown_until(&terminal, Duration::from_secs(20), drawn);
    assert!(drawn(&entered));
    assert!(
        entered.contains("\x1b[?1000h\x1b[?1002h\x1b[?1003h\x1b[?1006h"),
        "live view did not enable SGR mouse tracking: {entered:?}"
    );
    (&terminal).write_all(b"\x1b").unwrap();
    std::thread::sleep(Duration::from_millis(10));
    (&terminal).write_all(b"[B").unwrap();
    // 2D SGR touchpad scroll + Ctrl+Arrow must stay alive and pan without quitting.
    (&terminal)
        .write_all(b"\x1b[<65;10;5M\x1b[<67;10;5M\x1b[1;5C\x1b[1;5D")
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert!(view.try_wait().unwrap().is_none(), "scroll or modified arrow quit the view");
    (&terminal).write_all(b"q").unwrap();
    assert!(exited_within(&mut view, Duration::from_secs(5)).success());
    assert!(cooked(&terminal), "q left the terminal raw");

    let mut view = live();
    assert!(drawn(&shown_until(&terminal, Duration::from_secs(20), drawn)));
    (&terminal).write_all(b"\x1b").unwrap();
    assert!(exited_within(&mut view, Duration::from_secs(5)).success());
    assert!(cooked(&terminal), "Esc left the terminal raw");

    let mut view = live();
    assert!(drawn(&shown_until(&terminal, Duration::from_secs(20), drawn)));
    spawned(&view).signal(libc::SIGTERM);
    assert!(exited_within(&mut view, Duration::from_secs(5)).success());
    assert!(cooked(&terminal), "SIGTERM left the terminal raw");
    let left = shown_until(&terminal, Duration::from_secs(2), |seen| seen.contains("\x1b[?1049l"));
    assert!(
        left.contains("\x1b[?1006l\x1b[?1003l\x1b[?1002l\x1b[?1000l") && left.contains("\x1b[?1049l"),
        "SIGTERM left mouse tracking or alternate screen up: {left:?}"
    );
}

#[test]
fn idle_only_submit_respects_ninfer_normal_priority_cooperative_yield_and_requeue_tier() {
    let h = Harness::start(
        "idle-submit",
        Opts {
            switch: json!({
                "idle_only_dwell_secs": 0.25,
                "coop_min_hold_secs": 0.1,
                "coop_max_turn_secs": 10.0,
            }),
            ..Opts::default()
        },
    );

    // 1. While NInfer serving is enabled, idle-only submit stays queued and switch-gpu ignores it.
    h.run_ok(Who::Host, &["serve", "on"]);
    h.wait_word("SERVING");
    let idle1 = submit_cmd(
        &h,
        Who::Host,
        &["--exclusive", "--idle-only", "--idle-dwell-secs", "0.2"],
        &mark("IDLE1", "true"),
    );
    let sw = h.run(Who::Host, &["switch-gpu"]);
    assert!(!sw.status.success(), "switch-gpu must not bounce NInfer for idle-only work");
    assert!(
        String::from_utf8_lossy(&sw.stderr).contains("nothing queued"),
        "{}",
        String::from_utf8_lossy(&sw.stderr)
    );
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(h.job(Who::Host, idle1)["state"], "queued");
    h.run_ok(Who::Host, &["serve", "off"]);
    assert_eq!(h.wait_job(Who::Host, idle1), 0);
    assert_eq!(order(&h), ["IDLE1"]);

    // 2. Idle-only exclusive never forces a running cooperative shared job to yield;
    // normal priority -10 still beats idle-only priority +10 and DOES trigger cooperative yield.
    let coop_hold = h.hold("--ms 15000 --sm 50 --mem 1 --exit-on-yield");
    let coop = h.submit(
        Who::Host,
        &["--shared", "--vram", "1G", "--cooperative", "--priority", "-10", "--expected-secs", "60"],
        &["sh", "-c", &format!("exec {coop_hold}")],
    );
    h.wait_job_state(Who::Host, coop, "running");

    let idle_hi = submit_cmd(
        &h,
        Who::Host,
        &["--exclusive", "--priority", "10", "--idle-only", "--idle-dwell-secs", "0.2"],
        &mark("IDLE_HI", "true"),
    );
    std::thread::sleep(Duration::from_millis(450));
    assert_eq!(
        h.job(Who::Host, coop)["state"],
        "running",
        "idle-only exclusive must not force cooperative shared job to yield"
    );
    assert_eq!(h.job(Who::Host, idle_hi)["state"], "queued");

    let normal_lo = submit_cmd(
        &h,
        Who::Host,
        &["--exclusive", "--priority", "-10"],
        &mark("NORMAL_LO", "true"),
    );
    assert_eq!(h.wait_job(Who::Host, normal_lo), 0);
    // Cancel the re-queued cooperative job so idle_hi can run once GPU goes idle.
    h.run_ok(Who::Host, &["cancel", &coop.to_string()]);
    assert_eq!(h.wait_job(Who::Host, idle_hi), 0);
    assert_eq!(order(&h), ["IDLE1", "NORMAL_LO", "IDLE_HI"]);

    // 3. A running cooperative idle-only job yields to normal work and re-queues in class 2 (behind normal work).
    let idle_coop_cmd = format!(
        "echo IDLE_COOP_RUN >> order; exec {}",
        h.hold("--ms 10000 --sm 50 --mem 1 --exit-on-yield")
    );
    let idle_coop = h.submit(
        Who::Host,
        &[
            "--shared",
            "--vram",
            "1G",
            "--cooperative",
            "--idle-only",
            "--idle-dwell-secs",
            "0.2",
            "--expected-secs",
            "60",
        ],
        &["sh", "-c", &idle_coop_cmd],
    );
    h.wait_job_state(Who::Host, idle_coop, "running");
    std::thread::sleep(Duration::from_millis(200));

    let fg_a = submit_cmd(&h, Who::Host, EXCL, &mark("FG_A", "sleep 0.2"));
    let fg_b = submit_cmd(&h, Who::Host, EXCL, &mark("FG_B", "true"));
    assert_eq!(h.wait_job(Who::Host, fg_a), 0);
    assert_eq!(h.wait_job(Who::Host, fg_b), 0);
    // Wait for idle_coop to resume (second run) after both normal jobs finished and dwell elapsed.
    wait_until("idle_coop resumed after normal jobs", Duration::from_secs(10), || {
        order(&h).iter().filter(|s| s.as_str() == "IDLE_COOP_RUN").count() >= 2
    });
    h.run_ok(Who::Host, &["cancel", &idle_coop.to_string()]);
    assert_eq!(
        order(&h),
        ["IDLE1", "NORMAL_LO", "IDLE_HI", "IDLE_COOP_RUN", "FG_A", "FG_B", "IDLE_COOP_RUN"]
    );
}
