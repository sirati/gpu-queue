//! Integration tests for external GPU providers, ACL isolation, multi-GPU dynamic assignment,
//! `PlaceWaiter` external preparation, telemetry transitions, and fail-closed disconnect/loss.
mod common;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{Harness, Opts, Who};
use gpu_arbiter::lease::Lease;
use gpu_arbiter::protocol::{Category, ExecutionTarget, GpuLocation, LeaseRequest, Mode, WatchdogPolicy};
use serde_json::{json, Value};

const T: Duration = Duration::from_secs(10);

struct ProviderSession {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
}

impl ProviderSession {
    fn open(h: &Harness, who: Who) -> (ProviderSession, Value) {
        let writer = UnixStream::connect(h.sock(who)).unwrap();
        writer.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let mut s = ProviderSession {
            reader: BufReader::new(writer.try_clone().unwrap()),
            writer,
        };
        s.send(&json!({"op": "external_provider", "provider": "vast"}));
        let reply = s.next(T).expect("handshake reply");
        (s, reply)
    }

    fn send(&mut self, msg: &Value) {
        let mut bytes = serde_json::to_vec(msg).unwrap();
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

    fn until(&mut self, what: &str, pred: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + T;
        while Instant::now() < deadline {
            if let Some(ev) = self.next(deadline - Instant::now()) {
                if pred(&ev) {
                    return ev;
                }
            }
        }
        panic!("did not receive {what}");
    }

    fn cmd(&mut self, msg: &Value) -> Value {
        self.send(msg);
        self.until("ack", |v| v["event"] == "ack")
    }
}

fn reg_msg(gpu_id: &str, ordinal: u32, prefer_busy: bool) -> Value {
    json!({
        "op": "register_gpu",
        "gpu_id": gpu_id,
        "provider": "vast",
        "instance_id": "inst-42",
        "device_ordinal": ordinal,
        "name": "H100 SXM",
        "compute_cap": [9, 0],
        "sm_count": 132,
        "vram_total_bytes": 80u64 << 30,
        "pcie_bw_gbps": 64.0,
        "price_per_hour_usd": 1.25,
        "interruptible": true,
        "prefer_busy": prefer_busy,
        "authorized_sides": ["self"],
        "allowed_runners": ["opsec"],
        "allowed_categories": ["test", "benchmark", "accuracy"],
        "endpoint": {"host": "10.0.0.42", "port": 22000 + ordinal, "cuda_visible_devices": ordinal.to_string()}
    })
}

fn lease_req(target: Option<ExecutionTarget>, prepares: bool) -> LeaseRequest {
    LeaseRequest {
        startup: None,
        category: Category::Test,
        max_runtime_secs: None,
        expected_runtime_secs: Some(30),
        shutdown_grace_secs: Some(5.0),
        mode: Mode::Exclusive,
        vram: Some(0),
        label: Some("opsec-test".into()),
        priority: 0,
        group: None,
        requeued: false,
        cooperative: false,
        turn_secs: None,
        resume: None,
        watchdog: WatchdogPolicy::Standard,
        share: None,
        prepares,
        idle_only: false,
        idle_dwell_secs: None,
        prepare_lead_secs: None,
        host_memory_bytes: None,
        max_priority: None,
        agent_id: None,
        identity: None,
        cluster: None,
        mean_power_alert_watts: None,
        mean_usage_alert_percent: None,
        continue_job: None,
        execution_target: target,
    }
}

#[test]
fn container_socket_refuses_provider_and_sees_no_external_gpus_or_endpoints() {
    let h = Harness::start("ext-acl", Opts::default());

    let (_c, creply) = ProviderSession::open(&h, Who::Cont);
    assert_eq!(creply["ok"], false, "container socket must refuse external_provider: {creply}");

    let (mut p, hreply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(hreply["ok"], true, "{hreply}");
    assert_eq!(hreply["external_gpu_protocol"], 1);

    // Non-root peer cannot authorize container side.
    if unsafe { libc::geteuid() } != 0 {
        let mut bad = reg_msg("vast-bad:0", 0, true);
        bad["authorized_sides"] = json!(["container"]);
        let ack = p.cmd(&bad);
        assert_eq!(ack["ok"], false, "non-root must not authorize container: {ack}");
    }

    let ack = p.cmd(&reg_msg("vast-acl:0", 0, true));
    assert_eq!(ack["ok"], true, "{ack}");

    let host_status = h.status(Who::Host);
    let ext = host_status["external_gpus"].as_array().unwrap();
    assert_eq!(ext.len(), 1);
    assert_eq!(ext[0]["gpu_id"], "vast-acl:0");
    assert!(ext[0].get("endpoint").is_none(), "Status must never leak endpoint");

    // Submit an external-only job while GPU is draining so it stays queued; container must not see it.
    assert_eq!(p.cmd(&json!({"op": "drain_gpu", "gpu_id": "vast-acl:0", "reason": "hold"}))["ok"], true);
    let jid = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--runner", "opsec", "--external-only"],
        &["true"],
    );
    h.wait_job_state(Who::Host, jid, "queued");

    let cont_status = h.status(Who::Cont);
    assert!(
        cont_status.get("external_gpus").is_none()
            || cont_status["external_gpus"].as_array().unwrap().is_empty(),
        "container must not see host external GPUs: {cont_status}"
    );
    assert!(
        cont_status["other_jobs"].as_array().unwrap().is_empty(),
        "container must not see host external-only jobs: {cont_status}"
    );

    h.run_ok(Who::Host, &["cancel", &jid.to_string()]);
}

#[test]
fn multi_gpu_dynamic_assignment_prefer_busy_and_env_vars() {
    let h = Harness::start("ext-multi", Opts::default());
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);
    assert_eq!(p.cmd(&reg_msg("vast-10:0", 0, true))["ok"], true);
    assert_eq!(p.cmd(&reg_msg("vast-10:1", 1, true))["ok"], true);

    // 1) Occupy the local GPU with a local-only blocker and put a second local-only waiter at POS 1.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");
    let local_waiter = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_waiter, "queued");

    // 2) Two external-eligible OpSec jobs run SIMULTANEOUSLY on vast-10:0 and vast-10:1, bypassing local_waiter!
    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: true,
        allow_external: true,
        prefer_external: Some(true),
        min_compute_cap: Some([9, 0]),
        min_vram_bytes: Some(40 << 30),
        min_pcie_bw_gbps: Some(32.0),
        ..Default::default()
    };
    let mut lease1 = Lease::acquire(h.sock(Who::Host), lease_req(Some(target.clone()), false), |_| {})
        .expect("lease1 on external GPU");
    let a1 = lease1.assignment.clone().expect("assignment on lease1");
    assert_eq!(a1.location, GpuLocation::External);
    assert!(a1.gpu_id == "vast-10:0" || a1.gpu_id == "vast-10:1", "{a1:?}");
    assert_eq!(a1.endpoint.as_ref().unwrap()["host"], "10.0.0.42");

    let mut lease2 = Lease::acquire(h.sock(Who::Host), lease_req(Some(target.clone()), false), |_| {})
        .expect("lease2 on second external GPU");
    let a2 = lease2.assignment.clone().expect("assignment on lease2");
    assert_eq!(a2.location, GpuLocation::External);
    assert_ne!(a1.gpu_id, a2.gpu_id, "two concurrent jobs must take distinct GPU slots");

    // Provider received job_assigned events for both slots.
    let mut assigned_ids = Vec::new();
    for _ in 0..2 {
        let ev = p.until("job_assigned", |v| v["event"] == "job_assigned");
        assigned_ids.push(ev["gpu_id"].as_str().unwrap().to_string());
    }
    assigned_ids.sort();
    assert_eq!(assigned_ids, vec!["vast-10:0", "vast-10:1"]);

    // Local waiter is still queued (local-only never runs on external GPUs).
    assert_eq!(h.job(Who::Host, local_waiter)["state"], "queued");

    // Release both external leases and confirm provider receives job_released.
    lease1.release();
    lease2.release();
    let mut released_ids = Vec::new();
    for _ in 0..2 {
        let ev = p.until("job_released", |v| v["event"] == "job_released");
        released_ids.push(ev["gpu_id"].as_str().unwrap().to_string());
    }
    released_ids.sort();
    assert_eq!(released_ids, vec!["vast-10:0", "vast-10:1"]);

    // 3) Free the local GPU too. Now both local AND prefer_busy external GPUs are free:
    //    a gpu-run submit with --allow-external (default prefer_external=true) should pick external first
    //    and receive GPU_SWITCH_ASSIGNED_* env vars!
    h.run_ok(Who::Host, &["cancel", &local_waiter.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    h.wait_job_state(Who::Host, local_hold, "cancelled");

    let out_file = h.dir.join("assigned_env.txt");
    let cmd_str = format!(
        "printf '%s|%s|%s|%s|%s\\n' \"$GPU_SWITCH_ASSIGNED_GPU_ID\" \"$GPU_SWITCH_ASSIGNED_LOCATION\" \"$GPU_SWITCH_ASSIGNED_PROVIDER\" \"$GPU_SWITCH_ASSIGNED_DEVICE_ORDINAL\" \"$GPU_SWITCH_ASSIGNED_ENDPOINT\" > {}",
        out_file.display()
    );
    let cli_job = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--runner",
            "opsec",
            "--allow-external",
            "--min-compute-cap",
            "9.0",
        ],
        &["sh", "-c", &cmd_str],
    );
    assert_eq!(h.wait_job(Who::Host, cli_job), 0);
    let line = std::fs::read_to_string(&out_file).unwrap();
    let parts: Vec<&str> = line.trim().split('|').collect();
    assert_eq!(parts[0], "vast-10:0", "{line}");
    assert_eq!(parts[1], "external", "{line}");
    assert_eq!(parts[2], "vast", "{line}");
    assert_eq!(parts[3], "0", "{line}");
    assert!(parts[4].contains("\"10.0.0.42\""), "{line}");
    assert_eq!(h.job(Who::Host, cli_job)["assigned_gpu"], "vast-10:0");

    // 4) With --prefer-local and free local GPU, job takes local GPU (even right after a local departure
    //    while waiting for the post-departure NVML sample confirmation).
    let mut prefer_local = Lease::acquire(
        h.sock(Who::Host),
        lease_req(
            Some(ExecutionTarget {
                prefer_external: Some(false),
                ..target.clone()
            }),
            false,
        ),
        |_| {},
    )
    .expect("prefer_local lease");
    let al = prefer_local.assignment.clone().expect("local assignment");
    assert_eq!(al.location, GpuLocation::Local);
    assert_eq!(al.gpu_id, "local");
    prefer_local.release();

    // Immediately after releasing local, a second prefer_local must wait for the fresh sample and still take local;
    // while it holds local, a concurrent prefer_local spills dynamically to an external GPU.
    let mut prefer_local_after_exit = Lease::acquire(
        h.sock(Who::Host),
        lease_req(
            Some(ExecutionTarget {
                prefer_external: Some(false),
                ..target.clone()
            }),
            false,
        ),
        |_| {},
    )
    .expect("prefer_local after exit");
    assert_eq!(
        prefer_local_after_exit.assignment.as_ref().unwrap().location,
        GpuLocation::Local
    );

    let mut spill = Lease::acquire(
        h.sock(Who::Host),
        lease_req(
            Some(ExecutionTarget {
                prefer_external: Some(false),
                ..target.clone()
            }),
            false,
        ),
        |_| {},
    )
    .expect("prefer_local dynamic spill while local busy");
    assert_eq!(
        spill.assignment.as_ref().unwrap().location,
        GpuLocation::External
    );
    spill.release();
    prefer_local_after_exit.release();
}

#[test]
fn provider_disconnect_fails_closed_with_device_lost_and_skips_local_policing() {
    let h = Harness::start(
        "ext-loss",
        Opts {
            switch: json!({"startup_idle_secs": 0.2, "idle_secs": 0.3}),
            ..Opts::default()
        },
    );
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);
    assert_eq!(p.cmd(&reg_msg("vast-20:0", 0, true))["ok"], true);

    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        ..Default::default()
    };
    let mut lease = Lease::acquire(h.sock(Who::Host), lease_req(Some(target), false), |_| {})
        .expect("external lease");
    assert_eq!(lease.assignment.as_ref().unwrap().gpu_id, "vast-20:0");

    // Wait well past startup_idle_secs (0.2s) and idle_secs (0.3s): local NVML policing must NOT fire.
    std::thread::sleep(Duration::from_millis(600));
    let notices_before = lease.notices.lock().unwrap().warnings.clone();
    assert!(
        notices_before.is_empty(),
        "external job must skip local NVML policing: {notices_before:?}"
    );

    // Drop provider connection -> fail closed immediately!
    drop(p);

    let deadline = Instant::now() + T;
    let mut saw_lost = false;
    while Instant::now() < deadline {
        let rep = lease.notices.lock().unwrap().report().text();
        if rep.contains("\"state\":\"lost\"") && rep.contains("external GPU vast-20:0 lost") {
            saw_lost = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(saw_lost, "running external lease must receive DeviceLost on provider disconnect");

    // External GPU is immediately removed from Status.
    let st = h.status(Who::Host);
    assert!(
        st.get("external_gpus").is_none() || st["external_gpus"].as_array().unwrap().is_empty(),
        "disconnected provider's GPUs must be unregistered: {st}"
    );
    lease.release();
}

#[test]
fn place_waiter_prepares_for_external_gpu_while_local_busy_and_provisioning_transitions() {
    let h = Harness::start("ext-place", Opts::default());
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);

    // Register GPU initially in "provisioning" state -> does not admit yet.
    let mut prov = reg_msg("vast-30:0", 0, true);
    prov["state"] = json!("provisioning");
    assert_eq!(p.cmd(&prov)["ok"], true);

    // Occupy the local GPU so local preparation/admission is blocked.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // Place an external-only job with prepares=true.
    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        ..Default::default()
    };
    let placed = Lease::place(h.sock(Who::Host), lease_req(Some(target), true), &|| Ok(()))
        .expect("place entered");

    // Status exposes queued job's execution_target for autoscaler demand observation.
    let st = h.status(Who::Host);
    let own = st["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["label"] == "opsec-test" && j["state"] == "queued")
        .unwrap();
    assert_eq!(own["execution_target"]["runner"], "opsec");
    assert_eq!(own["execution_target"]["allow_external"], true);
    assert_eq!(st["external_gpus"][0]["state"], "provisioning");

    // Transition vast-30:0 -> ready with telemetry: place must be told to prepare even while local GPU is busy!
    let ack = p.cmd(&json!({
        "op": "update_gpu_telemetry",
        "gpu_id": "vast-30:0",
        "state": "ready",
        "gpu_util_pct": 12,
        "vram_used_bytes": 1073741824u64,
        "power_watts": 85.0,
        "temp_c": 41,
        "note": "warm"
    }));
    assert_eq!(ack["ok"], true, "{ack}");

    let told = placed.told(&|| Ok(()), &mut |_| {}).expect("place told for external GPU");
    let granted_state = Arc::new(Mutex::new(false));
    let gs = granted_state.clone();
    let mut lease = told
        .granted(
            gpu_arbiter::protocol::ReadyFigures {
                vram: 0,
                expected_runtime_secs: Some(30),
                max_runtime_secs: None,
                shutdown_grace_secs: Some(5.0),
            },
            move |_| {
                *gs.lock().unwrap() = true;
            },
            &|| Ok(()),
        )
        .expect("granted on external GPU");
    assert_eq!(lease.assignment.as_ref().unwrap().gpu_id, "vast-30:0");

    let st2 = h.status(Who::Host);
    assert_eq!(st2["external_gpus"][0]["gpu_util_pct"], 12);
    assert_eq!(st2["external_gpus"][0]["active_jobs"], 1);

    lease.release();
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}
