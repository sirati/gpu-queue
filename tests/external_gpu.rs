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
        Self::open_with(h, who, &[])
    }

    fn open_with(h: &Harness, who: Who, watch_runners: &[&str]) -> (ProviderSession, Value) {
        let writer = UnixStream::connect(h.sock(who)).unwrap();
        writer.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let mut s = ProviderSession {
            reader: BufReader::new(writer.try_clone().unwrap()),
            writer,
        };
        let mut req = json!({"op": "external_provider", "provider": "vast"});
        if !watch_runners.is_empty() {
            req["watch_runners"] = json!(watch_runners);
        }
        s.send(&req);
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
        "billing": {
            "account": "vast-default",
            "unit": "USD",
            "cost_per_hour": 1.25
        },
        "interruptible": true,
        "prefer_busy": prefer_busy,
        "authorized_sides": ["self"],
        "allowed_runners": ["opsec"],
        "allowed_categories": ["test", "benchmark", "accuracy"],
        "owner_agent_id": "T3-00000000-0000-4000-8000-000000000001",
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
        notify_on_complete: false,
        notify_message: None,
        work_id: None,
        resume_cmd: Vec::new(),
        cwd: None,
        self_leased: false,
    }
}

#[test]
fn container_socket_refuses_provider_and_sees_no_external_gpus_or_endpoints() {
    let h = Harness::start("ext-acl", Opts::default());

    let (_c, creply) = ProviderSession::open(&h, Who::Cont);
    assert_eq!(creply["ok"], false, "container socket must refuse external_provider: {creply}");

    let (mut p, hreply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(hreply["ok"], true, "{hreply}");
    assert_eq!(hreply["external_gpu_protocol"], 2);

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
        min_vram_bytes: Some(24 << 30),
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

#[test]
fn provider_demand_push_is_side_scoped_and_remote_telemetry_feeds_live_job_stats() {
    use gpu_arbiter::live_config::LivePrefs;
    use gpu_arbiter::protocol::Status;
    use gpu_arbiter::status_view::live_frame;

    let h = Harness::start("ext-demand", Opts::default());
    let (mut p, reply) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["external_gpu_protocol"], 2);

    // 1) Initial demand snapshot pushed immediately after handshake.
    let d0 = p.until("initial demand", |v| v["event"] == "demand");
    assert_eq!(d0["eligible_queued"], 0);
    assert_eq!(d0["eligible_running_external"], 0);
    assert_eq!(d0["max_vram_bytes"], 0);
    assert_eq!(d0["requested_compute_caps"], json!([]));
    assert!(d0.get("min_pcie_bw_gbps").is_none());

    // 1b) Plugin status banner is visible to authorized host viewer even with 0 GPUs rented,
    //     and strictly hidden from container side.
    if unsafe { libc::geteuid() } != 0 {
        let bad_plug = p.cmd(&json!({
            "op": "update_plugin_status",
            "state": "idle",
            "summary": "should fail",
            "authorized_sides": ["container"]
        }));
        assert_eq!(bad_plug["ok"], false, "non-root plugin cannot authorize container: {bad_plug}");
    }
    let plug_ack = p.cmd(&json!({
        "op": "update_plugin_status",
        "state": "idle",
        "summary": "budget $0.00/$10.00 cap $0.45/hr"
    }));
    assert_eq!(plug_ack["ok"], true, "{plug_ack}");
    let st_idle: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    assert_eq!(st_idle.external_plugins.len(), 1);
    assert_eq!(st_idle.external_plugins[0].plugin, "vast");
    assert_eq!(st_idle.external_plugins[0].gpus, 0);
    let idle_panel = live_frame(&st_idle, false, &LivePrefs::default()).panel.join("\n");
    assert!(!idle_panel.contains("PLUGIN"), "healthy plugin must not print PLUGIN table: {idle_panel}");
    // Degraded/paused plugin emits a compact warning line without a PLUGIN table.
    assert_eq!(
        p.cmd(&json!({
            "op": "update_plugin_status",
            "state": "paused",
            "summary": "budget cap reached ($10.00/$10.00)"
        }))["ok"],
        true
    );
    let st_paused: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let paused_panel = live_frame(&st_paused, false, &LivePrefs::default()).panel.join("\n");
    assert!(!paused_panel.contains("PLUGIN"), "{paused_panel}");
    assert!(
        paused_panel.contains("vast auto-provisioning paused")
            && !paused_panel.contains("plugin vast")
            && paused_panel.contains("budget cap reached"),
        "{paused_panel}"
    );
    assert_eq!(
        p.cmd(&json!({
            "op": "update_plugin_status",
            "state": "idle",
            "summary": "budget $0.00/$10.00 cap $0.45/hr"
        }))["ok"],
        true
    );
    let cont_idle = h.status(Who::Cont);
    assert!(
        cont_idle.get("external_plugins").is_none()
            || cont_idle["external_plugins"].as_array().unwrap().is_empty(),
        "container must not see host plugin status: {cont_idle}"
    );

    // Occupy local GPU so a queued container job or local-only job does not alter opsec demand.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");
    let cont_job = h.submit(Who::Cont, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Cont, cont_job, "queued");
    // Unrelated runner job must not affect watch_runners=["opsec"] demand.
    let other_runner = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--runner", "other", "--external-only"],
        &["true"],
    );
    h.wait_job_state(Who::Host, other_runner, "queued");
    assert!(
        p.next(Duration::from_millis(150)).is_none(),
        "unrelated jobs must not push spurious demand events"
    );

    // 2) Queue an external-only opsec lease in a background thread -> demand pushes immediately!
    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        prefer_external: Some(true),
        min_compute_cap: Some([12, 0]),
        min_vram_bytes: Some(40u64 << 30),
        min_pcie_bw_gbps: Some(16.0),
        ..Default::default()
    };
    let sock = h.sock(Who::Host).to_path_buf();
    let waiter_thread = std::thread::spawn(move || {
        Lease::acquire(&sock, lease_req(Some(target), false), |_| {}).expect("external opsec lease")
    });

    let d1 = p.until("queued demand", |v| {
        v["event"] == "demand" && v["eligible_queued"] == 1
    });
    assert_eq!(d1["eligible_running_external"], 0);
    assert_eq!(d1["max_vram_bytes"], 40u64 << 30);
    assert_eq!(d1["requested_compute_caps"], json!([[12, 0]]));
    assert_eq!(d1["min_pcie_bw_gbps"], 16.0);

    // 3) Register a matching Blackwell remote GPU -> job admits, demand shifts queued 1 -> running 1!
    let mut reg = reg_msg("vast-40:0", 0, true);
    reg["name"] = json!("RTX PRO 6000");
    reg["compute_cap"] = json!([12, 0]);
    reg["vram_total_bytes"] = json!(96u64 << 30);
    assert_eq!(p.cmd(&reg)["ok"], true);

    let mut lease = waiter_thread.join().expect("opsec lease thread");
    assert_eq!(lease.assignment.as_ref().unwrap().gpu_id, "vast-40:0");
    let d2 = p.until("running demand", |v| {
        v["event"] == "demand" && v["eligible_running_external"] == 1
    });
    assert_eq!(d2["eligible_queued"], 0);

    // 4) Send two telemetry samples (including SM clock + NVML throttle reasons bitmask + energy_mj) ->
    // running job's JobTelemetry populates and live_frame shows MEM, CLOCK, THROTTLE, and throttle columns!
    // Bitmask: SW_POWER_CAP (0x04) | HW_SLOWDOWN (0x08) | SW_THERMAL_SLOWDOWN (0x20) = 0x2c.
    for (step, energy_mj) in [(0, 100_000u64), (1, 130_000u64)] {
        let _ = step;
        let ack = p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "vast-40:0",
            "gpu_util_pct": 96,
            "mem_util_pct": 52,
            "vram_used_bytes": 24u64 << 30,
            "power_watts": 480.0,
            "power_limit_watts": 700.0,
            "temp_c": 64,
            "sm_clock_mhz": 2640,
            "throttle_reasons": 0x2cu64,
            "energy_mj": energy_mj,
            "process_count": 1,
            "note": "running opsec"
        }));
        assert_eq!(ack["ok"], true, "{ack}");
        std::thread::sleep(Duration::from_millis(60));
    }

    let host_status_val = h.status(Who::Host);
    let host_status: Status = serde_json::from_value(host_status_val.clone()).unwrap();
    let ext_gpu = host_status
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "vast-40:0")
        .expect("external gpu in host status");
    assert_eq!(ext_gpu.sm_clock_mhz, Some(2640));
    assert_eq!(ext_gpu.throttle_reasons, Some(0x2c));
    assert_eq!(ext_gpu.energy_mj, Some(130_000));

    let remote_job = host_status
        .jobs
        .iter()
        .find(|j| j.id == lease.id)
        .expect("remote job in host status");
    assert_eq!(remote_job.assigned_gpu.as_deref(), Some("vast-40:0"));
    let telem = remote_job
        .telemetry
        .as_ref()
        .expect("remote job must accumulate telemetry from update_gpu_telemetry");
    assert_eq!(telem.samples, 2);
    assert!(telem.seconds > 0.0);
    assert_eq!(telem.process_sm_utilization.unwrap().mean.unwrap().round(), 96.0);
    assert_eq!(telem.process_memory_utilization.unwrap().mean.unwrap().round(), 52.0);
    assert_eq!(telem.power_watts.unwrap().mean.unwrap().round(), 480.0);
    assert_eq!(telem.sm_clock_mhz.unwrap().mean.unwrap().round(), 2640.0);
    let energy = telem.energy.expect("remote energy_mj must feed job energy");
    assert!((energy.joules - 30.0).abs() < 1e-6, "{energy:?}");
    assert!(telem.throttle_seconds.get("sw_power_cap").copied().unwrap_or(0.0) > 0.0);
    assert!(telem.throttle_seconds.get("sw_thermal_slowdown").copied().unwrap_or(0.0) > 0.0);
    assert!(telem.throttle_seconds.get("hw_slowdown").copied().unwrap_or(0.0) > 0.0);
    assert!(telem.throttle_cause_seconds.get("power").copied().unwrap_or(0.0) > 0.0);
    assert!(telem.throttle_cause_seconds.get("heat").copied().unwrap_or(0.0) > 0.0);
    assert!(telem.throttle_cause_seconds.get("hardware").copied().unwrap_or(0.0) > 0.0);

    let mut prefs = LivePrefs::default();
    for col in &mut prefs.columns {
        if matches!(
            col.id,
            gpu_arbiter::live_config::ColId::MemCtrl
                | gpu_arbiter::live_config::ColId::PowerLimited
                | gpu_arbiter::live_config::ColId::HeatLimited
                | gpu_arbiter::live_config::ColId::HwSlowdown
        ) {
            col.enabled = true;
        }
    }
    let frame = live_frame(&host_status, false, &prefs);
    let panel_text = frame.panel.join("\n");
    assert!(
        panel_text.contains("vast-1")
            && panel_text.contains("Vast.ai")
            && panel_text.contains(":0")
            && panel_text.contains("RTX PRO 6000")
            && panel_text.contains("MEM"),
        "{panel_text}"
    );
    assert!(!panel_text.contains("vast-40:0"), "raw gpu_id must not leak into panel: {panel_text}");
    assert!(
        panel_text.contains("52%")
            && panel_text.contains("2640MHz")
            && panel_text.contains("power,thermal,hw"),
        "{panel_text}"
    );
    assert!(panel_text.contains("running opsec"), "{panel_text}");
    let running_text = frame.running_rows.join("\n");
    assert!(
        running_text.contains("Vast.ai") && running_text.contains("RTX PRO 6000"),
        "running remote job must be pinned in running_rows with PROVIDER=Vast.ai and GPU=RTX PRO 6000: {running_text}"
    );
    assert!(
        running_text.contains("96 %")
            && running_text.contains("52 %")
            && running_text.contains("480 W")
            && running_text.contains("100 %"),
        "running remote job must display live UTIL, MEM CTRL, POWER, and throttle columns in status --live: {running_text}"
    );

    // Also verify a single `opsec` provider session can register GPUs under distinct cloud providers
    // (`colab` + `vast`) so rented-machine panels group cleanly by actual cloud while keeping one plugin.
    let mut colab_reg = reg_msg("colab-taiwan-g4:0", 0, true);
    colab_reg["provider"] = json!("colab");
    colab_reg["instance_id"] = json!("g4-pro6000-shared");
    colab_reg["name"] = json!("RTX PRO 6000");
    assert_eq!(p.cmd(&colab_reg)["ok"], true);
    let multi_status: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let multi_panel = live_frame(&multi_status, false, &LivePrefs::default()).panel.join("\n");
    assert!(
        multi_panel.contains("colab-1")
            && multi_panel.contains("Google Colab")
            && multi_panel.contains("vast-1")
            && multi_panel.contains("Vast.ai"),
        "single provider session must group multi-cloud GPUs cleanly: {multi_panel}"
    );
    assert!(
        !multi_panel.contains("g4-pro6000-shared"),
        "raw instance_id must not appear in unified panel: {multi_panel}"
    );
    assert_eq!(
        p.cmd(&json!({"op": "unregister_gpu", "gpu_id": "colab-taiwan-g4:0", "reason": "done"}))["ok"],
        true
    );

    // Container side sees zero external GPUs and zero host remote jobs.
    let cont_status = h.status(Who::Cont);
    assert!(
        cont_status.get("external_gpus").is_none()
            || cont_status["external_gpus"].as_array().unwrap().is_empty()
    );
    assert!(
        !cont_status["other_jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|j| j["handle"] == lease.handle),
        "container must not see host remote job: {cont_status}"
    );

    // 5) Release remote job -> demand drops back to 0 running!
    lease.release();
    let d3 = p.until("idle demand", |v| {
        v["event"] == "demand"
            && v["eligible_queued"] == 0
            && v["eligible_running_external"] == 0
    });
    assert_eq!(d3["max_vram_bytes"], 0);

    h.run_ok(Who::Host, &["cancel", &other_runner.to_string()]);
    h.run_ok(Who::Cont, &["cancel", &cont_job.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn external_gpu_preemption_records_receipt_and_preserves_queue_position() {
    use gpu_arbiter::live_config::LivePrefs;
    use gpu_arbiter::protocol::{JobState, Status};
    use gpu_arbiter::status_view::{jobs, live_frame, Listing};

    let h = Harness::start("ext-preempt", Opts::default());

    // Occupy the local GPU so queued jobs stay waiting in line order while we inspect positions.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // Connect a Vast interruptible external GPU provider and register one spot GPU.
    let (mut p, reply) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    assert_eq!(reply["ok"], true, "{reply}");
    let mut reg = reg_msg("vast-spot-1:0", 0, true);
    reg["name"] = json!("RTX 4090");
    reg["compute_cap"] = json!([8, 9]);
    reg["vram_total_bytes"] = json!(24u64 << 30);
    assert_eq!(p.cmd(&reg)["ok"], true);

    // Job A (non-cooperative external-capable test job) gets admitted immediately onto vast-spot-1:0.
    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: true,
        allow_external: true,
        prefer_external: Some(true),
        ..Default::default()
    };
    let mut req_a = lease_req(Some(target.clone()), false);
    req_a.label = Some("opsec-test-cell-1".into());
    let mut job_a = Lease::acquire(h.sock(Who::Host), req_a.clone(), |_| {}).expect("job A lease");
    assert_eq!(job_a.assignment.as_ref().unwrap().gpu_id, "vast-spot-1:0");
    let job_a_id = job_a.id;

    // Job B arrives AFTER Job A and queues behind local_hold.
    let job_b = h.submit(Who::Host, &["--exclusive"], &["sleep", "1"]);
    h.wait_job_state(Who::Host, job_b, "queued");

    // Spot GPU gets preempted (`unregister_gpu` with spot eviction reason)!
    let unreg = p.cmd(&json!({
        "op": "unregister_gpu",
        "gpu_id": "vast-spot-1:0",
        "reason": "vast spot instance preempted"
    }));
    assert_eq!(unreg["ok"], true, "{unreg}");

    let deadline = Instant::now() + T;
    let lost = loop {
        if let gpu_arbiter::protocol::DeviceLossReport::Lost(loss) = job_a.device_loss() {
            break loss;
        }
        assert!(
            Instant::now() < deadline,
            "job A must receive device_lost on preemption"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        lost.loss.cause.contains("vast spot instance preempted"),
        "{lost:?}"
    );
    job_a.release();

    // Job A ends turn 1 in `preempted` state with a turn receipt recorded.
    h.wait_job_state(Who::Host, job_a_id, "preempted");
    let st_preempted: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let a_preempted = st_preempted.jobs.iter().find(|j| j.id == job_a_id).unwrap();
    assert_eq!(a_preempted.state, JobState::Preempted);
    assert_eq!(a_preempted.turn_receipts.len(), 1);
    assert_eq!(a_preempted.turn_receipts[0].state, JobState::Preempted);
    assert_eq!(
        a_preempted.turn_receipts[0].assigned_gpu.as_deref(),
        Some("vast-spot-1:0")
    );

    // Job A reruns on a background thread (local GPU still held by local_hold):
    // it continues under the SAME job ID AND preserves its original queue place AHEAD of Job B!
    let sock = h.sock(Who::Host).to_path_buf();
    let retry_req = req_a;
    let retry_thread = std::thread::spawn(move || {
        Lease::acquire(&sock, retry_req, |_| {})
    });

    h.wait_job_state(Who::Host, job_a_id, "queued");
    let st_requeued: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let a_live = st_requeued.jobs.iter().find(|j| j.id == job_a_id).unwrap();
    let b_live = st_requeued.jobs.iter().find(|j| j.id == job_b).unwrap();
    assert_eq!(a_live.state, JobState::Queued);
    assert!(
        a_live.position.unwrap() < b_live.position.unwrap(),
        "preempted job must keep its original place ahead of later job B: A pos={:?}, B pos={:?}",
        a_live.position,
        b_live.position
    );
    // While Job A is queued again, BOTH its live queued row AND its past `preempted` turn receipt
    // appear in `gpu-run status` AND `gpu-run status --live`!
    let status_text = jobs(&st_requeued, false, Listing::Recent).join("\n");
    assert!(status_text.contains("preempted"), "{status_text}");
    assert!(status_text.contains("Vast.ai"), "{status_text}");
    assert_eq!(
        status_text.matches("opsec-test-cell-1").count(),
        2,
        "job must appear once as queued and once as preempted receipt: {status_text}"
    );
    let frame = live_frame(&st_requeued, false, &LivePrefs::default());
    let body_text = frame.body_rows.join("\n");
    assert!(
        body_text.contains("preempted") && body_text.contains("Vast.ai"),
        "{body_text}"
    );
    assert!(
        frame.body_keys.contains(&gpu_arbiter::status_view::RowKey::Own(job_a_id))
            && frame
                .body_keys
                .contains(&gpu_arbiter::status_view::RowKey::TurnReceipt(job_a_id, 1)),
        "live_frame must include both live Own row and TurnReceipt row: {:?}",
        frame.body_keys
    );

    // Release local_hold -> Job A (now position 1, ahead of Job B!) gets the local GPU next!
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    let mut job_a_retry = retry_thread.join().unwrap().expect("job A rerun granted");
    assert_eq!(job_a_retry.id, job_a_id, "preempted rerun kept same ID");
    assert_eq!(
        job_a_retry.assignment.as_ref().unwrap().gpu_id,
        "local",
        "preempted job fell back onto local GPU ahead of Job B"
    );
    job_a_retry.release();
    h.run_ok(Who::Host, &["cancel", &job_b.to_string()]);
}

#[test]
fn cooperative_yield_emits_visible_turn_receipt_alongside_queued_job() {
    use gpu_arbiter::live_config::LivePrefs;
    use gpu_arbiter::protocol::{JobState, Status};
    use gpu_arbiter::status_view::{jobs, live_frame, Listing};

    let h = Harness::start("coop-receipt", Opts::default());

    // Submit a cooperative exclusive job that waits for `go_yield`, then yields (exit 76) on turn 1.
    let go_yield = h.dir.join("go_yield");
    let marker = h.dir.join("coop_turn1_done");
    let script = format!(
        "if [ ! -f '{}' ]; then while [ ! -f '{}' ]; do sleep 0.02; done; touch '{}'; exit 76; else sleep 20; fi",
        marker.display(),
        go_yield.display(),
        marker.display()
    );
    let coop_id = h.submit(
        Who::Host,
        &["--exclusive", "--cooperative"],
        &["/bin/sh", "-c", &script],
    );
    h.wait_job_state(Who::Host, coop_id, "running");
    // Queue holder behind coop_id BEFORE turn 1 yields so holder takes the GPU next.
    let holder_id = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, holder_id, "queued");
    std::fs::write(&go_yield, b"").unwrap();
    h.wait_job_state(Who::Host, holder_id, "running");
    h.wait_job_state(Who::Host, coop_id, "queued");

    let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let coop = st.jobs.iter().find(|j| j.id == coop_id).unwrap();
    assert_eq!(coop.state, JobState::Queued);
    assert_eq!(coop.runs, 1);
    assert_eq!(coop.turn_receipts.len(), 1);
    assert_eq!(coop.turn_receipts[0].state, JobState::Yielded);
    assert_eq!(coop.turn_receipts[0].run, 1);

    // Both `gpu-run status` and `gpu-run status --live` show the yielded receipt AND the queued row!
    let status_text = jobs(&st, false, Listing::Recent).join("\n");
    assert!(status_text.contains("yielded"), "{status_text}");
    assert_eq!(
        status_text.matches(&coop.handle).count(),
        2,
        "status must list both the yielded turn receipt and the queued job: {status_text}"
    );
    let frame = live_frame(&st, false, &LivePrefs::default());
    let body_text = frame.body_rows.join("\n");
    assert!(body_text.contains("yielded"), "{body_text}");
    assert_eq!(
        body_text.matches(&coop.handle).count(),
        2,
        "live_frame must list both the yielded turn receipt and the queued job: {body_text}"
    );

    h.run_ok(Who::Host, &["cancel", &coop_id.to_string()]);
    h.run_ok(Who::Host, &["cancel", &holder_id.to_string()]);
}

#[test]
fn opsec_gate_blocks_non_opsec_jobs_on_untrusted_gpu_and_plugin_tabs_are_acl_isolated() {
    use gpu_arbiter::protocol::Status;

    let h = Harness::start("ext-opsec-tab", Opts::default());

    // Occupy the local GPU so external routing decisions are unambiguous.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // Open a provider connection with `watch_ui: true` so it receives UiWatchers push events.
    let writer = UnixStream::connect(h.sock(Who::Host)).unwrap();
    writer
        .set_read_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    let mut p = ProviderSession {
        reader: BufReader::new(writer.try_clone().unwrap()),
        writer,
    };
    p.send(&json!({
        "op": "external_provider",
        "provider": "vast",
        "watch_runners": ["opsec", "custom"],
        "watch_ui": true
    }));
    let hs = p.next(T).expect("handshake");
    assert_eq!(hs["ok"], true, "{hs}");
    let ui_init = p.until("initial ui_watchers false", |v| {
        v["event"] == "ui_watchers" && v["active"] == false
    });
    assert_eq!(ui_init["active"], false);

    // Connect a live WatchStatus stream -> provider immediately receives `ui_watchers { active: true }`!
    let mut watch_stream = UnixStream::connect(h.sock(Who::Host)).unwrap();
    watch_stream
        .write_all(b"{\"op\":\"watch_status\"}\n")
        .unwrap();
    let ui_on = p.until("ui_watchers true", |v| {
        v["event"] == "ui_watchers" && v["active"] == true
    });
    assert_eq!(ui_on["active"], true);

    // Register an UNTRUSTED external GPU allowing both `opsec` and `custom` runners, with machine RAM/billing.
    let mut reg_untrusted = reg_msg("vast-untrusted:0", 0, true);
    reg_untrusted["allowed_runners"] = json!(["opsec", "custom"]);
    reg_untrusted["trusted"] = json!(false);
    reg_untrusted["billing"] = json!({
        "account": "vast-main",
        "unit": "USD",
        "cost_per_hour": 2.40,
        "remaining_budget": 24.0,
        "spent": 0.85,
    });
    reg_untrusted["host_ram_total_bytes"] = json!(64u64 << 30);
    reg_untrusted["host_ram_used_bytes"] = json!(10u64 << 30);
    assert_eq!(p.cmd(&reg_untrusted)["ok"], true);

    // Non-OpSec custom-runner job MUST stay queued (blocked from untrusted GPU).
    let blocked_custom = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--runner",
            "custom",
            "--external-only",
        ],
        &["sleep", "5"],
    );
    // Explicit `--no-opsec` job on `opsec` runner MUST also stay queued (blocked from untrusted GPU).
    let blocked_no_opsec = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--runner",
            "opsec",
            "--no-opsec",
            "--external-only",
        ],
        &["sleep", "5"],
    );
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(h.job(Who::Host, blocked_custom)["state"], "queued");
    assert_eq!(h.job(Who::Host, blocked_no_opsec)["state"], "queued");

    // Explicit `--opsec` job IS admitted onto the untrusted GPU immediately!
    let mut opsec_req = lease_req(
        Some(ExecutionTarget {
            runner: Some("custom".into()),
            allow_local: false,
            allow_external: true,
            opsec: Some(true),
            ..Default::default()
        }),
        false,
    );
    opsec_req.label = Some("opsec-cleared-job".into());
    let mut opsec_lease = Lease::acquire(h.sock(Who::Host), opsec_req, |_| {}).expect("opsec lease");
    assert_eq!(
        opsec_lease.assignment.as_ref().unwrap().gpu_id,
        "vast-untrusted:0"
    );

    // Check `active_job_details` and machine fields appear in host status.
    let host_st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let gpu_v = host_st
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "vast-untrusted:0")
        .expect("untrusted gpu in host status");
    let billing = gpu_v.billing.as_ref().expect("billing present");
    assert_eq!(billing.account, "vast-main");
    assert_eq!(billing.unit, "USD");
    assert_eq!(billing.cost_per_hour, 2.40);
    assert_eq!(billing.spent, Some(0.85));
    assert_eq!(gpu_v.host_ram_total_bytes, Some(64u64 << 30));
    assert_eq!(gpu_v.active_job_details.len(), 1);
    assert_eq!(gpu_v.active_job_details[0].name, "opsec-cleared-job");
    assert!(gpu_v.active_job_details[0].opsec);

    // Publish a plugin UI tab scoped to host user only (`authorized_sides: ["self"]`).
    let tab_ack = p.cmd(&json!({
        "op": "update_plugin_tab",
        "tab_id": "custom-monitor",
        "title": "Vast Fleet",
        "authorized_sides": ["self"],
        "panel": ["fleet: 1 machine ($2.40/hr)"],
        "columns": [{"title": "HOST", "align": "left"}, {"title": "GPUS", "align": "right"}],
        "running_rows": [["vast-inst-42", "1"]],
        "body_rows": [],
        "warnings": []
    }));
    assert_eq!(tab_ack["ok"], true, "{tab_ack}");

    // Host sees the plugin tab; container (`nointernet`) sees ZERO plugin tabs!
    let host_st2: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    assert_eq!(host_st2.plugin_tabs.len(), 1);
    assert_eq!(host_st2.plugin_tabs[0].tab_id, "custom-monitor");
    assert_eq!(host_st2.plugin_tabs[0].title, "Vast Fleet");
    let cont_st: Status = serde_json::from_value(h.status(Who::Cont)).unwrap();
    assert!(
        cont_st.plugin_tabs.is_empty(),
        "container must never see host plugin tabs: {:?}",
        cont_st.plugin_tabs
    );

    // Register a TRUSTED external GPU (`trusted: true`, unmetered `billing: null`) -> blocked_custom is admitted!
    let mut reg_trusted = reg_msg("hetzner-trusted:0", 0, true);
    reg_trusted["provider"] = json!("hetzner");
    reg_trusted["instance_id"] = json!("hz-1");
    reg_trusted["allowed_runners"] = json!(["custom"]);
    reg_trusted["trusted"] = json!(true);
    reg_trusted["billing"] = serde_json::Value::Null;
    assert_eq!(p.cmd(&reg_trusted)["ok"], true);
    h.wait_job_state(Who::Host, blocked_custom, "running");
    assert_eq!(
        h.job(Who::Host, blocked_custom)["assigned_gpu"],
        "hetzner-trusted:0"
    );

    // Drop the live watch stream -> provider receives `ui_watchers { active: false }`!
    drop(watch_stream);
    let ui_off = p.until("ui_watchers false", |v| {
        v["event"] == "ui_watchers" && v["active"] == false
    });
    assert_eq!(ui_off["active"], false);

    // Release opsec lease and disconnect provider -> fail-closed clears plugin tab immediately!
    opsec_lease.release();
    drop(p);
    let deadline = Instant::now() + T;
    loop {
        let st_after: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        if st_after.plugin_tabs.is_empty() && st_after.external_gpus.is_empty() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "disconnect must fail-closed clear plugin tabs and GPUs"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    h.run_ok(Who::Host, &["cancel", &blocked_custom.to_string()]);
    h.run_ok(Who::Host, &["cancel", &blocked_no_opsec.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn opsec_scheduled_jobs_populate_json_cli_table_and_live_tui_opsec_column() {
    use gpu_arbiter::live_config::{reconcile_columns, ColId, ColumnPref, LivePrefs};
    use gpu_arbiter::protocol::Status;
    use gpu_arbiter::status_view;

    let h = Harness::start("ext-opsec-ui", Opts::default());

    // Occupy the local GPU with a plain non-OpSec job so subsequent submissions stay queued and inspectable.
    let plain_id = h.submit(Who::Host, &["--exclusive", "--name", "plain-local"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, plain_id, "running");

    // Submit OpSec jobs via `--opsec`, `--opsec --gpu-id local`, `--runner opsec --external-only`, and `--no-opsec`.
    let opsec_auto_id = h.submit(
        Who::Host,
        &["--exclusive", "--opsec", "--name", "opsec-auto"],
        &["sleep", "5"],
    );
    let opsec_local_id = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--opsec",
            "--gpu-id",
            "local",
            "--name",
            "opsec-local",
        ],
        &["sleep", "5"],
    );
    let opsec_runner_id = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--runner",
            "opsec",
            "--external-only",
            "--name",
            "opsec-runner",
        ],
        &["sleep", "5"],
    );
    let no_opsec_id = h.submit(
        Who::Host,
        &["--exclusive", "--no-opsec", "--name", "no-opsec"],
        &["sleep", "5"],
    );

    h.wait_job_state(Who::Host, opsec_auto_id, "queued");
    h.wait_job_state(Who::Host, opsec_local_id, "queued");
    h.wait_job_state(Who::Host, opsec_runner_id, "queued");
    h.wait_job_state(Who::Host, no_opsec_id, "queued");

    // 1. JSON status (`gpu-run status --json`) includes `execution_target` for OpSec/no-opsec and omits it for plain.
    let raw_status = h.status(Who::Host);
    let find_raw = |id: u64| -> &Value {
        raw_status["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|j| j["id"].as_u64() == Some(id))
            .unwrap()
    };
    assert!(find_raw(plain_id).get("execution_target").is_none());
    assert_eq!(find_raw(opsec_auto_id)["execution_target"]["opsec"], true);
    assert_eq!(find_raw(opsec_auto_id)["execution_target"]["runner"], "opsec");
    assert_eq!(find_raw(opsec_local_id)["execution_target"]["opsec"], true);
    assert_eq!(find_raw(opsec_local_id)["execution_target"]["allow_external"], false);
    assert_eq!(find_raw(opsec_local_id)["execution_target"]["gpu_id"], "local");
    assert_eq!(find_raw(opsec_runner_id)["execution_target"]["runner"], "opsec");
    assert_eq!(find_raw(no_opsec_id)["execution_target"]["opsec"], false);

    // 2. CLI `gpu-run status` table populates OPSEC column accurately.
    let cli_out = h.run_ok(Who::Host, &["status"]);
    assert!(cli_out.contains("OPSEC"), "{cli_out}");
    let status: Status = serde_json::from_value(raw_status).unwrap();

    let cell = |frame: &status_view::LiveFrame, key: status_view::RowKey| -> String {
        let (_, s, e) = frame
            .column_spans
            .iter()
            .copied()
            .find(|(id, _, _)| *id == ColId::Opsec)
            .expect("Opsec span");
        let line = frame
            .running_keys
            .iter()
            .zip(&frame.running_rows)
            .chain(frame.body_keys.iter().zip(&frame.body_rows))
            .find(|(k, _)| **k == key)
            .map(|(_, l)| l.as_str())
            .expect("row present");
        line.get(s..e.min(line.len())).unwrap_or("").trim().to_string()
    };

    // Full mode TUI frame: OPSEC always renders `yes` / `no`.
    let full_frame = status_view::live_frame(&status, false, &LivePrefs::default());
    assert_eq!(cell(&full_frame, status_view::RowKey::Own(plain_id)), "no");
    assert_eq!(cell(&full_frame, status_view::RowKey::Own(opsec_auto_id)), "yes");
    assert_eq!(cell(&full_frame, status_view::RowKey::Own(opsec_local_id)), "yes");
    assert_eq!(cell(&full_frame, status_view::RowKey::Own(opsec_runner_id)), "yes");
    assert_eq!(cell(&full_frame, status_view::RowKey::Own(no_opsec_id)), "no");

    // Short mode TUI frame reconciled from a pre-Provider legacy `live.json` still renders `yes` / `no`.
    let mut legacy_cols: Vec<ColumnPref> = ColId::ALL
        .iter()
        .copied()
        .filter(|id| !matches!(id, ColId::Provider | ColId::GpuModel | ColId::Opsec))
        .map(|id| ColumnPref {
            id,
            enabled: true,
            short: true,
        })
        .collect();
    reconcile_columns(&mut legacy_cols);
    let short_frame = status_view::live_frame(
        &status,
        false,
        &LivePrefs {
            columns: legacy_cols,
            layouts: Default::default(),
            colors: true,
        },
    );
    assert_eq!(cell(&short_frame, status_view::RowKey::Own(plain_id)), "no");
    assert_eq!(cell(&short_frame, status_view::RowKey::Own(opsec_auto_id)), "yes");
    assert_eq!(cell(&short_frame, status_view::RowKey::Own(opsec_local_id)), "yes");
    assert_eq!(cell(&short_frame, status_view::RowKey::Own(opsec_runner_id)), "yes");
    assert_eq!(cell(&short_frame, status_view::RowKey::Own(no_opsec_id)), "no");

    for id in [opsec_auto_id, opsec_local_id, opsec_runner_id, no_opsec_id, plain_id] {
        h.run_ok(Who::Host, &["cancel", &id.to_string()]);
    }
}

#[test]
fn verify_on_release_gates_warm_job_switch_through_cleaning_state_without_race() {
    use gpu_arbiter::protocol::{ExternalGpuState, Status};

    let h = Harness::start("ext-cleaning-gate", Opts::default());

    // Keep the local GPU busy so external-only / opsec jobs target only the rented GPU.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    let mut reg = reg_msg("colab-clean:0", 0, true);
    reg["provider"] = json!("colab");
    reg["instance_id"] = json!("g4-clean");
    reg["verify_on_release"] = json!(true);
    assert_eq!(p.cmd(&reg)["ok"], true);

    // Submit Job 1 + Job 2 (external-only OpSec jobs). Job 1 runs on colab-clean:0; Job 2 waits.
    let job1 = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--opsec", "--external-only"],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job1, "running");
    let job2 = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--opsec", "--external-only"],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job2, "queued");
    assert_eq!(h.job(Who::Host, job1)["assigned_gpu"], "colab-clean:0");

    // Push live NVML metrics so we also verify state-only updates do not wipe them.
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "colab-clean:0",
            "gpu_util_pct": 91,
            "mem_util_pct": 44,
            "sm_clock_mhz": 2550,
            "throttle_reasons": 0x04u64,
            "energy_mj": 50_000u64,
        }))["ok"],
        true
    );

    // Cancel Job 1 abruptly -> provider gets JobReleased AND GPU atomically enters `cleaning`,
    // blocking Job 2 from racing NVML teardown verification!
    h.run_ok(Who::Host, &["cancel", &job1.to_string()]);
    let rel1 = p.until("job1 released", |v| v["event"] == "job_released");
    assert_eq!(rel1["gpu_id"], "colab-clean:0");
    assert_eq!(rel1["gpu_state"], "cleaning");

    let st_cleaning: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let gpu = st_cleaning
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-clean:0")
        .expect("colab-clean:0 present");
    assert_eq!(gpu.state, ExternalGpuState::Cleaning);
    assert_eq!(gpu.gpu_util_pct, Some(91));
    assert_eq!(gpu.sm_clock_mhz, Some(2550));
    let j2_waiting = st_cleaning
        .jobs
        .iter()
        .find(|j| j.id == job2)
        .expect("job2 present");
    assert_eq!(j2_waiting.state, gpu_arbiter::protocol::JobState::Queued);
    assert!(
        j2_waiting
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("cleaning")),
        "expected cleaning wait reason, got {:?}",
        j2_waiting.reason
    );

    // Provider finishes NVML teardown verification cleanly and sends a state-only Ready update:
    // live NVML telemetry stays intact AND Job 2 immediately admits warm onto colab-clean:0!
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "colab-clean:0",
            "state": "ready",
        }))["ok"],
        true
    );
    h.wait_job_state(Who::Host, job2, "running");
    assert_eq!(h.job(Who::Host, job2)["assigned_gpu"], "colab-clean:0");
    let st_ready: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let gpu_ready = st_ready
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-clean:0")
        .unwrap();
    assert_eq!(gpu_ready.state, ExternalGpuState::Ready);
    assert_eq!(
        gpu_ready.gpu_util_pct,
        Some(91),
        "state-only update must preserve previous live NVML telemetry"
    );

    // Dirty teardown path: submit Job 3, cancel Job 2 -> GPU enters `cleaning`, provider detects
    // dirty VRAM and marks `unhealthy` + `unregister_gpu` -> Job 3 never falsely starts on it!
    let job3 = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--opsec", "--external-only"],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job3, "queued");
    h.run_ok(Who::Host, &["cancel", &job2.to_string()]);
    let rel2 = p.until("job2 released", |v| v["event"] == "job_released");
    assert_eq!(rel2["gpu_state"], "cleaning");
    assert_eq!(h.job(Who::Host, job3)["state"], "queued");
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "colab-clean:0",
            "state": "unhealthy",
            "note": "dirty NVML teardown",
        }))["ok"],
        true
    );
    assert_eq!(
        p.cmd(&json!({
            "op": "unregister_gpu",
            "gpu_id": "colab-clean:0",
            "reason": "dirty NVML teardown",
        }))["ok"],
        true
    );
    assert_eq!(h.job(Who::Host, job3)["state"], "queued");
    assert_eq!(h.job(Who::Host, job3)["runs"], 0);

    h.run_ok(Who::Host, &["cancel", &job3.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn gpu_class_arch_and_exclusive_vram_affinity_routes_across_local_and_external_without_stalling_local() {
    use gpu_arbiter::protocol::{Status, Telemetry};

    let h = Harness::start(
        "ext-affinity",
        Opts {
            gpu_total_mib: Some(32 * 1024),
            ..Default::default()
        },
    );
    // Emulate papa's local 32 GiB RTX 5090 (sm_120, 170 SMs).
    std::fs::write(h.gpu_dir.join("name"), "NVIDIA GeForce RTX 5090").unwrap();
    std::fs::write(h.gpu_dir.join("compute_cap"), "12.0").unwrap();
    std::fs::write(h.gpu_dir.join("sm_count"), "170").unwrap();

    // Wait until gpu-switch reads the updated RTX 5090 hardware profile from NVML.
    let deadline = Instant::now() + T;
    loop {
        let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        if matches!(&st.card, Telemetry::Read(c) if c.gpu_class.as_deref() == Some("rtx_5090")) {
            break;
        }
        assert!(Instant::now() < deadline, "mock NVML did not publish RTX 5090 profile");
        std::thread::sleep(Duration::from_millis(50));
    }

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);

    // Register 3 diverse remote GPUs:
    // 1. 16 GiB RTX 5080 (sm_120, 84 SMs) -> too little VRAM for 20G/48G jobs
    let mut rtx5080 = reg_msg("vast-5080:0", 0, true);
    rtx5080["instance_id"] = json!("5080-host");
    rtx5080["name"] = json!("NVIDIA GeForce RTX 5080");
    rtx5080["compute_cap"] = json!([12, 0]);
    rtx5080["sm_count"] = json!(84);
    rtx5080["vram_total_bytes"] = json!(16u64 << 30);
    assert_eq!(p.cmd(&rtx5080)["ok"], true);

    // 2. 180 GiB B200 (sm_100, 148 SMs) -> wrong ISA for sm_120 jobs
    let mut b200 = reg_msg("nebius-b200:0", 0, true);
    b200["provider"] = json!("nebius");
    b200["instance_id"] = json!("b200-host");
    b200["name"] = json!("NVIDIA B200");
    b200["compute_cap"] = json!([10, 0]);
    b200["sm_count"] = json!(148);
    b200["vram_total_bytes"] = json!(180u64 << 30);
    assert_eq!(p.cmd(&b200)["ok"], true);

    // 3. 96 GiB RTX PRO 6000 (sm_120, 188 SMs) -> matches sm_120 + >= 48 GiB!
    let mut pro6000 = reg_msg("colab-g4:0", 0, true);
    pro6000["provider"] = json!("colab");
    pro6000["instance_id"] = json!("g4");
    pro6000["name"] = json!("NVIDIA RTX PRO 6000 Blackwell Server Edition");
    pro6000["compute_cap"] = json!([12, 0]);
    pro6000["sm_count"] = json!(188);
    pro6000["vram_total_bytes"] = json!(96u64 << 30);
    assert_eq!(p.cmd(&pro6000)["ok"], true);

    // Job 1: Exclusive 48 GiB sm_120 OpSec job (allow_local=true, allow_external=true).
    // Must skip 32 GiB local RTX 5090, 16 GiB RTX 5080, and sm_100 B200, and run on colab-g4:0!
    let job_48g = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--vram",
            "48G",
            "--arch",
            "sm_120a",
            "--category",
            "test",
            "--opsec",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job_48g, "running");
    assert_eq!(h.job(Who::Host, job_48g)["assigned_gpu"], "colab-g4:0");

    // Job 2: Another 48 GiB rtx_pro_6000 job (allow_local=true, allow_external=true) queues because
    // colab-g4:0 is busy AND local RTX 5090 is incompatible (both class and VRAM).
    let job_pro_wait = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--vram",
            "48G",
            "--gpu-class",
            "rtx_pro_6000",
            "--category",
            "test",
            "--opsec",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job_pro_wait, "queued");

    // Job 3: Exclusive 20 GiB job allowing rtx_5090 or rtx_pro_6000 submitted AFTER job_pro_wait.
    // Must NOT be head-of-line stalled by job_pro_wait, must skip 16 GiB RTX 5080 and B200,
    // and must immediately run on the free local 32 GiB RTX 5090!
    let job_20g = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--vram",
            "20G",
            "--gpu-class",
            "rtx_5090,rtx_pro_6000",
            "--category",
            "test",
            "--opsec",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job_20g, "running");
    assert_eq!(h.job(Who::Host, job_20g)["assigned_gpu"], "local");
    assert_eq!(h.job(Who::Host, job_pro_wait)["state"], "queued");

    // Local-only job requiring 48 GiB on 32 GiB RTX 5090 reports clear local incompatibility.
    let job_local_too_big = h.submit(
        Who::Host,
        &["--exclusive", "--vram", "48G", "--gpu-id", "local"],
        &["sleep", "5"],
    );
    h.wait_job_state(Who::Host, job_local_too_big, "queued");
    let reason = h.job(Who::Host, job_local_too_big)["reason"]
        .as_str()
        .unwrap_or("")
        .to_string();
    assert!(
        reason.contains("local GPU incompatible") && reason.contains("VRAM"),
        "expected local VRAM incompatibility reason, got {reason:?}"
    );

    for id in [job_48g, job_pro_wait, job_20g, job_local_too_big] {
        h.run_ok(Who::Host, &["cancel", &id.to_string()]);
    }
}

#[test]
fn metered_billing_budget_gate_and_shared_account_runway_block_overbudget_jobs() {
    use gpu_arbiter::protocol::Status;

    let h = Harness::start("ext-budget-gate", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);

    // Colab machine burning 12.0 CU/hr with 6.0 CU remaining => 1800 s (30m) max runway.
    let mut g4_a = reg_msg("colab-g4a:0", 0, true);
    g4_a["provider"] = json!("colab");
    g4_a["instance_id"] = json!("g4a");
    g4_a["name"] = json!("NVIDIA RTX PRO 6000 Blackwell");
    g4_a["compute_cap"] = json!([12, 0]);
    g4_a["vram_total_bytes"] = json!(96u64 << 30);
    g4_a["billing"] = json!({
        "account": "acc_sirati_taiwan",
        "unit": "CU",
        "cost_per_hour": 12.0,
        "remaining_budget": 6.0,
        "spent": 4.0,
    });
    assert_eq!(p.cmd(&g4_a)["ok"], true);

    // 3600 s job exceeds 1800 s remaining runway -> MUST NOT run on colab-g4a:0!
    let too_long = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--expected-secs",
            "3600",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    std::thread::sleep(Duration::from_millis(250));
    let long_j = h.job(Who::Host, too_long);
    assert_eq!(long_j["state"], "queued");
    assert!(
        long_j["reason"]
            .as_str()
            .is_some_and(|r| r.contains("remaining budget") && r.contains("acc_sirati_taiwan")),
        "expected budget wait reason, got {:?}",
        long_j["reason"]
    );

    // 900 s job fits inside 1800 s runway -> immediately admitted onto colab-g4a:0!
    let fits = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--expected-secs",
            "900",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, fits, "running");
    assert_eq!(h.job(Who::Host, fits)["assigned_gpu"], "colab-g4a:0");

    // Register a SECOND machine on the SAME (colab, acc_sirati_taiwan, CU) account at 12.0 CU/hr.
    // Total burn rate doubles to 24.0 CU/hr => shared runway drops from 1800 s to 900 s!
    let mut g4_b = g4_a.clone();
    g4_b["gpu_id"] = json!("colab-g4b:0");
    g4_b["instance_id"] = json!("g4b");
    assert_eq!(p.cmd(&g4_b)["ok"], true);

    let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let view_b = st
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-g4b:0")
        .expect("colab-g4b:0 present");
    let rem = view_b.max_runtime_remaining_secs.expect("runway computed");
    assert!((rem - 900.0).abs() < 1.0, "expected ~900 s shared runway, got {rem}");

    // Now a 1200 s job exceeds the 900 s shared runway -> stays queued even though colab-g4b:0 is idle!
    let over_shared = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--expected-secs",
            "1200",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(h.job(Who::Host, over_shared)["state"], "queued");

    // Register an owned, trusted, unmetered remote machine (billing: null, allowed_runners: ["*"]):
    // 1) Immediately unblocks the waiting 3600 s OpSec job (`too_long`) that Colab's budget couldn't fit!
    let mut owned = reg_msg("lan-box2:0", 0, false);
    owned["provider"] = json!("owned");
    owned["instance_id"] = json!("lan-box2");
    owned["trusted"] = json!(true);
    owned["billing"] = serde_json::Value::Null;
    owned["allowed_runners"] = json!(["*"]);
    assert_eq!(p.cmd(&owned)["ok"], true);
    h.wait_job_state(Who::Host, too_long, "running");
    assert_eq!(h.job(Who::Host, too_long)["assigned_gpu"], "lan-box2:0");

    // 2) Cancel the earlier OpSec waiters and confirm a non-OpSec 3600 s job ALSO runs immediately
    //    on the trusted unmetered machine!
    h.run_ok(Who::Host, &["cancel", &over_shared.to_string()]);
    h.run_ok(Who::Host, &["cancel", &too_long.to_string()]);
    h.wait_job_state(Who::Host, too_long, "cancelled");

    let non_opsec = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--expected-secs",
            "3600",
            "--no-opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, non_opsec, "running");
    assert_eq!(h.job(Who::Host, non_opsec)["assigned_gpu"], "lan-box2:0");

    for id in [fits, non_opsec, local_hold] {
        h.run_ok(Who::Host, &["cancel", &id.to_string()]);
    }
}

#[test]
fn remote_gpu_processes_populate_own_job_and_native_status_panel() {
    use gpu_arbiter::protocol::Status;
    use gpu_arbiter::status_view::panel;

    let h = Harness::start("ext-procs-panel", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    let mut reg = reg_msg("colab-proc:0", 0, true);
    reg["provider"] = json!("colab");
    reg["instance_id"] = json!("proc-host");
    reg["name"] = json!("NVIDIA RTX PRO 6000 Blackwell");
    reg["compute_cap"] = json!([12, 0]);
    reg["vram_total_bytes"] = json!(96u64 << 30);
    reg["host_ram_total_bytes"] = json!(167u64 << 30);
    reg["billing"] = json!({
        "account": "acc_sirati_taiwan",
        "unit": "CU",
        "cost_per_hour": 13.08,
        "remaining_budget": 142.5,
        "spent": 6.54,
    });
    assert_eq!(p.cmd(&reg)["ok"], true);

    let job_id = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--name",
            "avikernel_g4",
            "--expected-secs",
            "600",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job_id, "running");
    let handle = h.job(Who::Host, job_id)["handle"].as_str().unwrap().to_string();

    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "colab-proc:0",
            "gpu_util_pct": 94,
            "mem_util_pct": 62,
            "vram_used_bytes": 24u64 << 30,
            "power_watts": 285.0,
            "power_limit_watts": 300.0,
            "temp_c": 63,
            "sm_clock_mhz": 2550,
            "throttle_reasons": 0x04u64,
            "energy_mj": 250_000u64,
            "host_ram_used_bytes": 20u64 << 30,
            "processes": [{
                "pid": 88421,
                "vram_bytes": 23u64 << 30,
                "ram_bytes": 12u64 << 30,
                "cpu_cores": 4.0,
                "sm_util_pct": 94,
                "mem_util_pct": 62,
                "job_handle": handle,
                "name": "ro-worker",
            }],
        }))["ok"],
        true
    );

    let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let j = st.jobs.iter().find(|j| j.id == job_id).expect("remote job");
    assert_eq!(j.gpu_processes.len(), 1);
    assert_eq!(j.gpu_processes[0].pid, 88421);
    assert_eq!(j.gpu_processes[0].memory_mib, Some(23 * 1024));
    assert_eq!(j.host_memory_used_bytes, Some(12u64 << 30));
    assert_eq!(j.cpu_cores, Some(4.0));

    let rendered = panel(&st).join("\n");
    assert!(rendered.contains("sirati_taiwan") && rendered.contains("13.08 CU/hr") && rendered.contains("142.50 CU"), "{rendered}");
    assert!(rendered.contains("colab-1:0") && rendered.contains("RTX PRO 6000") && rendered.contains("Google Colab"), "{rendered}");
    assert!(!rendered.contains("colab-proc:0"), "raw gpu_id must stay in tooltip:\n{rendered}");
    assert!(rendered.contains("88421") && rendered.contains("23552 MiB") && rendered.contains("avikernel_g4"), "{rendered}");
    assert!(rendered.contains("1024 MiB"), "expected 1024 MiB other remainder under remote GPU:\n{rendered}");

    h.run_ok(Who::Host, &["cancel", &job_id.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn secondary_queue_bidirectional_relay_report_job_event_and_job_signal() {
    use gpu_arbiter::protocol::{AlertKind, ExternalGpuState, JobState, Status};

    let h = Harness::start("ext-relay", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    let mut reg = reg_msg("colab-relay:0", 0, true);
    reg["provider"] = json!("colab");
    reg["instance_id"] = json!("relay-host");
    assert_eq!(p.cmd(&reg)["ok"], true);

    // 1. Primary cancel pushes ProviderEvent::JobSignal { signal: "cancel" } immediately to secondary queue!
    let job1 = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--opsec", "--external-only"],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job1, "running");
    let h1 = h.job(Who::Host, job1)["handle"].as_str().unwrap().to_string();
    h.run_ok(Who::Host, &["cancel", &job1.to_string()]);
    let sig_ev = p.until("job_signal cancel", |v| v["event"] == "job_signal");
    assert_eq!(sig_ev["gpu_id"], "colab-relay:0");
    assert_eq!(sig_ev["handle"], h1);
    assert_eq!(sig_ev["signal"], "cancel");
    let _ = p.until("job1 released", |v| v["event"] == "job_released");

    // 2. Secondary queue relays `alert` + autonomous `preempted` with atomic `gpu_state: "cleaning"`.
    let job2 = h.submit(
        Who::Host,
        &["--exclusive", "--category", "test", "--opsec", "--external-only"],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job2, "running");
    let h2 = h.job(Who::Host, job2)["handle"].as_str().unwrap().to_string();

    assert_eq!(
        p.cmd(&json!({
            "op": "report_job_event",
            "gpu_id": "colab-relay:0",
            "handle": h2,
            "action": "alert",
            "reason": "PCIe link downgraded to Gen3",
        }))["ok"],
        true
    );
    let st_alert: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let j2 = st_alert.jobs.iter().find(|j| j.id == job2).unwrap();
    assert!(
        j2.alerts
            .iter()
            .any(|a| a.kind == AlertKind::RemoteAlert && a.text.contains("PCIe link downgraded")),
        "expected RemoteAlert, got {:?}",
        j2.alerts
    );

    // Autonomous remote preemption: sets gpu_state -> cleaning atomically, yields local runner,
    // records Preempted turn receipt, and re-queues job2 without losing its ID!
    assert_eq!(
        p.cmd(&json!({
            "op": "report_job_event",
            "gpu_id": "colab-relay:0",
            "handle": h2,
            "action": "preempted",
            "reason": "Colab spot eviction warning",
            "gpu_state": "cleaning",
        }))["ok"],
        true
    );
    h.wait_job_state(Who::Host, job2, "queued");
    let st_preempt: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let gpu = st_preempt
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-relay:0")
        .unwrap();
    assert_eq!(gpu.state, ExternalGpuState::Cleaning);
    let j2_after = st_preempt.jobs.iter().find(|j| j.id == job2).unwrap();
    assert_eq!(j2_after.state, JobState::Queued);
    assert!(
        j2_after
            .turn_receipts
            .iter()
            .any(|r| r.state == JobState::Preempted),
        "expected preempted receipt, got {:?}",
        j2_after.turn_receipts
    );

    h.run_ok(Who::Host, &["cancel", &job2.to_string()]);
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn provider_sdk_session_and_query_demand_cover_v2_lifecycle() {
    use gpu_arbiter::protocol::Status;
    use gpu_switch_provider::{
        format_gpu_id, query_demand, ExternalGpuProcess, ExternalGpuRegistration, ExternalGpuState,
        ExternalGpuTelemetryUpdate, MachineBilling, ProviderError, ProviderSession as SdkSession,
        ProviderSessionConfig,
    };

    let h = Harness::start("ext-sdk-session", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let cfg = ProviderSessionConfig::new(h.sock(Who::Host), "opsec")
            .watch_opsec()
            .enforce_untrusted_registrations(true);
        let (session, mut _events) = SdkSession::connect(cfg).await.expect("connect v2 sdk");
        assert!(session.is_alive());

        // Fail-closed client-side guard rejects trusted=true and wildcard runner on untrusted daemon.
        let bad_trusted = ExternalGpuRegistration::trusted_host(
            format_gpu_id("gcp", "bad-trusted", 0),
            "gcp",
            "bad-trusted",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            json!({"transport": "outbound_phone_home"}),
        );
        assert!(matches!(
            session.register_gpu(&bad_trusted).await,
            Err(ProviderError::InvalidRegistration(_))
        ));

        let mut bad_wildcard = ExternalGpuRegistration::untrusted_opsec(
            format_gpu_id("gcp", "bad-wild", 0),
            "gcp",
            "bad-wild",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            json!({"transport": "outbound_phone_home"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        bad_wildcard.allowed_runners = vec!["*".into()];
        assert!(matches!(
            session.register_gpu(&bad_wildcard).await,
            Err(ProviderError::InvalidRegistration(_))
        ));

        let bad_no_owner = ExternalGpuRegistration::untrusted_opsec(
            format_gpu_id("gcp", "bad-no-owner", 0),
            "gcp",
            "bad-no-owner",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            json!({"transport": "outbound_phone_home"}),
        );
        assert!(matches!(
            session.register_gpu(&bad_no_owner).await,
            Err(ProviderError::InvalidRegistration(_))
        ));

        // Submit an external-only B200 job before any B200 exists -> demand carries requested_gpu_classes=["b200"].
        let job_b200 = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--vram",
                "120G",
                "--gpu-class",
                "b200",
                "--expected-secs",
                "900",
                "--opsec",
                "--external-only",
            ],
            &["sleep", "30"],
        );
        h.wait_job_state(Who::Host, job_b200, "queued");

        let mut demand_rx = session.demand_watch();
        tokio::time::timeout(T, async {
            loop {
                if let Some(d) = demand_rx.borrow().clone() {
                    if d.eligible_queued == 1
                        && d.requested_gpu_classes == vec!["b200".to_string()]
                        && d.max_vram_bytes >= (120u64 << 30)
                        && d.max_expected_runtime_secs == Some(900)
                    {
                        break;
                    }
                }
                demand_rx.changed().await.expect("demand watch open");
            }
        })
        .await
        .expect("push demand with requested_gpu_classes");

        let one_shot = query_demand(h.sock(Who::Host), &["opsec".into()])
            .await
            .expect("query_demand");
        assert_eq!(one_shot.eligible_queued, 1);
        assert_eq!(one_shot.requested_gpu_classes, vec!["b200".to_string()]);
        assert_eq!(one_shot.max_expected_runtime_secs, Some(900));

        // Register a matching B200 via the SDK and push full v2 telemetry + safely truncated UTF-8 note.
        let gpu_id = format_gpu_id("gcp", "a4-vm-1", 0);
        let reg = ExternalGpuRegistration::untrusted_opsec(
            gpu_id.clone(),
            "gcp",
            "a4-vm-1",
            0,
            "NVIDIA B200",
            [10, 0],
            180u64 << 30,
            json!({"transport": "outbound_phone_home", "zone": "us-central1-a"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
        .with_billing(Some(MachineBilling {
            account: "gcp:us-central1-a".into(),
            unit: "USD".into(),
            cost_per_hour: 4.50,
            remaining_budget: Some(50.0),
            spent: Some(1.25),
        }))
        .with_host_ram(Some(256u64 << 30), Some(32u64 << 30));
        session.register_gpu(&reg).await.expect("register b200");

        h.wait_job_state(Who::Host, job_b200, "running");
        let handle = h.job(Who::Host, job_b200)["handle"]
            .as_str()
            .unwrap()
            .to_string();

        let telem = ExternalGpuTelemetryUpdate::for_gpu(&gpu_id)
            .with_state(ExternalGpuState::Ready)
            .with_utilization(Some(97), Some(71))
            .with_vram_used(110u64 << 30)
            .with_power(Some(680.0), Some(700.0))
            .with_temp_c(64)
            .with_sm_clock_mhz(1965)
            .with_energy_mj(512_000)
            .with_processes(vec![ExternalGpuProcess {
                pid: 4242,
                vram_bytes: Some(108u64 << 30),
                ram_bytes: Some(24u64 << 30),
                cpu_cores: Some(8.0),
                sm_util_pct: Some(97),
                mem_util_pct: Some(71),
                job_handle: Some(handle),
                name: Some("train".into()),
            }])
            .with_note("ü".repeat(200));
        session
            .update_gpu_telemetry(&telem)
            .await
            .expect("telemetry update");

        let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let view = st
            .external_gpus
            .iter()
            .find(|g| g.gpu_id == gpu_id)
            .expect("b200 in status");
        assert_eq!(view.gpu_class, "b200");
        assert_eq!(view.sm_clock_mhz, Some(1965));
        assert_eq!(view.processes.len(), 1);
        assert!(view.note.as_deref().unwrap().len() <= 256);

        h.run_ok(Who::Host, &["cancel", &job_b200.to_string()]);
        h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    });
}

#[test]
fn provider_hub_routes_multiple_backends_verifies_cleaning_and_resyncs_across_switch_restart() {
    use gpu_arbiter::protocol::Status;
    use gpu_switch_provider::{
        format_gpu_id, BoxFuture, ExternalGpuBackend, ExternalGpuRegistration, ExternalGpuState,
        ExternalJobSignal, JobAssignedEvent, JobReleasedEvent, JobSignalEvent, ProviderError,
        ProviderHub, ProviderHubConfig, ProviderSessionConfig, QueueDemand,
    };

    struct MockBackend {
        name: String,
        authoritative_slots: Option<Mutex<Vec<ExternalGpuRegistration>>>,
        summary: String,
        assigned: Mutex<Vec<JobAssignedEvent>>,
        released: Mutex<Vec<JobReleasedEvent>>,
        signals: Mutex<Vec<JobSignalEvent>>,
        demands: Mutex<Vec<QueueDemand>>,
        conn_transitions: Mutex<Vec<bool>>,
    }

    impl MockBackend {
        fn new(name: &str, authoritative: Option<Vec<ExternalGpuRegistration>>, summary: &str) -> Arc<Self> {
            Arc::new(Self {
                name: name.into(),
                authoritative_slots: authoritative.map(Mutex::new),
                summary: summary.into(),
                assigned: Mutex::new(Vec::new()),
                released: Mutex::new(Vec::new()),
                signals: Mutex::new(Vec::new()),
                demands: Mutex::new(Vec::new()),
                conn_transitions: Mutex::new(Vec::new()),
            })
        }
    }

    impl ExternalGpuBackend for MockBackend {
        fn provider_name(&self) -> &str {
            &self.name
        }

        fn snapshot_registrations(&self) -> BoxFuture<'_, Option<Vec<ExternalGpuRegistration>>> {
            let snap = self
                .authoritative_slots
                .as_ref()
                .map(|m| m.lock().unwrap().clone());
            Box::pin(async move { snap })
        }

        fn status_summary(&self) -> BoxFuture<'_, Option<String>> {
            let s = self.summary.clone();
            Box::pin(async move { Some(s) })
        }

        fn on_job_assigned(&self, event: JobAssignedEvent) -> BoxFuture<'_, ()> {
            self.assigned.lock().unwrap().push(event);
            Box::pin(async {})
        }

        fn on_job_released(&self, event: JobReleasedEvent) -> BoxFuture<'_, Option<ExternalGpuState>> {
            let next = (event.gpu_state == ExternalGpuState::Cleaning)
                .then_some(ExternalGpuState::Ready);
            self.released.lock().unwrap().push(event);
            Box::pin(async move { next })
        }

        fn on_job_signal(&self, event: JobSignalEvent) -> BoxFuture<'_, ()> {
            self.signals.lock().unwrap().push(event);
            Box::pin(async {})
        }

        fn on_demand(&self, demand: QueueDemand) -> BoxFuture<'_, ()> {
            self.demands.lock().unwrap().push(demand);
            Box::pin(async {})
        }

        fn on_connection_state(&self, connected: bool) -> BoxFuture<'_, ()> {
            self.conn_transitions.lock().unwrap().push(connected);
            Box::pin(async {})
        }
    }

    let mut h = Harness::start("ext-sdk-hub", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let colab_gpu_1 = format_gpu_id("colab", "g4-old", 0);
    let colab_reg_1 = ExternalGpuRegistration::untrusted_opsec(
        colab_gpu_1.clone(),
        "colab",
        "g4-old",
        0,
        "NVIDIA RTX PRO 6000 Blackwell",
        [12, 0],
        96u64 << 30,
        json!({"transport": "single_ssh"}),
    )
    .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
    .with_verify_on_release(true);

    let gcp_gpu_1 = format_gpu_id("gcp", "a4-dyn", 0);
    let gcp_reg_1 = ExternalGpuRegistration::untrusted_opsec(
        gcp_gpu_1.clone(),
        "gcp",
        "a4-dyn",
        0,
        "NVIDIA B200",
        [10, 0],
        180u64 << 30,
        json!({"transport": "outbound_phone_home"}),
    )
    .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
    .with_verify_on_release(false);

    let colab_backend = MockBackend::new("colab", Some(vec![colab_reg_1]), "1 G4 warm");
    let gcp_backend = MockBackend::new("gcp", None, "1 A4 ready");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let hub_cfg = ProviderHubConfig::new(
            ProviderSessionConfig::new(h.sock(Who::Host), "opsec")
                .watch_opsec()
                .enforce_untrusted_registrations(true),
        )
        .reconnect_backoff(Duration::from_millis(50), Duration::from_millis(200));

        let mut hub = ProviderHub::new(hub_cfg);
        hub.add_backend(Arc::clone(&colab_backend) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        // Duplicate backend provider_name is rejected cleanly.
        assert!(matches!(
            hub.add_backend(Arc::clone(&colab_backend) as Arc<dyn ExternalGpuBackend>),
            Err(ProviderError::BackendConflict(_))
        ));
        hub.add_backend(Arc::clone(&gcp_backend) as Arc<dyn ExternalGpuBackend>)
            .unwrap();

        let handle = hub.handle();
        let shutdown = hub.shutdown_handle();
        let mut connected_rx = handle.connected_watch();
        let hub_task = tokio::spawn(hub.run());

        // Wait for initial connection + authoritative Colab snapshot registration.
        tokio::time::timeout(T, async {
            while !*connected_rx.borrow() {
                connected_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("hub connected");

        // Dynamically register the GCP B200 slot through the shared ProviderHubHandle.
        handle
            .register_gpu(gcp_reg_1.clone())
            .await
            .expect("dynamic gcp register");
        handle
            .refresh_plugin_status(Some("ready".into()))
            .await
            .expect("refresh plugin status");

        let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        assert!(st.external_gpus.iter().any(|g| g.gpu_id == colab_gpu_1));
        assert!(st.external_gpus.iter().any(|g| g.gpu_id == gcp_gpu_1));
        let plug = st
            .external_plugins
            .iter()
            .find(|p| p.plugin == "opsec")
            .expect("unified opsec plugin status");
        assert!(
            plug.summary.contains("colab: 1 G4 warm") && plug.summary.contains("gcp: 1 A4 ready"),
            "unexpected summary: {:?}",
            plug.summary
        );

        // 1. Run a job on Colab RTX PRO 6000, cancel it, verify JobAssigned + JobSignal::Cancel +
        //    JobReleased(Cleaning) routed ONLY to colab_backend, and hub auto-restores Ready!
        let job_colab = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--gpu-class",
                "rtx_pro_6000",
                "--opsec",
                "--external-only",
            ],
            &["sleep", "30"],
        );
        h.wait_job_state(Who::Host, job_colab, "running");
        assert_eq!(h.job(Who::Host, job_colab)["assigned_gpu"], colab_gpu_1);

        h.run_ok(Who::Host, &["cancel", &job_colab.to_string()]);
        h.wait_job_state(Who::Host, job_colab, "cancelled");

        // Wait until colab_backend observed Cleaning -> returned Ready -> gpu-switch reflects Ready.
        let deadline = Instant::now() + T;
        loop {
            let st_now: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
            let g = st_now
                .external_gpus
                .iter()
                .find(|g| g.gpu_id == colab_gpu_1)
                .unwrap();
            let released_cleaning = colab_backend
                .released
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.gpu_id == colab_gpu_1 && e.gpu_state == ExternalGpuState::Cleaning);
            if released_cleaning && g.state == ExternalGpuState::Ready {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "hub did not complete Cleaning->Ready transition: state={:?}",
                g.state
            );
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        assert!(colab_backend
            .assigned
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.gpu_id == colab_gpu_1));
        assert!(colab_backend
            .signals
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.gpu_id == colab_gpu_1 && e.signal == ExternalJobSignal::Cancel));
        assert!(
            gcp_backend.assigned.lock().unwrap().is_empty(),
            "gcp backend must not receive colab events"
        );

        // 2. Run a B200 job -> routes ONLY to gcp_backend!
        let job_gcp = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--gpu-class",
                "b200",
                "--opsec",
                "--external-only",
            ],
            &["sleep", "30"],
        );
        h.wait_job_state(Who::Host, job_gcp, "running");
        assert_eq!(h.job(Who::Host, job_gcp)["assigned_gpu"], gcp_gpu_1);
        let deadline = Instant::now() + T;
        while gcp_backend.assigned.lock().unwrap().is_empty() {
            assert!(Instant::now() < deadline, "gcp backend missed JobAssigned");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        h.run_ok(Who::Host, &["cancel", &job_gcp.to_string()]);
        h.wait_job_state(Who::Host, job_gcp, "cancelled");

        // 3. Restart gpu-switch smoothly while swapping Colab's authoritative snapshot to a new GPU:
        //    hub must reconnect, prune stale colab-g4-old:0, register colab-g4-new:0, preserve
        //    dynamic gcp-a4-dyn:0, and re-publish the cached plugin status!
        let colab_gpu_2 = format_gpu_id("colab", "g4-new", 0);
        let colab_reg_2 = ExternalGpuRegistration::untrusted_opsec(
            colab_gpu_2.clone(),
            "colab",
            "g4-new",
            0,
            "NVIDIA RTX PRO 6000 Blackwell",
            [12, 0],
            96u64 << 30,
            json!({"transport": "single_ssh"}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001");
        *colab_backend
            .authoritative_slots
            .as_ref()
            .unwrap()
            .lock()
            .unwrap() = vec![colab_reg_2];

        h.stop_switch();
        tokio::time::timeout(T, async {
            while *connected_rx.borrow() {
                connected_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("hub noticed disconnect");

        h.start_switch();
        tokio::time::timeout(T, async {
            while !*connected_rx.borrow() {
                connected_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("hub reconnected after gpu-switch restart");

        let st_after: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        assert!(
            !st_after.external_gpus.iter().any(|g| g.gpu_id == colab_gpu_1),
            "stale authoritative colab slot must be pruned on reconnect"
        );
        assert!(
            st_after.external_gpus.iter().any(|g| g.gpu_id == colab_gpu_2),
            "new authoritative colab slot must be registered on reconnect"
        );
        assert!(
            st_after.external_gpus.iter().any(|g| g.gpu_id == gcp_gpu_1),
            "dynamic gcp slot must be preserved across reconnect"
        );
        assert!(
            st_after
                .external_plugins
                .iter()
                .any(|p| p.plugin == "opsec" && p.summary.contains("gcp: 1 A4 ready")),
            "cached plugin status must be re-published after reconnect"
        );
        assert_eq!(
            *colab_backend.conn_transitions.lock().unwrap(),
            vec![true, false, true]
        );
        assert!(!colab_backend.demands.lock().unwrap().is_empty());

        shutdown.shutdown();
        hub_task.await.unwrap().expect("clean hub shutdown");
        h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    });
}

#[test]
fn provider_hub_serializes_per_gpu_callbacks_fifo_and_supports_instance_drain_unregister() {
    use gpu_arbiter::protocol::Status;
    use gpu_switch_provider::{
        format_gpu_id, BoxFuture, ExternalGpuBackend, ExternalGpuRegistration, ExternalGpuState,
        JobAssignedEvent, JobReleasedEvent, JobSignalEvent, ProviderHub, ProviderHubConfig,
        ProviderSessionConfig,
    };

    struct OrderingBackend {
        events: Mutex<Vec<String>>,
    }

    impl ExternalGpuBackend for OrderingBackend {
        fn provider_name(&self) -> &str {
            "gcp"
        }

        fn on_job_assigned(&self, event: JobAssignedEvent) -> BoxFuture<'_, ()> {
            Box::pin(async move {
                // Intentionally sleep so an unserialized JobSignal/JobReleased would race ahead.
                tokio::time::sleep(Duration::from_millis(60)).await;
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("assigned:{}", event.gpu_id));
            })
        }

        fn on_job_signal(&self, event: JobSignalEvent) -> BoxFuture<'_, ()> {
            self.events
                .lock()
                .unwrap()
                .push(format!("signal:{}", event.gpu_id));
            Box::pin(async {})
        }

        fn on_job_released(&self, event: JobReleasedEvent) -> BoxFuture<'_, Option<ExternalGpuState>> {
            self.events
                .lock()
                .unwrap()
                .push(format!("released:{}", event.gpu_id));
            Box::pin(async { Some(ExternalGpuState::Ready) })
        }
    }

    let h = Harness::start("ext-sdk-fifo-inst", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let backend = Arc::new(OrderingBackend {
        events: Mutex::new(Vec::new()),
    });

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let mut hub = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(h.sock(Who::Host), "opsec")
                .watch_opsec()
                .enforce_untrusted_registrations(true),
        ));
        hub.add_backend(Arc::clone(&backend) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle = hub.handle();
        let shutdown = hub.shutdown_handle();
        let mut connected_rx = handle.connected_watch();
        let hub_task = tokio::spawn(hub.run());

        tokio::time::timeout(T, async {
            while !*connected_rx.borrow() {
                connected_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("hub connected");

        // Register a 2-GPU GCP VM instance (`a4-node-7`, ordinals 0 and 1).
        let g0 = format_gpu_id("gcp", "a4-node-7", 0);
        let g1 = format_gpu_id("gcp", "a4-node-7", 1);
        for (ord, gpu_id) in [(0u32, &g0), (1u32, &g1)] {
            let reg = ExternalGpuRegistration::untrusted_opsec(
                gpu_id.clone(),
                "gcp",
                "a4-node-7",
                ord,
                "NVIDIA B200",
                [10, 0],
                180u64 << 30,
                json!({"transport": "outbound_phone_home", "ordinal": ord}),
            )
            .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
            .with_verify_on_release(true);
            handle.register_gpu(reg).await.unwrap();
        }
        assert_eq!(handle.instance_gpu_ids("gcp", "a4-node-7"), vec![g0.clone(), g1.clone()]);

        // Rapid assign -> immediate cancel must still invoke assigned -> signal -> released strictly in FIFO order!
        let job = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--gpu-id",
                &g0,
                "--opsec",
                "--external-only",
            ],
            &["sleep", "30"],
        );
        h.wait_job_state(Who::Host, job, "running");
        h.run_ok(Who::Host, &["cancel", &job.to_string()]);
        h.wait_job_state(Who::Host, job, "cancelled");

        let deadline = Instant::now() + T;
        loop {
            let evs = backend.events.lock().unwrap().clone();
            if evs.len() >= 3 {
                assert_eq!(
                    evs,
                    vec![
                        format!("assigned:{g0}"),
                        format!("signal:{g0}"),
                        format!("released:{g0}"),
                    ],
                    "per-gpu callbacks must stay strictly FIFO"
                );
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for callbacks: {evs:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Drain both GPUs on `a4-node-7` in one call.
        let drained = handle
            .drain_instance("gcp", "a4-node-7", Some("GCP 120s spot preemption".into()))
            .await
            .unwrap();
        assert_eq!(drained, vec![g0.clone(), g1.clone()]);
        let st_drain: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        for gpu_id in [&g0, &g1] {
            let g = st_drain
                .external_gpus
                .iter()
                .find(|g| g.gpu_id == *gpu_id)
                .expect("gpu still present while draining");
            assert_eq!(g.state, ExternalGpuState::Draining);
        }

        // Unregister both GPUs on `a4-node-7` in one call.
        let removed = handle
            .unregister_instance("gcp", "a4-node-7", "VM terminated")
            .await
            .unwrap();
        assert_eq!(removed, vec![g0.clone(), g1.clone()]);
        assert!(handle.instance_gpu_ids("gcp", "a4-node-7").is_empty());
        let st_gone: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        assert!(!st_gone.external_gpus.iter().any(|g| g.gpu_id == g0 || g.gpu_id == g1));

        shutdown.shutdown();
        hub_task.await.unwrap().expect("clean shutdown");
        h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    });
}

#[test]
fn external_lookahead_depth_scaling_and_prepare_target_hint_with_restart_replay() {
    use gpu_arbiter::lease::{PlaceMux, Told};
    use gpu_arbiter::protocol::PlaceMuxEvent;

    let mut h = Harness::start(
        "ext-lookahead-target",
        Opts {
            switch: json!({ "preparation_host_reserve_bytes": 0 }),
            ..Opts::default()
        },
    );
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);

    // Occupy the local GPU so local lookahead cannot wake jobs.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // Register a high-RAM external GPU (168 GiB host RAM -> lookahead scales past default 8 to 32)
    // and occupy it so queued places stay in preparation lookahead instead of immediately admitting.
    let mut big = reg_msg("vast-big:0", 0, true);
    big["host_ram_total_bytes"] = json!(168u64 << 30);
    assert_eq!(p.cmd(&big)["ok"], true);
    let ext_hold = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--gpu-id",
            "vast-big:0",
            "--runner",
            "opsec",
            "--external-only",
        ],
        &["sleep", "60"],
    );
    h.wait_job_state(Who::Host, ext_hold, "running");

    // Queue 12 external-only places via PlaceMux: all 12 must wake (exceeding local max_host_bytes
    // and local preparation_places=4) and carry `target` pointing to `vast-big:0` with its endpoint.
    let mut mux = PlaceMux::connect(h.sock(Who::Host)).expect("connect mux");
    let target_spec = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        gpu_id: Some("vast-big:0".into()),
        ..Default::default()
    };
    for i in 0..12 {
        let added = mux
            .add(format!("ext-{i}"), lease_req(Some(target_spec.clone()), true))
            .expect("add place");
        assert!(added.job.id > 0);
    }

    let mut prepared: std::collections::BTreeMap<String, Option<gpu_arbiter::protocol::GpuAssignment>> =
        std::collections::BTreeMap::new();
    let deadline = Instant::now() + T;
    while prepared.len() < 12 && Instant::now() < deadline {
        if let Some(ev) = mux
            .next_event(Some(Duration::from_millis(200)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id, target, ..
            } = ev
            {
                prepared.insert(client_id, target);
            }
        }
    }
    assert_eq!(prepared.len(), 12, "all 12 external places must wake on 168 GiB remote host: {prepared:?}");
    for i in 0..12 {
        let tgt = prepared
            .get(&format!("ext-{i}"))
            .and_then(|t| t.as_ref())
            .expect("external Prepare must include target");
        assert_eq!(tgt.gpu_id, "vast-big:0");
        assert_eq!(tgt.location, GpuLocation::External);
        assert_eq!(tgt.provider.as_deref(), Some("vast"));
        assert_eq!(tgt.instance_id.as_deref(), Some("inst-42"));
        assert_eq!(tgt.device_ordinal, Some(0));
        assert_eq!(
            tgt.endpoint.as_ref().and_then(|e| e.get("port")).and_then(|v| v.as_u64()),
            Some(22000)
        );
    }

    // Transfer one told place across a handover and verify `PlaceHandover.target` preserves it.
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn child");
    let handover = mux.transfer("ext-0", child.id()).expect("transfer ext-0");
    assert_eq!(
        handover.target.as_ref().map(|t| t.gpu_id.as_str()),
        Some("vast-big:0")
    );
    let _ = child.kill();
    let _ = child.wait();

    // Direct place: verify persisted `Place.target` survives a `gpu-switch` restart and replays
    // onto a reattaching client even when its local handover cleared `target`.
    let direct_told = Lease::place(
        h.sock(Who::Host),
        lease_req(Some(target_spec.clone()), true),
        &|| Ok(()),
    )
    .expect("enter direct place")
    .told(&|| Ok(()), &mut |_| {})
    .expect("direct place told");
    assert_eq!(
        direct_told.target().map(|t| t.gpu_id.as_str()),
        Some("vast-big:0")
    );
    let mut direct_ho = direct_told.handover();
    // Stop gpu-switch FIRST (while the client socket is still open, like a real daemon restart),
    // then close the dead fd and clear local `target` to verify persisted replay on reattach.
    h.stop_switch();
    unsafe {
        libc::close(direct_ho.fd);
    }
    direct_ho.fd = -1;
    direct_ho.target = None;
    h.start_switch();
    let adopted = Told::inherited_place(direct_ho).expect("reattach told place after restart");
    assert_eq!(
        adopted.target().map(|t| t.gpu_id.as_str()),
        Some("vast-big:0"),
        "daemon restart must persist and replay Place.target in preparation summary"
    );
    let _ = adopted.leave("done");

    // Now test tight remote RAM clamping + dynamic scale-up on telemetry update!
    let (mut p2, reply2) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply2["ok"], true);
    let mut tight = reg_msg("vast-tight:0", 1, true);
    tight["instance_id"] = json!("inst-tight");
    tight["host_ram_total_bytes"] = json!(32u64 << 30);
    tight["endpoint"] = json!({"host": "10.0.0.99", "port": 22099});
    assert_eq!(p2.cmd(&tight)["ok"], true);
    // 32 GiB total, 20 GiB used -> 12 GiB free - 8 GiB reserve = 4 GiB usable -> depth = 1.
    assert_eq!(
        p2.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "vast-tight:0",
            "host_ram_total_bytes": 32u64 << 30,
            "host_ram_used_bytes": 20u64 << 30,
        }))["ok"],
        true
    );
    let tight_hold = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--gpu-id",
            "vast-tight:0",
            "--runner",
            "opsec",
            "--external-only",
        ],
        &["sleep", "60"],
    );
    h.wait_job_state(Who::Host, tight_hold, "running");

    let tight_target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        gpu_id: Some("vast-tight:0".into()),
        ..Default::default()
    };
    let mut mux2 = PlaceMux::connect(h.sock(Who::Host)).expect("connect mux2");
    for i in 0..4 {
        mux2.add(format!("tight-{i}"), lease_req(Some(tight_target.clone()), true))
            .expect("add tight place");
    }
    let mut tight_woken = Vec::new();
    let tight_deadline = Instant::now() + Duration::from_millis(600);
    while Instant::now() < tight_deadline {
        if let Some(ev) = mux2
            .next_event(Some(Duration::from_millis(100)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id, target, ..
            } = ev
            {
                assert_eq!(target.as_ref().map(|t| t.gpu_id.as_str()), Some("vast-tight:0"));
                tight_woken.push(client_id);
            }
        }
    }
    assert_eq!(
        tight_woken.len(),
        1,
        "tight remote host RAM (4 GiB usable / 4 GiB per job) must clamp lookahead to 1: {tight_woken:?}"
    );

    // Free remote host RAM via telemetry (used drops to 4 GiB -> 20 GiB usable -> depth = 5):
    // remaining 3 places must wake immediately without any state change!
    assert_eq!(
        p2.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "vast-tight:0",
            "host_ram_total_bytes": 32u64 << 30,
            "host_ram_used_bytes": 4u64 << 30,
        }))["ok"],
        true
    );
    let expand_deadline = Instant::now() + T;
    while tight_woken.len() < 4 && Instant::now() < expand_deadline {
        if let Some(ev) = mux2
            .next_event(Some(Duration::from_millis(150)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id, target, ..
            } = ev
            {
                assert_eq!(target.as_ref().map(|t| t.gpu_id.as_str()), Some("vast-tight:0"));
                tight_woken.push(client_id);
            }
        }
    }
    assert_eq!(
        tight_woken.len(),
        4,
        "freeing remote host RAM must immediately scale lookahead back up: {tight_woken:?}"
    );

    // Verify local wakeup delivers `target: None`.
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
    h.wait_job_state(Who::Host, local_hold, "cancelled");
    mux2.add("local-1".into(), lease_req(None, true)).expect("add local place");
    let local_deadline = Instant::now() + T;
    let mut saw_local = false;
    while Instant::now() < local_deadline {
        if let Some(ev) = mux2
            .next_event(Some(Duration::from_millis(150)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id, target, ..
            } = ev
            {
                if client_id == "local-1" {
                    assert!(target.is_none(), "local wakeup must carry target=None, got {target:?}");
                    saw_local = true;
                    break;
                }
            }
        }
    }
    assert!(saw_local, "local place must wake with target=None");

    mux2.close();
    mux.close();
    h.run_ok(Who::Host, &["cancel", &tight_hold.to_string()]);
    let _ = h.run(Who::Host, &["cancel", &ext_hold.to_string()]);
}

#[test]
fn provisioning_external_gpu_lookahead_and_observe_only_exclusion() {
    use gpu_arbiter::lease::PlaceMux;
    use gpu_arbiter::protocol::{PlaceMuxEvent, ReadyFigures};

    let h = Harness::start(
        "ext-prov-lookahead",
        Opts {
            switch: json!({ "preparation_host_reserve_bytes": 0 }),
            ..Opts::default()
        },
    );
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);

    // Occupy local GPU.
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // 1) Observe-only Provisioning GPU must NOT wake lookahead.
    let mut obs = reg_msg("vast-obs:0", 0, true);
    obs["state"] = json!("provisioning");
    obs["endpoint"] = json!({"host": "10.0.0.50", "observe_only": true});
    assert_eq!(p.cmd(&obs)["ok"], true);

    let mut mux = PlaceMux::connect(h.sock(Who::Host)).expect("connect mux");
    let obs_target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        gpu_id: Some("vast-obs:0".into()),
        ..Default::default()
    };
    mux.add("obs-1".into(), lease_req(Some(obs_target), true))
        .expect("add obs place");
    let obs_wait = Instant::now() + Duration::from_millis(400);
    while Instant::now() < obs_wait {
        if let Some(ev) = mux
            .next_event(Some(Duration::from_millis(100)), &|| Ok(()))
            .expect("next_event")
        {
            assert!(
                !matches!(ev, PlaceMuxEvent::Prepare { ref client_id, .. } if client_id == "obs-1"),
                "observe_only Provisioning GPU must not wake lookahead: {ev:?}"
            );
        }
    }

    // 2) Actively booting (non-observe-only) Provisioning GPU DOES wake lookahead with target hint,
    //    keeps places queued (never admits while Provisioning), then admits at t=0 upon Ready.
    let mut boot = reg_msg("vast-boot:0", 1, true);
    boot["state"] = json!("provisioning");
    boot["endpoint"] = json!({"host": "10.0.0.51", "port": 22051});
    assert_eq!(p.cmd(&boot)["ok"], true);

    let boot_target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        gpu_id: Some("vast-boot:0".into()),
        ..Default::default()
    };
    let placed = Lease::place(
        h.sock(Who::Host),
        lease_req(Some(boot_target.clone()), true),
        &|| Ok(()),
    )
    .expect("enter booting place");
    let told = placed
        .told(&|| Ok(()), &mut |_| {})
        .expect("booting Provisioning GPU must tell place immediately");
    assert_eq!(
        told.target().map(|t| t.gpu_id.as_str()),
        Some("vast-boot:0")
    );
    assert_eq!(
        told.target()
            .and_then(|t| t.endpoint.as_ref())
            .and_then(|e| e.get("port"))
            .and_then(|v| v.as_u64()),
        Some(22051)
    );

    // Add 2 more places on mux: both must also wake during Provisioning!
    for i in 0..2 {
        mux.add(format!("boot-{i}"), lease_req(Some(boot_target.clone()), true))
            .expect("add boot mux place");
    }
    let mut boot_woken = 0usize;
    let boot_deadline = Instant::now() + T;
    while boot_woken < 2 && Instant::now() < boot_deadline {
        if let Some(ev) = mux
            .next_event(Some(Duration::from_millis(150)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id, target, ..
            } = ev
            {
                if client_id.starts_with("boot-") {
                    assert_eq!(target.as_ref().map(|t| t.gpu_id.as_str()), Some("vast-boot:0"));
                    boot_woken += 1;
                }
            }
        }
    }
    assert_eq!(boot_woken, 2, "additional places must prepare during Provisioning");

    // Mark the first told place Ready in a background thread: it must remain queued until Ready state.
    let sock_path = h.sock(Who::Host).to_path_buf();
    let (tx_granted, rx_granted) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let mut lease = told
            .granted(
                ReadyFigures {
                    vram: 0,
                    expected_runtime_secs: Some(30),
                    max_runtime_secs: None,
                    shutdown_grace_secs: Some(5.0),
                },
                |_| {},
                &|| Ok(()),
            )
            .expect("granted upon Ready");
        let gpu_id = lease.assignment.as_ref().unwrap().gpu_id.clone();
        tx_granted.send(gpu_id).unwrap();
        lease.release();
    });
    let _ = sock_path;
    assert!(
        rx_granted.recv_timeout(Duration::from_millis(300)).is_err(),
        "Provisioning GPU must NOT admit Ready job before transitioning to Ready"
    );

    // Flip vast-boot:0 -> Ready: pre-readied job must land on vast-boot:0 immediately!
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": "vast-boot:0",
            "state": "ready",
        }))["ok"],
        true
    );
    let assigned_gpu = rx_granted
        .recv_timeout(T)
        .expect("pre-readied job must be admitted immediately when GPU becomes Ready");
    assert_eq!(assigned_gpu, "vast-boot:0");
    handle.join().unwrap();

    mux.close();
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn multi_gpu_external_lookahead_spreads_targets_and_admission_prefers_prestaged_gpu() {
    use gpu_arbiter::lease::PlaceMux;
    use gpu_arbiter::protocol::{PlaceMuxEvent, ReadyFigures};

    let h = Harness::start("ext-pair-spread", Opts::default());
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);

    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // Register a 2-GPU rented machine (`vast-pair:0` and `vast-pair:1`), both initially occupied.
    for ord in [0u32, 1u32] {
        let mut g = reg_msg(&format!("vast-pair:{ord}"), ord, true);
        g["instance_id"] = json!("inst-pair");
        g["host_ram_total_bytes"] = json!(128u64 << 30);
        assert_eq!(p.cmd(&g)["ok"], true);
    }
    let hold0 = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--gpu-id",
            "vast-pair:0",
            "--runner",
            "opsec",
            "--external-only",
        ],
        &["sleep", "60"],
    );
    let hold1 = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--gpu-id",
            "vast-pair:1",
            "--runner",
            "opsec",
            "--external-only",
        ],
        &["sleep", "60"],
    );
    h.wait_job_state(Who::Host, hold0, "running");
    h.wait_job_state(Who::Host, hold1, "running");

    // Add 4 unpinned external places: lookahead must spread targets evenly (2 on :0, 2 on :1).
    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        ..Default::default()
    };
    let mut mux = PlaceMux::connect(h.sock(Who::Host)).expect("connect mux");
    for i in 0..4 {
        mux.add(format!("pair-{i}"), lease_req(Some(target.clone()), true))
            .expect("add pair place");
    }
    let mut targets: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let deadline = Instant::now() + T;
    while targets.len() < 4 && Instant::now() < deadline {
        if let Some(ev) = mux
            .next_event(Some(Duration::from_millis(150)), &|| Ok(()))
            .expect("next_event")
        {
            if let PlaceMuxEvent::Prepare {
                client_id,
                target: Some(t),
                ..
            } = ev
            {
                targets.insert(client_id, t.gpu_id);
            }
        }
    }
    assert_eq!(targets.len(), 4, "all 4 places must wake with targets: {targets:?}");
    let count0 = targets.values().filter(|g| g.as_str() == "vast-pair:0").count();
    let count1 = targets.values().filter(|g| g.as_str() == "vast-pair:1").count();
    assert_eq!((count0, count1), (2, 2), "targets must spread evenly across both GPUs: {targets:?}");

    // Cancel all 4 mux places cleanly so no detached places remain in the queue before testing
    // admission tie-breaking on a clean 2-GPU pair.
    for cid in targets.keys() {
        mux.cancel(cid, "clean up mux places").expect("cancel mux place");
    }
    mux.close();

    // Direct places on the same busy pair: p0 wakes for :0, p1 wakes for :1.
    let p0 = Lease::place(h.sock(Who::Host), lease_req(Some(target.clone()), true), &|| Ok(()))
        .unwrap()
        .told(&|| Ok(()), &mut |_| {})
        .unwrap();
    let p1 = Lease::place(h.sock(Who::Host), lease_req(Some(target.clone()), true), &|| Ok(()))
        .unwrap()
        .told(&|| Ok(()), &mut |_| {})
        .unwrap();
    assert_eq!(p0.target().map(|t| t.gpu_id.as_str()), Some("vast-pair:0"));
    assert_eq!(p1.target().map(|t| t.gpu_id.as_str()), Some("vast-pair:1"));
    p0.leave("drop p0").unwrap();
    // Free BOTH GPUs while p1 is still Preparing; then p1 sends Ready -> must pick vast-pair:1!
    h.run_ok(Who::Host, &["cancel", &hold0.to_string()]);
    h.run_ok(Who::Host, &["cancel", &hold1.to_string()]);
    h.wait_job_state(Who::Host, hold0, "cancelled");
    h.wait_job_state(Who::Host, hold1, "cancelled");
    let mut lease1 = p1
        .granted(
            ReadyFigures {
                vram: 0,
                expected_runtime_secs: Some(30),
                max_runtime_secs: None,
                shutdown_grace_secs: Some(5.0),
            },
            |_| {},
            &|| Ok(()),
        )
        .expect("p1 granted");
    assert_eq!(
        lease1.assignment.as_ref().map(|a| a.gpu_id.as_str()),
        Some("vast-pair:1"),
        "admission must prefer the job's pre-staged Prepare target GPU"
    );
    lease1.release();
    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn rental_ledger_and_unified_display_end_to_end() {
    use gpu_arbiter::live_config::LivePrefs;
    use gpu_arbiter::protocol::{now_unix, Status};
    use gpu_arbiter::rentals_view;
    use gpu_arbiter::status_view;
    use gpu_arbiter::switch::rentals::RentalsSnapshot;

    let h = Harness::start("ext-rentals-e2e", Opts::default());

    // Keep local GPU occupied so our external job routes cleanly onto the rented Colab GPU.
    let local_hold = h.submit(Who::Host, &["--exclusive", "--name", "local-hold"], &["sleep", "30"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    let (mut p, _) = ProviderSession::open_with(&h, Who::Host, &["opsec"]);
    assert_eq!(
        p.cmd(&json!({
            "op": "update_plugin_status",
            "state": "active",
            "summary": "1 colab runtime healthy, 0 errors"
        }))["ok"],
        true
    );

    let raw_uid = "gpu-g4-s-usw4a0-28ucopd8ck92f";
    let wire_gpu_id = format!("colab-{raw_uid}:0");
    let prov_start = now_unix() - 12.0;
    let mut reg = reg_msg(&wire_gpu_id, 0, true);
    reg["provider"] = json!("colab");
    reg["instance_id"] = json!(raw_uid);
    reg["name"] = json!("NVIDIA RTX PRO 6000 Blackwell Server Edition");
    reg["gpu_class"] = json!("rtx_pro_6000");
    reg["compute_cap"] = json!([12, 0]);
    reg["vram_total_bytes"] = json!(96u64 << 30);
    reg["state"] = json!("provisioning");
    reg["provision_started_at"] = json!(prov_start);
    reg["verify_on_release"] = json!(true);
    reg["billing"] = json!({
        "account": "acc_sirati_tw",
        "unit": "CU",
        "cost_per_hour": 13.08,
        "remaining_budget": 142.5,
        "spent": 0.0,
    });
    assert_eq!(p.cmd(&reg)["ok"], true);

    // Transition Provisioning -> Ready via telemetry update.
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": wire_gpu_id,
            "state": "ready",
            "gpu_util_pct": 0,
            "power_watts": 65.0,
            "power_limit_watts": 600.0,
            "temp_c": 38,
            "vram_used_bytes": 0u64,
        }))["ok"],
        true
    );

    // Submit an OpSec external job -> admitted onto the Colab GPU.
    let job_id = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--name",
            "colab-kernel-e2e",
            "--opsec",
            "--external-only",
            "--gpu-class",
            "rtx_pro_6000",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, job_id, "running");
    let handle = h.job(Who::Host, job_id)["handle"].as_str().unwrap().to_string();

    // Feed live active NVML telemetry and spend update.
    assert_eq!(
        p.cmd(&json!({
            "op": "update_gpu_telemetry",
            "gpu_id": wire_gpu_id,
            "gpu_util_pct": 98,
            "mem_util_pct": 64,
            "vram_used_bytes": 48u64 << 30,
            "power_watts": 440.0,
            "power_limit_watts": 600.0,
            "temp_c": 62,
            "sm_clock_mhz": 2700,
            "throttle_reasons": 0u64,
            "billing": {
                "account": "acc_sirati_tw",
                "unit": "CU",
                "cost_per_hour": 13.08,
                "remaining_budget": 140.0,
                "spent": 2.50,
            },
            "processes": [{
                "pid": 4410,
                "vram_bytes": 47u64 << 30,
                "ram_bytes": 16u64 << 30,
                "cpu_cores": 2.0,
                "sm_util_pct": 98,
                "mem_util_pct": 64,
                "job_handle": handle,
            }],
        }))["ok"],
        true
    );

    // 1. Inspect Status + unified status_view rendering (full & short) while running.
    let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    assert!(st.local_machine_alias.is_some());
    let active_rentals = st.rentals.as_ref().expect("host status carries rentals");
    assert_eq!(active_rentals.active_rentals.len(), 1);
    let active_rec = &active_rentals.active_rentals[0];
    assert_eq!(active_rec.machine_alias, "colab-1");
    assert_eq!(active_rec.device_alias, "colab-1:0");
    assert!(active_rec.bringup_secs >= 11.0, "bringup={}", active_rec.bringup_secs);
    assert_eq!(active_rec.active_jobs, 1);

    // Container must NOT see host rentals.
    let cont_status = h.status(Who::Cont);
    assert!(cont_status.get("rentals").is_none(), "container must not see rentals: {cont_status}");

    let snap_text = status_view::snapshot(&st, false).join("\n");
    assert!(!snap_text.contains("PLUGIN"), "healthy state must not render PLUGIN header:\n{snap_text}");
    assert!(snap_text.contains("Google Colab"), "{snap_text}");
    assert!(snap_text.contains("RTX PRO 6000"), "{snap_text}");
    assert!(snap_text.contains("PROVIDER") && snap_text.contains("GPU") && snap_text.contains("OPSEC"), "{snap_text}");
    assert!(snap_text.contains("yes") && snap_text.contains("no"), "{snap_text}");
    assert!(!snap_text.contains(raw_uid), "raw cloud UID leaked into status snapshot:\n{snap_text}");

    let mut short_prefs = LivePrefs::default();
    short_prefs.toggle_all_short();
    let short_frame = status_view::live_frame(&st, false, &short_prefs);
    assert!(short_frame.header.contains("PROV") && short_frame.header.contains("GPU") && short_frame.header.contains("OPS"));
    let short_running = short_frame.running_rows.join("\n");
    assert!(short_running.contains("G Colab") && short_running.contains("P6k"), "{short_running}");
    assert!(!short_running.contains("PRO 6000"), "short mode must use P6k: {short_running}");
    assert!(short_running.contains("yes") && short_running.contains("no"), "{short_running}");
    assert!(!short_running.contains(raw_uid), "raw cloud UID leaked into short frame:\n{short_running}");

    // Single-job `gpu-run status <id>` exposes both human provider/GPU and full raw cloud UID.
    let job_detail = h.run_ok(Who::Host, &["status", &job_id.to_string()]);
    assert!(job_detail.contains("provider: Google Colab"), "{job_detail}");
    assert!(job_detail.contains("gpu: RTX PRO 6000"), "{job_detail}");
    assert!(job_detail.contains("opsec: yes"), "{job_detail}");
    assert!(job_detail.contains(raw_uid), "{job_detail}");

    // 2. Finish job -> GPU enters Cleaning -> Drain -> Unregister -> rental moves to past_rentals!
    h.run_ok(Who::Host, &["cancel", &job_id.to_string()]);
    h.wait_job_state(Who::Host, job_id, "cancelled");
    assert_eq!(
        p.cmd(&json!({"op": "drain_gpu", "gpu_id": wire_gpu_id, "reason": "idle drain"}))["ok"],
        true
    );
    assert_eq!(
        p.cmd(&json!({"op": "unregister_gpu", "gpu_id": wire_gpu_id, "reason": "released"}))["ok"],
        true
    );

    // 3. Verify `gpu-run gpus` and `gpu-run gpus --json` + `rentals_view::render_cli` + on-disk `rentals.json`.
    let gpus_json_text = h.run_ok(Who::Host, &["gpus", "--json"]);
    let gpus_snap: RentalsSnapshot = serde_json::from_str(&gpus_json_text).expect("valid gpus json");
    assert!(gpus_snap.active_rentals.is_empty());
    assert_eq!(gpus_snap.past_rentals.len(), 1);
    let past = &gpus_snap.past_rentals[0];
    assert_eq!(past.machine_alias, "colab-1");
    assert_eq!(past.device_alias, "colab-1:0");
    assert_eq!(past.jobs_ran, 1);
    assert_eq!(past.jobs_cancelled, 1);
    assert_eq!(past.total_spent, Some(2.50));
    assert!(past.bringup_secs >= 11.0);

    let gpus_cli = h.run_ok(Who::Host, &["gpus"]);
    let expected_cli = rentals_view::render_cli(&gpus_snap).join("\n");
    assert!(gpus_cli.contains("Currently Available GPUs"), "{gpus_cli}");
    assert!(gpus_cli.contains("Past Rentals (1)"), "{gpus_cli}");
    assert!(gpus_cli.contains("Google Colab") && gpus_cli.contains("RTX PRO 6000"), "{gpus_cli}");
    assert!(gpus_cli.contains("2.50 CU"), "{gpus_cli}");
    assert!(!gpus_cli.contains(raw_uid), "raw UID leaked into gpu-run gpus:\n{gpus_cli}");
    assert!(expected_cli.contains("Past Rentals (1)"), "{expected_cli}");

    // Verify durable `rentals.json` was written in state_dir.
    let rentals_path = h.dir.join("switch-state/rentals.json");
    assert!(
        rentals_path.is_file(),
        "rentals.json must be persisted in daemon state_dir at {}",
        rentals_path.display()
    );
    let rentals_disk = std::fs::read_to_string(&rentals_path).unwrap();
    assert!(rentals_disk.contains("\"colab-1\""), "{rentals_disk}");

    // 4. Verify `gpu-run gpus record-historical` (--json, --json-file array, duplicate guard, --overwrite, and container rejection).
    let single_json = serde_json::json!({
        "provider": "nebius",
        "raw_instance_id": "hist-cli-1",
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "rented_at": 1766000000.0,
        "ended_at": 1766003600.0,
        "billing_unit": "USD",
        "total_spent": 2.80,
        "owner_agent_id": "T3-cli-backfill-1",
    })
    .to_string();
    let rec_out = h.run_ok(Who::Host, &["gpus", "record-historical", "--json", &single_json]);
    assert!(rec_out.contains("recorded historical rental"), "{rec_out}");

    // Duplicate without --overwrite must fail.
    let dup_out = h.run(Who::Host, &["gpus", "record-historical", "--json", &single_json]);
    assert!(!dup_out.status.success(), "duplicate without --overwrite should fail");
    let dup_err = String::from_utf8_lossy(&dup_out.stderr);
    assert!(dup_err.contains("--overwrite"), "{dup_err}");

    // Container socket must reject record-historical.
    let cont_out = h.run(Who::Cont, &["gpus", "record-historical", "--json", &single_json]);
    assert!(!cont_out.status.success(), "container must not record historical rentals");

    // Batch --json-file with --overwrite updates existing record and inserts a second record.
    let batch_path = h.dir.join("historical-batch.json");
    let batch_json = serde_json::json!([
        {
            "provider": "nebius",
            "raw_instance_id": "hist-cli-1",
            "gpu_name": "NVIDIA H100 80GB HBM3",
            "rented_at": 1766000000.0,
            "ended_at": 1766003600.0,
            "billing_unit": "USD",
            "total_spent": 3.15,
            "owner_agent_id": "T3-cli-backfill-1",
            "note": "updated via batch",
        },
        {
            "provider": "vast",
            "raw_instance_id": "hist-cli-2",
            "gpu_name": "NVIDIA RTX 4090",
            "rented_at": 1766010000.0,
            "ended_at": 1766011800.0,
            "billing_unit": "USD",
            "total_spent": 0.65,
        }
    ]);
    std::fs::write(&batch_path, serde_json::to_vec_pretty(&batch_json).unwrap()).unwrap();
    let batch_out = h.run_ok(
        Who::Host,
        &[
            "gpus",
            "record-historical",
            "--json-file",
            batch_path.to_str().unwrap(),
            "--overwrite",
        ],
    );
    assert_eq!(batch_out.lines().count(), 2, "{batch_out}");

    let after_snap: RentalsSnapshot =
        serde_json::from_str(&h.run_ok(Who::Host, &["gpus", "--json"])).unwrap();
    assert_eq!(after_snap.past_rentals.len(), 3);
    let updated = after_snap
        .past_rentals
        .iter()
        .find(|r| r.raw_instance_id == "hist-cli-1")
        .expect("backfilled nebius record");
    assert_eq!(updated.total_spent, Some(3.15));
    assert_eq!(updated.note.as_deref(), Some("updated via batch"));
    assert_eq!(updated.owner_agent_id.as_deref(), Some("T3-cli-backfill-1"));
    assert!(
        h.dir.join("switch-state/rentals.json.bak").is_file(),
        "sibling rentals.json.bak must be maintained after updates"
    );

    h.run_ok(Who::Host, &["cancel", &local_hold.to_string()]);
}

#[test]
fn rental_governance_cli_provider_hub_release_demand_agents_and_emergency_ninfer() {
    use gpu_arbiter::protocol::Status;
    use gpu_switch_provider::{
        format_gpu_id, query_demand, BoxFuture, ExternalGpuBackend, ExternalGpuRegistration,
        ExternalGpuState, MachineBilling, ProviderHub, ProviderHubConfig, ProviderSessionConfig,
        ReleaseReason, ReleaseRentalEvent,
    };

    struct ReleaseRecorder {
        releases: Mutex<Vec<ReleaseRentalEvent>>,
    }

    impl ExternalGpuBackend for ReleaseRecorder {
        fn provider_name(&self) -> &str {
            "nebius"
        }

        fn on_release_rental(&self, event: ReleaseRentalEvent) -> BoxFuture<'_, ()> {
            self.releases.lock().unwrap().push(event);
            Box::pin(async {})
        }
    }

    let h = Harness::start("ext-rental-gov", Opts::default());
    let local_hold = h.submit(Who::Host, &["--exclusive"], &["sleep", "60"]);
    h.wait_job_state(Who::Host, local_hold, "running");

    // 1. Daemon-level fail-closed validation rejects untrusted registration missing owner_agent_id.
    {
        let (mut p, _) = ProviderSession::open(&h, Who::Host);
        let mut missing_owner = reg_msg("vast-no-owner:0", 0, true);
        missing_owner.as_object_mut().unwrap().remove("owner_agent_id");
        let ack = p.cmd(&missing_owner);
        assert_eq!(ack["ok"], false, "missing owner_agent_id must be rejected: {ack}");
        assert!(
            ack["error"]
                .as_str()
                .unwrap_or("")
                .contains("owner_agent_id"),
            "{ack}"
        );
    }

    // 2. Submit two external-only queued jobs with distinct agent IDs -> push demand AND query_demand
    //    both report identical `top_queued_agent_id` and `demanding_agent_by_class`.
    let q_b200 = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "test",
            "--gpu-class",
            "b200",
            "--priority",
            "max5",
            "--agent",
            "T3-aaaa1111-0000-4000-8000-000000000001",
            "--kernel-name",
            "gemm",
            "--measurement-cell",
            "NONE",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    let q_any = h.submit(
        Who::Host,
        &[
            "--exclusive",
            "--category",
            "eval",
            "--agent",
            "T3-bbbb2222-0000-4000-8000-000000000002",
            "--kernel-name",
            "eval_kern",
            "--measurement-cell",
            "NONE",
            "--opsec",
            "--external-only",
        ],
        &["sleep", "30"],
    );
    h.wait_job_state(Who::Host, q_b200, "queued");
    h.wait_job_state(Who::Host, q_any, "queued");

    let backend = Arc::new(ReleaseRecorder {
        releases: Mutex::new(Vec::new()),
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let mut hub = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(h.sock(Who::Host), "opsec")
                .watch_opsec()
                .enforce_untrusted_registrations(true),
        ));
        hub.add_backend(Arc::clone(&backend) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle = hub.handle();
        let shutdown = hub.shutdown_handle();
        let mut connected_rx = handle.connected_watch();
        let mut demand_rx = handle.demand_watch();
        let hub_task = tokio::spawn(hub.run());

        tokio::time::timeout(T, async {
            while !*connected_rx.borrow() {
                connected_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("hub connected");

        tokio::time::timeout(T, async {
            loop {
                if let Some(d) = demand_rx.borrow().clone() {
                    if d.eligible_queued == 2
                        && d.top_queued_agent_id.as_deref()
                            == Some("T3-aaaa1111-0000-4000-8000-000000000001")
                    {
                        assert_eq!(
                            d.demanding_agent_by_class.get("b200").map(String::as_str),
                            Some("T3-aaaa1111-0000-4000-8000-000000000001")
                        );
                        assert_eq!(
                            d.demanding_agent_by_class.get("any").map(String::as_str),
                            Some("T3-bbbb2222-0000-4000-8000-000000000002")
                        );
                        break;
                    }
                }
                demand_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("demand push with agent attribution");

        let one_shot = query_demand(h.sock(Who::Host), &["opsec".into()])
            .await
            .unwrap();
        assert_eq!(
            one_shot.top_queued_agent_id.as_deref(),
            Some("T3-aaaa1111-0000-4000-8000-000000000001")
        );
        assert_eq!(
            one_shot.demanding_agent_by_class.get("b200").map(String::as_str),
            Some("T3-aaaa1111-0000-4000-8000-000000000001")
        );
        assert_eq!(
            one_shot.demanding_agent_by_class.get("any").map(String::as_str),
            Some("T3-bbbb2222-0000-4000-8000-000000000002")
        );

        // 3. Register a 2-GPU Nebius B200 rental with governance settings; q_b200 runs on :0, q_any on :1.
        let g0 = format_gpu_id("nebius", "b200-gov", 0);
        let g1 = format_gpu_id("nebius", "b200-gov", 1);
        for (ord, gid) in [(0u32, &g0), (1u32, &g1)] {
            let reg = ExternalGpuRegistration::untrusted_opsec(
                gid.clone(),
                "nebius",
                "b200-gov",
                ord,
                "NVIDIA B200",
                [10, 0],
                180u64 << 30,
                json!({"host": "10.0.1.9", "ordinal": ord}),
            )
            .with_owner_agent_id("T3-aaaa1111-0000-4000-8000-000000000001")
            .with_max_runtime_secs(Some(3600))
            .with_idle_timeout_secs(Some(120))
            .with_idle_warn_secs(Some(60))
            .with_billing(Some(MachineBilling {
                account: "nebius-main".into(),
                unit: "USD".into(),
                cost_per_hour: 16.0,
                remaining_budget: Some(200.0),
                spent: Some(1.0),
            }));
            handle.register_gpu(reg).await.unwrap();
        }
        h.wait_job_state(Who::Host, q_b200, "running");
        h.wait_job_state(Who::Host, q_any, "running");

        // Verify ExternalGpuView exposes governance fields.
        let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let view0 = st.external_gpus.iter().find(|g| g.gpu_id == g0).unwrap();
        assert_eq!(
            view0.owner_agent_id.as_deref(),
            Some("T3-aaaa1111-0000-4000-8000-000000000001")
        );
        assert_eq!(view0.max_runtime_secs, Some(3600));
        assert!(view0.deadline_at.is_some());
        assert_eq!(view0.idle_timeout_secs, Some(120));
        assert_eq!(view0.idle_warn_secs, Some(60));
        let orig_deadline = view0.deadline_at.unwrap();

        // 4. Exercise CLI `gpu-run rental extend-idle` (reject 601 & 0, accept 300) and `extend-deadline`.
        let bad_ext = h.run(Who::Host, &["rental", "extend-idle", "nebius-1", "--secs", "601"]);
        assert!(!bad_ext.status.success());
        let bad_ext0 = h.run(Who::Host, &["rental", "extend-idle", "nebius-1", "--secs", "0"]);
        assert!(!bad_ext0.status.success());
        h.run_ok(
            Who::Host,
            &[
                "rental",
                "extend-idle",
                "nebius-1",
                "--secs",
                "300",
                "--reason",
                "compiling kernel",
            ],
        );
        h.run_ok(
            Who::Host,
            &[
                "rental",
                "extend-deadline",
                "nebius-1",
                "--secs",
                "900",
                "--reason",
                "longer run",
            ],
        );

        let st2: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let view0_after = st2.external_gpus.iter().find(|g| g.gpu_id == g0).unwrap();
        assert_eq!(view0_after.extension_count, 1);
        assert!(view0_after.idle_extended_until.is_some());
        assert!(view0_after.deadline_at.unwrap() >= orig_deadline + 899.0);

        // Container socket MUST be refused for rental governance and emergency-ninfer.
        let cont_stop = h.run(Who::Cont, &["rental", "stop", "nebius-1"]);
        assert!(!cont_stop.status.success());
        let cont_emerg = h.run(Who::Cont, &["emergency-ninfer"]);
        assert!(!cont_emerg.status.success());

        // 5. `gpu-run emergency-ninfer` kills local_hold (via SIGINT at t=0) while leaving external jobs running!
        let emerg_out = h.run_ok(
            Who::Host,
            &["emergency-ninfer", "--reason", "unacked emergency"],
        );
        assert!(emerg_out.contains("emergency NInfer handover"), "{emerg_out}");
        h.wait_job_state(Who::Host, local_hold, "killed");
        // External jobs on nebius-1 remain running!
        assert_eq!(h.job(Who::Host, q_b200)["state"], "running");
        assert_eq!(h.job(Who::Host, q_any)["state"], "running");

        // 6. `gpu-run rental stop nebius-1 --force --reason "done"` marks BOTH sibling slots Draining
        //    and routes ONE deduplicated ReleaseRental to ReleaseRecorder::on_release_rental!
        h.run_ok(
            Who::Host,
            &["rental", "stop", "nebius-1", "--force", "--reason", "done"],
        );
        let deadline = Instant::now() + T;
        loop {
            if !backend.releases.lock().unwrap().is_empty() {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for on_release_rental");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let rels = backend.releases.lock().unwrap().clone();
        assert_eq!(rels.len(), 1);
        assert_eq!(rels[0].gpu_id, g0);
        assert_eq!(rels[0].instance_id, "b200-gov");
        assert_eq!(rels[0].gpu_ids, vec![g0.clone(), g1.clone()]);
        assert_eq!(rels[0].reason_kind, ReleaseReason::ForceStop);
        assert!(rels[0].force);
        assert_eq!(rels[0].grace_secs, Some(0));

        let st3: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        for gid in [&g0, &g1] {
            let g = st3.external_gpus.iter().find(|g| g.gpu_id == *gid).unwrap();
            assert_eq!(g.state, ExternalGpuState::Draining);
        }

        // ForceStop immediately force-kills active jobs running on the stopped machine so local
        // gpu-run clients do not hang after VM teardown.
        h.wait_job_state(Who::Host, q_b200, "killed");
        h.wait_job_state(Who::Host, q_any, "killed");
        shutdown.shutdown();
        hub_task.await.unwrap().unwrap();
    });
}

#[test]
fn provider_prepare_reload_preserves_running_job_and_warm_idle_gpu_across_hotswap() {
    use gpu_arbiter::protocol::{ExternalGpuState, Status};
    use gpu_switch_provider::{
        BoxFuture, ExternalGpuBackend, ExternalGpuRegistration, ExternalGpuTelemetryUpdate,
        JobAssignedEvent, JobReleasedEvent, MachineBilling, ProviderError, ProviderHub,
        ProviderHubConfig, ProviderSessionConfig,
    };

    struct TrackingBackend {
        assigned: Mutex<Vec<JobAssignedEvent>>,
        released: Mutex<Vec<JobReleasedEvent>>,
    }

    impl ExternalGpuBackend for TrackingBackend {
        fn provider_name(&self) -> &str {
            "vast"
        }

        fn on_job_assigned(&self, event: JobAssignedEvent) -> BoxFuture<'_, ()> {
            self.assigned.lock().unwrap().push(event);
            Box::pin(async {})
        }

        fn on_job_released(&self, event: JobReleasedEvent) -> BoxFuture<'_, Option<ExternalGpuState>> {
            let needs_ready = event.gpu_state == ExternalGpuState::Cleaning;
            self.released.lock().unwrap().push(event);
            Box::pin(async move { needs_ready.then_some(ExternalGpuState::Ready) })
        }
    }

    let h = Harness::start("ext-reload-ok", Opts::default());
    let sock = h.sock(Who::Host).to_path_buf();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let b1 = Arc::new(TrackingBackend {
            assigned: Mutex::new(Vec::new()),
            released: Mutex::new(Vec::new()),
        });
        let mut hub1 = ProviderHub::new(
            ProviderHubConfig::new(ProviderSessionConfig::new(&sock, "opsec").watch_opsec())
                .reconnect_backoff(Duration::from_millis(20), Duration::from_millis(50)),
        );
        hub1.add_backend(Arc::clone(&b1) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle1 = hub1.handle();
        let mut conn1 = handle1.connected_watch();
        let hub1_task = tokio::spawn(hub1.run());
        tokio::time::timeout(T, async {
            while !*conn1.borrow() {
                conn1.changed().await.unwrap();
            }
        })
        .await
        .expect("hub1 connected");

        let mk_reg = |ord: u32| {
            ExternalGpuRegistration::untrusted_opsec(
                format!("vast-hot:{ord}"),
                "vast",
                "hot",
                ord,
                "NVIDIA H100 80GB HBM3",
                [9, 0],
                80u64 << 30,
                json!({"host": "10.0.10.1", "ordinal": ord}),
            )
            .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
            .with_verify_on_release(true)
            .with_billing(Some(MachineBilling {
                account: "vast-hot-acct".into(),
                unit: "USD".into(),
                cost_per_hour: 1.5,
                remaining_budget: Some(50.0),
                spent: Some(0.25),
            }))
        };
        handle1.register_gpu(mk_reg(0)).await.unwrap();
        handle1.register_gpu(mk_reg(1)).await.unwrap();

        // Start a long-running external lease on vast-hot:0 while vast-hot:1 stays warm & idle.
        let sock_lease = sock.clone();
        let mut lease_busy = tokio::task::spawn_blocking(move || {
            Lease::acquire(
                &sock_lease,
                lease_req(
                    Some(ExecutionTarget {
                        runner: Some("opsec".into()),
                        allow_local: false,
                        allow_external: true,
                        gpu_id: Some("vast-hot:0".into()),
                        ..Default::default()
                    }),
                    false,
                ),
                |_| {},
            )
            .expect("busy external lease")
        })
        .await
        .unwrap();
        assert_eq!(lease_busy.assignment.as_ref().unwrap().gpu_id, "vast-hot:0");

        handle1
            .update_gpu_telemetry(
                ExternalGpuTelemetryUpdate::for_gpu("vast-hot:0")
                    .with_utilization(Some(77), Some(42))
                    .with_temp_c(64),
            )
            .await
            .unwrap();

        let st_before: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let v0_before = st_before
            .external_gpus
            .iter()
            .find(|g| g.gpu_id == "vast-hot:0")
            .unwrap();
        let orig_registered_at = v0_before.registered_at;
        assert_eq!(v0_before.gpu_util_pct, Some(77));
        assert_eq!(st_before.rentals.as_ref().unwrap().active_rentals.len(), 2);

        // Invalid grace_secs must be rejected fail-closed without detaching or stopping hub1.
        assert!(matches!(
            handle1.prepare_reload(Some(0)).await,
            Err(ProviderError::CommandRejected { ref op, .. }) if op == "prepare_reload"
        ));
        assert!(matches!(
            handle1.prepare_reload(Some(121)).await,
            Err(ProviderError::CommandRejected { ref op, .. }) if op == "prepare_reload"
        ));
        assert!(handle1.is_connected());

        // Trigger graceful reload on hub1 and verify hub1 exits cleanly without reconnecting.
        handle1.prepare_reload(Some(10)).await.unwrap();
        tokio::time::timeout(T, hub1_task)
            .await
            .expect("hub1 exits cleanly after prepare_reload")
            .unwrap()
            .unwrap();

        // While Detached (old provider socket closed):
        // 1) Running job stays Running with zero DeviceLost.
        // 2) Both GPUs remain visible in Status with preserved telemetry.
        // 3) No new job can be admitted onto warm idle Detached GPU vast-hot:1.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let rep_mid = lease_busy.notices.lock().unwrap().report().text();
        assert!(
            !rep_mid.contains("\"state\":\"lost\""),
            "running job must survive prepare_reload + socket close: {rep_mid}"
        );
        let st_detached: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        assert_eq!(st_detached.external_gpus.len(), 2);
        let v0_det = st_detached
            .external_gpus
            .iter()
            .find(|g| g.gpu_id == "vast-hot:0")
            .unwrap();
        assert_eq!(v0_det.active_jobs, 1);
        assert_eq!(v0_det.gpu_util_pct, Some(77));

        let q_idle = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--runner",
                "opsec",
                "--external-only",
                "--gpu-id",
                "vast-hot:1",
            ],
            &["true"],
        );
        h.wait_job_state(Who::Host, q_idle, "queued");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(
            h.job(Who::Host, q_idle)["state"],
            "queued",
            "detached GPU must not admit new work during reload window"
        );

        // Start restarted ProviderHub (hub2) and reclaim both GPUs via register_gpu.
        let b2 = Arc::new(TrackingBackend {
            assigned: Mutex::new(Vec::new()),
            released: Mutex::new(Vec::new()),
        });
        let mut hub2 = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(&sock, "opsec").watch_opsec(),
        ));
        hub2.add_backend(Arc::clone(&b2) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle2 = hub2.handle();
        let shutdown2 = hub2.shutdown_handle();
        let mut conn2 = handle2.connected_watch();
        let hub2_task = tokio::spawn(hub2.run());
        tokio::time::timeout(T, async {
            while !*conn2.borrow() {
                conn2.changed().await.unwrap();
            }
        })
        .await
        .expect("hub2 connected");

        handle2.register_gpu(mk_reg(0)).await.unwrap();
        handle2.register_gpu(mk_reg(1)).await.unwrap();

        // Queued job on vast-hot:1 immediately admits and completes cleanly.
        assert_eq!(h.wait_job(Who::Host, q_idle), 0);

        // Running job on vast-hot:0 stayed running with zero DeviceLost and zero duplicate JobAssigned.
        let rep_after = lease_busy.notices.lock().unwrap().report().text();
        assert!(
            !rep_after.contains("\"state\":\"lost\""),
            "running job must stay healthy after reclaim: {rep_after}"
        );
        assert!(
            !b2.assigned
                .lock()
                .unwrap()
                .iter()
                .any(|ev| ev.gpu_id == "vast-hot:0"),
            "reclaim must not send duplicate JobAssigned for already-running job"
        );

        let st_reclaimed: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let v0_after = st_reclaimed
            .external_gpus
            .iter()
            .find(|g| g.gpu_id == "vast-hot:0")
            .unwrap();
        assert!((v0_after.registered_at - orig_registered_at).abs() < 1e-6);
        assert_eq!(v0_after.gpu_util_pct, Some(77));
        assert_eq!(v0_after.active_jobs, 1);
        assert_eq!(
            st_reclaimed.rentals.as_ref().unwrap().active_rentals.len(),
            2,
            "reclaim must not create duplicate active rental records"
        );
        assert!(
            st_reclaimed.rentals.as_ref().unwrap().past_rentals.is_empty(),
            "graceful reload must not close active rentals into history"
        );

        // Release the running job and confirm hub2 receives JobReleased and transitions Cleaning -> Ready.
        tokio::task::spawn_blocking(move || lease_busy.release())
            .await
            .unwrap();
        let deadline = Instant::now() + T;
        loop {
            if b2
                .released
                .lock()
                .unwrap()
                .iter()
                .any(|ev| ev.gpu_id == "vast-hot:0" && ev.gpu_state == ExternalGpuState::Cleaning)
            {
                let st_done: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
                if st_done
                    .external_gpus
                    .iter()
                    .find(|g| g.gpu_id == "vast-hot:0")
                    .is_some_and(|g| g.state == ExternalGpuState::Ready && g.active_jobs == 0)
                {
                    break;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for post-reload release & cleanup");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        shutdown2.shutdown();
        hub2_task.await.unwrap().unwrap();
    });
}

#[test]
fn provider_prepare_reload_expires_fail_closed_without_reconnect() {
    let h = Harness::start("ext-reload-exp", Opts::default());
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true);
    assert_eq!(p.cmd(&reg_msg("vast-exp:0", 0, true))["ok"], true);

    let target = ExecutionTarget {
        runner: Some("opsec".into()),
        allow_local: false,
        allow_external: true,
        gpu_id: Some("vast-exp:0".into()),
        ..Default::default()
    };
    let mut lease = Lease::acquire(h.sock(Who::Host), lease_req(Some(target), false), |_| {})
        .expect("external lease");
    assert_eq!(lease.assignment.as_ref().unwrap().gpu_id, "vast-exp:0");

    // Prepare reload with 1s grace, then disconnect and never reconnect.
    let ack = p.cmd(&json!({"op": "prepare_reload", "grace_secs": 1}));
    assert_eq!(ack["ok"], true, "{ack}");
    assert_eq!(ack["op"], "prepare_reload");
    drop(p);

    // Immediately after disconnect (well within 1s grace), job is still alive and GPU is visible.
    std::thread::sleep(Duration::from_millis(120));
    assert!(
        !lease
            .notices
            .lock()
            .unwrap()
            .report()
            .text()
            .contains("\"state\":\"lost\""),
        "must not fail before reload grace expires"
    );

    // After grace expires, abandon_detached fires fail-closed DeviceLost and removes the GPU.
    let deadline = Instant::now() + T;
    let mut saw_lost = false;
    while Instant::now() < deadline {
        let rep = lease.notices.lock().unwrap().report().text();
        if rep.contains("\"state\":\"lost\"")
            && rep.contains("external GPU vast-exp:0 lost")
            && rep.contains("provider did not reconnect within reload grace period")
        {
            saw_lost = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        saw_lost,
        "expired prepare_reload must fail closed with DeviceLost: {}",
        lease.notices.lock().unwrap().report().text()
    );

    let st = h.status(Who::Host);
    assert!(
        st.get("external_gpus").is_none() || st["external_gpus"].as_array().unwrap().is_empty(),
        "expired detached GPU must be removed from Status: {st}"
    );
    lease.release();
}

#[test]
fn provider_prepare_reload_replays_detached_job_release_and_preserves_cleaning() {
    use gpu_arbiter::protocol::{ExternalGpuState, Status};
    use gpu_switch_provider::{
        BoxFuture, ExternalGpuBackend, ExternalGpuRegistration, JobReleasedEvent, ProviderHub,
        ProviderHubConfig, ProviderSessionConfig,
    };

    struct GatedCleanupBackend {
        released: Mutex<Vec<JobReleasedEvent>>,
        allow_ready: tokio::sync::watch::Receiver<bool>,
    }

    impl ExternalGpuBackend for GatedCleanupBackend {
        fn provider_name(&self) -> &str {
            "vast"
        }

        fn on_job_released(&self, event: JobReleasedEvent) -> BoxFuture<'_, Option<ExternalGpuState>> {
            let needs_ready = event.gpu_state == ExternalGpuState::Cleaning;
            self.released.lock().unwrap().push(event);
            let mut gate = self.allow_ready.clone();
            Box::pin(async move {
                if !needs_ready {
                    return None;
                }
                while !*gate.borrow() {
                    if gate.changed().await.is_err() {
                        return None;
                    }
                }
                Some(ExternalGpuState::Ready)
            })
        }
    }

    let h = Harness::start("ext-reload-clean", Opts::default());
    let sock = h.sock(Who::Host).to_path_buf();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let (_gate_tx1, gate_rx1) = tokio::sync::watch::channel(true);
        let mut hub1 = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(&sock, "opsec").watch_opsec(),
        ));
        hub1.add_backend(Arc::new(GatedCleanupBackend {
            released: Mutex::new(Vec::new()),
            allow_ready: gate_rx1,
        }))
        .unwrap();
        let handle1 = hub1.handle();
        let mut conn1 = handle1.connected_watch();
        let hub1_task = tokio::spawn(hub1.run());
        tokio::time::timeout(T, async {
            while !*conn1.borrow() {
                conn1.changed().await.unwrap();
            }
        })
        .await
        .expect("hub1 connected");

        let reg = ExternalGpuRegistration::untrusted_opsec(
            "vast-clean:0",
            "vast",
            "clean",
            0,
            "NVIDIA H100 80GB HBM3",
            [9, 0],
            80u64 << 30,
            json!({"host": "10.0.11.1", "ordinal": 0}),
        )
        .with_owner_agent_id("T3-00000000-0000-4000-8000-000000000001")
        .with_verify_on_release(true);
        handle1.register_gpu(reg.clone()).await.unwrap();

        let sock_lease = sock.clone();
        let mut lease1 = tokio::task::spawn_blocking(move || {
            Lease::acquire(
                &sock_lease,
                lease_req(
                    Some(ExecutionTarget {
                        runner: Some("opsec".into()),
                        allow_local: false,
                        allow_external: true,
                        gpu_id: Some("vast-clean:0".into()),
                        ..Default::default()
                    }),
                    false,
                ),
                |_| {},
            )
            .expect("lease1 on vast-clean:0")
        })
        .await
        .unwrap();
        let lease1_handle = lease1.handle.clone();

        // Enter graceful reload window and exit hub1 cleanly.
        handle1.prepare_reload(Some(15)).await.unwrap();
        tokio::time::timeout(T, hub1_task)
            .await
            .expect("hub1 exits cleanly")
            .unwrap()
            .unwrap();

        // Release lease1 WHILE vast-clean:0 is Detached -> GPU transitions Ready -> Cleaning and buffers JobReleased.
        tokio::task::spawn_blocking(move || lease1.release())
            .await
            .unwrap();

        let deadline = Instant::now() + T;
        loop {
            let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
            if st
                .external_gpus
                .iter()
                .find(|g| g.gpu_id == "vast-clean:0")
                .is_some_and(|g| g.state == ExternalGpuState::Cleaning && g.active_jobs == 0)
            {
                break;
            }
            assert!(Instant::now() < deadline, "GPU must enter Cleaning while detached");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Queue a follow-up job pinned to vast-clean:0; it must NOT run until cleanup completes.
        let q2 = h.submit(
            Who::Host,
            &[
                "--exclusive",
                "--category",
                "test",
                "--runner",
                "opsec",
                "--external-only",
                "--gpu-id",
                "vast-clean:0",
            ],
            &["true"],
        );
        h.wait_job_state(Who::Host, q2, "queued");

        // Restarted ProviderHub (hub2) connects and re-registers vast-clean:0 with stale state=Ready.
        let (gate_tx2, gate_rx2) = tokio::sync::watch::channel(false);
        let b2 = Arc::new(GatedCleanupBackend {
            released: Mutex::new(Vec::new()),
            allow_ready: gate_rx2,
        });
        let mut hub2 = ProviderHub::new(ProviderHubConfig::new(
            ProviderSessionConfig::new(&sock, "opsec").watch_opsec(),
        ));
        hub2.add_backend(Arc::clone(&b2) as Arc<dyn ExternalGpuBackend>)
            .unwrap();
        let handle2 = hub2.handle();
        let shutdown2 = hub2.shutdown_handle();
        let mut conn2 = handle2.connected_watch();
        let hub2_task = tokio::spawn(hub2.run());
        tokio::time::timeout(T, async {
            while !*conn2.borrow() {
                conn2.changed().await.unwrap();
            }
        })
        .await
        .expect("hub2 connected");

        assert_eq!(reg.state, ExternalGpuState::Ready);
        handle2.register_gpu(reg).await.unwrap();

        // Wait for hub2 to receive the replayed JobReleased { gpu_state: Cleaning }.
        let deadline = Instant::now() + T;
        loop {
            if !b2.released.lock().unwrap().is_empty() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "hub2 must receive replayed JobReleased on reclaim"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let rels = b2.released.lock().unwrap().clone();
        assert_eq!(rels.len(), 1);
        assert_eq!(rels[0].gpu_id, "vast-clean:0");
        assert_eq!(rels[0].handle, lease1_handle);
        assert_eq!(rels[0].gpu_state, ExternalGpuState::Cleaning);

        // Because cleanup gate is still closed, vast-clean:0 MUST still be Cleaning (not clobbered
        // by register_gpu's stale state=Ready), and q2 MUST still be queued!
        tokio::time::sleep(Duration::from_millis(120)).await;
        let st_cleaning: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
        let g_clean = st_cleaning
            .external_gpus
            .iter()
            .find(|g| g.gpu_id == "vast-clean:0")
            .unwrap();
        assert_eq!(g_clean.state, ExternalGpuState::Cleaning);
        assert_eq!(h.job(Who::Host, q2)["state"], "queued");
        assert_eq!(st_cleaning.rentals.as_ref().unwrap().active_rentals.len(), 1);

        // Open cleanup gate -> backend finishes NVML verification and publishes Ready -> q2 runs and finishes!
        let _ = gate_tx2.send(true);
        assert_eq!(h.wait_job(Who::Host, q2), 0);

        shutdown2.shutdown();
        hub2_task.await.unwrap().unwrap();
    });
}

#[test]
fn warm_pool_idle_warn_fields_and_idle_notify_sub_roundtrip_over_host_socket() {
    use gpu_arbiter::protocol::{Reply, Request, Status};

    let h = Harness::start("ext-idle-notify", Opts::default());
    let (mut p, reply) = ProviderSession::open(&h, Who::Host);
    assert_eq!(reply["ok"], true, "{reply}");

    // 1. Register a warm-pool GPU (idle_timeout_secs = 0) with explicit warn, repeat, and idle_notify_agents.
    let mut reg_explicit = reg_msg("colab-warm-exp:0", 0, true);
    reg_explicit["provider"] = json!("colab");
    reg_explicit["instance_id"] = json!("warm-exp");
    reg_explicit["name"] = json!("NVIDIA RTX PRO 6000 Blackwell Server Edition");
    reg_explicit["compute_cap"] = json!([12, 0]);
    reg_explicit["vram_total_bytes"] = json!(96u64 << 30);
    reg_explicit["idle_timeout_secs"] = json!(0);
    reg_explicit["idle_warn_secs"] = json!(180);
    reg_explicit["idle_warn_repeat_secs"] = json!(900);
    reg_explicit["idle_notify_agents"] = json!(["T3-consumer-tier-b-1", "T3-consumer-tier-b-2"]);
    assert_eq!(p.cmd(&reg_explicit)["ok"], true);

    // 2. Register a second warm-pool GPU (idle_timeout_secs = 0) relying on defaults (300s warn / 1800s repeat).
    let mut reg_default = reg_msg("colab-warm-def:0", 0, true);
    reg_default["provider"] = json!("colab");
    reg_default["instance_id"] = json!("warm-def");
    reg_default["idle_timeout_secs"] = json!(0);
    assert_eq!(p.cmd(&reg_default)["ok"], true);

    let st: Status = serde_json::from_value(h.status(Who::Host)).unwrap();
    let g_exp = st
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-warm-exp:0")
        .expect("explicit warm-pool GPU in Status");
    assert_eq!(g_exp.idle_timeout_secs, Some(0));
    assert_eq!(g_exp.idle_warn_secs, Some(180));
    assert_eq!(g_exp.idle_warn_repeat_secs, Some(900));
    assert_eq!(
        g_exp.idle_notify_agents,
        vec![
            "T3-consumer-tier-b-1".to_string(),
            "T3-consumer-tier-b-2".to_string(),
        ]
    );

    let g_def = st
        .external_gpus
        .iter()
        .find(|g| g.gpu_id == "colab-warm-def:0")
        .expect("default warm-pool GPU in Status");
    assert_eq!(g_def.idle_timeout_secs, Some(0));
    assert_eq!(g_def.idle_warn_secs, Some(300));
    assert_eq!(g_def.idle_warn_repeat_secs, Some(1800));
    assert!(g_def.idle_notify_agents.is_empty());

    // Helper to send one Request over a Unix socket and parse its Reply.
    let rpc = |who: Who, req: &Request| -> Reply {
        let mut sock = UnixStream::connect(h.sock(who)).unwrap();
        sock.set_read_timeout(Some(T)).unwrap();
        let mut bytes = serde_json::to_vec(req).unwrap();
        bytes.push(b'\n');
        sock.write_all(&bytes).unwrap();
        let mut line = String::new();
        BufReader::new(sock).read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("valid Reply JSON")
    };

    // 3. Container socket refuses IdleNotifyAdd, IdleNotifyList, and IdleNotifyRemove.
    let cont_reply = rpc(
        Who::Cont,
        &Request::IdleNotifyAdd {
            thread_id: "T3-11111111-2222-4333-8444-555555555555".into(),
            providers: vec!["colab".into()],
            gpu_classes: vec![],
            min_vram_bytes: None,
            min_idle_secs: None,
            cooldown_secs: None,
            message: None,
        },
    );
    assert!(!cont_reply.ok, "container socket must reject IdleNotifyAdd: {cont_reply:?}");

    let cont_list_reply = rpc(Who::Cont, &Request::IdleNotifyList { thread_id: None });
    assert!(
        !cont_list_reply.ok && cont_list_reply.idle_notify_subs.is_none(),
        "container socket must reject IdleNotifyList: {cont_list_reply:?}"
    );

    let cont_rm_all_reply = rpc(
        Who::Cont,
        &Request::IdleNotifyRemove {
            sub_id: None,
            thread_id: None,
            all: true,
        },
    );
    assert!(
        !cont_rm_all_reply.ok,
        "container socket must reject IdleNotifyRemove: {cont_rm_all_reply:?}"
    );

    // 4. Add durable IdleNotifySub via Request::IdleNotifyAdd on host socket.
    let add_reply = rpc(
        Who::Host,
        &Request::IdleNotifyAdd {
            thread_id: "T3-aaaa1111-2222-4333-8444-555555555555".into(),
            providers: vec!["Colab".into()],
            gpu_classes: vec!["RTX PRO 6000".into()],
            min_vram_bytes: Some(80u64 << 30),
            min_idle_secs: Some(120),
            cooldown_secs: Some(900),
            message: Some("submit Inkling backfill".into()),
        },
    );
    assert!(add_reply.ok, "IdleNotifyAdd failed: {add_reply:?}");
    let sub = add_reply
        .idle_notify_sub
        .expect("IdleNotifyAdd returns idle_notify_sub");
    assert_eq!(sub.thread_id, "aaaa1111-2222-4333-8444-555555555555");
    assert_eq!(sub.providers, vec!["colab".to_string()]);
    assert_eq!(sub.gpu_classes, vec!["rtx_pro_6000".to_string()]);
    assert_eq!(sub.min_vram_bytes, Some(80u64 << 30));
    assert_eq!(sub.min_idle_secs, 120);
    assert_eq!(sub.cooldown_secs, 900);
    assert_eq!(sub.message.as_deref(), Some("submit Inkling backfill"));

    // Container socket must also fail closed on IdleNotifyList / IdleNotifyRemove while a host
    // subscription exists, without leaking or mutating host subscriptions.
    let cont_list_live = rpc(Who::Cont, &Request::IdleNotifyList { thread_id: None });
    assert!(
        !cont_list_live.ok && cont_list_live.idle_notify_subs.is_none(),
        "container socket must reject IdleNotifyList with live host sub: {cont_list_live:?}"
    );
    let cont_rm_live = rpc(
        Who::Cont,
        &Request::IdleNotifyRemove {
            sub_id: Some(sub.sub_id),
            thread_id: None,
            all: false,
        },
    );
    assert!(
        !cont_rm_live.ok,
        "container socket must reject IdleNotifyRemove by sub_id: {cont_rm_live:?}"
    );

    // 5. Verify Request::IdleNotifyList (unfiltered and filtered by thread_id).
    let list_all = rpc(Who::Host, &Request::IdleNotifyList { thread_id: None });
    assert!(list_all.ok, "{list_all:?}");
    let subs = list_all.idle_notify_subs.unwrap();
    assert_eq!(subs.len(), 1);
    assert_eq!(subs[0].sub_id, sub.sub_id);

    let list_filtered = rpc(
        Who::Host,
        &Request::IdleNotifyList {
            thread_id: Some("T3-other-thread".into()),
        },
    );
    assert!(list_filtered.ok);
    assert!(list_filtered.idle_notify_subs.unwrap().is_empty());

    // 6. Remove via Request::IdleNotifyRemove and confirm list is empty.
    let rm_reply = rpc(
        Who::Host,
        &Request::IdleNotifyRemove {
            sub_id: Some(sub.sub_id),
            thread_id: None,
            all: false,
        },
    );
    assert!(rm_reply.ok, "IdleNotifyRemove failed: {rm_reply:?}");

    let list_after = rpc(Who::Host, &Request::IdleNotifyList { thread_id: None });
    assert!(list_after.ok);
    assert!(list_after.idle_notify_subs.unwrap().is_empty());
}
