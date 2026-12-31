//! The listening sockets. `host`: each peer uid is its own side.
//! `container`: every peer is the container side. `arbiter`: the link of
//! gpu-arbiter, which runs NInfer, and nothing else.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

use crate::procs;
use crate::protocol::{
    now_unix, ArbiterEvent, ClientMsg, ExternalJobSignal, GpuAssignment, JobSpec, JobState,
    LeaseJob, LeaseRequest, PlaceMuxCmd, PlaceMuxEvent, Placement, ProviderCmd, ProviderEvent,
    Reply, Request, Resume, RunnerEvent, RunnerReport, Sig, SubmitRequest, EXTERNAL_GPU_PROTOCOL,
};
use crate::switch::config::secs;
use crate::switch::daemon::{
    behind_head, census, end_job, finish_run, placement, schedule_kill, Daemon,
};
use crate::switch::state::{Arbiter, Conn, Job, MuxNotice, NPhase, Police, Side, SideJobs, State};
use crate::switch::token::{Claim, Secret};
use crate::switch::view;

/// Carried by every line of a lease session; a client that misses it on
/// the first reply talks to a gpu-switch without leases.
pub const LEASE_PROTOCOL: u64 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Host,
    Container,
    Arbiter,
}

impl Role {
    pub fn of(name: &str) -> Option<Role> {
        match name {
            "host" => Some(Role::Host),
            "container" => Some(Role::Container),
            "arbiter" => Some(Role::Arbiter),
            _ => None,
        }
    }
}

pub async fn serve(d: Arc<Daemon>, listener: UnixListener, role: Role) {
    loop {
        let stream = match listener.accept().await {
            Ok((s, _)) => s,
            Err(e) => {
                eprintln!("gpu-switch: accept: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let cred = match stream.peer_cred() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("gpu-switch: peer credentials: {e}");
                continue;
            }
        };
        // SO_PEERCRED reports the pid in our (the host's) namespace.
        let pid = cred.pid().unwrap_or(0).max(0) as u32;
        let side = match role {
            Role::Host => Side::Host(cred.uid()),
            Role::Container => Side::Container,
            Role::Arbiter => {
                tokio::spawn(arbiter_connection(d.clone(), stream, pid));
                continue;
            }
        };
        // The connecting process's pid namespace, as it was when it connected: the socket may outlive it.
        let namespace = procs::PidNamespace::of(pid);
        tokio::spawn(connection(d.clone(), stream, side, pid, namespace));
    }
}

async fn write_line<T: serde::Serialize>(w: &mut OwnedWriteHalf, v: &T) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(v).expect("serializable");
    line.push(b'\n');
    w.write_all(&line).await
}

async fn write_line_buf<T: serde::Serialize>(
    w: &mut OwnedWriteHalf,
    v: &T,
    buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    buf.clear();
    serde_json::to_writer(&mut *buf, v).expect("serializable");
    buf.push(b'\n');
    w.write_all(buf).await
}

async fn write_lease<T: serde::Serialize>(w: &mut OwnedWriteHalf, v: &T) -> std::io::Result<()> {
    let mut v = serde_json::to_value(v).expect("serializable");
    if let Some(o) = v.as_object_mut() {
        o.insert("lease_protocol".into(), LEASE_PROTOCOL.into());
    }
    write_line(w, &v).await
}

fn validate_lease(spec: &JobSpec, group: &Option<String>) -> Result<(), String> {
    spec.validate()?;
    if spec.startup.is_some() && group.is_some() {
        return Err("GPU startup cannot join a shared group".into());
    }
    Ok(())
}

async fn connection(
    d: Arc<Daemon>,
    stream: UnixStream,
    side: Side,
    peer_pid: u32,
    namespace: Option<procs::PidNamespace>,
) {
    let (r, mut w) = stream.into_split();
    let mut lines = BufReader::new(r).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                let _ = write_line(&mut w, &Reply::error(format!("bad request: {e}"))).await;
                continue;
            }
        };
        let reply = match req {
            Request::Submit(request) => {
                runner_session(d, side, peer_pid, request, lines, w).await;
                return;
            }
            Request::Lease(request) => {
                lease_session(d, side, peer_pid, request, lines, w).await;
                return;
            }
            Request::PlaceMux => {
                place_mux_session(d, side, peer_pid, lines, w).await;
                return;
            }
            Request::Census { group } => Reply {
                census: Some(d.with(|s| census(s, side, group.as_deref()))),
                ..Reply::ok()
            },
            Request::StartupGate { resume, target } => {
                super::gpu_start::gate(&d, side, peer_pid, &resume, target).await
            }
            Request::RetainVram { resume, seconds } => {
                d.update(|s| super::retention::request(&d, s, side, peer_pid, &resume, seconds))
            }
            Request::SettleVram {
                resume,
                peak_bytes,
                headroom_bytes,
            } => d.update(|s| {
                super::retention::settle(&d, s, side, peer_pid, &resume, peak_bytes, headroom_bytes)
            }),
            Request::Timing { resume } => d.with(|s| {
                let Some(job) = s.job(side, resume.id) else {
                    return Reply::error("no such GPU lease");
                };
                if !job.lease
                    || job.runner_pid != peer_pid
                    || job.token != resume.token
                    || job.process_started != crate::procs::started(peer_pid)
                {
                    return Reply::error("grant timing requires the authenticated lease owner");
                }
                let at = crate::switch::state::monotonic_ns();
                let timing = job
                    .timing
                    .as_ref()
                    .map(|timing| timing.snapshot(at))
                    .unwrap_or_default();
                Reply::message(serde_json::to_string(&timing).expect("serializable"))
            }),
            Request::Release
            | Request::ShutdownStarted { .. }
            | Request::Failed { .. }
            | Request::Cancelled { .. }
            | Request::Ready(_)
            | Request::PreparationWait { .. }
            | Request::TransferPlace { .. }
            | Request::Preempted { .. } => Reply::error("request requires a lease session"),
            Request::ArbiterAttach => {
                Reply::error("arbiter_attach is for gpu-arbiter's own socket")
            }
            Request::ExternalProvider {
                provider,
                watch_runners,
                watch_ui,
            } => match side {
                Side::Host(peer_uid) => {
                    external_provider_session(
                        d,
                        peer_uid,
                        provider,
                        watch_runners,
                        watch_ui,
                        lines,
                        w,
                    )
                    .await;
                    return;
                }
                Side::Container => {
                    Reply::error("external_provider is only allowed on the host socket")
                }
            },
            Request::Status => {
                let wire = view::StatusReplyWire::ok(
                    d.with(|s| view::status_wire(&d, s, side, namespace.as_ref(), Instant::now())),
                );
                if write_line(&mut w, &wire).await.is_err() {
                    return;
                }
                continue;
            }
            Request::WatchStatus => {
                watch_status_session(d, side, namespace, lines, w).await;
                return;
            }
            Request::CardSnapshot => Reply {
                card_snapshot: Some(d.with(|s| {
                    super::card::snapshot(&d, s, side, namespace.as_ref())
                })),
                ..Reply::ok()
            },
            Request::WatchCard => {
                watch_card_session(d, side, namespace, lines, w).await;
                return;
            }
            Request::ServeStatus => Reply {
                serve: Some(d.with(|s| view::serve_status(&d, s, Instant::now()))),
                ..Reply::ok()
            },
            Request::Serve { on } => d.update(|s| set_serve(&d, s, on)),
            Request::SwitchGpu => d.update(switch_gpu),
            Request::SwitchNinfer => d.update(switch_ninfer),
            Request::SetPriority { job, priority } => {
                d.update(|s| set_priority(s, side, &job, &priority))
            }
            Request::Cancel { id } => d.update(|s| cancel(&d, s, side, id)),
            Request::Kill { handle } => d.update(|s| kill(&d, s, side, &handle)),
            Request::Wait { id } => wait(&d, side, id).await,
            Request::History { id, limit } => history(&d, side, id, limit).await,
            Request::SetHostCache { mib, apply_now } => d.update(|s| {
                s.host_cache_override = Some(mib);
                let active = s.ninfer_owns() && s.host_cache_current == Some(mib);
                pending_change(s, &format!("host cache {mib} MiB"), active, apply_now)
            }),
            Request::SetProfile { profile, apply_now } => {
                if !d.config.profiles.contains(&profile) {
                    Reply::error(format!(
                        "unknown profile {profile:?}; configured: {}",
                        d.config.profiles.join(", ")
                    ))
                } else {
                    d.update(|s| {
                        let active =
                            s.ninfer_owns() && s.profile_current.as_ref() == Some(&profile);
                        let what = format!("profile {profile}");
                        s.profile_override = Some(profile);
                        pending_change(s, &what, active, apply_now)
                    })
                }
            }
            Request::WatchNotify {
                ids,
                cluster,
                thread_id,
                message,
                fail_fast,
            } => d.update(|s| {
                match super::durable::register_watch(
                    &d,
                    s,
                    side,
                    ids,
                    cluster,
                    thread_id,
                    message,
                    fail_fast,
                ) {
                    Ok((watch, immediate)) => {
                        let msg = if immediate {
                            format!(
                                "watch #{}: target job(s) already terminal; T3 notification dispatched to {}",
                                watch.sub_id, watch.thread_id
                            )
                        } else {
                            format!(
                                "watch #{}: T3 thread {} will be notified directly on completion",
                                watch.sub_id, watch.thread_id
                            )
                        };
                        Reply {
                            ok: true,
                            message: Some(msg),
                            notify_watch: Some(watch),
                            ..Reply::default()
                        }
                    }
                    Err(e) => Reply::error(e),
                }
            }),
            Request::DeferWork(req) => d.update(|s| {
                match super::durable::defer_work(&d, s, side, req) {
                    Ok(view) => {
                        let wid = view.work_id.clone();
                        Reply {
                            ok: true,
                            message: Some(format!(
                                "deferred work {wid} saved to disk; run `gpu-run resume {wid}` or wait for T3 wake"
                            )),
                            claimed_work: Some(view.clone()),
                            pending_work: Some(vec![view]),
                            ..Reply::default()
                        }
                    }
                    Err(e) => Reply::error(e),
                }
            }),
            Request::ListPendingWork => Reply {
                ok: true,
                pending_work: Some(d.with(|s| super::durable::list_pending(s, side))),
                ..Reply::default()
            },
            Request::ClaimPendingWork { work_id } => d.update(|s| {
                match super::durable::claim_pending(&d, s, side, &work_id) {
                    Ok(view) => Reply {
                        ok: true,
                        message: Some(format!("claimed pending work {}", view.work_id)),
                        claimed_work: Some(view),
                        ..Reply::default()
                    },
                    Err(e) => Reply::error(e),
                }
            }),
            Request::CancelPendingWork { work_id } => d.update(|s| {
                match super::durable::cancel_pending(&d, s, side, &work_id) {
                    Ok(view) => Reply {
                        ok: true,
                        message: Some(format!("cancelled pending work {}", view.work_id)),
                        claimed_work: Some(view),
                        ..Reply::default()
                    },
                    Err(e) => Reply::error(e),
                }
            }),
            Request::WatchPendingWork => {
                watch_pending_work_session(d, side, lines, w).await;
                return;
            }
            Request::PrepareRestart {
                grace_secs,
                reason,
                checkpoint_dir,
                notify_thread,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::durable::prepare_restart(
                        &d,
                        s,
                        grace_secs,
                        reason,
                        checkpoint_dir,
                        notify_thread,
                    ) {
                        Ok(view) => {
                            let msg = if view.ready {
                                format!(
                                    "restart drain ready immediately (saved {} queued job(s))",
                                    view.saved_queued_jobs
                                )
                            } else {
                                format!(
                                    "restart drain started: waiting for {} active job(s) to checkpoint (saved {} queued job(s))",
                                    view.active_jobs_remaining, view.saved_queued_jobs
                                )
                            };
                            Reply {
                                ok: true,
                                message: Some(msg),
                                restart_drain: Some(view),
                                ..Reply::default()
                            }
                        }
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("prepare_restart is only allowed on the host socket")
                }
            },
            Request::CancelRestart => match side {
                Side::Host(_) => d.update(|s| match super::durable::cancel_restart(&d, s) {
                    Ok(()) => Reply::message("restart drain cancelled; GPU admissions resumed"),
                    Err(e) => Reply::error(e),
                }),
                Side::Container => {
                    Reply::error("cancel_restart is only allowed on the host socket")
                }
            },
            Request::ReportCheckpoint(mut report) => {
                let Some(resume) = report.resume.take() else {
                    if write_line(
                        &mut w,
                        &Reply::error("report_checkpoint outside a lease session requires resume credentials"),
                    )
                    .await
                    .is_err()
                    {
                        return;
                    }
                    continue;
                };
                d.update(|s| {
                    let id = match s.authenticate_active_lease(
                        side,
                        peer_pid,
                        &resume,
                        "report_checkpoint",
                    ) {
                        Ok(id) => id,
                        Err(e) => return Reply::error(e),
                    };
                    match super::durable::report_checkpoint(&d, s, side, id, report) {
                        Ok(view) => Reply {
                            ok: true,
                            message: Some(serde_json::to_string(&view).expect("serializable")),
                            claimed_work: Some(view),
                            ..Reply::default()
                        },
                        Err(e) => Reply::error(e),
                    }
                })
            }
            Request::RecordHistoricalRental { record, overwrite } => match side {
                Side::Host(_) => {
                    d.update(|s| match s.rentals.record_historical(*record, overwrite) {
                        Ok(saved) => {
                            super::persist::save_rentals(&d, s);
                            Reply::message(format!(
                                "recorded historical rental {} ({} / {})",
                                saved.rental_id, saved.device_alias, saved.provider
                            ))
                        }
                        Err(e) => Reply::error(e),
                    })
                }
                Side::Container => {
                    Reply::error("record_historical_rental is only allowed on the host socket")
                }
            },
            Request::RecordHistoricalDisk { record, overwrite } => match side {
                Side::Host(_) => {
                    d.update(|s| match s.disks.record_historical(*record, overwrite) {
                        Ok(saved) => {
                            super::persist::save_disks(&d, s);
                            Reply::message(format!(
                                "recorded historical disk {} ({} / {})",
                                saved.disk_id, saved.name, saved.provider
                            ))
                        }
                        Err(e) => Reply::error(e),
                    })
                }
                Side::Container => {
                    Reply::error("record_historical_disk is only allowed on the host socket")
                }
            },
            Request::RentalStop {
                target,
                reason,
                force,
                grace_secs,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::rental_gov::stop_machine(
                        &d,
                        s,
                        side,
                        &target,
                        reason,
                        force,
                        grace_secs,
                        now_unix(),
                    ) {
                        Ok(msg) => Reply::message(msg),
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("rental_stop is only allowed on the host socket")
                }
            },
            Request::RentalExtendDeadline {
                target,
                add_secs,
                deadline_unix,
                reason,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::rental_gov::extend_deadline(
                        &d,
                        s,
                        side,
                        &target,
                        add_secs,
                        deadline_unix,
                        reason,
                        now_unix(),
                    ) {
                        Ok(msg) => Reply::message(msg),
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("rental_extend_deadline is only allowed on the host socket")
                }
            },
            Request::RentalExtendIdle {
                target,
                secs,
                reason,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::rental_gov::extend_idle(
                        &d,
                        s,
                        side,
                        &target,
                        secs,
                        reason,
                        now_unix(),
                    ) {
                        Ok(msg) => Reply::message(msg),
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("rental_extend_idle is only allowed on the host socket")
                }
            },
            Request::EmergencyNinfer { reason } => match side {
                Side::Host(_) => d.update(|s| emergency_ninfer(&d, s, reason)),
                Side::Container => {
                    Reply::error("emergency_ninfer is only allowed on the host socket")
                }
            },
            Request::IdleNotifyAdd {
                thread_id,
                providers,
                gpu_classes,
                min_vram_bytes,
                min_idle_secs,
                cooldown_secs,
                message,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::durable::add_idle_notify_sub(
                        &d,
                        s,
                        side,
                        &thread_id,
                        providers,
                        gpu_classes,
                        min_vram_bytes,
                        min_idle_secs,
                        cooldown_secs,
                        message,
                    ) {
                        Ok(sub) => {
                            let prov = if sub.providers.is_empty() {
                                "any".to_string()
                            } else {
                                sub.providers.join(",")
                            };
                            let cls = if sub.gpu_classes.is_empty() {
                                "any".to_string()
                            } else {
                                sub.gpu_classes.join(",")
                            };
                            let vram = sub
                                .min_vram_bytes
                                .and_then(crate::status_view::size)
                                .map(|sz| format!(", min_vram={sz}"))
                                .unwrap_or_default();
                            let msg = format!(
                                "idle-notify #{}: T3-{} watching providers=[{prov}] classes=[{cls}]{vram} (min_idle={}s, cooldown={}s)",
                                sub.sub_id, sub.thread_id, sub.min_idle_secs, sub.cooldown_secs
                            );
                            Reply {
                                ok: true,
                                message: Some(msg),
                                idle_notify_sub: Some(sub),
                                ..Reply::default()
                            }
                        }
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("idle_notify_add is only allowed on the host socket")
                }
            },
            Request::IdleNotifyList { thread_id } => match side {
                Side::Host(_) => {
                    let subs = d.with(|s| {
                        super::durable::list_idle_notify_subs(s, side, thread_id.as_deref())
                    });
                    let msg = format!("{} idle-notify subscription(s)", subs.len());
                    Reply {
                        ok: true,
                        message: Some(msg),
                        idle_notify_subs: Some(subs),
                        ..Reply::default()
                    }
                }
                Side::Container => {
                    Reply::error("idle_notify_list is only allowed on the host socket")
                }
            },
            Request::IdleNotifyRemove {
                sub_id,
                thread_id,
                all,
            } => match side {
                Side::Host(_) => d.update(|s| {
                    match super::durable::remove_idle_notify_sub(
                        &d,
                        s,
                        side,
                        sub_id,
                        thread_id.as_deref(),
                        all,
                    ) {
                        Ok(removed) => Reply::message(format!(
                            "removed {removed} idle-notify subscription(s)"
                        )),
                        Err(e) => Reply::error(e),
                    }
                }),
                Side::Container => {
                    Reply::error("idle_notify_remove is only allowed on the host socket")
                }
            },
        };
        if write_line(&mut w, &reply).await.is_err() {
            return;
        }
    }
}

/// Bounds for `WatchStatus` frame spacing so bursts coalesce and steady streams match the daemon's
/// active poll interval (100 ms when polling at <=100 ms, up to 250 ms at default 4 Hz).
const LIVE_STATUS_PUSH_MIN: Duration = Duration::from_millis(100);
const LIVE_STATUS_PUSH_MAX: Duration = Duration::from_millis(250);
/// Keepalive spacing when an idle cardless daemon has no changes, staying well under the client's 5 s timeout.
const LIVE_STATUS_KEEPALIVE: Duration = Duration::from_secs(1);

async fn watch_status_session(
    d: Arc<Daemon>,
    side: Side,
    namespace: Option<procs::PidNamespace>,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    let _live = d.watch_live();
    let push_interval = secs(d.config.gpu_poll_interval_secs)
        .clamp(LIVE_STATUS_PUSH_MIN, LIVE_STATUS_PUSH_MAX);
    let mut changes = d.subscribe();
    changes.borrow_and_update();
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let initial = view::StatusReplyWire::ok(
        d.with(|s| view::status_wire(&d, s, side, namespace.as_ref(), Instant::now())),
    );
    if write_line_buf(&mut w, &initial, &mut buf).await.is_err() {
        return;
    }
    let mut last_sent = Instant::now();
    loop {
        // Without a configured card (no NVML poller bumping `changes`), keep elapsed timers ticking while jobs
        // run or NInfer lingers, and send a 1 s keepalive while idle so the client's read timeout stays clear.
        let tick = match !d.card.configured()
            && d.with(|s| {
                !s.queue_empty()
                    || s.all_running().next().is_some()
                    || s.empty_since.is_some()
                    || s.jobs().any(|j| j.state == JobState::Queued)
            })
        {
            true => push_interval,
            false => LIVE_STATUS_KEEPALIVE,
        };
        tokio::select! {
            line = lines.next_line() => match line {
                Ok(None) | Err(_) => return,
                Ok(Some(_)) => {}
            },
            changed = changes.changed() => {
                if changed.is_err() {
                    return;
                }
            }
            _ = tokio::time::sleep(tick) => {}
        }
        let wait = push_interval.saturating_sub(last_sent.elapsed());
        if !wait.is_zero() {
            tokio::select! {
                line = lines.next_line() => match line {
                    Ok(None) | Err(_) => return,
                    Ok(Some(_)) => {}
                },
                _ = tokio::time::sleep(wait) => {}
            }
        }
        changes.borrow_and_update();
        let reply = view::StatusReplyWire::ok(
            d.with(|s| view::status_wire(&d, s, side, namespace.as_ref(), Instant::now())),
        );
        if write_line_buf(&mut w, &reply, &mut buf).await.is_err() {
            return;
        }
        last_sent = Instant::now();
    }
}

async fn watch_card_session(
    d: Arc<Daemon>,
    side: Side,
    namespace: Option<procs::PidNamespace>,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    let _live = d.watch_live();
    let mut card_changes = d.subscribe_card();
    card_changes.borrow_and_update();
    let initial = Reply {
        card_snapshot: Some(d.with(|s| super::card::snapshot(&d, s, side, namespace.as_ref()))),
        ..Reply::ok()
    };
    if write_line(&mut w, &initial).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            line = lines.next_line() => match line {
                Ok(None) | Err(_) => return,
                Ok(Some(_)) => {}
            },
            changed = card_changes.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
        card_changes.borrow_and_update();
        let reply = Reply {
            card_snapshot: Some(d.with(|s| super::card::snapshot(&d, s, side, namespace.as_ref()))),
            ..Reply::ok()
        };
        if write_line(&mut w, &reply).await.is_err() {
            return;
        }
    }
}

async fn watch_pending_work_session(
    d: Arc<Daemon>,
    side: Side,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    let (watcher_id, initial, mut rx) = d.with(|s| super::durable::attach_work_watcher(s, side));
    let hello = Reply {
        ok: true,
        pending_work: Some(initial),
        ..Reply::default()
    };
    if write_line(&mut w, &hello).await.is_err() {
        d.with(|s| super::durable::detach_work_watcher(s, watcher_id));
        return;
    }
    loop {
        tokio::select! {
            line = lines.next_line() => match line {
                Ok(None) | Err(_) => break,
                Ok(Some(_)) => {}
            },
            item = rx.recv() => match item {
                Some(view) => {
                    let reply = Reply {
                        ok: true,
                        claimed_work: Some(view),
                        ..Reply::default()
                    };
                    if write_line(&mut w, &reply).await.is_err() {
                        break;
                    }
                }
                None => break,
            },
        }
    }
    d.with(|s| super::durable::detach_work_watcher(s, watcher_id));
}

/// Phase words only: the host user reads this.
fn set_serve(d: &Daemon, s: &mut State, on: bool) -> Reply {
    let was = s.serve_wanted;
    s.serve_wanted = on;
    let now = Instant::now();
    let word = view::serve_word(s, now);
    let message = match (on, was) {
        (true, true) => format!("serving already on ({word})"),
        (false, false) => {
            if s.ninfer_owns() {
                s.switch_requested = true;
                s.ninfer.switch_target_model = None;
                format!("serving off: stopping on-demand NInfer ({word})")
            } else {
                format!("serving already off ({word})")
            }
        }
        (true, false) => {
            s.ninfer.retry_at = None;
            if s.ninfer.phase == NPhase::Idle && s.queue_empty() {
                s.skip_linger = true;
                "serving on: NInfer queues for the GPU now".into()
            } else {
                format!("serving on: NInfer queues for the GPU once the queue is empty ({word})")
            }
        }
        (false, true) => {
            s.switch_to_ninfer = false;
            s.ninfer.switch_target_model = None;
            if s.ninfer_owns() {
                s.switch_requested = true;
                format!("serving off: stopping NInfer ({word})")
            } else {
                format!("serving off ({word})")
            }
        }
    };
    eprintln!("gpu-switch: {message}");
    Reply {
        message: Some(message),
        serve: Some(view::serve_status(d, s, now)),
        ..Reply::ok()
    }
}

fn switch_gpu(s: &mut State) -> Reply {
    if !s.serve_wanted && !s.ninfer_owns() && s.ninfer.phase != NPhase::Queued {
        return Reply::message("serving is off: jobs already run in line order, no switch needed");
    }
    match s.ninfer.phase {
        NPhase::Starting | NPhase::Serving => {
            let waiting = s
                .jobs()
                .filter(|j| j.state == JobState::Queued && !j.spec.idle_only)
                .count();
            if waiting == 0 {
                return Reply::error(
                    "nothing queued; switch-gpu hands the GPU to queued work. Submit with 'gpu-run submit' first",
                );
            }
            s.switch_requested = true;
            Reply::message(format!(
                "switching: NInfer stops after its in-flight requests, then {waiting} queued job(s) run in line order"
            ))
        }
        NPhase::Stopping | NPhase::Releasing => Reply::message("NInfer is already stopping"),
        NPhase::Queued => Reply::message("the GPU belongs to the line; NInfer waits in it"),
        NPhase::Idle => Reply::message("the GPU already belongs to the line"),
    }
}

/// The exact guarantee, also in the README and the status text.
pub const NINFER_FRONT_GUARANTEE: &str = "nothing waiting starts before NInfer";

fn switch_ninfer(s: &mut State) -> Reply {
    let was = s.serve_wanted;
    s.serve_wanted = true;
    s.ninfer.retry_at = None;
    if s.ninfer_owns() {
        return Reply::message(format!(
            "NInfer already holds the GPU ({})",
            view::serve_word(s, Instant::now())
        ));
    }
    if s.switch_to_ninfer {
        return Reply::message("already switching to NInfer");
    }
    s.switch_to_ninfer = true;
    if s.ninfer.phase == NPhase::Queued {
        s.ninfer.key = crate::protocol::Placement { class: 0, ns: 0 };
    }
    let resident = s.running().count();
    let queued = s.jobs().filter(|j| j.state == JobState::Queued).count();
    let on = if was { "" } else { "serving on; " };
    Reply::message(format!(
        "{on}switching to NInfer: it starts once the {resident} GPU-resident job(s) finish; \
         {queued} queued keep their order ({NINFER_FRONT_GUARANTEE})"
    ))
}

/// Host-only emergency NInfer handover: forces `serve_wanted = true`, `switch_to_ninfer = true`,
/// moves queued NInfer to the front, and schedules 4-step signal escalation
/// (`SIGINT -> 60s -> SIGINT -> 30s -> SIGTERM -> 5s -> SIGKILL`) on every active local job
/// while leaving external GPU jobs untouched.
fn emergency_ninfer(d: &Daemon, s: &mut State, reason: Option<String>) -> Reply {
    let why = reason
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .unwrap_or("emergency NInfer handover");
    let end_msg = format!("emergency-ninfer: {why}");
    s.serve_wanted = true;
    s.switch_to_ninfer = true;
    s.switch_requested = false;
    s.ninfer.retry_at = None;
    if s.ninfer.phase == NPhase::Queued {
        s.ninfer.key = Placement { class: 0, ns: 0 };
    }
    let steps = [
        (Duration::ZERO, Sig::Int),
        (Duration::from_secs(60), Sig::Int),
        (Duration::from_secs(30), Sig::Term),
        (Duration::from_secs(5), Sig::Kill),
    ];
    let mut signaled = 0usize;
    for side in s.sides.values_mut() {
        for job in side.jobs.values_mut() {
            if !job.is_external() && matches!(job.state, JobState::Running | JobState::Stopping) {
                job.end_reason = Some((JobState::Killed, end_msg.clone()));
                schedule_kill(job, &steps);
                signaled += 1;
            }
        }
    }
    let now = Instant::now();
    let serve = view::serve_status(d, s, now);
    let message = format!(
        "emergency NInfer handover started (phase {}, {} local job(s) scheduled for SIGINT/SIGINT+60s/SIGTERM+30s/SIGKILL+5s): {why}",
        serve.phase, signaled
    );
    eprintln!("gpu-switch: {message}");
    Reply {
        message: Some(message),
        serve: Some(serve),
        ..Reply::ok()
    }
}

/// Common tail of set-host-cache and set-profile.
fn pending_change(s: &mut State, what: &str, active: bool, apply_now: bool) -> Reply {
    if active {
        return Reply::message(format!("{what} is already active"));
    }
    if apply_now && matches!(s.ninfer.phase, NPhase::Starting | NPhase::Serving) {
        s.restart_requested = true;
        return Reply::message(format!(
            "{what}: restarting NInfer now; the line stays behind it"
        ));
    }
    let when = if apply_now {
        "NInfer is not serving, it applies at its next start"
    } else {
        "applies at the next NInfer start ('--apply-now' restarts a serving NInfer)"
    };
    Reply::message(format!("{what} pending; {when}"))
}

/// A queued lease client is turned away by closing its connection or notifying its mux session.
pub(crate) fn hang_up_with_reason(job: &mut Job, reason: &str) {
    if job.is_lease() {
        if let Conn::MuxClient { client_id, tx } = &job.conn {
            let _ = tx.send(MuxNotice::Closed {
                client_id: client_id.clone(),
                reason: reason.to_owned(),
            });
        }
        job.conn = Conn::Client(mpsc::unbounded_channel().0);
    }
}

/// A queued lease client is turned away by closing its connection.
pub(crate) fn hang_up(job: &mut Job) {
    hang_up_with_reason(job, "closed by gpu-switch");
}

/// Keep the session token, preparation and grant identity intact. Only the
/// daemon's current scheduling fields change, including across reattachment.
fn set_priority(s: &mut State, side: Side, target: &str, value: &str) -> Reply {
    use super::state::Entry;
    use crate::protocol::{format_priority, parse_priority_arg};

    let (priority, max_priority) = match parse_priority_arg(value) {
        Ok(p) => p.fields(),
        Err(reason) => return Reply::error(reason),
    };
    let Some(job) = s.sides.get(&side).and_then(|own| {
        let id = target.parse::<u64>().ok().or_else(|| {
            target.strip_prefix(own.prefix.as_str())?.parse::<u64>().ok()
        })?;
        own.jobs.get(&id)
    }) else {
        return Reply::error("no such job on your side");
    };
    if job.state != JobState::Queued {
        return Reply::error(format!("{} is {}, not queued", job.handle, job.state.as_str()));
    }
    let spec = &job.spec;
    if spec.idle_only && max_priority.is_some() {
        return Reply::error("max priority cannot be combined with --idle-only");
    }
    let id = job.id;
    let entry = Entry::Job(side, id);
    let handle = job.handle.clone();
    let shown = format_priority(priority, max_priority, spec.idle_only);
    if (spec.priority, spec.max_priority) != (priority, max_priority) {
        let original_rank = s.line_rank(job.key, entry);
        let job = s.job_mut(side, id).expect("same queued job");
        job.spec.priority = priority;
        job.spec.max_priority = max_priority;
        super::daemon::reposition(s, side, id, original_rank);
    }
    let pos = s.line().iter().position(|(_, e)| *e == entry).expect("queued") + 1;
    Reply::message(format!("{handle}: priority {shown}, position {pos}"))
}

fn cancel(d: &Daemon, s: &mut State, side: Side, id: u64) -> Reply {
    let Some(job) = s.job_mut(side, id) else {
        return Reply::error(format!("no job {id}"));
    };
    let grace = secs(
        job.spec
            .kill_grace_secs
            .or(job.shutdown_grace_secs)
            .unwrap_or(d.config.job_kill_grace_secs),
    );
    match job.state {
        JobState::Queued => {
            job.runner(RunnerEvent::Cancel);
            hang_up_with_reason(job, "cancelled while queued");
            end_job(
                &d,
                s,
                side,
                id,
                JobState::Cancelled,
                "cancelled while queued".into(),
            );
            Reply::message(format!("job {id} removed from the line"))
        }
        JobState::Running => {
            let ext_signal = job
                .assigned_gpu
                .clone()
                .map(|gpu_id| (gpu_id, job.handle.clone()));
            job.end_reason = Some((JobState::Cancelled, "cancelled while running".into()));
            schedule_kill(job, &[(Duration::ZERO, Sig::Term), (grace, Sig::Kill)]);
            if let Some((gpu_id, handle)) = ext_signal {
                super::external::notify_job_signal(
                    s,
                    &gpu_id,
                    &handle,
                    ExternalJobSignal::Cancel,
                    "cancelled while running",
                );
            }
            Reply::message(format!(
                "job {id}: SIGTERM, SIGKILL after {}s",
                grace.as_secs_f64()
            ))
        }
        st => Reply::error(format!("job {id} already {}", st.as_str())),
    }
}

/// A host user kills a container job by handle.
fn kill(d: &Daemon, s: &mut State, viewer: Side, handle: &str) -> Reply {
    let Side::Host(uid) = viewer else {
        return Reply::error("only the host side may kill another side's jobs");
    };
    let found = s
        .sides
        .get(&Side::Container)
        .and_then(|sj| sj.jobs.values().find(|j| j.handle == handle && j.active()))
        .map(|j| j.id);
    let Some(id) = found else {
        return Reply::error(format!("no active job {handle} on the container side"));
    };
    let by = procs::username(uid).unwrap_or_else(|| format!("uid {uid}"));
    let reason = format!("killed by {by}");
    let int_term = secs(d.config.sigint_to_sigterm_secs);
    let term_kill = secs(d.config.sigterm_to_sigkill_secs);
    let job = s.job_mut(Side::Container, id).expect("found");
    match job.state {
        JobState::Queued => {
            job.runner(RunnerEvent::Cancel);
            hang_up_with_reason(job, &reason);
            end_job(&d, s, Side::Container, id, JobState::Killed, reason);
            Reply::message(format!("{handle} removed from the line"))
        }
        _ => {
            let ext_signal = job
                .assigned_gpu
                .clone()
                .map(|gpu_id| (gpu_id, job.handle.clone(), reason.clone()));
            job.end_reason = Some((JobState::Killed, reason));
            schedule_kill(
                job,
                &[
                    (Duration::ZERO, Sig::Int),
                    (int_term, Sig::Term),
                    (term_kill, Sig::Kill),
                ],
            );
            if let Some((gpu_id, handle, why)) = ext_signal {
                super::external::notify_job_signal(
                    s,
                    &gpu_id,
                    &handle,
                    ExternalJobSignal::Kill,
                    &why,
                );
            }
            Reply::message(format!(
                "{handle}: SIGINT, SIGTERM after {}s, SIGKILL {}s later",
                int_term.as_secs_f64(),
                term_kill.as_secs_f64()
            ))
        }
    }
}

async fn wait(d: &Arc<Daemon>, side: Side, id: u64) -> Reply {
    let done = d
        .wait_for(|s| match s.job(side, id) {
            None => Some(false),
            Some(j) if j.state.is_terminal() => Some(true),
            Some(_) => None,
        })
        .await;
    let job = match done {
        true => d.with(|s| s.job(side, id).map(|j| view::own_job_of(s, side, j))),
        false => None,
    };
    match job {
        Some(job) => Reply { job: Some(job), ..Reply::ok() },
        None => history(d, side, Some(id), None).await,
    }
}

/// The viewer's finished jobs from the history on disk, read off the runtime's threads: job `id`, or the last
/// `limit` (default 50) written. An id the side never issued is not looked for.
async fn history(d: &Arc<Daemon>, side: Side, id: Option<u64>, limit: Option<usize>) -> Reply {
    let issued = d.with(|s| s.sides.get(&side).map_or(1, |sj| sj.next_id));
    if let Some(id) = id.filter(|&id| id >= issued) {
        return Reply::error(format!("no job {id}"));
    }
    let d = d.clone();
    let read = tokio::task::spawn_blocking(move || match id {
        Some(id) => d.history.find(side, id).map(|job| Reply { job: Some(job), ..Reply::ok() }),
        None => Some(Reply { history: Some(d.history.recent(side, limit.unwrap_or(50))), ..Reply::ok() }),
    })
    .await;
    match (read, id) {
        (Ok(Some(reply)), _) => reply,
        (Ok(None), Some(id)) => Reply::error(format!("no job {id}")),
        (Ok(None), None) | (Err(_), _) => Reply::error("the history cannot be read"),
    }
}

fn side_prefix(s: &State, side: Side) -> String {
    match side {
        Side::Container => "n".into(),
        Side::Host(uid) => {
            let first = procs::username(uid)
                .and_then(|n| n.chars().next())
                .filter(|c| c.is_ascii_alphabetic())
                .map(|c| c.to_ascii_lowercase());
            let taken = |p: &str| s.sides.iter().any(|(o, sj)| *o != side && sj.prefix == p);
            match first {
                Some(c) if c != 'n' && !taken(&c.to_string()) => c.to_string(),
                _ => format!("u{uid}-"),
            }
        }
    }
}

/// A new queued job at its place in the line.
#[allow(clippy::too_many_arguments)]
/// Where a new job enters the line.
#[derive(Clone, Copy)]
enum Arrival {
    Fresh,
    /// Released and asking again: behind the head, before fresh waiters.
    Requeued,
    /// Resumed at the place its token proves.
    At(Placement),
}

/// What a new job brings to the line.
struct NewJob<'a> {
    spec: JobSpec,
    cmd: Vec<String>,
    label: Option<String>,
    group: Option<String>,
    cwd: String,
    log_dir: Option<&'a str>,
    arrival: Arrival,
    /// A place: it prepares only once told.
    prepares: bool,
    /// True when `cmd` acquires its own `gpu_queue.Lease` / `PlaceWaiter` on `gpu-run resume`.
    self_leased: bool,
}

fn new_job(
    s: &mut State,
    secret: &Secret,
    side: Side,
    peer_pid: u32,
    conn: Conn,
    new: NewJob,
) -> u64 {
    let NewJob {
        spec,
        cmd,
        label,
        group,
        cwd,
        log_dir,
        arrival,
        prepares,
        self_leased,
    } = new;
    if !s.sides.contains_key(&side) {
        let prefix = side_prefix(s, side);
        s.sides.insert(
            side,
            SideJobs {
                prefix,
                next_id: 1,
                jobs: BTreeMap::new(),
            },
        );
    }
    let share = spec.share.clone().unwrap_or_else(|| side.pool());
    let entered_ns = super::state::monotonic_ns();
    // A yielded worker can return as a new lease or mux place. Its checkpoint
    // flag is not an entitlement to a recovery position.
    let recovery = matches!(arrival, Arrival::Requeued) && !spec.cooperative;
    let key = match arrival {
        Arrival::Requeued if recovery => behind_head(s, spec.idle_only),
        Arrival::At(key) => key,
        Arrival::Fresh | Arrival::Requeued => placement(s, &s.line(), &spec, &share, entered_ns),
    };
    let requeued = recovery || key.class == 0;
    let token = secret.token(&Claim {
        side,
        spec: &spec,
        group: group.as_deref(),
        key,
    });
    let lease = matches!(conn, Conn::Client(_) | Conn::MuxClient { .. });
    let sj = s.sides.get_mut(&side).expect("inserted");
    let id = sj.next_id;
    sj.next_id += 1;
    let handle = format!("{}{id}", sj.prefix);
    let log = log_dir
        .map(|d| format!("{}/{id}.log", d.trim_end_matches('/')))
        .unwrap_or_default();
    let label = Some(
        label
            .filter(|name| !name.trim().is_empty())
            .or_else(|| spec.identity.as_ref().map(|id| id.default_label()))
            .unwrap_or_else(|| format!("execution-{handle}")),
    );
    sj.jobs.insert(
        id,
        Job {
            gpu_start: None,
            retention: None,
            settled_vram: None,
            terminal_status: None,
            violations: Vec::new(),
            alerts: Vec::new(),
            alerts_fired: std::collections::HashSet::new(),
            pending_alerts: Vec::new(),
            train_efficiency_checked: false,
            alert_batch_flushed_run: 0,
            no_util_budget_warned_run: 0,
            no_util_budget_stage: 0,
            main_phase_started_at: None,
            run_telem_baseline_secs: 0.0,
            lineage: crate::agent_detect::capture_supervisor_lineage(peer_pid),
            boosted_nice: std::collections::HashMap::new(),
            device_lost: Vec::new(),
            gpu_processes: Vec::new(),
            host_memory_used_bytes: None,
            ready_memory: None,
            cpu_cores: None,
            archived: false,
            id,
            handle,
            side,
            spec,
            share,
            cmd,
            label,
            group,
            lease,
            token,
            cwd,
            log,
            state: JobState::Queued,
            exit_code: None,
            signal: None,
            error: None,
            runner_pid: peer_pid,
            conn,
            departing: false,
            pid_inner: None,
            // A lease client's grant covers its own process tree.
            pid_host: lease.then_some(peer_pid),
            submitted_at: now_unix(),
            entered_ns,
            started_at: None,
            finished_at: None,
            key,
            requeued,
            runs: 0,
            admitted_at: None,
            yield_sent: false,
            kill: None,
            end_reason: None,
            shutdown_grace_secs: None,
            shutdown: None,
            process_started: crate::procs::started(peer_pid),
            police: Police::default(),
            timing: Some(super::timing::Timing::default()),
            telemetry: Default::default(),
            reason: None,
            blocker: None,
            place: prepares.then(super::preparation::Place::default),
            transferred_from: None,
            assigned_gpu: None,
            turn_receipts: Vec::new(),
            archived_receipts: 0,
            train_efficiency: Default::default(),
            checkpoint_saved: false,
            self_leased,
            cached_terminal_json: None,
        },
    );
    id
}

fn explicit_label<'a>(label: Option<&'a str>, handle: Option<&str>) -> Option<&'a str> {
    let trimmed = label.map(str::trim).filter(|s| !s.is_empty())?;
    if handle.is_some_and(|h| trimmed.strip_prefix("execution-") == Some(h)) {
        return None;
    }
    Some(trimmed)
}

fn strip_trailing_digits(s: &str) -> (&str, bool) {
    let stem = s.trim_end_matches(|c: char| c.is_ascii_digit());
    (stem, stem.len() < s.len())
}

fn is_turn_stem(stem: &str) -> bool {
    let norm = stem.trim_end_matches(|c: char| matches!(c, '_' | '-' | '.'));
    matches!(
        norm.to_ascii_lowercase().as_str(),
        "step"
            | "turn"
            | "slice"
            | "iter"
            | "iteration"
            | "round"
            | "chunk"
            | "epoch"
            | "part"
            | "stage"
            | "wave"
    )
}

fn sub_names_compatible(a: Option<&str>, b: Option<&str>) -> bool {
    if a == b {
        return true;
    }
    let (Some(sa), Some(sb)) = (a, b) else {
        return false;
    };
    let (stem_a, digits_a) = strip_trailing_digits(sa);
    let (stem_b, digits_b) = strip_trailing_digits(sb);
    !stem_a.is_empty() && stem_a == stem_b && (digits_a || digits_b)
}

fn sub_names_incrementing_turn(
    a: Option<&str>,
    b: Option<&str>,
    same_explicit_label: bool,
) -> bool {
    if a == b {
        return true;
    }
    let (Some(sa), Some(sb)) = (a, b) else {
        return false;
    };
    let (stem_a, digits_a) = strip_trailing_digits(sa);
    let (stem_b, digits_b) = strip_trailing_digits(sb);
    if stem_a.is_empty() || stem_a != stem_b || !(digits_a || digits_b) {
        return false;
    }
    same_explicit_label || is_turn_stem(stem_a)
}

/// Finds a previously `Preempted` or `Yielded` (cooperative) job on `side` that this incoming
/// lease or place is continuing, either explicitly (`continue_job`) or automatically via same
/// process, shared supervisor lineage, or matching structured identity.
fn find_yielded_continuation(
    s: &State,
    side: Side,
    lineage: &[(u32, u64)],
    new: &NewJob,
    continue_job: Option<u64>,
) -> Result<Option<u64>, String> {
    if let Some(target_id) = continue_job {
        let Some(job) = s.job(side, target_id) else {
            return Err(format!("cannot continue job {target_id}: no such job on your side"));
        };
        if job.state == JobState::Preempted {
            return Ok(Some(target_id));
        }
        if !new.spec.cooperative {
            return Err("continue_job requires a cooperative lease (or a preempted job)".into());
        }
        if !job.spec.cooperative {
            return Err(format!("cannot continue job {}: job is not cooperative", job.handle));
        }
        if job.state != JobState::Yielded {
            return Err(format!(
                "cannot continue job {}: state is {}, expected yielded or preempted",
                job.handle,
                job.state.as_str()
            ));
        }
        return Ok(Some(target_id));
    }
    let Some(sj) = s.sides.get(&side) else {
        return Ok(None);
    };
    let new_explicit_label = explicit_label(new.label.as_deref(), None);
    let peer_ident = lineage.first().copied();
    let new_runner = new
        .spec
        .execution_target
        .as_ref()
        .and_then(|t| t.runner.as_deref());

    // First look for a `Preempted` job on `side` (whether cooperative or not) so a rerun
    // continues under the same ID and preserves its original place in line.
    let mut best_preempted: Option<(u8, f64, u64)> = None;
    for cand in sj.jobs.values() {
        if cand.state != JobState::Preempted {
            continue;
        }
        let cand_runner = cand
            .spec
            .execution_target
            .as_ref()
            .and_then(|t| t.runner.as_deref());
        if cand.spec.mode != new.spec.mode
            || cand.spec.category != new.spec.category
            || cand.spec.agent_id != new.spec.agent_id
            || cand.spec.cluster != new.spec.cluster
            || cand.group != new.group
            || cand_runner != new_runner
        {
            continue;
        }
        let cand_explicit_label = explicit_label(cand.label.as_deref(), Some(&cand.handle));
        let same_explicit_label =
            new_explicit_label.is_some() && new_explicit_label == cand_explicit_label;
        let same_identity = match (&cand.spec.identity, &new.spec.identity) {
            (Some(a), Some(b)) => {
                a.kind == b.kind
                    && a.main_name == b.main_name
                    && a.sub_name == b.sub_name
                    && a.git_commit == b.git_commit
                    && a.git_branch == b.git_branch
            }
            _ => false,
        };
        let tier = if peer_ident.is_some()
            && cand.lineage.first().copied() == peer_ident
            && match (&cand.spec.identity, &new.spec.identity) {
                (Some(a), Some(b)) => {
                    a.kind == b.kind && a.main_name == b.main_name && a.sub_name == b.sub_name
                }
                (None, None) => {
                    same_explicit_label
                        || (new_explicit_label.is_none()
                            && cand_explicit_label.is_none()
                            && cand.spec.execution_target == new.spec.execution_target)
                }
                _ => false,
            } {
            Some(3u8)
        } else if lineage.len() > 1
            && cand.lineage.len() > 1
            && lineage[1..].iter().any(|anc| cand.lineage[1..].contains(anc))
            && (same_identity || (cand.spec.identity.is_none() && new.spec.identity.is_none() && same_explicit_label))
        {
            Some(2u8)
        } else if same_identity
            || (matches!(new.arrival, Arrival::Requeued) && same_explicit_label)
        {
            Some(1u8)
        } else {
            None
        };
        let Some(tier) = tier else {
            continue;
        };
        let finished = cand.finished_at.unwrap_or(0.0);
        let replace = match best_preempted {
            None => true,
            Some((bt, bf, bid)) => {
                (tier > bt)
                    || (tier == bt && finished.total_cmp(&bf) == std::cmp::Ordering::Greater)
                    || (tier == bt
                        && finished.total_cmp(&bf) == std::cmp::Ordering::Equal
                        && cand.id > bid)
            }
        };
        if replace {
            best_preempted = Some((tier, finished, cand.id));
        }
    }
    if let Some((_, _, id)) = best_preempted {
        return Ok(Some(id));
    }

    if !new.spec.cooperative {
        return Ok(None);
    }
    let mut best: Option<(u8, f64, u64)> = None;
    for cand in sj.jobs.values() {
        if cand.state != JobState::Yielded || !cand.spec.cooperative {
            continue;
        }
        if cand.spec.mode != new.spec.mode
            || cand.spec.category != new.spec.category
            || cand.spec.agent_id != new.spec.agent_id
            || cand.spec.cluster != new.spec.cluster
            || cand.group != new.group
        {
            continue;
        }
        let cand_explicit_label = explicit_label(cand.label.as_deref(), Some(&cand.handle));
        let same_explicit_label =
            new_explicit_label.is_some() && new_explicit_label == cand_explicit_label;

        let tier = if peer_ident.is_some()
            && cand.lineage.first().copied() == peer_ident
            && match (&cand.spec.identity, &new.spec.identity) {
                (Some(a), Some(b)) => a.kind == b.kind && a.main_name == b.main_name,
                _ => true,
            } {
            Some(3u8)
        } else if lineage.len() > 1
            && cand.lineage.len() > 1
            && lineage[1..].iter().any(|anc| cand.lineage[1..].contains(anc))
            && match (&cand.spec.identity, &new.spec.identity) {
                (Some(a), Some(b)) => {
                    a.kind == b.kind
                        && a.main_name == b.main_name
                        && sub_names_compatible(a.sub_name.as_deref(), b.sub_name.as_deref())
                }
                (None, None) => same_explicit_label && cand.spec.turn_secs == new.spec.turn_secs,
                _ => false,
            }
        {
            Some(2u8)
        } else if let (Some(a), Some(b)) = (&cand.spec.identity, &new.spec.identity) {
            if a.kind == b.kind
                && a.main_name == b.main_name
                && a.git_commit == b.git_commit
                && a.git_branch == b.git_branch
                && sub_names_incrementing_turn(
                    a.sub_name.as_deref(),
                    b.sub_name.as_deref(),
                    same_explicit_label,
                )
            {
                Some(1u8)
            } else {
                None
            }
        } else {
            None
        };

        let Some(tier) = tier else {
            continue;
        };
        let finished = cand.finished_at.unwrap_or(0.0);
        let replace = match best {
            None => true,
            Some((bt, bf, bid)) => {
                (tier > bt)
                    || (tier == bt && finished.total_cmp(&bf) == std::cmp::Ordering::Greater)
                    || (tier == bt && finished.total_cmp(&bf) == std::cmp::Ordering::Equal && cand.id > bid)
            }
        };
        if replace {
            best = Some((tier, finished, cand.id));
        }
    }
    Ok(best.map(|(_, _, id)| id))
}

/// Re-enters a previously `Yielded` (cooperative) or `Preempted` job under its original ID and
/// handle, keeping `runs`, `turn_receipts`, `alerts_fired`, `alerts`, `violations`, `device_lost`,
/// `telemetry`, `timing`, and `train_efficiency_checked`.
/// - `Preempted` continuations keep their original `key` and `entered_ns` (`requeued = true`) so
///   preempted jobs do not lose their place in the queue.
/// - `Yielded` cooperative continuations use ordinary queue placement (no preferential shortcut).
fn continue_yielded_job(
    s: &mut State,
    secret: &Secret,
    side: Side,
    id: u64,
    peer_pid: u32,
    lineage: Vec<(u32, u64)>,
    conn: Conn,
    new: NewJob,
) -> u64 {
    let NewJob {
        spec,
        cmd,
        label,
        group,
        cwd,
        prepares,
        self_leased,
        ..
    } = new;
    let share = spec.share.clone().unwrap_or_else(|| side.pool());
    let (was_preempted, orig_entered_ns, orig_key) = {
        let prev = s.job(side, id).expect("continued job exists");
        (prev.state == JobState::Preempted, prev.entered_ns, prev.key)
    };
    let (entered_ns, key, requeued) = if was_preempted {
        (orig_entered_ns, orig_key, true)
    } else {
        let now_ns = super::state::monotonic_ns();
        let k = placement(s, &s.line(), &spec, &share, now_ns);
        (now_ns, k, false)
    };
    let token = secret.token(&Claim {
        side,
        spec: &spec,
        group: group.as_deref(),
        key,
    });
    let lease = matches!(conn, Conn::Client(_) | Conn::MuxClient { .. });
    let job = s.job_mut(side, id).expect("continued job exists");
    let updated_label = label
        .filter(|name| !name.trim().is_empty())
        .or_else(|| spec.identity.as_ref().map(|ident| ident.default_label()));
    if let Some(lbl) = updated_label {
        job.label = Some(lbl);
    }
    let keep_pending =
        spec.category == crate::protocol::Category::Train && !job.train_efficiency_checked;
    if !keep_pending {
        job.pending_alerts.clear();
    }
    job.spec = spec;
    if !cmd.is_empty() {
        job.cmd = cmd;
    }
    if !cwd.is_empty() {
        job.cwd = cwd;
    }
    job.self_leased = self_leased;
    job.share = share;
    job.group = group;
    job.lease = lease;
    job.token = token;
    job.state = JobState::Queued;
    job.assigned_gpu = None;
    job.archived = false;
    job.exit_code = None;
    job.signal = None;
    job.error = None;
    job.runner_pid = peer_pid;
    job.conn = conn;
    job.departing = false;
    job.pid_inner = None;
    job.pid_host = lease.then_some(peer_pid);
    job.finished_at = None;
    job.entered_ns = entered_ns;
    job.key = key;
    job.requeued = requeued;
    job.admitted_at = None;
    job.main_phase_started_at = None;
    job.yield_sent = false;
    job.kill = None;
    job.end_reason = None;
    job.terminal_status = None;
    job.shutdown = None;
    job.retention = None;
    job.gpu_start = None;
    job.settled_vram = None;
    job.gpu_processes.clear();
    job.host_memory_used_bytes = None;
    job.ready_memory = None;
    job.cpu_cores = None;
    job.process_started = crate::procs::started(peer_pid);
    job.lineage = lineage;
    job.police = Police::default();
    job.reason = None;
    job.blocker = None;
    job.place = prepares.then(super::preparation::Place::default);
    job.transferred_from = None;
    job.checkpoint_saved = false;
    job.cached_terminal_json = None;
    id
}

/// Why a lease session attaches to no job.
enum Gone {
    Refused(String),
    /// Its client gave the place to this process.
    Transferred(crate::protocol::ProcessIdentity),
    /// The daemon revoked this idle-only place before it could resume.
    Revoked(String),
}
impl From<String> for Gone {
    fn from(error: String) -> Self {
        Gone::Refused(error)
    }
}

/// How a resuming client's job came back.
struct Resumed {
    id: u64,
    /// gpu-switch had lost the job and registered it again at the place its token proves, untold.
    reregistered: bool,
    /// The client gave its place away: the place's owner now; nothing was attached.
    transferred: Option<crate::protocol::ProcessIdentity>,
    /// The idle-only place was revoked while the client was detached; nothing was attached.
    revoked: Option<String>,
}

/// A resuming client's job: re-attached if gpu-switch kept it, else
/// registered again, at the place its token proves.
fn resume_job(
    d: &Daemon,
    s: &mut State,
    side: Side,
    peer_pid: u32,
    conn: Conn,
    new: NewJob,
    resume: &Resume,
) -> Result<Resumed, String> {
    if let Some(job) = s
        .job_mut(side, resume.id)
        .filter(|j| j.token == resume.token)
    {
        if new.spec.startup != job.spec.startup {
            return Err("cannot change GPU startup on resume".into());
        }
        if let Some(owner) = super::preparation::transferred_from(job, peer_pid) {
            return Ok(Resumed {
                id: job.id,
                reregistered: false,
                transferred: Some(owner),
                revoked: None,
            });
        }
        if job.transferred_from.is_some()
            && !(peer_pid == job.runner_pid
                && job
                    .process_started
                    .is_none_or(|b| crate::procs::living(peer_pid) == Some(b)))
        {
            return Err(format!(
                "job {} was transferred to pid {}; pid {peer_pid} may not resume it",
                job.id, job.runner_pid
            ));
        }
        if !job.active() {
            if job.state == JobState::Cancelled
                && job.spec.idle_only
                && job
                    .error
                    .as_deref()
                    .is_some_and(|e| e.starts_with("idle-only place revoked:"))
            {
                return Ok(Resumed {
                    id: job.id,
                    reregistered: false,
                    transferred: None,
                    revoked: job.error.clone(),
                });
            }
            return Err(format!("job {} has ended: {}", job.id, job.state.as_str()));
        }
        if job.departing {
            return Err(format!(
                "job {} is terminating after its reattachment deadline",
                job.id
            ));
        }
        if job.detached().is_none() {
            return Err(format!("job {} is attached to another client", job.id));
        }
        job.conn = conn;
        job.runner_pid = peer_pid;
        job.pid_host = job
            .pid_host
            .filter(|_| !job.lease)
            .or(job.lease.then_some(peer_pid));
        job.reason = None;
        eprintln!("gpu-switch: job {} resumed by pid {peer_pid}", job.handle);
        return Ok(Resumed {
            id: job.id,
            reregistered: false,
            transferred: None,
            revoked: None,
        });
    }
    let claim = Claim {
        side,
        spec: &new.spec,
        group: new.group.as_deref(),
        key: resume.key,
    };
    // A place token proves queue order, not a grant. Never reconstruct a live
    // grant from the client's mutable `running` flag after losing authority state.
    if resume.running {
        return Err("cannot restore a running GPU grant without retained daemon state".into());
    }
    let arrival = match d.secret.proves(&claim, &resume.token) {
        true => Arrival::At(resume.key),
        false => Arrival::Fresh,
    };
    let id = new_job(
        s,
        &d.secret,
        side,
        peer_pid,
        conn,
        NewJob { arrival, ..new },
    );
    eprintln!("gpu-switch: job of pid {peer_pid} registered again as {id}");
    Ok(Resumed {
        id,
        reregistered: true,
        transferred: None,
        revoked: None,
    })
}

/// The resume block a client keeps for job `id`.
fn resume_of(s: &State, side: Side, id: u64) -> Option<Resume> {
    s.job(side, id).map(|j| Resume {
        id,
        token: j.token.clone(),
        key: j.key,
        running: j.state == JobState::Running,
    })
}

async fn runner_session(
    d: Arc<Daemon>,
    side: Side,
    runner_pid: u32,
    request: SubmitRequest,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    let SubmitRequest {
        name,
        cmd,
        cwd,
        spec,
        log_dir,
        resume,
    } = request;
    if spec.startup.is_some() {
        let _ = write_line(&mut w, &Reply::error("GPU startup requires a native lease")).await;
        return;
    }
    if cmd.is_empty() {
        let _ = write_line(&mut w, &Reply::error("empty command")).await;
        return;
    }
    if let Err(e) = spec.validate() {
        let _ = write_line(&mut w, &Reply::error(e)).await;
        return;
    }
    if d.config.require_agent_identity && resume.is_none() {
        let origin = crate::agent_detect::classify_peer(runner_pid);
        if let Err(e) = crate::agent_detect::enforce_policy(
            origin,
            spec.agent_id.as_deref(),
            spec.identity.is_some(),
        ) {
            let _ = write_line(&mut w, &Reply::error(e)).await;
            return;
        }
    }
    d.t3.prefetch(spec.agent_id.as_deref());
    let mut spec = spec;
    if spec.idle_only && spec.idle_dwell_secs.is_none() {
        spec.idle_dwell_secs = Some(d.config.idle_only_dwell_secs);
    }
    let capped = super::fairness::Turn::grant(&mut spec, &d.config);
    let undeclared = crate::estimate::warning(spec.expected_runtime_secs).filter(|_| resume.is_none());
    let warning = joined([capped, undeclared.map(str::to_owned)]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let new = NewJob {
        spec,
        cmd,
        label: name,
        group: None,
        cwd,
        log_dir: Some(&log_dir),
        arrival: Arrival::Fresh,
        prepares: false,
        self_leased: false,
    };
    let created = d.update(|s| {
        if resume.is_none() && s.restart_drain.is_some() {
            return Err(
                "host restart drain is active; use 'gpu-run defer' to save work on disk across restart, or 'gpu-run cancel-restart'"
                    .into(),
            );
        }
        let id = match &resume {
            Some(resume) => {
                resume_job(&d, s, side, runner_pid, Conn::Runner(tx), new, resume)?.id
            }
            None => new_job(s, &d.secret, side, runner_pid, Conn::Runner(tx), new),
        };
        if let Some(wid) = s.job(side, id).and_then(|j| j.spec.work_id.clone()) {
            super::durable::link_active_job(&d, s, side, id, &wid);
        }
        let j = s.job(side, id).expect("inserted");
        d.t3.register_job(j);
        // A resumed runner may have missed its go; a running one ignores it.
        if j.state == JobState::Running {
            j.go_with(resume_assignment(s, j));
        }
        j.replay_notices();
        let job = view::own_job_of(s, side, j);
        let note = if job.idle_only {
            format!(
                "job {id} queued (idle-only, dwell {}s); runs only when the GPU is idle",
                job.idle_dwell_secs.unwrap_or(d.config.idle_only_dwell_secs)
            )
        } else if !s.serve_wanted {
            format!("job {id} queued; serving is off, it runs in line order")
        } else if job.behind_ninfer {
            format!("job {id} queued behind NInfer; NOT running until 'gpu-run switch-gpu'")
        } else {
            format!("job {id} queued; it runs in line order")
        };
        Ok::<_, String>((job, note, resume_of(s, side, id)))
    });
    let (job, note, resume) = match created {
        Ok(created) => created,
        Err(e) => {
            let _ = write_line(&mut w, &Reply::error(e)).await;
            return;
        }
    };
    let id = job.id;
    eprintln!(
        "gpu-switch: job {} submitted by runner pid {runner_pid}",
        job.handle
    );
    let reply = Reply {
        warning,
        job: Some(job),
        message: Some(note),
        resume,
        ..Reply::ok()
    };
    if write_line(&mut w, &reply).await.is_ok() {
        loop {
            tokio::select! {
                ev = rx.recv() => match ev {
                    Some(ev) => if write_line(&mut w, &ev).await.is_err() { break },
                    None => break,
                },
                line = lines.next_line() => match line {
                    Ok(Some(line)) => report(&d, side, id, &line).await,
                    _ => break,
                },
            }
        }
    }
    drop(rx);
    super::departure::settle(&d, side, id).await;
    d.update(|s| {
        if s.job(side, id)
            .is_some_and(|j| j.active() && j.end_reason.is_some())
        {
            finish_run(&d, s, side, id, None, None);
            return;
        }
        match s.job(side, id).map(|j| j.state) {
            Some(JobState::Queued) => end_job(
                &d,
                s,
                side,
                id,
                JobState::Failed,
                "runner exited before the job started".into(),
            ),
            Some(JobState::Running) => end_job(
                &d,
                s,
                side,
                id,
                JobState::Failed,
                "runner connection lost".into(),
            ),
            _ => {}
        }
    });
}

async fn report(d: &Arc<Daemon>, side: Side, id: u64, line: &str) {
    let r: RunnerReport = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gpu-switch: bad runner report: {e}");
            return;
        }
    };
    if matches!(&r, RunnerReport::Finished { .. }) {
        super::departure::settle(d, side, id).await;
    }
    d.update(|s| {
        let Some(job) = s.job_mut(side, id) else {
            return;
        };
        match r {
            RunnerReport::Started { pid } => {
                job.pid_inner = Some(pid);
                // Started is untrusted wire input. Only a direct child of the
                // authenticated runner may become a kernel-signal target.
                job.pid_host = procs::child_by_inner_pid(job.runner_pid, pid);
                job.process_started = job
                    .pid_host
                    .and_then(procs::started)
                    .or(job.process_started);
            }
            RunnerReport::SpawnFailed { error } => {
                job.runner(RunnerEvent::Done);
                end_job(&d, s, side, id, JobState::Failed, error);
            }
            RunnerReport::Failed { reason } => job.failure_reported(&reason),
            RunnerReport::Checkpoint(report) => {
                if let Err(e) = super::durable::report_checkpoint(&d, s, side, id, report) {
                    eprintln!("gpu-switch: runner checkpoint report failed: {e}");
                }
            }
            RunnerReport::Finished { exit_code, signal } => {
                if job.state.is_terminal() {
                    job.runner(RunnerEvent::Done);
                } else {
                    finish_run(&d, s, side, id, exit_code, signal);
                }
            }
        }
    });
}

/// An entry's warnings, one line.
fn joined(warnings: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    let all: Vec<String> = warnings.into_iter().flatten().collect();
    (!all.is_empty()).then(|| all.join("; "))
}

/// A process asking for a grant for itself (tools/_gpu_switch.py): a job in
/// the same line, held while the connection lasts.
async fn lease_session(
    d: Arc<Daemon>,
    side: Side,
    peer_pid: u32,
    request: LeaseRequest,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    // A grant is only safe when the authority can enforce its final deadline.
    if unsafe { libc::kill(peer_pid as i32, 0) } != 0 {
        let _ = write_lease(
            &mut w,
            &Reply::error("GPU manager cannot signal this client; the service requires CAP_KILL"),
        )
        .await;
        return;
    }
    let LeaseRequest {
        category,
        max_runtime_secs,
        expected_runtime_secs,
        shutdown_grace_secs,
        mode,
        vram,
        label,
        priority,
        group,
        requeued,
        cooperative,
        turn_secs,
        resume,
        watchdog,
        share,
        prepares,
        idle_only,
        idle_dwell_secs,
        prepare_lead_secs,
        startup,
        host_memory_bytes,
        max_priority,
        agent_id,
        identity,
        cluster,
        mean_power_alert_watts,
        mean_usage_alert_percent,
        continue_job,
        execution_target,
        notify_on_complete,
        notify_message,
        work_id,
        resume_cmd,
        cwd,
        self_leased,
    } = request;
    if let Err(err) = crate::protocol::validate_shutdown_grace(shutdown_grace_secs) {
        let _ = write_lease(&mut w, &Reply::error(err)).await;
        return;
    }
    let mut spec = JobSpec {
        mode,
        vram: vram.unwrap_or(0),
        category,
        cooperative,
        priority,
        max_runtime_secs,
        expected_runtime_secs,
        watchdog,
        share,
        turn_secs,
        idle_only,
        idle_dwell_secs,
        prepare_lead_secs,
        startup,
        host_memory_bytes,
        max_priority,
        agent_id,
        identity,
        cluster,
        mean_power_alert_watts,
        mean_usage_alert_percent,
        execution_target,
        notify_on_complete,
        notify_message,
        kill_grace_secs: shutdown_grace_secs,
        work_id,
    };
    if let Err(e) = validate_lease(&spec, &group) {
        let _ = write_lease(&mut w, &Reply::error(e)).await;
        return;
    }
    if d.config.require_agent_identity && resume.is_none() {
        let origin = crate::agent_detect::classify_peer(peer_pid);
        if let Err(e) = crate::agent_detect::enforce_policy(
            origin,
            spec.agent_id.as_deref(),
            spec.identity.is_some(),
        ) {
            let _ = write_lease(&mut w, &Reply::error(e)).await;
            return;
        }
    }
    d.t3.prefetch(spec.agent_id.as_deref());
    if spec.idle_only && spec.idle_dwell_secs.is_none() {
        spec.idle_dwell_secs = Some(d.config.idle_only_dwell_secs);
    }
    let capped = super::fairness::Turn::grant(&mut spec, &d.config);
    let undeclared = crate::estimate::warning(spec.expected_runtime_secs).filter(|_| resume.is_none());
    let warning = joined([capped, undeclared.map(str::to_owned)]);
    // One line, bounded: it is shown to the owner only.
    let label = label.map(|l| l.lines().next().unwrap_or("").chars().take(200).collect());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let new = NewJob {
        spec,
        cmd: resume_cmd,
        label,
        group,
        cwd: cwd.unwrap_or_default(),
        log_dir: None,
        arrival: match requeued {
            true => Arrival::Requeued,
            false => Arrival::Fresh,
        },
        prepares,
        self_leased,
    };
    let lineage = crate::agent_detect::capture_supervisor_lineage(peer_pid);
    let created = d.update(|s| {
        if resume.is_none() && s.restart_drain.is_some() {
            return Err(Gone::Refused(
                "host restart drain is active; use 'gpu-run defer' to save work on disk across restart, or 'gpu-run cancel-restart'"
                    .into(),
            ));
        }
        let Resumed { id, reregistered, transferred, revoked } = match &resume {
            Some(resume) => resume_job(&d, s, side, peer_pid, Conn::Client(tx), new, resume)?,
            None => {
                let continued = find_yielded_continuation(s, side, &lineage, &new, continue_job)?;
                let id = match continued {
                    Some(target_id) => {
                        eprintln!(
                            "gpu-switch: cooperative lease continuing {} for pid {peer_pid}",
                            s.job(side, target_id).map(|j| j.handle.as_str()).unwrap_or("?")
                        );
                        continue_yielded_job(
                            s,
                            &d.secret,
                            side,
                            target_id,
                            peer_pid,
                            lineage.clone(),
                            Conn::Client(tx),
                            new,
                        )
                    }
                    None => new_job(s, &d.secret, side, peer_pid, Conn::Client(tx), new),
                };
                Resumed {
                    id,
                    reregistered: false,
                    transferred: None,
                    revoked: None,
                }
            }
        };
        if let Some(owner) = transferred {
            return Err(Gone::Transferred(owner));
        }
        if let Some(reason) = revoked {
            return Err(Gone::Revoked(reason));
        }
        if let Some(wid) = s.job(side, id).and_then(|j| j.spec.work_id.clone()) {
            super::durable::link_active_job(&d, s, side, id, &wid);
        }
        let job = s.job_mut(side, id).expect("inserted");
        d.t3.register_job(job);
        // A prepared place's grace is its Ready's; a resume keeps it.
        if job.place.as_ref().is_none_or(|place| place.ready.is_none()) {
            job.shutdown_grace_secs = shutdown_grace_secs;
        }
        let (is_running, ext_id, has_target) = (
            job.state == JobState::Running,
            job.assigned_gpu.clone(),
            job.spec.execution_target.is_some(),
        );
        let replay_assign = if is_running {
            Some(resume_assignment_fields(
                ext_id.as_deref(),
                has_target,
                &s.external_gpus,
            ))
        } else {
            None
        };
        let job = s.job_mut(side, id).expect("inserted");
        if let Some(assign) = replay_assign {
            job.go_with(assign);
        }
        if job.place.as_ref().is_some_and(|place| place.told() && place.ready.is_none()) {
            super::preparation::prepare(job);
        }
        if let Some(shutdown) = &job.shutdown {
            job.shutdown_notice(shutdown.clone());
        }
        if resume.is_some() {
            job.replay_notices();
        }
        let handle = job.handle.clone();
        let watchdog = job.spec.watchdog;
        let turn_secs = job.spec.turn_secs;
        let idle_only = job.spec.idle_only;
        let idle_dwell_secs = job.spec.idle_dwell_secs;
        let preparation = super::preparation::summary(job);
        let resume = resume_of(s, side, id).expect("inserted");
        Ok::<_, Gone>((
            LeaseJob {
                id,
                handle,
                resume,
                contract_protocol: 2,
                cancel_protocol: 1,
                startup_protocol: 1,
                vram_retention_protocol: 2,
                vram_settle_protocol: 1,
                timing_protocol: 1,
                watchdog,
                device_loss_protocol: 1,
                turn_secs,
                idle_only,
                idle_dwell_secs,
                external_gpu_protocol: EXTERNAL_GPU_PROTOCOL,
            },
            preparation,
            reregistered,
        ))
    });
    let (job, preparation, reregistered) = match created {
        Ok(created) => created,
        Err(Gone::Refused(e)) => {
            let _ = write_lease(&mut w, &Reply::error(e)).await;
            return;
        }
        Err(Gone::Transferred(owner)) => {
            let _ = write_lease(&mut w, &serde_json::json!({"ok": true, "transferred": owner})).await;
            return;
        }
        Err(Gone::Revoked(reason)) => {
            let _ = write_lease(&mut w, &serde_json::json!({"ok": true, "revoked": reason})).await;
            return;
        }
    };
    let id = job.id;
    eprintln!("gpu-switch: lease {} for pid {peer_pid}", job.handle);
    let mut reply = serde_json::json!({"ok": true, "job": job, "shutdown_protocol": 1, "lease_runtime_protocol": 1,
        "lease_category_protocol": 1, "preparation_protocol": 1, "place_lead_time_protocol": 1, "place_mux_protocol": 1});
    if let Some(preparation) = preparation {
        reply["preparation"] = preparation;
    }
    if reregistered {
        reply["reregistered"] = true.into();
    }
    if let Some(warning) = warning {
        reply["warning"] = warning.into();
    }
    if write_lease(&mut w, &reply).await.is_ok() {
        loop {
            tokio::select! {
                biased;
                msg = rx.recv() => match msg {
                    Some(msg) => if write_lease(&mut w, &msg).await.is_err() { break },
                    None => break,
                },
                line = lines.next_line() => match line {
                    Ok(Some(line)) => {
                        match serde_json::from_str(&line) {
                            Ok(Request::Release) => {
                                #[cfg(test)]
                                d.hooks.release_arm.pass().await;
                                answer_release(&d, side, id, &mut w).await;
                                break;
                            }
                            Ok(Request::Cancelled { reason }) => {
                                d.update(|s| {
                                    if let Some(job) = s.job_mut(side, id) {
                                        job.end_reason.get_or_insert((JobState::Cancelled,
                                            reason.chars().take(4096).collect()));
                                    }
                                });
                                answer_release(&d, side, id, &mut w).await;
                                break;
                            }
                            Ok(Request::Preempted { reason }) => {
                                d.update(|s| {
                                    if let Some(job) = s.job_mut(side, id) {
                                        let state = if job.is_external() || !job.device_lost.is_empty() {
                                            JobState::Preempted
                                        } else {
                                            JobState::Cancelled
                                        };
                                        job.end_reason.get_or_insert((
                                            state,
                                            reason.chars().take(4096).collect(),
                                        ));
                                    }
                                });
                                answer_release(&d, side, id, &mut w).await;
                                break;
                            }
                            // A failing process reports before its own teardown;
                            // its grant ends when it releases or exits.
                            Ok(Request::Failed { reason }) => {
                                d.update(|s| {
                                    if let Some(job) = s.job_mut(side, id) {
                                        job.failure_reported(&reason);
                                    }
                                });
                            }
                            Ok(Request::Ready(figures)) => {
                                let answer = d.update(|s| {
                                    super::preparation::ready(s.job_mut(side, id).expect("session job"), figures)
                                });
                                if let Err(error) = answer {
                                    if write_lease(&mut w, &Reply::error(error)).await.is_err() { break; }
                                }
                            }
                            Ok(Request::PreparationWait { reason, parked }) => {
                                let answer = d.update(|s| {
                                    super::preparation::wait(s.job_mut(side, id).expect("session job"), reason, parked)
                                });
                                if let Err(error) = answer {
                                    if write_lease(&mut w, &Reply::error(error)).await.is_err() { break; }
                                }
                            }
                            Ok(Request::TransferPlace { to }) => {
                                let answer = d.update(|s| {
                                    super::preparation::transfer(s.job_mut(side, id).expect("session job"), peer_pid, to)
                                });
                                // Durable before it is acknowledged: a successor answers a resent transfer.
                                let line = match answer {
                                    Ok(()) => {
                                        super::persist::durable(&d).await;
                                        serde_json::to_value(ClientMsg::Transferred { transferred: to }).expect("serializable")
                                    }
                                    Err(error) => serde_json::to_value(Reply::error(error)).expect("serializable"),
                                };
                                if write_lease(&mut w, &line).await.is_err() { break; }
                            }
                            Ok(Request::ShutdownStarted { request_id }) => {
                                let answer = d.update(|s| {
                                    let job = s.job_mut(side, id).expect("session job");
                                    crate::switch::enforcement::acknowledge(&d, job, &request_id)
                                });
                                if write_lease(&mut w, &answer).await.is_err() { break; }
                            }
                            Ok(Request::ReportCheckpoint(report)) => {
                                let answer = d.update(|s| {
                                    match super::durable::report_checkpoint(&d, s, side, id, report)
                                    {
                                        Ok(view) => Reply {
                                            ok: true,
                                            message: Some(
                                                serde_json::to_string(&view).expect("serializable"),
                                            ),
                                            claimed_work: Some(view),
                                            ..Reply::default()
                                        },
                                        Err(e) => Reply::error(e),
                                    }
                                });
                                if write_lease(&mut w, &answer).await.is_err() { break; }
                            }
                            _ => {}
                        }
                    }
                    _ => break,
                },
            }
        }
    }
    drop(rx);
    super::departure::settle(&d, side, id).await;
    d.update(|s| match s.job(side, id).map(|j| j.state) {
        Some(JobState::Queued) => end_job(
            &d,
            s,
            side,
            id,
            JobState::Cancelled,
            "lease client left before the grant".into(),
        ),
        Some(JobState::Running | JobState::Stopping) => finish_run(&d, s, side, id, None, None),
        _ => {}
    });
}

/// A client ending its session (release or cancellation) hears every rule its grant broke and its run's card loss,
/// including any whose notice was still queued, and the card as sampled over its grants. The final report's snapshot
/// ends the grant, so the answer is final.
async fn answer_release(d: &Daemon, side: Side, id: u64, w: &mut OwnedWriteHalf) {
    let (violations, device_lost, telemetry, timing) = d.update(|s| {
        s.job_mut(side, id)
            .map(|job| {
                super::contract::work_ends(d, job);
                let report = job.final_report();
                (report.violations, report.device_lost, report.telemetry, report.timing)
            })
            .unwrap_or_default()
    });
    let _ = write_lease(
        w,
        &ClientMsg::Violations {
            violations,
            device_lost,
            telemetry,
            timing,
        },
    )
    .await;
}

fn lease_job_of(s: &State, side: Side, id: u64) -> LeaseJob {
    let job = s.job(side, id).expect("inserted");
    LeaseJob {
        id,
        handle: job.handle.clone(),
        resume: resume_of(s, side, id).expect("inserted"),
        contract_protocol: 2,
        cancel_protocol: 1,
        startup_protocol: 1,
        vram_retention_protocol: 2,
        vram_settle_protocol: 1,
        timing_protocol: 1,
        watchdog: job.spec.watchdog,
        device_loss_protocol: 1,
        turn_secs: job.spec.turn_secs,
        idle_only: job.spec.idle_only,
        idle_dwell_secs: job.spec.idle_dwell_secs,
        external_gpu_protocol: EXTERNAL_GPU_PROTOCOL,
    }
}

/// A multiplexed place session: holds many places for one orchestrator over a single Unix socket,
/// forwarding Prepare/Revoked/Waiting/Closed notices and supporting durable transfer to live children.
async fn place_mux_session(
    d: Arc<Daemon>,
    side: Side,
    peer_pid: u32,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    if unsafe { libc::kill(peer_pid as i32, 0) } != 0 {
        let _ = write_line(
            &mut w,
            &Reply::error("GPU manager cannot signal this client; the service requires CAP_KILL"),
        )
        .await;
        return;
    }
    let hello = serde_json::json!({
        "ok": true,
        "place_mux_protocol": 1,
        "place_mux_wait_protocol": 1,
        "place_lead_time_protocol": 1,
        "preparation_protocol": 1,
    });
    if write_line(&mut w, &hello).await.is_err() {
        return;
    }
    let mut active: HashMap<String, u64> = HashMap::new();
    let (mux_tx, mut mux_rx) = mpsc::unbounded_channel::<MuxNotice>();
    loop {
        tokio::select! {
            biased;
            notice = mux_rx.recv() => match notice {
                Some(MuxNotice::Msg { client_id, job_id, handle, msg }) => {
                    if active.get(&client_id) != Some(&job_id) {
                        continue;
                    }
                    let event = match msg {
                        ClientMsg::Prepare {
                            prepare: true,
                            target,
                        } => Some(PlaceMuxEvent::Prepare {
                            client_id,
                            job_id,
                            handle,
                            target,
                        }),
                        ClientMsg::Revoked { revoked } => {
                            active.remove(&client_id);
                            Some(PlaceMuxEvent::Revoked {
                                client_id,
                                reason: revoked,
                            })
                        }
                        ClientMsg::Waiting { waiting } => Some(PlaceMuxEvent::Waiting {
                            client_id,
                            waiting,
                        }),
                        _ => None,
                    };
                    if let Some(event) = event {
                        if write_line(&mut w, &event).await.is_err() {
                            break;
                        }
                    }
                }
                Some(MuxNotice::Closed { client_id, reason }) => {
                    let stale = match active.get(&client_id) {
                        Some(&id) => d.with(|s| s.job(side, id).is_some_and(|j| j.active())),
                        None => true,
                    };
                    if stale {
                        continue;
                    }
                    active.remove(&client_id);
                    let event = PlaceMuxEvent::Closed { client_id, reason };
                    if write_line(&mut w, &event).await.is_err() {
                        break;
                    }
                }
                None => break,
            },
            line = lines.next_line() => match line {
                Ok(Some(line)) => {
                    let cmd: PlaceMuxCmd = match serde_json::from_str(&line) {
                        Ok(cmd) => cmd,
                        Err(error) => {
                            let ev = PlaceMuxEvent::Error {
                                client_id: String::new(),
                                error: format!("bad place_mux command: {error}"),
                            };
                            if write_line(&mut w, &ev).await.is_err() {
                                break;
                            }
                            continue;
                        }
                    };
                    match cmd {
                        PlaceMuxCmd::Add { client_id, mut request } => {
                            if client_id.is_empty() || active.contains_key(&client_id) {
                                let error = if client_id.is_empty() {
                                    "place_mux add requires a non-empty client_id".into()
                                } else {
                                    format!("place_mux client_id {client_id:?} is already active")
                                };
                                let ev = PlaceMuxEvent::Error { client_id, error };
                                if write_line(&mut w, &ev).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            request.prepares = true;
                            let LeaseRequest {
                                category,
                                max_runtime_secs,
                                expected_runtime_secs,
                                shutdown_grace_secs,
                                mode,
                                vram,
                                label,
                                priority,
                                group,
                                requeued,
                                cooperative,
                                turn_secs,
                                resume,
                                watchdog,
                                share,
                                prepares,
                                idle_only,
                                idle_dwell_secs,
                                prepare_lead_secs,
                                startup,
                                host_memory_bytes,
                                max_priority,
                                agent_id,
                                identity,
                                cluster,
                                mean_power_alert_watts,
                                mean_usage_alert_percent,
                                continue_job,
                                execution_target,
                                notify_on_complete,
                                notify_message,
                                work_id,
                                resume_cmd,
                                cwd,
                                self_leased,
                            } = request;
                            if let Err(error) =
                                crate::protocol::validate_shutdown_grace(shutdown_grace_secs)
                            {
                                let ev = PlaceMuxEvent::Error { client_id, error };
                                if write_line(&mut w, &ev).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            let mut spec = JobSpec {
                                mode,
                                vram: vram.unwrap_or(0),
                                category,
                                cooperative,
                                priority,
                                max_runtime_secs,
                                expected_runtime_secs,
                                watchdog,
                                share,
                                turn_secs,
                                idle_only,
                                idle_dwell_secs,
                                prepare_lead_secs,
                                startup,
                                host_memory_bytes,
                                max_priority,
                                agent_id,
                                identity,
                                cluster,
                                mean_power_alert_watts,
                                mean_usage_alert_percent,
                                execution_target,
                                notify_on_complete,
                                notify_message,
                                kill_grace_secs: shutdown_grace_secs,
                                work_id,
                            };
                            if let Err(error) = validate_lease(&spec, &group) {
                                let ev = PlaceMuxEvent::Error { client_id, error };
                                if write_line(&mut w, &ev).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            if d.config.require_agent_identity && resume.is_none() {
                                let origin = crate::agent_detect::classify_peer(peer_pid);
                                if let Err(error) = crate::agent_detect::enforce_policy(
                                    origin,
                                    spec.agent_id.as_deref(),
                                    spec.identity.is_some(),
                                ) {
                                    let ev = PlaceMuxEvent::Error { client_id, error };
                                    if write_line(&mut w, &ev).await.is_err() {
                                        break;
                                    }
                                    continue;
                                }
                            }
                            d.t3.prefetch(spec.agent_id.as_deref());
                            if spec.idle_only && spec.idle_dwell_secs.is_none() {
                                spec.idle_dwell_secs = Some(d.config.idle_only_dwell_secs);
                            }
                            let capped = super::fairness::Turn::grant(&mut spec, &d.config);
                            let undeclared = crate::estimate::warning(spec.expected_runtime_secs)
                                .filter(|_| resume.is_none());
                            let warning = joined([capped, undeclared.map(str::to_owned)]);
                            let label = label.map(|l| {
                                l.lines().next().unwrap_or("").chars().take(200).collect()
                            });
                            let new = NewJob {
                                spec,
                                cmd: resume_cmd,
                                label,
                                group,
                                cwd: cwd.unwrap_or_default(),
                                log_dir: None,
                                arrival: match requeued {
                                    true => Arrival::Requeued,
                                    false => Arrival::Fresh,
                                },
                                prepares,
                                self_leased,
                            };
                            let conn = Conn::MuxClient {
                                client_id: client_id.clone(),
                                tx: mux_tx.clone(),
                            };
                            let lineage = crate::agent_detect::capture_supervisor_lineage(peer_pid);
                            let created = d.update(|s| {
                                if resume.is_none() && s.restart_drain.is_some() {
                                    return Err(Gone::Refused(
                                        "host restart drain is active; use 'gpu-run defer' to save work on disk across restart, or 'gpu-run cancel-restart'"
                                            .into(),
                                    ));
                                }
                                let Resumed {
                                    id,
                                    reregistered,
                                    transferred,
                                    revoked,
                                } = match &resume {
                                    Some(resume) => {
                                        resume_job(&d, s, side, peer_pid, conn, new, resume)?
                                    }
                                    None => {
                                        let continued = find_yielded_continuation(
                                            s,
                                            side,
                                            &lineage,
                                            &new,
                                            continue_job,
                                        )?;
                                        let id = match continued {
                                            Some(target_id) => {
                                                eprintln!(
                                                    "gpu-switch: cooperative place_mux continuing {} ({client_id}) for pid {peer_pid}",
                                                    s.job(side, target_id)
                                                        .map(|j| j.handle.as_str())
                                                        .unwrap_or("?")
                                                );
                                                continue_yielded_job(
                                                    s,
                                                    &d.secret,
                                                    side,
                                                    target_id,
                                                    peer_pid,
                                                    lineage.clone(),
                                                    conn,
                                                    new,
                                                )
                                            }
                                            None => new_job(s, &d.secret, side, peer_pid, conn, new),
                                        };
                                        Resumed {
                                            id,
                                            reregistered: false,
                                            transferred: None,
                                            revoked: None,
                                        }
                                    }
                                };
                                if let Some(owner) = transferred {
                                    return Err(Gone::Transferred(owner));
                                }
                                if let Some(reason) = revoked {
                                    return Err(Gone::Revoked(reason));
                                }
                                if let Some(wid) =
                                    s.job(side, id).and_then(|j| j.spec.work_id.clone())
                                {
                                    super::durable::link_active_job(&d, s, side, id, &wid);
                                }
                                let preparation = {
                                    let job = s.job_mut(side, id).expect("inserted");
                                    d.t3.register_job(job);
                                    if job.place.as_ref().is_none_or(|place| place.ready.is_none()) {
                                        job.shutdown_grace_secs = shutdown_grace_secs;
                                    }
                                    if job
                                        .place
                                        .as_ref()
                                        .is_some_and(|place| place.told() && place.ready.is_none())
                                    {
                                        super::preparation::prepare(job);
                                    }
                                    super::preparation::summary(job)
                                };
                                let lease_job = lease_job_of(s, side, id);
                                Ok::<_, Gone>((lease_job, preparation, reregistered))
                            });
                            let ev = match created {
                                Ok((job, preparation, reregistered)) => {
                                    active.insert(client_id.clone(), job.id);
                                    eprintln!(
                                        "gpu-switch: place_mux {} ({client_id}) for pid {peer_pid}",
                                        job.handle
                                    );
                                    PlaceMuxEvent::Added {
                                        client_id,
                                        job,
                                        warning,
                                        preparation,
                                        reregistered,
                                    }
                                }
                                Err(Gone::Revoked(reason)) => {
                                    PlaceMuxEvent::Revoked { client_id, reason }
                                }
                                Err(Gone::Transferred(owner)) => PlaceMuxEvent::Error {
                                    client_id,
                                    error: format!(
                                        "the place was transferred to pid {}",
                                        owner.pid
                                    ),
                                },
                                Err(Gone::Refused(error)) => {
                                    PlaceMuxEvent::Error { client_id, error }
                                }
                            };
                            if write_line(&mut w, &ev).await.is_err() {
                                break;
                            }
                        }
                        PlaceMuxCmd::Cancel { client_id, reason } => {
                            if let Some(id) = active.remove(&client_id) {
                                let why = if reason.trim().is_empty() {
                                    "place mux cancelled".to_owned()
                                } else {
                                    reason.chars().take(4096).collect()
                                };
                                d.update(|s| {
                                    let queued = s
                                        .job(side, id)
                                        .is_some_and(|j| j.state == JobState::Queued);
                                    if queued {
                                        if let Some(job) = s.job_mut(side, id) {
                                            job.conn = Conn::Client(mpsc::unbounded_channel().0);
                                        }
                                        end_job(&d, s, side, id, JobState::Cancelled, why);
                                    }
                                });
                            }
                            let ev = PlaceMuxEvent::Cancelled { client_id };
                            if write_line(&mut w, &ev).await.is_err() {
                                break;
                            }
                        }
                        PlaceMuxCmd::Transfer { client_id, to } => {
                            let Some(&id) = active.get(&client_id) else {
                                let ev = PlaceMuxEvent::Error {
                                    client_id,
                                    error: "unknown place_mux client_id".into(),
                                };
                                if write_line(&mut w, &ev).await.is_err() {
                                    break;
                                }
                                continue;
                            };
                            let result = d.update(|s| {
                                {
                                    let job = s
                                        .job_mut(side, id)
                                        .ok_or_else(|| format!("no job {id}"))?;
                                    super::preparation::transfer(job, peer_pid, to)?;
                                    job.conn = Conn::Detached {
                                        until: Instant::now()
                                            + secs(d.config.reattach_grace_secs),
                                    };
                                }
                                Ok::<_, String>(lease_job_of(s, side, id))
                            });
                            let ev = match result {
                                Ok(job) => {
                                    active.remove(&client_id);
                                    super::persist::durable(&d).await;
                                    PlaceMuxEvent::Transferred { client_id, to, job }
                                }
                                Err(error) => PlaceMuxEvent::Error { client_id, error },
                            };
                            if write_line(&mut w, &ev).await.is_err() {
                                break;
                            }
                        }
                        PlaceMuxCmd::PreparationWait {
                            client_id,
                            reason,
                            parked,
                        } => {
                            let Some(&id) = active.get(&client_id) else {
                                let ev = PlaceMuxEvent::Error {
                                    client_id,
                                    error: "unknown place_mux client_id".into(),
                                };
                                if write_line(&mut w, &ev).await.is_err() {
                                    break;
                                }
                                continue;
                            };
                            let result = d.update(|s| {
                                let job = s
                                    .job_mut(side, id)
                                    .ok_or_else(|| format!("no job {id}"))?;
                                super::preparation::wait(job, reason, parked)
                            });
                            let ev = match result {
                                Ok(()) => PlaceMuxEvent::PreparationWaitAck { client_id },
                                Err(error) => PlaceMuxEvent::Error { client_id, error },
                            };
                            if write_line(&mut w, &ev).await.is_err() {
                                break;
                            }
                        }
                    }
                }
                _ => break,
            },
        }
    }
    if !active.is_empty() {
        d.update(|s| {
            for (_, id) in active.drain() {
                if s.job(side, id).is_some_and(|j| j.state == JobState::Queued) {
                    if let Some(job) = s.job_mut(side, id) {
                        job.conn = Conn::Client(mpsc::unbounded_channel().0);
                    }
                    end_job(
                        &d,
                        s,
                        side,
                        id,
                        JobState::Cancelled,
                        "place mux client left before transfer".into(),
                    );
                }
            }
        });
    }
}

fn resume_assignment(s: &State, job: &Job) -> Option<GpuAssignment> {
    resume_assignment_fields(
        job.assigned_gpu.as_deref(),
        job.spec.execution_target.is_some(),
        &s.external_gpus,
    )
}

fn resume_assignment_fields(
    assigned_gpu: Option<&str>,
    has_execution_target: bool,
    external_gpus: &BTreeMap<String, super::external::ExternalGpu>,
) -> Option<GpuAssignment> {
    if let Some(gpu_id) = assigned_gpu {
        if let Some(gpu) = external_gpus.get(gpu_id) {
            Some(gpu.assignment())
        } else {
            Some(GpuAssignment {
                gpu_id: gpu_id.to_string(),
                location: crate::protocol::GpuLocation::External,
                provider: None,
                instance_id: None,
                device_ordinal: None,
                endpoint: None,
            })
        }
    } else if has_execution_target {
        Some(GpuAssignment::local())
    } else {
        None
    }
}

/// Long-lived external GPU provider session on the host socket (`SO_PEERCRED` UID authenticated).
/// Disconnecting fails closed immediately, unregistering all GPUs owned by this connection and
/// notifying any running jobs assigned to them with `DeviceLost`.
/// When `watch_runners` is non-empty, pushes side-scoped `ProviderEvent::Demand` updates on durable
/// state changes (`d.subscribe_kept()`, never waking the local NVML poller).
async fn external_provider_session(
    d: Arc<Daemon>,
    peer_uid: u32,
    provider_label: Option<String>,
    watch_runners: Vec<String>,
    watch_ui: bool,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    if let Some(ref p) = provider_label {
        if p.trim().is_empty() || p.len() > 64 {
            let _ = write_line(
                &mut w,
                &Reply::error("provider name must be 1..=64 non-empty bytes"),
            )
            .await;
            return;
        }
    }
    if let Err(err) = super::external::validate_watch_runners(&watch_runners) {
        let _ = write_line(&mut w, &Reply::error(err)).await;
        return;
    }
    let conn_id = d.with(|s| {
        let id = s.next_conn;
        s.next_conn += 1;
        id
    });
    let handshake = Reply {
        external_gpu_protocol: Some(EXTERNAL_GPU_PROTOCOL),
        ..Reply::ok()
    };
    if write_line(&mut w, &handshake).await.is_err() {
        return;
    }
    let side = Side::Host(peer_uid);
    let mut kept_changes = d.subscribe_kept();
    kept_changes.borrow_and_update();
    let mut last_demand = if !watch_runners.is_empty() {
        let initial = d.with(|s| {
            super::preparation::refresh_profile(s);
            super::external::compute_demand(s, side, &watch_runners)
        });
        if write_line(&mut w, &initial.to_event()).await.is_err() {
            return;
        }
        Some(initial)
    } else {
        None
    };
    let mut ui_watchers = d.subscribe_live_watchers();
    let mut last_ui_active = *ui_watchers.borrow_and_update();
    if watch_ui {
        if write_line(&mut w, &ProviderEvent::UiWatchers { active: last_ui_active })
            .await
            .is_err()
        {
            return;
        }
    }
    let (tx, mut rx) = mpsc::unbounded_channel::<ProviderEvent>();
    loop {
        tokio::select! {
            Some(ev) = rx.recv() => {
                if write_line(&mut w, &ev).await.is_err() {
                    break;
                }
            }
            changed = kept_changes.changed(), if !watch_runners.is_empty() => {
                if changed.is_err() {
                    break;
                }
                let next = d.with(|s| {
                    super::preparation::refresh_profile(s);
                    super::external::compute_demand(s, side, &watch_runners)
                });
                if last_demand.as_ref() != Some(&next) {
                    if write_line(&mut w, &next.to_event()).await.is_err() {
                        break;
                    }
                    last_demand = Some(next);
                }
            }
            changed = ui_watchers.changed(), if watch_ui => {
                if changed.is_err() {
                    break;
                }
                let active = *ui_watchers.borrow_and_update();
                if active != last_ui_active {
                    last_ui_active = active;
                    if write_line(&mut w, &ProviderEvent::UiWatchers { active }).await.is_err() {
                        break;
                    }
                }
            }
            line = lines.next_line() => match line {
                Ok(Some(text)) => {
                    let cmd: ProviderCmd = match serde_json::from_str(&text) {
                        Ok(c) => c,
                        Err(e) => {
                            let ack = ProviderEvent::Ack {
                                op: "unknown".into(),
                                gpu_id: None,
                                ok: false,
                                error: Some(format!("bad provider command: {e}")),
                            };
                            if write_line(&mut w, &ack).await.is_err() {
                                break;
                            }
                            continue;
                        }
                    };
                    let ack = match cmd {
                        ProviderCmd::RegisterGpu(reg) => {
                            let gpu_id = reg.gpu_id.clone();
                            let tx_clone = tx.clone();
                            let res = d.update(|s| {
                                super::external::register_gpu(&d, s, conn_id, peer_uid, tx_clone, reg)
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "register_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "register_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::UpdateGpuTelemetry(upd) => {
                            let gpu_id = upd.gpu_id.clone();
                            let needs_schedule = upd.state.is_some() || upd.billing.is_some();
                            let res = if needs_schedule {
                                d.update(|s| super::external::update_telemetry(&d, s, conn_id, upd))
                            } else {
                                let observed = d.observe(|s| {
                                    super::external::update_telemetry(&d, s, conn_id, upd)
                                });
                                if matches!(observed, Ok(true)) {
                                    d.update(|_| {});
                                }
                                observed
                            };
                            match res {
                                Ok(_) => ProviderEvent::Ack {
                                    op: "update_gpu_telemetry".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "update_gpu_telemetry".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::DrainGpu { gpu_id, reason } => {
                            let res = d.update(|s| {
                                super::external::drain_gpu(&d, s, conn_id, &gpu_id, reason)
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "drain_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "drain_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::UnregisterGpu { gpu_id, reason } => {
                            let res = d.update(|s| {
                                super::external::unregister_gpu(
                                    &d, s, conn_id, peer_uid, &gpu_id, &reason,
                                )
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "unregister_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "unregister_gpu".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::ReportJobEvent(ev) => {
                            let gpu_id = ev.gpu_id.clone();
                            let res = d.update(|s| {
                                super::external::report_job_event(&d, s, conn_id, ev)
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "report_job_event".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "report_job_event".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::UpdatePluginStatus(upd) => {
                            let plugin_name = provider_label
                                .as_deref()
                                .unwrap_or("plugin");
                            let res = d.observe(|s| {
                                super::external::update_plugin_status(
                                    s,
                                    conn_id,
                                    peer_uid,
                                    plugin_name,
                                    &watch_runners,
                                    upd,
                                )
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "update_plugin_status".into(),
                                    gpu_id: None,
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "update_plugin_status".into(),
                                    gpu_id: None,
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::UpdatePluginTab(upd) => {
                            let plugin_name = provider_label
                                .as_deref()
                                .unwrap_or("plugin");
                            let res = d.observe(|s| {
                                super::external::update_plugin_tab(
                                    s,
                                    conn_id,
                                    peer_uid,
                                    plugin_name,
                                    upd,
                                )
                            });
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "update_plugin_tab".into(),
                                    gpu_id: None,
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "update_plugin_tab".into(),
                                    gpu_id: None,
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::PrepareReload { grace_secs } => {
                            let res = d.update(|s| {
                                super::external::prepare_reload(
                                    &d,
                                    s,
                                    conn_id,
                                    peer_uid,
                                    grace_secs,
                                )
                            });
                            match res {
                                Ok(_) => ProviderEvent::Ack {
                                    op: "prepare_reload".into(),
                                    gpu_id: None,
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "prepare_reload".into(),
                                    gpu_id: None,
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::SyncDisks {
                            provider,
                            account,
                            disks,
                        } => {
                            let res = d.observe(|s| {
                                super::external::sync_disks(
                                    &d,
                                    s,
                                    &provider,
                                    account.as_deref(),
                                    disks,
                                )
                            });
                            match res {
                                Ok(_) => ProviderEvent::Ack {
                                    op: "sync_disks".into(),
                                    gpu_id: None,
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "sync_disks".into(),
                                    gpu_id: None,
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::UpsertDisk(disk) => {
                            let disk_id = disk.disk_id.clone();
                            let res = d.observe(|s| super::external::upsert_disk(&d, s, disk));
                            match res {
                                Ok(()) => ProviderEvent::Ack {
                                    op: "upsert_disk".into(),
                                    gpu_id: Some(disk_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "upsert_disk".into(),
                                    gpu_id: Some(disk_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::RemoveDisk {
                            disk_id,
                            reason,
                            final_spent,
                        } => {
                            let res = d.observe(|s| {
                                super::external::remove_disk(&d, s, &disk_id, &reason, final_spent)
                            });
                            match res {
                                Ok(_) => ProviderEvent::Ack {
                                    op: "remove_disk".into(),
                                    gpu_id: Some(disk_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "remove_disk".into(),
                                    gpu_id: Some(disk_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                        ProviderCmd::ReconcileRental {
                            gpu_id,
                            extra_teardown_secs,
                            final_spent,
                        } => {
                            let res = d.observe(|s| {
                                super::external::reconcile_rental(
                                    &d,
                                    s,
                                    peer_uid,
                                    &gpu_id,
                                    extra_teardown_secs,
                                    final_spent,
                                )
                            });
                            match res {
                                Ok(_) => ProviderEvent::Ack {
                                    op: "reconcile_rental".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: true,
                                    error: None,
                                },
                                Err(err) => ProviderEvent::Ack {
                                    op: "reconcile_rental".into(),
                                    gpu_id: Some(gpu_id),
                                    ok: false,
                                    error: Some(err),
                                },
                            }
                        }
                    };
                    if write_line(&mut w, &ack).await.is_err() {
                        break;
                    }
                }
                _ => break,
            },
        }
    }
    let removed = d.update(|s| super::external::disconnect_provider(&d, s, conn_id));
    if removed > 0 {
        eprintln!(
            "gpu-switch: external provider conn {conn_id} (uid {peer_uid}) disconnected; removed {removed} GPU(s)"
        );
    }
}

/// The arbiter socket takes `arbiter_attach` and nothing else: no side's
/// jobs, status or serve control go through it.
async fn arbiter_connection(d: Arc<Daemon>, stream: UnixStream, peer_pid: u32) {
    let (r, mut w) = stream.into_split();
    let mut lines = BufReader::new(r).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let reply = match serde_json::from_str::<Request>(&line) {
            Ok(Request::ArbiterAttach) => {
                arbiter_session(d, peer_pid, lines, w).await;
                return;
            }
            Ok(_) => Reply::error("this socket is gpu-arbiter's: arbiter_attach only"),
            Err(e) => Reply::error(format!("bad request: {e}")),
        };
        if write_line(&mut w, &reply).await.is_err() {
            return;
        }
    }
}

async fn arbiter_session(
    d: Arc<Daemon>,
    host_pid: u32,
    mut lines: Lines<BufReader<OwnedReadHalf>>,
    mut w: OwnedWriteHalf,
) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let conn = d.update(|s| {
        let conn = s.next_conn;
        s.next_conn += 1;
        s.arbiter = Some(Arbiter { conn, tx, host_pid });
        s.ninfer.link_lost_at = None;
        s.ninfer.last_pushed_status = None;
        conn
    });
    eprintln!("gpu-switch: arbiter attached (pid {host_pid})");
    let _ = write_line(&mut w, &Reply::ok()).await;
    loop {
        tokio::select! {
            cmd = rx.recv() => match cmd {
                Some(cmd) => if write_line(&mut w, &cmd).await.is_err() { break },
                None => break,
            },
            line = lines.next_line() => match line {
                Ok(Some(line)) => match serde_json::from_str::<ArbiterEvent>(&line) {
                    Ok(ev) => d.update(|s| arbiter_event(&d, s, host_pid, ev)),
                    Err(e) => eprintln!("gpu-switch: bad arbiter event: {e}"),
                },
                _ => break,
            },
        }
    }
    eprintln!("gpu-switch: arbiter detached");
    d.update(|s| {
        if s.arbiter.as_ref().is_some_and(|a| a.conn == conn) {
            s.arbiter = None;
            s.ninfer.link_lost_at = Some(Instant::now());
            s.ninfer.demand.clear();
            s.ninfer.demand_idle_since = None;
            s.ninfer.last_pushed_status = None;
        }
    });
}

/// A re-attached arbiter runs an NInfer gpu-switch had not kept track of:
/// it holds the GPU, so it owns it.
fn adopt(s: &mut State, phase: NPhase) {
    if matches!(
        s.ninfer.phase,
        NPhase::Idle | NPhase::Queued | NPhase::Releasing
    ) {
        eprintln!("gpu-switch: the arbiter runs NInfer; it owns the GPU");
        s.ninfer.phase = phase;
        s.ninfer.stopped_at = None;
    }
}

fn arbiter_event(d: &Daemon, s: &mut State, arbiter_pid: u32, ev: ArbiterEvent) {
    let now = Instant::now();
    match ev {
        ArbiterEvent::Starting { pid, model } => {
            s.ninfer.ns_pid = Some(pid);
            s.ninfer.host_pid = procs::child_by_inner_pid(arbiter_pid, pid);
            if model.is_some() {
                s.ninfer.active_model = model;
            }
            adopt(s, NPhase::Starting);
        }
        ArbiterEvent::Serving { pid, model } => {
            s.ninfer.ns_pid = Some(pid);
            if s.ninfer.host_pid.is_none() {
                s.ninfer.host_pid = procs::child_by_inner_pid(arbiter_pid, pid);
            }
            if model.is_some() {
                s.ninfer.active_model = model;
            }
            let was_serving = s.ninfer.phase == NPhase::Serving;
            adopt(s, NPhase::Serving);
            if s.ninfer.phase == NPhase::Starting {
                s.ninfer.phase = NPhase::Serving;
                s.ninfer.backoff = secs(d.config.restart_backoff_initial_secs);
                s.ninfer.retry_at = None;
                eprintln!("gpu-switch: NInfer serving");
            }
            if !was_serving && s.ninfer.phase == NPhase::Serving {
                s.ninfer.serving_since = Some(now);
                s.ninfer.demand_idle_since = None;
            }
        }
        ArbiterEvent::Draining => s.ninfer.draining = true,
        ArbiterEvent::Stopped { .. } => {
            s.ninfer.active_model = None;
            s.ninfer.serving_since = None;
            s.ninfer.demand_idle_since = None;
            if matches!(
                s.ninfer.phase,
                NPhase::Starting | NPhase::Serving | NPhase::Stopping
            ) {
                s.ninfer.phase = NPhase::Releasing;
                s.ninfer.stopped_at = Some(now);
            }
        }
        ArbiterEvent::Failed { error } => {
            eprintln!("gpu-switch: NInfer failed: {error}");
            s.ninfer.error = Some(error);
            s.ninfer.failed = true;
            s.ninfer.restart = false;
            s.ninfer.active_model = None;
            s.ninfer.serving_since = None;
            s.ninfer.demand_idle_since = None;
            s.ninfer.switch_target_model = None;
            s.ninfer.retry_at = Some(now + s.ninfer.backoff);
            s.ninfer.backoff = (s.ninfer.backoff * 2).min(secs(d.config.restart_backoff_max_secs));
            s.skip_linger = true;
            if s.ninfer.phase != NPhase::Idle && s.ninfer.phase != NPhase::Queued {
                s.ninfer.phase = NPhase::Releasing;
                s.ninfer.stopped_at = Some(now);
            }
        }
        ArbiterEvent::Catalog {
            default_model,
            models,
        } => {
            s.ninfer.default_model = default_model;
            s.ninfer.catalog_models = models;
        }
        ArbiterEvent::Demand { models } => {
            if models
                .iter()
                .any(|m| m.held_requests > 0 || m.in_flight_requests > 0)
            {
                s.ninfer.demand_idle_since = None;
            }
            s.ninfer.demand = models;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::protocol::{Category, Mode, WatchdogPolicy};

    /// A test's own state directory, read by nothing else. It is on tmpfs, which the nix build sandbox mounts at
    /// /dev/shm too, so no test's journal sync waits on a disk. It is removed when its owner drops, also when the test
    /// fails.
    pub(crate) struct StateDir(std::path::PathBuf);

    impl StateDir {
        pub(crate) fn new() -> StateDir {
            static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let dir = std::path::Path::new("/dev/shm").join(format!(
                "gpu-switch-unit-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            StateDir(dir)
        }

        pub(crate) fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for StateDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `config` with no sockets and the state directory `dir`.
    fn config_in(config: serde_json::Value, dir: &StateDir) -> crate::switch::config::SwitchConfig {
        let mut full = serde_json::json!({"listen": [], "state_dir": dir.path()});
        for (key, value) in config.as_object().into_iter().flatten() {
            full[key] = value.clone();
        }
        serde_json::from_value(full).unwrap()
    }

    /// A daemon of its own state directory, with no sockets and no card.
    pub(crate) fn daemon(config: serde_json::Value) -> (Arc<Daemon>, StateDir) {
        let dir = StateDir::new();
        let config = config_in(config, &dir);
        (Daemon::new(config, dir.path().join("switch.json")).unwrap(), dir)
    }

    /// A daemon of its own state directory reading the card through `driver`, as `incarnation`.
    pub(crate) fn reading(
        config: serde_json::Value,
        driver: Option<Box<dyn crate::gpu::Driver>>,
        incarnation: crate::process_identity::Instance,
    ) -> (Arc<Daemon>, StateDir) {
        let dir = StateDir::new();
        let config = config_in(config, &dir);
        (Daemon::reading(config, dir.path().join("switch.json"), driver, incarnation).unwrap(), dir)
    }

    /// An incarnation of this test process, told apart from others of it by `start_ticks`.
    pub(crate) fn incarnation(start_ticks: u64) -> crate::process_identity::Instance {
        crate::process_identity::Instance {
            boot_id: crate::process_identity::Instance::current().unwrap().boot_id,
            pid: std::process::id(),
            start_ticks,
        }
    }

    pub(crate) fn spec(share: Option<&str>) -> JobSpec {
        JobSpec {
            mode: Mode::Shared,
            vram: 1 << 30,
            category: Category::Other,
            cooperative: false,
            priority: 0,
            max_runtime_secs: None,
            expected_runtime_secs: Some(60),
            watchdog: WatchdogPolicy::Standard,
            share: share.map(String::from),
            turn_secs: None,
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
            execution_target: None,
            notify_on_complete: false,
            notify_message: None,
            kill_grace_secs: None,
            work_id: None,
        }
    }

    /// A fresh lease entry ready on arrival, whose client hears nothing.
    pub(crate) fn register(d: &Daemon, side: Side, spec: JobSpec) -> u64 {
        enter(d, side, spec, false, None).0
    }

    /// A fresh gpu-run job ready on arrival; the receiver hears what its runner would.
    pub(crate) fn submit(d: &Daemon, side: Side, spec: JobSpec) -> (u64, mpsc::UnboundedReceiver<RunnerEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let id = d.update(|s| {
            new_job(
                s,
                &d.secret,
                side,
                std::process::id(),
                Conn::Runner(tx),
                NewJob {
                    spec,
                    cmd: vec!["true".into()],
                    label: None,
                    group: None,
                    cwd: String::new(),
                    log_dir: None,
                    arrival: Arrival::Fresh,
                    prepares: false,
                    self_leased: false,
                },
            )
        });
        (id, rx)
    }

    /// A fresh lease entry, a place when `prepares`; the receiver hears what its client would.
    pub(crate) fn enter(
        d: &Daemon,
        side: Side,
        spec: JobSpec,
        prepares: bool,
        group: Option<&str>,
    ) -> (u64, mpsc::UnboundedReceiver<ClientMsg>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let id = d.update(|s| {
            new_job(
                s,
                &d.secret,
                side,
                std::process::id(),
                Conn::Client(tx),
                NewJob {
                    spec,
                    cmd: Vec::new(),
                    label: None,
                    group: group.map(String::from),
                    cwd: String::new(),
                    log_dir: None,
                    arrival: Arrival::Fresh,
                    prepares,
                    self_leased: false,
                },
            )
        });
        (id, rx)
    }

    #[test]
    fn edited_queue_matches_the_same_arrivals_at_the_corrected_priority() {
        let side = Side::Host(1000);
        let mut seed = 49u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for _ in 0..16 {
            let (d, _dir) = daemon(serde_json::json!({}));
            let mut specs = Vec::new();
            for _ in 0..18 {
                let mut job = spec(Some(["a", "b", "c"][next() as usize % 3]));
                job.priority = (next() % 7) as i8 - 3;
                register(&d, side, job.clone());
                specs.push(job);
            }
            for _ in 0..8 {
                let i = next() as usize % specs.len();
                let priority = (next() % 7) as i8 - 3;
                specs[i].priority = priority;
                let (reference, _dir) = daemon(serde_json::json!({}));
                for spec in &specs {
                    register(&reference, side, spec.clone());
                }
                let order = |d: &Daemon| d.with(|s| s.line().into_iter().map(|(_, e)| e).collect::<Vec<_>>());
                let reply = d.update(|s| set_priority(s, side, &(i + 1).to_string(), &priority.to_string()));
                assert!(reply.ok);
                assert_eq!(order(&d), order(&reference));
            }
        }
    }

    #[test]
    fn a_saved_transfer_is_acknowledged_again_and_its_previous_owner_resumes_nothing() {
        let (d, dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let owner = std::process::id();
        let (id, _client) = enter(&d, side, spec(Some("kernel-a")), true, None);
        let mut sibling = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let to = crate::protocol::ProcessIdentity { pid: child.id(), birth: procs::started(child.id()).unwrap() };
        let transfer = |d: &Daemon, requester: u32, to| {
            d.update(|s| super::super::preparation::transfer(s.job_mut(side, id).unwrap(), requester, to))
        };
        assert!(transfer(&d, owner, to).unwrap_err().contains("told place"), "an untold place stays");
        d.with(|s| s.job_mut(side, id).unwrap().place.as_mut().unwrap().told_at = Some(1.0));
        let init = crate::protocol::ProcessIdentity { pid: 1, birth: procs::started(1).unwrap() };
        assert!(transfer(&d, owner, init).unwrap_err().contains("live descendant"));
        assert!(transfer(&d, sibling.id(), to).unwrap_err().contains("by its owner"));
        transfer(&d, owner, to).unwrap();
        crate::switch::persist::save(&d);
        let resume = d.with(|s| resume_of(s, side, id)).unwrap();
        // Replaced before it answered: the successor has the transfer.
        let (successor, _other) = daemon(serde_json::json!({"state_dir": dir.path()}));
        crate::switch::persist::restore(&successor).expect("the saved state restores");
        transfer(&successor, owner, to).unwrap();
        successor.with(|s| assert_eq!(s.job(side, id).unwrap().runner_pid, child.id(), "a resent transfer changes nothing"));
        let new = || NewJob {
            spec: spec(Some("kernel-a")),
            cmd: Vec::new(),
            label: None,
            group: None,
            cwd: String::new(),
            log_dir: None,
            arrival: Arrival::Fresh,
            prepares: true,
            self_leased: false,
        };
        let conn = || Conn::Client(mpsc::unbounded_channel().0);
        let previous = successor
            .update(|s| resume_job(&successor, s, side, owner, conn(), new(), &resume))
            .unwrap();
        assert_eq!(previous.transferred, Some(to), "the previous owner's resume names the new owner");
        let adopted = successor
            .update(|s| resume_job(&successor, s, side, child.id(), conn(), new(), &resume))
            .unwrap();
        assert_eq!((adopted.id, adopted.transferred, adopted.reregistered), (id, None, false));
        successor.update(|s| {
            let job = s.job_mut(side, id).unwrap();
            job.state = JobState::Running;
            let running = Resume { running: true, ..resume.clone() };
            assert!(s.owned_lease(side, child.id(), &running, "retention").is_ok());
            assert!(s.owned_lease(side, owner, &running, "retention").is_err(), "the new owner only");
        });
        for process in [&mut sibling, &mut child] {
            process.kill().unwrap();
            process.wait().unwrap();
        }
    }

    /// A told place lost with gpu-switch's state comes back untold, at its token's place, reregistered.
    #[test]
    fn a_place_lost_with_the_state_is_registered_again_untold_at_its_proven_place() {
        let (d, dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let (id, _client) = enter(&d, side, spec(Some("kernel-a")), true, None);
        d.with(|s| s.job_mut(side, id).unwrap().place.as_mut().unwrap().told_at = Some(1.0));
        let resume = d.with(|s| resume_of(s, side, id)).unwrap();
        let (successor, _other) = daemon(serde_json::json!({"state_dir": dir.path()}));
        let new = || NewJob {
            spec: spec(Some("kernel-a")),
            cmd: Vec::new(),
            label: None,
            group: None,
            cwd: String::new(),
            log_dir: None,
            arrival: Arrival::Fresh,
            prepares: true,
            self_leased: false,
        };
        let conn = || Conn::Client(mpsc::unbounded_channel().0);
        let again = successor
            .update(|s| resume_job(&successor, s, side, std::process::id(), conn(), new(), &resume))
            .unwrap();
        assert!(again.reregistered);
        successor.with(|s| {
            let job = s.job(side, again.id).unwrap();
            assert!(!job.place.as_ref().unwrap().told(), "re-registered untold");
            assert_eq!(job.key, resume.key);
        });
        let kept = d
            .update(|s| {
                s.job_mut(side, id).unwrap().conn = Conn::Detached { until: Instant::now() };
                resume_job(&d, s, side, std::process::id(), conn(), new(), &resume)
            })
            .unwrap();
        assert!(!kept.reregistered && kept.id == id, "a kept job is attached, not registered again");
    }

    fn line_ids(d: &Daemon) -> Vec<u64> {
        d.with(|s| {
            s.line()
                .into_iter()
                .filter_map(|(_, e)| match e {
                    crate::switch::state::Entry::Job(_, id) => Some(id),
                    crate::switch::state::Entry::Ninfer => None,
                })
                .collect()
        })
    }

    #[test]
    fn work_naming_no_share_forms_its_users_pool_and_a_campaign_takes_turns_with_it() {
        let (d, _dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        let pool: Vec<u64> = (0..900).map(|_| register(&d, side, spec(None))).collect();
        assert!(d.with(|s| s.jobs().all(|j| j.share == "uid-1000")));
        let campaign = register(&d, side, spec(Some("kernel-campaign")));
        assert_eq!(&line_ids(&d)[..3], [pool[0], campaign, pool[1]]);
        let container = register(&d, Side::Container, spec(None));
        assert_eq!(d.with(|s| s.job(Side::Container, container).unwrap().share.clone()), "container");
    }

    #[test]
    fn a_lease_request_without_a_share_joins_its_users_pool() {
        let request: LeaseRequest = serde_json::from_value(serde_json::json!({"mode": "exclusive"})).unwrap();
        assert_eq!(request.share, None);
        let (d, _dir) = daemon(serde_json::json!({}));
        let id = register(&d, Side::Host(4242), JobSpec { mode: Mode::Exclusive, vram: 0, share: request.share, ..spec(None) });
        assert_eq!(d.with(|s| s.job(Side::Host(4242), id).unwrap().share.clone()), "uid-4242");
        assert!(spec(Some("")).validate().is_err());
        assert!(spec(Some(&"x".repeat(129))).validate().is_err());
        assert!(spec(Some("kernel/campaign")).validate().is_err());
        assert!(spec(Some(&format!("kernel-{}.a_b", "x".repeat(110)))).validate().is_ok());
    }

    #[test]
    fn a_resumed_entry_keeps_its_token_proven_place_and_share() {
        let (d, dir) = daemon(serde_json::json!({}));
        let side = Side::Host(1000);
        for _ in 0..3 {
            register(&d, side, spec(None));
        }
        let id = register(&d, side, spec(Some("kernel-campaign")));
        let resume = d.with(|s| resume_of(s, side, id)).unwrap();
        // A successor that kept no state but the secret.
        let (successor, _other) = daemon(serde_json::json!({"state_dir": dir.path()}));
        let again = successor
            .update(|s| {
                resume_job(
                    &successor,
                    s,
                    side,
                    std::process::id(),
                    Conn::Client(mpsc::unbounded_channel().0),
                    NewJob {
                        spec: spec(Some("kernel-campaign")),
                        cmd: Vec::new(),
                        label: None,
                        group: None,
                        cwd: String::new(),
                        log_dir: None,
                        arrival: Arrival::Fresh,
                        prepares: false,
                        self_leased: false,
                    },
                    &resume,
                )
            })
            .unwrap()
            .id;
        successor.with(|s| {
            let job = s.job(side, again).unwrap();
            assert_eq!(job.key, resume.key);
            assert_eq!(job.share, "kernel-campaign");
        });
    }
}

/// The final report and the holder's view of a loss (PLAN-L §3.4.4; T-14 (a) to (c)): the real session on a socket,
/// the native `Lease` as its client.
#[cfg(test)]
mod final_report {
    use super::tests::{incarnation, reading, StateDir};
    use super::*;
    use crate::protocol::{DeviceLossReport, LeaseRequest};
    use crate::switch::card::{self, Heard};
    use crate::switch::card_reader::tests::{lost, Act, Call, Script};
    use crate::switch::card_reader::Observation;

    struct Service {
        d: Arc<Daemon>,
        script: Script,
        dir: StateDir,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    }

    impl Service {
        async fn start() -> Service {
            let script = Script::new();
            let (d, dir) = reading(serde_json::json!({}), Some(script.driver()), incarnation(1));
            let mut service = Service { d, script, dir, tasks: Vec::new() };
            assert_eq!(service.publish(service.d.card.sample().await), Heard::Read(()));
            let listener = UnixListener::bind(service.socket()).unwrap();
            service.tasks = vec![
                tokio::spawn(serve(service.d.clone(), listener, Role::Host)),
                tokio::spawn(crate::switch::daemon::run(service.d.clone())),
            ];
            service
        }

        fn socket(&self) -> std::path::PathBuf {
            self.dir.path().join("host.sock")
        }

        fn publish<T: card::Reading>(&self, observation: Observation<T>) -> Heard<()> {
            self.d.observe(|s| card::observe(&self.d, s, observation)).map_value()
        }

        async fn lease(&self) -> crate::lease::Lease {
            let socket = self.socket();
            tokio::task::spawn_blocking(move || {
                let request: LeaseRequest =
                    serde_json::from_value(serde_json::json!({"mode": "shared", "vram": 1024, "expected_runtime_secs": 60}))
                        .unwrap();
                crate::lease::Lease::acquire(&socket, request, |_| {}).unwrap()
            })
            .await
            .unwrap()
        }

        /// The session job's associations.
        fn device_lost(&self) -> Vec<crate::protocol::GrantLoss> {
            self.d.with(|s| s.jobs().next().expect("the session's job").device_lost.clone())
        }

        fn journal(&self, event: &str) -> Vec<serde_json::Value> {
            std::fs::read_to_string(self.dir.path().join("failures.jsonl"))
                .unwrap_or_default()
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .filter(|record| record["event"] == event)
                .collect()
        }

        /// Until the session's settlement has finished its run.
        async fn ended(&self) {
            self.d.wait_for(|s| s.jobs().next().filter(|job| job.state.is_terminal()).map(|_| ())).await;
        }
    }

    impl Drop for Service {
        fn drop(&mut self) {
            self.tasks.iter().for_each(tokio::task::JoinHandle::abort);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_release_that_wins_over_its_queued_loss_notice_carries_the_loss_in_its_final_report() {
        let service = Service::start().await;
        let mut lease = service.lease().await;
        service.d.hooks.release_arm.arm();
        let releasing = tokio::task::spawn_blocking(move || {
            lease.release();
            lease
        });
        let reached = service.d.hooks.release_arm.reached().await;
        service.script.then(Call::Sample, Act::Fail(lost()));
        assert_eq!(service.publish(service.d.card.sample().await), Heard::Failed(lost()), "marked, its notice queued");
        reached.release();
        let lease = releasing.await.unwrap();
        let DeviceLossReport::Lost(grant) = lease.device_loss() else {
            panic!("{:?}", lease.device_loss())
        };
        assert_eq!(grant.run, 1);
        service.ended().await;
        assert_eq!(service.device_lost(), [grant], "the job record carries it");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_loss_first_published_by_settlement_after_a_release_lies_outside_the_grant() {
        let service = Service::start().await;
        let mut lease = service.lease().await;
        service.script.then(Call::Compute, Act::Fail(lost()));
        let lease = tokio::task::spawn_blocking(move || {
            lease.release();
            lease
        })
        .await
        .unwrap();
        service.ended().await;
        assert_eq!(lease.device_loss(), DeviceLossReport::None);
        assert!(service.device_lost().is_empty(), "the grant ended at its final report");
        let lost = service.journal("card_lost");
        assert_eq!(lost[0]["released"].as_array().unwrap().len(), 1, "listed as released: {lost:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_same_loss_after_an_eof_marks_the_grant() {
        let service = Service::start().await;
        service.script.then(Call::Compute, Act::Fail(lost()));
        let socket = service.socket();
        tokio::task::spawn_blocking(move || {
            use std::io::{BufRead, Write};
            let stream = std::os::unix::net::UnixStream::connect(socket).unwrap();
            let request: LeaseRequest =
                serde_json::from_value(serde_json::json!({"mode": "shared", "vram": 1024, "expected_runtime_secs": 60}))
                    .unwrap();
            let mut line = serde_json::to_vec(&Request::Lease(request)).unwrap();
            line.push(b'\n');
            (&stream).write_all(&line).unwrap();
            let granted = std::io::BufReader::new(&stream)
                .lines()
                .map_while(Result::ok)
                .any(|line| serde_json::from_str::<serde_json::Value>(&line).unwrap()["granted"] == true);
            assert!(granted);
        })
        .await
        .unwrap();
        service.ended().await;
        assert_eq!(service.device_lost().len(), 1, "after EOF the open grant is marked");
        assert_eq!(service.journal("card_lost")[0]["marked"].as_array().unwrap().len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lease_reports_live_and_final_timing_excluding_contended_wait() {
        let service = Service::start().await;
        let mut lease = service.lease().await;
        // Inject a 5s contended interval on the running grant and verify both live current_timing()
        // and the final release report expose gpu_seconds excluding contended_seconds.
        const S: u64 = 1_000_000_000;
        service.d.with(|s| {
            let job = s.jobs().next().expect("running lease");
            let id = job.id;
            let side = job.side;
            let job = s.job_mut(side, id).unwrap();
            let start = job.timing.as_ref().unwrap().window().unwrap();
            let timing = job.timing.as_mut().unwrap();
            timing.compute_with_contention(start, Some(false), true, 10 * S);
            timing.compute_with_contention(start + 5 * S, Some(false), true, 10 * S);
        });
        let (live, final_timing, after_release) = tokio::task::spawn_blocking(move || {
            let live = lease.current_timing().unwrap();
            lease.release();
            let final_timing = lease.notices.lock().unwrap().timing.clone().unwrap();
            let after_release = lease.current_timing().unwrap();
            (live, final_timing, after_release)
        })
        .await
        .unwrap();
        assert!((live.contended_seconds - 5.0).abs() < 1e-6, "live={live:?}");
        assert!((final_timing.contended_seconds - 5.0).abs() < 1e-6, "final={final_timing:?}");
        assert_eq!(after_release.contended_seconds, final_timing.contended_seconds);
        assert_eq!(after_release.gpu_seconds, final_timing.gpu_seconds);
    }
}

/// A holder that reattaches across restarts of gpu-switch (PLAN-L §3.8; T-14 (e), (f)). Each gpu-switch is an
/// incarnation of the real service in process, on a runtime of its own, and stops as a crash stops it: its runtime
/// goes and its connections with it. A successor restores the snapshot the test left. The holder is a role process,
/// the native `Lease` or gpu-run's runner, and what it printed is read from its stderr.
#[cfg(test)]
mod reattachment {
    use super::tests::{incarnation, reading, StateDir};
    use super::*;
    use crate::protocol::{Rule, Violation};
    use crate::switch::card::{self, Heard};
    use crate::switch::card_reader::tests::{lost, Act, Call, Script};

    const LEASE: &str = "switch::control::reattachment::a_lease_held_across_restarts";
    const RUNNER: &str = "runner::tests::a_runner_held_across_restarts";
    /// What every loss notice of the holder's run begins with.
    const NOTICE: &str = "THE GPU WAS FOUND LOST during run 1 of ";

    /// The socket every incarnation serves.
    fn socket(dir: &StateDir) -> std::path::PathBuf {
        dir.path().join("host.sock")
    }

    /// The file whose presence keeps the holder holding.
    fn hold(dir: &std::path::Path) -> std::path::PathBuf {
        dir.join("hold")
    }

    /// One incarnation of gpu-switch on the test's state directory.
    struct Incarnation {
        d: Arc<Daemon>,
        script: Script,
        runtime: tokio::runtime::Runtime,
        _own: StateDir,
    }

    impl Incarnation {
        /// Incarnation `ticks` of this boot, restored from what `dir` holds; it serves nothing yet.
        fn restored(dir: &StateDir, ticks: u64) -> Incarnation {
            let script = Script::new();
            let (d, own) = reading(serde_json::json!({"state_dir": dir.path()}), Some(script.driver()), incarnation(ticks));
            crate::switch::persist::restore(&d).expect("the saved state restores");
            let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            Incarnation { d, script, runtime, _own: own }
        }

        /// The next read of the card, published.
        fn read(&self) -> Heard<()> {
            let observation = self.runtime.block_on(self.d.card.sample());
            self.d.observe(|s| card::observe(&self.d, s, observation)).map_value()
        }

        /// The card is found lost by the next read.
        fn lose(&self) {
            self.script.then(Call::Sample, Act::Fail(lost()));
            assert_eq!(self.read(), Heard::Failed(lost()));
        }

        /// Serves the test's socket, and runs the queue.
        fn listen(&self, dir: &StateDir) {
            let _ = std::fs::remove_file(socket(dir));
            let _entered = self.runtime.enter();
            let listener = UnixListener::bind(socket(dir)).unwrap();
            self.runtime.spawn(serve(self.d.clone(), listener, Role::Host));
            self.runtime.spawn(crate::switch::daemon::run(self.d.clone()));
        }

        /// Tells the holder marker `n`, a notice that the holder prints and that no replay repeats.
        fn mark(&self, n: u32) {
            let marker = Violation { rule: Rule::NoVram, run: 100 + n, text: format!("marker {n}"), at: 0.0 };
            self.d.with(|s| s.jobs().next().expect("the holder's job").violation_notice(marker));
        }

        fn save(&self) {
            crate::switch::persist::save(&self.d);
        }

        /// The crash: the runtime goes, and every connection with it.
        fn stop(self) {
            self.runtime.shutdown_background();
        }
    }

    /// The holder, the role process `role`, holding while the hold file exists. Dropped, also on failure, its hold
    /// file goes with the test's directory and the role is killed.
    struct Holder {
        role: crate::roles::Role,
        log: std::path::PathBuf,
    }

    impl Holder {
        fn start(role: &str, dir: &StateDir) -> Holder {
            std::fs::write(hold(dir.path()), b"").unwrap();
            let log = dir.path().join("holder.log");
            let role = crate::roles::Role::logged(role, &[("GQ_REATTACH_DIR", dir.path().as_os_str())], &log);
            Holder { role, log }
        }

        fn printed(&self) -> String {
            std::fs::read_to_string(&self.log).unwrap_or_default()
        }

        /// Until `done`, while the holder runs: a holder that ended fails the test with what it printed.
        fn until(&mut self, what: &str, done: impl Fn(&Holder) -> bool) {
            while !done(self) {
                assert!(self.role.running(), "the holder ended before {what}:\n{}", self.printed());
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        /// Until the holder has printed `text`.
        fn until_printed(&mut self, text: &str) {
            self.until(text, |holder| holder.printed().contains(text));
        }

        /// Until the holder's job at `at` runs.
        fn running(&mut self, at: &Incarnation) {
            self.until("its grant", |_| at.d.with(|s| s.jobs().next().is_some_and(|job| job.state == JobState::Running)));
        }

        /// Until the holder has resumed its job at `at`. The resume and the session's replay are one state change,
        /// so a notice sent afterwards follows the replay on the holder's channel.
        fn attached(&mut self, at: &Incarnation) {
            self.until("its resume", |_| at.d.with(|s| s.jobs().next().is_some_and(|job| job.detached().is_none())));
        }

        /// How many loss notices of its run the holder printed.
        fn losses(&self) -> usize {
            self.printed().matches(NOTICE).count()
        }

        /// The holder ends its grant and exits, its own checks passed.
        fn end(mut self, dir: &StateDir) -> String {
            std::fs::remove_file(hold(dir.path())).unwrap();
            assert!(self.role.status().success(), "{}", self.printed());
            self.printed()
        }
    }

    /// T-14 (e): the holder reattaches after a loss that it never heard, published by a successor restored from a
    /// snapshot that precedes the loss, while the holder was away. Only the session's replay can tell it; a second
    /// reattachment replays it again, and it prints it once.
    fn a_loss_missed_while_away(role: &str) {
        let dir = StateDir::new();
        let first = Incarnation::restored(&dir, 1);
        assert_eq!(first.read(), Heard::Read(()));
        first.listen(&dir);
        let mut holder = Holder::start(role, &dir);
        holder.running(&first);
        first.save();
        first.stop();
        let second = Incarnation::restored(&dir, 2);
        second.lose();
        second.listen(&dir);
        holder.attached(&second);
        second.mark(1);
        holder.until_printed("marker 1");
        assert_eq!(holder.losses(), 1, "the replay told the loss:\n{}", holder.printed());
        second.save();
        second.stop();
        let third = Incarnation::restored(&dir, 3);
        third.listen(&dir);
        holder.attached(&third);
        third.mark(2);
        holder.until_printed("marker 2");
        assert_eq!(holder.losses(), 1, "its replay printed nothing:\n{}", holder.printed());
        let printed = holder.end(&dir);
        assert_eq!(printed.matches(NOTICE).count(), 1, "{printed}");
        third.stop();
    }

    /// T-14 (f): the holder heard incarnation 1's loss (I1, 1) of its run, then reattaches to incarnation 2, restored
    /// from the snapshot taken before that loss. Incarnation 2's first loss (I2, 1) marks the run again, and the
    /// holder prints it as new; incarnation 3's replay of it prints nothing.
    fn a_new_incarnations_loss_after_a_heard_one(role: &str) {
        let dir = StateDir::new();
        let first = Incarnation::restored(&dir, 1);
        assert_eq!(first.read(), Heard::Read(()));
        first.listen(&dir);
        let mut holder = Holder::start(role, &dir);
        holder.running(&first);
        // The snapshot before the loss: nothing saves after it.
        first.save();
        first.lose();
        holder.until_printed(NOTICE);
        first.stop();
        let second = Incarnation::restored(&dir, 2);
        assert!(second.d.with(|s| s.jobs().next().unwrap().device_lost.is_empty()), "restored from before the loss");
        second.lose();
        second.listen(&dir);
        holder.attached(&second);
        second.mark(1);
        holder.until_printed("marker 1");
        assert_eq!(holder.losses(), 2, "(I2, 1) is new to the holder:\n{}", holder.printed());
        second.save();
        second.stop();
        let third = Incarnation::restored(&dir, 3);
        third.listen(&dir);
        holder.attached(&third);
        third.mark(2);
        holder.until_printed("marker 2");
        assert_eq!(holder.losses(), 2, "its replay printed nothing:\n{}", holder.printed());
        let printed = holder.end(&dir);
        assert_eq!(printed.matches(NOTICE).count(), 2, "{printed}");
        third.stop();
    }

    #[test]
    fn a_reattached_lease_hears_a_loss_it_missed_once() {
        a_loss_missed_while_away(LEASE);
    }

    #[test]
    fn a_reattached_runner_hears_a_loss_it_missed_once() {
        a_loss_missed_while_away(RUNNER);
    }

    #[test]
    fn a_lease_hears_a_new_incarnations_loss_as_new_and_its_replay_once() {
        a_new_incarnations_loss_after_a_heard_one(LEASE);
    }

    #[test]
    fn a_runner_hears_a_new_incarnations_loss_as_new_and_its_replay_once() {
        a_new_incarnations_loss_after_a_heard_one(RUNNER);
    }

    /// The lease holder's role: a native lease on the test's socket, held while the hold file exists, then released.
    /// Its final report prints nothing it heard before.
    #[test]
    #[ignore]
    fn a_lease_held_across_restarts() {
        let Some(dir) = std::env::var_os("GQ_REATTACH_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let request: LeaseRequest = serde_json::from_value(serde_json::json!({"mode": "shared", "vram": 1024,
            "expected_runtime_secs": 60, "label": "holder"}))
        .unwrap();
        let mut lease = crate::lease::Lease::acquire(&dir.join("host.sock"), request, |_| {}).unwrap();
        while hold(&dir).exists() {
            std::thread::sleep(Duration::from_millis(20));
        }
        lease.release();
        assert!(matches!(lease.device_loss(), crate::protocol::DeviceLossReport::Lost(_)), "{:?}", lease.device_loss());
    }
}

#[cfg(test)]
mod cooperative_continuation_tests {
    use super::*;
    use crate::protocol::{AlertKind, Category, JobIdentity, JobKind, Mode};

    const SIDE: Side = Side::Host(1000);

    fn coop_new(
        label: Option<&str>,
        main_name: Option<&str>,
        sub_name: Option<&str>,
        turn_secs: Option<f64>,
    ) -> NewJob<'static> {
        let mut s = tests::spec(Some("uid-1000"));
        s.mode = Mode::Exclusive;
        s.vram = 0;
        s.category = Category::Train;
        s.cooperative = true;
        s.turn_secs = turn_secs;
        s.agent_id = Some("T3-coop-agent".into());
        s.identity = main_name.map(|m| JobIdentity {
            kind: JobKind::Experiment,
            main_name: m.into(),
            sub_name: sub_name.map(str::to_string),
            git_commit: Some("e08e4b08a299".into()),
            git_branch: Some("main".into()),
        });
        NewJob {
            spec: s,
            cmd: Vec::new(),
            label: label.map(str::to_string),
            group: None,
            cwd: String::new(),
            log_dir: None,
            arrival: Arrival::Fresh,
            prepares: false,
            self_leased: false,
        }
    }

    #[test]
    fn continuation_matches_same_pid_supervisor_and_turn_stem_without_false_collisions() {
        let (d, _dir) = tests::daemon(serde_json::json!({}));
        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx2, _rx2) = mpsc::unbounded_channel();
        let (tx3, _rx3) = mpsc::unbounded_channel();
        let (tx_w, _rx_w) = mpsc::unbounded_channel();

        d.with(|s| {
            // 1) Yielded d384 BF16 (step10000) and yielded symbolic joined_branch_jb2.
            let bf16_id = new_job(
                s,
                &d.secret,
                SIDE,
                1001,
                Conn::Client(tx1),
                coop_new(
                    Some("D384 bf16 step10000 aaa"),
                    Some("d384_bf16_15000"),
                    Some("step10000"),
                    Some(600.0),
                ),
            );
            {
                let j = s.job_mut(SIDE, bf16_id).unwrap();
                j.state = JobState::Yielded;
                j.runs = 1;
                j.finished_at = Some(100.0);
                j.lineage = vec![(1001, 10), (500, 5)];
                j.alerts_fired.insert(AlertKind::TrainLowEfficiency);
                j.train_efficiency_checked = true;
            }
            let jb_id = new_job(
                s,
                &d.secret,
                SIDE,
                2001,
                Conn::Client(tx2),
                coop_new(
                    Some("symbolic-label-jb"),
                    Some("symbolic_loop"),
                    Some("joined_branch_jb2"),
                    Some(540.0),
                ),
            );
            {
                let j = s.job_mut(SIDE, jb_id).unwrap();
                j.state = JobState::Yielded;
                j.runs = 1;
                j.finished_at = Some(110.0);
                j.lineage = vec![(2001, 20)];
            }
            // Add an ordinary queued waiter so we can verify continued job gets ordinary placement (no shortcut).
            let waiter_id = new_job(
                s,
                &d.secret,
                SIDE,
                3001,
                Conn::Client(tx_w),
                NewJob {
                    spec: tests::spec(Some("uid-1000")),
                    cmd: Vec::new(),
                    label: Some("ordinary-waiter".into()),
                    group: None,
                    cwd: String::new(),
                    log_dir: None,
                    arrival: Arrival::Fresh,
                    prepares: false,
                    self_leased: false,
                },
            );

            // Different main_name (NVFP4) must NOT match BF16!
            let nvfp4 = coop_new(
                Some("D384 nvfp4 step10000 bbb"),
                Some("d384_nvfp4_15000"),
                Some("step10000"),
                Some(600.0),
            );
            assert_eq!(
                find_yielded_continuation(s, SIDE, &[(1002, 11), (500, 5)], &nvfp4, None).unwrap(),
                None
            );

            // Different symbolic stem (joined_internal_ji2) must NOT match joined_branch_jb2!
            let ji = coop_new(
                Some("symbolic-label-jb"),
                Some("symbolic_loop"),
                Some("joined_internal_ji2"),
                Some(540.0),
            );
            assert_eq!(
                find_yielded_continuation(s, SIDE, &[(2002, 21)], &ji, None).unwrap(),
                None
            );

            // Cross-unit symbolic continuation (joined_branch_jb3) DOES match jb_id!
            let jb3 = coop_new(
                Some("symbolic-label-jb"),
                Some("symbolic_loop"),
                Some("joined_branch_jb3"),
                Some(540.0),
            );
            assert_eq!(
                find_yielded_continuation(s, SIDE, &[(2003, 22)], &jb3, None).unwrap(),
                Some(jb_id)
            );

            // d384 BF16 step10410 matches bf16_id (both via supervisor lineage and turn stem),
            // keeps same ID/runs/alerts_fired/train_efficiency_checked, and sorts BEHIND waiter_id!
            let bf16_next = coop_new(
                Some("D384 bf16 step10410 ccc"),
                Some("d384_bf16_15000"),
                Some("step10410"),
                Some(600.0),
            );
            assert_eq!(
                find_yielded_continuation(s, SIDE, &[(1002, 11), (500, 5)], &bf16_next, None).unwrap(),
                Some(bf16_id)
            );
            let continued_id = continue_yielded_job(
                s,
                &d.secret,
                SIDE,
                bf16_id,
                1002,
                vec![(1002, 11), (500, 5)],
                Conn::Client(tx3),
                bf16_next,
            );
            assert_eq!(continued_id, bf16_id);
            let job = s.job(SIDE, bf16_id).unwrap();
            assert_eq!(job.state, JobState::Queued);
            assert_eq!(job.runs, 1);
            assert!(!job.requeued, "cooperative continuation must use ordinary placement");
            assert!(job.alerts_fired.contains(&AlertKind::TrainLowEfficiency));
            assert!(job.train_efficiency_checked);
            assert_eq!(
                job.spec.identity.as_ref().and_then(|i| i.sub_name.as_deref()),
                Some("step10410")
            );
            let waiter = s.job(SIDE, waiter_id).unwrap();
            assert!(
                waiter.key < job.key,
                "continued cooperative job must queue behind existing waiter ({:?} vs {:?})",
                waiter.key,
                job.key
            );

            // Explicit continue_job refuses an active (Queued) job and succeeds on a Yielded job.
            let explicit_err = find_yielded_continuation(
                s,
                SIDE,
                &[(9999, 99)],
                &coop_new(None, None, None, None),
                Some(bf16_id),
            );
            assert!(explicit_err.is_err());
            let explicit_ok = find_yielded_continuation(
                s,
                SIDE,
                &[(9999, 99)],
                &coop_new(None, None, None, None),
                Some(jb_id),
            )
            .unwrap();
            assert_eq!(explicit_ok, Some(jb_id));

            // Two unlabeled identity=None processes sharing a parent PID must NOT false-match.
            let (tx_u, _rx_u) = mpsc::unbounded_channel();
            let unl_id = new_job(
                s,
                &d.secret,
                SIDE,
                4001,
                Conn::Client(tx_u),
                NewJob {
                    spec: JobSpec {
                        mode: Mode::Exclusive,
                        vram: 0,
                        cooperative: true,
                        ..tests::spec(Some("uid-1000"))
                    },
                    cmd: Vec::new(),
                    label: None,
                    group: None,
                    cwd: String::new(),
                    log_dir: None,
                    arrival: Arrival::Fresh,
                    prepares: false,
                    self_leased: false,
                },
            );
            {
                let j = s.job_mut(SIDE, unl_id).unwrap();
                j.state = JobState::Yielded;
                j.finished_at = Some(120.0);
                j.lineage = vec![(4001, 40), (4000, 39)];
            }
            let sibling_unlabeled = NewJob {
                spec: JobSpec {
                    mode: Mode::Exclusive,
                    vram: 0,
                    cooperative: true,
                    ..tests::spec(Some("uid-1000"))
                },
                cmd: Vec::new(),
                label: None,
                group: None,
                cwd: String::new(),
                log_dir: None,
                arrival: Arrival::Fresh,
                prepares: false,
                self_leased: false,
            };
            assert_eq!(
                find_yielded_continuation(s, SIDE, &[(4002, 41), (4000, 39)], &sibling_unlabeled, None)
                    .unwrap(),
                None,
                "unlabeled distinct PIDs sharing a test parent must not collide"
            );
        });
    }

    #[test]
    fn emergency_ninfer_escalates_only_local_active_jobs_with_exact_4_step_schedule() {
        const SIDE: Side = Side::Host(1000);
        let (d, _dir) = tests::daemon(serde_json::json!({}));

        let (local_run, _) = tests::enter(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                ..tests::spec(Some("uid-1000"))
            },
            false,
            None,
        );
        let (local_stop, _) = tests::enter(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Shared,
                vram: 1 << 30,
                ..tests::spec(Some("uid-1000"))
            },
            false,
            None,
        );
        let (ext_run, _) = tests::enter(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                ..tests::spec(Some("uid-1000"))
            },
            false,
            None,
        );

        let before = Instant::now();
        let reply = d.with(|s| {
            s.serve_wanted = false;
            s.switch_to_ninfer = false;
            s.ninfer.phase = NPhase::Queued;
            s.ninfer.key = Placement { class: 1, ns: 999 };
            s.ninfer.retry_at = Some(before + Duration::from_secs(300));

            s.job_mut(SIDE, local_run).unwrap().state = JobState::Running;
            s.job_mut(SIDE, local_stop).unwrap().state = JobState::Stopping;
            {
                let ext = s.job_mut(SIDE, ext_run).unwrap();
                ext.state = JobState::Running;
                ext.assigned_gpu = Some("nebius-b200:0".into());
            }

            let reply = emergency_ninfer(&d, s, Some("T3 unacked emergency".into()));
            assert!(reply.ok);
            assert!(s.serve_wanted);
            assert!(s.switch_to_ninfer);
            assert!(s.ninfer.retry_at.is_none());
            assert_eq!(s.ninfer.key, Placement { class: 0, ns: 0 });

            // Both local running and local stopping jobs receive exact [0s INT, 60s INT, 90s TERM, 95s KILL].
            for id in [local_run, local_stop] {
                let job = s.job(SIDE, id).unwrap();
                assert_eq!(
                    job.end_reason,
                    Some((JobState::Killed, "emergency-ninfer: T3 unacked emergency".into()))
                );
                let steps: Vec<(Instant, Sig)> = job
                    .kill
                    .as_ref()
                    .expect("kill scheduled")
                    .steps
                    .iter()
                    .copied()
                    .collect();
                assert_eq!(steps.len(), 4);
                assert_eq!(
                    steps.iter().map(|(_, sig)| *sig).collect::<Vec<_>>(),
                    vec![Sig::Int, Sig::Int, Sig::Term, Sig::Kill]
                );
                let t0 = steps[0].0;
                assert!(t0 >= before && t0 <= before + Duration::from_secs(2));
                assert_eq!(steps[1].0.duration_since(t0), Duration::from_secs(60));
                assert_eq!(steps[2].0.duration_since(t0), Duration::from_secs(90));
                assert_eq!(steps[3].0.duration_since(t0), Duration::from_secs(95));
            }

            // External GPU running job must remain completely untouched.
            let ext = s.job(SIDE, ext_run).unwrap();
            assert_eq!(ext.state, JobState::Running);
            assert!(ext.kill.is_none());
            assert!(ext.end_reason.is_none());

            reply
        });

        assert!(reply.serve.is_some());
        assert!(reply
            .message
            .as_deref()
            .unwrap_or("")
            .contains("2 local job(s)"));

        // Wire JSON contract round-trip check.
        let req_json = r#"{"op":"emergency_ninfer","reason":"escalation"}"#;
        let parsed: Request = serde_json::from_str(req_json).unwrap();
        assert!(matches!(
            parsed,
            Request::EmergencyNinfer {
                reason: Some(ref r)
            } if r == "escalation"
        ));
        let reply_val = serde_json::to_value(&reply).unwrap();
        assert_eq!(reply_val["ok"], true);
        assert!(reply_val["message"].is_string());
        assert!(reply_val["serve"]["phase"].is_string());
    }

    #[test]
    fn cancel_honors_per_job_kill_grace_secs_up_to_120s() {
        let (d, _dir) = tests::daemon(serde_json::json!({ "job_kill_grace_secs": 10.0 }));
        let (id, _rx) = tests::submit(
            &d,
            SIDE,
            JobSpec {
                mode: Mode::Exclusive,
                vram: 0,
                kill_grace_secs: Some(90.0),
                ..tests::spec(Some("cot-drain"))
            },
        );
        d.with(|s| {
            s.job_mut(SIDE, id).unwrap().state = JobState::Running;
            let reply = cancel(&d, s, SIDE, id);
            assert!(reply.ok);
            assert!(
                reply.message.as_deref().unwrap_or("").contains("90s"),
                "{reply:?}"
            );
            let steps: Vec<(Instant, Sig)> = s
                .job(SIDE, id)
                .unwrap()
                .kill
                .as_ref()
                .expect("kill scheduled")
                .steps
                .iter()
                .copied()
                .collect();
            assert_eq!(steps.len(), 2);
            assert_eq!(steps[0].1, Sig::Term);
            assert_eq!(steps[1].1, Sig::Kill);
            assert_eq!(steps[1].0.duration_since(steps[0].0), Duration::from_secs(90));
        });
        assert!(crate::protocol::validate_shutdown_grace(Some(120.0)).is_ok());
        assert!(crate::protocol::validate_shutdown_grace(Some(121.0)).is_err());
    }
}

#[cfg(test)]
mod place_mux_wait_tests {
    use super::*;
    use crate::protocol::{GpuLocation, ProcessIdentity};

    async fn read_event(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> PlaceMuxEvent {
        let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
            .await
            .expect("timed out reading place_mux event")
            .expect("io error reading place_mux event")
            .expect("place_mux stream closed unexpectedly");
        serde_json::from_str(&line).expect("valid PlaceMuxEvent")
    }

    async fn read_until_added(
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        want_client_id: &str,
    ) -> (u64, bool) {
        loop {
            match read_event(lines).await {
                PlaceMuxEvent::Added {
                    client_id,
                    job,
                    preparation,
                    ..
                } if client_id == want_client_id => {
                    let told = preparation
                        .as_ref()
                        .and_then(|p| p["told"].as_bool())
                        .unwrap_or(false);
                    return (job.id, told);
                }
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("expected Added for {want_client_id}, got {other:?}"),
            }
        }
    }

    async fn read_until_prepare(
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        want_client_id: &str,
    ) -> u64 {
        loop {
            match read_event(lines).await {
                PlaceMuxEvent::Prepare {
                    client_id, job_id, ..
                } if client_id == want_client_id => return job_id,
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("expected Prepare for {want_client_id}, got {other:?}"),
            }
        }
    }

    fn mux_place_request(share: &str) -> LeaseRequest {
        serde_json::from_value(serde_json::json!({
            "mode": "exclusive",
            "vram": 0,
            "expected_runtime_secs": 60,
            "share": share,
            "prepares": true,
        }))
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn place_mux_preparation_wait_parks_clears_target_unblocks_peer_unparks_and_transfers() {
        let (d, dir) = tests::daemon(serde_json::json!({
            "preparation_places": 1,
            "preparation_places_per_share": 1,
            "preparation_max_jobs": 1,
            "preparation_lead_secs": 0.0,
        }));
        let sock_path = dir.path().join("host.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
        let serve_task = tokio::spawn(serve(d.clone(), listener, Role::Host));
        let daemon_task = tokio::spawn(crate::switch::daemon::run(d.clone()));
        let persist_task = tokio::spawn(crate::switch::persist::run(d.clone(), stop_rx));

        let stream = UnixStream::connect(&sock_path).await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut lines = BufReader::new(r).lines();

        write_line(&mut w, &Request::PlaceMux).await.unwrap();
        let hello_line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let hello: serde_json::Value = serde_json::from_str(&hello_line).unwrap();
        assert_eq!(hello["ok"], true);
        assert_eq!(hello["place_mux_protocol"], 1);
        assert_eq!(hello["place_mux_wait_protocol"], 1);

        // Unknown client_id is refused.
        write_line(
            &mut w,
            &PlaceMuxCmd::PreparationWait {
                client_id: "missing".into(),
                reason: "waiting".into(),
                parked: true,
            },
        )
        .await
        .unwrap();
        match read_event(&mut lines).await {
            PlaceMuxEvent::Error { client_id, error } => {
                assert_eq!(client_id, "missing");
                assert_eq!(error, "unknown place_mux client_id");
            }
            other => panic!("expected unknown client_id error, got {other:?}"),
        }

        // Add p1 and wait until it is told.
        write_line(
            &mut w,
            &PlaceMuxCmd::Add {
                client_id: "p1".into(),
                request: mux_place_request("park-mux"),
            },
        )
        .await
        .unwrap();
        let (p1_id, p1_told_immediately) = read_until_added(&mut lines, "p1").await;
        if !p1_told_immediately {
            assert_eq!(read_until_prepare(&mut lines, "p1").await, p1_id);
        }

        // Add p2 while preparation_places == 1: p2 stays untold.
        write_line(
            &mut w,
            &PlaceMuxCmd::Add {
                client_id: "p2".into(),
                request: mux_place_request("park-mux"),
            },
        )
        .await
        .unwrap();
        let (p2_id, p2_told_immediately) = read_until_added(&mut lines, "p2").await;
        assert!(!p2_told_immediately, "p2 must stay untold while p1 holds the sole slot");

        // Untold place p2 refuses PreparationWait.
        write_line(
            &mut w,
            &PlaceMuxCmd::PreparationWait {
                client_id: "p2".into(),
                reason: "waiting".into(),
                parked: true,
            },
        )
        .await
        .unwrap();
        loop {
            match read_event(&mut lines).await {
                PlaceMuxEvent::Waiting { .. } => continue,
                PlaceMuxEvent::Error { client_id, error } => {
                    assert_eq!(client_id, "p2");
                    assert!(error.contains("told") || error.contains("place"), "{error}");
                    break;
                }
                other => panic!("expected untold Error for p2, got {other:?}"),
            }
        }

        // Record p1's queue key before parking (keep p1 local so p2 stays untold until p1 parks).
        let side = Side::Host(unsafe { libc::geteuid() });
        let p1_key_before = d.with(|s| {
            let job = s.job(side, p1_id).unwrap();
            assert!(job.counted());
            assert!(
                !s.job(side, p2_id).unwrap().place.as_ref().unwrap().told(),
                "p2 must still be untold before p1 parks"
            );
            job.key
        });

        // Park p1: acks, drops counted(), and wakes p2.
        write_line(
            &mut w,
            &PlaceMuxCmd::PreparationWait {
                client_id: "p1".into(),
                reason: "waiting for host memory: 12 GiB".into(),
                parked: true,
            },
        )
        .await
        .unwrap();
        let mut p1_acked = false;
        let mut p2_prepared = false;
        while !(p1_acked && p2_prepared) {
            match read_event(&mut lines).await {
                PlaceMuxEvent::PreparationWaitAck { client_id } if client_id == "p1" => {
                    p1_acked = true;
                }
                PlaceMuxEvent::Prepare {
                    client_id, job_id, ..
                } if client_id == "p2" => {
                    assert_eq!(job_id, p2_id);
                    p2_prepared = true;
                }
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("unexpected event while parking p1: {other:?}"),
            }
        }

        d.with(|s| {
            let job = s.job(side, p1_id).unwrap();
            assert!(!job.counted(), "parked place must not count against cap");
            let place = job.place.as_ref().unwrap();
            assert!(place.parked);
            assert_eq!(
                place.waiting.as_deref(),
                Some("waiting for host memory: 12 GiB")
            );
            assert_eq!(job.key, p1_key_before);
        });

        // Attach a prepared external target on now-told p2 and park it: parking clears target.
        d.with(|s| {
            let place = s.job_mut(side, p2_id).unwrap().place.as_mut().unwrap();
            place.set_prepared_target(Some(GpuAssignment {
                gpu_id: "vast-9:0".into(),
                location: GpuLocation::External,
                provider: Some("vast".into()),
                instance_id: Some("inst-9".into()),
                device_ordinal: Some(0),
                endpoint: None,
            }));
            assert!(place.target.is_some());
        });
        write_line(
            &mut w,
            &PlaceMuxCmd::PreparationWait {
                client_id: "p2".into(),
                reason: "waiting for remote staging".into(),
                parked: true,
            },
        )
        .await
        .unwrap();
        loop {
            match read_event(&mut lines).await {
                PlaceMuxEvent::PreparationWaitAck { client_id } if client_id == "p2" => break,
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("expected PreparationWaitAck for p2 park, got {other:?}"),
            }
        }
        d.with(|s| {
            let place = s.job(side, p2_id).unwrap().place.as_ref().unwrap();
            assert!(place.parked);
            assert!(place.target.is_none(), "parking must clear prepared target");
            assert!(place.prepared_gpu_id.is_none());
        });

        // Unpark p1 with empty reason: restores counted(), keeps queue position ahead of p2.
        write_line(
            &mut w,
            &PlaceMuxCmd::PreparationWait {
                client_id: "p1".into(),
                reason: String::new(),
                parked: false,
            },
        )
        .await
        .unwrap();
        loop {
            match read_event(&mut lines).await {
                PlaceMuxEvent::PreparationWaitAck { client_id } if client_id == "p1" => break,
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("expected PreparationWaitAck for unpark, got {other:?}"),
            }
        }

        d.with(|s| {
            let p1 = s.job(side, p1_id).unwrap();
            let p2 = s.job(side, p2_id).unwrap();
            assert!(p1.counted(), "unparked place counts again");
            let place = p1.place.as_ref().unwrap();
            assert!(!place.parked);
            assert!(place.waiting.is_none());
            assert_eq!(p1.key, p1_key_before, "unparking must preserve queue position");
            assert!(p1.key < p2.key, "p1 stays ahead of p2");
        });

        // Transfer unparked p1 to a live child process.
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let to = ProcessIdentity {
            pid: child.id(),
            birth: crate::procs::started(child.id()).unwrap(),
        };
        write_line(
            &mut w,
            &PlaceMuxCmd::Transfer {
                client_id: "p1".into(),
                to,
            },
        )
        .await
        .unwrap();
        loop {
            match read_event(&mut lines).await {
                PlaceMuxEvent::Transferred {
                    client_id,
                    to: got_to,
                    job,
                } if client_id == "p1" => {
                    assert_eq!(got_to, to);
                    assert_eq!(job.id, p1_id);
                    break;
                }
                PlaceMuxEvent::Waiting { .. } => continue,
                other => panic!("expected Transferred for p1, got {other:?}"),
            }
        }

        let _ = child.kill();
        let _ = child.wait();
        let _ = stop_tx.send(());
        let _ = persist_task.await;
        serve_task.abort();
        daemon_task.abort();
    }
}
