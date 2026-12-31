use std::ffi::OsString;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use gpu_arbiter::agent_detect;
use gpu_arbiter::cli;
use gpu_arbiter::client::{self, checked, find_job, get_status, request};
use gpu_arbiter::git_meta;
use gpu_arbiter::gpu_display::GpuDisplayContext;
use gpu_arbiter::live;
use gpu_arbiter::front_end::{self, CancelFile};
use gpu_arbiter::lease::{Lease, PLACE_HANDOVER};
use gpu_arbiter::protocol::{
    build_identity, format_priority, normalize_gpu_class, now_unix, parse_compute_cap,
    parse_priority_arg, parse_vram, Category, DeferWorkRequest, ExecutionTarget,
    IdleNotifySubView, JobSpec, JobState, LeaseRequest, Mode, OwnJob, PendingWorkView, Request,
    Status, WatchdogPolicy,
};
use gpu_arbiter::disks_view;
use gpu_arbiter::rentals_view;
use gpu_arbiter::status_view::{
    self, command_line, display_state, duration, exit_of, profile_line, queued_time, ram_cell,
    size, what,
};
use gpu_arbiter::switch::disks::{DiskRecord, DisksSnapshot};
use gpu_arbiter::switch::rentals::{RentalRecord, RentalsSnapshot, RentalsSummary};

const USAGE: &str = "\
usage: gpu-run [--socket PATH] COMMAND
  submit (--exclusive | --shared --vram SIZE) [--category C] [--cooperative [--turn-secs T]]
         [--name NAME] [--priority N|maxN] [--timeout SECS] [--kill-grace-secs F] [--expected-secs SECS] [--share S]
         [--idle-only [--idle-dwell-secs D]] [--agent T3-UUID|I_AM_NOT_AN_AGENT]
         [--kernel-name K --measurement-cell CELL|NONE | --experiment-name E --iteration-name I
          | --model-name M --purpose P] [--git-version SHA] [--git-branch BR] [--cluster ID]
         [--mean-power-alert W] [--mean-usage-alert PCT]
         [--runner R] [--opsec | --no-opsec] [--allow-external] [--no-local | --external-only] [--prefer-local]
         [--gpu-class C[,C...]] [--arch sm_XYZ[,...]] [--compute-cap M.m[,...]]
         [--min-compute-cap M.m] [--exact-compute-cap M.m] [--min-vram SIZE] [--min-sm-count N] [--max-sm-count N]
         [--min-pcie-bw GBPS] [--min-pci-gen N] [--min-gpu-lanes N] [--min-host-ram SIZE]
         [--allow-interruptible | --no-interruptible] [--allow-china] [--gpu-name-contains TEXT] [--gpu-id ID]
         [--notify-t3] [--notify-message TEXT] [--work-id ID] [--] CMD...
                                 queue CMD in the joint GPU line; it runs with this
                                 env/cwd/umask. SIZE like 12G, 1536M, 2.5GiB or bytes.
                                 C: train benchmark accuracy test eval inference other.
                                 N: -128..127 or max<N> (e.g. max0, max10), default 0
                                 SECS: SIGTERM the job after this long running, SIGKILL
                                 10 s later (default: no limit)
                                 S: the share whose turn it takes in the line (default:
                                 your user's pool)
                                 T: a cooperative job's turn: it is asked to yield to a
                                 waiting exclusive job only after T s (at most gpu-switch's
                                 coop_max_turn_secs; default: gpu-switch's turn)
                                 --idle-only: strictly behind all normal work and NInfer;
                                 starts only after the GPU stays continuously empty for D s
                                 (default: gpu-switch's idle_only_dwell_secs)
                                 --notify-t3: send a direct T3 message when the job finishes
                                 (zero waiter process needed)
  defer [submit-flags...] [--checkpoint PATH] [--thread T3-UUID] [--self-leased] [--] CMD...
                                 save work to durable disk (state_dir/pending_work.json) with
                                 zero live process while waiting; survives reboots and wakes
                                 the owning T3 thread when a matching GPU is ready. Pass
                                 --self-leased when CMD acquires its own gpu_queue.Lease
  pending [--json] | pending cancel WORK_ID
                                 list or cancel saved/deferred/checkpointed work on disk
  resume [WORK_ID... | --all | --watch] [--dry-run]
                                 claim saved/checkpointed work from disk and submit it under
                                 your UID/env with GPU_QUEUE_CHECKPOINT_PATH set
  notify [ID[,ID...]] [--cluster ID] [--thread T3-UUID] [--message TEXT] [--fail-fast]
                                 register a zero-process direct T3 completion watch for one or
                                 more jobs or a cluster (exits immediately)
  idle-notify add [--thread T3-UUID] [--provider P[,P...]] [--gpu-class C[,C...]]
                  [--min-vram SIZE] [--min-idle SECS] [--cooldown SECS] [--message TEXT] [--json]
                                 host side: subscribe a T3 thread to idle external GPU availability
                                 alerts (reboot-durable; defaults --thread to current T3 thread)
  idle-notify list [--thread T3-UUID] [--json]
                                 host side: list active idle-GPU notification subscriptions
  idle-notify remove (<SUB_ID> | --thread T3-UUID | --all)
                                 host side: remove one or more idle-GPU notification subscriptions
  prepare-restart [--grace SECS] [--reason TEXT] [--checkpoint-dir DIR]
                  [--notify-t3] [--thread T3-UUID] [--wait] [--json]
                                 freeze new admissions, persist queued jobs to durable disk,
                                 and signal active GPU processes to save checkpoints and exit
  cancel-restart                 abort an active prepare-restart drain and reopen admissions
  place (--exclusive | --shared --vram SIZE) [--category C] [--cooperative [--turn-secs T]] [--expected-secs SECS]
        [--max-runtime-secs SECS] [--shutdown-grace-secs F] [--priority N|maxN] [--label L]
        [--watchdog W] [--share S] [--idle-only [--idle-dwell-secs D]] [--prepare-lead-secs L]
        [--host-memory SIZE] [--agent T3-UUID|I_AM_NOT_AN_AGENT] [--cluster ID]
        [--kernel-name K --measurement-cell CELL|NONE | --experiment-name E --iteration-name I
         | --model-name M --purpose P] [--git-version SHA] [--git-branch BR]
        [--mean-power-alert W] [--mean-usage-alert PCT]
        [--runner R] [--opsec | --no-opsec] [--allow-external] [--no-local | --external-only] [--prefer-local]
        [--gpu-class C[,C...]] [--arch sm_XYZ[,...]] [--compute-cap M.m[,...]]
        [--min-compute-cap M.m] [--exact-compute-cap M.m] [--min-vram SIZE] [--min-sm-count N] [--max-sm-count N]
        [--min-pcie-bw GBPS] [--min-pci-gen N] [--min-gpu-lanes N] [--min-host-ram SIZE]
        [--allow-interruptible | --no-interruptible] [--allow-china] [--gpu-name-contains TEXT] [--gpu-id ID] [--cancel-file PATH] -- ARGV
                                 hold a place in the line; once gpu-switch says to prepare,
                                 execute ARGV here with the place in GPU_QUEUE_PLACE. Exit 125
                                 if PATH appears first, 75 if gpu-switch is unreachable or lacks
                                 a needed capability, 74 if a told place was lost or revoked,
                                 2 on a usage error
  status [ID|T3-UUID] [--json] [--command] [--live]  serving state, the card, every job; --live redraws it
                                 (ID: also a job finished long ago, from the history on disk;
                                  T3-UUID: filter status to jobs scheduled by that agent)
  gpus [--json]                  active local/rented GPUs and past rental ledger with spend,
                                 utilisation, and bring-up/job-prep/teardown waste accounting
  gpus record-historical (--json-file PATH | --json JSON) [--overwrite]
                                 backfill one or more past RentalRecord entries into the permanent ledger
  disks [--json]                 active rented cloud disks/volumes (flagging stopped/detached leaks)
                                 and permanent cross-reboot disk spend across all providers
  disks record-historical (--json-file PATH | --json JSON) [--overwrite]
                                 backfill one or more past DiskRecord entries into the permanent disk ledger
  history [--limit N] [--json]   your finished jobs on disk, the last finished first (N: 50); --json
                                 prints one job per line, as status ID --json does
  switch-gpu                     stop NInfer and hand the GPU to the queued work
  switch-ninfer                  hold the line, let resident jobs finish, start NInfer
  emergency-ninfer [--reason TEXT] [--wait]
                                 host side: emergency NInfer handover, escalating local running
                                 jobs via SIGINT -> 60s -> SIGINT -> 30s -> SIGTERM -> 5s -> SIGKILL
                                 without touching external GPU jobs (--wait blocks until SERVING)
  rental stop TARGET [--force] [--grace SECS] [--reason TEXT]
                                 host side: drain and release an active rented GPU machine
  rental extend-deadline TARGET (--secs N | --until UNIX) [--reason TEXT]
                                 host side: push back a rented GPU machine's max-runtime deadline
  rental extend-idle TARGET --secs N [--reason TEXT]
                                 host side: extend an idle rental window (hard cap 600s / 10 min)
  wait ID [--report]             block until job ID ends; exit with its exit code
                                 (--report: print how it went, with its log's end on failure)
  logs ID [-f]                   print (or follow) the job's combined stdout/stderr
  priority ID|HANDLE N|maxN      change the priority of your queued job (-128..127 or maxN)
  cancel ID                      remove a queued job, or SIGTERM a running one
  kill HANDLE                    host side: SIGINT/SIGTERM/SIGKILL a container job
  set-host-cache MIB [--apply-now]
  set-profile NAME [--apply-now] NInfer settings for its next start
  serve on|off|status            NInfer on or off; status shows only state and profile
  completions bash               print a bash completion script
  mcp [--max-timeout-secs N]     stdio MCP server for Claude Code: only calls that return at once
  hook                           Claude Code PreToolUse hook (JSON on stdin): refuses a blocking
                                 gpu-run in a foreground Bash call
The socket comes from --socket or $GPU_SWITCH_SOCKET.";

fn main() -> ExitCode {
    gpu_arbiter::heap::configure();
    let mut args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|a| a == "__runner") {
        return gpu_arbiter::runner::main(args.split_off(1));
    }
    if args.first().is_some_and(|a| a == "__complete") {
        // `__complete CWORD WORDS...`: candidates one per line, never an error.
        let words: Vec<String> = args[1..]
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        if let Some((cword, words)) = words.split_first() {
            if let Ok(cword) = cword.parse() {
                let env = std::env::var_os("GPU_SWITCH_SOCKET").map(PathBuf::from);
                for c in cli::complete(words, cword, env, &cli::live_status) {
                    println!("{c}");
                }
            }
        }
        return ExitCode::SUCCESS;
    }
    if args.first().is_some_and(|a| a == cli::COMPLETIONS) {
        return match args.get(1).and_then(|s| s.to_str()) {
            Some("bash") if args.len() == 2 => {
                print!("{}", cli::BASH);
                ExitCode::SUCCESS
            }
            _ => usage(),
        };
    }
    let mut socket = std::env::var_os("GPU_SWITCH_SOCKET").map(PathBuf::from);
    if args.first().is_some_and(|a| a == cli::SOCKET) {
        if args.len() < 2 {
            return usage();
        }
        socket = Some(PathBuf::from(args.remove(1)));
        args.remove(0);
    }
    let Some((cmd, rest)) = args.split_first() else {
        return usage();
    };
    let cmd = cmd.to_string_lossy().into_owned();
    if cmd == "help" || cmd == "-h" || cmd == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if cmd == "hook" && rest.is_empty() {
        return gpu_arbiter::hook::run();
    }
    if cmd == "mcp" {
        let rest: Vec<String> = rest
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        return gpu_arbiter::mcp::run(socket, &rest);
    }
    let Some(socket) = socket else {
        eprintln!("gpu-run: no gpu-switch socket; pass --socket PATH or set GPU_SWITCH_SOCKET");
        return ExitCode::from(2);
    };
    let rest_str: Vec<String> = rest
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let result = match cmd.as_str() {
        cli::SUBMIT => submit(&socket, rest),
        cli::DEFER => defer_cmd(&socket, rest),
        cli::PENDING => pending_cmd(&socket, &rest_str),
        cli::RESUME => resume_cmd(&socket, &rest_str),
        cli::NOTIFY => notify_cmd(&socket, &rest_str),
        cli::IDLE_NOTIFY => idle_notify_cmd(&socket, &rest_str),
        cli::PREPARE_RESTART => prepare_restart_cmd(&socket, &rest_str),
        cli::CANCEL_RESTART if rest.is_empty() => simple(&socket, Request::CancelRestart),
        cli::PLACE => Ok(place(&socket, rest)),
        cli::STATUS => status(&socket, &rest_str),
        cli::GPUS => gpus_cmd(&socket, &rest_str),
        cli::DISKS => disks_cmd(&socket, &rest_str),
        cli::SWITCH_GPU if rest.is_empty() => simple(&socket, Request::SwitchGpu),
        cli::SWITCH_NINFER if rest.is_empty() => simple(&socket, Request::SwitchNinfer),
        cli::EMERGENCY_NINFER => emergency_ninfer_cmd(&socket, &rest_str),
        cli::RENTAL => rental_cmd(&socket, &rest_str),
        cli::WAIT => {
            let (id, report) = match rest_str.as_slice() {
                [id] => (id, false),
                [id, flag] if flag == "--report" => (id, true),
                _ => return usage(),
            };
            match id.parse() {
                Ok(id) => wait(&socket, id, report),
                Err(_) => return usage(),
            }
        }
        cli::LOGS => logs(&socket, &rest_str),
        cli::HISTORY => history(&socket, &rest_str),
        cli::CHANGE_PRIORITY => match rest_str.as_slice() {
            [job, priority] => {
                simple(&socket, Request::SetPriority {
                    job: job.clone(),
                    priority: priority.clone(),
                })
            }
            _ => return usage(),
        },
        cli::CANCEL => match one_id(&rest_str) {
            Some(id) => simple(&socket, Request::Cancel { id }),
            None => return usage(),
        },
        cli::KILL => match rest_str.as_slice() {
            [h] => simple(&socket, Request::Kill { handle: h.clone() }),
            _ => return usage(),
        },
        cli::SET_HOST_CACHE => match with_apply_now(&rest_str) {
            Some((m, apply_now)) => match m.parse() {
                Ok(mib) => simple(&socket, Request::SetHostCache { mib, apply_now }),
                Err(_) => return usage(),
            },
            None => return usage(),
        },
        cli::SET_PROFILE => match with_apply_now(&rest_str) {
            Some((p, apply_now)) => simple(
                &socket,
                Request::SetProfile {
                    profile: p.clone(),
                    apply_now,
                },
            ),
            None => return usage(),
        },
        cli::SERVE => match rest_str.as_slice() {
            [a] if a == cli::SERVE_ON => serve(&socket, Request::Serve { on: true }),
            [a] if a == cli::SERVE_OFF => serve(&socket, Request::Serve { on: false }),
            [a] if a == cli::SERVE_STATUS => serve(&socket, Request::ServeStatus),
            _ => return usage(),
        },
        _ => return usage(),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("gpu-run: {e}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}

fn one_id(args: &[String]) -> Option<u64> {
    match args {
        [id] => id.parse().ok(),
        _ => None,
    }
}

fn with_apply_now(args: &[String]) -> Option<(&String, bool)> {
    match args {
        [v] => Some((v, false)),
        [v, f] | [f, v] if f == cli::APPLY_NOW => Some((v, true)),
        _ => None,
    }
}

fn simple(socket: &Path, req: Request) -> Result<ExitCode, String> {
    let reply = checked(request(socket, &req)?)?;
    if let Some(m) = reply.message {
        println!("{m}");
    }
    Ok(ExitCode::SUCCESS)
}

fn parse_rental_request(args: &[String]) -> Result<Request, String> {
    let Some((action, rest)) = args.split_first() else {
        return Err(
            "usage: gpu-run rental (stop|extend-deadline|extend-idle) TARGET [OPTIONS]".into(),
        );
    };
    match action.as_str() {
        cli::RENTAL_STOP => {
            let mut target: Option<String> = None;
            let mut force = false;
            let mut grace_secs: Option<u64> = None;
            let mut reason: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                match a {
                    cli::FORCE => force = true,
                    cli::GRACE => {
                        i += 1;
                        let v = rest.get(i).ok_or("--grace needs a number of seconds")?;
                        grace_secs = Some(
                            v.parse::<u64>()
                                .map_err(|_| format!("--grace needs whole seconds, not {v:?}"))?,
                        );
                    }
                    cli::REASON => {
                        i += 1;
                        let v = rest.get(i).ok_or("--reason needs text")?;
                        reason = Some(v.clone());
                    }
                    s if s.starts_with("--") => return Err(format!("unknown option {s}")),
                    pos => {
                        if target.is_some() {
                            return Err(format!("unexpected extra argument {pos:?}"));
                        }
                        target = Some(pos.to_string());
                    }
                }
                i += 1;
            }
            let target =
                target.ok_or("usage: gpu-run rental stop TARGET [--force] [--grace SECS] [--reason TEXT]")?;
            Ok(Request::RentalStop {
                target,
                reason,
                force,
                grace_secs,
            })
        }
        cli::RENTAL_EXTEND_DEADLINE => {
            let mut target: Option<String> = None;
            let mut add_secs: Option<u64> = None;
            let mut deadline_unix: Option<f64> = None;
            let mut reason: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                match a {
                    cli::SECS => {
                        i += 1;
                        let v = rest.get(i).ok_or("--secs needs positive whole seconds")?;
                        add_secs = Some(seconds(v)?);
                    }
                    cli::UNTIL => {
                        i += 1;
                        let v = rest.get(i).ok_or("--until needs a Unix timestamp")?;
                        let ts = v
                            .parse::<f64>()
                            .ok()
                            .filter(|u| u.is_finite() && *u > 0.0)
                            .ok_or_else(|| format!("--until needs a positive Unix timestamp, not {v:?}"))?;
                        deadline_unix = Some(ts);
                    }
                    cli::REASON => {
                        i += 1;
                        let v = rest.get(i).ok_or("--reason needs text")?;
                        reason = Some(v.clone());
                    }
                    s if s.starts_with("--") => return Err(format!("unknown option {s}")),
                    pos => {
                        if target.is_some() {
                            return Err(format!("unexpected extra argument {pos:?}"));
                        }
                        target = Some(pos.to_string());
                    }
                }
                i += 1;
            }
            let target = target.ok_or(
                "usage: gpu-run rental extend-deadline TARGET (--secs N | --until UNIX) [--reason TEXT]",
            )?;
            if add_secs.is_some() == deadline_unix.is_some() {
                return Err("specify exactly one of --secs N or --until UNIX".into());
            }
            Ok(Request::RentalExtendDeadline {
                target,
                add_secs,
                deadline_unix,
                reason,
            })
        }
        cli::RENTAL_EXTEND_IDLE => {
            let mut target: Option<String> = None;
            let mut secs_opt: Option<u64> = None;
            let mut reason: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                match a {
                    cli::SECS => {
                        i += 1;
                        let v = rest.get(i).ok_or("--secs needs a number of seconds (1..=600)")?;
                        secs_opt = Some(
                            v.parse::<u64>()
                                .map_err(|_| format!("--secs needs whole seconds (1..=600), not {v:?}"))?,
                        );
                    }
                    cli::REASON => {
                        i += 1;
                        let v = rest.get(i).ok_or("--reason needs text")?;
                        reason = Some(v.clone());
                    }
                    s if s.starts_with("--") => return Err(format!("unknown option {s}")),
                    pos => {
                        if target.is_some() {
                            return Err(format!("unexpected extra argument {pos:?}"));
                        }
                        target = Some(pos.to_string());
                    }
                }
                i += 1;
            }
            let target = target.ok_or(
                "usage: gpu-run rental extend-idle TARGET --secs N [--reason TEXT]",
            )?;
            let secs = secs_opt
                .ok_or("usage: gpu-run rental extend-idle TARGET --secs N [--reason TEXT]")?;
            Ok(Request::RentalExtendIdle {
                target,
                secs,
                reason,
            })
        }
        other => Err(format!(
            "unknown rental subcommand {other:?}; expected stop, extend-deadline, or extend-idle"
        )),
    }
}

fn rental_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let req = parse_rental_request(args)?;
    simple(socket, req)
}

fn parse_emergency_ninfer_args(args: &[String]) -> Result<(Option<String>, bool), String> {
    let mut reason: Option<String> = None;
    let mut wait = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            cli::REASON => {
                i += 1;
                let v = args.get(i).ok_or("--reason needs text")?;
                reason = Some(v.clone());
            }
            cli::WAIT_FLAG => wait = true,
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    Ok((reason, wait))
}

fn emergency_ninfer_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let (reason, wait) = parse_emergency_ninfer_args(args)?;
    let reply = checked(request(socket, &Request::EmergencyNinfer { reason })?)?;
    if let Some(m) = reply.message {
        println!("{m}");
    }
    let mut serve = reply.serve;
    if !wait {
        if let Some(s) = serve {
            println!("{}", s.phase);
            println!(
                "{}",
                profile_line(s.profile_current.as_deref(), s.profile_pending.as_deref())
            );
        }
        return Ok(ExitCode::SUCCESS);
    }
    loop {
        if let Some(ref s) = serve {
            match s.phase.as_str() {
                "SERVING" => {
                    println!("{}", s.phase);
                    println!(
                        "{}",
                        profile_line(s.profile_current.as_deref(), s.profile_pending.as_deref())
                    );
                    return Ok(ExitCode::SUCCESS);
                }
                "FAILED" | "OFF" => {
                    return Err(format!("emergency-ninfer ended in phase {}", s.phase));
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(250));
        let st = checked(request(socket, &Request::ServeStatus)?)?;
        serve = st.serve;
    }
}

/// For the host user: the daemon's message (phase words only), the phase,
/// the profiles. Nothing else from the reply is printed.
fn serve(socket: &Path, req: Request) -> Result<ExitCode, String> {
    let reply = checked(request(socket, &req)?)?;
    let s = reply.serve.ok_or("reply without serve status")?;
    if let Some(m) = reply.message {
        println!("{m}");
    }
    println!("{}", s.phase);
    println!(
        "{}",
        profile_line(s.profile_current.as_deref(), s.profile_pending.as_deref())
    );
    Ok(ExitCode::SUCCESS)
}

/// The flags `submit` and `place` share: what a job declares of its GPU use.
#[derive(Default)]
struct SpecFlags {
    mode: Option<Mode>,
    vram: Option<u64>,
    category: Category,
    cooperative: bool,
    turn_secs: Option<f64>,
    priority: i8,
    max_priority: Option<i64>,
    expected_runtime_secs: Option<i64>,
    watchdog: WatchdogPolicy,
    share: Option<String>,
    kill_grace_secs: Option<f64>,
    idle_only: bool,
    idle_dwell_secs: Option<f64>,
    agent_id: Option<String>,
    kernel_name: Option<String>,
    measurement_cell: Option<String>,
    experiment_name: Option<String>,
    iteration_name: Option<String>,
    model_name: Option<String>,
    purpose: Option<String>,
    git_commit: Option<String>,
    git_branch: Option<String>,
    cluster: Option<String>,
    mean_power_alert_watts: Option<f64>,
    mean_usage_alert_percent: Option<f64>,
    runner: Option<String>,
    opsec: Option<bool>,
    allow_external: bool,
    no_local: bool,
    prefer_local: bool,
    allowed_gpu_classes: Vec<String>,
    allowed_compute_caps: Vec<[u32; 2]>,
    min_compute_cap: Option<[u32; 2]>,
    exact_compute_cap: Option<[u32; 2]>,
    min_vram_bytes: Option<u64>,
    min_sm_count: Option<u32>,
    max_sm_count: Option<u32>,
    min_pcie_bw_gbps: Option<f64>,
    min_pci_gen: Option<u32>,
    min_gpu_lanes: Option<u32>,
    min_host_ram_bytes: Option<u64>,
    allow_interruptible: Option<bool>,
    allow_china: bool,
    gpu_name_contains: Option<String>,
    gpu_id: Option<String>,
    notify_on_complete: bool,
    notify_message: Option<String>,
    work_id: Option<String>,
}

impl SpecFlags {
    /// Takes `flag` if it is one of the spec's, reading its value with `value`.
    fn take(
        &mut self,
        flag: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            cli::EXCLUSIVE | cli::SHARED if self.mode.is_some() => {
                return Err("name one mode: --exclusive or --shared".into())
            }
            cli::EXCLUSIVE => self.mode = Some(Mode::Exclusive),
            cli::SHARED => self.mode = Some(Mode::Shared),
            cli::VRAM => {
                let v = value()?;
                self.vram = Some(parse_vram(&v).ok_or_else(|| {
                    format!("not a VRAM size: {v:?} (e.g. 12G, 1536M, 2.5GiB)")
                })?);
            }
            cli::CATEGORY => {
                let v = value()?;
                self.category =
                    Category::parse(&v).ok_or_else(|| format!("unknown category {v:?}"))?;
            }
            cli::COOPERATIVE => self.cooperative = true,
            cli::TURN => {
                let v = value()?;
                self.turn_secs = Some(v.parse::<f64>().map_err(|_| format!("--turn-secs needs seconds, not {v:?}"))?);
            }
            cli::PRIORITY => {
                let v = value()?;
                (self.priority, self.max_priority) = parse_priority_arg(&v)?.fields();
            }
            cli::EXPECTED => {
                let v = value()?;
                self.expected_runtime_secs = Some(
                    v.parse::<i64>()
                        .map_err(|_| "--expected-secs needs positive seconds or -1")?,
                );
            }
            cli::WATCHDOG => self.watchdog = WatchdogPolicy::parse(&value()?)?,
            cli::SHARE => self.share = Some(value()?),
            cli::KILL_GRACE => {
                let v = value()?;
                let g = v
                    .parse::<f64>()
                    .map_err(|_| format!("--kill-grace-secs needs seconds (0..=120), not {v:?}"))?;
                gpu_arbiter::protocol::validate_shutdown_grace(Some(g))?;
                self.kill_grace_secs = Some(g);
            }
            cli::IDLE_ONLY => self.idle_only = true,
            cli::IDLE_DWELL => {
                let v = value()?;
                self.idle_dwell_secs = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("--idle-dwell-secs needs seconds, not {v:?}"))?,
                );
            }
            cli::AGENT => self.agent_id = Some(value()?),
            cli::KERNEL_NAME => self.kernel_name = Some(value()?),
            cli::MEASUREMENT_CELL => self.measurement_cell = Some(value()?),
            cli::EXPERIMENT_NAME => self.experiment_name = Some(value()?),
            cli::ITERATION_NAME => self.iteration_name = Some(value()?),
            cli::MODEL_NAME => self.model_name = Some(value()?),
            cli::PURPOSE => self.purpose = Some(value()?),
            cli::GIT_VERSION => self.git_commit = Some(value()?),
            cli::GIT_BRANCH => self.git_branch = Some(value()?),
            cli::CLUSTER => self.cluster = Some(value()?),
            cli::MEAN_POWER_ALERT => {
                let v = value()?;
                self.mean_power_alert_watts = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("--mean-power-alert needs watts, not {v:?}"))?,
                );
            }
            cli::MEAN_USAGE_ALERT => {
                let v = value()?;
                self.mean_usage_alert_percent = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("--mean-usage-alert needs percent 0..100, not {v:?}"))?,
                );
            }
            cli::RUNNER => self.runner = Some(value()?),
            cli::OPSEC => self.opsec = Some(true),
            cli::NO_OPSEC => self.opsec = Some(false),
            cli::ALLOW_EXTERNAL => self.allow_external = true,
            cli::NO_LOCAL => self.no_local = true,
            cli::EXTERNAL_ONLY => {
                self.allow_external = true;
                self.no_local = true;
            }
            cli::PREFER_LOCAL => self.prefer_local = true,
            cli::GPU_CLASS => {
                let raw = value()?;
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let norm = normalize_gpu_class(tok);
                    if norm.is_empty() {
                        return Err(format!("invalid --gpu-class entry {tok:?}"));
                    }
                    if !self.allowed_gpu_classes.contains(&norm) {
                        self.allowed_gpu_classes.push(norm);
                    }
                }
                if self.allowed_gpu_classes.is_empty() {
                    return Err("--gpu-class needs at least one GPU class (e.g. rtx_5090,rtx_pro_6000)".into());
                }
            }
            cli::ARCH | cli::COMPUTE_CAP => {
                let raw = value()?;
                let mut added = 0;
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let cc = parse_compute_cap(tok)?;
                    if !self.allowed_compute_caps.contains(&cc) {
                        self.allowed_compute_caps.push(cc);
                    }
                    added += 1;
                }
                if added == 0 {
                    return Err(format!("{flag} needs at least one compute cap / arch (e.g. sm_120, 12.0)"));
                }
            }
            cli::MIN_COMPUTE_CAP => self.min_compute_cap = Some(parse_compute_cap(&value()?)?),
            cli::EXACT_COMPUTE_CAP => self.exact_compute_cap = Some(parse_compute_cap(&value()?)?),
            cli::MIN_VRAM => {
                let v = value()?;
                self.min_vram_bytes = Some(parse_vram(&v).ok_or_else(|| {
                    format!("not a VRAM size for --min-vram: {v:?} (e.g. 24G, 32GiB)")
                })?);
            }
            cli::MIN_SM_COUNT => {
                let v = value()?;
                self.min_sm_count = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("--min-sm-count needs a non-negative integer, not {v:?}"))?,
                );
            }
            cli::MAX_SM_COUNT => {
                let v = value()?;
                self.max_sm_count = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("--max-sm-count needs a non-negative integer, not {v:?}"))?,
                );
            }
            cli::MIN_PCIE_BW => {
                let v = value()?;
                self.min_pcie_bw_gbps = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("--min-pcie-bw needs GB/s, not {v:?}"))?,
                );
            }
            cli::MIN_PCI_GEN => {
                let v = value()?;
                let gen_num = v
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("--min-pci-gen needs a positive integer (e.g. 5), not {v:?}"))?;
                self.min_pci_gen = Some(gen_num);
            }
            cli::MIN_GPU_LANES => {
                let v = value()?;
                let lanes = v
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("--min-gpu-lanes needs a positive integer (e.g. 16), not {v:?}"))?;
                self.min_gpu_lanes = Some(lanes);
            }
            cli::MIN_HOST_RAM => {
                let v = value()?;
                self.min_host_ram_bytes = Some(parse_vram(&v).ok_or_else(|| {
                    format!("not a RAM size for --min-host-ram: {v:?} (e.g. 48G, 64GiB)")
                })?);
            }
            cli::ALLOW_INTERRUPTIBLE => {
                if self.allow_interruptible == Some(false) {
                    return Err("--allow-interruptible cannot be combined with --no-interruptible".into());
                }
                self.allow_interruptible = Some(true);
            }
            cli::NO_INTERRUPTIBLE => {
                if self.allow_interruptible == Some(true) {
                    return Err("--no-interruptible cannot be combined with --allow-interruptible".into());
                }
                self.allow_interruptible = Some(false);
            }
            cli::ALLOW_CHINA => self.allow_china = true,
            cli::GPU_NAME_CONTAINS => self.gpu_name_contains = Some(value()?),
            cli::GPU_ID => self.gpu_id = Some(value()?),
            cli::NOTIFY_T3 => self.notify_on_complete = true,
            cli::NOTIFY_MESSAGE => {
                self.notify_message = Some(value()?);
                self.notify_on_complete = true;
            }
            cli::WORK_ID => self.work_id = Some(value()?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn spec(self, max_runtime_secs: Option<u64>) -> Result<JobSpec, String> {
        let mode = self
            .mode
            .ok_or("every submit names its mode: --exclusive or --shared --vram SIZE")?;
        let mut identity = build_identity(
            self.kernel_name,
            self.measurement_cell,
            self.experiment_name,
            self.iteration_name,
            self.model_name,
            self.purpose,
            self.git_commit,
            self.git_branch,
            self.category,
        )?;
        if let Some(id) = identity.as_mut() {
            if id.git_commit.is_none() || id.git_branch.is_none() {
                if let Ok(cwd) = std::env::current_dir() {
                    let meta = git_meta::detect(&cwd);
                    if id.git_commit.is_none() {
                        id.git_commit = meta.commit;
                    }
                    if id.git_branch.is_none() {
                        id.git_branch = meta.branch;
                    }
                }
            }
        }
        let allow_external = self.allow_external
            || (self.opsec == Some(true)
                && self.gpu_id.as_deref() != Some("local")
                && !self.idle_only);
        let has_target = self.runner.is_some()
            || self.opsec.is_some()
            || allow_external
            || self.no_local
            || self.prefer_local
            || !self.allowed_gpu_classes.is_empty()
            || !self.allowed_compute_caps.is_empty()
            || self.min_compute_cap.is_some()
            || self.exact_compute_cap.is_some()
            || self.min_vram_bytes.is_some()
            || self.min_sm_count.is_some()
            || self.max_sm_count.is_some()
            || self.min_pcie_bw_gbps.is_some()
            || self.min_pci_gen.is_some()
            || self.min_gpu_lanes.is_some()
            || self.min_host_ram_bytes.is_some()
            || self.allow_interruptible.is_some()
            || self.allow_china
            || self.gpu_name_contains.is_some()
            || self.gpu_id.is_some();
        let runner = self
            .runner
            .or_else(|| (self.opsec == Some(true)).then(|| "opsec".to_string()));
        let execution_target = has_target.then(|| ExecutionTarget {
            runner,
            allow_local: !self.no_local,
            allow_external,
            prefer_external: if self.prefer_local {
                Some(false)
            } else if allow_external {
                Some(true)
            } else {
                None
            },
            allowed_gpu_classes: self.allowed_gpu_classes,
            allowed_compute_caps: self.allowed_compute_caps,
            min_compute_cap: self.min_compute_cap,
            exact_compute_cap: self.exact_compute_cap,
            min_vram_bytes: self.min_vram_bytes,
            min_sm_count: self.min_sm_count,
            max_sm_count: self.max_sm_count,
            min_pcie_bw_gbps: self.min_pcie_bw_gbps,
            min_pci_gen: self.min_pci_gen,
            min_gpu_lanes: self.min_gpu_lanes,
            min_host_ram_bytes: self.min_host_ram_bytes,
            allow_interruptible: self.allow_interruptible,
            allow_china: self.allow_china,
            gpu_name_contains: self.gpu_name_contains,
            gpu_id: self.gpu_id,
            opsec: self.opsec,
        });
        let agent_id = self.agent_id.or_else(agent_detect::detect_client_agent_id);
        let work_id = self.work_id.or_else(|| {
            std::env::var("GPU_QUEUE_WORK_ID")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
        let spec = JobSpec {
            mode,
            vram: self.vram.unwrap_or(0),
            category: self.category,
            cooperative: self.cooperative,
            priority: self.priority,
            max_priority: self.max_priority,
            max_runtime_secs,
            expected_runtime_secs: self.expected_runtime_secs,
            watchdog: self.watchdog,
            share: self.share,
            turn_secs: self.turn_secs,
            idle_only: self.idle_only,
            idle_dwell_secs: self.idle_dwell_secs,
            prepare_lead_secs: None,
            startup: None,
            host_memory_bytes: None,
            agent_id,
            identity,
            cluster: self.cluster,
            mean_power_alert_watts: self.mean_power_alert_watts,
            mean_usage_alert_percent: self.mean_usage_alert_percent,
            execution_target,
            notify_on_complete: self.notify_on_complete,
            notify_message: self.notify_message,
            kill_grace_secs: self.kill_grace_secs,
            work_id,
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// Positive whole seconds.
fn seconds(v: &str) -> Result<u64, String> {
    v.parse()
        .ok()
        .filter(|s| *s > 0)
        .ok_or_else(|| format!("not a number of seconds: {v:?}"))
}

fn parse_spec(args: &[OsString]) -> Result<(JobSpec, Option<String>, &[OsString]), String> {
    let mut flags = SpecFlags::default();
    let mut name = None;
    let mut max_runtime_secs = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].to_string_lossy();
        let mut value = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .map(|v| v.to_string_lossy().into_owned())
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_ref() {
            cli::END => {
                i += 1;
                break;
            }
            cli::TIMEOUT => max_runtime_secs = Some(seconds(&value()?)?),
            cli::NAME => name = Some(value()?),
            flag if flags.take(flag, &mut value)? => {}
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => break,
        }
        i += 1;
    }
    Ok((flags.spec(max_runtime_secs)?, name, &args[i..]))
}

/// A place in the line, waiting until gpu-switch tells it to prepare.
struct PlaceArguments {
    request: LeaseRequest,
    cancel: CancelFile,
    argv: Vec<OsString>,
}

fn parse_place(args: &[OsString]) -> Result<PlaceArguments, String> {
    let mut flags = SpecFlags::default();
    let (
        mut label,
        mut max_runtime_secs,
        mut grace,
        mut cancel,
        mut prepare_lead_secs,
        mut host_memory_bytes,
        mut continue_job,
    ) = (None, None, None, None, None, None, None);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].to_string_lossy();
        let mut value = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .map(|v| v.to_string_lossy().into_owned())
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_ref() {
            cli::END => {
                i += 1;
                break;
            }
            cli::MAX_RUNTIME => max_runtime_secs = Some(seconds(&value()?)?),
            cli::LABEL => label = Some(value()?),
            cli::CANCEL_FILE => cancel = Some(PathBuf::from(value()?)),
            cli::SHUTDOWN_GRACE => {
                let v = value()?;
                let g = v
                    .parse::<f64>()
                    .map_err(|_| format!("shutdown grace must be 0..120 seconds: {v:?}"))?;
                gpu_arbiter::protocol::validate_shutdown_grace(Some(g))?;
                grace = Some(g);
            }
            cli::PREPARE_LEAD => {
                let v = value()?;
                prepare_lead_secs = Some(
                    v.parse::<f64>()
                        .ok()
                        .filter(|s| s.is_finite() && *s >= 0.0)
                        .ok_or_else(|| {
                            format!(
                                "--prepare-lead-secs needs a non-negative finite number of seconds: {v:?}"
                            )
                        })?,
                );
            }
            cli::HOST_MEMORY => {
                let v = value()?;
                host_memory_bytes = Some(parse_vram(&v).ok_or_else(|| {
                    format!("not a host memory size: {v:?} (e.g. 2G, 512M, 1.5GiB)")
                })?);
            }
            cli::CONTINUE_JOB => {
                let v = value()?;
                continue_job = Some(gpu_arbiter::protocol::parse_job_id_or_handle(&v)?);
            }
            flag if flags.take(flag, &mut value)? => {}
            s => return Err(format!("unknown option {s}")),
        }
        i += 1;
    }
    let argv = args[i..].to_vec();
    if argv.is_empty() {
        return Err("a command is required after --".into());
    }
    let spec = flags.spec(max_runtime_secs)?;
    let label = label.or_else(|| spec.identity.as_ref().map(|i| i.default_label()));
    Ok(PlaceArguments {
        request: LeaseRequest {
            category: spec.category,
            max_runtime_secs: spec.max_runtime_secs,
            expected_runtime_secs: spec.expected_runtime_secs,
            shutdown_grace_secs: grace,
            mode: spec.mode,
            vram: Some(spec.vram),
            label,
            priority: spec.priority,
            max_priority: spec.max_priority,
            group: None,
            requeued: false,
            cooperative: spec.cooperative,
            turn_secs: spec.turn_secs,
            resume: None,
            watchdog: spec.watchdog,
            share: spec.share,
            prepares: true,
            idle_only: spec.idle_only,
            idle_dwell_secs: spec.idle_dwell_secs,
            prepare_lead_secs,
            startup: None,
            host_memory_bytes,
            agent_id: spec.agent_id,
            identity: spec.identity,
            cluster: spec.cluster,
            mean_power_alert_watts: spec.mean_power_alert_watts,
            mean_usage_alert_percent: spec.mean_usage_alert_percent,
            continue_job,
            execution_target: spec.execution_target,
            notify_on_complete: spec.notify_on_complete,
            notify_message: spec.notify_message,
            work_id: spec.work_id,
            resume_cmd: Vec::new(),
            cwd: None,
            self_leased: false,
        },
        cancel: CancelFile::new(cancel),
        argv,
    })
}

/// Holds a place in the line in this small process; once told to prepare, executes ARGV in it, with the
/// place handed over in `GPU_QUEUE_PLACE`.
fn place(socket: &Path, args: &[OsString]) -> ExitCode {
    let arguments = match parse_place(args) {
        Ok(arguments) => arguments,
        Err(error) => {
            eprintln!("gpu-run: {error}");
            return usage();
        }
    };
    let cancel = &arguments.cancel;
    let check = || match cancel.requested() {
        true => Err("the cancel file appeared".to_owned()),
        false => Ok(()),
    };
    let told = Lease::place(socket, arguments.request, &check).and_then(|placed| {
        placed.told(&check, &mut |reason| eprintln!("gpu-run: place: {reason}"))
    });
    match told {
        Ok(mut told) => {
            if let Some(reason) = told.revoked() {
                eprintln!("gpu-run: place: {reason}");
                return ExitCode::from(front_end::PLACE_LOST);
            }
            let handover = serde_json::to_string(&told.handover()).expect("serializable");
            let error = front_end::execute(&arguments.argv, &[(PLACE_HANDOVER, &handover)]);
            eprintln!("gpu-run: {:?}: {error}", arguments.argv[0]);
            ExitCode::from(front_end::NOT_EXECUTED)
        }
        Err(error) => {
            eprintln!("gpu-run: place: {}", error.reason());
            ExitCode::from(front_end::place_exit(&error))
        }
    }
}

fn submit(socket: &Path, args: &[OsString]) -> Result<ExitCode, String> {
    let (spec, name, cmd) = parse_spec(args)?;
    if cmd.is_empty() {
        return Err("a command is required".into());
    }
    let reply = client::submit_named(socket, &spec, cmd, None, name.as_deref())?;
    if let Some(warning) = &reply.warning {
        eprintln!("gpu-run: warning: {warning}");
    }
    let job = reply.job.ok_or("reply without job")?;
    println!("{}", job.id);
    if let Some(m) = reply.message {
        eprintln!("{m}");
    }
    Ok(ExitCode::SUCCESS)
}

fn defer_cmd(socket: &Path, args: &[OsString]) -> Result<ExitCode, String> {
    let mut flags = SpecFlags::default();
    let mut name: Option<String> = None;
    let mut max_runtime_secs: Option<u64> = None;
    let mut checkpoint_path: Option<String> = None;
    let mut notify_thread: Option<String> = None;
    let mut self_leased = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].to_string_lossy();
        let mut value = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .map(|v| v.to_string_lossy().into_owned())
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_ref() {
            cli::END => {
                i += 1;
                break;
            }
            cli::TIMEOUT => max_runtime_secs = Some(seconds(&value()?)?),
            cli::NAME => name = Some(value()?),
            cli::CHECKPOINT => checkpoint_path = Some(value()?),
            cli::NOTIFY_THREAD => notify_thread = Some(value()?),
            cli::SELF_LEASED => self_leased = true,
            flag if flags.take(flag, &mut value)? => {}
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => break,
        }
        i += 1;
    }
    let cmd_os = &args[i..];
    if cmd_os.is_empty() {
        return Err("defer requires a command".into());
    }
    let spec = flags.spec(max_runtime_secs)?;
    let cwd = std::env::current_dir()
        .map(|d| d.display().to_string())
        .unwrap_or_default();
    let req = DeferWorkRequest {
        label: name,
        cmd: cmd_os
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect(),
        cwd,
        spec,
        checkpoint_path,
        resume_meta: None,
        notify_thread,
        self_leased,
    };
    let reply = checked(request(socket, &Request::DeferWork(req))?)?;
    let item = reply
        .claimed_work
        .ok_or("reply without deferred work item")?;
    println!("{}", item.work_id);
    if let Some(m) = reply.message {
        eprintln!("{m}");
    }
    Ok(ExitCode::SUCCESS)
}

fn pending_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    if let Some(first) = args.first().map(String::as_str) {
        if first == cli::CANCEL {
            let Some(work_id) = args.get(1) else {
                return Err("pending cancel requires WORK_ID".into());
            };
            if args.len() != 2 {
                return Err("usage: gpu-run pending cancel WORK_ID".into());
            }
            let reply = checked(request(
                socket,
                &Request::CancelPendingWork {
                    work_id: work_id.clone(),
                },
            )?)?;
            if let Some(m) = reply.message {
                println!("{m}");
            }
            return Ok(ExitCode::SUCCESS);
        }
    }
    let json = match args {
        [] => false,
        [f] if f == cli::JSON => true,
        _ => return Err("usage: gpu-run pending [--json] | gpu-run pending cancel WORK_ID".into()),
    };
    let reply = checked(request(socket, &Request::ListPendingWork)?)?;
    let items = reply.pending_work.unwrap_or_default();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&items).expect("serializable")
        );
        return Ok(ExitCode::SUCCESS);
    }
    if items.is_empty() {
        println!("no pending work saved on disk");
        return Ok(ExitCode::SUCCESS);
    }
    for item in &items {
        let label = item
            .label
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("-");
        let ckpt = item.checkpoint_path.as_deref().unwrap_or("-");
        let ready = item.ready_gpu.as_deref().unwrap_or("-");
        let launch_tag = if item.self_leased {
            "[self-leased] "
        } else if item.cmd.is_empty() {
            "[manual] "
        } else {
            ""
        };
        println!(
            "{}\t{}\t{}\tgpu={}\tlabel={}\tckpt={}\tcmd={launch_tag}{}",
            item.work_id,
            item.status.as_str(),
            item.origin.as_str(),
            ready,
            label,
            ckpt,
            command_line(&item.cmd, 80)
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn launch_claimed_work(
    socket: &Path,
    item: &PendingWorkView,
    dry_run: bool,
) -> Result<(), String> {
    if item.cmd.is_empty() {
        return Err(format!(
            "pending work {} has no command recorded (checkpoint: {:?}); resume it manually",
            item.work_id, item.checkpoint_path
        ));
    }
    let mut env_owned: Vec<(String, String)> = vec![("GPU_QUEUE_WORK_ID".into(), item.work_id.clone())];
    if let Some(ckpt) = &item.checkpoint_path {
        env_owned.push(("GPU_QUEUE_CHECKPOINT_PATH".into(), ckpt.clone()));
        env_owned.push(("GPU_QUEUE_RESUME_FILE".into(), ckpt.clone()));
    }
    if let Some(meta) = &item.resume_meta {
        env_owned.push((
            "GPU_QUEUE_RESUME_META".into(),
            serde_json::to_string(meta).expect("serializable"),
        ));
    }
    if dry_run {
        let mode = if item.self_leased { " [self-leased]" } else { "" };
        println!(
            "[dry-run] resume {}{mode} (cwd={}) ckpt={:?}: {}",
            item.work_id,
            item.cwd,
            item.checkpoint_path,
            item.cmd.join(" ")
        );
        return Ok(());
    }
    let claimed = checked(request(
        socket,
        &Request::ClaimPendingWork {
            work_id: item.work_id.clone(),
        },
    )?)?
    .claimed_work
    .ok_or("claim_pending_work reply missing item")?;
    let cwd_path = (!claimed.cwd.is_empty()).then(|| PathBuf::from(&claimed.cwd));
    if claimed.self_leased {
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};

        let log_dir = gpu_arbiter::runner::state_home().join("gpu-run");
        std::fs::create_dir_all(&log_dir)
            .map_err(|e| format!("create {}: {e}", log_dir.display()))?;
        let log_path = log_dir.join(format!("resume-{}.log", claimed.work_id));
        let log_out = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("open {}: {e}", log_path.display()))?;
        let log_err = log_out
            .try_clone()
            .map_err(|e| format!("clone {}: {e}", log_path.display()))?;
        let mut child_cmd = Command::new(&claimed.cmd[0]);
        child_cmd
            .args(&claimed.cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err))
            .env("GPU_SWITCH_SOCKET", socket)
            .env("GPU_QUEUE_SOCKET", socket);
        for (k, v) in &env_owned {
            child_cmd.env(k, v);
        }
        if let Some(dir) = cwd_path.as_deref() {
            child_cmd.current_dir(dir);
        }
        child_cmd.process_group(0);
        let child = child_cmd.spawn().map_err(|e| {
            format!(
                "spawn self-leased work {} ({}): {e}",
                claimed.work_id, claimed.cmd[0]
            )
        })?;
        println!(
            "resumed {} (self-leased) -> pid {} (log: {})",
            claimed.work_id,
            child.id(),
            log_path.display()
        );
        return Ok(());
    }
    let mut spec = claimed.spec.clone();
    spec.work_id = Some(claimed.work_id.clone());
    let cmd_os: Vec<OsString> = claimed.cmd.iter().map(OsString::from).collect();
    let env_refs: Vec<(&str, &str)> = env_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let reply = client::submit_named_with_env(
        socket,
        &spec,
        &cmd_os,
        cwd_path.as_deref(),
        claimed.label.as_deref(),
        &env_refs,
    )?;
    let job = reply.job.ok_or("submit reply without job")?;
    println!("resumed {} -> job {} ({})", claimed.work_id, job.id, job.handle);
    Ok(())
}

fn resume_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let mut all = false;
    let mut watch = false;
    let mut dry_run = false;
    let mut ids: Vec<String> = Vec::new();
    for a in args {
        match a.as_str() {
            cli::ALL => all = true,
            cli::WATCH => watch = true,
            cli::DRY_RUN => dry_run = true,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => ids.push(a.clone()),
        }
    }
    if watch {
        use std::io::{BufRead, BufReader};
        use std::os::unix::net::UnixStream;
        loop {
            let mut stream = match UnixStream::connect(socket) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("gpu-run resume --watch: waiting for gpu-switch ({e})");
                    std::thread::sleep(Duration::from_secs(1));
                    continue;
                }
            };
            let mut line = serde_json::to_vec(&Request::WatchPendingWork).expect("serializable");
            line.push(b'\n');
            if stream.write_all(&line).is_err() {
                std::thread::sleep(Duration::from_millis(500));
                continue;
            }
            let mut reader = BufReader::new(stream);
            let mut buf = String::new();
            while reader.read_line(&mut buf).unwrap_or(0) > 0 {
                if let Ok(reply) = serde_json::from_str::<gpu_arbiter::protocol::Reply>(&buf) {
                    if let Some(items) = reply.pending_work {
                        for item in items {
                            if item.cmd.is_empty() {
                                eprintln!(
                                    "gpu-run resume --watch: skipping {} (manual resume required; checkpoint={:?})",
                                    item.work_id, item.checkpoint_path
                                );
                                continue;
                            }
                            if let Err(e) = launch_claimed_work(socket, &item, dry_run) {
                                eprintln!("gpu-run resume --watch: {}: {e}", item.work_id);
                            }
                        }
                    }
                    if let Some(item) = reply.claimed_work {
                        if item.cmd.is_empty() {
                            eprintln!(
                                "gpu-run resume --watch: skipping {} (manual resume required; checkpoint={:?})",
                                item.work_id, item.checkpoint_path
                            );
                        } else if let Err(e) = launch_claimed_work(socket, &item, dry_run) {
                            eprintln!("gpu-run resume --watch: {}: {e}", item.work_id);
                        }
                    }
                }
                buf.clear();
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    let items = checked(request(socket, &Request::ListPendingWork)?)?
        .pending_work
        .unwrap_or_default();
    let targets: Vec<PendingWorkView> = if all {
        items
            .into_iter()
            .filter(|i| i.status != gpu_arbiter::protocol::PendingWorkStatus::Running)
            .collect()
    } else if !ids.is_empty() {
        let mut out = Vec::new();
        for wid in &ids {
            let found = items
                .iter()
                .find(|i| &i.work_id == wid)
                .cloned()
                .ok_or_else(|| format!("unknown pending work {wid:?}"))?;
            out.push(found);
        }
        out
    } else {
        return Err("usage: gpu-run resume (WORK_ID... | --all | --watch) [--dry-run]".into());
    };
    if targets.is_empty() {
        println!("no saved pending work to resume");
        return Ok(ExitCode::SUCCESS);
    }
    let mut any_err = false;
    for item in &targets {
        if all && item.cmd.is_empty() {
            println!(
                "skipping {} (manual resume required; label={}, checkpoint={:?})",
                item.work_id,
                item.label.as_deref().unwrap_or("-"),
                item.checkpoint_path
            );
            continue;
        }
        if let Err(e) = launch_claimed_work(socket, item, dry_run) {
            eprintln!("gpu-run resume: {}: {e}", item.work_id);
            any_err = true;
        }
    }
    Ok(if any_err {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn notify_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let mut ids: Vec<u64> = Vec::new();
    let mut cluster: Option<String> = None;
    let mut thread_id: Option<String> = None;
    let mut message: Option<String> = None;
    let mut fail_fast = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a {
            cli::CLUSTER => cluster = Some(val()?),
            cli::NOTIFY_THREAD => thread_id = Some(val()?),
            cli::NOTIFY_MESSAGE | "--message" => message = Some(val()?),
            cli::FAIL_FAST => fail_fast = true,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            raw => {
                for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let id = gpu_arbiter::protocol::parse_job_id_or_handle(tok)?;
                    ids.push(id);
                }
            }
        }
        i += 1;
    }
    if thread_id.is_none() {
        thread_id = agent_detect::detect_client_agent_id()
            .filter(|id| id.starts_with(agent_detect::T3_PREFIX));
    }
    let reply = checked(request(
        socket,
        &Request::WatchNotify {
            ids,
            cluster,
            thread_id,
            message,
            fail_fast,
        },
    )?)?;
    if let Some(m) = reply.message {
        println!("{m}");
    }
    Ok(ExitCode::SUCCESS)
}

enum IdleNotifyCommand {
    Add { req: Request, json: bool },
    List { req: Request, json: bool },
    Remove { req: Request },
}

fn parse_idle_notify_args(
    args: &[String],
    detected_thread: Option<String>,
) -> Result<IdleNotifyCommand, String> {
    let Some((action, rest)) = args.split_first() else {
        return Err("usage: gpu-run idle-notify (add|list|remove) [OPTIONS]".into());
    };
    match action.as_str() {
        cli::IDLE_NOTIFY_ADD => {
            let mut thread_id: Option<String> = None;
            let mut providers: Vec<String> = Vec::new();
            let mut gpu_classes: Vec<String> = Vec::new();
            let mut min_vram_bytes: Option<u64> = None;
            let mut min_idle_secs: Option<u64> = None;
            let mut cooldown_secs: Option<u64> = None;
            let mut message: Option<String> = None;
            let mut json = false;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                let mut val = || -> Result<String, String> {
                    i += 1;
                    rest.get(i)
                        .cloned()
                        .ok_or_else(|| format!("{a} needs a value"))
                };
                match a {
                    cli::NOTIFY_THREAD => thread_id = Some(val()?),
                    cli::PROVIDER => {
                        let raw = val()?;
                        let mut added = 0usize;
                        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            providers.push(tok.to_ascii_lowercase());
                            added += 1;
                        }
                        if added == 0 {
                            return Err("--provider needs at least one provider name (e.g. colab,vast)".into());
                        }
                    }
                    cli::GPU_CLASS => {
                        let raw = val()?;
                        let mut added = 0usize;
                        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            let norm = normalize_gpu_class(tok);
                            if norm.is_empty() {
                                return Err(format!("invalid --gpu-class entry {tok:?}"));
                            }
                            gpu_classes.push(norm);
                            added += 1;
                        }
                        if added == 0 {
                            return Err("--gpu-class needs at least one GPU class (e.g. rtx_pro_6000,b200)".into());
                        }
                    }
                    cli::MIN_VRAM => {
                        let v = val()?;
                        min_vram_bytes = Some(parse_vram(&v).ok_or_else(|| {
                            format!("not a VRAM size for --min-vram: {v:?} (e.g. 24G, 48GiB)")
                        })?);
                    }
                    cli::MIN_IDLE => {
                        let v = val()?;
                        min_idle_secs = Some(seconds(&v)?);
                    }
                    cli::COOLDOWN => {
                        let v = val()?;
                        cooldown_secs = Some(seconds(&v)?);
                    }
                    cli::MESSAGE | cli::NOTIFY_MESSAGE => message = Some(val()?),
                    cli::JSON => json = true,
                    other => return Err(format!("unknown option {other}")),
                }
                i += 1;
            }
            let thread_id = thread_id
                .or_else(|| {
                    detected_thread.filter(|id| id.starts_with(agent_detect::T3_PREFIX))
                })
                .ok_or_else(|| {
                    "no T3 thread ID found; pass --thread T3-<uuid> or run from a T3 thread"
                        .to_string()
                })?;
            Ok(IdleNotifyCommand::Add {
                req: Request::IdleNotifyAdd {
                    thread_id,
                    providers,
                    gpu_classes,
                    min_vram_bytes,
                    min_idle_secs,
                    cooldown_secs,
                    message,
                },
                json,
            })
        }
        cli::IDLE_NOTIFY_LIST => {
            let mut thread_id: Option<String> = None;
            let mut json = false;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                match a {
                    cli::NOTIFY_THREAD => {
                        i += 1;
                        thread_id = Some(
                            rest.get(i)
                                .cloned()
                                .ok_or("--thread needs a T3 thread ID")?,
                        );
                    }
                    cli::JSON => json = true,
                    other => return Err(format!("unknown option {other}")),
                }
                i += 1;
            }
            Ok(IdleNotifyCommand::List {
                req: Request::IdleNotifyList { thread_id },
                json,
            })
        }
        cli::IDLE_NOTIFY_REMOVE => {
            let mut sub_id: Option<u64> = None;
            let mut thread_id: Option<String> = None;
            let mut all = false;
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                match a {
                    cli::NOTIFY_THREAD => {
                        i += 1;
                        thread_id = Some(
                            rest.get(i)
                                .cloned()
                                .ok_or("--thread needs a T3 thread ID")?,
                        );
                    }
                    cli::ALL => all = true,
                    s if s.starts_with("--") => return Err(format!("unknown option {s}")),
                    pos => {
                        if sub_id.is_some() {
                            return Err(format!("unexpected extra argument {pos:?}"));
                        }
                        let id = pos
                            .strip_prefix('#')
                            .unwrap_or(pos)
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                format!("invalid subscription ID {pos:?}; expected a positive integer")
                            })?;
                        sub_id = Some(id);
                    }
                }
                i += 1;
            }
            let mode_count =
                usize::from(sub_id.is_some()) + usize::from(thread_id.is_some()) + usize::from(all);
            if mode_count == 0 {
                return Err(
                    "usage: gpu-run idle-notify remove (<SUB_ID> | --thread T3-UUID | --all)".into(),
                );
            }
            if mode_count > 1 {
                return Err("specify only one of <SUB_ID>, --thread T3-UUID, or --all".into());
            }
            Ok(IdleNotifyCommand::Remove {
                req: Request::IdleNotifyRemove {
                    sub_id,
                    thread_id,
                    all,
                },
            })
        }
        other => Err(format!(
            "unknown idle-notify subcommand {other:?}; expected add, list, or remove"
        )),
    }
}

fn print_idle_notify_table(subs: &[IdleNotifySubView]) {
    if subs.is_empty() {
        println!("no idle-notify subscriptions");
        return;
    }
    let headers = [
        "ID",
        "THREAD",
        "PROVIDERS",
        "CLASSES",
        "MIN_VRAM",
        "MIN_IDLE",
        "COOLDOWN",
        "LAST_NOTIFIED",
        "MESSAGE",
    ];
    let rows: Vec<[String; 9]> = subs
        .iter()
        .map(|sub| {
            let providers = if sub.providers.is_empty() {
                "any".to_string()
            } else {
                sub.providers.join(",")
            };
            let classes = if sub.gpu_classes.is_empty() {
                "any".to_string()
            } else {
                sub.gpu_classes.join(",")
            };
            let min_vram = sub
                .min_vram_bytes
                .and_then(size)
                .unwrap_or_else(|| "any".to_string());
            let min_idle = format!("{}s", sub.min_idle_secs);
            let cooldown = format!("{}s", sub.cooldown_secs);
            let last = sub
                .last_notified_at
                .and_then(queued_time)
                .unwrap_or_else(|| "-".to_string());
            let msg = sub.message.as_deref().unwrap_or("-").to_string();
            [
                sub.sub_id.to_string(),
                format!("{}{}", agent_detect::T3_PREFIX, sub.thread_id),
                providers,
                classes,
                min_vram,
                min_idle,
                cooldown,
                last,
                msg,
            ]
        })
        .collect();
    let mut widths: [usize; 9] = std::array::from_fn(|i| headers[i].len());
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }
    let fmt_row = |cells: &[&str; 9]| -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for (i, cell) in cells.iter().enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            if i + 1 == cells.len() {
                out.push_str(cell);
            } else {
                let _ = write!(out, "{cell:<width$}", width = widths[i]);
            }
        }
        out
    };
    println!("{}", fmt_row(&headers));
    for row in &rows {
        let refs: [&str; 9] = std::array::from_fn(|i| row[i].as_str());
        println!("{}", fmt_row(&refs));
    }
}

fn idle_notify_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    match parse_idle_notify_args(args, agent_detect::detect_client_agent_id())? {
        IdleNotifyCommand::Add { req, json } => {
            let reply = checked(request(socket, &req)?)?;
            if json {
                let sub = reply
                    .idle_notify_sub
                    .ok_or("idle_notify_add reply missing idle_notify_sub")?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&sub).expect("serializable")
                );
            } else if let Some(m) = reply.message {
                println!("{m}");
            }
            Ok(ExitCode::SUCCESS)
        }
        IdleNotifyCommand::List { req, json } => {
            let reply = checked(request(socket, &req)?)?;
            let subs = reply.idle_notify_subs.unwrap_or_default();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&subs).expect("serializable")
                );
            } else {
                print_idle_notify_table(&subs);
            }
            Ok(ExitCode::SUCCESS)
        }
        IdleNotifyCommand::Remove { req } => simple(socket, req),
    }
}

fn prepare_restart_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let mut grace_secs: Option<f64> = None;
    let mut reason: Option<String> = None;
    let mut checkpoint_dir: Option<String> = None;
    let mut notify_thread: Option<String> = None;
    let mut notify_t3 = false;
    let mut wait_ready = false;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a {
            cli::GRACE => {
                let raw = val()?;
                grace_secs = Some(
                    raw.parse::<f64>()
                        .map_err(|_| format!("--grace needs seconds, not {raw:?}"))?,
                );
            }
            cli::REASON => reason = Some(val()?),
            cli::CHECKPOINT_DIR => checkpoint_dir = Some(val()?),
            cli::NOTIFY_THREAD => {
                notify_thread = Some(val()?);
                notify_t3 = true;
            }
            cli::NOTIFY_T3 => notify_t3 = true,
            cli::WAIT_FLAG => wait_ready = true,
            cli::JSON => json = true,
            s => return Err(format!("unknown option {s}")),
        }
        i += 1;
    }
    if notify_t3 && notify_thread.is_none() {
        notify_thread = agent_detect::detect_client_agent_id()
            .filter(|id| id.starts_with(agent_detect::T3_PREFIX));
    }
    let reply = checked(request(
        socket,
        &Request::PrepareRestart {
            grace_secs,
            reason,
            checkpoint_dir,
            notify_thread,
        },
    )?)?;
    let mut drain = reply
        .restart_drain
        .ok_or("prepare_restart reply missing restart_drain")?;
    if wait_ready && !drain.ready {
        eprintln!(
            "gpu-run: draining {} active job(s) [{}] for host restart (saved {} queued)...",
            drain.active_jobs_remaining,
            drain.pending_handles.join(", "),
            drain.saved_queued_jobs
        );
        let mut last_seen = (drain.active_jobs_remaining, drain.checkpointed_jobs);
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let st = get_status(socket)?;
            let Some(cur) = st.restart_drain else {
                return Err("restart drain was cancelled while waiting".into());
            };
            drain = cur;
            let now_seen = (drain.active_jobs_remaining, drain.checkpointed_jobs);
            if now_seen != last_seen && !drain.ready {
                eprintln!(
                    "gpu-run: draining... {} active remaining [{}], {} checkpointed",
                    drain.active_jobs_remaining,
                    drain.pending_handles.join(", "),
                    drain.checkpointed_jobs
                );
                last_seen = now_seen;
            }
            if drain.ready {
                break;
            }
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&drain).expect("serializable")
        );
    } else if drain.ready {
        println!(
            "READY FOR RESTART: {} checkpointed [{}], {} queued job(s) saved to disk",
            drain.checkpointed_jobs,
            drain.checkpointed_work_ids.join(", "),
            drain.saved_queued_jobs
        );
    } else {
        println!(
            "DRAINING: {} active job(s) remaining [{}], {} checkpointed, {} queued saved",
            drain.active_jobs_remaining,
            drain.pending_handles.join(", "),
            drain.checkpointed_jobs,
            drain.saved_queued_jobs
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn filter_status_by_agent(s: &mut Status, agent_id: &str) {
    let ids: std::collections::HashSet<String> = s
        .jobs
        .iter()
        .filter(|j| j.agent_id.as_deref() == Some(agent_id))
        .map(|j| j.id.to_string())
        .collect();
    s.jobs.retain(|j| j.agent_id.as_deref() == Some(agent_id));
    s.other_jobs.clear();
    s.line.retain(|e| {
        e.kind == gpu_arbiter::protocol::LineKind::Own
            && e.job.as_deref().is_some_and(|id| ids.contains(id))
    });
    let mut own = gpu_arbiter::protocol::Counts::default();
    for j in &s.jobs {
        match j.state {
            JobState::Running | JobState::Stopping => own.running += 1,
            JobState::Queued if j.behind_ninfer => own.waiting += 1,
            JobState::Queued => own.queued += 1,
            _ => {}
        }
    }
    s.own = own;
}

fn status(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let json = args.iter().any(|a| a == cli::JSON);
    let show_command = args.iter().any(|a| a == cli::COMMAND);
    let live = args.iter().any(|a| a == cli::LIVE);
    if let Some((first, second)) = cli::status_exclusive(args) {
        return Err(format!(
            "status takes {first} or {second}, not both: --live shows text, not a single job or JSON"
        ));
    }
    let pos: Vec<&String> = args
        .iter()
        .filter(|a| *a != cli::JSON && *a != cli::COMMAND && *a != cli::LIVE)
        .collect();
    let (id, agent_filter) = match pos.as_slice() {
        [] => (None, None),
        [arg] if arg.starts_with(agent_detect::T3_PREFIX) => {
            agent_detect::validate_agent_id(arg)?;
            (None, Some((*arg).clone()))
        }
        [id] => (
            Some(
                id.parse::<u64>()
                    .map_err(|_| "status takes your own job id or a T3-<uuid> agent id")?,
            ),
            None,
        ),
        _ => return Ok(usage()),
    };
    if live {
        return live_status(socket, show_command, agent_filter);
    }
    if let Some(id) = id {
        let s = get_status(socket)?;
        let j = match s.jobs.iter().find(|j| j.id == id).cloned() {
            Some(job) => job,
            None => find_job(socket, id)?,
        };
        if json {
            println!("{}", serde_json::to_string_pretty(&j).expect("serializable"));
        } else {
            let ctx = GpuDisplayContext::from_status(&s, s.local_machine_alias.as_deref());
            print_job(&j, &ctx, show_command);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let mut s = get_status(socket)?;
    if let Some(agent) = agent_filter.as_deref() {
        filter_status_by_agent(&mut s, agent);
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&s).expect("serializable")
        );
        return Ok(ExitCode::SUCCESS);
    }
    for line in status_view::snapshot(&s, show_command) {
        println!("{line}");
    }
    Ok(ExitCode::SUCCESS)
}

fn gpus_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    if let Some((first, rest)) = args.split_first() {
        if first == cli::RECORD_HISTORICAL {
            return gpus_record_historical(socket, rest);
        }
    }
    let json = match args {
        [] => false,
        [flag] if flag == cli::JSON => true,
        _ => {
            return Err(
                "usage: gpu-run gpus [--json] | gpu-run gpus record-historical (--json-file PATH | --json JSON) [--overwrite]"
                    .into(),
            )
        }
    };
    let s = get_status(socket)?;
    let rentals = s.rentals.clone().unwrap_or_else(|| {
        let alias = s.local_machine_alias.as_deref().unwrap_or("local");
        let local = rentals_view::local_gpu_from_status(&s, alias);
        RentalsSnapshot {
            generated_at: now_unix(),
            local_gpus: vec![local],
            active_rentals: Vec::new(),
            past_rentals: Vec::new(),
            summary: RentalsSummary {
                active_local_gpus: 1,
                active_total_gpus: 1,
                ..Default::default()
            },
        }
    });
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rentals).expect("serializable")
        );
    } else {
        for line in rentals_view::render_cli(&rentals) {
            println!("{line}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn gpus_record_historical(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    const USAGE_MSG: &str =
        "usage: gpu-run gpus record-historical (--json-file PATH | --json JSON) [--overwrite]";
    let mut json_file: Option<String> = None;
    let mut inline_json: Option<String> = None;
    let mut overwrite = false;
    let mut words = args.iter();
    while let Some(word) = words.next() {
        if word == cli::JSON_FILE {
            let path = words
                .next()
                .ok_or_else(|| format!("--json-file requires a path; {USAGE_MSG}"))?;
            if json_file.is_some() {
                return Err("--json-file specified more than once".into());
            }
            json_file = Some(path.clone());
        } else if let Some(path) = word.strip_prefix("--json-file=") {
            if json_file.is_some() {
                return Err("--json-file specified more than once".into());
            }
            json_file = Some(path.to_string());
        } else if word == cli::JSON {
            let payload = words
                .next()
                .ok_or_else(|| format!("--json requires a JSON payload; {USAGE_MSG}"))?;
            if inline_json.is_some() {
                return Err("--json specified more than once".into());
            }
            inline_json = Some(payload.clone());
        } else if let Some(payload) = word.strip_prefix("--json=") {
            if inline_json.is_some() {
                return Err("--json specified more than once".into());
            }
            inline_json = Some(payload.to_string());
        } else if word == cli::OVERWRITE {
            overwrite = true;
        } else {
            return Err(format!("unexpected argument {word:?}; {USAGE_MSG}"));
        }
    }

    let raw = match (json_file, inline_json) {
        (Some(_), Some(_)) => {
            return Err("pass either --json-file or --json, not both".into());
        }
        (None, None) => return Err(USAGE_MSG.into()),
        (Some(path), None) => {
            if path == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| format!("reading historical rental JSON from stdin: {e}"))?;
                buf
            } else {
                std::fs::read_to_string(&path)
                    .map_err(|e| format!("reading {path}: {e}"))?
            }
        }
        (None, Some(payload)) => payload,
    };

    let value: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parsing historical rental JSON: {e}"))?;
    let records: Vec<RentalRecord> = match value {
        serde_json::Value::Array(_) => serde_json::from_value(value)
            .map_err(|e| format!("decoding historical rental array: {e}"))?,
        serde_json::Value::Object(_) => vec![serde_json::from_value(value)
            .map_err(|e| format!("decoding historical rental record: {e}"))?],
        _ => {
            return Err(
                "historical rental JSON must be a RentalRecord object or an array of objects"
                    .into(),
            )
        }
    };
    if records.is_empty() {
        return Err("historical rental JSON array is empty".into());
    }

    let total = records.len();
    for (idx, rec) in records.into_iter().enumerate() {
        let reply = checked(
            request(
                socket,
                &Request::RecordHistoricalRental {
                    record: Box::new(rec),
                    overwrite,
                },
            )
            .map_err(|e| {
                if total > 1 {
                    format!("record #{}: {e}", idx + 1)
                } else {
                    e
                }
            })?,
        )
        .map_err(|e| {
            if total > 1 {
                format!("record #{}: {e}", idx + 1)
            } else {
                e
            }
        })?;
        if let Some(msg) = reply.message {
            println!("{msg}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn disks_cmd(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    if let Some((first, rest)) = args.split_first() {
        if first == cli::RECORD_HISTORICAL {
            return disks_record_historical(socket, rest);
        }
    }
    let json = match args {
        [] => false,
        [flag] if flag == cli::JSON => true,
        _ => {
            return Err(
                "usage: gpu-run disks [--json] | gpu-run disks record-historical (--json-file PATH | --json JSON) [--overwrite]"
                    .into(),
            )
        }
    };
    let s = get_status(socket)?;
    let disks = s.disks.clone().unwrap_or_else(|| DisksSnapshot {
        generated_at: now_unix(),
        ..Default::default()
    });
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&disks).expect("serializable")
        );
    } else {
        for line in disks_view::render_cli(&disks) {
            println!("{line}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn disks_record_historical(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    const USAGE_MSG: &str =
        "usage: gpu-run disks record-historical (--json-file PATH | --json JSON) [--overwrite]";
    let mut json_file: Option<String> = None;
    let mut inline_json: Option<String> = None;
    let mut overwrite = false;
    let mut words = args.iter();
    while let Some(word) = words.next() {
        if word == cli::JSON_FILE {
            let path = words
                .next()
                .ok_or_else(|| format!("--json-file requires a path; {USAGE_MSG}"))?;
            if json_file.is_some() {
                return Err("--json-file specified more than once".into());
            }
            json_file = Some(path.clone());
        } else if let Some(path) = word.strip_prefix("--json-file=") {
            if json_file.is_some() {
                return Err("--json-file specified more than once".into());
            }
            json_file = Some(path.to_string());
        } else if word == cli::JSON {
            let payload = words
                .next()
                .ok_or_else(|| format!("--json requires a JSON payload; {USAGE_MSG}"))?;
            if inline_json.is_some() {
                return Err("--json specified more than once".into());
            }
            inline_json = Some(payload.clone());
        } else if let Some(payload) = word.strip_prefix("--json=") {
            if inline_json.is_some() {
                return Err("--json specified more than once".into());
            }
            inline_json = Some(payload.to_string());
        } else if word == cli::OVERWRITE {
            overwrite = true;
        } else {
            return Err(format!("unexpected argument {word:?}; {USAGE_MSG}"));
        }
    }

    let raw = match (json_file, inline_json) {
        (Some(_), Some(_)) => {
            return Err("pass either --json-file or --json, not both".into());
        }
        (None, None) => return Err(USAGE_MSG.into()),
        (Some(path), None) => {
            if path == "-" {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| format!("reading historical disk JSON from stdin: {e}"))?;
                buf
            } else {
                std::fs::read_to_string(&path)
                    .map_err(|e| format!("reading {path}: {e}"))?
            }
        }
        (None, Some(payload)) => payload,
    };

    let value: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parsing historical disk JSON: {e}"))?;
    let records: Vec<DiskRecord> = match value {
        serde_json::Value::Array(_) => serde_json::from_value(value)
            .map_err(|e| format!("decoding historical disk array: {e}"))?,
        serde_json::Value::Object(_) => vec![serde_json::from_value(value)
            .map_err(|e| format!("decoding historical disk record: {e}"))?],
        _ => {
            return Err(
                "historical disk JSON must be a DiskRecord object or an array of objects".into(),
            )
        }
    };
    if records.is_empty() {
        return Err("historical disk JSON array is empty".into());
    }

    let total = records.len();
    for (idx, rec) in records.into_iter().enumerate() {
        let reply = checked(
            request(
                socket,
                &Request::RecordHistoricalDisk {
                    record: Box::new(rec),
                    overwrite,
                },
            )
            .map_err(|e| {
                if total > 1 {
                    format!("record #{}: {e}", idx + 1)
                } else {
                    e
                }
            })?,
        )
        .map_err(|e| {
            if total > 1 {
                format!("record #{}: {e}", idx + 1)
            } else {
                e
            }
        })?;
        if let Some(msg) = reply.message {
            println!("{msg}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// `history [--limit N] [--json]`: the viewer's finished jobs from the history on disk, the last finished first.
fn history(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let (mut limit, mut json) = (None, false);
    let mut words = args.iter();
    while let Some(word) = words.next() {
        match word.as_str() {
            cli::JSON => json = true,
            cli::LIMIT => {
                limit = Some(
                    words
                        .next()
                        .and_then(|n| n.parse::<usize>().ok())
                        .ok_or("--limit takes a number of jobs")?,
                )
            }
            _ => return Err(format!("history takes --limit N and --json, not {word:?}")),
        }
    }
    let reply = client::request(socket, &Request::History { id: None, limit })?;
    let jobs = match (reply.ok, reply.history) {
        (true, Some(jobs)) => jobs,
        _ => return Err(reply.error.unwrap_or_else(|| "gpu-switch keeps no history; upgrade it".into())),
    };
    let lines = match json {
        true => jobs.iter().map(|job| serde_json::to_string(job).expect("serializable")).collect(),
        false => status_view::history(&jobs, false),
    };
    for line in lines {
        println!("{line}");
    }
    Ok(ExitCode::SUCCESS)
}

/// How long the live view waits for each status before showing the daemon as unreachable.
const LIVE_STATUS_TIMEOUT: Duration = Duration::from_secs(5);

/// The queue and the card streamed over one persistent connection to gpu-switch, until the viewer quits.
/// Also spawns a lightweight companion thread polling the local `doggy-compile` + `cute-remote-broker`
/// services every 1000 ms so the Compile Queue tab stays live (0% CPU when `status --live` is closed).
fn live_status(
    socket: &Path,
    show_command: bool,
    agent_filter: Option<String>,
) -> Result<ExitCode, String> {
    let socket = socket.to_path_buf();
    let refresh = Duration::from_millis(100);
    live::stream(refresh, show_command, move |sink| {
        if let Ok(compile_sink) = sink.try_clone() {
            let _ = std::thread::Builder::new()
                .name("live-compile-tab".into())
                .spawn(move || {
                    let Ok(fetcher) = gpu_arbiter::compile_tab::CompileTabClient::new() else {
                        return;
                    };
                    loop {
                        let tab = fetcher.fetch().map(Box::new);
                        if !compile_sink.send(live::LiveUpdate::LocalTab(tab)) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(1000));
                    }
                });
        }
        client::watch_status(&socket, LIVE_STATUS_TIMEOUT, refresh, |frame| {
            let msg = match frame {
                Ok(mut s) => {
                    if let Some(agent) = agent_filter.as_deref() {
                        filter_status_by_agent(&mut s, agent);
                    }
                    live::LiveUpdate::Status(Box::new(s))
                }
                Err(error) => live::LiveUpdate::Error(format!("gpu-switch unreachable: {error}")),
            };
            sink.send(msg)
        });
    })?;
    Ok(ExitCode::SUCCESS)
}

/// A detail the daemon gave no data for, in the one-job view.
fn dash(value: Option<String>) -> String {
    value.unwrap_or_else(|| "-".into())
}

fn print_job(j: &OwnJob, ctx: &GpuDisplayContext, show_command: bool) {
    println!(
        "expected GPU runtime: {}",
        dash(duration(j.expected_runtime_secs.map(|n| n as f64)))
    );
    if let Some(p) = &j.preparation {
        if let Some(prep) = gpu_arbiter::status_view::prep_seconds(j) {
            let status = if p.ready_at.is_some() {
                "done"
            } else if p.parked {
                "parked"
            } else if p.stalled {
                "stalled"
            } else {
                "in progress"
            };
            match &j.prepared_machine {
                Some(machine) => {
                    println!("pre-GPU preparation: {prep:.3}s ({status}, machine: {machine})")
                }
                None => println!("pre-GPU preparation: {prep:.3}s ({status})"),
            }
        }
    }
    if let Some(t) = &j.timing {
        if t.contended_seconds > 0.0 {
            println!("GPU preparation: {:.3}s, GPU grant time: {:.3}s, without VRAM: {:.3}s, without utilisation: {:.3}s, contended wait: {:.3}s",
                t.preparation_seconds, t.gpu_seconds, t.no_vram_seconds, t.no_utilisation_seconds, t.contended_seconds);
        } else {
            println!("GPU preparation: {:.3}s, GPU grant time: {:.3}s, without VRAM: {:.3}s, without utilisation: {:.3}s",
                t.preparation_seconds, t.gpu_seconds, t.no_vram_seconds, t.no_utilisation_seconds);
        }
    }
    if let Some(telemetry) = &j.telemetry {
        println!("{}", telemetry.line());
    }
    println!("job {} ({}): {}", j.id, j.handle, display_state(j));
    if let Some(p) = j.position {
        println!("line position: {p}");
    }
    if j.behind_ninfer {
        println!("behind NInfer: NOT running until 'gpu-run switch-gpu'");
    }
    println!(
        "mode: {}, VRAM: {}, RAM: {}, priority: {}, category: {}, cooperative: {}{}{}",
        j.mode.as_str(),
        dash(size(j.vram)),
        dash(ram_cell(j)),
        format_priority(j.priority, j.max_priority, j.idle_only),
        j.category.as_str(),
        j.cooperative,
        j.turn_secs.map(|turn| format!(", turn: {turn} s")).unwrap_or_default(),
        if j.idle_only {
            j.idle_dwell_secs
                .map(|dwell| format!(", idle-only (dwell {dwell} s)"))
                .unwrap_or_else(|| ", idle-only".into())
        } else {
            String::new()
        }
    );
    for line in ctx.job_device_detail_lines(j) {
        println!("{line}");
    }
    if let Some(t) = &j.execution_target {
        let mut parts = Vec::new();
        if let Some(r) = &t.runner {
            parts.push(format!("runner={r}"));
        }
        parts.push(format!("opsec={}", t.effective_opsec()));
        parts.push(format!("local={}", t.allow_local));
        parts.push(format!("external={}", t.allow_external));
        if t.allow_external {
            parts.push(format!("prefer_external={}", t.effective_prefer_external()));
        }
        if !t.allowed_gpu_classes.is_empty() {
            parts.push(format!("gpu_classes=[{}]", t.allowed_gpu_classes.join(",")));
        }
        if !t.allowed_compute_caps.is_empty() {
            let caps: Vec<String> = t
                .allowed_compute_caps
                .iter()
                .map(|cc| format!("{}.{}", cc[0], cc[1]))
                .collect();
            parts.push(format!("compute_caps=[{}]", caps.join(",")));
        }
        if let Some(cc) = t.exact_compute_cap {
            parts.push(format!("exact_cc={}.{}", cc[0], cc[1]));
        } else if let Some(cc) = t.min_compute_cap {
            parts.push(format!("min_cc={}.{}", cc[0], cc[1]));
        }
        if let Some(v) = t.min_vram_bytes {
            parts.push(format!("min_vram={}", dash(size(v))));
        }
        if let Some(sm) = t.min_sm_count {
            parts.push(format!("min_sm={sm}"));
        }
        if let Some(sm) = t.max_sm_count {
            parts.push(format!("max_sm={sm}"));
        }
        if let Some(bw) = t.min_pcie_bw_gbps {
            parts.push(format!("min_pcie_bw={bw:.1}GB/s"));
        }
        if let Some(id) = &t.gpu_id {
            parts.push(format!("gpu_id={id}"));
        }
        println!("execution target: {}", parts.join(", "));
    }
    if let Some(agent) = &j.agent_id {
        let resolved = match (j.parent_agent_name.as_deref(), j.agent_name.as_deref()) {
            (Some(p), Some(a)) => format!(" ({p} / {a})"),
            (None, Some(a)) => format!(" ({a})"),
            _ => String::new(),
        };
        println!("agent: {agent}{resolved}");
    }
    if let Some(id) = &j.identity {
        println!(
            "identity: kind={}, name={}, sub={}, git={}, branch={}",
            id.kind.as_str(),
            id.main_name,
            id.sub_name.as_deref().unwrap_or("NONE"),
            id.git_commit.as_deref().unwrap_or("-"),
            id.git_branch.as_deref().unwrap_or("-"),
        );
    }
    if let Some(cluster) = &j.cluster {
        println!("cluster: {cluster}");
    }
    if j.mean_power_alert_watts.is_some() || j.mean_usage_alert_percent.is_some() {
        println!(
            "alerts: mean_power<{}, mean_usage<{}",
            j.mean_power_alert_watts
                .map(|w| format!("{w:.1}W"))
                .unwrap_or_else(|| "-".into()),
            j.mean_usage_alert_percent
                .map(|u| format!("{u:.1}%"))
                .unwrap_or_else(|| "-".into()),
        );
    }
    println!("name: {}", what(j));
    println!("queued: {}", dash(queued_time(j.submitted_at)));
    if show_command {
        println!("command: {}", command_line(&j.cmd, usize::MAX));
    }
    println!("cwd: {}", j.cwd);
    println!("log: {}", j.log);
    for warning in j.warnings(&what(j)) {
        println!("{warning}");
    }
    println!("exit: {}", dash(exit_of(j)));
    if let Some(e) = &j.error {
        println!("reason: {e}");
    }
    println!("runs: {}", j.runs);
    if !j.turn_receipts.is_empty() {
        println!("past turns:");
        for r in &j.turn_receipts {
            let dev = r.assigned_gpu.as_deref().unwrap_or("local");
            let why = r
                .error
                .as_deref()
                .filter(|e| !e.is_empty())
                .map(|e| format!(" ({e})"))
                .unwrap_or_default();
            println!(
                "  run {}: {} on {dev} (gpu {:.1}s){why}",
                r.run,
                r.state.as_str(),
                r.gpu_seconds
            );
        }
    }
    let pid = j.pid.map(|p| p.to_string()).unwrap_or_else(|| "-".into());
    println!("runner pid: {}, job pid: {pid}", j.runner_pid);
}

fn wait(socket: &Path, id: u64, report: bool) -> Result<ExitCode, String> {
    let job = checked(request(socket, &Request::Wait { id })?)?
        .job
        .ok_or("reply without job")?;
    // For an agent that waits in the background: how it went, on stdout.
    if report {
        print!(
            "{}",
            gpu_arbiter::mcp::job_report(
                &job,
                !matches!(job.state, JobState::Done | JobState::Yielded),
            )
        );
    }
    for warning in job.warnings(&what(&job)) {
        eprintln!("{warning}");
    }
    let code = match (job.exit_code, job.signal) {
        (Some(c), _) => c,
        (None, Some(s)) => 128 + s,
        _ => 1,
    };
    if job.state != JobState::Done {
        let why = job
            .error
            .as_deref()
            .map(|e| format!(" ({e})"))
            .unwrap_or_default();
        eprintln!(
            "gpu-run: job {id} {}: exit {}{why}",
            job.state.as_str(),
            dash(exit_of(&job))
        );
    }
    Ok(ExitCode::from((code & 0xff) as u8))
}

fn logs(socket: &Path, args: &[String]) -> Result<ExitCode, String> {
    let (id, follow) = match args {
        [id] => (id, false),
        [id, f] | [f, id] if f == cli::FOLLOW => (id, true),
        _ => return Ok(usage()),
    };
    let Ok(id) = id.parse::<u64>() else {
        return Ok(usage());
    };
    let mut job = find_job(socket, id)?;
    let mut stdout = std::io::stdout().lock();
    let mut offset = 0u64;
    loop {
        let terminal = job.state.is_terminal();
        let copied = match std::fs::File::open(&job.log) {
            Ok(mut f) => {
                f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
                let n = std::io::copy(&mut f, &mut stdout).map_err(|e| e.to_string())?;
                offset += n;
                stdout.flush().map_err(|e| e.to_string())?;
                n
            }
            Err(_) if job.state == JobState::Queued && !follow => {
                eprintln!("gpu-run: job {id} is queued; no output yet");
                return Ok(ExitCode::SUCCESS);
            }
            Err(e) if job.started_at.is_some() && !follow => {
                return Err(format!("{}: {e}", job.log));
            }
            Err(_) => 0,
        };
        if !follow || (terminal && copied == 0) {
            return Ok(ExitCode::SUCCESS);
        }
        if copied == 0 {
            std::thread::sleep(Duration::from_millis(250));
        }
        job = find_job(socket, id)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn opsec_cli_flags_build_valid_execution_targets_for_external_local_and_override() {
        // Default `--opsec` enables external routing with runner="opsec" and opsec=Some(true).
        let (spec, _, _) = parse_spec(&os(&["--exclusive", "--opsec", "--", "true"])).unwrap();
        let t = spec.execution_target.expect("execution_target");
        assert_eq!(t.runner.as_deref(), Some("opsec"));
        assert_eq!(t.opsec, Some(true));
        assert!(t.effective_opsec());
        assert!(t.allow_local);
        assert!(t.allow_external);
        assert!(t.effective_prefer_external());

        // `--opsec --gpu-id local` marks OpSec clearance while pinning strictly to local GPU.
        let (local_spec, _, _) =
            parse_spec(&os(&["--exclusive", "--opsec", "--gpu-id", "local", "--", "true"]))
                .unwrap();
        let lt = local_spec.execution_target.expect("local execution_target");
        assert_eq!(lt.runner.as_deref(), Some("opsec"));
        assert_eq!(lt.opsec, Some(true));
        assert!(lt.effective_opsec());
        assert!(lt.allow_local);
        assert!(!lt.allow_external);
        assert_eq!(lt.gpu_id.as_deref(), Some("local"));

        // `--opsec --idle-only` keeps allow_external=false so idle-only validation succeeds.
        let (idle_spec, _, _) =
            parse_spec(&os(&["--exclusive", "--opsec", "--idle-only", "--", "true"])).unwrap();
        let it = idle_spec.execution_target.expect("idle execution_target");
        assert!(it.effective_opsec());
        assert!(!it.allow_external);

        // `--opsec --no-opsec` clears external auto-enable and records opsec=Some(false).
        let (override_spec, _, _) =
            parse_spec(&os(&["--exclusive", "--opsec", "--no-opsec", "--", "true"])).unwrap();
        let ot = override_spec.execution_target.expect("override execution_target");
        assert_eq!(ot.opsec, Some(false));
        assert!(!ot.effective_opsec());
        assert!(!ot.allow_external);
        assert_eq!(ot.runner, None);

        // `place --opsec --gpu-id local` preserves the same execution_target.
        let placed =
            parse_place(&os(&["--exclusive", "--opsec", "--gpu-id", "local", "--", "true"]))
                .unwrap();
        let pt = placed.request.execution_target.expect("place execution_target");
        assert_eq!(pt.runner.as_deref(), Some("opsec"));
        assert_eq!(pt.opsec, Some(true));
        assert!(!pt.allow_external);

        // `--opsec --gpu-class rtx_pro_6000` works cleanly with allow_local=true, allow_external=true
        // without requiring `--external-only`.
        let (cls_spec, _, _) = parse_spec(&os(&[
            "--exclusive",
            "--opsec",
            "--gpu-class",
            "rtx_pro_6000",
            "--",
            "true",
        ]))
        .unwrap();
        let ct = cls_spec.execution_target.expect("gpu-class execution_target");
        assert_eq!(ct.runner.as_deref(), Some("opsec"));
        assert_eq!(ct.opsec, Some(true));
        assert!(ct.allow_local);
        assert!(ct.allow_external);
        assert!(ct.effective_prefer_external());
        assert_eq!(ct.allowed_gpu_classes, vec!["rtx_pro_6000".to_string()]);

        // Same with `--prefer-local` and `place`.
        let (pref_local_spec, _, _) = parse_spec(&os(&[
            "--exclusive",
            "--opsec",
            "--gpu-class",
            "rtx_pro_6000",
            "--prefer-local",
            "--",
            "true",
        ]))
        .unwrap();
        let plt = pref_local_spec
            .execution_target
            .expect("prefer-local execution_target");
        assert!(plt.allow_local);
        assert!(plt.allow_external);
        assert!(!plt.effective_prefer_external());
        assert_eq!(plt.allowed_gpu_classes, vec!["rtx_pro_6000".to_string()]);

        let placed_cls = parse_place(&os(&[
            "--exclusive",
            "--opsec",
            "--gpu-class",
            "rtx_pro_6000",
            "--",
            "true",
        ]))
        .unwrap();
        let pct = placed_cls
            .request
            .execution_target
            .expect("place gpu-class execution_target");
        assert!(pct.allow_local);
        assert!(pct.allow_external);
        assert_eq!(pct.allowed_gpu_classes, vec!["rtx_pro_6000".to_string()]);
    }

    #[test]
    fn rental_and_emergency_ninfer_cli_parsers_work() {
        let s = |xs: &[&str]| xs.iter().map(|v| v.to_string()).collect::<Vec<_>>();

        let stop = parse_rental_request(&s(&[
            "stop",
            "colab-1",
            "--force",
            "--grace",
            "0",
            "--reason",
            "done",
        ]))
        .unwrap();
        assert!(matches!(
            stop,
            Request::RentalStop {
                ref target,
                ref reason,
                force: true,
                grace_secs: Some(0),
            } if target == "colab-1" && reason.as_deref() == Some("done")
        ));

        let dl = parse_rental_request(&s(&[
            "extend-deadline",
            "nebius-1",
            "--secs",
            "1800",
            "--reason",
            "more epochs",
        ]))
        .unwrap();
        assert!(matches!(
            dl,
            Request::RentalExtendDeadline {
                ref target,
                add_secs: Some(1800),
                deadline_unix: None,
                ref reason,
            } if target == "nebius-1" && reason.as_deref() == Some("more epochs")
        ));

        assert!(parse_rental_request(&s(&[
            "extend-deadline",
            "nebius-1",
            "--secs",
            "600",
            "--until",
            "1900000000",
        ]))
        .is_err());

        let idle = parse_rental_request(&s(&[
            "extend-idle",
            "colab-1",
            "--secs",
            "300",
            "--reason",
            "checkpointing",
        ]))
        .unwrap();
        assert!(matches!(
            idle,
            Request::RentalExtendIdle {
                ref target,
                secs: 300,
                ref reason,
            } if target == "colab-1" && reason.as_deref() == Some("checkpointing")
        ));

        let (why, wait) =
            parse_emergency_ninfer_args(&s(&["--reason", "t3 escalation", "--wait"])).unwrap();
        assert_eq!(why.as_deref(), Some("t3 escalation"));
        assert!(wait);
    }

    #[test]
    fn idle_notify_cli_parsers_work() {
        let s = |xs: &[&str]| xs.iter().map(|v| v.to_string()).collect::<Vec<_>>();

        // Explicit --thread and full options.
        let add = parse_idle_notify_args(
            &s(&[
                "add",
                "--thread",
                "T3-00000000-0000-4000-8000-000000000001",
                "--provider",
                "Colab,vast",
                "--provider",
                "nebius",
                "--gpu-class",
                "RTX PRO 6000,b200",
                "--min-vram",
                "48G",
                "--min-idle",
                "120",
                "--cooldown",
                "900",
                "--message",
                "backfill batch",
                "--json",
            ]),
            None,
        )
        .unwrap();
        assert!(matches!(
            add,
            IdleNotifyCommand::Add {
                req: Request::IdleNotifyAdd {
                    ref thread_id,
                    ref providers,
                    ref gpu_classes,
                    min_vram_bytes: Some(vram),
                    min_idle_secs: Some(120),
                    cooldown_secs: Some(900),
                    ref message,
                },
                json: true,
            } if thread_id == "T3-00000000-0000-4000-8000-000000000001"
                && providers.as_slice() == ["colab", "vast", "nebius"]
                && gpu_classes.as_slice() == ["rtx_pro_6000", "b200"]
                && vram == (48u64 << 30)
                && message.as_deref() == Some("backfill batch")
        ));

        // Auto-detects --thread when omitted; errors clearly when neither --thread nor detected T3 ID exists.
        let auto = parse_idle_notify_args(
            &s(&["add"]),
            Some("T3-detected-thread".into()),
        )
        .unwrap();
        assert!(matches!(
            auto,
            IdleNotifyCommand::Add {
                req: Request::IdleNotifyAdd { ref thread_id, .. },
                json: false,
            } if thread_id == "T3-detected-thread"
        ));
        assert!(parse_idle_notify_args(&s(&["add"]), None).is_err());
        assert!(parse_idle_notify_args(&s(&["add"]), Some("I_AM_NOT_AN_AGENT".into())).is_err());
        assert!(parse_idle_notify_args(&s(&["add", "--min-idle", "0"]), Some("T3-x".into())).is_err());
        assert!(parse_idle_notify_args(&s(&["add", "--cooldown", "0"]), Some("T3-x".into())).is_err());

        // List with and without filters.
        let list_all = parse_idle_notify_args(&s(&["list"]), None).unwrap();
        assert!(matches!(
            list_all,
            IdleNotifyCommand::List {
                req: Request::IdleNotifyList { thread_id: None },
                json: false,
            }
        ));
        let list_filtered =
            parse_idle_notify_args(&s(&["list", "--thread", "T3-abc", "--json"]), None).unwrap();
        assert!(matches!(
            list_filtered,
            IdleNotifyCommand::List {
                req: Request::IdleNotifyList { thread_id: Some(ref t) },
                json: true,
            } if t == "T3-abc"
        ));

        // Remove by numeric ID, #ID, --thread, or --all; rejects empty or conflicting modes.
        let rm_id = parse_idle_notify_args(&s(&["remove", "7"]), None).unwrap();
        assert!(matches!(
            rm_id,
            IdleNotifyCommand::Remove {
                req: Request::IdleNotifyRemove {
                    sub_id: Some(7),
                    thread_id: None,
                    all: false,
                }
            }
        ));
        let rm_hash = parse_idle_notify_args(&s(&["remove", "#12"]), None).unwrap();
        assert!(matches!(
            rm_hash,
            IdleNotifyCommand::Remove {
                req: Request::IdleNotifyRemove {
                    sub_id: Some(12),
                    thread_id: None,
                    all: false,
                }
            }
        ));
        let rm_thread =
            parse_idle_notify_args(&s(&["remove", "--thread", "T3-abc"]), None).unwrap();
        assert!(matches!(
            rm_thread,
            IdleNotifyCommand::Remove {
                req: Request::IdleNotifyRemove {
                    sub_id: None,
                    thread_id: Some(ref t),
                    all: false,
                }
            } if t == "T3-abc"
        ));
        let rm_all = parse_idle_notify_args(&s(&["remove", "--all"]), None).unwrap();
        assert!(matches!(
            rm_all,
            IdleNotifyCommand::Remove {
                req: Request::IdleNotifyRemove {
                    sub_id: None,
                    thread_id: None,
                    all: true,
                }
            }
        ));
        assert!(parse_idle_notify_args(&s(&["remove"]), None).is_err());
        for bad_id in ["0", "#0"] {
            let err = match parse_idle_notify_args(&s(&["remove", bad_id]), None) {
                Ok(_) => panic!("expected error for remove {bad_id}"),
                Err(e) => e,
            };
            assert!(err.contains("positive integer"), "{err}");
        }
        assert!(parse_idle_notify_args(&s(&["remove", "1", "--all"]), None).is_err());
        assert!(parse_idle_notify_args(&s(&["remove", "1", "--thread", "T3-a"]), None).is_err());
        assert!(parse_idle_notify_args(&s(&["remove", "--thread", "T3-a", "--all"]), None).is_err());
        assert!(parse_idle_notify_args(&s(&["unknown"]), None).is_err());

        // --notify-message alias works on idle-notify add.
        let alias_msg = parse_idle_notify_args(
            &s(&["add", "--notify-message", "wake me"]),
            Some("T3-detected-thread".into()),
        )
        .unwrap();
        assert!(matches!(
            alias_msg,
            IdleNotifyCommand::Add {
                req: Request::IdleNotifyAdd { ref message, .. },
                json: false,
            } if message.as_deref() == Some("wake me")
        ));
    }
}
