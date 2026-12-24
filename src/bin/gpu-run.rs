use std::ffi::OsString;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use gpu_arbiter::agent_detect;
use gpu_arbiter::cli;
use gpu_arbiter::client::{self, checked, find_job, get_status, request};
use gpu_arbiter::git_meta;
use gpu_arbiter::live;
use gpu_arbiter::front_end::{self, CancelFile};
use gpu_arbiter::lease::{Lease, PLACE_HANDOVER};
use gpu_arbiter::protocol::{
    build_identity, format_priority, normalize_gpu_class, parse_compute_cap, parse_priority_arg,
    parse_vram, Category, ExecutionTarget, JobSpec, JobState, LeaseRequest, Mode, OwnJob, Request,
    Status, WatchdogPolicy,
};
use gpu_arbiter::status_view::{
    self, command_line, display_state, duration, exit_of, profile_line, queued_time, ram_cell,
    size, what,
};

const USAGE: &str = "\
usage: gpu-run [--socket PATH] COMMAND
  submit (--exclusive | --shared --vram SIZE) [--category C] [--cooperative [--turn-secs T]]
         [--name NAME] [--priority N|maxN] [--timeout SECS] [--expected-secs SECS] [--share S]
         [--idle-only [--idle-dwell-secs D]] [--agent T3-UUID|I_AM_NOT_AN_AGENT]
         [--kernel-name K --measurement-cell CELL|NONE | --experiment-name E --iteration-name I
          | --model-name M --purpose P] [--git-version SHA] [--git-branch BR] [--cluster ID]
         [--mean-power-alert W] [--mean-usage-alert PCT]
         [--runner R] [--opsec | --no-opsec] [--allow-external] [--no-local | --external-only] [--prefer-local]
         [--gpu-class C[,C...]] [--arch sm_XYZ[,...]] [--compute-cap M.m[,...]]
         [--min-compute-cap M.m] [--exact-compute-cap M.m] [--min-vram SIZE] [--min-sm-count N] [--max-sm-count N]
         [--min-pcie-bw GBPS] [--gpu-name-contains TEXT] [--gpu-id ID] [--] CMD...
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
        [--min-pcie-bw GBPS] [--gpu-name-contains TEXT] [--gpu-id ID] [--cancel-file PATH] -- ARGV
                                 hold a place in the line; once gpu-switch says to prepare,
                                 execute ARGV here with the place in GPU_QUEUE_PLACE. Exit 125
                                 if PATH appears first, 75 if gpu-switch is unreachable or lacks
                                 a needed capability, 74 if a told place was lost or revoked,
                                 2 on a usage error
  status [ID|T3-UUID] [--json] [--command] [--live]  serving state, the card, every job; --live redraws it
                                 (ID: also a job finished long ago, from the history on disk;
                                  T3-UUID: filter status to jobs scheduled by that agent)
  history [--limit N] [--json]   your finished jobs on disk, the last finished first (N: 50); --json
                                 prints one job per line, as status ID --json does
  switch-gpu                     stop NInfer and hand the GPU to the queued work
  switch-ninfer                  hold the line, let resident jobs finish, start NInfer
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
        cli::PLACE => Ok(place(&socket, rest)),
        cli::STATUS => status(&socket, &rest_str),
        cli::SWITCH_GPU if rest.is_empty() => simple(&socket, Request::SwitchGpu),
        cli::SWITCH_NINFER if rest.is_empty() => simple(&socket, Request::SwitchNinfer),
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
    gpu_name_contains: Option<String>,
    gpu_id: Option<String>,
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
            cli::GPU_NAME_CONTAINS => self.gpu_name_contains = Some(value()?),
            cli::GPU_ID => self.gpu_id = Some(value()?),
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
            gpu_name_contains: self.gpu_name_contains,
            gpu_id: self.gpu_id,
            opsec: self.opsec,
        });
        let agent_id = self.agent_id.or_else(agent_detect::detect_client_agent_id);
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
                grace = Some(
                    v.parse::<f64>()
                        .ok()
                        .filter(|s| s.is_finite() && (0.0..=60.0).contains(s))
                        .ok_or_else(|| format!("shutdown grace must be 0..60 seconds: {v:?}"))?,
                );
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
        let j = find_job(socket, id)?;
        if json {
            println!("{}", serde_json::to_string_pretty(&j).expect("serializable"));
        } else {
            print_job(&j, show_command);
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

fn print_job(j: &OwnJob, show_command: bool) {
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
            println!("pre-GPU preparation: {prep:.3}s ({status})");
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
    if let Some(gpu) = &j.assigned_gpu {
        println!("device: {gpu}");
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
    }
}
