//! The compiler authority. All state lives in a Tokio actor, never a file lock.
use gpu_arbiter::compiler::{
    self,
    client::{Client, Deadline},
    Config,
};
use serde_json::json;
use std::path::PathBuf;

const RESIZE_CLAIMS_USAGE: &str = "\
usage: compile-queue resize-claims --bytes SIZE [OPTIONS]
  Adjusts effective reservations on pending host-memory claims in place without cancelling them.
  --bytes SIZE          Target reservation (bytes or K/M/G/T/KiB/MiB/GiB/TiB, decimals allowed)
  --claim-id ID         Match specific claim ID (repeatable)
  --label-prefix TEXT   Match claims whose label starts with TEXT
  --label-contains TEXT Match claims whose label contains TEXT
  --party UNIT          Match claims belonging to party UNIT
  --all                 Match all pending claims
  --only-shrink         Only lower claims whose current effective reservation exceeds --bytes
  --dry-run             Preview matches and savings without modifying state
  --summary             Omit per-claim items list from JSON output
  --state-dir DIR       Compiler state directory";

const RESIZE_JOBS_USAGE: &str = "\
usage: compile-queue resize-jobs [--bytes SIZE] [--expected-bytes SIZE] [OPTIONS]
  Adjusts memory_bytes and/or expected_memory_bytes on pending jobs in groups/ in place.
  --bytes SIZE          Target memory_bytes cell limit (bytes or K/M/G/T/KiB/MiB/GiB/TiB)
  --expected-bytes SIZE Target expected_memory_bytes (bytes or K/M/G/T/KiB/MiB/GiB/TiB)
  --group-id ID         Match specific group ID
  --group-prefix TEXT   Match groups whose group_id starts with TEXT
  --job-id ID           Match specific job ID (repeatable)
  --job-prefix TEXT     Match jobs whose job_id starts with TEXT
  --party UNIT          Match groups belonging to party UNIT
  --execution-class CLS Match compile, host, or remote_wait
  --all                 Match all pending jobs
  --only-shrink         Only lower jobs whose current limit/expected exceeds target
  --dry-run             Preview matches and savings without modifying state
  --summary             Omit per-job items list from JSON output
  --state-dir DIR       Compiler state directory";

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--handoff-capabilities") => {
            println!("{}", compiler::handoff_capabilities());
            return;
        }
        Some("--service-generation") => {
            println!("{}", compiler::service_generation());
            return;
        }
        Some("--check-admission-records") => {
            let count = judged(compiler::check_admission_records(&journal()));
            println!("{count} admission records obey the admission rules");
            return;
        }
        Some("--derive-admission-records") => {
            judged(compiler::derive_admission_records(&journal()))
                .iter()
                .for_each(|line| println!("{line}"));
            return;
        }
        Some("--activate-user-service") => {
            let executable = std::env::current_exe().expect("compiler executable path");
            let unit = executable
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("share/systemd/user/doggy-compile.service");
            if let Err(error) = compiler::user_service::activate(&unit) {
                eprintln!("compile-queue: {error}");
                std::process::exit(1);
            }
            return;
        }
        Some("resize-claims") => {
            if let Err((code, error)) = run_resize_claims(std::env::args().skip(2)) {
                eprintln!("compile-queue: {error}");
                std::process::exit(code);
            }
            return;
        }
        Some("resize-jobs") => {
            if let Err((code, error)) = run_resize_jobs(std::env::args().skip(2)) {
                eprintln!("compile-queue: {error}");
                std::process::exit(code);
            }
            return;
        }
        _ => {}
    }
    compiler::heap::configure();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("compiler runtime");
    runtime.block_on(run());
}

fn parse_size(flag: &str, raw: &str) -> Result<u64, (i32, String)> {
    gpu_arbiter::protocol::parse_vram(raw)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| (2, format!("{flag} expects positive bytes or size suffix (got {raw:?})")))
}

fn run_resize_claims(mut args: impl Iterator<Item = String>) -> Result<(), (i32, String)> {
    let mut state = compiler::default_state();
    let mut bytes: Option<u64> = None;
    let mut claim_ids: Vec<String> = Vec::new();
    let mut label_prefix: Option<String> = None;
    let mut label_contains: Option<String> = None;
    let mut party: Option<String> = None;
    let mut all = false;
    let mut only_shrink = false;
    let mut dry_run = false;
    let mut include_items = true;
    while let Some(arg) = args.next() {
        let mut need = |flag: &str| {
            args.next()
                .ok_or_else(|| (2, format!("{flag} requires a value\n{RESIZE_CLAIMS_USAGE}")))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{RESIZE_CLAIMS_USAGE}");
                return Ok(());
            }
            "--bytes" => bytes = Some(parse_size("--bytes", &need("--bytes")?)?),
            "--claim-id" => claim_ids.push(need("--claim-id")?),
            "--label-prefix" => label_prefix = Some(need("--label-prefix")?),
            "--label-contains" => label_contains = Some(need("--label-contains")?),
            "--party" => party = Some(need("--party")?),
            "--all" => all = true,
            "--only-shrink" => only_shrink = true,
            "--dry-run" => dry_run = true,
            "--summary" => include_items = false,
            "--state-dir" => state = PathBuf::from(need("--state-dir")?),
            other => return Err((2, format!("unknown option {other}\n{RESIZE_CLAIMS_USAGE}"))),
        }
    }
    let memory_bytes = bytes.ok_or_else(|| (2, format!("--bytes is required\n{RESIZE_CLAIMS_USAGE}")))?;
    let (single_id, multi_ids) = match claim_ids.len() {
        0 => (None, None),
        1 => (Some(claim_ids.remove(0)), None),
        _ => (None, Some(claim_ids)),
    };
    let request = json!({
        "memory_bytes": memory_bytes,
        "claim_id": single_id,
        "claim_ids": multi_ids,
        "label_prefix": label_prefix,
        "label_contains": label_contains,
        "party": party,
        "all": all,
        "only_shrink": only_shrink,
        "dry_run": dry_run,
        "include_items": include_items,
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| (1, e.to_string()))?;
    let client = Client::new(&state).map_err(|e| (1, e.to_string()))?;
    let reply = runtime
        .block_on(client.resize_host_claims(request, Deadline::snapshot()))
        .map_err(|e| (1, e.to_string()))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&reply).map_err(|e| (1, e.to_string()))?
    );
    Ok(())
}

fn run_resize_jobs(mut args: impl Iterator<Item = String>) -> Result<(), (i32, String)> {
    let mut state = compiler::default_state();
    let mut bytes: Option<u64> = None;
    let mut expected_bytes: Option<u64> = None;
    let mut group_id: Option<String> = None;
    let mut group_prefix: Option<String> = None;
    let mut job_ids: Vec<String> = Vec::new();
    let mut job_prefix: Option<String> = None;
    let mut party: Option<String> = None;
    let mut execution_class: Option<String> = None;
    let mut all = false;
    let mut only_shrink = false;
    let mut dry_run = false;
    let mut include_items = true;
    while let Some(arg) = args.next() {
        let mut need = |flag: &str| {
            args.next()
                .ok_or_else(|| (2, format!("{flag} requires a value\n{RESIZE_JOBS_USAGE}")))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{RESIZE_JOBS_USAGE}");
                return Ok(());
            }
            "--bytes" => bytes = Some(parse_size("--bytes", &need("--bytes")?)?),
            "--expected-bytes" => {
                expected_bytes = Some(parse_size("--expected-bytes", &need("--expected-bytes")?)?)
            }
            "--group-id" => group_id = Some(need("--group-id")?),
            "--group-prefix" => group_prefix = Some(need("--group-prefix")?),
            "--job-id" => job_ids.push(need("--job-id")?),
            "--job-prefix" => job_prefix = Some(need("--job-prefix")?),
            "--party" => party = Some(need("--party")?),
            "--execution-class" => execution_class = Some(need("--execution-class")?),
            "--all" => all = true,
            "--only-shrink" => only_shrink = true,
            "--dry-run" => dry_run = true,
            "--summary" => include_items = false,
            "--state-dir" => state = PathBuf::from(need("--state-dir")?),
            other => return Err((2, format!("unknown option {other}\n{RESIZE_JOBS_USAGE}"))),
        }
    }
    if bytes.is_none() && expected_bytes.is_none() {
        return Err((
            2,
            format!("specify --bytes, --expected-bytes, or both\n{RESIZE_JOBS_USAGE}"),
        ));
    }
    let (single_id, multi_ids) = match job_ids.len() {
        0 => (None, None),
        1 => (Some(job_ids.remove(0)), None),
        _ => (None, Some(job_ids)),
    };
    let request = json!({
        "memory_bytes": bytes,
        "expected_memory_bytes": expected_bytes,
        "group_id": group_id,
        "group_prefix": group_prefix,
        "job_id": single_id,
        "job_ids": multi_ids,
        "job_prefix": job_prefix,
        "party": party,
        "execution_class": execution_class,
        "all": all,
        "only_shrink": only_shrink,
        "dry_run": dry_run,
        "include_items": include_items,
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| (1, e.to_string()))?;
    let client = Client::new(&state).map_err(|e| (1, e.to_string()))?;
    let reply = runtime
        .block_on(client.resize_compile_jobs(request, Deadline::snapshot()))
        .map_err(|e| (1, e.to_string()))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&reply).map_err(|e| (1, e.to_string()))?
    );
    Ok(())
}

/// The journal on standard input; the process exits 2 when it cannot be read.
fn journal() -> String {
    let mut journal = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut journal).unwrap_or_else(|error| {
        eprintln!("compile-queue: {error}");
        std::process::exit(2)
    });
    journal
}

/// A journal's judgement; the process exits 1 when the admission rules refuse it.
fn judged<T>(judgement: Result<T, String>) -> T {
    judgement.unwrap_or_else(|error| {
        eprintln!("compile-queue: {error}");
        std::process::exit(1)
    })
}

async fn run() {
    let mut args = std::env::args().skip(1);
    let mut config = Config {
        state: compiler::default_state(),
        minimum_ram: 10 << 30,
        average_ram: 1 << 30,
        overcommit_percent: compiler::OVERCOMMIT_PERCENT,
    };
    while let Some(arg) = args.next() {
        let value = args.next().unwrap_or_default();
        match arg.as_str() {
            "--state-dir" => config.state = value.into(),
            "--minimum-ram" => config.minimum_ram = value.parse().expect("minimum RAM in bytes"),
            "--average-ram" => config.average_ram = value.parse().expect("average RAM in bytes"),
            "--overcommit-percent" => config.overcommit_percent = value.parse().expect("overcommit percent of the minimum RAM"),
            _ => {
                eprintln!("unknown compiler option {arg}");
                std::process::exit(2);
            }
        }
    }
    // A refused configuration exits before the state directory, the endpoint or any state is touched.
    if let Err(reason) = config.validate() {
        eprintln!("compile-queue: {reason}");
        std::process::exit(2);
    }
    if let Err(error) = compiler::run(config).await {
        eprintln!("compile-queue: {error}");
        std::process::exit(1);
    }
}
