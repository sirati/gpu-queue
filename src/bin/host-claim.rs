//! host-claim: waits for a host memory claim in a process that holds nothing else, then executes the program
//! that uses the memory, in the same process, with the granted claim in `HOST_MEMORY_CLAIM`; or, with `--protect`,
//! registers the process for protection from the host running out of memory, which reserves nothing, and executes
//! the program holding it (`HOST_MEMORY_PROTECTION`).
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use gpu_arbiter::compiler::client::{CancelToken, Client, Deadline, Failure};
use gpu_arbiter::compiler::memory_client::{
    HostMemoryClaim, HostMemoryProtection, HANDOVER, LARGE_REQUEST, PROTECTION_HANDOVER,
};
use gpu_arbiter::compiler::model::Purpose;
use gpu_arbiter::front_end::{self, CancelFile, OutageFile};
use gpu_arbiter::lease::{PlaceError, PlaceHandover, Told, PLACE_HANDOVER};
use gpu_arbiter::outage::Outage;

const USAGE: &str = "\
usage: host-claim [--bytes N (--gpu-place | --host-only)] [--protect] [--label L] [--priority P] [--state-dir D]
                  [--cancel-file PATH] [--outage-file PATH] -- ARGV
  Waits for a host memory claim of N bytes, then executes ARGV in this process with
  HOST_MEMORY_CLAIM={\"claim_id\",\"memory_bytes\",\"state_dir\"} set.
  --protect     registers this process (and so ARGV, executed in it) for protection from
                the host running out of memory, with
                HOST_MEMORY_PROTECTION={\"protection_id\",\"state_dir\"} set: nothing is reserved
                or waited for; while it lives the compile service ends its own compiles
                before available memory runs out. Alone or beside a claim.
  --gpu-place   the claim is held for work next on the GPU; a place handed over in
                GPU_QUEUE_PLACE hears why its preparation waits, parked for a large
                claim, and is handed on to ARGV
  --host-only   the claim is held only for host work, which ends
  --outage-file before exiting 75, the outage (its source, operation and reason) is
                recorded there by one durable write, which gpu_queue.FrontEndOutage reads
exit 125 if PATH appears first, 75 if the compile service or gpu-switch is
unreachable or the compile service lacks the transfer or purpose capability, 74
if the handed-over place was lost, 2 on a usage error.";

struct Arguments {
    /// The claim's bytes and purpose, if a claim is asked for.
    claim: Option<(u64, Purpose)>,
    protect: bool,
    label: String,
    priority: i8,
    state: PathBuf,
    cancel: CancelFile,
    outage: OutageFile,
    argv: Vec<OsString>,
}

impl Arguments {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let mut bytes = None;
        let mut label = String::new();
        let mut priority = 0;
        let mut state = gpu_arbiter::compiler::default_state();
        let mut purposes = Vec::new();
        let mut cancel = None;
        let mut outage = None;
        let mut protect = false;
        loop {
            let Some(flag) = args.next() else {
                return Err("missing -- ARGV".into());
            };
            let flag = flag.to_string_lossy().into_owned();
            let mut value = || {
                args.next()
                    .map(|value| value.to_string_lossy().into_owned())
                    .ok_or(format!("{flag} needs a value"))
            };
            match flag.as_str() {
                "--bytes" => {
                    bytes = Some(
                        value()?
                            .parse::<u64>()
                            .ok()
                            .filter(|bytes| *bytes > 0)
                            .ok_or("--bytes takes positive bytes")?,
                    )
                }
                "--label" => label = value()?,
                "--priority" => {
                    let given = value()?.parse::<i64>().map_err(|e| e.to_string())?;
                    priority = gpu_arbiter::compiler::bounded_priority(given)?;
                }
                "--state-dir" => state = PathBuf::from(value()?),
                "--cancel-file" => cancel = Some(PathBuf::from(value()?)),
                "--outage-file" => outage = Some(PathBuf::from(value()?)),
                "--gpu-place" => purposes.push(Purpose::GpuPlace),
                "--host-only" => purposes.push(Purpose::HostOnly),
                "--protect" => protect = true,
                "--" => break,
                other => return Err(format!("unknown option {other}")),
            }
        }
        let argv: Vec<OsString> = args.collect();
        let claim = match (bytes, &purposes[..]) {
            (None, []) if protect => None,
            (None, []) => return Err("give --bytes N for a claim, --protect for a protection, or both".into()),
            (None, _) => return Err("--gpu-place and --host-only belong to a claim: give --bytes N".into()),
            (Some(bytes), [purpose]) => Some((bytes, *purpose)),
            (Some(_), _) => return Err("give exactly one of --gpu-place and --host-only".into()),
        };
        if std::env::var_os(PLACE_HANDOVER).is_some() && claim.is_some_and(|(_, purpose)| purpose != Purpose::GpuPlace) {
            return Err(format!("{PLACE_HANDOVER} is set: a claim beside a GPU place is --gpu-place"));
        }
        if argv.is_empty() {
            return Err("missing ARGV after --".into());
        }
        Ok(Self {
            claim,
            protect,
            label,
            priority,
            state,
            cancel: CancelFile::new(cancel),
            outage: OutageFile::new(outage),
            argv,
        })
    }
}

/// Why the front-end ends without executing its program.
enum Ended {
    Cancelled,
    Unavailable(Outage),
    Refused(String),
    NotExecuted(String),
    /// The handed-over place's session failed: the place's own status ends the front-end.
    Place(PlaceError),
}

impl Ended {
    /// Exits with this ending's status. An outage is first recorded where the launcher asked.
    fn exit(self, outages: &OutageFile) -> ExitCode {
        let (code, reason, outage) = match self {
            Ended::Cancelled => (front_end::CANCELLED, "the cancel file appeared".to_owned(), None),
            Ended::Unavailable(outage) => (front_end::UNAVAILABLE, outage.reason.clone(), Some(outage)),
            Ended::Refused(reason) => (1, reason, None),
            Ended::NotExecuted(reason) => (front_end::NOT_EXECUTED, reason, None),
            Ended::Place(failure) => (
                front_end::place_exit(&failure),
                format!("place: {}", failure.reason()),
                front_end::place_outage(&failure),
            ),
        };
        if let Err(error) = outage.map_or(Ok(()), |outage| outages.record(&outage)) {
            eprintln!("host-claim: {error}");
        }
        eprintln!("host-claim: {reason}");
        ExitCode::from(code)
    }
}

impl From<Failure> for Ended {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Unavailable(outage) => Ended::Unavailable(outage),
            Failure::Refused(reason) | Failure::Invalid(reason) => Ended::Refused(reason),
            Failure::Cancelled => Ended::Cancelled,
        }
    }
}

fn main() -> ExitCode {
    let arguments = match Arguments::parse(std::env::args_os().skip(1)) {
        Ok(arguments) => arguments,
        Err(error) => {
            eprintln!("host-claim: {error}\n{USAGE}");
            return ExitCode::from(front_end::USAGE);
        }
    };
    let mut place = match handed_place() {
        Ok(place) => place,
        Err(error) => {
            eprintln!("host-claim: {error}");
            return ExitCode::from(front_end::USAGE);
        }
    };
    if let Some(reason) = place.as_mut().and_then(Told::revoked) {
        return Ended::Place(PlaceError::Revoked(reason)).exit(&arguments.outage);
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("host-claim runtime");
    let claimed = match arguments
        .claim
        .map(|(bytes, purpose)| runtime.block_on(claim(&arguments, bytes, purpose, &mut place)))
    {
        Some(Ok(claim)) => Some(claim),
        None => None,
        Some(Err(ended)) => {
            return place
                .as_ref()
                .and_then(Told::failure)
                .cloned()
                .map_or(ended, Ended::Place)
                .exit(&arguments.outage)
        }
    };
    let protection = match arguments.protect.then(|| runtime.block_on(protect(&arguments))) {
        Some(Ok(protection)) => Some(protection),
        None => None,
        Some(Err(ended)) => return ended.exit(&arguments.outage),
    };
    if let Some(reason) = place.as_mut().and_then(Told::revoked) {
        return Ended::Place(PlaceError::Revoked(reason)).exit(&arguments.outage);
    }
    let claimed = claimed.as_ref().map(|claim| handed(&claim.handover()));
    let protected = protection.as_ref().map(|protection| handed(&protection.handover()));
    // The place session keeps one reader: this process until the exec, then the program.
    let placed = place.map(|place| handed(&place.handover()));
    let variables: Vec<(&str, &str)> = [(HANDOVER, &claimed), (PROTECTION_HANDOVER, &protected), (PLACE_HANDOVER, &placed)]
        .into_iter()
        .filter_map(|(name, value)| value.as_deref().map(|value| (name, value)))
        .collect();
    // Executed, the program holds the claim and the protection in this same process; only a failed exec returns,
    // and dropping the claim then withdraws it, as this process's exit ends the protection.
    let error = front_end::execute(&arguments.argv, &variables);
    Ended::NotExecuted(format!("{:?}: {error}", arguments.argv[0])).exit(&arguments.outage)
}

/// What a front-end hands to its program, as the text of its environment variable.
fn handed(value: &impl serde::Serialize) -> String {
    serde_json::to_string(value).expect("serializable")
}

/// This process registered for protection from the host running out of memory.
async fn protect(arguments: &Arguments) -> Result<HostMemoryProtection, Ended> {
    let mut protection = HostMemoryProtection::new(&arguments.state, arguments.label.clone())?;
    protection.protect().await?;
    Ok(protection)
}

/// The told place `gpu-run place` handed this process, if any.
fn handed_place() -> Result<Option<Told>, String> {
    std::env::var(PLACE_HANDOVER)
        .ok()
        .map(|text| {
            let handover: PlaceHandover =
                serde_json::from_str(&text).map_err(|e| format!("{PLACE_HANDOVER}: {e}"))?;
            Told::inherited(handover)
        })
        .transpose()
}

/// The granted claim, unless the cancel file appears or the handed-over GPU place is revoked first. A claim
/// given up is dropped, which withdraws it within a bounded request; the service also withdraws it once this
/// process has exited.
async fn claim(
    arguments: &Arguments,
    bytes: u64,
    purpose: Purpose,
    place: &mut Option<Told>,
) -> Result<HostMemoryClaim, Ended> {
    let client = Client::new(&arguments.state)?;
    let gpu_place_handle = (purpose == Purpose::GpuPlace)
        .then(|| place.as_ref().map(|told| told.job().handle.clone()))
        .flatten()
        .filter(|h| !h.trim().is_empty());
    let mut claim = HostMemoryClaim::new(
        client,
        bytes,
        arguments.label.clone(),
        arguments.priority,
        Some(purpose),
    )
    .map_err(Ended::Refused)?
    .with_gpu_place_handle(gpu_place_handle);
    tokio::select! {
        registered = register(&mut claim) => registered?,
        () = arguments.cancel.wait() => return Err(Ended::Cancelled),
        reason = wait_revoked(place) => return Err(Ended::Place(PlaceError::Revoked(reason))),
    }
    if let Some(told) = place.as_mut() {
        told.preparation_wait(
            &format!("waiting for host memory: {bytes} bytes"),
            bytes > LARGE_REQUEST,
        )
        .map_err(Ended::Place)?;
    }
    let token = CancelToken::new();
    tokio::select! {
        acquired = claim.acquire(&token) => acquired?,
        () = arguments.cancel.wait() => return Err(Ended::Cancelled),
        reason = wait_revoked(place) => return Err(Ended::Place(PlaceError::Revoked(reason))),
    }
    if let Some(told) = place.as_mut() {
        told.preparation_wait("", false).map_err(Ended::Place)?;
    }
    Ok(claim)
}

async fn register(claim: &mut HostMemoryClaim) -> Result<(), Ended> {
    claim
        .require(&["transfer", "purpose"], Deadline::snapshot())
        .await?;
    let registered = claim.register().await?;
    for warning in registered["warnings"].as_array().into_iter().flatten() {
        eprintln!("host-claim: warning: {}", warning.as_str().unwrap_or_default());
    }
    Ok(())
}

async fn wait_revoked(place: &mut Option<Told>) -> String {
    let Some(told) = place.as_mut().filter(|told| told.request().idle_only) else {
        return std::future::pending().await;
    };
    if let Some(reason) = told.revoked() {
        return reason;
    }
    struct Raw(std::os::fd::RawFd);
    impl std::os::fd::AsRawFd for Raw {
        fn as_raw_fd(&self) -> std::os::fd::RawFd {
            self.0
        }
    }
    let fd = told.fd();
    // SAFETY: `fd` is owned by `told` for the entire lifetime of `watcher` inside this function.
    let Ok(watcher) = (unsafe {
        tokio::io::unix::AsyncFd::register_with_interest(Raw(fd), tokio::io::Interest::READABLE)
    }) else {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            if let Some(reason) = told.revoked() {
                return reason;
            }
        }
    };
    loop {
        if let Some(reason) = told.revoked() {
            return reason;
        }
        let Ok(mut ready) = watcher.readable().await else {
            return std::future::pending().await;
        };
        ready.clear_ready();
        if let Some(reason) = told.revoked() {
            return reason;
        }
        // Avoid spinning on bare EOF (e.g. daemon restart without Revoked).
        let mut byte = 0u8;
        let peek = unsafe {
            libc::recv(
                fd,
                (&mut byte as *mut u8).cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if peek == 0 {
            return std::future::pending().await;
        }
    }
}
