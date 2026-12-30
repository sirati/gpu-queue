//! PyO3 owns Python delivery and cleanup callbacks only. Rust owns admission,
//! failure classification, shutdown deadlines, acknowledgement and escalation.
//! SIGUSR1 schedules the typed interruption on Python's main thread. The context
//! manager runs cleanup as the interruption unwinds; a catching caller can call
//! run_shutdown_handler or shutdown_started explicitly without renewing a grant.
//! A holder with safe boundaries of its own takes resumable requests there instead:
//! with `yields="boundary"` they wait for pending_shutdown(), and only requests that
//! end the job interrupt. The request deadline holds either way.
use crate::client::{CardError, CardStream};
use crate::lease::{PlaceError, PlaceHandover, PlaceMux, Told, PLACE_HANDOVER};
use crate::protocol::{
    build_identity, parse_priority_arg, validate_alerts, CardProcess, CardSample, Category,
    CheckpointReport, DeferWorkRequest, ExecutionTarget, GpuAssignment, JobIdentity, JobSpec,
    LeaseRequest, Mode, PlaceMuxEvent, PriorityArg, ReadyFigures, Request, ShutdownKind,
    ShutdownRequest, WatchdogPolicy, PRIORITY_MAX, PRIORITY_MIN, RESTART_EXIT,
};
use pyo3::class::gc::{PyTraverseError, PyVisit};
use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyStopIteration, PyValueError};
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pyo3::create_exception!(_native, GpuLeaseInterrupted, PyKeyboardInterrupt);
// An authority is unreachable, lacks a capability the caller needs, or did not come back in time: an outage
// to stop on and resume after, never a verdict.
pyo3::create_exception!(_native, AuthorityUnavailable, PyRuntimeError);
// gpu-switch lost a told place and registered it again untold: what was prepared for it holds no place.
pyo3::create_exception!(_native, PlaceLost, PyRuntimeError);

/// The executables of this build: the front-ends a runner puts in front of its jobs, and the daemon.
const EXECUTABLES: [&str; 4] = ["gpu-run", "host-claim", "gpu-switch", "gpu-queue-mux"];

/// A failure before the grant as Python raises it: the exception that interrupted the wait, if one did.
fn place_raised(error: PlaceError, interruption: Option<PyErr>) -> PyErr {
    interruption.unwrap_or_else(|| match error {
        PlaceError::Unavailable(reason) => AuthorityUnavailable::new_err(reason),
        PlaceError::Lost => PlaceLost::new_err(PlaceError::Lost.reason()),
        PlaceError::Revoked(reason) => PlaceLost::new_err(reason),
        PlaceError::Refused(reason) | PlaceError::Interrupted(reason) => PyRuntimeError::new_err(reason),
    })
}
type Pending = Arc<Mutex<Option<ShutdownRequest>>>;
static ACTIVE: Mutex<Option<Pending>> = Mutex::new(None);

fn startup_figures(
    mode: Mode,
    vram: u64,
    cooperative: bool,
    seconds: Option<f64>,
    initial: Option<u64>,
    peak: Option<u64>,
) -> PyResult<Option<crate::protocol::GpuStartup>> {
    match (seconds, initial, peak) {
        (None, None, None) => Ok(None),
        (Some(seconds), initial, peak) if mode == Mode::Shared => {
            let plan = crate::protocol::GpuStartup {
                seconds,
                vram: initial.unwrap_or(vram),
                exclusive_vram: peak.unwrap_or(vram),
            };
            plan.validate(mode, cooperative).map_err(PyValueError::new_err)?;
            Ok(Some(plan))
        }
        (Some(seconds), Some(vram), Some(exclusive_vram)) => {
            let plan = crate::protocol::GpuStartup { seconds, vram, exclusive_vram };
            plan.validate(mode, cooperative).map_err(PyValueError::new_err)?;
            Ok(Some(plan))
        }
        _ => Err(PyValueError::new_err("declare startup_secs, startup_vram and exclusive_vram together")),
    }
}

fn parse_py_priority(priority: Option<&Bound<'_, PyAny>>) -> PyResult<(i8, Option<i64>)> {
    let Some(obj) = priority else {
        return Ok((0, None));
    };
    if let Ok(s) = obj.extract::<String>() {
        return match parse_priority_arg(&s).map_err(PyValueError::new_err)? {
            PriorityArg::Normal(p) => Ok((p, None)),
            PriorityArg::Max(m) => Ok((0, Some(m))),
        };
    }
    let p: i64 = obj.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "priority must be an int ({PRIORITY_MIN}..{PRIORITY_MAX}) or 'max<N>'"
        ))
    })?;
    if !(i64::from(PRIORITY_MIN)..=i64::from(PRIORITY_MAX)).contains(&p) {
        return Err(PyValueError::new_err(format!(
            "priority must be {PRIORITY_MIN}..{PRIORITY_MAX} or 'max<N>'"
        )));
    }
    Ok((p as i8, None))
}

fn parse_py_continue_job(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<u64>> {
    let Some(obj) = value else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(s) = obj.extract::<String>() {
        return crate::protocol::parse_job_id_or_handle(&s)
            .map(Some)
            .map_err(PyValueError::new_err);
    }
    if let Ok(id) = obj.extract::<u64>() {
        return Ok(Some(id));
    }
    Err(PyValueError::new_err(
        "continue_job must be an integer job ID or handle string (e.g. 's1881')",
    ))
}

fn parse_py_execution_target(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
    opsec: Option<bool>,
    _idle_only: bool,
) -> PyResult<Option<ExecutionTarget>> {
    let mut target = match value {
        Some(obj) if !obj.is_none() => {
            let text: String = py
                .import("json")?
                .call_method1("dumps", (obj,))
                .map_err(|_| {
                    PyValueError::new_err("execution_target must be a JSON-serializable dict")
                })?
                .extract()?;
            Some(
                serde_json::from_str::<ExecutionTarget>(&text)
                    .map_err(|e| PyValueError::new_err(format!("invalid execution_target: {e}")))?,
            )
        }
        _ => None,
    };
    if let Some(flag) = opsec {
        match target.as_mut() {
            Some(t) => {
                t.opsec = Some(flag);
                if flag && t.allow_external && t.runner.is_none() {
                    t.runner = Some("opsec".into());
                }
            }
            None => {
                target = Some(ExecutionTarget {
                    runner: flag.then(|| "opsec".into()),
                    allow_local: true,
                    allow_external: false,
                    opsec: Some(flag),
                    ..Default::default()
                });
            }
        }
    }
    if let Some(t) = target.as_ref() {
        t.validate().map_err(PyValueError::new_err)?;
    }
    Ok(target)
}

#[allow(clippy::too_many_arguments)]
fn resolve_identity_and_agent(
    mode: Mode,
    category: Category,
    agent: Option<String>,
    kernel_name: Option<String>,
    measurement_cell: Option<String>,
    experiment_name: Option<String>,
    iteration_name: Option<String>,
    model_name: Option<String>,
    purpose: Option<String>,
    git_version: Option<String>,
    git_branch: Option<String>,
    mean_power_alert_watts: Option<f64>,
    mean_usage_alert_percent: Option<f64>,
) -> PyResult<(Option<String>, Option<JobIdentity>)> {
    validate_alerts(mode, mean_power_alert_watts, mean_usage_alert_percent)
        .map_err(PyValueError::new_err)?;
    let mut identity = build_identity(
        kernel_name,
        measurement_cell,
        experiment_name,
        iteration_name,
        model_name,
        purpose,
        git_version,
        git_branch,
        category,
    )
    .map_err(PyValueError::new_err)?;
    if let Some(id) = identity.as_mut() {
        if id.git_commit.is_none() || id.git_branch.is_none() {
            if let Ok(cwd) = std::env::current_dir() {
                let meta = crate::git_meta::detect(&cwd);
                if id.git_commit.is_none() {
                    id.git_commit = meta.commit;
                }
                if id.git_branch.is_none() {
                    id.git_branch = meta.branch;
                }
            }
        }
    }
    let agent_id = agent.or_else(crate::agent_detect::detect_client_agent_id);
    if let Some(id) = agent_id.as_deref() {
        crate::agent_detect::validate_agent_id(id).map_err(PyValueError::new_err)?;
    }
    Ok((agent_id, identity))
}

fn yields_at_boundaries(yields: &str) -> PyResult<bool> {
    match yields {
        "interrupt" => Ok(false),
        "boundary" => Ok(true),
        _ => Err(PyValueError::new_err("yields must be interrupt or boundary")),
    }
}

fn interrupted(py: Python<'_>, request: &ShutdownRequest) -> PyResult<PyErr> {
    let error = GpuLeaseInterrupted::new_err(request.reason.clone());
    let value = error.value(py);
    value.setattr("reason", &request.reason)?;
    value.setattr("request_id", &request.request_id)?;
    value.setattr("deadline", request.deadline)?;
    value.setattr("permanent", request.permanent)?;
    value.setattr("kind", request.kind.as_str())?;
    value.setattr("is_restart", request.kind == ShutdownKind::Restart)?;
    value.setattr("checkpoint_dir", request.checkpoint_dir.as_deref())?;
    Ok(error)
}

fn default_work_id(explicit: Option<String>) -> Option<String> {
    explicit.or_else(|| {
        std::env::var("GPU_QUEUE_WORK_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    })
}

#[pyfunction]
fn _interrupt(py: Python<'_>, _signum: i32, _frame: Py<PyAny>) -> PyResult<()> {
    let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(active) = active {
        let request = active.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(request) = request {
            return Err(interrupted(py, &request)?);
        }
    }
    Ok(())
}

#[pyclass(name = "Lease", module = "gpu_queue._native", weakref)]
struct PythonLease {
    socket: PathBuf,
    request: LeaseRequest,
    native: Option<crate::lease::Lease>,
    /// Kept past release, so the holder reads them after the lease ends.
    notices: Arc<Mutex<crate::notices::Notices>>,
    pending: Pending,
    boundary_yields: Arc<AtomicBool>,
    handler: Option<Py<PyAny>>,
    old_signal: Option<Py<PyAny>>,
    cleanup_ran: bool,
    independent_directory: Option<PathBuf>,
    daemon_executable: PathBuf,
    nvml: PathBuf,
    /// A told place this lease is granted from, with the final figures its `Ready` declares.
    place: Option<(Told, ReadyFigures)>,
    /// Assignment returned on grant (cached past release).
    last_assignment: Option<GpuAssignment>,
}

impl PythonLease {
    fn wait_startup_gate(&self, py: Python<'_>, target: Option<u64>) -> PyResult<()> {
        let native = self.native.as_ref().ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        let mut interruption = None;
        let result = py.detach(|| native.startup_gate(target, || {
            Python::attach(|py| py.check_signals()).map_err(|error| {
                interruption = Some(error);
                "GPU startup interrupted".to_owned()
            })
        }));
        result.map_err(|error| interruption.unwrap_or_else(|| PyRuntimeError::new_err(error)))
    }
}

#[pymethods]
impl PythonLease {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.handler)?;
        visit.call(&self.old_signal)
    }

    fn __clear__(&mut self) {
        self.handler = None;
    }

    #[new]
    #[pyo3(signature = (*, mode="exclusive", vram=0, category="other", expected_runtime_secs=None, max_runtime_secs=None, socket="/run/gpu-switch/host.sock", label="", priority=None, group=None, requeued=false, cooperative=false, turn_secs=None, idle_only=false, idle_dwell_secs=None, host_memory_bytes=None, startup_secs=None, startup_vram=None, exclusive_vram=None, shutdown_grace_secs=30.0, shutdown_handler=None, independent=false, runtime_dir="", daemon_executable="gpu-switch", nvml="libnvidia-ml.so.1", watchdog="standard", yields="interrupt", agent=None, kernel_name=None, measurement_cell=None, experiment_name=None, iteration_name=None, model_name=None, purpose=None, git_version=None, git_branch=None, cluster=None, mean_power_alert_watts=None, mean_usage_alert_percent=None, continue_job=None, execution_target=None, opsec=None, notify_on_complete=false, notify_message=None, work_id=None, resume_cmd=None, cwd=None, self_leased=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        mode: &str,
        vram: u64,
        category: &str,
        expected_runtime_secs: Option<i64>,
        max_runtime_secs: Option<u64>,
        socket: &str,
        label: &str,
        priority: Option<&Bound<'_, PyAny>>,
        group: Option<String>,
        requeued: bool,
        cooperative: bool,
        turn_secs: Option<f64>,
        idle_only: bool,
        idle_dwell_secs: Option<f64>,
        host_memory_bytes: Option<u64>,
        startup_secs: Option<f64>,
        startup_vram: Option<u64>,
        exclusive_vram: Option<u64>,
        shutdown_grace_secs: f64,
        shutdown_handler: Option<Py<PyAny>>,
        independent: bool,
        runtime_dir: &str,
        daemon_executable: &str,
        nvml: &str,
        watchdog: &str,
        yields: &str,
        agent: Option<String>,
        kernel_name: Option<String>,
        measurement_cell: Option<String>,
        experiment_name: Option<String>,
        iteration_name: Option<String>,
        model_name: Option<String>,
        purpose: Option<String>,
        git_version: Option<String>,
        git_branch: Option<String>,
        cluster: Option<String>,
        mean_power_alert_watts: Option<f64>,
        mean_usage_alert_percent: Option<f64>,
        continue_job: Option<&Bound<'_, PyAny>>,
        execution_target: Option<&Bound<'_, PyAny>>,
        opsec: Option<bool>,
        notify_on_complete: bool,
        notify_message: Option<String>,
        work_id: Option<String>,
        resume_cmd: Option<Vec<String>>,
        cwd: Option<String>,
        self_leased: bool,
    ) -> PyResult<Py<Self>> {
        let (priority, max_priority) = parse_py_priority(priority)?;
        let continue_job = parse_py_continue_job(continue_job)?;
        let execution_target = parse_py_execution_target(py, execution_target, opsec, idle_only)?;
        let boundary_yields = Arc::new(AtomicBool::new(yields_at_boundaries(yields)?));
        let watchdog = WatchdogPolicy::parse(watchdog).map_err(PyValueError::new_err)?;
        let category = Category::parse(category)
            .ok_or_else(|| PyValueError::new_err("unknown GPU task category"))?;
        let mode = match mode {
            "exclusive" => Mode::Exclusive,
            "shared" => Mode::Shared,
            _ => return Err(PyValueError::new_err("mode must be exclusive or shared")),
        };
        if max_runtime_secs == Some(0) {
            return Err(PyValueError::new_err(
                "max runtime must be positive seconds",
            ));
        }
        crate::estimate::validate(expected_runtime_secs).map_err(PyValueError::new_err)?;
        crate::protocol::validate_turn(turn_secs, cooperative).map_err(PyValueError::new_err)?;
        crate::protocol::validate_idle(idle_only, idle_dwell_secs).map_err(PyValueError::new_err)?;
        if mode == Mode::Shared && vram == 0 {
            return Err(PyValueError::new_err(
                "shared leases require vram > 0",
            ));
        }
        crate::protocol::validate_shutdown_grace(Some(shutdown_grace_secs))
            .map_err(PyValueError::new_err)?;
        let (agent_id, identity) = resolve_identity_and_agent(
            mode,
            category,
            agent,
            kernel_name,
            measurement_cell,
            experiment_name,
            iteration_name,
            model_name,
            purpose,
            git_version,
            git_branch,
            mean_power_alert_watts,
            mean_usage_alert_percent,
        )?;
        let label_text = if label.is_empty() {
            identity.as_ref().map(|i| i.default_label()).unwrap_or_default()
        } else {
            label.to_string()
        };
        let lease = Py::new(
            py,
            Self {
                socket: socket.into(),
                request: LeaseRequest {
                    category,
                    max_runtime_secs,
                    expected_runtime_secs,
                    mode,
                    vram: Some(vram),
                    label: Some(label_text),
                    priority,
                    max_priority,
                    group,
                    requeued,
                    cooperative,
                    turn_secs,
                    resume: None,
                    shutdown_grace_secs: Some(shutdown_grace_secs),
                    share: None,
                    prepares: false,
                    idle_only,
                    idle_dwell_secs,
                    prepare_lead_secs: None,
                    host_memory_bytes,
                    startup: startup_figures(mode, vram, cooperative, startup_secs, startup_vram, exclusive_vram)?,
                    watchdog,
                    agent_id,
                    identity,
                    cluster,
                    mean_power_alert_watts,
                    mean_usage_alert_percent,
                    continue_job,
                    execution_target,
                    notify_on_complete: notify_on_complete || notify_message.is_some(),
                    notify_message,
                    work_id: default_work_id(work_id),
                    cwd: cwd.or_else(|| {
                        resume_cmd.as_ref().filter(|c| !c.is_empty()).and_then(|_| {
                            std::env::current_dir()
                                .ok()
                                .map(|d| d.display().to_string())
                        })
                    }),
                    resume_cmd: resume_cmd.unwrap_or_default(),
                    self_leased,
                },
                native: None,
                notices: Default::default(),
                pending: Arc::new(Mutex::new(None)),
                boundary_yields,
                handler: shutdown_handler,
                old_signal: None,
                cleanup_ran: false,
                independent_directory: independent.then(|| {
                    if runtime_dir.is_empty() {
                        std::env::temp_dir()
                            .join(format!("gpu-queue-{}", unsafe { libc::getuid() }))
                    } else {
                        PathBuf::from(runtime_dir)
                    }
                }),
                daemon_executable: option_env!("GPU_QUEUE_BIN")
                    .filter(|_| daemon_executable == "gpu-switch")
                    .map_or_else(|| PathBuf::from(daemon_executable), |bin| PathBuf::from(bin).join("gpu-switch")),
                nvml: nvml.into(),
                place: None,
                last_assignment: None,
            },
        )?;
        py.import("gpu_queue._native")?
            .getattr("_leases")?
            .call_method1("add", (&lease,))?;
        Ok(lease)
    }

    fn acquire(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.native.is_some() {
            return Err(PyRuntimeError::new_err("lease already acquired"));
        }
        *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = None;
        {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if active.is_some() {
                return Err(PyRuntimeError::new_err("one Python GPU lease per process"));
            }
            *active = Some(self.pending.clone());
        }
        let signal = py.import("signal")?;
        let callback = py.import("gpu_queue._native")?.getattr("_interrupt")?;
        match signal.call_method1("signal", (libc::SIGUSR1, callback)) {
            Ok(old) => self.old_signal = Some(old.unbind()),
            Err(e) => {
                *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = None;
                return Err(e);
            }
        }
        let pending = self.pending.clone();
        let boundary_yields = self.boundary_yields.clone();
        let request = self.request.clone();
        let socket = self.socket.clone();
        let independent = self.independent_directory.clone();
        let executable = self.daemon_executable.clone();
        let nvml = self.nvml.clone();
        let place = self.place.take();
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let notify = move |request: ShutdownRequest| {
            let interrupt = request.permanent || !boundary_yields.load(Ordering::Acquire);
            *pending.lock().unwrap_or_else(|e| e.into_inner()) = Some(request);
            if interrupt {
                unsafe {
                    libc::kill(std::process::id() as i32, libc::SIGUSR1);
                }
            }
        };
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while queued".into())
                }
            })
        };
        let result = py.detach(move || match place {
            Some((told, ready)) => told.granted(ready, notify, &check),
            None => {
                let socket = match independent {
                    Some(directory) => crate::independent::socket(&directory, &executable, &nvml)
                        .map_err(PlaceError::Unavailable)?,
                    None => socket,
                };
                crate::lease::Lease::acquire_place_checked(&socket, request, notify, check)
            }
        });
        match result {
            Ok(native) => {
                self.notices = native.notices.clone();
                self.last_assignment = native.assignment.clone();
                self.native = Some(native);
                self.cleanup_ran = false;
                Ok(())
            }
            Err(error) => {
                self.restore_signal(py)?;
                let interruption = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
                Err(place_raised(error, interruption))
            }
        }
    }

    fn __enter__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.acquire(py)?;
        Ok(slf)
    }

    /// Wait for the new total startup reservation in bytes before allocating more.
    fn reserve_startup_vram(&self, py: Python<'_>, total_bytes: u64) -> PyResult<()> {
        self.wait_startup_gate(py, Some(total_bytes))
    }

    /// Wait for sole GPU ownership (exclusive) or full target VRAM (shared) before main running work.
    fn begin_exclusive(&self, py: Python<'_>) -> PyResult<()> {
        self.wait_startup_gate(py, None)
    }

    /// Mode-neutral alias for `begin_exclusive()`: finish the `starting` phase and enter `running`
    /// (telemetry measurement begins here). Works for both `exclusive` and `shared` leases.
    fn begin_running(&self, py: Python<'_>) -> PyResult<()> {
        self.wait_startup_gate(py, None)
    }

    /// Begin bounded no-compute teardown: releases GPU exclusivity so fitting shared jobs can already
    /// join while VRAM shrinks, while keeping the job's declared `mode` (e.g. `exclusive`) in status
    /// and history and showing its state as `teardown`. Returns the fixed Unix deadline.
    fn begin_teardown(&self, py: Python<'_>, seconds: f64) -> PyResult<f64> {
        let native = self
            .native
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        py.detach(|| native.begin_teardown(seconds))
            .map_err(PyRuntimeError::new_err)
    }

    /// Alias for `begin_teardown(seconds)`: enter bounded no-compute VRAM teardown and return the
    /// fixed Unix deadline while preserving the job's declared mode in status and history.
    fn retain_vram(&self, py: Python<'_>, seconds: f64) -> PyResult<f64> {
        self.begin_teardown(py, seconds)
    }

    /// Monotonically shrink a running shared lease's reserved VRAM down to observed/reported peak + headroom.
    /// Returns the new effective reserved VRAM in bytes (0 for exclusive or retained leases).
    #[pyo3(signature = (peak_bytes=None, headroom_bytes=268_435_456))]
    fn settle_vram(
        &self,
        py: Python<'_>,
        peak_bytes: Option<u64>,
        headroom_bytes: u64,
    ) -> PyResult<u64> {
        let native = self
            .native
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        py.detach(|| native.settle_vram(peak_bytes, headroom_bytes))
            .map_err(PyRuntimeError::new_err)
    }

    fn fail(&self, py: Python<'_>, reason: String) -> PyResult<()> {
        let native = self
            .native
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        py.detach(|| native.fail(reason))
            .map_err(PyRuntimeError::new_err)
    }

    /// End this grant as cancelled. CPU continuation must reacquire a grant.
    fn cancel(slf: &Bound<'_, Self>, py: Python<'_>, reason: String) -> PyResult<()> {
        let report = {
            let borrowed = slf.borrow();
            let native = borrowed
                .native
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
            py.detach(|| native.cancel(reason))
                .map_err(PyRuntimeError::new_err)
        };
        report?;
        Self::release(slf, py)
    }

    /// End this grant on an interruptible external GPU as preempted so the rerun keeps its ID and queue place.
    #[pyo3(signature=(reason="external GPU preempted".to_string()))]
    fn preempted(slf: &Bound<'_, Self>, py: Python<'_>, reason: String) -> PyResult<()> {
        let report = {
            let borrowed = slf.borrow();
            let native = borrowed
                .native
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
            py.detach(|| native.preempted(reason))
                .map_err(PyRuntimeError::new_err)
        };
        report?;
        Self::release(slf, py)
    }

    #[getter]
    fn job_id(&self) -> Option<u64> {
        self.native.as_ref().map(|native| native.id)
    }

    #[getter]
    fn handle(&self) -> Option<String> {
        self.native.as_ref().map(|native| native.handle.clone())
    }

    /// Assigned GPU metadata (`gpu_id`, `location`, and for external GPUs `provider`, `instance_id`,
    /// `device_ordinal`, `endpoint`), or None before grant / on legacy local grants without `execution_target`.
    #[getter]
    fn assignment<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let assign = self
            .native
            .as_ref()
            .and_then(|n| n.assignment.as_ref())
            .or(self.last_assignment.as_ref());
        assign
            .map(|a| {
                let text = serde_json::to_string(a).expect("serializable");
                py.import("json")?.call_method1("loads", (text,))
            })
            .transpose()
    }

    /// The warning printed for each GPU usage contract rule this grant broke: the run went on, and the holder
    /// must fix its use of the GPU.
    #[getter]
    fn violations(&self) -> Vec<String> {
        self.notices.lock().unwrap_or_else(|e| e.into_inner()).warnings.clone()
    }

    /// The grant's card loss as its JSON text: `{"state":"none"}`, `{"state":"unreported"}` when a connection
    /// reached a gpu-switch that cannot report one, or `{"state":"lost","run":…,"loss":{…}}`.
    #[getter]
    fn device_lost(&self) -> String {
        self.notices.lock().unwrap_or_else(|e| e.into_inner()).report().text()
    }

    /// The card as gpu-switch sampled it over the grant, as a dict of `JobTelemetry`'s fields (README "Grant
    /// telemetry"): set by the final report at release, none before it or from a gpu-switch that sends none.
    #[getter]
    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let telemetry = self.notices.lock().unwrap_or_else(|e| e.into_inner()).telemetry.clone();
        telemetry
            .map(|telemetry| {
                let text = serde_json::to_string(&telemetry).expect("serializable");
                py.import("json")?.call_method1("loads", (text,))
            })
            .transpose()
    }

    /// The grant's timing snapshot (`JobTiming` fields: `preparation_seconds`, `gpu_seconds`,
    /// `no_vram_seconds`, `no_utilisation_seconds`, `contended_seconds`): set by the final report
    /// at release, none before it or from a gpu-switch that sends none. `gpu_seconds` excludes
    /// intervals where this job waited while another process took most of the GPU utilization.
    #[getter]
    fn timing<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let timing = self.notices.lock().unwrap_or_else(|e| e.into_inner()).timing.clone();
        timing
            .map(|timing| {
                let text = serde_json::to_string(&timing).expect("serializable");
                py.import("json")?.call_method1("loads", (text,))
            })
            .transpose()
    }

    /// Query the grant's live timing snapshot (`JobTiming` dict) while active, or return the final
    /// timing snapshot after release. `gpu_seconds` excludes contended wait seconds.
    fn current_timing<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let timing = if let Some(native) = self.native.as_ref() {
            py.detach(|| native.current_timing())
                .map_err(PyRuntimeError::new_err)?
        } else {
            self.notices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .timing
                .clone()
                .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?
        };
        let text = serde_json::to_string(&timing).expect("serializable");
        py.import("json")?.call_method1("loads", (text,))
    }

    #[getter]
    fn yields(&self) -> &'static str {
        match self.boundary_yields.load(Ordering::Acquire) {
            true => "boundary",
            false => "interrupt",
        }
    }

    /// Boundaries can be declared during a grant; a waiting request keeps them.
    #[setter]
    fn set_yields(&self, yields: &str) -> PyResult<()> {
        let boundary = yields_at_boundaries(yields)?;
        let waiting = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|request| !request.permanent);
        if waiting && !boundary {
            return Err(PyRuntimeError::new_err(
                "a yield request waits for its boundary",
            ));
        }
        self.boundary_yields.store(boundary, Ordering::Release);
        Ok(())
    }

    fn pending_shutdown(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        pending
            .map(|request| {
                interrupted(py, &request).map(|error| error.value(py).clone().unbind().into_any())
            })
            .transpose()
    }

    /// True if `gpu-switch` has asked this lease to save a restart checkpoint (`ShutdownKind::Restart`).
    #[getter]
    fn restart_requested(&self) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|req| req.kind == ShutdownKind::Restart)
    }

    /// Report that this active lease wrote a durable restart checkpoint to `checkpoint_path` so
    /// `gpu-switch` records it in `state_dir/pending_work.json` for post-restart resume.
    #[pyo3(signature = (checkpoint_path, *, resume_cmd=None, cwd=None, metadata=None, self_leased=false))]
    fn report_checkpoint<'py>(
        &self,
        py: Python<'py>,
        checkpoint_path: String,
        resume_cmd: Option<Vec<String>>,
        cwd: Option<String>,
        metadata: Option<&Bound<'py, PyAny>>,
        self_leased: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let native = self
            .native
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        let resume_meta = match metadata {
            Some(obj) if !obj.is_none() => {
                let text: String = py
                    .import("json")?
                    .call_method1("dumps", (obj,))
                    .map_err(|_| PyValueError::new_err("metadata must be JSON-serializable"))?
                    .extract()?;
                Some(
                    serde_json::from_str::<serde_json::Value>(&text)
                        .map_err(|e| PyValueError::new_err(format!("invalid metadata: {e}")))?,
                )
            }
            _ => None,
        };
        let cwd = cwd.or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|d| d.display().to_string())
        });
        let report = CheckpointReport {
            resume: None,
            checkpoint_path,
            resume_cmd: resume_cmd.unwrap_or_default(),
            cwd,
            resume_meta,
            self_leased,
        };
        let view = py
            .detach(|| native.report_checkpoint(report))
            .map_err(PyRuntimeError::new_err)?;
        let text = serde_json::to_string(&view).expect("serializable");
        py.import("json")?.call_method1("loads", (text,))
    }

    fn shutdown_started(&self, py: Python<'_>, request_id: &str) -> PyResult<()> {
        let native = self
            .native
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no active lease"))?;
        py.detach(|| native.shutdown_started(request_id))
            .map_err(PyRuntimeError::new_err)
    }

    fn inherited_close(&mut self, py: Python<'_>) -> PyResult<()> {
        if self
            .native
            .as_ref()
            .is_some_and(|native| native.check_owner().is_ok())
        {
            return Err(PyRuntimeError::new_err(
                "inherited_close is only valid in a forked child",
            ));
        }
        if let Some(native) = self.native.take() {
            native.inherited_close().map_err(PyRuntimeError::new_err)?;
            self.restore_signal(py)?;
            self.pending = Arc::new(Mutex::new(None));
            // The parent's watcher may have held this lock when it forked; the child heard nothing itself.
            self.notices = Default::default();
        }
        Ok(())
    }

    fn run_shutdown_handler(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<()> {
        let cleanup = {
            let mut this = slf.borrow_mut();
            let request = this
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            match request.filter(|_| !this.cleanup_ran) {
                Some(request) => {
                    this.shutdown_started(py, &request.request_id)?;
                    this.cleanup_ran = true;
                    this.handler
                        .as_ref()
                        .map(|handler| (handler.clone_ref(py), request))
                }
                None => None,
            }
        };
        if let Some((handler, request)) = cleanup {
            let error = interrupted(py, &request)?;
            handler.call1(py, (error.value(py),))?;
        }
        Ok(())
    }

    fn release(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<()> {
        let cleanup = Self::run_shutdown_handler(slf, py);
        let native = slf.borrow_mut().native.take();
        if let Some(mut native) = native {
            py.detach(move || native.release());
        }
        slf.borrow_mut().restore_signal(py)?;
        cleanup
    }

    fn __exit__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        _kind: Py<PyAny>,
        _value: Py<PyAny>,
        _traceback: Py<PyAny>,
    ) -> PyResult<bool> {
        if !_value.bind(py).is_none() && !_value.bind(py).is_instance_of::<GpuLeaseInterrupted>() {
            if let Some(native) = &slf.borrow().native {
                let reason = _value.bind(py).str()?.to_string();
                if !native.is_released() {
                    py.detach(|| native.fail(reason))
                        .map_err(PyRuntimeError::new_err)?;
                }
            }
        }
        Self::release(slf, py)?;
        Ok(false)
    }
}

impl PythonLease {
    fn restore_signal(&mut self, py: Python<'_>) -> PyResult<()> {
        {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if active
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, &self.pending))
            {
                *active = None;
            }
        }
        if let Some(old) = self.old_signal.take() {
            py.import("signal")?
                .call_method1("signal", (libc::SIGUSR1, old))?;
        }
        Ok(())
    }
}

impl Drop for PythonLease {
    fn drop(&mut self) {
        if let Some(mut native) = self.native.take() {
            native.release();
        }
        if self.old_signal.is_some() {
            Python::try_attach(|py| {
                let _ = self.restore_signal(py);
            });
        }
    }
}

/// A told place handed between processes: its open session descriptor and what was read from it unconsumed.
#[pyclass(name = "PlaceHandover", module = "gpu_queue._native", frozen)]
#[derive(Clone)]
struct PythonHandover {
    inner: PlaceHandover,
}

#[pymethods]
impl PythonHandover {
    /// The session descriptor; the process that holds the hand-over closes it once it gave the place away.
    #[getter]
    fn fd(&self) -> i32 {
        self.inner.fd
    }
    /// Optional external GPU target hint (`dict`) assigned when external lookahead told this place,
    /// or `None` for local wakeups.
    #[getter]
    fn target<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .target
            .as_ref()
            .map(|t| py_json(py, t))
            .transpose()
    }
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        serde_json::from_str(text)
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// The place `gpu-run place` handed to this process (`GPU_QUEUE_PLACE`), or None.
#[pyfunction]
fn place_handover() -> PyResult<Option<PythonHandover>> {
    std::env::var(PLACE_HANDOVER)
        .ok()
        .map(|text| PythonHandover::from_json(&text))
        .transpose()
}

/// Gives the handed-over place to `to_pid`, a live descendant, before its `Ready`; returns once gpu-switch
/// acknowledged it durably. The descriptor stays open and the caller's, so the caller closes it afterwards;
/// the hand-over returned carries what was read meanwhile, for the new owner.
#[pyfunction]
fn transfer_place(py: Python<'_>, handover: &PythonHandover, to_pid: u32) -> PyResult<PythonHandover> {
    let mut told = Told::inherited(handover.inner.clone()).map_err(PyValueError::new_err)?;
    let transferred = py.detach(|| told.transfer(to_pid));
    let inner = told.handover();
    transferred.map_err(|error| place_raised(error, None))?;
    Ok(PythonHandover { inner })
}

/// The place handed to this process, held here: closed on exec, and in a forked child.
#[pyfunction]
fn inherited_place(py: Python<'_>, handover: &PythonHandover) -> PyResult<Py<PythonPlace>> {
    let told = if handover.inner.fd < 0 {
        let inner = handover.inner.clone();
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while resuming place".into())
                }
            })
        };
        let result = py.detach(move || Told::inherited_place_checked(inner, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        result.map_err(|error| place_raised(error, interrupted))?
    } else {
        Told::inherited_place(handover.inner.clone())
            .map_err(|error| PyValueError::new_err(error.reason()))?
    };
    let place = Py::new(
        py,
        PythonPlace {
            told: Some(told),
            owner: std::process::id(),
        },
    )?;
    py.import("gpu_queue._native")?
        .getattr("_places")?
        .call_method1("add", (&place,))?;
    Ok(place)
}

/// Place a direct entry in the GPU line and block until `gpu-switch` tells it to prepare (interruptible by
/// Python signals). Intended for multi-wave workers that release host memory between waves and re-enter the GPU
/// line (e.g. with `requeued=True`) at zero host-memory cost until told to prepare again.
#[pyfunction]
#[pyo3(signature = (*, mode="exclusive", vram=0, category="other", expected_runtime_secs=None, max_runtime_secs=None, socket="/run/gpu-switch/host.sock", label="", priority=None, group=None, requeued=false, cooperative=false, turn_secs=None, share=None, idle_only=false, idle_dwell_secs=None, prepare_lead_secs=None, host_memory_bytes=None, startup_secs=None, startup_vram=None, exclusive_vram=None, shutdown_grace_secs=30.0, watchdog="standard", agent=None, kernel_name=None, measurement_cell=None, experiment_name=None, iteration_name=None, model_name=None, purpose=None, git_version=None, git_branch=None, cluster=None, mean_power_alert_watts=None, mean_usage_alert_percent=None, continue_job=None, execution_target=None, opsec=None, notify_on_complete=false, notify_message=None, work_id=None, resume_cmd=None, cwd=None, self_leased=false))]
#[allow(clippy::too_many_arguments)]
fn acquire_place(
    py: Python<'_>,
    mode: &str,
    vram: u64,
    category: &str,
    expected_runtime_secs: Option<i64>,
    max_runtime_secs: Option<u64>,
    socket: &str,
    label: &str,
    priority: Option<&Bound<'_, PyAny>>,
    group: Option<String>,
    requeued: bool,
    cooperative: bool,
    turn_secs: Option<f64>,
    share: Option<String>,
    idle_only: bool,
    idle_dwell_secs: Option<f64>,
    prepare_lead_secs: Option<f64>,
    host_memory_bytes: Option<u64>,
    startup_secs: Option<f64>,
    startup_vram: Option<u64>,
    exclusive_vram: Option<u64>,
    shutdown_grace_secs: f64,
    watchdog: &str,
    agent: Option<String>,
    kernel_name: Option<String>,
    measurement_cell: Option<String>,
    experiment_name: Option<String>,
    iteration_name: Option<String>,
    model_name: Option<String>,
    purpose: Option<String>,
    git_version: Option<String>,
    git_branch: Option<String>,
    cluster: Option<String>,
    mean_power_alert_watts: Option<f64>,
    mean_usage_alert_percent: Option<f64>,
    continue_job: Option<&Bound<'_, PyAny>>,
    execution_target: Option<&Bound<'_, PyAny>>,
    opsec: Option<bool>,
    notify_on_complete: bool,
    notify_message: Option<String>,
    work_id: Option<String>,
    resume_cmd: Option<Vec<String>>,
    cwd: Option<String>,
    self_leased: bool,
) -> PyResult<Py<PythonPlace>> {
    let (priority, max_priority) = parse_py_priority(priority)?;
    let continue_job = parse_py_continue_job(continue_job)?;
    let execution_target = parse_py_execution_target(py, execution_target, opsec, idle_only)?;
    let watchdog = WatchdogPolicy::parse(watchdog).map_err(PyValueError::new_err)?;
    let category = Category::parse(category)
        .ok_or_else(|| PyValueError::new_err("unknown GPU task category"))?;
    let mode = match mode {
        "exclusive" => Mode::Exclusive,
        "shared" => Mode::Shared,
        _ => return Err(PyValueError::new_err("mode must be exclusive or shared")),
    };
    if max_runtime_secs == Some(0) {
        return Err(PyValueError::new_err(
            "max runtime must be positive seconds",
        ));
    }
    crate::estimate::validate(expected_runtime_secs).map_err(PyValueError::new_err)?;
    crate::protocol::validate_turn(turn_secs, cooperative).map_err(PyValueError::new_err)?;
    crate::protocol::validate_idle(idle_only, idle_dwell_secs).map_err(PyValueError::new_err)?;
    crate::protocol::validate_prepare_lead(prepare_lead_secs).map_err(PyValueError::new_err)?;
    if mode == Mode::Shared && vram == 0 {
        return Err(PyValueError::new_err(
            "shared leases require vram > 0",
        ));
    }
    if !shutdown_grace_secs.is_finite() || !(0.0..=60.0).contains(&shutdown_grace_secs) {
        return Err(PyValueError::new_err(
            "shutdown grace must be 0..60 seconds",
        ));
    }
    let (agent_id, identity) = resolve_identity_and_agent(
        mode,
        category,
        agent,
        kernel_name,
        measurement_cell,
        experiment_name,
        iteration_name,
        model_name,
        purpose,
        git_version,
        git_branch,
        mean_power_alert_watts,
        mean_usage_alert_percent,
    )?;
    let label_text = if label.is_empty() {
        identity.as_ref().map(|i| i.default_label()).unwrap_or_default()
    } else {
        label.to_string()
    };
    let request = LeaseRequest {
        category,
        max_runtime_secs,
        expected_runtime_secs,
        shutdown_grace_secs: Some(shutdown_grace_secs),
        mode,
        vram: Some(vram),
        label: Some(label_text),
        priority,
        max_priority,
        group,
        requeued,
        cooperative,
        turn_secs,
        resume: None,
        watchdog,
        share,
        prepares: true,
        idle_only,
        idle_dwell_secs,
        prepare_lead_secs,
        host_memory_bytes,
        startup: startup_figures(mode, vram, cooperative, startup_secs, startup_vram, exclusive_vram)?,
        agent_id,
        identity,
        cluster,
        mean_power_alert_watts,
        mean_usage_alert_percent,
        continue_job,
        execution_target,
        notify_on_complete: notify_on_complete || notify_message.is_some(),
        notify_message,
        work_id: default_work_id(work_id),
        cwd: cwd.or_else(|| {
            resume_cmd.as_ref().filter(|c| !c.is_empty()).and_then(|_| {
                std::env::current_dir()
                    .ok()
                    .map(|d| d.display().to_string())
            })
        }),
        resume_cmd: resume_cmd.unwrap_or_default(),
        self_leased,
    };
    let path = PathBuf::from(socket);
    let interruption = Arc::new(Mutex::new(None));
    let caught = interruption.clone();
    let check = move || {
        Python::attach(|py| match py.check_signals() {
            Ok(()) => Ok(()),
            Err(error) => {
                *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                Err("Python interrupted while waiting for place".into())
            }
        })
    };
    let result = py.detach(move || {
        crate::lease::Lease::place(&path, request, &check)
            .and_then(|placed| placed.told(&check, &mut |_| {}))
    });
    let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
    let told = result.map_err(|error| place_raised(error, interrupted))?;
    let place = Py::new(
        py,
        PythonPlace {
            told: Some(told),
            owner: std::process::id(),
        },
    )?;
    py.import("gpu_queue._native")?
        .getattr("_places")?
        .call_method1("add", (&place,))?;
    Ok(place)
}

#[pyclass(name = "Place", module = "gpu_queue._native", weakref)]
struct PythonPlace {
    told: Option<Told>,
    owner: u32,
}

#[pymethods]
impl PythonPlace {
    /// The live session descriptor for `select`/`poll` wakeups while preparing (pair with `Place.revoked()`).
    #[getter]
    fn fd(&self) -> PyResult<i32> {
        self.told
            .as_ref()
            .map(Told::fd)
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))
    }

    /// This told place's `gpu-switch` handle (e.g. `"s42"`), usable as `gpu_place_handle` in `HostMemoryClaim`.
    #[getter]
    fn handle(&self) -> PyResult<String> {
        self.told
            .as_ref()
            .map(|t| t.job().handle.clone())
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))
    }

    /// This told place's numeric `gpu-switch` job ID.
    #[getter]
    fn job_id(&self) -> PyResult<u64> {
        self.told
            .as_ref()
            .map(|t| t.job().id)
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))
    }

    /// Optional external GPU target hint (`dict` with `gpu_id`, `location`, `provider`,
    /// `instance_id`, `device_ordinal`, `endpoint`) assigned when external lookahead woke this
    /// place, or `None` for local wakeups.
    #[getter]
    fn target<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let told = self
            .told
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))?;
        told.target().map(|t| py_json(py, t)).transpose()
    }

    /// Report why this told place's preparation waits; an empty reason clears the wait (and any stall flag).
    #[pyo3(signature = (reason, *, parked=false))]
    fn preparation_wait(&mut self, py: Python<'_>, reason: &str, parked: bool) -> PyResult<()> {
        let Some(told) = self.told.as_mut() else {
            return Err(PyRuntimeError::new_err("this place was already used"));
        };
        let reason = reason.to_owned();
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while reporting preparation wait".into())
                }
            })
        };
        let result = py.detach(|| told.preparation_wait_checked(&reason, parked, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        result.map_err(|error| place_raised(error, interrupted))
    }

    /// Non-blocking check for whether gpu-switch revoked this told place (returns the reason string, or None).
    fn revoked(&mut self) -> PyResult<Option<String>> {
        self.told
            .as_mut()
            .map(Told::revoked)
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))
    }

    /// The lease of this told place: entering it sends `Ready` with these final figures and waits for the
    /// grant, interruptible as `Lease.acquire` is.
    #[pyo3(signature = (*, vram, expected_runtime_secs=None, max_runtime_secs=None, shutdown_grace_secs=30.0, shutdown_handler=None, yields="interrupt"))]
    fn lease(
        &mut self,
        py: Python<'_>,
        vram: u64,
        expected_runtime_secs: Option<i64>,
        max_runtime_secs: Option<u64>,
        shutdown_grace_secs: f64,
        shutdown_handler: Option<Py<PyAny>>,
        yields: &str,
    ) -> PyResult<Py<PythonLease>> {
        let boundary_yields = yields_at_boundaries(yields)?;
        let told = self
            .told
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))?;
        let ready = ReadyFigures {
            vram,
            expected_runtime_secs,
            max_runtime_secs,
            shutdown_grace_secs: Some(shutdown_grace_secs),
        };
        let request = LeaseRequest {
            vram: Some(vram),
            expected_runtime_secs,
            max_runtime_secs,
            shutdown_grace_secs: Some(shutdown_grace_secs),
            ..told.request().clone()
        };
        let lease = Py::new(
            py,
            PythonLease {
                socket: told.socket().to_owned(),
                request,
                native: None,
                notices: Default::default(),
                pending: Arc::new(Mutex::new(None)),
                boundary_yields: Arc::new(AtomicBool::new(boundary_yields)),
                handler: shutdown_handler,
                old_signal: None,
                cleanup_ran: false,
                independent_directory: None,
                daemon_executable: PathBuf::new(),
                nvml: PathBuf::new(),
                place: Some((told, ready)),
                last_assignment: None,
            },
        )?;
        py.import("gpu_queue._native")?
            .getattr("_leases")?
            .call_method1("add", (&lease,))?;
        Ok(lease)
    }

    /// Ends the place before its grant.
    fn leave(&mut self, py: Python<'_>, reason: &str) -> PyResult<()> {
        let told = self
            .told
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("this place was already used"))?;
        py.detach(|| told.leave(reason))
            .map_err(|error| place_raised(error, None))
    }

    /// In a forked child: the parent's place stays the parent's.
    fn inherited_close(&mut self) {
        if self.owner != std::process::id() {
            if let Some(told) = self.told.take() {
                told.inherited_close();
            }
        }
    }
}

/// Multiplexed waiter holding many queued GPU places over one `gpu-switch` connection.
#[pyclass(name = "PlaceWaiter", module = "gpu_queue._native", weakref)]
struct PythonPlaceWaiter {
    mux: Option<PlaceMux>,
    owner: u32,
}

#[pymethods]
impl PythonPlaceWaiter {
    #[new]
    #[pyo3(signature = (*, socket="/run/gpu-switch/host.sock"))]
    fn new(py: Python<'_>, socket: &str) -> PyResult<Py<Self>> {
        let path = PathBuf::from(socket);
        let mux = py
            .detach(|| PlaceMux::connect(&path))
            .map_err(|error| place_raised(error, None))?;
        let waiter = Py::new(
            py,
            Self {
                mux: Some(mux),
                owner: std::process::id(),
            },
        )?;
        py.import("gpu_queue._native")?
            .getattr("_place_waiters")?
            .call_method1("add", (&waiter,))?;
        Ok(waiter)
    }

    #[pyo3(signature = (client_id, *, mode="exclusive", vram=0, category="other", expected_runtime_secs=None, max_runtime_secs=None, label="", priority=None, group=None, requeued=false, cooperative=false, turn_secs=None, share=None, idle_only=false, idle_dwell_secs=None, prepare_lead_secs=None, host_memory_bytes=None, startup_secs=None, startup_vram=None, exclusive_vram=None, shutdown_grace_secs=30.0, watchdog="standard", agent=None, kernel_name=None, measurement_cell=None, experiment_name=None, iteration_name=None, model_name=None, purpose=None, git_version=None, git_branch=None, cluster=None, mean_power_alert_watts=None, mean_usage_alert_percent=None, continue_job=None, execution_target=None, opsec=None, notify_on_complete=false, notify_message=None, work_id=None, resume_cmd=None, cwd=None, self_leased=false))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        py: Python<'_>,
        client_id: String,
        mode: &str,
        vram: u64,
        category: &str,
        expected_runtime_secs: Option<i64>,
        max_runtime_secs: Option<u64>,
        label: &str,
        priority: Option<&Bound<'_, PyAny>>,
        group: Option<String>,
        requeued: bool,
        cooperative: bool,
        turn_secs: Option<f64>,
        share: Option<String>,
        idle_only: bool,
        idle_dwell_secs: Option<f64>,
        prepare_lead_secs: Option<f64>,
        host_memory_bytes: Option<u64>,
        startup_secs: Option<f64>,
        startup_vram: Option<u64>,
        exclusive_vram: Option<u64>,
        shutdown_grace_secs: f64,
        watchdog: &str,
        agent: Option<String>,
        kernel_name: Option<String>,
        measurement_cell: Option<String>,
        experiment_name: Option<String>,
        iteration_name: Option<String>,
        model_name: Option<String>,
        purpose: Option<String>,
        git_version: Option<String>,
        git_branch: Option<String>,
        cluster: Option<String>,
        mean_power_alert_watts: Option<f64>,
        mean_usage_alert_percent: Option<f64>,
        continue_job: Option<&Bound<'_, PyAny>>,
        execution_target: Option<&Bound<'_, PyAny>>,
        opsec: Option<bool>,
        notify_on_complete: bool,
        notify_message: Option<String>,
        work_id: Option<String>,
        resume_cmd: Option<Vec<String>>,
        cwd: Option<String>,
        self_leased: bool,
    ) -> PyResult<Py<PyAny>> {
        if client_id.is_empty() {
            return Err(PyValueError::new_err("client_id must not be empty"));
        }
        let (priority, max_priority) = parse_py_priority(priority)?;
        let continue_job = parse_py_continue_job(continue_job)?;
        let execution_target = parse_py_execution_target(py, execution_target, opsec, idle_only)?;
        let watchdog = WatchdogPolicy::parse(watchdog).map_err(PyValueError::new_err)?;
        let category = Category::parse(category)
            .ok_or_else(|| PyValueError::new_err("unknown GPU task category"))?;
        let mode = match mode {
            "exclusive" => Mode::Exclusive,
            "shared" => Mode::Shared,
            _ => return Err(PyValueError::new_err("mode must be exclusive or shared")),
        };
        if max_runtime_secs == Some(0) {
            return Err(PyValueError::new_err(
                "max runtime must be positive seconds",
            ));
        }
        crate::estimate::validate(expected_runtime_secs).map_err(PyValueError::new_err)?;
        crate::protocol::validate_turn(turn_secs, cooperative).map_err(PyValueError::new_err)?;
        crate::protocol::validate_idle(idle_only, idle_dwell_secs).map_err(PyValueError::new_err)?;
        crate::protocol::validate_prepare_lead(prepare_lead_secs).map_err(PyValueError::new_err)?;
        if mode == Mode::Shared && vram == 0 {
            return Err(PyValueError::new_err(
                "shared leases require vram > 0",
            ));
        }
        crate::protocol::validate_shutdown_grace(Some(shutdown_grace_secs))
            .map_err(PyValueError::new_err)?;
        let (agent_id, identity) = resolve_identity_and_agent(
            mode,
            category,
            agent,
            kernel_name,
            measurement_cell,
            experiment_name,
            iteration_name,
            model_name,
            purpose,
            git_version,
            git_branch,
            mean_power_alert_watts,
            mean_usage_alert_percent,
        )?;
        let label_text = if label.is_empty() {
            identity.as_ref().map(|i| i.default_label()).unwrap_or_default()
        } else {
            label.to_string()
        };
        let request = LeaseRequest {
            category,
            max_runtime_secs,
            expected_runtime_secs,
            shutdown_grace_secs: Some(shutdown_grace_secs),
            mode,
            vram: Some(vram),
            label: Some(label_text),
            priority,
            max_priority,
            group,
            requeued,
            cooperative,
            turn_secs,
            resume: None,
            watchdog,
            share,
            prepares: true,
            idle_only,
            idle_dwell_secs,
            prepare_lead_secs,
            host_memory_bytes,
            startup: startup_figures(mode, vram, cooperative, startup_secs, startup_vram, exclusive_vram)?,
            agent_id,
            identity,
            cluster,
            mean_power_alert_watts,
            mean_usage_alert_percent,
            continue_job,
            execution_target,
            notify_on_complete: notify_on_complete || notify_message.is_some(),
            notify_message,
            work_id: default_work_id(work_id),
            cwd: cwd.or_else(|| {
                resume_cmd.as_ref().filter(|c| !c.is_empty()).and_then(|_| {
                    std::env::current_dir()
                        .ok()
                        .map(|d| d.display().to_string())
                })
            }),
            resume_cmd: resume_cmd.unwrap_or_default(),
            self_leased,
        };
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("PlaceWaiter is closed"));
        };
        let added = py
            .detach(|| mux.add(client_id, request))
            .map_err(|error| place_raised(error, None))?;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("client_id", added.client_id)?;
        dict.set_item("job_id", added.job.id)?;
        dict.set_item("handle", added.job.handle)?;
        dict.set_item("told", added.told)?;
        if let Some(target) = added.target {
            dict.set_item("target", py_json(py, &target)?)?;
        } else {
            dict.set_item("target", py.None())?;
        }
        Ok(dict.into_any().unbind())
    }

    #[pyo3(signature = (client_id, *, reason=""))]
    fn cancel(&mut self, py: Python<'_>, client_id: &str, reason: &str) -> PyResult<()> {
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("PlaceWaiter is closed"));
        };
        py.detach(|| mux.cancel(client_id, reason))
            .map_err(|error| place_raised(error, None))
    }

    /// Report why a told multiplexed place's preparation waits; an empty reason clears the wait (and any stall flag).
    ///
    /// If interrupted by a Python signal after the command has been written to the socket, the
    /// daemon's `PreparationWaitAck` may remain in flight for `client_id`; close the waiter or drain
    /// events via `next_event()` rather than retrying `preparation_wait` for the same `client_id`.
    #[pyo3(signature = (client_id, reason, *, parked=false))]
    fn preparation_wait(
        &mut self,
        py: Python<'_>,
        client_id: &str,
        reason: &str,
        parked: bool,
    ) -> PyResult<()> {
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("PlaceWaiter is closed"));
        };
        let client_id = client_id.to_owned();
        let reason = reason.to_owned();
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while reporting preparation wait".into())
                }
            })
        };
        let result =
            py.detach(|| mux.preparation_wait_checked(&client_id, &reason, parked, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        result.map_err(|error| place_raised(error, interrupted))
    }

    #[pyo3(signature = (*, timeout=None))]
    fn next_event(&mut self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Option<Py<PyAny>>> {
        let limit = match timeout {
            Some(secs) => {
                if !secs.is_finite() || secs < 0.0 {
                    return Err(PyValueError::new_err(
                        "timeout must be non-negative finite seconds",
                    ));
                }
                Some(Duration::from_secs_f64(secs))
            }
            None => None,
        };
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("PlaceWaiter is closed"));
        };
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while waiting for place event".into())
                }
            })
        };
        let result = py.detach(|| mux.next_event(limit, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(event) = result.map_err(|error| place_raised(error, interrupted))? else {
            return Ok(None);
        };
        let dict = pyo3::types::PyDict::new(py);
        match event {
            PlaceMuxEvent::Prepare {
                client_id,
                job_id,
                handle,
                target,
            } => {
                dict.set_item("event", "prepare")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("job_id", job_id)?;
                dict.set_item("handle", handle)?;
                if let Some(target) = target {
                    dict.set_item("target", py_json(py, &target)?)?;
                } else {
                    dict.set_item("target", py.None())?;
                }
            }
            PlaceMuxEvent::Revoked { client_id, reason } => {
                dict.set_item("event", "revoked")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("reason", reason)?;
            }
            PlaceMuxEvent::Waiting { client_id, waiting } => {
                dict.set_item("event", "waiting")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("waiting", waiting)?;
            }
            PlaceMuxEvent::Closed { client_id, reason } => {
                dict.set_item("event", "closed")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("reason", reason)?;
            }
            PlaceMuxEvent::Error { client_id, error } => {
                dict.set_item("event", "error")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("error", error)?;
            }
            PlaceMuxEvent::Cancelled { client_id } => {
                dict.set_item("event", "cancelled")?;
                dict.set_item("client_id", client_id)?;
            }
            PlaceMuxEvent::Added { client_id, job, .. } => {
                dict.set_item("event", "added")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("job_id", job.id)?;
                dict.set_item("handle", job.handle)?;
            }
            PlaceMuxEvent::Transferred { client_id, job, .. } => {
                dict.set_item("event", "transferred")?;
                dict.set_item("client_id", client_id)?;
                dict.set_item("job_id", job.id)?;
                dict.set_item("handle", job.handle)?;
            }
            PlaceMuxEvent::PreparationWaitAck { client_id } => {
                dict.set_item("event", "preparation_wait_ack")?;
                dict.set_item("client_id", client_id)?;
            }
        }
        Ok(Some(dict.into_any().unbind()))
    }

    fn transfer(&mut self, py: Python<'_>, client_id: &str, pid: u32) -> PyResult<String> {
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("PlaceWaiter is closed"));
        };
        let handover = py
            .detach(|| mux.transfer(client_id, pid))
            .map_err(|error| place_raised(error, None))?;
        serde_json::to_string(&handover).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn fd(&self) -> PyResult<i32> {
        self.mux
            .as_ref()
            .map(PlaceMux::fd)
            .ok_or_else(|| PyRuntimeError::new_err("PlaceWaiter is closed"))
    }

    fn close(&mut self) {
        if let Some(mux) = self.mux.take() {
            mux.close();
        }
    }

    fn inherited_close(&mut self) {
        if self.owner != std::process::id() {
            if let Some(mux) = self.mux.take() {
                mux.inherited_close();
            }
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close();
        false
    }
}

/// What a front-end recorded before it exited unavailable (`host-claim --outage-file`): the authority that did
/// not answer, the operation and the original reason. The one native codec reads it.
#[pyclass(name = "FrontEndOutage", module = "gpu_queue._native", frozen, get_all)]
struct PythonOutage {
    source: String,
    operation: String,
    reason: String,
}
#[pymethods]
impl PythonOutage {
    /// The outage recorded at `path`, or None when the front-end recorded none there.
    #[staticmethod]
    fn read(path: PathBuf) -> PyResult<Option<Self>> {
        let recorded = crate::outage::Outage::read(&path).map_err(PyValueError::new_err)?;
        Ok(recorded.map(|outage| Self {
            source: outage.source,
            operation: outage.operation,
            reason: outage.reason,
        }))
    }
    fn __repr__(&self) -> String {
        format!(
            "FrontEndOutage(source={:?}, operation={:?}, reason={:?})",
            self.source, self.operation, self.reason
        )
    }
}

fn card_timeout(timeout: f64) -> PyResult<Duration> {
    if !timeout.is_finite() || timeout <= 0.0 || timeout > 3600.0 {
        return Err(PyValueError::new_err(
            "timeout must be positive finite seconds, at most 3600",
        ));
    }
    Ok(Duration::from_secs_f64(timeout))
}

fn card_raised(
    py: Python<'_>,
    operation: &str,
    error: CardError,
    interruption: Option<PyErr>,
) -> PyErr {
    interruption.unwrap_or_else(|| match error {
        CardError::Unavailable(reason) => {
            let err = AuthorityUnavailable::new_err(reason);
            let _ = err.value(py).setattr("source", "gpu-switch");
            let _ = err.value(py).setattr("operation", operation);
            err
        }
        CardError::Card(reason) | CardError::Interrupted(reason) => PyRuntimeError::new_err(reason),
    })
}

/// One process on the card reported by gpu-switch's cached NVML sample.
#[pyclass(name = "CardProcess", module = "gpu_queue._native", frozen, get_all)]
#[derive(Clone)]
struct PythonCardProcess {
    pid: u32,
    device: u32,
    compute: bool,
    graphics: bool,
    memory_bytes: Option<u64>,
    computing: bool,
    sm_utilization: Option<u32>,
    memory_utilization: Option<u32>,
}

impl From<CardProcess> for PythonCardProcess {
    fn from(p: CardProcess) -> Self {
        Self {
            pid: p.pid,
            device: p.device,
            compute: p.compute,
            graphics: p.graphics,
            memory_bytes: p.memory_bytes,
            computing: p.computing,
            sm_utilization: p.sm_utilization,
            memory_utilization: p.memory_utilization,
        }
    }
}

#[pymethods]
impl PythonCardProcess {
    fn __repr__(&self) -> String {
        format!(
            "CardProcess(pid={}, device={}, compute={}, graphics={}, memory_bytes={:?}, computing={}, sm_utilization={:?}, memory_utilization={:?})",
            self.pid,
            self.device,
            self.compute,
            self.graphics,
            self.memory_bytes,
            self.computing,
            self.sm_utilization,
            self.memory_utilization
        )
    }
}

/// One cached card sample read by gpu-switch's NVML poller.
#[pyclass(name = "CardSample", module = "gpu_queue._native", frozen)]
struct PythonCardSample {
    inner: CardSample,
}

#[pymethods]
impl PythonCardSample {
    #[getter]
    fn sampled_at(&self) -> f64 {
        self.inner.sampled_at
    }
    #[getter]
    fn uuids(&self) -> Vec<String> {
        self.inner.uuids.clone()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn power_draw_watts(&self) -> Option<f64> {
        self.inner.power_draw_watts
    }
    #[getter]
    fn power_limit_watts(&self) -> Option<f64> {
        self.inner.power_limit_watts
    }
    #[getter]
    fn temperature_celsius(&self) -> Option<u32> {
        self.inner.temperature_celsius
    }
    #[getter]
    fn gpu_utilization(&self) -> Option<u32> {
        self.inner.gpu_utilization
    }
    #[getter]
    fn memory_utilization(&self) -> Option<u32> {
        self.inner.memory_utilization
    }
    #[getter]
    fn sm_clock_mhz(&self) -> Option<u32> {
        self.inner.sm_clock_mhz
    }
    #[getter]
    fn energy_millijoules(&self) -> Option<u64> {
        self.inner.energy_millijoules
    }
    #[getter]
    fn throttle_reasons(&self) -> Option<Vec<(String, String)>> {
        self.inner.throttle_reasons.as_ref().map(|reasons| {
            reasons
                .iter()
                .map(|r| (r.name.clone(), r.cause.clone()))
                .collect()
        })
    }
    #[getter]
    fn memory_total_bytes(&self) -> Option<u64> {
        self.inner.memory_total_bytes
    }
    #[getter]
    fn memory_free_bytes(&self) -> Option<u64> {
        self.inner.memory_free_bytes
    }
    #[getter]
    fn memory_used_bytes(&self) -> Option<u64> {
        self.inner.memory_used_bytes
    }
    #[getter]
    fn compute_process_count(&self) -> usize {
        self.inner.compute_process_count
    }
    #[getter]
    fn processes(&self) -> Vec<PythonCardProcess> {
        self.inner
            .processes
            .iter()
            .cloned()
            .map(PythonCardProcess::from)
            .collect()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let encoded = serde_json::to_string(&self.inner)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(py.import("json")?.call_method1("loads", (encoded,))?.unbind())
    }
    fn __repr__(&self) -> String {
        format!(
            "CardSample(name={:?}, utilization={:?}%, power={:?}W, temp={:?}C, processes={})",
            self.inner.name,
            self.inner.gpu_utilization,
            self.inner.power_draw_watts,
            self.inner.temperature_celsius,
            self.inner.processes.len()
        )
    }
}

/// Returns gpu-switch's latest cached NVML sample without issuing a new driver query.
#[pyfunction]
#[pyo3(signature = (*, socket="/run/gpu-switch/host.sock", timeout=5.0))]
fn card_snapshot(py: Python<'_>, socket: &str, timeout: f64) -> PyResult<PythonCardSample> {
    let limit = card_timeout(timeout)?;
    let path = PathBuf::from(socket);
    let sample = py
        .detach(|| crate::client::card_snapshot(&path, limit))
        .map_err(|error| card_raised(py, "card_snapshot", error, None))?;
    Ok(PythonCardSample { inner: sample })
}

/// Persistent subscription to gpu-switch's card telemetry stream (`WatchCard`). Holding one keeps the daemon
/// at its active sampling rate while adding no driver queries of its own; closing it releases that claim.
#[pyclass(name = "CardWatcher", module = "gpu_queue._native", weakref)]
struct PythonCardWatcher {
    stream: Option<CardStream>,
    owner: u32,
}

#[pymethods]
impl PythonCardWatcher {
    #[new]
    #[pyo3(signature = (*, socket="/run/gpu-switch/host.sock", timeout=5.0))]
    fn new(py: Python<'_>, socket: &str, timeout: f64) -> PyResult<Py<Self>> {
        let limit = card_timeout(timeout)?;
        let path = PathBuf::from(socket);
        let stream = py
            .detach(|| CardStream::connect(&path, limit))
            .map_err(|error| card_raised(py, "watch_card", error, None))?;
        let watcher = Py::new(
            py,
            Self {
                stream: Some(stream),
                owner: std::process::id(),
            },
        )?;
        py.import("gpu_queue._native")?
            .getattr("_card_watchers")?
            .call_method1("add", (&watcher,))?;
        Ok(watcher)
    }

    #[pyo3(signature = (timeout=None))]
    fn next(&mut self, py: Python<'_>, timeout: Option<f64>) -> PyResult<PythonCardSample> {
        let limit = timeout.map(card_timeout).transpose()?;
        let Some(stream) = self.stream.as_mut() else {
            return Err(PyRuntimeError::new_err("CardWatcher is closed"));
        };
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while watching card".into())
                }
            })
        };
        let result = py.detach(|| stream.next_sample(limit, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        let sample = result.map_err(|error| card_raised(py, "watch_card", error, interrupted))?;
        Ok(PythonCardSample { inner: sample })
    }

    fn close(&mut self) {
        self.stream = None;
    }

    fn inherited_close(&mut self) {
        if self.owner != std::process::id() {
            self.stream = None;
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<PythonCardSample> {
        if self.stream.is_none() {
            return Err(PyStopIteration::new_err(()));
        }
        self.next(py, None)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close();
        false
    }
}

fn py_json<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(value).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    py.import("json")?.call_method1("loads", (text,))
}

/// Subscribe a T3 thread to direct completion notification for one or more jobs (or a cluster)
/// without keeping any waiter process alive.
#[pyfunction]
#[pyo3(signature = (job_ids=vec![], *, cluster=None, thread_id=None, message=None, fail_fast=false, socket="/run/gpu-switch/host.sock"))]
fn notify_on_complete<'py>(
    py: Python<'py>,
    job_ids: Vec<u64>,
    cluster: Option<String>,
    thread_id: Option<String>,
    message: Option<String>,
    fail_fast: bool,
    socket: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let thread_id = thread_id.or_else(|| {
        crate::agent_detect::detect_client_agent_id()
            .filter(|id| id.starts_with(crate::agent_detect::T3_PREFIX))
    });
    let path = PathBuf::from(socket);
    let req = Request::WatchNotify {
        ids: job_ids,
        cluster,
        thread_id,
        message,
        fail_fast,
    };
    let reply = py
        .detach(|| crate::client::request(&path, &req).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    let watch = reply
        .notify_watch
        .ok_or_else(|| PyRuntimeError::new_err("reply missing notify_watch"))?;
    py_json(py, &watch)
}

/// Begin a host-restart drain: freeze admissions, persist queued work to durable disk, and signal
/// active GPU processes with `ShutdownKind::Restart`.
#[pyfunction]
#[pyo3(signature = (*, grace_secs=120.0, reason=None, checkpoint_dir=None, notify_thread=None, socket="/run/gpu-switch/host.sock"))]
fn prepare_restart<'py>(
    py: Python<'py>,
    grace_secs: f64,
    reason: Option<String>,
    checkpoint_dir: Option<String>,
    notify_thread: Option<String>,
    socket: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let path = PathBuf::from(socket);
    let req = Request::PrepareRestart {
        grace_secs: Some(grace_secs),
        reason,
        checkpoint_dir,
        notify_thread,
    };
    let reply = py
        .detach(|| crate::client::request(&path, &req).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    let drain = reply
        .restart_drain
        .ok_or_else(|| PyRuntimeError::new_err("reply missing restart_drain"))?;
    py_json(py, &drain)
}

/// Abort an active host-restart drain and reopen GPU admissions.
#[pyfunction]
#[pyo3(signature = (*, socket="/run/gpu-switch/host.sock"))]
fn cancel_restart(py: Python<'_>, socket: &str) -> PyResult<String> {
    let path = PathBuf::from(socket);
    let reply = py
        .detach(|| crate::client::request(&path, &Request::CancelRestart).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    Ok(reply.message.unwrap_or_else(|| "restart drain cancelled".into()))
}

/// Save deferred GPU work to durable disk (`state_dir/pending_work.json`) with zero live process.
#[pyfunction]
#[pyo3(signature = (cmd, *, mode="exclusive", vram=0, category="other", priority=None, label="", expected_runtime_secs=None, cwd=None, checkpoint_path=None, metadata=None, notify_on_complete=true, notify_message=None, notify_thread=None, cluster=None, agent=None, execution_target=None, opsec=None, self_leased=false, socket="/run/gpu-switch/host.sock"))]
#[allow(clippy::too_many_arguments)]
fn defer_work<'py>(
    py: Python<'py>,
    cmd: Vec<String>,
    mode: &str,
    vram: u64,
    category: &str,
    priority: Option<&Bound<'py, PyAny>>,
    label: &str,
    expected_runtime_secs: Option<i64>,
    cwd: Option<String>,
    checkpoint_path: Option<String>,
    metadata: Option<&Bound<'py, PyAny>>,
    notify_on_complete: bool,
    notify_message: Option<String>,
    notify_thread: Option<String>,
    cluster: Option<String>,
    agent: Option<String>,
    execution_target: Option<&Bound<'py, PyAny>>,
    opsec: Option<bool>,
    self_leased: bool,
    socket: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (priority, max_priority) = parse_py_priority(priority)?;
    let execution_target = parse_py_execution_target(py, execution_target, opsec, false)?;
    let category = Category::parse(category)
        .ok_or_else(|| PyValueError::new_err("unknown GPU task category"))?;
    let mode = match mode {
        "exclusive" => Mode::Exclusive,
        "shared" => Mode::Shared,
        _ => return Err(PyValueError::new_err("mode must be exclusive or shared")),
    };
    let resume_meta = match metadata {
        Some(obj) if !obj.is_none() => {
            let text: String = py
                .import("json")?
                .call_method1("dumps", (obj,))
                .map_err(|_| PyValueError::new_err("metadata must be JSON-serializable"))?
                .extract()?;
            Some(
                serde_json::from_str::<serde_json::Value>(&text)
                    .map_err(|e| PyValueError::new_err(format!("invalid metadata: {e}")))?,
            )
        }
        _ => None,
    };
    let agent_id = agent.or_else(crate::agent_detect::detect_client_agent_id);
    let cwd = cwd.unwrap_or_else(|| {
        std::env::current_dir()
            .map(|d| d.display().to_string())
            .unwrap_or_default()
    });
    let spec = JobSpec {
        mode,
        vram,
        category,
        cooperative: false,
        priority,
        max_priority,
        max_runtime_secs: None,
        expected_runtime_secs,
        watchdog: WatchdogPolicy::Standard,
        share: None,
        turn_secs: None,
        idle_only: false,
        idle_dwell_secs: None,
        prepare_lead_secs: None,
        startup: None,
        host_memory_bytes: None,
        agent_id,
        identity: None,
        cluster,
        mean_power_alert_watts: None,
        mean_usage_alert_percent: None,
        execution_target,
        notify_on_complete,
        notify_message,
        kill_grace_secs: None,
        work_id: None,
    };
    spec.validate().map_err(PyValueError::new_err)?;
    let req = Request::DeferWork(DeferWorkRequest {
        label: (!label.is_empty()).then(|| label.to_string()),
        cmd,
        cwd,
        spec,
        checkpoint_path,
        resume_meta,
        notify_thread,
        self_leased,
    });
    let path = PathBuf::from(socket);
    let reply = py
        .detach(|| crate::client::request(&path, &req).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    let view = reply
        .claimed_work
        .ok_or_else(|| PyRuntimeError::new_err("reply missing deferred work"))?;
    py_json(py, &view)
}

/// List caller's own saved/deferred/checkpointed work items persisted in `state_dir/pending_work.json`.
#[pyfunction]
#[pyo3(signature = (*, socket="/run/gpu-switch/host.sock"))]
fn pending_work<'py>(py: Python<'py>, socket: &str) -> PyResult<Bound<'py, PyAny>> {
    let path = PathBuf::from(socket);
    let reply = py
        .detach(|| crate::client::request(&path, &Request::ListPendingWork).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    py_json(py, &reply.pending_work.unwrap_or_default())
}

/// Claim one saved/ready `PendingWork` item for execution under caller's UID/env.
#[pyfunction]
#[pyo3(signature = (work_id, *, socket="/run/gpu-switch/host.sock"))]
fn claim_pending_work<'py>(
    py: Python<'py>,
    work_id: String,
    socket: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let path = PathBuf::from(socket);
    let req = Request::ClaimPendingWork { work_id };
    let reply = py
        .detach(|| crate::client::request(&path, &req).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    let view = reply
        .claimed_work
        .ok_or_else(|| PyRuntimeError::new_err("reply missing claimed_work"))?;
    py_json(py, &view)
}

/// Cancel and remove one saved `PendingWork` item belonging to the caller.
#[pyfunction]
#[pyo3(signature = (work_id, *, socket="/run/gpu-switch/host.sock"))]
fn cancel_pending_work<'py>(
    py: Python<'py>,
    work_id: String,
    socket: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let path = PathBuf::from(socket);
    let req = Request::CancelPendingWork { work_id };
    let reply = py
        .detach(|| crate::client::request(&path, &req).and_then(crate::client::checked))
        .map_err(PyRuntimeError::new_err)?;
    let view = reply
        .claimed_work
        .ok_or_else(|| PyRuntimeError::new_err("reply missing cancelled work"))?;
    py_json(py, &view)
}

#[pymodule]
fn _native(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::compiler::python::register(py, module)?;
    module.add_class::<PythonLease>()?;
    module.add_class::<PythonPlace>()?;
    module.add_class::<PythonPlaceWaiter>()?;
    module.add_class::<PythonHandover>()?;
    module.add_class::<PythonOutage>()?;
    module.add_class::<PythonCardProcess>()?;
    module.add_class::<PythonCardSample>()?;
    module.add_class::<PythonCardWatcher>()?;
    module.add("GpuLeaseInterrupted", py.get_type::<GpuLeaseInterrupted>())?;
    let unavailable = py.get_type::<AuthorityUnavailable>();
    // Every outage names its source and operation; one raised without them (a place's) names neither.
    unavailable.setattr("source", py.None())?;
    unavailable.setattr("operation", py.None())?;
    module.add("AuthorityUnavailable", unavailable)?;
    module.add("PlaceLost", py.get_type::<PlaceLost>())?;
    module.add_function(wrap_pyfunction!(_interrupt, module)?)?;
    module.add_function(wrap_pyfunction!(place_handover, module)?)?;
    module.add_function(wrap_pyfunction!(transfer_place, module)?)?;
    module.add_function(wrap_pyfunction!(inherited_place, module)?)?;
    module.add_function(wrap_pyfunction!(acquire_place, module)?)?;
    module.add_function(wrap_pyfunction!(card_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(notify_on_complete, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_restart, module)?)?;
    module.add_function(wrap_pyfunction!(cancel_restart, module)?)?;
    module.add_function(wrap_pyfunction!(defer_work, module)?)?;
    module.add_function(wrap_pyfunction!(pending_work, module)?)?;
    module.add_function(wrap_pyfunction!(claim_pending_work, module)?)?;
    module.add_function(wrap_pyfunction!(cancel_pending_work, module)?)?;
    module.add("RESTART_EXIT", RESTART_EXIT)?;
    // A package build names its executables; a development build has none to name.
    let executables = pyo3::types::PyDict::new(py);
    if let Some(bin) = option_env!("GPU_QUEUE_BIN") {
        for name in EXECUTABLES {
            executables.set_item(name, PathBuf::from(bin).join(name))?;
        }
    }
    module.add("EXECUTABLES", executables)?;
    module.add("DEVICE_LOSS_NONE", crate::protocol::DeviceLossReport::None.text())?;
    module.add(
        "_leases",
        py.import("weakref")?.getattr("WeakSet")?.call0()?,
    )?;
    module.add(
        "_places",
        py.import("weakref")?.getattr("WeakSet")?.call0()?,
    )?;
    module.add(
        "_card_watchers",
        py.import("weakref")?.getattr("WeakSet")?.call0()?,
    )?;
    module.add(
        "_place_waiters",
        py.import("weakref")?.getattr("WeakSet")?.call0()?,
    )?;
    module.add(
        "_claim_waiters",
        py.import("weakref")?.getattr("WeakSet")?.call0()?,
    )?;
    module.add_function(wrap_pyfunction!(_after_fork, module)?)?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("after_in_child", module.getattr("_after_fork")?)?;
    py.import("os")?
        .call_method("register_at_fork", (), Some(&kwargs))?;
    Ok(())
}

#[pyfunction]
fn _after_fork(py: Python<'_>) -> PyResult<()> {
    let native = py.import("gpu_queue._native")?;
    for lease in native.getattr("_leases")?.try_iter()? {
        lease?.call_method0("inherited_close")?;
    }
    for place in native.getattr("_places")?.try_iter()? {
        place?.call_method0("inherited_close")?;
    }
    for watcher in native.getattr("_card_watchers")?.try_iter()? {
        watcher?.call_method0("inherited_close")?;
    }
    for waiter in native.getattr("_place_waiters")?.try_iter()? {
        waiter?.call_method0("inherited_close")?;
    }
    for waiter in native.getattr("_claim_waiters")?.try_iter()? {
        waiter?.call_method0("inherited_close")?;
    }
    Ok(())
}
