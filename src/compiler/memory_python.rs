//! PyO3 owns a native RAM claim handle, never the admission policy.
use super::{
    client::{CancelToken, Client},
    memory_client::{
        Handover, HostClaimMux, HostExclusivity, HostMemoryClaim, HostMemoryProtection,
        ProtectionHandover, LARGE_REQUEST,
    },
    model::Purpose,
    party,
    python::{answered, raised, runtime, PythonCancel},
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn parse_purpose(purpose: Option<&str>) -> PyResult<Option<Purpose>> {
    match purpose {
        None => Ok(None),
        Some("gpu_place") => Ok(Some(Purpose::GpuPlace)),
        Some("host_only") => Ok(Some(Purpose::HostOnly)),
        Some(other) => Err(PyValueError::new_err(format!(
            "unknown host memory claim purpose {other:?}; expected 'gpu_place' or 'host_only'"
        ))),
    }
}

/// A pending claim stays queued until granted or its owner is interrupted.
#[pyclass(name = "HostMemoryClaim", module = "gpu_queue._native")]
pub struct PythonMemory {
    claim: HostMemoryClaim,
}
#[pymethods]
impl PythonMemory {
    #[new]
    #[pyo3(signature=(*,memory_bytes,state_dir=None,label="",priority=0,purpose=None,gpu_place_handle=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        memory_bytes: u64,
        state_dir: Option<String>,
        label: &str,
        priority: i64,
        purpose: Option<&str>,
        gpu_place_handle: Option<String>,
    ) -> PyResult<Self> {
        let priority = party::bounded(priority).map_err(PyValueError::new_err)?;
        let purpose = parse_purpose(purpose)?;
        let state = state_dir.map_or_else(super::default_state, std::path::PathBuf::from);
        let client = Client::new(&state).map_err(|failure| raised(py, failure))?;
        let claim = HostMemoryClaim::new(client, memory_bytes, label.into(), priority, purpose)
            .map_err(PyValueError::new_err)?
            .with_gpu_place_handle(gpu_place_handle);
        Ok(Self { claim })
    }
    /// The granted claim a `host-claim` front-end handed to this process through `HOST_MEMORY_CLAIM`.
    #[staticmethod]
    fn inherited(py: Python<'_>) -> PyResult<Self> {
        let handover = Handover::of_environment().map_err(PyValueError::new_err)?;
        let runtime = runtime()?;
        let claim = py.detach(|| runtime.block_on(answered(HostMemoryClaim::inherited(&handover))))?;
        Ok(Self { claim })
    }
    /// Gives the claim to `pid`, a live descendant that owns no claim; this process holds it no longer.
    fn transfer(&mut self, py: Python<'_>, pid: u32) -> PyResult<()> {
        let runtime = runtime()?;
        let claim = &mut self.claim;
        py.detach(|| runtime.block_on(answered(claim.transfer(pid))))
    }
    #[getter]
    fn memory_bytes(&self) -> u64 {
        self.claim.memory_bytes()
    }
    #[getter]
    fn claim_id(&self) -> &str {
        self.claim.id()
    }
    /// Registers the claim and waits for its grant. Cancelling `token` ends the registration or the wait
    /// locally with CancelledError.
    fn acquire(&mut self, py: Python<'_>, token: &Bound<'_, PythonCancel>) -> PyResult<()> {
        self.acquired(py, &token.get().latch())
    }
    fn track_worker(&self, py: Python<'_>, pid: u32) -> PyResult<()> {
        let runtime = runtime()?;
        py.detach(|| runtime.block_on(self.claim.track_worker(pid)))
            .map_err(|failure| raised(py, failure))
    }
    /// Monotonically shrinks this granted claim's active reservation to its live allocated memory plus
    /// `headroom_bytes` (default 512 MiB), freeing unused reservation immediately while keeping `memory_bytes`
    /// unchanged.
    #[pyo3(signature=(headroom_bytes=512 * 1024 * 1024))]
    fn settle(&self, py: Python<'_>, headroom_bytes: u64) -> PyResult<Py<PyAny>> {
        let runtime = runtime()?;
        let answer = py
            .detach(|| runtime.block_on(self.claim.settle(headroom_bytes)))
            .map_err(|failure| raised(py, failure))?;
        super::python::json_object(py, answer)
    }
    /// Returns what admission observed of the claim, or None for a claim never registered.
    fn release(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let runtime = runtime()?;
        py.detach(|| runtime.block_on(self.claim.release()))
            .map_err(|failure| raised(py, failure))?
            .map(|answer| super::python::json_object(py, answer))
            .transpose()
    }
    /// Acquires with a token of its own that nothing cancels.
    fn __enter__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.acquired(py, &CancelToken::new())?;
        Ok(slf)
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.release(py)?;
        Ok(false)
    }
}
impl PythonMemory {
    /// Registration and the wait for the grant, both ended by `cancel`. Any failure releases the claim within
    /// its cleanup deadline and raises the original error.
    fn acquired(&mut self, py: Python<'_>, cancel: &CancelToken) -> PyResult<()> {
        let runtime = runtime()?;
        let claim = &mut self.claim;
        let registered = py.detach(|| runtime.block_on(answered(cancel.or_cancelled(claim.register()))));
        let result = registered
            .and_then(|status| super::python::warn_each(py, &status["warnings"]))
            .and_then(|()| py.detach(|| runtime.block_on(answered(claim.acquire(cancel)))));
        if result.is_err() {
            let _ = py.detach(|| runtime.block_on(claim.release()));
        }
        result
    }
}
/// This process's protection from the host running out of memory: it reserves nothing and is answered at once.
/// While it lives the compile service ends its own compiles before available memory runs out. It ends at
/// `release` or when this process exits.
#[pyclass(name = "HostMemoryProtection", module = "gpu_queue._native")]
pub struct PythonProtection {
    protection: HostMemoryProtection,
}
#[pymethods]
impl PythonProtection {
    #[new]
    #[pyo3(signature=(*,label="",state_dir=None))]
    fn new(py: Python<'_>, label: &str, state_dir: Option<String>) -> PyResult<Self> {
        let state = state_dir.map_or_else(super::default_state, std::path::PathBuf::from);
        let protection = HostMemoryProtection::new(&state, label.into()).map_err(|failure| raised(py, failure))?;
        Ok(Self { protection })
    }
    /// The protection a `host-claim --protect` front-end handed to this process through `HOST_MEMORY_PROTECTION`.
    #[staticmethod]
    fn inherited(py: Python<'_>) -> PyResult<Self> {
        let handover = ProtectionHandover::of_environment().map_err(PyValueError::new_err)?;
        let runtime = runtime()?;
        let protection = py.detach(|| runtime.block_on(answered(HostMemoryProtection::inherited(&handover))))?;
        Ok(Self { protection })
    }
    #[getter]
    fn protection_id(&self) -> &str {
        self.protection.id()
    }
    /// Registers the protection; returns its status.
    fn protect(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let runtime = runtime()?;
        let protection = &mut self.protection;
        let status = py.detach(|| runtime.block_on(answered(protection.protect())))?;
        super::python::json_object(py, status)
    }
    fn release(&mut self, py: Python<'_>) -> PyResult<()> {
        let runtime = runtime()?;
        let protection = &mut self.protection;
        py.detach(|| runtime.block_on(protection.release())).map_err(|failure| raised(py, failure))
    }
    fn __enter__<'py>(mut slf: PyRefMut<'py, Self>, py: Python<'py>) -> PyResult<PyRefMut<'py, Self>> {
        slf.protect(py)?;
        Ok(slf)
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.release(py)?;
        Ok(false)
    }
}
/// Short-lived host-exclusive window for host-bound exclusive GPU timing checks: while held, the compile service
/// starts no new compiles or host-memory grants, freezes running compile cells (or stops unconfined compiles), and
/// pauses other granted host-memory claim trees. Ends on `release`, owner exit, or `max_secs`.
#[pyclass(name = "HostExclusivity", module = "gpu_queue._native")]
pub struct PythonExclusivity {
    exclusivity: HostExclusivity,
}
#[pymethods]
impl PythonExclusivity {
    #[new]
    #[pyo3(signature=(*,label="",max_secs=super::exclusivity::MAX_HOLD_SECS,state_dir=None))]
    fn new(py: Python<'_>, label: &str, max_secs: f64, state_dir: Option<String>) -> PyResult<Self> {
        let state = state_dir.map_or_else(super::default_state, std::path::PathBuf::from);
        let exclusivity = HostExclusivity::new(&state, label.into(), max_secs).map_err(|failure| raised(py, failure))?;
        Ok(Self { exclusivity })
    }
    #[getter]
    fn exclusivity_id(&self) -> &str {
        self.exclusivity.id()
    }
    /// Acquires host exclusivity, waiting if another process currently holds it; cancels with `token`.
    fn acquire(&mut self, py: Python<'_>, token: &Bound<'_, PythonCancel>) -> PyResult<Py<PyAny>> {
        let runtime = runtime()?;
        let exclusivity = &mut self.exclusivity;
        let latch = token.get().latch();
        let status = py.detach(|| runtime.block_on(answered(exclusivity.acquire(&latch))))?;
        super::python::json_object(py, status)
    }
    fn release(&mut self, py: Python<'_>) -> PyResult<()> {
        let runtime = runtime()?;
        let exclusivity = &mut self.exclusivity;
        py.detach(|| runtime.block_on(exclusivity.release())).map_err(|failure| raised(py, failure))
    }
    fn __enter__<'py>(mut slf: PyRefMut<'py, Self>, py: Python<'py>) -> PyResult<PyRefMut<'py, Self>> {
        let runtime = runtime()?;
        let exclusivity = &mut slf.exclusivity;
        let cancel = CancelToken::new();
        py.detach(|| runtime.block_on(answered(exclusivity.acquire(&cancel))))?;
        Ok(slf)
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.release(py)?;
        Ok(false)
    }
}
/// Multiplexed waiter holding many pending or granted-handoff host memory claims over one
/// `compile-queue` `host_memory_mux` connection.
#[pyclass(name = "HostClaimWaiter", module = "gpu_queue._native", weakref)]
pub struct PythonClaimWaiter {
    mux: Option<HostClaimMux>,
    owner: u32,
}

#[pymethods]
impl PythonClaimWaiter {
    #[new]
    #[pyo3(signature=(*, state_dir=None))]
    fn new(py: Python<'_>, state_dir: Option<String>) -> PyResult<Py<Self>> {
        let state = state_dir.map_or_else(super::default_state, std::path::PathBuf::from);
        let mux = py
            .detach(|| HostClaimMux::connect(&state))
            .map_err(|failure| raised(py, failure))?;
        let waiter = Py::new(
            py,
            Self {
                mux: Some(mux),
                owner: std::process::id(),
            },
        )?;
        py.import("gpu_queue._native")?
            .getattr("_claim_waiters")?
            .call_method1("add", (&waiter,))?;
        Ok(waiter)
    }

    #[pyo3(signature=(*, memory_bytes, label="", priority=0, purpose=None, gpu_place_handle=None, claim_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn register(
        &mut self,
        py: Python<'_>,
        memory_bytes: u64,
        label: &str,
        priority: i64,
        purpose: Option<&str>,
        gpu_place_handle: Option<&str>,
        claim_id: Option<String>,
    ) -> PyResult<String> {
        if memory_bytes == 0 {
            return Err(PyValueError::new_err(
                "host memory claim must be positive bytes",
            ));
        }
        let priority = party::bounded(priority).map_err(PyValueError::new_err)?;
        let purpose = parse_purpose(purpose)?;
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("HostClaimWaiter is closed"));
        };
        py.detach(|| {
            mux.register(
                claim_id,
                memory_bytes,
                label,
                priority,
                purpose,
                gpu_place_handle,
            )
        })
        .map_err(|failure| raised(py, failure))
    }

    fn cancel(&mut self, py: Python<'_>, claim_id: &str) -> PyResult<()> {
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("HostClaimWaiter is closed"));
        };
        py.detach(|| mux.cancel(claim_id))
            .map_err(|failure| raised(py, failure))
    }

    #[pyo3(signature=(token=None, *, timeout=None))]
    fn next_event(
        &mut self,
        py: Python<'_>,
        token: Option<&Bound<'_, PythonCancel>>,
        timeout: Option<f64>,
    ) -> PyResult<Option<Py<PyAny>>> {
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
        let latch = token.map(|token| token.get().latch());
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("HostClaimWaiter is closed"));
        };
        let interruption = Arc::new(Mutex::new(None));
        let caught = interruption.clone();
        let check = move || {
            Python::attach(|py| match py.check_signals() {
                Ok(()) => Ok(()),
                Err(error) => {
                    *caught.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    Err("Python interrupted while waiting for claim event".into())
                }
            })
        };
        let result = py.detach(|| mux.next_event(latch.as_ref(), limit, &check));
        let interrupted = interruption.lock().unwrap_or_else(|e| e.into_inner()).take();
        let event = match result {
            Ok(event) => event,
            Err(failure) => {
                if let Some(error) = interrupted {
                    return Err(error);
                }
                return Err(raised(py, failure));
            }
        };
        event
            .map(|value| super::python::json_object(py, value))
            .transpose()
    }

    fn transfer(&mut self, py: Python<'_>, claim_id: &str, pid: u32) -> PyResult<String> {
        let Some(mux) = self.mux.as_mut() else {
            return Err(PyRuntimeError::new_err("HostClaimWaiter is closed"));
        };
        let handover = py
            .detach(|| mux.transfer(claim_id, pid))
            .map_err(|failure| raised(py, failure))?;
        serde_json::to_string(&handover).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn fd(&self) -> PyResult<i32> {
        self.mux
            .as_ref()
            .map(HostClaimMux::fd)
            .ok_or_else(|| PyRuntimeError::new_err("HostClaimWaiter is closed"))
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

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("LARGE_REQUEST", LARGE_REQUEST)?;
    module.add_class::<PythonMemory>()?;
    module.add_class::<PythonProtection>()?;
    module.add_class::<PythonExclusivity>()?;
    module.add_class::<PythonClaimWaiter>()
}
