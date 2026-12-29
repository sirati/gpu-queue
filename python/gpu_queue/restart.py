"""PyTorch host-restart checkpoint save and load API integrated with gpu-switch.

When ``gpu-run prepare-restart`` (or :func:`gpu_queue.prepare_restart`) drains a host for reboot,
``gpu-switch`` freezes new admissions, persists queued jobs to durable disk, and sends active
GPU processes a typed ``ShutdownKind::Restart`` request.

Save side (active job):
    - :func:`save_torch_restart_checkpoint`: atomically writes models, optimizers, schedulers,
      GradScalers, Python/NumPy/PyTorch CPU+CUDA RNG states, and arbitrary training state to
      ``state.pt`` + ``manifest.json`` (SHA-256 verified), calls ``lease.report_checkpoint(...)``
      so ``gpu-switch`` persists the resume record in ``state_dir/pending_work.json``, and frees
      cached CUDA memory.
    - :class:`TorchRestartCheckpoint`: context manager and boundary helper supporting both
      ``yields="boundary"`` (``ckpt.save_if_restart_requested(extra=...)``) and
      ``yields="interrupt"`` (catches ``GpuLeaseInterrupted`` when ``exc.is_restart`` is true,
      saves automatically, reports to ``gpu-switch``, and exits with :data:`RESTART_EXIT` = 77).

Load side (resumed job after restart):
    - :func:`pending_restart_checkpoint`: resolves explicit path or ``$GPU_QUEUE_CHECKPOINT_PATH``
      / ``$GPU_QUEUE_RESUME_FILE`` injected by ``gpu-run resume``.
    - :func:`load_torch_restart_checkpoint`: verifies SHA-256 against ``manifest.json``, loads
      ``state.pt``, restores models, optimizers, schedulers, scalers, and RNG states, and returns
      :class:`RestoredCheckpoint` (or ``None`` on a fresh run).
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    from ._native import GpuLeaseInterrupted, RESTART_EXIT
except Exception:  # pragma: no cover - fallback for pure-Python import without compiled ext
    GpuLeaseInterrupted = KeyboardInterrupt  # type: ignore[assignment,misc]
    RESTART_EXIT = 77

CHECKPOINT_PATH_ENV = "GPU_QUEUE_CHECKPOINT_PATH"
RESUME_FILE_ENV = "GPU_QUEUE_RESUME_FILE"
RESUME_META_ENV = "GPU_QUEUE_RESUME_META"
WORK_ID_ENV = "GPU_QUEUE_WORK_ID"
CHECKPOINT_DIR_ENV = "GPU_QUEUE_CHECKPOINT_DIR"
RUNNER_RESTART_FILE_ENV = "GPU_QUEUE_RESTART_FILE"
RUNNER_RESTART_SAVED_FILE_ENV = "GPU_QUEUE_RESTART_SAVED_FILE"

FORMAT_VERSION = 1


@dataclasses.dataclass(frozen=True)
class SavedCheckpoint:
    """Receipt returned after atomically saving a PyTorch restart checkpoint to disk."""

    checkpoint_dir: Path
    manifest_path: Path
    state_path: Path
    sha256: str
    size_bytes: int
    work_id: str | None = None
    pending_work: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True)
class RestoredCheckpoint:
    """Result returned by :func:`load_torch_restart_checkpoint` when resuming from disk."""

    manifest_path: Path | None
    state_path: Path
    extra: dict[str, Any]
    manifest: dict[str, Any]
    work_id: str | None = None
    restored_keys: dict[str, list[str]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class RestartNotice:
    """Normalized view of an incoming host-restart request (from a Lease or gpu-run runner)."""

    reason: str
    deadline: float | None = None
    checkpoint_dir: str | None = None
    request_id: str | None = None
    saved_report_path: str | None = None


def _import_torch() -> Any:
    import torch  # type: ignore[import-not-found]

    return torch


def _unwrap_module(obj: Any) -> Any:
    """Unwrap torch.compile (_orig_mod) and DDP/DataParallel (.module) wrappers cleanly."""
    cur = obj
    for _ in range(8):
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and hasattr(cur.module, "state_dict"):
            cur = cur.module
        else:
            break
    return cur


def _normalize_named(
    items: Any,
    *,
    unwrap: bool = False,
) -> dict[str, Any]:
    if items is None:
        return {}
    if isinstance(items, Mapping):
        out: dict[str, Any] = {}
        for k, v in items.items():
            if v is not None:
                out[str(k)] = _unwrap_module(v) if unwrap else v
        return out
    return {"default": _unwrap_module(items) if unwrap else items}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _unwrap_lease(lease: Any) -> Any:
    """Unwrap an ml-project wrapper lease (e.g. tools._gpu_lease.Lease) to its native gpu_queue.Lease."""
    if lease is None:
        return None
    inner = getattr(lease, "native", None)
    return inner if inner is not None else lease


def _default_checkpoint_dir(lease: Any = None, hint: str | Path | None = None) -> Path:
    native = _unwrap_lease(lease)
    if hint is not None and str(hint).strip():
        return Path(hint).expanduser()
    env_dir = os.environ.get(CHECKPOINT_DIR_ENV, "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
    else:
        state_home = os.environ.get("XDG_STATE_HOME", "").strip()
        base = (
            Path(state_home).expanduser()
            if state_home
            else Path.home() / ".local" / "state"
        ) / "gpu-run" / "restart-checkpoints"
    handle = getattr(native, "handle", None) or getattr(lease, "handle", None) or f"pid-{os.getpid()}"
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return base / f"{handle}-{stamp}"


def _cuda_initialized(torch_mod: Any) -> bool:
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return False
    is_avail = getattr(cuda, "is_available", None)
    is_init = getattr(cuda, "is_initialized", None)
    try:
        return bool(is_avail and is_avail() and is_init and is_init())
    except Exception:
        return False


def _capture_rng_state(torch_mod: Any) -> dict[str, Any]:
    rng: dict[str, Any] = {
        "python": random.getstate(),
    }
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and hasattr(np_mod, "random"):
        try:
            rng["numpy"] = np_mod.random.get_state()
        except Exception:
            pass
    if hasattr(torch_mod, "get_rng_state"):
        rng["torch_cpu"] = torch_mod.get_rng_state()
    if _cuda_initialized(torch_mod) and hasattr(torch_mod.cuda, "get_rng_state_all"):
        rng["torch_cuda"] = torch_mod.cuda.get_rng_state_all()
    return rng


def _restore_rng_state(torch_mod: Any, rng: Mapping[str, Any]) -> None:
    if "python" in rng and rng["python"] is not None:
        random.setstate(rng["python"])
    if "numpy" in rng and rng["numpy"] is not None:
        try:
            import numpy as np  # type: ignore[import-not-found]

            np.random.set_state(rng["numpy"])
        except Exception:
            pass
    if "torch_cpu" in rng and rng["torch_cpu"] is not None and hasattr(torch_mod, "set_rng_state"):
        cpu_state = rng["torch_cpu"]
        if hasattr(cpu_state, "to"):
            cpu_state = cpu_state.to(dtype=torch_mod.uint8, device="cpu")
        torch_mod.set_rng_state(cpu_state)
    if "torch_cuda" in rng and rng["torch_cuda"] is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and getattr(cuda, "is_available", lambda: False)():
            states = rng["torch_cuda"]
            try:
                count = int(cuda.device_count())
            except Exception:
                count = 0
            if count > 0 and isinstance(states, Sequence) and len(states) >= count:
                normalized = [
                    s.to(dtype=torch_mod.uint8, device="cpu") if hasattr(s, "to") else s
                    for s in states[:count]
                ]
                cuda.set_rng_state_all(normalized)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return repr(value)


def _default_resume_cmd() -> list[str]:
    if sys.argv and sys.argv[0]:
        return [sys.executable, *sys.argv]
    return [sys.executable]


def save_torch_restart_checkpoint(
    checkpoint_dir: str | Path | None = None,
    *,
    models: Any = None,
    optimizers: Any = None,
    schedulers: Any = None,
    scalers: Any = None,
    extra: Mapping[str, Any] | None = None,
    include_rng: bool = True,
    lease: Any = None,
    resume_cmd: Sequence[str] | None = None,
    cwd: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    self_leased: bool = False,
    release_vram: bool = True,
    report_to_switch: bool = True,
    saved_report_path: str | Path | None = None,
) -> SavedCheckpoint:
    """Atomically save a PyTorch restart checkpoint and register it with ``gpu-switch``.

    Parameters
    ----------
    checkpoint_dir:
        Target directory for ``state.pt`` and ``manifest.json``. If omitted, defaults to
        ``$GPU_QUEUE_CHECKPOINT_DIR`` or ``$XDG_STATE_HOME/gpu-run/restart-checkpoints/<handle>-<ts>``.
    models, optimizers, schedulers, scalers:
        Single PyTorch object or ``dict[str, obj]`` implementing ``state_dict()``. DDP and
        ``torch.compile`` wrappers on models are unwrapped automatically.
    extra:
        Arbitrary training metadata/scalars/state dict (e.g. ``{"step": 4200, "epoch": 3}``).
    include_rng:
        Capture Python, NumPy (if imported), PyTorch CPU, and PyTorch CUDA RNG states.
    lease:
        Optional active :class:`gpu_queue.Lease`. When provided and ``report_to_switch=True``,
        calls ``lease.report_checkpoint(...)`` so ``gpu-switch`` saves the resume record into
        durable ``state_dir/pending_work.json``.
    resume_cmd:
        Command vector ``gpu-run resume`` should execute after restart (defaults to
        ``[sys.executable, *sys.argv]``).
    cwd:
        Working directory for resume (defaults to ``os.getcwd()``).
    metadata:
        Small JSON-serializable summary stored in both ``manifest.json`` and ``pending_work.json``.
    release_vram:
        Call ``gc.collect()`` and ``torch.cuda.empty_cache()`` after saving when CUDA is initialized.
    """
    torch_mod = _import_torch()
    if _cuda_initialized(torch_mod) and hasattr(torch_mod.cuda, "synchronize"):
        torch_mod.cuda.synchronize()

    target_dir = _default_checkpoint_dir(lease=lease, hint=checkpoint_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    state_path = target_dir / "state.pt"
    manifest_path = target_dir / "manifest.json"

    named_models = _normalize_named(models, unwrap=True)
    named_optimizers = _normalize_named(optimizers)
    named_schedulers = _normalize_named(schedulers)
    named_scalers = _normalize_named(scalers)
    extra_dict = dict(extra) if extra is not None else {}

    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "saved_at": time.time(),
        "models": {k: v.state_dict() for k, v in named_models.items()},
        "optimizers": {k: v.state_dict() for k, v in named_optimizers.items()},
        "schedulers": {k: v.state_dict() for k, v in named_schedulers.items()},
        "scalers": {k: v.state_dict() for k, v in named_scalers.items()},
        "extra": extra_dict,
    }
    if include_rng:
        payload["rng"] = _capture_rng_state(torch_mod)

    tmp_state = target_dir / f".state.pt.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        with tmp_state.open("wb") as f:
            torch_mod.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_state, state_path)
        _fsync_dir(target_dir)
    except BaseException:
        try:
            tmp_state.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    digest = _sha256_file(state_path)
    size_bytes = state_path.stat().st_size
    cmd_list = [str(x) for x in (resume_cmd if resume_cmd is not None else _default_resume_cmd())]
    cwd_str = str(Path(cwd).resolve()) if cwd is not None else os.getcwd()
    meta_json = _json_safe(dict(metadata)) if metadata is not None else {}

    native_lease = _unwrap_lease(lease)
    manifest = {
        "format_version": FORMAT_VERSION,
        "saved_at": payload["saved_at"],
        "state_file": state_path.name,
        "sha256": digest,
        "size_bytes": size_bytes,
        "resume_cmd": cmd_list,
        "cwd": cwd_str,
        "job_id": getattr(native_lease, "job_id", None) if native_lease is not None else None,
        "handle": getattr(native_lease, "handle", None) if native_lease is not None else None,
        "torch_version": getattr(torch_mod, "__version__", "unknown"),
        "keys": {
            "models": sorted(named_models.keys()),
            "optimizers": sorted(named_optimizers.keys()),
            "schedulers": sorted(named_schedulers.keys()),
            "scalers": sorted(named_scalers.keys()),
        },
        "has_rng": include_rng,
        "self_leased": bool(self_leased),
        "metadata": meta_json,
    }
    _atomic_write_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    pending_work: dict[str, Any] | None = None
    work_id: str | None = os.environ.get(WORK_ID_ENV) or None
    if report_to_switch:
        if native_lease is not None and hasattr(native_lease, "report_checkpoint"):
            pending_work = native_lease.report_checkpoint(
                str(manifest_path),
                resume_cmd=cmd_list,
                cwd=cwd_str,
                metadata=meta_json or None,
                self_leased=bool(self_leased),
            )
            if isinstance(pending_work, Mapping) and pending_work.get("work_id"):
                work_id = str(pending_work["work_id"])
        else:
            report_file = (
                Path(saved_report_path)
                if saved_report_path is not None
                else (
                    Path(os.environ[RUNNER_RESTART_SAVED_FILE_ENV])
                    if os.environ.get(RUNNER_RESTART_SAVED_FILE_ENV)
                    else None
                )
            )
            if report_file is not None:
                report_payload = {
                    "checkpoint_path": str(manifest_path),
                    "resume_cmd": cmd_list,
                    "cwd": cwd_str,
                    "resume_meta": meta_json or None,
                    "self_leased": bool(self_leased),
                }
                _atomic_write_bytes(
                    report_file,
                    (json.dumps(report_payload) + "\n").encode("utf-8"),
                )

    if release_vram and _cuda_initialized(torch_mod):
        gc.collect()
        if hasattr(torch_mod.cuda, "empty_cache"):
            torch_mod.cuda.empty_cache()

    return SavedCheckpoint(
        checkpoint_dir=target_dir,
        manifest_path=manifest_path,
        state_path=state_path,
        sha256=digest,
        size_bytes=size_bytes,
        work_id=work_id,
        pending_work=pending_work,
    )


def pending_restart_checkpoint(path: str | Path | None = None) -> Path | None:
    """Resolve the checkpoint path to load on startup, or ``None`` if not resuming.

    Checks explicit ``path`` first, then ``$GPU_QUEUE_CHECKPOINT_PATH``, then
    ``$GPU_QUEUE_RESUME_FILE``.
    """
    if path is not None:
        raw = str(path).strip()
        return Path(raw).expanduser() if raw else None
    for env_name in (CHECKPOINT_PATH_ENV, RESUME_FILE_ENV):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def _resolve_load_paths(target: Path) -> tuple[Path | None, Path]:
    if target.is_dir():
        manifest = target / "manifest.json"
        if manifest.is_file():
            return manifest, target / "state.pt"
        state = target / "state.pt"
        if state.is_file():
            return None, state
        raise FileNotFoundError(
            f"restart checkpoint directory {target} contains neither manifest.json nor state.pt"
        )
    if not target.is_file():
        raise FileNotFoundError(f"restart checkpoint path does not exist: {target}")
    if target.name == "manifest.json" or target.suffix == ".json":
        manifest_data = json.loads(target.read_text(encoding="utf-8"))
        state_file = manifest_data.get("state_file", "state.pt")
        state_path = Path(state_file)
        if not state_path.is_absolute():
            state_path = target.parent / state_path
        return target, state_path
    sibling_manifest = target.parent / "manifest.json"
    return (sibling_manifest if sibling_manifest.is_file() else None), target


def load_torch_restart_checkpoint(
    path: str | Path | None = None,
    *,
    models: Any = None,
    optimizers: Any = None,
    schedulers: Any = None,
    scalers: Any = None,
    restore_rng: bool = True,
    map_location: Any = None,
    verify_sha256: bool = True,
    strict: bool = True,
    weights_only: bool = False,
) -> RestoredCheckpoint | None:
    """Load a previously saved PyTorch restart checkpoint back from disk and restore state.

    Returns ``None`` when ``path`` is ``None`` and neither ``$GPU_QUEUE_CHECKPOINT_PATH`` nor
    ``$GPU_QUEUE_RESUME_FILE`` is set in the environment, allowing callers to write::

        restored = load_torch_restart_checkpoint(models=model, optimizers=optimizer)
        start_step = restored.extra["step"] if restored else 0
    """
    target = pending_restart_checkpoint(path)
    if target is None:
        return None

    manifest_path, state_path = _resolve_load_paths(target)
    manifest: dict[str, Any] = {}
    if manifest_path is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state_file = manifest.get("state_file")
        if state_file:
            candidate = Path(state_file)
            state_path = candidate if candidate.is_absolute() else manifest_path.parent / candidate

    if not state_path.is_file():
        raise FileNotFoundError(f"restart checkpoint state file missing: {state_path}")

    expected_sha = manifest.get("sha256")
    if verify_sha256 and expected_sha:
        actual_sha = _sha256_file(state_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"restart checkpoint SHA-256 mismatch for {state_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

    torch_mod = _import_torch()
    try:
        payload = torch_mod.load(
            str(state_path),
            map_location=map_location,
            weights_only=weights_only,
        )
    except TypeError:
        payload = torch_mod.load(str(state_path), map_location=map_location)

    if not isinstance(payload, Mapping):
        raise ValueError(f"restart checkpoint {state_path} did not decode to a mapping")

    restored_keys: dict[str, list[str]] = {
        "models": [],
        "optimizers": [],
        "schedulers": [],
        "scalers": [],
    }

    saved_models = payload.get("models", {})
    for name, mod in _normalize_named(models, unwrap=True).items():
        if name not in saved_models:
            raise KeyError(
                f"model key {name!r} not found in checkpoint {state_path} "
                f"(available: {sorted(saved_models.keys())})"
            )
        try:
            mod.load_state_dict(saved_models[name], strict=strict)
        except TypeError:
            mod.load_state_dict(saved_models[name])
        restored_keys["models"].append(name)

    for section, targets in (
        ("optimizers", _normalize_named(optimizers)),
        ("schedulers", _normalize_named(schedulers)),
        ("scalers", _normalize_named(scalers)),
    ):
        saved_section = payload.get(section, {})
        for name, obj in targets.items():
            if name not in saved_section:
                raise KeyError(
                    f"{section} key {name!r} not found in checkpoint {state_path} "
                    f"(available: {sorted(saved_section.keys())})"
                )
            obj.load_state_dict(saved_section[name])
            restored_keys[section].append(name)

    if restore_rng and isinstance(payload.get("rng"), Mapping):
        _restore_rng_state(torch_mod, payload["rng"])

    extra = dict(payload.get("extra", {})) if isinstance(payload.get("extra"), Mapping) else {}
    return RestoredCheckpoint(
        manifest_path=manifest_path,
        state_path=state_path,
        extra=extra,
        manifest=manifest,
        work_id=os.environ.get(WORK_ID_ENV) or None,
        restored_keys=restored_keys,
    )


class TorchRestartCheckpoint:
    """Context manager and step-boundary helper for PyTorch jobs participating in ``prepare-restart``.

    Works seamlessly with both lease delivery modes:

    1. **Boundary mode** (``Lease(..., yields="boundary")``): call
       ``ckpt.save_if_restart_requested(extra={"step": step})`` at every training/eval step.
       When ``gpu-run prepare-restart`` arrives, ``gpu-switch`` marks the lease with
       ``ShutdownKind::Restart`` without interrupting mid-kernel; at the next step boundary,
       ``save_if_restart_requested`` atomically writes ``state.pt`` + ``manifest.json``, calls
       ``lease.report_checkpoint(...)``, frees VRAM, releases the lease, and exits with code 77.
    2. **Interrupt mode** (``Lease(..., yields="interrupt")``): wrap the work block in
       ``with TorchRestartCheckpoint(lease, models=..., optimizers=..., extra_state=...) as ckpt:``.
       When ``GpuLeaseInterrupted`` arrives with ``exc.is_restart == True``, ``__exit__`` saves
       automatically and exits cleanly with code 77.
    3. **Runner mode** (launched via ``gpu-run submit`` without a direct Python ``Lease``):
       polls ``$GPU_QUEUE_RESTART_FILE`` and writes the checkpoint report to
       ``$GPU_QUEUE_RESTART_SAVED_FILE`` so the runner registers it with ``gpu-switch``.
    """

    def __init__(
        self,
        lease: Any = None,
        *,
        checkpoint_dir: str | Path | None = None,
        models: Any = None,
        optimizers: Any = None,
        schedulers: Any = None,
        scalers: Any = None,
        extra_state: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
        include_rng: bool = True,
        resume_cmd: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        metadata: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
        self_leased: bool = False,
        release_vram: bool = True,
        exit_on_restart: bool = True,
    ) -> None:
        self.lease = lease
        self.checkpoint_dir = checkpoint_dir
        self.models = models
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.scalers = scalers
        self.extra_state = extra_state
        self.include_rng = include_rng
        self.resume_cmd = list(resume_cmd) if resume_cmd is not None else None
        self.cwd = cwd
        self.metadata = metadata
        self.self_leased = bool(self_leased)
        self.release_vram = release_vram
        self.exit_on_restart = exit_on_restart
        self.saved: SavedCheckpoint | None = None

    def restart_request(self) -> RestartNotice | None:
        """Return the pending :class:`RestartNotice` if ``gpu-switch`` asked for restart, else None."""
        native = _unwrap_lease(self.lease)
        if native is not None and hasattr(native, "pending_shutdown"):
            req = native.pending_shutdown()
            if req is not None and getattr(req, "is_restart", False):
                return RestartNotice(
                    reason=str(getattr(req, "reason", "host restart requested")),
                    deadline=getattr(req, "deadline", None),
                    checkpoint_dir=getattr(req, "checkpoint_dir", None),
                    request_id=getattr(req, "request_id", None),
                )
        restart_file = os.environ.get(RUNNER_RESTART_FILE_ENV, "").strip()
        if restart_file:
            p = Path(restart_file)
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    return RestartNotice(
                        reason=str(data.get("reason", "host restart requested")),
                        deadline=data.get("deadline"),
                        checkpoint_dir=data.get("checkpoint_dir"),
                        saved_report_path=data.get("saved_report_path"),
                    )
                except Exception:
                    return RestartNotice(reason="host restart requested")
        return None

    @property
    def restart_requested(self) -> bool:
        return self.restart_request() is not None

    def _resolve_extra(self, override: Mapping[str, Any] | None) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if callable(self.extra_state):
            base.update(dict(self.extra_state()))
        elif self.extra_state is not None:
            base.update(dict(self.extra_state))
        if override is not None:
            base.update(dict(override))
        return base

    def _resolve_metadata(self, override: Mapping[str, Any] | None) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if callable(self.metadata):
            base.update(dict(self.metadata()))
        elif self.metadata is not None:
            base.update(dict(self.metadata))
        if override is not None:
            base.update(dict(override))
        return base

    def save_now(
        self,
        *,
        extra: Mapping[str, Any] | None = None,
        checkpoint_dir: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
        notice: RestartNotice | None = None,
    ) -> SavedCheckpoint:
        """Immediately save checkpoint to disk and report it to ``gpu-switch``."""
        if notice is None:
            notice = self.restart_request()
        native = _unwrap_lease(self.lease)
        if (
            notice is not None
            and notice.request_id
            and native is not None
            and hasattr(native, "shutdown_started")
        ):
            try:
                native.shutdown_started(notice.request_id)
            except Exception:
                pass
        target_dir = checkpoint_dir or self.checkpoint_dir or (notice.checkpoint_dir if notice else None)
        saved = save_torch_restart_checkpoint(
            target_dir,
            models=self.models,
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            scalers=self.scalers,
            extra=self._resolve_extra(extra),
            include_rng=self.include_rng,
            lease=self.lease,
            resume_cmd=self.resume_cmd,
            cwd=self.cwd,
            metadata=self._resolve_metadata(metadata),
            self_leased=self.self_leased,
            release_vram=self.release_vram,
            saved_report_path=notice.saved_report_path if notice else None,
        )
        self.saved = saved
        return saved

    def save_if_restart_requested(
        self,
        *,
        extra: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        exit_process: bool | None = None,
    ) -> SavedCheckpoint | None:
        """If ``gpu-switch`` requested a host restart, save checkpoint and optionally exit(77)."""
        notice = self.restart_request()
        if notice is None:
            return None
        saved = self.save_now(extra=extra, metadata=metadata, notice=notice)
        should_exit = self.exit_on_restart if exit_process is None else exit_process
        if should_exit:
            if self.lease is not None and hasattr(self.lease, "release"):
                try:
                    self.lease.release()
                except Exception:
                    pass
            raise SystemExit(RESTART_EXIT)
        return saved

    def __enter__(self) -> TorchRestartCheckpoint:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if (
            exc_val is not None
            and isinstance(exc_val, GpuLeaseInterrupted)
            and getattr(exc_val, "is_restart", False)
        ):
            notice = RestartNotice(
                reason=str(getattr(exc_val, "reason", "host restart requested")),
                deadline=getattr(exc_val, "deadline", None),
                checkpoint_dir=getattr(exc_val, "checkpoint_dir", None),
                request_id=getattr(exc_val, "request_id", None),
            )
            self.save_now(notice=notice)
            if self.exit_on_restart:
                if self.lease is not None and hasattr(self.lease, "release"):
                    try:
                        self.lease.release()
                    except Exception:
                        pass
                raise SystemExit(RESTART_EXIT) from None
            return True
        return False


__all__ = [
    "CHECKPOINT_DIR_ENV",
    "CHECKPOINT_PATH_ENV",
    "FORMAT_VERSION",
    "RESTART_EXIT",
    "RESUME_FILE_ENV",
    "RESUME_META_ENV",
    "RUNNER_RESTART_FILE_ENV",
    "RUNNER_RESTART_SAVED_FILE_ENV",
    "WORK_ID_ENV",
    "RestartNotice",
    "RestoredCheckpoint",
    "SavedCheckpoint",
    "TorchRestartCheckpoint",
    "load_torch_restart_checkpoint",
    "pending_restart_checkpoint",
    "save_torch_restart_checkpoint",
]
