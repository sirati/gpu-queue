"""Exercise direct T3 notifications, disk-backed pending work, and PyTorch restart save/load API.

Run after `cargo build --features python --lib && cargo build --bins --example nvml_mock`:
    python -m unittest discover -s tests -p test_python_restart.py -v
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINS = Path(os.environ.get('GPU_QUEUE_TEST_BIN_DIR', str(ROOT / 'target/debug')))
EXTENSION = Path(os.environ.get('GPU_QUEUE_TEST_EXTENSION', str(BINS / 'libgpu_arbiter.so')))
NVML = Path(os.environ.get('GPU_QUEUE_TEST_NVML', str(BINS / 'examples' / 'libnvml_mock.so')))

# Lightweight stdlib-only PyTorch stub so tests run hermetically in Nix without a 3 GB torch wheel,
# while exercising the exact state_dict / load_state_dict / RNG / torch.save / torch.load / DDP
# unwrapping / CUDA synchronize+empty_cache contract.
FAKE_TORCH_MODULE = textwrap.dedent('''
    import pickle

    __version__ = "2.6.0-mock"
    uint8 = "uint8"
    _cpu_rng = [1, 2, 3, 4]
    _cuda_rng = [[9, 8, 7, 6]]
    _sync_calls = 0
    _empty_cache_calls = 0

    class _FakeTensor:
        def __init__(self, values):
            self.values = list(values)
        def to(self, dtype=None, device=None):
            return _FakeTensor(self.values)
        def __eq__(self, other):
            return isinstance(other, _FakeTensor) and self.values == other.values

    class _Cuda:
        @staticmethod
        def is_available():
            return True
        @staticmethod
        def is_initialized():
            return True
        @staticmethod
        def device_count():
            return 1
        @staticmethod
        def synchronize():
            global _sync_calls
            _sync_calls += 1
        @staticmethod
        def empty_cache():
            global _empty_cache_calls
            _empty_cache_calls += 1
        @staticmethod
        def get_rng_state_all():
            return [_FakeTensor(s) for s in _cuda_rng]
        @staticmethod
        def set_rng_state_all(states):
            global _cuda_rng
            _cuda_rng = [list(s.values) for s in states]

    cuda = _Cuda()

    def get_rng_state():
        return _FakeTensor(_cpu_rng)

    def set_rng_state(state):
        global _cpu_rng
        _cpu_rng = list(state.values)

    def save(obj, f):
        if hasattr(f, "write"):
            pickle.dump(obj, f)
        else:
            with open(f, "wb") as fp:
                pickle.dump(obj, fp)

    def load(f, map_location=None, weights_only=False):
        if hasattr(f, "read"):
            return pickle.load(f)
        with open(f, "rb") as fp:
            return pickle.load(fp)
''')


class _MockT3Server:
    def __init__(self, directory: Path):
        self.posts = []
        self.lock = threading.Lock()
        self.token_file = directory / 't3-token'
        self.token_file.write_text('mock-t3-secret\n', encoding='utf-8')
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode('utf-8'))
                except Exception:
                    body = {'raw': raw.decode('utf-8', 'replace')}
                with parent.lock:
                    parent.posts.append((self.path, body))
                payload = b'{"ok":true}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        port = self.server.server_address[1]
        self.url = f'http://127.0.0.1:{port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def snapshot(self):
        with self.lock:
            return list(self.posts)


class PythonRestartAndNotifyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='gpu-queue-py-restart-')
        self.directory = Path(self.temp.name)
        self.gpu = self.directory / 'gpu'
        self.gpu.mkdir()
        self.state = self.directory / 'state'
        self.xdg = self.directory / 'xdg'
        self.xdg.mkdir()
        self.t3 = _MockT3Server(self.directory)

        # Build isolated import directory with both gpu_queue package (real __init__.py + restart.py)
        # and the lightweight fake torch stub.
        self.site = self.directory / 'site'
        pkg = self.site / 'gpu_queue'
        pkg.mkdir(parents=True)
        (pkg / '__init__.py').symlink_to(ROOT / 'python' / 'gpu_queue' / '__init__.py')
        (pkg / 'restart.py').symlink_to(ROOT / 'python' / 'gpu_queue' / 'restart.py')
        (pkg / '_native.so').symlink_to(EXTENSION)
        (self.site / 'torch.py').write_text(FAKE_TORCH_MODULE, encoding='utf-8')

        self.socket = self.directory / 'host.sock'
        self.environment = dict(
            os.environ,
            PYTHONPATH=str(self.site),
            NINFER_MOCK_GPU_DIR=str(self.gpu),
            XDG_STATE_HOME=str(self.xdg),
            XDG_RUNTIME_DIR=str(self.xdg),
            GPU_SWITCH_SOCKET=str(self.socket),
        )
        for k in ('GPU_QUEUE_WORK_ID', 'GPU_QUEUE_CHECKPOINT_PATH', 'GPU_QUEUE_RESUME_FILE'):
            self.environment.pop(k, None)

        self.config_path = self.directory / 'config.json'
        self.config_path.write_text(
            json.dumps({
                'listen': [{'name': 'host', 'path': str(self.socket)}],
                'nvml': str(NVML),
                'state_dir': str(self.state),
                'gpu_poll_interval_secs': 0.05,
                'sigterm_to_sigkill_secs': 0.2,
                't3_url': self.t3.url,
                't3_token_file': str(self.t3.token_file),
            }),
            encoding='utf-8',
        )
        self.start_daemon()

    def start_daemon(self):
        self.log = (self.directory / 'daemon.log').open('a')
        self.daemon = subprocess.Popen(
            [str(BINS / 'gpu-switch'), '--config', str(self.config_path)],
            env=self.environment,
            stdout=self.log,
            stderr=self.log,
        )
        deadline = time.monotonic() + 5
        while not self.socket.exists():
            if time.monotonic() > deadline:
                self.fail('gpu-switch did not start')
            time.sleep(0.02)

    def stop_daemon(self):
        if self.daemon.poll() is None:
            self.daemon.terminate()
            self.daemon.wait(timeout=5)
        self.log.close()

    def tearDown(self):
        self.stop_daemon()
        self.t3.close()
        self.temp.cleanup()

    def wait_for(self, predicate, timeout=8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.03)
        self.fail('condition timed out; daemon.log:\n' + (self.directory / 'daemon.log').read_text())

    def test_boundary_mode_torch_restart_save_and_load_end_to_end(self):
        train_script = self.directory / 'train_job.py'
        done_file = self.directory / 'train_done.json'
        ready_file = self.directory / 'train_ready'
        train_script.write_text(textwrap.dedent(f'''
            import json, os, random, sys, time
            from pathlib import Path
            import torch
            import gpu_queue

            class ToyModel:
                def __init__(self, weight=0.0):
                    self.weight = weight
                def state_dict(self):
                    return {{"weight": self.weight}}
                def load_state_dict(self, sd, strict=True):
                    self.weight = sd["weight"]

            class CompiledWrapper:
                def __init__(self, inner):
                    self._orig_mod = inner

            class ToyOpt:
                def __init__(self):
                    self.lr = 1e-3
                    self.steps = 0
                def state_dict(self):
                    return {{"lr": self.lr, "steps": self.steps}}
                def load_state_dict(self, sd):
                    self.lr = sd["lr"]
                    self.steps = sd["steps"]

            model = CompiledWrapper(ToyModel(weight=1.0))
            opt = ToyOpt()
            step = 0

            restored = gpu_queue.load_torch_restart_checkpoint(
                models=model,
                optimizers=opt,
            )
            if restored is not None:
                step = restored.extra["step"]
                assert restored.work_id, restored
                assert model._orig_mod.weight == 43.0, model._orig_mod.weight
                assert opt.steps == 42, opt.steps
                # Finish remaining steps and write final receipt.
                for _ in range(8):
                    step += 1
                    model._orig_mod.weight += 1.0
                    opt.steps += 1
                Path({str(done_file)!r}).write_text(json.dumps({{
                    "final_step": step,
                    "weight": model._orig_mod.weight,
                    "opt_steps": opt.steps,
                    "work_id": restored.work_id,
                    "random_next": random.random(),
                }}))
                sys.exit(0)

            with gpu_queue.Lease(
                socket={str(self.socket)!r},
                mode="exclusive",
                category="train",
                expected_runtime_secs=60,
                watchdog="lenient",
                yields="boundary",
                label="toy-torch-train",
                agent="T3-torch-owner",
            ) as lease:
                random.seed(1337)
                for _ in range(42):
                    step += 1
                    model._orig_mod.weight += 1.0
                    opt.steps += 1
                expected_next_rand = random.getstate()
                Path({str(ready_file)!r}).write_text("ready")
                ckpt = gpu_queue.TorchRestartCheckpoint(
                    lease,
                    models=model,
                    optimizers=opt,
                    extra_state=lambda: {{"step": step}},
                    resume_cmd=[sys.executable, str(Path(__file__).resolve())],
                    metadata={{"step": step}},
                )
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    ckpt.save_if_restart_requested()
                    time.sleep(0.02)
                raise RuntimeError("never received restart request")
        '''), encoding='utf-8')

        proc = subprocess.Popen(
            [sys.executable, str(train_script)],
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.wait_for(ready_file.exists)
            ckpt_dir = self.directory / 'ckpts-boundary'
            prep = subprocess.run(
                [
                    sys.executable, '-c',
                    f'import gpu_queue, json; '
                    f'd = gpu_queue.prepare_restart(grace_secs=10.0, reason="upgrade", '
                    f'checkpoint_dir={str(ckpt_dir)!r}, notify_thread="T3-py-ops", socket={str(self.socket)!r}); '
                    f'print(json.dumps(d))',
                ],
                env=self.environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            out, err = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 77, f'expected RESTART_EXIT=77, got {proc.returncode}: {err}')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

        # Verify manifest + state.pt exist and pending_work recorded them.
        self.assertTrue((ckpt_dir / 'manifest.json').is_file())
        self.assertTrue((ckpt_dir / 'state.pt').is_file())
        manifest = json.loads((ckpt_dir / 'manifest.json').read_text())
        self.assertEqual(manifest['metadata']['step'], 42)
        self.assertEqual(len(manifest['sha256']), 64)

        # Simulate reboot (wipe state.json, keep pending_work.json), restart daemon, then `gpu-run resume --all`.
        self.stop_daemon()
        (self.state / 'state.json').unlink(missing_ok=True)
        self.start_daemon()

        self.wait_for(lambda: any(
            '/threads/torch-owner/messages' in path and 'host restarted' in body.get('message', '')
            for path, body in self.t3.snapshot()
        ))

        res = subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'resume', '--all'],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.wait_for(done_file.exists)
        result = json.loads(done_file.read_text())
        self.assertEqual(result['final_step'], 50)
        self.assertEqual(result['weight'], 51.0)
        self.assertEqual(result['opt_steps'], 50)

    def test_interrupt_mode_context_manager_and_sha256_tamper_detection(self):
        ready_file = self.directory / 'intr_ready'
        ckpt_dir = self.directory / 'ckpts-interrupt'
        script = textwrap.dedent(f'''
            import time
            from pathlib import Path
            import gpu_queue

            class M:
                def __init__(self, v=7):
                    self.v = v
                def state_dict(self):
                    return {{"v": self.v}}
                def load_state_dict(self, sd, strict=True):
                    self.v = sd["v"]

            m = M(99)
            with gpu_queue.Lease(
                socket={str(self.socket)!r},
                mode="exclusive",
                expected_runtime_secs=60,
                watchdog="lenient",
                yields="interrupt",
                label="interrupt-torch-job",
            ) as lease:
                with gpu_queue.TorchRestartCheckpoint(
                    lease,
                    models=m,
                    extra_state={{"epoch": 5}},
                    resume_cmd=["true"],
                ):
                    Path({str(ready_file)!r}).write_text("ready")
                    while True:
                        time.sleep(0.05)
        ''')
        proc = subprocess.Popen(
            [sys.executable, '-c', script],
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.wait_for(ready_file.exists)
            prep = subprocess.run(
                [
                    str(BINS / 'gpu-run'), '--socket', str(self.socket),
                    'prepare-restart', '--grace', '10',
                    '--checkpoint-dir', str(ckpt_dir),
                    '--wait',
                ],
                env=self.environment,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            self.assertIn('READY FOR RESTART', prep.stdout)
            _, err = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 77, err)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

        # Verify load succeeds before tampering, and raises ValueError after tampering a byte!
        verify = subprocess.run(
            [
                sys.executable, '-c', textwrap.dedent(f'''
                    from pathlib import Path
                    import gpu_queue

                    class M:
                        def __init__(self):
                            self.v = 0
                        def load_state_dict(self, sd, strict=True):
                            self.v = sd["v"]

                    m = M()
                    r = gpu_queue.load_torch_restart_checkpoint({str(ckpt_dir)!r}, models=m)
                    assert r is not None and m.v == 99 and r.extra["epoch"] == 5, (r, m.v)

                    state = Path({str(ckpt_dir / 'state.pt')!r})
                    raw = bytearray(state.read_bytes())
                    raw[-1] ^= 0xFF
                    state.write_bytes(bytes(raw))
                    try:
                        gpu_queue.load_torch_restart_checkpoint({str(ckpt_dir)!r}, models=m)
                    except ValueError as err:
                        assert "SHA-256 mismatch" in str(err), str(err)
                    else:
                        raise AssertionError("tampered checkpoint was accepted")
                '''),
            ],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(verify.returncode, 0, verify.stderr)

    def test_python_defer_pending_and_direct_notify_helpers(self):
        script = textwrap.dedent(f'''
            import gpu_queue
            assert gpu_queue.RESTART_EXIT == 77
            item = gpu_queue.defer_work(
                ["/bin/sh", "-c", "echo hi"],
                mode="exclusive",
                expected_runtime_secs=10,
                label="py-deferred",
                agent="T3-py-defer-thread",
                notify_message="py deferred completed",
                socket={str(self.socket)!r},
            )
            assert item["work_id"] == "w1", item
            listed = gpu_queue.pending_work(socket={str(self.socket)!r})
            assert len(listed) == 1 and listed[0]["work_id"] == "w1", listed
            cancelled = gpu_queue.cancel_pending_work("w1", socket={str(self.socket)!r})
            assert cancelled["work_id"] == "w1", cancelled
            assert gpu_queue.pending_work(socket={str(self.socket)!r}) == []
        ''')
        res = subprocess.run(
            [sys.executable, '-c', script],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_runner_mode_restart_file_checkpoint(self):
        ready_file = self.directory / 'runner_ready'
        ckpt_dir = self.directory / 'ckpts-runner'
        worker_script = self.directory / 'runner_worker.py'
        worker_script.write_text(textwrap.dedent(f'''
            import time
            from pathlib import Path
            import gpu_queue

            class M:
                def state_dict(self):
                    return {{"k": 123}}

            ckpt = gpu_queue.TorchRestartCheckpoint(models=M(), extra_state={{"step": 9}}, resume_cmd=["true"])
            Path({str(ready_file)!r}).write_text("ready")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                ckpt.save_if_restart_requested()
                time.sleep(0.02)
            raise SystemExit(1)
        '''), encoding='utf-8')

        sub = subprocess.run(
            [
                str(BINS / 'gpu-run'), '--socket', str(self.socket),
                'submit', '--exclusive', '--expected-secs', '30', '--watchdog', 'lenient',
                '--', sys.executable, str(worker_script),
            ],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(sub.returncode, 0, sub.stderr)
        self.wait_for(ready_file.exists)

        prep = subprocess.run(
            [
                str(BINS / 'gpu-run'), '--socket', str(self.socket),
                'prepare-restart', '--grace', '10',
                '--checkpoint-dir', str(ckpt_dir),
                '--wait',
            ],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(prep.returncode, 0, prep.stderr)
        self.assertIn('READY FOR RESTART', prep.stdout)
        self.assertTrue((ckpt_dir / 'manifest.json').is_file())
        pending = subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'pending', '--json'],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        items = json.loads(pending.stdout)
        self.assertEqual(len(items), 1, items)
        self.assertEqual(items[0]['checkpoint_path'], str(ckpt_dir / 'manifest.json'))

    def test_restart_exit_77_auto_saves_runner_and_queued_lease_resume_cmd_and_t3_advance_warning(self):
        active_ready = self.directory / 'exit77_ready'
        active_saved = self.directory / 'exit77_own_ckpt.json'
        active_done = self.directory / 'exit77_resumed_done'
        queued_lease_done = self.directory / 'queued_lease_resumed_done'

        # 1. Active `gpu-run submit` job that flushes its own checkpoint and exits 77 WITHOUT writing
        #    GPU_QUEUE_RESTART_SAVED_FILE must still be auto-saved to pending_work.json.
        active_script = self.directory / 'self_ckpt_worker.py'
        active_script.write_text(textwrap.dedent(f'''
            import json, os, sys, time
            from pathlib import Path

            saved = Path({str(active_saved)!r})
            done = Path({str(active_done)!r})
            if saved.is_file():
                done.write_text("resumed:" + saved.read_text())
                sys.exit(0)

            Path({str(active_ready)!r}).write_text("ready")
            rf = Path(os.environ["GPU_QUEUE_RESTART_FILE"])
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if rf.is_file():
                    saved.write_text(json.dumps({{"step": 123}}))
                    sys.exit(77)
                time.sleep(0.02)
            sys.exit(1)
        '''), encoding='utf-8')

        sub = subprocess.run(
            [
                str(BINS / 'gpu-run'), '--socket', str(self.socket),
                'submit', '--exclusive', '--expected-secs', '30', '--watchdog', 'lenient',
                '--agent', 'T3-active-owner',
                '--', sys.executable, str(active_script),
            ],
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(sub.returncode, 0, sub.stderr)
        self.wait_for(active_ready.exists)

        # 2. Queued Python `Lease` carrying `resume_cmd` must be auto-saved to pending_work.json on prepare-restart.
        queued_resume_script = self.directory / 'queued_lease_resume.py'
        queued_resume_script.write_text(
            f'from pathlib import Path\nPath({str(queued_lease_done)!r}).write_text("queued-ok")\n',
            encoding='utf-8',
        )
        queued_proc = subprocess.Popen(
            [
                sys.executable, '-c', textwrap.dedent(f'''
                    import sys, gpu_queue
                    try:
                        with gpu_queue.Lease(
                            socket={str(self.socket)!r},
                            mode="exclusive",
                            expected_runtime_secs=30,
                            watchdog="lenient",
                            label="queued-lease-with-resume",
                            agent="T3-queued-owner",
                            resume_cmd=[sys.executable, {str(queued_resume_script)!r}],
                            cwd={str(self.directory)!r},
                        ):
                            pass
                    except gpu_queue.PlaceLost:
                        sys.exit(77)
                '''),
            ],
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.wait_for(lambda: any(
                j.get('label') == 'queued-lease-with-resume' and j.get('state') == 'queued'
                for j in json.loads(subprocess.run(
                    [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'status', '--json'],
                    env=self.environment, capture_output=True, text=True, timeout=5,
                ).stdout).get('jobs', [])
            ))

            prep = subprocess.run(
                [
                    str(BINS / 'gpu-run'), '--socket', str(self.socket),
                    'prepare-restart', '--grace', '10', '--reason', 'kernel-upgrade', '--wait',
                ],
                env=self.environment,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            self.assertIn('READY FOR RESTART', prep.stdout)
            _, qerr = queued_proc.communicate(timeout=5)
            self.assertEqual(queued_proc.returncode, 77, qerr)
        finally:
            if queued_proc.poll() is None:
                queued_proc.kill()
                queued_proc.wait(timeout=5)

        # Verify both owning threads received immediate advance-warning T3 notices.
        self.wait_for(lambda: any(
            '/threads/active-owner/messages' in path and 'host restart drain started' in body.get('message', '')
            for path, body in self.t3.snapshot()
        ))
        self.wait_for(lambda: any(
            '/threads/queued-owner/messages' in path and 'host restart drain started' in body.get('message', '')
            for path, body in self.t3.snapshot()
        ))

        # Verify both the auto-saved exit-77 active job and queued Lease with resume_cmd are in pending_work.json.
        pending = json.loads(subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'pending', '--json'],
            env=self.environment, capture_output=True, text=True, timeout=10,
        ).stdout)
        self.assertEqual(len(pending), 2, pending)

        # Simulate reboot and verify `gpu-run resume --all` runs both cleanly to completion.
        self.stop_daemon()
        (self.state / 'state.json').unlink(missing_ok=True)
        self.start_daemon()
        res = subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'resume', '--all'],
            env=self.environment, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.wait_for(lambda: active_done.is_file() and queued_lease_done.is_file())
        self.assertIn('"step": 123', active_done.read_text())
        self.assertEqual(queued_lease_done.read_text(), 'queued-ok')

    def test_self_leased_resume_avoids_deadlock_and_resume_all_skips_manual_empty_cmd(self):
        ready_file = self.directory / 'self_leased_ready'
        done_file = self.directory / 'self_leased_done.json'
        ckpt_file = self.directory / 'self_leased_ckpt.json'
        manual_ckpt = self.directory / 'manual_ckpt.json'
        manual_ckpt.write_text('{"manual": true}', encoding='utf-8')
        worker_script = self.directory / 'self_leased_worker.py'
        worker_script.write_text(textwrap.dedent(f'''
            import json, os, sys, time
            from pathlib import Path
            import gpu_queue

            socket = {str(self.socket)!r}
            ckpt_file = Path({str(ckpt_file)!r})
            done_file = Path({str(done_file)!r})
            ready_file = Path({str(ready_file)!r})

            with gpu_queue.Lease(
                socket=socket,
                mode="exclusive",
                category="train",
                expected_runtime_secs=30,
                watchdog="lenient",
                yields="boundary",
                label="self-leased-worker",
                agent="T3-self-leased-owner",
                resume_cmd=[sys.executable, str(Path(__file__).resolve())],
                cwd={str(self.directory)!r},
                self_leased=True,
            ) as lease:
                resumed_ckpt = os.environ.get("GPU_QUEUE_CHECKPOINT_PATH")
                if resumed_ckpt:
                    # Must have acquired our OWN exclusive Lease without deadlocking!
                    assert os.environ.get("GPU_SWITCH_GRANTED") is None
                    assert lease.job_id is not None
                    done_file.write_text(json.dumps({{
                        "ckpt": resumed_ckpt,
                        "work_id": os.environ.get("GPU_QUEUE_WORK_ID"),
                        "job_id": lease.job_id,
                    }}))
                    sys.exit(0)

                ready_file.write_text("ready")
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if lease.restart_requested:
                        ckpt_file.write_text('{{"step": 55}}')
                        lease.report_checkpoint(
                            str(ckpt_file),
                            resume_cmd=[sys.executable, str(Path(__file__).resolve())],
                            cwd={str(self.directory)!r},
                            metadata={{"step": 55}},
                            self_leased=True,
                        )
                        sys.exit(77)
                    time.sleep(0.02)
                raise RuntimeError("never received restart request")
        '''), encoding='utf-8')

        # Also start a second job that reports a manual-resume checkpoint with cmd=[]
        # (e.g. a campaign worker whose parent handles re-entry manually).
        manual_script = self.directory / 'manual_worker.py'
        manual_ready = self.directory / 'manual_ready'
        manual_script.write_text(textwrap.dedent(f'''
            import sys, time
            from pathlib import Path
            import gpu_queue

            with gpu_queue.Lease(
                socket={str(self.socket)!r},
                mode="shared",
                vram=1 << 20,
                category="test",
                expected_runtime_secs=30,
                watchdog="lenient",
                yields="boundary",
                label="manual-ckpt-worker",
                agent="T3-manual-owner",
            ) as lease:
                Path({str(manual_ready)!r}).write_text("ready")
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if lease.restart_requested:
                        lease.report_checkpoint(
                            {str(manual_ckpt)!r},
                            resume_cmd=[],
                            metadata={{"manual": True}},
                        )
                        sys.exit(77)
                    time.sleep(0.02)
                raise RuntimeError("never received restart")
        '''), encoding='utf-8')

        # Run manual worker first, trigger prepare-restart -> saves cmd=[] item w1, then cancel-restart.
        mproc = subprocess.Popen(
            [sys.executable, str(manual_script)],
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.wait_for(manual_ready.exists)
            prep1 = subprocess.run(
                [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'prepare-restart', '--grace', '10', '--wait'],
                env=self.environment, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(prep1.returncode, 0, prep1.stderr)
            _, merr = mproc.communicate(timeout=5)
            self.assertEqual(mproc.returncode, 77, merr)
        finally:
            if mproc.poll() is None:
                mproc.kill()
                mproc.wait(timeout=5)

        subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'cancel-restart'],
            env=self.environment, check=True, capture_output=True, text=True, timeout=10,
        )

        # Now run self-leased exclusive worker and trigger prepare-restart -> saves self_leased=True item w2.
        wproc = subprocess.Popen(
            [sys.executable, str(worker_script)],
            env=self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.wait_for(ready_file.exists)
            prep2 = subprocess.run(
                [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'prepare-restart', '--grace', '10', '--wait'],
                env=self.environment, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(prep2.returncode, 0, prep2.stderr)
            _, werr = wproc.communicate(timeout=5)
            self.assertEqual(wproc.returncode, 77, werr)
        finally:
            if wproc.poll() is None:
                wproc.kill()
                wproc.wait(timeout=5)

        # Reboot simulation: wipe state.json, restart daemon.
        self.stop_daemon()
        (self.state / 'state.json').unlink(missing_ok=True)
        self.start_daemon()

        pending = json.loads(subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'pending', '--json'],
            env=self.environment, capture_output=True, text=True, timeout=10,
        ).stdout)
        self.assertEqual(len(pending), 2, pending)
        manual_item = next(p for p in pending if p['label'] == 'manual-ckpt-worker')
        self_leased_item = next(p for p in pending if p['label'] == 'self-leased-worker')
        self.assertEqual(manual_item['cmd'], [])
        self.assertTrue(self_leased_item['self_leased'])

        # `gpu-run resume --all` must exit 0, skip manual cmd=[] cleanly, and launch self-leased worker
        # directly without deadlocking on its inner exclusive gpu_queue.Lease!
        res = subprocess.run(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'resume', '--all'],
            env=self.environment, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(res.returncode, 0, f'stdout={res.stdout!r}\nstderr={res.stderr!r}')
        self.assertIn('skipping ' + manual_item['work_id'], res.stdout)
        self.assertIn('(self-leased)', res.stdout)

        self.wait_for(done_file.exists, timeout=10.0)
        done = json.loads(done_file.read_text())
        self.assertEqual(done['ckpt'], str(ckpt_file))
        self.assertEqual(done['work_id'], self_leased_item['work_id'])

        # Self-leased item must be cleared from pending_work after its inner Lease completes;
        # manual item remains saved until cancelled or handled manually.
        self.wait_for(lambda: [
            p['work_id'] for p in json.loads(subprocess.run(
                [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'pending', '--json'],
                env=self.environment, capture_output=True, text=True, timeout=5,
            ).stdout)
        ] == [manual_item['work_id']])


if __name__ == '__main__':
    unittest.main()
