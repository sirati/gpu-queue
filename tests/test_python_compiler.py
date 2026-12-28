"""Real PyO3 calls into the disposable Rust compiler daemon, without a GPU."""
from concurrent.futures import ThreadPoolExecutor
import asyncio
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import daemon_log

ROOT = Path(__file__).resolve().parents[1]
BINS = Path(os.environ.get('GPU_QUEUE_TEST_BIN_DIR', ROOT / 'target/debug'))
EXTENSION = Path(os.environ.get('GPU_QUEUE_TEST_EXTENSION', BINS / 'libgpu_arbiter.so'))
# A client extension of compile service generation 16 (gpu-queue d179805), for the compatibility check.
LEGACY_EXTENSION = os.environ.get('GPU_QUEUE_LEGACY_EXTENSION', '')
# The bin directory a package build compiled into the extension (python-package.nix); a development build has none.
PACKAGE_BIN = os.environ.get('GPU_QUEUE_TEST_PACKAGE_BIN', '')
# The outage gates wait out the compile service's patience (PLAN-I §8); run them with GPU_QUEUE_OUTAGE_GATES=1.
OUTAGE_GATES = os.environ.get('GPU_QUEUE_OUTAGE_GATES', '') == '1'
# Tests that start a daemon in a transient systemd scope need a user manager; run them with GPU_QUEUE_SCOPE_GATES=1.
SCOPE_GATES = os.environ.get('GPU_QUEUE_SCOPE_GATES', '') == '1'
GIB = 1 << 30
# The client's own bounds, and the scheduling tolerance of their timing assertions on a loaded host.
AUTHORITY_PATIENCE, PROBE_INTERVAL, CLEANUP_PATIENCE, TOLERANCE = 60, 5, 10, 3
BOOTSTRAP = ("import importlib.util,sys; spec=importlib.util.spec_from_file_location('gpu_queue._native',sys.argv[2]); "
             "native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native); "
             "sys.modules['gpu_queue._native']=native;\n")
# The health of a current compile service, and of one of an earlier generation, which names no capability.
CAPABLE_HEALTH = {'protocol': 1, 'host_memory': {'protocol': 1}, 'capabilities': ['transfer', 'purpose']}
EARLIER_HEALTH = {'protocol': 1, 'host_memory': {'protocol': 1}}


def answered(connection, value):
    """Answers the request on `connection` with `value`, as the compile service does."""
    connection.sendall(json.dumps({'ok': True, 'value': value}).encode() + b'\n')


def address(state):
    """The abstract socket address of the compile service at `state`, as the service computes it."""
    digest = hashlib.sha256(os.fsencode(os.path.realpath(state))).hexdigest()[:24]
    return f'\0rust-compile-{os.getuid()}-{digest}'


def unit(path):
    """The party of a process whose cgroup v2 path is `path`: `/` and the path's components up to and including the
    deepest one that ends in `.service` or `.scope`, compared whole; `/` when none does."""
    components = [component for component in path.split('/') if component]
    named = [index for index, component in enumerate(components)
             if any(component.endswith(suffix) and len(component) > len(suffix) for suffix in ('.service', '.scope'))]
    return '/' + '/'.join(components[:max(named, default=-1) + 1])


def own_cgroup():
    """This process's cgroup v2 path, from the `0::` line of /proc/self/cgroup."""
    line, = [line for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::')]
    return line[len('0::'):]


def instances(log):
    """The admission record lines of a compile service log, by the instance that wrote them."""
    found = {}
    for line in log.splitlines():
        _, prefix, record = line.partition('compile-queue: admission ')
        if prefix:
            found.setdefault(json.dumps(json.loads(record)['instance'], sort_keys=True), []).append(line)
    return found


def completed(lines):
    """One instance's admission records, in order, each section a record omits carried from the record before it."""
    records = []
    for line in lines:
        record = json.loads(line.partition('compile-queue: admission ')[2])
        for section in ('aged', 'own_work'):
            if section not in record:
                record[section] = records[-1][section]
        records.append(record)
    return records


class PythonCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('gpu_queue._native', EXTENSION)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        sys.modules['gpu_queue._native'] = native
        sys.path.insert(0, str(ROOT / 'python'))
        import gpu_queue
        cls.api = gpu_queue

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='pyo3-compiler-')
        self.directory = Path(self.temporary.name)
        self.state = self.directory / 'state'
        self.state.mkdir()
        self.log_path = daemon_log.path(self.id())
        self.log = self.log_path.open('wb')
        self.daemon = self.serve()
        self.queue = self.api.CompilerQueue(state_dir=str(self.state))

    def serve(self):
        """A compile service on this test's state, its output on the test's log, once it answers health."""
        daemon = subprocess.Popen([str(BINS / 'compile-queue'), '--state-dir', str(self.state),
            '--minimum-ram', '0', '--average-ram', '1048576'], stdout=self.log, stderr=self.log, start_new_session=True)
        probe = self.api.CompilerQueue(state_dir=str(self.state), request_timeout=2)
        deadline = time.monotonic() + 10
        while True:
            try:
                probe.health()
                return daemon
            except RuntimeError:
                if daemon.poll() != None or time.monotonic() > deadline:
                    self.fail(self.log_path.read_text())
                time.sleep(.02)

    def checked(self):
        """Each instance's admission records in the test's log pass the candidate's check."""
        for instance, lines in instances(self.log_path.read_text()).items():
            check = subprocess.run([str(BINS / 'compile-queue'), '--check-admission-records'],
                                   input='\n'.join(lines) + '\n', capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, f'{instance}: {check.stderr}')

    def unavailable_or_refused(self, call, refusal):
        """Calls `call`, which must raise the service's refusal containing `refusal` or the client's outage error
        (AuthorityUnavailable); returns which, and the seconds the call took."""
        started = time.monotonic()
        with self.assertRaises(RuntimeError) as caught:
            call()
        seconds = time.monotonic() - started
        if isinstance(caught.exception, self.api.AuthorityUnavailable):
            return 'outage', seconds
        self.assertIn(refusal, str(caught.exception))
        return 'refusal', seconds

    def stopped(self):
        """Within 10 s the service has exited with a non-zero status, and its endpoint refuses connections."""
        try:
            status = self.daemon.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.fail('the service had not exited 10 s after the request that stopped its store')
        self.assertNotEqual(status, 0)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            with self.assertRaises(ConnectionRefusedError):
                connection.connect(address(self.state))

    def requested(self, request):
        """The service's whole answer to `request`, sent by this process on a connection of its own. A connection the
        service closed before the request reached it (it allows each connection 30 s to send one) is replaced, and the
        request is sent again. Once the request is sent, whatever ends the exchange is reported."""
        frame = json.dumps(request).encode() + b'\n'
        while True:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.connect(address(self.state))
                try:
                    connection.sendall(frame)
                except (BrokenPipeError, ConnectionResetError):
                    continue
                answer = connection.makefile('rb').readline()
            self.assertTrue(answer.endswith(b'\n'), f'the service ended the exchange before a whole answer: {answer!r}')
            return json.loads(answer)

    def tearDown(self):
        self.daemon.terminate()
        self.daemon.wait(timeout=10)
        self.log.close()
        self.temporary.cleanup()

    def token(self):
        """A token nothing cancels, as a synchronous caller passes."""
        return self.api.CancelToken()

    def job(self, name, code, **kwargs):
        return self.api.CompileJob(name, [sys.executable, '-S', '-c', code], str(self.directory),
                                   **{'expected_runtime_secs': 60, **kwargs})

    def test_host_memory_claim_has_no_compile_job_or_affinity_side_effect(self):
        before_affinity = os.sched_getaffinity(0)
        with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state),
                                      label='both-source fixtures') as claim:
            self.assertEqual(claim.memory_bytes, 8 << 20)
            health = self.queue.health()
            self.assertEqual(health['running'], 0)
            self.assertEqual(health['subqueues'], [])
            self.assertEqual(health['host_memory']['granted'], 1)
            self.assertEqual(health['host_memory']['claimed_bytes'], 8 << 20)
            self.assertEqual(os.sched_getaffinity(0), before_affinity)
        self.assertEqual(self.queue.health()['host_memory']['granted'], 0)

    def test_host_exclusivity_pauses_other_work_and_resumes_on_exit(self):
        self.assertIn('host_exclusivity', self.queue.health()['capabilities'])
        with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state), label='holder-own') as own:
            with self.api.HostExclusivity(label='table-step', max_secs=10.0, state_dir=str(self.state)) as window:
                health = self.queue.health()
                self.assertEqual(health['host_exclusivity']['holder']['exclusivity_id'], window.exclusivity_id)
                self.assertEqual(health['host_exclusivity']['holder']['owner_pid'], os.getpid())
                self.assertEqual(health['host_exclusivity']['waiting'], 0)
            self.assertIsNone(self.queue.health()['host_exclusivity']['holder'])
            self.assertEqual(own.memory_bytes, 8 << 20)

    def test_compiles_declare_their_runtime_and_results_report_the_contract(self):
        with self.assertRaises((TypeError, ValueError)):
            self.api.CompileJob('timeless', [sys.executable, '-S', '-c', 'pass'], str(self.directory))
        with self.assertWarnsRegex(UserWarning, 'very low priority'):
            self.queue.submit(self.api.CompileGroup('large', [self.job('large', 'pass', memory_bytes=11_000_000_000)]))
        self.queue.cancel('large', 'the warning was the point')
        self.queue.submit(self.api.CompileGroup('quick', [self.job('quick', 'pass')]))
        result, = self.queue.wait('quick', self.token()).jobs
        self.assertEqual(result.expected_runtime_secs, 60)
        self.assertTrue(any('less than half its declared 60 s' in warning for warning in result.warnings),
                        result.warnings)
        self.assertEqual(result.to_json()['warnings'], result.warnings)

    def test_compile_job_declares_its_expected_memory(self):
        """Q-P1: a job declares its expected memory beside its cell, and writes it only when it declares it."""
        expecting = self.job('expecting', 'pass', memory_bytes=4 * GIB, expected_memory_bytes=GIB)
        self.assertEqual(expecting.expected_memory_bytes, GIB)
        self.assertEqual(expecting.to_json()['expected_memory_bytes'], GIB)
        plain = self.job('plain', 'pass', memory_bytes=4 * GIB)
        self.assertEqual(plain.expected_memory_bytes, None)
        self.assertNotIn('expected_memory_bytes', plain.to_json())
        with self.assertRaises(ValueError):
            self.job('above', 'pass', memory_bytes=4 * GIB, expected_memory_bytes=5 * GIB)

    def test_compile_result_decodes_the_new_keys(self):
        """Q-P2: a receipt's expected figure and lending decode and write back; an older receipt writes neither."""
        receipt = {'group_id': 'g', 'job_id': 'j', 'outcome': 'success', 'returncode': 0, 'detail': 'done',
                   'queued_at': 1.0, 'started_at': 2.0, 'finished_at': 3.0, 'execution_seconds': 1.0, 'log_path': '',
                   'pid': None, 'peak_memory_bytes': None, 'memory_limit_bytes': 4 * GIB, 'median_memory_bytes': None,
                   'p90_memory_bytes': None, 'median_cores': None, 'p90_cores': None, 'expected_runtime_secs': 60,
                   'warnings': [], 'expected_memory_bytes': GIB, 'lending_bytes': 3 * GIB}
        result = self.api.CompileResult.from_json(receipt)
        self.assertEqual((result.expected_memory_bytes, result.lending_bytes), (GIB, 3 * GIB))
        self.assertEqual(result.to_json(), receipt)
        older = {key: value for key, value in receipt.items() if key not in ('expected_memory_bytes', 'lending_bytes')}
        result = self.api.CompileResult.from_json(older)
        self.assertEqual((result.expected_memory_bytes, result.lending_bytes), (None, None))
        self.assertEqual(result.to_json(), older)

    def test_compile_result_decodes_the_attempt(self):
        """Q-P4: a reaped result's attempt decodes through the binding and writes back as it was."""
        receipt = {'group_id': 'g', 'job_id': 'j', 'outcome': 'success', 'returncode': 0, 'detail': 'done',
                   'queued_at': 1.0, 'started_at': 2.0, 'finished_at': 3.0, 'execution_seconds': 1.0, 'log_path': '',
                   'pid': None, 'peak_memory_bytes': None, 'memory_limit_bytes': 5 * GIB, 'median_memory_bytes': None,
                   'p90_memory_bytes': None, 'median_cores': None, 'p90_cores': None, 'expected_runtime_secs': 60,
                   'warnings': [], 'expected_memory_bytes': GIB, 'lending_bytes': 3 * GIB + GIB // 4,
                   'attempt': {'launch': {'cell_bytes': 4 * GIB, 'expected_bytes': GIB, 'lending_bytes': 3 * GIB},
                               'moves': [{'at': 2.5, 'donor': {'job_id': 'd', 'started_at': 1.5},
                                          'lending_bytes': GIB // 4, 'cap_bytes': 5 * GIB}],
                               'cause': 'success', 'peak_reset': False}}
        attempt = self.api.CompileResult.from_json(receipt).attempt
        launch = attempt.launch
        self.assertEqual((launch.cell_bytes, launch.expected_bytes, launch.lending_bytes), (4 * GIB, GIB, 3 * GIB))
        self.assertEqual(len(attempt.moves), 1, '(a) the move')
        move = attempt.moves[0]
        self.assertEqual((move.at, move.donor_job_id, move.donor_started_at, move.lending_bytes, move.cap_bytes),
                         (2.5, 'd', 1.5, GIB // 4, 5 * GIB))
        self.assertEqual((attempt.cause, attempt.peak_reset), ('success', False))
        self.assertEqual(self.api.CompileResult.from_json(receipt).to_json(), receipt, '(a) written back as it was')
        restored = {**receipt, 'attempt': {**receipt['attempt'], 'launch': None, 'moves': [], 'cause': 'lost'}}
        result = self.api.CompileResult.from_json(restored)
        self.assertEqual(result.attempt.launch, None, '(b)')
        self.assertEqual(result.to_json()['attempt']['launch'], None, '(b) written back null')
        older = {key: value for key, value in receipt.items() if key != 'attempt'}
        result = self.api.CompileResult.from_json(older)
        self.assertEqual(result.attempt, None, '(c)')
        self.assertNotIn('attempt', result.to_json(), '(c)')
        with self.assertRaises(ValueError):
            self.api.CompileResult.from_json({**receipt, 'attempt': {**receipt['attempt'], 'cause': 'exploded'}})

    def test_claims_and_submissions_carry_their_priority(self):
        with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state), priority=127):
            claim, = self.queue.health()['host_memory']['claims']
            self.assertEqual(claim['priority'], 127)
        self.queue.submit(self.api.CompileGroup('urgent', [self.job('quick', 'pass')]), priority=-128)
        self.queue.wait('urgent', self.token())
        for bad in (-129, 128):
            with self.assertRaisesRegex(ValueError, 'between -128 and 127'):
                self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state), priority=bad)
            with self.assertRaisesRegex(ValueError, 'between -128 and 127'):
                self.queue.submit(self.api.CompileGroup('invalid', [self.job('never', 'pass')]), priority=bad)

    def test_a_protection_reserves_nothing_and_is_held_until_released(self):
        with self.api.HostMemoryProtection(label='qad', state_dir=str(self.state)) as protection:
            host_memory = self.queue.health()['host_memory']
            self.assertEqual([(p['protection_id'], p['owner_pid'], p['label']) for p in host_memory['protections']],
                             [(protection.protection_id, os.getpid(), 'qad')])
            self.assertEqual((host_memory['granted'], host_memory['pending'], host_memory['claimed_bytes']), (0, 0, 0))
            with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state)):
                self.assertEqual(len(self.queue.health()['host_memory']['protections']), 1, 'beside a claim')
        self.assertEqual(self.queue.health()['host_memory']['protections'], [])

    def test_host_memory_refuses_release_until_registered_worker_joins(self):
        with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state)) as claim:
            worker = subprocess.Popen([sys.executable, '-S', '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
            try:
                claim.track_worker(worker.pid)
                with self.assertRaisesRegex(RuntimeError, 'join'):
                    claim.release()
            finally:
                worker.communicate(timeout=5)
        self.assertEqual(self.queue.health()['host_memory']['granted'], 0)

    def test_host_memory_rejects_impossible_requests_before_preparation(self):
        capacity = self.capacity()
        with self.assertRaisesRegex(RuntimeError, 'capacity'):
            with self.api.HostMemoryClaim(memory_bytes=capacity + 1, state_dir=str(self.state)):
                self.fail('impossible RAM claim reached CPU preparation')
        self.assertEqual(self.queue.health()['host_memory']['granted'], 0)

    def test_host_memory_crash_releases_the_original_claim(self):
        script = """
import os, sys
from gpu_queue import CancelToken, HostMemoryClaim
claim = HostMemoryClaim(memory_bytes=8388608, state_dir=sys.argv[1])
claim.acquire(CancelToken())
print(claim.claim_id, flush=True)
sys.stdin.read()
os._exit(0)
"""
        environment = {**os.environ, 'PYTHONPATH': str(ROOT / 'python') + os.pathsep + os.environ.get('PYTHONPATH', '')}
        # The child loads the same extension without modifying installed packages.
        bootstrap = "import importlib.util,sys; spec=importlib.util.spec_from_file_location('gpu_queue._native',sys.argv[2]); native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native); sys.modules['gpu_queue._native']=native;\n"
        child = subprocess.Popen([sys.executable, '-c', bootstrap + script, str(self.state), str(EXTENSION)],
                                 env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertTrue(child.stdout.readline().strip())
            self.assertEqual(self.queue.health()['host_memory']['granted'], 1)
            child.communicate(timeout=5)
            deadline = time.monotonic() + 5
            while self.queue.health()['host_memory']['granted']:
                if time.monotonic() > deadline:
                    self.fail('crashed claim owner retained RAM admission')
                time.sleep(.02)
        finally:
            if child.poll() is None:
                child.kill(); child.communicate(timeout=5)

    def capacity(self):
        self.eventually(lambda: self.queue.health()['resources'])
        return self.queue.health()['resources']['memory_capacity_bytes']

    def run_owner(self, script, *arguments):
        bootstrap = "import importlib.util,sys; spec=importlib.util.spec_from_file_location('gpu_queue._native',sys.argv[2]); native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native); sys.modules['gpu_queue._native']=native;\n"
        environment = {**os.environ, 'PYTHONPATH': str(ROOT / 'python') + os.pathsep + os.environ.get('PYTHONPATH', '')}
        return subprocess.Popen([sys.executable, '-c', bootstrap + script, str(self.state), str(EXTENSION), *arguments],
                                env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_host_memory_owner_crash_keeps_living_registered_worker_charged(self):
        script = """
import os, subprocess, sys
from gpu_queue import CancelToken, HostMemoryClaim
claim = HostMemoryClaim(memory_bytes=8388608, state_dir=sys.argv[1])
claim.acquire(CancelToken())
worker = subprocess.Popen([sys.executable, '-S', '-c', 'import time; time.sleep(60)'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
claim.track_worker(worker.pid)
print(worker.pid, flush=True)
sys.stdin.read()
os._exit(0)
"""
        bootstrap = "import importlib.util,sys; spec=importlib.util.spec_from_file_location('gpu_queue._native',sys.argv[2]); native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native); sys.modules['gpu_queue._native']=native;\n"
        environment = {**os.environ, 'PYTHONPATH': str(ROOT / 'python') + os.pathsep + os.environ.get('PYTHONPATH', '')}
        owner = subprocess.Popen([sys.executable, '-c', bootstrap + script, str(self.state), str(EXTENSION)], env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        worker = 0
        try:
            worker = int(owner.stdout.readline())
            owner.communicate(timeout=5)
            time.sleep(.3)
            self.assertEqual(self.queue.health()['host_memory']['granted'], 1)
            os.kill(worker, signal.SIGTERM)
            deadline = time.monotonic() + 5
            while self.queue.health()['host_memory']['granted']:
                if time.monotonic() > deadline:
                    self.fail('terminated tracked worker retained RAM admission')
                time.sleep(.02)
        finally:
            if owner.poll() is None:
                owner.kill(); owner.communicate(timeout=5)
            if worker:
                try: os.kill(worker, signal.SIGKILL)
                except ProcessLookupError: pass

    def test_actual_compiler_chain_has_typed_results_and_execution_times(self):
        compiler = shutil.which('cc')
        self.assertIsNotNone(compiler, 'the package test environment must provide a C compiler')
        (self.directory / 'example.c').write_text('#include <stdio.h>\nint main(void){puts("42");return 0;}\n')
        obj = self.api.CompileJob('object', [compiler, '-c', 'example.c', '-o', 'example.o'], str(self.directory),
                                  expected_runtime_secs=60)
        link = self.api.CompileJob('link', [compiler, 'example.o', '-o', 'example'], str(self.directory),
                                   expected_runtime_secs=60, dependencies=['object'])
        declaration = self.api.CompileGroup('real-compiler', [obj, link])
        self.assertEqual(self.queue.submit(declaration), 'real-compiler')
        self.assertEqual(self.queue.submit(declaration), 'real-compiler')
        status = self.queue.wait('real-compiler', self.token())
        self.assertIsInstance(status, self.api.CompileStatus)
        self.assertTrue(status.successful)
        for result in status.jobs:
            self.assertIsInstance(result, self.api.CompileResult)
            self.assertEqual(result.returncode, 0)
            self.assertGreater(result.execution_seconds, 0)
            self.assertLessEqual(result.queued_at, result.started_at)
            self.assertLessEqual(result.started_at, result.finished_at)
            self.assertTrue(Path(result.log_path).exists())
        self.assertEqual(subprocess.check_output([str(self.directory / 'example')], text=True).strip(), '42')
        self.assertEqual(status.jobs[1].job_id, 'link')
        self.assertGreaterEqual(status.jobs[1].started_at, status.jobs[0].finished_at)
        self.assertFalse((BINS / 'compile-worker').exists(), 'obsolete worker binary must be removed from the release')

    def test_frozen_queue_accepts_concurrent_native_submissions(self):
        def submit(index):
            name = 'native-' + str(index)
            declaration = self.api.CompileGroup(name, [])
            self.queue.submit(declaration)
            return self.queue.wait(name, self.token()).successful
        with ThreadPoolExecutor(max_workers=32) as threads:
            self.assertTrue(all(threads.map(submit, range(128))))
        self.assertFalse(tuple(self.state.glob('*.lock')))

    def test_failure_keeps_exact_exit_code_and_failed_dependencies(self):
        failed = self.job('failed', 'raise SystemExit(7)')
        dependent = self.job('dependent', 'raise AssertionError("must not run")', dependencies=['failed'])
        self.queue.submit(self.api.CompileGroup('failures', [failed, dependent]))
        with self.assertRaises(self.api.CompilationFailed) as caught:
            self.queue.wait('failures', self.token())
        status = caught.exception.status
        self.assertTrue(status.complete)
        self.assertFalse(status.successful)
        self.assertEqual(status.jobs[0].returncode, 7)
        self.assertEqual(status.jobs[1].detail, 'compile prerequisite failed')
        self.assertIsNone(status.jobs[1].returncode)
        self.assertEqual(self.queue.wait('failures', self.token(), check=False).jobs[0].outcome, 'fail')

    def test_wait_releases_gil_and_stays_pending_until_completion(self):
        self.queue.submit(self.api.CompileGroup('waiting', [self.job('slow', 'import time;time.sleep(.6)')]))
        seen = threading.Event()
        worker = threading.Thread(target=lambda: (time.sleep(.05), seen.set()))
        worker.start()
        status = self.queue.wait('waiting', self.token())
        worker.join(timeout=2)
        self.assertTrue(seen.is_set())
        self.assertTrue(status.successful)
        self.assertEqual(status.jobs[0].job_id, 'slow')

    def test_signal_interrupts_a_parked_wait_and_keeps_the_job(self):
        self.queue.submit(self.api.CompileGroup('interrupted', [self.job('slow', 'import time;time.sleep(3)')]))
        owner = self.run_owner("""
from gpu_queue import CancelToken, CompilerQueue
print('waiting', flush=True)
try:
    CompilerQueue(state_dir=sys.argv[1]).wait('interrupted', CancelToken())
except KeyboardInterrupt:
    print('interrupted', flush=True)
""")
        try:
            self.assertEqual(owner.stdout.readline().strip(), 'waiting')
            time.sleep(.3)
            owner.send_signal(signal.SIGINT)
            output, _ = owner.communicate(timeout=5)
            self.assertEqual(output.strip(), 'interrupted')
        finally:
            if owner.poll() is None:
                owner.kill(); owner.communicate(timeout=5)
        self.assertTrue(self.queue.wait('interrupted', self.token()).successful)

    def eventually(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.02)

    def test_group_wait_is_parked_on_the_daemon_until_completion(self):
        release = self.directory / 'release'
        self.queue.submit(self.api.CompileGroup('parked', [self.job('held',
            f'import time\nfrom pathlib import Path\nwhile not Path({str(release)!r}).exists(): time.sleep(.01)')]))
        results = []
        waiter = threading.Thread(target=lambda: results.append(self.queue.wait('parked', self.token())))
        waiter.start()
        self.eventually(lambda: self.queue.health()['parked_group_waits'] == 1)
        release.touch()
        waiter.join(timeout=15)
        self.assertTrue(results[0].successful)
        self.assertEqual(self.queue.health()['parked_group_waits'], 0)

    def test_pending_host_memory_claim_stays_parked_until_its_owner_is_interrupted(self):
        owner = self.run_owner("""
from gpu_queue import HostMemoryClaim
try:
    with HostMemoryClaim(memory_bytes=int(sys.argv[3]), state_dir=sys.argv[1]):
        print('granted', flush=True)
except KeyboardInterrupt:
    print('interrupted', flush=True)
""", str(self.capacity()))
        try:
            self.eventually(lambda: self.queue.health()['host_memory']['parked_waits'] == 1)
            time.sleep(1)
            self.assertIsNone(owner.poll(), 'a pending claim must not expire')
            owner.send_signal(signal.SIGINT)
            output, _ = owner.communicate(timeout=10)
            self.assertEqual(output.strip(), 'interrupted')
        finally:
            if owner.poll() is None:
                owner.kill(); owner.communicate(timeout=5)
        self.eventually(lambda: self.queue.health()['host_memory']['parked_waits'] == 0)
        self.assertEqual(self.queue.health()['host_memory']['pending'], 0)
        self.assertEqual(self.queue.health()['host_memory']['granted'], 0)

    def test_explicit_running_cancellation_keeps_exact_reason(self):
        ready = self.directory / 'ready'
        self.queue.submit(self.api.CompileGroup('cancel', [self.job('running',
            f'import time\nfrom pathlib import Path\nPath({str(ready)!r}).touch()\ntime.sleep(60)')]))
        deadline = time.monotonic() + 10
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.02)
        self.queue.cancel('cancel', 'owner cancelled incomplete compilation', include_running=True)
        status = self.queue.wait('cancel', self.token(), check=False)
        self.assertEqual(status.jobs[0].outcome, 'cancelled')
        self.assertEqual(status.jobs[0].detail, 'owner cancelled incomplete compilation')
        self.assertNotEqual(status.jobs[0].returncode, 0)

    def test_native_declarations_reject_cycles_before_publication(self):
        first = self.job('first', 'pass', dependencies=['second'])
        second = self.job('second', 'pass', dependencies=['first'])
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            self.api.CompileGroup('cycle', [first, second])
        with self.assertRaises(ValueError):
            self.api.CompileJob('bad', [], str(self.directory), expected_runtime_secs=60)

    def test_wait_keeps_the_same_ids_across_graceful_service_replacement(self):
        ready = self.directory / 'ready'
        first = self.job('first', f'import time\nfrom pathlib import Path\nPath({str(ready)!r}).touch()\ntime.sleep(.8)')
        second = self.job('second', 'pass')
        self.queue.submit(self.api.CompileGroup('replacement',[first,second],max_running=1))
        deadline = time.monotonic()+10
        while not ready.exists():
            self.assertLess(time.monotonic(),deadline)
            time.sleep(.02)
        results, errors = [], []
        def wait():
            try:
                results.append(self.queue.wait('replacement', self.token()))
            except BaseException as error:
                errors.append(error)
        waiter = threading.Thread(target=wait)
        waiter.start()
        arguments = self.daemon.args
        self.daemon.terminate();self.daemon.wait(timeout=5)
        time.sleep(.1)
        self.daemon = subprocess.Popen(arguments,stdout=self.log,stderr=self.log,start_new_session=True)
        waiter.join(timeout=15)
        self.assertFalse(waiter.is_alive())
        self.assertFalse(errors,errors)
        self.assertEqual([j.job_id for j in results[0].jobs],['first','second'])
        self.assertTrue(results[0].successful)


    def python_environment(self):
        return {**os.environ, 'PYTHONPATH': str(ROOT / 'python') + os.pathsep + os.environ.get('PYTHONPATH', '')}

    def front_end(self, purpose, script, *arguments):
        """`host-claim` for 8 MiB, executing a Python program that loads this checkout's extension."""
        return subprocess.Popen([str(BINS / 'host-claim'), '--bytes', str(8 << 20), purpose, '--label', 'front-end',
                                 '--state-dir', str(self.state), '--', sys.executable, '-c', BOOTSTRAP + script,
                                 str(self.state), str(EXTENSION), *arguments],
                                env=self.python_environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def claims(self):
        return self.queue.health()['host_memory']['claims']

    def test_a_front_end_hands_its_claim_to_the_program_which_gives_it_to_its_child(self):
        child = """
import json, sys
from gpu_queue import HostMemoryClaim
sys.stdin.readline()
claim = HostMemoryClaim.inherited()
print(json.dumps(claim.release()), flush=True)
"""
        program = """
import json, os, subprocess, sys
from gpu_queue import HostMemoryClaim
claim = HostMemoryClaim.inherited()
child = subprocess.Popen([sys.executable, '-c', sys.argv[3], sys.argv[1], sys.argv[2]],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
claim.transfer(child.pid)
released, _ = child.communicate('go\\n', timeout=30)
print(json.dumps({'owner': os.getpid(), 'child': child.pid, 'code': child.returncode,
                  'released': json.loads(released)}), flush=True)
"""
        front_end = self.front_end('--host-only', program, BOOTSTRAP + child)
        output, errors = front_end.communicate(timeout=60)
        self.assertEqual(front_end.returncode, 0, errors)
        self.assertNotIn('identity', errors)
        report = json.loads(output)
        self.assertEqual(report['owner'], front_end.pid, 'the program keeps the front-end process')
        self.assertEqual(report['code'], 0)
        self.assertTrue(report['released']['released'])
        self.assertIn('observed_high_water_bytes', report['released'])
        self.assertEqual(self.claims(), [], 'no claim is left')

    def test_a_transferred_claim_refuses_its_previous_owner(self):
        program = """
import subprocess, sys
from gpu_queue import AuthorityUnavailable, HostMemoryClaim
claim = HostMemoryClaim.inherited()
child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
claim.transfer(child.pid)
try:
    HostMemoryClaim.inherited()
except AuthorityUnavailable:
    print('unavailable', flush=True)
except RuntimeError as error:
    print('refused:', error, flush=True)
child.communicate(timeout=10)
"""
        front_end = self.front_end('--host-only', program)
        output, errors = front_end.communicate(timeout=60)
        self.assertEqual(front_end.returncode, 0, errors)
        self.assertTrue(output.startswith('refused:'), output + errors)
        self.assertIn('transferred to', output)

    def test_front_end_claims_show_their_purpose_and_python_claims_show_none(self):
        for flag, purpose in [('--gpu-place', 'gpu_place'), ('--host-only', 'host_only')]:
            front_end = self.front_end(flag, 'import sys\nsys.stdin.readline()')
            try:
                self.eventually(lambda: [c['state'] for c in self.claims()] == ['granted'])
                claim, = self.claims()
                self.assertEqual(claim['purpose'], purpose)
                self.assertEqual(claim['owner_pid'], front_end.pid)
            finally:
                front_end.communicate('\n', timeout=30)
            self.assertEqual(front_end.returncode, 0)
            self.eventually(lambda: self.claims() == [])
        with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state)):
            claim, = self.claims()
            self.assertEqual(claim['purpose'], None)
        self.assertEqual(self.api.LARGE_REQUEST, 10_000_000_000)

    def test_a_package_names_the_executables_of_its_own_build(self):
        named = {name: os.fspath(path) for name, path in self.api.EXECUTABLES.items()}
        built = {name: str(Path(PACKAGE_BIN) / name)
                 for name in ('gpu-run', 'host-claim', 'gpu-switch', 'gpu-queue-mux')}
        self.assertEqual(named, built if PACKAGE_BIN else {})
        self.assertTrue(all(os.access(path, os.X_OK) for path in named.values()), named)

    def test_inheriting_without_a_front_end_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'HOST_MEMORY_CLAIM'):
            self.api.HostMemoryClaim.inherited()

    def test_a_group_result_sink_receives_its_results_before_the_wait_is_answered(self):
        sink = self.directory / 'compile-results'
        sink.mkdir()
        group = self.api.CompileGroup('sunk', [self.job('sunk', 'pass')], result_sink=str(sink))
        self.assertEqual(str(group.result_sink), str(sink))
        self.assertEqual(str(self.api.CompileGroup.from_json(group.to_json()).result_sink), str(sink))
        self.assertEqual(self.api.CompileGroup('plain', [self.job('plain', 'pass')]).result_sink, None)
        self.queue.submit(group)
        status = self.queue.wait('sunk', self.token())
        self.assertEqual(status.result_sink_error, None)
        published = json.loads((sink / 'sunk.results.json').read_text())
        self.assertEqual(published['jobs'][0]['outcome'], 'success')
        self.assertEqual(published['jobs'][0]['job_id'], 'sunk')
        with self.assertRaisesRegex(ValueError, 'absolute'):
            self.api.CompileGroup('relative', [self.job('relative', 'pass')], result_sink='compile-results')

    def owner(self, script, *arguments):
        """A Python program that loads this checkout's extension, with its standard streams piped."""
        return subprocess.Popen([sys.executable, '-c', BOOTSTRAP + script, str(self.state), str(EXTENSION), *arguments],
                                env=self.python_environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def held_group(self, name):
        """A group whose job runs until the returned file exists."""
        release = self.directory / (name + '.release')
        self.queue.submit(self.api.CompileGroup(name, [self.job(name, (
            f'import time\nfrom pathlib import Path\nwhile not Path({str(release)!r}).exists(): time.sleep(.01)'))]))
        return release

    def parked_waits(self):
        health = self.queue.health()
        return health['parked_group_waits'], health['host_memory']['parked_waits']

    def assert_unavailable(self, error, operation):
        self.assertIs(type(error), self.api.AuthorityUnavailable)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual((error.source, error.operation), ('compile service', operation))

    def test_constructors_without_a_state_directory_raise_authority_unavailable(self):
        missing = str(self.directory / 'never-made')
        for construct in (lambda: self.api.CompilerQueue(state_dir=missing),
                          lambda: self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=missing)):
            with self.assertRaises(self.api.AuthorityUnavailable) as caught:
                construct()
            self.assert_unavailable(caught.exception, 'state_dir')
        self.assertEqual((self.api.AuthorityUnavailable('x').source, self.api.AuthorityUnavailable('x').operation),
                         (None, None))

    def test_refusals_and_local_validation_keep_their_types(self):
        refusals = [lambda: self.queue.wait('unknown-group', self.token()),
                    lambda: self.queue.cancel('unknown-group', ' '),
                    lambda: self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state)).track_worker(1)]
        for refused in refusals:
            with self.assertRaises(RuntimeError) as caught:
                refused()
            self.assertNotIsInstance(caught.exception, self.api.AuthorityUnavailable)
        with self.assertRaises(ValueError):
            self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state), priority=128)
        with self.assertRaises(TypeError):
            self.queue.wait('unknown-group')

    def endpoint(self, state, respond):
        """A stand-in compile service at `state`. It answers each connection in a thread of its own with
        `respond(request, connection)`, and records every request it reads, in order, in the returned list. A
        client that leaves before its answer is no error. Close the returned socket to end it."""
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(address(state))
        listener.listen()
        received = []
        def answer(connection):
            with connection, contextlib.suppress(ConnectionError):
                line = connection.makefile('rb').readline()
                if line:
                    request = json.loads(line)
                    received.append(request)
                    respond(request, connection)
        def accept():
            while True:
                try:
                    connection, _ = listener.accept()
                except OSError:
                    return
                threading.Thread(target=answer, args=(connection,), daemon=True).start()
        threading.Thread(target=accept, daemon=True).start()
        return listener, received

    def lacking(self, state):
        """A compile service of an earlier generation at `state`: it answers every request with a health that
        names no capability. Close the returned socket to end it."""
        listener, _ = self.endpoint(state, lambda request, connection: answered(connection, EARLIER_HEALTH))
        return listener

    def stand_in(self, respond):
        """A stand-in compile service (`endpoint`) in a state directory of its own, ended with the test: that
        directory and the requests it received."""
        state = self.directory / 'stand-in'
        state.mkdir()
        listener, received = self.endpoint(state, respond)
        self.addCleanup(listener.close)
        return str(state), received

    def test_a_missing_capability_is_an_outage_as_before(self):
        claim = self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state))
        claim.acquire(self.token())
        self.daemon.kill()
        self.daemon.wait(timeout=10)
        lacking = self.lacking(self.state)
        child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
        try:
            with self.assertRaisesRegex(self.api.AuthorityUnavailable, 'lacks the transfer capability') as caught:
                claim.transfer(child.pid)
            self.assert_unavailable(caught.exception, 'health')
        finally:
            child.communicate(timeout=5)
            claim.release()
            lacking.close()

    def test_a_front_end_hands_its_outage_to_the_binding_reader(self):
        state = self.directory / 'lacking'
        state.mkdir()
        lacking = self.lacking(state)
        recorded = self.directory / 'attempt.outage.json'
        self.assertIsNone(self.api.FrontEndOutage.read(str(recorded)))
        environment = {name: value for name, value in os.environ.items() if name != 'GPU_QUEUE_PLACE'}
        try:
            front_end = subprocess.run([str(BINS / 'host-claim'), '--bytes', str(8 << 20), '--host-only',
                                        '--state-dir', str(state), '--outage-file', str(recorded), '--', 'true'],
                                       env=environment, capture_output=True, text=True, timeout=60)
        finally:
            lacking.close()
        self.assertEqual(front_end.returncode, 75, front_end.stderr)
        outage = self.api.FrontEndOutage.read(recorded)
        self.assertEqual((outage.source, outage.operation), ('compile service', 'health'))
        self.assertIn('lacks the transfer capability', outage.reason)
        self.assertIn(f'host-claim: {outage.reason}', front_end.stderr)
        recorded.write_text('{"source":')
        with self.assertRaises(ValueError):
            self.api.FrontEndOutage.read(recorded)

    def test_a_token_from_another_thread_ends_a_parked_wait_and_the_group_remains(self):
        release = self.held_group('kept')
        token = self.api.CancelToken()
        with ThreadPoolExecutor(max_workers=1) as threads:
            waiting = threads.submit(self.queue.wait, 'kept', token)
            self.eventually(lambda: self.parked_waits()[0] == 1)
            token.cancel()
            token.cancel()
            cancelled = time.monotonic()
            with self.assertRaises(asyncio.CancelledError):
                waiting.result(timeout=10)
            self.assertLess(time.monotonic() - cancelled, 1)
        self.assertTrue(token.cancelled)
        self.eventually(lambda: self.parked_waits()[0] == 0)
        self.assertFalse(self.queue.status('kept').complete, 'a local cancellation withdraws nothing')
        release.touch()
        self.assertTrue(self.queue.wait('kept', self.token()).successful, 'a later wait reattaches')

    def test_a_token_cancelled_first_parks_nothing_and_tokens_are_independent(self):
        release = self.held_group('independent')
        first = self.api.CancelToken()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            self.queue.wait('independent', first)
        self.assertEqual(self.parked_waits(), (0, 0))
        cancelled, kept = self.api.CancelToken(), self.api.CancelToken()
        with ThreadPoolExecutor(max_workers=2) as threads:
            ended = threads.submit(self.queue.wait, 'independent', cancelled)
            waited = threads.submit(self.queue.wait, 'independent', kept)
            self.eventually(lambda: self.parked_waits()[0] == 2)
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                ended.result(timeout=10)
            self.assertFalse(kept.cancelled)
            release.touch()
            self.assertTrue(waited.result(timeout=30).successful)

    def test_a_token_racing_an_answer_gives_the_answer_or_a_local_cancellation(self):
        self.queue.submit(self.api.CompileGroup('answered', []))
        for _ in range(20):
            token = self.api.CancelToken()
            racer = threading.Thread(target=token.cancel)
            racer.start()
            try:
                self.assertTrue(self.queue.wait('answered', token).complete)
            except asyncio.CancelledError:
                pass
            racer.join()

    def test_a_cancelled_acquisition_raises_cancelled_error_and_releases_its_claim(self):
        claim = self.api.HostMemoryClaim(memory_bytes=self.capacity(), state_dir=str(self.state), label='cancelled')
        token = self.api.CancelToken()
        with ThreadPoolExecutor(max_workers=1) as threads:
            acquiring = threads.submit(claim.acquire, token)
            self.eventually(lambda: self.parked_waits()[1] == 1)
            token.cancel()
            with self.assertRaises(asyncio.CancelledError):
                acquiring.result(timeout=20)
        self.assertEqual(self.claims(), [], 'the failed acquisition released its claim')

    def test_a_token_cancelled_before_acquisition_starts_sends_nothing(self):
        state, received = self.stand_in(lambda request, connection: answered(connection, CAPABLE_HEALTH))
        token = self.api.CancelToken()
        token.cancel()
        claim = self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=state)
        started = time.monotonic()
        with self.assertRaises(asyncio.CancelledError):
            claim.acquire(token)
        del claim
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(received, [], 'neither the acquisition nor its cleanup sent anything')

    def test_cancelling_an_acquisition_while_its_probe_is_pending_releases_its_claim_at_once(self):
        parked, probing, ended = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(ended.set)
        healths = []
        def health(connection):
            """The capability check is answered; the parked wait's probe stays pending."""
            healths.append(connection)
            if len(healths) == 1:
                return answered(connection, CAPABLE_HEALTH)
            probing.set()
            ended.wait()
        replies = {'health': health,
                   'host_memory_register': lambda connection: answered(connection, {'state': 'pending', 'warnings': []}),
                   'host_memory_wait': lambda connection: (parked.set(), ended.wait()),
                   'host_memory_release': lambda connection: answered(connection, {'released': True})}
        state, received = self.stand_in(lambda request, connection: replies[request['op']](connection))
        token = self.api.CancelToken()
        claim = self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=state)
        with ThreadPoolExecutor(max_workers=1) as threads:
            acquiring = threads.submit(claim.acquire, token)
            self.assertTrue(parked.wait(timeout=10) and probing.wait(timeout=10), received)
            token.cancel()
            cancelled = time.monotonic()
            with self.assertRaises(asyncio.CancelledError):
                acquiring.result(timeout=10)
            self.assertLess(time.monotonic() - cancelled, 1)
        del claim
        operations = [request['op'] for request in received]
        self.assertEqual(sorted(operations), sorted(['host_memory_register', 'health', 'host_memory_wait', 'health',
                                                     'host_memory_release']), 'no cancel, no abandon')
        self.assertEqual(operations[-1], 'host_memory_release', 'the failed acquisition released its claim last')

    def test_cancellation_racing_a_grant_ends_granted_or_cancelled_with_one_release(self):
        racing = []
        def grant(connection):
            """Grants the claim, its acquisition's token cancelled just before the grant in odd rounds and just
            after it in every round."""
            token = racing[-1]
            if len(racing) % 2:
                token.cancel()
            answered(connection, {'state': 'granted'})
            token.cancel()
        def respond(request, connection):
            if request['op'] == 'host_memory_wait':
                return grant(connection)
            answered(connection, CAPABLE_HEALTH)
        state, received = self.stand_in(respond)
        outcomes = []
        for _ in range(20):
            token = self.api.CancelToken()
            racing.append(token)
            claim = self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=state)
            started = time.monotonic()
            try:
                claim.acquire(token)
                claim.release()
                outcomes.append('granted')
            except asyncio.CancelledError:
                outcomes.append('cancelled')
            self.assertLess(time.monotonic() - started, 5, outcomes)
            claim_id = claim.claim_id
            del claim
            operations = [request['op'] for request in received if request.get('claim_id') == claim_id]
            self.assertEqual(operations, ['host_memory_register', 'host_memory_wait', 'host_memory_release'], outcomes)
        self.assertIn('cancelled', outcomes)
        self.assertNotIn('cancel', [request['op'] for request in received])

    @unittest.skipUnless(OUTAGE_GATES, 'outage gate 1: about 70 s')
    def test_every_rpc_of_both_bindings_raises_authority_unavailable_without_a_service(self):
        """Each RPC-bearing method with valid inputs; local getters and unattempted cleanup send nothing."""
        granted = """
import json, subprocess, sys
from gpu_queue import AuthorityUnavailable, CancelToken, HostMemoryClaim
claim = HostMemoryClaim(memory_bytes=8388608, state_dir=sys.argv[1])
claim.acquire(CancelToken())
child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
print('ready', flush=True)
sys.stdin.readline()
calls = {'transfer': lambda: claim.transfer(child.pid), 'track_worker': lambda: claim.track_worker(child.pid),
         'settle': lambda: claim.settle(512 << 20),
         'release': claim.release, 'exit': lambda: claim.__exit__(None, None, None)}
try:
    calls[sys.argv[3]]()
    print(json.dumps(None), flush=True)
except AuthorityUnavailable as error:
    print(json.dumps([type(error).__name__, isinstance(error, RuntimeError), error.source, error.operation]), flush=True)
child.communicate()
"""
        delegated = {'transfer': 'health', 'track_worker': 'host_memory_track', 'settle': 'host_memory_settle',
                     'release': 'host_memory_release', 'exit': 'host_memory_release'}
        owners = {method: self.owner(granted, method) for method in delegated}
        for owner in owners.values():
            self.assertEqual(owner.stdout.readline().strip(), 'ready')
        pending = self.api.HostMemoryClaim(memory_bytes=self.capacity(), state_dir=str(self.state))
        waiting = ThreadPoolExecutor(max_workers=1).submit(pending.acquire, self.token())
        self.eventually(lambda: self.parked_waits()[1] == 1)
        self.daemon.kill()
        self.daemon.wait(timeout=10)
        handed = {**self.python_environment(), 'HOST_MEMORY_CLAIM': json.dumps(
            {'claim_id': 'absent', 'memory_bytes': 8 << 20, 'state_dir': str(self.state)})}
        inherited = subprocess.Popen([sys.executable, '-c', BOOTSTRAP + """
import json
from gpu_queue import AuthorityUnavailable, HostMemoryClaim
try:
    HostMemoryClaim.inherited()
except AuthorityUnavailable as error:
    print(json.dumps([type(error).__name__, isinstance(error, RuntimeError), error.source, error.operation]))
""", str(self.state), str(EXTENSION)], env=handed, stdout=subprocess.PIPE, text=True)
        started = time.monotonic()
        for owner in owners.values():
            owner.stdin.write('\n')
            owner.stdin.flush()
        group = self.api.CompileGroup('absent', [self.job('absent', 'pass')])
        def entered():
            with self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state)):
                pass
        local = {'submit': (lambda: self.queue.submit(group), 'submit_group'),
                 'status': (lambda: self.queue.status('absent'), 'group_status'),
                 'wait': (lambda: self.queue.wait('absent', self.token()), 'group_wait'),
                 'cancel': (lambda: self.queue.cancel('absent', 'absent service'), 'cancel'),
                 'health': (self.queue.health, 'health'),
                 'acquire': (lambda: self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state))
                             .acquire(self.token()), 'host_memory_register'),
                 'enter': (entered, 'host_memory_register')}
        with self.subTest(method='host_claim_waiter'), self.assertRaises(self.api.AuthorityUnavailable):
            self.api.HostClaimWaiter(state_dir=str(self.state))
        with ThreadPoolExecutor(max_workers=len(local)) as threads:
            calls = {name: threads.submit(call) for name, (call, _) in local.items()}
            for name, (_, operation) in local.items():
                with self.subTest(method=name), self.assertRaises(self.api.AuthorityUnavailable) as caught:
                    calls[name].result(timeout=AUTHORITY_PATIENCE + PROBE_INTERVAL + TOLERANCE + 30)
                self.assert_unavailable(caught.exception, operation)
        with self.assertRaises(self.api.AuthorityUnavailable) as caught:
            waiting.result(timeout=AUTHORITY_PATIENCE + PROBE_INTERVAL + CLEANUP_PATIENCE + TOLERANCE)
        self.assert_unavailable(caught.exception, 'host_memory_wait')
        for method, operation in delegated.items():
            with self.subTest(method=method):
                output, errors = owners[method].communicate(timeout=AUTHORITY_PATIENCE + TOLERANCE + 30)
                self.assertEqual(json.loads(output), ['AuthorityUnavailable', True, 'compile service', operation],
                                 errors)
        output, _ = inherited.communicate(timeout=AUTHORITY_PATIENCE + TOLERANCE + 30)
        self.assertEqual(json.loads(output), ['AuthorityUnavailable', True, 'compile service', 'host_memory_status'])
        self.assertLess(time.monotonic() - started, AUTHORITY_PATIENCE + PROBE_INTERVAL + TOLERANCE + 15)

    @unittest.skipUnless(OUTAGE_GATES, 'outage gate 7: about 10 s')
    def test_a_failed_release_then_destruction_keep_the_programs_status_within_the_cleanup_deadline(self):
        owner = self.owner("""
import time
from gpu_queue import AuthorityUnavailable, CancelToken, HostMemoryClaim
claim = HostMemoryClaim(memory_bytes=8388608, state_dir=sys.argv[1])
claim.acquire(CancelToken())
print('granted', flush=True)
sys.stdin.readline()
started = time.monotonic()
try:
    claim.release()
except AuthorityUnavailable as error:
    print('unavailable', time.monotonic() - started, flush=True)
del claim
print('destroyed', time.monotonic() - started, flush=True)
sys.exit(3)
""")
        try:
            self.assertEqual(owner.stdout.readline().strip(), 'granted')
            self.daemon.kill()
            self.daemon.wait(timeout=10)
            started = time.monotonic()
            output, errors = owner.communicate('\n', timeout=60)
            exited = time.monotonic() - started
        finally:
            if owner.poll() is None:
                owner.kill(); owner.communicate(timeout=5)
        self.assertEqual(owner.returncode, 3, errors)
        released, destroyed = (float(line.split()[1]) for line in output.splitlines())
        self.assertTrue(output.startswith('unavailable'), output)
        self.assertGreaterEqual(released, CLEANUP_PATIENCE - .5)
        self.assertLessEqual(destroyed, CLEANUP_PATIENCE + TOLERANCE)
        self.assertLessEqual(exited, CLEANUP_PATIENCE + TOLERANCE)
        self.assertEqual(errors.count('remains bound to its process lifetime'), 1, errors)

    def test_a_release_is_published_without_a_sync_and_the_daemon_keeps_serving(self):
        claim = self.api.HostMemoryClaim(memory_bytes=8 << 20, state_dir=str(self.state))
        claim.acquire(self.token())
        self.assertEqual(self.claims()[0]['state'], 'granted')
        os.chmod(self.state, 0o300)
        try:
            claim.release()
        finally:
            os.chmod(self.state, 0o700)
        saved = json.loads((self.state / 'host-memory.json').read_text())
        self.assertEqual(saved['claims'], {}, 'the release was published')
        self.assertEqual(self.claims(), [], 'the daemon serves on')
        self.checked()

    def test_a_group_published_but_not_synced_stops_the_daemon_and_its_restart_restores_its_party(self):
        groups = self.state / 'groups'
        job = self.api.CompileJob('g-true', [shutil.which('true')], str(self.directory), expected_runtime_secs=10,
                                  memory_bytes=16 << 20)
        os.chmod(groups, 0o300)
        try:
            submitted = lambda: self.queue.submit(self.api.CompileGroup('g', [job]))
            outcome, seconds = self.unavailable_or_refused(submitted, 'could not be synced')
            print(f'the submission raised the {outcome} after {seconds:.1f} s', file=sys.stderr)
            self.stopped()
        finally:
            os.chmod(groups, 0o700)
        self.daemon = self.serve()
        self.assertEqual([result.job_id for result in self.queue.status('g').jobs], ['g-true'])
        control = self.api.CompileGroup('h', [self.job('h', 'pass')])
        answer = self.requested({'protocol': 1, 'op': 'submit_group', 'group': control.to_json()})
        self.assertTrue(answer['ok'], answer)
        self.assertEqual(json.loads((groups / 'g.json').read_text())['party'], answer['value']['party'])
        self.assertFalse((self.state / 'parties' / 'g.json').exists())

    @unittest.skipUnless(SCOPE_GATES, 'scope gate: a daemon in a transient scope needs a user manager')
    def test_a_waiting_claims_records_name_its_party_from_listing_to_head_grant(self):
        memory, declared, large_request, aged_secs = 8 * GIB, 4 * GIB, 10_000_000_000, 30
        available = int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')).split()[1]) * 1024
        self.assertGreaterEqual(available, memory + 4 * GIB, 'precondition: MemAvailable is at least M + 4 GiB')
        state = self.directory / 'scoped'
        state.mkdir()
        log_path = daemon_log.path(self.id() + '.scoped')
        log = log_path.open('wb')
        unit = f'pa-t66-{os.getpid()}-{time.monotonic_ns()}'
        daemon = subprocess.Popen(['systemd-run', '--user', '--scope', '--quiet', f'--unit={unit}', '-p', f'MemoryMax={memory}', '--',
                                   str(BINS / 'compile-queue'), '--state-dir', str(state), '--minimum-ram', '0', '--average-ram', '1048576'],
                                  stdout=log, stderr=log)
        def stopped():
            daemon.terminate()
            try:
                daemon.wait(timeout=10)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=10)
            subprocess.run(['systemctl', '--user', 'stop', f'{unit}.scope'], capture_output=True)
            log.close()
        self.addCleanup(stopped)
        queue = self.api.CompilerQueue(state_dir=str(state), request_timeout=5)
        deadline = time.monotonic() + 10
        while True:
            try:
                health = queue.health()
                if health['resources'] != None:
                    break
            except RuntimeError:
                pass
            self.assertLess(time.monotonic(), deadline, log_path.read_text())
            time.sleep(.1)
        self.assertEqual(health['resources']['memory_capacity_bytes'], memory, 'precondition: the scope sets the capacity')
        self.assertGreaterEqual(health['resources']['available_memory_bytes'], memory - GIB, 'precondition: nothing binds below the scope')
        job = self.api.CompileJob('support-job', [shutil.which('sleep'), '600'], str(self.directory), expected_runtime_secs=600, memory_bytes=declared)
        queue.submit(self.api.CompileGroup('support', [job]))
        deadline = time.monotonic() + 10
        while queue.health()['running'] != 1:
            self.assertLess(time.monotonic(), deadline, 'the supporting compile runs within 10 s')
            time.sleep(.1)
        health = queue.health()
        left = health['host_memory']['admissible_bytes']
        serviceable = health['resources']['available_memory_bytes'] - health['resources']['reserved_memory_bytes'] + declared
        size = left + (serviceable - left) // 2
        size -= size % (1 << 20)
        self.assertLessEqual(left + GIB, size)
        self.assertLessEqual(size + GIB, serviceable)
        self.assertLessEqual(size, large_request)
        claim = self.api.HostMemoryClaim(memory_bytes=size, state_dir=str(state))
        claim_id = claim.claim_id
        granted = []
        acquisition = threading.Thread(target=lambda: (claim.acquire(self.token()), granted.append(time.monotonic())))
        registered = time.monotonic()
        acquisition.start()
        self.addCleanup(lambda: granted and claim.release())
        registration = None
        while True:
            health = queue.health()
            shown = [entry for entry in health['host_memory']['claims'] if entry['claim_id'] == claim_id]
            if shown:
                entry, = shown
                registration = {'claim': {'claim': claim_id, 'order': entry['order']}}
                self.assertEqual(entry['state'], 'pending')
                self.assertLess(health['host_memory']['admissible_bytes'], size)
                if time.monotonic() - registered > aged_secs + 1:
                    self.assertIn('aged', entry['waiting'])
            resources = health['resources']
            self.assertEqual(resources['memory_capacity_bytes'], memory)
            self.assertGreaterEqual(resources['available_memory_bytes'] - resources['reserved_memory_bytes'] + declared, size + 512 * (1 << 20))
            self.assertEqual(health['running'], 1, 'the supporting compile still runs')
            if registration != None and (health['heads']['aged'] or {}).get('request') == registration:
                break
            self.assertLess(time.monotonic() - registered, aged_secs + 15, 'the claim holds the aged head in time')
            time.sleep(1)
        party = entry['party']
        cancelled = time.monotonic()
        queue.cancel('support', 'the head is chosen', include_running=True)
        acquisition.join(timeout=15)
        self.assertTrue(granted and granted[0] - cancelled <= 15, 'the acquisition returns granted within 15 s of the cancellation')
        records = instances(log_path.read_text())
        self.assertEqual(len(records), 1, 'one instance')
        lines, = records.values()
        check = subprocess.run([str(BINS / 'compile-queue'), '--check-admission-records'], input='\n'.join(lines) + '\n',
                               capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        parsed = completed(lines)
        listed_at = next(index for index, record in enumerate(parsed)
                         for step in record['aged']['steps'] if step['step'] == 'chosen'
                         for listed in step['listed'] if listed['candidate']['id'] == registration and listed['party'] == party)
        chosen = parsed[listed_at]
        self.assertGreaterEqual(chosen['serviceable'], size)
        self.assertTrue(any(entry['event'] == 'reserved' and entry['request'] == registration for entry in chosen['admitted']),
                        'the head did not fit when it was chosen')
        self.assertTrue(any(entry['event'] == 'granted' and entry['claim'] == claim_id and entry['order'] == registration['claim']['order']
                            and entry['head'] and entry['class'] == 'ordinary' and entry['party'] == party
                            for record in parsed[listed_at + 1:] for entry in record['admitted']), 'the head grant names its party')

    def test_host_memory_settle_frees_unused_reservation_for_waiting_claim(self):
        self.assertIn('claim_settle', self.queue.health()['capabilities'])
        big = 256 << 20
        with self.api.HostMemoryClaim(memory_bytes=big, state_dir=str(self.state), label='big-settled') as claim:
            before = self.queue.health()['host_memory']
            self.assertEqual(before['claimed_bytes'], big)
            settled = claim.settle(16 << 20)
            self.assertEqual(settled['memory_bytes'], big)
            self.assertIsNotNone(settled['settled_bytes'])
            self.assertLess(settled['effective_memory_bytes'], big)
            # Monotonic: a larger headroom never raises the settled reservation.
            wider = claim.settle(64 << 20)
            self.assertEqual(wider['effective_memory_bytes'], settled['effective_memory_bytes'])
            self.eventually(lambda: self.queue.health()['host_memory']['claimed_bytes'] == settled['effective_memory_bytes'])

    @unittest.skipUnless(LEGACY_EXTENSION, 'requires a generation-16 client extension')
    def test_a_generation_16_client_acquires_and_releases_against_generation_17(self):
        script = """
claim = native.HostMemoryClaim(memory_bytes=8388608, state_dir=sys.argv[1], label='gen 16')
claim.acquire()
print('granted', flush=True)
sys.stdin.readline()
claim.release()
print('released', flush=True)
"""
        owner = subprocess.Popen([sys.executable, '-c', BOOTSTRAP + script, str(self.state), LEGACY_EXTENSION],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(owner.stdout.readline().strip(), 'granted')
            claim, = self.claims()
            self.assertEqual(claim['label'], 'gen 16')
            self.assertEqual(claim['party'], unit(own_cgroup()), 'its owner is this test\'s child, in its cgroup')
            self.assertEqual(claim['purpose'], None, 'a gen-16 client declares no purpose')
            output, errors = owner.communicate('\n', timeout=30)
            self.assertEqual(output.strip(), 'released', errors)
            self.assertEqual(owner.returncode, 0, errors)
        finally:
            if owner.poll() == None:
                owner.kill(); owner.communicate(timeout=5)
        self.assertEqual(self.claims(), [])

    def mux_executable(self):
        return os.fspath(self.api.EXECUTABLES.get('gpu-queue-mux', BINS / 'gpu-queue-mux'))

    @staticmethod
    def vm_rss_kib(pid):
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
        raise AssertionError(f'VmRSS missing for pid {pid}')

    @staticmethod
    def read_line_timeout(fd, buffer, timeout=5.0):
        deadline = time.monotonic() + timeout
        while True:
            newline = buffer.find(b'\n')
            if newline != -1:
                line = bytes(buffer[:newline])
                del buffer[:newline + 1]
                return line.decode()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'timed out reading line (buffered={bytes(buffer)!r})')
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError(f'unexpected EOF (buffered={bytes(buffer)!r})')
            buffer.extend(chunk)

    @staticmethod
    def write_all(fd, data):
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]

    def test_host_claim_waiter_raises_authority_unavailable_without_a_service(self):
        missing = str(self.directory / 'never-made')
        with self.assertRaises(self.api.AuthorityUnavailable):
            self.api.HostClaimWaiter(state_dir=missing)
        absent = self.directory / 'no-service'
        absent.mkdir()
        with self.assertRaises(self.api.AuthorityUnavailable):
            self.api.HostClaimWaiter(state_dir=str(absent))

    def test_health_reports_generation_30_capabilities(self):
        health = self.queue.health()
        capabilities = health['capabilities']
        for capability in ('claim_handoff', 'host_tasks', 'remote_compile_slots'):
            self.assertIn(capability, capabilities)
        if 'service_generation' in health:
            self.assertGreaterEqual(health['service_generation'], 30)
        generation = subprocess.check_output(
            [str(BINS / 'compile-queue'), '--service-generation'], text=True, timeout=5
        )
        self.assertGreaterEqual(int(generation.strip()), 30)

    def test_host_claim_waiter_registers_transfers_and_cleans_up(self):
        child_script = """
import json, os, sys
from gpu_queue import HostMemoryClaim
os.environ['HOST_MEMORY_CLAIM'] = sys.stdin.readline().strip()
claim = HostMemoryClaim.inherited()
settled = claim.settle(4 << 20)
print(json.dumps({'claim_id': claim.claim_id, 'memory_bytes': settled['memory_bytes']}), flush=True)
sys.stdin.readline()
print(json.dumps(claim.release()), flush=True)
"""
        waiter = self.api.HostClaimWaiter(state_dir=str(self.state))
        child = None
        try:
            self.assertIsInstance(waiter.fd, int)
            self.assertGreaterEqual(waiter.fd, 0)
            claim_a = waiter.register(memory_bytes=8 << 20, label='mux-a', purpose='host_only')
            claim_b = waiter.register(memory_bytes=8 << 20, label='mux-b')
            self.assertNotEqual(claim_a, claim_b)

            granted = {}
            deadline = time.monotonic() + 5.0
            while len(granted) < 2:
                event = waiter.next_event(timeout=max(0.05, deadline - time.monotonic()))
                self.assertIsNotNone(event, f'timed out waiting for grants: {granted}')
                self.assertEqual(event['event'], 'granted', event)
                self.assertIsInstance(event['handoff_deadline'], float)
                granted[event['claim_id']] = event
            self.assertEqual(set(granted), {claim_a, claim_b})
            self.assertIsNone(waiter.next_event(self.token(), timeout=0.05))

            child = self.owner(child_script)
            handover = waiter.transfer(claim_a, child.pid)
            parsed = json.loads(handover)
            self.assertEqual((parsed['claim_id'], parsed['memory_bytes']), (claim_a, 8 << 20))
            self.assertEqual(os.path.realpath(parsed['state_dir']), os.path.realpath(self.state))

            child.stdin.write(handover + '\n')
            child.stdin.flush()
            adopted = json.loads(child.stdout.readline())
            self.assertEqual(adopted, {'claim_id': claim_a, 'memory_bytes': 8 << 20})

            waiter.close()
            self.eventually(lambda: [c['claim_id'] for c in self.claims()] == [claim_a])
            remaining, = self.claims()
            self.assertEqual(remaining['owner_pid'], child.pid)

            output, errors = child.communicate('release\n', timeout=10)
            self.assertEqual(child.returncode, 0, errors)
            self.assertTrue(json.loads(output)['released'])
            self.eventually(lambda: self.claims() == [])
        finally:
            waiter.close()
            if child is not None:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream is not None:
                        with contextlib.suppress(OSError):
                            stream.close()

    def test_host_claim_waiter_fork_inherited_close_and_cancel(self):
        script = """
import os, sys
from gpu_queue import HostClaimWaiter
with HostClaimWaiter(state_dir=sys.argv[1]) as waiter:
    parent_fd = waiter.fd
    assert isinstance(parent_fd, int) and parent_fd >= 0
    c1 = waiter.register(memory_bytes=8 << 20, label='before-fork', purpose='host_only')
    ev1 = waiter.next_event(timeout=5.0)
    assert ev1 is not None and ev1['event'] == 'granted' and ev1['claim_id'] == c1, ev1
    pid = os.fork()
    if pid == 0:
        try:
            os.fstat(parent_fd)
        except OSError:
            pass
        else:
            os._exit(3)
        waiter.inherited_close()
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0, status
    c2 = waiter.register(memory_bytes=8 << 20, label='after-fork')
    ev2 = waiter.next_event(timeout=5.0)
    assert ev2 is not None and ev2['event'] == 'granted' and ev2['claim_id'] == c2, ev2
    waiter.cancel(c1)
    waiter.cancel(c2)
print('ok', flush=True)
"""
        proc = self.owner(script)
        try:
            output, errors = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, errors)
            self.assertEqual(output.strip(), 'ok', errors)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)
        self.eventually(lambda: self.claims() == [])

    def test_execution_class_host_runs_with_claim_log_path_and_cancel_file(self):
        with self.assertRaises(ValueError):
            self.api.CompileJob('bad-class', [sys.executable, '-S', '-c', 'pass'], str(self.directory),
                                execution_class='unknown')
        with self.assertRaises(ValueError):
            self.api.CompileJob('rel-log', [sys.executable, '-S', '-c', 'pass'], str(self.directory),
                                execution_class='host', log_path='relative.log')
        with self.assertRaises(ValueError):
            self.api.CompileJob('rel-cancel', [sys.executable, '-S', '-c', 'pass'], str(self.directory),
                                execution_class='host', cancel_file='relative.cancel')

        log_path = self.directory / 'host-ok.log'
        cancel_file = self.directory / 'host-ok.cancel'
        pythonpath = str(ROOT / 'python') + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
        script = """
import os, sys
from gpu_queue import HostMemoryClaim
assert 'HOST_MEMORY_CLAIM' in os.environ, 'HOST_MEMORY_CLAIM missing'
claim = HostMemoryClaim.inherited()
settled = claim.settle(4 << 20)
assert settled['memory_bytes'] == 16 * 1024 * 1024, settled
print('HOST_STDOUT_MARKER:' + claim.claim_id, flush=True)
print('HOST_STDERR_MARKER:' + str(claim.memory_bytes), file=sys.stderr, flush=True)
"""
        host_job = self.api.CompileJob(
            'host-ok',
            [sys.executable, '-c', BOOTSTRAP + script, str(self.state), str(EXTENSION)],
            str(self.directory),
            env={'PYTHONPATH': pythonpath},
            memory_bytes=16 * 1024 * 1024,
            execution_class='host',
            log_path=str(log_path),
            cancel_file=str(cancel_file),
        )
        self.assertIsNone(host_job.expected_runtime_secs)
        self.queue.submit(self.api.CompileGroup('host-ok-group', [host_job]))
        status = self.queue.wait('host-ok-group', self.token())
        self.assertTrue(status.successful)
        self.assertEqual(status.jobs[0].returncode, 0)
        self.assertTrue(log_path.exists())
        logged = log_path.read_text()
        self.assertIn('HOST_STDOUT_MARKER:', logged)
        self.assertIn('HOST_STDERR_MARKER:16777216', logged)
        self.eventually(lambda: self.claims() == [])

        ran_marker = self.directory / 'host-cancelled.ran'
        pre_cancel = self.directory / 'host-cancelled.cancel'
        pre_cancel.write_text('cancelled before start\n')
        cancelled_job = self.api.CompileJob(
            'host-cancelled',
            [sys.executable, '-S', '-c', f'from pathlib import Path; Path({str(ran_marker)!r}).touch()'],
            str(self.directory),
            memory_bytes=16 * 1024 * 1024,
            execution_class='host',
            log_path=str(self.directory / 'host-cancelled.log'),
            cancel_file=str(pre_cancel),
        )
        self.queue.submit(self.api.CompileGroup('host-cancel-group', [cancelled_job]))
        cancelled_status = self.queue.wait('host-cancel-group', self.token(), check=False)
        self.assertTrue(cancelled_status.complete)
        self.assertFalse(cancelled_status.successful)
        self.assertEqual(cancelled_status.jobs[0].outcome, 'cancelled')
        self.assertFalse(ran_marker.exists())
        self.checked()

    def test_execution_class_remote_wait_dag_and_log_path(self):
        trace_file = self.directory / 'trace.txt'
        remote_log = self.directory / 'remote.log'
        trace = self.api.CompileJob(
            'trace',
            [sys.executable, '-S', '-c', f'from pathlib import Path; Path({str(trace_file)!r}).write_text("traced\\n")'],
            str(self.directory),
            expected_runtime_secs=5,
            execution_class='compile',
        )
        remote = self.api.CompileJob(
            'remote',
            [sys.executable, '-S', '-c',
             f'from pathlib import Path; print("REMOTE_SAW:" + Path({str(trace_file)!r}).read_text().strip())'],
            str(self.directory),
            expected_runtime_secs=None,
            dependencies=['trace'],
            execution_class='remote_wait',
            log_path=str(remote_log),
        )
        self.assertIsNone(remote.expected_runtime_secs)
        self.queue.submit(self.api.CompileGroup('remote-dag', [trace, remote]))
        status = self.queue.wait('remote-dag', self.token())
        self.assertTrue(status.successful)
        by_id = {result.job_id: result for result in status.jobs}
        self.assertEqual((by_id['trace'].returncode, by_id['remote'].returncode), (0, 0))
        self.assertGreaterEqual(by_id['remote'].started_at, by_id['trace'].finished_at)
        self.assertTrue(remote_log.exists())
        self.assertIn('REMOTE_SAW:traced', remote_log.read_text())

    def test_gpu_queue_mux_wait_group_rss_and_exec(self):
        release = self.held_group('mux-wait')
        proc = subprocess.Popen(
            [self.mux_executable(), 'wait-group', '--group-id', 'mux-wait', '--state-dir', str(self.state),
             '--', shutil.which('sh'), '-c', 'echo done'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.eventually(lambda: self.parked_waits()[0] == 1)
            self.assertIsNone(proc.poll())
            rss_kib = self.vm_rss_kib(proc.pid)
            print(f'gpu-queue-mux wait-group VmRSS: {rss_kib} KiB', file=sys.stderr)
            self.assertGreater(rss_kib, 0)
            self.assertLess(rss_kib, 12 * 1024, f'gpu-queue-mux VmRSS too high: {rss_kib} KiB')
            release.touch()
            stdout, stderr = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertEqual(stdout.strip(), 'done', stderr)
        finally:
            release.touch()
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)

        release_cancel = self.held_group('mux-wait-cancel')
        cancel_path = self.directory / 'mux-wait.cancel'
        proc_cancel = subprocess.Popen(
            [self.mux_executable(), 'wait-group', '--group-id', 'mux-wait-cancel', '--state-dir', str(self.state),
             '--cancel-file', str(cancel_path), '--', shutil.which('true')],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.eventually(lambda: self.parked_waits()[0] == 1)
            cancel_path.write_text('cancelled\n')
            _, stderr = proc_cancel.communicate(timeout=5)
            self.assertEqual(proc_cancel.returncode, 125, stderr)
        finally:
            release_cancel.touch()
            if proc_cancel.poll() is None:
                proc_cancel.kill()
                proc_cancel.communicate(timeout=5)
            self.queue.wait('mux-wait-cancel', self.token())

    def test_gpu_queue_mux_wait_http_post_and_exec(self):
        sock_path = self.directory / 'http.sock'
        body_file = self.directory / 'request.json'
        result_file = self.directory / 'result.json'
        payload = {'kernel': 'demo', 'steps': 3}
        body_file.write_text(json.dumps(payload))
        response_body = json.dumps({'job_id': 'remote-42', 'status': 'ok'}).encode()
        received = {}

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                request_line = self.rfile.readline().decode('ascii', 'replace').strip()
                headers = {}
                while True:
                    line = self.rfile.readline()
                    if line in (b'\r\n', b'\n', b''):
                        break
                    name, _, value = line.decode('ascii', 'replace').partition(':')
                    headers[name.strip().lower()] = value.strip()
                length = int(headers.get('content-length', '0'))
                body = self.rfile.read(length) if length else b''
                received['request_line'] = request_line
                received['body'] = body
                reply = (
                    b'HTTP/1.1 200 OK\r\n'
                    b'Content-Type: application/json\r\n'
                    + f'Content-Length: {len(response_body)}\r\n'.encode('ascii')
                    + b'Connection: close\r\n\r\n'
                    + response_body
                )
                self.wfile.write(reply)
                self.wfile.flush()

        server = socketserver.UnixStreamServer(str(sock_path), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        thread.start()
        try:
            proc = subprocess.run(
                [
                    self.mux_executable(), 'wait-http',
                    '--unix-sock', str(sock_path),
                    '--post', '/v1/jobs',
                    '--body-file', str(body_file),
                    '--result-file', str(result_file),
                    '--', sys.executable, '-S', '-c',
                    'import sys; from pathlib import Path; print("FOLLOWUP:" + Path(sys.argv[1]).read_text())',
                    str(result_file),
                ],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(received.get('request_line', '').startswith('POST /v1/jobs HTTP/1.1'), received)
            self.assertEqual(json.loads(received['body']), payload)
            self.assertEqual(json.loads(result_file.read_text()), {'job_id': 'remote-42', 'status': 'ok'})
            self.assertEqual(proc.stdout.strip(), 'FOLLOWUP:' + response_body.decode())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_gpu_queue_mux_serve_claim_transfer_and_eof(self):
        child_script = BOOTSTRAP + """
import json, os, sys
from gpu_queue import HostMemoryClaim
os.environ['HOST_MEMORY_CLAIM'] = sys.stdin.readline().strip()
claim = HostMemoryClaim.inherited()
settled = claim.settle(4 << 20)
print(json.dumps({'claim_id': claim.claim_id, 'memory_bytes': settled['memory_bytes']}), flush=True)
sys.stdin.readline()
print(json.dumps(claim.release()), flush=True)
"""
        launcher = """
import os, subprocess, sys
err_path, c_in_r, c_out_w, mux_bin, state_dir, gpu_sock, script, extension = sys.argv[1:]
c_in_r, c_out_w = int(c_in_r), int(c_out_w)
with open(err_path, 'wb') as err_file:
    child = subprocess.Popen(
        [sys.executable, '-c', script, state_dir, extension],
        stdin=c_in_r, stdout=c_out_w, stderr=err_file, close_fds=True,
    )
os.write(c_out_w, f'{child.pid}\\n'.encode())
os.close(c_in_r)
os.close(c_out_w)
os.execv(mux_bin, [mux_bin, 'serve', '--state-dir', state_dir, '--gpu-socket', gpu_sock])
"""
        child_err = self.directory / 'mux-serve-child.stderr'
        c_in_r, c_in_w = os.pipe()
        c_out_r, c_out_w = os.pipe()
        mux_proc = None
        child_pid = None
        try:
            mux_proc = subprocess.Popen(
                [
                    sys.executable, '-S', '-c', launcher,
                    str(child_err), str(c_in_r), str(c_out_w),
                    self.mux_executable(), str(self.state), str(self.directory / 'unused-gpu.sock'),
                    child_script, str(EXTENSION),
                ],
                env=self.python_environment(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                pass_fds=(c_in_r, c_out_w), bufsize=0,
            )
            os.close(c_in_r); c_in_r = None
            os.close(c_out_w); c_out_w = None

            c_out_buf = bytearray()
            mux_buf = bytearray()
            child_pid = int(self.read_line_timeout(c_out_r, c_out_buf, timeout=10.0).strip())

            self.write_all(mux_proc.stdin.fileno(), b'{"op":"ping"}\n')
            pong = json.loads(self.read_line_timeout(mux_proc.stdout.fileno(), mux_buf, timeout=5.0))
            self.assertEqual(pong, {'event': 'pong'})

            rss_kib = self.vm_rss_kib(mux_proc.pid)
            print(f'gpu-queue-mux serve VmRSS: {rss_kib} KiB', file=sys.stderr)
            self.assertLess(rss_kib, 12 * 1024, f'gpu-queue-mux serve VmRSS too high: {rss_kib} KiB')

            register_cmd = json.dumps({
                'op': 'claim_register',
                'memory_bytes': 8 << 20,
                'label': 'mux-serve',
                'priority': 0,
                'purpose': 'host_only',
                'gpu_place_handle': None,
                'claim_id': None,
            }) + '\n'
            self.write_all(mux_proc.stdin.fileno(), register_cmd.encode())

            claim_id = None
            granted_event = None
            deadline = time.monotonic() + 5.0
            while granted_event is None:
                event = json.loads(self.read_line_timeout(
                    mux_proc.stdout.fileno(), mux_buf, timeout=max(0.1, deadline - time.monotonic())
                ))
                if event.get('event') == 'claim_registered':
                    claim_id = event['claim_id']
                elif event.get('event') == 'claim_granted':
                    granted_event = event
                    if claim_id is None:
                        claim_id = event['claim_id']
                else:
                    self.fail(f'unexpected serve event: {event}')
            self.assertIsNotNone(claim_id)
            self.assertEqual(granted_event['claim_id'], claim_id)
            self.assertIsInstance(granted_event['handoff_deadline'], float)

            transfer_cmd = json.dumps({'op': 'claim_transfer', 'claim_id': claim_id, 'pid': child_pid}) + '\n'
            self.write_all(mux_proc.stdin.fileno(), transfer_cmd.encode())
            transferred = json.loads(self.read_line_timeout(mux_proc.stdout.fileno(), mux_buf, timeout=5.0))
            self.assertEqual(transferred.get('event'), 'claim_transferred', transferred)
            self.assertEqual(transferred.get('claim_id'), claim_id, transferred)
            handover = transferred['handover']
            if isinstance(handover, dict):
                handover = json.dumps(handover)
            handover_obj = json.loads(handover)
            self.assertEqual((handover_obj['claim_id'], handover_obj['memory_bytes']), (claim_id, 8 << 20))

            self.write_all(c_in_w, (handover + '\n').encode())
            adopted = json.loads(self.read_line_timeout(c_out_r, c_out_buf, timeout=10.0))
            self.assertEqual(adopted, {'claim_id': claim_id, 'memory_bytes': 8 << 20})

            mux_proc.stdin.close()
            mux_proc.wait(timeout=5)
            stderr = mux_proc.stderr.read().decode('utf-8', 'replace')
            self.assertEqual(mux_proc.returncode, 0, stderr)

            self.eventually(lambda: [c['claim_id'] for c in self.claims()] == [claim_id])
            self.assertEqual(self.claims()[0]['owner_pid'], child_pid)

            self.write_all(c_in_w, b'release\n')
            os.close(c_in_w); c_in_w = None
            released = json.loads(self.read_line_timeout(c_out_r, c_out_buf, timeout=10.0))
            self.assertTrue(released['released'], child_err.read_text() if child_err.exists() else '')
            self.eventually(lambda: self.claims() == [])
        finally:
            for fd in (c_in_r, c_in_w, c_out_r, c_out_w):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            if mux_proc is not None:
                if mux_proc.poll() is None:
                    mux_proc.kill()
                    mux_proc.wait(timeout=5)
                for stream in (mux_proc.stdin, mux_proc.stdout, mux_proc.stderr):
                    if stream is not None:
                        with contextlib.suppress(OSError):
                            stream.close()
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)

    def test_live_resize_pending_claims_and_compile_jobs_via_python_and_cli(self):
        self.assertIn('live_resize', self.queue.health()['capabilities'])
        self.eventually(lambda: self.queue.health().get('resources') is not None)
        mem_avail = int(self.queue.health()['resources']['available_memory_bytes'])
        # Leave ~3 GiB admissible above minimum_ram so 8 GiB requests wait even under host RAM jitter,
        # while 128-256 MiB resized requests fit immediately.
        tight_min = max(1 << 20, mem_avail - (3 << 30))
        compile_queue_bin = str(BINS / 'compile-queue')
        host_claim_bin = str(BINS / 'host-claim')
        with tempfile.TemporaryDirectory(prefix='gpu-queue-resize-') as tmp:
            tight_state = Path(tmp) / 'state'
            tight_state.mkdir()
            tight_log_path = Path(tmp) / 'tight.log'
            tight_log = tight_log_path.open('wb')
            tight_daemon = subprocess.Popen(
                [compile_queue_bin, '--state-dir', str(tight_state), '--minimum-ram', str(tight_min)],
                stdout=tight_log,
                stderr=tight_log,
                start_new_session=True,
            )
            host_claim_proc = None
            try:
                probe = self.api.CompilerQueue(state_dir=str(tight_state), request_timeout=2)
                deadline = time.monotonic() + 10.0
                while True:
                    try:
                        if probe.health().get('resources') is not None:
                            break
                    except RuntimeError:
                        if tight_daemon.poll() is not None or time.monotonic() > deadline:
                            self.fail(f'tight daemon failed to start: {tight_log_path.read_text(errors="replace")}')
                    if time.monotonic() > deadline:
                        self.fail(f'tight daemon never reported resources: {tight_log_path.read_text(errors="replace")}')
                    time.sleep(0.05)
                tight_queue = self.api.CompilerQueue(state_dir=str(tight_state))

                # Launch a real host-claim front-end requesting 8 GiB (> ~3 GiB admissible).
                # Once resized down to 128 MiB, it must grant without failing on replay,
                # exec python, and adopt HostMemoryClaim.inherited() cleanly.
                adopted_out = Path(tmp) / 'adopted.json'
                child_script = (
                    'import json, pathlib, gpu_queue\n'
                    'claim = gpu_queue.HostMemoryClaim.inherited()\n'
                    'report = claim.release()\n'
                    f'pathlib.Path({str(adopted_out)!r}).write_text('
                    'json.dumps({"claim_id": claim.claim_id, "memory_bytes": claim.memory_bytes, '
                    '"effective": report["effective_memory_bytes"], "resized": report.get("resized_bytes")}))\n'
                )
                host_claim_proc = subprocess.Popen(
                    [
                        host_claim_bin,
                        '--bytes', str(8 << 30),
                        '--host-only',
                        '--label', 'candidate-prepare:moe',
                        '--state-dir', str(tight_state),
                        '--',
                        sys.executable,
                        '-c',
                        BOOTSTRAP + child_script,
                        str(tight_state),
                        str(EXTENSION),
                    ],
                    env=self.python_environment(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self.eventually(
                    lambda: any(
                        c['label'] == 'candidate-prepare:moe' and c['state'] == 'pending'
                        for c in tight_queue.health()['host_memory']['claims']
                    )
                )

                # Submit an overclaimed 8 GiB compile job that also stays queued.
                marker = Path(tmp) / 'job.ok'
                job = self.api.CompileJob(
                    'ce-nvfp4-resize-1',
                    [sys.executable, '-c', f'import pathlib; pathlib.Path({str(marker)!r}).write_text("ok")'],
                    tmp,
                    expected_runtime_secs=30,
                    memory_bytes=8 << 30,
                )
                tight_queue.submit(self.api.CompileGroup('resize-group-1', [job]))
                time.sleep(0.4)
                self.assertEqual(tight_queue.status('resize-group-1').jobs[0].outcome, 'queued')

                # Dry-run via CLI resize-claims.
                dry = subprocess.run(
                    [
                        compile_queue_bin, 'resize-claims',
                        '--state-dir', str(tight_state),
                        '--label-prefix', 'candidate-prepare:',
                        '--bytes', '128MiB',
                        '--only-shrink',
                        '--dry-run',
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                dry_json = json.loads(dry.stdout)
                self.assertTrue(dry_json['dry_run'])
                self.assertEqual(dry_json['resized'], 1)
                self.assertFalse(dry_json['ticked'])

                # Live resize via Python CompilerQueue.resize_host_claims unblocks host-claim immediately!
                live = tight_queue.resize_host_claims(
                    128 << 20,
                    label_prefix='candidate-prepare:',
                    only_shrink=True,
                )
                self.assertEqual(live['resized'], 1)
                self.assertTrue(live['ticked'])
                stdout, stderr = host_claim_proc.communicate(timeout=15)
                self.assertEqual(host_claim_proc.returncode, 0, f'stdout={stdout!r} stderr={stderr!r}')
                adopted = json.loads(adopted_out.read_text())
                self.assertEqual(adopted['memory_bytes'], 8 << 30)
                self.assertEqual(adopted['effective'], 128 << 20)
                self.assertEqual(adopted['resized'], 128 << 20)

                # Resize the queued compile job via CLI resize-jobs so it runs and finishes immediately!
                resized_jobs = subprocess.run(
                    [
                        compile_queue_bin, 'resize-jobs',
                        '--state-dir', str(tight_state),
                        '--job-prefix', 'ce-nvfp4-',
                        '--bytes', '256MiB',
                        '--expected-bytes', '128MiB',
                        '--only-shrink',
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rj = json.loads(resized_jobs.stdout)
                self.assertEqual(rj['resized'], 1)
                self.assertEqual(rj['groups_updated'], 1)
                self.assertTrue(rj['ticked'])
                status = tight_queue.wait('resize-group-1', self.api.CancelToken())
                self.assertTrue(status.successful)
                self.assertEqual(marker.read_text(), 'ok')
                self.assertEqual(status.jobs[0].expected_memory_bytes, 128 << 20)
            finally:
                if host_claim_proc is not None and host_claim_proc.poll() is None:
                    host_claim_proc.kill()
                    host_claim_proc.wait(timeout=5)
                tight_daemon.terminate()
                try:
                    tight_daemon.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    tight_daemon.kill()
                    tight_daemon.wait(timeout=5)
                tight_log.close()

    def test_host_memory_claim_accepts_purpose_and_gpu_place_handle(self):
        with self.assertRaises(ValueError):
            self.api.HostMemoryClaim(
                memory_bytes=16 << 20,
                state_dir=str(self.state),
                label='bad-purpose',
                purpose='invalid',
            )
        with self.api.HostMemoryClaim(
            memory_bytes=16 << 20,
            state_dir=str(self.state),
            label='wave-gpu-place',
            priority=0,
            purpose='gpu_place',
            gpu_place_handle='s42',
        ) as claim:
            live = [c for c in self.claims() if c['claim_id'] == claim.claim_id]
            self.assertEqual(len(live), 1)
            self.assertEqual(live[0]['purpose'], 'gpu_place')
            self.assertEqual(live[0]['gpu_place_handle'], 's42')
        with self.api.HostMemoryClaim(
            memory_bytes=16 << 20,
            state_dir=str(self.state),
            label='wave-host-only',
            purpose='host_only',
        ) as claim:
            live = [c for c in self.claims() if c['claim_id'] == claim.claim_id]
            self.assertEqual(len(live), 1)
            self.assertEqual(live[0]['purpose'], 'host_only')
            self.assertNotIn('gpu_place_handle', live[0])

    def test_gpu_queue_mux_wait_http_tcp(self):
        received = {}
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        port = srv.getsockname()[1]
        srv.listen(4)

        def _serve():
            conn, _ = srv.accept()
            try:
                raw = b''
                while b'\r\n\r\n' not in raw:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                head, rest = raw.split(b'\r\n\r\n', 1)
                clen = 0
                for line in head.decode().split('\r\n')[1:]:
                    if line.lower().startswith('content-length:'):
                        clen = int(line.split(':', 1)[1].strip())
                while len(rest) < clen:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    rest += chunk
                received['head'] = head.decode()
                received['body'] = rest.decode()
                payload = json.dumps({'ok': True, 'echo': json.loads(rest.decode())}).encode()
                conn.sendall(
                    f'HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n'.encode()
                    + payload
                )
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        body_file = self.directory / 'tcp-req.json'
        result_file = self.directory / 'tcp-resp.json'
        body_file.write_text(json.dumps({'ping': 7}), encoding='utf-8')
        proc = subprocess.run(
            [
                self.mux_executable(), 'wait-http',
                '--tcp', f'127.0.0.1:{port}',
                '--post', '/v1/jobs/wait',
                '--body-file', str(body_file),
                '--result-file', str(result_file),
                '--timeout-secs', '5',
                '--', sys.executable, '-c', 'import sys; print("EXEC_OK")',
            ],
            capture_output=True, text=True, timeout=10,
        )
        t.join(timeout=5)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), 'EXEC_OK')
        self.assertIn('POST /v1/jobs/wait HTTP/1.1', received['head'])
        self.assertEqual(json.loads(result_file.read_text(encoding='utf-8')), {'ok': True, 'echo': {'ping': 7}})

    def test_gpu_queue_mux_wait_remote_batch_single_and_cancel(self):
        rpc_sock = self.directory / 'mock-broker-rpc.sock'
        if rpc_sock.exists():
            rpc_sock.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(rpc_sock))
        srv.listen(8)

        cancelled_ids = []
        release_async = threading.Event()
        submits_seen = threading.Event()
        stop_srv = threading.Event()

        def _handle(conn):
            buf = b''
            try:
                conn.settimeout(0.1)
                while not stop_srv.is_set():
                    try:
                        chunk = conn.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b'\n' in buf:
                        line, buf = buf.split(b'\n', 1)
                        if not line.strip():
                            continue
                        req = json.loads(line.decode())
                        rid = req['req_id']
                        op = req['op']
                        if op == 'submit_job':
                            spec = req['spec']
                            tag = spec['tag']
                            jid = f'job-{tag}'
                            if tag == 'instant':
                                reply = {'type': 'reply', 'req_id': rid, 'ok': True,
                                         'data': {'job_id': jid, 'state': 'ok', 'backend': 'hetzner1'}}
                                conn.sendall((json.dumps(reply) + '\n').encode())
                            else:
                                reply = {'type': 'reply', 'req_id': rid, 'ok': True,
                                         'data': {'job_id': jid, 'state': 'running'}}
                                conn.sendall((json.dumps(reply) + '\n').encode())
                                if tag == 'slow2':
                                    submits_seen.set()
                                if tag.startswith('slow'):
                                    def _finish_later(c=conn, j=jid):
                                        if release_async.wait(timeout=5.0):
                                            ev = {'type': 'event', 'event': 'job_done',
                                                  'data': {'job_id': j, 'state': 'ok', 'backend': 'hetzner2'}}
                                            with contextlib.suppress(OSError):
                                                c.sendall((json.dumps(ev) + '\n').encode())
                                    threading.Thread(target=_finish_later, daemon=True).start()
                        elif op == 'subscribe':
                            reply = {'type': 'reply', 'req_id': rid, 'ok': True, 'data': {'subscribed': True}}
                            conn.sendall((json.dumps(reply) + '\n').encode())
                            for jid in req.get('job_ids', []):
                                ev = {'type': 'event', 'event': 'job_done',
                                      'data': {'job_id': jid, 'state': 'ok', 'backend': 'hetzner3'}}
                                conn.sendall((json.dumps(ev) + '\n').encode())
                        elif op == 'cancel_job':
                            cancelled_ids.append(req['job_id'])
                            reply = {'type': 'reply', 'req_id': rid, 'ok': True,
                                     'data': {'job_id': req['job_id'], 'state': 'cancelled'}}
                            conn.sendall((json.dumps(reply) + '\n').encode())
            finally:
                with contextlib.suppress(OSError):
                    conn.close()

        def _accept_loop():
            srv.settimeout(0.1)
            while not stop_srv.is_set():
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=_handle, args=(c,), daemon=True).start()

        accept_thread = threading.Thread(target=_accept_loop, daemon=True)
        accept_thread.start()
        try:
            # 1. Batch submit + push wait + RSS check + result file + exec
            specs_file = self.directory / 'batch-specs.json'
            result_file = self.directory / 'batch-result.json'
            specs_file.write_text(json.dumps([
                {'tag': 'instant'},
                {'tag': 'slow1'},
                {'tag': 'slow2'},
            ]), encoding='utf-8')
            proc = subprocess.Popen(
                [
                    self.mux_executable(), 'wait-remote',
                    '--rpc-sock', str(rpc_sock),
                    '--submit-jobs-file', str(specs_file),
                    '--result-file', str(result_file),
                    '--timeout-secs', '10',
                    '--', sys.executable, '-c', 'print("BATCH_DONE")',
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertTrue(submits_seen.wait(timeout=5.0))
            rss_kib = self.vm_rss_kib(proc.pid)
            print(f'gpu-queue-mux wait-remote VmRSS: {rss_kib} KiB', file=sys.stderr)
            self.assertLess(rss_kib, 12 * 1024, f'gpu-queue-mux wait-remote VmRSS too high: {rss_kib} KiB')
            release_async.set()
            stdout, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertEqual(stdout.strip(), 'BATCH_DONE')
            out = json.loads(result_file.read_text(encoding='utf-8'))
            self.assertEqual(out['order'], ['job-instant', 'job-slow1', 'job-slow2'])
            self.assertEqual(out['missing'], [])
            self.assertEqual(out['submit_errors'], [])
            self.assertEqual(out['jobs']['job-slow2']['backend'], 'hetzner2')

            # 2. Single existing --job-id prints terminal result directly
            single = subprocess.run(
                [self.mux_executable(), 'wait-remote', '--rpc-sock', str(rpc_sock), '--job-id', 'job-existing'],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(json.loads(single.stdout)['backend'], 'hetzner3')

            # 3. Cancel via --cancel-file sends cancel_job and exits 125
            cancel_file = self.directory / 'remote-cancel'
            spec_one = self.directory / 'cancel-spec.json'
            spec_one.write_text(json.dumps({'tag': 'hang'}), encoding='utf-8')
            cproc = subprocess.Popen(
                [
                    self.mux_executable(), 'wait-remote',
                    '--rpc-sock', str(rpc_sock),
                    '--submit-job-file', str(spec_one),
                    '--cancel-file', str(cancel_file),
                    '--timeout-secs', '10',
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            time.sleep(0.25)
            cancel_file.write_text('cancel', encoding='utf-8')
            _, cstderr = cproc.communicate(timeout=5)
            self.assertEqual(cproc.returncode, 125, cstderr)
            self.eventually(lambda: 'job-hang' in cancelled_ids)
        finally:
            stop_srv.set()
            with contextlib.suppress(OSError):
                srv.close()
            accept_thread.join(timeout=3)

    def test_verify_compile_worker_authenticates_admitted_workers_and_rejects_spoofs(self):
        """Admitted compile workers and their children verify true; spoofed env vars and unrelated peers fail closed."""
        self.assertIn('verify_worker', self.queue.health()['capabilities'])
        # Spoofed COMPILE_QUEUE_JOB=1 in this non-worker process must fail closed.
        self.assertFalse(self.api.verify_compile_worker(state_dir=str(self.state), job_id='1'))
        denied = self.queue.verify_worker('1')
        self.assertFalse(denied['verified'])
        self.assertEqual(denied['reason'], 'job is not running')
        # Unreachable state_dir fails closed without raising.
        self.assertFalse(self.api.verify_compile_worker(
            state_dir=str(self.directory / 'no-such-state'), job_id='1', timeout=0.2,
        ))

        ready_path = self.directory / 'worker-verify-ready.json'
        done_path = self.directory / 'worker-verify-done'
        out_path = self.directory / 'worker-verify-out.json'
        py_root = str(ROOT / 'python')
        child_code = (
            BOOTSTRAP
            + f"import sys; sys.path.insert(0, {py_root!r}); import gpu_queue\n"
            + "print('CHILD_OK' if gpu_queue.verify_compile_worker() else 'CHILD_NO')\n"
        )
        worker_code = (
            BOOTSTRAP
            + "import json, os, pathlib, subprocess, sys, time\n"
            + f"sys.path.insert(0, {py_root!r})\n"
            + "import gpu_queue\n"
            + "self_ok = gpu_queue.verify_compile_worker()\n"
            + "wrong_tok = gpu_queue.verify_compile_worker(token='0' * 32)\n"
            + "missing_tok = gpu_queue.CompilerQueue(state_dir=os.environ['COMPILE_QUEUE_STATE']).verify_worker("
            + "os.environ['COMPILE_QUEUE_JOB'])\n"
            + f"child_script = {child_code!r}\n"
            + "child = subprocess.run([sys.executable, '-S', '-c', child_script, 'ignored', sys.argv[2]],"
            + " capture_output=True, text=True, check=True)\n"
            + f"pathlib.Path({str(ready_path)!r}).write_text(json.dumps({{'job': os.environ['COMPILE_QUEUE_JOB'], "
            + "'token': os.environ['COMPILE_QUEUE_TOKEN']}))\n"
            + f"while not pathlib.Path({str(done_path)!r}).exists(): time.sleep(0.01)\n"
            + f"pathlib.Path({str(out_path)!r}).write_text(json.dumps({{'self_ok': self_ok, 'wrong_tok': wrong_tok, "
            + "'missing_tok_verified': missing_tok['verified'], 'child_out': child.stdout.strip()}))\n"
        )
        job = self.api.CompileJob(
            'verified-worker',
            [sys.executable, '-S', '-c', worker_code, 'ignored', str(EXTENSION)],
            str(self.directory),
            expected_runtime_secs=60,
        )
        self.queue.submit(self.api.CompileGroup('verify-worker-group', [job]))
        deadline = time.monotonic() + 15
        while not ready_path.exists():
            cur = self.queue.status('verify-worker-group')
            if cur.complete or time.monotonic() > deadline:
                log_file = self.state / 'logs' / 'verified-worker.log'
                log_text = log_file.read_text(encoding='utf-8', errors='replace') if log_file.exists() else '<no log>'
                self.fail(
                    f'worker never became ready; jobs={[j.to_json() for j in cur.jobs]}; log:\n{log_text}'
                )
            time.sleep(0.02)
        leaked = json.loads(ready_path.read_text(encoding='utf-8'))
        self.assertEqual(leaked['job'], 'verified-worker')
        self.assertEqual(len(leaked['token']), 32)
        # Token must not be persisted in running/<job_id>.json.
        running_json = (self.state / 'running' / 'verified-worker.json').read_text(encoding='utf-8')
        self.assertNotIn(leaked['token'], running_json)
        # Even with the live worker's exact job_id and token, this unrelated process is rejected via SO_PEERPIDFD lineage.
        self.assertFalse(self.api.verify_compile_worker(
            state_dir=str(self.state), job_id=leaked['job'], token=leaked['token'],
        ))
        stolen = self.queue.verify_worker(leaked['job'], token=leaked['token'])
        self.assertFalse(stolen['verified'])
        self.assertEqual(stolen['reason'], 'peer is not the compile worker or a descendant')
        done_path.write_text('go', encoding='utf-8')
        status = self.queue.wait('verify-worker-group', self.token())
        self.assertTrue(status.successful)
        outcome = json.loads(out_path.read_text(encoding='utf-8'))
        self.assertTrue(outcome['self_ok'])
        self.assertFalse(outcome['wrong_tok'])
        self.assertFalse(outcome['missing_tok_verified'])
        self.assertEqual(outcome['child_out'], 'CHILD_OK')


if __name__ == '__main__':
    unittest.main()
