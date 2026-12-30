"""Exercise the compiled PyO3 API in disposable Python processes, without a GPU.

Run after cargo build --features python --lib and cargo build --bins:
python -m unittest discover -s tests -p test_python_shutdown.py
"""
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import textwrap
import time
import unittest

import daemon_log

ROOT = Path(__file__).resolve().parents[1]
BINS = Path(os.environ.get('GPU_QUEUE_TEST_BIN_DIR', str(ROOT / 'target/debug')))
EXTENSION = Path(os.environ.get('GPU_QUEUE_TEST_EXTENSION', str(BINS / 'libgpu_arbiter.so')))
# The mock NVML library `cargo test` builds beside the binaries; a package names its installed copy.
NVML = Path(os.environ.get('GPU_QUEUE_TEST_NVML', str(BINS / 'examples' / 'libnvml_mock.so')))
# The queue ends these grants with their own one-second runtime limit, so they meet a shutdown request.
RUNTIME_LIMITED = ('runtime_limit', 'boundary_runtime_limit', 'unwind', 'catch', 'reentrant', 'slow_handler',
                   'retained', 'restart_cleanup')


def worker(scenario, socket_path, checkpoint, directory):
    import gpu_queue
    checkpoint = Path(checkpoint)
    directory = Path(directory)

    def save(reason):
        if scenario.startswith('vram_'):
            (Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())).unlink(missing_ok=True)
        if scenario in ('runtime_limit', 'boundary_runtime_limit'):
            assert lease.pending_shutdown().request_id == reason.request_id
            (Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())).unlink()
        if scenario == 'reentrant':
            lease.shutdown_started(reason.request_id)
        checkpoint.write_text(json.dumps({'reason': reason.reason, 'request_id': reason.request_id,
                                          'deadline': reason.deadline}))
        if scenario == 'restart_cleanup':
            while not (directory / 'finish').exists():
                time.sleep(0.02)
            lease.shutdown_started(reason.request_id)
        if scenario == 'slow_handler':
            time.sleep(20)

    expected = {'no_estimate': None, 'explicit_no_estimate': -1}.get(scenario, 60)
    lease = gpu_queue.Lease(socket=socket_path, shutdown_handler=save, expected_runtime_secs=expected,
                            category='accuracy' if scenario == 'category' else 'other',
                            max_runtime_secs=1 if scenario in RUNTIME_LIMITED else None,
                            mode='shared' if scenario in ('restart_shared', 'vram_waiter', 'vram_shared', 'vram_settle', 'boundary_yield', 'turn') else 'exclusive',
                            vram=(16 << 30) if scenario == 'vram_waiter' else ((31 << 30) if scenario == 'vram_shared' else ((24 << 30) if scenario == 'vram_settle' else ((1 << 30) if scenario in ('restart_shared', 'boundary_yield', 'turn') else 0))),
                            cooperative=scenario in ('boundary_yield', 'turn', 'turn_exclusive'),
                            turn_secs=600 if scenario in ('turn', 'turn_exclusive') else None,
                            yields='boundary' if scenario.startswith('boundary_') else 'interrupt',
                            shutdown_grace_secs=0.5 if scenario == 'slow_handler' else (5 if scenario == 'restart_cleanup' else 2),
                            independent=scenario == 'independent', runtime_dir=str(directory),
                            daemon_executable=str(BINS / 'gpu-switch'), nvml=str(NVML),
                            watchdog='lenient' if scenario == 'watchdog_lenient' else 'standard')
    if scenario == 'gpu_start':
        with gpu_queue.Lease(socket=socket_path, mode='exclusive', expected_runtime_secs=60,
                             startup_secs=6, startup_vram=2 << 30, exclusive_vram=20 << 30) as lease:
            claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
            claim.write_text('mem=1024 sm=50 type=C')
            (directory / 'ready').touch()
            while not (directory / 'grow').exists():
                time.sleep(.02)
            lease.reserve_startup_vram(16 << 30)
            lease.reserve_startup_vram(16 << 30)
            (directory / 'grown').touch()
            lease.begin_exclusive()
            lease.begin_exclusive()
            (directory / 'sole').touch()
            while not (directory / 'finish').exists():
                time.sleep(.02)
            lease.begin_teardown(30)
            claim.unlink()
        return
    if scenario == 'collected':
        import gc
        def cyclic_lease():
            def callback(reason):
                result.shutdown_started(reason.request_id)
            result = gpu_queue.Lease(socket=socket_path, shutdown_handler=callback)
            return result
        lease = cyclic_lease()
        lease.acquire()
        claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
        claim.write_text('mem=1 sm=50 type=C')
        claim.unlink()
        del lease
        gc.collect()
        with gpu_queue.Lease(socket=socket_path):
            claim.write_text('mem=1 sm=50 type=C')
            claim.unlink()
        return
    if scenario == 'queued_interrupt':
        import threading
        def interrupt():
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGINT)
        threading.Thread(target=interrupt, daemon=True).start()
        try:
            lease.acquire()
        except KeyboardInterrupt:
            checkpoint.write_text('interrupted while queued')
            return
        raise AssertionError('queued acquisition ignored the interrupt')
    try:
        with lease:
            if scenario == 'telemetry':
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=512 sm=80 type=C')
                time.sleep(0.6)
                claim.unlink()
                return
            if scenario.startswith('watchdog_'):
                # VRAM without compute, past the standard 3-second first-compute deadline.
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=0 type=C')
                (Path(directory) / 'ready').write_text(str(os.getpid()))
                time.sleep(3.6)
                claim.write_text('mem=1 sm=50 type=C')
                time.sleep(2)
                claim.unlink()
                return
            if scenario == 'failed_idle':
                # A failure report does not end the grant: it is judged until its release.
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=0 type=C')
                lease.fail('reported before an idle teardown')
                time.sleep(3.6)
                claim.unlink()
                return
            if scenario == 'vram_settle':
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=4096 sm=50 type=C')
                time.sleep(0.3)
                settled = lease.settle_vram()
                assert settled == (4096 + 256) << 20, settled
                assert lease.settle_vram(peak_bytes=12 << 30) == settled
                checkpoint.write_text(json.dumps({'settled': settled}))
                (directory / 'ready').write_text(str(os.getpid()))
                while not (directory / 'finish').exists():
                    time.sleep(0.02)
                claim.unlink()
                return
            if scenario.startswith('vram_'):
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=0 type=C' if scenario == 'vram_early' else ('mem=20480 sm=50 type=C' if scenario in ('vram_retain', 'vram_expire') else 'mem=1 sm=50 type=C'))
                if scenario in ('vram_retain', 'vram_expire', 'vram_shared', 'vram_early'):
                    # Retention follows the last GPU operation, once the queue saw it; an early one never computed.
                    time.sleep(0 if scenario == 'vram_early' else 0.3)
                    claim.write_text(claim.read_text().replace('sm=50', 'sm=0'))
                    for invalid in (0, -1, float('nan'), float('inf'), 301):
                        try:
                            lease.retain_vram(invalid)
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError('invalid duration accepted')
                    seconds = .25 if scenario == 'vram_expire' else 30
                    deadline = lease.begin_teardown(seconds)
                    assert lease.retain_vram(seconds) == deadline
                    assert lease.begin_teardown(seconds) == deadline
                    try:
                        lease.retain_vram(seconds + 1)
                    except RuntimeError as error:
                        assert 'renewed' in str(error)
                    else:
                        raise AssertionError('retention renewed')
                    checkpoint.write_text(json.dumps({'deadline': deadline}))
                (directory / 'ready').write_text(str(os.getpid()))
                while not (directory / 'finish').exists():
                    if (directory / 'shrink').exists():
                        claim.write_text('mem=4096 sm=0 type=C')
                    if (directory / 'recheck').exists():
                        assert lease.retain_vram(30) == deadline
                        (directory / 'rechecked').touch()
                    time.sleep(.02)
                claim.unlink()
                return
            if scenario.startswith('restart_') and scenario != 'restart_cleanup':
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                (directory / 'ready').write_text(str(os.getpid()))
                while not (directory / 'finish').exists():
                    time.sleep(0.02)
                if scenario == 'restart_fork':
                    child = os.fork()
                    if child == 0:
                        try:
                            lease.shutdown_started('parent-request')
                        except RuntimeError:
                            os._exit(0)
                        os._exit(2)
                    _, status = os.waitpid(child, 0)
                    assert os.waitstatus_to_exitcode(status) == 0
                claim.unlink()
                if scenario == 'restart_failure':
                    raise ValueError('failure during daemon restart')
                return
            if scenario == 'fork':
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                child = os.fork()
                if child == 0:
                    try:
                        lease.shutdown_started('parent-request')
                    except RuntimeError:
                        os._exit(0)
                    os._exit(2)
                _, status = os.waitpid(child, 0)
                assert os.waitstatus_to_exitcode(status) == 0
                with socket.socket(socket.AF_UNIX) as connection:
                    connection.connect(socket_path)
                    connection.sendall(b'{"op":"status"}\n')
                    response = json.loads(connection.makefile().readline())
                    assert any(job['state'] == 'running' for job in response['status']['jobs']), response
                claim.unlink()
                return
            if scenario in ('runtime_limit', 'boundary_runtime_limit'):
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
            if scenario == 'boundary_yield':
                # The exhausted budget asks at once; work runs on until its boundary takes the request.
                try:
                    gpu_queue.Lease(socket=socket_path, yields='later')
                except ValueError as error:
                    assert 'interrupt or boundary' in str(error)
                else:
                    raise AssertionError('an unknown yield delivery was accepted')
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                while lease.pending_shutdown() == None:
                    time.sleep(0.02)
                time.sleep(0.5)
                try:
                    lease.yields = 'interrupt'
                except RuntimeError as error:
                    assert 'waits for its boundary' in str(error)
                else:
                    raise AssertionError('a waiting yield request returned to interruption')
                lease.run_shutdown_handler()
                checkpoint.with_name('boundary').touch()
                claim.unlink()
                return
            if scenario == 'retained':
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=0 type=C')
            if scenario == 'failure':
                raise ValueError('deliberate worker failure')
            if scenario == 'failure_before_teardown':
                # An uncaught-exception hook reports while the process still owns its context.
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                lease.fail('deliberate failure reported before teardown')
                time.sleep(1)
                claim.unlink()
                sys.stdout.flush()
                os._exit(1)
            if scenario == 'cancel':
                lease.cancel('compiler continuation required; attempt incomplete')
                return
            if scenario in ('normal', 'independent', 'no_estimate', 'explicit_no_estimate', 'category', 'turn', 'turn_exclusive'):
                claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                time.sleep(0.4)
                claim.unlink()
                return
            if scenario == 'catch':
                try:
                    while True:
                        time.sleep(0.02)
                except gpu_queue.GpuLeaseInterrupted as reason:
                    assert reason.permanent
                    try:
                        lease.shutdown_started('stale-request')
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError('stale acknowledgement was accepted')
                    lease.run_shutdown_handler()
                    return
            while True:
                time.sleep(0.02)
    except gpu_queue.GpuLeaseInterrupted as reason:
        assert checkpoint.exists()
        assert reason.reason == json.loads(checkpoint.read_text())['reason']
        if scenario == 'retained':
            time.sleep(0.6)
        return
    finally:
        # Read after release: the answer to it repeats every rule the grant broke.
        if scenario.startswith(('watchdog_', 'vram_', 'failed_')):
            (directory / 'violations').write_text(json.dumps(lease.violations))
        if scenario == 'telemetry':
            (directory / 'telemetry').write_text(json.dumps(lease.telemetry))


# A told place's new owner: it adopts the hand-over its parent wrote and leases the GPU from it.
PLACE_CHILD = r"""
import os, sys, time
from pathlib import Path
import gpu_queue._native as native
directory = Path(sys.argv[1])
place = native.inherited_place(native.PlaceHandover.from_json(sys.stdin.readline()))
with place.lease(vram=1 << 30, expected_runtime_secs=60, shutdown_grace_secs=5) as lease:
    claim = Path(os.environ['NINFER_MOCK_GPU_DIR']) / str(os.getpid())
    claim.write_text('mem=1 sm=50 type=C')
    (directory / 'granted').write_text(str(os.getpid()))
    while not (directory / 'retain').exists():
        time.sleep(0.02)
    (directory / 'retained').write_text(str(lease.retain_vram(30)))
    while not (directory / 'recheck').exists():
        time.sleep(0.02)
    (directory / 'rechecked').write_text(str(lease.retain_vram(30)))
    claim.unlink()
"""

# What `gpu-run place` executes once told: it gives the place to a child before its Ready.
PLACE_OWNER = r"""
import os, subprocess, sys
import gpu_queue._native as native
handover = native.place_handover()
child = subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1]], stdin=subprocess.PIPE, text=True,
                         pass_fds=[handover.fd])
moved = native.transfer_place(handover, child.pid)
os.close(handover.fd)
child.stdin.write(moved.to_json() + '\n')
child.stdin.close()
sys.exit(child.wait())
"""


class PythonShutdownTests(unittest.TestCase):
    def test_owner_cancellation_is_terminal_and_never_done(self):
        process, _ = self.run_worker('cancel')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.wait_for(lambda: any(job['state'] == 'cancelled' for job in self.status()))
        record = next(job for job in self.status() if job['state'] == 'cancelled')
        self.assertEqual(record['error'], 'compiler continuation required; attempt incomplete')

    def test_a_release_reports_the_card_as_sampled_over_the_grant(self):
        process, directory = self.start_worker('telemetry', 'telemetry')
        process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0)
        telemetry = json.loads((directory / 'telemetry').read_text())
        self.assertGreater(telemetry['samples'], 2, telemetry)
        self.assertEqual((telemetry['power_watts']['peak'], telemetry['process_sm_utilization']['peak'],
                          telemetry['vram_mib']['peak']), (580.25, 80.0, 512.0), telemetry)
        self.assertGreater(telemetry['throttle_seconds']['sw_power_cap'], 0, telemetry)
        self.assertEqual(telemetry['throttle_cause_seconds']['power'], telemetry['throttle_seconds']['sw_power_cap'])
        self.assertEqual(telemetry['process_sm_utilization']['p90'], 80.0, telemetry)
        record = next(job for job in self.status() if job['runner_pid'] == process.pid)
        self.assertEqual(record['telemetry'], telemetry, 'the final report is the record')

    def test_a_cooperative_lease_names_its_turn_and_only_a_cooperative_one_may(self):
        process, _ = self.run_worker('turn')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.wait_for(lambda: any(job.get('turn_secs') == 600 and job['cooperative'] and job['mode'] == 'shared'
                                  and job['state'] == 'done' for job in self.status()))
        excl, _ = self.run_worker('turn_exclusive')
        self.assertEqual(excl.returncode, 0, excl.stderr)
        self.wait_for(lambda: any(job.get('turn_secs') == 600 and job['cooperative'] and job['mode'] == 'exclusive'
                                  and job['state'] == 'done' for job in self.status()))
        refused = subprocess.run([sys.executable, '-c', textwrap.dedent('''
            import gpu_queue
            for mode, vram in (('shared', 1 << 30), ('exclusive', 0)):
                for arguments, word in (({'turn_secs': 600}, 'cooperative'), ({'turn_secs': 0, 'cooperative': True}, 'positive')):
                    try:
                        gpu_queue.Lease(mode=mode, vram=vram, **arguments)
                    except ValueError as error:
                        assert word in str(error), error
                    else:
                        raise AssertionError((mode, arguments))
            ''')], env=self.environment, capture_output=True, text=True, timeout=8)
        self.assertEqual(refused.returncode, 0, refused.stderr)

    def test_native_category_reaches_daemon_history(self):
        process, _ = self.run_worker('category')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.wait_for(lambda: any(job['category'] == 'accuracy' and job['state'] == 'done'
                                  for job in self.status()))

    def test_vram_settle_shrinks_shared_reservation_and_admits_waiting_shared_lease(self):
        holder, directory = self.start_worker('vram_settle', 'settler')
        self.wait_for(lambda: (directory / 'ready').exists())
        expected = (4096 + 256) << 20
        self.assertEqual(json.loads((directory / 'checkpoint.json').read_text())['settled'], expected)
        record = next(job for job in self.status() if job['runner_pid'] == holder.pid)
        self.assertEqual((record['mode'], record['vram']), ('shared', expected))
        waiter, waiting = self.start_worker('vram_waiter', 'waiter')
        self.wait_for(lambda: (waiting / 'ready').exists())
        for path in (directory, waiting):
            (path / 'finish').touch()
        self.assertEqual(holder.wait(timeout=5), 0)
        self.assertEqual(waiter.wait(timeout=5), 0)

        # Exclusive lease settle_vram returns 0 cleanly.
        excl = subprocess.run([sys.executable, '-c', textwrap.dedent(f'''
            import gpu_queue
            with gpu_queue.Lease(socket={str(self.socket)!r}, mode='exclusive', vram=0, expected_runtime_secs=30) as lease:
                assert lease.settle_vram(peak_bytes=1 << 30) == 0
            ''')], env=self.environment, capture_output=True, text=True, timeout=8)
        self.assertEqual(excl.returncode, 0, excl.stderr)

    def test_startup_grows_during_teardown_then_promotes_after_restart(self):
        old, teardown = self.start_worker('vram_retain', 'teardown')
        self.wait_for(lambda: (teardown / 'ready').exists())
        owner, startup = self.start_worker('gpu_start', 'startup')
        self.wait_for(lambda: (startup / 'ready').exists())

        def row():
            return next(job for job in self.status() if job['runner_pid'] == owner.pid)

        initial = row()
        self.assertEqual((initial['gpu_phase'], initial['mode'], initial['vram']),
                         ('starting', 'exclusive', 2 << 30))
        (startup / 'grow').touch()
        self.wait_for(lambda: row().get('gpu_phase') == 'waitVRAM')
        self.assertEqual(row()['requested_vram'], 16 << 30)
        self.assertFalse((startup / 'grown').exists())
        (teardown / 'shrink').touch()
        self.wait_for(lambda: row().get('gpu_phase') == 'waitEXCL')
        self.assertEqual(row()['vram'], 16 << 30)
        before = row()['timing']['gpu_seconds']
        self.restart_daemon()
        self.wait_for(lambda: row().get('gpu_phase') == 'waitEXCL')
        self.assertEqual(row()['id'], initial['id'])
        self.assertAlmostEqual(row()['timing']['gpu_seconds'], before, places=4)
        self.assertFalse((startup / 'sole').exists())
        (teardown / 'finish').touch()
        self.assertEqual(old.wait(timeout=5), 0)
        self.wait_for(lambda: (startup / 'sole').exists())
        self.assertEqual((row()['state'], row().get('gpu_phase')), ('running', None))
        (startup / 'finish').touch()
        self.assertEqual(owner.wait(timeout=5), 0)

    def test_vram_retention_releases_exclusivity_and_admits_by_actual_free_memory(self):
        retained, directory = self.start_worker('vram_retain', 'retainer')
        self.wait_for(lambda: (directory / 'ready').exists())
        record = next(job for job in self.status() if job['runner_pid'] == retained.pid)
        self.assertEqual((record['mode'], record['vram']), ('exclusive', 0))
        status_text = subprocess.check_output(
            [str(BINS / 'gpu-run'), '--socket', str(self.socket), 'status'],
            env=self.environment, text=True, timeout=5,
        )
        ret_line = next(
            line for line in status_text.splitlines()
            if line.split()[:1] == [str(record['id'])]
        )
        self.assertIn('teardown', ret_line)
        self.assertIn('exclusive', ret_line)
        deadline = record['vram_retention_deadline']
        waiter, waiting = self.start_worker('vram_waiter', 'waiter')
        self.wait_for(lambda: any(job['runner_pid'] == waiter.pid for job in self.status()))
        self.assertFalse((waiting / 'ready').exists())
        exclusive, excluding = self.start_worker('vram_exclusive', 'exclusive')
        self.wait_for(lambda: any(job['runner_pid'] == exclusive.pid for job in self.status()))
        self.assertFalse((excluding / 'ready').exists())
        # More than the initial-compute deadline, with no compute at all.
        time.sleep(3.2)
        self.assertIsNone(retained.poll())
        (directory / 'shrink').touch()
        self.wait_for(lambda: (waiting / 'ready').exists())
        self.assertFalse((excluding / 'ready').exists())
        self.assertEqual(next(job for job in self.status() if job['runner_pid'] == retained.pid)
                         ['vram_retention_deadline'], deadline)
        for path in (directory, waiting):
            (path / 'finish').touch()
        self.assertEqual(retained.wait(timeout=5), 0)
        done_record = next(job for job in self.status() if job['id'] == record['id'])
        self.assertEqual((done_record['state'], done_record['mode']), ('done', 'exclusive'))
        self.assertEqual(waiter.wait(timeout=5), 0)
        self.wait_for(lambda: (excluding / 'ready').exists())
        (excluding / 'finish').touch()
        self.assertEqual(exclusive.wait(timeout=5), 0)

    def test_vram_retention_deadline_and_identity_survive_service_restart(self):
        process, directory = self.start_worker('vram_retain', 'retainer')
        self.wait_for(lambda: (directory / 'ready').exists())
        before = next(job for job in self.status() if job['runner_pid'] == process.pid)
        self.daemon.terminate()
        self.daemon.wait(timeout=5)
        (directory / 'recheck').touch()
        time.sleep(.25)
        self.assertFalse((directory / 'rechecked').exists())
        self.start_daemon()
        self.wait_for(lambda: (directory / 'rechecked').exists())
        after = next(job for job in self.status() if job['runner_pid'] == process.pid)
        self.assertEqual((after['id'], after['vram_retention_deadline'], after['mode']),
                         (before['id'], before['vram_retention_deadline'], 'exclusive'))
        (directory / 'finish').touch()
        self.assertEqual(process.wait(timeout=5), 0)

    def test_vram_retention_expiry_is_its_own_rule_and_tells_the_holder(self):
        process, directory = self.start_worker('vram_expire', 'expired')
        rules = lambda: [violation['rule'] for job in self.status() if job['runner_pid'] == process.pid
                         for violation in job.get('violations', ())]
        self.wait_for(lambda: rules() == ['vram_retention_expired'])
        record = next(job for job in self.status() if job['runner_pid'] == process.pid)
        self.assertEqual((record['state'], record['terminal_status']), ('running', None))
        (directory / 'finish').touch()
        _, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, 0, stderr)
        warnings = json.loads((directory / 'violations').read_text())
        self.assertEqual(len(warnings), 1)
        self.assertIn('GPU USAGE CONTRACT VIOLATED by ', warnings[0])
        self.assertIn(': VRAM retained past its declared deadline. ', warnings[0])
        self.assertIn(warnings[0], stderr)

    def test_a_failed_grant_is_judged_until_its_release(self):
        process, directory = self.start_worker('failed_idle', 'failed')
        _, stderr = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 0, stderr)
        [warning] = json.loads((directory / 'violations').read_text())
        self.assertIn(': no GPU compute in the first 3 s of the grant. ', warning)
        self.wait_for(lambda: next(job for job in self.status() if job['runner_pid'] == process.pid)['state']
                      == 'failed')

    def test_retention_before_any_compute_breaks_the_first_compute_rule(self):
        process, directory = self.start_worker('vram_early', 'early')
        rules = lambda: [violation['rule'] for job in self.status() if job['runner_pid'] == process.pid
                         for violation in job.get('violations', ())]
        self.wait_for(lambda: 'no_initial_compute' in rules())
        (directory / 'finish').touch()
        _, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertEqual(rules(), ['no_initial_compute'])
        [warning] = json.loads((directory / 'violations').read_text())
        self.assertIn(': no GPU compute in the first 3 s of the grant. ', warning)
        self.assertIn(warning, stderr)

    def test_shared_vram_retention_drops_the_original_reservation(self):
        process, directory = self.start_worker('vram_shared', 'shared-retainer')
        self.wait_for(lambda: (directory / 'ready').exists())
        before = next(job for job in self.status() if job['runner_pid'] == process.pid)
        self.assertEqual((before['mode'], before['vram']), ('shared', 0))
        waiter, waiting = self.start_worker('vram_waiter', 'waiter')
        self.wait_for(lambda: (waiting / 'ready').exists())
        # Original 31 GiB reservation would block this 16 GiB waiter.
        time.sleep(3.2)
        self.assertIsNone(process.poll())
        for path in (directory, waiting):
            (path / 'finish').touch()
        self.assertEqual(process.wait(timeout=5), 0)
        self.assertEqual(waiter.wait(timeout=5), 0)

    def test_vram_retention_refuses_another_process_even_with_a_copied_token(self):
        process, directory = self.start_worker('vram_retain', 'retainer')
        self.wait_for(lambda: (directory / 'ready').exists())
        saved_path = self.state / 'state.json'
        self.wait_for(lambda: saved_path.exists() and any(
            job['runner_pid'] == process.pid and job.get('retention')
            for side in json.loads(saved_path.read_text())['sides'] for job in side['jobs']))
        saved = json.loads(saved_path.read_text())
        job = next(job for side in saved['sides'] for job in side['jobs'] if job['runner_pid'] == process.pid)
        with socket.socket(socket.AF_UNIX) as connection:
            connection.connect(str(self.socket))
            connection.sendall((json.dumps({'op': 'retain_vram', 'seconds': 30,
                'resume': {'id': job['id'], 'token': job['token'], 'key': job['key'], 'running': True}}) + '\n').encode())
            reply = json.loads(connection.makefile().readline())
        self.assertFalse(reply['ok'])
        self.assertIn('authenticated lease owner', reply['error'])
        (directory / 'finish').touch()
        self.assertEqual(process.wait(timeout=5), 0)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='gpu-queue-python-')
        self.directory = Path(self.temp.name)
        self.gpu = self.directory / 'gpu'
        self.gpu.mkdir()
        self.bin = self.directory / 'bin'
        self.bin.mkdir()
        package = self.directory / 'gpu_queue'
        package.mkdir()
        (package / '__init__.py').write_text(
            'from ._native import (AuthorityUnavailable, CardProcess, CardSample, CardWatcher, '
            'GpuLeaseInterrupted, Lease, Place, PlaceHandover, PlaceLost, PlaceWaiter, acquire_place, '
            'card_snapshot, inherited_place, place_handover)\n'
        )
        (package / '_native.so').symlink_to(EXTENSION)
        self.socket = self.directory / 'host.sock'
        self.state = self.directory / 'state'
        self.environment = dict(os.environ, PYTHONPATH=str(self.directory),
                                NINFER_MOCK_GPU_DIR=str(self.gpu),
                                PATH=str(self.bin) + ':' + os.environ.get('PATH', ''),
                                GPU_SWITCH_SOCKET=str(self.directory / 'absent-system.sock'))
        config = self.directory / 'config.json'
        config.write_text(json.dumps({'listen': [{'name': 'host', 'path': str(self.socket)}],
            'nvml': str(NVML), 'state_dir': str(self.state),
            'startup_idle_secs': 0.2, 'idle_secs': 0.3, 'gpu_poll_interval_secs': 0.05,
            'sigterm_to_sigkill_secs': 0.1}))
        self.log = (self.directory / 'daemon.log').open('w')
        self.daemon = subprocess.Popen([str(BINS / 'gpu-switch'), '--config', str(config)],
            env=self.environment, stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 5
        while not self.socket.exists():
            if time.monotonic() > deadline:
                self.fail('daemon did not start')
            time.sleep(0.02)

    def tearDown(self):
        self.daemon.terminate()
        self.daemon.wait(timeout=5)
        self.log.close()
        self.temp.cleanup()

    def run_worker(self, scenario):
        checkpoint = self.directory / 'checkpoint.json'
        runtime = self.directory / 'independent'
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), 'worker', scenario,
            str(self.socket), str(checkpoint), str(runtime)], env=self.environment,
            capture_output=True, text=True, timeout=8)
        return process, checkpoint

    def events(self):
        path = self.state / 'failures.jsonl'
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            events = [json.loads(line) for line in path.read_text().splitlines()]
            if any(event['event'] == 'terminal_failure' for event in events):
                return events
            time.sleep(0.02)
        return events

    def wait_for(self, predicate):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        self.fail('restart condition timed out: ' + (self.directory / 'daemon.log').read_text())

    def status(self):
        result = subprocess.run([str(BINS / 'gpu-run'), 'status', '--json'],
            env=dict(self.environment, GPU_SWITCH_SOCKET=str(self.socket)),
            capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)['jobs']

    def start_worker(self, scenario, name):
        directory = self.directory / name
        directory.mkdir()
        checkpoint = directory / 'checkpoint.json'
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker', scenario,
            str(self.socket), str(checkpoint), str(directory)], env=self.environment,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_worker, process)
        return process, directory

    @staticmethod
    def stop_worker(process):
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)

    def restart_daemon(self, lose_state=False):
        self.daemon.terminate()
        self.daemon.wait(timeout=5)
        if lose_state:
            (self.state / 'state.json').unlink()
        # Longer than the GPU poll interval, so EOF and a refused connect are
        # actually exercised before the replacement daemon appears.
        time.sleep(0.25)
        self.start_daemon()

    def start_daemon(self):
        self.daemon = subprocess.Popen([str(BINS / 'gpu-switch'), '--config', str(self.directory / 'config.json')],
            env=self.environment, stdout=self.log, stderr=self.log)
        self.wait_for(self.socket.exists)

    def place(self, *arguments, socket=None):
        return [str(BINS / 'gpu-run'), '--socket', str(socket or self.socket), 'place', '--shared', '--vram', '1G',
                '--expected-secs', '60', *arguments]

    def test_a_place_is_handed_through_exec_and_transferred_to_the_process_that_leases_it(self):
        directory = self.directory / 'place'
        directory.mkdir()
        front_end = subprocess.Popen(self.place('--share', 'kernel-test', '--', sys.executable, '-c', PLACE_OWNER,
                                                str(directory), PLACE_CHILD),
                                     env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop_worker, front_end)
        self.wait_for((directory / 'granted').exists)
        child = int((directory / 'granted').read_text())
        job = next(job for job in self.status() if job.get('share') == 'kernel-test')
        self.assertEqual((job['state'], job['runner_pid'], job['pid']), ('running', child, child))
        self.assertTrue(job['preparation']['ready_at'])
        # The daemon authenticates the place's new owner, before and after a reconnect.
        (directory / 'retain').touch()
        self.wait_for((directory / 'retained').exists)
        self.restart_daemon()
        (directory / 'recheck').touch()
        self.wait_for((directory / 'rechecked').exists)
        self.assertEqual((directory / 'rechecked').read_text(), (directory / 'retained').read_text())
        _, stderr = front_end.communicate(timeout=15)
        self.assertEqual(front_end.returncode, 0, stderr)

    def test_unread_bytes_survive_the_exec_and_a_forked_child_drops_the_place(self):
        fake = self.directory / 'fake.sock'
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(fake))
        listener.listen()
        heard = []

        def serve():
            connection, _ = listener.accept()
            with connection, connection.makefile('rw') as stream:
                heard.append(json.loads(stream.readline()))
                reply = {'ok': True, 'lease_protocol': 2, 'preparation_protocol': 1, 'job': {'id': 1, 'handle': 's1',
                         'resume': {'id': 1, 'token': 'ab', 'key': {'class': 1, 'ns': 1}, 'running': False}}}
                # The grant comes with the telling: it is read before the exec and must survive it.
                stream.write(''.join(json.dumps(line) + '\n' for line in (reply, {'prepare': True}, {'granted': True})))
                stream.flush()
                heard.extend(json.loads(line) for line in stream)

        server = threading.Thread(target=serve)
        server.start()
        program = r"""
import os
import gpu_queue._native as native
handover = native.place_handover()
place = native.inherited_place(handover)
child = os.fork()
if child == 0:
    try:
        os.fstat(handover.fd)
    except OSError:
        os._exit(0)
    os._exit(3)
_, status = os.waitpid(child, 0)
assert os.waitstatus_to_exitcode(status) == 0, 'a forked child kept the place'
with place.lease(vram=1 << 30, expected_runtime_secs=60, shutdown_grace_secs=5):
    print('granted', flush=True)
"""
        result = subprocess.run(self.place('--', sys.executable, '-c', program, socket=fake), env=self.environment,
                                capture_output=True, text=True, timeout=20)
        server.join(timeout=10)
        listener.close()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'granted')
        self.assertEqual([line['op'] for line in heard], ['lease', 'ready', 'release'])
        self.assertEqual(heard[1]['vram'], 1 << 30)

    def test_a_place_waits_for_its_host_claim_in_front_ends_that_hand_both_on(self):
        state = self.directory / 'compile-state'
        state.mkdir()
        with daemon_log.path(self.id()).open('wb') as log:
            service = subprocess.Popen([str(BINS / 'compile-queue'), '--state-dir', str(state), '--minimum-ram', '0',
                                        '--average-ram', '1048576'], stdout=log, stderr=log)
        self.addCleanup(self.stop_worker, service)
        program = r"""
import json, os
import gpu_queue._native as native
claim = native.HostMemoryClaim.inherited()
place = native.inherited_place(native.place_handover())
with place.lease(vram=1 << 30, expected_runtime_secs=60, shutdown_grace_secs=5):
    print(json.dumps({'pid': os.getpid(), 'claim': claim.claim_id}), flush=True)
print(json.dumps(claim.release()), flush=True)
"""
        result = subprocess.run(self.place('--share', 'kernel-chain', '--', str(BINS / 'host-claim'), '--bytes', '8388608',
                                           '--gpu-place', '--state-dir', str(state), '--', sys.executable, '-c', program),
                                env=self.environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        granted, released = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertTrue(released['released'])
        self.assertEqual(released['claim_id'], granted['claim'])
        # The release returns before gpu-switch settles the departure, which waits for a card read after it.
        chain = lambda: next(job for job in self.status() if job.get('share') == 'kernel-chain')
        self.wait_for(lambda: chain()['state'] == 'done')
        self.assertEqual(chain()['pid'], granted['pid'])

    def test_every_declared_policy_keeps_the_one_contract_whose_breach_only_tells_the_holder(self):
        late = ': no GPU compute in the first 3 s of the grant. '
        for scenario in ('watchdog_standard', 'watchdog_lenient'):
            with self.subTest(scenario=scenario):
                process, directory = self.start_worker(scenario, scenario)
                self.wait_for((directory / 'ready').exists)
                job = next(job for job in self.status() if job['pid'] == process.pid)
                self.assertEqual(job['watchdog'], scenario.removeprefix('watchdog_'))
                _, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, stderr)
                [warning] = json.loads((directory / 'violations').read_text())
                self.assertIn('GPU USAGE CONTRACT VIOLATED by ', warning)
                self.assertIn(late, warning)
                self.assertIn(warning, stderr)

    def test_native_release_and_failure_during_daemon_downtime_are_delivered(self):
        # The usual fixture allows only 0.2 seconds without VRAM. Give this
        # explicit 0.25-second outage the production one-second allowance, so
        # its teardown breaks no rule.
        config = self.directory / 'config.json'
        settings = json.loads(config.read_text())
        settings['startup_idle_secs'] = 1
        config.write_text(json.dumps(settings))
        self.restart_daemon()
        for scenario in ['restart_exclusive', 'restart_failure']:
            with self.subTest(scenario=scenario):
                process, directory = self.start_worker(scenario, scenario)
                self.wait_for((directory / 'ready').exists)
                original = next(job for job in self.status() if job['pid'] == process.pid)
                self.daemon.terminate()
                self.daemon.wait(timeout=5)
                (directory / 'finish').touch()
                time.sleep(0.25)
                self.assertIsNone(process.poll(), 'teardown must await the resumed authority')
                self.start_daemon()
                _, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 1 if scenario == 'restart_failure' else 0, stderr)
                self.wait_for(lambda: next(job for job in self.status() if job['id'] == original['id'])['state']
                              == ('failed' if scenario == 'restart_failure' else 'done'))
                if scenario == 'restart_failure':
                    self.assertIn('failure during daemon restart', (self.state / 'failures.jsonl').read_text())

    def test_native_running_leases_survive_repeated_daemon_restarts(self):
        for scenario in ['restart_exclusive', 'restart_shared', 'restart_fork']:
            with self.subTest(scenario=scenario):
                process, directory = self.start_worker(scenario, scenario)
                self.wait_for((directory / 'ready').exists)
                original = next(job for job in self.status() if job['pid'] == process.pid)
                for count in [1, 2]:
                    before = (self.directory / 'daemon.log').read_text().count('resumed by pid')
                    self.restart_daemon()
                    self.wait_for(lambda: (self.directory / 'daemon.log').read_text().count('resumed by pid') > before)
                    resumed = next(job for job in self.status() if job['id'] == original['id'])
                    self.assertEqual(resumed['state'], 'running')
                    self.assertEqual(resumed['pid'], process.pid)
                    self.assertEqual(resumed['runs'], 1)
                    self.assertIsNone(process.poll())
                (directory / 'finish').touch()
                _, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertFalse((directory / 'checkpoint.json').exists())

    def test_native_queued_lease_keeps_its_place_across_restart(self):
        holder, first_dir = self.start_worker('restart_exclusive', 'holder')
        self.wait_for((first_dir / 'ready').exists)
        queued, next_dir = self.start_worker('restart_exclusive', 'queued')
        self.wait_for(lambda: any(job['state'] == 'queued' for job in self.status()))
        original = next(job for job in self.status() if job['state'] == 'queued')
        self.restart_daemon()
        self.wait_for(lambda: (self.directory / 'daemon.log').read_text().count('resumed by pid') >= 2)
        resumed = next(job for job in self.status() if job['id'] == original['id'])
        self.assertEqual(resumed['state'], 'queued')
        self.assertEqual(resumed['runner_pid'], queued.pid)
        self.assertFalse((next_dir / 'ready').exists())
        (first_dir / 'finish').touch()
        _, stderr = holder.communicate(timeout=5)
        self.assertEqual(holder.returncode, 0, stderr)
        self.wait_for((next_dir / 'ready').exists)
        (next_dir / 'finish').touch()
        _, stderr = queued.communicate(timeout=5)
        self.assertEqual(queued.returncode, 0, stderr)

    def test_native_queued_reconnect_remains_interruptible_while_daemon_is_down(self):
        _, first_dir = self.start_worker('restart_exclusive', 'holder')
        self.wait_for((first_dir / 'ready').exists)
        queued, directory = self.start_worker('queued_interrupt', 'queued')
        self.wait_for(lambda: any(job['state'] == 'queued' for job in self.status()))
        self.daemon.terminate()
        self.daemon.wait(timeout=5)
        _, stderr = queued.communicate(timeout=3)
        self.assertEqual(queued.returncode, 0, stderr)
        self.assertEqual((directory / 'checkpoint.json').read_text(), 'interrupted while queued')

    def test_native_checkpoint_survives_restart_without_duplicate_interrupt(self):
        process, directory = self.start_worker('restart_cleanup', 'cleanup')
        checkpoint = directory / 'checkpoint.json'
        self.wait_for(checkpoint.exists)
        shutdown = json.loads(checkpoint.read_text())
        original = next(job for job in self.status() if job['pid'] == process.pid)
        self.assertEqual(original['state'], 'stopping')
        self.restart_daemon()
        self.wait_for(lambda: 'resumed by pid' in (self.directory / 'daemon.log').read_text())
        resumed = next(job for job in self.status() if job['id'] == original['id'])
        self.assertEqual(resumed['state'], 'stopping')
        (directory / 'finish').touch()
        _, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, 0, stderr)
        requests = [json.loads(line) for line in (self.state / 'failures.jsonl').read_text().splitlines()]
        self.assertEqual(sum(event['event'] == 'shutdown_requested' for event in requests), 1)
        for event in requests:
            if event.get('shutdown'):
                self.assertEqual(event['shutdown']['request_id'], shutdown['request_id'])
                self.assertEqual(event['shutdown']['deadline'], shutdown['deadline'])

    def test_native_running_lease_refuses_restart_without_authoritative_state(self):
        process, directory = self.start_worker('restart_exclusive', 'lost-state')
        self.wait_for((directory / 'ready').exists)
        self.restart_daemon(lose_state=True)
        _, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, -signal.SIGTERM, stderr)
        self.assertIn('without retained daemon state', (self.directory / 'daemon.log').read_text() + stderr)
        self.assertFalse(any(job['state'] == 'running' for job in self.status()))

    def test_native_runtime_limit_records_reason_and_runs_checkpoint(self):
        # Ending requests interrupt whichever way a holder takes its yields.
        for scenario in ('runtime_limit', 'boundary_runtime_limit'):
            with self.subTest(scenario=scenario):
                started = time.monotonic()
                process, checkpoint = self.run_worker(scenario)
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertGreaterEqual(time.monotonic() - started, 1)
                self.assertIn('GPU runtime limit exceeded', json.loads(checkpoint.read_text())['reason'])
                self.assertTrue(any(event['event'] == 'terminal_failure' and
                                    'GPU runtime limit exceeded' in str(event) for event in self.events()))
                checkpoint.unlink()

    def test_a_boundary_holder_takes_its_yield_request_without_an_interrupt(self):
        config = self.directory / 'config.json'
        config.write_text(json.dumps(dict(json.loads(config.read_text()), shared_budget_secs=0.5)))
        self.restart_daemon()
        process, checkpoint = self.run_worker('boundary_yield')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('weighted shared GPU budget exhausted', json.loads(checkpoint.read_text())['reason'])
        self.assertTrue(checkpoint.with_name('boundary').exists(), 'the request interrupted the holder')
        self.assertIn('shutdown_handler_started', [event['event'] for event in self.events()])

    def test_unwinding_runs_checkpoint_with_the_interrupt_reason(self):
        process, checkpoint = self.run_worker('unwind')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('GPU runtime limit exceeded', json.loads(checkpoint.read_text())['reason'])
        self.assertTrue(any(event['event'] == 'shutdown_handler_started' for event in self.events()))

    def test_catching_interrupt_can_run_cleanup_explicitly(self):
        process, checkpoint = self.run_worker('catch')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(checkpoint.exists())

    def test_checkpoint_callback_can_acknowledge_its_own_request(self):
        process, checkpoint = self.run_worker('reentrant')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(checkpoint.exists())

    def test_forked_child_does_not_release_the_parent_grant(self):
        process, _ = self.run_worker('fork')
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_collecting_a_callback_cycle_releases_the_native_session(self):
        process, _ = self.run_worker('collected')
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_stalled_checkpoint_still_reaches_termination(self):
        process, checkpoint = self.run_worker('slow_handler')
        self.assertEqual(process.returncode, -signal.SIGTERM, process.stderr)
        self.assertTrue(checkpoint.exists())
        self.assertTrue(any(event['event'] == 'shutdown_handler_started' for event in self.events()))

    def test_gpu_context_teardown_uses_the_existing_shutdown_deadline(self):
        process, checkpoint = self.run_worker('retained')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(checkpoint.exists())
        self.assertFalse(any(event['event'] == 'unclean_release' for event in self.events()))

    def test_queued_acquisition_remains_interruptible(self):
        blocker = subprocess.Popen([str(BINS / 'ninfer-mock'), 'lease-client',
            '--exclusive', '--mem', '1', '--sm', '50', '--hold-ms', '2000'],
            env=dict(self.environment, GPU_SWITCH_SOCKET=str(self.socket)),
            stdout=subprocess.PIPE, text=True)
        try:
            for line in blocker.stdout:
                if line.strip() == 'granted':
                    break
            process, checkpoint = self.run_worker('queued_interrupt')
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn('interrupted', checkpoint.read_text())
        finally:
            blocker.terminate()
            blocker.wait(timeout=5)
            blocker.stdout.close()

    def test_a_failure_report_waits_for_the_reporting_process_to_exit(self):
        process, _ = self.run_worker('failure_before_teardown')
        self.assertEqual(process.returncode, 1, process.stderr)
        events = self.events()
        self.assertTrue(any('reported before teardown' in str(event) for event in events))
        self.assertFalse(any(event['event'] == 'unclean_release' for event in events))

    def test_python_failure_is_recorded(self):
        process, _ = self.run_worker('failure')
        self.assertNotEqual(process.returncode, 0)
        self.assertTrue(any('deliberate worker failure' in str(event) for event in self.events()))

    def test_gpu_use_then_clean_teardown_succeeds(self):
        process, checkpoint = self.run_worker('normal')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(checkpoint.exists())

    def test_missing_estimate_warns_and_explicit_unknown_suppresses_it(self):
        for scenario, warns in [('no_estimate', True), ('explicit_no_estimate', False)]:
            process, _ = self.run_worker(scenario)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual('warning: GPU duration estimate omitted' in process.stderr, warns, process.stderr)

    def test_independent_mode_starts_the_existing_daemon_engine(self):
        process, _ = self.run_worker('independent')
        runtime_socket = self.directory / 'independent/queue.sock'
        try:
            self.assertEqual(process.returncode, 0, process.stderr)
            with socket.socket(socket.AF_UNIX) as connection:
                connection.connect(str(runtime_socket))
                pid, _, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 5
            while runtime_socket.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(runtime_socket.exists())
        finally:
            if runtime_socket.exists():
                with socket.socket(socket.AF_UNIX) as connection:
                    connection.connect(str(runtime_socket))
                    pid, _, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                    os.kill(pid, signal.SIGKILL)

    def test_card_snapshot_and_watcher_return_service_telemetry(self):
        script = textwrap.dedent('''
            import os, sys, time
            from pathlib import Path
            import gpu_queue

            sock = sys.argv[1]
            gpu_dir = Path(sys.argv[2])
            # Wait for daemon's first sample.
            deadline = time.monotonic() + 5
            while True:
                try:
                    snap = gpu_queue.card_snapshot(socket=sock, timeout=2.0)
                    break
                except RuntimeError:
                    assert time.monotonic() < deadline
                    time.sleep(0.05)

            assert snap.name == 'Mock GPU', snap
            assert snap.uuids == ['GPU-00000000-0000-0000-0000-00000000c0de'], snap.uuids
            assert snap.power_limit_watts == 600.0, snap.power_limit_watts
            assert snap.memory_total_bytes and snap.memory_total_bytes > 0
            assert snap.to_dict()['name'] == 'Mock GPU'

            # Unreachable socket raises AuthorityUnavailable naming gpu-switch.
            try:
                gpu_queue.card_snapshot(socket=sock + '.missing', timeout=1.0)
                raise AssertionError('expected AuthorityUnavailable')
            except gpu_queue.AuthorityUnavailable as err:
                assert err.source == 'gpu-switch', err.source
                assert err.operation == 'card_snapshot', err.operation

            # Advertise our own process on the mock card and watch updates stream in.
            claim = gpu_dir / str(os.getpid())
            claim.write_text('mem=512 sm=80 type=C')
            try:
                seen = []
                with gpu_queue.CardWatcher(socket=sock, timeout=2.0) as watcher:
                    for sample in watcher:
                        seen.append(sample)
                        if any(p.pid == os.getpid() and p.computing for p in sample.processes) and len(seen) >= 2:
                            break
                        assert len(seen) < 40, seen[-1]
                busy = seen[-1]
                proc = next(p for p in busy.processes if p.pid == os.getpid())
                assert proc.compute and proc.computing and proc.sm_utilization == 80
                assert proc.memory_bytes == (512 << 20), proc
                assert busy.gpu_utilization == 100
                assert busy.sm_clock_mhz == 2700
                assert busy.compute_process_count == 1
                assert any(name == 'sw_power_cap' and cause == 'power' for name, cause in busy.throttle_reasons)
            finally:
                claim.unlink(missing_ok=True)
        ''')
        proc = subprocess.run([sys.executable, '-c', script, str(self.socket), str(self.gpu)],
                              env=self.environment, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_card_watcher_raises_active_poll_rate_from_idle_and_releases_on_close(self):
        config = self.directory / 'config.json'
        config.write_text(json.dumps(dict(json.loads(config.read_text()),
                                          gpu_poll_interval_secs=0.05,
                                          gpu_idle_poll_interval_secs=2.0)))
        self.restart_daemon()
        script = textwrap.dedent('''
            import sys, time
            import gpu_queue

            sock = sys.argv[1]
            deadline = time.monotonic() + 5
            while True:
                try:
                    gpu_queue.card_snapshot(socket=sock, timeout=2.0)
                    break
                except RuntimeError:
                    assert time.monotonic() < deadline
                    time.sleep(0.05)

            time.sleep(0.15)
            a = gpu_queue.card_snapshot(socket=sock, timeout=2.0)
            time.sleep(0.3)
            b = gpu_queue.card_snapshot(socket=sock, timeout=2.0)
            assert a.sampled_at == b.sampled_at, (a.sampled_at, b.sampled_at)

            stamps = []
            started = time.monotonic()
            with gpu_queue.CardWatcher(socket=sock, timeout=2.0) as watcher:
                for sample in watcher:
                    if not stamps or sample.sampled_at != stamps[-1]:
                        stamps.append(sample.sampled_at)
                    if len(stamps) >= 4:
                        break
            assert time.monotonic() - started < 1.5, f'watcher did not accelerate polling: {stamps}'

            time.sleep(0.15)
            c = gpu_queue.card_snapshot(socket=sock, timeout=2.0)
            time.sleep(0.35)
            d = gpu_queue.card_snapshot(socket=sock, timeout=2.0)
            assert c.sampled_at == d.sampled_at, (c.sampled_at, d.sampled_at)
        ''')
        proc = subprocess.run([sys.executable, '-c', script, str(self.socket)],
                              env=self.environment, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_idle_only_place_select_revocation_and_boundary_yield(self):
        # 1. Revocation during CPU prep: select([place.fd]) wakes immediately, place.revoked() returns reason,
        # and attempting place.lease(...) raises PlaceLost while the normal job is admitted immediately.
        prep_ready = self.directory / 'idle-prep-ready'
        revoke_script = textwrap.dedent('''
            import select, sys, time
            from pathlib import Path
            import gpu_queue

            marker = Path(sys.argv[1])
            handover = gpu_queue.place_handover()
            assert handover is not None
            place = gpu_queue.inherited_place(handover)
            assert isinstance(place.fd, int) and place.fd >= 0
            assert place.revoked() is None
            marker.write_text('preparing')

            started = time.monotonic()
            readable, _, _ = select.select([place.fd], [], [], 5.0)
            elapsed = time.monotonic() - started
            assert readable == [place.fd], f'expected place.fd readable, got {readable}'
            assert elapsed < 2.0, f'revocation wake too slow: {elapsed:.2f}s'
            reason = place.revoked()
            assert reason and 'idle-only place revoked:' in reason, reason

            try:
                with place.lease(vram=0, expected_runtime_secs=60, yields='boundary'):
                    raise AssertionError('revoked place must not acquire lease')
            except gpu_queue.PlaceLost as err:
                assert 'idle-only place revoked:' in str(err), str(err)
        ''')
        idle_proc = subprocess.Popen(
            [
                str(BINS / 'gpu-run'), '--socket', str(self.socket),
                'place', '--exclusive', '--idle-only', '--idle-dwell-secs', '0.2',
                '--expected-secs', '60', '--label', 'py-idle-revoke', '--',
                sys.executable, '-c', revoke_script, str(prep_ready),
            ],
            env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.wait_for(prep_ready.exists)
            fg = subprocess.Popen(
                [str(BINS / 'ninfer-mock'), 'lease-client',
                 '--exclusive', '--expected-secs', '60', '--mem', '1', '--sm', '50', '--hold-ms', '200'],
                env=dict(self.environment, GPU_SWITCH_SOCKET=str(self.socket)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                granted = False
                for line in fg.stdout:
                    if line.strip() == 'granted':
                        granted = True
                        break
                self.assertTrue(granted, 'normal job must be admitted immediately')
                fg.wait(timeout=5)
            finally:
                fg.stdout.close()
                fg.stderr.close()
            _, stderr = idle_proc.communicate(timeout=5)
            self.assertEqual(idle_proc.returncode, 0, stderr)
        finally:
            if idle_proc.poll() is None:
                idle_proc.kill()
                idle_proc.wait(timeout=5)
            if idle_proc.stdout is not None:
                idle_proc.stdout.close()
            if idle_proc.stderr is not None:
                idle_proc.stderr.close()

        # 2. Successful idle-only place -> place.lease(..., yields='boundary') + direct Lease(idle_only=True).
        run_script = textwrap.dedent('''
            import os, sys
            from pathlib import Path
            import gpu_queue

            gpu_dir = Path(sys.argv[1])
            handover = gpu_queue.place_handover()
            assert handover is not None
            place = gpu_queue.inherited_place(handover)
            assert place.revoked() is None
            with place.lease(vram=0, expected_runtime_secs=60, yields='boundary') as lease:
                assert lease.yields == 'boundary', lease.yields
                claim = gpu_dir / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                claim.unlink(missing_ok=True)
        ''')
        ok_proc = subprocess.run(
            [
                str(BINS / 'gpu-run'), '--socket', str(self.socket),
                'place', '--exclusive', '--idle-only', '--idle-dwell-secs', '0.2',
                '--expected-secs', '60', '--label', 'py-idle-ok', '--',
                sys.executable, '-c', run_script, str(self.gpu),
            ],
            env=self.environment, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)

        direct_script = textwrap.dedent('''
            import os, sys
            from pathlib import Path
            import gpu_queue

            sock, gpu_dir = sys.argv[1], Path(sys.argv[2])
            try:
                gpu_queue.Lease(mode='exclusive', socket=sock, expected_runtime_secs=60, idle_dwell_secs=1.0)
                raise AssertionError('expected ValueError when idle_dwell_secs set without idle_only')
            except ValueError:
                pass

            with gpu_queue.Lease(
                mode='exclusive', socket=sock, expected_runtime_secs=60,
                idle_only=True, idle_dwell_secs=0.2, yields='boundary',
            ) as lease:
                assert lease.yields == 'boundary'
                claim = gpu_dir / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                claim.unlink(missing_ok=True)
        ''')
        direct_proc = subprocess.run(
            [sys.executable, '-c', direct_script, str(self.socket), str(self.gpu)],
            env=self.environment, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(direct_proc.returncode, 0, direct_proc.stderr)

    def test_gpu_startup_survives_place_waiter_transfer(self):
        child = textwrap.dedent('''
            import gpu_queue, sys
            place = gpu_queue.inherited_place(gpu_queue.PlaceHandover.from_json(sys.stdin.readline()))
            with place.lease(vram=0, expected_runtime_secs=30) as lease:
                lease.reserve_startup_vram(3 << 30)
                lease.begin_exclusive()
        ''')
        parent = textwrap.dedent('''
            import gpu_queue, subprocess, sys
            with gpu_queue.PlaceWaiter(socket=sys.argv[1]) as waiter:
                waiter.add("start", mode="exclusive", expected_runtime_secs=30,
                           startup_secs=5, startup_vram=2 << 30, exclusive_vram=12 << 30)
                while waiter.next_event(timeout=5)["event"] != "prepare":
                    pass
                with subprocess.Popen([sys.executable, "-c", sys.argv[2]],
                                      stdin=subprocess.PIPE, text=True) as worker:
                    worker.communicate(waiter.transfer("start", worker.pid), timeout=5)
                    assert worker.returncode == 0
        ''')
        proc = subprocess.run([sys.executable, '-c', parent, str(self.socket), child],
                              env=self.environment, capture_output=True, text=True, timeout=12)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_place_waiter_transfer_zero_fds_cancel_and_fork(self):
        child_script = textwrap.dedent(r'''
            import json, os, sys
            from pathlib import Path
            import gpu_queue

            gpu_dir = Path(sys.argv[1])
            handover_json = sys.stdin.readline().strip()
            os.environ['GPU_QUEUE_PLACE'] = handover_json
            handover = gpu_queue.place_handover()
            assert handover is not None and handover.fd == -1, handover
            place = gpu_queue.inherited_place(handover)
            assert isinstance(place.fd, int) and place.fd >= 0, place.fd
            with place.lease(vram=1 << 30, expected_runtime_secs=30, shutdown_grace_secs=5):
                claim = gpu_dir / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                print(json.dumps({'pid': os.getpid(), 'granted': True}), flush=True)
                sys.stdin.readline()
                claim.unlink(missing_ok=True)
        ''')
        driver_script = textwrap.dedent(r'''
            import json, os, socket, subprocess, sys, time
            import gpu_queue

            sock, gpu_dir, child_code = sys.argv[1], sys.argv[2], sys.argv[3]

            def status_jobs():
                with socket.socket(socket.AF_UNIX) as conn:
                    conn.connect(sock)
                    conn.sendall(b'{"op":"status"}\n')
                    return json.loads(conn.makefile().readline())['status']['jobs']

            def wait_for_job(job_id, predicate, timeout=5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    job = next((j for j in status_jobs() if j['id'] == job_id), None)
                    if job is not None and predicate(job):
                        return job
                    time.sleep(0.02)
                raise AssertionError(f'timed out waiting for job {job_id}: {status_jobs()}')

            try:
                gpu_queue.PlaceWaiter(socket=sock + '.missing')
                raise AssertionError('expected AuthorityUnavailable')
            except gpu_queue.AuthorityUnavailable:
                pass

            waiter = gpu_queue.PlaceWaiter(socket=sock)
            child = None
            try:
                assert isinstance(waiter.fd, int) and waiter.fd >= 0, waiter.fd
                added1 = waiter.add(
                    'p1', mode='shared', vram=1 << 30, expected_runtime_secs=30, share='mux-test'
                )
                assert added1['client_id'] == 'p1', added1
                assert isinstance(added1['job_id'], int), added1
                assert isinstance(added1['handle'], str) and added1['handle'], added1
                assert isinstance(added1['told'], bool), added1

                prepare = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    ev = waiter.next_event(timeout=max(0.05, deadline - time.monotonic()))
                    assert ev is not None, 'timed out waiting for prepare event for p1'
                    if ev['event'] == 'prepare':
                        prepare = ev
                        break
                    assert ev['event'] == 'waiting', ev
                assert prepare is not None
                assert prepare['client_id'] == 'p1', prepare
                assert prepare['job_id'] == added1['job_id'], prepare
                assert prepare['handle'] == added1['handle'], prepare

                child = subprocess.Popen(
                    [sys.executable, '-c', child_code, gpu_dir],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, pass_fds=(),
                )
                handover_json = waiter.transfer('p1', child.pid)
                assert isinstance(handover_json, str), handover_json
                parsed = gpu_queue.PlaceHandover.from_json(handover_json)
                assert parsed.fd == -1, parsed.fd

                child.stdin.write(handover_json + '\n')
                child.stdin.flush()
                line = child.stdout.readline()
                assert line, f'child failed before grant: {child.stderr.read()}'
                granted = json.loads(line)
                assert granted == {'pid': child.pid, 'granted': True}, granted

                added2 = waiter.add('p2', mode='exclusive', expected_runtime_secs=30, share='mux-p2')
                assert added2['client_id'] == 'p2', added2
                waiter.close()

                wait_for_job(added2['job_id'], lambda j: j['state'] == 'cancelled')
                p1_job = wait_for_job(added1['job_id'], lambda j: j['state'] == 'running')
                assert p1_job['pid'] == child.pid, p1_job

                _, child_err = child.communicate('release\n', timeout=10)
                assert child.returncode == 0, child_err
                wait_for_job(added1['job_id'], lambda j: j['state'] == 'done')
            finally:
                waiter.close()
                if child is not None:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=5)
                    for stream in (child.stdin, child.stdout, child.stderr):
                        if stream is not None:
                            stream.close()

            with gpu_queue.PlaceWaiter(socket=sock) as w2:
                a = w2.add('p3', mode='exclusive', expected_runtime_secs=30, share='mux-cancel')
                w2.cancel('p3', reason='explicit cancel')
                wait_for_job(a['job_id'], lambda j: j['state'] == 'cancelled')
                parent_fd = w2.fd
                fpid = os.fork()
                if fpid == 0:
                    try:
                        os.fstat(parent_fd)
                    except OSError:
                        pass
                    else:
                        os._exit(3)
                    w2.inherited_close()
                    os._exit(0)
                _, st = os.waitpid(fpid, 0)
                assert os.waitstatus_to_exitcode(st) == 0, st
                b = w2.add('p4', mode='exclusive', expected_runtime_secs=30, share='mux-after-fork')
                w2.cancel('p4', reason='cleanup')
                wait_for_job(b['job_id'], lambda j: j['state'] == 'cancelled')
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket), str(self.gpu), child_script],
            env=self.environment, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_place_lead_time_defers_wakeup_behind_long_exclusive_until_release(self):
        holder_script = textwrap.dedent(r'''
            import os, sys
            from pathlib import Path
            import gpu_queue

            sock, gpu_dir = sys.argv[1], Path(sys.argv[2])
            with gpu_queue.Lease(socket=sock, mode='exclusive', expected_runtime_secs=300, shutdown_grace_secs=5):
                claim = gpu_dir / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                print('granted', flush=True)
                sys.stdin.readline()
                claim.unlink(missing_ok=True)
        ''')
        driver_script = textwrap.dedent(r'''
            import subprocess, sys, time
            import gpu_queue

            sock, gpu_dir, holder_code = sys.argv[1], sys.argv[2], sys.argv[3]
            holder = subprocess.Popen(
                [sys.executable, '-c', holder_code, sock, gpu_dir],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                ready = holder.stdout.readline().strip()
                assert ready == 'granted', f'holder failed: {ready!r} / {holder.stderr.read()}'

                with gpu_queue.PlaceWaiter(socket=sock) as waiter:
                    added = waiter.add(
                        'lead-1', mode='exclusive', expected_runtime_secs=30, share='lead-test'
                    )
                    assert added['told'] is False, added

                    deadline = time.monotonic() + 0.5
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        ev = waiter.next_event(timeout=remaining)
                        if ev is None:
                            break
                        assert ev['event'] == 'waiting', f'unexpected event behind 300s exclusive: {ev}'
                    assert waiter.next_event(timeout=0.1) is None

                    _, holder_err = holder.communicate('release\n', timeout=5)
                    assert holder.returncode == 0, holder_err

                    prepare = None
                    wake_deadline = time.monotonic() + 5.0
                    while time.monotonic() < wake_deadline:
                        ev = waiter.next_event(timeout=max(0.05, wake_deadline - time.monotonic()))
                        assert ev is not None, 'place did not wake after exclusive holder released'
                        if ev['event'] == 'prepare':
                            prepare = ev
                            break
                        assert ev['event'] == 'waiting', ev
                    assert prepare is not None
                    assert prepare['client_id'] == 'lead-1', prepare
                    assert prepare['job_id'] == added['job_id'], prepare
                    assert prepare['handle'] == added['handle'], prepare
                    waiter.cancel('lead-1', reason='done')
            finally:
                if holder.poll() is None:
                    holder.kill()
                    holder.wait(timeout=5)
                for stream in (holder.stdin, holder.stdout, holder.stderr):
                    if stream is not None:
                        stream.close()
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket), str(self.gpu), holder_script],
            env=self.environment, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_acquire_place_requeued_and_host_memory_bytes(self):
        driver_script = textwrap.dedent(r'''
            import sys
            import gpu_queue

            sock = sys.argv[1]
            place = gpu_queue.acquire_place(
                mode='exclusive',
                expected_runtime_secs=30,
                requeued=True,
                host_memory_bytes=4 << 30,
                socket=sock,
                label='py-wave-requeue',
            )
            assert isinstance(place.handle, str) and place.handle, place.handle
            assert isinstance(place.job_id, int) and place.job_id > 0, place.job_id
            place.preparation_wait('waiting for host memory: 4 GiB', parked=False)
            place.preparation_wait('', parked=False)
            with place.lease(vram=0, expected_runtime_secs=30):
                pass

            with gpu_queue.PlaceWaiter(socket=sock) as waiter:
                added = waiter.add(
                    'p-hm',
                    mode='exclusive',
                    expected_runtime_secs=30,
                    requeued=True,
                    host_memory_bytes=2 << 30,
                )
                assert added['job_id'] > 0, added
                waiter.cancel('p-hm', reason='done')
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket)],
            env=self.environment, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_lease_timing_live_and_final_report(self):
        driver_script = textwrap.dedent(r'''
            import sys
            import time
            import gpu_queue

            sock = sys.argv[1]
            lease = gpu_queue.Lease(
                mode='shared',
                vram=1 << 20,
                expected_runtime_secs=30,
                socket=sock,
                label='py-lease-timing',
            )
            keys = {'preparation_seconds', 'gpu_seconds', 'no_vram_seconds', 'no_utilisation_seconds', 'contended_seconds'}
            with lease:
                assert lease.timing is None, lease.timing
                live1 = lease.current_timing()
                assert set(live1.keys()) == keys, live1
                assert live1['contended_seconds'] == 0.0, live1
                time.sleep(0.15)
                live2 = lease.current_timing()
                assert live2['gpu_seconds'] > live1['gpu_seconds'], (live1, live2)
            final = lease.timing
            assert final is not None and set(final.keys()) == keys, final
            assert final['gpu_seconds'] >= live2['gpu_seconds'], (live2, final)
            assert lease.current_timing() == final
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket)],
            env=self.environment, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_external_gpu_provider_and_lease_assignment(self):
        driver_script = textwrap.dedent(r'''
            import json
            import socket
            import sys
            import gpu_queue

            sock_path = sys.argv[1]
            prov = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            prov.connect(sock_path)
            prov_r = prov.makefile('r', encoding='utf-8')
            prov.sendall((json.dumps({'op': 'external_provider', 'provider': 'vast'}) + '\n').encode())
            hs = json.loads(prov_r.readline())
            assert hs['ok'] is True and hs['external_gpu_protocol'] == 2, hs

            reg = {
                'op': 'register_gpu',
                'gpu_id': 'vast-py:0',
                'provider': 'vast',
                'instance_id': 'py-1',
                'device_ordinal': 0,
                'name': 'RTX 5090',
                'compute_cap': [12, 0],
                'vram_total_bytes': 32 << 30,
                'prefer_busy': True,
                'authorized_sides': ['self'],
                'allowed_runners': ['opsec'],
                'owner_agent_id': 'T3-00000000-0000-4000-8000-000000000001',
                'endpoint': {'host': '127.0.0.1', 'port': 22222},
            }
            prov.sendall((json.dumps(reg) + '\n').encode())
            ack = json.loads(prov_r.readline())
            assert ack['event'] == 'ack' and ack['ok'] is True, ack

            target = {
                'runner': 'opsec',
                'allow_local': True,
                'allow_external': True,
                'prefer_external': True,
                'min_compute_cap': [12, 0],
            }
            lease = gpu_queue.Lease(
                mode='exclusive',
                category='test',
                expected_runtime_secs=30,
                socket=sock_path,
                label='py-ext-lease',
                execution_target=target,
            )
            with lease:
                assign = lease.assignment
                assert assign is not None, assign
                assert assign['gpu_id'] == 'vast-py:0', assign
                assert assign['location'] == 'external', assign
                assert assign['endpoint'] == {'host': '127.0.0.1', 'port': 22222}, assign
            assert lease.assignment['gpu_id'] == 'vast-py:0'
            prov_r.close()
            prov.close()
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket)],
            env=self.environment, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_external_gpu_place_and_waiter_target_hint(self):
        driver_script = textwrap.dedent(r'''
            import json
            import os
            import socket
            import subprocess
            import sys
            import textwrap
            import time
            import gpu_queue

            sock_path = sys.argv[1]
            prov = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            prov.connect(sock_path)
            prov_r = prov.makefile('r', encoding='utf-8')
            prov.sendall((json.dumps({'op': 'external_provider', 'provider': 'vast'}) + '\n').encode())
            hs = json.loads(prov_r.readline())
            assert hs['ok'] is True, hs

            reg = {
                'op': 'register_gpu',
                'gpu_id': 'vast-py-prep:0',
                'provider': 'vast',
                'instance_id': 'py-prep-1',
                'device_ordinal': 0,
                'name': 'RTX PRO 6000',
                'compute_cap': [12, 0],
                'vram_total_bytes': 96 << 30,
                'host_ram_total_bytes': 168 << 30,
                'prefer_busy': True,
                'authorized_sides': ['self'],
                'allowed_runners': ['opsec'],
                'owner_agent_id': 'T3-00000000-0000-4000-8000-000000000001',
                'endpoint': {'host': '10.0.0.77', 'port': 22777},
            }
            prov.sendall((json.dumps(reg) + '\n').encode())
            ack = json.loads(prov_r.readline())
            assert ack['event'] == 'ack' and ack['ok'] is True, ack

            # 1) Direct acquire_place receives external GPU target hint.
            ext_target = {
                'runner': 'opsec',
                'allow_local': False,
                'allow_external': True,
            }
            place = gpu_queue.acquire_place(
                mode='exclusive',
                category='test',
                expected_runtime_secs=30,
                socket=sock_path,
                label='py-ext-place',
                execution_target=ext_target,
            )
            assert place.target is not None, place.target
            assert place.target['gpu_id'] == 'vast-py-prep:0', place.target
            assert place.target['location'] == 'external', place.target
            assert place.target['endpoint'] == {'host': '10.0.0.77', 'port': 22777}, place.target
            place.leave('done')

            # 2) PlaceWaiter receives Prepare event with target, and transfer preserves PlaceHandover.target.
            child_script = textwrap.dedent("""
                import sys, gpu_queue
                ho = gpu_queue.PlaceHandover.from_json(sys.stdin.readline())
                assert ho.target is not None and ho.target['gpu_id'] == 'vast-py-prep:0', ho.target
                p = gpu_queue.inherited_place(ho)
                assert p.target is not None and p.target['gpu_id'] == 'vast-py-prep:0', p.target
                assert p.target['endpoint']['port'] == 22777, p.target
                p.leave('child done')
                print('child-ok', flush=True)
            """)
            with gpu_queue.PlaceWaiter(socket=sock_path) as waiter:
                waiter.add(
                    'ext-mux-1',
                    mode='exclusive',
                    category='test',
                    expected_runtime_secs=30,
                    label='py-ext-mux',
                    execution_target=ext_target,
                )
                prep = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    ev = waiter.next_event(timeout=0.5)
                    if ev and ev['event'] == 'prepare' and ev['client_id'] == 'ext-mux-1':
                        prep = ev
                        break
                assert prep is not None, 'did not receive external prepare event'
                assert prep['target'] is not None and prep['target']['gpu_id'] == 'vast-py-prep:0', prep

                child = subprocess.Popen(
                    [sys.executable, '-c', child_script],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                handover_json = waiter.transfer('ext-mux-1', child.pid)
                ho = gpu_queue.PlaceHandover.from_json(handover_json)
                assert ho.target is not None and ho.target['gpu_id'] == 'vast-py-prep:0', ho.target
                out, err = child.communicate(handover_json + '\n', timeout=10)
                assert child.returncode == 0 and 'child-ok' in out, (child.returncode, out, err)

                # 3) Local place wakeup carries target=None.
                waiter.add(
                    'local-mux-1',
                    mode='exclusive',
                    category='test',
                    expected_runtime_secs=30,
                    label='py-local-mux',
                )
                local_prep = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    ev = waiter.next_event(timeout=0.5)
                    if ev and ev['event'] == 'prepare' and ev['client_id'] == 'local-mux-1':
                        local_prep = ev
                        break
                assert local_prep is not None, 'did not receive local prepare event'
                assert local_prep['target'] is None, local_prep
                waiter.cancel('local-mux-1', reason='done')

            prov_r.close()
            prov.close()
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket)],
            env=self.environment, capture_output=True, text=True, timeout=25,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_place_waiter_preparation_wait_parks_unblocks_peer_unparks_and_transfers(self):
        config = self.directory / 'config.json'
        settings = json.loads(config.read_text())
        settings['preparation_places'] = 1
        settings['preparation_places_per_share'] = 1
        settings['preparation_max_jobs'] = 1
        settings['preparation_lead_secs'] = 0.0
        config.write_text(json.dumps(settings))
        self.restart_daemon()

        child_script = textwrap.dedent(r'''
            import json, os, sys
            from pathlib import Path
            import gpu_queue

            gpu_dir = Path(sys.argv[1])
            handover_json = sys.stdin.readline().strip()
            place = gpu_queue.inherited_place(gpu_queue.PlaceHandover.from_json(handover_json))
            with place.lease(vram=0, expected_runtime_secs=30, shutdown_grace_secs=5):
                claim = gpu_dir / str(os.getpid())
                claim.write_text('mem=1 sm=50 type=C')
                print(json.dumps({'pid': os.getpid(), 'granted': True}), flush=True)
                sys.stdin.readline()
                claim.unlink(missing_ok=True)
        ''')
        driver_script = textwrap.dedent(r'''
            import json, socket, subprocess, sys, time
            import gpu_queue

            sock, gpu_dir, child_code = sys.argv[1], sys.argv[2], sys.argv[3]

            def status_jobs():
                with socket.socket(socket.AF_UNIX) as conn:
                    conn.connect(sock)
                    conn.sendall(b'{"op":"status"}\n')
                    return json.loads(conn.makefile().readline())['status']['jobs']

            def wait_for_job(job_id, predicate, timeout=5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    job = next((j for j in status_jobs() if j['id'] == job_id), None)
                    if job is not None and predicate(job):
                        return job
                    time.sleep(0.02)
                raise AssertionError(f'timed out waiting for job {job_id}: {status_jobs()}')

            def wait_for_prepare(waiter, client_id, timeout=5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    ev = waiter.next_event(timeout=max(0.05, deadline - time.monotonic()))
                    assert ev is not None, f'timed out waiting for prepare event for {client_id}'
                    if ev['event'] == 'prepare' and ev['client_id'] == client_id:
                        return ev
                    assert ev['event'] == 'waiting', ev
                raise AssertionError(f'timed out waiting for prepare for {client_id}')

            child = None
            with gpu_queue.PlaceWaiter(socket=sock) as waiter:
                try:
                    # Unknown client_id must raise RuntimeError.
                    try:
                        waiter.preparation_wait('unknown-client', 'waiting', parked=True)
                    except RuntimeError as err:
                        assert 'unknown' in str(err).lower(), err
                    else:
                        raise AssertionError('expected RuntimeError for unknown client_id')

                    added1 = waiter.add(
                        'p1', mode='exclusive', expected_runtime_secs=30, share='mux-park'
                    )
                    if not added1['told']:
                        wait_for_prepare(waiter, 'p1')

                    added2 = waiter.add(
                        'p2', mode='exclusive', expected_runtime_secs=30, share='mux-park'
                    )
                    assert added2['told'] is False, added2

                    # Untold place must raise RuntimeError on preparation_wait.
                    try:
                        waiter.preparation_wait('p2', 'waiting', parked=True)
                    except RuntimeError as err:
                        assert 'told' in str(err).lower() or 'place' in str(err).lower(), err
                    else:
                        raise AssertionError('expected RuntimeError for untold place')

                    # Default parked=False reports wait without freeing slot.
                    waiter.preparation_wait('p1', 'checking compile cache')
                    wait_for_job(
                        added1['job_id'],
                        lambda j: j['preparation']['waiting'] == 'checking compile cache'
                        and j['preparation']['parked'] is False,
                    )

                    # Parking p1 frees the preparation slot so p2 wakes up.
                    waiter.preparation_wait('p1', 'waiting for compile-service: 12 GiB', parked=True)
                    wait_for_job(
                        added1['job_id'],
                        lambda j: j['preparation']['waiting'] == 'waiting for compile-service: 12 GiB'
                        and j['preparation']['parked'] is True,
                    )
                    prep2 = wait_for_prepare(waiter, 'p2')
                    assert prep2['job_id'] == added2['job_id'], prep2

                    # Clearing wait unparks p1 while keeping it transferable ahead of p2.
                    waiter.preparation_wait('p1', '', parked=False)
                    wait_for_job(
                        added1['job_id'],
                        lambda j: j['preparation'].get('waiting') is None
                        and j['preparation']['parked'] is False,
                    )

                    child = subprocess.Popen(
                        [sys.executable, '-c', child_code, gpu_dir],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, pass_fds=(),
                    )
                    handover_json = waiter.transfer('p1', child.pid)
                    child.stdin.write(handover_json + '\n')
                    child.stdin.flush()
                    line = child.stdout.readline()
                    assert line, f'child failed before grant: {child.stderr.read()}'
                    granted = json.loads(line)
                    assert granted == {'pid': child.pid, 'granted': True}, granted

                    _, child_err = child.communicate('release\n', timeout=10)
                    assert child.returncode == 0, child_err
                    wait_for_job(added1['job_id'], lambda j: j['state'] == 'done')

                    waiter.cancel('p2', reason='done')
                    wait_for_job(added2['job_id'], lambda j: j['state'] == 'cancelled')
                finally:
                    if child is not None:
                        if child.poll() is None:
                            child.kill()
                            child.wait(timeout=5)
                        for stream in (child.stdin, child.stdout, child.stderr):
                            if stream is not None:
                                stream.close()
        ''')
        proc = subprocess.run(
            [sys.executable, '-c', driver_script, str(self.socket), str(self.gpu), child_script],
            env=self.environment, capture_output=True, text=True, timeout=25,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(*sys.argv[2:])
    else:
        unittest.main()
