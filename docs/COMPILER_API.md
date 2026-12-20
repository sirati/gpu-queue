# Native compiler and GPU APIs

`gpu_queue` is a Rust PyO3 extension. The compiler daemon is `compile-queue`.
It executes the submitted compiler executable directly. There is no compiler
worker executable, Python scheduler, Python socket transport, or old-state import.

## Run the compiler service

Entering ML-project's Nix environment performs no service operation. Its runner
owner deploys a pin explicitly and verifies it (ML-project's
`tools/kernel_testing/README.md`, section 9, "The compile service"). The Python
API only connects to its socket. To apply/start the packaged service directly,
run `compile-queue --activate-user-service`. It needs
no sudo. Changed package declarations request a graceful replacement; unchanged
declarations only start the existing service. Compilation subprocesses cannot
activate their own service.

Run one `compile-queue` per user under a service manager. Its default state is
`/var/tmp/rust-compile-<uid>`. The service binds a Linux abstract Unix socket
whose name includes the canonical state directory. No socket file or lock file
can survive a crash and obstruct startup. A second daemon for the same state is
refused by the kernel before it can change queue metadata.

```
compile-queue --state-dir /var/tmp/rust-compile-1000 \
  --minimum-ram 10737418240 --average-ram 1073741824
```

`--minimum-ram` preserves host memory headroom. `--average-ram` is the default
reservation for a command that omits `memory_bytes`. `--overcommit-percent` sets
the overcommit budget (below, Memory admission). Explicit per-command memory
estimates let smaller compilations fit alongside larger ones. The daemon also
respects its CPU affinity, measured idle CPU capacity, existing command RSS,
its cgroup's memory ceilings. It leaves one CPU core free and fills the remaining
eligible compilation slots on each scheduling pass. A group limit restricts that
group's concurrent commands, not the whole daemon.

Slots are shared between parties (the systemd unit of the submitting process unless a submission names
a `party`), not between groups: each free slot goes to the party with ready work
that holds the fewest running commands, and equal holdings go to the party whose
last turn is oldest. Within a party its groups are served in submission order, so
earlier rows finish first; a hand-over keeps that order. What a party was served
before never counts, so a long-running large campaign keeps its share of slots while
a newly arrived small one takes its turn beside it. Priority weighs the share: a
party at priority p holds 1+p times the slots of a priority-0 party (1/(1-p) below
zero). One party never takes more than two thirds of the eligible slots. Health
lists each group's `party_running` and `party_last_turn`. The shares count running
commands that declare a runtime and started in this boot; a command restored from before
runtimes were declared is held outside the service, like memory any other process holds.

A host claim's party is the systemd unit of the process that registered it: the deepest component of its
cgroup path that ends in `.service` or `.scope`. This is a naming convention, not a lookup: a delegated
sub-cgroup named with such a suffix is a party of its own. The party is read once, at registration, saved with
the claim, and never changes, also when the process moves. A claim saved by generation 19 or earlier takes the
unit of its current owner when a successor first restores it, saved before that successor serves; an
unreadable recorded process refuses that restore, and a claim each of whose processes is gone is
`unit-unknown` and ends at the first pass. Groups submitted before generation 20 keep the party they were
given.

### Memory admission

Each scheduling pass computes once what may be admitted (the smaller of the sample's and
a fresh reading of available memory, less the headroom, running commands' unused cells and
granted claims' unused declarations, kept signed) and serves the classes in order, each
from what the one before left:

1. The aged head (below), then ordinary claims and each party's next ordinary command by
   party share, then the ordinary launches by slot shares, then ordinary claims still
   pending.
2. Requests above 10 GB, compiles before claims, from what every smaller request left.
   They are never reserved for.

A `gpu_place` claim without a verified place handle is ordinary: nothing ties it to a told
GPU place, so admission does not treat it as work next on the GPU. From generation 30, a
`gpu_place` claim of at most 10 GB (`LARGE_REQUEST`) that carries a `gpu_place_handle`
verified as a told place enters the `Class::Gpu` fast-lane. Admission runs the GPU pass
before ordinary requests and reserves memory for the first waiting GPU claim in
`heads.gpu`. Any `gpu_place` claim above 10 GB stays in the large class, and any claim
without a verified told-place handle stays ordinary.

What the service's own work can free, S, is what is left plus the declarations of its
work that ends: the cells of running commands with a runtime, and granted `host_only`
claims. Memory held by `gpu_place` claims, by claims of unknown purpose or outside the
service is not counted.

An ordinary request that the share passes keep passing over gets the aged head: a pending
claim, or a command waiting for memory (its cell exceeds what is left and what the last
pass's launches left), 30 s past its eligibility and at most S. The turn to hold it
rotates over the parties with such a request in name order, and a party's oldest request
goes first. The head's bytes are reserved against every younger admission; a claim head
that fits is granted at once, and a command head launches by the slot shares like any
command, with its reservation. While the head does not fit, a younger command runs ahead
into its bytes only if contracted running compiles alone cover the head's shortfall and,
from its own admission, the younger command is declared to finish by the EASY-backfill
shadow time (the earliest declared compile finish at which exiting contracted compiles
raise `left` to at least the head's bytes), and the head then waits for it too. Because
each run-ahead subtracts its ordinary bytes from `left` and restores them by that shadow
time, backfilling cannot extend the shadow time or stall the aged head behind a longer
unrelated compile. A head waits only for work the service admitted and that
ends: once that work has ended and the head still does not fit, it is released and gives
way until the work then running has ended; a fitting command head is released when what it
lacks (a slot, its group's or party's limit) is held by nothing that ends. Nothing of this
is saved: after a restart the oldest request gets the first head.

Each pass that changes a request's decision, admits anything, changes a head or the turn,
or in which a head reserves writes one `compile-queue: admission {...}` record to standard
error with every input of its decisions and the service instance that wrote it (`instance`:
its boot id, pid and start ticks); health's `admission` repeats the last one and
`heads` shows the GPU head, the aged head and the turn. `compile-queue
--check-admission-records < journal` checks a journal's records against these rules, each
instance's records from that instance's first, and `--derive-admission-records < journal`
prints each record as the check derives it from its inputs and decisions. Each generation checks
the records its own rules wrote: after a hand-over across generations, check each generation's
instances with that generation's executable (a generation-19 check refuses a generation-18 GPU turn,
whose class generation 19 no longer has). Each record carries `number`, its place among the records its
instance wrote, from 1. It is a diagnostic: health's `admission` shows the last one. The check reads no
rule from it, and a journal missing records is not proved complete or incomplete by it. A record is one
line written in one call. It omits `aged` and `own_work` when they equal those of the record its instance
wrote for the tick before; the check, and any reader, carries an omitted section from that record (health's
`admission` holds every section). A claim request is named by its ID and its registration
order; health lists each claim's `order`. A generation-20 check refuses records in which a registration's party
changes or a head's grant names another party.

### The overcommit budget

From generation 21, `--overcommit-percent P` (default 25, at most 50) sets the overcommit
budget B to P percent of `--minimum-ram`: the part of the floor admission may lend. A larger
value refuses to start, with exit status 2, before the state directory, the endpoint or any
state is touched; a hand-over passes the option to its successor. B is 0 while the service
runs unconfined, since nothing then caps a cell.

A command whose `expected_memory_bytes` F is below its cell C is admitted with F from the
budget and C − F lent, when what B can still lend (B less the lending running attempts hold)
holds C − F and the budget holds F; otherwise it is admitted at its whole cell, as every
command without an expected figure is, or waits. One rule decides every launch. The cell is C
either way: `memory.max` is C, no `memory.high` is written, and out-of-memory growth raises it
exactly as before. A command that grew is admitted at its whole grown cell.

Each running attempt holds its cap (`memory_bytes`) as an ordinary reservation plus its lending
(`lending_bytes` in its running record, absent when 0). The budget adds back min(Σ lending, B),
so an attempt costs the budget exactly its ordinary reservation, which is also what the party
RAM shares and S count. When an attempt is killed for outgrowing its cell, each sibling's raise
is the same as without B; it is funded from the dead attempt's ordinary reservation first and
then from its lending, which moves to the sibling as lending. Lending inherited above the
current B (after a restart with a lower floor or percent, an unconfined restart, or the
rollback build) is charged as ordinary until its attempts end, and nothing new is lent while
Σ lending ≥ B. Restore refuses a running record whose `lending_bytes` is not an integer or
exceeds its `memory_bytes`, and states the bound in one line, `compile-queue: the overcommit
budget is B bytes; running attempts hold L bytes of lending, A bytes added back, E bytes
charged as ordinary until their attempts end`.

Health's `lending` reports `overcommit_bytes` (B), `lending_bytes` (Σ lending),
`added_back_bytes` and `charged_as_ordinary_bytes`, with or without a resource sample. Each
admission record carries `overcommit` and `lending` as facts, and each launch its `expected`
figure (its cell when it declares none) and `lent`, which the check derives from them. A result
carries `expected_memory_bytes` when its job declares one, and `lending_bytes` when its attempt
held lending at its end. Health's capabilities name `expected_memory`; a client refuses locally
to submit a group with an expected figure to a service that does not name it. The rollback
build lends nothing whatever its configuration, charges inherited lending as ordinary until its
attempts end, and keeps every field above.

The state format is versioned and belongs exclusively to this implementation.
The daemon rejects unrelated state instead of interpreting old queue files.

## Submit compilations together

```python
from pathlib import Path
from gpu_queue import CancelToken, CompileJob, CompileGroup, CompilerQueue

cwd = str(Path.cwd())
queue = CompilerQueue()
objects = [
    CompileJob(
        f"feature-object-{index}",
        ["cc", "-c", source, "-o", f"object-{index}.o"],
        cwd,
        expected_runtime_secs=30,
        memory_bytes=512 << 20,
    )
    for index, source in enumerate(["first.c", "second.c", "third.c"])
]
link = CompileJob(
    "feature-link",
    ["cc", "object-0.o", "object-1.o", "object-2.o", "-shared", "-o", "feature.so"],
    cwd,
    expected_runtime_secs=10,
    dependencies=[job.job_id for job in objects],
    memory_bytes=1 << 30,
)
group = CompileGroup("feature-build-source-commit", [*objects, link])
queue.submit(group)
# Submit other independent groups here before waiting.
status = queue.wait(group.group_id, CancelToken())
```

Submit all independent compiler commands in one group, or publish several groups
before waiting. Each command receives one CPU and has CUDA devices hidden.
OpenMP, MKL and OpenBLAS thread counts are one. A command must represent one
compilation, not a controller which submits another group and waits for it.
Do not invoke a parallel build driver inside one command; expose its independent
compiler invocations as jobs so the daemon can schedule them across cores.

A dependency starts only after every prerequisite succeeds. A failed or cancelled
prerequisite produces a terminal dependency failure without running the dependent
command. Cycles and unknown dependencies are rejected before publication.
`max_running=0` means no additional group limit. Set a positive limit only when
that group needs a specific resource bound.

Every command declares `expected_runtime_secs`, the seconds it runs. There is no
default: a group with an undeclared command is refused at submission. A command
declaring more than 10 GB of memory is accepted with a warning, because admission
serves requests that large last and reserves memory for them only after they have
waited long enough to age for a turn (300 s, vs 30 s for ordinary requests);
verify the work needs that much and declare less where it can. `HostMemoryClaim`
requests above 10 GB receive the same warning when queued.

`CompileJob` accepts `env`, `inherit_environment`, and string `metadata` as well
as the arguments above. With `inherit_environment=False`, provide the complete
environment required by the executable, including its `PATH` where necessary.
IDs are durable and globally unique within this compiler state. Repeating an
identical group publication is idempotent; changing a published declaration under
the same identity is an error. Use a new identity for intentionally new work.

`CompileJob(…, expected_memory_bytes=None)` may declare the memory a command is
expected to use, at most its cell. A command that declares it declares its
`memory_bytes` too: an expected figure of 0, above `memory_bytes`, or beside no
`memory_bytes` is refused before publication. The cell stays `memory_bytes`, which
caps the command as before, and a command that grew after an out-of-memory kill is
admitted at its whole grown cell. Admission reads the expected figure from compile
service generation 21 on; before it, the figure changes nothing.

From generation 30, `CompileJob` also accepts `execution_class`, `log_path`, and
`cancel_file`:

- `execution_class="compile"` (default): schedules a local compilation with one compiler
  CPU slot and requires a positive `expected_runtime_secs`.
- `execution_class="host"` (capability `host_tasks`): schedules a host task under
  `compile-queue` host-memory admission. `expected_runtime_secs` is optional, and the
  daemon passes the granted claim to the spawned process in `HOST_MEMORY_CLAIM`.
- `execution_class="remote_wait"` (capability `remote_compile_slots`): schedules a
  remote-compilation waiter job with zero local compiler CPU slots. `expected_runtime_secs`
  is optional.
- `log_path` and `cancel_file`: optional absolute paths for the job's combined output log
  and pre-launch cancel marker. Setting either on a `"compile"` job requires the
  `host_tasks` capability. If `cancel_file` exists before spawn, the daemon marks the job
  `cancelled` without starting the process.

## Results, errors and cancellation

`queue.status(group_id)` returns a `CompileStatus`. Its `jobs` are typed
`CompileResult` values with `job_id`, `group_id`, `outcome`, `returncode`, `detail`,
`queued_at`, `started_at`, `finished_at`, `execution_seconds`, and `log_path`.
Each finished result also reports its contract: `expected_runtime_secs`,
`peak_memory_bytes`, `p90_memory_bytes`, `median_memory_bytes`, `median_cores`
(at least 1) and `p90_cores`, sampled from the command's memory cell, and
`warnings` naming each violation: a runtime more than 50% over the declaration,
under half of it, or a peak more than 25% below the declared memory.
A result the service reaped also carries `attempt` (`CompileResult.attempt`, a
`CompileAttempt`): the facts of the attempt it concludes, as the instance that
concluded it saw them. `launch` (`CompileLaunch`) holds its cell (`cell_bytes`),
its expected figure (`expected_bytes`, the cell when the command declares none or
grew) and what the overcommit budget lent it (`lending_bytes`); `moves`
(`CompileMove`) lists each raise it received from an out-of-memory-killed sibling,
in order, with when (`at`), the sibling's `donor_job_id` and `donor_started_at`, the
lending that moved and its cap after the raise; `cause` is `success`, `failure`,
`out_of_memory`, `cancelled` or `lost`; `peak_reset` says that its cell's memory
controller was restored while it ran, so `peak_memory_bytes` counts from then. The
attempt's identity is its `job_id` and `started_at`, its cap at the end is
`memory_limit_bytes` and its lending at the end `lending_bytes`. What a result
cannot state, it states as unknown: an attempt the instance restored (across a
restart or a hand-over, or an intent restored before its process spawned) has
`launch` null and lists only the moves after the restore, and says nothing about
whether a process spawned; earlier attempts of the job, such as one killed for
outgrowing its cell and run again, appear in no result, and nothing counts them.
A failed spawn's, a pending job's and a running job's results carry no `attempt`.
Nothing in admission reads it.

Timestamps are Unix seconds. `complete` means all commands are terminal;
`successful` means they all succeeded. A running result also exposes `pid`.

`queue.wait(group_id, token)` releases the Python interpreter while Rust waits and
stays pending until every command is terminal; a busy queue never fails it, and a
restart or hand-over reconnects and asks again. Beside the parked wait Rust probes
the service every 5 s with a brief health (`{"op":"health","brief":true}`: `protocol`,
`pid`, `start_ticks`, `boot_id`, `draining` and `capabilities`; a service that knows no
brief health answers in full). When the service stays unanswered for 60 s (the
outage's start counted, a pending probe included), or the wait cannot be written to
it within 60 s, the wait raises `gpu_queue.AuthorityUnavailable`: an outage to stop
on and resume after, never a verdict. Detecting an outage that only a probe sees
adds at most one probe interval. Every other request (`submit`, `status`, `cancel`,
`health`) is answered within 60 s or raises `AuthorityUnavailable`;
`CompilerQueue(request_timeout=...)` gives a service probe a deadline of its own.
`AuthorityUnavailable` is a `RuntimeError` and names its `source` and `operation`;
a refusal or an invalid request raises `RuntimeError`. A missing state directory
raises `AuthorityUnavailable` when the client is constructed.

`token` is a `gpu_queue.CancelToken`. Cancelling it, from any thread and before or
during the wait, ends the wait locally with `asyncio.CancelledError`; the service
keeps the group, and a later wait reattaches. A caller that nothing cancels passes
a fresh token. Python signals still interrupt the wait without withdrawing work. A command running past twice its `expected_runtime_secs` is ended and fails with
that reason; queue waiting time never ends a compilation. By default, unsuccessful terminal results raise
`CompilationFailed`, with the full status attached as `exception.status`.
Use `check=False` to inspect results without raising. An actual non-zero exit is
recorded with its exact exit code or negative signal number, plus its log.

```python
queue.cancel(group.group_id, "owner no longer needs pending compilation")
queue.cancel(group.group_id, "owner cancelled this command",
             job_id="feature-link", include_running=True)
```

Cancellation preserves running commands unless explicitly requested otherwise.
An explicit running cancellation sends SIGINT, then SIGTERM after
one second, then SIGKILL after another second. Process birth identities and pidfds
fence signal delivery. Terminal receipts retain their original reason and cannot
be overwritten by a later cancellation. Cancellation is never success.

On graceful service shutdown, the daemon stops admitting new commands and drains
its direct children, preserving their exact exit statuses. Queued commands remain
for the replacement daemon. After a crash, identified commands retain custody
until they exit and are never duplicated. If the old parent died before recording
the exit status, the result is `lost`, with `returncode=None` and an explicit
unknown-cause explanation. It does not invent SIGKILL or claim success. A durable
dispatch intent also prevents an ambiguous crash during spawn from causing an
automatic second execution.

## CPU preparation and GPU admission

The compiler queue owns compilation, and the GPU daemon owns GPU leases. Finish
compilation and CPU preparation before acquiring a GPU lease. Never wait for a
compiler result, host reservation, or another queue while holding a GPU lease.

GPU preparation executes outside the compiler queue without reserving compiler
CPU slots or changing CPU affinity. Preparation finishes before requesting the
GPU lease. Only actual compilation commands consume compiler slots.

Acquire the GPU through the native API only after all prerequisites are ready:

```python
from gpu_queue import Lease

with Lease(
    mode="shared",
    vram=4 << 30,
    expected_runtime_secs=20,
    category="test",
    label="kernel feature correctness source-commit",
    priority=0,
) as lease:
    run_gpu_check(prepared)
    release_all_owned_gpu_allocations()
```

Shared jobs declare positive VRAM bytes. Exclusive jobs use `mode="exclusive"`
and `vram=0`. Both modes declare an expected duration in seconds. Omitting it
warns; `expected_runtime_secs=-1` explicitly declares no estimate and suppresses
that warning. Positive estimates enable bounded shared backfilling: a shared job
may pass a blocked waiter only if its VRAM fits and its estimate fits the longest
remaining declared runtime among active jobs.

Use `category="benchmark"` for timing, `"accuracy"` for numerical accuracy,
`"test"` for correctness or resource checks, and `"other"` for other work.
Priority ranges from -128 through 127, with zero as the default. Positive priority
may advance work according to the GPU queue's fairness rules; it does not bypass
capacity or exclusivity. Names should identify the kernel, feature, operation and
actual source commit.

Allocate VRAM within one second of admission and start GPU computation within
three seconds. Prepare imports, fixtures and CPU reference data before admission.
Every owned VRAM allocation must be gone before normal release. A context with
zero externally measured VRAM is allowed. The watchdog rules, the GPU usage
contract, apply to shared and exclusive jobs alike. A grant that breaks one keeps
running; the holder sees `GPU USAGE CONTRACT VIOLATED` on stderr and the broken
rules in `lease.violations`, and must fix its use of the GPU.

If an admitted operation discovers missing compiled code, propagate the exception
through the `Lease` context so the attempt is recorded as failed. Alternatively,
a caller deliberately withdrawing an incomplete attempt calls
`lease.cancel("missing compiled object; continuation required")`. Cancellation
releases the lease and records the reason instead of marking the attempt done.
Only after leaving the lease should the caller publish and wait for the missing
compilation. A future GPU attempt acquires a new lease. `__exit__` preserves the
explicit cancellation instead of replacing it with success.

For graceful cleanup when the queue ends a grant (a kill, cancellation, runtime
limit or cooperative yield), pass `shutdown_handler=save_checkpoint`.
`GpuLeaseInterrupted` includes the reason, request identity and deadline. The
context manager acknowledges and runs the handler while unwinding. A caller that
catches the exception inside the context calls `lease.run_shutdown_handler()`;
a caller managing cleanup itself acknowledges with
`lease.shutdown_started(request_id)`. Cleanup does not renew the GPU grant.

Once a shared grant has allocated its hot working set, it may call
`lease.settle_vram(peak_bytes=None, headroom_bytes=256 << 20) -> int`
(`vram_settle_protocol: 1` on the lease grant reply) to monotonically shrink its
reserved VRAM down to `max(current_nvml, observed_nvml_peak, peak_bytes or 0) + headroom_bytes`
(capped at its current reservation; fail-closed if no VRAM has been observed or
reported yet). Shrinking triggers an immediate fresh NVML sample and reschedules
waiting shared jobs into the freed room while `room.rs` still accounts for
`max(declared, actual)`. On exclusive or retained leases, `settle_vram` is a
no-op returning `0`; settled reservations persist across `gpu-switch` restarts.

## Python packaging

The Nix Python package is built with the interpreter supplied by its package set.
Use the flake overlay's `pythonPackagesExtensions`, or call `python-package.nix`
from your selected Python package set. There is no fixed Python minor version.
The transport, scheduling and GPU client are Rust; the Python package initializer
only exports PyO3 classes.

## Claim host RAM before fixture preparation

`HostMemoryClaim` reserves one aggregate byte budget for a native preparation
owner. It does not submit a command, acquire a GPU lease, reserve compiler slots,
or change CPU affinity. The Rust authority serializes RAM claims against compiler
RAM reservations while maintaining the service's configured memory headroom.

```python
from gpu_queue import HostMemoryClaim

# The context manager acquires with a token of its own; `memory.acquire(token)` takes a CancelToken.
with HostMemoryClaim(memory_bytes=batch_peak_bytes, label="both-source fixtures") as memory:
    # Prepare only after __enter__ grants the entire batch budget.
    fixtures = prepare_batch()
    workers = start_workers_waiting_for_inputs()
    for worker in workers:
        memory.track_worker(worker.pid)
    try:
        supply_prepared_inputs(workers, fixtures)
        collect_results(workers)
    finally:
        stop_and_join_owned_workers(workers)
        del fixtures
```

Include every source, seed, retained fixture, worker-private copy, and transient
preparation allocation in `batch_peak_bytes`. Partition a campaign into batches
that fit the host. A request exceeding usable host/cgroup capacity fails before
preparation. Only one aggregate claim may be outstanding per process; overlapping
process-tree claims are rejected. Incremental partial acquisitions cannot be used
to hold some RAM while waiting for the rest. A pending claim stays queued until
granted; interrupting its owner, or cancelling the token given to `acquire`
(`asyncio.CancelledError`), withdraws it. The wait for the grant has the same
outage rule as `queue.wait`, and every reissue after a reconnect carries the whole
declaration. A claim's final cleanup (`release`, the release after a failed
acquisition, and the abandon of a dropped handle) shares one 10 s deadline from
its first step. No answer renews it, a refused release included: a later release
and the abandon spend what remains, after which nothing more is sent and process
lifetime is the fallback.

Register each child immediately after spawning, before it starts preparation.
The authenticated original owner alone can update or release its claim. Release
refuses living registered workers; join them first. A crashed owner automatically
releases its claim after registered workers exit. Living orphan workers remain
charged, so an owner crash cannot allow another preparation to reuse their RAM.
A dropped handle retires its claim using the same worker-lifetime rule.

Claims use process birth identities and survive separate-process service handover
and daemon restart within one boot. `host-memory.json` is replaced in place without a
sync: every reader of the boot finds it in the page cache, a crash of the service loses
nothing, and restore discards claims of an earlier boot (also a file an earlier boot's
crash left undecodable). No filesystem ownership locks or Python scheduling state are
used. Anonymous proportional resident memory (`Pss_Anon`) accounts for fork-shared pages
once; unavailable measurement receives no credit against the declared reservation. A
pending claim is not measured; its grant reads its processes exactly, as the baseline. A
granted claim's processes are all read exactly once the processes first seen since every
claim's last exact read (outside the service's compiles, joiners of a claim's tree
included) share 64 MiB of anonymous memory (each one's `RssAnon` less its `Pss_Anon`), and
once a minute; a process joining a tree is read exactly alone. Between those reads each
process's `Pss_Anon` is its exact one moved by the
`RssAnon` it gained or lost since, a counter read, less twice the counter's error bound (the
kernel reads it without the CPUs' unfolded local counts, each under a batch of max(32,
2 x CPUs) pages: under 16 MiB on 32 CPUs), so the counter's error never raises it. Without a
fork that estimate is never above the true figure; forks lower the claims' figures together by less
than their children's shared anonymous memory, so by less than 64 MiB between reads (the
count is taken as a tick opens, before any claim is measured).
`CompilerQueue().health()['host_memory']` reports protocol 1, claimed bytes,
unallocated bytes, pending/granted counts, owner PIDs, and registered workers.

### What a claim used

Admission observes every granted claim at its 250 ms ticks and reports two
figures in the claim's status, in health and in the answer to its release:

- `observed_peak_bytes`: the largest anonymous memory measured of the claim
  above its grant-time baseline. Admission counts it, less the `RssAnon`
  counter's error bound for each process estimated between exact reads.
- `observed_high_water_bytes`: the sum, over the processes seen in the claim's
  tree, of each one's largest resident set (`VmHWM`); the service keeps a mark per
  process while it is in the tree, and the marks of those that left as one sum. A release carries the
  releasing process's own final `VmHWM`, which the service takes as its value;
  `release()` returns the service's answer.

Neither figure is a bound: a child that peaks and exits between two ticks, or
lives less than one, can be missed. Only a memory cgroup per claim would give a
complete lifetime peak, and claims run in their campaign's own unit.

The claim's `warnings` name a use beyond the declaration ("used more than its
declared X bytes", definite, since a sample never exceeds the truth), a use beyond a
settled reservation ("used more than its settled reservation of X bytes"), and, as
information, an observed high-water whose 1.25x is below 0.75x the declaration. The
declaration stays its owner's to change.

A granted claim's authenticated owner may call `claim.settle(headroom_bytes=512 << 20)`
(`host_memory_settle`, capability `claim_settle`, generation 29) once its bulk host
allocations are in place. The service takes an exact `Pss_Anon` reading of the claim's
live process tree and monotonically lowers its active reservation (`effective_memory_bytes`
/ `settled_bytes`) to `min(effective_memory_bytes, allocated + headroom_bytes)`, leaving
`memory_bytes` (the upfront declaration) unchanged for reporting while immediately freeing
unused reservation from `claims_unused`, `own_work`, and party RAM shares.

Health lists `capabilities` a client may rely on beyond protocol 1, which
gen-16 clients require exactly: `peaks` reports these figures. Capabilities
are never removed.

### Declared purpose

An acquisition may declare `purpose`: `gpu_place` (held for work next on the
GPU) or `host_only` (held only for host work, which ends). Absent means
unknown, which is what every generation-16 client sends and what state saved
by generation 16 restores as. Status and health show it, and a repeated
acquisition with a different purpose is refused as conflicting. Admission counts
`host_only` claims as work that ends (Memory admission, above); `gpu_place` and unknown
claims are ordinary and never counted. Python acquisition declares none.

### The `host-claim` front-end, and handing a claim on

```
host-claim [--bytes N (--gpu-place | --host-only)] [--protect] [--label L] [--priority P] [--state-dir D] \
           [--cancel-file PATH] [--outage-file PATH] -- ARGV
```

`host-claim` waits for the claim in a process that holds nothing else, then
executes ARGV in the same process with
`HOST_MEMORY_CLAIM={"claim_id","memory_bytes","state_dir"}`. It needs the
`transfer` and `purpose` capabilities. It exits 125 when the cancel file
appears while it waits (within a second), 75 when the compile service does
not answer within 60 s, stays unanswered for 60 s during the wait, or lacks a
capability (an outage, never a verdict), and 2 on a usage error, including
`GPU_QUEUE_PLACE` set without `--gpu-place`. Before every exit 75, of the compile
service or of a handed-over place's gpu-switch, it records the outage at
`--outage-file` by one durable write, if its launcher gave one; stderr keeps the
reason too. `gpu_queue.FrontEndOutage.read(path)` reads that record, with its
`source`, `operation` and `reason`, and returns None when there is none; the
format has this one codec.

The executed program adopts the claim with `HostMemoryClaim.inherited()`,
which checks that it is granted, owned by this process and of the stated
bytes, and may give it to a live descendant that owns no claim with
`claim.transfer(pid)`. The service saves a transfer before it answers, and
answers a resent transfer from the previous owner naming the current one
again; anything else the previous owner asks is refused with "transferred
to <pid>". An unreachable service or a missing capability raises
`gpu_queue.AuthorityUnavailable`; a refusal raises `RuntimeError`.
`gpu_queue.LARGE_REQUEST` is the 10 GB large class.

### Protection from the host running out of memory

A job that holds much host memory can register for protection instead of claiming it (generation 25, capability
`oom_protection`). A protection reserves nothing and never waits: admission is as it was, so compiles keep running
while memory is available. While one lives:

- once the available memory (MemAvailable, bounded by the service's cgroups) falls under the protection floor, half
  the service's `--minimum-ram` headroom (5 GiB at 10 GiB), the service ends its own running compiles, the youngest
  first, until what their cells hold covers the floor and 1 GiB beyond (less what compiles already ending still
  hold). It kills them at once (their cell, then their process group), and re-queues their jobs with their cells as
  they were: such an attempt is neither a failure nor an outgrown cell, and its log says why;
- no compile starts for 60 s after one was ended, so a re-queued compile does not start into the growth that ended
  it.

Independently of protections, every compile process runs with `oom_score_adj` 1000, so the kernel's OOM killer
takes a compile, which runs again, before anything else.

A protection belongs to the process that registered it, by pid and birth, and ends when that process exits or at its
release; the same process may also hold a claim. Register it with `host-claim --protect [--label L] -- ARGV`, alone
or beside `--bytes N --gpu-place|--host-only`: the program, executed in the same process, holds it, and finds it in
`HOST_MEMORY_PROTECTION={"protection_id","state_dir"}`. In Python:

```python
with gpu_queue.HostMemoryProtection(label="inkling-qad") as protection:
    ...  # allocate and train; protection.protection_id names it
gpu_queue.HostMemoryProtection.inherited()  # the one host-claim --protect handed over
```

The operations are `host_memory_protect` and `host_memory_unprotect` (`protection_id`, `label`); health lists each live
protection under `host_memory.protections`.

### Host-exclusive timing windows

A short-lived host-bound exclusive GPU timing check can request host exclusivity (generation 26, capability
`host_exclusivity`, capped at 15 s) while it holds its GPU lease. While a host-exclusive window is active:

- the compile service starts no new compiles and grants no new host-memory claims;
- every running compile job's memory cell is frozen via `cgroup.freeze` (or stopped via `SIGSTOP` when unconfined),
  and its runtime contract clock shifts forward by the paused duration on release so no compile is penalized for the pause;
- every other granted host-memory claim's process tree (disjoint from the holder's own process lineage) is paused via
  `SIGSTOP` and resumed via `SIGCONT` on release.

The window ends automatically on `release`, owner exit, `max_secs` expiry, daemon drain, or handover (never persisted
across restarts). In Python:

```python
with gpu_queue.HostExclusivity(label="table-step", max_secs=15.0):
    ...  # <= 10 s host-bound DMA timing window
```

The operations are `host_exclusive_acquire` (`exclusivity_id`, `label`, optional `max_secs`) and
`host_exclusive_release` (`exclusivity_id`); health exposes the active holder and waiter count under `host_exclusivity`.

### Result sinks

`CompileGroup(..., result_sink=DIR)` names a directory the submitter owns.
When the group completes, the service writes its terminal results, the
status answer, atomically to `DIR/<group_id>.results.json` before any waiter
is answered and before the group can retire, so a campaign that resumes
after the retention still finds them. A sink that cannot be written (a
directory that does not exist) fails only that publication; the group's
status gives `result_sink_error`.

### Multiplexed host-memory waiting (`HostClaimWaiter`)

Generation 30 adds the `claim_handoff` capability and the persistent `host_memory_mux`
operation (protocol 1). `HostClaimWaiter(state_dir=...)` opens one `host_memory_mux`
connection to `compile-queue` and registers multiple concurrent claims with `handoff: true`,
so an orchestrator can queue many pending host-memory claims without keeping a waiting
process per claim.

The waiter exposes `register(memory_bytes=..., label=..., priority=0, purpose=None,
gpu_place_handle=None)`, `next_event(token=None, timeout=None)`, `transfer(claim_id, pid)`,
`cancel(claim_id)`, `close()`, `inherited_close()`, and `fd` for `select`/`poll` loops.
After `os.fork()`, a child calls `inherited_close()` to drop the inherited handle without
disturbing the parent connection.

When `compile-queue` grants a `handoff: true` claim, it sets `handoff_deadline` to
`HANDOFF_TTL_SECS = 15.0` seconds ahead and pushes a `granted` event on the stream. The
orchestrator transfers the claim to its spawned worker with `waiter.transfer(claim_id, pid)`,
which returns the JSON handover string for `HOST_MEMORY_CLAIM`, and the worker adopts the
claim with `HostMemoryClaim.inherited()`. Before transfer, the daemon refuses `track_worker`
and `settle` on the handoff claim. If the orchestrator does not transfer the claim before
`handoff_deadline` expires, or closes the `host_memory_mux` socket first, the daemon
withdraws the claim automatically. Passing a verified told GPU place handle in
`gpu_place_handle` with `purpose="gpu_place"` and `memory_bytes <= LARGE_REQUEST` (10 GB)
places the claim in the `Class::Gpu` fast-lane (`HostMemoryClaim(..., purpose=...,
gpu_place_handle=...)` accepts the same optional `purpose` and `gpu_place_handle`
keyword arguments for direct in-process acquisition).

### Multiplexed GPU place waiting and lead time (`PlaceWaiter`)

`gpu-switch` adds `"place_mux_protocol": 1` (`{"op":"place_mux"}`) and
`"place_lead_time_protocol": 1`.

`PlaceWaiter(socket=...)` opens one `place_mux` connection to `gpu-switch` and holds
multiple queued places over that single socket. It exposes `add(client_id, ...)`
(accepting optional `requeued=False` and `host_memory_bytes=None`),
`next_event(timeout=None)`, `transfer(client_id, pid)`, `cancel(client_id, reason=...)`,
`close()`, `inherited_close()`, and `fd`. Calling `transfer(client_id, pid)` transfers a
told place to a live descendant process and returns a `PlaceHandover` JSON string with
`fd = -1`. Because no session socket descriptor crosses `exec`, `Told::inherited` (and
`gpu_queue.inherited_place`) detects `fd = -1`, connects to `handover.socket`, and resumes
the transferred place using `handover.request.resume`. For direct in-process multi-wave
re-entry (such as releasing host RAM between waves and re-queuing as a place),
`gpu_queue.acquire_place(..., requeued=False, host_memory_bytes=None)` blocks until
`gpu-switch` tells the place to prepare and returns a `Place` exposing `.handle`,
`.job_id`, `.preparation_wait(reason, parked=False)`, `.lease(...)`, and `.leave(reason)`.

With `"place_lead_time_protocol": 1`, `gpu-switch` gates telling an untold normal place on
its predicted shadow wait time until GPU entry. On a GPU with known VRAM, shared jobs that fit
together pack into the same GPU wave (Wave 0 for immediate backfill alongside running shared
jobs, Wave 1 for the next full GPU combination, Wave 2 for the next combination after that, ...)
so every job in a fitting shared wave prepares together rather than being cut off by a single-job
count. Lookahead calibrates both GPU runtimes (median of recent completed `Done` runs in matching
workload buckets, with Lindy survival when an active run exceeds its historical median) and
preparation lead times (`max(preparation_lead_secs, 1.35 * p80(ready_at - told_at) + margin)`,
defaulting `preparation_lead_secs = 45.0` or honoring explicit `prepare_lead_secs` /
`--prepare-lead-secs`). Concurrency is bounded by `preparation_max_jobs` (default `16`,
automatically throttled down toward `preparation_places` when host `/proc/meminfo` `MemAvailable`
is tight), a ready-buffer cap, and a dual host-RAM budget (`host_memory_bytes` / `--host-memory`,
defaulting to `preparation_default_host_bytes = 2 GiB`): total counted queued RAM stays within
`preparation_max_host_bytes` (default `min(24 GiB, 30% MemTotal)`), and `MemAvailable` minus
preparing-only (not yet `Ready`) places preserves `preparation_host_reserve_bytes` (default
`min(16 GiB, 25% MemTotal)`), while always letting Wave 1's head job wake.
Preparing places count at their full declaration. For ready trees, status keeps
`host_memory_used_bytes` as summed RSS and reports the measured lookahead
charge separately in `ready_memory_bytes`. Multi-process trees use anonymous
PSS plus non-anonymous RSS, with a floor of the largest process RSS. Each
positive RSS delta since the sample is charged immediately. Copy-on-write
growth at constant RSS becomes visible at the next proportional sample
(target interval 5 s). Missing, stale (>10 s), or mismatched samples fall
back to RSS, or the declaration when RSS is unavailable. This estimate only
controls preparation wakeups. Host claims and the free-memory reserve remain
independent. When the GPU is free
(`running == 0`) and the head of the line is not yet ready (`preparing` or `queued`), `gpu-switch`
immediately grants the GPU to the next already-ready non-idle job in line order while the unready
jobs keep their head-of-line positions and take the GPU as soon as they are ready; while the GPU
is busy (`running > 0`), unparked unready places still enforce the EASY backfill horizon and
preparing shared VRAM reservations. If any told, unready,
unparked place continuously blocks runnable `Ready` jobs on a usable GPU for
`preparation_stall_secs` (default `60.0`; `0.0` disables), `gpu-switch` auto-parks its barrier
(`stalled = true`) without cancelling it, holds off waking new untold places while `Ready` jobs
drain, and restores its head-of-line position as soon as it sends `Ready` or clears its wait.
`gpu-run status` and `status --live` report total preparation time (pre-GPU `told_at -> ready_at`
plus post-grant VRAM init) in `PREP`, show host RAM usage (`RAM`) next to `VRAM` in the card bar,
the active task list (with per-job `CORES`), and the job table (`current/reservation` while active
or preparing), render non-zero exits directly in `STATE` as `exitNN` (removing the separate `EXIT`
column), show queued place states as `preparing`, `ready`, `parked`, `stalled`, or `queued` (direct
non-idle leases ready on arrival also show as `ready`), and show running leases in bounded VRAM
teardown (`Lease.begin_teardown(seconds)` / `Lease.retain_vram(seconds)`) as `teardown` while
preserving the job's original declared `mode` (`exclusive` or `shared`) in status and history.
Untold places retain their true estimated duration when computing later waves' shadow wait, and
non-Wave-0 telling stays monotonic in queue order so smaller or later jobs never leapfrog an
earlier untold or host-RAM-blocked place (except explicit per-job `--prepare-lead-secs` overrides
when not blocked by host RAM). A tearing-down
job lets head-of-line shared jobs join as VRAM drains, but authorizes `0 s` of EASY backfill (and
`0 s` predicted remaining time for preparation lookahead) so its cleanup safety deadline never lets
later shared jobs jump ahead of a waiting exclusive job.
### Shared GPU startup for exclusive leases

Finish host preparation before requesting the GPU. An exclusive lease can opt
into a shared first grant by declaring all three figures at registration.
The same keywords work on `Lease`, `acquire_place` and `PlaceWaiter.add`.
Transferred places keep the declaration. Call `place.lease(vram=0, ...)` as
usual. The authenticated lease owner controls the transitions.

```python
GiB = 1 << 30
with gpu_queue.Lease(mode="exclusive", vram=0, expected_runtime_secs=60,
                     startup_secs=6, startup_vram=2*GiB, exclusive_vram=16*GiB) as lease:
    upload_inputs()
    lease.reserve_startup_vram(3*GiB)  # total, including the original 2 GiB
    bind_workspace()
    lease.begin_exclusive()
    measure()
    lease.begin_teardown(30)
    release_allocations()
```

All sizes are positive bytes. Startup seconds estimate GPU work, starting at
grant, excluding blocked gates. The estimate never triggers promotion. A
starter may share with ordinary shared jobs or draining teardown allocations.
Only one starter can hold a grant. Cooperative shared work cannot overlap
startup in either direction. A later shared job must have a positive runtime
estimate and satisfy `remaining_startup <= shared_seconds / 2`. For example,
with 10 s remaining a 20 s job passes and a 19 s job waits. The job must also
fit beside the larger of the current startup reservation and exclusive peak,
accounting for existing reservations, measured usage and teardown memory.

Request a larger total before allocating it. Equal totals are idempotent.
A blocked request shows `waitVRAM`. Promotion shows `waitEXCL` until the
other jobs, including teardown, have departed and a fresh sample permits
exclusive access. Neither gate admits new neighbors. Both waits count as
contention and pause the GPU hold clock. Startup work itself counts toward
the grant and remains subject to GPU usage rules. Promotion is irreversible.
A lease can still fail, cancel or release while starting. Teardown never
returns to startup. The declared mode stays exclusive. Owner JSON reports
`gpu_phase`, `startup`, `vram` and a pending `requested_vram`. The client
requires `startup_protocol=1` for this opt-in feature.

### Shared GPU accounting

Outside GPU startup, shared jobs co-locate when VRAM and queue order allow it; when a co-resident process is actively
computing and taking most of the GPU utilization (`other_sm >= 50%` or card-wide `utilization >= 75%`),
intervals where a co-resident job shows no per-PID SM activity are recorded in
`JobTiming.contended_seconds` and excluded from `JobTiming.gpu_seconds` (used by `max_runtime_secs`,
`status`, and observed runtime profiling), `JobTiming.no_utilisation_seconds`, the compute watchdog
(`NoInitialCompute`, `LowComputeDuty`, `IdleCompute30`, `IdleCompute90`), and
`shared_idle_yield_secs`. `gpu-switch` advertises `timing_protocol: 1` on `LeaseJob`, includes the
final `JobTiming` snapshot in release reports (`Lease.timing`), and answers live authenticated
`Request::Timing` queries (`Lease.current_timing()`).

### The `gpu-queue-mux` binary

`gpu-queue-mux` (also listed in `gpu_queue.EXECUTABLES["gpu-queue-mux"]`) is a standalone
single-threaded `libc::poll` binary that links only `std`, `libc`, `serde`, `serde_json`,
and `sha2`. Steady-state RSS stays around 1 to 2 MiB. It provides four subcommands:

- `gpu-queue-mux serve [--state-dir PATH] [--gpu-socket PATH]`: reads one JSON command per
  line from `stdin` (`claim_register`, `claim_cancel`, `claim_transfer`, `place_add`,
  `place_cancel`, `place_transfer`, `group_wait`, `ping`), lazily opens `host_memory_mux`,
  `place_mux`, and per-group `group_wait` connections, and flushes one JSON event per line
  to `stdout`. Closing `stdin` exits 0 and closes the daemon connections, cancelling any
  un-transferred claims and places.
- `gpu-queue-mux wait-group --group-id G [--state-dir PATH] [--cancel-file PATH]
  [--outage-file PATH] [--result-env VAR] [-- ARGV...]`: connects to `compile-queue` and
  waits for group `G` while polling every 100 ms for `--cancel-file` and `SIGTERM`/`SIGINT`
  (exit 125). On transport failure or disconnect, it writes
  `{"source":"compile-queue","operation":"wait","reason":...}` to `--outage-file` if given
  and exits 75; on refusal it exits 1. When the group finishes, it sets `VAR` to the JSON
  result string if requested and runs `ARGV` in place via `exec` (exiting 127 if not found
  or 126 on another exec failure), or prints the result JSON to `stdout` when `ARGV` is
  empty.
- `gpu-queue-mux wait-http (--unix-sock PATH | --tcp HOST:PORT) (--get URL_PATH | --post URL_PATH
  [--body-file FILE]) [--cancel-file PATH] [--timeout-secs SECS] [--result-file FILE]
  [-- ARGV...]`: sends an HTTP/1.1 `GET` or `POST` request (`Connection: close`,
  `Host: localhost` or `HOST:PORT`, plus `Content-Type: application/json` and `Content-Length`
  for `POST`) over a Unix domain or TCP socket and polls every 100 ms for `--cancel-file`,
  `SIGTERM`/`SIGINT` (exit 125), and optional `--timeout-secs` (exit 75). It decodes
  `Content-Length`, `Transfer-Encoding: chunked`, and read-until-EOF responses, exits 75 on
  connection errors or HTTP 502/503/504, and exits 1 on other non-2xx responses. On 2xx, it
  atomically writes the response body to `--result-file` if given, then runs `ARGV` in place
  via `exec` or writes the body to `stdout`.
- `gpu-queue-mux wait-remote [--rpc-sock PATH] (--job-id ID | --exec-id ID | --submit-job-file FILE
  | --submit-exec-file FILE | --submit-jobs-file FILE | --submit-execs-file FILE)
  [--cancel-file PATH] [--timeout-secs SECS] [--result-file FILE] [-- ARGV...]`: connects to
  `cute-remote-broker`'s NDJSON push-RPC Unix socket (default `$CUTE_REMOTE_RPC_SOCKET`, else
  `$XDG_RUNTIME_DIR/cute-remote-compile-rpc.sock`), submits one or more compile jobs/execs (or
  subscribes to existing IDs), and sleeps in `libc::poll` until every ID reaches a terminal push
  event (`job_done`/`exec_done`). On `--cancel-file`, `SIGTERM`/`SIGINT` (exit 125), or
  `--timeout-secs` (exit 75), it sends `cancel_job`/`cancel_exec` for all still-pending IDs before
  exiting. Single-item modes emit the terminal result JSON object directly; batch modes
  (`--submit-jobs-file`, `--submit-execs-file`, or repeated `--job-id`/`--exec-id`) emit
  `{"jobs":{id:result,...},"order":[id,...],"missing":[...],"submit_errors":[...]}`. Writes
  atomically to `--result-file` if given, then `exec`s `ARGV` in place or prints JSON to `stdout`.

These are service generation 17. Memory admission as described above is
generation 19, which serves `gpu_place` claims as ordinary where generation 18 served
them first. Parties as described above are generation 20: a claim's or group's party is the
systemd unit of its registrant or submitter, read once and saved; `--handoff-capabilities` is
unchanged and a successor of a lower generation is refused. Generation 27 adds `host_memory`
protocol version to brief health so `host-claim` and `HostMemoryClaim` never fetch the full
queue/claim tables before waiting, and `host-claim` watches `--cancel-file` via Linux `inotify`
instead of polling every 200 ms. Generation 30 adds `compile_offload` (freeing unused local RAM and pinned
local CPU cores while a compile parks on remote offload) and optional `extra-nix-pythonpath` injection.
Generation 31 adds `compile-queue` capabilities
`claim_handoff`, `host_tasks`, and `remote_compile_slots` (`HostClaimWaiter`, verified
`gpu_place_handle` promotion to `Class::Gpu`, and `CompileJob` `execution_class`, `log_path`,
and `cancel_file`), `gpu-switch` protocols `place_lead_time_protocol: 1` and
`place_mux_protocol: 1` (`PlaceWaiter`, `PlaceHandover` with `fd = -1`, and lead-time gated
preparation), and the standalone `gpu-queue-mux` binary.

### Live resize of pending claims and compile jobs (generation 32, capability `live_resize`)

Operators can right-size overclaimed **pending** host-memory claims and **pending** jobs in
`groups/` without cancelling waiting tasks or losing queue order:

- **Host-memory claims** (`op: "host_memory_resize"`, Python `CompilerQueue.resize_host_claims(...)`,
  CLI `compile-queue resize-claims --bytes SIZE ...`): updates `resized_bytes` (so
  `effective_memory_bytes` changes immediately for admission and class classification) while keeping
  the original declared `memory_bytes`, `order`, `requested_at`, `owner`, `party`, and `priority`
  intact so existing waiting `host-claim` and `HostMemoryClaim` clients never fail on replayed
  acquisitions or `HOST_MEMORY_CLAIM` handover checks. Selectors: `claim_id`, `claim_ids`,
  `label_prefix`, `label_contains`, `party`, or `all=True`; options: `only_shrink`, `dry_run`,
  `include_items`. Already-granted claims are untouched (use `host_memory_settle` for those).
- **Pending jobs** (`op: "compile_resize"`, Python `CompilerQueue.resize_compile_jobs(...)`,
  CLI `compile-queue resize-jobs [--bytes SIZE] [--expected-bytes SIZE] ...`): updates
  `memory_bytes` and/or `expected_memory_bytes` on pending jobs in `groups/`, clears prior OOM
  `growth` when `memory_bytes` changes, preserves group submission order (`mtime` and FIFO queue),
  and atomically persists modified group descriptors. Selectors: `group_id`, `group_prefix`,
  `job_id`, `job_ids`, `job_prefix`, `party`, `execution_class`, or `all=True`; options:
  `only_shrink`, `dry_run`, `include_items`. Running and terminal jobs are untouched.
- Both operations trigger an immediate admission tick on the daemon when any pending item changes
  (and `dry_run` is false).
