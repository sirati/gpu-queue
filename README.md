# gpu-arbiter

One GPU, one line. The line is shared by:

- the host user's and the container user's jobs (`gpu-run`),
- processes that request a native Rust or PyO3 `gpu_queue.Lease`,
- NInfer, which runs in a container of its own behind a holding proxy and
  serves the host and the nointernet container.

gpu-switch owns GPU admission and enforcement. Python imports the Rust PyO3
extension directly. There is no fallback Python queue. The Rust compiler daemon
executes compiler commands independently of GPU admission. See
[the compiler and GPU API guide](docs/COMPILER_API.md) for using both queues.

- `gpu-switch --config FILE [--check]`: host daemon. It owns the line, the
  GPU owner state and the policing.
- `gpu-arbiter --config FILE [--check]`: in NInfer's container. It runs NInfer on
  gpu-switch's orders, plus the proxy.
- `gpu-run`: the CLI on both sides, and the detached job runner.
  `gpu-run mcp` and `gpu-run hook` serve Claude Code in the container (below).
- `ninfer-relay --listen 127.0.0.1:PORT --socket PATH [--hold-secs N]`: a
  loopback port in front of one of the proxy's unix sockets, for clients
  that speak only TCP. While the socket is away (the container restarting)
  each connection is held, its request read ahead, and handed over when the
  socket answers; default hold 3600 s.
- `ninfer-mock`: an ninfer-serve test double. It is also fake GPU jobs and a
  lease client; `examples/nvml_mock.rs` is the fake card's NVML library.

Nothing is configured at build time.

## gpu-switch config (JSON, unknown fields rejected)

| field | default | meaning |
|---|---|---|
| `listen` | required | `[{name, path?}]`. `name` is `host`, `container` or `arbiter` (the arbiter's link, nothing else). Uses the `LISTEN_FDNAMES` fd of that name, otherwise binds `path` (mode 0660). |
| `nvml` | null | the NVIDIA driver's NVML library (`libnvidia-ml.so.1`), read in the daemon. Null disables card checks, room accounting, policing and the NInfer-off-card wait. A configured library that cannot open is a lost card (see "A lost card"); the card must answer its memory, its process lists, per-process utilisation and its UUID, or no grant is admitted. |
| `linger_secs` | 60 | how long the line stays empty before NInfer queues again |
| `gpu_poll_interval_secs` | 0.1 | card and process-tree poll while jobs are active/queued, NInfer transitions, or a live viewer/card watcher is connected |
| `gpu_idle_poll_interval_secs` | 1.0 | card poll while the line is quiet, NInfer is steady, and no live viewer or card watcher is connected |
| `gpu_reopen_interval_secs` | 10 | while the card is lost: re-open NVML at most this often, counted from the last failure's return |
| `gpu_read_deadline_secs` | 2 | a card read outstanding longer than this closes admission until it returns; it never makes the card lost |
| `job_kill_grace_secs` | 10 | `cancel`: SIGTERM, then SIGKILL after this |
| `profiles` | `[]` | profile names the arbiter knows |
| `profile` | null | default profile |
| `host_context_mib` | null | default `--host-context-mib` |
| `drain_timeout_secs` | null | sent to the arbiter with `stop`. Null drains forever. |
| `restart_backoff_initial_secs` | 2 | NInfer retry after a failure, doubled each time |
| `restart_backoff_max_secs` | 60 | backoff cap |
| `startup_idle_secs` | 1 | zero-VRAM grant limit |
| `idle_secs` | 90 | idle rule after sustained compute |
| `sigint_to_sigterm_secs` | 60 | `kill`: SIGINT, then SIGTERM after this |
| `sigterm_to_sigkill_secs` | 10 | every escalation: SIGTERM, then SIGKILL after this |
| `coop_min_hold_secs` | 180 | a cooperative job yields only after this |
| `coop_max_turn_secs` | 3600 | the longest turn a cooperative job may name (`--turn-secs`, `turn_secs=`); a longer one is granted this, with a warning |
| `history_interval_secs` | 10 | how often finished jobs move to the history on disk, at most ("The history") |
| `finished_kept` | 200 | finished jobs memory keeps per side, those that finished last |

## A lost card

gpu-switch knows the card as unconfigured, unread, readable or lost (`src/switch/card.rs`), and every grant asks
it at its decision. NVML errors are classified from nvml-wrapper's enum (`src/gpu.rs`): a lost class (the device
off the bus or needing a reset, no GPU found, no driver, a library mismatch, an interrupt or power fault, a library
or symbol that cannot load, an enumeration of no device, any failed initialization) and an unanswered class (every
other error). An unanswered read, a failed read not yet applied, or a read outstanding past
`gpu_read_deadline_secs` admits nothing and marks nothing.

While lost:
- nothing is granted and NInfer is not started; every waiting entry's reason names the loss with its time and
  cause, and the status summary begins `GPU LOST, found at …`, with `device_lost` in `status --json`;
- every grant open at the loss is marked with its run (`device_lost` in the job, a `gpu-queue: THE GPU WAS FOUND
  LOST …` notice to its holder, also in a lease's final report); the journal (`failures.jsonl`) gets one
  `card_lost` record and one `device_lost` record per marked run;
- the lost NVML handle is closed once the loss is published, and NVML is re-opened every
  `gpu_reopen_interval_secs`. The card is read again only when a new handle samples the same device UUIDs this
  process adopted at its first read (`card_read_again` in the journal); another card is lost until gpu-switch
  restarts;
- a departed grant's teardown on a lost card concludes without a kill.

A loss survives a restart of gpu-switch on the same boot; a new boot starts unread. During a loss, reboot rather
than restart gpu-switch alone. Before reloading the driver, check that gpu-switch holds no `/dev/nvidia*` file
(`sudo fuser -v /dev/nvidia*`) or that its stderr shows `NVML handle <g> closed`, and stop gpu-switch otherwise.

A Python lease reads its grant's loss as `Lease.device_lost`, a JSON text: `{"state":"none"}`
(`gpu_queue.DEVICE_LOSS_NONE`), `{"state":"unreported"}` against a gpu-switch that cannot report losses, or
`{"state":"lost","run":…,"loss":{…}}`.

## Grant telemetry

Every poll of the card also adds its figures to each open grant (`src/switch/telemetry.rs`): a grant is open while
it runs and until its final report. Each job carries them as `telemetry` in `status --json`, as one line in
`gpu-run status ID` and `gpu-run wait --report`, and a lease receives them in its final report at release, read in
Python as `Lease.telemetry` (a dict, or None before the release or from a gpu-switch that sends none).

Only the time a job uses the card counts. A sample shows use when the card computes (or does not say) and the job's
own processes do, or no other process does: a use the driver attributes to no process counts as the job's, the best
a shared card allows. Each grant's figures start with its first sample that shows use; samples that
show none count only once use resumes within a second of the last that did. A longer idle stretch, and the idle at
the end of a grant, leave every figure below, energy and throttling included.

- `seconds`, `samples`: the span the weighted intervals cover, and the samples counted;
- `power_watts`, `power_limit_watts`, `gpu_utilization`, `memory_utilization` (percent of the driver's sample period
  in which a kernel ran, and in which device memory was read or written), `temperature_celsius`, `sm_clock_mhz`:
  the first card's figures, each `{mean, p90, peak}`;
- `process_sm_utilization`, `process_memory_utilization`, `vram_mib`: the job's own processes on the card, summed;
- `energy` `{joules, seconds}`: the card's energy counter over the counted intervals;
- `throttle_seconds`: seconds each NVML clock-limiting reason was active (`sw_power_cap`, `hw_slowdown`,
  `gpu_idle`, …), and `throttle_cause_seconds`: seconds in which a reason of each cause was: `power` (the cap, an
  external power brake), `heat`, `hardware` (NVML's hardware slowdown, which too much heat or power engages),
  `idle` and `setting` (clock settings, sync boost);
- `shared_seconds`: seconds in which a process other than the job's computed; the card-wide figures are the job's
  own only while it is 0.

A mean and a 90th percentile weight each sample by the interval before it, since NVML's power and utilisation
readings average the period before the read; an interval longer than three polls (a stalled or restarted gpu-switch)
counts in neither, and a peak counts every sample. A percentile is exact to 1 W, 1 %, 1 °C, 1 MHz and 16 MiB. A figure the card does not support is absent. The figures of a job run more than
once accumulate over its runs, as its `timing` does. A finished job keeps only its figures, not the time spent at each
value, and the history on disk keeps them ("The history").

`gpu-run status` and `status --live` show each job's telemetry in its own row of the job table: before the name,
its own processes' SM share and the card's power, each as mean/p90 over its grants; after it, its processes'
memory-controller share as mean/p90, the share of its grants in which power, heat or a hardware slowdown held the
clocks down, and the seconds another process computed. A queued job shows none yet; a finished one keeps its own.

When gpu-switch itself stops while it settles a departed grant, a teardown read that certifies nothing (unanswered,
superseded, panicked or cancelled by the shutdown) ends the settlement as `failed`, "teardown unverified:
gpu-switch was stopping", without a signal. Observed outcomes keep their verdicts.

## gpu-arbiter config

| field | default | meaning |
|---|---|---|
| `proxy.listen` | null | a TCP address serving the whole API (tests, manual runs) |
| `proxy.listeners` | `[]` | unix sockets: `[{name, path?, mode?, messages_only?}]`. The `LISTEN_FDNAMES` fd of `name`, otherwise `path`, bound with `mode` (octal string, default 0660). `messages_only`: `POST /v1/messages`, `POST /v1/messages/count_tokens` and `GET /v1/models`; anything else is 404. One of `listen` and `listeners` is required. |
| `proxy.keepalive_interval_secs` | 5 | `: keep-alive` period for held streams |
| `ninfer.executable`, `.model`, `.port` | required | the model is the first argument; the arbiter adds `--host 127.0.0.1 --port N` |
| `ninfer.args` | `[]` | common args |
| `ninfer.profiles` | `{}` | name -> extra args. `start` names the profile. Profile args come last, and ninfer-serve keeps the last value of a repeated flag. |
| `ninfer.health_poll_interval_secs` | 1 | |
| `ninfer.startup_timeout_secs` | 1800 | |
| `ninfer.stop_timeout_secs` | 120 | SIGKILL after this |
| `switch_socket` | required | gpu-switch's arbiter socket |
| `reconnect_initial_secs` | 1 | link reconnect backoff |
| `reconnect_max_secs` | 30 | link reconnect backoff cap |

The arbiter starts NInfer only on `start` and reports `serving` after
`/health` answers 200. On `stop` it drains (honouring the drain timeout),
sends SIGTERM, waits, and reports `stopped`. If the link drops, it stops
NInfer at once, aborting in-flight requests, then reconnects. The proxy
holds requests whenever NInfer is not serving.

## The line

Every job is an entry: a gpu-run job or a lease client, plus NInfer when
it waits for the GPU. They are ordered by arrival.

Admission scans the waiting line in priority order:

- An exclusive job needs no job on the card and no foreign busy compute.
  Compute processes outside every job's process tree and outside NInfer's
  count as foreign; idle graphics/compute clients are tolerated.
- A shared head needs no exclusive job on the card, and room (below).
  Several shared jobs may be admitted in one pass.
- A shared job may pass blocked shared or exclusive waiters if its VRAM fits
  and its estimated duration fits in the longest remaining declared runtime of
  the currently running jobs. Estimates are per admission; elapsed grant time
  is deducted. Unknown or expired estimates do not authorise a queue jump.
- While unmanaged foreign GPU compute processes are on the card, exclusive
  entries (and queued NInfer without an explicit `switch-ninfer`) cannot run,
  so normal shared jobs that fit in the remaining free VRAM always skip past
  foreign-blocked waiters (and foreign-blocked exclusive places do not block
  shared places from preparing) regardless of runtime estimate, even if
  exclusive jobs wait longer. Shared admission checks remaining free VRAM
  beside foreign processes even when zero managed jobs are running;
  `--idle-only` jobs still wait for the GPU to be completely empty.
- Running exclusives and NInfer still prevent shared admission. A queued
  NInfer switch retains its explicit barrier.
- Decisions use a card sample taken after the last time anything left the
  GPU, so a fast successor is never admitted on a stale view.

**Room.** Every running job occupies max(declared, actual), with actual
summed over its process tree:

```
available = capacity − Σ_jobs max(declared_i, actual_i)
                     − max(0, used_total − Σ_jobs actual_i)
```

The last term is card usage outside every job (stray processes). A shared
head enters when `available ≥ request`, or when the card is otherwise
empty. Samples are polled, so actual usage lags by up to
`gpu_poll_interval_secs`; a just-admitted job counts at its declaration.

**Priority** (`--priority p`, −128..127, default 0). From the back of the
line, a new entry passes waiting entries of lower priority q, at most
p − q of each level, never one of equal or higher priority. This includes
negative q: priority 0 passes a −1 job once. A fresh entry never passes a
re-queued entry or a forced NInfer.

Change your queued job with `gpu-run priority ID|HANDLE N|maxN`, for example
`gpu-run priority s305 2` or `gpu-run priority 305 max1`. The existing priority and
share rules determine the position using the original arrival order of the
waiting turns. Setting the same value is a no-op.
The ID, submission time, preparation and session survive. Running and finished
jobs cannot be reprioritized. Idle-only jobs cannot use the max tier.

**Shares** (`--share S`, or `share` in a lease request: 1–128 bytes of
letters, digits, `.`, `_`, `-`). Entries of one priority take turns by share:
walking from the back, a new entry also passes a fresh job entry of equal
priority and another share that has more entries of its share ahead of it
than the new entry's share has waiting. So `A A A A`, then `B`, gives
`A B A A A`. Work naming no share joins its user's pool (`uid-<uid>`, or
`container`), which keeps first-come order inside and takes turns as one
share. A token issued before shares still proves its place. A new entry's
key lies in the middle of the gap it enters, so later entries can still sort
between it and its neighbours.

**Places** (`prepares: true` in a lease request, `gpu-run place`). A place
is an entry that prepares only once gpu-switch tells it (`{"prepare": true}`),
and cannot be admitted until it sends `ready` with the final figures of its
run (`vram`, `expected_runtime_secs`, `max_runtime_secs`,
`shutdown_grace_secs`); its mode, category, priority, label, watchdog and
share stay as placed. Unparked exclusive places hold their barrier while
untold or preparing: ready jobs behind them cannot jump onto an empty GPU,
and shared jobs behind them only EASY-backfill within the currently running
shared workload's remaining horizon (capped by cooperative turn/budget
deadlines). Parked places and unparked shared places do not block ready
shared jobs from using spare capacity. On a GPU with known VRAM, shared jobs
that fit together pack into the same GPU wave (Wave 0 for immediate backfill
alongside running shared jobs, Wave 1 for the next full GPU combination, Wave 2
for the next combination after that, ...) and prepare together up to
`preparation_max_jobs` (default 16, throttled toward `preparation_places` under
host `/proc/meminfo` memory pressure and paused once a multi-wave ready buffer
is full), gated by calibrated shadow-time lookahead (observed GPU runtimes and
observed pre-GPU preparation times, falling back to `preparation_lead_secs`
default 45 s or honoring explicit `prepare_lead_secs`). On a cardless host, a
place is told while fewer than `preparation_places` (N, default 4) counted
entries stand ahead of it, or fewer than `preparation_places_per_share` (K,
default 0, at most N) counted entries of its own share do. Counted are waiting entries that arrived ready
and told places that are not parked. A told place reports why its
preparation waits with `preparation_wait {reason, parked}`; it parks only
while its front-end waits for a large host claim, holding nothing else, and
parked places count for nothing. Telling is never taken back, and the
journal records every telling with the counted entries ahead, those of the
place's share, N and K. Before its `ready` a told place hears only replays,
signals and shutdown requests. Lease replies carry `preparation_protocol: 1`
and, for a place, `preparation: {told, ready, parked}`; a told, unready place
that reattaches hears `prepare` again, and a place gpu-switch lost is
registered again untold at its token's place with `reregistered: true`.
Status shows each own job's `share`, its current `reason`, the `blocker`
(`ninfer`, `exclusive_running`, `exclusive_ahead`, `vram_room`,
`preparing_ahead`, with the shares of the jobs that block) and a place's
`preparation`.

**Re-queue.** A cooperative job that yields (exit 76) takes a new turn
under the usual priority and share rules. Older waiters with the same
priority and share go first. The same applies to cooperative leases and
places even when the client sets `requeued=true` for checkpoint recovery.
Only non-cooperative recovery requests receive behind-head placement.
Reattaching to a retained session preserves its existing position.

**Idle-only scheduling** (`--idle-only [--idle-dwell-secs D]` on `gpu-run submit`
and `gpu-run place`, `idle_only=True, idle_dwell_secs=...` on `gpu_queue.Lease`,
`idle_only_dwell_secs` daemon config default 10.0 s). Idle-only entries live in
a separate tier (`class = 2`) strictly behind all normal work (`class = 0, 1`)
and NInfer, never age past normal jobs, never cause cooperative jobs to yield,
and never block NInfer linger. They do not enter the normal `preparation_places`
lookahead window: at most one idle-only place is told at a time, and only after
the GPU has stayed continuously empty (no normal queued/running/stopping jobs,
no running/stopping idle-only jobs, `serve_wanted` off and NInfer idle, no
foreign GPU compute processes) for `idle_dwell_secs`. If any normal work,
NInfer serving, foreign GPU process, or card loss arrives while an idle-only
place is preparing (or ready before admission), `gpu-switch` immediately sends
`{"revoked": "..."}` and cancels the place so the client aborts CPU preparation
and releases host RAM (`PlaceLost` in Python, exit `74` in `gpu-run place` and
`host-claim`); Python holders can poll `place.revoked()` or wait on `place.fd`
with `select` during CPU preparation, and pass `yields="boundary"` to
`place.lease(...)`. Older daemons that do not echo `idle_only: true` are
refused (`AuthorityUnavailable` / exit `75`) rather than running idle-only work
at normal priority. Once admitted, an idle-only job runs under standard
runtime/grace/yield rules, and a cooperative yield re-queues back into the
idle-only tier (`class = 2`).

## Owner states

`serve_wanted` starts off at every daemon start. `gpu-run serve status`
prints one state word:

| word | meaning |
|---|---|
| OFF | serving off; the line runs |
| WAITING_GPU | NInfer waits in the line |
| SWITCHING_TO_NINFER | `switch-ninfer`: resident jobs finish, then NInfer starts |
| STARTING | NInfer admitted and loading |
| SERVING | NInfer holds the GPU; every job waits for `switch-gpu` |
| DRAINING / STOPPING | NInfer handing the GPU back |
| RUNNING_JOBS | the line owns the GPU |
| LINGERING | line empty; NInfer queues after `linger_secs` |
| FAILED | NInfer failed. The GPU is released; it retries with backoff while serve is on. |
| WAITING_ARBITER | serve on, no arbiter connected |

- **`switch-gpu`:** when NInfer is starting or serving and a job waits,
  stop NInfer and wait until the card (NVML) no longer lists its pid;
  the line then runs. With nothing queued it is refused. With serve off it
  is a no-op and says so.
- **Empty line:** once no job has been queued or running for
  `linger_secs`, NInfer queues like any entry. `serve on` with an already
  empty line skips the linger.
- **`switch-ninfer`** (either side): implies serve on. NInfer's entry goes
  to the front. Resident jobs finish, then NInfer starts. Every waiting job
  keeps its place and runs after the next `switch-gpu`. **Guarantee:**
  nothing waiting starts before NInfer.
- **`set-profile` / `set-host-cache`:** in memory, for the next `start`.
  `--apply-now` restarts a serving NInfer without letting the line in.

## Lease clients

On either socket, a process sends one line:

```
{"op":"lease","mode":"exclusive"|"shared","vram":<bytes, shared only, >0>,"label":"<text>","priority":<-128..127, default 0>}
```

Every line the daemon sends on this connection carries
`"lease_protocol": 2`. A client that misses it on the first reply is
talking to a gpu-switch without leases.

1. `{"ok":true,"job":{"id":..,"handle":..},"lease_protocol":2}` or
   `{"ok":false,"error":..,"lease_protocol":2}`.
2. While it waits: `{"waiting":"<reason>","lease_protocol":2}` whenever the
   reason changes, e.g. `NInfer holds the GPU; NOT running until 'gpu-run
   switch-gpu'`, `position 3 in line`, or `waiting for 4001 MiB of VRAM
   beside 1 job(s): 4000 MiB available`.
3. `{"granted":true,"lease_protocol":2}`.
4. After the grant: `{"signal":"INT"|"TERM"|"KILL","lease_protocol":2}` for
   idle policing and the other side's kill. The client delivers it to
   itself.

EOF or `{"op":"release"}` requests release. A live allocation keeps its grant
until verified teardown, with enforcement of retained processes. A queued client
that is cancelled or killed sees EOF. Cooperative clients additionally negotiate
`shutdown_protocol: 1` and receive typed shutdown notices.

A lease client is a job like any other: same line, room, NInfer rules,
policing and cross-side view. Its process tree is the peer's: the
SO_PEERCRED pid, which the kernel reports in gpu-switch's (host) pid
namespace, plus its descendants. That tree is used for room accounting,
idle policing and the foreign-compute check. The label is shown to its
own side only.

## The history

Every finished job is written once to the history beside the state (`src/switch/history.rs`):
`<state>/history/<side>/<YYYY-MM-DD>.jsonl`, one line `{"side": ..., "job": ...}` per job in the file of the day
it finished, its `job` exactly as `gpu-run status ID --json` shows it: its outcome, times, timing and telemetry
figures, never the samples behind them. A pass writes every job that finished since the last, at most every
`history_interval_secs` (10 s), with one write and one sync per file; memory then keeps per side only the
`finished_kept` (200) that finished last, and only jobs already written leave it, so a write that fails keeps them
for the next pass. A restart writes nothing twice: the state records which jobs are written.

`gpu-run status ID` and `gpu-run wait ID` find a job memory no longer holds in the history; `gpu-run history
[--limit N] [--json]` lists the viewer's own finished jobs from it, the last finished first (50 unless N), as the
job table or one JSON job per line. A viewer reads its own side's history only.

## Jobs

```
gpu-run submit (--exclusive | --shared --vram SIZE) [--category C] [--cooperative [--turn-secs T]] [--priority N] [--timeout SECS] [--] CMD...
gpu-run status [ID] [--json] [--command] [--live]   gpu-run wait ID [--report]   gpu-run logs ID [-f]
gpu-run history [--limit N] [--json]
gpu-run cancel ID                gpu-run kill HANDLE    gpu-run switch-gpu
gpu-run switch-ninfer            gpu-run completions bash
gpu-run set-host-cache MIB [--apply-now]                gpu-run set-profile NAME [--apply-now]
gpu-run serve on|off|status
```

`gpu-run status` prints the summary, the serving line (with profile and host
cache while serving), the card as gpu-switch read it at its last poll (name,
power draw and cap, temperature, utilisation, used and total VRAM, one row under
its header with each figure as wide as its largest value) with one row per GPU process,
compute or graphics, of your running jobs (the PID as the asking process's pid
namespace numbers it, VRAM, the job's GPU seconds against its requested ones,
the job's name last; the daemon attributes the processes by each job's process
tree at each card sample) and one `other` row for every other process, then
one table of every job: your last ten finished and every
unfinished one, the other side's and NInfer's place in the line; finished
first, then running, then waiting in line order. Columns size to their
contents; a cell the daemon gives no data for stays empty, and a control
character in a name shows as `?`. `status --live` shows the panel and the table
refreshing ten times a second, with the summary and the serving line only while
serving; ratatui paints it, writing only the cells that changed. Each job stays
one row and the arrow keys, PgUp/PgDn and Home/End scroll; q, Esc, Ctrl-C,
SIGTERM, SIGHUP and SIGINT quit and restore the terminal. It takes no ID and no
`--json`. The card comes with the daemon's status; the live view shows the
daemon as unreachable when its status takes longer than 5 s.

- Socket: `--socket PATH` or `$GPU_SWITCH_SOCKET`.
- SIZE parses as Python's does: `12G`, `1536M`, `2.5GiB`, or plain bytes.
- `--timeout SECS`: a wall-clock limit on the job's running time, counted by
  the runner (across the runs of a cooperative job). At the limit the job's
  process group gets SIGTERM, 10 s later SIGKILL; both are noted in its log.

The runner is the CLI re-executed in a new session (setsid), with the
caller's exact environment, cwd and umask. It writes the log as the
submitter, to `${XDG_STATE_HOME:-$HOME/.local/state}/gpu-run/<id>.log`.
It also delivers every signal: the daemon cannot signal other users.

The job's environment gets these additions:

- `GPU_SWITCH_GRANTED=<id>`. A lease client inside the job must not ask
  for a grant of its own: it would wait behind this very job, a deadlock.
  `tools/_gpu_switch.py` and `ninfer-mock lease-client` skip it.
- `ML_GPU_LOCK=<XDG_RUNTIME_DIR or state dir>/gpu-run/<id>/ml-gpu.lock`.
  This is a private lock, removed after the job. Python inside the job is
  alone on it and passes at once. On the caller's lock it could wait for a
  process that holds that lock while itself waiting in gpu-switch behind
  this job: a deadlock. ml-project's client asks gpu-switch only for
  leases on the default lock, so the private lock alone already keeps it
  away.
- `ML_GPU_LEASE_MODE`, `ML_GPU_VRAM`: the submit's mode and declaration.
- `--cooperative` (both `--shared` and `--exclusive`): `ML_GPU_YIELD`, a path
  that is created when the job should checkpoint and exit 76.

The yield is requested when the job has held the GPU for
`coop_min_hold_secs`, an eligible waiter stands in line (an exclusive entry or
NInfer for a shared holder; any normal queued job or NInfer for an exclusive
holder), and every running job is cooperative; or when its turn/budget expires.
Exit 76 starts another queue turn with ordinary placement.

**A job's own turn.** A cooperative job (shared or exclusive) may name its turn
when it starts: `--turn-secs T` (`gpu-run submit` and `place`), `turn_secs=T`
(Python `Lease`). It is then asked to yield to a waiting entry only after T
seconds, in place of both `coop_min_hold_secs` and `shared_turn_secs`, and its
weighted budget is at least T plus its shutdown grace, so the budget never ends
the turn early. gpu-switch grants at most `coop_max_turn_secs` (a longer turn is
capped, with a warning) and echoes the granted turn in the grant and in status
(`turn_secs`). A client that names a turn refuses a gpu-switch that echoes
none: an older one ignores the request.

A wrapper may set `GPU_SWITCH_SOCKET`, which the job then also sees; use
`--set-default`, not `--prefix PATH`.

If a runner's connection drops, its job fails. The job's processes may
outlive it; exclusive admission then sees them as foreign compute.

## Claude Code in the container: `gpu-run mcp` and `gpu-run hook`

The agent's model is NInfer. While queued jobs run NInfer is down, and while
NInfer serves the jobs wait behind it, so anything that waits for the GPU
from inside a tool call waits for the agent's own next request: a deadlock.

`gpu-run mcp [--max-timeout-secs N]` is an MCP server on stdio (JSON-RPC, one
message per line; the socket as for the CLI). None of its tools waits for the
GPU; only `gpu_run_queue` waits, for jobs that run while the agent cannot read
anyway:

| tool | does |
|---|---|
| `gpu_submit` | `submit`: `command` (argv array), `mode`, `vram`, `category`, `priority`, `cwd`, and a required `timeout_secs` (at most N, default 86400; the runner enforces it). Returns the id, whether the job waits behind NInfer, and the monitor to start: `gpu-run wait ID --report` as a background Bash task, which ends with the job and prints how it went. That wakes every agent whose job ran, not only the one that switched. |
| `gpu_status` | the line, the serving state and the agent's jobs; with `id`, one job |
| `gpu_logs` | the last lines (`tail`, default 100, at most 2000) of a job's log; never follows |
| `gpu_cancel` | `cancel` |
| `gpu_run_queue` | `switch-gpu` for the jobs this session (this server process) queued. Returns once they have ended, with how each went (state, exit, run time, the end of the log of any that failed), or early when NInfer takes the GPU back with some still queued. With none of the session's jobs waiting it does not switch: another agent probably ran the queue already, and it says how the session's jobs went. `force: true` switches anyway. |

Not offered, because each can leave the agent without its model: `wait`,
`logs -f`, `switch-ninfer`, `serve on|off`, `set-profile`, `set-host-cache`
(`--apply-now` restarts the model under it) and `kill`.

`gpu-run hook` is a Claude Code PreToolUse hook for Bash. It reads the hook
JSON on stdin and, when the command line runs `gpu-run` (shell-aware: quotes,
`$(...)`, separators, `env`, `sudo`, `timeout`, `sh -c`, `nix run`, ...) and
`run_in_background` is not true, answers with a deny whose reason is `Please
use the MCP tool, otherwise you can deadlock yourself.` A background Bash
task may run `gpu-run wait`. It reads the command text only, so a script that
runs `gpu-run` itself gets past it: a guardrail, not a boundary.

llm.nix registers both: `/etc/claude-code/managed-mcp.json` (Claude Code then
ignores MCP servers the user adds) and a `hooks.PreToolUse` entry in
`managed-settings.json`. `cargo test --test mcp` drives the real server and
hook against the real daemons.

## GPU usage contract (gpu-run jobs and lease clients)

Compute means SM utilisation of the job's process tree, read through NVML
each poll: a process computes while its utilisation sample, which the driver
renews every 100 to 300 ms while the process uses the GPU, is under a second
old and shows SM use. Every grant, lease clients and shared jobs
beside other holders included, keeps one contract:

- **Startup rule:** allocate VRAM within `startup_idle_secs` (default 1
  second) of the grant. Queue time is excluded.
- **Compute rules:** compute within three seconds, keep the GPU busy at least
  half of the time, and never idle longer than 30 seconds, or `idle_secs`
  (default 90) once the grant has computed continuously for more than 90
  seconds; see "Native watchdog outcomes" below.

A grant that breaks a rule is not stopped. The rule is recorded once per
grant, journalled as `contract_violation`, listed under `violations` in status,
and sent to the holder: a lease client prints `GPU USAGE CONTRACT VIOLATED`
on stderr and lists it in `Lease.violations` (the answer to its release
repeats every rule its grant broke, and a reattached client hears them again);
a gpu-run runner writes it into the job log, and `gpu-run wait` and
`gpu-run status [ID]` print it. The run's result stands; the holder must move
its host work out of the grant. What a daemon that still enforced the rules
decided before an upgrade (a shutdown and its escalation, an acknowledged
VRAM retention) stands across it, as it would have without the upgrade: its
holder may already act on it.

- **`kill HANDLE`** (host side only, container jobs): SIGINT, SIGTERM,
  SIGKILL.

## Privacy

- Your own jobs: everything.
- Another side's jobs: handle (`n3`, `s2`), state, position, mode, VRAM,
  cooperative, priority.
- Never across sides: ids, commands, labels, cwd, env, categories, log
  paths, pids, timing, error and kill texts.
- NInfer's error text goes to the container side only.
- `serve on|off|status` prints phase words and profiles only.
- A host uid is its own side, so another host user is "other" too.

## Control protocol

One JSON object per line.

Requests (`op`): `status`, `watch_status`, `card_snapshot`, `watch_card`, `serve_status`, `serve {on}`, `switch_gpu`,
`switch_ninfer`, `cancel {id}`, `wait {id}`, `kill {handle}`,
`set_host_cache {mib, apply_now}`, `set_profile {profile, apply_now}`,
`submit {cmd, cwd, spec, log_dir}`, `lease {mode, vram, label, priority}`
(above). `arbiter_attach` is taken on the `arbiter` socket only, which takes
nothing else.

`gpu-run status --live` opens one persistent `watch_status` stream on `gpu-switch` (falling back to
persistent-socket `status` on older daemons). Multiple live viewers and `watch_card` subscribers share
`gpu-switch`'s single poller without adding NVML queries; while any subscriber is connected, `gpu-switch`
polls at `gpu_poll_interval_secs` and returns to `gpu_idle_poll_interval_secs` once all disconnect and the
line is quiet.

Python callers that do not need direct driver-call timing can read `gpu-switch`'s cached NVML data without
loading NVML or adding driver queries:

```python
sample = gpu_queue.card_snapshot()  # latest cached CardSample
with gpu_queue.CardWatcher() as watcher:
    for sample in watcher:
        ...  # pushed on each gpu-switch poll at the active cadence
```

Reply: `{ok, error?, message?, status?, job?, serve?, card_snapshot?}`.

After `submit` (runner session):

- daemon → runner `event`: `go`, `cancel`, `signal {sig: INT|TERM|KILL}`,
  `yield`, `done`
- runner → daemon `op`: `started {pid}`, `spawn_failed {error}`,
  `failed {reason}` (before the teardown its run-time limit starts),
  `finished {exit_code, signal}`

After `arbiter_attach`:

- daemon → arbiter `cmd`: `start {profile, host_context_mib}`,
  `stop {drain_timeout_secs}`
- arbiter → daemon `event`: `starting {pid}`, `serving {pid}`, `draining`,
  `stopped {pid}`, `failed {error}`

Runner and arbiter pids are in the sender's namespace. The daemon maps
them through NSpid: the child of the peer whose innermost pid matches.

## ninfer-mock

The fake card: `$NINFER_MOCK_GPU_DIR/<pid>` holds `mem=<MiB> sm=<pct>
type=<C|G|C+G>`; `total` holds the card size in MiB.

- `gpu-hold [--ms N] [--mem MiB] [--sm PCT] [--sm-ms N] [--type T]
  [--ignore-int] [--ignore-term] [--busy-on-int] [--exit-on-yield]`: a GPU
  job.
- `lease-client (--exclusive | --shared --vram BYTES) [--label L]
  [--priority N] [--hold-ms N] [--mem MiB] [--sm PCT] [--ignore-int]`: a
  lease client over `$GPU_SWITCH_SOCKET`. It prints every daemon line and
  shows itself on the fake card once granted.
- A serving mock registers itself (`--gpu-mem`).

## Tests

`cargo test`: unit tests, `tests/proxy.rs`, `tests/queue.rs`,
`tests/lease.rs`, `tests/mcp.rs`. `GA_TEST_LOG=1` with `--nocapture` prints the daemons'
logs.

`tests/interop.rs` drives ml-project's real client, `_gpu_switch.acquire()`,
through `tests/interop/switch_client.py`, against the real daemon:

```
git -C ml-project archive gpu-lease-room-fix tools | tar -x -C $T
GA_ML_TOOLS=$T GA_PYTHON=python3 cargo test --test interop
```

It takes no Python lock: `acquire()` only compares its lock argument with
the default path. Without these variables the tests pass as skipped.

## Native queue modes

This repository starts from `sirati-nixos/nointernet/gpu-arbiter`, preserving the
existing joint queue, admission rules, runner, NInfer isolation, proxy, resume
protocol and tests. The internal Rust crate remains named `gpu-arbiter`.

Running grants resume only from retained daemon state. After state loss, signed
queue places can be restored, but clients cannot declare themselves admitted.
Runners terminate their commands when the authority refuses reattachment.

`gpu-queue daemon --config FILE` runs that same engine as `gpu-switch`.
`gpu-queue client --socket PATH --exclusive -- COMMAND` connects to it.
`gpu-queue independent --exclusive -- COMMAND` starts the same engine in a local
helper, shared through the user's runtime directory. Independent mode refuses
to start alongside a configured system queue; client mode never falls back to
an independent queue after a connection failure. For shared commands use
`--shared 12G` in place of `--exclusive`.

Every grant must allocate VRAM within one second by default. Returning to zero
VRAM for the same interval also triggers enforcement. Exclusive and shared
clients are both subject to post-use compute idleness. A revoked zero-VRAM job
has state `stopping`, without a GPU grant, while bounded CPU cleanup runs.
Reallocating after revocation causes immediate termination.

Enforcement appends and fsyncs `failures.jsonl` before notification or signalling.
Permanent failures remain there after the bounded status history is pruned.
The host service needs `AmbientCapabilities=CAP_KILL` to enforce deadlines
against other users' clients; leases it cannot enforce are refused. Started
runner PIDs are verified as actual children before becoming signal targets.

## Python shutdown

Build the extension with `maturin develop --features python`, or use
`nix build .#python`. Queue policy lives in Rust; Python supplies its checkpoint
callback and acknowledges when cleanup starts.

```python
from gpu_queue import Lease, GpuLeaseInterrupted

with Lease(mode="shared", vram=12 << 30, shutdown_handler=save_checkpoint,
           expected_runtime_secs=120, shutdown_grace_secs=30) as lease:
    train()
```

`save_checkpoint(interruption)` receives `reason`, `request_id`, `deadline` and
`permanent`. `GpuLeaseInterrupted` subclasses `KeyboardInterrupt`. It is raised
on Python's main thread; normal context-manager unwinding runs the callback.
A caller catching it inside the context can call `lease.run_shutdown_handler()`.
A caller managing cleanup itself calls `lease.shutdown_started(request_id)`.
Stale acknowledgements are rejected. Acknowledging or catching the exception
does not extend the fixed deadline. Blocked native calls may delay Python's
signal handling; the daemon still escalates to process termination.

Native leases reconnect to the same daemon socket after a restart, using their
resume token. Retained daemon state preserves running grants and queue order.
Reattachment retries for up to 600 seconds, as for CLI runners. Release, failure
reports and shutdown acknowledgements wait for that connection to recover.
Pending shutdown requests retain their original deadlines and do not interrupt
an already running checkpoint callback again. An authoritative refusal or an
expired reconnect window terminates the client; it never starts another queue
or invents a running grant after state loss.

Reconnect support must be present in the loaded client extension. Updating the
daemon cannot retrofit it into processes using older native bindings. Let those
processes finish before the first daemon replacement, then use the updated
extension for subsequent jobs.

The context must release its CUDA resources before an ordinary release.
During an already requested shutdown, remaining VRAM stays attributed until
normal process teardown or the existing shutdown deadline. CPU cleanup after
zero-VRAM revocation cannot allocate on the GPU again.

Set `cooperative=True` for the existing cooperative minimum-hold policy. A yield
has `permanent=False`; exceeding its shutdown deadline becomes a permanent
failure. Priority and group membership use the existing daemon protocol.

Cooperative shared work also has a 600-second weighted budget, a 300-second
sole-holder turn when an exclusive waits, and a 60-second idle yield under the
same contention. Each other admitted party reduces the budget's charging rate
by a factor of 1.25. Group members count once. These policies are daemon-owned
and configured with `shared_budget_secs`, `shared_turn_secs`, and
`shared_idle_yield_secs`. Cleanup grace is reserved before budget exhaustion.
A lease that names `turn_secs=T` replaces the minimum hold and the sole-holder
turn with T and gets a budget of at least T plus its grace ("A job's own turn"
above); the idle yield stays.

Python fork hooks close inherited native sessions in the child without
releasing the parent's grant. The child must acquire its own lease before GPU
use. Fork only before initializing CUDA, as required by CUDA itself.

The Nix expression is interpreter-independent. Call it from the desired Python
package set, or apply `overlays.default` and use
`python.withPackages (ps: [ ps.gpu-queue ])` with your chosen `python` attribute.
The flake's `python` package follows nixpkgs' default interpreter. PyO3 0.30.1
supports the current Python API; no interpreter version is pinned. The Nix
adapter also references the matching daemon executable for independent mode.

Declare expected GPU duration for either mode with `gpu-run submit --expected-secs
120`, `gpu-queue client --expected-secs 120`, Python's `expected_runtime_secs=120`,
or the MCP/protocol field `expected_runtime_secs`. It is an estimate, separate
from the enforced `--timeout`. Older clients without estimates can retain their
place in the line but cannot backfill or provide a time horizon for backfill.
Omitting the estimate emits a submission warning. Use `--expected-secs -1`, or
`expected_runtime_secs=-1` in an API, to explicitly declare no estimate and
suppress the warning. Both omission and `-1` remain ineligible for backfill and
provide no runtime horizon. Zero and values below `-1` are rejected. CLI/native
client warnings go to stderr; MCP returns them in its submission response.

Status replaces job age with `EXPECT`, `PREP`, `GPU`, `NO-VRAM`, and `NO-UTIL`,
all in seconds. `PREP` is grant to first observed positive VRAM allocation.
`GPU` is total time holding the GPU grant, including preparation. `NO-VRAM`
and `NO-UTIL` independently sum sampled zero-memory and zero-SM intervals while
the grant is held. Queue wait and CPU cleanup after revocation are excluded.
Counters accumulate across admissions and survive daemon restarts. Unknown
telemetry and long sampling gaps are not charged as idle. Historical jobs without
these measurements display `-`; no measurements are invented for them.

Run `cargo test`, then build the extension and run
`python -m unittest discover -s tests -p test_python_shutdown.py` for process-level
Python interruption, checkpoint, acknowledgement, timeout and independent-mode
tests. These use the existing fake GPU, not the real device.

To check compatibility against an actual older installed package, run:

```sh
GPU_QUEUE_TEST_BIN_DIR="$PWD/result/bin" \
GPU_QUEUE_LEGACY_BIN_DIR=/path/to/older/package/bin \
GPU_QUEUE_LEGACY_TOOLS_ROOT=/path/to/existing/ml-project \
python -m unittest discover -s tests -p test_backward_compatibility.py -v
```

These tests exercise older CLI submissions without estimates, status decoding,
and running and queued runners reconnecting after an upgrade with retained
state. The optional tools root also tests the existing Python `tools._gpu_switch`
client reconnecting. They use disposable sockets and fake GPU allocations.
Native PyO3 restart recovery, including checkpoint cleanup and refusal after
authority state loss, is covered by `test_python_shutdown.py`.

### Native watchdog outcomes and execution names

Every grant, shared or exclusive, must allocate VRAM within one second.
It must show compute within three seconds. Starting after the first six
seconds and until it has earned more than 90 seconds of continuous compute,
more than half of measured GPU time must show compute. That share is judged
once, over the whole span, when the span ends: the run ends, the lease is
released or begins VRAM retention, or the allowance is earned. The span also
ends once the queue orders the grant to end (a shutdown request, a runtime
limit, a cancellation or a kill) or its holder reports that it failed: what
follows is its shutdown, not its work. A continuous compute-idle interval
longer than 30 seconds also fails. Once that continuous-compute allowance is
earned for a grant, only a compute-idle interval longer than 90 seconds triggers
the compute watchdog. VRAM enforcement remains independent. Unknown utilisation
samples do not count as idle or prove continuity. Decisions follow per-process
SM samples and their resolution; these are not CUDA kernel tracing timestamps.

No rule sends a signal (see "GPU usage contract" above). A broken rule stays
in the grant's `violations` if compute resumes later; status, persisted state
and the durable failure journal record each rule once per grant. The typed
`terminal_status` records how a job ended; its watchdog values name kills by
daemons that still enforced the contract. The older `state` lifecycle remains
compatible with historical clients. A non-zero process exit records
`non_zero_exit`, displayed as `non-zero exit code`.

Use `gpu-run submit --name 'training step' --shared --vram 4G --expected-secs 30 -- ...`.
Unnamed old clients receive a generated execution name. Native leases use their
existing `label` as the name. `gpu-run status` and `status ID` display names;
add `--command` to include the command line. `--json` retains the full record.

When restoring a checkpoint created before these compute rules existed, its
already-admitted grants retain the old 90-second compute-idle allowance until
their next admission. Missing historical samples cannot prove a retroactive
startup/duty violation. Newly admitted grants use all four rules immediately.

Status includes the original queue submission time in local 24-hour `HH:MM:SS`
format, without a date. JSON retains `submitted_at` for precise timestamps.

### Bounded VRAM-only retention

After its last GPU operation, any native lease can retain allocations for a
declared no-compute interval. An exclusive lease permanently gives up exclusivity;
a shared lease stays shared:

```python
with Lease(mode="exclusive", vram=0, expected_runtime_secs=30,
           category="test") as lease:
    gpu_outputs = run_capture()
    deadline = lease.retain_vram(20.0)
    export_capture(gpu_outputs)
    release_all_owned_gpu_allocations()
```

`retain_vram(seconds)` acknowledges a fixed Unix deadline. It changes the job to
shared mode without replacing its grant or job ID. Duration must be positive,
finite and representable by the daemon clock. This is a final phase: it cannot
restore exclusivity or renew its deadline. Repeating the exact same declaration
only retrieves the original deadline, including after service recovery.

During this phase, VRAM **may only decrease**. This is a caller requirement,
**not enforced**. The queue does not monitor allocation changes for compliance
with that rule. It removes the job's declared reservation and admits other shared
jobs using actual card memory usage/free memory. This is why retained allocations
must only decrease. New exclusive jobs still wait until this job releases.

The phase lasts at most 300 seconds. The allocation and compute-activity rules
do not apply during it; the first-compute rule does, so a grant that retains
VRAM before it ever computed breaks it. Release all allocations and leave the
lease before the deadline. Expiry breaks the contract's own rule, the violation
`vram_retention_expired`; the grant is not stopped. Explicit runtime limits,
cancellation and release cleanup still apply. Do not use this phase for missing-compilation waits or CPU work
that can run before admission or after release.

Status JSON exposes `mode="shared"`, `vram=0`, and
`vram_retention_deadline`. Both the client and daemon must support
`vram_retention_protocol=2`; an older daemon causes a visible error. The
transition is authenticated to the existing lease owner's process identity and
resume token. It creates no new queue or grant.
