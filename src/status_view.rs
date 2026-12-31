//! A status snapshot as lines of text: the serving line, the GPU panel and one table of every job. Cells the
//! daemon gives no data for stay empty. `gpu-run status` prints the snapshot, `status --live` redraws it as a
//! structured `LiveFrame` whose GPU panel never scrolls horizontally, whose column header bar is inverted,
//! whose running rows stay pinned above a dashed separator when >= 8 scrolled rows fit, and whose columns can
//! be reordered, toggled, or switched to minimal/shorthand formatting via `LivePrefs`.
use crate::cells::{printable, printable_cow, width};
use crate::gpu_display::{format_opsec, GpuDisplayContext, MachineAliasRegistry};
use crate::live::Page;
use crate::live_config::{ColId, ColumnPref, LivePrefs};
use crate::protocol::{
    format_priority, now_unix, Category, JobKind, JobState, JobTiming, LineKind, Mode, OtherJob,
    OwnJob, PluginAlign, PluginTabView, Status, TerminalStatus, ThrottleCause, TurnReceipt,
};
use crate::theme;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::borrow::Cow;
use std::cmp::Ordering;

pub fn profile_line(current: Option<&str>, pending: Option<&str>) -> String {
    let current = current.unwrap_or("-");
    match pending {
        Some(p) => format!("profile: {current} current, {p} pending (next NInfer start)"),
        None => format!("profile: {current}"),
    }
}

pub fn exit_of(j: &OwnJob) -> Option<String> {
    match (j.exit_code, j.signal) {
        (Some(c), _) => Some(c.to_string()),
        (None, Some(s)) => Some(format!("sig {s}")),
        _ => None,
    }
}

pub fn duration(seconds: Option<f64>) -> Option<String> {
    seconds.map(|s| format!("{s:.1}s"))
}

pub fn duration_short(seconds: Option<f64>) -> Option<String> {
    seconds.map(crate::duration_fmt::compact_5)
}

pub fn size(bytes: u64) -> Option<String> {
    if bytes == 0 {
        None
    } else if bytes >= 1 << 30 {
        Some(format!("{:.1}G", bytes as f64 / (1u64 << 30) as f64))
    } else {
        Some(format!("{}M", bytes >> 20))
    }
}

fn size_zero(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1}G", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{}M", bytes >> 20)
    }
}

/// Implied-GB shorthand size without unit; values `< 1 GB` omit the leading `0` before the decimal point.
pub fn size_gb_short(bytes: u64) -> String {
    if bytes == 0 {
        return "0".into();
    }
    let gb = bytes as f64 / (1u64 << 30) as f64;
    if gb < 1.0 {
        let tenths = (gb * 10.0).round() / 10.0;
        if tenths >= 1.0 {
            "1.0".into()
        } else if tenths >= 0.1 {
            let s = format!("{tenths:.1}");
            s.strip_prefix('0').unwrap_or(&s).to_string()
        } else {
            let hundredths = (gb * 100.0).round().max(1.0) / 100.0;
            let s = format!("{hundredths:.2}");
            s.strip_prefix('0').unwrap_or(&s).to_string()
        }
    } else {
        format!("{gb:.1}")
    }
}

pub fn vram_short(bytes: u64) -> Option<String> {
    (bytes > 0).then(|| size_gb_short(bytes))
}

pub fn ram_cell(j: &OwnJob) -> Option<String> {
    let reserved = j.host_memory_bytes.filter(|&b| b > 0);
    match (j.host_memory_used_bytes, reserved) {
        (Some(used), Some(res)) => Some(format!("{}/{}", size_zero(used), size_zero(res))),
        (Some(used), None) => Some(size_zero(used)),
        (None, Some(res)) => Some(size_zero(res)),
        (None, None) => None,
    }
}

pub fn ram_cell_short(j: &OwnJob) -> Option<String> {
    let reserved = j.host_memory_bytes.filter(|&b| b > 0);
    match (j.host_memory_used_bytes, reserved) {
        (Some(used), Some(res)) => Some(format!("{}/{}", size_gb_short(used), size_gb_short(res))),
        (Some(used), None) => Some(size_gb_short(used)),
        (None, Some(res)) => Some(size_gb_short(res)),
        (None, None) => None,
    }
}

pub fn what(j: &OwnJob) -> String {
    if let Some(id) = &j.identity {
        return id.default_label();
    }
    j.label
        .clone()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| format!("execution-{}", j.handle))
}

pub fn display_state(j: &OwnJob) -> Cow<'static, str> {
    if let Some(status) = j.terminal_status {
        if status == TerminalStatus::NonZeroExit {
            if let Some(code) = j.exit_code {
                return Cow::Owned(format!("exit{code}"));
            }
        }
        return Cow::Borrowed(status.as_str());
    }
    if j.state == JobState::Failed {
        if let Some(code) = j.exit_code.filter(|&c| c != 0) {
            return Cow::Owned(format!("exit{code}"));
        }
        if let Some(sig) = j.signal {
            return Cow::Owned(format!("sig{sig}"));
        }
    }
    if j.state == JobState::Running && j.vram_retention_deadline.is_some() {
        return Cow::Borrowed("teardown");
    }
    if j.state == JobState::Running {
        if let Some(phase) = &j.gpu_phase {
            return Cow::Owned(phase.clone());
        }
    }
    if j.state == JobState::Queued {
        match &j.preparation {
            Some(prep) => {
                if prep.ready_at.is_some() {
                    return Cow::Borrowed("ready");
                }
                if prep.parked {
                    return Cow::Borrowed("parked");
                }
                if prep.stalled {
                    return Cow::Borrowed("stalled");
                }
                if prep.told_at.is_some() {
                    return Cow::Borrowed("preparing");
                }
            }
            None if !j.idle_only => return Cow::Borrowed("ready"),
            None => {}
        }
    }
    Cow::Borrowed(j.state.as_str())
}

/// Shorthand state (<= 5 chars, clearly readable).
pub fn state_short(state: &str) -> String {
    match state {
        "running" => "run".into(),
        "preparing" => "prep".into(),
        "queued" => "queue".into(),
        "ready" => "ready".into(),
        "starting" => "start".into(),
        "waitVRAM" => "wVRAM".into(),
        "waitEXCL" => "wEXCL".into(),
        "teardown" => "tdwn".into(),
        "stopping" => "stop".into(),
        "done" => "done".into(),
        "yielded" => "yield".into(),
        "preempted" => "preem".into(),
        "failed" => "fail".into(),
        "cancelled" => "cncl".into(),
        "killed" => "kill".into(),
        "parked" => "park".into(),
        "stalled" => "stall".into(),
        "waiting" => "wait".into(),
        "timed_out" | "timeout" => "tmout".into(),
        "oom" => "oom".into(),
        "watchdog" => "wdog".into(),
        "host_memory" => "hmem".into(),
        "device_lost" => "dlost".into(),
        s if s.starts_with("exit") => {
            let mut out = format!("ex{}", &s[4..]);
            if out.chars().count() > 5 {
                out = out.chars().take(5).collect();
            }
            out
        }
        s if s.starts_with("sig") => {
            if s.chars().count() <= 5 {
                s.to_string()
            } else {
                let mut out = format!("sg{}", &s[3..]);
                if out.chars().count() > 5 {
                    out = out.chars().take(5).collect();
                }
                out
            }
        }
        other => other.chars().take(5).collect(),
    }
}

pub fn category_short(cat: Category) -> &'static str {
    match cat {
        Category::Benchmark => "bench",
        Category::Accuracy => "accur",
        Category::Inference => "infer",
        Category::Train => "train",
        Category::Test => "test",
        Category::Eval => "eval",
        Category::Other => "other",
    }
}

pub fn kind_short(kind: JobKind) -> &'static str {
    match kind {
        JobKind::Kernel => "krn",
        JobKind::Experiment => "exp",
        JobKind::Model => "mdl",
    }
}

/// Truncates a string to at most 16 Unicode scalar values.
pub fn trunc_16(s: &str) -> String {
    if s.chars().count() > 16 {
        s.chars().take(16).collect()
    } else {
        s.to_string()
    }
}

/// Shortens the prefix before the first `/` to its first letter (`unqualified/foo` -> `u/foo`), then caps at 16 chars.
pub fn branch_short(branch: &str) -> String {
    let shortened = match branch.split_once('/') {
        Some((prefix, rest)) if !prefix.is_empty() => {
            let first = prefix.chars().next().unwrap();
            format!("{first}/{rest}")
        }
        _ => branch.to_string(),
    };
    trunc_16(&shortened)
}

/// Total preparation duration before GPU execution: for a `Place`, pre-GPU host preparation
/// (`told_at -> ready_at`, or live elapsed `told_at -> now` while still preparing) plus any
/// post-grant VRAM-startup time (`timing.preparation_seconds`); for non-place jobs, post-grant
/// VRAM-startup time only.
pub fn prep_seconds(j: &OwnJob) -> Option<f64> {
    let gpu_init = j.timing.as_ref().map(|t| t.preparation_seconds);
    let Some(prep) = &j.preparation else {
        return gpu_init;
    };
    let Some(told) = prep.told_at else {
        return gpu_init;
    };
    let host_prep = match prep.ready_at {
        Some(ready) => (ready - told).max(0.0),
        None => {
            let end = j.finished_at.unwrap_or_else(crate::protocol::now_unix);
            (end - told).max(0.0)
        }
    };
    Some(host_prep + gpu_init.unwrap_or(0.0))
}

pub fn command_line(cmd: &[String], max: usize) -> String {
    let s = cmd.join(" ");
    if s.chars().count() > max {
        let cut: String = s.chars().take(max.saturating_sub(3)).collect();
        format!("{cut}...")
    } else {
        s
    }
}

pub fn queued_time(unix: f64) -> Option<String> {
    crate::local_time::at(unix)
        .map(|local| format!("{:02}:{:02}:{:02}", local.hour, local.minute, local.second))
}

pub fn queued_time_hm(unix: f64) -> Option<String> {
    crate::local_time::at(unix).map(|local| format!("{:02}:{:02}", local.hour, local.minute))
}

pub fn queued_time_short(unix: f64) -> Option<String> {
    crate::local_time::at(unix).map(|local| format!("{:02}{:02}", local.hour, local.minute))
}

/// Columns sized to their contents: numeric ones right-aligned; a left-aligned last column is unpadded, so a long
/// last cell (a job's name) never pushes the others apart.
pub struct Table {
    columns: Vec<(&'static str, Align)>,
    rows: Vec<Vec<String>>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Align {
    Left,
    Right,
}

impl Table {
    pub fn new(columns: &[(&'static str, Align)]) -> Table {
        Table {
            columns: columns.to_vec(),
            rows: Vec::new(),
        }
    }

    /// A row; a cell the daemon gave no data for is `None` and stays empty.
    pub fn row(&mut self, cells: Vec<Option<String>>) {
        self.rows.push(
            cells
                .into_iter()
                .map(|cell| printable(&cell.unwrap_or_default()))
                .collect(),
        );
    }

    pub fn widths(&self) -> Vec<usize> {
        let header: Vec<String> = self
            .columns
            .iter()
            .map(|(name, _)| name.to_string())
            .collect();
        (0..self.columns.len())
            .map(|column| {
                std::iter::once(&header)
                    .chain(&self.rows)
                    .map(|row| width(&row[column]))
                    .max()
                    .unwrap_or(0)
            })
            .collect()
    }

    pub fn lines(&self) -> Vec<String> {
        if self.columns.is_empty() {
            return vec![String::new()];
        }
        let header: Vec<String> = self
            .columns
            .iter()
            .map(|(name, _)| name.to_string())
            .collect();
        let widths = self.widths();
        let last = self.columns.len() - 1;
        std::iter::once(&header)
            .chain(&self.rows)
            .map(|row| {
                row.iter()
                    .zip(&self.columns)
                    .zip(&widths)
                    .enumerate()
                    .map(|(column, ((cell, (_, align)), column_width))| {
                        let padding = " ".repeat(column_width - width(cell));
                        match (*align, column == last) {
                            (Align::Left, true) => cell.clone(),
                            (Align::Left, false) => format!("{cell}{padding}"),
                            (Align::Right, _) => format!("{padding}{cell}"),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("  ")
                    .trim_end()
                    .to_string()
            })
            .collect()
    }
}

fn col_align(id: ColId) -> Align {
    match id {
        ColId::State
        | ColId::Mode
        | ColId::Provider
        | ColId::GpuModel
        | ColId::Opsec
        | ColId::Category
        | ColId::Coop
        | ColId::Kind
        | ColId::Name
        | ColId::Subname
        | ColId::GitCommit
        | ColId::GitBranch
        | ColId::Agent
        | ColId::Subagent => Align::Left,
        _ => Align::Right,
    }
}

fn col_header(col: &ColumnPref, show_command: bool) -> &'static str {
    if col.short {
        col.id.short_title()
    } else if col.id == ColId::Name && show_command {
        "NAME / COMMAND"
    } else {
        col.id.display_label()
    }
}

fn own_cell(
    j: &OwnJob,
    col: &ColumnPref,
    show_command: bool,
    ctx: &GpuDisplayContext,
    live_compact_time: bool,
) -> Option<String> {
    let timing = j.timing.as_ref();
    let short = col.short;
    match col.id {
        ColId::Id => Some(j.id.to_string()),
        ColId::Queued => {
            if short {
                queued_time_short(j.submitted_at)
            } else if live_compact_time {
                queued_time_hm(j.submitted_at)
            } else {
                queued_time(j.submitted_at)
            }
        }
        ColId::State => {
            let full = if j.behind_ninfer {
                Cow::Borrowed("waiting")
            } else {
                display_state(j)
            };
            Some(if short {
                state_short(&full)
            } else {
                full.into_owned()
            })
        }
        ColId::Pos => j.position.map(|p| p.to_string()),
        ColId::Mode => Some(match (j.mode, short) {
            (Mode::Exclusive, true) => "E".into(),
            (Mode::Shared, true) => "S".into(),
            (m, false) => m.as_str().into(),
        }),
        ColId::Provider => Some(ctx.job_provider(j, short)),
        ColId::GpuModel => Some(ctx.job_gpu(j, short)),
        ColId::Opsec => Some(format_opsec(j.is_opsec()).into()),
        ColId::Vram => {
            if short {
                vram_short(j.vram)
            } else {
                size(j.vram)
            }
        }
        ColId::Ram => {
            if short {
                ram_cell_short(j)
            } else {
                ram_cell(j)
            }
        }
        ColId::Prio => Some(format_priority(j.priority, j.max_priority, j.idle_only)),
        ColId::Category => Some(if short {
            category_short(j.category).into()
        } else {
            j.category.as_str().into()
        }),
        ColId::Coop => Some(match (j.cooperative, short) {
            (true, true) => "Y".into(),
            (false, true) => "N".into(),
            (true, false) => "yes".into(),
            (false, false) => "no".into(),
        }),
        ColId::Expect => {
            let secs = j.expected_runtime_secs.map(|n| n as f64);
            if live_compact_time || short {
                duration_short(secs)
            } else {
                duration(secs)
            }
        }
        ColId::Prep => {
            let secs = prep_seconds(j);
            if live_compact_time || short {
                duration_short(secs)
            } else {
                duration(secs)
            }
        }
        ColId::Gpu => {
            let secs = timing.map(|t| t.gpu_seconds);
            if live_compact_time || short {
                duration_short(secs)
            } else {
                duration(secs)
            }
        }
        ColId::NoVram => {
            let secs = timing.map(|t| t.no_vram_seconds);
            if live_compact_time || short {
                duration_short(secs)
            } else {
                duration(secs)
            }
        }
        ColId::NoUtil => {
            let secs = timing.map(|t| t.no_utilisation_seconds);
            if live_compact_time || short {
                duration_short(secs)
            } else {
                duration(secs)
            }
        }
        ColId::Util => j
            .telemetry
            .as_ref()
            .and_then(|t| t.process_sm_utilization)
            .map(|f| f.typical(if short { "%" } else { " %" })),
        ColId::Power => j
            .telemetry
            .as_ref()
            .and_then(|t| t.power_watts)
            .map(|f| f.typical(if short { "W" } else { " W" })),
        ColId::Kind => j.identity.as_ref().map(|id| {
            if short {
                kind_short(id.kind).into()
            } else {
                id.kind.as_str().into()
            }
        }),
        ColId::Name => {
            let base = j
                .identity
                .as_ref()
                .map(|id| id.main_name.clone())
                .unwrap_or_else(|| what(j));
            let val = if show_command {
                format!("{base} / {}", command_line(&j.cmd, 120))
            } else {
                base
            };
            Some(if short { trunc_16(&val) } else { val })
        }
        ColId::Subname => j
            .identity
            .as_ref()
            .and_then(|id| id.sub_name.as_deref())
            .map(|s| if short { trunc_16(s) } else { s.to_string() }),
        ColId::GitCommit => j
            .identity
            .as_ref()
            .and_then(|id| id.git_commit.as_deref())
            .map(|s| if short { trunc_16(s) } else { s.to_string() }),
        ColId::GitBranch => j
            .identity
            .as_ref()
            .and_then(|id| id.git_branch.as_deref())
            .map(|s| {
                if short {
                    branch_short(s)
                } else {
                    s.to_string()
                }
            }),
        ColId::Agent => {
            let raw = j
                .parent_agent_name
                .as_deref()
                .or(j.agent_name.as_deref())
                .or_else(|| {
                    j.agent_id
                        .as_deref()
                        .filter(|id| id.starts_with(crate::agent_detect::T3_PREFIX))
                });
            raw.map(|s| if short { trunc_16(s) } else { s.to_string() })
        }
        ColId::Subagent => {
            let raw = j
                .parent_agent_name
                .as_ref()
                .and(j.agent_name.as_deref());
            raw.map(|s| if short { trunc_16(s) } else { s.to_string() })
        }
        ColId::MemCtrl => j
            .telemetry
            .as_ref()
            .and_then(|t| t.process_memory_utilization)
            .map(|f| f.typical(if short { "%" } else { " %" })),
        ColId::PowerLimited => throttle_cell(j, ThrottleCause::Power, short),
        ColId::HeatLimited => throttle_cell(j, ThrottleCause::Heat, short),
        ColId::HwSlowdown => throttle_cell(j, ThrottleCause::Hardware, short),
        ColId::Shared => j.telemetry.as_ref().map(|t| {
            if live_compact_time || short {
                crate::duration_fmt::compact_5(t.shared_seconds)
            } else {
                format!("{:.0} s", t.shared_seconds)
            }
        }),
    }
}

fn throttle_cell(j: &OwnJob, cause: ThrottleCause, short: bool) -> Option<String> {
    let t = j.telemetry.as_ref()?;
    (t.seconds > 0.0).then(|| {
        let pct = 100.0 * t.throttled(cause) / t.seconds;
        if short {
            format!("{pct:.0}%")
        } else {
            format!("{pct:.0} %")
        }
    })
}

fn other_cell(j: &OtherJob, col: &ColumnPref) -> Option<String> {
    let short = col.short;
    match col.id {
        ColId::Id => Some(j.handle.clone()),
        ColId::State => Some(if short {
            state_short(j.state.as_str())
        } else {
            j.state.as_str().into()
        }),
        ColId::Pos => j.position.map(|p| p.to_string()),
        ColId::Mode => Some(match (j.mode, short) {
            (Mode::Exclusive, true) => "E".into(),
            (Mode::Shared, true) => "S".into(),
            (m, false) => m.as_str().into(),
        }),
        ColId::Vram => {
            if short {
                vram_short(j.vram)
            } else {
                size(j.vram)
            }
        }
        ColId::Prio => Some(format_priority(j.priority, j.max_priority, false)),
        ColId::Coop => Some(match (j.cooperative, short) {
            (true, true) => "Y".into(),
            (false, true) => "N".into(),
            (true, false) => "yes".into(),
            (false, false) => "no".into(),
        }),
        _ => None,
    }
}

fn ninfer_cell(
    position: usize,
    priority: i8,
    max_priority: Option<i64>,
    col: &ColumnPref,
    ctx: &GpuDisplayContext,
) -> Option<String> {
    let short = col.short;
    match col.id {
        ColId::State => Some(if short { "wait".into() } else { "waiting".into() }),
        ColId::Pos => Some(position.to_string()),
        ColId::Provider => Some("local".into()),
        ColId::GpuModel => Some(ctx.gpu_requirement(None, short)),
        ColId::Prio => Some(format_priority(priority, max_priority, false)),
        ColId::Name => Some(if short {
            trunc_16("NInfer (local model)")
        } else {
            "NInfer (local model)".into()
        }),
        _ => None,
    }
}

/// The serving line; profile and host cache only while serving, the only time they matter.
pub fn serving(s: &Status) -> String {
    let serving = format!(
        "serving: {}, GPU owner: {}",
        if s.serve_wanted { "on" } else { "off" },
        s.owner
    );
    let mib = |v: Option<u64>| {
        v.map(|m| format!("{m} MiB"))
            .unwrap_or_else(|| "unset".into())
    };
    let cache = match s.host_cache_pending_mib {
        Some(pending) => format!(
            "host cache: {} current, {} pending (next NInfer start)",
            mib(s.host_cache_current_mib),
            mib(Some(pending))
        ),
        None => format!("host cache: {}", mib(s.host_cache_current_mib)),
    };
    let profile = profile_line(
        s.serve.profile_current.as_deref(),
        s.serve.profile_pending.as_deref(),
    );
    match s.serve_wanted {
        true => format!("{serving}, {profile}, {cache}"),
        false => serving,
    }
}

/// Which jobs a job table lists, and in what order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Listing {
    /// `gpu-run status`: the ten own jobs that finished last, the earliest of them first, then the running jobs,
    /// then the line.
    Recent,
    /// `gpu-run status --live`: the running jobs, the line, then every finished own job the daemon keeps, the last
    /// to finish first.
    Whole,
}

/// Projects a past `TurnReceipt` onto an `OwnJob` row so `status`, `status --live`, and `history`
/// render yielded/preempted turn receipts through the exact same column and tooltip formatters.
pub fn receipt_own_job(j: &OwnJob, r: &TurnReceipt) -> OwnJob {
    OwnJob {
        gpu_phase: None,
        requested_vram: None,
        vram_retention_deadline: None,
        terminal_status: None,
        gpu_processes: Vec::new(),
        timing: Some(r.timing.clone().unwrap_or(JobTiming {
            gpu_seconds: r.gpu_seconds,
            ..Default::default()
        })),
        telemetry: r.telemetry.clone(),
        state: r.state,
        ready_memory_bytes: None,
        host_memory_used_bytes: None,
        cpu_cores: None,
        position: None,
        behind_ninfer: false,
        exit_code: r.exit_code,
        signal: r.signal,
        error: r.error.clone(),
        started_at: r.started_at,
        finished_at: Some(r.finished_at),
        runs: r.run,
        preparation: None,
        reason: None,
        blocker: None,
        assigned_gpu: r.assigned_gpu.clone(),
        prepared_machine: None,
        turn_receipts: Vec::new(),
        ..j.clone()
    }
}

/// Where a row stands: finished (when, ID, run), running (its ID) or waiting (its place in the line).
enum Place {
    Finished(f64, u64, u32),
    Running(u64),
    Waiting(usize),
}

impl Place {
    fn is_running(&self) -> bool {
        matches!(self, Place::Running(_))
    }
}

impl Listing {
    /// How many finished own jobs the table lists.
    fn finished(self) -> usize {
        match self {
            Listing::Recent => 10,
            Listing::Whole => usize::MAX,
        }
    }

    /// The table's order of two rows by their places.
    fn order(self, a: &Place, b: &Place) -> Ordering {
        let rank = |place: &Place| match (self, place) {
            (Listing::Recent, Place::Finished(..)) | (Listing::Whole, Place::Running(_)) => 0,
            (Listing::Recent, Place::Running(_)) | (Listing::Whole, Place::Waiting(_)) => 1,
            (Listing::Recent, Place::Waiting(_)) | (Listing::Whole, Place::Finished(..)) => 2,
        };
        rank(a).cmp(&rank(b)).then_with(|| match (a, b) {
            (Place::Finished(at, id, run), Place::Finished(other_at, other_id, other_run)) => match self {
                Listing::Recent => at
                    .total_cmp(other_at)
                    .then(id.cmp(other_id))
                    .then(run.cmp(other_run)),
                Listing::Whole => other_at
                    .total_cmp(at)
                    .then(other_id.cmp(id))
                    .then(other_run.cmp(run)),
            },
            (Place::Running(id), Place::Running(other)) => id.cmp(other),
            (Place::Waiting(position), Place::Waiting(other)) => position.cmp(other),
            _ => Ordering::Equal,
        })
    }
}

fn place(state: JobState, position: Option<usize>, order: u64, finished_at: Option<f64>) -> Place {
    match state {
        JobState::Queued => Place::Waiting(position.unwrap_or(usize::MAX)),
        JobState::Running | JobState::Stopping => Place::Running(order),
        _ => Place::Finished(finished_at.unwrap_or(0.0), order, u32::MAX),
    }
}

fn own_place(j: &OwnJob) -> Place {
    match j.state {
        JobState::Queued => Place::Waiting(j.position.unwrap_or(usize::MAX)),
        JobState::Running | JobState::Stopping => Place::Running(j.id),
        _ => Place::Finished(j.finished_at.unwrap_or(0.0), j.id, j.runs),
    }
}

/// The viewer's own jobs `listing` lists (unique jobs, used for contract warnings).
fn listed(s: &Status, listing: Listing) -> Vec<&OwnJob> {
    let mut finished: Vec<&OwnJob> = s.jobs.iter().filter(|j| j.state.is_terminal()).collect();
    finished.sort_by(|a, b| Listing::Recent.order(&own_place(a), &own_place(b)));
    let earlier = finished.len().saturating_sub(listing.finished());
    finished
        .split_off(earlier)
        .into_iter()
        .chain(s.jobs.iter().filter(|j| !j.state.is_terminal()))
        .collect()
}

enum OwnRow<'a> {
    Job(&'a OwnJob),
    Receipt(&'a OwnJob, &'a TurnReceipt),
}

impl OwnRow<'_> {
    fn place(&self) -> Place {
        match self {
            OwnRow::Job(j) => own_place(j),
            OwnRow::Receipt(j, r) => Place::Finished(r.finished_at, j.id, r.run),
        }
    }
}

/// Own job rows for the job table: includes non-duplicate yielded/preempted `TurnReceipt` rows in the
/// finished section alongside each job's live or final row (allowing the same job ID to appear in
/// both past-turn receipts and its current queue/running position).
fn listed_rows(s: &Status, listing: Listing) -> Vec<OwnRow<'_>> {
    let mut finished: Vec<OwnRow<'_>> = Vec::new();
    for j in &s.jobs {
        if j.state.is_terminal() {
            finished.push(OwnRow::Job(j));
        }
        for r in &j.turn_receipts {
            if j.state.is_terminal() && j.state == r.state && r.run == j.runs {
                continue;
            }
            finished.push(OwnRow::Receipt(j, r));
        }
    }
    finished.sort_by(|a, b| Listing::Recent.order(&a.place(), &b.place()));
    let earlier = finished.len().saturating_sub(listing.finished());
    finished
        .split_off(earlier)
        .into_iter()
        .chain(
            s.jobs
                .iter()
                .filter(|j| !j.state.is_terminal())
                .map(OwnRow::Job),
        )
        .collect()
}

/// Identifies what a rendered table row represents so hover tooltips can look up full data lazily.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowKey {
    Own(u64),
    TurnReceipt(u64, u32),
    Other(String),
    Ninfer(usize),
    Warning,
    Plugin,
}

/// Hover tooltip content shown in a bordered box below the mouse pointer in `status --live`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tooltip {
    pub title: Option<String>,
    pub lines: Vec<String>,
    /// True for prose/text fields (may wrap onto multiple lines if wider than the screen);
    /// false for structured metric key/value rows.
    pub wrap: bool,
}

/// Builds the job table using `prefs`, returning `(lines, column_spans, running_count, row_keys)`.
fn build_jobs_table(
    s: &Status,
    show_command: bool,
    listing: Listing,
    prefs: &LivePrefs,
) -> (Vec<String>, Vec<(ColId, usize, usize)>, usize, Vec<RowKey>) {
    let (lines, _, spans, running_count, row_keys) =
        build_jobs_table_styled(s, show_command, listing, prefs, false);
    (lines, spans, running_count, row_keys)
}

fn job_cell_style(
    col: ColId,
    cell: &str,
    bg: Color,
    quiet_finished: bool,
    is_running: bool,
    is_failed: bool,
) -> Style {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return theme::bg_fill(bg);
    }
    if col == ColId::State {
        return theme::state_style(trimmed, bg);
    }
    if quiet_finished {
        // Calm, legible recessed history rows: only real utilization / waste signals get soft color.
        return match col {
            ColId::Name => theme::style(theme::rgb(174, 184, 200), bg),
            ColId::Util => match theme::parse_first_f64(trimmed) {
                Some(pct) if pct >= 80.0 => theme::style(theme::fg_green_dim(), bg),
                Some(pct) if pct >= 35.0 => theme::style(theme::rgb(184, 152, 86), bg),
                Some(_) => theme::style(theme::rgb(184, 102, 112), bg),
                None => theme::dim(bg),
            },
            ColId::NoVram | ColId::NoUtil => {
                if theme::is_zero_metric(trimmed) {
                    theme::dim(bg)
                } else {
                    match crate::duration_fmt::parse_compact_secs(trimmed) {
                        Some(v) if v >= 30.0 => theme::style(theme::fg_red(), bg),
                        Some(v) if v >= 5.0 => theme::style(theme::fg_amber(), bg),
                        _ => theme::muted(bg),
                    }
                }
            }
            ColId::Subname | ColId::Agent | ColId::Subagent | ColId::Provider | ColId::GpuModel => {
                theme::muted(bg)
            }
            ColId::Expect | ColId::Prep | ColId::Gpu | ColId::MemCtrl | ColId::Power => {
                if theme::is_zero_metric(trimmed) || trimmed.contains("-/-") {
                    theme::dim(bg)
                } else {
                    theme::muted(bg)
                }
            }
            _ => theme::dim(bg),
        };
    }

    // Active & queued rows: restrained neutral hierarchy; color ONLY on real semantic signals.
    match col {
        ColId::Id | ColId::Queued | ColId::Mode | ColId::Category | ColId::Kind | ColId::Expect => {
            theme::muted(bg)
        }
        ColId::Pos => match trimmed.parse::<usize>() {
            Ok(1..=3) => theme::bold(theme::fg_bright(), bg),
            Ok(_) => theme::muted(bg),
            Err(_) => theme::dim(bg),
        },
        ColId::Provider | ColId::GpuModel => {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "local" || lower == "5090" || lower == "rtx 5090" {
                theme::style(theme::fg_text(), bg)
            } else if lower == "any" || lower == "-" {
                theme::dim(bg)
            } else {
                theme::bold(theme::fg_bright(), bg)
            }
        }
        ColId::Opsec | ColId::Coop => {
            if trimmed == "yes" || trimmed == "Y" {
                theme::style(theme::fg_text(), bg)
            } else {
                theme::dim(bg)
            }
        }
        ColId::Vram | ColId::Ram => theme::style(theme::fg_text(), bg),
        ColId::Prio => {
            if trimmed == "0" {
                theme::dim(bg)
            } else if trimmed.starts_with("max") || trimmed.parse::<i64>().is_ok_and(|p| p > 0) {
                theme::bold(theme::fg_amber(), bg)
            } else {
                theme::muted(bg)
            }
        }
        ColId::Prep | ColId::Gpu | ColId::Shared => {
            if theme::is_zero_metric(trimmed) {
                theme::dim(bg)
            } else if is_running && col == ColId::Gpu {
                theme::bold(theme::fg_bright(), bg)
            } else {
                theme::style(theme::fg_text(), bg)
            }
        }
        ColId::NoVram | ColId::NoUtil => {
            if theme::is_zero_metric(trimmed) {
                theme::dim(bg)
            } else {
                match crate::duration_fmt::parse_compact_secs(trimmed) {
                    Some(v) if v >= 30.0 => theme::bold(theme::fg_red(), bg),
                    Some(v) if v >= 5.0 => theme::style(theme::fg_amber(), bg),
                    _ => theme::muted(bg),
                }
            }
        }
        ColId::Util => match theme::parse_first_f64(trimmed) {
            Some(pct) => {
                let fg = theme::util_color(pct, is_running);
                if is_running {
                    theme::bold(fg, bg)
                } else {
                    theme::style(fg, bg)
                }
            }
            None => theme::dim(bg),
        },
        ColId::MemCtrl => match theme::parse_first_f64(trimmed) {
            Some(_) => theme::style(theme::fg_text(), bg),
            None => theme::dim(bg),
        },
        ColId::Power => match theme::parse_first_f64(trimmed) {
            Some(w) if w >= 400.0 => theme::bold(theme::fg_bright(), bg),
            Some(_) => theme::style(theme::fg_text(), bg),
            None => theme::dim(bg),
        },
        ColId::PowerLimited | ColId::HeatLimited | ColId::HwSlowdown => {
            if theme::is_zero_metric(trimmed) {
                theme::dim(bg)
            } else {
                match theme::parse_first_f64(trimmed) {
                    Some(v) if v >= 20.0 => theme::bold(theme::fg_red(), bg),
                    Some(v) if v > 0.0 => theme::style(theme::fg_amber(), bg),
                    _ => theme::dim(bg),
                }
            }
        }
        ColId::Name => {
            if is_running || is_failed {
                theme::bold(theme::fg_bright(), bg)
            } else {
                theme::style(theme::fg_bright(), bg)
            }
        }
        ColId::Subname => theme::style(theme::fg_text(), bg),
        ColId::GitBranch | ColId::GitCommit | ColId::Agent | ColId::Subagent => theme::muted(bg),
        ColId::State => unreachable!(),
    }
}

/// Builds both plain-text lines and cell-for-cell styled `Line`s using identical column widths
/// so mouse hover/drag coordinates stay pixel-accurate.
fn build_jobs_table_styled(
    s: &Status,
    show_command: bool,
    listing: Listing,
    prefs: &LivePrefs,
    live_compact_time: bool,
) -> (
    Vec<String>,
    Vec<Line<'static>>,
    Vec<(ColId, usize, usize)>,
    usize,
    Vec<RowKey>,
) {
    let ctx = GpuDisplayContext::from_status(s, s.local_machine_alias.as_deref());
    let cols = prefs.enabled_columns();
    let specs: Vec<(&'static str, Align)> = cols
        .iter()
        .map(|c| (col_header(c, show_command), col_align(c.id)))
        .collect();
    let mut table = Table::new(&specs);
    let mut rows: Vec<(Place, RowKey, Vec<Option<String>>)> = listed_rows(s, listing)
        .into_iter()
        .map(|row| match row {
            OwnRow::Job(j) => {
                let cells = cols
                    .iter()
                    .map(|c| own_cell(j, c, show_command, &ctx, live_compact_time))
                    .collect();
                (own_place(j), RowKey::Own(j.id), cells)
            }
            OwnRow::Receipt(j, r) => {
                let projected = receipt_own_job(j, r);
                let cells = cols
                    .iter()
                    .map(|c| own_cell(&projected, c, show_command, &ctx, live_compact_time))
                    .collect();
                (
                    Place::Finished(r.finished_at, j.id, r.run),
                    RowKey::TurnReceipt(j.id, r.run),
                    cells,
                )
            }
        })
        .collect();
    rows.extend(s.other_jobs.iter().enumerate().map(|(order, j)| {
        let cells = cols.iter().map(|c| other_cell(j, c)).collect();
        (
            place(j.state, j.position, order as u64, None),
            RowKey::Other(j.handle.clone()),
            cells,
        )
    }));
    rows.extend(
        s.line
            .iter()
            .filter(|e| e.kind == LineKind::Ninfer)
            .map(|e| {
                let cells = cols
                    .iter()
                    .map(|c| ninfer_cell(e.position, e.priority, e.max_priority, c, &ctx))
                    .collect();
                (Place::Waiting(e.position), RowKey::Ninfer(e.position), cells)
            }),
    );
    rows.sort_by(|a, b| listing.order(&a.0, &b.0));
    let running_count = rows.iter().take_while(|(p, _, _)| p.is_running()).count();
    let mut row_keys = Vec::with_capacity(rows.len());
    let mut raw_rows: Vec<(bool, Vec<String>)> = Vec::with_capacity(rows.len());
    for (p, key, cells) in rows {
        let is_run = p.is_running();
        let clean: Vec<String> = cells
            .iter()
            .map(|c| printable(c.as_deref().unwrap_or("")))
            .collect();
        raw_rows.push((is_run, clean));
        row_keys.push(key);
        table.row(cells);
    }
    let widths = table.widths();
    let mut spans = Vec::with_capacity(cols.len());
    let mut cursor = 0usize;
    for (idx, (col, w)) in cols.iter().zip(&widths).enumerate() {
        let end = cursor + *w;
        spans.push((col.id, cursor, end));
        cursor = end;
        if idx + 1 < cols.len() {
            cursor += 2; // "  " column gap
        }
    }

    let plain_lines = table.lines();
    let state_col_idx = cols.iter().position(|c| c.id == ColId::State);
    let mut styled_lines: Vec<Line<'static>> = Vec::with_capacity(plain_lines.len());

    // Styled header line matching `plain_lines[0]` exact cell widths.
    if !cols.is_empty() {
        let hdr_bg = theme::bg_table_hdr();
        let hdr_st = theme::table_header_style(hdr_bg);
        let last = cols.len() - 1;
        let mut h_spans = Vec::with_capacity(cols.len() * 2);
        for (idx, ((title, align), col_w)) in specs.iter().zip(&widths).enumerate() {
            if idx > 0 {
                h_spans.push(Span::styled("  ", hdr_st));
            }
            let pad = " ".repeat(col_w.saturating_sub(width(title)));
            let txt = match (*align, idx == last) {
                (Align::Left, true) => (*title).to_string(),
                (Align::Left, false) => format!("{title}{pad}"),
                (Align::Right, _) => format!("{pad}{title}"),
            };
            h_spans.push(Span::styled(txt, hdr_st));
        }
        styled_lines.push(Line::from(h_spans).style(hdr_st));
    } else {
        styled_lines.push(Line::default());
    }

    // Restrained row surfaces: active running tint, subtle queue zebra, quieter finished zebra,
    // and crimson highlight ONLY on failed/killed rows.
    let mut run_idx = 0usize;
    let mut queue_idx = 0usize;
    let mut done_idx = 0usize;
    let mut fail_idx = 0usize;
    let last = cols.len().saturating_sub(1);
    for (is_run, cells) in &raw_rows {
        let state_str = state_col_idx
            .and_then(|i| cells.get(i))
            .map(String::as_str)
            .unwrap_or("");
        let quiet_finished = !*is_run && theme::is_quiet_finished_state(state_str);
        let is_failed = !*is_run && theme::is_failure_state(state_str);

        let bg = if *is_run {
            let b = theme::bg_running(run_idx);
            run_idx += 1;
            b
        } else if is_failed {
            let b = theme::bg_fail_row(fail_idx);
            fail_idx += 1;
            b
        } else if quiet_finished {
            let b = theme::bg_finished(done_idx);
            done_idx += 1;
            b
        } else {
            let b = theme::bg_row(queue_idx);
            queue_idx += 1;
            b
        };

        let mut r_spans = Vec::with_capacity(cols.len() * 2);
        for (idx, ((cell, (col, align)), col_w)) in
            cells.iter().zip(cols.iter().zip(specs.iter().map(|s| s.1))).zip(&widths).enumerate()
        {
            if idx > 0 {
                r_spans.push(Span::styled("  ", theme::bg_fill(bg)));
            }
            let pad = " ".repeat(col_w.saturating_sub(width(cell)));
            let txt = match (align, idx == last) {
                (Align::Left, true) => cell.clone(),
                (Align::Left, false) => format!("{cell}{pad}"),
                (Align::Right, _) => format!("{pad}{cell}"),
            };
            let st = job_cell_style(col.id, cell, bg, quiet_finished, *is_run, is_failed);
            r_spans.push(Span::styled(txt, st));
        }
        styled_lines.push(Line::from(r_spans).style(theme::bg_fill(bg)));
    }

    (plain_lines, styled_lines, spans, running_count, row_keys)
}

/// One table of every job the viewer may see, in `listing`'s order: its own listed ones, the other side's, and
/// NInfer's place in the line. The first line is the header.
pub fn jobs(s: &Status, show_command: bool, listing: Listing) -> Vec<String> {
    build_jobs_table(s, show_command, listing, &LivePrefs::default()).0
}

/// `gpu-run history`: the job table of finished own jobs from the history on disk, in the order given.
pub fn history(jobs: &[OwnJob], show_command: bool) -> Vec<String> {
    let ctx = GpuDisplayContext::new(None, &[], MachineAliasRegistry::default());
    let prefs = LivePrefs::default();
    let cols = prefs.enabled_columns();
    let specs: Vec<(&'static str, Align)> = cols
        .iter()
        .map(|c| (col_header(c, show_command), col_align(c.id)))
        .collect();
    let mut table = Table::new(&specs);
    for job in jobs {
        table.row(
            cols.iter()
                .map(|c| own_cell(job, c, show_command, &ctx, false))
                .collect(),
        );
    }
    table.lines()
}

fn style_plugin_panel_line(line: &str, idx: usize, in_device_table: &mut bool) -> Line<'static> {
    let trimmed = line.trim();
    if trimmed.starts_with("COMPILE DEVICE") {
        *in_device_table = true;
        let st = theme::section_header_style();
        return Line::from(Span::styled(line.to_string(), st)).style(st);
    }
    if trimmed.starts_with("local compile-queue")
        || trimmed.starts_with("remote-compile-broker")
    {
        *in_device_table = false;
        let bg = theme::bg_machine_hdr();
        if let Some((head, rest)) = line.split_once(':') {
            let lead = if theme::is_mono() { "▸ " } else { "▌ " };
            let mut spans = vec![
                Span::styled(lead, theme::bold(theme::fg_cyan(), bg)),
                Span::styled(format!("{head}:"), theme::bold(theme::fg_bright(), bg)),
            ];
            for (p_idx, part) in rest.split(", ").enumerate() {
                if p_idx > 0 {
                    spans.push(Span::styled(" │ ", theme::style(theme::fg_rule(), bg)));
                }
                let p_trim = part.trim();
                let st = if p_trim.contains("DRAINING") || p_trim.contains("spillover on") {
                    theme::bold(theme::fg_amber(), bg)
                } else if p_trim.contains("spillover off") {
                    theme::muted(bg)
                } else {
                    theme::style(theme::fg_text(), bg)
                };
                if p_idx == 0 && part.starts_with(' ') {
                    spans.push(Span::styled(" ", theme::bg_fill(bg)));
                }
                spans.push(Span::styled(p_trim.to_string(), st));
            }
            return Line::from(spans).style(theme::bg_fill(bg));
        }
        return theme::styled_summary_banner_line(line);
    }
    if *in_device_table && !trimmed.is_empty() {
        let bg = theme::bg_row(idx);
        let mut tokens: Vec<(usize, usize, bool)> = Vec::new();
        let bytes = line.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let is_space = bytes[pos] == b' ';
            let start = pos;
            while pos < bytes.len() && (bytes[pos] == b' ') == is_space {
                pos += 1;
            }
            tokens.push((start, pos, is_space));
        }
        let mut spans = Vec::with_capacity(tokens.len());
        let mut word_idx = 0usize;
        for (t_i, &(start, end, is_space)) in tokens.iter().enumerate() {
            let slice = &line[start..end];
            if is_space {
                spans.push(Span::styled(slice.to_string(), theme::bg_fill(bg)));
                continue;
            }
            let next_word = tokens[t_i + 1..]
                .iter()
                .find(|(_, _, sp)| !*sp)
                .map(|&(s, e, _)| &line[s..e]);
            let prev_word = tokens[..t_i]
                .iter()
                .rev()
                .find(|(_, _, sp)| !*sp)
                .map(|&(s, e, _)| &line[s..e]);
            let is_last_word = next_word.is_none();

            let st = if word_idx == 0 {
                theme::bold(theme::fg_bright(), bg)
            } else if slice == "healthy" {
                theme::bold(theme::fg_green(), bg)
            } else if slice == "down" || slice == "unhealthy" || slice == "offline" {
                theme::bold(theme::fg_red(), bg)
            } else if slice == "remote" {
                theme::muted(bg)
            } else if slice == "spillover" {
                theme::style(theme::fg_amber(), bg)
            } else if slice == "-" {
                theme::dim(bg)
            } else if slice == "+ext" || slice == "ext" || (prev_word == Some("ext") && slice.ends_with('c')) {
                theme::bold(theme::fg_amber(), bg)
            } else if next_word == Some("GiB") || next_word == Some("MiB") {
                let gb = if next_word == Some("MiB") {
                    slice.parse::<f64>().unwrap_or(0.0) / 1024.0
                } else {
                    slice.parse::<f64>().unwrap_or(99.0)
                };
                if gb < 8.0 {
                    theme::bold(theme::fg_red(), bg)
                } else if gb < 24.0 {
                    theme::bold(theme::fg_amber(), bg)
                } else {
                    theme::style(theme::fg_text(), bg)
                }
            } else if slice == "GiB" || slice == "MiB" {
                theme::muted(bg)
            } else if slice.contains('/') {
                if let Some((a, b)) = slice.split_once('/') {
                    if slice.contains('+') {
                        let used: u64 = a.split('+').filter_map(|n| n.parse::<u64>().ok()).sum();
                        let cap: u64 = b.parse().unwrap_or(0);
                        if cap > 0 && used >= cap {
                            theme::bold(theme::fg_amber(), bg)
                        } else {
                            theme::style(theme::fg_text(), bg)
                        }
                    } else if a.contains('.') && b.contains('.') {
                        let load1: f64 = a.parse().unwrap_or(0.0);
                        if load1 >= 30.0 {
                            theme::bold(theme::fg_red(), bg)
                        } else if load1 >= 14.0 {
                            theme::bold(theme::fg_amber(), bg)
                        } else {
                            theme::style(theme::fg_text(), bg)
                        }
                    } else if word_idx == 3 {
                        let u: u64 = a.parse().unwrap_or(0);
                        let c: u64 = b.parse().unwrap_or(0);
                        if c > 0 && u >= c {
                            theme::bold(theme::fg_amber(), bg)
                        } else if u == 0 {
                            theme::muted(bg)
                        } else {
                            theme::style(theme::fg_text(), bg)
                        }
                    } else if is_last_word {
                        let e1: u64 = a.parse().unwrap_or(0);
                        let e2: u64 = b.parse().unwrap_or(0);
                        if e1 + e2 > 0 {
                            theme::style(theme::fg_red(), bg)
                        } else {
                            theme::dim(bg)
                        }
                    } else {
                        theme::muted(bg)
                    }
                } else {
                    theme::style(theme::fg_text(), bg)
                }
            } else if slice.ends_with('s')
                || crate::duration_fmt::parse_compact_secs(slice).is_some()
            {
                theme::muted(bg)
            } else {
                theme::style(theme::fg_text(), bg)
            };
            spans.push(Span::styled(slice.to_string(), st));
            word_idx += 1;
        }
        return Line::from(spans).style(theme::bg_fill(bg));
    }
    if trimmed.is_empty() {
        return Line::default().style(theme::bg_fill(theme::bg_canvas()));
    }
    theme::styled_summary_banner_line(line)
}

fn plugin_cell_style(
    title: &str,
    cell: &str,
    bg: Color,
    is_claim: bool,
    is_running: bool,
    is_quiet_done: bool,
) -> Style {
    let trimmed = cell.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return theme::dim(bg);
    }
    let col = title.trim().to_ascii_uppercase();
    if col == "STATE" {
        if is_claim && trimmed.eq_ignore_ascii_case("waiting") {
            return theme::dim(bg);
        }
        if !is_claim && trimmed.eq_ignore_ascii_case("queued") {
            return theme::bold(theme::fg_cyan(), bg);
        }
        return theme::state_style(trimmed, bg);
    }
    if is_claim {
        return if col == "RAM" {
            theme::muted(bg)
        } else {
            theme::dim(bg)
        };
    }
    if is_quiet_done {
        return match col.as_str() {
            "DEVICE" | "LABEL / TARGET" | "LABEL" | "TARGET" => theme::muted(bg),
            _ => theme::dim(bg),
        };
    }
    match col.as_str() {
        "ID" | "SOURCE" | "TYPE" | "KIND" => theme::muted(bg),
        "DEVICE" | "BACKEND" | "HOST" | "RAM" => theme::style(theme::fg_text(), bg),
        "PRIO" => {
            if trimmed == "0" {
                theme::dim(bg)
            } else if trimmed.starts_with('-') {
                theme::bold(theme::fg_amber(), bg)
            } else {
                theme::muted(bg)
            }
        }
        "ELAPSED" | "DUR" => {
            if is_running {
                theme::style(theme::fg_text(), bg)
            } else {
                theme::muted(bg)
            }
        }
        "LABEL / TARGET" | "LABEL" | "TARGET" => {
            if is_running {
                theme::bold(theme::fg_bright(), bg)
            } else {
                theme::style(theme::fg_text(), bg)
            }
        }
        _ => theme::style(theme::fg_text(), bg),
    }
}

/// Renders an arbitrary `PluginTabView` into the standard `LiveFrame` layout so every plugin tab
/// (including the built-in Compile Queue tab) shares the exact same non-scrolling top panel,
/// styled header, pinned running rows, separator, and 2D-scrollable body.
pub fn plugin_tab_frame(tab: &PluginTabView) -> LiveFrame {
    let panel: Vec<String> = tab.panel.iter().map(|l| printable(l)).collect();
    let mut in_device_table = false;
    let panel_styled: Vec<Line<'static>> = panel
        .iter()
        .enumerate()
        .map(|(i, l)| style_plugin_panel_line(l, i, &mut in_device_table))
        .collect();

    let col_count = tab.columns.len();
    let (header, header_styled, running_rows, running_styled, mut body_rows, mut body_styled) =
        if col_count == 0 {
            (
                String::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let headers: Vec<String> = tab
                .columns
                .iter()
                .map(|c| printable(&c.title))
                .collect();
            let sanitize = |rows: &[Vec<String>]| -> Vec<Vec<String>> {
                rows.iter()
                    .map(|r| {
                        (0..col_count)
                            .map(|idx| r.get(idx).map(|s| printable(s)).unwrap_or_default())
                            .collect()
                    })
                    .collect()
            };
            let run_clean = sanitize(&tab.running_rows);
            let body_clean = sanitize(&tab.body_rows);
            let widths: Vec<usize> = (0..col_count)
                .map(|col| {
                    std::iter::once(&headers)
                        .chain(&run_clean)
                        .chain(&body_clean)
                        .map(|row| width(&row[col]))
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            let last = col_count - 1;
            let format_row = |row: &[String]| -> String {
                row.iter()
                    .zip(&tab.columns)
                    .zip(&widths)
                    .enumerate()
                    .map(|(idx, ((cell, col), col_w))| {
                        let pad = " ".repeat(col_w.saturating_sub(width(cell)));
                        match (col.align, idx == last) {
                            (PluginAlign::Left, true) => cell.clone(),
                            (PluginAlign::Left, false) => format!("{cell}{pad}"),
                            (PluginAlign::Right, _) => format!("{pad}{cell}"),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("  ")
                    .trim_end()
                    .to_string()
            };

            let hdr_bg = theme::bg_table_hdr();
            let hdr_st = theme::table_header_style(hdr_bg);
            let mut h_spans = Vec::with_capacity(col_count * 2);
            for (idx, ((title, col), col_w)) in
                headers.iter().zip(&tab.columns).zip(&widths).enumerate()
            {
                if idx > 0 {
                    h_spans.push(Span::styled("  ", hdr_st));
                }
                let pad = " ".repeat(col_w.saturating_sub(width(title)));
                let txt = match (col.align, idx == last) {
                    (PluginAlign::Left, true) => title.clone(),
                    (PluginAlign::Left, false) => format!("{title}{pad}"),
                    (PluginAlign::Right, _) => format!("{pad}{title}"),
                };
                h_spans.push(Span::styled(txt, hdr_st));
            }
            let header_styled = Some(Line::from(h_spans).style(hdr_st));

            let src_idx = headers
                .iter()
                .position(|h| h.eq_ignore_ascii_case("SOURCE"));
            let state_idx = headers
                .iter()
                .position(|h| h.eq_ignore_ascii_case("STATE"));

            let style_row = |row: &[String], row_idx: usize, is_running: bool| -> Line<'static> {
                let is_claim = src_idx
                    .and_then(|i| row.get(i))
                    .is_some_and(|s| s.eq_ignore_ascii_case("claim"));
                let state_s = state_idx
                    .and_then(|i| row.get(i))
                    .map(String::as_str)
                    .unwrap_or("");
                let is_quiet_done = !is_running && theme::is_quiet_finished_state(state_s);
                let is_failed = !is_running && theme::is_failure_state(state_s);
                let bg = if is_claim {
                    theme::bg_claim(row_idx)
                } else if is_running {
                    theme::bg_running(row_idx)
                } else if is_failed {
                    theme::bg_fail_row(row_idx)
                } else if is_quiet_done {
                    theme::bg_finished(row_idx)
                } else {
                    theme::bg_row(row_idx)
                };
                let mut r_spans = Vec::with_capacity(col_count * 2);
                for (idx, ((cell, col), col_w)) in
                    row.iter().zip(&tab.columns).zip(&widths).enumerate()
                {
                    if idx > 0 {
                        r_spans.push(Span::styled("  ", theme::bg_fill(bg)));
                    }
                    let pad = " ".repeat(col_w.saturating_sub(width(cell)));
                    let txt = match (col.align, idx == last) {
                        (PluginAlign::Left, true) => cell.clone(),
                        (PluginAlign::Left, false) => format!("{cell}{pad}"),
                        (PluginAlign::Right, _) => format!("{pad}{cell}"),
                    };
                    let st = plugin_cell_style(
                        &headers[idx],
                        cell,
                        bg,
                        is_claim,
                        is_running,
                        is_quiet_done,
                    );
                    r_spans.push(Span::styled(txt, st));
                }
                Line::from(r_spans).style(theme::bg_fill(bg))
            };

            let run_styled: Vec<Line<'static>> = run_clean
                .iter()
                .enumerate()
                .map(|(i, r)| style_row(r, i, true))
                .collect();
            let body_styled: Vec<Line<'static>> = body_clean
                .iter()
                .enumerate()
                .map(|(i, r)| style_row(r, i, false))
                .collect();

            (
                format_row(&headers),
                header_styled,
                run_clean.iter().map(|r| format_row(r)).collect(),
                run_styled,
                body_clean.iter().map(|r| format_row(r)).collect(),
                body_styled,
            )
        };
    let running_keys = vec![RowKey::Plugin; running_rows.len()];
    for w in &tab.warnings {
        let clean = printable(w);
        body_styled.push(theme::warn_banner("WARN", &clean));
        body_rows.push(clean);
    }
    let body_keys = vec![RowKey::Plugin; body_rows.len()];
    let table_w = std::iter::once(&header)
        .chain(&running_rows)
        .chain(&body_rows)
        .map(|l| width(&printable_cow(l)))
        .max()
        .unwrap_or(0);
    let separator = if running_rows.is_empty() {
        String::new()
    } else {
        "-".repeat(table_w.max(80))
    };
    LiveFrame {
        panel,
        panel_styled,
        panel_tooltips: Vec::new(),
        header,
        header_styled,
        column_spans: Vec::new(),
        running_rows,
        running_styled,
        running_keys,
        separator,
        body_rows,
        body_styled,
        body_keys,
        table_width: table_w,
    }
}

/// Resolves a terminal mouse position `(col, row)` over a rendered plugin tab into its
/// row-level hover [`Tooltip`], matching `rentals_view::hover_tooltip` geometry via
/// `LiveLayout::compute_with_tabs`.
#[allow(clippy::too_many_arguments)]
pub fn plugin_tab_hover_tooltip(
    tab: &PluginTabView,
    frame: &LiveFrame,
    window: crate::live::Window,
    rows: usize,
    tab_bar_rows: usize,
    _col: u16,
    row: u16,
) -> Option<Tooltip> {
    let layout = crate::live::LiveLayout::compute_with_tabs(frame, rows, tab_bar_rows);
    let y = usize::from(row);
    let usable_end = rows.saturating_sub(1);
    if y >= usable_end || y < tab_bar_rows {
        return None;
    }
    let table_start = layout.header_y + layout.header_rows;
    if y < table_start {
        return None;
    }
    let tip = if layout.pin_running {
        let run_end = table_start + frame.running_rows.len();
        if y < run_end {
            tab.running_tooltips.get(y - table_start)?.as_ref()?
        } else {
            let body_start = table_start + layout.pinned_rows;
            if y < body_start {
                return None; // dashed separator
            }
            tab.body_tooltips.get(window.top + (y - body_start))?.as_ref()?
        }
    } else {
        let combined_idx = window.top + (y - table_start);
        let run_len = frame.running_rows.len();
        let sep_len = usize::from(!frame.separator.is_empty());
        if combined_idx < run_len {
            tab.running_tooltips.get(combined_idx)?.as_ref()?
        } else if sep_len > 0 && combined_idx == run_len {
            return None; // dashed separator
        } else {
            tab.body_tooltips.get(combined_idx - run_len - sep_len)?.as_ref()?
        }
    };
    if tip.lines.is_empty() && tip.title.is_none() {
        return None;
    }
    Some(Tooltip {
        title: tip.title.as_deref().map(printable),
        lines: tip.lines.iter().map(|l| printable(l)).collect(),
        wrap: tip.wrap,
    })
}

pub fn panel(s: &Status) -> Vec<String> {
    let ctx = GpuDisplayContext::from_status(s, s.local_machine_alias.as_deref());
    let mut lines = ctx.render_panel(s);
    if let Some(drain) = &s.restart_drain {
        let status_word = if drain.ready {
            "READY TO RESTART"
        } else {
            "DRAINING"
        };
        let left = (drain.deadline - now_unix()).max(0.0);
        let mut msg = format!(
            "RESTART DRAIN [{status_word}]: {} (active: {}, checkpointed: {}, saved queued: {}",
            printable(&drain.reason),
            drain.active_jobs_remaining,
            drain.checkpointed_jobs,
            drain.saved_queued_jobs
        );
        if !drain.ready {
            msg.push_str(&format!(", deadline in {left:.0}s"));
        }
        msg.push(')');
        lines.push(msg);
    }
    if !s.pending_work.is_empty() {
        let total = s.pending_work.len();
        let ready = s
            .pending_work
            .iter()
            .filter(|w| w.status == crate::protocol::PendingWorkStatus::ReadyToLaunch)
            .count();
        let ckpts = s
            .pending_work
            .iter()
            .filter(|w| w.checkpoint_path.is_some())
            .count();
        lines.push(format!(
            "Pending (disk): {total} item(s) ({ready} ready, {ckpts} checkpointed) — run `gpu-run pending` or `gpu-run resume --all`"
        ));
    }
    lines
}

/// Each GPU usage contract warning of the viewer's jobs `listing` lists.
fn warnings(s: &Status, listing: Listing) -> Vec<String> {
    listed(s, listing)
        .into_iter()
        .flat_map(|j| j.warnings(&format!("{} ({})", what(j), j.id)))
        .map(|warning| printable(&warning))
        .collect()
}

/// `gpu-run status`: the summary, the serving line, NInfer's last error, the GPU panel, the job table and the
/// jobs' contract warnings.
pub fn snapshot(s: &Status, show_command: bool) -> Vec<String> {
    let mut lines = vec![printable(&s.summary), printable(&serving(s))];
    lines.extend(
        s.ninfer_error
            .iter()
            .map(|e| printable(&format!("NInfer last error: {e}"))),
    );
    lines.extend(panel(s));
    lines.extend(jobs(s, show_command, Listing::Recent));
    lines.extend(warnings(s, Listing::Recent));
    lines
}

/// Structured live view frame rendered from a `Status` and `LivePrefs`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveFrame {
    /// Non-horizontally-scrolling top block (serving lines when serving + GPU card + active processes).
    pub panel: Vec<String>,
    /// Rich styled lines matching `panel` 1:1 when populated for `status --live`.
    pub panel_styled: Vec<Line<'static>>,
    /// Optional per-row hover tooltips matching `panel` 1:1 when populated for `status --live`.
    pub panel_tooltips: Vec<Option<Tooltip>>,
    /// Table header line (scrolls horizontally with the table).
    pub header: String,
    /// Rich styled header line matching `header` column layout.
    pub header_styled: Option<Line<'static>>,
    /// Display-column spans `(ColId, start_col, end_col)` in `header` for mouse drag-reordering and hover.
    pub column_spans: Vec<(ColId, usize, usize)>,
    /// Currently running/stopping job rows (pinned above `separator` when >= 8 scrolled rows fit).
    pub running_rows: Vec<String>,
    /// Rich styled lines matching `running_rows` 1:1.
    pub running_styled: Vec<Line<'static>>,
    /// Row keys matching `running_rows` 1:1.
    pub running_keys: Vec<RowKey>,
    /// Dashed line separating running rows from non-running rows (empty if `running_rows` is empty).
    pub separator: String,
    /// Queued and finished job rows plus contract warnings.
    pub body_rows: Vec<String>,
    /// Rich styled lines matching `body_rows` 1:1.
    pub body_styled: Vec<Line<'static>>,
    /// Row keys matching `body_rows` 1:1.
    pub body_keys: Vec<RowKey>,
    /// Cached widest table line's display width (computed once at frame build; 0 falls back to scanning).
    pub table_width: usize,
}

impl LiveFrame {
    /// Widest table line's display width (panel never scrolls horizontally, so excluded).
    pub fn table_width(&self) -> usize {
        if self.table_width > 0 {
            return self.table_width;
        }
        std::iter::once(&self.header)
            .chain(&self.running_rows)
            .chain(&self.body_rows)
            .map(|line| width(&printable_cow(line)))
            .max()
            .unwrap_or(0)
    }

    /// Resolves a table-relative display column `x` (i.e. `screen_col + left`) to the nearest column (used for drag).
    pub fn column_at(&self, x: usize) -> Option<ColId> {
        if self.column_spans.is_empty() {
            return None;
        }
        for &(id, start, end) in &self.column_spans {
            if x >= start && x <= end + 1 {
                return Some(id);
            }
        }
        if x < self.column_spans[0].1 {
            return Some(self.column_spans[0].0);
        }
        self.column_spans.last().map(|(id, _, _)| *id)
    }

    /// Resolves `x` to the exact column span containing it (returns `None` on trailing empty space).
    pub fn strict_column_at(&self, x: usize) -> Option<ColId> {
        for &(id, start, end) in &self.column_spans {
            if x >= start && x < end {
                return Some(id);
            }
        }
        None
    }
}

/// Builds styled top panel lines for `status --live` (serving banner when active, grouped
/// per-machine GPU cards + active jobs, abnormal plugin banners, restart drain, pending).
pub fn live_panel_styled(s: &Status) -> Vec<Line<'static>> {
    live_panel_styled_with_tooltips(s).0
}

/// Builds styled top panel lines alongside 1:1 hover [`Tooltip`]s for `status --live`.
pub fn live_panel_styled_with_tooltips(s: &Status) -> (Vec<Line<'static>>, Vec<Option<Tooltip>>) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut tooltips: Vec<Option<Tooltip>> = Vec::new();
    if s.serve_wanted {
        let bg = theme::bg_card();
        lines.push(
            Line::from(Span::styled(
                printable(&s.summary),
                theme::bold(theme::fg_bright(), bg),
            ))
            .style(theme::bg_fill(bg)),
        );
        tooltips.push(None);
        lines.push(
            Line::from(Span::styled(
                printable(&serving(s)),
                theme::style(theme::fg_text(), bg),
            ))
            .style(theme::bg_fill(bg)),
        );
        tooltips.push(None);
    }
    let ctx = GpuDisplayContext::from_status(s, s.local_machine_alias.as_deref());
    let (gpu_lines, gpu_tooltips) = ctx.render_live_panel_with_tooltips(s);
    lines.extend(gpu_lines);
    tooltips.extend(gpu_tooltips);
    if let Some(drain) = &s.restart_drain {
        let status_word = if drain.ready {
            "READY TO RESTART"
        } else {
            "DRAINING"
        };
        let left = (drain.deadline - now_unix()).max(0.0);
        let mut msg = format!(
            "[{status_word}]: {} (active: {}, checkpointed: {}, saved queued: {}",
            printable(&drain.reason),
            drain.active_jobs_remaining,
            drain.checkpointed_jobs,
            drain.saved_queued_jobs
        );
        if !drain.ready {
            msg.push_str(&format!(
                ", deadline in {}",
                crate::duration_fmt::compact_5(left)
            ));
        }
        msg.push(')');
        lines.push(theme::warn_banner("DRAIN", &msg));
        let mut tip_lines = vec![
            format!("status:       {status_word}"),
            format!("reason:       {}", printable(&drain.reason)),
            format!("active jobs:  {}", drain.active_jobs_remaining),
            format!("checkpointed: {}", drain.checkpointed_jobs),
            format!("saved queued: {}", drain.saved_queued_jobs),
        ];
        if !drain.ready {
            tip_lines.push(format!(
                "deadline in:  {}",
                crate::duration_fmt::detailed(left)
            ));
        }
        tooltips.push(Some(Tooltip {
            title: Some("RESTART DRAIN".into()),
            lines: tip_lines,
            wrap: false,
        }));
    }
    if !s.pending_work.is_empty() {
        let total = s.pending_work.len();
        let ready = s
            .pending_work
            .iter()
            .filter(|w| w.status == crate::protocol::PendingWorkStatus::ReadyToLaunch)
            .count();
        let ckpts = s
            .pending_work
            .iter()
            .filter(|w| w.checkpoint_path.is_some())
            .count();
        let msg = format!(
            "{total} item(s) ({ready} ready, {ckpts} checkpointed) - run `gpu-run pending` or `gpu-run resume --all`"
        );
        lines.push(theme::warn_banner("PENDING", &msg));
        tooltips.push(None);
    }
    debug_assert_eq!(lines.len(), tooltips.len());
    (lines, tooltips)
}

/// Builds a `LiveFrame` for `gpu-run status --live` using `prefs`.
pub fn live_frame(s: &Status, show_command: bool, prefs: &LivePrefs) -> LiveFrame {
    let (panel_styled, panel_tooltips) = live_panel_styled_with_tooltips(s);
    let panel_lines: Vec<String> = panel_styled.iter().map(theme::line_plain_text).collect();
    let (mut table_lines, mut table_styled, column_spans, running_count, mut row_keys) =
        build_jobs_table_styled(s, show_command, Listing::Whole, prefs, true);
    let header = if table_lines.is_empty() {
        String::new()
    } else {
        table_lines.remove(0)
    };
    let header_styled = if table_styled.is_empty() {
        None
    } else {
        Some(table_styled.remove(0))
    };
    let split = running_count.min(table_lines.len());
    let running_rows: Vec<String> = table_lines.drain(..split).collect();
    let running_styled: Vec<Line<'static>> = table_styled
        .drain(..split.min(table_styled.len()))
        .collect();
    let running_keys: Vec<RowKey> = row_keys.drain(..split.min(row_keys.len())).collect();
    let mut body_rows = table_lines;
    let mut body_styled = table_styled;
    let mut body_keys = row_keys;
    let warn_lines = warnings(s, Listing::Whole);
    for w in &warn_lines {
        body_styled.push(theme::warn_banner("WARN", w));
    }
    body_keys.extend(std::iter::repeat_n(RowKey::Warning, warn_lines.len()));
    body_rows.extend(warn_lines);
    let table_w = std::iter::once(&header)
        .chain(&running_rows)
        .chain(&body_rows)
        .map(|l| width(&printable_cow(l)))
        .max()
        .unwrap_or(0);
    let separator = if running_rows.is_empty() {
        String::new()
    } else {
        "-".repeat(table_w.max(80))
    };
    LiveFrame {
        panel: panel_lines,
        panel_styled,
        panel_tooltips,
        header,
        header_styled,
        column_spans,
        running_rows,
        running_styled,
        running_keys,
        separator,
        body_rows,
        body_styled,
        body_keys,
        table_width: table_w,
    }
}

/// Tooltip when hovering an abbreviated column header in short mode.
pub fn header_tooltip(col: &ColumnPref) -> Option<Tooltip> {
    if !col.short {
        return None;
    }
    let full = col.id.display_label();
    let short = col.id.short_title();
    if full == short {
        return None;
    }
    Some(Tooltip {
        title: None,
        lines: vec![full.to_string()],
        wrap: false,
    })
}

fn figure_lines(fig: &crate::protocol::Figure, unit: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let fmt = |v: f64| format!("{v:.1}{unit}");
    if let Some(m) = fig.mean {
        lines.push(format!("mean:   {}", fmt(m)));
    }
    if let Some(p10) = fig.p10 {
        lines.push(format!("p10:    {}", fmt(p10)));
    }
    if let Some(med) = fig.median {
        lines.push(format!("median: {}", fmt(med)));
    }
    if let Some(p90) = fig.p90 {
        lines.push(format!("p90:    {}", fmt(p90)));
    }
    if let Some(p99) = fig.p99 {
        lines.push(format!("p99:    {}", fmt(p99)));
    }
    lines.push(format!("peak:   {}", fmt(fig.peak)));
    lines
}

fn format_bytes_exact(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!(
            "{:.2} GiB ({} MiB)",
            bytes as f64 / (1u64 << 30) as f64,
            bytes >> 20
        )
    } else {
        format!("{} MiB", bytes >> 20)
    }
}

/// Computes a hover tooltip for the cell at `(row, col_id)` in `status`, or `None` when nothing extra is needed.
pub fn cell_tooltip(
    s: &Status,
    show_command: bool,
    prefs: &LivePrefs,
    row: &RowKey,
    col_id: ColId,
) -> Option<Tooltip> {
    let col = prefs.columns.iter().find(|c| c.id == col_id)?;
    let short = col.short;
    match row {
        RowKey::Warning | RowKey::Plugin => None,
        RowKey::Ninfer(_) => match col_id {
            ColId::Name if short => Some(Tooltip {
                title: Some("NAME".into()),
                lines: vec!["NInfer (local model)".into()],
                wrap: true,
            }),
            ColId::State if short => Some(Tooltip {
                title: Some("STATE".into()),
                lines: vec!["waiting (NInfer local model)".into()],
                wrap: false,
            }),
            _ => None,
        },
        RowKey::Other(handle) => {
            let j = s.other_jobs.iter().find(|o| &o.handle == handle)?;
            match col_id {
                ColId::State if short => {
                    let full = j.state.as_str();
                    (state_short(full) != full).then(|| Tooltip {
                        title: Some("STATE".into()),
                        lines: vec![full.to_string()],
                        wrap: false,
                    })
                }
                ColId::Mode if short => Some(Tooltip {
                    title: Some("MODE".into()),
                    lines: vec![j.mode.as_str().to_string()],
                    wrap: false,
                }),
                ColId::Coop if short => Some(Tooltip {
                    title: Some("COOP".into()),
                    lines: vec![if j.cooperative { "yes" } else { "no" }.into()],
                    wrap: false,
                }),
                ColId::Vram if j.vram > 0 => Some(Tooltip {
                    title: Some("VRAM".into()),
                    lines: vec![format!("reserved: {}", format_bytes_exact(j.vram))],
                    wrap: false,
                }),
                _ => None,
            }
        }
        RowKey::Own(id) => {
            let j = s.jobs.iter().find(|o| o.id == *id)?;
            let ctx = GpuDisplayContext::from_status(s, s.local_machine_alias.as_deref());
            own_cell_tooltip(j, col, show_command, &ctx)
        }
        RowKey::TurnReceipt(id, run) => {
            let j = s.jobs.iter().find(|o| o.id == *id)?;
            let r = j.turn_receipts.iter().find(|r| r.run == *run)?;
            let projected = receipt_own_job(j, r);
            match col_id {
                ColId::State => {
                    let mut lines = vec![format!("state: {} (turn {})", r.state.as_str(), r.run)];
                    if let Some(gpu) = r.assigned_gpu.as_deref() {
                        lines.push(format!("device: {gpu}"));
                    }
                    if let Some(err) = r.error.as_deref().filter(|e| !e.is_empty()) {
                        lines.push(format!("reason: {err}"));
                    }
                    Some(Tooltip {
                        title: Some("TURN RECEIPT".into()),
                        lines,
                        wrap: true,
                    })
                }
                ColId::Gpu => {
                    let mut lines = vec![format!(
                        "turn {}:      {}",
                        r.run,
                        crate::duration_fmt::detailed(r.gpu_seconds)
                    )];
                    if let Some(cum) = r.cumulative_gpu_seconds {
                        lines.push(format!(
                            "cumulative:  {}",
                            crate::duration_fmt::detailed(cum)
                        ));
                    }
                    if let Some(t) = &r.timing {
                        if t.contended_seconds > 0.0 {
                            lines.push(format!(
                                "contended:   {}",
                                crate::duration_fmt::detailed(t.contended_seconds)
                            ));
                        }
                    }
                    if let Some(tel) = &r.telemetry {
                        lines.push(format!(
                            "sampled:     {} ({} samples)",
                            crate::duration_fmt::detailed(tel.seconds),
                            tel.samples
                        ));
                    }
                    Some(Tooltip {
                        title: Some("GPU TIME".into()),
                        lines,
                        wrap: false,
                    })
                }
                _ => {
                    let ctx = GpuDisplayContext::from_status(s, s.local_machine_alias.as_deref());
                    own_cell_tooltip(&projected, col, show_command, &ctx)
                }
            }
        }
    }
}

fn own_cell_tooltip(
    j: &OwnJob,
    col: &ColumnPref,
    show_command: bool,
    ctx: &GpuDisplayContext,
) -> Option<Tooltip> {
    let short = col.short;
    if col.id == ColId::Provider {
        return Some(ctx.provider_tooltip(j));
    }
    if col.id == ColId::GpuModel {
        return Some(ctx.gpu_tooltip(j));
    }
    if col.id == ColId::Opsec {
        let lines = match &j.execution_target {
            Some(t) if t.effective_opsec() => {
                let via = if t.opsec == Some(true) {
                    "clearance: explicit (--opsec)"
                } else {
                    "clearance: inferred from runner=opsec"
                };
                vec![
                    "OpSec cleared: eligible for untrusted external GPUs".into(),
                    via.into(),
                    format!(
                        "external routing: {}",
                        if t.allow_external { "enabled" } else { "disabled" }
                    ),
                ]
            }
            Some(t) if t.opsec == Some(false) => vec![
                "OpSec explicitly disabled (--no-opsec)".into(),
                "blocked from running on untrusted external GPUs".into(),
            ],
            _ => vec![
                "Not OpSec cleared: restricted to local / trusted GPUs".into(),
                "Pass --opsec to permit moving onto untrusted rented GPUs".into(),
            ],
        };
        return Some(Tooltip {
            title: Some("OPSEC CLEARANCE".into()),
            lines,
            wrap: false,
        });
    }
    let displayed = own_cell(j, col, show_command, ctx, true)?;
    match col.id {
        ColId::Name => {
            let base = j
                .identity
                .as_ref()
                .map(|id| id.main_name.clone())
                .unwrap_or_else(|| what(j));
            let full = if show_command {
                format!("{base} / {}", command_line(&j.cmd, usize::MAX))
            } else {
                base.clone()
            };
            let mut lines = Vec::new();
            let abbreviated = full != displayed;
            if abbreviated {
                lines.push(full);
            }
            if let Some(lbl) = j.label.as_deref().filter(|l| !l.trim().is_empty()) {
                if lbl != base && !lines.iter().any(|l| l == lbl) && (abbreviated || j.identity.is_some()) {
                    lines.push(format!("label: {lbl}"));
                }
            }
            if !show_command && !j.cmd.is_empty() && abbreviated {
                lines.push(format!("cmd: {}", j.cmd.join(" ")));
            }
            if let Some(cluster) = j.cluster.as_deref() {
                if !lines.is_empty() {
                    lines.push(format!("cluster: {cluster}"));
                }
            }
            (!lines.is_empty()).then(|| Tooltip {
                title: Some("NAME".into()),
                lines,
                wrap: true,
            })
        }
        ColId::Subname => {
            let full = j.identity.as_ref()?.sub_name.as_deref()?;
            (full != displayed).then(|| Tooltip {
                title: Some("CELL / ITER".into()),
                lines: vec![full.to_string()],
                wrap: true,
            })
        }
        ColId::GitCommit => {
            let full = j.identity.as_ref()?.git_commit.as_deref()?;
            (full != displayed).then(|| Tooltip {
                title: Some("GIT COMMIT".into()),
                lines: vec![full.to_string()],
                wrap: true,
            })
        }
        ColId::GitBranch => {
            let full = j.identity.as_ref()?.git_branch.as_deref()?;
            (full != displayed).then(|| Tooltip {
                title: Some("GIT BRANCH".into()),
                lines: vec![full.to_string()],
                wrap: true,
            })
        }
        ColId::Agent => {
            let full = j
                .parent_agent_name
                .as_deref()
                .or(j.agent_name.as_deref())
                .or_else(|| {
                    j.agent_id
                        .as_deref()
                        .filter(|id| id.starts_with(crate::agent_detect::T3_PREFIX))
                })?;
            let mut lines = Vec::new();
            if full != displayed {
                lines.push(full.to_string());
            } else if j.agent_id.is_some() {
                lines.push(full.to_string());
            }
            if let Some(sub) = j.parent_agent_name.as_ref().and(j.agent_name.as_deref()) {
                lines.push(format!("subagent: {sub}"));
            }
            if let Some(aid) = j.agent_id.as_deref() {
                if aid != full {
                    lines.push(format!("id: {aid}"));
                }
            }
            (!lines.is_empty() && (full != displayed || lines.len() > 1)).then(|| Tooltip {
                title: Some("AGENT".into()),
                lines,
                wrap: true,
            })
        }
        ColId::Subagent => {
            let full = j.parent_agent_name.as_ref().and(j.agent_name.as_deref())?;
            let mut lines = vec![full.to_string()];
            if let Some(parent) = j.parent_agent_name.as_deref() {
                lines.push(format!("parent: {parent}"));
            }
            if let Some(aid) = j.agent_id.as_deref() {
                lines.push(format!("id: {aid}"));
            }
            Some(Tooltip {
                title: Some("SUBAGENT".into()),
                lines,
                wrap: true,
            })
        }
        ColId::Kind => {
            let full = j.identity.as_ref()?.kind.as_str();
            (full != displayed).then(|| Tooltip {
                title: Some("KIND".into()),
                lines: vec![full.to_string()],
                wrap: false,
            })
        }
        ColId::State => {
            let full = if j.behind_ninfer {
                Cow::Borrowed("waiting (behind NInfer)")
            } else {
                display_state(j)
            };
            let mut lines = Vec::new();
            if full.as_ref() != displayed {
                lines.push(format!("state: {full}"));
            }
            if let Some(machine) = &j.prepared_machine {
                lines.push(format!("prepared on: {machine}"));
            }
            if let Some(prep) = &j.preparation {
                if let Some(waiting) = prep.waiting.as_deref().filter(|w| !w.is_empty()) {
                    lines.push(format!("waiting: {waiting}"));
                }
            }
            if let Some(reason) = j.reason.as_deref().filter(|r| !r.is_empty()) {
                lines.push(format!("reason: {reason}"));
            }
            if let Some(blocker) = &j.blocker {
                let kind = match blocker.kind {
                    crate::protocol::BlockerKind::Ninfer => "NInfer",
                    crate::protocol::BlockerKind::ExclusiveRunning => "exclusive job running",
                    crate::protocol::BlockerKind::ExclusiveAhead => "exclusive job ahead",
                    crate::protocol::BlockerKind::VramRoom => "VRAM full",
                    crate::protocol::BlockerKind::PreparingAhead => "preparing jobs ahead",
                };
                if blocker.shares.is_empty() {
                    lines.push(format!("blocker: {kind}"));
                } else {
                    lines.push(format!("blocker: {kind} ({})", blocker.shares.join(", ")));
                }
            }
            if let Some(err) = j.error.as_deref().filter(|e| !e.is_empty()) {
                lines.push(format!("error: {err}"));
            }
            if let Some(code) = j.exit_code.filter(|&c| c != 0) {
                lines.push(format!("exit code: {code}"));
            }
            if let Some(sig) = j.signal {
                lines.push(format!("signal: {sig}"));
            }
            (!lines.is_empty()).then(|| Tooltip {
                title: Some("STATE".into()),
                lines,
                wrap: true,
            })
        }
        ColId::Mode if short => Some(Tooltip {
            title: Some("MODE".into()),
            lines: vec![match j.mode {
                Mode::Exclusive => "exclusive (sole GPU ownership)".into(),
                Mode::Shared => "shared (co-scheduled by VRAM)".into(),
            }],
            wrap: false,
        }),
        ColId::Coop if short || (j.cooperative && j.turn_secs.is_some()) => Some(Tooltip {
            title: Some("COOPERATIVE".into()),
            lines: vec![match (j.cooperative, j.turn_secs) {
                (true, Some(t)) => format!("yes (turn: {})", crate::duration_fmt::detailed(t)),
                (true, None) => "yes (cooperative)".into(),
                (false, _) => "no".into(),
            }],
            wrap: false,
        }),
        ColId::Category if short => {
            let full = j.category.as_str();
            (full != displayed).then(|| Tooltip {
                title: Some("CATEGORY".into()),
                lines: vec![full.to_string()],
                wrap: false,
            })
        }
        ColId::Queued => crate::local_time::at(j.submitted_at).map(|local| Tooltip {
            title: Some("QUEUED".into()),
            lines: vec![local.to_string()],
            wrap: false,
        }),
        ColId::Vram => {
            let mut lines = Vec::new();
            if j.vram > 0 {
                lines.push(format!("reserved: {}", format_bytes_exact(j.vram)));
            }
            if let Some(vram_fig) = j.telemetry.as_ref().and_then(|t| t.vram_mib) {
                lines.push("observed VRAM:".into());
                lines.extend(figure_lines(&vram_fig, " MiB"));
            }
            (!lines.is_empty()).then(|| Tooltip {
                title: Some("VRAM".into()),
                lines,
                wrap: false,
            })
        }
        ColId::Ram => {
            let mut lines = Vec::new();
            if let Some(used) = j.host_memory_used_bytes {
                lines.push(format!("used:     {}", format_bytes_exact(used)));
            }
            if let Some(res) = j.host_memory_bytes.filter(|&b| b > 0) {
                lines.push(format!("reserved: {}", format_bytes_exact(res)));
            }
            if let Some(cores) = j.cpu_cores {
                lines.push(format!("cpu:      {cores:.2} cores"));
            }
            (!lines.is_empty() && (short || lines.len() > 1)).then(|| Tooltip {
                title: Some("HOST RAM".into()),
                lines,
                wrap: false,
            })
        }
        ColId::Expect => j.expected_runtime_secs.map(|s| Tooltip {
            title: Some("EXPECTED RUNTIME".into()),
            lines: vec![crate::duration_fmt::detailed(s as f64)],
            wrap: false,
        }),
        ColId::Prep => {
            let total = prep_seconds(j)?;
            let mut lines = vec![format!(
                "total prep: {}",
                crate::duration_fmt::detailed(total)
            )];
            if let Some(machine) = &j.prepared_machine {
                lines.push(format!("machine:    {machine}"));
            }
            if let Some(p) = &j.preparation {
                if let Some(told) = p.told_at {
                    let end = p
                        .ready_at
                        .or(j.finished_at)
                        .unwrap_or_else(crate::protocol::now_unix);
                    lines.push(format!(
                        "host prep:  {}",
                        crate::duration_fmt::detailed((end - told).max(0.0))
                    ));
                }
            }
            if let Some(t) = &j.timing {
                if t.preparation_seconds > 0.0 {
                    lines.push(format!(
                        "gpu init:   {}",
                        crate::duration_fmt::detailed(t.preparation_seconds)
                    ));
                }
            }
            Some(Tooltip {
                title: Some("PREPARATION".into()),
                lines,
                wrap: false,
            })
        }
        ColId::Gpu => {
            let t = j.timing.as_ref()?;
            let mut lines = vec![format!(
                "gpu grant:   {}",
                crate::duration_fmt::detailed(t.gpu_seconds)
            )];
            if t.contended_seconds > 0.0 {
                lines.push(format!(
                    "contended:   {}",
                    crate::duration_fmt::detailed(t.contended_seconds)
                ));
            }
            if let Some(tel) = &j.telemetry {
                lines.push(format!(
                    "sampled:     {} ({} samples)",
                    crate::duration_fmt::detailed(tel.seconds),
                    tel.samples
                ));
            }
            Some(Tooltip {
                title: Some("GPU TIME".into()),
                lines,
                wrap: false,
            })
        }
        ColId::NoVram => j.timing.as_ref().map(|t| Tooltip {
            title: Some("NO-VRAM".into()),
            lines: vec![format!(
                "{} without VRAM",
                crate::duration_fmt::detailed(t.no_vram_seconds)
            )],
            wrap: false,
        }),
        ColId::NoUtil => j.timing.as_ref().map(|t| Tooltip {
            title: Some("NO-UTIL".into()),
            lines: vec![format!(
                "{} without utilisation",
                crate::duration_fmt::detailed(t.no_utilisation_seconds)
            )],
            wrap: false,
        }),
        ColId::Util => {
            let tel = j.telemetry.as_ref()?;
            let fig = tel.process_sm_utilization?;
            let mut lines = figure_lines(&fig, " %");
            if let Some(card_sm) = tel.gpu_utilization.and_then(|f| f.mean) {
                lines.push(format!("card SM mean: {card_sm:.1} %"));
            }
            if let Some(clk) = tel.sm_clock_mhz.and_then(|f| f.mean) {
                lines.push(format!("SM clock:     {clk:.0} MHz"));
            }
            lines.push(format!(
                "samples:      {} ({})",
                tel.samples,
                crate::duration_fmt::detailed(tel.seconds)
            ));
            Some(Tooltip {
                title: Some("SM UTILISATION".into()),
                lines,
                wrap: false,
            })
        }
        ColId::Power => {
            let tel = j.telemetry.as_ref()?;
            let fig = tel.power_watts?;
            let mut lines = figure_lines(&fig, " W");
            if let Some(cap) = tel.power_limit_watts.and_then(|f| f.mean) {
                lines.push(format!("cap:    {cap:.0} W"));
            }
            if let Some(e) = tel.energy {
                lines.push(format!("energy: {:.1} kJ", e.joules / 1000.0));
            }
            if let Some(temp) = tel.temperature_celsius {
                if let Some(m) = temp.mean {
                    lines.push(format!("temp:   {m:.0} C (peak {:.0} C)", temp.peak));
                }
            }
            Some(Tooltip {
                title: Some("POWER".into()),
                lines,
                wrap: false,
            })
        }
        ColId::MemCtrl => {
            let tel = j.telemetry.as_ref()?;
            let fig = tel.process_memory_utilization?;
            let mut lines = figure_lines(&fig, " %");
            if let Some(card_mem) = tel.memory_utilization.and_then(|f| f.mean) {
                lines.push(format!("card mem mean: {card_mem:.1} %"));
            }
            Some(Tooltip {
                title: Some("MEMORY CONTROLLER".into()),
                lines,
                wrap: false,
            })
        }
        ColId::PowerLimited => throttle_tooltip(j, ThrottleCause::Power, "POWER-LIMITED"),
        ColId::HeatLimited => throttle_tooltip(j, ThrottleCause::Heat, "HEAT-LIMITED"),
        ColId::HwSlowdown => throttle_tooltip(j, ThrottleCause::Hardware, "HW-SLOWDOWN"),
        ColId::Shared => {
            let tel = j.telemetry.as_ref()?;
            let pct = if tel.seconds > 0.0 {
                100.0 * tel.shared_seconds / tel.seconds
            } else {
                0.0
            };
            Some(Tooltip {
                title: Some("SHARED TIME".into()),
                lines: vec![
                    format!(
                        "shared: {} / {} ({pct:.1} %)",
                        crate::duration_fmt::detailed(tel.shared_seconds),
                        crate::duration_fmt::detailed(tel.seconds)
                    ),
                    "time another GPU process computed alongside this job".into(),
                ],
                wrap: false,
            })
        }
        _ => None,
    }
}

fn throttle_tooltip(j: &OwnJob, cause: ThrottleCause, title: &str) -> Option<Tooltip> {
    let tel = j.telemetry.as_ref()?;
    if tel.seconds <= 0.0 {
        return None;
    }
    let secs = tel.throttled(cause);
    let pct = 100.0 * secs / tel.seconds;
    let mut lines = vec![format!(
        "{pct:.1} % ({} / {})",
        crate::duration_fmt::detailed(secs),
        crate::duration_fmt::detailed(tel.seconds)
    )];
    if cause == ThrottleCause::Heat {
        if let Some(temp) = tel.temperature_celsius {
            if let Some(m) = temp.mean {
                lines.push(format!("temp mean: {m:.1} C, peak: {:.0} C", temp.peak));
            }
        }
    }
    for (reason, r_secs) in &tel.throttle_seconds {
        if *r_secs > 0.0 {
            lines.push(format!(
                "{reason}: {}",
                crate::duration_fmt::detailed(*r_secs)
            ));
        }
    }
    Some(Tooltip {
        title: Some(title.into()),
        lines,
        wrap: false,
    })
}

/// Compatibility helper returning a flat `Page` (used by unit tests).
pub fn live(s: &Status, show_command: bool) -> Page {
    let frame = live_frame(s, show_command, &LivePrefs::default());
    let mut fixed = frame.panel;
    fixed.push(frame.header);
    let mut scrolled = frame.running_rows;
    scrolled.extend(frame.body_rows);
    Page { fixed, scrolled }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{own, status};
    use crate::protocol::{
        format_machine_id, Card, Figure, GpuProcess, HostMemory, JobIdentity, JobTelemetry,
        JobTiming, LineEntry, OtherJob, Telemetry,
    };
    use std::collections::BTreeMap;

    fn card() -> Telemetry {
        Telemetry::Read(Card {
            name: "NVIDIA GeForce RTX 5090".into(),
            power_draw: 598.4,
            power_limit: 600.0,
            temperature: 75,
            utilization: 100,
            memory_used_mib: 18289,
            memory_total_mib: 32607,
            ..Card::default()
        })
    }

    fn with_card(mut s: Status) -> Status {
        s.card = card();
        s
    }

    #[test]
    fn a_table_sizes_each_column_to_its_contents_and_leaves_missing_cells_empty() {
        let mut table = Table::new(&[
            ("ID", Align::Right),
            ("STATE", Align::Left),
            ("NAME", Align::Left),
        ]);
        table.row(vec![
            Some("7".into()),
            Some("running".into()),
            Some("a very long job name".into()),
        ]);
        table.row(vec![Some("12345".into()), None, None]);
        assert_eq!(
            table.lines(),
            [
                "   ID  STATE    NAME",
                "    7  running  a very long job name",
                "12345"
            ]
        );
    }

    #[test]
    fn every_job_is_one_row_finished_running_then_waiting_in_line_order() {
        let mut done = own(1, JobState::Done);
        done.exit_code = Some(0);
        let mut running = own(2, JobState::Running);
        running.label = Some("training".into());
        let mut queued = own(3, JobState::Queued);
        queued.position = Some(2);
        let other = OtherJob {
            handle: "n7".into(),
            state: JobState::Queued,
            position: Some(1),
            mode: Mode::Shared,
            vram: 4 << 30,
            cooperative: true,
            priority: 0,
            max_priority: None,
        };
        let mut s = status(vec![queued, done, running], vec![other]);
        s.line = vec![LineEntry {
            position: 3,
            kind: LineKind::Ninfer,
            job: None,
            priority: 0,
            max_priority: None,
        }];
        let lines = jobs(&s, false, Listing::Recent);
        let ids: Vec<&str> = lines[1..]
            .iter()
            .map(|line| line.split_whitespace().next().unwrap_or(""))
            .collect();
        assert_eq!(ids, ["1", "2", "n7", "3", "waiting"]);
        assert!(lines.iter().all(|line| !line.contains(" - ")), "{lines:#?}");
        assert!(lines[2].ends_with("training"), "{}", lines[2]);
        assert!(lines[5].ends_with("NInfer (local model)"), "{}", lines[5]);
        assert!(
            lines[3].trim_end().ends_with("yes"),
            "the other side's row ends at its last known cell: {}",
            lines[3]
        );
    }

    #[test]
    fn the_serving_details_show_only_while_serving() {
        let mut s = status(Vec::new(), Vec::new());
        s.host_cache_current_mib = Some(16384);
        s.serve.profile_current = Some("mtp".into());
        assert_eq!(serving(&s), "serving: off, GPU owner: queue");
        s.serve_wanted = true;
        s.owner = "ninfer".into();
        assert_eq!(
            serving(&s),
            "serving: on, GPU owner: ninfer, profile: mtp, host cache: 16384 MiB"
        );
    }

    #[test]
    fn the_panel_lists_the_viewers_gpu_processes_and_one_other_row() {
        let mut job = own(5, JobState::Running);
        job.label = Some("bench".into());
        job.expected_runtime_secs = Some(600);
        job.timing = Some(JobTiming {
            gpu_seconds: 412.4,
            ..JobTiming::default()
        });
        job.host_memory_used_bytes = Some((42u64 << 30) / 10);
        job.cpu_cores = Some(1.5);
        job.gpu_processes = vec![
            GpuProcess {
                pid: 633362,
                memory_mib: Some(17958),
                ram_mib: Some(2048),
                cpu_cores: Some(1.0),
            },
            GpuProcess {
                pid: 633400,
                memory_mib: None,
                ram_mib: None,
                cpu_cores: None,
            },
        ];
        let mut s = with_card(status(vec![job], Vec::new()));
        s.local_machine_alias = Some("papa".into());
        s.host_memory = Some(HostMemory {
            used_mib: 30 * 1024,
            total_mib: 91 * 1024,
        });
        let lines = panel(&s);
        assert!(lines[0].starts_with("MACHINE") && lines[0].contains("HOST RAM"), "{lines:#?}");
        assert!(lines[1].starts_with("papa") && lines[1].contains("30.0 /  91.0 GiB"), "{lines:#?}");
        assert!(lines[2].starts_with("GPU") && lines[2].contains("MODEL") && lines[2].contains("VRAM"), "{lines:#?}");
        assert!(lines[3].starts_with("papa:0") && lines[3].contains("RTX 5090") && lines[3].contains("598/600 W"), "{lines:#?}");
        assert!(lines[4].contains("PID") && lines[4].contains("GPU/REQ") && lines[4].contains("NAME"), "{lines:#?}");
        assert!(lines[5].contains("633362") && lines[5].contains("17958 MiB") && lines[5].contains("412/600 s") && lines[5].contains("bench (5)"), "{lines:#?}");
        assert!(lines[6].contains("633400") && lines[6].contains("4.2 GiB") && lines[6].contains("bench (5)"), "{lines:#?}");
        assert!(lines[7].contains("other") && lines[7].contains("331 MiB"), "{lines:#?}");
        assert_eq!(lines.len(), 8, "unified machine + gpu + processes + other only: {lines:#?}");
        s.card = Telemetry::Unavailable {
            error: "NVML: driver not loaded".into(),
        };
        let unavail = panel(&s).join("\n");
        assert!(unavail.contains("papa:0") && unavail.contains("unanswered") && unavail.contains("NVML: driver not loaded"), "{unavail}");
    }

    #[test]
    fn each_job_row_carries_its_own_telemetry_use_and_power_before_its_name_the_rest_after() {
        let figure = |mean, p90, peak| {
            Some(Figure {
                mean: Some(mean),
                p10: None,
                median: None,
                p90: Some(p90),
                p99: None,
                peak,
            })
        };
        let mut running = own(5, JobState::Running);
        running.label = Some("teacher".into());
        running.telemetry = Some(JobTelemetry {
            seconds: 200.0,
            samples: 2001,
            power_watts: figure(487.2, 561.0, 575.1),
            process_sm_utilization: figure(92.4, 99.0, 100.0),
            process_memory_utilization: figure(60.0, 79.0, 87.0),
            throttle_cause_seconds: BTreeMap::from([("power".into(), 150.0), ("heat".into(), 2.0)]),
            ..JobTelemetry::default()
        });
        let mut done = own(4, JobState::Done);
        done.label = Some("probe".into());
        done.telemetry = Some(JobTelemetry {
            seconds: 10.0,
            samples: 101,
            power_watts: figure(120.0, 300.0, 310.0),
            process_sm_utilization: figure(10.0, 40.0, 55.0),
            process_memory_utilization: figure(3.0, 9.0, 12.0),
            shared_seconds: 4.0,
            ..JobTelemetry::default()
        });
        let mut queued = own(6, JobState::Queued);
        queued.label = Some("next".into());
        let s = with_card(status(vec![done, running, queued], Vec::new()));
        let lines = jobs(&s, false, Listing::Recent);
        let column = |name: &str| lines[0].find(name).unwrap();
        let (util, power, name) = (column("UTIL MEAN/P90"), column("POWER MEAN/P90"), column("NAME"));
        let (memory, limited, shared) = (column("MEM-CTRL MEAN/P90"), column("POWER-LIMITED"), column("SHARED"));
        assert!(util < power && power < name && name < memory && memory < limited && limited < shared, "{lines:#?}");
        let row = |label: &str| lines.iter().find(|line| line.contains(label)).unwrap().clone();
        let (probe, teacher, next) = (row("probe"), row("teacher"), row("next"));
        assert_eq!(&probe[util..util + 13], "      10/40 %", "{probe}");
        assert_eq!(&teacher[power..power + 14], "     487/561 W", "{teacher}");
        assert!(teacher.trim_end().ends_with("75 %           1 %          0 %     0 s"), "{teacher}");
        assert!(probe.trim_end().ends_with("0 %           0 %          0 %     4 s"), "{probe}");
        assert!(next.trim_end().ends_with("next"), "a queued job has no telemetry yet: {next}");
        assert_eq!(panel(&s).len(), 5, "the panel has machine + gpu + compact other line");
    }

    #[test]
    fn the_card_columns_keep_still_while_the_figures_change() {
        let Telemetry::Read(busy) = card() else {
            unreachable!()
        };
        let idle = Card {
            power_draw: 35.5,
            temperature: 7,
            utilization: 0,
            memory_used_mib: 5,
            ..busy.clone()
        };
        let mut s_busy = status(Vec::new(), Vec::new());
        s_busy.local_machine_alias = Some("papa".into());
        s_busy.card = Telemetry::Read(busy);
        s_busy.host_memory = Some(HostMemory { used_mib: 65900, total_mib: 94074 });

        let mut s_idle = status(Vec::new(), Vec::new());
        s_idle.local_machine_alias = Some("papa".into());
        s_idle.card = Telemetry::Read(idle);
        s_idle.host_memory = Some(HostMemory { used_mib: 5120, total_mib: 94074 });

        let rows = [panel(&s_busy), panel(&s_idle)];
        assert_eq!(rows[0][0], rows[1][0]);
        assert_eq!(rows[0][2], rows[1][2]);
        assert!(rows[1][3].contains(" 36/600 W") && rows[1][3].contains("7 C") && rows[1][3].contains("0 %"), "{}", rows[1][3]);
        assert_eq!(width(&rows[0][3]), width(&rows[1][3]));
    }

    #[test]
    fn a_figure_the_card_does_not_support_shows_as_not_available() {
        let Telemetry::Read(busy) = card() else {
            unreachable!()
        };
        let unsupported = Card {
            power_draw: 0.0,
            temperature: 0,
            unsupported: vec!["power_draw".into(), "temperature".into()],
            ..busy
        };
        let mut s = status(Vec::new(), Vec::new());
        s.local_machine_alias = Some("papa".into());
        s.card = Telemetry::Read(unsupported);
        let p = panel(&s);
        assert!(p[3].contains("n/a/600 W") && p[3].contains("n/a C") && p[3].contains("100 %"), "{}", p[3]);
    }

    #[test]
    fn the_live_view_has_no_summary_and_the_serving_line_only_while_serving() {
        let mut s = with_card(status(vec![own(1, JobState::Running)], Vec::new()));
        s.summary = "OFF: serving is off".into();
        let view = live(&s, false);
        assert!(view.fixed[0].contains("local") && view.fixed[0].contains("RAM"), "{view:#?}");
        assert!(view.fixed.iter().any(|line| line.contains(":0") && line.contains("RTX 5090")), "{view:#?}");
        assert!(!view.fixed.iter().chain(&view.scrolled).any(|line| line.contains("OFF: serving is off")));
        assert!(view.fixed.last().unwrap().starts_with("ID"), "the table's header stays in view: {view:#?}");
        assert!(view.scrolled[0].trim_start().starts_with('1'), "the rows scroll: {view:#?}");
        assert_eq!(snapshot(&s, false)[0], "OFF: serving is off");
        s.serve_wanted = true;
        s.summary = "SERVING: jobs wait for 'switch-gpu'".into();
        assert_eq!(
            live(&s, false).fixed[..2],
            [
                "SERVING: jobs wait for 'switch-gpu'",
                "serving: on, GPU owner: queue, profile: -, host cache: unset"
            ]
        );
    }

    #[test]
    fn finished_jobs_are_listed_by_when_they_finished() {
        let mut finished: Vec<OwnJob> = (1..=12)
            .map(|id| {
                let mut job = own(id, JobState::Done);
                job.finished_at = Some(match id {
                    1 => 1000.0,
                    id => 100.0 + id as f64,
                });
                job
            })
            .collect();
        finished.push(own(13, JobState::Running));
        let mut queued = own(14, JobState::Queued);
        queued.position = Some(1);
        finished.push(queued);
        let s = status(finished, Vec::new());
        let ids = |lines: &[String]| -> Vec<String> {
            lines.iter().map(|line| line.split_whitespace().next().unwrap_or("").to_string()).collect()
        };
        assert_eq!(
            ids(&jobs(&s, false, Listing::Recent)[1..]),
            ["4", "5", "6", "7", "8", "9", "10", "11", "12", "1", "13", "14"],
            "(a) the ten that finished last, the earliest first"
        );
        assert_eq!(
            ids(&live(&s, false).scrolled),
            ["13", "14", "1", "12", "11", "10", "9", "8", "7", "6", "5", "4", "3", "2"],
            "(b) running, waiting, then every finished job, the last to finish first"
        );
    }

    #[test]
    fn a_name_stays_one_line_and_wide_characters_keep_the_columns_aligned() {
        let mut job = own(9, JobState::Running);
        job.label = Some("two\nlines\x1b[2J".into());
        let lines = jobs(&status(vec![job], Vec::new()), false, Listing::Recent);
        assert!(lines[1].ends_with("two?lines?[2J"), "{}", lines[1]);
        let mut table = Table::new(&[("NAME", Align::Left), ("ID", Align::Right)]);
        table.row(vec![Some("显卡".into()), Some("1".into())]);
        table.row(vec![Some("card".into()), Some("2".into())]);
        assert_eq!(
            table.lines(),
            ["NAME  ID", "显卡   1", "card   2"],
            "显卡 is four columns wide, as wide as NAME; a right-aligned last column is padded too"
        );
    }

    #[test]
    fn known_non_cooperation_reads_no() {
        let lines = jobs(&status(vec![own(1, JobState::Running)], Vec::new()), false, Listing::Recent);
        let coop = lines[0].find("COOP").unwrap();
        assert_eq!(&lines[1][coop..coop + 2], "no", "{lines:#?}");
    }

    #[test]
    fn place_prep_column_and_display_state_reflect_pre_gpu_preparation() {
        use crate::protocol::PreparationView;

        let mut untold = own(1, JobState::Queued);
        untold.label = Some("untold".into());
        untold.preparation = Some(PreparationView {
            told_at: None,
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });
        assert_eq!(display_state(&untold), "queued");
        assert_eq!(prep_seconds(&untold), None);

        let now = crate::protocol::now_unix();
        let mut preparing = own(2, JobState::Queued);
        preparing.label = Some("preparing".into());
        preparing.preparation = Some(PreparationView {
            told_at: Some(now - 12.5),
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });
        assert_eq!(display_state(&preparing), "preparing");
        let live_prep = prep_seconds(&preparing).unwrap();
        assert!((12.0..=15.0).contains(&live_prep), "live_prep={live_prep}");

        let mut parked = own(3, JobState::Queued);
        parked.preparation = Some(PreparationView {
            told_at: Some(now - 5.0),
            ready_at: None,
            waiting: Some("large claim".into()),
            parked: true,
            stalled: false,
        });
        assert_eq!(display_state(&parked), "parked");

        let mut stalled = own(7, JobState::Queued);
        stalled.preparation = Some(PreparationView {
            told_at: Some(now - 70.0),
            ready_at: None,
            waiting: Some("waiting for host memory".into()),
            parked: false,
            stalled: true,
        });
        assert_eq!(display_state(&stalled), "stalled");

        let mut ready = own(4, JobState::Queued);
        ready.label = Some("ready".into());
        ready.preparation = Some(PreparationView {
            told_at: Some(100.0),
            ready_at: Some(113.2),
            waiting: None,
            parked: false,
            stalled: false,
        });
        assert_eq!(display_state(&ready), "ready");
        assert!((prep_seconds(&ready).unwrap() - 13.2).abs() < 1e-6);

        let mut done = own(5, JobState::Done);
        done.label = Some("done-place".into());
        done.preparation = Some(PreparationView {
            told_at: Some(100.0),
            ready_at: Some(113.2),
            waiting: None,
            parked: false,
            stalled: false,
        });
        done.timing = Some(JobTiming {
            preparation_seconds: 0.2,
            gpu_seconds: 0.8,
            no_vram_seconds: 0.0,
            no_utilisation_seconds: 0.0,
            ..JobTiming::default()
        });
        assert_eq!(display_state(&done), "done");
        assert!((prep_seconds(&done).unwrap() - 13.4).abs() < 1e-6);

        let mut plain = own(6, JobState::Done);
        plain.timing = Some(JobTiming {
            preparation_seconds: 1.5,
            gpu_seconds: 5.0,
            no_vram_seconds: 0.0,
            no_utilisation_seconds: 0.0,
            ..JobTiming::default()
        });
        assert!((prep_seconds(&plain).unwrap() - 1.5).abs() < 1e-6);

        let lines = jobs(
            &status(vec![done, ready, untold], Vec::new()),
            false,
            Listing::Recent,
        );
        let done_row = lines.iter().find(|l| l.contains("done-place")).unwrap();
        let ready_row = lines.iter().find(|l| l.contains("ready")).unwrap();
        assert!(done_row.contains("13.4s"), "done row must show full prep: {done_row}");
        assert!(ready_row.contains("ready") && ready_row.contains("13.2s"), "ready row: {ready_row}");

        let mut plain_queued = own(9, JobState::Queued);
        assert_eq!(display_state(&plain_queued), "ready");
        plain_queued.idle_only = true;
        assert_eq!(display_state(&plain_queued), "queued");

        let mut tearing_down = own(8, JobState::Running);
        tearing_down.mode = Mode::Exclusive;
        tearing_down.vram = 0;
        tearing_down.vram_retention_deadline = Some(now + 120.0);
        tearing_down.label = Some("excl-teardown".into());
        assert_eq!(display_state(&tearing_down), "teardown");
        let td_lines = jobs(&status(vec![tearing_down.clone()], Vec::new()), false, Listing::Recent);
        let td_row = td_lines.iter().find(|l| l.contains("excl-teardown")).unwrap();
        assert!(
            td_row.contains("teardown") && td_row.contains("exclusive"),
            "teardown row must show teardown state and preserve exclusive mode: {td_row}"
        );
        let mut finished_after_td = tearing_down;
        finished_after_td.state = JobState::Done;
        assert_eq!(display_state(&finished_after_td), "done");
    }

    #[test]
    fn job_table_shows_ram_right_of_vram_preparing_current_over_reserved_and_exit_in_state() {
        use crate::protocol::PreparationView;

        let now = crate::protocol::now_unix();
        let mut preparing = own(1, JobState::Queued);
        preparing.label = Some("prep-job".into());
        preparing.mode = Mode::Exclusive;
        preparing.host_memory_bytes = Some(4 << 30);
        preparing.host_memory_used_bytes = Some(480 << 20);
        preparing.preparation = Some(PreparationView {
            told_at: Some(now - 3.0),
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });

        let mut queued = own(2, JobState::Queued);
        queued.label = Some("queued-job".into());
        queued.mode = Mode::Shared;
        queued.vram = 2 << 30;
        queued.host_memory_bytes = Some(8 << 30);
        queued.preparation = Some(PreparationView {
            told_at: None,
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });

        let mut exited = own(3, JobState::Failed);
        exited.label = Some("bad-exit".into());
        exited.terminal_status = Some(TerminalStatus::NonZeroExit);
        exited.exit_code = Some(137);
        exited.host_memory_bytes = Some(2 << 30);

        let mut signaled = own(4, JobState::Failed);
        signaled.label = Some("sig-fail".into());
        signaled.signal = Some(9);

        let mut lease_failed = own(5, JobState::Failed);
        lease_failed.label = Some("lease-fail".into());

        assert_eq!(display_state(&exited), "exit137");
        assert_eq!(display_state(&signaled), "sig9");
        assert_eq!(display_state(&lease_failed), "failed");

        let lines = jobs(
            &status(vec![preparing, queued, exited, signaled, lease_failed], Vec::new()),
            false,
            Listing::Recent,
        );
        let header = &lines[0];
        let vram_col = header.find("VRAM").unwrap();
        let ram_col = header.find("  RAM  ").map(|i| i + 2).unwrap();
        let prio_col = header.find("PRIO").unwrap();
        assert!(vram_col < ram_col && ram_col < prio_col, "RAM must sit between VRAM and PRIO: {header}");
        assert!(!header.contains("EXIT"), "EXIT column must be removed: {header}");

        let prep_row = lines.iter().find(|l| l.contains("prep-job")).unwrap();
        let queued_row = lines.iter().find(|l| l.contains("queued-job")).unwrap();
        let exit_row = lines.iter().find(|l| l.contains("bad-exit")).unwrap();
        let sig_row = lines.iter().find(|l| l.contains("sig-fail")).unwrap();
        assert!(prep_row.contains("480M/4.0G"), "preparing row must show current/reserved RAM: {prep_row}");
        assert!(queued_row.contains("2.0G") && queued_row.contains("8.0G"), "queued row: {queued_row}");
        assert!(exit_row.contains("exit137") && exit_row.contains("2.0G"), "exit row: {exit_row}");
        assert!(sig_row.contains("sig9"), "signal row: {sig_row}");
    }

    #[test]
    fn shorthand_mode_applies_all_minimal_formatting_rules_and_split_columns() {
        let figure = |mean, p90, peak| {
            Some(Figure {
                mean: Some(mean),
                p10: None,
                median: None,
                p90: Some(p90),
                p99: None,
                peak,
            })
        };
        let mut job = own(7, JobState::Running);
        job.mode = Mode::Shared;
        job.vram = 512 << 20;
        job.host_memory_used_bytes = Some(512 << 20);
        job.host_memory_bytes = Some(2 << 30);
        job.category = Category::Accuracy;
        job.cooperative = true;
        job.max_priority = Some(10);
        job.expected_runtime_secs = Some(60);
        job.timing = Some(JobTiming {
            preparation_seconds: 1.4,
            gpu_seconds: 12.6,
            no_vram_seconds: 0.4,
            no_utilisation_seconds: 2.2,
            ..JobTiming::default()
        });
        job.telemetry = Some(JobTelemetry {
            seconds: 100.0,
            samples: 100,
            power_watts: figure(487.2, 561.0, 575.0),
            process_sm_utilization: figure(92.4, 99.0, 100.0),
            process_memory_utilization: figure(60.0, 79.0, 87.0),
            throttle_cause_seconds: BTreeMap::from([
                ("power".into(), 79.0),
                ("heat".into(), 12.0),
                ("hardware".into(), 5.0),
            ]),
            shared_seconds: 8.4,
            ..JobTelemetry::default()
        });
        job.identity = Some(JobIdentity {
            kind: JobKind::Kernel,
            main_name: "very_long_kernel_name_exceeding_16".into(),
            sub_name: Some("cell_measurement_exceeding_16".into()),
            git_commit: Some("0123456789abcdef9999".into()),
            git_branch: Some("unqualified/foo".into()),
        });
        let mut prefs = LivePrefs::default();
        prefs.toggle_all_short();
        let frame = live_frame(&with_card(status(vec![job], Vec::new())), false, &prefs);
        assert!(frame.header.contains("WHEN"));
        assert!(frame.header.contains(" M "));
        assert!(frame.header.contains(" C "));
        assert!(frame.header.contains("CAT"));
        assert!(frame.header.contains("UTIL"));
        assert!(!frame.header.contains("MEAN/P90"));
        assert!(frame.header.contains("memctl"));
        assert!(frame.header.contains("P-lim"));
        assert!(frame.header.contains("H-lim"));
        assert!(frame.header.contains("HVslow"));
        assert_eq!(frame.running_rows.len(), 1);
        assert!(frame.separator.starts_with("---"));
        let row = &frame.running_rows[0];
        assert!(row.contains(" run "), "{row}");
        assert!(row.contains(" S "), "{row}");
        assert!(row.contains(" .5 "), "{row}");
        assert!(row.contains(".5/2.0"), "{row}");
        assert!(row.contains("max10"), "{row}");
        assert!(row.contains("accur"), "{row}");
        assert!(row.contains(" Y "), "{row}");
        assert!(row.contains("1m00s"), "{row}");
        assert!(row.contains("13s"), "{row}");
        assert!(row.contains("92/99%"), "{row}");
        assert!(row.contains("487/561W"), "{row}");
        assert!(row.contains("60/79%"), "{row}");
        assert!(row.contains("79%"), "{row}");
        assert!(row.contains("12%"), "{row}");
        assert!(row.contains("5%"), "{row}");
        assert!(row.contains("8s"), "{row}");
        assert!(row.contains("very_long_kernel"), "{row}");
        assert!(!row.contains("very_long_kernel_name"), "16-char cap: {row}");
        assert!(row.contains("cell_measurement"), "{row}");
        assert!(!row.contains("cell_measurement_"), "16-char cap: {row}");
        assert!(row.contains("u/foo"), "branch prefix shortened: {row}");
        assert_eq!(branch_short("unqualified/very-long-branch-name"), "u/very-long-bran");
        assert_eq!(state_short("preparing"), "prep");
        assert_eq!(state_short("teardown"), "tdwn");
        assert_eq!(state_short("waitVRAM"), "wVRAM");
        assert_eq!(state_short("yielded"), "yield");
        assert_eq!(state_short("exit137"), "ex137");
        for s in [
            "running", "preparing", "queued", "ready", "starting", "waitVRAM", "waitEXCL",
            "teardown", "stopping", "done", "yielded", "failed", "cancelled", "killed", "parked",
            "stalled", "waiting", "timed_out", "exit137", "sig15",
        ] {
            assert!(state_short(s).chars().count() <= 5, "state_short({s}) too long");
        }
    }

    #[test]
    fn agent_and_subagent_columns_show_in_live_and_status_views() {
        let mut top = own(1, JobState::Running);
        top.agent_id = Some("T3-aaa".into());
        top.agent_name = Some("Symbolic Engram".into());
        top.label = Some("top-job".into());

        let mut sub = own(2, JobState::Queued);
        sub.agent_id = Some("T3-bbb".into());
        sub.parent_agent_name = Some("Unified Kernel Testing".into());
        sub.agent_name = Some("GeistAttn Track A".into());
        sub.label = Some("sub-job".into());

        let frame = live_frame(&with_card(status(vec![top, sub], Vec::new())), false, &LivePrefs::default());
        assert!(frame.header.contains("AGENT") && frame.header.contains("SUBAGENT"), "{}", frame.header);
        assert!(frame.running_rows[0].contains("Symbolic Engram"), "{}", frame.running_rows[0]);
        assert!(
            frame.body_rows[0].contains("Unified Kernel Testing")
                && frame.body_rows[0].contains("GeistAttn Track A"),
            "{}",
            frame.body_rows[0]
        );
    }

    #[test]
    fn hover_tooltips_expand_abbreviated_text_and_detail_percentiles() {
        let mut job = own(7, JobState::Running);
        job.identity = Some(JobIdentity {
            kind: JobKind::Kernel,
            main_name: "very_long_kernel_name_exceeding_16".into(),
            sub_name: Some("cell_measurement_exceeding_16".into()),
            git_commit: Some("0123456789abcdef9999".into()),
            git_branch: Some("unqualified/very-long-branch-name".into()),
        });
        job.telemetry = Some(JobTelemetry {
            seconds: 120.0,
            samples: 1200,
            power_watts: Some(Figure {
                mean: Some(487.2),
                p10: Some(410.0),
                median: Some(495.0),
                p90: Some(561.0),
                p99: Some(572.0),
                peak: 575.0,
            }),
            process_sm_utilization: Some(Figure {
                mean: Some(92.4),
                p10: Some(70.0),
                median: Some(95.0),
                p90: Some(99.0),
                p99: Some(100.0),
                peak: 100.0,
            }),
            ..JobTelemetry::default()
        });
        let s = with_card(status(vec![job], Vec::new()));
        let mut prefs = LivePrefs::default();
        prefs.toggle_all_short();

        let name_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(7), ColId::Name).unwrap();
        assert!(name_tip.wrap);
        assert!(name_tip.lines[0].contains("very_long_kernel_name_exceeding_16"));

        let branch_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(7), ColId::GitBranch).unwrap();
        assert!(branch_tip.wrap);
        assert_eq!(branch_tip.lines, vec!["unqualified/very-long-branch-name"]);

        let util_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(7), ColId::Util).unwrap();
        assert!(!util_tip.wrap);
        let util_joined = util_tip.lines.join("\n");
        assert!(util_joined.contains("mean:") && util_joined.contains("92.4 %"), "{util_joined}");
        assert!(util_joined.contains("p10:") && util_joined.contains("70.0 %"), "{util_joined}");
        assert!(util_joined.contains("median:") && util_joined.contains("95.0 %"), "{util_joined}");
        assert!(util_joined.contains("p90:") && util_joined.contains("99.0 %"), "{util_joined}");
        assert!(util_joined.contains("p99:") && util_joined.contains("100.0 %"), "{util_joined}");
        assert!(util_joined.contains("peak:") && util_joined.contains("100.0 %"), "{util_joined}");

        let power_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(7), ColId::Power).unwrap();
        assert!(!power_tip.wrap);
        let power_joined = power_tip.lines.join("\n");
        assert!(power_joined.contains("487.2 W") && power_joined.contains("495.0 W"), "{power_joined}");

        let hdr_tip = header_tooltip(&prefs.columns.iter().find(|c| c.id == ColId::Mode).unwrap()).unwrap();
        assert_eq!(hdr_tip.lines, vec!["MODE"]);
    }

    #[test]
    fn panel_and_device_column_render_external_gpus() {
        use crate::protocol::{
            ExecutionTarget, ExternalGpuJobSummary, ExternalGpuProcess, ExternalGpuState,
            ExternalGpuView, ExternalPluginView, MachineBilling,
        };

        let mut running = own(1, JobState::Running);
        running.label = Some("gemm_fp4".into());
        running.expected_runtime_secs = Some(600);
        running.timing = Some(JobTiming {
            gpu_seconds: 120.0,
            ..Default::default()
        });
        running.assigned_gpu = Some("colab-g4:0".into());
        running.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            prefer_external: Some(true),
            allowed_gpu_classes: vec!["rtx_5090".into(), "rtx_pro_6000".into()],
            allowed_compute_caps: vec![[12, 0]],
            opsec: Some(true),
            ..Default::default()
        });
        let mut queued_auto = own(2, JobState::Queued);
        queued_auto.position = Some(1);
        queued_auto.execution_target = running.execution_target.clone();
        let mut queued_ext = own(3, JobState::Queued);
        queued_ext.position = Some(2);
        queued_ext.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: false,
            allow_external: true,
            ..Default::default()
        });
        let mut queued_no_opsec = own(4, JobState::Queued);
        queued_no_opsec.position = Some(3);
        queued_no_opsec.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            opsec: Some(false),
            ..Default::default()
        });
        let mut s = with_card(status(
            vec![running, queued_auto, queued_ext, queued_no_opsec],
            Vec::new(),
        ));
        s.local_machine_alias = Some("papa".into());
        let rented_at = now_unix() - 4500.0; // 1h15m ago
        s.external_gpus.push(ExternalGpuView {
            gpu_id: "colab-g4:0".into(),
            provider: "colab".into(),
            instance_id: "g4".into(),
            machine_alias: None,
            device_ordinal: 0,
            name: "NVIDIA RTX PRO 6000 Blackwell".into(),
            gpu_class: "rtx_pro_6000".into(),
            compute_cap: [12, 0],
            sm_count: Some(188),
            vram_total_bytes: 96 << 30,
            vram_reserved_bytes: 96 << 30,
            pcie_bw_gbps: Some(64.0),
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: Some(MachineBilling {
                account: "acc_sirati_taiwan".into(),
                unit: "CU".into(),
                cost_per_hour: 13.08,
                remaining_budget: Some(142.5),
                spent: Some(16.35),
            }),
            max_runtime_remaining_secs: Some(39220.0), // 10h53m
            host_ram_total_bytes: Some(167 << 30),
            host_ram_used_bytes: Some(24 << 30),
            host_cpu_cores: Some(4.2),
            rented_since: Some(rented_at),
            trusted: false,
            interruptible: true,
            prefer_busy: true,
            verify_on_release: true,
            allowed_runners: vec!["opsec".into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            active_jobs: 1,
            active_handles: vec!["s1".into()],
            active_job_details: vec![ExternalGpuJobSummary {
                id: 1,
                handle: "s1".into(),
                category: Category::Test,
                name: "gemm_fp4".into(),
                runner: Some("opsec".into()),
                opsec: true,
            }],
            gpu_util_pct: Some(88),
            mem_util_pct: Some(50),
            vram_used_bytes: Some(24 << 30),
            power_watts: Some(410.0),
            power_limit_watts: Some(600.0),
            temp_c: Some(61),
            sm_clock_mhz: Some(2550),
            throttle_reasons: Some(0x04), // SW_POWER_CAP
            energy_mj: Some(500_000),
            process_count: Some(1),
            processes: vec![ExternalGpuProcess {
                pid: 88421,
                vram_bytes: Some(23 << 30),
                ram_bytes: Some(12 << 30),
                cpu_cores: Some(4.0),
                sm_util_pct: Some(88),
                mem_util_pct: Some(50),
                job_handle: Some("s1".into()),
                name: Some("ro-worker".into()),
            }],
            note: Some("spot".into()),
            registered_at: rented_at,
            last_telemetry_at: Some(rented_at + 5.0),
            owner_agent_id: None,
            max_runtime_secs: None,
            max_runtime_grace_secs: None,
            deadline_at: None,
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            idle_since: None,
            idle_extended_until: None,
            extension_count: 0,
            observe_only: false,
        });
        // Owned unmetered trusted remote host (billing: None).
        s.external_gpus.push(ExternalGpuView {
            gpu_id: "lan-box2:0".into(),
            provider: "owned".into(),
            instance_id: "lan-box2".into(),
            machine_alias: None,
            device_ordinal: 0,
            name: "NVIDIA GeForce RTX 5090".into(),
            gpu_class: "rtx_5090".into(),
            compute_cap: [12, 0],
            sm_count: Some(170),
            vram_total_bytes: 32 << 30,
            vram_reserved_bytes: 0,
            pcie_bw_gbps: Some(64.0),
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: None,
            max_runtime_remaining_secs: None,
            host_ram_total_bytes: Some(128 << 30),
            host_ram_used_bytes: Some(16 << 30),
            host_cpu_cores: None,
            rented_since: None,
            trusted: true,
            interruptible: false,
            prefer_busy: false,
            verify_on_release: false,
            allowed_runners: vec!["*".into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            active_jobs: 0,
            active_handles: Vec::new(),
            active_job_details: Vec::new(),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            vram_used_bytes: Some(0),
            power_watts: Some(35.0),
            power_limit_watts: Some(600.0),
            temp_c: Some(34),
            sm_clock_mhz: Some(345),
            throttle_reasons: Some(0x01), // GPU_IDLE
            energy_mj: Some(100_000),
            process_count: Some(0),
            processes: Vec::new(),
            note: None,
            registered_at: rented_at,
            last_telemetry_at: Some(rented_at + 5.0),
            owner_agent_id: None,
            max_runtime_secs: None,
            max_runtime_grace_secs: None,
            deadline_at: None,
            idle_timeout_secs: None,
            idle_warn_secs: None,
            idle_warn_repeat_secs: None,
            idle_notify_agents: Vec::new(),
            idle_since: None,
            idle_extended_until: None,
            extension_count: 0,
            observe_only: false,
        });
        s.external_plugins.push(ExternalPluginView {
            plugin: "opsec".into(),
            state: Some("active".into()),
            summary: "1 colab runtime active".into(),
            watch_runners: vec!["opsec".into()],
            gpus: 1,
            updated_at: rented_at + 5.0,
        });
        let p = panel(&s).join("\n");
        assert!(!p.contains("PLUGIN"), "healthy plugins must not render PLUGIN table:\n{p}");
        assert!(p.contains("MACHINE") && p.contains("ACCOUNT") && p.contains("BUDGET") && p.contains("LEFT"), "{p}");
        assert!(p.contains("colab-1") && p.contains("Google Colab") && p.contains("sirati_taiwan") && p.contains("13.08 CU/hr") && p.contains("142.50 CU") && p.contains("10h53") && p.contains("16.35 CU") && p.contains("1h15m"), "{p}");
        assert!(p.contains("spot untrusted"), "{p}");
        assert!(p.contains("fixed trusted"), "{p}");
        assert!(p.contains("colab-1:0") && p.contains("RTX PRO 6000"), "{p}");
        assert!(p.contains("50 %") && p.contains("2550 MHz") && p.contains("power"), "{p}");
        // Native process table under remote GPU (PID, VRAM, RAM, CORES, GPU/REQ, NAME + other remainder).
        assert!(p.contains("88421") && p.contains("23552 MiB") && p.contains("120/600 s") && p.contains("gemm_fp4 (1)"), "{p}");
        assert!(p.contains("1024 MiB"), "expected 1024 MiB other remainder on colab-1:0:\n{p}");
        assert!(p.contains("lan-1:0") && p.contains("LAN"), "{p}");

        let jlines = jobs(&s, false, Listing::Recent).join("\n");
        assert!(jlines.contains("PROVIDER") && jlines.contains("GPU") && jlines.contains("OPSEC"), "{jlines}");
        assert!(jlines.contains("Google Colab") && jlines.contains("RTX PRO 6000"), "{jlines}");
        assert!(jlines.contains("auto"), "{jlines}");
        assert!(jlines.contains("ext"), "{jlines}");
        assert!(jlines.contains("yes") && jlines.contains("no"), "{jlines}");
        assert!(!jlines.contains("colab-g4:0"), "raw gpu_id must stay in tooltip:\n{jlines}");

        // Short mode renders ultra-compact GPU labels ("P6k", "5090|P6k sm120") and "G Colab".
        let mut short_prefs = LivePrefs::default();
        short_prefs.toggle_all_short();
        let short_frame = live_frame(&s, false, &short_prefs);
        let short_running = short_frame.running_rows.join("\n");
        let short_body = short_frame.body_rows.join("\n");
        assert!(
            short_running.contains("G Colab") && short_running.contains("P6k"),
            "{short_running}"
        );
        assert!(
            !short_running.contains("PRO 6000"),
            "short mode must abbreviate RTX PRO 6000 to P6k: {short_running}"
        );
        assert!(
            short_body.contains("5090|P6k sm120"),
            "queued multi-class target must render compact 5090|P6k sm120: {short_body}"
        );

        let prefs = LivePrefs::default();
        let prov_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(1), ColId::Provider).unwrap();
        let prov_body = prov_tip.lines.join("\n");
        assert!(prov_body.contains("gpu_id:   colab-g4:0") && prov_body.contains("runner:   opsec"), "{prov_body}");

        let gpu_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(1), ColId::GpuModel).unwrap();
        let gpu_body = gpu_tip.lines.join("\n");
        assert!(gpu_body.contains("RTX 5090 (rtx_5090)") && gpu_body.contains("RTX PRO 6000 (rtx_pro_6000)") && gpu_body.contains("sm120 (12.0)"), "{gpu_body}");

        let sec_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(1), ColId::Opsec).unwrap();
        assert!(sec_tip.lines.join("\n").contains("OpSec cleared"), "{:?}", sec_tip.lines);
        let no_sec_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(4), ColId::Opsec).unwrap();
        assert!(no_sec_tip.lines.join("\n").contains("explicitly disabled"), "{:?}", no_sec_tip.lines);
    }

    #[test]
    fn turn_receipts_show_yielded_and_preempted_turns_in_status_and_live_without_duplicates() {
        use crate::protocol::TurnReceipt;

        let mut coop = own(42, JobState::Queued);
        coop.position = Some(2);
        coop.runs = 2;
        coop.timing = Some(JobTiming {
            gpu_seconds: 660.0,
            ..Default::default()
        });
        coop.turn_receipts = vec![
            TurnReceipt {
                run: 1,
                state: JobState::Yielded,
                started_at: Some(100.0),
                finished_at: 640.0,
                assigned_gpu: Some("local".into()),
                gpu_seconds: 540.0,
                cumulative_gpu_seconds: Some(540.0),
                timing: Some(JobTiming {
                    gpu_seconds: 540.0,
                    ..Default::default()
                }),
                telemetry: None,
                exit_code: Some(76),
                signal: None,
                error: Some("exclusive GPU turn ended with another job waiting".into()),
            },
            TurnReceipt {
                run: 2,
                state: JobState::Preempted,
                started_at: Some(700.0),
                finished_at: 820.0,
                assigned_gpu: Some("vast-99:0".into()),
                gpu_seconds: 120.0,
                cumulative_gpu_seconds: Some(660.0),
                timing: Some(JobTiming {
                    gpu_seconds: 120.0,
                    ..Default::default()
                }),
                telemetry: None,
                exit_code: None,
                signal: None,
                error: Some("external GPU vast-99:0 preempted: spot reclaimed".into()),
            },
        ];

        // While job 42 is Queued, BOTH receipts AND the live queued row appear in status & --live.
        let s = with_card(status(vec![coop.clone()], Vec::new()));
        let recent = jobs(&s, false, Listing::Recent).join("\n");
        assert!(recent.contains("yielded") && recent.contains("540.0s"), "{recent}");
        assert!(recent.contains("preempted") && recent.contains("120.0s") && recent.contains("Vast.ai"), "{recent}");
        assert!(recent.contains("ready") && recent.contains("660.0s"), "{recent}");
        assert_eq!(recent.matches("s42").count(), 3, "{recent}");

        let mut short_prefs = LivePrefs::default();
        short_prefs.toggle_all_short();
        let frame = live_frame(&s, false, &short_prefs);
        assert_eq!(frame.body_rows.len(), 3, "{:?}", frame.body_rows);
        assert_eq!(
            frame.body_keys,
            vec![
                RowKey::Own(42),
                RowKey::TurnReceipt(42, 2),
                RowKey::TurnReceipt(42, 1),
            ]
        );
        assert!(frame.body_rows[1].contains("preem") && frame.body_rows[1].contains("2m00s"), "{}", frame.body_rows[1]);
        assert!(frame.body_rows[2].contains("yield") && frame.body_rows[2].contains("9m00s"), "{}", frame.body_rows[2]);
        assert_eq!(state_short("preempted"), "preem");

        let state_tip = cell_tooltip(&s, false, &short_prefs, &RowKey::TurnReceipt(42, 2), ColId::State).unwrap();
        assert!(state_tip.lines.join("\n").contains("preempted (turn 2)"), "{:?}", state_tip.lines);
        assert!(state_tip.lines.join("\n").contains("spot reclaimed"), "{:?}", state_tip.lines);
        let gpu_tip = cell_tooltip(&s, false, &short_prefs, &RowKey::TurnReceipt(42, 2), ColId::Gpu).unwrap();
        let gpu_text = gpu_tip.lines.join("\n");
        assert!(gpu_text.contains("turn 2:") && gpu_text.contains("2m00s") && gpu_text.contains("cumulative:  11m00s"), "{gpu_text}");

        // While job 42 is still in terminal Preempted for run 2 (before rerun), run 2 is NOT duplicated.
        let mut still_preempted = coop;
        still_preempted.state = JobState::Preempted;
        still_preempted.position = None;
        still_preempted.finished_at = Some(820.0);
        let s2 = with_card(status(vec![still_preempted], Vec::new()));
        let frame2 = live_frame(&s2, false, &LivePrefs::default());
        assert_eq!(frame2.body_rows.len(), 2, "must not duplicate latest terminal receipt: {:?}", frame2.body_rows);
    }

    #[test]
    fn opsec_column_populates_for_explicit_inferred_and_local_pinned_opsec_across_cli_live_and_history() {
        use crate::live_config::reconcile_columns;
        use crate::protocol::ExecutionTarget;

        // 1. Explicit --opsec (local + external)
        let mut explicit_opsec = own(10, JobState::Running);
        explicit_opsec.assigned_gpu = Some("local".into());
        explicit_opsec.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            prefer_external: Some(true),
            opsec: Some(true),
            ..Default::default()
        });
        // 2. Local-pinned OpSec (`--opsec --gpu-id local`)
        let mut local_opsec = own(11, JobState::Queued);
        local_opsec.position = Some(1);
        local_opsec.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: false,
            gpu_id: Some("local".into()),
            opsec: Some(true),
            ..Default::default()
        });
        // 3. Inferred OpSec (`--runner opsec`, opsec: None)
        let mut inferred_opsec = own(12, JobState::Queued);
        inferred_opsec.position = Some(2);
        inferred_opsec.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: false,
            allow_external: true,
            opsec: None,
            ..Default::default()
        });
        // 4. Explicit --no-opsec
        let mut no_opsec = own(13, JobState::Queued);
        no_opsec.position = Some(3);
        no_opsec.execution_target = Some(ExecutionTarget {
            allow_local: true,
            allow_external: false,
            opsec: Some(false),
            ..Default::default()
        });
        // 5. Ordinary non-OpSec job (no execution_target)
        let mut plain = own(14, JobState::Done);
        plain.finished_at = Some(500.0);
        plain.assigned_gpu = Some("local".into());

        let s = with_card(status(
            vec![
                explicit_opsec.clone(),
                local_opsec.clone(),
                inferred_opsec.clone(),
                no_opsec.clone(),
                plain.clone(),
            ],
            Vec::new(),
        ));

        // CLI full-mode table (`gpu-run status`): OPSEC column ALWAYS says `yes` or `no`.
        let cli_lines = jobs(&s, false, Listing::Whole);
        let opsec_span = |line: &str, col_start: usize, col_end: usize| -> String {
            line.get(col_start..col_end.min(line.len()))
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let default_frame = live_frame(&s, false, &LivePrefs::default());
        let (_, full_start, full_end) = default_frame
            .column_spans
            .iter()
            .copied()
            .find(|(id, _, _)| *id == ColId::Opsec)
            .expect("OPSEC column in default layout");
        assert_eq!(opsec_span(&default_frame.header, full_start, full_end), "OPSEC");
        assert_eq!(opsec_span(&default_frame.running_rows[0], full_start, full_end), "yes");
        assert_eq!(opsec_span(&default_frame.body_rows[0], full_start, full_end), "yes");
        assert_eq!(opsec_span(&default_frame.body_rows[1], full_start, full_end), "yes");
        assert_eq!(opsec_span(&default_frame.body_rows[2], full_start, full_end), "no");
        assert_eq!(opsec_span(&default_frame.body_rows[3], full_start, full_end), "no");
        assert!(cli_lines[0].contains("OPSEC"), "{}", cli_lines[0]);

        // Legacy `live.json` (all short=true, missing Provider/GpuModel/Opsec) reconciles Opsec
        // into `OPS` and still renders `yes` / `no` cleanly.
        let mut legacy_cols: Vec<ColumnPref> = ColId::ALL
            .iter()
            .copied()
            .filter(|id| !matches!(id, ColId::Provider | ColId::GpuModel | ColId::Opsec))
            .map(|id| ColumnPref {
                id,
                enabled: true,
                short: true,
            })
            .collect();
        reconcile_columns(&mut legacy_cols);
        let legacy_prefs = LivePrefs {
            columns: legacy_cols,
            layouts: Default::default(),
            colors: true,
        };
        let short_frame = live_frame(&s, false, &legacy_prefs);
        let (_, short_start, short_end) = short_frame
            .column_spans
            .iter()
            .copied()
            .find(|(id, _, _)| *id == ColId::Opsec)
            .expect("OPS column reconciled into legacy live.json layout");
        assert_eq!(opsec_span(&short_frame.header, short_start, short_end), "OPS");
        assert_eq!(opsec_span(&short_frame.running_rows[0], short_start, short_end), "yes");
        assert_eq!(opsec_span(&short_frame.body_rows[0], short_start, short_end), "yes");
        assert_eq!(opsec_span(&short_frame.body_rows[1], short_start, short_end), "yes");
        assert_eq!(opsec_span(&short_frame.body_rows[2], short_start, short_end), "no");
        assert_eq!(opsec_span(&short_frame.body_rows[3], short_start, short_end), "no");

        // History table (`gpu-run history`) also preserves OPSEC yes/no values.
        let hist = history(&[explicit_opsec, no_opsec, plain], false);
        assert!(hist[0].contains("OPSEC"), "{}", hist[0]);
        assert!(hist[1].contains("yes"), "{}", hist[1]);
        assert!(hist[2].contains("no"), "{}", hist[2]);
        assert!(hist[3].contains("no"), "{}", hist[3]);
    }

    #[test]
    fn device_column_and_tooltips_show_prepared_remote_machine_for_preparing_and_ready_jobs() {
        use crate::protocol::{ExecutionTarget, PreparationView};

        let now = now_unix();
        let target = ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: true,
            allow_external: true,
            prefer_external: Some(true),
            opsec: Some(true),
            ..Default::default()
        };
        let machine = format_machine_id("colab", "gpu-g4-s-abc12345");
        assert_eq!(machine, "colab-gpu-g4-s-abc12345");

        let mut untold = own(1, JobState::Queued);
        untold.position = Some(3);
        untold.execution_target = Some(target.clone());
        untold.preparation = Some(PreparationView {
            told_at: None,
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });

        let mut preparing = own(2, JobState::Queued);
        preparing.position = Some(2);
        preparing.execution_target = Some(target.clone());
        preparing.prepared_machine = Some(machine.clone());
        preparing.preparation = Some(PreparationView {
            told_at: Some(now - 8.0),
            ready_at: None,
            waiting: None,
            parked: false,
            stalled: false,
        });

        let mut ready = own(3, JobState::Queued);
        ready.position = Some(1);
        ready.execution_target = Some(ExecutionTarget {
            runner: Some("opsec".into()),
            allow_local: false,
            allow_external: true,
            opsec: Some(true),
            ..Default::default()
        });
        ready.prepared_machine = Some(machine.clone());
        ready.preparation = Some(PreparationView {
            told_at: Some(100.0),
            ready_at: Some(115.0),
            waiting: None,
            parked: false,
            stalled: false,
        });

        let mut running = own(4, JobState::Running);
        running.assigned_gpu = Some("colab-gpu-g4-s-abc12345:1".into());
        running.prepared_machine = Some("should-be-ignored-once-assigned".into());
        running.execution_target = Some(target);

        let s = with_card(status(vec![untold.clone(), preparing.clone(), ready.clone(), running.clone()], Vec::new()));
        let ctx = GpuDisplayContext::from_status(&s, None);
        assert_eq!(ctx.job_provider(&untold, false), "auto");
        assert_eq!(ctx.job_provider(&preparing, false), "Google Colab");
        assert_eq!(ctx.job_provider(&preparing, true), "G Colab");
        assert_eq!(ctx.job_provider(&ready, false), "Google Colab");
        assert_eq!(ctx.job_provider(&ready, true), "G Colab");
        assert_eq!(ctx.job_provider(&running, false), "Google Colab:1");

        let full_prefs = LivePrefs::default();
        let prov_tip = cell_tooltip(&s, false, &full_prefs, &RowKey::Own(2), ColId::Provider).unwrap();
        assert!(
            prov_tip.lines.iter().any(|l| l == "prepared: colab-gpu-g4-s-abc12345"),
            "{:?}",
            prov_tip.lines
        );
        let prep_tip = cell_tooltip(&s, false, &full_prefs, &RowKey::Own(3), ColId::Prep).unwrap();
        assert!(
            prep_tip.lines.iter().any(|l| l == "machine:    colab-gpu-g4-s-abc12345"),
            "{:?}",
            prep_tip.lines
        );
        let state_tip =
            cell_tooltip(&s, false, &full_prefs, &RowKey::Own(2), ColId::State).unwrap();
        assert!(
            state_tip
                .lines
                .iter()
                .any(|l| l == "prepared on: colab-gpu-g4-s-abc12345"),
            "{:?}",
            state_tip.lines
        );

        let mut short_prefs = LivePrefs::default();
        short_prefs.toggle_all_short();
        let short_tip =
            cell_tooltip(&s, false, &short_prefs, &RowKey::Own(3), ColId::Provider).unwrap();
        assert!(
            short_tip.lines.iter().any(|l| l == "prepared: colab-gpu-g4-s-abc12345"),
            "{:?}",
            short_tip.lines
        );
    }

    #[test]
    fn plugin_tab_hover_tooltip_resolves_pinned_running_separator_and_scrolled_body() {
        use crate::live::{LiveLayout, Window};
        use crate::protocol::{PluginTableColumn, PluginTooltip};

        let tab = PluginTabView {
            tab_id: "compile-queue".into(),
            plugin: "compile-queue".into(),
            title: "Compile Queue".into(),
            panel: vec!["summary line".into()],
            columns: vec![
                PluginTableColumn { title: "ID".into(), align: PluginAlign::Left },
                PluginTableColumn { title: "LABEL".into(), align: PluginAlign::Left },
            ],
            running_rows: vec![
                vec!["nix-1".into(), "rust_gpu-arbiter-0.1.0".into()],
                vec!["nix-2".into(), "serde-1.0".into()],
            ],
            body_rows: vec![
                vec!["nix-q-1".into(), "queued-a".into()],
                vec!["nix-q-2".into(), "queued-b".into()],
                vec!["nix-q-3".into(), "queued-c".into()],
            ],
            running_tooltips: vec![
                Some(PluginTooltip {
                    title: Some("rust_gpu-arbiter-0.1.0".into()),
                    lines: vec![
                        "Derivation: /nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0.drv".into(),
                        "Hash: p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                    ],
                    wrap: false,
                }),
                None,
            ],
            body_tooltips: vec![
                Some(PluginTooltip {
                    title: Some("queued-a".into()),
                    lines: vec!["State: queued".into()],
                    wrap: false,
                }),
                Some(PluginTooltip {
                    title: Some("queued-b".into()),
                    lines: vec!["State: queued (b)".into()],
                    wrap: false,
                }),
                Some(PluginTooltip {
                    title: Some("queued-c".into()),
                    lines: vec!["State: queued (c)".into()],
                    wrap: false,
                }),
            ],
            warnings: vec!["warning line".into()],
            updated_at: 100.0,
        };

        let frame = plugin_tab_frame(&tab);
        let tab_bar_rows = 1;

        // Tall screen: running rows are pinned above separator.
        let tall_rows = 24;
        let tall_layout = LiveLayout::compute_with_tabs(&frame, tall_rows, tab_bar_rows);
        assert!(tall_layout.pin_running);
        let table_start = tall_layout.header_y + tall_layout.header_rows;

        // Header and panel return None.
        assert!(plugin_tab_hover_tooltip(&tab, &frame, Window::default(), tall_rows, tab_bar_rows, 5, 0).is_none());
        assert!(plugin_tab_hover_tooltip(&tab, &frame, Window::default(), tall_rows, tab_bar_rows, 5, tall_layout.header_y as u16).is_none());

        // Pinned running row 0 -> full derivation + hash tooltip.
        let run0 = plugin_tab_hover_tooltip(&tab, &frame, Window::default(), tall_rows, tab_bar_rows, 5, table_start as u16)
            .expect("pinned running row 0 tooltip");
        assert_eq!(run0.title.as_deref(), Some("rust_gpu-arbiter-0.1.0"));
        assert!(run0.lines.join("\n").contains("p9ca193bmnrag1rn6n0y5lkcb7xf4r99"));

        // Pinned running row 1 has None tooltip.
        assert!(plugin_tab_hover_tooltip(&tab, &frame, Window::default(), tall_rows, tab_bar_rows, 5, (table_start + 1) as u16).is_none());

        // Dashed separator returns None.
        assert!(plugin_tab_hover_tooltip(&tab, &frame, Window::default(), tall_rows, tab_bar_rows, 5, (table_start + 2) as u16).is_none());

        // Scrolled body row (window.top = 1 -> body_rows[1] = queued-b).
        let body_start = table_start + tall_layout.pinned_rows;
        let scrolled_win = Window { top: 1, left: 0 };
        let body1 = plugin_tab_hover_tooltip(&tab, &frame, scrolled_win, tall_rows, tab_bar_rows, 5, body_start as u16)
            .expect("scrolled body row 1 tooltip");
        assert_eq!(body1.title.as_deref(), Some("queued-b"));

        // Warning row appended after body_rows has no tooltip.
        let warn_y = body_start + 2; // with top=1, index 1+2 = 3 = warning row
        assert!(plugin_tab_hover_tooltip(&tab, &frame, scrolled_win, tall_rows, tab_bar_rows, 5, warn_y as u16).is_none());

        // Short screen: running rows scroll together with body (pin_running == false).
        let short_rows = 10;
        let short_layout = LiveLayout::compute_with_tabs(&frame, short_rows, tab_bar_rows);
        assert!(!short_layout.pin_running);
        let short_start = short_layout.header_y + short_layout.header_rows;
        // top=3 skips 2 running + 1 separator -> body_rows[0] (queued-a)
        let unpinned_body0 = plugin_tab_hover_tooltip(
            &tab,
            &frame,
            Window { top: 3, left: 0 },
            short_rows,
            tab_bar_rows,
            5,
            short_start as u16,
        )
        .expect("unpinned scrolled body row 0 tooltip");
        assert_eq!(unpinned_body0.title.as_deref(), Some("queued-a"));
    }

    #[test]
    fn live_table_formats_all_time_columns_within_five_symbols_and_returns_detailed_tooltips_when_not_short() {
        let mut job = own(99, JobState::Running);
        job.submitted_at = 1_700_000_000.0;
        job.expected_runtime_secs = Some(91_381); // 1d 1h23m01s -> compact 1d01h
        job.cooperative = true;
        job.turn_secs = Some(601.0); // 10m01s
        job.timing = Some(JobTiming {
            preparation_seconds: 61.0,      // 1m01s
            gpu_seconds: 36_601.0,          // 10h10m01s -> compact 10h10
            no_vram_seconds: 61.0,          // 1m01s (>= 30s -> red!)
            no_utilisation_seconds: 601.0,  // 10m01 -> compact 10m01 (>= 30s -> red!)
            contended_seconds: 125.0,       // 2m05s
        });
        job.telemetry = Some(JobTelemetry {
            seconds: 91_381.0,
            samples: 91_381,
            shared_seconds: 605.0, // 10m05s -> compact 10m05
            ..JobTelemetry::default()
        });
        let s = with_card(status(vec![job], Vec::new()));

        // Default prefs have `short == false` on all columns.
        let mut prefs = LivePrefs::default();
        for c in &mut prefs.columns {
            if matches!(
                c.id,
                ColId::Queued
                    | ColId::Expect
                    | ColId::Prep
                    | ColId::Gpu
                    | ColId::NoVram
                    | ColId::NoUtil
                    | ColId::Shared
            ) {
                c.enabled = true;
                assert!(!c.short);
            }
        }
        let frame = live_frame(&s, false, &prefs);
        let cell = |id: ColId| -> String {
            let (_, start, end) = frame
                .column_spans
                .iter()
                .copied()
                .find(|(cid, _, _)| *cid == id)
                .unwrap();
            frame.running_rows[0]
                .get(start..end.min(frame.running_rows[0].len()))
                .unwrap_or("")
                .trim()
                .to_string()
        };

        // Every time & duration cell in live mode is <= 5 ASCII symbols even when short == false.
        let when_cell = cell(ColId::Queued);
        assert_eq!(when_cell.len(), 5, "WHEN in live non-short must be HH:MM: {when_cell:?}");
        assert_eq!(cell(ColId::Expect), "1d01h");
        assert_eq!(cell(ColId::Prep), "1m01s");
        assert_eq!(cell(ColId::Gpu), "10h10");
        assert_eq!(cell(ColId::NoVram), "1m01s");
        assert_eq!(cell(ColId::NoUtil), "10m01");
        assert_eq!(cell(ColId::Shared), "10m05");

        // NoVram / NoUtil color thresholds recognize `1m01s` (61s >= 30s) as red, not muted 1.0!
        theme::with_colors_enabled(true, || {
            let bg = theme::bg_canvas();
            assert_eq!(
                job_cell_style(ColId::NoVram, "1m01s", bg, false, true, false),
                theme::bold(theme::fg_red(), bg)
            );
            assert_eq!(
                job_cell_style(ColId::NoUtil, "10m01", bg, true, false, false),
                theme::style(theme::fg_red(), bg)
            );
            assert_eq!(
                job_cell_style(ColId::NoVram, "12s", bg, false, true, false),
                theme::style(theme::fg_amber(), bg)
            );
            assert_eq!(
                job_cell_style(ColId::NoVram, "2s", bg, false, true, false),
                theme::muted(bg)
            );
        });

        // Tooltips are ALWAYS returned (even when short == false) with detailed durations.
        let queued_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Queued)
            .expect("WHEN tooltip when !short");
        assert!(
            queued_tip.lines[0].contains(&queued_time(1_700_000_000.0).unwrap()),
            "{:?}",
            queued_tip.lines
        );
        let expect_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Expect)
            .expect("EXPECT tooltip when !short");
        assert_eq!(expect_tip.lines, vec!["1d 1h23m01s"]);

        let prep_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Prep)
            .expect("PREP tooltip when !short");
        assert!(prep_tip.lines.join("\n").contains("total prep: 1m01s"), "{:?}", prep_tip.lines);

        let gpu_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Gpu)
            .expect("GPU tooltip when !short");
        let gpu_text = gpu_tip.lines.join("\n");
        assert!(gpu_text.contains("gpu grant:   10h10m01s"), "{gpu_text}");
        assert!(gpu_text.contains("contended:   2m05s"), "{gpu_text}");
        assert!(gpu_text.contains("sampled:     1d 1h23m01s"), "{gpu_text}");

        let novram_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::NoVram)
            .expect("NO-VRAM tooltip when !short");
        assert_eq!(novram_tip.lines, vec!["1m01s without VRAM"]);

        let noutil_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::NoUtil)
            .expect("NO-UTIL tooltip when !short");
        assert_eq!(noutil_tip.lines, vec!["10m01s without utilisation"]);

        let shared_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Shared)
            .expect("SHARED tooltip when !short");
        assert!(
            shared_tip.lines[0].contains("shared: 10m05s / 1d 1h23m01s"),
            "{:?}",
            shared_tip.lines
        );

        let coop_tip = cell_tooltip(&s, false, &prefs, &RowKey::Own(99), ColId::Coop)
            .expect("COOP turn tooltip");
        assert_eq!(coop_tip.lines, vec!["yes (turn: 10m01s)"]);
    }
}
