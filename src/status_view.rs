//! A status snapshot as lines of text: the serving line, the GPU panel and one table of every job. Cells the
//! daemon gives no data for stay empty. `gpu-run status` prints the snapshot, `status --live` redraws it as a page
//! whose job rows scroll under the panel and the table's header.
use crate::cells::{printable, width};
use crate::live::Page;
use crate::protocol::{
    Card, HostMemory, JobState, LineKind, Mode, OwnJob, Status, Telemetry, TerminalStatus,
    ThrottleCause,
};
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

pub fn ram_cell(j: &OwnJob) -> Option<String> {
    let reserved = j.host_memory_bytes.filter(|&b| b > 0);
    match (j.host_memory_used_bytes, reserved) {
        (Some(used), Some(res)) => Some(format!("{}/{}", size_zero(used), size_zero(res))),
        (Some(used), None) => Some(size_zero(used)),
        (None, Some(res)) => Some(size_zero(res)),
        (None, None) => None,
    }
}

fn ram_panel_cell(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MiB", bytes >> 20)
    }
}

fn host_ram_cell(hm: &HostMemory) -> String {
    if hm.total_mib >= 1024 {
        let total_gib = hm.total_mib as f64 / 1024.0;
        let used_gib = hm.used_mib as f64 / 1024.0;
        let total = format!("{total_gib:.1}");
        format!("{used_gib:>width$.1} / {total} GiB", width = total.len())
    } else {
        let total = hm.total_mib.to_string();
        format!("{:>width$} / {total} MiB", hm.used_mib, width = total.len())
    }
}

pub fn what(j: &OwnJob) -> String {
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

    pub fn lines(&self) -> Vec<String> {
        let header: Vec<String> = self
            .columns
            .iter()
            .map(|(name, _)| name.to_string())
            .collect();
        let widths: Vec<usize> = (0..self.columns.len())
            .map(|column| {
                std::iter::once(&header)
                    .chain(&self.rows)
                    .map(|row| width(&row[column]))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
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

/// Where a job's row goes: finished, then running, then waiting in line order.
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

/// Where a row stands: finished (when, then its ID), running (its ID) or waiting (its place in the line).
enum Place {
    Finished(f64, u64),
    Running(u64),
    Waiting(usize),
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
            (Place::Finished(at, id), Place::Finished(other_at, other_id)) => match self {
                Listing::Recent => at.total_cmp(other_at).then(id.cmp(other_id)),
                Listing::Whole => other_at.total_cmp(at).then(other_id.cmp(id)),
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
        _ => Place::Finished(finished_at.unwrap_or(0.0), order),
    }
}

fn own_place(j: &OwnJob) -> Place {
    place(j.state, j.position, j.id, j.finished_at)
}

fn mode(mode: Mode) -> Option<String> {
    Some(mode.as_str().to_string())
}

fn cooperation(flag: bool) -> Option<String> {
    Some(if flag { "yes" } else { "no" }.to_string())
}

/// The viewer's own jobs `listing` lists: as many as it takes of those that finished last, and every unfinished one.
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

/// A job's telemetry over its grants: its own processes' SM share and the card's power as mean/p90 before its name;
/// after it, its processes' memory-controller share as mean/p90, the share of its grants in which power, heat or a
/// hardware slowdown held the clocks down, and the seconds another process computed (while which the power is not
/// its alone). Empty before its first sample.
fn telemetry_cells(j: &OwnJob) -> ([Option<String>; 2], [Option<String>; 5]) {
    let Some(telemetry) = &j.telemetry else {
        return Default::default();
    };
    let limited = |cause| {
        (telemetry.seconds > 0.0)
            .then(|| format!("{:.0} %", 100.0 * telemetry.throttled(cause) / telemetry.seconds))
    };
    (
        [
            telemetry.process_sm_utilization.map(|figure| figure.typical(" %")),
            telemetry.power_watts.map(|figure| figure.typical(" W")),
        ],
        [
            telemetry.process_memory_utilization.map(|figure| figure.typical(" %")),
            limited(ThrottleCause::Power),
            limited(ThrottleCause::Heat),
            limited(ThrottleCause::Hardware),
            Some(format!("{:.0} s", telemetry.shared_seconds)),
        ],
    )
}

/// The job table's columns.
fn job_table(show_command: bool) -> Table {
    use Align::{Left, Right};
    Table::new(&[
        ("ID", Right),
        ("QUEUED", Right),
        ("STATE", Left),
        ("POS", Right),
        ("MODE", Left),
        ("VRAM", Right),
        ("RAM", Right),
        ("PRIO", Right),
        ("CATEGORY", Left),
        ("COOP", Left),
        ("EXPECT", Right),
        ("PREP", Right),
        ("GPU", Right),
        ("NO-VRAM", Right),
        ("NO-UTIL", Right),
        ("UTIL MEAN/P90", Right),
        ("POWER MEAN/P90", Right),
        (
            if show_command {
                "NAME / COMMAND"
            } else {
                "NAME"
            },
            Left,
        ),
        ("MEM-CTRL MEAN/P90", Right),
        ("POWER-LIMITED", Right),
        ("HEAT-LIMITED", Right),
        ("HW-SLOWDOWN", Right),
        ("SHARED", Right),
    ])
}

/// An own job's row, its telemetry (`telemetry_cells`) around its name.
fn own_row(j: &OwnJob, show_command: bool) -> Vec<Option<String>> {
    let timing = j.timing.as_ref();
    let name = match show_command {
        true => format!("{} / {}", what(j), command_line(&j.cmd, 120)),
        false => what(j),
    };
    let state = match j.behind_ninfer {
        true => "waiting".to_string(),
        false => display_state(j).to_string(),
    };
    let ([utilisation, power], after) = telemetry_cells(j);
    [
        vec![
            Some(j.id.to_string()),
            queued_time(j.submitted_at),
            Some(state),
            j.position.map(|p| p.to_string()),
            mode(j.mode),
            size(j.vram),
            ram_cell(j),
            Some(if j.idle_only {
                match j.priority {
                    0 => "idle".to_string(),
                    p => format!("idle({p})"),
                }
            } else {
                j.priority.to_string()
            }),
            Some(j.category.as_str().to_string()),
            cooperation(j.cooperative),
            duration(j.expected_runtime_secs.map(|n| n as f64)),
            duration(prep_seconds(j)),
            duration(timing.map(|t| t.gpu_seconds)),
            duration(timing.map(|t| t.no_vram_seconds)),
            duration(timing.map(|t| t.no_utilisation_seconds)),
            utilisation,
            power,
            Some(name),
        ],
        after.to_vec(),
    ]
    .concat()
}

/// One table of every job the viewer may see, in `listing`'s order: its own listed ones, the other side's, and
/// NInfer's place in the line. The first line is the header.
pub fn jobs(s: &Status, show_command: bool, listing: Listing) -> Vec<String> {
    let mut table = job_table(show_command);
    let mut rows: Vec<(Place, Vec<Option<String>>)> = listed(s, listing)
        .into_iter()
        .map(|j| (own_place(j), own_row(j, show_command)))
        .collect();
    // The daemon tells another side's job's handle, state, place, mode, VRAM, priority and cooperation only.
    rows.extend(s.other_jobs.iter().enumerate().map(|(order, j)| {
        (
            place(j.state, j.position, order as u64, None),
            vec![
                Some(j.handle.clone()),
                None,
                Some(j.state.as_str().to_string()),
                j.position.map(|p| p.to_string()),
                mode(j.mode),
                size(j.vram),
                None,
                Some(j.priority.to_string()),
                None,
                cooperation(j.cooperative),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }));
    rows.extend(
        s.line
            .iter()
            .filter(|e| e.kind == LineKind::Ninfer)
            .map(|e| {
                (
                    Place::Waiting(e.position),
                    vec![
                        None,
                        None,
                        Some("waiting".to_string()),
                        Some(e.position.to_string()),
                        None,
                        None,
                        None,
                        Some(e.priority.to_string()),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some("NInfer (local model)".to_string()),
                        None,
                        None,
                        None,
                        None,
                        None,
                    ],
                )
            }),
    );
    rows.sort_by(|a, b| listing.order(&a.0, &b.0));
    for (_, cells) in rows {
        table.row(cells);
    }
    table.lines()
}

/// The card as one row under its header, each figure as wide as its largest value, so the columns keep still
/// while the figures change.
fn card_table(card: &Card, host_memory: Option<&HostMemory>) -> Vec<String> {
    use Align::{Left, Right};
    let figure = |field: &str, text: String| match card.unsupported.iter().any(|name| name == field) {
        true => "n/a".to_string(),
        false => text,
    };
    let limit = figure("power_limit", format!("{:.0}", card.power_limit));
    let total = card.memory_total_mib.to_string();
    let mut cols = vec![
        ("GPU", Left),
        ("POWER", Right),
        ("TEMP", Right),
        ("UTIL", Right),
        ("VRAM", Left),
    ];
    let mut row = vec![
        Some(figure("name", card.name.clone())),
        Some(format!(
            "{:>width$} / {limit} W",
            figure("power_draw", format!("{:.0}", card.power_draw)),
            width = limit.len()
        )),
        Some(format!("{:>3} C", figure("temperature", card.temperature.to_string()))),
        Some(format!("{:>3} %", figure("utilization", card.utilization.to_string()))),
        Some(format!(
            "{:>width$} / {total} MiB",
            card.memory_used_mib,
            width = total.len()
        )),
    ];
    if let Some(hm) = host_memory {
        cols.push(("RAM", Left));
        row.push(Some(host_ram_cell(hm)));
    }
    let mut table = Table::new(&cols);
    table.row(row);
    table.lines()
}

/// `gpu-run history`: the job table of finished own jobs from the history on disk, in the order given.
pub fn history(jobs: &[OwnJob], show_command: bool) -> Vec<String> {
    let mut table = job_table(show_command);
    for job in jobs {
        table.row(own_row(job, show_command));
    }
    table.lines()
}

/// The card as gpu-switch read it, and each GPU process of the viewer's running jobs (as the daemon attributes
/// them, by pids of the viewer's side) with its job's RAM, CPU cores, GPU seconds against the requested ones
/// and the job's name last; every other process is one `other` row.
pub fn panel(s: &Status) -> Vec<String> {
    let card = match &s.card {
        Telemetry::Read(card) => card,
        Telemetry::Unavailable { error } => {
            return vec![printable(&format!("GPU: telemetry unavailable: {error}"))]
        }
    };
    let mut lines = card_table(card, s.host_memory.as_ref());
    use Align::{Left, Right};
    let mut table = Table::new(&[
        ("PID", Right),
        ("VRAM", Right),
        ("RAM", Right),
        ("CORES", Right),
        ("GPU / REQUESTED", Right),
        ("NAME", Left),
    ]);
    let mut known = 0;
    for j in &s.jobs {
        for process in &j.gpu_processes {
            known += process.memory_mib.unwrap_or(0);
            let used = j.timing.as_ref().map(|t| format!("{:.0}", t.gpu_seconds));
            let requested = j.expected_runtime_secs.map(|n| n.to_string());
            let ram = j
                .host_memory_used_bytes
                .or_else(|| process.ram_mib.map(|mib| mib << 20))
                .map(ram_panel_cell);
            let cores = j.cpu_cores.or(process.cpu_cores).map(|c| format!("{c:.1}"));
            table.row(vec![
                Some(process.pid.to_string()),
                process.memory_mib.map(|mib| format!("{mib} MiB")),
                ram,
                cores,
                Some(format!(
                    "{}/{} s",
                    used.unwrap_or_default(),
                    requested.unwrap_or_default()
                )),
                Some(format!("{} ({})", what(j), j.id)),
            ]);
        }
    }
    table.row(vec![
        Some("other".to_string()),
        Some(format!(
            "{} MiB",
            card.memory_used_mib.saturating_sub(known)
        )),
        None,
        None,
        None,
        None,
    ]);
    lines.extend(table.lines().into_iter().map(|line| format!("  {line}")));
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

/// `gpu-run status --live`: in view, the summary and the serving line only while serving (the line then waits for
/// NInfer), the GPU panel and the job table's header; under them, scrolling, every job row (`Listing::Whole`) and
/// the jobs' contract warnings.
pub fn live(s: &Status, show_command: bool) -> Page {
    let mut fixed: Vec<String> = match s.serve_wanted {
        true => vec![printable(&s.summary), printable(&serving(s))],
        false => Vec::new(),
    };
    fixed.extend(panel(s));
    let mut scrolled = jobs(s, show_command, Listing::Whole);
    fixed.push(scrolled.remove(0));
    scrolled.extend(warnings(s, Listing::Whole));
    Page { fixed, scrolled }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{own, status};
    use crate::protocol::{Figure, GpuProcess, JobTelemetry, JobTiming, LineEntry, OtherJob};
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
            unsupported: Vec::new(),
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
        };
        let mut s = status(vec![queued, done, running], vec![other]);
        s.line = vec![LineEntry {
            position: 3,
            kind: LineKind::Ninfer,
            job: None,
            priority: 0,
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
        s.host_memory = Some(HostMemory {
            used_mib: 30 * 1024,
            total_mib: 91 * 1024,
        });
        let lines = panel(&s);
        assert_eq!(
            lines[..2],
            [
                "GPU                            POWER   TEMP   UTIL  VRAM               RAM",
                "NVIDIA GeForce RTX 5090  598 / 600 W   75 C  100 %  18289 / 32607 MiB  30.0 / 91.0 GiB"
            ]
        );
        assert_eq!(
            lines[2],
            "     PID       VRAM      RAM  CORES  GPU / REQUESTED  NAME"
        );
        assert_eq!(
            lines[3],
            "  633362  17958 MiB  4.2 GiB    1.5        412/600 s  bench (5)"
        );
        assert_eq!(
            lines[4],
            "  633400             4.2 GiB    1.5        412/600 s  bench (5)"
        );
        assert_eq!(lines[5], "   other    331 MiB");
        assert_eq!(lines.len(), 6, "no telemetry, no telemetry table");
        s.card = Telemetry::Unavailable {
            error: "NVML: driver not loaded".into(),
        };
        assert_eq!(
            panel(&s),
            ["GPU: telemetry unavailable: NVML: driver not loaded"]
        );
    }

    #[test]
    fn each_job_row_carries_its_own_telemetry_use_and_power_before_its_name_the_rest_after() {
        let figure = |mean, p90, peak| Some(Figure { mean: Some(mean), p90: Some(p90), peak });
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
        assert_eq!(panel(&s).len(), 4, "the panel has the card and the processes only");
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
        let rows = [
            card_table(&busy, Some(&HostMemory { used_mib: 65900, total_mib: 94074 })),
            card_table(&idle, Some(&HostMemory { used_mib: 5120, total_mib: 94074 })),
        ];
        assert_eq!(rows[0][0], rows[1][0]);
        assert_eq!(
            rows[1][1],
            "NVIDIA GeForce RTX 5090   36 / 600 W    7 C    0 %      5 / 32607 MiB   5.0 / 91.9 GiB"
        );
        assert_eq!(width(&rows[0][1]), width(&rows[1][1]));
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
        assert_eq!(
            card_table(&unsupported, None)[1],
            "NVIDIA GeForce RTX 5090  n/a / 600 W  n/a C  100 %  18289 / 32607 MiB"
        );
    }

    #[test]
    fn the_live_view_has_no_summary_and_the_serving_line_only_while_serving() {
        let mut s = with_card(status(vec![own(1, JobState::Running)], Vec::new()));
        s.summary = "OFF: serving is off".into();
        let view = live(&s, false);
        assert!(view.fixed[0].starts_with("GPU "), "{view:#?}");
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

    /// Finished jobs go by when they finished, not by their IDs: the snapshot lists the ten that finished last,
    /// the earliest first, above the running jobs and the line; the live view lists the running jobs, the line,
    /// then every finished job, the last to finish first.
    #[test]
    fn finished_jobs_are_listed_by_when_they_finished() {
        // Job 1, a long exclusive one, finished last, after eleven later-numbered short ones.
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
        let ram_col = header.find("RAM").unwrap();
        // Skip "VRAM" substring match by searching for "  RAM  "
        let ram_col = header.find("  RAM  ").map(|i| i + 2).unwrap_or(ram_col);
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
}
