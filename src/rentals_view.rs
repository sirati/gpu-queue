//! Native `GPUs` / Rentals Overview tab renderer and CLI formatter (`gpu-run gpus`).
//!
//! Renders:
//! 1. Summary banner (active GPUs, past rentals, spend grouped by unit, job totals, overall
//!    duty/utilisation, and aggregate waste breakdown).
//! 2. Section 1: Currently Available GPUs (local owned GPU + active rented GPUs, using short
//!    aliases and human provider/SKU labels; never raw cloud UIDs).
//! 3. Section 2: Past Rentals (newest first, with spend, job outcomes, utilisation, and
//!    bring-up / job-prep / teardown / idle waste columns).
//! 4. Per-row hover tooltip lookup exposing full raw `instance_id`, full NVML device name,
//!    hourly rate, exact timestamps, cancelled/preempted counts, and waste percentages.

use crate::cells::{printable, printable_cow, width};
use crate::live::{LiveLayout, Window};
use crate::local_time;
use crate::protocol::{
    infer_gpu_class, JobState, OwnJob, PluginAlign, PluginTabView, PluginTableColumn, Status,
    Telemetry,
};
use crate::status_view::{Align, LiveFrame, RowKey, Table, Tooltip};
use crate::switch::rentals::{LocalGpuSummary, RentalRecord, RentalsSnapshot};
use crate::theme;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Tab identifier for the native `GPUs` overview tab in `gpu-run status --live`.
pub const GPUS_TAB_ID: &str = "gpus";

/// Tab display title in the top tab bar of `gpu-run status --live`.
pub const GPUS_TAB_TITLE: &str = "GPUs";

/// Identifies which row of a rendered [`RentalsFrame`] was hovered for lazy tooltip lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RentalRowRef {
    Summary,
    Local(usize),
    ActiveRental(String),
    PastRental(String),
}

/// Structured live-TUI frame for the native `GPUs` tab, pairing a standard [`LiveFrame`]
/// (directly renderable by `live.rs`) with 1:1 row metadata for hover tooltips.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RentalsFrame {
    pub live: LiveFrame,
    pub panel_rows: Vec<Option<RentalRowRef>>,
    pub running_rows: Vec<Option<RentalRowRef>>,
    pub body_rows: Vec<Option<RentalRowRef>>,
}

/// Maps a raw provider token into a clean human-facing label.
pub fn display_provider(provider: &str) -> String {
    let trimmed = provider.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "local" => "local".into(),
        "colab" | "google-colab" | "google_colab" => "Google Colab".into(),
        "nebius" | "nebius-cloud" | "nebius_cloud" => "Nebius".into(),
        "vast" | "vast.ai" | "vastai" | "vast-ai" | "vast_ai" => "Vast.ai".into(),
        "gcp" | "google-cloud" | "google_cloud" => "GCP".into(),
        "aws" => "AWS".into(),
        "nvidia" | "nv" => "NVIDIA".into(),
        "runpod" => "RunPod".into(),
        "lambda" | "lambda-labs" | "lambda_labs" => "Lambda".into(),
        "owned" | "lan" => "Owned".into(),
        _ => printable(trimmed),
    }
}

/// Formats a concise GPU SKU label (e.g. `"RTX 5090"`, `"RTX PRO 6000"`) for narrow table cells,
/// delegating to `gpu_display` while keeping the full NVML name for tooltips and `--json`.
pub fn short_gpu_model(gpu_name: &str, gpu_class: &str) -> String {
    let trimmed_class = gpu_class.trim();
    if !trimmed_class.is_empty()
        && !trimmed_class.eq_ignore_ascii_case("unknown")
        && !trimmed_class.eq_ignore_ascii_case("local")
    {
        return crate::gpu_display::format_gpu_class(trimmed_class, false);
    }
    let trimmed_name = gpu_name.trim();
    if trimmed_name.is_empty() {
        return "-".into();
    }
    crate::gpu_display::short_gpu_model(trimmed_name)
}

/// Compact human duration with at most 5 symbols (`42s`, `3m04s`, `10m01`, `1h20m`, `10h05`, `2d03h`).
pub fn format_duration(secs: f64) -> String {
    crate::duration_fmt::compact_5(secs)
}

/// Detailed duration (`#M #d Xh#Xm#Xs`, omitting leading zero prefixes) for hover tooltips.
fn format_duration_exact(secs: f64) -> String {
    crate::duration_fmt::detailed(secs)
}

/// Formats a billing amount with unit (`"$12.40"`, `"€9.10"`, `"142.50 CU"`), prefixing `~` when estimated.
pub fn format_spend(amount: f64, unit: &str, estimated: bool) -> String {
    let amt = if amount.is_finite() && amount >= 0.0 {
        amount
    } else {
        0.0
    };
    let core = match unit.trim().to_ascii_uppercase().as_str() {
        "USD" | "$" => format!("${amt:.2}"),
        "EUR" | "€" => format!("€{amt:.2}"),
        _ => format!("{amt:.2} {}", unit.trim()),
    };
    if estimated {
        format!("~{core}")
    } else {
        core
    }
}

fn format_pct_opt(pct: Option<f64>) -> String {
    match pct {
        Some(v) if v.is_finite() => format!("{v:.1}%"),
        _ => "-".into(),
    }
}

fn format_waste_pct(secs: f64, total_wall: f64) -> String {
    if total_wall > 0.0 && secs.is_finite() {
        format!("{:.1}%", (100.0 * secs.max(0.0) / total_wall).min(100.0))
    } else {
        "-".into()
    }
}

fn format_jobs_cell(ran: u64, ok: u64, fail: u64) -> String {
    format!("{ran} ({ok}/{fail})")
}

fn format_rented_at_short(unix: f64) -> String {
    match local_time::at(unix) {
        Some(t) => format!(
            "{:04}-{:02}-{:02} {:02}:{:02}",
            t.year, t.month, t.day, t.hour, t.minute
        ),
        None => "-".into(),
    }
}

fn truncate_chars(text: &str, max: usize) -> String {
    let clean = printable(text);
    if clean.chars().count() <= max {
        clean
    } else {
        let cut: String = clean.chars().take(max.saturating_sub(1)).collect();
        format!("{cut}~")
    }
}

/// Synthesizes a [`LocalGpuSummary`] from a daemon [`Status`] snapshot (useful inside
/// `status --live` when the local GPU summary is built on the client side).
pub fn local_gpu_from_status(status: &Status, machine_alias: &str) -> LocalGpuSummary {
    local_gpu_from_card_and_jobs(&status.card, &status.owner, &status.jobs, machine_alias)
}

/// Lower-level builder for [`LocalGpuSummary`] from NVML [`Telemetry`], owner string, and job list.
pub fn local_gpu_from_card_and_jobs(
    card: &Telemetry,
    owner: &str,
    jobs: &[OwnJob],
    machine_alias: &str,
) -> LocalGpuSummary {
    let alias = if machine_alias.trim().is_empty() {
        "local".to_string()
    } else {
        printable(machine_alias.trim())
    };
    let mut active_jobs = 0usize;
    let mut jobs_ran = 0u64;
    let mut jobs_succeeded = 0u64;
    let mut jobs_failed = 0u64;
    for j in jobs
        .iter()
        .filter(|j| j.assigned_gpu.as_deref().is_none_or(|g| g == "local"))
    {
        if matches!(j.state, JobState::Running | JobState::Stopping) {
            active_jobs += 1;
        } else if j.state.is_terminal() && j.runs > 0 {
            jobs_ran += 1;
            match j.state {
                JobState::Done | JobState::Yielded => jobs_succeeded += 1,
                JobState::Failed | JobState::Killed | JobState::Preempted => jobs_failed += 1,
                _ => {}
            }
        }
    }
    match card {
        Telemetry::Read(c) => {
            let gpu_class = c
                .gpu_class
                .clone()
                .or_else(|| infer_gpu_class(&c.name))
                .unwrap_or_else(|| "local".into());
            let state = if active_jobs > 0 {
                format!("busy({active_jobs})")
            } else if owner.eq_ignore_ascii_case("ninfer") {
                "serving".into()
            } else {
                "ready".into()
            };
            LocalGpuSummary {
                machine_alias: alias.clone(),
                device_alias: format!("{alias}:0"),
                device_ordinal: 0,
                gpu_name: c.name.clone(),
                gpu_class,
                state,
                vram_used_bytes: Some(c.memory_used_mib.saturating_mul(1 << 20)),
                vram_total_bytes: Some(c.memory_total_mib.saturating_mul(1 << 20)),
                gpu_util_pct: Some(c.utilization),
                power_watts: Some(c.power_draw),
                power_limit_watts: Some(c.power_limit),
                temp_c: Some(c.temperature),
                active_jobs,
                jobs_ran,
                jobs_succeeded,
                jobs_failed,
                uptime_secs: None,
                note: None,
            }
        }
        Telemetry::Unavailable { error } => LocalGpuSummary {
            machine_alias: alias.clone(),
            device_alias: format!("{alias}:0"),
            device_ordinal: 0,
            gpu_name: "unavailable".into(),
            gpu_class: "unknown".into(),
            state: "unavailable".into(),
            active_jobs,
            jobs_ran,
            jobs_succeeded,
            jobs_failed,
            note: Some(error.clone()),
            ..Default::default()
        },
    }
}

/// Renders the compact 2-line summary banner for the top of the `GPUs` tab and `gpu-run gpus`.
pub fn summary_banner(snapshot: &RentalsSnapshot) -> Vec<String> {
    let s = &snapshot.summary;
    let spend_str = if s.spend_by_unit.is_empty() {
        "none".into()
    } else {
        s.spend_by_unit
            .iter()
            .map(|(unit, amt)| format_spend(*amt, unit, false))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let line1 = format!(
        "GPUs: {} active ({} local, {} rented) | {} past rentals | Spend: {spend_str} | Jobs: {} ({} ok / {} fail)",
        s.active_total_gpus,
        s.active_local_gpus,
        s.active_rented_gpus,
        s.past_rentals_count,
        s.total_jobs_ran,
        s.total_jobs_succeeded,
        s.total_jobs_failed,
    );

    let busy_part = s
        .overall_busy_util_pct
        .map(|b| format!(" (busy {b:.1}%)"))
        .unwrap_or_default();
    let line2 = format!(
        "Rentals ({}): duty {}, util {}{busy_part} | Waste: bringup {} ({}), job-prep {} ({}), teardown {} ({})",
        format_duration(s.total_wall_secs),
        format_pct_opt(s.overall_duty_pct),
        format_pct_opt(s.overall_util_pct),
        format_duration(s.total_bringup_secs),
        format_waste_pct(s.total_bringup_secs, s.total_wall_secs),
        format_duration(s.total_job_prep_secs),
        format_waste_pct(s.total_job_prep_secs, s.total_wall_secs),
        format_duration(s.total_teardown_secs),
        format_waste_pct(s.total_teardown_secs, s.total_wall_secs),
    );
    vec![line1, line2]
}

fn active_state_cell(r: &RentalRecord) -> String {
    if r.state == "ready" && r.active_jobs > 0 {
        format!("busy({})", r.active_jobs)
    } else {
        printable(&r.state)
    }
}

/// Renders Section 1 (`Currently Available GPUs`), returning `(table_lines, row_refs)` where
/// `table_lines[0]` is the header (`row_refs[0] == None`) and subsequent lines match local and
/// active rented GPUs 1:1.
pub fn available_gpus_table(snapshot: &RentalsSnapshot) -> (Vec<String>, Vec<Option<RentalRowRef>>) {
    use Align::{Left, Right};
    let mut table = Table::new(&[
        ("MACHINE", Left),
        ("GPU", Left),
        ("PROVIDER", Left),
        ("MODEL", Left),
        ("STATE", Left),
        ("RENTED", Right),
        ("SPENT", Right),
        ("JOBS (OK/FAIL)", Right),
        ("UTIL", Right),
        ("BRINGUP", Right),
        ("JOB-PREP", Right),
        ("TEARDOWN", Right),
    ]);
    let mut refs: Vec<Option<RentalRowRef>> = vec![None];

    for (idx, g) in snapshot.local_gpus.iter().enumerate() {
        let rented = g
            .uptime_secs
            .map(format_duration)
            .unwrap_or_else(|| "-".into());
        let util = g
            .gpu_util_pct
            .map(|u| format!("{u}%"))
            .unwrap_or_else(|| "-".into());
        let jobs = if g.jobs_ran > 0 || g.active_jobs > 0 {
            format_jobs_cell(g.jobs_ran, g.jobs_succeeded, g.jobs_failed)
        } else {
            "-".into()
        };
        table.row(vec![
            Some(printable(&g.machine_alias)),
            Some(printable(&g.device_alias)),
            Some("local".into()),
            Some(short_gpu_model(&g.gpu_name, &g.gpu_class)),
            Some(printable(&g.state)),
            Some(rented),
            Some("-".into()),
            Some(jobs),
            Some(util),
            Some("-".into()),
            Some("-".into()),
            Some("-".into()),
        ]);
        refs.push(Some(RentalRowRef::Local(idx)));
    }

    for r in &snapshot.active_rentals {
        let wall = r.total_wall_secs(snapshot.generated_at);
        let spent = r
            .effective_spent(snapshot.generated_at)
            .map(|(amt, est)| format_spend(amt, r.billing_unit.as_deref().unwrap_or("USD"), est))
            .unwrap_or_else(|| "-".into());
        let util = format_pct_opt(
            r.overall_util_pct
                .or_else(|| r.overall_util_pct(snapshot.generated_at))
                .or_else(|| r.last_gpu_util_pct.map(f64::from)),
        );
        table.row(vec![
            Some(printable(&r.machine_alias)),
            Some(printable(&r.device_alias)),
            Some(display_provider(&r.provider)),
            Some(short_gpu_model(&r.gpu_name, &r.gpu_class)),
            Some(active_state_cell(r)),
            Some(format_duration(wall)),
            Some(spent),
            Some(format_jobs_cell(r.jobs_ran, r.jobs_succeeded, r.jobs_failed)),
            Some(util),
            Some(format_duration(r.bringup_secs)),
            Some(format_duration(r.job_prep_secs)),
            Some(format_duration(r.teardown_secs)),
        ]);
        refs.push(Some(RentalRowRef::ActiveRental(r.rental_id.clone())));
    }

    (table.lines(), refs)
}

/// Renders Section 2 (`Past Rentals`, newest first), returning `(table_lines, row_refs)` where
/// `table_lines[0]` is the header (`row_refs[0] == None`).
pub fn past_rentals_table(snapshot: &RentalsSnapshot) -> (Vec<String>, Vec<Option<RentalRowRef>>) {
    use Align::{Left, Right};
    let mut table = Table::new(&[
        ("RENTED AT", Left),
        ("DUR", Right),
        ("PROVIDER", Left),
        ("GPU", Left),
        ("ACCOUNT", Left),
        ("SPENT", Right),
        ("JOBS", Right),
        ("UTIL %", Right),
        ("BRINGUP", Right),
        ("JOB-PREP", Right),
        ("TEARDOWN", Right),
        ("IDLE", Right),
    ]);
    let mut refs: Vec<Option<RentalRowRef>> = vec![None];

    for r in &snapshot.past_rentals {
        let wall = r.total_wall_secs(snapshot.generated_at);
        let model = short_gpu_model(&r.gpu_name, &r.gpu_class);
        let gpu_label = if r.device_alias.trim().is_empty() {
            model
        } else {
            format!("{} ({model})", printable(&r.device_alias))
        };
        let account = r
            .account
            .as_deref()
            .filter(|a| !a.trim().is_empty())
            .map(|a| truncate_chars(a, 22))
            .unwrap_or_else(|| "-".into());
        let spent = r
            .effective_spent(snapshot.generated_at)
            .map(|(amt, est)| format_spend(amt, r.billing_unit.as_deref().unwrap_or("USD"), est))
            .unwrap_or_else(|| "-".into());
        let util = format_pct_opt(
            r.overall_util_pct
                .or_else(|| r.overall_util_pct(snapshot.generated_at)),
        );
        table.row(vec![
            Some(format_rented_at_short(r.rented_at)),
            Some(format_duration(wall)),
            Some(display_provider(&r.provider)),
            Some(gpu_label),
            Some(account),
            Some(spent),
            Some(format_jobs_cell(r.jobs_ran, r.jobs_succeeded, r.jobs_failed)),
            Some(util),
            Some(format_duration(r.bringup_secs)),
            Some(format_duration(r.job_prep_secs)),
            Some(format_duration(r.teardown_secs)),
            Some(format_duration(r.idle_secs)),
        ]);
        refs.push(Some(RentalRowRef::PastRental(r.rental_id.clone())));
    }

    (table.lines(), refs)
}

/// Renders the full plain-text view for `gpu-run gpus`.
pub fn render_cli(snapshot: &RentalsSnapshot) -> Vec<String> {
    let mut lines = summary_banner(snapshot);
    lines.push(String::new());
    lines.push("Currently Available GPUs".into());
    let (avail_lines, _) = available_gpus_table(snapshot);
    if snapshot.local_gpus.is_empty() && snapshot.active_rentals.is_empty() {
        lines.push("  (none)".into());
    } else {
        lines.extend(avail_lines);
    }

    lines.push(String::new());
    lines.push(format!("Past Rentals ({})", snapshot.past_rentals.len()));
    if snapshot.past_rentals.is_empty() {
        lines.push("  (no past rentals recorded yet)".into());
    } else {
        let (past_lines, _) = past_rentals_table(snapshot);
        lines.extend(past_lines);
    }
    lines
}

fn format_compact_account_cell(raw: &str) -> String {
    let clean = printable(raw.trim());
    let stripped = clean
        .strip_prefix("acc_")
        .or_else(|| clean.strip_prefix("account_"))
        .unwrap_or(&clean);
    truncate_chars(stripped, 22)
}

fn push_rentals_cell_spans(
    out: &mut Vec<Span<'static>>,
    title: &str,
    clean: &str,
    pad: &str,
    align: Align,
    is_last: bool,
    bg: Color,
) {
    let lead_pad = match align {
        Align::Right => pad,
        Align::Left => "",
    };
    let trail_pad = match (align, is_last) {
        (Align::Left, false) => pad,
        _ => "",
    };
    if !lead_pad.is_empty() {
        out.push(Span::styled(lead_pad.to_string(), Style::new().bg(bg)));
    }
    let t = clean.trim();
    if matches!(title, "JOBS (OK/FAIL)" | "JOBS") {
        // Multi-span `total (ok/fail)` coloring: ok green, non-zero fail red.
        if let Some((total_part, rest)) = clean.split_once(" (") {
            if let Some(inner) = rest.strip_suffix(')') {
                if let Some((ok_s, fail_s)) = inner.split_once('/') {
                    let total_num: u64 = total_part.trim().parse().unwrap_or(0);
                    let ok_num: u64 = ok_s.trim().parse().unwrap_or(0);
                    let fail_num: u64 = fail_s.trim().parse().unwrap_or(0);
                    let tot_st = if total_num == 0 {
                        theme::style(theme::fg_dim(), bg)
                    } else {
                        theme::style(theme::fg_bright(), bg)
                    };
                    let ok_st = if ok_num > 0 {
                        theme::style(theme::fg_green(), bg)
                    } else {
                        theme::style(theme::fg_dim(), bg)
                    };
                    let fail_st = if fail_num > 0 {
                        theme::bold(theme::fg_red(), bg)
                    } else {
                        theme::style(theme::fg_dim(), bg)
                    };
                    let delim_st = theme::style(theme::fg_dim(), bg);
                    out.push(Span::styled(total_part.to_string(), tot_st));
                    out.push(Span::styled(" (", delim_st));
                    out.push(Span::styled(ok_s.to_string(), ok_st));
                    out.push(Span::styled("/", delim_st));
                    out.push(Span::styled(fail_s.to_string(), fail_st));
                    out.push(Span::styled(")", delim_st));
                    if !trail_pad.is_empty() {
                        out.push(Span::styled(trail_pad.to_string(), Style::new().bg(bg)));
                    }
                    return;
                }
            }
        }
    }
    if title == "GPU" {
        // Multi-span `device_alias (MODEL)` coloring in Past Rentals table (restrained neutral + bold alias).
        if let Some((alias, rest)) = clean.split_once(" (") {
            if rest.ends_with(')') {
                out.push(Span::styled(alias.to_string(), theme::bold(theme::fg_bright(), bg)));
                out.push(Span::styled(format!(" ({rest}"), theme::muted(bg)));
                if !trail_pad.is_empty() {
                    out.push(Span::styled(trail_pad.to_string(), theme::bg_fill(bg)));
                }
                return;
            }
        }
    }
    let st = rentals_cell_style(title, t, bg);
    out.push(Span::styled(clean.to_string(), st));
    if !trail_pad.is_empty() {
        out.push(Span::styled(trail_pad.to_string(), theme::bg_fill(bg)));
    }
}

fn render_styled_rentals_table(
    specs: &[(&'static str, Align)],
    rows: &[Vec<String>],
    header_bg: Color,
    header_fg: Color,
    is_active_section: bool,
) -> (Vec<String>, Vec<Line<'static>>) {
    let mut table = Table::new(specs);
    for row in rows {
        table.row(row.iter().map(|c| Some(c.clone())).collect());
    }
    let widths = table.widths();
    let plain = table.lines();
    let last = specs.len().saturating_sub(1);

    let mut styled: Vec<Line<'static>> = Vec::with_capacity(plain.len());
    // Header line
    let hdr_st = if is_active_section {
        theme::table_header_style(header_bg)
    } else if theme::is_mono() {
        theme::section_header_style()
    } else {
        theme::bold(header_fg, header_bg)
    };
    let mut h_spans = Vec::with_capacity(specs.len() * 2);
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
    styled.push(Line::from(h_spans).style(hdr_st));

    // Data rows
    for (row_idx, row) in rows.iter().enumerate() {
        let bg = if is_active_section {
            theme::bg_running(row_idx)
        } else {
            theme::bg_row(row_idx)
        };
        let mut r_spans = Vec::with_capacity(specs.len() * 3);
        for (idx, ((cell, (title, align)), col_w)) in
            row.iter().zip(specs).zip(&widths).enumerate()
        {
            if idx > 0 {
                r_spans.push(Span::styled("  ", theme::bg_fill(bg)));
            }
            let clean = printable(cell);
            let pad = " ".repeat(col_w.saturating_sub(width(&clean)));
            push_rentals_cell_spans(&mut r_spans, title, &clean, &pad, *align, idx == last, bg);
        }
        styled.push(Line::from(r_spans).style(theme::bg_fill(bg)));
    }
    (plain, styled)
}

fn rentals_cell_style(title: &str, cell: &str, bg: Color) -> Style {
    let t = cell.trim();
    if t.is_empty() || t == "-" {
        return theme::dim(bg);
    }
    match title {
        "MACHINE" | "GPU" | "MODEL" => theme::bold(theme::fg_bright(), bg),
        "PROVIDER" | "ACCOUNT" | "RENTED" | "DUR" => theme::style(theme::fg_text(), bg),
        "STATE" => theme::state_style(t, bg),
        "RENTED AT" => theme::muted(bg),
        "SPENT" => theme::bold(theme::fg_amber(), bg),
        "JOBS (OK/FAIL)" | "JOBS" => {
            if t.starts_with("0 ") {
                theme::dim(bg)
            } else {
                theme::style(theme::fg_text(), bg)
            }
        }
        "UTIL" | "UTIL %" => match theme::parse_first_f64(t) {
            Some(pct) => theme::bold(theme::util_color(pct, true), bg),
            None => theme::dim(bg),
        },
        "BRINGUP" | "JOB-PREP" | "TEARDOWN" | "IDLE" => {
            if theme::is_zero_metric(t) {
                theme::dim(bg)
            } else if crate::duration_fmt::parse_compact_secs(t).is_some_and(|s| s >= 60.0) {
                theme::style(theme::fg_amber(), bg)
            } else {
                theme::muted(bg)
            }
        }
        _ => theme::style(theme::fg_text(), bg),
    }
}

/// Builds a structured [`RentalsFrame`] ready for `live.rs` rendering, 2D scrolling, and
/// mouse-hover tooltips.
///
/// Layout inside [`LiveFrame`]:
/// - `panel`: compact 2-line summary banner + Section 1 label (pinned, never scrolls horizontally).
/// - `header`: Section 1 (`Currently Available GPUs`) header bar (scrolls horizontally).
/// - `running_rows`: Section 1 GPU rows (pinned above `separator` when space allows, scrolls horizontally).
/// - `body_rows`: Section 2 (`Past Rentals`) heading, header, and newest-first rows (2D scrollable).
pub fn render_live_frame(snapshot: &RentalsSnapshot) -> RentalsFrame {
    use Align::{Left, Right};

    let banner = summary_banner(snapshot);
    let mut panel = banner.clone();
    panel.push("Currently Available GPUs:".into());
    let mut panel_styled: Vec<Line<'static>> = banner
        .iter()
        .map(|l| theme::styled_summary_banner_line(l))
        .collect();
    panel_styled.push(theme::section_title_line("Currently Available GPUs"));
    let mut panel_rows = vec![None; panel.len()];
    if panel_rows.len() > 1 {
        panel_rows[1] = Some(RentalRowRef::Summary);
    }

    // Section 1: Currently Available GPUs (plain + styled from identical rows).
    let avail_specs = [
        ("MACHINE", Left),
        ("GPU", Left),
        ("PROVIDER", Left),
        ("MODEL", Left),
        ("STATE", Left),
        ("RENTED", Right),
        ("SPENT", Right),
        ("JOBS (OK/FAIL)", Right),
        ("UTIL", Right),
        ("BRINGUP", Right),
        ("JOB-PREP", Right),
        ("TEARDOWN", Right),
    ];
    let mut avail_cells: Vec<Vec<String>> = Vec::new();
    let mut avail_refs: Vec<Option<RentalRowRef>> = Vec::new();
    for (idx, g) in snapshot.local_gpus.iter().enumerate() {
        let rented = g
            .uptime_secs
            .map(format_duration)
            .unwrap_or_else(|| "-".into());
        let util = g
            .gpu_util_pct
            .map(|u| format!("{u}%"))
            .unwrap_or_else(|| "-".into());
        let jobs = if g.jobs_ran > 0 || g.active_jobs > 0 {
            format_jobs_cell(g.jobs_ran, g.jobs_succeeded, g.jobs_failed)
        } else {
            "-".into()
        };
        avail_cells.push(vec![
            printable(&g.machine_alias),
            printable(&g.device_alias),
            "local".into(),
            short_gpu_model(&g.gpu_name, &g.gpu_class),
            printable(&g.state),
            rented,
            "-".into(),
            jobs,
            util,
            "-".into(),
            "-".into(),
            "-".into(),
        ]);
        avail_refs.push(Some(RentalRowRef::Local(idx)));
    }
    for r in &snapshot.active_rentals {
        let wall = r.total_wall_secs(snapshot.generated_at);
        let spent = r
            .effective_spent(snapshot.generated_at)
            .map(|(amt, est)| format_spend(amt, r.billing_unit.as_deref().unwrap_or("USD"), est))
            .unwrap_or_else(|| "-".into());
        let util = format_pct_opt(
            r.overall_util_pct
                .or_else(|| r.overall_util_pct(snapshot.generated_at))
                .or_else(|| r.last_gpu_util_pct.map(f64::from)),
        );
        avail_cells.push(vec![
            printable(&r.machine_alias),
            printable(&r.device_alias),
            display_provider(&r.provider),
            short_gpu_model(&r.gpu_name, &r.gpu_class),
            active_state_cell(r),
            format_duration(wall),
            spent,
            format_jobs_cell(r.jobs_ran, r.jobs_succeeded, r.jobs_failed),
            util,
            format_duration(r.bringup_secs),
            format_duration(r.job_prep_secs),
            format_duration(r.teardown_secs),
        ]);
        avail_refs.push(Some(RentalRowRef::ActiveRental(r.rental_id.clone())));
    }
    let (mut avail_lines, mut avail_styled) = render_styled_rentals_table(
        &avail_specs,
        &avail_cells,
        theme::bg_table_hdr(),
        theme::fg_table_hdr(),
        true,
    );
    let header = if avail_lines.is_empty() {
        String::new()
    } else {
        avail_lines.remove(0)
    };
    let header_styled = if avail_styled.is_empty() {
        None
    } else {
        Some(avail_styled.remove(0))
    };
    let (running_rows, running_styled, running_row_refs) = if avail_lines.is_empty() {
        let bg = theme::bg_canvas();
        (
            vec!["(no active GPUs)".into()],
            vec![Line::from(Span::styled("(no active GPUs)", theme::dim(bg)))
                .style(theme::bg_fill(bg))],
            vec![None],
        )
    } else {
        (avail_lines, avail_styled, avail_refs)
    };
    let running_keys = vec![RowKey::Plugin; running_rows.len()];

    // Section 2: Past Rentals (heading + styled column header + zebra rows).
    let mut body_rows = Vec::new();
    let mut body_styled: Vec<Line<'static>> = Vec::new();
    let mut body_row_refs = Vec::new();
    let past_title = format!("Past Rentals ({})", snapshot.past_rentals.len());
    body_rows.push(format!("{past_title}:"));
    body_styled.push(theme::section_title_line(&past_title));
    body_row_refs.push(None);

    if snapshot.past_rentals.is_empty() {
        let bg = theme::bg_canvas();
        body_rows.push("  (no past rentals recorded yet)".into());
        body_styled.push(
            Line::from(Span::styled(
                "  (no past rentals recorded yet)",
                theme::dim(bg),
            ))
            .style(theme::bg_fill(bg)),
        );
        body_row_refs.push(None);
    } else {
        let past_specs = [
            ("RENTED AT", Left),
            ("DUR", Right),
            ("PROVIDER", Left),
            ("GPU", Left),
            ("ACCOUNT", Left),
            ("SPENT", Right),
            ("JOBS", Right),
            ("UTIL %", Right),
            ("BRINGUP", Right),
            ("JOB-PREP", Right),
            ("TEARDOWN", Right),
            ("IDLE", Right),
        ];
        let mut past_cells: Vec<Vec<String>> = Vec::with_capacity(snapshot.past_rentals.len());
        let mut past_refs: Vec<Option<RentalRowRef>> = vec![None];
        for r in &snapshot.past_rentals {
            let wall = r.total_wall_secs(snapshot.generated_at);
            let model = short_gpu_model(&r.gpu_name, &r.gpu_class);
            let gpu_label = if r.device_alias.trim().is_empty() {
                model
            } else {
                format!("{} ({model})", printable(&r.device_alias))
            };
            let account = r
                .account
                .as_deref()
                .filter(|a| !a.trim().is_empty())
                .map(format_compact_account_cell)
                .unwrap_or_else(|| "-".into());
            let spent = r
                .effective_spent(snapshot.generated_at)
                .map(|(amt, est)| format_spend(amt, r.billing_unit.as_deref().unwrap_or("USD"), est))
                .unwrap_or_else(|| "-".into());
            let util = format_pct_opt(
                r.overall_util_pct
                    .or_else(|| r.overall_util_pct(snapshot.generated_at)),
            );
            past_cells.push(vec![
                format_rented_at_short(r.rented_at),
                format_duration(wall),
                display_provider(&r.provider),
                gpu_label,
                account,
                spent,
                format_jobs_cell(r.jobs_ran, r.jobs_succeeded, r.jobs_failed),
                util,
                format_duration(r.bringup_secs),
                format_duration(r.job_prep_secs),
                format_duration(r.teardown_secs),
                format_duration(r.idle_secs),
            ]);
            past_refs.push(Some(RentalRowRef::PastRental(r.rental_id.clone())));
        }
        let (past_lines, past_styled) = render_styled_rentals_table(
            &past_specs,
            &past_cells,
            theme::bg_section_hdr(),
            theme::fg_section_hdr(),
            false,
        );
        body_rows.extend(past_lines);
        body_styled.extend(past_styled);
        body_row_refs.extend(past_refs);
    }
    let body_keys = vec![RowKey::Plugin; body_rows.len()];

    let table_width = std::iter::once(&header)
        .chain(&running_rows)
        .chain(&body_rows)
        .map(|l| width(&printable_cow(l)))
        .max()
        .unwrap_or(0);
    let separator = if running_rows.is_empty() {
        String::new()
    } else {
        "-".repeat(table_width.max(80))
    };

    RentalsFrame {
        live: LiveFrame {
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
            table_width,
        },
        panel_rows,
        running_rows: running_row_refs,
        body_rows: body_row_refs,
    }
}

/// Optional [`PluginTabView`] projection for callers that reuse `status_view::plugin_tab_frame`.
pub fn to_plugin_tab_view(snapshot: &RentalsSnapshot) -> PluginTabView {
    let mut panel = summary_banner(snapshot);
    panel.push("Currently Available GPUs:".into());
    let (avail_lines, _) = available_gpus_table(snapshot);
    panel.extend(avail_lines);

    let columns = vec![
        PluginTableColumn { title: "RENTED AT".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "DUR".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "PROVIDER".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "GPU".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "ACCOUNT".into(), align: PluginAlign::Left },
        PluginTableColumn { title: "SPENT".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "JOBS".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "UTIL %".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "BRINGUP".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "JOB-PREP".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "TEARDOWN".into(), align: PluginAlign::Right },
        PluginTableColumn { title: "IDLE".into(), align: PluginAlign::Right },
    ];

    let body_rows: Vec<Vec<String>> = snapshot
        .past_rentals
        .iter()
        .map(|r| {
            let wall = r.total_wall_secs(snapshot.generated_at);
            let model = short_gpu_model(&r.gpu_name, &r.gpu_class);
            let gpu_label = if r.device_alias.trim().is_empty() {
                model
            } else {
                format!("{} ({model})", printable(&r.device_alias))
            };
            let account = r
                .account
                .as_deref()
                .filter(|a| !a.trim().is_empty())
                .map(format_compact_account_cell)
                .unwrap_or_else(|| "-".into());
            let spent = r
                .effective_spent(snapshot.generated_at)
                .map(|(amt, est)| format_spend(amt, r.billing_unit.as_deref().unwrap_or("USD"), est))
                .unwrap_or_else(|| "-".into());
            let util = format_pct_opt(
                r.overall_util_pct
                    .or_else(|| r.overall_util_pct(snapshot.generated_at)),
            );
            vec![
                format_rented_at_short(r.rented_at),
                format_duration(wall),
                display_provider(&r.provider),
                gpu_label,
                account,
                spent,
                format_jobs_cell(r.jobs_ran, r.jobs_succeeded, r.jobs_failed),
                util,
                format_duration(r.bringup_secs),
                format_duration(r.job_prep_secs),
                format_duration(r.teardown_secs),
                format_duration(r.idle_secs),
            ]
        })
        .collect();

    PluginTabView {
        tab_id: GPUS_TAB_ID.into(),
        plugin: "gpu-switch".into(),
        title: GPUS_TAB_TITLE.into(),
        panel,
        columns,
        running_rows: Vec::new(),
        body_rows,
        running_tooltips: Vec::new(),
        body_tooltips: Vec::new(),
        warnings: Vec::new(),
        updated_at: snapshot.generated_at,
    }
}

/// Builds the full hover [`Tooltip`] for one row of the `GPUs` tab, exposing full raw
/// `instance_id`, full NVML device name, `cost_per_hour`, exact timestamps, cancelled/preempted
/// counts, and waste percentages.
pub fn row_tooltip(snapshot: &RentalsSnapshot, row: &RentalRowRef) -> Option<Tooltip> {
    match row {
        RentalRowRef::Summary => Some(summary_tooltip(snapshot)),
        RentalRowRef::Local(idx) => {
            let g = snapshot.local_gpus.get(*idx)?;
            Some(local_gpu_tooltip(g))
        }
        RentalRowRef::ActiveRental(id) => {
            let r = snapshot.active_rentals.iter().find(|r| &r.rental_id == id)?;
            Some(rental_record_tooltip(r, snapshot.generated_at))
        }
        RentalRowRef::PastRental(id) => {
            let r = snapshot.past_rentals.iter().find(|r| &r.rental_id == id)?;
            Some(rental_record_tooltip(r, snapshot.generated_at))
        }
    }
}

/// Resolves a terminal mouse position `(mouse_col, mouse_row)` over a rendered [`RentalsFrame`]
/// into its hover [`Tooltip`] (matching `live.rs`'s `LiveLayout::compute_with_tabs` geometry).
#[allow(clippy::too_many_arguments)]
pub fn hover_tooltip(
    frame: &RentalsFrame,
    snapshot: &RentalsSnapshot,
    window: Window,
    screen_rows: usize,
    tab_bar_rows: usize,
    _mouse_col: u16,
    mouse_row: u16,
) -> Option<Tooltip> {
    let layout = LiveLayout::compute_with_tabs(&frame.live, screen_rows, tab_bar_rows);
    let y = usize::from(mouse_row);
    let usable_end = screen_rows.saturating_sub(1);
    if y >= usable_end || y < tab_bar_rows {
        return None;
    }

    let panel_end = tab_bar_rows + layout.panel_rows;
    if y < panel_end {
        let row_ref = frame.panel_rows.get(y - tab_bar_rows)?.as_ref()?;
        return row_tooltip(snapshot, row_ref);
    }

    let table_start = layout.header_y + layout.header_rows;
    if y < table_start {
        return None;
    }

    let row_ref = if layout.pin_running {
        let run_end = table_start + frame.live.running_rows.len();
        if y < run_end {
            frame.running_rows.get(y - table_start)?.as_ref()?
        } else {
            let body_start = table_start + layout.pinned_rows;
            if y < body_start {
                return None; // dashed separator
            }
            frame
                .body_rows
                .get(window.top + (y - body_start))?
                .as_ref()?
        }
    } else {
        let combined_idx = window.top + (y - table_start);
        let run_len = frame.live.running_rows.len();
        let sep_len = usize::from(!frame.live.separator.is_empty());
        if combined_idx < run_len {
            frame.running_rows.get(combined_idx)?.as_ref()?
        } else if sep_len > 0 && combined_idx == run_len {
            return None; // dashed separator
        } else {
            frame
                .body_rows
                .get(combined_idx - run_len - sep_len)?
                .as_ref()?
        }
    };

    row_tooltip(snapshot, row_ref)
}

fn summary_tooltip(snapshot: &RentalsSnapshot) -> Tooltip {
    let s = &snapshot.summary;
    let wall = s.total_wall_secs;
    let lines = vec![
        format!("total wall:    {}", format_duration_exact(wall)),
        format!(
            "bringup waste: {} ({})",
            format_duration_exact(s.total_bringup_secs),
            format_waste_pct(s.total_bringup_secs, wall),
        ),
        format!(
            "job-prep:      {} ({})",
            format_duration_exact(s.total_job_prep_secs),
            format_waste_pct(s.total_job_prep_secs, wall),
        ),
        format!(
            "teardown:      {} ({})",
            format_duration_exact(s.total_teardown_secs),
            format_waste_pct(s.total_teardown_secs, wall),
        ),
        format!(
            "duty / util:   {} / {}",
            format_pct_opt(s.overall_duty_pct),
            format_pct_opt(s.overall_util_pct),
        ),
    ];
    Tooltip {
        title: Some("RENTALS SUMMARY".into()),
        lines,
        wrap: false,
    }
}

fn local_gpu_tooltip(g: &LocalGpuSummary) -> Tooltip {
    let mut lines = vec![
        format!(
            "machine/gpu:   {} / {} (ordinal {})",
            printable(&g.machine_alias),
            printable(&g.device_alias),
            g.device_ordinal
        ),
        format!(
            "gpu_name:      {} [{}]",
            printable(&g.gpu_name),
            printable(&g.gpu_class)
        ),
        format!(
            "state:         {} (active jobs: {})",
            printable(&g.state),
            g.active_jobs
        ),
    ];
    if let Some(u) = g.uptime_secs {
        lines.push(format!("uptime:        {}", format_duration_exact(u)));
    }
    if let (Some(used), Some(total)) = (g.vram_used_bytes, g.vram_total_bytes) {
        lines.push(format!(
            "vram:          {:.1} / {:.1} GiB",
            used as f64 / (1u64 << 30) as f64,
            total as f64 / (1u64 << 30) as f64
        ));
    }
    let mut telem = Vec::new();
    if let Some(u) = g.gpu_util_pct {
        telem.push(format!("util {u}%"));
    }
    if let Some(p) = g.power_watts {
        match g.power_limit_watts {
            Some(lim) => telem.push(format!("power {p:.0}/{lim:.0} W")),
            None => telem.push(format!("power {p:.0} W")),
        }
    }
    if let Some(t) = g.temp_c {
        telem.push(format!("temp {t} C"));
    }
    if !telem.is_empty() {
        lines.push(format!("telemetry:     {}", telem.join(" | ")));
    }
    lines.push(format!(
        "jobs:          {} ran | {} ok | {} fail",
        g.jobs_ran, g.jobs_succeeded, g.jobs_failed
    ));
    if let Some(note) = g.note.as_deref().filter(|s| !s.trim().is_empty()) {
        lines.push(format!("note:          {}", printable(note)));
    }
    Tooltip {
        title: Some(format!("{} (local)", printable(&g.device_alias))),
        lines,
        wrap: false,
    }
}

fn rental_record_tooltip(r: &RentalRecord, now_ts: f64) -> Tooltip {
    let wall = r.total_wall_secs(now_ts);
    let unit = r.billing_unit.as_deref().unwrap_or("USD");
    let trust_str = if r.trusted { "trusted" } else { "untrusted" };
    let tier_str = if r.interruptible { "spot" } else { "fixed" };
    let opsec_str = if r.opsec_only { ", opsec-only" } else { "" };

    let mut lines = vec![
        format!("rental_id:     {}", printable(&r.rental_id)),
        format!(
            "machine/gpu:   {} / {} (ordinal {})",
            printable(&r.machine_alias),
            printable(&r.device_alias),
            r.device_ordinal
        ),
        format!("provider:      {} ({})", display_provider(&r.provider), printable(&r.provider)),
        format!("instance_id:   {}", printable(&r.raw_instance_id)),
        format!("wire_gpu_id:   {}", printable(&r.wire_gpu_id)),
        format!(
            "gpu_name:      {} [{}]{}",
            printable(&r.gpu_name),
            printable(&r.gpu_class),
            if r.vram_total_bytes > 0 {
                format!(" ({:.1} GiB)", r.vram_total_bytes as f64 / (1u64 << 30) as f64)
            } else {
                String::new()
            }
        ),
        format!("policy:        {trust_str}, {tier_str}{opsec_str}"),
        format!(
            "state:         {}{}",
            printable(&r.state),
            if r.active_jobs > 0 {
                format!(" ({} active job(s))", r.active_jobs)
            } else {
                String::new()
            }
        ),
    ];

    if let Some(acct) = r.account.as_deref().filter(|s| !s.trim().is_empty()) {
        lines.push(format!("account:       {}", printable(acct)));
    }
    if let Some(owner) = r.owner_agent_id.as_deref().filter(|s| !s.trim().is_empty()) {
        lines.push(format!("owner:         {}", printable(owner)));
    }
    if r.cost_per_hour.is_some() || r.effective_spent(now_ts).is_some() {
        let rate_part = r
            .cost_per_hour
            .map(|rate| format!("{}/hr", format_spend(rate, unit, false)))
            .unwrap_or_else(|| "-".into());
        let spent_part = r
            .effective_spent(now_ts)
            .map(|(amt, est)| {
                let tag = if est { " (estimated)" } else { "" };
                format!("{}{tag}", format_spend(amt, unit, est))
            })
            .unwrap_or_else(|| "-".into());
        lines.push(format!("billing:       rate {rate_part} | spent {spent_part}"));
    }

    lines.push(format!("rented_at:     {}", local_time::text(r.rented_at)));
    if let Some(ready) = r.first_ready_at {
        lines.push(format!("first_ready:   {}", local_time::text(ready)));
    }
    if let Some(drain) = r.draining_started_at {
        lines.push(format!("draining_at:   {}", local_time::text(drain)));
    }
    if let Some(ended) = r.ended_at {
        lines.push(format!("ended_at:      {}", local_time::text(ended)));
    }
    lines.push(format!("duration:      {}", format_duration_exact(wall)));

    lines.push(format!(
        "jobs:          {} ran | {} ok | {} fail | {} cancelled | {} preempted",
        r.jobs_ran, r.jobs_succeeded, r.jobs_failed, r.jobs_cancelled, r.jobs_preempted
    ));

    let overall = format_pct_opt(r.overall_util_pct.or_else(|| r.overall_util_pct(now_ts)));
    let busy = format_pct_opt(r.busy_util_pct.or_else(|| r.busy_util_pct()));
    let duty = format_pct_opt(r.duty_pct.or_else(|| r.duty_pct(now_ts)));
    lines.push(format!(
        "utilisation:   overall {overall} | busy {busy} | duty {duty}"
    ));

    lines.push(format!(
        "compute:       active {} | effective {} ({})",
        format_duration_exact(r.active_job_secs),
        format_duration_exact(r.effective_compute_secs),
        format_waste_pct(r.effective_compute_secs, wall),
    ));
    lines.push(format!(
        "bringup waste: {} ({})",
        format_duration_exact(r.bringup_secs),
        format_waste_pct(r.bringup_secs, wall),
    ));
    lines.push(format!(
        "job-prep:      {} ({}) [in-lease {}, waiting {}]",
        format_duration_exact(r.job_prep_secs),
        format_waste_pct(r.job_prep_secs, wall),
        format_duration_exact(r.in_lease_job_prep_secs),
        format_duration_exact(r.ready_waiting_prep_secs),
    ));
    let prov_td = if r.provider_teardown_secs > 0.0 {
        format!(", provider {}", format_duration_exact(r.provider_teardown_secs))
    } else {
        String::new()
    };
    lines.push(format!(
        "teardown:      {} ({}) [cleaning {}, draining {}{prov_td}]",
        format_duration_exact(r.teardown_secs),
        format_waste_pct(r.teardown_secs, wall),
        format_duration_exact(r.cleaning_secs),
        format_duration_exact(r.draining_secs),
    ));
    lines.push(format!(
        "idle:          {} ({})",
        format_duration_exact(r.idle_secs),
        format_waste_pct(r.idle_secs, wall),
    ));
    if r.unhealthy_secs > 0.0 {
        lines.push(format!(
            "unhealthy:     {} ({})",
            format_duration_exact(r.unhealthy_secs),
            format_waste_pct(r.unhealthy_secs, wall),
        ));
    }
    if let Some(w) = r.mean_power_watts() {
        lines.push(format!(
            "power/energy:  mean {w:.0} W | {:.1} kJ",
            r.energy_joules / 1000.0
        ));
    }
    if let Some(note) = r.note.as_deref().filter(|s| !s.trim().is_empty()) {
        lines.push(format!("note:          {}", printable(note)));
    }

    Tooltip {
        title: Some(format!(
            "{} ({})",
            printable(&r.device_alias),
            display_provider(&r.provider)
        )),
        lines,
        wrap: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ExternalGpuState, MachineBilling};
    use crate::switch::rentals::{RentalJobOutcome, RentalLedger, RentalRegistration};

    fn build_sample_snapshot() -> (RentalsSnapshot, String, String) {
        let t0 = 1_766_700_000.0;
        let mut ledger = RentalLedger::new();

        let past_uid = "colab-raw-uid-9f8e7d6c5b4a3210-secret";
        let active_uid = "nebius-raw-uid-e00123456789abcdef";

        // Past Colab rental
        let reg_past = RentalRegistration {
            wire_gpu_id: format!("colab-{past_uid}:0"),
            provider: "colab".into(),
            raw_instance_id: past_uid.into(),
            device_ordinal: 0,
            gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
            gpu_class: Some("rtx_pro_6000".into()),
            vram_total_bytes: 96u64 << 30,
            trusted: false,
            interruptible: true,
            opsec_only: true,
            billing: Some(MachineBilling {
                account: "acc_sirati_tw".into(),
                unit: "CU".into(),
                cost_per_hour: 10.0,
                remaining_budget: Some(150.0),
                spent: Some(0.0),
            }),
            provision_started_at: Some(t0),
            state: ExternalGpuState::Provisioning,
            owner_agent_id: Some("T3-past-owner-uuid".into()),
            ..Default::default()
        };
        let past_wire = reg_past.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg_past, t0);
        ledger.on_gpu_state_changed(&past_wire, ExternalGpuState::Ready, t0 + 35.0);
        ledger.on_job_admitted(&past_wire, t0 + 35.0);
        ledger.on_gpu_telemetry(&past_wire, Some(0), Some(60.0), Some(2.0), 1, false, t0 + 39.0);
        ledger.on_gpu_telemetry(&past_wire, Some(99), Some(450.0), Some(14.0), 1, false, t0 + 139.0);
        ledger.on_job_finished(&past_wire, RentalJobOutcome::Done, 104.0, 4.0, t0 + 139.0);
        ledger.on_gpu_state_changed(&past_wire, ExternalGpuState::Cleaning, t0 + 139.0);
        ledger.on_gpu_state_changed(&past_wire, ExternalGpuState::Ready, t0 + 141.0);
        ledger.on_gpu_telemetry(&past_wire, Some(0), Some(50.0), Some(14.5), 0, true, t0 + 149.0);
        ledger.on_job_admitted(&past_wire, t0 + 149.0);
        ledger.on_gpu_telemetry(&past_wire, Some(90), Some(410.0), Some(16.0), 1, false, t0 + 172.0);
        ledger.on_job_finished(&past_wire, RentalJobOutcome::Preempted, 23.0, 3.0, t0 + 172.0);
        ledger.on_gpu_state_changed(&past_wire, ExternalGpuState::Draining, t0 + 172.0);
        ledger.on_gpu_unregistered(&past_wire, Some(142.50), t0 + 184.0);

        // Active Nebius rental
        let reg_active = RentalRegistration {
            wire_gpu_id: format!("nebius-{active_uid}:0"),
            provider: "nebius".into(),
            raw_instance_id: active_uid.into(),
            device_ordinal: 0,
            gpu_name: "NVIDIA H100 80GB HBM3".into(),
            gpu_class: Some("h100".into()),
            vram_total_bytes: 80u64 << 30,
            trusted: false,
            interruptible: false,
            opsec_only: true,
            billing: Some(MachineBilling {
                account: "nebius-eu".into(),
                unit: "USD".into(),
                cost_per_hour: 2.80,
                remaining_budget: Some(500.0),
                spent: Some(12.40),
            }),
            state: ExternalGpuState::Provisioning,
            owner_agent_id: Some("T3-active-owner-uuid".into()),
            ..Default::default()
        };
        let active_wire = reg_active.wire_gpu_id.clone();
        ledger.on_gpu_registered(reg_active, t0 + 200.0);
        ledger.on_gpu_state_changed(&active_wire, ExternalGpuState::Ready, t0 + 240.0);
        ledger.on_job_admitted(&active_wire, t0 + 240.0);
        ledger.on_gpu_telemetry(&active_wire, Some(95), Some(620.0), Some(12.40), 1, false, t0 + 540.0);

        let local = LocalGpuSummary {
            machine_alias: "papa".into(),
            device_alias: "papa:0".into(),
            device_ordinal: 0,
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            gpu_class: "rtx_5090".into(),
            state: "ready".into(),
            vram_used_bytes: Some(2u64 << 30),
            vram_total_bytes: Some(32u64 << 30),
            gpu_util_pct: Some(15),
            power_watts: Some(85.0),
            power_limit_watts: Some(575.0),
            temp_c: Some(42),
            active_jobs: 0,
            jobs_ran: 10,
            jobs_succeeded: 9,
            jobs_failed: 1,
            uptime_secs: None,
            note: None,
        };

        let snap = ledger.snapshot_with_local(t0 + 540.0, vec![local]);
        (snap, past_uid.into(), active_uid.into())
    }

    #[test]
    fn renders_clean_aligned_tables_without_raw_uids_and_exposes_uids_in_tooltips() {
        let (snap, past_uid, active_uid) = build_sample_snapshot();

        // 1. CLI view renders both sections + grouped spend banner with zero raw UIDs.
        let cli_lines = render_cli(&snap);
        let joined = cli_lines.join("\n");
        assert!(joined.contains("142.50 CU"), "{joined}");
        assert!(joined.contains("$12.40"), "{joined}");
        assert!(joined.contains("Currently Available GPUs"), "{joined}");
        assert!(joined.contains("Past Rentals (1)"), "{joined}");
        assert!(joined.contains("papa:0"), "{joined}");
        assert!(joined.contains("RTX 5090"), "{joined}");
        assert!(joined.contains("nebius-1:0"), "{joined}");
        assert!(joined.contains("Nebius"), "{joined}");
        assert!(joined.contains("Google Colab"), "{joined}");
        assert!(joined.contains("RTX PRO 6000"), "{joined}");
        assert!(!joined.contains(&past_uid), "raw past UID leaked into table:\n{joined}");
        assert!(!joined.contains(&active_uid), "raw active UID leaked into table:\n{joined}");

        // 2. LiveFrame has aligned panel, header, running rows, separator, and body rows.
        let frame = render_live_frame(&snap);
        assert_eq!(frame.panel_rows.len(), frame.live.panel.len());
        assert_eq!(frame.running_rows.len(), frame.live.running_rows.len());
        assert_eq!(frame.body_rows.len(), frame.live.body_rows.len());
        assert!(frame.live.header.contains("MACHINE"));
        assert!(frame.live.header.contains("BRINGUP"));
        assert!(frame.live.header.contains("JOB-PREP"));
        assert!(frame.live.header.contains("TEARDOWN"));
        for line in frame
            .live
            .panel
            .iter()
            .chain(std::iter::once(&frame.live.header))
            .chain(&frame.live.running_rows)
            .chain(&frame.live.body_rows)
        {
            assert!(!line.contains(&past_uid), "raw past UID leaked: {line}");
            assert!(!line.contains(&active_uid), "raw active UID leaked: {line}");
        }

        // 3. Hover tooltips expose full raw instance_id, full NVML name, rate, timestamps,
        //    preempted/cancelled counts, and waste percentages.
        let screen_rows = 30;
        let tab_bar_rows = 1;
        let layout = LiveLayout::compute_with_tabs(&frame.live, screen_rows, tab_bar_rows);
        assert!(layout.pin_running);
        let table_start = layout.header_y + layout.header_rows;

        // Hover local GPU row (row 0 of running_rows)
        let local_tip = hover_tooltip(
            &frame,
            &snap,
            Window::default(),
            screen_rows,
            tab_bar_rows,
            5,
            table_start as u16,
        )
        .expect("local GPU tooltip");
        let local_text = local_tip.lines.join("\n");
        assert!(local_text.contains("NVIDIA GeForce RTX 5090"), "{local_text}");

        // Hover active Nebius rental row (row 1 of running_rows)
        let active_tip = hover_tooltip(
            &frame,
            &snap,
            Window::default(),
            screen_rows,
            tab_bar_rows,
            5,
            (table_start + 1) as u16,
        )
        .expect("active rental tooltip");
        let active_text = active_tip.lines.join("\n");
        assert!(active_text.contains(&active_uid), "{active_text}");
        assert!(active_text.contains("NVIDIA H100 80GB HBM3"), "{active_text}");
        assert!(active_text.contains("$2.80/hr"), "{active_text}");
        assert!(active_text.contains("owner:         T3-active-owner-uuid"), "{active_text}");
        assert!(active_text.contains("bringup waste:"), "{active_text}");

        // Hover past Colab rental row: body_rows[0] = "Past Rentals (1):", body_rows[1] = header, body_rows[2] = row
        let body_start = table_start + layout.pinned_rows;
        let past_tip = hover_tooltip(
            &frame,
            &snap,
            Window::default(),
            screen_rows,
            tab_bar_rows,
            5,
            (body_start + 2) as u16,
        )
        .expect("past rental tooltip");
        let past_text = past_tip.lines.join("\n");
        assert!(past_text.contains(&past_uid), "{past_text}");
        assert!(
            past_text.contains("NVIDIA RTX PRO 6000 Blackwell Server Edition"),
            "{past_text}"
        );
        assert!(past_text.contains("10.00 CU/hr"), "{past_text}");
        assert!(past_text.contains("owner:         T3-past-owner-uuid"), "{past_text}");
        assert!(past_text.contains("1 preempted"), "{past_text}");
        assert!(past_text.contains("0 cancelled"), "{past_text}");
        assert!(past_text.contains("duration:      3m04s"), "{past_text}");
        assert!(past_text.contains("bringup waste: 35s"), "{past_text}");
        assert!(past_text.contains("job-prep:      15s"), "{past_text}");
        assert!(past_text.contains("teardown:      14s"), "{past_text}");
        assert!(past_text.contains("rented_at:"), "{past_text}");
        assert!(past_text.contains("ended_at:"), "{past_text}");
    }

    #[test]
    fn compact_table_durations_and_detailed_tooltips_cover_local_uptime_and_long_rentals() {
        assert_eq!(format_duration(61.0), "1m01s");
        assert_eq!(format_duration(601.0), "10m01");
        assert_eq!(format_duration(36_600.0), "10h10");
        assert_eq!(format_duration(91_381.0), "1d01h");
        assert_eq!(format_duration(26_006_400.0), "10M01");

        let local = LocalGpuSummary {
            machine_alias: "papa".into(),
            device_alias: "papa:0".into(),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            gpu_class: "rtx_5090".into(),
            state: "ready".into(),
            uptime_secs: Some(91_381.0),
            ..Default::default()
        };
        let tip = local_gpu_tooltip(&local);
        let text = tip.lines.join("\n");
        assert!(text.contains("uptime:        1d 1h23m01s"), "{text}");

        // Long waste cells including months (`1M00d`, `10M01`) style amber (>= 60s).
        theme::with_colors_enabled(true, || {
            let bg = theme::bg_canvas();
            assert_eq!(
                rentals_cell_style("IDLE", "1M00d", bg),
                theme::style(theme::fg_amber(), bg)
            );
            assert_eq!(
                rentals_cell_style("BRINGUP", "10m00", bg),
                theme::style(theme::fg_amber(), bg)
            );
            assert_eq!(
                rentals_cell_style("TEARDOWN", "45s", bg),
                theme::muted(bg)
            );
        });
    }

    #[test]
    fn provider_and_model_formatters_handle_known_and_custom_values() {
        assert_eq!(display_provider("local"), "local");
        assert_eq!(display_provider("colab"), "Google Colab");
        assert_eq!(display_provider("nebius"), "Nebius");
        assert_eq!(display_provider("vast"), "Vast.ai");
        assert_eq!(display_provider("gcp"), "GCP");
        assert_eq!(short_gpu_model("NVIDIA GeForce RTX 5090", ""), "RTX 5090");
        assert_eq!(
            short_gpu_model("NVIDIA RTX PRO 6000 Blackwell Server Edition", "rtx_pro_6000"),
            "RTX PRO 6000"
        );
        assert_eq!(
            short_gpu_model("NVIDIA RTX PRO 5000 Blackwell", "rtx_pro_5000"),
            "RTX PRO 5000"
        );
        assert_eq!(short_gpu_model("NVIDIA RTX A6000", "rtx_a6000"), "RTX A6000");
        assert_eq!(short_gpu_model("NVIDIA B200", "b200"), "B200");
        assert_eq!(short_gpu_model("", ""), "-");
        assert_eq!(format_spend(142.5, "CU", false), "142.50 CU");
        assert_eq!(format_spend(12.4, "USD", false), "$12.40");
        assert_eq!(format_spend(3.25, "USD", true), "~$3.25");
    }

    #[test]
    fn empty_snapshot_short_screen_hover_and_local_card_projection_work_cleanly() {
        let empty = RentalsSnapshot::default();
        let cli = render_cli(&empty).join("\n");
        assert!(cli.contains("GPUs: 0 active"));
        assert!(cli.contains("(no past rentals recorded yet)"));
        let empty_frame = render_live_frame(&empty);
        assert_eq!(empty_frame.live.running_rows, vec!["(no active GPUs)"]);

        // Short screen disables pinned running rows; scrolling still resolves past-rental tooltips.
        let (snap, past_uid, _) = build_sample_snapshot();
        let frame = render_live_frame(&snap);
        let short_rows = 10;
        let tab_bar_rows = 1;
        let layout = LiveLayout::compute_with_tabs(&frame.live, short_rows, tab_bar_rows);
        assert!(!layout.pin_running);
        let table_start = layout.header_y + layout.header_rows;
        // Combined indices: 0=local, 1=active, 2=separator, 3="Past Rentals (1):", 4=header, 5=past row.
        let scrolled = Window { top: 3, left: 0 };
        let tip = hover_tooltip(
            &frame,
            &snap,
            scrolled,
            short_rows,
            tab_bar_rows,
            4,
            (table_start + 2) as u16,
        )
        .expect("scrolled past rental tooltip");
        assert!(tip.lines.join("\n").contains(&past_uid));

        // PluginTabView projection preserves tab identity and hides raw UIDs.
        let plugin_tab = to_plugin_tab_view(&snap);
        assert_eq!(plugin_tab.tab_id, GPUS_TAB_ID);
        assert_eq!(plugin_tab.title, GPUS_TAB_TITLE);
        assert_eq!(plugin_tab.body_rows.len(), 1);
        assert!(!plugin_tab.body_rows[0].join(" ").contains(&past_uid));

        // Local GPU summary projection from NVML Card & Unavailable states.
        let card = crate::protocol::Card {
            name: "NVIDIA GeForce RTX 5090".into(),
            power_draw: 120.0,
            power_limit: 575.0,
            temperature: 45,
            utilization: 33,
            memory_used_mib: 4096,
            memory_total_mib: 32768,
            ..Default::default()
        };
        let local_ready =
            local_gpu_from_card_and_jobs(&Telemetry::Read(card.clone()), "idle", &[], "papa");
        assert_eq!(local_ready.device_alias, "papa:0");
        assert_eq!(local_ready.gpu_class, "rtx_5090");
        assert_eq!(local_ready.state, "ready");

        let local_serving =
            local_gpu_from_card_and_jobs(&Telemetry::Read(card), "ninfer", &[], "papa");
        assert_eq!(local_serving.state, "serving");

        let local_unavail = local_gpu_from_card_and_jobs(
            &Telemetry::Unavailable {
                error: "NVML error".into(),
            },
            "idle",
            &[],
            "papa",
        );
        assert_eq!(local_unavail.state, "unavailable");
        assert_eq!(local_unavail.note.as_deref(), Some("NVML error"));
    }
}
