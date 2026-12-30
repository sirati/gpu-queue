//! Native `Disks` Overview tab renderer and CLI formatter (`gpu-run disks`).
//!
//! Renders:
//! 1. Summary banner (active rented disks, leaking stopped/detached count, active storage,
//!    hourly/monthly burn rate, and cumulative historical + active spend across all providers).
//! 2. Section 1: Currently Rented Disks (leaking `stopped_instance` / `detached` disks first so
//!    indefinitely-billing storage stands out immediately).
//! 3. Section 2: Past Disks (newest deleted first, with permanent cross-reboot spend & leak history).
//! 4. Per-row hover tooltip lookup exposing full raw `disk_id`, `raw_disk_id`, attached instance ID,
//!    region/zone, exact hourly & per-GiB-month rate, `auto_delete`, timestamps, and owner agent.

use crate::cells::{printable, width};
use crate::live::{LiveLayout, Window};
use crate::local_time;
use crate::protocol::HOURS_PER_MONTH;
use crate::rentals_view::{display_provider, format_duration, format_spend};
use crate::status_view::{Align, LiveFrame, RowKey, Table, Tooltip};
use crate::switch::disks::{DiskRecord, DisksSnapshot};
use crate::theme;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

/// Tab identifier for the native `Disks` overview tab in `gpu-run status --live`.
pub const DISKS_TAB_ID: &str = "disks";

/// Tab display title in the top tab bar of `gpu-run status --live`.
pub const DISKS_TAB_TITLE: &str = "Disks";

/// Identifies which row of a rendered [`DisksFrame`] was hovered for lazy tooltip lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiskRowRef {
    ActiveDisk(String),
    PastDisk(String),
}

/// Structured live-TUI frame for the native `Disks` tab, pairing a standard [`LiveFrame`]
/// with 1:1 row metadata for hover tooltips.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DisksFrame {
    pub live: LiveFrame,
    pub panel_rows: Vec<Option<DiskRowRef>>,
    pub running_rows: Vec<Option<DiskRowRef>>,
    pub body_rows: Vec<Option<DiskRowRef>>,
}

/// Formats a byte capacity concisely (`50 GiB`, `1.5 TiB`, `512 MiB`).
pub fn format_disk_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    if bytes == 0 {
        return "0 B".into();
    }
    let b = bytes as f64;
    if b >= TIB {
        let v = b / TIB;
        if (v - v.round()).abs() < 0.05 {
            format!("{:.0} TiB", v)
        } else {
            format!("{v:.1} TiB")
        }
    } else if b >= GIB {
        let v = b / GIB;
        if v >= 100.0 || (v - v.round()).abs() < 0.05 {
            format!("{:.0} GiB", v)
        } else {
            format!("{v:.1} GiB")
        }
    } else if b >= MIB {
        format!("{:.0} MiB", b / MIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_rate_cell(r: &DiskRecord) -> String {
    let unit = r.billing_unit.as_deref().unwrap_or("USD");
    let Some(hourly) = r.effective_cost_per_hour() else {
        return "-".into();
    };
    if hourly <= 0.0 {
        return "free".into();
    }
    let monthly = hourly * HOURS_PER_MONTH;
    match unit.trim().to_ascii_uppercase().as_str() {
        "USD" | "$" => {
            if hourly >= 0.05 {
                format!("${hourly:.3}/h")
            } else {
                format!("${monthly:.2}/mo")
            }
        }
        "EUR" | "€" => {
            if hourly >= 0.05 {
                format!("€{hourly:.3}/h")
            } else {
                format!("€{monthly:.2}/mo")
            }
        }
        u => format!("{hourly:.3} {u}/h"),
    }
}

fn format_disk_kind(r: &DiskRecord) -> String {
    match r.kind.as_str() {
        "instance_disk" => "inst-disk".into(),
        "volume" => "volume".into(),
        "hyperdisk" => "hyperdisk".into(),
        "block_disk" => "block".into(),
        "ephemeral" => "ephemeral".into(),
        _ => "other".into(),
    }
}

fn format_active_state_cell(r: &DiskRecord) -> String {
    match r.state.as_str() {
        "stopped_instance" => "stopped!".into(),
        "detached" => "detached!".into(),
        "attached" => "attached".into(),
        "provisioning" => "prov".into(),
        "deleting" => "deleting".into(),
        other => printable(other),
    }
}

fn format_disk_name_cell(r: &DiskRecord) -> String {
    let base = if !r.name.trim().is_empty() {
        printable(r.name.trim())
    } else if !r.raw_disk_id.trim().is_empty() {
        printable(r.raw_disk_id.trim())
    } else {
        printable(&r.disk_id)
    };
    truncate_middle(&base, 24)
}

fn truncate_middle(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars || max_chars < 6 {
        return s.to_string();
    }
    let head = (max_chars - 3) / 2;
    let tail = max_chars - 3 - head;
    let prefix: String = chars[..head].iter().collect();
    let suffix: String = chars[chars.len() - tail..].iter().collect();
    format!("{prefix}...{suffix}")
}

fn format_machine_cell(r: &DiskRecord) -> String {
    if let Some(alias) = r
        .attached_machine_alias
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return printable(alias);
    }
    if let Some(inst) = r
        .attached_instance_id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return truncate_middle(&printable(inst), 16);
    }
    "-".into()
}

fn format_account_cell(account: Option<&str>) -> String {
    let Some(a) = account.map(str::trim).filter(|s| !s.is_empty()) else {
        return "-".into();
    };
    truncate_middle(&printable(a), 18)
}

fn format_owner_cell(owner: Option<&str>) -> String {
    let Some(o) = owner.map(str::trim).filter(|s| !s.is_empty()) else {
        return "-".into();
    };
    let stripped = o.strip_prefix("T3-").unwrap_or(o);
    truncate_middle(&printable(stripped), 12)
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

fn format_timestamp_exact(unix: f64) -> String {
    match local_time::at(unix) {
        Some(t) => format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            t.year, t.month, t.day, t.hour, t.minute, t.second
        ),
        None => format!("{unix:.0}"),
    }
}

fn format_burn_rates(rates: &std::collections::BTreeMap<String, f64>) -> String {
    if rates.is_empty() {
        return "$0.00/mo".into();
    }
    rates
        .iter()
        .map(|(unit, hr)| {
            let mo = hr * HOURS_PER_MONTH;
            format!(
                "{}/h ({}/mo)",
                format_spend(*hr, unit, false),
                format_spend(mo, unit, false)
            )
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

fn summary_banner(snapshot: &DisksSnapshot) -> Vec<String> {
    let s = &snapshot.summary;
    let leak_part = if s.leaking_disks > 0 {
        format!(
            ", {} STOPPED/DETACHED ({} still billing!)",
            s.leaking_disks,
            format_disk_size(s.leaking_total_bytes)
        )
    } else {
        String::new()
    };
    let burn_part = if s.leaking_disks > 0 && !s.leaking_burn_rate_per_hour.is_empty() {
        format!(
            "{} [idle burn: {}]",
            format_burn_rates(&s.active_burn_rate_per_hour),
            format_burn_rates(&s.leaking_burn_rate_per_hour)
        )
    } else {
        format_burn_rates(&s.active_burn_rate_per_hour)
    };
    let line1 = format!(
        "Disks: {} active ({} attached{leak_part}) | {} past | Active: {} | Burn: {burn_part}",
        s.active_disks,
        s.attached_disks,
        s.past_disks,
        format_disk_size(s.active_total_bytes),
    );

    let total_spend = if s.spent_by_unit.is_empty() {
        "$0.00".into()
    } else {
        s.spent_by_unit
            .iter()
            .map(|(u, tot)| format_spend(tot.amount, u, tot.estimated))
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let by_provider = if s.spent_by_provider.is_empty() {
        "none yet".into()
    } else {
        s.spent_by_provider
            .iter()
            .map(|(prov, units)| {
                let sum = units
                    .iter()
                    .map(|(u, tot)| format_spend(tot.amount, u, tot.estimated))
                    .collect::<Vec<_>>()
                    .join(" + ");
                format!("{} {sum}", display_provider(prov))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let line2 = format!("Total disk spend: {total_spend} | By provider: {by_provider}");
    vec![line1, line2]
}

fn disks_cell_style(title: &str, cell: &str, bg: Color) -> Style {
    let t = cell.trim();
    if t.is_empty() || t == "-" {
        return theme::dim(bg);
    }
    match title {
        "DISK" | "MACHINE" => theme::bold(theme::fg_bright(), bg),
        "STATE" => {
            if t == "stopped!" || t == "detached!" {
                theme::bold(theme::fg_red(), bg)
            } else if t == "attached" {
                theme::bold(theme::fg_green(), bg)
            } else if t == "prov" {
                theme::bold(theme::fg_amber(), bg)
            } else {
                theme::muted(bg)
            }
        }
        "SPENT" | "RATE" => theme::bold(theme::fg_amber(), bg),
        "IDLE/LEAK" => {
            if t == "0s" || t == "-" {
                theme::dim(bg)
            } else {
                theme::bold(theme::fg_red(), bg)
            }
        }
        "RENTED AT" | "OWNER" => theme::muted(bg),
        _ => theme::style(theme::fg_text(), bg),
    }
}

fn render_styled_disks_table(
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
    let mut styled = Vec::with_capacity(plain.len());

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
        let txt = match (align, idx == last) {
            (Align::Left, true) => (*title).to_string(),
            (Align::Left, false) => format!("{title}{pad}"),
            (Align::Right, _) => format!("{pad}{title}"),
        };
        h_spans.push(Span::styled(txt, hdr_st));
    }
    styled.push(Line::from(h_spans).style(hdr_st));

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
            let st = disks_cell_style(title, &clean, bg);
            match (align, idx == last) {
                (Align::Left, true) => r_spans.push(Span::styled(clean, st)),
                (Align::Left, false) => {
                    r_spans.push(Span::styled(clean, st));
                    if !pad.is_empty() {
                        r_spans.push(Span::styled(pad, theme::bg_fill(bg)));
                    }
                }
                (Align::Right, _) => {
                    if !pad.is_empty() {
                        r_spans.push(Span::styled(pad, theme::bg_fill(bg)));
                    }
                    r_spans.push(Span::styled(clean, st));
                }
            }
        }
        styled.push(Line::from(r_spans).style(theme::bg_fill(bg)));
    }
    (plain, styled)
}

/// Builds a structured [`DisksFrame`] ready for `live.rs` rendering, 2D scrolling, and hover tooltips.
pub fn render_live_frame(snapshot: &DisksSnapshot) -> DisksFrame {
    use Align::{Left, Right};

    let banner = summary_banner(snapshot);
    let mut panel = banner.clone();
    panel.push("Currently Rented Disks:".into());
    let mut panel_styled: Vec<Line<'static>> = banner
        .iter()
        .map(|l| theme::styled_summary_banner_line(l))
        .collect();
    panel_styled.push(theme::section_title_line("Currently Rented Disks"));
    let panel_rows = vec![None; panel.len()];

    let active_specs = [
        ("DISK", Left),
        ("PROVIDER", Left),
        ("TYPE", Left),
        ("STATE", Left),
        ("MACHINE", Left),
        ("SIZE", Right),
        ("RATE", Right),
        ("SPENT", Right),
        ("RENTED", Right),
        ("IDLE/LEAK", Right),
        ("ACCOUNT", Left),
    ];
    let mut active_cells: Vec<Vec<String>> = Vec::with_capacity(snapshot.active_disks.len());
    let mut active_refs: Vec<Option<DiskRowRef>> = Vec::with_capacity(snapshot.active_disks.len());
    for d in &snapshot.active_disks {
        let wall = d.total_wall_secs(snapshot.generated_at);
        let idle = d.idle_billing_secs(snapshot.generated_at);
        let spent = d
            .effective_spent(snapshot.generated_at)
            .map(|(amt, est)| format_spend(amt, d.billing_unit.as_deref().unwrap_or("USD"), est))
            .unwrap_or_else(|| "-".into());
        active_cells.push(vec![
            format_disk_name_cell(d),
            display_provider(&d.provider),
            format_disk_kind(d),
            format_active_state_cell(d),
            format_machine_cell(d),
            format_disk_size(d.size_bytes),
            format_rate_cell(d),
            spent,
            format_duration(wall),
            if idle > 0.0 {
                format_duration(idle)
            } else {
                "-".into()
            },
            format_account_cell(d.account.as_deref()),
        ]);
        active_refs.push(Some(DiskRowRef::ActiveDisk(d.disk_id.clone())));
    }

    let (mut active_lines, mut active_styled) = render_styled_disks_table(
        &active_specs,
        &active_cells,
        theme::bg_table_hdr(),
        theme::fg_table_hdr(),
        true,
    );
    let header = if active_lines.is_empty() {
        String::new()
    } else {
        active_lines.remove(0)
    };
    let header_styled = if active_styled.is_empty() {
        None
    } else {
        Some(active_styled.remove(0))
    };
    let (running_rows, running_styled, running_row_refs) = if active_lines.is_empty() {
        let bg = theme::bg_canvas();
        (
            vec!["(no rented cloud disks currently provisioned)".into()],
            vec![Line::from(Span::styled(
                "(no rented cloud disks currently provisioned)",
                theme::dim(bg),
            ))
            .style(theme::bg_fill(bg))],
            vec![None],
        )
    } else {
        (active_lines, active_styled, active_refs)
    };
    let running_keys = vec![RowKey::Plugin; running_rows.len()];

    // Section 2: Past Disks
    let mut body_rows = Vec::new();
    let mut body_styled: Vec<Line<'static>> = Vec::new();
    let mut body_row_refs = Vec::new();
    let past_title = format!("Past Disks ({})", snapshot.past_disks.len());
    body_rows.push(format!("{past_title}:"));
    body_styled.push(theme::section_title_line(&past_title));
    body_row_refs.push(None);

    if snapshot.past_disks.is_empty() {
        let bg = theme::bg_canvas();
        body_rows.push("  (no past disks recorded yet)".into());
        body_styled.push(
            Line::from(Span::styled("  (no past disks recorded yet)", theme::dim(bg)))
                .style(theme::bg_fill(bg)),
        );
        body_row_refs.push(None);
    } else {
        let past_specs = [
            ("RENTED AT", Left),
            ("DUR", Right),
            ("PROVIDER", Left),
            ("DISK", Left),
            ("TYPE", Left),
            ("SIZE", Right),
            ("SPENT", Right),
            ("IDLE/LEAK", Right),
            ("ACCOUNT", Left),
            ("OWNER", Left),
        ];
        let mut past_cells: Vec<Vec<String>> = Vec::with_capacity(snapshot.past_disks.len());
        let mut past_refs: Vec<Option<DiskRowRef>> = vec![None];
        for d in &snapshot.past_disks {
            let wall = d.total_wall_secs(snapshot.generated_at);
            let idle = d.idle_billing_secs(snapshot.generated_at);
            let spent = d
                .effective_spent(snapshot.generated_at)
                .map(|(amt, est)| format_spend(amt, d.billing_unit.as_deref().unwrap_or("USD"), est))
                .unwrap_or_else(|| "-".into());
            past_cells.push(vec![
                format_rented_at_short(d.created_at),
                format_duration(wall),
                display_provider(&d.provider),
                format_disk_name_cell(d),
                format_disk_kind(d),
                format_disk_size(d.size_bytes),
                spent,
                if idle > 0.0 {
                    format_duration(idle)
                } else {
                    "-".into()
                },
                format_account_cell(d.account.as_deref()),
                format_owner_cell(d.owner_agent_id.as_deref()),
            ]);
            past_refs.push(Some(DiskRowRef::PastDisk(d.disk_id.clone())));
        }
        let (past_lines, past_styled) = render_styled_disks_table(
            &past_specs,
            &past_cells,
            theme::bg_table_hdr(),
            theme::fg_table_hdr(),
            false,
        );
        body_rows.extend(past_lines);
        body_styled.extend(past_styled);
        body_row_refs.extend(past_refs);
    }

    let body_keys = vec![RowKey::Plugin; body_rows.len()];
    let table_width = std::iter::once(width(&header))
        .chain(running_rows.iter().map(|r| width(r)))
        .chain(body_rows.iter().map(|r| width(r)))
        .max()
        .unwrap_or(0);
    let separator = "-".repeat(table_width.max(40));

    DisksFrame {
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

/// Renders plain CLI lines for `gpu-run disks`.
pub fn render_cli(snapshot: &DisksSnapshot) -> Vec<String> {
    let frame = render_live_frame(snapshot);
    let mut out = Vec::new();
    out.extend(frame.live.panel);
    if !frame.live.header.is_empty() {
        out.push(frame.live.header);
    }
    out.extend(frame.live.running_rows);
    out.push(String::new());
    out.extend(frame.live.body_rows);
    out
}

/// Builds the full hover [`Tooltip`] for one row of the `Disks` tab.
pub fn row_tooltip(snapshot: &DisksSnapshot, row: &DiskRowRef) -> Option<Tooltip> {
    match row {
        DiskRowRef::ActiveDisk(id) => {
            let d = snapshot.active_disks.iter().find(|d| &d.disk_id == id)?;
            Some(disk_record_tooltip(d, snapshot.generated_at))
        }
        DiskRowRef::PastDisk(id) => {
            let d = snapshot.past_disks.iter().find(|d| &d.disk_id == id)?;
            Some(disk_record_tooltip(d, snapshot.generated_at))
        }
    }
}

/// Resolves a terminal mouse position `(mouse_col, mouse_row)` over a rendered [`DisksFrame`]
/// into its hover [`Tooltip`].
#[allow(clippy::too_many_arguments)]
pub fn hover_tooltip(
    frame: &DisksFrame,
    snapshot: &DisksSnapshot,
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
                return None;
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
            return None;
        } else {
            frame
                .body_rows
                .get(combined_idx - run_len - sep_len)?
                .as_ref()?
        }
    };

    row_tooltip(snapshot, row_ref)
}

fn disk_record_tooltip(d: &DiskRecord, now_ts: f64) -> Tooltip {
    let unit = d.billing_unit.as_deref().unwrap_or("USD");
    let mut lines = vec![
        format!("disk_id:       {}", printable(&d.disk_id)),
        format!("raw_disk_id:   {}", printable(&d.raw_disk_id)),
        format!(
            "provider:      {} ({})",
            display_provider(&d.provider),
            printable(&d.provider)
        ),
        format!("kind / state:  {} / {}", d.kind.as_str(), printable(&d.state)),
    ];
    if let Some(used) = d.used_bytes {
        lines.push(format!(
            "size / used:   {} ({} bytes) | used {}",
            format_disk_size(d.size_bytes),
            d.size_bytes,
            format_disk_size(used)
        ));
    } else {
        lines.push(format!(
            "size:          {} ({} bytes)",
            format_disk_size(d.size_bytes),
            d.size_bytes
        ));
    }
    if let Some(inst) = d.attached_instance_id.as_deref() {
        let alias = d
            .attached_machine_alias
            .as_deref()
            .map(|a| format!(" (machine {})", printable(a)))
            .unwrap_or_default();
        lines.push(format!("instance_id:   {}{alias}", printable(inst)));
    }
    let loc = match (d.region.as_deref(), d.zone.as_deref()) {
        (Some(r), Some(z)) => Some(format!("{} / {}", printable(r), printable(z))),
        (Some(r), None) => Some(printable(r)),
        (None, Some(z)) => Some(printable(z)),
        (None, None) => None,
    };
    if let Some(loc) = loc {
        lines.push(format!("location:      {loc}"));
    }
    if let Some(acc) = d.account.as_deref() {
        lines.push(format!("account:       {}", printable(acc)));
    }
    if let Some(owner) = d.owner_agent_id.as_deref() {
        lines.push(format!("owner_agent:   {}", printable(owner)));
    }
    if let Some(auto_del) = d.auto_delete {
        lines.push(format!(
            "auto_delete:   {}",
            if auto_del {
                "yes (deleted with VM)"
            } else {
                "NO (persists and bills after VM teardown)"
            }
        ));
    }
    if let Some(hr) = d.effective_cost_per_hour() {
        let mo = hr * HOURS_PER_MONTH;
        let per_gb = d
            .cost_per_gb_month
            .map(|m| format!(" | {}/GiB-mo", format_spend(m, unit, false)))
            .unwrap_or_default();
        lines.push(format!(
            "rate:          {}/h ({}/mo){per_gb}",
            format_spend(hr, unit, false),
            format_spend(mo, unit, false)
        ));
    }
    if let Some((amt, est)) = d.effective_spent(now_ts) {
        lines.push(format!("spent:         {}", format_spend(amt, unit, est)));
    }
    lines.push(format!(
        "created_at:    {}",
        format_timestamp_exact(d.created_at)
    ));
    lines.push(format!(
        "duration:      {}",
        crate::duration_fmt::detailed(d.total_wall_secs(now_ts))
    ));
    if let Some(det) = d.detached_since {
        lines.push(format!(
            "idle_since:    {} ({})",
            format_timestamp_exact(det),
            crate::duration_fmt::detailed((now_ts - det).max(0.0))
        ));
    }
    if let Some(del) = d.deleted_at {
        lines.push(format!("deleted_at:    {}", format_timestamp_exact(del)));
    } else {
        let stale = (now_ts - d.last_seen_at).max(0.0);
        let stale_warn = if stale > 300.0 {
            format!(
                " [STALE: provider last synced {} ago]",
                crate::duration_fmt::detailed(stale)
            )
        } else {
            String::new()
        };
        lines.push(format!(
            "last_seen_at:  {}{stale_warn}",
            format_timestamp_exact(d.last_seen_at)
        ));
    }
    lines.push(format!(
        "time breakdown: attached {} | stopped {} | detached {}",
        crate::duration_fmt::detailed(d.attached_secs),
        crate::duration_fmt::detailed(d.stopped_instance_secs),
        crate::duration_fmt::detailed(d.detached_secs),
    ));
    if let Some(reason) = d.delete_reason.as_deref() {
        lines.push(format!("delete_reason: {}", printable(reason)));
    }
    if let Some(note) = d.note.as_deref() {
        lines.push(format!("note:          {}", printable(note)));
    }
    Tooltip {
        title: Some(format!(
            "{} ({})",
            printable(&d.name),
            display_provider(&d.provider)
        )),
        lines,
        wrap: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ExternalDiskBilling, ExternalDiskInfo, ExternalDiskKind, ExternalDiskState};
    use crate::switch::disks::DiskLedger;

    #[test]
    fn renders_leaking_disks_first_with_provider_spend_summary_and_hover_tooltips() {
        let mut ledger = DiskLedger::new();
        let t0 = 1_700_000_000.0;

        ledger.upsert_disk(
            ExternalDiskInfo {
                disk_id: "vast:111:disk".into(),
                provider: "vast".into(),
                raw_disk_id: "111".into(),
                name: "vast-stopped-disk".into(),
                kind: ExternalDiskKind::InstanceDisk,
                state: ExternalDiskState::StoppedInstance,
                size_bytes: 120u64 << 30,
                used_bytes: None,
                attached_instance_id: Some("111".into()),
                attached_machine_alias: Some("vast-1".into()),
                region: Some("US".into()),
                zone: None,
                account: Some("vast-main".into()),
                owner_agent_id: Some("T3-agent-a".into()),
                billing: Some(ExternalDiskBilling {
                    unit: "USD".into(),
                    cost_per_hour: None,
                    cost_per_gb_month: Some(0.15),
                    spent: Some(2.40),
                }),
                created_at: Some(t0),
                auto_delete: Some(false),
                note: Some("stopped instance still billing storage".into()),
                authorized_sides: vec!["self".into()],
            },
            None,
            t0 + 7200.0,
        );
        ledger.upsert_disk(
            ExternalDiskInfo {
                disk_id: "nebius:disk-u00abc".into(),
                provider: "nebius".into(),
                raw_disk_id: "disk-u00abc".into(),
                name: "nebius-boot".into(),
                kind: ExternalDiskKind::BlockDisk,
                state: ExternalDiskState::Attached,
                size_bytes: 200u64 << 30,
                used_bytes: None,
                attached_instance_id: Some("computeinstance-u00xyz".into()),
                attached_machine_alias: Some("nebius-1".into()),
                region: Some("us-central1".into()),
                zone: None,
                account: Some("opsec-sa".into()),
                owner_agent_id: None,
                billing: Some(ExternalDiskBilling {
                    unit: "USD".into(),
                    cost_per_hour: Some(0.05),
                    cost_per_gb_month: None,
                    spent: Some(0.25),
                }),
                created_at: Some(t0 + 3600.0),
                auto_delete: Some(true),
                note: None,
                authorized_sides: vec!["self".into()],
            },
            None,
            t0 + 7200.0,
        );
        ledger.remove_disk("nebius:disk-u00abc", "deleted after job", Some(0.30), t0 + 7200.0);

        let snap = ledger.snapshot(t0 + 7200.0);
        let frame = render_live_frame(&snap);
        assert!(frame.live.panel[0].contains("1 STOPPED/DETACHED"));
        assert!(frame.live.panel[1].contains("Vast.ai $2.40"));
        assert!(frame.live.panel[1].contains("Nebius $0.30"));
        assert!(frame.live.running_rows[0].contains("stopped!"));
        assert!(frame.live.body_rows.iter().any(|l| l.contains("nebius-boot")));

        let tip = hover_tooltip(
            &frame,
            &snap,
            Window::default(),
            40,
            1,
            2,
            (1 + frame.live.panel.len() + 1) as u16,
        )
        .expect("hovering active disk row must return tooltip");
        assert!(tip.lines.iter().any(|l| l.contains("raw_disk_id:   111")));
        assert!(tip.lines.iter().any(|l| l.contains("auto_delete:   NO")));
        assert!(
            tip.lines.iter().any(|l| l.contains("duration:      2h00m00s")),
            "{:?}",
            tip.lines
        );
        assert!(
            tip.lines
                .iter()
                .any(|l| l.contains("time breakdown: attached 0s | stopped 2h00m00s | detached 0s")),
            "{:?}",
            tip.lines
        );
        // Active table row renders compact `<= 5` symbol duration (`2h00m`).
        assert!(frame.live.running_rows[0].contains("2h00m"), "{}", frame.live.running_rows[0]);

        let cli = render_cli(&snap);
        assert!(cli.iter().any(|l| l.contains("Total disk spend:")));
    }

    #[test]
    fn disk_tooltip_uses_detailed_durations_for_long_idle_and_stale_windows() {
        let mut ledger = DiskLedger::new();
        let t0 = 1_700_000_000.0;
        let t_seen = t0 + 91_381.0; // 1d 1h23m01s
        ledger.upsert_disk(
            ExternalDiskInfo {
                disk_id: "vast:222:disk".into(),
                provider: "vast".into(),
                raw_disk_id: "222".into(),
                name: "long-idle-disk".into(),
                kind: ExternalDiskKind::Volume,
                state: ExternalDiskState::Detached,
                size_bytes: 50u64 << 30,
                used_bytes: None,
                attached_instance_id: None,
                attached_machine_alias: None,
                region: None,
                zone: None,
                account: None,
                owner_agent_id: None,
                billing: None,
                created_at: Some(t0),
                auto_delete: Some(false),
                note: None,
                authorized_sides: vec!["self".into()],
            },
            None,
            t0,
        );
        // Advance snapshot time by 1d 1h23m01s without re-sync so both duration and stale use detailed format.
        let snap = ledger.snapshot(t_seen);
        let frame = render_live_frame(&snap);
        assert!(frame.live.running_rows[0].contains("1d01h"), "{}", frame.live.running_rows[0]);
        let tip = row_tooltip(&snap, &DiskRowRef::ActiveDisk("vast:222:disk".into())).unwrap();
        let joined = tip.lines.join("\n");
        assert!(joined.contains("duration:      1d 1h23m01s"), "{joined}");
        assert!(joined.contains("idle_since:") && joined.contains("(1d 1h23m01s)"), "{joined}");
        assert!(
            joined.contains("[STALE: provider last synced 1d 1h23m01s ago]"),
            "{joined}"
        );
        assert!(
            joined.contains("time breakdown: attached 0s | stopped 0s | detached 1d 1h23m01s"),
            "{joined}"
        );
    }
}
