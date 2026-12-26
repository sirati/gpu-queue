//! Calm, restrained dark-terminal styling and runtime-toggleable color support
//! for `gpu-run status --live`.
//!
//! Structural surfaces (subtle background elevation) separate machines, GPUs, jobs, headers,
//! and history; foreground color is reserved strictly for meaningful operational signals
//! (state, GPU utilization, temperature, memory pressure, throttling, and errors/warnings).
//! When `colors_enabled()` is false (or `NO_COLOR` is set), every surface and text style
//! degrades cleanly to pure monochrome (`Color::Reset` + bold/dim/reversed).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::cells;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    TrueColor,
    Ansi256,
    Mono,
}

static TERMINAL_COLOR_MODE: OnceLock<ColorMode> = OnceLock::new();
static COLORS_ENABLED: AtomicBool = AtomicBool::new(true);

/// Enables or disables colors at runtime (controlled by `LivePrefs::colors` in the `c` layout menu).
pub fn set_colors_enabled(enabled: bool) {
    COLORS_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Returns whether user layout colors are currently enabled.
pub fn colors_enabled() -> bool {
    COLORS_ENABLED.load(Ordering::Relaxed)
}

fn detected_terminal_mode() -> ColorMode {
    *TERMINAL_COLOR_MODE.get_or_init(|| {
        if std::env::var("NO_COLOR").is_ok_and(|v| !v.is_empty()) {
            return ColorMode::Mono;
        }
        let colorterm = std::env::var("COLORTERM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        if colorterm.contains("truecolor") || colorterm.contains("24bit") {
            return ColorMode::TrueColor;
        }
        let term_program = std::env::var("TERM_PROGRAM").unwrap_or_default();
        if term_program.eq_ignore_ascii_case("Apple_Terminal") {
            return ColorMode::Ansi256;
        }
        let term = std::env::var("TERM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        if term == "dumb" {
            return ColorMode::Mono;
        }
        if term == "xterm" || term == "vt100" || term == "linux" {
            return ColorMode::Ansi256;
        }
        ColorMode::TrueColor
    })
}

/// Effective color mode combining terminal capability with the user's `LivePrefs::colors` toggle.
#[inline]
pub fn color_mode() -> ColorMode {
    if !COLORS_ENABLED.load(Ordering::Relaxed) {
        return ColorMode::Mono;
    }
    detected_terminal_mode()
}

#[inline]
pub fn is_mono() -> bool {
    color_mode() == ColorMode::Mono
}

fn rgb_to_xterm256(r: u8, g: u8, b: u8) -> u8 {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c.saturating_sub(min_c) <= 10 {
        if r < 8 {
            return 16;
        }
        if r > 248 {
            return 231;
        }
        let idx = ((u16::from(r) - 8) * 24 / 247).min(23) as u8;
        return 232 + idx;
    }
    let to_cube = |c: u8| -> u8 {
        if c < 48 {
            0
        } else if c < 115 {
            1
        } else {
            ((u16::from(c) - 35) / 40).min(5) as u8
        }
    };
    16 + 36 * to_cube(r) + 6 * to_cube(g) + to_cube(b)
}

#[inline]
pub fn rgb(r: u8, g: u8, b: u8) -> Color {
    match color_mode() {
        ColorMode::TrueColor => Color::Rgb(r, g, b),
        ColorMode::Ansi256 => Color::Indexed(rgb_to_xterm256(r, g, b)),
        ColorMode::Mono => Color::Reset,
    }
}

// ---- Surface / background elevation hierarchy ----

/// Base canvas background (`#12161D`).
#[inline]
pub fn bg_canvas() -> Color {
    rgb(18, 22, 29)
}

/// Recessed inset background for per-GPU job sub-rows (`#0E1218`).
#[inline]
pub fn bg_recessed() -> Color {
    rgb(14, 18, 24)
}

/// Clean machine header bar background (`#202939`).
#[inline]
pub fn bg_machine_hdr() -> Color {
    rgb(32, 41, 57)
}

/// Slightly lifted GPU hardware row background under its machine header (`#171D28`).
#[inline]
pub fn bg_card() -> Color {
    rgb(23, 29, 40)
}

/// Subtle zebra-striped row background for active queue & tables (`#12161D` / `#171C26`).
#[inline]
pub fn bg_row(idx: usize) -> Color {
    if idx.is_multiple_of(2) {
        bg_canvas()
    } else {
        rgb(23, 28, 38)
    }
}

/// Recessed dark background for finished `done` / `cancelled` rows (`#0F1218` / `#13171F`).
#[inline]
pub fn bg_finished(idx: usize) -> Color {
    if idx.is_multiple_of(2) {
        rgb(15, 18, 24)
    } else {
        rgb(19, 23, 31)
    }
}

/// Subtle cool emerald-slate tint for active running rows (`#152522` / `#192B27`).
#[inline]
pub fn bg_running(idx: usize) -> Color {
    if idx.is_multiple_of(2) {
        rgb(21, 37, 34)
    } else {
        rgb(25, 43, 39)
    }
}

/// Subtle crimson wash ONLY for failed / killed / non-zero exit rows (`#27161B` / `#2D1A20`).
#[inline]
pub fn bg_fail_row(idx: usize) -> Color {
    if idx.is_multiple_of(2) {
        rgb(39, 22, 27)
    } else {
        rgb(45, 26, 32)
    }
}

/// Quiet recessed background for host/GPU memory claim rows in Compile Queue.
#[inline]
pub fn bg_claim(idx: usize) -> Color {
    if idx.is_multiple_of(2) {
        rgb(16, 20, 27)
    } else {
        rgb(20, 24, 32)
    }
}

/// Section title sub-band (`▸ Currently Available GPUs`, `▸ Past Rentals`) (`#1C2434`).
#[inline]
pub fn bg_section_title() -> Color {
    rgb(28, 36, 52)
}

/// Sub-table header band (`COMPILE DEVICE`, `Past Rentals`) (`#243147`).
#[inline]
pub fn bg_section_hdr() -> Color {
    rgb(36, 49, 71)
}

/// Primary table column header band (`#2A3B56`).
#[inline]
pub fn bg_table_hdr() -> Color {
    rgb(42, 59, 86)
}

/// Drag-active primary table header band (`#34507C`).
#[inline]
pub fn bg_table_hdr_drag() -> Color {
    rgb(52, 80, 124)
}

/// Top tab bar strip (`#181D27`).
#[inline]
pub fn bg_tab_bar() -> Color {
    rgb(24, 29, 39)
}

/// Active tab pill background (`#3068B0`).
#[inline]
pub fn bg_tab_active() -> Color {
    rgb(48, 104, 176)
}

/// Bottom status bar strip (`#1B2230`).
#[inline]
pub fn bg_status_bar() -> Color {
    rgb(27, 34, 48)
}

/// Warning strip background (`#352814`).
#[inline]
pub fn bg_warn() -> Color {
    rgb(53, 40, 20)
}

/// Warning badge pill background (`#D49928`).
#[inline]
pub fn bg_warn_badge() -> Color {
    rgb(212, 153, 40)
}

/// Error strip background (`#3D1920`).
#[inline]
pub fn bg_err() -> Color {
    rgb(61, 25, 32)
}

/// Error badge pill background (`#D64A56`).
#[inline]
pub fn bg_err_badge() -> Color {
    rgb(214, 74, 86)
}

/// Popup / modal / tooltip background (`#171D28`).
#[inline]
pub fn bg_popup() -> Color {
    rgb(23, 29, 40)
}

/// Selected modal item background (`#2B4772`).
#[inline]
pub fn bg_select() -> Color {
    rgb(43, 71, 114)
}

// ---- Restrained foreground hierarchy ----

#[inline]
pub fn fg_bright() -> Color {
    rgb(238, 242, 249)
}

#[inline]
pub fn fg_text() -> Color {
    rgb(204, 212, 224)
}

#[inline]
pub fn fg_muted() -> Color {
    rgb(138, 150, 170)
}

#[inline]
pub fn fg_dim() -> Color {
    rgb(88, 100, 120)
}

#[inline]
pub fn fg_rule() -> Color {
    rgb(84, 104, 130)
}

#[inline]
pub fn fg_section_hdr() -> Color {
    rgb(162, 192, 228)
}

#[inline]
pub fn fg_table_hdr() -> Color {
    rgb(232, 240, 252)
}

// Semantic signal colors (used sparingly for health, state, and alerts)

#[inline]
pub fn fg_green() -> Color {
    rgb(106, 212, 140)
}

#[inline]
pub fn fg_green_dim() -> Color {
    rgb(106, 158, 124)
}

#[inline]
pub fn fg_cyan() -> Color {
    rgb(98, 198, 228)
}

#[inline]
pub fn fg_blue() -> Color {
    rgb(122, 178, 244)
}

#[inline]
pub fn fg_amber() -> Color {
    rgb(238, 188, 86)
}

#[inline]
pub fn fg_orange() -> Color {
    rgb(236, 146, 84)
}

#[inline]
pub fn fg_red() -> Color {
    rgb(240, 106, 118)
}

#[inline]
pub fn fg_dark_on_badge() -> Color {
    rgb(18, 16, 12)
}

// ---- Style builders with clean Monochrome degradation ----

#[inline]
pub fn style(fg: Color, bg: Color) -> Style {
    if is_mono() {
        Style::default()
    } else {
        Style::new().fg(fg).bg(bg)
    }
}

#[inline]
pub fn bold(fg: Color, bg: Color) -> Style {
    if is_mono() {
        Style::new().add_modifier(Modifier::BOLD)
    } else {
        Style::new().fg(fg).bg(bg).add_modifier(Modifier::BOLD)
    }
}

#[inline]
pub fn muted(bg: Color) -> Style {
    if is_mono() {
        Style::new().add_modifier(Modifier::DIM)
    } else {
        Style::new().fg(fg_muted()).bg(bg)
    }
}

#[inline]
pub fn dim(bg: Color) -> Style {
    if is_mono() {
        Style::new().add_modifier(Modifier::DIM)
    } else {
        Style::new().fg(fg_dim()).bg(bg)
    }
}

/// Structural rail / vertical divider style (`│`, `└`, `├`): crisp slate in color, dim in mono.
#[inline]
pub fn rule(bg: Color) -> Style {
    if is_mono() {
        Style::new().add_modifier(Modifier::DIM)
    } else {
        Style::new().fg(fg_rule()).bg(bg)
    }
}

#[cfg(test)]
pub fn with_colors_enabled<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    static TEST_COLOR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            set_colors_enabled(self.0);
        }
    }
    let _lock = TEST_COLOR_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let prev = colors_enabled();
    let _guard = Guard(prev);
    set_colors_enabled(enabled);
    f()
}

#[inline]
pub fn bg_fill(bg: Color) -> Style {
    if is_mono() {
        Style::default()
    } else {
        Style::new().bg(bg)
    }
}

#[inline]
pub fn table_header_style(bg: Color) -> Style {
    if is_mono() {
        Style::new().reversed().add_modifier(Modifier::BOLD)
    } else {
        Style::new()
            .fg(fg_table_hdr())
            .bg(bg)
            .add_modifier(Modifier::BOLD)
    }
}

#[inline]
pub fn section_header_style() -> Style {
    if is_mono() {
        Style::new().add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
    } else {
        Style::new()
            .fg(fg_section_hdr())
            .bg(bg_section_hdr())
            .add_modifier(Modifier::BOLD)
    }
}

/// Extracts exact plain text from a styled `Line`.
pub fn line_plain_text(line: &Line<'_>) -> String {
    let mut out = String::new();
    for span in &line.spans {
        out.push_str(span.content.as_ref());
    }
    out
}

/// Pads a `Line` with spaces styled in `bg` so its background spans edge-to-edge to `target_width`.
pub fn pad_line(mut line: Line<'static>, target_width: usize, bg: Color) -> Line<'static> {
    let current_w: usize = line
        .spans
        .iter()
        .map(|s| cells::width(s.content.as_ref()))
        .sum();
    if current_w < target_width {
        let fill = if is_mono() {
            line.style
        } else {
            Style::new().bg(bg)
        };
        line.spans
            .push(Span::styled(" ".repeat(target_width - current_w), fill));
    }
    if !is_mono() {
        line.style = line.style.bg(bg);
    }
    line
}

/// Builds a compact Unicode bar gauge (`█████`, `██▓░░`) of exact width `cells_count`.
pub fn mini_bar(ratio: f64, cells_count: usize, fill_fg: Color, bg: Color) -> Vec<Span<'static>> {
    if cells_count == 0 {
        return Vec::new();
    }
    let clamped = if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = clamped * (cells_count as f64);
    let full = (scaled.floor() as usize).min(cells_count);
    let frac = scaled - (full as f64);
    let has_partial = full < cells_count && (frac >= 0.30 || (clamped > 0.0 && full == 0));
    let empty = cells_count.saturating_sub(full + usize::from(has_partial));

    let fill_st = style(fill_fg, bg);
    let empty_st = if is_mono() {
        Style::new().add_modifier(Modifier::DIM)
    } else {
        Style::new().fg(rgb(68, 82, 106)).bg(bg)
    };

    let mut spans = Vec::with_capacity(3);
    if full > 0 {
        spans.push(Span::styled("█".repeat(full), fill_st));
    }
    if has_partial {
        let ch = if frac >= 0.65 { "▓" } else { "▒" };
        spans.push(Span::styled(ch, fill_st));
    }
    if empty > 0 {
        spans.push(Span::styled("░".repeat(empty), empty_st));
    }
    spans
}

// ---- Shared semantic classifiers ----

/// Semantic style for a GPU or job state string across all tabs.
pub fn state_style(state: &str, bg: Color) -> Style {
    let lower = state.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "run" | "running" | "building" | "healthy" | "active"
    ) || lower.starts_with("running(")
        || lower.starts_with("busy(")
    {
        return bold(fg_green(), bg);
    }
    if matches!(lower.as_str(), "ready" | "serving") {
        return bold(fg_cyan(), bg);
    }
    if matches!(
        lower.as_str(),
        "prep"
            | "preparing"
            | "start"
            | "starting"
            | "uploading"
            | "upload-wait"
            | "downloading"
            | "connecting"
            | "provisioning"
            | "cleaning"
    ) {
        return bold(fg_amber(), bg);
    }
    if matches!(
        lower.as_str(),
        "tdwn" | "teardown" | "stop" | "stopping" | "draining" | "park" | "parked" | "waitvram"
            | "waitexcl" | "wvram" | "wexcl"
    ) {
        return style(fg_orange(), bg);
    }
    if matches!(lower.as_str(), "queue" | "queued" | "wait" | "waiting") {
        return muted(bg);
    }
    if matches!(lower.as_str(), "granted") {
        return dim(bg);
    }
    if matches!(lower.as_str(), "done" | "ok") {
        return if is_mono() {
            Style::new().add_modifier(Modifier::DIM)
        } else {
            style(fg_green_dim(), bg)
        };
    }
    if matches!(lower.as_str(), "yield" | "yielded" | "preem" | "preempted") {
        return style(fg_amber(), bg);
    }
    if matches!(lower.as_str(), "cncl" | "cancelled") {
        return dim(bg);
    }
    if is_failure_state(&lower) {
        return bold(fg_red(), bg);
    }
    style(fg_text(), bg)
}

/// True when a job state string represents a failure / abnormal termination.
pub fn is_failure_state(state: &str) -> bool {
    let lower = state.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "fail"
            | "failed"
            | "oom"
            | "kill"
            | "killed"
            | "tmout"
            | "timeout"
            | "timed_out"
            | "stall"
            | "stalled"
            | "wdog"
            | "watchdog"
            | "hmem"
            | "host_memory"
            | "dlost"
            | "device_lost"
            | "lost"
            | "down"
            | "unhealthy"
            | "unanswered"
            | "unavailable"
            | "error"
    ) || lower.starts_with("exit")
        || lower.starts_with("ex")
        || lower.starts_with("sig")
        || lower.starts_with("sg")
}

/// True when a job state string represents a quiet finished row (done/cancelled).
pub fn is_quiet_finished_state(state: &str) -> bool {
    matches!(
        state.trim().to_ascii_lowercase().as_str(),
        "done" | "ok" | "cncl" | "cancelled" | "yield" | "yielded"
    )
}

/// Semantic color for GPU compute utilization percentage (0..=100).
pub fn util_color(pct: f64, is_busy: bool) -> Color {
    if pct >= 80.0 {
        fg_green()
    } else if pct >= 35.0 {
        fg_amber()
    } else if is_busy {
        fg_red()
    } else if pct > 0.0 {
        fg_muted()
    } else {
        fg_dim()
    }
}

/// Semantic color for GPU temperature in Celsius.
pub fn temp_color(temp_c: u32) -> Color {
    if temp_c >= 82 {
        fg_red()
    } else if temp_c >= 67 {
        fg_amber()
    } else {
        fg_green()
    }
}

/// Semantic color for a memory fill ratio (`0.0..=1.0`).
pub fn fill_ratio_color(ratio: f64) -> Color {
    if ratio >= 0.94 {
        fg_red()
    } else if ratio >= 0.82 {
        fg_orange()
    } else if ratio >= 0.65 {
        fg_amber()
    } else {
        fg_cyan()
    }
}

/// Renders a warning strip (`WARN ...`) with calm amber background in color mode or bold `[WARN]` in mono.
pub fn warn_banner(badge: &str, message: &str) -> Line<'static> {
    if is_mono() {
        return Line::from(vec![
            Span::styled(
                format!(" {badge} "),
                Style::new().reversed().add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" {message}")),
        ]);
    }
    let bg = bg_warn();
    let mut spans = vec![
        Span::styled(
            format!(" {badge} "),
            bold(fg_dark_on_badge(), bg_warn_badge()),
        ),
        Span::styled(" ", style(fg_amber(), bg)),
    ];
    if let (Some(open), Some(close)) = (message.find('['), message.find(']')) {
        if open < close {
            spans.push(Span::styled(
                message[..open].to_string(),
                style(rgb(240, 222, 184), bg),
            ));
            spans.push(Span::styled(
                message[open..=close].to_string(),
                bold(fg_amber(), bg),
            ));
            spans.push(Span::styled(
                message[close + 1..].to_string(),
                style(rgb(240, 222, 184), bg),
            ));
            return Line::from(spans).style(Style::new().bg(bg));
        }
    }
    spans.push(Span::styled(
        message.to_string(),
        style(rgb(240, 222, 184), bg),
    ));
    Line::from(spans).style(Style::new().bg(bg))
}

/// Renders a critical red error strip.
pub fn err_banner(badge: &str, message: &str) -> Line<'static> {
    if is_mono() {
        return Line::from(vec![
            Span::styled(
                format!(" {badge} "),
                Style::new().reversed().add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" {message}")),
        ]);
    }
    let bg = bg_err();
    Line::from(vec![
        Span::styled(format!(" {badge} "), bold(fg_bright(), bg_err_badge())),
        Span::styled(format!(" {message}"), style(rgb(248, 210, 214), bg)),
    ])
    .style(Style::new().bg(bg))
}

/// Renders a section title line inside tab views (`▸ Currently Available GPUs`, `▸ Past Rentals (8)`).
pub fn section_title_line(title: &str) -> Line<'static> {
    let bg = bg_section_title();
    Line::from(vec![
        Span::styled("▸ ", bold(fg_cyan(), bg)),
        Span::styled(title.to_string(), bold(fg_bright(), bg)),
    ])
    .style(bg_fill(bg))
}

/// Styles a single tooltip line (`key: value` splits key muted and value bright).
pub fn styled_tooltip_line(raw: &str) -> Line<'static> {
    let bg = bg_popup();
    if let Some((key, val)) = raw.split_once(':') {
        let trimmed_key = key.trim();
        if !trimmed_key.is_empty() && trimmed_key.len() <= 18 && !trimmed_key.contains('/') {
            return Line::from(vec![
                Span::styled(format!("{key}:"), muted(bg)),
                Span::styled(val.to_string(), style(fg_bright(), bg)),
            ])
            .style(bg_fill(bg));
        }
    }
    Line::from(Span::styled(raw.to_string(), style(fg_text(), bg))).style(bg_fill(bg))
}

/// Styles a key-value summary banner line split on ` | ` on the elevated card surface.
pub fn styled_summary_banner_line(raw: &str) -> Line<'static> {
    let bg = bg_card();
    let mut spans: Vec<Span<'static>> = Vec::new();
    spans.push(Span::styled(" ", bg_fill(bg)));
    let segments: Vec<&str> = raw.split(" | ").collect();
    for (s_idx, seg) in segments.iter().enumerate() {
        if s_idx > 0 {
            spans.push(Span::styled(" │ ", style(fg_rule(), bg)));
        }
        if let Some((k, v)) = seg.split_once(':') {
            let k_lower = k.trim().to_ascii_lowercase();
            let k_style = if k_lower.starts_with("waste") || k_lower.starts_with("spend") {
                bold(fg_amber(), bg)
            } else {
                bold(fg_bright(), bg)
            };
            spans.push(Span::styled(format!("{k}:"), k_style));
            spans.push(Span::styled(v.to_string(), style(fg_text(), bg)));
        } else {
            spans.push(Span::styled((*seg).to_string(), style(fg_text(), bg)));
        }
    }
    Line::from(spans).style(bg_fill(bg))
}

/// Parses a leading percentage or numeric value from a formatted cell (e.g. `"99%"`, `"66.5%"`, `"38/70%"`).
pub fn parse_first_f64(cell: &str) -> Option<f64> {
    let s = cell.trim();
    let start = s.find(|c: char| c.is_ascii_digit() || c == '.')?;
    let tail = &s[start..];
    let end = tail
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(tail.len());
    tail[..end].parse::<f64>().ok()
}

/// True when a formatted duration/count cell represents zero (`"0s"`, `"0.0s"`, `"0"`, `"-"`, `""`, `"0/0"`).
pub fn is_zero_metric(cell: &str) -> bool {
    let s = cell.trim();
    matches!(
        s,
        "" | "-" | "0" | "0s" | "0.0s" | "0%" | "0 %" | "0.0%" | "0/0" | "none"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_bar_matches_requested_cell_width() {
        for width in [4, 5, 8] {
            for ratio in [0.0, 0.05, 0.25, 0.5, 0.78, 0.99, 1.0] {
                let spans = mini_bar(ratio, width, fg_green(), bg_card());
                let rendered: String = spans.iter().map(|s| s.content.as_ref()).collect();
                assert_eq!(cells::width(&rendered), width, "ratio={ratio} bar={rendered:?}");
            }
        }
    }

    #[test]
    fn color_toggle_switches_between_color_and_mono() {
        let prev = colors_enabled();
        set_colors_enabled(false);
        assert_eq!(color_mode(), ColorMode::Mono);
        assert_eq!(rgb(100, 150, 200), Color::Reset);
        set_colors_enabled(prev);
    }

    #[test]
    fn xterm256_conversion_handles_grays_and_colors() {
        assert_eq!(rgb_to_xterm256(0, 0, 0), 16);
        assert_eq!(rgb_to_xterm256(255, 255, 255), 231);
        let gray = rgb_to_xterm256(128, 128, 128);
        assert!((232..=255).contains(&gray));
        let cyan = rgb_to_xterm256(96, 208, 238);
        assert!((16..232).contains(&cyan));
    }
}
