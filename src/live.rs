//! A refreshing, scrollable full-screen view of `gpu-run status --live`.
//!
//! Layout:
//! - Top `panel` (serving lines when serving + GPU card + active processes): pinned, NEVER scrolls horizontally.
//! - Column `header` row: inverted background/foreground colors, scrolls horizontally, draggable with mouse to reorder columns.
//! - Running tasks + dashed separator (`---...---`): pinned under `header` while scrolling vertically when at least 8
//!   scrolled rows fit underneath; on shorter screens they scroll vertically along with the rest of the table.
//! - Column configuration modal (`c`): reorder, show/hide, per-column or all-column shorthand toggle, and Save button (`s`/`S`)
//!   persisting to `~/.config/gpu-queue/live.json`.
use std::collections::HashMap;
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::mem::ManuallyDrop;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph};
use ratatui::Terminal;

use crate::cells;
use crate::compile_tab::COMPILE_TAB_ID;
use crate::disks_view::{self, DisksFrame, DISKS_TAB_ID, DISKS_TAB_TITLE};
use crate::live_config::{default_columns, ColId, ColumnPref, DiskMeta, LivePrefs, LoadedLivePrefs};
use crate::protocol::{PluginTabView, Status};
use crate::rentals_view::{self, RentalsFrame, GPUS_TAB_ID, GPUS_TAB_TITLE};
use crate::status_view::{self, LiveFrame, Tooltip};
use crate::switch::disks::DisksSnapshot;
use crate::switch::rentals::{RentalsSnapshot, RentalsSummary};
use crate::theme;

pub const GPU_TAB_ID: &str = "gpu-queue";

/// One selectable tab in the top bar of `gpu-run status --live`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TabEntry {
    pub id: String,
    pub title: String,
}

impl TabEntry {
    pub fn gpu() -> Self {
        Self {
            id: GPU_TAB_ID.into(),
            title: "GPU Queue".into(),
        }
    }

    pub fn gpus() -> Self {
        Self {
            id: GPUS_TAB_ID.into(),
            title: GPUS_TAB_TITLE.into(),
        }
    }

    pub fn disks() -> Self {
        Self {
            id: DISKS_TAB_ID.into(),
            title: DISKS_TAB_TITLE.into(),
        }
    }
}

/// Builds the top tab bar line and clickable display-column spans `(tab_index, start_col, end_col)`.
pub fn tab_bar_spans(
    tabs: &[TabEntry],
    active_idx: usize,
) -> (Line<'static>, Vec<(usize, usize, usize)>) {
    let bar_bg = theme::bg_tab_bar();
    let mut spans = Vec::with_capacity(tabs.len() * 2 + 2);
    let mut hit_spans = Vec::with_capacity(tabs.len());
    let mut col = 0usize;
    for (idx, tab) in tabs.iter().enumerate() {
        if idx > 0 {
            let sep = " │ ";
            col += cells::width(sep);
            spans.push(Span::styled(sep, theme::style(theme::fg_rule(), bar_bg)));
        }
        let label = if idx < 9 {
            format!(" {}: {} ", idx + 1, cells::printable(&tab.title))
        } else {
            format!(" {} ", cells::printable(&tab.title))
        };
        let w = cells::width(&label);
        hit_spans.push((idx, col, col + w));
        col += w;
        if idx == active_idx {
            let st = if theme::color_mode() == theme::ColorMode::Mono {
                Style::new().reversed().add_modifier(Modifier::BOLD)
            } else {
                theme::bold(theme::fg_bright(), theme::bg_tab_active())
            };
            spans.push(Span::styled(label, st));
        } else {
            spans.push(Span::styled(
                label,
                theme::style(theme::rgb(178, 190, 210), bar_bg),
            ));
        }
    }
    spans.push(Span::styled(
        "   (Tab / Shift+Tab / 1-9 / click)",
        theme::style(theme::fg_dim(), bar_bg),
    ));
    (Line::from(spans).style(Style::new().bg(bar_bg)), hit_spans)
}

/// Columns one horizontal arrow press moves.
const COLUMN_STEP: usize = 8;

/// Rows one vertical mouse/touchpad wheel tick moves.
const SCROLL_ROWS: usize = 3;

/// Columns one horizontal mouse/touchpad wheel tick moves.
const SCROLL_COLUMNS: usize = 4;

/// Minimum number of scrollable rows that must fit below pinned running tasks + dashed separator;
/// if fewer than this fit, running tasks and separator scroll vertically with the rest of the table.
pub const MIN_SCROLLED_ROWS_FOR_PIN: usize = 8;

/// Bytes a CSI escape sequence may take before it counts as garbled.
const SEQUENCE_MAX: usize = 128;

/// Bytes a string-terminated escape sequence (OSC/DCS/APC/SOS/PM) may take before it counts as garbled.
const STRING_SEQUENCE_MAX: usize = 4096;

/// How long a lone `0x1b` waits for the rest of its sequence before it counts as the Esc key.
const ESCAPE_WAIT: Duration = Duration::from_millis(50);

/// How long an already-started multi-byte escape sequence (`ESC [ ...`, `ESC O ...`, `ESC ] ...`)
/// waits for remaining bytes across SSH / `oxssh` jitter before being discarded as garbled.
const SEQUENCE_WAIT: Duration = Duration::from_secs(2);

/// The signals the view handles: SIGTERM, SIGHUP and SIGINT end it as q does, so the terminal is restored;
/// a resize only cuts the wait short, so the view follows the terminal at once.
fn handlers() -> [(libc::c_int, libc::sighandler_t); 4] {
    let stop = stopped as *const () as libc::sighandler_t;
    [
        (libc::SIGTERM, stop),
        (libc::SIGHUP, stop),
        (libc::SIGINT, stop),
        (libc::SIGWINCH, resized as *const () as libc::sighandler_t),
    ]
}

/// Set by a stopping signal; the view checks it after every wait.
static STOP: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    ScrollUp,
    ScrollDown,
    ScrollLeft,
    ScrollRight,
    PageUp,
    PageDown,
    Home,
    End,
    Quit,
    OpenConfig,
    ToggleAllShort,
    ToggleShort,
    ToggleColors,
    TabNext,
    TabPrev,
    TabSelect(usize),
    SaveConfig,
    SaveAs,
    LoadLayout,
    ResetConfig,
    DeleteItem,
    MoveUp,
    MoveDown,
    Enter,
    ConfirmYes,
    ConfirmNo,
    MouseDown { col: u16, row: u16 },
    MouseDrag { col: u16, row: u16 },
    MouseMove { col: u16, row: u16 },
    MouseUp { col: u16, row: u16 },
}

/// The front of the terminal's bytes: a key or ignored bytes and their length, or the rest, which starts no
/// complete key (nothing, or an escape sequence the next read may complete).
enum Token {
    Read(Option<Key>, usize),
    Rest,
}

/// Matches an orphaned SGR 1006 mouse tail whose `ESC [` prefix was lost (e.g. `<35;120;45M`,
/// `35;120;45m`, `;120;45M`, `;45m`) so a dropped prefix never triggers `TabSelect` or `ToggleAllShort`.
fn orphaned_sgr_mouse_len(bytes: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let max = bytes.len().min(32);
    if i < max && bytes[i] == b'<' {
        i += 1;
    }
    while i < max && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let mut semicolons = 0usize;
    while i < max && bytes[i] == b';' {
        i += 1;
        let digit_start = i;
        while i < max && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == digit_start {
            return None;
        }
        semicolons += 1;
    }
    if semicolons >= 1 && i < max && matches!(bytes[i], b'M' | b'm') {
        Some(i + 1)
    } else {
        None
    }
}

/// Consumes an OSC (`ESC ] ... BEL/ST`), DCS (`ESC P ... ST`), APC (`ESC _ ... ST`),
/// SOS (`ESC X ... ST`), or PM (`ESC ^ ... ST`) string sequence so its payload never
/// fires `Quit` or leaks as single-letter hotkeys (`m`/`M`/`r`/`c`/`o`).
fn string_sequence(rest: &[u8], allow_bel: bool) -> Token {
    let limit = rest.len().min(STRING_SEQUENCE_MAX);
    let mut i = 0usize;
    while i < limit {
        let b = rest[i];
        if allow_bel && b == 0x07 {
            return Token::Read(None, i + 3);
        }
        if b == 0x1b {
            if i + 1 >= rest.len() {
                return Token::Rest;
            }
            if rest[i + 1] == b'\\' {
                return Token::Read(None, i + 4);
            }
            // Another escape sequence started before ST; discard up to it so the new one parses cleanly.
            return Token::Read(None, i + 2);
        }
        i += 1;
    }
    if rest.len() < STRING_SEQUENCE_MAX {
        Token::Rest
    } else {
        Token::Read(None, rest.len() + 2)
    }
}

fn token(bytes: &[u8]) -> Token {
    match bytes {
        [] | [0x1b] | [0x1b, b'O'] | [0x1b, 0x1b] | [0x1b, 0x1b, b'O'] => Token::Rest,
        [0x1b, 0x1b, b'[', rest @ ..] => meta_control(rest),
        [0x1b, 0x1b, b'O', last, ..] => Token::Read(modified_cursor(*last), 4),
        [0x1b, b'[', rest @ ..] => control(rest),
        [0x1b, b'O', last, ..] => Token::Read(ss3_key(*last), 3),
        [0x1b, b']', rest @ ..] => string_sequence(rest, true),
        [0x1b, b'P' | b'_' | b'X' | b'^', rest @ ..] => string_sequence(rest, false),
        [0x1b, b'\\', ..] => Token::Read(None, 2),
        // macOS Terminal / iTerm2 Option+Left / Option+Right defaults.
        [0x1b, b'b', ..] => Token::Read(Some(Key::Home), 2),
        [0x1b, b'f', ..] => Token::Read(Some(Key::End), 2),
        [0x1b, ..] | [b'q' | b'Q' | 0x03, ..] => Token::Read(Some(Key::Quit), 1),
        _ => {
            if let Some(len) = orphaned_sgr_mouse_len(bytes) {
                return Token::Read(None, len);
            }
            match bytes {
                [b'k', ..] => Token::Read(Some(Key::Up), 1),
                [b'j', ..] => Token::Read(Some(Key::Down), 1),
                [b'h', ..] => Token::Read(Some(Key::Left), 1),
                [b'l', ..] => Token::Read(Some(Key::Right), 1),
                [b'K' | 0x15 | 0x02, ..] => Token::Read(Some(Key::PageUp), 1),
                [b'J' | b' ' | 0x04 | 0x06, ..] => Token::Read(Some(Key::PageDown), 1),
                [b'g' | b'H', ..] => Token::Read(Some(Key::Home), 1),
                [b'G' | b'L', ..] => Token::Read(Some(Key::End), 1),
                [b'c' | b'C', ..] => Token::Read(Some(Key::OpenConfig), 1),
                [b'm' | b'M', ..] => Token::Read(Some(Key::ToggleAllShort), 1),
                [b't' | b'T', ..] => Token::Read(Some(Key::ToggleShort), 1),
                [b'v' | b'V', ..] => Token::Read(Some(Key::ToggleColors), 1),
                [b'\t', ..] => Token::Read(Some(Key::TabNext), 1),
                [b @ b'1'..=b'9', ..] => Token::Read(Some(Key::TabSelect((b - b'1') as usize)), 1),
                [b's' | b'S', ..] => Token::Read(Some(Key::SaveConfig), 1),
                [b'a' | b'A', ..] => Token::Read(Some(Key::SaveAs), 1),
                [b'o' | b'O', ..] => Token::Read(Some(Key::LoadLayout), 1),
                [b'r' | b'R', ..] => Token::Read(Some(Key::ResetConfig), 1),
                [0x7f | 0x08, ..] => Token::Read(Some(Key::DeleteItem), 1),
                [b'[' | b'u' | b'<', ..] => Token::Read(Some(Key::MoveUp), 1),
                [b']' | b'd' | b'>', ..] => Token::Read(Some(Key::MoveDown), 1),
                [b'\r' | b'\n', ..] => Token::Read(Some(Key::Enter), 1),
                [b'y' | b'Y', ..] => Token::Read(Some(Key::ConfirmYes), 1),
                [b'n' | b'N', ..] => Token::Read(Some(Key::ConfirmNo), 1),
                [_, ..] => Token::Read(None, 1),
                [] => Token::Rest,
            }
        }
    }
}

/// A Meta-prefixed control sequence (`ESC ESC [ ...`, e.g. Alt+Arrow on macOS/iTerm2/xterm).
fn meta_control(rest: &[u8]) -> Token {
    match rest.iter().position(|b| !(0x20..=0x3f).contains(b)) {
        Some(at) if (0x40..=0x7e).contains(&rest[at]) => {
            let key = match (&rest[..at], rest[at]) {
                (_, last) if modified_cursor(last).is_some() => modified_cursor(last),
                (params, last) => control_key(params, last),
            };
            Token::Read(key, at + 4)
        }
        Some(at) if rest[at] == 0x1b => Token::Read(None, at + 3),
        Some(at) => Token::Read(None, at + 4),
        None if rest.len() < SEQUENCE_MAX => Token::Rest,
        None => Token::Read(None, rest.len() + 3),
    }
}

/// A control sequence after its `ESC [`: legacy X10 mouse (`M Cb Cx Cy`), or CSI parameter and
/// intermediate bytes followed by one final byte.
fn control(rest: &[u8]) -> Token {
    if rest.starts_with(b"M") {
        return if rest.len() < 4 {
            Token::Rest
        } else {
            Token::Read(mouse_wheel(rest[1].saturating_sub(32)), 6)
        };
    }
    match rest.iter().position(|b| !(0x20..=0x3f).contains(b)) {
        Some(at) if (0x40..=0x7e).contains(&rest[at]) => {
            Token::Read(control_key(&rest[..at], rest[at]), at + 3)
        }
        Some(at) if rest[at] == 0x1b => Token::Read(None, at + 2),
        Some(at) => Token::Read(None, at + 3),
        None if rest.len() < SEQUENCE_MAX => Token::Rest,
        None => Token::Read(None, rest.len() + 2),
    }
}

fn parse_u32_prefix(bytes: &[u8]) -> Option<u32> {
    let end = bytes
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(bytes.len());
    if end == 0 {
        return None;
    }
    std::str::from_utf8(&bytes[..end]).ok()?.parse().ok()
}

/// Parses an xterm/SGR 1006 mouse button byte into a 2D scroll action.
fn mouse_wheel(cb: u8) -> Option<Key> {
    if cb & 64 == 0 || cb & 32 != 0 {
        return None;
    }
    let shift = cb & 4 != 0;
    let ctrl = cb & 16 != 0;
    match cb & 3 {
        0 if shift => Some(Key::ScrollLeft),
        1 if shift => Some(Key::ScrollRight),
        0 if ctrl => Some(Key::PageUp),
        1 if ctrl => Some(Key::PageDown),
        2 if ctrl => Some(Key::Home),
        3 if ctrl => Some(Key::End),
        0 => Some(Key::ScrollUp),
        1 => Some(Key::ScrollDown),
        2 => Some(Key::ScrollLeft),
        3 => Some(Key::ScrollRight),
        _ => None,
    }
}

/// Parses SGR 1006 extended mouse coordinates (`Cb;Cx;Cy` with final `M` or `m`).
fn parse_sgr_mouse(sgr: &[u8], last: u8) -> Option<Key> {
    let text = std::str::from_utf8(sgr).ok()?;
    let mut parts = text.split(';');
    let cb: u8 = parts.next()?.parse().ok()?;
    let cx: u16 = parts.next()?.parse().ok()?;
    let cy: u16 = parts.next()?.parse().ok()?;
    let col = cx.saturating_sub(1);
    let row = cy.saturating_sub(1);
    if cb & 64 != 0 {
        return if last == b'M' { mouse_wheel(cb) } else { None };
    }
    if last == b'm' {
        return Some(Key::MouseUp { col, row });
    }
    if last != b'M' {
        return None;
    }
    if cb & 32 != 0 {
        return match cb & 3 {
            0 => Some(Key::MouseDrag { col, row }),
            3 => Some(Key::MouseMove { col, row }),
            _ => None,
        };
    }
    if cb & 3 == 0 {
        return Some(Key::MouseDown { col, row });
    }
    None
}

fn control_key(parameters: &[u8], last: u8) -> Option<Key> {
    // SGR 1006 extended mouse reporting: `ESC [ < Cb ; Cx ; Cy M` (press/wheel/drag) / `m` (release).
    if let Some(sgr) = parameters.strip_prefix(b"<") {
        return parse_sgr_mouse(sgr, last);
    }
    if parameters.is_empty() {
        if last == b'Z' {
            return Some(Key::TabPrev);
        }
        return cursor(last).or_else(|| rxvt_modified_cursor(last));
    }
    let (first, second) = match parameters.iter().position(|&b| b == b';') {
        Some(semi) => (&parameters[..semi], Some(&parameters[semi + 1..])),
        None => (parameters, None),
    };
    // Ignore Kitty keyboard protocol key-release events (`:<event>` where 3 = release).
    if second.is_some_and(|s| s.ends_with(b":3")) {
        return None;
    }
    match last {
        b'A' | b'B' | b'C' | b'D' => {
            let modifier = second
                .and_then(parse_u32_prefix)
                .or_else(|| parse_u32_prefix(first))
                .unwrap_or(1);
            if modifier >= 2 {
                modified_cursor(last)
            } else {
                cursor(last)
            }
        }
        b'H' => Some(Key::Home),
        b'F' => Some(Key::End),
        b'~' => match parse_u32_prefix(first) {
            Some(3) => Some(Key::DeleteItem),
            Some(5) => Some(Key::PageUp),
            Some(6) => Some(Key::PageDown),
            Some(1 | 7) => Some(Key::Home),
            Some(4 | 8) => Some(Key::End),
            _ => None,
        },
        _ => None,
    }
}

/// The key a cursor sequence ends in, in its `ESC [` and its `ESC O` form alike.
fn cursor(last: u8) -> Option<Key> {
    match last {
        b'A' => Some(Key::Up),
        b'B' => Some(Key::Down),
        b'C' => Some(Key::Right),
        b'D' => Some(Key::Left),
        b'H' => Some(Key::Home),
        b'F' => Some(Key::End),
        _ => None,
    }
}

/// Modified arrow keys (Ctrl/Alt/Shift/Super + Arrow): Left=Home, Up=PageUp, Down=PageDown, Right=End.
fn modified_cursor(last: u8) -> Option<Key> {
    match last {
        b'A' | b'a' => Some(Key::PageUp),
        b'B' | b'b' => Some(Key::PageDown),
        b'C' | b'c' => Some(Key::End),
        b'D' | b'd' => Some(Key::Home),
        b'H' => Some(Key::Home),
        b'F' => Some(Key::End),
        _ => None,
    }
}

/// rxvt/urxvt encode Shift+Arrow as `ESC [ a/b/c/d` and Ctrl+Arrow as `ESC O a/b/c/d`.
fn rxvt_modified_cursor(last: u8) -> Option<Key> {
    match last {
        b'a' | b'b' | b'c' | b'd' => modified_cursor(last),
        _ => None,
    }
}

fn ss3_key(last: u8) -> Option<Key> {
    cursor(last).or_else(|| rxvt_modified_cursor(last))
}

/// The keys in the terminal's bytes, and the start of an escape sequence the next read may complete;
/// anything else is ignored.
pub fn keys(bytes: &[u8]) -> (Vec<Key>, &[u8]) {
    let mut found = Vec::new();
    let mut rest = bytes;
    while let Token::Read(key, used) = token(rest) {
        found.extend(key);
        rest = &rest[used..];
    }
    (found, rest)
}

/// Flat page retained for compatibility with existing callers/tests.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Page {
    pub fixed: Vec<String>,
    pub scrolled: Vec<String>,
}

impl Page {
    /// The widest line's display columns, fixed or scrolled.
    fn widest(&self) -> usize {
        self.fixed
            .iter()
            .chain(&self.scrolled)
            .map(|line| cells::width(&cells::printable(line)))
            .max()
            .unwrap_or(0)
    }

    /// The rows the fixed lines take of a screen of `rows` (the status line takes one), and the rows left for
    /// the scrolled lines.
    #[cfg(test)]
    fn rows(&self, rows: usize) -> (usize, usize) {
        let body = rows.saturating_sub(1);
        let fixed = self.fixed.len().min(body);
        (fixed, body - fixed)
    }
}

/// Computed vertical geometry of a `LiveFrame` on a terminal of `screen_rows` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveLayout {
    pub tab_bar_rows: usize,
    pub panel_rows: usize,
    pub header_rows: usize,
    pub header_y: usize,
    pub pin_running: bool,
    pub pinned_rows: usize,
    pub scroll_height: usize,
    pub scroll_total: usize,
}

impl LiveLayout {
    pub fn compute(frame: &LiveFrame, screen_rows: usize) -> Self {
        Self::compute_with_tabs(frame, screen_rows, 0)
    }

    pub fn compute_with_tabs(frame: &LiveFrame, screen_rows: usize, tab_bar_rows: usize) -> Self {
        let usable = screen_rows.saturating_sub(1 + tab_bar_rows); // 1 row reserved for bottom status bar
        let panel_rows = frame.panel.len().min(usable);
        let after_panel = usable - panel_rows;
        let header_rows = usize::from(!frame.header.is_empty() && after_panel > 0);
        let header_y = tab_bar_rows + panel_rows;
        let after_header = after_panel - header_rows;
        let pinned_needed = if frame.running_rows.is_empty() {
            0
        } else {
            frame.running_rows.len() + 1 // running rows + dashed separator
        };
        let pin_running =
            pinned_needed > 0 && after_header >= pinned_needed + MIN_SCROLLED_ROWS_FOR_PIN;
        let (pinned_rows, scroll_height, scroll_total) = if pin_running {
            (
                pinned_needed,
                after_header - pinned_needed,
                frame.body_rows.len(),
            )
        } else {
            let total = frame.running_rows.len()
                + usize::from(!frame.separator.is_empty())
                + frame.body_rows.len();
            (0, after_header, total)
        };
        Self {
            tab_bar_rows,
            panel_rows,
            header_rows,
            header_y,
            pin_running,
            pinned_rows,
            scroll_height,
            scroll_total,
        }
    }
}

/// The part of the page in view: the first scrolled row shown, and the first column of the job table.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Window {
    pub top: usize,
    pub left: usize,
}

impl Window {
    pub fn moved(self, key: Key, page: &Page, rows: usize, columns: usize) -> Window {
        self.moved_bounds(key, page.scrolled.len(), page.widest(), rows, columns)
    }

    pub fn within(self, page: &Page, rows: usize, columns: usize) -> Window {
        self.within_bounds(page.scrolled.len(), page.widest(), rows, columns)
    }

    pub fn moved_bounds(
        self,
        key: Key,
        total_rows: usize,
        widest: usize,
        rows: usize,
        columns: usize,
    ) -> Window {
        let moved = match key {
            Key::Up => Window {
                top: self.top.saturating_sub(1),
                ..self
            },
            Key::Down => Window {
                top: self.top + 1,
                ..self
            },
            Key::Left => Window {
                left: self.left.saturating_sub(COLUMN_STEP),
                ..self
            },
            Key::Right => Window {
                left: self.left + COLUMN_STEP,
                ..self
            },
            Key::ScrollUp => Window {
                top: self.top.saturating_sub(SCROLL_ROWS),
                ..self
            },
            Key::ScrollDown => Window {
                top: self.top + SCROLL_ROWS,
                ..self
            },
            Key::ScrollLeft => Window {
                left: self.left.saturating_sub(SCROLL_COLUMNS),
                ..self
            },
            Key::ScrollRight => Window {
                left: self.left + SCROLL_COLUMNS,
                ..self
            },
            Key::PageUp => Window {
                top: self.top.saturating_sub(rows),
                ..self
            },
            Key::PageDown => Window {
                top: self.top + rows,
                ..self
            },
            Key::Home => Window::default(),
            Key::End => Window {
                top: usize::MAX,
                left: 0,
            },
            _ => self,
        };
        moved.within_bounds(total_rows, widest, rows, columns)
    }

    pub fn within_bounds(
        self,
        total_rows: usize,
        widest: usize,
        rows: usize,
        columns: usize,
    ) -> Window {
        Window {
            top: self.top.min(total_rows.saturating_sub(rows)),
            left: self.left.min(widest.saturating_sub(columns)),
        }
    }

    fn offset(self) -> (u16, u16) {
        let cells = |value: usize| u16::try_from(value).unwrap_or(u16::MAX);
        (cells(self.top), cells(self.left))
    }
}

/// Interactive state for the live TUI (column prefs, drag-reorder state, modal column dialog, toast message).
/// Sub-mode of the Column Configuration modal dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DialogMode {
    #[default]
    Closed,
    Columns,
    ConfirmReset,
    SaveAs,
    LoadLayout,
}

/// One entry listed in the Load Layout picker (either a persisted named layout or an in-memory session snapshot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutChoice {
    Named { name: String, columns: Vec<ColumnPref> },
    Session { label: String, columns: Vec<ColumnPref> },
}

impl LayoutChoice {
    pub fn display_row(&self) -> String {
        match self {
            LayoutChoice::Named { name, .. } => format!(" [saved]    {name}"),
            LayoutChoice::Session { label, .. } => format!(" [session]  {label}"),
        }
    }
}

fn now_hhmmss() -> String {
    crate::local_time::at(crate::protocol::now_unix())
        .map(|t| format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second))
        .unwrap_or_else(|| "session".into())
}

/// Stateful terminal byte buffer that distinguishes a lone `Esc` (`ESCAPE_WAIT`) from a
/// multi-byte escape sequence split across SSH / `oxssh` reads (`SEQUENCE_WAIT`), and strips
/// complete escape sequences (such as SGR mouse motion) during modal text input (`SaveAs`).
#[derive(Debug, Default)]
struct EscapeBuffer {
    pending: Vec<u8>,
    since: Option<Instant>,
}

impl EscapeBuffer {
    fn timeout(&self) -> Duration {
        if self.pending == [0x1b] || self.pending == [0x1b, 0x1b] {
            ESCAPE_WAIT
        } else {
            SEQUENCE_WAIT
        }
    }

    fn poll_wait(&self, refresh: Duration, now: Instant) -> Duration {
        if self.pending.is_empty() {
            refresh
        } else {
            let deadline = self.since.unwrap_or(now) + self.timeout();
            refresh.min(deadline.saturating_duration_since(now))
        }
    }

    fn push_keys(&mut self, bytes: &[u8], now: Instant) -> Vec<Key> {
        self.pending.extend_from_slice(bytes);
        let (pressed, rest) = keys(&self.pending);
        let rest = rest.to_vec();
        if rest.is_empty() {
            self.pending.clear();
            self.since = None;
        } else {
            self.pending = rest;
            self.since = Some(now);
        }
        pressed
    }

    /// Consumes complete escape sequences (e.g. SGR mouse hover/scroll) while in `SaveAs` text
    /// input, buffering incomplete sequences and forwarding literal text bytes (and a lone
    /// non-sequence `0x1b`) to `handle_save_as_bytes`.
    fn push_text_bytes(&mut self, bytes: &[u8], now: Instant) -> Vec<u8> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut offset = 0usize;
        while offset < self.pending.len() {
            let slice = &self.pending[offset..];
            if slice[0] == 0x1b {
                match token(slice) {
                    Token::Rest => break,
                    Token::Read(_, used) if used >= 2 => {
                        // Complete multi-byte escape sequence (mouse hover, arrows, OSC, etc.): ignore.
                        offset += used;
                    }
                    Token::Read(_, _) => {
                        out.push(0x1b);
                        offset += 1;
                    }
                }
            } else {
                out.push(slice[0]);
                offset += 1;
            }
        }
        if offset >= self.pending.len() {
            self.pending.clear();
            self.since = None;
        } else {
            self.pending.drain(..offset);
            self.since = Some(now);
        }
        out
    }

    fn flush_expired(&mut self, now: Instant) -> Vec<Key> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let since = self.since.unwrap_or(now);
        if now.saturating_duration_since(since) < self.timeout() {
            return Vec::new();
        }
        let is_esc = self.pending == [0x1b];
        self.pending.clear();
        self.since = None;
        if is_esc {
            vec![Key::Quit]
        } else {
            Vec::new()
        }
    }
}

/// Interactive state for the live TUI (column prefs, drag-reorder state, modal column dialog,
/// named layouts, unnamed session snapshots auto-saved on menu close, and toast message).
#[derive(Debug, Clone)]
pub struct LiveState {
    pub prefs: LivePrefs,
    /// Path to `live.json` when persistence is enabled (`None` in unit tests unless explicitly injected).
    config_path: Option<PathBuf>,
    /// Last `prefs.columns` persisted to `config_path` (for change-only auto-save).
    last_persisted_columns: Vec<ColumnPref>,
    /// Currently active saved named layout, cleared once the user diverges from it.
    pub active_layout: Option<String>,
    /// Last observed on-disk revision/stamp of `config_path`, used to avoid stale-terminal clobbering.
    disk_meta: DiskMeta,
    /// True when this terminal has local column edits not yet written to `config_path`.
    has_unsaved_edit: bool,
    pub window: Window,
    pub active_tab: String,
    pub tabs: Vec<TabEntry>,
    tab_windows: HashMap<String, Window>,
    pub drag_col: Option<ColId>,
    drag_changed: bool,
    pub dialog_mode: DialogMode,
    load_return_mode: DialogMode,
    save_as_return_mode: DialogMode,
    pub dialog_cursor: usize,
    pub dialog_scroll: usize,
    pub load_cursor: usize,
    pub load_scroll: usize,
    pub save_as_input: String,
    /// Columns at the moment the dialog was opened; used to auto-save an unnamed snapshot on close only if changed.
    menu_open_columns: Option<Vec<ColumnPref>>,
    /// In-memory session snapshots (`(label, columns)`), oldest first; never written to disk unless saved by name.
    pub session_snapshots: Vec<(String, Vec<ColumnPref>)>,
    next_unnamed_id: usize,
    pub hover: Option<(u16, u16)>,
    pub active_tooltip: Option<(u16, u16, Tooltip)>,
    pub toast: Option<(String, Instant)>,
}

impl Default for LiveState {
    fn default() -> Self {
        Self::new(LivePrefs::default())
    }
}

impl LiveState {
    pub fn new(prefs: LivePrefs) -> Self {
        Self::new_with_path(prefs, None)
    }

    pub fn new_with_loaded(loaded: LoadedLivePrefs, config_path: Option<PathBuf>) -> Self {
        let initial = loaded.prefs.columns.clone();
        Self {
            prefs: loaded.prefs,
            config_path,
            last_persisted_columns: initial.clone(),
            active_layout: loaded.meta.active_layout.clone(),
            disk_meta: loaded.meta,
            has_unsaved_edit: false,
            window: Window::default(),
            active_tab: GPU_TAB_ID.into(),
            tabs: vec![TabEntry::gpu()],
            tab_windows: HashMap::new(),
            drag_col: None,
            drag_changed: false,
            dialog_mode: DialogMode::Closed,
            load_return_mode: DialogMode::Closed,
            save_as_return_mode: DialogMode::Columns,
            dialog_cursor: 0,
            dialog_scroll: 0,
            load_cursor: 0,
            load_scroll: 0,
            save_as_input: String::new(),
            menu_open_columns: None,
            session_snapshots: vec![("Startup".into(), initial)],
            next_unnamed_id: 1,
            hover: None,
            active_tooltip: None,
            toast: None,
        }
    }

    pub fn new_with_path(prefs: LivePrefs, config_path: Option<PathBuf>) -> Self {
        let (disk_meta, active_layout) = match config_path
            .as_deref()
            .and_then(|p| LivePrefs::load_with_meta(p).ok())
        {
            Some(loaded) => {
                let active = if loaded.prefs.columns == prefs.columns {
                    loaded.meta.active_layout.clone()
                } else {
                    None
                };
                (loaded.meta, active)
            }
            None => (DiskMeta::default(), None),
        };
        let initial = prefs.columns.clone();
        Self {
            prefs,
            config_path,
            last_persisted_columns: initial.clone(),
            active_layout,
            disk_meta,
            has_unsaved_edit: false,
            window: Window::default(),
            active_tab: GPU_TAB_ID.into(),
            tabs: vec![TabEntry::gpu()],
            tab_windows: HashMap::new(),
            drag_col: None,
            drag_changed: false,
            dialog_mode: DialogMode::Closed,
            load_return_mode: DialogMode::Closed,
            save_as_return_mode: DialogMode::Columns,
            dialog_cursor: 0,
            dialog_scroll: 0,
            load_cursor: 0,
            load_scroll: 0,
            save_as_input: String::new(),
            menu_open_columns: None,
            session_snapshots: vec![("Startup".into(), initial)],
            next_unnamed_id: 1,
            hover: None,
            active_tooltip: None,
            toast: None,
        }
    }

    /// Immediately persists an explicit user column change or layout load to `config_path`,
    /// merging with the latest named layouts and unknown future columns on disk.
    fn persist_user_edit(&mut self) -> Result<(), String> {
        self.has_unsaved_edit = true;
        let Some(path) = self.config_path.clone() else {
            self.last_persisted_columns = self.prefs.columns.clone();
            self.has_unsaved_edit = false;
            return Ok(());
        };
        let active = self.active_layout.clone();
        match self
            .prefs
            .persist_columns_with_meta(&path, active.as_deref(), None)
        {
            Ok(Some(meta)) => {
                self.disk_meta = meta;
                self.last_persisted_columns = self.prefs.columns.clone();
                self.has_unsaved_edit = false;
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Flushes any unsaved local column layout on dialog close or exit without clobbering a
    /// newer layout written concurrently by another terminal.
    pub fn persist_current_columns_if_changed(&mut self) {
        if !self.has_unsaved_edit && self.prefs.columns == self.last_persisted_columns {
            return;
        }
        let Some(path) = self.config_path.clone() else {
            return;
        };
        let active = self.active_layout.clone();
        let expected = self.disk_meta.clone();
        if let Ok(Some(meta)) =
            self.prefs
                .persist_columns_with_meta(&path, active.as_deref(), Some(&expected))
        {
            self.disk_meta = meta;
            self.last_persisted_columns = self.prefs.columns.clone();
            self.has_unsaved_edit = false;
        }
    }

    /// Explicit save triggered by the user (`S` / `[ Save (S) ]`).
    fn save_current_explicit(&mut self) {
        let Some(path) = self.config_path.clone() else {
            self.set_toast("Saved in memory (no config path)".to_string());
            return;
        };
        match self.persist_user_edit() {
            Ok(()) => self.set_toast(format!("Saved {}", path.display())),
            Err(e) => self.set_toast(format!("Save failed: {e}")),
        }
    }

    /// Refreshes named layouts from `config_path` so layouts saved in another terminal appear immediately.
    fn reload_layouts(&mut self) {
        if let Some(path) = self.config_path.as_deref() {
            self.prefs.reload_layouts_from(path);
        }
    }

    pub fn dialog_open(&self) -> bool {
        self.dialog_mode != DialogMode::Closed
    }

    pub fn is_gpu_tab(&self) -> bool {
        self.active_tab == GPU_TAB_ID
    }

    pub fn tab_bar_rows(&self) -> usize {
        usize::from(self.tabs.len() > 1)
    }

    pub fn active_tab_index(&self) -> usize {
        self.tabs
            .iter()
            .position(|t| t.id == self.active_tab)
            .unwrap_or(0)
    }

    /// Updates available tabs and falls back cleanly to the GPU Queue tab if the active plugin tab vanished.
    pub fn sync_tabs(&mut self, tabs: Vec<TabEntry>) -> bool {
        let tabs = if tabs.is_empty() {
            vec![TabEntry::gpu()]
        } else {
            tabs
        };
        let mut changed = self.tabs != tabs;
        self.tabs = tabs;
        if !self.tabs.iter().any(|t| t.id == self.active_tab) {
            self.tab_windows.insert(self.active_tab.clone(), self.window);
            self.active_tab = self.tabs[0].id.clone();
            self.window = self
                .tab_windows
                .get(&self.active_tab)
                .copied()
                .unwrap_or_default();
            self.drag_col = None;
            self.active_tooltip = None;
            changed = true;
        }
        changed
    }

    /// Switches to `tabs[idx]`, preserving independent scroll position per tab.
    pub fn switch_tab(&mut self, idx: usize) -> bool {
        let Some(target) = self.tabs.get(idx) else {
            return false;
        };
        if target.id == self.active_tab {
            return false;
        }
        let next_id = target.id.clone();
        if std::mem::take(&mut self.drag_changed) {
            let _ = self.persist_user_edit();
        }
        self.tab_windows.insert(self.active_tab.clone(), self.window);
        self.active_tab = next_id;
        self.window = self
            .tab_windows
            .get(&self.active_tab)
            .copied()
            .unwrap_or_default();
        self.drag_col = None;
        self.active_tooltip = None;
        true
    }

    pub fn is_text_input(&self) -> bool {
        self.dialog_mode == DialogMode::SaveAs
    }

    fn record_unnamed_snapshot(&mut self, columns: Vec<ColumnPref>) {
        if self
            .session_snapshots
            .last()
            .is_some_and(|(_, last)| last == &columns)
        {
            return;
        }
        let id = self.next_unnamed_id;
        self.next_unnamed_id += 1;
        self.session_snapshots
            .push((format!("Unsaved #{id} ({})", now_hhmmss()), columns));
    }

    pub fn open_dialog(&mut self, mode: DialogMode) {
        self.reload_layouts();
        if std::mem::take(&mut self.drag_changed) {
            let _ = self.persist_user_edit();
        }
        let prev_mode = self.dialog_mode;
        if prev_mode == DialogMode::Closed {
            // Preserve any outside-menu tweaks (e.g. header mouse drag or `m`) before editing.
            if self
                .session_snapshots
                .last()
                .is_none_or(|(_, last)| last != &self.prefs.columns)
            {
                self.record_unnamed_snapshot(self.prefs.columns.clone());
            }
            self.menu_open_columns = Some(self.prefs.columns.clone());
        }
        self.drag_col = None;
        self.dialog_mode = mode;
        if mode == DialogMode::LoadLayout {
            self.load_return_mode = if prev_mode == DialogMode::Closed {
                DialogMode::Closed
            } else {
                DialogMode::Columns
            };
            self.load_cursor = 0;
            self.load_scroll = 0;
        } else if mode == DialogMode::SaveAs {
            self.save_as_return_mode = if prev_mode == DialogMode::Closed {
                DialogMode::Closed
            } else {
                DialogMode::Columns
            };
            self.save_as_input.clear();
        }
    }

    /// Closes the dialog; if the column config changed since opening, auto-saves an unnamed session snapshot
    /// and persists the active layout so restarts remember the last layout.
    pub fn close_dialog(&mut self) {
        if let Some(opened_with) = self.menu_open_columns.take() {
            if self.prefs.columns != opened_with {
                self.record_unnamed_snapshot(self.prefs.columns.clone());
            }
        }
        self.persist_current_columns_if_changed();
        self.dialog_mode = DialogMode::Closed;
        self.save_as_input.clear();
    }

    /// Lists all loadable layouts: saved named layouts (alphabetical) followed by in-memory session snapshots (newest first).
    pub fn layout_choices(&self) -> Vec<LayoutChoice> {
        let mut out = Vec::with_capacity(self.prefs.layouts.len() + self.session_snapshots.len());
        for (name, cols) in &self.prefs.layouts {
            out.push(LayoutChoice::Named {
                name: name.clone(),
                columns: cols.clone(),
            });
        }
        for (label, cols) in self.session_snapshots.iter().rev() {
            out.push(LayoutChoice::Session {
                label: label.clone(),
                columns: cols.clone(),
            });
        }
        out
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(4)));
    }

    pub fn active_toast(&self) -> Option<&str> {
        self.toast
            .as_ref()
            .filter(|(_, until)| Instant::now() < *until)
            .map(|(m, _)| m.as_str())
    }

    /// Computes the centered dialog rect for a screen of `(rows, cols)`.
    pub fn dialog_rect(rows: usize, cols: usize) -> Rect {
        let width = cols.min(90).max(20) as u16;
        let height = rows.min(36).max(12) as u16;
        let x = ((cols as u16).saturating_sub(width)) / 2;
        let y = ((rows as u16).saturating_sub(height)) / 2;
        Rect::new(x, y, width, height)
    }

    /// Header lines inside the dialog above the scrollable column list.
    const DIALOG_HEADER_LINES: usize = 3;

    /// Visible list rows inside the dialog (`inner.height - header(3) - footer(2)`).
    fn dialog_list_height(rect: Rect) -> usize {
        let inner_h = usize::from(rect.height.saturating_sub(2));
        inner_h
            .saturating_sub(Self::DIALOG_HEADER_LINES + 2)
            .max(1)
    }

    /// Handles raw terminal bytes while typing a layout name in `DialogMode::SaveAs`.
    /// Complete escape sequences (e.g. SGR mouse hover) are ignored; lone Escape or Ctrl-C cancels.
    /// Returns `(prefs_changed, dirty)`.
    pub fn handle_save_as_bytes(&mut self, bytes: &[u8]) -> (bool, bool) {
        let mut dirty = false;
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            match b {
                0x1b => {
                    if let Token::Read(_, used) = token(&bytes[i..]) {
                        if used >= 2 {
                            i += used;
                            continue;
                        }
                    }
                    // Lone Escape cancels SaveAs and returns to previous dialog/view.
                    let ret = self.save_as_return_mode;
                    if ret == DialogMode::Closed {
                        self.close_dialog();
                    } else {
                        self.dialog_mode = ret;
                        self.save_as_input.clear();
                    }
                    return (false, true);
                }
                0x03 => {
                    let ret = self.save_as_return_mode;
                    if ret == DialogMode::Closed {
                        self.close_dialog();
                    } else {
                        self.dialog_mode = ret;
                        self.save_as_input.clear();
                    }
                    return (false, true);
                }
                b'\r' | b'\n' => {
                    let name = self.save_as_input.trim().to_string();
                    let result = if let Some(path) = self.config_path.clone() {
                        match self.prefs.persist_named_layout_with_meta(&path, &name) {
                            Ok((saved_name, meta)) => {
                                self.disk_meta = meta;
                                self.active_layout = Some(saved_name.clone());
                                self.last_persisted_columns = self.prefs.columns.clone();
                                self.has_unsaved_edit = false;
                                Ok((saved_name, None))
                            }
                            Err(e) => {
                                // Still keep it in memory if validation passed and only disk failed.
                                match self.prefs.save_named_layout(&name) {
                                    Ok(saved_name) => {
                                        self.active_layout = Some(saved_name.clone());
                                        Ok((saved_name, Some(e)))
                                    }
                                    Err(val_err) => Err(val_err),
                                }
                            }
                        }
                    } else {
                        self.prefs.save_named_layout(&name).map(|saved_name| {
                            self.active_layout = Some(saved_name.clone());
                            (saved_name, None)
                        })
                    };
                    match result {
                        Ok((saved_name, None)) => {
                            self.set_toast(format!("Saved layout '{saved_name}'"));
                            let ret = self.save_as_return_mode;
                            if ret == DialogMode::Closed {
                                self.close_dialog();
                            } else {
                                self.dialog_mode = ret;
                                self.save_as_input.clear();
                            }
                        }
                        Ok((saved_name, Some(err))) => {
                            self.set_toast(format!(
                                "Saved layout '{saved_name}' in memory (disk write failed: {err})"
                            ));
                            let ret = self.save_as_return_mode;
                            if ret == DialogMode::Closed {
                                self.close_dialog();
                            } else {
                                self.dialog_mode = ret;
                                self.save_as_input.clear();
                            }
                        }
                        Err(e) => {
                            self.set_toast(e);
                        }
                    }
                    return (false, true);
                }
                0x7f | 0x08 => {
                    if self.save_as_input.pop().is_some() {
                        dirty = true;
                    }
                }
                0x20..=0x7e => {
                    if self.save_as_input.len() < 48 {
                        self.save_as_input.push(b as char);
                        dirty = true;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        (false, dirty)
    }

    /// Handles one input key/mouse event; returns `(quit, prefs_changed, dirty)`.
    pub fn handle_key(
        &mut self,
        key: Key,
        frame: &LiveFrame,
        rows: usize,
        cols: usize,
    ) -> (bool, bool, bool) {
        if self.dialog_open() {
            return self.handle_dialog_key(key, rows, cols);
        }
        let tab_rows = self.tab_bar_rows();
        let layout = LiveLayout::compute_with_tabs(frame, rows, tab_rows);
        match key {
            Key::Quit => return (true, false, false),
            Key::TabNext => {
                if self.tabs.len() > 1 {
                    let next = (self.active_tab_index() + 1) % self.tabs.len();
                    if self.switch_tab(next) {
                        return (false, true, true);
                    }
                }
                return (false, false, false);
            }
            Key::TabPrev => {
                if self.tabs.len() > 1 {
                    let cur = self.active_tab_index();
                    let prev = if cur == 0 {
                        self.tabs.len() - 1
                    } else {
                        cur - 1
                    };
                    if self.switch_tab(prev) {
                        return (false, true, true);
                    }
                }
                return (false, false, false);
            }
            Key::TabSelect(idx) => {
                if self.tabs.len() > 1 && self.switch_tab(idx) {
                    return (false, true, true);
                }
                return (false, false, false);
            }
            Key::OpenConfig => {
                if !self.is_gpu_tab() {
                    self.set_toast("Column settings apply to the GPU Queue tab");
                    return (false, false, true);
                }
                self.open_dialog(DialogMode::Columns);
                return (false, false, true);
            }
            Key::LoadLayout => {
                if !self.is_gpu_tab() {
                    self.set_toast("Column layouts apply to the GPU Queue tab");
                    return (false, false, true);
                }
                self.open_dialog(DialogMode::LoadLayout);
                return (false, false, true);
            }
            Key::SaveAs => {
                if !self.is_gpu_tab() {
                    self.set_toast("Column layouts apply to the GPU Queue tab");
                    return (false, false, true);
                }
                self.open_dialog(DialogMode::SaveAs);
                return (false, false, true);
            }
            Key::ToggleAllShort => {
                if !self.is_gpu_tab() {
                    self.set_toast("Short mode applies to the GPU Queue tab");
                    return (false, false, true);
                }
                self.prefs.toggle_all_short();
                self.active_layout = None;
                let save_err = self.persist_user_edit().err();
                let base = if self.prefs.all_short() {
                    "All columns: short mode"
                } else {
                    "All columns: full mode"
                };
                match save_err {
                    Some(e) => self.set_toast(format!("{base} (save failed: {e})")),
                    None => self.set_toast(base),
                }
                return (false, true, true);
            }
            Key::SaveConfig => {
                if !self.is_gpu_tab() {
                    self.set_toast("Column settings apply to the GPU Queue tab");
                    return (false, false, true);
                }
                self.save_current_explicit();
                return (false, false, true);
            }
            Key::MouseDown { col, row } => {
                self.hover = Some((col, row));
                if tab_rows > 0 && row == 0 {
                    let (_, hit_spans) = tab_bar_spans(&self.tabs, self.active_tab_index());
                    let x = usize::from(col);
                    if let Some((idx, _, _)) =
                        hit_spans.into_iter().find(|&(_, s, e)| x >= s && x < e)
                    {
                        if self.switch_tab(idx) {
                            return (false, true, true);
                        }
                    }
                    return (false, false, false);
                }
                if self.is_gpu_tab() && layout.header_rows > 0 && usize::from(row) == layout.header_y {
                    let x = usize::from(col) + self.window.left;
                    self.drag_col = frame.column_at(x);
                    self.drag_changed = false;
                    if self.drag_col.is_some() {
                        self.active_tooltip = None;
                    }
                    return (false, false, self.drag_col.is_some());
                }
                return (false, false, false);
            }
            Key::MouseDrag { col, row } => {
                self.hover = Some((col, row));
                if let Some(dragged) = self.drag_col {
                    let x = usize::from(col) + self.window.left;
                    if let Some(target) = frame.column_at(x) {
                        if self.prefs.move_col_to(dragged, target) {
                            self.drag_changed = true;
                            self.has_unsaved_edit = true;
                            self.active_layout = None;
                            return (false, true, true);
                        }
                    }
                }
                return (false, false, false);
            }
            Key::MouseMove { col, row } => {
                self.hover = Some((col, row));
                return (false, false, false);
            }
            Key::MouseUp { col, row } => {
                self.hover = Some((col, row));
                let was = self.drag_col.take().is_some();
                if std::mem::take(&mut self.drag_changed) {
                    let _ = self.persist_user_edit();
                }
                return (false, false, was);
            }
            other => {
                let next = self.window.moved_bounds(
                    other,
                    layout.scroll_total,
                    frame.table_width(),
                    layout.scroll_height,
                    cols,
                );
                let changed = next != self.window;
                self.window = next;
                (false, false, changed)
            }
        }
    }

    fn handle_dialog_key(&mut self, key: Key, rows: usize, cols: usize) -> (bool, bool, bool) {
        let len = self.prefs.columns.len();
        let rect = Self::dialog_rect(rows, cols);
        let list_height = Self::dialog_list_height(rect);
        let button_y = rect.height.saturating_sub(3);

        match self.dialog_mode {
            DialogMode::Closed => return (false, false, false),
            DialogMode::ConfirmReset => {
                match key {
                    Key::ConfirmYes => {
                        self.dialog_mode = DialogMode::Columns;
                        self.prefs.columns = default_columns();
                        self.active_layout = None;
                        let _ = self.persist_user_edit();
                        self.set_toast("Reset columns to defaults (previous layout still in Load)");
                        return (false, true, true);
                    }
                    Key::MouseDown { col, row } => {
                        if col >= rect.x
                            && col < rect.x + rect.width
                            && row >= rect.y
                            && row < rect.y + rect.height
                        {
                            let inner_y = row.saturating_sub(rect.y + 1);
                            let inner_x = col.saturating_sub(rect.x + 1);
                            // Footer: " Reset ALL column settings?  [ Confirm Reset (Y) ]  [ Cancel (N) ]"
                            if inner_y == button_y && (29..=49).contains(&inner_x) {
                                self.dialog_mode = DialogMode::Columns;
                                self.prefs.columns = default_columns();
                                self.active_layout = None;
                                let _ = self.persist_user_edit();
                                self.set_toast(
                                    "Reset columns to defaults (previous layout still in Load)",
                                );
                                return (false, true, true);
                            }
                        }
                        self.dialog_mode = DialogMode::Columns;
                        return (false, false, true);
                    }
                    _ => {
                        self.dialog_mode = DialogMode::Columns;
                        return (false, false, true);
                    }
                }
            }
            DialogMode::SaveAs => {
                // Fallback if keys arrive via handle_key (e.g. Esc/Enter in tests or EscapeBuffer timeout).
                return match key {
                    Key::Quit => {
                        let ret = self.save_as_return_mode;
                        if ret == DialogMode::Closed {
                            self.close_dialog();
                        } else {
                            self.dialog_mode = ret;
                            self.save_as_input.clear();
                        }
                        (false, false, true)
                    }
                    Key::Enter => {
                        let (pc, d) = self.handle_save_as_bytes(b"\n");
                        (false, pc, d)
                    }
                    _ => (false, false, false),
                };
            }
            DialogMode::LoadLayout => {
                let choices = self.layout_choices();
                let count = choices.len();
                if self.load_cursor >= count && count > 0 {
                    self.load_cursor = count - 1;
                }
                match key {
                    Key::Quit | Key::OpenConfig | Key::LoadLayout => {
                        let ret = self.load_return_mode;
                        if ret == DialogMode::Closed {
                            self.close_dialog();
                        } else {
                            self.dialog_mode = ret;
                        }
                        return (false, false, true);
                    }
                    Key::Up | Key::ScrollUp => {
                        self.load_cursor = self.load_cursor.saturating_sub(1);
                        if self.load_cursor < self.load_scroll {
                            self.load_scroll = self.load_cursor;
                        }
                        return (false, false, true);
                    }
                    Key::Down | Key::ScrollDown => {
                        if self.load_cursor + 1 < count {
                            self.load_cursor += 1;
                        }
                        if self.load_cursor >= self.load_scroll + list_height {
                            self.load_scroll = self.load_cursor + 1 - list_height;
                        }
                        return (false, false, true);
                    }
                    Key::Home => {
                        self.load_cursor = 0;
                        self.load_scroll = 0;
                        return (false, false, true);
                    }
                    Key::End => {
                        self.load_cursor = count.saturating_sub(1);
                        self.load_scroll = count.saturating_sub(list_height);
                        return (false, false, true);
                    }
                    Key::Enter => {
                        if let Some(choice) = choices.get(self.load_cursor) {
                            let msg = match choice {
                                LayoutChoice::Named { name, columns } => {
                                    self.prefs.columns = columns.clone();
                                    self.prefs.reconcile();
                                    self.active_layout = Some(name.clone());
                                    format!("Loaded layout '{name}'")
                                }
                                LayoutChoice::Session { label, columns } => {
                                    self.prefs.columns = columns.clone();
                                    self.prefs.reconcile();
                                    self.active_layout = None;
                                    format!("Restored '{label}'")
                                }
                            };
                            let save_err = self.persist_user_edit().err();
                            let ret = self.load_return_mode;
                            if ret == DialogMode::Closed {
                                self.close_dialog();
                            } else {
                                self.dialog_mode = ret;
                            }
                            match save_err {
                                Some(e) => self.set_toast(format!("{msg} (save failed: {e})")),
                                None => self.set_toast(msg),
                            }
                            return (false, true, true);
                        }
                        return (false, false, false);
                    }
                    Key::DeleteItem => {
                        if let Some(LayoutChoice::Named { name, .. }) = choices.get(self.load_cursor)
                        {
                            let removed = if let Some(path) = self.config_path.clone() {
                                match self.prefs.delete_named_layout_with_meta(&path, name) {
                                    Ok((removed, meta)) => {
                                        self.disk_meta = meta;
                                        removed
                                    }
                                    Err(_) => self.prefs.delete_named_layout(name),
                                }
                            } else {
                                self.prefs.delete_named_layout(name)
                            };
                            if removed {
                                if self.active_layout.as_deref() == Some(name.as_str()) {
                                    self.active_layout = None;
                                }
                                self.set_toast(format!("Deleted saved layout '{name}'"));
                                return (false, false, true);
                            }
                        }
                        return (false, false, false);
                    }
                    Key::MouseDown { col, row } => {
                        if col < rect.x
                            || col >= rect.x + rect.width
                            || row < rect.y
                            || row >= rect.y + rect.height
                        {
                            self.close_dialog();
                            return (false, false, true);
                        }
                        let inner_y = row.saturating_sub(rect.y + 1);
                        let inner_x = col.saturating_sub(rect.x + 1);
                        if inner_y == button_y {
                            // Footer: " [ Load (Enter) ]  [ Delete Saved (Del) ]  [ Back (Esc) ]"
                            if (1..=16).contains(&inner_x) {
                                return self.handle_dialog_key(Key::Enter, rows, cols);
                            } else if (19..=40).contains(&inner_x) {
                                return self.handle_dialog_key(Key::DeleteItem, rows, cols);
                            } else if (43..=56).contains(&inner_x) {
                                let ret = self.load_return_mode;
                                if ret == DialogMode::Closed {
                                    self.close_dialog();
                                } else {
                                    self.dialog_mode = ret;
                                }
                                return (false, false, true);
                            }
                        } else if usize::from(inner_y) >= Self::DIALOG_HEADER_LINES
                            && usize::from(inner_y) < Self::DIALOG_HEADER_LINES + list_height
                        {
                            let idx = self.load_scroll
                                + (usize::from(inner_y) - Self::DIALOG_HEADER_LINES);
                            if idx < count {
                                let already = self.load_cursor == idx;
                                self.load_cursor = idx;
                                if already {
                                    return self.handle_dialog_key(Key::Enter, rows, cols);
                                }
                                return (false, false, true);
                            }
                        }
                        return (false, false, false);
                    }
                    _ => return (false, false, false),
                }
            }
            DialogMode::Columns => {}
        }

        match key {
            Key::Quit | Key::OpenConfig => {
                self.close_dialog();
                (false, false, true)
            }
            Key::Up | Key::ScrollUp => {
                self.dialog_cursor = self.dialog_cursor.saturating_sub(1);
                if self.dialog_cursor < self.dialog_scroll {
                    self.dialog_scroll = self.dialog_cursor;
                }
                (false, false, true)
            }
            Key::Down | Key::ScrollDown => {
                if self.dialog_cursor + 1 < len {
                    self.dialog_cursor += 1;
                }
                if self.dialog_cursor >= self.dialog_scroll + list_height {
                    self.dialog_scroll = self.dialog_cursor + 1 - list_height;
                }
                (false, false, true)
            }
            Key::Home => {
                self.dialog_cursor = 0;
                self.dialog_scroll = 0;
                (false, false, true)
            }
            Key::End => {
                self.dialog_cursor = len.saturating_sub(1);
                self.dialog_scroll = len.saturating_sub(list_height);
                (false, false, true)
            }
            Key::PageDown => {
                let before = self.prefs.columns.clone();
                self.prefs.toggle_enabled(self.dialog_cursor);
                if self.prefs.columns != before {
                    self.active_layout = None;
                    let _ = self.persist_user_edit();
                }
                (false, true, true)
            }
            Key::ToggleShort | Key::TabNext | Key::Enter => {
                let before = self.prefs.columns.clone();
                self.prefs.toggle_short(self.dialog_cursor);
                if self.prefs.columns != before {
                    self.active_layout = None;
                    let _ = self.persist_user_edit();
                }
                (false, true, true)
            }
            Key::ToggleAllShort => {
                self.prefs.toggle_all_short();
                self.active_layout = None;
                let _ = self.persist_user_edit();
                (false, true, true)
            }
            Key::ToggleColors => {
                self.prefs.toggle_colors();
                theme::set_colors_enabled(self.prefs.colors);
                let _ = self.persist_user_edit();
                let label = if self.prefs.colors {
                    "Colors enabled"
                } else {
                    "Colors disabled (monochrome)"
                };
                self.set_toast(label);
                (false, true, true)
            }
            Key::MoveUp | Key::Left => {
                if self.dialog_cursor > 0 {
                    let from = self.dialog_cursor;
                    self.prefs.move_index(from, from - 1);
                    self.dialog_cursor -= 1;
                    if self.dialog_cursor < self.dialog_scroll {
                        self.dialog_scroll = self.dialog_cursor;
                    }
                    self.active_layout = None;
                    let _ = self.persist_user_edit();
                    (false, true, true)
                } else {
                    (false, false, false)
                }
            }
            Key::MoveDown | Key::Right => {
                if self.dialog_cursor + 1 < len {
                    let from = self.dialog_cursor;
                    self.prefs.move_index(from, from + 1);
                    self.dialog_cursor += 1;
                    if self.dialog_cursor >= self.dialog_scroll + list_height {
                        self.dialog_scroll = self.dialog_cursor + 1 - list_height;
                    }
                    self.active_layout = None;
                    let _ = self.persist_user_edit();
                    (false, true, true)
                } else {
                    (false, false, false)
                }
            }
            Key::ResetConfig => {
                self.dialog_mode = DialogMode::ConfirmReset;
                (false, false, true)
            }
            Key::SaveAs => {
                self.open_dialog(DialogMode::SaveAs);
                (false, false, true)
            }
            Key::LoadLayout => {
                self.open_dialog(DialogMode::LoadLayout);
                (false, false, true)
            }
            Key::SaveConfig => {
                self.save_current_explicit();
                (false, false, true)
            }
            Key::MouseDown { col, row } => {
                if col < rect.x
                    || col >= rect.x + rect.width
                    || row < rect.y
                    || row >= rect.y + rect.height
                {
                    self.close_dialog();
                    return (false, false, true);
                }
                let inner_y = row.saturating_sub(rect.y + 1);
                let inner_x = col.saturating_sub(rect.x + 1);
                if inner_y == button_y {
                    // Buttons line:
                    // " [ Save (S) ]  [ Save As (A) ]  [ Load (O) ]  [ All Short (M) ]  [ Reset (R) ]  [ Esc ]"
                    if (1..=12).contains(&inner_x) {
                        self.save_current_explicit();
                        return (false, false, true);
                    } else if (15..=29).contains(&inner_x) {
                        self.open_dialog(DialogMode::SaveAs);
                        return (false, false, true);
                    } else if (32..=43).contains(&inner_x) {
                        self.open_dialog(DialogMode::LoadLayout);
                        return (false, false, true);
                    } else if (46..=62).contains(&inner_x) {
                        self.prefs.toggle_all_short();
                        self.active_layout = None;
                        let _ = self.persist_user_edit();
                        return (false, true, true);
                    } else if (65..=77).contains(&inner_x) {
                        self.dialog_mode = DialogMode::ConfirmReset;
                        return (false, false, true);
                    } else if (80..=86).contains(&inner_x) {
                        self.close_dialog();
                        return (false, false, true);
                    }
                } else if inner_y == 1 && (24..=44).contains(&inner_x) {
                    // Header line 1: " Reorder: [/] or ←/→  │  Colors: [x] On (V)  │  Save As: a  │  Load: o"
                    self.prefs.toggle_colors();
                    theme::set_colors_enabled(self.prefs.colors);
                    let _ = self.persist_user_edit();
                    let label = if self.prefs.colors {
                        "Colors enabled"
                    } else {
                        "Colors disabled (monochrome)"
                    };
                    self.set_toast(label);
                    return (false, true, true);
                } else if usize::from(inner_y) >= Self::DIALOG_HEADER_LINES
                    && usize::from(inner_y) < Self::DIALOG_HEADER_LINES + list_height
                {
                    let idx = self.dialog_scroll + (usize::from(inner_y) - Self::DIALOG_HEADER_LINES);
                    if idx < len {
                        let already_selected = self.dialog_cursor == idx;
                        self.dialog_cursor = idx;
                        if inner_x <= 4 {
                            let before = self.prefs.columns.clone();
                            self.prefs.toggle_enabled(idx);
                            if self.prefs.columns != before {
                                self.active_layout = None;
                                let _ = self.persist_user_edit();
                            }
                            return (false, true, true);
                        } else if (5..=14).contains(&inner_x) || already_selected {
                            let before = self.prefs.columns.clone();
                            self.prefs.toggle_short(idx);
                            if self.prefs.columns != before {
                                self.active_layout = None;
                                let _ = self.persist_user_edit();
                            }
                            return (false, true, true);
                        }
                        return (false, false, true);
                    }
                }
                (false, false, false)
            }
            _ => (false, false, false),
        }
    }
}

/// What came within a wait.
#[derive(Debug, PartialEq)]
enum Input {
    Bytes(Vec<u8>),
    Refreshed,
    Quiet,
    Interrupted,
}

/// Stream update pushed from producer threads to the live TUI.
#[derive(Debug, Clone)]
pub enum LiveUpdate {
    Status(Box<Status>),
    Error(String),
    LocalTab(Option<Box<PluginTabView>>),
}

/// Delivers pushed status or local-tab updates to the live view from a producer thread. Returns `false` once closed.
pub struct LiveSink {
    made: mpsc::Sender<LiveUpdate>,
    wake: UnixStream,
}

impl LiveSink {
    pub fn send(&self, update: LiveUpdate) -> bool {
        if self.made.send(update).is_err() {
            return false;
        }
        let _ = (&self.wake).write_all(&[0]);
        true
    }

    pub fn try_clone(&self) -> Result<LiveSink, String> {
        let wake = self
            .wake
            .try_clone()
            .map_err(|e| format!("live view sink clone: {e}"))?;
        Ok(LiveSink {
            made: self.made.clone(),
            wake,
        })
    }
}

struct Updates {
    rx: mpsc::Receiver<LiveUpdate>,
    woken: UnixStream,
}

impl Updates {
    fn stream(produce: impl FnOnce(LiveSink) + Send + 'static) -> Result<Updates, String> {
        let (wake, woken) = UnixStream::pair().map_err(|e| format!("live view: {e}"))?;
        woken
            .set_nonblocking(true)
            .map_err(|e| format!("live view: {e}"))?;
        let (made, rx) = mpsc::channel();
        let blocked = Blocked::signals(&handlers().map(|(signal, _)| signal));
        let started = thread::Builder::new()
            .name("live-frames".into())
            .spawn(move || produce(LiveSink { made, wake }));
        drop(blocked);
        started.map_err(|e| format!("live view: {e}"))?;
        Ok(Updates { rx, woken })
    }

    /// Drains all queued updates, preserving the newest status/error and newest local tab separately
    /// so a fast status tick never drops a local compile-tab refresh.
    fn drain_latest(&self) -> Result<(Option<LiveUpdate>, Option<Option<PluginTabView>>), String> {
        let mut announced = [0u8; 64];
        while (&self.woken)
            .read(&mut announced)
            .is_ok_and(|read| read > 0)
        {}
        let mut newest_status = None;
        let mut newest_local_tab = None;
        loop {
            match self.rx.try_recv() {
                Ok(LiveUpdate::LocalTab(tab)) => {
                    newest_local_tab = Some(tab.map(|b| *b));
                }
                Ok(other) => newest_status = Some(other),
                Err(TryRecvError::Empty) => return Ok((newest_status, newest_local_tab)),
                Err(TryRecvError::Disconnected) => {
                    return Err("live view: its lines stopped coming".into())
                }
            }
        }
    }
}

/// Legacy page-based frame channel retained for unit tests.
#[cfg(test)]
struct Frames {
    frames: mpsc::Receiver<Page>,
    woken: UnixStream,
}

#[cfg(test)]
impl Frames {
    fn start(
        refresh: Duration,
        mut frame: impl FnMut() -> Page + Send + 'static,
    ) -> Result<Frames, String> {
        let (wake, woken) = UnixStream::pair().map_err(|e| format!("live view: {e}"))?;
        woken
            .set_nonblocking(true)
            .map_err(|e| format!("live view: {e}"))?;
        let (made, frames) = mpsc::channel();
        let blocked = Blocked::signals(&handlers().map(|(signal, _)| signal));
        let started = thread::Builder::new()
            .name("live-frames".into())
            .spawn(move || loop {
                let began = Instant::now();
                if made.send(frame()).is_err() {
                    return;
                }
                let _ = (&wake).write_all(&[0]);
                thread::sleep(refresh.saturating_sub(began.elapsed()));
            });
        drop(blocked);
        started.map_err(|e| format!("live view: {e}"))?;
        Ok(Frames { frames, woken })
    }

    fn newest(&self) -> Result<Option<Page>, String> {
        let mut announced = [0u8; 64];
        while (&self.woken)
            .read(&mut announced)
            .is_ok_and(|read| read > 0)
        {}
        let mut newest = None;
        loop {
            match self.frames.try_recv() {
                Ok(frame) => newest = Some(frame),
                Err(TryRecvError::Empty) => return Ok(newest),
                Err(TryRecvError::Disconnected) => {
                    return Err("live view: its lines stopped coming".into())
                }
            }
        }
    }
}

/// The calling thread with some signals blocked until dropped; a thread it starts meanwhile keeps them
/// blocked.
struct Blocked(libc::sigset_t);

impl Blocked {
    fn signals(signals: &[libc::c_int]) -> Blocked {
        // SAFETY: sigset_t is plain data; sigemptyset initialises it before use.
        let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut before: libc::sigset_t = unsafe { std::mem::zeroed() };
        // SAFETY: both sets are valid; pthread_sigmask writes the previous mask into `before`.
        unsafe {
            libc::sigemptyset(&mut set);
            for signal in signals {
                libc::sigaddset(&mut set, *signal);
            }
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut before);
        }
        Blocked(before)
    }
}

impl Drop for Blocked {
    fn drop(&mut self) {
        // SAFETY: puts back the mask saved when blocking.
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, std::ptr::null_mut()) };
    }
}

fn interrupted(error: std::io::Error) -> Result<Input, String> {
    match error.kind() {
        ErrorKind::Interrupted | ErrorKind::WouldBlock => Ok(Input::Interrupted),
        _ => Err(format!("terminal: {error}")),
    }
}

struct Output;

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        loop {
            // SAFETY: writes from the buffer, at most its length.
            let wrote = unsafe { libc::write(1, bytes.as_ptr().cast(), bytes.len()) };
            let error = std::io::Error::last_os_error();
            match (wrote, error.kind(), stopping()) {
                (wrote, ..) if wrote >= 0 => return Ok(wrote as usize),
                (_, ErrorKind::Interrupted, false) => {}
                (_, ErrorKind::Interrupted, true) => {
                    return Err(std::io::Error::other("the view is stopping"))
                }
                _ => return Err(error),
            }
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Screen {
    saved: libc::termios,
    handlers: Vec<(libc::c_int, libc::sigaction)>,
    terminal: ManuallyDrop<Terminal<CrosstermBackend<BufWriter<Output>>>>,
}

impl Screen {
    fn enter() -> Result<Screen, String> {
        // SAFETY: isatty only inspects the descriptors.
        if unsafe { libc::isatty(0) == 0 || libc::isatty(1) == 0 } {
            return Err("status --live needs a terminal".into());
        }
        let mut saved = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: tcgetattr fills the termios on success.
        if unsafe { libc::tcgetattr(0, saved.as_mut_ptr()) } != 0 {
            return Err(format!("terminal: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: tcgetattr succeeded above.
        let saved = unsafe { saved.assume_init() };
        let terminal = Terminal::new(CrosstermBackend::new(BufWriter::new(Output)))
            .map_err(|e| format!("terminal: {e}"))?;
        let mut screen = Screen {
            saved,
            handlers: Vec::new(),
            terminal: ManuallyDrop::new(terminal),
        };
        STOP.store(false, Ordering::Relaxed);
        for (signal, handler) in handlers() {
            // SAFETY: sigaction is plain data; the mask is initialised below and no flag is set.
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            let mut before: libc::sigaction = unsafe { std::mem::zeroed() };
            action.sa_sigaction = handler;
            // SAFETY: both handlers only store to an atomic or do nothing.
            unsafe {
                libc::sigemptyset(&mut action.sa_mask);
                libc::sigaction(signal, &action, &mut before);
            }
            screen.handlers.push((signal, before));
        }
        let mut raw = saved;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;
        // SAFETY: raw is a valid termios derived from the saved one.
        if unsafe { libc::tcsetattr(0, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(format!("terminal: {}", std::io::Error::last_os_error()));
        }
        // Enable alternate screen, hide cursor, disable autowrap, SGR mouse click + drag + hover (1000+1002+1003+1006).
        written(
            Output.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?1000h\x1b[?1002h\x1b[?1003h\x1b[?1006h"),
        )?;
        Ok(screen)
    }

    fn size(&self) -> (usize, usize) {
        let mut size = std::mem::MaybeUninit::<libc::winsize>::zeroed();
        // SAFETY: TIOCGWINSZ fills a winsize; on failure it stays zeroed.
        unsafe { libc::ioctl(1, libc::TIOCGWINSZ, size.as_mut_ptr()) };
        // SAFETY: zeroed or filled above.
        let size = unsafe { size.assume_init() };
        (
            usize::from(size.ws_row.max(2)),
            usize::from(size.ws_col.max(1)),
        )
    }

    fn read(&self, wait: Duration, woken: &UnixStream) -> Result<Input, String> {
        let mut watched = [0, woken.as_raw_fd()].map(|fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        });
        // SAFETY: two valid pollfds.
        let ready = unsafe {
            libc::poll(
                watched.as_mut_ptr(),
                watched.len() as libc::nfds_t,
                wait.as_millis().min(i32::MAX as u128) as i32,
            )
        };
        let terminal = watched[0].revents;
        let mut bytes = [0u8; 512];
        let read = match (ready, terminal & libc::POLLIN != 0, terminal != 0) {
            (0, ..) => return Ok(Input::Quiet),
            (ready, ..) if ready < 0 => return interrupted(std::io::Error::last_os_error()),
            // SAFETY: reads into the buffer, at most its length.
            (_, true, _) => unsafe { libc::read(0, bytes.as_mut_ptr().cast(), bytes.len()) },
            (_, false, true) => return Err("terminal: hung up".into()),
            (_, false, false) => return Ok(Input::Refreshed),
        };
        match read {
            0 => Err("terminal: end of input".into()),
            read if read > 0 => Ok(Input::Bytes(bytes[..read as usize].to_vec())),
            _ => interrupted(std::io::Error::last_os_error()),
        }
    }

    fn draw_live(&mut self, frame: &LiveFrame, state: &LiveState, status_bar: &Line<'static>) -> Result<(), String> {
        let (top, left) = state.window.offset();
        let tab_rows = state.tab_bar_rows();
        let drawn = self.terminal.draw(|f| {
            let area = f.area();
            let rows = usize::from(area.height);
            let cols = usize::from(area.width);
            let canvas_bg = theme::bg_canvas();
            f.render_widget(Block::default().style(Style::new().bg(canvas_bg)), area);

            let layout = LiveLayout::compute_with_tabs(frame, rows, tab_rows);
            let full_w = frame.table_width().max(cols + usize::from(left));

            let sep_line = if frame.separator.is_empty() {
                None
            } else {
                Some(
                    Line::from(Span::styled(
                        "─".repeat(full_w),
                        theme::style(theme::fg_rule(), canvas_bg),
                    ))
                    .style(Style::new().bg(canvas_bg)),
                )
            };

            let constraints = [
                Constraint::Length(u16::try_from(layout.tab_bar_rows).unwrap_or(0)),
                Constraint::Length(u16::try_from(layout.panel_rows).unwrap_or(u16::MAX)),
                Constraint::Length(u16::try_from(layout.header_rows).unwrap_or(0)),
                Constraint::Length(u16::try_from(layout.pinned_rows).unwrap_or(0)),
                Constraint::Fill(1),
                Constraint::Length(1),
            ];
            let [tab_area, panel_area, header_area, pinned_area, body_area, bar_area] =
                Layout::vertical(constraints).areas(area);

            // 0. Optional top tab bar when plugin / compile-queue tabs are present.
            if layout.tab_bar_rows > 0 {
                let (line, _) = tab_bar_spans(&state.tabs, state.active_tab_index());
                let padded = theme::pad_line(line, cols, theme::bg_tab_bar());
                f.render_widget(Paragraph::new(padded), tab_area);
            }

            // 1. GPU/device panel: NEVER scrolls horizontally!
            if layout.panel_rows > 0 {
                let panel_h = usize::from(panel_area.height).min(frame.panel.len());
                let use_styled = frame.panel_styled.len() == frame.panel.len();
                let panel_lines: Vec<Line<'static>> = if use_styled {
                    frame.panel_styled[..panel_h]
                        .iter()
                        .map(|line| {
                            let bg = line.style.bg.unwrap_or(canvas_bg);
                            theme::pad_line(line.clone(), cols, bg)
                        })
                        .collect()
                } else {
                    frame.panel[..panel_h]
                        .iter()
                        .map(|line| {
                            theme::pad_line(
                                Line::from(Span::styled(
                                    cells::printable(line),
                                    theme::style(theme::fg_text(), canvas_bg),
                                )),
                                cols,
                                canvas_bg,
                            )
                        })
                        .collect()
                };
                f.render_widget(Paragraph::new(Text::from(panel_lines)).scroll((0, 0)), panel_area);
            }

            // 2. Column titles: sleek slate-blue header bar (highlights active column while dragging).
            if layout.header_rows > 0 {
                let hdr_bg = if state.drag_col.is_some() {
                    theme::bg_table_hdr_drag()
                } else {
                    theme::bg_table_hdr()
                };
                let hdr_line = if state.drag_col.is_some() {
                    let plain = cells::printable(&frame.header);
                    let mut spans = Vec::new();
                    if let Some(drag_id) = state.drag_col {
                        if let Some(&(_, ds, de)) =
                            frame.column_spans.iter().find(|(id, _, _)| *id == drag_id)
                        {
                            let chars: Vec<char> = plain.chars().collect();
                            let mut col = 0usize;
                            let mut before = String::new();
                            let mut mid = String::new();
                            let mut after = String::new();
                            for ch in chars {
                                let cw = cells::width(&ch.to_string()).max(1);
                                if col < ds {
                                    before.push(ch);
                                } else if col < de {
                                    mid.push(ch);
                                } else {
                                    after.push(ch);
                                }
                                col += cw;
                            }
                            let base_st = theme::table_header_style(theme::bg_table_hdr());
                            let drag_st = if theme::is_mono() {
                                Style::new().reversed().add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
                            } else {
                                theme::bold(theme::fg_bright(), theme::bg_tab_active())
                            };
                            if !before.is_empty() {
                                spans.push(Span::styled(before, base_st));
                            }
                            if !mid.is_empty() {
                                spans.push(Span::styled(mid, drag_st));
                            }
                            if !after.is_empty() {
                                spans.push(Span::styled(after, base_st));
                            }
                        }
                    }
                    if spans.is_empty() {
                        spans.push(Span::styled(plain, theme::table_header_style(hdr_bg)));
                    }
                    theme::pad_line(
                        Line::from(spans).style(theme::table_header_style(theme::bg_table_hdr())),
                        full_w,
                        theme::bg_table_hdr(),
                    )
                } else if let Some(styled) = &frame.header_styled {
                    let bg = styled.style.bg.unwrap_or(hdr_bg);
                    theme::pad_line(styled.clone(), full_w, bg)
                } else {
                    let st = theme::table_header_style(hdr_bg);
                    theme::pad_line(
                        Line::from(Span::styled(cells::printable(&frame.header), st)).style(st),
                        full_w,
                        hdr_bg,
                    )
                };
                f.render_widget(Paragraph::new(hdr_line).scroll((0, left)), header_area);
            }

            // 3 & 4. Running rows + separator + viewport-sliced body rows.
            let body_h = usize::from(body_area.height);
            let top_idx = usize::from(top);
            let use_run_styled = frame.running_styled.len() == frame.running_rows.len();
            let use_body_styled = frame.body_styled.len() == frame.body_rows.len();

            let build_run_line = |idx: usize| -> Line<'static> {
                if use_run_styled {
                    let line = &frame.running_styled[idx];
                    let bg = line.style.bg.unwrap_or_else(|| theme::bg_running(idx));
                    theme::pad_line(line.clone(), full_w, bg)
                } else {
                    let bg = theme::bg_running(idx);
                    theme::pad_line(
                        Line::from(Span::styled(
                            cells::printable(&frame.running_rows[idx]),
                            theme::style(theme::fg_bright(), bg),
                        )),
                        full_w,
                        bg,
                    )
                }
            };
            let build_body_line = |idx: usize| -> Line<'static> {
                if use_body_styled {
                    let line = &frame.body_styled[idx];
                    let bg = line.style.bg.unwrap_or_else(|| theme::bg_row(idx));
                    theme::pad_line(line.clone(), full_w, bg)
                } else {
                    let bg = theme::bg_row(idx);
                    theme::pad_line(
                        Line::from(Span::styled(
                            cells::printable(&frame.body_rows[idx]),
                            theme::style(theme::fg_text(), bg),
                        )),
                        full_w,
                        bg,
                    )
                }
            };

            if layout.pin_running {
                let mut pinned: Vec<Line<'static>> = (0..frame.running_rows.len())
                    .map(build_run_line)
                    .collect();
                if let Some(sep) = sep_line {
                    pinned.push(sep);
                }
                f.render_widget(Paragraph::new(Text::from(pinned)).scroll((0, left)), pinned_area);
                let end = top_idx.saturating_add(body_h).min(frame.body_rows.len());
                let visible: Vec<Line<'static>> = if top_idx < end {
                    (top_idx..end).map(build_body_line).collect()
                } else {
                    Vec::new()
                };
                f.render_widget(Paragraph::new(Text::from(visible)).scroll((0, left)), body_area);
            } else {
                let run_len = frame.running_rows.len();
                let has_sep = sep_line.is_some();
                let sep_len = usize::from(has_sep);
                let total = run_len + sep_len + frame.body_rows.len();
                let end = top_idx.saturating_add(body_h).min(total);
                let mut visible: Vec<Line<'static>> = Vec::with_capacity(end.saturating_sub(top_idx));
                for idx in top_idx..end {
                    if idx < run_len {
                        visible.push(build_run_line(idx));
                    } else if has_sep && idx == run_len {
                        if let Some(sep) = &sep_line {
                            visible.push(sep.clone());
                        }
                    } else {
                        visible.push(build_body_line(idx - run_len - sep_len));
                    }
                }
                f.render_widget(Paragraph::new(Text::from(visible)).scroll((0, left)), body_area);
            }

            // 5. Status bar
            let bar_bg = status_bar.style.bg.unwrap_or_else(theme::bg_status_bar);
            let padded_bar = theme::pad_line(status_bar.clone(), cols, bar_bg);
            f.render_widget(Paragraph::new(padded_bar), bar_area);

            // 6. Optional Column Configuration / Load Layout modal dialog
            if state.dialog_open() {
                let rect = LiveState::dialog_rect(rows, cols);
                let pop_bg = theme::bg_popup();
                let sel_bg = theme::bg_select();
                f.render_widget(Clear, rect);
                let title = match state.dialog_mode {
                    DialogMode::LoadLayout => " Load Layout (saved + session unnamed saves) ",
                    DialogMode::SaveAs => " Save Layout By Name ",
                    _ => " Layout & Column Configuration ",
                };
                let block = Block::default()
                    .borders(Borders::ALL)
                    .border_style(theme::style(theme::fg_blue(), pop_bg))
                    .title(Span::styled(title, theme::bold(theme::fg_cyan(), pop_bg)))
                    .style(theme::bg_fill(pop_bg));
                let inner = block.inner(rect);
                f.render_widget(block, rect);

                let inner_w = usize::from(inner.width);
                let list_h = LiveState::dialog_list_height(rect);
                let mut lines: Vec<Line<'static>> = Vec::with_capacity(list_h + 5);
                let rule_line = Line::from(Span::styled(
                    "─".repeat(inner_w),
                    theme::style(theme::fg_rule(), pop_bg),
                ))
                .style(theme::bg_fill(pop_bg));
                let btn_st = if theme::is_mono() {
                    Style::new().reversed()
                } else {
                    theme::bold(theme::fg_bright(), theme::bg_table_hdr())
                };

                if state.dialog_mode == DialogMode::LoadLayout {
                    lines.push(Line::styled(
                        " Up/Down select  │  Enter or double-click load  │  Del/Backspace delete [saved]",
                        theme::muted(pop_bg),
                    ));
                    lines.push(Line::styled(
                        " [session] entries auto-save each time you close the Columns menu after edits",
                        theme::dim(pop_bg),
                    ));
                    lines.push(rule_line.clone());
                    let choices = state.layout_choices();
                    let end = (state.load_scroll + list_h).min(choices.len());
                    for idx in state.load_scroll..end {
                        let bg = if idx == state.load_cursor { sel_bg } else { pop_bg };
                        let st = if idx == state.load_cursor {
                            if theme::is_mono() {
                                Style::new().reversed().add_modifier(Modifier::BOLD)
                            } else {
                                theme::bold(theme::fg_bright(), bg)
                            }
                        } else {
                            theme::style(theme::fg_text(), bg)
                        };
                        lines.push(theme::pad_line(
                            Line::from(Span::styled(choices[idx].display_row(), st)).style(st),
                            inner_w,
                            bg,
                        ));
                    }
                    while lines.len() < LiveState::DIALOG_HEADER_LINES + list_h {
                        lines.push(Line::default().style(theme::bg_fill(pop_bg)));
                    }
                    lines.push(rule_line);
                    lines.push(Line::from(vec![
                        Span::styled(" ", theme::bg_fill(pop_bg)),
                        Span::styled("[ Load (Enter) ]", btn_st),
                        Span::styled("  ", theme::bg_fill(pop_bg)),
                        Span::styled("[ Delete Saved (Del) ]", btn_st),
                        Span::styled("  ", theme::bg_fill(pop_bg)),
                        Span::styled("[ Back (Esc) ]", btn_st),
                    ]));
                } else {
                    lines.push(Line::styled(
                        " Show/Hide: click [x] or Space  │  Short/Full: click [full]/[short] or t / Enter",
                        theme::muted(pop_bg),
                    ));
                    let (clr_box, clr_txt, clr_st) = if state.prefs.colors {
                        ("[x]", "On ", theme::bold(theme::fg_green(), pop_bg))
                    } else {
                        ("[ ]", "Off", theme::muted(pop_bg))
                    };
                    lines.push(
                        Line::from(vec![
                            Span::styled(" Reorder: [/] or ←/→  │  ", theme::dim(pop_bg)),
                            Span::styled("Colors: ", theme::muted(pop_bg)),
                            Span::styled(format!("{clr_box} {clr_txt} (V)"), clr_st),
                            Span::styled("  │  Save As: a  │  Load: o", theme::dim(pop_bg)),
                        ])
                        .style(theme::bg_fill(pop_bg)),
                    );
                    lines.push(rule_line.clone());
                    let end = (state.dialog_scroll + list_h).min(state.prefs.columns.len());
                    for idx in state.dialog_scroll..end {
                        let col = &state.prefs.columns[idx];
                        let selected = idx == state.dialog_cursor;
                        let bg = if selected { sel_bg } else { pop_bg };
                        let row_base = if selected && theme::is_mono() {
                            Style::new().reversed()
                        } else {
                            theme::bg_fill(bg)
                        };
                        let check_sp = if col.enabled {
                            Span::styled(
                                "[x]",
                                if theme::is_mono() {
                                    row_base.add_modifier(Modifier::BOLD)
                                } else {
                                    theme::bold(theme::fg_green(), bg)
                                },
                            )
                        } else {
                            Span::styled("[ ]", if selected && theme::is_mono() { row_base } else { theme::dim(bg) })
                        };
                        let mode_sp = if col.short {
                            Span::styled(
                                "[short]",
                                if theme::is_mono() {
                                    row_base
                                } else {
                                    theme::style(theme::fg_cyan(), bg)
                                },
                            )
                        } else {
                            Span::styled(
                                "[full] ",
                                if selected && theme::is_mono() {
                                    row_base
                                } else {
                                    theme::muted(bg)
                                },
                            )
                        };
                        let name_st = if selected {
                            if theme::is_mono() {
                                row_base.add_modifier(Modifier::BOLD)
                            } else {
                                theme::bold(theme::fg_bright(), bg)
                            }
                        } else if col.enabled {
                            theme::style(theme::fg_text(), bg)
                        } else {
                            theme::dim(bg)
                        };
                        let row_line = Line::from(vec![
                            Span::styled(" ", row_base),
                            check_sp,
                            Span::styled("  ", row_base),
                            mode_sp,
                            Span::styled(
                                format!("  {:<18}  ", col.id.display_label()),
                                name_st,
                            ),
                            Span::styled(
                                format!("(short: {})", col.id.short_title()),
                                if selected && theme::is_mono() {
                                    row_base
                                } else {
                                    theme::muted(bg)
                                },
                            ),
                        ])
                        .style(row_base);
                        lines.push(theme::pad_line(row_line, inner_w, bg));
                    }
                    while lines.len() < LiveState::DIALOG_HEADER_LINES + list_h {
                        lines.push(Line::default().style(theme::bg_fill(pop_bg)));
                    }
                    lines.push(rule_line);
                    match state.dialog_mode {
                        DialogMode::ConfirmReset => {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    " Reset ALL column settings?  ",
                                    theme::bold(theme::fg_amber(), pop_bg),
                                ),
                                Span::styled(
                                    "[ Confirm Reset (Y) ]",
                                    if theme::is_mono() {
                                        Style::new().reversed().add_modifier(Modifier::BOLD)
                                    } else {
                                        theme::bold(theme::fg_bright(), theme::bg_err_badge())
                                    },
                                ),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Cancel (N) ]", btn_st),
                            ]));
                        }
                        DialogMode::SaveAs => {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    " Save layout as: ",
                                    theme::style(theme::fg_text(), pop_bg),
                                ),
                                Span::styled(
                                    format!("{}_", state.save_as_input),
                                    if theme::is_mono() {
                                        Style::new().reversed()
                                    } else {
                                        theme::bold(theme::fg_bright(), sel_bg)
                                    },
                                ),
                                Span::styled(
                                    "   (Enter save, Esc cancel)",
                                    theme::muted(pop_bg),
                                ),
                            ]));
                        }
                        _ => {
                            let all_lbl = if state.prefs.all_short() {
                                "[ All Full (M)  ]"
                            } else {
                                "[ All Short (M) ]"
                            };
                            let primary_btn = if theme::is_mono() {
                                Style::new().reversed().add_modifier(Modifier::BOLD)
                            } else {
                                theme::bold(theme::fg_bright(), theme::bg_tab_active())
                            };
                            let warn_btn = if theme::is_mono() {
                                Style::new().reversed()
                            } else {
                                theme::bold(theme::fg_amber(), theme::bg_table_hdr())
                            };
                            lines.push(Line::from(vec![
                                Span::styled(" ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Save (S) ]", primary_btn),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Save As (A) ]", btn_st),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Load (O) ]", btn_st),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled(all_lbl, btn_st),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Reset (R) ]", warn_btn),
                                Span::styled("  ", theme::bg_fill(pop_bg)),
                                Span::styled("[ Esc ]", btn_st),
                            ]));
                        }
                    }
                }
                f.render_widget(Paragraph::new(Text::from(lines)), inner);
            } else if state.drag_col.is_none() {
                // 7. Hover tooltip box directly below the mouse pointer.
                if let Some((mx, my, tip)) = &state.active_tooltip {
                    if let Some((rect, wrapped)) =
                        prepare_tooltip_box(tip, *mx, *my, rows, cols)
                    {
                        let pop_bg = theme::bg_popup();
                        f.render_widget(Clear, rect);
                        let mut block = Block::default()
                            .borders(Borders::ALL)
                            .border_style(theme::style(theme::fg_blue(), pop_bg))
                            .style(Style::new().bg(pop_bg));
                        if let Some(title) = &tip.title {
                            block = block.title(Span::styled(
                                format!(" {title} "),
                                theme::bold(theme::fg_cyan(), pop_bg),
                            ));
                        }
                        let inner = block.inner(rect);
                        f.render_widget(block, rect);
                        let inner_w = usize::from(inner.width);
                        let body = Text::from_iter(wrapped.into_iter().map(|l| {
                            theme::pad_line(
                                theme::styled_tooltip_line(&cells::printable(&l)),
                                inner_w,
                                pop_bg,
                            )
                        }));
                        f.render_widget(Paragraph::new(body), inner);
                    }
                }
            }
        });
        written(drawn.map(|_| ()))
    }
}

fn stopping() -> bool {
    STOP.load(Ordering::Relaxed)
}

fn written(write: std::io::Result<()>) -> Result<(), String> {
    match (write, stopping()) {
        (Ok(()), _) | (Err(_), true) => Ok(()),
        (Err(error), false) => Err(format!("terminal: {error}")),
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        // SAFETY: restores the attributes saved at entry and discards unread input.
        unsafe {
            libc::tcsetattr(0, libc::TCSANOW, &self.saved);
            libc::tcflush(0, libc::TCIFLUSH);
        }
        for (signal, before) in &self.handlers {
            // SAFETY: puts back the whole action the view replaced.
            unsafe { libc::sigaction(*signal, before, std::ptr::null_mut()) };
        }
        let terminal = std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
            .open("/proc/self/fd/1");
        let _ = terminal.and_then(|mut terminal| {
            terminal.write(b"\x1b[?1006l\x1b[?1003l\x1b[?1002l\x1b[?1000l\x1b[?7h\x1b[?25h\x1b[?1049l")
        });
    }
}

extern "C" fn resized(_: libc::c_int) {}

extern "C" fn stopped(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Streams `LiveUpdate`s pushed into `LiveSink` until the viewer quits.
pub fn stream(
    wake_poll: Duration,
    show_command: bool,
    produce: impl FnOnce(LiveSink) + Send + 'static,
) -> Result<(), String> {
    let updates = Updates::stream(produce)?;
    drive(wake_poll, show_command, updates)
}

/// Wraps one string to fit within `max_width` display columns, preferring breaks at whitespace or `/` / `-` / `_`.
fn wrap_text_line(line: &str, max_width: usize) -> Vec<String> {
    let clean = cells::printable(line);
    if max_width == 0 || cells::width(&clean) <= max_width {
        return vec![clean];
    }
    let mut out = Vec::new();
    let mut current = String::new();
    let mut cur_w = 0usize;
    let mut last_break: Option<usize> = None;
    for ch in clean.chars() {
        if ch == ' ' && current.is_empty() && !out.is_empty() {
            continue;
        }
        let cw = cells::width(&ch.to_string()).max(1);
        if cur_w + cw > max_width && !current.is_empty() {
            if let Some(brk) = last_break {
                let tail = current.split_off(brk);
                out.push(current.trim_end().to_string());
                current = tail.trim_start().to_string();
                cur_w = cells::width(&current);
                last_break = None;
                // Re-scan break in tail if any.
                for (bi, bc) in current.char_indices() {
                    if matches!(bc, ' ' | '/' | '-' | '_') {
                        last_break = Some(bi + bc.len_utf8());
                    }
                }
            } else {
                out.push(std::mem::take(&mut current));
                cur_w = 0;
                last_break = None;
            }
        }
        current.push(ch);
        cur_w += cw;
        if matches!(ch, ' ' | '/' | '-' | '_') {
            last_break = Some(current.len());
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Computes the tooltip box `Rect` directly below `(mouse_col, mouse_row)` and its display lines.
/// Only wraps lines when `tooltip.wrap == true` and they would otherwise overflow the screen width.
pub fn prepare_tooltip_box(
    tooltip: &Tooltip,
    mouse_col: u16,
    mouse_row: u16,
    screen_rows: usize,
    screen_cols: usize,
) -> Option<(Rect, Vec<String>)> {
    let inner_max = screen_cols.saturating_sub(2);
    if inner_max < 4 || screen_rows < 4 {
        return None;
    }
    let lines: Vec<String> = if tooltip.wrap {
        tooltip
            .lines
            .iter()
            .flat_map(|l| wrap_text_line(l, inner_max))
            .collect()
    } else {
        tooltip.lines.iter().map(|l| cells::printable(l)).collect()
    };
    if lines.is_empty() {
        return None;
    }
    let title_w = tooltip
        .title
        .as_deref()
        .map(|t| cells::width(t) + 2)
        .unwrap_or(0);
    let content_w = lines
        .iter()
        .map(|l| cells::width(l))
        .max()
        .unwrap_or(0)
        .max(title_w);
    let box_w = (content_w + 2).min(screen_cols).max(4);
    let usable_h = screen_rows.saturating_sub(1); // keep bottom status bar visible
    let box_h = (lines.len() + 2).min(usable_h).max(3);

    let x = usize::from(mouse_col).min(screen_cols.saturating_sub(box_w));
    let below_y = usize::from(mouse_row) + 1;
    let y = if below_y + box_h <= usable_h {
        below_y
    } else if usize::from(mouse_row) >= box_h {
        usize::from(mouse_row) - box_h
    } else {
        usable_h.saturating_sub(box_h)
    };
    Some((
        Rect::new(x as u16, y as u16, box_w as u16, box_h as u16),
        lines,
    ))
}

/// Resolves the hovered table cell (header, pinned running row, or scrolled body row) to a `Tooltip`.
pub fn resolve_hover_tooltip(
    status: &Status,
    show_command: bool,
    prefs: &LivePrefs,
    frame: &LiveFrame,
    window: Window,
    rows: usize,
    col: u16,
    row: u16,
) -> Option<Tooltip> {
    resolve_hover_tooltip_with_tabs(status, show_command, prefs, frame, window, rows, 0, col, row)
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_hover_tooltip_with_tabs(
    status: &Status,
    show_command: bool,
    prefs: &LivePrefs,
    frame: &LiveFrame,
    window: Window,
    rows: usize,
    tab_bar_rows: usize,
    col: u16,
    row: u16,
) -> Option<Tooltip> {
    let layout = LiveLayout::compute_with_tabs(frame, rows, tab_bar_rows);
    let y = usize::from(row);
    let usable_end = rows.saturating_sub(1);
    if y >= usable_end || y < tab_bar_rows {
        return None;
    }
    let panel_end = tab_bar_rows + layout.panel_rows;
    if y < panel_end {
        return frame
            .panel_tooltips
            .get(y - tab_bar_rows)
            .and_then(Clone::clone);
    }
    let x = usize::from(col) + window.left;
    let col_id = frame.strict_column_at(x)?;
    if layout.header_rows > 0 && y == layout.header_y {
        let col_pref = prefs.columns.iter().find(|c| c.id == col_id)?;
        return status_view::header_tooltip(col_pref);
    }
    let table_start = layout.header_y + layout.header_rows;
    if y < table_start {
        return None;
    }
    let row_key = if layout.pin_running {
        let run_end = table_start + frame.running_rows.len();
        if y < run_end {
            frame.running_keys.get(y - table_start)?
        } else {
            let body_start = table_start + layout.pinned_rows;
            if y < body_start {
                return None; // dashed separator
            }
            frame.body_keys.get(window.top + (y - body_start))?
        }
    } else {
        let combined_idx = window.top + (y - table_start);
        let run_len = frame.running_rows.len();
        let sep_len = usize::from(!frame.separator.is_empty());
        if combined_idx < run_len {
            frame.running_keys.get(combined_idx)?
        } else if sep_len > 0 && combined_idx == run_len {
            return None; // dashed separator
        } else {
            frame.body_keys.get(combined_idx - run_len - sep_len)?
        }
    };
    status_view::cell_tooltip(status, show_command, prefs, row_key, col_id)
}

fn collect_tabs(
    update: Option<&LiveUpdate>,
    local_tab: Option<&PluginTabView>,
) -> Vec<TabEntry> {
    let mut tabs = vec![TabEntry::gpu(), TabEntry::gpus(), TabEntry::disks()];
    let mut has_compile = false;
    if let Some(LiveUpdate::Status(s)) = update {
        for t in &s.plugin_tabs {
            if t.tab_id == COMPILE_TAB_ID {
                has_compile = true;
            }
            if !tabs.iter().any(|e| e.id == t.tab_id) {
                tabs.push(TabEntry {
                    id: t.tab_id.clone(),
                    title: t.title.clone(),
                });
            }
        }
    }
    if !has_compile {
        if let Some(t) = local_tab {
            if !tabs.iter().any(|e| e.id == t.tab_id) {
                tabs.push(TabEntry {
                    id: t.tab_id.clone(),
                    title: t.title.clone(),
                });
            }
        }
    }
    tabs
}

fn rentals_snapshot_from_update(update: Option<&LiveUpdate>) -> RentalsSnapshot {
    let Some(LiveUpdate::Status(s)) = update else {
        return RentalsSnapshot::default();
    };
    if let Some(snap) = &s.rentals {
        return snap.clone();
    }
    let alias = s.local_machine_alias.as_deref().unwrap_or("local");
    let local = rentals_view::local_gpu_from_status(s, alias);
    RentalsSnapshot {
        generated_at: crate::protocol::now_unix(),
        local_gpus: vec![local],
        active_rentals: Vec::new(),
        past_rentals: Vec::new(),
        summary: RentalsSummary {
            active_local_gpus: 1,
            active_total_gpus: 1,
            ..Default::default()
        },
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ActiveNativeView {
    Rentals(RentalsSnapshot, RentalsFrame),
    Disks(DisksSnapshot, DisksFrame),
}

fn disks_snapshot_from_update(update: Option<&LiveUpdate>) -> DisksSnapshot {
    let Some(LiveUpdate::Status(s)) = update else {
        return DisksSnapshot::default();
    };
    s.disks.clone().unwrap_or_else(|| DisksSnapshot {
        generated_at: crate::protocol::now_unix(),
        ..Default::default()
    })
}

fn active_plugin_tab<'a>(
    active_tab: &str,
    update: Option<&'a LiveUpdate>,
    local_tab: Option<&'a PluginTabView>,
) -> Option<&'a PluginTabView> {
    if active_tab == GPU_TAB_ID || active_tab == GPUS_TAB_ID || active_tab == DISKS_TAB_ID {
        return None;
    }
    if let Some(LiveUpdate::Status(s)) = update {
        if let Some(tab) = s.plugin_tabs.iter().find(|t| t.tab_id == active_tab) {
            return Some(tab);
        }
    }
    local_tab.filter(|tab| tab.tab_id == active_tab)
}

fn render_active_view(
    active_tab: &str,
    update: Option<&LiveUpdate>,
    local_tab: Option<&PluginTabView>,
    show_command: bool,
    prefs: &LivePrefs,
) -> (LiveFrame, Option<ActiveNativeView>) {
    theme::set_colors_enabled(prefs.colors);
    if active_tab == GPUS_TAB_ID {
        let snap = rentals_snapshot_from_update(update);
        let rframe = rentals_view::render_live_frame(&snap);
        let live = rframe.live.clone();
        return (live, Some(ActiveNativeView::Rentals(snap, rframe)));
    }
    if active_tab == DISKS_TAB_ID {
        let snap = disks_snapshot_from_update(update);
        let dframe = disks_view::render_live_frame(&snap);
        let live = dframe.live.clone();
        return (live, Some(ActiveNativeView::Disks(snap, dframe)));
    }
    if let Some(tab) = active_plugin_tab(active_tab, update, local_tab) {
        return (status_view::plugin_tab_frame(tab), None);
    }
    let frame = match update {
        Some(LiveUpdate::Status(s)) => status_view::live_frame(s, show_command, prefs),
        Some(LiveUpdate::Error(msg)) => LiveFrame {
            panel: vec![msg.clone()],
            ..LiveFrame::default()
        },
        Some(LiveUpdate::LocalTab(_)) | None => LiveFrame::default(),
    };
    (frame, None)
}

fn drive(refresh: Duration, show_command: bool, updates: Updates) -> Result<(), String> {
    let mut screen = Screen::enter()?;
    let config_path = LivePrefs::default_path();
    let mut state = match config_path.as_deref() {
        Some(path) => match LivePrefs::load_with_meta(path) {
            Ok(loaded) => LiveState::new_with_loaded(loaded, config_path),
            Err(err) => {
                let warning = path
                    .exists()
                    .then(|| format!("Could not read {}: {err}", path.display()));
                let mut st = LiveState::new_with_path(LivePrefs::default(), config_path);
                if let Some(msg) = warning {
                    st.set_toast(msg);
                }
                st
            }
        },
        None => LiveState::new_with_path(LivePrefs::default(), None),
    };
    theme::set_colors_enabled(state.prefs.colors);
    let result = drive_loop(&mut screen, &mut state, refresh, show_command, &updates);
    state.persist_current_columns_if_changed();
    result
}

fn drive_loop(
    screen: &mut Screen,
    state: &mut LiveState,
    refresh: Duration,
    show_command: bool,
    updates: &Updates,
) -> Result<(), String> {
    state.sync_tabs(collect_tabs(None, None));
    let mut last_update: Option<LiveUpdate> = None;
    let mut local_tab: Option<PluginTabView> = None;
    let mut frame = LiveFrame::default();
    let mut active_native: Option<ActiveNativeView> = None;
    let mut esc_buf = EscapeBuffer::default();
    let mut last_size = (0, 0);
    let mut dirty = true;
    while !STOP.load(Ordering::Relaxed) {
        let (rows, columns) = screen.size();
        if (rows, columns) != last_size {
            last_size = (rows, columns);
            dirty = true;
        }
        let tab_rows = state.tab_bar_rows();
        let layout = LiveLayout::compute_with_tabs(&frame, rows, tab_rows);
        let bounded = state.window.within_bounds(
            layout.scroll_total,
            frame.table_width(),
            layout.scroll_height,
            columns,
        );
        if bounded != state.window {
            state.window = bounded;
            dirty = true;
        }
        let next_tooltip = if !state.dialog_open() && state.drag_col.is_none() {
            if state.is_gpu_tab() {
                state.hover.and_then(|(mx, my)| {
                    let status = match last_update.as_ref() {
                        Some(LiveUpdate::Status(s)) => s.as_ref(),
                        _ => return None,
                    };
                    resolve_hover_tooltip_with_tabs(
                        status,
                        show_command,
                        &state.prefs,
                        &frame,
                        state.window,
                        rows,
                        tab_rows,
                        mx,
                        my,
                    )
                    .map(|tip| (mx, my, tip))
                })
            } else if state.active_tab == GPUS_TAB_ID {
                state.hover.and_then(|(mx, my)| {
                    let Some(ActiveNativeView::Rentals(snap, rframe)) = active_native.as_ref()
                    else {
                        return None;
                    };
                    rentals_view::hover_tooltip(
                        rframe,
                        snap,
                        state.window,
                        rows,
                        tab_rows,
                        mx,
                        my,
                    )
                    .map(|tip| (mx, my, tip))
                })
            } else if state.active_tab == DISKS_TAB_ID {
                state.hover.and_then(|(mx, my)| {
                    let Some(ActiveNativeView::Disks(snap, dframe)) = active_native.as_ref() else {
                        return None;
                    };
                    disks_view::hover_tooltip(
                        dframe,
                        snap,
                        state.window,
                        rows,
                        tab_rows,
                        mx,
                        my,
                    )
                    .map(|tip| (mx, my, tip))
                })
            } else {
                state.hover.and_then(|(mx, my)| {
                    let tab = active_plugin_tab(
                        &state.active_tab,
                        last_update.as_ref(),
                        local_tab.as_ref(),
                    )?;
                    status_view::plugin_tab_hover_tooltip(
                        tab,
                        &frame,
                        state.window,
                        rows,
                        tab_rows,
                        mx,
                        my,
                    )
                    .map(|tip| (mx, my, tip))
                })
            }
        } else {
            None
        };
        if next_tooltip != state.active_tooltip {
            state.active_tooltip = next_tooltip;
            dirty = true;
        }
        if dirty {
            theme::set_colors_enabled(state.prefs.colors);
            let status_bar: Line<'static> = if let Some(msg) = state.active_toast() {
                let clean = cells::printable(msg);
                theme::warn_banner("INFO", &clean)
            } else if theme::is_mono() {
                let tabs_hint = if state.tabs.len() > 1 {
                    "  Tab/1-9 tabs"
                } else {
                    ""
                };
                let row_lo = if layout.scroll_total == 0 {
                    0
                } else {
                    state.window.top + 1
                };
                let row_hi = (state.window.top + layout.scroll_height).min(layout.scroll_total);
                let text = if state.is_gpu_tab() {
                    let drag_hint = match state.drag_col {
                        Some(c) => format!("  [dragging {}]", c.display_label()),
                        None => String::new(),
                    };
                    let short_hint = if state.prefs.all_short() {
                        "full"
                    } else {
                        "short"
                    };
                    format!(
                        " q quit{tabs_hint}  c cols  o load  m {short_hint}  s save  drag hdr  │  rows {row_lo}-{row_hi}/{}  col {}{drag_hint}",
                        layout.scroll_total,
                        state.window.left + 1,
                    )
                } else {
                    format!(
                        " q quit{tabs_hint}  arrows/wheel scroll  │  rows {row_lo}-{row_hi}/{}  col {}",
                        layout.scroll_total,
                        state.window.left + 1,
                    )
                };
                Line::from(Span::styled(text, Style::new().reversed())).style(Style::new().reversed())
            } else {
                let bg = theme::bg_status_bar();
                let key_st = theme::bold(theme::fg_cyan(), bg);
                let lbl_st = theme::style(theme::fg_muted(), bg);
                let sep_st = theme::style(theme::fg_rule(), bg);
                let val_st = theme::style(theme::fg_text(), bg);
                let row_lo = if layout.scroll_total == 0 {
                    0
                } else {
                    state.window.top + 1
                };
                let row_hi = (state.window.top + layout.scroll_height).min(layout.scroll_total);
                let mut spans = vec![
                    Span::styled(" ", Style::new().bg(bg)),
                    Span::styled("q", key_st),
                    Span::styled(" quit", lbl_st),
                ];
                if state.tabs.len() > 1 {
                    spans.push(Span::styled("  ", Style::new().bg(bg)));
                    spans.push(Span::styled("Tab/1-9", key_st));
                    spans.push(Span::styled(" tabs", lbl_st));
                }
                if state.is_gpu_tab() {
                    let short_hint = if state.prefs.all_short() {
                        "full"
                    } else {
                        "short"
                    };
                    spans.extend([
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("c", key_st),
                        Span::styled(" cols", lbl_st),
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("o", key_st),
                        Span::styled(" load", lbl_st),
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("m", key_st),
                        Span::styled(format!(" {short_hint}"), lbl_st),
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("s", key_st),
                        Span::styled(" save", lbl_st),
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("drag hdr", key_st),
                        Span::styled(" │ ", sep_st),
                        Span::styled(
                            format!("rows {row_lo}-{row_hi}/{}", layout.scroll_total),
                            val_st,
                        ),
                        Span::styled(format!("  col {}", state.window.left + 1), lbl_st),
                    ]);
                    if let Some(c) = state.drag_col {
                        spans.push(Span::styled(
                            format!("  [dragging {}]", c.display_label()),
                            theme::bold(theme::fg_amber(), bg),
                        ));
                    }
                } else {
                    spans.extend([
                        Span::styled("  ", Style::new().bg(bg)),
                        Span::styled("arrows/wheel", key_st),
                        Span::styled(" scroll", lbl_st),
                        Span::styled(" │ ", sep_st),
                        Span::styled(
                            format!("rows {row_lo}-{row_hi}/{}", layout.scroll_total),
                            val_st,
                        ),
                        Span::styled(format!("  col {}", state.window.left + 1), lbl_st),
                    ]);
                }
                Line::from(spans).style(Style::new().bg(bg))
            };
            screen.draw_live(&frame, state, &status_bar)?;
            dirty = false;
        }
        let wait = esc_buf.poll_wait(refresh, Instant::now());
        let mut pressed = match screen.read(wait, &updates.woken)? {
            Input::Bytes(bytes) => {
                let now = Instant::now();
                if state.is_text_input() {
                    let filtered = esc_buf.push_text_bytes(&bytes, now);
                    if !filtered.is_empty() {
                        let (prefs_changed, text_dirty) = state.handle_save_as_bytes(&filtered);
                        if prefs_changed {
                            let (next_frame, next_native) = render_active_view(
                                &state.active_tab,
                                last_update.as_ref(),
                                local_tab.as_ref(),
                                show_command,
                                &state.prefs,
                            );
                            frame = next_frame;
                            active_native = next_native;
                            dirty = true;
                        } else if text_dirty {
                            dirty = true;
                        }
                    }
                    Vec::new()
                } else {
                    esc_buf.push_keys(&bytes, now)
                }
            }
            Input::Refreshed => {
                let (next_status, next_local_tab) = updates.drain_latest()?;
                let mut status_updated = false;
                let mut local_tab_updated = false;
                if let Some(next) = next_status {
                    last_update = Some(next);
                    status_updated = true;
                }
                if let Some(tab) = next_local_tab {
                    if local_tab != tab {
                        local_tab = tab;
                        local_tab_updated = true;
                    }
                }
                if status_updated || local_tab_updated {
                    let tab_changed =
                        state.sync_tabs(collect_tabs(last_update.as_ref(), local_tab.as_ref()));
                    if tab_changed {
                        dirty = true;
                    }
                    if status_updated || tab_changed || !state.is_gpu_tab() {
                        let (next_frame, next_native) = render_active_view(
                            &state.active_tab,
                            last_update.as_ref(),
                            local_tab.as_ref(),
                            show_command,
                            &state.prefs,
                        );
                        if next_frame != frame || next_native != active_native {
                            frame = next_frame;
                            active_native = next_native;
                            dirty = true;
                        }
                    }
                }
                Vec::new()
            }
            Input::Quiet => {
                if state
                    .toast
                    .as_ref()
                    .is_some_and(|(_, until)| Instant::now() >= *until)
                {
                    state.toast = None;
                    dirty = true;
                }
                Vec::new()
            }
            Input::Interrupted => {
                dirty = true;
                Vec::new()
            }
        };
        pressed.extend(esc_buf.flush_expired(Instant::now()));
        for key in pressed {
            let (quit, rerender, key_dirty) = state.handle_key(key, &frame, rows, columns);
            if quit {
                return Ok(());
            }
            if rerender {
                let (next_frame, next_native) = render_active_view(
                    &state.active_tab,
                    last_update.as_ref(),
                    local_tab.as_ref(),
                    show_command,
                    &state.prefs,
                );
                frame = next_frame;
                active_native = next_native;
                dirty = true;
            } else if key_dirty {
                dirty = true;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_read_from_their_escape_sequences() {
        let none: &[u8] = b"";
        assert_eq!(
            keys(b"\x1b[A\x1b[B\x1b[C\x1b[D"),
            (vec![Key::Up, Key::Down, Key::Right, Key::Left], none)
        );
        assert_eq!(
            keys(b"\x1b[5~\x1b[6~\x1b[H\x1b[4~\x1bOA\x1bOF"),
            (
                vec![
                    Key::PageUp,
                    Key::PageDown,
                    Key::Home,
                    Key::End,
                    Key::Up,
                    Key::End
                ],
                none
            )
        );
        assert_eq!(keys(b"x\x1b[Wq"), (vec![Key::Quit], none));
        assert_eq!(keys(b"\x1b[Z"), (vec![Key::TabPrev], none));
        assert_eq!(keys(b"\x03\x1bx"), (vec![Key::Quit, Key::Quit], none));
    }

    #[test]
    fn modified_arrows_and_pager_keys_map_to_home_page_end() {
        let none: &[u8] = b"";
        assert_eq!(
            keys(b"\x1b[1;5D\x1b[1;5A\x1b[1;5B\x1b[1;5C"),
            (vec![Key::Home, Key::PageUp, Key::PageDown, Key::End], none)
        );
        assert_eq!(
            keys(b"\x1b[1;3D\x1b[1;3A\x1b[1;2B\x1b[1;2:1C"),
            (vec![Key::Home, Key::PageUp, Key::PageDown, Key::End], none)
        );
        assert_eq!(
            keys(b"\x1b\x1b[D\x1b\x1b[A\x1b\x1b[B\x1b\x1b[C\x1bb\x1bf\x1bOa\x1b[b"),
            (
                vec![
                    Key::Home,
                    Key::PageUp,
                    Key::PageDown,
                    Key::End,
                    Key::Home,
                    Key::End,
                    Key::PageUp,
                    Key::PageDown
                ],
                none
            )
        );
        assert_eq!(
            keys(b"gG KJhjl k\x15\x04"),
            (
                vec![
                    Key::Home,
                    Key::End,
                    Key::PageDown,
                    Key::PageUp,
                    Key::PageDown,
                    Key::Left,
                    Key::Down,
                    Key::Right,
                    Key::PageDown,
                    Key::Up,
                    Key::PageUp,
                    Key::PageDown
                ],
                none
            )
        );
    }

    #[test]
    fn sgr_and_x10_mouse_wheel_and_drag_events() {
        let none: &[u8] = b"";
        assert_eq!(
            keys(b"\x1b[<64;10;5M\x1b[<65;10;5M\x1b[<66;10;5M\x1b[<67;10;5M\x1b[<68;10;5M\x1b[<69;10;5M\x1b[<0;1;1M\x1b[<32;5;1M\x1b[<0;5;1m\x1b[<64;1;1m"),
            (
                vec![
                    Key::ScrollUp,
                    Key::ScrollDown,
                    Key::ScrollLeft,
                    Key::ScrollRight,
                    Key::ScrollLeft,
                    Key::ScrollRight,
                    Key::MouseDown { col: 0, row: 0 },
                    Key::MouseDrag { col: 4, row: 0 },
                    Key::MouseUp { col: 4, row: 0 },
                ],
                none
            )
        );
        assert_eq!(
            keys(b"\x1b[<80;5;5M\x1b[<81;5;5M\x1b[<82;5;5M\x1b[<83;5;5M"),
            (vec![Key::PageUp, Key::PageDown, Key::Home, Key::End], none)
        );
        assert_eq!(keys(b"\x1b[M\x60!"), (Vec::new(), &b"\x1b[M\x60!"[..]));
        assert_eq!(
            keys(b"\x1b[M\x60!!\x1b[M\x61!!\x1b[M\x62!!\x1b[M\x63!!"),
            (
                vec![
                    Key::ScrollUp,
                    Key::ScrollDown,
                    Key::ScrollLeft,
                    Key::ScrollRight,
                ],
                none
            )
        );
        let page = Page {
            fixed: vec!["x".repeat(40)],
            scrolled: (0..20).map(|n| format!("row {n}")).collect(),
        };
        let w = Window::default()
            .moved(Key::ScrollDown, &page, 5, 10)
            .moved(Key::ScrollRight, &page, 5, 10);
        assert_eq!(
            w,
            Window {
                top: SCROLL_ROWS,
                left: SCROLL_COLUMNS
            }
        );
        let w = w
            .moved(Key::ScrollUp, &page, 5, 10)
            .moved(Key::ScrollLeft, &page, 5, 10);
        assert_eq!(w, Window::default());
    }

    #[test]
    fn a_sequence_split_across_reads_waits_for_its_rest() {
        assert_eq!(keys(b"\x1b"), (Vec::new(), &b"\x1b"[..]));
        assert_eq!(keys(b"\x1b[A\x1b[5"), (vec![Key::Up], &b"\x1b[5"[..]));
        assert_eq!(keys(b"\x1b[5~"), (vec![Key::PageUp], &b""[..]));
        assert_eq!(keys(b"\x1bO"), (Vec::new(), &b"\x1bO"[..]));
        let garbled = [b"\x1b[".as_slice(), &[b'1'; SEQUENCE_MAX]].concat();
        assert_eq!(keys(&garbled), (Vec::new(), &b""[..]));
    }

    fn announced(woken: &UnixStream) -> bool {
        let mut watched = libc::pollfd {
            fd: woken.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        unsafe { libc::poll(&mut watched, 1, 5000) == 1 }
    }

    #[test]
    fn lines_are_made_off_the_input_thread_and_a_maker_that_stops_ends_the_view() {
        let mut made = 0;
        let frames = Frames::start(Duration::from_millis(5), move || {
            made += 1;
            Page {
                fixed: Vec::new(),
                scrolled: vec![made.to_string()],
            }
        })
        .unwrap();
        assert!(announced(&frames.woken));
        let newest = frames.newest().unwrap().unwrap();
        assert!(newest.scrolled[0].parse::<u32>().unwrap() >= 1, "{newest:?}");
        let failing = Frames::start(Duration::from_millis(5), || -> Page {
            panic!("the source of the lines failed")
        })
        .unwrap();
        assert!(announced(&failing.woken), "a stopped maker closes its end");
        assert_eq!(
            failing.newest(),
            Err("live view: its lines stopped coming".to_string())
        );
    }

    #[test]
    fn a_thread_started_while_signals_are_blocked_keeps_them_blocked() {
        fn blocked_here(signal: libc::c_int) -> bool {
            // SAFETY: sigset_t is plain data; pthread_sigmask fills it with the current mask.
            let mut current: libc::sigset_t = unsafe { std::mem::zeroed() };
            unsafe {
                libc::pthread_sigmask(libc::SIG_BLOCK, std::ptr::null(), &mut current);
                libc::sigismember(&current, signal) == 1
            }
        }
        assert!(!blocked_here(libc::SIGWINCH));
        let blocked = Blocked::signals(&[libc::SIGWINCH]);
        let inherited = thread::spawn(|| blocked_here(libc::SIGWINCH))
            .join()
            .unwrap();
        drop(blocked);
        assert!(inherited && !blocked_here(libc::SIGWINCH));
    }

    #[test]
    fn only_a_signal_or_a_spurious_wakeup_lets_the_view_wait_again() {
        assert_eq!(
            interrupted(std::io::Error::from(ErrorKind::Interrupted)),
            Ok(Input::Interrupted)
        );
        assert_eq!(
            interrupted(std::io::Error::from(ErrorKind::WouldBlock)),
            Ok(Input::Interrupted)
        );
        assert!(interrupted(std::io::Error::from_raw_os_error(libc::EIO)).is_err());
    }

    fn scrolled(lines: Vec<String>) -> Page {
        Page {
            fixed: Vec::new(),
            scrolled: lines,
        }
    }

    #[test]
    fn the_window_counts_display_columns() {
        let lines = scrolled(vec!["显卡显卡".to_string(), "a\tb".to_string()]);
        assert_eq!(Window { top: 0, left: 9 }.within(&lines, 2, 4).left, 4);
        assert_eq!(Window { top: 7, left: 9 }.offset(), (7, 9));
    }

    #[test]
    fn the_scrolled_lines_fill_the_screen_under_the_fixed_ones() {
        let page = Page {
            fixed: vec!["GPU".into(), "ID  NAME".into(), "x".repeat(30)],
            scrolled: (0..20).map(|n| n.to_string()).collect(),
        };
        assert_eq!(page.rows(10), (3, 6));
        assert_eq!(page.rows(3), (2, 0));
        let (_, rows) = page.rows(10);
        assert_eq!(
            Window::default().moved(Key::End, &page, rows, 12),
            Window { top: 14, left: 0 }
        );
        assert_eq!(
            Window::default().moved(Key::PageDown, &page, rows, 12).top,
            6
        );
        assert_eq!(
            Window::default().moved(Key::Right, &page, rows, 12).left,
            8
        );
    }

    #[test]
    fn the_window_scrolls_within_the_lines_and_never_wraps_them() {
        let lines = scrolled(
            (0..10)
                .map(|n| format!("line {n} {}", "x".repeat(n * 4)))
                .collect(),
        );
        let window = Window::default()
            .moved(Key::Down, &lines, 4, 12)
            .moved(Key::Right, &lines, 4, 12);
        assert_eq!(window, Window { top: 1, left: 8 });
        assert_eq!(
            window.moved(Key::End, &lines, 4, 12),
            Window { top: 6, left: 0 }
        );
        assert_eq!(
            window
                .moved(Key::PageDown, &lines, 4, 12)
                .moved(Key::PageDown, &lines, 4, 12)
                .top,
            6
        );
        assert_eq!(
            Window { top: 3, left: 50 }.moved(Key::Home, &lines, 4, 12),
            Window::default()
        );
        assert_eq!(
            Window { top: 0, left: 500 }.within(&lines, 4, 12).left,
            43 - 12
        );
    }

    #[test]
    fn running_rows_pin_when_at_least_8_scrolled_rows_fit_and_scroll_otherwise() {
        let frame = LiveFrame {
            panel: vec!["GPU".into(), "RTX".into(), "PID".into(), "other".into()],
            header: "ID  STATE  NAME".into(),
            column_spans: vec![
                (ColId::Id, 0, 2),
                (ColId::State, 4, 9),
                (ColId::Name, 11, 15),
            ],
            running_rows: vec!["1  running  a".into(), "2  running  b".into()],
            separator: "-".repeat(80),
            body_rows: (3..20).map(|i| format!("{i}  queued   q")).collect(),
            ..LiveFrame::default()
        };
        // 4 panel + 1 header + 2 running + 1 sep + 8 scrolled + 1 bar = 17 rows minimum to pin
        let pinned = LiveLayout::compute(&frame, 17);
        assert!(pinned.pin_running);
        assert_eq!(pinned.pinned_rows, 3);
        assert_eq!(pinned.scroll_height, 8);
        assert_eq!(pinned.scroll_total, frame.body_rows.len());

        // 16 rows leaves only 7 rows below pinned running -> must unpin and scroll together!
        let unpinned = LiveLayout::compute(&frame, 16);
        assert!(!unpinned.pin_running);
        assert_eq!(unpinned.pinned_rows, 0);
        assert_eq!(unpinned.scroll_height, 10);
        assert_eq!(unpinned.scroll_total, 2 + 1 + frame.body_rows.len());
    }

    #[test]
    fn mouse_drag_on_header_reorders_columns_and_dialog_edits_prefs() {
        let frame = LiveFrame {
            panel: vec!["GPU".into()],
            header: "ID  QUEUED  STATE".into(),
            column_spans: vec![
                (ColId::Id, 0, 2),
                (ColId::Queued, 4, 10),
                (ColId::State, 12, 17),
            ],
            running_rows: Vec::new(),
            separator: String::new(),
            body_rows: Vec::new(),
            ..LiveFrame::default()
        };
        let mut st = LiveState::default();
        // Header is at row 1 (after 1-line panel). Drag STATE (col 13) onto ID (col 1).
        let (quit, changed, _) = st.handle_key(Key::MouseDown { col: 13, row: 1 }, &frame, 24, 80);
        assert!(!quit && !changed);
        assert_eq!(st.drag_col, Some(ColId::State));
        let (quit, changed, _) = st.handle_key(Key::MouseDrag { col: 1, row: 1 }, &frame, 24, 80);
        assert!(!quit && changed);
        assert_eq!(st.prefs.columns[0].id, ColId::State);
        st.handle_key(Key::MouseUp { col: 1, row: 1 }, &frame, 24, 80);
        assert_eq!(st.drag_col, None);

        // Open dialog, toggle short on row 0 only (not all), test reset confirmation, named saves & unnamed session auto-save on menu close.
        st.handle_key(Key::OpenConfig, &frame, 24, 90);
        assert!(st.dialog_open());
        let (_, changed, _) = st.handle_key(Key::Enter, &frame, 24, 90);
        assert!(changed && st.prefs.columns[0].short && !st.prefs.columns[1].short);

        // Clicking [full]/[short] badge on row 1 toggles only row 1.
        let rect = LiveState::dialog_rect(24, 90);
        let row1_y = rect.y + 1 + LiveState::DIALOG_HEADER_LINES as u16 + 1;
        let (_, changed, _) = st.handle_key(
            Key::MouseDown {
                col: rect.x + 1 + 6,
                row: row1_y,
            },
            &frame,
            24,
            90,
        );
        assert!(changed && st.prefs.columns[1].short && !st.prefs.columns[2].short);

        // Tinkering inside the menu has NOT auto-saved an unnamed snapshot yet.
        let count_before_close = st.session_snapshots.len();
        let custom_cols = st.prefs.columns.clone();

        // Save layout by name ("my-view") inside SaveAs mode.
        st.handle_key(Key::SaveAs, &frame, 24, 90);
        assert!(st.is_text_input());
        st.handle_save_as_bytes(b"my-view\n");
        assert_eq!(st.dialog_mode, DialogMode::Columns);
        assert!(st.prefs.layouts.contains_key("my-view"));

        // Closing the menu auto-saves an unnamed snapshot of the new configuration.
        let (quit, _, _) = st.handle_key(Key::Quit, &frame, 24, 90);
        assert!(!quit && !st.dialog_open());
        assert_eq!(st.session_snapshots.len(), count_before_close + 1);
        assert_eq!(st.session_snapshots.last().unwrap().1, custom_cols);

        // Re-open menu: pressing Reset asks for confirmation and does NOT reset immediately.
        st.handle_key(Key::OpenConfig, &frame, 24, 90);
        let (_, changed, _) = st.handle_key(Key::ResetConfig, &frame, 24, 90);
        assert!(!changed && st.dialog_mode == DialogMode::ConfirmReset);
        assert_eq!(st.prefs.columns[0].id, ColId::State);
        // Pressing N cancels reset without wiping settings.
        let (_, changed, _) = st.handle_key(Key::ConfirmNo, &frame, 24, 90);
        assert!(!changed && st.dialog_mode == DialogMode::Columns);
        assert_eq!(st.prefs.columns[0].id, ColId::State);
        // Pressing Reset then Y resets columns to defaults (while keeping named layouts intact!).
        st.handle_key(Key::ResetConfig, &frame, 24, 90);
        let (_, changed, _) = st.handle_key(Key::ConfirmYes, &frame, 24, 90);
        assert!(changed && st.dialog_mode == DialogMode::Columns);
        assert_eq!(st.prefs.columns, default_columns());
        assert!(st.prefs.layouts.contains_key("my-view"));

        // Close menu after reset -> auto-saves the reset layout too; previous unnamed save is still loadable!
        st.handle_key(Key::Quit, &frame, 24, 90);
        let choices = st.layout_choices();
        assert!(choices.iter().any(|c| matches!(c, LayoutChoice::Named { name, .. } if name == "my-view")));
        assert!(choices.iter().any(|c| matches!(c, LayoutChoice::Session { columns, .. } if *columns == custom_cols)));

        // Load back the previous unnamed session save via LoadLayout modal.
        st.handle_key(Key::LoadLayout, &frame, 24, 90);
        assert_eq!(st.dialog_mode, DialogMode::LoadLayout);
        let idx = st
            .layout_choices()
            .iter()
            .position(|c| matches!(c, LayoutChoice::Session { columns, .. } if *columns == custom_cols))
            .unwrap();
        for _ in 0..idx {
            st.handle_key(Key::Down, &frame, 24, 90);
        }
        let (_, changed, _) = st.handle_key(Key::Enter, &frame, 24, 90);
        assert!(changed);
        assert_eq!(st.prefs.columns, custom_cols);
    }

    #[test]
    fn mouse_hover_sgr_motion_is_parsed() {
        // SGR 1006 any-event motion (1003h): cb=35 (32 motion + 3 no button), 1-based col=12, row=6.
        assert_eq!(
            keys(b"\x1b[<35;12;6M"),
            (vec![Key::MouseMove { col: 11, row: 5 }], &[][..])
        );
        // Drag with button 0 held (cb=32) stays MouseDrag, not MouseMove.
        assert_eq!(
            keys(b"\x1b[<32;12;6M"),
            (vec![Key::MouseDrag { col: 11, row: 5 }], &[][..])
        );
    }

    #[test]
    fn tooltip_box_positions_below_pointer_wraps_text_only_and_flips_near_bottom() {
        // Normal text tooltip placed directly below mouse pointer (row 3 -> y = 4).
        let text_tip = Tooltip {
            title: Some("NAME".into()),
            lines: vec!["alpha-beta-gamma-delta-epsilon-zeta-eta-theta".into()],
            wrap: true,
        };
        let (rect, lines) = prepare_tooltip_box(&text_tip, 10, 3, 20, 60).unwrap();
        assert_eq!(rect.x, 10);
        assert_eq!(rect.y, 4);
        assert_eq!(lines.len(), 1);
        assert!(rect.x + rect.width <= 60);

        // Narrow terminal: text tooltip wraps to stay within screen width.
        let (narrow_rect, narrow_lines) = prepare_tooltip_box(&text_tip, 15, 3, 20, 24).unwrap();
        assert!(narrow_lines.len() >= 2, "expected wrapped lines, got {narrow_lines:?}");
        assert!(narrow_lines.iter().all(|l| cells::width(l) <= 22));
        assert!(narrow_rect.x + narrow_rect.width <= 24);
        assert_eq!(narrow_rect.y, 4);

        // Structured metric tooltip (wrap: false) does NOT wrap even on narrow terminal.
        let metric_tip = Tooltip {
            title: Some("POWER".into()),
            lines: vec![
                "mean:   310.0 W".into(),
                "p10:    180.0 W".into(),
                "median: 320.0 W".into(),
                "p90:    460.0 W".into(),
                "p99:    510.0 W".into(),
                "peak:   525.0 W".into(),
            ],
            wrap: false,
        };
        let (m_rect, m_lines) = prepare_tooltip_box(&metric_tip, 50, 2, 20, 60).unwrap();
        assert_eq!(m_lines.len(), 6);
        assert_eq!(m_rect.y, 3);
        assert!(m_rect.x + m_rect.width <= 60);
        // Narrower than line length: still 6 unbroken lines, never wrapped.
        let (_, m_narrow_lines) = prepare_tooltip_box(&metric_tip, 5, 2, 20, 12).unwrap();
        assert_eq!(m_narrow_lines.len(), 6);

        // Near bottom edge (row 17 on 20-row screen, usable_h = 19): flips above pointer.
        let (flip_rect, _) = prepare_tooltip_box(&metric_tip, 10, 17, 20, 60).unwrap();
        assert_eq!(flip_rect.height, 8);
        assert_eq!(flip_rect.y, 17 - 8);
    }

    #[test]
    fn resolve_hover_tooltip_maps_header_running_and_scrolled_body() {
        use crate::fixtures::{own, status};
        use crate::protocol::{Figure, JobState, JobTelemetry};

        let mut running_job = own(1, JobState::Running);
        running_job.label = Some("very-long-running-job-name-that-gets-abbreviated-in-short-mode".into());
        running_job.telemetry = Some(JobTelemetry {
            seconds: 60.0,
            samples: 600,
            power_watts: Some(Figure {
                mean: Some(350.0),
                p10: Some(200.0),
                median: Some(360.0),
                p90: Some(480.0),
                p99: Some(510.0),
                peak: 525.0,
            }),
            ..JobTelemetry::default()
        });

        let mut queued_job = own(2, JobState::Queued);
        queued_job.label = Some("queued-job-with-an-extremely-long-name-that-gets-truncated-here".into());

        let s = status(vec![running_job, queued_job], Vec::new());

        let mut prefs = LivePrefs::default();
        prefs.toggle_all_short();
        if let Some(c) = prefs.columns.iter_mut().find(|c| c.id == ColId::Power) {
            c.enabled = true;
        }
        let frame = status_view::live_frame(&s, false, &prefs);
        let rows = 30;
        let layout = LiveLayout::compute(&frame, rows);

        // 1. Hover abbreviated header (Power -> short header "PWR").
        let (_, pwr_start, _) = frame
            .column_spans
            .iter()
            .find(|(id, _, _)| *id == ColId::Power)
            .copied()
            .unwrap();
        let hdr_tip = resolve_hover_tooltip(
            &s,
            false,
            &prefs,
            &frame,
            Window::default(),
            rows,
            pwr_start as u16,
            layout.header_y as u16,
        )
        .expect("short header should show tooltip");
        assert!(hdr_tip.lines[0].contains("POWER"));

        // 2. Hover Power cell on pinned running row -> shows p10 / median / p90 / p99 / peak.
        let run_y = (layout.header_y + layout.header_rows) as u16;
        let pwr_tip = resolve_hover_tooltip(
            &s,
            false,
            &prefs,
            &frame,
            Window::default(),
            rows,
            pwr_start as u16,
            run_y,
        )
        .expect("power cell should show percentile tooltip");
        assert!(!pwr_tip.wrap);
        let joined = pwr_tip.lines.join("\n");
        assert!(joined.contains("p10:") && joined.contains("median:") && joined.contains("p99:"));

        // 3. Hover truncated Name cell on body row -> shows full unwrapped text with wrap: true.
        let (_, name_start, _) = frame
            .column_spans
            .iter()
            .find(|(id, _, _)| *id == ColId::Name)
            .copied()
            .unwrap();
        let body_y = (layout.header_y + layout.header_rows + layout.pinned_rows) as u16;
        let name_tip = resolve_hover_tooltip(
            &s,
            false,
            &prefs,
            &frame,
            Window::default(),
            rows,
            name_start as u16,
            body_y,
        )
        .expect("truncated name should show full text tooltip");
        assert!(name_tip.wrap);
        assert!(name_tip
            .lines
            .iter()
            .any(|l| l.contains("queued-job-with-an-extremely-long-name-that-gets-truncated-here")));
    }

    #[test]
    fn live_state_remembers_last_layout_across_restarts_and_preserves_concurrent_named_layouts() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-state-persist-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("live.json");
        let frame = LiveFrame {
            panel: vec!["GPU".into()],
            header: "ID  QUEUED  STATE".into(),
            column_spans: vec![
                (ColId::Id, 0, 2),
                (ColId::Queued, 4, 10),
                (ColId::State, 12, 17),
            ],
            ..LiveFrame::default()
        };

        // Terminal A and Terminal B both start from empty state.
        let mut a = LiveState::new_with_path(LivePrefs::default(), Some(path.clone()));
        let mut b = LiveState::new_with_path(LivePrefs::default(), Some(path.clone()));

        // Terminal B creates and saves a named layout "compact".
        b.handle_key(Key::OpenConfig, &frame, 24, 90);
        b.handle_key(Key::ToggleAllShort, &frame, 24, 90);
        b.handle_key(Key::SaveAs, &frame, 24, 90);
        b.handle_save_as_bytes(b"compact\n");
        b.handle_key(Key::Quit, &frame, 24, 90);

        // Terminal A (never knew about "compact") drags STATE before ID and releases mouse.
        a.handle_key(Key::MouseDown { col: 13, row: 1 }, &frame, 24, 90);
        a.handle_key(Key::MouseDrag { col: 1, row: 1 }, &frame, 24, 90);
        a.handle_key(Key::MouseUp { col: 1, row: 1 }, &frame, 24, 90);

        // Restart: new instance loads from disk and sees BOTH A's last layout (STATE first)
        // AND B's saved named layout ("compact")!
        let reloaded = LivePrefs::load_from(&path).unwrap();
        assert_eq!(reloaded.columns[0].id, ColId::State);
        assert!(reloaded.layouts.contains_key("compact"));

        // Opening Load in restarted session and loading "compact" persists "compact" as last layout.
        let mut c = LiveState::new_with_path(reloaded, Some(path.clone()));
        c.handle_key(Key::LoadLayout, &frame, 24, 90);
        c.handle_key(Key::Enter, &frame, 24, 90);
        assert!(c.prefs.all_short());

        let after_restart = LivePrefs::load_from(&path).unwrap();
        assert!(after_restart.all_short());
        assert!(after_restart.layouts.contains_key("compact"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_tab_switching_via_keyboard_and_mouse_preserves_scroll_state_and_handles_tab_bar_layout() {
        let mut st = LiveState::default();
        assert_eq!(st.tab_bar_rows(), 0, "single tab hides top tab bar");
        assert!(st.is_gpu_tab());

        let tabs = vec![
            TabEntry::gpu(),
            TabEntry {
                id: COMPILE_TAB_ID.into(),
                title: "Compile Queue".into(),
            },
            TabEntry {
                id: "vast-plugin".into(),
                title: "Vast".into(),
            },
        ];
        assert!(st.sync_tabs(tabs.clone()));
        assert_eq!(st.tab_bar_rows(), 1);

        let frame = LiveFrame {
            panel: vec!["panel".into()],
            header: "ID  STATE".into(),
            body_rows: (0..40).map(|i| format!("{i}  queued")).collect(),
            body_keys: vec![status_view::RowKey::Plugin; 40],
            ..LiveFrame::default()
        };
        let layout = LiveLayout::compute_with_tabs(&frame, 20, st.tab_bar_rows());
        assert_eq!(layout.tab_bar_rows, 1);
        assert_eq!(layout.header_y, 2); // row 0 = tab bar, row 1 = panel, row 2 = header

        // Scroll GPU tab down 5 rows.
        for _ in 0..5 {
            st.handle_key(Key::Down, &frame, 20, 80);
        }
        assert_eq!(st.window.top, 5);

        // Parse Tab / Shift+Tab / 1-9 key tokens.
        assert_eq!(keys(b"\t\x1b[Z123").0, vec![
            Key::TabNext,
            Key::TabPrev,
            Key::TabSelect(0),
            Key::TabSelect(1),
            Key::TabSelect(2),
        ]);

        // Click on tab 2 ("Compile Queue") on row 0.
        let (_, hit_spans) = tab_bar_spans(&st.tabs, st.active_tab_index());
        let (_, t2_start, _) = hit_spans[1];
        let (quit, rerender, dirty) = st.handle_key(
            Key::MouseDown {
                col: t2_start as u16,
                row: 0,
            },
            &frame,
            20,
            80,
        );
        assert!(!quit && rerender && dirty);
        assert_eq!(st.active_tab, COMPILE_TAB_ID);
        assert_eq!(st.window.top, 0, "fresh tab starts at top");

        // Column config shortcut on non-GPU tab shows toast instead of opening GPU dialog.
        st.handle_key(Key::OpenConfig, &frame, 20, 80);
        assert!(!st.dialog_open());
        assert!(st.active_toast().is_some());

        // Scroll Compile Queue tab down 3 rows, then TabNext -> Vast, then TabSelect(0) -> GPU Queue.
        for _ in 0..3 {
            st.handle_key(Key::Down, &frame, 20, 80);
        }
        assert_eq!(st.window.top, 3);
        st.handle_key(Key::TabNext, &frame, 20, 80);
        assert_eq!(st.active_tab, "vast-plugin");
        st.handle_key(Key::TabPrev, &frame, 20, 80);
        assert_eq!(st.active_tab, COMPILE_TAB_ID);
        assert_eq!(st.window.top, 3, "compile tab scroll offset preserved");
        st.handle_key(Key::TabSelect(0), &frame, 20, 80);
        assert_eq!(st.active_tab, GPU_TAB_ID);
        assert_eq!(st.window.top, 5, "GPU tab scroll offset preserved");

        // Switch to Vast tab and then remove it (e.g. plugin disconnected) -> falls back to GPU Queue.
        st.handle_key(Key::TabSelect(2), &frame, 20, 80);
        assert_eq!(st.active_tab, "vast-plugin");
        st.sync_tabs(vec![TabEntry::gpu()]);
        assert_eq!(st.active_tab, GPU_TAB_ID);
        assert_eq!(st.tab_bar_rows(), 0);
        assert_eq!(st.window.top, 5);
    }

    #[test]
    fn split_sgr_mouse_osc_and_save_as_mouse_events_never_trigger_toggle_all_short_or_quit() {
        let t0 = Instant::now();
        let mut buf = EscapeBuffer::default();

        // SGR 1006 mouse move split across SSH/oxssh reads by 150ms (> 50ms ESCAPE_WAIT):
        // must NOT time out and must NOT leak trailing `M` as Key::ToggleAllShort.
        assert!(buf.push_keys(b"\x1b[<35;12", t0).is_empty());
        assert!(buf
            .flush_expired(t0 + Duration::from_millis(150))
            .is_empty());
        let evs = buf.push_keys(b"0;45M", t0 + Duration::from_millis(150));
        assert_eq!(evs, vec![Key::MouseMove { col: 119, row: 44 }]);

        // Same for mouse release ending in lowercase `m`.
        let t1 = t0 + Duration::from_millis(200);
        assert!(buf.push_keys(b"\x1b[<0;12", t1).is_empty());
        assert!(buf
            .flush_expired(t1 + Duration::from_millis(250))
            .is_empty());
        let evs = buf.push_keys(b"0;45m", t1 + Duration::from_millis(250));
        assert_eq!(evs, vec![Key::MouseUp { col: 119, row: 44 }]);

        // Lone Esc still triggers Quit promptly after ESCAPE_WAIT (50ms).
        let t2 = t0 + Duration::from_secs(1);
        assert!(buf.push_keys(b"\x1b", t2).is_empty());
        assert!(buf.flush_expired(t2 + Duration::from_millis(20)).is_empty());
        assert_eq!(
            buf.flush_expired(t2 + ESCAPE_WAIT),
            vec![Key::Quit]
        );

        // Orphaned SGR mouse tails whose ESC[ prefix was dropped on the wire must be ignored
        // rather than triggering TabSelect or ToggleAllShort, while plain `m`/`M` still works.
        assert_eq!(keys(b"<35;120;45M").0, Vec::<Key>::new());
        assert_eq!(keys(b"35;120;45m").0, Vec::<Key>::new());
        assert_eq!(keys(b";120;45M").0, Vec::<Key>::new());
        assert_eq!(keys(b";45m").0, Vec::<Key>::new());
        assert_eq!(keys(b"12;45M").0, Vec::<Key>::new());
        assert_eq!(
            keys(b"mM").0,
            vec![Key::ToggleAllShort, Key::ToggleAllShort]
        );

        // OSC, DCS, APC, and interrupted CSI sequences never trigger Quit or ToggleAllShort.
        assert_eq!(
            keys(b"\x1b]11;rgb:1e1e/1e1e/2e2e\x07\x1b]52;c;abcM\x1b\\\x1bP1$r0m\x1b\\\x1b_Gm=1\x1b\\").0,
            Vec::<Key>::new()
        );
        assert_eq!(
            keys(b"\x1b[<35;10\x00;20M").0,
            Vec::<Key>::new()
        );
        assert_eq!(
            keys(b"\x1b[<35;10\x1b[<35;11;20M").0,
            vec![Key::MouseMove { col: 10, row: 19 }]
        );

        // Mouse motion (even split across reads) during SaveAs does not cancel SaveAs or corrupt input.
        let mut st = LiveState::default();
        st.open_dialog(DialogMode::SaveAs);
        let mut text_buf = EscapeBuffer::default();
        let f1 = text_buf.push_text_bytes(b"my\x1b[<35;10", t2);
        st.handle_save_as_bytes(&f1);
        assert_eq!(st.dialog_mode, DialogMode::SaveAs);
        let f2 = text_buf.push_text_bytes(b";20M-std\n", t2 + Duration::from_millis(80));
        st.handle_save_as_bytes(&f2);
        assert!(st.prefs.layouts.contains_key("my-std"));
        assert_eq!(st.dialog_mode, DialogMode::Closed);
    }

    #[test]
    fn load_layout_persists_via_enter_button_and_double_click_even_when_cached_locally() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-load-persist-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("live.json");
        let frame = LiveFrame {
            panel: vec!["GPU".into()],
            header: "STATE  ID  QUEUED".into(),
            column_spans: vec![
                (ColId::State, 0, 5),
                (ColId::Id, 7, 9),
                (ColId::Queued, 11, 17),
            ],
            ..LiveFrame::default()
        };

        // Create saved layout "std": State first, all short, kind + git_commit disabled.
        let mut init = LivePrefs::default();
        init.move_col_to(ColId::State, ColId::Id);
        for c in &mut init.columns {
            if matches!(c.id, ColId::Kind | ColId::GitCommit) {
                c.enabled = false;
            }
            c.short = true;
        }
        init.persist_named_layout_with_meta(&path, "std").unwrap();
        let std_cols = init.columns.clone();

        // Terminal A starts with "std" (so A.last_persisted_columns == std_cols).
        let loaded_a = LivePrefs::load_with_meta(&path).unwrap();
        let mut term_a = LiveState::new_with_loaded(loaded_a, Some(path.clone()));

        // Terminal B overwrites disk with full mode (short=false).
        let overwrite_full = || {
            let mut b = LivePrefs::load_from(&path).unwrap();
            if b.all_short() {
                b.toggle_all_short();
            }
            b.persist_columns_with_meta(&path, None, None).unwrap();
            assert!(!LivePrefs::load_from(&path).unwrap().all_short());
        };

        // 1. LoadLayout via keyboard Enter must force-persist "std" back to disk even though
        //    term_a.last_persisted_columns already equalled std_cols, and close the dialog cleanly.
        overwrite_full();
        term_a.handle_key(Key::LoadLayout, &frame, 24, 90);
        assert_eq!(term_a.dialog_mode, DialogMode::LoadLayout);
        term_a.handle_key(Key::Enter, &frame, 24, 90);
        assert_eq!(term_a.dialog_mode, DialogMode::Closed);
        let disk1 = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(disk1.prefs.columns, std_cols);
        assert_eq!(disk1.meta.active_layout.as_deref(), Some("std"));

        // 2. LoadLayout via mouse click on `[ Load (Enter) ]` button persists "std".
        overwrite_full();
        term_a.handle_key(Key::LoadLayout, &frame, 24, 90);
        let rect = LiveState::dialog_rect(24, 90);
        let button_row = rect.y + 1 + rect.height.saturating_sub(3);
        term_a.handle_key(
            Key::MouseDown {
                col: rect.x + 1 + 4,
                row: button_row,
            },
            &frame,
            24,
            90,
        );
        assert_eq!(term_a.dialog_mode, DialogMode::Closed);
        let disk2 = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(disk2.prefs.columns, std_cols);
        assert_eq!(disk2.meta.active_layout.as_deref(), Some("std"));

        // 3. LoadLayout via mouse double-click on row 0 ("std") persists "std".
        overwrite_full();
        term_a.handle_key(Key::LoadLayout, &frame, 24, 90);
        // Move cursor away first so we exercise first-click select + second-click load.
        term_a.handle_key(Key::Down, &frame, 24, 90);
        assert_eq!(term_a.load_cursor, 1);
        let row0_y = rect.y + 1 + LiveState::DIALOG_HEADER_LINES as u16;
        term_a.handle_key(
            Key::MouseDown {
                col: rect.x + 1 + 5,
                row: row0_y,
            },
            &frame,
            24,
            90,
        );
        assert_eq!(term_a.load_cursor, 0);
        assert_eq!(term_a.dialog_mode, DialogMode::LoadLayout);
        term_a.handle_key(
            Key::MouseDown {
                col: rect.x + 1 + 5,
                row: row0_y,
            },
            &frame,
            24,
            90,
        );
        assert_eq!(term_a.dialog_mode, DialogMode::Closed);
        let disk3 = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(disk3.prefs.columns, std_cols);
        assert_eq!(disk3.meta.active_layout.as_deref(), Some("std"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dialog_edits_and_drag_persist_immediately_and_stale_exit_never_clobbers() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-immediate-persist-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("live.json");
        let frame = LiveFrame {
            panel: vec!["GPU".into()],
            header: "ID  QUEUED  STATE".into(),
            column_spans: vec![
                (ColId::Id, 0, 2),
                (ColId::Queued, 4, 10),
                (ColId::State, 12, 17),
            ],
            ..LiveFrame::default()
        };

        let mut st = LiveState::new_with_path(LivePrefs::default(), Some(path.clone()));
        st.sync_tabs(vec![
            TabEntry::gpu(),
            TabEntry {
                id: COMPILE_TAB_ID.into(),
                title: "Compile Queue".into(),
            },
        ]);

        // Inside DialogMode::Columns, edits persist immediately BEFORE closing the dialog
        // (so a hangup/disconnect while the dialog is open never loses edits).
        st.handle_key(Key::OpenConfig, &frame, 24, 90);
        st.handle_key(Key::PageDown, &frame, 24, 90); // toggle enabled on row 0 (Id)
        assert!(!LivePrefs::load_from(&path).unwrap().columns[0].enabled);

        st.handle_key(Key::ToggleShort, &frame, 24, 90); // toggle short on row 0
        assert!(LivePrefs::load_from(&path).unwrap().columns[0].short);

        st.handle_key(Key::MoveDown, &frame, 24, 90); // reorder row 0 -> 1
        assert_eq!(LivePrefs::load_from(&path).unwrap().columns[1].id, ColId::Id);

        // ConfirmReset persists defaults immediately.
        st.handle_key(Key::ResetConfig, &frame, 24, 90);
        st.handle_key(Key::ConfirmYes, &frame, 24, 90);
        assert_eq!(LivePrefs::load_from(&path).unwrap().columns, default_columns());
        st.handle_key(Key::Quit, &frame, 24, 90); // close dialog

        // Dragging a header and switching tabs without MouseUp still persists the drag.
        st.handle_key(Key::MouseDown { col: 13, row: 2 }, &frame, 24, 90);
        st.handle_key(Key::MouseDrag { col: 1, row: 2 }, &frame, 24, 90);
        st.handle_key(Key::TabNext, &frame, 24, 90);
        assert_eq!(LivePrefs::load_from(&path).unwrap().columns[0].id, ColId::State);

        // Stale Terminal A starts now; then Terminal B saves "std" (all short) to disk.
        let mut stale_a =
            LiveState::new_with_loaded(LivePrefs::load_with_meta(&path).unwrap(), Some(path.clone()));
        let mut term_b =
            LiveState::new_with_loaded(LivePrefs::load_with_meta(&path).unwrap(), Some(path.clone()));
        term_b.handle_key(Key::ToggleAllShort, &frame, 24, 90);
        term_b.open_dialog(DialogMode::SaveAs);
        term_b.handle_save_as_bytes(b"std\n");
        assert!(LivePrefs::load_from(&path).unwrap().all_short());

        // Suppose stale_a had an unpersisted local drag (without MouseUp) and now exits on signal/q:
        // its exit flush MUST NOT clobber term_b's newer "std" layout!
        stale_a.prefs.move_col_to(ColId::Vram, ColId::State);
        stale_a.has_unsaved_edit = true;
        stale_a.persist_current_columns_if_changed();

        // Close + reopen round-trip sees term_b's "std" intact!
        let reopened = LivePrefs::load_with_meta(&path).unwrap();
        assert!(reopened.prefs.all_short());
        assert_eq!(reopened.prefs.columns[0].id, ColId::State);
        assert_eq!(reopened.meta.active_layout.as_deref(), Some("std"));
        let reopened_state = LiveState::new_with_loaded(reopened, Some(path.clone()));
        assert_eq!(reopened_state.active_layout.as_deref(), Some("std"));
        assert!(reopened_state.prefs.all_short());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn native_gpus_tab_appears_second_renders_rentals_and_preserves_layout_prefs() {
        use crate::fixtures::status;
        use crate::protocol::{ExternalGpuState, MachineBilling};
        use crate::switch::rentals::{LocalGpuSummary, RentalLedger, RentalRegistration};

        let mut ledger = RentalLedger::new();
        let raw_uid = "gpu-g4-s-usw4a0-secretuid9999";
        let reg = RentalRegistration {
            wire_gpu_id: format!("colab-{raw_uid}:0"),
            provider: "colab".into(),
            raw_instance_id: raw_uid.into(),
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
                remaining_budget: Some(100.0),
                spent: Some(5.0),
            }),
            state: ExternalGpuState::Ready,
            ..Default::default()
        };
        ledger.on_gpu_registered(reg, 1000.0);
        let local = LocalGpuSummary {
            machine_alias: "papa".into(),
            device_alias: "papa:0".into(),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            gpu_class: "rtx_5090".into(),
            state: "ready".into(),
            ..Default::default()
        };
        let mut st_snap = status(Vec::new(), Vec::new());
        st_snap.local_machine_alias = Some("papa".into());
        st_snap.rentals = Some(ledger.snapshot_with_local(1360.0, vec![local]));
        let update = LiveUpdate::Status(Box::new(st_snap));

        let compile_tab = PluginTabView {
            tab_id: COMPILE_TAB_ID.into(),
            plugin: "compile".into(),
            title: "Compile Queue".into(),
            panel: vec!["compile".into()],
            columns: vec![
                crate::protocol::PluginTableColumn {
                    title: "ID".into(),
                    align: crate::protocol::PluginAlign::Left,
                },
                crate::protocol::PluginTableColumn {
                    title: "LABEL".into(),
                    align: crate::protocol::PluginAlign::Left,
                },
            ],
            running_rows: vec![vec!["nix-r-1".into(), "rust_gpu-arbiter-0.1.0".into()]],
            body_rows: vec![vec!["nix-q-1".into(), "queued-crate".into()]],
            running_tooltips: vec![Some(crate::protocol::PluginTooltip {
                title: Some("rust_gpu-arbiter-0.1.0".into()),
                lines: vec![
                    "Derivation: /nix/store/p9ca193bmnrag1rn6n0y5lkcb7xf4r99-rust_gpu-arbiter-0.1.0.drv".into(),
                    "Hash: p9ca193bmnrag1rn6n0y5lkcb7xf4r99".into(),
                ],
                wrap: false,
            })],
            body_tooltips: vec![Some(crate::protocol::PluginTooltip {
                title: Some("queued-crate".into()),
                lines: vec!["Hash: 0123456789abcdfghijklmnpqrsvwxyz".into()],
                wrap: false,
            })],
            warnings: Vec::new(),
            updated_at: 1360.0,
        };
        let tabs = collect_tabs(Some(&update), Some(&compile_tab));
        assert_eq!(
            tabs.iter().map(|t| (t.id.as_str(), t.title.as_str())).collect::<Vec<_>>(),
            vec![
                (GPU_TAB_ID, "GPU Queue"),
                (GPUS_TAB_ID, "GPUs"),
                (DISKS_TAB_ID, "Disks"),
                (COMPILE_TAB_ID, "Compile Queue"),
            ]
        );

        let mut prefs = LivePrefs::default();
        prefs.toggle_all_short();
        let saved_prefs = prefs.clone();
        let mut live_st = LiveState::new(prefs);
        live_st.sync_tabs(tabs);
        assert_eq!(live_st.tab_bar_rows(), 1);

        let (gpu_frame, gpu_native) =
            render_active_view(&live_st.active_tab, Some(&update), Some(&compile_tab), false, &live_st.prefs);
        assert!(gpu_native.is_none());

        // Press `2` -> switches to native GPUs tab; layout prefs remain untouched.
        let (_, rerender, _) = live_st.handle_key(Key::TabSelect(1), &gpu_frame, 24, 120);
        assert!(rerender);
        assert_eq!(live_st.active_tab, GPUS_TAB_ID);
        assert_eq!(live_st.prefs, saved_prefs);

        let (frame, rentals_native) =
            render_active_view(&live_st.active_tab, Some(&update), Some(&compile_tab), false, &live_st.prefs);
        let Some(ActiveNativeView::Rentals(snap, rframe)) = rentals_native else {
            panic!("GPUs tab renders native RentalsFrame");
        };
        assert!(frame.header.contains("MACHINE") && frame.header.contains("BRINGUP"));
        let joined = frame.running_rows.join("\n");
        assert!(joined.contains("papa:0") && joined.contains("colab-1:0") && joined.contains("Google Colab"));
        assert!(!joined.contains(raw_uid), "raw UID must not appear in table cells: {joined}");

        // Native hover tooltip on active Colab rental exposes full raw instance UID.
        let layout = LiveLayout::compute_with_tabs(&frame, 24, live_st.tab_bar_rows());
        let table_start = layout.header_y + layout.header_rows;
        let tip = rentals_view::hover_tooltip(
            &rframe,
            &snap,
            live_st.window,
            24,
            live_st.tab_bar_rows(),
            4,
            (table_start + 1) as u16,
        )
        .expect("hover on colab-1:0 row");
        assert!(tip.lines.join("\n").contains(raw_uid));

        // Tab -> Disks -> Compile Queue, hover resolves plugin tab tooltips, Shift+Tab back.
        live_st.handle_key(Key::TabNext, &frame, 24, 120);
        assert_eq!(live_st.active_tab, DISKS_TAB_ID);
        let (disks_frame, disks_native) = render_active_view(
            &live_st.active_tab,
            Some(&update),
            Some(&compile_tab),
            false,
            &live_st.prefs,
        );
        assert!(matches!(disks_native, Some(ActiveNativeView::Disks(_, _))));
        assert!(disks_frame.header.contains("DISK") && disks_frame.header.contains("IDLE/LEAK"));

        live_st.handle_key(Key::TabNext, &disks_frame, 24, 120);
        assert_eq!(live_st.active_tab, COMPILE_TAB_ID);
        let (compile_frame, _) = render_active_view(
            &live_st.active_tab,
            Some(&update),
            Some(&compile_tab),
            false,
            &live_st.prefs,
        );
        let resolved_tab = active_plugin_tab(&live_st.active_tab, Some(&update), Some(&compile_tab))
            .expect("active compile plugin tab");
        let compile_layout =
            LiveLayout::compute_with_tabs(&compile_frame, 24, live_st.tab_bar_rows());
        let compile_table_start = compile_layout.header_y + compile_layout.header_rows;
        let compile_run_tip = status_view::plugin_tab_hover_tooltip(
            resolved_tab,
            &compile_frame,
            live_st.window,
            24,
            live_st.tab_bar_rows(),
            4,
            compile_table_start as u16,
        )
        .expect("hover on pinned Compile Queue running row");
        assert!(compile_run_tip.lines.join("\n").contains("p9ca193bmnrag1rn6n0y5lkcb7xf4r99"));
        let compile_body_tip = status_view::plugin_tab_hover_tooltip(
            resolved_tab,
            &compile_frame,
            live_st.window,
            24,
            live_st.tab_bar_rows(),
            4,
            (compile_table_start + compile_layout.pinned_rows) as u16,
        )
        .expect("hover on Compile Queue body row");
        assert!(compile_body_tip.lines.join("\n").contains("0123456789abcdfghijklmnpqrsvwxyz"));

        live_st.handle_key(Key::TabPrev, &compile_frame, 24, 120);
        assert_eq!(live_st.active_tab, DISKS_TAB_ID);
        live_st.handle_key(Key::TabPrev, &disks_frame, 24, 120);
        assert_eq!(live_st.active_tab, GPUS_TAB_ID);
        live_st.handle_key(Key::TabSelect(0), &frame, 24, 120);
        assert_eq!(live_st.active_tab, GPU_TAB_ID);
        assert_eq!(live_st.prefs, saved_prefs);
    }

    #[test]
    fn dialog_toggle_colors_key_and_click_persist_to_disk() {
        crate::theme::with_colors_enabled(true, || {
            let dir = std::env::temp_dir().join(format!(
                "gpu-queue-live-dialog-colors-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let path = dir.join("live.json");

            let frame = LiveFrame::default();
            let mut state = LiveState::new_with_path(LivePrefs::default(), Some(path.clone()));
            assert!(state.prefs.colors);

            // Pressing `v` outside the layout modal does not toggle colors.
            let (_, rerender_outside, _) = state.handle_key(Key::ToggleColors, &frame, 24, 100);
            assert!(!rerender_outside);
            assert!(state.prefs.colors);

            // Open the `c` Layout & Column Configuration modal and press `v` to disable colors.
            state.handle_key(Key::OpenConfig, &frame, 24, 100);
            assert_eq!(state.dialog_mode, DialogMode::Columns);
            let (_, rerender_key, dirty_key) = state.handle_key(Key::ToggleColors, &frame, 24, 100);
            assert!(rerender_key && dirty_key);
            assert!(!state.prefs.colors);
            assert!(!crate::theme::colors_enabled());
            assert!(!LivePrefs::load_from(&path).unwrap().colors);

            // Clicking `Colors: [ ] Off (V)` on header line 1 re-enables colors and persists.
            let rect = LiveState::dialog_rect(24, 100);
            let (_, rerender_click, dirty_click) = state.handle_key(
                Key::MouseDown {
                    col: rect.x + 1 + 32,
                    row: rect.y + 1 + 1,
                },
                &frame,
                24,
                100,
            );
            assert!(rerender_click && dirty_click);
            assert!(state.prefs.colors);
            assert!(crate::theme::colors_enabled());
            assert!(LivePrefs::load_from(&path).unwrap().colors);

            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn resolve_hover_tooltip_resolves_tab1_panel_machine_and_job_rows_regardless_of_table_columns() {
        use crate::fixtures::{own, status};
        use crate::protocol::{
            now_unix, Card, ExternalGpuState, ExternalGpuView, GpuProcess, HostMemory, JobState,
            JobTiming, MachineBilling, Telemetry,
        };

        let now = now_unix();
        let mut local_job = own(77, JobState::Running);
        local_job.label = Some("panel-hover-job".into());
        local_job.expected_runtime_secs = Some(91_381); // 1d 1h23m01s
        local_job.timing = Some(JobTiming {
            gpu_seconds: 601.0, // 10m01s
            ..Default::default()
        });
        local_job.gpu_processes = vec![GpuProcess {
            pid: 4242,
            memory_mib: Some(4096),
            ram_mib: Some(2048),
            cpu_cores: Some(2.0),
        }];

        let mut s = status(vec![local_job], Vec::new());
        s.local_machine_alias = Some("papa".into());
        s.host_memory = Some(HostMemory {
            used_mib: 32_768,
            total_mib: 96_000,
        });
        s.card = Telemetry::Read(Card {
            name: "NVIDIA GeForce RTX 5090".into(),
            power_draw: 400.0,
            power_limit: 600.0,
            temperature: 65,
            utilization: 95,
            memory_used_mib: 4096,
            memory_total_mib: 32768,
            ..Default::default()
        });
        s.external_gpus.push(ExternalGpuView {
            gpu_id: "colab-inst1:0".into(),
            provider: "colab".into(),
            instance_id: "inst1".into(),
            machine_alias: None,
            device_ordinal: 0,
            name: "NVIDIA RTX PRO 6000 Blackwell".into(),
            gpu_class: "rtx_pro_6000".into(),
            compute_cap: [12, 0],
            sm_count: Some(188),
            vram_total_bytes: 96 << 30,
            vram_reserved_bytes: 0,
            pcie_bw_gbps: None,
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: Some(MachineBilling {
                account: "acc_test".into(),
                unit: "CU".into(),
                cost_per_hour: 10.0,
                remaining_budget: Some(100.0),
                spent: Some(2.5),
            }),
            max_runtime_remaining_secs: Some(91_381.0), // 1d 1h23m01s
            host_ram_total_bytes: Some(64 << 30),
            host_ram_used_bytes: Some(8 << 30),
            host_cpu_cores: None,
            rented_since: Some(now - 3_661.0), // 1h01m01s
            trusted: false,
            interruptible: true,
            prefer_busy: true,
            verify_on_release: true,
            allowed_runners: vec!["opsec".into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            active_jobs: 0,
            active_handles: Vec::new(),
            active_job_details: Vec::new(),
            gpu_util_pct: Some(0),
            mem_util_pct: Some(0),
            vram_used_bytes: Some(0),
            power_watts: Some(30.0),
            power_limit_watts: Some(600.0),
            temp_c: Some(35),
            sm_clock_mhz: Some(300),
            throttle_reasons: Some(0),
            energy_mj: None,
            process_count: Some(0),
            processes: Vec::new(),
            note: None,
            registered_at: now - 3_661.0,
            last_telemetry_at: None,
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

        let prefs = LivePrefs::default();
        let frame = status_view::live_frame(&s, false, &prefs);
        // Panel has 6 rows: 0=papa hdr, 1=papa gpu, 2=job #77, 3=colab-1 hdr, 4=colab-1 gpu, 5=idle
        assert_eq!(frame.panel.len(), 6, "{:?}", frame.panel);
        assert_eq!(frame.panel_tooltips.len(), 6);

        let rows = 30;
        let tab_bar_rows = 1;
        // Hover even when horizontally scrolled far right past all table column spans!
        let scrolled = Window { top: 0, left: 500 };

        // Row 0 is tab bar -> None.
        assert!(resolve_hover_tooltip_with_tabs(
            &s, false, &prefs, &frame, scrolled, rows, tab_bar_rows, 5, 0
        )
        .is_none());

        // Row 1 (panel row 0: papa machine header) -> tooltip with machine alias & host RAM.
        let papa_tip = resolve_hover_tooltip_with_tabs(
            &s, false, &prefs, &frame, scrolled, rows, tab_bar_rows, 90, 1,
        )
        .expect("papa machine header hover tooltip");
        assert!(papa_tip.lines.join("\n").contains("machine:  papa"), "{:?}", papa_tip.lines);

        // Row 2 (panel row 1: GPU hardware row) -> None.
        assert!(resolve_hover_tooltip_with_tabs(
            &s, false, &prefs, &frame, scrolled, rows, tab_bar_rows, 5, 2
        )
        .is_none());

        // Row 3 (panel row 2: active job #77) -> tooltip with detailed gpu time & expected.
        let job_tip = resolve_hover_tooltip_with_tabs(
            &s, false, &prefs, &frame, scrolled, rows, tab_bar_rows, 110, 3,
        )
        .expect("active GPU job panel hover tooltip");
        let job_text = job_tip.lines.join("\n");
        assert!(job_text.contains("handle:   s77"), "{job_text}");
        assert!(job_text.contains("name:     panel-hover-job"), "{job_text}");
        assert!(job_text.contains("gpu time: 10m01s"), "{job_text}");
        assert!(job_text.contains("expected: 1d 1h23m01s"), "{job_text}");
        assert!(job_text.contains("PID:      4242"), "{job_text}");

        // Row 4 (panel row 3: colab-1 machine header) -> tooltip with detailed rented & left.
        let colab_tip = resolve_hover_tooltip_with_tabs(
            &s, false, &prefs, &frame, scrolled, rows, tab_bar_rows, 80, 4,
        )
        .expect("colab machine header hover tooltip");
        let colab_text = colab_tip.lines.join("\n");
        assert!(colab_text.contains("machine:  colab-1"), "{colab_text}");
        assert!(colab_text.contains("rented:   1h01m"), "{colab_text}");
        assert!(colab_text.contains("left:     1d 1h23m01s"), "{colab_text}");
    }
}
