//! A refreshing, scrollable full-screen view of a page of text lines: fixed lines that stay in view over scrolled
//! lines that fill the rest of the screen. The caller supplies the page; this module owns the terminal: raw input,
//! the alternate screen, no autowrap, all restored on every way out. Each line stays one row (cut at the window,
//! never wrapped); up/down scroll the scrolled lines by a row, PgUp/PgDn by a screenful, Home/End jump to their
//! start or end, left/right scroll every line by a few columns; q, Esc or Ctrl-C quits, and so do SIGTERM, SIGHUP
//! and SIGINT. The page is made on a thread of its own every `refresh`, so a slow source never holds up keys or
//! signals; a key only redraws it. ratatui paints each frame, writing only the cells that changed since the last.
//! A terminal that hangs up or fails a read or a write ends the view with an error.
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::mem::ManuallyDrop;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::Style;
use ratatui::text::{Line, Text};
use ratatui::widgets::Paragraph;
use ratatui::Terminal;

use crate::cells;

/// Columns one horizontal arrow press moves.
const COLUMN_STEP: usize = 8;

/// Bytes an escape sequence may take before it counts as garbled.
const SEQUENCE_MAX: usize = 32;

/// How long an escape waits for the rest of its sequence before it counts as the Esc key.
const ESCAPE_WAIT: Duration = Duration::from_millis(50);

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Home,
    End,
    Quit,
}

/// The front of the terminal's bytes: a key or ignored bytes and their length, or the rest, which starts no
/// complete key (nothing, or an escape sequence the next read may complete).
enum Token {
    Read(Option<Key>, usize),
    Rest,
}

fn token(bytes: &[u8]) -> Token {
    match bytes {
        [] | [0x1b] | [0x1b, b'O'] => Token::Rest,
        [0x1b, b'[', rest @ ..] => control(rest),
        [0x1b, b'O', last, ..] => Token::Read(cursor(*last), 3),
        [0x1b, ..] | [b'q' | b'Q' | 0x03, ..] => Token::Read(Some(Key::Quit), 1),
        [_, ..] => Token::Read(None, 1),
    }
}

/// A control sequence after its `ESC [`: parameter and intermediate bytes, then one final byte.
fn control(rest: &[u8]) -> Token {
    match rest.iter().position(|b| !(0x20..=0x3f).contains(b)) {
        Some(at) if (0x40..=0x7e).contains(&rest[at]) => {
            Token::Read(control_key(&rest[..at], rest[at]), at + 3)
        }
        Some(_) => Token::Read(None, 2),
        None if rest.len() < SEQUENCE_MAX => Token::Rest,
        None => Token::Read(None, 2),
    }
}

fn control_key(parameters: &[u8], last: u8) -> Option<Key> {
    match (parameters, last) {
        (b"", last) => cursor(last),
        (b"5", b'~') => Some(Key::PageUp),
        (b"6", b'~') => Some(Key::PageDown),
        (b"1" | b"7", b'~') => Some(Key::Home),
        (b"4" | b"8", b'~') => Some(Key::End),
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

/// What the view shows: `fixed` lines that stay in view, over `scrolled` lines under them.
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
    fn rows(&self, rows: usize) -> (usize, usize) {
        let body = rows.saturating_sub(1);
        let fixed = self.fixed.len().min(body);
        (fixed, body - fixed)
    }
}

/// The part of the page in view: the first scrolled row shown, and the first column of every line.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Window {
    pub top: usize,
    pub left: usize,
}

impl Window {
    /// After `key`, kept inside `page` for `rows` scrolled rows by `columns`.
    pub fn moved(self, key: Key, page: &Page, rows: usize, columns: usize) -> Window {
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
            Key::Quit => self,
        };
        moved.within(page, rows, columns)
    }

    /// Kept inside `page` for `rows` scrolled rows by `columns`.
    pub fn within(self, page: &Page, rows: usize, columns: usize) -> Window {
        Window {
            top: self.top.min(page.scrolled.len().saturating_sub(rows)),
            left: self.left.min(page.widest().saturating_sub(columns)),
        }
    }

    /// The scroll offsets ratatui takes: rows, then columns.
    fn offset(self) -> (u16, u16) {
        let cells = |value: usize| u16::try_from(value).unwrap_or(u16::MAX);
        (cells(self.top), cells(self.left))
    }
}

/// What came within a wait.
#[derive(Debug, PartialEq)]
enum Input {
    /// What the terminal sent.
    Bytes(Vec<u8>),
    /// New lines are made.
    Refreshed,
    /// The wait ran out with nothing sent.
    Quiet,
    /// A signal (a resize, a stop) cut the wait short.
    Interrupted,
}

/// Delivers pushed pages to the live view from a producer thread. Returns `false` once the view has closed.
pub struct FrameSink {
    made: mpsc::Sender<Page>,
    wake: UnixStream,
}

impl FrameSink {
    pub fn send(&self, page: Page) -> bool {
        if self.made.send(page).is_err() {
            return false;
        }
        let _ = (&self.wake).write_all(&[0]);
        true
    }
}

/// The pages, produced on a thread of their own; each new one is announced by a byte on
/// `woken`. The thread runs with the view's signals blocked, so they reach the input thread's wait.
struct Frames {
    frames: mpsc::Receiver<Page>,
    woken: UnixStream,
}

impl Frames {
    fn start(refresh: Duration, mut frame: impl FnMut() -> Page + Send + 'static) -> Result<Frames, String> {
        Self::stream(move |sink| loop {
            let began = Instant::now();
            if !sink.send(frame()) {
                return;
            }
            thread::sleep(refresh.saturating_sub(began.elapsed()));
        })
    }

    fn stream(produce: impl FnOnce(FrameSink) + Send + 'static) -> Result<Frames, String> {
        let (wake, woken) = UnixStream::pair().map_err(|e| format!("live view: {e}"))?;
        woken
            .set_nonblocking(true)
            .map_err(|e| format!("live view: {e}"))?;
        let (made, frames) = mpsc::channel();
        let blocked = Blocked::signals(&handlers().map(|(signal, _)| signal));
        let started = thread::Builder::new()
            .name("live-frames".into())
            .spawn(move || produce(FrameSink { made, wake }));
        drop(blocked);
        started.map_err(|e| format!("live view: {e}"))?;
        Ok(Frames { frames, woken })
    }

    /// The newest page made since the last call, if any; a thread that stopped making them is an error.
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

/// A failed wait or read: a signal or a spurious wakeup only ends the wait, anything else the view.
fn interrupted(error: std::io::Error) -> Result<Input, String> {
    match error.kind() {
        ErrorKind::Interrupted | ErrorKind::WouldBlock => Ok(Input::Interrupted),
        _ => Err(format!("terminal: {error}")),
    }
}

/// The terminal's output. A write waits for the terminal, but a stopping signal ends one that waits on a
/// terminal that stopped reading, so a stop never waits on it.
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

/// The terminal in raw mode on the alternate screen, with the view's signal handlers; all restored when
/// dropped. ratatui's terminal is never dropped: its drop would show the cursor through a write that waits on
/// the terminal, which leaving must not; the screen's own restore shows it.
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
        // Writes nothing yet: it only learns the terminal's size.
        let terminal = Terminal::new(CrosstermBackend::new(BufWriter::new(Output)))
            .map_err(|e| format!("terminal: {e}"))?;
        // The guard exists before anything changes, so every way out from here restores the terminal.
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
            // SAFETY: both handlers only store to an atomic or do nothing, and poll returns on either; the
            // whole previous action is kept to be put back.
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
        written(Output.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?7l"))?;
        Ok(screen)
    }

    /// Rows and columns of the terminal now.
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

    /// What the terminal sends, or that new lines are made (`woken`), within `wait`. A hangup, an end of
    /// input or a failed read is an error.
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
        let mut bytes = [0u8; 64];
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

    /// The page in `window`, each line printable: the fixed lines, the scrolled ones under them, over the status
    /// line in reverse video.
    fn draw(&mut self, page: &Page, window: Window, status: &str) -> Result<(), String> {
        let text = |lines: &[String]| Text::from_iter(lines.iter().map(|line| Line::raw(cells::printable(line))));
        let (fixed, scrolled) = (text(&page.fixed), text(&page.scrolled));
        let status = cells::printable(status);
        let (top, left) = window.offset();
        let drawn = self.terminal.draw(|frame| {
            let (fixed_rows, _) = page.rows(usize::from(frame.area().height));
            let [head, body, bar] = Layout::vertical([
                Constraint::Length(u16::try_from(fixed_rows).unwrap_or(u16::MAX)),
                Constraint::Fill(1),
                Constraint::Length(1),
            ])
            .areas(frame.area());
            frame.render_widget(Paragraph::new(fixed).scroll((0, left)), head);
            frame.render_widget(Paragraph::new(scrolled).scroll((top, left)), body);
            frame.render_widget(Paragraph::new(status).style(Style::new().reversed()), bar);
        });
        written(drawn.map(|_| ()))
    }
}

fn stopping() -> bool {
    STOP.load(Ordering::Relaxed)
}

/// A write to the terminal through `Output`: one that a stop cut short leaves the rest unwritten, so a stop
/// never waits on a terminal that stopped reading.
fn written(write: std::io::Result<()>) -> Result<(), String> {
    match (write, stopping()) {
        (Ok(()), _) | (Err(_), true) => Ok(()),
        (Err(error), false) => Err(format!("terminal: {error}")),
    }
}

impl Drop for Screen {
    /// The terminal's attributes first, at once rather than after pending output drains, so a terminal that
    /// stopped reading cannot keep them raw; then the signal handlers; then the screen, in one write through a
    /// non-blocking open of the terminal of its own, which a full terminal or another writer refuses at once
    /// instead of making leaving wait.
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
        let _ = terminal.and_then(|mut terminal| terminal.write(b"\x1b[?7h\x1b[?25h\x1b[?1049l"));
    }
}

extern "C" fn resized(_: libc::c_int) {}

extern "C" fn stopped(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Shows `frame()` until the viewer quits, made anew every `refresh`.
pub fn run(refresh: Duration, frame: impl FnMut() -> Page + Send + 'static) -> Result<(), String> {
    let frames = Frames::start(refresh, frame)?;
    drive(refresh, frames)
}

/// Shows pages pushed into `FrameSink` until the viewer quits.
pub fn stream(
    wake_poll: Duration,
    produce: impl FnOnce(FrameSink) + Send + 'static,
) -> Result<(), String> {
    let frames = Frames::stream(produce)?;
    drive(wake_poll, frames)
}

fn drive(refresh: Duration, frames: Frames) -> Result<(), String> {
    let mut screen = Screen::enter()?;
    let mut window = Window::default();
    let mut page = Page::default();
    let mut pending: Vec<u8> = Vec::new();
    let mut last_size = (0, 0);
    let mut dirty = true;
    while !STOP.load(Ordering::Relaxed) {
        let (rows, columns) = screen.size();
        if (rows, columns) != last_size {
            last_size = (rows, columns);
            dirty = true;
        }
        let (_, height) = page.rows(rows);
        let bounded = window.within(&page, height, columns);
        if bounded != window {
            window = bounded;
            dirty = true;
        }
        if dirty {
            let status = format!(
                " q quit  \u{2191}\u{2193} PgUp PgDn Home End rows  \u{2190}\u{2192} columns   rows {}-{} of {}, column {}",
                window.top + 1,
                (window.top + height).min(page.scrolled.len()),
                page.scrolled.len(),
                window.left + 1
            );
            screen.draw(&page, window, &status)?;
            dirty = false;
        }
        let wait = match pending.is_empty() {
            true => refresh,
            false => ESCAPE_WAIT,
        };
        let pressed = match (screen.read(wait, &frames.woken)?, pending.is_empty()) {
            (Input::Bytes(bytes), _) => {
                pending.extend(bytes);
                let (pressed, rest) = keys(&pending);
                pending = rest.to_vec();
                pressed
            }
            (Input::Refreshed, _) => {
                if let Some(next) = frames.newest()? {
                    if next != page {
                        page = next;
                        dirty = true;
                    }
                }
                Vec::new()
            }
            // An escape nothing followed within the wait is the Esc key.
            (Input::Quiet, false) => vec![Key::Quit],
            (Input::Quiet, true) => Vec::new(),
            (Input::Interrupted, _) => {
                dirty = true;
                Vec::new()
            }
        };
        if pressed.contains(&Key::Quit) {
            return Ok(());
        }
        let next_window = pressed
            .into_iter()
            .fold(window, |window, key| window.moved(key, &page, height, columns));
        if next_window != window {
            window = next_window;
            dirty = true;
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
        assert_eq!(keys(b"x\x1b[Zq\x1b[1;5A"), (vec![Key::Quit], none));
        assert_eq!(keys(b"\x03\x1bx"), (vec![Key::Quit, Key::Quit], none));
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

    /// Waits until `woken` announces lines, at most five seconds.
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
            Page { fixed: Vec::new(), scrolled: vec![made.to_string()] }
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
        Page { fixed: Vec::new(), scrolled: lines }
    }

    #[test]
    fn the_window_counts_display_columns() {
        let lines = scrolled(vec!["显卡显卡".to_string(), "a\tb".to_string()]);
        assert_eq!(Window { top: 0, left: 9 }.within(&lines, 2, 4).left, 4);
        assert_eq!(Window { top: 7, left: 9 }.offset(), (7, 9));
    }

    /// The fixed lines stay in view: the scrolled ones fill the rest of the screen, the window scrolls only them,
    /// and a wide fixed line still lets every line scroll sideways.
    #[test]
    fn the_scrolled_lines_fill_the_screen_under_the_fixed_ones() {
        let page = Page {
            fixed: vec!["GPU".into(), "ID  NAME".into(), "x".repeat(30)],
            scrolled: (0..20).map(|n| n.to_string()).collect(),
        };
        assert_eq!(page.rows(10), (3, 6), "(a) the status line takes one row, the fixed lines three");
        assert_eq!(page.rows(3), (2, 0), "(b) a short screen shows what fixed lines fit");
        let (_, rows) = page.rows(10);
        assert_eq!(Window::default().moved(Key::End, &page, rows, 12), Window { top: 14, left: 0 }, "(c)");
        assert_eq!(Window::default().moved(Key::PageDown, &page, rows, 12).top, 6, "(d) a screenful of rows");
        assert_eq!(Window::default().moved(Key::Right, &page, rows, 12).left, 8, "(e) the fixed line is wider");
    }

    #[test]
    fn the_window_scrolls_within_the_lines_and_never_wraps_them() {
        let lines = scrolled(
            (0..10)
                .map(|n| format!("line {n} {}", "x".repeat(n * 4)))
                .collect(),
        );
        let window =
            Window::default()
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
}
