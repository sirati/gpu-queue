//! The finished jobs on disk. Every `history_interval_secs` at most (10 s), each job that finished since is appended
//! once, as its owner's status shows it (its outcome, timing and telemetry figures, no per-sample data), to its side's
//! file of the day it finished, `history/<side>/<YYYY-MM-DD>.jsonl` beside the state; memory then keeps only the
//! `finished_kept` jobs that finished last (200). A query for a job memory no longer holds reads it back from here.
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::config::secs;
use super::daemon::Daemon;
use super::state::{Side, State};
use super::view;
use crate::protocol::OwnJob;

/// One line of the history: a finished job of `side`.
#[derive(Serialize, Deserialize)]
struct Line {
    side: Side,
    job: OwnJob,
}

pub struct History {
    directory: PathBuf,
}

impl History {
    /// The history under `base`, the state's directory.
    pub fn open(base: &Path) -> Result<History, String> {
        let directory = base.join("history");
        std::fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        Ok(History { directory })
    }

    fn side_directory(&self, side: Side) -> PathBuf {
        self.directory.join(match side {
            Side::Host(uid) => format!("host-{uid}"),
            Side::Container => "container".into(),
        })
    }

    /// The file of `side` that holds a job finished at `finished_at`.
    fn file(&self, side: Side, finished_at: Option<f64>) -> PathBuf {
        let day = finished_at
            .and_then(crate::local_time::at)
            .map_or_else(|| "undated".into(), |at| format!("{:04}-{:02}-{:02}", at.year, at.month, at.day));
        self.side_directory(side).join(format!("{day}.jsonl"))
    }

    /// Appends `jobs`, each to its file: one write and one sync per file.
    pub fn append(&self, jobs: Vec<(Side, OwnJob)>) -> Result<(), String> {
        let mut files: std::collections::BTreeMap<PathBuf, Vec<u8>> = Default::default();
        for (side, job) in jobs {
            let lines = files.entry(self.file(side, job.finished_at)).or_default();
            lines.extend(serde_json::to_vec(&Line { side, job }).map_err(|e| e.to_string())?);
            lines.push(b'\n');
        }
        for (path, lines) in files {
            let written = || -> std::io::Result<()> {
                let directory = path.parent().expect("a side's directory");
                std::fs::create_dir_all(directory)?;
                let created = !path.exists();
                let mut file = std::fs::OpenOptions::new().append(true).create(true).open(&path)?;
                file.write_all(&lines)?;
                file.sync_data()?;
                match created {
                    true => std::fs::File::open(directory)?.sync_all(),
                    false => Ok(()),
                }
            };
            written().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    }

    /// The files of `side`, the latest day first.
    fn files(&self, side: Side) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(self.side_directory(side))
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "jsonl"))
            .collect();
        files.sort_by(|a, b| b.cmp(a));
        files
    }

    /// The jobs of `side` in the history that `keep` keeps, the last written first, until `enough` says so.
    /// Reads each file backwards in bounded 64 KiB chunks so large daily history logs never spike daemon RAM.
    fn read(&self, side: Side, keep: impl Fn(&str) -> bool, enough: impl Fn(usize) -> bool) -> Vec<OwnJob> {
        let mut found = Vec::new();
        for path in self.files(side) {
            let Ok(mut file) = std::fs::File::open(&path) else { continue };
            let done = for_each_line_rev(&mut file, |line| {
                if keep(line) {
                    if let Ok(parsed) = serde_json::from_str::<Line>(line) {
                        found.push(parsed.job);
                        if enough(found.len()) {
                            return true;
                        }
                    }
                }
                false
            });
            if done {
                return found;
            }
        }
        found
    }

    /// The job `id` of `side`, if the history holds it.
    pub fn find(&self, side: Side, id: u64) -> Option<OwnJob> {
        let named = format!("\"id\":{id},");
        self.read(side, |line| line.contains(&named), |found| found > 0)
            .into_iter()
            .find(|job| job.id == id)
    }

    /// The last `limit` jobs of `side` the history holds, the last written first.
    pub fn recent(&self, side: Side, limit: usize) -> Vec<OwnJob> {
        self.read(side, |_| true, |found| found >= limit)
    }
}

struct PendingHistory {
    lines: Vec<(Side, OwnJob)>,
    archived_jobs: Vec<(Side, u64)>,
    archived_receipts: Vec<(Side, u64, usize)>,
}

/// The finished jobs and turn receipts not yet in the history, as their owners' status shows them,
/// in the order they finished.
fn unwritten(s: &State) -> PendingHistory {
    let mut lines: Vec<(Side, OwnJob)> = Vec::new();
    let mut archived_jobs: Vec<(Side, u64)> = Vec::new();
    let mut archived_receipts: Vec<(Side, u64, usize)> = Vec::new();
    for (side, sj) in &s.sides {
        for job in sj.jobs.values() {
            let writing_terminal = job.state.is_terminal() && !job.archived;
            let has_new_receipts = job.archived_receipts < job.turn_receipts.len();
            if !writing_terminal && !has_new_receipts {
                continue;
            }
            let base = view::own_job_of(s, *side, job);
            if has_new_receipts {
                for receipt in &job.turn_receipts[job.archived_receipts..] {
                    if writing_terminal && job.state == receipt.state && receipt.run == job.runs {
                        continue;
                    }
                    lines.push((*side, crate::status_view::receipt_own_job(&base, receipt)));
                }
                archived_receipts.push((*side, job.id, job.turn_receipts.len()));
            }
            if writing_terminal {
                lines.push((*side, base));
                archived_jobs.push((*side, job.id));
            }
        }
    }
    lines.sort_by(|(_, a), (_, b)| {
        a.finished_at
            .unwrap_or(0.0)
            .total_cmp(&b.finished_at.unwrap_or(0.0))
            .then(a.id.cmp(&b.id))
            .then(a.runs.cmp(&b.runs))
    });
    PendingHistory {
        lines,
        archived_jobs,
        archived_receipts,
    }
}

/// Maximum age (24 h) and cap for keeping recently yielded cooperative or preempted jobs in memory
/// across bursts of unrelated finished jobs so a returning slice or rerun can continue under the
/// same task ID (and preserve queue order on preemption).
const YIELDED_COOP_KEEP_SECS: f64 = 86_400.0;
const YIELDED_COOP_KEEP_MAX: usize = 64;

/// The written jobs leave memory but for the `kept` of each side that finished last (plus recently
/// yielded cooperative and preempted jobs that may return for their next turn).
fn written(s: &mut State, pending: &PendingHistory, kept: usize) {
    for &(side, id) in &pending.archived_jobs {
        if let Some(kept) = s.job_mut(side, id) {
            if kept.state.is_terminal() {
                kept.archived = true;
            }
        }
    }
    for &(side, id, count) in &pending.archived_receipts {
        if let Some(kept) = s.job_mut(side, id) {
            kept.archived_receipts = kept.archived_receipts.max(count);
        }
    }
    let now = crate::protocol::now_unix();
    for sj in s.sides.values_mut() {
        let mut continuable: Vec<(f64, u64)> = sj
            .jobs
            .values()
            .filter(|job| {
                ((job.state == crate::protocol::JobState::Yielded && job.spec.cooperative)
                    || job.state == crate::protocol::JobState::Preempted)
                    && job
                        .finished_at
                        .is_some_and(|at| now - at <= YIELDED_COOP_KEEP_SECS)
            })
            .map(|job| (job.finished_at.unwrap_or(0.0), job.id))
            .collect();
        continuable.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        let protected: std::collections::HashSet<u64> = continuable
            .into_iter()
            .take(YIELDED_COOP_KEEP_MAX)
            .map(|(_, id)| id)
            .collect();

        let mut finished: Vec<(f64, u64)> = sj
            .jobs
            .values()
            .filter(|job| job.state.is_terminal() && !protected.contains(&job.id))
            .map(|job| (job.finished_at.unwrap_or(0.0), job.id))
            .collect();
        finished.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let earlier = finished.len().saturating_sub(kept);
        for (_, id) in &finished[..earlier] {
            if sj.jobs.get(id).is_some_and(|job| job.archived && job.state.is_terminal()) {
                sj.jobs.remove(id);
            }
        }
    }
}

/// One pass: the finished jobs and turn receipts not yet written go to the history, then memory keeps
/// what `written` keeps. A failed write keeps them in memory for the next pass.
pub fn archive(d: &Daemon) {
    let pending = d.with(|s| unwritten(s));
    if pending.lines.is_empty() {
        return;
    }
    match d.history.append(pending.lines.clone()) {
        Ok(()) => d.update(|s| written(s, &pending, d.config.finished_kept)),
        Err(error) => eprintln!("gpu-switch: finished jobs stay in memory: the history cannot be written: {error}"),
    }
}

/// The one task that archives finished jobs while gpu-switch serves. `finish` stops it and waits
/// until any pass in flight has marked its appended jobs archived, so the final save never records
/// a job as unarchived after it was written to history.
pub(crate) struct Archiver {
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl Archiver {
    pub(crate) fn spawn(d: Arc<Daemon>) -> Archiver {
        let (stop, stopped) = tokio::sync::oneshot::channel();
        Archiver { stop, task: tokio::spawn(run(d, stopped)) }
    }

    pub(crate) async fn finish(self) {
        let _ = self.stop.send(());
        let _ = self.task.await;
    }
}

/// Archives every `history_interval_secs`, until stopped or the daemon is dropped.
/// Also trims free glibc arena pages once per minute so heap RSS stays flat across long uptimes.
async fn run(d: Arc<Daemon>, mut stopped: tokio::sync::oneshot::Receiver<()>) {
    let mut period = tokio::time::interval(secs(d.config.history_interval_secs));
    period.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut last_trim = Instant::now();
    loop {
        tokio::select! {
            biased;
            _ = &mut stopped => return,
            _ = period.tick() => {}
        }
        let pass = d.clone();
        let do_trim = last_trim.elapsed() >= Duration::from_secs(60);
        if do_trim {
            last_trim = Instant::now();
        }
        if tokio::task::spawn_blocking(move || {
            archive(&pass);
            if do_trim {
                crate::heap::trim_for("gpu-switch");
            }
        })
        .await
        .is_err()
        {
            return;
        }
    }
}

/// Visits lines of `file` from last to first in bounded 64 KiB chunks. Stops early and returns `true`
/// if `visit` returns `true`.
fn for_each_line_rev(file: &mut std::fs::File, mut visit: impl FnMut(&str) -> bool) -> bool {
    const CHUNK_SIZE: usize = 64 * 1024;
    let Ok(mut pos) = file.seek(SeekFrom::End(0)) else {
        return false;
    };
    if pos == 0 {
        return false;
    }
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut carry: Vec<u8> = Vec::new();
    let mut at_eof = true;
    while pos > 0 {
        let to_read = (pos as usize).min(CHUNK_SIZE);
        pos -= to_read as u64;
        if file.seek(SeekFrom::Start(pos)).is_err() {
            return false;
        }
        if file.read_exact(&mut buf[..to_read]).is_err() {
            return false;
        }
        let mut combined = Vec::with_capacity(to_read + carry.len());
        combined.extend_from_slice(&buf[..to_read]);
        combined.extend_from_slice(&carry);
        carry.clear();

        let mut slice = combined.as_slice();
        if at_eof {
            at_eof = false;
            if slice.ends_with(b"\n") {
                slice = &slice[..slice.len() - 1];
            }
        }
        while let Some(nl) = slice.iter().rposition(|&b| b == b'\n') {
            let mut raw = &slice[nl + 1..];
            if raw.ends_with(b"\r") {
                raw = &raw[..raw.len() - 1];
            }
            if let Ok(line) = std::str::from_utf8(raw) {
                if visit(line) {
                    return true;
                }
            }
            slice = &slice[..nl];
        }
        carry.extend_from_slice(slice);
    }
    if !carry.is_empty() {
        let mut raw = carry.as_slice();
        if raw.ends_with(b"\r") {
            raw = &raw[..raw.len() - 1];
        }
        if let Ok(line) = std::str::from_utf8(raw) {
            if visit(line) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::own;
    use crate::protocol::JobState;

    fn finished(id: u64, at: f64) -> OwnJob {
        let mut job = own(id, JobState::Done);
        job.finished_at = Some(at);
        job.exit_code = Some(0);
        job
    }

    /// Q-H1: each job lands in its side's file of the day it finished; a job is found by its id alone (never by a
    /// pid of the same digits) and only on its own side; the recent ones come the last written first, across days.
    #[test]
    fn finished_jobs_are_written_by_side_and_day_and_read_back() {
        let directory = std::env::temp_dir().join(format!("gpu-switch-history-{}", std::process::id()));
        let history = History::open(&directory).unwrap();
        let day = 86_400.0;
        let mut pid_alike = finished(3, 1_800_000_000.0 + day);
        pid_alike.pid = Some(7);
        history
            .append(vec![
                (Side::Host(1000), finished(7, 1_800_000_000.0)),
                (Side::Host(1000), finished(8, 1_800_000_000.0 + 10.0)),
                (Side::Container, finished(7, 1_800_000_000.0)),
                (Side::Host(1000), pid_alike),
            ])
            .unwrap();
        let files = history.files(Side::Host(1000));
        assert_eq!(files.len(), 2, "(a) one file a day: {files:?}");
        assert_eq!(history.find(Side::Host(1000), 7).map(|job| job.finished_at), Some(Some(1_800_000_000.0)), "(b)");
        assert!(history.find(Side::Host(1000), 9).is_none(), "(b) no such job");
        assert!(history.find(Side::Host(2000), 7).is_none(), "(c) another side's history is not read");
        let ids: Vec<u64> = history.recent(Side::Host(1000), 10).iter().map(|job| job.id).collect();
        assert_eq!(ids, [3, 8, 7], "(d) the last written first, across days");
        assert_eq!(history.recent(Side::Host(1000), 2).len(), 2, "(d) as many as asked");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn reverse_chunk_reader_handles_multi_chunk_crlf_and_no_trailing_newline() {
        let dir = std::env::temp_dir().join(format!("gpu-switch-rev-chunk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("multi.jsonl");

        // Build > 140 KiB of lines (spans 3 x 64 KiB chunks) with mixed LF, CRLF, UTF-8, and no final LF.
        let mut expected = Vec::new();
        let mut raw = String::new();
        for i in 0..1600 {
            let line = format!("line-{i:04}-héllo-{}", "x".repeat(80));
            raw.push_str(&line);
            if i == 1599 {
                // intentionally no trailing newline
            } else if i % 7 == 0 {
                raw.push_str("\r\n");
            } else {
                raw.push('\n');
            }
            expected.push(line);
        }
        assert!(raw.len() > 140 * 1024);
        std::fs::write(&path, &raw).unwrap();

        let mut file = std::fs::File::open(&path).unwrap();
        let mut got = Vec::new();
        for_each_line_rev(&mut file, |line| {
            got.push(line.to_string());
            false
        });
        expected.reverse();
        assert_eq!(got, expected);

        // Early-stop after 5 lines.
        let mut first5 = Vec::new();
        assert!(for_each_line_rev(&mut file, |line| {
            first5.push(line.to_string());
            first5.len() == 5
        }));
        assert_eq!(first5, expected[..5]);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
