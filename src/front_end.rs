//! What the admission front-ends share: their exit statuses, the cancel file that stops one while it waits,
//! and the hand-over to the program it admits, which keeps the front-end's pid.
use std::ffi::{CString, OsString};
use std::io::ErrorKind;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::unix::AsyncFd;
use tokio::io::Interest;

/// Poll interval used only when an inotify watch cannot be opened on the cancel file's parent directory.
const CANCEL_FALLBACK_POLL: Duration = Duration::from_millis(200);

pub const USAGE: u8 = 2;
/// An authority is unreachable or lacks a capability the front-end needs: an outage, never a verdict.
pub const UNAVAILABLE: u8 = 75;
/// The cancel file appeared while the front-end waited.
pub const CANCELLED: u8 = 125;
/// The admitted program could not be executed.
pub const NOT_EXECUTED: u8 = 127;
/// A told place was registered again untold after gpu-switch lost it.
pub const PLACE_LOST: u8 = 74;

/// How a front-end that holds a place ends when the place's session failed.
pub fn place_exit(error: &crate::lease::PlaceError) -> u8 {
    match error {
        crate::lease::PlaceError::Unavailable(_) => UNAVAILABLE,
        crate::lease::PlaceError::Interrupted(_) => CANCELLED,
        crate::lease::PlaceError::Lost | crate::lease::PlaceError::Revoked(_) => PLACE_LOST,
        crate::lease::PlaceError::Refused(_) => 1,
    }
}

/// The campaign's launch-stop marker: once it exists, a waiting front-end gives up.
pub struct CancelFile(Option<PathBuf>);
impl CancelFile {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self(path)
    }
    pub fn requested(&self) -> bool {
        self.0.as_ref().is_some_and(|path| path.exists())
    }
    /// Resolves once the cancel file exists. With no cancel file, never wakes; with one, watches its parent
    /// directory via Linux inotify so a waiting front-end takes zero periodic wakeups, falling back to polling
    /// only when the parent cannot be watched yet.
    pub async fn wait(&self) {
        let Some(path) = self.0.as_deref() else {
            return std::future::pending().await;
        };
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        loop {
            if path.exists() {
                return;
            }
            let Ok(watcher) = open_parent_watch(parent) else {
                tokio::time::sleep(CANCEL_FALLBACK_POLL).await;
                continue;
            };
            // Re-check after arming the watch so a file created between the check above and add_watch is not missed.
            if path.exists() {
                return;
            }
            loop {
                let Ok(mut ready) = watcher.readable().await else {
                    break;
                };
                let reopen = drain_inotify(watcher.get_ref().as_raw_fd(), || ready.clear_ready());
                if path.exists() {
                    return;
                }
                if reopen {
                    break;
                }
            }
        }
    }
}

fn open_parent_watch(parent: &Path) -> std::io::Result<AsyncFd<OwnedFd>> {
    // SAFETY: inotify_init1 with valid flags creates a new descriptor or returns -1.
    let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `raw` is a newly created file descriptor owned solely by this call.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let c_parent = CString::new(parent.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "parent path contains NUL"))?;
    let mask = libc::IN_CREATE
        | libc::IN_MOVED_TO
        | libc::IN_ATTRIB
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF
        | libc::IN_UNMOUNT;
    // SAFETY: `fd` is a valid inotify descriptor and `c_parent` is NUL-terminated.
    let wd = unsafe { libc::inotify_add_watch(fd.as_raw_fd(), c_parent.as_ptr(), mask) };
    if wd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a live, non-blocking inotify OwnedFd exclusively owned by the returned AsyncFd.
    Ok(unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }?)
}

/// Drains pending inotify events from `fd`; returns true if the watch was invalidated and must be re-opened.
fn drain_inotify(fd: i32, mut clear_ready: impl FnMut()) -> bool {
    const INVALIDATED: u32 =
        libc::IN_DELETE_SELF | libc::IN_MOVE_SELF | libc::IN_IGNORED | libc::IN_UNMOUNT;
    let mut buffer = [0u8; 4096];
    let mut reopen = false;
    loop {
        // SAFETY: reads into `buffer` within its length.
        let read = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), buffer.len()) };
        if read > 0 {
            let mut offset = 0usize;
            let end = read as usize;
            let header = std::mem::size_of::<libc::inotify_event>();
            while offset + header <= end {
                // SAFETY: `offset + header <= end <= buffer.len()`, unaligned read avoids alignment assumptions.
                let event = unsafe {
                    std::ptr::read_unaligned(buffer.as_ptr().add(offset).cast::<libc::inotify_event>())
                };
                if event.mask & INVALIDATED != 0 {
                    reopen = true;
                }
                offset = offset.saturating_add(header).saturating_add(event.len as usize);
            }
            continue;
        }
        if read == 0 {
            return true;
        }
        match std::io::Error::last_os_error().kind() {
            ErrorKind::WouldBlock => {
                clear_ready();
                return reopen;
            }
            ErrorKind::Interrupted => continue,
            _ => return true,
        }
    }
}

/// Where a front-end records the outage it exits `UNAVAILABLE` for, as its launcher asked: the generic
/// front-end output setting. A front-end given none records nothing; its stderr carries the reason either way.
pub struct OutageFile(Option<PathBuf>);
impl OutageFile {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self(path)
    }
    pub fn record(&self, outage: &crate::outage::Outage) -> Result<(), String> {
        self.0.as_deref().map_or(Ok(()), |path| outage.write(path))
    }
}

/// The outage a front-end records for a failed place session: gpu-switch's, when it was unavailable.
pub fn place_outage(error: &crate::lease::PlaceError) -> Option<crate::outage::Outage> {
    match error {
        crate::lease::PlaceError::Unavailable(reason) => Some(crate::outage::Outage::new(
            "gpu-switch",
            "preparation_wait",
            reason.clone(),
        )),
        crate::lease::PlaceError::Interrupted(_)
        | crate::lease::PlaceError::Lost
        | crate::lease::PlaceError::Revoked(_)
        | crate::lease::PlaceError::Refused(_) => None,
    }
}

/// Executes `argv` in this process, with `variables` set; returns only if that fails.
pub fn execute(argv: &[OsString], variables: &[(&str, &str)]) -> std::io::Error {
    std::process::Command::new(&argv[0])
        .args(&argv[1..])
        .envs(variables.iter().copied())
        .exec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[tokio::test]
    async fn cancel_file_wait_resolves_on_create_rename_and_deferred_parent() {
        let base = std::env::temp_dir().join(format!(
            "front-end-cancel-{}-{}",
            std::process::id(),
            crate::protocol::now_unix().to_bits()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // Direct creation in an existing parent wakes promptly via inotify.
        let direct = base.join("direct.cancel");
        let cancel = CancelFile::new(Some(direct.clone()));
        let creator = tokio::spawn({
            let direct = direct.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(80)).await;
                std::fs::write(&direct, b"{}").unwrap();
            }
        });
        let started = Instant::now();
        tokio::time::timeout(Duration::from_secs(2), cancel.wait())
            .await
            .expect("direct create wakes cancel");
        creator.await.unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));

        // Atomic rename into the watched directory wakes promptly too.
        let renamed = base.join("renamed.cancel");
        let staging = base.join("staging.tmp");
        std::fs::write(&staging, b"{}").unwrap();
        let cancel = CancelFile::new(Some(renamed.clone()));
        let mover = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            std::fs::rename(&staging, &renamed).unwrap();
        });
        tokio::time::timeout(Duration::from_secs(2), cancel.wait())
            .await
            .expect("rename wakes cancel");
        mover.await.unwrap();

        // Missing parent falls back cleanly until parent and file appear.
        let nested_dir = base.join("later");
        let nested = nested_dir.join("nested.cancel");
        let cancel = CancelFile::new(Some(nested.clone()));
        let deferred = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            std::fs::create_dir_all(&nested_dir).unwrap();
            std::fs::write(&nested, b"{}").unwrap();
        });
        tokio::time::timeout(Duration::from_secs(2), cancel.wait())
            .await
            .expect("deferred parent wakes cancel");
        deferred.await.unwrap();

        // No cancel file stays pending.
        let absent = CancelFile::new(None);
        assert!(tokio::time::timeout(Duration::from_millis(50), absent.wait()).await.is_err());

        std::fs::remove_dir_all(base).unwrap();
    }
}
