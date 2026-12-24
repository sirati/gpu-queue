//! Process heap tuning for long-lived queue services and viewers.
//!
//! glibc retains freed allocations inside per-thread malloc arenas at each arena's high-water mark
//! and dynamically grows its mmap threshold up to 32 MiB after large transient frees (such as
//! status snapshots or history reads). On a 32-core host, default multi-arena settings also create
//! dozens of 64 MiB virtual arenas. Configuring fixed thresholds and capping arena count keeps RSS,
//! swap, and virtual address space flat across long uptimes.

/// Configures glibc malloc arenas and thresholds. Must be called once at process startup before
/// spawning additional threads.
pub fn configure() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: mallopt only tunes glibc's allocator parameters, called before worker threads start.
    unsafe {
        // Map allocations >= 128 KiB directly with mmap/munmap so large transient JSON or history
        // buffers are returned to the OS immediately on drop instead of pinning arena high-water marks.
        libc::mallopt(libc::M_MMAP_THRESHOLD, 128 << 10);
        // Eagerly release freed space at the top of the main arena back to the kernel.
        libc::mallopt(libc::M_TRIM_THRESHOLD, 128 << 10);
        // Cap malloc arenas to 2 (default is 8 * cores) to prevent cross-thread fragmentation and
        // hundreds of MiB of retained virtual/anonymous arena pages.
        libc::mallopt(libc::M_ARENA_MAX, 2);
    }
}

/// Returns free heap pages in glibc arenas to the kernel; logs a line to stderr if at least 64 MiB
/// of anonymous resident memory was reclaimed.
pub fn trim_for(service: &str) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let own = std::process::id();
        let resident = || crate::procs::resident(own).map_or(0, |resident| resident.anonymous);
        let before = resident();
        // SAFETY: malloc_trim only releases free pages held by glibc's arenas.
        unsafe {
            libc::malloc_trim(0);
        }
        let returned = before.saturating_sub(resident());
        if returned >= 64 << 20 {
            eprintln!(
                "{service}: returned {} MiB of free heap to the system",
                returned >> 20
            );
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = service;
}

/// Backward-compatible trim helper for `compile-queue`.
pub fn trim() {
    trim_for("compile-queue");
}
