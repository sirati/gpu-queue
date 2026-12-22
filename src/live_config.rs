//! Persistent column configuration for `gpu-run status --live`: column order, visibility, and
//! per-column minimal/shorthand formatting. Stored as JSON in `$XDG_CONFIG_HOME/gpu-queue/live.json`
//! (fallback `$HOME/.config/gpu-queue/live.json`).
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Advisory flock guard on `<config>.lock` so concurrent `gpu-run status --live`
/// instances serialize read-modify-write updates to `live.json`.
struct FileLock(std::fs::File);

impl FileLock {
    fn lock(config_path: &Path, exclusive: bool) -> Result<Self, String> {
        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let lock_path = config_path.with_extension("json.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| format!("{}: {e}", lock_path.display()))?;
        let op = if exclusive {
            libc::LOCK_EX
        } else {
            libc::LOCK_SH
        };
        loop {
            // SAFETY: valid open file descriptor and standard POSIX flock flag.
            let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
            if rc == 0 {
                return Ok(Self(file));
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(format!("{}: flock failed: {err}", lock_path.display()));
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        // SAFETY: valid open file descriptor held by this guard.
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Parses a JSON array of column entries leniently, skipping any unknown future `ColId`
/// variants instead of discarding the entire `live.json` file.
fn parse_columns_lenient(val: &serde_json::Value) -> Vec<ColumnPref> {
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| serde_json::from_value::<ColumnPref>(item.clone()).ok())
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColId {
    Id,
    Queued,
    State,
    Pos,
    Mode,
    Device,
    Opsec,
    Vram,
    Ram,
    Prio,
    Category,
    Coop,
    Expect,
    Prep,
    Gpu,
    NoVram,
    NoUtil,
    Util,
    Power,
    Kind,
    Name,
    Subname,
    GitCommit,
    GitBranch,
    Agent,
    Subagent,
    MemCtrl,
    PowerLimited,
    HeatLimited,
    HwSlowdown,
    Shared,
}

impl ColId {
    pub const ALL: &'static [ColId] = &[
        ColId::Id,
        ColId::Queued,
        ColId::State,
        ColId::Pos,
        ColId::Mode,
        ColId::Device,
        ColId::Opsec,
        ColId::Vram,
        ColId::Ram,
        ColId::Prio,
        ColId::Category,
        ColId::Coop,
        ColId::Expect,
        ColId::Prep,
        ColId::Gpu,
        ColId::NoVram,
        ColId::NoUtil,
        ColId::Util,
        ColId::Power,
        ColId::Kind,
        ColId::Name,
        ColId::Subname,
        ColId::GitCommit,
        ColId::GitBranch,
        ColId::Agent,
        ColId::Subagent,
        ColId::MemCtrl,
        ColId::PowerLimited,
        ColId::HeatLimited,
        ColId::HwSlowdown,
        ColId::Shared,
    ];

    pub fn display_label(self) -> &'static str {
        match self {
            ColId::Id => "ID",
            ColId::Queued => "QUEUED",
            ColId::State => "STATE",
            ColId::Pos => "POS",
            ColId::Mode => "MODE",
            ColId::Device => "DEVICE",
            ColId::Opsec => "OPSEC",
            ColId::Vram => "VRAM",
            ColId::Ram => "RAM",
            ColId::Prio => "PRIO",
            ColId::Category => "CATEGORY",
            ColId::Coop => "COOP",
            ColId::Expect => "EXPECT",
            ColId::Prep => "PREP",
            ColId::Gpu => "GPU",
            ColId::NoVram => "NO-VRAM",
            ColId::NoUtil => "NO-UTIL",
            ColId::Util => "UTIL MEAN/P90",
            ColId::Power => "POWER MEAN/P90",
            ColId::Kind => "KIND",
            ColId::Name => "NAME",
            ColId::Subname => "CELL/ITER",
            ColId::GitCommit => "GIT",
            ColId::GitBranch => "BRANCH",
            ColId::Agent => "AGENT",
            ColId::Subagent => "SUBAGENT",
            ColId::MemCtrl => "MEM-CTRL MEAN/P90",
            ColId::PowerLimited => "POWER-LIMITED",
            ColId::HeatLimited => "HEAT-LIMITED",
            ColId::HwSlowdown => "HW-SLOWDOWN",
            ColId::Shared => "SHARED",
        }
    }

    pub fn short_title(self) -> &'static str {
        match self {
            ColId::Id => "ID",
            ColId::Queued => "WHEN",
            ColId::State => "STATE",
            ColId::Pos => "POS",
            ColId::Mode => "M",
            ColId::Device => "DEV",
            ColId::Opsec => "SEC",
            ColId::Vram => "VRAM",
            ColId::Ram => "RAM",
            ColId::Prio => "PRIO",
            ColId::Category => "CAT",
            ColId::Coop => "C",
            ColId::Expect => "EXP",
            ColId::Prep => "PREP",
            ColId::Gpu => "GPU",
            ColId::NoVram => "nVRAM",
            ColId::NoUtil => "nUTIL",
            ColId::Util => "UTIL",
            ColId::Power => "POWER",
            ColId::Kind => "KIND",
            ColId::Name => "NAME",
            ColId::Subname => "CELL",
            ColId::GitCommit => "GIT",
            ColId::GitBranch => "BRANCH",
            ColId::Agent => "AGENT",
            ColId::Subagent => "SUBAG",
            ColId::MemCtrl => "memctl",
            ColId::PowerLimited => "P-lim",
            ColId::HeatLimited => "H-lim",
            ColId::HwSlowdown => "HVslow",
            ColId::Shared => "SHRD",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnPref {
    pub id: ColId,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub short: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivePrefs {
    pub columns: Vec<ColumnPref>,
    /// User-saved named column layouts persisted in `live.json`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layouts: BTreeMap<String, Vec<ColumnPref>>,
}

impl Default for LivePrefs {
    fn default() -> Self {
        Self {
            columns: default_columns(),
            layouts: BTreeMap::new(),
        }
    }
}

pub fn default_columns() -> Vec<ColumnPref> {
    ColId::ALL
        .iter()
        .map(|&id| ColumnPref {
            id,
            enabled: true,
            short: false,
        })
        .collect()
}

pub fn reconcile_columns(columns: &mut Vec<ColumnPref>) {
    let mut seen = std::collections::HashSet::new();
    columns.retain(|c| seen.insert(c.id));
    let inherit_short = !columns.is_empty()
        && columns.iter().filter(|c| c.enabled).all(|c| c.short)
        && columns.iter().any(|c| c.enabled);
    for (idx, &id) in ColId::ALL.iter().enumerate() {
        if seen.insert(id) {
            let pref = ColumnPref {
                id,
                enabled: true,
                short: inherit_short,
            };
            // Insert newly added columns right after their nearest existing predecessor in
            // `ColId::ALL` (e.g. `Device` right after `Mode`) instead of pushing them off-screen.
            let insert_at = ColId::ALL[..idx]
                .iter()
                .rev()
                .find_map(|prev| columns.iter().position(|c| c.id == *prev).map(|pos| pos + 1));
            match insert_at {
                Some(pos) => columns.insert(pos, pref),
                None => columns.push(pref),
            }
        }
    }
    if !columns.iter().any(|c| c.enabled) {
        if let Some(first) = columns.first_mut() {
            first.enabled = true;
        }
    }
}

impl LivePrefs {
    /// Returns the default config file path: `$XDG_CONFIG_HOME/gpu-queue/live.json` or
    /// `$HOME/.config/gpu-queue/live.json`.
    ///
    /// Always returns `None` under `#[cfg(test)]` so unit tests can never touch the
    /// user's real config directory; tests must pass an explicit temporary path.
    pub fn default_path() -> Option<PathBuf> {
        #[cfg(test)]
        {
            None
        }
        #[cfg(not(test))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
                return Some(PathBuf::from(xdg).join("gpu-queue").join("live.json"));
            }
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".config").join("gpu-queue").join("live.json"))
        }
    }

    pub fn load() -> Self {
        Self::default_path()
            .and_then(|p| Self::load_from(&p).ok())
            .unwrap_or_default()
    }

    fn load_from_unlocked(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let raw: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let obj = raw
            .as_object()
            .ok_or_else(|| "live.json root must be a JSON object".to_string())?;
        let columns = obj
            .get("columns")
            .map(parse_columns_lenient)
            .unwrap_or_else(default_columns);
        let mut layouts = BTreeMap::new();
        if let Some(map) = obj.get("layouts").and_then(|v| v.as_object()) {
            for (name, val) in map {
                let mut cols = parse_columns_lenient(val);
                reconcile_columns(&mut cols);
                layouts.insert(name.clone(), cols);
            }
        }
        let mut prefs = Self { columns, layouts };
        prefs.reconcile();
        Ok(prefs)
    }

    pub fn load_from(path: &Path) -> Result<Self, String> {
        let _lock = FileLock::lock(path, false)?;
        Self::load_from_unlocked(path)
    }

    fn write_atomic_unlocked(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
        std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(())
    }

    pub fn save(&self) -> Result<PathBuf, String> {
        let path = Self::default_path()
            .ok_or_else(|| "cannot determine config directory (set HOME or XDG_CONFIG_HOME)".to_string())?;
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let _lock = FileLock::lock(path, true)?;
        self.write_atomic_unlocked(path)
    }

    /// Persists `self.columns` to `path` while preserving the latest named `layouts` on disk,
    /// then refreshes `self.layouts` from the merged file.
    pub fn persist_columns_to(&mut self, path: &Path) -> Result<(), String> {
        let _lock = FileLock::lock(path, true)?;
        let mut disk = if path.exists() {
            Self::load_from_unlocked(path)?
        } else {
            self.clone()
        };
        let mut cols = self.columns.clone();
        reconcile_columns(&mut cols);
        disk.columns = cols;
        disk.reconcile();
        disk.write_atomic_unlocked(path)?;
        self.layouts = disk.layouts;
        Ok(())
    }

    /// Saves `self.columns` under `name` into `path` (merging with any named layouts saved by
    /// other terminals), also updating the persisted current `columns` and refreshing `self.layouts`.
    pub fn persist_named_layout_to(&mut self, path: &Path, name: &str) -> Result<String, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("layout name must not be empty".into());
        }
        let _lock = FileLock::lock(path, true)?;
        let mut disk = if path.exists() {
            Self::load_from_unlocked(path)?
        } else {
            self.clone()
        };
        let mut cols = self.columns.clone();
        reconcile_columns(&mut cols);
        disk.columns = cols.clone();
        disk.layouts.insert(trimmed.to_string(), cols);
        disk.reconcile();
        disk.write_atomic_unlocked(path)?;
        self.layouts = disk.layouts;
        Ok(trimmed.to_string())
    }

    /// Deletes a named layout on `path` under lock and refreshes `self.layouts`.
    pub fn delete_named_layout_on_disk(&mut self, path: &Path, name: &str) -> Result<bool, String> {
        let _lock = FileLock::lock(path, true)?;
        let mut disk = if path.exists() {
            Self::load_from_unlocked(path)?
        } else {
            self.clone()
        };
        let removed = disk.layouts.remove(name).is_some();
        if removed {
            disk.write_atomic_unlocked(path)?;
        }
        self.layouts = disk.layouts;
        Ok(removed)
    }

    /// Reloads only `self.layouts` from `path` without altering `self.columns`.
    pub fn reload_layouts_from(&mut self, path: &Path) {
        if let Ok(disk) = Self::load_from(path) {
            self.layouts = disk.layouts;
        }
    }

    /// Deduplicates columns and appends any newly introduced `ColId` variants at the end.
    pub fn reconcile(&mut self) {
        reconcile_columns(&mut self.columns);
        for cols in self.layouts.values_mut() {
            reconcile_columns(cols);
        }
    }

    /// Saves the current column configuration under `name` (in memory, caller may persist with `save()`).
    pub fn save_named_layout(&mut self, name: &str) -> Result<String, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("layout name must not be empty".into());
        }
        let mut cols = self.columns.clone();
        reconcile_columns(&mut cols);
        self.layouts.insert(trimmed.to_string(), cols);
        Ok(trimmed.to_string())
    }

    /// Loads a saved named layout into `self.columns`.
    pub fn load_named_layout(&mut self, name: &str) -> bool {
        let Some(mut cols) = self.layouts.get(name).cloned() else {
            return false;
        };
        reconcile_columns(&mut cols);
        self.columns = cols;
        true
    }

    /// Deletes a saved named layout.
    pub fn delete_named_layout(&mut self, name: &str) -> bool {
        self.layouts.remove(name).is_some()
    }

    pub fn enabled_columns(&self) -> Vec<&ColumnPref> {
        self.columns.iter().filter(|c| c.enabled).collect()
    }

    pub fn all_short(&self) -> bool {
        let mut any = false;
        for c in &self.columns {
            if c.enabled {
                any = true;
                if !c.short {
                    return false;
                }
            }
        }
        any
    }

    pub fn toggle_all_short(&mut self) {
        let target = !self.all_short();
        for c in &mut self.columns {
            c.short = target;
        }
    }

    pub fn toggle_enabled(&mut self, index: usize) {
        if index >= self.columns.len() {
            return;
        }
        let enabled_count = self.columns.iter().filter(|c| c.enabled).count();
        if self.columns[index].enabled && enabled_count <= 1 {
            return;
        }
        self.columns[index].enabled = !self.columns[index].enabled;
    }

    pub fn toggle_short(&mut self, index: usize) {
        if let Some(col) = self.columns.get_mut(index) {
            col.short = !col.short;
        }
    }

    pub fn move_index(&mut self, from: usize, to: usize) {
        if from >= self.columns.len() || to >= self.columns.len() || from == to {
            return;
        }
        let item = self.columns.remove(from);
        self.columns.insert(to, item);
    }

    pub fn move_col_to(&mut self, dragged: ColId, target: ColId) -> bool {
        if dragged == target {
            return false;
        }
        let Some(from) = self.columns.iter().position(|c| c.id == dragged) else {
            return false;
        };
        let Some(to) = self.columns.iter().position(|c| c.id == target) else {
            return false;
        };
        let item = self.columns.remove(from);
        self.columns.insert(to, item);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_and_reorder_round_trip() {
        let dir = std::env::temp_dir().join(format!("gpu-queue-live-cfg-{}", std::process::id()));
        let path = dir.join("live.json");
        let mut prefs = LivePrefs::default();
        assert!(prefs.move_col_to(ColId::Vram, ColId::Id));
        assert_eq!(prefs.columns[0].id, ColId::Vram);
        prefs.toggle_short(0);
        assert!(prefs.columns[0].short);
        prefs.toggle_enabled(1);
        assert!(!prefs.columns[1].enabled);
        prefs.save_to(&path).unwrap();

        let loaded = LivePrefs::load_from(&path).unwrap();
        assert_eq!(loaded, prefs);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn toggle_all_short_flips_all_columns() {
        let mut prefs = LivePrefs::default();
        assert!(!prefs.all_short());
        prefs.toggle_all_short();
        assert!(prefs.all_short());
        assert!(prefs.columns.iter().all(|c| c.short));
        prefs.toggle_all_short();
        assert!(!prefs.all_short());
        assert!(prefs.columns.iter().all(|c| !c.short));
    }

    #[test]
    fn reconcile_appends_missing_columns() {
        let mut prefs = LivePrefs {
            columns: vec![ColumnPref {
                id: ColId::State,
                enabled: true,
                short: true,
            }],
            layouts: BTreeMap::new(),
        };
        prefs.reconcile();
        assert_eq!(prefs.columns.len(), ColId::ALL.len());
        assert_eq!(prefs.columns[0].id, ColId::State);
        assert!(prefs.columns[0].short);

        // Existing full pre-Device layout inserts `Device` right after `Mode` and inherits `short`.
        let mut legacy_cols: Vec<ColumnPref> = ColId::ALL
            .iter()
            .copied()
            .filter(|&id| id != ColId::Device)
            .map(|id| ColumnPref {
                id,
                enabled: true,
                short: true,
            })
            .collect();
        reconcile_columns(&mut legacy_cols);
        let mode_pos = legacy_cols.iter().position(|c| c.id == ColId::Mode).unwrap();
        assert_eq!(legacy_cols[mode_pos + 1].id, ColId::Device);
        assert!(legacy_cols[mode_pos + 1].enabled);
        assert!(legacy_cols[mode_pos + 1].short);
    }

    #[test]
    fn named_layouts_persist_and_load_independently_of_reset() {
        let dir = std::env::temp_dir().join(format!("gpu-queue-layouts-{}", std::process::id()));
        let path = dir.join("live.json");
        let mut prefs = LivePrefs::default();
        prefs.toggle_all_short();
        prefs.move_col_to(ColId::Agent, ColId::Id);
        prefs.save_named_layout("compact-agents").unwrap();
        prefs.save_to(&path).unwrap();

        let mut loaded = LivePrefs::load_from(&path).unwrap();
        loaded.columns = default_columns();
        assert_eq!(loaded.columns[0].id, ColId::Id);
        assert!(loaded.load_named_layout("compact-agents"));
        assert_eq!(loaded.columns[0].id, ColId::Agent);
        assert!(loaded.all_short());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("json.lock"));
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn default_path_is_disabled_in_tests_and_concurrent_saves_preserve_layouts() {
        // Unit tests must never touch the user's real $HOME / $XDG_CONFIG_HOME config file.
        assert!(LivePrefs::default_path().is_none());

        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-merge-{}",
            std::process::id()
        ));
        let path = dir.join("live.json");
        let _ = std::fs::remove_dir_all(&dir);

        // Instance A starts, then Instance B saves named layout "wide".
        let mut a = LivePrefs::default();
        let mut b = LivePrefs::default();
        b.toggle_all_short();
        b.persist_named_layout_to(&path, "wide").unwrap();

        // Instance A (which still has empty in-memory layouts) reorders a column and persists
        // its current columns; "wide" saved by Instance B MUST survive and be synced into A.
        assert!(a.move_col_to(ColId::Vram, ColId::Id));
        a.persist_columns_to(&path).unwrap();
        assert!(a.layouts.contains_key("wide"));

        let reloaded = LivePrefs::load_from(&path).unwrap();
        assert_eq!(reloaded.columns[0].id, ColId::Vram);
        assert!(reloaded.layouts.contains_key("wide"));

        // Unknown future ColId in live.json must not discard saved layouts.
        let mut raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        raw["columns"]
            .as_array_mut()
            .unwrap()
            .insert(0, serde_json::json!({"id": "future_unknown_col", "enabled": true, "short": true}));
        std::fs::write(&path, serde_json::to_string_pretty(&raw).unwrap()).unwrap();

        let resilient = LivePrefs::load_from(&path).unwrap();
        assert_eq!(resilient.columns[0].id, ColId::Vram);
        assert!(resilient.layouts.contains_key("wide"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
