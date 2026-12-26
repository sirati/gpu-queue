//! Persistent column configuration for `gpu-run status --live`: column order, visibility, and
//! per-column minimal/shorthand formatting. Stored as JSON in `$XDG_CONFIG_HOME/gpu-queue/live.json`
//! (fallback `$HOME/.config/gpu-queue/live.json`).
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::ffi::OsStr;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn lock_path_for(config_path: &Path) -> PathBuf {
    if config_path.extension() == Some(OsStr::new("json")) {
        config_path.with_extension("json.lock")
    } else {
        let mut os = config_path.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }
}

fn file_stamp(path: &Path) -> Option<(u64, u32, u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some((mtime.as_secs(), mtime.subsec_nanos(), meta.len(), meta.ino()))
}

/// Advisory flock guard on `<config>.lock` so concurrent `gpu-run status --live`
/// instances serialize read-modify-write updates to `live.json`.
struct FileLock(std::fs::File);

impl FileLock {
    fn lock(config_path: &Path, exclusive: bool) -> Result<Self, String> {
        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let lock_path = lock_path_for(config_path);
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

/// Serializes `cols` into a JSON array while preserving any unknown future `ColId` entries
/// already present in `existing_raw` so an older binary never strips newer columns from disk.
fn merge_columns_json(
    existing_raw: Option<&serde_json::Value>,
    cols: &[ColumnPref],
) -> Result<serde_json::Value, String> {
    let mut out: Vec<serde_json::Value> = cols
        .iter()
        .map(|c| serde_json::to_value(c).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if let Some(arr) = existing_raw.and_then(|v| v.as_array()) {
        let mut seen_unknown = HashSet::new();
        for (orig_idx, item) in arr.iter().enumerate() {
            if serde_json::from_value::<ColumnPref>(item.clone()).is_err() {
                if let Some(id_str) = item.get("id").and_then(|v| v.as_str()) {
                    if seen_unknown.insert(id_str.to_string()) {
                        let pos = orig_idx.min(out.len());
                        out.insert(pos, item.clone());
                    }
                }
            }
        }
    }
    Ok(serde_json::Value::Array(out))
}

/// Metadata snapshot of `live.json` on disk used to detect concurrent updates from other terminals.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DiskMeta {
    pub revision: u64,
    pub active_layout: Option<String>,
    /// `(modified_secs, modified_nanos, len, ino)` of `live.json` when last read or written.
    pub file_stamp: Option<(u64, u32, u64, u64)>,
}

/// `LivePrefs` paired with the on-disk metadata observed when loading `live.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedLivePrefs {
    pub prefs: LivePrefs,
    pub meta: DiskMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColId {
    Id,
    Queued,
    State,
    Pos,
    Mode,
    #[serde(rename = "provider", alias = "device")]
    Provider,
    #[serde(rename = "gpu_model")]
    GpuModel,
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
        ColId::Provider,
        ColId::GpuModel,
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
            ColId::Provider => "PROVIDER",
            ColId::GpuModel => "GPU",
            ColId::Opsec => "OPSEC",
            ColId::Vram => "VRAM",
            ColId::Ram => "RAM",
            ColId::Prio => "PRIO",
            ColId::Category => "CATEGORY",
            ColId::Coop => "COOP",
            ColId::Expect => "EXPECT",
            ColId::Prep => "PREP",
            ColId::Gpu => "GPU TIME",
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
            ColId::Provider => "PROV",
            ColId::GpuModel => "GPU",
            ColId::Opsec => "OPS",
            ColId::Vram => "VRAM",
            ColId::Ram => "RAM",
            ColId::Prio => "PRIO",
            ColId::Category => "CAT",
            ColId::Coop => "C",
            ColId::Expect => "EXP",
            ColId::Prep => "PREP",
            ColId::Gpu => "GPU-T",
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
    /// Whether foreground/background colors are enabled in `status --live` (toggleable in `c` menu).
    #[serde(default = "default_true")]
    pub colors: bool,
}

impl Default for LivePrefs {
    fn default() -> Self {
        Self {
            columns: default_columns(),
            layouts: BTreeMap::new(),
            colors: true,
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
    let mut seen = HashSet::new();
    columns.retain(|c| seen.insert(c.id));
    let enabled_count = columns.iter().filter(|c| c.enabled).count();
    let disabled_count = columns.len().saturating_sub(enabled_count);
    let short_enabled_count = columns.iter().filter(|c| c.enabled && c.short).count();
    // Inherit compact/short mode when at least half of currently enabled columns use short mode.
    let inherit_short = enabled_count > 0 && short_enabled_count * 2 >= enabled_count;
    // If the user explicitly trimmed their layout so more columns are hidden than visible, keep
    // newly introduced future columns hidden so upgrades never clutter a minimal layout.
    let default_new_enabled = !(enabled_count > 0 && disabled_count > enabled_count);
    for (idx, &id) in ColId::ALL.iter().enumerate() {
        if seen.insert(id) {
            // When `device` migrated to `provider` (or `provider` already exists without
            // `gpu_model`), place `gpu_model` right after `provider` inheriting its `enabled`
            // and `short` flags so users get `PROVIDER` + `GPU` side by side automatically.
            if id == ColId::GpuModel {
                if let Some(prov_pos) = columns.iter().position(|c| c.id == ColId::Provider) {
                    let prov = &columns[prov_pos];
                    let pref = ColumnPref {
                        id,
                        enabled: prov.enabled,
                        short: prov.short,
                    };
                    columns.insert(prov_pos + 1, pref);
                    continue;
                }
            }
            let pref = ColumnPref {
                id,
                enabled: default_new_enabled,
                short: inherit_short,
            };
            // Insert newly added columns right after their nearest existing predecessor in
            // `ColId::ALL` (e.g. `Provider` right after `Mode`) instead of pushing them off-screen.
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

    fn load_raw_unlocked(
        path: &Path,
    ) -> Result<(serde_json::Map<String, serde_json::Value>, LoadedLivePrefs), String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let stamp = file_stamp(path);
        let raw: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let obj = raw
            .as_object()
            .cloned()
            .ok_or_else(|| "live.json root must be a JSON object".to_string())?;
        let revision = obj.get("revision").and_then(|v| v.as_u64()).unwrap_or(0);
        let active_layout = obj
            .get("active_layout")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let mut layouts = BTreeMap::new();
        if let Some(map) = obj.get("layouts").and_then(|v| v.as_object()) {
            for (name, val) in map {
                let mut cols = parse_columns_lenient(val);
                reconcile_columns(&mut cols);
                layouts.insert(name.clone(), cols);
            }
        }
        let parsed_columns = obj
            .get("columns")
            .map(parse_columns_lenient)
            .unwrap_or_default();
        let columns = if !parsed_columns.is_empty() {
            parsed_columns
        } else if let Some(saved) = active_layout.as_deref().and_then(|n| layouts.get(n)) {
            saved.clone()
        } else {
            default_columns()
        };
        let colors = obj.get("colors").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut prefs = Self {
            columns,
            layouts,
            colors,
        };
        prefs.reconcile();
        let loaded = LoadedLivePrefs {
            prefs,
            meta: DiskMeta {
                revision,
                active_layout,
                file_stamp: stamp,
            },
        };
        Ok((obj, loaded))
    }

    pub fn load_with_meta(path: &Path) -> Result<LoadedLivePrefs, String> {
        if !path.exists() {
            return Err(format!("{}: not found", path.display()));
        }
        // Acquire a shared lock when possible; fall back to an unlocked read if the directory is
        // read-only so startup never silently discards the user's saved layout.
        let _lock = FileLock::lock(path, false).ok();
        Self::load_raw_unlocked(path).map(|(_, loaded)| loaded)
    }

    pub fn load_from(path: &Path) -> Result<Self, String> {
        Self::load_with_meta(path).map(|loaded| loaded.prefs)
    }

    fn write_json_atomic_unlocked(val: &serde_json::Value, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, body) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: {e}", tmp.display()));
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(())
    }

    fn write_atomic_unlocked(&self, path: &Path) -> Result<(), String> {
        let val = serde_json::to_value(self).map_err(|e| e.to_string())?;
        Self::write_json_atomic_unlocked(&val, path)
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

    fn seed_raw_object_from_self(&self) -> Result<serde_json::Map<String, serde_json::Value>, String> {
        let mut obj = serde_json::Map::new();
        if !self.layouts.is_empty() {
            obj.insert(
                "layouts".into(),
                serde_json::to_value(&self.layouts).map_err(|e| e.to_string())?,
            );
        }
        obj.insert("colors".into(), serde_json::Value::Bool(self.colors));
        Ok(obj)
    }

    /// Persists `self.columns` (and optional `active_layout`) to `path`, preserving named layouts,
    /// unknown future columns, and unknown top-level JSON fields on disk.
    ///
    /// When `expected` is `Some(meta)`, refuses to overwrite if `path` was modified concurrently by
    /// another terminal since `meta` was observed, returning `Ok(None)` while refreshing `self.layouts`.
    /// When `expected` is `None` (explicit user edit/load/save), always merges and writes, returning
    /// `Ok(Some(new_meta))`.
    pub fn persist_columns_with_meta(
        &mut self,
        path: &Path,
        active_layout: Option<&str>,
        expected: Option<&DiskMeta>,
    ) -> Result<Option<DiskMeta>, String> {
        let _lock = FileLock::lock(path, true)?;
        let existed = path.exists();
        let (mut raw_obj, disk_loaded) = if existed {
            Self::load_raw_unlocked(path)?
        } else {
            let obj = self.seed_raw_object_from_self()?;
            let loaded = LoadedLivePrefs {
                prefs: self.clone(),
                meta: DiskMeta::default(),
            };
            (obj, loaded)
        };
        if let Some(exp) = expected {
            if existed
                && (disk_loaded.meta.revision > exp.revision
                    || disk_loaded.meta.file_stamp != exp.file_stamp)
            {
                self.layouts = disk_loaded.prefs.layouts;
                return Ok(None);
            }
        }
        let mut cols = self.columns.clone();
        reconcile_columns(&mut cols);
        let merged_cols = merge_columns_json(raw_obj.get("columns"), &cols)?;
        raw_obj.insert("columns".into(), merged_cols);
        raw_obj.insert("colors".into(), serde_json::Value::Bool(self.colors));
        match active_layout.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => {
                raw_obj.insert("active_layout".into(), serde_json::Value::String(name.into()));
            }
            None => {
                raw_obj.remove("active_layout");
            }
        }
        let new_rev = disk_loaded.meta.revision.saturating_add(1);
        raw_obj.insert("revision".into(), serde_json::Value::from(new_rev));
        Self::write_json_atomic_unlocked(&serde_json::Value::Object(raw_obj), path)?;
        if existed {
            self.layouts = disk_loaded.prefs.layouts;
        }
        let new_meta = DiskMeta {
            revision: new_rev,
            active_layout: active_layout
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            file_stamp: file_stamp(path),
        };
        Ok(Some(new_meta))
    }

    /// Persists `self.columns` to `path` while preserving the latest named `layouts` on disk,
    /// then refreshes `self.layouts` from the merged file.
    pub fn persist_columns_to(&mut self, path: &Path) -> Result<(), String> {
        self.persist_columns_with_meta(path, None, None).map(|_| ())
    }

    /// Saves `self.columns` under `name` into `path` (merging with any named layouts saved by
    /// other terminals and preserving unknown future columns), also updating `columns` and
    /// `active_layout`, and returning the saved name plus updated `DiskMeta`.
    pub fn persist_named_layout_with_meta(
        &mut self,
        path: &Path,
        name: &str,
    ) -> Result<(String, DiskMeta), String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("layout name must not be empty".into());
        }
        let _lock = FileLock::lock(path, true)?;
        let existed = path.exists();
        let (mut raw_obj, mut disk_loaded) = if existed {
            Self::load_raw_unlocked(path)?
        } else {
            let obj = self.seed_raw_object_from_self()?;
            let loaded = LoadedLivePrefs {
                prefs: self.clone(),
                meta: DiskMeta::default(),
            };
            (obj, loaded)
        };
        let mut cols = self.columns.clone();
        reconcile_columns(&mut cols);
        let merged_cols = merge_columns_json(raw_obj.get("columns"), &cols)?;
        raw_obj.insert("columns".into(), merged_cols);
        raw_obj.insert("colors".into(), serde_json::Value::Bool(self.colors));
        let existing_named = raw_obj
            .get("layouts")
            .and_then(|v| v.as_object())
            .and_then(|m| m.get(trimmed))
            .cloned();
        let merged_named = merge_columns_json(existing_named.as_ref(), &cols)?;
        let layouts_map = raw_obj
            .entry("layouts".to_string())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if !layouts_map.is_object() {
            *layouts_map = serde_json::Value::Object(serde_json::Map::new());
        }
        layouts_map
            .as_object_mut()
            .unwrap()
            .insert(trimmed.to_string(), merged_named);
        raw_obj.insert(
            "active_layout".into(),
            serde_json::Value::String(trimmed.to_string()),
        );
        let new_rev = disk_loaded.meta.revision.saturating_add(1);
        raw_obj.insert("revision".into(), serde_json::Value::from(new_rev));
        Self::write_json_atomic_unlocked(&serde_json::Value::Object(raw_obj), path)?;
        disk_loaded.prefs.layouts.insert(trimmed.to_string(), cols);
        self.layouts = disk_loaded.prefs.layouts;
        let new_meta = DiskMeta {
            revision: new_rev,
            active_layout: Some(trimmed.to_string()),
            file_stamp: file_stamp(path),
        };
        Ok((trimmed.to_string(), new_meta))
    }

    /// Saves `self.columns` under `name` into `path` (merging with any named layouts saved by
    /// other terminals), also updating the persisted current `columns` and refreshing `self.layouts`.
    pub fn persist_named_layout_to(&mut self, path: &Path, name: &str) -> Result<String, String> {
        self.persist_named_layout_with_meta(path, name)
            .map(|(saved, _)| saved)
    }

    /// Deletes a named layout on `path` under lock, updates `revision`, refreshes `self.layouts`,
    /// and returns `(removed, disk_meta)`.
    pub fn delete_named_layout_with_meta(
        &mut self,
        path: &Path,
        name: &str,
    ) -> Result<(bool, DiskMeta), String> {
        let _lock = FileLock::lock(path, true)?;
        let existed = path.exists();
        let (mut raw_obj, mut disk_loaded) = if existed {
            Self::load_raw_unlocked(path)?
        } else {
            let obj = self.seed_raw_object_from_self()?;
            let loaded = LoadedLivePrefs {
                prefs: self.clone(),
                meta: DiskMeta::default(),
            };
            (obj, loaded)
        };
        let removed = raw_obj
            .get_mut("layouts")
            .and_then(|v| v.as_object_mut())
            .and_then(|m| m.remove(name))
            .is_some();
        let mut new_meta = disk_loaded.meta.clone();
        if removed {
            if raw_obj
                .get("layouts")
                .and_then(|v| v.as_object())
                .is_some_and(|m| m.is_empty())
            {
                raw_obj.remove("layouts");
            }
            if raw_obj.get("active_layout").and_then(|v| v.as_str()) == Some(name) {
                raw_obj.remove("active_layout");
                new_meta.active_layout = None;
            }
            new_meta.revision = disk_loaded.meta.revision.saturating_add(1);
            raw_obj.insert("revision".into(), serde_json::Value::from(new_meta.revision));
            Self::write_json_atomic_unlocked(&serde_json::Value::Object(raw_obj), path)?;
            new_meta.file_stamp = file_stamp(path);
        }
        disk_loaded.prefs.layouts.remove(name);
        self.layouts = disk_loaded.prefs.layouts;
        Ok((removed, new_meta))
    }

    /// Deletes a named layout on `path` under lock and refreshes `self.layouts`.
    pub fn delete_named_layout_on_disk(&mut self, path: &Path, name: &str) -> Result<bool, String> {
        self.delete_named_layout_with_meta(path, name)
            .map(|(removed, _)| removed)
    }

    /// Reloads only `self.layouts` from `path` without altering `self.columns`.
    pub fn reload_layouts_from(&mut self, path: &Path) {
        if let Ok(loaded) = Self::load_with_meta(path) {
            self.layouts = loaded.prefs.layouts;
        }
    }

    /// Deduplicates columns and appends any newly introduced `ColId` variants at the end.
    pub fn reconcile(&mut self) {
        reconcile_columns(&mut self.columns);
        for cols in self.layouts.values_mut() {
            reconcile_columns(cols);
        }
    }

    pub fn toggle_colors(&mut self) {
        self.colors = !self.colors;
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
            colors: true,
        };
        prefs.reconcile();
        assert_eq!(prefs.columns.len(), ColId::ALL.len());
        assert_eq!(prefs.columns[0].id, ColId::State);
        assert!(prefs.columns[0].short);

        // Existing full pre-Provider layout inserts `Provider` + `GpuModel` right after `Mode` and inherits `short`.
        let mut legacy_cols: Vec<ColumnPref> = ColId::ALL
            .iter()
            .copied()
            .filter(|id| !matches!(id, ColId::Provider | ColId::GpuModel))
            .map(|id| ColumnPref {
                id,
                enabled: true,
                short: true,
            })
            .collect();
        reconcile_columns(&mut legacy_cols);
        let mode_pos = legacy_cols.iter().position(|c| c.id == ColId::Mode).unwrap();
        assert_eq!(legacy_cols[mode_pos + 1].id, ColId::Provider);
        assert_eq!(legacy_cols[mode_pos + 2].id, ColId::GpuModel);
        assert!(legacy_cols[mode_pos + 1].enabled && legacy_cols[mode_pos + 2].enabled);
        assert!(legacy_cols[mode_pos + 1].short && legacy_cols[mode_pos + 2].short);

        // Legacy live.json with `"device"` migrates seamlessly to `Provider` + `GpuModel` side by side,
        // inheriting `device`'s `enabled` and `short` flags even in trimmed layouts, while preserving `"gpu"`.
        let legacy_json = serde_json::json!({
            "columns": [
                {"id": "state", "enabled": true, "short": true},
                {"id": "device", "enabled": true, "short": true},
                {"id": "gpu", "enabled": true, "short": false},
                {"id": "name", "enabled": true, "short": false},
                {"id": "vram", "enabled": false, "short": true},
                {"id": "ram", "enabled": false, "short": true},
                {"id": "prio", "enabled": false, "short": true},
                {"id": "category", "enabled": false, "short": true},
                {"id": "coop", "enabled": false, "short": true},
                {"id": "expect", "enabled": false, "short": true},
                {"id": "prep", "enabled": false, "short": true}
            ]
        });
        let mut parsed = parse_columns_lenient(&legacy_json["columns"]);
        reconcile_columns(&mut parsed);
        let enabled_ids: Vec<ColId> = parsed
            .iter()
            .filter(|c| c.enabled)
            .map(|c| c.id)
            .collect();
        assert_eq!(
            enabled_ids,
            vec![
                ColId::State,
                ColId::Provider,
                ColId::GpuModel,
                ColId::Gpu,
                ColId::Name,
            ],
            "provider + gpu_model preserve legacy device position among enabled columns"
        );
        let prov_pos = parsed.iter().position(|c| c.id == ColId::Provider).unwrap();
        assert_eq!(parsed[prov_pos + 1].id, ColId::GpuModel, "gpu_model inserts right after provider");
        assert!(parsed[prov_pos + 1].enabled, "gpu_model inherits provider.enabled=true even in trimmed layout");
        assert!(parsed[prov_pos + 1].short, "gpu_model inherits provider.short=true");
        let gpu_time = parsed.iter().find(|c| c.id == ColId::Gpu).unwrap();
        assert!(gpu_time.enabled && !gpu_time.short, "legacy gpu runtime column stays intact");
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

    #[test]
    fn reconcile_schema_evolution_preserves_trimmed_layout_and_majority_short_mode() {
        // Carefully trimmed layout (only 5 visible columns, rest explicitly disabled) missing
        // newly introduced Provider, GpuModel, and Opsec keeps the new columns hidden instead of
        // cluttering the user's minimal view.
        let keep = [ColId::State, ColId::Id, ColId::Mode, ColId::Vram, ColId::Name];
        let mut trimmed: Vec<ColumnPref> = ColId::ALL
            .iter()
            .copied()
            .filter(|id| !matches!(id, ColId::Provider | ColId::GpuModel | ColId::Opsec))
            .map(|id| ColumnPref {
                id,
                enabled: keep.contains(&id),
                short: true,
            })
            .collect();
        // Move State ahead of Id to also verify custom column order survives schema evolution.
        let state_idx = trimmed.iter().position(|c| c.id == ColId::State).unwrap();
        let state_col = trimmed.remove(state_idx);
        trimmed.insert(0, state_col);
        reconcile_columns(&mut trimmed);
        let prov = trimmed.iter().find(|c| c.id == ColId::Provider).unwrap();
        let gpu_m = trimmed.iter().find(|c| c.id == ColId::GpuModel).unwrap();
        let opsec = trimmed.iter().find(|c| c.id == ColId::Opsec).unwrap();
        assert!(!prov.enabled, "new column stays hidden in trimmed layout");
        assert!(!gpu_m.enabled, "new gpu_model column inherits hidden provider in trimmed layout");
        assert!(!opsec.enabled, "new column stays hidden in trimmed layout");
        assert!(prov.short && gpu_m.short && opsec.short);
        let visible_ids: Vec<ColId> = trimmed
            .iter()
            .filter(|c| c.enabled)
            .map(|c| c.id)
            .collect();
        assert_eq!(visible_ids, keep);

        // Mostly-short layout (almost all enabled columns short, Name full) still inherits short=true.
        let mut mostly_short: Vec<ColumnPref> = ColId::ALL
            .iter()
            .copied()
            .filter(|&id| id != ColId::Opsec)
            .map(|id| ColumnPref {
                id,
                enabled: true,
                short: id != ColId::Name,
            })
            .collect();
        reconcile_columns(&mut mostly_short);
        let opsec = mostly_short.iter().find(|c| c.id == ColId::Opsec).unwrap();
        assert!(opsec.enabled);
        assert!(opsec.short);
    }

    #[test]
    fn unknown_future_columns_and_top_level_fields_survive_read_modify_write() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-unknown-preserve-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("live.json");

        let mut base = LivePrefs::default();
        base.toggle_all_short();
        base.persist_named_layout_to(&path, "std").unwrap();

        // Simulate a newer binary adding a future column and a future top-level setting.
        let mut raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        raw["columns"].as_array_mut().unwrap().insert(
            2,
            serde_json::json!({"id": "future_metric", "enabled": false, "short": true}),
        );
        raw["layouts"]["std"].as_array_mut().unwrap().insert(
            1,
            serde_json::json!({"id": "future_metric", "enabled": true, "short": true}),
        );
        raw["future_setting"] = serde_json::json!("keep-me");
        std::fs::write(&path, serde_json::to_string_pretty(&raw).unwrap()).unwrap();

        // Older binary persists a column move: must preserve future_metric in both columns & std,
        // plus future_setting.
        let mut older = LivePrefs::load_from(&path).unwrap();
        assert!(older.move_col_to(ColId::State, ColId::Id));
        older
            .persist_columns_with_meta(&path, Some("std"), None)
            .unwrap();

        let after: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["future_setting"], serde_json::json!("keep-me"));
        assert_eq!(after["active_layout"], serde_json::json!("std"));
        assert!(after["columns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "future_metric" && v["enabled"] == false));
        assert!(after["layouts"]["std"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "future_metric" && v["enabled"] == true));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn active_layout_recovers_missing_columns_and_stale_expected_meta_refuses_clobber() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-revision-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("live.json");

        // Loading a missing file must not create a stray lockfile.
        assert!(LivePrefs::load_with_meta(&path).is_err());
        assert!(!lock_path_for(&path).exists());

        // Terminal A saves "std" (all short, State first).
        let mut a = LivePrefs::default();
        a.move_col_to(ColId::State, ColId::Id);
        a.toggle_all_short();
        let (_, meta_a) = a.persist_named_layout_with_meta(&path, "std").unwrap();
        assert_eq!(meta_a.active_layout.as_deref(), Some("std"));
        assert_eq!(meta_a.revision, 1);

        // Terminal B loads rev 1, then edits and saves rev 2 (full mode, Vram first).
        let loaded_b = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(loaded_b.meta.revision, 1);
        assert_eq!(loaded_b.meta.active_layout.as_deref(), Some("std"));
        let mut b = loaded_b.prefs;
        b.toggle_all_short();
        b.move_col_to(ColId::Vram, ColId::State);
        let meta_b = b
            .persist_columns_with_meta(&path, None, None)
            .unwrap()
            .unwrap();
        assert_eq!(meta_b.revision, 2);

        // Stale Terminal A tries an implicit exit flush with expected=meta_a (rev 1): MUST refuse!
        let mut stale_a = a.clone();
        stale_a.move_col_to(ColId::Power, ColId::State);
        let skipped = stale_a
            .persist_columns_with_meta(&path, None, Some(&meta_a))
            .unwrap();
        assert!(skipped.is_none(), "stale terminal must not overwrite newer disk layout");
        let on_disk = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(on_disk.meta.revision, 2);
        assert_eq!(on_disk.prefs.columns[0].id, ColId::Vram);

        // Even if an older binary overwrites the file without a `revision` field, file_stamp
        // mismatch still prevents stale clobbering.
        let mut legacy = LivePrefs::default();
        legacy.move_col_to(ColId::Agent, ColId::Id);
        legacy.save_to(&path).unwrap();
        let skipped_old = b
            .persist_columns_with_meta(&path, None, Some(&meta_b))
            .unwrap();
        assert!(skipped_old.is_none(), "file_stamp change from legacy binary must block stale flush");
        assert_eq!(LivePrefs::load_from(&path).unwrap().columns[0].id, ColId::Agent);

        // If `columns` is empty/missing but `active_layout` names a saved layout, load_with_meta
        // recovers the named layout instead of falling back to defaults.
        a.persist_named_layout_with_meta(&path, "std").unwrap();
        let mut raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        raw["columns"] = serde_json::json!([]);
        std::fs::write(&path, serde_json::to_string_pretty(&raw).unwrap()).unwrap();
        let recovered = LivePrefs::load_with_meta(&path).unwrap();
        assert_eq!(recovered.prefs.columns[0].id, ColId::State);
        assert!(recovered.prefs.all_short());
        assert_eq!(recovered.meta.active_layout.as_deref(), Some("std"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn colors_preference_persists_and_defaults_to_true_for_legacy_json() {
        let dir = std::env::temp_dir().join(format!(
            "gpu-queue-live-colors-pref-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("live.json");

        // Legacy live.json without `"colors"` key defaults to `colors == true`.
        std::fs::write(&path, r#"{"columns":[{"id":"state","enabled":true,"short":true}]}"#)
            .unwrap();
        let legacy = LivePrefs::load_with_meta(&path).unwrap();
        assert!(legacy.prefs.colors);

        // Disabling colors persists cleanly through flock merge-on-write and reloads as false.
        let mut prefs = legacy.prefs;
        prefs.toggle_colors();
        assert!(!prefs.colors);
        prefs.persist_columns_with_meta(&path, None, None).unwrap();

        let reloaded = LivePrefs::load_with_meta(&path).unwrap();
        assert!(!reloaded.prefs.colors);

        // Re-enabling colors and saving a named layout preserves `colors == true`.
        let mut reenabled = reloaded.prefs;
        reenabled.toggle_colors();
        reenabled
            .persist_named_layout_with_meta(&path, "mono-test")
            .unwrap();
        let reloaded_on = LivePrefs::load_with_meta(&path).unwrap();
        assert!(reloaded_on.prefs.colors);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
