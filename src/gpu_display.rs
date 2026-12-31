//! Unified display formatting for local and remote machines, GPUs, providers, hardware
//! requirements, OpSec clearance, deterministic machine aliases, and the top status panel.
//!
//! Never exposes raw cloud UIDs (e.g. `gpu-g4-s-usw4a0-28ucopd8ck92f`) or `account-session`
//! tokens in `PROVIDER`, `GPU`, or `MACHINE` table cells; full identifiers live in tooltips
//! and `gpu-run status <id>`.

use std::collections::{BTreeMap, HashMap};

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use serde::{Deserialize, Serialize};

use crate::cells::{printable, width as cell_width};
use crate::gpu::throttle_reasons_from_bits;
use crate::protocol::{
    format_machine_id, infer_gpu_class, normalize_gpu_class, now_unix, Card, ExecutionTarget,
    ExternalGpuView, ExternalPluginView, HostMemory, JobState, OwnJob, Status, Telemetry,
    ThrottleCause,
};
use crate::status_view::{what, Align, Table, Tooltip};
use crate::theme;

const MAX_ALIAS_CHARS: usize = 12;
const MAX_ACCOUNT_CHARS: usize = 16;
const MAX_NOTE_PANEL_CHARS: usize = 40;
const MAX_WARNING_SUMMARY_CHARS: usize = 96;

/// Canonical human-readable provider display name.
///
/// Maps known providers to consistent full and short labels (`"Google Colab"` / `"G Colab"`,
/// `"Vast.ai"` / `"Vast"`, `"Nebius"`, `"GCP"`, `"AWS"`, `"NVIDIA"` / `"NV"`, `"LAN"`, `"local"`),
/// and converts unknown providers into a safe title-cased/trimmed label without ever leaking raw
/// UUIDs.
pub fn format_provider_name(provider: &str, short: bool) -> String {
    let trimmed = provider.trim();
    if trimmed.is_empty() {
        return "ext".into();
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "local" => return "local".into(),
        "colab" | "google_colab" | "google-colab" | "google colab" | "gcolab" => {
            return if short {
                "G Colab".into()
            } else {
                "Google Colab".into()
            };
        }
        "nebius" | "nebius-cloud" | "nebius_cloud" => return "Nebius".into(),
        "vast" | "vast.ai" | "vast_ai" | "vast-ai" | "vastai" => {
            return if short {
                "Vast".into()
            } else {
                "Vast.ai".into()
            };
        }
        "gcp" | "google_cloud" | "google-cloud" | "google cloud" => return "GCP".into(),
        "aws" => return "AWS".into(),
        "nvidia" | "nv" => {
            return if short {
                "NV".into()
            } else {
                "NVIDIA".into()
            };
        }
        "lan" | "owned" | "home" | "self" => return "LAN".into(),
        _ => {}
    }

    if looks_like_raw_uid(&lower) {
        return if short { "ext".into() } else { "Remote".into() };
    }

    let clean = printable(trimmed);
    let words: Vec<String> = clean
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|w| !w.is_empty())
        .map(title_case_token)
        .collect();
    if words.is_empty() {
        return "ext".into();
    }
    if short {
        let first = &words[0];
        truncate_chars(first, 8)
    } else {
        truncate_chars(&words.join(" "), 14)
    }
}

/// Canonical short lowercase slug for a provider, used in deterministic machine aliases
/// (`"colab-1"`, `"nebius-1"`, `"vast-1"`, `"gcp-1"`, `"nvidia-1"`, `"lan-1"`).
pub fn provider_slug(provider: &str) -> String {
    let lower = provider.trim().to_ascii_lowercase();
    match lower.as_str() {
        "local" => "local".into(),
        "colab" | "google_colab" | "google-colab" | "google colab" | "gcolab" => "colab".into(),
        "nebius" => "nebius".into(),
        "vast" | "vast.ai" | "vast_ai" | "vast-ai" | "vastai" => "vast".into(),
        "gcp" | "google_cloud" | "google-cloud" | "google cloud" => "gcp".into(),
        "nvidia" => "nvidia".into(),
        "lan" | "owned" | "home" | "self" => "lan".into(),
        other => {
            if looks_like_raw_uid(other) {
                return "ext".into();
            }
            let first = other
                .split(|c: char| !c.is_ascii_alphanumeric())
                .find(|s| !s.is_empty())
                .unwrap_or("");
            let slug: String = first.chars().take(8).collect();
            if slug.is_empty() {
                "ext".into()
            } else {
                slug
            }
        }
    }
}

fn title_case_token(tok: &str) -> String {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    if tok.len() <= 4 && tok.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) {
        return tok.to_string();
    }
    let mut out = String::with_capacity(tok.len());
    out.push(first.to_ascii_uppercase());
    for c in chars {
        out.push(c.to_ascii_lowercase());
    }
    out
}

fn looks_like_raw_uid(lower: &str) -> bool {
    let s = lower.trim();
    if s.is_empty() {
        return false;
    }
    // Standard 8-4-4-4-12 UUID
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() == 5
        && parts.iter().map(|p| p.len()).collect::<Vec<_>>() == [8, 4, 4, 4, 12]
        && parts
            .iter()
            .all(|p| p.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return true;
    }
    // Long random hex or cloud instance slug (e.g. "gpu-g4-s-usw4a0-28ucopd8ck92f")
    if s.len() >= 16 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return true;
    }
    if parts.len() >= 4
        && parts
            .last()
            .is_some_and(|tail| tail.len() >= 8 && tail.bytes().any(|b| b.is_ascii_digit()))
    {
        return true;
    }
    false
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect()
    }
}

fn truncate_ellipsis(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else if max <= 3 {
        s.chars().take(max).collect()
    } else {
        let cut: String = s.chars().take(max - 3).collect();
        format!("{cut}...")
    }
}

/// Extracts the short machine prefix from a raw hostname (e.g. `"papa-nixos-desktop2026"` ->
/// `"papa"`, `"workstation.lan"` -> `"workstation"`), falling back to `"local"`.
pub fn short_hostname_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "local".into();
    }
    let host = trimmed.split('.').next().unwrap_or(trimmed);
    let prefix = host
        .split(|c: char| c == '-' || c == '_')
        .find(|s| !s.is_empty())
        .unwrap_or("");
    let cleaned: String = prefix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(MAX_ALIAS_CHARS)
        .collect();
    if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("localhost") {
        "local".into()
    } else {
        cleaned.to_ascii_lowercase()
    }
}

/// Detects the local machine's short alias from `/proc/sys/kernel/hostname` or `$HOSTNAME`,
/// falling back to `"local"`.
pub fn detect_local_machine_alias() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
        let alias = short_hostname_prefix(&text);
        if alias != "local" {
            return alias;
        }
    }
    if let Ok(env_host) = std::env::var("HOSTNAME") {
        let alias = short_hostname_prefix(&env_host);
        if alias != "local" {
            return alias;
        }
    }
    "local".into()
}

fn sanitize_alias(raw: &str) -> Option<String> {
    let filtered: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(MAX_ALIAS_CHARS)
        .collect();
    let trimmed = filtered.trim_matches(|c| matches!(c, '-' | '_' | '.'));
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Deterministic short machine alias registry mapping local and remote `(provider, instance_id)`
/// pairs to compact human-readable machine aliases (`papa`, `colab-1`, `nebius-1`, ...) and
/// device short IDs (`papa:0`, `colab-1:0`, `nebius-1:1`).
///
/// Serializable so `gpu-switch` can persist stable aliases across restarts, and cheaply
/// constructible on the fly from `&[ExternalGpuView]` inside `status_view`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineAliasRegistry {
    local_alias: String,
    /// Map from canonical machine key (`"<provider_slug>/<instance_id>"`) to short alias.
    #[serde(default)]
    assigned: BTreeMap<String, String>,
    /// Next 1-based counter per normalized `provider_slug`.
    #[serde(default)]
    next_seq: BTreeMap<String, u32>,
}

impl Default for MachineAliasRegistry {
    fn default() -> Self {
        Self::new(None)
    }
}

impl MachineAliasRegistry {
    /// Creates an empty registry using `local_override` (sanitized, max 12 chars) or auto-detected
    /// short hostname prefix (`"papa"`, fallback `"local"`).
    pub fn new(local_override: Option<&str>) -> Self {
        let local_alias = local_override
            .and_then(sanitize_alias)
            .unwrap_or_else(detect_local_machine_alias);
        Self {
            local_alias,
            assigned: BTreeMap::new(),
            next_seq: BTreeMap::new(),
        }
    }

    /// Builds a deterministic registry from a snapshot of active external GPUs, ordering machines
    /// by earliest rental/registration timestamp then `(provider_slug, instance_id)`.
    pub fn from_external_gpus(local_override: Option<&str>, gpus: &[ExternalGpuView]) -> Self {
        let mut reg = Self::new(local_override);
        for (provider, instance_id, slots) in group_external_machines(gpus) {
            let explicit = slots.iter().find_map(|g| g.machine_alias.as_deref());
            reg.register_machine(&provider, &instance_id, explicit);
        }
        reg
    }

    /// Local machine's short alias (e.g. `"papa"` or `"local"`).
    pub fn local_alias(&self) -> &str {
        &self.local_alias
    }

    /// Device short ID for a local GPU ordinal (e.g. `"papa:0"`).
    pub fn local_device_id(&self, ordinal: u32) -> String {
        format!("{}:{ordinal}", self.local_alias)
    }

    fn machine_key(provider: &str, instance_id: &str) -> String {
        format!("{}/{}", provider_slug(provider), instance_id.trim())
    }

    fn alias_in_use_by_other(&self, candidate: &str, key: &str) -> bool {
        candidate.eq_ignore_ascii_case(&self.local_alias)
            || self
                .assigned
                .iter()
                .any(|(k, v)| k != key && v.eq_ignore_ascii_case(candidate))
    }

    /// Assigns (or retrieves) the deterministic short alias for `(provider, instance_id)`.
    ///
    /// When `explicit_alias` is provided, sanitizes and truncates it to 12 chars if unused;
    /// otherwise assigns `<provider_slug>-<N>` (`"colab-1"`, `"nebius-1"`, ...).
    pub fn register_machine(
        &mut self,
        provider: &str,
        instance_id: &str,
        explicit_alias: Option<&str>,
    ) -> String {
        let key = Self::machine_key(provider, instance_id);
        if let Some(clean) = explicit_alias.and_then(sanitize_alias) {
            if !self.alias_in_use_by_other(&clean, &key) {
                self.assigned.insert(key, clean.clone());
                return clean;
            }
        }
        if let Some(existing) = self.assigned.get(&key) {
            return existing.clone();
        }
        let slug = provider_slug(provider);
        let mut n = self.next_seq.get(&slug).copied().unwrap_or(1);
        loop {
            let suffix = format!("-{n}");
            let max_slug = MAX_ALIAS_CHARS.saturating_sub(suffix.len());
            let base: String = slug.chars().take(max_slug).collect();
            let candidate = format!("{base}{suffix}");
            n = n.saturating_add(1);
            if !self.alias_in_use_by_other(&candidate, &key) {
                self.next_seq.insert(slug, n);
                self.assigned.insert(key, candidate.clone());
                return candidate;
            }
        }
    }

    /// Looks up a previously assigned alias for `(provider, instance_id)`.
    pub fn get_alias(&self, provider: &str, instance_id: &str) -> Option<&str> {
        let key = Self::machine_key(provider, instance_id);
        self.assigned.get(&key).map(String::as_str)
    }

    /// Returns the assigned alias for `(provider, instance_id)`, falling back to `<slug>-1` if
    /// unregistered.
    pub fn alias_or_fallback(&self, provider: &str, instance_id: &str) -> String {
        if let Some(alias) = self.get_alias(provider, instance_id) {
            return alias.to_string();
        }
        format!("{}-1", provider_slug(provider))
    }

    /// Formats the short device ID `<machine_alias>:<ordinal>` for an external machine GPU.
    pub fn remote_device_id(&self, provider: &str, instance_id: &str, ordinal: u32) -> String {
        format!("{}:{ordinal}", self.alias_or_fallback(provider, instance_id))
    }

    /// Formats the short device ID `<machine_alias>:<ordinal>` for an [`ExternalGpuView`].
    pub fn device_id_for_gpu(&self, gpu: &ExternalGpuView) -> String {
        self.remote_device_id(&gpu.provider, &gpu.instance_id, gpu.device_ordinal)
    }
}

/// Groups external GPUs by machine `(provider, instance_id)` sorted deterministically by earliest
/// rental/registration timestamp, then `(provider_slug, instance_id)`. Within each machine, slots
/// are sorted by `(device_ordinal, gpu_id)`.
fn group_external_machines(gpus: &[ExternalGpuView]) -> Vec<(String, String, Vec<&ExternalGpuView>)> {
    let mut by_key: BTreeMap<(String, String), (String, String, Vec<&ExternalGpuView>)> =
        BTreeMap::new();
    for g in gpus {
        let key = (provider_slug(&g.provider), g.instance_id.trim().to_string());
        by_key
            .entry(key)
            .or_insert_with(|| (g.provider.clone(), g.instance_id.clone(), Vec::new()))
            .2
            .push(g);
    }
    let mut machines: Vec<(f64, String, String, String, Vec<&ExternalGpuView>)> = by_key
        .into_iter()
        .map(|((slug, _), (provider, instance_id, mut slots))| {
            slots.sort_by(|a, b| {
                a.device_ordinal
                    .cmp(&b.device_ordinal)
                    .then_with(|| a.gpu_id.cmp(&b.gpu_id))
            });
            let earliest = slots
                .iter()
                .filter_map(|g| {
                    g.rented_since
                        .or((g.registered_at > 0.0).then_some(g.registered_at))
                })
                .fold(f64::INFINITY, f64::min);
            (earliest, slug, provider, instance_id, slots)
        })
        .collect();
    machines.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| a.3.cmp(&b.3))
    });
    machines
        .into_iter()
        .map(|(_, _, provider, instance_id, slots)| (provider, instance_id, slots))
        .collect()
}

/// Extracts trailing `-<N>` numeric suffix from a machine alias (e.g. `"colab-2"` -> `Some(2)`).
fn alias_number_suffix(alias: &str) -> Option<u32> {
    let (_, tail) = alias.rsplit_once('-')?;
    (!tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
        .then(|| tail.parse::<u32>().ok())
        .flatten()
}

/// Best-effort provider and optional device ordinal parsed from a raw external `gpu_id` or
/// `machine_id` (used only when the machine is no longer in `external_gpus`, e.g. historical jobs).
fn parse_provider_and_ordinal_from_id(raw: &str) -> (Option<&'static str>, Option<u32>) {
    let trimmed = raw.trim();
    let (head, ordinal) = match trimmed.rsplit_once(':') {
        Some((h, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => {
            (h, tail.parse::<u32>().ok())
        }
        _ => (trimmed, None),
    };
    let lower = head.to_ascii_lowercase();
    let prefix = lower
        .split(|c: char| matches!(c, '-' | '_' | ':' | '/'))
        .next()
        .unwrap_or("");
    let provider = match prefix {
        "local" => Some("local"),
        "colab" | "gcolab" => Some("colab"),
        "nebius" => Some("nebius"),
        "vast" | "vastai" => Some("vast"),
        "gcp" => Some("gcp"),
        "nvidia" => Some("nvidia"),
        "lan" | "owned" => Some("lan"),
        _ => None,
    };
    (provider, ordinal)
}

// ---- GPU model and requirement formatting ----

/// Full human-readable GPU model name derived from an NVML device string (e.g.
/// `"NVIDIA GeForce RTX 5090"` -> `"RTX 5090"`,
/// `"NVIDIA RTX PRO 6000 Blackwell Server Edition"` -> `"RTX PRO 6000"`).
pub fn short_gpu_model(nvml_name: &str) -> String {
    format_gpu_model(nvml_name, false)
}

/// Abbreviated short GPU model name (e.g. `"NVIDIA GeForce RTX 5090"` -> `"5090"`,
/// `"NVIDIA RTX PRO 6000 Blackwell Server Edition"` -> `"P6k"`, `"NVIDIA H200 SXM"` -> `"H200"`).
pub fn abbrev_gpu_model(nvml_name: &str) -> String {
    format_gpu_model(nvml_name, true)
}

/// Formats an NVML GPU model string in either full (`short = false`) or abbreviated (`short = true`)
/// display form.
pub fn format_gpu_model(nvml_name: &str, short: bool) -> String {
    let trimmed = nvml_name.trim();
    if trimmed.is_empty() {
        return "GPU".into();
    }
    let lower = trimmed.to_ascii_lowercase();
    let compact: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let has_tok = |needle: &str| tokens.contains(&needle);

    if compact.contains("rtxpro6000") || compact.contains("rtx6000pro") {
        return if short { "P6k" } else { "RTX PRO 6000" }.into();
    }
    if compact.contains("rtxpro5000") || compact.contains("rtx5000pro") {
        return if short { "P5k" } else { "RTX PRO 5000" }.into();
    }
    if compact.contains("rtxpro4500") || compact.contains("rtx4500pro") {
        return if short { "P4.5k" } else { "RTX PRO 4500" }.into();
    }
    if compact.contains("rtxpro4000") || compact.contains("rtx4000pro") {
        return if short { "P4k" } else { "RTX PRO 4000" }.into();
    }
    if compact.contains("rtx6000ada") {
        return if short { "6kAda" } else { "RTX 6000 Ada" }.into();
    }
    if compact.contains("rtxa6000") {
        return if short { "A6k" } else { "RTX A6000" }.into();
    }
    if compact.contains("rtxa5000") {
        return if short { "A5k" } else { "RTX A5000" }.into();
    }
    if compact.contains("rtxa4000") {
        return if short { "A4k" } else { "RTX A4000" }.into();
    }
    if compact.contains("rtx5090") {
        return if short { "5090" } else { "RTX 5090" }.into();
    }
    if compact.contains("rtx5080") {
        return if short { "5080" } else { "RTX 5080" }.into();
    }
    if compact.contains("rtx5070ti") {
        return if short { "5070Ti" } else { "RTX 5070 Ti" }.into();
    }
    if compact.contains("rtx5070") {
        return if short { "5070" } else { "RTX 5070" }.into();
    }
    if compact.contains("rtx4090") {
        return if short { "4090" } else { "RTX 4090" }.into();
    }
    if compact.contains("rtx4080") {
        return if short { "4080" } else { "RTX 4080" }.into();
    }
    if compact.contains("rtx3090") {
        return if short { "3090" } else { "RTX 3090" }.into();
    }
    if compact.contains("gb300") {
        return "GB300".into();
    }
    if compact.contains("gb200") {
        return "GB200".into();
    }
    if compact.contains("b300") {
        return "B300".into();
    }
    if compact.contains("b200") {
        return "B200".into();
    }
    if compact.contains("b100") {
        return "B100".into();
    }
    if compact.contains("h200") {
        if short {
            return "H200".into();
        }
        if has_tok("sxm") || has_tok("sxm5") || has_tok("hbm3e") || has_tok("hbm3") {
            return "H200 SXM".into();
        }
        if has_tok("nvl") {
            return "H200 NVL".into();
        }
        if has_tok("pcie") {
            return "H200 PCIe".into();
        }
        return "H200".into();
    }
    if compact.contains("h100") {
        if short {
            return "H100".into();
        }
        if has_tok("sxm") || has_tok("sxm5") || has_tok("hbm3") {
            return "H100 SXM".into();
        }
        if has_tok("pcie") {
            return "H100 PCIe".into();
        }
        if has_tok("nvl") {
            return "H100 NVL".into();
        }
        return "H100".into();
    }
    if compact.contains("a100") {
        if short {
            return "A100".into();
        }
        if has_tok("80gb") || compact.contains("80gb") {
            return "A100 80GB".into();
        }
        if has_tok("40gb") || compact.contains("40gb") {
            return "A100 40GB".into();
        }
        return "A100".into();
    }
    if compact.contains("l40s") {
        return "L40S".into();
    }
    if has_tok("l40") {
        return "L40".into();
    }
    if has_tok("l4") {
        return "L4".into();
    }
    if has_tok("t4") {
        return "T4".into();
    }
    if has_tok("a10g") {
        return "A10G".into();
    }
    if has_tok("a10") {
        return "A10".into();
    }
    if has_tok("v100") {
        return "V100".into();
    }

    // Generic fallback: drop vendor/edition words and keep concise model identifier.
    let kept: Vec<&str> = trimmed
        .split_whitespace()
        .filter(|w| {
            !matches!(
                w.to_ascii_lowercase().as_str(),
                "nvidia" | "geforce" | "tesla" | "edition" | "server" | "workstation" | "generation"
            )
        })
        .collect();
    let fallback = if kept.is_empty() {
        printable(trimmed)
    } else {
        printable(&kept.join(" "))
    };
    if short {
        truncate_chars(&fallback, 12)
    } else {
        truncate_chars(&fallback, 18)
    }
}

/// Formats a canonical `gpu_class` token (e.g. `"rtx_pro_6000"`, `"rtx_5090"`, `"h200"`,
/// `"blackwell"`, `"hopper"`, `"ampere"`) into full or abbreviated display form.
pub fn format_gpu_class(class: &str, short: bool) -> String {
    let trimmed = class.trim();
    if trimmed.is_empty() {
        return "any".into();
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "blackwell" => return if short { "BW" } else { "Blackwell" }.into(),
        "hopper" => return if short { "Hpr" } else { "Hopper" }.into(),
        "ampere" => return if short { "Amp" } else { "Ampere" }.into(),
        "ada" | "ada_lovelace" => return "Ada".into(),
        "turing" => return if short { "Tur" } else { "Turing" }.into(),
        _ => {}
    }

    let norm = normalize_gpu_class(trimmed);
    match norm.as_str() {
        "rtx_pro_6000" => if short { "P6k" } else { "RTX PRO 6000" }.into(),
        "rtx_pro_5000" => if short { "P5k" } else { "RTX PRO 5000" }.into(),
        "rtx_pro_4500" => if short { "P4.5k" } else { "RTX PRO 4500" }.into(),
        "rtx_pro_4000" => if short { "P4k" } else { "RTX PRO 4000" }.into(),
        "rtx_6000_ada" => if short { "6kAda" } else { "RTX 6000 Ada" }.into(),
        "rtx_a6000" => if short { "A6k" } else { "RTX A6000" }.into(),
        "rtx_a5000" => if short { "A5k" } else { "RTX A5000" }.into(),
        "rtx_a4000" => if short { "A4k" } else { "RTX A4000" }.into(),
        "rtx_5090" => if short { "5090" } else { "RTX 5090" }.into(),
        "rtx_5080" => if short { "5080" } else { "RTX 5080" }.into(),
        "rtx_5070_ti" => if short { "5070Ti" } else { "RTX 5070 Ti" }.into(),
        "rtx_5070" => if short { "5070" } else { "RTX 5070" }.into(),
        "rtx_4090" => if short { "4090" } else { "RTX 4090" }.into(),
        "rtx_4080" => if short { "4080" } else { "RTX 4080" }.into(),
        "rtx_3090" => if short { "3090" } else { "RTX 3090" }.into(),
        "gb300" => "GB300".into(),
        "gb200" => "GB200".into(),
        "b300" => "B300".into(),
        "b200" => "B200".into(),
        "b100" => "B100".into(),
        "h200" => "H200".into(),
        "h100" => "H100".into(),
        "a100" => "A100".into(),
        "l40s" => "L40S".into(),
        "l40" => "L40".into(),
        "l4" => "L4".into(),
        "t4" => "T4".into(),
        "a10g" => "A10G".into(),
        "a10" => "A10".into(),
        "v100" => "V100".into(),
        other => {
            let formatted = other
                .split('_')
                .filter(|w| !w.is_empty())
                .map(|w| {
                    if matches!(w, "rtx" | "gtx" | "pro" | "sxm" | "nvl" | "hbm" | "pcie")
                        || (w.len() <= 5 && w.bytes().any(|b| b.is_ascii_digit()))
                    {
                        w.to_ascii_uppercase()
                    } else if w == "ti" {
                        "Ti".to_string()
                    } else {
                        title_case_token(w)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            if short {
                truncate_chars(&formatted, 10)
            } else {
                truncate_chars(&formatted, 16)
            }
        }
    }
}

fn ultra_short_gpu_class(class: &str) -> String {
    let abbrev = format_gpu_class(class, true);
    if let Some(rest) = abbrev.strip_prefix("PRO ") {
        rest.to_string()
    } else if let Some(rest) = abbrev.strip_prefix("RTX ") {
        rest.to_string()
    } else {
        abbrev.replace(' ', "")
    }
}

fn format_allowed_gpu_classes(classes: &[String], short: bool) -> Option<String> {
    match classes {
        [] => None,
        [one] => Some(format_gpu_class(one, short)),
        [first, second] => {
            if short {
                let a = format_gpu_class(first, true);
                let b = format_gpu_class(second, true);
                let joined = format!("{a}|{b}");
                if joined.chars().count() > 12 {
                    Some(format!(
                        "{}|{}",
                        ultra_short_gpu_class(first),
                        ultra_short_gpu_class(second)
                    ))
                } else {
                    Some(joined)
                }
            } else {
                let a = format_gpu_class(first, false);
                let b_full = format_gpu_class(second, false);
                let b = if a.starts_with("RTX ") {
                    b_full.strip_prefix("RTX ").unwrap_or(&b_full).to_string()
                } else {
                    b_full
                };
                Some(format!("{a}|{b}"))
            }
        }
        [first, rest @ ..] => Some(format!("{}+{}", format_gpu_class(first, short), rest.len())),
    }
}

fn sm_digits(cc: [u32; 2]) -> String {
    format!("{}{}", cc[0], cc[1])
}

/// Formats an optional CUDA compute-capability `[min..=max]` range as compact SM notation:
/// - Same min & max (`[12, 0]..[12, 0]`) -> `"sm120"`
/// - Min only (`[12, 0]..None`) -> `"sm120+"`
/// - Range (`[10, 0]..[12, 0]`) -> `"sm100-120"`
/// - Max only (`None..[12, 0]`) -> `"<=sm120"`
pub fn format_compute_cap_range(min: Option<[u32; 2]>, max: Option<[u32; 2]>) -> Option<String> {
    match (min, max) {
        (Some(lo), Some(hi)) if lo == hi => Some(format!("sm{}", sm_digits(lo))),
        (Some(lo), Some(hi)) => Some(format!("sm{}-{}", sm_digits(lo), sm_digits(hi))),
        (Some(lo), None) => Some(format!("sm{}+", sm_digits(lo))),
        (None, Some(hi)) => Some(format!("<=sm{}", sm_digits(hi))),
        (None, None) => None,
    }
}

fn format_target_compute_cap(t: &ExecutionTarget) -> Option<String> {
    if let Some(exact) = t.exact_compute_cap {
        return format_compute_cap_range(Some(exact), Some(exact));
    }
    if !t.allowed_compute_caps.is_empty() {
        let mut caps = t.allowed_compute_caps.clone();
        caps.sort_unstable();
        caps.dedup();
        return match caps.as_slice() {
            [one] => format_compute_cap_range(Some(*one), Some(*one)),
            [a, b] => Some(format!("sm{}|{}", sm_digits(*a), sm_digits(*b))),
            [first, rest @ ..] => Some(format!("sm{}+{}", sm_digits(*first), rest.len())),
            [] => None,
        };
    }
    format_compute_cap_range(t.min_compute_cap, None)
}

fn format_vram_amount(bytes: u64) -> String {
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        if bytes.is_multiple_of(GIB) {
            format!("{}G", bytes / GIB)
        } else {
            let gb = bytes as f64 / GIB as f64;
            let rounded = format!("{gb:.1}");
            if let Some(whole) = rounded.strip_suffix(".0") {
                format!("{whole}G")
            } else {
                format!("{rounded}G")
            }
        }
    } else {
        format!("{}M", bytes >> 20)
    }
}

fn format_min_vram_constraint(bytes: u64, combined: bool, short: bool) -> String {
    let amt = format_vram_amount(bytes);
    if short {
        format!("{amt}+")
    } else if combined {
        format!(">={amt}")
    } else {
        format!(">={amt} VRAM")
    }
}

fn format_sm_count_constraint(min: Option<u32>, max: Option<u32>, short: bool) -> Option<String> {
    match (min, max) {
        (Some(lo), Some(hi)) if lo == hi => {
            Some(if short { format!("{lo}SM") } else { format!("{lo} SM") })
        }
        (Some(lo), Some(hi)) => Some(if short {
            format!("{lo}-{hi}SM")
        } else {
            format!("{lo}-{hi} SM")
        }),
        (Some(lo), None) => Some(if short {
            format!("{lo}SM+")
        } else {
            format!(">={lo} SM")
        }),
        (None, Some(hi)) => Some(if short {
            format!("<={hi}SM")
        } else {
            format!("<={hi} SM")
        }),
        (None, None) => None,
    }
}

fn format_pcie_bw_constraint(bw_gbps: f64, short: bool) -> String {
    let num = if (bw_gbps - bw_gbps.round()).abs() < 0.05 {
        format!("{:.0}", bw_gbps.round())
    } else {
        format!("{bw_gbps:.1}")
    };
    if short {
        format!("{num}G/s+")
    } else {
        format!(">={num}GB/s")
    }
}

fn known_compute_cap_for_class(class: &str) -> Option<[u32; 2]> {
    match class {
        "rtx_5090"
        | "rtx_5080"
        | "rtx_5070_ti"
        | "rtx_5070"
        | "rtx_pro_6000"
        | "rtx_pro_5000"
        | "rtx_pro_4500"
        | "rtx_pro_4000" => Some([12, 0]),
        "b100" | "b200" | "b300" | "gb200" | "gb300" => Some([10, 0]),
        "h100" | "h200" => Some([9, 0]),
        "rtx_4090" | "rtx_4080" | "rtx_6000_ada" | "l40s" | "l40" | "l4" => Some([8, 9]),
        "rtx_3090" | "rtx_a6000" | "rtx_a5000" | "rtx_a4000" | "a10" | "a10g" => Some([8, 6]),
        "a100" => Some([8, 0]),
        "t4" => Some([7, 5]),
        "v100" => Some([7, 0]),
        _ => None,
    }
}

fn local_card_model(local_card: Option<&Card>, short: bool) -> Option<String> {
    let card = local_card?;
    if !card.name.trim().is_empty() && !card.unsupported.iter().any(|f| f == "name") {
        return Some(format_gpu_model(&card.name, short));
    }
    card.gpu_class
        .as_deref()
        .filter(|c| !c.trim().is_empty())
        .map(|c| format_gpu_class(c, short))
}

/// Evaluates whether the local `Card` satisfies `target` and `declared_vram` using the same
/// hardware affinity semantics enforced by `switch::external::match_gpu_hardware_spec`.
pub fn local_card_satisfies_target(
    card: &Card,
    target: &ExecutionTarget,
    declared_vram: u64,
) -> bool {
    if !target.allow_local {
        return false;
    }
    if let Some(pin) = target.gpu_id.as_deref() {
        if pin != "local" {
            return false;
        }
    }
    let req_vram = declared_vram.max(target.min_vram_bytes.unwrap_or(0));
    let total_vram = card.memory_total_mib.saturating_mul(1 << 20);
    if req_vram > 0 && total_vram > 0 && total_vram < req_vram {
        return false;
    }
    let card_class = card
        .gpu_class
        .as_deref()
        .map(normalize_gpu_class)
        .filter(|s| !s.is_empty())
        .or_else(|| infer_gpu_class(&card.name));
    if !target.allowed_gpu_classes.is_empty() {
        let Some(ref cls) = card_class else {
            return false;
        };
        if !target
            .allowed_gpu_classes
            .iter()
            .any(|allowed| normalize_gpu_class(allowed) == *cls)
        {
            return false;
        }
    }
    let cc = card
        .compute_cap
        .or_else(|| card_class.as_deref().and_then(known_compute_cap_for_class));
    if !target.allowed_compute_caps.is_empty()
        && !cc.is_some_and(|c| target.allowed_compute_caps.contains(&c))
    {
        return false;
    }
    if let Some(min_cc) = target.min_compute_cap {
        if !cc.is_some_and(|c| c >= min_cc) {
            return false;
        }
    }
    if let Some(exact_cc) = target.exact_compute_cap {
        if cc != Some(exact_cc) {
            return false;
        }
    }
    if let Some(min_sm) = target.min_sm_count {
        if let Some(sm) = card.sm_count {
            if sm < min_sm {
                return false;
            }
        }
    }
    if let Some(max_sm) = target.max_sm_count {
        if let Some(sm) = card.sm_count {
            if sm > max_sm {
                return false;
            }
        }
    }
    if let Some(min_bw) = target.min_pcie_bw_gbps {
        if let Some(bw) = card.pcie_bw_gbps {
            if bw < min_bw {
                return false;
            }
        }
    }
    if let Some(min_gen) = target.min_pci_gen {
        if let Some(gen_num) = card.pci_gen {
            if gen_num < min_gen {
                return false;
            }
        }
    }
    if let Some(min_lanes) = target.min_gpu_lanes {
        if let Some(lanes) = card.gpu_lanes {
            if lanes < min_lanes {
                return false;
            }
        }
    }
    if let Some(sub) = target.gpu_name_contains.as_deref() {
        if !card.name.trim().is_empty()
            && !card.name.to_ascii_lowercase().contains(&sub.to_ascii_lowercase())
        {
            return false;
        }
    }
    true
}

/// Formats an `ExecutionTarget`'s GPU requirement for the `GPU` column in either full or short
/// mode (covering pinned GPU IDs, 1/2/3+ classes, SM compute-cap constraints, min VRAM, SM count,
/// PCIe bandwidth, name substring, combined constraints, local-only, and unconstrained `"any"`).
pub fn format_gpu_requirement(
    target: Option<&ExecutionTarget>,
    local_card: Option<&Card>,
    external_gpus: &[ExternalGpuView],
    short: bool,
) -> String {
    let ctx = GpuDisplayContext::new(
        local_card,
        external_gpus,
        MachineAliasRegistry::from_external_gpus(None, external_gpus),
    );
    ctx.gpu_requirement(target, short)
}

/// Formats a job's `GPU` column cell (running/finished assigned GPU model, queued/preparing
/// requirement, local-only card model, or `"any"`).
pub fn format_job_gpu(
    job: &OwnJob,
    local_card: Option<&Card>,
    external_gpus: &[ExternalGpuView],
    short: bool,
) -> String {
    let ctx = GpuDisplayContext::new(
        local_card,
        external_gpus,
        MachineAliasRegistry::from_external_gpus(None, external_gpus),
    );
    ctx.job_gpu(job, short)
}

/// Formats a job's `PROVIDER` column cell (`"local"`, `"auto"`, `"ext"`, `"Google Colab"` /
/// `"G Colab"`, `"Google Colab #2"` / `"G Colab #2"`, `"Nebius:0"`, `"Nebius #2:1"`).
pub fn format_job_provider(
    job: &OwnJob,
    local_card: Option<&Card>,
    external_gpus: &[ExternalGpuView],
    short: bool,
) -> String {
    let ctx = GpuDisplayContext::new(
        local_card,
        external_gpus,
        MachineAliasRegistry::from_external_gpus(None, external_gpus),
    );
    ctx.job_provider(job, short)
}

/// Builds a rich hover tooltip for the job's `PROVIDER` cell containing full machine alias, raw
/// `gpu_id`, instance UID, billing account, trust/spot tier, and routing rules.
pub fn format_provider_tooltip(
    job: &OwnJob,
    local_card: Option<&Card>,
    external_gpus: &[ExternalGpuView],
) -> Tooltip {
    let ctx = GpuDisplayContext::new(
        local_card,
        external_gpus,
        MachineAliasRegistry::from_external_gpus(None, external_gpus),
    );
    ctx.provider_tooltip(job)
}

/// Builds a rich hover tooltip for the job's `GPU` cell containing full NVML model name, device
/// alias, raw `gpu_id`, compute architecture, VRAM, and every hardware requirement rule.
pub fn format_gpu_tooltip(
    job: &OwnJob,
    local_card: Option<&Card>,
    external_gpus: &[ExternalGpuView],
) -> Tooltip {
    let ctx = GpuDisplayContext::new(
        local_card,
        external_gpus,
        MachineAliasRegistry::from_external_gpus(None, external_gpus),
    );
    ctx.gpu_tooltip(job)
}

/// Formats an OpSec clearance boolean as `"yes"` or `"no"` (matching the `COOP` column).
pub fn format_opsec(opsec: bool) -> &'static str {
    if opsec {
        "yes"
    } else {
        "no"
    }
}

/// Shorthand OpSec clearance (`"Y"` / `"N"`, matching `COOP` in short mode).
pub fn format_opsec_short(opsec: bool) -> &'static str {
    if opsec {
        "Y"
    } else {
        "N"
    }
}

/// Formats a job's `OPSEC` column cell (`"yes"` / `"no"` in full mode, `"Y"` / `"N"` in short).
pub fn format_job_opsec(job: &OwnJob, short: bool) -> &'static str {
    let cleared = job
        .execution_target
        .as_ref()
        .is_some_and(ExecutionTarget::effective_opsec);
    if short {
        format_opsec_short(cleared)
    } else {
        format_opsec(cleared)
    }
}

/// Decodes an NVML throttle bitmask into compact human-readable labels (`"none"`, `"idle"`,
/// `"power"`, `"thermal"`, `"hw"`, `"setting"`, or comma-joined combinations).
pub fn format_throttle_bits(bits: u64) -> String {
    let reasons = throttle_reasons_from_bits(bits);
    let (mut power, mut thermal, mut hw, mut setting, mut idle) =
        (false, false, false, false, false);
    for r in reasons {
        match r.cause {
            ThrottleCause::Power => power = true,
            ThrottleCause::Heat => thermal = true,
            ThrottleCause::Hardware => hw = true,
            ThrottleCause::Setting => setting = true,
            ThrottleCause::Idle => idle = true,
        }
    }
    let mut limiting: Vec<&'static str> = Vec::new();
    if power {
        limiting.push("power");
    }
    if thermal {
        limiting.push("thermal");
    }
    if hw {
        limiting.push("hw");
    }
    if setting {
        limiting.push("setting");
    }
    if !limiting.is_empty() {
        limiting.join(",")
    } else if idle {
        "idle".into()
    } else {
        "none".into()
    }
}

// ---- Pre-indexed display context for O(1) per-row formatting ----

#[derive(Debug, Clone)]
struct MachineMeta {
    provider: String,
    instance_id: String,
    canonical_machine_id: String,
    alias: String,
    /// Disambiguation index (`1`, `2`, ...) when >1 machines of this provider are active.
    provider_index: u32,
    provider_machine_count: usize,
    gpu_count: usize,
    homogeneous_model_name: Option<String>,
    account: Option<String>,
    trusted: bool,
    interruptible: bool,
}

/// Pre-indexed snapshot context shared across the top panel and every row of a status frame so
/// `status --live` formats `PROVIDER`, `GPU`, tooltips, and the unified machine/GPU panel with
/// consistent aliases and zero redundant scans.
#[derive(Debug, Clone)]
pub struct GpuDisplayContext {
    local_card: Option<Card>,
    registry: MachineAliasRegistry,
    machines: Vec<MachineMeta>,
    machine_by_gpu_id: HashMap<String, (usize, u32)>,
    gpu_by_id: HashMap<String, ExternalGpuView>,
}

impl GpuDisplayContext {
    /// Builds a display context directly from a `Status` snapshot.
    pub fn from_status(status: &Status, local_override: Option<&str>) -> Self {
        let local_card = match &status.card {
            Telemetry::Read(card) => Some(card.clone()),
            Telemetry::Unavailable { .. } => None,
        };
        let registry = MachineAliasRegistry::from_external_gpus(local_override, &status.external_gpus);
        Self::new(local_card.as_ref(), &status.external_gpus, registry)
    }

    /// Builds a display context from an explicit local card, external GPU list, and alias registry.
    pub fn new(
        local_card: Option<&Card>,
        external_gpus: &[ExternalGpuView],
        mut registry: MachineAliasRegistry,
    ) -> Self {
        let grouped = group_external_machines(external_gpus);
        let mut provider_counts: HashMap<String, usize> = HashMap::new();
        for (provider, _, _) in &grouped {
            *provider_counts.entry(provider_slug(provider)).or_insert(0) += 1;
        }
        let mut provider_seen: HashMap<String, u32> = HashMap::new();
        let mut machines = Vec::with_capacity(grouped.len());
        let mut machine_by_gpu_id = HashMap::with_capacity(external_gpus.len());
        let mut gpu_by_id = HashMap::with_capacity(external_gpus.len());

        for (provider, instance_id, slots) in grouped {
            let slug = provider_slug(&provider);
            let ordinal_in_provider = {
                let c = provider_seen.entry(slug.clone()).or_insert(0);
                *c += 1;
                *c
            };
            let explicit = slots.iter().find_map(|g| g.machine_alias.as_deref());
            let alias = registry.register_machine(&provider, &instance_id, explicit);
            let provider_index = alias_number_suffix(&alias).unwrap_or(ordinal_in_provider);
            let provider_machine_count = provider_counts.get(&slug).copied().unwrap_or(1);
            let gpu_count = slots.len();
            let first_model = slots.first().map(|g| g.name.as_str());
            let homogeneous_model_name = first_model.and_then(|first| {
                let first_short = short_gpu_model(first);
                slots
                    .iter()
                    .all(|g| short_gpu_model(&g.name) == first_short)
                    .then(|| first.to_string())
            });
            let account = slots
                .iter()
                .find_map(|g| g.billing.as_ref().map(|b| b.account.clone()));
            let trusted = slots.iter().all(|g| g.trusted);
            let interruptible = slots.iter().any(|g| g.interruptible);
            let canonical_machine_id = format_machine_id(&provider, &instance_id);
            let machine_idx = machines.len();
            for g in &slots {
                machine_by_gpu_id.insert(g.gpu_id.clone(), (machine_idx, g.device_ordinal));
                gpu_by_id.insert(g.gpu_id.clone(), (*g).clone());
            }
            machines.push(MachineMeta {
                provider,
                instance_id,
                canonical_machine_id,
                alias,
                provider_index,
                provider_machine_count,
                gpu_count,
                homogeneous_model_name,
                account,
                trusted,
                interruptible,
            });
        }

        Self {
            local_card: local_card.cloned(),
            registry,
            machines,
            machine_by_gpu_id,
            gpu_by_id,
        }
    }

    pub fn registry(&self) -> &MachineAliasRegistry {
        &self.registry
    }

    pub fn local_machine_alias(&self) -> &str {
        self.registry.local_alias()
    }

    pub fn local_device_id(&self, ordinal: u32) -> String {
        self.registry.local_device_id(ordinal)
    }

    pub fn machine_alias(&self, provider: &str, instance_id: &str) -> String {
        self.registry.alias_or_fallback(provider, instance_id)
    }

    pub fn device_id(&self, gpu: &ExternalGpuView) -> String {
        self.registry.device_id_for_gpu(gpu)
    }

    fn find_machine_for_prepared(&self, prepared_machine: &str) -> Option<&MachineMeta> {
        let needle = prepared_machine.trim();
        if let Some(&(idx, _)) = self.machine_by_gpu_id.get(needle) {
            return self.machines.get(idx);
        }
        self.machines.iter().find(|m| {
            m.canonical_machine_id == needle
                || m.instance_id == needle
                || m.alias.eq_ignore_ascii_case(needle)
        })
    }

    fn format_machine_provider(
        &self,
        m: &MachineMeta,
        device_ordinal: Option<u32>,
        short: bool,
    ) -> String {
        let mut out = format_provider_name(&m.provider, short);
        if m.provider_machine_count > 1 {
            out.push_str(&format!(" #{}", m.provider_index));
        }
        if let Some(ord) = device_ordinal {
            if m.gpu_count > 1 {
                out.push_str(&format!(":{ord}"));
            }
        }
        out
    }

    /// Formats a job's `PROVIDER` column cell in full or short mode.
    pub fn job_provider(&self, job: &OwnJob, short: bool) -> String {
        if let Some(gpu_id) = job.assigned_gpu.as_deref() {
            if gpu_id == "local" {
                return "local".into();
            }
            if let Some(&(m_idx, ord)) = self.machine_by_gpu_id.get(gpu_id) {
                return self.format_machine_provider(&self.machines[m_idx], Some(ord), short);
            }
            let (prov, ord) = parse_provider_and_ordinal_from_id(gpu_id);
            if let Some(p) = prov {
                let mut label = format_provider_name(p, short);
                if let Some(o) = ord.filter(|&o| o > 0) {
                    label.push_str(&format!(":{o}"));
                }
                return label;
            }
            return "ext".into();
        }

        if let Some(prepared) = job.prepared_machine.as_deref() {
            if prepared == "local" {
                return "local".into();
            }
            if let Some(m) = self.find_machine_for_prepared(prepared) {
                // While preparing/ready on a multi-GPU machine, omit `:ordinal`.
                return self.format_machine_provider(m, None, short);
            }
            let (prov, _) = parse_provider_and_ordinal_from_id(prepared);
            if let Some(p) = prov {
                return format_provider_name(p, short);
            }
            return "ext".into();
        }

        let Some(target) = job.execution_target.as_ref() else {
            return "local".into();
        };
        if target.allow_local && !target.allow_external {
            return "local".into();
        }
        if !target.allow_local && target.allow_external {
            if let Some(pinned) = target.gpu_id.as_deref() {
                if let Some(&(m_idx, ord)) = self.machine_by_gpu_id.get(pinned) {
                    return self.format_machine_provider(&self.machines[m_idx], Some(ord), short);
                }
                if let Some(m) = self.find_machine_for_prepared(pinned) {
                    return self.format_machine_provider(m, None, short);
                }
                let (prov, _) = parse_provider_and_ordinal_from_id(pinned);
                if let Some(p) = prov {
                    return format_provider_name(p, short);
                }
            }
            return "ext".into();
        }
        if target.allow_local && target.allow_external {
            if let Some(card) = self.local_card.as_ref() {
                if !local_card_satisfies_target(card, target, job.vram) {
                    return "ext".into();
                }
            }
            return "auto".into();
        }
        "none".into()
    }

    /// Formats an `ExecutionTarget`'s hardware requirement for the `GPU` column.
    pub fn gpu_requirement(&self, target: Option<&ExecutionTarget>, short: bool) -> String {
        let Some(t) = target else {
            return local_card_model(self.local_card.as_ref(), short)
                .unwrap_or_else(|| "local".into());
        };

        // Case 9: pinned GPU ID -> resolved model if known, else compact alias (never raw UID).
        if let Some(pinned) = t.gpu_id.as_deref() {
            if pinned == "local" {
                return local_card_model(self.local_card.as_ref(), short)
                    .unwrap_or_else(|| "local".into());
            }
            if let Some(gpu) = self.gpu_by_id.get(pinned) {
                return format_gpu_model(&gpu.name, short);
            }
            if let Some(m) = self.find_machine_for_prepared(pinned) {
                if let Some(model) = m.homogeneous_model_name.as_deref() {
                    return format_gpu_model(model, short);
                }
                return m.alias.clone();
            }
            let (prov, ord) = parse_provider_and_ordinal_from_id(pinned);
            if let Some(p) = prov {
                let slug = provider_slug(p);
                return match ord {
                    Some(o) => format!("{slug}:{o}"),
                    None => slug,
                };
            }
            return match ord {
                Some(o) => format!("ext:{o}"),
                None => "ext".into(),
            };
        }

        let class_part = format_allowed_gpu_classes(&t.allowed_gpu_classes, short);
        let cc_part = format_target_compute_cap(t);
        let sm_part = format_sm_count_constraint(t.min_sm_count, t.max_sm_count, short);
        let pcie_part = t
            .min_pcie_bw_gbps
            .map(|bw| format_pcie_bw_constraint(bw, short));
        let name_part = t
            .gpu_name_contains
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let clean = printable(s);
                let lim = if short { 8 } else { 14 };
                format!("~{}", truncate_chars(&clean, lim))
            });

        let other_count = usize::from(class_part.is_some())
            + usize::from(cc_part.is_some())
            + usize::from(sm_part.is_some())
            + usize::from(pcie_part.is_some())
            + usize::from(name_part.is_some());

        let vram_part = t
            .min_vram_bytes
            .filter(|&b| b > 0)
            .map(|b| format_min_vram_constraint(b, other_count > 0, short));

        let mut parts = Vec::with_capacity(6);
        if let Some(p) = class_part {
            parts.push(p);
        }
        if let Some(p) = cc_part {
            parts.push(p);
        }
        if let Some(p) = vram_part {
            parts.push(p);
        }
        if let Some(p) = sm_part {
            parts.push(p);
        }
        if let Some(p) = pcie_part {
            parts.push(p);
        }
        if let Some(p) = name_part {
            parts.push(p);
        }

        if !parts.is_empty() {
            return parts.join(" ");
        }

        // Case 10: local-only without extra hardware filter.
        if !t.allow_external {
            return local_card_model(self.local_card.as_ref(), short)
                .unwrap_or_else(|| "local".into());
        }

        // Case 11: unconstrained (or external-only with no hardware filter).
        "any".into()
    }

    /// Formats a job's `GPU` column cell in full or short mode.
    pub fn job_gpu(&self, job: &OwnJob, short: bool) -> String {
        // Case 1: running or finished on an assigned GPU -> actual GPU's model name.
        if let Some(gpu_id) = job.assigned_gpu.as_deref() {
            if gpu_id == "local" {
                return local_card_model(self.local_card.as_ref(), short)
                    .unwrap_or_else(|| "local".into());
            }
            if let Some(gpu) = self.gpu_by_id.get(gpu_id) {
                return format_gpu_model(&gpu.name, short);
            }
            // Historical/torn-down external GPU: never leak raw UID.
            if let Some(t) = job.execution_target.as_ref() {
                if t.allowed_gpu_classes.len() == 1 {
                    return format_gpu_class(&t.allowed_gpu_classes[0], short);
                }
            }
            if let Some(inferred) = infer_known_gpu_from_id(gpu_id) {
                return format_gpu_class(inferred, short);
            }
            return "ext".into();
        }

        // Queued / preparing: explicit hardware requirements take priority (Cases 2-9).
        let has_hw_filter = job.execution_target.as_ref().is_some_and(has_hardware_filter);
        if !has_hw_filter {
            if let Some(prepared) = job.prepared_machine.as_deref() {
                if prepared == "local" {
                    return local_card_model(self.local_card.as_ref(), short)
                        .unwrap_or_else(|| "local".into());
                }
                if let Some(m) = self.find_machine_for_prepared(prepared) {
                    if let Some(model) = m.homogeneous_model_name.as_deref() {
                        return format_gpu_model(model, short);
                    }
                }
            }
        }

        self.gpu_requirement(job.execution_target.as_ref(), short)
    }

    /// Hover tooltip for a job's `PROVIDER` column cell (includes raw UIDs, account, alias, and
    /// routing rules kept out of the table cell).
    pub fn provider_tooltip(&self, job: &OwnJob) -> Tooltip {
        let mut lines = Vec::new();
        let display = self.job_provider(job, false);
        lines.push(format!("provider: {display}"));

        if let Some(gpu_id) = job.assigned_gpu.as_deref() {
            if gpu_id == "local" {
                lines.push(format!("machine:  {}", self.registry.local_alias()));
                lines.push(format!("device:   {}", self.registry.local_device_id(0)));
                lines.push("gpu_id:   local".into());
            } else if let Some(&(m_idx, ord)) = self.machine_by_gpu_id.get(gpu_id) {
                let m = &self.machines[m_idx];
                lines.push(format!("machine:  {}", m.alias));
                lines.push(format!("device:   {}:{ord}", m.alias));
                lines.push(format!("gpu_id:   {}", printable(gpu_id)));
                lines.push(format!("instance: {}", printable(&m.instance_id)));
                if let Some(acc) = m.account.as_deref() {
                    lines.push(format!("account:  {}", printable(acc)));
                }
                let tier = if m.interruptible { "spot" } else { "fixed" };
                let trust = if m.trusted { "trusted" } else { "untrusted" };
                lines.push(format!("type:     {tier} {trust}"));
            } else {
                lines.push(format!("gpu_id:   {}", printable(gpu_id)));
            }
        } else if let Some(prepared) = job.prepared_machine.as_deref() {
            if let Some(m) = self.find_machine_for_prepared(prepared) {
                lines.push(format!("prepared: {} ({})", m.alias, printable(&m.instance_id)));
                if let Some(acc) = m.account.as_deref() {
                    lines.push(format!("account:  {}", printable(acc)));
                }
            } else {
                lines.push(format!("prepared: {}", printable(prepared)));
            }
        }

        if let Some(t) = job.execution_target.as_ref() {
            if let Some(runner) = t.runner.as_deref() {
                lines.push(format!("runner:   {}", printable(runner)));
            }
            lines.push(format!(
                "routing:  local={}, external={}, prefer_external={}",
                t.allow_local,
                t.allow_external,
                t.effective_prefer_external()
            ));
            lines.push(format!("opsec:    {}", format_opsec(t.effective_opsec())));
            if let Some(pin) = t.gpu_id.as_deref() {
                lines.push(format!("pinned:   {}", printable(pin)));
            }
            if t.allow_local && t.allow_external {
                if let Some(card) = self.local_card.as_ref() {
                    if !local_card_satisfies_target(card, t, job.vram) {
                        lines.push(format!(
                            "local:    incompatible ({})",
                            short_gpu_model(&card.name)
                        ));
                    }
                }
            }
        } else {
            lines.push("routing:  local only".into());
        }

        Tooltip {
            title: Some("PROVIDER".into()),
            lines,
            wrap: false,
        }
    }

    /// Hover tooltip for a job's `GPU` column cell (includes full model name, device alias, raw
    /// `gpu_id`, compute capability, VRAM, and full unconstrained list of hardware rules).
    pub fn gpu_tooltip(&self, job: &OwnJob) -> Tooltip {
        let mut lines = Vec::new();
        if let Some(gpu_id) = job.assigned_gpu.as_deref() {
            if gpu_id == "local" {
                lines.push(format!("device:   {}", self.registry.local_device_id(0)));
                if let Some(card) = self.local_card.as_ref() {
                    if !card.name.trim().is_empty() {
                        lines.push(format!("model:    {}", printable(&card.name)));
                    }
                    if let Some(cls) = card
                        .gpu_class
                        .clone()
                        .filter(|c| !c.trim().is_empty())
                        .or_else(|| infer_gpu_class(&card.name))
                    {
                        lines.push(format!("class:    {cls}"));
                    }
                    if let Some(cc) = card.compute_cap {
                        lines.push(format!("arch:     sm{} ({}.{})", sm_digits(cc), cc[0], cc[1]));
                    }
                    if card.memory_total_mib > 0 {
                        lines.push(format!(
                            "vram:     {:.1} GiB ({} MiB)",
                            card.memory_total_mib as f64 / 1024.0,
                            card.memory_total_mib
                        ));
                    }
                }
            } else if let Some(gpu) = self.gpu_by_id.get(gpu_id) {
                lines.push(format!("device:   {}", self.registry.device_id_for_gpu(gpu)));
                lines.push(format!("gpu_id:   {}", printable(&gpu.gpu_id)));
                lines.push(format!("model:    {}", printable(&gpu.name)));
                lines.push(format!("class:    {}", printable(&gpu.gpu_class)));
                lines.push(format!(
                    "arch:     sm{} ({}.{})",
                    sm_digits(gpu.compute_cap),
                    gpu.compute_cap[0],
                    gpu.compute_cap[1]
                ));
                let mib = gpu.vram_total_bytes >> 20;
                lines.push(format!(
                    "vram:     {:.1} GiB ({mib} MiB)",
                    mib as f64 / 1024.0
                ));
            } else {
                lines.push(format!("gpu_id:   {}", printable(gpu_id)));
            }
        }

        if let Some(t) = job.execution_target.as_ref() {
            if !t.allowed_gpu_classes.is_empty() {
                let pretty: Vec<String> = t
                    .allowed_gpu_classes
                    .iter()
                    .map(|c| format!("{} ({c})", format_gpu_class(c, false)))
                    .collect();
                lines.push(format!("classes:  {}", pretty.join(", ")));
            }
            if !t.allowed_compute_caps.is_empty() {
                let caps: Vec<String> = t
                    .allowed_compute_caps
                    .iter()
                    .map(|cc| format!("sm{} ({}.{})", sm_digits(*cc), cc[0], cc[1]))
                    .collect();
                lines.push(format!("archs:    {}", caps.join(", ")));
            }
            if let Some(cc) = t.exact_compute_cap {
                lines.push(format!(
                    "exact cc: sm{} ({}.{})",
                    sm_digits(cc),
                    cc[0],
                    cc[1]
                ));
            } else if let Some(cc) = t.min_compute_cap {
                lines.push(format!(
                    "min cc:   sm{}+ ({}.{})",
                    sm_digits(cc),
                    cc[0],
                    cc[1]
                ));
            }
            if let Some(v) = t.min_vram_bytes.filter(|&b| b > 0) {
                lines.push(format!("min vram: {}", format_vram_amount(v)));
            }
            match (t.min_sm_count, t.max_sm_count) {
                (Some(lo), Some(hi)) => lines.push(format!("sm count: {lo}..={hi}")),
                (Some(lo), None) => lines.push(format!("min sm:   {lo}")),
                (None, Some(hi)) => lines.push(format!("max sm:   {hi}")),
                (None, None) => {}
            }
            if let Some(bw) = t.min_pcie_bw_gbps {
                lines.push(format!("min pcie: {bw:.1} GB/s"));
            }
            match (t.min_pci_gen, t.min_gpu_lanes) {
                (Some(g), Some(l)) => lines.push(format!("pcie:     Gen{g} x{l}+")),
                (Some(g), None) => lines.push(format!("pcie:     Gen{g}+")),
                (None, Some(l)) => lines.push(format!("pcie:     x{l}+")),
                (None, None) => {}
            }
            if let Some(ram) = t.min_host_ram_bytes.filter(|&b| b > 0) {
                lines.push(format!("host ram: {}+", format_vram_amount(ram)));
            }
            if let Some(allow_int) = t.allow_interruptible {
                lines.push(format!("spot:     {}", if allow_int { "allowed" } else { "disallowed" }));
            }
            if t.allow_china {
                lines.push("china:    allowed (inference)".into());
            }
            if let Some(sub) = t.gpu_name_contains.as_deref() {
                lines.push(format!("name has: {}", printable(sub)));
            }
            if let Some(pin) = t.gpu_id.as_deref() {
                lines.push(format!("pinned:   {}", printable(pin)));
            }
        }

        if lines.is_empty() {
            lines.push(format!("gpu:      {}", self.job_gpu(job, false)));
        }

        Tooltip {
            title: Some("GPU".into()),
            lines,
            wrap: false,
        }
    }

    /// Compact detail lines for `gpu-run status <id>`, combining human-readable provider/GPU labels
    /// with full machine alias, raw `gpu_id`, account, and routing metadata.
    pub fn job_device_detail_lines(&self, job: &OwnJob) -> Vec<String> {
        let mut out = vec![
            format!("provider: {}", self.job_provider(job, false)),
            format!("gpu: {}", self.job_gpu(job, false)),
            format!("opsec: {}", format_job_opsec(job, false)),
        ];
        if let Some(gpu_id) = job.assigned_gpu.as_deref() {
            if gpu_id == "local" {
                out.push(format!("device: {} (local)", self.registry.local_device_id(0)));
            } else if let Some(&(m_idx, ord)) = self.machine_by_gpu_id.get(gpu_id) {
                let m = &self.machines[m_idx];
                let acc = m
                    .account
                    .as_deref()
                    .map(|a| format!(", account: {}", printable(a)))
                    .unwrap_or_default();
                out.push(format!(
                    "device: {}:{ord} (gpu_id: {}, instance: {}{acc})",
                    m.alias,
                    printable(gpu_id),
                    printable(&m.instance_id)
                ));
            } else {
                out.push(format!("device: {}", printable(gpu_id)));
            }
        } else if let Some(prepared) = job.prepared_machine.as_deref() {
            if let Some(m) = self.find_machine_for_prepared(prepared) {
                out.push(format!(
                    "prepared machine: {} (instance: {})",
                    m.alias,
                    printable(&m.instance_id)
                ));
            } else {
                out.push(format!("prepared machine: {}", printable(prepared)));
            }
        }
        out
    }

    /// Renders the unified `MACHINE` + `GPU` + indented active-process panel plus abnormal-only
    /// plugin warning lines using the current wall-clock timestamp.
    pub fn render_panel(&self, status: &Status) -> Vec<String> {
        self.render_panel_at(status, now_unix())
    }

    /// Renders the unified top panel at an explicit Unix timestamp `now` (for deterministic tests).
    pub fn render_panel_at(&self, status: &Status, now: f64) -> Vec<String> {
        render_unified_machines_panel_with_context(self, status, now)
    }

    /// Renders the rich styled top panel (with background hierarchy, semantic telemetry colors,
    /// mini utilization/VRAM/RAM bars, recessed per-GPU process tree, and tinted warning strips)
    /// for `gpu-run status --live`.
    pub fn render_live_panel(&self, status: &Status) -> Vec<Line<'static>> {
        self.render_live_panel_with_tooltips(status).0
    }

    /// Deterministic timestamp variant of [`Self::render_live_panel`].
    pub fn render_live_panel_at(&self, status: &Status, now: f64) -> Vec<Line<'static>> {
        self.render_live_panel_with_tooltips_at(status, now).0
    }

    /// Renders the rich styled top panel alongside 1:1 per-row hover [`Tooltip`]s (machine headers
    /// and active GPU job rows expose detailed `#M #d Xh#Xm#Xs` durations and full metadata).
    pub fn render_live_panel_with_tooltips(
        &self,
        status: &Status,
    ) -> (Vec<Line<'static>>, Vec<Option<Tooltip>>) {
        self.render_live_panel_with_tooltips_at(status, now_unix())
    }

    /// Deterministic timestamp variant of [`Self::render_live_panel_with_tooltips`].
    pub fn render_live_panel_with_tooltips_at(
        &self,
        status: &Status,
        now: f64,
    ) -> (Vec<Line<'static>>, Vec<Option<Tooltip>>) {
        render_live_machines_panel_with_context(self, status, now)
    }
}

fn has_hardware_filter(t: &ExecutionTarget) -> bool {
    t.gpu_id.is_some()
        || !t.allowed_gpu_classes.is_empty()
        || !t.allowed_compute_caps.is_empty()
        || t.min_compute_cap.is_some()
        || t.exact_compute_cap.is_some()
        || t.min_vram_bytes.is_some_and(|b| b > 0)
        || t.min_sm_count.is_some()
        || t.max_sm_count.is_some()
        || t.min_pcie_bw_gbps.is_some()
        || t.min_pci_gen.is_some()
        || t.min_gpu_lanes.is_some()
        || t.min_host_ram_bytes.is_some_and(|b| b > 0)
        || t.gpu_name_contains
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
}

fn infer_known_gpu_from_id(gpu_id: &str) -> Option<&'static str> {
    let compact: String = gpu_id
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if compact.contains("rtxpro6000") || compact.contains("rtx6000pro") {
        Some("rtx_pro_6000")
    } else if compact.contains("rtxpro5000") || compact.contains("rtx5000pro") {
        Some("rtx_pro_5000")
    } else if compact.contains("rtxpro4500") || compact.contains("rtx4500pro") {
        Some("rtx_pro_4500")
    } else if compact.contains("rtxpro4000") || compact.contains("rtx4000pro") {
        Some("rtx_pro_4000")
    } else if compact.contains("rtx6000ada") {
        Some("rtx_6000_ada")
    } else if compact.contains("rtxa6000") {
        Some("rtx_a6000")
    } else if compact.contains("rtxa5000") {
        Some("rtx_a5000")
    } else if compact.contains("rtxa4000") {
        Some("rtx_a4000")
    } else if compact.contains("rtx5090") {
        Some("rtx_5090")
    } else if compact.contains("rtx5080") {
        Some("rtx_5080")
    } else if compact.contains("rtx5070ti") {
        Some("rtx_5070_ti")
    } else if compact.contains("rtx5070") {
        Some("rtx_5070")
    } else if compact.contains("rtx4090") {
        Some("rtx_4090")
    } else if compact.contains("rtx4080") {
        Some("rtx_4080")
    } else if compact.contains("rtx3090") {
        Some("rtx_3090")
    } else if compact.contains("gb300") {
        Some("gb300")
    } else if compact.contains("gb200") {
        Some("gb200")
    } else if compact.contains("b300") {
        Some("b300")
    } else if compact.contains("b200") {
        Some("b200")
    } else if compact.contains("h200") {
        Some("h200")
    } else if compact.contains("h100") {
        Some("h100")
    } else if compact.contains("a100") {
        Some("a100")
    } else if compact.contains("l40s") {
        Some("l40s")
    } else {
        None
    }
}

// ---- Abnormal-only plugin warning helper ----

/// Returns true when a plugin reports an abnormal state (`paused`, `error`, `degraded`, circuit
/// breaker, failure, etc.) rather than healthy `active`/`idle` operation.
pub fn is_plugin_abnormal(plugin: &ExternalPluginView) -> bool {
    let state_lower = plugin
        .state
        .as_deref()
        .unwrap_or("active")
        .trim()
        .to_ascii_lowercase();
    let healthy_state = matches!(
        state_lower.as_str(),
        "" | "active" | "idle" | "ok" | "ready" | "healthy" | "running" | "connected" | "watching"
    );
    if !healthy_state {
        return true;
    }
    summary_reports_failure(&plugin.summary)
}

fn summary_reports_failure(summary: &str) -> bool {
    let lower = summary.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    // Strip explicit zero-error / healthy-breaker phrases so healthy summaries never false-positive.
    let scrubbed = [
        "0 errors",
        "0 error",
        "no errors",
        "no error",
        "errors: 0",
        "errors=0",
        "0 failures",
        "0 failed",
        "no failures",
        "failures: 0",
        "failures=0",
        "circuit breaker closed",
        "circuit breaker: closed",
        "circuit breaker=closed",
        "circuit breaker ok",
        "circuit breaker: ok",
        "breaker closed",
        "breaker: closed",
        "breaker=closed",
        "breaker ok",
        "breaker: ok",
    ]
    .iter()
    .fold(lower, |acc, benign| acc.replace(benign, " "));

    let abnormal_markers = [
        "circuit breaker",
        "circuit-breaker",
        "circuit_breaker",
        "breaker open",
        "breaker tripped",
        "tripped",
        "degraded",
        "paused",
        "backoff",
        "failed",
        "failure",
        "error:",
        "fatal",
        "panic",
        "crash",
        "quota exceeded",
        "unauthorized",
        "forbidden",
        "unreachable",
    ];
    if abnormal_markers.iter().any(|m| scrubbed.contains(m)) {
        return true;
    }
    // Standalone word "error" or "errors" (after scrubbing "0 errors" / "no errors").
    scrubbed
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| matches!(w, "error" | "errors" | "fault" | "unhealthy"))
}

fn format_provider_warning_body(p: &ExternalPluginView) -> String {
    let name = printable(p.plugin.trim());
    let state = printable(
        p.state
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("degraded"),
    );
    let state_lower = state.to_ascii_lowercase();
    let summary = printable(p.summary.trim());
    let lead = if state_lower == "paused" {
        format!("{name} auto-provisioning paused")
    } else if matches!(
        state_lower.as_str(),
        "" | "active" | "idle" | "ok" | "ready" | "healthy" | "running" | "connected" | "watching"
    ) {
        format!("{name} provider warning")
    } else {
        format!("{name} provider {state}")
    };
    if summary.is_empty() {
        lead
    } else {
        format!(
            "{lead}: {}",
            truncate_ellipsis(&summary, MAX_WARNING_SUMMARY_CHARS)
        )
    }
}

/// Emits compact warning lines ONLY for providers in an abnormal state (`paused`, `error`,
/// `degraded`, circuit breaker, failure). Returns an empty `Vec` when all providers are healthy,
/// and never renders a `PLUGIN` table header or raw `plugin` jargon.
pub fn render_plugin_warnings(plugins: &[ExternalPluginView]) -> Vec<String> {
    plugins
        .iter()
        .filter(|p| is_plugin_abnormal(p))
        .map(|p| format!("warning: {}", format_provider_warning_body(p)))
        .collect()
}

// ---- Unified MACHINE + GPU + active-process top panel renderer ----

/// Renders the unified top `MACHINE` table, unified `GPU` table with globally aligned columns and
/// indented 2-space active-process rows (`PID`, `VRAM`, `RAM`, `CORES`, `GPU/REQ`, `NAME`), and
/// abnormal-only plugin warning lines.
pub fn render_unified_machines_panel(
    status: &Status,
    local_alias: Option<&str>,
    registry: Option<&MachineAliasRegistry>,
) -> Vec<String> {
    render_unified_machines_panel_at(status, local_alias, registry, now_unix())
}

/// Deterministic timestamp variant of [`render_unified_machines_panel`].
pub fn render_unified_machines_panel_at(
    status: &Status,
    local_alias: Option<&str>,
    registry: Option<&MachineAliasRegistry>,
    now: f64,
) -> Vec<String> {
    let local_card = match &status.card {
        Telemetry::Read(c) => Some(c),
        Telemetry::Unavailable { .. } => None,
    };
    let reg = match registry {
        Some(r) => r.clone(),
        None => MachineAliasRegistry::from_external_gpus(local_alias, &status.external_gpus),
    };
    let ctx = GpuDisplayContext::new(local_card, &status.external_gpus, reg);
    render_unified_machines_panel_with_context(&ctx, status, now)
}

fn format_host_ram(hm: &HostMemory) -> String {
    if hm.total_mib >= 1024 {
        let total_gib = hm.total_mib as f64 / 1024.0;
        let used_gib = hm.used_mib as f64 / 1024.0;
        format!("{used_gib:>4.1} / {total_gib:>5.1} GiB")
    } else {
        let total = hm.total_mib.to_string();
        format!("{:>width$} / {total} MiB", hm.used_mib, width = total.len())
    }
}

fn format_ram_bytes_panel(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MiB", bytes >> 20)
    }
}

fn format_billing_amount(amount: f64, unit: &str) -> String {
    match unit.trim().to_ascii_uppercase().as_str() {
        "USD" | "$" => format!("${amount:.2}"),
        "EUR" | "€" => format!("€{amount:.2}"),
        _ => format!("{amount:.2} {}", unit.trim()),
    }
}

fn format_compact_duration(secs: f64) -> String {
    crate::duration_fmt::compact_5(secs)
}

fn format_compact_account(raw: &str) -> String {
    let clean = printable(raw.trim());
    let stripped = clean
        .strip_prefix("acc_")
        .or_else(|| clean.strip_prefix("account_"))
        .unwrap_or(&clean);
    truncate_chars(stripped, MAX_ACCOUNT_CHARS)
}

fn format_gpu_req_cell(j: &OwnJob) -> String {
    let used = j.timing.as_ref().map(|t| format!("{:.0}", t.gpu_seconds));
    let req = j.expected_runtime_secs.map(|n| n.to_string());
    match (used, req) {
        (Some(u), Some(r)) => format!("{u}/{r} s"),
        (Some(u), None) => format!("{u}/- s"),
        (None, Some(r)) => format!("-/{r} s"),
        (None, None) => "-".into(),
    }
}

fn local_gpu_state(status: &Status) -> &'static str {
    if status.device_lost.is_some() {
        return "lost";
    }
    if matches!(status.card, Telemetry::Unavailable { .. }) {
        return "unanswered";
    }
    if status.owner == "ninfer" || status.serve.phase == "SERVING" {
        return "serving";
    }
    if status.serve.phase == "DRAINING"
        || status.restart_drain.as_ref().is_some_and(|d| d.active)
    {
        return "draining";
    }
    "ready"
}

fn filter_non_redundant_gpu_note(gpu: &ExternalGpuView) -> Option<String> {
    let raw = gpu.note.as_deref()?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "ok" | "healthy" | "idle" | "active" | "none" | "-" | "ready" | "cleaning" | "draining"
            | "provisioning" | "unhealthy"
    ) {
        return None;
    }
    let model = short_gpu_model(&gpu.name);
    let canon_machine = format_machine_id(&gpu.provider, &gpu.instance_id);
    if raw.eq_ignore_ascii_case(gpu.state.as_str())
        || raw.eq_ignore_ascii_case(&gpu.name)
        || raw.eq_ignore_ascii_case(&model)
        || raw.eq_ignore_ascii_case(&gpu.gpu_id)
        || raw.eq_ignore_ascii_case(&gpu.instance_id)
        || raw.eq_ignore_ascii_case(&canon_machine)
        || looks_like_raw_uid(&lower)
    {
        return None;
    }
    Some(truncate_ellipsis(&printable(raw), MAX_NOTE_PANEL_CHARS))
}

struct GpuRowData {
    gpu_id: String,
    model: String,
    state: String,
    power: String,
    temp: String,
    util: String,
    mem: String,
    vram_used_mib: Option<u64>,
    vram_total_mib: Option<u64>,
    clock: String,
    throttle: String,
    note: Option<String>,
    processes: Vec<[String; 6]>,
    other_vram_mib: Option<u64>,
}

fn render_unified_machines_panel_with_context(
    ctx: &GpuDisplayContext,
    status: &Status,
    now: f64,
) -> Vec<String> {
    use Align::{Left, Right};

    let grouped = group_external_machines(&status.external_gpus);
    let any_billing = grouped
        .iter()
        .any(|(_, _, slots)| slots.iter().any(|g| g.billing.is_some()));

    // ---- Table 1: unified MACHINE table ----
    let mut machine_cols = vec![
        ("MACHINE", Left),
        ("PROVIDER", Left),
        ("TYPE", Left),
        ("HOST RAM", Left),
    ];
    if any_billing {
        machine_cols.extend([
            ("ACCOUNT", Left),
            ("RATE", Right),
            ("BUDGET", Right),
            ("LEFT", Right),
            ("SPENT", Right),
            ("RENTED", Right),
        ]);
    }
    let mut machine_tbl = Table::new(&machine_cols);

    // Local machine row (always first; blank billing columns when any remote machine is billed).
    let local_host_ram = status
        .host_memory
        .as_ref()
        .map(format_host_ram)
        .unwrap_or_else(|| "-".into());
    let mut local_row = vec![
        Some(ctx.local_machine_alias().to_string()),
        Some(format_provider_name("local", false)),
        Some("local trusted".into()),
        Some(local_host_ram),
    ];
    if any_billing {
        local_row.extend([None, None, None, None, None, None]);
    }
    machine_tbl.row(local_row);

    // Remote machine rows.
    for (provider, instance_id, slots) in &grouped {
        let alias = ctx.machine_alias(provider, instance_id);
        let provider_label = format_provider_name(provider, false);
        let tier = if slots.iter().any(|g| g.interruptible) {
            "spot"
        } else {
            "fixed"
        };
        let trust = if slots.iter().all(|g| g.trusted) {
            "trusted"
        } else {
            "untrusted"
        };
        let kind = format!("{tier} {trust}");
        let ram_used = slots.iter().filter_map(|g| g.host_ram_used_bytes).max();
        let ram_total = slots.iter().filter_map(|g| g.host_ram_total_bytes).max();
        let host_ram = match (ram_used, ram_total) {
            (Some(u), Some(t)) => format_host_ram(&HostMemory {
                used_mib: u >> 20,
                total_mib: t >> 20,
            }),
            (None, Some(t)) => format_ram_bytes_panel(t),
            (Some(u), None) => format!("{} used", format_ram_bytes_panel(u)),
            (None, None) => "-".into(),
        };

        let mut row = vec![Some(alias), Some(provider_label), Some(kind), Some(host_ram)];
        if any_billing {
            if let Some(b) = slots.iter().find_map(|g| g.billing.as_ref()) {
                let earliest_rent = slots
                    .iter()
                    .filter_map(|g| {
                        g.rented_since
                            .or((g.registered_at > 0.0).then_some(g.registered_at))
                    })
                    .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |cur| cur.min(v))));
                let rented_secs = earliest_rent.map(|since| (now - since).max(0.0));
                let rented_str = rented_secs
                    .map(format_compact_duration)
                    .unwrap_or_else(|| "-".into());
                let rate_str = format!("{}/hr", format_billing_amount(b.cost_per_hour, &b.unit));
                let budget_str = b
                    .remaining_budget
                    .map(|r| format_billing_amount(r, &b.unit))
                    .unwrap_or_else(|| "-".into());
                let max_left = slots
                    .iter()
                    .filter_map(|g| g.max_runtime_remaining_secs)
                    .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |cur| cur.min(v))))
                    .or_else(|| b.max_runtime_remaining_secs());
                let left_str = max_left
                    .map(format_compact_duration)
                    .unwrap_or_else(|| "-".into());
                let spent_str = match (b.spent, rented_secs) {
                    (Some(s), _) => format_billing_amount(s, &b.unit),
                    (None, Some(secs)) if b.cost_per_hour > 0.0 => {
                        format!(
                            "~{}",
                            format_billing_amount(b.cost_per_hour * (secs / 3600.0), &b.unit)
                        )
                    }
                    _ => "-".into(),
                };
                row.extend([
                    Some(format_compact_account(&b.account)),
                    Some(rate_str),
                    Some(budget_str),
                    Some(left_str),
                    Some(spent_str),
                    Some(rented_str),
                ]);
            } else {
                // Unmetered remote host (e.g. owned LAN box): blank billing cells.
                row.extend([None, None, None, None, None, None]);
            }
        }
        machine_tbl.row(row);
    }

    // ---- Table 2: unified GPU table + per-GPU indented process rows ----
    let jobs_by_handle: HashMap<&str, &OwnJob> =
        status.jobs.iter().map(|j| (j.handle.as_str(), j)).collect();
    let mut gpu_rows: Vec<GpuRowData> = Vec::with_capacity(1 + status.external_gpus.len());

    // Local GPU row.
    gpu_rows.push(build_local_gpu_row(ctx, status));

    // Remote GPU rows in machine/ordinal order.
    for (_, _, slots) in &grouped {
        for g in slots {
            gpu_rows.push(build_remote_gpu_row(ctx, g, &status.jobs, &jobs_by_handle));
        }
    }

    let max_vram_used_digits = gpu_rows
        .iter()
        .filter_map(|r| r.vram_used_mib)
        .map(|mib| mib.to_string().len())
        .max()
        .unwrap_or(5)
        .max(5);
    let max_vram_total_digits = gpu_rows
        .iter()
        .filter_map(|r| r.vram_total_mib)
        .map(|mib| mib.to_string().len())
        .max()
        .unwrap_or(5)
        .max(5);
    let any_note = gpu_rows.iter().any(|r| r.note.is_some());

    let mut gpu_cols = vec![
        ("GPU", Left),
        ("MODEL", Left),
        ("STATE", Left),
        ("POWER", Right),
        ("TEMP", Right),
        ("UTIL", Right),
        ("MEM", Right),
        ("VRAM", Left),
        ("CLOCK", Right),
        ("THROTTLE", Left),
    ];
    if any_note {
        gpu_cols.push(("NOTE", Left));
    }
    let mut gpu_tbl = Table::new(&gpu_cols);
    for r in &gpu_rows {
        let vram_cell = match (r.vram_used_mib, r.vram_total_mib) {
            (Some(u), Some(t)) => {
                format!(
                    "{u:>uw$}/{t:>tw$} MiB",
                    uw = max_vram_used_digits,
                    tw = max_vram_total_digits
                )
            }
            _ => "-".into(),
        };
        let mut row = vec![
            Some(r.gpu_id.clone()),
            Some(r.model.clone()),
            Some(r.state.clone()),
            Some(r.power.clone()),
            Some(r.temp.clone()),
            Some(r.util.clone()),
            Some(r.mem.clone()),
            Some(vram_cell),
            Some(r.clock.clone()),
            Some(r.throttle.clone()),
        ];
        if any_note {
            row.push(r.note.clone());
        }
        gpu_tbl.row(row);
    }

    // Compute globally aligned column widths across ALL active process rows in the panel.
    let proc_headers = ["PID", "VRAM", "RAM", "CORES", "GPU/REQ", "NAME"];
    let proc_aligns = [Right, Right, Right, Right, Right, Left];
    let mut proc_widths: [usize; 6] = [
        proc_headers[0].len(),
        proc_headers[1].len(),
        proc_headers[2].len(),
        proc_headers[3].len(),
        proc_headers[4].len(),
        proc_headers[5].len(),
    ];
    for g in &gpu_rows {
        if g.processes.is_empty() {
            continue;
        }
        for p in &g.processes {
            for (idx, cell) in p.iter().enumerate() {
                proc_widths[idx] = proc_widths[idx].max(crate::cells::width(&printable(cell)));
            }
        }
        if let Some(other_mib) = g.other_vram_mib {
            proc_widths[0] = proc_widths[0].max("other".len());
            proc_widths[1] = proc_widths[1].max(format!("{other_mib} MiB").len());
        }
    }

    let format_proc_line = |cells: [&str; 6]| -> String {
        let last = cells.len() - 1;
        let rendered: Vec<String> = cells
            .iter()
            .enumerate()
            .map(|(idx, raw)| {
                let cell = printable(raw);
                let pad = " ".repeat(proc_widths[idx].saturating_sub(crate::cells::width(&cell)));
                match (proc_aligns[idx], idx == last) {
                    (Left, true) => cell,
                    (Left, false) => format!("{cell}{pad}"),
                    (Right, _) => format!("{pad}{cell}"),
                }
            })
            .collect();
        format!("  {}", rendered.join("  ").trim_end())
    };

    let mut out = machine_tbl.lines();
    let gpu_lines = gpu_tbl.lines();
    if let Some((header, rows)) = gpu_lines.split_first() {
        out.push(header.clone());
        for (row_line, gpu_data) in rows.iter().zip(&gpu_rows) {
            out.push(row_line.clone());
            if gpu_data.processes.is_empty() {
                if let Some(other_mib) = gpu_data.other_vram_mib {
                    out.push(format!("  other {other_mib} MiB"));
                }
            } else {
                out.push(format_proc_line(proc_headers));
                for p in &gpu_data.processes {
                    out.push(format_proc_line([
                        p[0].as_str(),
                        p[1].as_str(),
                        p[2].as_str(),
                        p[3].as_str(),
                        p[4].as_str(),
                        p[5].as_str(),
                    ]));
                }
                if let Some(other_mib) = gpu_data.other_vram_mib {
                    let other_str = format!("{other_mib} MiB");
                    out.push(format_proc_line(["other", &other_str, "", "", "", ""]));
                }
            }
        }
    }

    // Abnormal-only plugin warnings (empty when all plugins are healthy).
    out.extend(render_plugin_warnings(&status.external_plugins));

    out
}

fn build_local_gpu_row(ctx: &GpuDisplayContext, status: &Status) -> GpuRowData {
    let gpu_id = ctx.local_device_id(0);
    let state = local_gpu_state(status).to_string();
    match &status.card {
        Telemetry::Read(card) => {
            let unsupported = |field: &str| card.unsupported.iter().any(|f| f == field);
            let model = if unsupported("name") {
                "n/a".into()
            } else {
                short_gpu_model(&card.name)
            };
            let lim = if unsupported("power_limit") {
                "n/a".into()
            } else {
                format!("{:.0}", card.power_limit)
            };
            let draw = if unsupported("power_draw") {
                "n/a".into()
            } else {
                format!("{:.0}", card.power_draw)
            };
            let power = format!("{draw:>w$}/{lim} W", w = lim.len());
            let temp = if unsupported("temperature") {
                "n/a C".into()
            } else {
                format!("{:>3} C", card.temperature)
            };
            let util = if unsupported("utilization") {
                "n/a %".into()
            } else {
                format!("{:>3} %", card.utilization)
            };
            let mem = card
                .memory_utilization
                .map(|m| format!("{m:>3} %"))
                .unwrap_or_else(|| "-".into());
            let clock = card
                .sm_clock_mhz
                .map(|mhz| format!("{mhz:>4} MHz"))
                .unwrap_or_else(|| "-".into());
            let throttle = card
                .throttle_reasons
                .map(format_throttle_bits)
                .unwrap_or_else(|| "-".into());
            let note = status
                .device_lost
                .as_ref()
                .map(|l| truncate_ellipsis(&printable(&l.cause), MAX_NOTE_PANEL_CHARS));

            let mut processes = Vec::new();
            let mut known_mib = 0u64;
            for j in status
                .jobs
                .iter()
                .filter(|j| j.assigned_gpu.as_deref().is_none_or(|g| g == "local"))
            {
                for process in &j.gpu_processes {
                    known_mib = known_mib.saturating_add(process.memory_mib.unwrap_or(0));
                    let vram = process
                        .memory_mib
                        .map(|mib| format!("{mib} MiB"))
                        .unwrap_or_else(|| "-".into());
                    let ram = j
                        .host_memory_used_bytes
                        .or_else(|| process.ram_mib.map(|mib| mib << 20))
                        .map(format_ram_bytes_panel)
                        .unwrap_or_else(|| "-".into());
                    let cores = j
                        .cpu_cores
                        .or(process.cpu_cores)
                        .map(|c| format!("{c:.1}"))
                        .unwrap_or_else(|| "-".into());
                    processes.push([
                        process.pid.to_string(),
                        vram,
                        ram,
                        cores,
                        format_gpu_req_cell(j),
                        format!("{} ({})", what(j), j.id),
                    ]);
                }
            }

            GpuRowData {
                gpu_id,
                model,
                state,
                power,
                temp,
                util,
                mem,
                vram_used_mib: Some(card.memory_used_mib),
                vram_total_mib: Some(card.memory_total_mib),
                clock,
                throttle,
                note,
                processes,
                other_vram_mib: Some(card.memory_used_mib.saturating_sub(known_mib)),
            }
        }
        Telemetry::Unavailable { error } => {
            let note = status
                .device_lost
                .as_ref()
                .map(|l| l.cause.as_str())
                .unwrap_or(error.as_str());
            let note = (!note.trim().is_empty())
                .then(|| truncate_ellipsis(&printable(note.trim()), MAX_NOTE_PANEL_CHARS));
            GpuRowData {
                gpu_id,
                model: "-".into(),
                state,
                power: "-".into(),
                temp: "-".into(),
                util: "-".into(),
                mem: "-".into(),
                vram_used_mib: None,
                vram_total_mib: None,
                clock: "-".into(),
                throttle: "-".into(),
                note,
                processes: Vec::new(),
                other_vram_mib: None,
            }
        }
    }
}

fn build_remote_gpu_row(
    ctx: &GpuDisplayContext,
    g: &ExternalGpuView,
    jobs: &[OwnJob],
    jobs_by_handle: &HashMap<&str, &OwnJob>,
) -> GpuRowData {
    let gpu_id = ctx.device_id(g);
    let model = short_gpu_model(&g.name);
    let state = g.state.as_str().to_string();
    let power = match (g.power_watts, g.power_limit_watts) {
        (Some(w), Some(lim)) => {
            let lim_s = format!("{lim:.0}");
            format!("{w:>width$.0}/{lim_s} W", width = lim_s.len())
        }
        (Some(w), None) => format!("{w:.0} W"),
        (None, Some(lim)) => format!("-/{lim:.0} W"),
        (None, None) => "-".into(),
    };
    let temp = g
        .temp_c
        .map(|t| format!("{t:>3} C"))
        .unwrap_or_else(|| "-".into());
    let util = g
        .gpu_util_pct
        .map(|u| format!("{u:>3} %"))
        .unwrap_or_else(|| "-".into());
    let mem = g
        .mem_util_pct
        .map(|m| format!("{m:>3} %"))
        .unwrap_or_else(|| "-".into());
    let used_mib = g.vram_used_bytes.unwrap_or(g.vram_reserved_bytes) >> 20;
    let total_mib = g.vram_total_bytes >> 20;
    let clock = g
        .sm_clock_mhz
        .map(|mhz| format!("{mhz:>4} MHz"))
        .unwrap_or_else(|| "-".into());
    let throttle = g
        .throttle_reasons
        .map(format_throttle_bits)
        .unwrap_or_else(|| "-".into());
    let note = filter_non_redundant_gpu_note(g);

    let gpu_jobs: Vec<&OwnJob> = jobs
        .iter()
        .filter(|j| {
            matches!(j.state, JobState::Running | JobState::Stopping)
                && j.assigned_gpu.as_deref() == Some(g.gpu_id.as_str())
        })
        .collect();
    let sole_job = (gpu_jobs.len() == 1).then(|| gpu_jobs[0]);

    let mut processes = Vec::new();
    let mut known_mib = 0u64;
    if !g.processes.is_empty() {
        for proc in &g.processes {
            let vram_mib = proc.vram_bytes.map(|b| b >> 20);
            known_mib = known_mib.saturating_add(vram_mib.unwrap_or(0));
            let matched_job = proc
                .job_handle
                .as_deref()
                .and_then(|h| jobs_by_handle.get(h).copied())
                .or(sole_job);
            let vram = vram_mib
                .map(|m| format!("{m} MiB"))
                .unwrap_or_else(|| "-".into());
            // Remote RAM and CORES come strictly from the remote telemetry sample; never fall back
            // to local proxy `OwnJob::cpu_cores` / `host_memory_used_bytes` (which can be 0.0).
            let ram = proc
                .ram_bytes
                .map(format_ram_bytes_panel)
                .unwrap_or_else(|| "-".into());
            let cores = proc
                .cpu_cores
                .map(|c| format!("{c:.1}"))
                .unwrap_or_else(|| "-".into());
            let gpu_req = matched_job
                .map(format_gpu_req_cell)
                .unwrap_or_else(|| "-".into());
            let name = if let Some(j) = matched_job {
                format!("{} ({})", what(j), j.id)
            } else if let Some(n) = proc.name.as_deref().filter(|s| !s.is_empty()) {
                printable(n)
            } else if let Some(h) = proc.job_handle.as_deref() {
                printable(h)
            } else {
                "external".into()
            };
            processes.push([proc.pid.to_string(), vram, ram, cores, gpu_req, name]);
        }
    } else if !gpu_jobs.is_empty() {
        for j in &gpu_jobs {
            if !j.gpu_processes.is_empty() {
                for gp in &j.gpu_processes {
                    known_mib = known_mib.saturating_add(gp.memory_mib.unwrap_or(0));
                    let vram = gp
                        .memory_mib
                        .map(|m| format!("{m} MiB"))
                        .unwrap_or_else(|| "-".into());
                    let ram = gp
                        .ram_mib
                        .map(|m| format_ram_bytes_panel(m << 20))
                        .unwrap_or_else(|| "-".into());
                    let cores = gp
                        .cpu_cores
                        .map(|c| format!("{c:.1}"))
                        .unwrap_or_else(|| "-".into());
                    processes.push([
                        gp.pid.to_string(),
                        vram,
                        ram,
                        cores,
                        format_gpu_req_cell(j),
                        format!("{} ({})", what(j), j.id),
                    ]);
                }
            } else {
                let vram_mib = (j.vram > 0).then_some(j.vram >> 20);
                known_mib = known_mib.saturating_add(vram_mib.unwrap_or(0));
                let vram = vram_mib
                    .map(|m| format!("{m} MiB"))
                    .unwrap_or_else(|| "-".into());
                processes.push([
                    "-".into(),
                    vram,
                    "-".into(),
                    "-".into(),
                    format_gpu_req_cell(j),
                    format!("{} ({})", what(j), j.id),
                ]);
            }
        }
    } else if !g.active_job_details.is_empty() {
        for d in &g.active_job_details {
            processes.push([
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                format!("{} ({})", printable(&d.name), d.id),
            ]);
        }
    }

    GpuRowData {
        gpu_id,
        model,
        state,
        power,
        temp,
        util,
        mem,
        vram_used_mib: Some(used_mib),
        vram_total_mib: Some(total_mib),
        clock,
        throttle,
        note,
        processes,
        other_vram_mib: Some(used_mib.saturating_sub(known_mib)),
    }
}

// ---- Rich styled live top panel renderer (`gpu-run status --live`) ----
//
// Organizes the top panel into cohesive per-machine blocks (`papa`, `colab-2`, `nebius-1`, ...):
//   Line 1 (machine header):  alias · provider · trust [· account]  │  RAM used/tot (%)  [│ billing]
//   Line 2..K (GPU rows):     :ordinal  MODEL  STATE  │  UTIL  MEM  │  VRAM  │  POWER  TEMP  CLOCK  [throttle]
//   Line 3..M (job rows):     └ #ID  GPU/REQ  │  VRAM  RAM  CPU  pid/pids  │  NAME   (or `└ idle`)
//
// Columns across all GPU rows and across all job rows stay vertically aligned across machines.
// Multi-PID jobs are aggregated onto a single row so host RAM, CPU cores, and long job names
// are never duplicated. Works cleanly in both restrained color mode and pure monochrome mode.

fn format_mib_compact(mib: u64) -> String {
    if mib >= 1024 {
        format!("{:.1}G", mib as f64 / 1024.0)
    } else {
        format!("{mib}M")
    }
}

fn format_bytes_compact(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1}G", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{}M", bytes >> 20)
    }
}

fn format_mib_pair(used_mib: u64, total_mib: u64) -> (String, String, f64) {
    let ratio = if total_mib > 0 {
        (used_mib as f64 / total_mib as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if total_mib >= 1024 {
        let u = used_mib as f64 / 1024.0;
        let t = total_mib as f64 / 1024.0;
        (format!("{u:.1}"), format!("/{t:.1}G"), ratio)
    } else {
        (format!("{used_mib}"), format!("/{total_mib}M"), ratio)
    }
}

fn format_billing_compact(amount: f64, unit: &str) -> String {
    match unit.trim().to_ascii_uppercase().as_str() {
        "USD" | "$" => format!("${amount:.2}"),
        "EUR" | "€" => format!("€{amount:.2}"),
        _ => {
            if amount >= 100.0 {
                format!("{amount:.1} {}", unit.trim())
            } else {
                format!("{amount:.2} {}", unit.trim())
            }
        }
    }
}

struct LiveJobEntry {
    id_tag: String,
    handle: Option<String>,
    pid_tag: String,
    pids: Vec<u32>,
    vram_text: String,
    ram_text: String,
    cores_text: String,
    gpu_used_secs: Option<f64>,
    gpu_req_secs: Option<u64>,
    gpu_req_text: String,
    name: String,
}

struct LiveGpuCardRow {
    ordinal_tag: String,
    model: String,
    state: String,
    power_w: Option<f64>,
    power_lim_w: Option<f64>,
    temp_c: Option<u32>,
    util_pct: Option<u32>,
    mem_pct: Option<u32>,
    vram_used_mib: Option<u64>,
    vram_total_mib: Option<u64>,
    clock_mhz: Option<u32>,
    throttle: String,
    note: Option<String>,
    jobs: Vec<LiveJobEntry>,
    other_vram_mib: Option<u64>,
}

struct LiveMachineBlock {
    alias: String,
    is_local: bool,
    provider: String,
    instance_id: Option<String>,
    trust_tag: String,
    trusted: bool,
    account: Option<String>,
    raw_account: Option<String>,
    ram_used_mib: Option<u64>,
    ram_total_mib: Option<u64>,
    rate: Option<String>,
    spent: Option<String>,
    budget: Option<String>,
    budget_full: Option<String>,
    left: Option<String>,
    left_secs: Option<f64>,
    rented: Option<String>,
    rented_secs: Option<f64>,
    gpus: Vec<LiveGpuCardRow>,
}

fn parse_gpu_req_numbers(j: &OwnJob) -> (Option<f64>, Option<u64>) {
    (
        j.timing.as_ref().map(|t| t.gpu_seconds),
        j.expected_runtime_secs,
    )
}

fn format_gpu_req_compact(j: &OwnJob) -> String {
    let used = j
        .timing
        .as_ref()
        .map(|t| crate::duration_fmt::compact_5(t.gpu_seconds));
    let req = j
        .expected_runtime_secs
        .map(|n| crate::duration_fmt::compact_5(n as f64));
    match (used, req) {
        (Some(u), Some(r)) => format!("{u}/{r}"),
        (Some(u), None) => format!("{u}/-"),
        (None, Some(r)) => format!("-/{r}"),
        (None, None) => "-".into(),
    }
}

fn build_live_local_gpu_card(status: &Status) -> LiveGpuCardRow {
    let state = local_gpu_state(status).to_string();
    match &status.card {
        Telemetry::Read(card) => {
            let unsupported = |field: &str| card.unsupported.iter().any(|f| f == field);
            let model = if unsupported("name") {
                "n/a".into()
            } else {
                short_gpu_model(&card.name)
            };
            let power_w = (!unsupported("power_draw")).then_some(card.power_draw);
            let power_lim_w = (!unsupported("power_limit")).then_some(card.power_limit);
            let temp_c = (!unsupported("temperature")).then_some(card.temperature);
            let util_pct = (!unsupported("utilization")).then_some(card.utilization);
            let mem_pct = card.memory_utilization;
            let clock_mhz = card.sm_clock_mhz;
            let throttle = card
                .throttle_reasons
                .map(format_throttle_bits)
                .unwrap_or_else(|| "-".into());
            let note = status
                .device_lost
                .as_ref()
                .map(|l| truncate_ellipsis(&printable(&l.cause), MAX_NOTE_PANEL_CHARS));

            // Aggregate per-job GPU processes so a multi-PID job prints once with summed VRAM
            // and non-duplicated host RAM, CPU cores, and job name.
            let mut jobs = Vec::new();
            let mut known_mib = 0u64;
            for j in status
                .jobs
                .iter()
                .filter(|j| j.assigned_gpu.as_deref().is_none_or(|g| g == "local"))
            {
                if j.gpu_processes.is_empty() {
                    continue;
                }
                let mut job_vram_mib = 0u64;
                let mut any_vram = false;
                let mut first_pid = None;
                let mut proc_ram_fallback = None;
                let mut proc_cores_fallback = None;
                for process in &j.gpu_processes {
                    if first_pid.is_none() {
                        first_pid = Some(process.pid);
                    }
                    if let Some(mib) = process.memory_mib {
                        any_vram = true;
                        job_vram_mib = job_vram_mib.saturating_add(mib);
                        known_mib = known_mib.saturating_add(mib);
                    }
                    if proc_ram_fallback.is_none() {
                        proc_ram_fallback = process.ram_mib.map(|mib| mib << 20);
                    }
                    if proc_cores_fallback.is_none() {
                        proc_cores_fallback = process.cpu_cores;
                    }
                }
                let pid_count = j.gpu_processes.len();
                let pid_tag = if pid_count == 1 {
                    format!("pid {}", first_pid.unwrap_or(0))
                } else {
                    format!("{pid_count} pids")
                };
                let vram_text = if any_vram {
                    format_mib_compact(job_vram_mib)
                } else {
                    "-".into()
                };
                let ram_text = j
                    .host_memory_used_bytes
                    .or(proc_ram_fallback)
                    .map(format_bytes_compact)
                    .unwrap_or_else(|| "-".into());
                let cores_text = j
                    .cpu_cores
                    .or(proc_cores_fallback)
                    .map(|c| format!("{c:.1}c"))
                    .unwrap_or_else(|| "-".into());
                let (used_s, req_s) = parse_gpu_req_numbers(j);
                let pids: Vec<u32> = j.gpu_processes.iter().map(|p| p.pid).collect();
                jobs.push(LiveJobEntry {
                    id_tag: format!("#{}", j.id),
                    handle: Some(j.handle.clone()),
                    pid_tag,
                    pids,
                    vram_text,
                    ram_text,
                    cores_text,
                    gpu_used_secs: used_s,
                    gpu_req_secs: req_s,
                    gpu_req_text: format_gpu_req_compact(j),
                    name: what(j),
                });
            }

            LiveGpuCardRow {
                ordinal_tag: ":0".into(),
                model,
                state,
                power_w,
                power_lim_w,
                temp_c,
                util_pct,
                mem_pct,
                vram_used_mib: Some(card.memory_used_mib),
                vram_total_mib: Some(card.memory_total_mib),
                clock_mhz,
                throttle,
                note,
                jobs,
                other_vram_mib: Some(card.memory_used_mib.saturating_sub(known_mib)),
            }
        }
        Telemetry::Unavailable { error } => {
            let note = status
                .device_lost
                .as_ref()
                .map(|l| l.cause.as_str())
                .unwrap_or(error.as_str());
            let note = (!note.trim().is_empty())
                .then(|| truncate_ellipsis(&printable(note.trim()), MAX_NOTE_PANEL_CHARS));
            LiveGpuCardRow {
                ordinal_tag: ":0".into(),
                model: "-".into(),
                state,
                power_w: None,
                power_lim_w: None,
                temp_c: None,
                util_pct: None,
                mem_pct: None,
                vram_used_mib: None,
                vram_total_mib: None,
                clock_mhz: None,
                throttle: "-".into(),
                note,
                jobs: Vec::new(),
                other_vram_mib: None,
            }
        }
    }
}

fn build_live_remote_gpu_card(
    g: &ExternalGpuView,
    jobs: &[OwnJob],
    jobs_by_handle: &HashMap<&str, &OwnJob>,
) -> LiveGpuCardRow {
    let model = short_gpu_model(&g.name);
    let state = g.state.as_str().to_string();
    let used_mib = g.vram_used_bytes.unwrap_or(g.vram_reserved_bytes) >> 20;
    let total_mib = g.vram_total_bytes >> 20;
    let throttle = g
        .throttle_reasons
        .map(format_throttle_bits)
        .unwrap_or_else(|| "-".into());
    let note = filter_non_redundant_gpu_note(g);

    let gpu_jobs: Vec<&OwnJob> = jobs
        .iter()
        .filter(|j| {
            matches!(j.state, JobState::Running | JobState::Stopping)
                && j.assigned_gpu.as_deref() == Some(g.gpu_id.as_str())
        })
        .collect();
    let sole_job = (gpu_jobs.len() == 1).then(|| gpu_jobs[0]);

    let mut entries: Vec<LiveJobEntry> = Vec::new();
    let mut known_mib = 0u64;
    if !g.processes.is_empty() {
        // Group remote processes belonging to the same matched OwnJob ID.
        struct GroupAcc<'a> {
            job: &'a OwnJob,
            pids: Vec<u32>,
            vram_mib: u64,
            any_vram: bool,
            ram_bytes: Option<u64>,
            cpu_cores: Option<f64>,
        }
        let mut grouped_order: Vec<u64> = Vec::new();
        let mut grouped_map: HashMap<u64, GroupAcc<'_>> = HashMap::new();
        let mut ungrouped: Vec<LiveJobEntry> = Vec::new();

        for proc in &g.processes {
            let vram_mib = proc.vram_bytes.map(|b| b >> 20);
            known_mib = known_mib.saturating_add(vram_mib.unwrap_or(0));
            let matched_job = proc
                .job_handle
                .as_deref()
                .and_then(|h| jobs_by_handle.get(h).copied())
                .or(sole_job);
            if let Some(j) = matched_job {
                let acc = grouped_map.entry(j.id).or_insert_with(|| {
                    grouped_order.push(j.id);
                    GroupAcc {
                        job: j,
                        pids: Vec::new(),
                        vram_mib: 0,
                        any_vram: false,
                        ram_bytes: None,
                        cpu_cores: None,
                    }
                });
                acc.pids.push(proc.pid);
                if let Some(m) = vram_mib {
                    acc.any_vram = true;
                    acc.vram_mib = acc.vram_mib.saturating_add(m);
                }
                if let Some(r) = proc.ram_bytes {
                    acc.ram_bytes = Some(acc.ram_bytes.map_or(r, |cur| cur.max(r)));
                }
                if let Some(c) = proc.cpu_cores {
                    acc.cpu_cores = Some(acc.cpu_cores.map_or(c, |cur| cur + c));
                }
            } else {
                let name = if let Some(n) = proc.name.as_deref().filter(|s| !s.is_empty()) {
                    printable(n)
                } else if let Some(h) = proc.job_handle.as_deref() {
                    printable(h)
                } else {
                    "external".into()
                };
                ungrouped.push(LiveJobEntry {
                    id_tag: "-".into(),
                    handle: proc.job_handle.clone(),
                    pid_tag: format!("pid {}", proc.pid),
                    pids: vec![proc.pid],
                    vram_text: vram_mib
                        .map(format_mib_compact)
                        .unwrap_or_else(|| "-".into()),
                    ram_text: proc
                        .ram_bytes
                        .map(format_bytes_compact)
                        .unwrap_or_else(|| "-".into()),
                    cores_text: proc
                        .cpu_cores
                        .map(|c| format!("{c:.1}c"))
                        .unwrap_or_else(|| "-".into()),
                    gpu_used_secs: None,
                    gpu_req_secs: None,
                    gpu_req_text: "-".into(),
                    name,
                });
            }
        }
        for id in grouped_order {
            if let Some(acc) = grouped_map.remove(&id) {
                let pid_tag = if acc.pids.len() == 1 {
                    format!("pid {}", acc.pids[0])
                } else {
                    format!("{} pids", acc.pids.len())
                };
                let (used_s, req_s) = parse_gpu_req_numbers(acc.job);
                entries.push(LiveJobEntry {
                    id_tag: format!("#{}", acc.job.id),
                    handle: Some(acc.job.handle.clone()),
                    pid_tag,
                    pids: acc.pids,
                    vram_text: if acc.any_vram {
                        format_mib_compact(acc.vram_mib)
                    } else {
                        "-".into()
                    },
                    ram_text: acc
                        .ram_bytes
                        .map(format_bytes_compact)
                        .unwrap_or_else(|| "-".into()),
                    cores_text: acc
                        .cpu_cores
                        .map(|c| format!("{c:.1}c"))
                        .unwrap_or_else(|| "-".into()),
                    gpu_used_secs: used_s,
                    gpu_req_secs: req_s,
                    gpu_req_text: format_gpu_req_compact(acc.job),
                    name: what(acc.job),
                });
            }
        }
        entries.extend(ungrouped);
    } else if !gpu_jobs.is_empty() {
        for j in &gpu_jobs {
            let (used_s, req_s) = parse_gpu_req_numbers(j);
            let pids: Vec<u32> = j.gpu_processes.iter().map(|gp| gp.pid).collect();
            let (pid_tag, vram_text, ram_text, cores_text) = if !j.gpu_processes.is_empty() {
                let mut sum_vram = 0u64;
                let mut any_vram = false;
                let mut ram_opt = None;
                let mut cores_opt = None;
                for gp in &j.gpu_processes {
                    if let Some(m) = gp.memory_mib {
                        any_vram = true;
                        sum_vram = sum_vram.saturating_add(m);
                        known_mib = known_mib.saturating_add(m);
                    }
                    if ram_opt.is_none() {
                        ram_opt = gp.ram_mib.map(|m| m << 20);
                    }
                    if cores_opt.is_none() {
                        cores_opt = gp.cpu_cores;
                    }
                }
                let pt = if j.gpu_processes.len() == 1 {
                    format!("pid {}", j.gpu_processes[0].pid)
                } else {
                    format!("{} pids", j.gpu_processes.len())
                };
                (
                    pt,
                    if any_vram {
                        format_mib_compact(sum_vram)
                    } else {
                        "-".into()
                    },
                    ram_opt
                        .map(format_bytes_compact)
                        .unwrap_or_else(|| "-".into()),
                    cores_opt
                        .map(|c| format!("{c:.1}c"))
                        .unwrap_or_else(|| "-".into()),
                )
            } else {
                let vram_mib = (j.vram > 0).then_some(j.vram >> 20);
                known_mib = known_mib.saturating_add(vram_mib.unwrap_or(0));
                (
                    "-".into(),
                    vram_mib
                        .map(format_mib_compact)
                        .unwrap_or_else(|| "-".into()),
                    "-".into(),
                    "-".into(),
                )
            };
            entries.push(LiveJobEntry {
                id_tag: format!("#{}", j.id),
                handle: Some(j.handle.clone()),
                pid_tag,
                pids,
                vram_text,
                ram_text,
                cores_text,
                gpu_used_secs: used_s,
                gpu_req_secs: req_s,
                gpu_req_text: format_gpu_req_compact(j),
                name: what(j),
            });
        }
    } else if !g.active_job_details.is_empty() {
        for d in &g.active_job_details {
            entries.push(LiveJobEntry {
                id_tag: format!("#{}", d.id),
                handle: Some(d.handle.clone()),
                pid_tag: "-".into(),
                pids: Vec::new(),
                vram_text: "-".into(),
                ram_text: "-".into(),
                cores_text: "-".into(),
                gpu_used_secs: None,
                gpu_req_secs: None,
                gpu_req_text: "-".into(),
                name: printable(&d.name),
            });
        }
    }

    LiveGpuCardRow {
        ordinal_tag: format!(":{}", g.device_ordinal),
        model,
        state,
        power_w: g.power_watts,
        power_lim_w: g.power_limit_watts,
        temp_c: g.temp_c,
        util_pct: g.gpu_util_pct,
        mem_pct: g.mem_util_pct,
        vram_used_mib: Some(used_mib),
        vram_total_mib: Some(total_mib),
        clock_mhz: g.sm_clock_mhz,
        throttle,
        note,
        jobs: entries,
        other_vram_mib: Some(used_mib.saturating_sub(known_mib)),
    }
}

fn push_padded_span(
    spans: &mut Vec<Span<'static>>,
    text: String,
    width: usize,
    align: Align,
    style: Style,
) {
    let w = cell_width(&text);
    let pad = " ".repeat(width.saturating_sub(w));
    let full = match align {
        Align::Left => format!("{text}{pad}"),
        Align::Right => format!("{pad}{text}"),
    };
    spans.push(Span::styled(full, style));
}

fn machine_header_tooltip(m: &LiveMachineBlock) -> Tooltip {
    let mut lines = vec![
        format!("machine:  {}", m.alias),
        format!("provider: {}", m.provider),
    ];
    if let Some(inst) = &m.instance_id {
        lines.push(format!("instance: {}", printable(inst)));
    }
    if let Some(acc) = m.raw_account.as_deref().or(m.account.as_deref()) {
        lines.push(format!("account:  {}", printable(acc)));
    }
    let type_str = if m.is_local {
        "local trusted".to_string()
    } else {
        m.trust_tag.clone()
    };
    lines.push(format!("type:     {type_str}"));
    match (m.ram_used_mib, m.ram_total_mib) {
        (Some(u), Some(t)) if t >= 1024 => {
            let pct = ((u as f64 / t as f64) * 100.0).round() as u32;
            lines.push(format!(
                "host RAM: {:.1} / {:.1} GiB ({pct}%)",
                u as f64 / 1024.0,
                t as f64 / 1024.0
            ));
        }
        (Some(u), Some(t)) => {
            lines.push(format!("host RAM: {u} / {t} MiB"));
        }
        (None, Some(t)) => {
            lines.push(format!("host RAM: {}", format_mib_compact(t)));
        }
        (Some(u), None) => {
            lines.push(format!("host RAM: {} used", format_mib_compact(u)));
        }
        (None, None) => {}
    }
    if let Some(r_secs) = m.rented_secs {
        lines.push(format!(
            "rented:   {}",
            crate::duration_fmt::detailed(r_secs)
        ));
    }
    if let Some(l_secs) = m.left_secs {
        lines.push(format!(
            "left:     {}",
            crate::duration_fmt::detailed(l_secs)
        ));
    }
    if let Some(spent) = &m.spent {
        lines.push(format!("spent:    {spent}"));
    }
    if let Some(bal) = m.budget_full.as_deref().or(m.budget.as_deref()) {
        lines.push(format!("balance:  {bal}"));
    }
    if let Some(rate) = &m.rate {
        lines.push(format!("rate:     {rate}"));
    }
    Tooltip {
        title: Some(format!("{} ({})", m.alias, m.provider)),
        lines,
        wrap: false,
    }
}

fn live_job_row_tooltip(job: &LiveJobEntry) -> Tooltip {
    let title = match &job.handle {
        Some(h) if job.id_tag != "-" => format!("{} ({})", job.id_tag, printable(h)),
        Some(h) => printable(h),
        None if job.id_tag != "-" => job.id_tag.clone(),
        None => job.name.clone(),
    };
    let mut lines = Vec::new();
    if let Some(h) = &job.handle {
        lines.push(format!("handle:   {}", printable(h)));
    }
    lines.push(format!("name:     {}", job.name));
    if let Some(used) = job.gpu_used_secs {
        lines.push(format!(
            "gpu time: {}",
            crate::duration_fmt::detailed(used)
        ));
    }
    if let Some(req) = job.gpu_req_secs {
        lines.push(format!(
            "expected: {}",
            crate::duration_fmt::detailed(req as f64)
        ));
    }
    lines.push(format!("VRAM:     {}", job.vram_text));
    lines.push(format!("RAM:      {}", job.ram_text));
    lines.push(format!("CPU:      {}", job.cores_text));
    if !job.pids.is_empty() {
        if job.pids.len() == 1 {
            lines.push(format!("PID:      {}", job.pids[0]));
        } else {
            let list = job
                .pids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!("PIDs:     {list}"));
        }
    } else if job.pid_tag != "-" {
        lines.push(format!("PID:      {}", job.pid_tag));
    }
    Tooltip {
        title: Some(title),
        lines,
        wrap: false,
    }
}

fn render_live_machines_panel_with_context(
    ctx: &GpuDisplayContext,
    status: &Status,
    now: f64,
) -> (Vec<Line<'static>>, Vec<Option<Tooltip>>) {
    use Align::{Left, Right};

    let grouped = group_external_machines(&status.external_gpus);
    let jobs_by_handle: HashMap<&str, &OwnJob> =
        status.jobs.iter().map(|j| (j.handle.as_str(), j)).collect();

    // ---- 1. Assemble grouped per-machine blocks (machine metadata + owned GPUs + grouped jobs) ----
    let mut blocks: Vec<LiveMachineBlock> = Vec::with_capacity(1 + grouped.len());
    blocks.push(LiveMachineBlock {
        alias: ctx.local_machine_alias().to_string(),
        is_local: true,
        provider: format_provider_name("local", false),
        instance_id: None,
        trust_tag: "trusted".into(),
        trusted: true,
        account: None,
        raw_account: None,
        ram_used_mib: status.host_memory.as_ref().map(|h| h.used_mib),
        ram_total_mib: status.host_memory.as_ref().map(|h| h.total_mib),
        rate: None,
        spent: None,
        budget: None,
        budget_full: None,
        left: None,
        left_secs: None,
        rented: None,
        rented_secs: None,
        gpus: vec![build_live_local_gpu_card(status)],
    });

    for (provider, instance_id, slots) in &grouped {
        let alias = ctx.machine_alias(provider, instance_id);
        let provider_label = format_provider_name(provider, false);
        let tier = if slots.iter().any(|g| g.interruptible) {
            "spot"
        } else {
            "fixed"
        };
        let trusted = slots.iter().all(|g| g.trusted);
        let trust_tag = if trusted {
            format!("{tier} trusted")
        } else {
            format!("{tier} untrusted")
        };
        let ram_used_mib = slots
            .iter()
            .filter_map(|g| g.host_ram_used_bytes)
            .max()
            .map(|b| b >> 20);
        let ram_total_mib = slots
            .iter()
            .filter_map(|g| g.host_ram_total_bytes)
            .max()
            .map(|b| b >> 20);
        let (account, raw_account, rate, spent, budget, budget_full, left, left_secs, rented, rented_secs) =
            if let Some(b) = slots.iter().find_map(|g| g.billing.as_ref()) {
                let earliest_rent = slots
                    .iter()
                    .filter_map(|g| {
                        g.rented_since
                            .or((g.registered_at > 0.0).then_some(g.registered_at))
                    })
                    .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |cur| cur.min(v))));
                let rented_secs = earliest_rent.map(|since| (now - since).max(0.0));
                let rented_str = rented_secs.map(format_compact_duration);
                let rate_str = format!("{}/h", format_billing_compact(b.cost_per_hour, &b.unit));
                let budget_str = b.remaining_budget.map(|r| {
                    // When spent already carries the non-currency unit (e.g. `CU`), avoid repeating
                    // it on `bal` so the machine header stays compact on ~130-col terminals.
                    let u = b.unit.trim().to_ascii_uppercase();
                    if matches!(u.as_str(), "USD" | "$" | "EUR" | "€") {
                        format_billing_compact(r, &b.unit)
                    } else if r >= 100.0 {
                        format!("{r:.1}")
                    } else {
                        format!("{r:.2}")
                    }
                });
                let budget_full_str = b
                    .remaining_budget
                    .map(|r| format_billing_amount(r, &b.unit));
                let max_left = slots
                    .iter()
                    .filter_map(|g| g.max_runtime_remaining_secs)
                    .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |cur| cur.min(v))))
                    .or_else(|| b.max_runtime_remaining_secs());
                let left_str = max_left.map(format_compact_duration);
                let spent_str = match (b.spent, rented_secs) {
                    (Some(s), _) => Some(format_billing_compact(s, &b.unit)),
                    (None, Some(secs)) if b.cost_per_hour > 0.0 => Some(format!(
                        "~{}",
                        format_billing_compact(b.cost_per_hour * (secs / 3600.0), &b.unit)
                    )),
                    _ => None,
                };
                (
                    Some(format_compact_account(&b.account)),
                    Some(b.account.clone()),
                    Some(rate_str),
                    spent_str,
                    budget_str,
                    budget_full_str,
                    left_str,
                    max_left,
                    rented_str,
                    rented_secs,
                )
            } else {
                (None, None, None, None, None, None, None, None, None, None)
            };

        let gpus = slots
            .iter()
            .map(|g| build_live_remote_gpu_card(g, &status.jobs, &jobs_by_handle))
            .collect();
        blocks.push(LiveMachineBlock {
            alias,
            is_local: false,
            provider: provider_label,
            instance_id: Some(instance_id.clone()),
            trust_tag,
            trusted,
            account,
            raw_account,
            ram_used_mib,
            ram_total_mib,
            rate,
            spent,
            budget,
            budget_full,
            left,
            left_secs,
            rented,
            rented_secs,
            gpus,
        });
    }

    // ---- 2. Global alignment widths across ALL machines, GPUs, and active jobs ----
    let w_alias = blocks
        .iter()
        .map(|m| cell_width(&m.alias))
        .max()
        .unwrap_or(4);
    let machine_ident_w = blocks
        .iter()
        .map(|m| {
            let mut w = w_alias + 2 + cell_width(&m.provider) + 3 + cell_width(&m.trust_tag);
            if let Some(acc) = &m.account {
                w += 3 + cell_width(acc);
            }
            w
        })
        .max()
        .unwrap_or(24);
    let w_host_ram_num = blocks
        .iter()
        .filter_map(|m| match (m.ram_used_mib, m.ram_total_mib) {
            (Some(u), Some(t)) => {
                let (us, ts, _) = format_mib_pair(u, t);
                Some(us.len() + ts.len())
            }
            _ => None,
        })
        .max()
        .unwrap_or(10)
        .max(10);

    let all_gpus: Vec<&LiveGpuCardRow> = blocks.iter().flat_map(|b| b.gpus.iter()).collect();
    let w_ord = all_gpus
        .iter()
        .map(|g| cell_width(&g.ordinal_tag))
        .max()
        .unwrap_or(2)
        .max(2);
    let w_model = all_gpus
        .iter()
        .map(|g| cell_width(&g.model))
        .max()
        .unwrap_or(8);
    let w_state = all_gpus
        .iter()
        .map(|g| cell_width(&g.state))
        .max()
        .unwrap_or(5);
    let w_vram_num = all_gpus
        .iter()
        .filter_map(|g| match (g.vram_used_mib, g.vram_total_mib) {
            (Some(u), Some(t)) => {
                let (us, ts, _) = format_mib_pair(u, t);
                Some(us.len() + ts.len())
            }
            _ => None,
        })
        .max()
        .unwrap_or(10)
        .max(10);
    let w_power = all_gpus
        .iter()
        .map(|g| match (g.power_w, g.power_lim_w) {
            (Some(w), Some(l)) => format!("{w:.0}/{l:.0}W").len(),
            (Some(w), None) => format!("{w:.0}W").len(),
            (None, Some(l)) => format!("-/{l:.0}W").len(),
            (None, None) => 1,
        })
        .max()
        .unwrap_or(8)
        .max(8);

    let all_jobs: Vec<&LiveJobEntry> = all_gpus.iter().flat_map(|g| g.jobs.iter()).collect();
    let w_jid = all_jobs
        .iter()
        .map(|j| cell_width(&j.id_tag))
        .max()
        .unwrap_or(6)
        .max(6);
    let w_jreq = all_jobs
        .iter()
        .map(|j| cell_width(&j.gpu_req_text))
        .max()
        .unwrap_or(8)
        .max(8);
    let w_jvram = all_jobs
        .iter()
        .map(|j| cell_width(&j.vram_text))
        .max()
        .unwrap_or(5)
        .max(5);
    let w_jram = all_jobs
        .iter()
        .map(|j| cell_width(&j.ram_text))
        .max()
        .unwrap_or(5)
        .max(5);
    let w_jcores = all_jobs
        .iter()
        .map(|j| cell_width(&j.cores_text))
        .max()
        .unwrap_or(4)
        .max(4);
    let w_jpid = all_jobs
        .iter()
        .filter(|j| j.pid_tag != "-")
        .map(|j| cell_width(&j.pid_tag))
        .max()
        .unwrap_or(0);

    const UTIL_BAR_W: usize = 5;
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut tooltips: Vec<Option<Tooltip>> = Vec::new();

    // ---- 3. Render each Machine Card block ----
    for m in &blocks {
        // 3a. Machine header bar.
        let hdr_bg = theme::bg_machine_hdr();
        let sep_st = theme::rule(hdr_bg);
        let dot_st = theme::dim(hdr_bg);
        let mut h_spans: Vec<Span<'static>> = Vec::new();

        let lead_glyph = if theme::is_mono() { "▸ " } else { "▌ " };
        let lead_fg = if m.is_local {
            theme::fg_cyan()
        } else {
            theme::fg_amber()
        };
        h_spans.push(Span::styled(lead_glyph, theme::bold(lead_fg, hdr_bg)));
        push_padded_span(
            &mut h_spans,
            m.alias.clone(),
            w_alias,
            Left,
            theme::bold(theme::fg_bright(), hdr_bg),
        );
        h_spans.push(Span::styled("  ", theme::bg_fill(hdr_bg)));
        h_spans.push(Span::styled(
            m.provider.clone(),
            theme::style(theme::fg_text(), hdr_bg),
        ));
        h_spans.push(Span::styled(" · ", dot_st));
        let trust_st = if !m.trusted {
            theme::style(theme::fg_amber(), hdr_bg)
        } else {
            theme::muted(hdr_bg)
        };
        h_spans.push(Span::styled(m.trust_tag.clone(), trust_st));
        let mut ident_used =
            w_alias + 2 + cell_width(&m.provider) + 3 + cell_width(&m.trust_tag);
        if let Some(acc) = &m.account {
            h_spans.push(Span::styled(" · ", dot_st));
            h_spans.push(Span::styled(
                acc.clone(),
                theme::style(theme::fg_text(), hdr_bg),
            ));
            ident_used += 3 + cell_width(acc);
        }
        if machine_ident_w > ident_used {
            h_spans.push(Span::styled(
                " ".repeat(machine_ident_w - ident_used),
                theme::bg_fill(hdr_bg),
            ));
        }

        // Host RAM cluster.
        h_spans.push(Span::styled(" │ ", sep_st));
        h_spans.push(Span::styled("RAM ", theme::muted(hdr_bg)));
        match (m.ram_used_mib, m.ram_total_mib) {
            (Some(u), Some(t)) => {
                let (us, ts, ratio) = format_mib_pair(u, t);
                let pad = " ".repeat(w_host_ram_num.saturating_sub(us.len() + ts.len()));
                if !pad.is_empty() {
                    h_spans.push(Span::styled(pad, theme::bg_fill(hdr_bg)));
                }
                let ram_fg = if ratio >= 0.90 {
                    theme::fg_red()
                } else if ratio >= 0.75 {
                    theme::fg_amber()
                } else {
                    theme::fg_bright()
                };
                h_spans.push(Span::styled(us, theme::bold(ram_fg, hdr_bg)));
                h_spans.push(Span::styled(ts, theme::muted(hdr_bg)));
                let pct = (ratio * 100.0).round() as u32;
                let pct_st = if ratio >= 0.90 {
                    theme::bold(theme::fg_red(), hdr_bg)
                } else if ratio >= 0.75 {
                    theme::style(theme::fg_amber(), hdr_bg)
                } else {
                    theme::muted(hdr_bg)
                };
                h_spans.push(Span::styled(format!(" {pct:>3}%"), pct_st));
            }
            (None, Some(t)) => {
                push_padded_span(
                    &mut h_spans,
                    format_mib_compact(t),
                    w_host_ram_num + 5,
                    Left,
                    theme::muted(hdr_bg),
                );
            }
            _ => {
                push_padded_span(
                    &mut h_spans,
                    "-".into(),
                    w_host_ram_num + 5,
                    Left,
                    theme::dim(hdr_bg),
                );
            }
        }

        // Billing cluster (metered machines only — zero empty column wasteland on local host).
        let has_billing = m.rate.is_some()
            || m.spent.is_some()
            || m.budget.is_some()
            || m.left.is_some()
            || m.rented.is_some();
        if has_billing {
            h_spans.push(Span::styled(" │ ", sep_st));
            let mut wrote = false;
            if let Some(spent) = &m.spent {
                h_spans.push(Span::styled(
                    spent.clone(),
                    theme::bold(theme::fg_amber(), hdr_bg),
                ));
                if let Some(rented) = &m.rented {
                    h_spans.push(Span::styled(
                        format!(" ({rented})"),
                        theme::muted(hdr_bg),
                    ));
                }
                wrote = true;
            } else if let Some(rented) = &m.rented {
                h_spans.push(Span::styled("up ", theme::muted(hdr_bg)));
                h_spans.push(Span::styled(
                    rented.clone(),
                    theme::style(theme::fg_text(), hdr_bg),
                ));
                wrote = true;
            }
            if let Some(budget) = &m.budget {
                if wrote {
                    h_spans.push(Span::styled(" · ", dot_st));
                }
                h_spans.push(Span::styled("bal ", theme::muted(hdr_bg)));
                h_spans.push(Span::styled(
                    budget.clone(),
                    theme::style(theme::fg_text(), hdr_bg),
                ));
                if let Some(left) = &m.left {
                    let left_fg = match m.left_secs {
                        Some(s) if s < 1800.0 => theme::fg_red(),
                        Some(s) if s < 7200.0 => theme::fg_amber(),
                        _ => theme::fg_muted(),
                    };
                    h_spans.push(Span::styled(
                        format!(" ({left})"),
                        theme::style(left_fg, hdr_bg),
                    ));
                }
                wrote = true;
            } else if let Some(left) = &m.left {
                if wrote {
                    h_spans.push(Span::styled(" · ", dot_st));
                }
                let left_fg = match m.left_secs {
                    Some(s) if s < 1800.0 => theme::fg_red(),
                    Some(s) if s < 7200.0 => theme::fg_amber(),
                    _ => theme::fg_muted(),
                };
                h_spans.push(Span::styled("left ", theme::muted(hdr_bg)));
                h_spans.push(Span::styled(left.clone(), theme::style(left_fg, hdr_bg)));
                wrote = true;
            }
            if let Some(rate) = &m.rate {
                if wrote {
                    h_spans.push(Span::styled(" · ", dot_st));
                }
                h_spans.push(Span::styled(rate.clone(), theme::muted(hdr_bg)));
            }
        }
        out.push(Line::from(h_spans).style(theme::bg_fill(hdr_bg)));
        tooltips.push(Some(machine_header_tooltip(m)));

        // 3b. GPU hardware rows + grouped job rows inside this machine card.
        for g in &m.gpus {
            let gpu_bg = theme::bg_card();
            let rail_st = theme::rule(gpu_bg);
            let div_st = theme::rule(gpu_bg);
            let lbl_st = theme::muted(gpu_bg);
            let has_jobs = !g.jobs.is_empty();

            let mut g_spans: Vec<Span<'static>> = Vec::new();
            g_spans.push(Span::styled("│ ", rail_st));
            push_padded_span(
                &mut g_spans,
                g.ordinal_tag.clone(),
                w_ord,
                Left,
                theme::muted(gpu_bg),
            );
            g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
            push_padded_span(
                &mut g_spans,
                g.model.clone(),
                w_model,
                Left,
                theme::bold(theme::fg_bright(), gpu_bg),
            );
            g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
            push_padded_span(
                &mut g_spans,
                g.state.clone(),
                w_state,
                Left,
                theme::state_style(&g.state, gpu_bg),
            );

            // Compute group: UTIL + mini bar + MEM
            g_spans.push(Span::styled(" │ ", div_st));
            g_spans.push(Span::styled("UTIL ", lbl_st));
            if let Some(u) = g.util_pct {
                let u_fg = theme::util_color(f64::from(u), has_jobs);
                g_spans.push(Span::styled(format!("{u:>3}% "), theme::bold(u_fg, gpu_bg)));
                g_spans.extend(theme::mini_bar(
                    f64::from(u) / 100.0,
                    UTIL_BAR_W,
                    u_fg,
                    gpu_bg,
                ));
            } else {
                g_spans.push(Span::styled(
                    format!("{:>width$}", "-", width = 5 + UTIL_BAR_W),
                    theme::dim(gpu_bg),
                ));
            }
            g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
            g_spans.push(Span::styled("MEM ", lbl_st));
            if let Some(mem) = g.mem_pct {
                let mem_st = if mem >= 60 {
                    theme::style(theme::fg_text(), gpu_bg)
                } else {
                    theme::muted(gpu_bg)
                };
                g_spans.push(Span::styled(format!("{mem:>3}%"), mem_st));
            } else {
                g_spans.push(Span::styled("   -", theme::dim(gpu_bg)));
            }

            // VRAM group
            g_spans.push(Span::styled(" │ ", div_st));
            g_spans.push(Span::styled("VRAM ", lbl_st));
            if let (Some(u), Some(t)) = (g.vram_used_mib, g.vram_total_mib) {
                let (us, ts, ratio) = format_mib_pair(u, t);
                let pad = " ".repeat(w_vram_num.saturating_sub(us.len() + ts.len()));
                if !pad.is_empty() {
                    g_spans.push(Span::styled(pad, theme::bg_fill(gpu_bg)));
                }
                let v_fg = if ratio >= 0.94 {
                    theme::fg_red()
                } else if ratio >= 0.82 {
                    theme::fg_amber()
                } else {
                    theme::fg_bright()
                };
                g_spans.push(Span::styled(us, theme::bold(v_fg, gpu_bg)));
                g_spans.push(Span::styled(ts, theme::muted(gpu_bg)));
            } else {
                push_padded_span(&mut g_spans, "-".into(), w_vram_num, Left, theme::dim(gpu_bg));
            }

            // Power / Temp / Clock / Throttle group
            g_spans.push(Span::styled(" │ ", div_st));
            match (g.power_w, g.power_lim_w) {
                (Some(w), Some(l)) => {
                    let ws = format!("{w:.0}");
                    let ls = format!("/{l:.0}W");
                    let pad = " ".repeat(w_power.saturating_sub(ws.len() + ls.len()));
                    if !pad.is_empty() {
                        g_spans.push(Span::styled(pad, theme::bg_fill(gpu_bg)));
                    }
                    let ratio = if l > 0.0 { w / l } else { 0.0 };
                    let p_st = if ratio >= 0.85 {
                        theme::bold(theme::fg_bright(), gpu_bg)
                    } else if ratio >= 0.35 {
                        theme::style(theme::fg_text(), gpu_bg)
                    } else {
                        theme::muted(gpu_bg)
                    };
                    g_spans.push(Span::styled(ws, p_st));
                    g_spans.push(Span::styled(ls, theme::muted(gpu_bg)));
                }
                (Some(w), None) => {
                    push_padded_span(
                        &mut g_spans,
                        format!("{w:.0}W"),
                        w_power,
                        Right,
                        theme::style(theme::fg_text(), gpu_bg),
                    );
                }
                _ => {
                    push_padded_span(&mut g_spans, "-".into(), w_power, Right, theme::dim(gpu_bg));
                }
            }
            g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
            if let Some(t) = g.temp_c {
                let t_fg = theme::temp_color(t);
                g_spans.push(Span::styled(format!("{t:>2}"), theme::bold(t_fg, gpu_bg)));
                g_spans.push(Span::styled("°C", theme::muted(gpu_bg)));
            } else {
                g_spans.push(Span::styled("   -", theme::dim(gpu_bg)));
            }
            g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
            if let Some(mhz) = g.clock_mhz {
                g_spans.push(Span::styled(
                    format!("{mhz:>4}"),
                    theme::style(theme::fg_text(), gpu_bg),
                ));
                g_spans.push(Span::styled("MHz", theme::muted(gpu_bg)));
            } else {
                g_spans.push(Span::styled("      -", theme::dim(gpu_bg)));
            }

            // Show throttle ONLY when actively throttling (silence "none", "idle", and idle P8
            // SW_POWER_CAP noise when a GPU is at 0% utilization and <25% power limit).
            let idle_power_cap_noise = g.throttle == "power"
                && g.util_pct == Some(0)
                && matches!((g.power_w, g.power_lim_w), (Some(w), Some(l)) if l > 0.0 && (w / l) < 0.25);
            if g.throttle != "none" && g.throttle != "-" && g.throttle != "idle" && !idle_power_cap_noise {
                g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
                let th_fg = if g.throttle == "power" {
                    theme::fg_amber()
                } else {
                    theme::fg_red()
                };
                g_spans.push(Span::styled(g.throttle.clone(), theme::bold(th_fg, gpu_bg)));
            }

            // Fold significant `other` VRAM overhead inline on active GPUs instead of burning a row.
            if has_jobs {
                if let Some(other_mib) = g.other_vram_mib.filter(|&m| m >= 512) {
                    g_spans.push(Span::styled("  ", theme::bg_fill(gpu_bg)));
                    let oth_st = if other_mib >= 2048 {
                        theme::bold(theme::fg_amber(), gpu_bg)
                    } else {
                        theme::muted(gpu_bg)
                    };
                    g_spans.push(Span::styled(
                        format!("(+{} other)", format_mib_compact(other_mib)),
                        oth_st,
                    ));
                }
            }

            if let Some(note) = &g.note {
                g_spans.push(Span::styled(" │ ", div_st));
                g_spans.push(Span::styled(
                    note.clone(),
                    theme::style(theme::fg_amber(), gpu_bg),
                ));
            }
            out.push(Line::from(g_spans).style(theme::bg_fill(gpu_bg)));
            tooltips.push(None);

            // 3c. Active job row(s) or clean `idle` line under this GPU.
            let job_bg = theme::bg_recessed();
            let j_rail = theme::rule(job_bg);
            let j_lbl = theme::muted(job_bg);

            if g.jobs.is_empty() {
                let mut i_spans = vec![
                    Span::styled("│   └ ", j_rail),
                    Span::styled("idle", theme::dim(job_bg)),
                ];
                if let Some(other_mib) = g.other_vram_mib.filter(|&m| m >= 64) {
                    let oth_st = if other_mib >= 2048 {
                        theme::bold(theme::fg_amber(), job_bg)
                    } else {
                        theme::dim(job_bg)
                    };
                    i_spans.push(Span::styled(
                        format!("  ({} other VRAM)", format_mib_compact(other_mib)),
                        oth_st,
                    ));
                }
                out.push(Line::from(i_spans).style(theme::bg_fill(job_bg)));
                tooltips.push(None);
            } else {
                for (j_idx, job) in g.jobs.iter().enumerate() {
                    let branch = if j_idx + 1 == g.jobs.len() {
                        "│   └ "
                    } else {
                        "│   ├ "
                    };
                    let mut j_spans = vec![Span::styled(branch, j_rail)];
                    push_padded_span(
                        &mut j_spans,
                        job.id_tag.clone(),
                        w_jid,
                        Left,
                        theme::bold(theme::fg_bright(), job_bg),
                    );
                    j_spans.push(Span::styled("  ", theme::bg_fill(job_bg)));

                    // Elapsed / requested runtime (highlight only if over budget)
                    if let Some((used_part, rest_part)) = job.gpu_req_text.split_once('/') {
                        let pad = " ".repeat(w_jreq.saturating_sub(cell_width(&job.gpu_req_text)));
                        if !pad.is_empty() {
                            j_spans.push(Span::styled(pad, theme::bg_fill(job_bg)));
                        }
                        let used_st = match (job.gpu_used_secs, job.gpu_req_secs) {
                            (Some(u), Some(r)) if r > 0 && u > (r as f64) * 1.25 => {
                                theme::bold(theme::fg_red(), job_bg)
                            }
                            (Some(u), Some(r)) if r > 0 && u > (r as f64) => {
                                theme::bold(theme::fg_amber(), job_bg)
                            }
                            _ => theme::style(theme::fg_text(), job_bg),
                        };
                        j_spans.push(Span::styled(used_part.to_string(), used_st));
                        j_spans.push(Span::styled(format!("/{rest_part}"), theme::muted(job_bg)));
                    } else {
                        push_padded_span(
                            &mut j_spans,
                            job.gpu_req_text.clone(),
                            w_jreq,
                            Right,
                            theme::dim(job_bg),
                        );
                    }

                    j_spans.push(Span::styled(" │ ", j_rail));
                    j_spans.push(Span::styled("VRAM ", j_lbl));
                    push_padded_span(
                        &mut j_spans,
                        job.vram_text.clone(),
                        w_jvram,
                        Right,
                        if job.vram_text == "-" {
                            theme::dim(job_bg)
                        } else {
                            theme::style(theme::fg_text(), job_bg)
                        },
                    );
                    j_spans.push(Span::styled("  RAM ", j_lbl));
                    push_padded_span(
                        &mut j_spans,
                        job.ram_text.clone(),
                        w_jram,
                        Right,
                        if job.ram_text == "-" {
                            theme::dim(job_bg)
                        } else {
                            theme::style(theme::fg_text(), job_bg)
                        },
                    );
                    j_spans.push(Span::styled("  CPU ", j_lbl));
                    push_padded_span(
                        &mut j_spans,
                        job.cores_text.clone(),
                        w_jcores,
                        Right,
                        if job.cores_text == "-" {
                            theme::dim(job_bg)
                        } else {
                            theme::style(theme::fg_text(), job_bg)
                        },
                    );
                    if w_jpid > 0 {
                        j_spans.push(Span::styled("  ", theme::bg_fill(job_bg)));
                        let pid_display = if job.pid_tag == "-" {
                            String::new()
                        } else {
                            job.pid_tag.clone()
                        };
                        push_padded_span(
                            &mut j_spans,
                            pid_display,
                            w_jpid,
                            Left,
                            theme::muted(job_bg),
                        );
                    }
                    j_spans.push(Span::styled(" │ ", j_rail));
                    j_spans.push(Span::styled(
                        job.name.clone(),
                        theme::style(theme::fg_bright(), job_bg),
                    ));
                    out.push(Line::from(j_spans).style(theme::bg_fill(job_bg)));
                    tooltips.push(Some(live_job_row_tooltip(job)));
                }
            }
        }
    }

    // ---- 4. Abnormal-only provider warning banners ----
    for p in status.external_plugins.iter().filter(|p| is_plugin_abnormal(p)) {
        let state = printable(
            p.state
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("degraded"),
        );
        let body = format_provider_warning_body(p);
        let is_err = matches!(
            state.to_ascii_lowercase().as_str(),
            "error" | "failed" | "down" | "crash" | "fatal"
        );
        if is_err {
            out.push(theme::err_banner("ERR", &body));
        } else {
            out.push(theme::warn_banner("WARN", &body));
        }
        tooltips.push(None);
    }

    debug_assert_eq!(out.len(), tooltips.len());
    (out, tooltips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::width;
    use crate::fixtures::{own, status};
    use crate::protocol::{
        ExternalGpuProcess, ExternalGpuState, GpuProcess, JobTiming, MachineBilling,
    };

    const SW_POWER_CAP_BIT: u64 = 0x0000_0000_0000_0004;
    const SW_THERMAL_BIT: u64 = 0x0000_0000_0000_0020;
    const GPU_IDLE_BIT: u64 = 0x0000_0000_0000_0001;

    fn card_5090() -> Card {
        Card {
            name: "NVIDIA GeForce RTX 5090".into(),
            power_draw: 600.0,
            power_limit: 600.0,
            temperature: 77,
            utilization: 100,
            memory_used_mib: 10392,
            memory_total_mib: 32607,
            gpu_class: Some("rtx_5090".into()),
            compute_cap: Some([12, 0]),
            sm_count: Some(170),
            pcie_bw_gbps: Some(63.0),
            pci_gen: Some(5),
            gpu_lanes: Some(16),
            memory_utilization: Some(37),
            sm_clock_mhz: Some(2940),
            throttle_reasons: Some(SW_POWER_CAP_BIT),
            energy_mj: Some(1_000_000),
            unsupported: Vec::new(),
        }
    }

    fn ext_gpu(
        provider: &str,
        instance_id: &str,
        ordinal: u32,
        name: &str,
        cc: [u32; 2],
        vram_gib: u64,
        registered_at: f64,
    ) -> ExternalGpuView {
        ExternalGpuView {
            gpu_id: format!("{provider}-{instance_id}:{ordinal}"),
            provider: provider.into(),
            instance_id: instance_id.into(),
            machine_alias: None,
            device_ordinal: ordinal,
            name: name.into(),
            gpu_class: normalize_gpu_class(name),
            compute_cap: cc,
            sm_count: None,
            vram_total_bytes: vram_gib << 30,
            vram_reserved_bytes: 0,
            pcie_bw_gbps: None,
            pci_gen: None,
            gpu_lanes: None,
            country_code: None,
            region: None,
            billing: None,
            max_runtime_remaining_secs: None,
            host_ram_total_bytes: None,
            host_ram_used_bytes: None,
            host_cpu_cores: None,
            rented_since: Some(registered_at),
            trusted: false,
            interruptible: false,
            prefer_busy: true,
            verify_on_release: true,
            allowed_runners: vec!["opsec".into()],
            allowed_categories: None,
            state: ExternalGpuState::Ready,
            active_jobs: 0,
            active_handles: Vec::new(),
            active_job_details: Vec::new(),
            gpu_util_pct: None,
            mem_util_pct: None,
            vram_used_bytes: Some(0),
            power_watts: None,
            power_limit_watts: None,
            temp_c: None,
            sm_clock_mhz: None,
            throttle_reasons: Some(0),
            energy_mj: None,
            process_count: None,
            processes: Vec::new(),
            note: None,
            registered_at,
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
        }
    }

    #[test]
    fn provider_names_full_and_short_and_no_raw_uids() {
        assert_eq!(format_provider_name("local", false), "local");
        assert_eq!(format_provider_name("local", true), "local");
        assert_eq!(format_provider_name("colab", false), "Google Colab");
        assert_eq!(format_provider_name("colab", true), "G Colab");
        assert_eq!(format_provider_name("nebius", false), "Nebius");
        assert_eq!(format_provider_name("nebius", true), "Nebius");
        assert_eq!(format_provider_name("vast", false), "Vast.ai");
        assert_eq!(format_provider_name("vast", true), "Vast");
        assert_eq!(format_provider_name("gcp", false), "GCP");
        assert_eq!(format_provider_name("gcp", true), "GCP");
        assert_eq!(format_provider_name("aws", false), "AWS");
        assert_eq!(format_provider_name("aws", true), "AWS");
        assert_eq!(format_provider_name("nvidia", false), "NVIDIA");
        assert_eq!(format_provider_name("nvidia", true), "NV");
        assert_eq!(format_provider_name("lan", false), "LAN");
        assert_eq!(format_provider_name("lan", true), "LAN");
        assert_eq!(format_provider_name("owned", false), "LAN");
        assert_eq!(format_provider_name("runpod", false), "Runpod");
        assert_eq!(format_provider_name("runpod", true), "Runpod");
        assert_eq!(format_provider_name("lambda_labs", false), "Lambda Labs");
        assert_eq!(format_provider_name("lambda_labs", true), "Lambda");
        // Raw UUIDs must never leak through.
        assert_eq!(
            format_provider_name("550e8400-e29b-41d4-a716-446655440000", false),
            "Remote"
        );
        assert_eq!(
            format_provider_name("gpu-g4-s-usw4a0-28ucopd8ck92f", true),
            "ext"
        );
    }

    #[test]
    fn job_provider_formatting_covers_local_auto_ext_multi_machine_and_multi_gpu() {
        let local = card_5090();
        let colab1 = ext_gpu(
            "colab",
            "gpu-g4-s-usw4a0-28ucopd8ck92f",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            100.0,
        );
        let colab2 = ext_gpu(
            "colab",
            "gpu-g4-s-usw4a0-99zzzzzzzzzz",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            200.0,
        );
        let nebius1_0 = ext_gpu("nebius", "vm-alpha", 0, "NVIDIA H200 SXM", [9, 0], 141, 100.0);
        let nebius1_1 = ext_gpu("nebius", "vm-alpha", 1, "NVIDIA H200 SXM", [9, 0], 141, 100.0);
        let nebius2_0 = ext_gpu("nebius", "vm-beta", 0, "NVIDIA H200 SXM", [9, 0], 141, 200.0);
        let nebius2_1 = ext_gpu("nebius", "vm-beta", 1, "NVIDIA H200 SXM", [9, 0], 141, 200.0);

        // Single Colab machine -> no noisy #1, no :0.
        let single_ext = vec![colab1.clone(), nebius1_0.clone(), nebius1_1.clone()];
        let mut j = own(1, JobState::Running);
        j.assigned_gpu = Some("local".into());
        assert_eq!(format_job_provider(&j, Some(&local), &single_ext, false), "local");
        assert_eq!(format_job_provider(&j, Some(&local), &single_ext, true), "local");

        j.assigned_gpu = Some(colab1.gpu_id.clone());
        assert_eq!(
            format_job_provider(&j, Some(&local), &single_ext, false),
            "Google Colab"
        );
        assert_eq!(
            format_job_provider(&j, Some(&local), &single_ext, true),
            "G Colab"
        );

        // Single multi-GPU Nebius machine: running shows :0/:1, preparing omits :ordinal.
        j.assigned_gpu = Some(nebius1_0.gpu_id.clone());
        assert_eq!(format_job_provider(&j, Some(&local), &single_ext, false), "Nebius:0");
        j.assigned_gpu = Some(nebius1_1.gpu_id.clone());
        assert_eq!(format_job_provider(&j, Some(&local), &single_ext, true), "Nebius:1");

        let mut prep_nebius = own(2, JobState::Queued);
        prep_nebius.prepared_machine = Some("nebius-vm-alpha".into());
        assert_eq!(
            format_job_provider(&prep_nebius, Some(&local), &single_ext, false),
            "Nebius"
        );

        // Multi-machine disambiguation (>1 Colab, >1 Nebius).
        let multi_ext = vec![
            colab1.clone(),
            colab2.clone(),
            nebius1_0.clone(),
            nebius1_1.clone(),
            nebius2_0.clone(),
            nebius2_1.clone(),
        ];
        let mut j_c2 = own(3, JobState::Running);
        j_c2.assigned_gpu = Some(colab2.gpu_id.clone());
        assert_eq!(
            format_job_provider(&j_c2, Some(&local), &multi_ext, false),
            "Google Colab #2"
        );
        assert_eq!(
            format_job_provider(&j_c2, Some(&local), &multi_ext, true),
            "G Colab #2"
        );

        let mut j_n2_1 = own(4, JobState::Running);
        j_n2_1.assigned_gpu = Some(nebius2_1.gpu_id.clone());
        assert_eq!(
            format_job_provider(&j_n2_1, Some(&local), &multi_ext, false),
            "Nebius #2:1"
        );
        let mut prep_n2 = own(5, JobState::Queued);
        prep_n2.prepared_machine = Some("nebius-vm-beta".into());
        assert_eq!(
            format_job_provider(&prep_n2, Some(&local), &multi_ext, false),
            "Nebius #2"
        );

        // Queued routing cases.
        let q_local = own(6, JobState::Queued);
        assert_eq!(format_job_provider(&q_local, Some(&local), &single_ext, false), "local");

        let mut q_auto = own(7, JobState::Queued);
        q_auto.execution_target = Some(ExecutionTarget {
            allow_local: true,
            allow_external: true,
            ..Default::default()
        });
        assert_eq!(format_job_provider(&q_auto, Some(&local), &single_ext, false), "auto");

        // Local hardware incompatible (needs rtx_pro_6000 on 5090 host) -> "ext".
        let mut q_incompat = own(8, JobState::Queued);
        q_incompat.execution_target = Some(ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_pro_6000".into()],
            ..Default::default()
        });
        assert_eq!(
            format_job_provider(&q_incompat, Some(&local), &single_ext, false),
            "ext"
        );

        // External-only unpinned -> "ext"; external-only pinned -> provider name (no raw UID).
        let mut q_ext = own(9, JobState::Queued);
        q_ext.execution_target = Some(ExecutionTarget {
            allow_local: false,
            allow_external: true,
            ..Default::default()
        });
        assert_eq!(format_job_provider(&q_ext, Some(&local), &single_ext, false), "ext");

        let mut q_pin = own(10, JobState::Queued);
        q_pin.execution_target = Some(ExecutionTarget {
            allow_local: false,
            allow_external: true,
            gpu_id: Some(colab1.gpu_id.clone()),
            ..Default::default()
        });
        assert_eq!(
            format_job_provider(&q_pin, Some(&local), &single_ext, false),
            "Google Colab"
        );
        assert_eq!(
            format_job_provider(&q_pin, Some(&local), &single_ext, true),
            "G Colab"
        );

        // Historical job whose remote GPU is no longer active must never leak raw UID.
        let mut hist = own(11, JobState::Done);
        hist.assigned_gpu = Some("colab-gpu-g4-s-usw4a0-28ucopd8ck92f:0".into());
        assert_eq!(format_job_provider(&hist, Some(&local), &[], false), "Google Colab");
        assert_eq!(format_job_provider(&hist, Some(&local), &[], true), "G Colab");
        let tip = format_provider_tooltip(&j_c2, Some(&local), &multi_ext);
        assert!(tip
            .lines
            .iter()
            .any(|l| l.contains("gpu-g4-s-usw4a0-99zzzzzzzzzz")));
        assert!(tip.lines.iter().any(|l| l.contains("colab-2")));
    }

    #[test]
    fn gpu_models_and_classes_full_and_short() {
        let model_cases = [
            ("NVIDIA GeForce RTX 5090", "RTX 5090", "5090"),
            ("NVIDIA GeForce RTX 5080", "RTX 5080", "5080"),
            ("NVIDIA GeForce RTX 5070 Ti", "RTX 5070 Ti", "5070Ti"),
            ("NVIDIA GeForce RTX 5070", "RTX 5070", "5070"),
            ("NVIDIA GeForce RTX 4090", "RTX 4090", "4090"),
            ("NVIDIA GeForce RTX 4080", "RTX 4080", "4080"),
            ("NVIDIA GeForce RTX 3090", "RTX 3090", "3090"),
            (
                "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "RTX PRO 6000",
                "P6k",
            ),
            (
                "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
                "RTX PRO 6000",
                "P6k",
            ),
            ("NVIDIA RTX PRO 5000 Blackwell", "RTX PRO 5000", "P5k"),
            ("NVIDIA RTX PRO 4500 Blackwell", "RTX PRO 4500", "P4.5k"),
            ("NVIDIA RTX PRO 4000 Blackwell", "RTX PRO 4000", "P4k"),
            ("NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada", "6kAda"),
            ("NVIDIA RTX A6000", "RTX A6000", "A6k"),
            ("NVIDIA RTX A5000", "RTX A5000", "A5k"),
            ("NVIDIA RTX A4000", "RTX A4000", "A4k"),
            ("NVIDIA H200 SXM", "H200 SXM", "H200"),
            ("NVIDIA H200", "H200", "H200"),
            ("NVIDIA H100 80GB HBM3", "H100 SXM", "H100"),
            ("NVIDIA H100 PCIe", "H100 PCIe", "H100"),
            ("NVIDIA H100", "H100", "H100"),
            ("NVIDIA B200", "B200", "B200"),
            ("NVIDIA B300", "B300", "B300"),
            ("NVIDIA GB200", "GB200", "GB200"),
            ("NVIDIA GB300", "GB300", "GB300"),
            ("NVIDIA A100-SXM4-80GB", "A100 80GB", "A100"),
            ("NVIDIA A100 80GB PCIe", "A100 80GB", "A100"),
            ("NVIDIA L40S", "L40S", "L40S"),
            ("NVIDIA L4", "L4", "L4"),
            ("NVIDIA T4", "T4", "T4"),
            ("NVIDIA V100", "V100", "V100"),
        ];
        for (raw, full, short) in model_cases {
            assert_eq!(short_gpu_model(raw), full, "full model for {raw}");
            assert_eq!(abbrev_gpu_model(raw), short, "short model for {raw}");
        }

        let class_cases = [
            ("rtx_pro_6000", "RTX PRO 6000", "P6k"),
            ("rtx_pro_5000", "RTX PRO 5000", "P5k"),
            ("rtx_pro_4500", "RTX PRO 4500", "P4.5k"),
            ("rtx_pro_4000", "RTX PRO 4000", "P4k"),
            ("rtx_6000_ada", "RTX 6000 Ada", "6kAda"),
            ("rtx_a6000", "RTX A6000", "A6k"),
            ("rtx_a5000", "RTX A5000", "A5k"),
            ("rtx_a4000", "RTX A4000", "A4k"),
            ("rtx_5090", "RTX 5090", "5090"),
            ("rtx_5080", "RTX 5080", "5080"),
            ("rtx_5070_ti", "RTX 5070 Ti", "5070Ti"),
            ("rtx_5070", "RTX 5070", "5070"),
            ("rtx_4090", "RTX 4090", "4090"),
            ("rtx_4080", "RTX 4080", "4080"),
            ("rtx_3090", "RTX 3090", "3090"),
            ("b200", "B200", "B200"),
            ("b300", "B300", "B300"),
            ("gb200", "GB200", "GB200"),
            ("gb300", "GB300", "GB300"),
            ("h200", "H200", "H200"),
            ("h100", "H100", "H100"),
            ("a100", "A100", "A100"),
            ("l40s", "L40S", "L40S"),
            ("l4", "L4", "L4"),
            ("t4", "T4", "T4"),
            ("v100", "V100", "V100"),
            ("blackwell", "Blackwell", "BW"),
            ("hopper", "Hopper", "Hpr"),
            ("ada", "Ada", "Ada"),
            ("ada_lovelace", "Ada", "Ada"),
            ("ampere", "Ampere", "Amp"),
            ("turing", "Turing", "Tur"),
        ];
        for (raw, full, short) in class_cases {
            assert_eq!(format_gpu_class(raw, false), full, "full class {raw}");
            assert_eq!(format_gpu_class(raw, true), short, "short class {raw}");
        }
    }

    #[test]
    fn gpu_requirement_covers_every_execution_target_case() {
        let local = card_5090();
        let colab = ext_gpu(
            "colab",
            "gpu-g4-s-usw4a0-28ucopd8ck92f",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            100.0,
        );
        let exts = vec![colab.clone()];

        // 1. Running/finished on assigned GPU.
        let mut running_ext = own(1, JobState::Running);
        running_ext.assigned_gpu = Some(colab.gpu_id.clone());
        assert_eq!(format_job_gpu(&running_ext, Some(&local), &exts, false), "RTX PRO 6000");
        assert_eq!(format_job_gpu(&running_ext, Some(&local), &exts, true), "P6k");

        let mut running_loc = own(2, JobState::Running);
        running_loc.assigned_gpu = Some("local".into());
        assert_eq!(format_job_gpu(&running_loc, Some(&local), &exts, false), "RTX 5090");
        assert_eq!(format_job_gpu(&running_loc, Some(&local), &exts, true), "5090");

        // 2. Queued with 1 allowed_gpu_classes.
        let t1 = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_pro_6000".into()],
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t1), Some(&local), &exts, false), "RTX PRO 6000");
        assert_eq!(format_gpu_requirement(Some(&t1), Some(&local), &exts, true), "P6k");

        // 3. Queued with 2 allowed_gpu_classes.
        let t2 = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_5090".into(), "rtx_pro_6000".into()],
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t2), Some(&local), &exts, false),
            "RTX 5090|PRO 6000"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t2), Some(&local), &exts, true),
            "5090|P6k"
        );
        let t2_short = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["h100".into(), "h200".into()],
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t2_short), Some(&local), &exts, true), "H100|H200");

        // 4. Queued with 3+ allowed_gpu_classes.
        let t3 = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_5090".into(), "rtx_pro_6000".into(), "b200".into()],
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t3), Some(&local), &exts, false), "RTX 5090+2");
        assert_eq!(format_gpu_requirement(Some(&t3), Some(&local), &exts, true), "5090+2");

        let t3_p6k = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_pro_6000".into(), "rtx_5090".into(), "b200".into()],
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t3_p6k), Some(&local), &exts, false),
            "RTX PRO 6000+2"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t3_p6k), Some(&local), &exts, true),
            "P6k+2"
        );

        // 5. Compute cap exact / min / range / max.
        assert_eq!(format_compute_cap_range(Some([12, 0]), Some([12, 0])).as_deref(), Some("sm120"));
        assert_eq!(format_compute_cap_range(Some([12, 0]), None).as_deref(), Some("sm120+"));
        assert_eq!(
            format_compute_cap_range(Some([10, 0]), Some([12, 0])).as_deref(),
            Some("sm100-120")
        );
        assert_eq!(format_compute_cap_range(None, Some([12, 0])).as_deref(), Some("<=sm120"));

        let t_exact_cc = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            exact_compute_cap: Some([12, 0]),
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t_exact_cc), Some(&local), &exts, false), "sm120");
        assert_eq!(format_gpu_requirement(Some(&t_exact_cc), Some(&local), &exts, true), "sm120");

        let t_min_cc = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            min_compute_cap: Some([12, 0]),
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t_min_cc), Some(&local), &exts, false), "sm120+");
        assert_eq!(format_gpu_requirement(Some(&t_min_cc), Some(&local), &exts, true), "sm120+");

        // 6. Min VRAM alone.
        let t_vram = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            min_vram_bytes: Some(48u64 << 30),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_vram), Some(&local), &exts, false),
            ">=48G VRAM"
        );
        assert_eq!(format_gpu_requirement(Some(&t_vram), Some(&local), &exts, true), "48G+");

        // 7. Min SM count alone.
        let t_sm = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            min_sm_count: Some(170),
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t_sm), Some(&local), &exts, false), ">=170 SM");
        assert_eq!(format_gpu_requirement(Some(&t_sm), Some(&local), &exts, true), "170SM+");

        // 8. Combined constraints (compute cap + min VRAM, class + min VRAM).
        let t_combo = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            min_compute_cap: Some([12, 0]),
            min_vram_bytes: Some(48u64 << 30),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_combo), Some(&local), &exts, false),
            "sm120+ >=48G"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t_combo), Some(&local), &exts, true),
            "sm120+ 48G+"
        );

        let t_class_vram = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_gpu_classes: vec!["rtx_pro_6000".into()],
            min_vram_bytes: Some(48u64 << 30),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_class_vram), Some(&local), &exts, false),
            "RTX PRO 6000 >=48G"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t_class_vram), Some(&local), &exts, true),
            "P6k 48G+"
        );

        // 9. Pinned GPU ID (known vs unknown, never raw 35-char UID).
        let t_pin_known = ExecutionTarget {
            allow_local: false,
            allow_external: true,
            gpu_id: Some(colab.gpu_id.clone()),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_pin_known), Some(&local), &exts, false),
            "RTX PRO 6000"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t_pin_known), Some(&local), &exts, true),
            "P6k"
        );

        let t_pin_unknown = ExecutionTarget {
            allow_local: false,
            allow_external: true,
            gpu_id: Some("colab-gpu-g4-s-usw4a0-28ucopd8ck92f:0".into()),
            ..Default::default()
        };
        let unknown_str = format_gpu_requirement(Some(&t_pin_unknown), Some(&local), &[], false);
        assert_eq!(unknown_str, "colab:0");
        assert!(!unknown_str.contains("28ucopd8ck92f"));

        // 10. Local-only without extra filter.
        assert_eq!(format_gpu_requirement(None, Some(&local), &exts, false), "RTX 5090");
        assert_eq!(format_gpu_requirement(None, Some(&local), &exts, true), "5090");
        assert_eq!(format_gpu_requirement(None, None, &exts, false), "local");

        // 11. Completely unconstrained.
        let t_any = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            ..Default::default()
        };
        assert_eq!(format_gpu_requirement(Some(&t_any), Some(&local), &exts, false), "any");
        assert_eq!(format_gpu_requirement(Some(&t_any), Some(&local), &exts, true), "any");

        // Tooltip lists full untruncated classes.
        let mut q3 = own(30, JobState::Queued);
        q3.execution_target = Some(t3);
        let tip = format_gpu_tooltip(&q3, Some(&local), &exts);
        let joined = tip.lines.join("\n");
        assert!(joined.contains("RTX 5090") && joined.contains("RTX PRO 6000") && joined.contains("B200"));
    }

    #[test]
    fn opsec_formatting_matches_coop_yes_no() {
        assert_eq!(format_opsec(true), "yes");
        assert_eq!(format_opsec(false), "no");
        assert_eq!(format_opsec_short(true), "Y");
        assert_eq!(format_opsec_short(false), "N");

        let mut j = own(1, JobState::Queued);
        assert_eq!(format_job_opsec(&j, false), "no");
        assert_eq!(format_job_opsec(&j, true), "N");

        j.execution_target = Some(ExecutionTarget {
            opsec: Some(true),
            ..Default::default()
        });
        assert_eq!(format_job_opsec(&j, false), "yes");
        assert_eq!(format_job_opsec(&j, true), "Y");
    }

    #[test]
    fn machine_alias_registry_and_hostname_prefix_are_deterministic() {
        assert_eq!(short_hostname_prefix("papa-nixos-desktop2026"), "papa");
        assert_eq!(short_hostname_prefix("papa.local"), "papa");
        assert_eq!(short_hostname_prefix("localhost"), "local");
        assert_eq!(short_hostname_prefix(""), "local");

        let mut reg = MachineAliasRegistry::new(Some("papa"));
        assert_eq!(reg.local_alias(), "papa");
        assert_eq!(reg.local_device_id(0), "papa:0");
        assert_eq!(
            reg.register_machine("colab", "gpu-g4-s-usw4a0-28ucopd8ck92f", None),
            "colab-1"
        );
        assert_eq!(
            reg.register_machine("colab", "gpu-g4-s-usw4a0-28ucopd8ck92f", None),
            "colab-1"
        );
        assert_eq!(reg.register_machine("colab", "inst-2", None), "colab-2");
        assert_eq!(reg.register_machine("nebius", "vm-a", None), "nebius-1");
        assert_eq!(reg.register_machine("vast", "99123", None), "vast-1");
        assert_eq!(reg.register_machine("gcp", "gce-1", None), "gcp-1");
        assert_eq!(reg.register_machine("nvidia", "nv-1", None), "nvidia-1");
        assert_eq!(
            reg.register_machine("lan", "home-rig", Some("very-long-explicit-alias-12345")),
            "very-long-ex"
        );
        assert_eq!(reg.remote_device_id("nebius", "vm-a", 1), "nebius-1:1");

        // Round-trips cleanly through JSON for persistence.
        let json = serde_json::to_string(&reg).unwrap();
        let decoded: MachineAliasRegistry = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, reg);
    }

    #[test]
    fn unified_panel_renders_local_colab_and_multi_gpu_nebius_cleanly() {
        let now = 2000.0;
        let mut local_job = own(5, JobState::Running);
        local_job.label = Some("bench".into());
        local_job.assigned_gpu = Some("local".into());
        local_job.expected_runtime_secs = Some(600);
        local_job.timing = Some(JobTiming {
            gpu_seconds: 412.0,
            ..Default::default()
        });
        local_job.host_memory_used_bytes = Some((42u64 << 30) / 10);
        local_job.cpu_cores = Some(1.5);
        local_job.gpu_processes = vec![GpuProcess {
            pid: 633362,
            memory_mib: Some(10061),
            ram_mib: Some(4300),
            cpu_cores: Some(1.5),
        }];

        let mut colab = ext_gpu(
            "colab",
            "gpu-g4-s-usw4a0-28ucopd8ck92f",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            now - 605.0,
        );
        colab.billing = Some(MachineBilling {
            account: "acc_sirati_tw".into(),
            unit: "USD".into(),
            cost_per_hour: 1.40,
            remaining_budget: Some(12.0),
            spent: Some(0.23),
        });
        colab.max_runtime_remaining_secs = Some(30_840.0);
        colab.host_ram_used_bytes = Some((124u64 << 30) / 10);
        colab.host_ram_total_bytes = Some(48u64 << 30);
        colab.power_watts = Some(310.0);
        colab.power_limit_watts = Some(600.0);
        colab.temp_c = Some(64);
        colab.gpu_util_pct = Some(98);
        colab.mem_util_pct = Some(62);
        colab.vram_used_bytes = Some(48_120u64 << 20);
        colab.sm_clock_mhz = Some(2715);
        colab.throttle_reasons = Some(0);
        colab.processes = vec![ExternalGpuProcess {
            pid: 4821,
            vram_bytes: Some(48_000u64 << 20),
            ram_bytes: Some((121u64 << 30) / 10),
            cpu_cores: None, // Unknown on remote: must render "-" and NEVER "0.0"!
            sm_util_pct: Some(98),
            mem_util_pct: Some(62),
            job_handle: Some("s12".into()),
            name: None,
        }];

        let mut colab_job = own(12, JobState::Running);
        colab_job.label = Some("opsec-train".into());
        colab_job.assigned_gpu = Some(colab.gpu_id.clone());
        colab_job.expected_runtime_secs = Some(300);
        colab_job.timing = Some(JobTiming {
            gpu_seconds: 85.0,
            ..Default::default()
        });
        // Simulate local proxy setting cpu_cores = Some(0.0) on OwnJob: remote display MUST ignore it!
        colab_job.cpu_cores = Some(0.0);
        colab_job.host_memory_used_bytes = Some(12 << 20);

        let mut nebius_0 = ext_gpu(
            "nebius",
            "vm-h200-eu-01",
            0,
            "NVIDIA H200 SXM",
            [9, 0],
            141,
            now - 1800.0,
        );
        nebius_0.billing = Some(MachineBilling {
            account: "nebius-eu".into(),
            unit: "USD".into(),
            cost_per_hour: 5.80,
            remaining_budget: Some(100.0),
            spent: Some(2.90),
        });
        nebius_0.host_ram_used_bytes = Some(64u64 << 30);
        nebius_0.host_ram_total_bytes = Some(256u64 << 30);
        nebius_0.power_watts = Some(120.0);
        nebius_0.power_limit_watts = Some(700.0);
        nebius_0.temp_c = Some(38);
        nebius_0.gpu_util_pct = Some(0);
        nebius_0.mem_util_pct = Some(0);
        nebius_0.vram_used_bytes = Some(0);
        nebius_0.sm_clock_mhz = Some(345);
        nebius_0.throttle_reasons = Some(GPU_IDLE_BIT);

        let mut nebius_1 = nebius_0.clone();
        nebius_1.device_ordinal = 1;
        nebius_1.gpu_id = "nebius-vm-h200-eu-01:1".into();
        nebius_1.power_watts = Some(480.0);
        nebius_1.temp_c = Some(61);
        nebius_1.gpu_util_pct = Some(95);
        nebius_1.mem_util_pct = Some(78);
        nebius_1.vram_used_bytes = Some(92_160u64 << 20);
        nebius_1.sm_clock_mhz = Some(1980);
        nebius_1.throttle_reasons = Some(SW_THERMAL_BIT);
        nebius_1.processes = vec![ExternalGpuProcess {
            pid: 9011,
            vram_bytes: Some(92_000u64 << 20),
            ram_bytes: Some(24u64 << 30),
            cpu_cores: Some(4.0),
            sm_util_pct: Some(95),
            mem_util_pct: Some(78),
            job_handle: Some("s14".into()),
            name: None,
        }];

        let mut nebius_job = own(14, JobState::Running);
        nebius_job.label = Some("h200-run".into());
        nebius_job.assigned_gpu = Some(nebius_1.gpu_id.clone());
        nebius_job.expected_runtime_secs = Some(600);
        nebius_job.timing = Some(JobTiming {
            gpu_seconds: 120.0,
            ..Default::default()
        });

        let mut st = status(vec![local_job, colab_job, nebius_job], Vec::new());
        st.card = Telemetry::Read(card_5090());
        st.host_memory = Some(HostMemory {
            used_mib: 44_851, // ~43.8 GiB
            total_mib: 94_106, // ~91.9 GiB
        });
        st.external_gpus = vec![colab, nebius_0, nebius_1];
        st.external_plugins = vec![
            ExternalPluginView {
                plugin: "colab-rental".into(),
                state: Some("active".into()),
                summary: "watching 1 GPU, 0 errors".into(),
                watch_runners: vec!["opsec".into()],
                gpus: 1,
                updated_at: now,
            },
            ExternalPluginView {
                plugin: "nebius-rental".into(),
                state: Some("idle".into()),
                summary: "circuit breaker: closed".into(),
                watch_runners: vec!["opsec".into()],
                gpus: 2,
                updated_at: now,
            },
        ];

        let lines = render_unified_machines_panel_at(&st, Some("papa"), None, now);
        let full_text = lines.join("\n");

        // 1. Zero PLUGIN header in healthy state.
        assert!(!full_text.contains("PLUGIN"), "unexpected PLUGIN table:\n{full_text}");
        assert!(!full_text.contains("warning:"), "unexpected plugin warning:\n{full_text}");

        // 2. Zero raw UIDs anywhere in panel rows.
        assert!(
            !full_text.contains("gpu-g4-s-usw4a0-28ucopd8ck92f"),
            "raw UID leaked:\n{full_text}"
        );
        assert!(
            !full_text.contains("vm-h200-eu-01"),
            "raw instance_id leaked:\n{full_text}"
        );

        // 3. Machine table has local + Colab + Nebius in one unified table with billing columns.
        assert!(lines[0].starts_with("MACHINE") && lines[0].contains("PROVIDER") && lines[0].contains("ACCOUNT"));
        assert!(lines[1].starts_with("papa") && lines[1].contains("local trusted"));
        // Unmetered local row has blank billing columns (ends after HOST RAM).
        assert!(lines[1].trim_end().ends_with("GiB"), "papa row: {}", lines[1]);
        assert!(lines[2].starts_with("colab-1") && lines[2].contains("Google Colab"));
        assert!(lines[3].starts_with("nebius-1") && lines[3].contains("Nebius"));

        // 4. Unified GPU header with identical columns & alignment across local and remote GPUs.
        let gpu_hdr_idx = lines.iter().position(|l| l.starts_with("GPU")).unwrap();
        let gpu_hdr = &lines[gpu_hdr_idx];
        for col in ["GPU", "MODEL", "STATE", "POWER", "TEMP", "UTIL", "MEM", "VRAM", "CLOCK", "THROTTLE"] {
            assert!(gpu_hdr.contains(col), "missing GPU col {col}: {gpu_hdr}");
        }
        assert!(!gpu_hdr.contains("NOTE"), "NOTE must be omitted when empty: {gpu_hdr}");

        // Local GPU row populates MEM, CLOCK, THROTTLE, STATE identically to remote GPUs.
        let papa_gpu = lines.iter().find(|l| l.starts_with("papa:0")).unwrap();
        assert!(papa_gpu.contains("RTX 5090"));
        assert!(papa_gpu.contains("ready"));
        assert!(papa_gpu.contains("37 %"));
        assert!(papa_gpu.contains("2940 MHz"));
        assert!(papa_gpu.contains("power"));

        let colab_gpu = lines.iter().find(|l| l.starts_with("colab-1:0")).unwrap();
        assert!(colab_gpu.contains("RTX PRO 6000"));
        assert!(colab_gpu.contains("2715 MHz"));
        assert!(colab_gpu.contains("none"));

        let neb1_gpu = lines.iter().find(|l| l.starts_with("nebius-1:1")).unwrap();
        assert!(neb1_gpu.contains("H200 SXM"));
        assert!(neb1_gpu.contains("thermal"));

        // Alignment check: STATE and CLOCK columns start at the exact same column on every GPU row.
        let state_col = gpu_hdr.find("STATE").unwrap();
        assert_eq!(&papa_gpu[state_col..state_col + 5], "ready");
        assert_eq!(&colab_gpu[state_col..state_col + 5], "ready");
        assert_eq!(&neb1_gpu[state_col..state_col + 5], "ready");

        // 5. Remote unknown CORES renders "-" (NEVER local proxy "0.0").
        let colab_proc = lines.iter().find(|l| l.contains("opsec-train (12)")).unwrap();
        assert!(!colab_proc.contains("0.0"), "leaked proxy 0.0 cores: {colab_proc}");
        assert!(colab_proc.contains(" - "), "missing '-' for unknown remote cores: {colab_proc}");

        // 6. Idle GPU (nebius-1:0) prints single compact indented `  other 0 MiB` without PID header.
        let neb0_idx = lines.iter().position(|l| l.starts_with("nebius-1:0")).unwrap();
        assert_eq!(lines[neb0_idx + 1], "  other 0 MiB");

        // 7. Compact panel width (<= 125 cols across every single line).
        for line in &lines {
            assert!(
                width(line) <= 125,
                "panel line too wide ({} cols): {line}",
                width(line)
            );
        }

        // 8. Abnormal provider states emit compact warning lines without internal `plugin` jargon.
        st.external_plugins[0].state = Some("paused".into());
        st.external_plugins[0].summary = "budget cap reached".into();
        st.external_plugins[1].state = Some("error".into());
        st.external_plugins[1].summary = "circuit breaker open after 3 failures".into();
        let warns = render_plugin_warnings(&st.external_plugins);
        assert_eq!(warns.len(), 2);
        assert!(
            warns[0].contains("colab-rental auto-provisioning paused: budget cap reached"),
            "got: {}",
            warns[0]
        );
        assert!(
            warns[1].contains("nebius-rental provider error: circuit breaker open after 3 failures"),
            "got: {}",
            warns[1]
        );
        assert!(!warns.iter().any(|w| w.contains("plugin ")));

        let abnormal_panel = render_unified_machines_panel_at(&st, Some("papa"), None, now);
        assert!(!abnormal_panel.iter().any(|l| l.starts_with("PLUGIN")));
        assert!(
            abnormal_panel
                .iter()
                .any(|l| l.contains("warning: colab-rental auto-provisioning paused"))
        );
        assert!(
            abnormal_panel
                .iter()
                .any(|l| l.contains("warning: nebius-rental provider error"))
        );
        assert!(!abnormal_panel.iter().any(|l| l.contains("plugin ")));
    }

    #[test]
    fn plugin_warning_helper_distinguishes_healthy_from_degraded_or_breaker() {
        let healthy = vec![
            ExternalPluginView {
                plugin: "p1".into(),
                state: Some("active".into()),
                summary: "0 errors, 1 GPU".into(),
                watch_runners: vec![],
                gpus: 1,
                updated_at: 0.0,
            },
            ExternalPluginView {
                plugin: "p2".into(),
                state: Some("idle".into()),
                summary: String::new(),
                watch_runners: vec![],
                gpus: 0,
                updated_at: 0.0,
            },
        ];
        assert!(render_plugin_warnings(&healthy).is_empty());

        let degraded = vec![
            ExternalPluginView {
                plugin: "p3".into(),
                state: Some("active".into()),
                summary: "circuit breaker tripped".into(),
                watch_runners: vec![],
                gpus: 0,
                updated_at: 0.0,
            },
            ExternalPluginView {
                plugin: "p4".into(),
                state: Some("degraded".into()),
                summary: "API timeout".into(),
                watch_runners: vec![],
                gpus: 0,
                updated_at: 0.0,
            },
        ];
        let lines = render_plugin_warnings(&degraded);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("p3 provider warning: circuit breaker tripped"));
        assert!(lines[1].contains("p4 provider degraded: API timeout"));
        assert!(!lines.iter().any(|l| l.contains("plugin ")));
    }

    #[test]
    fn panel_omits_billing_columns_when_unmetered_and_shows_note_only_when_non_redundant() {
        let mut st = status(Vec::new(), Vec::new());
        st.card = Telemetry::Read(card_5090());
        st.host_memory = Some(HostMemory {
            used_mib: 44_851,
            total_mib: 94_106,
        });
        let mut lan = ext_gpu("lan", "box2", 0, "NVIDIA RTX 4090", [8, 9], 24, 100.0);
        lan.trusted = true;
        lan.note = Some("ready".into()); // redundant with STATE -> must NOT add NOTE column
        st.external_gpus = vec![lan];

        let lines = render_unified_machines_panel_at(&st, Some("papa"), None, 500.0);
        assert!(!lines[0].contains("ACCOUNT") && !lines[0].contains("RATE"));
        let gpu_hdr = lines.iter().find(|l| l.starts_with("GPU")).unwrap();
        assert!(!gpu_hdr.contains("NOTE"), "redundant note added NOTE col: {gpu_hdr}");

        // Real operational note adds NOTE column cleanly.
        st.external_gpus[0].note = Some("spot reclaim in 90s".into());
        let lines_with_note = render_unified_machines_panel_at(&st, Some("papa"), None, 500.0);
        let gpu_hdr2 = lines_with_note.iter().find(|l| l.starts_with("GPU")).unwrap();
        assert!(gpu_hdr2.contains("NOTE"));
        assert!(lines_with_note
            .iter()
            .any(|l| l.contains("spot reclaim in 90s")));
    }

    #[test]
    fn local_gpu_states_detail_lines_and_additional_target_constraints() {
        let local = card_5090();
        let mut st = status(Vec::new(), Vec::new());
        st.card = Telemetry::Read(local.clone());
        st.owner = "ninfer".into();
        st.serve.phase = "SERVING".into();
        let serving_lines = render_unified_machines_panel_at(&st, Some("papa"), None, 100.0);
        let serving_gpu = serving_lines.iter().find(|l| l.starts_with("papa:0")).unwrap();
        assert!(serving_gpu.contains("serving"), "{serving_gpu}");

        st.owner = "queue".into();
        st.serve.phase = "OFF".into();
        st.card = Telemetry::Unavailable {
            error: "NVML timeout".into(),
        };
        let unans_lines = render_unified_machines_panel_at(&st, Some("papa"), None, 100.0);
        let unans_gpu = unans_lines.iter().find(|l| l.starts_with("papa:0")).unwrap();
        assert!(unans_gpu.contains("unanswered"), "{unans_gpu}");
        assert!(unans_gpu.contains("NVML timeout"), "{unans_gpu}");

        // Additional ExecutionTarget constraints: allowed_compute_caps, SM range, PCIe, name.
        let t_caps = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            allowed_compute_caps: vec![[12, 0], [10, 0]],
            min_sm_count: Some(128),
            max_sm_count: Some(188),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_caps), Some(&local), &[], false),
            "sm100|120 128-188 SM"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t_caps), Some(&local), &[], true),
            "sm100|120 128-188SM"
        );

        let t_pcie = ExecutionTarget {
            allow_local: true,
            allow_external: true,
            min_pcie_bw_gbps: Some(32.0),
            gpu_name_contains: Some("Blackwell".into()),
            ..Default::default()
        };
        assert_eq!(
            format_gpu_requirement(Some(&t_pcie), Some(&local), &[], false),
            ">=32GB/s ~Blackwell"
        );
        assert_eq!(
            format_gpu_requirement(Some(&t_pcie), Some(&local), &[], true),
            "32G/s+ ~Blackwel"
        );

        // Single-job detail lines include human-readable labels AND raw identifiers.
        let mut colab = ext_gpu(
            "colab",
            "gpu-g4-s-usw4a0-28ucopd8ck92f",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            100.0,
        );
        colab.billing = Some(MachineBilling {
            account: "acc_sirati_tw".into(),
            unit: "USD".into(),
            cost_per_hour: 1.40,
            remaining_budget: Some(10.0),
            spent: None,
        });
        let ctx = GpuDisplayContext::new(
            Some(&local),
            std::slice::from_ref(&colab),
            MachineAliasRegistry::from_external_gpus(Some("papa"), std::slice::from_ref(&colab)),
        );
        let mut j = own(42, JobState::Running);
        j.assigned_gpu = Some(colab.gpu_id.clone());
        j.execution_target = Some(ExecutionTarget {
            opsec: Some(true),
            allow_local: true,
            allow_external: true,
            ..Default::default()
        });
        let details = ctx.job_device_detail_lines(&j).join("\n");
        assert!(details.contains("provider: Google Colab"), "{details}");
        assert!(details.contains("gpu: RTX PRO 6000"), "{details}");
        assert!(details.contains("opsec: yes"), "{details}");
        assert!(details.contains("colab-1:0"), "{details}");
        assert!(details.contains("gpu-g4-s-usw4a0-28ucopd8ck92f"), "{details}");
        assert!(details.contains("acc_sirati_tw"), "{details}");
    }

    #[test]
    fn live_panel_groups_machines_aggregates_multi_pid_and_hides_idle_power_cap_noise() {
        let mut s = status(Vec::new(), Vec::new());
        let mut local = card_5090();
        local.throttle_reasons = Some(SW_POWER_CAP_BIT);
        s.card = Telemetry::Read(local);
        s.host_memory = Some(crate::protocol::HostMemory {
            used_mib: 65_536,
            total_mib: 94_106,
        });

        let mut j1 = own(14050, JobState::Running);
        j1.label = Some("wave25_taguchi R12".into());
        j1.expected_runtime_secs = Some(1900);
        j1.host_memory_used_bytes = Some(10 * (1u64 << 30));
        j1.cpu_cores = Some(1.1);
        j1.timing = Some(JobTiming {
            gpu_seconds: 284.0,
            ..Default::default()
        });
        j1.gpu_processes = vec![
            GpuProcess {
                pid: 2030872,
                memory_mib: Some(5064),
                ram_mib: Some(10240),
                cpu_cores: Some(1.1),
            },
            GpuProcess {
                pid: 2035450,
                memory_mib: Some(5064),
                ram_mib: Some(10240),
                cpu_cores: Some(1.1),
            },
        ];
        s.jobs.push(j1);

        let raw_uid = "gpu-g4-s-use5a2-i9vc21gjek06";
        let mut colab = ext_gpu(
            "colab",
            raw_uid,
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            1000.0,
        );
        colab.power_watts = Some(30.0);
        colab.power_limit_watts = Some(600.0);
        colab.gpu_util_pct = Some(0);
        colab.mem_util_pct = Some(0);
        colab.vram_used_bytes = Some(636 << 20);
        colab.throttle_reasons = Some(SW_POWER_CAP_BIT);
        colab.billing = Some(MachineBilling {
            account: "acc_krupp_benedikt2".into(),
            unit: "CU".into(),
            cost_per_hour: 12.35,
            remaining_budget: Some(2478.7),
            spent: Some(7.75),
        });
        s.external_gpus.push(colab);

        let (lines, tooltips) = theme::with_colors_enabled(true, || {
            let ctx = GpuDisplayContext::from_status(&s, Some("papa"));
            ctx.render_live_panel_with_tooltips_at(&s, 3258.0)
        });
        let plain: Vec<String> = lines.iter().map(theme::line_plain_text).collect();
        let joined = plain.join("\n");

        // Cohesive 6-line panel: 3 lines for papa + 3 lines for colab-1 (no repeated PID/VRAM sub-headers).
        assert_eq!(plain.len(), 6, "{joined}");
        assert_eq!(tooltips.len(), plain.len());
        assert!(!joined.contains("PID") && !joined.contains("GPU/REQ"), "{joined}");
        assert!(!joined.contains(raw_uid), "raw UID must never leak into live panel:\n{joined}");

        // Multi-PID job aggregated into ONE line with summed VRAM (~9.9G), compact <= 5 symbol durations (`4m44s/31m40`), and `2 pids`, name printed once.
        assert_eq!(joined.matches("wave25_taguchi R12").count(), 1, "{joined}");
        assert!(
            plain[2].contains("#14050")
                && plain[2].contains("4m44s/31m40")
                && plain[2].contains("2 pids")
                && plain[2].contains("9.9G"),
            "{}",
            plain[2]
        );

        // Local 600/600W keeps `power` throttle; idle 30/600W Colab silences P8 idle `power` noise.
        assert!(plain[1].contains("power"), "{}", plain[1]);
        assert!(!plain[4].contains("power"), "idle 30/600W card should not flash power throttle: {}", plain[4]);
        assert!(
            plain[3].contains("Google Colab")
                && plain[3].contains("krupp_benedikt2")
                && plain[3].contains("7.75 CU (37m38)"),
            "{}",
            plain[3]
        );
        assert!(plain[5].contains("idle") && plain[5].contains("636M other VRAM"), "{}", plain[5]);

        // Tooltips align 1:1 with panel rows: machine headers & active jobs expose detailed durations, GPU & idle rows are None.
        let local_hdr_tip = tooltips[0].as_ref().expect("local machine header tooltip");
        assert!(
            local_hdr_tip.lines.join("\n").contains("machine:  papa"),
            "{:?}",
            local_hdr_tip.lines
        );
        assert!(tooltips[1].is_none());
        let job_tip = tooltips[2].as_ref().expect("active GPU job tooltip");
        let job_tip_text = job_tip.lines.join("\n");
        assert!(job_tip_text.contains("handle:   s14050"), "{job_tip_text}");
        assert!(job_tip_text.contains("name:     wave25_taguchi R12"), "{job_tip_text}");
        assert!(job_tip_text.contains("gpu time: 4m44s"), "{job_tip_text}");
        assert!(job_tip_text.contains("expected: 31m40s"), "{job_tip_text}");
        assert!(job_tip_text.contains("PIDs:     2030872, 2035450"), "{job_tip_text}");

        let colab_hdr_tip = tooltips[3].as_ref().expect("colab machine header tooltip");
        let colab_hdr_text = colab_hdr_tip.lines.join("\n");
        assert!(colab_hdr_text.contains("machine:  colab-1"), "{colab_hdr_text}");
        assert!(colab_hdr_text.contains("rented:   37m38s"), "{colab_hdr_text}");
        assert!(colab_hdr_text.contains("left:"), "{colab_hdr_text}");
        assert!(colab_hdr_text.contains("account:  acc_krupp_benedikt2"), "{colab_hdr_text}");
        assert!(tooltips[4].is_none());
        assert!(tooltips[5].is_none());
    }

    #[test]
    fn live_panel_monochrome_mode_emits_no_rgb_or_indexed_colors() {
        let mut s = status(Vec::new(), Vec::new());
        s.card = Telemetry::Read(card_5090());
        let colab = ext_gpu(
            "colab",
            "gpu-g4-s-mono-test",
            0,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            96,
            1000.0,
        );
        s.external_gpus.push(colab);

        let lines = theme::with_colors_enabled(false, || {
            let ctx = GpuDisplayContext::from_status(&s, Some("papa"));
            ctx.render_live_panel_at(&s, 1120.0)
        });
        assert!(!lines.is_empty());
        for line in &lines {
            assert!(
                matches!(line.style.fg, None | Some(ratatui::style::Color::Reset)),
                "line fg leaked color in mono mode: {:?}",
                line.style
            );
            assert!(
                matches!(line.style.bg, None | Some(ratatui::style::Color::Reset)),
                "line bg leaked color in mono mode: {:?}",
                line.style
            );
            for span in &line.spans {
                assert!(
                    matches!(span.style.fg, None | Some(ratatui::style::Color::Reset)),
                    "span fg leaked color in mono mode: {:?} on {:?}",
                    span.style,
                    span.content
                );
                assert!(
                    matches!(span.style.bg, None | Some(ratatui::style::Color::Reset)),
                    "span bg leaked color in mono mode: {:?} on {:?}",
                    span.style,
                    span.content
                );
            }
        }
    }
}
