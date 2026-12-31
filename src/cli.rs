//! gpu-run's command and flag tables, shared by its parser and its bash
//! completion so the two cannot drift.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::protocol::{Category, Status};

pub const SOCKET: &str = "--socket";

pub const SUBMIT: &str = "submit";
pub const DEFER: &str = "defer";
pub const RESUME: &str = "resume";
pub const PENDING: &str = "pending";
pub const NOTIFY: &str = "notify";
pub const IDLE_NOTIFY: &str = "idle-notify";
pub const IDLE_NOTIFY_ADD: &str = "add";
pub const IDLE_NOTIFY_LIST: &str = "list";
pub const IDLE_NOTIFY_REMOVE: &str = "remove";
pub const IDLE_NOTIFY_ACTIONS: &[&str] = &[IDLE_NOTIFY_ADD, IDLE_NOTIFY_LIST, IDLE_NOTIFY_REMOVE];
pub const PREPARE_RESTART: &str = "prepare-restart";
pub const CANCEL_RESTART: &str = "cancel-restart";
pub const PLACE: &str = "place";
pub const STATUS: &str = "status";
pub const GPUS: &str = "gpus";
pub const DISKS: &str = "disks";
pub const SWITCH_GPU: &str = "switch-gpu";
pub const SWITCH_NINFER: &str = "switch-ninfer";
pub const EMERGENCY_NINFER: &str = "emergency-ninfer";
pub const RENTAL: &str = "rental";
pub const RENTAL_STOP: &str = "stop";
pub const RENTAL_EXTEND_DEADLINE: &str = "extend-deadline";
pub const RENTAL_EXTEND_IDLE: &str = "extend-idle";
pub const RENTAL_ACTIONS: &[&str] = &[RENTAL_STOP, RENTAL_EXTEND_DEADLINE, RENTAL_EXTEND_IDLE];
pub const WAIT: &str = "wait";
pub const LOGS: &str = "logs";
pub const HISTORY: &str = "history";
pub const CHANGE_PRIORITY: &str = "priority";
pub const CANCEL: &str = "cancel";
pub const KILL: &str = "kill";
pub const SET_HOST_CACHE: &str = "set-host-cache";
pub const SET_PROFILE: &str = "set-profile";
pub const SERVE: &str = "serve";
pub const COMPLETIONS: &str = "completions";

pub const SUBCOMMANDS: &[&str] = &[
    SUBMIT,
    DEFER,
    RESUME,
    PENDING,
    NOTIFY,
    IDLE_NOTIFY,
    PREPARE_RESTART,
    CANCEL_RESTART,
    PLACE,
    STATUS,
    GPUS,
    DISKS,
    SWITCH_GPU,
    SWITCH_NINFER,
    EMERGENCY_NINFER,
    RENTAL,
    WAIT,
    LOGS,
    HISTORY,
    CHANGE_PRIORITY,
    CANCEL,
    KILL,
    SET_HOST_CACHE,
    SET_PROFILE,
    SERVE,
    COMPLETIONS,
];

pub const EXCLUSIVE: &str = "--exclusive";
pub const SHARED: &str = "--shared";
pub const VRAM: &str = "--vram";
pub const CATEGORY: &str = "--category";
pub const COOPERATIVE: &str = "--cooperative";
pub const TURN: &str = "--turn-secs";
pub const PRIORITY: &str = "--priority";
pub const TIMEOUT: &str = "--timeout";
pub const NAME: &str = "--name";
pub const COMMAND: &str = "--command";
pub const EXPECTED: &str = "--expected-secs";
pub const WATCHDOG: &str = "--watchdog";
pub const SHARE: &str = "--share";
pub const IDLE_ONLY: &str = "--idle-only";
pub const IDLE_DWELL: &str = "--idle-dwell-secs";
pub const PREPARE_LEAD: &str = "--prepare-lead-secs";
pub const HOST_MEMORY: &str = "--host-memory";
pub const MAX_RUNTIME: &str = "--max-runtime-secs";
pub const SHUTDOWN_GRACE: &str = "--shutdown-grace-secs";
pub const KILL_GRACE: &str = "--kill-grace-secs";
pub const LABEL: &str = "--label";
pub const CANCEL_FILE: &str = "--cancel-file";
pub const AGENT: &str = "--agent";
pub const KERNEL_NAME: &str = "--kernel-name";
pub const MEASUREMENT_CELL: &str = "--measurement-cell";
pub const EXPERIMENT_NAME: &str = "--experiment-name";
pub const ITERATION_NAME: &str = "--iteration-name";
pub const MODEL_NAME: &str = "--model-name";
pub const PURPOSE: &str = "--purpose";
pub const GIT_VERSION: &str = "--git-version";
pub const GIT_BRANCH: &str = "--git-branch";
pub const CLUSTER: &str = "--cluster";
pub const MEAN_POWER_ALERT: &str = "--mean-power-alert";
pub const MEAN_USAGE_ALERT: &str = "--mean-usage-alert";
pub const CONTINUE_JOB: &str = "--continue-job";
pub const RUNNER: &str = "--runner";
pub const OPSEC: &str = "--opsec";
pub const NO_OPSEC: &str = "--no-opsec";
pub const ALLOW_EXTERNAL: &str = "--allow-external";
pub const NO_LOCAL: &str = "--no-local";
pub const EXTERNAL_ONLY: &str = "--external-only";
pub const PREFER_LOCAL: &str = "--prefer-local";
pub const GPU_CLASS: &str = "--gpu-class";
pub const ARCH: &str = "--arch";
pub const COMPUTE_CAP: &str = "--compute-cap";
pub const MIN_COMPUTE_CAP: &str = "--min-compute-cap";
pub const EXACT_COMPUTE_CAP: &str = "--exact-compute-cap";
pub const MIN_VRAM: &str = "--min-vram";
pub const MIN_SM_COUNT: &str = "--min-sm-count";
pub const MAX_SM_COUNT: &str = "--max-sm-count";
pub const MIN_PCIE_BW: &str = "--min-pcie-bw";
pub const MIN_PCI_GEN: &str = "--min-pci-gen";
pub const MIN_GPU_LANES: &str = "--min-gpu-lanes";
pub const MIN_HOST_RAM: &str = "--min-host-ram";
pub const ALLOW_INTERRUPTIBLE: &str = "--allow-interruptible";
pub const NO_INTERRUPTIBLE: &str = "--no-interruptible";
pub const ALLOW_CHINA: &str = "--allow-china";
pub const GPU_NAME_CONTAINS: &str = "--gpu-name-contains";
pub const GPU_ID: &str = "--gpu-id";
pub const NOTIFY_T3: &str = "--notify-t3";
pub const NOTIFY_MESSAGE: &str = "--notify-message";
pub const NOTIFY_THREAD: &str = "--thread";
pub const PROVIDER: &str = "--provider";
pub const MIN_IDLE: &str = "--min-idle";
pub const COOLDOWN: &str = "--cooldown";
pub const MESSAGE: &str = "--message";
pub const FAIL_FAST: &str = "--fail-fast";
pub const CHECKPOINT: &str = "--checkpoint";
pub const CHECKPOINT_DIR: &str = "--checkpoint-dir";
pub const GRACE: &str = "--grace";
pub const REASON: &str = "--reason";
pub const FORCE: &str = "--force";
pub const SECS: &str = "--secs";
pub const UNTIL: &str = "--until";
pub const WAIT_FLAG: &str = "--wait";
pub const ALL: &str = "--all";
pub const WATCH: &str = "--watch";
pub const DRY_RUN: &str = "--dry-run";
pub const SELF_LEASED: &str = "--self-leased";
pub const WORK_ID: &str = "--work-id";
pub const END: &str = "--";
pub const MODES: &[&str] = &[EXCLUSIVE, SHARED];
pub const SUBMIT_FLAGS: &[&str] = &[
    EXCLUSIVE,
    SHARED,
    VRAM,
    CATEGORY,
    COOPERATIVE,
    TURN,
    PRIORITY,
    TIMEOUT,
    EXPECTED,
    WATCHDOG,
    SHARE,
    KILL_GRACE,
    IDLE_ONLY,
    IDLE_DWELL,
    NAME,
    AGENT,
    KERNEL_NAME,
    MEASUREMENT_CELL,
    EXPERIMENT_NAME,
    ITERATION_NAME,
    MODEL_NAME,
    PURPOSE,
    GIT_VERSION,
    GIT_BRANCH,
    CLUSTER,
    MEAN_POWER_ALERT,
    MEAN_USAGE_ALERT,
    RUNNER,
    OPSEC,
    NO_OPSEC,
    ALLOW_EXTERNAL,
    NO_LOCAL,
    EXTERNAL_ONLY,
    PREFER_LOCAL,
    GPU_CLASS,
    ARCH,
    COMPUTE_CAP,
    MIN_COMPUTE_CAP,
    EXACT_COMPUTE_CAP,
    MIN_VRAM,
    MIN_SM_COUNT,
    MAX_SM_COUNT,
    MIN_PCIE_BW,
    MIN_PCI_GEN,
    MIN_GPU_LANES,
    MIN_HOST_RAM,
    ALLOW_INTERRUPTIBLE,
    NO_INTERRUPTIBLE,
    ALLOW_CHINA,
    GPU_NAME_CONTAINS,
    GPU_ID,
    NOTIFY_T3,
    NOTIFY_MESSAGE,
    WORK_ID,
    END,
];
/// Flags followed by a value.
pub const VALUED: &[&str] = &[
    VRAM,
    CATEGORY,
    TURN,
    PRIORITY,
    TIMEOUT,
    EXPECTED,
    WATCHDOG,
    SHARE,
    KILL_GRACE,
    IDLE_DWELL,
    NAME,
    AGENT,
    KERNEL_NAME,
    MEASUREMENT_CELL,
    EXPERIMENT_NAME,
    ITERATION_NAME,
    MODEL_NAME,
    PURPOSE,
    GIT_VERSION,
    GIT_BRANCH,
    CLUSTER,
    MEAN_POWER_ALERT,
    MEAN_USAGE_ALERT,
    CONTINUE_JOB,
    RUNNER,
    GPU_CLASS,
    ARCH,
    COMPUTE_CAP,
    MIN_COMPUTE_CAP,
    EXACT_COMPUTE_CAP,
    MIN_VRAM,
    MIN_SM_COUNT,
    MAX_SM_COUNT,
    MIN_PCIE_BW,
    MIN_PCI_GEN,
    MIN_GPU_LANES,
    MIN_HOST_RAM,
    GPU_NAME_CONTAINS,
    GPU_ID,
    NOTIFY_MESSAGE,
    NOTIFY_THREAD,
    PROVIDER,
    MIN_IDLE,
    COOLDOWN,
    MESSAGE,
    CHECKPOINT,
    CHECKPOINT_DIR,
    GRACE,
    REASON,
    SECS,
    UNTIL,
    WORK_ID,
];

pub const APPLY_NOW: &str = "--apply-now";
pub const JSON: &str = "--json";
pub const JSON_FILE: &str = "--json-file";
pub const OVERWRITE: &str = "--overwrite";
pub const RECORD_HISTORICAL: &str = "record-historical";
pub const LIVE: &str = "--live";
pub const FOLLOW: &str = "-f";

pub const STATUS_FLAGS: [&str; 3] = [JSON, COMMAND, LIVE];

pub const LIMIT: &str = "--limit";
pub const HISTORY_FLAGS: [&str; 2] = [LIMIT, JSON];

/// A word of `status`: one of its flags, an agent UUID (`T3-...`), or the id of an own job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusWord {
    Flag(&'static str),
    Id,
    Agent,
}

/// Words `status` never takes together: `--live` shows text (optionally filtered to one agent), not
/// a single job or JSON, and a single job id does not combine with an agent filter.
const STATUS_EXCLUSIVE: [(StatusWord, StatusWord); 3] = [
    (StatusWord::Flag(LIVE), StatusWord::Id),
    (StatusWord::Flag(LIVE), StatusWord::Flag(JSON)),
    (StatusWord::Id, StatusWord::Agent),
];

impl StatusWord {
    pub fn of(word: &str) -> StatusWord {
        if let Some(flag) = STATUS_FLAGS.iter().find(|flag| **flag == word) {
            return StatusWord::Flag(flag);
        }
        if word.starts_with(crate::agent_detect::T3_PREFIX) {
            return StatusWord::Agent;
        }
        StatusWord::Id
    }

    pub fn excludes(self, other: StatusWord) -> bool {
        STATUS_EXCLUSIVE.contains(&(self, other)) || STATUS_EXCLUSIVE.contains(&(other, self))
    }

    /// Whether `self` may follow `given`: each word once (an id included: `status` takes one) and no
    /// exclusive pair.
    pub fn joins(self, given: &[StatusWord]) -> bool {
        given.iter().all(|g| *g != self && !self.excludes(*g))
    }
}

/// The first two of `words` that `status` never takes together.
pub fn status_exclusive(words: &[String]) -> Option<(&str, &str)> {
    words.iter().enumerate().find_map(|(at, first)| {
        words[at + 1..]
            .iter()
            .find(|second| StatusWord::of(first).excludes(StatusWord::of(second)))
            .map(|second| (first.as_str(), second.as_str()))
    })
}

pub const SERVE_ON: &str = "on";
pub const SERVE_OFF: &str = "off";
pub const SERVE_STATUS: &str = "status";
pub const SERVE_ACTIONS: &[&str] = &[SERVE_ON, SERVE_OFF, SERVE_STATUS];

pub const SHELLS: &[&str] = &["bash"];

/// Offered for `set-profile` when the daemon cannot be asked.
pub const FALLBACK_PROFILES: &[&str] = &["mtp", "dflash2"];

pub const BASH: &str = r#"_gpu_run() {
    local IFS=$'\n'
    COMPREPLY=($(gpu-run __complete "$COMP_CWORD" "${COMP_WORDS[@]}" 2>/dev/null))
}
complete -o default -F _gpu_run gpu-run
"#;

const LIVE_TIMEOUT: Duration = Duration::from_millis(300);

/// `status` from the daemon, or nothing within the timeout.
pub fn live_status(socket: &Path) -> Option<Status> {
    crate::client::get_status_within(socket, LIVE_TIMEOUT).ok()
}

/// Candidates for `words[cword]`; `words[0]` is the program. `live` is
/// asked at most once, with the socket the command line would use.
pub fn complete(
    words: &[String],
    cword: usize,
    env_socket: Option<PathBuf>,
    live: &dyn Fn(&Path) -> Option<Status>,
) -> Vec<String> {
    let cur = words.get(cword).map(String::as_str).unwrap_or("");
    let mut i = 1;
    let mut socket = env_socket;
    if words.get(1).map(String::as_str) == Some(SOCKET) {
        if cword == 2 {
            return Vec::new();
        }
        socket = words.get(2).map(PathBuf::from);
        i = 3;
    }
    let matching = |all: Vec<String>| -> Vec<String> {
        all.into_iter().filter(|c| c.starts_with(cur)).collect()
    };
    let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    if cword == i {
        let mut all = strs(SUBCOMMANDS);
        if i == 1 {
            all.push(SOCKET.into());
        }
        return matching(all);
    }
    if cword < i {
        return Vec::new();
    }
    let sub = words[i].as_str();
    let before = &words[i + 1..cword];
    let prev = words.get(cword - 1).map(String::as_str).unwrap_or("");
    let status = || socket.as_deref().and_then(live);
    let own_ids = |active_only: bool| -> Vec<String> {
        status()
            .map(|s| {
                s.jobs
                    .iter()
                    .filter(|j| !active_only || !j.state.is_terminal())
                    .map(|j| j.id.to_string())
                    .collect()
            })
            .unwrap_or_default()
    };
    let all = match sub {
        SUBMIT | PLACE | DEFER => {
            if before.iter().any(|w| w == END) {
                return Vec::new();
            }
            match prev {
                CATEGORY => Category::ALL
                    .iter()
                    .map(|c| c.as_str().to_string())
                    .collect(),
                VRAM | TURN | PRIORITY | TIMEOUT | EXPECTED | SHARE | KILL_GRACE | IDLE_DWELL | NAME
                | LABEL | MAX_RUNTIME | SHUTDOWN_GRACE | PREPARE_LEAD | HOST_MEMORY | CANCEL_FILE
                | CONTINUE_JOB | AGENT | KERNEL_NAME | MEASUREMENT_CELL | EXPERIMENT_NAME
                | ITERATION_NAME | MODEL_NAME | PURPOSE | GIT_VERSION | GIT_BRANCH | CLUSTER
                | MEAN_POWER_ALERT | MEAN_USAGE_ALERT | RUNNER | GPU_CLASS | ARCH | COMPUTE_CAP
                | MIN_COMPUTE_CAP | EXACT_COMPUTE_CAP | MIN_VRAM | MIN_SM_COUNT | MAX_SM_COUNT
                | MIN_PCIE_BW | MIN_PCI_GEN | MIN_GPU_LANES | MIN_HOST_RAM
                | GPU_NAME_CONTAINS | GPU_ID | NOTIFY_MESSAGE | NOTIFY_THREAD
                | CHECKPOINT | WORK_ID => Vec::new(),
                _ => {
                    let has_mode = before.iter().any(|w| MODES.contains(&w.as_str()));
                    let mut flags: Vec<String> = SUBMIT_FLAGS
                        .iter()
                        .filter(|f| !(has_mode && MODES.contains(f)))
                        .filter(|f| **f == END || !before.iter().any(|w| w == *f))
                        .map(|f| f.to_string())
                        .collect();
                    if sub == DEFER {
                        for extra in [CHECKPOINT, NOTIFY_THREAD, SELF_LEASED] {
                            if !before.iter().any(|w| w == extra) {
                                flags.push(extra.to_string());
                            }
                        }
                    }
                    flags
                }
            }
        }
        NOTIFY => {
            if matches!(prev, CLUSTER | NOTIFY_THREAD | NOTIFY_MESSAGE) {
                Vec::new()
            } else {
                let mut v = own_ids(false);
                for f in [CLUSTER, NOTIFY_THREAD, NOTIFY_MESSAGE, FAIL_FAST] {
                    if !before.iter().any(|w| w == f) {
                        v.push(f.to_string());
                    }
                }
                v
            }
        }
        IDLE_NOTIFY => {
            if before.is_empty() {
                strs(IDLE_NOTIFY_ACTIONS)
            } else {
                let action = before[0].as_str();
                if matches!(
                    prev,
                    NOTIFY_THREAD
                        | PROVIDER
                        | GPU_CLASS
                        | MIN_VRAM
                        | MIN_IDLE
                        | COOLDOWN
                        | MESSAGE
                        | NOTIFY_MESSAGE
                ) {
                    Vec::new()
                } else {
                    match action {
                        IDLE_NOTIFY_ADD => [
                            NOTIFY_THREAD,
                            PROVIDER,
                            GPU_CLASS,
                            MIN_VRAM,
                            MIN_IDLE,
                            COOLDOWN,
                            MESSAGE,
                            JSON,
                        ]
                        .into_iter()
                        .filter(|f| {
                            matches!(*f, PROVIDER | GPU_CLASS) || !before.iter().any(|w| w == f)
                        })
                        .map(str::to_string)
                        .collect(),
                        IDLE_NOTIFY_LIST => [NOTIFY_THREAD, JSON]
                            .into_iter()
                            .filter(|f| !before.iter().any(|w| w == f))
                            .map(str::to_string)
                            .collect(),
                        IDLE_NOTIFY_REMOVE => [NOTIFY_THREAD, ALL]
                            .into_iter()
                            .filter(|f| !before.iter().any(|w| w == f))
                            .map(str::to_string)
                            .collect(),
                        _ => Vec::new(),
                    }
                }
            }
        }
        PENDING => {
            if before.is_empty() {
                vec![JSON.into(), CANCEL.into()]
            } else if before.first().map(String::as_str) == Some(CANCEL) {
                status()
                    .map(|s| s.pending_work.into_iter().map(|w| w.work_id).collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        }
        RESUME => {
            let mut v = status()
                .map(|s| s.pending_work.into_iter().map(|w| w.work_id).collect::<Vec<_>>())
                .unwrap_or_default();
            for f in [ALL, WATCH, DRY_RUN] {
                if !before.iter().any(|w| w == f) {
                    v.push(f.to_string());
                }
            }
            v
        }
        PREPARE_RESTART => {
            if matches!(prev, GRACE | REASON | CHECKPOINT_DIR | NOTIFY_THREAD) {
                Vec::new()
            } else {
                [GRACE, REASON, CHECKPOINT_DIR, NOTIFY_T3, NOTIFY_THREAD, WAIT_FLAG, JSON]
                    .into_iter()
                    .filter(|f| !before.iter().any(|w| w == f))
                    .map(str::to_string)
                    .collect()
            }
        }
        STATUS => {
            let given: Vec<StatusWord> = before.iter().map(|w| StatusWord::of(w)).collect();
            let mut v = match StatusWord::Id.joins(&given) {
                true => own_ids(false),
                false => Vec::new(),
            };
            v.extend(
                STATUS_FLAGS
                    .iter()
                    .filter(|flag| StatusWord::Flag(flag).joins(&given))
                    .map(|flag| flag.to_string()),
            );
            v
        }
        GPUS | DISKS if before.is_empty() => vec![JSON.into(), RECORD_HISTORICAL.into()],
        GPUS | DISKS if before.first().map(String::as_str) == Some(RECORD_HISTORICAL) => {
            if matches!(prev, JSON_FILE | JSON) {
                Vec::new()
            } else {
                let has_source = before.iter().any(|w| w == JSON_FILE || w == JSON);
                let mut v = Vec::new();
                if !has_source {
                    v.push(JSON_FILE.into());
                    v.push(JSON.into());
                }
                if !before.iter().any(|w| w == OVERWRITE) {
                    v.push(OVERWRITE.into());
                }
                v
            }
        }
        CHANGE_PRIORITY if before.is_empty() => status()
            .map(|s| s.jobs.iter()
                .filter(|j| j.state == crate::protocol::JobState::Queued)
                .map(|j| j.id.to_string()).collect())
            .unwrap_or_default(),
        WAIT | CANCEL if before.is_empty() => own_ids(sub == CANCEL),
        HISTORY if prev == LIMIT => Vec::new(),
        HISTORY => HISTORY_FLAGS
            .iter()
            .filter(|flag| !before.iter().any(|w| w == *flag))
            .map(|flag| flag.to_string())
            .collect(),
        LOGS => {
            let mut v = if before.iter().any(|w| w != FOLLOW) {
                Vec::new()
            } else {
                own_ids(false)
            };
            if !before.iter().any(|w| w == FOLLOW) {
                v.push(FOLLOW.into());
            }
            v
        }
        KILL if before.is_empty() => status()
            .map(|s| s.other_jobs.iter().map(|j| j.handle.clone()).collect())
            .unwrap_or_default(),
        SET_PROFILE if before.is_empty() => {
            let mut v: Vec<String> = status()
                .map(|s| s.profiles)
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| strs(FALLBACK_PROFILES));
            v.push(APPLY_NOW.into());
            v
        }
        SET_PROFILE | SET_HOST_CACHE if !before.iter().any(|w| w == APPLY_NOW) => {
            vec![APPLY_NOW.into()]
        }
        SERVE if before.is_empty() => strs(SERVE_ACTIONS),
        EMERGENCY_NINFER => {
            if prev == REASON {
                Vec::new()
            } else {
                [REASON, WAIT_FLAG]
                    .into_iter()
                    .filter(|f| !before.iter().any(|w| w == f))
                    .map(str::to_string)
                    .collect()
            }
        }
        RENTAL => {
            if before.is_empty() {
                strs(RENTAL_ACTIONS)
            } else {
                let action = before[0].as_str();
                if matches!(prev, GRACE | REASON | SECS | UNTIL) {
                    Vec::new()
                } else {
                    let mut flags: Vec<String> = match action {
                        RENTAL_STOP => [FORCE, GRACE, REASON]
                            .into_iter()
                            .filter(|f| !before.iter().any(|w| w == f))
                            .map(str::to_string)
                            .collect(),
                        RENTAL_EXTEND_DEADLINE => [SECS, UNTIL, REASON]
                            .into_iter()
                            .filter(|f| !before.iter().any(|w| w == f))
                            .map(str::to_string)
                            .collect(),
                        RENTAL_EXTEND_IDLE => [SECS, REASON]
                            .into_iter()
                            .filter(|f| !before.iter().any(|w| w == f))
                            .map(str::to_string)
                            .collect(),
                        _ => Vec::new(),
                    };
                    let has_target = before[1..]
                        .iter()
                        .enumerate()
                        .any(|(idx, w)| {
                            !w.starts_with("--")
                                && (idx == 0
                                    || !matches!(
                                        before[idx].as_str(),
                                        GRACE | REASON | SECS | UNTIL
                                    ))
                        });
                    if !has_target {
                        let mut targets: Vec<String> = status()
                            .map(|s| {
                                let mut seen = std::collections::BTreeSet::new();
                                for g in s.external_gpus {
                                    if let Some(alias) = g.machine_alias {
                                        seen.insert(alias);
                                    } else {
                                        seen.insert(g.gpu_id);
                                    }
                                }
                                seen.into_iter().collect()
                            })
                            .unwrap_or_default();
                        targets.extend(flags);
                        flags = targets;
                    }
                    flags
                }
            }
        }
        COMPLETIONS if before.is_empty() => strs(SHELLS),
        _ => Vec::new(),
    };
    matching(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{own, status};
    use crate::protocol::{JobState, Mode, OtherJob};
    use std::cell::Cell;

    fn w(line: &str) -> Vec<String> {
        let mut v: Vec<String> = line.split(' ').map(str::to_string).collect();
        if line.ends_with(' ') {
            v.pop();
            v.push(String::new());
        }
        v
    }

    fn at_end(line: &str, live: &dyn Fn(&Path) -> Option<Status>) -> Vec<String> {
        let words = w(line);
        complete(&words, words.len() - 1, Some("/sock".into()), live)
    }

    fn down(_: &Path) -> Option<Status> {
        None
    }

    fn up(_: &Path) -> Option<Status> {
        Some(status(
            vec![own(3, JobState::Queued), own(4, JobState::Done)],
            vec![OtherJob {
                handle: "n7".into(),
                state: JobState::Running,
                position: None,
                mode: Mode::Shared,
                vram: 1,
                cooperative: false,
                priority: 0,
                max_priority: None,
            }],
        ))
    }

    #[test]
    fn subcommands_and_socket() {
        assert_eq!(
            at_end("gpu-run se", &down),
            ["set-host-cache", "set-profile", "serve"]
        );
        assert!(at_end("gpu-run ", &down).contains(&"--socket".to_string()));
        assert_eq!(
            at_end("gpu-run --socket /x sw", &down),
            ["switch-gpu", "switch-ninfer"]
        );
        assert!(at_end("gpu-run --socket ", &down).is_empty());
    }

    #[test]
    fn submit_flags() {
        assert_eq!(
            at_end("gpu-run submit --e", &down),
            [
                "--exclusive",
                "--expected-secs",
                "--experiment-name",
                "--external-only",
                "--exact-compute-cap",
            ]
        );
        let after_mode = at_end("gpu-run submit --shared ", &down);
        assert!(
            !after_mode.contains(&"--exclusive".into()) && !after_mode.contains(&"--shared".into())
        );
        assert!(after_mode.contains(&"--vram".into()));
        assert_eq!(
            at_end("gpu-run submit --exclusive --category t", &down),
            ["train", "test"]
        );
        assert!(at_end("gpu-run submit --shared --vram ", &down).is_empty());
        assert!(
            at_end("gpu-run submit --exclusive -- ", &down).is_empty(),
            "after -- bash's default"
        );
        assert!(at_end("gpu-run submit --exclusive -- python --", &down).is_empty());
    }

    #[test]
    fn static_values() {
        assert_eq!(at_end("gpu-run serve ", &down), ["on", "off", "status"]);
        assert_eq!(
            at_end("gpu-run set-profile ", &down),
            ["mtp", "dflash2", "--apply-now"]
        );
        assert_eq!(
            at_end("gpu-run set-host-cache 4096 ", &down),
            ["--apply-now"]
        );
        assert_eq!(at_end("gpu-run completions ", &down), ["bash"]);
    }

    #[test]
    fn daemon_down_offers_no_live_values() {
        assert!(at_end("gpu-run cancel ", &down).is_empty());
        assert!(at_end("gpu-run kill ", &down).is_empty());
        assert_eq!(
            at_end("gpu-run status ", &down),
            ["--json", "--command", "--live"]
        );
        assert_eq!(at_end("gpu-run logs ", &down), ["-f"]);
    }

    #[test]
    fn live_values_and_one_query() {
        assert_eq!(
            at_end("gpu-run cancel ", &up),
            ["3"],
            "only active jobs can be cancelled"
        );
        assert_eq!(at_end("gpu-run wait ", &up), ["3", "4"]);
        assert_eq!(
            at_end("gpu-run status ", &up),
            ["3", "4", "--json", "--command", "--live"]
        );
        assert_eq!(at_end("gpu-run status --live ", &up), ["--command"]);
        assert_eq!(at_end("gpu-run status 3 ", &up), ["--json", "--command"]);
        assert_eq!(
            at_end("gpu-run status --json ", &up),
            ["3", "4", "--command"]
        );
        assert_eq!(at_end("gpu-run kill ", &up), ["n7"]);
        assert_eq!(
            at_end("gpu-run set-profile ", &up),
            ["alpha", "beta", "--apply-now"]
        );
        let asked = Cell::new(None::<PathBuf>);
        let spy = |p: &Path| {
            asked.set(Some(p.to_path_buf()));
            None
        };
        let words = w("gpu-run --socket /given cancel ");
        complete(&words, words.len() - 1, Some("/env".into()), &spy);
        assert_eq!(
            asked.take(),
            Some(PathBuf::from("/given")),
            "--socket wins over the env"
        );
    }

    #[test]
    fn the_live_view_takes_no_id_and_no_json() {
        let words = |line: &str| line.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(status_exclusive(&words("7 --live")), Some(("7", "--live")));
        assert_eq!(
            status_exclusive(&words("--command --live --json")),
            Some(("--live", "--json"))
        );
        assert_eq!(status_exclusive(&words("--live --command")), None);
        assert_eq!(status_exclusive(&words("7 --json --command")), None);
        // Agent filter (T3-...) is allowed with --live, --json, and --command, but not with a numeric job ID.
        assert_eq!(status_exclusive(&words("T3-abc --live")), None);
        assert_eq!(status_exclusive(&words("T3-abc --json")), None);
        assert_eq!(status_exclusive(&words("7 T3-abc")), Some(("7", "T3-abc")));
    }

    #[test]
    fn unreachable_socket_is_quiet_and_quick() {
        let t = std::time::Instant::now();
        assert!(live_status(Path::new("/nonexistent/gpu-switch.sock")).is_none());
        assert!(t.elapsed() < Duration::from_millis(400));
    }

    #[test]
    fn idle_notify_completions() {
        assert_eq!(at_end("gpu-run idl", &down), ["idle-notify"]);
        assert_eq!(
            at_end("gpu-run idle-notify ", &down),
            ["add", "list", "remove"]
        );
        assert_eq!(
            at_end("gpu-run idle-notify add --m", &down),
            ["--min-vram", "--min-idle", "--message"]
        );
        assert!(at_end("gpu-run idle-notify add --provider ", &down).is_empty());
        assert!(at_end("gpu-run idle-notify add --message ", &down).is_empty());
        assert!(at_end("gpu-run idle-notify add --notify-message ", &down).is_empty());
        assert_eq!(
            at_end("gpu-run idle-notify add --notify-message hello --j", &down),
            ["--json"]
        );
        assert_eq!(
            at_end("gpu-run idle-notify list ", &down),
            ["--thread", "--json"]
        );
        assert_eq!(
            at_end("gpu-run idle-notify remove ", &down),
            ["--thread", "--all"]
        );
    }
}
