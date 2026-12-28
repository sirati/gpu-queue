use super::environment::Environment;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

fn yes() -> bool {
    true
}

/// How the compile service schedules and isolates a job in a submitted group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionClass {
    #[default]
    Compile,
    Host,
    RemoteWait,
}

impl ExecutionClass {
    pub fn is_compile(&self) -> bool {
        matches!(self, Self::Compile)
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compile => "compile",
            Self::Host => "host",
            Self::RemoteWait => "remote_wait",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "compile" => Ok(Self::Compile),
            "host" => Ok(Self::Host),
            "remote_wait" => Ok(Self::RemoteWait),
            other => Err(format!(
                "unknown execution_class {other:?}; expected compile, host, or remote_wait"
            )),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub job_id: String,
    pub argv: Vec<String>,
    pub cwd: String,
    #[serde(default)]
    pub env: Environment,
    /// Retained only so persisted declarations deserialize; no compilation ever
    /// ends because time elapsed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<f64>,
    #[serde(default)]
    pub memory_bytes: u64,
    /// The memory the submitter expects the job to use, at most its cell (`memory_bytes`). A job that declares it
    /// declares its cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_memory_bytes: Option<u64>,
    /// How long one run takes; required of every compile submission. Groups persisted
    /// before it was required restore without one and run uncontracted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_runtime_secs: Option<u64>,
    /// Using more is an error: the compilation ends without a retry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_memory_bytes: Option<u64>,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default = "yes")]
    pub inherit_environment: bool,
    #[serde(default, skip_serializing_if = "ExecutionClass::is_compile")]
    pub execution_class: ExecutionClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_file: Option<PathBuf>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub group_id: String,
    pub jobs: Vec<Job>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub max_running: usize,
    /// A directory the submitter owns: the group's terminal results are written to
    /// `<sink>/<group_id>.results.json` at completion, so they outlive the group's retention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_sink: Option<std::path::PathBuf>,
}

/// The capability a service names when its admission reads a job's expected memory: the protocol's one spelling.
pub const EXPECTED_MEMORY: &str = "expected_memory";
/// The capability a service names when it supports `host_memory_mux` and handoff claims.
pub const CLAIM_HANDOFF: &str = "claim_handoff";
/// The capability a service names when it schedules `ExecutionClass::Host` jobs and job `log_path`/`cancel_file`.
pub const HOST_TASKS: &str = "host_tasks";
/// The capability a service names when it schedules `ExecutionClass::RemoteWait` jobs with 0 local CPU slots.
pub const REMOTE_COMPILE_SLOTS: &str = "remote_compile_slots";
/// The capability a service names when it supports live in-place resizing of pending claims and compile jobs.
pub const LIVE_RESIZE: &str = "live_resize";
/// The capability a service names when it verifies admitted compile workers via `verify_worker`.
pub const VERIFY_WORKER: &str = "verify_worker";

/// What a host memory claim holds its bytes for. GPU-place claims are ordinary (`Class::of`); host-only claims count
/// as work that ends in what the service's own work can free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    /// Held for work next on the GPU.
    GpuPlace,
    /// Held only for host work, which ends.
    HostOnly,
}

/// The memory of a job's attempt: its cell's limit, and the part of it the job is expected to use, at most the limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub limit: u64,
    pub expected: u64,
}

impl Cell {
    /// A cell the job is expected to use whole.
    pub fn whole(limit: u64) -> Self {
        Self { limit, expected: limit }
    }
    /// The part of the cell the job is not expected to use.
    pub fn rest(&self) -> u64 {
        self.limit - self.expected
    }
    /// The cell at most `ceiling`, its expected part at most its limit.
    pub fn capped(self, ceiling: Option<u64>) -> Self {
        let limit = self.limit.min(ceiling.unwrap_or(u64::MAX));
        Self { limit, expected: self.expected.min(limit) }
    }
}

impl Job {
    /// The cell its declarations give before any growth: `memory_bytes`, or `average` when it declares none, expected
    /// at `expected_memory_bytes`, else whole.
    pub fn cell(&self, average: u64) -> Cell {
        let limit = if self.memory_bytes == 0 {
            average
        } else {
            self.memory_bytes
        };
        Cell { limit, expected: self.expected_memory_bytes.unwrap_or(limit).min(limit) }
    }

    /// Validates a single job declaration's fields (independent of group dependency graph).
    /// Note: `expected_runtime_secs: None` is permitted here for persisted legacy compile descriptors and for
    /// `ExecutionClass::Host` / `ExecutionClass::RemoteWait`; fresh compile submissions require `Some(s > 0)`.
    pub fn validate(&self) -> Result<(), String> {
        identifier(&self.job_id)?;
        if !std::path::Path::new(&self.cwd).is_absolute()
            || self.cwd.contains('\0')
            || self.argv.is_empty()
            || self.argv.iter().any(|s| s.contains('\0'))
            || self.argv[0].is_empty()
            || self
                .timeout_seconds
                .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
            || self.expected_runtime_secs == Some(0)
            || self
                .error_memory_bytes
                .is_some_and(|limit| limit < self.memory_bytes.max(1))
            || self
                .env
                .iter()
                .any(|(k, v)| k.is_empty() || k.contains(['=', '\0']) || v.contains('\0'))
        {
            return Err("invalid compiler command/environment".into());
        }
        if self
            .expected_memory_bytes
            .is_some_and(|expected| expected == 0 || self.memory_bytes == 0 || expected > self.memory_bytes)
        {
            return Err("a job that declares its expected memory declares its cell, and expects more than nothing and at most its cell".into());
        }
        if self
            .log_path
            .as_ref()
            .is_some_and(|path| !path.is_absolute() || path.as_os_str().as_bytes().contains(&0))
        {
            return Err("a job's log_path must be an absolute path".into());
        }
        if self
            .cancel_file
            .as_ref()
            .is_some_and(|path| !path.is_absolute() || path.as_os_str().as_bytes().contains(&0))
        {
            return Err("a job's cancel_file must be an absolute path".into());
        }
        Ok(())
    }
}

pub fn identifier(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 160
        || !id.as_bytes()[0].is_ascii_alphanumeric()
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
    {
        return Err("invalid queue identity".into());
    }
    Ok(())
}
impl Group {
    /// The capabilities a service must name to admit this group as declared.
    pub fn capabilities(&self) -> Vec<&'static str> {
        let mut required = Vec::new();
        if self.jobs.iter().any(|job| job.expected_memory_bytes.is_some()) {
            required.push(EXPECTED_MEMORY);
        }
        if self.jobs.iter().any(|job| {
            job.execution_class == ExecutionClass::Host
                || (job.execution_class.is_compile()
                    && (job.log_path.is_some() || job.cancel_file.is_some()))
        }) {
            required.push(HOST_TASKS);
        }
        if self
            .jobs
            .iter()
            .any(|job| job.execution_class == ExecutionClass::RemoteWait)
        {
            required.push(REMOTE_COMPILE_SLOTS);
        }
        required
    }
    pub fn validate(&self) -> Result<(), String> {
        identifier(&self.group_id)?;
        if self.result_sink.as_ref().is_some_and(|sink| !sink.is_absolute()) {
            return Err("a compile group's result sink must be an absolute directory".into());
        }
        let mut ids = BTreeSet::new();
        for job in &self.jobs {
            job.validate()?;
            if !ids.insert(job.job_id.as_str()) {
                return Err("duplicate job identity".into());
            }
        }
        for job in &self.jobs {
            let mut deps = BTreeSet::new();
            for dependency in &job.dependencies {
                if !ids.contains(dependency.as_str()) || !deps.insert(dependency) {
                    return Err("unknown or duplicate compile dependency".into());
                }
            }
        }
        let mut resolved = BTreeSet::new();
        loop {
            let before = resolved.len();
            for job in &self.jobs {
                if job
                    .dependencies
                    .iter()
                    .all(|id| resolved.contains(id.as_str()))
                {
                    resolved.insert(job.job_id.as_str());
                }
            }
            if resolved.len() == self.jobs.len() {
                return Ok(());
            }
            if resolved.len() == before {
                return Err("cyclic compile dependencies".into());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;

    fn job(memory_bytes: u64, expected_memory_bytes: Option<u64>) -> Group {
        Group {
            group_id: "g".into(),
            jobs: vec![Job {
                job_id: "j".into(),
                argv: vec!["true".into()],
                cwd: "/".into(),
                env: Environment::default(),
                timeout_seconds: None,
                memory_bytes,
                expected_memory_bytes,
                expected_runtime_secs: Some(60),
                error_memory_bytes: None,
                dependencies: Vec::new(),
                metadata: BTreeMap::new(),
                inherit_environment: true,
                execution_class: ExecutionClass::Compile,
                log_path: None,
                cancel_file: None,
            }],
            metadata: BTreeMap::new(),
            max_running: 0,
            result_sink: None,
        }
    }

    /// Q-J1.
    #[test]
    fn an_expected_figure_is_validated() {
        assert!(job(4 * GIB, Some(5 * GIB)).validate().is_err(), "(a) above its cell");
        assert!(job(4 * GIB, Some(0)).validate().is_err(), "(b) nothing");
        assert!(job(0, Some(GIB)).validate().is_err(), "(c) without a declared cell");
        assert_eq!(job(4 * GIB, Some(GIB)).validate(), Ok(()), "(d) below its cell");
        assert_eq!(job(4 * GIB, Some(4 * GIB)).validate(), Ok(()), "(d) its whole cell");
    }

    /// Q-J2: stored descriptors read and write back as they were.
    #[test]
    fn a_descriptor_without_the_field_round_trips() {
        let without = r#"{"group_id":"g","jobs":[{"argv":["true"],"cwd":"/","dependencies":[],"env":{},"expected_runtime_secs":60,"inherit_environment":true,"job_id":"j","memory_bytes":4294967296,"metadata":{}}],"max_running":0,"metadata":{}}"#;
        let group: Group = serde_json::from_str(without).unwrap();
        assert_eq!(group.jobs[0].expected_memory_bytes, None);
        assert_eq!(serde_json::to_value(&group).unwrap().to_string(), without, "written back byte-equal");
        let with = without.replace(r#""env":{},"#, r#""env":{},"expected_memory_bytes":1073741824,"#);
        let group: Group = serde_json::from_str(&with).unwrap();
        assert_eq!(group.jobs[0].expected_memory_bytes, Some(GIB));
        assert_eq!(serde_json::to_value(&group).unwrap().to_string(), with, "written back with it");
    }

    #[test]
    fn execution_class_and_paths_validate_and_require_capabilities() {
        assert_eq!(ExecutionClass::parse("compile"), Ok(ExecutionClass::Compile));
        assert_eq!(ExecutionClass::parse("host"), Ok(ExecutionClass::Host));
        assert_eq!(ExecutionClass::parse("remote_wait"), Ok(ExecutionClass::RemoteWait));
        assert!(ExecutionClass::parse("gpu").is_err());

        let mut g = job(0, None);
        g.jobs[0].execution_class = ExecutionClass::Host;
        g.jobs[0].expected_runtime_secs = None;
        g.jobs[0].log_path = Some(PathBuf::from("/tmp/host.log"));
        g.jobs[0].cancel_file = Some(PathBuf::from("/tmp/host.cancel"));
        assert_eq!(g.validate(), Ok(()));
        assert_eq!(g.capabilities(), vec![HOST_TASKS]);

        g.jobs[0].log_path = Some(PathBuf::from("relative.log"));
        assert!(g.validate().unwrap_err().contains("log_path"));
        g.jobs[0].log_path = None;
        g.jobs[0].cancel_file = Some(PathBuf::from("relative.cancel"));
        assert!(g.validate().unwrap_err().contains("cancel_file"));
        g.jobs[0].cancel_file = None;

        g.jobs[0].execution_class = ExecutionClass::RemoteWait;
        assert_eq!(g.validate(), Ok(()));
        assert_eq!(g.capabilities(), vec![REMOTE_COMPILE_SLOTS]);
    }
}
