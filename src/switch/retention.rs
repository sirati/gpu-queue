//! Irreversible, bounded VRAM-only retention. Admission uses effective shared
//! mode with zero reservation; measured card usage remains accounted normally.
use super::daemon::Daemon;
use super::state::{deadline_after, monotonic_ns, Side, State};
use crate::protocol::{now_unix, JobState, Mode, Reply, Resume, Rule};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Retention {
    pub seconds: f64,
    pub deadline: f64,
    pub deadline_ns: u64,
}

/// Long enough for the teardown of GPU objects after the last GPU operation.
pub const MAX_SECONDS: f64 = 300.0;

impl Retention {
    pub fn new(seconds: f64, now_ns: u64, now: f64) -> Result<Self, String> {
        if !(seconds <= MAX_SECONDS) {
            return Err(format!("VRAM retention lasts at most {MAX_SECONDS} s"));
        }
        let deadline_ns = deadline_after(now_ns, seconds, "VRAM retention")?;
        Ok(Self {
            seconds,
            deadline: now + seconds,
            deadline_ns,
        })
    }
}

pub fn request(
    d: &Daemon,
    s: &mut State,
    side: Side,
    peer_pid: u32,
    resume: &Resume,
    seconds: f64,
) -> Reply {
    match begin(d, s, side, peer_pid, resume, seconds) {
        Ok(deadline) => Reply::message(deadline.to_string()),
        Err(error) => Reply::error(error),
    }
}

fn begin(
    d: &Daemon,
    s: &mut State,
    side: Side,
    peer_pid: u32,
    resume: &Resume,
    seconds: f64,
) -> Result<f64, String> {
    let job = s.owned_lease(side, peer_pid, resume, "VRAM retention")?;
    // Retransmission can acknowledge the same phase, never renew its deadline.
    if let Some(retention) = &job.retention {
        return match retention.seconds == seconds {
            true => Ok(retention.deadline),
            false => Err("VRAM retention is irreversible and cannot be renewed".into()),
        };
    }
    if job.gate_waiting() {
        return Err("finish the pending GPU startup gate before teardown".into());
    }
    let is_external = job.is_external();
    let retention = Retention::new(seconds, monotonic_ns(), now_unix())?;
    let deadline = retention.deadline;
    super::contract::work_ends(d, job);
    super::nice::restore_job(job);
    job.retention = Some(retention);
    // Admission must see memory allocated before this transition.
    if !is_external {
        s.left_gpu_at = Some(std::time::Instant::now());
    }
    Ok(deadline)
}

/// Monotonically shrink a running shared lease's reserved VRAM down to observed/reported peak + headroom.
/// Exclusive or already-retained leases return `0` as a clean no-op.
pub fn settle(
    d: &Daemon,
    s: &mut State,
    side: Side,
    peer_pid: u32,
    resume: &Resume,
    peak_bytes: Option<u64>,
    headroom_bytes: u64,
) -> Reply {
    match settle_inner(d, s, side, peer_pid, resume, peak_bytes, headroom_bytes) {
        Ok(vram) => Reply::message(vram.to_string()),
        Err(error) => Reply::error(error),
    }
}

fn settle_inner(
    d: &Daemon,
    s: &mut State,
    side: Side,
    peer_pid: u32,
    resume: &Resume,
    peak_bytes: Option<u64>,
    headroom_bytes: u64,
) -> Result<u64, String> {
    let (pid_host, mode, retention, current_reserved, telemetry_peak, is_external) = {
        let job = s.owned_lease(side, peer_pid, resume, "VRAM settle")?;
        (
            job.pid_host,
            job.spec.mode,
            job.retention.is_some(),
            job.reserved_vram(),
            job.telemetry.vram_peak_bytes().unwrap_or(0),
            job.is_external(),
        )
    };
    if retention || mode != Mode::Shared {
        return Ok(0);
    }
    let mut current_nvml = 0u64;
    if !is_external {
        let tree = s.tree(pid_host);
        if let Some(card) = s.view.card.sample() {
            for (pid, mem) in &card.compute {
                if tree.contains(pid) {
                    match mem {
                        Some(m) => current_nvml = current_nvml.saturating_add(*m),
                        None => {
                            // Unverifiable NVML memory on a tree PID: fail closed and keep current reservation.
                            return Ok(current_reserved);
                        }
                    }
                }
            }
        }
    }
    let observed = current_nvml.max(telemetry_peak).max(peak_bytes.unwrap_or(0));
    if observed == 0 {
        // Neither NVML nor the caller reported any VRAM usage yet: fail closed rather than collapsing to headroom alone.
        return Ok(current_reserved);
    }
    let target = observed.saturating_add(headroom_bytes);
    let new_vram = target.min(current_reserved);
    if new_vram < current_reserved {
        if let Some(job) = s.job_mut(side, resume.id) {
            job.settled_vram = Some(new_vram);
        }
        if !is_external {
            // Require a fresh post-settle NVML sample before admitting waiting shared jobs into freed room
            // so room_for sees any memory allocated right before settle_vram was called.
            s.left_gpu_at = Some(std::time::Instant::now());
            d.want_sample();
        }
    }
    Ok(new_vram)
}

pub fn reconcile(d: &Daemon, s: &mut State) {
    let now = monotonic_ns();
    for job in s.sides.values_mut().flat_map(|side| side.jobs.values_mut()) {
        if job.state == JobState::Running
            && job.kill.is_none()
            && job.retention.as_ref().is_some_and(|r| now >= r.deadline_ns)
        {
            super::contract::violated(d, job, Rule::VramRetentionExpired);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_has_a_fixed_monotonic_deadline() {
        let phase = Retention::new(1.25, 100, 200.0).unwrap();
        assert_eq!(phase.deadline_ns, 1_250_000_100);
        assert_eq!(phase.deadline, 201.25);
        let restored: Retention =
            serde_json::from_str(&serde_json::to_string(&phase).unwrap()).unwrap();
        assert_eq!(restored.deadline_ns, phase.deadline_ns);
    }

    #[test]
    fn rejects_unbounded_nonpositive_or_overflowing_durations() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e300, 1e-20, MAX_SECONDS + 1.0] {
            assert!(Retention::new(value, 100, 200.0).is_err());
        }
        assert!(Retention::new(MAX_SECONDS, 100, 200.0).is_ok());
        assert!(Retention::new(1.0, u64::MAX, 200.0).is_err());
    }
}
