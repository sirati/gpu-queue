//! Lease runtime limits use the same grant clock and shutdown path as policing.
use super::daemon::Daemon;
use super::state::State;
use crate::protocol::{ExternalJobSignal, JobState, Sig};

fn expired(limit: Option<u64>, held: f64) -> bool {
    limit.is_some_and(|seconds| held >= seconds as f64)
}

pub fn reconcile(d: &Daemon, s: &mut State) {
    let at = super::state::monotonic_ns();
    let mut external_signals: Vec<(String, String, String)> = Vec::new();
    for side in s.sides.values_mut() {
        for job in side.jobs.values_mut() {
            if job.lease
                && job.state == JobState::Running
                && job.end_reason.is_none()
                && expired(
                    job.spec.max_runtime_secs,
                    job.timing
                        .as_ref()
                        .map(|timing| timing.current_run_gpu_seconds(at))
                        .unwrap_or(0.0),
                )
            {
                let reason = format!(
                    "GPU runtime limit exceeded: {} seconds",
                    job.spec.max_runtime_secs.unwrap_or(0)
                );
                job.end_reason = Some((JobState::Failed, reason.clone()));
                if let Some(gpu_id) = job.assigned_gpu.clone() {
                    external_signals.push((gpu_id, job.handle.clone(), reason));
                }
                super::enforcement::signal(d, job, Sig::Int);
                d.keep();
            }
        }
    }
    for (gpu_id, handle, reason) in external_signals {
        super::external::notify_job_signal(s, &gpu_id, &handle, ExternalJobSignal::Kill, &reason);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_admitted_time_exhausts_an_explicit_limit() {
        assert!(!expired(None, 1000.0));
        assert!(!expired(Some(10), 0.0));
        assert!(!expired(Some(10), 9.99));
        assert!(expired(Some(10), 10.0));
    }

    #[test]
    fn cooperative_turn_two_uses_per_turn_gpu_seconds_not_cumulative() {
        const S: u64 = 1_000_000_000;
        let mut timing = crate::switch::timing::Timing::default();
        // Turn 1 runs 602 s then yields.
        timing.begin(100 * S);
        timing.stop(702 * S);
        // Turn 2 runs 58 s: cumulative is 660 s, per-turn is 58 s -> NOT expired for 660 s limit.
        timing.begin(1000 * S);
        assert!((timing.snapshot(1058 * S).gpu_seconds - 660.0).abs() < 1e-6);
        assert!(!expired(Some(660), timing.current_run_gpu_seconds(1058 * S)));
        // Turn 2 reaches 660 s on its own -> expired.
        assert!(expired(Some(660), timing.current_run_gpu_seconds(1660 * S)));
    }
}
