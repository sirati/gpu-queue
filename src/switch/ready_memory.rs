//! Preparation lookahead only. Forked workers can map the same fixture.
//! Sample proportional memory off the card poller, one tree at a time.
use super::daemon::Daemon;
use super::state::{Job, State};
use crate::{procs, protocol::JobState};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

const REFRESH: Duration = Duration::from_secs(5);
const MAX_AGE: Duration = Duration::from_secs(10);

type Tree = HashMap<u32, u64>;

pub(super) struct Reading {
    at: Instant,
    births: Tree,
    baseline: HashMap<u32, u64>,
    footprint: u64,
    // The first fast process walk after measurement validates the baseline.
    charge: Option<u64>,
}

impl Reading {
    // Count positive growth in each member immediately. A shrinking process
    // cannot offset growth in another until the next complete measurement.
    pub fn refresh(
        &mut self,
        owned: &HashSet<u32>,
        births: &Tree,
        rss: &HashMap<u32, u64>,
    ) -> bool {
        if self.at.elapsed() > MAX_AGE || owned.len() != self.births.len() {
            return false;
        }
        let mut charge = self.footprint;
        let mut largest = 0;
        for &pid in owned {
            let Some(&size) = rss.get(&pid) else {
                return false;
            };
            let Some(&base) = self.baseline.get(&pid) else {
                return false;
            };
            if births.get(&pid) != self.births.get(&pid) {
                return false;
            }
            largest = largest.max(size);
            charge = charge.saturating_add(size.saturating_sub(base));
        }
        // External sharers must never reduce the estimate below one full copy.
        self.charge = Some(charge.max(largest));
        true
    }
}

impl Job {
    pub(super) fn ready_charge(&self, now: Instant) -> Option<u64> {
        let rss = self.host_memory_used_bytes?;
        let Some(reading) = &self.ready_memory else {
            return Some(rss);
        };
        if now.saturating_duration_since(reading.at) > MAX_AGE {
            return Some(rss);
        }
        Some(reading.charge.unwrap_or(rss).min(rss))
    }
}

fn tree(s: &State, job: &Job) -> Option<Tree> {
    if job.state != JobState::Queued
        || !job.admissible()
        || !job.counted()
        || job.spec.idle_only
        || !super::poller::job_measures_host(job)
    {
        return None;
    }
    let root = job.pid_host?;
    if *s.view.births.get(&root)? != job.process_started? {
        return None;
    }
    let owned = procs::job_tree(root, &s.view.parents);
    if owned.len() < 2 {
        return None;
    }
    owned
        .into_iter()
        .map(|pid| Some((pid, *s.view.births.get(&pid)?)))
        .collect()
}

fn measure(births: Tree) -> Option<Reading> {
    sample(
        births,
        |pid, birth| {
            if procs::living(pid)? != birth {
                return None;
            }
            std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).ok()
        },
        |pid, birth| procs::living(pid) == Some(birth),
    )
}

fn sample(
    births: Tree,
    read: impl Fn(u32, u64) -> Option<String>,
    valid: impl Fn(u32, u64) -> bool,
) -> Option<Reading> {
    let at = Instant::now();
    let mut baseline = HashMap::new();
    let mut footprint = 0u64;
    for (&pid, &birth) in &births {
        let text = read(pid, birth)?;
        let bytes = |key| -> Option<u64> {
            text.lines()
                .find_map(|line| line.strip_prefix(key))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        };
        let resident = bytes("Rss:")?;
        let anonymous = bytes("Anonymous:")?;
        let share = bytes("Pss_Anon:")?;
        if resident == 0 || anonymous > resident || share > anonymous {
            return None;
        }
        baseline.insert(pid, resident);
        // Only discount anonymous sharing. Charge file and shmem RSS in full.
        footprint = footprint.checked_add(resident - anonymous + share)?;
    }
    for (&pid, &birth) in &births {
        if !valid(pid, birth) {
            return None;
        }
    }
    Some(Reading {
        at,
        births,
        baseline,
        footprint,
        charge: None,
    })
}

pub(super) async fn run(d: Arc<Daemon>) {
    while d.lifecycle.life() == super::lifecycle::Life::Serving {
        let candidates = d.with(|s| {
            s.jobs()
                .filter_map(|j| {
                    if j.ready_memory
                        .as_ref()
                        .is_some_and(|r| r.at.elapsed() < REFRESH)
                    {
                        return None;
                    }
                    Some((j.side, j.id, j.entered_ns, tree(s, j)?))
                })
                .collect::<Vec<_>>()
        });
        for (side, id, turn, members) in candidates {
            if d.lifecycle.life() != super::lifecycle::Life::Serving {
                return;
            }
            let sample = tokio::task::spawn_blocking(move || measure(members))
                .await
                .ok()
                .flatten();
            d.with(|s| {
                let Some(job) = s.job(side, id) else { return };
                if job.entered_ns != turn {
                    return;
                }
                let current = tree(s, job);
                let job = s.job_mut(side, id).unwrap();
                job.ready_memory = sample.filter(|r| current.as_ref() == Some(&r.births));
            });
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::switch::control::tests::{daemon, enter, spec};
    use crate::switch::state::Side;

    fn rollup(_: u32, _: u64) -> Option<String> {
        Some("Rss: 10485760 kB\nAnonymous: 9437184 kB\nPss_Anon: 4718592 kB\n".into())
    }

    #[test]
    fn incomplete_changed_and_stale_trees_never_get_a_discount() {
        let births = Tree::from([(1, 21), (2, 22)]);
        let owned = HashSet::from([1, 2]);
        let valid = |_: u32, _: u64| true;
        assert!(sample(
            births.clone(),
            |p, b| if p == 2 { None } else { rollup(p, b) },
            valid
        )
        .is_none());
        assert!(sample(births.clone(), rollup, |p, _| p != 1).is_none());
        let mut r = sample(births.clone(), rollup, valid).unwrap();
        let rss = HashMap::from([(1, 10 << 30), (2, 12 << 30)]);
        assert!(!r.refresh(&owned, &Tree::from([(1, 21), (2, 23)]), &rss));
        assert!(!r.refresh(&HashSet::from([1]), &births, &rss));
        assert!(!r.refresh(&owned, &births, &HashMap::from([(1, 10 << 30)])));
        assert!(r.refresh(&owned, &births, &rss));
        assert_eq!(r.charge, Some(13 << 30)); // 9 anonymous + 2 file + 2 growth
        r.at -= MAX_AGE;
        assert!(!r.refresh(&owned, &births, &rss));
    }

    #[test]
    fn fork_shared_ready_fixture_allows_next_preparation_only_with_free_ram() {
        let (d, _dir) = daemon(serde_json::json!({
            "preparation_max_host_bytes": 24u64 << 30,
            "preparation_host_reserve_bytes": 16u64 << 30
        }));
        let side = Side::Host(1000);
        let (first, _one) = enter(&d, side, spec(None), false, None);
        let mut next = spec(None);
        next.host_memory_bytes = Some(8 << 30);
        next.prepare_lead_secs = Some(120.0);
        let (second, _two) = enter(&d, side, next, true, None);
        let told = |s: &State| s.job(side, second).unwrap().place.as_ref().unwrap().told();
        let available = |gib: u64| {
            *d.hooks.meminfo_kib.lock().unwrap() = Some((91 << 20, gib << 20));
        };
        available(60);
        d.with(|s| {
            let births = Tree::from([(1, 21), (2, 22)]);
            let mut r = sample(births.clone(), rollup, |_, _| true).unwrap();
            let job = s.job_mut(side, first).unwrap();
            job.host_memory_used_bytes = Some(20 << 30);
            super::super::preparation::tell(&d, s, Instant::now());
            assert!(!told(s));
            assert!(r.refresh(
                &HashSet::from([1, 2]),
                &births,
                &HashMap::from([(1, 10 << 30), (2, 10 << 30)])
            ));
            s.job_mut(side, first).unwrap().ready_memory = Some(r);
            available(23);
            super::super::preparation::tell(&d, s, Instant::now());
            assert!(!told(s));
            available(60);
            super::super::preparation::tell(&d, s, Instant::now());
            assert!(told(s));
            assert_eq!(
                s.job(side, first).unwrap().host_memory_used_bytes,
                Some(20 << 30)
            );
        });
    }
}
