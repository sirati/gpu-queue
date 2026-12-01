//! Host-memory protection: a process that holds much host memory registers for protection from the host running
//! out of it, and reserves nothing. While one lives, the service ends its own running compiles once the available
//! memory falls below the floor, the youngest first until what they hold covers the deficit, re-queues them, and
//! starts no compile for `HOLD_SECS` after it ended one.
use serde::{Deserialize, Serialize};

/// What the service frees beyond the floor when it ends compiles.
pub const MARGIN: u64 = 1 << 30;
/// How long no compile starts after one was ended for a protection, so a re-queued compile does not start into
/// the growth that ended it.
pub const HOLD_SECS: f64 = 60.0;

/// A registered protection: its owner by pid and birth, its label and party; it lives while its owner does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Protection {
    pub id: String,
    pub owner_pid: u32,
    pub owner_birth: u64,
    pub label: String,
    pub party: String,
    pub registered_at: f64,
}

impl Protection {
    pub fn alive(&self) -> bool {
        crate::procs::living(self.owner_pid) == Some(self.owner_birth)
    }

    pub fn status(&self) -> serde_json::Value {
        serde_json::json!({"protection_id": self.id, "owner_pid": self.owner_pid, "label": self.label,
            "party": self.party, "protected": true})
    }
}

/// The available memory under which running compiles give way: half the headroom admission keeps free.
pub fn floor(minimum_ram: u64) -> u64 {
    minimum_ram / 2
}

/// A running compile as the protection weighs it: its job, when it started (contract clock) and the memory it
/// holds now.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub job: String,
    pub started: f64,
    pub memory: u64,
}

/// The compiles to end so `available` gets back to `floor` and `MARGIN` beyond, counting what compiles already
/// ending (`ending`) still hold: the youngest first, until their memory covers the deficit. None while available
/// memory is at least the floor.
pub fn victims(available: u64, floor: u64, ending: u64, mut running: Vec<Candidate>) -> Vec<String> {
    if available >= floor {
        return Vec::new();
    }
    let mut deficit = (floor + MARGIN).saturating_sub(available).saturating_sub(ending);
    running.sort_by(|a, b| b.started.total_cmp(&a.started).then_with(|| a.job.cmp(&b.job)));
    running
        .into_iter()
        .take_while(|candidate| {
            let more = deficit > 0;
            deficit = deficit.saturating_sub(candidate.memory);
            more
        })
        .map(|candidate| candidate.job)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;

    fn compile(job: &str, started: f64, memory: u64) -> Candidate {
        Candidate { job: job.into(), started, memory }
    }

    /// Q-O1: below the floor the youngest compiles end until their memory covers the floor and the margin; what
    /// compiles already ending hold counts; at or above the floor none ends.
    #[test]
    fn the_youngest_compiles_end_until_their_memory_covers_the_deficit() {
        let running = vec![compile("old", 10.0, 6 * GIB), compile("mid", 20.0, GIB), compile("new", 30.0, 2 * GIB)];
        assert!(victims(5 * GIB, 5 * GIB, 0, running.clone()).is_empty(), "(a) at the floor");
        assert_eq!(victims(4 * GIB, 5 * GIB, 0, running.clone()), ["new"], "(b) 2 GiB due, the youngest holds 2");
        assert_eq!(victims(3 * GIB, 5 * GIB, 0, running.clone()), ["new", "mid"], "(c) 3 GiB due");
        assert_eq!(victims(GIB, 5 * GIB, 0, running.clone()), ["new", "mid", "old"], "(d) 5 GiB due");
        assert!(victims(4 * GIB, 5 * GIB, 2 * GIB, running.clone()).is_empty(), "(e) already ending covers it");
        assert_eq!(victims(0, 5 * GIB, 0, Vec::new()), Vec::<String>::new(), "(f) nothing to end");
    }
}
