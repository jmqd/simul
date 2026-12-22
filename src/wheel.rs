//! Timing-wheel parts shared by delayed messages and sleeping agents.
//!
//! A wheel files what happens at an upcoming tick under that tick modulo the
//! number of buckets. Everything filed lies within one turn after the current
//! tick, so a bucket never mixes two ticks.

// rustc's `unreachable_pub` (denied crate-wide) demands `pub(crate)` here,
// which this nursery lint then flags; the two conflict.
#![allow(clippy::redundant_pub_crate)]

use crate::DiscreteTime;
use crate::agent::AgentId;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Fewest buckets a wheel of sleeping agents has.
const MIN_SLEEP_BUCKETS: usize = 256;

/// Most buckets a wheel of sleeping agents has; deadlines beyond them wait in
/// a heap.
const MAX_SLEEP_BUCKETS: usize = 1 << 16;

/// Buckets per agent between those bounds. At four bytes each they take a
/// tenth of the memory the agent does, and more would slow down runs split
/// into many short segments, each of which builds a wheel.
const SLEEP_BUCKETS_PER_AGENT: usize = 8;

/// The upcoming ticks whose wheel buckets are occupied, one bit per bucket.
#[derive(Clone)]
pub(crate) struct OccupiedTicks {
    /// Bits by bucket; a power of two of words, or none before the first use.
    words: Vec<u64>,
    /// One bit per word of `words` that has any bit set, so that finding the
    /// next occupied tick stays cheap in a large and nearly empty wheel.
    summary: Vec<u64>,
}

impl OccupiedTicks {
    /// Creates a set without buckets, which must be replaced before use.
    pub(crate) const fn empty() -> Self {
        Self {
            words: Vec::new(),
            summary: Vec::new(),
        }
    }

    /// Creates an empty set for a wheel of `buckets`, a power of two of at
    /// least 64.
    pub(crate) fn new(buckets: usize) -> Self {
        debug_assert!(buckets.is_power_of_two() && buckets >= 64);
        let words = buckets.div_ceil(64);

        Self {
            words: vec![0; words],
            summary: vec![0; words.div_ceil(64)],
        }
    }

    /// Returns the bucket of `tick`.
    #[inline]
    pub(crate) fn bucket(&self, tick: DiscreteTime) -> usize {
        let mask = 64 * self.words.len() as u64 - 1;

        usize::try_from(tick & mask).unwrap_or(0)
    }

    /// Marks `tick`'s bucket occupied.
    #[inline]
    pub(crate) fn insert(&mut self, tick: DiscreteTime) {
        let bucket = self.bucket(tick);
        let word = bucket.div_euclid(64);
        self.words[word] |= 1 << bucket.rem_euclid(64);
        self.summary[word.div_euclid(64)] |= 1 << word.rem_euclid(64);
    }

    /// Marks `tick`'s bucket empty.
    #[inline]
    pub(crate) fn remove(&mut self, tick: DiscreteTime) {
        let bucket = self.bucket(tick);
        let word = bucket.div_euclid(64);
        self.words[word] &= !(1 << bucket.rem_euclid(64));

        if self.words[word] == 0 {
            self.summary[word.div_euclid(64)] &= !(1 << word.rem_euclid(64));
        }
    }

    /// Returns the earliest occupied tick, given that none is before `from` or
    /// a full turn after it.
    #[inline]
    pub(crate) fn first_from(&self, from: DiscreteTime) -> Option<DiscreteTime> {
        let start = self.bucket(from);
        let (first_word, first_bit) = (start.div_euclid(64), start.rem_euclid(64));
        let word = self.words[first_word] >> first_bit;

        if word != 0 {
            return Some(from + u64::from(word.trailing_zeros()));
        }

        let word = self.next_occupied_word(first_word)?;
        let bucket = 64 * word + self.words[word].trailing_zeros() as usize;
        // Buckets before `from`'s hold ticks of the wheel's next turn.
        let distance = bucket.wrapping_sub(start) & (64 * self.words.len() - 1);

        Some(from + distance as u64)
    }

    /// Returns the first word after `word` with a bit set, going around once
    /// and ending with `word` itself.
    #[inline]
    fn next_occupied_word(&self, word: usize) -> Option<usize> {
        let (first, bit) = (word.div_euclid(64), word.rem_euclid(64));
        // Shifting twice also clears every bit when `bit` is the last one.
        let after = self.summary[first] & (u64::MAX << bit << 1);

        if after != 0 {
            return Some(64 * first + after.trailing_zeros() as usize);
        }

        (1..=self.summary.len()).find_map(|step| {
            let index = (first + step) % self.summary.len();
            let words = self.summary[index];

            (words != 0).then(|| 64 * index + words.trailing_zeros() as usize)
        })
    }
}

/// Sleeping agents by wake deadline.
///
/// Waking returns the agents due at one tick in no particular order; the
/// schedule visits them in handle order.
pub(crate) struct Sleepers {
    /// Per wheel bucket, the first agent waking at its tick.
    first: Vec<Option<AgentId>>,
    /// Which buckets have agents.
    occupied: OccupiedTicks,
    /// Per agent, the next one in its bucket.
    next: Vec<Option<AgentId>>,
    /// Agents that went to sleep more than a turn of the wheel ahead.
    far: BinaryHeap<Reverse<(DiscreteTime, AgentId)>>,
}

impl Sleepers {
    /// Creates an empty set for a simulation of `agent_count` agents. The
    /// wheel grows with the agents it serves, so building it costs no more
    /// than building the rest of their schedule.
    pub(crate) fn new(agent_count: usize) -> Self {
        let buckets = agent_count
            .saturating_mul(SLEEP_BUCKETS_PER_AGENT)
            .clamp(MIN_SLEEP_BUCKETS, MAX_SLEEP_BUCKETS)
            .next_power_of_two();

        Self {
            first: vec![None; buckets],
            occupied: OccupiedTicks::new(buckets),
            next: vec![None; agent_count],
            far: BinaryHeap::new(),
        }
    }

    /// Adds an agent that is not in the set and sleeps until `deadline`, which
    /// must be after `now`, the last tick passed to [`Self::pop_due`].
    #[inline]
    pub(crate) fn push(&mut self, agent: AgentId, deadline: DiscreteTime, now: DiscreteTime) {
        debug_assert!(deadline > now, "a due agent stays awake");

        if deadline - now < self.first.len() as u64 {
            let bucket = self.occupied.bucket(deadline);
            self.next[agent.index()] = self.first[bucket].replace(agent);
            self.occupied.insert(deadline);
        } else {
            self.far.push(Reverse((deadline, agent)));
        }
    }

    /// Removes every agent due at `now` and passes it to `wake`. Must be
    /// called for each tick that is some agent's deadline.
    #[inline]
    pub(crate) fn pop_due(&mut self, now: DiscreteTime, mut wake: impl FnMut(AgentId)) {
        let bucket = self.occupied.bucket(now);

        if let Some(first) = self.first[bucket].take() {
            self.occupied.remove(now);
            let mut due = Some(first);

            while let Some(agent) = due {
                due = self.next[agent.index()];
                wake(agent);
            }
        }

        while let Some(&Reverse((deadline, agent))) = self.far.peek() {
            if deadline > now {
                break;
            }

            self.far.pop();
            wake(agent);
        }
    }

    /// Returns the earliest deadline, given that none is before `from`.
    pub(crate) fn next_deadline(&self, from: DiscreteTime) -> Option<DiscreteTime> {
        let near = self.occupied.first_from(from);
        let far = self.far.peek().map(|&Reverse((deadline, _))| deadline);

        near.into_iter().chain(far).min()
    }
}
