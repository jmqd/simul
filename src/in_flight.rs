//! Messages sent with a delay, held until the tick they arrive.
//!
//! A message is written once, into a slot, when an agent sends it, and stays
//! there until it is delivered or cancelled. Only small links say when it
//! arrives: a timing wheel for arrivals soon after the current tick and an
//! ordered map for the rest.

// rustc's `unreachable_pub` (denied crate-wide) demands `pub(crate)` here,
// which this nursery lint then flags; the two conflict.
#![allow(clippy::redundant_pub_crate)]

use crate::DiscreteTime;
use crate::agent::TimerId;
use crate::message::Message;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;

/// Buckets a wheel starts with, enough for delays below 64 ticks.
const MIN_BUCKETS: usize = 64;

/// Most buckets a wheel grows to; longer delays always use the ordered map.
const MAX_BUCKETS: usize = 4096;

/// Messages the ordered map holds before the wheel grows to take longer
/// delays. A few long timeouts are cheaper in the map than a larger wheel is
/// to allocate, which matters to short simulations run by the thousand.
const FAR_BEFORE_GROWTH: usize = 32;

/// Position of a message in [`InFlight::slots`], stored as `index + 1` so that
/// `Option<SlotId>` takes four bytes.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct SlotId(NonZeroU32);

impl SlotId {
    /// Returns the identity of the slot at `index`.
    fn new(index: usize) -> Self {
        let stored = u32::try_from(index)
            .ok()
            .and_then(|index| NonZeroU32::MIN.checked_add(index));

        stored.map_or_else(|| panic!("more than u32::MAX messages in flight"), Self)
    }

    /// Returns the slot's position.
    const fn index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// What a slot currently holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Place {
    /// Nothing; `next` links the vacant slots.
    Vacant,
    /// A message sent during the current tick and not yet in flight.
    Reserved,
    /// A message linked into its arrival tick's wheel bucket.
    Near,
    /// A message found through [`InFlight::far`].
    Far,
}

/// Storage for one message and its links.
#[derive(Clone)]
struct Slot<M> {
    /// The message; `None` exactly when the slot is vacant.
    message: Option<Message<M>>,
    /// Send order of the message; tells its [`TimerId`] from those of earlier
    /// messages in this slot.
    sequence: u64,
    /// The message sent before this one among those in its bucket.
    previous: Option<SlotId>,
    /// The next message in the bucket, or the next vacant slot.
    next: Option<SlotId>,
    /// Which structure finds the message.
    place: Place,
}

/// The messages arriving at one tick, linked in send order.
#[derive(Clone, Copy, Default)]
struct Bucket {
    /// The first message to deliver.
    first: Option<SlotId>,
    /// The last message to deliver.
    last: Option<SlotId>,
}

/// Delayed messages ordered by arrival tick and then send order.
///
/// Every message in flight arrives after the current tick, and the engine
/// delivers each arrival tick before time passes it. Near messages therefore
/// arrive within one turn of the wheel, so a bucket never mixes two ticks.
#[derive(Clone)]
pub(crate) struct InFlight<M> {
    /// Messages at stable positions; vacant slots are reused last-in first-out.
    slots: Vec<Slot<M>>,
    /// The most recently vacated slot.
    vacant: Option<SlotId>,
    /// Send order of the next delayed message.
    next_sequence: u64,
    /// Wheel buckets, a power of two of them, indexed by arrival tick modulo
    /// their count; empty until the first message is in flight.
    buckets: Vec<Bucket>,
    /// One bit per bucket, set while the bucket holds a message.
    occupied: Vec<u64>,
    /// Slots of messages that arrived beyond the wheel's reach when sent.
    far: BTreeMap<(DiscreteTime, u64), SlotId>,
    /// Earliest arrival in `far`, or `DiscreteTime::MAX` when it is empty.
    next_far: DiscreteTime,
    /// Earliest arrival of all, or `DiscreteTime::MAX` when nothing is in
    /// flight.
    next_arrival: DiscreteTime,
    /// Number of messages in flight.
    len: usize,
}

impl<M> InFlight<M> {
    /// Creates an empty store without allocating.
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            vacant: None,
            next_sequence: 0,
            buckets: Vec::new(),
            occupied: Vec::new(),
            far: BTreeMap::new(),
            next_far: DiscreteTime::MAX,
            next_arrival: DiscreteTime::MAX,
            len: 0,
        }
    }

    /// Returns the earliest arrival tick, or `DiscreteTime::MAX` when nothing
    /// is in flight.
    #[inline]
    pub(crate) const fn next_arrival(&self) -> DiscreteTime {
        self.next_arrival
    }

    /// Returns whether no message is in flight.
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stores a message sent during the current tick, which arrives one tick
    /// after its `queued_time`. It is not in flight until [`Self::schedule`].
    #[inline]
    pub(crate) fn reserve(&mut self, message: Message<M>) -> TimerId {
        let arrival = message.queued_time + 1;
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        let slot = Slot {
            message: Some(message),
            sequence,
            previous: None,
            next: None,
            place: Place::Reserved,
        };
        let id = if let Some(id) = self.vacant {
            let vacated = &mut self.slots[id.index()];
            self.vacant = vacated.next;
            *vacated = slot;
            id
        } else {
            let id = SlotId::new(self.slots.len());
            self.slots.push(slot);
            id
        };

        TimerId {
            arrival,
            sequence,
            slot: id,
        }
    }

    /// Returns the message reserved as `timer` during the current tick.
    #[inline]
    pub(crate) fn reserved(&self, timer: TimerId) -> &Message<M> {
        let Some(message) = &self.slots[timer.slot.index()].message else {
            panic!("a reserved message stays until it is scheduled or released");
        };

        message
    }

    /// Removes and returns a message that is reserved and not yet in flight.
    #[inline]
    pub(crate) fn release(&mut self, timer: TimerId) -> Message<M> {
        self.vacate(timer.slot)
    }

    /// Puts a reserved message in flight. It must arrive after `now`, and every
    /// message due at `now` must have been delivered.
    #[inline]
    pub(crate) fn schedule(&mut self, timer: TimerId, now: DiscreteTime) {
        debug_assert!(timer.arrival > now, "a message in flight arrives later");
        debug_assert!(self.next_arrival > now, "due messages were delivered");
        let distance = timer.arrival - now;

        if distance >= self.buckets.len() as u64 {
            self.grow_for(distance);
        }

        if distance < self.buckets.len() as u64 {
            self.link(timer);
        } else {
            self.slots[timer.slot.index()].place = Place::Far;
            self.far.insert((timer.arrival, timer.sequence), timer.slot);
            self.next_far = self.next_far.min(timer.arrival);
        }

        self.next_arrival = self.next_arrival.min(timer.arrival);
        self.len += 1;
    }

    /// Returns whether `timer`'s message is in flight.
    pub(crate) fn contains(&self, timer: TimerId) -> bool {
        self.place_of(timer).is_some()
    }

    /// Drops `timer`'s message if it is in flight, and returns whether it was.
    pub(crate) fn cancel(&mut self, timer: TimerId) -> bool {
        let Some(place) = self.place_of(timer) else {
            return false;
        };

        if place == Place::Far {
            self.far.remove(&(timer.arrival, timer.sequence));
            self.next_far = self.first_far();
        } else {
            self.unlink(timer.slot, timer.arrival);
        }

        self.vacate(timer.slot);
        self.len -= 1;

        if timer.arrival == self.next_arrival {
            self.next_arrival = self.first_arrival_from(timer.arrival);
        }

        true
    }

    /// Removes and returns the first message arriving at or before `now`.
    #[inline]
    pub(crate) fn pop_due(&mut self, now: DiscreteTime) -> Option<Message<M>> {
        if self.next_arrival > now || self.len == 0 {
            return None;
        }

        let arrival = self.next_arrival;
        // A message lands in the wheel only when sent close enough to its
        // arrival, so messages for the same tick in the map were sent earlier.
        // An empty map also reports `DiscreteTime::MAX`, a valid arrival.
        let far = if self.next_far == arrival {
            self.far.pop_first()
        } else {
            None
        };
        let id = if let Some((_, id)) = far {
            self.next_far = self.first_far();
            id
        } else {
            let id = self.buckets[self.bucket_of(arrival)].first?;
            self.unlink(id, arrival);
            id
        };
        let message = self.vacate(id);
        self.len -= 1;
        self.next_arrival = self.first_arrival_from(arrival);

        Some(message)
    }

    /// Returns the messages in flight in delivery order.
    pub(crate) const fn iter(&self) -> Iter<'_, M> {
        Iter::Unsorted(self)
    }

    /// Returns where `timer`'s message is linked, or `None` unless it is in
    /// flight.
    fn place_of(&self, timer: TimerId) -> Option<Place> {
        let slot = self.slots.get(timer.slot.index())?;
        let message = slot.message.as_ref()?;
        let linked = matches!(slot.place, Place::Near | Place::Far);
        // The arrival also rejects most timers of other simulations.
        let same = slot.sequence == timer.sequence && message.queued_time + 1 == timer.arrival;

        (linked && same).then_some(slot.place)
    }

    /// Takes the message out of an unlinked slot and makes the slot reusable.
    #[inline]
    fn vacate(&mut self, id: SlotId) -> Message<M> {
        let slot = &mut self.slots[id.index()];
        slot.place = Place::Vacant;
        slot.next = self.vacant;
        self.vacant = Some(id);

        let Some(message) = slot.message.take() else {
            panic!("only slots that hold a message are vacated");
        };

        message
    }

    /// Returns the wheel bucket of an arrival tick.
    #[inline]
    fn bucket_of(&self, arrival: DiscreteTime) -> usize {
        let mask = self.buckets.len() as u64 - 1;

        usize::try_from(arrival & mask).unwrap_or(0)
    }

    /// Appends a reserved message to its arrival tick's bucket.
    #[inline]
    fn link(&mut self, timer: TimerId) {
        let index = self.bucket_of(timer.arrival);
        let previous = self.buckets[index].last.replace(timer.slot);

        if let Some(previous) = previous {
            self.slots[previous.index()].next = Some(timer.slot);
        } else {
            self.buckets[index].first = Some(timer.slot);
            self.occupied[index.div_euclid(64)] |= 1 << index.rem_euclid(64);
        }

        let slot = &mut self.slots[timer.slot.index()];
        slot.previous = previous;
        slot.place = Place::Near;
    }

    /// Takes a near message out of its arrival tick's bucket.
    #[inline]
    fn unlink(&mut self, id: SlotId, arrival: DiscreteTime) {
        let index = self.bucket_of(arrival);
        let Slot { previous, next, .. } = self.slots[id.index()];

        match previous {
            Some(previous) => self.slots[previous.index()].next = next,
            None => self.buckets[index].first = next,
        }

        match next {
            Some(next) => self.slots[next.index()].previous = previous,
            None => self.buckets[index].last = previous,
        }

        if self.buckets[index].first.is_none() {
            self.occupied[index.div_euclid(64)] &= !(1 << index.rem_euclid(64));
        }
    }

    /// Enlarges the wheel to reach `distance` ticks ahead, unless that is
    /// beyond its largest size or too few messages have needed it so far.
    #[cold]
    #[inline(never)]
    fn grow_for(&mut self, distance: DiscreteTime) {
        let needed = usize::try_from(distance)
            .ok()
            .filter(|&distance| distance < MAX_BUCKETS)
            .map(|distance| (distance + 1).next_power_of_two().max(MIN_BUCKETS));

        let Some(count) = needed else {
            return;
        };

        if count > MIN_BUCKETS && self.far.len() < FAR_BEFORE_GROWTH {
            return;
        }

        let smaller = std::mem::replace(&mut self.buckets, vec![Bucket::default(); count]);
        self.occupied = vec![0; count.div_ceil(64)];

        for bucket in smaller {
            let first = bucket.first.map(|first| &self.slots[first.index()]);

            if let Some(message) = first.and_then(|slot| slot.message.as_ref()) {
                let index = self.bucket_of(message.queued_time + 1);
                self.buckets[index] = bucket;
                self.occupied[index.div_euclid(64)] |= 1 << index.rem_euclid(64);
            }
        }
    }

    /// Returns the earliest arrival in the map, or `DiscreteTime::MAX`.
    #[inline]
    fn first_far(&self) -> DiscreteTime {
        self.far
            .first_key_value()
            .map_or(DiscreteTime::MAX, |(&(arrival, _), _)| arrival)
    }

    /// Returns the earliest arrival of all, or `DiscreteTime::MAX`, given that
    /// none is before `from`.
    #[inline]
    fn first_arrival_from(&self, from: DiscreteTime) -> DiscreteTime {
        self.first_near(from)
            .map_or(self.next_far, |near| near.min(self.next_far))
    }

    /// Returns the earliest arrival in the wheel, given that none is before
    /// `from`, by scanning the occupied bits once around from its bucket.
    #[inline]
    fn first_near(&self, from: DiscreteTime) -> Option<DiscreteTime> {
        if self.len == self.far.len() {
            return None;
        }

        let start = self.bucket_of(from);
        let (first_word, first_bit) = (start.div_euclid(64), start.rem_euclid(64));
        let word = self.occupied[first_word] >> first_bit;

        if word != 0 {
            return Some(from + u64::from(word.trailing_zeros()));
        }

        // The last step revisits the first word for the bits below `from`'s.
        (1..=self.occupied.len()).find_map(|step| {
            let word = self.occupied[(first_word + step) & (self.occupied.len() - 1)];
            let distance = (step * 64 - first_bit) as u64 + u64::from(word.trailing_zeros());

            (word != 0).then(|| from + distance)
        })
    }
}

impl<M: fmt::Debug> fmt::Debug for InFlight<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Iterates over messages in delivery order. Sorts on the first step, so
/// asking only for the length stays cheap.
pub(crate) enum Iter<'a, M> {
    /// Not advanced yet.
    Unsorted(&'a InFlight<M>),
    /// The remaining messages.
    Sorted(std::vec::IntoIter<&'a Message<M>>),
}

impl<'a, M> Iter<'a, M> {
    /// Returns the remaining messages in order.
    fn sorted(&mut self) -> &mut std::vec::IntoIter<&'a Message<M>> {
        if let Self::Unsorted(in_flight) = *self {
            let mut messages: Vec<_> = in_flight
                .slots
                .iter()
                .filter(|slot| matches!(slot.place, Place::Near | Place::Far))
                .filter_map(|slot| Some((slot.message.as_ref()?, slot.sequence)))
                .collect();
            messages.sort_unstable_by_key(|&(message, sequence)| (message.queued_time, sequence));
            let messages: Vec<_> = messages.into_iter().map(|(message, _)| message).collect();
            *self = Self::Sorted(messages.into_iter());
        }

        match self {
            Self::Sorted(messages) => messages,
            Self::Unsorted(_) => panic!("the messages were sorted above"),
        }
    }
}

impl<'a, M> Iterator for Iter<'a, M> {
    type Item = &'a Message<M>;

    fn next(&mut self) -> Option<Self::Item> {
        self.sorted().next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = match self {
            Self::Unsorted(in_flight) => in_flight.len,
            Self::Sorted(messages) => messages.len(),
        };

        (len, Some(len))
    }
}

impl<M> DoubleEndedIterator for Iter<'_, M> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.sorted().next_back()
    }
}

impl<M> ExactSizeIterator for Iter<'_, M> {}
