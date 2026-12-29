//! `simul` is a Rust library for discrete-event simulations of real-world
//! problems and for deterministic, seeded experiments.
//!
//! In a simulation, agents send each other messages, and each agent reads its
//! messages from its own FIFO queue. Time advances in integer ticks, and the
//! engine can skip ticks in which no agent acts. The `experiment` module runs
//! typed, seeded trials and searches over candidate spaces that you define.
//!
//! Use cases:
//! - [Discrete-event simulation](https://en.wikipedia.org/wiki/Discrete-event_simulation)
//! - [Complex adaptive systems](https://authors.library.caltech.edu/60491/1/MGM%20113.pdf)
//! - [Simulated annealing](https://en.wikipedia.org/wiki/Simulated_annealing)
//! - [Cross-entropy method](https://en.wikipedia.org/wiki/Cross-entropy_method)
//! - [Random search](https://en.wikipedia.org/wiki/Random_search)
//! - [Job-shop scheduling](https://en.wikipedia.org/wiki/Job-shop_scheduling)
//! - [Birth-death processes](https://en.wikipedia.org/wiki/Birth%E2%80%93death_process)
//! - [Computer experiments](https://en.wikipedia.org/wiki/Computer_experiment)
//! - Other: simulating logistics, operations research problems, running
//!   experiments to approximate a global optimum, simulating queueing systems,
//!   distributed systems, performance engineering/analysis, and so on.
//!
//! # Example
//!
//! A customer orders a drink every 3 ticks; a barista serves each order and
//! rests for as long as the drink takes. Every agent sends and receives the
//! simulation's message type, here `Drink`.
//!
//! ```
//! use simul::agent::{Agent, AgentContext, AgentInitializer};
//! use simul::message::Message;
//! use simul::{Halt, Simulation};
//!
//! #[derive(Clone, Copy, Debug)]
//! enum Drink {
//!     Coffee,
//!     Tea,
//! }
//!
//! #[derive(Clone, Debug)]
//! struct Customer;
//!
//! impl Agent<Drink> for Customer {
//!     fn on_tick(&mut self, ctx: &mut AgentContext<'_, Drink>) {
//!         // Draws come from the simulation seed, so equal seeds give equal runs.
//!         let drink = if ctx.rng().uniform_f64() < 0.5 {
//!             Drink::Coffee
//!         } else {
//!             Drink::Tea
//!         };
//!         ctx.send("barista", drink);
//!         ctx.sleep_for(3);
//!     }
//! }
//!
//! #[derive(Clone, Debug, Default)]
//! struct Barista {
//!     coffees: u32,
//!     teas: u32,
//! }
//!
//! impl Agent<Drink> for Barista {
//!     fn on_message(&mut self, ctx: &mut AgentContext<'_, Drink>, order: &Message<Drink>) {
//!         match order.payload {
//!             Drink::Coffee => {
//!                 self.coffees += 1;
//!                 ctx.sleep_for(2);
//!             }
//!             Drink::Tea => {
//!                 self.teas += 1;
//!                 ctx.sleep_for(1);
//!             }
//!         }
//!     }
//! }
//!
//! let mut simulation = Simulation::builder(Halt::AtTime(30))
//!     .agents([
//!         AgentInitializer::proactive("customer", Customer),
//!         AgentInitializer::reactive("barista", Barista::default()),
//!     ])
//!     .build()?;
//! simulation.run();
//!
//! // Results stay in the agents; read the barista back as its own type.
//! let barista = simulation
//!     .find_by_name("barista")
//!     .and_then(|agent| agent.downcast_ref::<Barista>())
//!     .expect("the barista is a Barista");
//! assert_eq!(10, barista.coffees + barista.teas);
//! # Ok::<(), simul::SimulationError>(())
//! ```
#![warn(missing_docs)]

/// Agents, the per-tick context they act through, and built-in producers and
/// consumers.
pub mod agent;
/// Deterministic engine-independent experiment, reduction, and search APIs.
pub mod experiment;
mod in_flight;
/// Messages that agents send each other.
pub mod message;
/// Structured simulation tracing and JSONL / Perfetto Chrome Trace export.
pub mod trace;
mod wheel;

// Runs the README's Rust examples as doctests so they keep compiling against
// the current API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use agent::{
    AgentContext, AgentId, AgentInitializer, AgentMetadata, AgentMode, AgentState,
    AgentStreamCache, CommandBuffer, MessageDrain, MessageHistory, MessageProcessingStatus,
    NameIndex, Peers, PendingSend, QueueDepthChange, SimulationAgent, SpecialCommand, TickMeta,
    TickState, TimerId, WakeMode,
};
use experiment::{
    CandidateId, FixedReplications, MasterSeed, RunError, TrialContext, TrialRecord, TrialStream,
};
use message::Message;
use trace::{SimulationTrace, TraceEventKind, TraceRecorder, debug_format_payload};
use wheel::Sleepers;

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::sync::Arc;

/// Per-agent statistics keyed by agent name; public methods return std maps.
#[allow(
    clippy::disallowed_types,
    reason = "public statistics keep returning std HashMap"
)]
type NameStatistics<V> = std::collections::HashMap<String, V>;

/// A simulation's unitless discrete tick count.
///
/// One tick is one pass over runnable agents in [`Simulation::run`]. Advancing
/// past `u64::MAX` panics.
pub type DiscreteTime = u64;

/// Largest simulation that resolves agent names by linear scan instead of hashing.
const LINEAR_NAME_SCAN_LIMIT: usize = 8;

/// Most agents one simulation holds, so every [`AgentId`] fits in `u32`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "u32::MAX fits in usize on every supported target"
)]
const MAX_AGENTS: usize = u32::MAX as usize;

/// Messages of room reserved in each queue and recorded history of a small
/// simulation.
const SMALL_SIMULATION_HISTORY: usize = 16;

/// Simulations with more agents than this may skip inactive agents each tick.
/// With fewer, looking at every agent is as cheap even when most are idle.
const SPARSE_SCHEDULE_MIN_AGENTS: usize = 16;

/// Runs of at most this many ticks visit every agent, which costs less than
/// building a schedule. Controllers that step a simulation tick by tick make
/// one such run after another.
const SPARSE_SCHEDULE_MIN_TICKS: DiscreteTime = 2;

/// Returns how many agents must be ready before visits turn dense. From 20 to
/// 20,000 agents, visiting all of them is cheaper once about a third run; the
/// margin keeps small simulations from switching on chance alone.
const fn dense_from(agent_count: usize) -> usize {
    agent_count.div_ceil(3) + 4
}

/// Returns how few agents must run in a tick before visits turn sparse, half
/// the share at which they turn dense, so that rebuilding the schedule stays
/// rare around the crossover.
const fn sparse_below(agent_count: usize) -> usize {
    agent_count.div_ceil(6)
}

/// The current mode of a Simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SimulationMode {
    /// The Simulation has only been constructed.
    Constructed,
    /// The Simulation is actively simulating.
    Running,
    /// [`Simulation::run_until`] reached its time before the run ended; `run`
    /// or `run_until` continues it.
    Paused,
    /// The simulation stopped because its [`Halt`] condition held or an agent
    /// called [`AgentContext::send_halt_interrupt`].
    Completed,
    /// A callback or the halt check panicked mid-tick. The tick was partly
    /// applied, so the simulation refuses to run again.
    Failed,
}

/// A Simulation struct is responsible to hold all the state for a simulation
/// and coordinates the actions and interactions of the agents.
///
/// A Simulation has its own concept of time, which is implemented as discrete
/// ticks of the u64 field `time`. Every tick is modeled as an instantaneous
/// point in time at which interactions can occur. The Simulation engine uses a
/// concept of `Messages` to communicate between agents. Agents can receive
/// messages and send messages to other Agents.
#[derive(Clone, Debug)]
pub struct Simulation<M = ()> {
    /// The agents within the simulation, e.g. adaptive agents.
    agents: Vec<SimulationAgent<M>>,

    /// The current discrete time of the Simulation.
    time: DiscreteTime,

    /// When the run stops.
    halt: Halt<M>,

    /// Whether to record metrics on queue depths. Takes space.
    enable_queue_depth_metric: bool,

    /// Records a metric on the number of cycles an agent was asleep for.
    enable_agent_asleep_cycles_metric: bool,

    /// The mode of the Simulation.
    mode: SimulationMode,

    /// Maps agent names to identities in simulations too large for linear
    /// name scans; `None` otherwise. Shared via `Arc` so cloning a simulation
    /// does not rebuild or duplicate the index.
    agent_name_handle_map: Option<Arc<NameIndex>>,

    /// Lazily derived stream roots and delayed messages.
    tick_state: TickState<M>,

    /// The reason given by the interrupt that ended the latest run, if any.
    halt_reason: Option<String>,

    /// The agent and tag from the latest [`AgentContext::yield_control`], if paused at a yield.
    yield_point: Option<(AgentId, String)>,

    /// How messages with unknown or out-of-range destinations are handled.
    unknown_destination_policy: UnknownDestinationPolicy,

    /// Number of messages addressed to an unknown agent name or out-of-range
    /// [`AgentId`].
    unknown_destination_count: u64,

    /// Optional structured lifecycle trace recorder.
    trace: Option<TraceRecorder<M>>,
}

/// How a simulation handles a message addressed to an unknown agent name or
/// out-of-range [`AgentId`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum UnknownDestinationPolicy {
    /// Count the message as produced on the sender and silently drop it
    /// (the default).
    #[default]
    Drop,
    /// Count the message as produced and stop the simulation after the current
    /// tick with a halt reason naming the sender, ending in
    /// [`SimulationMode::Completed`].
    Halt,
    /// Panic immediately while processing commands, leaving the simulation in
    /// [`SimulationMode::Failed`].
    Panic,
}

/// When a simulation stops running.
///
/// The condition is checked before every tick that runs, against the state
/// after the previous tick's messages were delivered. An agent's
/// [`AgentContext::send_halt_interrupt`] also stops the run after its tick.
///
/// With `AtTime` or `Never`, and the asleep-cycle metric off, the engine skips
/// ticks in which no agent could act and jumps to the next wake-up; results
/// match running every tick. A `When` predicate is checked on every tick, so
/// it disables skipping.
pub enum Halt<M = ()> {
    /// Stop once the simulation time reaches this tick, without running it.
    AtTime(DiscreteTime),
    /// Run until an agent sends a halt interrupt, or until no agent can ever
    /// act again: every agent is dead, reactive with an empty queue, or asleep
    /// forever, and no delayed message is pending. Such a run ends with
    /// [`RunOutcome::Halted`] after the first tick in which no agent acts.
    Never,
    /// Stop when the predicate returns `true`.
    When(Arc<HaltPredicate<M>>),
}

/// A halt check over the whole simulation state.
type HaltPredicate<M> = dyn Fn(&Simulation<M>) -> bool + Send + Sync;

impl<M> Halt<M> {
    /// Stops when `predicate` returns `true`.
    #[must_use]
    pub fn when(predicate: impl Fn(&Simulation<M>) -> bool + Send + Sync + 'static) -> Self {
        Self::When(Arc::new(predicate))
    }
}

// A derive would demand `M: Clone`, though only the predicate is shared.
impl<M> Clone for Halt<M> {
    fn clone(&self) -> Self {
        match self {
            Self::AtTime(time) => Self::AtTime(*time),
            Self::Never => Self::Never,
            Self::When(predicate) => Self::When(Arc::clone(predicate)),
        }
    }
}

impl<M> std::fmt::Debug for Halt<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AtTime(time) => f.debug_tuple("AtTime").field(time).finish(),
            Self::Never => f.write_str("Never"),
            Self::When(_) => f.write_str("When(..)"),
        }
    }
}

/// Configures and validates a [`Simulation`]; create one with
/// [`Simulation::builder`].
#[derive(Clone, Debug)]
#[must_use]
pub struct SimulationBuilder<M = ()> {
    /// Agents in construction order, which fixes their [`AgentId`]s.
    agent_initializers: Vec<AgentInitializer<M>>,
    /// When the run stops.
    halt: Halt<M>,
    /// The tick the simulation starts at.
    starting_time: DiscreteTime,
    /// Whether queue depth changes are recorded.
    queue_depth_metrics: bool,
    /// Whether visits to sleeping agents count asleep ticks.
    asleep_cycles_metric: bool,
    /// How to copy a sent message into its sender's history, if history is on.
    message_history: Option<CloneMessage<M>>,
    /// Root of every agent's [`AgentContext::rng`] stream.
    seed: MasterSeed,
    /// How sends to unknown or out-of-range destinations are handled.
    unknown_destination_policy: UnknownDestinationPolicy,
    /// Whether structured tracing starts enabled.
    trace_enabled: bool,
    /// Optional debug formatter for sent payloads in traces.
    trace_payload_formatter: Option<fn(&M) -> String>,
}

/// Copies a message; recording a history is the only reason the engine
/// needs `M: Clone`.
type CloneMessage<M> = fn(&Message<M>) -> Message<M>;

impl<M> SimulationBuilder<M> {
    /// Appends one agent.
    pub fn agent(mut self, agent: AgentInitializer<M>) -> Self {
        self.agent_initializers.push(agent);
        self
    }

    /// Appends agents in order.
    pub fn agents(mut self, agents: impl IntoIterator<Item = AgentInitializer<M>>) -> Self {
        self.agent_initializers.extend(agents);
        self
    }

    /// Sets the first tick to run. Defaults to 0.
    pub const fn starting_time(mut self, time: DiscreteTime) -> Self {
        self.starting_time = time;
        self
    }

    /// Sets the root of every agent's [`AgentContext::rng`] stream. Equal
    /// seeds give equal runs. Defaults to `MasterSeed::from_u64(0)`.
    pub const fn seed(mut self, seed: MasterSeed) -> Self {
        self.seed = seed;
        self
    }

    /// Seeds the simulation from an experiment trial, for evaluators run by
    /// [`run_serial`](experiment::run_serial) or `run_parallel`.
    ///
    /// The seed is the trial's common-random [`TrialStream::TrialNoise`]
    /// stream tagged `simul::Simulation`. Candidates evaluated in one
    /// common-random group therefore share their agents' draws replication
    /// by replication, so paired comparisons see the same noise, while each
    /// replication draws afresh. For independent draws per candidate, give
    /// [`Self::seed`] a seed from [`TrialContext::independent_seed`].
    pub fn trial(self, context: &TrialContext) -> Self {
        let seed = context.common_seed(TrialStream::TrialNoise, "simul::Simulation");
        self.seed(MasterSeed::new(seed.bytes()))
    }

    /// Records each agent's queue depth whenever it changes. Off by default.
    pub const fn queue_depth_metrics(mut self, enabled: bool) -> Self {
        self.queue_depth_metrics = enabled;
        self
    }

    /// Counts the ticks each agent spends asleep. Off by default; forces
    /// dense scheduling only when combined with [`Halt::When`].
    pub const fn asleep_cycles_metric(mut self, enabled: bool) -> Self {
        self.asleep_cycles_metric = enabled;
        self
    }

    /// Configures how messages sent to an unknown agent name or out-of-range
    /// [`AgentId`] are handled. Defaults to [`UnknownDestinationPolicy::Drop`].
    pub const fn unknown_destination_policy(mut self, policy: UnknownDestinationPolicy) -> Self {
        self.unknown_destination_policy = policy;
        self
    }

    /// Records structured lifecycle events into a [`SimulationTrace`],
    /// exportable to JSONL or Perfetto Chrome Trace JSON. Off by default.
    ///
    /// Tracing may also be toggled dynamically between runs with
    /// [`Simulation::enable_trace`] and [`Simulation::disable_trace`].
    pub const fn trace(mut self, enabled: bool) -> Self {
        self.trace_enabled = enabled;
        self
    }

    /// Validates the configuration and builds the simulation.
    ///
    /// # Errors
    ///
    /// Returns [`SimulationError::DuplicateAgentName`] when two agents share a
    /// name, or [`SimulationError::TooManyAgents`] beyond `u32::MAX` agents.
    pub fn build(self) -> Result<Simulation<M>, SimulationError> {
        Simulation::try_new(self)
    }
}

impl<M: Clone> SimulationBuilder<M> {
    /// Keeps every message each agent consumes and produces, readable through
    /// [`SimulationAgent::consumed`] and [`SimulationAgent::produced`]. Off
    /// by default: a history holds every message until the simulation is
    /// dropped, and copies each sent one. Counts and mean waits are kept
    /// either way.
    pub fn message_history(mut self, enabled: bool) -> Self {
        self.message_history = enabled.then_some(Message::clone as CloneMessage<M>);
        self
    }
}

impl<M: std::fmt::Debug> SimulationBuilder<M> {
    /// Like [`Self::trace`], and also records a `Debug` summary of each sent
    /// message payload.
    pub fn trace_with_payloads(mut self, enabled: bool) -> Self {
        self.trace_enabled = enabled;
        self.trace_payload_formatter = enabled.then_some(debug_format_payload::<M>);
        self
    }
}

/// Errors returned when simulation parameters are invalid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SimulationError {
    /// More than one agent was configured with the same name.
    DuplicateAgentName(String),
    /// More agents were configured than [`AgentId`] can identify.
    TooManyAgents {
        /// Number of configured agents.
        count: usize,
    },
}

impl std::fmt::Display for SimulationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateAgentName(name) => {
                write!(f, "duplicate agent name: {name}")
            }
            Self::TooManyAgents { count } => {
                write!(f, "{count} agents exceed the limit of {MAX_AGENTS}")
            }
        }
    }
}

impl std::error::Error for SimulationError {}

/// Per-tick inputs shared by every agent visit.
struct Tick<'a, M> {
    /// Read-only tick metadata borrowed by every [`AgentContext`].
    meta: TickMeta<'a>,
    /// Whether callbacks route by scanning names instead of the name index.
    scan_names: bool,
    /// Whether every visit records the queue depth.
    queue_depth_metric: bool,
    /// Whether visits to sleeping agents count asleep cycles.
    asleep_cycles_metric: bool,
    /// Commands issued during the tick, applied at its end.
    commands: &'a mut CommandBuffer<M>,
    /// Lazily derived stream roots and delayed messages.
    state: &'a mut TickState<M>,
    /// Active structured trace sink, if tracing is enabled.
    trace: Option<&'a mut SimulationTrace>,
}

impl<M> Tick<'_, M> {
    /// Opens the context for one callback of the agent at `handle`, with the
    /// sleep already requested this visit, if any.
    #[allow(clippy::inline_always, reason = "per-agent callback hot path")]
    #[inline(always)]
    fn context<'s>(
        &'s mut self,
        state: &'s AgentState<M>,
        name: &'s str,
        peers: Option<&'s Peers<'s, M>>,
        handle: usize,
        calls: u64,
        sleep_until: Option<DiscreteTime>,
    ) -> AgentContext<'s, M> {
        AgentContext {
            meta: &self.meta,
            commands: &mut *self.commands,
            tick_state: &mut *self.state,
            state,
            name,
            peers,
            sleep_until: sleep_until.unwrap_or(0),
            calls,
            id: AgentId::from_handle(handle),
            message_processing_status: MessageProcessingStatus::Done,
            sleep_requested: sleep_until.is_some(),
        }
    }
}

/// Tracks runnable handles in callback order and sleeping agents by wake time.
struct SparseSchedule {
    /// One bit per agent; scanning words skips inactive agents without touching them.
    ready: Vec<u64>,
    /// Number of set bits, used to return to dense scanning when activity rises
    /// and to stop sparse word scans once every ready agent has been visited.
    ready_count: usize,
    /// Lower bound on the first nonzero word in `ready`.
    min_ready_word: usize,
    /// Every sleeping agent not in `ready`, by wake deadline.
    sleeping: Sleepers,
    /// Whether any agent sleeps until `DiscreteTime::MAX` (never wakes before
    /// `u64::MAX` overflow, kept out of `sleeping` so idle populations stay O(1)).
    has_eternal_sleeper: bool,
    /// When `asleep_cycles_metric` is active in sparse mode, the earliest tick
    /// not yet credited to each sleeping agent's `asleep_cycle_count`; empty
    /// when the metric is off.
    asleep_since: Vec<DiscreteTime>,
}

impl SparseSchedule {
    /// Rebuilds transient scheduling state, including changes made between runs.
    fn new<M>(
        agents: &[SimulationAgent<M>],
        now: DiscreteTime,
        asleep_cycles_metric: bool,
    ) -> Self {
        let words = agents.len().div_ceil(64);
        let mut schedule = Self {
            ready: vec![0; words],
            ready_count: 0,
            min_ready_word: words,
            sleeping: Sleepers::new(agents.len()),
            has_eternal_sleeper: false,
            asleep_since: if asleep_cycles_metric {
                vec![now; agents.len()]
            } else {
                Vec::new()
            },
        };

        for (handle, agent) in agents.iter().enumerate() {
            if let AgentMode::AsleepUntil { until, .. } = agent.state.mode {
                if until <= now {
                    schedule.set_ready(handle, true);
                } else {
                    schedule.sleep(handle, until, now);
                }
            } else if Self::runnable(&agent.state) {
                schedule.set_ready(handle, true);
            }
        }

        schedule
    }

    /// Reports whether a nonsleeping agent has a callback to execute.
    fn runnable<M>(state: &AgentState<M>) -> bool {
        state.mode == AgentMode::Proactive
            || (state.mode == AgentMode::Reactive && !state.queue.is_empty())
    }

    /// Changes membership without introducing duplicate visits.
    #[inline]
    fn set_ready(&mut self, handle: usize, ready: bool) {
        let word_idx = handle.div_euclid(64);
        let word = &mut self.ready[word_idx];
        let bit = 1 << handle.rem_euclid(64);
        if (*word & bit != 0) != ready {
            *word ^= bit;
            if ready {
                self.ready_count += 1;
                if word_idx < self.min_ready_word {
                    self.min_ready_word = word_idx;
                }
            } else {
                self.ready_count -= 1;
            }
        }
    }

    /// Defers an agent's next visit until `deadline`, which is after `now`.
    #[inline]
    fn sleep(&mut self, handle: usize, deadline: DiscreteTime, now: DiscreteTime) {
        self.set_ready(handle, false);
        if deadline == DiscreteTime::MAX {
            self.has_eternal_sleeper = true;
        } else {
            let agent = AgentId::from_handle(handle);
            self.sleeping.push(agent, deadline, now);
        }
    }

    /// Returns the earliest tick at or after `now` at which a scheduled agent
    /// can act.
    fn next_event(&self, now: DiscreteTime) -> Option<DiscreteTime> {
        if self.ready_count > 0 {
            return Some(now);
        }

        self.sleeping
            .next_deadline(now)
            .or_else(|| self.has_eternal_sleeper.then_some(DiscreteTime::MAX))
    }

    /// Credits pending asleep cycles up to `end_time` for all sleeping agents
    /// before leaving sparse mode or finishing a run.
    fn flush_asleep<M>(&self, end_time: DiscreteTime, agents: &mut [SimulationAgent<M>]) {
        if self.asleep_since.is_empty() {
            return;
        }
        for (agent, &since) in agents.iter_mut().zip(&self.asleep_since) {
            if let AgentMode::AsleepUntil { until, .. } = agent.state.mode {
                agent.metadata.asleep_cycle_count += until.min(end_time).saturating_sub(since);
            }
        }
    }

    /// Marks due agents ready; their state changes only at their ordered visit.
    fn wake(&mut self, time: DiscreteTime) {
        let Self {
            ready,
            ready_count,
            min_ready_word,
            sleeping,
            ..
        } = self;
        sleeping.pop_due(time, |agent| {
            let word = agent.index().div_euclid(64);
            ready[word] |= 1 << agent.index().rem_euclid(64);
            *min_ready_word = word.min(*min_ready_word);
            *ready_count += 1;
        });
    }
}

/// How a run chooses which agents to visit each tick.
enum Scheduler {
    /// Visits every agent every tick: the simulation is small, the run short,
    /// or a `Halt::When` predicate may observe `asleep_cycle_count` before
    /// every tick.
    DenseOnly,
    /// Visits every agent until activity falls below the low watermark.
    Dense,
    /// Visits only runnable agents until activity rises above the high
    /// watermark. Boxed so the dense loop keeps `Scheduler` register-sized.
    Sparse(Box<SparseSchedule>),
}

impl Scheduler {
    /// Starts sparse when a run that stops at `stop_at` may use a schedule at
    /// all.
    fn new<M>(
        agents: &[SimulationAgent<M>],
        now: DiscreteTime,
        stop_at: DiscreteTime,
        asleep_cycles_metric: bool,
        has_predicate_halt: bool,
    ) -> Self {
        // Few or small scans are cheaper than maintaining the schedule, and a
        // `Halt::When` predicate can inspect `asleep_cycle_count` before any
        // tick, so either keeps dense scans.
        if agents.len() > SPARSE_SCHEDULE_MIN_AGENTS
            && stop_at.saturating_sub(now) > SPARSE_SCHEDULE_MIN_TICKS
            && !(asleep_cycles_metric && has_predicate_halt)
        {
            Self::Sparse(Box::new(SparseSchedule::new(
                agents,
                now,
                asleep_cycles_metric,
            )))
        } else {
            Self::DenseOnly
        }
    }

    /// Returns the schedule while visits are sparse.
    #[inline]
    fn sparse_mut(&mut self) -> Option<&mut SparseSchedule> {
        match self {
            Self::Sparse(active) => Some(active),
            Self::Dense | Self::DenseOnly => None,
        }
    }

    /// Marks agents due at `time` ready, and switches to dense visits once
    /// [`dense_from`] of them are.
    #[inline]
    fn before_tick<M>(&mut self, time: DiscreteTime, agents: &mut [SimulationAgent<M>]) {
        if matches!(self, Self::Sparse(_)) {
            self.before_tick_sparse(time, agents);
        }
    }

    /// Outlined sparse wake-up and high-watermark transition so dense tick loops
    /// stay compact.
    #[inline(never)]
    fn before_tick_sparse<M>(&mut self, time: DiscreteTime, agents: &mut [SimulationAgent<M>]) {
        if let Self::Sparse(active) = self {
            active.wake(time);

            if active.ready_count >= dense_from(agents.len()) {
                active.flush_asleep(time, agents);
                *self = Self::Dense;
            }
        }
    }

    /// Switches back to sparse visits once fewer than [`sparse_below`] agents
    /// ran a callback. Separate low and high watermarks amortize rebuilding
    /// across busy and quiet phases instead of switching around one threshold.
    #[inline]
    fn after_tick<M>(
        &mut self,
        callbacks: usize,
        next_time: DiscreteTime,
        agents: &[SimulationAgent<M>],
        asleep_cycles_metric: bool,
    ) {
        if matches!(self, Self::Dense) && callbacks < sparse_below(agents.len()) {
            self.switch_to_sparse(next_time, agents, asleep_cycles_metric);
        }
    }

    /// Outlined rebuild of the sparse schedule when activity drops below the
    /// low watermark.
    #[inline(never)]
    fn switch_to_sparse<M>(
        &mut self,
        next_time: DiscreteTime,
        agents: &[SimulationAgent<M>],
        asleep_cycles_metric: bool,
    ) {
        *self = Self::Sparse(Box::new(SparseSchedule::new(
            agents,
            next_time,
            asleep_cycles_metric,
        )));
    }

    /// Flushes any deferred sparse asleep-cycle counts at the end of a run.
    fn finish<M>(&self, end_time: DiscreteTime, agents: &mut [SimulationAgent<M>]) {
        if let Self::Sparse(active) = self {
            active.flush_asleep(end_time, agents);
        }
    }
}

/// What a run does after a tick in which no agent ran a callback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct QuietTicks {
    /// Latest tick a run may jump to over quiet ticks (its halt or pause
    /// time), or `None` when a `Halt::When` predicate or the asleep metric
    /// observes every tick, so none may be skipped.
    skip_up_to: Option<DiscreteTime>,
    /// Whether the run ends once nothing can ever happen again. Only
    /// `Halt::Never` runs do: `When` predicates may depend on time.
    ends_when_idle: bool,
}

/// The step a run takes after a quiet tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AfterQuietTick {
    /// Nothing can ever happen again, so the run ends.
    Halt,
    /// Jump to this tick: the next at which anything happens, or the bound.
    JumpTo(DiscreteTime),
    /// Run the next tick, since every tick is observed.
    Step,
}

impl QuietTicks {
    /// Decides for a run that halts by `halt` and pauses at `until`.
    fn new<M>(halt: &Halt<M>, asleep_cycles_metric: bool, until: Option<DiscreteTime>) -> Self {
        let pause_at = until.unwrap_or(DiscreteTime::MAX);
        let skip_up_to = match (halt, asleep_cycles_metric) {
            (Halt::When(_), _) | (_, true) => None,
            (Halt::AtTime(time), false) => Some(pause_at.min(*time)),
            (Halt::Never, false) => Some(pause_at),
        };

        Self {
            skip_up_to,
            ends_when_idle: matches!(halt, Halt::Never),
        }
    }

    /// Whether the step after a quiet tick depends on when the next event is.
    const fn needs_next_event(self) -> bool {
        self.skip_up_to.is_some() || self.ends_when_idle
    }

    /// Decides the step after a quiet tick, given the next tick at which
    /// anything happens.
    fn after(self, next_event: Option<DiscreteTime>) -> AfterQuietTick {
        // Tick `u64::MAX` can never run, so an event then is unreachable.
        if self.ends_when_idle && next_event.is_none_or(|event| event == DiscreteTime::MAX) {
            return AfterQuietTick::Halt;
        }

        self.skip_up_to.map_or(AfterQuietTick::Step, |bound| {
            AfterQuietTick::JumpTo(next_event.map_or(bound, |event| event.min(bound)))
        })
    }
}

/// Why a simulation run stopped.
///
/// Returned by [`Simulation::run_until_yield`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunOutcome {
    /// The simulation's [`Halt`] condition held, or under [`Halt::Never`] no
    /// agent can ever act again.
    Halted,
    /// An agent sent [`AgentContext::send_halt_interrupt`] or triggered
    /// [`UnknownDestinationPolicy::Halt`].
    Interrupted(String),
    /// Reached the pause time passed to [`Simulation::run_until`] or
    /// [`Simulation::run_until_yield`] before the run ended.
    PausedAtTime,
    /// An agent called [`AgentContext::yield_control`], pausing between ticks
    /// so an external controller can inspect state, fork counterfactual
    /// rollouts, or inject an action before resuming.
    Yielded {
        /// Identity of the first agent that requested a yield in issue order.
        agent: AgentId,
        /// Tag supplied to [`AgentContext::yield_control`].
        tag: String,
    },
}

/// Early stop requested by buffered commands during a tick.
enum TickStop {
    /// First halt interrupt (or unknown-destination halt) in issue order.
    Interrupted(String),
    /// First yield request in issue order when no interrupt occurred.
    Yielded(AgentId, String),
}

/// Whether a run pauses at [`AgentContext::yield_control`] requests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Yields {
    /// Stop the run at the first yield, as [`Simulation::run_until_yield`] does.
    Pause,
    /// Discard yields, as [`Simulation::run`] and [`Simulation::run_until`] do.
    Ignore,
}

/// Records a consumed message to an active trace out of line.
#[cold]
#[inline(never)]
fn push_trace_consumed<M>(
    trace: &mut SimulationTrace,
    time: DiscreteTime,
    handle: usize,
    msg: &Message<M>,
    queue_depth: usize,
) {
    trace.push(
        time,
        AgentId::from_handle(handle),
        TraceEventKind::MessageConsumed {
            source: msg.source,
            queued_time: msg.queued_time,
            queue_depth,
        },
    );
}

/// Appends a [`TraceEventKind::MessageSent`] event when tracing is active.
#[cold]
#[inline(never)]
fn record_trace_sent<M>(
    trace: &mut Option<TraceRecorder<M>>,
    time: DiscreteTime,
    handle: usize,
    message: &Message<M>,
    arrival: DiscreteTime,
) {
    if let Some(recorder) = trace.as_mut().filter(|recorder| recorder.enabled) {
        let payload = recorder.format(&message.payload);
        recorder.trace.push(
            time,
            AgentId::from_handle(handle),
            TraceEventKind::MessageSent {
                destination: message.destination,
                arrival,
                payload,
            },
        );
    }
}

/// Reserves room in a small simulation's queue at its first message, so that
/// agents that never receive one allocate none.
#[cold]
#[inline(never)]
fn reserve_first_messages<M>(queue: &mut VecDeque<Message<M>>) {
    queue.reserve(SMALL_SIMULATION_HISTORY);
}

/// Returns the first agent in issue order that cancelled `timer` this tick,
/// given cancellations stably sorted by timer.
fn canceller_of(cancelled: &[(TimerId, AgentId)], timer: TimerId) -> Option<AgentId> {
    let first = cancelled.partition_point(|&(id, _)| id < timer);
    cancelled
        .get(first)
        .filter(|&&(id, _)| id == timer)
        .map(|&(_, canceller)| canceller)
}

/// Appends an event to an active trace out of line so untraced ticks stay
/// compact.
#[cold]
#[inline(never)]
fn push_trace_event(
    trace: &mut SimulationTrace,
    time: DiscreteTime,
    handle: usize,
    kind: TraceEventKind,
) {
    trace.push(time, AgentId::from_handle(handle), kind);
}

/// Checks whether `agent` can act at `tick.meta.time`, waking it when due and
/// counting an asleep cycle otherwise. Returns `None` when no callback runs.
#[allow(
    clippy::inline_always,
    reason = "per-agent hot path shared by dense and sparse tick loops"
)]
#[inline(always)]
fn check_or_wake_agent<M>(
    agent: &mut SimulationAgent<M>,
    handle: usize,
    tick: &mut Tick<'_, M>,
) -> Option<WakeMode> {
    match agent.state.mode {
        AgentMode::Proactive => Some(WakeMode::Proactive),
        AgentMode::Reactive => (!agent.state.queue.is_empty()).then_some(WakeMode::Reactive),
        AgentMode::AsleepUntil { until, then } => {
            if tick.meta.time < until {
                if tick.asleep_cycles_metric {
                    agent.metadata.asleep_cycle_count += 1;
                }
                return None;
            }
            agent.state.mode = then.into();
            if let Some(trace) = tick.trace.as_deref_mut() {
                push_trace_event(trace, tick.meta.time, handle, TraceEventKind::AgentWoke);
            }
            if then == WakeMode::Reactive && agent.state.queue.is_empty() {
                None
            } else {
                Some(then)
            }
        }
        AgentMode::Dead => None,
    }
}

/// Applies an optional sleep request to `agent` and records any trace event.
#[allow(clippy::inline_always, reason = "tail of per-agent callback hot path")]
#[inline(always)]
fn apply_requested_sleep<M>(
    agent: &mut SimulationAgent<M>,
    handle: usize,
    wake_mode: WakeMode,
    sleep_until: Option<DiscreteTime>,
    tick: &mut Tick<'_, M>,
) {
    if let Some(until) = sleep_until {
        if let Some(trace) = tick.trace.as_deref_mut() {
            // Even a sleep of zero ticks ends on the next tick.
            let until = until.max(tick.meta.time.saturating_add(1));
            push_trace_event(
                trace,
                tick.meta.time,
                handle,
                TraceEventKind::AgentSlept { until },
            );
        }
        agent.state.mode = AgentMode::AsleepUntil {
            until,
            then: wake_mode,
        };
    }
}

/// Runs callbacks for an awake, runnable agent and applies any requested sleep.
#[allow(
    clippy::inline_always,
    reason = "per-agent hot path shared by dense and sparse tick loops"
)]
#[inline(always)]
fn visit_awake_agent<M>(
    agent: &mut SimulationAgent<M>,
    peers: Option<&Peers<'_, M>>,
    handle: usize,
    wake_mode: WakeMode,
    tick: &mut Tick<'_, M>,
) -> (bool, Option<DiscreteTime>) {
    if agent.message_drain != MessageDrain::One {
        return visit_agent_multi_drain(agent, peers, handle, wake_mode, tick);
    }
    let proactive = wake_mode == WakeMode::Proactive;
    if agent.state.queue.is_empty() {
        let mut ctx = tick.context(&agent.state, &agent.name, peers, handle, 0, None);
        agent.agent.on_tick(&mut ctx);
        let requested_sleep = ctx.requested_sleep();
        apply_requested_sleep(agent, handle, wake_mode, requested_sleep, tick);
        return (true, requested_sleep);
    }

    let Some(msg) = agent.state.queue.pop_front() else {
        return (false, None);
    };
    if tick.queue_depth_metric {
        agent.record_queue_depth(tick.meta.time);
    }
    let mut ctx = tick.context(&agent.state, &agent.name, peers, handle, 0, None);
    agent.agent.on_message(&mut ctx, &msg);

    let requested_sleep = match ctx.message_processing_status {
        MessageProcessingStatus::InProgress => {
            let calls = ctx.calls;
            let requested_sleep = ctx.requested_sleep();
            agent.state.queue.push_front(msg);
            if tick.queue_depth_metric {
                // The message is back in the queue from the next tick on.
                agent.record_queue_depth(tick.meta.time.saturating_add(1));
            }

            if proactive {
                tick_with_message_in_progress(agent, peers, handle, calls, requested_sleep, tick)
            } else {
                requested_sleep
            }
        }
        MessageProcessingStatus::Done => {
            if proactive {
                agent.agent.on_tick(&mut ctx);
            }

            let requested_sleep = ctx.requested_sleep();

            if let Some(trace) = tick.trace.as_deref_mut() {
                push_trace_consumed(trace, tick.meta.time, handle, &msg, agent.state.queue.len());
            }
            agent.record_consumed(msg, tick.meta.time);

            requested_sleep
        }
    };
    apply_requested_sleep(agent, handle, wake_mode, requested_sleep, tick);
    (true, requested_sleep)
}

/// Runs `on_tick` for a proactive agent whose message stays in progress. The
/// context of `on_message` borrows the queue without that message, so `on_tick`
/// gets a new one that continues its `calls` and `requested_sleep`. Returns
/// the sleep then requested.
#[inline(never)]
fn tick_with_message_in_progress<M>(
    agent: &mut SimulationAgent<M>,
    peers: Option<&Peers<'_, M>>,
    handle: usize,
    calls: u64,
    requested_sleep: Option<DiscreteTime>,
    tick: &mut Tick<'_, M>,
) -> Option<DiscreteTime> {
    let mut ctx = tick.context(
        &agent.state,
        &agent.name,
        peers,
        handle,
        calls,
        requested_sleep,
    );
    agent.agent.on_tick(&mut ctx);

    ctx.requested_sleep()
}

/// Visits one agent in handle order: wakes it when due, runs its callback, and
/// applies the sleep it requested. Returns whether a callback ran and the
/// requested wake time.
///
/// Dense and sparse ticks share this body, so it must inline into both loops.
#[allow(
    clippy::inline_always,
    reason = "per-agent hot path shared by the dense and sparse tick loops"
)]
#[inline(always)]
fn visit_agent<M>(
    agent: &mut SimulationAgent<M>,
    peers: Option<&Peers<'_, M>>,
    handle: usize,
    tick: &mut Tick<'_, M>,
) -> (bool, Option<DiscreteTime>) {
    let Some(wake_mode) = check_or_wake_agent(agent, handle, tick) else {
        return (false, None);
    };
    visit_awake_agent(agent, peers, handle, wake_mode, tick)
}

/// Outlined visit path for agents configured with [`MessageDrain::UpTo`] or
/// [`MessageDrain::All`], keeping the default single-message loop compact.
#[inline(never)]
fn visit_agent_multi_drain<M>(
    agent: &mut SimulationAgent<M>,
    peers: Option<&Peers<'_, M>>,
    handle: usize,
    wake_mode: WakeMode,
    tick: &mut Tick<'_, M>,
) -> (bool, Option<DiscreteTime>) {
    let proactive = wake_mode == WakeMode::Proactive;
    if !proactive && agent.state.queue.is_empty() {
        return (false, None);
    }
    let limit = match agent.message_drain {
        MessageDrain::One => 1,
        MessageDrain::UpTo(max) => max.get(),
        MessageDrain::All => usize::MAX,
    };
    let mut requested_sleep_until: Option<DiscreteTime> = None;
    let mut calls = 0_u64;
    let mut handled = 0_usize;
    while handled < limit && requested_sleep_until.is_none() {
        let Some(msg) = agent.state.queue.pop_front() else {
            break;
        };
        if tick.queue_depth_metric {
            agent.record_queue_depth(tick.meta.time);
        }
        let mut ctx = tick.context(&agent.state, &agent.name, peers, handle, calls, None);
        agent.agent.on_message(&mut ctx, &msg);
        calls = ctx.calls;
        if ctx.sleep_requested {
            requested_sleep_until = Some(ctx.sleep_until);
        }
        let status = ctx.message_processing_status;
        match status {
            MessageProcessingStatus::InProgress => {
                agent.state.queue.push_front(msg);
                if tick.queue_depth_metric {
                    agent.record_queue_depth(tick.meta.time.saturating_add(1));
                }
                break;
            }
            MessageProcessingStatus::Done => {
                if let Some(trace) = tick.trace.as_deref_mut() {
                    push_trace_consumed(
                        trace,
                        tick.meta.time,
                        handle,
                        &msg,
                        agent.state.queue.len(),
                    );
                }
                agent.record_consumed(msg, tick.meta.time);
                handled += 1;
            }
        }
    }
    if proactive {
        let mut ctx = tick.context(
            &agent.state,
            &agent.name,
            peers,
            handle,
            calls,
            requested_sleep_until,
        );
        agent.agent.on_tick(&mut ctx);
        if ctx.sleep_requested {
            requested_sleep_until = Some(ctx.sleep_until);
        }
    }
    apply_requested_sleep(agent, handle, wake_mode, requested_sleep_until, tick);
    (true, requested_sleep_until)
}

impl<M> Simulation<M> {
    /// Starts configuring a simulation that stops according to `halt`.
    ///
    /// `M` is the type every message carries. When nothing else fixes it, as
    /// with only built-in agents, name it: `Simulation::<()>::builder(halt)`.
    pub const fn builder(halt: Halt<M>) -> SimulationBuilder<M> {
        SimulationBuilder {
            agent_initializers: Vec::new(),
            halt,
            starting_time: 0,
            queue_depth_metrics: false,
            asleep_cycles_metric: false,
            message_history: None,
            seed: MasterSeed::from_u64(0),
            unknown_destination_policy: UnknownDestinationPolicy::Drop,
            trace_enabled: false,
            trace_payload_formatter: None,
        }
    }

    /// Builds a validated simulation from a builder.
    fn try_new(parameters: SimulationBuilder<M>) -> Result<Self, SimulationError> {
        let initializers = &parameters.agent_initializers;
        if initializers.len() > MAX_AGENTS {
            return Err(SimulationError::TooManyAgents {
                count: initializers.len(),
            });
        }
        let agent_name_handle_map = if initializers.len() <= LINEAR_NAME_SCAN_LIMIT {
            for (i, agent_initializer) in initializers.iter().enumerate() {
                let name = &agent_initializer.options.name;
                if initializers[..i]
                    .iter()
                    .any(|earlier| earlier.options.name == *name)
                {
                    return Err(SimulationError::DuplicateAgentName(name.clone()));
                }
            }
            None
        } else {
            Some(Arc::new(NameIndex::try_from_initializers(initializers)?))
        };

        // Small simulations are often run by the thousand in experiments;
        // reserving queues and histories up front avoids repeated growth.
        let history_capacity = if initializers.len() <= LINEAR_NAME_SCAN_LIMIT {
            SMALL_SIMULATION_HISTORY
        } else {
            0
        };
        let message_history = parameters.message_history;
        let agents: Vec<SimulationAgent<M>> = parameters
            .agent_initializers
            .into_iter()
            .enumerate()
            .map(|(handle, agent_initializer)| {
                let mut queue = agent_initializer.options.initial_queue;
                for message in &mut queue {
                    message.destination = Some(AgentId::from_handle(handle));
                }

                // Most agents that start with messages receive more.
                if !queue.is_empty() {
                    queue.reserve(history_capacity);
                }

                SimulationAgent {
                    agent: agent_initializer.agent,
                    name: agent_initializer.options.name,
                    metadata: AgentMetadata::default(),
                    state: AgentState {
                        mode: agent_initializer.options.initial_mode,
                        queue,
                    },
                    history: message_history.map(|copy| MessageHistory {
                        consumed: Vec::with_capacity(history_capacity),
                        produced: Vec::with_capacity(history_capacity),
                        copy,
                    }),
                    message_drain: agent_initializer.options.message_drain,
                }
            })
            .collect();

        let trace = parameters.trace_enabled.then(|| {
            let names = agents.iter().map(|a| a.name.clone()).collect();
            TraceRecorder::new(names, parameters.trace_payload_formatter)
        });

        Ok(Self {
            mode: SimulationMode::Constructed,
            agents,
            halt: parameters.halt,
            time: parameters.starting_time,
            enable_queue_depth_metric: parameters.queue_depth_metrics,
            enable_agent_asleep_cycles_metric: parameters.asleep_cycles_metric,
            agent_name_handle_map,
            tick_state: TickState::new(parameters.seed),
            halt_reason: None,
            yield_point: None,
            unknown_destination_policy: parameters.unknown_destination_policy,
            unknown_destination_count: 0,
            trace,
        })
    }

    /// Returns the messages the agent named `name` consumed, or `None` if no
    /// agent has this name.
    ///
    /// # Panics
    ///
    /// Panics unless message history is on; see
    /// [`SimulationBuilder::message_history`].
    #[must_use]
    pub fn consumed_for_agent(&self, name: &str) -> Option<&[Message<M>]> {
        Some(self.find_by_name(name)?.consumed())
    }

    /// Returns the agent named `name`, or `None` if no agent has this name.
    ///
    /// Simulations of 8 agents or fewer scan linearly; larger ones use a hash
    /// lookup.
    #[must_use]
    #[inline]
    pub fn find_by_name(&self, name: &str) -> Option<&SimulationAgent<M>> {
        self.find_handle_by_name(name)
            .and_then(|handle| self.agents.get(handle))
    }

    /// Returns the identity of the agent named `name`, or `None` if no agent
    /// has this name.
    #[must_use]
    #[inline]
    pub fn agent_id(&self, name: &str) -> Option<AgentId> {
        self.find_handle_by_name(name).map(AgentId::from_handle)
    }

    /// Returns the agent with identity `id`, or `None` when `id` is out of
    /// range for this simulation.
    ///
    /// Identities are construction indices, so an `AgentId` from another
    /// simulation can refer to a different agent here.
    #[must_use]
    #[inline]
    pub fn agent(&self, id: AgentId) -> Option<&SimulationAgent<M>> {
        self.agents.get(id.index())
    }

    /// Returns a mutable reference to the agent with identity `id`, or `None`
    /// when `id` is out of range for this simulation.
    #[must_use]
    #[inline]
    pub fn agent_mut(&mut self, id: AgentId) -> Option<&mut SimulationAgent<M>> {
        self.agents.get_mut(id.index())
    }

    /// Returns a mutable reference to the agent named `name`, or `None` if no
    /// agent has this name.
    ///
    /// Callers may mutate behavior and [`SimulationAgent::state`] between runs;
    /// the routing name stays read-only.
    ///
    /// ```compile_fail
    /// use simul::Simulation;
    /// fn rename(simulation: &mut Simulation) {
    ///     simulation.find_by_name_mut("worker").unwrap().name = "renamed".into();
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub fn find_by_name_mut(&mut self, name: &str) -> Option<&mut SimulationAgent<M>> {
        let handle = self.find_handle_by_name(name)?;
        self.agents.get_mut(handle)
    }

    /// Returns the messages the agent named `name` sent, or `None` if no agent
    /// has this name.
    ///
    /// # Panics
    ///
    /// Panics unless message history is on; see
    /// [`SimulationBuilder::message_history`].
    #[must_use]
    pub fn produced_for_agent(&self, name: &str) -> Option<&[Message<M>]> {
        Some(self.find_by_name(name)?.produced())
    }

    /// Returns the agent's queue depth changes in time order, or `None` if no
    /// agent has this name. Empty unless queue depth metrics are enabled.
    #[must_use]
    pub fn queue_depth_metrics(&self, name: &str) -> Option<&[QueueDepthChange]> {
        Some(self.find_by_name(name)?.queue_depth_metrics())
    }

    /// Returns the number of ticks the agent named `name` spent asleep before
    /// its wake tick, or `None` if no agent has this name. Always `Some(0)`
    /// unless [`SimulationBuilder::asleep_cycles_metric`] is enabled.
    #[must_use]
    pub fn asleep_cycle_count(&self, name: &str) -> Option<DiscreteTime> {
        Some(self.find_by_name(name)?.asleep_cycle_count())
    }

    /// Returns messages sent with [`AgentContext::send_after`] that have not
    /// arrived yet, in arrival order (then send order). A run that halts leaves
    /// them in flight, and the next run delivers them.
    pub fn in_flight(&self) -> impl ExactSizeIterator<Item = &Message<M>> + DoubleEndedIterator {
        self.tick_state.in_flight.iter()
    }

    /// Cancels a pending delayed message scheduled with
    /// [`AgentContext::send_after`], returning `true` if it was still in flight
    /// and removed.
    pub fn cancel_timer(&mut self, timer: TimerId) -> bool {
        self.tick_state.in_flight.cancel(timer)
    }

    /// Returns whether `timer` is currently pending delivery in
    /// [`Self::in_flight`].
    #[must_use]
    pub fn is_timer_pending(&self, timer: TimerId) -> bool {
        self.tick_state.in_flight.contains(timer)
    }

    /// Returns the policy applied to messages addressed to an unknown agent
    /// name or out-of-range [`AgentId`].
    #[must_use]
    pub const fn unknown_destination_policy(&self) -> UnknownDestinationPolicy {
        self.unknown_destination_policy
    }

    /// Returns how many messages were addressed to an unknown agent name or
    /// out-of-range [`AgentId`].
    #[must_use]
    pub const fn unknown_destination_count(&self) -> u64 {
        self.unknown_destination_count
    }

    /// Enables structured lifecycle tracing from the current tick onward.
    ///
    /// Existing recorded events (if tracing was previously enabled and
    /// disabled) are preserved.
    pub fn enable_trace(&mut self) {
        if let Some(recorder) = &mut self.trace {
            recorder.enabled = true;
        } else {
            let names = self.agents.iter().map(|a| a.name.clone()).collect();
            self.trace = Some(TraceRecorder::new(names, None));
        }
    }

    /// Stops recording new trace events while keeping events recorded so far
    /// readable through [`Self::trace`] or [`Self::take_trace`].
    pub const fn disable_trace(&mut self) {
        if let Some(recorder) = &mut self.trace {
            recorder.enabled = false;
        }
    }

    /// Returns the recorded structured trace, or `None` if tracing was never
    /// enabled (or after [`Self::take_trace`]).
    #[must_use]
    pub const fn trace(&self) -> Option<&SimulationTrace> {
        match &self.trace {
            Some(recorder) => Some(&recorder.trace),
            None => None,
        }
    }

    /// Removes and returns the recorded structured trace, disabling further
    /// tracing until re-enabled.
    #[must_use]
    pub fn take_trace(&mut self) -> Option<SimulationTrace> {
        self.trace.take().map(|recorder| recorder.trace)
    }

    /// Runs the simulation until its halt condition holds or an agent sends a
    /// halt interrupt.
    ///
    /// [`AgentContext::yield_control`] requests do not stop this run; use
    /// [`Self::run_until_yield`] to pause at them.
    ///
    /// # Panics
    ///
    /// Panics if the simulation is [`SimulationMode::Failed`], before invoking
    /// tick callbacks if advancing time would exceed `u64::MAX`, and when an
    /// agent callback or the halt check panics. Any panic during the run
    /// leaves the simulation [`SimulationMode::Failed`].
    pub fn run(&mut self) {
        let _ = self.run_guarded(None, Yields::Ignore);
    }

    /// Runs like [`Self::run`], but pauses once the simulation time reaches
    /// `time`, without running that tick, as [`Halt::AtTime`] would.
    ///
    /// A paused simulation is [`SimulationMode::Paused`]; [`Self::run`] or
    /// another `run_until` continues it exactly as one uninterrupted run
    /// would, and quiet ticks are still skipped. If the halt condition or an
    /// interrupt ends the run first, the simulation is
    /// [`SimulationMode::Completed`] instead. A `time` at or before the current
    /// time runs no tick.
    ///
    /// Pausing at a decision tick and cloning gives one branch per
    /// alternative that shares the run so far. With equal seeds, a branch
    /// matches a run that took its alternative from the start when the
    /// alternatives act identically before the decision tick.
    ///
    /// ```
    /// use simul::agent::{Agent, AgentContext, AgentInitializer};
    /// use simul::{Halt, Simulation, SimulationMode};
    ///
    /// #[derive(Clone, Debug)]
    /// struct Counter {
    ///     step: u64,
    ///     total: u64,
    /// }
    ///
    /// impl Agent for Counter {
    ///     fn on_tick(&mut self, _ctx: &mut AgentContext) {
    ///         self.total += self.step;
    ///     }
    /// }
    ///
    /// let mut trunk = Simulation::builder(Halt::AtTime(10))
    ///     .agent(AgentInitializer::proactive("counter", Counter { step: 1, total: 0 }))
    ///     .build()?;
    /// trunk.run_until(4);
    /// assert_eq!(SimulationMode::Paused, trunk.mode());
    ///
    /// let mut branch = trunk.clone();
    /// branch
    ///     .find_by_name_mut("counter")
    ///     .and_then(|agent| agent.downcast_mut::<Counter>())
    ///     .expect("counter agent")
    ///     .step = 2;
    /// trunk.run();
    /// branch.run();
    ///
    /// let total = |sim: &Simulation| {
    ///     sim.find_by_name("counter")
    ///         .and_then(|agent| agent.downcast_ref::<Counter>())
    ///         .map(|counter| counter.total)
    /// };
    /// assert_eq!(Some(10), total(&trunk));
    /// assert_eq!(Some(16), total(&branch));
    /// # Ok::<(), simul::SimulationError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// As [`Self::run`].
    pub fn run_until(&mut self, time: DiscreteTime) {
        let _ = self.run_guarded(Some(time), Yields::Ignore);
    }

    /// Runs ticks until the simulation halts, hits an interrupt, reaches
    /// `max_time` (if `Some`), or pauses at an agent's
    /// [`AgentContext::yield_control`] decision point.
    ///
    /// When [`RunOutcome::Yielded`] is returned, the simulation is in
    /// [`SimulationMode::Paused`] at a clean between-tick boundary: callers may
    /// inspect observations, clone the simulation for counterfactual rollouts,
    /// mutate agent state or inject messages, and call `run_until_yield` again
    /// to resume deterministically.
    ///
    /// # Panics
    ///
    /// As [`Self::run`].
    pub fn run_until_yield(&mut self, max_time: Option<DiscreteTime>) -> RunOutcome {
        self.run_guarded(max_time, Yields::Pause)
    }

    /// Runs ticks until halted, interrupted, paused at `until`, or (with
    /// [`Yields::Pause`]) yielded by an agent, marking the simulation failed
    /// if anything panics.
    fn run_guarded(&mut self, until: Option<DiscreteTime>, yields: Yields) -> RunOutcome {
        assert!(
            self.mode != SimulationMode::Failed,
            "a simulation that panicked mid-tick cannot run again"
        );
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_ticks(until, yields)
        })) {
            Ok(outcome) => outcome,
            Err(payload) => {
                self.mode = SimulationMode::Failed;
                std::panic::resume_unwind(payload);
            }
        }
    }

    /// Returns whether the simulation is new, running, paused, completed, or
    /// failed.
    #[must_use]
    pub const fn mode(&self) -> SimulationMode {
        self.mode
    }

    /// Returns the reason passed to [`AgentContext::send_halt_interrupt`] by
    /// the first interrupt that ended the latest run, or `None` when the run
    /// ended by its [`Halt`] condition or paused.
    #[must_use]
    pub fn halt_reason(&self) -> Option<&str> {
        self.halt_reason.as_deref()
    }

    /// Returns the tag passed to [`AgentContext::yield_control`] when the
    /// latest run paused at a yield point, or `None` otherwise.
    #[must_use]
    pub fn yield_tag(&self) -> Option<&str> {
        self.yield_point.as_ref().map(|(_, tag)| tag.as_str())
    }

    /// Returns the identity of the agent that paused the latest run via
    /// [`AgentContext::yield_control`], or `None` otherwise.
    #[must_use]
    pub fn yielded_by(&self) -> Option<AgentId> {
        self.yield_point.as_ref().map(|(agent, _)| *agent)
    }

    /// Replaces the simulation's root seed for all subsequent
    /// [`AgentContext::rng`] calls without altering agents, queues, or time.
    ///
    /// Use this on a cloned, paused simulation to evaluate multiple stochastic
    /// future rollouts from one shared decision-point prefix.
    pub fn reseed(&mut self, seed: MasterSeed) {
        self.tick_state.agent_streams = AgentStreamCache::new(seed);
    }

    /// Evaluates each candidate action in `branches` from this paused snapshot:
    /// clones `self`, applies `patch(&mut branch, action)`, runs `branch.run()`,
    /// and collects `extract(&branch)`.
    ///
    /// Because agent random streams depend only on seed, name, and tick, each
    /// branch shares identical future noise with the others (Common Random
    /// Numbers) while executing the shared prefix only once.
    pub fn rollout_branches<B, O>(
        &self,
        branches: &[B],
        mut patch: impl FnMut(&mut Self, &B),
        mut extract: impl FnMut(&Self) -> O,
    ) -> Vec<O>
    where
        M: Clone,
    {
        let mut outcomes = Vec::with_capacity(branches.len());
        for action in branches {
            let mut branch = self.clone();
            patch(&mut branch, action);
            branch.run();
            outcomes.push(extract(&branch));
        }
        outcomes
    }

    /// Evaluates the halt condition against the current state.
    fn halt_reached(&self) -> bool {
        match &self.halt {
            Halt::AtTime(time) => self.time >= *time,
            Halt::Never => false,
            Halt::When(predicate) => predicate(self),
        }
    }

    /// Executes ticks until the halt condition, an interrupt, or a yield (with
    /// [`Yields::Pause`]) stops the run, or until the time reaches `until`.
    fn run_ticks(&mut self, until: Option<DiscreteTime>, yields: Yields) -> RunOutcome {
        self.mode = SimulationMode::Running;
        self.halt_reason = None;
        self.yield_point = None;
        let mut command_buffer: CommandBuffer<M> = CommandBuffer::new();
        if self.enable_queue_depth_metric {
            // Queues may have been edited between runs.
            let time = self.time;
            for agent in &mut self.agents {
                agent.record_queue_depth(time);
            }
        }
        let pause_at = until.unwrap_or(DiscreteTime::MAX);
        let (stop_at, has_predicate) = match &self.halt {
            Halt::AtTime(time) => ((*time).min(pause_at), false),
            Halt::Never => (pause_at, false),
            Halt::When(_) => (pause_at, true),
        };
        let mut scheduler = Scheduler::new(
            &self.agents,
            self.time,
            stop_at,
            self.enable_agent_asleep_cycles_metric,
            has_predicate,
        );
        let quiet_ticks =
            QuietTicks::new(&self.halt, self.enable_agent_asleep_cycles_metric, until);

        // The halt check comes first, so a run that both halts and reaches
        // `until` at one tick completes.
        // For non-predicate halts, one compare checks halt, pause, and u64::MAX
        // overflow together; `self.time < stop_at` guarantees `self.time + 1`
        // cannot overflow.
        let outcome = loop {
            if has_predicate && self.halt_reached() {
                break RunOutcome::Halted;
            }
            if self.time >= stop_at {
                if !has_predicate && self.halt_reached() {
                    break RunOutcome::Halted;
                }
                if until.is_some() {
                    break RunOutcome::PausedAtTime;
                }
                panic!("simulation time exceeds u64::MAX");
            }
            let next_time = self.time + 1;
            scheduler.before_tick(self.time, &mut self.agents);
            let callbacks = match scheduler.sparse_mut() {
                Some(active) => self.run_sparse_tick(&mut command_buffer, active),
                None => self.run_dense_tick(&mut command_buffer),
            };

            let stop =
                self.process_command_buffer(&mut command_buffer, scheduler.sparse_mut(), next_time);

            self.time = next_time;
            if let Some(stop) = stop {
                match *stop {
                    TickStop::Interrupted(reason) => break RunOutcome::Interrupted(reason),
                    TickStop::Yielded(agent, tag) if yields == Yields::Pause => {
                        break RunOutcome::Yielded { agent, tag };
                    }
                    TickStop::Yielded(..) => {}
                }
            }
            scheduler.after_tick(
                callbacks,
                self.time,
                &self.agents,
                self.enable_agent_asleep_cycles_metric,
            );

            // A tick without callbacks issued no commands, so state can change
            // again only when an agent becomes runnable or a delayed message
            // arrives.
            if callbacks == 0
                && quiet_ticks.needs_next_event()
                && self
                    .after_quiet_tick(&mut scheduler, quiet_ticks)
                    .is_break()
            {
                break RunOutcome::Halted;
            }
        };
        scheduler.finish(self.time, &mut self.agents);

        (self.mode, self.halt_reason, self.yield_point) = match &outcome {
            RunOutcome::Halted => (SimulationMode::Completed, None, None),
            RunOutcome::Interrupted(reason) => {
                (SimulationMode::Completed, Some(reason.clone()), None)
            }
            RunOutcome::PausedAtTime => (SimulationMode::Paused, None, None),
            RunOutcome::Yielded { agent, tag } => {
                (SimulationMode::Paused, None, Some((*agent, tag.clone())))
            }
        };
        outcome
    }

    /// Returns the earliest tick at or after the current one at which an
    /// agent can act or a delayed message arrives, or `None` if neither can
    /// ever happen.
    fn next_event(&self, scheduler: &Scheduler) -> Option<DiscreteTime> {
        let next_agent = match scheduler {
            Scheduler::Sparse(active) => active.next_event(self.time),
            Scheduler::Dense | Scheduler::DenseOnly => self.next_event_dense(self.time),
        };
        let in_flight = &self.tick_state.in_flight;
        let next_arrival = (!in_flight.is_empty()).then(|| in_flight.next_arrival());
        next_agent.into_iter().chain(next_arrival).min()
    }

    /// Takes the step after a tick without callbacks: jumps to the next tick
    /// at which anything happens within the halt or pause time and delivers
    /// what arrives then, or breaks once nothing can ever happen. Kept out of
    /// line, since busy runs never take it.
    #[inline(never)]
    fn after_quiet_tick(
        &mut self,
        scheduler: &mut Scheduler,
        quiet_ticks: QuietTicks,
    ) -> ControlFlow<()> {
        loop {
            match quiet_ticks.after(self.next_event(scheduler)) {
                AfterQuietTick::Halt => return ControlFlow::Break(()),
                AfterQuietTick::JumpTo(target) => self.time = self.time.max(target),
                AfterQuietTick::Step => return ControlFlow::Continue(()),
            }

            // An empty store reports `DiscreteTime::MAX`, which may be the
            // time.
            let in_flight = &self.tick_state.in_flight;

            if in_flight.is_empty() || in_flight.next_arrival() > self.time {
                return ControlFlow::Continue(());
            }

            // The arrival may wake no one and have been the last event.
            self.deliver_due(self.time, scheduler.sparse_mut());
        }
    }

    /// Borrows the agents mutably beside the inputs every visit shares.
    fn split_tick<'a>(
        &'a mut self,
        commands: &'a mut CommandBuffer<M>,
    ) -> (&'a mut [SimulationAgent<M>], Tick<'a, M>) {
        let agent_count = self.agents.len();
        let trace = self
            .trace
            .as_mut()
            .filter(|recorder| recorder.enabled)
            .map(|recorder| &mut recorder.trace);
        let tick = Tick {
            meta: TickMeta {
                time: self.time,
                agent_count,
                agent_name_handle_map: self.agent_name_handle_map.as_deref(),
            },
            scan_names: agent_count <= LINEAR_NAME_SCAN_LIMIT,
            queue_depth_metric: self.enable_queue_depth_metric,
            asleep_cycles_metric: self.enable_agent_asleep_cycles_metric,
            commands,
            state: &mut self.tick_state,
            trace,
        };
        (&mut self.agents, tick)
    }

    /// Visits every agent in handle order and returns how many callbacks ran.
    fn run_dense_tick(&mut self, commands: &mut CommandBuffer<M>) -> usize {
        let (agents, mut tick) = self.split_tick(commands);
        let mut callbacks = 0;
        if tick.scan_names {
            for handle in 0..agents.len() {
                let Some(wake_mode) = check_or_wake_agent(&mut agents[handle], handle, &mut tick)
                else {
                    continue;
                };
                let (before, rest) = agents.split_at_mut(handle);
                let Some((agent, after)) = rest.split_first_mut() else {
                    break;
                };
                let peers = (&*before, &*after);
                let (ran, _) = visit_awake_agent(agent, Some(&peers), handle, wake_mode, &mut tick);
                callbacks += usize::from(ran);
            }
        } else {
            for (handle, agent) in agents.iter_mut().enumerate() {
                let (ran, _) = visit_agent(agent, None, handle, &mut tick);
                callbacks += usize::from(ran);
            }
        }
        callbacks
    }

    /// Visits only scheduled agents in handle order, keeps the schedule in step,
    /// and returns how many callbacks ran. Kept out of line so the sparse path
    /// does not enlarge the dense loop in `run`.
    #[inline(never)]
    fn run_sparse_tick(
        &mut self,
        commands: &mut CommandBuffer<M>,
        schedule: &mut SparseSchedule,
    ) -> usize {
        let mut remaining = schedule.ready_count;
        if remaining == 0 {
            return 0;
        }
        let (agents, mut tick) = self.split_tick(commands);
        let next_time = tick.meta.time + 1;
        let track_asleep = !schedule.asleep_since.is_empty();
        let mut callbacks = 0;
        let mut word_idx = schedule.min_ready_word;
        let mut new_min_word = schedule.ready.len();
        while remaining > 0 && word_idx < schedule.ready.len() {
            let mut bits = schedule.ready[word_idx];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                remaining -= 1;
                let handle = word_idx * 64 + bit;
                let agent = &mut agents[handle];
                if track_asleep {
                    if let AgentMode::AsleepUntil { until, .. } = agent.state.mode {
                        agent.metadata.asleep_cycle_count +=
                            until.saturating_sub(schedule.asleep_since[handle]);
                    }
                }
                let (ran, requested_sleep_until) = visit_agent(agent, None, handle, &mut tick);
                callbacks += usize::from(ran);
                match requested_sleep_until {
                    Some(deadline) => {
                        if track_asleep {
                            schedule.asleep_since[handle] = next_time;
                        }
                        if deadline <= next_time {
                            // Wakes on the next tick: keep ready bit set to skip heap push/pop.
                            if word_idx < new_min_word {
                                new_min_word = word_idx;
                            }
                        } else {
                            schedule.sleep(handle, deadline, tick.meta.time);
                        }
                    }
                    None => {
                        if SparseSchedule::runnable(&agents[handle].state) {
                            if word_idx < new_min_word {
                                new_min_word = word_idx;
                            }
                        } else {
                            schedule.set_ready(handle, false);
                        }
                    }
                }
            }
            word_idx += 1;
        }
        schedule.min_ready_word = new_min_word;
        callbacks
    }

    /// Returns each agent's mean wait from queueing to completion over its
    /// consumed messages, keyed by agent name. Agents that consumed nothing
    /// are omitted. Needs no message history.
    #[must_use]
    pub fn calc_avg_wait_statistics(&self) -> NameStatistics<f64> {
        self.agents
            .iter()
            .filter_map(|agent| agent.avg_wait().map(|wait| (agent.name.clone(), wait)))
            .collect()
    }

    /// Calculates the statistics of queue lengths.
    /// Mostly useful for checking which agents still have queues of work after halting.
    #[must_use]
    pub fn calc_queue_len_statistics(&self) -> NameStatistics<usize> {
        self.name_statistics(|agent| agent.state.queue.len())
    }

    /// Counts the messages each agent consumed.
    #[must_use]
    pub fn calc_consumed_len_statistics(&self) -> NameStatistics<u64> {
        self.name_statistics(SimulationAgent::consumed_count)
    }

    /// Counts the messages each agent sent, delivered or not.
    #[must_use]
    pub fn calc_produced_len_statistics(&self) -> NameStatistics<u64> {
        self.name_statistics(SimulationAgent::produced_count)
    }

    /// Maps every agent's name to `value(agent)`.
    fn name_statistics<V>(&self, value: impl Fn(&SimulationAgent<M>) -> V) -> NameStatistics<V> {
        self.agents
            .iter()
            .map(|agent| (agent.name.clone(), value(agent)))
            .collect()
    }

    /// Returns the earliest tick at or after `now` at which some agent can act,
    /// scanning every agent.
    fn next_event_dense(&self, now: DiscreteTime) -> Option<DiscreteTime> {
        self.agents
            .iter()
            .filter_map(|agent| match agent.state.mode {
                AgentMode::Proactive => Some(now),
                AgentMode::Reactive => (!agent.state.queue.is_empty()).then_some(now),
                AgentMode::AsleepUntil { until, .. } => Some(until.max(now)),
                AgentMode::Dead => None,
            })
            .min()
    }

    /// Returns an agent handle by name, using a linear scan for small simulations.
    #[inline]
    fn find_handle_by_name(&self, name: &str) -> Option<usize> {
        if self.agents.len() <= LINEAR_NAME_SCAN_LIMIT {
            self.agents.iter().position(|agent| agent.name == name)
        } else {
            self.agent_name_handle_map
                .as_deref()
                .and_then(|index| index.get(name))
                .map(AgentId::index)
        }
    }

    /// Applies buffered Agent commands in the order they were issued, and
    /// returns the early stop requested by the first interrupt or yield, if any.
    #[inline]
    fn process_command_buffer(
        &mut self,
        command_buffer: &mut CommandBuffer<M>,
        mut schedule: Option<&mut SparseSchedule>,
        next_time: DiscreteTime,
    ) -> Option<Box<TickStop>> {
        if !command_buffer.specials.is_empty() {
            return self.process_command_buffer_with_specials(command_buffer, schedule, next_time);
        }

        // Delayed messages arriving next tick were sent in earlier ticks, so
        // they arrive ahead of this tick's sends.
        if self.tick_state.in_flight.next_arrival() <= next_time {
            self.deliver_due(next_time, schedule.as_deref_mut());
        }
        if command_buffer.sends.is_empty() {
            return None;
        }
        let time = self.time;
        let trace_active = self.trace_active();
        let mut interrupt: Option<String> = None;
        for send in command_buffer.sends.drain(..) {
            let message = Message::sent(time, send.sender, send.destination, send.payload);
            let handle = send.sender.index();
            self.agents[handle].record_produced(&message);

            if trace_active {
                record_trace_sent(&mut self.trace, time, handle, &message, next_time);
            }
            if let Some(destination) = message.destination {
                self.deliver(
                    destination,
                    message,
                    schedule.as_deref_mut(),
                    next_time,
                    trace_active,
                );
            } else if let Some(reason) = self.handle_unknown_destination(handle, time) {
                interrupt.get_or_insert(reason);
            }
        }
        interrupt.map(|reason| Box::new(TickStop::Interrupted(reason)))
    }

    /// Records and delivers one ordinary end-of-tick send from the special-command
    /// slow path.
    #[inline]
    fn apply_pending_send(
        &mut self,
        send: PendingSend<M>,
        time: DiscreteTime,
        next_time: DiscreteTime,
        schedule: Option<&mut SparseSchedule>,
        trace_active: bool,
        interrupt: &mut Option<String>,
    ) {
        let message = Message::sent(time, send.sender, send.destination, send.payload);
        let handle = send.sender.index();
        self.agents[handle].record_produced(&message);

        if trace_active {
            record_trace_sent(&mut self.trace, time, handle, &message, next_time);
        }
        if let Some(destination) = message.destination {
            self.deliver(destination, message, schedule, next_time, trace_active);
        } else if let Some(reason) = self.handle_unknown_destination(handle, time) {
            interrupt.get_or_insert(reason);
        }
    }

    /// Slow path when a tick buffered delayed sends, timer cancellations,
    /// yields, or halt interrupts; interleaves them with ordinary sends in
    /// exact issue order.
    #[inline(never)]
    fn process_command_buffer_with_specials(
        &mut self,
        command_buffer: &mut CommandBuffer<M>,
        mut schedule: Option<&mut SparseSchedule>,
        next_time: DiscreteTime,
    ) -> Option<Box<TickStop>> {
        let has_cancellations = std::mem::replace(&mut command_buffer.has_cancellations, false);
        let cancelled_next_tick = if has_cancellations {
            self.cancel_due_timers(&command_buffer.specials, next_time)
        } else {
            Vec::new()
        };

        if self.tick_state.in_flight.next_arrival() <= next_time {
            self.deliver_due(next_time, schedule.as_deref_mut());
        }
        let time = self.time;
        let trace_active = self.trace_active();
        let mut interrupt: Option<String> = None;
        let mut yield_point: Option<(AgentId, String)> = None;
        let mut sends = command_buffer.sends.drain(..);
        let mut sent_so_far = 0_usize;

        for (at_send, special) in command_buffer.specials.drain(..) {
            while sent_so_far < at_send {
                if let Some(send) = sends.next() {
                    self.apply_pending_send(
                        send,
                        time,
                        next_time,
                        schedule.as_deref_mut(),
                        trace_active,
                        &mut interrupt,
                    );
                }
                sent_so_far += 1;
            }
            match special {
                SpecialCommand::SendDelayed { sender, timer } => {
                    let handle = sender.index();
                    if timer.arrival == next_time {
                        let message = self.tick_state.in_flight.release(timer);
                        self.agents[handle].record_produced(&message);

                        if trace_active {
                            record_trace_sent(&mut self.trace, time, handle, &message, next_time);
                        }

                        if let Some(destination) = message.destination {
                            if let Some(canceller) = canceller_of(&cancelled_next_tick, timer) {
                                if trace_active {
                                    let kind = TraceEventKind::TimerCancelled { timer };
                                    self.record_trace(canceller, kind);
                                }
                            } else {
                                self.deliver(
                                    destination,
                                    message,
                                    schedule.as_deref_mut(),
                                    next_time,
                                    trace_active,
                                );
                            }
                        } else if let Some(reason) = self.handle_unknown_destination(handle, time) {
                            interrupt.get_or_insert(reason);
                        }
                    } else if let Some(reason) = self.hold_delayed(handle, timer, next_time) {
                        interrupt.get_or_insert(reason);
                    }
                }

                SpecialCommand::CancelTimer { sender, timer } => {
                    if timer.arrival > next_time && self.cancel_timer(timer) && trace_active {
                        self.record_trace(sender, TraceEventKind::TimerCancelled { timer });
                    }
                }

                SpecialCommand::YieldControl { sender, tag } => {
                    yield_point.get_or_insert((sender, tag));
                }

                SpecialCommand::HaltSimulation { sender, reason } => {
                    if trace_active {
                        let kind = TraceEventKind::HaltInterrupt {
                            reason: reason.clone(),
                        };
                        self.record_trace(sender, kind);
                    }
                    // The first interrupt in issue order ends the run.
                    interrupt.get_or_insert(reason);
                }
            }
        }
        for send in sends {
            self.apply_pending_send(
                send,
                time,
                next_time,
                schedule.as_deref_mut(),
                trace_active,
                &mut interrupt,
            );
        }
        interrupt.map_or_else(
            || yield_point.map(|(agent, tag)| Box::new(TickStop::Yielded(agent, tag))),
            |reason| Some(Box::new(TickStop::Interrupted(reason))),
        )
    }

    /// Returns whether structured tracing is currently recording events.
    #[inline]
    fn trace_active(&self) -> bool {
        self.trace.as_ref().is_some_and(|recorder| recorder.enabled)
    }

    /// Appends a [`TraceEventKind::MessageDelivered`] event when tracing is
    /// active.
    #[cold]
    #[inline(never)]
    fn record_trace_delivered(
        &mut self,
        visible_at: DiscreteTime,
        destination: AgentId,
        source: Option<AgentId>,
        queue_depth: usize,
    ) {
        if let Some(recorder) = self.trace.as_mut().filter(|r| r.enabled) {
            recorder.trace.push(
                visible_at,
                destination,
                TraceEventKind::MessageDelivered {
                    source,
                    queue_depth,
                },
            );
        }
    }

    /// Appends an event at the current tick when tracing is active.
    #[cold]
    #[inline(never)]
    fn record_trace(&mut self, agent: AgentId, kind: TraceEventKind) {
        if let Some(recorder) = self.trace.as_mut().filter(|r| r.enabled) {
            recorder.trace.push(self.time, agent, kind);
        }
    }

    /// Records an unknown-destination send and applies the configured policy.
    #[cold]
    #[inline(never)]
    fn handle_unknown_destination(
        &mut self,
        sender_handle: usize,
        tick: DiscreteTime,
    ) -> Option<String> {
        self.unknown_destination_count += 1;
        let policy = self.unknown_destination_policy;
        if policy == UnknownDestinationPolicy::Drop {
            return None;
        }
        let reason = format!(
            "unknown destination sent by '{}' at tick {tick}",
            self.agents[sender_handle].name
        );
        assert!(policy != UnknownDestinationPolicy::Panic, "{reason}");
        if self.trace_active() {
            let kind = TraceEventKind::HaltInterrupt {
                reason: reason.clone(),
            };
            self.record_trace(AgentId::from_handle(sender_handle), kind);
        }
        Some(reason)
    }

    /// Removes timers due at or before `next_time` that were cancelled during
    /// this tick, and returns the cancellations due at `next_time`, with their
    /// cancelling agents, sorted by timer. `delay == 1` sends of this tick are
    /// not yet in flight, so command draining suppresses and traces them.
    #[inline(never)]
    fn cancel_due_timers(
        &mut self,
        specials: &[(usize, SpecialCommand)],
        next_time: DiscreteTime,
    ) -> Vec<(TimerId, AgentId)> {
        let mut cancelled_next_tick = Vec::new();
        for (_, command) in specials {
            if let SpecialCommand::CancelTimer { sender, timer } = *command {
                if timer.arrival <= next_time {
                    if self.cancel_timer(timer) && self.trace_active() {
                        self.record_trace(sender, TraceEventKind::TimerCancelled { timer });
                    }
                    if timer.arrival == next_time {
                        cancelled_next_tick.push((timer, sender));
                    }
                }
            }
        }
        // Stable sort: the first cancellation in issue order is traced.
        cancelled_next_tick.sort_by_key(|&(timer, _)| timer);
        cancelled_next_tick
    }

    /// Counts a delayed message as sent by the agent at `handle` and puts it in
    /// flight until it arrives. Kept out of line so that it does not crowd the
    /// tick loop, which most simulations run without delayed sends.
    #[inline(never)]
    fn hold_delayed(
        &mut self,
        handle: usize,
        timer: TimerId,
        next_time: DiscreteTime,
    ) -> Option<String> {
        let trace_active = self.trace_active();
        let in_flight = &mut self.tick_state.in_flight;
        let message = in_flight.reserved(timer);
        self.agents[handle].record_produced(message);

        if trace_active {
            record_trace_sent(&mut self.trace, self.time, handle, message, timer.arrival);
        }
        if message.destination.is_some() {
            in_flight.schedule(timer, next_time);
            None
        } else {
            in_flight.release(timer);
            self.handle_unknown_destination(handle, self.time)
        }
    }

    /// Appends a message to its receiver's queue, visible from `visible_at`.
    #[inline]
    fn deliver(
        &mut self,
        destination: AgentId,
        message: Message<M>,
        schedule: Option<&mut SparseSchedule>,
        visible_at: DiscreteTime,
        trace_active: bool,
    ) {
        let source = message.source;
        let is_small = self.agents.len() <= LINEAR_NAME_SCAN_LIMIT;
        let receiver = &mut self.agents[destination.index()];

        if receiver.state.queue.capacity() == 0 && is_small {
            reserve_first_messages(&mut receiver.state.queue);
        }

        receiver.state.queue.push_back(message);
        if self.enable_queue_depth_metric {
            receiver.record_queue_depth(visible_at);
        }
        if let Some(active) = schedule {
            if receiver.state.mode == AgentMode::Reactive {
                active.set_ready(destination.index(), true);
            }
        }
        if trace_active {
            let depth = receiver.state.queue.len();
            self.record_trace_delivered(visible_at, destination, source, depth);
        }
    }

    /// Delivers delayed messages that arrive at or before `now`, in arrival
    /// order, then send order. Kept out of line so the tick loop only checks
    /// the cached arrival time when nothing is due.
    #[inline(never)]
    fn deliver_due(&mut self, now: DiscreteTime, mut schedule: Option<&mut SparseSchedule>) {
        let trace_active = self.trace_active();

        while let Some(message) = self.tick_state.in_flight.pop_due(now) {
            if let Some(destination) = message.destination {
                self.deliver(
                    destination,
                    message,
                    schedule.as_deref_mut(),
                    now,
                    trace_active,
                );
            }
        }
    }

    /// Returns the first agent in construction order matching `predicate`, or
    /// `None` if no agent matches.
    #[must_use]
    pub fn find_agent<P>(&self, mut predicate: P) -> Option<&SimulationAgent<M>>
    where
        P: FnMut(&SimulationAgent<M>) -> bool,
    {
        self.agents.iter().find(|agent| predicate(agent))
    }

    /// Returns `true` if every agent matches `predicate` (vacuously `true` when
    /// there are no agents).
    #[must_use]
    pub fn all_agents<P>(&self, predicate: P) -> bool
    where
        P: FnMut(&SimulationAgent<M>) -> bool,
    {
        self.agents.iter().all(predicate)
    }

    /// Returns a slice of the Agents in the Simulation.
    #[must_use]
    pub fn agents(&self) -> &[SimulationAgent<M>] {
        &self.agents
    }

    /// Returns the simulation's current tick.
    ///
    /// Starts at [`SimulationBuilder::starting_time`] and advances after each
    /// tick (or jumps over quiet ticks). After [`Self::run`] or
    /// [`Self::run_until`], this is the first tick that has not been executed.
    #[must_use]
    pub const fn time(&self) -> DiscreteTime {
        self.time
    }
}

impl<M: std::fmt::Debug> Simulation<M> {
    /// Enables structured lifecycle tracing from the current tick onward,
    /// recording a `Debug` summary of each sent message payload.
    pub fn enable_trace_with_payloads(&mut self) {
        self.enable_trace();
        if let Some(recorder) = &mut self.trace {
            recorder.format_payload = Some(debug_format_payload::<M>);
        }
    }
}

/// Evaluates counterfactual `branches` forked from a shared paused or yielded
/// `trunk` simulation across `schedule` replications using Common Random
/// Numbers (`CRN`).
///
/// Each branch index `i` is assigned a [`CandidateId`] with integer value
/// `i as u64`. For
/// every `(branch, replication)` pair, this clones `trunk`, reseeds it with
/// that replication's common-random `simul::Simulation` seed (so all branches
/// experience identical stochastic futures on each replication), applies
/// `patch(&mut branch, action)`, runs `branch.run()`, and returns
/// `evaluate(&branch)`.
///
/// The returned [`TrialRecord`]s are directly compatible with
/// [`aggregate_scalar`](experiment::aggregate_scalar),
/// [`aggregate_quantiles`](experiment::aggregate_quantiles),
/// [`compare_paired_candidates`](experiment::compare_paired_candidates), and
/// [`ParetoArchive`](experiment::ParetoArchive).
///
/// # Errors
///
/// Returns [`RunError`] if serial execution encounters a batch limit,
/// allocation error, or evaluator panic.
pub fn evaluate_branch_replications<M, B, O, E>(
    trunk: &Simulation<M>,
    master_seed: MasterSeed,
    schedule: FixedReplications,
    branches: &[B],
    patch: impl Fn(&mut Simulation<M>, &B),
    evaluate: impl Fn(&Simulation<M>) -> Result<O, E>,
) -> Result<Vec<TrialRecord<O, E>>, RunError>
where
    M: Clone,
{
    let trials = branches.iter().enumerate().flat_map(|(index, action)| {
        let candidate = CandidateId::new(u64::try_from(index).unwrap_or(u64::MAX));
        schedule.trials(candidate, action)
    });
    // Every branch gets a new seed, so copy no streams derived from the old
    // one.
    let mut trunk = trunk.clone();
    trunk.reseed(master_seed);

    experiment::run_serial(master_seed, trials, |&action, ctx| {
        let mut branch = trunk.clone();
        let future_seed = ctx.common_seed(TrialStream::TrialNoise, "simul::Simulation");
        branch.reseed(MasterSeed::new(future_seed.bytes()));
        patch(&mut branch, action);
        branch.run();
        evaluate(&branch)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent::{periodic_consumer, periodic_producer};

    #[test]
    fn basic_periodic_test() {
        let mut simulation = Simulation::<()>::builder(Halt::AtTime(5))
            .agents([
                periodic_producer("producer", 1, "consumer"),
                periodic_consumer("consumer", 1),
            ])
            .build()
            .unwrap_or_else(|error| panic!("{error}"));
        simulation.run();
        let produced_stats = simulation.calc_produced_len_statistics();
        assert_eq!(produced_stats.get("producer"), Some(&5));
        assert_eq!(produced_stats.get("consumer"), Some(&0));

        let consumed_stats = simulation.calc_consumed_len_statistics();
        assert_eq!(consumed_stats.get("producer"), Some(&0));
        assert_eq!(consumed_stats.get("consumer"), Some(&4));
    }

    #[test]
    fn sleeping_reactive_agent_preserves_messages_until_wakeup() {
        let consumer = periodic_consumer("consumer", 1).asleep_until(3);
        let mut simulation = Simulation::<()>::builder(Halt::AtTime(5))
            .agents([periodic_producer("producer", 1, "consumer"), consumer])
            .build()
            .unwrap_or_else(|error| panic!("{error}"));

        simulation.run();

        assert_eq!(
            simulation.calc_produced_len_statistics().get("producer"),
            Some(&5)
        );
        assert_eq!(
            simulation.calc_consumed_len_statistics().get("consumer"),
            Some(&2)
        );
        assert_eq!(
            simulation.calc_queue_len_statistics().get("consumer"),
            Some(&3)
        );
    }

    #[test]
    fn rejects_duplicate_agent_names() {
        for count in [2, 8, 9] {
            let mut agent_initializers: Vec<AgentInitializer> = (1..count)
                .map(|i| periodic_consumer(format!("worker-{i}"), 1))
                .collect();
            agent_initializers.push(periodic_consumer("worker-1", 2));
            let result = Simulation::builder(Halt::AtTime(0))
                .agents(agent_initializers)
                .build();

            assert!(
                matches!(&result, Err(SimulationError::DuplicateAgentName(name)) if name == "worker-1"),
                "{count} agents: {result:?}"
            );
        }
    }
}
