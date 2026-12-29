`simul` is a Rust library for discrete-event simulations of real-world
problems and for deterministic, seeded experiments.

In a simulation, agents send each other messages, and each agent reads its
messages from its own FIFO queue. Time advances in integer ticks, and the
engine can skip ticks in which no agent acts. The `experiment` module runs
typed, seeded trials and searches over candidate spaces that you define.

Use cases:
- [Discrete-event simulation](https://en.wikipedia.org/wiki/Discrete-event_simulation)
- [Complex adaptive systems](https://authors.library.caltech.edu/60491/1/MGM%20113.pdf)
- [Random search](https://en.wikipedia.org/wiki/Random_search)
- [Job-shop scheduling](https://en.wikipedia.org/wiki/Job-shop_scheduling)
- [Birth-death processes](https://en.wikipedia.org/wiki/Birth%E2%80%93death_process)
- [Computer experiments](https://en.wikipedia.org/wiki/Computer_experiment)
- Other: simulating logistics, operations research problems, running experiments
  to approximate a global optimum, simulating queueing systems, distributed
  systems, performance engineering/analysis, and so on.

# Usage

> **Warning**
>
> Experimental and unstable. Almost all APIs are expected to change.

- For some examples, see the `examples` subdirectory.
- For ideas not yet implemented, see [`examples/CANDIDATES.md`](./examples/CANDIDATES.md).
- For agents with their own state, implement `Agent` for your type and add it
  with `AgentInitializer::reactive` or `AgentInitializer::proactive`; see
  [Custom agents](#custom-agents).
- To compare configurations over many seeded runs, see
  [Typed experiments](#typed-experiments).

## Basic usage

``` toml
[dependencies]
simul = "0.7.0"
```

``` rust
use simul::agent::{periodic_consumer, periodic_producer};
use simul::{Halt, Simulation, SimulationError};

/// A minimal simulation: a producer that outpaces its consumer.
fn main() -> Result<(), SimulationError> {
    // Runs a simulation with a producer that produces work at every tick of
    // discrete time (period=1), and a consumer that cannot keep up (can only
    // process that work every second tick).
    //
    // The halt condition tells the simulation when it is finished: here,
    // "when the simulation is 10 ticks old, we're done." The messages carry
    // no payload, so their type is `()`.
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(10))
        // We pass in two agents:
        //   `producer`: produces a message to the consumer every tick
        //   `consumer`: consumes w/ no side effects every second tick
        // Your own agent types go here too; see Custom agents below.
        .agents([
            periodic_producer("producer", 1, "consumer"),
            periodic_consumer("consumer", 2),
        ])
        .build()?;

    // `run` returns once the halt condition holds.
    simulation.run();

    // After the run, each agent keeps its state and message counts.
    simulation
        .agents()
        .iter()
        .for_each(|agent| println!("{agent:#?}"));
    Ok(())
}
```

## Custom agents

Implement `Agent<M>` for your own types, where `M` is the simulation's message
type. `AgentInitializer::reactive(name, agent)` runs an agent only when it has
messages; `AgentInitializer::proactive(name, agent)` also calls its `on_tick`
every tick it is awake. `.asleep_until(t)` starts an agent asleep until tick
`t`, and `.initial_queue(messages)` gives it messages before the first tick.

``` rust
use simul::agent::{Agent, AgentContext, AgentInitializer};
use simul::message::Message;
use simul::{Halt, Simulation, SimulationError};

/// Everything the agents say to each other.
#[derive(Clone, Copy, Debug)]
enum Drink {
    Coffee,
    Tea,
}

/// Orders a drink every 3 ticks.
#[derive(Clone, Debug)]
struct Customer;

impl Agent<Drink> for Customer {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, Drink>) {
        // Draws come from the simulation seed, so equal seeds give equal runs.
        let drink = if ctx.rng().uniform_f64() < 0.5 {
            Drink::Coffee
        } else {
            Drink::Tea
        };
        ctx.send("barista", drink);
        ctx.sleep_for(3);
    }
}

/// Serves each order, then rests for as long as the drink takes.
#[derive(Clone, Debug, Default)]
struct Barista {
    coffees: u32,
    teas: u32,
}

impl Agent<Drink> for Barista {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, Drink>, order: &Message<Drink>) {
        match order.payload {
            Drink::Coffee => {
                self.coffees += 1;
                ctx.sleep_for(2);
            }
            Drink::Tea => {
                self.teas += 1;
                ctx.sleep_for(1);
            }
        }
    }
}

fn main() -> Result<(), SimulationError> {
    let mut simulation = Simulation::builder(Halt::AtTime(30))
        .agents([
            AgentInitializer::proactive("customer", Customer),
            AgentInitializer::reactive("barista", Barista::default()),
        ])
        .build()?;
    simulation.run();

    // Results stay in the agents; read the barista back as its own type.
    let barista = simulation
        .find_by_name("barista")
        .and_then(|agent| agent.downcast_ref::<Barista>())
        .expect("the barista is a Barista");
    assert_eq!(10, barista.coffees + barista.teas);
    Ok(())
}
```

## Concepts

A simulation is a collection of agents that interact by sending each other
messages. Messages are typed: a simulation picks one message type `M`, usually
an enum of everything its agents say to each other. Every agent implements
`Agent<M>` and sends `M` values with `ctx.send(target, payload)`, so handlers
match on `message.payload` instead of decoding bytes. `()` is the default for
simulations whose messages carry nothing; name it with
`Simulation::<()>::builder(..)` when only built-in agents are present, since
they work with any `M` (producers send `M::default()`). Sending moves a payload
into the receiver's queue without cloning it; to share data, make `M = Arc<T>`.
Recording message history needs `M: Clone`; running does not.

- The simulation keeps a discrete time (`u64`) that advances one tick at a
  time. It jumps over ticks in which no agent can act unless a `Halt::when`
  predicate or the asleep-cycle metric must observe every tick; see
  [Scheduling](#scheduling).
- You define what an agent does in `on_message` and `on_tick`. Each tick, an
  awake agent with queued messages handles the oldest one in `on_message`; an
  agent added with `AgentInitializer::proactive` then also gets `on_tick`.
- Each agent must have a unique name. Each also has an `AgentId`: its position,
  counting from 0, in the order it was added to the builder.
- An agent sends messages through the `ctx: &mut AgentContext<'_, M>` passed
  into `on_tick` and `on_message`. `ctx.send(name, payload)` resolves a name;
  `ctx.send_to(id, payload)` skips the lookup, and `ctx.agent_id(name)`
  resolves a peer once for reuse.
- `ctx.send_after(delay, id, payload)` makes a message visible from tick
  `ctx.time() + delay`; `send_after(1, ..)` is an ordinary send, and a `delay`
  of 0 panics. It returns a `TimerId` that `ctx.cancel_timer(timer)` (or
  `Simulation::cancel_timer`) cancels before arrival. Use it for latency and,
  sent to `ctx.id()`, for timeouts: an agent waiting on a timer stays idle
  instead of polling every tick, so quiet ticks are still skipped. Messages that
  have not arrived when a run halts stay in `Simulation::in_flight` for the next
  run.
- By default, awake agents handle at most one queued message per tick; opt into
  burst processing per agent with `AgentInitializer::drain_messages(MessageDrain::UpTo(..))`
  or `.drain_all_messages()`.
- Randomness comes from `ctx.rng()`. Each call returns a stream keyed by the
  simulation's seed, the agent's name, the tick, and how many times the agent
  has called `rng()` in that tick. Equal seeds therefore give equal draws, and
  adding or reordering other agents does not change an agent's draws; runs
  repeat exactly as long as agents take randomness only from `ctx.rng()`. Each
  call seeks a fresh ChaCha12 stream, so keep it for several draws.
- `ctx.sleep_for(ticks)` puts an agent to sleep; it wakes as reactive or
  proactive, whichever it was before.
- To keep an unfinished message at the front of its queue for its next visit,
  an agent calls `ctx.set_processing_status(MessageProcessingStatus::InProgress)`;
  the default, `Done`, consumes the message.
- `Simulation::builder(halt)` also takes `.seed(..)`, `.starting_time(..)`,
  `.trial(..)`, `.message_history(..)`, `.queue_depth_metrics(..)`,
  `.asleep_cycles_metric(..)`, `.unknown_destination_policy(..)`
  (`UnknownDestinationPolicy::{Drop, Halt, Panic}`; `Drop` by default), and
  `.trace(..)` / `.trace_with_payloads(..)`; `build()` returns an error for
  duplicate names.
- Built-in agents send `M::default()` or consume with no side effects:
  `periodic_producer`, `periodic_consumer`, and `geometric_producer` /
  `geometric_consumer`, whose gaps are memoryless with a given mean (at least
  one tick).

## Running, pausing, and branching

The simulation calls `on_tick` and `on_message`, delivers messages, tracks
metrics, advances time, and decides when to halt. A `Simulation` is finished
when its `Halt` condition holds (`Halt::AtTime(t)`, `Halt::Never`, or
`Halt::when(predicate)`), or after the tick in which an agent calls
`ctx.send_halt_interrupt(reason)`; `Simulation::halt_reason()` returns that
reason. A `Halt::Never` run also ends once no agent can ever act again. If a
callback panics, the simulation becomes `SimulationMode::Failed` and refuses to
run again; `Simulation::mode()` reports whether it is constructed, running,
paused, completed, or failed.

You can pause a run and resume it later. `simulation.run_until(t)` pauses once
the time reaches tick `t`, without running it, unless the run ends first;
`simulation.run_until_yield(max_time)` also pauses at any agent's
`ctx.yield_control(tag)` decision point, so an external controller, such as a
reinforcement-learning policy or a language model, can choose the next step;
`run()` and `run_until` ignore yield points. `run()`, `run_until`, or
`run_until_yield` then continues exactly as one uninterrupted run would, still
skipping quiet ticks.

A paused `Simulation` is a complete snapshot, so you can clone it to branch. To
compare alternatives that differ only from a decision tick, run once to that
tick, clone per alternative, change each clone through `find_by_name_mut(name)`
and `downcast_mut::<YourAgent>()`, and run the clones on. Agent draws do not
depend on other agents or on how a run is split, so when the alternatives act
identically before the decision tick, each branch matches a run that took its
alternative from the start, while the shared prefix runs once. Branches share
nothing unless agents hold shared handles such as `Rc` or `Arc` to outside
state. `Simulation::rollout_branches` automates this, and the free function
`simul::evaluate_branch_replications` also reseeds each branch per replication
so that all branches see the same future random draws.

## Tracing

For post-mortem debugging of rare tail failures, `simul::trace` records
structured lifecycle events into a `SimulationTrace`. Turn it on with the
builder's `.trace(true)`, or from the current tick with
`Simulation::enable_trace` / `enable_trace_with_payloads`, and export it as
JSONL (`to_jsonl`) or Perfetto Chrome Trace JSON (`to_perfetto_json`). To
inspect a failure near tick `target` without tracing the whole run, pass the
simulation and `ReplayWindow::before(target, lookback)` to
`trace::forensic_replay` (or `forensic_replay_trial` for an experiment trial):
it runs untraced to tick `target - lookback` and records only the window after
it.

## Messages and metrics

Messages identify agents by `AgentId`. `source` is the sender, or `None` for a
message supplied in an initial queue. `destination` is the addressed agent;
initial-queue messages are addressed to their owner. A message sent to a target
that matches no agent has `destination: None` and is counted but not
delivered. `Simulation::agent(id)` and `Simulation::agent_id(name)` translate
between identities and agents. Create initial messages with
`Message::new(time, payload)`, not struct literals.

Every agent counts the messages it consumed and produced
(`SimulationAgent::consumed_count`, `produced_count`) and their total wait, so
the `calc_*_statistics` methods and halt conditions on counts need nothing
else. To keep the messages themselves, build with `.message_history(true)`;
`SimulationAgent::consumed` and `produced` then return them in order. History
is off by default because it holds every message for the whole run, and the
history accessors panic when it is off rather than look empty.

Keep results in the agents themselves. After a run,
`simulation.find_by_name("door").and_then(|agent| agent.downcast_ref::<Door>())`
returns the agent as its own type, or `None` for any other type, so there is no
need to share `Rc<Cell<_>>` or locks with agents to get answers out.

With `queue_depth_metrics(true)`, each agent records `QueueDepthChange`s:
the tick from which its queue depth changed, and the new depth.

## Scheduling

With `Halt::AtTime` or `Halt::Never` and no asleep-cycle metric, the engine
jumps over ticks in which no agent can act, to the next wake-up, delayed
arrival, or the halt time; `Halt::when` predicates see every tick, so they keep
every tick. Simulations with more than 16 agents use an ordered ready bitmap
and a timing wheel of wake-ups while less than about a third of the agents are
active, and scan every agent when more are. Smaller simulations, runs of one or
two ticks, and runs that combine the asleep-cycle metric with a `Halt::when`
predicate keep dense scans. Callback order, end-of-tick delivery, and halt
checks match dense scans either way.

## Typed experiments

The `experiment` module compares *candidates*: the inputs you want to choose
between, such as a consumer period or a pool size. Each candidate runs several
*replications*, and one replication of one candidate is a *trial*. A runner
evaluates a batch of trials with your evaluator and returns one record per
trial; you then aggregate the records per candidate and compare them. The
module is independent of the agent engine: an evaluator can run a `Simulation`
or any other computation.

- Schedule explicit `TrialSpec` values with `CandidateId` and `ReplicationId`.
  `run_serial_bounded` rejects duplicate identities and oversized batches before
  evaluation, and returns records ordered by `TrialId`.
  Batch independent candidates in one runner call. Pass `&candidate` to
  `FixedReplications::trials` to share large inputs without cloning their contents.
- To replay a trial exactly, retain its `ReplayKey` (or its parts, for
  `ReplayKey::new`), the candidate inputs, and the evaluator configuration;
  seeds derive from the frozen V1 keyed
  BLAKE3/ChaCha12 protocol. Named common-random-number (CRN) streams give the
  candidates in one common-random group the same noise in each replication, so
  differences between candidates do not come from luck;
  `TrialStream::ValidationHoldout` separates validation noise.
- With the `parallel` Cargo feature, `run_parallel` evaluates a batch on a
  dedicated, bounded Rayon pool and returns records in canonical order whatever
  the worker count. Results are also independent of the worker count when
  evaluators use only their inputs, context, immutable configuration, and
  scratch that does not affect results. Each worker owns one mutable workspace,
  built on the caller thread by a factory of type `FnMut() -> Result<W, WE>`.
  Storage and the pool are prepared before any factory runs, and evaluation
  starts only after every factory succeeds. Requested workers are capped by work
  and available parallelism. Workers claim small contiguous chunks of the batch
  until none remain, so uneven trial costs leave workers idle less often; one
  very long trial still bounds the batch. An evaluator panic is reported as the
  lowest panicking trial, whatever the schedule.
- For repeated parallel batches, construct `ParallelExecutor::new(config)` once
  and call `executor.run(seed, trials, init_worker, evaluate)`. Worker capacity
  is fixed at construction; each batch initializes fresh workspaces on its
  caller thread. Empty batches invoke no callbacks, and failed batches do not
  invalidate the executor. Every batch pays to initialize workspaces and
  dispatch work, so prefer serial execution when individual batches are very
  cheap.
- Setup failures are run-level errors; evaluator `Err` values remain ordered
  trial records. With unwinding enabled, callback panics discard partial output
  and return a run-level error without retries. This does not roll back callback
  side effects, and cannot catch panics in `panic = "abort"` builds.
- `aggregate_scalar`, `aggregate_bernoulli`, and `aggregate_quantiles` apply
  explicit failure policies. Unrepresentable scalar arithmetic returns
  `ArithmeticOverflow`, never a successful non-finite summary. `QuantileSummary`
  computes exact empirical percentiles (`median`, `p90`, `p95`, `p99`, `p999`)
  and upper/lower conditional value at risk (`CVaR`, the mean of the worst
  tail) with tail-risk selection policies. `compare_paired_scalar` and
  `compare_paired_candidates` reduce matched replications
  (`challenger - baseline`) with two-sided 95% Student-t confidence intervals
  (`ci_95()`) and `variance_reduction_ratio()`, which measures how much CRN
  pairing reduced the variance of the difference.
- `search::SeededRandomSearch` provides tokenized ask/tell search, while
  `search::sample_latin_hypercube`, `search::sample_sobol`, and
  `search::sample_sobol_scrambled` provide space-filling design-of-experiments
  sweeps; the Sobol samplers support up to 32 dimensions. `CrossEntropyOptimizer`,
  `MixedCrossEntropyOptimizer` (continuous, circular, integer, and categorical
  dimensions), `ParetoArchive` (with crowding distances and exact 2D
  hypervolume), and `simulated_annealing_search_with_rng` are further
  engine-independent optimizers. With noisy trials, aggregate several
  replications inside the objective so the optimizer does not rank a lucky
  single run.
- To evaluate a `Simulation` in a trial, build it with
  `Simulation::builder(..).trial(context)`. Its seed comes from the trial's
  CRN stream, so candidates in one common-random group share their agents'
  draws replication by replication; agent streams are keyed by name, so the
  pairing survives candidates that add or reorder agents.
  `TrialContext::from_replay_key` reconstructs a trial from any retained
  `ReplayKey`.

See `examples/simple_experiment.rs`, `examples/retry_storm.rs`, and
[`examples/connection_pool/`](./examples/connection_pool/README.md) for complete
typed experiments, and [`python/`](https://github.com/jmqd/simul/tree/main/python)
in the repository for optional Python (`PyO3`) bindings.

# Contributing

Issues, bugs, and features are tracked in
[TODO.org](https://github.com/jmqd/simul/blob/main/TODO.org).
