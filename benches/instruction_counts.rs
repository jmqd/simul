//! Deterministic instruction-count workloads for comparing two builds.
//!
//! Each workload runs one public hot path a fixed number of times inside the
//! measured region and digests its outputs into a fingerprint, so a build that
//! retires fewer instructions but computes different results is caught. On
//! macOS the counters come from `proc_pid_rusage`; elsewhere only wall time and
//! fingerprints are reported.
//!
//! ```text
//! cargo bench --bench instruction_counts -- [--reps N] [--filter SUBSTRING] [--json]
//! ```
//!
//! Without `--bench`, as under `cargo test --all-targets`, every workload runs
//! once as a smoke test.
#![allow(
    clippy::missing_docs_in_private_items,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use simul::agent::{
    Agent, AgentContext, AgentId, AgentInitializer, MessageProcessingStatus, TimerId,
    geometric_consumer, geometric_producer, periodic_consumer, periodic_producer,
};
use simul::experiment::search::{SearchStrategy, SeededRandomSearch, Told, sample_bounded};
use simul::experiment::{
    CandidateId, CandidateSummary, CrossEntropyOptimizer, FailurePolicy, FixedReplications,
    MasterSeed, MaximizeScalarMean, NonFinitePolicy, ScalarReducer, ScalarSummary, TrialContext,
    TrialRecord, TrialStream, aggregate_bernoulli, aggregate_scalar, run_serial,
};
use simul::message::Message;
use simul::{Halt, Simulation, SimulationBuilder};
use std::convert::Infallible;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

mod cem;
use cem::DIMENSIONS;

const SEED: MasterSeed = MasterSeed::from_u64(0x494E_5354_5255_4354);

struct Workload {
    name: &'static str,
    /// Calls per measurement, sized for at least about 10^7 instructions.
    iterations: u32,
    run: fn() -> Fingerprint,
}

/// Builds a table entry; `iterations` sizes each measurement.
const fn workload(name: &'static str, iterations: u32, run: fn() -> Fingerprint) -> Workload {
    Workload {
        name,
        iterations,
        run,
    }
}

const WORKLOADS: &[Workload] = &[
    workload("sim/periodic_10k", 2, sim_periodic),
    workload("sim/queue_metrics_10k", 2, sim_queue_metrics),
    workload("sim/fan_in_64", 1, sim_fan_in),
    workload("sim/sparse_512", 1, sim_sparse),
    workload("sim/sparse_512_scheduled", 1, sim_sparse_scheduled),
    workload("sim/sleepers_4096", 1, sim_sleepers),
    workload("sim/relay_ring_16", 1, sim_relay_ring),
    workload("sim/timer_rpc_10k", 1, sim_timer_rpc),
    workload("sim/tick_draws_10k", 2, sim_tick_draws),
    workload("sim/geometric_queue", 1, sim_geometric_queue),
    workload("exp/search_sim_1000", 1, exp_search_sim),
    workload("exp/run_serial_4096", 1, exp_run_serial),
    #[cfg(feature = "parallel")]
    workload("exp/run_parallel_4096", 1, exp_run_parallel),
    workload("exp/monte_carlo_64x4096", 1, exp_monte_carlo),
    workload("exp/sample_bounded_512x8", 2, exp_sample_bounded),
    workload("exp/random_search_4096", 1, exp_random_search),
    workload("exp/cem_generation_24", 1_600, exp_cem_generation::<24>),
    workload("exp/cem_generation_512", 80, exp_cem_generation::<512>),
    workload("exp/cem_search_480", 80, exp_cem_search),
    workload("exp/annealing_480", 80, exp_annealing),
];

/// Order-sensitive 64-bit digest of workload outputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Fingerprint(u64);

impl Fingerprint {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    const fn mix(self, value: u64) -> Self {
        Self(
            (self.0 ^ value)
                .wrapping_mul(0x0000_0100_0000_01b3)
                .rotate_left(23),
        )
    }

    const fn mix_f64(self, value: f64) -> Self {
        self.mix(value.to_bits())
    }

    fn mix_f64s<'a>(self, values: impl IntoIterator<Item = &'a f64>) -> Self {
        values
            .into_iter()
            .fold(self, |fingerprint, &value| fingerprint.mix_f64(value))
    }

    fn mix_len(self, value: usize) -> Self {
        self.mix(u64::try_from(value).unwrap_or(u64::MAX))
    }
}

/// `struct rusage_info_v4` from `<sys/resource.h>`, padded past its end.
#[cfg(target_os = "macos")]
#[repr(C)]
struct RusageInfo {
    uuid: [u8; 16],
    words: [u64; 40],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfo) -> i32;
}

/// Returns retired instructions and elapsed cycles for this process.
#[cfg(target_os = "macos")]
fn counters() -> Option<(u64, u64)> {
    /// `RUSAGE_INFO_V4`.
    const RUSAGE_INFO_V4: i32 = 4;
    /// Word index of `ri_instructions`.
    const INSTRUCTIONS: usize = 29;
    /// Word index of `ri_cycles`.
    const CYCLES: usize = 30;
    let pid = i32::try_from(std::process::id()).ok()?;
    let mut info = RusageInfo {
        uuid: [0; 16],
        words: [0; 40],
    };
    // SAFETY: `info` is writable and larger than `rusage_info_v4`.
    let status = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V4, &raw mut info) };
    (status == 0).then_some((info.words[INSTRUCTIONS], info.words[CYCLES]))
}

/// Hardware counters are only wired up for macOS.
#[cfg(not(target_os = "macos"))]
const fn counters() -> Option<(u64, u64)> {
    None
}

struct Sample {
    instructions: Option<u64>,
    cycles: Option<u64>,
    nanos: u128,
}

fn measure(workload: &Workload) -> (Fingerprint, Sample) {
    let before = counters();
    let start = Instant::now();
    let mut fingerprint = Fingerprint::new();
    for _ in 0..workload.iterations {
        fingerprint = fingerprint.mix(black_box((workload.run)()).0);
    }
    let nanos = start.elapsed().as_nanos();
    let delta =
        before
            .zip(counters())
            .map(|((instructions, cycles), (end_instructions, end_cycles))| {
                (
                    end_instructions.saturating_sub(instructions),
                    end_cycles.saturating_sub(cycles),
                )
            });
    let sample = Sample {
        instructions: delta.map(|(instructions, _)| instructions),
        cycles: delta.map(|(_, cycles)| cycles),
        nanos,
    };
    (fingerprint, sample)
}

struct Options {
    bench: bool,
    json: bool,
    reps: usize,
    filter: Option<String>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Self {
        let mut options = Self {
            bench: false,
            json: false,
            reps: 5,
            filter: None,
        };
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bench" => options.bench = true,
                "--json" => options.json = true,
                "--reps" => {
                    options.reps = args
                        .next()
                        .and_then(|reps| reps.parse().ok())
                        .filter(|&reps| reps > 0)
                        .expect("--reps takes a positive integer");
                }
                "--filter" => options.filter = args.next(),
                _ => {}
            }
        }
        options
    }

    fn selects(&self, name: &str) -> bool {
        self.filter
            .as_deref()
            .is_none_or(|filter| name.contains(filter))
    }
}

/// Returns the minimum and the lower median, both observed values.
fn min_and_median<T: Copy + Ord>(mut values: Vec<T>) -> (Option<T>, Option<T>) {
    values.sort_unstable();
    let median = values.get(values.len().saturating_sub(1).div_euclid(2));
    (values.first().copied(), median.copied())
}

fn report(options: &Options, workload: &Workload, fingerprint: Fingerprint, samples: &[Sample]) {
    let (instructions_min, instructions_median) =
        min_and_median(samples.iter().filter_map(|s| s.instructions).collect());
    let (cycles_min, cycles_median) =
        min_and_median(samples.iter().filter_map(|s| s.cycles).collect());
    let (nanos_min, nanos_median) = min_and_median(samples.iter().map(|s| s.nanos).collect());
    let (nanos_min, nanos_median) = (nanos_min.unwrap_or(0), nanos_median.unwrap_or(0));
    let missing = if options.json { "null" } else { "n/a" };
    let show = |value: Option<u64>| value.map_or_else(|| missing.to_string(), |v| v.to_string());
    if options.json {
        println!(
            "{{\"workload\":\"{}\",\"iterations\":{},\"reps\":{},\"instructions_min\":{},\"instructions_median\":{},\"cycles_min\":{},\"cycles_median\":{},\"nanos_min\":{nanos_min},\"nanos_median\":{nanos_median},\"fingerprint\":\"{:016x}\"}}",
            workload.name,
            workload.iterations,
            samples.len(),
            show(instructions_min),
            show(instructions_median),
            show(cycles_min),
            show(cycles_median),
            fingerprint.0,
        );
    } else {
        println!(
            "{:<26} x{:<4} instructions min {:>13} median {:>13}  cycles min {:>13}  ms min {:>8.3}  fingerprint {:016x}",
            workload.name,
            workload.iterations,
            show(instructions_min),
            show(instructions_median),
            show(cycles_min),
            nanos_min as f64 / 1e6,
            fingerprint.0,
        );
    }
}

fn main() {
    let options = Options::parse(std::env::args().skip(1));
    for workload in WORKLOADS.iter().filter(|w| options.selects(w.name)) {
        if !options.bench {
            println!("{} ok {:016x}", workload.name, (workload.run)().0);
            continue;
        }
        let (expected, _) = measure(workload);
        let samples: Vec<Sample> = (0..options.reps)
            .map(|_| {
                let (fingerprint, sample) = measure(workload);
                assert_eq!(
                    expected, fingerprint,
                    "{} is not deterministic",
                    workload.name
                );
                sample
            })
            .collect();
        report(&options, workload, expected, &samples);
    }
}

/// Runs a workload with message history on, so every workload keeps its
/// pre-opt-in work and fingerprint.
fn simulate<M: Clone>(builder: SimulationBuilder<M>) -> Simulation<M> {
    let mut simulation = builder
        .message_history(true)
        .build()
        .unwrap_or_else(|error| panic!("{error}"));
    simulation.run();
    simulation
}

/// Digests the final time plus every agent's queue, histories, and total wait.
fn histories<M>(simulation: &Simulation<M>) -> Fingerprint {
    simulation.agents().iter().fold(
        Fingerprint::new().mix(simulation.time()),
        |fingerprint, agent| {
            let waited: u64 = agent
                .consumed()
                .iter()
                .map(|message| {
                    message
                        .completed_time
                        .unwrap_or(message.queued_time)
                        .saturating_sub(message.queued_time)
                })
                .sum();
            fingerprint
                .mix_len(agent.state.queue.len())
                .mix_len(agent.consumed().len())
                .mix_len(agent.produced().len())
                .mix(waited)
        },
    )
}

fn periodic_pair(enable_queue_depth_metrics: bool) -> Fingerprint {
    let simulation = simulate(
        Simulation::<()>::builder(Halt::AtTime(10_000))
            .agents([
                periodic_producer("producer", 1, "consumer"),
                periodic_consumer("consumer", 1),
            ])
            .queue_depth_metrics(enable_queue_depth_metrics),
    );
    let changes = simulation.queue_depth_metrics("consumer").unwrap_or(&[]);
    changes
        .iter()
        .fold(histories(&simulation), |fingerprint, change| {
            fingerprint.mix(change.time).mix_len(change.depth)
        })
}

fn sim_periodic() -> Fingerprint {
    periodic_pair(false)
}

fn sim_queue_metrics() -> Fingerprint {
    periodic_pair(true)
}

/// Many producers feed one consumer; more than eight agents use name hashing.
fn sim_fan_in() -> Fingerprint {
    let mut agent_initializers: Vec<AgentInitializer> = (0..64_u64)
        .map(|index| periodic_producer(format!("producer-{index}"), 1 + index % 7, "sink"))
        .collect();
    agent_initializers.push(periodic_consumer("sink", 1));
    let simulation = simulate(
        Simulation::builder(Halt::when(|simulation: &Simulation| {
            simulation
                .find_by_name("sink")
                .is_some_and(|sink| sink.consumed_count() >= 1_500)
        }))
        .agents(agent_initializers),
    );
    histories(&simulation)
}

/// Mostly sleeping producers and a few busy consumers.
fn sparse_simulation(enable_agent_asleep_cycles_metric: bool) -> Simulation {
    let mut agent_initializers: Vec<AgentInitializer> = (0..512_u64)
        .map(|index| {
            periodic_producer(
                format!("producer-{index}"),
                200 + index % 97,
                format!("consumer-{}", index % 8),
            )
        })
        .collect();
    agent_initializers
        .extend((0..8).map(|index| periodic_consumer(format!("consumer-{index}"), 1)));
    simulate(
        Simulation::builder(Halt::AtTime(3_000))
            .agents(agent_initializers)
            .asleep_cycles_metric(enable_agent_asleep_cycles_metric),
    )
}

/// The sparse population with sleep metrics, which require dense scans.
fn sim_sparse() -> Fingerprint {
    let simulation = sparse_simulation(true);
    simulation
        .agents()
        .iter()
        .fold(histories(&simulation), |fingerprint, agent| {
            fingerprint.mix(agent.asleep_cycle_count())
        })
}

/// The sparse population without metrics, which the sparse schedule serves.
fn sim_sparse_scheduled() -> Fingerprint {
    histories(&sparse_simulation(false))
}

/// Works for one tick, then sleeps for an irregular span below 100 ticks.
#[derive(Clone, Debug)]
struct Sleeper {
    state: u64,
}

impl Agent for Sleeper {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_>) {
        // A multiplicative generator spreads spans without drawing randomness.
        self.state = self.state.wrapping_mul(0x5851_F42D_4C95_7F2D) + 1;
        ctx.sleep_for(1 + (self.state >> 40) % 99);
    }
}

/// Thousands of agents that each wake at their own time.
fn sim_sleepers() -> Fingerprint {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(2_000))
        .agents((0..4_096_u64).map(|index| {
            AgentInitializer::proactive(format!("sleeper-{index}"), Sleeper { state: index })
        }))
        .build()
        .expect("unique names");
    simulation.run();

    simulation
        .agents()
        .iter()
        .filter_map(|agent| agent.downcast_ref::<Sleeper>())
        .fold(counts(&simulation), |fingerprint, sleeper| {
            fingerprint.mix(sleeper.state)
        })
}

/// Forwards each payload around a ring after holding it in progress.
#[derive(Clone, Debug)]
struct Relay {
    next: String,
    hold: u8,
    held: u8,
}

impl Agent<Arc<[u8]>> for Relay {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, Arc<[u8]>>, message: &Message<Arc<[u8]>>) {
        if self.held < self.hold {
            self.held += 1;
            ctx.set_processing_status(MessageProcessingStatus::InProgress);
        } else {
            self.held = 0;
            ctx.send(&self.next, Arc::clone(&message.payload));
        }
    }
}

fn sim_relay_ring() -> Fingerprint {
    const RELAYS: u8 = 16;
    let agent_initializers: Vec<_> = (0..RELAYS)
        .map(|index| {
            let relay = Relay {
                next: format!("relay-{}", (index + 1) % RELAYS),
                hold: index % 3,
                held: 0,
            };
            AgentInitializer::reactive(format!("relay-{index}"), relay)
                .initial_queue((0..3_u8).map(|seed| Message::new(0, Arc::from([index ^ seed; 24]))))
        })
        .collect();
    let simulation = simulate(Simulation::builder(Halt::AtTime(4_000)).agents(agent_initializers));
    simulation
        .agents()
        .iter()
        .flat_map(|agent| &agent.state.queue)
        .fold(histories(&simulation), |fingerprint, message| {
            let payload = &message.payload;
            fingerprint.mix(payload.iter().map(|&byte| u64::from(byte)).sum())
        })
}

/// Digests the final time plus every agent's counts, queue, and mean wait, for
/// workloads that run without message history as most models do.
fn counts<M>(simulation: &Simulation<M>) -> Fingerprint {
    simulation.agents().iter().fold(
        Fingerprint::new().mix(simulation.time()),
        |fingerprint, agent| {
            fingerprint
                .mix_len(agent.state.queue.len())
                .mix(agent.consumed_count())
                .mix(agent.produced_count())
                .mix_f64(agent.avg_wait().unwrap_or(f64::NAN))
        },
    )
}

/// Payload of the remote-call workload, sized like a small model's enum.
#[derive(Clone, Copy, Debug)]
enum Call {
    Request { id: usize, issued: u64, work: u64 },
    Reply { id: usize, issued: u64 },
    Timeout { id: usize },
}

/// Issues one remote call per tick, each with a timeout that a reply cancels.
#[derive(Clone, Debug, Default)]
struct Caller {
    timeouts: Vec<Option<TimerId>>,
    latency: u64,
    expired: u64,
}

impl Agent<Call> for Caller {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, Call>, message: &Message<Call>) {
        match message.payload {
            Call::Reply { id, issued } => {
                if let Some(timer) = self.timeouts[id].take() {
                    self.latency += ctx.time() - issued;
                    ctx.cancel_timer(timer);
                }
            }
            Call::Timeout { id } => {
                self.expired += u64::from(self.timeouts[id].take().is_some());
            }
            Call::Request { .. } => {}
        }
    }

    fn on_tick(&mut self, ctx: &mut AgentContext<'_, Call>) {
        let id = self.timeouts.len();
        let issued = ctx.time();
        // A multiplicative hash spreads latencies without drawing randomness.
        let hash = issued.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let request = Call::Request {
            id,
            issued,
            work: 5 + (hash >> 8) % 120,
        };
        ctx.send_after(1 + hash % 8, AgentId::new(1), request);
        self.timeouts
            .push(Some(ctx.send_after(100, ctx.id(), Call::Timeout { id })));
    }
}

/// Replies to each remote call once its work is done.
#[derive(Clone, Debug)]
struct Callee;

impl Agent<Call> for Callee {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, Call>, message: &Message<Call>) {
        if let Call::Request { id, issued, work } = message.payload {
            ctx.send_after(work, AgentId::new(0), Call::Reply { id, issued });
        }
    }
}

/// Remote calls over delayed messages, with cancelled and expired timeouts.
fn sim_timer_rpc() -> Fingerprint {
    let mut simulation = Simulation::builder(Halt::AtTime(10_000))
        .agents([
            AgentInitializer::proactive("caller", Caller::default()).drain_all_messages(),
            AgentInitializer::reactive("callee", Callee).drain_all_messages(),
        ])
        .build()
        .expect("unique names");
    simulation.run();
    let caller = simulation.agents()[0]
        .downcast_ref::<Caller>()
        .expect("the first agent is the caller");

    counts(&simulation)
        .mix(caller.latency)
        .mix(caller.expired)
        .mix_len(simulation.in_flight().len())
}

/// Draws from its own stream every tick and sends on some of them, as a
/// Bernoulli or Poisson arrival process does.
#[derive(Clone, Debug, Default)]
struct Arrivals {
    total: f64,
}

impl Agent for Arrivals {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_>) {
        let mut rng = ctx.rng();

        if rng.uniform_f64() < 0.1 {
            self.total += rng.uniform_f64();
            ctx.send_to(AgentId::new(1), ());
        }
    }
}

/// One stream per agent per tick, the most common use of simulation randomness.
fn sim_tick_draws() -> Fingerprint {
    let mut simulation = Simulation::builder(Halt::AtTime(10_000))
        .seed(SEED)
        .agents([
            AgentInitializer::proactive("arrivals", Arrivals::default()),
            periodic_consumer("sink", 1),
        ])
        .build()
        .expect("unique names");
    simulation.run();
    let arrivals = simulation.agents()[0]
        .downcast_ref::<Arrivals>()
        .expect("the first agent draws arrivals");

    counts(&simulation).mix_f64(arrivals.total)
}

/// A single-server queue whose events are many ticks apart.
fn sim_geometric_queue() -> Fingerprint {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(1_000_000))
        .seed(SEED)
        .agents([
            geometric_producer("producer", 100.0, "server"),
            geometric_consumer("server", 80.0),
        ])
        .build()
        .expect("unique names");
    simulation.run();
    counts(&simulation)
}

/// The deterministic search benchmark: one simulation per proposed candidate.
fn exp_search_sim() -> Fingerprint {
    let mut search =
        SeededRandomSearch::new(SEED, 1_000, |rng| rng.next_u64() % 11, MaximizeScalarMean);
    let schedule = FixedReplications::new(1, 0);
    for proposal in search.ask(usize::MAX) {
        let candidate = CandidateId::new(proposal.token.value());
        let records = run_serial(
            SEED,
            schedule.trials(candidate, proposal.candidate),
            |&consumer_period, _context| {
                let simulation = simulate(
                    Simulation::builder(Halt::when(|simulation: &Simulation| {
                        simulation
                            .find_by_name("consumer")
                            .is_some_and(|consumer| consumer.consumed_count() > 10)
                    }))
                    .agents([
                        periodic_producer("producer", 2, "consumer"),
                        periodic_consumer("consumer", consumer_period),
                    ])
                    .asleep_cycles_metric(true),
                );
                Ok::<_, Infallible>(consumer_period as f64 - simulation.time() as f64)
            },
        )
        .expect("one unique trial");
        let summary = aggregate_scalar(
            &records,
            |&score| score,
            FailurePolicy::RejectCandidate,
            NonFinitePolicy::RejectCandidate,
        )
        .expect("one finite score");
        search
            .tell(&[Told {
                token: proposal.token,
                candidate,
                summary,
            }])
            .expect("the proposal is outstanding");
    }
    let best = search.best().expect("the budget is nonzero");
    Fingerprint::new()
        .mix(best.candidate_id.value())
        .mix(best.candidate)
        .mix_f64(best.summary.statistics.mean())
}

fn trial_score(offset: f64, context: &TrialContext) -> f64 {
    let mut noise = context.independent_rng(TrialStream::TrialNoise, "noise");
    let mut layout = context.common_rng(TrialStream::LayoutNoise, "layout");
    offset + noise.uniform_f64() + noise.uniform_f64() + layout.uniform_f64()
}

fn summarize_trials(records: &[TrialRecord<f64, Infallible>]) -> Fingerprint {
    let scalar = aggregate_scalar(
        records,
        |&score| score,
        FailurePolicy::RejectCandidate,
        NonFinitePolicy::RejectCandidate,
    )
    .expect("finite scores");
    let bernoulli = aggregate_bernoulli(
        records,
        |&score| score > 1.75,
        FailurePolicy::RejectCandidate,
    )
    .expect("nonempty records");
    Fingerprint::new()
        .mix_f64(scalar.statistics.mean())
        .mix_f64(scalar.statistics.sample_variance().unwrap_or(f64::NAN))
        .mix_f64(scalar.statistics.min())
        .mix_f64(scalar.statistics.max())
        .mix(bernoulli.statistics.successes())
        .mix_f64(bernoulli.statistics.wilson_lower())
}

/// Replicated trials drawing independent and common named streams.
fn exp_run_serial() -> Fingerprint {
    let trials = FixedReplications::new(4_096, 7).trials(CandidateId::new(3), 0.25_f64);
    let records = run_serial(SEED, trials, |&offset, context| {
        Ok::<_, Infallible>(trial_score(offset, context))
    })
    .expect("unique trials");
    summarize_trials(&records)
}

/// Replications that each draw thousands of values from one stream.
fn exp_monte_carlo() -> Fingerprint {
    let trials = FixedReplications::new(64, 7).trials(CandidateId::new(3), 4_096_u32);
    let records = run_serial(SEED, trials, |&points, context| {
        let mut rng = context.independent_rng(TrialStream::TrialNoise, "points");
        let inside = (0..points)
            .filter(|_| {
                let (x, y) = (rng.uniform_f64(), rng.uniform_f64());
                x.mul_add(x, y * y) < 1.0
            })
            .count();

        Ok::<_, Infallible>(4.0 * inside as f64 / f64::from(points))
    })
    .expect("unique trials");

    summarize_trials(&records)
}

/// The serial trial workload on a dedicated four-worker pool.
#[cfg(feature = "parallel")]
fn exp_run_parallel() -> Fingerprint {
    use simul::experiment::{ParallelConfig, run_parallel};
    use std::num::NonZeroUsize;
    let config = ParallelConfig::new(
        NonZeroUsize::new(4).expect("nonzero workers"),
        NonZeroUsize::new(4_096).expect("nonzero limit"),
    );
    let trials = FixedReplications::new(4_096, 7).trials(CandidateId::new(3), 0.25_f64);
    let records = run_parallel(
        SEED,
        trials,
        config,
        || Ok::<_, Infallible>(()),
        |(), &offset, context| Ok::<_, Infallible>(trial_score(offset, context)),
    )
    .expect("valid parallel batch");
    summarize_trials(&records)
}

fn exp_sample_bounded() -> Fingerprint {
    const BOUNDS: [(f64, f64); 8] = [
        (0.0, 1.0),
        (-1.0, 1.0),
        (10.0, 20.0),
        (-5.0, 5.0),
        (0.0, 0.001),
        (-1e6, 1e6),
        (3.0, 3.5),
        (-2.0, -1.0),
    ];
    Fingerprint::new().mix_f64s(
        sample_bounded(SEED, 512, &BOUNDS)
            .expect("finite ordered bounds")
            .iter()
            .flatten(),
    )
}

/// Strategy overhead only: ask in batches and tell precomputed summaries.
fn exp_random_search() -> Fingerprint {
    let mut search = SeededRandomSearch::new(
        SEED,
        4_096,
        |rng| rng.next_u64() % 10_000,
        MaximizeScalarMean,
    );
    loop {
        let asked = search.ask(64);
        if asked.is_empty() {
            break;
        }
        let told: Vec<Told<ScalarSummary>> = asked
            .iter()
            .rev()
            .map(|proposal| {
                let candidate = CandidateId::new(proposal.token.value());
                let score = -(proposal.candidate as f64 - 6_543.0).abs();
                Told {
                    token: proposal.token,
                    candidate,
                    summary: CandidateSummary {
                        candidate,
                        requested: 1,
                        completed: 1,
                        failed: 0,
                        statistics: ScalarReducer::from_results([score]).expect("finite score"),
                    },
                }
            })
            .collect();
        search.tell(&told).expect("outstanding proposals");
    }
    let best = search.best().expect("the budget is nonzero");
    Fingerprint::new()
        .mix(best.candidate_id.value())
        .mix(best.candidate)
        .mix_f64(best.summary.statistics.mean())
}

fn optimizer_state(optimizer: &CrossEntropyOptimizer<DIMENSIONS>) -> Fingerprint {
    let best = optimizer.best().map_or(f64::NAN, |sample| sample.score);
    Fingerprint::new().mix_f64(best).mix_f64s(
        optimizer
            .mean()
            .iter()
            .chain(optimizer.standard_deviation()),
    )
}

/// One ask/evaluate/tell generation of a compile-time population size.
fn exp_cem_generation<const POPULATION: usize>() -> Fingerprint {
    optimizer_state(&cem::cross_entropy_generation::<POPULATION>())
}

/// A complete fixed-budget adaptive CEM search.
fn exp_cem_search() -> Fingerprint {
    optimizer_state(&cem::cross_entropy_search(0.6))
}

/// Simulated annealing over the CEM objective at the same evaluation budget.
fn exp_annealing() -> Fingerprint {
    Fingerprint::new().mix_f64s(&cem::annealing_search().expect("finite objective"))
}
