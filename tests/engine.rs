#![allow(clippy::missing_docs_in_private_items)]

use simul::agent::{
    Agent, AgentContext, AgentId, AgentInitializer, AgentMode, AgentOptions,
    MessageProcessingStatus, QueueDepthChange, SimulationAgent, WakeMode, periodic_consumer,
    periodic_producer,
};
use simul::message::Message;
use simul::{Halt, Simulation, SimulationBuilder, SimulationMode};
use std::sync::Arc;

trait BuildOrPanic<M> {
    fn build_or_panic(self) -> Simulation<M>;
}

impl<M> BuildOrPanic<M> for SimulationBuilder<M> {
    fn build_or_panic(self) -> Simulation<M> {
        self.build().unwrap_or_else(|error| panic!("{error}"))
    }
}

fn locked<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| panic!("{error}"))
}

/// The agent named `name`, which must exist and be an `A`.
fn agent_as<'a, A: Agent<M> + 'static, M>(simulation: &'a Simulation<M>, name: &str) -> &'a A {
    simulation
        .find_by_name(name)
        .and_then(SimulationAgent::downcast_ref)
        .unwrap_or_else(|| panic!("{name} must exist with the expected type"))
}

fn proactive_agent_boxed<M>(name: &str, agent: Box<dyn Agent<M>>) -> AgentInitializer<M> {
    AgentInitializer {
        agent,
        options: AgentOptions {
            initial_mode: AgentMode::Proactive,
            name: name.to_string(),
            ..Default::default()
        },
    }
}

#[derive(Clone, Debug)]
struct HaltImmediately;

impl Agent for HaltImmediately {
    fn on_message(&mut self, _ctx: &mut AgentContext, _msg: &Message) {}

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        ctx.send_halt_interrupt("done");
    }
}

/// Sends one message each to the previous agent, itself, and the next agent.
#[derive(Clone, Debug)]
struct NeighborSender {
    previous: String,
    next: String,
}

impl Agent for NeighborSender {
    fn on_message(&mut self, _ctx: &mut AgentContext, _msg: &Message) {}

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        let own = ctx.name().to_string();
        for target in [&self.previous, &own, &self.next] {
            ctx.send(target, ());
        }
    }
}

#[test]
fn messages_route_to_lower_own_and_higher_handles() {
    for count in [3_u32, 8, 9] {
        let name = |handle: u32| format!("agent-{handle}");
        let neighbors = |handle: u32| [(handle + count - 1) % count, handle, (handle + 1) % count];
        let mut simulation = Simulation::builder(Halt::AtTime(1))
            .agents((0..count).map(|handle| {
                let [previous, _, next] = neighbors(handle);
                AgentInitializer::proactive(
                    name(handle),
                    NeighborSender {
                        previous: name(previous),
                        next: name(next),
                    },
                )
            }))
            .message_history(true)
            .build_or_panic();
        simulation.run();

        for handle in 0..count {
            let id = AgentId::new(handle);
            assert_eq!(Some(id), simulation.agent_id(&name(handle)));
            let Some(agent) = simulation.agent(id) else {
                panic!("agent-{handle} must exist");
            };
            let destinations: Vec<Option<AgentId>> = agent
                .produced()
                .iter()
                .map(|message| message.destination)
                .collect();
            assert_eq!(
                neighbors(handle).map(|neighbor| Some(AgentId::new(neighbor))),
                destinations.as_slice(),
                "{count} agents, sender agent-{handle}"
            );

            let mut senders = neighbors(handle);
            senders.sort_unstable();
            let sources: Vec<Option<AgentId>> = agent
                .state
                .queue
                .iter()
                .map(|message| message.source)
                .collect();
            assert_eq!(
                senders.map(|sender| Some(AgentId::new(sender))),
                sources.as_slice(),
                "{count} agents, receiver agent-{handle}"
            );
        }
    }
}

/// Sends one message to every identity through one past the last agent.
#[derive(Clone, Debug)]
struct IdentitySender {
    count: u32,
}

impl Agent for IdentitySender {
    fn on_message(&mut self, _ctx: &mut AgentContext, _msg: &Message) {}

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        for index in 0..=self.count {
            ctx.send_to(AgentId::new(index), ());
        }
    }
}

#[test]
fn send_to_delivers_by_identity_and_records_unknown_identities() {
    for count in [3_u32, 9] {
        let mut simulation = Simulation::builder(Halt::AtTime(1))
            .agents((0..count).map(|handle| {
                AgentInitializer::proactive(format!("agent-{handle}"), IdentitySender { count })
            }))
            .message_history(true)
            .build_or_panic();
        simulation.run();

        let expected: Vec<Option<AgentId>> = (0..count)
            .map(|id| Some(AgentId::new(id)))
            .chain([None])
            .collect();
        for agent in simulation.agents() {
            let destinations: Vec<Option<AgentId>> = agent
                .produced()
                .iter()
                .map(|message| message.destination)
                .collect();
            assert_eq!(expected, destinations, "{count} agents, {}", agent.name());
            assert_eq!(
                expected[..expected.len() - 1],
                agent
                    .state
                    .queue
                    .iter()
                    .map(|message| message.source)
                    .collect::<Vec<_>>(),
                "{count} agents, {}",
                agent.name()
            );
        }
    }
}

#[test]
fn halt_interrupt_stops_simulation() {
    let mut simulation = Simulation::builder(Halt::Never)
        .agents(vec![AgentInitializer::proactive("halter", HaltImmediately)])
        .build_or_panic();

    simulation.run();

    assert_eq!(simulation.time(), 1);
}

#[derive(Clone, Debug)]
struct MissingTargetSender;

impl Agent for MissingTargetSender {
    fn on_message(&mut self, _ctx: &mut AgentContext, _msg: &Message) {}

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        ctx.send("missing", ());
    }
}

#[test]
fn unknown_destination_records_produced_message_without_delivery() {
    let mut simulation = Simulation::builder(Halt::AtTime(1))
        .agents(vec![AgentInitializer::proactive(
            "sender",
            MissingTargetSender,
        )])
        .message_history(true)
        .build_or_panic();

    simulation.run();

    assert!(simulation.find_by_name("missing").is_none());
    assert_eq!(
        simulation
            .produced_for_agent("sender")
            .map(<[Message]>::len),
        Some(1)
    );
    assert_eq!(
        Some(None),
        simulation
            .produced_for_agent("sender")
            .and_then(|messages| messages.first())
            .map(|message| message.destination)
    );
}

#[test]
#[should_panic(expected = "message history is off")]
fn reading_unrecorded_history_panics_instead_of_looking_empty() {
    let mut simulation = Simulation::builder(Halt::AtTime(1))
        .agents(vec![AgentInitializer::proactive(
            "sender",
            MissingTargetSender,
        )])
        .build_or_panic();
    simulation.run();
    let _ = simulation.produced_for_agent("sender");
}

#[derive(Clone, Debug)]
struct BurstSender;

impl Agent<u8> for BurstSender {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, u8>) {
        ctx.send("receiver", 1);
        ctx.send("receiver", 2);
    }
}

#[test]
fn messages_sent_by_one_callback_preserve_call_order() {
    let mut simulation = Simulation::builder(Halt::AtTime(1))
        .agents(vec![
            AgentInitializer::proactive("sender", BurstSender),
            periodic_consumer("receiver".to_string(), 1),
        ])
        .message_history(true)
        .build_or_panic();

    simulation.run();

    let payloads = |messages: &[Message<u8>]| {
        messages
            .iter()
            .map(|message| message.payload)
            .collect::<Vec<_>>()
    };
    let expected = Some(vec![1, 2]);
    assert_eq!(
        expected,
        simulation.produced_for_agent("sender").map(payloads)
    );
    assert_eq!(
        expected,
        simulation.find_by_name("receiver").map(|agent| {
            agent
                .state
                .queue
                .iter()
                .map(|message| message.payload)
                .collect::<Vec<_>>()
        })
    );
}

#[derive(Clone, Debug)]
struct SlowConsumer;

impl Agent for SlowConsumer {
    fn on_message(&mut self, ctx: &mut AgentContext, _msg: &Message) {
        if ctx.time() < 3 {
            ctx.set_processing_status(MessageProcessingStatus::InProgress);
        }
    }
}

#[test]
fn in_progress_message_stays_queued_until_completed() {
    let mut simulation = Simulation::builder(Halt::when(|s: &Simulation| {
        s.find_by_name("consumer")
            .is_some_and(|consumer| consumer.consumed_count() == 1)
    }))
    .agents(vec![
        AgentInitializer::reactive("consumer", SlowConsumer).initial_queue([Message::new(0, ())]),
    ])
    .message_history(true)
    .build_or_panic();

    simulation.run();

    assert_eq!(
        simulation
            .consumed_for_agent("consumer")
            .and_then(|messages| messages.first())
            .and_then(|message| message.completed_time),
        Some(3)
    );
    assert_eq!(simulation.time(), 4);
}

/// Finishes its first message on its second try and counts what each
/// `on_tick` finds queued.
#[derive(Clone, Debug, Default)]
struct QueueWatcher {
    attempts: u32,
    queued: Vec<usize>,
}

impl Agent for QueueWatcher {
    fn on_message(&mut self, ctx: &mut AgentContext, _msg: &Message) {
        self.attempts += 1;

        if self.attempts == 1 {
            ctx.set_processing_status(MessageProcessingStatus::InProgress);
        }
    }

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        self.queued.push(ctx.state().queue.len());
    }
}

#[test]
fn on_tick_finds_an_in_progress_message_back_in_the_queue_under_every_drain() {
    use simul::agent::MessageDrain;

    let one = std::num::NonZeroUsize::MIN;

    for drain in [MessageDrain::One, MessageDrain::UpTo(one)] {
        let mut simulation = Simulation::builder(Halt::AtTime(3))
            .agent(
                AgentInitializer::proactive("watcher", QueueWatcher::default())
                    .initial_queue([Message::new(0, ()), Message::new(0, ())])
                    .drain_messages(drain),
            )
            .build_or_panic();
        simulation.run();
        let watcher: &QueueWatcher = agent_as(&simulation, "watcher");
        assert_eq!(vec![2, 1, 0], watcher.queued, "{drain:?}");
    }
}

#[derive(Clone, Debug, Default)]
struct Drawer(Arc<std::sync::Mutex<Vec<u64>>>);

impl Agent for Drawer {
    fn on_tick(&mut self, ctx: &mut AgentContext) {
        let draws = [ctx.rng().next_u64(), ctx.rng().next_u64()];
        locked(&self.0).extend(draws);
    }
}

/// Draws of an agent named `name`, with `before` idle agents ahead of it and
/// `after` behind it.
fn draws(seed: u64, name: &str, before: usize, after: usize) -> Vec<u64> {
    let drawer = Drawer::default();
    let idle = |i: usize| periodic_consumer(format!("idle-{i}"), 1);
    let mut agents: Vec<_> = (0..before).map(idle).collect();
    agents.push(AgentInitializer::proactive(name, drawer.clone()));
    agents.extend((before..before + after).map(idle));
    let mut simulation = Simulation::builder(Halt::AtTime(4))
        .agents(agents)
        .seed(simul::experiment::MasterSeed::from_u64(seed))
        .build_or_panic();
    simulation.run();
    locked(&drawer.0).clone()
}

#[test]
fn agent_streams_depend_only_on_seed_name_and_tick() {
    let base = draws(7, "drawer", 0, 0);
    assert_eq!(8, base.len());
    assert_eq!(
        base,
        draws(7, "drawer", 0, 0),
        "equal seeds give equal draws"
    );
    assert_eq!(
        base,
        draws(7, "drawer", 0, 100),
        "later agents do not shift the stream"
    );
    assert_eq!(
        base,
        draws(7, "drawer", 100, 0),
        "earlier agents do not shift the stream"
    );
    assert_ne!(
        base,
        draws(8, "drawer", 0, 0),
        "different seeds give different draws"
    );
    assert_ne!(
        base,
        draws(7, "other", 0, 0),
        "different names give different draws"
    );
    assert_ne!(base[0], base[1], "each call in a tick returns a new stream");
    assert_ne!(base[..2], base[2..4], "each tick starts a fresh stream");
}

#[test]
fn halt_variants_stop_at_the_documented_tick() {
    let run = |starting_time, halt| {
        let mut simulation = Simulation::builder(halt)
            .agents(vec![
                periodic_producer("producer", 1, "consumer"),
                periodic_consumer("consumer", 1),
            ])
            .starting_time(starting_time)
            .build_or_panic();
        simulation.run();
        simulation.time()
    };
    assert_eq!(5, run(0, Halt::AtTime(5)));
    assert_eq!(9, run(9, Halt::AtTime(5)), "a past halt time runs no ticks");
    assert_eq!(
        3,
        run(
            0,
            Halt::when(|s: &Simulation| {
                s.find_by_name("consumer")
                    .is_some_and(|consumer| consumer.consumed_count() == 2)
            })
        )
    );
}

#[test]
fn geometric_producer_arrival_gaps_have_the_configured_mean_and_spread() {
    let mean = 4.0;
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(40_000))
        .agents(vec![
            simul::agent::geometric_producer("producer", mean, "consumer"),
            periodic_consumer("consumer", 1),
        ])
        .seed(simul::experiment::MasterSeed::from_u64(3))
        .message_history(true)
        .build_or_panic();
    simulation.run();
    let Some(produced) = simulation.produced_for_agent("producer") else {
        panic!("producer must exist");
    };
    let gaps: Vec<f64> = produced
        .windows(2)
        .map(|pair| (pair[1].queued_time - pair[0].queued_time) as f64)
        .collect();
    let count = gaps.len() as f64;
    let observed_mean = gaps.iter().sum::<f64>() / count;
    let variance = gaps
        .iter()
        .map(|gap| (gap - observed_mean).powi(2))
        .sum::<f64>()
        / count;
    // A geometric gap on {1, 2, ...} with mean m has variance m(m - 1).
    assert!(gaps.len() > 9_000, "{} gaps", gaps.len());
    assert!(gaps.iter().all(|gap| *gap >= 1.0));
    assert!((observed_mean - mean).abs() < 0.1, "mean {observed_mean}");
    assert!(
        mean.mul_add(-(mean - 1.0), variance).abs() < 0.8,
        "variance {variance}"
    );
}

#[test]
fn geometric_agents_with_a_one_tick_mean_act_every_tick() {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(10))
        .agents(vec![
            simul::agent::geometric_producer("producer", 1.0, "consumer"),
            simul::agent::geometric_consumer("consumer", 1.0),
        ])
        .build_or_panic();
    simulation.run();
    assert_eq!(
        Some(10),
        simulation
            .find_by_name("producer")
            .map(SimulationAgent::produced_count)
    );
    assert_eq!(
        Some(9),
        simulation
            .find_by_name("consumer")
            .map(SimulationAgent::consumed_count)
    );
}

#[test]
fn geometric_gaps_past_the_end_of_time_sleep_forever() {
    let mut simulation = Simulation::<()>::builder(Halt::Never)
        .agents(vec![
            simul::agent::geometric_producer("producer", f64::MAX, "consumer"),
            simul::agent::geometric_consumer("consumer", f64::MAX),
        ])
        .starting_time(1)
        .build_or_panic();
    simulation.run();
    let counts = |name| {
        simulation
            .find_by_name(name)
            .map(|agent| (agent.produced_count(), agent.consumed_count()))
    };
    assert_eq!(Some((1, 0)), counts("producer"));
    assert_eq!(Some((0, 1)), counts("consumer"));
}

#[test]
#[should_panic(expected = "mean period must be finite and at least one tick")]
fn geometric_agents_reject_means_below_one_tick() {
    let _ = simul::agent::geometric_producer::<()>("producer", 0.5, "consumer");
}

#[test]
fn proactive_agents_handle_one_message_then_tick() {
    #[derive(Clone, Debug, Default)]
    struct Logger(std::sync::Arc<std::sync::Mutex<Vec<(u64, &'static str)>>>);
    impl Agent for Logger {
        fn on_message(&mut self, ctx: &mut AgentContext, _: &Message) {
            locked(&self.0).push((ctx.time(), "message"));
        }
        fn on_tick(&mut self, ctx: &mut AgentContext) {
            locked(&self.0).push((ctx.time(), "tick"));
        }
    }
    let log = Logger::default();
    let mut simulation = Simulation::builder(Halt::AtTime(3))
        .agents(vec![
            periodic_producer("producer", 1, "door"),
            AgentInitializer::proactive("door", log.clone()),
        ])
        .build_or_panic();
    simulation.run();

    let events = locked(&log.0).clone();
    assert_eq!(
        vec![
            (0, "tick"),
            (1, "message"),
            (1, "tick"),
            (2, "message"),
            (2, "tick"),
        ],
        events
    );
    assert_eq!(
        Some(2),
        simulation
            .find_by_name("door")
            .map(SimulationAgent::consumed_count)
    );
}

#[test]
fn initial_queue_messages_are_addressed_to_their_owner() {
    let owner = periodic_consumer("owner", 1).initial_queue([Message::new(0, ())]);
    let mut simulation = Simulation::builder(Halt::AtTime(1))
        .agents(vec![periodic_consumer("other", 1), owner])
        .message_history(true)
        .build_or_panic();
    simulation.run();

    let consumed = simulation.consumed_for_agent("owner");
    assert_eq!(
        Some(simulation.agent_id("owner")),
        consumed.map(|messages| messages[0].destination)
    );
}

#[test]
fn queue_depth_metrics_record_each_tick_depth() {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(5))
        .agents(vec![
            periodic_producer("producer", 1, "consumer"),
            periodic_consumer("consumer", 3),
        ])
        .queue_depth_metrics(true)
        .build_or_panic();

    simulation.run();

    let change = |time, depth| QueueDepthChange { time, depth };
    assert_eq!(
        Some([change(0, 0)].as_slice()),
        simulation.queue_depth_metrics("producer")
    );
    // Messages arrive at the end of each tick. The consumer clears tick 0's
    // message at tick 1, sleeps until tick 4, then takes one of three, so its
    // per-tick depths are 0, 0, 1, 2, 2.
    assert_eq!(
        Some([change(0, 0), change(2, 1), change(3, 2), change(5, 3)].as_slice()),
        simulation.queue_depth_metrics("consumer")
    );
}

#[test]
fn mutable_agent_access_preserves_identity_and_routing() {
    for count in [2, 9] {
        let mut agents = vec![AgentInitializer::proactive("sender", MissingTargetSender)];
        agents.extend((1..count).map(|i| periodic_consumer(format!("receiver-{i}"), 1)));
        let mut simulation = Simulation::builder(Halt::AtTime(2))
            .agents(agents)
            .message_history(true)
            .build_or_panic();
        let Some(sender) = simulation.find_by_name_mut("sender") else {
            panic!("sender must exist");
        };
        assert_eq!("sender", sender.name());
        sender.agent = periodic_producer("replacement", 1, "receiver-1").agent;
        sender.state.mode = AgentMode::Proactive;
        simulation.run();

        assert_eq!(
            Some(Some(AgentId::new(0))),
            simulation
                .consumed_for_agent("receiver-1")
                .map(|messages| messages[0].source)
        );
        assert!(simulation.find_by_name("replacement").is_none());
        assert_eq!(
            simulation
                .produced_for_agent("sender")
                .map(<[Message]>::len),
            Some(2)
        );
    }
}

#[derive(Clone, Debug)]
struct BoundaryCallback(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Agent for BoundaryCallback {
    fn on_message(&mut self, _: &mut AgentContext, _: &Message) {}

    fn on_tick(&mut self, ctx: &mut AgentContext) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        ctx.send_halt_interrupt("done");
    }
}

#[test]
fn time_overflow_fails_before_callbacks() {
    let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut simulation = Simulation::builder(Halt::Never)
        .agents(vec![AgentInitializer::proactive(
            "worker",
            BoundaryCallback(called.clone()),
        )])
        .starting_time(u64::MAX)
        .build_or_panic();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| simulation.run()));
    assert!(result.is_err());
    assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(simulation.time(), u64::MAX);
}

#[test]
fn halt_reason_reports_the_interrupt_that_ended_the_latest_run() {
    let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut simulation = Simulation::builder(Halt::Never)
        .agents(vec![AgentInitializer::proactive(
            "worker",
            BoundaryCallback(called),
        )])
        .build_or_panic();
    assert_eq!(None, simulation.halt_reason());
    simulation.run();
    assert_eq!(1, simulation.time());
    assert_eq!(Some("done"), simulation.halt_reason());

    let mut timed = Simulation::<()>::builder(Halt::AtTime(2))
        .agents(vec![periodic_consumer("idle", 1)])
        .build_or_panic();
    timed.run();
    assert_eq!(None, timed.halt_reason());
}

#[test]
fn sleep_overflow_does_not_wrap_or_change_mode() {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(2))
        .agents(vec![periodic_producer("sender", u64::MAX, "missing")])
        .starting_time(1)
        .build_or_panic();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| simulation.run()));
    assert!(result.is_err());
    assert_eq!(simulation.time(), 1);
    assert_eq!(
        simulation
            .find_by_name("sender")
            .map(|agent| agent.state.mode),
        Some(AgentMode::Proactive)
    );
}

#[test]
fn final_representable_tick_and_wake_time_are_allowed() {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(u64::MAX))
        .agents(vec![periodic_producer("sender", 1, "missing")])
        .starting_time(u64::MAX - 1)
        .build_or_panic();
    simulation.run();
    assert_eq!(simulation.time(), u64::MAX);
    assert_eq!(
        simulation
            .find_by_name("sender")
            .map(|agent| agent.state.mode),
        Some(AgentMode::AsleepUntil {
            until: u64::MAX,
            then: WakeMode::Proactive
        })
    );
    assert_eq!(
        simulation
            .find_by_name("sender")
            .map(SimulationAgent::produced_count),
        Some(1)
    );
}

#[test]
fn reused_producers_resolve_targets_in_each_simulation() {
    let mut first = Simulation::builder(Halt::AtTime(2))
        .agents(vec![
            periodic_producer("producer", 1, "consumer"),
            periodic_consumer("consumer", 1),
        ])
        .build_or_panic();
    first.run();
    let Some(producer) = first.find_by_name("producer") else {
        panic!("producer must exist");
    };

    // The consumer's identity from the first simulation names the bystander here.
    let mut second = Simulation::builder(Halt::AtTime(2))
        .agents(vec![
            periodic_consumer("consumer", 1),
            periodic_consumer("bystander", 1),
            proactive_agent_boxed("producer", producer.agent.clone()),
        ])
        .message_history(true)
        .build_or_panic();
    second.run();

    let Some(sent) = second.produced_for_agent("producer") else {
        panic!("producer must exist");
    };
    assert_eq!(
        vec![Some(AgentId::new(0)); 2],
        sent.iter()
            .map(|message| message.destination)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        Some(0),
        second.consumed_for_agent("bystander").map(<[Message]>::len)
    );
}

#[test]
fn average_wait_preserves_short_durations_at_large_timestamps() {
    for starting_time in [0, 1_u64 << 53, u64::MAX - 2] {
        let mut simulation = Simulation::builder(Halt::when(|simulation: &Simulation| {
            simulation
                .find_by_name("receiver")
                .is_some_and(|receiver| receiver.consumed_count() > 0)
        }))
        .agents(vec![
            periodic_producer("sender", 1, "receiver"),
            periodic_consumer("receiver", 1),
        ])
        .starting_time(starting_time)
        .build_or_panic();
        simulation.run();

        assert_eq!(
            Some(1.0_f64.to_bits()),
            simulation
                .calc_avg_wait_statistics()
                .get("receiver")
                .map(|wait| wait.to_bits()),
            "starting time: {starting_time}"
        );
    }
}

type CallbackTrace = std::sync::Arc<std::sync::Mutex<Vec<(u64, usize)>>>;

/// The tick and sender handle of a message, so payloads tell sends apart.
type Stamp = (u64, usize);

#[derive(Clone, Debug)]
struct ScheduledAgent(CallbackTrace);

impl Agent<Stamp> for ScheduledAgent {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, Stamp>) {
        locked(&self.0).push((ctx.time(), ctx.id().index()));
        if ctx.id().index() == 0 {
            ctx.send("agent-65", (ctx.time(), 0));
            ctx.sleep_for(ctx.time() % 3);
        } else {
            ctx.sleep_for(if ctx.time() < 6 { 1 } else { 100 });
        }
    }

    fn on_message(&mut self, ctx: &mut AgentContext<'_, Stamp>, _: &Message<Stamp>) {
        locked(&self.0).push((ctx.time(), ctx.id().index()));
        if ctx.time() % 4 == 1 {
            ctx.set_processing_status(MessageProcessingStatus::InProgress);
        }
        ctx.send("agent-0", (ctx.time(), ctx.id().index()));
        ctx.sleep_for(2);
    }
}

fn scheduling_scenario(metrics: bool) -> (Simulation<Stamp>, CallbackTrace) {
    let trace = CallbackTrace::default();
    let agents: Vec<_> = (0..130)
        .map(|index| {
            let initial_mode = match index {
                0 => AgentMode::Proactive,
                65 => AgentMode::Reactive.asleep_until(1),
                128 => AgentMode::Dead,
                129 => AgentMode::Reactive.asleep_until(100),
                _ => AgentMode::Proactive.asleep_until(4),
            };
            AgentInitializer {
                agent: Box::new(ScheduledAgent(trace.clone())),
                options: AgentOptions {
                    name: format!("agent-{index}"),
                    initial_mode,
                    ..Default::default()
                },
            }
        })
        .collect();
    let simulation = Simulation::builder(Halt::AtTime(12))
        .agents(agents)
        .queue_depth_metrics(metrics)
        .asleep_cycles_metric(metrics)
        .message_history(true)
        .build_or_panic();
    (simulation, trace)
}

#[test]
fn sparse_and_dense_scheduling_preserve_callbacks_and_message_state() {
    let (mut sparse, sparse_trace) = scheduling_scenario(false);
    let (mut dense, dense_trace) = scheduling_scenario(true);
    sparse.run();
    dense.run();
    let sparse_trace = locked(&sparse_trace);
    let dense_trace = locked(&dense_trace);
    assert_eq!(*dense_trace, *sparse_trace);
    drop(dense_trace);
    // A proactive agent with a message gets on_message, then on_tick.
    assert!(sparse_trace.windows(2).all(|pair| pair[0] <= pair[1]));
    assert_eq!(
        &[(0, 0), (1, 0), (1, 65), (2, 0), (2, 0)],
        &sparse_trace[..5]
    );
    drop(sparse_trace);
    assert_eq!(12, sparse.time());
    assert_eq!(Some(12), dense.asleep_cycle_count("agent-129"));
    assert_eq!(Some(0), dense.asleep_cycle_count("agent-128"));
    for (left, right) in sparse.agents().iter().zip(dense.agents()) {
        assert_eq!(right.state.mode, left.state.mode);
        assert_eq!(right.state.queue.len(), left.state.queue.len());
        assert_eq!(right.produced().len(), left.produced().len());
        assert_eq!(right.consumed().len(), left.consumed().len());
        let left_messages = left
            .state
            .queue
            .iter()
            .chain(left.produced())
            .chain(left.consumed());
        let right_messages = right
            .state
            .queue
            .iter()
            .chain(right.produced())
            .chain(right.consumed());
        for (left, right) in left_messages.zip(right_messages) {
            assert_eq!(right, left);
        }
    }
    for agent in dense.agents() {
        let changes = agent.queue_depth_metrics();
        assert_eq!(Some(changes), dense.queue_depth_metrics(agent.name()));
        assert_eq!(Some(0), changes.first().map(|c| c.time));
        assert_eq!(
            Some(agent.state.queue.len()),
            changes.last().map(|c| c.depth)
        );
    }
}

#[derive(Clone, Debug)]
struct ChangingPayloadSender;

impl Agent<Option<u8>> for ChangingPayloadSender {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, Option<u8>>) {
        ctx.send("receiver", (ctx.time() == 2).then_some(7));
    }
}

#[test]
fn repeated_sends_preserve_payloads_and_timestamps() {
    let mut simulation = Simulation::builder(Halt::AtTime(5))
        .agents(vec![
            AgentInitializer::proactive("sender", ChangingPayloadSender),
            periodic_consumer("receiver", 1),
        ])
        .message_history(true)
        .build_or_panic();
    simulation.run();

    let Some(produced) = simulation.produced_for_agent("sender") else {
        panic!("sender must exist");
    };
    assert_eq!(produced.len(), 5);
    for (time, message) in (0_u64..).zip(produced) {
        assert_eq!(message.queued_time, time);
        assert_eq!(message.completed_time, None);
        assert_eq!(message.payload, (time == 2).then_some(7));
    }

    let Some(consumed) = simulation.consumed_for_agent("receiver") else {
        panic!("receiver must exist");
    };
    assert_eq!(consumed.len(), 4);
    for (time, message) in (0_u64..).zip(consumed) {
        assert_eq!(message.source, Some(AgentId::new(0)));
        assert_eq!(message.destination, Some(AgentId::new(1)));
        assert_eq!(message.queued_time, time);
        assert_eq!(message.completed_time, Some(time + 1));
        assert_eq!(message.payload, (time == 2).then_some(7));
    }
}

#[test]
fn quiet_ticks_check_halt_before_waking_and_rebuild_state_on_resume() {
    let trace = CallbackTrace::default();
    let mut agents: Vec<_> = (0..130)
        .map(|index| AgentInitializer {
            agent: Box::new(ScheduledAgent(trace.clone())),
            options: AgentOptions {
                name: format!("agent-{index}"),
                initial_mode: AgentMode::Dead,
                ..Default::default()
            },
        })
        .collect();
    agents[65].options.initial_mode = AgentMode::Reactive.asleep_until(5);
    agents[65]
        .options
        .initial_queue
        .push_back(Message::new(0, (0, 65)));
    let mut simulation = Simulation::builder(Halt::when(|simulation: &Simulation<Stamp>| {
        simulation.find_by_name("agent-65").is_some_and(|agent| {
            (simulation.time() == 5 && agent.state.mode == AgentMode::Reactive.asleep_until(5))
                || agent.consumed_count() > 0
        })
    }))
    .agents(agents)
    .message_history(true)
    .build_or_panic();
    simulation.run();
    assert_eq!(5, simulation.time());
    assert!(locked(&trace).is_empty());
    let agent = simulation
        .find_by_name_mut("agent-65")
        .unwrap_or_else(|| panic!("missing agent"));
    assert_eq!(AgentMode::Reactive.asleep_until(5), agent.state.mode);
    agent.state.mode = AgentMode::Reactive.asleep_until(3);
    simulation.run();
    // Tick 5 retries the original message; tick 7 completes it.
    assert_eq!(8, simulation.time());
    assert_eq!(vec![(5, 65), (7, 65)], *locked(&trace));
    assert_eq!(
        Some(7),
        simulation
            .consumed_for_agent("agent-65")
            .and_then(|messages| messages[0].completed_time)
    );
}

#[test]
fn all_sleeping_agents_still_check_halt_between_wakeups() {
    let trace = CallbackTrace::default();
    let agents: Vec<_> = (0..130)
        .map(|index| {
            AgentInitializer::proactive(format!("agent-{index}"), ScheduledAgent(trace.clone()))
                .asleep_until(10)
        })
        .collect();
    let mut simulation = Simulation::builder(Halt::AtTime(3))
        .agents(agents)
        .build_or_panic();
    simulation.run();
    assert_eq!(3, simulation.time());
    assert!(locked(&trace).is_empty());
}

#[derive(Clone, Debug)]
struct SleepForever;

impl Agent<()> for SleepForever {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, ()>) {
        ctx.sleep_for(simul::DiscreteTime::MAX - ctx.time());
    }
}

#[test]
fn never_halting_runs_end_once_no_agent_can_ever_act() {
    use simul::RunOutcome;

    for asleep_metric in [false, true] {
        // Reactive consumers drain their queues (sparse past 64 agents), then
        // nothing can happen again.
        for consumers in [1, 70] {
            let mut sim = Simulation::<()>::builder(Halt::Never)
                .asleep_cycles_metric(asleep_metric)
                .agents((0..consumers).map(|index| {
                    periodic_consumer(format!("consumer-{index}"), 3)
                        .initial_queue([Message::new(0, ()), Message::new(0, ())])
                }))
                .build_or_panic();
            assert_eq!(RunOutcome::Halted, sim.run_until_yield(None));
            assert_eq!(SimulationMode::Completed, sim.mode());
            // Consumes at ticks 0 and 3, wakes to an empty queue at 6, and
            // idle tick 6 shows nothing can happen.
            assert_eq!(7, sim.time());
            assert!(
                sim.agents()
                    .iter()
                    .all(|agent| agent.state.queue.is_empty())
            );
        }

        // An agent asleep until `u64::MAX` can never act either.
        let mut sim = Simulation::<()>::builder(Halt::Never)
            .asleep_cycles_metric(asleep_metric)
            .agent(AgentInitializer::proactive("sleeper", SleepForever))
            .build_or_panic();
        sim.run();
        assert_eq!(SimulationMode::Completed, sim.mode());
        // Tick 0 puts it to sleep; idle tick 1 shows nothing can happen.
        assert_eq!(2, sim.time());
    }
}

#[test]
fn a_last_arrival_that_wakes_no_one_ends_a_never_halting_run_wherever_it_pauses() {
    // The timer set at tick 0 arrives at tick 10, when its owner is dead.
    let build = || {
        let mut simulation = Simulation::builder(Halt::Never)
            .agent(
                AgentInitializer::reactive("worker", TimeoutAgent::default())
                    .initial_queue([Message::new(0, "start")]),
            )
            .build_or_panic();
        simulation.run_until(1);
        simulation
            .find_by_name_mut("worker")
            .unwrap_or_else(|| panic!("worker"))
            .state
            .mode = AgentMode::Dead;

        simulation
    };

    for pause in 1..10 {
        let mut simulation = build();
        simulation.run_until(pause);
        simulation.run();
        assert_eq!(SimulationMode::Completed, simulation.mode());
        assert_eq!(10, simulation.time(), "pause {pause}");
    }
}

#[test]
fn pausing_a_never_halting_run_does_not_change_where_it_ends() {
    for asleep_metric in [false, true] {
        for consumers in [1, 70] {
            let build = || {
                Simulation::<()>::builder(Halt::Never)
                    .asleep_cycles_metric(asleep_metric)
                    .agents((0..consumers).map(|index| {
                        periodic_consumer(format!("consumer-{index}"), 3)
                            .initial_queue([Message::new(0, ()), Message::new(0, ())])
                    }))
                    .build_or_panic()
            };
            let asleep = |sim: &Simulation<()>| -> Vec<simul::DiscreteTime> {
                sim.agents()
                    .iter()
                    .map(simul::agent::SimulationAgent::asleep_cycle_count)
                    .collect()
            };
            let mut whole = build();
            whole.run();
            let end = whole.time();

            for pause in 1..end + 3 {
                let mut pieces = build();
                pieces.run_until(pause);

                if pause < end {
                    assert_eq!(SimulationMode::Paused, pieces.mode(), "pause {pause}");
                    assert_eq!(pause, pieces.time());
                    pieces.run();
                }

                // A pause at or past the idle end does not postpone it.
                assert_eq!(SimulationMode::Completed, pieces.mode(), "pause {pause}");
                assert_eq!(end, pieces.time(), "pause {pause}");
                assert_eq!(asleep(&whole), asleep(&pieces), "pause {pause}");
            }
        }
    }
}

#[test]
fn callback_panic_fails_the_simulation_without_waking_later_agents() {
    #[derive(Clone, Debug)]
    struct PanicTick;
    impl Agent for PanicTick {
        fn on_message(&mut self, _: &mut AgentContext, _: &Message) {}
        fn on_tick(&mut self, _: &mut AgentContext) {
            panic!("callback failed");
        }
    }
    let mut agents: Vec<_> = (0..130)
        .map(|index| {
            // Only agent 65 is due to wake; the rest sleep for the whole run.
            let wake = if index == 65 { 0 } else { u64::MAX };
            periodic_consumer(format!("agent-{index}"), 1).asleep_until(wake)
        })
        .collect();
    agents[0] = AgentInitializer::proactive("agent-0", PanicTick);
    let mut simulation = Simulation::builder(Halt::Never)
        .agents(agents)
        .build_or_panic();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| simulation.run()));
    assert!(result.is_err());
    assert_eq!(SimulationMode::Failed, simulation.mode());
    assert_eq!(
        Some(AgentMode::Reactive.asleep_until(0)),
        simulation
            .find_by_name("agent-65")
            .map(|agent| agent.state.mode)
    );
    let rerun = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| simulation.run()));
    assert!(rerun.is_err(), "a failed simulation must refuse to run");
    assert_eq!(0, simulation.time());
}

#[test]
fn a_panic_keeps_the_asleep_cycles_counted_before_it() {
    /// Acts every tick and panics at tick 40.
    #[derive(Clone, Debug)]
    struct PanicLater;
    impl Agent for PanicLater {
        fn on_tick(&mut self, ctx: &mut AgentContext) {
            assert!(ctx.time() < 40, "callback failed");
        }
    }

    // The engine visits few agents every tick and tracks many by a schedule.
    for sleepers in [1, 100] {
        let mut simulation =
            Simulation::builder(Halt::AtTime(1_000))
                .asleep_cycles_metric(true)
                .agent(AgentInitializer::proactive("panics", PanicLater))
                .agents((0..sleepers).map(|index| {
                    periodic_consumer(format!("sleeper-{index}"), 1).asleep_until(500)
                }))
                .build_or_panic();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| simulation.run()));
        assert!(result.is_err());
        assert_eq!(40, simulation.time());
        assert_eq!(
            Some(40),
            simulation.asleep_cycle_count("sleeper-0"),
            "{sleepers} sleepers"
        );
    }
}

#[derive(Clone, Debug, Default)]
struct TickCounter {
    ticks: u64,
}

impl Agent for TickCounter {
    fn on_tick(&mut self, _ctx: &mut AgentContext) {
        self.ticks += 1;
    }
}

#[test]
fn finished_agents_read_back_as_their_own_type() {
    let mut simulation = Simulation::builder(Halt::AtTime(5))
        .agents(vec![
            periodic_consumer("idle", 1),
            AgentInitializer::proactive("counter", TickCounter::default()),
        ])
        .build_or_panic();
    simulation.run();

    let counter = simulation.find_by_name("counter");
    assert_eq!(
        Some(5),
        counter
            .and_then(|agent| agent.downcast_ref::<TickCounter>())
            .map(|counter| counter.ticks)
    );
    assert!(
        counter
            .and_then(|agent| agent.downcast_ref::<HaltImmediately>())
            .is_none(),
        "another agent type does not match"
    );
}

#[test]
fn run_until_pauses_at_its_tick_unless_the_run_ends_first() {
    let mut simulation = Simulation::builder(Halt::AtTime(10))
        .agents(vec![AgentInitializer::proactive(
            "counter",
            TickCounter::default(),
        )])
        .build_or_panic();
    let ticks = |simulation: &Simulation| {
        simulation
            .find_by_name("counter")
            .and_then(|agent| agent.downcast_ref::<TickCounter>())
            .map(|counter| counter.ticks)
    };
    simulation.run_until(4);
    assert_eq!((4, Some(4)), (simulation.time(), ticks(&simulation)));
    assert_eq!(SimulationMode::Paused, simulation.mode());
    simulation.run_until(4);
    assert_eq!(
        Some(4),
        ticks(&simulation),
        "a past or current tick runs nothing"
    );
    simulation.run_until(20);
    assert_eq!((10, Some(10)), (simulation.time(), ticks(&simulation)));
    assert_eq!(SimulationMode::Completed, simulation.mode());

    let mut interrupted = Simulation::builder(Halt::Never)
        .agents(vec![AgentInitializer::proactive("halter", HaltImmediately)])
        .build_or_panic();
    interrupted.run_until(5);
    assert_eq!(1, interrupted.time());
    assert_eq!(SimulationMode::Completed, interrupted.mode());
    assert_eq!(Some("done"), interrupted.halt_reason());

    // Skipping quiet ticks toward a far wake-up stops at the pause instead.
    let mut sleeping = Simulation::<()>::builder(Halt::Never)
        .agents(vec![
            periodic_consumer("sleeper", 1).asleep_until(1_000_000),
        ])
        .build_or_panic();
    sleeping.run_until(999_000);
    assert_eq!(999_000, sleeping.time());
    assert_eq!(SimulationMode::Paused, sleeping.mode());
}

/// Serves for a geometric number of ticks whose mean changes at `switch_at`.
#[derive(Clone, Debug)]
struct SwitchingServer {
    switch_at: u64,
    before: f64,
    after: f64,
}

impl Agent for SwitchingServer {
    fn on_message(&mut self, ctx: &mut AgentContext, _msg: &Message) {
        let mean = if ctx.time() < self.switch_at {
            self.before
        } else {
            self.after
        };
        let unit = 1.0 - ctx.rng().uniform_f64();
        let extra = (unit.ln() / (-mean.recip()).ln_1p()).floor();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        ctx.sleep_for(extra as u64 + 1);
    }
}

#[test]
fn forked_branches_match_runs_that_took_their_branch_from_the_start() {
    const DECIDE: u64 = 3_000;
    let model = |after: f64| {
        Simulation::builder(Halt::AtTime(6_000))
            .agents(vec![
                simul::agent::geometric_producer("source", 4.0, "server"),
                AgentInitializer::reactive(
                    "server",
                    SwitchingServer {
                        switch_at: DECIDE,
                        before: 3.6,
                        after,
                    },
                ),
            ])
            .seed(simul::experiment::MasterSeed::from_u64(11))
            .build_or_panic()
    };
    let mut trunk = model(3.6);
    trunk.run_until(DECIDE);
    for after in [2.0, 3.0, 3.9] {
        let mut branch = trunk.clone();
        let server = branch
            .find_by_name_mut("server")
            .unwrap_or_else(|| panic!("the server exists"));
        assert!(server.downcast_mut::<TickCounter>().is_none());
        server
            .downcast_mut::<SwitchingServer>()
            .unwrap_or_else(|| panic!("the server is a SwitchingServer"))
            .after = after;
        branch.run();

        let mut direct = model(after);
        direct.run();
        assert_eq!(
            format!("{:?} {}", direct.agents(), direct.time()),
            format!("{:?} {}", branch.agents(), branch.time()),
            "branch after = {after}"
        );
    }
}

/// Sends `(tick, delay, payload)` steps to agent 1; delay 0 means `send_to`.
#[derive(Clone, Debug)]
struct ScriptedSender(Vec<(u64, u64, u8)>);

impl Agent<u8> for ScriptedSender {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, u8>) {
        for &(tick, delay, payload) in &self.0 {
            if tick != ctx.time() {
                continue;
            }
            if delay == 0 {
                ctx.send_to(AgentId::new(1), payload);
            } else {
                ctx.send_after(delay, AgentId::new(1), payload);
            }
        }
    }
}

/// Logs `(tick, payload, queued_time)` for each message it handles.
#[derive(Clone, Debug, Default)]
struct Inbox(Vec<(u64, u8, u64)>);

impl Agent<u8> for Inbox {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, u8>, msg: &Message<u8>) {
        self.0.push((ctx.time(), msg.payload, msg.queued_time));
    }
}

fn delayed_run(halt_at: u64) -> Simulation<u8> {
    let script = vec![(0, 3, 1), (0, 0, 2), (2, 0, 3)];
    let mut simulation = Simulation::builder(Halt::AtTime(halt_at))
        .agents(vec![
            AgentInitializer::proactive("sender", ScriptedSender(script)),
            AgentInitializer::reactive("inbox", Inbox::default()),
        ])
        .build_or_panic();
    simulation.run();
    simulation
}

fn inbox(simulation: &Simulation<u8>) -> Vec<(u64, u8, u64)> {
    agent_as::<Inbox, _>(simulation, "inbox").0.clone()
}

#[test]
fn delayed_messages_arrive_after_their_delay_ahead_of_later_sends() {
    // Message 1 arrives at tick 3 with message 3, but was sent first; the
    // inbox takes one message per tick, so message 3 waits until tick 4.
    assert_eq!(
        vec![(1, 2, 0), (3, 1, 2), (4, 3, 2)],
        inbox(&delayed_run(10))
    );

    let halted = delayed_run(2);
    assert_eq!(vec![(1, 2, 0)], inbox(&halted));
    assert_eq!(
        vec![(1, 2)],
        halted
            .in_flight()
            .map(|message| (message.payload, message.queued_time))
            .collect::<Vec<_>>(),
        "a halted run keeps messages that have not arrived"
    );
    assert_eq!(
        Some(2),
        halted
            .find_by_name("sender")
            .map(SimulationAgent::produced_count),
        "a delayed message counts as sent when it is sent"
    );
}

#[derive(Clone, Debug)]
struct ZeroDelay;

impl Agent for ZeroDelay {
    fn on_tick(&mut self, ctx: &mut AgentContext) {
        ctx.send_after(0, ctx.id(), ());
    }
}

#[test]
#[should_panic(expected = "a message cannot arrive in the tick it is sent")]
fn delayed_messages_need_a_positive_delay() {
    let mut simulation = Simulation::builder(Halt::AtTime(1))
        .agents(vec![AgentInitializer::proactive("sender", ZeroDelay)])
        .build_or_panic();
    simulation.run();
}

/// Sends one delayed message to agent 1 at tick 0, then sleeps for good.
#[derive(Clone, Debug)]
struct SendOnceThenSleep;

impl Agent<u8> for SendOnceThenSleep {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, u8>) {
        ctx.send_after(50, AgentId::new(1), 9);
        ctx.sleep_for(1_000);
    }
}

#[test]
fn skipping_quiet_ticks_stops_at_the_next_arrival() {
    // Beyond 64 agents the sparse schedule serves the run instead of scans.
    for idle in [0, 100] {
        let mut agents = vec![
            AgentInitializer::proactive("sender", SendOnceThenSleep),
            AgentInitializer::reactive("inbox", Inbox::default()),
        ];
        agents.extend((0..idle).map(|i| periodic_consumer(format!("idle-{i}"), 1)));
        let mut simulation = Simulation::builder(Halt::AtTime(100))
            .agents(agents)
            .build_or_panic();
        simulation.run();
        assert_eq!(vec![(50, 9, 49)], inbox(&simulation), "{idle} idle agents");
    }
}

#[test]
fn delayed_message_arriving_at_max_tick_is_delivered() {
    let start = u64::MAX - 2;
    let script = vec![(start, 2, 7)];
    let mut simulation = Simulation::builder(Halt::AtTime(u64::MAX))
        .agents(vec![
            AgentInitializer::proactive("sender", ScriptedSender(script)),
            AgentInitializer::reactive("inbox", Inbox::default()),
        ])
        .starting_time(start)
        .build_or_panic();
    simulation.run();
    assert_eq!(0, simulation.in_flight().count());
    let queued: Vec<(u8, u64)> = simulation
        .find_by_name("inbox")
        .map(|agent| {
            agent
                .state
                .queue
                .iter()
                .map(|message| (message.payload, message.queued_time))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(vec![(7, u64::MAX - 1)], queued);
}

/// Keeps one draw per tick from its agent stream.
#[derive(Clone, Debug, Default)]
struct Sampler(Vec<u64>);

impl Agent for Sampler {
    fn on_tick(&mut self, ctx: &mut AgentContext) {
        self.0.push(ctx.rng().next_u64());
    }
}

/// The sampler's draws for two candidates, two replications each, in trial
/// order: candidate 0 replications 0 and 1, then candidate 1.
fn trial_draws(common_random_group: u64) -> Vec<Option<Vec<u64>>> {
    use simul::experiment::{CandidateId, FixedReplications, MasterSeed, run_serial};
    let schedule = FixedReplications::new(2, common_random_group);
    let trials = schedule
        .trials(CandidateId::new(0), ())
        .chain(schedule.trials(CandidateId::new(1), ()));
    let records = run_serial(MasterSeed::from_u64(5), trials, |(), context| {
        let mut simulation = Simulation::builder(Halt::AtTime(3))
            .agents(vec![AgentInitializer::proactive(
                "sampler",
                Sampler::default(),
            )])
            .trial(context)
            .build_or_panic();
        simulation.run();
        let sampler = simulation.find_by_name("sampler");
        Ok::<_, std::convert::Infallible>(
            sampler
                .and_then(|agent| agent.downcast_ref::<Sampler>())
                .map(|sampler| sampler.0.clone()),
        )
    })
    .unwrap_or_else(|error| panic!("{error}"));
    records
        .into_iter()
        .map(|record| match record.result {
            Ok(draws) => draws,
            Err(never) => match never {},
        })
        .collect()
}

#[test]
fn trial_seeds_pair_candidates_and_vary_by_replication() {
    let draws = trial_draws(1);
    assert_eq!(4, draws.len());
    assert!(draws[0].as_ref().is_some_and(|draws| draws.len() == 3));
    assert_eq!(
        draws[0], draws[2],
        "candidates in one group share replication 0"
    );
    assert_eq!(
        draws[1], draws[3],
        "candidates in one group share replication 1"
    );
    assert_ne!(draws[0], draws[1], "each replication draws afresh");
    assert_ne!(
        draws[0],
        trial_draws(2)[0],
        "another group draws differently"
    );
}

#[test]
fn sleeping_agents_wake_into_the_mode_they_slept_from() {
    assert_eq!(
        AgentMode::AsleepUntil {
            until: 5,
            then: WakeMode::Reactive
        },
        periodic_consumer::<()>("consumer", 1)
            .asleep_until(5)
            .options
            .initial_mode
    );
    assert_eq!(
        AgentMode::AsleepUntil {
            until: 5,
            then: WakeMode::Proactive
        },
        periodic_producer::<()>("producer", 1, "consumer")
            .asleep_until(5)
            .options
            .initial_mode
    );
    assert_eq!(AgentMode::Dead, AgentMode::Dead.asleep_until(5));

    // A reactive consumer switched to proactive between runs sleeps from, and
    // so wakes back into, proactive.
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(10))
        .agents(vec![periodic_consumer("consumer", 2)])
        .build_or_panic();
    let consumer_id = simulation
        .agent_id("consumer")
        .unwrap_or_else(|| panic!("missing agent"));
    let consumer = simulation
        .agent_mut(consumer_id)
        .unwrap_or_else(|| panic!("missing agent"));
    consumer.state.mode = AgentMode::Proactive;
    consumer.state.queue.push_back(Message::new(0, ()));
    simulation.run_until(1);
    assert_eq!(
        Some(AgentMode::AsleepUntil {
            until: 2,
            then: WakeMode::Proactive
        }),
        simulation.find_by_name("consumer").map(|a| a.state.mode)
    );
    simulation.run_until(3);
    assert_eq!(
        Some(AgentMode::Proactive),
        simulation.find_by_name("consumer").map(|a| a.state.mode)
    );
}

/// Sends one delayed and one next-tick message to an identity outside the
/// simulation at tick 0.
#[derive(Clone, Debug)]
struct SendToNobody;

impl Agent<u8> for SendToNobody {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, u8>) {
        if ctx.time() == 0 {
            ctx.send_after(5, AgentId::new(7), 1);
            ctx.send_after(1, AgentId::new(7), 2);
        }
    }
}

#[test]
fn delayed_messages_to_unknown_identities_count_as_sent_but_never_fly() {
    let mut simulation = Simulation::builder(Halt::AtTime(10))
        .agents(vec![AgentInitializer::proactive("sender", SendToNobody)])
        .message_history(true)
        .build_or_panic();
    simulation.run_until(1);
    assert_eq!(0, simulation.in_flight().len());
    simulation.run();
    let Some(produced) = simulation.produced_for_agent("sender") else {
        panic!("sender must exist");
    };
    assert_eq!(
        vec![(1, 4, None), (2, 0, None)],
        produced
            .iter()
            .map(|message| (message.payload, message.queued_time, message.destination))
            .collect::<Vec<_>>()
    );
}

/// Sends a message to an identity outside the simulation and takes it back in
/// the same callback.
#[derive(Clone, Debug)]
struct RetractFromNobody {
    delay: simul::DiscreteTime,
}

impl Agent<u8> for RetractFromNobody {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, u8>) {
        let timer = ctx.send_after(self.delay, AgentId::new(7), 1);
        ctx.cancel_timer(timer);
    }
}

#[test]
fn cancelling_a_send_to_nobody_does_not_hide_it_from_the_policy() {
    use simul::UnknownDestinationPolicy;
    use simul::trace::TraceEventKind;

    for delay in [1, 2] {
        let build = |policy| {
            Simulation::builder(Halt::AtTime(3))
                .agent(AgentInitializer::proactive(
                    "sender",
                    RetractFromNobody { delay },
                ))
                .unknown_destination_policy(policy)
                .trace(true)
                .build_or_panic()
        };

        let mut dropped = build(UnknownDestinationPolicy::Drop);
        dropped.run();
        assert_eq!(3, dropped.unknown_destination_count(), "delay {delay}");
        // The message never flew, so there was nothing to cancel.
        assert!(dropped.trace().is_some_and(|trace| {
            trace
                .events()
                .iter()
                .all(|event| !matches!(event.kind, TraceEventKind::TimerCancelled { .. }))
        }));

        let mut halted = build(UnknownDestinationPolicy::Halt);
        halted.run();
        assert_eq!(
            Some("unknown destination sent by 'sender' at tick 0"),
            halted.halt_reason(),
            "delay {delay}"
        );

        let mut panicked = build(UnknownDestinationPolicy::Panic);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| panicked.run()));
        assert!(outcome.is_err(), "delay {delay}");
        assert_eq!(SimulationMode::Failed, panicked.mode());
    }
}

#[test]
fn find_agent_and_all_agents_inspect_agents_by_reference() {
    let mut simulation = Simulation::<()>::builder(Halt::AtTime(3))
        .agents([
            periodic_producer("producer", 1, "consumer"),
            periodic_consumer("consumer", 1),
        ])
        .build_or_panic();
    simulation.run();

    assert_eq!(
        Some("consumer"),
        simulation
            .find_agent(|agent| agent.consumed_count() > 0)
            .map(SimulationAgent::name)
    );
    assert!(
        simulation
            .find_agent(|agent| agent.name() == "missing")
            .is_none()
    );
    assert!(simulation.all_agents(|agent| agent.state.mode != AgentMode::Dead));
    assert!(!simulation.all_agents(|agent| agent.consumed_count() > 0));
}

#[derive(Clone, Debug, Default)]
struct TimeoutAgent {
    pending: Option<simul::agent::TimerId>,
    received: Vec<(simul::DiscreteTime, &'static str)>,
}

impl Agent<&'static str> for TimeoutAgent {
    fn on_message(
        &mut self,
        ctx: &mut AgentContext<'_, &'static str>,
        msg: &Message<&'static str>,
    ) {
        self.received.push((ctx.time(), msg.payload));
        match msg.payload {
            "start" => {
                let timer = ctx.send_after(10, ctx.id(), "timeout");
                assert_eq!(ctx.time() + 10, timer.arrival());
                self.pending = Some(timer);
            }
            "start_and_cancel_same_tick" => {
                let t1 = ctx.send_after(1, ctx.id(), "one_tick");
                let t5 = ctx.send_after(5, ctx.id(), "five_tick");
                ctx.cancel_timer(t1);
                ctx.cancel_timer(t5);
            }
            "complete" => {
                if let Some(timer) = self.pending.take() {
                    ctx.cancel_timer(timer);
                }
            }
            _ => {}
        }
    }
}

/// What the `TimeoutAgent` named "worker" received.
fn received<'a>(
    simulation: &'a Simulation<&'static str>,
) -> &'a [(simul::DiscreteTime, &'static str)] {
    &agent_as::<TimeoutAgent, _>(simulation, "worker").received
}

#[test]
fn cancellable_timers_prevent_delivery_including_next_tick_and_same_tick() {
    // Schedule timeout for tick 10 at tick 0; complete at tick 9 (just before arrival at 10).
    let mut sim = Simulation::builder(Halt::AtTime(20))
        .agent(
            AgentInitializer::reactive("worker", TimeoutAgent::default())
                .initial_queue([Message::new(0, "start")]),
        )
        .build_or_panic();
    sim.run_until(9);
    assert_eq!(1, sim.in_flight().len());
    let pending = agent_as::<TimeoutAgent, _>(&sim, "worker")
        .pending
        .unwrap_or_else(|| panic!("expected pending timer"));
    assert!(sim.is_timer_pending(pending));

    // Branch A: cancel via AgentContext at tick 9 (right before delivery at tick 10).
    let mut branch_a = sim.clone();
    branch_a
        .find_by_name_mut("worker")
        .unwrap_or_else(|| panic!("worker"))
        .state
        .queue
        .push_back(Message::new(9, "complete"));
    branch_a.run();
    assert_eq!(0, branch_a.in_flight().len());
    assert_eq!(&[(0, "start"), (9, "complete")], received(&branch_a));

    // Branch B: cancel directly on Simulation between runs.
    let mut branch_b = sim.clone();
    assert!(branch_b.cancel_timer(pending));
    assert!(!branch_b.cancel_timer(pending));
    assert!(!branch_b.is_timer_pending(pending));
    branch_b.run();
    assert_eq!(&[(0, "start")], received(&branch_b));

    // Original trunk still delivers the timeout at tick 10.
    sim.run();
    assert_eq!(&[(0, "start"), (10, "timeout")], received(&sim));

    // Same-tick cancellation suppresses both delay == 1 and delay > 1 timers.
    let mut same_tick = Simulation::builder(Halt::AtTime(10))
        .agent(
            AgentInitializer::reactive("worker", TimeoutAgent::default())
                .initial_queue([Message::new(0, "start_and_cancel_same_tick")]),
        )
        .build_or_panic();
    same_tick.run();
    assert_eq!(0, same_tick.in_flight().len());
    assert_eq!(&[(0, "start_and_cancel_same_tick")], received(&same_tick));
}

#[test]
fn same_tick_timer_cancellations_are_traced_for_every_delay() {
    use simul::trace::TraceEventKind;

    let mut sim = Simulation::builder(Halt::AtTime(10))
        .trace(true)
        .agent(
            AgentInitializer::reactive("worker", TimeoutAgent::default())
                .initial_queue([Message::new(0, "start_and_cancel_same_tick")]),
        )
        .build_or_panic();
    sim.run();
    let trace = sim
        .take_trace()
        .unwrap_or_else(|| panic!("tracing was enabled"));
    let cancelled: Vec<simul::DiscreteTime> = trace
        .events()
        .iter()
        .filter_map(|event| {
            if let TraceEventKind::TimerCancelled { timer } = &event.kind {
                Some(timer.arrival())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(vec![1, 5], cancelled);
}

#[test]
fn traced_sleeps_name_the_tick_the_agent_wakes() {
    use simul::trace::TraceEventKind;

    for period in [0, 1, 3] {
        let mut sim = Simulation::<()>::builder(Halt::AtTime(10))
            .trace(true)
            .agent(periodic_producer("producer", period, "nobody"))
            .build_or_panic();
        sim.run();
        let trace = sim
            .take_trace()
            .unwrap_or_else(|| panic!("tracing was enabled"));
        let mut promised = Vec::new();
        let mut woke = Vec::new();

        for event in trace.events() {
            if let TraceEventKind::AgentSlept { until } = event.kind {
                promised.push(until);
            } else if event.kind == TraceEventKind::AgentWoke {
                woke.push(event.time);
            }
        }

        // The run ends before the last sleep does.
        assert_eq!(woke, promised[..woke.len()], "period {period}");
        assert_eq!(woke.len() + 1, promised.len(), "period {period}");
    }
}

#[test]
fn cancelled_timer_does_not_defeat_quiet_tick_skipping_or_sparse_scheduling() {
    // Schedule a far-future timer (tick 1_000_000) and cancel it at tick 1 under
    // >64 agents (sparse mode) so the engine skips cleanly to tick 10_000_000.
    let mut builder = Simulation::builder(Halt::AtTime(10_000_000)).agent(
        AgentInitializer::reactive("worker", TimeoutAgent::default())
            .initial_queue([Message::new(0, "start"), Message::new(1, "complete")]),
    );
    for idx in 0..70 {
        builder = builder.agent(AgentInitializer::reactive(
            format!("idle-{idx}"),
            TimeoutAgent::default(),
        ));
    }
    let mut sim = builder.build_or_panic();
    sim.run();
    assert_eq!(10_000_000, sim.time());
    assert_eq!(&[(0, "start"), (1, "complete")], received(&sim));
}

#[test]
fn unknown_destination_policy_counts_halts_or_panics() {
    use simul::UnknownDestinationPolicy;

    // Default Drop counts unknown sends without halting.
    let unknown_sender = || {
        Simulation::<()>::builder(Halt::AtTime(5)).agent(periodic_producer("sender", 1, "missing"))
    };
    let mut dropped = unknown_sender().build_or_panic();
    assert_eq!(
        UnknownDestinationPolicy::Drop,
        dropped.unknown_destination_policy()
    );
    dropped.run();
    assert_eq!(SimulationMode::Completed, dropped.mode());
    assert_eq!(None, dropped.halt_reason());
    assert_eq!(5, dropped.unknown_destination_count());

    // Halt stops after the first offending tick with a clear halt reason.
    let mut halted = unknown_sender()
        .unknown_destination_policy(UnknownDestinationPolicy::Halt)
        .build_or_panic();
    halted.run();
    assert_eq!(SimulationMode::Completed, halted.mode());
    assert_eq!(1, halted.time());
    assert_eq!(1, halted.unknown_destination_count());
    assert_eq!(
        Some("unknown destination sent by 'sender' at tick 0"),
        halted.halt_reason()
    );

    // Delayed send to an unknown AgentId also triggers Halt.
    let mut delayed_halted = Simulation::builder(Halt::AtTime(10))
        .agent(AgentInitializer::proactive("delayed_sender", SendToNobody))
        .unknown_destination_policy(UnknownDestinationPolicy::Halt)
        .build_or_panic();
    delayed_halted.run();
    assert_eq!(SimulationMode::Completed, delayed_halted.mode());
    assert_eq!(1, delayed_halted.time());
    assert_eq!(2, delayed_halted.unknown_destination_count());
    assert_eq!(
        Some("unknown destination sent by 'delayed_sender' at tick 0"),
        delayed_halted.halt_reason()
    );

    // Panic marks the simulation Failed.
    let mut panicked = unknown_sender()
        .unknown_destination_policy(UnknownDestinationPolicy::Panic)
        .build_or_panic();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| panicked.run()));
    assert!(outcome.is_err());
    assert_eq!(SimulationMode::Failed, panicked.mode());
}

#[derive(Clone, Debug, Default)]
struct BatchWorker {
    seen: Vec<(simul::DiscreteTime, u32, u64)>,
    sleep_on: Option<u32>,
    in_progress_once: Option<u32>,
}

impl Agent<u32> for BatchWorker {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, u32>, msg: &Message<u32>) {
        let draw = ctx.rng().next_u64();
        self.seen.push((ctx.time(), msg.payload, draw));
        if self.in_progress_once == Some(msg.payload) {
            self.in_progress_once = None;
            ctx.set_processing_status(MessageProcessingStatus::InProgress);
            return;
        }
        if self.sleep_on == Some(msg.payload) {
            ctx.sleep_for(3);
        }
    }
}

/// The `(tick, payload)` of each message the `BatchWorker` named "worker" saw.
fn seen_times(simulation: &Simulation<u32>) -> Vec<(simul::DiscreteTime, u32)> {
    agent_as::<BatchWorker, _>(simulation, "worker")
        .seen
        .iter()
        .map(|&(t, p, _)| (t, p))
        .collect()
}

#[test]
fn multi_message_drain_handles_bursts_limits_sleep_in_progress_and_sparse_mode() {
    use simul::agent::MessageDrain;
    use std::num::NonZeroUsize;

    let initial: Vec<Message<u32>> = (0..5).map(|i| Message::new(0, i)).collect();

    // MessageDrain::All drains all 5 messages on tick 0 with distinct rng draws.
    let mut all_sim = Simulation::builder(Halt::AtTime(5))
        .agent(
            AgentInitializer::reactive("worker", BatchWorker::default())
                .drain_all_messages()
                .initial_queue(initial.clone()),
        )
        .queue_depth_metrics(true)
        .build_or_panic();
    all_sim.run();
    let all_worker = agent_as::<BatchWorker, _>(&all_sim, "worker");
    assert_eq!(5, all_worker.seen.len());
    assert!(all_worker.seen.iter().all(|(t, _, _)| *t == 0));
    let unique_draws: std::collections::BTreeSet<u64> =
        all_worker.seen.iter().map(|(_, _, d)| *d).collect();
    assert_eq!(
        5,
        unique_draws.len(),
        "each drained message gets a fresh rng window"
    );

    // MessageDrain::UpTo(2) processes 2 on tick 0, 2 on tick 1, 1 on tick 2.
    let mut bounded = Simulation::builder(Halt::AtTime(5))
        .agent(
            AgentInitializer::reactive("worker", BatchWorker::default())
                .drain_messages(MessageDrain::UpTo(
                    NonZeroUsize::new(2).unwrap_or_else(|| panic!("nonzero")),
                ))
                .initial_queue(initial),
        )
        .build_or_panic();
    bounded.run();
    let bounded_times = seen_times(&bounded);
    assert_eq!(vec![(0, 0), (0, 1), (1, 2), (1, 3), (2, 4)], bounded_times);
}

#[test]
fn multi_message_drain_stops_on_sleep_or_in_progress_and_matches_sparse_mode() {
    // Beyond 64 agents the sparse schedule serves the run instead of scans.
    let run =
        |idle: usize| {
            let worker = BatchWorker {
                seen: Vec::new(),
                sleep_on: Some(1),
                in_progress_once: Some(3),
            };
            let mut agents = vec![
                AgentInitializer::reactive("worker", worker)
                    .drain_all_messages()
                    .initial_queue((0..5).map(|i| Message::new(0, i))),
            ];
            agents.extend((0..idle).map(|idx| {
                AgentInitializer::reactive(format!("idle-{idx}"), BatchWorker::default())
            }));
            let mut simulation = Simulation::builder(Halt::AtTime(10))
                .agents(agents)
                .build_or_panic();
            simulation.run();
            seen_times(&simulation)
        };
    // Sleep and InProgress both stop draining mid-tick.
    // Tick 0: 0 (Done), 1 (Done + sleep_for(3) -> stops drain, wakes at tick 3).
    // Tick 3: 2 (Done), 3 (InProgress -> pushed back, stops drain).
    // Tick 4: 3 (Done), 4 (Done).
    let controlled_times = run(0);
    assert_eq!(
        vec![(0, 0), (0, 1), (3, 2), (3, 3), (4, 3), (4, 4)],
        controlled_times
    );
    assert_eq!(controlled_times, run(70), "sparse matches dense");
}

#[test]
fn structured_trace_records_events_exports_jsonl_and_perfetto_without_perturbing_run() {
    use simul::trace::TraceEventKind;

    let model = || {
        Simulation::<()>::builder(Halt::AtTime(10)).agents([
            periodic_producer("producer", 2, "consumer"),
            periodic_consumer("consumer", 3),
        ])
    };
    let mut plain = model().build_or_panic();
    plain.run();

    let mut traced = model().trace_with_payloads(true).build_or_panic();
    traced.run();

    // Tracing never alters simulation counts or final tick.
    assert_eq!(plain.time(), traced.time());
    assert_eq!(
        plain.calc_produced_len_statistics(),
        traced.calc_produced_len_statistics()
    );
    assert_eq!(
        plain.calc_consumed_len_statistics(),
        traced.calc_consumed_len_statistics()
    );
    assert_eq!(
        plain.calc_queue_len_statistics(),
        traced.calc_queue_len_statistics()
    );

    let trace = traced.trace().unwrap_or_else(|| panic!("expected trace"));
    let kinds: [fn(&TraceEventKind) -> bool; 5] = [
        |kind| matches!(kind, TraceEventKind::MessageSent { .. }),
        |kind| matches!(kind, TraceEventKind::MessageDelivered { .. }),
        |kind| matches!(kind, TraceEventKind::MessageConsumed { .. }),
        |kind| matches!(kind, TraceEventKind::AgentSlept { .. }),
        |kind| matches!(kind, TraceEventKind::AgentWoke),
    ];
    for (index, kind) in kinds.into_iter().enumerate() {
        assert!(
            trace.events().iter().any(|event| kind(&event.kind)),
            "event kind {index} missing"
        );
    }

    let jsonl = trace.to_jsonl();
    assert_eq!(trace.len(), jsonl.lines().count());
    let perfetto = trace.to_perfetto_json();
    assert!(perfetto.contains(r#""name":"producer""#));
    assert!(perfetto.contains(r#""name":"consumer""#));
    assert!(perfetto.contains(r#""name":"queue_depth""#));

    // Dynamic tracing after run_until captures only events in the enabled window.
    let mut windowed = model().build_or_panic();
    windowed.run_until(6);
    assert!(windowed.trace().is_none());
    windowed.enable_trace();
    windowed.run();
    let window_trace = windowed
        .take_trace()
        .unwrap_or_else(|| panic!("expected dynamic trace"));
    assert!(!window_trace.is_empty());
    assert!(window_trace.events().iter().all(|e| e.time >= 6));
    assert!(windowed.trace().is_none());
}

#[test]
fn forensic_replay_reports_only_the_window_of_an_already_traced_run() {
    use simul::trace::{ReplayWindow, forensic_replay};

    let mut sim = Simulation::<()>::builder(Halt::AtTime(40))
        .trace(true)
        .agents([
            periodic_producer("producer", 2, "consumer"),
            periodic_consumer("consumer", 2),
        ])
        .build_or_panic();
    sim.run_until(10);
    assert!(sim.trace().is_some_and(|trace| !trace.is_empty()));

    let report = forensic_replay(sim, ReplayWindow::before(30, 5));
    assert_eq!(25, report.trace_started_at);
    assert!(!report.trace.is_empty());
    assert!(report.trace.events().iter().all(|event| event.time >= 25));
}

#[derive(Clone, Debug)]
struct DecisionAgent {
    mode_gain: f64,
    total_reward: f64,
    decision_ticks: Vec<simul::DiscreteTime>,
}

impl Agent<()> for DecisionAgent {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, ()>) {
        let noise = ctx.rng().uniform_f64() * 10.0;
        self.total_reward += self.mode_gain + noise;
        if self.decision_ticks.contains(&ctx.time()) {
            ctx.yield_control("choose_mode");
        }
    }
}

/// Sets the gain of the `DecisionAgent` named "actor".
fn set_gain(simulation: &mut Simulation, gain: f64) {
    simulation
        .find_by_name_mut("actor")
        .and_then(|actor| actor.downcast_mut::<DecisionAgent>())
        .unwrap_or_else(|| panic!("actor must exist with the expected type"))
        .mode_gain = gain;
}

fn total_reward(simulation: &Simulation) -> f64 {
    agent_as::<DecisionAgent, _>(simulation, "actor").total_reward
}

#[test]
fn yield_control_and_counterfactual_branch_replications_support_external_planning() {
    use simul::experiment::{
        CandidateId, FailurePolicy, FixedReplications, MasterSeed, NonFinitePolicy,
        compare_paired_candidates,
    };
    use simul::{RunOutcome, evaluate_branch_replications};

    let mut sim = Simulation::<()>::builder(Halt::AtTime(20))
        .seed(MasterSeed::from_u64(11))
        .agent(AgentInitializer::proactive(
            "actor",
            DecisionAgent {
                mode_gain: 0.0,
                total_reward: 0.0,
                decision_ticks: vec![5],
            },
        ))
        .build_or_panic();

    // Runs until tick 5 finishes (so sim.time() == 6) and yields control.
    let outcome = sim.run_until_yield(None);
    assert_eq!(
        RunOutcome::Yielded {
            agent: AgentId::new(0),
            tag: "choose_mode".into(),
        },
        outcome
    );
    assert_eq!(SimulationMode::Paused, sim.mode());
    assert_eq!(Some("choose_mode"), sim.yield_tag());
    assert_eq!(Some(AgentId::new(0)), sim.yielded_by());
    assert_eq!(6, sim.time());

    // Single-seed deterministic branch rollout from the yielded snapshot.
    let single = sim.rollout_branches(
        &[1.0_f64, 4.0_f64],
        |branch, &gain| set_gain(branch, gain),
        total_reward,
    );
    assert!(single[1] > single[0]);

    // CRN-paired stochastic future rollouts across 16 independent future seeds.
    let records = evaluate_branch_replications(
        &sim,
        MasterSeed::from_u64(999),
        FixedReplications::new(16, 1),
        &[1.0_f64, 4.0_f64],
        |branch, &gain| set_gain(branch, gain),
        |branch| Ok::<f64, ()>(total_reward(branch)),
    )
    .unwrap_or_else(|error| panic!("{error}"));

    let paired = compare_paired_candidates(
        &records,
        CandidateId::new(0),
        CandidateId::new(1),
        |&v| v,
        FailurePolicy::RejectCandidate,
        NonFinitePolicy::RejectCandidate,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(paired.is_common_random_paired());
    assert_eq!(16, paired.challenger_wins());
    // 14 remaining ticks * (4.0 - 1.0) = exactly 42.0 gain on every CRN future.
    assert!((paired.difference().mean() - 42.0).abs() < 1e-12);

    // Commit winning action and resume the original simulation to completion.
    set_gain(&mut sim, 4.0);
    assert_eq!(RunOutcome::Halted, sim.run_until_yield(None));
    assert_eq!(SimulationMode::Completed, sim.mode());
    assert_eq!(None, sim.yield_tag());
    assert_eq!(20, sim.time());
}

#[derive(Clone, Debug)]
struct YieldAndHalt;

impl Agent<()> for YieldAndHalt {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, ()>) {
        ctx.yield_control("decide");
        ctx.send_halt_interrupt("fatal");
    }
}

#[test]
fn halt_interrupt_takes_precedence_over_yield_control_in_same_tick() {
    use simul::RunOutcome;

    let mut sim = Simulation::<()>::builder(Halt::AtTime(10))
        .agent(AgentInitializer::proactive("both", YieldAndHalt))
        .build_or_panic();
    assert_eq!(
        RunOutcome::Interrupted("fatal".into()),
        sim.run_until_yield(None)
    );
    assert_eq!(SimulationMode::Completed, sim.mode());
    assert_eq!(Some("fatal"), sim.halt_reason());
    assert_eq!(None, sim.yield_tag());
}

#[test]
fn run_and_rollouts_continue_past_yield_points_to_the_halt() {
    use simul::RunOutcome;
    use simul::experiment::MasterSeed;

    let build = || {
        Simulation::<()>::builder(Halt::AtTime(20))
            .seed(MasterSeed::from_u64(11))
            .agent(AgentInitializer::proactive(
                "actor",
                DecisionAgent {
                    mode_gain: 1.0,
                    total_reward: 0.0,
                    decision_ticks: vec![5, 10],
                },
            ))
            .build_or_panic()
    };
    let mut straight = build();
    straight.run();
    assert_eq!(SimulationMode::Completed, straight.mode());
    assert_eq!(20, straight.time());

    let mut trunk = build();
    assert!(matches!(
        trunk.run_until_yield(None),
        RunOutcome::Yielded { .. }
    ));
    assert_eq!(6, trunk.time());
    let branches = trunk.rollout_branches(
        &[1.0_f64, 4.0_f64],
        |branch, &gain| set_gain(branch, gain),
        |branch| (branch.time(), total_reward(branch)),
    );
    // Both branches pass the yield at tick 10 and run the 14 remaining ticks.
    assert_eq!(20, branches[0].0);
    assert_eq!(20, branches[1].0);
    assert_eq!(total_reward(&straight).to_bits(), branches[0].1.to_bits());
    assert!((branches[1].1 - branches[0].1 - 42.0).abs() < 1e-9);
}
