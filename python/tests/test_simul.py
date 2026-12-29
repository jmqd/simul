import gc
import json
import signal
import threading
import time
import unittest
import weakref

import simul


class DecisionAgent:
    def __init__(self, gain: float = 0.0):
        self.gain = gain
        self.reward = 0.0
        self.received = []
        self.pending_timer = None

    def on_message(self, ctx, msg):
        self.received.append((ctx.time, msg.payload))
        if msg.payload == "arm":
            self.pending_timer = ctx.send_after(10, ctx.id, "timeout")
        elif msg.payload == "cancel" and self.pending_timer is not None:
            ctx.cancel_timer(self.pending_timer)
            self.pending_timer = None

    def on_tick(self, ctx):
        self.reward += self.gain + ctx.uniform_f64() * 10.0
        if ctx.time == 5:
            ctx.yield_control("choose_gain")


class FailingAgent:
    def on_tick(self, ctx):
        raise ValueError("boom from python")


class FailsFromAgent:
    def __init__(self, fail_at):
        self.fail_at = fail_at

    def on_tick(self, ctx):
        if ctx.time >= self.fail_at:
            raise ValueError("boom during replay")


class YieldTwiceAgent:
    def __init__(self, stop_at=None):
        self.stop_at = stop_at

    def on_tick(self, ctx):
        if ctx.time in (5, 10):
            ctx.yield_control("decide")
        if ctx.time == self.stop_at:
            ctx.send_halt_interrupt("stop")


class LockHoldingAgent:
    def __init__(self):
        self.lock = threading.Lock()
        self.ticks = 0

    def on_tick(self, ctx):
        self.ticks += 1


class Alarm(Exception):
    pass


def call_with_alarm(call):
    """Calls `call`, during which a signal handler raises `Alarm`."""

    def on_alarm(signum, frame):
        raise Alarm

    previous = signal.signal(signal.SIGVTALRM, on_alarm)
    try:
        # CPU time, so that a busy host cannot fire it before the call.
        signal.setitimer(signal.ITIMER_VIRTUAL, 0.02)
        call()
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, previous)


class InvalidArgsAgent:
    def __init__(self):
        self.errors = {}

    def on_tick(self, ctx):
        if ctx.time != 1:
            return
        calls = {
            "send_to": lambda: ctx.send_to(2**32 - 1, "x"),
            "send_after_target": lambda: ctx.send_after(1, 2**32 - 1, "x"),
            "send_after_delay": lambda: ctx.send_after(2**64 - 1, ctx.id, "x"),
            "sleep_for": lambda: ctx.sleep_for(2**64 - 1),
        }
        for name, call in calls.items():
            try:
                call()
            except ValueError as err:
                self.errors[name] = str(err)


class SharedLogAgent:
    """Appends to a list that the caller may share between agents."""

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def on_tick(self, ctx):
        self.log.append((ctx.time, self.name))


class PayloadStampingAgent:
    """Mutates every payload it receives and keeps it."""

    def __init__(self):
        self.received = []

    def on_message(self, ctx, msg):
        if msg.payload == "arm":
            ctx.send_after(5, ctx.id, ["delayed"])
        else:
            msg.payload.append(ctx.time)
            self.received.append(msg.payload)


class OversleepingAgent:
    def on_tick(self, ctx):
        ctx.sleep_for(2**64 - 2 - ctx.time)


class RaisesAttributeErrorAgent:
    def on_tick(self, ctx):
        return self.never_assigned


class GrowsOnTickAgent:
    """Has no `on_tick` until its first message arrives."""

    def __init__(self):
        self.ticks = []

    def on_message(self, ctx, msg):
        self.on_tick = lambda ctx: self.ticks.append(ctx.time)


class TimerChurnAgent:
    """Schedules many short timers so stale handles get pruned, while one
    long timer must stay cancellable across prunes."""

    def __init__(self):
        self.first = None
        self.long = None

    def on_tick(self, ctx):
        sink = ctx.agent_id("sink")
        if ctx.time == 0:
            self.first = ctx.send_after(1, sink, "first")
            self.long = ctx.send_after(50, sink, "long")
        for _ in range(100):
            ctx.send_after(1, sink, "churn")
        if ctx.time == 10:
            ctx.cancel_timer(self.first)  # already delivered: a no-op
            ctx.cancel_timer(self.long)


class SinkAgent:
    def __init__(self):
        self.received = []
        self.churn = 0

    def on_message(self, ctx, msg):
        if msg.payload == "churn":
            self.churn += 1
        else:
            self.received.append(msg.payload)


class TestSimulBindings(unittest.TestCase):
    def test_builtin_simulation_and_tracing(self):
        sim = simul.Simulation(halt_time=10, seed=7, trace=True)
        sim.add_periodic_producer("producer", 2, "consumer")
        sim.add_periodic_consumer("consumer", 3)
        outcome = sim.run()
        self.assertEqual(outcome.kind, "halted")
        self.assertEqual(sim.time, 10)
        self.assertEqual(sim.produced_counts()["producer"], 5)
        self.assertGreater(sim.consumed_counts()["consumer"], 0)

        jsonl = sim.trace_jsonl()
        self.assertIsNotNone(jsonl)
        lines = [json.loads(line) for line in jsonl.splitlines()]
        self.assertGreater(len(lines), 0)

        perfetto = json.loads(sim.trace_perfetto_json())
        self.assertIn("traceEvents", perfetto)
        self.assertGreater(len(perfetto["traceEvents"]), 2)

    def test_custom_python_agent_yield_branching_and_timers(self):
        sim = simul.Simulation(halt_time=20, seed=42)
        sim.add_agent("actor", DecisionAgent(gain=0.0), proactive=True, drain_all=True)
        sim.push_message("actor", "arm")

        outcome = sim.run_until_yield()
        self.assertEqual(outcome.kind, "yielded")
        self.assertEqual(outcome.tag, "choose_gain")
        self.assertEqual(sim.time, 6)
        self.assertEqual(sim.mode, "paused")

        # Fork two isolated counterfactual branches from tick 6.
        branch_low = sim.clone_snapshot()
        branch_high = sim.clone_snapshot()
        branch_low.agent("actor").gain = 1.0
        branch_high.agent("actor").gain = 4.0
        branch_high.push_message("actor", "cancel")

        branch_low.run()
        branch_high.run()

        low_actor = branch_low.agent("actor")
        high_actor = branch_high.agent("actor")
        # Identical future CRN noise -> exact 14 * (4 - 1) = 42.0 difference!
        self.assertAlmostEqual(high_actor.reward - low_actor.reward, 42.0, places=9)
        # branch_low got the timeout at tick 10; branch_high cancelled it at tick 6!
        self.assertIn((10, "timeout"), low_actor.received)
        self.assertNotIn((10, "timeout"), high_actor.received)

        # Reseeding produces distinct stochastic future while original trunk stays at tick 6.
        reseeded = sim.clone_snapshot()
        reseeded.reseed(999)
        reseeded.agent("actor").gain = 1.0
        reseeded.run()
        self.assertNotAlmostEqual(reseeded.agent("actor").reward, low_actor.reward, places=6)

        # Windowed forensic Perfetto export on a clone.
        forensic = json.loads(sim.forensic_trace_perfetto(15, 20))
        self.assertIn("traceEvents", forensic)

    def test_run_and_run_until_continue_past_yields(self):
        sim = simul.Simulation(halt_time=20)
        sim.add_agent("actor", YieldTwiceAgent(), proactive=True)
        outcome = sim.run_until_yield()
        self.assertEqual((outcome.kind, sim.time), ("yielded", 6))

        branch = sim.clone_snapshot()
        outcome = branch.run_until(15)
        self.assertEqual((outcome.kind, branch.time), ("paused_at_time", 15))
        self.assertEqual(branch.run().kind, "halted")
        self.assertEqual(branch.time, 20)

        stopped = sim.clone_snapshot()
        stopped.agent("actor").stop_at = 12
        outcome = stopped.run()
        self.assertEqual((outcome.kind, outcome.reason), ("interrupted", "stop"))
        self.assertEqual(stopped.time, 13)

        # Only run_until_yield pauses at the next yield.
        self.assertEqual(sim.run_until_yield().kind, "yielded")
        self.assertEqual(sim.time, 11)

    def test_python_exception_propagates_cleanly(self):
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("bad", FailingAgent(), proactive=True)
        with self.assertRaisesRegex(ValueError, "boom from python"):
            sim.run()

    def test_failed_build_reports_the_same_error_on_every_attempt(self):
        duplicate = simul.Simulation(halt_time=5)
        duplicate.add_periodic_consumer("twin", 1)
        duplicate.add_periodic_consumer("twin", 1)
        bad_gap = simul.Simulation(halt_time=5)
        bad_gap.add_geometric_consumer("impatient", 0.5)
        for sim, message in ((duplicate, "duplicate agent name"), (bad_gap, "mean_gap")):
            for attempt in (sim.run, sim.run, sim.consumed_counts):
                with self.assertRaisesRegex(ValueError, message):
                    attempt()

    def test_time_beyond_u64_raises_runtime_error_and_fails_the_simulation(self):
        overflowing_wake = simul.Simulation()
        overflowing_wake.add_periodic_producer("rare", 2**63, "nobody")
        overflowing_clock = simul.Simulation()
        overflowing_clock.add_agent("sleeper", OversleepingAgent(), proactive=True)
        for sim in (overflowing_wake, overflowing_clock):
            with self.assertRaisesRegex(RuntimeError, "exceeds u64::MAX"):
                sim.run()
            self.assertEqual(sim.mode, "failed")
            with self.assertRaisesRegex(RuntimeError, "cannot run again"):
                sim.run_until_yield()

    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs POSIX timers")
    def test_signal_handler_exception_pauses_a_run_without_python_agents(self):
        halt_time = 10**9
        sim = simul.Simulation(halt_time=halt_time)
        sim.add_periodic_producer("producer", 100, "consumer")
        sim.add_periodic_consumer("consumer", 1)
        with self.assertRaises(Alarm):
            call_with_alarm(sim.run)
        self.assertEqual(sim.mode, "paused")
        self.assertLess(sim.time, halt_time)
        resumed_at = sim.time
        self.assertEqual(sim.run_until(resumed_at + 1000).kind, "paused_at_time")
        self.assertEqual(sim.produced_counts()["producer"], -(-sim.time // 100))

    def test_agent_that_refers_to_its_simulation_is_garbage_collected(self):
        agent = SinkAgent()
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("sink", agent)
        agent.simulation = sim
        sim.run()
        alive = weakref.ref(agent)
        del agent, sim
        gc.collect()
        self.assertIsNone(alive())

    def test_agent_that_keeps_a_message_about_itself_is_garbage_collected(self):
        class Keeper:
            def on_message(self, ctx, msg):
                self.last = msg

        agent = Keeper()
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("keeper", agent)
        sim.push_message("keeper", agent)
        sim.run()
        self.assertIs(agent.last.payload, agent)
        alive = weakref.ref(agent)
        del agent, sim
        gc.collect()
        self.assertIsNone(alive())

    def test_agent_that_keeps_the_context_of_a_failed_callback_is_collected(self):
        class Keeper:
            def on_tick(self, ctx):
                self.ctx = ctx
                ctx.send_to(ctx.id, self)
                raise ValueError("boom")

        agent = Keeper()
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("keeper", agent, proactive=True)
        with self.assertRaises(ValueError):
            sim.run()
        alive = weakref.ref(agent)
        del agent, sim
        gc.collect()
        self.assertIsNone(alive())

    def test_pareto_payload_that_refers_to_its_archive_is_garbage_collected(self):
        class Study:
            pass

        study = Study()
        study.archive = simul.ParetoArchive(["max"])
        study.archive.insert(1, study, [1.0])
        alive = weakref.ref(study)
        del study
        gc.collect()
        self.assertIsNone(alive())

    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs POSIX timers")
    def test_signal_handler_exception_pauses_a_run_that_was_quiet_before(self):
        busy_from = 2**40
        sim = simul.Simulation(halt_time=busy_from + 2 * 10**7)
        sim.add_periodic_producer("producer", 1, "consumer", asleep_until=busy_from)
        sim.add_periodic_consumer("consumer", 1)
        with self.assertRaises(Alarm):
            call_with_alarm(sim.run)
        self.assertEqual(sim.mode, "paused")

    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs POSIX timers")
    def test_signal_handler_exception_stops_a_forensic_replay(self):
        ticks = 3 * 10**8
        sim = simul.Simulation(halt_time=ticks)
        sim.add_periodic_producer("producer", 1, "consumer")
        sim.add_periodic_consumer("consumer", 1)
        started = time.process_time()
        with self.assertRaises(Alarm):
            call_with_alarm(lambda: sim.forensic_trace_perfetto(ticks))
        # The whole replay takes several times as long.
        self.assertLess(time.process_time() - started, 2)

    def test_keyboard_interrupt_during_a_traced_payload_repr_pauses_the_run(self):
        class InterruptedPayload:
            def __repr__(self):
                raise KeyboardInterrupt

        class Sender:
            def on_tick(self, ctx):
                if ctx.time == 3:
                    ctx.send_to(ctx.id, InterruptedPayload())

        sim = simul.Simulation(halt_time=10**5, trace=True)
        sim.add_agent("sender", Sender(), proactive=True)
        with self.assertRaises(KeyboardInterrupt):
            sim.run()
        self.assertEqual(sim.mode, "paused")
        self.assertEqual(sim.run().kind, "halted")

    def test_attribute_error_inside_a_callback_propagates(self):
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("bad", RaisesAttributeErrorAgent(), proactive=True)
        with self.assertRaisesRegex(AttributeError, "never_assigned"):
            sim.run()

    def test_missing_callback_is_a_no_op_until_the_agent_gains_it(self):
        sim = simul.Simulation(halt_time=6)
        sim.add_agent("late", GrowsOnTickAgent(), proactive=True)
        sim.run_until(3)
        sim.push_message("late", "go")
        self.assertEqual(sim.run().kind, "halted")
        self.assertEqual(sim.agent("late").ticks, [3, 4, 5])

    def test_forensic_trace_raises_exceptions_from_the_replay(self):
        sim = simul.Simulation(halt_time=10)
        sim.add_agent("late", FailsFromAgent(fail_at=5), proactive=True)
        sim.run_until(3)
        with self.assertRaisesRegex(ValueError, "boom during replay"):
            sim.forensic_trace_perfetto(0, 8)
        # The replay ran on a clone, so the trunk is still paused at tick 3.
        self.assertEqual((sim.mode, sim.time), ("paused", 3))

    def test_clone_snapshot_raises_when_agent_cannot_be_deep_copied(self):
        sim = simul.Simulation(halt_time=5)
        agent = LockHoldingAgent()
        sim.add_agent("locked", agent, proactive=True)
        sim.run_until(2)
        with self.assertRaises(TypeError):
            sim.clone_snapshot()
        with self.assertRaises(TypeError):
            sim.forensic_trace_perfetto(0)
        # The trunk keeps its own agent object and keeps running.
        ticks_before = agent.ticks
        self.assertEqual(sim.run().kind, "halted")
        self.assertIs(sim.agent("locked"), agent)
        self.assertGreater(agent.ticks, ticks_before)

    def test_clone_snapshot_copies_undelivered_payloads(self):
        sim = simul.Simulation(halt_time=10)
        sim.add_agent("stamper", PayloadStampingAgent(), drain_all=True)
        sim.push_message("stamper", "arm")
        sim.run_until(2)
        sim.push_message("stamper", ["queued"])
        branches = [sim.clone_snapshot(), sim.clone_snapshot(), sim]
        for branch in branches:
            branch.run()
            self.assertEqual(
                branch.agent("stamper").received, [["queued", 2], ["delayed", 5]]
            )

    def test_clone_snapshot_keeps_objects_shared_within_a_branch(self):
        log = []
        sim = simul.Simulation(halt_time=2)
        for name in ("a", "b"):
            sim.add_agent(name, SharedLogAgent(name, log), proactive=True)
        branch = sim.clone_snapshot()
        branch.run()
        self.assertEqual(log, [])
        self.assertIs(branch.agent("a").log, branch.agent("b").log)
        self.assertEqual(
            branch.agent("a").log, [(0, "a"), (0, "b"), (1, "a"), (1, "b")]
        )

    def test_clone_snapshot_raises_when_a_payload_cannot_be_deep_copied(self):
        sim = simul.Simulation(halt_time=5)
        sim.add_agent("sink", SinkAgent())
        sim.push_message("sink", threading.Lock())
        with self.assertRaises(TypeError):
            sim.clone_snapshot()

    def test_invalid_context_arguments_raise_value_error(self):
        sim = simul.Simulation(halt_time=3)
        sim.add_agent("bad", InvalidArgsAgent(), proactive=True)
        sim.run()
        self.assertEqual(sim.mode, "completed")
        errors = sim.agent("bad").errors
        self.assertIn("target_id", errors["send_to"])
        self.assertIn("target_id", errors["send_after_target"])
        self.assertIn("delay", errors["send_after_delay"])
        self.assertIn("ticks", errors["sleep_for"])

    def test_timer_cancel_survives_pruning_of_fired_timers(self):
        sim = simul.Simulation(halt_time=60)
        sim.add_agent("churn", TimerChurnAgent(), proactive=True)
        sim.add_agent("sink", SinkAgent(), drain_all=True)
        sim.run()
        sink = sim.agent("sink")
        self.assertEqual(sink.received, ["first"])
        self.assertGreater(sink.churn, 1000)

    def test_impossible_sizes_raise_memory_error(self):
        huge = 2**62
        bounds = [(0.0, 1.0)]
        rng = simul.TrialRng(0)
        coin = [simul.MixedDimension.categorical(2)]
        optimizer = simul.MixedCrossEntropyOptimizer(coin)
        for call in (
            lambda: simul.sample_bounded(0, huge, bounds),
            lambda: simul.sample_latin_hypercube(0, huge, bounds),
            lambda: optimizer.ask_batch(rng, huge),
            lambda: simul.MixedCrossEntropyOptimizer(
                [simul.MixedDimension.categorical(huge)]
            ),
        ):
            with self.assertRaises(MemoryError):
                call()

    def test_rejected_observation_names_its_cause_once(self):
        with self.assertRaises(ValueError) as raised:
            simul.ScalarSummary.from_values([1.0, float("nan")])
        message = str(raised.exception)
        self.assertIn("invalid scalar observation", message)
        self.assertEqual(message.count("non-finite"), 1, message)

    def test_quantiles_cvar_paired_crn_and_bernoulli(self):
        q = simul.QuantileSummary.from_values([10.0, 20.0, 30.0, 40.0, 100.0])
        self.assertEqual(q.count, 5)
        self.assertAlmostEqual(q.median(), 30.0)
        self.assertAlmostEqual(q.upper_cvar(0.80), 100.0)
        self.assertAlmostEqual(q.lower_cvar(0.40), 15.0)

        s = simul.ScalarSummary.from_values([10.0, 12.0, 11.0, 13.0, 9.0])
        lo, hi = s.ci_95()
        self.assertLess(lo, s.mean)
        self.assertGreater(hi, s.mean)

        b = simul.BernoulliSummary.from_results([True, True, True, False])
        self.assertAlmostEqual(b.rate, 0.75)
        self.assertLess(b.wilson_lower, b.rate)
        self.assertGreater(b.wilson_upper, b.rate)

        rng = simul.TrialRng(7)
        base = [rng.uniform_f64() * 100.0 for _ in range(30)]
        chal = [x + 2.5 for x in base]
        paired = simul.PairedScalarSummary.from_pairs(base, chal)
        self.assertEqual(paired.challenger_wins, 30)
        self.assertAlmostEqual(paired.mean_diff, 2.5, places=12)

    def test_doe_mixed_cem_and_pareto_frontier(self):
        lhs = simul.sample_latin_hypercube(7, 16, [(0.0, 16.0), (-1.0, 1.0)])
        self.assertEqual(len(lhs), 16)
        self.assertEqual(len({int(p[0]) for p in lhs}), 16)

        sobol = simul.sample_sobol(16, [(0.0, 1.0), (0.0, 1.0)])
        scrambled = simul.sample_sobol_scrambled(42, 16, [(0.0, 1.0), (0.0, 1.0)])
        self.assertEqual(len(sobol), 16)
        self.assertNotEqual(sobol[0], scrambled[0])

        opt = simul.MixedCrossEntropyOptimizer(
            [
                simul.MixedDimension.categorical(3),
                simul.MixedDimension.integer(1, 10),
                simul.MixedDimension.continuous(0.0, 10.0),
            ],
            elite_fraction=0.2,
        )
        rng = simul.TrialRng(123)
        for _ in range(12):
            pts = opt.ask_batch(rng, 32)
            scores = [
                (10.0 if p[0] == 2 else 0.0) - (p[1] - 7) ** 2 - (p[2] - 3.5) ** 2
                for p in pts
            ]
            opt.tell(pts, scores)
        best_pt, _ = opt.best()
        self.assertEqual(best_pt[0], 2)
        self.assertEqual(best_pt[1], 7)
        self.assertAlmostEqual(best_pt[2], 3.5, delta=1.0)

        archive = simul.ParetoArchive(["min", "max"])
        self.assertTrue(archive.insert(0, "a", [1.0, 2.0]))
        self.assertTrue(archive.insert(1, "b", [2.0, 4.0]))
        self.assertFalse(archive.insert(2, "dominated", [3.0, 3.0]))
        self.assertEqual(len(archive), 2)
        self.assertAlmostEqual(archive.hypervolume_2d(5.0, 0.0), 14.0, places=9)


if __name__ == "__main__":
    unittest.main()
