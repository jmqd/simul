# `simul` Python Bindings

`PyO3` / `maturin` bindings exposing `simul`'s deterministic discrete-event
engine, step/yield external-actor control loop, counterfactual snapshot
cloning/reseeding, tail-risk statistics (P99/CVaR), paired CRN comparisons,
space-filling DoE samplers (Latin Hypercube & 32D Joe & Kuo Sobol), mixed
discrete/continuous cross-entropy optimization, Pareto frontier archives, and
Perfetto / JSONL trace export.

## Build & Install

With [maturin](https://www.maturin.rs/):

```bash
cd python
maturin develop --release
```

Or with Cargo directly (e.g., for running the bundled unit tests on macOS):

```bash
cargo build --manifest-path python/Cargo.toml --release
cp python/target/release/libsimul.dylib python/simul.so
PYTHONPATH=python python3 -m unittest discover -s python/tests -v
```

## Quick Example (Step/Yield + Counterfactual Rollouts)

```python
import simul

class PlannerAgent:
    def __init__(self, gain=0.0):
        self.gain = gain
        self.reward = 0.0

    def on_tick(self, ctx):
        self.reward += self.gain + ctx.uniform_f64() * 5.0
        if ctx.time == 5:
            ctx.yield_control("decide")

sim = simul.Simulation(halt_time=20, seed=42)
sim.add_agent("actor", PlannerAgent(), proactive=True)

outcome = sim.run_until_yield()
assert outcome.kind == "yielded" and outcome.tag == "decide"

# Fork counterfactual branches from the paused snapshot with identical future noise.
branch_a = sim.clone_snapshot()
branch_b = sim.clone_snapshot()
branch_a.agent("actor").gain = 1.0
branch_b.agent("actor").gain = 3.0
branch_a.run()
branch_b.run()
assert branch_b.agent("actor").reward > branch_a.agent("actor").reward
```

## Snapshots, Errors, and Threads

- `clone_snapshot` deep-copies all agents and undelivered payloads together: a
  branch shares no mutable object with the original, and objects that agents
  share stay shared within the branch. It raises if `copy.deepcopy` cannot copy
  one of them.
- An exception raised in `on_message` or `on_tick` ends the run after that tick
  and is raised by the run method. A run past tick `2**64 - 1` raises
  `RuntimeError` and leaves `mode` at `"failed"`.
- Ctrl-C also stops runs that execute no Python agents. Such a run pauses
  between ticks, and calling a run method again continues it.
- A `Simulation` belongs to the thread that created it. Using it from another
  thread raises `pyo3_runtime.PanicException`, which is not an `Exception`, and
  dropping its last reference there leaks it. Create, run, and drop each
  simulation in one thread.
