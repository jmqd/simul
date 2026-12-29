# Performance notes

- `codegen-units = 1` was found to regress performance
- `opt-level = 2` retired 1.8% more instructions than the release default of
  `opt-level = 3` (geometric mean over `tools/instruction_counts.py`; +6% on
  the 10k-tick pair workloads), so the release profile keeps the default.
- Compare builds with `tools/instruction_counts.py`: retired instructions are
  stable to about 0.3% on a busy host, while cycles vary by several percent.
  Instructions can mislead when a change swaps SIMD for scalar code: the
  scalar `ChaCha12` block that starts each `TrialRng` retires about as many
  instructions as `chacha20`'s four-block NEON batch in half the cycles, so
  `exp/sample_bounded_512x8` retires 32% more instructions in 20% fewer
  cycles. Check cycles over several rounds for such changes.
- Splitting the agent slice on every visit regressed large, mostly sleeping
  simulations by 11%; only simulations that scan names split it.
- An out-of-line `AgentContext::agent_id` cost simulations with more than eight
  agents about 2%; it stays `#[inline]`.
- Checking history capacity on every push regressed long simulations by 1-4%;
  small simulations reserve histories at construction instead.
- Sharing one cursor loop between dense and sparse ticks cost dense simulations
  7-10%; dense ticks keep a plain range loop and sparse ticks are outlined.
- Separate dense and scheduled outer loops moved the dense tick and delivery out
  of line (+8% for small simulations); one loop serves both.
- The sparse scheduler's per-tick checks cost two-agent simulations about 2% of
  retired instructions with no measurable change in cycles.
- Padding `Message` by 8 bytes cost message-heavy simulations 1.5-5% and by 16
  bytes 2-6%, so a boxed interrupt beside a fat `Arc<[u8]>` payload was
  rejected; a const assertion keeps `Message<()>` at 32 bytes.
- The two 10k-tick pair workloads have bimodal minima that differ by 2-4%
  between runs of one binary; compare them over 9 or more rounds.
- The CEM and annealing workloads draw from `rand`'s `StdRng`. Adding an
  unrelated workload to the bench can flip whether it is inlined there, which
  moves them by 2-8% of instructions; rebuild the base with the same bench
  file before blaming the library.
- One `ChaCha12` block computed alone takes about 180 cycles on an M2 Max and
  eight at once about 450, as long as `chacha20`'s batch of four. The same
  eight-lane loops in safe Rust took 740 or more, because LLVM moved the state
  through memory; hence the NEON intrinsics in `src/experiment/chacha.rs`.
- Computing streams ahead costs half a kilobyte per agent. It halves the cost
  of a draw up to 10,000 agents, but at 100,000 the blocks fall out of cache
  and a draw gets up to 30% slower, so larger simulations do not look ahead.
- Visiting every agent beats skipping idle ones once about a third run in a
  tick, at any size from 20 to 20,000 agents. Switch points closer together
  made small simulations rebuild their schedule on chance alone, at up to
  1.7 times the cost of either way of visiting.
- Looking for the next event right after a busy tick, to save the quiet tick
  that follows, gained nothing: scanning a few agents twice is as cheap.
- Handing parallel workers chunks that shrink towards the end of a batch
  changed wall time by 2-4%, within the noise, for trials of 1 us to 1 ms.
- A two-agent simulation makes about nine allocations, most of them names and
  boxed agents that callers pass in, and macOS's allocator slows down
  threefold with 12 threads. Programs that run many short simulations should
  try another global allocator: on one thread, mimalloc took 40% of the cycles
  off a 2-tick simulation and 14% off a 20-tick one.
- Branch-free loops retire more instructions and still win where a branch is a
  coin toss: comparing every Pareto key took up to 47% fewer cycles, and
  merging quantile summaries 11-16% fewer. Judge such changes by cycles. With
  30 or more objectives the full comparison loses 6-30%; early exits every 8 or
  16 keys fix that but cost 13-42% with 4 to 12 objectives.
- `visit_agent_multi_drain` checks for an empty queue although its callers just
  did. Without the check the first message is no longer peeled off the loop,
  and drain-all broadcasts took 20-30% more cycles at equal instructions.
- `on_tick` finds an unfinished message back in the queue. That costs agents
  that sleep about 3 instructions per visit; moving the rare path fully out of
  line almost doubled that, and sending all proactive agents with mail through
  the multi-message path made drain-all broadcasts slower as above.
- Building a schedule costs about as much as three dense ticks at 1,000 to
  10,000 agents. Scanning for runs of up to 16 ticks instead of 2 made 16-tick
  segments 2.2 to 4.5 times slower, and up to 512 visits instead of 256 made 64
  agents over 8 ticks 38% slower.
- `run_until_yield` builds a schedule on every call. Visiting every agent in
  the first tick saves 65-76% when some agent yields every tick, but costs
  12-21% when yields come every 2 to 5 ticks, so it was left out.
- `blake3_round` and `blake3_compress_chunk0` must both be `inline(always)`.
  With only the round inlined, constant prefixes no longer fold and
  `sample_bounded` retired 4% more instructions.
- Reading the `ChaCha` key by byte index can compile to 32 single-byte loads,
  8-12% more instructions on short streams; copy each word whole.
- `chacha12_block` must keep a single caller on aarch64. A second one, for the
  proposals left over from a batch of eight, kept it out of line everywhere:
  agents that draw retired 2% more instructions and `exp/run_serial_4096` 1%
  more. Those proposals go through `Keystream::advance` instead.
- Sorting quantile samples by integer keys saved 12-15% above 10,000 samples
  but cost 44% at 1,000. Computing streams ahead for agents that draw at uneven
  intervals saved 1% of instructions at best and no cycles.
