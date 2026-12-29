//! Engine-independent deterministic experiment execution and reduction.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::chacha::keyed_first_blocks;
use super::chacha::{
    BLOCK_WORDS, Block, BlockPosition, Step, WIDE_BLOCKS, WIDE_BLOCKS_ARE_CHEAP, chacha12_block,
    chacha12_blocks,
};
use chacha20::ChaCha12Rng;
use rand::SeedableRng;
use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroUsize;

/// Root domain separator for the frozen V1 seed protocol.
const ROOT_NAMESPACE: &[u8] = b"simul/seed-protocol/v1";
/// Domain separator for proposal streams.
const PROPOSAL_NAMESPACE: &[u8] = b"simul/v1/proposal";
/// Domain separator for optimizer-acceptance streams.
const ACCEPTANCE_NAMESPACE: &[u8] = b"simul/v1/acceptance";
/// Domain separator for candidate-specific trial streams.
const INDEPENDENT_NAMESPACE: &[u8] = b"simul/v1/trial-independent";
/// Domain separator for common-random trial streams.
const COMMON_NAMESPACE: &[u8] = b"simul/v1/trial-common";
/// Domain separator for generic trial-noise streams.
const TRIAL_NOISE_NAMESPACE: &[u8] = b"simul/v1/trial-noise";
/// Domain separator for layout-noise streams.
const LAYOUT_NOISE_NAMESPACE: &[u8] = b"simul/v1/layout-noise";
/// Domain separator for execution-noise streams.
const EXECUTION_NOISE_NAMESPACE: &[u8] = b"simul/v1/execution-noise";
/// Domain separator for validation-holdout streams.
const HOLDOUT_NAMESPACE: &[u8] = b"simul/v1/validation-holdout";
/// Domain separator for per-agent simulation stream roots.
const AGENT_NAMESPACE: &[u8] = b"simul/v1/agent";
/// Domain separator for Latin Hypercube design streams.
const DOE_LHS_NAMESPACE: &[u8] = b"simul/v1/doe-lhs";
/// Domain separator for scrambled-Sobol digital-shift streams.
const DOE_SOBOL_SHIFT_NAMESPACE: &[u8] = b"simul/v1/doe-sobol-shift";
/// Each draw request in a tick reads its own window of `2^36` 32-bit words
/// (256 GiB) of the agent's tick stream; the first `2^32` requests of a tick
/// get disjoint windows.
const AGENT_CALL_WINDOW_BITS: u32 = 36;
/// Scale converting the high 53 bits of a `u64` to the unit interval.
const U64_TO_UNIT_F64: f64 = 1.0 / ((1_u64 << 53) as f64);
/// Longest derivation input hashed from a stack buffer; longer inputs use the
/// heap. Both paths hash identical bytes.
const STACK_DERIVATION_INPUT: usize = 256;
/// Length of one `BLAKE3` compression block in bytes.
const BLAKE3_BLOCK_LEN: usize = 64;
/// Length of one `BLAKE3` compression block as a `u32` counter word.
const BLAKE3_BLOCK_LEN_U32: u32 = 64;
/// Standard `BLAKE3` initialization vector (first 8 words of SHA-256 IV).
const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
/// `BLAKE3` message word permutation schedule across the 7 rounds.
pub(super) const BLAKE3_MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];
/// `BLAKE3` flag: first block of a chunk.
const BLAKE3_CHUNK_START: u32 = 1 << 0;
/// `BLAKE3` flag: final block of a chunk.
const BLAKE3_CHUNK_END: u32 = 1 << 1;
/// `BLAKE3` flag: root output node.
const BLAKE3_ROOT: u32 = 1 << 3;
/// `BLAKE3` flag: keyed-hash mode.
const BLAKE3_KEYED_HASH: u32 = 1 << 4;
/// Combined `BLAKE3` flags for a single-block keyed hash (`len <= 64`).
const BLAKE3_KEYED_SINGLE_FLAGS: u32 =
    BLAKE3_KEYED_HASH | BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT;
/// Combined `BLAKE3` flags for block 0 of a multi-block keyed chunk.
const BLAKE3_KEYED_START_FLAGS: u32 = BLAKE3_KEYED_HASH | BLAKE3_CHUNK_START;
/// Combined `BLAKE3` flags for the final block of a multi-block keyed chunk.
const BLAKE3_KEYED_END_FLAGS: u32 = BLAKE3_KEYED_HASH | BLAKE3_CHUNK_END | BLAKE3_ROOT;

/// Unpacks the first `4 * N` little-endian bytes of `bytes` into `N` `u32`
/// words.
#[inline]
const fn le_words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    assert!(bytes.len() >= 4 * N);
    let mut words = [0_u32; N];
    let mut idx = 0;
    while idx < N {
        let base = idx * 4;
        words[idx] = u32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        idx += 1;
    }
    words
}

/// Copies `src` into `out` at `pos`, returning the position after it.
const fn put_bytes(out: &mut [u8], mut pos: usize, src: &[u8]) -> usize {
    let mut idx = 0;
    while idx < src.len() {
        out[pos] = src[idx];
        pos += 1;
        idx += 1;
    }
    pos
}

/// Packs 8 `u32` words into 32 little-endian bytes.
#[inline]
const fn le_bytes_from_words_32(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0_u8; 32];
    let mut idx = 0;
    while idx < 8 {
        let bytes = words[idx].to_le_bytes();
        let base = idx * 4;
        out[base] = bytes[0];
        out[base + 1] = bytes[1];
        out[base + 2] = bytes[2];
        out[base + 3] = bytes[3];
        idx += 1;
    }
    out
}

/// One `BLAKE3` quarter-round mixing function.
#[inline]
const fn blake3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

/// One `BLAKE3` round (4 column mixes followed by 4 diagonal mixes).
#[allow(
    clippy::inline_always,
    reason = "out of line, every round looks up its schedule and moves the state through memory"
)]
#[inline(always)]
const fn blake3_round(state: &mut [u32; 16], msg: &[u32; 16], round: usize) {
    let s = BLAKE3_MSG_SCHEDULE[round];
    blake3_g(state, 0, 4, 8, 12, msg[s[0]], msg[s[1]]);
    blake3_g(state, 1, 5, 9, 13, msg[s[2]], msg[s[3]]);
    blake3_g(state, 2, 6, 10, 14, msg[s[4]], msg[s[5]]);
    blake3_g(state, 3, 7, 11, 15, msg[s[6]], msg[s[7]]);
    blake3_g(state, 0, 5, 10, 15, msg[s[8]], msg[s[9]]);
    blake3_g(state, 1, 6, 11, 12, msg[s[10]], msg[s[11]]);
    blake3_g(state, 2, 7, 8, 13, msg[s[12]], msg[s[13]]);
    blake3_g(state, 3, 4, 9, 14, msg[s[14]], msg[s[15]]);
}

/// Compresses one chunk-0 `BLAKE3` block in place into `cv`.
#[allow(
    clippy::inline_always,
    reason = "constant prefixes must fold into the rounds"
)]
#[inline(always)]
const fn blake3_compress_chunk0(cv: &mut [u32; 8], msg: &[u32; 16], block_len: u32, flags: u32) {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        0,
        0,
        block_len,
        flags,
    ];
    blake3_round(&mut state, msg, 0);
    blake3_round(&mut state, msg, 1);
    blake3_round(&mut state, msg, 2);
    blake3_round(&mut state, msg, 3);
    blake3_round(&mut state, msg, 4);
    blake3_round(&mut state, msg, 5);
    blake3_round(&mut state, msg, 6);
    cv[0] = state[0] ^ state[8];
    cv[1] = state[1] ^ state[9];
    cv[2] = state[2] ^ state[10];
    cv[3] = state[3] ^ state[11];
    cv[4] = state[4] ^ state[12];
    cv[5] = state[5] ^ state[13];
    cv[6] = state[6] ^ state[14];
    cv[7] = state[7] ^ state[15];
}

/// Out-of-line wrapper around [`blake3_compress_chunk0`] for dynamic message
/// blocks so callers can inline small block assembly without duplicating the
/// 7-round compression body.
#[inline(never)]
const fn blake3_compress_chunk0_outlined(
    cv: &mut [u32; 8],
    msg: &[u32; 16],
    block_len: u32,
    flags: u32,
) {
    blake3_compress_chunk0(cv, msg, block_len, flags);
}

/// Unpacks 32 little-endian bytes into 4 `u64` words for fast equality checks.
#[inline]
const fn u64s_from_le_bytes_32(bytes: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]),
    ]
}

/// Per-thread cache of block-0 `BLAKE3` chaining values for the 8 fixed
/// `(scope, TrialStream)` trial prefixes under the most recent `MasterSeed`.
///
/// Every trial derivation prefix is 71-83 bytes, so its first 64-byte block
/// depends only on `(master_seed, common, stream)`. Caching the block-0
/// chaining value is a pure memoization that halves `BLAKE3` compression work
/// on repeated trial derivations without changing any output bit.
struct TrialPrefixCache {
    /// Master seed whose block-0 chaining values are cached (as four `u64`s).
    master: std::cell::Cell<[u64; 4]>,
    /// Bitmask of populated slots (`0..8`) for `master`.
    valid_mask: std::cell::Cell<u8>,
    /// Cached block-0 chaining value for each `(common, stream)` slot.
    cvs: [std::cell::Cell<[u32; 8]>; 8],
}

impl TrialPrefixCache {
    /// Creates an empty per-thread trial-prefix cache.
    const fn new() -> Self {
        Self {
            master: std::cell::Cell::new([0; 4]),
            valid_mask: std::cell::Cell::new(0),
            cvs: [const { std::cell::Cell::new([0; 8]) }; 8],
        }
    }
}

thread_local! {
    /// Per-thread block-0 chaining value cache for [`TrialContext::trial_seed`].
    static TRIAL_PREFIX_CACHE: TrialPrefixCache = const { TrialPrefixCache::new() };
}

/// Computes and stores a missing block-0 chaining value in `cache`.
#[cold]
#[inline(never)]
fn fill_trial_block0_cv(
    cache: &TrialPrefixCache,
    master: &[u8; 32],
    master_words: [u64; 4],
    slot: usize,
) -> [u32; 8] {
    let mut cv = le_words(master);
    blake3_compress_chunk0(
        &mut cv,
        &TRIAL_PREFIX_BLOCK0_WORDS[slot],
        BLAKE3_BLOCK_LEN_U32,
        BLAKE3_KEYED_START_FLAGS,
    );
    let mut mask = cache.valid_mask.get();
    if mask == 0 || cache.master.get() != master_words {
        cache.master.set(master_words);
        mask = 0;
    }
    cache.cvs[slot].set(cv);
    cache.valid_mask.set(mask | (1_u8 << slot));
    cv
}

/// Returns the block-0 `BLAKE3` chaining value for `(master, slot)`, computing
/// and memoizing it lazily per thread.
#[inline]
fn cached_trial_block0_cv(master: &[u8; 32], slot: usize) -> [u32; 8] {
    let master_words = u64s_from_le_bytes_32(master);
    TRIAL_PREFIX_CACHE.with(|cache| {
        let bit = 1_u8 << slot;
        if (cache.valid_mask.get() & bit) != 0 && cache.master.get() == master_words {
            return cache.cvs[slot].get();
        }
        fill_trial_block0_cv(cache, master, master_words, slot)
    })
}

/// Pre-unpacked first 64-byte block of each of the 8 trial prefixes, indexed
/// like [`TRIAL_PREFIXES`].
const TRIAL_PREFIX_BLOCK0_WORDS: [[u32; 16]; 8] = {
    let mut words = [[0; 16]; 8];
    let mut slot = 0;
    while slot < words.len() {
        words[slot] = le_words(TRIAL_PREFIXES[slot]);
        slot += 1;
    }
    words
};

/// Length of the prefix [`build_derivation_prefix`] builds from `namespace`
/// and `suffix`.
const fn derivation_prefix_len(namespace: &[u8], suffix: &[u8]) -> usize {
    ROOT_NAMESPACE.len() + 8 + namespace.len() + suffix.len()
}

/// Builds a frozen V1 domain-separator prefix:
/// `ROOT_NAMESPACE || (namespace.len() as u64).to_le_bytes() || namespace || suffix`.
const fn build_derivation_prefix<const N: usize>(namespace: &[u8], suffix: &[u8]) -> [u8; N] {
    let mut out = [0_u8; N];
    let mut pos = put_bytes(&mut out, 0, ROOT_NAMESPACE);
    pos = put_bytes(&mut out, pos, &(namespace.len() as u64).to_le_bytes());
    pos = put_bytes(&mut out, pos, namespace);
    pos = put_bytes(&mut out, pos, suffix);
    assert!(pos == N, "derivation prefix length mismatch");
    out
}

/// Pre-encoded V1 derivation prefix for `namespace || suffix`.
macro_rules! derivation_prefix {
    ($namespace:expr, $suffix:expr) => {
        build_derivation_prefix::<{ derivation_prefix_len($namespace, $suffix) }>(
            $namespace, $suffix,
        )
    };
}

/// Pre-encoded V1 derivation prefix for [`SeedDeriver::proposal_seed`] and
/// [`SeedDeriver::proposal_dimension_seed`].
const PROPOSAL_PREFIX: [u8; derivation_prefix_len(PROPOSAL_NAMESPACE, &[])] =
    derivation_prefix!(PROPOSAL_NAMESPACE, &[]);
/// Pre-encoded V1 derivation prefix for [`SeedDeriver::acceptance_seed`].
const ACCEPTANCE_PREFIX: [u8; derivation_prefix_len(ACCEPTANCE_NAMESPACE, &[])] =
    derivation_prefix!(ACCEPTANCE_NAMESPACE, &[]);
/// Pre-encoded V1 derivation prefix for [`SeedDeriver::agent_streams`].
const AGENT_PREFIX: [u8; derivation_prefix_len(AGENT_NAMESPACE, &[])] =
    derivation_prefix!(AGENT_NAMESPACE, &[]);
/// Pre-encoded V1 derivation prefix for [`SeedDeriver::lhs_dimension_seed`].
const DOE_LHS_PREFIX: [u8; derivation_prefix_len(DOE_LHS_NAMESPACE, &[])] =
    derivation_prefix!(DOE_LHS_NAMESPACE, &[]);
/// Pre-encoded V1 derivation prefix for [`SeedDeriver::sobol_shift_seed`].
const DOE_SOBOL_SHIFT_PREFIX: [u8; derivation_prefix_len(DOE_SOBOL_SHIFT_NAMESPACE, &[])] =
    derivation_prefix!(DOE_SOBOL_SHIFT_NAMESPACE, &[]);
/// Pre-encoded V1 prefixes for each `(scope, TrialStream)` pair, indexed by
/// [`TrialStream::cache_slot`].
const TRIAL_PREFIXES: [&[u8]; 8] = [
    &derivation_prefix!(INDEPENDENT_NAMESPACE, TRIAL_NOISE_NAMESPACE),
    &derivation_prefix!(INDEPENDENT_NAMESPACE, LAYOUT_NOISE_NAMESPACE),
    &derivation_prefix!(INDEPENDENT_NAMESPACE, EXECUTION_NOISE_NAMESPACE),
    &derivation_prefix!(INDEPENDENT_NAMESPACE, HOLDOUT_NAMESPACE),
    &derivation_prefix!(COMMON_NAMESPACE, TRIAL_NOISE_NAMESPACE),
    &derivation_prefix!(COMMON_NAMESPACE, LAYOUT_NOISE_NAMESPACE),
    &derivation_prefix!(COMMON_NAMESPACE, EXECUTION_NOISE_NAMESPACE),
    &derivation_prefix!(COMMON_NAMESPACE, HOLDOUT_NAMESPACE),
];

/// A stable candidate identity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CandidateId(u64);

impl CandidateId {
    /// Creates an identity from its stable integer representation.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the stable integer representation.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// A stable replication identity within a candidate evaluation.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ReplicationId(u32);

impl ReplicationId {
    /// Creates an identity from its stable integer representation.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the stable integer representation.
    #[must_use]
    pub const fn value(self) -> u32 {
        self.0
    }
}

/// The stable identity of one candidate replication.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TrialId {
    /// Candidate evaluated by this trial.
    candidate: CandidateId,
    /// Replication of the candidate evaluation.
    replication: ReplicationId,
}

impl TrialId {
    /// Creates a trial identity.
    #[must_use]
    pub const fn new(candidate: CandidateId, replication: ReplicationId) -> Self {
        Self {
            candidate,
            replication,
        }
    }

    /// Returns the candidate identity.
    #[must_use]
    pub const fn candidate(self) -> CandidateId {
        self.candidate
    }

    /// Returns the replication identity.
    #[must_use]
    pub const fn replication(self) -> ReplicationId {
        self.replication
    }
}

/// The frozen seed derivation protocol used by this release.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SeedProtocolVersion {
    /// Keyed `BLAKE3` namespaces, little-endian identities, and `ChaCha12` streams.
    V1,
}

/// A caller-supplied 256-bit master seed.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct MasterSeed([u8; 32]);

impl MasterSeed {
    /// Creates a master seed from all 32 bytes.
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Creates a master seed from a little-endian `u64`, with remaining bytes zero.
    #[must_use]
    pub const fn from_u64(value: u64) -> Self {
        let mut bytes = [0_u8; 32];
        put_bytes(&mut bytes, 0, &value.to_le_bytes());
        Self(bytes)
    }

    /// Returns the exact master-seed bytes.
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}

impl fmt::Debug for MasterSeed {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("MasterSeed([REDACTED; 32])")
    }
}

/// A stable, named family of trial randomness.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TrialStream {
    /// Generic evaluator noise.
    TrialNoise,
    /// Layout or initial-condition noise.
    LayoutNoise,
    /// Execution or actuator noise.
    ExecutionNoise,
    /// Independent validation or finalist holdout noise.
    ValidationHoldout,
}

impl TrialStream {
    /// Returns the `0..8` table index for `(common, self)`.
    const fn cache_slot(self, common: bool) -> usize {
        let base = if common { 4 } else { 0 };
        base + match self {
            Self::TrialNoise => 0,
            Self::LayoutNoise => 1,
            Self::ExecutionNoise => 2,
            Self::ValidationHoldout => 3,
        }
    }
}

/// A 32-byte derived seed suitable for exact replay.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DerivedSeed([u8; 32]);

impl DerivedSeed {
    /// Returns the exact derived bytes.
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }

    /// Constructs a fresh pinned `ChaCha12` stream from position 0 for this seed.
    ///
    /// Two calls on the same `DerivedSeed` return identical sequences.
    #[must_use]
    pub const fn rng(self) -> TrialRng {
        TrialRng(Keystream::Start(BlockPosition {
            key: self.0,
            stream: 0,
            block: 0,
        }))
    }
}

/// A pinned `ChaCha12` stream.
///
/// The inherent methods need no imports. `TrialRng` also implements
/// [`rand::Rng`], so `rand` and `rand_distr` samplers can draw from it. The
/// raw stream is pinned; a sampler's output replays only while that sampler's
/// algorithm is unchanged.
pub struct TrialRng(Keystream);

impl Clone for TrialRng {
    fn clone(&self) -> Self {
        Self(match &self.0 {
            Keystream::Start(position) => Keystream::Start(*position),
            Keystream::Single(single) => Keystream::Single(*single),
            Keystream::Wide(wide) => Keystream::Wide(wide.clone()),
            Keystream::Rest(rng) => Keystream::Rest(Box::new(ChaCha12Rng::deserialize_state(
                &rng.serialize_state(),
            ))),
        })
    }
}

impl fmt::Debug for TrialRng {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("TrialRng(..)")
    }
}

/// The words of a `ChaCha12` keystream, consumed exactly as
/// [`ChaCha12Rng`] consumes them.
///
/// Most streams are dropped after a few draws, so their first blocks are
/// computed one at a time instead of in batches. A stream that outlives them
/// continues in batches from the next block: eight blocks where that is
/// cheap, and `ChaCha12Rng`'s four elsewhere. Batches are boxed because short
/// streams, which are moved by value, would otherwise carry their size.
enum Keystream {
    /// Positioned at a block that has not been computed yet.
    Start(BlockPosition),
    /// Reading a block computed alone.
    Single(SingleBlock),
    /// Past the blocks computed alone, reading [`WIDE_BLOCKS`] at a time.
    Wide(Box<WideBuffer>),
    /// Past the blocks computed alone, where wide batches are not cheap.
    Rest(Box<ChaCha12Rng>),
}

/// Blocks a stream computes one at a time before it switches to batches. On
/// Apple M2 one block alone takes about 40% of the cycles of a batch, so two
/// alone cost less than the batch they replace.
const SINGLE_BLOCKS: u8 = 2;

/// A block computed alone, and how far it has been read.
#[derive(Clone, Copy)]
struct SingleBlock {
    /// Where the block sits in the keystream.
    position: BlockPosition,
    /// The block's words.
    words: Block,
    /// The next unread word.
    next: usize,
    /// How many blocks the stream has computed alone, this one included.
    computed: u8,
}

/// Consecutive blocks computed together, and how far they have been read.
#[derive(Clone, Copy)]
struct WideBuffer {
    /// Where the next batch starts.
    following: BlockPosition,
    /// The blocks.
    blocks: [Block; WIDE_BLOCKS],
    /// The next unread word.
    next: usize,
}

impl WideBuffer {
    /// Computes the batch that starts at `position`.
    fn new(position: BlockPosition) -> Self {
        let mut wide = Self {
            following: position,
            blocks: [[0; BLOCK_WORDS]; WIDE_BLOCKS],
            next: 0,
        };
        wide.refill();

        wide
    }

    /// Replaces the blocks with the batch that follows them.
    fn refill(&mut self) {
        chacha12_blocks(self.following, Step::Block, &mut self.blocks);
        self.following.block = self.following.block.wrapping_add(WIDE_BLOCKS as u64);
        self.next = 0;
    }
}

impl Keystream {
    /// Returns the words computed so far and the index of the first unread
    /// one, or `None` at the start and when [`ChaCha12Rng`] holds them.
    #[inline]
    fn computed(&mut self) -> Option<(&[u32], &mut usize)> {
        match self {
            Self::Single(single) => Some((&single.words, &mut single.next)),
            Self::Wide(wide) => Some((wide.blocks.as_flattened(), &mut wide.next)),
            Self::Start(_) | Self::Rest(_) => None,
        }
    }

    /// Returns the next `N` words if all of them are computed already.
    #[inline]
    fn take<const N: usize>(&mut self) -> Option<[u32; N]> {
        let (words, next) = self.computed()?;
        let taken = *words.get(*next..)?.first_chunk()?;
        *next += N;

        Some(taken)
    }

    /// Returns the next word, computing or leaving a block as needed.
    #[inline]
    fn next_word(&mut self) -> u32 {
        match self.take() {
            Some([word]) => word,
            None => self.next_word_slow(),
        }
    }

    /// Computes a block on the first draw, and moves past each block once
    /// every word is read.
    #[cold]
    fn next_word_slow(&mut self) -> u32 {
        if let Self::Rest(rng) = self {
            return rand::Rng::next_u32(rng);
        }
        self.advance();

        self.next_word()
    }

    /// Computes the first block, or moves past blocks whose words are read.
    fn advance(&mut self) {
        let (position, computed) = match self {
            Self::Start(position) => (*position, 0),
            Self::Single(single) => (single.position.after(Step::Block), single.computed),
            Self::Wide(wide) => return wide.refill(),
            Self::Rest(_) => return,
        };
        *self = if computed < SINGLE_BLOCKS {
            Self::Single(SingleBlock {
                position,
                words: chacha12_block(position),
                next: 0,
                computed: computed + 1,
            })
        } else if WIDE_BLOCKS_ARE_CHEAP {
            Self::Wide(Box::new(WideBuffer::new(position)))
        } else {
            let mut rng = ChaCha12Rng::from_seed(position.key);
            rng.set_stream(position.stream);
            rng.set_word_pos(u128::from(position.block) * BLOCK_WORDS as u128);
            Self::Rest(Box::new(rng))
        };
    }

    /// Returns the next two words as a `u64`, low word first.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        match self.take() {
            Some([low, high]) => (u64::from(high) << 32) | u64::from(low),
            None => self.next_u64_slow(),
        }
    }

    /// Returns the next two words when a block ends before or between them.
    #[cold]
    fn next_u64_slow(&mut self) -> u64 {
        if let Self::Rest(rng) = self {
            return rand::Rng::next_u64(rng);
        }

        let last = self.take();
        self.advance();

        if let Some([low]) = last {
            return (u64::from(self.next_word()) << 32) | u64::from(low);
        }

        self.next_u64()
    }

    /// Fills `destination` from whole words in order; a final partial word's
    /// unused bytes are discarded.
    fn fill_bytes(&mut self, mut destination: &mut [u8]) {
        while !destination.is_empty() {
            if let Self::Rest(rng) = self {
                return rand::Rng::fill_bytes(rng, destination);
            }

            let filled = self.computed().map_or(0, |(words, next)| {
                let words = &words[*next..];
                let used = words.len().min(destination.len().div_ceil(4));
                let mut whole = destination.chunks_exact_mut(4);
                let partial_word = words[..used].get(whole.len());

                // Whole words apart from a partial one, so that the loop
                // compiles to a block copy.
                for (bytes, word) in whole.by_ref().zip(words) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }

                if let Some(word) = partial_word {
                    let bytes = whole.into_remainder();
                    bytes.copy_from_slice(&word.to_le_bytes()[..bytes.len()]);
                }

                *next += used;

                destination.len().min(4 * used)
            });

            if filled == 0 {
                self.advance();
            }

            destination = &mut destination[filled..];
        }
    }
}

impl TrialRng {
    /// Returns the stream that begins at `start`, given the block there.
    #[inline]
    const fn from_first_block(start: BlockPosition, words: Block) -> Self {
        Self(Keystream::Single(SingleBlock {
            position: start,
            words,
            next: 0,
            computed: 1,
        }))
    }

    /// Returns the next uniformly distributed `u64` from the stream.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Returns a uniform value in the half-open interval `[0, 1)`.
    #[inline]
    pub fn uniform_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * U64_TO_UNIT_F64
    }

    /// Fills bytes from the stream.
    #[inline]
    pub fn fill_bytes(&mut self, destination: &mut [u8]) {
        self.0.fill_bytes(destination);
    }
}

impl rand::TryRng for TrialRng {
    type Error = std::convert::Infallible;

    #[inline]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0.next_word())
    }

    #[inline]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.0.next_u64())
    }

    #[inline]
    fn try_fill_bytes(&mut self, destination: &mut [u8]) -> Result<(), Self::Error> {
        self.0.fill_bytes(destination);
        Ok(())
    }
}

/// One agent's random streams: a pinned `ChaCha12` key with one stream per
/// tick, split into a window per draw request.
///
/// [`SeedDeriver::agent_streams`] hashes the key once per agent, so drawing a
/// stream only seeks the cipher.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct AgentStreams([u8; 32]);

impl AgentStreams {
    /// Returns the stream for the `call`th draw request of `tick`.
    ///
    /// The first `2^32` calls of a tick have distinct streams; later ones
    /// repeat them.
    #[must_use]
    #[inline]
    pub const fn rng(&self, tick: u64, call: u64) -> TrialRng {
        TrialRng(Keystream::Start(BlockPosition {
            key: self.0,
            stream: tick,
            block: call << (AGENT_CALL_WINDOW_BITS - BLOCK_WORDS.trailing_zeros()),
        }))
    }

    /// Fills `blocks` with the first block of the first draw request's stream
    /// at `tick`, `tick + gap`, and so on, wrapping.
    pub(crate) fn first_blocks(&self, tick: u64, gap: u64, blocks: &mut [Block; WIDE_BLOCKS]) {
        let first = BlockPosition {
            key: self.0,
            stream: tick,
            block: 0,
        };
        chacha12_blocks(first, Step::Streams(gap), blocks);
    }

    /// Returns `self.rng(tick, 0)`, given its first block's `words`.
    #[inline]
    pub(crate) const fn rng_from_first_block(&self, tick: u64, words: &Block) -> TrialRng {
        let start = BlockPosition {
            key: self.0,
            stream: tick,
            block: 0,
        };

        TrialRng::from_first_block(start, *words)
    }
}

// Simulations print their agents' stream roots; the key bytes only add noise.
impl fmt::Debug for AgentStreams {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("AgentStreams(..)")
    }
}

/// Stateless V1 seed derivation rooted at one master seed.
#[derive(Clone, Copy, Debug)]
pub struct SeedDeriver {
    /// Root seed used by every derived stream.
    master: MasterSeed,
}

impl SeedDeriver {
    /// Creates a V1 seed deriver.
    #[must_use]
    pub const fn new(master: MasterSeed) -> Self {
        Self { master }
    }

    /// Returns the frozen protocol version.
    #[must_use]
    pub const fn version(self) -> SeedProtocolVersion {
        SeedProtocolVersion::V1
    }

    /// Derives an independent proposal seed for a stable proposal token.
    #[must_use]
    pub fn proposal_seed(self, token: u64) -> DerivedSeed {
        self.block_seed(&PROPOSAL_PREFIX, [token])
    }

    /// Derives an independent proposal seed for one stable vector dimension.
    #[must_use]
    pub fn proposal_dimension_seed(self, token: u64, dimension: u64) -> DerivedSeed {
        self.block_seed(&PROPOSAL_PREFIX, [token, dimension])
    }

    /// Derives the Latin Hypercube stream of one dimension of a `samples`-point
    /// design.
    #[must_use]
    pub(crate) fn lhs_dimension_seed(self, samples: u64, dimension: u64) -> DerivedSeed {
        self.block_seed(&DOE_LHS_PREFIX, [samples, dimension])
    }

    /// Derives the scrambled-Sobol digital-shift stream of one dimension.
    #[must_use]
    pub(crate) fn sobol_shift_seed(self, dimension: u64) -> DerivedSeed {
        self.block_seed(&DOE_SOBOL_SHIFT_PREFIX, [dimension])
    }

    /// Hashes `prefix || fields` (little-endian) as a single keyed `BLAKE3`
    /// block.
    #[inline]
    fn block_seed<const PREFIX: usize, const FIELDS: usize>(
        self,
        prefix: &[u8; PREFIX],
        fields: [u64; FIELDS],
    ) -> DerivedSeed {
        const { assert!(PREFIX + 8 * FIELDS <= BLAKE3_BLOCK_LEN) };
        let mut block = [0_u8; BLAKE3_BLOCK_LEN];
        block[..PREFIX].copy_from_slice(prefix);
        let mut len = PREFIX;
        for field in fields {
            block[len..len + 8].copy_from_slice(&field.to_le_bytes());
            len += 8;
        }
        let mut cv = le_words(&self.master.0);
        blake3_compress_chunk0(
            &mut cv,
            &le_words(&block),
            u32::try_from(len).unwrap_or(BLAKE3_BLOCK_LEN_U32),
            BLAKE3_KEYED_SINGLE_FLAGS,
        );
        DerivedSeed(le_bytes_from_words_32(&cv))
    }

    /// Derives an optimizer-acceptance seed for a generation and step.
    #[must_use]
    pub fn acceptance_seed(self, generation: u64, step: u64) -> DerivedSeed {
        let mut input = [0_u8; ACCEPTANCE_PREFIX.len() + 16];
        input[..ACCEPTANCE_PREFIX.len()].copy_from_slice(&ACCEPTANCE_PREFIX);
        input[ACCEPTANCE_PREFIX.len()..ACCEPTANCE_PREFIX.len() + 8]
            .copy_from_slice(&generation.to_le_bytes());
        input[ACCEPTANCE_PREFIX.len() + 8..].copy_from_slice(&step.to_le_bytes());
        DerivedSeed(*blake3::keyed_hash(&self.master.0, &input).as_bytes())
    }

    /// Derives the stream root of the agent named `name`.
    ///
    /// The root depends only on the master seed and the name, so an agent's
    /// draws are unaffected by other agents, their order, scheduling, clones,
    /// or how a run is split into segments.
    #[must_use]
    pub fn agent_streams(self, name: &str) -> AgentStreams {
        let length = u64::try_from(name.len()).unwrap_or(u64::MAX).to_le_bytes();
        AgentStreams(
            self.derive_with_tail(&AGENT_PREFIX, &length, name.as_bytes())
                .0,
        )
    }

    /// Hashes `prefix || header || tail` from an uninitialized stack buffer
    /// when it fits, falling back to the heap for unusually long names or tags.
    fn derive_with_tail(self, prefix: &[u8], header: &[u8], tail: &[u8]) -> DerivedSeed {
        let head_len = prefix.len() + header.len();
        let Some(total_len) = head_len.checked_add(tail.len()) else {
            return self.derive_with_tail_heap(prefix, header, tail);
        };
        if total_len > STACK_DERIVATION_INPUT {
            return self.derive_with_tail_heap(prefix, header, tail);
        }
        let mut stack = [std::mem::MaybeUninit::<u8>::uninit(); STACK_DERIVATION_INPUT];
        let base = stack.as_mut_ptr().cast::<u8>();
        // SAFETY: `total_len = prefix.len() + header.len() + tail.len() <= STACK_DERIVATION_INPUT`,
        // so all three non-overlapping writes stay within `stack` and initialize
        // `base[..total_len]` completely before constructing the shared slice.
        let input = unsafe {
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), base, prefix.len());
            std::ptr::copy_nonoverlapping(header.as_ptr(), base.add(prefix.len()), header.len());
            std::ptr::copy_nonoverlapping(tail.as_ptr(), base.add(head_len), tail.len());
            std::slice::from_raw_parts(base, total_len)
        };
        DerivedSeed(*blake3::keyed_hash(&self.master.0, input).as_bytes())
    }

    /// Heap fallback for derivation inputs exceeding [`STACK_DERIVATION_INPUT`].
    #[cold]
    #[inline(never)]
    fn derive_with_tail_heap(self, prefix: &[u8], header: &[u8], tail: &[u8]) -> DerivedSeed {
        let mut heap = Vec::with_capacity(prefix.len() + header.len() + tail.len());
        heap.extend_from_slice(prefix);
        heap.extend_from_slice(header);
        heap.extend_from_slice(tail);
        DerivedSeed(*blake3::keyed_hash(&self.master.0, &heap).as_bytes())
    }
}

impl SeedDeriver {
    /// Visits the streams of `count` proposals in token order, starting at
    /// `first`. `fields` returns what keys a token's seed: the token alone, as
    /// in [`Self::proposal_seed`], or with a dimension, as in
    /// [`Self::proposal_dimension_seed`].
    #[inline]
    pub(crate) fn for_each_proposal_rng<const FIELDS: usize>(
        self,
        first: u64,
        count: usize,
        fields: impl Fn(u64) -> [u64; FIELDS],
        mut visit: impl FnMut(u64, TrialRng),
    ) {
        let mut next = first;
        let mut left = count;

        while left >= WIDE_BLOCKS {
            let tokens = std::array::from_fn(|lane| next + lane as u64);
            self.visit_proposal_batch(tokens, &fields, &mut visit);
            next += WIDE_BLOCKS as u64;
            left -= WIDE_BLOCKS;
        }

        for token in (next..).take(left) {
            visit(token, self.proposal_rng(fields(token)));
        }
    }

    /// Returns the stream of one proposal, given what keys its seed. Computes
    /// the first block at once, since a known position makes that cheaper.
    #[inline(never)]
    fn proposal_rng<const FIELDS: usize>(self, fields: [u64; FIELDS]) -> TrialRng {
        let DerivedSeed(key) = self.block_seed(&PROPOSAL_PREFIX, fields);
        let start = BlockPosition {
            key,
            stream: 0,
            block: 0,
        };

        TrialRng::from_first_block(start, chacha12_block(start))
    }

    /// Visits the streams of eight proposals, whose seeds and first blocks are
    /// computed together. Out of line, its large frame costs shorter batches
    /// nothing.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(never)]
    fn visit_proposal_batch<const FIELDS: usize>(
        self,
        tokens: [u64; WIDE_BLOCKS],
        fields: &impl Fn(u64) -> [u64; FIELDS],
        visit: &mut impl FnMut(u64, TrialRng),
    ) {
        let mut bytes = [0; BLAKE3_BLOCK_LEN];
        let len = PROPOSAL_PREFIX.len() + 8 * FIELDS;
        bytes[..PROPOSAL_PREFIX.len()].copy_from_slice(&PROPOSAL_PREFIX);
        let messages = tokens.map(|token| {
            bytes[PROPOSAL_PREFIX.len()..len]
                .copy_from_slice(fields(token).map(u64::to_le_bytes).as_flattened());

            le_words(&bytes)
        });

        let mut initial = [0; BLOCK_WORDS];
        initial[..8].copy_from_slice(&le_words::<8>(&self.master.0));
        initial[8..12].copy_from_slice(&BLAKE3_IV[..4]);
        initial[14] = u32::try_from(len).unwrap_or(BLAKE3_BLOCK_LEN_U32);
        initial[15] = BLAKE3_KEYED_SINGLE_FLAGS;

        let (keys, blocks) = keyed_first_blocks(&initial, &messages);

        for ((token, key), words) in tokens.into_iter().zip(&keys).zip(blocks) {
            let start = BlockPosition {
                key: le_bytes_from_words_32(key),
                stream: 0,
                block: 0,
            };
            visit(token, TrialRng::from_first_block(start, words));
        }
    }

    /// Visits the streams of eight proposals.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline]
    fn visit_proposal_batch<const FIELDS: usize>(
        self,
        tokens: [u64; WIDE_BLOCKS],
        fields: &impl Fn(u64) -> [u64; FIELDS],
        visit: &mut impl FnMut(u64, TrialRng),
    ) {
        for token in tokens {
            visit(token, self.proposal_rng(fields(token)));
        }
    }
}

/// Complete information required to recreate every named stream for a trial.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ReplayKey {
    /// Seed-protocol version used for derivation.
    version: SeedProtocolVersion,
    /// Root seed from which the trial streams are derived.
    master_seed: MasterSeed,
    /// Stable identity of the evaluated replication.
    trial: TrialId,
    /// Group identifying candidates that share common randomness.
    common_random_group: u64,
}

impl ReplayKey {
    /// Creates a [`SeedProtocolVersion::V1`] replay key from its retained parts.
    ///
    /// To replay a trial in another process, persist
    /// [`master_seed().bytes()`](MasterSeed::bytes), the trial's
    /// [`CandidateId`] and [`ReplicationId`] values, and
    /// [`common_random_group`](Self::common_random_group); `MasterSeed`'s
    /// `Debug` output is redacted and cannot be used. A key rebuilt from those
    /// parts equals the original, so [`TrialContext::from_replay_key`]
    /// recreates every named stream bit for bit.
    ///
    /// ```
    /// use simul::experiment::{
    ///     CandidateId, FixedReplications, MasterSeed, ReplayKey, ReplicationId, TrialContext,
    ///     TrialId, TrialStream, run_serial,
    /// };
    /// use std::convert::Infallible;
    ///
    /// let records = run_serial(
    ///     MasterSeed::from_u64(7),
    ///     FixedReplications::new(2, 3).trials(CandidateId::new(1), ()),
    ///     |_, ctx| {
    ///         let draw = ctx.independent_rng(TrialStream::TrialNoise, "eps").next_u64();
    ///         Ok::<_, Infallible>(draw)
    ///     },
    /// )?;
    /// let original = records[1].replay;
    ///
    /// let seed = original.master_seed().bytes();
    /// let candidate = original.trial().candidate().value();
    /// let replication = original.trial().replication().value();
    /// let group = original.common_random_group();
    ///
    /// let rebuilt = ReplayKey::new(
    ///     MasterSeed::new(seed),
    ///     TrialId::new(CandidateId::new(candidate), ReplicationId::new(replication)),
    ///     group,
    /// );
    /// assert_eq!(original, rebuilt);
    /// let context = TrialContext::from_replay_key(rebuilt);
    /// let replayed = context.independent_rng(TrialStream::TrialNoise, "eps").next_u64();
    /// assert_eq!(Ok(replayed), records[1].result);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn new(master_seed: MasterSeed, trial: TrialId, common_random_group: u64) -> Self {
        Self {
            version: SeedProtocolVersion::V1,
            master_seed,
            trial,
            common_random_group,
        }
    }

    /// Returns the protocol version.
    #[must_use]
    pub const fn version(self) -> SeedProtocolVersion {
        self.version
    }

    /// Returns the master seed.
    #[must_use]
    pub const fn master_seed(self) -> MasterSeed {
        self.master_seed
    }

    /// Returns the trial identity.
    #[must_use]
    pub const fn trial(self) -> TrialId {
        self.trial
    }

    /// Returns the common-random comparison group.
    #[must_use]
    pub const fn common_random_group(self) -> u64 {
        self.common_random_group
    }
}

/// Deterministic identity and named randomness supplied to one evaluation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TrialContext {
    /// Replay metadata backing this context.
    replay: ReplayKey,
}

impl TrialContext {
    /// Creates the context for a scheduled trial.
    const fn new(master_seed: MasterSeed, key: TrialId, common_random_group: u64) -> Self {
        Self {
            replay: ReplayKey::new(master_seed, key, common_random_group),
        }
    }

    /// Reconstructs an exact [`TrialContext`] from a retained [`ReplayKey`].
    ///
    /// Every stream derived from the returned context matches the original
    /// trial bit for bit.
    #[must_use]
    pub const fn from_replay_key(replay: ReplayKey) -> Self {
        Self { replay }
    }

    /// Returns this trial's stable identity.
    #[must_use]
    pub const fn key(self) -> TrialId {
        self.replay.trial
    }

    /// Returns the complete key needed to replay named random streams.
    #[must_use]
    pub const fn replay_key(self) -> ReplayKey {
        self.replay
    }

    /// Derives a stream unique to this candidate, replication, family, and tag.
    #[must_use]
    #[inline]
    pub fn independent_rng(self, stream: TrialStream, tag: &str) -> TrialRng {
        self.independent_seed(stream, tag).rng()
    }

    /// Derives a stream shared by trials with the same `common_random_group`
    /// and [`ReplicationId`].
    ///
    /// [`CandidateId`] is excluded from the seed so paired candidates see
    /// identical draws on each replication while replications vary.
    #[must_use]
    #[inline]
    pub fn common_rng(self, stream: TrialStream, tag: &str) -> TrialRng {
        self.common_seed(stream, tag).rng()
    }

    /// Derives an independent stream seed without consuming it.
    #[must_use]
    #[inline]
    pub fn independent_seed(self, stream: TrialStream, tag: &str) -> DerivedSeed {
        self.trial_seed(stream, tag, false)
    }

    /// Derives a common-random stream seed without consuming it.
    ///
    /// Depends on `common_random_group`, [`ReplicationId`], `stream`, and `tag`,
    /// excluding [`CandidateId`].
    #[must_use]
    #[inline]
    pub fn common_seed(self, stream: TrialStream, tag: &str) -> DerivedSeed {
        self.trial_seed(stream, tag, true)
    }

    /// Derives this trial's common-random or candidate-independent seed.
    #[allow(
        clippy::inline_always,
        reason = "constant streams must fold the prefix table lookup and copy lengths"
    )]
    #[inline(always)]
    fn trial_seed(self, stream: TrialStream, tag: &str, common: bool) -> DerivedSeed {
        let ReplayKey {
            master_seed,
            trial,
            common_random_group,
            ..
        } = self.replay;
        let slot = stream.cache_slot(common);
        let prefix = TRIAL_PREFIXES[slot];
        let scope_id = if common {
            common_random_group
        } else {
            trial.candidate().value()
        };
        let mut header = [0_u8; 20];
        header[..8].copy_from_slice(&scope_id.to_le_bytes());
        header[8..12].copy_from_slice(&trial.replication().value().to_le_bytes());
        header[12..20].copy_from_slice(&u64::try_from(tag.len()).unwrap_or(u64::MAX).to_le_bytes());

        let prefix_tail = &prefix[BLAKE3_BLOCK_LEN..];
        let tail_head_len = prefix_tail.len() + header.len();
        if let Some(rem_len) = tail_head_len
            .checked_add(tag.len())
            .filter(|&len| len <= BLAKE3_BLOCK_LEN)
        {
            let mut block = [0_u8; BLAKE3_BLOCK_LEN];
            block[..prefix_tail.len()].copy_from_slice(prefix_tail);
            block[prefix_tail.len()..tail_head_len].copy_from_slice(&header);
            block[tail_head_len..rem_len].copy_from_slice(tag.as_bytes());
            let mut cv = cached_trial_block0_cv(&master_seed.0, slot);
            let block_len = u32::try_from(rem_len).unwrap_or(BLAKE3_BLOCK_LEN_U32);
            blake3_compress_chunk0_outlined(
                &mut cv,
                &le_words(&block),
                block_len,
                BLAKE3_KEYED_END_FLAGS,
            );
            return DerivedSeed(le_bytes_from_words_32(&cv));
        }
        SeedDeriver::new(master_seed).derive_with_tail(prefix, &header, tag.as_bytes())
    }

    /// Samples the first uniform value in `[0, 1)` from the independent
    /// [`TrialStream::TrialNoise`] stream for `tag`.
    ///
    /// Each call restarts the stream from position 0, so repeated calls with
    /// the same `tag` return the same value; use distinct tags or
    /// [`Self::independent_rng`] for multiple draws.
    #[must_use]
    pub fn sample_independent_f64(self, tag: &str) -> f64 {
        self.independent_rng(TrialStream::TrialNoise, tag)
            .uniform_f64()
    }

    /// Samples the first uniform value in `[0, 1)` from the common-random
    /// [`TrialStream::TrialNoise`] stream for `tag`.
    ///
    /// Each call restarts the stream from position 0, so repeated calls with
    /// the same `tag` return the same value; use distinct tags or
    /// [`Self::common_rng`] for multiple draws.
    #[must_use]
    pub fn sample_common_f64(self, tag: &str) -> f64 {
        self.common_rng(TrialStream::TrialNoise, tag).uniform_f64()
    }
}

/// One requested candidate replication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrialSpec<C> {
    /// Stable trial identity.
    key: TrialId,
    /// Group identifying candidates that share common randomness.
    common_random_group: u64,
    /// Candidate value supplied to the evaluator.
    candidate: C,
}

impl<C> TrialSpec<C> {
    /// Creates a trial request.
    #[must_use]
    pub const fn new(
        candidate: CandidateId,
        replication: ReplicationId,
        common_random_group: u64,
        value: C,
    ) -> Self {
        Self {
            key: TrialId::new(candidate, replication),
            common_random_group,
            candidate: value,
        }
    }

    /// Returns the trial identity.
    #[must_use]
    pub const fn key(&self) -> TrialId {
        self.key
    }

    /// Returns the candidate value.
    #[must_use]
    pub const fn candidate(&self) -> &C {
        &self.candidate
    }

    /// Returns the common-random comparison group.
    #[must_use]
    pub const fn common_random_group(&self) -> u64 {
        self.common_random_group
    }
}

/// A fixed replication schedule with one frozen common-random group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedReplications {
    /// Number of replications requested per candidate.
    count: u32,
    /// Group identifying candidates that share common randomness.
    common_random_group: u64,
}

impl FixedReplications {
    /// Creates a schedule. A count of zero produces no trials.
    #[must_use]
    pub const fn new(count: u32, common_random_group: u64) -> Self {
        Self {
            count,
            common_random_group,
        }
    }

    /// Returns the exact requested replication count.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }

    /// Returns the frozen common-random comparison group.
    #[must_use]
    pub const fn common_random_group(self) -> u64 {
        self.common_random_group
    }

    /// Expands a candidate into stable replication IDs in ascending order.
    ///
    /// Pass a borrowed candidate to share it across replications without cloning
    /// its contents:
    ///
    /// ```
    /// use simul::experiment::{CandidateId, FixedReplications};
    ///
    /// let candidate = vec![1_u64, 2, 3];
    /// let schedule = FixedReplications::new(4, 29);
    /// let trials = schedule.trials(CandidateId::new(0), &candidate);
    /// for trial in trials {
    ///     assert!(std::ptr::eq(*trial.candidate(), &candidate));
    /// }
    /// ```
    pub fn trials<C: Clone>(
        self,
        candidate: CandidateId,
        value: C,
    ) -> impl ExactSizeIterator<Item = TrialSpec<C>> {
        (0..self.count).map(move |replication| {
            TrialSpec::new(
                candidate,
                ReplicationId::new(replication),
                self.common_random_group,
                value.clone(),
            )
        })
    }
}

/// The typed result and exact replay identity of one evaluation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrialRecord<O, E> {
    /// Stable trial identity.
    pub key: TrialId,
    /// Exact key for recreating named random streams.
    pub replay: ReplayKey,
    /// Evaluator outcome or typed evaluator failure.
    pub result: Result<O, E>,
}

/// Memory-retention choice applied after canonical reduction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RetentionPolicy {
    /// Retain no per-trial outcome; summaries remain caller-owned.
    #[default]
    SummariesOnly,
    /// Retain typed failures and their replay keys, but drop successful outcomes.
    FailuresOnly,
    /// Retain every typed outcome and replay key.
    All,
}

/// A retained trial selected by [`retain_records`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetainedTrialRecord<O, E> {
    /// Stable trial identity.
    pub key: TrialId,
    /// Exact replay key.
    pub replay: ReplayKey,
    /// Retained typed outcome or failure.
    pub result: Result<O, E>,
}

/// Applies a retention policy by consuming records without cloning outcomes.
///
/// The default policy returns an empty vector. Callers should first update
/// online summaries, then consume the batch here.
pub fn retain_records<O, E>(
    records: impl IntoIterator<Item = TrialRecord<O, E>>,
    policy: RetentionPolicy,
) -> Vec<RetainedTrialRecord<O, E>> {
    let retained = |record: TrialRecord<O, E>| RetainedTrialRecord {
        key: record.key,
        replay: record.replay,
        result: record.result,
    };
    match policy {
        RetentionPolicy::SummariesOnly => Vec::new(),
        RetentionPolicy::FailuresOnly => records
            .into_iter()
            .filter(|record| record.result.is_err())
            .map(retained)
            .collect(),
        RetentionPolicy::All => records.into_iter().map(retained).collect(),
    }
}

/// Batch validation, allocation, or evaluator-panic failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunError {
    /// A trial identity occurred more than once.
    DuplicateTrial(TrialId),
    /// The supplied iterator exceeded the declared memory bound.
    BatchLimitExceeded {
        /// Maximum permitted retained records.
        limit: usize,
    },
    /// Explicit batch storage could not be allocated.
    Allocation(std::collections::TryReserveError),
    /// The serial evaluator panicked; partial output was discarded.
    WorkloadPanic {
        /// The trial whose evaluation panicked; every earlier trial in
        /// canonical order was evaluated.
        trial: TrialId,
    },
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTrial(trial) => write!(formatter, "duplicate trial: {trial:?}"),
            Self::BatchLimitExceeded { limit } => {
                write!(formatter, "batch exceeds the record limit of {limit}")
            }
            Self::Allocation(_) => formatter.write_str("batch allocation failed"),
            Self::WorkloadPanic { trial } => {
                write!(formatter, "serial evaluator panicked on trial {trial:?}")
            }
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(source) => Some(source),
            Self::DuplicateTrial(_)
            | Self::BatchLimitExceeded { .. }
            | Self::WorkloadPanic { .. } => None,
        }
    }
}

/// Runs a finite batch serially and returns records in canonical trial order.
///
/// Use [`run_serial_bounded`] for input whose size is not already externally
/// bounded. Evaluator errors remain ordered values and do not cancel the batch.
///
/// ```
/// use simul::experiment::{
///     CandidateId, FailurePolicy, FixedReplications, MasterSeed, NonFinitePolicy,
///     TrialStream, aggregate_scalar, run_serial,
/// };
/// use std::convert::Infallible;
///
/// let schedule = FixedReplications::new(8, 0);
/// let records = run_serial(
///     MasterSeed::from_u64(7),
///     schedule.trials(CandidateId::new(0), 10.0_f64),
///     |&base, ctx| {
///         let noise = ctx.common_rng(TrialStream::TrialNoise, "eps").uniform_f64();
///         Ok::<_, Infallible>(base + noise)
///     },
/// )?;
/// let summary = aggregate_scalar(
///     &records,
///     |&score| score,
///     FailurePolicy::RejectCandidate,
///     NonFinitePolicy::RejectCandidate,
/// )?;
/// assert_eq!(8, summary.statistics.count());
/// assert!(summary.statistics.mean() >= 10.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns an error for duplicate identities, allocation failure, or an evaluator
/// panic when unwinding is enabled. Partial output is discarded without retries.
pub fn run_serial<C, O, E>(
    master_seed: MasterSeed,
    trials: impl IntoIterator<Item = TrialSpec<C>>,
    evaluate: impl FnMut(&C, &TrialContext) -> Result<O, E>,
) -> Result<Vec<TrialRecord<O, E>>, RunError> {
    run_serial_bounded(master_seed, trials, NonZeroUsize::MAX, evaluate)
}

/// Runs a serial batch while enforcing a maximum number of retained records.
///
/// # Errors
///
/// Returns an error if input exceeds `limit`, repeats an identity, or batch
/// storage cannot be allocated. These failures precede evaluation. An evaluator
/// panic is caught when unwinding is enabled and discards partial output.
pub fn run_serial_bounded<C, O, E>(
    master_seed: MasterSeed,
    trials: impl IntoIterator<Item = TrialSpec<C>>,
    limit: NonZeroUsize,
    mut evaluate: impl FnMut(&C, &TrialContext) -> Result<O, E>,
) -> Result<Vec<TrialRecord<O, E>>, RunError> {
    let ordered = collect_canonical(trials, limit)?;
    let mut records = Vec::new();
    records
        .try_reserve_exact(ordered.len())
        .map_err(RunError::Allocation)?;
    let Some(mut current) = ordered.first().map(TrialSpec::key) else {
        return Ok(records);
    };
    // One catch around the whole loop keeps unwinding machinery off the
    // per-trial path; `current` names the trial a caught panic came from.
    catch_callback(|| {
        for trial in ordered {
            current = trial.key;
            let context = TrialContext::new(master_seed, trial.key, trial.common_random_group);
            let result = evaluate(&trial.candidate, &context);
            records.push(TrialRecord {
                key: trial.key,
                replay: context.replay_key(),
                result,
            });
        }
    })
    .map_err(|()| RunError::WorkloadPanic { trial: current })?;
    Ok(records)
}

/// Collects at most `limit` trials, sorts them by identity, and rejects duplicates.
fn collect_canonical<C>(
    trials: impl IntoIterator<Item = TrialSpec<C>>,
    limit: NonZeroUsize,
) -> Result<Vec<TrialSpec<C>>, RunError> {
    let trials = trials.into_iter();
    let mut ordered: Vec<TrialSpec<C>> = Vec::new();
    ordered
        .try_reserve(trials.size_hint().0.min(limit.get()))
        .map_err(RunError::Allocation)?;
    let mut strictly_sorted = true;
    for trial in trials {
        if ordered.len() == limit.get() {
            return Err(RunError::BatchLimitExceeded { limit: limit.get() });
        }
        if ordered.len() == ordered.capacity() {
            ordered.try_reserve(1).map_err(RunError::Allocation)?;
        }
        if ordered
            .last()
            .is_some_and(|previous| previous.key >= trial.key)
        {
            strictly_sorted = false;
        }
        ordered.push(trial);
    }
    if !strictly_sorted {
        ordered.sort_unstable_by_key(TrialSpec::key);
        if let Some(pair) = ordered.windows(2).find(|pair| pair[0].key == pair[1].key) {
            return Err(RunError::DuplicateTrial(pair[0].key));
        }
    }
    Ok(ordered)
}

/// Contains callback unwinding; caller-owned mutable state is never retried.
fn catch_callback<T>(callback: impl FnOnce() -> T) -> Result<T, ()> {
    #[cfg(panic = "unwind")]
    {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(callback)).map_err(|payload| {
            // A payload whose destructor panics must not escape as a second unwind.
            if let Err(nested) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(payload);
            })) {
                std::mem::forget(nested);
            }
        })
    }
    #[cfg(not(panic = "unwind"))]
    {
        Ok(callback())
    }
}

/// Configuration for the optional bounded Rayon executor.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParallelConfig {
    /// Requested worker capacity, capped by available parallelism.
    workers: NonZeroUsize,
    /// Maximum number of records retained by one batch.
    batch_limit: NonZeroUsize,
}

#[cfg(feature = "parallel")]
impl ParallelConfig {
    /// Creates a configuration with explicit worker and batch bounds.
    #[must_use]
    pub const fn new(workers: NonZeroUsize, batch_limit: NonZeroUsize) -> Self {
        Self {
            workers,
            batch_limit,
        }
    }

    /// Returns the requested worker maximum.
    ///
    /// The effective worker count for a batch is
    /// `min(workers, available_parallelism, trial_count)`.
    #[must_use]
    pub const fn workers(self) -> NonZeroUsize {
        self.workers
    }

    /// Returns the largest number of trials one batch accepts.
    ///
    /// Larger batches fail with [`RunError::BatchLimitExceeded`] before any
    /// factory or evaluator callback runs.
    #[must_use]
    pub const fn batch_limit(self) -> NonZeroUsize {
        self.batch_limit
    }

    /// Returns `workers` capped by available parallelism (one if unknown).
    fn capacity(self) -> usize {
        let available = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        self.workers.get().min(available.get())
    }
}

/// A caller-owned dedicated Rayon pool for repeated bounded batches.
///
/// Worker capacity is captured at construction as the smaller of the requested
/// count and available parallelism (or one if availability cannot be determined).
/// Later runs reuse those threads, even when batch sizes or available parallelism
/// change; each batch uses at most one workspace per worker and at most one per trial.
/// Only the pool and configuration persist. Workspaces and output storage belong
/// to each run, so mutable evaluator state is never implicitly carried forward.
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub struct ParallelExecutor {
    /// Dedicated threads retained until the executor is dropped.
    pool: rayon::ThreadPool,
    /// Requested bounds applied to every batch.
    config: ParallelConfig,
}

#[cfg(feature = "parallel")]
impl ParallelExecutor {
    /// Creates a dedicated pool with worker capacity fixed for its lifetime.
    ///
    /// # Errors
    ///
    /// Returns an error if Rayon cannot construct the dedicated worker pool.
    pub fn new(config: ParallelConfig) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.capacity())
            .build()?;
        Ok(Self { pool, config })
    }

    /// Runs a bounded batch on the existing pool in canonical trial order.
    ///
    /// The evaluator contract and failure ordering are the same as [`run_parallel`].
    /// Every run validates input and allocates all batch storage before invoking
    /// fresh workspace factories on the caller thread, once per worker.
    /// All factories must succeed before evaluation starts. Empty batches invoke
    /// no callbacks. Workspaces are dropped after the batch, including on failure;
    /// the pool remains available for later runs without creating new threads.
    ///
    /// # Errors
    ///
    /// Returns batch validation/allocation or workspace-initialization failures
    /// before evaluation. When unwinding is enabled, callback panics are caught;
    /// evaluator panics join all workers, select the lowest panicking trial,
    /// and discard partial output without retries.
    pub fn run<C, O, E, W, WE>(
        &self,
        master_seed: MasterSeed,
        trials: impl IntoIterator<Item = TrialSpec<C>>,
        init_worker: impl FnMut() -> Result<W, WE>,
        evaluate: impl Fn(&mut W, &C, &TrialContext) -> Result<O, E> + Send + Sync,
    ) -> Result<Vec<TrialRecord<O, E>>, ParallelRunError<WE>>
    where
        C: Send + Sync,
        O: Send,
        E: Send,
        W: Send,
    {
        run_parallel_with_pool(
            master_seed,
            trials,
            self.config,
            Some(&self.pool),
            init_worker,
            evaluate,
        )
    }
}

/// Failure to configure or run the optional parallel executor.
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub enum ParallelRunError<WE> {
    /// Batch validation or explicit storage allocation failed before callbacks.
    Batch(RunError),
    /// Rayon could not construct the dedicated worker pool.
    Pool(rayon::ThreadPoolBuildError),
    /// A caller-thread workspace factory returned a typed error.
    WorkerInitialization {
        /// Zero-based index of the failing factory call.
        worker: usize,
        /// Original workspace initialization error.
        source: WE,
    },
    /// A caller-thread workspace factory panicked.
    WorkerFactoryPanic {
        /// Zero-based index of the panicking factory call.
        worker: usize,
    },
    /// An evaluator panicked; all workers joined and partial output was discarded.
    WorkloadPanic {
        /// The lowest panicking trial in canonical order. Every trial before it
        /// was evaluated, so the identity does not depend on scheduling.
        trial: TrialId,
    },
}

#[cfg(feature = "parallel")]
impl<WE> fmt::Display for ParallelRunError<WE> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Batch(_) => formatter.write_str("invalid parallel batch"),
            Self::Pool(_) => formatter.write_str("worker pool construction failed"),
            Self::WorkerInitialization { worker, .. } => {
                write!(formatter, "worker {worker} initialization failed")
            }
            Self::WorkerFactoryPanic { worker } => {
                write!(formatter, "worker {worker} factory panicked")
            }
            Self::WorkloadPanic { trial } => {
                write!(formatter, "evaluator panicked on trial {trial:?}")
            }
        }
    }
}

#[cfg(feature = "parallel")]
impl<WE: std::error::Error + 'static> std::error::Error for ParallelRunError<WE> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Batch(source) => Some(source),
            Self::Pool(source) => Some(source),
            Self::WorkerInitialization { source, .. } => Some(source),
            Self::WorkerFactoryPanic { .. } | Self::WorkloadPanic { .. } => None,
        }
    }
}

/// Chunks per worker: enough to even out uneven trial costs, few enough that
/// claiming one is negligible next to evaluating it.
#[cfg(feature = "parallel")]
const CHUNKS_PER_WORKER: usize = 8;

/// A contiguous canonical run of trials with its output storage reserved
/// before callbacks; workers claim chunks in canonical order.
#[cfg(feature = "parallel")]
struct ParallelChunk<'a, C, O, E> {
    /// Borrowed canonical input, never cloned or redistributed during evaluation.
    trials: &'a [TrialSpec<C>],
    /// Guard for the initialized prefix of one disjoint output range.
    records: RecordRange<'a, TrialRecord<O, E>>,
    /// The trial whose evaluation unwound, if one did.
    panicked: Option<TrialId>,
}

/// Owns destruction of partially initialized output until the run succeeds.
#[cfg(feature = "parallel")]
struct RecordRange<'a, T> {
    /// Disjoint portion of the final output vector's spare capacity.
    storage: &'a mut [std::mem::MaybeUninit<T>],
    /// Exactly this prefix contains live values owned by the guard.
    initialized: usize,
}

#[cfg(feature = "parallel")]
impl<T> RecordRange<'_, T> {
    /// Writes a value before taking ownership of its destruction.
    const fn push(&mut self, value: T) {
        self.storage[self.initialized].write(value);
        self.initialized += 1;
    }
}

#[cfg(feature = "parallel")]
impl<T> Drop for RecordRange<'_, T> {
    fn drop(&mut self) {
        let initialized = &mut self.storage[..self.initialized];
        // SAFETY: push initializes before extending the exclusively owned
        // prefix. Success disarms this guard before the Vec takes ownership.
        // Dropping the prefix as one slice keeps dropping after a panicking
        // element instead of leaking the rest.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                initialized.as_mut_ptr().cast::<T>(),
                initialized.len(),
            ));
        }
    }
}

/// A worker's workspace on cache lines of its own. Side by side, small
/// workspaces share lines, and each worker's writes stall its neighbors.
/// Apple cores have 128-byte lines, and `x86_64` prefetches 64-byte pairs.
#[cfg(feature = "parallel")]
#[repr(align(128))]
struct IsolatedWorkspace<W>(W);

/// Runs a bounded batch in a dedicated Rayon pool with worker-local state.
///
/// Conforming evaluators must depend only on the candidate, context, immutable
/// configuration, and unobservable worker-local scratch. Output order is always
/// canonical and independent of scheduling or worker count. Each worker owns
/// exactly one mutable workspace, initialized on the caller thread, and claims
/// small contiguous chunks of the canonical batch until none remain, so uneven
/// trial costs do not leave workers idle. All storage and the dedicated pool
/// are prepared before factories run; all factories succeed before any
/// evaluation begins. Empty input needs neither. Use [`ParallelExecutor`] to
/// reuse a dedicated pool across multiple batches.
///
/// # Errors
///
/// Returns typed batch, pool, or workspace-initialization failures before any
/// evaluations. When unwinding is enabled, factory and evaluator panics become
/// typed errors. After an evaluator panic, workers finish their claimed chunks
/// and claim no more; the error names the lowest panicking trial in canonical
/// order, and partial output is discarded without retrying callbacks.
#[cfg(feature = "parallel")]
pub fn run_parallel<C, O, E, W, WE>(
    master_seed: MasterSeed,
    trials: impl IntoIterator<Item = TrialSpec<C>>,
    config: ParallelConfig,
    init_worker: impl FnMut() -> Result<W, WE>,
    evaluate: impl Fn(&mut W, &C, &TrialContext) -> Result<O, E> + Send + Sync,
) -> Result<Vec<TrialRecord<O, E>>, ParallelRunError<WE>>
where
    C: Send + Sync,
    O: Send,
    E: Send,
    W: Send,
{
    run_parallel_with_pool(master_seed, trials, config, None, init_worker, evaluate)
}

/// Shares batch ownership and callback ordering between one-shot and reused pools.
#[cfg(feature = "parallel")]
fn run_parallel_with_pool<C, O, E, W, WE>(
    master_seed: MasterSeed,
    trials: impl IntoIterator<Item = TrialSpec<C>>,
    config: ParallelConfig,
    pool: Option<&rayon::ThreadPool>,
    mut init_worker: impl FnMut() -> Result<W, WE>,
    evaluate: impl Fn(&mut W, &C, &TrialContext) -> Result<O, E> + Send + Sync,
) -> Result<Vec<TrialRecord<O, E>>, ParallelRunError<WE>>
where
    C: Send + Sync,
    O: Send,
    E: Send,
    W: Send,
{
    use rayon::prelude::*;

    let ordered = collect_canonical(trials, config.batch_limit).map_err(ParallelRunError::Batch)?;
    let mut records = Vec::new();
    if ordered.is_empty() {
        return Ok(records);
    }
    let allocation = |source| ParallelRunError::Batch(RunError::Allocation(source));
    records
        .try_reserve_exact(ordered.len())
        .map_err(allocation)?;

    let capacity = pool.map_or_else(|| config.capacity(), rayon::ThreadPool::current_num_threads);
    let workers = capacity.min(ordered.len());
    let chunk_size = ordered.len().div_ceil(workers * CHUNKS_PER_WORKER);
    let chunk_count = ordered.len().div_ceil(chunk_size);
    let mut workspaces = Vec::new();
    workspaces.try_reserve_exact(workers).map_err(allocation)?;
    let mut chunks = Vec::new();
    chunks.try_reserve_exact(chunk_count).map_err(allocation)?;
    // Each worker keeps the chunks it evaluated, so their guards outlive the
    // parallel section; any worker may evaluate every chunk.
    let mut finished = Vec::new();
    finished.try_reserve_exact(workers).map_err(allocation)?;
    for _ in 0..workers {
        let mut done = Vec::new();
        done.try_reserve_exact(chunk_count).map_err(allocation)?;
        finished.push(done);
    }
    let output = &mut records.spare_capacity_mut()[..ordered.len()];
    for (trials, storage) in ordered
        .chunks(chunk_size)
        .zip(output.chunks_mut(chunk_size))
    {
        chunks.push(ParallelChunk {
            trials,
            records: RecordRange {
                storage,
                initialized: 0,
            },
            panicked: None,
        });
    }

    let owned_pool;
    let pool = if let Some(pool) = pool {
        pool
    } else {
        owned_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(ParallelRunError::Pool)?;
        &owned_pool
    };
    for worker in 0..workers {
        let workspace = catch_callback(&mut init_worker)
            .map_err(|()| ParallelRunError::WorkerFactoryPanic { worker })?
            .map_err(|source| ParallelRunError::WorkerInitialization { worker, source })?;
        workspaces.push(IsolatedWorkspace(workspace));
    }

    let queue = std::sync::Mutex::new(chunks.into_iter());
    let stop = std::sync::atomic::AtomicBool::new(false);
    pool.install(|| {
        workspaces
            .par_iter_mut()
            .zip(finished.par_iter_mut())
            .for_each(|(IsolatedWorkspace(workspace), done)| {
                evaluate_claimed_chunks(&queue, &stop, workspace, done, master_seed, &evaluate);
            });
    });
    if let Some(trial) = finished
        .iter()
        .flatten()
        .filter_map(|chunk| chunk.panicked)
        .min()
    {
        return Err(ParallelRunError::WorkloadPanic { trial });
    }
    let mut evaluated = 0;
    for chunk in finished.iter_mut().flatten() {
        assert_eq!(
            chunk.records.initialized,
            chunk.records.storage.len(),
            "a chunk that did not panic must have written every reserved slot"
        );
        evaluated += chunk.records.initialized;
        chunk.records.initialized = 0;
    }
    assert_eq!(
        evaluated,
        ordered.len(),
        "without a panic, workers claim every chunk"
    );
    drop(finished);
    drop(queue);
    // SAFETY: the assertions above proved that the evaluated chunks are
    // fully initialized and together cover all ordered.len() reserved slots;
    // chunk ranges are disjoint and all parallel work joined. Guards are
    // disarmed and no mutable slices remain; records is sole owner.
    unsafe { records.set_len(ordered.len()) };
    Ok(records)
}

/// One worker's loop: claims chunks in canonical order and evaluates them
/// with its workspace, keeping each evaluated chunk in `done`.
///
/// Workers stop claiming after any panic but finish a claimed chunk. Since
/// chunks are claimed in canonical order, the lowest panicking trial is always
/// evaluated and so reported.
#[cfg(feature = "parallel")]
fn evaluate_claimed_chunks<'a, C, O, E, W>(
    queue: &std::sync::Mutex<std::vec::IntoIter<ParallelChunk<'a, C, O, E>>>,
    stop: &std::sync::atomic::AtomicBool,
    workspace: &mut W,
    done: &mut Vec<ParallelChunk<'a, C, O, E>>,
    master_seed: MasterSeed,
    evaluate: &impl Fn(&mut W, &C, &TrialContext) -> Result<O, E>,
) {
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        let claimed = queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .next();
        let Some(mut chunk) = claimed else {
            break;
        };
        let unwound = catch_callback(|| {
            for trial in chunk.trials {
                let context = TrialContext::new(master_seed, trial.key, trial.common_random_group);
                let result = evaluate(workspace, &trial.candidate, &context);
                chunk.records.push(TrialRecord {
                    key: trial.key,
                    replay: context.replay_key(),
                    result,
                });
            }
        })
        .is_err();
        if unwound {
            chunk.panicked = chunk
                .trials
                .get(chunk.records.initialized)
                .map(|trial| trial.key);
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // Capacity for every chunk was reserved before callbacks.
        done.push(chunk);
        if unwound {
            // The workspace may be half-updated.
            break;
        }
    }
}

/// A finite floating-point value accepted for ranking or replacement policies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FiniteValue(f64);

// Every FiniteValue is finite (never NaN), so equality is reflexive and
// partial_cmp always yields a total order consistent with PartialEq
// (-0.0 == 0.0 compares Equal).
impl Eq for FiniteValue {}

impl Ord for FiniteValue {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for FiniteValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl TryFrom<f64> for FiniteValue {
    type Error = NonFiniteValue;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<FiniteValue> for f64 {
    fn from(value: FiniteValue) -> Self {
        value.get()
    }
}

impl FiniteValue {
    /// Validates and wraps a finite value.
    ///
    /// # Errors
    ///
    /// Returns [`NonFiniteValue`] when `value` is NaN or infinite.
    pub const fn new(value: f64) -> Result<Self, NonFiniteValue> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(NonFiniteValue { value })
        }
    }

    /// Returns the wrapped finite value.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// A rejected non-finite floating-point observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonFiniteValue {
    /// The rejected value.
    pub value: f64,
}

impl fmt::Display for NonFiniteValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "non-finite floating-point value: {}", self.value)
    }
}

impl std::error::Error for NonFiniteValue {}

/// Reducer failure caused by an empty or invalid observation set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReduceError {
    /// At least one observation is required.
    Empty,
    /// A non-finite scalar was supplied.
    NonFinite(NonFiniteValue),
    /// A scalar update exceeded the representable count or finite arithmetic range.
    ArithmeticOverflow,
    /// Wilson's positive finite z-score was invalid.
    InvalidWilsonZ(f64),
}

impl From<NonFiniteValue> for ReduceError {
    fn from(source: NonFiniteValue) -> Self {
        Self::NonFinite(source)
    }
}

impl fmt::Display for ReduceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("cannot reduce an empty observation set"),
            Self::NonFinite(_) => formatter.write_str("invalid scalar observation"),
            Self::ArithmeticOverflow => {
                formatter.write_str("scalar reduction exceeded representable finite arithmetic")
            }
            Self::InvalidWilsonZ(z) => {
                write!(
                    formatter,
                    "Wilson z-score must be finite and positive, got {z}"
                )
            }
        }
    }
}

impl std::error::Error for ReduceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NonFinite(source) => Some(source),
            Self::Empty | Self::ArithmeticOverflow | Self::InvalidWilsonZ(_) => None,
        }
    }
}

/// Online Bernoulli reducer with Wilson-score confidence intervals.
///
/// [`Default`] uses `z ≈ 1.96` (95% two-sided confidence interval).
///
/// ```
/// use simul::experiment::BernoulliReducer;
///
/// let summary = BernoulliReducer::from_results([true, true, true, false])?;
/// assert_eq!(4, summary.attempts());
/// assert_eq!(3, summary.successes());
/// assert!((summary.rate() - 0.75).abs() < 1e-12);
/// assert!(summary.wilson_lower() < summary.rate());
/// assert!(summary.rate() < summary.wilson_upper());
/// # Ok::<(), simul::experiment::ReduceError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BernoulliReducer {
    /// Number of observations processed.
    attempts: u64,
    /// Number of successful observations.
    successes: u64,
    /// Normal-distribution z-score used for the confidence interval.
    wilson_z: f64,
}

impl Default for BernoulliReducer {
    fn default() -> Self {
        Self {
            attempts: 0,
            successes: 0,
            wilson_z: 1.959_963_984_540_054,
        }
    }
}

impl BernoulliReducer {
    /// Creates a reducer using a positive finite normal z-score.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::InvalidWilsonZ`] when `wilson_z` is non-positive
    /// or non-finite.
    pub fn new(wilson_z: f64) -> Result<Self, ReduceError> {
        if !wilson_z.is_finite() || wilson_z <= 0.0 {
            return Err(ReduceError::InvalidWilsonZ(wilson_z));
        }
        Ok(Self {
            wilson_z,
            ..Self::default()
        })
    }

    /// Observes one success or failure without allocation.
    pub const fn observe(&mut self, success: bool) {
        self.attempts += 1;
        self.successes += success as u64;
    }

    /// Reduces an iterator using the default 95% Wilson interval.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::Empty`] when `results` contains no observations.
    pub fn from_results(
        results: impl IntoIterator<Item = bool>,
    ) -> Result<BernoulliSummary, ReduceError> {
        let mut reducer = Self::default();
        for result in results {
            reducer.observe(result);
        }
        reducer.finish()
    }

    /// Finishes the reduction; an empty reducer is an explicit error.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::Empty`] when no observations were recorded.
    pub fn finish(self) -> Result<BernoulliSummary, ReduceError> {
        if self.attempts == 0 {
            return Err(ReduceError::Empty);
        }
        let n = self.attempts as f64;
        let rate = self.successes as f64 / n;
        let scaled_z = self.wilson_z / n.sqrt();
        // Rationalize the lower root instead of subtracting nearly equal
        // center and radius terms. Scale by z² when it exceeds n, so neither
        // the squared z-score nor the root calculation can overflow.
        let (lower, upper) = if scaled_z > 1.0 {
            let inverse_square = scaled_z.recip().powi(2);
            let root = (4.0 * rate * (1.0 - rate))
                .mul_add(inverse_square, 1.0)
                .sqrt();
            let numerator = (2.0 * rate).mul_add(inverse_square, 1.0 + root);
            (
                rate * (2.0 * rate * inverse_square / numerator),
                numerator / (2.0 * (1.0 + inverse_square)),
            )
        } else {
            let square = scaled_z * scaled_z;
            let root = scaled_z * scaled_z.hypot(2.0 * (rate * (1.0 - rate)).sqrt());
            let numerator = rate.mul_add(2.0, square + root);
            let lower = if self.successes == 0 {
                0.0
            } else {
                rate * (2.0 * rate / numerator)
            };
            (lower, numerator / (2.0 * (1.0 + square)))
        };
        Ok(BernoulliSummary {
            attempts: self.attempts,
            successes: self.successes,
            rate,
            wilson_lower: lower.max(0.0),
            wilson_upper: upper.min(1.0),
        })
    }
}

/// Final Bernoulli statistics, built only by [`BernoulliReducer`].
///
/// Every value is finite, the Wilson bounds lie in `[0, 1]`, and
/// `successes <= attempts`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BernoulliSummary {
    /// Number of observations.
    attempts: u64,
    /// Number of successful observations.
    successes: u64,
    /// Maximum-likelihood success probability.
    rate: f64,
    /// Lower Wilson-score confidence bound.
    wilson_lower: f64,
    /// Upper Wilson-score confidence bound.
    wilson_upper: f64,
}

impl BernoulliSummary {
    /// Returns the number of observations.
    #[must_use]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Returns the number of successful observations.
    #[must_use]
    pub const fn successes(&self) -> u64 {
        self.successes
    }

    /// Returns the maximum-likelihood success probability (`successes / attempts`).
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }

    /// Returns the lower Wilson-score confidence bound, clamped to `[0, 1]`.
    /// Exactly `0.0` when `successes == 0`.
    #[must_use]
    pub const fn wilson_lower(&self) -> f64 {
        self.wilson_lower
    }

    /// Returns the upper Wilson-score confidence bound, clamped to `[0, 1]`.
    #[must_use]
    pub const fn wilson_upper(&self) -> f64 {
        self.wilson_upper
    }
}

/// Online finite-scalar reducer using Welford's stable recurrence.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScalarReducer {
    /// Number of observations processed.
    count: u64,
    /// Running arithmetic mean.
    mean: f64,
    /// Running sum of squared deviations from the mean.
    sum_squared_deviation: f64,
    /// Minimum observation.
    min: f64,
    /// Maximum observation.
    max: f64,
}

impl ScalarReducer {
    /// Observes one finite value without retaining prior values.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::NonFinite`] when `value` is NaN or infinite.
    /// Returns [`ReduceError::ArithmeticOverflow`] when the count or Welford
    /// recurrence cannot be represented. Rejected observations leave the reducer
    /// unchanged.
    #[inline]
    pub fn observe(&mut self, value: f64) -> Result<(), ReduceError> {
        let finite = FiniteValue::new(value).map_err(ReduceError::NonFinite)?;
        self.observe_finite(finite.get())
    }

    /// Observes a pre-validated finite scalar value.
    //
    // Keep Welford's multiply and addition separate: contraction changes the
    // established floating-point reduction results.
    #[inline]
    #[allow(clippy::suboptimal_flops)]
    pub(super) fn observe_finite(&mut self, value: f64) -> Result<(), ReduceError> {
        let count = self
            .count
            .checked_add(1)
            .ok_or(ReduceError::ArithmeticOverflow)?;
        if count == 1 {
            self.count = count;
            self.mean = value;
            self.min = value;
            self.max = value;
            return Ok(());
        }
        let delta = value - self.mean;
        let mean = self.mean + delta / count as f64;
        let delta_after = value - mean;
        let sum_squared_deviation = self.sum_squared_deviation + delta * delta_after;
        // Because `value` and `self.mean` are finite and `count >= 2`:
        // - if `delta` overflows to ±inf, `mean = ±inf`, `delta_after = ∓inf`,
        //   and `delta * delta_after = -inf`, making `sum_squared_deviation = -inf`;
        // - if `delta` is finite, `mean` lies between `self.mean` and `value`
        //   and `|delta_after| <= |delta|`, so both are finite and only
        //   `sum_squared_deviation` can overflow or go negative.
        if !(sum_squared_deviation.is_finite() && sum_squared_deviation >= 0.0) {
            return Err(ReduceError::ArithmeticOverflow);
        }
        self.count = count;
        self.mean = mean;
        self.sum_squared_deviation = sum_squared_deviation;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        Ok(())
    }

    /// Reduces finite scalar observations.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::NonFinite`] for a non-finite observation,
    /// [`ReduceError::ArithmeticOverflow`] for an unrepresentable update, or
    /// [`ReduceError::Empty`] when `results` contains no observations.
    pub fn from_results(
        results: impl IntoIterator<Item = f64>,
    ) -> Result<ScalarSummary, ReduceError> {
        let mut reducer = Self::default();
        for result in results {
            reducer.observe(result)?;
        }
        reducer.finish()
    }

    /// Finishes the reduction; variance and standard error are absent for one sample.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::Empty`] when no observations were recorded.
    pub fn finish(self) -> Result<ScalarSummary, ReduceError> {
        if self.count == 0 {
            return Err(ReduceError::Empty);
        }
        let sample_variance =
            (self.count > 1).then(|| self.sum_squared_deviation / (self.count - 1) as f64);
        let standard_error = sample_variance.map(|variance| (variance / self.count as f64).sqrt());
        Ok(ScalarSummary {
            count: self.count,
            mean: self.mean,
            sample_variance,
            standard_error,
            min: self.min,
            max: self.max,
        })
    }
}

/// Final finite-scalar statistics, built only by [`ScalarReducer`].
///
/// Every value is finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarSummary {
    /// Number of observations.
    count: u64,
    /// Arithmetic mean.
    mean: f64,
    /// Unbiased sample variance, absent for one observation.
    sample_variance: Option<f64>,
    /// Standard error of the mean, absent for one observation.
    standard_error: Option<f64>,
    /// Minimum observation.
    min: f64,
    /// Maximum observation.
    max: f64,
}

impl ScalarSummary {
    /// Returns the number of observations reduced.
    ///
    /// When produced by [`aggregate_scalar`], this counts accepted finite
    /// scores plus `ReplaceWith` substitutes, excluding ignored failures or
    /// non-finite values, so it may be smaller than
    /// [`CandidateSummary::requested`].
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Returns the arithmetic mean.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Returns the unbiased sample variance, absent for one observation.
    #[must_use]
    pub const fn sample_variance(&self) -> Option<f64> {
        self.sample_variance
    }

    /// Returns the standard error of the mean, absent for one observation.
    #[must_use]
    pub const fn standard_error(&self) -> Option<f64> {
        self.standard_error
    }

    /// Returns the minimum observation.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Returns the maximum observation.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// Returns a symmetric confidence interval `(lower, upper)` around
    /// [`Self::mean`] using `critical_value * standard_error`, or `None` when
    /// fewer than two observations were recorded.
    ///
    /// # Errors
    ///
    /// Returns [`ReduceError::InvalidWilsonZ`] when `critical_value` is not
    /// finite and positive, or [`ReduceError::ArithmeticOverflow`] when the
    /// interval bounds overflow finite `f64`.
    pub fn confidence_interval(
        &self,
        critical_value: f64,
    ) -> Result<Option<(f64, f64)>, ReduceError> {
        if !critical_value.is_finite() || critical_value <= 0.0 {
            return Err(ReduceError::InvalidWilsonZ(critical_value));
        }
        let Some(se) = self.standard_error else {
            return Ok(None);
        };
        let half_width = critical_value * se;
        let lower = self.mean - half_width;
        let upper = self.mean + half_width;
        if !half_width.is_finite() || !lower.is_finite() || !upper.is_finite() {
            return Err(ReduceError::ArithmeticOverflow);
        }
        Ok(Some((lower, upper)))
    }

    /// Returns a two-sided 95% Student-t confidence interval `(lower, upper)`
    /// for [`Self::mean`] with `count - 1` degrees of freedom, or `None` when
    /// `count < 2` or the interval bounds overflow.
    #[must_use]
    pub fn ci_95(&self) -> Option<(f64, f64)> {
        if self.count < 2 {
            return None;
        }
        let critical = super::stats::student_t_95_critical(self.count - 1)?;
        self.confidence_interval(critical).ok().flatten()
    }
}

/// Explicit treatment of typed evaluator failures during aggregation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailurePolicy<T> {
    /// Rejects the candidate with [`AggregateError::EvaluationFailed`] when any
    /// evaluation fails. Takes precedence over [`NonFinitePolicy::RejectCandidate`].
    RejectCandidate,
    /// Exclude failed evaluations while retaining their count.
    Ignore,
    /// Convert each failed evaluation to this declared observation.
    ReplaceWith(T),
}

/// Explicit treatment of non-finite scalar observations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NonFinitePolicy {
    /// Rejects the candidate with [`AggregateError::NonFinite`] when any
    /// successful evaluation produces NaN or infinity.
    RejectCandidate,
    /// Exclude non-finite observations while retaining requested counts.
    Ignore,
    /// Replace each non-finite observation with a finite declared penalty.
    ReplaceWith(FiniteValue),
}

/// Why a candidate could not produce an eligible aggregate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregateError {
    /// No records were supplied.
    Empty,
    /// Records from more than one candidate were mixed.
    MixedCandidates,
    /// Record count cannot be represented by the public count fields.
    TooManyRecords,
    /// At least one typed evaluation failed under reject policy.
    EvaluationFailed {
        /// Number of typed evaluation failures.
        failures: u32,
    },
    /// At least one scalar was non-finite under reject policy.
    NonFinite {
        /// Number of non-finite successful evaluations.
        observations: u32,
    },
    /// Every observation was excluded by policy.
    NoUsableObservations,
    /// Accepted scalar observations overflowed the reducer's arithmetic.
    ArithmeticOverflow,
}

impl fmt::Display for AggregateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("cannot aggregate an empty record slice"),
            Self::MixedCandidates => {
                formatter.write_str("cannot aggregate records from more than one candidate")
            }
            Self::TooManyRecords => formatter.write_str("record count exceeds u32::MAX"),
            Self::EvaluationFailed { failures } => {
                write!(
                    formatter,
                    "candidate rejected after {failures} evaluation failure(s)"
                )
            }
            Self::NonFinite { observations } => {
                write!(
                    formatter,
                    "candidate rejected after {observations} non-finite observation(s)"
                )
            }
            Self::NoUsableObservations => {
                formatter.write_str("no usable observations remained after applying policies")
            }
            Self::ArithmeticOverflow => {
                formatter.write_str("scalar aggregation exceeded representable finite arithmetic")
            }
        }
    }
}

impl std::error::Error for AggregateError {}

/// Compact per-candidate counts and typed statistics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateSummary<S> {
    /// Candidate identity.
    pub candidate: CandidateId,
    /// Total records supplied (`completed + failed == requested`).
    pub requested: u32,
    /// Successful evaluator calls (`Ok` records), including any whose score
    /// was non-finite or excluded by [`NonFinitePolicy`].
    pub completed: u32,
    /// Typed evaluator failures (`Err` records).
    pub failed: u32,
    /// Reduced statistics over accepted or explicitly replaced observations.
    pub statistics: S,
}

/// Aggregates typed Bernoulli records with an explicit failure policy.
///
/// # Errors
///
/// Returns [`AggregateError`] when the records are empty, mix candidates,
/// exceed public count capacity, contain rejected failures, or leave no usable
/// observations.
pub fn aggregate_bernoulli<O, E>(
    records: &[TrialRecord<O, E>],
    classify: impl Fn(&O) -> bool,
    failure_policy: FailurePolicy<bool>,
) -> Result<CandidateSummary<BernoulliSummary>, AggregateError> {
    let candidate = validate_candidate_records(records)?;
    let requested = u32::try_from(records.len()).map_err(|_| AggregateError::TooManyRecords)?;
    let mut reducer = BernoulliReducer::default();
    let mut completed = 0_u32;
    let mut failed = 0_u32;
    for record in records {
        if let Ok(outcome) = &record.result {
            completed += 1;
            reducer.observe(classify(outcome));
        } else {
            failed += 1;
            if let FailurePolicy::ReplaceWith(value) = failure_policy {
                reducer.observe(value);
            }
        }
    }
    if failed > 0 && failure_policy == FailurePolicy::RejectCandidate {
        return Err(AggregateError::EvaluationFailed { failures: failed });
    }
    let statistics = reducer
        .finish()
        .map_err(|_| AggregateError::NoUsableObservations)?;
    Ok(CandidateSummary {
        candidate,
        requested,
        completed,
        failed,
        statistics,
    })
}

/// Aggregates typed finite-scalar records with explicit error policies.
///
/// # Errors
///
/// Returns [`AggregateError`] when the records are empty, mix candidates,
/// exceed public count capacity, contain observations rejected by either
/// policy, leave no usable observations, or overflow the scalar recurrence.
/// Arithmetic overflow is an error under every non-finite policy; rejected
/// evaluator failures and non-finite inputs retain precedence over it.
pub fn aggregate_scalar<O, E>(
    records: &[TrialRecord<O, E>],
    score: impl Fn(&O) -> f64,
    failure_policy: FailurePolicy<FiniteValue>,
    non_finite_policy: NonFinitePolicy,
) -> Result<CandidateSummary<ScalarSummary>, AggregateError> {
    let candidate = validate_candidate_records(records)?;
    let requested = u32::try_from(records.len()).map_err(|_| AggregateError::TooManyRecords)?;
    let mut reducer = ScalarReducer::default();
    let mut completed = 0_u32;
    let mut failed = 0_u32;
    let mut non_finite = 0_u32;
    let mut reduction = Ok(());
    for record in records {
        let value = record.result.as_ref().map_or_else(
            |_| {
                failed += 1;
                match failure_policy {
                    FailurePolicy::RejectCandidate | FailurePolicy::Ignore => None,
                    FailurePolicy::ReplaceWith(value) => Some(value),
                }
            },
            |outcome| {
                completed += 1;
                FiniteValue::new(score(outcome)).map_or_else(
                    |_| {
                        non_finite += 1;
                        match non_finite_policy {
                            NonFinitePolicy::RejectCandidate | NonFinitePolicy::Ignore => None,
                            NonFinitePolicy::ReplaceWith(value) => Some(value),
                        }
                    },
                    Some,
                )
            },
        );
        if let Some(value) = value {
            reduction = reduction.and_then(|()| reducer.observe_finite(value.get()));
        }
    }
    if failed > 0 && matches!(failure_policy, FailurePolicy::RejectCandidate) {
        return Err(AggregateError::EvaluationFailed { failures: failed });
    }
    if non_finite > 0 && non_finite_policy == NonFinitePolicy::RejectCandidate {
        return Err(AggregateError::NonFinite {
            observations: non_finite,
        });
    }
    let statistics = reduction.and_then(|()| reducer.finish()).map_err(|error| {
        if error == ReduceError::Empty {
            AggregateError::NoUsableObservations
        } else {
            // Inputs were validated above; only arithmetic can reject an update.
            AggregateError::ArithmeticOverflow
        }
    })?;
    Ok(CandidateSummary {
        candidate,
        requested,
        completed,
        failed,
        statistics,
    })
}

/// Validates that a non-empty record slice belongs to one candidate.
pub(super) fn validate_candidate_records<O, E>(
    records: &[TrialRecord<O, E>],
) -> Result<CandidateId, AggregateError> {
    let Some(first) = records.first() else {
        return Err(AggregateError::Empty);
    };
    let candidate = first.key.candidate();
    if records
        .iter()
        .any(|record| record.key.candidate() != candidate)
    {
        return Err(AggregateError::MixedCandidates);
    }
    Ok(candidate)
}

/// Typed comparison policy used by deterministic candidate selection.
pub trait SelectionPolicy<A> {
    /// Returns `Greater` when `left` is preferred over `right`.
    fn compare(&self, left: &A, right: &A) -> Ordering;
}

/// Selects the best aggregate, breaking exact policy ties by lower candidate ID.
///
/// Candidate IDs are expected to be unique. If equally preferred aggregates
/// share an ID, the earliest in `candidates` wins. Returns `None` only when
/// `candidates` is empty.
#[must_use]
pub fn select_best<'a, A>(
    candidates: &'a [(CandidateId, A)],
    policy: &impl SelectionPolicy<A>,
) -> Option<(CandidateId, &'a A)> {
    candidates.iter().fold(None, |best, (id, aggregate)| {
        let Some((best_id, best_aggregate)) = best else {
            return Some((*id, aggregate));
        };
        match policy.compare(aggregate, best_aggregate) {
            Ordering::Greater => Some((*id, aggregate)),
            Ordering::Equal if *id < best_id => Some((*id, aggregate)),
            Ordering::Equal | Ordering::Less => Some((best_id, best_aggregate)),
        }
    })
}

/// Maximizes a validated finite scalar.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaximizeFinite;

impl SelectionPolicy<FiniteValue> for MaximizeFinite {
    fn compare(&self, left: &FiniteValue, right: &FiniteValue) -> Ordering {
        left.cmp(right)
    }
}

/// Maximizes the sample mean of a [`ScalarSummary`].
///
/// Compares [`ScalarSummary::mean`] directly without accounting for sample
/// size or variance; exact ties break by lower [`CandidateId`] in
/// [`select_best`] and [`SeededRandomSearch`](super::search::SeededRandomSearch).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaximizeScalarMean;

impl SelectionPolicy<ScalarSummary> for MaximizeScalarMean {
    fn compare(&self, left: &ScalarSummary, right: &ScalarSummary) -> Ordering {
        compare_nan_lowest(left.mean, right.mean)
    }
}

/// Maximizes raw Bernoulli success [`rate`](BernoulliSummary::rate), ignoring
/// sample size (so 1/1 beats 99/100).
///
/// Use [`MaximizeWilsonLowerBound`] to penalize small samples. Exact ties break
/// by lower [`CandidateId`] in [`select_best`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaximizeBernoulliRate;

impl SelectionPolicy<BernoulliSummary> for MaximizeBernoulliRate {
    fn compare(&self, left: &BernoulliSummary, right: &BernoulliSummary) -> Ordering {
        compare_nan_lowest(left.rate, right.rate)
    }
}

/// Maximizes the lower Wilson confidence bound ([`BernoulliSummary::wilson_lower`]).
///
/// Penalizes small sample sizes compared to [`MaximizeBernoulliRate`]. Exact
/// ties break by lower [`CandidateId`] in [`select_best`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MaximizeWilsonLowerBound;

impl SelectionPolicy<BernoulliSummary> for MaximizeWilsonLowerBound {
    fn compare(&self, left: &BernoulliSummary, right: &BernoulliSummary) -> Ordering {
        compare_nan_lowest(left.wilson_lower, right.wilson_lower)
    }
}

/// Orders numbers normally and ranks NaN below all of them, so selection never
/// depends on input order even if a NaN reaches a comparison.
pub(super) fn compare_nan_lowest(left: f64, right: f64) -> Ordering {
    left.partial_cmp(&right)
        .unwrap_or_else(|| right.is_nan().cmp(&left.is_nan()))
}

/// A constraint-aware aggregate for feasible-first ranking.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Feasible<A, V> {
    /// A feasible aggregate eligible for objective comparison.
    Feasible(A),
    /// An infeasible aggregate carrying a typed violation.
    Infeasible(V),
}

/// Applies objective and violation policies with unconditional feasible-first precedence.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FeasibleFirst<P, Q> {
    /// Policy used between feasible objective aggregates.
    pub objective: P,
    /// Policy used between infeasible violation aggregates.
    pub violation: Q,
}

impl<A, V, P, Q> SelectionPolicy<Feasible<A, V>> for FeasibleFirst<P, Q>
where
    P: SelectionPolicy<A>,
    Q: SelectionPolicy<V>,
{
    fn compare(&self, left: &Feasible<A, V>, right: &Feasible<A, V>) -> Ordering {
        match (left, right) {
            (Feasible::Feasible(left), Feasible::Feasible(right)) => {
                self.objective.compare(left, right)
            }
            (Feasible::Feasible(_), Feasible::Infeasible(_)) => Ordering::Greater,
            (Feasible::Infeasible(_), Feasible::Feasible(_)) => Ordering::Less,
            (Feasible::Infeasible(left), Feasible::Infeasible(right)) => {
                self.violation.compare(left, right)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::missing_docs_in_private_items)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    fn seed_hex(seed: DerivedSeed) -> String {
        let mut hex = String::with_capacity(64);
        for byte in seed.bytes() {
            write!(&mut hex, "{byte:02x}").expect("writing to a String should be infallible");
        }
        hex
    }

    fn assert_f64_bits_eq(actual: f64, expected: f64) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    fn assert_f64_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-15,
            "expected {expected:.17}, got {actual:.17}"
        );
    }

    fn context(master: MasterSeed, candidate: u64, replication: u32, group: u64) -> TrialContext {
        TrialContext::new(
            master,
            TrialId::new(CandidateId::new(candidate), ReplicationId::new(replication)),
            group,
        )
    }

    /// A record of candidate 1 under master seed 9 and common group 0.
    fn record(replication: u32, result: Result<f64, &str>) -> TrialRecord<f64, &str> {
        TrialRecord {
            key: TrialId::new(CandidateId::new(1), ReplicationId::new(replication)),
            replay: context(MasterSeed::from_u64(9), 1, replication, 0).replay_key(),
            result,
        }
    }

    #[test]
    fn v1_seed_vectors_are_frozen() {
        let master = MasterSeed::from_u64(0x0123_4567_89ab_cdef);
        let deriver = SeedDeriver::new(master);
        let trial = context(master, 17, 23, 99);
        let vectors = [
            seed_hex(deriver.proposal_seed(5)),
            seed_hex(deriver.acceptance_seed(7, 11)),
            seed_hex(trial.independent_seed(TrialStream::ExecutionNoise, "aim")),
            seed_hex(trial.common_seed(TrialStream::ExecutionNoise, "aim")),
            seed_hex(trial.independent_seed(TrialStream::LayoutNoise, "object-a-x")),
            seed_hex(trial.independent_seed(TrialStream::ValidationHoldout, "aim")),
            seed_hex(trial.independent_seed(TrialStream::ExecutionNoise, &"x".repeat(156))),
            seed_hex(trial.independent_seed(TrialStream::ExecutionNoise, &"x".repeat(157))),
            seed_hex(trial.common_seed(TrialStream::ExecutionNoise, &"x".repeat(2_000))),
            seed_hex(deriver.lhs_dimension_seed(32, 7)),
            seed_hex(deriver.sobol_shift_seed(7)),
        ];
        assert_eq!(
            [
                "5120e76b71a9dce5818abc500e97e2fea8255c653dbda13e9faccbe8792eb46b",
                "33c2bbd693b06c7c2b00dabc21df8deadc54beee50cb0c83c76ee74485953342",
                "924f56bac4caec9a641643734daf9415de7c0b92e25559bc4b1db0d1c4471521",
                "df7f9525e41471699734d85ae21acd50305b3ec8814ce422fb9b669e6594b6af",
                "6302bbefbd0a99a1cd8a268a43d4d09b14a6254c8ec0b71655a06ac681b82c07",
                "e7afea42c51a0e8bda0ff50b9f769e447ddce59374ab45735005836640fde0f8",
                "9f86dca27e8e7da29be8e270723a5279d8269fe049bca29fdcd0d8356b6c9c2c",
                "5f2ac546d7959e4a6d24ccbb9e756952f9930448b6a2b94abbc143e724325e29",
                "826b2c1861f8c3dcf4ec5b8872b16a5266488494eda35db39c32ee66ef23cfd1",
                "522d586a493a17e9ba724e2ddc29ba92bc6f131505399574108f5f34c9941048",
                "8ac843ea3e88679fe28ce3dec8f90ed3a07f4ac14271c7d2c7450397d243beac",
            ],
            vectors
        );
    }

    /// Hashes every entry point of a stream: whole and straddling `u64`s past
    /// the generator's block buffer, `u32`s, odd-length fills, and a float.
    fn stream_digest(mut rng: TrialRng) -> String {
        let mut hasher = blake3::Hasher::new();
        for _ in 0..41 {
            hasher.update(&rng.next_u64().to_le_bytes());
        }
        for _ in 0..3 {
            hasher.update(&rand::Rng::next_u32(&mut rng).to_le_bytes());
        }
        let mut bytes = [0_u8; 13];
        rng.fill_bytes(&mut bytes);
        hasher.update(&bytes);
        hasher.update(&rng.uniform_f64().to_bits().to_le_bytes());
        hasher.finalize().to_hex().to_string()
    }

    /// Interleaves odd counts of `u32`s, fills of 1-16 bytes, and `u64`s at
    /// odd word offsets across several block refills: word alignment at the
    /// buffer boundary is where two block generators could disagree.
    fn mixed_digest(mut rng: TrialRng) -> String {
        let mut hasher = blake3::Hasher::new();
        for round in 0..8 {
            for _ in 0..3 {
                hasher.update(&rand::Rng::next_u32(&mut rng).to_le_bytes());
            }
            hasher.update(&rng.next_u64().to_le_bytes());
            for length in [1, 7, 9] {
                let mut bytes = vec![0_u8; length + round];
                rng.fill_bytes(&mut bytes);
                hasher.update(&bytes);
                hasher.update(&rng.next_u64().to_le_bytes());
            }
            hasher.update(&rng.uniform_f64().to_bits().to_le_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }

    // Seeds alone do not pin replay: the `ChaCha12` output behind them must
    // not change when the generator implementation does.
    #[test]
    fn v1_stream_outputs_are_frozen() {
        let master = MasterSeed::from_u64(0x0123_4567_89ab_cdef);
        let deriver = SeedDeriver::new(master);
        let streams = deriver.agent_streams("agent");
        let first = [
            deriver.proposal_seed(5).rng().next_u64(),
            streams.rng(0, 0).next_u64(),
            streams.rng(17, 3).next_u64(),
            streams.rng(u64::MAX, u64::from(u32::MAX)).next_u64(),
        ];
        let digests = [
            stream_digest(deriver.proposal_seed(5).rng()),
            stream_digest(streams.rng(0, 0)),
            stream_digest(streams.rng(17, 3)),
            stream_digest(streams.rng(u64::MAX, u64::from(u32::MAX))),
        ];
        assert_eq!(
            [
                825_089_094_596_574_447,
                11_441_856_848_407_897_277,
                7_581_260_819_581_799_403,
                16_516_139_230_713_878_455,
            ],
            first
        );
        assert_eq!(
            [
                "14dd71aa5fb1fc24832c1d3753d880d42ec3c6bb35f4a71a291543adb9004844",
                "4f83bd1e818b9ed5fbfea983f399116af16b634629950fe4527e5f811e5da99e",
                "beec60895f6f18a73d408bd778ccf6546eb980173e33766f6957f3d9e6215e46",
                "578ad4043a18d76b6723c1dc71bffde470f85ac6e82ca7f69256366f2028643c",
            ],
            digests.each_ref().map(String::as_str)
        );
        let mixed = [
            mixed_digest(deriver.proposal_seed(5).rng()),
            mixed_digest(streams.rng(0, 0)),
            mixed_digest(streams.rng(1 << 33, 5)),
        ];
        assert_eq!(
            [
                "e4f3de0e273b4cc10205c77d4f0db8c7e15f61436346ef18fffda4659ffc0f0e",
                "4a4cd371a5044e2ae2d5512a3e1c39f8db404d82b17f16dbf8b85bd482626ad1",
                "2be74cae07ba3a50c1cbb2e8bd4969b2fe13f79e8bb789ef3e21badcc0d5dfcc",
            ],
            mixed.each_ref().map(String::as_str)
        );
    }

    // `TrialRng` computes a stream's first block itself; every mix of draws
    // must still read the words `ChaCha12Rng` would, across the first block's
    // edge and the later four-block buffers.
    #[test]
    fn trial_streams_match_chacha12_for_every_draw_mix() {
        let mut script = ChaCha12Rng::seed_from_u64(7);
        for case in 0..300_usize {
            let mut key = [0_u8; 32];
            rand::Rng::fill_bytes(&mut script, &mut key);
            let tick = [0, 1, u64::MAX, rand::Rng::next_u64(&mut script)][case % 4];
            let call = [0, 1, 2, u64::from(u32::MAX)][(case >> 2) % 4];
            let (mut ours, mut theirs) = if case % 5 == 0 {
                (DerivedSeed(key).rng(), ChaCha12Rng::from_seed(key))
            } else {
                let mut theirs = ChaCha12Rng::from_seed(key);
                theirs.set_stream(tick);
                theirs.set_word_pos(u128::from(call) << AGENT_CALL_WINDOW_BITS);
                (AgentStreams(key).rng(tick, call), theirs)
            };
            for _ in 0..48 {
                let op = rand::Rng::next_u32(&mut script);
                match op % 3 {
                    0 => assert_eq!(
                        rand::Rng::next_u32(&mut theirs),
                        rand::Rng::next_u32(&mut ours)
                    ),
                    1 => assert_eq!(rand::Rng::next_u64(&mut theirs), ours.next_u64()),
                    _ => {
                        let length = (op >> 8) as usize % 38;
                        let mut expected = vec![0_u8; length];
                        let mut actual = vec![0_u8; length];
                        rand::Rng::fill_bytes(&mut theirs, &mut expected);
                        ours.fill_bytes(&mut actual);
                        assert_eq!(expected, actual, "case {case}, fill of {length}");
                    }
                }
            }
        }
    }

    #[test]
    fn common_random_streams_exclude_candidate_identity() {
        let master = MasterSeed::from_u64(42);
        let left = context(master, 1, 7, 55);
        let right = context(master, 999, 7, 55);
        assert_eq!(
            left.common_seed(TrialStream::ExecutionNoise, "heading"),
            right.common_seed(TrialStream::ExecutionNoise, "heading")
        );
        assert_ne!(
            left.independent_seed(TrialStream::ExecutionNoise, "heading"),
            right.independent_seed(TrialStream::ExecutionNoise, "heading")
        );
        assert_ne!(
            left.common_seed(TrialStream::ExecutionNoise, "heading"),
            left.common_seed(TrialStream::ExecutionNoise, "speed")
        );
        assert_ne!(
            left.common_seed(TrialStream::LayoutNoise, "heading"),
            left.common_seed(TrialStream::ExecutionNoise, "heading")
        );
    }

    #[test]
    fn online_reducers_match_small_fixtures() {
        let bernoulli = BernoulliReducer::from_results([true, true, true, false])
            .expect("non-empty Bernoulli fixture should reduce");
        assert_eq!(4, bernoulli.attempts);
        assert_eq!(3, bernoulli.successes);
        assert_f64_bits_eq(bernoulli.rate, 0.75);
        assert!((bernoulli.wilson_lower - 0.300_641_842_582_401_8).abs() < 1e-15);
        assert!((bernoulli.wilson_upper - 0.954_412_739_190_299_5).abs() < 1e-15);

        let scalar = ScalarReducer::from_results([1.0, 2.0, 3.0, 4.0])
            .expect("finite scalar fixture should reduce");
        assert_eq!(4, scalar.count);
        assert_f64_bits_eq(scalar.mean, 2.5);
        assert_f64_close(
            scalar
                .sample_variance
                .expect("multiple observations should have sample variance"),
            5.0 / 3.0,
        );
        assert_f64_close(
            scalar
                .standard_error
                .expect("multiple observations should have a standard error"),
            (5.0_f64 / 12.0).sqrt(),
        );
        assert_f64_bits_eq(scalar.min, 1.0);
        assert_f64_bits_eq(scalar.max, 4.0);
        let one = ScalarReducer::from_results([5.0]).expect("single finite scalar should reduce");
        assert_eq!(None, one.sample_variance);
        assert_eq!(None, one.standard_error);
        assert_eq!(Err(ReduceError::Empty), ScalarReducer::from_results([]));
    }

    #[test]
    fn wilson_interval_preserves_small_positive_lower_bounds() {
        for (z, expected_lower) in [
            (1.0e8, 2.249_999_999_999_999e-16),
            (1.0e9, 2.25e-18),
            (1.0e154, 2.25e-308),
            (1.5e154, 1.0e-308),
        ] {
            let mut reducer = BernoulliReducer::new(z).expect("positive finite z");
            for observation in [true, true, true, false] {
                reducer.observe(observation);
            }
            let summary = reducer.finish().expect("four observations");
            assert!((summary.wilson_lower / expected_lower - 1.0).abs() <= 16.0 * f64::EPSILON);
            assert_f64_close(summary.wilson_upper, 1.0);
        }
    }

    #[test]
    fn wilson_interval_preserves_a_subnormal_upper_bound() {
        let mut reducer = BernoulliReducer::new(2.3e-162).expect("positive finite z");
        reducer.observe(false);
        let summary = reducer.finish().expect("one observation");
        assert_f64_bits_eq(summary.wilson_lower, 0.0);
        assert_f64_bits_eq(summary.wilson_upper, f64::from_bits(1));
    }

    #[test]
    fn wilson_interval_includes_certain_success() {
        let mut reducer = BernoulliReducer::new(1.0e4).expect("positive finite z");
        reducer.observe(true);
        reducer.observe(true);
        let summary = reducer.finish().expect("two observations");
        let expected_lower = 2.0 / (2.0 + 1.0e8);
        assert!((summary.wilson_lower / expected_lower - 1.0).abs() <= 16.0 * f64::EPSILON);
        assert_f64_bits_eq(summary.wilson_upper, 1.0);
    }

    #[test]
    fn scalar_reducer_rejects_unrepresentable_statistics() {
        assert_eq!(
            Err(ReduceError::ArithmeticOverflow),
            ScalarReducer::from_results([f64::MAX, -f64::MAX])
        );
        // The mean and deltas fit, but the squared deviation does not.
        assert_eq!(
            Err(ReduceError::ArithmeticOverflow),
            ScalarReducer::from_results([0.0, f64::MAX])
        );
    }

    #[test]
    fn scalar_reducer_failed_update_preserves_accepted_observations() {
        let mut reducer = ScalarReducer::default();
        reducer.observe(1.0).expect("finite observation should fit");
        reducer.observe(3.0).expect("finite observation should fit");
        let before = reducer
            .finish()
            .expect("accepted observations should reduce");
        assert_eq!(
            Err(ReduceError::ArithmeticOverflow),
            reducer.observe(f64::MAX)
        );
        assert_eq!(reducer.finish(), Ok(before));
        reducer.observe(5.0).expect("reducer should remain usable");
        assert_eq!(
            reducer.finish(),
            ScalarReducer::from_results([1.0, 3.0, 5.0])
        );
    }

    #[test]
    fn scalar_aggregation_reports_overflow_independently_of_non_finite_policy() {
        let records = [f64::MAX, -f64::MAX].map(|value| record(0, Ok(value)));
        for policy in [NonFinitePolicy::Ignore, NonFinitePolicy::RejectCandidate] {
            assert_eq!(
                Err(AggregateError::ArithmeticOverflow),
                aggregate_scalar(&records, |value| *value, FailurePolicy::Ignore, policy)
            );
        }
    }

    #[test]
    fn scalar_aggregation_rejection_precedes_arithmetic_overflow() {
        let records = [Ok(f64::MAX), Ok(-f64::MAX), Ok(f64::NAN), Err("physics")]
            .map(|result| record(0, result));
        assert_eq!(
            Err(AggregateError::EvaluationFailed { failures: 1 }),
            aggregate_scalar(
                &records,
                |value| *value,
                FailurePolicy::RejectCandidate,
                NonFinitePolicy::RejectCandidate,
            )
        );
        assert_eq!(
            Err(AggregateError::NonFinite { observations: 1 }),
            aggregate_scalar(
                &records,
                |value| *value,
                FailurePolicy::Ignore,
                NonFinitePolicy::RejectCandidate,
            )
        );
        assert_eq!(
            Err(AggregateError::ArithmeticOverflow),
            aggregate_scalar(
                &records,
                |value| *value,
                FailurePolicy::Ignore,
                NonFinitePolicy::Ignore,
            )
        );
    }

    #[test]
    fn scalar_failure_and_non_finite_policies_are_explicit() {
        let records = vec![
            record(0, Ok(1.0)),
            record(1, Ok(f64::NAN)),
            record(2, Err("physics")),
        ];
        assert_eq!(
            Err(AggregateError::EvaluationFailed { failures: 1 }),
            aggregate_scalar(
                &records,
                |value| *value,
                FailurePolicy::RejectCandidate,
                NonFinitePolicy::RejectCandidate,
            )
        );
        let penalty = FiniteValue::new(-3.0).expect("fixture penalty should be finite");
        let summary = aggregate_scalar(
            &records,
            |value| *value,
            FailurePolicy::ReplaceWith(penalty),
            NonFinitePolicy::Ignore,
        )
        .expect("replacement policy should produce a scalar summary");
        assert_eq!(3, summary.requested);
        assert_eq!(2, summary.completed);
        assert_eq!(1, summary.failed);
        assert_eq!(2, summary.statistics.count);
        assert_f64_bits_eq(summary.statistics.mean, -1.0);

        assert_eq!(
            Err(AggregateError::NonFinite { observations: 1 }),
            aggregate_scalar(
                &records[..2],
                |value| *value,
                FailurePolicy::Ignore,
                NonFinitePolicy::RejectCandidate,
            )
        );
    }

    #[test]
    fn exact_selection_ties_use_lower_candidate_identity() {
        let score = FiniteValue::new(2.0).expect("fixture score should be finite");
        let candidates = [
            (CandidateId::new(10), score),
            (CandidateId::new(2), score),
            (
                CandidateId::new(8),
                FiniteValue::new(1.0).expect("fixture score should be finite"),
            ),
        ];
        let selected =
            select_best(&candidates, &MaximizeFinite).expect("candidates should have a winner");
        assert_eq!(CandidateId::new(2), selected.0);
        assert_f64_bits_eq(selected.1.get(), score.get());
    }

    #[test]
    fn fixed_schedule_and_default_retention_are_bounded() {
        assert!(
            FixedReplications::new(0, 7)
                .trials(CandidateId::new(4), 12_i32)
                .next()
                .is_none()
        );

        let records = run_serial(
            MasterSeed::from_u64(2),
            FixedReplications::new(3, 7).trials(CandidateId::new(4), 12_i32),
            |_, context| {
                if context.key().replication() == ReplicationId::new(1) {
                    Err("failed")
                } else {
                    Ok(12)
                }
            },
        )
        .expect("valid fixed schedule should run serially");
        assert_eq!(
            0,
            retain_records(records.clone(), RetentionPolicy::default()).len()
        );
        let failures = retain_records(records, RetentionPolicy::FailuresOnly);
        assert_eq!(1, failures.len());
        assert_eq!(
            TrialId::new(CandidateId::new(4), ReplicationId::new(1)),
            failures[0].key
        );
        assert_eq!(Err("failed"), failures[0].result);
    }

    #[test]
    fn experiment_error_types_implement_display_and_error() {
        use std::error::Error as _;

        let non_finite = NonFiniteValue { value: f64::NAN };
        assert!(non_finite.to_string().contains("NaN"));
        let reduce: ReduceError = non_finite.into();
        assert!(reduce.source().is_some());
        assert_ne!("", reduce.to_string());
        assert_ne!("", ReduceError::Empty.to_string());
        assert_ne!("", ReduceError::ArithmeticOverflow.to_string());
        assert_ne!("", ReduceError::InvalidWilsonZ(-1.0).to_string());

        for error in [
            AggregateError::Empty,
            AggregateError::MixedCandidates,
            AggregateError::TooManyRecords,
            AggregateError::EvaluationFailed { failures: 2 },
            AggregateError::NonFinite { observations: 1 },
            AggregateError::NoUsableObservations,
            AggregateError::ArithmeticOverflow,
        ] {
            let boxed: Box<dyn std::error::Error> = Box::new(error);
            assert_ne!("", boxed.to_string());
        }
    }

    #[test]
    fn wrapping_errors_expose_source_without_repeating_it() {
        use std::error::Error as _;

        let reserve = Vec::<u8>::new()
            .try_reserve(usize::MAX)
            .expect_err("reserving usize::MAX bytes overflows capacity");
        let source_text = reserve.to_string();

        let allocation = RunError::Allocation(reserve);
        assert!(!allocation.to_string().contains(&source_text));
        assert_eq!(
            Some(source_text),
            allocation.source().map(ToString::to_string)
        );

        let non_finite = NonFiniteValue { value: f64::NAN };
        let reduce = ReduceError::NonFinite(non_finite);
        assert!(!reduce.to_string().contains(&non_finite.to_string()));
        assert_eq!(
            Some(non_finite.to_string()),
            reduce.source().map(ToString::to_string)
        );

        #[cfg(feature = "parallel")]
        {
            let batch = ParallelRunError::<fmt::Error>::Batch(allocation);
            let initialization = ParallelRunError::WorkerInitialization {
                worker: 3,
                source: fmt::Error,
            };
            for error in [batch, initialization] {
                let source = error.source().expect("wrapper exposes its source");
                assert!(!error.to_string().contains(&source.to_string()));
            }
        }
    }

    #[test]
    fn trial_rng_clone_preserves_position_and_debug_redacts_key() {
        let seed = SeedDeriver::new(MasterSeed::from_u64(42)).proposal_seed(7);
        let rng = seed.rng();
        assert_eq!("TrialRng(..)", format!("{rng:?}"));

        // Clone before first draw (Start), mid-block at odd word (Single), and
        // after leaving the single-block path (Rest).
        for advance_words in [0_usize, 1, 7, 16, 33, 70] {
            let mut original = seed.rng();
            for _ in 0..advance_words {
                let _ = rand::Rng::next_u32(&mut original);
            }
            let mut cloned = original.clone();
            assert_eq!("TrialRng(..)", format!("{cloned:?}"));
            for _ in 0..40 {
                assert_eq!(original.next_u64(), cloned.next_u64());
            }
        }
    }

    #[test]
    fn finite_value_implements_ord_and_conversions() {
        let neg_zero = FiniteValue::try_from(-0.0).expect("-0.0 is finite");
        let pos_zero = FiniteValue::try_from(0.0).expect("0.0 is finite");
        let one = FiniteValue::try_from(1.0).expect("1.0 is finite");
        assert_eq!(Ordering::Equal, neg_zero.cmp(&pos_zero));
        assert_eq!(Ordering::Less, pos_zero.cmp(&one));
        assert_eq!(1.0_f64.to_bits(), f64::from(one).to_bits());
        assert!(FiniteValue::try_from(f64::NAN).is_err());
    }

    #[test]
    fn direct_blake3_derivation_matches_reference_across_boundaries_and_seed_switches() {
        let reference = |master: MasterSeed, namespace: &[u8], fields: &[&[u8]]| -> DerivedSeed {
            let mut hasher = blake3::Hasher::new_keyed(&master.bytes());
            hasher.update(ROOT_NAMESPACE);
            hasher.update(&(namespace.len() as u64).to_le_bytes());
            hasher.update(namespace);
            for field in fields {
                hasher.update(field);
            }
            DerivedSeed(*hasher.finalize().as_bytes())
        };

        let streams = [
            (TrialStream::TrialNoise, TRIAL_NOISE_NAMESPACE),
            (TrialStream::LayoutNoise, LAYOUT_NOISE_NAMESPACE),
            (TrialStream::ExecutionNoise, EXECUTION_NOISE_NAMESPACE),
            (TrialStream::ValidationHoldout, HOLDOUT_NAMESPACE),
        ];

        for master_val in [0_u64, 1, 0x0123_4567_89ab_cdef, u64::MAX] {
            let master = MasterSeed::from_u64(master_val);
            let deriver = SeedDeriver::new(master);
            assert_eq!(
                deriver.proposal_seed(42),
                reference(master, PROPOSAL_NAMESPACE, &[&42_u64.to_le_bytes()])
            );
            assert_eq!(
                deriver.proposal_dimension_seed(42, 7),
                reference(
                    master,
                    PROPOSAL_NAMESPACE,
                    &[&42_u64.to_le_bytes(), &7_u64.to_le_bytes()]
                )
            );
            assert_eq!(
                deriver.acceptance_seed(3, 9),
                reference(
                    master,
                    ACCEPTANCE_NAMESPACE,
                    &[&3_u64.to_le_bytes(), &9_u64.to_le_bytes()]
                )
            );
            assert_eq!(
                deriver.lhs_dimension_seed(32, 7),
                reference(
                    master,
                    DOE_LHS_NAMESPACE,
                    &[&32_u64.to_le_bytes(), &7_u64.to_le_bytes()]
                )
            );
            assert_eq!(
                deriver.sobol_shift_seed(7),
                reference(master, DOE_SOBOL_SHIFT_NAMESPACE, &[&7_u64.to_le_bytes()])
            );
            let ctx = context(master, 17, 23, 99);
            for (stream, stream_ns) in streams {
                for tag_len in [0_usize, 1, 5, 24, 25, 26, 36, 37, 38, 63, 64, 65, 160] {
                    let tag = "a".repeat(tag_len);
                    let tag_len_bytes = (tag_len as u64).to_le_bytes();
                    assert_eq!(
                        ctx.independent_seed(stream, &tag),
                        reference(
                            master,
                            INDEPENDENT_NAMESPACE,
                            &[
                                stream_ns,
                                &17_u64.to_le_bytes(),
                                &23_u32.to_le_bytes(),
                                &tag_len_bytes,
                                tag.as_bytes(),
                            ]
                        )
                    );
                    assert_eq!(
                        ctx.common_seed(stream, &tag),
                        reference(
                            master,
                            COMMON_NAMESPACE,
                            &[
                                stream_ns,
                                &99_u64.to_le_bytes(),
                                &23_u32.to_le_bytes(),
                                &tag_len_bytes,
                                tag.as_bytes(),
                            ]
                        )
                    );
                }
            }
        }
    }
}
