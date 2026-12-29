//! `ChaCha12` keystream blocks, computed one at a time or eight at once.

// rustc's `unreachable_pub` (denied crate-wide) demands `pub(crate)` here,
// which this nursery lint then flags; the two conflict.
#![allow(clippy::redundant_pub_crate)]

/// 32-bit words in one `ChaCha` block.
pub(crate) const BLOCK_WORDS: usize = 16;
/// The words of one `ChaCha` block.
pub(crate) type Block = [u32; BLOCK_WORDS];
/// Blocks that [`chacha12_blocks`] computes at once.
pub(crate) const WIDE_BLOCKS: usize = 8;
/// Whether [`chacha12_blocks`] is much cheaper than that many single blocks.
/// On an M2 Max it takes about 2.6 times as long as one block, so it pays off
/// once three of its blocks are used.
pub(crate) const WIDE_BLOCKS_ARE_CHEAP: bool =
    cfg!(all(target_arch = "aarch64", target_feature = "neon"));
/// The `ChaCha` "expand 32-byte k" constant words.
const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
/// State words mixed by the four quarter rounds of a column round.
const COLUMNS: [[usize; 4]; 4] = [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]];
/// State words mixed by the four quarter rounds of a diagonal round.
const DIAGONALS: [[usize; 4]; 4] = [[0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]];

/// A block of a `ChaCha12` keystream.
#[derive(Clone, Copy)]
pub(crate) struct BlockPosition {
    /// The cipher key.
    pub(crate) key: [u8; 32],
    /// The 64-bit stream number.
    pub(crate) stream: u64,
    /// The 64-bit block counter.
    pub(crate) block: u64,
}

/// The distance between two blocks of one key.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    /// The next block of the same stream.
    Block,
    /// The same block of the stream this many numbers later.
    Streams(u64),
}

impl BlockPosition {
    /// Returns the position one `step` later, wrapping.
    #[inline]
    pub(crate) const fn after(self, step: Step) -> Self {
        match step {
            Step::Block => Self {
                block: self.block.wrapping_add(1),
                ..self
            },
            Step::Streams(count) => Self {
                stream: self.stream.wrapping_add(count),
                ..self
            },
        }
    }

    /// Returns the cipher's input in the layout of `chacha20`'s RNG: a 64-bit
    /// block counter in words 12-13 and a 64-bit stream in words 14-15.
    #[inline]
    fn input(self) -> Block {
        let mut input = [0_u32; BLOCK_WORDS];
        input[..4].copy_from_slice(&CHACHA_CONSTANTS);

        for (word, bytes) in input[4..12].iter_mut().zip(self.key.chunks_exact(4)) {
            // Read by index, the bytes can end up loaded and stored one by one.
            let mut whole = [0; 4];
            whole.copy_from_slice(bytes);
            *word = u32::from_le_bytes(whole);
        }

        input[12..14].copy_from_slice(&halves(self.block));
        input[14..].copy_from_slice(&halves(self.stream));
        input
    }
}

/// Splits a word into its low and high halves.
#[inline]
const fn halves(value: u64) -> [u32; 2] {
    let bytes = value.to_le_bytes();

    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    ]
}

/// Computes one `ChaCha12` block.
pub(crate) fn chacha12_block(position: BlockPosition) -> Block {
    let input = position.input();
    let mut state = input;

    for _ in 0..6 {
        for [a, b, c, d] in COLUMNS {
            quarter_round(&mut state, a, b, c, d);
        }

        for [a, b, c, d] in DIAGONALS {
            quarter_round(&mut state, a, b, c, d);
        }
    }

    for (word, start) in state.iter_mut().zip(input) {
        *word = word.wrapping_add(start);
    }

    state
}

/// One `ChaCha` quarter round over state words `a`, `b`, `c`, and `d`.
#[inline]
const fn quarter_round(state: &mut Block, a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(7);
}

/// Fills `blocks` with the blocks at `first`, one `step` after it, and so on.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
pub(crate) fn chacha12_blocks(first: BlockPosition, step: Step, blocks: &mut [Block; WIDE_BLOCKS]) {
    let mut position = first;

    for block in blocks {
        *block = chacha12_block(position);
        position = position.after(step);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use neon::{chacha12_blocks, keyed_first_blocks};

/// Eight blocks at once in NEON registers. The same loops over `[u32; 4]`
/// lanes compile to scalar code that takes 60% longer or more.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{BLOCK_WORDS, Block, BlockPosition, COLUMNS, DIAGONALS, Step, WIDE_BLOCKS, halves};
    use std::arch::aarch64::{
        uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u32, vld1q_u8, vld1q_u32, vqtbl1q_u8,
        vreinterpretq_u8_u32, vreinterpretq_u16_u32, vreinterpretq_u32_u8, vreinterpretq_u32_u16,
        vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16, vshlq_n_u32, vsriq_n_u32,
        vst1q_u32, vtrn1q_u32, vtrn1q_u64, vtrn2q_u32, vtrn2q_u64,
    };

    use super::super::core::BLAKE3_MSG_SCHEDULE;
    use super::CHACHA_CONSTANTS;

    /// Lanes in one register.
    const LANES: usize = 4;
    /// Registers per state word. Two independent groups keep the vector units
    /// busy while each waits on its own dependency chain.
    const GROUPS: usize = WIDE_BLOCKS.div_ceil(LANES);

    /// One state word of four blocks.
    #[derive(Clone, Copy)]
    struct Lanes(uint32x4_t);

    impl Lanes {
        /// Repeats `word` in every lane.
        #[inline]
        fn splat(word: u32) -> Self {
            // SAFETY: the module is compiled only for targets with NEON.
            Self(unsafe { vdupq_n_u32(word) })
        }

        /// Loads one word per lane.
        #[inline]
        fn load(words: [u32; LANES]) -> Self {
            // SAFETY: NEON as above; the pointer covers all four words.
            Self(unsafe { vld1q_u32(words.as_ptr()) })
        }

        /// Returns the word in every lane.
        #[inline]
        fn to_words(self) -> [u32; LANES] {
            let mut words = [0; LANES];
            // SAFETY: NEON as above; the pointer covers all four words.
            unsafe { vst1q_u32(words.as_mut_ptr(), self.0) };
            words
        }

        /// Adds lane by lane, wrapping.
        #[inline]
        fn add(self, other: Self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { vaddq_u32(self.0, other.0) })
        }

        /// XORs lane by lane.
        #[inline]
        fn xor(self, other: Self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { veorq_u32(self.0, other.0) })
        }

        /// Rotates every lane left by 16 bits.
        #[inline]
        fn rotate_left_16(self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(self.0))) })
        }

        /// Rotates every lane left by 12 bits.
        #[inline]
        fn rotate_left_12(self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { vsriq_n_u32::<20>(vshlq_n_u32::<12>(self.0), self.0) })
        }

        /// Rotates every lane left by 8 bits.
        #[inline]
        fn rotate_left_8(self) -> Self {
            /// For each result byte, the source byte it comes from.
            const BYTES: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];

            // SAFETY: NEON as above; the pointer covers all sixteen bytes.
            Self(unsafe {
                let bytes = vreinterpretq_u8_u32(self.0);
                vreinterpretq_u32_u8(vqtbl1q_u8(bytes, vld1q_u8(BYTES.as_ptr())))
            })
        }

        /// Rotates every lane left by 7 bits.
        #[inline]
        fn rotate_left_7(self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { vsriq_n_u32::<25>(vshlq_n_u32::<7>(self.0), self.0) })
        }

        /// Rotates every lane right by `RIGHT` bits; `LEFT` is `32 - RIGHT`.
        #[inline]
        fn rotate_right<const RIGHT: i32, const LEFT: i32>(self) -> Self {
            // SAFETY: NEON as above.
            Self(unsafe { vsriq_n_u32::<RIGHT>(vshlq_n_u32::<LEFT>(self.0), self.0) })
        }

        /// Turns four words of four blocks into four blocks' four words.
        #[inline]
        fn transpose([a, b, c, d]: [Self; LANES]) -> [Self; LANES] {
            // SAFETY: NEON as above.
            unsafe {
                let ab_even = vreinterpretq_u64_u32(vtrn1q_u32(a.0, b.0));
                let ab_odd = vreinterpretq_u64_u32(vtrn2q_u32(a.0, b.0));
                let cd_even = vreinterpretq_u64_u32(vtrn1q_u32(c.0, d.0));
                let cd_odd = vreinterpretq_u64_u32(vtrn2q_u32(c.0, d.0));

                [
                    Self(vreinterpretq_u32_u64(vtrn1q_u64(ab_even, cd_even))),
                    Self(vreinterpretq_u32_u64(vtrn1q_u64(ab_odd, cd_odd))),
                    Self(vreinterpretq_u32_u64(vtrn2q_u64(ab_even, cd_even))),
                    Self(vreinterpretq_u32_u64(vtrn2q_u64(ab_odd, cd_odd))),
                ]
            }
        }
    }

    /// Four independent quarter rounds, one step of each at a time.
    #[allow(
        clippy::inline_always,
        reason = "out of line, the state moves through memory on every call"
    )]
    #[inline(always)]
    fn quarter_rounds(state: &mut [Lanes; BLOCK_WORDS], words: [[usize; 4]; 4]) {
        for [a, b, _, d] in words {
            state[a] = state[a].add(state[b]);
            state[d] = state[d].xor(state[a]).rotate_left_16();
        }

        for [_, b, c, d] in words {
            state[c] = state[c].add(state[d]);
            state[b] = state[b].xor(state[c]).rotate_left_12();
        }

        for [a, b, _, d] in words {
            state[a] = state[a].add(state[b]);
            state[d] = state[d].xor(state[a]).rotate_left_8();
        }

        for [_, b, c, d] in words {
            state[c] = state[c].add(state[d]);
            state[b] = state[b].xor(state[c]).rotate_left_7();
        }
    }

    /// Fills `blocks` with the blocks at `first`, one `step` after it, and so
    /// on.
    #[inline(never)]
    pub(crate) fn chacha12_blocks(
        first: BlockPosition,
        step: Step,
        blocks: &mut [Block; WIDE_BLOCKS],
    ) {
        // Words 12-15 of each block; the others are the same for all.
        let mut varying = [[[0; LANES]; 4]; GROUPS];
        let mut position = first;

        for group in &mut varying {
            for lane in 0..LANES {
                let [block_low, block_high] = halves(position.block);
                let [stream_low, stream_high] = halves(position.stream);
                group[0][lane] = block_low;
                group[1][lane] = block_high;
                group[2][lane] = stream_low;
                group[3][lane] = stream_high;
                position = position.after(step);
            }
        }

        let words = first.input();
        let input: [[Lanes; BLOCK_WORDS]; GROUPS] = std::array::from_fn(|group| {
            std::array::from_fn(|word| {
                word.checked_sub(12).map_or_else(
                    || Lanes::splat(words[word]),
                    |varied| Lanes::load(varying[group][varied]),
                )
            })
        });
        let mut state = input;

        for _ in 0..6 {
            for group in &mut state {
                quarter_rounds(group, COLUMNS);
            }

            for group in &mut state {
                quarter_rounds(group, DIAGONALS);
            }
        }

        for ((blocks, state), input) in blocks.chunks_exact_mut(LANES).zip(&state).zip(&input) {
            for row in 0..4 {
                let sums = std::array::from_fn(|column| {
                    let word = 4 * row + column;
                    state[word].add(input[word])
                });

                for (block, words) in blocks.iter_mut().zip(Lanes::transpose(sums)) {
                    block[4 * row..4 * row + 4].copy_from_slice(&words.to_words());
                }
            }
        }
    }

    /// Half of four independent `BLAKE3` mixes: adds one message word to each,
    /// then rotates by `D` and `B` bits; `D_LEFT` and `B_LEFT` complement them.
    #[allow(
        clippy::inline_always,
        reason = "out of line, the state moves through memory on every call"
    )]
    #[inline(always)]
    fn half_mixes<const D: i32, const D_LEFT: i32, const B: i32, const B_LEFT: i32>(
        state: &mut [Lanes; BLOCK_WORDS],
        words: [[usize; 4]; 4],
        added: [Lanes; 4],
    ) {
        for ([a, b, _, d], added) in words.into_iter().zip(added) {
            state[a] = state[a].add(state[b]).add(added);
            state[d] = state[d].xor(state[a]).rotate_right::<D, D_LEFT>();
        }

        for [_, b, c, d] in words {
            state[c] = state[c].add(state[d]);
            state[b] = state[b].xor(state[c]).rotate_right::<B, B_LEFT>();
        }
    }

    /// Compresses eight `BLAKE3` messages from one `initial` state. Returns
    /// their hashes and the first block of the `ChaCha12` stream each one keys.
    #[inline(never)]
    pub(crate) fn keyed_first_blocks(
        initial: &Block,
        messages: &[Block; WIDE_BLOCKS],
    ) -> ([[u32; 8]; WIDE_BLOCKS], [Block; WIDE_BLOCKS]) {
        let messages: [[Lanes; BLOCK_WORDS]; GROUPS] = std::array::from_fn(|group| {
            let lanes = &messages[LANES * group..][..LANES];
            std::array::from_fn(|word| Lanes::load(std::array::from_fn(|lane| lanes[lane][word])))
        });
        let mut state = [initial.map(Lanes::splat); GROUPS];

        for order in &BLAKE3_MSG_SCHEDULE {
            for (group, message) in state.iter_mut().zip(&messages) {
                let added = |first| std::array::from_fn(|mix| message[order[first + 2 * mix]]);
                half_mixes::<16, 16, 12, 20>(group, COLUMNS, added(0));
                half_mixes::<8, 24, 7, 25>(group, COLUMNS, added(1));
                half_mixes::<16, 16, 12, 20>(group, DIAGONALS, added(8));
                half_mixes::<8, 24, 7, 25>(group, DIAGONALS, added(9));
            }
        }

        let keys: [[Lanes; 8]; GROUPS] =
            state.map(|group| std::array::from_fn(|word| group[word].xor(group[word + 8])));
        let input = keys.map(|key| {
            let mut input = [Lanes::splat(0); BLOCK_WORDS];
            input[..4].copy_from_slice(&CHACHA_CONSTANTS.map(Lanes::splat));
            input[4..12].copy_from_slice(&key);
            input
        });
        let mut state = input;

        for _ in 0..6 {
            for group in &mut state {
                quarter_rounds(group, COLUMNS);
            }

            for group in &mut state {
                quarter_rounds(group, DIAGONALS);
            }
        }

        let blocks: [[Lanes; BLOCK_WORDS]; GROUPS] = std::array::from_fn(|group| {
            std::array::from_fn(|word| state[group][word].add(input[group][word]))
        });

        (unpack(&keys), unpack(&blocks))
    }

    /// Gathers each lane's words into a block of its own.
    #[inline]
    fn unpack<const N: usize>(groups: &[[Lanes; N]; GROUPS]) -> [[u32; N]; WIDE_BLOCKS] {
        let mut blocks = [[0; N]; WIDE_BLOCKS];

        for (blocks, group) in blocks.chunks_exact_mut(LANES).zip(groups) {
            for first in (0..N).step_by(LANES) {
                let words = std::array::from_fn(|lane| group[first + lane]);

                for (block, words) in blocks.iter_mut().zip(Lanes::transpose(words)) {
                    block[first..][..LANES].copy_from_slice(&words.to_words());
                }
            }
        }

        blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_blocks_equal_the_same_blocks_computed_alone() {
        let key = std::array::from_fn(|index| u8::try_from(index * 7).unwrap_or(u8::MAX));
        let near_carry = u64::from(u32::MAX) - 2;

        for stream in [0, 17, near_carry, u64::MAX - 3] {
            for block in [0, 3 << 32, near_carry, u64::MAX - 3] {
                for step in [Step::Block, Step::Streams(1), Step::Streams(3 << 31)] {
                    let mut position = BlockPosition { key, stream, block };
                    let mut blocks = [[0; BLOCK_WORDS]; WIDE_BLOCKS];
                    chacha12_blocks(position, step, &mut blocks);

                    for wide in blocks {
                        let BlockPosition { stream, block, .. } = position;
                        assert_eq!(chacha12_block(position), wide, "{stream} {block}");
                        position = position.after(step);
                    }
                }
            }
        }
    }
}
