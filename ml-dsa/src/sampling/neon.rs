//! The rejection loop of Algorithm 30 with NEON intrinsics.
//!
//! The comparison of four candidates with `q` selects a table entry, and the entry moves the
//! accepted candidates to the front. The technique is the one of mldsa-native's `rej_uniform`.

#![allow(
    clippy::as_conversions,
    reason = "conversions of table indices below 16"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "conversions of table indices below 16"
)]

use crate::algebra::{BaseField, Elem};
use core::arch::aarch64::{
    uint8x16x3_t, vaddvq_u32, vandq_u8, vandq_u32, vcltq_u32, vdupq_n_u8, vdupq_n_u32, vget_low_u8,
    vld1q_u8, vld1q_u32, vld3q_u8, vmovl_high_u8, vmovl_u8, vqtbl1q_u8, vreinterpretq_u8_u32,
    vreinterpretq_u16_u8, vreinterpretq_u32_u8, vreinterpretq_u32_u16, vst1q_u32, vzip1q_u8,
    vzip1q_u16, vzip2q_u8, vzip2q_u16,
};
use module_lattice::Field;

/// The bytes read per step, for 16 candidates.
const STEP: usize = 48;

/// The largest count a step can start from, since it stores up to 16 slots.
const LAST_START: usize = 256 - 16;

// The stores write `u32` lanes over the coefficients.
const _: () = assert!(size_of::<Elem>() == 4 && align_of::<Elem>() == 4);

/// The bit of each lane in the index of [`FRONT`].
const LANE_BITS: [u32; 4] = [1, 2, 4, 8];

/// The byte indices moving the lanes in the set bits of the index to the front, in order.
///
/// The other bytes hold `0xff`, and the lookup returns zero for them.
const FRONT: [[u8; 16]; 16] = {
    let mut out = [[0xff; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut slot = 0;
        let mut lane = 0u8;
        while lane < 4 {
            if mask & (1 << lane) != 0 {
                let mut byte = 0u8;
                while byte < 4 {
                    out[mask][slot] = 4 * lane + byte;
                    slot += 1;
                    byte += 1;
                }
            }
            lane += 1;
        }
        mask += 1;
    }
    out
};

/// The number of set bits of each index of [`FRONT`].
const COUNTS: [u8; 16] = {
    let mut out = [0; 16];
    let mut mask = 0;
    while mask < 16 {
        out[mask] = mask.count_ones() as u8;
        mask += 1;
    }
    out
};

/// Appends the coefficients the leading groups of 48 bytes encode to `coeffs[n..]`, and returns
/// the new count and the bytes not read.
///
/// Stops when fewer than 16 slots are free. May overwrite the slots from the returned count on.
#[allow(unsafe_code, reason = "NEON is part of the target")]
pub(super) fn rej_ntt_coeffs<'a>(
    coeffs: &mut [Elem; 256],
    n: usize,
    bytes: &'a [u8],
) -> (usize, &'a [u8]) {
    // SAFETY: this module is compiled only with NEON in the target features.
    unsafe { rej_ntt_coeffs_neon(coeffs, n, bytes) }
}

#[allow(unsafe_code, reason = "loads and stores through pointers")]
#[target_feature(enable = "neon")]
fn rej_ntt_coeffs_neon<'a>(
    coeffs: &mut [Elem; 256],
    mut n: usize,
    bytes: &'a [u8],
) -> (usize, &'a [u8]) {
    let q = vdupq_n_u32(BaseField::Q);
    let low_7_bits = vdupq_n_u8(0x7f);
    // SAFETY: the reference is valid for four values.
    let lane_bits = unsafe { vld1q_u32(LANE_BITS.as_ptr()) };

    let mut read = 0;
    for group in bytes.as_chunks::<STEP>().0 {
        if n > LAST_START {
            break;
        }
        read += STEP;

        // SAFETY: the reference is valid for 48 bytes.
        let uint8x16x3_t(b0, b1, b2) = unsafe { vld3q_u8(group.as_ptr()) };
        let b2 = vandq_u8(b2, low_7_bits);
        let low = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
        let high = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
        let top_low = vmovl_u8(vget_low_u8(b2));
        let top_high = vmovl_high_u8(b2);
        let candidates = [
            vzip1q_u16(low, top_low),
            vzip2q_u16(low, top_low),
            vzip1q_u16(high, top_high),
            vzip2q_u16(high, top_high),
        ];

        for z in candidates {
            let z = vreinterpretq_u32_u16(z);
            let is_accepted = vcltq_u32(z, q);
            let mask = vaddvq_u32(vandq_u32(is_accepted, lane_bits)) as usize & 15;
            // SAFETY: the reference is valid for 16 bytes.
            let front = unsafe { vld1q_u8(FRONT[mask].as_ptr()) };
            let z = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(z), front));
            // SAFETY: `n` is at most 240 + 12 here, so the four slots from `n` on are inside
            // `coeffs`. The assertion above makes them `u32` values.
            unsafe { vst1q_u32(coeffs.as_mut_ptr().add(n).cast(), z) };
            n += usize::from(COUNTS[mask]);
        }
    }

    (n, bytes.get(read..).unwrap_or_default())
}
