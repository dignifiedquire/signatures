//! The rejection loop of Algorithm 30 with AVX2 intrinsics.
//!
//! The comparison of eight candidates with `q` selects a table entry, and the entry moves the
//! accepted candidates to the front. The technique is the one of mldsa-native's `rej_uniform`,
//! from the AVX2 implementation of CRYSTALS-Dilithium.

#![allow(
    clippy::as_conversions,
    reason = "conversions of table indices below 256"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "conversions of table indices below 256"
)]

use crate::algebra::{BaseField, Elem};
use core::arch::x86_64::{
    _mm_cvtsi64_si128, _mm_loadu_si128, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
    _mm256_cvtepu8_epi32, _mm256_movemask_ps, _mm256_permutevar8x32_epi32, _mm256_set_m128i,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
};
use module_lattice::Field;

/// The bytes read per step, for eight candidates.
const STEP: usize = 24;

/// The largest count a step can start from, since it stores eight slots.
const LAST_START: usize = 256 - 8;

// The stores write `u32` lanes over the coefficients.
const _: () = assert!(size_of::<Elem>() == 4 && align_of::<Elem>() == 4);

/// The lane indices moving the lanes in the set bits of the index to the front, in order, one
/// per byte from the lowest.
const FRONT: [u64; 256] = {
    let mut out = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut slot = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                out[mask] |= lane << (8 * slot);
                slot += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    out
};

/// Appends the coefficients the leading groups of 24 bytes encode to `coeffs[n..]`, and returns
/// the new count and the bytes not read.
///
/// Stops when fewer than eight slots are free. May overwrite the slots from the returned count
/// on.
#[allow(unsafe_code, reason = "loads and stores through pointers")]
#[target_feature(enable = "avx2,popcnt")]
pub(super) fn rej_ntt_coeffs<'a>(
    coeffs: &mut [Elem; 256],
    mut n: usize,
    bytes: &'a [u8],
) -> (usize, &'a [u8]) {
    let q = _mm256_set1_epi32(BaseField::Q as i32);
    let low_23_bits = _mm256_set1_epi32(0x7f_ffff);
    // Each half holds 16 bytes, and the high half starts at byte 8 of the group.
    let three_bytes_per_lane = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12,
        -1, 13, 14, 15, -1,
    );

    let mut read = 0;
    for group in bytes.as_chunks::<STEP>().0 {
        if n > LAST_START {
            break;
        }
        read += STEP;

        // SAFETY: the reference is valid for 24 bytes, and the loads cover bytes 0 to 15 and 8
        // to 23.
        let (low, high) = unsafe {
            (
                _mm_loadu_si128(group.as_ptr().cast()),
                _mm_loadu_si128(group.as_ptr().add(8).cast()),
            )
        };
        let z = _mm256_shuffle_epi8(_mm256_set_m128i(high, low), three_bytes_per_lane);
        let z = _mm256_and_si256(z, low_23_bits);

        let is_accepted = _mm256_cmpgt_epi32(q, z);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(is_accepted)) as usize & 255;
        let front = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(FRONT[mask] as i64));
        let z = _mm256_permutevar8x32_epi32(z, front);
        // SAFETY: `n` is at most 248, so the eight slots from `n` on are inside `coeffs`. The
        // assertion above makes them eight `u32` values.
        unsafe { _mm256_storeu_si256(coeffs.as_mut_ptr().add(n).cast(), z) };
        n += mask.count_ones() as usize;
    }

    (n, bytes.get(read..).unwrap_or_default())
}
