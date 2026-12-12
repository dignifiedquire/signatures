//! Algorithms 41 and 42 with NEON intrinsics.
//!
//! Twiddle factors are plain residues, and a product with one takes three instructions
//! (Becker, Hwang, Kannwischer, Yang and Yang, "Neon NTT", ePrint 2021/986).

#![allow(
    clippy::as_conversions,
    reason = "conversions between the signed and unsigned forms"
)]

use crate::algebra::{BaseField, Elem, NttPolynomial};
use core::arch::aarch64::{
    int32x4_t, int64x2_t, uint32x4_t, vaddq_s32, vdup_n_s32, vdupq_n_s32, vdupq_n_s64,
    vget_low_s32, vld1q_s32, vminq_u32, vmlal_high_s32, vmlal_s32, vmlsl_high_s32, vmlsl_s32,
    vmlsq_s32, vmulq_laneq_s32, vmulq_s32, vqrdmulhq_laneq_s32, vqrdmulhq_s32,
    vreinterpretq_s32_s64, vreinterpretq_s64_s32, vreinterpretq_u32_s32, vrshrq_n_s32, vst1q_s32,
    vst1q_u32, vsubq_s32, vtrn1q_s32, vtrn1q_s64, vtrn2q_s32, vtrn2q_s64, vuzp1q_s32, vuzp2q_s32,
    vzip1q_s32, vzip2q_s32,
};
use hybrid_array::{Array, typenum::U256};
use module_lattice::{Field, montgomery::MontgomeryField};

const Q: i32 = BaseField::Q.cast_signed();

// A coefficient is its `u32` and nothing else, so vectors load from and store to polynomials.
const _: () =
    assert!(size_of::<Elem>() == size_of::<u32>() && align_of::<Elem>() == align_of::<u32>());

/// `base^exponent mod q`.
#[allow(clippy::integer_division_remainder_used, reason = "constant")]
const fn power(base: u64, exponent: u8) -> u64 {
    let mut out = 1;
    let mut i = 0;
    while i < exponent {
        out = out * base % Q as u64;
        i += 1;
    }
    out
}

/// A factor `b` in `[-(q-1)/2, (q-1)/2]` and `round(b * 2^31 / q)`.
#[derive(Clone, Copy)]
struct Factor {
    plain: i32,
    twisted: i32,
}

impl Factor {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "both values are below 2^30"
    )]
    #[allow(clippy::cast_possible_wrap, reason = "the residue is below q")]
    #[allow(clippy::integer_division_remainder_used, reason = "constant")]
    const fn new(residue: u32) -> Self {
        let q = Q as i64;
        let plain = if residue as i64 > (q - 1) / 2 {
            residue as i64 - q
        } else {
            residue as i64
        };
        Self {
            plain: plain as i32,
            twisted: ((2 * plain * (1 << 31) + q).div_euclid(2 * q)) as i32,
        }
    }

    const fn negated(self) -> Self {
        Self {
            plain: -self.plain,
            twisted: -self.twisted,
        }
    }

    /// Returns the factor `self * other mod q`.
    #[allow(clippy::cast_possible_truncation, reason = "the residue is below q")]
    #[allow(clippy::cast_sign_loss, reason = "the residue is not negative")]
    const fn times(self, other: Self) -> Self {
        Self::new((self.plain as i64 * other.plain as i64).rem_euclid(Q as i64) as u32)
    }
}

/// `zeta^BitRev8(i) mod q` as factors, for the FIPS 204 `zeta = 1753`.
#[allow(clippy::cast_possible_truncation, reason = "the values are below 2^32")]
const ZETAS: [Factor; 256] = {
    let mut out = [Factor::new(0); 256];
    let mut i = 0;
    while i < 256 {
        out[i] = Factor::new(power(1753, (i as u8).reverse_bits()) as u32);
        i += 1;
    }
    out
};

/// `256^-1 mod q`, the final scaling of `NTT^-1`.
const INVERSE_256: Factor = Factor::new(8_347_681);

/// `256^-1 * 2^32 mod q`, the scaling that also removes the factor of a lazy product.
const INVERSE_256_LAZY: Factor = INVERSE_256.times(Factor::new(4_193_792));

/// Factors of a layer shorter than a vector, for one pair of vectors each.
struct Lanes {
    plain: [[i32; 4]; 32],
    twisted: [[i32; 4]; 32],
}

impl Lanes {
    /// Takes the factors from `first` on, each for `repeat` lanes: upwards, or downwards and
    /// negated.
    #[allow(clippy::integer_division_remainder_used, reason = "constant")]
    const fn new(first: usize, repeat: usize, is_inverse: bool) -> Self {
        let mut out = Self {
            plain: [[0; 4]; 32],
            twisted: [[0; 4]; 32],
        };
        let mut pair = 0;
        while pair < 32 {
            let mut lane = 0;
            while lane < 4 {
                let offset = pair * (4 / repeat) + lane / repeat;
                let zeta = if is_inverse {
                    ZETAS[first - offset].negated()
                } else {
                    ZETAS[first + offset]
                };
                out.plain[pair][lane] = zeta.plain;
                out.twisted[pair][lane] = zeta.twisted;
                lane += 1;
            }
            pair += 1;
        }
        out
    }
}

const NTT_LEN_2: Lanes = Lanes::new(64, 2, false);
const NTT_LEN_1: Lanes = Lanes::new(128, 1, false);
const NTT_INVERSE_LEN_1: Lanes = Lanes::new(255, 1, true);
const NTT_INVERSE_LEN_2: Lanes = Lanes::new(127, 2, true);

/// Factors of three merged layers on eight vectors. A multiply selects one by its lane.
///
/// The first vector holds the factor of the longest layer, the two of the next, and a scaling.
/// The second holds the four of the shortest layer.
struct Layers {
    plain: [[i32; 4]; 2],
    twisted: [[i32; 4]; 2],
}

impl Layers {
    #[allow(clippy::integer_division_remainder_used, reason = "constant")]
    const fn new(factors: [Factor; 8]) -> Self {
        let mut out = Self {
            plain: [[0; 4]; 2],
            twisted: [[0; 4]; 2],
        };
        let mut i = 0;
        while i < 8 {
            out.plain[i / 4][i % 4] = factors[i].plain;
            out.twisted[i / 4][i % 4] = factors[i].twisted;
            i += 1;
        }
        out
    }

    /// Takes the NTT layers with `blocks`, `2 * blocks` and `4 * blocks` blocks, for block `j` of
    /// the first.
    const fn forward(blocks: usize, j: usize) -> Self {
        Self::new([
            ZETAS[blocks + j],
            ZETAS[2 * blocks + 2 * j],
            ZETAS[2 * blocks + 2 * j + 1],
            Factor::new(0),
            ZETAS[4 * blocks + 4 * j],
            ZETAS[4 * blocks + 4 * j + 1],
            ZETAS[4 * blocks + 4 * j + 2],
            ZETAS[4 * blocks + 4 * j + 3],
        ])
    }

    /// Takes the same layers of the inverse, with `scale` folded into the factor of the longest.
    const fn inverse(blocks: usize, j: usize, scale: Factor) -> Self {
        Self::new([
            inverse_zeta(blocks, j).times(scale),
            inverse_zeta(2 * blocks, 2 * j),
            inverse_zeta(2 * blocks, 2 * j + 1),
            scale,
            inverse_zeta(4 * blocks, 4 * j),
            inverse_zeta(4 * blocks, 4 * j + 1),
            inverse_zeta(4 * blocks, 4 * j + 2),
            inverse_zeta(4 * blocks, 4 * j + 3),
        ])
    }

    /// Returns both vectors as `(plain, twisted)`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load(&self) -> [(int32x4_t, int32x4_t); 2] {
        [
            (lanes(&self.plain[0]), lanes(&self.twisted[0])),
            (lanes(&self.plain[1]), lanes(&self.twisted[1])),
        ]
    }

    /// Returns both vectors as [`Self::load`] does, without the compiler knowing the factors.
    ///
    /// The compiler would otherwise copy each factor into a register of its own inside the loop
    /// of the caller.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load_hidden(&self) -> [(int32x4_t, int32x4_t); 2] {
        core::hint::black_box(self).load()
    }
}

/// The factor of block `j` of the inverse NTT layer with `blocks` blocks.
const fn inverse_zeta(blocks: usize, j: usize) -> Factor {
    ZETAS[2 * blocks - 1 - j].negated()
}

const NTT_OUTER: Layers = Layers::forward(1, 0);
const NTT_INNER: [Layers; 8] = {
    let mut out = [const { Layers::forward(8, 0) }; 8];
    let mut j = 1;
    while j < 8 {
        out[j] = Layers::forward(8, j);
        j += 1;
    }
    out
};
const NTT_INVERSE_INNER: [Layers; 8] = {
    let mut out = [const { Layers::inverse(8, 0, Factor::new(1)) }; 8];
    let mut j = 1;
    while j < 8 {
        out[j] = Layers::inverse(8, j, Factor::new(1));
        j += 1;
    }
    out
};
const NTT_INVERSE_OUTER: Layers = Layers::inverse(1, 0, INVERSE_256);
const NTT_INVERSE_OUTER_LAZY: Layers = Layers::inverse(1, 0, INVERSE_256_LAZY);

#[allow(unsafe_code, reason = "loads from a reference")]
#[inline]
#[target_feature(enable = "neon")]
fn lanes(values: &[i32; 4]) -> int32x4_t {
    // SAFETY: the reference is valid for four values.
    unsafe { vld1q_s32(values.as_ptr()) }
}

/// `a * b mod q` in `(-q, q)`, for every `a`.
#[inline]
#[target_feature(enable = "neon")]
fn multiply(a: int32x4_t, plain: int32x4_t, twisted: int32x4_t) -> int32x4_t {
    let quotient = vqrdmulhq_s32(a, twisted);
    vmlsq_s32(vmulq_s32(a, plain), quotient, vdupq_n_s32(Q))
}

/// `a * b mod q` in `(-q, q)` for the factor `b` in lane `LANE`, for every `a`.
#[inline]
#[target_feature(enable = "neon")]
fn multiply_lane<const LANE: i32>(a: int32x4_t, zetas: (int32x4_t, int32x4_t)) -> int32x4_t {
    let quotient = vqrdmulhq_laneq_s32::<LANE>(a, zetas.1);
    vmlsq_s32(
        vmulq_laneq_s32::<LANE>(a, zetas.0),
        quotient,
        vdupq_n_s32(Q),
    )
}

/// `a mod q` in `(-q, q)`.
#[inline]
#[target_feature(enable = "neon")]
fn reduce(a: int32x4_t) -> int32x4_t {
    vmlsq_s32(a, vrshrq_n_s32::<23>(a), vdupq_n_s32(Q))
}

/// `(a + b * zeta, a - b * zeta)`. Values grow by less than `q`.
#[inline]
#[target_feature(enable = "neon")]
fn butterfly(
    a: int32x4_t,
    b: int32x4_t,
    plain: int32x4_t,
    twisted: int32x4_t,
) -> (int32x4_t, int32x4_t) {
    let t = multiply(b, plain, twisted);
    (vaddq_s32(a, t), vsubq_s32(a, t))
}

/// `(a + b, (a - b) * zeta)`. The sum at most doubles, and the product is in `(-q, q)`.
#[inline]
#[target_feature(enable = "neon")]
fn inverse_butterfly(
    a: int32x4_t,
    b: int32x4_t,
    plain: int32x4_t,
    twisted: int32x4_t,
) -> (int32x4_t, int32x4_t) {
    (vaddq_s32(a, b), multiply(vsubq_s32(a, b), plain, twisted))
}

/// Swaps the high half of `a` with the low half of `b`. Its own inverse.
#[inline]
#[target_feature(enable = "neon")]
fn swap_halves(a: int32x4_t, b: int32x4_t) -> (int32x4_t, int32x4_t) {
    let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
    (
        vreinterpretq_s32_s64(vtrn1q_s64(a, b)),
        vreinterpretq_s32_s64(vtrn2q_s64(a, b)),
    )
}

/// Maps `(-q, q)` to `[0, q)`.
#[inline]
#[target_feature(enable = "neon")]
fn canonical(a: int32x4_t) -> uint32x4_t {
    // A negative value is the larger of the two as an unsigned one.
    vminq_u32(
        vreinterpretq_u32_s32(a),
        vreinterpretq_u32_s32(vaddq_s32(a, vdupq_n_s32(Q))),
    )
}

/// Returns the four coefficients from `4 i` on.
#[allow(unsafe_code, reason = "reinterprets plain data")]
#[inline]
#[target_feature(enable = "neon")]
fn quad(p: &Array<Elem, U256>, i: usize) -> int32x4_t {
    let values = &p[4 * i..4 * i + 4];
    // SAFETY: the reference is valid for four values, each of them a `u32` and nothing else.
    unsafe { vld1q_s32(values.as_ptr().cast()) }
}

/// Returns the four values from `4 i` on.
#[allow(unsafe_code, reason = "loads from a reference")]
#[inline]
#[target_feature(enable = "neon")]
fn quad_lazy(p: &[i32; 256], i: usize) -> int32x4_t {
    let values = &p[4 * i..4 * i + 4];
    // SAFETY: the reference is valid for four values.
    unsafe { vld1q_s32(values.as_ptr()) }
}

/// Writes the four coefficients from `4 i` on.
#[allow(unsafe_code, reason = "reinterprets plain data")]
#[inline]
#[target_feature(enable = "neon")]
fn write(out: &mut Array<Elem, U256>, i: usize, v: uint32x4_t) {
    let values = &mut out[4 * i..4 * i + 4];
    // SAFETY: the reference is valid for four values, each of them a `u32` and nothing else.
    unsafe { vst1q_u32(values.as_mut_ptr().cast(), v) }
}

/// `(a + b * zeta, a - b * zeta)` for the factor in lane `LANE`. Values grow by less than `q`.
#[inline]
#[target_feature(enable = "neon")]
fn butterfly_lane<const LANE: i32>(
    a: int32x4_t,
    b: int32x4_t,
    zetas: (int32x4_t, int32x4_t),
) -> (int32x4_t, int32x4_t) {
    let t = multiply_lane::<LANE>(b, zetas);
    (vaddq_s32(a, t), vsubq_s32(a, t))
}

/// `(a + b, (a - b) * zeta)` for the factor in lane `LANE`. The sum at most doubles, and the
/// product is in `(-q, q)`.
#[inline]
#[target_feature(enable = "neon")]
fn inverse_butterfly_lane<const LANE: i32>(
    a: int32x4_t,
    b: int32x4_t,
    zetas: (int32x4_t, int32x4_t),
) -> (int32x4_t, int32x4_t) {
    (
        vaddq_s32(a, b),
        multiply_lane::<LANE>(vsubq_s32(a, b), zetas),
    )
}

/// Three NTT layers on eight vectors held in registers.
#[inline]
#[target_feature(enable = "neon")]
fn ntt_layers(x: &mut [int32x4_t; 8], zetas: [(int32x4_t, int32x4_t); 2]) {
    let [long, short] = zetas;
    for m in 0..4 {
        (x[m], x[m + 4]) = butterfly_lane::<0>(x[m], x[m + 4], long);
    }
    for m in 0..2 {
        (x[m], x[m + 2]) = butterfly_lane::<1>(x[m], x[m + 2], long);
        (x[m + 4], x[m + 6]) = butterfly_lane::<2>(x[m + 4], x[m + 6], long);
    }
    (x[0], x[1]) = butterfly_lane::<0>(x[0], x[1], short);
    (x[2], x[3]) = butterfly_lane::<1>(x[2], x[3], short);
    (x[4], x[5]) = butterfly_lane::<2>(x[4], x[5], short);
    (x[6], x[7]) = butterfly_lane::<3>(x[6], x[7], short);
}

/// The inverse of [`ntt_layers`]. With `IS_LAST` it scales by the fourth value of `zetas`, of
/// which the product half takes its share in the factor.
#[inline]
#[target_feature(enable = "neon")]
fn ntt_inverse_layers<const IS_LAST: bool>(
    x: &mut [int32x4_t; 8],
    zetas: [(int32x4_t, int32x4_t); 2],
) {
    let [long, short] = zetas;
    (x[0], x[1]) = inverse_butterfly_lane::<0>(x[0], x[1], short);
    (x[2], x[3]) = inverse_butterfly_lane::<1>(x[2], x[3], short);
    (x[4], x[5]) = inverse_butterfly_lane::<2>(x[4], x[5], short);
    (x[6], x[7]) = inverse_butterfly_lane::<3>(x[6], x[7], short);
    for m in 0..2 {
        (x[m], x[m + 2]) = inverse_butterfly_lane::<1>(x[m], x[m + 2], long);
        (x[m + 4], x[m + 6]) = inverse_butterfly_lane::<2>(x[m + 4], x[m + 6], long);
    }
    for m in 0..4 {
        (x[m], x[m + 4]) = inverse_butterfly_lane::<0>(x[m], x[m + 4], long);
        if IS_LAST {
            x[m] = multiply_lane::<3>(x[m], long);
        }
    }
}

/// Algorithm 41: `NTT`.
#[allow(unsafe_code, reason = "NEON is part of the target")]
pub(super) fn ntt(input: &Array<Elem, U256>, out: &mut Array<Elem, U256>) {
    // SAFETY: this module is compiled only with NEON in the target features.
    unsafe { ntt_neon(input, out) }
}

// Each pass keeps eight vectors in registers for three or five layers, as the s2n-bignum
// routine of mldsa-native does, so every coefficient is loaded and stored twice.
#[target_feature(enable = "neon")]
fn ntt_neon(input: &Array<Elem, U256>, out: &mut Array<Elem, U256>) {
    // Eight layers take canonical values to below `9q < 2^31`.
    let zetas = NTT_OUTER.load_hidden();
    let columns: [[int32x4_t; 8]; 8] = core::array::from_fn(|offset| {
        let mut x = core::array::from_fn(|m| quad(input, offset + 8 * m));
        ntt_layers(&mut x, zetas);
        x
    });

    for (j, zetas) in NTT_INNER.iter().enumerate() {
        let mut x: [_; 8] = core::array::from_fn(|offset| columns[offset][j]);
        ntt_layers(&mut x, zetas.load());

        for pair in 0..4 {
            let i = 4 * j + pair;
            let (a, b) = swap_halves(x[2 * pair], x[2 * pair + 1]);
            let zeta = (lanes(&NTT_LEN_2.plain[i]), lanes(&NTT_LEN_2.twisted[i]));
            let (a, b) = butterfly(a, b, zeta.0, zeta.1);

            let (a, b) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
            let zeta = (lanes(&NTT_LEN_1.plain[i]), lanes(&NTT_LEN_1.twisted[i]));
            let (a, b) = butterfly(a, b, zeta.0, zeta.1);

            write(out, 2 * i, canonical(reduce(vzip1q_s32(a, b))));
            write(out, 2 * i + 1, canonical(reduce(vzip2q_s32(a, b))));
        }
    }
}

/// Algorithm 42: `NTT^-1`.
#[allow(unsafe_code, reason = "NEON is part of the target")]
pub(super) fn ntt_inverse(input: &Array<Elem, U256>, out: &mut Array<Elem, U256>) {
    // SAFETY: this module is compiled only with NEON in the target features.
    unsafe { ntt_inverse_neon(|i| quad(input, i), &NTT_INVERSE_OUTER, out) }
}

/// Algorithm 42 on a lazy product: values in `(-q, q)` carrying a factor `2^-32`.
#[allow(unsafe_code, reason = "NEON is part of the target")]
pub(super) fn ntt_inverse_lazy(input: &[i32; 256], out: &mut Array<Elem, U256>) {
    // SAFETY: this module is compiled only with NEON in the target features.
    unsafe { ntt_inverse_neon(|i| quad_lazy(input, i), &NTT_INVERSE_OUTER_LAZY, out) }
}

// The scaling is folded into the last layer, as in mldsa-native: its product half takes a
// scaled factor, and only its sum half is multiplied once more.
#[target_feature(enable = "neon")]
fn ntt_inverse_neon(
    quad: impl Fn(usize) -> int32x4_t,
    outer: &Layers,
    out: &mut Array<Elem, U256>,
) {
    // Eight layers take values in `(-q, q)` to at most `256 (q - 1) < 2^31`, in the last layer,
    // whose halves both leave a product in `(-q, q)`.
    let blocks: [[int32x4_t; 8]; 8] = core::array::from_fn(|j| {
        let mut x = [vdupq_n_s32(0); 8];
        for pair in 0..4 {
            let i = 4 * j + pair;
            let (a, b) = (quad(2 * i), quad(2 * i + 1));
            let (a, b) = (vuzp1q_s32(a, b), vuzp2q_s32(a, b));
            let zeta = (
                lanes(&NTT_INVERSE_LEN_1.plain[i]),
                lanes(&NTT_INVERSE_LEN_1.twisted[i]),
            );
            let (a, b) = inverse_butterfly(a, b, zeta.0, zeta.1);

            let (a, b) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
            let zeta = (
                lanes(&NTT_INVERSE_LEN_2.plain[i]),
                lanes(&NTT_INVERSE_LEN_2.twisted[i]),
            );
            let (a, b) = inverse_butterfly(a, b, zeta.0, zeta.1);

            (x[2 * pair], x[2 * pair + 1]) = swap_halves(a, b);
        }

        ntt_inverse_layers::<false>(&mut x, NTT_INVERSE_INNER[j].load());
        x
    });

    let zetas = outer.load_hidden();
    for offset in 0..8 {
        let mut x: [_; 8] = core::array::from_fn(|m| blocks[m][offset]);
        ntt_inverse_layers::<true>(&mut x, zetas);
        for (m, x) in x.into_iter().enumerate() {
            write(out, offset + 8 * m, canonical(x));
        }
    }
}

/// `x * 2^-32 mod q` in `(-q, q)` for the 64-bit lanes of `low` and `high`, each below
/// `q * 2^31` in magnitude.
#[inline]
#[target_feature(enable = "neon")]
fn montgomery_reduce(low: int64x2_t, high: int64x2_t) -> int32x4_t {
    let halves = (vreinterpretq_s32_s64(low), vreinterpretq_s32_s64(high));
    let t = vmulq_s32(
        vuzp1q_s32(halves.0, halves.1),
        vdupq_n_s32(BaseField::MONTGOMERY.qinv()),
    );
    let low = vmlsl_s32(low, vget_low_s32(t), vdup_n_s32(Q));
    let high = vmlsl_high_s32(high, t, vdupq_n_s32(Q));
    vuzp2q_s32(vreinterpretq_s32_s64(low), vreinterpretq_s32_s64(high))
}

/// Writes `2^-32 sum_j a[j] * b[j]` in `(-q, q)` to `out`, for at most eight NTT-domain
/// polynomials.
#[allow(unsafe_code, reason = "NEON is part of the target")]
pub(super) fn multiply_accumulate_lazy(
    a: &[NttPolynomial],
    b: &[NttPolynomial],
    out: &mut [i32; 256],
) {
    // SAFETY: this module is compiled only with NEON in the target features.
    unsafe { multiply_accumulate_lazy_neon(a, b, out) }
}

// Eight canonical products sum to less than 2^49, below the bound of the reduction. The sum
// stays in registers and takes one Montgomery reduction per coefficient.
#[allow(unsafe_code, reason = "stores to a reference")]
#[target_feature(enable = "neon")]
fn multiply_accumulate_lazy_neon(a: &[NttPolynomial], b: &[NttPolynomial], out: &mut [i32; 256]) {
    for (i, out) in out.chunks_exact_mut(4).enumerate() {
        let (mut low, mut high) = (vdupq_n_s64(0), vdupq_n_s64(0));
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (quad(&x.0, i), quad(&y.0, i));
            low = vmlal_s32(low, vget_low_s32(x), vget_low_s32(y));
            high = vmlal_high_s32(high, x, y);
        }
        // SAFETY: the reference is valid for four values.
        unsafe { vst1q_s32(out.as_mut_ptr(), montgomery_reduce(low, high)) };
    }
}

#[cfg(test)]
#[allow(unsafe_code, reason = "tests")]
#[allow(clippy::cast_possible_truncation, reason = "tests")]
#[allow(clippy::cast_possible_wrap, reason = "tests")]
#[allow(
    clippy::integer_division_remainder_used,
    reason = "test oracle on public values"
)]
mod tests {
    use super::*;

    #[target_feature(enable = "neon")]
    fn check_multiply(inputs: impl Iterator<Item = i32>, factor: Factor) {
        let (plain, twisted) = (vdupq_n_s32(factor.plain), vdupq_n_s32(factor.twisted));
        let mut inputs = inputs.peekable();
        while inputs.peek().is_some() {
            let values: [i32; 4] = core::array::from_fn(|_| inputs.next().unwrap_or(0));
            let product = multiply(lanes(&values), plain, twisted);
            // SAFETY: both types are 16 bytes of plain data.
            let product = unsafe { core::mem::transmute::<int32x4_t, [i32; 4]>(product) };
            for (a, r) in values.iter().zip(product) {
                assert!(r.abs() < Q, "a = {a}");
                let expected = i64::from(*a) * i64::from(factor.plain);
                assert_eq!(
                    i64::from(r).rem_euclid(i64::from(Q)),
                    expected.rem_euclid(i64::from(Q)),
                    "a = {a}"
                );
            }
        }
    }

    #[test]
    fn multiply_every_input_by_the_extreme_factors() {
        let largest = ZETAS.iter().max_by_key(|zeta| zeta.plain).unwrap();
        let smallest = ZETAS.iter().min_by_key(|zeta| zeta.plain).unwrap();
        for factor in [*largest, *smallest] {
            // SAFETY: this module is compiled only with NEON in the target features.
            unsafe { check_multiply((0..=u32::MAX).map(u32::cast_signed), factor) };
        }
    }

    #[test]
    fn multiply_spread_inputs_by_every_factor() {
        let spread = (0..=u32::MAX).step_by(65_521).map(u32::cast_signed);
        let edges = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for factor in ZETAS.iter().chain([&INVERSE_256]) {
            for factor in [*factor, factor.negated()] {
                // SAFETY: this module is compiled only with NEON in the target features.
                unsafe { check_multiply(spread.clone().chain(edges), factor) };
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn check_multiply_lane(factors: [Factor; 4]) {
        let zetas = (
            lanes(&factors.map(|factor| factor.plain)),
            lanes(&factors.map(|factor| factor.twisted)),
        );
        let a = lanes(&[256 * (Q - 1), -256 * (Q - 1), 1_000_003, -1]);
        let products = [
            multiply_lane::<0>(a, zetas),
            multiply_lane::<1>(a, zetas),
            multiply_lane::<2>(a, zetas),
            multiply_lane::<3>(a, zetas),
        ];
        for (factor, product) in factors.iter().zip(products) {
            let expected = multiply(a, vdupq_n_s32(factor.plain), vdupq_n_s32(factor.twisted));
            // SAFETY: both types are 16 bytes of plain data.
            let (product, expected) = unsafe {
                (
                    core::mem::transmute::<int32x4_t, [i32; 4]>(product),
                    core::mem::transmute::<int32x4_t, [i32; 4]>(expected),
                )
            };
            assert_eq!(product, expected);
        }
    }

    #[test]
    fn multiply_lane_takes_the_factor_of_its_lane() {
        let tables = [&NTT_OUTER, &NTT_INVERSE_OUTER, &NTT_INVERSE_OUTER_LAZY];
        for table in tables
            .into_iter()
            .chain(&NTT_INNER)
            .chain(&NTT_INVERSE_INNER)
        {
            for (plain, twisted) in table.plain.iter().zip(&table.twisted) {
                let factors = core::array::from_fn(|lane| Factor {
                    plain: plain[lane],
                    twisted: twisted[lane],
                });
                // SAFETY: this module is compiled only with NEON in the target features.
                unsafe { check_multiply_lane(factors) };
            }
        }
    }

    #[test]
    fn canonical_maps_both_ends() {
        let values = [1 - Q, -1, 0, Q - 1];
        // SAFETY: this module is compiled only with NEON in the target features, and both
        // types are 16 bytes of plain data.
        let mapped =
            unsafe { core::mem::transmute::<uint32x4_t, [u32; 4]>(canonical(lanes(&values))) };
        for (a, r) in values.iter().zip(mapped) {
            assert_eq!(r.cast_signed(), a.rem_euclid(Q), "a = {a}");
        }
    }

    #[test]
    fn reduce_every_ntt_output() {
        let bound = 9 * Q;
        let mut a = -bound;
        while a <= bound {
            let values: [i32; 4] = core::array::from_fn(|i| (a + i as i32).min(bound));
            // SAFETY: this module is compiled only with NEON in the target features, and both
            // types are 16 bytes of plain data.
            let reduced: [i32; 4] = unsafe { core::mem::transmute(reduce(lanes(&values))) };
            for (a, r) in values.iter().zip(reduced) {
                assert!(r.abs() < Q, "a = {a}");
                assert_eq!(r.rem_euclid(Q), a.rem_euclid(Q), "a = {a}");
            }
            a += 4;
        }
    }
}
