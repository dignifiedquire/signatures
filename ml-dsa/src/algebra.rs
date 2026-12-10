use core::ops::Mul;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use ctutils::{Choice, CtSelect};
use hybrid_array::{
    Array, ArraySize,
    typenum::{Shleft, U1, U13, Unsigned},
};
use module_lattice::{
    Field, MaybeBox, Truncate,
    montgomery::{self, Lane},
};

module_lattice::define_field!(BaseField, u32, u64, u128, 8_380_417);

pub(crate) type Int = <BaseField as Field>::Int;

pub(crate) type Elem = module_lattice::Elem<BaseField>;
pub(crate) type Polynomial = module_lattice::Polynomial<BaseField>;
pub(crate) type Vector<K> = module_lattice::Vector<BaseField, K>;
pub(crate) type NttPolynomial = module_lattice::NttPolynomial<BaseField>;
pub(crate) type NttVector<K> = module_lattice::NttVector<BaseField, K>;

/// Private matrix storage which offloads each row before constructing the next one.
/// Without `alloc`, `MaybeBox` keeps the rows inline.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NttMatrix<K: ArraySize, L: ArraySize>(Array<MaybeBox<NttVector<L>>, K>);

impl<K: ArraySize, L: ArraySize> NttMatrix<K, L> {
    pub(crate) fn from_fn(mut f: impl FnMut(usize) -> NttVector<L>) -> Self {
        Self(Array::from_fn(|i| MaybeBox::new(f(i))))
    }
}

impl<K: ArraySize, L: ArraySize> Mul<&NttVector<L>> for &NttMatrix<K, L> {
    type Output = NttVector<K>;

    fn mul(self, rhs: &NttVector<L>) -> Self::Output {
        NttVector::new(
            self.0
                .iter()
                .map(|row| montgomery::pointwise_multiply_accumulate(&row.0, &rhs.0))
                .collect(),
        )
    }
}

/// Quotient and remainder of a canonical coefficient by a nonzero public modulus.
fn div_rem<M: Unsigned>(x: u32) -> (u32, u32) {
    const SHIFT: u32 = BaseField::Q.ilog2() + 1;
    let m = M::U32;
    if m.is_power_of_two() {
        return (x >> m.trailing_zeros(), x & (m - 1));
    }

    // With x < 2^SHIFT, rounding the reciprocal down underestimates x/m
    // by less than one. Both factors fit in signed 32-bit lanes. The lane
    // computes the exact product without a long multiply on Cortex-M3.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "compile-time constant"
    )]
    let reciprocal = const { (1u32 << SHIFT) / M::U32 };
    let product = <i32 as Lane>::widening_mul(x.cast_signed(), reciprocal.cast_signed());
    let quotient: u32 = Truncate::truncate(product.cast_unsigned() >> SHIFT);
    let remainder = x - montgomery::wrapping_mul_u32(quotient, m);
    // All ones where the estimate is one short.
    let correct = !negative_mask(remainder.cast_signed() - m.cast_signed()).cast_unsigned();
    (quotient + (correct & 1), remainder - (correct & m))
}

/// `q` as a signed integer.
const Q: i32 = BaseField::Q.cast_signed();

/// Returns all ones if `x` is negative, and zero otherwise.
///
/// On aarch64 and x86-64 this is a shift, so the loops over coefficients vectorize. Compilers
/// for targets without a conditional move turn such a mask back into a branch, so every other
/// target takes the mask from `ctutils`.
#[allow(
    clippy::inline_always,
    reason = "the loops over coefficients vectorize"
)]
#[inline(always)]
pub(crate) fn negative_mask(x: i32) -> i32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        x >> 31
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let is_negative = Choice::from_u32_lsb(x.cast_unsigned() >> 31);
        u32::ct_select(&0, &u32::MAX, is_negative).cast_signed()
    }
}

/// Maps `(-q, q)` to `[0, q)` without a branch.
#[allow(
    clippy::inline_always,
    reason = "the loops over coefficients vectorize"
)]
#[inline(always)]
pub(crate) fn from_signed(x: i32) -> Elem {
    Elem::new((x + (negative_mask(x) & Q)).cast_unsigned())
}

/// The larger of two values below `2^31`, without a branch.
#[allow(
    clippy::inline_always,
    reason = "the loops over coefficients vectorize"
)]
#[inline(always)]
fn max(a: u32, b: u32) -> u32 {
    let is_less = negative_mask(a.cast_signed() - b.cast_signed());
    a ^ ((a ^ b) & is_less.cast_unsigned())
}

/// Quotient and remainder of `x` by `M`, rounded to the nearest multiple: the remainder is in
/// `(-M/2, M/2]`.
#[allow(
    clippy::inline_always,
    reason = "the loops over coefficients vectorize"
)]
#[inline(always)]
fn div_rem_centered<M: Unsigned>(x: u32) -> (u32, i32) {
    let (quotient, remainder) = div_rem::<M>(x);
    let is_upper_half = negative_mask((M::I32 >> 1) - remainder.cast_signed());
    (
        quotient + (is_upper_half & 1).cast_unsigned(),
        remainder.cast_signed() - (is_upper_half & M::I32),
    )
}

/// Algorithm 36 Decompose, as `(r1, r0)` with `r0` in `[-gamma2, gamma2]`.
#[allow(
    clippy::inline_always,
    reason = "the loops over coefficients vectorize"
)]
#[allow(clippy::integer_division_remainder_used, reason = "params are public")]
#[inline(always)]
pub(crate) fn decompose_i32<TwoGamma2: Unsigned>(r: Elem) -> (i32, i32) {
    // `r1 = (r - r0) / (2 gamma2)` for the `r0` nearest to zero.
    let (r1, r0) = div_rem_centered::<TwoGamma2>(r.0);
    let r1 = r1.cast_signed();

    // `r - r0 = q - 1` exactly when `r1` is the largest quotient.
    let largest = (Q - 1) / TwoGamma2::I32;
    let is_edge = negative_mask(largest - 1 - r1);
    (r1 & !is_edge, r0 + is_edge)
}

/// `a + b` without a selection per coefficient, so the loop vectorizes.
pub(crate) fn add<K: ArraySize>(a: &Vector<K>, b: &Vector<K>) -> Vector<K> {
    let sum = |(a, b): (&Polynomial, &Polynomial)| {
        let coeffs = a.0.iter().zip(&b.0);
        Polynomial::new(
            coeffs
                .map(|(a, b)| from_signed((a.0 + b.0).cast_signed() - Q))
                .collect(),
        )
    };
    Vector::new(a.0.iter().zip(&b.0).map(sum).collect())
}

/// `a - b` without a selection per coefficient, so the loop vectorizes.
pub(crate) fn sub<K: ArraySize>(a: &Vector<K>, b: &Vector<K>) -> Vector<K> {
    let difference = |(a, b): (&Polynomial, &Polynomial)| {
        let coeffs = a.0.iter().zip(&b.0);
        Polynomial::new(
            coeffs
                .map(|(a, b)| from_signed(a.0.cast_signed() - b.0.cast_signed()))
                .collect(),
        )
    };
    Vector::new(a.0.iter().zip(&b.0).map(difference).collect())
}

pub(crate) trait Decompose {
    fn decompose<TwoGamma2: Unsigned>(self) -> (Elem, Elem);
}

impl Decompose for Elem {
    // Algorithm 36 Decompose
    //
    // This implementation uses constant-time division to avoid timing side-channels.
    // The original algorithm used hardware division which has variable timing based
    // on operand values, potentially leaking secret information during signing.
    fn decompose<TwoGamma2: Unsigned>(self) -> (Elem, Elem) {
        let (r1, r0) = decompose_i32::<TwoGamma2>(self);
        (Elem::new(r1.cast_unsigned()), from_signed(r0))
    }
}

#[allow(clippy::module_name_repetitions)] // I can't think of a better name
pub(crate) trait AlgebraExt: Sized {
    fn mod_plus_minus<M: Unsigned>(&self) -> Self;
    fn infinity_norm(&self) -> Int;
    fn power2round(&self) -> (Self, Self);
    fn high_bits<TwoGamma2: Unsigned>(&self) -> Self;
    fn low_bits<TwoGamma2: Unsigned>(&self) -> Self;
}

impl AlgebraExt for Elem {
    fn mod_plus_minus<M: Unsigned>(&self) -> Self {
        from_signed(div_rem_centered::<M>(self.0).1)
    }

    // FIPS 204 defines the infinity norm differently for signed vs. unsigned integers:
    //
    // * For w in Z, |w|_\infinity = |w|, the absolute value of w
    // * For w in Z_q, |W|_infinity = |w mod^\pm q|
    //
    // Note that these two definitions are equivalent if |w| < q/2.  This property holds for all of
    // the signed integers used in this crate, so we can safely use the unsigned version.  However,
    // since mod_plus_minus is also unsigned, we need to unwrap the "negative" values.
    fn infinity_norm(&self) -> u32 {
        let x = self.0.cast_signed();
        let is_upper_half = negative_mask((Q >> 1) - x);
        (x + (is_upper_half & (Q - 2 * x))).cast_unsigned()
    }

    // Algorithm 35 Power2Round
    //
    // In the specification, this function maps to signed integers rather than modular integers.
    // To avoid the need for a whole separate type for signed integer polynomials, we represent
    // these values using integers mod Q.  This is safe because Q is much larger than 2^13, so
    // there's no risk of overlap between positive numbers (x) and negative numbers (Q-x).
    fn power2round(&self) -> (Self, Self) {
        type Pow2D = Shleft<U1, U13>;

        let (r1, r0) = div_rem_centered::<Pow2D>(self.0);
        (Elem::new(r1), from_signed(r0))
    }

    // Algorithm 37 HighBits
    fn high_bits<TwoGamma2: Unsigned>(&self) -> Self {
        self.decompose::<TwoGamma2>().0
    }

    // Algorithm 38 LowBits
    fn low_bits<TwoGamma2: Unsigned>(&self) -> Self {
        self.decompose::<TwoGamma2>().1
    }
}

impl AlgebraExt for Polynomial {
    fn mod_plus_minus<M: Unsigned>(&self) -> Self {
        Self(self.0.iter().map(AlgebraExt::mod_plus_minus::<M>).collect())
    }

    fn infinity_norm(&self) -> u32 {
        self.0.iter().map(AlgebraExt::infinity_norm).fold(0, max)
    }

    fn power2round(&self) -> (Self, Self) {
        let mut r1 = Self::default();
        let mut r0 = Self::default();

        for (i, x) in self.0.iter().enumerate() {
            (r1.0[i], r0.0[i]) = x.power2round();
        }

        (r1, r0)
    }

    fn high_bits<TwoGamma2: Unsigned>(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(AlgebraExt::high_bits::<TwoGamma2>)
                .collect(),
        )
    }

    fn low_bits<TwoGamma2: Unsigned>(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(AlgebraExt::low_bits::<TwoGamma2>)
                .collect(),
        )
    }
}

impl<K: ArraySize> AlgebraExt for Vector<K> {
    fn mod_plus_minus<M: Unsigned>(&self) -> Self {
        Self(self.0.iter().map(AlgebraExt::mod_plus_minus::<M>).collect())
    }

    fn infinity_norm(&self) -> u32 {
        self.0.iter().map(AlgebraExt::infinity_norm).fold(0, max)
    }

    fn power2round(&self) -> (Self, Self) {
        let mut r1 = Self::default();
        let mut r0 = Self::default();

        for (i, x) in self.0.iter().enumerate() {
            (r1.0[i], r0.0[i]) = x.power2round();
        }

        (r1, r0)
    }

    fn high_bits<TwoGamma2: Unsigned>(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(AlgebraExt::high_bits::<TwoGamma2>)
                .collect(),
        )
    }

    fn low_bits<TwoGamma2: Unsigned>(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(AlgebraExt::low_bits::<TwoGamma2>)
                .collect(),
        )
    }
}

#[cfg(test)]
#[allow(clippy::integer_division_remainder_used, reason = "tests")]
pub(crate) mod test {
    use super::*;

    use crate::{MlDsa44, MlDsa65, ParameterSet};

    type Mod = <MlDsa65 as ParameterSet>::TwoGamma2;
    const MOD: u32 = Mod::U32;
    const MOD_ELEM: Elem = Elem::new(MOD);

    #[test]
    fn mod_plus_minus() {
        for x in 0..MOD {
            // BaseField::Q {
            let x = Elem::new(x);
            let x0 = x.mod_plus_minus::<Mod>();

            // Outputs from mod+- should be in the half-open interval (-gamma2, gamma2]
            let positive_bound = x0.0 <= MOD / 2;
            let negative_bound = x0.0 > BaseField::Q - MOD / 2;
            assert!(positive_bound || negative_bound);

            // The output should be equivalent to the input, mod 2 * gamma2.  We add 2 * gamma2
            // before comparing so that both values are "positive", avoiding interactions between
            // the mod-Q and mod-M operations.
            let xn = x + MOD_ELEM;
            let x0n = x0 + MOD_ELEM;
            assert_eq!(xn.0 % MOD, x0n.0 % MOD);
        }
    }

    #[test]
    fn decompose() {
        for x in 0..MOD {
            let x = Elem::new(x);
            let (x1, x0) = x.decompose::<Mod>();

            // The low-order output from decompose() is a mod+- output, optionally minus one.  So
            // they should be in the closed interval [-gamma2, gamma2].
            let positive_bound = x0.0 <= MOD / 2;
            let negative_bound = x0.0 >= BaseField::Q - MOD / 2;
            assert!(positive_bound || negative_bound);

            // The low-order and high-order outputs should combine to form the input.
            let xx = (MOD * x1.0 + x0.0) % BaseField::Q;
            assert_eq!(xx, x.0);
        }
    }

    #[test]
    fn div_rem_all_coefficients() {
        use crate::{MlDsa44, param::SpecQ};

        fn check<M: Unsigned>() {
            for x in 0..BaseField::Q {
                assert_eq!(div_rem::<M>(x), (x / M::U32, x % M::U32));
            }
        }

        check::<Shleft<U1, U13>>();
        check::<<MlDsa44 as ParameterSet>::TwoGamma2>();
        check::<Mod>(); // ML-DSA-65 and ML-DSA-87
        check::<SpecQ>();
    }

    #[test]
    fn decompose_edge_case() {
        let q_minus_1 = Elem::new(BaseField::Q - 1);
        let (r1, r0) = q_minus_1.decompose::<Mod>();
        let reconstructed = (MOD * r1.0 + r0.0) % BaseField::Q;
        assert_eq!(reconstructed, q_minus_1.0);
    }

    #[test]
    fn high_low_bits_consistency() {
        for x in [0, 1, MOD / 2, MOD - 1, MOD, MOD + 1, BaseField::Q - 1] {
            let elem = Elem::new(x);
            let (decomp_high, decomp_low) = elem.decompose::<Mod>();
            assert_eq!(elem.high_bits::<Mod>(), decomp_high);
            assert_eq!(elem.low_bits::<Mod>(), decomp_low);
        }
    }

    const Q: i64 = 8_380_417;

    fn elem(x: i64) -> Elem {
        Elem::new(u32::try_from(x.rem_euclid(Q)).unwrap())
    }

    fn spec_mod_plus_minus(x: i64, m: i64) -> i64 {
        let r = x.rem_euclid(m);
        if r > m / 2 { r - m } else { r }
    }

    pub(crate) fn spec_decompose(r: i64, two_gamma2: i64) -> (i64, i64) {
        let r0 = spec_mod_plus_minus(r, two_gamma2);
        if r - r0 == Q - 1 {
            (0, r0 - 1)
        } else {
            ((r - r0) / two_gamma2, r0)
        }
    }

    fn mod_plus_minus_matches_fips204<M: Unsigned>() {
        for x in 0..Q {
            let expected = elem(spec_mod_plus_minus(x, M::I64));
            assert_eq!(elem(x).mod_plus_minus::<M>(), expected, "x = {x}");
        }
    }

    #[test]
    fn mod_plus_minus_matches_fips204_for_every_field_element() {
        mod_plus_minus_matches_fips204::<<MlDsa44 as ParameterSet>::TwoGamma2>();
        mod_plus_minus_matches_fips204::<<MlDsa65 as ParameterSet>::TwoGamma2>();
        mod_plus_minus_matches_fips204::<Shleft<U1, U13>>();
    }

    fn decompose_matches_fips204<M: Unsigned>() {
        for x in 0..Q {
            let (r1, r0) = spec_decompose(x, M::I64);
            assert_eq!(elem(x).decompose::<M>(), (elem(r1), elem(r0)), "x = {x}");
        }
    }

    #[test]
    fn decompose_matches_fips204_for_every_field_element() {
        decompose_matches_fips204::<<MlDsa44 as ParameterSet>::TwoGamma2>();
        decompose_matches_fips204::<<MlDsa65 as ParameterSet>::TwoGamma2>();
    }

    #[test]
    fn power2round_matches_fips204_for_every_field_element() {
        for x in 0..Q {
            let r0 = spec_mod_plus_minus(x, 1 << 13);
            let expected = (elem((x - r0) >> 13), elem(r0));
            assert_eq!(elem(x).power2round(), expected, "x = {x}");
        }
    }
}
