use crate::algebra::{BaseField, NttPolynomial, NttVector, Polynomial, Vector};
use core::slice;
use module_lattice::{
    ArraySize, Field, FullySplitNtt, MultiplyNtt,
    montgomery::{self, MontgomeryField, Params},
};

// TODO: remove `target_feature = "sse2"` after the compiler is improved, see:
// https://github.com/rust-lang/rust/issues/160301
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "ntt/avx2.rs"]
mod avx2;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
cpufeatures::new!(avx2_cpuid, "avx2");
#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))
))]
use module_lattice::montgomery::Zetas;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[path = "ntt/neon.rs"]
mod neon;

impl MontgomeryField for BaseField {
    type Lane = i32;
    const MONTGOMERY: Params<i32> = Params::<i32>::new(Self::Q);

    // The kernels supply |a| < 9q. Since q = 2^23 - 8191, subtracting
    // round(a / 2^23) * q leaves magnitude at most 2^22 + 9 * 8191 < q.
    fn reduce(a: i32) -> i32 {
        let t = (a + (1 << 22)) >> 23;
        a - montgomery::wrapping_mul_u32(t.cast_unsigned(), Self::Q).cast_signed()
    }
}

// FIPS 204 uses zeta = 1753 and all eight butterfly layers.
#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))
))]
const ZETAS: Zetas<i32, 256> = Zetas::<i32, 256>::new(BaseField::MONTGOMERY, 1753);

pub(crate) trait Ntt {
    type Output;
    fn ntt(&self) -> Self::Output;
}

impl Ntt for Polynomial {
    type Output = NttPolynomial;

    // FIPS 204 Algorithm 41
    fn ntt(&self) -> Self::Output {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if avx2_cpuid::get() {
            let mut out = NttPolynomial::default();
            #[allow(unsafe_code)]
            // SAFETY: AVX2 support was detected above.
            unsafe {
                avx2::ntt(&self.0, &mut out.0);
            }
            return out;
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        {
            let mut out = NttPolynomial::default();
            neon::ntt(&self.0, &mut out.0);
            out
        }

        #[cfg(not(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )))]
        NttPolynomial::new(montgomery::ntt(&self.0, &ZETAS))
    }
}

impl<K: ArraySize> Ntt for Vector<K> {
    type Output = NttVector<K>;

    fn ntt(&self) -> Self::Output {
        NttVector::new(self.0.iter().map(Polynomial::ntt).collect())
    }
}

#[allow(clippy::module_name_repetitions)]
pub(crate) trait NttInverse {
    type Output;
    fn ntt_inverse(&self) -> Self::Output;
}

impl NttInverse for NttPolynomial {
    type Output = Polynomial;

    // FIPS 204 Algorithm 42
    fn ntt_inverse(&self) -> Self::Output {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if avx2_cpuid::get() {
            let mut out = Polynomial::default();
            #[allow(unsafe_code)]
            // SAFETY: AVX2 support was detected above.
            unsafe {
                avx2::ntt_inverse(&self.0, &mut out.0);
            }
            return out;
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        {
            let mut out = Polynomial::default();
            neon::ntt_inverse(&self.0, &mut out.0);
            out
        }

        #[cfg(not(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )))]
        Polynomial::new(montgomery::ntt_inverse(&self.0, &ZETAS))
    }
}

impl<K: ArraySize> NttInverse for NttVector<K> {
    type Output = Vector<K>;

    fn ntt_inverse(&self) -> Self::Output {
        Vector::new(self.0.iter().map(NttPolynomial::ntt_inverse).collect())
    }
}

/// A sum of NTT-domain products that only the inverse transform consumes.
///
/// Where a vector kernel runs, it holds `2^-32` times the sum in `(-q, q)`, and the inverse
/// transform removes the factor in its scaling. Elsewhere it holds the sum in `[0, q)`.
pub(crate) struct LazyProduct {
    values: [i32; 256],
    is_scaled: bool,
}

impl LazyProduct {
    /// The empty sum.
    pub(crate) const ZERO: Self = Self {
        values: [0; 256],
        is_scaled: false,
    };

    /// Sets `self` to `sum_j a[j] * b[j]`.
    pub(crate) fn assign(&mut self, a: &[NttPolynomial], b: &[NttPolynomial]) {
        // A kernel takes at most eight terms, which covers every row of ML-DSA.
        let mut chunks = a.chunks(8).zip(b.chunks(8));
        let (first_a, first_b) = chunks.next().unwrap_or_default();
        self.assign_chunk(first_a, first_b);
        for (a, b) in chunks {
            let mut term = Self::ZERO;
            term.assign_chunk(a, b);
            self.combine(&term, |x, y| x + y);
        }
    }

    /// Sets `self` to `sum_j a[j] * b[j]`, for at most eight terms.
    fn assign_chunk(&mut self, a: &[NttPolynomial], b: &[NttPolynomial]) {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        {
            neon::multiply_accumulate_lazy(a, b, &mut self.values);
            self.is_scaled = true;
        }

        #[cfg(not(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )))]
        {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if avx2_cpuid::get() {
                #[allow(unsafe_code)]
                // SAFETY: AVX2 support was detected above.
                unsafe {
                    avx2::multiply_accumulate_lazy(a, b, &mut self.values);
                }
                self.is_scaled = true;
                return;
            }

            let product = multiply_accumulate(a, b);
            for (value, x) in self.values.iter_mut().zip(&product.0) {
                *value = x.0.cast_signed();
            }
            self.is_scaled = false;
        }
    }

    /// Subtracts `other` from `self`.
    pub(crate) fn subtract(&mut self, other: &Self) {
        self.combine(other, |x, y| x - y);
    }

    /// Applies `f`, an addition or a subtraction, per coefficient of `self` and `other`.
    fn combine(&mut self, other: &Self, f: impl Fn(i32, i32) -> i32) {
        let q = BaseField::Q.cast_signed();
        // The result of `f` is in `(-2q, 2q)`, and the two steps bring it to `(-q, q)`, or to
        // `[0, q)` from values in `[0, q)`. Every value on a machine has the same scaling.
        for (a, b) in self.values.iter_mut().zip(&other.values) {
            let d = f(*a, *b);
            let d = d + (q & (d >> 31));
            *a = d - (q & !((d - q) >> 31));
        }
        // The empty sum is zero in either scaling.
        self.is_scaled |= other.is_scaled;
    }

    /// Writes Algorithm 42 `NTT^-1` of the sum to `out`.
    pub(crate) fn ntt_inverse_into(&self, out: &mut Polynomial) {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        if self.is_scaled {
            neon::ntt_inverse_lazy(&self.values, &mut out.0);
            return;
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if self.is_scaled {
            #[allow(unsafe_code)]
            // SAFETY: only `assign_chunk` sets `is_scaled`, after detecting AVX2.
            unsafe {
                avx2::ntt_inverse_lazy(&self.values, &mut out.0);
            }
            return;
        }

        let mut plain = NttPolynomial::default();
        for (x, value) in plain.0.iter_mut().zip(&self.values) {
            *x = crate::algebra::Elem::new(value.cast_unsigned());
        }
        *out = plain.ntt_inverse();
    }

    #[cfg(test)]
    fn ntt_inverse(&self) -> Polynomial {
        let mut out = Polynomial::default();
        self.ntt_inverse_into(&mut out);
        out
    }
}

/// Returns `NTT^-1(c * v)`.
pub(crate) fn scalar_product_inverse<K: ArraySize>(
    c: &NttPolynomial,
    v: &NttVector<K>,
) -> Vector<K> {
    let mut out = Vector::<K>::default();
    let mut product = LazyProduct::ZERO;
    for (out, x) in out.0.iter_mut().zip(v.0.iter()) {
        product.assign(slice::from_ref(c), slice::from_ref(x));
        product.ntt_inverse_into(out);
    }
    out
}

// ML-DSA uses all 256 linear factors of X^256 + 1 modulo q.
impl FullySplitNtt for BaseField {}

impl MultiplyNtt for BaseField {
    // Algorithm 45 MultiplyNTT
    fn multiply_ntt(lhs: &NttPolynomial, rhs: &NttPolynomial) -> NttPolynomial {
        multiply_accumulate(slice::from_ref(lhs), slice::from_ref(rhs))
    }
}

/// Most terms whose products sum to less than `2^49`, the bound of [`reduce_wide`].
#[cfg(target_pointer_width = "64")]
const WIDE_TERMS: usize = 8;

/// Returns `sum_j a[j] * b[j]`, the NTT-domain products of a matrix row and a vector.
pub(crate) fn multiply_accumulate(a: &[NttPolynomial], b: &[NttPolynomial]) -> NttPolynomial {
    #[cfg(target_pointer_width = "64")]
    if a.len() == b.len() && a.len() <= WIDE_TERMS {
        return multiply_accumulate_wide(a, b);
    }

    montgomery::pointwise_multiply_accumulate(a, b)
}

// 32-bit targets keep the kernel, because a long multiply takes operand-dependent time on
// Cortex-M3.
#[cfg(target_pointer_width = "64")]
fn multiply_accumulate_wide(a: &[NttPolynomial], b: &[NttPolynomial]) -> NttPolynomial {
    let mut sums = [0u64; 256];
    if let ([x], [y]) = (a, b) {
        // A single product is written once, with nothing to add to.
        for ((sum, x), y) in sums.iter_mut().zip(&x.0).zip(&y.0) {
            *sum = u64::from(x.0) * u64::from(y.0);
        }
        return NttPolynomial::new(reduce_wide(&sums).map(crate::algebra::Elem::new).into());
    }
    for (x, y) in a.iter().zip(b) {
        for ((sum, x), y) in sums.iter_mut().zip(&x.0).zip(&y.0) {
            *sum += u64::from(x.0) * u64::from(y.0);
        }
    }
    NttPolynomial::new(reduce_wide(&sums).map(crate::algebra::Elem::new).into())
}

/// Returns `x mod q` for each `x < 2^49`.
#[cfg(target_pointer_width = "64")]
fn reduce_wide(x: &[u64; 256]) -> [u32; 256] {
    use module_lattice::Truncate;

    const MASK: u32 = (1 << 23) - 1;
    // `2^23 mod q` and `2^46 mod q`.
    const R23: u32 = (1 << 13) - 1;
    const R46: u32 = 49_145;

    // The limbs of 23 bits are combined in 32 bits, where every target multiplies in vectors.
    let mut out = [0u32; 256];
    for (out, x) in out.iter_mut().zip(x) {
        let low: u32 = Truncate::truncate(*x);
        let middle: u32 = Truncate::truncate(*x >> 23);
        let high: u32 = Truncate::truncate(*x >> 46);
        let (low, middle) = (low & MASK, middle & MASK);

        // `middle * 2^23 = middle * 2^13 - middle`, and the bits of `middle * 2^13` from 23 on
        // fold once more. The sum is below 2^27.
        let sum = low + ((middle & 1023) << 13) + (middle >> 10) * R23 + high * R46 + BaseField::Q
            - middle;
        // Below `2q`.
        let sum = (sum >> 23) * R23 + (sum & MASK);
        *out = sum.wrapping_sub(BaseField::Q);
    }
    for x in &mut out {
        let is_negative = (x.cast_signed() >> 31).cast_unsigned();
        *x = x.wrapping_add(is_negative & BaseField::Q);
    }
    out
}

#[cfg(test)]
#[allow(clippy::as_conversions)]
#[allow(clippy::cast_possible_truncation)]
mod test {
    use super::*;
    use hybrid_array::{
        Array,
        typenum::{U2, U3},
    };

    use crate::algebra::*;

    // Multiplication in R_q, modulo X^256 + 1
    fn poly_mul(lhs: &Polynomial, rhs: &Polynomial) -> Polynomial {
        let mut out = Polynomial::default();
        for (i, x) in lhs.0.iter().enumerate() {
            for (j, y) in rhs.0.iter().enumerate() {
                let (sign, index) = if i + j < 256 {
                    (Elem::new(1), i + j)
                } else {
                    (Elem::new(BaseField::Q - 1), i + j - 256)
                };

                out.0[index] = out.0[index] + (sign * *x * *y);
            }
        }
        out
    }

    // A polynomial with only a scalar component, to make simple test cases
    fn const_ntt(x: Int) -> NttPolynomial {
        let mut p = Polynomial::default();
        p.0[0] = Elem::new(x);
        p.ntt()
    }

    #[test]
    fn ntt() {
        let f = Polynomial::new(Array::from_fn(|i| Elem::new(i as Int)));
        let g = Polynomial::new(Array::from_fn(|i| Elem::new((2 * i) as Int)));
        let f_hat = f.ntt();
        let g_hat = g.ntt();

        // Verify that NTT and NTT^-1 are actually inverses
        let f_unhat = f_hat.ntt_inverse();
        assert_eq!(f, f_unhat);

        // Verify that NTT is a homomorphism with regard to addition
        let fg = &f + &g;
        let f_hat_g_hat = &f_hat + &g_hat;
        let fg_unhat = f_hat_g_hat.ntt_inverse();
        assert_eq!(fg, fg_unhat);

        // Verify that NTT is a homomorphism with regard to multiplication
        let fg = poly_mul(&f, &g);
        let f_hat_g_hat = &f_hat * &g_hat;
        let fg_unhat = f_hat_g_hat.ntt_inverse();
        assert_eq!(fg, fg_unhat);
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[allow(clippy::integer_division_remainder_used, reason = "test oracle")]
    fn reduce_wide_matches_the_remainder() {
        const QL: u64 = BaseField::Q as u64;
        const BOUND: u64 = 1 << 49;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let edges = [0, 1, QL - 1, QL, QL + 1, 2 * QL - 1, 2 * QL, BOUND - 1];
        let near_folds = (23..49).flat_map(|k| [(1 << k) - 1, 1 << k, (1 << k) + 1]);
        let mut inputs = edges
            .into_iter()
            .chain(near_folds)
            .chain((0..8).map(|n| n * (QL - 1) * (QL - 1)))
            .chain([8 * (QL - 1) * (QL - 1)])
            .chain(core::iter::repeat_with(move || xorshift(&mut state) % BOUND).take(1 << 16));

        let mut is_done = false;
        while !is_done {
            let x: [u64; 256] = core::array::from_fn(|_| {
                inputs.next().unwrap_or_else(|| {
                    is_done = true;
                    0
                })
            });
            for (x, r) in x.iter().zip(reduce_wide(&x)) {
                assert_eq!(u64::from(r), x % QL, "x = {x}");
            }
        }
    }

    #[test]
    #[allow(clippy::integer_division_remainder_used, reason = "test oracle")]
    fn products_match_the_kernel() {
        const QL: u64 = BaseField::Q as u64;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = || {
            NttPolynomial::new(Array::from_fn(|_| {
                Elem::new((xorshift(&mut state) % QL) as Int)
            }))
        };
        let largest = NttPolynomial::new(Array::from_fn(|_| Elem::new(BaseField::Q - 1)));
        let extremes: [NttPolynomial; 9] = core::array::from_fn(|_| largest.clone());
        for terms in 1..=9 {
            let extremes = &extremes[..terms];
            assert_eq!(
                multiply_accumulate(extremes, extremes),
                montgomery::pointwise_multiply_accumulate(extremes, extremes)
            );
            for _ in 0..16 {
                let a: [NttPolynomial; 9] = core::array::from_fn(|_| random());
                let b: [NttPolynomial; 9] = core::array::from_fn(|_| random());
                assert_eq!(
                    multiply_accumulate(&a[..terms], &b[..terms]),
                    montgomery::pointwise_multiply_accumulate(&a[..terms], &b[..terms])
                );
            }
        }
    }

    #[test]
    fn ntt_matches_the_kernel() {
        const QL: u64 = BaseField::Q as u64;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Elem::new((state % QL) as Int)
        };
        let extremes = [
            Array::from_fn(|_| Elem::new(0)),
            Array::from_fn(|_| Elem::new(BaseField::Q - 1)),
        ];
        let inputs = extremes
            .into_iter()
            .chain((0..64).map(|_| Array::from_fn(|_| random())));
        for input in inputs {
            assert_eq!(
                Polynomial::new(input).ntt().0,
                montgomery::ntt(&input, &ZETAS)
            );
            assert_eq!(
                NttPolynomial::new(input).ntt_inverse().0,
                montgomery::ntt_inverse(&input, &ZETAS)
            );
        }
    }

    #[allow(clippy::integer_division_remainder_used, reason = "test oracle")]
    fn random_polynomials(state: &mut u64) -> [NttPolynomial; 9] {
        const QL: u64 = BaseField::Q as u64;
        core::array::from_fn(|_| {
            NttPolynomial::new(Array::from_fn(|_| Elem::new((xorshift(state) % QL) as Int)))
        })
    }

    fn constant_polynomials(x: Int) -> [NttPolynomial; 9] {
        core::array::from_fn(|_| NttPolynomial::new(Array::from_fn(|_| Elem::new(x))))
    }

    fn lazy_product(a: &[NttPolynomial], b: &[NttPolynomial]) -> LazyProduct {
        let mut product = LazyProduct::ZERO;
        product.assign(a, b);
        product
    }

    fn setup_extremes(low: i32, high: i32) -> impl Iterator<Item = [i32; 256]> {
        let uniform = [[low; 256], [high; 256]];
        let striped = (0..8).flat_map(move |bit| {
            let stripes = move |i: usize| if (i >> bit) & 1 == 0 { low } else { high };
            let inverted = move |i: usize| if (i >> bit) & 1 == 0 { high } else { low };
            [
                core::array::from_fn(stripes),
                core::array::from_fn(inverted),
            ]
        });
        uniform.into_iter().chain(striped)
    }

    #[test]
    fn transforms_match_the_kernel_at_the_bounds() {
        for values in setup_extremes(0, BaseField::Q.cast_signed() - 1) {
            let input = Array::from_fn(|i| Elem::new(values[i].cast_unsigned()));
            assert_eq!(
                Polynomial::new(input).ntt().0,
                montgomery::ntt(&input, &ZETAS)
            );
            assert_eq!(
                NttPolynomial::new(input).ntt_inverse().0,
                montgomery::ntt_inverse(&input, &ZETAS)
            );
        }
    }

    #[test]
    #[allow(clippy::integer_division_remainder_used, reason = "test oracle")]
    fn lazy_inverse_matches_the_kernel_at_the_bounds() {
        const QL: i64 = BaseField::Q as i64;
        let is_scaled = lazy_product(&[], &[]).is_scaled;
        let factor = if is_scaled { (1 << 32) % QL } else { 1 };
        let bound = BaseField::Q.cast_signed() - 1;
        for values in setup_extremes(-bound, bound).chain(setup_extremes(0, bound)) {
            let plain: Array<Elem, _> =
                Array::from_fn(
                    |i| Elem::new((i64::from(values[i]) * factor).rem_euclid(QL) as Int),
                );
            let values = if is_scaled {
                values
            } else {
                values.map(|x| x.rem_euclid(bound + 1))
            };
            assert_eq!(
                LazyProduct { values, is_scaled }.ntt_inverse().0,
                montgomery::ntt_inverse(&plain, &ZETAS)
            );
        }
    }

    #[test]
    fn lazy_products_invert_to_the_plain_products() {
        let check = |a: &[NttPolynomial; 9], b: &[NttPolynomial; 9]| {
            for terms in 1..=9 {
                let (a, b) = (&a[..terms], &b[..terms]);
                assert_eq!(
                    lazy_product(a, b).ntt_inverse(),
                    multiply_accumulate(a, b).ntt_inverse(),
                    "terms = {terms}"
                );
            }
        };

        let largest = constant_polynomials(BaseField::Q - 1);
        check(&largest, &largest);
        check(&largest, &constant_polynomials(0));
        check(&largest, &constant_polynomials(1));
        let mut state = 0x3c6e_f372_fe94_f82b_u64;
        for _ in 0..16 {
            check(
                &random_polynomials(&mut state),
                &random_polynomials(&mut state),
            );
        }
    }

    #[test]
    fn lazy_differences_invert_to_the_plain_differences() {
        type Nine = [NttPolynomial; 9];
        let check = |a: &Nine, b: &Nine, c: &Nine, d: &Nine| {
            for (left, right) in [(7, 1), (1, 7), (5, 5), (9, 1), (1, 9)] {
                let mut lazy = lazy_product(&a[..left], &b[..left]);
                lazy.subtract(&lazy_product(&c[..right], &d[..right]));
                let plain = &multiply_accumulate(&a[..left], &b[..left])
                    - &multiply_accumulate(&c[..right], &d[..right]);
                assert_eq!(
                    lazy.ntt_inverse(),
                    plain.ntt_inverse(),
                    "terms = {left}, {right}"
                );
            }
        };

        let largest = constant_polynomials(BaseField::Q - 1);
        let one = constant_polynomials(1);
        let zero = constant_polynomials(0);
        check(&largest, &largest, &zero, &zero);
        check(&zero, &zero, &largest, &largest);
        check(&largest, &one, &one, &largest);
        check(&largest, &largest, &largest, &largest);
        let mut state = 0xa54f_f53a_5f1d_36f1_u64;
        for _ in 0..32 {
            check(
                &random_polynomials(&mut state),
                &random_polynomials(&mut state),
                &random_polynomials(&mut state),
                &random_polynomials(&mut state),
            );
        }
    }

    #[test]
    fn the_empty_sum_takes_the_scaling_of_a_term() {
        let mut state = 0x1f83_d9ab_fb41_bd6b_u64;
        let (a, b) = (
            random_polynomials(&mut state),
            random_polynomials(&mut state),
        );
        let mut lazy = LazyProduct::ZERO;
        lazy.subtract(&lazy_product(&a[..3], &b[..3]));
        let plain = &NttPolynomial::default() - &multiply_accumulate(&a[..3], &b[..3]);
        assert_eq!(lazy.ntt_inverse(), plain.ntt_inverse());
    }

    #[test]
    fn ntt_vector() {
        // Verify vector addition
        let v1: NttVector<U3> = NttVector::new(Array([const_ntt(1), const_ntt(1), const_ntt(1)]));
        let v2: NttVector<U3> = NttVector::new(Array([const_ntt(2), const_ntt(2), const_ntt(2)]));
        let v3: NttVector<U3> = NttVector::new(Array([const_ntt(3), const_ntt(3), const_ntt(3)]));
        assert_eq!((&v1 + &v2), v3);

        // Verify dot product
        assert_eq!((&v1 * &v2), const_ntt(6));
        assert_eq!((&v1 * &v3), const_ntt(9));
        assert_eq!((&v2 * &v3), const_ntt(18));
    }

    #[test]
    fn ntt_matrix() {
        // Verify matrix multiplication by a vector
        let rows = [
            NttVector::new(Array([const_ntt(1), const_ntt(2)])),
            NttVector::new(Array([const_ntt(3), const_ntt(4)])),
            NttVector::new(Array([const_ntt(5), const_ntt(6)])),
        ];
        let a: NttMatrix<U3, U2> = NttMatrix::from_fn(|i| rows[i].clone());
        let v_in: NttVector<U2> = NttVector::new(Array([const_ntt(1), const_ntt(2)]));
        let v_out: NttVector<U3> =
            NttVector::new(Array([const_ntt(5), const_ntt(11), const_ntt(17)]));
        assert_eq!(&a * &v_in, v_out);
    }
}
