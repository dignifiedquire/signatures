use crate::{
    algebra::{BaseField, Elem, Int, NttMatrix, NttPolynomial, NttVector, Polynomial, Vector},
    crypto::{G, H},
    param::{Eta, MaskSamplingSize},
};
use hybrid_array::Array;
use module_lattice::{ArraySize, Field, Truncate};
#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

// TODO: remove `target_feature = "sse2"` after the compiler is improved, see:
// https://github.com/rust-lang/rust/issues/160301
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "sampling/avx2.rs"]
mod avx2;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
cpufeatures::new!(avx2_cpuid, "avx2", "popcnt");

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[path = "sampling/neon.rs"]
mod neon;

#[path = "sampling/parallel.rs"]
mod parallel;

// Algorithm 13 BytesToBits
fn bit_set(z: &[u8], i: usize) -> bool {
    let bit_index = i & 0x07;
    let byte_index = i >> 3;
    z[byte_index] & (1 << bit_index) != 0
}

// Algorithm 14 CoeffFromThreeBytes, as the 23-bit candidate and whether it is accepted.
fn coeff_from_three_bytes(b: [u8; 3]) -> (Int, bool) {
    let [b0, b1, b2] = b.map(Int::from);
    let z = ((b2 & 127) << 16) | (b1 << 8) | b0;
    (z, z < BaseField::Q)
}

// Algorithm 15 CoeffFromHalfByte, as the coefficient and whether `b` is accepted.
//
// The coefficient of a rejected half byte is unspecified.
fn coeff_from_half_byte(b: u8, eta: Eta) -> (Elem, bool) {
    let b = Int::from(b);
    match eta {
        Eta::Two => {
            // 205 / 2^10 rounds to b / 5 for b < 16.
            let b_mod_5 = b - ((205 * b) >> 10) * 5;
            (Elem::new(2) - Elem::new(b_mod_5), b < 15)
        }
        Eta::Four => (Elem::new(4) - Elem::new(b), b < 9),
    }
}

// Algorithm 29 SampleInBall
pub(crate) fn sample_in_ball(rho: &[u8], tau: usize) -> Polynomial {
    const ONE: Elem = Elem::new(1);
    const MINUS_ONE: Elem = Elem::new(BaseField::Q - 1);

    let mut c = Polynomial::default();
    let mut ctx = H::default().absorb(rho);

    let mut s = [0u8; 8];
    ctx.squeeze(&mut s);

    // h = bytes_to_bits(s)
    let mut j = [0u8];
    for i in (256 - tau)..256 {
        ctx.squeeze(&mut j);
        while usize::from(j[0]) > i {
            ctx.squeeze(&mut j);
        }

        let j = usize::from(j[0]);
        c.0[i] = c.0[j];
        c.0[j] = if bit_set(&s, i + tau - 256) {
            MINUS_ONE
        } else {
            ONE
        };
    }

    c
}

/// Appends the coefficients `bytes` encode to `coeffs[n..]`, and returns the new count
/// (Algorithm 30, steps 5 to 11).
///
/// May overwrite the slots from the returned count on.
fn rej_ntt_coeffs(coeffs: &mut [Elem; 256], n: usize, bytes: &[u8]) -> usize {
    // The candidates come from the public seed `rho`, so which are accepted may index a table.
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    let (n, bytes) = neon::rej_ntt_coeffs(coeffs, n, bytes);

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let (n, bytes) = if avx2_cpuid::get() {
        #[allow(unsafe_code)]
        // SAFETY: AVX2 and POPCNT support was detected above.
        unsafe {
            avx2::rej_ntt_coeffs(coeffs, n, bytes)
        }
    } else {
        (n, bytes)
    };

    let mut n = n;
    // Each candidate is stored and the count advances only if it is accepted, so the loop has no
    // branch on a candidate.
    for chunk in bytes.as_chunks::<3>().0 {
        let Some(slot) = coeffs.get_mut(n) else {
            break;
        };
        let (z, is_accepted) = coeff_from_three_bytes(*chunk);
        *slot = Elem::new(z);
        n += usize::from(is_accepted);
    }
    n
}

// Algorithm 30 RejNTTPoly
fn rej_ntt_poly(rho: &[u8], r: u8, s: u8) -> NttPolynomial {
    let mut ctx = G::default().absorb(rho).absorb(&[s]).absorb(&[r]);
    let mut a = NttPolynomial::default();

    // Squeeze 840 bytes (5 SHAKE128 blocks) in a single call rather than 3 bytes
    // at a time.  The rejection probability is ~0.098%, so 280 candidates are
    // almost always sufficient while requiring the same 5 Keccak-f permutations.
    let mut buf = [0u8; 840];
    ctx.squeeze(&mut buf);
    let mut j = rej_ntt_coeffs(a.0.as_mut(), 0, &buf);

    // Fallback: astronomically unlikely (~10^-44), but required for correctness.
    let mut tmp = [0u8; 3];
    while j < 256 {
        ctx.squeeze(&mut tmp);
        j = rej_ntt_coeffs(a.0.as_mut(), j, &tmp);
    }
    #[cfg(feature = "zeroize")]
    {
        buf.zeroize();
        tmp.zeroize();
    }
    a
}

/// Appends the coefficients `bytes` encode to `coeffs[n..]`, and returns the new count
/// (Algorithm 31, steps 4 to 16).
///
/// May write a rejected candidate to the slot at the returned count.
fn rej_bounded_coeffs(coeffs: &mut [Elem; 256], mut n: usize, bytes: &[u8], eta: Eta) -> usize {
    let mut bytes = bytes.iter();

    // While two slots are free, each candidate is stored and the count advances only if it is
    // accepted, so the loop has no branch on a candidate.
    while n + 1 < coeffs.len() {
        let Some(&byte) = bytes.next() else {
            return n;
        };
        let (z0, is_z0_accepted) = coeff_from_half_byte(byte & 0x0F, eta);
        let (z1, is_z1_accepted) = coeff_from_half_byte(byte >> 4, eta);

        coeffs[n] = z0;
        n += usize::from(is_z0_accepted);
        coeffs[n] = z1;
        n += usize::from(is_z1_accepted);
    }

    for &byte in bytes {
        if n == coeffs.len() {
            break;
        }
        let (z0, is_z0_accepted) = coeff_from_half_byte(byte & 0x0F, eta);
        let (z1, is_z1_accepted) = coeff_from_half_byte(byte >> 4, eta);

        if is_z0_accepted {
            coeffs[n] = z0;
            n += 1;
        } else if is_z1_accepted {
            coeffs[n] = z1;
            n += 1;
        }
    }

    n
}

// Algorithm 31 RejBoundedPoly
fn rej_bounded_poly(rho: &[u8], eta: Eta, r: u16) -> Polynomial {
    let mut ctx = H::default().absorb(rho).absorb(&r.to_le_bytes());
    let mut a = Polynomial::default();

    // The reference implementation uses 136 bytes (1 SHAKE256 block) for eta=2 and 272 bytes (2 blocks) for eta=4.
    let mut buf = [0u8; 272];
    ctx.squeeze(&mut buf);
    let mut j = rej_bounded_coeffs(a.0.as_mut(), 0, &buf, eta);

    // Fallback: astronomically unlikely, but required for correctness.
    let mut tmp = [0u8; 1];
    while j < 256 {
        ctx.squeeze(&mut tmp);
        j = rej_bounded_coeffs(a.0.as_mut(), j, &tmp, eta);
    }
    #[cfg(feature = "zeroize")]
    {
        buf.zeroize();
        tmp.zeroize();
    }
    a
}

// Algorithm 32 ExpandA
pub(crate) fn expand_a<K: ArraySize, L: ArraySize>(rho: &[u8]) -> NttMatrix<K, L> {
    let mut matrix = NttMatrix::<K, L>::from_fn(|_| NttVector::default());
    let entries = matrix.0.iter_mut().zip(0u8..).flat_map(|(row, r)| {
        let indexed = row.0.iter_mut().zip(0u8..);
        indexed.map(move |(entry, s)| (entry.0.as_mut(), [s, r]))
    });
    parallel::sample::<parallel::RejNtt>(rho, entries);
    matrix
}

// Algorithm 33 ExpandS
//
// We only do half of the algorithm here, because it's inconvenient to return two vectors of
// different sizes.  So the caller has to call twice:
//
//    let s1 = Vector::<K>::expand_s(rho, 0);
//    let s2 = Vector::<L>::expand_s(rho, L::USIZE);
pub(crate) fn expand_s<K: ArraySize>(rho: &[u8], eta: Eta, base: usize) -> Vector<K> {
    let mut vector = Vector::<K>::default();
    let base: u16 = Truncate::truncate(base);
    let entries = vector.0.iter_mut().zip(base..);
    let entries = entries.map(|(entry, r)| (entry.0.as_mut(), r.to_le_bytes()));
    match eta {
        Eta::Two => parallel::sample::<parallel::RejBoundedTwo>(rho, entries),
        Eta::Four => parallel::sample::<parallel::RejBoundedFour>(rho, entries),
    }
    vector
}

// Algorithm 34 ExpandMask
pub(crate) fn expand_mask<K, Gamma1>(rho: &[u8], mu: u16) -> Vector<K>
where
    K: ArraySize,
    Gamma1: MaskSamplingSize,
{
    let mut vector = Vector::<K>::default();
    let entries = vector.0.iter_mut().zip(0u16..);
    let entries = entries.map(|(entry, r)| (entry.0.as_mut(), (mu + r).to_le_bytes()));
    parallel::sample::<parallel::Mask<Gamma1>>(rho, entries);
    vector
}

/// Expand one mask polynomial's seed before decoding it into coefficients.
#[inline]
pub(crate) fn expand_mask_xof<Gamma1: MaskSamplingSize>(
    rho: &[u8],
    nonce: u16,
) -> Array<u8, Gamma1::SampleSize> {
    H::default()
        .absorb(rho)
        .absorb(&nonce.to_le_bytes())
        .squeeze_new::<Gamma1::SampleSize>()
}

#[cfg(test)]
#[allow(clippy::as_conversions)]
#[allow(clippy::cast_possible_truncation)]
mod test {
    use super::*;
    use hybrid_array::typenum::{U16, U256};

    fn max_abs_1(p: &Polynomial) -> bool {
        p.0.iter()
            .all(|x| x.0 == 0 || x.0 == 1 || x.0 == BaseField::Q - 1)
    }

    fn hamming_weight(p: &Polynomial) -> usize {
        p.0.iter().filter(|x| x.0 != 0).count()
    }

    // Verify that SampleInBall returns a polynomial with the following properties:
    //   a. All coefficients are from {-1, 0, 1}
    //   b. Hamming weight is exactly tau
    //
    // We test 256 samples for each value of
    #[test]
    fn test_sample_in_ball() {
        for tau in 1..65 {
            for seed in 0_usize..255 {
                let rho = ((tau as u16) << 8) + (seed as u16);
                let p = sample_in_ball(&rho.to_be_bytes(), tau);
                assert_eq!(hamming_weight(&p), tau);
                assert!(max_abs_1(&p));
            }
        }
    }

    // Verify that RejNTTPoly produces samples that are in the proper range, and roughly uniform.
    // For the "roughly uniform" criterion,
    #[test]
    fn test_rej_ntt_poly() {
        let sample: Array<Array<Elem, U256>, U16> = Array::from_fn(|i| {
            let i = i as u8;
            let rho = [i; 32];
            rej_ntt_poly(&rho, i, i + 1).0
        });

        let sample = sample.as_flattened();

        let all_in_range = sample.iter().all(|x| x.0 < BaseField::Q);
        assert!(all_in_range);

        // TODO measure uniformity
    }

    #[test]
    fn test_sample_cbd() {
        let rho = [0; 32];

        // Eta = 2
        let sample = rej_bounded_poly(&rho, Eta::Two, 0).0;
        let all_in_range = sample.iter().map(|x| *x + Elem::new(2)).all(|x| x.0 < 5);
        assert!(all_in_range);
        // TODO measure uniformity

        // Eta = 4
        let sample = rej_bounded_poly(&rho, Eta::Four, 0).0;
        let all_in_range = sample.iter().map(|x| *x + Elem::new(4)).all(|x| x.0 < 9);
        assert!(all_in_range);
        // TODO measure uniformity
    }

    #[allow(clippy::integer_division_remainder_used, reason = "test oracle")]
    fn coeff_from_half_byte_reference(b: u8, eta: Eta) -> Option<Elem> {
        match eta {
            Eta::Two if b < 15 => Some(Elem::new(2) - Elem::new(u32::from(b % 5))),
            Eta::Four if b < 9 => Some(Elem::new(4) - Elem::new(u32::from(b))),
            _ => None,
        }
    }

    fn rej_bounded_coeffs_reference(
        coeffs: &mut [Elem; 256],
        mut n: usize,
        bytes: &[u8],
        eta: Eta,
    ) -> usize {
        for byte in bytes {
            for half in [byte & 0x0F, byte >> 4] {
                if let Some(z) = coeff_from_half_byte_reference(half, eta)
                    && n < 256
                {
                    coeffs[n] = z;
                    n += 1;
                }
            }
        }
        n
    }

    fn rej_ntt_coeffs_reference(coeffs: &mut [Elem; 256], mut n: usize, bytes: &[u8]) -> usize {
        for chunk in bytes.chunks_exact(3) {
            let b2 = u32::from(chunk[2] % 128);
            let z = (b2 << 16) + (u32::from(chunk[1]) << 8) + u32::from(chunk[0]);
            if z < BaseField::Q && n < 256 {
                coeffs[n] = Elem::new(z);
                n += 1;
            }
        }
        n
    }

    #[test]
    fn rej_ntt_coeffs_from_every_count() {
        let mut random = [0u8; 840];
        G::default().absorb(&[2]).squeeze(&mut random);
        let largest_accepted = [0x00, 0xe0, 0x7f];
        let smallest_rejected = [0x01, 0xe0, 0x7f];
        let with_prefix = |candidate: [u8; 3], count: usize| {
            let mut bytes = random;
            for chunk in bytes.chunks_exact_mut(3).take(count) {
                chunk.copy_from_slice(&candidate);
            }
            bytes
        };

        for bytes in [
            random,
            with_prefix(largest_accepted, 40),
            with_prefix(smallest_rejected, 40),
            with_prefix([0xff; 3], 280),
            with_prefix([0x80, 0x80, 0x80], 280),
        ] {
            for start in 0..=256 {
                let mut expected = [Elem::new(0); 256];
                let expected_n = rej_ntt_coeffs_reference(&mut expected, start, &bytes);

                let mut coeffs = [Elem::new(0); 256];
                let n = rej_ntt_coeffs(&mut coeffs, start, &bytes);

                assert_eq!(n, expected_n, "start = {start}");
                assert_eq!(coeffs[start..n], expected[start..n], "start = {start}");
                assert!(coeffs[..start].iter().all(|x| x.0 == 0), "start = {start}");
            }
        }
    }

    #[repr(C)]
    struct CoeffsWithGuard {
        coeffs: [Elem; 256],
        guard: [Elem; 16],
    }

    fn check_rej_ntt_coeffs(bytes: &[u8]) {
        const GUARD: Elem = Elem::new(0xa5a5_a5a5);

        for start in 0..=256 {
            let mut expected = [Elem::new(0); 256];
            let expected_n = rej_ntt_coeffs_reference(&mut expected, start, bytes);

            let mut guarded = CoeffsWithGuard {
                coeffs: [Elem::new(0); 256],
                guard: [GUARD; 16],
            };
            let n = rej_ntt_coeffs(&mut guarded.coeffs, start, bytes);
            let CoeffsWithGuard { coeffs, guard } = guarded;

            let len = bytes.len();
            assert_eq!(n, expected_n, "start = {start}, len = {len}");
            assert_eq!(
                coeffs[start..n],
                expected[start..n],
                "start = {start}, len = {len}"
            );
            assert!(
                coeffs[..start].iter().all(|x| x.0 == 0),
                "start = {start}, len = {len}"
            );
            assert_eq!(guard, [GUARD; 16], "start = {start}, len = {len}");
        }
    }

    fn candidate_bytes<const N: usize>(candidate: impl Fn(usize) -> u32) -> [u8; N] {
        let mut bytes = [0u8; N];
        for (i, chunk) in bytes.chunks_exact_mut(3).enumerate() {
            let ignored_bit = (i as u32 & 1) << 23;
            chunk.copy_from_slice(&(candidate(i) | ignored_bit).to_le_bytes()[..3]);
        }
        bytes
    }

    #[allow(clippy::integer_division_remainder_used, reason = "test inputs")]
    fn accepted_candidate(i: usize) -> u32 {
        0x01_0203 * (i as u32 + 1) % BaseField::Q
    }

    fn rejected_candidate(i: usize) -> u32 {
        BaseField::Q + 29 * i as u32
    }

    #[test]
    #[allow(clippy::integer_division_remainder_used, reason = "test inputs")]
    fn rej_ntt_coeffs_at_every_lane_and_length() {
        const LENGTHS: [usize; 19] = [
            0, 1, 3, 23, 24, 25, 47, 48, 49, 50, 71, 72, 95, 96, 97, 168, 169, 839, 840,
        ];
        let largest_accepted = BaseField::Q - 1;
        let smallest_rejected = BaseField::Q;
        assert_eq!(largest_accepted.to_le_bytes(), [0x00, 0xe0, 0x7f, 0x00]);
        assert_eq!(smallest_rejected.to_le_bytes(), [0x01, 0xe0, 0x7f, 0x00]);

        let mut random = [0u8; 840];
        G::default().absorb(&[3]).squeeze(&mut random);
        let is_set = |i: usize| random[i] & 1 == 1;
        let pick = |is_accepted: bool, i: usize| {
            if is_accepted {
                accepted_candidate(i)
            } else {
                rejected_candidate(i)
            }
        };

        let check = |bytes: [u8; 840]| {
            for len in LENGTHS {
                check_rej_ntt_coeffs(&bytes[..len]);
            }
        };

        check(random);
        check(candidate_bytes(accepted_candidate));
        check(candidate_bytes(rejected_candidate));
        check(candidate_bytes(|i| pick(i % 2 == 0, i)));
        check(candidate_bytes(|i| pick(i % 2 == 1, i)));
        check(candidate_bytes(|i| pick(is_set(i), i)));
        check(candidate_bytes(|i| pick(!is_set(i), i)));
        for lane in 0..16 {
            for edge in [largest_accepted, smallest_rejected] {
                for others in [accepted_candidate, rejected_candidate] {
                    check(candidate_bytes(|i| {
                        if i % 16 == lane { edge } else { others(i) }
                    }));
                }
            }
        }
    }

    #[test]
    fn rej_ntt_coeffs_with_every_pattern_of_eight() {
        for pattern in 0..=255u8 {
            for other in [0x00, 0xff, pattern, !pattern] {
                for patterns in [[pattern, other], [other, pattern]] {
                    let is_accepted = |i: usize| patterns[i / 8] >> (i % 8) & 1 == 1;
                    let bytes: [u8; 48] = candidate_bytes(|i| {
                        if is_accepted(i) {
                            accepted_candidate(i)
                        } else {
                            rejected_candidate(i)
                        }
                    });
                    check_rej_ntt_coeffs(&bytes);
                }
            }
        }
    }

    #[test]
    fn coeff_from_half_byte_matches_fips_204() {
        for eta in [Eta::Two, Eta::Four] {
            for b in 0..16 {
                let (z, is_accepted) = coeff_from_half_byte(b, eta);
                let expected = coeff_from_half_byte_reference(b, eta);
                assert_eq!(is_accepted.then_some(z), expected, "b = {b}");
            }
        }
    }

    #[test]
    fn rej_bounded_coeffs_from_every_count() {
        let mut random = [0u8; 136];
        H::default().absorb(&[1]).squeeze(&mut random);
        let mut rejected_first = random;
        rejected_first[..30].fill(0xff);
        let mut accepted_first = random;
        accepted_first[..30].fill(0);
        let mut alternating = random;
        alternating[..30].fill(0xf0);

        for eta in [Eta::Two, Eta::Four] {
            for bytes in [
                random,
                rejected_first,
                accepted_first,
                alternating,
                [0x0f; 136],
                [0xff; 136],
                [0; 136],
            ] {
                for start in 0..=256 {
                    let mut expected = [Elem::new(0); 256];
                    let expected_n =
                        rej_bounded_coeffs_reference(&mut expected, start, &bytes, eta);

                    let mut coeffs = [Elem::new(0); 256];
                    let n = rej_bounded_coeffs(&mut coeffs, start, &bytes, eta);

                    assert_eq!(n, expected_n, "start = {start}");
                    assert_eq!(coeffs[start..n], expected[start..n], "start = {start}");
                    assert!(coeffs[..start].iter().all(|x| x.0 == 0), "start = {start}");
                }
            }
        }
    }

    #[test]
    fn expansions_match_single_instances() {
        fn check<K: ArraySize, L: ArraySize, Gamma1: MaskSamplingSize>(eta: Eta) {
            for n in 0..4u8 {
                let rho = [n; 32];
                let a = expand_a::<K, L>(&rho);
                for (r, row) in a.0.iter().enumerate() {
                    for (s, entry) in row.0.iter().enumerate() {
                        assert_eq!(*entry, rej_ntt_poly(&rho, r as u8, s as u8));
                    }
                }

                let rhop = [n; 64];
                let s = expand_s::<K>(&rhop, eta, 300);
                for (r, entry) in s.0.iter().enumerate() {
                    assert_eq!(*entry, rej_bounded_poly(&rhop, eta, 300 + r as u16));
                }

                let y = expand_mask::<L, Gamma1>(&rhop, 65_000);
                for (r, entry) in y.0.iter().enumerate() {
                    let v = expand_mask_xof::<Gamma1>(&rhop, 65_000 + r as u16);
                    assert_eq!(*entry, Gamma1::unpack(&v));
                }
            }
        }

        use crate::{MlDsa44, MlDsa65, MlDsa87, ParameterSet as P};
        check::<<MlDsa44 as P>::K, <MlDsa44 as P>::L, <MlDsa44 as P>::Gamma1>(Eta::Two);
        check::<<MlDsa65 as P>::K, <MlDsa65 as P>::L, <MlDsa65 as P>::Gamma1>(Eta::Four);
        check::<<MlDsa87 as P>::K, <MlDsa87 as P>::L, <MlDsa87 as P>::Gamma1>(Eta::Two);
    }
}
