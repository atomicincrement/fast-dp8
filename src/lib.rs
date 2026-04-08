pub fn dot_product_scalar(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x as u64 * y as u64).sum()
}

/// AVX-512 dot product of two byte slices → u64.
///
/// Strategy (per 64-byte chunk):
///   1. Load 64 × u8 from each slice into a ZMM register.
///   2. Split into two halves of 32 bytes; zero-widen each half u8 → u16
///      with `_mm512_cvtepu8_epi16` (32 u16s per __m512i).
///   3. Multiply with `_mm512_mullo_epi16` – safe because 255×255 = 65 025 < 65 536.
///   4. Zero-widen the 32 u16 products to 16 × u32 (two calls to
///      `_mm512_cvtepu16_epi32` on the lo/hi 256-bit halves) and accumulate.
///   5. The 16-lane u32 accumulator is widened to u64 and reduced.
///      The mask handles both full 64-byte chunks and the tail in a single loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn dot_product_avx512(a: &[u8], b: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let n = a.len();
    let mut i = 0;

    unsafe {
        // Each u32 lane accumulates at most 4 * 255^2 = 260,100 per 64-byte chunk.
        // A u32 saturates after ~16,513 chunks, so flush every 16,384 chunks (1 MiB)
        // into a u64 accumulator.
        const FLUSH_BYTES: usize = 16384 * 64; // 1 MiB

        let mut total = _mm512_setzero_si512(); // eight u64 lanes

        while i < n {
            let batch_end = (i + FLUSH_BYTES).min(n);
            let mut acc = _mm512_setzero_si512(); // sixteen u32 lanes

            while i < batch_end {
                let chunk = (batch_end - i).min(64);
                let mask: u64 = u64::MAX >> (64 - chunk);

                let va = _mm512_maskz_loadu_epi8(mask, a.as_ptr().add(i) as *const i8);
                let vb = _mm512_maskz_loadu_epi8(mask, b.as_ptr().add(i) as *const i8);

                let va_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(va));
                let vb_lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vb));
                let prod_lo = _mm512_mullo_epi16(va_lo, vb_lo);

                let va_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(va, 1));
                let vb_hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(vb, 1));
                let prod_hi = _mm512_mullo_epi16(va_hi, vb_hi);

                acc = _mm512_add_epi32(acc, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(prod_lo)));
                acc = _mm512_add_epi32(acc, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(prod_lo, 1)));
                acc = _mm512_add_epi32(acc, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(prod_hi)));
                acc = _mm512_add_epi32(acc, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(prod_hi, 1)));

                i += chunk;
            }

            // Widen the sixteen u32 lanes to eight u64 lanes and fold into total.
            let acc_lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(acc));
            let acc_hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(acc, 1));
            total = _mm512_add_epi64(total, acc_lo);
            total = _mm512_add_epi64(total, acc_hi);
        }

        _mm512_reduce_add_epi64(total) as u64
    }
}

/// Returns the dot product of two `u8` slices as a `u64`, automatically
/// selecting the fastest available implementation at runtime.
///
/// On x86-64 with AVX-512F + AVX-512BW, delegates to [`dot_product_avx512`].
/// On all other targets, falls back to [`dot_product_scalar`].
///
/// The CPU feature check is performed on every call; obtain a function pointer
/// via `fast_dp8 as fn(&[u8],&[u8])->u64` and store it if you need to call
/// this in a tight loop without repeated CPUID overhead.
pub fn fast_dp8(a: &[u8], b: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        return unsafe { dot_product_avx512(a, b) };
    }
    dot_product_scalar(a, b)
}


mod tests {
    #![allow(dead_code)]
    use super::*;

    /// Simple LCG — deterministic pseudo-random bytes without an extra crate.
    fn lcg_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect()
    }

    fn avx512_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Run scalar, optionally run AVX-512, assert they agree, return the scalar result.
    fn check(a: &[u8], b: &[u8]) -> u64 {
        let scalar = dot_product_scalar(a, b);
        #[cfg(target_arch = "x86_64")]
        if avx512_available() {
            let simd = unsafe { dot_product_avx512(a, b) };
            assert_eq!(
                simd, scalar,
                "avx512 ({simd}) != scalar ({scalar}) for len={}",
                a.len()
            );
        }
        scalar
    }

    #[test]
    fn all_zeros() {
        let z = vec![0u8; 200];
        assert_eq!(check(&z, &z), 0);
    }

    #[test]
    fn all_ones() {
        let o = vec![1u8; 200];
        assert_eq!(check(&o, &o), 200);
    }

    #[test]
    fn all_max() {
        let m = vec![255u8; 200];
        assert_eq!(check(&m, &m), 255 * 255 * 200);
    }

    #[test]
    fn empty() {
        assert_eq!(check(&[], &[]), 0);
    }

    #[test]
    fn short_lengths() {
        for &len in &[1usize, 7, 32, 63] {
            let a = lcg_bytes(len, 0xdead);
            let b = lcg_bytes(len, 0xbeef);
            check(&a, &b);
        }
    }

    #[test]
    fn exactly_64() {
        let a = lcg_bytes(64, 1);
        let b = lcg_bytes(64, 2);
        check(&a, &b);
    }

    #[test]
    fn multiple_chunks_no_tail() {
        let a = lcg_bytes(512, 10);
        let b = lcg_bytes(512, 20);
        check(&a, &b);
    }

    #[test]
    fn multiple_chunks_with_tail() {
        for &tail in &[1usize, 17, 63] {
            let len = 256 + tail;
            let a = lcg_bytes(len, 42);
            let b = lcg_bytes(len, 99);
            check(&a, &b);
        }
    }

    #[test]
    fn dot_with_ones_equals_sum() {
        let a = lcg_bytes(300, 0xcafe);
        let ones = vec![1u8; 300];
        let expected: u64 = a.iter().map(|&x| x as u64).sum();
        assert_eq!(check(&a, &ones), expected);
    }

    /// Hand-computed: 1*5 + 2*6 + 3*7 + 4*8 = 70
    #[test]
    fn known_value() {
        let a = [1u8, 2, 3, 4];
        let b = [5u8, 6, 7, 8];
        assert_eq!(check(&a, &b), 70);
    }
}
