# fast-dp8

A Rust workspace exploring integer-arithmetic statistics on image pixel data, with
a hand-written AVX-512 dot-product kernel as the inner loop.

---

## Dot-product functions

### `fast_dp8(a: &[u8], b: &[u8]) -> u64`

The preferred entry point. Dispatches at runtime to the fastest available
implementation:

* On **x86-64 with AVX-512F + AVX-512BW** → [`dot_product_avx512`]
* Everywhere else → [`dot_product_scalar`]

```rust
use fast_dp8::fast_dp8;

let result = fast_dp8(&channel_a, &channel_b);
```

### `dot_product_scalar(a: &[u8], b: &[u8]) -> u64`

Pure Rust, portable scalar implementation.  Iterates both slices together,
widens each `u8` pair to `u64`, multiplies, and sums:

```rust
a.iter().zip(b.iter()).map(|(&x, &y)| x as u64 * y as u64).sum()
```

No SIMD required; the compiler auto-vectorises this to SSE2/AVX2 where
available, though without the width advantages of explicit AVX-512 code.

---

### `dot_product_avx512(a: &[u8], b: &[u8]) -> u64` *(x86-64, requires AVX-512F + AVX-512BW)*

Explicit AVX-512 implementation using 512-bit ZMM registers.
Gated behind `#[target_feature(enable = "avx512f,avx512bw")]` and guarded at
the call site with `is_x86_feature_detected!`.

#### Algorithm (per loop iteration)

| Step | Intrinsic | Effect |
|------|-----------|--------|
| Compute mask | `u64::MAX >> (64 - chunk)` | All 64 bits set for a full chunk; low `tail` bits set for the last partial chunk |
| Masked load | `_mm512_maskz_loadu_epi8(mask, ptr)` | Load up to 64 × u8, zeroing lanes outside the mask — eliminates a scalar tail loop |
| Widen lo half u8→u16 | `_mm512_cvtepu8_epi16(castsi512_si256(v))` | 32 × u16 in a ZMM |
| Widen hi half u8→u16 | `_mm512_cvtepu8_epi16(extracti64x4_epi64(v, 1))` | 32 × u16 in a ZMM |
| Multiply | `_mm512_mullo_epi16` | 32 × u16 products; safe because 255 × 255 = 65 025 < 65 536 |
| Widen products u16→u32 | `_mm512_cvtepu16_epi32` (×2 per half) | Avoids u16 accumulator overflow |
| Accumulate | `_mm512_add_epi32` | 16-lane u32 running sum |

After the loop, the 16-lane u32 accumulator is split into two 8-lane halves,
widened to u64 via `_mm512_cvtepu32_epi64`, added, and collapsed to a scalar
with `_mm512_reduce_add_epi64`.

The mask formula `u64::MAX >> (64 - chunk)` works uniformly for both full
chunks (mask = `0xFFFF_FFFF_FFFF_FFFF`) and the tail (low `tail` bits set),
so there is **no separate tail branch or scalar loop**.


The CPUID check (`is_x86_feature_detected!`) is performed on every call.  If
you are driving `fast_dp8` in a tight loop, cache a function pointer once to
skip repeated CPUID overhead:

```rust
let dp = fast_dp8 as fn(&[u8], &[u8]) -> u64;
for (a, b) in pairs {
    total += dp(a, b);
}
```

---

## Example — PCA on an image

```
cargo run --example pca
```

`examples/pca.rs` fetches the 32×32 Rust logo PNG over HTTPS, decodes it into
structure-of-arrays RGB byte vectors, then:

1. Computes **channel means** from integer sums (one `u64` accumulator per
   channel, converted to `f64` once at the end).
2. Builds the **3×3 covariance matrix** using the computational identity

$$\text{cov}(i,j) = \frac{\displaystyle\sum x_i x_j - \dfrac{\sum x_i \cdot \sum x_j}{n}}{n-1}$$

   The cross-product sums $\sum x_i x_j$ are computed by `fast_dp8`.

3. Finds the **principal eigenvector** by power iteration (exponentiation
   method), converging when $1 - |\mathbf{v}_k \cdot \mathbf{v}_{k+1}| < 10^{-10}$.

Sample output (32×32 Rust logo, RGBA):

```
Mean RGB: [102.9053, 73.9248, 56.0850]

Covariance matrix:
  [  616.7095,   207.6654,   -43.3585]
  [  207.6654,   142.4763,    81.3876]
  [  -43.3585,    81.3876,   134.8442]

Principal eigenvector (power iteration):
  [0.936909, 0.348891, -0.021825]
  Corresponding eigenvalue (variance along axis): 695.0507
```

The principal axis points almost entirely along red, consistent with the
logo's orange/red palette.

---

## Benchmarks

Measured with [Criterion](https://github.com/bheisler/criterion.rs) on an
AMD/Intel x86-64 host with AVX-512F + AVX-512BW (`cargo bench`).

```
dot_product/scalar/64     time:  9.93 ns   thrpt:   6.00 GiB/s
dot_product/avx512/64     time:  2.59 ns   thrpt:  23.02 GiB/s   (3.8×)

dot_product/scalar/256    time: 39.87 ns   thrpt:   5.98 GiB/s
dot_product/avx512/256    time:  7.08 ns   thrpt:  33.69 GiB/s   (5.6×)

dot_product/scalar/1024   time: 168.0 ns   thrpt:   5.68 GiB/s
dot_product/avx512/1024   time: 26.29 ns   thrpt:  36.27 GiB/s   (6.4×)

dot_product/scalar/4096   time: 655.3 ns   thrpt:   5.82 GiB/s
dot_product/avx512/4096   time: 104.7 ns   thrpt:  36.44 GiB/s   (6.3×)

dot_product/scalar/65536  time: 10.40 µs   thrpt:   5.87 GiB/s
dot_product/avx512/65536  time:  1.763 µs  thrpt:  34.62 GiB/s   (5.9×)
```

The AVX-512 path sustains **~34–36 GiB/s** from 256 B upward — roughly
**6× faster** than scalar — by processing 64 bytes per iteration with a single
masked ZMM load, zero-widen, multiply, and accumulate.

Run the benchmarks yourself:

```
cargo bench
```

HTML reports are written to `target/criterion/`.

---

## Project layout

```
src/
  lib.rs          — dot_product_scalar, dot_product_avx512, fast_dp8, unit tests
  main.rs         — minimal stub (see examples/)
examples/
  pca.rs          — full PCA worked example
benches/
  dot_product.rs  — Criterion scalar vs AVX-512 benchmark
```
