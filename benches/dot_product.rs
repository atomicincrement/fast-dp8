use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use fast_dp8::dot_product_scalar;
#[cfg(target_arch = "x86_64")]
use fast_dp8::dot_product_avx512;

/// Simple LCG — no extra crate needed.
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

fn bench_dot_product(c: &mut Criterion) {
    // Benchmark at several data sizes to show how throughput scales.
    let sizes: &[usize] = &[64, 256, 1024, 4096, 65536];

    let mut group = c.benchmark_group("dot_product");

    for &n in sizes {
        let a = lcg_bytes(n, 0xdeadbeef);
        let b = lcg_bytes(n, 0xcafebabe);

        group.throughput(Throughput::Bytes(n as u64));

        group.bench_with_input(BenchmarkId::new("scalar", n), &n, |bench, _| {
            bench.iter(|| dot_product_scalar(black_box(&a), black_box(&b)))
        });

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            group.bench_with_input(BenchmarkId::new("avx512", n), &n, |bench, _| {
                bench.iter(|| unsafe { dot_product_avx512(black_box(&a), black_box(&b)) })
            });
        }
    }

    group.finish();
}

criterion_group!(benches, bench_dot_product);
criterion_main!(benches);
