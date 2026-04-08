use std::io::{Cursor, Read};
use png::ColorType;
use fast_dp8::fast_dp8;

fn main() {
    // Fetch a small open-source PNG (Rust logo, 32x32)
    let url = "https://www.rust-lang.org/logos/rust-logo-32x32.png";
    let response = ureq::get(url).call().expect("HTTP request failed");
    let mut raw_bytes: Vec<u8> = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut raw_bytes)
        .expect("Failed to read response body");

    // Decode the PNG
    let decoder = png::Decoder::new(Cursor::new(&raw_bytes));
    let mut reader = decoder.read_info().expect("Failed to create PNG reader");
    let mut img_data = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut img_data)
        .expect("Failed to read PNG frame");

    let width = info.width as usize;
    let height = info.height as usize;
    let pixel_count = width * height;

    // Determine bytes per pixel from the color type
    let bytes_per_pixel: usize = match info.color_type {
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        other => panic!("Unsupported color type: {:?}", other),
    };

    // Split interleaved pixel data into SOA red, green, blue byte vectors
    let mut red: Vec<u8> = Vec::with_capacity(pixel_count);
    let mut green: Vec<u8> = Vec::with_capacity(pixel_count);
    let mut blue: Vec<u8> = Vec::with_capacity(pixel_count);

    for pixel in img_data[..pixel_count * bytes_per_pixel].chunks(bytes_per_pixel) {
        match info.color_type {
            ColorType::Rgb | ColorType::Rgba => {
                red.push(pixel[0]);
                green.push(pixel[1]);
                blue.push(pixel[2]);
            }
            ColorType::Grayscale | ColorType::GrayscaleAlpha => {
                // Treat grayscale as equal R, G, B
                red.push(pixel[0]);
                green.push(pixel[0]);
                blue.push(pixel[0]);
            }
            other => panic!("Unsupported color type: {:?}", other),
        }
    }

    println!(
        "Fetched {}x{} image ({:?}, {} bytes per pixel)",
        width, height, info.color_type, bytes_per_pixel
    );
    println!("Red   [{} bytes]: first 10 = {:?}", red.len(),   &red[..red.len().min(10)]);
    println!("Green [{} bytes]: first 10 = {:?}", green.len(), &green[..green.len().min(10)]);
    println!("Blue  [{} bytes]: first 10 = {:?}", blue.len(),  &blue[..blue.len().min(10)]);

    // --- Integer sums and cross-product sums (single pass) ---
    // sum[i]         = Σ ch_i[k]
    // sum_cross[i][j] = Σ ch_i[k] * ch_j[k]
    let n = pixel_count as f64;
    let inv_n = 1.0 / n;
    let inv_nm1 = 1.0 / (n - 1.0);

    let channels: [&[u8]; 3] = [&red, &green, &blue];

    let isum: [u64; 3] = [
        red.iter().map(|&v| v as u64).sum(),
        green.iter().map(|&v| v as u64).sum(),
        blue.iter().map(|&v| v as u64).sum(),
    ];

    let mut sum_cross = [[0u64; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            sum_cross[i][j] = fast_dp8(channels[i], channels[j]);
            sum_cross[j][i] = sum_cross[i][j];
        }
    }

    // --- Mean (f64) ---
    let mean: [f64; 3] = [
        isum[0] as f64 * inv_n,
        isum[1] as f64 * inv_n,
        isum[2] as f64 * inv_n,
    ];
    println!("\nMean RGB: [{:.4}, {:.4}, {:.4}]", mean[0], mean[1], mean[2]);

    // --- 3×3 Covariance matrix via computational formula (unbiased) ---
    // cov[i][j] = (Σ ch_i*ch_j  -  Σch_i * Σch_j / n) / (n - 1)
    let mut cov = [[0f64; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let val = (sum_cross[i][j] as f64 - isum[i] as f64 * isum[j] as f64 * inv_n) * inv_nm1;
            cov[i][j] = val;
            cov[j][i] = val;
        }
    }

    println!("\nCovariance matrix:");
    for row in &cov {
        println!("  [{:10.4}, {:10.4}, {:10.4}]", row[0], row[1], row[2]);
    }

    // --- Power iteration (exponentiation method) for principal eigenvector ---
    // Repeatedly apply: v_new = C * v, then normalise.
    let mat_vec = |m: &[[f64; 3]; 3], v: &[f64; 3]| -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let norm = |v: &[f64; 3]| -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    };

    let mut eigenvec = [1.0f64, 1.0, 1.0];
    let mag = norm(&eigenvec);
    eigenvec = [eigenvec[0] / mag, eigenvec[1] / mag, eigenvec[2] / mag];

    let max_iters = 1000;
    let tolerance = 1e-10;
    let mut eigenvalue = 0f64;

    for _ in 0..max_iters {
        let v_new = mat_vec(&cov, &eigenvec);
        let new_mag = norm(&v_new);
        let next = [v_new[0] / new_mag, v_new[1] / new_mag, v_new[2] / new_mag];

        // Rayleigh quotient: λ ≈ vᵀ C v
        let cv = mat_vec(&cov, &next);
        eigenvalue = next[0] * cv[0] + next[1] * cv[1] + next[2] * cv[2];

        // Convergence: angle between successive unit vectors (1 - |dot| < tol)
        let dot = eigenvec[0] * next[0] + eigenvec[1] * next[1] + eigenvec[2] * next[2];
        eigenvec = next;
        if (1.0 - dot.abs()) < tolerance {
            break;
        }
    }

    println!("\nPrincipal eigenvector (power iteration):");
    println!("  [{:.6}, {:.6}, {:.6}]", eigenvec[0], eigenvec[1], eigenvec[2]);
    println!("  Corresponding eigenvalue (variance along axis): {:.4}", eigenvalue);

    // --- Verification ---
    // 1. Unit vector: |v| should be 1.0
    let v_norm = norm(&eigenvec);
    println!("\nVerification:");
    println!("  |v| = {:.15}  (should be 1.0)", v_norm);
    assert!((v_norm - 1.0).abs() < 1e-12, "eigenvector is not unit length");

    // 2. Eigenvector equation: C·v - λ·v should be ~0
    let cv = mat_vec(&cov, &eigenvec);
    let residual = [
        cv[0] - eigenvalue * eigenvec[0],
        cv[1] - eigenvalue * eigenvec[1],
        cv[2] - eigenvalue * eigenvec[2],
    ];
    let residual_norm = norm(&residual);
    // At convergence (1 - |dot| < tol), step size ≈ sqrt(2*tol).
    // Residual upper bound ≈ eigenvalue * sqrt(2*tol) / (1 - λ₂/λ₁).
    // With tol=1e-10 and eigenvalue≈695 this gives ~0.01; allow 10× margin.
    let residual_bound = eigenvalue * (2.0 * tolerance).sqrt() * 10.0;
    println!("  ‖C·v - λ·v‖ = {:.2e}  (bound: {:.2e})", residual_norm, residual_bound);
    assert!(residual_norm < residual_bound,
        "eigenvector residual {:.2e} exceeds bound {:.2e}", residual_norm, residual_bound);

    // 3. Covariance diagonal = variance = (Σx² - n·mean²) / (n-1)
    let names = ["R", "G", "B"];
    println!("  Diagonal cross-check (cov[i][i] vs direct variance):");
    for i in 0..3 {
        let direct_var = (sum_cross[i][i] as f64 - n * mean[i] * mean[i]) * inv_nm1;
        println!("    {}: cov={:.6}  direct={:.6}  diff={:.2e}",
            names[i], cov[i][i], direct_var, (cov[i][i] - direct_var).abs());
    }

    // 4. Mean cross-check: naive f64 accumulation
    let naive_mean: [f64; 3] = [
        channels[0].iter().map(|&v| v as f64).sum::<f64>() * inv_n,
        channels[1].iter().map(|&v| v as f64).sum::<f64>() * inv_n,
        channels[2].iter().map(|&v| v as f64).sum::<f64>() * inv_n,
    ];
    println!("  Mean cross-check (integer path vs f64 accumulation):");
    for i in 0..3 {
        println!("    {}: integer={:.10}  f64={:.10}  diff={:.2e}",
            names[i], mean[i], naive_mean[i], (mean[i] - naive_mean[i]).abs());
    }
}
