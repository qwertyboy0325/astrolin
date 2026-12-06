//! Small dense linear algebra for least-squares fits.

/// Solve `a x = b` (n x n, row-major) by Gaussian elimination with partial pivoting.
pub fn solve(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[piv * n + col].abs() < 1e-12 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        for row in col + 1..n {
            let f = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= f * a[col * n + k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row * n + k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row * n + row];
    }
    Some(x)
}

/// Linear least squares via the normal equations; `rows` yields (coefficients, target).
pub fn least_squares(n: usize, rows: impl Iterator<Item = (Vec<f64>, f64)>) -> Option<Vec<f64>> {
    let (mut ata, mut atb) = (vec![0.0; n * n], vec![0.0; n]);
    for (r, t) in rows {
        for i in 0..n {
            atb[i] += r[i] * t;
            for j in 0..n {
                ata[i * n + j] += r[i] * r[j];
            }
        }
    }
    solve(n, &mut ata, &mut atb)
}
