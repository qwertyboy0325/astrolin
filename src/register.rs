//! Star-pattern registration: triangle invariants find the correspondence, then a
//! least-squares affine or homography is refined over every matched star.

use crate::detect::Star;
use anyhow::{bail, Result};

/// Number of brightest stars used to build triangles.
const TRIANGLE_STARS: usize = 45;
/// Tolerance on the triangle side ratios.
const RATIO_TOL: f64 = 0.003;
/// All frames come from the same optics, so matching triangles must have the same size.
const SCALE_TOL: f64 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Affine,
    Homography,
}

/// 3x3 projective matrix (row-major) mapping source-frame pixels to reference-frame pixels.
#[derive(Clone, Copy, Debug)]
pub struct Transform(pub [f64; 9]);

impl Transform {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.0;
        let w = m[6] * x + m[7] * y + m[8];
        ((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w)
    }

    /// The inverse mapping (reference pixels to source pixels).
    pub fn inverse(&self) -> Self {
        let m = &self.0;
        let c = [
            m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
            m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
            m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3],
        ];
        let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
        Self(c.map(|v| v / det))
    }

    fn mul(&self, o: &Self) -> Self {
        let mut r = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                r[i * 3 + j] = (0..3).map(|k| self.0[i * 3 + k] * o.0[k * 3 + j]).sum();
            }
        }
        Self(r)
    }
}

#[derive(Clone, Debug)]
pub struct Registration {
    pub transform: Transform,
    /// Number of stars matched between the two frames.
    pub matched: usize,
    /// RMS residual of the matched stars, in reference pixels.
    pub rms: f64,
}

/// Solve `a x = b` (n x n, row-major) by Gaussian elimination with partial pivoting.
fn solve(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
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
fn least_squares(n: usize, rows: impl Iterator<Item = (Vec<f64>, f64)>) -> Option<Vec<f64>> {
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

type Pt = (f64, f64);

/// Similarity that moves the centroid to the origin and scales to unit RMS radius
/// (Hartley normalisation), with its inverse. Keeps the normal equations well conditioned.
fn normaliser(p: &[Pt]) -> (Transform, Transform) {
    let n = p.len() as f64;
    let (cx, cy) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let s = (p.iter().map(|q| (q.0 - cx).powi(2) + (q.1 - cy).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    (
        Transform([1.0 / s, 0.0, -cx / s, 0.0, 1.0 / s, -cy / s, 0.0, 0.0, 1.0]),
        Transform([s, 0.0, cx, 0.0, s, cy, 0.0, 0.0, 1.0]),
    )
}

/// Least-squares transform taking `src[i]` to `dst[i]`.
pub fn fit(model: Model, src: &[Pt], dst: &[Pt]) -> Option<Transform> {
    let need = if model == Model::Affine { 3 } else { 4 };
    if src.len() < need || src.len() != dst.len() {
        return None;
    }
    let (ns, _) = normaliser(src);
    let (nd, nd_inv) = normaliser(dst);
    let s: Vec<Pt> = src.iter().map(|p| ns.apply(p.0, p.1)).collect();
    let d: Vec<Pt> = dst.iter().map(|p| nd.apply(p.0, p.1)).collect();
    let core = match model {
        Model::Affine => {
            let ax = least_squares(3, s.iter().zip(&d).map(|(p, q)| (vec![p.0, p.1, 1.0], q.0)))?;
            let ay = least_squares(3, s.iter().zip(&d).map(|(p, q)| (vec![p.0, p.1, 1.0], q.1)))?;
            Transform([ax[0], ax[1], ax[2], ay[0], ay[1], ay[2], 0.0, 0.0, 1.0])
        }
        Model::Homography => {
            let rows = s.iter().zip(&d).flat_map(|(p, q)| {
                [
                    (vec![p.0, p.1, 1.0, 0.0, 0.0, 0.0, -q.0 * p.0, -q.0 * p.1], q.0),
                    (vec![0.0, 0.0, 0.0, p.0, p.1, 1.0, -q.1 * p.0, -q.1 * p.1], q.1),
                ]
            });
            let h = least_squares(8, rows)?;
            Transform([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0])
        }
    };
    let mut t = nd_inv.mul(&core).mul(&ns);
    let w = t.0[8];
    t.0.iter_mut().for_each(|v| *v /= w);
    Some(t)
}

struct Triangle {
    /// Side ratios b/a and c/a with a >= b >= c: invariant to shift, rotation and scale.
    r1: f64,
    r2: f64,
    longest: f64,
    /// Vertices opposite sides a, b, c, which fixes the vertex correspondence.
    v: [usize; 3],
}

fn triangles(p: &[Pt]) -> Vec<Triangle> {
    let d = |i: usize, j: usize| (p[i].0 - p[j].0).hypot(p[i].1 - p[j].1);
    let mut out = Vec::new();
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            for k in j + 1..p.len() {
                let mut sides = [(d(j, k), i), (d(i, k), j), (d(i, j), k)];
                sides.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let (a, b, c) = (sides[0].0, sides[1].0, sides[2].0);
                // Near-isosceles triangles have an ambiguous vertex order; slivers are noisy.
                if a < 20.0 || b / a > 0.95 || c / b > 0.95 || c / a < 0.2 {
                    continue;
                }
                out.push(Triangle { r1: b / a, r2: c / a, longest: a, v: [sides[0].1, sides[1].1, sides[2].1] });
            }
        }
    }
    out
}

/// Candidate star pairs (reference index, source index) voted for by matching triangles.
fn vote(reference: &[Pt], source: &[Pt]) -> Vec<(usize, usize)> {
    let mut tr = triangles(reference);
    let ts = triangles(source);
    tr.sort_unstable_by(|a, b| a.r1.total_cmp(&b.r1));
    let (nr, ns) = (reference.len(), source.len());
    let mut votes = vec![0u32; nr * ns];
    for t in &ts {
        let start = tr.partition_point(|x| x.r1 < t.r1 - RATIO_TOL);
        for x in tr[start..].iter().take_while(|x| x.r1 <= t.r1 + RATIO_TOL) {
            if (x.r2 - t.r2).abs() <= RATIO_TOL && (x.longest / t.longest - 1.0).abs() <= SCALE_TOL {
                for k in 0..3 {
                    votes[x.v[k] * ns + t.v[k]] += 1;
                }
            }
        }
    }
    let top = votes.iter().copied().max().unwrap_or(0);
    let floor = (top / 4).max(3);
    let mut pairs = Vec::new();
    for r in 0..nr {
        let Some(s) = (0..ns).max_by_key(|&s| votes[r * ns + s]) else { continue };
        let v = votes[r * ns + s];
        // Keep mutual best matches with solid support.
        if v >= floor && (0..nr).all(|o| o == r || votes[o * ns + s] < v) {
            pairs.push((r, s));
        }
    }
    pairs
}

fn residuals(t: &Transform, src: &[Pt], dst: &[Pt]) -> Vec<f64> {
    src.iter().zip(dst).map(|(s, d)| { let p = t.apply(s.0, s.1); (p.0 - d.0).hypot(p.1 - d.1) }).collect()
}

/// Register `source` onto `reference`. Both lists must be sorted by decreasing flux.
pub fn register(reference: &[Star], source: &[Star], model: Model) -> Result<Registration> {
    let pr: Vec<Pt> = reference.iter().map(|s| (s.x, s.y)).collect();
    let ps: Vec<Pt> = source.iter().map(|s| (s.x, s.y)).collect();
    let pairs = vote(&pr[..pr.len().min(TRIANGLE_STARS)], &ps[..ps.len().min(TRIANGLE_STARS)]);
    if pairs.len() < 5 {
        bail!("no star pattern in common (only {} candidate pairs)", pairs.len());
    }

    // Robust initial affine from the voted pairs: drop the worst outliers and refit.
    let mut src: Vec<Pt> = pairs.iter().map(|&(_, s)| ps[s]).collect();
    let mut dst: Vec<Pt> = pairs.iter().map(|&(r, _)| pr[r]).collect();
    let mut t = Transform::IDENTITY;
    for _ in 0..8 {
        let Some(fitted) = fit(Model::Affine, &src, &dst) else { bail!("degenerate star geometry") };
        t = fitted;
        let res = residuals(&t, &src, &dst);
        let mut sorted = res.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let limit = (3.0 * sorted[sorted.len() / 2]).max(1.0);
        if res.iter().all(|&r| r <= limit) {
            break;
        }
        let keep: Vec<bool> = res.iter().map(|&r| r <= limit).collect();
        let filter = |v: &[Pt]| v.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| *p).collect::<Vec<_>>();
        (src, dst) = (filter(&src), filter(&dst));
        if src.len() < 4 {
            bail!("star matches are inconsistent");
        }
    }

    // Extend to every detected star by nearest neighbour under the current transform.
    let mut rms = f64::NAN;
    for tol in [3.0, 1.5, 1.0, 1.0] {
        let mut best: Vec<Option<(usize, f64)>> = vec![None; pr.len()]; // per reference star
        for (si, s) in ps.iter().enumerate() {
            let p = t.apply(s.0, s.1);
            let near = pr.iter().enumerate().map(|(ri, r)| (ri, (p.0 - r.0).hypot(p.1 - r.1))).min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((ri, d)) = near {
                if d <= tol && best[ri].is_none_or(|(_, bd)| d < bd) {
                    best[ri] = Some((si, d));
                }
            }
        }
        src = best.iter().flatten().map(|&(si, _)| ps[si]).collect();
        dst = best.iter().enumerate().filter(|(_, b)| b.is_some()).map(|(ri, _)| pr[ri]).collect();
        if src.len() < 5 {
            bail!("too few matched stars ({})", src.len());
        }
        // A homography has 8 free parameters; fall back to affine on thin evidence.
        let m = if model == Model::Homography && src.len() >= 12 { Model::Homography } else { Model::Affine };
        let Some(fitted) = fit(m, &src, &dst) else { bail!("degenerate star geometry") };
        t = fitted;
        let res = residuals(&t, &src, &dst);
        rms = (res.iter().map(|r| r * r).sum::<f64>() / res.len() as f64).sqrt();
    }
    Ok(Registration { transform: t, matched: src.len(), rms })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::{detect, DetectParams};
    use crate::synth::{Shot, StarField};

    /// RMS error of the recovered transform against the truth, over the whole frame.
    fn truth_error(field: &StarField, shot: &Shot, t: &Transform) -> f64 {
        let mut sum = 0.0;
        let mut n = 0;
        for gy in 0..7 {
            for gx in 0..9 {
                let (x, y) = (gx as f64 * field.width as f64 / 8.0, gy as f64 * field.height as f64 / 6.0);
                let (fx, fy) = field.project(shot, x, y);
                let (rx, ry) = t.apply(fx, fy);
                sum += (rx - x).powi(2) + (ry - y).powi(2);
                n += 1;
            }
        }
        (sum / n as f64).sqrt()
    }

    fn check(shot: Shot, model: Model) {
        let field = StarField::new(1000, 700, 200, 31);
        let p = DetectParams::default();
        let reference = detect(&field.render(&Shot::default()), &p);
        let source = detect(&field.render(&shot), &p);
        let reg = register(&reference.stars, &source.stars, model).unwrap();
        assert!(reg.matched >= 40, "matched {}", reg.matched);
        assert!(reg.rms < 0.25, "rms {}", reg.rms);
        let err = truth_error(&field, &shot, &reg.transform);
        assert!(err < 0.1, "{shot:?}: transform off by {err} px");
    }

    #[test]
    fn recovers_dither_and_field_rotation() {
        check(Shot { dx: 37.3, dy: -12.8, rot_deg: 0.4, seed: 5, ..Shot::default() }, Model::Affine);
        check(Shot { dx: -8.6, dy: 21.1, rot_deg: -0.2, seed: 6, ..Shot::default() }, Model::Homography);
    }

    #[test]
    fn recovers_meridian_flip() {
        check(Shot { dx: 5.2, dy: 3.7, rot_deg: 180.3, seed: 7, ..Shot::default() }, Model::Affine);
    }

    #[test]
    fn unrelated_fields_do_not_register() {
        let p = DetectParams::default();
        let a = detect(&StarField::new(1000, 700, 200, 41).render(&Shot::default()), &p);
        let b = detect(&StarField::new(1000, 700, 200, 42).render(&Shot::default()), &p);
        assert!(register(&a.stars, &b.stars, Model::Affine).is_err());
    }

    #[test]
    fn fit_reproduces_exact_transforms() {
        let src: Vec<Pt> = (0..20).map(|i| ((i * 37 % 100) as f64 * 40.0, (i * 53 % 100) as f64 * 30.0)).collect();
        let truth = Transform([0.99, -0.02, 14.0, 0.02, 1.01, -9.0, 1e-6, -2e-6, 1.0]);
        let dst: Vec<Pt> = src.iter().map(|p| truth.apply(p.0, p.1)).collect();
        let t = fit(Model::Homography, &src, &dst).unwrap();
        for (a, b) in t.0.iter().zip(&truth.0) {
            assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{t:?}");
        }
    }
}
