//! Light-pollution removal in linear space: fit a smooth surface to the sky background
//! of each channel and subtract it, leaving the sky at zero.

use crate::fits::RgbImage;
use crate::linalg::least_squares;
use crate::progress::{Job, Stage};
use crate::stats;
use anyhow::{bail, Result};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct BackgroundParams {
    /// Polynomial degree of the surface (1 = plane). Keep it low when nebulosity fills the frame.
    pub degree: usize,
    /// Number of sample boxes along the longer image side.
    pub grid: usize,
    /// Samples brighter than the fit by more than this many sigmas are treated as
    /// nebulosity or stars and dropped.
    pub sigma: f32,
}

impl Default for BackgroundParams {
    fn default() -> Self {
        Self { degree: 2, grid: 24, sigma: 2.5 }
    }
}

/// A fitted polynomial surface for one channel.
#[derive(Clone, Debug)]
pub struct Surface {
    degree: usize,
    coeffs: Vec<f64>,
    width: usize,
    height: usize,
    /// How many of the sample boxes were kept as sky.
    pub samples_used: usize,
    pub samples_total: usize,
}

/// Monomials x^i y^j with i + j <= degree.
fn basis(degree: usize, x: f64, y: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity((degree + 1) * (degree + 2) / 2);
    for total in 0..=degree {
        for j in 0..=total {
            out.push(x.powi((total - j) as i32) * y.powi(j as i32));
        }
    }
    out
}

impl Surface {
    /// Pixel coordinates scaled to [-1, 1] keep the fit well conditioned.
    fn unit(&self, x: usize, y: usize) -> (f64, f64) {
        unit(self.width, self.height, x as f64, y as f64)
    }

    pub fn at(&self, x: usize, y: usize) -> f32 {
        let (u, v) = self.unit(x, y);
        basis(self.degree, u, v).iter().zip(&self.coeffs).map(|(b, c)| b * c).sum::<f64>() as f32
    }
}

fn unit(w: usize, h: usize, x: f64, y: f64) -> (f64, f64) {
    (2.0 * x / (w.max(2) - 1) as f64 - 1.0, 2.0 * y / (h.max(2) - 1) as f64 - 1.0)
}

/// Fit the sky background of one plane.
pub fn fit(plane: &[f32], w: usize, h: usize, p: &BackgroundParams) -> Result<Surface> {
    let terms = (p.degree + 1) * (p.degree + 2) / 2;
    let size = (w.max(h) / p.grid.max(2)).max(8);
    let (nx, ny) = (w / size, h / size);
    // Box medians: robust against the stars inside each box.
    let mut samples: Vec<(f64, f64, f32)> = (0..nx * ny)
        .into_par_iter()
        .filter_map(|i| {
            let (x0, y0) = ((i % nx) * size, (i / nx) * size);
            let step = (size / 32).max(1);
            let mut v = Vec::new();
            for y in (y0..y0 + size).step_by(step) {
                v.extend(plane[y * w + x0..y * w + x0 + size].iter().step_by(step));
            }
            // Exact zeros mark output pixels no frame covered.
            if v.iter().filter(|x| **x == 0.0).count() * 10 > v.len() {
                return None;
            }
            let (ux, uy) = unit(w, h, x0 as f64 + size as f64 / 2.0, y0 as f64 + size as f64 / 2.0);
            Some((ux, uy, stats::median(&mut v)))
        })
        .collect();
    let total = samples.len();
    let mut coeffs = Vec::new();
    for _ in 0..8 {
        if samples.len() < 2 * terms {
            bail!("too few background samples ({}) for a degree-{} surface", samples.len(), p.degree);
        }
        let Some(c) = least_squares(terms, samples.iter().map(|s| (basis(p.degree, s.0, s.1), s.2 as f64))) else {
            bail!("background fit is degenerate");
        };
        coeffs = c;
        let res: Vec<f32> = samples.iter().map(|s| s.2 - basis(p.degree, s.0, s.1).iter().zip(&coeffs).map(|(b, c)| b * c).sum::<f64>() as f32).collect();
        let mut abs: Vec<f32> = res.iter().map(|r| r.abs()).collect();
        let sigma = 1.4826 * stats::median(&mut abs);
        // Signal only ever adds light, so be strict above the fit and lenient below.
        let keep: Vec<bool> = res.iter().map(|&r| r <= p.sigma * sigma && r >= -2.0 * p.sigma * sigma).collect();
        if keep.iter().all(|k| *k) {
            break;
        }
        let mut k = keep.iter();
        samples.retain(|_| *k.next().unwrap());
    }
    Ok(Surface { degree: p.degree, coeffs, width: w, height: h, samples_used: samples.len(), samples_total: total })
}

/// Fit and subtract the background of every channel. Uncovered (exactly zero) pixels stay zero.
pub fn remove(img: &mut RgbImage, p: &BackgroundParams) -> Result<[Surface; 3]> {
    remove_with(img, p, &Job::default())
}

/// [`remove`] with a [`Stage::Background`] report per channel and cancellation between channels.
/// A cancelled call leaves `img` partly corrected.
pub fn remove_with(img: &mut RgbImage, p: &BackgroundParams, job: &Job) -> Result<[Surface; 3]> {
    let (w, h) = (img.width, img.height);
    let mut surfaces = Vec::new();
    job.report(Stage::Background, 0, 3, None);
    for (c, plane) in img.planes.iter_mut().enumerate() {
        job.check()?;
        let s = fit(plane, w, h, p)?;
        plane.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                if *v != 0.0 {
                    *v -= s.at(x, y);
                }
            }
        });
        surfaces.push(s);
        job.report(Stage::Background, c + 1, 3, None);
    }
    Ok(surfaces.try_into().expect("three planes"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn removes_coloured_gradient_but_keeps_nebula_and_stars() {
        let (w, h) = (600, 400);
        let mut img = RgbImage::new(w, h);
        let mut rng = Rng::new(71);
        let stars: Vec<(f64, f64, f64)> = (0..150).map(|_| (rng.uniform() * w as f64, rng.uniform() * h as f64, 200.0 + 3000.0 * rng.uniform())).collect();
        let nebula = |x: f64, y: f64| 40.0 * (-((x - 380.0).powi(2) + (y - 170.0).powi(2)) / (2.0 * 35.0f64.powi(2))).exp();
        for (c, plane) in img.planes.iter_mut().enumerate() {
            let tint = [1.6, 1.0, 0.6][c]; // sodium-orange sky glow
            for y in 0..h {
                for x in 0..w {
                    let (u, v) = (x as f64 / w as f64, y as f64 / h as f64);
                    let sky = tint * (300.0 + 180.0 * u + 90.0 * v + 60.0 * u * v + 50.0 * v * v);
                    let mut s = sky + nebula(x as f64, y as f64);
                    for st in &stars {
                        let d2 = (x as f64 - st.0).powi(2) + (y as f64 - st.1).powi(2);
                        if d2 < 100.0 {
                            s += st.2 * (-d2 / 8.0).exp();
                        }
                    }
                    plane[y * w + x] = (s + 4.0 * rng.gauss()) as f32;
                }
            }
        }
        let surfaces = remove(&mut img, &BackgroundParams::default()).unwrap();
        for (c, plane) in img.planes.iter().enumerate() {
            assert!(surfaces[c].samples_used < surfaces[c].samples_total, "the nebula boxes should have been dropped");
            // Sky is flat and at zero everywhere away from the nebula.
            for (x0, y0) in [(0, 0), (w - 60, 0), (0, h - 60), (w - 60, h - 60), (120, 170)] {
                let mut v: Vec<f32> = (y0..y0 + 60).flat_map(|y| plane[y * w + x0..y * w + x0 + 60].iter().copied()).collect();
                let m = stats::median(&mut v);
                assert!(m.abs() < 1.5, "channel {c} residual sky {m} at ({x0},{y0})");
            }
            // The nebula's peak survives.
            let mut v: Vec<f32> = (165..176).flat_map(|y| plane[y * w + 375..y * w + 386].iter().copied()).collect();
            let peak = stats::median(&mut v);
            assert!(peak > 34.0 && peak < 44.0, "channel {c} nebula peak {peak}");
        }
    }

    #[test]
    fn needs_enough_sky() {
        let img = vec![0f32; 64 * 64]; // nothing but uncovered pixels
        assert!(fit(&img, 64, 64, &BackgroundParams::default()).is_err());
    }
}
