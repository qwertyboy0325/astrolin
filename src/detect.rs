//! Star detection and shape measurement on a half-resolution luminance image.
//!
//! Each 2x2 Bayer cell is averaged into one "superpixel", which avoids demosaicing
//! and gives a colour-neutral image. Reported coordinates and FWHM are in full-resolution
//! pixels (pixel centres at integer coordinates).

use crate::{stats, CfaFrame};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct DetectParams {
    /// Detection threshold in units of the local background sigma.
    pub threshold: f32,
    /// Keep at most this many stars (brightest first).
    pub max_stars: usize,
    /// Background mesh tile size in superpixels.
    pub tile: usize,
}

impl Default for DetectParams {
    fn default() -> Self {
        Self { threshold: 5.0, max_stars: 2000, tile: 64 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Star {
    /// Centroid in full-resolution pixels.
    pub x: f64,
    pub y: f64,
    /// Total background-subtracted flux (superpixel ADU).
    pub flux: f64,
    /// Full width at half maximum in full-resolution pixels (mean of both axes).
    pub fwhm: f64,
    /// `sqrt(1 - b²/a²)`: 0 for a round star, towards 1 when trailed.
    pub ecc: f64,
}

#[derive(Clone, Debug)]
pub struct Detection {
    /// Stars sorted by decreasing flux.
    pub stars: Vec<Star>,
    /// Number of peaks above the threshold before the `max_stars` cap. Unlike
    /// `stars.len()` this keeps falling when cloud dims a rich field.
    pub candidates: usize,
    /// Typical background level and noise of the luminance image.
    pub background: f32,
    pub noise: f32,
}

struct Luma {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

fn superpixel(f: &CfaFrame) -> Luma {
    let (w, h) = (f.width / 2, f.height / 2);
    let mut data = vec![0f32; w * h];
    data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        let (a, b) = (&f.data[2 * y * f.width..], &f.data[(2 * y + 1) * f.width..]);
        for (x, v) in row.iter_mut().enumerate() {
            *v = 0.25 * (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]);
        }
    });
    Luma { w, h, data }
}

/// Coarse mesh of per-tile median and MAD sigma, bilinearly interpolated.
struct Background {
    nx: usize,
    ny: usize,
    tile: usize,
    med: Vec<f32>,
    sig: Vec<f32>,
}

impl Background {
    fn estimate(l: &Luma, tile: usize) -> Self {
        let tile = tile.max(8);
        let (nx, ny) = (l.w.div_ceil(tile).max(1), l.h.div_ceil(tile).max(1));
        let cells: Vec<(f32, f32)> = (0..nx * ny)
            .into_par_iter()
            .map(|i| {
                let (tx, ty) = (i % nx, i / nx);
                let mut v = Vec::with_capacity(tile * tile);
                for y in ty * tile..((ty + 1) * tile).min(l.h) {
                    v.extend_from_slice(&l.data[y * l.w + tx * tile..y * l.w + ((tx + 1) * tile).min(l.w)]);
                }
                let m = stats::median(&mut v);
                v.iter_mut().for_each(|x| *x = (*x - m).abs());
                (m, 1.4826 * stats::median(&mut v))
            })
            .collect();
        Self { nx, ny, tile, med: cells.iter().map(|c| c.0).collect(), sig: cells.iter().map(|c| c.1).collect() }
    }

    /// Interpolated (background, sigma) at a superpixel.
    fn at(&self, x: usize, y: usize) -> (f32, f32) {
        let gx = ((x as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let gy = ((y as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.ny - 1) as f32);
        let (x0, y0) = (gx as usize, gy as usize);
        let (x1, y1) = ((x0 + 1).min(self.nx - 1), (y0 + 1).min(self.ny - 1));
        let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
        let lerp = |v: &[f32]| {
            let top = v[y0 * self.nx + x0] * (1.0 - fx) + v[y0 * self.nx + x1] * fx;
            let bot = v[y1 * self.nx + x0] * (1.0 - fx) + v[y1 * self.nx + x1] * fx;
            top * (1.0 - fy) + bot * fy
        };
        (lerp(&self.med), lerp(&self.sig))
    }
}

/// Noise reduction factor of the 3x3 binomial kernel: sqrt(sum of squared weights).
const SMOOTH_NOISE: f32 = 0.375;
/// Half-size of the measurement window in superpixels.
const WINDOW: i64 = 10;

/// Adaptive Gaussian-weighted moments: the weight is iterated until it matches the
/// object, which gives an unbiased centroid and covariance even at low signal-to-noise.
/// Returns (cx, cy, flux, major variance, minor variance) in superpixel units.
fn measure(sub: &[f32], w: usize, h: usize, px: usize, py: usize) -> Option<(f64, f64, f64, f64, f64)> {
    let (mut cx, mut cy) = (px as f64, py as f64);
    let (mut vxx, mut vyy, mut vxy) = (2.0f64, 2.0f64, 0.0f64);
    let (x_lo, x_hi) = ((px as i64 - WINDOW).max(0) as usize, ((px as i64 + WINDOW) as usize).min(w - 1));
    let (y_lo, y_hi) = ((py as i64 - WINDOW).max(0) as usize, ((py as i64 + WINDOW) as usize).min(h - 1));
    let max_var = (WINDOW as f64 / 2.5).powi(2);
    let mut flux = 0.0;
    let mut converged = false;
    for _ in 0..40 {
        let det = vxx * vyy - vxy * vxy;
        if det <= 1e-6 {
            return None;
        }
        let (ixx, iyy, ixy) = (vyy / det, vxx / det, -vxy / det);
        let (mut s0, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for y in y_lo..=y_hi {
            let dy = y as f64 - cy;
            for x in x_lo..=x_hi {
                let dx = x as f64 - cx;
                let q = ixx * dx * dx + 2.0 * ixy * dx * dy + iyy * dy * dy;
                if q > 25.0 {
                    continue;
                }
                let wi = (-0.5 * q).exp() * sub[y * w + x] as f64;
                s0 += wi;
                sx += wi * dx;
                sy += wi * dy;
                sxx += wi * dx * dx;
                syy += wi * dy * dy;
                sxy += wi * dx * dy;
            }
        }
        if s0 <= 0.0 {
            return None;
        }
        let (mx, my) = (sx / s0, sy / s0);
        let (mxx, myy, mxy) = (sxx / s0 - mx * mx, syy / s0 - my * my, sxy / s0 - mx * my);
        let dm = mxx * myy - mxy * mxy;
        if dm <= 1e-9 {
            return None;
        }
        // The measured covariance is the "product" of object and weight:
        // inv(object) = inv(measured) - inv(weight).
        let (jxx, jyy, jxy) = (myy / dm - ixx, mxx / dm - iyy, -mxy / dm - ixy);
        let dj = jxx * jyy - jxy * jxy;
        if dj <= 1e-9 || jxx <= 0.0 {
            return None;
        }
        let (nxx, nyy, nxy) = (jyy / dj, jxx / dj, -jxy / dj);
        if nxx > max_var || nyy > max_var {
            return None;
        }
        // With a matched weight the weighted centroid moves half way to the true one.
        let (sx2, sy2) = ((2.0 * mx).clamp(-1.0, 1.0), (2.0 * my).clamp(-1.0, 1.0));
        let change = sx2.abs() + sy2.abs() + (nxx - vxx).abs() + (nyy - vyy).abs() + (nxy - vxy).abs();
        cx += sx2;
        cy += sy2;
        (vxx, vyy, vxy) = (0.5 * (vxx + nxx), 0.5 * (vyy + nyy), 0.5 * (vxy + nxy));
        flux = 2.0 * s0;
        if (cx - px as f64).abs() > 3.0 || (cy - py as f64).abs() > 3.0 {
            return None; // drifted onto a neighbour
        }
        if change < 1e-3 {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    let (half_tr, det) = (0.5 * (vxx + vyy), vxx * vyy - vxy * vxy);
    let disc = (half_tr * half_tr - det).max(0.0).sqrt();
    let (l1, l2) = (half_tr + disc, half_tr - disc);
    // Anything this compact is a hot pixel or cosmic ray, not a star.
    if l2 < 0.15 {
        return None;
    }
    Some((cx, cy, flux, l1, l2))
}

pub fn detect(f: &CfaFrame, p: &DetectParams) -> Detection {
    let lum = superpixel(f);
    let (w, h) = (lum.w, lum.h);
    if w < 16 || h < 16 {
        return Detection { stars: Vec::new(), candidates: 0, background: 0.0, noise: 0.0 };
    }
    let bg = Background::estimate(&lum, p.tile);
    let background = stats::median(&mut bg.med.clone());
    let noise = stats::median(&mut bg.sig.clone());
    let min_sigma = bg.sig.iter().copied().fold(f32::INFINITY, f32::min).max(1e-6);

    let mut sub = vec![0f32; w * h];
    sub.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = lum.data[y * w + x] - bg.at(x, y).0;
        }
    });

    // Separable 3x3 binomial smoothing to suppress single-pixel noise peaks.
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &sub[y * w..(y + 1) * w];
        for x in 1..w - 1 {
            row[x] = 0.25 * s[x - 1] + 0.5 * s[x] + 0.25 * s[x + 1];
        }
    });
    let mut sm = vec![0f32; w * h];
    sm.par_chunks_mut(w).enumerate().skip(1).take(h - 2).for_each(|(y, row)| {
        for x in 0..w {
            row[x] = 0.25 * tmp[(y - 1) * w + x] + 0.5 * tmp[y * w + x] + 0.25 * tmp[(y + 1) * w + x];
        }
    });
    drop(tmp);

    // Saturated cores have flat tops and unreliable centroids.
    let sat = if f.white > 0.0 { 0.9 * f.white } else { f32::INFINITY };
    let k = p.threshold * SMOOTH_NOISE;
    let mut peaks: Vec<(f32, usize, usize)> = (2..h - 2)
        .into_par_iter()
        .flat_map_iter(|y| {
            let (sm, bg, lum) = (&sm, &bg, &lum);
            (2..w - 2).filter_map(move |x| {
                let v = sm[y * w + x];
                if v <= k * min_sigma || v <= k * bg.at(x, y).1 || lum.data[y * w + x] >= sat {
                    return None;
                }
                for yy in y - 2..=y + 2 {
                    for xx in x - 2..=x + 2 {
                        let o = sm[yy * w + xx];
                        // Strict on one side so a plateau yields exactly one peak.
                        if o > v || (o == v && (yy, xx) < (y, x)) {
                            return None;
                        }
                    }
                }
                Some((v, x, y))
            })
        })
        .collect();
    peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let candidates = peaks.len();
    peaks.truncate(p.max_stars * 2);

    let mut stars: Vec<Star> = peaks
        .par_iter()
        .filter_map(|&(_, x, y)| {
            let (cx, cy, flux, l1, l2) = measure(&sub, w, h, x, y)?;
            Some(Star {
                x: 2.0 * cx + 0.5,
                y: 2.0 * cy + 0.5,
                flux,
                fwhm: 2.0 * 2.354_82 * (0.5 * (l1 + l2)).sqrt(),
                ecc: (1.0 - l2 / l1).max(0.0).sqrt(),
            })
        })
        .collect();
    stars.sort_unstable_by(|a, b| b.flux.total_cmp(&a.flux));
    stars.truncate(p.max_stars);
    Detection { candidates: candidates.max(stars.len()), stars, background, noise }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{Shot, StarField};

    #[test]
    fn finds_stars_with_subpixel_centroids_and_correct_fwhm() {
        let field = StarField::new(800, 600, 120, 11);
        let shot = Shot::default();
        let det = detect(&field.render(&shot), &DetectParams::default());
        assert!((det.background - shot.sky as f32).abs() < 2.0, "background {}", det.background);

        let bright: Vec<_> = field.stars.iter().filter(|s| s.2 > 8000.0 && field.is_interior(s.0, s.1, 30.0)).collect();
        let mut found = 0;
        for s in &bright {
            if let Some(d) = det.stars.iter().find(|d| (d.x - s.0).hypot(d.y - s.1) < 1.0) {
                found += 1;
                // Isolated stars only: a close neighbour legitimately pulls the centroid.
                if field.stars.iter().filter(|o| (o.0 - s.0).hypot(o.1 - s.1) < 25.0).count() == 1 {
                    assert!((d.x - s.0).hypot(d.y - s.1) < 0.15, "centroid off: {d:?} vs {s:?}");
                }
            }
        }
        assert!(found as f64 >= 0.9 * bright.len() as f64, "found {found} of {}", bright.len());

        let mut fwhm: Vec<f32> = det.stars.iter().map(|s| s.fwhm as f32).collect();
        let mut ecc: Vec<f32> = det.stars.iter().map(|s| s.ecc as f32).collect();
        let truth = 2.354_82 * shot.sigma_major as f32;
        let m = stats::median(&mut fwhm);
        assert!((m / truth - 1.0).abs() < 0.08, "fwhm {m} vs {truth}");
        assert!(stats::median(&mut ecc) < 0.3);
    }

    #[test]
    fn trailed_stars_have_high_eccentricity() {
        let field = StarField::new(800, 600, 120, 12);
        let shot = Shot { sigma_major: 4.0, sigma_minor: 2.0, trail_deg: 30.0, ..Shot::default() };
        let det = detect(&field.render(&shot), &DetectParams::default());
        let mut ecc: Vec<f32> = det.stars.iter().map(|s| s.ecc as f32).collect();
        let m = stats::median(&mut ecc);
        // Truth: sqrt(1 - (2/4)^2) = 0.866
        assert!((m - 0.866).abs() < 0.06, "ecc {m}");
    }

    #[test]
    fn hot_pixels_are_not_stars() {
        let mut f = StarField::new(400, 300, 0, 13).render(&Shot::default());
        for i in 0..20 {
            f.data[(20 + i * 13) * f.width + 30 + i * 17] += 4000.0;
        }
        assert!(detect(&f, &DetectParams::default()).stars.is_empty());
    }
}
