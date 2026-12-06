//! Colour-preserving non-linear stretch: the curve is applied to luminance and all three
//! channels are scaled by the same factor, so hue and saturation survive and bright stars
//! keep their colour instead of burning out to white.

use crate::fits::RgbImage;
use crate::stats;
use anyhow::{bail, Result};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    /// `asinh(s x) / asinh(s)`.
    Arcsinh,
    /// Generalised hyperbolic stretch family with local intensity `b`, centred on the sky
    /// background (symmetry point). No highlight/shadow protection points.
    Ghs { b: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Strength {
    /// Pick the strength that puts the sky background at this output level (0..1).
    Auto { target_background: f64 },
    Manual(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WhiteBalance {
    None,
    /// Scale red and blue so the typical star in the field is neutral.
    Stars,
    Manual([f32; 3]),
}

#[derive(Clone, Debug)]
pub struct StretchParams {
    pub curve: Curve,
    pub strength: Strength,
    pub white_balance: WhiteBalance,
    /// The black point sits this many sigmas below the sky background.
    pub black_sigma: f32,
    /// Convert camera RGB to sRGB primaries when the image carries a camera matrix.
    pub color_matrix: bool,
}

impl Default for StretchParams {
    fn default() -> Self {
        Self { curve: Curve::Arcsinh, strength: Strength::Auto { target_background: 0.12 }, white_balance: WhiteBalance::Stars, black_sigma: 2.8, color_matrix: true }
    }
}

#[derive(Clone, Debug)]
pub struct StretchReport {
    /// Sky level of each input channel.
    pub sky: [f32; 3],
    pub white_balance: [f32; 3],
    /// Whether a camera-to-sRGB matrix was applied.
    pub color_matrix: bool,
    /// Input value mapped to 1.0.
    pub white: f32,
    pub strength: f64,
    /// Sky background before and after the curve, on the 0..1 scale.
    pub background_in: f64,
    pub background_out: f64,
}

impl Curve {
    /// Monotonic map of 0..1 onto 0..1. `sp` is the symmetry point (used by GHS).
    pub fn apply(&self, x: f64, strength: f64, sp: f64) -> f64 {
        match *self {
            Curve::Arcsinh => (strength * x).asinh() / strength.asinh(),
            Curve::Ghs { b } => {
                let t0 = |t: f64| {
                    if b == -1.0 {
                        (1.0 + strength * t).ln()
                    } else if b < 0.0 {
                        (1.0 - (1.0 - b * strength * t).powf((b + 1.0) / b)) / (strength * (b + 1.0))
                    } else if b == 0.0 {
                        1.0 - (-strength * t).exp()
                    } else {
                        1.0 - (1.0 + b * strength * t).powf(-1.0 / b)
                    }
                };
                let g = |x: f64| if x >= sp { t0(x - sp) } else { -t0(sp - x) };
                (g(x) - g(0.0)) / (g(1.0) - g(0.0))
            }
        }
    }

    /// Strength at which `background` maps to `target`, by bisection in log space.
    /// Gentle curves (GHS with b < -1) may be unable to reach the target; the result is
    /// then simply the strongest stretch, and the report shows where the sky ended up.
    fn solve_strength(&self, background: f64, target: f64) -> f64 {
        let (mut lo, mut hi) = (1e-4f64.ln(), 1e10f64.ln());
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if self.apply(background, mid.exp(), background) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (0.5 * (lo + hi)).exp()
    }
}

/// Median and MAD sigma of a plane's covered pixels (subsampled).
fn sky_stats(plane: &[f32]) -> (f32, f32) {
    let mut v: Vec<f32> = plane.iter().step_by(5).copied().filter(|x| *x != 0.0).collect();
    let med = stats::median(&mut v);
    v.iter_mut().for_each(|x| *x = (*x - med).abs());
    (med, 1.4826 * stats::median(&mut v))
}

/// Stretch a linear image in place to display-referred values in 0..=1.
pub fn stretch(img: &mut RgbImage, p: &StretchParams) -> Result<StretchReport> {
    let sky: Vec<(f32, f32)> = img.planes.par_iter().map(|pl| sky_stats(pl)).collect();
    if sky.iter().any(|s| !(s.1 > 0.0)) {
        bail!("image has no measurable sky noise; is it empty or already stretched?");
    }

    let wb = match p.white_balance {
        WhiteBalance::None => [1.0; 3],
        WhiteBalance::Manual(m) => m,
        WhiteBalance::Stars => {
            // Star light: green well above the sky, but below the very top where cores may be saturated.
            let mut g: Vec<f32> = img.planes[1].iter().step_by(3).copied().collect();
            let lo = stats::percentile(&mut g, 0.995);
            let hi = stats::percentile(&mut g, 0.9995);
            // Median of per-pixel ratios, so a few strongly coloured stars cannot skew it.
            let ratios: Vec<(f32, f32)> = (0..img.planes[1].len())
                .into_par_iter()
                .filter(|&i| (lo..=hi).contains(&img.planes[1][i]))
                .map(|i| {
                    let g = img.planes[1][i] - sky[1].0;
                    ((img.planes[0][i] - sky[0].0) / g, (img.planes[2][i] - sky[2].0) / g)
                })
                .collect();
            let rg = stats::median(&mut ratios.iter().map(|r| r.0).collect::<Vec<_>>());
            let bg = stats::median(&mut ratios.iter().map(|r| r.1).collect::<Vec<_>>());
            if rg > 0.05 && bg > 0.05 {
                [1.0 / rg, 1.0, 1.0 / bg]
            } else {
                [1.0; 3]
            }
        }
    };

    // Sky becomes a neutral pedestal just above black; signal is white-balanced around it.
    let pedestal = p.black_sigma * sky[1].1;
    // The camera matrix acts on white-balanced signal with the sky removed, so the
    // background stays neutral and only real colour differences are amplified.
    let matrix = img.color_matrix.take().filter(|_| p.color_matrix);
    {
        let levels = [sky[0].0, sky[1].0, sky[2].0];
        let [r, g, b] = &mut img.planes;
        (r.par_iter_mut(), g.par_iter_mut(), b.par_iter_mut()).into_par_iter().for_each(|(r, g, b)| {
            if *r == 0.0 && *g == 0.0 && *b == 0.0 {
                return; // not covered by any frame
            }
            let mut px = [(*r - levels[0]) * wb[0], (*g - levels[1]) * wb[1], (*b - levels[2]) * wb[2]];
            if let Some(m) = &matrix {
                px = crate::color::apply(m, px);
            }
            (*r, *g, *b) = (px[0] + pedestal, px[1] + pedestal, px[2] + pedestal);
        });
    }
    let mut top: Vec<f32> = (0..img.planes[0].len()).step_by(3).map(|i| img.planes[0][i].max(img.planes[1][i]).max(img.planes[2][i])).collect();
    let white = stats::percentile(&mut top, 0.99999).max(2.0 * pedestal);
    let background_in = (pedestal / white) as f64;

    let strength = match p.strength {
        Strength::Manual(s) if s > 0.0 => s,
        Strength::Manual(_) => bail!("stretch strength must be positive"),
        Strength::Auto { target_background } => {
            if !(target_background > 0.0 && target_background < 0.5) {
                bail!("target background must be between 0 and 0.5");
            }
            p.curve.solve_strength(background_in, target_background)
        }
    };
    let curve = p.curve;
    let [r, g, b] = &mut img.planes;
    (r.par_iter_mut(), g.par_iter_mut(), b.par_iter_mut()).into_par_iter().for_each(|(r, g, b)| {
        let px = [(*r / white).max(0.0) as f64, (*g / white).max(0.0) as f64, (*b / white).max(0.0) as f64];
        let lum = (px[0] + px[1] + px[2]) / 3.0;
        let mut k = if lum > 0.0 { curve.apply(lum.min(1.0), strength, background_in) / lum } else { 0.0 };
        // If a channel would clip, dim the whole pixel instead: the colour ratio is kept.
        let peak = px[0].max(px[1]).max(px[2]) * k;
        if peak > 1.0 {
            k /= peak;
        }
        (*r, *g, *b) = ((px[0] * k) as f32, (px[1] * k) as f32, (px[2] * k) as f32);
    });
    Ok(StretchReport {
        sky: [sky[0].0, sky[1].0, sky[2].0],
        white_balance: wb,
        color_matrix: matrix.is_some(),
        white,
        strength,
        background_in,
        background_out: curve.apply(background_in, strength, background_in),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn curves_never_decrease_and_are_normalised() {
        for curve in [Curve::Arcsinh, Curve::Ghs { b: -1.5 }, Curve::Ghs { b: -1.0 }, Curve::Ghs { b: 0.0 }, Curve::Ghs { b: 2.0 }] {
            for strength in [0.5, 30.0, 5000.0] {
                let f = |x| curve.apply(x, strength, 0.02);
                assert!(f(0.0).abs() < 1e-12 && (f(1.0) - 1.0).abs() < 1e-12, "{curve:?}");
                // Non-decreasing: very strong exponential curves saturate to a plateau in f64.
                let mut prev = 0.0;
                for i in 0..=1000 {
                    let y = f(i as f64 / 1000.0);
                    assert!(y.is_finite() && y >= prev, "{curve:?} s={strength} decreases at {i}");
                    prev = y;
                }
            }
            if curve != (Curve::Ghs { b: -1.5 }) {
                let s = curve.solve_strength(0.002, 0.12);
                assert!((curve.apply(0.002, s, 0.002) - 0.12).abs() < 1e-6, "{curve:?}");
            }
        }
    }

    /// Sky plus Gaussian stars, seen through a sensor whose channels respond 0.5 : 1 : 0.7.
    fn scene() -> (RgbImage, (usize, usize), (usize, usize)) {
        let (w, h) = (300, 300);
        let gains = [0.5, 1.0, 0.7];
        let mut rng = Rng::new(81);
        let mut stars: Vec<(f64, f64, f64, [f64; 3])> = (0..60).map(|_| (20.0 + rng.uniform() * 260.0, 20.0 + rng.uniform() * 260.0, 300.0 + 1500.0 * rng.uniform(), [1.0; 3])).collect();
        stars.push((80.0, 220.0, 60000.0, [1.0; 3])); // very bright white star
        stars.push((220.0, 70.0, 60000.0, [2.0, 1.0, 0.5])); // very bright red star
        let mut img = RgbImage::new(w, h);
        for (c, plane) in img.planes.iter_mut().enumerate() {
            for y in 0..h {
                for x in 0..w {
                    let mut s = 500.0 * gains[c];
                    for st in &stars {
                        let d2 = (x as f64 - st.0).powi(2) + (y as f64 - st.1).powi(2);
                        if d2 < 150.0 {
                            s += gains[c] * st.3[c] * st.2 * (-d2 / 8.0).exp();
                        }
                    }
                    plane[y * w + x] = (s + 5.0 * rng.gauss()) as f32;
                }
            }
        }
        (img, (80, 220), (220, 70))
    }

    #[test]
    fn stretch_balances_colour_and_keeps_bright_stars_coloured() {
        for curve in [Curve::Arcsinh, Curve::Ghs { b: 1.0 }] {
            let (mut img, white_star, red_star) = scene();
            let rep = stretch(&mut img, &StretchParams { curve, ..StretchParams::default() }).unwrap();
            assert!((rep.white_balance[0] / 2.0 - 1.0).abs() < 0.08 && (rep.white_balance[2] * 0.7 - 1.0).abs() < 0.08, "{rep:?}");
            assert!((rep.background_out - 0.12).abs() < 1e-3, "{rep:?}");

            let px = |(x, y): (usize, usize)| [0, 1, 2].map(|c| img.planes[c][y * 300 + x]);
            for plane in &img.planes {
                assert!(plane.iter().all(|v| (0.0..=1.0).contains(v)));
                let mut v = plane.clone();
                let bg = stats::median(&mut v);
                assert!((bg - 0.12).abs() < 0.02, "{curve:?}: background {bg}");
            }
            let wpx = px(white_star);
            assert!(wpx[1] > 0.9 && (wpx[0] / wpx[1] - 1.0).abs() < 0.08 && (wpx[2] / wpx[1] - 1.0).abs() < 0.08, "{curve:?}: white star {wpx:?}");
            // The red star's core is far past the white point, yet it stays red: R:G:B = 2:1:0.5.
            let rpx = px(red_star);
            assert!((rpx[0] - 1.0).abs() < 1e-4, "{curve:?}: red star {rpx:?}");
            assert!((rpx[0] / rpx[1] / 2.0 - 1.0).abs() < 0.1 && (rpx[1] / rpx[2] / 2.0 - 1.0).abs() < 0.1, "{curve:?}: red star {rpx:?}");
        }
    }

    #[test]
    fn camera_matrix_restores_saturation_without_tinting_neutrals() {
        let m = crate::color::camera_to_srgb(&[1.1423, -0.4564, -0.1123, -0.4816, 1.2895, 0.2119, -0.021, 0.1061, 0.7282]).unwrap();
        let run = |with: bool| {
            let (mut img, white_star, red_star) = scene();
            img.color_matrix = Some(m);
            let rep = stretch(&mut img, &StretchParams { color_matrix: with, ..StretchParams::default() }).unwrap();
            assert_eq!(rep.color_matrix, with);
            assert!(img.color_matrix.is_none(), "the matrix must not be applied twice downstream");
            let px = |(x, y): (usize, usize)| [0, 1, 2].map(|c| img.planes[c][y * 300 + x]);
            let bg: Vec<f32> = img.planes.iter().map(|p| stats::median(&mut p.clone())).collect();
            (px(white_star), px(red_star), bg)
        };
        let (white_off, red_off, _) = run(false);
        let (white_on, red_on, bg) = run(true);
        // Neutral things stay neutral: the white star and the sky background.
        assert!((white_on[0] / white_on[1] - 1.0).abs() < 0.08 && (white_on[2] / white_on[1] - 1.0).abs() < 0.08, "{white_on:?}");
        assert!((white_off[0] / white_off[1] - 1.0).abs() < 0.08);
        assert!(bg.iter().all(|b| (b - 0.12).abs() < 0.02), "{bg:?}");
        // The red star becomes more saturated.
        assert!(red_on[0] / red_on[1] > 1.1 * red_off[0] / red_off[1], "{red_off:?} -> {red_on:?}");
        assert!(red_on[0] / red_on[2] > 1.5 * red_off[0] / red_off[2], "{red_off:?} -> {red_on:?}");
    }

    #[test]
    fn manual_settings_are_respected() {
        let (mut img, ..) = scene();
        let p = StretchParams { strength: Strength::Manual(50.0), white_balance: WhiteBalance::Manual([2.0, 1.0, 1.4]), ..StretchParams::default() };
        let rep = stretch(&mut img, &p).unwrap();
        assert_eq!((rep.strength, rep.white_balance), (50.0, [2.0, 1.0, 1.4]));
        assert!(stretch(&mut RgbImage::new(32, 32), &p).is_err());
    }
}
