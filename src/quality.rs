//! Subframe grading: summarise each frame's stars, reject outliers, assign stacking weights.

use crate::detect::Detection;

#[derive(Clone, Copy, Debug)]
pub struct FrameQuality {
    /// Peaks above the detection threshold (not capped, so it tracks transparency).
    pub stars: usize,
    /// Median FWHM (full-resolution pixels) and eccentricity over the detected stars.
    pub fwhm: f64,
    pub ecc: f64,
    pub background: f32,
    pub noise: f32,
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

impl FrameQuality {
    pub fn from_detection(d: &Detection) -> Self {
        Self {
            stars: if d.stars.is_empty() { 0 } else { d.candidates },
            fwhm: median(d.stars.iter().map(|s| s.fwhm).collect()),
            ecc: median(d.stars.iter().map(|s| s.ecc).collect()),
            background: d.background,
            noise: d.noise,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GradeParams {
    /// Frames with fewer stars than this cannot be graded or registered.
    pub min_stars: usize,
    /// Reject above this median eccentricity (tracking error, wind, vibration).
    pub max_ecc: f64,
    /// Reject when FWHM exceeds the set's median by more than
    /// `max(fwhm_sigma * robust sigma, fwhm_margin * median)` (focus drift, seeing).
    pub fwhm_sigma: f64,
    pub fwhm_margin: f64,
    /// Reject when the star count falls below this fraction of the set's median (cloud, fog, dew).
    pub min_star_fraction: f64,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self { min_stars: 15, max_ecc: 0.6, fwhm_sigma: 3.0, fwhm_margin: 0.2, min_star_fraction: 0.5 }
    }
}

#[derive(Clone, Debug)]
pub struct Verdict {
    /// `None` when accepted, otherwise why the frame was rejected.
    pub rejected: Option<String>,
    /// Stacking weight in 0..=1 (0 for rejected frames): sharper frames count more,
    /// frames that lost stars to thin cloud count less.
    pub weight: f64,
}

pub fn grade(frames: &[FrameQuality], p: &GradeParams) -> Vec<Verdict> {
    let usable: Vec<&FrameQuality> = frames.iter().filter(|q| q.stars >= p.min_stars).collect();
    let med_fwhm = median(usable.iter().map(|q| q.fwhm).collect());
    let med_stars = median(usable.iter().map(|q| q.stars as f64).collect());
    let mad = 1.4826 * median(usable.iter().map(|q| (q.fwhm - med_fwhm).abs()).collect());
    let fwhm_limit = med_fwhm + (p.fwhm_sigma * mad).max(p.fwhm_margin * med_fwhm);

    let reasons: Vec<Option<String>> = frames
        .iter()
        .map(|q| {
            if q.stars < p.min_stars {
                Some(format!("too few stars ({})", q.stars))
            } else if (q.stars as f64) < p.min_star_fraction * med_stars {
                Some(format!("lost stars ({} vs median {:.0})", q.stars, med_stars))
            } else if q.ecc > p.max_ecc {
                Some(format!("trailed (ecc {:.2})", q.ecc))
            } else if q.fwhm > fwhm_limit {
                Some(format!("soft (FWHM {:.2} > {:.2})", q.fwhm, fwhm_limit))
            } else {
                None
            }
        })
        .collect();

    let best_fwhm = frames.iter().zip(&reasons).filter(|(_, r)| r.is_none()).map(|(q, _)| q.fwhm).fold(f64::INFINITY, f64::min);
    frames
        .iter()
        .zip(reasons)
        .map(|(q, rejected)| {
            let weight = if rejected.is_some() { 0.0 } else { (best_fwhm / q.fwhm).powi(2) * (q.stars as f64 / med_stars).min(1.0) };
            Verdict { rejected, weight }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::{detect, DetectParams};
    use crate::synth::{Shot, StarField};

    #[test]
    fn rejects_trailed_soft_and_cloudy_frames() {
        let field = StarField::new(800, 600, 150, 21);
        let mut shots: Vec<Shot> = (0..8).map(|i| Shot { seed: i, sigma_major: 2.0 + 0.03 * i as f64, sigma_minor: 2.0, ..Shot::default() }).collect();
        shots[2] = Shot { sigma_major: 4.5, sigma_minor: 2.0, trail_deg: 70.0, seed: 2, ..Shot::default() }; // trailed
        shots[4] = Shot { sigma_major: 3.2, sigma_minor: 3.2, seed: 4, ..Shot::default() }; // out of focus
        shots[6] = Shot { transparency: 0.04, seed: 6, ..Shot::default() }; // cloud
        let q: Vec<_> = shots.iter().map(|s| FrameQuality::from_detection(&detect(&field.render(s), &DetectParams::default()))).collect();
        let v = grade(&q, &GradeParams::default());
        for (i, v) in v.iter().enumerate() {
            let expect_reject = [2, 4, 6].contains(&i);
            assert_eq!(v.rejected.is_some(), expect_reject, "frame {i}: {:?} {:?} (all: {:?})", q[i], v, q.iter().map(|q| q.stars).collect::<Vec<_>>());
        }
        assert!(v[2].rejected.as_ref().unwrap().contains("trailed"));
        assert!(v[4].rejected.as_ref().unwrap().contains("soft"));
        assert!(v[6].rejected.as_ref().unwrap().contains("stars"));
        assert!(v[0].weight > v[7].weight && v[7].weight > 0.0);
    }
}
