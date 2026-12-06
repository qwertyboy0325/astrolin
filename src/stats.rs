//! Acceptance statistics: is the background noise symmetric, are negatives preserved, is vignetting gone.

use crate::CfaFrame;
use rayon::prelude::*;

/// Median (reorders the input). Returns NaN for empty input.
pub fn median(v: &mut [f32]) -> f32 {
    percentile(v, 0.5)
}

/// The `q` quantile (0..=1, reorders the input).
pub fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// Median of each of the four CFA sites.
pub fn site_medians(f: &CfaFrame, stride: usize) -> [f32; 4] {
    let m: Vec<f32> = (0..4usize).into_par_iter().map(|s| median(&mut f.site_samples(s, stride))).collect();
    [m[0], m[1], m[2], m[3]]
}

#[derive(Clone, Debug)]
pub struct SiteStats {
    pub site: usize,
    pub color: char,
    pub n: usize,
    pub min: f32,
    pub max: f32,
    pub median: f32,
    /// 1.4826 x MAD: a noise estimate that is insensitive to stars.
    pub sigma_mad: f32,
    /// Median - P15.87. Equals sigma for pure Gaussian noise.
    pub sigma_lo: f32,
    /// P84.13 - median. Equals sigma for pure Gaussian noise; stars and signal inflate it.
    pub sigma_hi: f32,
    /// Fraction of pixels below 0. Close to 0.5 for a bias-subtracted frame with zero background.
    pub neg_frac: f32,
    /// Median of the four corner blocks / median of the centre block. Close to 1 after flat-fielding a uniform background.
    pub corner_ratio: f32,
}

pub fn site_stats(f: &CfaFrame, stride: usize) -> Vec<SiteStats> {
    (0..4usize)
        .into_par_iter()
        .map(|site| {
            let mut v = f.site_samples(site, stride);
            let n = v.len();
            let (mut min, mut max, mut neg) = (f32::INFINITY, f32::NEG_INFINITY, 0usize);
            for &x in &v {
                min = min.min(x);
                max = max.max(x);
                neg += (x < 0.0) as usize;
            }
            let med = median(&mut v);
            let p16 = percentile(&mut v, 0.158655);
            let p84 = percentile(&mut v, 0.841345);
            let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
            let sigma_mad = 1.4826 * median(&mut dev);

            let (bh, bw) = (f.height / 8, f.width / 8);
            let mut corners = Vec::new();
            for rows in [0..bh, f.height - bh..f.height] {
                for cols in [0..bw, f.width - bw..f.width] {
                    corners.extend(f.site_samples_in(site, rows.clone(), cols, 1));
                }
            }
            let (cr, cc) = ((f.height - bh) / 2, (f.width - bw) / 2);
            let mut center = f.site_samples_in(site, cr..cr + bh, cc..cc + bw, 1);
            let corner_ratio = median(&mut corners) / median(&mut center);

            SiteStats {
                site,
                color: ['R', 'G', 'B'][f.pattern[site] as usize],
                n,
                min,
                max,
                median: med,
                sigma_mad,
                sigma_lo: med - p16,
                sigma_hi: p84 - med,
                neg_frac: neg as f32 / n.max(1) as f32,
                corner_ratio,
            }
        })
        .collect()
}
