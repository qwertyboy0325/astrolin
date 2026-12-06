//! 驗收用統計：背景雜訊是否對稱、負值是否保留、暗角是否消除。

use crate::CfaFrame;
use rayon::prelude::*;

/// 中位數（會重排輸入）。空輸入回傳 NaN。
pub fn median(v: &mut [f32]) -> f32 {
    percentile(v, 0.5)
}

/// 第 `q` 分位數（0..=1，會重排輸入）。
pub fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// 四個 CFA 位置各自的中位數。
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
    /// 1.4826 × MAD，對星點不敏感的雜訊估計。
    pub sigma_mad: f32,
    /// 中位數 − P15.87。純高斯時等於 σ。
    pub sigma_lo: f32,
    /// P84.13 − 中位數。純高斯時等於 σ；星點與訊號會把它拉大。
    pub sigma_hi: f32,
    /// 小於 0 的像素比例。扣完偏壓、背景為 0 的影格應接近 0.5。
    pub neg_frac: f32,
    /// 四角區塊中位數 ÷ 中央區塊中位數。均勻背景下，平場校正後應接近 1。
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
