//! 線性物理校正：扣黑位／偏壓／暗場、除以正規化平場。全程 f32，**不做 0 截斷**。

use crate::{stats, CfaFrame};
use anyhow::{bail, Result};
use rayon::prelude::*;

/// 平場低於此值的像素視為無效（壞點、遮蔽），除法時以此為下限避免爆值。
const FLAT_FLOOR: f32 = 0.05;
/// 估計中位數時的抽樣間隔（每個 CFA 位置每 4 個取 1 個，兩軸皆然）。
const MEDIAN_STRIDE: usize = 4;

/// 扣除基底：有 master（bias 或 dark）就逐像素相減，否則扣 metadata 的黑位。
/// 結果可為負值。
pub fn subtract_pedestal(f: &mut CfaFrame, master: Option<&CfaFrame>) -> Result<()> {
    match master {
        Some(m) => {
            f.check_compatible(m, "master bias/dark")?;
            f.data.par_iter_mut().zip(m.data.par_iter()).for_each(|(v, b)| *v -= b);
        }
        None => {
            let (w, black) = (f.width, f.black);
            f.data.par_chunks_mut(w).enumerate().for_each(|(r, row)| {
                for (c, v) in row.iter_mut().enumerate() {
                    *v -= black[CfaFrame::site(r, c)];
                }
            });
        }
    }
    if f.white > 0.0 {
        f.white -= f.black.iter().sum::<f32>() / 4.0;
    }
    f.black = [0.0; 4];
    Ok(())
}

/// 除以正規化平場（各 CFA 位置中位數為 1）。
pub fn divide_flat(f: &mut CfaFrame, flat: &CfaFrame) -> Result<()> {
    f.check_compatible(flat, "master flat")?;
    f.data.par_iter_mut().zip(flat.data.par_iter()).for_each(|(v, g)| *v /= g.max(FLAT_FLOOR));
    Ok(())
}

/// 單張 light 的完整校正：`(light − pedestal) / flat`。
pub fn calibrate(light: &mut CfaFrame, pedestal: Option<&CfaFrame>, flat: Option<&CfaFrame>) -> Result<()> {
    subtract_pedestal(light, pedestal)?;
    if let Some(flat) = flat {
        divide_flat(light, flat)?;
    }
    Ok(())
}

/// 串流式平均疊加：記憶體只佔一張 f64 累加器，與張數無關。
pub struct MeanStacker {
    sum: Vec<f64>,
    n: usize,
    template: Option<CfaFrame>,
}

impl Default for MeanStacker {
    fn default() -> Self {
        Self::new()
    }
}

impl MeanStacker {
    pub fn new() -> Self {
        Self { sum: Vec::new(), n: 0, template: None }
    }

    pub fn add(&mut self, f: &CfaFrame) -> Result<()> {
        match &self.template {
            Some(t) => t.check_compatible(f, "疊加影格")?,
            None => {
                self.sum = vec![0.0; f.data.len()];
                self.template = Some(CfaFrame { data: Vec::new(), ..f.clone() });
            }
        }
        self.sum.par_iter_mut().zip(f.data.par_iter()).for_each(|(s, v)| *s += *v as f64);
        self.n += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<CfaFrame> {
        let Some(mut out) = self.template else { bail!("沒有可疊加的影格") };
        let n = self.n as f64;
        out.data = self.sum.into_par_iter().map(|s| (s / n) as f32).collect();
        Ok(out)
    }
}

/// Master bias／dark：未扣黑位的原始 ADU 直接平均（黑位基底留在 master 內，
/// 之後與 light 相減時自然抵消）。
pub fn master_bias<I: IntoIterator<Item = Result<CfaFrame>>>(frames: I) -> Result<CfaFrame> {
    let mut st = MeanStacker::new();
    for f in frames {
        st.add(&f?)?;
    }
    st.finish()
}

/// Master flat：每張先扣基底、除以自身亮度（抵消張與張之間的曝光漂移）後平均，
/// 最後把四個 CFA 位置各自正規化到中位數 1 —— 平場光源的顏色因此不會污染 light 的白平衡。
pub fn master_flat<I: IntoIterator<Item = Result<CfaFrame>>>(frames: I, pedestal: Option<&CfaFrame>) -> Result<CfaFrame> {
    let mut st = MeanStacker::new();
    for f in frames {
        let mut f = f?;
        subtract_pedestal(&mut f, pedestal)?;
        let level = stats::site_medians(&f, MEDIAN_STRIDE).iter().sum::<f32>() / 4.0;
        if !(level > 0.0) {
            bail!("平場亮度不是正值（{level}），請確認 bias 與曝光");
        }
        f.data.par_iter_mut().for_each(|v| *v /= level);
        st.add(&f)?;
    }
    let mut flat = st.finish()?;
    let med = stats::site_medians(&flat, MEDIAN_STRIDE);
    if med.iter().any(|m| !(*m > 0.0)) {
        bail!("平場某個 CFA 通道中位數不是正值: {med:?}");
    }
    let w = flat.width;
    flat.data.par_chunks_mut(w).enumerate().for_each(|(r, row)| {
        for (c, v) in row.iter_mut().enumerate() {
            *v /= med[CfaFrame::site(r, c)];
        }
    });
    flat.white = 0.0;
    Ok(flat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Scene;

    fn masters(scene: &mut Scene) -> (CfaFrame, CfaFrame) {
        let bias = master_bias((0..32).map(|_| Ok(scene.bias()))).unwrap();
        let flats: Vec<_> = (0..16).map(|_| Ok(scene.flat())).collect();
        let flat = master_flat(flats, Some(&bias)).unwrap();
        (bias, flat)
    }

    #[test]
    fn flat_removes_vignetting_and_dust() {
        let mut scene = Scene::new(512, 512, 1);
        let (bias, flat) = masters(&mut scene);
        let raw = scene.light(500.0);

        // 未校正：只扣 bias，暗角明顯
        let mut uncal = raw.clone();
        calibrate(&mut uncal, Some(&bias), None).unwrap();
        for s in stats::site_stats(&uncal, 1) {
            assert!(s.corner_ratio < 0.75, "合成資料應有暗角: {s:?}");
        }

        let mut cal = raw;
        calibrate(&mut cal, Some(&bias), Some(&flat)).unwrap();
        for s in stats::site_stats(&cal, 1) {
            assert!((s.corner_ratio - 1.0).abs() < 0.02, "暗角未消除: {s:?}");
        }

        // 入塵：塵點區塊與鄰近乾淨區塊的亮度應一致
        let (dr, dc) = scene.dust_center();
        for site in 0..4 {
            let mut dust = cal.site_samples_in(site, dr - 8..dr + 8, dc - 8..dc + 8, 1);
            let mut near = cal.site_samples_in(site, dr - 8..dr + 8, dc + 40..dc + 72, 1);
            let ratio = stats::median(&mut dust) / stats::median(&mut near);
            assert!((ratio - 1.0).abs() < 0.03, "入塵未消除 site {site}: {ratio}");
            let mut dust_u = uncal.site_samples_in(site, dr - 8..dr + 8, dc - 8..dc + 8, 1);
            let mut near_u = uncal.site_samples_in(site, dr - 8..dr + 8, dc + 40..dc + 72, 1);
            assert!(stats::median(&mut dust_u) / stats::median(&mut near_u) < 0.9);
        }
    }

    #[test]
    fn background_noise_stays_symmetric_and_unclamped() {
        let mut scene = Scene::new(512, 512, 2);
        let (bias, flat) = masters(&mut scene);
        let mut cal = scene.light(0.0); // 全黑天空：只剩讀出雜訊
        calibrate(&mut cal, Some(&bias), Some(&flat)).unwrap();
        for s in stats::site_stats(&cal, 1) {
            assert!(s.min < 0.0);
            assert!((s.neg_frac - 0.5).abs() < 0.03, "負值被截斷或有偏差: {s:?}");
            assert!(s.median.abs() < 0.15 * s.sigma_mad, "背景有正向偏差: {s:?}");
            assert!((s.sigma_lo / s.sigma_hi - 1.0).abs() < 0.08, "雜訊不對稱: {s:?}");
        }
    }

    #[test]
    fn falls_back_to_metadata_black_level() {
        let mut scene = Scene::new(64, 64, 3);
        let mut f = scene.light(0.0);
        subtract_pedestal(&mut f, None).unwrap();
        let mean = f.data.iter().sum::<f32>() / f.data.len() as f32;
        assert!(mean.abs() < 2.5, "mean {mean}"); // 只剩固定圖樣偏壓的殘差
        assert_eq!(f.black, [0.0; 4]);
    }

    #[test]
    fn rejects_mismatched_geometry() {
        let a = CfaFrame::new(8, 8, [0, 1, 1, 2]);
        let mut b = CfaFrame::new(8, 6, [0, 1, 1, 2]);
        assert!(subtract_pedestal(&mut b, Some(&a)).is_err());
        let mut c = CfaFrame::new(8, 8, [1, 0, 2, 1]);
        assert!(divide_flat(&mut c, &a).is_err());
    }
}
