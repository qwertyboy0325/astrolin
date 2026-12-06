//! Linear physical calibration: subtract black level / bias / dark, divide by the normalised flat. f32 throughout, **never clamped at zero**.

use crate::{stats, CfaFrame};
use anyhow::{bail, Result};
use rayon::prelude::*;

/// Flat pixels below this are treated as invalid (dead or masked); used as a floor so the division cannot blow up.
const FLAT_FLOOR: f32 = 0.05;
/// Subsampling stride for median estimates (every 4th sample of each CFA site, on both axes).
const MEDIAN_STRIDE: usize = 4;

/// Subtract the pedestal: per-pixel master (bias or dark) if given, otherwise the metadata black level.
/// The result may be negative.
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

/// Divide by a normalised flat (median 1 at each CFA site).
pub fn divide_flat(f: &mut CfaFrame, flat: &CfaFrame) -> Result<()> {
    f.check_compatible(flat, "master flat")?;
    f.data.par_iter_mut().zip(flat.data.par_iter()).for_each(|(v, g)| *v /= g.max(FLAT_FLOOR));
    Ok(())
}

/// Full calibration of one light: `(light - pedestal) / flat`.
pub fn calibrate(light: &mut CfaFrame, pedestal: Option<&CfaFrame>, flat: Option<&CfaFrame>) -> Result<()> {
    subtract_pedestal(light, pedestal)?;
    if let Some(flat) = flat {
        divide_flat(light, flat)?;
    }
    Ok(())
}

/// Streaming mean stack: memory is a single f64 accumulator regardless of frame count.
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
            Some(t) => t.check_compatible(f, "stacked frame")?,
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
        let Some(mut out) = self.template else { bail!("no frames to stack") };
        let n = self.n as f64;
        out.data = self.sum.into_par_iter().map(|s| (s / n) as f32).collect();
        Ok(out)
    }
}

/// Master bias/dark: plain mean of raw ADU with the black level left in (the pedestal
/// cancels when the master is subtracted from a light).
pub fn master_bias<I: IntoIterator<Item = Result<CfaFrame>>>(frames: I) -> Result<CfaFrame> {
    let mut st = MeanStacker::new();
    for f in frames {
        st.add(&f?)?;
    }
    st.finish()
}

/// Master flat: each frame is pedestal-subtracted and divided by its own level (cancelling
/// exposure drift between frames) before averaging; finally each CFA site is normalised to
/// median 1, so the colour of the flat light source cannot leak into the lights' white balance.
pub fn master_flat<I: IntoIterator<Item = Result<CfaFrame>>>(frames: I, pedestal: Option<&CfaFrame>) -> Result<CfaFrame> {
    let mut st = MeanStacker::new();
    for f in frames {
        let mut f = f?;
        subtract_pedestal(&mut f, pedestal)?;
        let level = stats::site_medians(&f, MEDIAN_STRIDE).iter().sum::<f32>() / 4.0;
        if !(level > 0.0) {
            bail!("flat level is not positive ({level}); check the bias and exposure");
        }
        f.data.par_iter_mut().for_each(|v| *v /= level);
        st.add(&f)?;
    }
    let mut flat = st.finish()?;
    let med = stats::site_medians(&flat, MEDIAN_STRIDE);
    if med.iter().any(|m| !(*m > 0.0)) {
        bail!("a CFA channel of the flat has a non-positive median: {med:?}");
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

        // Uncalibrated: bias only, vignetting clearly present
        let mut uncal = raw.clone();
        calibrate(&mut uncal, Some(&bias), None).unwrap();
        for s in stats::site_stats(&uncal, 1) {
            assert!(s.corner_ratio < 0.75, "synthetic data should be vignetted: {s:?}");
        }

        let mut cal = raw;
        calibrate(&mut cal, Some(&bias), Some(&flat)).unwrap();
        for s in stats::site_stats(&cal, 1) {
            assert!((s.corner_ratio - 1.0).abs() < 0.02, "vignetting not removed: {s:?}");
        }

        // Dust: the dust-spot block must match a nearby clean block
        let (dr, dc) = scene.dust_center();
        for site in 0..4 {
            let mut dust = cal.site_samples_in(site, dr - 8..dr + 8, dc - 8..dc + 8, 1);
            let mut near = cal.site_samples_in(site, dr - 8..dr + 8, dc + 40..dc + 72, 1);
            let ratio = stats::median(&mut dust) / stats::median(&mut near);
            assert!((ratio - 1.0).abs() < 0.03, "dust not removed site {site}: {ratio}");
            let mut dust_u = uncal.site_samples_in(site, dr - 8..dr + 8, dc - 8..dc + 8, 1);
            let mut near_u = uncal.site_samples_in(site, dr - 8..dr + 8, dc + 40..dc + 72, 1);
            assert!(stats::median(&mut dust_u) / stats::median(&mut near_u) < 0.9);
        }
    }

    #[test]
    fn background_noise_stays_symmetric_and_unclamped() {
        let mut scene = Scene::new(512, 512, 2);
        let (bias, flat) = masters(&mut scene);
        let mut cal = scene.light(0.0); // black sky: read noise only
        calibrate(&mut cal, Some(&bias), Some(&flat)).unwrap();
        for s in stats::site_stats(&cal, 1) {
            assert!(s.min < 0.0);
            assert!((s.neg_frac - 0.5).abs() < 0.03, "negatives clamped or biased: {s:?}");
            assert!(s.median.abs() < 0.15 * s.sigma_mad, "background is biased: {s:?}");
            assert!((s.sigma_lo / s.sigma_hi - 1.0).abs() < 0.08, "noise is asymmetric: {s:?}");
        }
    }

    #[test]
    fn falls_back_to_metadata_black_level() {
        let mut scene = Scene::new(64, 64, 3);
        let mut f = scene.light(0.0);
        subtract_pedestal(&mut f, None).unwrap();
        let mean = f.data.iter().sum::<f32>() / f.data.len() as f32;
        assert!(mean.abs() < 2.5, "mean {mean}"); // only the fixed-pattern bias residual remains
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
