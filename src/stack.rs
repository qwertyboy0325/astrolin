//! Chunked stacking: the output is built one strip of rows at a time, so memory use is
//! bounded no matter how many frames are stacked.
//!
//! Frames stay as CFA data until the moment they are combined, and no demosaic is ever run.

use crate::fits::{FitsReader, RgbImage};
use crate::progress::{Job, Stage};
use crate::register::Transform;
use crate::{stats, CfaFrame};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Bayer drizzle with a point kernel: every output pixel takes, from each frame, the one
    /// real sensor sample that lands on it, into that sample's colour only. No interpolation
    /// and no false colour, but it relies on dither or drift so that every output pixel
    /// eventually sees all three colours.
    Bayer,
    /// Bilinear interpolation within each colour's own sensor lattice. Softer, but every
    /// frame contributes to every channel, so it works without dither or with few frames.
    Interp,
}

#[derive(Clone, Debug)]
pub struct StackParams {
    pub method: Method,
    /// Winsorized sigma-clipping thresholds (low, high) in sigmas; `None` disables rejection.
    pub rejection: Option<(f32, f32)>,
    /// Approximate budget for the per-strip sample buffers.
    pub memory_mb: usize,
}

impl Default for StackParams {
    fn default() -> Self {
        Self { method: Method::Bayer, rejection: Some((3.0, 3.0)), memory_mb: 2048 }
    }
}

#[derive(Clone, Debug)]
pub struct StackInput {
    /// A calibrated CFA FITS frame.
    pub path: PathBuf,
    pub weight: f32,
    /// Maps this frame's pixels onto the output grid.
    pub transform: Transform,
}

#[derive(Clone, Debug)]
pub struct StackReport {
    pub frames: usize,
    pub rows_per_strip: usize,
    /// Fraction of samples discarded by the rejection.
    pub rejected: f64,
    /// Fraction of covered output pixels that received no sample in a channel (R, G, B)
    /// and were filled from their neighbours. Only non-zero for [`Method::Bayer`].
    pub holes: [f64; 3],
}

/// Below this many samples the sample sigma is replaced by a noise model.
const MIN_FOR_REJECTION: usize = 5;

/// Sky background level and noise of one colour, after normalisation.
#[derive(Clone, Copy, Debug)]
struct Sky {
    level: f32,
    sigma: f32,
}

fn std_dev(v: impl Iterator<Item = f32> + Clone, n: usize) -> f32 {
    let mean = v.clone().sum::<f32>() / n as f32;
    (v.map(|x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1) as f32).sqrt()
}

/// Winsorized sigma clipping. Sigma is estimated after pulling outliers in to the
/// 1.5-sigma boundary, so one satellite trail cannot inflate it and hide itself.
/// Removes rejected samples from `v` and returns the weighted mean of the rest.
///
/// With fewer than [`MIN_FOR_REJECTION`] samples a sample sigma is meaningless, which is
/// routine for red and blue in Bayer mode. Those pixels fall back to a noise model: a sample
/// may differ from the median by `k` times the larger of the sky noise and 10% of the signal
/// (the latter allows for seeing and transparency changes on stars).
fn combine(v: &mut Vec<(f32, f32)>, scratch: &mut Vec<f32>, rejection: Option<(f32, f32)>, sky: Sky) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    if let Some((k_lo, k_hi)) = rejection {
        if (2..MIN_FOR_REJECTION).contains(&v.len()) {
            // Two samples cannot outvote each other; artefacts are bright, so trust the lower.
            let centre = if v.len() == 2 {
                v[0].0.min(v[1].0)
            } else {
                scratch.clear();
                scratch.extend(v.iter().map(|s| s.0));
                stats::median(scratch)
            };
            let mut sigma = sky.sigma.max(0.1 * (centre - sky.level).abs());
            if v.len() == 2 {
                sigma *= std::f32::consts::SQRT_2; // the centre is itself a noisy sample
            }
            v.retain(|s| s.0 >= centre - k_lo * sigma && s.0 <= centre + k_hi * sigma);
        }
        while v.len() >= MIN_FOR_REJECTION {
            let n = v.len();
            scratch.clear();
            scratch.extend(v.iter().map(|s| s.0));
            let med = stats::median(scratch);
            let mut sigma = std_dev(v.iter().map(|s| s.0), n);
            for _ in 0..10 {
                let (lo, hi) = (med - 1.5 * sigma, med + 1.5 * sigma);
                let next = 1.134 * std_dev(v.iter().map(move |s| s.0.clamp(lo, hi)), n);
                let done = (next - sigma).abs() <= 5e-4 * sigma;
                sigma = next;
                if done {
                    break;
                }
            }
            if !(sigma > 0.0) {
                break;
            }
            let (lo, hi) = (med - k_lo * sigma, med + k_hi * sigma);
            v.retain(|s| s.0 >= lo && s.0 <= hi);
            if v.len() == n {
                break;
            }
        }
    }
    let wsum: f32 = v.iter().map(|s| s.1).sum();
    v.iter().map(|s| s.0 * s.1).sum::<f32>() / wsum
}

struct Source {
    input: StackInput,
    /// Output pixel to source pixel.
    inverse: Transform,
    /// Additive normalisation per colour: subtracting it brings this frame's sky
    /// background to the median level of the set.
    offset: [f32; 3],
}

/// One frame's samples for one output strip.
struct Strip {
    /// Bayer: one value per pixel. Interp: three (R, G, B) per pixel. NaN = no data.
    vals: Vec<f32>,
    /// Bayer only: the colour of each value.
    color: Vec<u8>,
}

fn resample(src: &Source, pattern: [u8; 4], method: Method, w: usize, h: usize, rows: Range<usize>) -> Result<Strip> {
    let n = rows.len() * w;
    let per_px = if method == Method::Bayer { 1 } else { 3 };
    let mut strip = Strip { vals: vec![f32::NAN; n * per_px], color: if method == Method::Bayer { vec![0; n] } else { Vec::new() } };

    // Source rows needed: the strip maps to a convex quad, so its corners bound it.
    let corners = [(0.0, rows.start as f64), ((w - 1) as f64, rows.start as f64), (0.0, (rows.end - 1) as f64), ((w - 1) as f64, (rows.end - 1) as f64)];
    let ys = corners.map(|(x, y)| src.inverse.apply(x, y).1);
    let lo = (ys.iter().copied().fold(f64::INFINITY, f64::min).floor() - 4.0).max(0.0);
    let hi = (ys.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil() + 5.0).min(h as f64);
    if !(hi > lo) {
        return Ok(strip);
    }
    let (r_lo, r_hi) = (lo as usize, hi as usize);
    let data = FitsReader::open(&src.input.path)?.read_rows(0, r_lo..r_hi)?;
    let at = |r: usize, c: usize| data[(r - r_lo) * w + c];

    for (i, y) in rows.clone().enumerate() {
        for x in 0..w {
            let (sx, sy) = src.inverse.apply(x as f64, y as f64);
            let p = i * w + x;
            match method {
                Method::Bayer => {
                    let (qx, qy) = (sx.round(), sy.round());
                    if qx < 0.0 || qy < r_lo as f64 || qx >= w as f64 || qy >= r_hi as f64 {
                        continue;
                    }
                    let (qx, qy) = (qx as usize, qy as usize);
                    let c = pattern[CfaFrame::site(qy, qx)];
                    strip.vals[p] = at(qy, qx) - src.offset[c as usize];
                    strip.color[p] = c;
                }
                Method::Interp => {
                    if sx < -0.5 || sy < -0.5 || sx > w as f64 - 0.5 || sy > h as f64 - 0.5 {
                        continue;
                    }
                    let mut sum = [0f32; 3];
                    let mut cnt = [0u8; 3];
                    for site in 0..4 {
                        // This colour site forms a regular lattice with pitch 2; positions
                        // outside it (the outermost pixel or two) take the edge value.
                        let (ox, oy) = (site % 2, site / 2);
                        let (fx, fy) = ((sx - ox as f64) / 2.0, (sy - oy as f64) / 2.0);
                        let i0 = (fx.floor().max(0.0) as usize).min((w - 1 - ox) / 2 - 1);
                        let j0 = (fy.floor().max(0.0) as usize).min((h - 1 - oy) / 2 - 1);
                        let (c0, r0) = (2 * i0 + ox, 2 * j0 + oy);
                        if r0 < r_lo || r0 + 2 >= r_hi {
                            continue;
                        }
                        let (tx, ty) = ((fx - i0 as f64).clamp(0.0, 1.0) as f32, (fy - j0 as f64).clamp(0.0, 1.0) as f32);
                        let top = at(r0, c0) * (1.0 - tx) + at(r0, c0 + 2) * tx;
                        let bot = at(r0 + 2, c0) * (1.0 - tx) + at(r0 + 2, c0 + 2) * tx;
                        let c = pattern[site] as usize;
                        sum[c] += top * (1.0 - ty) + bot * ty;
                        cnt[c] += 1;
                    }
                    for c in 0..3 {
                        if cnt[c] > 0 {
                            strip.vals[3 * p + c] = sum[c] / cnt[c] as f32 - src.offset[c];
                        }
                    }
                }
            }
        }
    }
    Ok(strip)
}

/// Fill channel holes from valid 3x3 neighbours. Returns how many pixels needed filling.
fn fill_holes(plane: &mut [f32], covered: &[bool], w: usize, h: usize) -> usize {
    let holes: Vec<usize> = (0..w * h).filter(|&i| covered[i] && plane[i].is_nan()).collect();
    let mut todo = holes.clone();
    for _ in 0..8 {
        if todo.is_empty() {
            break;
        }
        let fills: Vec<(usize, f32)> = todo
            .par_iter()
            .filter_map(|&i| {
                let (x, y) = (i % w, i / w);
                let (mut s, mut n) = (0.0, 0);
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let v = plane[yy * w + xx];
                        if !v.is_nan() {
                            s += v;
                            n += 1;
                        }
                    }
                }
                (n > 0).then(|| (i, s / n as f32))
            })
            .collect();
        if fills.is_empty() {
            break;
        }
        for (i, v) in fills {
            plane[i] = v;
        }
        todo.retain(|&i| plane[i].is_nan());
    }
    holes.len()
}

pub fn stack(inputs: &[StackInput], params: &StackParams) -> Result<(RgbImage, StackReport)> {
    stack_with(inputs, params, &Job::default())
}

/// [`stack`] with progress reports ([`Stage::StackLevels`] per frame, then [`Stage::StackRows`]
/// in output rows) and cancellation, checked before each frame and each strip.
pub fn stack_with(inputs: &[StackInput], params: &StackParams, job: &Job) -> Result<(RgbImage, StackReport)> {
    if inputs.is_empty() {
        bail!("no frames to stack");
    }
    let head = FitsReader::open(&inputs[0].path)?;
    let (w, h) = (head.width, head.height);
    let Some(pattern) = head.pattern else { bail!("{}: not a CFA frame", inputs[0].path.display()) };

    // Pass 1: per-frame sky level and noise of each colour.
    let counter = job.counter(Stage::StackLevels, inputs.len());
    let levels: Vec<[(f32, f32); 3]> = inputs
        .par_iter()
        .map(|inp| {
            job.check()?;
            let f = crate::fits::read(&inp.path)?;
            if (f.width, f.height, f.pattern) != (w, h, pattern) {
                bail!("{}: size or Bayer pattern differs from the first frame", inp.path.display());
            }
            let (mut sum, mut cnt) = ([(0f32, 0f32); 3], [0f32; 3]);
            for site in 0..4 {
                let mut v = f.site_samples(site, 4);
                let med = stats::median(&mut v);
                v.iter_mut().for_each(|x| *x = (*x - med).abs());
                let c = pattern[site] as usize;
                sum[c].0 += med;
                sum[c].1 += 1.4826 * stats::median(&mut v);
                cnt[c] += 1.0;
            }
            counter.tick(Some(&inp.path));
            Ok(std::array::from_fn(|c| (sum[c].0 / cnt[c], sum[c].1 / cnt[c])))
        })
        .collect::<Result<_>>()?;
    // Additive normalisation brings every frame's sky to the set's median level.
    let sky: [Sky; 3] = std::array::from_fn(|c| Sky {
        level: stats::median(&mut levels.iter().map(|l| l[c].0).collect::<Vec<_>>()),
        sigma: stats::median(&mut levels.iter().map(|l| l[c].1).collect::<Vec<_>>()),
    });
    let sources: Vec<Source> = inputs
        .iter()
        .zip(&levels)
        .map(|(inp, l)| Source { input: inp.clone(), inverse: inp.transform.inverse(), offset: std::array::from_fn(|c| l[c].0 - sky[c].level) })
        .collect();

    let bytes_per_px = if params.method == Method::Bayer { 5 } else { 12 };
    let rows_per_strip = ((params.memory_mb << 20) / (inputs.len() * w * bytes_per_px)).clamp(8, h);

    let mut out = RgbImage::new(w, h);
    out.color_matrix = head.color_matrix;
    let (seen, kept) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut y0 = 0;
    job.report(Stage::StackRows, 0, h, None);
    while y0 < h {
        job.check()?;
        let rows = y0..(y0 + rows_per_strip).min(h);
        let strips: Vec<Strip> = sources.par_iter().map(|s| resample(s, pattern, params.method, w, h, rows.clone())).collect::<Result<_>>()?;

        let [pr, pg, pb] = &mut out.planes;
        let span = rows.start * w..rows.end * w;
        (pr[span.clone()].par_chunks_mut(w), pg[span.clone()].par_chunks_mut(w), pb[span].par_chunks_mut(w)).into_par_iter().enumerate().for_each_init(
            || (std::array::from_fn::<Vec<(f32, f32)>, 3, _>(|_| Vec::new()), Vec::new()),
            |(lists, scratch), (i, (r, g, b))| {
                let (mut n_seen, mut n_kept) = (0u64, 0u64);
                for x in 0..w {
                    let p = i * w + x;
                    lists.iter_mut().for_each(Vec::clear);
                    for (s, src) in strips.iter().zip(&sources) {
                        match params.method {
                            Method::Bayer => {
                                if !s.vals[p].is_nan() {
                                    lists[s.color[p] as usize].push((s.vals[p], src.input.weight));
                                }
                            }
                            Method::Interp => {
                                for c in 0..3 {
                                    if !s.vals[3 * p + c].is_nan() {
                                        lists[c].push((s.vals[3 * p + c], src.input.weight));
                                    }
                                }
                            }
                        }
                    }
                    for (c, dst) in [&mut *r, &mut *g, &mut *b].into_iter().enumerate() {
                        n_seen += lists[c].len() as u64;
                        dst[x] = combine(&mut lists[c], scratch, params.rejection, sky[c]);
                        n_kept += lists[c].len() as u64;
                    }
                }
                seen.fetch_add(n_seen, Ordering::Relaxed);
                kept.fetch_add(n_kept, Ordering::Relaxed);
            },
        );
        job.report(Stage::StackRows, rows.end, h, None);
        y0 = rows.end;
    }

    // A pixel is covered if any channel got data; its missing channels are filled.
    let covered: Vec<bool> = (0..w * h).into_par_iter().map(|i| out.planes.iter().any(|p| !p[i].is_nan())).collect();
    let n_covered = covered.iter().filter(|c| **c).count().max(1) as f64;
    let mut holes = [0.0; 3];
    for (c, plane) in out.planes.iter_mut().enumerate() {
        holes[c] = fill_holes(plane, &covered, w, h) as f64 / n_covered;
        plane.par_iter_mut().for_each(|v| {
            if v.is_nan() {
                *v = 0.0;
            }
        });
    }
    let (seen, kept) = (seen.into_inner().max(1), kept.into_inner());
    Ok((out, StackReport { frames: inputs.len(), rows_per_strip, rejected: 1.0 - kept as f64 / seen as f64, holes }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fits;
    use crate::synth::{Shot, StarField};

    const SKY: f32 = 100.0;

    /// Renders dithered frames to disk with exact transforms. Frame 3 carries a satellite
    /// trail, and every frame has the same hot pixels (fixed on the sensor).
    fn make_set(tag: &str, n: usize, dither: bool) -> (StarField, Vec<StackInput>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("astrolin_stack_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let field = StarField::new(400, 300, 40, 61);
        let inputs = (0..n)
            .map(|i| {
                let k = i as f64;
                let shot = if dither {
                    // Different sky levels exercise the normalisation.
                    Shot { dx: 3.37 * k, dy: -2.21 * k, rot_deg: 0.02 * k, sky: SKY as f64 + 4.0 * (k - n as f64 / 2.0), seed: i as u64, ..Shot::default() }
                } else {
                    Shot { seed: i as u64, ..Shot::default() }
                };
                let mut f = field.render(&shot);
                if i == 3 {
                    for x in 20..380 {
                        f.data[(40 + x / 2) * f.width + x] += 3000.0;
                    }
                }
                for j in 0..10 {
                    f.data[(60 + j * 17) * f.width + 50 + j * 23] += 5000.0;
                }
                let path = dir.join(format!("f{i}.fits"));
                fits::write(&path, &f).unwrap();
                let src: Vec<(f64, f64)> = [(0.0, 0.0), (399.0, 0.0), (0.0, 299.0), (399.0, 299.0), (200.0, 150.0)].iter().map(|p| field.project(&shot, p.0, p.1)).collect();
                let dst = [(0.0, 0.0), (399.0, 0.0), (0.0, 299.0), (399.0, 299.0), (200.0, 150.0)];
                let transform = crate::register::fit(crate::register::Model::Affine, &src, &dst).unwrap();
                StackInput { path, weight: 1.0, transform }
            })
            .collect();
        (field, inputs, dir)
    }

    fn sigma(plane: &[f32]) -> (f32, f32) {
        let mut v = plane.to_vec();
        let med = stats::median(&mut v);
        v.iter_mut().for_each(|x| *x = (*x - med).abs());
        (med, 1.4826 * stats::median(&mut v))
    }

    #[test]
    fn bayer_stack_rejects_trail_and_hot_pixels_and_gains_snr() {
        let n = 24;
        let (field, inputs, dir) = make_set("bayer", n, true);
        // A tiny memory budget forces many strips.
        let params = StackParams { memory_mb: 1, ..StackParams::default() };
        let (img, report) = stack(&inputs, &params).unwrap();
        assert!(report.rows_per_strip < 40, "{report:?}");
        assert!(report.rejected > 0.0005 && report.rejected < 0.05, "{report:?}");
        // Holes cluster at the edges, where dither leaves only a few frames.
        assert!(report.holes.iter().all(|&h| h < 0.06), "{report:?}");

        // Single-frame noise is sqrt(sky + read noise^2) ~ 10.4; R and B get n/4 samples, G n/2.
        let single = (SKY + 9.0).sqrt();
        for (c, share) in [(0, 0.25), (1, 0.5), (2, 0.25)] {
            let (med, sig) = sigma(&img.planes[c]);
            assert!((med - SKY).abs() < 1.5, "channel {c} background {med}");
            let expect = single / (n as f32 * share).sqrt();
            assert!(sig < 1.25 * expect && sig > 0.75 * expect, "channel {c}: sigma {sig}, expected {expect}");
        }

        // The trail (frame 3 was shifted, so look along where it lands) and the hot pixels are gone.
        let limit = SKY + 8.0 * single / (n as f32 * 0.25).sqrt();
        let near_star = |x: f64, y: f64| field.stars.iter().any(|s| (s.0 - x).hypot(s.1 - y) < 14.0);
        for (i, inp) in inputs.iter().enumerate() {
            let mut marks: Vec<(f64, f64)> = (0..10).map(|j| ((50 + j * 23) as f64, (60 + j * 17) as f64)).collect();
            if i == 3 {
                marks.extend((20..380).map(|x| (x as f64, (40 + x / 2) as f64)));
            }
            for (sx, sy) in marks {
                let (x, y) = inp.transform.apply(sx, sy);
                if near_star(x, y) || x < 1.0 || y < 1.0 || x > 398.0 || y > 298.0 {
                    continue;
                }
                let p = y.round() as usize * 400 + x.round() as usize;
                for c in 0..3 {
                    assert!(img.planes[c][p] < limit, "artefact from frame {i} survived at ({x:.0},{y:.0}) ch {c}: {}", img.planes[c][p]);
                }
            }
        }

        // Without rejection the trail is plainly visible, proving the check above has teeth.
        let (raw, _) = stack(&inputs, &StackParams { rejection: None, ..params }).unwrap();
        let (x, y) = inputs[3].transform.apply(200.0, 140.0);
        let p = y.round() as usize * 400 + x.round() as usize;
        assert!(raw.planes.iter().any(|pl| pl[p] > SKY + 100.0));

        // Stars stay put and keep their brightness: peak = flux / (2 pi sigma^2).
        let s = field.stars.iter().filter(|s| field.is_interior(s.0, s.1, 40.0)).max_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
        let p = s.1.round() as usize * 400 + s.0.round() as usize;
        let peak = (s.2 / (std::f64::consts::TAU * 4.0)) as f32;
        assert!(img.planes[1][p] - SKY > 0.6 * peak, "star at ({}, {}) lost: {} vs {peak}", s.0, s.1, img.planes[1][p] - SKY);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn interp_stack_needs_no_dither() {
        let (_, inputs, dir) = make_set("interp", 8, false);
        let (img, report) = stack(&inputs, &StackParams { method: Method::Interp, ..StackParams::default() }).unwrap();
        assert_eq!(report.holes, [0.0; 3]);
        for c in 0..3 {
            let (med, sig) = sigma(&img.planes[c]);
            assert!((med - SKY).abs() < 1.5);
            assert!(sig < (SKY + 9.0).sqrt() / 8f32.sqrt(), "channel {c} sigma {sig}");
        }
        // Undithered Bayer stacking leaves three quarters of the red channel empty.
        let (_, bayer) = stack(&inputs, &StackParams::default()).unwrap();
        assert!(bayer.holes[0] > 0.7, "{bayer:?}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn reports_strips_and_stops_when_cancelled() {
        use crate::progress::Progress;
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;
        let (_, inputs, dir) = make_set("cancel", 4, true);
        let params = StackParams { memory_mb: 0, ..StackParams::default() };
        let rows = Mutex::new(Vec::new());
        let levels = AtomicU64::new(0);
        let cancel = AtomicBool::new(false);
        let f = |p: &Progress| match p.stage {
            Stage::StackLevels => {
                levels.fetch_add(1, Ordering::Relaxed);
            }
            Stage::StackRows => {
                rows.lock().unwrap().push(p.done);
                if p.done >= 16 {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            _ => {}
        };
        let err = stack_with(&inputs, &params, &Job::new().on_progress(&f).cancel_flag(&cancel)).unwrap_err();
        assert!(crate::pipeline::is_cancelled(&err));
        assert_eq!(levels.into_inner(), 4);
        assert_eq!(*rows.lock().unwrap(), vec![0, 8, 16]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn winsorized_clipping_drops_outliers_only() {
        let mut v: Vec<(f32, f32)> = [9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 9.7, 10.3, 500.0].iter().map(|&x| (x, 1.0)).collect();
        let sky = Sky { level: 10.0, sigma: 0.2 };
        let m = combine(&mut v, &mut Vec::new(), Some((3.0, 3.0)), sky);
        assert_eq!(v.len(), 8);
        assert!((m - 10.0).abs() < 0.01);
        // Weighted mean of the survivors.
        let mut v = vec![(1.0, 3.0), (5.0, 1.0)];
        assert_eq!(combine(&mut v, &mut Vec::new(), None, sky), 2.0);
        assert!(combine(&mut Vec::new(), &mut Vec::new(), None, sky).is_nan());
        // Too few samples for a sigma: the noise model still removes a hot pixel...
        let mut v = vec![(10.1, 1.0), (9.9, 1.0), (400.0, 1.0)];
        assert!((combine(&mut v, &mut Vec::new(), Some((3.0, 3.0)), sky) - 10.0).abs() < 0.01);
        let mut v = vec![(400.0, 1.0), (10.2, 1.0)];
        assert_eq!(combine(&mut v, &mut Vec::new(), Some((3.0, 3.0)), sky), 10.2);
        // ...but tolerates frame-to-frame variation on a bright star.
        let mut v = vec![(2000.0, 1.0), (2010.0, 1.0), (2400.0, 1.0)];
        combine(&mut v, &mut Vec::new(), Some((3.0, 3.0)), sky);
        assert_eq!(v.len(), 3);
    }
}
