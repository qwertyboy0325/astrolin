//! Multi-file steps of the pipeline, as the CLI runs them, with progress and cancellation.
//!
//! Each function here works on a list of files and takes a [`Job`]. A front end calls these
//! instead of repeating the per-file loops itself. Single-image steps (`stack`, background
//! removal, stretch) live in their own modules.

use crate::detect::{detect, DetectParams, Detection};
use crate::progress::{Cancelled, Job, Stage};
use crate::quality::{grade, FrameQuality, GradeParams, Verdict};
use crate::register::{register, Model, Registration};
use crate::{calib, fits, regfile, CfaFrame};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// Loads `files` one at a time, reporting each and stopping with [`Cancelled`] when asked.
fn frames<'a>(files: &'a [PathBuf], job: &'a Job) -> impl Iterator<Item = Result<CfaFrame>> + 'a {
    files.iter().enumerate().map(move |(i, p)| {
        job.check()?;
        let f = CfaFrame::load(p)?;
        job.report(Stage::Master, i + 1, files.len(), Some(p));
        Ok(f)
    })
}

/// Master bias or dark from raw / FITS files. See [`calib::master_bias`].
pub fn master_bias(files: &[PathBuf], job: &Job) -> Result<CfaFrame> {
    calib::master_bias(frames(files, job))
}

/// Normalised master flat from raw / FITS files. See [`calib::master_flat`].
pub fn master_flat(files: &[PathBuf], pedestal: Option<&CfaFrame>, job: &Job) -> Result<CfaFrame> {
    calib::master_flat(frames(files, job), pedestal)
}

/// Where [`calibrate`] writes the calibrated copy of `light`.
pub fn calibrated_path(out_dir: &Path, light: &Path) -> PathBuf {
    let stem = light.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
    out_dir.join(format!("{stem}_cal.fits"))
}

/// Calibrates every light into `out_dir` as 32-bit float CFA FITS, in parallel.
///
/// Returns one result per input, in order: the output path, or why that frame failed.
/// The outer error is for problems with the whole batch, including [`Cancelled`].
pub fn calibrate(
    files: &[PathBuf],
    out_dir: &Path,
    pedestal: Option<&CfaFrame>,
    flat: Option<&CfaFrame>,
    job: &Job,
) -> Result<Vec<Result<PathBuf>>> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("cannot create {}", out_dir.display()))?;
    let counter = job.counter(Stage::Calibrate, files.len());
    let results = files
        .par_iter()
        .map(|p| {
            job.check()?;
            let mut f = CfaFrame::load(p)?;
            calib::calibrate(&mut f, pedestal, flat).with_context(|| p.display().to_string())?;
            let out = calibrated_path(out_dir, p);
            fits::write(&out, &f)?;
            counter.tick(Some(p));
            Ok(out)
        })
        .collect();
    job.check()?;
    Ok(results)
}

/// Stars and grades for a set of frames, index-aligned with the input files.
#[derive(Clone, Debug)]
pub struct Analysis {
    pub detections: Vec<Detection>,
    pub quality: Vec<FrameQuality>,
    pub verdicts: Vec<Verdict>,
}

/// Detects stars in every file (in parallel) and grades the set.
pub fn analyze(files: &[PathBuf], detect_params: &DetectParams, grade_params: &GradeParams, job: &Job) -> Result<Analysis> {
    let counter = job.counter(Stage::Detect, files.len());
    let detections = files
        .par_iter()
        .map(|p| {
            job.check()?;
            let d = detect(&CfaFrame::load(p)?, detect_params);
            counter.tick(Some(p));
            Ok(d)
        })
        .collect::<Result<Vec<_>>>()?;
    let quality: Vec<_> = detections.iter().map(FrameQuality::from_detection).collect();
    let verdicts = grade(&quality, grade_params);
    Ok(Analysis { detections, quality, verdicts })
}

/// Picks the reference frame: `wanted` if given (it must be accepted), else the best-weighted accepted frame.
pub fn choose_reference(files: &[PathBuf], verdicts: &[Verdict], wanted: Option<&Path>) -> Result<usize> {
    match wanted {
        Some(r) => {
            let Some(i) = files.iter().position(|f| f == r) else { bail!("reference {} is not among the input files", r.display()) };
            if let Some(why) = &verdicts[i].rejected {
                bail!("reference {} was rejected: {why}", r.display());
            }
            Ok(i)
        }
        None => match (0..files.len()).max_by(|&a, &b| verdicts[a].weight.total_cmp(&verdicts[b].weight)) {
            Some(i) if verdicts[i].rejected.is_none() => Ok(i),
            _ => bail!("no usable frame to register against"),
        },
    }
}

/// Aligns every accepted frame of `analysis` to frame `reference`, in parallel.
///
/// Frames that fail to register are marked rejected. Returns one entry per input file, ready
/// for [`regfile::write`] and for stacking.
pub fn register_all(files: &[PathBuf], analysis: &Analysis, reference: usize, model: Model, job: &Job) -> Result<Vec<regfile::Entry>> {
    let Analysis { detections, quality, verdicts } = analysis;
    let todo = verdicts.iter().filter(|v| v.rejected.is_none()).count();
    let counter = job.counter(Stage::Register, todo);
    let results: Vec<Option<Result<Registration>>> = (0..files.len())
        .into_par_iter()
        .map(|i| {
            verdicts[i].rejected.is_none().then(|| {
                job.check()?;
                let r = register(&detections[reference].stars, &detections[i].stars, model);
                counter.tick(Some(&files[i]));
                r
            })
        })
        .collect();
    job.check()?;
    Ok(results
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let (verdict, registration) = match r {
                Some(Ok(reg)) => (verdicts[i].clone(), Some(reg)),
                Some(Err(e)) => (Verdict { rejected: Some(format!("registration failed: {e}")), weight: 0.0 }, None),
                None => (verdicts[i].clone(), None),
            };
            regfile::Entry { file: files[i].clone(), quality: quality[i], verdict, registration }
        })
        .collect())
}

/// True if `err` (or anything in its chain) means the work was cancelled.
pub fn is_cancelled(err: &anyhow::Error) -> bool {
    err.chain().any(|e| e.is::<Cancelled>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Progress;
    use crate::synth::Scene;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    fn write_set(dir: &Path, name: &str, n: usize, mut make: impl FnMut() -> CfaFrame) -> Vec<PathBuf> {
        (0..n)
            .map(|i| {
                let p = dir.join(format!("{name}_{i:02}.fits"));
                fits::write(&p, &make()).unwrap();
                p
            })
            .collect()
    }

    #[test]
    fn calibrate_reports_every_frame_and_stops_when_cancelled() {
        let dir = std::env::temp_dir().join(format!("astrolin_pipe_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut scene = Scene::new(64, 64, 3);
        let biases = write_set(&dir, "bias", 4, || scene.bias());
        let lights = write_set(&dir, "light", 5, || scene.light(1500.0));

        let seen = Mutex::new(Vec::new());
        let f = |p: &Progress| seen.lock().unwrap().push((p.stage, p.done, p.total));
        let job = Job::new().on_progress(&f);
        let bias = master_bias(&biases, &job).unwrap();
        let out = dir.join("cal");
        let results = calibrate(&lights, &out, Some(&bias), None, &job).unwrap();
        assert!(results.iter().all(Result::is_ok));
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.iter().filter(|s| s.0 == Stage::Master).count(), 4);
        let mut cal: Vec<_> = seen.iter().filter(|s| s.0 == Stage::Calibrate).map(|s| s.1).collect();
        cal.sort();
        assert_eq!(cal, vec![1, 2, 3, 4, 5]);

        let cancel = AtomicBool::new(true);
        let job = Job::new().cancel_flag(&cancel);
        assert!(is_cancelled(&master_bias(&biases, &job).unwrap_err()));
        assert!(is_cancelled(&calibrate(&lights, &out, Some(&bias), None, &job).unwrap_err()));
        cancel.store(false, Ordering::Relaxed);
        std::fs::remove_dir_all(&dir).ok();
    }
}
