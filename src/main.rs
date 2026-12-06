use anyhow::{bail, Context, Result};
use astrolin::detect::{detect, DetectParams, Detection};
use astrolin::quality::{grade, FrameQuality, GradeParams, Verdict};
use astrolin::register::{register, Model, Registration};
use astrolin::stack::{stack, Method, StackInput, StackParams};
use astrolin::background::{self, BackgroundParams};
use astrolin::stretch::{stretch, Curve, Strength, StretchParams, WhiteBalance};
use astrolin::{calib, export, fits, regfile, stats, CfaFrame};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// Deep-sky imaging engine, 32-bit float scene-linear end to end
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show size, Bayer pattern, black and white levels of raw / FITS files
    Info { files: Vec<PathBuf> },
    /// Build a master bias (or master dark): plain mean of raw ADU
    #[command(alias = "master-dark")]
    MasterBias {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Build a normalised master flat (median 1 per CFA channel)
    MasterFlat {
        #[arg(short, long)]
        output: PathBuf,
        /// Master bias (or flat-dark) subtracted from the flats; metadata black level if omitted
        #[arg(long)]
        bias: Option<PathBuf>,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Calibrate lights: (light - dark|bias|black level) / flat, written as 32-bit float CFA FITS, negatives kept
    Calibrate {
        /// Output directory
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, conflicts_with = "dark")]
        bias: Option<PathBuf>,
        /// Master dark matching the lights' exposure / ISO / temperature (already contains the bias)
        #[arg(long)]
        dark: Option<PathBuf>,
        #[arg(long)]
        flat: Option<PathBuf>,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Per-CFA-channel background statistics: noise symmetry, negative fraction, corner/centre ratio
    Stats {
        /// Subsampling stride (1 = every pixel)
        #[arg(long, default_value_t = 1)]
        stride: usize,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Grade frames by star count, FWHM and eccentricity; shows which would be rejected
    Analyze {
        #[command(flatten)]
        grading: Grading,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Grade frames, drop the bad ones and align the rest to a reference at sub-pixel accuracy
    Register {
        /// CSV with per-frame quality, weight and source-to-reference transform
        #[arg(short, long)]
        output: PathBuf,
        /// Reference frame (default: the best-graded frame)
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = ModelArg::Affine)]
        model: ModelArg,
        #[command(flatten)]
        grading: Grading,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Stack the accepted frames of a registration CSV into a 32-bit float RGB FITS
    Stack {
        #[arg(short, long)]
        output: PathBuf,
        /// bayer: real sensor samples only, no interpolation (needs dither or drift).
        /// interp: per-colour bilinear, works without dither or with few frames
        #[arg(long, value_enum, default_value_t = MethodArg::Bayer)]
        method: MethodArg,
        /// Winsorized sigma-clipping thresholds
        #[arg(long, default_value_t = 3.0)]
        sigma_low: f32,
        #[arg(long, default_value_t = 3.0)]
        sigma_high: f32,
        /// Plain weighted mean, no outlier rejection
        #[arg(long)]
        no_rejection: bool,
        /// Approximate memory budget for sample buffers
        #[arg(long, default_value_t = 2048)]
        memory_mb: usize,
        /// The CSV written by `register`
        registration: PathBuf,
    },
    /// Fit and subtract the light-pollution background of a stacked image, in linear space
    Background {
        #[arg(short, long)]
        output: PathBuf,
        /// Polynomial degree of the background surface (1 = plane); keep it low for large nebulae
        #[arg(long, default_value_t = 2)]
        degree: usize,
        /// Sample boxes along the longer side
        #[arg(long, default_value_t = 24)]
        grid: usize,
        /// Drop samples this many sigmas brighter than the fit (stars, nebulosity)
        #[arg(long, default_value_t = 2.5)]
        sigma: f32,
        input: PathBuf,
    },
    /// Colour-preserving stretch of a linear image; writes 16-bit TIFF, float EXR or FITS by extension
    Stretch {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = CurveArg::Arcsinh)]
        curve: CurveArg,
        /// Local intensity `b` of the GHS curve
        #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
        ghs_b: f64,
        /// Stretch strength; if omitted it is solved from --target-background
        #[arg(long)]
        strength: Option<f64>,
        /// Output level (0..0.5) for the sky background when the strength is automatic
        #[arg(long, default_value_t = 0.12)]
        target_background: f64,
        /// White balance: `stars`, `none`, or three multipliers `R,G,B`
        #[arg(long, default_value = "stars")]
        wb: String,
        /// Black point, in sigmas below the sky background
        #[arg(long, default_value_t = 2.8)]
        black_sigma: f32,
        /// Keep the camera's native RGB instead of converting to sRGB primaries
        #[arg(long)]
        no_color_matrix: bool,
        input: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CurveArg {
    Arcsinh,
    Ghs,
}

#[derive(Clone, Copy, ValueEnum)]
enum MethodArg {
    Bayer,
    Interp,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModelArg {
    Affine,
    Homography,
}

#[derive(Args)]
struct Grading {
    /// Star detection threshold in background sigmas
    #[arg(long, default_value_t = 5.0)]
    threshold: f32,
    /// Reject frames whose median star eccentricity exceeds this
    #[arg(long, default_value_t = 0.6)]
    max_ecc: f64,
    /// Reject frames whose FWHM exceeds the set's median by more than this fraction
    #[arg(long, default_value_t = 0.2)]
    fwhm_margin: f64,
    /// Reject frames with fewer stars than this fraction of the set's median
    #[arg(long, default_value_t = 0.5)]
    min_star_fraction: f64,
}

/// Detect stars in every file and grade the set.
fn analyze(files: &[PathBuf], g: &Grading) -> Result<(Vec<Detection>, Vec<FrameQuality>, Vec<Verdict>)> {
    let dp = DetectParams { threshold: g.threshold, ..DetectParams::default() };
    let detections = files
        .par_iter()
        .map(|p| {
            let d = detect(&CfaFrame::load(p)?, &dp);
            eprintln!("{}: {} stars", p.display(), d.candidates);
            Ok(d)
        })
        .collect::<Result<Vec<_>>>()?;
    let quality: Vec<_> = detections.iter().map(FrameQuality::from_detection).collect();
    let gp = GradeParams { max_ecc: g.max_ecc, fwhm_margin: g.fwhm_margin, min_star_fraction: g.min_star_fraction, ..GradeParams::default() };
    let verdicts = grade(&quality, &gp);
    Ok((detections, quality, verdicts))
}

fn print_grades(files: &[PathBuf], quality: &[FrameQuality], verdicts: &[Verdict], regs: Option<&[Option<Registration>]>) {
    println!("  stars    FWHM    ecc      bkg   noise  weight  matched     rms  file");
    for (i, ((p, q), v)) in files.iter().zip(quality).zip(verdicts).enumerate() {
        let reg = match regs.and_then(|r| r[i].as_ref()) {
            Some(r) => format!("{:>7} {:>7.3}", r.matched, r.rms),
            None => format!("{:>7} {:>7}", "-", "-"),
        };
        let note = v.rejected.as_ref().map(|r| format!("  REJECTED: {r}")).unwrap_or_default();
        println!(
            "  {:>5} {:>7.2} {:>6.2} {:>8.1} {:>7.2} {:>7.3}  {reg}  {}{note}",
            q.stars, q.fwhm, q.ecc, q.background, q.noise, v.weight, p.display()
        );
    }
    let kept = verdicts.iter().filter(|v| v.rejected.is_none()).count();
    println!("{kept} of {} frames accepted", files.len());
}

fn load_opt(p: &Option<PathBuf>) -> Result<Option<CfaFrame>> {
    p.as_deref().map(CfaFrame::load).transpose()
}

fn loader(files: &[PathBuf]) -> impl Iterator<Item = Result<CfaFrame>> + '_ {
    files.iter().enumerate().map(move |(i, p)| {
        eprintln!("[{}/{}] {}", i + 1, files.len(), p.display());
        CfaFrame::load(p)
    })
}

fn print_stats(path: &Path, f: &CfaFrame, stride: usize) {
    println!("{}  ({}x{} {})", path.display(), f.width, f.height, f.pattern_name());
    println!("  site        median sig(MAD)   sig_lo   sig_hi   neg%  corner/center        min        max");
    for s in stats::site_stats(f, stride) {
        println!(
            "  {}{}     {:>10.3} {:>8.3} {:>8.3} {:>8.3} {:>6.2} {:>14.4} {:>10.2} {:>10.2}",
            s.color, s.site, s.median, s.sigma_mad, s.sigma_lo, s.sigma_hi, 100.0 * s.neg_frac, s.corner_ratio, s.min, s.max
        );
    }
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Info { files } => {
            for p in &files {
                let f = CfaFrame::load(p)?;
                println!(
                    "{}: {}x{} ({:.1} MP) {} black={:?} white={} camera matrix: {}",
                    p.display(), f.width, f.height, (f.width * f.height) as f64 / 1e6, f.pattern_name(), f.black, f.white,
                    if f.color_matrix.is_some() { "yes" } else { "no" }
                );
            }
        }
        Cmd::MasterBias { output, files } => {
            let m = calib::master_bias(loader(&files))?;
            fits::write(&output, &m)?;
            print_stats(&output, &m, 4);
        }
        Cmd::MasterFlat { output, bias, files } => {
            let bias = load_opt(&bias)?;
            let m = calib::master_flat(loader(&files), bias.as_ref())?;
            fits::write(&output, &m)?;
            print_stats(&output, &m, 4);
        }
        Cmd::Calibrate { output, bias, dark, flat, files } => {
            let pedestal = load_opt(&dark.or(bias))?;
            let flat = load_opt(&flat)?;
            if pedestal.is_none() {
                eprintln!("note: no bias/dark given, subtracting the metadata black level");
            }
            std::fs::create_dir_all(&output).with_context(|| format!("cannot create {}", output.display()))?;
            let results: Vec<Result<PathBuf>> = files
                .par_iter()
                .map(|p| {
                    let mut f = CfaFrame::load(p)?;
                    calib::calibrate(&mut f, pedestal.as_ref(), flat.as_ref()).with_context(|| p.display().to_string())?;
                    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
                    let out = output.join(format!("{stem}_cal.fits"));
                    fits::write(&out, &f)?;
                    eprintln!("{} -> {}", p.display(), out.display());
                    Ok(out)
                })
                .collect();
            let failed: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
            for e in &failed {
                eprintln!("error: {e:#}");
            }
            if !failed.is_empty() {
                bail!("{} of {} frames failed to calibrate", failed.len(), files.len());
            }
        }
        Cmd::Analyze { grading, files } => {
            let (_, quality, verdicts) = analyze(&files, &grading)?;
            print_grades(&files, &quality, &verdicts, None);
        }
        Cmd::Register { output, reference, model, grading, files } => {
            let (detections, quality, mut verdicts) = analyze(&files, &grading)?;
            let reference = match reference {
                Some(r) => {
                    let Some(i) = files.iter().position(|f| *f == r) else { bail!("reference {} is not among the input files", r.display()) };
                    if let Some(why) = &verdicts[i].rejected {
                        bail!("reference {} was rejected: {why}", r.display());
                    }
                    i
                }
                None => {
                    let best = (0..files.len()).max_by(|&a, &b| verdicts[a].weight.total_cmp(&verdicts[b].weight));
                    match best {
                        Some(i) if verdicts[i].rejected.is_none() => i,
                        _ => bail!("no usable frame to register against"),
                    }
                }
            };
            eprintln!("reference: {}", files[reference].display());
            let model = match model {
                ModelArg::Affine => Model::Affine,
                ModelArg::Homography => Model::Homography,
            };
            let results: Vec<Option<Result<Registration>>> = (0..files.len())
                .into_par_iter()
                .map(|i| verdicts[i].rejected.is_none().then(|| register(&detections[reference].stars, &detections[i].stars, model)))
                .collect();
            let mut regs = Vec::new();
            for (i, r) in results.into_iter().enumerate() {
                regs.push(match r {
                    Some(Ok(reg)) => Some(reg),
                    Some(Err(e)) => {
                        verdicts[i] = Verdict { rejected: Some(format!("registration failed: {e}")), weight: 0.0 };
                        None
                    }
                    None => None,
                });
            }
            print_grades(&files, &quality, &verdicts, Some(&regs));

            let entries: Vec<regfile::Entry> = (0..files.len())
                .map(|i| regfile::Entry { file: files[i].clone(), quality: quality[i], verdict: verdicts[i].clone(), registration: regs[i].clone() })
                .collect();
            regfile::write(&output, &entries)?;
            eprintln!("wrote {}", output.display());
        }
        Cmd::Stack { output, method, sigma_low, sigma_high, no_rejection, memory_mb, registration } => {
            let entries = regfile::read(&registration)?;
            let inputs: Vec<StackInput> = entries
                .iter()
                .filter(|e| e.verdict.rejected.is_none())
                .filter_map(|e| Some(StackInput { path: e.file.clone(), weight: e.verdict.weight as f32, transform: e.registration.as_ref()?.transform }))
                .collect();
            eprintln!("stacking {} of {} frames", inputs.len(), entries.len());
            let method = match method {
                MethodArg::Bayer => Method::Bayer,
                MethodArg::Interp => Method::Interp,
            };
            let params = StackParams { method, rejection: (!no_rejection).then_some((sigma_low, sigma_high)), memory_mb };
            let (img, report) = stack(&inputs, &params)?;
            fits::write_rgb(&output, &img)?;
            println!("{}  ({}x{} RGB, {} frames, {} rows per strip)", output.display(), img.width, img.height, report.frames, report.rows_per_strip);
            println!("  rejected samples: {:.3}%", 100.0 * report.rejected);
            println!("  channel     median   sig(MAD)  holes filled");
            for (c, name) in ["R", "G", "B"].iter().enumerate() {
                let mut v: Vec<f32> = img.planes[c].iter().step_by(7).copied().collect();
                let med = stats::median(&mut v);
                v.iter_mut().for_each(|x| *x = (*x - med).abs());
                println!("  {name}       {med:>10.3} {:>10.3} {:>12.3}%", 1.4826 * stats::median(&mut v), 100.0 * report.holes[c]);
            }
            if report.holes.iter().any(|&h| h > 0.05) {
                eprintln!("note: many pixels never saw every colour; the frames are barely dithered. Consider --method interp");
            }
        }
        Cmd::Background { output, degree, grid, sigma, input } => {
            let mut img = fits::read_rgb(&input)?;
            let surfaces = background::remove(&mut img, &BackgroundParams { degree, grid, sigma })?;
            fits::write_rgb(&output, &img)?;
            println!("{}", output.display());
            println!("  channel  sky samples  background (corners TL TR BL BR, centre)");
            let (w, h) = (img.width, img.height);
            for (s, name) in surfaces.iter().zip(["R", "G", "B"]) {
                let at = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 2, h / 2)].map(|(x, y)| format!("{:.1}", s.at(x, y)));
                println!("  {name}        {:>4}/{:<4}   {}", s.samples_used, s.samples_total, at.join("  "));
            }
        }
        Cmd::Stretch { output, curve, ghs_b, strength, target_background, wb, black_sigma, no_color_matrix, input } => {
            let white_balance = match wb.as_str() {
                "stars" => WhiteBalance::Stars,
                "none" => WhiteBalance::None,
                other => {
                    let m: Vec<f32> = other.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().with_context(|| format!("bad --wb value {other:?}"))?;
                    let [r, g, b] = m[..] else { bail!("--wb needs `stars`, `none` or three numbers R,G,B") };
                    WhiteBalance::Manual([r, g, b])
                }
            };
            let params = StretchParams {
                curve: match curve {
                    CurveArg::Arcsinh => Curve::Arcsinh,
                    CurveArg::Ghs => Curve::Ghs { b: ghs_b },
                },
                strength: strength.map_or(Strength::Auto { target_background }, Strength::Manual),
                white_balance,
                black_sigma,
                color_matrix: !no_color_matrix,
            };
            let mut img = fits::read_rgb(&input)?;
            let rep = stretch(&mut img, &params)?;
            export::write(&output, &img)?;
            println!("{}  ({}x{})", output.display(), img.width, img.height);
            println!("  sky level R,G,B:   {:.2}, {:.2}, {:.2}", rep.sky[0], rep.sky[1], rep.sky[2]);
            println!("  white balance:     {:.3}, {:.3}, {:.3}", rep.white_balance[0], rep.white_balance[1], rep.white_balance[2]);
            println!("  camera matrix:     {}", if rep.color_matrix { "applied (camera RGB -> sRGB primaries)" } else { "not applied" });
            println!("  white point:       {:.1}", rep.white);
            println!("  strength:          {:.4}", rep.strength);
            println!("  sky background:    {:.5} -> {:.3}", rep.background_in, rep.background_out);
        }
        Cmd::Stats { stride, files } => {
            for p in &files {
                print_stats(p, &CfaFrame::load(p)?, stride);
            }
        }
    }
    Ok(())
}
