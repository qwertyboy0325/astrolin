use anyhow::{bail, Context, Result};
use astrolin::{calib, fits, stats, CfaFrame};
use clap::{Parser, Subcommand};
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
                    "{}: {}x{} ({:.1} MP) {} black={:?} white={}",
                    p.display(), f.width, f.height, (f.width * f.height) as f64 / 1e6, f.pattern_name(), f.black, f.white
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
        Cmd::Stats { stride, files } => {
            for p in &files {
                print_stats(p, &CfaFrame::load(p)?, stride);
            }
        }
    }
    Ok(())
}
