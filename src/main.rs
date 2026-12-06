use anyhow::{bail, Context, Result};
use astrolin::{calib, fits, stats, CfaFrame};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// 全程 32-bit float scene-linear 的深空影像引擎
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 顯示 raw / FITS 的尺寸、Bayer 排列、黑白位
    Info { files: Vec<PathBuf> },
    /// 疊出 master bias（或 master dark）：原始 ADU 直接平均
    #[command(alias = "master-dark")]
    MasterBias {
        #[arg(short, long)]
        output: PathBuf,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// 疊出正規化的 master flat（各 CFA 通道中位數 = 1）
    MasterFlat {
        #[arg(short, long)]
        output: PathBuf,
        /// 用來扣 flat 基底的 master bias（或 flat-dark）；省略則扣 metadata 黑位
        #[arg(long)]
        bias: Option<PathBuf>,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// 校正 light：(light − dark|bias|黑位) ÷ flat，輸出 32-bit float CFA FITS，不截斷負值
    Calibrate {
        /// 輸出資料夾
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, conflicts_with = "dark")]
        bias: Option<PathBuf>,
        /// 與 light 同曝光／ISO／溫度的 master dark（已內含 bias）
        #[arg(long)]
        dark: Option<PathBuf>,
        #[arg(long)]
        flat: Option<PathBuf>,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// 各 CFA 通道的背景統計：雜訊對稱性、負值比例、四角／中央亮度比
    Stats {
        /// 抽樣間隔（1 = 全部像素）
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
    println!("  site        median   σ(MAD)     σ_lo     σ_hi   neg%  corner/center        min        max");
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
                eprintln!("注意：未提供 bias/dark，改扣 metadata 黑位");
            }
            std::fs::create_dir_all(&output).with_context(|| format!("無法建立 {}", output.display()))?;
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
                eprintln!("錯誤: {e:#}");
            }
            if !failed.is_empty() {
                bail!("{} / {} 張校正失敗", failed.len(), files.len());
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
