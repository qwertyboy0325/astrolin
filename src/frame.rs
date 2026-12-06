use anyhow::{bail, Result};
use std::ops::Range;
use std::path::Path;

/// Single-channel Bayer CFA image: f32, row-major, origin at the top left.
///
/// Values are sensor ADU (black level included) or their calibrated linear equivalent; never clamped at zero.
#[derive(Clone, Debug)]
pub struct CfaFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
    /// 2x2 Bayer pattern indexed by `(row % 2) * 2 + (col % 2)`; 0=R 1=G 2=B.
    pub pattern: [u8; 4],
    /// Black level (ADU), indexed like `pattern`. Zero for calibrated frames.
    pub black: [f32; 4],
    /// Saturation level (ADU); 0 if unknown.
    pub white: f32,
    /// White-balanced camera RGB to linear sRGB, when the camera is known.
    pub color_matrix: Option<[f32; 9]>,
}

impl CfaFrame {
    pub fn new(width: usize, height: usize, pattern: [u8; 4]) -> Self {
        Self { width, height, data: vec![0.0; width * height], pattern, black: [0.0; 4], white: 0.0, color_matrix: None }
    }

    /// The 2x2 CFA site (0..4) of pixel (row, col).
    #[inline]
    pub fn site(row: usize, col: usize) -> usize {
        (row & 1) * 2 + (col & 1)
    }

    pub fn pattern_name(&self) -> String {
        self.pattern.iter().map(|&c| ['R', 'G', 'B'][c as usize]).collect()
    }

    pub fn pattern_from_name(name: &str) -> Result<[u8; 4]> {
        let mut p = [0u8; 4];
        let chars: Vec<char> = name.trim().chars().collect();
        if chars.len() != 4 {
            bail!("unsupported Bayer pattern: {name:?}");
        }
        for (i, c) in chars.iter().enumerate() {
            p[i] = match c {
                'R' => 0,
                'G' => 1,
                'B' => 2,
                _ => bail!("unsupported Bayer pattern: {name:?}"),
            };
        }
        Ok(p)
    }

    /// Check that two frames share geometry and CFA pattern.
    pub fn check_compatible(&self, other: &CfaFrame, what: &str) -> Result<()> {
        if self.width != other.width || self.height != other.height {
            bail!(
                "{what} size mismatch: {}x{} vs {}x{}",
                other.width, other.height, self.width, self.height
            );
        }
        if self.pattern != other.pattern {
            bail!("{what} Bayer pattern mismatch: {} vs {}", other.pattern_name(), self.pattern_name());
        }
        Ok(())
    }

    /// All samples of one CFA site (0..4), optionally subsampled by `stride`.
    pub fn site_samples(&self, site: usize, stride: usize) -> Vec<f32> {
        self.site_samples_in(site, 0..self.height, 0..self.width, stride)
    }

    /// Like [`site_samples`](Self::site_samples), restricted to a rectangle.
    pub fn site_samples_in(&self, site: usize, rows: Range<usize>, cols: Range<usize>, stride: usize) -> Vec<f32> {
        let step = 2 * stride.max(1);
        // first row/column inside the region that belongs to this CFA site
        let r0 = rows.start + ((site / 2) ^ (rows.start & 1));
        let c0 = cols.start + ((site % 2) ^ (cols.start & 1));
        let mut out = Vec::new();
        for r in (r0..rows.end.min(self.height)).step_by(step) {
            for c in (c0..cols.end.min(self.width)).step_by(step) {
                out.push(self.data[r * self.width + c]);
            }
        }
        out
    }

    /// Load by extension: `.fits/.fit/.fts` as FITS, anything else through the raw decoder.
    pub fn load(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "fits" | "fit" | "fts" => crate::fits::read(path),
            _ => crate::raw::load(path),
        }
    }
}
