use anyhow::{bail, Result};
use std::ops::Range;
use std::path::Path;

/// 單通道 Bayer CFA 影像，資料為 f32、row-major、原點在左上。
///
/// 值的單位是感測器 ADU（未扣黑位）或其校正後的線性量；任何階段都不做 0 截斷。
#[derive(Clone, Debug)]
pub struct CfaFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
    /// 2x2 Bayer 排列，索引為 `(row % 2) * 2 + (col % 2)`，值 0=R 1=G 2=B。
    pub pattern: [u8; 4],
    /// 與 `pattern` 相同索引方式的黑位（ADU）。已校正的影格為 0。
    pub black: [f32; 4],
    /// 飽和值（ADU），未知時為 0。
    pub white: f32,
}

impl CfaFrame {
    pub fn new(width: usize, height: usize, pattern: [u8; 4]) -> Self {
        Self { width, height, data: vec![0.0; width * height], pattern, black: [0.0; 4], white: 0.0 }
    }

    /// 像素 (row, col) 所屬的 2x2 CFA 位置（0..4）。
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
            bail!("不支援的 Bayer 排列: {name:?}");
        }
        for (i, c) in chars.iter().enumerate() {
            p[i] = match c {
                'R' => 0,
                'G' => 1,
                'B' => 2,
                _ => bail!("不支援的 Bayer 排列: {name:?}"),
            };
        }
        Ok(p)
    }

    /// 確認兩張影格幾何與 CFA 排列一致。
    pub fn check_compatible(&self, other: &CfaFrame, what: &str) -> Result<()> {
        if self.width != other.width || self.height != other.height {
            bail!(
                "{what} 尺寸不符: {}x{} vs {}x{}",
                other.width, other.height, self.width, self.height
            );
        }
        if self.pattern != other.pattern {
            bail!("{what} Bayer 排列不符: {} vs {}", other.pattern_name(), self.pattern_name());
        }
        Ok(())
    }

    /// 取出某個 CFA 位置（0..4）的所有樣本，可用 `stride` 抽樣。
    pub fn site_samples(&self, site: usize, stride: usize) -> Vec<f32> {
        self.site_samples_in(site, 0..self.height, 0..self.width, stride)
    }

    /// 同 [`site_samples`](Self::site_samples)，但限定在一個矩形區域內。
    pub fn site_samples_in(&self, site: usize, rows: Range<usize>, cols: Range<usize>, stride: usize) -> Vec<f32> {
        let step = 2 * stride.max(1);
        // 區域內第一個屬於該 CFA 位置的列／行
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

    /// 依副檔名載入：`.fits/.fit/.fts` 走 FITS，其餘交給 raw 解碼器。
    pub fn load(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "fits" | "fit" | "fts" => crate::fits::read(path),
            _ => crate::raw::load(path),
        }
    }
}
