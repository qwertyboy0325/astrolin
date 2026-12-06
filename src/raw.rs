//! 相機 raw（NEF 等）→ f32 CFA。純 Rust 解碼（rawler），不經去馬賽克、不縮放、不扣黑位。

use crate::CfaFrame;
use anyhow::{anyhow, bail, Context, Result};
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
use std::path::Path;

pub fn load(path: &Path) -> Result<CfaFrame> {
    let img = rawler::decode_file(path)
        .map_err(|e| anyhow!("{e}"))
        .with_context(|| format!("無法解碼 {}", path.display()))?;
    if img.cpp != 1 {
        bail!("{}: 不是單通道 CFA（cpp={}）", path.display(), img.cpp);
    }
    let cfa = match &img.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => cfg.cfa.clone(),
        _ => bail!("{}: 不是 CFA 影像", path.display()),
    };
    if cfa.width != 2 || cfa.height != 2 {
        bail!("{}: 只支援 2x2 Bayer（實際 {}）", path.display(), cfa.name);
    }

    // 只保留有效感光區；裁切原點若為奇數，CFA 與黑位排列要跟著位移。
    let (x0, y0, w, h) = match img.active_area {
        Some(a) => (a.p.x, a.p.y, a.d.w, a.d.h),
        None => (0, 0, img.width, img.height),
    };
    let cfa = cfa.shift(x0, y0);
    let bl = img.blacklevel.shift(x0, y0);
    let levels = bl.as_vec();

    let mut pattern = [0u8; 4];
    let mut black = [0f32; 4];
    for s in 0..4 {
        let (r, c) = (s / 2, s % 2);
        let color = cfa.color_at(r, c);
        if color > 2 {
            bail!("{}: 非 RGB 的 CFA 顏色", path.display());
        }
        pattern[s] = color as u8;
        black[s] = if bl.cpp == 1 && bl.width == 2 && bl.height == 2 { levels[s] } else { levels[0] };
    }
    let white = img.whitelevel.0.first().copied().unwrap_or(0) as f32;

    let mut data = Vec::with_capacity(w * h);
    match &img.data {
        RawImageData::Integer(v) => {
            for r in y0..y0 + h {
                data.extend(v[r * img.width + x0..r * img.width + x0 + w].iter().map(|&p| p as f32));
            }
        }
        RawImageData::Float(v) => {
            for r in y0..y0 + h {
                data.extend_from_slice(&v[r * img.width + x0..r * img.width + x0 + w]);
            }
        }
    }
    Ok(CfaFrame { width: w, height: h, data, pattern, black, white })
}
