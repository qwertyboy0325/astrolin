//! Camera raw (NEF etc.) -> f32 CFA. Pure-Rust decode (rawler): no demosaic, no scaling, black level left in.

use crate::CfaFrame;
use anyhow::{anyhow, bail, Context, Result};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
use std::path::Path;

pub fn load(path: &Path) -> Result<CfaFrame> {
    let img = rawler::decode_file(path)
        .map_err(|e| anyhow!("{e}"))
        .with_context(|| format!("cannot decode {}", path.display()))?;
    if img.cpp != 1 {
        bail!("{}: not a single-channel CFA (cpp={})", path.display(), img.cpp);
    }
    let cfa = match &img.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => cfg.cfa.clone(),
        _ => bail!("{}: not a CFA image", path.display()),
    };
    if cfa.width != 2 || cfa.height != 2 {
        bail!("{}: only 2x2 Bayer is supported (got {})", path.display(), cfa.name);
    }

    // Keep only the active area; an odd crop origin shifts the CFA and black-level patterns.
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
            bail!("{}: non-RGB CFA colour", path.display());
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
    // Prefer the D65 calibration; fall back to whatever 3x3 matrix the camera profile has.
    let xyz_to_camera = img.color_matrix.get(&Illuminant::D65).or_else(|| img.color_matrix.values().find(|m| m.len() == 9));
    let color_matrix = xyz_to_camera.and_then(|m| <[f32; 9]>::try_from(&m[..]).ok()).and_then(|m| crate::color::camera_to_srgb(&m));
    Ok(CfaFrame { width: w, height: h, data, pattern, black, white, color_matrix })
}
