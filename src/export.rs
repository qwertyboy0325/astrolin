//! Hand-off formats: 16-bit TIFF and 32-bit float OpenEXR (or FITS), chosen by extension.

use crate::fits::{self, RgbImage};
use anyhow::{anyhow, bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write `img` (values in 0..=1 for TIFF) as `.tif`/`.tiff`, `.exr` or `.fits`.
pub fn write(path: &Path, img: &RgbImage) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "tif" | "tiff" => write_tiff16(path, img),
        "exr" => write_exr(path, img),
        "fits" | "fit" | "fts" => fits::write_rgb(path, img),
        _ => bail!("{}: unknown output format (use .tif, .exr or .fits)", path.display()),
    }
}

/// Baseline uncompressed 16-bit RGB TIFF, little-endian, one strip.
pub fn write_tiff16(path: &Path, img: &RgbImage) -> Result<()> {
    let (w, h) = (img.width as u32, img.height as u32);
    let data_len = img.width as u64 * img.height as u64 * 6;
    if data_len > u32::MAX as u64 - 1024 {
        bail!("image too large for a classic TIFF");
    }
    let data_len = data_len as u32;
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);

    // Layout: header (8) | pixels | BitsPerSample (6) | resolution rational (8) | IFD.
    let (bits_at, res_at) = (8 + data_len, 8 + data_len + 6);
    let ifd_at = res_at + 8;
    out.write_all(b"II*\0")?;
    out.write_all(&ifd_at.to_le_bytes())?;
    for i in 0..img.width * img.height {
        for plane in &img.planes {
            let v = (plane[i].clamp(0.0, 1.0) * 65535.0).round() as u16;
            out.write_all(&v.to_le_bytes())?;
        }
    }
    for _ in 0..3 {
        out.write_all(&16u16.to_le_bytes())?;
    }
    out.write_all(&72u32.to_le_bytes())?;
    out.write_all(&1u32.to_le_bytes())?;

    // (tag, type, count, value): type 3 = SHORT, 4 = LONG, 5 = RATIONAL.
    let entries: [(u16, u16, u32, u32); 13] = [
        (256, 4, 1, w),          // ImageWidth
        (257, 4, 1, h),          // ImageLength
        (258, 3, 3, bits_at),    // BitsPerSample
        (259, 3, 1, 1),          // Compression: none
        (262, 3, 1, 2),          // PhotometricInterpretation: RGB
        (273, 4, 1, 8),          // StripOffsets
        (277, 3, 1, 3),          // SamplesPerPixel
        (278, 4, 1, h),          // RowsPerStrip
        (279, 4, 1, data_len),   // StripByteCounts
        (282, 5, 1, res_at),     // XResolution
        (283, 5, 1, res_at),     // YResolution
        (284, 3, 1, 1),          // PlanarConfiguration: interleaved
        (296, 3, 1, 2),          // ResolutionUnit: inch
    ];
    out.write_all(&(entries.len() as u16).to_le_bytes())?;
    for (tag, ty, count, value) in entries {
        out.write_all(&tag.to_le_bytes())?;
        out.write_all(&ty.to_le_bytes())?;
        out.write_all(&count.to_le_bytes())?;
        out.write_all(&value.to_le_bytes())?; // a SHORT sits in the low bytes, as little-endian requires
    }
    out.write_all(&0u32.to_le_bytes())?;
    out.flush()?;
    Ok(())
}

pub fn write_exr(path: &Path, img: &RgbImage) -> Result<()> {
    let w = img.width;
    exr::prelude::write_rgb_file(path, img.width, img.height, |x, y| {
        let i = y * w + x;
        (img.planes[0][i], img.planes[1][i], img.planes[2][i])
    })
    .map_err(|e| anyhow!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient() -> RgbImage {
        let mut img = RgbImage::new(7, 5);
        for (c, p) in img.planes.iter_mut().enumerate() {
            p.iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32 / 34.0) * [1.0, 0.5, 0.25][c]);
        }
        img
    }

    #[test]
    fn tiff_structure_and_pixels() {
        let img = gradient();
        let p = std::env::temp_dir().join(format!("astrolin_{}.tif", std::process::id()));
        write(&p, &img).unwrap();
        let b = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(&b[..4], b"II*\0");
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let u16_at = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap());
        let ifd = u32_at(4);
        assert_eq!(u16_at(ifd), 13);
        assert_eq!(b.len(), ifd + 2 + 13 * 12 + 4);
        // Tags must be in ascending order; check width and the strip offset.
        let tags: Vec<u16> = (0..13).map(|i| u16_at(ifd + 2 + i * 12)).collect();
        assert!(tags.windows(2).all(|t| t[0] < t[1]));
        assert_eq!(u32_at(ifd + 2 + 8), 7);
        // Last pixel: full-scale red, half green, quarter blue.
        let last = 8 + (7 * 5 - 1) * 6;
        assert_eq!([u16_at(last), u16_at(last + 2), u16_at(last + 4)], [65535, 32768, 16384]);
    }

    #[test]
    fn exr_roundtrip() {
        let img = gradient();
        let p = std::env::temp_dir().join(format!("astrolin_{}.exr", std::process::id()));
        write(&p, &img).unwrap();
        let back = exr::prelude::read_first_rgba_layer_from_file(
            &p,
            |size, _| vec![[0f32; 3]; size.width() * size.height()],
            |px: &mut Vec<[f32; 3]>, pos, (r, g, b, _): (f32, f32, f32, f32)| px[pos.y() * 7 + pos.x()] = [r, g, b],
        )
        .unwrap();
        std::fs::remove_file(&p).ok();
        for (i, px) in back.layer_data.channel_data.pixels.iter().enumerate() {
            assert_eq!(*px, [img.planes[0][i], img.planes[1][i], img.planes[2][i]]);
        }
        assert!(write(Path::new("x.png"), &img).is_err());
    }
}
