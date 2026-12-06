//! Minimal 32-bit float FITS reader/writer (single HDU; CFA frames and 3-plane RGB).
//!
//! Rows are stored top-down (declared via `ROWORDER`) with a `BAYERPAT` card, so Siril can open the files for comparison.

use crate::CfaFrame;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

const BLOCK: usize = 2880;

fn card(key: &str, value: &str) -> String {
    format!("{:<80}", format!("{key:<8}= {value:>20}"))
}

fn header_block(cards: &[(String, String)]) -> String {
    let mut h: String = cards.iter().map(|(k, v)| card(k, v)).collect();
    h += &format!("{:<80}", "END");
    while h.len() % BLOCK != 0 {
        h.push(' ');
    }
    h
}

fn write_file<'a>(path: &Path, header: &str, planes: impl Iterator<Item = &'a [f32]>) -> Result<()> {
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(header.as_bytes())?;
    let mut n = 0;
    for plane in planes {
        for v in plane {
            w.write_all(&v.to_be_bytes())?;
        }
        n += plane.len() * 4;
    }
    w.write_all(&vec![0u8; (BLOCK - n % BLOCK) % BLOCK])?;
    w.flush()?;
    Ok(())
}

fn kv(k: &str, v: impl Into<String>) -> (String, String) {
    (k.to_owned(), v.into())
}

/// The camera-to-sRGB matrix travels with the data as cards CCM0..CCM8.
fn push_matrix(cards: &mut Vec<(String, String)>, m: &Option<[f32; 9]>) {
    for (i, v) in m.iter().flatten().enumerate() {
        cards.push(kv(&format!("CCM{i}"), format!("{v:.7}")));
    }
}

pub fn write(path: &Path, f: &CfaFrame) -> Result<()> {
    let mut cards = vec![
        kv("SIMPLE", "T"),
        kv("BITPIX", "-32"),
        kv("NAXIS", "2"),
        kv("NAXIS1", f.width.to_string()),
        kv("NAXIS2", f.height.to_string()),
        kv("BAYERPAT", format!("'{:<8}'", f.pattern_name())),
        kv("XBAYROFF", "0"),
        kv("YBAYROFF", "0"),
        kv("ROWORDER", "'TOP-DOWN'"),
    ];
    for (i, b) in f.black.iter().enumerate() {
        cards.push(kv(&format!("BLKLVL{i}"), format!("{b:.4}")));
    }
    cards.push(kv("WHTLVL", format!("{:.1}", f.white)));
    push_matrix(&mut cards, &f.color_matrix);
    write_file(path, &header_block(&cards), std::iter::once(&f.data[..]))
}

/// A demosaic-free RGB image: three full-resolution planes (R, G, B), row-major, top-down.
#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<f32>; 3],
    /// White-balanced camera RGB to linear sRGB; `None` if unknown or already applied.
    pub color_matrix: Option<[f32; 9]>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, planes: std::array::from_fn(|_| vec![0.0; width * height]), color_matrix: None }
    }
}

pub fn write_rgb(path: &Path, img: &RgbImage) -> Result<()> {
    let mut cards = vec![
        kv("SIMPLE", "T"),
        kv("BITPIX", "-32"),
        kv("NAXIS", "3"),
        kv("NAXIS1", img.width.to_string()),
        kv("NAXIS2", img.height.to_string()),
        kv("NAXIS3", "3"),
        kv("ROWORDER", "'TOP-DOWN'"),
    ];
    push_matrix(&mut cards, &img.color_matrix);
    write_file(path, &header_block(&cards), img.planes.iter().map(|p| &p[..]))
}

/// An open FITS file whose pixel rows can be read on demand.
pub struct FitsReader {
    file: File,
    pub path: PathBuf,
    pub width: usize,
    pub height: usize,
    /// 1 for CFA frames, 3 for RGB.
    pub planes: usize,
    pub pattern: Option<[u8; 4]>,
    pub black: [f32; 4],
    pub white: f32,
    pub color_matrix: Option<[f32; 9]>,
    data_offset: u64,
}

impl FitsReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let (mut bitpix, mut naxis, mut w, mut h, mut planes) = (0i64, 0usize, 0usize, 0usize, 1usize);
        let mut pattern = None;
        let mut black = [0f32; 4];
        let mut white = 0f32;
        let (mut ccm, mut ccm_seen) = ([0f32; 9], 0u32);
        let mut block = [0u8; BLOCK];
        let mut data_offset = 0u64;
        'header: loop {
            file.read_exact(&mut block).with_context(|| format!("{}: truncated FITS header", path.display()))?;
            data_offset += BLOCK as u64;
            for c in block.chunks(80) {
                let line = String::from_utf8_lossy(c);
                let key = line[..8].trim();
                if key == "END" {
                    break 'header;
                }
                if line.len() < 10 || &line[8..10] != "= " {
                    continue;
                }
                let raw = line[10..].split('/').next().unwrap_or("").trim();
                let val = raw.trim_matches('\'').trim();
                match key {
                    "BITPIX" => bitpix = val.parse()?,
                    "NAXIS" => naxis = val.parse()?,
                    "NAXIS1" => w = val.parse()?,
                    "NAXIS2" => h = val.parse()?,
                    "NAXIS3" => planes = val.parse()?,
                    "BAYERPAT" => pattern = Some(CfaFrame::pattern_from_name(val)?),
                    "ROWORDER" if val != "TOP-DOWN" => {
                        bail!("{}: only ROWORDER=TOP-DOWN is supported", path.display())
                    }
                    "WHTLVL" => white = val.parse()?,
                    k if k.starts_with("CCM") => {
                        if let Ok(i) = k[3..].parse::<usize>() {
                            if i < 9 {
                                ccm[i] = val.parse()?;
                                ccm_seen |= 1 << i;
                            }
                        }
                    }
                    k if k.starts_with("BLKLVL") => {
                        if let Ok(i) = k[6..].parse::<usize>() {
                            if i < 4 {
                                black[i] = val.parse()?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if bitpix != -32 || !(naxis == 2 || (naxis == 3 && planes == 3)) {
            bail!("{}: only 32-bit float FITS with 2 axes or 3 colour planes is supported (BITPIX={bitpix}, NAXIS={naxis})", path.display());
        }
        Ok(Self { file, path: path.to_owned(), width: w, height: h, planes: if naxis == 2 { 1 } else { planes }, pattern, black, white, color_matrix: (ccm_seen == 0x1FF).then_some(ccm), data_offset })
    }

    /// Read rows `rows` of one plane.
    pub fn read_rows(&mut self, plane: usize, rows: Range<usize>) -> Result<Vec<f32>> {
        let start = self.data_offset + 4 * (plane * self.width * self.height + rows.start * self.width) as u64;
        self.file.seek(SeekFrom::Start(start))?;
        let mut bytes = vec![0u8; rows.len() * self.width * 4];
        self.file.read_exact(&mut bytes).with_context(|| format!("{}: truncated pixel data", self.path.display()))?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
}

pub fn read(path: &Path) -> Result<CfaFrame> {
    let mut r = FitsReader::open(path)?;
    let Some(pattern) = r.pattern else { bail!("{}: missing BAYERPAT", path.display()) };
    if r.planes != 1 {
        bail!("{}: not a CFA frame", path.display());
    }
    let data = r.read_rows(0, 0..r.height)?;
    Ok(CfaFrame { width: r.width, height: r.height, data, pattern, black: r.black, white: r.white, color_matrix: r.color_matrix })
}

pub fn read_rgb(path: &Path) -> Result<RgbImage> {
    let mut r = FitsReader::open(path)?;
    if r.planes != 3 {
        bail!("{}: not an RGB image", path.display());
    }
    let (w, h) = (r.width, r.height);
    Ok(RgbImage { width: w, height: h, planes: [r.read_rows(0, 0..h)?, r.read_rows(1, 0..h)?, r.read_rows(2, 0..h)?], color_matrix: r.color_matrix })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_keeps_negatives_and_metadata() {
        let mut f = CfaFrame::new(5, 3, [1, 2, 0, 1]);
        for (i, v) in f.data.iter_mut().enumerate() {
            *v = i as f32 * 0.37 - 2.5;
        }
        f.black = [1008.0, 1008.25, 1007.5, 1008.0];
        f.white = 15892.0;
        f.color_matrix = Some([1.5, -0.3, -0.2, -0.25, 1.6, -0.35, 0.05, -0.5, 1.45]);
        let p = std::env::temp_dir().join(format!("astrolin_rt_{}.fits", std::process::id()));
        write(&p, &f).unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().len() % BLOCK as u64, 0);
        let g = read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!((g.width, g.height, g.pattern), (5, 3, [1, 2, 0, 1]));
        assert_eq!(g.data, f.data);
        assert_eq!(g.black, f.black);
        assert_eq!(g.white, f.white);
        assert_eq!(g.color_matrix, f.color_matrix);
    }

    #[test]
    fn rgb_roundtrip_and_partial_rows() {
        let mut img = RgbImage::new(4, 6);
        img.color_matrix = Some([1.5, -0.3, -0.2, -0.25, 1.6, -0.35, 0.05, -0.5, 1.45]);
        for (c, p) in img.planes.iter_mut().enumerate() {
            p.iter_mut().enumerate().for_each(|(i, v)| *v = (c * 100 + i) as f32);
        }
        let p = std::env::temp_dir().join(format!("astrolin_rgb_{}.fits", std::process::id()));
        write_rgb(&p, &img).unwrap();
        let back = read_rgb(&p).unwrap();
        assert_eq!(back.planes, img.planes);
        assert_eq!(back.color_matrix, img.color_matrix);
        let mut r = FitsReader::open(&p).unwrap();
        assert_eq!(r.read_rows(2, 2..4).unwrap(), img.planes[2][8..16]);
        std::fs::remove_file(&p).ok();
    }
}
