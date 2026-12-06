//! 最小的 32-bit float FITS 讀寫（單一 HDU、2 軸）。
//!
//! 列順序為 top-down（寫入 `ROWORDER`），並附 `BAYERPAT`，Siril 可直接開啟比對。

use crate::CfaFrame;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const BLOCK: usize = 2880;

fn card(key: &str, value: &str) -> String {
    format!("{:<80}", format!("{key:<8}= {value:>20}"))
}

pub fn write(path: &Path, f: &CfaFrame) -> Result<()> {
    let mut h = String::new();
    h += &card("SIMPLE", "T");
    h += &card("BITPIX", "-32");
    h += &card("NAXIS", "2");
    h += &card("NAXIS1", &f.width.to_string());
    h += &card("NAXIS2", &f.height.to_string());
    h += &card("BAYERPAT", &format!("'{:<8}'", f.pattern_name()));
    h += &card("XBAYROFF", "0");
    h += &card("YBAYROFF", "0");
    h += &card("ROWORDER", "'TOP-DOWN'");
    for (i, b) in f.black.iter().enumerate() {
        h += &card(&format!("BLKLVL{i}"), &format!("{b:.4}"));
    }
    h += &card("WHTLVL", &format!("{:.1}", f.white));
    h += &format!("{:<80}", "END");
    while h.len() % BLOCK != 0 {
        h.push(' ');
    }

    let file = File::create(path).with_context(|| format!("無法建立 {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(h.as_bytes())?;
    for v in &f.data {
        w.write_all(&v.to_be_bytes())?;
    }
    let pad = (BLOCK - (f.data.len() * 4) % BLOCK) % BLOCK;
    w.write_all(&vec![0u8; pad])?;
    w.flush()?;
    Ok(())
}

pub fn read(path: &Path) -> Result<CfaFrame> {
    let file = File::open(path).with_context(|| format!("無法開啟 {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let (mut bitpix, mut naxis, mut w, mut h) = (0i64, 0usize, 0usize, 0usize);
    let mut pattern = None;
    let mut black = [0f32; 4];
    let mut white = 0f32;
    let mut block = [0u8; BLOCK];
    'header: loop {
        r.read_exact(&mut block).with_context(|| format!("{}: FITS 標頭不完整", path.display()))?;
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
                "BAYERPAT" => pattern = Some(CfaFrame::pattern_from_name(val)?),
                "ROWORDER" if val != "TOP-DOWN" => {
                    bail!("{}: 只支援 ROWORDER=TOP-DOWN", path.display())
                }
                "WHTLVL" => white = val.parse()?,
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
    if bitpix != -32 || naxis != 2 {
        bail!("{}: 只支援 2 軸 32-bit float FITS（BITPIX={bitpix}, NAXIS={naxis}）", path.display());
    }
    let Some(pattern) = pattern else { bail!("{}: 缺少 BAYERPAT", path.display()) };
    let mut bytes = vec![0u8; w * h * 4];
    r.read_exact(&mut bytes).with_context(|| format!("{}: 像素資料不完整", path.display()))?;
    let data = bytes.chunks_exact(4).map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(CfaFrame { width: w, height: h, data, pattern, black, white })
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
        let p = std::env::temp_dir().join(format!("astrolin_rt_{}.fits", std::process::id()));
        write(&p, &f).unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().len() % BLOCK as u64, 0);
        let g = read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!((g.width, g.height, g.pattern), (5, 3, [1, 2, 0, 1]));
        assert_eq!(g.data, f.data);
        assert_eq!(g.black, f.black);
        assert_eq!(g.white, f.white);
    }
}
