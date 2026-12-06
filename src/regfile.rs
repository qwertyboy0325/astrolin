//! The registration CSV: one row per frame with its verdict, weight, quality figures
//! and source-to-reference transform. Written by `register`, consumed by `stack`.

use crate::quality::{FrameQuality, Verdict};
use crate::register::{Registration, Transform};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

const HEADER: &str = "file,accepted,reason,weight,stars,fwhm,ecc,background,noise,matched,rms,m0,m1,m2,m3,m4,m5,m6,m7,m8";

#[derive(Clone, Debug)]
pub struct Entry {
    pub file: PathBuf,
    pub quality: FrameQuality,
    pub verdict: Verdict,
    /// Present for accepted frames that registered successfully.
    pub registration: Option<Registration>,
}

fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// Split one CSV line, honouring double-quoted fields.
fn split(line: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (Vec::new(), String::new(), false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

pub fn write(path: &Path, entries: &[Entry]) -> Result<()> {
    let mut csv = format!("{HEADER}\n");
    for e in entries {
        let (q, v) = (&e.quality, &e.verdict);
        csv += &format!(
            "{},{},{},{:.4},{},{:.3},{:.3},{:.3},{:.3}",
            quote(&e.file.display().to_string()),
            v.rejected.is_none(),
            quote(v.rejected.as_deref().unwrap_or("")),
            v.weight, q.stars, q.fwhm, q.ecc, q.background, q.noise
        );
        match &e.registration {
            Some(r) => {
                csv += &format!(",{},{:.4}", r.matched, r.rms);
                for m in r.transform.0 {
                    csv += &format!(",{m:e}");
                }
            }
            None => csv += &",".repeat(11),
        }
        csv.push('\n');
    }
    std::fs::write(path, csv).with_context(|| format!("cannot write {}", path.display()))
}

pub fn read(path: &Path) -> Result<Vec<Entry>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        bail!("{}: not an astrolin registration file", path.display());
    }
    let mut out = Vec::new();
    for (n, line) in lines.enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let f = split(line);
        let ctx = || format!("{}: bad row {}", path.display(), n + 2);
        if f.len() != 20 {
            bail!("{}", ctx());
        }
        let num = |i: usize| f[i].parse::<f64>().with_context(ctx);
        let accepted = f[1] == "true";
        let registration = if f[9].is_empty() {
            None
        } else {
            let mut m = [0.0; 9];
            for (k, v) in m.iter_mut().enumerate() {
                *v = num(11 + k)?;
            }
            Some(Registration { transform: Transform(m), matched: num(9)? as usize, rms: num(10)? })
        };
        out.push(Entry {
            file: PathBuf::from(&f[0]),
            quality: FrameQuality { stars: num(4)? as usize, fwhm: num(5)?, ecc: num(6)?, background: num(7)? as f32, noise: num(8)? as f32 },
            verdict: Verdict { rejected: (!accepted).then(|| f[2].clone()), weight: num(3)? },
            registration,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_awkward_names() {
        let q = FrameQuality { stars: 812, fwhm: 4.25, ecc: 0.31, background: 101.5, noise: 5.25 };
        let entries = vec![
            Entry {
                file: PathBuf::from("night 1/a,\"b\".fits"),
                quality: q,
                verdict: Verdict { rejected: None, weight: 0.875 },
                registration: Some(Registration { transform: Transform([1.0, 2e-3, -14.25, -2e-3, 1.0, 9.5, 1e-9, 0.0, 1.0]), matched: 640, rms: 0.125 }),
            },
            Entry { file: PathBuf::from("c.fits"), quality: q, verdict: Verdict { rejected: Some("trailed (ecc 0.91), badly".into()), weight: 0.0 }, registration: None },
        ];
        let p = std::env::temp_dir().join(format!("astrolin_reg_{}.csv", std::process::id()));
        write(&p, &entries).unwrap();
        let back = read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(back[0].file, entries[0].file);
        assert_eq!(back[0].registration.as_ref().unwrap().transform.0, entries[0].registration.as_ref().unwrap().transform.0);
        assert_eq!(back[0].verdict.weight, 0.875);
        assert_eq!(back[1].verdict.rejected, entries[1].verdict.rejected);
        assert!(back[1].registration.is_none());
    }
}
