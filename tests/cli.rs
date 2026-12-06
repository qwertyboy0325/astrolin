//! End to end through the CLI: synthetic FITS -> master-bias -> master-flat -> calibrate.

use astrolin::{fits, stats, synth::Scene};
use std::path::PathBuf;
use std::process::Command;

fn run(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_astrolin")).args(args).output().unwrap();
    assert!(out.status.success(), "astrolin {args:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn full_calibration_pipeline() {
    let dir = std::env::temp_dir().join(format!("astrolin_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut scene = Scene::new(256, 256, 7);
    let mut write_set = |name: &str, n: usize, make: &mut dyn FnMut(&mut Scene) -> astrolin::CfaFrame| -> Vec<String> {
        (0..n)
            .map(|i| {
                let p: PathBuf = dir.join(format!("{name}_{i:02}.fits"));
                fits::write(&p, &make(&mut scene)).unwrap();
                p.to_str().unwrap().to_owned()
            })
            .collect()
    };
    let biases = write_set("bias", 16, &mut |s| s.bias());
    let flats = write_set("flat", 8, &mut |s| s.flat());
    let lights = write_set("light", 3, &mut |s| s.light(2000.0));

    let p = |n: &str| dir.join(n).to_str().unwrap().to_owned();
    let (mb, mf, out) = (p("master_bias.fits"), p("master_flat.fits"), p("cal"));

    run(&[&["master-bias", "-o", &mb], &biases.iter().map(String::as_str).collect::<Vec<_>>()[..]].concat());
    run(&[&["master-flat", "-o", &mf, "--bias", &mb], &flats.iter().map(String::as_str).collect::<Vec<_>>()[..]].concat());
    run(&[&["calibrate", "-o", &out, "--bias", &mb, "--flat", &mf], &lights.iter().map(String::as_str).collect::<Vec<_>>()[..]].concat());
    run(&["stats", &format!("{out}/light_00_cal.fits")]);

    for i in 0..3 {
        let cal = fits::read(&dir.join(format!("cal/light_{i:02}_cal.fits"))).unwrap();
        for s in stats::site_stats(&cal, 1) {
            assert!((s.corner_ratio - 1.0).abs() < 0.03, "{s:?}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
