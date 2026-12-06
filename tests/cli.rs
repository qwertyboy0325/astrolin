//! End to end through the CLI: synthetic FITS -> master-bias -> master-flat -> calibrate.

use astrolin::synth::{Scene, Shot, StarField};
use astrolin::{fits, stats};
use std::path::PathBuf;
use std::process::Command;

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_astrolin")).args(args).output().unwrap();
    assert!(out.status.success(), "astrolin {args:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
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

#[test]
fn register_stack_and_finish() {
    let dir = std::env::temp_dir().join(format!("astrolin_reg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let field = StarField::new(800, 600, 150, 51);
    let mut shots: Vec<Shot> =
        (0..6).map(|i| Shot { dx: 4.3 * i as f64, dy: -2.7 * i as f64, rot_deg: 0.05 * i as f64, seed: i, ..Shot::default() }).collect();
    shots[3] = Shot { sigma_major: 5.0, sigma_minor: 2.0, trail_deg: 20.0, seed: 3, ..Shot::default() };
    let files: Vec<String> = shots
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let p = dir.join(format!("light_{i}.fits"));
            // As if decoded from a raw file: the camera matrix must survive to the final stretch.
            let mut f = field.render(s);
            f.color_matrix = Some([1.6, -0.4, -0.2, -0.3, 1.7, -0.4, 0.0, -0.6, 1.6]);
            fits::write(&p, &f).unwrap();
            p.to_str().unwrap().to_owned()
        })
        .collect();
    let csv_path = dir.join("registration.csv");
    let mut args = vec!["register", "-o", csv_path.to_str().unwrap(), "--reference", &files[0]];
    args.extend(files.iter().map(String::as_str));
    let stdout = run(&args);
    assert!(stdout.contains("5 of 6 frames accepted"), "{stdout}");

    let csv = std::fs::read_to_string(&csv_path).unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().skip(1).map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[3][1], "false");
    assert!(rows[3][2].contains("trailed"));
    for i in [0, 1, 2, 4, 5] {
        assert_eq!(rows[i][1], "true");
        let m: Vec<f64> = rows[i][11..20].iter().map(|v| v.parse().unwrap()).collect();
        // The frame centre must map back to where it came from in the reference.
        let (fx, fy) = field.project(&shots[i], 400.0, 300.0);
        let w = m[6] * fx + m[7] * fy + m[8];
        let (x, y) = ((m[0] * fx + m[1] * fy + m[2]) / w, (m[3] * fx + m[4] * fy + m[5]) / w);
        assert!((x - 400.0).hypot(y - 300.0) < 0.1, "frame {i}: ({x}, {y})");
    }

    // Stack straight from the CSV: the trailed frame is left out.
    let out = dir.join("stack.fits");
    let stdout = run(&["stack", "-o", out.to_str().unwrap(), csv_path.to_str().unwrap()]);
    assert!(stdout.contains("5 frames"), "{stdout}");
    let img = fits::read_rgb(&out).unwrap();
    assert_eq!((img.width, img.height), (800, 600));
    for plane in &img.planes {
        let mut v = plane.clone();
        assert!((stats::median(&mut v) - 100.0).abs() < 2.0);
    }
    // The brightest interior star sits where the reference frame has it.
    let s = field.stars.iter().filter(|s| field.is_interior(s.0, s.1, 40.0)).max_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
    let g = img.planes[1][s.1.round() as usize * 800 + s.0.round() as usize];
    assert!(g - 100.0 > 0.6 * (s.2 / (std::f64::consts::TAU * 4.0)) as f32, "star missing from the stack: {g}");

    // Finish the pipeline: background removal, then stretch to TIFF and EXR.
    let flat = dir.join("flat.fits");
    run(&["background", "-o", flat.to_str().unwrap(), out.to_str().unwrap()]);
    let lin = fits::read_rgb(&flat).unwrap();
    assert!(stats::median(&mut lin.planes[1].clone()).abs() < 1.0);
    let tif = dir.join("final.tif");
    let stdout = run(&["stretch", "-o", tif.to_str().unwrap(), flat.to_str().unwrap()]);
    assert!(stdout.contains("-> 0.120"), "{stdout}");
    assert!(stdout.contains("camera matrix:     applied"), "{stdout}");
    assert!(lin.color_matrix.is_some());
    assert_eq!(std::fs::metadata(&tif).unwrap().len(), 8 + 800 * 600 * 6 + 14 + 2 + 13 * 12 + 4);
    let exr = dir.join("final.exr");
    run(&["stretch", "-o", exr.to_str().unwrap(), "--curve", "ghs", "--ghs-b", "-0.5", "--wb", "1.2,1,1.5", flat.to_str().unwrap()]);
    assert!(std::fs::metadata(&exr).unwrap().len() > 1000);
    std::fs::remove_dir_all(&dir).ok();
}
