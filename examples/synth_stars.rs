//! Write a set of synthetic star-field frames for trying `astrolin analyze` / `register`
//! without real data: `cargo run --release --example synth_stars -- OUT_DIR [WIDTH HEIGHT COUNT]`

use astrolin::fits;
use astrolin::synth::{Rng, Shot, StarField};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().map(String::as_str).unwrap_or("synth"));
    let num = |i: usize, default: usize| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(default);
    let (w, h, count) = (num(1, 2000), num(2, 1400), num(3, 6));
    std::fs::create_dir_all(&dir)?;
    let field = StarField::new(w, h, w * h / 3000, 1);
    let mut rng = Rng::new(99);
    for i in 0..count {
        // Random dither of a few tens of pixels, plus slow field rotation.
        let mut shot = Shot { dx: 60.0 * (rng.uniform() - 0.5), dy: 60.0 * (rng.uniform() - 0.5), rot_deg: 0.03 * i as f64, seed: i as u64, ..Shot::default() };
        if i == 2 {
            (shot.sigma_major, shot.trail_deg) = (5.0, 25.0); // one trailed frame
        }
        let path = dir.join(format!("light_{i:03}.fits"));
        fits::write(&path, &field.render(&shot))?;
        println!("{}", path.display());
    }
    Ok(())
}
