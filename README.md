# astrolin

A deep-sky imaging engine written in Rust. It reads Nikon Z8 14-bit NEF files directly and stays 32-bit float scene-linear end to end, with no commercial black boxes in the path.

## Usage

```sh
cargo build --release

astrolin info light/*.NEF
astrolin master-bias -o master_bias.fits bias/*.NEF
astrolin master-flat -o master_flat.fits --bias master_bias.fits flat/*.NEF
astrolin calibrate   -o cal --bias master_bias.fits --flat master_flat.fits light/*.NEF
astrolin stats cal/*_cal.fits

astrolin analyze  cal/*_cal.fits
astrolin register -o registration.csv cal/*_cal.fits
```

### Calibration (Milestone 1)

- **Input**: [rawler](https://crates.io/crates/rawler) (pure Rust) decodes the un-demosaiced Bayer CFA, which is converted to f32.
  On the Z8, set *RAW recording* to **Lossless compression**; the *High efficiency* / *High efficiency★* formats cannot be decoded.
- **Calibration**: `(light − dark|bias|black level) ÷ normalised flat`, never clamped at zero.
  `--dark` (which already contains the bias) takes the place of `--bias`; with neither, the metadata black level is subtracted.
- **Masters**: streaming mean, so memory use does not grow with the number of frames. Each of the four CFA sites of the flat is
  normalised to median 1, so the colour of the flat light source does not leak into the lights' white balance.
- **Output**: 32-bit float CFA FITS with `BAYERPAT` and `ROWORDER=TOP-DOWN`, intended to open directly in Siril for comparison with the baseline.
- **Acceptance**: `stats` prints, per CFA channel, the median, σ(MAD), lower and upper half σ, negative fraction and corner/centre ratio.
  Symmetric Gaussian background → `sig_lo ≈ sig_hi`; vignetting removed → `corner/center ≈ 1` (needs a uniform background, e.g. calibrate a flat as if it were a light).

### Frame grading and registration (Milestone 2)

- **Detection**: each 2x2 Bayer cell is averaged into one luminance superpixel (no demosaic). After a tiled background
  estimate, peaks above 5σ are measured with adaptive Gaussian-weighted moments, giving a sub-pixel centroid, FWHM and
  eccentricity per star. Hot pixels and saturated cores are discarded.
- **Grading** (`analyze`): a frame is rejected when its median eccentricity exceeds 0.6 (trailing), its FWHM is more than
  20% above the set's median (focus, seeing), or it has under half the set's median star count (cloud, fog, dew).
  Accepted frames get a weight of `(best FWHM / FWHM)²`, reduced if stars were lost. Thresholds are flags; see `--help`.
- **Registration** (`register`): triangle side-ratio invariants over the brightest 45 stars vote for star pairs (this also
  handles a meridian flip), then an affine fit (or `--model homography`) is refined over every matched star.
- **Output**: `registration.csv` with one row per frame: verdict, weight, quality figures, matched star count, RMS residual
  and the 3x3 matrix `m0..m8` (row-major) mapping that frame's pixels onto the reference frame. This is the input for stacking.

To try it without real data: `cargo run --release --example synth_stars -- synth 8256 5504 4` writes Z8-sized synthetic
frames, one of them trailed.

## Roadmap

| | Scope | Status |
|---|---|---|
| M1 | Raw CFA loading, bias/dark/flat calibration without zero-clamping | Done; not yet verified on real NEFs |
| M2 | Star detection, FWHM / eccentricity frame grading and weights, triangle-invariant registration | Done; not yet verified on real frames |
| M3 | Chunked Winsorized sigma-clipping stack; Bayer Drizzle or GPU | |
| M4 | Background surface subtraction, colour-preserving Arcsinh / GHS stretch, 16-bit TIFF / OpenEXR export | |

Ground truth: run the same frames through Siril → GraXpert → StarNet++ and compare against this engine stage by stage.

## Development

```sh
cargo test    # synthetic sensor data and star fields check calibration, detection, grading, registration and the CLI
```
