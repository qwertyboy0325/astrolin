# astrolin

A deep-sky imaging engine written in Rust. It reads Nikon Z8 14-bit NEF files directly and stays 32-bit float scene-linear end to end, with no commercial black boxes in the path.

## Status: Milestone 1 (raw CFA loading and physical calibration)

```sh
cargo build --release

astrolin info light/*.NEF
astrolin master-bias -o master_bias.fits bias/*.NEF
astrolin master-flat -o master_flat.fits --bias master_bias.fits flat/*.NEF
astrolin calibrate   -o cal --bias master_bias.fits --flat master_flat.fits light/*.NEF
astrolin stats cal/*_cal.fits
```

- **Input**: [rawler](https://crates.io/crates/rawler) (pure Rust) decodes the un-demosaiced Bayer CFA, which is converted to f32.
  On the Z8, set *RAW recording* to **Lossless compression**; the *High efficiency* / *High efficiency★* formats cannot be decoded.
- **Calibration**: `(light − dark|bias|black level) ÷ normalised flat`, never clamped at zero.
  `--dark` (which already contains the bias) takes the place of `--bias`; with neither, the metadata black level is subtracted.
- **Masters**: streaming mean, so memory use does not grow with the number of frames. Each of the four CFA sites of the flat is
  normalised to median 1, so the colour of the flat light source does not leak into the lights' white balance.
- **Output**: 32-bit float CFA FITS with `BAYERPAT` and `ROWORDER=TOP-DOWN`, intended to open directly in Siril for comparison with the baseline.
- **Acceptance**: `stats` prints, per CFA channel, the median, σ(MAD), lower and upper half σ, negative fraction and corner/centre ratio.
  Symmetric Gaussian background → `sig_lo ≈ sig_hi`; vignetting removed → `corner/center ≈ 1` (needs a uniform background, e.g. calibrate a flat as if it were a light).

## Roadmap

| | Scope | Status |
|---|---|---|
| M1 | Raw CFA loading, bias/dark/flat calibration without zero-clamping | Done; not yet verified on real NEFs |
| M2 | Star detection, FWHM / eccentricity frame grading and weights, triangle-invariant registration | |
| M3 | Chunked Winsorized sigma-clipping stack; Bayer Drizzle or GPU | |
| M4 | Background surface subtraction, colour-preserving Arcsinh / GHS stretch, 16-bit TIFF / OpenEXR export | |

Ground truth: run the same frames through Siril → GraXpert → StarNet++ and compare against this engine stage by stage.

## Development

```sh
cargo test    # checks the calibration maths and the CLI on synthetic sensor data (vignetting, dust, fixed-pattern bias, read noise)
```
