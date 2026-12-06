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
astrolin stack    -o stacked.fits registration.csv

astrolin background -o flat.fits stacked.fits
astrolin stretch    -o final.tif flat.fits      # or final.exr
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

### Stacking (Milestone 3)

`stack` reads the registration CSV, takes the accepted frames with their weights and transforms, and writes a 32-bit float
RGB FITS (three planes, linear) on the reference frame's pixel grid. No demosaic is ever run.

- **Chunked**: the output is built one strip of rows at a time, reading only the rows each frame needs for that strip.
  `--memory-mb` (default 2048) sets the sample-buffer budget, so memory does not grow with the number of frames.
- **`--method bayer`** (default) is a Bayer drizzle with a point kernel: each output pixel takes from each frame the one
  real sensor sample that lands on it, into that sample's colour only. Nothing is interpolated, so there is no false
  colour and no interpolation blur. It relies on dither or drift so that every pixel eventually sees all three colours;
  pixels that never do are filled from neighbours and reported as "holes filled".
- **`--method interp`** interpolates bilinearly within each colour's own sensor lattice. Softer, but every frame feeds every
  channel, so it works with undithered or few frames.
- **Normalisation**: each frame's sky level is shifted, per colour, to the median level of the set before rejection.
- **Rejection**: Winsorized sigma clipping (`--sigma-low`, `--sigma-high`, default 3) removes satellite and aircraft trails,
  cosmic rays and (with dither) hot pixels. Pixels with fewer than 5 samples fall back to a sky-noise model, and a pixel
  with a single sample cannot be checked at all.

Twelve Z8-sized frames stack in about 9 s (`bayer`) or 25 s (`interp`) on 4 cores, peaking near 1.5 GB with a 1 GB budget
(the output image itself and the per-frame statistics pass come on top of the budget).

### Background, stretch and hand-off (Milestone 4)

- **`background`** fits a polynomial surface (`--degree`, default 2) to each channel's sky and subtracts it in linear
  space, leaving the sky at zero. The image is sampled on a grid of box medians; boxes that come out brighter than the fit
  (stars, nebulosity) are dropped and the fit repeated. Use `--degree 1` when nebulosity fills much of the frame.
- **`stretch`** applies the curve to luminance and scales all three channels by the same factor, so colour ratios are
  preserved. A pixel that would clip is dimmed as a whole instead, so bright stars keep their colour rather than turning white.
  - `--curve arcsinh` (default) or `--curve ghs` with `--ghs-b` (generalised hyperbolic family centred on the sky level;
    no highlight/shadow protection points).
  - The strength is solved so the sky lands at `--target-background` (default 0.12), or set it with `--strength`.
  - `--wb stars` (default) makes the typical star neutral; `--wb none` or `--wb R,G,B` override it.
- **Output** by extension: `.tif` (16-bit RGB), `.exr` (32-bit float) or `.fits`. Values are display-referred 0..1 with no
  further transfer curve applied; in DaVinci Resolve treat the file as already gamma-encoded sRGB / Rec.709.

- **Colour**: the camera's colour matrix is read from the raw file, carried through every FITS (`CCM0..CCM8` cards) and
  applied by `stretch` after white balance, converting the sensor's native RGB to sRGB / Rec.709 primaries. Neutral
  colours are unaffected; saturation is restored. `--no-color-matrix` skips it. `astrolin info` shows whether a file has one.

White balance is a heuristic (typical star = white); there is no photometric colour calibration against a star catalogue.

## Using it as a library

Everything the CLI does is callable from Rust, so a GUI can sit on the same engine. The library never prints:
long-running work takes a `progress::Job` carrying an optional progress callback and an optional cancel flag
(`AtomicBool`), and stops at the next checkpoint with a `progress::Cancelled` error once the flag is set.

- `pipeline`: the multi-file steps: `master_bias`, `master_flat`, `calibrate`, `analyze`, `choose_reference`, `register_all`.
- `stack::stack_with`, `background::remove_with`: the single-image steps with progress and cancellation
  (`stack` and `background::remove` remain as the plain versions).
- Progress arrives per file (masters, calibration, detection, registration, stacking's first pass), per strip of rows
  (stacking) and per channel (background). The callback can be called from several threads at once.

## Roadmap

| | Scope | Status |
|---|---|---|
| M1 | Raw CFA loading, bias/dark/flat calibration without zero-clamping | Done; not yet verified on real NEFs |
| M2 | Star detection, FWHM / eccentricity frame grading and weights, triangle-invariant registration | Done; not yet verified on real frames |
| M3 | Chunked Winsorized sigma-clipping stack with Bayer drizzle | Done; not yet verified on real frames. GPU not started |
| M4 | Background surface subtraction, colour-preserving Arcsinh / GHS stretch, 16-bit TIFF / OpenEXR export | Done; not yet verified on real frames. Polynomial only, no RBF |

Ground truth: run the same frames through Siril → GraXpert → StarNet++ and compare against this engine stage by stage.

## Development

```sh
cargo test    # synthetic sensor data and star fields check every stage and the CLI end to end
```
