//! Synthetic sensor data (bias / flat / light) for tests and for checking the maths without real frames.

use crate::CfaFrame;

/// Small reproducible RNG (xorshift64*), to avoid pulling in a dependency for tests.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn gauss(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// An imaginary RGGB sensor: black level 1008, fixed-pattern bias, read noise, vignetting and one dust spot.
pub struct Scene {
    pub width: usize,
    pub height: usize,
    rng: Rng,
}

const BLACK: f64 = 1008.0;
const READ_NOISE: f64 = 3.0;
const FLAT_LEVEL: f64 = 8000.0;
/// Relative response per colour (R,G,B): the flat source and the sky deliberately differ in colour.
const FLAT_COLOR: [f64; 3] = [0.6, 1.0, 0.8];
const SKY_COLOR: [f64; 3] = [0.8, 1.0, 0.7];

impl Scene {
    pub fn new(width: usize, height: usize, seed: u64) -> Self {
        Self { width, height, rng: Rng::new(seed) }
    }

    pub fn dust_center(&self) -> (usize, usize) {
        (self.height * 3 / 10, self.width * 3 / 10)
    }

    /// Optical throughput: vignetting falling to 0.6 in the corners x a 30%-deep dust spot.
    fn throughput(&self, r: usize, c: usize) -> f64 {
        let (y, x) = (r as f64 / self.height as f64 - 0.5, c as f64 / self.width as f64 - 0.5);
        let vignette = 1.0 - 0.8 * (x * x + y * y);
        let (dr, dc) = self.dust_center();
        let d2 = (r as f64 - dr as f64).powi(2) + (c as f64 - dc as f64).powi(2);
        vignette * (1.0 - 0.3 * (-d2 / (2.0 * 12.0f64.powi(2))).exp())
    }

    fn fixed_pattern(c: usize) -> f64 {
        2.0 * (c as f64 * 0.7).sin()
    }

    fn render(&mut self, signal: impl Fn(&Self, usize, usize, usize) -> f64) -> CfaFrame {
        let mut f = CfaFrame::new(self.width, self.height, [0, 1, 1, 2]);
        f.black = [BLACK as f32; 4];
        f.white = 15892.0;
        for r in 0..self.height {
            for c in 0..self.width {
                let color = f.pattern[CfaFrame::site(r, c)] as usize;
                let s = signal(self, r, c, color);
                let noise = (s.max(0.0) + READ_NOISE * READ_NOISE).sqrt() * self.rng.gauss();
                f.data[r * self.width + c] = (BLACK + Self::fixed_pattern(c) + s + noise) as f32;
            }
        }
        f
    }

    pub fn bias(&mut self) -> CfaFrame {
        self.render(|_, _, _, _| 0.0)
    }

    pub fn flat(&mut self) -> CfaFrame {
        self.render(|s, r, c, color| FLAT_LEVEL * FLAT_COLOR[color] * s.throughput(r, c))
    }

    /// A light with a uniform sky background (`sky` ADU in the green channel).
    pub fn light(&mut self, sky: f64) -> CfaFrame {
        self.render(move |s, r, c, color| sky * SKY_COLOR[color] * s.throughput(r, c))
    }
}

/// A fixed set of stars in reference coordinates, rendered under different shots.
pub struct StarField {
    pub width: usize,
    pub height: usize,
    /// (x, y, flux) in reference full-resolution pixels.
    pub stars: Vec<(f64, f64, f64)>,
}

/// How one exposure of a [`StarField`] differs from the reference.
#[derive(Clone, Debug)]
pub struct Shot {
    /// Frame position = rotate(reference position about the image centre) + (dx, dy).
    pub dx: f64,
    pub dy: f64,
    pub rot_deg: f64,
    /// PSF Gaussian sigmas along and across `trail_deg`, in pixels.
    pub sigma_major: f64,
    pub sigma_minor: f64,
    pub trail_deg: f64,
    /// Multiplier on star flux (clouds, fog).
    pub transparency: f64,
    pub sky: f64,
    pub seed: u64,
}

impl Default for Shot {
    fn default() -> Self {
        Self { dx: 0.0, dy: 0.0, rot_deg: 0.0, sigma_major: 2.0, sigma_minor: 2.0, trail_deg: 0.0, transparency: 1.0, sky: 100.0, seed: 1 }
    }
}

impl StarField {
    pub fn new(width: usize, height: usize, n: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let stars = (0..n)
            .map(|_| {
                let (x, y) = (rng.uniform() * width as f64, rng.uniform() * height as f64);
                // Power-law brightness distribution, like a real field.
                (x, y, (3000.0 / rng.uniform().max(0.012)).min(250_000.0))
            })
            .collect();
        Self { width, height, stars }
    }

    pub fn is_interior(&self, x: f64, y: f64, margin: f64) -> bool {
        x > margin && y > margin && x < self.width as f64 - margin && y < self.height as f64 - margin
    }

    /// Where a reference position lands in the frame taken with `shot`.
    pub fn project(&self, shot: &Shot, x: f64, y: f64) -> (f64, f64) {
        let (cx, cy) = (self.width as f64 / 2.0, self.height as f64 / 2.0);
        let (s, c) = shot.rot_deg.to_radians().sin_cos();
        (c * (x - cx) - s * (y - cy) + cx + shot.dx, s * (x - cx) + c * (y - cy) + cy + shot.dy)
    }

    /// A calibrated-looking RGGB frame: zero pedestal, flat sky, neutral-colour stars.
    pub fn render(&self, shot: &Shot) -> CfaFrame {
        let (w, h) = (self.width, self.height);
        let mut signal = vec![shot.sky; w * h];
        let (ts, tc) = shot.trail_deg.to_radians().sin_cos();
        let (sa, sb) = (shot.sigma_major, shot.sigma_minor);
        let reach = (5.0 * sa.max(sb)).ceil() as i64 + 1;
        for &(x, y, flux) in &self.stars {
            let (px, py) = self.project(shot, x, y);
            let amp = shot.transparency * flux / (std::f64::consts::TAU * sa * sb);
            for r in (py.round() as i64 - reach).max(0)..=(py.round() as i64 + reach).min(h as i64 - 1) {
                for c in (px.round() as i64 - reach).max(0)..=(px.round() as i64 + reach).min(w as i64 - 1) {
                    let (dx, dy) = (c as f64 - px, r as f64 - py);
                    let (u, v) = (tc * dx + ts * dy, -ts * dx + tc * dy);
                    signal[r as usize * w + c as usize] += amp * (-0.5 * ((u / sa).powi(2) + (v / sb).powi(2))).exp();
                }
            }
        }
        let mut rng = Rng::new(shot.seed.wrapping_add(0xA57));
        let mut f = CfaFrame::new(w, h, [0, 1, 1, 2]);
        f.white = 15892.0 - BLACK as f32;
        for (v, s) in f.data.iter_mut().zip(&signal) {
            *v = (s + (s + READ_NOISE * READ_NOISE).sqrt() * rng.gauss()) as f32;
        }
        f
    }
}
