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
