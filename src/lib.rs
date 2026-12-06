//! astrolin - a deep-sky imaging engine that stays 32-bit float scene-linear end to end.
//!
//! Milestone 1: direct raw CFA loading and physical calibration without zero-clamping.

pub mod calib;
pub mod fits;
pub mod frame;
pub mod raw;
pub mod stats;
pub mod synth;

pub use frame::CfaFrame;
