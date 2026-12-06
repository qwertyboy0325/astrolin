//! astrolin - a deep-sky imaging engine that stays 32-bit float scene-linear end to end.
//!
//! Milestone 1: direct raw CFA loading and physical calibration without zero-clamping.

pub mod background;
pub mod calib;
pub mod color;
pub mod detect;
pub mod export;
pub mod fits;
pub mod frame;
pub mod linalg;
pub mod pipeline;
pub mod progress;
pub mod quality;
pub mod raw;
pub mod regfile;
pub mod register;
pub mod stack;
pub mod stats;
pub mod stretch;
pub mod synth;

pub use frame::CfaFrame;
