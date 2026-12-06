//! astrolin — 全程 32-bit float scene-linear 的深空影像引擎。
//!
//! Milestone 1：Raw CFA 直讀與不截斷負值的物理校正。

pub mod calib;
pub mod fits;
pub mod frame;
pub mod raw;
pub mod stats;
pub mod synth;

pub use frame::CfaFrame;
