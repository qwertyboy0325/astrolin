//! Progress reporting and cancellation for long-running work.
//!
//! The library never prints. A front end (the CLI, or a GUI) passes a [`Job`] holding an
//! optional progress callback and an optional cancel flag; the work calls back as it goes and
//! stops at the next checkpoint once the flag is set, returning a [`Cancelled`] error.
//!
//! ```
//! use astrolin::progress::{Cancelled, Job, Progress};
//! use std::sync::atomic::AtomicBool;
//!
//! let cancel = AtomicBool::new(false);
//! let on_progress = |p: &Progress| println!("{:?} {}/{}", p.stage, p.done, p.total);
//! let job = Job::new().on_progress(&on_progress).cancel_flag(&cancel);
//! # let r: anyhow::Result<()> = job.check();
//! # assert!(r.is_ok());
//! // ... later, from another thread: cancel.store(true, Ordering::Relaxed);
//! // and a result error `e` with `e.is::<Cancelled>()` means the user stopped it.
//! ```

use anyhow::Result;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Which part of the pipeline a [`Progress`] update belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Averaging bias, dark or flat frames into a master.
    Master,
    /// Calibrating light frames.
    Calibrate,
    /// Detecting and measuring stars in each frame.
    Detect,
    /// Aligning each accepted frame to the reference.
    Register,
    /// Stacking, first pass: each frame's sky level and noise.
    StackLevels,
    /// Stacking, second pass: rows of the output image.
    StackRows,
    /// Fitting and subtracting the background, one colour channel at a time.
    Background,
}

/// One progress update: `done` of `total` units of `stage` are finished.
#[derive(Clone, Copy, Debug)]
pub struct Progress<'a> {
    pub stage: Stage,
    pub done: usize,
    pub total: usize,
    /// The file that was just finished, when the unit of work is a file.
    pub item: Option<&'a Path>,
}

impl Progress<'_> {
    /// Completed fraction of this stage, 0..=1.
    pub fn fraction(&self) -> f64 {
        if self.total == 0 { 1.0 } else { self.done as f64 / self.total as f64 }
    }
}

/// The error returned when work stops because the cancel flag was set.
/// Test for it with `err.is::<Cancelled>()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Callback type for progress updates. It may be called from several threads at once.
pub type ProgressFn<'a> = dyn Fn(&Progress) + Sync + 'a;

/// What long-running work reports to and listens to. `Job::default()` does neither.
#[derive(Clone, Copy, Default)]
pub struct Job<'a> {
    progress: Option<&'a ProgressFn<'a>>,
    cancel: Option<&'a AtomicBool>,
}

impl<'a> Job<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn on_progress(mut self, f: &'a ProgressFn<'a>) -> Self {
        self.progress = Some(f);
        self
    }

    pub fn cancel_flag(mut self, flag: &'a AtomicBool) -> Self {
        self.cancel = Some(flag);
        self
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }

    /// A checkpoint: `Err(Cancelled)` once the cancel flag is set.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() { Err(Cancelled.into()) } else { Ok(()) }
    }

    pub fn report(&self, stage: Stage, done: usize, total: usize, item: Option<&Path>) {
        if let Some(f) = self.progress {
            f(&Progress { stage, done, total, item });
        }
    }

    /// A thread-safe counter for work done in parallel; each [`Counter::tick`] reports one more unit done.
    pub fn counter(&self, stage: Stage, total: usize) -> Counter<'_> {
        Counter { job: self, stage, total, done: AtomicUsize::new(0) }
    }
}

pub struct Counter<'j> {
    job: &'j Job<'j>,
    stage: Stage,
    total: usize,
    done: AtomicUsize,
}

impl Counter<'_> {
    pub fn tick(&self, item: Option<&Path>) {
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        self.job.report(self.stage, done, self.total, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn reports_and_cancels() {
        let seen = Mutex::new(Vec::new());
        let f = |p: &Progress| seen.lock().unwrap().push((p.stage, p.done, p.total));
        let cancel = AtomicBool::new(false);
        let job = Job::new().on_progress(&f).cancel_flag(&cancel);
        let c = job.counter(Stage::Detect, 2);
        c.tick(None);
        c.tick(None);
        assert!(job.check().is_ok());
        cancel.store(true, Ordering::Relaxed);
        assert!(job.check().unwrap_err().is::<Cancelled>());
        assert_eq!(*seen.lock().unwrap(), vec![(Stage::Detect, 1, 2), (Stage::Detect, 2, 2)]);
        assert!(Job::default().check().is_ok());
    }
}
