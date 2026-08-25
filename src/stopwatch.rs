use std::any::Any;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::Result;
use volley_core::{Classifier, ClassifierId, InputBag, VideoHandler, VideoSpec};

/// A measured section of the run, with absolute start/end instants.
#[derive(Clone)]
pub struct Section {
    pub name: &'static str,
    pub duration: Duration,
    pub start: Instant,
    pub end: Instant,
}

pub struct Stopwatch {
    name: &'static str,
    start: Instant,
}

fn registry() -> &'static Mutex<Vec<Section>> {
    static REGISTRY: OnceLock<Mutex<Vec<Section>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn start(name: &'static str) -> Stopwatch {
    Stopwatch {
        name,
        start: Instant::now(),
    }
}

impl Stopwatch {
    /// Stops the watch and accumulates the elapsed time into the registry.
    pub fn stop(&self) -> Duration {
        let end = Instant::now();
        let duration = end.duration_since(self.start);
        registry()
            .lock()
            .expect("stopwatch registry poisoned")
            .push(Section {
                name: self.name,
                duration,
                start: self.start,
                end,
            });
        duration
    }
}

/// Returns the recorded sections in execution order.
pub fn sections() -> Vec<Section> {
    registry().lock().expect("stopwatch registry poisoned").clone()
}

/// Prints the aggregated timing report via info logs.
pub fn report() {
    let entries = registry().lock().expect("stopwatch registry poisoned");
    let total_s = entries
        .iter()
        .map(|sec| sec.duration.as_secs_f64())
        .sum::<f64>();

    log::info!("==== Performance report ====");
    for sec in entries.iter() {
        let secs = sec.duration.as_secs_f64();
        let pct = if total_s > 0.0 {
            secs / total_s * 100.0
        } else {
            0.0
        };
        log::info!("  {:<28} {:>8.2}s ({:>5.1}%)", sec.name, secs, pct);
    }
    log::info!("  {:<28} {:>8.2}s (100.0%)", "Total", total_s);
    log::info!("============================");
}

/// Decorator that measures the execution time of a classifier.
pub struct TimedClassifier {
    inner: Box<dyn Classifier>,
    name: &'static str,
}

impl TimedClassifier {
    pub fn new(inner: Box<dyn Classifier>, name: &'static str) -> Self {
        Self { inner, name }
    }
}

impl Classifier for TimedClassifier {
    fn id(&self) -> ClassifierId {
        self.inner.id()
    }

    fn dependencies(&self) -> &'static [ClassifierId] {
        self.inner.dependencies()
    }

    fn video_dependencies(&self) -> VideoSpec {
        self.inner.video_dependencies()
    }

    fn run_erased(
        &self,
        video: &VideoHandler,
        inputs: &InputBag,
    ) -> Result<Box<dyn Any + Send + Sync>> {
        let sw = start(self.name);
        let result = self.inner.run_erased(video, inputs);
        sw.stop();
        result
    }
}