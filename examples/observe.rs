//! Inspect process memory and model metrics, then try idle cache eviction.
//! Run: cargo run --release --example observe -- model.mlmodel
use coreml_rs::{CoreMLModel, MemoryPressureMonitor, ModelCache, ModelOptions, ProcessMemory};
use std::{error::Error, time::Duration};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: observe <model.mlmodel|model.mlpackage>")?;
    let pressure = MemoryPressureMonitor::new();
    let model = CoreMLModel::load_path(path, &ModelOptions::default())?;
    let observer = model.metrics_handle();
    let mut cache = ModelCache::new();
    cache.insert("model", model);

    println!("request metrics: {:?}", observer.snapshot());
    println!("process memory: {:?}", ProcessMemory::current()?);
    println!(
        "latest system memory-pressure event: {:?}",
        pressure.latest_event()
    );

    println!("evicted: {:?}", cache.evict_idle(Duration::from_secs(300)));
    Ok(())
}
