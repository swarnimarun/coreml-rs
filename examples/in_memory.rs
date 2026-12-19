//! Load a model specification and, optionally, one ML Program weight blob.
//! Run: cargo run --release --example in_memory -- model.mlmodel
//! Run: cargo run --release --example in_memory -- model.mlmodel weights/weight.bin weight.bin
use coreml_rs::{Capabilities, CoreMLModel, ModelOptions, PlanStructure};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let specification_path = args
        .next()
        .ok_or("usage: in_memory <model.mlmodel> [<blob-key> <blob-file>]")?;
    let specification = std::fs::read(specification_path)?;
    let opts = ModelOptions::default();
    let model = match (args.next(), args.next(), args.next()) {
        (None, None, None) => CoreMLModel::load_bytes(specification, &opts)?,
        (Some(key), Some(path), None) => {
            let blob = std::fs::read(path)?;
            CoreMLModel::load_package(specification, vec![(key, blob)], &opts)?
        }
        _ => return Err("usage: in_memory <model.mlmodel> [<blob-key> <blob-file>]".into()),
    };
    println!("model: {:?}", model.description());
    println!("load duration: {:?}", model.metrics().load_duration);
    if Capabilities::current().compute_plan {
        let plan = model.compute_plan_detailed(&opts)?;
        match plan.structure {
            PlanStructure::NeuralNetwork { layers } => println!("plan: {} layers", layers.len()),
            PlanStructure::Program { functions } => println!("plan: {} functions", functions.len()),
            PlanStructure::Pipeline { models } => println!("plan: {} submodels", models.len()),
            _ => println!("plan: another model structure"),
        }
    }
    Ok(())
}
