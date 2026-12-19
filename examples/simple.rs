//! Inspect a model without requiring application-specific input data.
//! Run: cargo run --example simple -- path/to/model.mlmodel
use coreml_rs::{Capabilities, CoreMLModel, ModelOptions};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: simple <model.mlmodel|model.mlpackage|model.mlmodelc>")?;
    let model = CoreMLModel::load_path(path, &ModelOptions::default())?;
    println!("{:#?}", model.description());
    println!("{:#?}", Capabilities::current());
    Ok(())
}
