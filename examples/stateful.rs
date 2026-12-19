//! Run a tiny stateful accumulator. Requires macOS 15 or later.
//! Run: cargo run --release --example stateful
#[path = "../tests/fixtures/stateful.rs"]
mod fixture;

use coreml_rs::{CoreMLModel, FeatureMap, FeatureValue, MLArray, ModelOptions, PredictOptions};
use half::f16;
use ndarray::Array;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let package = tmp.path().join("Accumulator.mlpackage");
    let data = package.join("Data/com.apple.CoreML");
    std::fs::create_dir_all(data.join("weights"))?;
    std::fs::write(data.join("model.mlmodel"), fixture::MODEL)?;
    std::fs::write(
        package.join("Manifest.json"),
        r#"{"fileFormatVersion":"1.0.0","itemInfoEntries":{"model":{"author":"com.apple.CoreML","description":"model","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"},"weights":{"author":"com.apple.CoreML","description":"weights","name":"weights","path":"com.apple.CoreML/weights"}},"rootModelIdentifier":"model"}"#,
    )?;
    let model = CoreMLModel::load_path(&package, &ModelOptions::default())?;
    let mut state = model.new_state()?;
    let mut inputs = FeatureMap::new();
    inputs.insert(
        "x".into(),
        FeatureValue::MultiArray(MLArray::from(
            Array::from_vec(vec![f16::from_f32(1.0)]).into_dyn(),
        )),
    );
    let pred = PredictOptions::default();
    for _ in 0..3 {
        let output = model.predict_stateful(&inputs, &mut state, &pred)?;
        if let Some(FeatureValue::MultiArray(arr)) = output.get("y") {
            println!("accumulator: {}", arr.clone().try_into_f16()?.as_slice().unwrap()[0]);
        }
    }
    Ok(())
}
