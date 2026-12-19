//! Reusable output buffers, batch inference, metrics, and ordered fallback.
//! Run: cargo run --release --example tensors
use coreml_rs::{
    BackedPredictOutput, BufferPool, CoreMLModel, FallbackPolicy, FeatureMap, FeatureValue,
    MLArray, MLDataType, ModelOptions, OutputBuffers, PredictOptions,
};
use ndarray::Array;
use std::error::Error;

mod support;
use support::MODEL;

fn make_inputs(values: Vec<f32>) -> FeatureMap {
    let mut map = FeatureMap::new();
    map.insert(
        "input".into(),
        FeatureValue::MultiArray(MLArray::from(Array::from_vec(values).into_dyn())),
    );
    map
}

fn main() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("relu.mlmodel");
    std::fs::write(&path, MODEL)?;
    let opts = ModelOptions {
        fallback_policy: FallbackPolicy::default_ane_fallback(),
        ..Default::default()
    };
    let model = CoreMLModel::load_path(path, &opts)?;
    let observer = model.metrics_handle();

    let inputs = make_inputs(vec![1.0, -2.0, 3.0]);
    let pred = PredictOptions::default();
    let output = model.predict(&inputs, &pred)?;
    if let Some(FeatureValue::MultiArray(arr)) = output.get("output") {
        println!("output: {:?}", arr.clone().try_into_f32()?.as_slice().unwrap());
    }

    let pool = BufferPool::new(4);
    let mut buffers = OutputBuffers::with_pool(pool);
    buffers.checkout_into("output", MLDataType::F32, 3)?;
    match model.predict_into_buffers(&make_inputs(vec![-1.0, 4.0, 5.0]), &mut buffers, &pred)? {
        BackedPredictOutput::InBuffers => {
            let bytes = buffers.get("output").unwrap().as_bytes();
            let floats: &[f32] = bytemuck::cast_slice(&bytes[..12]);
            println!("zero-copy buffered output: {floats:?}");
        }
        BackedPredictOutput::Owned(map) => {
            if let Some(FeatureValue::MultiArray(arr)) = map.get("output") {
                println!(
                    "owned fallback output: {:?}",
                    arr.clone().try_into_f32()?.as_slice().unwrap()
                );
            }
        }
    }

    let batch = model.predict_batch(&[inputs.clone(), inputs], &pred)?;
    println!("batch items: {}, metrics: {:?}", batch.len(), observer.snapshot());
    Ok(())
}
