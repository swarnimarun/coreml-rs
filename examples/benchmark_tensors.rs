//! Diagnostic microbenchmark using the same tiny ReLU network as `tensors`.
//! This is not representative of a large model. Run in release mode.
mod support;

use coreml_rs::{
    BufferPool, ComputePlatform, CoreMLModel, FeatureMap, FeatureValue, MLArray, MLDataType,
    ModelOptions, OutputBuffers, PredictOptions,
};
use ndarray::Array;
use std::{error::Error, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("relu.mlmodel");
    std::fs::write(&path, support::MODEL)?;
    let start = Instant::now();
    let opts = ModelOptions {
        compute_platform: ComputePlatform::CpuAndGpu,
        ..Default::default()
    };
    let model = CoreMLModel::load_path(path, &opts)?;
    println!("compile + load: {:?}", start.elapsed());

    let mut inputs = FeatureMap::new();
    inputs.insert(
        "input".into(),
        FeatureValue::MultiArray(MLArray::from(
            Array::from_vec(vec![1f32, -2., 3.]).into_dyn(),
        )),
    );
    let pred = PredictOptions::default();
    for _ in 0..10 {
        model.predict(&inputs, &pred)?;
    }
    let start = Instant::now();
    for _ in 0..1000 {
        let output = model.predict(&inputs, &pred)?;
        std::hint::black_box(output);
    }
    println!("1000 owned predictions: {:?}", start.elapsed());

    let pool = BufferPool::new(4);
    let mut buffers = OutputBuffers::with_pool(pool);
    buffers.checkout_into("output", MLDataType::F32, 3)?;
    for _ in 0..10 {
        model.predict_into_buffers(&inputs, &mut buffers, &pred)?;
    }
    let start = Instant::now();
    for _ in 0..1000 {
        let output = model.predict_into_buffers(&inputs, &mut buffers, &pred)?;
        std::hint::black_box(output);
    }
    println!("1000 buffered predictions: {:?}", start.elapsed());
    Ok(())
}
