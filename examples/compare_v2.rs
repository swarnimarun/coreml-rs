//! v2 runner for `benchmarks/compare.py`. Run through that driver.
#[path = "../benchmarks/common.rs"]
mod common;

use common::{BenchResult, Config, Data, Phase, Sample};
use coreml_rs::{
    BufferPool, ComputePlatform, CoreMLModel, FeatureDict, FeatureMap, FeatureValue, MLArray,
    MLDataType, ModelOptions, OutputBuffers, PixelBuffer, PredictOptions,
};
use ndarray::Array;
use std::time::Instant;

fn pixel_buffer_from_rgba8(width: usize, height: usize, rgba: &[u8]) -> Result<PixelBuffer, String> {
    let mut bgra = vec![0u8; rgba.len()];
    for (dst, src) in bgra.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }
    PixelBuffer::from_bgra(width, height, &bgra)
}

fn main() -> BenchResult<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("compile") {
        if args.len() != 4 {
            return Err("usage: compare_v2 compile <source> <destination>".into());
        }
        CoreMLModel::compile_to(&args[2], &args[3])?;
        return Ok(());
    }
    if args.get(1).map(String::as_str) == Some("validate-original") {
        if args.len() != 6 {
            return Err("usage: compare_v2 validate-original <original.mlmodelc> <array.mlmodelc> <labels> <cpu|gpu|ane>".into());
        }
        return validate_original(&args[2], &args[3], &args[4], &args[5]);
    }
    let config = Config::parse()?;
    let compute_platform = match config.compute.as_str() {
        "cpu" => ComputePlatform::Cpu,
        "gpu" => ComputePlatform::CpuAndGpu,
        "ane" => ComputePlatform::CpuAndANE,
        _ => unreachable!(),
    };
    let model = CoreMLModel::load_compiled(
        &config.model,
        &ModelOptions {
            compute_platform,
            ..Default::default()
        },
    )?;
    let data = Data::new(&config);
    let arrays: Vec<FeatureMap> = data
        .inputs
        .iter()
        .map(|v| {
            let mut map = FeatureMap::new();
            let arr = Array::from_shape_vec(config.shape(), v.clone())
                .map_err(|e| format!("bad shape: {e}"))?
                .into_dyn();
            map.insert(
                config.input_name().to_string(),
                FeatureValue::MultiArray(MLArray::from(arr)),
            );
            Ok::<_, Box<dyn std::error::Error>>(map)
        })
        .collect::<Result<_, _>>()?;
    let output_elems: usize = config
        .shape()
        .iter()
        .product::<usize>()
        .max(1);
    let pool = BufferPool::new(4);
    let mut buffers = OutputBuffers::with_pool(pool);
    buffers.checkout_into(config.output_name(), MLDataType::F32, output_elems)?;
    let pred = PredictOptions::default();

    let mut samples = Vec::with_capacity(config.iterations);
    let total = config
        .warmup
        .checked_add(config.iterations)
        .ok_or("iteration count overflow")?;
    for i in 0..total {
        let id = if i < config.warmup {
            i % config.pool_size
        } else {
            data.order[i - config.warmup]
        };
        let prepare_start = Instant::now();
        let owned_input;
        let input_ref = match config.phase {
            Phase::Predict | Phase::Reuse => &arrays[id],
            Phase::EndToEnd => {
                let arr = Array::from_shape_vec(config.shape(), data.inputs[id].clone())?.into_dyn();
                let mut map = FeatureMap::new();
                map.insert(
                    config.input_name().to_string(),
                    FeatureValue::MultiArray(MLArray::from(arr)),
                );
                owned_input = map;
                &owned_input
            }
        };
        let prepare = prepare_start.elapsed();
        let call_start = Instant::now();
        let (call, output_copy, values) = if config.phase == Phase::Reuse {
            let out = model.predict_with_buffers(input_ref, &mut buffers, &pred)?;
            let call = call_start.elapsed();
            let copy_start = Instant::now();
            let values = match out.get(config.output_name()) {
                Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f32()?.into_raw_vec_and_offset().0,
                _ => return Err("missing output multiarray".into()),
            };
            (call, copy_start.elapsed(), values)
        } else {
            let out = model.predict(input_ref, &pred)?;
            let call = call_start.elapsed();
            let copy_start = Instant::now();
            let values = match out.get(config.output_name()) {
                Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f32()?.into_raw_vec_and_offset().0,
                _ => return Err("missing output multiarray".into()),
            };
            (call, copy_start.elapsed(), values)
        };
        let elapsed = if config.phase == Phase::Predict {
            call
        } else {
            prepare_start.elapsed()
        };
        if i >= config.warmup {
            samples.push(Sample {
                input: id,
                elapsed,
                prepare,
                call,
                output_copy,
                output: values,
            });
        }
    }
    common::finish(&config, &data, &samples)
}

fn validate_original(
    original: &str,
    derived: &str,
    labels: &str,
    compute: &str,
) -> BenchResult<()> {
    let compute_platform = match compute {
        "cpu" => ComputePlatform::Cpu,
        "gpu" => ComputePlatform::CpuAndGpu,
        "ane" => ComputePlatform::CpuAndANE,
        _ => return Err("unsupported compute units".into()),
    };
    let options = ModelOptions {
        compute_platform,
        ..Default::default()
    };
    let original = CoreMLModel::load_compiled(original, &options)?;
    let derived = CoreMLModel::load_compiled(derived, &options)?;
    let labels = std::fs::read_to_string(labels)?;
    let labels: Vec<_> = labels.lines().collect();
    if labels.len() != 1001 {
        return Err("expected 1001 class labels".into());
    }
    let pixels = 224 * 224;
    let mut rgba = vec![0u8; pixels * 4];
    let mut chw = vec![0.0f32; pixels * 3];
    for i in 0..pixels {
        for channel in 0..3 {
            let value = ((i * 37 + channel * 59 + 17) % 256) as u8;
            rgba[4 * i + channel] = value;
            chw[channel * pixels + i] = value as f32 * (2.0 / 255.0) - 1.0;
        }
        rgba[4 * i + 3] = 255;
    }
    let pb = pixel_buffer_from_rgba8(224, 224, &rgba)?;
    let mut img_in = FeatureMap::new();
    img_in.insert("image".into(), FeatureValue::Image(pb));
    let pred = PredictOptions::default();
    let output = original.predict(&img_in, &pred)?;
    let probabilities = match output.get("classLabelProbs") {
        Some(FeatureValue::Dictionary(FeatureDict::StringKeys(map))) => map.clone(),
        other => return Err(format!("expected string->f64 dict, got {other:?}").into()),
    };
    let mut arr_in = FeatureMap::new();
    arr_in.insert(
        "image".into(),
        FeatureValue::MultiArray(MLArray::from(
            Array::from_shape_vec(vec![3, 224, 224], chw)?.into_dyn(),
        )),
    );
    let output = derived.predict(&arr_in, &pred)?;
    let values = match output.get("classLabelProbs") {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f32()?.into_raw_vec_and_offset().0,
        _ => return Err("missing classLabelProbs output".into()),
    };
    if values.len() != labels.len() {
        return Err("classifier output size mismatch".into());
    }
    let mut counts = std::collections::HashMap::new();
    for label in &labels {
        *counts.entry(*label).or_insert(0usize) += 1;
    }
    if probabilities.len() != counts.len() {
        return Err("classifier dictionary size mismatch".into());
    }
    let mut max_difference = 0.0f32;
    let mut compared = 0;
    let mut total_difference = 0.0f64;
    for (label, &value) in labels.iter().zip(&values) {
        if counts[label] != 1 {
            continue;
        }
        let expected = *probabilities
            .get(*label)
            .ok_or("classifier label missing")? as f32;
        if !expected.is_finite() || !value.is_finite() {
            return Err(format!("non-finite classifier output for {label}").into());
        }
        let difference = (expected - value).abs();
        max_difference = max_difference.max(difference);
        total_difference += f64::from(difference);
        compared += 1;
    }
    if compared == 0 || max_difference > 0.005 || total_difference > 0.05 {
        return Err(format!(
            "converted model differs from original: max {max_difference}, L1 {total_difference}"
        )
        .into());
    }
    println!("original image model vs derived array model: {compared} unique labels, max absolute difference {max_difference:.9}, L1 difference {total_difference:.9}");
    Ok(())
}
