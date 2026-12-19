//! Classify an image with Apple's MobileNetV2 or FastViT models.
//! Run: cargo run --release --example classify -- MODEL IMAGE [ITERATIONS] [all|cpu|gpu|ane]
use coreml_rs::{
    Capabilities, ComputePlatform, CoreMLModel, FeatureDict, FeatureKind, FeatureMap,
    FeatureValue, ModelOptions, PixelBuffer, PredictOptions,
};
use image::imageops::FilterType;
use std::{error::Error, time::Instant};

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

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: classify <model> <image> [iterations] [all|cpu|gpu|ane]".into());
    }
    let iterations: usize = args.get(3).map_or(Ok(10), |s| s.parse())?;
    if iterations > u32::MAX as usize {
        return Err("too many iterations".into());
    }
    if iterations == 0 {
        return Err("iterations must be greater than zero".into());
    }
    let compute_platform = match args.get(4).map(String::as_str).unwrap_or("all") {
        "all" => ComputePlatform::All,
        "cpu" => ComputePlatform::Cpu,
        "gpu" => ComputePlatform::CpuAndGpu,
        "ane" => ComputePlatform::CpuAndANE,
        _ => return Err("compute units must be all, cpu, gpu, or ane".into()),
    };
    let start = Instant::now();
    let opts = ModelOptions {
        compute_platform,
        model_display_name: (Capabilities::current().macos_version >= (13, 0, 0))
            .then(|| "coreml-rs image example".into()),
        ..Default::default()
    };
    let model = CoreMLModel::load_path(&args[1], &opts)?;
    println!(
        "load: {:?}; capabilities: {:#?}",
        start.elapsed(),
        Capabilities::current()
    );
    let desc = model.description();
    let (input_name, dimensions) = desc
        .inputs
        .iter()
        .find_map(|(name, spec)| match &spec.kind {
            FeatureKind::Image(c) => Some((name.as_str(), c)),
            _ => None,
        })
        .ok_or("model has no image input")?;
    let width = u32::try_from(dimensions.width)?;
    let height = u32::try_from(dimensions.height)?;
    let image = image::open(&args[2])?
        .resize_exact(width, height, FilterType::Triangle)
        .to_rgba8();
    let pb = pixel_buffer_from_rgba8(width as usize, height as usize, image.as_raw())?;
    let mut inputs = FeatureMap::new();
    inputs.insert(input_name.to_string(), FeatureValue::Image(pb));

    let pred = PredictOptions::default();
    let warmup = Instant::now();
    model.predict(&inputs, &pred)?;
    println!("first prediction: {:?}", warmup.elapsed());
    let start = Instant::now();
    let mut last = None;
    for _ in 0..iterations {
        last = Some(model.predict(&inputs, &pred)?);
    }
    println!(
        "mean over {iterations} warm predictions: {:?}",
        start.elapsed() / iterations as u32
    );
    let outputs = last.unwrap();
    for (name, value) in &outputs {
        match value {
            FeatureValue::String(label) => println!("{name}: {label}"),
            FeatureValue::Dictionary(FeatureDict::StringKeys(map)) => {
                let mut entries: Vec<_> = map.iter().collect();
                entries.sort_by(|a, b| b.1.total_cmp(a.1));
                for (label, prob) in entries.into_iter().take(5) {
                    println!("{name}: {label}: {prob:.4}");
                }
            }
            FeatureValue::Dictionary(FeatureDict::Int64Keys(map)) => {
                let mut entries: Vec<_> = map.iter().collect();
                entries.sort_by(|a, b| b.1.total_cmp(a.1));
                for (label, prob) in entries.into_iter().take(5) {
                    println!("{name}: {label}: {prob:.4}");
                }
            }
            _ => {}
        }
    }
    println!("model metrics: {:?}", model.metrics());
    Ok(())
}
