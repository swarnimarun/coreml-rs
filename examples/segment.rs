//! Render the integer output of Apple's DeepLabV3 into a color mask.
//! Run: cargo run --release --example segment -- MODEL IMAGE OUTPUT.png
use coreml_rs::{
    CoreMLModel, FeatureKind, FeatureMap, FeatureValue, ModelOptions, PixelBuffer, PredictOptions,
};
use image::{imageops::FilterType, Rgb, RgbImage};
use std::error::Error;

const LABELS: [&str; 21] = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "dining table",
    "dog",
    "horse",
    "motorbike",
    "person",
    "potted plant",
    "sheep",
    "sofa",
    "train",
    "tv or monitor",
];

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
    if args.len() != 4 {
        return Err("usage: segment <DeepLabV3 model> <image> <output.png>".into());
    }
    let model = CoreMLModel::load_path(&args[1], &ModelOptions::default())?;
    let desc = model.description();
    let (input_name, size) = desc
        .inputs
        .iter()
        .find_map(|(name, spec)| match &spec.kind {
            FeatureKind::Image(c) => Some((name.as_str(), c)),
            _ => None,
        })
        .ok_or("model has no image input")?;
    let (width, height) = (u32::try_from(size.width)?, u32::try_from(size.height)?);
    let image = image::open(&args[2])?
        .resize_exact(width, height, FilterType::Triangle)
        .to_rgba8();
    let pb = pixel_buffer_from_rgba8(width as usize, height as usize, image.as_raw())?;
    let mut inputs = FeatureMap::new();
    inputs.insert(input_name.to_string(), FeatureValue::Image(pb));

    let output = model.predict(&inputs, &PredictOptions::default())?;
    let mask = match output.get("semanticPredictions") {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_i32()?,
        other => return Err(format!("expected i32 mask, got {other:?}").into()),
    };
    if mask.shape() != [height as usize, width as usize] {
        return Err("unexpected mask shape".into());
    }
    let mut pixels = RgbImage::new(width, height);
    let mut counts = [0usize; 21];
    for (pixel, &class) in pixels.pixels_mut().zip(mask.as_slice().ok_or("non-contiguous mask")?) {
        let class = usize::try_from(class)?;
        if class >= counts.len() {
            return Err("model returned an unknown class".into());
        }
        counts[class] += 1;
        *pixel = if class == 0 {
            Rgb([0, 0, 0])
        } else {
            Rgb([
                ((class * 67) % 256) as u8,
                ((class * 139) % 256) as u8,
                ((class * 197) % 256) as u8,
            ])
        };
    }
    pixels.save(&args[3])?;
    for (i, count) in counts.iter().enumerate().filter(|(_, n)| **n > 0) {
        println!("{}: {} pixels", LABELS[i], count);
    }
    println!("saved {} ({} x {})", args[3], width, height);
    Ok(())
}
