//! Opt-in integration checks for real, separately downloaded models.
use coreml_rs::{
    CoreMLModel, FeatureDict, FeatureMap, FeatureValue, ModelOptions, PixelBuffer, PlanStructure,
    PredictOptions,
};
use image::imageops::FilterType;

fn pixel_buffer_from_rgba8(width: usize, height: usize, rgba: &[u8]) -> PixelBuffer {
    let mut bgra = vec![0u8; rgba.len()];
    for (dst, src) in bgra.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }
    PixelBuffer::from_bgra(width, height, &bgra).unwrap()
}

fn map1(name: &str, value: FeatureValue) -> FeatureMap {
    let mut map = FeatureMap::new();
    map.insert(name.to_string(), value);
    map
}

#[test]
#[ignore = "run scripts/download-example-models.sh first; requires Core ML system services"]
fn apple_models_classify_and_segment_the_sample_image() {
    let pred = PredictOptions::default();
    for (path, dictionary, width, height) in [
        (
            "demo/models/MobileNetV2FP16.mlmodel",
            "classLabelProbs",
            224,
            224,
        ),
        (
            "demo/models/FastViTT8F16.mlpackage",
            "classLabel_probs",
            256,
            256,
        ),
        ("demo/models/DeepLabV3FP16.mlmodel", "", 513, 513),
    ] {
        let model = CoreMLModel::load_path(path, &ModelOptions::default()).unwrap();
        let image = image::open("demo/models/dog.jpg")
            .unwrap()
            .resize_exact(width, height, FilterType::Triangle)
            .to_rgba8();
        let pb = pixel_buffer_from_rgba8(width as usize, height as usize, image.as_raw());
        let output = model.predict(&map1("image", FeatureValue::Image(pb)), &pred).unwrap();
        if dictionary.is_empty() {
            let mask = match output.get("semanticPredictions") {
                Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_i32().unwrap(),
                other => panic!("expected i32 mask, got {other:?}"),
            };
            assert_eq!(mask.shape(), &[height as usize, width as usize]);
            assert!(
                mask.as_slice().unwrap().contains(&12),
                "dog class absent from segmentation"
            );
        } else {
            let label = match output.get("classLabel") {
                Some(FeatureValue::String(s)) => s.clone(),
                other => panic!("expected string label, got {other:?}"),
            };
            assert!(
                label.to_lowercase().contains("samoyed"),
                "unexpected label: {label}"
            );
            assert!(matches!(
                output.get(dictionary),
                Some(FeatureValue::Dictionary(FeatureDict::StringKeys(dict))) if !dict.is_empty()
            ));
        }
    }
}

#[test]
#[ignore = "requires downloaded FastViT package and macOS 15+"]
fn loads_mlprogram_weights_from_memory() {
    if !coreml_rs::Capabilities::current().in_memory_blobs {
        return;
    }
    let root = std::path::Path::new("demo/models/FastViTT8F16.mlpackage/Data/com.apple.CoreML");
    let specification = std::fs::read(root.join("model.mlmodel")).unwrap();
    let weights = std::fs::read(root.join("weights/weight.bin")).unwrap();
    let opts = ModelOptions::default();
    let model = CoreMLModel::load_package(
        specification,
        vec![("weights/weight.bin".into(), weights)],
        &opts,
    )
    .unwrap();
    let image = image::open("demo/models/dog.jpg")
        .unwrap()
        .resize_exact(256, 256, FilterType::Triangle)
        .to_rgba8();
    let input = map1(
        "image",
        FeatureValue::Image(pixel_buffer_from_rgba8(256, 256, image.as_raw())),
    );
    for _ in 0..3 {
        let output = model.predict(&input, &PredictOptions::default()).unwrap();
        let label = match output.get("classLabel") {
            Some(FeatureValue::String(s)) => s.clone(),
            other => panic!("expected string label, got {other:?}"),
        };
        assert!(
            label.to_lowercase().contains("samoyed"),
            "unexpected label: {label}"
        );
    }
    let plan = model.compute_plan_detailed(&opts).unwrap();
    assert!(matches!(plan.structure, PlanStructure::Program { .. }));
}
