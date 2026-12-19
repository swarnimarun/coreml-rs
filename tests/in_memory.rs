#[path = "fixtures/in_memory_program.rs"]
mod fixture;

use coreml_rs::{
    Capabilities, ComputePlatform, CoreMLError, CoreMLModel, FeatureMap, FeatureValue, MLArray,
    ModelOptions, PlanStructure, PredictOptions,
};
use half::f16;
use ndarray::Array;

#[test]
fn loads_program_with_external_weights_and_returns_its_plan() {
    if !Capabilities::current().in_memory_blobs {
        return;
    }
    let opts = ModelOptions {
        compute_platform: ComputePlatform::Cpu,
        ..Default::default()
    };
    let model = CoreMLModel::load_package(
        fixture::MODEL.to_vec(),
        vec![("weights/weight.bin".into(), fixture::WEIGHTS.to_vec())],
        &opts,
    )
    .unwrap();
    let input: Vec<_> = (0..16).map(|n| f16::from_f32(n as f32 - 8.0)).collect();
    let mut map = FeatureMap::new();
    map.insert(
        "x".into(),
        FeatureValue::MultiArray(MLArray::from(
            Array::from_shape_vec(vec![1, 16], input.clone())
                .unwrap()
                .into_dyn(),
        )),
    );
    let output = model.predict(&map, &PredictOptions::default()).unwrap();
    let result = match output.get("y") {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f16().unwrap(),
        other => panic!("expected f16 MultiArray, got {other:?}"),
    };
    for (actual, original) in result.as_slice().unwrap().iter().zip(input) {
        assert_eq!(actual.to_f32(), 2.0 * original.to_f32());
    }
    let plan = model.compute_plan_detailed(&opts).unwrap();
    match plan.structure {
        PlanStructure::Program { functions } => assert!(functions
            .iter()
            .any(|function| !function.block.operations.is_empty())),
        other => panic!("expected program plan, got {other:?}"),
    }
    let metrics = model.metrics();
    assert_eq!(
        (metrics.started, metrics.completed, metrics.failed),
        (1, 1, 0)
    );
    assert_eq!(metrics.latency.unwrap().samples, 1);
}

#[test]
fn invalid_blob_mappings_return_errors() {
    if !Capabilities::current().in_memory_blobs {
        return;
    }
    let missing = CoreMLModel::load_package(
        fixture::MODEL.to_vec(),
        Vec::new(),
        &ModelOptions::default(),
    );
    assert!(missing.is_err());

    let duplicate = CoreMLModel::load_package(
        fixture::MODEL.to_vec(),
        vec![
            ("weights/weight.bin".into(), fixture::WEIGHTS.to_vec()),
            ("weights/weight.bin".into(), fixture::WEIGHTS.to_vec()),
        ],
        &ModelOptions::default(),
    );
    assert!(matches!(duplicate, Err(CoreMLError::InvalidInput(_))));
}
