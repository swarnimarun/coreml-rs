#[path = "fixtures/stateful.rs"]
mod fixture;
#[path = "fixtures/multifunction.rs"]
mod multifunction_fixture;

use coreml_rs::{
    Capabilities, ComputePlatform, CoreMLError, CoreMLModel, FeatureMap, FeatureValue, MLArray,
    ModelCache, ModelOptions, PlanStructure, PredictOptions,
};
use half::f16;
use ndarray::Array;

fn map1(name: &str, value: FeatureValue) -> FeatureMap {
    let mut map = FeatureMap::new();
    map.insert(name.to_string(), value);
    map
}

fn scalar_f16(v: f32) -> FeatureMap {
    map1(
        "x",
        FeatureValue::MultiArray(MLArray::from(
            Array::from_vec(vec![f16::from_f32(v)]).into_dyn(),
        )),
    )
}

fn read_f16_0(map: &FeatureMap, name: &str) -> f32 {
    match map.get(name) {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f16().unwrap().as_slice().unwrap()[0].to_f32(),
        other => panic!("expected f16 MultiArray for '{name}', got {other:?}"),
    }
}

fn write_pkg(root: &std::path::Path, model_bytes: &[u8]) {
    let data = root.join("Data/com.apple.CoreML");
    std::fs::create_dir_all(data.join("weights")).unwrap();
    std::fs::write(data.join("model.mlmodel"), model_bytes).unwrap();
    std::fs::write(
        root.join("Manifest.json"),
        r#"{"fileFormatVersion":"1.0.0","itemInfoEntries":{"model":{"author":"com.apple.CoreML","description":"model","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"},"weights":{"author":"com.apple.CoreML","description":"weights","name":"weights","path":"com.apple.CoreML/weights"}},"rootModelIdentifier":"model"}"#,
    )
    .unwrap();
}

#[test]
fn state_persists_and_is_tied_to_its_model() {
    if !Capabilities::current().stateful_prediction {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("Accumulator.mlpackage");
    write_pkg(&package, fixture::MODEL);
    let compiled = temp.path().join("Accumulator.mlmodelc");
    CoreMLModel::compile_to(&package, &compiled).unwrap();

    let model = CoreMLModel::load_compiled(&compiled, &ModelOptions::default()).unwrap();
    let other = CoreMLModel::load_compiled(&compiled, &ModelOptions::default()).unwrap();
    let pinned = CoreMLModel::load_compiled(&compiled, &ModelOptions::default()).unwrap();
    let state_pin = pinned.new_state().unwrap();
    let mut cache = ModelCache::new();
    cache.insert("stateful", pinned);
    assert!(cache.evict_idle(std::time::Duration::ZERO).is_empty());
    drop(state_pin);
    assert_eq!(
        cache.evict_idle(std::time::Duration::ZERO),
        vec!["stateful"]
    );

    let plan = model.compute_plan_detailed(&ModelOptions::default()).unwrap();
    match plan.structure {
        PlanStructure::Program { functions } => {
            assert!(!functions.is_empty());
            assert!(functions
                .iter()
                .any(|function| !function.block.operations.is_empty()));
        }
        other => panic!("expected program plan, got {other:?}"),
    }

    let mut state = model.new_state().unwrap();
    let inputs = scalar_f16(1.0);
    let pred = PredictOptions::default();
    assert!(matches!(
        other.predict_stateful(&inputs, &mut state, &pred),
        Err(CoreMLError::WrongModelState)
    ));
    for expected in [1.0, 2.0, 3.0] {
        let output = model.predict_stateful(&inputs, &mut state, &pred).unwrap();
        assert_eq!(read_f16_0(&output, "y"), expected);
    }
    let mut independent = model.new_state().unwrap();
    let output = model
        .predict_stateful(&inputs, &mut independent, &pred)
        .unwrap();
    assert_eq!(read_f16_0(&output, "y"), 1.0);
}

#[test]
fn named_functions_share_state_only_when_loaded_from_the_same_family() {
    if !Capabilities::current().stateful_prediction {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("MultiAccumulator.mlpackage");
    write_pkg(&package, multifunction_fixture::MODEL);
    let compiled = temp.path().join("MultiAccumulator.mlmodelc");
    CoreMLModel::compile_to(&package, &compiled).unwrap();

    let decode = CoreMLModel::load_compiled(
        &compiled,
        &ModelOptions {
            compute_platform: ComputePlatform::Cpu,
            function_name: Some("decode".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let prefill = decode.load_function_sharing_state("prefill").unwrap();
    assert!(matches!(
        decode.load_function_sharing_state("different"),
        Err(CoreMLError::UnsupportedFeature(_))
    ));
    let separate = CoreMLModel::load_compiled(
        &compiled,
        &ModelOptions {
            compute_platform: ComputePlatform::Cpu,
            function_name: Some("prefill".into()),
            ..Default::default()
        },
    )
    .unwrap();

    let mut state = decode.new_state().unwrap();
    let pred = PredictOptions::default();
    for (model, input, expected) in [
        (&decode, 1.0, 1.0),
        (&prefill, 2.0, 3.0),
        (&decode, 3.0, 6.0),
    ] {
        let output = model
            .predict_stateful(&scalar_f16(input), &mut state, &pred)
            .unwrap();
        assert_eq!(read_f16_0(&output, "y"), expected);
    }
    assert!(matches!(
        separate.predict_stateful(&scalar_f16(1.0), &mut state, &pred),
        Err(CoreMLError::WrongModelState)
    ));
    assert_eq!(decode.metrics().completed, 2);
    assert_eq!(prefill.metrics().completed, 1);
}
