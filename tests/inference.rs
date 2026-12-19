use coreml_rs::{
    BackedPredictOutput, BufferPool, Capabilities, ComputePlatform, CoreMLError, CoreMLModel,
    FeatureMap, FeatureType, FeatureValue, MLArray, MLDataType, ModelCache, ModelOptions,
    OutputBuffers, PlanStructure, PredictOptions,
};
use ndarray::Array;

// A three-element Float32 ReLU network, serialized as a Core ML specification.
const MODEL: &[u8] = &[
    8, 1, 18, 41, 10, 18, 10, 5, 105, 110, 112, 117, 116, 26, 9, 42, 7, 10, 1, 3, 16, 160, 128, 4,
    82, 19, 10, 6, 111, 117, 116, 112, 117, 116, 26, 9, 42, 7, 10, 1, 3, 16, 160, 128, 4, 162, 31,
    28, 10, 26, 10, 4, 114, 101, 108, 117, 18, 5, 105, 110, 112, 117, 116, 26, 6, 111, 117, 116,
    112, 117, 116, 146, 8, 2, 82, 0,
];

fn inputs(values: Vec<f32>) -> FeatureMap {
    let mut map = FeatureMap::new();
    map.insert(
        "input".into(),
        FeatureValue::MultiArray(MLArray::from(Array::from_vec(values).into_dyn())),
    );
    map
}

fn read_f32(map: &FeatureMap, name: &str) -> Vec<f32> {
    match map.get(name) {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_f32().unwrap().into_raw_vec_and_offset().0,
        other => panic!("expected f32 MultiArray for '{name}', got {other:?}"),
    }
}

#[test]
fn idle_cache_respects_thresholds_and_live_clones() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("relu.mlmodel");
    std::fs::write(&path, MODEL).unwrap();
    let model = CoreMLModel::load_path(&path, &ModelOptions::default()).unwrap();
    let clone = model.clone();
    let observer = model.metrics_handle();
    let mut cache = ModelCache::new();
    cache.insert("relu", model);
    assert_eq!(cache.len(), 1);
    assert!(cache.evict_idle(std::time::Duration::ZERO).is_empty());
    drop(clone);
    cache
        .get(&"relu")
        .unwrap()
        .predict(&inputs(vec![1.0, 2.0, 3.0]), &PredictOptions::default())
        .unwrap();
    assert_eq!(observer.snapshot().completed, 1);
    assert!(cache.evict_idle(std::time::Duration::MAX).is_empty());
    assert_eq!(cache.evict_idle(std::time::Duration::ZERO), vec!["relu"]);
    assert!(cache.is_empty());
}

#[test]
fn compile_load_predict_batch_state_and_metrics() {
    let tmp = tempfile::tempdir().unwrap();
    let source = tmp.path().join("relu.mlmodel");
    std::fs::write(&source, MODEL).unwrap();
    let compiled = tmp.path().join("relu.mlmodelc");
    CoreMLModel::compile_to(&source, &compiled).unwrap();
    let opts = ModelOptions {
        compute_platform: ComputePlatform::Cpu,
        ..Default::default()
    };
    let model = CoreMLModel::load_compiled(&compiled, &opts).unwrap();
    if Capabilities::current().compute_plan {
        let plan = model.compute_plan_detailed(&opts).unwrap();
        match plan.structure {
            PlanStructure::NeuralNetwork { layers } => {
                assert!(!layers.is_empty());
                assert!(layers.iter().any(|layer| !layer.name.is_empty()));
                assert!(layers
                    .iter()
                    .filter_map(|layer| layer.device_usage.as_ref())
                    .all(|usage| !usage.supported.is_empty()));
            }
            other => panic!("expected neural network plan, got {other:?}"),
        }
    }
    let description = model.description();
    let input_spec = description.inputs.get("input").unwrap();
    assert_eq!(input_spec.feature_type, FeatureType::MultiArray);
    assert_eq!(
        description.input_tensor_info("input").unwrap().shape,
        vec![3]
    );

    let observer = model.metrics_handle();
    let pred = PredictOptions::default();
    let output = model.predict(&inputs(vec![-2.0, 1.0, 3.0]), &pred).unwrap();
    assert_eq!(read_f32(&output, "output"), vec![0.0, 1.0, 3.0]);
    assert!(match output.get("output") {
        Some(FeatureValue::MultiArray(arr)) => arr.clone().try_into_i32().is_err(),
        _ => false,
    });

    let pool = BufferPool::new(4);
    let mut buffers = OutputBuffers::with_pool(pool);
    buffers.checkout_into("output", MLDataType::F32, 3).unwrap();
    match model
        .predict_into_buffers(&inputs(vec![-2.0, 1.0, 3.0]), &mut buffers, &pred)
        .unwrap()
    {
        BackedPredictOutput::InBuffers => {
            let out_bytes = buffers.get("output").unwrap().as_bytes();
            let floats: &[f32] = bytemuck::cast_slice(&out_bytes[..12]);
            assert_eq!(floats, &[0.0, 1.0, 3.0]);
        }
        BackedPredictOutput::Owned(map) => {
            assert_eq!(read_f32(&map, "output"), vec![0.0, 1.0, 3.0]);
        }
    }

    let batch = model
        .predict_batch(
            &[inputs(vec![1.0, -2.0, 3.0]), inputs(vec![-1.0, 2.0, -3.0])],
            &pred,
        )
        .unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(read_f32(&batch[1], "output"), vec![0.0, 2.0, 0.0]);

    assert!(model.predict(&FeatureMap::new(), &pred).is_err());
    if Capabilities::current().stateful_prediction {
        assert!(matches!(
            model.new_state(),
            Err(CoreMLError::UnsupportedFeature(_))
        ));
    }

    let metrics = std::thread::spawn(move || observer.snapshot())
        .join()
        .unwrap();
    assert_eq!(metrics.failed, 1);
    assert_eq!(metrics.in_flight, 0);
    assert_eq!(metrics.batch_items, 2);
    assert_eq!(metrics.completed + metrics.failed, metrics.started);
    assert!(metrics.hardware_usage.is_none());
    assert!(metrics.last_started.is_some());
    assert!(metrics.last_completed.is_some());
    assert!(metrics.idle_for.is_some());
    assert!(metrics.latency.unwrap().samples >= 3);
}

#[test]
fn errors_preserve_native_details() {
    let err = match CoreMLModel::load_compiled("/no/such/model.mlmodelc", &ModelOptions::default())
    {
        Ok(_) => panic!("missing model loaded"),
        Err(err) => err,
    };
    assert!(matches!(err, CoreMLError::InvalidPath(_)));
    let tmp = tempfile::tempdir().unwrap();
    let bad = tmp.path().join("bad.mlmodelc");
    std::fs::create_dir_all(&bad).unwrap();
    let load_err = CoreMLModel::load_compiled(&bad, &ModelOptions::default()).unwrap_err();
    match load_err {
        CoreMLError::Load(failure) => {
            assert!(!failure.error.domain.is_empty());
            assert!(!failure.error.description.is_empty());
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[cfg(feature = "metal")]
#[test]
fn surface_buffer_to_metal_texture_shares_storage() {
    use coreml_rs::{metal::MetalTextureCache, SurfaceBuffer};
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLPixelFormat, MTLTexture};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return;
    };
    let surface = match SurfaceBuffer::new_f16(vec![2, 4]) {
        Ok(sb) => sb,
        Err(err) if err.contains("-6662") => return,
        Err(err) => panic!("{err}"),
    };
    let cache = MetalTextureCache::new(&device).unwrap();
    let texture = unsafe { cache.texture_from_surface_buffer(&surface, MTLPixelFormat::R16Float) }
        .unwrap();
    assert_eq!(texture.as_native().width(), 4);
    assert_eq!(texture.as_native().height(), 2);
}

#[test]
fn loads_legacy_specification_from_memory() {
    if !Capabilities::current().in_memory_model {
        return;
    }
    let opts = ModelOptions {
        compute_platform: ComputePlatform::Cpu,
        ..Default::default()
    };
    let model = CoreMLModel::load_bytes(MODEL.to_vec(), &opts).unwrap();
    let output = model
        .predict(&inputs(vec![-2.0, 1.0, 3.0]), &PredictOptions::default())
        .unwrap();
    assert_eq!(read_f32(&output, "output"), vec![0.0, 1.0, 3.0]);
    assert_eq!(model.metrics().completed, 1);
    if Capabilities::current().compute_plan {
        let plan = model.compute_plan_detailed(&opts).unwrap();
        assert!(matches!(
            plan.structure,
            PlanStructure::NeuralNetwork { .. }
        ));
    }
    let invalid = CoreMLModel::load_bytes(vec![0, 1, 2], &ModelOptions::default());
    assert!(matches!(invalid, Err(CoreMLError::Load(_))));
}
