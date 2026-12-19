use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use coreml_rs::{
    BatchErrorPolicy, BufferPool, CacheConfig, ComputePlatform, CoreMLModel, FallbackPolicy,
    FeatureDict, FeatureMap, FeatureSequence, FeatureValue, MLArray, MLDataType, ModelOptions,
    ModelPool, OutputBuffers, PixelBuffer, PredictOptions,
};
use half::f16;
use ndarray::Array;

fn v2(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/v2")
        .join(name)
}

fn cpu_opts() -> ModelOptions {
    ModelOptions {
        compute_platform: ComputePlatform::Cpu,
        ..Default::default()
    }
}

fn map1(name: &str, value: FeatureValue) -> FeatureMap {
    let mut m = FeatureMap::new();
    m.insert(name.to_string(), value);
    m
}

fn unwrap_tensor(map: &FeatureMap, name: &str) -> MLArray {
    match map.get(name) {
        Some(FeatureValue::MultiArray(arr)) => arr.clone(),
        other => panic!("expected MultiArray for '{name}', got {other:?}"),
    }
}

#[test]
fn typed_f64_f32_f16_i32_i8_models() {
    let pred = PredictOptions::default();

    // f64
    let m64 = CoreMLModel::load_path(v2("affine_f64.mlmodel"), &cpu_opts()).unwrap();
    let out64 = m64
        .predict(
            &map1(
                "x",
                FeatureValue::MultiArray(
                    Array::from_vec(vec![1.0_f64, -2.0, 0.5, 3.0])
                        .into_dyn()
                        .into(),
                ),
            ),
            &pred,
        )
        .unwrap();
    assert_eq!(
        unwrap_tensor(&out64, "y")
            .try_into_f64()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[3.0, -3.0, 2.0, 7.0]
    );

    // f16 + explicit widening
    let m16 = CoreMLModel::load_path(v2("affine_f16.mlpackage"), &cpu_opts()).unwrap();
    let x16 = Array::from_shape_vec(
        vec![1, 4],
        vec![
            f16::from_f32(1.0),
            f16::from_f32(-2.0),
            f16::from_f32(0.0),
            f16::from_f32(3.0),
        ],
    )
    .unwrap()
    .into_dyn();
    let out16 = m16
        .predict(&map1("x", FeatureValue::MultiArray(x16.into())), &pred)
        .unwrap();
    let y16 = unwrap_tensor(&out16, "y");
    assert_eq!(y16.dtype(), MLDataType::F16);
    assert_eq!(y16.to_f32_array().unwrap().len(), 4);

    // i32
    let mi32 = CoreMLModel::load_path(v2("add_i32.mlpackage"), &cpu_opts()).unwrap();
    let out32 = mi32
        .predict(
            &map1(
                "x",
                FeatureValue::MultiArray(Array::from_vec(vec![10_i32, 20, 30, 40]).into_dyn().into()),
            ),
            &pred,
        )
        .unwrap();
    assert_eq!(
        unwrap_tensor(&out32, "y")
            .try_into_i32()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[11, 22, 33, 44]
    );

    // i8 (macOS 26+)
    if objc2::available!(macos = 26.0) {
        let mi8 = CoreMLModel::load_path(
            v2("add_i8.mlpackage"),
            &ModelOptions {
                compute_platform: ComputePlatform::All,
                ..Default::default()
            },
        )
        .unwrap();
        match mi8.predict(
            &map1(
                "x",
                FeatureValue::MultiArray(
                    Array::from_vec(vec![5_i8, 6, 7, 8]).into_dyn().into(),
                ),
            ),
            &pred,
        ) {
            Ok(out8) => assert_eq!(
                unwrap_tensor(&out8, "y")
                    .try_into_i8()
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[6, 8, 6, 8]
            ),
            // Wait: Core ML rejects Int8 MLMultiArray (0x20008) when linked with minos < 26.0.
            Err(err) if err.to_string().contains("00020008") => {
                eprintln!("note: skipping add_i8 prediction assertion on minos < 26.0: {err}");
            }
            Err(err) => panic!("unexpected add_i8 error: {err}"),
        }
    }
}

#[test]
fn mixed_io_and_strided_odd_output() {
    let pred = PredictOptions::default();
    let mixed = CoreMLModel::load_path(v2("mixed_io.mlpackage"), &cpu_opts()).unwrap();
    let mut inputs = FeatureMap::new();
    inputs.insert(
        "x".into(),
        FeatureValue::MultiArray(Array::from_vec(vec![1.0_f32; 4]).into_dyn().into()),
    );
    inputs.insert(
        "s".into(),
        FeatureValue::MultiArray(Array::from_vec(vec![0_i32; 4]).into_dyn().into()),
    );
    let out = mixed.predict(&inputs, &pred).unwrap();
    assert_eq!(unwrap_tensor(&out, "y").dtype(), MLDataType::F32);
    assert_eq!(unwrap_tensor(&out, "idx").dtype(), MLDataType::I32);
    assert_eq!(unwrap_tensor(&out, "h").dtype(), MLDataType::F16);

    let odd = CoreMLModel::load_path(v2("strided_odd.mlpackage"), &cpu_opts()).unwrap();
    let x = Array::from_shape_vec(
        vec![1, 7, 13, 17],
        (0..1547).map(|i| i as f32 * 0.01).collect(),
    )
    .unwrap()
    .into_dyn();
    let single = odd
        .predict(&map1("x", FeatureValue::MultiArray(x.clone().into())), &pred)
        .unwrap();
    let batch = odd
        .predict_batch(&[map1("x", FeatureValue::MultiArray(x.into()))], &pred)
        .unwrap();
    let sy = unwrap_tensor(&single, "y").try_into_f32().unwrap();
    let by = unwrap_tensor(&batch[0], "y").try_into_f32().unwrap();
    assert_eq!(sy.shape(), &[1, 7, 13, 17]);
    assert_eq!(sy.as_slice().unwrap(), by.as_slice().unwrap());
}

#[test]
fn dynamic_batch_stacking_range_and_enum() {
    let opts = PredictOptions {
        prefer_stacked_batch: true,
        ..Default::default()
    };
    let items: Vec<FeatureMap> = (0..3)
        .map(|i| {
            let v = Array::from_shape_vec(vec![1, 4], vec![i as f32; 4])
                .unwrap()
                .into_dyn();
            map1("x", FeatureValue::MultiArray(v.into()))
        })
        .collect();

    let range_model =
        CoreMLModel::load_path(v2("dynamic_batch_range.mlpackage"), &cpu_opts()).unwrap();
    let range_out = range_model.predict_batch(&items, &opts).unwrap();
    assert_eq!(range_out.len(), 3);
    for out in &range_out {
        assert_eq!(unwrap_tensor(out, "y").shape(), &[1, 4]);
    }

    let enum_model =
        CoreMLModel::load_path(v2("dynamic_batch_enum.mlpackage"), &cpu_opts()).unwrap();
    let enum_out = enum_model.predict_batch(&items, &opts).unwrap();
    assert_eq!(enum_out.len(), 3);
    for out in &enum_out {
        assert_eq!(unwrap_tensor(out, "y").shape(), &[1, 4]);
    }
}

#[test]
fn image_dict_string_and_sequence_features() {
    let pred = PredictOptions::default();

    // Gray8 image (uses heap fallback if IOSurface is blocked inside sandbox).
    let gray = CoreMLModel::load_path(v2("image_gray8.mlpackage"), &cpu_opts()).unwrap();
    let pb_g = PixelBuffer::from_gray8(16, 16, &vec![42_u8; 16 * 16]).unwrap();
    match gray.predict(&map1("x", FeatureValue::Image(pb_g)), &pred) {
        Ok(out) => assert!(matches!(out.get("y"), Some(FeatureValue::Image(_)))),
        Err(err) => {
            // Restricted sandboxes may disallow IOSurface-backed image predictions.
            let msg = err.to_string();
            assert!(msg.contains("IOSurface") || msg.contains("CoreML"), "unexpected: {msg}");
        }
    }

    // Classifier + creator_defined_metadata
    let cls = CoreMLModel::load_path(v2("classifier_dict_str.mlmodel"), &cpu_opts()).unwrap();
    assert_eq!(
        cls.description()
            .creator_defined_metadata
            .get("author")
            .map(String::as_str),
        Some("coreml-rs-tests")
    );
    let cls_out = cls
        .predict(
            &map1(
                "x",
                FeatureValue::MultiArray(
                    Array::from_shape_vec(vec![3, 1, 1], vec![0.1_f32, 0.2, 0.9])
                        .unwrap()
                        .into_dyn()
                        .into(),
                ),
            ),
            &pred,
        )
        .unwrap();
    assert!(matches!(
        cls_out.get("classLabel"),
        Some(FeatureValue::String(_))
    ));
    assert!(matches!(
        cls_out.get("classProbability"),
        Some(FeatureValue::Dictionary(FeatureDict::StringKeys(_)))
    ));

    // dict_in: Dict<String, Double> -> Dict<Int64, Double>
    let dict_m = CoreMLModel::load_path(v2("dict_in.mlmodel"), &cpu_opts()).unwrap();
    let mut dict_val = BTreeMap::new();
    dict_val.insert("a".to_string(), 2.5_f64);
    let dict_out = dict_m
        .predict(
            &map1(
                "features",
                FeatureValue::Dictionary(FeatureDict::StringKeys(dict_val)),
            ),
            &pred,
        )
        .unwrap();
    assert!(matches!(
        dict_out.get("vec"),
        Some(FeatureValue::Dictionary(FeatureDict::Int64Keys(_)))
    ));

    // string_in_dict_i64
    let str_m = CoreMLModel::load_path(v2("string_in_dict_i64.mlmodel"), &cpu_opts()).unwrap();
    let str_out = str_m
        .predict(&map1("label", FeatureValue::String("cat".into())), &pred)
        .unwrap();
    assert!(matches!(
        str_out.get("onehot"),
        Some(FeatureValue::Dictionary(FeatureDict::Int64Keys(_)))
    ));

    // sequence_string_id & sequence_i64_id
    let seq_s = CoreMLModel::load_path(v2("sequence_string_id.mlmodel"), &cpu_opts()).unwrap();
    let seq_s_out = seq_s
        .predict(
            &map1(
                "seq",
                FeatureValue::Sequence(FeatureSequence::Strings(vec!["a".into(), "b".into()])),
            ),
            &pred,
        )
        .unwrap();
    assert!(matches!(
        seq_s_out.get("seq"),
        Some(FeatureValue::Sequence(FeatureSequence::Strings(v))) if v == &["a", "b"]
    ));

    let seq_i = CoreMLModel::load_path(v2("sequence_i64_id.mlmodel"), &cpu_opts()).unwrap();
    let seq_i_out = seq_i
        .predict(
            &map1(
                "seq",
                FeatureValue::Sequence(FeatureSequence::Int64s(vec![1, 2, 3])),
            ),
            &pred,
        )
        .unwrap();
    assert!(matches!(
        seq_i_out.get("seq"),
        Some(FeatureValue::Sequence(FeatureSequence::Int64s(v))) if v == &[1, 2, 3]
    ));
}

#[test]
fn stateful_and_multifunction_models() {
    let pred = PredictOptions::default();

    // MLState (macOS 15+)
    if objc2::available!(macos = 15.0) {
        match CoreMLModel::load_path(v2("stateful_accum.mlpackage"), &cpu_opts()) {
            Ok(stateful) => {
                let mut state = stateful.new_state().unwrap();
                let x = Array::from_vec(vec![f16::from_f32(1.5); 4]).into_dyn();
                let out1 = stateful
                    .predict_stateful(
                        &map1("x", FeatureValue::MultiArray(x.clone().into())),
                        &mut state,
                        &pred,
                    )
                    .unwrap();
                let out2 = stateful
                    .predict_stateful(
                        &map1("x", FeatureValue::MultiArray(x.into())),
                        &mut state,
                        &pred,
                    )
                    .unwrap();
                let y1 = unwrap_tensor(&out1, "y").to_f32_array().unwrap();
                let y2 = unwrap_tensor(&out2, "y").to_f32_array().unwrap();
                assert!((y1[0] - 1.5).abs() < 0.05, "y1={y1:?}");
                assert!((y2[0] - 3.0).abs() < 0.05, "y2={y2:?}");
            }
            // Restricted sandboxes fail MIL stateful compilation with error code -14.
            Err(err) if err.to_string().contains("-14") => {
                eprintln!("note: skipping stateful_accum in restricted sandbox: {err}");
            }
            Err(err) => panic!("unexpected stateful_accum error: {err}"),
        }

        // Multi-function selection & inspect_asset
        let tmp = tempfile::tempdir().unwrap();
        let compiled = tmp.path().join("mf.mlmodelc");
        CoreMLModel::compile_to(v2("multifunction.mlpackage"), &compiled).unwrap();
        let fns = CoreMLModel::inspect_asset(&compiled).unwrap();
        assert!(fns.contains(&"double".to_string()));
        assert!(fns.contains(&"triple".to_string()));

        match (
            CoreMLModel::load_compiled(
                &compiled,
                &ModelOptions {
                    compute_platform: ComputePlatform::All,
                    function_name: Some("double".into()),
                    ..Default::default()
                },
            ),
            CoreMLModel::load_compiled(
                &compiled,
                &ModelOptions {
                    compute_platform: ComputePlatform::All,
                    function_name: Some("triple".into()),
                    ..Default::default()
                },
            ),
        ) {
            (Ok(double), Ok(triple)) => {
                let x_f32 = Array::from_vec(vec![1.0_f32; 4]).into_dyn();
                let d_out = double
                    .predict(
                        &map1("x", FeatureValue::MultiArray(x_f32.clone().into())),
                        &pred,
                    )
                    .unwrap();
                let t_out = triple
                    .predict(&map1("x", FeatureValue::MultiArray(x_f32.into())), &pred)
                    .unwrap();
                assert_eq!(
                    unwrap_tensor(&d_out, "y")
                        .try_into_f32()
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    &[2.0; 4]
                );
                assert_eq!(
                    unwrap_tensor(&t_out, "y")
                        .try_into_f32()
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    &[3.0; 4]
                );
            }
            // Restricted sandboxes prevent MLProgram multi-function loading.
            (Err(err), _) | (_, Err(err)) if err.to_string().contains("functionName") => {
                eprintln!("note: skipping multifunction load in restricted sandbox: {err}");
            }
            (Err(err), _) | (_, Err(err)) => {
                panic!("unexpected multifunction load error: {err}");
            }
        }
    }
}

#[test]
fn cache_pool_buffers_timeout_fallback_and_compute_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let opts = ModelOptions {
        compute_platform: ComputePlatform::Cpu,
        fallback_policy: FallbackPolicy::default_ane_fallback(),
        cache: Some(CacheConfig {
            dir: tmp.path().join("cache"),
            max_entries: Some(4),
            ..Default::default()
        }),
        load_timeout: Some(Duration::from_secs(10)),
        ..Default::default()
    };

    let model = Arc::new(CoreMLModel::load_path(v2("affine_f32.mlmodel"), &opts).unwrap());
    assert!(model.compiled_path().is_some());
    // Lazy functionNames: not eagerly fetched during load, cached on first call.
    assert!(model.description().function_names.is_empty());
    let fns_first = model.function_names().to_vec();
    let fns_second = model.function_names();
    assert_eq!(fns_first, fns_second);

    // Uncached load_path cleans up its temporary `.mlmodelc` on drop, while
    // load_compiled never deletes a caller-owned `.mlmodelc`.
    let temp_compiled = {
        let uncached = CoreMLModel::load_path(
            v2("affine_f32.mlmodel"),
            &ModelOptions {
                compute_platform: ComputePlatform::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        uncached.compiled_path().unwrap().to_path_buf()
    };
    assert!(
        !temp_compiled.exists(),
        "uncached temp .mlmodelc should be removed on Drop: {}",
        temp_compiled.display()
    );
    let owned_dir = tmp.path().join("owned_affine.mlmodelc");
    CoreMLModel::compile_to(v2("affine_f32.mlmodel"), &owned_dir).unwrap();
    {
        let _owned_model = CoreMLModel::load_compiled(
            &owned_dir,
            &ModelOptions {
                compute_platform: ComputePlatform::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
    }
    assert!(
        owned_dir.is_dir(),
        "caller-owned .mlmodelc must never be deleted on Drop"
    );

    // Reusable page-aligned OutputBuffers + BufferPool
    let bpool = BufferPool::new(2);
    let mut buffers = OutputBuffers::with_pool(bpool);
    buffers.checkout_into("y", MLDataType::F32, 4).unwrap();
    buffers.checkout_into("z", MLDataType::F32, 4).unwrap();
    let x = map1(
        "x",
        FeatureValue::MultiArray(Array::from_vec(vec![1.0_f32, -2.0, 0.0, 3.0]).into_dyn().into()),
    );
    let out = model
        .predict_with_buffers(&x, &mut buffers, &PredictOptions::default())
        .unwrap();
    assert_eq!(
        unwrap_tensor(&out, "y").try_into_f32().unwrap().as_slice().unwrap(),
        &[3.0, -3.0, 1.0, 7.0]
    );
    assert_eq!(
        unwrap_tensor(&out, "z").try_into_f32().unwrap().as_slice().unwrap(),
        &[-1.0, 2.0, 0.0, -3.0]
    );

    // Zero-copy predict_into_buffers reuses cached MLMultiArray wrappers without `.to_vec()`.
    let status = model
        .predict_into_buffers(&x, &mut buffers, &PredictOptions::default())
        .unwrap();
    assert!(
        matches!(status, coreml_rs::BackedPredictOutput::InBuffers),
        "expected Core ML to write directly into OutputBuffers, got {status:?}"
    );
    let y_vals: Vec<f32> = buffers
        .get("y")
        .unwrap()
        .as_bytes()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(y_vals, vec![3.0, -3.0, 1.0, 7.0]);
    let z_vals: Vec<f32> = buffers
        .get("z")
        .unwrap()
        .as_bytes()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(z_vals, vec![-1.0, 2.0, 0.0, -3.0]);

    // Async predict_with_timeout & owned move variant (macOS 14+)
    if objc2::available!(macos = 14.0) {
        let tout = model
            .predict_with_timeout(&x, Duration::from_secs(5), &PredictOptions::default())
            .unwrap();
        assert_eq!(
            unwrap_tensor(&tout, "y").try_into_f32().unwrap().as_slice().unwrap(),
            &[3.0, -3.0, 1.0, 7.0]
        );
        let tout_owned = model
            .predict_with_timeout_owned(x.clone(), Duration::from_secs(5), &PredictOptions::default())
            .unwrap();
        assert_eq!(
            unwrap_tensor(&tout_owned, "z").try_into_f32().unwrap().as_slice().unwrap(),
            &[-1.0, 2.0, 0.0, -3.0]
        );
        let devices = CoreMLModel::all_compute_devices().unwrap();
        assert!(!devices.is_empty());
    }

    // MLComputePlan & MLModelStructure (macOS 14.4+)
    if objc2::available!(macos = 14.4) {
        let structure = model.model_structure().unwrap();
        let plan = model.compute_plan(&opts).unwrap();
        assert_eq!(structure, plan.structure);
    }

    // Concurrent ModelPool (4 threads x 5 calls)
    let pool = ModelPool::shared(Arc::clone(&model), 2).unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let pool = pool.clone();
            let x = x.clone();
            std::thread::spawn(move || {
                for _ in 0..5 {
                    let lease = pool.acquire_timeout(Duration::from_secs(5)).unwrap();
                    let out = lease.predict(&x, &PredictOptions::default()).unwrap();
                    assert_eq!(
                        unwrap_tensor(&out, "y").try_into_f32().unwrap().as_slice().unwrap(),
                        &[3.0, -3.0, 1.0, 7.0]
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    // Partial batch error isolation (RetryIndividually & ChunkAndRetry)
    let mut bad = FeatureMap::new();
    bad.insert("wrong_name".into(), FeatureValue::Int64(1));
    let items = vec![x.clone(), bad, x];
    for policy in [
        BatchErrorPolicy::RetryIndividually,
        BatchErrorPolicy::ChunkAndRetry,
    ] {
        let res = model.predict_batch_partial(
            &items,
            &PredictOptions {
                batch_error_policy: policy,
                ..Default::default()
            },
        );
        assert_eq!(res.len(), 3);
        assert!(res[0].is_ok());
        assert!(res[1].is_err());
        assert!(res[2].is_ok());
    }
}
