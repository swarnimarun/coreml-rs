use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::sel;
use objc2_core_ml::{
    MLBatchProvider, MLComputeUnits, MLFeatureDescription, MLFeatureProvider, MLFeatureValue,
    MLModel, MLModelAsset, MLModelConfiguration, MLMultiArray, MLOptimizationHints,
    MLPredictionOptions, MLReshapeFrequencyHint, MLSpecializationStrategy, MLState,
};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSError, NSObjectProtocol, NSString, NSURL};

use crate::error::{CoreMLError, LoadFailure, LoadSource, NativeCoreMLError};
use crate::mlarray::{MLArray, MLDataType};
use crate::model::BackedPredictOutput;
use crate::options::{
    ComputePlatform, ModelOptions, PredictOptions, ReshapeFrequency, SpecializationStrategy,
};
use crate::pool::{BackedEntry, CachedArray, OutputBuffers, PageAlignedBuffer};
use crate::sys::availability::{
    macos_13, macos_14, macos_14_4, macos_15, wait_for_slot, wait_slot_generic, with_pool,
    AsyncSlot, WaitOutcome,
};
use crate::sys::batch::RustBatchProvider;
use crate::sys::error::error_from_nserror;
use crate::sys::feature::{
    build_feature_provider, build_feature_provider_borrowed, build_feature_provider_owned,
    extract_feature_map, parse_model_description,
};
use crate::sys::multi_array::{copy_ml_array, multi_array_borrowed, verify_backing};
use crate::sys::url::{parse_file_url, path_to_file_url};
use crate::types::{FeatureKind, FeatureMap, FeatureValue, ModelDescription};

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_model_id() -> u64 {
    NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) struct StaticOutputMeta {
    pub(crate) name: String,
    pub(crate) ns_name: Retained<NSString>,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: MLDataType,
    pub(crate) byte_len: usize,
    pub(crate) description: Option<Retained<MLFeatureDescription>>,
}

/// Precomputed immutable output metadata cached per `ActiveModel` so steady-state
/// predictions skip `modelDescription()`, `outputDescriptionsByName()`, and
/// per-call `NSString` allocations.
pub(crate) struct OutputMeta {
    pub(crate) all_static_backable: bool,
    pub(crate) outputs: Vec<StaticOutputMeta>,
}

// SAFETY: Every field in `OutputMeta` / `StaticOutputMeta` (`NSString`,
// `MLFeatureDescription`, shapes, and primitive scalars) is immutable after
// construction and used only for read-only metadata lookups and
// `isAllowedValue:` checks.
unsafe impl Send for OutputMeta {}
unsafe impl Sync for OutputMeta {}

pub(crate) fn build_output_meta(model: &MLModel, description: &ModelDescription) -> OutputMeta {
    let all_static_backable = !description.outputs.is_empty()
        && description.outputs.values().all(|spec| match &spec.kind {
            FeatureKind::MultiArray(info) => info.constraint.allows_static_backing(&info.shape),
            _ => false,
        });
    if !all_static_backable {
        return OutputMeta {
            all_static_backable: false,
            outputs: Vec::new(),
        };
    }
    let outputs = with_pool(|| {
        let model_desc: Option<Retained<objc2_core_ml::MLModelDescription>> =
            unsafe { objc2::msg_send![model, modelDescription] };
        let out_descs = model_desc.map(|desc| unsafe { desc.outputDescriptionsByName() });
        let mut items = Vec::with_capacity(description.outputs.len());
        for (name, spec) in &description.outputs {
            let FeatureKind::MultiArray(info) = &spec.kind else {
                return None;
            };
            let byte_len = info
                .shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .and_then(|c| c.checked_mul(info.dtype.byte_size()))?;
            let ns_name = NSString::from_str(name);
            let out_desc = out_descs
                .as_ref()
                .and_then(|descs| descs.objectForKey(&ns_name));
            items.push(StaticOutputMeta {
                name: name.clone(),
                ns_name,
                shape: info.shape.clone(),
                dtype: info.dtype,
                byte_len,
                description: out_desc,
            });
        }
        Some(items)
    });
    match outputs {
        Some(outputs) => OutputMeta {
            all_static_backable: true,
            outputs,
        },
        None => OutputMeta {
            all_static_backable: false,
            outputs: Vec::new(),
        },
    }
}

pub(crate) fn to_ml_compute_units(platform: ComputePlatform) -> MLComputeUnits {
    match platform {
        ComputePlatform::Cpu => MLComputeUnits::CPUOnly,
        ComputePlatform::CpuAndANE => MLComputeUnits::CPUAndNeuralEngine,
        ComputePlatform::CpuAndGpu => MLComputeUnits::CPUAndGPU,
        ComputePlatform::All => MLComputeUnits::All,
    }
}

/// Immutable native asset and its backing `NSData` buffers, kept alive for the
/// lifetime of loaded models and until any timed-out completion handlers return.
pub(crate) struct AssetBundle {
    asset: Retained<MLModelAsset>,
    _buffers: Vec<Retained<NSData>>,
}

// SAFETY: `NSData` buffers are immutable after creation and `MLModelAsset` is
// only passed to documented async Core ML APIs or kept alive until completion
// handlers return. Objective-C retain/release is thread-safe.
unsafe impl Send for AssetBundle {}
unsafe impl Sync for AssetBundle {}

impl AssetBundle {
    pub(crate) fn asset(&self) -> &MLModelAsset {
        &self.asset
    }
}

pub(crate) fn build_model_configuration(
    opts: &ModelOptions,
    platform: ComputePlatform,
) -> Result<Retained<MLModelConfiguration>, CoreMLError> {
    if platform == ComputePlatform::CpuAndANE && !macos_13() {
        return Err(CoreMLError::UnsupportedOs {
            api: "ComputePlatform::CpuAndANE",
            required: "13.0",
        });
    }
    let config = unsafe { MLModelConfiguration::new() };
    unsafe { config.setComputeUnits(to_ml_compute_units(platform)) };
    unsafe {
        config.setAllowLowPrecisionAccumulationOnGPU(opts.allow_low_precision_accumulation_on_gpu)
    };
    if let Some(name) = &opts.model_display_name {
        if !macos_13() {
            return Err(CoreMLError::UnsupportedOs {
                api: "ModelOptions::model_display_name",
                required: "13.0",
            });
        }
        unsafe { config.setModelDisplayName(Some(&NSString::from_str(name))) };
    }
    if let Some(function_name) = &opts.function_name {
        if !macos_15() || !config.respondsToSelector(sel!(setFunctionName:)) {
            return Err(CoreMLError::UnsupportedOs {
                api: "ModelOptions::function_name",
                required: "15.0",
            });
        }
        unsafe { config.setFunctionName(Some(&NSString::from_str(function_name))) };
    }
    if opts.reshape_frequency.is_some() || opts.specialization_strategy.is_some() {
        if !macos_14_4() {
            return Err(CoreMLError::UnsupportedOs {
                api: "MLOptimizationHints",
                required: "14.4",
            });
        }
        let hints = unsafe { MLOptimizationHints::new() };
        if let Some(freq) = opts.reshape_frequency {
            let ns_freq = match freq {
                ReshapeFrequency::Frequent => MLReshapeFrequencyHint::Frequent,
                ReshapeFrequency::Infrequent => MLReshapeFrequencyHint::Infrequent,
            };
            unsafe { hints.setReshapeFrequency(ns_freq) };
        }
        if let Some(strategy) = opts.specialization_strategy {
            if !macos_15() {
                return Err(CoreMLError::UnsupportedOs {
                    api: "ModelOptions::specialization_strategy",
                    required: "15.0",
                });
            }
            let ns_strategy = match strategy {
                SpecializationStrategy::Default => MLSpecializationStrategy::Default,
                SpecializationStrategy::FastPrediction => MLSpecializationStrategy::FastPrediction,
            };
            unsafe { hints.setSpecializationStrategy(ns_strategy) };
        }
        unsafe { config.setOptimizationHints(&hints) };
    }
    #[cfg(feature = "metal")]
    if let Some(device) = &opts.preferred_metal_device {
        unsafe { config.setPreferredMetalDevice(Some(device)) };
    }
    #[cfg(all(feature = "metal", not(target_os = "watchos")))]
    if opts.preferred_metal_device.is_none() {
        if let Some(target_name) = &opts.preferred_metal_device_name {
            use objc2_metal::MTLDevice;
            let all = objc2_metal::MTLCopyAllDevices();
            for index in 0..all.len() {
                let dev = all.objectAtIndex(index);
                if dev.name().to_string() == *target_name {
                    unsafe { config.setPreferredMetalDevice(Some(&dev)) };
                    break;
                }
            }
        }
    }
    #[cfg(not(feature = "metal"))]
    if opts.preferred_metal_device_name.is_some() {
        #[cfg(feature = "tracing")]
        tracing::warn!(
            device_name = ?opts.preferred_metal_device_name,
            "preferred_metal_device_name requires the `metal` Cargo feature and is ignored"
        );
    }
    Ok(config)
}

pub(crate) fn load_model_from_url(
    url: &NSURL,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
    source_info: LoadSource,
) -> Result<Retained<MLModel>, CoreMLError> {
    struct SendModel(Retained<MLModel>);
    unsafe impl Send for SendModel {}

    let state: AsyncSlot<SendModel> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    let handler = RcBlock::new(move |model: *mut MLModel, error: *mut NSError| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_pool(|| {
                if let Some(error) = unsafe { error.as_ref() } {
                    Err(Box::new(error_from_nserror(error)))
                } else if let Some(model) = unsafe { Retained::retain(model) } {
                    Ok(SendModel(model))
                } else {
                    Err(Box::new(NativeCoreMLError::bridge(
                        "Core ML returned neither a model nor an error",
                    )))
                }
            })
        }))
        .unwrap_or_else(|_| {
            Err(Box::new(NativeCoreMLError::bridge(
                "panic while receiving loaded Core ML model",
            )))
        });
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });
    unsafe { MLModel::loadContentsOfURL_configuration_completionHandler(url, config, &handler) };
    let SendModel(model) =
        wait_for_slot(&state, timeout, "Core ML model load").map_err(|error| {
            CoreMLError::Load(Box::new(LoadFailure {
                error: *error,
                source_info,
            }))
        })?;
    Ok(model)
}

pub(crate) fn load_model_from_asset(
    bundle: &Arc<AssetBundle>,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
    source_info: LoadSource,
) -> Result<Retained<MLModel>, CoreMLError> {
    struct SendModel(Retained<MLModel>);
    unsafe impl Send for SendModel {}

    let state: AsyncSlot<SendModel> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    // Keep the asset and its backing `NSData` alive even if `wait_for_slot`
    // times out before Core ML finishes invoking the completion handler.
    let cb_bundle = Arc::clone(bundle);
    let handler = RcBlock::new(move |model: *mut MLModel, error: *mut NSError| {
        let _keep_alive = &cb_bundle;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_pool(|| {
                if let Some(error) = unsafe { error.as_ref() } {
                    Err(Box::new(error_from_nserror(error)))
                } else if let Some(model) = unsafe { Retained::retain(model) } {
                    Ok(SendModel(model))
                } else {
                    Err(Box::new(NativeCoreMLError::bridge(
                        "Core ML returned neither a model nor an error",
                    )))
                }
            })
        }))
        .unwrap_or_else(|_| {
            Err(Box::new(NativeCoreMLError::bridge(
                "panic while receiving in-memory Core ML model",
            )))
        });
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });
    unsafe {
        MLModel::loadModelAsset_configuration_completionHandler(&bundle.asset, config, &handler)
    };
    let SendModel(model) =
        wait_for_slot(&state, timeout, "Core ML model load").map_err(|error| {
            CoreMLError::Load(Box::new(LoadFailure {
                error: *error,
                source_info,
            }))
        })?;
    Ok(model)
}

pub(crate) fn asset_from_spec_bytes(spec: Vec<u8>) -> Result<Arc<AssetBundle>, CoreMLError> {
    if !macos_13() {
        return Err(CoreMLError::UnsupportedOs {
            api: "in-memory model specification loading",
            required: "13.0",
        });
    }
    let spec_len = spec.len();
    let data = NSData::from_vec(spec);
    let asset = unsafe { MLModelAsset::modelAssetWithSpecificationData_error(&data) }.map_err(
        |err| {
            CoreMLError::Load(Box::new(LoadFailure {
                error: error_from_nserror(&err),
                source_info: LoadSource::Buffer { len: spec_len },
            }))
        },
    )?;
    Ok(Arc::new(AssetBundle {
        asset,
        _buffers: vec![data],
    }))
}

pub(crate) fn asset_from_package(
    spec: Vec<u8>,
    blobs: Vec<(String, Vec<u8>)>,
) -> Result<Arc<AssetBundle>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "in-memory .mlpackage loading",
            required: "15.0",
        });
    }
    let spec_len = spec.len();
    let blob_count = blobs.len();
    let specification = NSData::from_vec(spec);
    if blobs.is_empty() {
        let asset = unsafe { MLModelAsset::modelAssetWithSpecificationData_error(&specification) }
            .map_err(|err| {
                CoreMLError::Load(Box::new(LoadFailure {
                    error: error_from_nserror(&err),
                    source_info: LoadSource::Package {
                        spec_len,
                        blob_count,
                    },
                }))
            })?;
        return Ok(Arc::new(AssetBundle {
            asset,
            _buffers: vec![specification],
        }));
    }
    let mut keys: Vec<Retained<NSURL>> = Vec::with_capacity(blobs.len());
    for (path, _) in &blobs {
        let normalized = normalize_blob_key(path);
        if normalized.is_empty() || normalized.as_bytes().contains(&0) {
            return Err(CoreMLError::InvalidInput(
                "blob paths must be nonempty and contain no NUL".into(),
            ));
        }
        let key_url = path_to_file_url(Path::new(normalized), false).map_err(CoreMLError::Native)?;
        keys.push(key_url);
    }
    let values: Vec<Retained<NSData>> = blobs
        .into_iter()
        .map(|(_, data)| NSData::from_vec(data))
        .collect();
    let key_refs: Vec<&NSURL> = keys.iter().map(|key| &**key).collect();
    let value_refs: Vec<&NSData> = values.iter().map(|value| &**value).collect();
    let mapping: Retained<NSDictionary<NSURL, NSData>> =
        NSDictionary::from_slices(&key_refs, &value_refs);
    if mapping.len() != key_refs.len() {
        return Err(CoreMLError::InvalidInput(
            "duplicate blob URLs in package mapping".into(),
        ));
    }
    let asset = unsafe {
        MLModelAsset::modelAssetWithSpecificationData_blobMapping_error(&specification, &mapping)
    }
    .map_err(|err| {
        CoreMLError::Load(Box::new(LoadFailure {
            error: error_from_nserror(&err),
            source_info: LoadSource::Package {
                spec_len,
                blob_count,
            },
        }))
    })?;
    let mut keep_alive = values;
    keep_alive.push(specification);
    Ok(Arc::new(AssetBundle {
        asset,
        _buffers: keep_alive,
    }))
}

pub(crate) fn normalize_blob_key(path: &str) -> &str {
    let path = path.strip_prefix("@model_path/").unwrap_or(path);
    path.strip_prefix("Data/com.apple.CoreML/").unwrap_or(path)
}

pub(crate) type PackageParts = (Vec<u8>, Vec<(String, Vec<u8>)>);

pub(crate) fn read_package_dir(package: &Path) -> Result<PackageParts, CoreMLError> {
    let root = package.join("Data/com.apple.CoreML");
    let spec = std::fs::read(root.join("model.mlmodel"))?;
    let mut blobs = Vec::new();
    for reference in model_path_references(&spec) {
        if !is_safe_relative_reference(&reference) {
            return Err(CoreMLError::InvalidPath(format!(
                "unsafe @model_path reference: {reference}"
            )));
        }
        let data = std::fs::read(root.join(&reference))?;
        blobs.push((reference, data));
    }
    Ok((spec, blobs))
}

pub(crate) fn is_safe_relative_reference(reference: &str) -> bool {
    if reference.is_empty() {
        return false;
    }
    let path = Path::new(reference);
    if path.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

pub(crate) fn model_path_references(spec: &[u8]) -> Vec<String> {
    const PREFIX: &[u8] = b"@model_path/";
    let mut references = Vec::new();
    let mut search_from = 0;
    while let Some(offset) = spec[search_from..]
        .windows(PREFIX.len())
        .position(|window| window == PREFIX)
    {
        let start = search_from + offset + PREFIX.len();
        let mut end = start;
        while end < spec.len() && is_reference_byte(spec[end]) {
            end += 1;
        }
        if end > start {
            references.push(String::from_utf8_lossy(&spec[start..end]).into_owned());
        }
        search_from = end.max(start + 1);
    }
    references.sort();
    references.dedup();
    references
}

fn is_reference_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'.' | b'_' | b'-' | b'+' | b'@')
}

pub(crate) fn inspect_asset_functions(
    compiled_path: &Path,
    timeout: Option<Duration>,
) -> Result<Vec<String>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "MLModelAsset::functionNames",
            required: "15.0",
        });
    }
    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let asset = unsafe { MLModelAsset::modelAssetWithURL_error(&url) }
            .map_err(|err| CoreMLError::Native(Box::new(error_from_nserror(&err))))?;
        let state: AsyncSlot<Vec<String>> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(
            move |names: *mut NSArray<NSString>, error: *mut NSError| {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    with_pool(|| {
                        if let Some(error) = unsafe { error.as_ref() } {
                            Err(Box::new(error_from_nserror(error)))
                        } else if let Some(names) = unsafe { Retained::retain(names) } {
                            Ok((0..names.len())
                                .map(|i| names.objectAtIndex(i).to_string())
                                .collect())
                        } else {
                            Ok(Vec::new())
                        }
                    })
                }))
                .unwrap_or_else(|_| {
                    Err(Box::new(NativeCoreMLError::bridge(
                        "panic while reading MLModelAsset functionNames",
                    )))
                });
                let (lock, cvar) = &*cb_state;
                if let Ok(mut guard) = lock.lock() {
                    *guard = Some(result);
                    cvar.notify_one();
                }
            },
        );
        unsafe { asset.functionNamesWithCompletionHandler(&handler) };
        wait_for_slot(&state, timeout, "MLModelAsset functionNames").map_err(CoreMLError::Native)
    })
}

/// Parses model metadata without opening a second `MLModelAsset`.
/// Call [`crate::model::CoreMLModel::function_names`] to inspect multi-function
/// names lazily.
pub(crate) fn describe_model(model: &MLModel) -> ModelDescription {
    with_pool(|| {
        // `-[MLModel modelDescription]` can return nil on `MLIdentity` models
        // despite its nonnull annotation in CoreML headers.
        let desc: Option<Retained<objc2_core_ml::MLModelDescription>> =
            unsafe { objc2::msg_send![model, modelDescription] };
        match desc {
            Some(desc) => parse_model_description(&desc, Vec::new()),
            None => ModelDescription::default(),
        }
    })
}

pub(crate) fn validate_compiled_dir(path: &Path) -> Result<(), CoreMLError> {
    if path.extension().and_then(|ext| ext.to_str()) != Some("mlmodelc") {
        return Err(CoreMLError::InvalidPath(format!(
            "expected a .mlmodelc directory, got {}",
            path.display()
        )));
    }
    let meta = std::fs::metadata(path).map_err(|err| {
        CoreMLError::InvalidPath(format!("cannot access {}: {err}", path.display()))
    })?;
    if !meta.is_dir() {
        return Err(CoreMLError::InvalidPath(format!(
            "expected a directory at {}",
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn compiled_url(url_str: &str) -> Result<Retained<NSURL>, CoreMLError> {
    parse_file_url(url_str).map_err(CoreMLError::Native)
}

pub(crate) fn predict_sync(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    inputs: &FeatureMap,
    buffers: Option<&mut OutputBuffers>,
    state: Option<&MLState>,
    opts: &PredictOptions,
) -> Result<FeatureMap, CoreMLError> {
    match predict_sync_inner(model, model_id, output_meta, inputs, buffers, state, opts, false)? {
        BackedPredictOutput::Owned(map) => Ok(map),
        BackedPredictOutput::InBuffers => unreachable!("zero_copy_output=false always returns Owned"),
    }
}

pub(crate) fn predict_into_buffers_sync(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    inputs: &FeatureMap,
    buffers: &mut OutputBuffers,
    opts: &PredictOptions,
) -> Result<BackedPredictOutput, CoreMLError> {
    predict_sync_inner(
        model,
        model_id,
        output_meta,
        inputs,
        Some(buffers),
        None,
        opts,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn predict_sync_inner(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    inputs: &FeatureMap,
    mut buffers: Option<&mut OutputBuffers>,
    state: Option<&MLState>,
    opts: &PredictOptions,
    zero_copy_output: bool,
) -> Result<BackedPredictOutput, CoreMLError> {
    with_pool(|| {
        // SAFETY: `provider` and all borrowed `MLMultiArray`s live strictly inside
        // this synchronous `with_pool` block and are drained before `inputs` is
        // released by the caller.
        let provider = unsafe { build_feature_provider_borrowed(inputs)? };
        let provider_ref = ProtocolObject::from_ref(&*provider);

        let mut backed_slots: Vec<(&StaticOutputMeta, BackedEntry)> = Vec::new();
        if opts.use_output_backings && output_meta.all_static_backable {
            if let Some(pool_buffers) = buffers.as_deref_mut() {
                backed_slots.reserve(output_meta.outputs.len());
                let mut all_ok = true;
                for spec in &output_meta.outputs {
                    let Some(mut entry) = pool_buffers.entry_remove(&spec.name) else {
                        all_ok = false;
                        break;
                    };
                    if entry.buffer.dtype() != spec.dtype
                        || entry.buffer.byte_len() < spec.byte_len
                    {
                        pool_buffers.entry_insert(spec.name.clone(), entry);
                        all_ok = false;
                        break;
                    }
                    let needs_wrap = !matches!(
                        &entry.cached,
                        Some(cached) if cached.dtype == spec.dtype && cached.shape == spec.shape
                    );
                    if needs_wrap {
                        drop(entry.cached.take());
                        let ns_arr = match unsafe {
                            multi_array_borrowed(
                                entry.buffer.non_null_void(),
                                &spec.shape,
                                spec.dtype,
                            )
                        } {
                            Ok(arr) => arr,
                            Err(_) => {
                                pool_buffers.entry_insert(spec.name.clone(), entry);
                                all_ok = false;
                                break;
                            }
                        };
                        entry.cached = Some(CachedArray {
                            array: ns_arr,
                            shape: spec.shape.clone(),
                            dtype: spec.dtype,
                            verified_model_id: None,
                        });
                    }
                    let cached = entry.cached.as_mut().expect("cached array initialized");
                    if cached.verified_model_id != Some(model_id) {
                        let allowed = match &spec.description {
                            Some(desc) => {
                                let fv = unsafe {
                                    MLFeatureValue::featureValueWithMultiArray(&cached.array)
                                };
                                unsafe { desc.isAllowedValue(&fv) }
                            }
                            None => true,
                        };
                        if !allowed {
                            pool_buffers.entry_insert(spec.name.clone(), entry);
                            all_ok = false;
                            break;
                        }
                        cached.verified_model_id = Some(model_id);
                    }
                    backed_slots.push((spec, entry));
                }
                if !all_ok {
                    for (spec, entry) in backed_slots.drain(..) {
                        pool_buffers.entry_insert(spec.name.clone(), entry);
                    }
                }
            }
        }

        let options = unsafe { MLPredictionOptions::new() };
        if !backed_slots.is_empty() {
            let key_refs: Vec<&NSString> =
                backed_slots.iter().map(|(spec, _)| &*spec.ns_name).collect();
            let val_refs: Vec<&MLMultiArray> = backed_slots
                .iter()
                .map(|(_, entry)| &*entry.cached.as_ref().expect("cached array present").array)
                .collect();
            let dict: Retained<NSDictionary<NSString, MLMultiArray>> =
                NSDictionary::from_slices(&key_refs, &val_refs);
            let any_dict: Retained<NSDictionary<NSString, AnyObject>> =
                unsafe { Retained::cast_unchecked(dict) };
            unsafe { options.setOutputBackings(&any_dict) };
        }

        let call_res = run_prediction(model, provider_ref, state, &options);
        match call_res {
            Ok(output_provider) => {
                if backed_slots.is_empty() {
                    let map = extract_feature_map(&output_provider)
                        .map_err(CoreMLError::InvalidOutput)?;
                    return Ok(BackedPredictOutput::Owned(map));
                }

                // Verify every output against our backing pointer first when
                // zero-copy mode is requested so we skip `.to_vec()` completely
                // when all outputs land directly in `buffers`.
                let mut verified_flags: Vec<bool> = Vec::with_capacity(backed_slots.len());
                let mut returned_arrays: Vec<Option<Retained<MLMultiArray>>> =
                    Vec::with_capacity(backed_slots.len());
                let mut extract_err: Option<CoreMLError> = None;
                let mut all_verified = true;

                for (spec, entry) in &backed_slots {
                    let returned = unsafe { output_provider.featureValueForName(&spec.ns_name) }
                        .and_then(|fv| unsafe { fv.multiArrayValue() });
                    match returned {
                        Some(arr) => {
                            let is_same = verify_backing(
                                &arr,
                                entry.buffer.as_ptr().cast(),
                                &spec.shape,
                                spec.dtype,
                            );
                            if !is_same {
                                all_verified = false;
                            }
                            verified_flags.push(is_same);
                            returned_arrays.push(Some(arr));
                        }
                        None => {
                            all_verified = false;
                            verified_flags.push(false);
                            returned_arrays.push(None);
                            if extract_err.is_none() {
                                extract_err = Some(CoreMLError::InvalidOutput(format!(
                                    "prediction missing output '{}'",
                                    spec.name
                                )));
                            }
                        }
                    }
                }

                if zero_copy_output && extract_err.is_none() && all_verified {
                    for (spec, entry) in backed_slots {
                        if let Some(pool_buffers) = buffers.as_deref_mut() {
                            pool_buffers.entry_insert(spec.name.clone(), entry);
                        }
                    }
                    return Ok(BackedPredictOutput::InBuffers);
                }

                let mut result = FeatureMap::new();
                for ((spec, entry), (is_same, returned_opt)) in backed_slots
                    .into_iter()
                    .zip(verified_flags.into_iter().zip(returned_arrays))
                {
                    if extract_err.is_none() {
                        if let Some(returned) = returned_opt {
                            let arr_res = if is_same {
                                ml_array_from_dense_buffer(&entry.buffer, &spec.shape)
                            } else {
                                copy_ml_array(&returned)
                            };
                            match arr_res {
                                Ok(arr) => {
                                    result.insert(spec.name.clone(), FeatureValue::MultiArray(arr));
                                }
                                Err(msg) => {
                                    extract_err = Some(CoreMLError::InvalidOutput(msg));
                                }
                            }
                        }
                    }
                    if let Some(pool_buffers) = buffers.as_deref_mut() {
                        pool_buffers.entry_insert(spec.name.clone(), entry);
                    }
                }
                if let Some(err) = extract_err {
                    return Err(err);
                }
                Ok(BackedPredictOutput::Owned(result))
            }
            Err(orig_err) => {
                let native = error_from_nserror(&orig_err);
                let had_backings = !backed_slots.is_empty();
                for (spec, entry) in backed_slots.drain(..) {
                    if let Some(pool_buffers) = buffers.as_deref_mut() {
                        pool_buffers.entry_insert(spec.name.clone(), entry);
                    }
                }
                if had_backings && native.is_backing_retryable() {
                    let fallback_opts = unsafe { MLPredictionOptions::new() };
                    match run_prediction(model, provider_ref, state, &fallback_opts) {
                        Ok(output_provider) => {
                            #[cfg(feature = "tracing")]
                            tracing::warn!(
                                error = %native,
                                "Core ML rejected output backings; fell back to copy-out prediction"
                            );
                            let map = extract_feature_map(&output_provider)
                                .map_err(CoreMLError::InvalidOutput)?;
                            return Ok(BackedPredictOutput::Owned(map));
                        }
                        Err(_) => return Err(CoreMLError::Native(Box::new(native))),
                    }
                }
                Err(CoreMLError::Native(Box::new(native)))
            }
        }
    })
}

type PredictWaitSlot<T> = Arc<(Mutex<Option<Result<T, CoreMLError>>>, Condvar)>;

fn ml_array_from_dense_buffer(
    buffer: &PageAlignedBuffer,
    shape: &[usize],
) -> Result<MLArray, String> {
    let bytes = buffer.as_bytes();
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| format!("backed output shape {shape:?} overflows usize"))?;
    let expected_bytes = count
        .checked_mul(buffer.dtype().byte_size())
        .ok_or_else(|| "backed output byte size overflows usize".to_string())?;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "backed output buffer too small: need {expected_bytes} bytes, got {}",
            bytes.len()
        ));
    }
    let slice = &bytes[..expected_bytes];
    match buffer.dtype() {
        MLDataType::F64 => {
            let data = read_dense_vec::<f64>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float64Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::F32 => {
            let data = read_dense_vec::<f32>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float32Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::F16 => {
            let data = read_dense_vec::<half::f16>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float16Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::I32 => {
            let data = read_dense_vec::<i32>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Int32Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::I8 => {
            let data = read_dense_vec::<i8>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Int8Array)
                .map_err(|e| e.to_string())
        }
    }
}

fn read_dense_vec<T: Copy>(bytes: &[u8], count: usize) -> Vec<T> {
    let ptr = bytes.as_ptr().cast::<T>();
    if (ptr as usize) % std::mem::align_of::<T>() == 0 {
        unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
    } else {
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            out.push(unsafe { std::ptr::read_unaligned(ptr.add(index)) });
        }
        out
    }
}

fn run_prediction(
    model: &MLModel,
    provider: &ProtocolObject<dyn MLFeatureProvider>,
    state: Option<&MLState>,
    options: &MLPredictionOptions,
) -> Result<Retained<ProtocolObject<dyn MLFeatureProvider>>, Retained<NSError>> {
    if let Some(state) = state {
        unsafe {
            model.predictionFromFeatures_usingState_options_error(provider, state, options)
        }
    } else {
        unsafe { model.predictionFromFeatures_options_error(provider, options) }
    }
}

/// Asynchronous prediction with timeout (macOS 14+).
///
/// The input provider is kept alive inside the completion block `Arc` so timing
/// out cannot cause a use-after-free. Note that Core ML cannot forcibly abort
/// an already-executing prediction.
pub(crate) fn predict_with_timeout(
    model: &MLModel,
    inputs: &FeatureMap,
    timeout: Duration,
) -> Result<FeatureMap, CoreMLError> {
    if !macos_14() {
        return Err(CoreMLError::UnsupportedOs {
            api: "predictionFromFeatures:options:completionHandler:",
            required: "14.0",
        });
    }
    let provider = with_pool(|| build_feature_provider(inputs))?;
    predict_provider_with_timeout(model, provider, timeout)
}

pub(crate) fn predict_with_timeout_owned(
    model: &MLModel,
    inputs: FeatureMap,
    timeout: Duration,
) -> Result<FeatureMap, CoreMLError> {
    if !macos_14() {
        return Err(CoreMLError::UnsupportedOs {
            api: "predictionFromFeatures:options:completionHandler:",
            required: "14.0",
        });
    }
    let provider = with_pool(|| build_feature_provider_owned(inputs))?;
    predict_provider_with_timeout(model, provider, timeout)
}

fn predict_provider_with_timeout(
    model: &MLModel,
    provider: Retained<objc2_core_ml::MLDictionaryFeatureProvider>,
    timeout: Duration,
) -> Result<FeatureMap, CoreMLError> {
    struct SendMap(FeatureMap);
    unsafe impl Send for SendMap {}

    struct SendProvider(Retained<objc2_core_ml::MLDictionaryFeatureProvider>);
    unsafe impl Send for SendProvider {}
    unsafe impl Sync for SendProvider {}

    with_pool(|| {
        let provider = Arc::new(SendProvider(provider));
        let options = unsafe { MLPredictionOptions::new() };
        let slot: PredictWaitSlot<SendMap> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_slot = Arc::clone(&slot);
        let cb_provider = Arc::clone(&provider);

        let handler = RcBlock::new(
            move |output: *mut ProtocolObject<dyn MLFeatureProvider>, error: *mut NSError| {
                // Keep input provider alive until Core ML invokes this callback.
                let _keep_input_alive = &cb_provider;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    with_pool(|| {
                        if let Some(error) = unsafe { error.as_ref() } {
                            Err(CoreMLError::Native(Box::new(error_from_nserror(error))))
                        } else if let Some(output) = unsafe { Retained::retain(output) } {
                            extract_feature_map(&output)
                                .map(SendMap)
                                .map_err(CoreMLError::InvalidOutput)
                        } else {
                            Err(CoreMLError::Native(Box::new(NativeCoreMLError::bridge(
                                "Core ML returned neither an output nor an error",
                            ))))
                        }
                    })
                }))
                .unwrap_or_else(|_| {
                    Err(CoreMLError::Native(Box::new(NativeCoreMLError::bridge(
                        "panic while receiving async prediction output",
                    ))))
                });
                let (lock, cvar) = &*cb_slot;
                if let Ok(mut guard) = lock.lock() {
                    *guard = Some(res);
                    cvar.notify_one();
                }
            },
        );
        unsafe {
            model.predictionFromFeatures_options_completionHandler(
                ProtocolObject::from_ref(&*provider.0),
                &options,
                &handler,
            )
        };

        match wait_slot_generic(&slot, Some(timeout)) {
            WaitOutcome::Ready(res) => res.map(|s| s.0),
            WaitOutcome::TimedOut => Err(CoreMLError::Timeout(timeout)),
            WaitOutcome::Poisoned => {
                Err(CoreMLError::InvalidInput("predict timeout lock poisoned".into()))
            }
        }
    })
}

pub(crate) fn predict_batch_native(
    model: &MLModel,
    source: Box<dyn crate::batch::BatchDataSource>,
) -> Result<Vec<FeatureMap>, CoreMLError> {
    with_pool(|| {
        let count = source.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let batch_provider = RustBatchProvider::new(source);
        execute_batch_provider(model, &batch_provider)
    })
}

pub(crate) fn predict_batch_borrowed(
    model: &MLModel,
    items: &[FeatureMap],
) -> Result<Vec<FeatureMap>, CoreMLError> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    // `_slice_guard` is declared before `with_pool` so every autoreleased
    // `MLDictionaryFeatureProvider` holding borrowed `MLMultiArray` pointers
    // drains before the write lock clears the slice slot.
    let (batch_provider, _slice_guard) = unsafe { RustBatchProvider::new_borrowed(items) };
    let res = with_pool(|| execute_batch_provider(model, &batch_provider));
    drop(batch_provider);
    res
}

fn execute_batch_provider(
    model: &MLModel,
    batch_provider: &RustBatchProvider,
) -> Result<Vec<FeatureMap>, CoreMLError> {
    // Never attach `outputBackings` to `predictionsFromBatch:` per MLPredictionOptions.h.
    let options = unsafe { MLPredictionOptions::new() };
    let result = unsafe {
        model.predictionsFromBatch_options_error(
            ProtocolObject::from_ref(batch_provider),
            &options,
        )
    };
    if let Some(source_err) = batch_provider.take_error() {
        return Err(source_err);
    }
    let output_batch =
        result.map_err(|err| CoreMLError::Native(Box::new(error_from_nserror(&err))))?;
    let out_count = unsafe { output_batch.count() };
    if out_count < 0 {
        return Err(CoreMLError::InvalidOutput(format!(
            "Core ML returned negative batch output count: {out_count}"
        )));
    }
    let mut results = Vec::with_capacity(out_count as usize);
    for index in 0..out_count {
        let item = unsafe { output_batch.featuresAtIndex(index) };
        results.push(extract_feature_map(&item).map_err(CoreMLError::InvalidOutput)?);
    }
    Ok(results)
}

pub(crate) fn state_schema(
    model: &MLModel,
) -> Result<std::collections::BTreeMap<String, (Vec<usize>, isize)>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "MLModel::stateDescriptionsByName",
            required: "15.0",
        });
    }
    with_pool(|| {
        let desc: Option<Retained<objc2_core_ml::MLModelDescription>> =
            unsafe { objc2::msg_send![model, modelDescription] };
        let Some(desc) = desc else {
            return Ok(std::collections::BTreeMap::new());
        };
        let state_descs: Option<Retained<NSDictionary<NSString, MLFeatureDescription>>> =
            unsafe { objc2::msg_send![&desc, stateDescriptionsByName] };
        let Some(state_descs) = state_descs else {
            return Ok(std::collections::BTreeMap::new());
        };
        let (names, values) = state_descs.to_vecs();
        names
            .iter()
            .zip(values.iter())
            .map(|(name, value)| {
                let constraint = unsafe { value.stateConstraint() }.ok_or_else(|| {
                    CoreMLError::InvalidOutput(format!(
                        "missing state constraint for state feature '{name}'"
                    ))
                })?;
                let shape = unsafe { constraint.bufferShape() }
                    .iter()
                    .map(|n| n.unsignedIntegerValue())
                    .collect();
                let dtype = unsafe { constraint.dataType() }.0;
                Ok((name.to_string(), (shape, dtype)))
            })
            .collect()
    })
}

pub(crate) fn new_state(model: &MLModel) -> Result<Retained<MLState>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "MLModel::newState",
            required: "15.0",
        });
    }
    with_pool(|| {
        // Core ML can throw an Objective-C exception for legacy models without
        // state; check `stateDescriptionsByName` first.
        let desc: Option<Retained<objc2_core_ml::MLModelDescription>> =
            unsafe { objc2::msg_send![model, modelDescription] };
        let has_state = desc
            .and_then(|d| {
                let map: Option<Retained<NSDictionary<NSString, MLFeatureDescription>>> =
                    unsafe { objc2::msg_send![&d, stateDescriptionsByName] };
                map
            })
            .is_some_and(|map| !map.is_empty());
        if !has_state {
            return Err(CoreMLError::UnsupportedFeature(
                "model does not declare state features".into(),
            ));
        }
        Ok(unsafe { model.newState() })
    })
}
