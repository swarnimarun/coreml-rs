use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2_core_ml::{MLModel, MLState};

use crate::batch::{run_batch_partial, run_batch_with_policy, BatchDataSource};
use crate::error::{CoreMLError, LoadSource, MLModelErrorCode};
use crate::metrics::{MetricsHandle, ModelMetrics};
use crate::options::{ComputePlatform, FallbackPolicy, ModelOptions, PredictOptions};
use crate::pool::OutputBuffers;
use crate::sys::availability::with_pool;
use crate::sys::compile::{compile_and_persist, compile_model};
use crate::sys::compute::{
    all_compute_devices as sys_all_compute_devices,
    available_compute_devices as sys_available_compute_devices, load_compute_plan,
    load_compute_plan_detailed, load_model_structure, ComputeDeviceInfo, ComputePlan,
    ComputePlanSummary, ModelStructureSummary,
};
use crate::sys::model::{
    asset_from_package, asset_from_spec_bytes, build_model_configuration, build_output_meta,
    compiled_url, describe_model, inspect_asset_functions, load_model_from_asset,
    load_model_from_url, new_state as sys_new_state, next_model_id, predict_batch_native,
    predict_into_buffers_sync, predict_sync, predict_with_timeout as sys_predict_with_timeout,
    predict_with_timeout_owned as sys_predict_with_timeout_owned, read_package_dir, state_schema,
    validate_compiled_dir, AssetBundle, OutputMeta,
};
use crate::sys::url::path_to_file_url;
use crate::types::{FeatureMap, ModelDescription};

/// Result of [`CoreMLModel::predict_into_buffers`].
#[derive(Debug)]
pub enum BackedPredictOutput {
    /// Core ML wrote every output directly into the caller's [`OutputBuffers`]
    /// with zero copy-out.
    InBuffers,
    /// Core ML rejected `outputBackings` or allocated its own output buffer(s);
    /// the owned results are returned here so no data is lost.
    Owned(FeatureMap),
}

/// Mutable inference state for stateful Core ML models (macOS 15+).
///
/// `ModelState` is `Send` but intentionally `!Sync`: Apple's `MLState.h` forbids
/// concurrent prediction calls sharing the same `MLState` instance.
pub struct ModelState {
    inner: Retained<MLState>,
    state_family: Arc<()>,
    live_states: Arc<AtomicUsize>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: ownership may move between threads, while `!Sync` prevents concurrent
// shared access.
unsafe impl Send for ModelState {}

impl Drop for ModelState {
    fn drop(&mut self) {
        self.live_states.fetch_sub(1, Ordering::AcqRel);
    }
}

impl fmt::Debug for ModelState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelState").finish()
    }
}

struct OwnedCompiledDir(PathBuf);

impl Drop for OwnedCompiledDir {
    fn drop(&mut self) {
        let _ = crate::sys::compile::remove_path(&self.0);
    }
}

#[derive(Clone)]
enum ModelSource {
    CompiledPath(PathBuf),
    CompiledUrl(String),
    Asset {
        bundle: Arc<AssetBundle>,
        source_info: LoadSource,
    },
}

struct ActiveModel {
    id: u64,
    platform: ComputePlatform,
    model: Retained<MLModel>,
    output_meta: Arc<OutputMeta>,
}

struct CoreMLModelInner {
    active: RwLock<ActiveModel>,
    reload_lock: Mutex<()>,
    metrics: MetricsHandle,
    state_family: Arc<()>,
    live_states: Arc<AtomicUsize>,
    compiled_path: Option<PathBuf>,
    owned_compiled_dir: Option<Arc<OwnedCompiledDir>>,
    load_timeout: Option<Duration>,
    function_names_cache: OnceLock<Vec<String>>,
    description: ModelDescription,
    fallback_order: Vec<ComputePlatform>,
    retry_on_predict: bool,
    source: ModelSource,
    model_opts: ModelOptions,
}

// SAFETY: Apple documents `MLModel` as safe for concurrent `predictionFromFeatures:`
// calls. `active` synchronizes short swaps, `reload_lock` serializes lazy
// fallback reloads without blocking healthy readers, `source` and `model_opts`
// are immutable after initialization, `metrics` is synchronized via `Mutex`,
// `live_states` is atomic, and all metadata fields are immutable.
unsafe impl Send for CoreMLModelInner {}
unsafe impl Sync for CoreMLModelInner {}

/// Cloneable, thread-safe Core ML model handle (`Send + Sync`).
///
/// Clones share the underlying `MLModel` and [`MetricsHandle`]. Predictions
/// take `&self`, so a single `CoreMLModel` (or `Arc<CoreMLModel>`) can serve
/// multiple threads concurrently. The active `MLModel` handle is cloned out of
/// a short read lock so inference itself executes without holding any lock.
///
/// Temporary `.mlmodelc` directories created by uncached [`Self::load_path`]
/// calls are removed when the last handle (including any sibling loaded via
/// [`Self::load_function_sharing_state`]) is dropped; caller-owned `.mlmodelc`
/// and cached directories are never deleted.
#[derive(Clone)]
pub struct CoreMLModel(Arc<CoreMLModelInner>);

impl fmt::Debug for CoreMLModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreMLModel")
            .field("active_platform", &self.active_compute_units())
            .field("compiled_path", &self.0.compiled_path)
            .field(
                "inputs",
                &self.0.description.inputs.keys().collect::<Vec<_>>(),
            )
            .field(
                "outputs",
                &self.0.description.outputs.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl CoreMLModel {
    /// Loads a caller-owned `.mlmodelc` directory directly without modifying,
    /// copying, or caching it. Supports Apple-encrypted models when the host app
    /// is authorized.
    pub fn load_compiled(path: impl AsRef<Path>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let load_started = Instant::now();
        let path = path.as_ref();
        validate_compiled_dir(path)?;
        let source_info = LoadSource::CompiledPath(path.to_path_buf());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let url = path_to_file_url(path, true)?;
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model);
        Ok(Self::finish(
            model,
            Some(path.to_path_buf()),
            None,
            description,
            active_platform,
            opts,
            ModelSource::CompiledPath(path.to_path_buf()),
            load_started.elapsed(),
            None,
        ))
    }

    /// Loads a caller-owned `.mlmodelc` from an explicit `file://` URL.
    pub fn load_compiled_url(url_str: &str, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let load_started = Instant::now();
        let ns_url = compiled_url(url_str)?;
        let path_buf = crate::sys::url::url_to_pathbuf(&ns_url);
        let source_info = LoadSource::CompiledPath(path_buf.clone());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&ns_url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model);
        Ok(Self::finish(
            model,
            path_buf.is_dir().then_some(path_buf),
            None,
            description,
            active_platform,
            opts,
            ModelSource::CompiledUrl(url_str.to_string()),
            load_started.elapsed(),
            None,
        ))
    }

    /// Compiles and loads a `.mlmodel` or `.mlpackage` from disk, consulting
    /// `opts.cache` when configured.
    ///
    /// When `opts.cache` is `None`, the temporary compiled `.mlmodelc` is
    /// deleted when the last handle using it is dropped.
    pub fn load_path(path: impl AsRef<Path>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let load_started = Instant::now();
        let path = path.as_ref();
        if path.extension().and_then(|e| e.to_str()) == Some("mlmodelc") {
            return Self::load_compiled(path, opts);
        }
        let (compiled_path, owns_compiled_dir) = resolve_or_compile_path(path, opts)?;
        let owned_dir = owns_compiled_dir.then(|| Arc::new(OwnedCompiledDir(compiled_path.clone())));
        let source_info = LoadSource::ModelPath(path.to_path_buf());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let url = path_to_file_url(&compiled_path, true)?;
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model);
        Ok(Self::finish(
            model,
            Some(compiled_path.clone()),
            owned_dir,
            description,
            active_platform,
            opts,
            ModelSource::CompiledPath(compiled_path),
            load_started.elapsed(),
            None,
        ))
    }

    /// Loads a model from in-memory `.mlmodel` specification bytes (macOS 13+).
    pub fn load_bytes(bytes: Vec<u8>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let load_started = Instant::now();
        let source_info = LoadSource::Buffer { len: bytes.len() };
        let bundle = with_pool(|| asset_from_spec_bytes(bytes))?;
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_asset(&bundle, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model);
        Ok(Self::finish(
            model,
            None,
            None,
            description,
            active_platform,
            opts,
            ModelSource::Asset {
                bundle,
                source_info,
            },
            load_started.elapsed(),
            None,
        ))
    }

    /// Loads an in-memory `.mlpackage` (macOS 15+).
    pub fn load_package(
        spec: Vec<u8>,
        blobs: Vec<(String, Vec<u8>)>,
        opts: &ModelOptions,
    ) -> Result<Self, CoreMLError> {
        let load_started = Instant::now();
        let source_info = LoadSource::Package {
            spec_len: spec.len(),
            blob_count: blobs.len(),
        };
        let bundle = with_pool(|| asset_from_package(spec, blobs))?;
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_asset(&bundle, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model);
        Ok(Self::finish(
            model,
            None,
            None,
            description,
            active_platform,
            opts,
            ModelSource::Asset {
                bundle,
                source_info,
            },
            load_started.elapsed(),
            None,
        ))
    }

    /// Reads a `.mlpackage` directory into memory and loads it (macOS 15+).
    pub fn load_package_dir(
        package: impl AsRef<Path>,
        opts: &ModelOptions,
    ) -> Result<Self, CoreMLError> {
        let (spec, blobs) = read_package_dir(package.as_ref())?;
        Self::load_package(spec, blobs, opts)
    }

    /// Loads another named function from the same model asset and permits it to
    /// share this model's [`ModelState`] (macOS 15+).
    ///
    /// Core ML must report non-empty, identical state names, shapes, and data
    /// types for both functions. Each function gets independent request metrics.
    pub fn load_function_sharing_state(&self, name: &str) -> Result<Self, CoreMLError> {
        if !crate::sys::availability::macos_15() {
            return Err(CoreMLError::UnsupportedOs {
                api: "CoreMLModel::load_function_sharing_state",
                required: "15.0",
            });
        }
        let started = Instant::now();
        let (_, current_model, _, _) = self.current_active();
        let mut opts = self.0.model_opts.clone();
        opts.function_name = Some(name.to_owned());
        let active_platform = self.active_compute_units();
        let new_model = load_model_for_source(&self.0.source, &opts, active_platform)?;

        let expected = state_schema(&current_model)?;
        if expected.is_empty() || expected != state_schema(&new_model)? {
            return Err(CoreMLError::UnsupportedFeature(
                "model functions do not have matching state schemas".into(),
            ));
        }

        let description = describe_model(&new_model);
        Ok(Self::finish(
            new_model,
            self.0.compiled_path.clone(),
            self.0.owned_compiled_dir.clone(),
            description,
            active_platform,
            &opts,
            self.0.source.clone(),
            started.elapsed(),
            Some((
                Arc::clone(&self.0.state_family),
                Arc::clone(&self.0.live_states),
            )),
        ))
    }

    /// Compiles a `.mlmodel` or `.mlpackage` to an unencrypted `.mlmodelc` at
    /// `dest`.
    pub fn compile_to(package: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<(), CoreMLError> {
        compile_and_persist(package.as_ref(), dest.as_ref(), None).map_err(CoreMLError::Native)
    }

    /// Lists function names exposed by a compiled `.mlmodelc` asset (macOS 15+).
    pub fn inspect_asset(compiled_path: impl AsRef<Path>) -> Result<Vec<String>, CoreMLError> {
        inspect_asset_functions(compiled_path.as_ref(), Some(Duration::from_secs(10)))
    }

    pub fn description(&self) -> &ModelDescription {
        &self.0.description
    }

    pub fn active_compute_units(&self) -> ComputePlatform {
        self.0.active.read().unwrap_or_else(|e| e.into_inner()).platform
    }

    pub fn compiled_path(&self) -> Option<&Path> {
        self.0.compiled_path.as_deref()
    }

    /// Snapshot of request counts, elapsed time, load duration, and recent
    /// latency percentiles for this model instance.
    pub fn metrics(&self) -> ModelMetrics {
        self.0.metrics.snapshot()
    }

    /// Thread-safe handle for observing this model's metrics while predictions
    /// are in progress.
    pub fn metrics_handle(&self) -> MetricsHandle {
        self.0.metrics.clone()
    }

    pub(crate) fn is_exclusively_owned(&self) -> bool {
        Arc::strong_count(&self.0) == 1 && self.0.live_states.load(Ordering::Acquire) == 0
    }

    pub(crate) fn idle_for_eviction(&self, inserted_at: Instant) -> Option<Duration> {
        self.0.metrics.idle_for_eviction(inserted_at)
    }

    /// Returns function names exposed by this model's compiled `.mlmodelc`
    /// bundle (macOS 15+), querying `MLModelAsset` lazily on first call and
    /// caching the result in a `OnceLock` so model load never opens a second
    /// `MLModelAsset`. Honors `opts.load_timeout` (defaulting to 5s if unset).
    pub fn function_names(&self) -> &[String] {
        self.0.function_names_cache.get_or_init(|| {
            if !crate::sys::availability::macos_15() {
                return Vec::new();
            }
            let Some(path) = self.0.compiled_path.as_deref() else {
                return Vec::new();
            };
            let timeout = self.0.load_timeout.unwrap_or_else(|| Duration::from_secs(5));
            inspect_asset_functions(path, Some(timeout)).unwrap_or_default()
        })
    }

    /// Runs synchronous inference (or async bounded by `opts.timeout` when set).
    pub fn predict(
        &self,
        inputs: &FeatureMap,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        if let Some(timeout) = opts.timeout {
            return self.predict_with_timeout(inputs, timeout, opts);
        }
        let mut measurement = self.0.metrics.start(0);
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_sync(&model, model_id, &output_meta, inputs, None, None, opts) {
                Ok(out) => {
                    measurement.success();
                    return Ok(out);
                }
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Runs synchronous inference writing directly into caller-owned
    /// `OutputBuffers` when output shapes are statically fixed, returning
    /// owned `MLArray`s. Prefer [`Self::predict_into_buffers`] to avoid the
    /// final copy into `FeatureMap`.
    pub fn predict_with_buffers(
        &self,
        inputs: &FeatureMap,
        buffers: &mut OutputBuffers,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        if opts.timeout.is_some() {
            return Err(CoreMLError::UnsupportedFeature(
                "predict_with_buffers cannot combine caller-borrowed OutputBuffers with opts.timeout; use predict() or predict_with_timeout()".into(),
            ));
        }
        let mut measurement = self.0.metrics.start(0);
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_sync(
                &model,
                model_id,
                &output_meta,
                inputs,
                Some(buffers),
                None,
                opts,
            ) {
                Ok(out) => {
                    measurement.success();
                    return Ok(out);
                }
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Runs synchronous inference writing directly into caller-owned
    /// [`OutputBuffers`] with **zero** copy-out when Core ML honors
    /// `outputBackings`.
    pub fn predict_into_buffers(
        &self,
        inputs: &FeatureMap,
        buffers: &mut OutputBuffers,
        opts: &PredictOptions,
    ) -> Result<BackedPredictOutput, CoreMLError> {
        if opts.timeout.is_some() {
            return Err(CoreMLError::UnsupportedFeature(
                "predict_into_buffers cannot combine caller-borrowed OutputBuffers with opts.timeout; use predict() or predict_with_timeout()".into(),
            ));
        }
        let mut measurement = self.0.metrics.start(0);
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_into_buffers_sync(&model, model_id, &output_meta, inputs, buffers, opts) {
                Ok(out) => {
                    measurement.success();
                    return Ok(out);
                }
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Runs an async prediction bounded by `timeout` (macOS 14+).
    ///
    /// Note: Core ML cannot forcibly abort an already-running prediction; on
    /// timeout this returns `Err(CoreMLError::Timeout(_))` while keeping input
    /// buffers alive in the completion handler so no use-after-free occurs.
    pub fn predict_with_timeout(
        &self,
        inputs: &FeatureMap,
        timeout: Duration,
        _opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        let mut measurement = self.0.metrics.start(0);
        let (_, model, _, _) = self.current_active();
        let out = sys_predict_with_timeout(&model, inputs, timeout)?;
        measurement.success();
        Ok(out)
    }

    /// Consumes `inputs` and runs an async prediction bounded by `timeout`
    /// (macOS 14+), moving standard-layout tensor buffers without cloning.
    pub fn predict_with_timeout_owned(
        &self,
        inputs: FeatureMap,
        timeout: Duration,
        _opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        let mut measurement = self.0.metrics.start(0);
        let (_, model, _, _) = self.current_active();
        let out = sys_predict_with_timeout_owned(&model, inputs, timeout)?;
        measurement.success();
        Ok(out)
    }

    pub fn predict_batch(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Result<Vec<FeatureMap>, CoreMLError> {
        let mut measurement = self.0.metrics.start(items.len() as u64);
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match run_batch_with_policy(
                &model,
                model_id,
                &output_meta,
                &self.0.description,
                items,
                opts,
            ) {
                Ok(out) => {
                    measurement.success();
                    return Ok(out);
                }
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Executes a batch supplied lazily through a custom [`BatchDataSource`].
    pub fn predict_batch_source(
        &self,
        source: Box<dyn BatchDataSource>,
    ) -> Result<Vec<FeatureMap>, CoreMLError> {
        let mut measurement = self.0.metrics.start(source.len() as u64);
        let (_, model, _, _) = self.current_active();
        let out = predict_batch_native(&model, source)?;
        measurement.success();
        Ok(out)
    }

    pub fn predict_batch_partial(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Vec<Result<FeatureMap, CoreMLError>> {
        let mut measurement = self.0.metrics.start(items.len() as u64);
        let (_, model, model_id, output_meta) = self.current_active();
        let results = run_batch_partial(
            &model,
            model_id,
            &output_meta,
            &self.0.description,
            items,
            opts,
        );
        if results.iter().all(Result::is_ok) {
            measurement.success();
        }
        results
    }

    /// Allocates a new mutable state buffer for stateful models (macOS 15+).
    pub fn new_state(&self) -> Result<ModelState, CoreMLError> {
        let (_, model, _, _) = self.current_active();
        let inner = sys_new_state(&model)?;
        self.0.live_states.fetch_add(1, Ordering::AcqRel);
        Ok(ModelState {
            inner,
            state_family: Arc::clone(&self.0.state_family),
            live_states: Arc::clone(&self.0.live_states),
            _not_sync: PhantomData,
        })
    }

    /// Runs a stateful prediction, updating `state` exclusively (macOS 15+).
    ///
    /// Returns [`CoreMLError::WrongModelState`] if `state` was created by a
    /// different model or an unrelated function.
    pub fn predict_stateful(
        &self,
        inputs: &FeatureMap,
        state: &mut ModelState,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        let mut measurement = self.0.metrics.start(0);
        if !Arc::ptr_eq(&self.0.state_family, &state.state_family) {
            return Err(CoreMLError::WrongModelState);
        }
        let (_, model, model_id, output_meta) = self.current_active();
        let out = predict_sync(
            &model,
            model_id,
            &output_meta,
            inputs,
            None,
            Some(&state.inner),
            opts,
        )?;
        measurement.success();
        Ok(out)
    }

    /// Loads `MLModelStructure` for this model's compiled bundle (macOS 14.4+).
    pub fn model_structure(&self) -> Result<ModelStructureSummary, CoreMLError> {
        let path = self.0.compiled_path.as_deref().ok_or_else(|| {
            CoreMLError::UnsupportedFeature(
                "model_structure requires a compiled .mlmodelc path".into(),
            )
        })?;
        load_model_structure(path, Some(Duration::from_secs(10))).map_err(CoreMLError::Native)
    }

    /// Loads `MLComputePlan` summary for this model's compiled bundle (macOS 14.4+).
    pub fn compute_plan(&self, opts: &ModelOptions) -> Result<ComputePlanSummary, CoreMLError> {
        let path = self.0.compiled_path.as_deref().ok_or_else(|| {
            CoreMLError::UnsupportedFeature(
                "compute_plan requires a compiled .mlmodelc path".into(),
            )
        })?;
        let config = build_model_configuration(opts, self.active_compute_units())?;
        load_compute_plan(path, &config, Some(Duration::from_secs(10))).map_err(CoreMLError::Native)
    }

    /// Loads a full nested [`ComputePlan`] including supported devices, nested
    /// program blocks, pipeline submodels, and relative estimated costs
    /// (macOS 14.4+). Works for both compiled `.mlmodelc` bundles and in-memory
    /// model assets.
    pub fn compute_plan_detailed(&self, opts: &ModelOptions) -> Result<ComputePlan, CoreMLError> {
        let config = build_model_configuration(opts, self.active_compute_units())?;
        let asset = match &self.0.source {
            ModelSource::Asset { bundle, .. } => Some(bundle),
            _ => None,
        };
        load_compute_plan_detailed(
            self.0.compiled_path.as_deref(),
            asset,
            &config,
            Some(Duration::from_secs(10)),
        )
        .map_err(CoreMLError::Native)
    }

    /// Returns all compute devices reported by Core ML (macOS 14+).
    pub fn all_compute_devices() -> Result<Vec<ComputeDeviceInfo>, CoreMLError> {
        sys_all_compute_devices().map_err(CoreMLError::UnsupportedFeature)
    }

    /// Returns compute devices available to `MLModel` instances (macOS 14+).
    pub fn available_compute_devices() -> Result<Vec<ComputeDeviceInfo>, CoreMLError> {
        sys_available_compute_devices().map_err(CoreMLError::UnsupportedFeature)
    }

    pub fn fallback_order(&self) -> &[ComputePlatform] {
        &self.0.fallback_order
    }

    pub fn retries_on_predict(&self) -> bool {
        self.0.retry_on_predict
    }

    fn current_active(&self) -> (ComputePlatform, Retained<MLModel>, u64, Arc<OutputMeta>) {
        let guard = self.0.active.read().unwrap_or_else(|e| e.into_inner());
        (
            guard.platform,
            guard.model.clone(),
            guard.id,
            Arc::clone(&guard.output_meta),
        )
    }

    fn try_advance_fallback(
        &self,
        failed_platform: ComputePlatform,
    ) -> Option<(ComputePlatform, Retained<MLModel>, u64, Arc<OutputMeta>)> {
        if !self.0.retry_on_predict || self.0.fallback_order.is_empty() {
            return None;
        }
        let failed_pos = self
            .0
            .fallback_order
            .iter()
            .position(|&p| p == failed_platform)?;

        // Serialize reloads via `reload_lock` instead of holding `active.write()`
        // so healthy threads keep predicting concurrently during a rare reload.
        let _reload_guard = self.0.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
        let current_platform = {
            let guard = self.0.active.read().unwrap_or_else(|e| e.into_inner());
            if let Some(current_pos) = self
                .0
                .fallback_order
                .iter()
                .position(|&p| p == guard.platform)
            {
                if current_pos > failed_pos {
                    return Some((
                        guard.platform,
                        guard.model.clone(),
                        guard.id,
                        Arc::clone(&guard.output_meta),
                    ));
                }
            }
            guard.platform
        };
        let candidates = remaining_fallback_platforms(&self.0.fallback_order, current_platform);
        for candidate in candidates {
            match load_model_for_source(&self.0.source, &self.0.model_opts, candidate) {
                Ok(new_model) => {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        from = ?current_platform,
                        to = ?candidate,
                        "Core ML prediction failed with generic error; downgraded compute platform"
                    );
                    let id = next_model_id();
                    let output_meta = Arc::new(build_output_meta(&new_model, &self.0.description));
                    let mut guard = self.0.active.write().unwrap_or_else(|e| e.into_inner());
                    guard.id = id;
                    guard.platform = candidate;
                    guard.model = new_model.clone();
                    guard.output_meta = Arc::clone(&output_meta);
                    return Some((candidate, new_model, id, output_meta));
                }
                Err(_reload_err) => {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        platform = ?candidate,
                        error = %_reload_err,
                        "Core ML fallback reload failed; trying next compute platform"
                    );
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        model: Retained<MLModel>,
        compiled_path: Option<PathBuf>,
        owned_compiled_dir: Option<Arc<OwnedCompiledDir>>,
        description: ModelDescription,
        active_platform: ComputePlatform,
        opts: &ModelOptions,
        source: ModelSource,
        load_duration: Duration,
        shared_state: Option<(Arc<()>, Arc<AtomicUsize>)>,
    ) -> Self {
        let (fallback_order, retry_on_predict) = match &opts.fallback_policy {
            FallbackPolicy::None => (Vec::new(), false),
            FallbackPolicy::Ordered {
                order,
                retry_on_predict,
            } => (order.clone(), *retry_on_predict),
        };
        let (state_family, live_states) =
            shared_state.unwrap_or_else(|| (Arc::new(()), Arc::new(AtomicUsize::new(0))));
        let id = next_model_id();
        let output_meta = Arc::new(build_output_meta(&model, &description));
        Self(Arc::new(CoreMLModelInner {
            active: RwLock::new(ActiveModel {
                id,
                platform: active_platform,
                model,
                output_meta,
            }),
            reload_lock: Mutex::new(()),
            metrics: MetricsHandle::with_load_duration(load_duration),
            state_family,
            live_states,
            compiled_path,
            owned_compiled_dir,
            load_timeout: opts.load_timeout,
            function_names_cache: OnceLock::new(),
            description,
            fallback_order,
            retry_on_predict,
            source,
            model_opts: opts.clone(),
        }))
    }
}

/// Returns `true` only for `com.apple.CoreML` `MLModelErrorCode::Generic`
/// failures, never for caller input, shape, I/O, decryption, cancellation, or
/// timeout errors.
pub(crate) fn should_retry_predict_on_fallback(err: &CoreMLError) -> bool {
    matches!(
        err,
        CoreMLError::Native(native)
            if native.domain == "com.apple.CoreML"
                && native.ml_code == Some(MLModelErrorCode::Generic)
    )
}

fn remaining_fallback_platforms(
    order: &[ComputePlatform],
    current: ComputePlatform,
) -> Vec<ComputePlatform> {
    let Some(pos) = order.iter().position(|&p| p == current) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &candidate in &order[pos + 1..] {
        if !order[..=pos].contains(&candidate) && !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

fn load_model_for_source(
    source: &ModelSource,
    opts: &ModelOptions,
    platform: ComputePlatform,
) -> Result<Retained<MLModel>, CoreMLError> {
    with_pool(|| {
        let config = build_model_configuration(opts, platform)?;
        match source {
            ModelSource::CompiledPath(path) => {
                let url = path_to_file_url(path, true)?;
                load_model_from_url(
                    &url,
                    &config,
                    opts.load_timeout,
                    LoadSource::CompiledPath(path.clone()),
                )
            }
            ModelSource::CompiledUrl(url_str) => {
                let ns_url = compiled_url(url_str)?;
                let source_info = LoadSource::CompiledPath(crate::sys::url::url_to_pathbuf(&ns_url));
                load_model_from_url(&ns_url, &config, opts.load_timeout, source_info)
            }
            ModelSource::Asset {
                bundle,
                source_info,
            } => load_model_from_asset(bundle, &config, opts.load_timeout, source_info.clone()),
        }
    })
}

fn load_with_fallback(
    opts: &ModelOptions,
    mut loader: impl FnMut(ComputePlatform) -> Result<Retained<MLModel>, CoreMLError>,
) -> Result<(Retained<MLModel>, ComputePlatform), CoreMLError> {
    let platforms: Vec<ComputePlatform> = match &opts.fallback_policy {
        FallbackPolicy::None => vec![opts.compute_platform],
        FallbackPolicy::Ordered { order, .. } if order.is_empty() => vec![opts.compute_platform],
        FallbackPolicy::Ordered { order, .. } => order.clone(),
    };
    let mut last_err = None;
    for (index, &platform) in platforms.iter().enumerate() {
        match loader(platform) {
            Ok(model) => {
                if index > 0 {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        preferred = ?platforms[0],
                        active = ?platform,
                        "Core ML model load downgraded compute platform"
                    );
                }
                return Ok((model, platform));
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    Err(last_err.expect("platforms is non-empty"))
}

fn resolve_or_compile_path(
    path: &Path,
    opts: &ModelOptions,
) -> Result<(PathBuf, bool), CoreMLError> {
    #[cfg(feature = "cache")]
    if let Some(cache_cfg) = &opts.cache {
        let cache = crate::cache::CompiledCache::new(cache_cfg);
        let model_hash = crate::cache::CompiledCache::hash_path_with_mode(path, cache_cfg.key_mode)?;
        return cache
            .get_or_compile(&model_hash, opts, |dest| {
                compile_and_persist(path, dest, opts.load_timeout)?;
                Ok::<PathBuf, CoreMLError>(dest.to_path_buf())
            })
            .map(|cached| (cached, false))
            .map_err(|err| match err {
                crate::cache::CacheError::Io(io_err) => CoreMLError::Io(io_err),
                crate::cache::CacheError::Compile(compile_err) => compile_err,
            });
    }
    compile_model(path, opts.load_timeout)
        .map(|temp| (temp, true))
        .map_err(CoreMLError::Native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NativeCoreMLError;

    fn native_error(domain: &str, code: i64) -> CoreMLError {
        let ml_code = (domain == "com.apple.CoreML").then(|| MLModelErrorCode::from_raw(code));
        CoreMLError::Native(Box::new(NativeCoreMLError {
            domain: domain.to_string(),
            code,
            ml_code,
            description: "synthetic error".to_string(),
            failure_reason: None,
            recovery_suggestion: None,
            debug_description: None,
            underlying_errors: Vec::new(),
        }))
    }

    #[test]
    fn retry_predict_only_on_coreml_generic_errors() {
        assert!(should_retry_predict_on_fallback(&native_error(
            "com.apple.CoreML",
            0
        )));

        for code in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99] {
            assert!(
                !should_retry_predict_on_fallback(&native_error("com.apple.CoreML", code)),
                "code {code} must not trigger fallback retry"
            );
        }
        assert!(!should_retry_predict_on_fallback(&native_error(
            "NSPOSIXErrorDomain",
            0
        )));
        assert!(!should_retry_predict_on_fallback(
            &CoreMLError::BadInputShape("x: expected [1], got [2]".into())
        ));
        assert!(!should_retry_predict_on_fallback(&CoreMLError::Timeout(
            Duration::from_secs(1)
        )));
        assert!(!should_retry_predict_on_fallback(&CoreMLError::InvalidInput(
            "bad input".into()
        )));
    }

    #[test]
    fn remaining_fallback_platforms_advances_without_duplicates() {
        let order = [
            ComputePlatform::CpuAndANE,
            ComputePlatform::CpuAndGpu,
            ComputePlatform::Cpu,
        ];
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::CpuAndANE),
            vec![ComputePlatform::CpuAndGpu, ComputePlatform::Cpu]
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::CpuAndGpu),
            vec![ComputePlatform::Cpu]
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::Cpu),
            Vec::<ComputePlatform>::new()
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::All),
            Vec::<ComputePlatform>::new()
        );

        let with_dups = [
            ComputePlatform::CpuAndANE,
            ComputePlatform::CpuAndGpu,
            ComputePlatform::CpuAndANE,
            ComputePlatform::Cpu,
            ComputePlatform::Cpu,
        ];
        assert_eq!(
            remaining_fallback_platforms(&with_dups, ComputePlatform::CpuAndANE),
            vec![ComputePlatform::CpuAndGpu, ComputePlatform::Cpu]
        );
    }
}
