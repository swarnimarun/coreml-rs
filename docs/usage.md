# Usage

## Loading and caching

- `CoreMLModel::load_path(path, &opts)` compiles `.mlmodel` / `.mlpackage` inputs (consulting `opts.cache` when configured) and opens `.mlmodelc` bundles directly. Uncached temporary `.mlmodelc` artifacts are removed when the last handle referencing them drops.
- `CoreMLModel::load_compiled(path, &opts)` and `load_compiled_url(url, &opts)` open caller-owned `.mlmodelc` bundles without modifying or deleting them.
- `CoreMLModel::load_bytes(spec, &opts)` loads a self-contained `.mlmodel` specification from memory (macOS 13+).
- `CoreMLModel::load_package(spec, blobs, &opts)` and `load_package_dir(dir, &opts)` load ML Programs with external weight blobs from memory (macOS 15+). Empty, NUL-containing, or duplicate blob URLs are rejected. `@model_path/` references read from disk are validated against path traversal.
- `CoreMLModel::compile_to(src, dest)` compiles and atomically persists an artifact to `dest`.
- `CompiledCache` (feature `cache`, default) provides multi-process safe on-disk caching keyed by model hash (`FullSha256` or `MetadataFast`), OS build version, and relevant load options.
- `ModelCache<K>` provides opt-in in-memory idle eviction on demand. Models with live clones, live `ModelState` handles, or in-flight requests are skipped.

In-memory loaders keep their `MLModelAsset` and `NSData` buffers alive inside an `Arc` captured by completion handlers, so a timed-out load cannot free buffers while Core ML is still reading them. Completion handlers catch Rust panics and wrap work in autorelease pools.

## Predictions, buffers, and batching

- `CoreMLModel` is `Clone + Send + Sync`; `predict(&inputs, &opts)` serves concurrent callers via `&self`.
- `BufferPool`, `PageAlignedBuffer`, and `OutputBuffers` support page-aligned buffer reuse. `predict_with_buffers` and `predict_into_buffers` reuse `outputBackings` when all outputs have static fixed or single-element enumerated shapes, verify object identity on return, and fall back gracefully if Core ML ignores or rejects backings.
- `predict_batch`, `predict_batch_partial`, and `predict_batch_source` cover standard batch execution, `BatchErrorPolicy` (`FailFast`, `RetryIndividually`, `ChunkAndRetry`), dynamic-batch stacking (`prefer_stacked_batch`), and custom zero-copy `BatchDataSource` providers.
- `predict_with_timeout` and `predict_with_timeout_owned` run async Core ML predictions bounded by a timeout (macOS 14+). Core ML cannot forcibly cancel an in-flight prediction, so input providers remain retained until Core ML invokes the completion handler.
- `FeatureValue::MultiArray(MLArray)` uses strict typed extraction (`try_into_f64`, `try_into_f32`, `try_into_f16`, `try_into_i32`, `try_into_i8`) and explicit `f16 -> f32` widening (`to_f32_array`, `into_f32_widening`). Strided `mlprogram` outputs are unpacked with checked bounds and row-memcpy fast paths.

## State, multifunction, fallback, and errors

- `new_state()` checks `stateDescriptionsByName` before invoking Core ML and returns a `ModelState` (`Send`, `!Sync`) tied to the model's `state_family`. Passing a state to an unrelated model returns `CoreMLError::WrongModelState`.
- `load_function_sharing_state(name)` (macOS 15+) loads another named function from the same compiled bundle or in-memory asset and allows sharing `ModelState` only when Core ML reports non-empty, identical state names, shapes, and data types. Each function gets independent request metrics.
- `function_names()` queries `MLModelAsset::functionNames` lazily on first call and caches the result in a `OnceLock`.
- `FallbackPolicy::Ordered` downgrades across compute platforms on load failure, and optionally on prediction failure (`retry_on_predict: true`) strictly for `com.apple.CoreML` `MLModelErrorCode::Generic`.
- `NativeCoreMLError` preserves domain, code, `MLModelErrorCode`, failure reason, recovery suggestion, debug description, and underlying error chains up to depth 8. `is_decryption_key_fetch()` and `is_decryption()` identify Apple's documented decryption error codes.

## Observability and Metal

- `model.metrics()` returns a `ModelMetrics` snapshot (counts, in-flight, batch items, elapsed, load duration, idle time, and p50/p95/p99 latency over up to `LATENCY_WINDOW` completed requests including failures). `model.metrics_handle()` returns a `Send + Sync` observer.
- `model.model_structure()` returns `ModelStructureSummary`, `model.compute_plan(&opts)` returns `ComputePlanSummary`, and `model.compute_plan_detailed(&opts)` returns the full nested `ComputePlan` (supported devices, nested blocks, pipeline submodels, and relative estimated costs) for both compiled bundles and in-memory assets (macOS 14.4+).
- `Capabilities::current()` reports OS version, feature availability flags, physical memory, CPU counts, `ThermalState`, and available compute devices. `ProcessMemory::current()` and `MemoryPressureMonitor` report process-wide memory accounting and system memory-pressure notifications.
- `metal::MetalTextureCache` (feature `metal`, default) creates `MetalTexture` views sharing IOSurface-backed `PixelBuffer` or `SurfaceBuffer` storage. Callers must synchronize GPU, CPU, and Core ML access and retain `MetalTexture` until GPU work completes.
