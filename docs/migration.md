# Migrating from v1 / previous v2 API

`2.0.0` removes the legacy v1 wrappers (`mlmodel`, `mlbatchmodel`, `ffi`) and unifies the v2 runtime around the `CoreMLModel` architecture:

- Replace `CoreMLModelWithState` / `Model` with `CoreMLModel` (`Clone + Send + Sync`).
  - `Model::compile(p)?.load(opts)` -> `CoreMLModel::load_path(p, &opts)` (or `compile_to` + `load_compiled`).
  - `Model::load_from_memory(spec, opts).await` -> `CoreMLModel::load_bytes(spec, &opts)`.
  - `Model::load_from_memory_with_blobs(spec, blobs, opts).await` -> `CoreMLModel::load_package(spec, blobs, &opts)`.
- Replace `Inputs` / `Outputs` / `Tensor` with `FeatureMap`, `FeatureValue`, and `MLArray` (backed by `ndarray::Array`). Use `try_into_*` / `TryFrom` for typed extraction and `to_f32_array` / `into_f32_widening` for `f16 -> f32`.
- Replace `ComputeUnits` with `ComputePlatform` (`Cpu`, `CpuAndGpu`, `CpuAndANE`, `All`).
- Replace `PredictionOptions` with `PredictOptions` and `BufferPool` / `OutputBuffers` (`predict_with_buffers`, `predict_into_buffers`).
- Replace `model.compute_plan().await` with `model.compute_plan_detailed(&opts)` (or `model.compute_plan(&opts)` for `ComputePlanSummary`).
- Replace `predict_with_state` with `predict_stateful(&inputs, &mut state, &opts)` (`ModelState` is `Send`, `!Sync`).
- `load_function_sharing_state(name)` is synchronous and retains the same state-schema matching guarantee.
- `MetricsHandle`, `ModelMetrics`, `ModelCache` (in-memory idle eviction), `Capabilities`, `ThermalState`, `ProcessMemory`, `MemoryPressureMonitor`, and `metal::MetalTextureCache` remain available. `CompiledCache` adds persistent disk caching behind the `cache` feature.
- `NativeCoreMLError` keeps `is_decryption_key_fetch()` and `is_decryption()` and adds recursive underlying error chains and `MLModelErrorCode`.

See [Usage](usage.md) for lifetimes, buffer safety, and availability.
