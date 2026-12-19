# CoreML-RS

Rust-first Core ML bindings for macOS built directly on Apple's Objective-C frameworks via `objc2`. No Swift bridge is built or linked.

```rust,no_run
use coreml_rs::{
    CoreMLModel, FeatureMap, FeatureValue, MLArray, ModelOptions, PredictOptions,
};
use ndarray::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let model = CoreMLModel::load_path("model.mlpackage", &ModelOptions::default())?;
  let mut inputs = FeatureMap::new();
  inputs.insert(
      "input".into(),
      FeatureValue::MultiArray(MLArray::from(Array::from_vec(vec![1.0_f32, 2.0, 3.0]).into_dyn())),
  );
  let outputs = model.predict(&inputs, &PredictOptions::default())?;
  if let Some(FeatureValue::MultiArray(array)) = outputs.get("output") {
      let tensor = array.clone().try_into_f32()?;
      println!("{:?}", tensor.as_slice());
  }
  Ok(())
}
```

## Highlights

- **Thread-safe runtime**: `CoreMLModel` is `Clone + Send + Sync` (serving concurrent `&self` predictions); `ModelPool` bounds concurrent model slots; `ModelState` is `Send` and `!Sync` for exclusive mutable state updates.
- **Zero-copy buffers & batching**: `BufferPool`, `PageAlignedBuffer`, `OutputBuffers`, `predict_with_buffers`, `predict_into_buffers`, `PixelBuffer`, `SurfaceBuffer`, flat borrowed feature providers, custom zero-copy `BatchDataSource` / `MLBatchProvider`, dynamic-batch stacking, and `BatchErrorPolicy`.
- **Caching & lifecycle**: persistent atomic `CompiledCache` (with `flock`, `FullSha256` / `MetadataFast` keys, and LRU pruning) behind the `cache` feature, plus opt-in in-memory idle eviction via `ModelCache`. Temporary `.mlmodelc` bundles from uncached `load_path` calls are removed when the last handle drops.
- **Fallback, timeouts & availability**: `FallbackPolicy::Ordered` (with optional `retry_on_predict` for Core ML generic errors), `load_timeout`, `predict_with_timeout` / `predict_with_timeout_owned`, macOS version guards, and `NativeCoreMLError` chains including decryption helpers (`is_decryption_key_fetch`, `is_decryption`).
- **Observability & Metal**: `ModelMetrics` / `MetricsHandle` (p50/p95/p99 over the last `LATENCY_WINDOW` requests), `Capabilities`, `ThermalState`, `ProcessMemory`, `MemoryPressureMonitor`, `model_structure`, `compute_plan` / `compute_plan_detailed`, lazy `function_names`, `load_function_sharing_state` (verified matching state schemas), and `metal::MetalTextureCache` (behind the `metal` feature).

Requires macOS 12.3+ (macOS 13+ for in-memory specifications, `CpuAndANE`, and `model_display_name`; macOS 14+ for compute devices and prediction timeouts; macOS 14.4+ for compute plans and `reshape_frequency`; macOS 15+ for in-memory `.mlpackage` blobs, named functions, `specialization_strategy`, and `ModelState`; macOS 26+ for `i8` multi-arrays) and Rust 1.88+.

## Cargo features

- `cache` (default): enables persistent disk `CompiledCache`.
- `metal` (default): enables `metal::MetalTextureCache`, `preferred_metal_device`, and Metal device properties in `ComputeDeviceKind::Gpu`.
- `tracing`: enables structured `tracing` warnings for fallback downgrades and unsupported hints.

## Examples

```sh
./scripts/download-example-models.sh
cargo run --release --example classify -- demo/models/MobileNetV2FP16.mlmodel demo/models/dog.jpg
cargo run --release --example classify -- demo/models/FastViTT8F16.mlpackage demo/models/dog.jpg
cargo run --release --example segment -- demo/models/DeepLabV3FP16.mlmodel demo/models/dog.jpg demo/models/segmentation.png
cargo run --release --example tensors
cargo run --release --example stateful
cargo run --release --example metal
cargo run --release --example observe -- demo/models/MobileNetV2FP16.mlmodel
```

See [docs/](docs/README.md) for usage, migration, performance notes, and known limitations.

MIT. Downloaded models and images have their own licenses; see [model sources](docs/examples.md).
