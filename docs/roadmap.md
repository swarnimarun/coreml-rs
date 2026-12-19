# Known limitations

- Encrypted model loading uses the ordinary Core ML load operation and preserves its error codes (`is_decryption_key_fetch`, `is_decryption`), but has not been exercised with an encrypted model and Apple's key service.
- The macOS 12.3 baseline and Intel binaries need testing on actual older systems. Current integration tests ran on macOS 26.3.1 on Apple silicon.
- Core ML cannot forcibly cancel an in-flight prediction or asset load; timeout APIs return `Err(CoreMLError::Timeout(_))` while keeping buffers alive until Core ML invokes the completion handler.
- Per-model hardware usage is not exposed by the public prediction interface. Compute plans give estimated device placement and relative operation costs, not measured utilization. Capabilities report device properties and system-wide pressure, not per-model attribution.
- On macOS 26.3.1, Core ML may reject certain stateful models when loaded as in-memory assets while running them from compiled bundles; use `load_path` / `load_compiled` for those models.
- Core Video pixel-buffer-backed `PixelBuffer` / `SurfaceBuffer` instances can share a Metal texture via `metal::MetalTextureCache`; arbitrary `MLMultiArray` storage is not exposed as `MTLBuffer`.
- `load_bytes`, `load_package`, `compute_plan`, and `compute_plan_detailed` are synchronous calls blocking on Core ML's completion handler (with optional `load_timeout`).
- The v1/v2 comparison harness (`benchmarks/compare.py`) covers a tiny ReLU model and MobileNet with synthetic input. Larger models, memory usage, concurrent throughput, and additional devices still need benchmarking.
