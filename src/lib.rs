//! Rust-first Core ML bindings on macOS using Apple's Objective-C frameworks.
//!
//! Legacy v1 wrappers (`mlmodel`, `mlbatchmodel`, `ffi`) are intentionally
//! omitted on `2.0.0`. Use [`CoreMLModel`] and the top-level modules directly.

#[cfg(not(target_os = "macos"))]
compile_error!("coreml-rs only supports macOS");

pub(crate) mod sys;

pub mod batch;
#[cfg(feature = "cache")]
pub mod cache;
pub mod error;
#[cfg(feature = "metal")]
pub mod metal;
pub mod metrics;
pub mod mlarray;
pub mod model;
pub mod model_cache;
pub mod options;
pub mod pool;
pub mod resources;
pub mod types;

// re-exports
pub use batch::BatchDataSource;
#[cfg(feature = "cache")]
pub use cache::{CompiledCache, CACHE_SCHEMA_VERSION};
pub use error::{
    CoreMLError, CoreMLLoadError, LoadFailure, LoadSource, MLModelErrorCode, NativeCoreMLError,
    TimeoutError,
};
#[cfg(feature = "metal")]
pub use metal::{MetalTexture, MetalTextureCache};
pub use metrics::{HardwareUsage, LatencySummary, MetricsHandle, ModelMetrics, LATENCY_WINDOW};
pub use mlarray::{MLArray, MLArrayTypeError, MLDataType};
pub use model::{BackedPredictOutput, CoreMLModel, ModelState};
pub use model_cache::ModelCache;
pub use options::{
    BatchErrorPolicy, CacheConfig, CacheKeyMode, ComputePlatform, FallbackPolicy, ModelOptions,
    PredictOptions, ReshapeFrequency, SpecializationStrategy,
};
pub use pool::{BufferPool, ModelLease, ModelPool, OutputBuffers, PageAlignedBuffer};
pub use resources::{
    Capabilities, MemoryPressureEvent, MemoryPressureMonitor, ProcessMemory, ThermalState,
};
pub use sys::compute::{
    ComputeDeviceInfo, ComputeDeviceKind, ComputePlan, ComputePlanSummary, ModelStructureSummary,
    PlanBlock, PlanDeviceUsage, PlanFunction, PlanLayer, PlanOperation, PlanStructure,
    PlanSubmodel,
};
pub use types::{
    ClassLabel, DictionaryConstraint, FeatureDict, FeatureKind, FeatureMap, FeatureSequence,
    FeatureSpec, FeatureType, FeatureValue, ImageConstraint, ModelDescription, PixelBuffer,
    PixelFormat, SequenceConstraint, ShapeConstraint, StateConstraint, StateSpec, SurfaceBuffer,
    TensorInfo,
};
