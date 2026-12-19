use std::{path::PathBuf, time::Duration};

/// The compute units a Core ML model is allowed to run on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputePlatform {
    Cpu,
    CpuAndANE,
    /// Matches the historical default: CPU + GPU, leaving the ANE out of the
    /// default path because it is opt-in on Apple silicon.
    #[default]
    CpuAndGpu,
    /// Allows Core ML to schedule work across CPU, GPU, and Neural Engine.
    All,
}

impl ComputePlatform {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::CpuAndANE => "cpu_and_ane",
            Self::CpuAndGpu => "cpu_and_gpu",
            Self::All => "all",
        }
    }
}

/// Strategy used when loading or predicting fails on the preferred compute units.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FallbackPolicy {
    /// Do not downgrade compute units automatically.
    #[default]
    None,
    /// Try compute platforms in order until one succeeds.
    Ordered {
        order: Vec<ComputePlatform>,
        retry_on_predict: bool,
    },
}

impl FallbackPolicy {
    /// Default fallback order for ANE-accelerated models: ANE -> GPU -> CPU.
    pub fn default_ane_fallback() -> Self {
        Self::Ordered {
            order: vec![
                ComputePlatform::CpuAndANE,
                ComputePlatform::CpuAndGpu,
                ComputePlatform::Cpu,
            ],
            retry_on_predict: false,
        }
    }
}

/// Optimization hint for how frequently dynamic input shapes change (macOS 14.4+).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReshapeFrequency {
    Frequent,
    Infrequent,
}

/// Optimization hint for compilation vs prediction latency trade-off (macOS 15+).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecializationStrategy {
    Default,
    FastPrediction,
}

/// Controls how [`crate::cache::CompiledCache`] fingerprints source models on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CacheKeyMode {
    /// SHA-256 over the full contents of every file in the model or package.
    /// Strongest correctness guarantee, but re-reads multi-MB weight blobs on
    /// every cache lookup.
    #[default]
    FullSha256,
    /// Fast fingerprint combining relative paths, file sizes, modification
    /// timestamps (`mtime`), and full SHA-256 of metadata/spec files (`<= 1 MiB`
    /// or `Manifest.json` / `model.mlmodel`). Avoids re-reading large weight
    /// blobs on warm cache hits.
    MetadataFast,
}

/// Persistent compiled-model cache configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheConfig {
    pub dir: PathBuf,
    pub max_entries: Option<usize>,
    pub key_mode: CacheKeyMode,
}

/// Options controlling how a Core ML model is compiled and loaded.
#[derive(Clone, Default)]
pub struct ModelOptions {
    pub compute_platform: ComputePlatform,
    pub fallback_policy: FallbackPolicy,
    /// Function name to load from a multi-function `.mlpackage` / `.mlmodelc` (macOS 15+).
    pub function_name: Option<String>,
    /// Human-readable display name shown in Instruments and logs.
    pub model_display_name: Option<String>,
    pub allow_low_precision_accumulation_on_gpu: bool,
    /// Selects a Metal device by exact name. Requires the `metal` Cargo feature;
    /// ignored (with a `tracing` warning when `tracing` is enabled) otherwise.
    pub preferred_metal_device_name: Option<String>,
    pub reshape_frequency: Option<ReshapeFrequency>,
    pub specialization_strategy: Option<SpecializationStrategy>,
    pub cache: Option<CacheConfig>,
    pub load_timeout: Option<Duration>,
    #[cfg(feature = "metal")]
    pub preferred_metal_device:
        Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>>,
}

impl std::fmt::Debug for ModelOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ModelOptions");
        s.field("compute_platform", &self.compute_platform)
            .field("fallback_policy", &self.fallback_policy)
            .field("function_name", &self.function_name)
            .field("model_display_name", &self.model_display_name)
            .field(
                "allow_low_precision_accumulation_on_gpu",
                &self.allow_low_precision_accumulation_on_gpu,
            )
            .field(
                "preferred_metal_device_name",
                &self.preferred_metal_device_name,
            )
            .field("reshape_frequency", &self.reshape_frequency)
            .field("specialization_strategy", &self.specialization_strategy)
            .field("cache", &self.cache)
            .field("load_timeout", &self.load_timeout);
        #[cfg(feature = "metal")]
        s.field(
            "preferred_metal_device",
            &self.preferred_metal_device.as_ref().map(|_| "<MTLDevice>"),
        );
        s.finish()
    }
}

/// How batch prediction responds to a failing batch call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BatchErrorPolicy {
    /// Abort and return the first error.
    #[default]
    FailFast,
    /// Re-run each item individually when a batch fails, returning partial results.
    RetryIndividually,
    /// Recursively bisect failing chunks to isolate bad items.
    ChunkAndRetry,
}

/// Per-prediction options for single and batch inference.
#[derive(Clone, Debug)]
pub struct PredictOptions {
    /// Enables `outputBackings` reuse on `predict_with_buffers` and
    /// `predict_into_buffers` when all outputs have statically fixed shapes.
    /// Ignored by `predict()` because it always returns owned `FeatureMap`s
    /// (avoiding an extra bounce copy through a staging buffer).
    pub use_output_backings: bool,
    pub timeout: Option<Duration>,
    pub max_batch_size: Option<usize>,
    pub batch_error_policy: BatchErrorPolicy,
    pub prefer_stacked_batch: bool,
}

impl Default for PredictOptions {
    fn default() -> Self {
        Self {
            use_output_backings: true,
            timeout: None,
            max_batch_size: None,
            batch_error_policy: BatchErrorPolicy::FailFast,
            prefer_stacked_batch: false,
        }
    }
}
