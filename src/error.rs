use std::{fmt, path::PathBuf, time::Duration};
use thiserror::Error;

/// Typed mapping of Apple's `MLModelErrorDomain` error codes (`0..=11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MLModelErrorCode {
    Generic,
    FeatureType,
    Io,
    CustomLayer,
    CustomModel,
    Update,
    Parameters,
    DecryptionKeyFetch,
    Decryption,
    ModelCollection,
    PredictionCancelled,
    Other(i64),
}

impl MLModelErrorCode {
    pub fn from_raw(code: i64) -> Self {
        match code {
            0 => Self::Generic,
            1 => Self::FeatureType,
            3 => Self::Io,
            4 => Self::CustomLayer,
            5 => Self::CustomModel,
            6 => Self::Update,
            7 => Self::Parameters,
            8 => Self::DecryptionKeyFetch,
            9 => Self::Decryption,
            10 => Self::ModelCollection,
            11 => Self::PredictionCancelled,
            other => Self::Other(other),
        }
    }

    pub fn raw(self) -> i64 {
        match self {
            Self::Generic => 0,
            Self::FeatureType => 1,
            Self::Io => 3,
            Self::CustomLayer => 4,
            Self::CustomModel => 5,
            Self::Update => 6,
            Self::Parameters => 7,
            Self::DecryptionKeyFetch => 8,
            Self::Decryption => 9,
            Self::ModelCollection => 10,
            Self::PredictionCancelled => 11,
            Self::Other(code) => code,
        }
    }

    /// Whether Core ML may return this code specifically because an
    /// `outputBackings` dictionary was rejected.
    pub fn allows_backing_retry(self) -> bool {
        matches!(self, Self::Generic | Self::FeatureType)
    }
}

/// Core ML diagnostics captured from `NSError`, including recursive underlying
/// error chains.
#[derive(Debug, Clone)]
pub struct NativeCoreMLError {
    pub domain: String,
    pub code: i64,
    pub ml_code: Option<MLModelErrorCode>,
    pub description: String,
    pub failure_reason: Option<String>,
    pub recovery_suggestion: Option<String>,
    pub debug_description: Option<String>,
    pub underlying_errors: Vec<NativeCoreMLError>,
}

impl NativeCoreMLError {
    pub(crate) fn bridge(description: &str) -> Self {
        Self {
            domain: "coreml-rs".into(),
            code: -1,
            ml_code: None,
            description: description.into(),
            failure_reason: None,
            recovery_suggestion: None,
            debug_description: None,
            underlying_errors: Vec::new(),
        }
    }

    pub fn is_backing_retryable(&self) -> bool {
        self.domain == "com.apple.CoreML"
            && self
                .ml_code
                .is_some_and(MLModelErrorCode::allows_backing_retry)
    }

    /// Core ML failed to retrieve an encrypted model's decryption key.
    pub fn is_decryption_key_fetch(&self) -> bool {
        self.domain == "com.apple.CoreML"
            && self.ml_code == Some(MLModelErrorCode::DecryptionKeyFetch)
    }

    /// Core ML reported a model decryption failure.
    pub fn is_decryption(&self) -> bool {
        self.domain == "com.apple.CoreML" && self.ml_code == Some(MLModelErrorCode::Decryption)
    }

    fn fmt_with_chain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}): {}", self.domain, self.code, self.description)?;
        if let Some(reason) = &self.failure_reason {
            write!(f, " [reason: {reason}]")?;
        }
        if let Some(suggestion) = &self.recovery_suggestion {
            write!(f, " [recovery: {suggestion}]")?;
        }
        if let Some(debug) = &self.debug_description {
            write!(f, " [debug: {debug}]")?;
        }
        if !self.underlying_errors.is_empty() {
            write!(f, "; caused by: ")?;
            for (index, underlying) in self.underlying_errors.iter().enumerate() {
                if index > 0 {
                    write!(f, " | ")?;
                }
                underlying.fmt_with_chain(f)?;
            }
        }
        Ok(())
    }
}

impl fmt::Display for NativeCoreMLError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_chain(f)
    }
}

impl std::error::Error for NativeCoreMLError {}

/// Identifies what kind of source failed to load without exposing raw model bytes
/// in `Debug` output.
#[derive(Debug, Clone)]
pub enum LoadSource {
    ModelPath(PathBuf),
    CompiledPath(PathBuf),
    Buffer { len: usize },
    Package { spec_len: usize, blob_count: usize },
}

/// Boxed payload carried when a model load fails so `Result<_, CoreMLError>`
/// stays small.
#[derive(Debug, Error)]
#[error("failed to load Core ML model from {source_info:?}: {error}")]
pub struct LoadFailure {
    #[source]
    pub error: NativeCoreMLError,
    pub source_info: LoadSource,
}

/// Wrapper returned by stateful compat `load()` calls so callers can reclaim
/// the unloaded model handle without inflating `CoreMLError`.
#[derive(Debug, Error)]
#[error("{error}")]
pub struct CoreMLLoadError<M> {
    #[source]
    pub error: CoreMLError,
    pub model: Box<M>,
}

/// Error returned when a prediction exceeds its configured timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("Core ML operation timed out after {0:?}")]
pub struct TimeoutError(pub Duration);

/// Slim, structured error type for the `0.6.0` Core ML API.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoreMLError {
    #[error("Core ML I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid output: {0}")]
    InvalidOutput(String),
    #[error("bad input shape: {0}")]
    BadInputShape(String),
    #[error(transparent)]
    TypeMismatch(#[from] crate::mlarray::MLArrayTypeError),
    #[error("unsupported feature: {0}")]
    UnsupportedFeature(String),
    #[error("{api} requires macOS {required} or newer")]
    UnsupportedOs {
        api: &'static str,
        required: &'static str,
    },
    #[error("{operation} failed with platform status {code}")]
    PlatformStatus { operation: &'static str, code: i32 },
    #[error("state was created by a different model or unrelated function")]
    WrongModelState,
    #[error("model is not loaded")]
    ModelNotLoaded,
    #[error("Core ML operation timed out after {0:?}")]
    Timeout(Duration),
    #[error(transparent)]
    Native(Box<NativeCoreMLError>),
    #[error(transparent)]
    Load(Box<LoadFailure>),
}

impl From<NativeCoreMLError> for CoreMLError {
    fn from(value: NativeCoreMLError) -> Self {
        Self::Native(Box::new(value))
    }
}

impl From<Box<NativeCoreMLError>> for CoreMLError {
    fn from(value: Box<NativeCoreMLError>) -> Self {
        Self::Native(value)
    }
}

impl From<TimeoutError> for CoreMLError {
    fn from(value: TimeoutError) -> Self {
        Self::Timeout(value.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ml_model_error_code_maps_known_and_retryable_codes() {
        assert_eq!(MLModelErrorCode::from_raw(0), MLModelErrorCode::Generic);
        assert_eq!(MLModelErrorCode::from_raw(1), MLModelErrorCode::FeatureType);
        assert_eq!(MLModelErrorCode::from_raw(3), MLModelErrorCode::Io);
        assert_eq!(
            MLModelErrorCode::from_raw(11),
            MLModelErrorCode::PredictionCancelled
        );
        assert_eq!(MLModelErrorCode::from_raw(99), MLModelErrorCode::Other(99));

        assert!(MLModelErrorCode::Generic.allows_backing_retry());
        assert!(MLModelErrorCode::FeatureType.allows_backing_retry());
        assert!(!MLModelErrorCode::Io.allows_backing_retry());
        assert!(!MLModelErrorCode::Decryption.allows_backing_retry());
        assert!(!MLModelErrorCode::PredictionCancelled.allows_backing_retry());

        let key_fetch = NativeCoreMLError {
            domain: "com.apple.CoreML".into(),
            code: 8,
            ml_code: Some(MLModelErrorCode::from_raw(8)),
            description: "key fetch failed".into(),
            failure_reason: None,
            recovery_suggestion: None,
            debug_description: None,
            underlying_errors: Vec::new(),
        };
        assert!(key_fetch.is_decryption_key_fetch());
        assert!(!key_fetch.is_decryption());

        let decrypt = NativeCoreMLError {
            code: 9,
            ml_code: Some(MLModelErrorCode::from_raw(9)),
            ..key_fetch
        };
        assert!(decrypt.is_decryption());
        assert!(!decrypt.is_decryption_key_fetch());
    }
}
