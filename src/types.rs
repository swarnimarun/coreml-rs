use std::collections::BTreeMap;
use std::fmt;
use std::ptr::NonNull;

use half::f16;
use ndarray::Array;
use objc2_core_foundation::{CFDictionary, CFRetained, CFString, CFType};
use objc2_core_video::{
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32BGRA,
    kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_OneComponent8, CVPixelBuffer,
    CVPixelBufferCreate, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};

use crate::mlarray::{MLArray, MLDataType};
use crate::sys::availability::{macos_12_0, macos_26};
use crate::sys::multi_array::{checked_product, copy_strided_elements};

/// Supported `CVPixelBuffer` pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Bgra32,
    Argb32,
    Gray8,
    HalfFloat16,
    Other(u32),
}

impl PixelFormat {
    pub const fn os_type(self) -> u32 {
        match self {
            Self::Bgra32 => kCVPixelFormatType_32BGRA,
            Self::Argb32 => kCVPixelFormatType_32ARGB,
            Self::Gray8 => kCVPixelFormatType_OneComponent8,
            Self::HalfFloat16 => kCVPixelFormatType_OneComponent16Half,
            Self::Other(code) => code,
        }
    }

    pub const fn from_os_type(code: u32) -> Self {
        #[allow(non_upper_case_globals)]
        match code {
            kCVPixelFormatType_32BGRA => Self::Bgra32,
            kCVPixelFormatType_32ARGB => Self::Argb32,
            kCVPixelFormatType_OneComponent8 => Self::Gray8,
            kCVPixelFormatType_OneComponent16Half => Self::HalfFloat16,
            other => Self::Other(other),
        }
    }

    pub const fn bytes_per_pixel(self) -> Option<usize> {
        match self {
            Self::Bgra32 | Self::Argb32 => Some(4),
            Self::Gray8 => Some(1),
            Self::HalfFloat16 => Some(2),
            Self::Other(_) => None,
        }
    }
}

/// Owned, IOSurface-compatible `CVPixelBuffer` wrapper.
pub struct PixelBuffer {
    inner: CFRetained<CVPixelBuffer>,
}

// SAFETY: `CVPixelBuffer` is reference-counted and thread-safe for concurrent
// reads; mutable locking requires `&mut self`.
unsafe impl Send for PixelBuffer {}
unsafe impl Sync for PixelBuffer {}

impl fmt::Debug for PixelBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelBuffer")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("format", &self.pixel_format())
            .field("bytes_per_row", &self.bytes_per_row())
            .finish()
    }
}

impl Clone for PixelBuffer {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl PixelBuffer {
    /// Allocates a heap-backed `CVPixelBuffer` (works in environments where
    /// IOSurface creation is unavailable).
    pub fn new(width: usize, height: usize, format: PixelFormat) -> Result<Self, String> {
        Self::create(width, height, format, false)
    }

    /// Allocates an IOSurface-backed `CVPixelBuffer` suitable for zero-copy
    /// GPU/ANE sharing.
    pub fn new_iosurface(width: usize, height: usize, format: PixelFormat) -> Result<Self, String> {
        Self::create(width, height, format, true)
    }

    fn create(
        width: usize,
        height: usize,
        format: PixelFormat,
        iosurface: bool,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("invalid pixel buffer dimensions {width}x{height}"));
        }
        let attrs = if iosurface {
            let empty = CFDictionary::<CFString, CFType>::from_slices(&[], &[]);
            Some(CFDictionary::from_slices(
                &[unsafe { kCVPixelBufferIOSurfacePropertiesKey }],
                &[empty.as_ref() as &CFType],
            ))
        } else {
            None
        };
        let mut raw: *mut CVPixelBuffer = std::ptr::null_mut();
        let out_ptr = NonNull::from(&mut raw);
        let status = unsafe {
            CVPixelBufferCreate(
                None,
                width,
                height,
                format.os_type(),
                attrs.as_deref().map(CFDictionary::as_opaque),
                out_ptr,
            )
        };
        if status != 0 {
            return Err(format!("CVPixelBufferCreate failed with CVReturn {status}"));
        }
        let non_null = NonNull::new(raw)
            .ok_or_else(|| "CVPixelBufferCreate returned null buffer".to_string())?;
        Ok(Self {
            inner: unsafe { CFRetained::from_raw(non_null) },
        })
    }

    pub fn from_bgra(width: usize, height: usize, data: &[u8]) -> Result<Self, String> {
        Self::from_compact_bytes(width, height, PixelFormat::Bgra32, data)
    }

    pub fn from_argb(width: usize, height: usize, data: &[u8]) -> Result<Self, String> {
        Self::from_compact_bytes(width, height, PixelFormat::Argb32, data)
    }

    pub fn from_gray8(width: usize, height: usize, data: &[u8]) -> Result<Self, String> {
        Self::from_compact_bytes(width, height, PixelFormat::Gray8, data)
    }

    fn from_compact_bytes(
        width: usize,
        height: usize,
        format: PixelFormat,
        data: &[u8],
    ) -> Result<Self, String> {
        let bpp = format
            .bytes_per_pixel()
            .ok_or_else(|| format!("unsupported pixel format {format:?}"))?;
        let row_bytes = width
            .checked_mul(bpp)
            .ok_or_else(|| "pixel buffer row bytes overflow".to_string())?;
        let expected = row_bytes
            .checked_mul(height)
            .ok_or_else(|| "pixel buffer byte size overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "pixel buffer byte length mismatch: expected {expected}, got {}",
                data.len()
            ));
        }
        let mut buffer =
            Self::new_iosurface(width, height, format).or_else(|_| Self::new(width, height, format))?;
        buffer.with_locked_bytes_mut(|dst, stride| {
            for row in 0..height {
                let src_start = row * row_bytes;
                let dst_start = row * stride;
                dst[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&data[src_start..src_start + row_bytes]);
            }
        })?;
        Ok(buffer)
    }

    pub(crate) fn from_cf_retained(inner: CFRetained<CVPixelBuffer>) -> Self {
        Self { inner }
    }

    pub(crate) fn as_cv(&self) -> &CVPixelBuffer {
        &self.inner
    }

    #[cfg(feature = "metal")]
    pub(crate) fn as_cv_retained(&self) -> CFRetained<CVPixelBuffer> {
        self.inner.clone()
    }

    pub fn width(&self) -> usize {
        CVPixelBufferGetWidth(&self.inner)
    }

    pub fn height(&self) -> usize {
        CVPixelBufferGetHeight(&self.inner)
    }

    pub fn pixel_format(&self) -> PixelFormat {
        PixelFormat::from_os_type(CVPixelBufferGetPixelFormatType(&self.inner))
    }

    pub fn bytes_per_row(&self) -> usize {
        CVPixelBufferGetBytesPerRow(&self.inner)
    }

    /// Locks the pixel buffer read-only for the duration of `f`.
    pub fn with_locked_bytes<R>(&self, f: impl FnOnce(&[u8], usize) -> R) -> Result<R, String> {
        let status =
            unsafe { CVPixelBufferLockBaseAddress(&self.inner, CVPixelBufferLockFlags::ReadOnly) };
        if status != 0 {
            return Err(format!(
                "CVPixelBufferLockBaseAddress failed with CVReturn {status}"
            ));
        }
        let _guard = UnlockGuard {
            buffer: &self.inner,
            flags: CVPixelBufferLockFlags::ReadOnly,
        };
        let base = CVPixelBufferGetBaseAddress(&self.inner);
        if base.is_null() {
            return Err("CVPixelBufferGetBaseAddress returned null".to_string());
        }
        let stride = self.bytes_per_row();
        let total = stride
            .checked_mul(self.height())
            .ok_or_else(|| "pixel buffer size overflows usize".to_string())?;
        let slice = unsafe { std::slice::from_raw_parts(base.cast::<u8>(), total) };
        Ok(f(slice, stride))
    }

    /// Locks the pixel buffer read-write for the duration of `f`.
    pub fn with_locked_bytes_mut<R>(
        &mut self,
        f: impl FnOnce(&mut [u8], usize) -> R,
    ) -> Result<R, String> {
        let status =
            unsafe { CVPixelBufferLockBaseAddress(&self.inner, CVPixelBufferLockFlags::empty()) };
        if status != 0 {
            return Err(format!(
                "CVPixelBufferLockBaseAddress failed with CVReturn {status}"
            ));
        }
        let _guard = UnlockGuard {
            buffer: &self.inner,
            flags: CVPixelBufferLockFlags::empty(),
        };
        let base = CVPixelBufferGetBaseAddress(&self.inner);
        if base.is_null() {
            return Err("CVPixelBufferGetBaseAddress returned null".to_string());
        }
        let stride = self.bytes_per_row();
        let total = stride
            .checked_mul(self.height())
            .ok_or_else(|| "pixel buffer size overflows usize".to_string())?;
        let slice = unsafe { std::slice::from_raw_parts_mut(base.cast::<u8>(), total) };
        Ok(f(slice, stride))
    }

    /// Copies the tightly packed pixel rows into a contiguous `Vec<u8>`.
    pub fn to_vec_compact(&self) -> Result<Vec<u8>, String> {
        let bpp = self
            .pixel_format()
            .bytes_per_pixel()
            .ok_or_else(|| format!("unsupported pixel format {:?}", self.pixel_format()))?;
        let width = self.width();
        let height = self.height();
        let row_bytes = width
            .checked_mul(bpp)
            .ok_or_else(|| "row bytes overflow".to_string())?;
        self.with_locked_bytes(|src, stride| {
            let mut out = Vec::with_capacity(row_bytes * height);
            for row in 0..height {
                let start = row * stride;
                out.extend_from_slice(&src[start..start + row_bytes]);
            }
            out
        })
    }
}

struct UnlockGuard<'a> {
    buffer: &'a CVPixelBuffer,
    flags: CVPixelBufferLockFlags,
}

impl Drop for UnlockGuard<'_> {
    fn drop(&mut self) {
        let _ = unsafe { CVPixelBufferUnlockBaseAddress(self.buffer, self.flags) };
    }
}

/// IOSurface-backed `CVPixelBuffer` paired with an `MLMultiArray` shape so Core
/// ML and the ANE can share storage without copying. Never lock during prediction.
#[derive(Debug, Clone)]
pub struct SurfaceBuffer {
    buffer: PixelBuffer,
    shape: Vec<usize>,
    dtype: MLDataType,
}

impl SurfaceBuffer {
    pub fn new_f16(shape: Vec<usize>) -> Result<Self, String> {
        if !macos_12_0() {
            return Err("SurfaceBuffer F16 requires macOS 12.0 or newer".to_string());
        }
        Self::new_with_format(shape, MLDataType::F16, PixelFormat::HalfFloat16)
    }

    pub fn new_i8(shape: Vec<usize>) -> Result<Self, String> {
        if !macos_26() {
            return Err("SurfaceBuffer I8 requires macOS 26.0 or newer".to_string());
        }
        Self::new_with_format(shape, MLDataType::I8, PixelFormat::Gray8)
    }

    fn new_with_format(
        shape: Vec<usize>,
        dtype: MLDataType,
        format: PixelFormat,
    ) -> Result<Self, String> {
        if shape.len() < 2 {
            return Err(format!(
                "SurfaceBuffer requires rank >= 2, got shape {shape:?}"
            ));
        }
        if shape.contains(&0) {
            return Err(format!("SurfaceBuffer dimensions must be > 0: {shape:?}"));
        }
        let width = *shape.last().unwrap();
        let height = checked_product(&shape[..shape.len() - 1])?;
        let buffer = PixelBuffer::new_iosurface(width, height, format)?;
        Ok(Self {
            buffer,
            shape,
            dtype,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> MLDataType {
        self.dtype
    }

    pub fn pixel_buffer(&self) -> &PixelBuffer {
        &self.buffer
    }

    #[cfg(feature = "metal")]
    pub(crate) fn as_cv_retained(&self) -> CFRetained<CVPixelBuffer> {
        self.buffer.as_cv_retained()
    }

    pub fn with_bytes<R>(&self, f: impl FnOnce(&[u8], usize) -> R) -> Result<R, String> {
        self.buffer.with_locked_bytes(f)
    }

    pub fn with_bytes_mut<R>(&mut self, f: impl FnOnce(&mut [u8], usize) -> R) -> Result<R, String> {
        self.buffer.with_locked_bytes_mut(f)
    }

    /// Reads the IOSurface rows into a dense contiguous `MLArray`.
    pub fn to_ml_array(&self) -> Result<MLArray, String> {
        let width = *self.shape.last().unwrap();
        let height = checked_product(&self.shape[..self.shape.len() - 1])?;
        let row_elems = self.buffer.bytes_per_row() / self.dtype.byte_size();
        let strides = [row_elems, 1];
        let count = width * height;
        let shape_2d = [height, width];
        match self.dtype {
            MLDataType::F16 => {
                let data = self.buffer.with_locked_bytes(|bytes, _| {
                    let avail = bytes.len() / std::mem::size_of::<f16>();
                    unsafe {
                        copy_strided_elements(
                            bytes.as_ptr().cast::<f16>(),
                            avail,
                            &shape_2d,
                            &strides,
                            count,
                        )
                    }
                })??;
                Array::from_shape_vec(self.shape.clone(), data)
                    .map(MLArray::Float16Array)
                    .map_err(|err| err.to_string())
            }
            MLDataType::I8 => {
                let data = self.buffer.with_locked_bytes(|bytes, _| {
                    let avail = bytes.len();
                    unsafe {
                        copy_strided_elements(
                            bytes.as_ptr().cast::<i8>(),
                            avail,
                            &shape_2d,
                            &strides,
                            count,
                        )
                    }
                })??;
                Array::from_shape_vec(self.shape.clone(), data)
                    .map(MLArray::Int8Array)
                    .map_err(|err| err.to_string())
            }
            other => Err(format!("unsupported SurfaceBuffer dtype {other}")),
        }
    }
}

/// Core ML dictionary feature value.
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureDict {
    StringKeys(BTreeMap<String, f64>),
    Int64Keys(BTreeMap<i64, f64>),
}

/// Core ML sequence feature value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureSequence {
    Strings(Vec<String>),
    Int64s(Vec<i64>),
}

/// Core ML feature type tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureType {
    Invalid,
    Int64,
    Double,
    String,
    Image,
    MultiArray,
    Dictionary,
    Sequence,
    State,
}

/// Full typed Core ML feature value.
#[derive(Debug, Clone)]
pub enum FeatureValue {
    MultiArray(MLArray),
    Surface(SurfaceBuffer),
    Image(PixelBuffer),
    Int64(i64),
    Double(f64),
    String(String),
    Dictionary(FeatureDict),
    Sequence(FeatureSequence),
    Undefined(FeatureType),
}

/// Ordered map of feature names to typed values.
pub type FeatureMap = BTreeMap<String, FeatureValue>;

/// Shape constraint for a tensor input, output, or state buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeConstraint {
    Unconstrained,
    Fixed(Vec<usize>),
    Enumerated(Vec<Vec<usize>>),
    /// Per-dimension `(min, max)` where `None` means unbounded above.
    Ranges(Vec<(usize, Option<usize>)>),
}

impl ShapeConstraint {
    pub fn accepts(&self, shape: &[usize]) -> bool {
        match self {
            Self::Unconstrained => true,
            Self::Fixed(expected) => expected == shape,
            Self::Enumerated(allowed) => allowed.iter().any(|candidate| candidate == shape),
            Self::Ranges(ranges) => {
                ranges.len() == shape.len()
                    && shape.iter().zip(ranges).all(|(&dim, &(min, max))| {
                        dim >= min
                            && match max {
                                Some(upper) => dim <= upper,
                                None => true,
                            }
                    })
            }
        }
    }

    pub fn allows_static_backing(&self, shape: &[usize]) -> bool {
        if shape.is_empty() || shape.contains(&0) {
            return false;
        }
        match self {
            Self::Fixed(_) => true,
            // Core ML reports fixed-shape outputs as a single-element `Enumerated` constraint.
            Self::Enumerated(allowed) => allowed.len() == 1 && allowed[0] == shape,
            Self::Ranges(_) | Self::Unconstrained => false,
        }
    }
}

impl fmt::Display for ShapeConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unconstrained => f.write_str("any shape"),
            Self::Fixed(expected) => write!(f, "{expected:?}"),
            Self::Enumerated(allowed) => write!(f, "one of {allowed:?}"),
            Self::Ranges(ranges) => {
                f.write_str("[")?;
                for (index, &(min, max)) in ranges.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    match max {
                        Some(upper) => write!(f, "{min}..={upper}")?,
                        None => write!(f, "{min}..")?,
                    }
                }
                f.write_str("]")
            }
        }
    }
}

/// Complete tensor feature metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: MLDataType,
    pub shape: Vec<usize>,
    pub constraint: ShapeConstraint,
    pub optional: bool,
}

impl TensorInfo {
    pub fn accepts_shape(&self, shape: &[usize]) -> bool {
        self.constraint.accepts(shape)
    }
}

impl fmt::Display for TensorInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} {}", self.name, self.dtype, self.constraint)?;
        if self.optional {
            f.write_str(" (optional)")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageConstraint {
    pub width: usize,
    pub height: usize,
    pub pixel_format: PixelFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictionaryConstraint {
    pub key_type: FeatureType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceConstraint {
    pub value_type: FeatureType,
    pub min_count: usize,
    pub max_count: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateConstraint {
    pub buffer_shape: Vec<usize>,
    pub dtype: MLDataType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureKind {
    MultiArray(TensorInfo),
    Image(ImageConstraint),
    Dictionary(DictionaryConstraint),
    Sequence(SequenceConstraint),
    State(StateConstraint),
    Scalar(FeatureType),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureSpec {
    pub name: String,
    pub feature_type: FeatureType,
    pub optional: bool,
    pub kind: FeatureKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSpec {
    pub name: String,
    pub constraint: StateConstraint,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassLabel {
    String(String),
    Int64(i64),
}

/// Rich model metadata and feature descriptions.
#[derive(Debug, Clone, Default)]
pub struct ModelDescription {
    pub inputs: BTreeMap<String, FeatureSpec>,
    pub outputs: BTreeMap<String, FeatureSpec>,
    pub states: BTreeMap<String, StateSpec>,
    /// Left empty by `CoreMLModel::load_*` to avoid opening a second
    /// `MLModelAsset` during load; call `CoreMLModel::function_names` to query
    /// and cache lazily (macOS 15+).
    pub function_names: Vec<String>,
    pub predicted_feature_name: Option<String>,
    pub predicted_probabilities_name: Option<String>,
    pub class_labels: Vec<ClassLabel>,
    pub metadata: BTreeMap<String, String>,
    pub creator_defined_metadata: BTreeMap<String, String>,
    pub is_updatable: bool,
}

impl ModelDescription {
    pub fn creator_metadata(&self) -> &BTreeMap<String, String> {
        &self.creator_defined_metadata
    }

    pub fn input_tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        match self.inputs.get(name)?.kind {
            FeatureKind::MultiArray(ref info) => Some(info),
            _ => None,
        }
    }

    pub fn output_tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        match self.outputs.get(name)?.kind {
            FeatureKind::MultiArray(ref info) => Some(info),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_constraint_accepts_all_variants() {
        assert!(ShapeConstraint::Unconstrained.accepts(&[1, 2, 3]));
        let fixed = ShapeConstraint::Fixed(vec![1, 4]);
        assert!(fixed.accepts(&[1, 4]));
        assert!(!fixed.accepts(&[2, 4]));
        assert!(fixed.allows_static_backing(&[1, 4]));
        assert!(!fixed.allows_static_backing(&[]));

        let single_enum = ShapeConstraint::Enumerated(vec![vec![1, 4]]);
        assert!(single_enum.allows_static_backing(&[1, 4]));
        assert!(!single_enum.allows_static_backing(&[2, 4]));
        assert!(!single_enum.allows_static_backing(&[]));

        let enumerated = ShapeConstraint::Enumerated(vec![vec![1, 4], vec![4, 4]]);
        assert!(enumerated.accepts(&[1, 4]));
        assert!(enumerated.accepts(&[4, 4]));
        assert!(!enumerated.accepts(&[2, 4]));
        assert!(!enumerated.allows_static_backing(&[1, 4]));

        let ranges = ShapeConstraint::Ranges(vec![(1, Some(8)), (4, None)]);
        assert!(ranges.accepts(&[1, 4]));
        assert!(ranges.accepts(&[8, 1024]));
        assert!(!ranges.accepts(&[9, 4]));
        assert!(!ranges.accepts(&[4, 3]));
        assert_eq!(ranges.to_string(), "[1..=8, 4..]");
    }

    #[test]
    fn pixel_buffer_round_trips_compact_bgra_and_gray8() {
        let gray = vec![0_u8, 64, 128, 255, 10, 20, 30, 40, 50, 60, 70, 80];
        let pb = PixelBuffer::from_gray8(4, 3, &gray).unwrap();
        assert_eq!(pb.width(), 4);
        assert_eq!(pb.height(), 3);
        assert_eq!(pb.pixel_format(), PixelFormat::Gray8);
        assert_eq!(pb.to_vec_compact().unwrap(), gray);

        let bgra: Vec<u8> = (0..16).collect();
        let pb_bgra = PixelBuffer::from_bgra(2, 2, &bgra).unwrap();
        assert_eq!(pb_bgra.to_vec_compact().unwrap(), bgra);
        assert!(PixelBuffer::from_bgra(2, 2, &[0; 3]).is_err());
    }

    #[test]
    fn surface_buffer_round_trips_f16_and_i8() {
        if objc2::available!(macos = 12.0) {
            let mut sb = match SurfaceBuffer::new_f16(vec![1, 1, 2, 3]) {
                Ok(sb) => sb,
                // IOSurface allocation returns kCVReturnAllocationFailed (-6662) in restricted sandboxes.
                Err(err) if err.contains("-6662") => return,
                Err(err) => panic!("{err}"),
            };
            let values = [
                f16::from_f32(1.0),
                f16::from_f32(-2.0),
                f16::from_f32(3.5),
                f16::from_f32(4.0),
                f16::from_f32(5.0),
                f16::from_f32(6.25),
            ];
            sb.with_bytes_mut(|dst, stride| {
                for r in 0..2 {
                    for c in 0..3 {
                        let bits = values[r * 3 + c].to_bits().to_ne_bytes();
                        dst[r * stride + c * 2..r * stride + c * 2 + 2].copy_from_slice(&bits);
                    }
                }
            })
            .unwrap();
            let arr = sb.to_ml_array().unwrap().try_into_f16().unwrap();
            assert_eq!(arr.as_slice().unwrap(), &values);
        }

        if objc2::available!(macos = 26.0) {
            let mut sb = match SurfaceBuffer::new_i8(vec![1, 1, 2, 4]) {
                Ok(sb) => sb,
                Err(err) if err.contains("-6662") => return,
                Err(err) => panic!("{err}"),
            };
            let values = [1_i8, -2, 3, -4, 5, -6, 7, -8];
            sb.with_bytes_mut(|dst, stride| {
                for r in 0..2 {
                    for c in 0..4 {
                        dst[r * stride + c] = values[r * 4 + c] as u8;
                    }
                }
            })
            .unwrap();
            let arr = sb.to_ml_array().unwrap().try_into_i8().unwrap();
            assert_eq!(arr.as_slice().unwrap(), &values);
        }
    }
}
