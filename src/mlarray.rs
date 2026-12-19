use std::fmt;

use half::f16;
use ndarray::{Array, ArrayBase, Dim, IxDynImpl, OwnedRepr};
use thiserror::Error;

/// Element types supported natively by Core ML `MLMultiArray`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MLDataType {
    F64,
    F32,
    F16,
    I32,
    I8,
}

impl MLDataType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::I32 => "i32",
            Self::I8 => "i8",
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 => 2,
            Self::I8 => 1,
        }
    }

    /// Whether this scalar data type is supported on the running macOS version.
    pub fn is_available_on_current_os(self) -> bool {
        match self {
            Self::F64 | Self::F32 | Self::I32 => true,
            Self::F16 => objc2::available!(macos = 12.0),
            Self::I8 => objc2::available!(macos = 26.0),
        }
    }
}

impl fmt::Display for MLDataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone)]
pub enum MLArray {
    Float64Array(ArrayBase<OwnedRepr<f64>, Dim<IxDynImpl>>),
    Float32Array(ArrayBase<OwnedRepr<f32>, Dim<IxDynImpl>>),
    Float16Array(ArrayBase<OwnedRepr<f16>, Dim<IxDynImpl>>),
    Int32Array(ArrayBase<OwnedRepr<i32>, Dim<IxDynImpl>>),
    Int8Array(ArrayBase<OwnedRepr<i8>, Dim<IxDynImpl>>),
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("MLArray type mismatch: expected {expected}, found {actual}")]
pub struct MLArrayTypeError {
    pub expected: MLDataType,
    pub actual: MLDataType,
}

impl MLArray {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Float64Array(a) => a.shape(),
            Self::Float32Array(a) => a.shape(),
            Self::Float16Array(a) => a.shape(),
            Self::Int32Array(a) => a.shape(),
            Self::Int8Array(a) => a.shape(),
        }
    }

    pub fn dtype(&self) -> MLDataType {
        match self {
            Self::Float64Array(_) => MLDataType::F64,
            Self::Float32Array(_) => MLDataType::F32,
            Self::Float16Array(_) => MLDataType::F16,
            Self::Int32Array(_) => MLDataType::I32,
            Self::Int8Array(_) => MLDataType::I8,
        }
    }

    pub fn dtype_name(&self) -> &'static str {
        self.dtype().as_str()
    }

    pub fn try_extract_to_tensor<T: MLType>(
        self,
    ) -> Result<Array<T, Dim<IxDynImpl>>, MLArrayTypeError> {
        T::from_ml_array(self)
    }

    pub fn try_into_f64(self) -> Result<Array<f64, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_f32(self) -> Result<Array<f32, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_f16(self) -> Result<Array<f16, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_i32(self) -> Result<Array<i32, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_i8(self) -> Result<Array<i8, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    /// Returns an owned `f32` tensor by cloning `f32` values or explicitly
    /// widening `f16` values (zero `transmute`). Returns `Err` for other types.
    pub fn to_f32_array(&self) -> Result<Array<f32, Dim<IxDynImpl>>, MLArrayTypeError> {
        match self {
            Self::Float32Array(array) => Ok(array.clone()),
            Self::Float16Array(array) => Ok(array.mapv(f32::from)),
            other => Err(MLArrayTypeError {
                expected: MLDataType::F32,
                actual: other.dtype(),
            }),
        }
    }

    /// Consumes `self`, returning `f32` without copying when already `f32` or
    /// explicitly widening `f16` to `f32`.
    pub fn into_f32_widening(self) -> Result<Array<f32, Dim<IxDynImpl>>, MLArrayTypeError> {
        match self {
            Self::Float32Array(array) => Ok(array),
            Self::Float16Array(array) => Ok(array.mapv(f32::from)),
            other => Err(MLArrayTypeError {
                expected: MLDataType::F32,
                actual: other.dtype(),
            }),
        }
    }
}

pub fn mean_absolute_error_bytes<
    T: core::ops::Sub<Output = T>
        + PartialOrd
        + Copy
        + core::ops::Add<Output = T>
        + num::cast::AsPrimitive<f64>
        + bytemuck::Pod
        + core::fmt::Debug,
>(
    lhs: &[u8],
    rhs: &[u8],
) -> f64 {
    let lhs = bytemuck::cast_slice(lhs);
    let rhs = bytemuck::cast_slice(rhs);

    assert_eq!(lhs.len(), rhs.len(), "lhs and rhs have different lengths");
    mean_absolute_error::<T>(lhs, rhs)
}

pub fn mean_absolute_error<
    T: core::ops::Sub<Output = T>
        + PartialOrd
        + Copy
        + core::ops::Add<Output = T>
        + num::cast::AsPrimitive<f64>,
>(
    lhs: impl AsRef<[T]>,
    rhs: impl AsRef<[T]>,
) -> f64 {
    let lhs = lhs.as_ref();
    let rhs = rhs.as_ref();
    assert_eq!(lhs.len(), rhs.len(), "lhs and rhs have different lengths");
    if lhs.is_empty() {
        return 0.0;
    }
    let (sum, count) = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&l, &r)| if l > r { l - r } else { r - l })
        .fold((0f64, 0usize), |(acc, count), x| (acc + x.as_(), count + 1));
    sum / count as f64
}

mod sealed {
    pub trait Sealed {}
}

pub trait MLType: sealed::Sealed + 'static {
    const DATA_TYPE: MLDataType;

    #[doc(hidden)]
    fn into_ml_array(value: ArrayBase<OwnedRepr<Self>, Dim<IxDynImpl>>) -> MLArray
    where
        Self: Sized;

    #[doc(hidden)]
    fn from_ml_array(value: MLArray) -> Result<Array<Self, Dim<IxDynImpl>>, MLArrayTypeError>
    where
        Self: Sized;
}

macro_rules! impl_ml_type {
    ($ty:ty, $dtype:expr, $variant:ident) => {
        impl sealed::Sealed for $ty {}

        impl MLType for $ty {
            const DATA_TYPE: MLDataType = $dtype;

            fn into_ml_array(value: ArrayBase<OwnedRepr<Self>, Dim<IxDynImpl>>) -> MLArray {
                MLArray::$variant(value)
            }

            fn from_ml_array(
                value: MLArray,
            ) -> Result<Array<Self, Dim<IxDynImpl>>, MLArrayTypeError> {
                match value {
                    MLArray::$variant(array) => Ok(array),
                    other => Err(MLArrayTypeError {
                        expected: $dtype,
                        actual: other.dtype(),
                    }),
                }
            }
        }
    };
}

impl_ml_type!(f64, MLDataType::F64, Float64Array);
impl_ml_type!(f32, MLDataType::F32, Float32Array);
impl_ml_type!(half::f16, MLDataType::F16, Float16Array);
impl_ml_type!(i32, MLDataType::I32, Int32Array);
impl_ml_type!(i8, MLDataType::I8, Int8Array);

impl<T: MLType> From<ArrayBase<OwnedRepr<T>, Dim<IxDynImpl>>> for MLArray {
    fn from(value: ArrayBase<OwnedRepr<T>, Dim<IxDynImpl>>) -> Self {
        T::into_ml_array(value)
    }
}

impl<T: MLType> TryFrom<MLArray> for Array<T, Dim<IxDynImpl>> {
    type Error = MLArrayTypeError;

    fn try_from(value: MLArray) -> Result<Self, Self::Error> {
        value.try_extract_to_tensor()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_extract_matches_and_rejects_mismatch() {
        let input = Array::from_vec(vec![1.0_f32, 2.0, 3.0]).into_dyn();
        let ml = MLArray::from(input);
        assert_eq!(ml.dtype(), MLDataType::F32);
        let extracted = ml.try_into_f32().unwrap();
        assert_eq!(extracted.as_slice().unwrap(), &[1.0, 2.0, 3.0]);

        let mismatch = MLArray::from(Array::from_vec(vec![1_i32, 2]).into_dyn());
        let err = mismatch.try_extract_to_tensor::<f32>().unwrap_err();
        assert_eq!(
            err,
            MLArrayTypeError {
                expected: MLDataType::F32,
                actual: MLDataType::I32,
            }
        );

        let f64_arr = MLArray::from(Array::from_vec(vec![1.5_f64]).into_dyn());
        assert_eq!(f64_arr.try_into_f64().unwrap().as_slice().unwrap(), &[1.5]);

        let i8_arr = MLArray::from(Array::from_vec(vec![-3_i8, 7]).into_dyn());
        assert_eq!(i8_arr.try_into_i8().unwrap().as_slice().unwrap(), &[-3, 7]);
    }

    #[test]
    fn f16_widening_is_explicit_and_exact() {
        let h = MLArray::from(
            Array::from_vec(vec![f16::from_f32(1.5), f16::from_f32(-2.25)]).into_dyn(),
        );
        assert_eq!(h.to_f32_array().unwrap().as_slice().unwrap(), &[1.5, -2.25]);
        assert!(h.clone().try_into_f32().is_err());
        assert_eq!(
            h.into_f32_widening().unwrap().as_slice().unwrap(),
            &[1.5, -2.25]
        );
        assert!(MLArray::from(Array::from_vec(vec![1_i32]).into_dyn())
            .into_f32_widening()
            .is_err());
    }

    #[test]
    fn mae_handles_empty_and_valid_slices() {
        assert_eq!(mean_absolute_error::<f32>([], []), 0.0);
        assert_eq!(mean_absolute_error([1.0_f32, 3.0], [2.0, 1.0]), 1.5);
    }

    #[test]
    #[should_panic(expected = "lhs and rhs have different lengths")]
    fn mae_panics_on_mismatched_lengths() {
        let _ = mean_absolute_error([1.0_f32, 2.0], [1.0]);
    }

    #[test]
    fn ml_data_type_byte_sizes_match() {
        assert_eq!(MLDataType::F64.byte_size(), 8);
        assert_eq!(MLDataType::F32.byte_size(), 4);
        assert_eq!(MLDataType::I32.byte_size(), 4);
        assert_eq!(MLDataType::F16.byte_size(), 2);
        assert_eq!(MLDataType::I8.byte_size(), 1);
    }
}
