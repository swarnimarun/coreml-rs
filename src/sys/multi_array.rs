use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use block2::RcBlock;
use half::f16;
use ndarray::{Array, Dim, IxDynImpl};
#[cfg(test)]
use ndarray::{ArrayViewD, IxDyn, ShapeBuilder};
use objc2::rc::Retained;
use objc2::AnyThread;
use objc2_core_ml::{MLMultiArray, MLMultiArrayDataType};
use objc2_foundation::{NSArray, NSNumber};

use crate::error::NativeCoreMLError;
use crate::mlarray::{MLArray, MLDataType};
use crate::sys::error::error_from_nserror;

pub(crate) fn to_ns_data_type(dtype: MLDataType) -> MLMultiArrayDataType {
    match dtype {
        MLDataType::F64 => MLMultiArrayDataType::Float64,
        MLDataType::F32 => MLMultiArrayDataType::Float32,
        MLDataType::F16 => MLMultiArrayDataType::Float16,
        MLDataType::I32 => MLMultiArrayDataType::Int32,
        MLDataType::I8 => MLMultiArrayDataType::Int8,
    }
}

pub(crate) fn from_ns_data_type(dtype: MLMultiArrayDataType) -> Option<MLDataType> {
    match dtype {
        MLMultiArrayDataType::Float64 => Some(MLDataType::F64),
        MLMultiArrayDataType::Float32 => Some(MLDataType::F32),
        MLMultiArrayDataType::Float16 => Some(MLDataType::F16),
        MLMultiArrayDataType::Int32 => Some(MLDataType::I32),
        MLMultiArrayDataType::Int8 => Some(MLDataType::I8),
        _ => None,
    }
}

pub(crate) fn checked_product(dims: &[usize]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("shape {dims:?} element count overflows usize"))
    })
}

pub(crate) fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, String> {
    let mut strides = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1]
            .checked_mul(shape[index + 1])
            .ok_or_else(|| format!("strides for shape {shape:?} overflow usize"))?;
    }
    Ok(strides)
}

pub(crate) fn is_dense_row_major(shape: &[usize], strides: &[usize]) -> Result<bool, String> {
    if shape.len() != strides.len() {
        return Ok(false);
    }
    let mut expected = 1usize;
    for index in (0..shape.len()).rev() {
        let dim = shape[index];
        if dim > 1 && strides[index] != expected {
            return Ok(false);
        }
        expected = expected
            .checked_mul(dim)
            .ok_or_else(|| format!("strides for shape {shape:?} overflow usize"))?;
    }
    Ok(true)
}

fn nsarray_matches_shape(array: &NSArray<NSNumber>, expected: &[usize]) -> bool {
    if array.len() != expected.len() {
        return false;
    }
    (0..expected.len()).all(|index| {
        usize::try_from(array.objectAtIndex(index).longLongValue()).ok() == Some(expected[index])
    })
}

fn nsarray_is_dense_row_major(shape: &[usize], strides: &NSArray<NSNumber>) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for index in (0..shape.len()).rev() {
        let Ok(stride) = usize::try_from(strides.objectAtIndex(index).longLongValue()) else {
            return false;
        };
        let dim = shape[index];
        if dim > 1 && stride != expected {
            return false;
        }
        let Some(next) = expected.checked_mul(dim) else {
            return false;
        };
        expected = next;
    }
    true
}

pub(crate) fn numbers_to_nsarray(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = values
        .iter()
        .map(|&value| NSNumber::new_usize(value))
        .collect();
    let refs: Vec<&NSNumber> = numbers.iter().map(|number| &**number).collect();
    NSArray::from_slice(&refs)
}

pub(crate) fn nsarray_to_shape(array: &NSArray<NSNumber>) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(array.len());
    for index in 0..array.len() {
        let value = array.objectAtIndex(index).longLongValue();
        let dim = usize::try_from(value)
            .map_err(|_| format!("negative or out-of-range dimension {value} at axis {index}"))?;
        out.push(dim);
    }
    Ok(out)
}

pub(crate) fn into_contiguous_vec<T: Clone>(array: Array<T, Dim<IxDynImpl>>) -> Vec<T> {
    let len = array.len();
    let array = if array.is_standard_layout() {
        array
    } else {
        array.as_standard_layout().into_owned()
    };
    let (mut data, offset) = array.into_raw_vec_and_offset();
    match offset {
        None | Some(0) => {
            data.truncate(len);
            data
        }
        Some(start) => data[start..start + len].to_vec(),
    }
}

/// Creates an `MLMultiArray` owning a contiguous `Vec<T>` via a mutex-guarded
/// deallocator so the allocation is freed exactly once even if Core ML invokes
/// or skips the deallocator on error.
pub(crate) fn multi_array_from_vec<T: Send + 'static>(
    shape: &[usize],
    mut data: Vec<T>,
    dtype: MLDataType,
) -> Result<Retained<MLMultiArray>, String> {
    if !dtype.is_available_on_current_os() {
        return Err(format!(
            "MLMultiArray data type '{dtype}' is not available on this macOS version"
        ));
    }
    let count = checked_product(shape)?;
    if count > data.len() {
        return Err(format!(
            "tensor needs {count} elements for shape {shape:?}, got {}",
            data.len()
        ));
    }
    let ptr = data.as_mut_ptr();
    let Some(data_ptr) = NonNull::new(ptr.cast()) else {
        return Err("null tensor buffer pointer".to_string());
    };
    let ns_shape = numbers_to_nsarray(shape);
    let ns_strides = numbers_to_nsarray(&row_major_strides(shape)?);
    let holder = Arc::new(Mutex::new(Some(data)));
    let dealloc_holder = Arc::clone(&holder);
    let deallocator = RcBlock::new(move |_ptr: NonNull<std::ffi::c_void>| {
        if let Ok(mut guard) = dealloc_holder.lock() {
            guard.take();
        }
    });
    match unsafe {
        MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
            MLMultiArray::alloc(),
            data_ptr,
            &ns_shape,
            to_ns_data_type(dtype),
            &ns_strides,
            Some(&deallocator),
        )
    } {
        Ok(array) => Ok(array),
        Err(err) => {
            if let Ok(mut guard) = holder.lock() {
                guard.take();
            }
            Err(error_from_nserror(&err).to_string())
        }
    }
}

pub(crate) fn ml_array_to_ns(array: &MLArray) -> Result<Retained<MLMultiArray>, String> {
    match array {
        MLArray::Float64Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F64)
        }
        MLArray::Float32Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F32)
        }
        MLArray::Float16Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F16)
        }
        MLArray::Int32Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::I32)
        }
        MLArray::Int8Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::I8)
        }
    }
}

/// Converts an owned `MLArray` into an `MLMultiArray`, moving its backing
/// `Vec<T>` without copying when the tensor is standard-layout with offset 0.
pub(crate) fn ml_array_into_ns(array: MLArray) -> Result<Retained<MLMultiArray>, String> {
    match array {
        MLArray::Float64Array(a) => {
            let shape = a.shape().to_vec();
            multi_array_from_vec(&shape, into_contiguous_vec(a), MLDataType::F64)
        }
        MLArray::Float32Array(a) => {
            let shape = a.shape().to_vec();
            multi_array_from_vec(&shape, into_contiguous_vec(a), MLDataType::F32)
        }
        MLArray::Float16Array(a) => {
            let shape = a.shape().to_vec();
            multi_array_from_vec(&shape, into_contiguous_vec(a), MLDataType::F16)
        }
        MLArray::Int32Array(a) => {
            let shape = a.shape().to_vec();
            multi_array_from_vec(&shape, into_contiguous_vec(a), MLDataType::I32)
        }
        MLArray::Int8Array(a) => {
            let shape = a.shape().to_vec();
            multi_array_from_vec(&shape, into_contiguous_vec(a), MLDataType::I8)
        }
    }
}

/// Creates an `MLMultiArray` borrowing `array`'s contiguous buffer without
/// cloning when `array` is in standard row-major layout (falling back to a
/// contiguous copy only for non-contiguous/strided inputs).
///
/// # Safety
///
/// The caller must guarantee that `array` remains alive and unmutated for the
/// entire lifetime of the returned `MLMultiArray` and any Objective-C object
/// retaining it, and that Core ML only reads from it synchronously (never pass
/// the result to an async `completionHandler` prediction).
pub(crate) unsafe fn ml_array_to_ns_borrowed(
    array: &MLArray,
) -> Result<Retained<MLMultiArray>, String> {
    match array {
        MLArray::Float64Array(a) => array_to_ns_borrowed(a, MLDataType::F64),
        MLArray::Float32Array(a) => array_to_ns_borrowed(a, MLDataType::F32),
        MLArray::Float16Array(a) => array_to_ns_borrowed(a, MLDataType::F16),
        MLArray::Int32Array(a) => array_to_ns_borrowed(a, MLDataType::I32),
        MLArray::Int8Array(a) => array_to_ns_borrowed(a, MLDataType::I8),
    }
}

unsafe fn array_to_ns_borrowed<T: Clone + Send + 'static>(
    array: &Array<T, Dim<IxDynImpl>>,
    dtype: MLDataType,
) -> Result<Retained<MLMultiArray>, String> {
    if let Some(slice) = array.as_slice() {
        let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut().cast::<std::ffi::c_void>()) else {
            return Err("null tensor buffer pointer".to_string());
        };
        return multi_array_borrowed(ptr, array.shape(), dtype).map_err(|err| err.to_string());
    }
    multi_array_from_vec(array.shape(), into_contiguous_vec(array.clone()), dtype)
}

/// Creates a borrowed `MLMultiArray` backed by caller-owned storage (e.g.
/// `PageAlignedBuffer` or a borrowed input slice). The caller must ensure the
/// `MLMultiArray` is dropped before the backing buffer is freed or mutated.
///
/// # Safety
///
/// `ptr` must remain valid and uniquely addressable for at least
/// `product(shape) * dtype.byte_size()` bytes for the lifetime of the returned
/// `MLMultiArray`.
pub(crate) unsafe fn multi_array_borrowed(
    ptr: NonNull<std::ffi::c_void>,
    shape: &[usize],
    dtype: MLDataType,
) -> Result<Retained<MLMultiArray>, Box<NativeCoreMLError>> {
    if !dtype.is_available_on_current_os() {
        return Err(Box::new(NativeCoreMLError::bridge(&format!(
            "MLMultiArray data type '{dtype}' is not available on this macOS version"
        ))));
    }
    let strides = row_major_strides(shape).map_err(|e| Box::new(NativeCoreMLError::bridge(&e)))?;
    let ns_shape = numbers_to_nsarray(shape);
    let ns_strides = numbers_to_nsarray(&strides);
    // `deallocator` is nullable in `MLMultiArray.h:152`; passing `None` avoids
    // allocating a no-op block on every borrowed tensor.
    MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
        MLMultiArray::alloc(),
        ptr,
        &ns_shape,
        to_ns_data_type(dtype),
        &ns_strides,
        None,
    )
    .map_err(|err| Box::new(error_from_nserror(&err)))
}

/// Verifies inside `getBytesWithHandler:` that Core ML actually wrote densely
/// into the caller's backing pointer instead of reallocating or padding it.
pub(crate) fn verify_backing(
    array: &MLMultiArray,
    expected_ptr: *const std::ffi::c_void,
    expected_shape: &[usize],
    expected_dtype: MLDataType,
) -> bool {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return false;
    }
    let raw_shape = unsafe { array.shape() };
    if !nsarray_matches_shape(&raw_shape, expected_shape) {
        return false;
    }
    let raw_strides = unsafe { array.strides() };
    if !nsarray_is_dense_row_major(expected_shape, &raw_strides) {
        return false;
    }
    let Ok(count) = checked_product(expected_shape) else {
        return false;
    };
    let Some(expected_bytes) = count.checked_mul(expected_dtype.byte_size()) else {
        return false;
    };
    let ok = std::cell::Cell::new(false);
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        if let Ok(available_bytes) = usize::try_from(size) {
            if std::ptr::eq(ptr.as_ptr(), expected_ptr) && available_bytes >= expected_bytes {
                ok.set(true);
            }
        }
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    ok.get()
}

/// Invokes `f` with a zero-copy `ArrayViewD<'_, T>` inside `getBytesWithHandler:`
/// (`NS_NOESCAPE`) using the array's runtime shape and strides (supporting both
/// dense row-major and strided layouts). Returns `Err` on dtype mismatch,
/// misalignment, rank mismatch, overflow, or undersized buffer.
#[cfg(test)]
pub(crate) fn with_array_view<T: Copy + 'static, R>(
    array: &MLMultiArray,
    expected_dtype: MLDataType,
    f: impl FnOnce(ArrayViewD<'_, T>) -> R,
) -> Result<R, String> {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return Err(format!(
            "output dtype mismatch: expected {expected_dtype}, got {actual_type:?}"
        ));
    }
    let raw_shape = unsafe { array.shape() };
    let shape = nsarray_to_shape(&raw_shape)?;
    let raw_strides = unsafe { array.strides() };
    let strides = nsarray_to_shape(&raw_strides)?;
    if shape.len() != strides.len() {
        return Err(format!(
            "output rank mismatch: shape {shape:?} vs strides {strides:?}"
        ));
    }
    let count = checked_product(&shape)?;
    let f_cell = std::cell::RefCell::new(Some(f));
    let out = std::cell::RefCell::new(None);
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        let result = (|| -> Result<R, String> {
            let bytes = usize::try_from(size)
                .map_err(|_| format!("negative output byte length {size}"))?;
            let elem_size = std::mem::size_of::<T>();
            let available_elems = bytes / elem_size;
            if count > 0 {
                let max_offset = shape
                    .iter()
                    .zip(&strides)
                    .try_fold(0usize, |acc, (&dim, &stride)| {
                        let term = (dim - 1)
                            .checked_mul(stride)
                            .ok_or_else(|| "strided offset overflows usize".to_string())?;
                        acc.checked_add(term)
                            .ok_or_else(|| "strided offset overflows usize".to_string())
                    })?;
                let required = max_offset
                    .checked_add(1)
                    .ok_or_else(|| "required element count overflows usize".to_string())?;
                if available_elems < required {
                    return Err(format!(
                        "output buffer too small: need {required} elements, got {available_elems}"
                    ));
                }
            }
            if (ptr.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
                return Err("output buffer is not aligned for requested element type".to_string());
            }
            let slice = unsafe {
                std::slice::from_raw_parts(ptr.as_ptr().cast::<T>(), available_elems)
            };
            let view = ArrayViewD::from_shape(IxDyn(&shape).strides(IxDyn(&strides)), slice)
                .map_err(|err| format!("failed to build strided ArrayViewD: {err}"))?;
            let func = f_cell
                .borrow_mut()
                .take()
                .ok_or_else(|| "getBytesWithHandler invoked multiple times".to_string())?;
            Ok(func(view))
        })();
        *out.borrow_mut() = Some(result);
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    out.into_inner()
        .ok_or_else(|| "getBytesWithHandler did not invoke handler".to_string())?
}

/// Copies elements out of a potentially strided buffer into contiguous row-major order.
///
/// # Safety
///
/// `base` must be valid to read up to `available_elems` elements of type `T`.
pub(crate) unsafe fn copy_strided_elements<T: Copy>(
    base: *const T,
    available_elems: usize,
    shape: &[usize],
    strides: &[usize],
    count: usize,
) -> Result<Vec<T>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let max_offset = shape
        .iter()
        .zip(strides)
        .try_fold(0usize, |acc, (&dim, &stride)| {
            let term = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| "strided offset overflows usize".to_string())?;
            acc.checked_add(term)
                .ok_or_else(|| "strided offset overflows usize".to_string())
        })?;
    let required_elems = max_offset
        .checked_add(1)
        .ok_or_else(|| "required element count overflows usize".to_string())?;
    if available_elems < required_elems {
        return Err(format!(
            "output buffer too small: need {required_elems} elements, got {available_elems}"
        ));
    }

    let aligned = (base as usize) % std::mem::align_of::<T>() == 0;
    if is_dense_row_major(shape, strides)? {
        if aligned {
            return Ok(std::slice::from_raw_parts(base, count).to_vec());
        }
        let mut dst = Vec::with_capacity(count);
        for index in 0..count {
            dst.push(std::ptr::read_unaligned(base.add(index)));
        }
        return Ok(dst);
    }

    let mut dst = Vec::with_capacity(count);
    let rank = shape.len();
    if aligned && rank >= 1 && strides[rank - 1] == 1 {
        let row_len = shape[rank - 1];
        let num_rows = count / row_len;
        let mut coord = vec![0usize; rank - 1];
        for _ in 0..num_rows {
            let mut row_offset = 0usize;
            for d in 0..(rank - 1) {
                row_offset += coord[d] * strides[d];
            }
            dst.extend_from_slice(std::slice::from_raw_parts(base.add(row_offset), row_len));
            for d in (0..(rank - 1)).rev() {
                coord[d] += 1;
                if coord[d] < shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        return Ok(dst);
    }

    let mut coord = vec![0usize; rank];
    for _ in 0..count {
        let mut offset = 0usize;
        for d in 0..rank {
            offset += coord[d] * strides[d];
        }
        let value = if aligned {
            *base.add(offset)
        } else {
            std::ptr::read_unaligned(base.add(offset))
        };
        dst.push(value);
        for d in (0..rank).rev() {
            coord[d] += 1;
            if coord[d] < shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(dst)
}

pub(crate) fn copy_ml_array(array: &MLMultiArray) -> Result<MLArray, String> {
    let raw_type = unsafe { array.dataType() };
    let dtype = from_ns_data_type(raw_type)
        .ok_or_else(|| format!("unsupported MLMultiArrayDataType: {raw_type:?}"))?;
    match dtype {
        MLDataType::F64 => {
            let (shape, data) = copy_typed::<f64>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float64Array)
                .map_err(|err| err.to_string())
        }
        MLDataType::F32 => {
            let (shape, data) = copy_typed::<f32>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float32Array)
                .map_err(|err| err.to_string())
        }
        MLDataType::F16 => {
            let (shape, data) = copy_typed::<f16>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float16Array)
                .map_err(|err| err.to_string())
        }
        MLDataType::I32 => {
            let (shape, data) = copy_typed::<i32>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Int32Array)
                .map_err(|err| err.to_string())
        }
        MLDataType::I8 => {
            let (shape, data) = copy_typed::<i8>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Int8Array)
                .map_err(|err| err.to_string())
        }
    }
}

pub(crate) fn copy_typed<T: Copy + 'static>(
    array: &MLMultiArray,
    expected_dtype: MLDataType,
) -> Result<(Vec<usize>, Vec<T>), String> {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return Err(format!(
            "output dtype mismatch: expected {expected_dtype}, got {actual_type:?}"
        ));
    }
    let raw_shape = unsafe { array.shape() };
    let shape = nsarray_to_shape(&raw_shape)?;
    let raw_strides = unsafe { array.strides() };
    let strides = nsarray_to_shape(&raw_strides)?;
    if shape.len() != strides.len() {
        return Err(format!(
            "output rank mismatch: shape {shape:?} vs strides {strides:?}"
        ));
    }
    let count = checked_product(&shape)?;
    if count == 0 {
        return Ok((shape, Vec::new()));
    }
    let result: std::cell::RefCell<Option<Result<Vec<T>, String>>> = std::cell::RefCell::new(None);
    let shape_ref = &shape;
    let strides_ref = &strides;
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        let parsed = usize::try_from(size)
            .map_err(|_| format!("negative output byte length {size}"))
            .and_then(|bytes| {
                let available_elems = bytes / std::mem::size_of::<T>();
                unsafe {
                    copy_strided_elements(
                        ptr.as_ptr().cast::<T>(),
                        available_elems,
                        shape_ref,
                        strides_ref,
                        count,
                    )
                }
            });
        *result.borrow_mut() = Some(parsed);
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    let data = result
        .into_inner()
        .ok_or_else(|| "getBytesWithHandler did not invoke handler".to_string())??;
    Ok((shape, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_dense_row_major_handles_dense_singleton_strided_and_errors() {
        assert_eq!(is_dense_row_major(&[2, 3, 4], &[12, 4, 1]), Ok(true));
        assert_eq!(is_dense_row_major(&[2, 1, 3], &[3, 99, 1]), Ok(true));
        assert_eq!(is_dense_row_major(&[], &[]), Ok(true));
        assert_eq!(is_dense_row_major(&[2, 3], &[4, 1]), Ok(false));
        assert_eq!(is_dense_row_major(&[2, 3], &[1, 2]), Ok(false));
        assert_eq!(is_dense_row_major(&[2, 3], &[3]), Ok(false));
        assert!(is_dense_row_major(&[usize::MAX, 2], &[2, 1]).is_err());
    }

    #[test]
    fn copy_strided_elements_row_memcpy_and_non_unit_inner_stride() {
        // 2x3 tensor with row stride 5 (padded inner rows, stride[last] == 1).
        let buf = [1_f32, 2.0, 3.0, -1.0, -1.0, 4.0, 5.0, 6.0, -1.0, -1.0];
        let copied = unsafe { copy_strided_elements(buf.as_ptr(), buf.len(), &[2, 3], &[5, 1], 6) }
            .unwrap();
        assert_eq!(copied, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // Unaligned pointer with inner stride 1 falls back to read_unaligned safely.
        let mut raw = vec![0_u8; buf.len() * 4 + 2];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr().cast::<u8>(),
                raw.as_mut_ptr().add(2),
                buf.len() * 4,
            );
            let unaligned = copy_strided_elements(
                raw.as_ptr().add(2).cast::<f32>(),
                buf.len(),
                &[2, 3],
                &[5, 1],
                6,
            )
            .unwrap();
            assert_eq!(unaligned, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }

        // Non-unit inner stride (transposed 3x2 view into the same 2x5 buffer).
        let col = unsafe { copy_strided_elements(buf.as_ptr(), buf.len(), &[3, 2], &[1, 5], 6) }
            .unwrap();
        assert_eq!(col, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn ml_array_into_and_borrowed_preserve_data_and_avoid_copy() {
        let data = vec![10_f32, 20.0, 30.0, 40.0];
        let expected_ptr = data.as_ptr();
        let arr = MLArray::from(Array::from_shape_vec(vec![2, 2], data).unwrap());

        let borrowed = unsafe { ml_array_to_ns_borrowed(&arr) }.unwrap();
        let got_ptr = std::cell::Cell::new(std::ptr::null::<std::ffi::c_void>());
        let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, _size: isize| {
            got_ptr.set(ptr.as_ptr());
        });
        unsafe { borrowed.getBytesWithHandler(&block) };
        assert_eq!(got_ptr.get(), expected_ptr.cast());
        drop(block);
        drop(borrowed);

        let moved = ml_array_into_ns(arr).unwrap();
        let moved_ptr = std::cell::Cell::new(std::ptr::null::<std::ffi::c_void>());
        let block2 = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, _size: isize| {
            moved_ptr.set(ptr.as_ptr());
        });
        unsafe { moved.getBytesWithHandler(&block2) };
        assert_eq!(moved_ptr.get(), expected_ptr.cast());
        assert!(copy_ml_array(&moved)
            .unwrap()
            .try_into_f32()
            .unwrap()
            .as_slice()
            .unwrap()
            == [10.0, 20.0, 30.0, 40.0]);
        drop(block2);
        // Hard error must not double-invoke handler or succeed on dtype mismatch.
        assert!(with_array_view::<i32, _>(&moved, MLDataType::I32, |_| ()).is_err());
    }
}
