use ndarray::{concatenate, Array, Axis, Dim, IxDynImpl, Slice};

use crate::error::CoreMLError;
use crate::mlarray::{MLArray, MLDataType};
use crate::options::{BatchErrorPolicy, PredictOptions};
use crate::sys::model::{predict_batch_borrowed, OutputMeta};
use crate::types::{FeatureKind, FeatureMap, FeatureValue, ModelDescription, ShapeConstraint};
use objc2_core_ml::MLModel;

/// Lazy source of batch items consumed by the custom Objective-C `MLBatchProvider`.
///
/// Implementations must be `Send + Sync` because Core ML may invoke
/// `-[MLBatchProvider featuresAtIndex:]` concurrently through `&self`.
pub trait BatchDataSource: Send + Sync {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn item(&self, index: usize) -> Result<FeatureMap, CoreMLError>;
}

pub(crate) fn run_batch_with_policy(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    description: &ModelDescription,
    items: &[FeatureMap],
    opts: &PredictOptions,
) -> Result<Vec<FeatureMap>, CoreMLError> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let chunk_size = opts
        .max_batch_size
        .filter(|&n| n > 0)
        .unwrap_or(items.len());
    let mut all_outputs = Vec::with_capacity(items.len());
    for chunk in items.chunks(chunk_size) {
        if opts.prefer_stacked_batch {
            if let Some(stacked_res) =
                try_stacked_predict(model, model_id, output_meta, description, chunk, opts)
            {
                match stacked_res {
                    Ok(mut out) => {
                        all_outputs.append(&mut out);
                        continue;
                    }
                    Err(err) if opts.batch_error_policy == BatchErrorPolicy::FailFast => {
                        return Err(err);
                    }
                    Err(err) => {
                        // Do not re-run the entire failing chunk a second time via
                        // `execute_chunk`; recover directly via per-item or bisected calls.
                        let mut recovered =
                            recover_failed_chunk(model, chunk, err, opts.batch_error_policy)?
                                .into_iter()
                                .collect::<Result<Vec<_>, _>>()?;
                        all_outputs.append(&mut recovered);
                        continue;
                    }
                }
            }
        }
        let mut chunk_out = execute_chunk(model, chunk, opts.batch_error_policy)?;
        all_outputs.append(&mut chunk_out);
    }
    Ok(all_outputs)
}

pub(crate) fn run_batch_partial(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    description: &ModelDescription,
    items: &[FeatureMap],
    opts: &PredictOptions,
) -> Vec<Result<FeatureMap, CoreMLError>> {
    if items.is_empty() {
        return Vec::new();
    }
    let chunk_size = opts
        .max_batch_size
        .filter(|&n| n > 0)
        .unwrap_or(items.len());
    let mut results = Vec::with_capacity(items.len());
    for chunk in items.chunks(chunk_size) {
        if opts.prefer_stacked_batch {
            if let Some(stacked_res) =
                try_stacked_predict(model, model_id, output_meta, description, chunk, opts)
            {
                match stacked_res {
                    Ok(outputs) => {
                        results.extend(outputs.into_iter().map(Ok));
                        continue;
                    }
                    Err(err) => {
                        if opts.batch_error_policy == BatchErrorPolicy::FailFast {
                            results.push(Err(err));
                            return results;
                        }
                        results.extend(recover_failed_chunk_partial(
                            model,
                            chunk,
                            err,
                            opts.batch_error_policy,
                        ));
                        continue;
                    }
                }
            }
        }
        match run_native_chunk(model, chunk) {
            Ok(outputs) => {
                for out in outputs {
                    results.push(Ok(out));
                }
            }
            Err(err) => {
                if opts.batch_error_policy == BatchErrorPolicy::FailFast {
                    results.push(Err(err));
                    return results;
                }
                results.extend(recover_failed_chunk_partial(
                    model,
                    chunk,
                    err,
                    opts.batch_error_policy,
                ));
            }
        }
    }
    results
}

fn execute_chunk(
    model: &MLModel,
    chunk: &[FeatureMap],
    policy: BatchErrorPolicy,
) -> Result<Vec<FeatureMap>, CoreMLError> {
    match run_native_chunk(model, chunk) {
        Ok(out) => Ok(out),
        Err(err) => match policy {
            BatchErrorPolicy::FailFast => Err(err),
            BatchErrorPolicy::RetryIndividually | BatchErrorPolicy::ChunkAndRetry => {
                recover_failed_chunk(model, chunk, err, policy)?
                    .into_iter()
                    .collect()
            }
        },
    }
}

fn recover_failed_chunk(
    model: &MLModel,
    chunk: &[FeatureMap],
    chunk_err: CoreMLError,
    policy: BatchErrorPolicy,
) -> Result<Vec<Result<FeatureMap, CoreMLError>>, CoreMLError> {
    Ok(recover_failed_chunk_partial(
        model, chunk, chunk_err, policy,
    ))
}

fn recover_failed_chunk_partial(
    model: &MLModel,
    chunk: &[FeatureMap],
    chunk_err: CoreMLError,
    policy: BatchErrorPolicy,
) -> Vec<Result<FeatureMap, CoreMLError>> {
    let mut partials = Vec::with_capacity(chunk.len());
    match policy {
        BatchErrorPolicy::FailFast => partials.push(Err(chunk_err)),
        BatchErrorPolicy::RetryIndividually => {
            for item in chunk {
                match run_native_chunk(model, std::slice::from_ref(item)) {
                    Ok(mut out) => partials.push(Ok(out.remove(0))),
                    Err(e) => partials.push(Err(e)),
                }
            }
        }
        BatchErrorPolicy::ChunkAndRetry => match split_for_bisect(chunk.len()) {
            None => partials.push(Err(chunk_err)),
            Some(mid) => {
                bisect_chunk(model, &chunk[..mid], &mut partials);
                bisect_chunk(model, &chunk[mid..], &mut partials);
            }
        },
    }
    partials
}

fn split_for_bisect(len: usize) -> Option<usize> {
    (len > 1).then_some(len / 2)
}

fn bisect_chunk(
    model: &MLModel,
    chunk: &[FeatureMap],
    out: &mut Vec<Result<FeatureMap, CoreMLError>>,
) {
    if chunk.is_empty() {
        return;
    }
    match run_native_chunk(model, chunk) {
        Ok(outputs) => {
            for item in outputs {
                out.push(Ok(item));
            }
        }
        Err(err) => match split_for_bisect(chunk.len()) {
            None => out.push(Err(err)),
            Some(mid) => {
                bisect_chunk(model, &chunk[..mid], out);
                bisect_chunk(model, &chunk[mid..], out);
            }
        },
    }
}

fn run_native_chunk(model: &MLModel, chunk: &[FeatureMap]) -> Result<Vec<FeatureMap>, CoreMLError> {
    predict_batch_borrowed(model, chunk)
}

/// Attempts the dynamic-batch stacking fast path when every input and output is
/// a tensor whose axis 0 accepts the batch size (via `Ranges` or `Enumerated`)
/// and all items share identical trailing shapes and dtypes.
fn try_stacked_predict(
    model: &MLModel,
    model_id: u64,
    output_meta: &OutputMeta,
    description: &ModelDescription,
    items: &[FeatureMap],
    opts: &PredictOptions,
) -> Option<Result<Vec<FeatureMap>, CoreMLError>> {
    if items.len() <= 1 || description.inputs.is_empty() || description.outputs.is_empty() {
        return None;
    }
    // Every input and output must be a MultiArray with batch axis 0.
    let mut padded_batch = items.len();
    for spec in description.inputs.values() {
        let FeatureKind::MultiArray(info) = &spec.kind else {
            return None;
        };
        let allowed_batch = match &info.constraint {
            ShapeConstraint::Ranges(ranges) if !ranges.is_empty() => {
                let (min, max) = ranges[0];
                if items.len() >= min && max.map_or(true, |upper| items.len() <= upper) {
                    items.len()
                } else {
                    return None;
                }
            }
            ShapeConstraint::Enumerated(shapes) => shapes
                .iter()
                .filter(|s| !s.is_empty() && s[0] >= items.len())
                .map(|s| s[0])
                .min()?,
            _ => return None,
        };
        padded_batch = padded_batch.max(allowed_batch);
    }
    if !validate_stacked_outputs(description, padded_batch) {
        return None;
    }

    let first = &items[0];
    if first.len() != description.inputs.len() {
        return None;
    }
    let mut stacked_inputs = FeatureMap::new();
    for (name, spec) in &description.inputs {
        let FeatureKind::MultiArray(info) = &spec.kind else {
            return None;
        };
        let mut arrays: Vec<&MLArray> = Vec::with_capacity(padded_batch);
        let mut trailing_shape: Option<&[usize]> = None;
        let mut dtype: Option<MLDataType> = None;
        for item in items {
            let FeatureValue::MultiArray(arr) = item.get(name)? else {
                return None;
            };
            let shape = arr.shape();
            if shape.is_empty() || shape[0] != 1 {
                return None;
            }
            let tail = &shape[1..];
            if let Some(expected_tail) = trailing_shape {
                if tail != expected_tail {
                    return None;
                }
            } else {
                trailing_shape = Some(tail);
            }
            if let Some(expected_dt) = dtype {
                if arr.dtype() != expected_dt {
                    return None;
                }
            } else {
                dtype = Some(arr.dtype());
            }
            arrays.push(arr);
        }
        let target_shape = {
            let mut s = vec![padded_batch];
            s.extend_from_slice(trailing_shape?);
            s
        };
        if !info.accepts_shape(&target_shape) {
            return None;
        }
        // Pad with references to the last element when an enumerated batch size rounds up.
        if let Some(&last) = arrays.last() {
            while arrays.len() < padded_batch {
                arrays.push(last);
            }
        }
        let stacked = match stack_arrays(&arrays) {
            Ok(a) => a,
            Err(err) => return Some(Err(err)),
        };
        stacked_inputs.insert(name.clone(), FeatureValue::MultiArray(stacked));
    }

    let stacked_out = match crate::sys::model::predict_sync(
        model,
        model_id,
        output_meta,
        &stacked_inputs,
        None,
        None,
        opts,
    ) {
        Ok(map) => map,
        Err(err) => return Some(Err(err)),
    };

    let mut per_item = vec![FeatureMap::new(); items.len()];
    for (name, value) in stacked_out {
        let FeatureValue::MultiArray(arr) = value else {
            return None;
        };
        let sliced = match unstack_array(&arr, items.len()) {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };
        for (i, item_arr) in sliced.into_iter().enumerate() {
            per_item[i].insert(name.clone(), FeatureValue::MultiArray(item_arr));
        }
    }
    Some(Ok(per_item))
}

/// Verifies every model output is a `MultiArray` whose axis 0 can accommodate
/// `padded_batch` before attempting the dynamic-batch stacking fast path.
fn validate_stacked_outputs(description: &ModelDescription, padded_batch: usize) -> bool {
    if description.outputs.is_empty() {
        return false;
    }
    description.outputs.values().all(|spec| match &spec.kind {
        FeatureKind::MultiArray(info) => match &info.constraint {
            ShapeConstraint::Unconstrained => true,
            ShapeConstraint::Fixed(shape) => shape.first() == Some(&padded_batch),
            ShapeConstraint::Enumerated(shapes) => shapes
                .iter()
                .any(|shape| shape.first() == Some(&padded_batch)),
            ShapeConstraint::Ranges(ranges) => ranges.first().is_some_and(|&(min, max)| {
                padded_batch >= min
                    && match max {
                        Some(upper) => padded_batch <= upper,
                        None => true,
                    }
            }),
        },
        _ => false,
    })
}

fn stack_arrays(arrays: &[&MLArray]) -> Result<MLArray, CoreMLError> {
    let first = arrays
        .first()
        .ok_or_else(|| CoreMLError::InvalidInput("cannot stack empty slice".into()))?;
    match first.dtype() {
        MLDataType::F64 => {
            let views: Vec<_> = arrays
                .iter()
                .map(|a| match *a {
                    MLArray::Float64Array(v) => Ok(v.view()),
                    other => Err(CoreMLError::InvalidInput(format!(
                        "heterogeneous dtype in stacked batch: expected f64, got {}",
                        other.dtype()
                    ))),
                })
                .collect::<Result<_, _>>()?;
            concatenate(Axis(0), &views)
                .map(MLArray::Float64Array)
                .map_err(|e| CoreMLError::InvalidInput(e.to_string()))
        }
        MLDataType::F32 => {
            let views: Vec<_> = arrays
                .iter()
                .map(|a| match *a {
                    MLArray::Float32Array(v) => Ok(v.view()),
                    other => Err(CoreMLError::InvalidInput(format!(
                        "heterogeneous dtype in stacked batch: expected f32, got {}",
                        other.dtype()
                    ))),
                })
                .collect::<Result<_, _>>()?;
            concatenate(Axis(0), &views)
                .map(MLArray::Float32Array)
                .map_err(|e| CoreMLError::InvalidInput(e.to_string()))
        }
        MLDataType::F16 => {
            let views: Vec<_> = arrays
                .iter()
                .map(|a| match *a {
                    MLArray::Float16Array(v) => Ok(v.view()),
                    other => Err(CoreMLError::InvalidInput(format!(
                        "heterogeneous dtype in stacked batch: expected f16, got {}",
                        other.dtype()
                    ))),
                })
                .collect::<Result<_, _>>()?;
            concatenate(Axis(0), &views)
                .map(MLArray::Float16Array)
                .map_err(|e| CoreMLError::InvalidInput(e.to_string()))
        }
        MLDataType::I32 => {
            let views: Vec<_> = arrays
                .iter()
                .map(|a| match *a {
                    MLArray::Int32Array(v) => Ok(v.view()),
                    other => Err(CoreMLError::InvalidInput(format!(
                        "heterogeneous dtype in stacked batch: expected i32, got {}",
                        other.dtype()
                    ))),
                })
                .collect::<Result<_, _>>()?;
            concatenate(Axis(0), &views)
                .map(MLArray::Int32Array)
                .map_err(|e| CoreMLError::InvalidInput(e.to_string()))
        }
        MLDataType::I8 => {
            let views: Vec<_> = arrays
                .iter()
                .map(|a| match *a {
                    MLArray::Int8Array(v) => Ok(v.view()),
                    other => Err(CoreMLError::InvalidInput(format!(
                        "heterogeneous dtype in stacked batch: expected i8, got {}",
                        other.dtype()
                    ))),
                })
                .collect::<Result<_, _>>()?;
            concatenate(Axis(0), &views)
                .map(MLArray::Int8Array)
                .map_err(|e| CoreMLError::InvalidInput(e.to_string()))
        }
    }
}

fn unstack_array(array: &MLArray, count: usize) -> Result<Vec<MLArray>, CoreMLError> {
    if array.shape().is_empty() || array.shape()[0] < count {
        return Err(CoreMLError::InvalidOutput(format!(
            "cannot unstack {count} items from shape {:?}",
            array.shape()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let item = match array {
            MLArray::Float64Array(a) => MLArray::Float64Array(slice_batch_item(a, idx)),
            MLArray::Float32Array(a) => MLArray::Float32Array(slice_batch_item(a, idx)),
            MLArray::Float16Array(a) => MLArray::Float16Array(slice_batch_item(a, idx)),
            MLArray::Int32Array(a) => MLArray::Int32Array(slice_batch_item(a, idx)),
            MLArray::Int8Array(a) => MLArray::Int8Array(slice_batch_item(a, idx)),
        };
        out.push(item);
    }
    Ok(out)
}

fn slice_batch_item<T: Clone>(
    array: &Array<T, Dim<IxDynImpl>>,
    idx: usize,
) -> Array<T, Dim<IxDynImpl>> {
    array
        .slice_axis(Axis(0), Slice::from(idx..idx + 1))
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn stack_and_unstack_round_trip_f32_and_f16() {
        let a = MLArray::from(Array::from_shape_vec(vec![1, 3], vec![1.0_f32, 2.0, 3.0]).unwrap());
        let b = MLArray::from(Array::from_shape_vec(vec![1, 3], vec![4.0_f32, 5.0, 6.0]).unwrap());
        let stacked = stack_arrays(&[&a, &b]).unwrap();
        assert_eq!(stacked.shape(), &[2, 3]);
        let parts = unstack_array(&stacked, 2).unwrap();
        assert_eq!(parts[0].shape(), &[1, 3]);
        assert_eq!(
            parts[0].clone().try_into_f32().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0]
        );
        assert_eq!(
            parts[1].clone().try_into_f32().unwrap().as_slice().unwrap(),
            &[4.0, 5.0, 6.0]
        );

        let h0 = MLArray::from(Array::from_shape_vec(vec![1, 2], vec![f16::from_f32(1.0), f16::from_f32(2.0)]).unwrap());
        let h1 = MLArray::from(Array::from_shape_vec(vec![1, 2], vec![f16::from_f32(3.0), f16::from_f32(4.0)]).unwrap());
        let hstacked = stack_arrays(&[&h0, &h1]).unwrap();
        assert_eq!(hstacked.shape(), &[2, 2]);
    }

    #[test]
    fn stacked_output_validation_rejects_fixed_and_non_tensor_outputs() {
        use crate::types::{FeatureSpec, FeatureType, TensorInfo};

        let mut desc = ModelDescription::default();
        desc.outputs.insert(
            "y".into(),
            FeatureSpec {
                name: "y".into(),
                feature_type: FeatureType::MultiArray,
                optional: false,
                kind: FeatureKind::MultiArray(TensorInfo {
                    name: "y".into(),
                    dtype: MLDataType::F32,
                    shape: vec![],
                    constraint: ShapeConstraint::Unconstrained,
                    optional: false,
                }),
            },
        );
        assert!(validate_stacked_outputs(&desc, 4));

        // Fixed [1, 8] output must NOT use stacked batch=4.
        desc.outputs.insert(
            "y".into(),
            FeatureSpec {
                name: "y".into(),
                feature_type: FeatureType::MultiArray,
                optional: false,
                kind: FeatureKind::MultiArray(TensorInfo {
                    name: "y".into(),
                    dtype: MLDataType::F32,
                    shape: vec![1, 8],
                    constraint: ShapeConstraint::Fixed(vec![1, 8]),
                    optional: false,
                }),
            },
        );
        assert!(!validate_stacked_outputs(&desc, 4));
        assert!(validate_stacked_outputs(&desc, 1));

        // Enumerated [1, 8] / [4, 8] accepts batch=4, rejects batch=3.
        desc.outputs.insert(
            "y".into(),
            FeatureSpec {
                name: "y".into(),
                feature_type: FeatureType::MultiArray,
                optional: false,
                kind: FeatureKind::MultiArray(TensorInfo {
                    name: "y".into(),
                    dtype: MLDataType::F32,
                    shape: vec![1, 8],
                    constraint: ShapeConstraint::Enumerated(vec![vec![1, 8], vec![4, 8]]),
                    optional: false,
                }),
            },
        );
        assert!(validate_stacked_outputs(&desc, 4));
        assert!(!validate_stacked_outputs(&desc, 3));

        // Non-MultiArray output (e.g. String) must fall back to predictionsFromBatch:.
        desc.outputs.insert(
            "label".into(),
            FeatureSpec {
                name: "label".into(),
                feature_type: FeatureType::String,
                optional: false,
                kind: FeatureKind::Scalar(FeatureType::String),
            },
        );
        assert!(!validate_stacked_outputs(&desc, 4));
    }

    #[test]
    fn split_for_bisect_never_retries_single_or_empty_chunk() {
        assert_eq!(split_for_bisect(0), None);
        assert_eq!(split_for_bisect(1), None);
        assert_eq!(split_for_bisect(2), Some(1));
        assert_eq!(split_for_bisect(5), Some(2));
    }
}
