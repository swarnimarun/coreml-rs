use std::collections::BTreeMap;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLDictionaryFeatureProvider, MLFeatureDescription, MLFeatureProvider, MLFeatureType,
    MLFeatureValue, MLModelAuthorKey, MLModelCreatorDefinedKey, MLModelDescription,
    MLModelDescriptionKey, MLModelLicenseKey, MLModelMetadataKey, MLModelVersionStringKey,
    MLMultiArray, MLMultiArrayConstraint, MLMultiArrayShapeConstraintType, MLSequence,
};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

use crate::error::NativeCoreMLError;
use crate::mlarray::MLDataType;
use crate::sys::error::error_from_nserror;
use crate::sys::multi_array::{
    copy_ml_array, from_ns_data_type, ml_array_into_ns, ml_array_to_ns, ml_array_to_ns_borrowed,
    nsarray_to_shape, numbers_to_nsarray,
};
use crate::types::{
    ClassLabel, DictionaryConstraint, FeatureDict, FeatureKind, FeatureMap, FeatureSequence,
    FeatureSpec, FeatureType, FeatureValue, ImageConstraint, ModelDescription, PixelBuffer,
    PixelFormat, SequenceConstraint, ShapeConstraint, StateConstraint, StateSpec, TensorInfo,
};

pub(crate) fn from_ns_feature_type(ty: MLFeatureType) -> FeatureType {
    match ty {
        MLFeatureType::Int64 => FeatureType::Int64,
        MLFeatureType::Double => FeatureType::Double,
        MLFeatureType::String => FeatureType::String,
        MLFeatureType::Image => FeatureType::Image,
        MLFeatureType::MultiArray => FeatureType::MultiArray,
        MLFeatureType::Dictionary => FeatureType::Dictionary,
        MLFeatureType::Sequence => FeatureType::Sequence,
        MLFeatureType::State => FeatureType::State,
        _ => FeatureType::Invalid,
    }
}

pub(crate) fn to_ns_feature_type(ty: FeatureType) -> MLFeatureType {
    match ty {
        FeatureType::Invalid => MLFeatureType::Invalid,
        FeatureType::Int64 => MLFeatureType::Int64,
        FeatureType::Double => MLFeatureType::Double,
        FeatureType::String => MLFeatureType::String,
        FeatureType::Image => MLFeatureType::Image,
        FeatureType::MultiArray => MLFeatureType::MultiArray,
        FeatureType::Dictionary => MLFeatureType::Dictionary,
        FeatureType::Sequence => MLFeatureType::Sequence,
        FeatureType::State => MLFeatureType::State,
    }
}

pub(crate) fn feature_value_to_ns(value: &FeatureValue) -> Result<Retained<MLFeatureValue>, String> {
    if let FeatureValue::MultiArray(array) = value {
        let ns_array = ml_array_to_ns(array)?;
        return Ok(unsafe { MLFeatureValue::featureValueWithMultiArray(&ns_array) });
    }
    non_array_feature_value_to_ns(value)
}

pub(crate) fn feature_value_into_ns(value: FeatureValue) -> Result<Retained<MLFeatureValue>, String> {
    if let FeatureValue::MultiArray(array) = value {
        let ns_array = ml_array_into_ns(array)?;
        return Ok(unsafe { MLFeatureValue::featureValueWithMultiArray(&ns_array) });
    }
    non_array_feature_value_to_ns(&value)
}

/// Converts a `FeatureValue` to `MLFeatureValue`, borrowing contiguous
/// `MLArray` input buffers without cloning.
///
/// # Safety
///
/// Caller must ensure `value` outlives the returned `MLFeatureValue` and any
/// Objective-C object retaining it, and that Core ML only reads from it
/// synchronously (never pass to async `completionHandler` predictions).
unsafe fn feature_value_to_ns_borrowed(
    value: &FeatureValue,
) -> Result<Retained<MLFeatureValue>, String> {
    if let FeatureValue::MultiArray(array) = value {
        let ns_array = ml_array_to_ns_borrowed(array)?;
        return Ok(MLFeatureValue::featureValueWithMultiArray(&ns_array));
    }
    non_array_feature_value_to_ns(value)
}

fn non_array_feature_value_to_ns(value: &FeatureValue) -> Result<Retained<MLFeatureValue>, String> {
    match value {
        FeatureValue::MultiArray(_) => unreachable!("handled by caller"),
        FeatureValue::Surface(surface) => {
            if !surface.dtype().is_available_on_current_os() {
                return Err(format!(
                    "SurfaceBuffer dtype '{}' is not available on this macOS version",
                    surface.dtype()
                ));
            }
            let ns_shape = numbers_to_nsarray(surface.shape());
            let ns_array = unsafe {
                MLMultiArray::initWithPixelBuffer_shape(
                    MLMultiArray::alloc(),
                    surface.pixel_buffer().as_cv(),
                    &ns_shape,
                )
            };
            Ok(unsafe { MLFeatureValue::featureValueWithMultiArray(&ns_array) })
        }
        FeatureValue::Image(pixel_buffer) => Ok(unsafe {
            MLFeatureValue::featureValueWithPixelBuffer(pixel_buffer.as_cv())
        }),
        FeatureValue::Int64(v) => Ok(unsafe { MLFeatureValue::featureValueWithInt64(*v) }),
        FeatureValue::Double(v) => Ok(unsafe { MLFeatureValue::featureValueWithDouble(*v) }),
        FeatureValue::String(s) => Ok(unsafe {
            MLFeatureValue::featureValueWithString(&NSString::from_str(s))
        }),
        FeatureValue::Dictionary(dict) => {
            let ns_dict = feature_dict_to_ns(dict);
            unsafe { MLFeatureValue::featureValueWithDictionary_error(&ns_dict) }
                .map_err(|err| error_from_nserror(&err).to_string())
        }
        FeatureValue::Sequence(seq) => {
            let ns_seq = match seq {
                FeatureSequence::Strings(items) => {
                    let strings: Vec<Retained<NSString>> =
                        items.iter().map(|s| NSString::from_str(s)).collect();
                    let refs: Vec<&NSString> = strings.iter().map(|s| &**s).collect();
                    unsafe { MLSequence::sequenceWithStringArray(&NSArray::from_slice(&refs)) }
                }
                FeatureSequence::Int64s(items) => {
                    let numbers: Vec<Retained<NSNumber>> =
                        items.iter().map(|&v| NSNumber::new_i64(v)).collect();
                    let refs: Vec<&NSNumber> = numbers.iter().map(|n| &**n).collect();
                    unsafe { MLSequence::sequenceWithInt64Array(&NSArray::from_slice(&refs)) }
                }
            };
            Ok(unsafe { MLFeatureValue::featureValueWithSequence(&ns_seq) })
        }
        FeatureValue::Undefined(ty) => Ok(unsafe {
            MLFeatureValue::undefinedFeatureValueWithType(to_ns_feature_type(*ty))
        }),
    }
}

fn feature_dict_to_ns(dict: &FeatureDict) -> Retained<NSDictionary<AnyObject, NSNumber>> {
    match dict {
        FeatureDict::StringKeys(map) => {
            let keys: Vec<Retained<NSString>> = map.keys().map(|k| NSString::from_str(k)).collect();
            let vals: Vec<Retained<NSNumber>> =
                map.values().map(|&v| NSNumber::new_f64(v)).collect();
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let val_refs: Vec<&NSNumber> = vals.iter().map(|v| &**v).collect();
            let ns_dict: Retained<NSDictionary<NSString, NSNumber>> =
                NSDictionary::from_slices(&key_refs, &val_refs);
            unsafe { Retained::cast_unchecked(ns_dict) }
        }
        FeatureDict::Int64Keys(map) => {
            let keys: Vec<Retained<NSNumber>> = map.keys().map(|&k| NSNumber::new_i64(k)).collect();
            let vals: Vec<Retained<NSNumber>> =
                map.values().map(|&v| NSNumber::new_f64(v)).collect();
            let key_refs: Vec<&NSNumber> = keys.iter().map(|k| &**k).collect();
            let val_refs: Vec<&NSNumber> = vals.iter().map(|v| &**v).collect();
            let ns_dict: Retained<NSDictionary<NSNumber, NSNumber>> =
                NSDictionary::from_slices(&key_refs, &val_refs);
            unsafe { Retained::cast_unchecked(ns_dict) }
        }
    }
}

pub(crate) fn ns_to_feature_value(value: &MLFeatureValue) -> Result<FeatureValue, String> {
    if unsafe { value.isUndefined() } {
        return Ok(FeatureValue::Undefined(from_ns_feature_type(unsafe {
            value.r#type()
        })));
    }
    match from_ns_feature_type(unsafe { value.r#type() }) {
        FeatureType::MultiArray => {
            let array = unsafe { value.multiArrayValue() }
                .ok_or_else(|| "MLFeatureValue reported MultiArray but returned nil".to_string())?;
            Ok(FeatureValue::MultiArray(copy_ml_array(&array)?))
        }
        FeatureType::Image => {
            let pb = unsafe { value.imageBufferValue() }
                .ok_or_else(|| "MLFeatureValue reported Image but returned nil".to_string())?;
            // Retain through CoreFoundation since `CVPixelBuffer` is a CFType.
            let ptr = Retained::into_raw(pb);
            let cf = unsafe {
                objc2_core_foundation::CFRetained::from_raw(
                    std::ptr::NonNull::new(ptr).expect("non-null pixel buffer"),
                )
            };
            Ok(FeatureValue::Image(PixelBuffer::from_cf_retained(cf)))
        }
        FeatureType::Int64 => Ok(FeatureValue::Int64(unsafe { value.int64Value() })),
        FeatureType::Double => Ok(FeatureValue::Double(unsafe { value.doubleValue() })),
        FeatureType::String => Ok(FeatureValue::String(unsafe { value.stringValue() }.to_string())),
        FeatureType::Dictionary => {
            let dict = unsafe { value.dictionaryValue() };
            let (keys, vals) = dict.to_vecs();
            if keys.is_empty() {
                return Ok(FeatureValue::Dictionary(FeatureDict::StringKeys(
                    BTreeMap::new(),
                )));
            }
            if keys[0].downcast_ref::<NSNumber>().is_some() {
                let mut map = BTreeMap::new();
                for (k, v) in keys.iter().zip(vals.iter()) {
                    if let Some(num_key) = k.downcast_ref::<NSNumber>() {
                        map.insert(num_key.longLongValue(), v.doubleValue());
                    }
                }
                Ok(FeatureValue::Dictionary(FeatureDict::Int64Keys(map)))
            } else {
                let mut map = BTreeMap::new();
                for (k, v) in keys.iter().zip(vals.iter()) {
                    if let Some(str_key) = k.downcast_ref::<NSString>() {
                        map.insert(str_key.to_string(), v.doubleValue());
                    }
                }
                Ok(FeatureValue::Dictionary(FeatureDict::StringKeys(map)))
            }
        }
        FeatureType::Sequence => {
            let seq = unsafe { value.sequenceValue() }
                .ok_or_else(|| "MLFeatureValue reported Sequence but returned nil".to_string())?;
            match from_ns_feature_type(unsafe { seq.r#type() }) {
                FeatureType::String => {
                    let strings = unsafe { seq.stringValues() };
                    let out = (0..strings.len())
                        .map(|i| strings.objectAtIndex(i).to_string())
                        .collect();
                    Ok(FeatureValue::Sequence(FeatureSequence::Strings(out)))
                }
                FeatureType::Int64 => {
                    let numbers = unsafe { seq.int64Values() };
                    let out = (0..numbers.len())
                        .map(|i| numbers.objectAtIndex(i).longLongValue())
                        .collect();
                    Ok(FeatureValue::Sequence(FeatureSequence::Int64s(out)))
                }
                other => Err(format!("unsupported MLSequence element type: {other:?}")),
            }
        }
        FeatureType::State | FeatureType::Invalid => Err(format!(
            "cannot extract MLFeatureValue of type {:?}",
            unsafe { value.r#type() }
        )),
    }
}

pub(crate) fn build_feature_provider(
    features: &FeatureMap,
) -> Result<Retained<MLDictionaryFeatureProvider>, Box<NativeCoreMLError>> {
    let mut keys: Vec<Retained<NSString>> = Vec::with_capacity(features.len());
    let mut vals: Vec<Retained<MLFeatureValue>> = Vec::with_capacity(features.len());
    for (name, value) in features {
        let ns_value =
            feature_value_to_ns(value).map_err(|e| Box::new(NativeCoreMLError::bridge(&e)))?;
        keys.push(NSString::from_str(name));
        vals.push(ns_value);
    }
    finish_feature_provider(&keys, &vals)
}

/// Builds an `MLDictionaryFeatureProvider` by consuming `features` and moving
/// contiguous `MLArray` backing buffers without copying.
pub(crate) fn build_feature_provider_owned(
    features: FeatureMap,
) -> Result<Retained<MLDictionaryFeatureProvider>, Box<NativeCoreMLError>> {
    let mut keys: Vec<Retained<NSString>> = Vec::with_capacity(features.len());
    let mut vals: Vec<Retained<MLFeatureValue>> = Vec::with_capacity(features.len());
    for (name, value) in features {
        let ns_value =
            feature_value_into_ns(value).map_err(|e| Box::new(NativeCoreMLError::bridge(&e)))?;
        keys.push(NSString::from_str(&name));
        vals.push(ns_value);
    }
    finish_feature_provider(&keys, &vals)
}

/// Builds an `MLDictionaryFeatureProvider` in a single pass, borrowing
/// contiguous `MLArray` buffers without cloning tensor data.
///
/// # Safety
///
/// Caller must ensure `features` remains alive and unmutated until the returned
/// provider (and every Objective-C object retaining it) is dropped, and only use
/// it with synchronous Core ML prediction calls.
pub(crate) unsafe fn build_feature_provider_borrowed(
    features: &FeatureMap,
) -> Result<Retained<MLDictionaryFeatureProvider>, Box<NativeCoreMLError>> {
    let mut keys: Vec<Retained<NSString>> = Vec::with_capacity(features.len());
    let mut vals: Vec<Retained<MLFeatureValue>> = Vec::with_capacity(features.len());
    for (name, value) in features {
        let ns_value = feature_value_to_ns_borrowed(value)
            .map_err(|e| Box::new(NativeCoreMLError::bridge(&e)))?;
        keys.push(NSString::from_str(name));
        vals.push(ns_value);
    }
    finish_feature_provider(&keys, &vals)
}

fn finish_feature_provider(
    keys: &[Retained<NSString>],
    vals: &[Retained<MLFeatureValue>],
) -> Result<Retained<MLDictionaryFeatureProvider>, Box<NativeCoreMLError>> {
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let val_refs: Vec<&MLFeatureValue> = vals.iter().map(|v| &**v).collect();
    let dict: Retained<NSDictionary<NSString, MLFeatureValue>> =
        NSDictionary::from_slices(&key_refs, &val_refs);
    let any_dict: Retained<NSDictionary<NSString, AnyObject>> =
        unsafe { Retained::cast_unchecked(dict) };
    unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &any_dict,
        )
    }
    .map_err(|err| Box::new(error_from_nserror(&err)))
}

pub(crate) fn extract_feature_map(
    provider: &ProtocolObject<dyn MLFeatureProvider>,
) -> Result<FeatureMap, String> {
    let names = unsafe { provider.featureNames() }.allObjects();
    let mut map = FeatureMap::new();
    for index in 0..names.len() {
        let name = names.objectAtIndex(index);
        let key = name.to_string();
        if let Some(value) = unsafe { provider.featureValueForName(&name) } {
            map.insert(key, ns_to_feature_value(&value)?);
        }
    }
    Ok(map)
}

pub(crate) fn parse_model_description(
    description: &MLModelDescription,
    function_names: Vec<String>,
) -> ModelDescription {
    let raw_inputs = unsafe { description.inputDescriptionsByName() };
    let inputs = parse_feature_specs(&raw_inputs);
    let raw_outputs = unsafe { description.outputDescriptionsByName() };
    let outputs = parse_feature_specs(&raw_outputs);

    let mut states = BTreeMap::new();
    // `stateDescriptionsByName` is macOS 15+ and can return nil on older non-program
    // model specs despite its nonnull annotation in CoreML headers.
    let state_descs: Option<Retained<NSDictionary<NSString, MLFeatureDescription>>> =
        if crate::sys::availability::macos_15() {
            unsafe { objc2::msg_send![description, stateDescriptionsByName] }
        } else {
            None
        };
    if let Some(state_descs) = state_descs {
        let (state_names, state_features) = state_descs.to_vecs();
        for (name, feature) in state_names.iter().zip(state_features.iter()) {
            if let Some(constraint) = unsafe { feature.stateConstraint() } {
                let buffer_shape = unsafe { constraint.bufferShape() };
                let shape = nsarray_to_shape(&buffer_shape).unwrap_or_default();
                let dtype = from_ns_data_type(unsafe { constraint.dataType() })
                    .unwrap_or(MLDataType::F16);
                let name_str = name.to_string();
                states.insert(
                    name_str.clone(),
                    StateSpec {
                        name: name_str,
                        constraint: StateConstraint {
                            buffer_shape: shape,
                            dtype,
                        },
                    },
                );
            }
        }
    }

    let predicted_feature_name =
        unsafe { description.predictedFeatureName() }.map(|s| s.to_string());
    let predicted_probabilities_name =
        unsafe { description.predictedProbabilitiesName() }.map(|s| s.to_string());

    let mut class_labels = Vec::new();
    if let Some(labels) = unsafe { description.classLabels() } {
        for index in 0..labels.len() {
            let item = labels.objectAtIndex(index);
            if let Some(s) = item.downcast_ref::<NSString>() {
                class_labels.push(ClassLabel::String(s.to_string()));
            } else if let Some(n) = item.downcast_ref::<NSNumber>() {
                class_labels.push(ClassLabel::Int64(n.longLongValue()));
            }
        }
    }

    let raw_metadata = unsafe { description.metadata() };
    let mut metadata = BTreeMap::new();
    let mut creator_defined_metadata = BTreeMap::new();
    let named_keys: [(&str, Option<&MLModelMetadataKey>); 4] = [
        ("description", unsafe { MLModelDescriptionKey }),
        ("version", unsafe { MLModelVersionStringKey }),
        ("author", unsafe { MLModelAuthorKey }),
        ("license", unsafe { MLModelLicenseKey }),
    ];
    for (label, key_opt) in named_keys {
        if let Some(key) = key_opt {
            if let Some(val) = raw_metadata.objectForKey(key) {
                if let Some(s) = val.downcast_ref::<NSString>() {
                    metadata.insert(label.to_string(), s.to_string());
                }
            }
        }
    }
    if let Some(creator_key) = unsafe { MLModelCreatorDefinedKey } {
        if let Some(val) = raw_metadata.objectForKey(creator_key) {
            if let Some(dict) = val.downcast_ref::<NSDictionary<AnyObject, AnyObject>>() {
                let (keys, vals) = dict.to_vecs();
                for (k, v) in keys.iter().zip(vals.iter()) {
                    if let (Some(ks), Some(vs)) =
                        (k.downcast_ref::<NSString>(), v.downcast_ref::<NSString>())
                    {
                        creator_defined_metadata.insert(ks.to_string(), vs.to_string());
                    }
                }
            }
        }
    }

    let is_updatable = unsafe { description.isUpdatable() };

    ModelDescription {
        inputs,
        outputs,
        states,
        function_names,
        predicted_feature_name,
        predicted_probabilities_name,
        class_labels,
        metadata,
        creator_defined_metadata,
        is_updatable,
    }
}

fn parse_feature_specs(
    descriptions: &NSDictionary<NSString, MLFeatureDescription>,
) -> BTreeMap<String, FeatureSpec> {
    let (names, features) = descriptions.to_vecs();
    let mut out = BTreeMap::new();
    for (name, feature) in names.iter().zip(features.iter()) {
        let name_str = name.to_string();
        let feature_type = from_ns_feature_type(unsafe { feature.r#type() });
        let optional = unsafe { feature.isOptional() };
        let kind = match feature_type {
            FeatureType::MultiArray => match unsafe { feature.multiArrayConstraint() } {
                Some(constraint) => FeatureKind::MultiArray(parse_tensor_info(
                    name_str.clone(),
                    optional,
                    &constraint,
                )),
                None => FeatureKind::Scalar(feature_type),
            },
            FeatureType::Image => match unsafe { feature.imageConstraint() } {
                Some(constraint) => FeatureKind::Image(ImageConstraint {
                    width: unsafe { constraint.pixelsWide() }.max(0) as usize,
                    height: unsafe { constraint.pixelsHigh() }.max(0) as usize,
                    pixel_format: PixelFormat::from_os_type(unsafe {
                        constraint.pixelFormatType()
                    }),
                }),
                None => FeatureKind::Scalar(feature_type),
            },
            FeatureType::Dictionary => match unsafe { feature.dictionaryConstraint() } {
                Some(constraint) => FeatureKind::Dictionary(DictionaryConstraint {
                    key_type: from_ns_feature_type(unsafe { constraint.keyType() }),
                }),
                None => FeatureKind::Scalar(feature_type),
            },
            FeatureType::Sequence => match unsafe { feature.sequenceConstraint() } {
                Some(constraint) => {
                    let val_desc = unsafe { constraint.valueDescription() };
                    let range = unsafe { constraint.countRange() };
                    let max_count = if range.length == 0 {
                        Some(range.location)
                    } else if range.length == usize::MAX {
                        None
                    } else {
                        range.location.checked_add(range.length - 1)
                    };
                    FeatureKind::Sequence(SequenceConstraint {
                        value_type: from_ns_feature_type(unsafe { val_desc.r#type() }),
                        min_count: range.location,
                        max_count,
                    })
                }
                None => FeatureKind::Scalar(feature_type),
            },
            FeatureType::State => match unsafe { feature.stateConstraint() } {
                Some(constraint) => {
                    let shape = unsafe { constraint.bufferShape() };
                    FeatureKind::State(StateConstraint {
                        buffer_shape: nsarray_to_shape(&shape).unwrap_or_default(),
                        dtype: from_ns_data_type(unsafe { constraint.dataType() })
                            .unwrap_or(MLDataType::F16),
                    })
                }
                None => FeatureKind::Scalar(feature_type),
            },
            _ => FeatureKind::Scalar(feature_type),
        };
        out.insert(
            name_str.clone(),
            FeatureSpec {
                name: name_str,
                feature_type,
                optional,
                kind,
            },
        );
    }
    out
}

fn parse_tensor_info(
    name: String,
    optional: bool,
    constraint: &MLMultiArrayConstraint,
) -> TensorInfo {
    let dtype = from_ns_data_type(unsafe { constraint.dataType() }).unwrap_or(MLDataType::F32);
    let raw_shape = unsafe { constraint.shape() };
    let shape = nsarray_to_shape(&raw_shape).unwrap_or_default();
    let shape_constraint = unsafe { constraint.shapeConstraint() };
    let parsed_constraint = match unsafe { shape_constraint.r#type() } {
        MLMultiArrayShapeConstraintType::Enumerated => {
            let shapes = unsafe { shape_constraint.enumeratedShapes() };
            let mut allowed = Vec::with_capacity(shapes.len());
            for index in 0..shapes.len() {
                if let Ok(dims) = nsarray_to_shape(&shapes.objectAtIndex(index)) {
                    allowed.push(dims);
                }
            }
            if allowed.is_empty() {
                ShapeConstraint::Unconstrained
            } else {
                ShapeConstraint::Enumerated(allowed)
            }
        }
        MLMultiArrayShapeConstraintType::Range => {
            let ranges = unsafe { shape_constraint.sizeRangeForDimension() };
            let dims = (0..ranges.len())
                .map(|index| {
                    let range = unsafe { ranges.objectAtIndex(index).rangeValue() };
                    let max = if range.length == 0 {
                        Some(range.location)
                    } else if range.length == usize::MAX || range.length > (isize::MAX as usize) {
                        None
                    } else {
                        range.location.checked_add(range.length - 1)
                    };
                    (range.location, max)
                })
                .collect();
            ShapeConstraint::Ranges(dims)
        }
        _ => {
            if shape.is_empty() {
                ShapeConstraint::Unconstrained
            } else {
                ShapeConstraint::Fixed(shape.clone())
            }
        }
    };
    TensorInfo {
        name,
        dtype,
        shape,
        constraint: parsed_constraint,
        optional,
    }
}
