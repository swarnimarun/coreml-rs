use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLAllComputeDevices, MLCPUComputeDevice, MLComputeDeviceProtocol, MLComputePlan,
    MLComputePlanDeviceUsage, MLGPUComputeDevice, MLModel, MLModelAsset, MLModelConfiguration,
    MLModelStructure, MLModelStructureProgramBlock, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSArray, NSError};

use crate::error::NativeCoreMLError;
use crate::sys::availability::{macos_14, macos_14_4, wait_for_slot, with_pool, AsyncSlot};
use crate::sys::error::{description_of, error_from_nserror};
use crate::sys::model::AssetBundle;
use crate::sys::url::path_to_file_url;

// Bound recursive Objective-C structures from malformed or unusually deep models.
const MAX_PLAN_DEPTH: usize = 128;

/// Classification of a Core ML compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeDeviceKind {
    Cpu,
    Gpu {
        name: String,
        recommended_working_set_bytes: Option<u64>,
        unified_memory: Option<bool>,
    },
    NeuralEngine {
        total_core_count: usize,
    },
    Unknown(String),
}

/// Runtime description of a Core ML compute device (macOS 14+).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDeviceInfo {
    pub kind: ComputeDeviceKind,
    pub description: String,
}

/// Compact summary of an `MLModelStructure` (macOS 14.4+).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStructureSummary {
    NeuralNetwork {
        layer_count: usize,
        layers: Vec<(String, String)>,
    },
    Program {
        functions: BTreeMap<String, Vec<String>>,
    },
    Pipeline {
        sub_model_names: Vec<String>,
    },
    Unknown,
}

/// Summary of preferred compute device assignments from `MLComputePlan` (macOS 14.4+).
#[derive(Debug, Clone)]
pub struct ComputePlanSummary {
    pub structure: ModelStructureSummary,
    pub preferred_devices: BTreeMap<String, ComputeDeviceInfo>,
}

/// Full owned snapshot of Core ML's anticipated execution plan (macOS 14.4+).
///
/// Device placement and operation costs are Core ML estimates, not live
/// utilization measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputePlan {
    pub structure: PlanStructure,
}

/// Model structures supported by Core ML's compute-plan API.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PlanStructure {
    NeuralNetwork { layers: Vec<PlanLayer> },
    Program { functions: Vec<PlanFunction> },
    Pipeline { models: Vec<PlanSubmodel> },
    /// Core ML did not provide a supported structure for this model.
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanSubmodel {
    pub name: Option<String>,
    pub structure: PlanStructure,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanLayer {
    pub name: String,
    pub layer_type: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    /// `None` means Core ML could not determine device usage.
    pub device_usage: Option<PlanDeviceUsage>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanFunction {
    pub name: String,
    pub block: PlanBlock,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanBlock {
    pub output_names: Vec<String>,
    pub operations: Vec<PlanOperation>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanOperation {
    pub operator_name: String,
    pub output_names: Vec<String>,
    /// `None` means Core ML could not determine device usage.
    pub device_usage: Option<PlanDeviceUsage>,
    /// Relative estimated workload, normally between 0 and 1. Not elapsed time.
    pub estimated_cost: Option<f64>,
    pub blocks: Vec<PlanBlock>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanDeviceUsage {
    pub preferred: ComputeDeviceInfo,
    pub supported: Vec<ComputeDeviceInfo>,
}

fn classify_device(device: &ProtocolObject<dyn MLComputeDeviceProtocol>) -> ComputeDeviceInfo {
    let obj: &AnyObject = device.as_ref();
    let description = description_of(obj);
    let kind = if obj.downcast_ref::<MLCPUComputeDevice>().is_some() {
        ComputeDeviceKind::Cpu
    } else if let Some(ane) = obj.downcast_ref::<MLNeuralEngineComputeDevice>() {
        let cores = unsafe { ane.totalCoreCount() }.max(0) as usize;
        ComputeDeviceKind::NeuralEngine {
            total_core_count: cores,
        }
    } else if obj.downcast_ref::<MLGPUComputeDevice>().is_some() {
        #[cfg(feature = "metal")]
        {
            use objc2_metal::MTLDevice;
            let metal: Option<Retained<ProtocolObject<dyn MTLDevice>>> =
                unsafe { objc2::msg_send![device, metalDevice] };
            match metal {
                Some(metal) => ComputeDeviceKind::Gpu {
                    name: metal.name().to_string(),
                    recommended_working_set_bytes: Some(metal.recommendedMaxWorkingSetSize()),
                    unified_memory: Some(metal.hasUnifiedMemory()),
                },
                None => ComputeDeviceKind::Gpu {
                    name: description.clone(),
                    recommended_working_set_bytes: None,
                    unified_memory: None,
                },
            }
        }
        #[cfg(not(feature = "metal"))]
        {
            ComputeDeviceKind::Gpu {
                name: description.clone(),
                recommended_working_set_bytes: None,
                unified_memory: None,
            }
        }
    } else {
        ComputeDeviceKind::Unknown(description.clone())
    };
    ComputeDeviceInfo { kind, description }
}

fn convert_device_array(
    devices: &NSArray<ProtocolObject<dyn MLComputeDeviceProtocol>>,
) -> Vec<ComputeDeviceInfo> {
    (0..devices.len())
        .map(|index| classify_device(&devices.objectAtIndex(index)))
        .collect()
}

/// Returns all Core ML compute devices reported by the OS (macOS 14+).
pub(crate) fn all_compute_devices() -> Result<Vec<ComputeDeviceInfo>, String> {
    if !macos_14() {
        return Err("MLAllComputeDevices requires macOS 14.0 or newer".to_string());
    }
    with_pool(|| {
        let devices = unsafe { MLAllComputeDevices() };
        Ok(convert_device_array(&devices))
    })
}

/// Returns compute devices available to a specific `MLModel` (macOS 14+).
pub(crate) fn available_compute_devices() -> Result<Vec<ComputeDeviceInfo>, String> {
    if !macos_14() {
        return Err("MLModel.availableComputeDevices requires macOS 14.0 or newer".to_string());
    }
    with_pool(|| {
        let devices = unsafe { MLModel::availableComputeDevices() };
        Ok(convert_device_array(&devices))
    })
}

fn summarize_structure(structure: &MLModelStructure) -> ModelStructureSummary {
    if let Some(nn) = unsafe { structure.neuralNetwork() } {
        let layers = unsafe { nn.layers() };
        let mut items = Vec::with_capacity(layers.len());
        for i in 0..layers.len() {
            let layer = layers.objectAtIndex(i);
            let name = unsafe { layer.name() }.to_string();
            let ty = unsafe { layer.r#type() }.to_string();
            items.push((name, ty));
        }
        ModelStructureSummary::NeuralNetwork {
            layer_count: items.len(),
            layers: items,
        }
    } else if let Some(program) = unsafe { structure.program() } {
        let funcs = unsafe { program.functions() };
        let (names, values) = funcs.to_vecs();
        let mut functions = BTreeMap::new();
        for (name, func) in names.iter().zip(values.iter()) {
            let block = unsafe { func.block() };
            let ops = unsafe { block.operations() };
            let op_names = (0..ops.len())
                .map(|i| unsafe { ops.objectAtIndex(i).operatorName() }.to_string())
                .collect();
            functions.insert(name.to_string(), op_names);
        }
        ModelStructureSummary::Program { functions }
    } else if let Some(pipeline) = unsafe { structure.pipeline() } {
        let names = unsafe { pipeline.subModelNames() };
        let sub_model_names = (0..names.len())
            .map(|i| names.objectAtIndex(i).to_string())
            .collect();
        ModelStructureSummary::Pipeline { sub_model_names }
    } else {
        ModelStructureSummary::Unknown
    }
}

/// Loads `MLModelStructure` for a compiled `.mlmodelc` directory (macOS 14.4+).
pub(crate) fn load_model_structure(
    compiled_path: &Path,
    timeout: Option<Duration>,
) -> Result<ModelStructureSummary, Box<NativeCoreMLError>> {
    if !macos_14_4() {
        return Err(Box::new(NativeCoreMLError::bridge(
            "MLModelStructure requires macOS 14.4 or newer",
        )));
    }
    struct SendSummary(ModelStructureSummary);
    unsafe impl Send for SendSummary {}

    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let state: AsyncSlot<SendSummary> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(move |structure: *mut MLModelStructure, error: *mut NSError| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_pool(|| {
                    if let Some(error) = unsafe { error.as_ref() } {
                        Err(Box::new(error_from_nserror(error)))
                    } else if let Some(structure) = unsafe { Retained::retain(structure) } {
                        Ok(SendSummary(summarize_structure(&structure)))
                    } else {
                        Err(Box::new(NativeCoreMLError::bridge(
                            "MLModelStructure returned neither a structure nor an error",
                        )))
                    }
                })
            }))
            .unwrap_or_else(|_| {
                Err(Box::new(NativeCoreMLError::bridge(
                    "panic while reading MLModelStructure",
                )))
            });
            let (lock, cvar) = &*cb_state;
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(result);
                cvar.notify_one();
            }
        });
        unsafe { MLModelStructure::loadContentsOfURL_completionHandler(&url, &handler) };
        wait_for_slot(&state, timeout, "MLModelStructure load").map(|s| s.0)
    })
}

/// Loads `MLComputePlan` summary for a compiled `.mlmodelc` directory (macOS 14.4+).
pub(crate) fn load_compute_plan(
    compiled_path: &Path,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
) -> Result<ComputePlanSummary, Box<NativeCoreMLError>> {
    if !macos_14_4() {
        return Err(Box::new(NativeCoreMLError::bridge(
            "MLComputePlan requires macOS 14.4 or newer",
        )));
    }
    struct SendPlan(ComputePlanSummary);
    unsafe impl Send for SendPlan {}

    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let state: AsyncSlot<SendPlan> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_pool(|| {
                    if let Some(error) = unsafe { error.as_ref() } {
                        Err(Box::new(error_from_nserror(error)))
                    } else if let Some(plan) = unsafe { Retained::retain(plan) } {
                        Ok(SendPlan(summarize_plan(&plan)))
                    } else {
                        Err(Box::new(NativeCoreMLError::bridge(
                            "MLComputePlan returned neither a plan nor an error",
                        )))
                    }
                })
            }))
            .unwrap_or_else(|_| {
                Err(Box::new(NativeCoreMLError::bridge(
                    "panic while reading MLComputePlan",
                )))
            });
            let (lock, cvar) = &*cb_state;
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(result);
                cvar.notify_one();
            }
        });
        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(&url, config, &handler)
        };
        wait_for_slot(&state, timeout, "MLComputePlan load").map(|p| p.0)
    })
}

/// Loads a full nested [`ComputePlan`] for either a compiled `.mlmodelc` path
/// or an in-memory [`AssetBundle`] (macOS 14.4+).
pub(crate) fn load_compute_plan_detailed(
    compiled_path: Option<&Path>,
    asset: Option<&Arc<AssetBundle>>,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
) -> Result<ComputePlan, Box<NativeCoreMLError>> {
    if !macos_14_4() {
        return Err(Box::new(NativeCoreMLError::bridge(
            "MLComputePlan requires macOS 14.4 or newer",
        )));
    }
    struct SendPlan(ComputePlan);
    unsafe impl Send for SendPlan {}

    with_pool(|| {
        let state: AsyncSlot<SendPlan> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let cb_asset = asset.cloned();
        let handler = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
            // Keep in-memory asset buffers alive until Core ML invokes the handler,
            // even if the caller times out before completion.
            let _keep_alive = &cb_asset;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_pool(|| {
                    if let Some(error) = unsafe { error.as_ref() } {
                        Err(Box::new(error_from_nserror(error)))
                    } else if let Some(plan) = unsafe { Retained::retain(plan) } {
                        build_detailed_plan(&plan).map(SendPlan).map_err(Box::new)
                    } else {
                        Err(Box::new(NativeCoreMLError::bridge(
                            "MLComputePlan returned neither a plan nor an error",
                        )))
                    }
                })
            }))
            .unwrap_or_else(|_| {
                Err(Box::new(NativeCoreMLError::bridge(
                    "panic while reading detailed MLComputePlan",
                )))
            });
            let (lock, cvar) = &*cb_state;
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(result);
                cvar.notify_one();
            }
        });
        if let Some(path) = compiled_path {
            let url = path_to_file_url(path, true)?;
            unsafe {
                MLComputePlan::loadContentsOfURL_configuration_completionHandler(
                    &url, config, &handler,
                )
            };
        } else if let Some(bundle) = asset {
            let native_asset: &MLModelAsset = bundle.asset();
            unsafe {
                MLComputePlan::loadModelAsset_configuration_completionHandler(
                    native_asset,
                    config,
                    &handler,
                )
            };
        } else {
            return Err(Box::new(NativeCoreMLError::bridge(
                "compute_plan requires a compiled path or in-memory model asset",
            )));
        }
        wait_for_slot(&state, timeout, "MLComputePlan load").map(|p| p.0)
    })
}

fn build_detailed_plan(plan: &MLComputePlan) -> Result<ComputePlan, NativeCoreMLError> {
    let raw_structure = unsafe { plan.modelStructure() };
    Ok(ComputePlan {
        structure: unsafe { plan_structure(plan, &raw_structure, 0)? },
    })
}

unsafe fn plan_device_usage(usage: &MLComputePlanDeviceUsage) -> PlanDeviceUsage {
    PlanDeviceUsage {
        preferred: classify_device(&usage.preferredComputeDevice()),
        supported: convert_device_array(&usage.supportedComputeDevices()),
    }
}

unsafe fn plan_block(
    plan: &MLComputePlan,
    value: &MLModelStructureProgramBlock,
    depth: usize,
) -> Result<PlanBlock, NativeCoreMLError> {
    if depth > MAX_PLAN_DEPTH {
        return Err(NativeCoreMLError::bridge(
            "model structure exceeds supported nesting depth",
        ));
    }
    let mut operations = Vec::new();
    for operation in value.operations().iter() {
        let usage = plan.computeDeviceUsageForMLProgramOperation(&operation);
        let cost = plan.estimatedCostOfMLProgramOperation(&operation);
        let blocks = operation
            .blocks()
            .iter()
            .map(|child| plan_block(plan, &child, depth + 1))
            .collect::<Result<Vec<_>, _>>()?;
        operations.push(PlanOperation {
            operator_name: operation.operatorName().to_string(),
            output_names: operation
                .outputs()
                .iter()
                .map(|name| name.name().to_string())
                .collect(),
            device_usage: usage.as_deref().map(|u| plan_device_usage(u)),
            estimated_cost: cost.as_deref().map(|c| c.weight()),
            blocks,
        });
    }
    Ok(PlanBlock {
        output_names: value
            .outputNames()
            .iter()
            .map(|name| name.to_string())
            .collect(),
        operations,
    })
}

unsafe fn plan_structure(
    plan: &MLComputePlan,
    value: &MLModelStructure,
    depth: usize,
) -> Result<PlanStructure, NativeCoreMLError> {
    if depth > MAX_PLAN_DEPTH {
        return Err(NativeCoreMLError::bridge(
            "model structure exceeds supported nesting depth",
        ));
    }
    if let Some(network) = value.neuralNetwork() {
        let layers = network
            .layers()
            .iter()
            .map(|layer| {
                let usage = plan.computeDeviceUsageForNeuralNetworkLayer(&layer);
                PlanLayer {
                    name: layer.name().to_string(),
                    layer_type: layer.r#type().to_string(),
                    input_names: layer.inputNames().iter().map(|s| s.to_string()).collect(),
                    output_names: layer.outputNames().iter().map(|s| s.to_string()).collect(),
                    device_usage: usage.as_deref().map(|u| plan_device_usage(u)),
                }
            })
            .collect();
        Ok(PlanStructure::NeuralNetwork { layers })
    } else if let Some(program) = value.program() {
        let (names, functions) = program.functions().to_vecs();
        let mut snapshots = Vec::with_capacity(names.len());
        for (name, function) in names.iter().zip(functions.iter()) {
            snapshots.push(PlanFunction {
                name: name.to_string(),
                block: plan_block(plan, &function.block(), depth + 1)?,
            });
        }
        snapshots.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(PlanStructure::Program {
            functions: snapshots,
        })
    } else if let Some(pipeline) = value.pipeline() {
        let names: Vec<_> = pipeline
            .subModelNames()
            .iter()
            .map(|name| name.to_string())
            .collect();
        let mut models = Vec::new();
        for (index, model) in pipeline.subModels().iter().enumerate() {
            models.push(PlanSubmodel {
                name: names.get(index).cloned(),
                structure: plan_structure(plan, &model, depth + 1)?,
            });
        }
        Ok(PlanStructure::Pipeline { models })
    } else {
        Ok(PlanStructure::Other)
    }
}

fn summarize_plan(plan: &MLComputePlan) -> ComputePlanSummary {
    let raw_structure = unsafe { plan.modelStructure() };
    let structure = summarize_structure(&raw_structure);
    let mut preferred_devices = BTreeMap::new();
    if let Some(nn) = unsafe { raw_structure.neuralNetwork() } {
        let layers = unsafe { nn.layers() };
        for i in 0..layers.len() {
            let layer = layers.objectAtIndex(i);
            if let Some(usage) = unsafe { plan.computeDeviceUsageForNeuralNetworkLayer(&layer) } {
                let device = unsafe { usage.preferredComputeDevice() };
                preferred_devices.insert(
                    unsafe { layer.name() }.to_string(),
                    classify_device(&device),
                );
            }
        }
    } else if let Some(program) = unsafe { raw_structure.program() } {
        let funcs = unsafe { program.functions() };
        let (names, values) = funcs.to_vecs();
        for (func_name, func) in names.iter().zip(values.iter()) {
            let block = unsafe { func.block() };
            let ops = unsafe { block.operations() };
            for i in 0..ops.len() {
                let op = ops.objectAtIndex(i);
                if let Some(usage) = unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) } {
                    let device = unsafe { usage.preferredComputeDevice() };
                    let key = format!("{func_name}:{i}:{}", unsafe { op.operatorName() });
                    preferred_devices.insert(key, classify_device(&device));
                }
            }
        }
    }
    ComputePlanSummary {
        structure,
        preferred_devices,
    }
}
