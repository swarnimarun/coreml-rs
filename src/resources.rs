//! Process-wide memory snapshots, runtime capabilities, thermal state, and
//! system memory-pressure notifications.

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use block2::RcBlock;
use dispatch2::{
    _dispatch_source_type_memorypressure, DispatchObject, DispatchRetained, DispatchSource,
};
use objc2_foundation::NSProcessInfo;

use crate::error::CoreMLError;
use crate::sys::availability::macos_version;
use crate::sys::compute::{available_compute_devices, ComputeDeviceInfo};

/// Current operating system thermal pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
    Unknown(isize),
}

impl From<isize> for ThermalState {
    fn from(value: isize) -> Self {
        match value {
            0 => Self::Nominal,
            1 => Self::Fair,
            2 => Self::Serious,
            3 => Self::Critical,
            n => Self::Unknown(n),
        }
    }
}

/// Runtime features and system-wide capacity (not per-model hardware usage).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub macos_version: (u32, u32, u32),
    pub stateful_prediction: bool,
    pub cpu_and_neural_engine: bool,
    pub compute_device_enumeration: bool,
    /// Core ML compute plans are available on macOS 14.4 and later.
    pub compute_plan: bool,
    /// In-memory specifications are supported on macOS 13 and later.
    pub in_memory_model: bool,
    /// In-memory ML Program blob mappings require macOS 15 and later.
    pub in_memory_blobs: bool,
    pub physical_memory_bytes: u64,
    pub logical_cpu_count: usize,
    pub active_cpu_count: usize,
    /// Current system thermal pressure, not attribution to any single model.
    pub thermal_state: ThermalState,
    /// Devices Core ML may use, or `None` when enumeration is unavailable.
    pub compute_devices: Option<Vec<ComputeDeviceInfo>>,
}

impl Capabilities {
    pub fn current() -> Self {
        let info = NSProcessInfo::processInfo();
        let v = macos_version();
        Self {
            macos_version: v,
            stateful_prediction: v >= (15, 0, 0),
            cpu_and_neural_engine: v >= (13, 0, 0),
            compute_device_enumeration: v >= (14, 0, 0),
            compute_plan: v >= (14, 4, 0),
            in_memory_model: v >= (13, 0, 0),
            in_memory_blobs: v >= (15, 0, 0),
            physical_memory_bytes: info.physicalMemory(),
            logical_cpu_count: info.processorCount(),
            active_cpu_count: info.activeProcessorCount(),
            thermal_state: ThermalState::from(info.thermalState().0),
            compute_devices: if v >= (14, 0, 0) {
                available_compute_devices().ok()
            } else {
                None
            },
        }
    }
}

/// Current process memory, including all code and data (not a model attribution).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessMemory {
    pub resident_bytes: u64,
    pub physical_footprint_bytes: u64,
    pub wired_bytes: u64,
}

impl ProcessMemory {
    /// Read macOS process accounting for the current process.
    pub fn current() -> Result<Self, CoreMLError> {
        // SAFETY: zero is a valid initial bit pattern for `rusage_info_v0`.
        let mut info: libc::rusage_info_v0 = unsafe { std::mem::zeroed() };
        // SAFETY: the v0 flavor writes exactly `rusage_info_v0` bytes into the
        // provided buffer, as documented by `proc_pid_rusage`.
        let status = unsafe {
            libc::proc_pid_rusage(
                std::process::id() as libc::c_int,
                libc::RUSAGE_INFO_V0,
                (&mut info as *mut libc::rusage_info_v0).cast(),
            )
        };
        if status != 0 {
            return Err(CoreMLError::Io(std::io::Error::last_os_error()));
        }
        Ok(Self {
            resident_bytes: info.ri_resident_size,
            physical_footprint_bytes: info.ri_phys_footprint,
            wired_bytes: info.ri_wired_size,
        })
    }
}

/// A delivered system memory-pressure notification.
///
/// Dispatch may coalesce events, so more than one flag can be set. The event
/// describes a system-wide change, not a measurement of a model's memory use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPressureEvent {
    pub normal: bool,
    pub warning: bool,
    pub critical: bool,
    pub observed_at: Instant,
    /// Number of delivered notifications since this monitor was created.
    pub deliveries: u64,
}

/// An opt-in observer of system memory-pressure notifications.
///
/// No initial pressure level is assumed. The latest event is `None` until
/// macOS delivers a notification. Dropping the monitor cancels observation.
pub struct MemoryPressureMonitor {
    source: Arc<Mutex<Option<DispatchRetained<DispatchSource>>>>,
    latest: Arc<Mutex<Option<MemoryPressureEvent>>>,
}

fn record_pressure(latest: &Mutex<Option<MemoryPressureEvent>>, flags: usize) {
    let mut latest = latest.lock().unwrap_or_else(|error| error.into_inner());
    let deliveries = latest.map_or(1, |event| event.deliveries.saturating_add(1));
    *latest = Some(MemoryPressureEvent {
        normal: flags & 0x01 != 0,
        warning: flags & 0x02 != 0,
        critical: flags & 0x04 != 0,
        observed_at: Instant::now(),
        deliveries,
    });
}

impl MemoryPressureMonitor {
    pub fn new() -> Self {
        // SAFETY: this is the documented memory-pressure source type; its
        // handle must be zero, and the mask requests all three event flags.
        let source = unsafe {
            DispatchSource::new(
                std::ptr::addr_of!(_dispatch_source_type_memorypressure).cast_mut(),
                0,
                0x01 | 0x02 | 0x04,
                None,
            )
        };
        let source = Arc::new(Mutex::new(Some(source)));
        let weak_source = Arc::downgrade(&source);
        let latest: Arc<Mutex<Option<MemoryPressureEvent>>> = Arc::new(Mutex::new(None));
        let callback_latest = latest.clone();
        let callback = RcBlock::new(move || {
            // Weak reference avoids a source -> block -> source retain cycle.
            let Some(source) = weak_source.upgrade() else {
                return;
            };
            let source = source.lock().unwrap_or_else(|error| error.into_inner());
            let Some(source) = source.as_ref() else {
                return;
            };
            record_pressure(&callback_latest, source.data());
        });
        {
            let guard = source.lock().unwrap_or_else(|error| error.into_inner());
            let source = guard.as_ref().expect("new dispatch source");
            // SAFETY: the block captures only synchronized shared state and a
            // weak reference; Dispatch copies it before this call returns.
            unsafe { source.set_event_handler_with_block(RcBlock::as_ptr(&callback)) };
            source.activate();
        }
        Self { source, latest }
    }

    pub fn latest_event(&self) -> Option<MemoryPressureEvent> {
        *self
            .latest
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

impl Default for MemoryPressureMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MemoryPressureMonitor {
    fn drop(&mut self) {
        let source = self
            .source
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(source) = source {
            source.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_process_memory_has_a_resident_footprint() {
        let memory = ProcessMemory::current().unwrap();
        assert!(memory.resident_bytes > 0);
        assert!(memory.physical_footprint_bytes > 0);
    }

    #[test]
    fn capabilities_reports_system_info() {
        let caps = Capabilities::current();
        assert!(caps.physical_memory_bytes > 0);
        assert!(caps.logical_cpu_count >= 1);
        assert!(caps.macos_version.0 >= 12);
    }

    #[test]
    fn memory_pressure_monitor_can_start_and_stop() {
        let monitor = MemoryPressureMonitor::new();
        let _possibly_first_event = monitor.latest_event();
        drop(monitor);
    }

    #[test]
    fn records_coalesced_pressure_events_and_delivery_count() {
        let latest = Mutex::new(None);
        record_pressure(&latest, 0x02 | 0x04);
        let event = latest.lock().unwrap().unwrap();
        assert!(!event.normal && event.warning && event.critical);
        assert_eq!(event.deliveries, 1);
        record_pressure(&latest, 0x01);
        let event = latest.lock().unwrap().unwrap();
        assert!(event.normal && !event.warning && !event.critical);
        assert_eq!(event.deliveries, 2);
    }
}
