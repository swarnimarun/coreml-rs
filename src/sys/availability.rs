use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use objc2::rc::autoreleasepool;

use crate::error::NativeCoreMLError;

/// Wraps a Core ML / Objective-C call in an autorelease pool.
pub(crate) fn with_pool<T>(f: impl FnOnce() -> T) -> T {
    autoreleasepool(|_pool| f())
}

pub(crate) type AsyncSlot<T> = Arc<(Mutex<Option<Result<T, Box<NativeCoreMLError>>>>, Condvar)>;

pub(crate) enum WaitOutcome<T> {
    Ready(T),
    TimedOut,
    Poisoned,
}

/// Shared `Condvar::wait_timeout` helper for async Core ML completion handlers.
pub(crate) fn wait_slot_generic<T>(
    state: &Arc<(Mutex<Option<T>>, Condvar)>,
    timeout: Option<Duration>,
) -> WaitOutcome<T> {
    let (lock, cvar) = &**state;
    let Ok(mut guard) = lock.lock() else {
        return WaitOutcome::Poisoned;
    };
    match timeout {
        Some(limit) => {
            let deadline = Instant::now() + limit;
            loop {
                if let Some(val) = guard.take() {
                    return WaitOutcome::Ready(val);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return WaitOutcome::TimedOut;
                }
                let Ok((next_guard, wait_res)) = cvar.wait_timeout(guard, remaining) else {
                    return WaitOutcome::Poisoned;
                };
                guard = next_guard;
                if let Some(val) = guard.take() {
                    return WaitOutcome::Ready(val);
                }
                if wait_res.timed_out() {
                    return WaitOutcome::TimedOut;
                }
            }
        }
        None => loop {
            if let Some(val) = guard.take() {
                return WaitOutcome::Ready(val);
            }
            let Ok(next_guard) = cvar.wait(guard) else {
                return WaitOutcome::Poisoned;
            };
            guard = next_guard;
        },
    }
}

pub(crate) fn wait_for_slot<T>(
    state: &AsyncSlot<T>,
    timeout: Option<Duration>,
    label: &str,
) -> Result<T, Box<NativeCoreMLError>> {
    match wait_slot_generic(state, timeout) {
        WaitOutcome::Ready(res) => res,
        WaitOutcome::TimedOut => Err(Box::new(NativeCoreMLError::bridge(&format!(
            "{label} timed out after {:?}",
            timeout.unwrap_or_default()
        )))),
        WaitOutcome::Poisoned => Err(Box::new(NativeCoreMLError::bridge(&format!(
            "{label} lock poisoned"
        )))),
    }
}

pub(crate) fn macos_version() -> (u32, u32, u32) {
    use objc2_foundation::NSProcessInfo;
    static VERSION: std::sync::OnceLock<(u32, u32, u32)> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        with_pool(|| {
            let version = NSProcessInfo::processInfo().operatingSystemVersion();
            (
                version.majorVersion.max(0) as u32,
                version.minorVersion.max(0) as u32,
                version.patchVersion.max(0) as u32,
            )
        })
    })
}

pub(crate) fn macos_12_0() -> bool {
    objc2::available!(macos = 12.0)
}

pub(crate) fn macos_13() -> bool {
    objc2::available!(macos = 13.0)
}

pub(crate) fn macos_14() -> bool {
    objc2::available!(macos = 14.0)
}

pub(crate) fn macos_14_4() -> bool {
    objc2::available!(macos = 14.4)
}

pub(crate) fn macos_15() -> bool {
    objc2::available!(macos = 15.0)
}

pub(crate) fn macos_26() -> bool {
    objc2::available!(macos = 26.0)
}

/// Returns the host macOS build version (e.g. `"25D771280a"`) or OS version string
/// for keying compiled-model caches across OS updates.
#[cfg(feature = "cache")]
pub(crate) fn os_build_version() -> String {
    use objc2_foundation::NSProcessInfo;
    with_pool(|| {
        let info = NSProcessInfo::processInfo();
        let ver = info.operatingSystemVersion();
        format!(
            "{}.{}.{}-{}",
            ver.majorVersion,
            ver.minorVersion,
            ver.patchVersion,
            info.operatingSystemVersionString()
        )
    })
}
