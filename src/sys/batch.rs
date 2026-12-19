use std::sync::{Arc, Mutex, RwLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, AnyThread, DefinedClass};
use objc2_core_ml::{MLBatchProvider, MLDictionaryFeatureProvider, MLFeatureProvider};
use objc2_foundation::{NSInteger, NSObject, NSObjectProtocol};

use crate::batch::BatchDataSource;
use crate::error::CoreMLError;
use crate::sys::availability::with_pool;
use crate::sys::feature::{build_feature_provider, build_feature_provider_borrowed};
use crate::types::FeatureMap;

#[derive(Clone, Copy)]
struct BorrowedSlice {
    ptr: *const FeatureMap,
    len: usize,
}

// SAFETY: `FeatureMap` is `Send + Sync`; `BorrowedSliceGuard` clears the slot
// under the `RwLock` write lock before the underlying `&[FeatureMap]` borrow
// ends, so dereferencing under the read lock is always valid.
unsafe impl Send for BorrowedSlice {}
unsafe impl Sync for BorrowedSlice {}

pub(crate) struct BorrowedSliceGuard {
    slot: Arc<RwLock<Option<BorrowedSlice>>>,
}

impl Drop for BorrowedSliceGuard {
    fn drop(&mut self) {
        let mut guard = self.slot.write().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

enum BatchSourceKind {
    Owned(Box<dyn BatchDataSource>),
    Borrowed(Arc<RwLock<Option<BorrowedSlice>>>),
}

pub(crate) struct BatchProviderIvars {
    source: BatchSourceKind,
    first_error: Mutex<Option<CoreMLError>>,
}

define_class!(
    // SAFETY:
    // - `NSObject` has no subclassing requirements.
    // - `RustBatchProvider` does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[name = "CoreMLRsBatchProvider"]
    #[ivars = BatchProviderIvars]
    pub(crate) struct RustBatchProvider;

    unsafe impl NSObjectProtocol for RustBatchProvider {}

    impl RustBatchProvider {
        #[unsafe(method(count))]
        fn count(&self) -> NSInteger {
            match &self.ivars().source {
                BatchSourceKind::Owned(source) => source.len() as NSInteger,
                BatchSourceKind::Borrowed(slot) => slot
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .map_or(0, |s| s.len as NSInteger),
            }
        }

        #[unsafe(method(featuresAtIndex:))]
        fn features_at_index(
            &self,
            index: NSInteger,
        ) -> *mut ProtocolObject<dyn MLFeatureProvider> {
            // Build inside a local pool, then autorelease into the *caller's*
            // pool so the returned object stays alive across the ObjC boundary.
            let retained: Retained<ProtocolObject<dyn MLFeatureProvider>> = with_pool(|| {
                let item_res = match &self.ivars().source {
                    BatchSourceKind::Owned(source) => {
                        let len = source.len();
                        usize::try_from(index)
                            .ok()
                            .filter(|&i| i < len)
                            .ok_or_else(|| {
                                CoreMLError::InvalidInput(format!(
                                    "batch index {index} out of bounds for len {len}"
                                ))
                            })
                            .and_then(|i| source.item(i))
                            .and_then(|map| {
                                build_feature_provider(&map).map_err(CoreMLError::Native)
                            })
                    }
                    BatchSourceKind::Borrowed(slot) => {
                        let guard = slot.read().unwrap_or_else(|e| e.into_inner());
                        match *guard {
                            Some(slice) => usize::try_from(index)
                                .ok()
                                .filter(|&i| i < slice.len)
                                .ok_or_else(|| {
                                    CoreMLError::InvalidInput(format!(
                                        "batch index {index} out of bounds for len {}",
                                        slice.len
                                    ))
                                })
                                .and_then(|i| {
                                    // SAFETY: `BorrowedSliceGuard` keeps the slice alive
                                    // until the write lock clears `slot` after Core ML's
                                    // synchronous batch call and autorelease pool exit.
                                    let map = unsafe { &*slice.ptr.add(i) };
                                    unsafe { build_feature_provider_borrowed(map) }
                                        .map_err(CoreMLError::Native)
                                }),
                            None => Err(CoreMLError::InvalidInput(
                                "batch slice borrow is no longer active".into(),
                            )),
                        }
                    }
                };
                match item_res {
                    Ok(provider) => ProtocolObject::from_retained(provider),
                    Err(err) => {
                        if let Ok(mut guard) = self.ivars().first_error.lock() {
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                        }
                        // Never unwind across Objective-C FFI: return an empty provider
                        // so Core ML fails cleanly and the caller reports `take_error()`.
                        let empty = unsafe { MLDictionaryFeatureProvider::new() };
                        ProtocolObject::from_retained(empty)
                    }
                }
            });
            Retained::autorelease_return(retained)
        }
    }
);

// SAFETY: `RustBatchProvider` exposes `count` and `featuresAtIndex:` matching
// the `MLBatchProvider` protocol selectors and signatures above.
unsafe impl MLBatchProvider for RustBatchProvider {}

impl RustBatchProvider {
    pub(crate) fn new(source: Box<dyn BatchDataSource>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(BatchProviderIvars {
            source: BatchSourceKind::Owned(source),
            first_error: Mutex::new(None),
        });
        unsafe { objc2::msg_send![super(this), init] }
    }

    /// Creates a provider borrowing `items` with zero tensor clones.
    ///
    /// # Safety
    ///
    /// Caller must hold the returned `BorrowedSliceGuard` alive until the
    /// synchronous `predictionsFromBatch:options:error:` call completes and its
    /// inner autorelease pool has drained every returned feature provider.
    pub(crate) unsafe fn new_borrowed(
        items: &[FeatureMap],
    ) -> (Retained<Self>, BorrowedSliceGuard) {
        let slot = Arc::new(RwLock::new(Some(BorrowedSlice {
            ptr: items.as_ptr(),
            len: items.len(),
        })));
        let provider_slot = Arc::clone(&slot);
        let this = Self::alloc().set_ivars(BatchProviderIvars {
            source: BatchSourceKind::Borrowed(provider_slot),
            first_error: Mutex::new(None),
        });
        let provider = unsafe { objc2::msg_send![super(this), init] };
        (provider, BorrowedSliceGuard { slot })
    }

    pub(crate) fn take_error(&self) -> Option<CoreMLError> {
        self.ivars().first_error.lock().ok()?.take()
    }
}
