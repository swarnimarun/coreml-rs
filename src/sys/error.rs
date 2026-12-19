use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::{
    NSArray, NSDebugDescriptionErrorKey, NSError, NSMultipleUnderlyingErrorsKey, NSString,
    NSUnderlyingErrorKey,
};

use crate::error::{MLModelErrorCode, NativeCoreMLError};

const MAX_ERROR_DEPTH: usize = 8;

pub(crate) fn description_of<T: objc2::Message>(object: &T) -> String {
    let description: Retained<NSString> = unsafe { msg_send![object, description] };
    description.to_string()
}

pub(crate) fn error_from_nserror(error: &NSError) -> NativeCoreMLError {
    error_from_nserror_inner(error, 0)
}

fn error_from_nserror_inner(error: &NSError, depth: usize) -> NativeCoreMLError {
    let domain = error.domain().to_string();
    let code = error.code() as i64;
    let description = error.localizedDescription().to_string();
    let failure_reason = error.localizedFailureReason().map(|s| s.to_string());
    let recovery_suggestion = error.localizedRecoverySuggestion().map(|s| s.to_string());

    let mut debug_description = None;
    let mut underlying_errors = Vec::new();
    let user_info = error.userInfo();
    unsafe {
        if let Some(obj) = user_info.objectForKey(NSDebugDescriptionErrorKey) {
            debug_description = Some(
                obj.downcast_ref::<NSString>()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| description_of(&*obj)),
            );
        }
        if depth < MAX_ERROR_DEPTH {
            if let Some(obj) = user_info.objectForKey(NSUnderlyingErrorKey) {
                if let Some(underlying) = obj.downcast_ref::<NSError>() {
                    underlying_errors.push(error_from_nserror_inner(underlying, depth + 1));
                }
            }
            if let Some(obj) = user_info.objectForKey(NSMultipleUnderlyingErrorsKey) {
                if let Some(array) = obj.downcast_ref::<NSArray<AnyObject>>() {
                    for index in 0..array.len() {
                        let item = array.objectAtIndex(index);
                        if let Some(underlying) = item.downcast_ref::<NSError>() {
                            underlying_errors.push(error_from_nserror_inner(underlying, depth + 1));
                        }
                    }
                }
            }
        }
    }

    let ml_code = (domain == "com.apple.CoreML").then(|| MLModelErrorCode::from_raw(code));

    NativeCoreMLError {
        domain,
        code,
        ml_code,
        description,
        failure_reason,
        recovery_suggestion,
        debug_description,
        underlying_errors,
    }
}
