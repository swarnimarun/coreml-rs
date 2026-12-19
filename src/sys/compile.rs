use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2_core_ml::MLModel;
use objc2_foundation::{NSError, NSURL};

use crate::error::NativeCoreMLError;
use crate::sys::availability::{macos_13, wait_for_slot, with_pool, AsyncSlot};
use crate::sys::error::error_from_nserror;
use crate::sys::url::{path_to_file_url, url_to_pathbuf};

pub(crate) fn compile_model(
    package: &Path,
    timeout: Option<Duration>,
) -> Result<PathBuf, Box<NativeCoreMLError>> {
    with_pool(|| {
        let is_dir = std::fs::metadata(package).is_ok_and(|meta| meta.is_dir());
        let url = path_to_file_url(package, is_dir)?;
        let compiled = compile_model_at_url(&url, timeout)?;
        Ok(url_to_pathbuf(&compiled))
    })
}

pub(crate) fn compile_model_at_url(
    model_url: &NSURL,
    timeout: Option<Duration>,
) -> Result<Retained<NSURL>, Box<NativeCoreMLError>> {
    if !macos_13() {
        #[allow(deprecated)]
        return unsafe { MLModel::compileModelAtURL_error(model_url) }
            .map_err(|err| Box::new(error_from_nserror(&err)));
    }

    struct SendUrl(Retained<NSURL>);
    unsafe impl Send for SendUrl {}

    let state: AsyncSlot<SendUrl> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    let handler = RcBlock::new(move |compiled: *mut NSURL, error: *mut NSError| {
        let result = if let Some(error) = unsafe { error.as_ref() } {
            Err(Box::new(error_from_nserror(error)))
        } else if let Some(url) = unsafe { Retained::retain(compiled) } {
            Ok(SendUrl(url))
        } else {
            Err(Box::new(NativeCoreMLError::bridge(
                "MLModel.compileModelAtURL failed without reporting an error",
            )))
        };
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });

    unsafe { MLModel::compileModelAtURL_completionHandler(model_url, &handler) };

    let SendUrl(url) = wait_for_slot(&state, timeout, "Core ML model compilation")?;
    Ok(url)
}

pub(crate) fn compile_and_persist(
    package: &Path,
    destination: &Path,
    timeout: Option<Duration>,
) -> Result<(), Box<NativeCoreMLError>> {
    with_pool(|| {
        let compiled = compile_model(package, timeout)?;
        if let Err(err) = persist_compiled(&compiled, destination) {
            let _ = remove_path(&compiled);
            return Err(Box::new(NativeCoreMLError::bridge(&err)));
        }
        Ok(())
    })
}

pub(crate) fn ensure_parent_dir(destination: &Path) -> Result<(), String> {
    if let Some(parent) = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Atomically replaces `destination` with `compiled`, keeping any existing
/// artifact until the replacement is in place.
pub(crate) fn persist_compiled(compiled: &Path, destination: &Path) -> Result<(), String> {
    ensure_parent_dir(destination)?;
    if std::fs::symlink_metadata(destination).is_err() {
        return move_path(compiled, destination);
    }
    let backup = unique_sibling(destination, "backup");
    std::fs::rename(destination, &backup)
        .map_err(|err| format!("failed to move the existing model aside: {err}"))?;
    match move_path(compiled, destination) {
        Ok(()) => {
            let _ = remove_path(&backup);
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::rename(&backup, destination);
            Err(err)
        }
    }
}

pub(crate) fn move_path(source: &Path, destination: &Path) -> Result<(), String> {
    match std::fs::rename(source, destination) {
        Ok(()) => Ok(()),
        Err(rename_err) => match copy_recursive(source, destination) {
            Ok(()) => {
                let _ = remove_path(source);
                Ok(())
            }
            Err(copy_err) => {
                let _ = remove_path(destination);
                Err(format!(
                    "failed to move {} to {}: rename failed ({rename_err}); copy failed ({copy_err})",
                    source.display(),
                    destination.display()
                ))
            }
        },
    }
}

fn copy_recursive(source: &Path, destination: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        std::os::unix::fs::symlink(std::fs::read_link(source)?, destination)?;
    } else if metadata.is_dir() {
        std::fs::create_dir_all(destination)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            copy_recursive(&entry.path(), &destination.join(entry.file_name()))?;
        }
    } else {
        if let Some(parent) = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(source, destination)?;
    }
    Ok(())
}

pub(crate) fn remove_path(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.is_dir() && !metadata.file_type().is_symlink() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

pub(crate) fn unique_sibling(path: &Path, tag: &str) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or_default();
    path.with_file_name(format!(".{name}.{tag}-{}-{nanos}", std::process::id()))
}
