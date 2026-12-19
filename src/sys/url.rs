use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2_foundation::{NSString, NSURL};

use crate::error::NativeCoreMLError;

/// Converts a raw filesystem path to an `NSURL` without ever interpreting URL
/// syntax characters (`#`, `%`, `?`, `file:`) or assuming UTF-8.
pub(crate) fn path_to_file_url(
    path: &Path,
    is_dir: bool,
) -> Result<Retained<NSURL>, Box<NativeCoreMLError>> {
    let bytes = path.as_os_str().as_bytes();
    if bytes.is_empty() {
        return Err(Box::new(NativeCoreMLError::bridge("empty filesystem path")));
    }
    let cstr = CString::new(bytes).map_err(|_| {
        Box::new(NativeCoreMLError::bridge(&format!(
            "filesystem path contains interior NUL byte: {}",
            path.display()
        )))
    })?;
    let ptr = NonNull::new(cstr.as_ptr() as *mut std::ffi::c_char)
        .ok_or_else(|| Box::new(NativeCoreMLError::bridge("null path pointer")))?;
    Ok(unsafe {
        NSURL::fileURLWithFileSystemRepresentation_isDirectory_relativeToURL(ptr, is_dir, None)
    })
}

/// Parses an explicit `file://` URL string. Rejects non-`file://` schemes.
pub(crate) fn parse_file_url(url_str: &str) -> Result<Retained<NSURL>, Box<NativeCoreMLError>> {
    if !url_str.starts_with("file://") {
        return Err(Box::new(NativeCoreMLError::bridge(&format!(
            "expected a file:// URL, got: {url_str}"
        ))));
    }
    let url = NSURL::URLWithString(&NSString::from_str(url_str)).ok_or_else(|| {
        Box::new(NativeCoreMLError::bridge(&format!(
            "invalid file URL: {url_str}"
        )))
    })?;
    if !url.isFileURL() {
        return Err(Box::new(NativeCoreMLError::bridge(&format!(
            "URL is not a file URL: {url_str}"
        ))));
    }
    Ok(url)
}

pub(crate) fn url_to_pathbuf(url: &NSURL) -> PathBuf {
    url.to_file_path().unwrap_or_else(|| {
        PathBuf::from(
            url.absoluteString()
                .map(|url| url.to_string())
                .unwrap_or_default(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filesystem_paths_do_not_interpret_url_characters() {
        let special = Path::new("/tmp/model #1 %20 ?query/file:name.mlmodelc");
        let url = path_to_file_url(special, true).unwrap();
        assert_eq!(url_to_pathbuf(&url), special);

        let file = Path::new("/tmp/file:relative.mlmodel");
        let file_url = path_to_file_url(file, false).unwrap();
        assert_eq!(url_to_pathbuf(&file_url), file);
    }

    #[test]
    fn parse_file_url_rejects_non_file_schemes() {
        assert!(parse_file_url("https://example.com/model.mlmodelc").is_err());
        assert!(parse_file_url("/tmp/model.mlmodelc").is_err());
        let url = parse_file_url("file:///tmp/model%20name.mlmodelc/").unwrap();
        assert_eq!(url_to_pathbuf(&url), Path::new("/tmp/model name.mlmodelc"));
    }
}
