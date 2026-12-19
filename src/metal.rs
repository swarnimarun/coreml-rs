//! Explicit Core Video to Metal texture sharing for pixel-buffer-backed buffers.
//!
//! This does not turn arbitrary `MLMultiArray` storage into `MTLBuffer`s. Metal
//! and Core ML work must be synchronized by the caller before either accesses
//! the underlying `CVPixelBuffer`.

use std::ptr::{self, NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBuffer,
    CVPixelBufferGetHeight, CVPixelBufferGetWidth,
};
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTexture};

use crate::error::CoreMLError;
use crate::types::{PixelBuffer, SurfaceBuffer};

/// Reusable Metal texture cache for Core Video-backed storage.
pub struct MetalTextureCache(CFRetained<CVMetalTextureCache>);

impl MetalTextureCache {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, CoreMLError> {
        let mut ptr = ptr::null_mut();
        // SAFETY: `ptr` is a valid out parameter, and `device` remains live during creation.
        let code = unsafe {
            CVMetalTextureCache::create(None, None, device, None, NonNull::from(&mut ptr))
        };
        if code != 0 {
            return Err(CoreMLError::PlatformStatus {
                operation: "create Metal texture cache",
                code,
            });
        }
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            CoreMLError::UnsupportedFeature("Core Video returned no texture cache".into())
        })?;
        // SAFETY: a successful Create call transfers ownership to the caller.
        Ok(Self(unsafe { CFRetained::from_raw(ptr) }))
    }

    /// Creates a Metal texture sharing a [`PixelBuffer`]'s IOSurface-compatible storage.
    ///
    /// # Safety
    /// The caller must choose a compatible pixel format and synchronize GPU,
    /// CPU, and Core ML access. Retain the returned guard until GPU work is
    /// complete. Core Video may reject buffers without compatible storage.
    pub unsafe fn texture_from_pixel_buffer(
        &self,
        pixel_buffer: &PixelBuffer,
        format: MTLPixelFormat,
    ) -> Result<MetalTexture, CoreMLError> {
        self.texture_from_cv(pixel_buffer.as_cv_retained(), format)
    }

    /// Creates a Metal texture sharing a [`SurfaceBuffer`]'s IOSurface-backed storage.
    ///
    /// # Safety
    /// The caller must choose a compatible pixel format and synchronize GPU,
    /// CPU, and Core ML access. Retain the returned guard until GPU work is
    /// complete.
    pub unsafe fn texture_from_surface_buffer(
        &self,
        surface_buffer: &SurfaceBuffer,
        format: MTLPixelFormat,
    ) -> Result<MetalTexture, CoreMLError> {
        self.texture_from_cv(surface_buffer.as_cv_retained(), format)
    }

    unsafe fn texture_from_cv(
        &self,
        pixel: CFRetained<CVPixelBuffer>,
        format: MTLPixelFormat,
    ) -> Result<MetalTexture, CoreMLError> {
        let mut ptr = ptr::null_mut();
        let code = CVMetalTextureCache::create_texture_from_image(
            None,
            &self.0,
            &pixel,
            None,
            format,
            CVPixelBufferGetWidth(&pixel),
            CVPixelBufferGetHeight(&pixel),
            0,
            NonNull::from(&mut ptr),
        );
        if code != 0 {
            return Err(CoreMLError::PlatformStatus {
                operation: "create Metal texture",
                code,
            });
        }
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            CoreMLError::UnsupportedFeature("Core Video returned no Metal texture".into())
        })?;
        // SAFETY: a successful Create call transfers ownership to the caller.
        let cv_texture = CFRetained::from_raw(ptr);
        let texture = CVMetalTextureGetTexture(&cv_texture).ok_or_else(|| {
            CoreMLError::UnsupportedFeature("Core Video returned no Metal texture".into())
        })?;
        Ok(MetalTexture {
            texture,
            _cv_texture: cv_texture,
            _pixel_buffer: pixel,
        })
    }
}

/// Keeps the Core Video texture and backing `CVPixelBuffer` alive for the
/// duration of GPU work.
pub struct MetalTexture {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    _cv_texture: CFRetained<CVMetalTexture>,
    _pixel_buffer: CFRetained<CVPixelBuffer>,
}

impl MetalTexture {
    /// Access the Metal texture. Keep this guard alive until GPU work completes.
    pub fn as_native(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.texture
    }
}
