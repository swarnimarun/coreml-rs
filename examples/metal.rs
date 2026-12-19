//! Map an IOSurface-backed Core ML `SurfaceBuffer` to a Metal texture.
//! Run: cargo run --release --example metal
#[cfg(feature = "metal")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use coreml_rs::{metal::MetalTextureCache, SurfaceBuffer};
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLPixelFormat, MTLTexture};

    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let surface = SurfaceBuffer::new_f16(vec![2, 4])?;
    let cache = MetalTextureCache::new(&device)?;
    // SAFETY: R16Float matches the half-float buffer. Any GPU commands must
    // complete before Core ML or the CPU uses the buffer, and this guard must
    // stay alive until those commands have completed.
    let texture = unsafe { cache.texture_from_surface_buffer(&surface, MTLPixelFormat::R16Float) }?;
    println!(
        "shared Metal texture: {} x {}",
        texture.as_native().width(),
        texture.as_native().height()
    );
    Ok(())
}

#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("enable the `metal` Cargo feature to run this example");
}
