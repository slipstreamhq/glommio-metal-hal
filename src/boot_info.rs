//! Normalized boot handoff metadata passed from UEFI or another bootloader
//! into `glommio-metal-hal`.

#![forbid(unsafe_code)]

use crate::{
    addr::{DirectMapOffset, PhysAddr},
    memory_map::MemoryMap,
};

/// Pixel memory layout of a linear firmware framebuffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 32-bit RGBX (`[R, G, B, reserved]`).
    Rgb,
    /// 32-bit BGRX (`[B, G, R, reserved]`).
    Bgr,
    /// Custom or unknown bitmask format.
    Other,
}

/// Optional linear framebuffer description collected before `ExitBootServices`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramebufferInfo {
    /// Physical base address of the framebuffer.
    pub phys_base: PhysAddr,
    /// Total framebuffer byte size.
    pub size: usize,
    /// Horizontal resolution in pixels.
    pub width: u32,
    /// Vertical resolution in pixels.
    pub height: u32,
    /// Pixels per scanline (may exceed `width` due to stride padding).
    pub stride: u32,
    /// Pixel format.
    pub format: PixelFormat,
}

/// Platform boot handoff structure consumed during HAL initialization.
#[derive(Debug, Clone)]
pub struct BootInfo {
    /// Normalized physical memory map.
    pub memory_map: MemoryMap,
    /// Physical address of the ACPI RSDP (1.0 or 2.0), if supplied by firmware.
    pub rsdp_phys: Option<PhysAddr>,
    /// Linear direct-map offset active at handoff (identity map on UEFI boot).
    pub direct_map: DirectMapOffset,
    /// Optional TSC / monotonic counter frequency hint in Hz.
    pub tsc_hz_hint: Option<u64>,
    /// Optional firmware framebuffer.
    pub framebuffer: Option<FramebufferInfo>,
}

impl BootInfo {
    /// Creates a [`BootInfo`] with an empty memory map and identity direct map.
    pub const fn new(direct_map: DirectMapOffset) -> Self {
        Self {
            memory_map: MemoryMap::new(),
            rsdp_phys: None,
            direct_map,
            tsc_hz_hint: None,
            framebuffer: None,
        }
    }
}
