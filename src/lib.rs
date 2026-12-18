//! # `glommio-metal-hal`
//!
//! Pure-Rust `#![no_std]` bare-metal Hardware Abstraction Layer (Layer 0) for
//! thread-per-core Glommio runtimes.
//!
//! ## Safety & Architecture Boundary
//!
//! All algorithmic and protocol modules (`addr`, `memory_map`, `frame_alloc`,
//! `paging`, `acpi`, `tsc`, `per_cpu`, `ipi`, `boot_info`) use
//! `#![forbid(unsafe_code)]` and run directly under host `cargo test`.
//! Hardware-level `unsafe` code is isolated inside `slab`, `uefi_abi`, and
//! `arch::{x86_64, aarch64}` with explicit `# Safety` / `// SAFETY:` contracts.

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

#[cfg(any(feature = "alloc", test))]
extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod acpi;
pub mod addr;
pub mod arch;
pub mod boot_info;
pub mod frame_alloc;
pub mod ipi;
pub mod memory_map;
pub mod paging;
pub mod per_cpu;
pub mod slab;
pub mod tsc;
pub mod uefi_abi;

use core::ptr::{self, NonNull};

use crate::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr, VirtAddr},
    frame_alloc::PhysFrameAllocator,
    paging::{PageTable, PageTableAccess},
    slab::PageProvider,
};

/// Direct-map-backed [`PageTableAccess`] and [`PageProvider`] connecting a
/// [`PhysFrameAllocator`] to hardware memory via [`DirectMapOffset`].
///
/// Also exposes [`Self::map_aligned_zeroed`] and [`Self::unmap_aligned`],
/// matching the exact OS page contract required by `shardheap::os` (`map_aligned`
/// and `unmap`), so a bare-metal `shardheap` backend can plug directly onto
/// [`DirectMapFrameProvider`].
#[derive(Debug)]
pub struct DirectMapFrameProvider<'a, B> {
    frames: &'a mut PhysFrameAllocator<B>,
    direct_map: DirectMapOffset,
}

impl<'a, B: AsRef<[u64]> + AsMut<[u64]>> DirectMapFrameProvider<'a, B> {
    /// Creates a [`DirectMapFrameProvider`] translating physical frames through
    /// `direct_map`.
    ///
    /// # Safety
    ///
    /// Every usable physical frame managed by `frames` must be mapped writable
    /// at `direct_map.phys_to_virt(phys)` in the active address space.
    #[inline]
    pub unsafe fn new(frames: &'a mut PhysFrameAllocator<B>, direct_map: DirectMapOffset) -> Self {
        Self { frames, direct_map }
    }

    /// Underlying [`DirectMapOffset`].
    #[inline]
    pub const fn direct_map(&self) -> DirectMapOffset {
        self.direct_map
    }

    /// Shared access to the underlying [`PhysFrameAllocator`].
    #[inline]
    pub const fn frames(&self) -> &PhysFrameAllocator<B> {
        self.frames
    }

    /// Mutable access to the underlying [`PhysFrameAllocator`].
    #[inline]
    pub fn frames_mut(&mut self) -> &mut PhysFrameAllocator<B> {
        self.frames
    }

    /// Allocates `size` zeroed bytes aligned to `align` (both non-zero powers
    /// of two / multiples of 4 KiB), returning the direct-mapped virtual pointer.
    ///
    /// Mirrors `shardheap::os::map_aligned(size, align)` on bare metal.
    pub fn map_aligned_zeroed(&mut self, size: usize, align: usize) -> Option<NonNull<u8>> {
        if size == 0
            || !size.is_multiple_of(PAGE_SIZE_4K as usize)
            || !align.is_power_of_two()
            || align < (PAGE_SIZE_4K as usize)
        {
            return None;
        }
        let pages = size / (PAGE_SIZE_4K as usize);
        let align_frames = align / (PAGE_SIZE_4K as usize);
        let phys = self.frames.alloc_contiguous(pages, align_frames)?;
        let Some(virt) = self.direct_map.phys_to_virt(phys) else {
            let _ = self.frames.dealloc_contiguous(phys, pages);
            return None;
        };
        let ptr = ptr::with_exposed_provenance_mut::<u8>(virt.as_u64() as usize);
        let non_null = NonNull::new(ptr)?;
        // SAFETY: `DirectMapFrameProvider::new` guarantees all usable physical
        // frames are mapped writable at `direct_map.phys_to_virt(phys)`, and
        // `frames.alloc_contiguous` returned `pages` exclusively owned frames.
        unsafe {
            ptr::write_bytes(non_null.as_ptr(), 0, size);
        }
        Some(non_null)
    }

    /// Releases a mapping previously returned by [`Self::map_aligned_zeroed`].
    ///
    /// Mirrors `shardheap::os::unmap(p, size, align)` on bare metal.
    ///
    /// # Safety
    ///
    /// `(ptr, size)` must describe an active mapping from
    /// [`Self::map_aligned_zeroed`] with no remaining live references.
    pub unsafe fn unmap_aligned(&mut self, ptr: NonNull<u8>, size: usize) {
        if size == 0 || !size.is_multiple_of(PAGE_SIZE_4K as usize) {
            return;
        }
        let Some(virt) = VirtAddr::try_new(ptr.as_ptr() as u64) else {
            return;
        };
        let Some(phys) = self.direct_map.virt_to_phys(virt) else {
            return;
        };
        let pages = size / (PAGE_SIZE_4K as usize);
        let _ = self.frames.dealloc_contiguous(phys, pages);
    }
}

// SAFETY: `DirectMapFrameProvider::new` guarantees every allocated physical
// frame is mapped writable at `direct_map.phys_to_virt(phys)` and stays valid
// until `free_pages` returns the frames to `self.frames`.
unsafe impl<B: AsRef<[u64]> + AsMut<[u64]>> PageProvider for DirectMapFrameProvider<'_, B> {
    fn alloc_pages(&mut self, count: usize) -> Option<(NonNull<u8>, PhysAddr)> {
        let phys = self.frames.alloc_contiguous(count, 1)?;
        let Some(virt) = self.direct_map.phys_to_virt(phys) else {
            let _ = self.frames.dealloc_contiguous(phys, count);
            return None;
        };
        let ptr = ptr::with_exposed_provenance_mut::<u8>(virt.as_u64() as usize);
        NonNull::new(ptr).map(|nn| (nn, phys))
    }

    unsafe fn free_pages(&mut self, _virt: NonNull<u8>, phys: PhysAddr, count: usize) {
        let _ = self.frames.dealloc_contiguous(phys, count);
    }
}

impl<B: AsRef<[u64]> + AsMut<[u64]>> PageTableAccess for DirectMapFrameProvider<'_, B> {
    fn alloc_zeroed_table(&mut self) -> Option<PhysAddr> {
        let phys = self.frames.alloc_frame()?;
        let Some(virt) = self.direct_map.phys_to_virt(phys) else {
            let _ = self.frames.dealloc_frame(phys);
            return None;
        };
        let ptr = ptr::with_exposed_provenance_mut::<PageTable>(virt.as_u64() as usize);
        // SAFETY: `phys` is a freshly allocated, exclusively owned 4 KiB frame
        // mapped writable through `self.direct_map`.
        unsafe {
            ptr::write_bytes(ptr, 0, 1);
        }
        Some(phys)
    }

    fn table(&self, phys: PhysAddr) -> &PageTable {
        let virt = self
            .direct_map
            .phys_to_virt(phys)
            .expect("page table physical address outside direct map");
        let ptr = ptr::with_exposed_provenance::<PageTable>(virt.as_u64() as usize);
        // SAFETY: `phys` is an initialized 4 KiB-aligned page table mapped in
        // `self.direct_map`.
        unsafe { &*ptr }
    }

    fn table_mut(&mut self, phys: PhysAddr) -> &mut PageTable {
        let virt = self
            .direct_map
            .phys_to_virt(phys)
            .expect("page table physical address outside direct map");
        let ptr = ptr::with_exposed_provenance_mut::<PageTable>(virt.as_u64() as usize);
        // SAFETY: `&mut self` grants exclusive access to the page-table
        // hierarchy mapped in `self.direct_map`.
        unsafe { &mut *ptr }
    }
}
