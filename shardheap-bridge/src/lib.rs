//! # `glommio-metal-shardheap`
//!
//! Connects [`shardheap`] (`LocalHeap`, `Arena`, `Reap`, `StackArena`, and
//! `#[global_allocator] ShardAlloc`) directly to [`glommio_metal_hal`] on bare
//! metal (`x86_64-unknown-none`, `x86_64-unknown-uefi`, `aarch64-unknown-none`).
//!
//! ## Wiring
//!
//! - **Page mapping (`map_aligned` / `unmap`)**: backed by a spin-locked
//!   [`PhysFrameAllocator`] + [`DirectMapOffset`] via
//!   [`DirectMapFrameProvider::map_aligned_zeroed`] and
//!   [`DirectMapFrameProvider::unmap_aligned`]. The same physical frame pool
//!   remains accessible to kernel subsystems (page tables, DMA rings, AP
//!   stacks) through [`with_frame_provider`].
//! - **Per-CPU shard pointer (`current_shard` / `set_current_shard`)**:
//!   stored directly inside [`PerCpuBlock::alloc_shard_ptr`], read via `%gs:0`
//!   (`IA32_GS_BASE`) on bare-metal `x86_64` and `TPIDR_EL1` on bare-metal
//!   `aarch64`.
//! - **Purge clock (`now_ms`)**: lock-free monotonic milliseconds derived from
//!   an optional [`TscCalibration`] installed via [`install_clock`] (returns
//!   `0` before calibration, cleanly disabling time-based purging).

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(test)]
extern crate std;

pub use shardheap;

use core::cell::UnsafeCell;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, Ordering};

use glommio_metal_hal::{
    DirectMapFrameProvider, addr::DirectMapOffset, frame_alloc::PhysFrameAllocator,
    per_cpu::PerCpuBlock, tsc::TscCalibration,
};
use shardheap::{BareMetalBackend, register_bare_metal_backend};

struct FramePoolState {
    frames: PhysFrameAllocator<&'static mut [u64]>,
    direct_map: DirectMapOffset,
}

struct SpinMutex<T> {
    locked: AtomicBool,
    value: UnsafeCell<T>,
}

// SAFETY: `SpinMutex` serializes all access to `value` via `Acquire`/`Release`
// atomic lock transitions.
unsafe impl<T: Send> Sync for SpinMutex<T> {}
// SAFETY: `SpinMutex` transfers ownership of `T` safely across cores.
unsafe impl<T: Send> Send for SpinMutex<T> {}

impl<T> SpinMutex<T> {
    const fn new(value: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
        struct UnlockGuard<'a>(&'a AtomicBool);
        impl Drop for UnlockGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = UnlockGuard(&self.locked);
        // SAFETY: `self.locked` was acquired above and stays held until `_guard` drops.
        f(unsafe { &mut *self.value.get() })
    }
}

struct ClockState {
    /// `0` = uninitialized, `1` = writing, `2` = ready.
    state: AtomicU8,
    value: UnsafeCell<(TscCalibration, u64)>,
}

// SAFETY: `value` is written once while `state == 1` and only read after `state`
// transitions to `2` with `Release`/`Acquire`.
unsafe impl Sync for ClockState {}

impl ClockState {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new((TscCalibration::from_hz(1_000_000_000).unwrap(), 0)),
        }
    }

    fn set(&self, calibration: TscCalibration, boot_ticks: u64) -> bool {
        if self
            .state
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        // SAFETY: exclusive writer while `state == 1`.
        unsafe {
            *self.value.get() = (calibration, boot_ticks);
        }
        self.state.store(2, Ordering::Release);
        true
    }

    #[inline]
    fn get(&self) -> Option<(TscCalibration, u64)> {
        if self.state.load(Ordering::Acquire) == 2 {
            // SAFETY: immutable once published with `state == 2`.
            Some(unsafe { *self.value.get() })
        } else {
            None
        }
    }
}

static FRAME_POOL: SpinMutex<Option<FramePoolState>> = SpinMutex::new(None);
static CLOCK: ClockState = ClockState::new();
static PER_CPU_READER: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static FATAL_HANDLER: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());

/// Reads the current core's pinned [`PerCpuBlock`] pointer from hardware
/// (`%gs:0` on bare-metal `x86_64`, `TPIDR_EL1` on bare-metal `aarch64`).
///
/// # Safety
///
/// The calling core must have already installed its initialized [`PerCpuBlock`]
/// (with [`PerCpuBlock::bind_self_ptr`] called) into `IA32_GS_BASE` or
/// `TPIDR_EL1`.
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "uefi")))]
#[inline(always)]
fn arch_current_per_cpu() -> *const PerCpuBlock {
    // SAFETY: Caller of `install` guarantees `IA32_GS_BASE` points to a pinned,
    // bound `PerCpuBlock` before any `ShardAlloc` operation on each core.
    let addr = unsafe { glommio_metal_hal::arch::x86_64::read_per_cpu_self_ptr() };
    ptr::with_exposed_provenance(addr)
}

#[cfg(all(target_arch = "aarch64", any(target_os = "none", target_os = "uefi")))]
#[inline(always)]
fn arch_current_per_cpu() -> *const PerCpuBlock {
    // SAFETY: Caller of `install` guarantees `TPIDR_EL1` points to a pinned
    // `PerCpuBlock` before any `ShardAlloc` operation on each core.
    let addr = unsafe { glommio_metal_hal::arch::aarch64::read_tpidr_el1() };
    ptr::with_exposed_provenance(addr)
}

#[inline(always)]
fn read_hardware_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        glommio_metal_hal::arch::x86_64::rdtsc()
    }
    #[cfg(target_arch = "aarch64")]
    {
        glommio_metal_hal::arch::aarch64::cntvct_el0()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

unsafe fn backend_map_aligned(size: usize, align: usize) -> Option<NonNull<u8>> {
    let block = current_per_cpu_block();
    let numa_node = if block.is_null() {
        None
    } else {
        // SAFETY: `current_per_cpu_block` returns a valid pinned `PerCpuBlock` for this core.
        Some(unsafe { (*block).numa_node() })
    };
    FRAME_POOL.with(|slot| {
        let state = slot.as_mut()?;
        // SAFETY: `install` / `install_with_hooks` guarantees all usable frames
        // in `state.frames` are mapped writable at `state.direct_map`.
        let mut provider =
            unsafe { DirectMapFrameProvider::new(&mut state.frames, state.direct_map) };
        match numa_node {
            Some(node) => provider.map_aligned_zeroed_in_numa(size, align, node, true),
            None => provider.map_aligned_zeroed(size, align),
        }
    })
}

unsafe fn backend_unmap(ptr: NonNull<u8>, size: usize, _align: usize) {
    FRAME_POOL.with(|slot| {
        if let Some(state) = slot.as_mut() {
            // SAFETY: `install` guarantees direct-map coverage; caller guarantees
            // `(ptr, size)` is a live mapping from `backend_map_aligned`.
            let mut provider =
                unsafe { DirectMapFrameProvider::new(&mut state.frames, state.direct_map) };
            unsafe { provider.unmap_aligned(ptr, size) };
        }
    });
}

fn backend_now_ms() -> u64 {
    let Some((cal, boot_ticks)) = CLOCK.get() else {
        return 0;
    };
    let delta = read_hardware_ticks().wrapping_sub(boot_ticks);
    cal.ticks_to_nanos(delta) / 1_000_000
}

#[inline(always)]
fn current_per_cpu_block() -> *const PerCpuBlock {
    let f_ptr = PER_CPU_READER.load(Ordering::Acquire);
    if f_ptr.is_null() {
        return ptr::null();
    }
    // SAFETY: `PER_CPU_READER` only ever stores a `fn() -> *const PerCpuBlock` pointer.
    let reader: fn() -> *const PerCpuBlock = unsafe { core::mem::transmute(f_ptr) };
    reader()
}

fn backend_current_shard() -> *mut () {
    let block = current_per_cpu_block();
    if block.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `current_per_cpu_block` returns a valid pinned `PerCpuBlock` for this core.
    let raw = unsafe { (*block).alloc_shard_ptr() };
    ptr::with_exposed_provenance_mut(raw)
}

fn backend_set_current_shard(ptr: *mut ()) {
    let block = current_per_cpu_block();
    if !block.is_null() {
        // SAFETY: `current_per_cpu_block` returns a valid pinned `PerCpuBlock` for this core.
        unsafe { (*block).set_alloc_shard_ptr(ptr.expose_provenance()) };
    }
}

fn backend_on_fatal(msg: &'static str) -> ! {
    let f_ptr = FATAL_HANDLER.load(Ordering::Acquire);
    if !f_ptr.is_null() {
        // SAFETY: `FATAL_HANDLER` only ever stores a `fn(&'static str) -> !` pointer.
        let handler: fn(&'static str) -> ! = unsafe { core::mem::transmute(f_ptr) };
        handler(msg);
    }
    panic!("{msg}")
}

static HAL_BACKEND: BareMetalBackend = BareMetalBackend {
    map_aligned: backend_map_aligned,
    unmap: backend_unmap,
    now_ms: backend_now_ms,
    current_shard: backend_current_shard,
    set_current_shard: backend_set_current_shard,
    on_fatal: Some(backend_on_fatal),
};

/// Installs the [`glommio_metal_hal`] frame allocator and hardware per-CPU
/// backend (`%gs:0` on bare-metal `x86_64`, `TPIDR_EL1` on bare-metal
/// `aarch64`) into [`shardheap`].
///
/// After calling `install`, [`shardheap::ShardAlloc`] (including as
/// `#[global_allocator]`), [`shardheap::LocalHeap`], [`shardheap::Arena`],
/// [`shardheap::Reap`], and [`shardheap::Os`] are immediately active. The
/// underlying [`PhysFrameAllocator`] remains available for page tables and DMA
/// buffers via [`with_frame_provider`].
///
/// # Safety
///
/// - Every usable physical frame in `frames` must be mapped writable at
///   `direct_map.phys_to_virt(phys)` for the remainder of the kernel's life.
/// - Each CPU core must install its bound [`PerCpuBlock`] into `IA32_GS_BASE`
///   (`x86_64`) or `TPIDR_EL1` (`aarch64`) before executing any `ShardAlloc`
///   allocation or deallocation on that core.
/// - Do not invoke `ShardAlloc` or [`with_frame_provider`] from inside an
///   interrupt handler that could preempt a core holding the frame-pool lock.
#[cfg(any(
    all(target_arch = "x86_64", any(target_os = "none", target_os = "uefi")),
    all(target_arch = "aarch64", any(target_os = "none", target_os = "uefi"))
))]
pub unsafe fn install(
    frames: PhysFrameAllocator<&'static mut [u64]>,
    direct_map: DirectMapOffset,
    on_fatal: Option<fn(&'static str) -> !>,
) {
    // SAFETY: caller upholds direct-map, per-CPU register, and non-ISR contracts.
    unsafe {
        install_with_hooks(frames, direct_map, arch_current_per_cpu, on_fatal);
    }
}

/// Installs the [`glommio_metal_hal`] frame allocator into [`shardheap`] using
/// a caller-supplied `current_per_cpu` reader and optional fatal handler.
///
/// Useful on custom targets or host-side verification tests where hardware
/// `%gs:0` / `TPIDR_EL1` registers are emulated.
///
/// # Safety
///
/// - Every usable physical frame in `frames` must be mapped writable at
///   `direct_map.phys_to_virt(phys)`.
/// - `current_per_cpu` must return either null or a valid, pinned
///   [`PerCpuBlock`] dedicated to the calling core/thread.
/// - Must not be called while allocations from a previously installed frame
///   allocator are still live.
pub unsafe fn install_with_hooks(
    frames: PhysFrameAllocator<&'static mut [u64]>,
    direct_map: DirectMapOffset,
    current_per_cpu: fn() -> *const PerCpuBlock,
    on_fatal: Option<fn(&'static str) -> !>,
) {
    FRAME_POOL.with(|slot| {
        *slot = Some(FramePoolState { frames, direct_map });
    });
    PER_CPU_READER.store(current_per_cpu as *mut (), Ordering::Release);
    if let Some(handler) = on_fatal {
        FATAL_HANDLER.store(handler as *mut (), Ordering::Release);
    } else {
        FATAL_HANDLER.store(ptr::null_mut(), Ordering::Release);
    }
    // SAFETY: `HAL_BACKEND` is `'static`, thread-safe via `FRAME_POOL`, and
    // upholds zero-initialized aligned mappings without re-entering `ShardAlloc`.
    unsafe {
        register_bare_metal_backend(&HAL_BACKEND);
    }
}

/// Attaches a calibrated monotonic TSC/arch-timer clock for `shardheap`'s
/// idle-segment purge epochs (`now_ms`).
///
/// May be called once during boot (before or after `install` or
/// [`install_with_hooks`]). Returns `true`
/// on the first registration and `false` if a clock was already installed.
pub fn install_clock(calibration: TscCalibration, boot_ticks: u64) -> bool {
    CLOCK.set(calibration, boot_ticks)
}

/// Executes `f` with exclusive access to the installed
/// [`DirectMapFrameProvider`], allowing kernel subsystems (`PageTableMapper`,
/// `DmaPool`, AP stack allocation) to share the exact same physical frame pool
/// as [`shardheap`].
///
/// Returns `None` if no frame allocator has been installed yet.
pub fn with_frame_provider<R>(
    f: impl FnOnce(&mut DirectMapFrameProvider<'_, &'static mut [u64]>) -> R,
) -> Option<R> {
    FRAME_POOL.with(|slot| {
        let state = slot.as_mut()?;
        // SAFETY: `install` / `install_with_hooks` guarantees all usable frames
        // in `state.frames` are mapped writable at `state.direct_map`.
        let mut provider =
            unsafe { DirectMapFrameProvider::new(&mut state.frames, state.direct_map) };
        Some(f(&mut provider))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::alloc::{Allocator, GlobalAlloc, Layout};
    use core::mem::MaybeUninit;
    use glommio_metal_hal::{
        addr::{PAGE_SIZE_4K, PhysAddr},
        memory_map::{MemoryMap, MemoryRegion, MemoryRegionKind},
        slab::PageProvider,
    };
    use shardheap::{Arena, HugePages, LocalHeap, ShardAlloc, StackArena};
    use std::alloc::System;

    std::thread_local! {
        static HOST_PER_CPU: PerCpuBlock = const { PerCpuBlock::new(0, 0, 0) };
    }

    fn host_current_per_cpu() -> *const PerCpuBlock {
        HOST_PER_CPU.with(core::ptr::from_ref)
    }

    #[test]
    fn hal_bridge_drives_local_heap_region_shard_alloc_and_dma_pool() {
        // Reserve a 16 MiB 2 MiB-aligned host buffer pretending to be physical RAM.
        const RAM_BYTES: usize = 16 << 20;
        let ram_layout = Layout::from_size_align(RAM_BYTES, 2 << 20).unwrap();
        // SAFETY: valid layout.
        let ram_base = NonNull::new(unsafe { System.alloc_zeroed(ram_layout) }).unwrap();
        let ram_addr = ram_base.as_ptr().expose_provenance() as u64;

        let mut map = MemoryMap::new();
        map.push(MemoryRegion::new(
            PhysAddr::new(ram_addr),
            RAM_BYTES as u64,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.normalize().unwrap();

        // Static-lifetime bitmap slice leaked once for the test fixture.
        let words = PhysFrameAllocator::<&mut [u64]>::required_bitmap_words(&map);
        let bitmap: &'static mut [u64] = std::vec![0u64; words].leak();
        let frames = PhysFrameAllocator::from_memory_map(&map, bitmap);

        // SAFETY: `ram_base..ram_base + RAM_BYTES` is identity-mapped writable host RAM,
        // and `host_current_per_cpu` returns a valid thread-local `PerCpuBlock`.
        unsafe {
            install_with_hooks(
                frames,
                DirectMapOffset::identity(ram_addr + RAM_BYTES as u64),
                host_current_per_cpu,
                None,
            );
        }
        let cal = TscCalibration::from_hz(3_000_000_000).unwrap();
        let _ = install_clock(cal, read_hardware_ticks());

        // 1. LocalHeap + Arena + Reap + StackArena backed by HAL physical frames.
        let local = LocalHeap::new();
        let mut vec_in_local: std::vec::Vec<u64, &LocalHeap> = std::vec::Vec::new_in(&local);
        for i in 0..1024u64 {
            vec_in_local.push(i * 3);
        }
        assert_eq!(vec_in_local[1023], 3069);

        let arena = Arena::new_in(&local);
        let ab = arena
            .allocate(Layout::from_size_align(256, 64).unwrap())
            .unwrap();
        assert_eq!(ab.as_ptr().cast::<u8>().addr() % 64, 0);

        let reap = local.reap();
        let rb = reap
            .allocate(Layout::from_size_align(128, 16).unwrap())
            .unwrap();
        // SAFETY: allocated above.
        unsafe { reap.deallocate(rb.cast(), Layout::from_size_align(128, 16).unwrap()) };

        let mut stack_buf = [MaybeUninit::<u8>::uninit(); 128];
        let stack_arena = StackArena::with_fallback(&mut stack_buf, &local);
        let sb = stack_arena
            .allocate(Layout::from_size_align(64, 8).unwrap())
            .unwrap();
        assert!(stack_arena.contains(sb.as_ptr().cast()));
        // SAFETY: allocated above.
        unsafe { stack_arena.deallocate(sb.cast(), Layout::from_size_align(64, 8).unwrap()) };
        drop(vec_in_local);
        drop(arena);
        drop(local);

        // 2. Fixed DMA-pinnable region via `LocalHeap::with_region`.
        let reg_heap = LocalHeap::with_region(2 << 20, HugePages::Auto).unwrap();
        let reg_blk = reg_heap
            .allocate(Layout::from_size_align(4096, 64).unwrap())
            .unwrap();
        assert!(reg_heap.in_region(reg_blk.as_ptr().cast()));
        // SAFETY: allocated above.
        unsafe { reg_heap.deallocate(reg_blk.cast(), Layout::from_size_align(4096, 64).unwrap()) };
        drop(reg_heap);

        // 3. ShardAlloc through `PerCpuBlock::alloc_shard_ptr` + cross-thread remote free.
        let shard = ShardAlloc::new();
        let l = Layout::from_size_align(256, 32).unwrap();
        // SAFETY: nonzero size layout.
        let p = unsafe { shard.alloc_zeroed(l) };
        assert!(!p.is_null());
        assert_ne!(HOST_PER_CPU.with(PerCpuBlock::alloc_shard_ptr), 0);
        // SAFETY: valid live ShardAlloc block.
        assert!(unsafe { ShardAlloc::usable_size(NonNull::new(p).unwrap()) } >= 256);

        struct SendBlock(NonNull<u8>, Layout);
        // SAFETY: exclusive ownership moved to worker thread.
        unsafe impl Send for SendBlock {}
        let blk = SendBlock(NonNull::new(p).unwrap(), l);
        std::thread::spawn(move || {
            let blk = blk;
            let SendBlock(ptr, layout) = blk;
            let remote = ShardAlloc::new();
            // SAFETY: valid block from another thread's ShardAlloc.
            unsafe { remote.deallocate(ptr, layout) };
            ShardAlloc::park_current_core();
        })
        .join()
        .unwrap();
        ShardAlloc::maintain();
        ShardAlloc::trim();

        // 4. Shared frame pool still serves kernel page/DMA allocations cleanly.
        let dma_ok = with_frame_provider(|provider| {
            let (virt, phys) = provider.alloc_pages(1).expect("alloc_pages");
            assert_eq!(phys.as_u64() % PAGE_SIZE_4K, 0);
            // SAFETY: active 1-page allocation from `provider`.
            unsafe { provider.free_pages(virt, phys, 1) };
            true
        });
        assert_eq!(dma_ok, Some(true));
    }
}
