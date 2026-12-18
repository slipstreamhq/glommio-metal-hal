//! Cache-line-aligned per-CPU control block backing `GS_BASE` (x86_64) and
//! `TPIDR_EL1` (aarch64).
//!
//! Storing `self_ptr` at offset `0` lets x86_64 read the current core's
//! [`PerCpuBlock`] pointer in a single `mov rax, gs:[0]` instruction.
//! `executor_context` directly backs `glommio_core::executor::LocalContextSlot`,
//! and `alloc_shard_ptr` provides an O(1) per-CPU slot for thread-per-core
//! allocators such as `shardheap`.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Cache-line-padded atomic boolean keeping cross-core wake flags isolated
/// from hot core-local fields so awake cores experience zero false sharing.
#[derive(Debug)]
#[repr(C, align(64))]
pub struct CachePaddedBool(AtomicBool);

impl CachePaddedBool {
    /// Creates a new [`CachePaddedBool`].
    #[inline]
    pub const fn new(value: bool) -> Self {
        Self(AtomicBool::new(value))
    }

    /// Shared access to the inner [`AtomicBool`].
    #[inline]
    pub const fn inner(&self) -> &AtomicBool {
        &self.0
    }
}

/// Per-core control block installed into `IA32_GS_BASE` (x86_64) or
/// `TPIDR_EL1` (aarch64).
///
/// Field layout places `self_ptr` at offset `0` so architecture code can fetch
/// the block's linear address via a single segment/system-register load.
#[derive(Debug)]
#[repr(C, align(64))]
pub struct PerCpuBlock {
    /// Linear address of this [`PerCpuBlock`] (`offset 0`, read via `%gs:0`).
    self_ptr: AtomicUsize,
    /// Contiguous logical core index (`0` = BSP).
    logical_id: u32,
    /// Hardware Local APIC / x2APIC / MPIDR identifier.
    apic_id: u32,
    /// NUMA proximity domain.
    numa_node: u16,
    /// Active executor context pointer (`glommio_core::executor::LocalContextSlot`).
    executor_context: AtomicUsize,
    /// Active per-core allocator shard record pointer (for `ShardHeap` or
    /// `shardheap::ShardAlloc`).
    alloc_shard_ptr: AtomicUsize,
    /// Cooperative preemption flag set by timer ISR or lazy deadline check.
    preempt_flag: AtomicBool,
    /// Nested interrupt depth (`0` = normal task/executor context).
    irq_depth: AtomicU32,
    /// Cache-line-isolated Dekker wake flag for cross-core IPIs.
    should_notify: CachePaddedBool,
}

impl PerCpuBlock {
    /// Creates a [`PerCpuBlock`] for the given core topology IDs.
    ///
    /// Call [`Self::bind_self_ptr`] once the block is placed at its final
    /// pinned address (before writing `IA32_GS_BASE` or `TPIDR_EL1`).
    pub const fn new(logical_id: u32, apic_id: u32, numa_node: u16) -> Self {
        Self {
            self_ptr: AtomicUsize::new(0),
            logical_id,
            apic_id,
            numa_node,
            executor_context: AtomicUsize::new(0),
            alloc_shard_ptr: AtomicUsize::new(0),
            preempt_flag: AtomicBool::new(false),
            irq_depth: AtomicU32::new(0),
            should_notify: CachePaddedBool::new(false),
        }
    }

    /// Records this block's own pinned virtual address at offset `0`.
    #[inline]
    pub fn bind_self_ptr(&self) {
        let addr = (self as *const Self) as usize;
        self.self_ptr.store(addr, Ordering::Release);
    }

    /// Returns the recorded self-pointer address at offset `0`.
    #[inline]
    pub fn self_ptr(&self) -> usize {
        self.self_ptr.load(Ordering::Acquire)
    }

    /// Contiguous logical core index (`0` = BSP).
    #[inline]
    pub const fn logical_id(&self) -> u32 {
        self.logical_id
    }

    /// Hardware Local APIC / x2APIC / MPIDR identifier.
    #[inline]
    pub const fn apic_id(&self) -> u32 {
        self.apic_id
    }

    /// NUMA proximity domain.
    #[inline]
    pub const fn numa_node(&self) -> u16 {
        self.numa_node
    }

    /// Reads the raw executor context pointer (`0` when unset).
    #[inline(always)]
    pub fn executor_context(&self) -> usize {
        self.executor_context.load(Ordering::Relaxed)
    }

    /// Replaces the raw executor context pointer, returning the previous value.
    #[inline(always)]
    pub fn swap_executor_context(&self, next: usize) -> usize {
        self.executor_context.swap(next, Ordering::Relaxed)
    }

    /// Reads the per-core allocator shard pointer (`0` when uninitialized).
    #[inline(always)]
    pub fn alloc_shard_ptr(&self) -> usize {
        self.alloc_shard_ptr.load(Ordering::Relaxed)
    }

    /// Installs the per-core allocator shard pointer.
    #[inline(always)]
    pub fn set_alloc_shard_ptr(&self, ptr: usize) {
        self.alloc_shard_ptr.store(ptr, Ordering::Relaxed);
    }

    /// Sets the cooperative preemption flag (safe to call from timer ISR).
    #[inline(always)]
    pub fn set_preempt(&self) {
        self.preempt_flag.store(true, Ordering::Release);
    }

    /// Reads the cooperative preemption flag.
    #[inline(always)]
    pub fn need_preempt(&self) -> bool {
        self.preempt_flag.load(Ordering::Acquire)
    }

    /// Clears the cooperative preemption flag, returning its prior state.
    #[inline(always)]
    pub fn clear_preempt(&self) -> bool {
        self.preempt_flag.swap(false, Ordering::AcqRel)
    }

    /// Increments interrupt nesting depth on ISR entry.
    #[inline(always)]
    pub fn enter_irq(&self) -> u32 {
        self.irq_depth.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Decrements interrupt nesting depth on ISR exit.
    #[inline(always)]
    pub fn exit_irq(&self) -> u32 {
        self.irq_depth.fetch_sub(1, Ordering::Relaxed) - 1
    }

    /// Returns whether this core is currently inside an interrupt handler.
    #[inline(always)]
    pub fn in_irq(&self) -> bool {
        self.irq_depth.load(Ordering::Relaxed) != 0
    }

    /// Returns a reference to the cache-line-isolated Dekker wake flag.
    #[inline]
    pub const fn should_notify_flag(&self) -> &AtomicBool {
        self.should_notify.inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_cpu_block_layout_and_slots() {
        assert_eq!(core::mem::offset_of!(PerCpuBlock, self_ptr), 0);
        assert!(core::mem::offset_of!(PerCpuBlock, should_notify) >= 64);

        let block = PerCpuBlock::new(2, 4, 1);
        block.bind_self_ptr();
        assert_eq!(block.self_ptr(), (&block as *const PerCpuBlock) as usize);
        assert_eq!(block.logical_id(), 2);
        assert_eq!(block.apic_id(), 4);
        assert_eq!(block.numa_node(), 1);

        assert_eq!(block.swap_executor_context(0x1234), 0);
        assert_eq!(block.executor_context(), 0x1234);
        assert_eq!(block.swap_executor_context(0), 0x1234);

        block.set_alloc_shard_ptr(0xABCD);
        assert_eq!(block.alloc_shard_ptr(), 0xABCD);

        assert!(!block.need_preempt());
        block.set_preempt();
        assert!(block.need_preempt());
        assert!(block.clear_preempt());
        assert!(!block.need_preempt());

        assert!(!block.in_irq());
        assert_eq!(block.enter_irq(), 1);
        assert!(block.in_irq());
        assert_eq!(block.exit_irq(), 0);
        assert!(!block.in_irq());
    }
}
