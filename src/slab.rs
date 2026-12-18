//! Per-core shard slab allocator with lock-free cross-core remote-free stack
//! and physically contiguous DMA buffer pool.
//!
//! Each core owns one [`ShardHeap`] covering 8 power-of-two size classes
//! (`16..=2048` bytes). Local allocations and local frees perform zero atomic
//! operations. When another core frees an object originally allocated by this
//! shard (for example a message transferred over an `spsc_queue`), the freeing
//! core pushes the slot onto this shard's lock-free MPSC Treiber stack via a
//! single CAS; the owning core drains its remote stack in O(1) via
//! `swap(null, Acquire)`.

use core::{
    alloc::Layout,
    ptr::{self, NonNull},
    slice,
    sync::atomic::{AtomicPtr, Ordering},
};

use crate::addr::{PAGE_SIZE_4K, PhysAddr};

/// Power-of-two slab slot sizes managed by [`ShardHeap`].
pub const SLAB_CLASSES: [usize; 8] = [16, 32, 64, 128, 256, 512, 1024, 2048];

/// Number of slab size classes.
pub const NUM_SLAB_CLASSES: usize = SLAB_CLASSES.len();

/// Header placed at offset 0 of every 4 KiB slab page.
///
/// Strictly immutable after page initialization so any remote core can inspect
/// `owner_core` and `class_index` via `ptr & !0xFFF` without data races or
/// aliasing conflicts with the owning core.
#[derive(Debug)]
#[repr(C, align(64))]
struct SlabHeader {
    magic: u32,
    owner_core: u32,
    class_index: u8,
    slot_size: u16,
    slot_capacity: u16,
}

const SLAB_MAGIC: u32 = 0x474C_4D53; // "GLMS"

/// Intrusive free-list link stored inside unused slab slots (minimum slot size
/// is 16 bytes, alignment >= 8 bytes).
#[repr(C)]
struct FreeNode {
    next: *mut FreeNode,
}

/// Backing 4 KiB page source for [`ShardHeap`] and [`DmaPool`].
///
/// # Safety
///
/// Implementations must return 4 KiB-aligned, writable, exclusively owned
/// memory backing `[virt, virt + count * 4096)` that stays valid until
/// [`Self::free_pages`] is called with the same `(virt, phys, count)`.
pub unsafe trait PageProvider {
    /// Allocates `count` contiguous 4 KiB pages, returning `(virt, phys)`.
    fn alloc_pages(&mut self, count: usize) -> Option<(NonNull<u8>, PhysAddr)>;

    /// Releases `count` contiguous 4 KiB pages previously returned by
    /// [`Self::alloc_pages`].
    ///
    /// # Safety
    ///
    /// `(virt, phys, count)` must match an active allocation from this provider
    /// with no remaining live references.
    unsafe fn free_pages(&mut self, virt: NonNull<u8>, phys: PhysAddr, count: usize);
}

/// Selects the smallest slab size class capable of holding `layout`, or `None`
/// if `layout` exceeds `2048` bytes or requires alignment `> 2048`.
#[inline]
pub const fn slab_class_for(layout: Layout) -> Option<usize> {
    let needed = if layout.size() >= layout.align() {
        layout.size()
    } else {
        layout.align()
    };
    let mut idx = 0;
    while idx < NUM_SLAB_CLASSES {
        if needed <= SLAB_CLASSES[idx] {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

/// Per-core lock-free remote-free receiver for one [`ShardHeap`].
///
/// Kept in its own cache-line-aligned struct so remote cores pushing freed
/// slots onto `remote_head` can hold a shared `&RemoteFreeQueue` reference
/// without ever borrowing `&ShardHeap` mutably.
#[derive(Debug)]
#[repr(C, align(64))]
pub struct RemoteFreeQueue {
    owner_core: u32,
    remote_head: AtomicPtr<FreeNode>,
}

// SAFETY: `RemoteFreeQueue` synchronizes all cross-thread access through
// `AtomicPtr<FreeNode>` (MPSC Treiber push + single-consumer `swap(null)`).
unsafe impl Send for RemoteFreeQueue {}
unsafe impl Sync for RemoteFreeQueue {}

impl RemoteFreeQueue {
    /// Creates an empty [`RemoteFreeQueue`] owned by `owner_core`.
    pub const fn new(owner_core: u32) -> Self {
        Self {
            owner_core,
            remote_head: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// Logical core ID that owns this queue.
    #[inline]
    pub const fn owner_core(&self) -> u32 {
        self.owner_core
    }

    /// Pushes a freed slab slot onto the owning core's lock-free MPSC stack.
    ///
    /// # Safety
    ///
    /// `ptr` must be an active slab slot allocated from a [`ShardHeap`] owned
    /// by `self.owner_core`, no longer referenced by any caller, and not
    /// already freed.
    pub unsafe fn push_remote_free(&self, ptr: NonNull<u8>) {
        let node = ptr.as_ptr().cast::<FreeNode>();
        let mut head = self.remote_head.load(Ordering::Relaxed);
        loop {
            // SAFETY: `node` is an exclusively owned freed slot of size >= 16
            // bytes and alignment >= 16 bytes, valid for `FreeNode` writes.
            unsafe {
                (*node).next = head;
            }
            match self.remote_head.compare_exchange_weak(
                head,
                node,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => head = actual,
            }
        }
    }

    /// Atomically detaches the entire chain of remotely freed slots.
    #[inline]
    fn take_all(&self) -> *mut FreeNode {
        self.remote_head.swap(ptr::null_mut(), Ordering::Acquire)
    }
}

/// Reads the owning core ID from any live slab pointer in O(1) (`ptr & !0xFFF`).
///
/// # Safety
///
/// `ptr` must point to a slab slot allocated by a [`ShardHeap`].
#[inline]
pub unsafe fn slab_owner_core(ptr: NonNull<u8>) -> u32 {
    let page_base = (ptr.as_ptr() as usize) & !((PAGE_SIZE_4K as usize) - 1);
    let header_ptr = ptr::with_exposed_provenance::<SlabHeader>(page_base);
    // SAFETY: `SlabHeader` at offset 0 of every slab page is initialized before
    // any slot is handed out and remains strictly immutable thereafter.
    let header = unsafe { &*header_ptr };
    debug_assert_eq!(header.magic, SLAB_MAGIC);
    header.owner_core
}

/// Thread-per-core slab allocator shard owned exclusively by one CPU core.
#[derive(Debug)]
pub struct ShardHeap {
    owner_core: u32,
    local_free: [*mut FreeNode; NUM_SLAB_CLASSES],
    slab_pages: usize,
    live_allocations: usize,
}

impl ShardHeap {
    /// Creates an empty [`ShardHeap`] for `owner_core`.
    pub const fn new(owner_core: u32) -> Self {
        Self {
            owner_core,
            local_free: [ptr::null_mut(); NUM_SLAB_CLASSES],
            slab_pages: 0,
            live_allocations: 0,
        }
    }

    /// Logical core ID owning this shard.
    #[inline]
    pub const fn owner_core(&self) -> u32 {
        self.owner_core
    }

    /// Number of 4 KiB slab pages carved by this shard.
    #[inline]
    pub const fn slab_pages(&self) -> usize {
        self.slab_pages
    }

    /// Number of currently live allocations attributed to this shard (after
    /// draining remote frees).
    #[inline]
    pub const fn live_allocations(&self) -> usize {
        self.live_allocations
    }

    /// Drains all cross-core freed slots from `remote` back into this shard's
    /// local per-class free lists. Returns the number of reclaimed slots.
    pub fn drain_remote_frees(&mut self, remote: &RemoteFreeQueue) -> usize {
        debug_assert_eq!(remote.owner_core, self.owner_core);
        let mut node = remote.take_all();
        let mut reclaimed = 0usize;
        while !node.is_null() {
            // SAFETY: Every node detached from `remote` was exclusively pushed
            // by `push_remote_free` and is now owned by this shard.
            let next = unsafe { (*node).next };
            let page_base = (node as usize) & !((PAGE_SIZE_4K as usize) - 1);
            let header_ptr = ptr::with_exposed_provenance::<SlabHeader>(page_base);
            // SAFETY: `SlabHeader` is immutable after slab page initialization.
            let class_idx = unsafe {
                let h = &*header_ptr;
                debug_assert_eq!(h.magic, SLAB_MAGIC);
                debug_assert_eq!(h.owner_core, self.owner_core);
                h.class_index as usize
            };
            // SAFETY: Pushing back onto the local free list owned by this core.
            unsafe {
                (*node).next = self.local_free[class_idx];
            }
            self.local_free[class_idx] = node;
            self.live_allocations = self.live_allocations.saturating_sub(1);
            reclaimed += 1;
            node = next;
        }
        reclaimed
    }

    /// Allocates a slot satisfying `layout` from this shard, draining `remote`
    /// and/or requesting a fresh 4 KiB slab page from `pages` if needed.
    ///
    /// Returns `None` if `layout` exceeds `2048` bytes/alignment (callers
    /// should route large allocations directly to contiguous page allocation)
    /// or if `pages` is exhausted.
    pub fn alloc<P: PageProvider>(
        &mut self,
        layout: Layout,
        remote: &RemoteFreeQueue,
        pages: &mut P,
    ) -> Option<NonNull<u8>> {
        let class_idx = slab_class_for(layout)?;
        if self.local_free[class_idx].is_null() {
            self.drain_remote_frees(remote);
        }
        if self.local_free[class_idx].is_null() {
            self.refill_class(class_idx, pages)?;
        }
        let node = self.local_free[class_idx];
        debug_assert!(!node.is_null());
        // SAFETY: `node` was popped from this shard's exclusively owned local
        // free list and holds a valid `FreeNode`.
        let next = unsafe { (*node).next };
        self.local_free[class_idx] = next;
        self.live_allocations += 1;
        NonNull::new(node.cast::<u8>())
    }

    /// Returns a slot originally allocated from THIS shard back to its local
    /// free list with zero atomic operations.
    ///
    /// # Safety
    ///
    /// `ptr` must be an active allocation returned by `self.alloc` with no
    /// remaining references and must not have been freed already.
    pub unsafe fn dealloc_local(&mut self, ptr: NonNull<u8>) {
        let page_base = (ptr.as_ptr() as usize) & !((PAGE_SIZE_4K as usize) - 1);
        let header_ptr = ptr::with_exposed_provenance::<SlabHeader>(page_base);
        // SAFETY: `SlabHeader` at page offset 0 is immutable after init.
        let class_idx = unsafe {
            let h = &*header_ptr;
            debug_assert_eq!(h.magic, SLAB_MAGIC);
            debug_assert_eq!(h.owner_core, self.owner_core);
            h.class_index as usize
        };
        let node = ptr.as_ptr().cast::<FreeNode>();
        // SAFETY: `node` is an exclusively owned freed slot >= 16 bytes aligned.
        unsafe {
            (*node).next = self.local_free[class_idx];
        }
        self.local_free[class_idx] = node;
        self.live_allocations = self.live_allocations.saturating_sub(1);
    }

    fn refill_class<P: PageProvider>(&mut self, class_idx: usize, pages: &mut P) -> Option<()> {
        let slot_size = SLAB_CLASSES[class_idx];
        let (page_virt, _phys) = pages.alloc_pages(1)?;
        let base_ptr = page_virt.as_ptr();
        let base_addr = base_ptr.expose_provenance();
        debug_assert_eq!(
            base_addr & ((PAGE_SIZE_4K as usize) - 1),
            0,
            "PageProvider must return 4 KiB-aligned pages"
        );

        let first_offset = core::cmp::max(core::mem::size_of::<SlabHeader>(), slot_size);
        let first_offset = (first_offset + slot_size - 1) & !(slot_size - 1);
        let slot_capacity = (PAGE_SIZE_4K as usize - first_offset) / slot_size;
        debug_assert!(slot_capacity >= 1);

        // SAFETY: `base_ptr` points to a fresh, exclusively owned 4 KiB page
        // aligned to 4096 (>= 64), so writing `SlabHeader` at offset 0 and
        // linking disjoint `slot_size`-aligned slots inside `[first_offset, 4096)`
        // is in bounds and non-overlapping.
        unsafe {
            base_ptr.cast::<SlabHeader>().write(SlabHeader {
                magic: SLAB_MAGIC,
                owner_core: self.owner_core,
                class_index: class_idx as u8,
                slot_size: slot_size as u16,
                slot_capacity: slot_capacity as u16,
            });

            let mut head = self.local_free[class_idx];
            // Push in reverse so low addresses pop first.
            let mut idx = slot_capacity;
            while idx > 0 {
                idx -= 1;
                let off = first_offset + idx * slot_size;
                let node = base_ptr.add(off).cast::<FreeNode>();
                (*node).next = head;
                head = node;
            }
            self.local_free[class_idx] = head;
        }
        self.slab_pages += 1;
        Some(())
    }
}

/// 4 KiB-aligned, physically contiguous DMA buffer carrying both its virtual
/// pointer and physical bus address for NVMe PRPs and NIC/virtio rings.
#[derive(Debug)]
pub struct DmaBuffer {
    virt: NonNull<u8>,
    phys: PhysAddr,
    pages: usize,
    len: usize,
}

impl DmaBuffer {
    /// Creates a [`DmaBuffer`] from a raw contiguous page allocation.
    ///
    /// # Safety
    ///
    /// `virt` must point to `pages * 4096` writable, initialized (zeroed),
    /// physically contiguous bytes whose physical base is `phys`.
    #[inline]
    pub const unsafe fn from_raw(virt: NonNull<u8>, phys: PhysAddr, pages: usize) -> Self {
        Self {
            virt,
            phys,
            pages,
            len: 0,
        }
    }

    /// Physical base address for hardware descriptor programming.
    #[inline]
    pub const fn phys_addr(&self) -> PhysAddr {
        self.phys
    }

    /// Total capacity in bytes (`pages * 4096`).
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.pages * (PAGE_SIZE_4K as usize)
    }

    /// Number of backing 4 KiB pages.
    #[inline]
    pub const fn page_count(&self) -> usize {
        self.pages
    }

    /// Current valid payload length (`<= capacity()`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sets the logical payload length, clamping to `capacity()`.
    #[inline]
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.capacity(), "DmaBuffer length exceeds capacity");
        self.len = len;
    }

    /// Raw mutable pointer to the start of the DMA buffer.
    #[inline]
    pub const fn as_mut_ptr(&self) -> *mut u8 {
        self.virt.as_ptr()
    }

    /// Shared view over the entire backing DMA capacity.
    #[inline]
    pub fn as_full_slice(&self) -> &[u8] {
        // SAFETY: `self.virt` owns `self.capacity()` initialized bytes.
        unsafe { slice::from_raw_parts(self.virt.as_ptr(), self.capacity()) }
    }

    /// Mutable view over the entire backing DMA capacity.
    #[inline]
    pub fn as_full_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive access to all `self.capacity()` bytes.
        unsafe { slice::from_raw_parts_mut(self.virt.as_ptr(), self.capacity()) }
    }

    /// Shared view over `[0..self.len()]`.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.as_full_slice()[..self.len]
    }

    /// Mutable view over `[0..self.len()]`.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        let len = self.len;
        &mut self.as_full_slice_mut()[..len]
    }
}

/// Core-local DMA buffer pool allocating and recycling 4 KiB-aligned contiguous
/// [`DmaBuffer`]s directly from a [`PageProvider`].
#[derive(Debug)]
pub struct DmaPool<P: PageProvider> {
    provider: P,
    allocated_buffers: usize,
    allocated_pages: usize,
}

impl<P: PageProvider> DmaPool<P> {
    /// Creates a new [`DmaPool`] over `provider`.
    pub const fn new(provider: P) -> Self {
        Self {
            provider,
            allocated_buffers: 0,
            allocated_pages: 0,
        }
    }

    /// Allocates a zeroed, 4 KiB-aligned physically contiguous [`DmaBuffer`] of
    /// at least `min_bytes` capacity.
    pub fn alloc_zeroed(&mut self, min_bytes: usize) -> Option<DmaBuffer> {
        let pages = min_bytes.max(1).div_ceil(PAGE_SIZE_4K as usize);
        let (virt, phys) = self.provider.alloc_pages(pages)?;
        let cap = pages * (PAGE_SIZE_4K as usize);
        // SAFETY: `PageProvider` returned `cap` exclusively owned writable bytes.
        unsafe {
            ptr::write_bytes(virt.as_ptr(), 0, cap);
        }
        self.allocated_buffers += 1;
        self.allocated_pages += pages;
        // SAFETY: Buffer is zero-initialized, aligned, and owned by `DmaBuffer`.
        Some(unsafe { DmaBuffer::from_raw(virt, phys, pages) })
    }

    /// Returns a [`DmaBuffer`] back to the underlying [`PageProvider`].
    pub fn free(&mut self, buf: DmaBuffer) {
        self.allocated_buffers = self.allocated_buffers.saturating_sub(1);
        self.allocated_pages = self.allocated_pages.saturating_sub(buf.pages);
        // SAFETY: `buf` was created by `self.alloc_zeroed` from `self.provider`
        // and is consumed by value here.
        unsafe {
            self.provider.free_pages(buf.virt, buf.phys, buf.pages);
        }
    }

    /// Number of currently checked-out DMA buffers.
    #[inline]
    pub const fn allocated_buffers(&self) -> usize {
        self.allocated_buffers
    }

    /// Number of currently checked-out 4 KiB DMA pages.
    #[inline]
    pub const fn allocated_pages(&self) -> usize {
        self.allocated_pages
    }

    /// Shared access to the underlying [`PageProvider`].
    #[inline]
    pub const fn provider(&self) -> &P {
        &self.provider
    }

    /// Mutable access to the underlying [`PageProvider`].
    #[inline]
    pub fn provider_mut(&mut self) -> &mut P {
        &mut self.provider
    }
}

#[cfg(test)]
mod tests {
    use alloc::{sync::Arc, vec::Vec};
    use std::alloc::{alloc_zeroed, dealloc};
    use std::thread;

    use super::*;

    struct HostPageProvider {
        allocations: Vec<(NonNull<u8>, usize)>,
        next_phys: u64,
    }

    impl HostPageProvider {
        fn new() -> Self {
            Self {
                allocations: Vec::new(),
                next_phys: 0x0010_0000,
            }
        }
    }

    impl Drop for HostPageProvider {
        fn drop(&mut self) {
            for (ptr, pages) in self.allocations.drain(..) {
                let layout =
                    Layout::from_size_align(pages * PAGE_SIZE_4K as usize, PAGE_SIZE_4K as usize)
                        .unwrap();
                unsafe { dealloc(ptr.as_ptr(), layout) };
            }
        }
    }

    unsafe impl PageProvider for HostPageProvider {
        fn alloc_pages(&mut self, count: usize) -> Option<(NonNull<u8>, PhysAddr)> {
            let layout =
                Layout::from_size_align(count * PAGE_SIZE_4K as usize, PAGE_SIZE_4K as usize)
                    .ok()?;
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw)?;
            let phys = PhysAddr::new(self.next_phys);
            self.next_phys += (count as u64) * PAGE_SIZE_4K;
            self.allocations.push((ptr, count));
            Some((ptr, phys))
        }

        unsafe fn free_pages(&mut self, virt: NonNull<u8>, _phys: PhysAddr, count: usize) {
            if let Some(pos) = self
                .allocations
                .iter()
                .position(|&(p, c)| p == virt && c == count)
            {
                let (ptr, pages) = self.allocations.swap_remove(pos);
                let layout =
                    Layout::from_size_align(pages * PAGE_SIZE_4K as usize, PAGE_SIZE_4K as usize)
                        .unwrap();
                unsafe { dealloc(ptr.as_ptr(), layout) };
            }
        }
    }

    #[test]
    fn shard_heap_local_alloc_and_dealloc_all_classes() {
        let mut pages = HostPageProvider::new();
        let remote = RemoteFreeQueue::new(3);
        let mut heap = ShardHeap::new(3);

        for &size in &SLAB_CLASSES {
            let layout = Layout::from_size_align(size, size).unwrap();
            let ptr = heap.alloc(layout, &remote, &mut pages).unwrap();
            assert_eq!((ptr.as_ptr() as usize) % size, 0);
            assert_eq!(unsafe { slab_owner_core(ptr) }, 3);
            unsafe {
                ptr::write_bytes(ptr.as_ptr(), 0xA5, size);
                heap.dealloc_local(ptr);
            }
        }
        assert_eq!(heap.live_allocations(), 0);
        assert!(
            heap.alloc(
                Layout::from_size_align(4096, 8).unwrap(),
                &remote,
                &mut pages
            )
            .is_none()
        );
    }

    #[test]
    fn shard_heap_cross_core_remote_free_stress() {
        let mut pages = HostPageProvider::new();
        let remote = Arc::new(RemoteFreeQueue::new(0));
        let mut heap = ShardHeap::new(0);

        let layout = Layout::from_size_align(64, 64).unwrap();
        let mut ptrs = Vec::with_capacity(1024);
        for _ in 0..1024 {
            ptrs.push(heap.alloc(layout, &remote, &mut pages).unwrap().as_ptr() as usize);
        }
        assert_eq!(heap.live_allocations(), 1024);

        // Four remote worker threads push all 1024 slots concurrently back to core 0.
        let mut handles = Vec::new();
        for chunk in ptrs.chunks(256) {
            let batch: Vec<usize> = chunk.to_vec();
            let q = Arc::clone(&remote);
            handles.push(thread::spawn(move || {
                for addr in batch {
                    let ptr = NonNull::new(ptr::with_exposed_provenance_mut::<u8>(addr)).unwrap();
                    assert_eq!(unsafe { slab_owner_core(ptr) }, 0);
                    unsafe { q.push_remote_free(ptr) };
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let reclaimed = heap.drain_remote_frees(&remote);
        assert_eq!(reclaimed, 1024);
        assert_eq!(heap.live_allocations(), 0);

        // Re-allocating 1024 slots must reuse reclaimed slabs with zero new pages.
        let pages_before = heap.slab_pages();
        let mut reused = Vec::with_capacity(1024);
        for _ in 0..1024 {
            reused.push(heap.alloc(layout, &remote, &mut pages).unwrap());
        }
        assert_eq!(heap.slab_pages(), pages_before);
        for p in reused {
            unsafe { heap.dealloc_local(p) };
        }
        assert_eq!(heap.live_allocations(), 0);
    }

    #[test]
    fn dma_pool_alloc_write_and_free() {
        let mut pool = DmaPool::new(HostPageProvider::new());
        let mut buf = pool.alloc_zeroed(5000).unwrap();
        assert_eq!(buf.page_count(), 2);
        assert_eq!(buf.capacity(), 8192);
        assert!(buf.phys_addr().is_aligned(PAGE_SIZE_4K));
        assert!(buf.as_full_slice().iter().all(|&b| b == 0));

        buf.as_full_slice_mut()[..4].copy_from_slice(b"NVME");
        buf.set_len(4);
        assert_eq!(buf.as_slice(), b"NVME");
        assert_eq!(pool.allocated_buffers(), 1);
        assert_eq!(pool.allocated_pages(), 2);

        pool.free(buf);
        assert_eq!(pool.allocated_buffers(), 0);
        assert_eq!(pool.allocated_pages(), 0);
    }
}
