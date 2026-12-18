//! Bitmap physical 4 KiB frame allocator with aligned contiguous DMA/hugepage
//! allocation, NUMA-local preference, and double-free detection.

#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::{boxed::Box, vec};

use crate::{
    addr::{PAGE_SIZE_4K, PageSize, PhysAddr},
    memory_map::{MemoryMap, MemoryRegionKind},
};

/// Maximum number of disjoint usable physical ranges tracked by one
/// [`PhysFrameAllocator`].
pub const MAX_TRACKED_RANGES: usize = 64;

/// Errors returned by physical frame deallocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    /// Address is not aligned to 4 KiB.
    Unaligned,
    /// Address or contiguous run falls outside tracked usable RAM.
    OutOfRange,
    /// One or more frames in the range were already free.
    DoubleFree,
    /// Requested zero frames for a contiguous deallocation.
    ZeroCount,
}

#[derive(Debug, Clone, Copy, Default)]
struct TrackedRange {
    base_frame: u64,
    frame_count: usize,
    bitmap_offset: usize,
    numa_node: u16,
}

/// Bitmap-backed physical 4 KiB frame allocator.
///
/// Packs 1 bit per usable 4 KiB physical frame (`0` = free, `1` = allocated)
/// without wasting bitmap bits on PCIe/MMIO holes. Works with zero heap
/// allocation over a static/stack `[u64; N]` or `&mut [u64]` slice, or with a
/// heap-allocated `Box<[u64]>` when the `alloc` feature is enabled.
#[derive(Debug)]
pub struct PhysFrameAllocator<B> {
    bitmap: B,
    ranges: [TrackedRange; MAX_TRACKED_RANGES],
    range_count: usize,
    total_frames: usize,
    free_frames: usize,
}

impl<B: AsRef<[u64]> + AsMut<[u64]>> PhysFrameAllocator<B> {
    /// Computes the number of `u64` bitmap words needed to track every usable
    /// 4 KiB frame in `memory_map` (up to [`MAX_TRACKED_RANGES`] regions).
    pub fn required_bitmap_words(memory_map: &MemoryMap) -> usize {
        let mut total = 0usize;
        for (idx, r) in memory_map.usable_regions().enumerate() {
            if idx >= MAX_TRACKED_RANGES {
                break;
            }
            let Some(start) = r.start.align_up(PAGE_SIZE_4K) else {
                continue;
            };
            let end = r.end_u64() & !(PAGE_SIZE_4K - 1);
            if end <= start.as_u64() {
                continue;
            }
            let frames = ((end - start.as_u64()) / PAGE_SIZE_4K) as usize;
            total = total.saturating_add(frames);
        }
        total.div_ceil(64)
    }

    /// Finds a contiguous 4 KiB-aligned usable physical range (at `>= 1 MiB`
    /// when available, otherwise `>= 4 KiB`) large enough to hold the dynamic
    /// frame bitmap for **all** usable RAM in `memory_map`.
    ///
    /// Returns `(bitmap_phys, bitmap_pages, bitmap_words)`. Callers map
    /// `bitmap_phys` as `&'static mut [u64]` of length `bitmap_words`, construct
    /// [`Self::from_memory_map`], and immediately call
    /// `mark_allocated(bitmap_phys, bitmap_pages)` so the bitmap never hands out
    /// its own backing frames.
    pub fn find_bootstrap_bitmap_region(
        memory_map: &MemoryMap,
    ) -> Option<(PhysAddr, usize, usize)> {
        let words = Self::required_bitmap_words(memory_map).max(1);
        let bytes = words.checked_mul(core::mem::size_of::<u64>())?;
        let pages = bytes.div_ceil(PAGE_SIZE_4K as usize);
        let needed_bytes = (pages as u64).checked_mul(PAGE_SIZE_4K)?;

        for min_base in [0x0010_0000u64, PAGE_SIZE_4K] {
            for r in memory_map.usable_regions() {
                let start = r.start.as_u64().max(min_base);
                let aligned = (start.saturating_add(PAGE_SIZE_4K - 1)) & !(PAGE_SIZE_4K - 1);
                let end = r.end_u64() & !(PAGE_SIZE_4K - 1);
                if end > aligned && (end - aligned) >= needed_bytes {
                    return Some((PhysAddr::try_new(aligned)?, pages, words));
                }
            }
        }
        None
    }

    /// Initializes a [`PhysFrameAllocator`] from a normalized [`MemoryMap`]
    /// using caller-provided `bitmap` storage.
    ///
    /// If `bitmap` holds fewer bits than total usable RAM, tracking stops once
    /// the bitmap capacity is reached (extra frames remain safely untracked).
    /// Frame `0` (physical address `0x0`, the null/IVT page) is never handed
    /// out even if firmware marked it usable.
    pub fn from_memory_map(memory_map: &MemoryMap, mut bitmap: B) -> Self {
        let words = bitmap.as_mut();
        words.fill(0);
        let max_bits = words.len().saturating_mul(64);

        let mut ranges = [TrackedRange::default(); MAX_TRACKED_RANGES];
        let mut range_count = 0usize;
        let mut bit_cursor = 0usize;

        for r in memory_map.regions() {
            if r.kind != MemoryRegionKind::Usable || range_count >= MAX_TRACKED_RANGES {
                continue;
            }
            let Some(mut start) = r.start.align_up(PAGE_SIZE_4K) else {
                continue;
            };
            // Never allocate physical page 0 (real-mode IVT / null sentinel).
            if start.as_u64() == 0 {
                start = PhysAddr::new(PAGE_SIZE_4K);
            }
            let end = r.end_u64() & !(PAGE_SIZE_4K - 1);
            if end <= start.as_u64() {
                continue;
            }
            let remaining_bits = max_bits.saturating_sub(bit_cursor);
            if remaining_bits == 0 {
                break;
            }
            let available = ((end - start.as_u64()) / PAGE_SIZE_4K) as usize;
            let tracked = available.min(remaining_bits);
            if tracked == 0 {
                continue;
            }
            ranges[range_count] = TrackedRange {
                base_frame: start.frame_number(),
                frame_count: tracked,
                bitmap_offset: bit_cursor,
                numa_node: r.numa_node,
            };
            range_count += 1;
            bit_cursor += tracked;
        }

        Self {
            bitmap,
            ranges,
            range_count,
            total_frames: bit_cursor,
            free_frames: bit_cursor,
        }
    }

    /// Total number of tracked 4 KiB frames.
    #[inline]
    pub const fn total_frames(&self) -> usize {
        self.total_frames
    }

    /// Number of currently free 4 KiB frames.
    #[inline]
    pub const fn free_frames(&self) -> usize {
        self.free_frames
    }

    /// Number of currently allocated 4 KiB frames.
    #[inline]
    pub const fn used_frames(&self) -> usize {
        self.total_frames - self.free_frames
    }

    /// Allocates a single 4 KiB physical frame from any NUMA node.
    pub fn alloc_frame(&mut self) -> Option<PhysAddr> {
        self.alloc_contiguous(1, 1)
    }

    /// Allocates a single 4 KiB physical frame preferring `numa_node` (falling
    /// back to any other NUMA node if `fallback` is `true`).
    pub fn alloc_frame_in_numa(&mut self, numa_node: u16, fallback: bool) -> Option<PhysAddr> {
        self.alloc_contiguous_in_numa(1, 1, numa_node, fallback)
    }

    /// Allocates one 2 MiB-aligned physically contiguous hugepage (512 frames).
    pub fn alloc_huge_2mib(&mut self) -> Option<PhysAddr> {
        let frames = PageSize::Size2MiB.frames_4k();
        self.alloc_contiguous(frames, frames)
    }

    /// Allocates `count` physically contiguous 4 KiB frames whose starting
    /// frame number is aligned to `align_frames` (must be a non-zero power of
    /// two).
    pub fn alloc_contiguous(&mut self, count: usize, align_frames: usize) -> Option<PhysAddr> {
        if count == 0 || !align_frames.is_power_of_two() || self.free_frames < count {
            return None;
        }
        for i in 0..self.range_count {
            if let Some(addr) = self.alloc_in_range(i, count, align_frames) {
                return Some(addr);
            }
        }
        None
    }

    /// Allocates `count` physically contiguous 4 KiB frames aligned to
    /// `align_frames`, searching ranges in `numa_node` first.
    pub fn alloc_contiguous_in_numa(
        &mut self,
        count: usize,
        align_frames: usize,
        numa_node: u16,
        fallback: bool,
    ) -> Option<PhysAddr> {
        if count == 0 || !align_frames.is_power_of_two() || self.free_frames < count {
            return None;
        }
        for i in 0..self.range_count {
            if self.ranges[i].numa_node == numa_node
                && let Some(addr) = self.alloc_in_range(i, count, align_frames)
            {
                return Some(addr);
            }
        }
        if fallback {
            for i in 0..self.range_count {
                if self.ranges[i].numa_node != numa_node
                    && let Some(addr) = self.alloc_in_range(i, count, align_frames)
                {
                    return Some(addr);
                }
            }
        }
        None
    }

    /// Marks an existing physical range `[start, start + count * 4096)` as
    /// allocated (for example to reserve frames already occupied by the kernel
    /// or early structures). Returns how many previously free frames were
    /// marked allocated.
    pub fn mark_allocated(&mut self, start: PhysAddr, count: usize) -> usize {
        if !start.is_aligned(PAGE_SIZE_4K) || count == 0 {
            return 0;
        }
        let first_frame = start.frame_number();
        let last_frame = first_frame.saturating_add(count as u64);
        let mut marked = 0usize;

        for i in 0..self.range_count {
            let r = self.ranges[i];
            let r_end = r.base_frame + r.frame_count as u64;
            let overlap_start = first_frame.max(r.base_frame);
            let overlap_end = last_frame.min(r_end);
            if overlap_start >= overlap_end {
                continue;
            }
            for f in overlap_start..overlap_end {
                let bit = r.bitmap_offset + (f - r.base_frame) as usize;
                if !self.is_bit_set(bit) {
                    self.set_bit(bit);
                    self.free_frames -= 1;
                    marked += 1;
                }
            }
        }
        marked
    }

    /// Frees a single 4 KiB physical frame.
    pub fn dealloc_frame(&mut self, addr: PhysAddr) -> Result<(), FrameError> {
        self.dealloc_contiguous(addr, 1)
    }

    /// Frees `count` physically contiguous 4 KiB frames starting at `addr`.
    ///
    /// Validates alignment, range bounds, and allocated state for every frame
    /// before clearing any bit so errors leave allocator state untouched.
    pub fn dealloc_contiguous(&mut self, addr: PhysAddr, count: usize) -> Result<(), FrameError> {
        if count == 0 {
            return Err(FrameError::ZeroCount);
        }
        if !addr.is_aligned(PAGE_SIZE_4K) {
            return Err(FrameError::Unaligned);
        }
        let frame = addr.frame_number();
        let range = self
            .find_range_containing(frame, count)
            .ok_or(FrameError::OutOfRange)?;
        let start_bit = range.bitmap_offset + (frame - range.base_frame) as usize;

        for offset in 0..count {
            if !self.is_bit_set(start_bit + offset) {
                return Err(FrameError::DoubleFree);
            }
        }
        for offset in 0..count {
            self.clear_bit(start_bit + offset);
        }
        self.free_frames += count;
        Ok(())
    }

    fn find_range_containing(&self, frame: u64, count: usize) -> Option<TrackedRange> {
        let end = frame.checked_add(count as u64)?;
        for &r in &self.ranges[..self.range_count] {
            let r_end = r.base_frame + r.frame_count as u64;
            if frame >= r.base_frame && end <= r_end {
                return Some(r);
            }
        }
        None
    }

    fn alloc_in_range(
        &mut self,
        range_idx: usize,
        count: usize,
        align_frames: usize,
    ) -> Option<PhysAddr> {
        let r = self.ranges[range_idx];
        if r.frame_count < count {
            return None;
        }

        // Fast path for single-frame unaligned allocation: scan word-by-word.
        if count == 1 && align_frames == 1 {
            let mut rel = 0usize;
            while rel < r.frame_count {
                let bit = r.bitmap_offset + rel;
                let word_idx = bit / 64;
                let bit_in_word = bit % 64;
                let word = self.bitmap.as_ref()[word_idx];
                let shifted = word >> bit_in_word;
                let available_in_word = (64 - bit_in_word).min(r.frame_count - rel);
                let mask = if available_in_word == 64 {
                    u64::MAX
                } else {
                    (1u64 << available_in_word) - 1
                };
                if (shifted & mask) != mask {
                    let free_off = (shifted | !mask).trailing_ones() as usize;
                    let chosen_rel = rel + free_off;
                    self.set_bit(r.bitmap_offset + chosen_rel);
                    self.free_frames -= 1;
                    return PhysAddr::from_frame_number(r.base_frame + chosen_rel as u64);
                }
                rel += available_in_word;
            }
            return None;
        }

        // General aligned contiguous run search.
        let align = align_frames as u64;
        let rem = r.base_frame & (align - 1);
        let first_aligned_rel = if rem == 0 { 0 } else { (align - rem) as usize };

        let mut candidate = first_aligned_rel;
        while candidate.saturating_add(count) <= r.frame_count {
            let mut blocked_at: Option<usize> = None;
            for offset in 0..count {
                if self.is_bit_set(r.bitmap_offset + candidate + offset) {
                    blocked_at = Some(offset);
                    break;
                }
            }
            match blocked_at {
                None => {
                    for offset in 0..count {
                        self.set_bit(r.bitmap_offset + candidate + offset);
                    }
                    self.free_frames -= count;
                    return PhysAddr::from_frame_number(r.base_frame + candidate as u64);
                }
                Some(off) => {
                    // Advance to the next aligned offset strictly past `candidate + off`.
                    let next_min = candidate + off + 1;
                    let steps = (next_min - first_aligned_rel).div_ceil(align_frames);
                    candidate = first_aligned_rel + steps * align_frames;
                }
            }
        }
        None
    }

    #[inline]
    fn is_bit_set(&self, bit: usize) -> bool {
        (self.bitmap.as_ref()[bit / 64] & (1u64 << (bit % 64))) != 0
    }

    #[inline]
    fn set_bit(&mut self, bit: usize) {
        self.bitmap.as_mut()[bit / 64] |= 1u64 << (bit % 64);
    }

    #[inline]
    fn clear_bit(&mut self, bit: usize) {
        self.bitmap.as_mut()[bit / 64] &= !(1u64 << (bit % 64));
    }
}

#[cfg(feature = "alloc")]
impl PhysFrameAllocator<Box<[u64]>> {
    /// Creates a heap-backed [`PhysFrameAllocator`] sized exactly to cover all
    /// usable frames in `memory_map`.
    pub fn from_memory_map_boxed(memory_map: &MemoryMap) -> Self {
        let words = Self::required_bitmap_words(memory_map);
        let bitmap = vec![0u64; words].into_boxed_slice();
        Self::from_memory_map(memory_map, bitmap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_map::MemoryRegion;

    #[test]
    fn alloc_free_hugepage_and_double_free_detection() {
        let mut map = MemoryMap::new();
        map.push(MemoryRegion::new(
            PhysAddr::new(0x0010_0000),
            0x0050_0000, // 5 MiB: spans 0x20_0000..0x60_0000 (two 2 MiB hugepages)
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.normalize().unwrap();

        let words = PhysFrameAllocator::<&mut [u64]>::required_bitmap_words(&map);
        let mut bitmap = alloc::vec![0u64; words];
        let mut alloc = PhysFrameAllocator::from_memory_map(&map, &mut bitmap[..]);
        let initial_free = alloc.free_frames();
        assert_eq!(initial_free, (0x50_0000 / PAGE_SIZE_4K) as usize);

        let f0 = alloc.alloc_frame().unwrap();
        assert_eq!(f0, PhysAddr::new(0x0010_0000));

        let huge1 = alloc.alloc_huge_2mib().unwrap();
        assert_eq!(huge1, PhysAddr::new(0x0020_0000));
        assert!(huge1.is_page_aligned(PageSize::Size2MiB));

        let huge2 = alloc.alloc_huge_2mib().unwrap();
        assert_eq!(huge2, PhysAddr::new(0x0040_0000));

        // No 3rd 2 MiB hugepage fits.
        assert!(alloc.alloc_huge_2mib().is_none());

        // Free and detect double free.
        alloc.dealloc_frame(f0).unwrap();
        assert_eq!(alloc.dealloc_frame(f0), Err(FrameError::DoubleFree));
        assert_eq!(
            alloc.dealloc_frame(PhysAddr::new(0x0010_0001)),
            Err(FrameError::Unaligned)
        );

        alloc
            .dealloc_contiguous(huge1, PageSize::Size2MiB.frames_4k())
            .unwrap();
        alloc
            .dealloc_contiguous(huge2, PageSize::Size2MiB.frames_4k())
            .unwrap();
        assert_eq!(alloc.free_frames(), initial_free);
    }

    #[test]
    fn numa_local_preference_and_fallback() {
        let mut map = MemoryMap::new();
        map.push(MemoryRegion::with_numa(
            PhysAddr::new(0x10_0000),
            2 * PAGE_SIZE_4K,
            MemoryRegionKind::Usable,
            0,
        ))
        .unwrap();
        map.push(MemoryRegion::with_numa(
            PhysAddr::new(0x100_0000),
            2 * PAGE_SIZE_4K,
            MemoryRegionKind::Usable,
            1,
        ))
        .unwrap();
        map.normalize().unwrap();

        let mut bitmap = [0u64; 1];
        let mut alloc = PhysFrameAllocator::from_memory_map(&map, &mut bitmap[..]);

        let a = alloc.alloc_frame_in_numa(1, false).unwrap();
        assert_eq!(a, PhysAddr::new(0x100_0000));
        let b = alloc.alloc_frame_in_numa(1, false).unwrap();
        assert_eq!(b, PhysAddr::new(0x100_1000));
        // Node 1 is exhausted without fallback.
        assert!(alloc.alloc_frame_in_numa(1, false).is_none());
        // With fallback enabled, spills to node 0.
        let c = alloc.alloc_frame_in_numa(1, true).unwrap();
        assert_eq!(c, PhysAddr::new(0x10_0000));
    }

    #[test]
    fn physical_page_zero_is_never_allocated() {
        let mut map = MemoryMap::new();
        map.push(MemoryRegion::new(
            PhysAddr::ZERO,
            2 * PAGE_SIZE_4K,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.normalize().unwrap();

        let mut bitmap = [0u64; 1];
        let mut alloc = PhysFrameAllocator::from_memory_map(&map, &mut bitmap[..]);
        assert_eq!(alloc.total_frames(), 1);
        assert_eq!(alloc.alloc_frame(), Some(PhysAddr::new(PAGE_SIZE_4K)));
        assert_eq!(alloc.alloc_frame(), None);
    }
}
