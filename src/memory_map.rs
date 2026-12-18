//! Fixed-capacity early-boot physical memory map with overlap resolution,
//! coalescing, and NUMA domain tagging.

#![forbid(unsafe_code)]

use crate::addr::{PAGE_SIZE_4K, PhysAddr};

/// Maximum number of regions stored inline in a [`MemoryMap`] without heap
/// allocation.
pub const MAX_MEMORY_REGIONS: usize = 256;

/// Classification of a physical memory range reported by firmware or bootloader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRegionKind {
    /// General-purpose usable RAM available to the allocator.
    Usable,
    /// Persistent memory (NVDIMM / CXL).
    PersistentMemory,
    /// ACPI tables that become usable once parsed.
    AcpiReclaimable,
    /// Bootloader code/data reclaimable after boot handoff completes.
    Bootloader,
    /// ACPI Non-Volatile Storage (must remain preserved).
    AcpiNvs,
    /// Firmware linear framebuffer.
    Framebuffer,
    /// Kernel / unikernel image and loaded modules.
    KernelAndModules,
    /// Memory-mapped I/O (PCIe BARs, Local APIC, IO-APIC, ECAM).
    Mmio,
    /// Firmware or hardware reserved region (must never be allocated).
    Reserved,
}

impl MemoryRegionKind {
    /// Overlap resolution precedence (higher value wins when firmware reports
    /// overlapping ranges so reserved/MMIO ranges are never handed out as RAM).
    #[inline]
    pub const fn precedence(self) -> u8 {
        match self {
            Self::Usable => 1,
            Self::PersistentMemory => 2,
            Self::AcpiReclaimable => 3,
            Self::Bootloader => 4,
            Self::AcpiNvs => 5,
            Self::Framebuffer => 6,
            Self::KernelAndModules => 7,
            Self::Mmio => 8,
            Self::Reserved => 9,
        }
    }

    /// Returns whether this region kind counts toward installed physical RAM.
    #[inline]
    pub const fn is_ram(self) -> bool {
        matches!(
            self,
            Self::Usable | Self::AcpiReclaimable | Self::Bootloader | Self::KernelAndModules
        )
    }
}

/// A contiguous physical memory range `[start, start + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryRegion {
    /// Inclusive physical start address.
    pub start: PhysAddr,
    /// Length in bytes.
    pub len: u64,
    /// Region classification.
    pub kind: MemoryRegionKind,
    /// NUMA proximity domain (`0` on single-socket / non-SRAT systems).
    pub numa_node: u16,
}

impl MemoryRegion {
    /// Empty placeholder region used for inline array initialization.
    pub const EMPTY: Self = Self {
        start: PhysAddr::ZERO,
        len: 0,
        kind: MemoryRegionKind::Reserved,
        numa_node: 0,
    };

    /// Creates a new [`MemoryRegion`] in NUMA node `0`.
    #[inline]
    pub const fn new(start: PhysAddr, len: u64, kind: MemoryRegionKind) -> Self {
        Self {
            start,
            len,
            kind,
            numa_node: 0,
        }
    }

    /// Creates a new [`MemoryRegion`] with an explicit NUMA proximity domain.
    #[inline]
    pub const fn with_numa(
        start: PhysAddr,
        len: u64,
        kind: MemoryRegionKind,
        numa_node: u16,
    ) -> Self {
        Self {
            start,
            len,
            kind,
            numa_node,
        }
    }

    /// Exclusive physical end address, saturating at `u64::MAX`.
    #[inline]
    pub const fn end_u64(self) -> u64 {
        self.start.as_u64().saturating_add(self.len)
    }

    /// Returns whether this region has zero length.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Error returned when inserting into or normalizing a [`MemoryMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryMapError {
    /// The map reached [`MAX_MEMORY_REGIONS`] entries.
    CapacityExceeded,
    /// A region's `start + len` overflowed the 52-bit physical address space.
    AddressOverflow,
}

/// Fixed-capacity physical memory map usable before any heap exists.
#[derive(Debug, Clone)]
pub struct MemoryMap {
    regions: [MemoryRegion; MAX_MEMORY_REGIONS],
    len: usize,
}

impl Default for MemoryMap {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryMap {
    /// Creates an empty [`MemoryMap`].
    pub const fn new() -> Self {
        Self {
            regions: [MemoryRegion::EMPTY; MAX_MEMORY_REGIONS],
            len: 0,
        }
    }

    /// Appends a raw region (empty regions are ignored).
    pub fn push(&mut self, region: MemoryRegion) -> Result<(), MemoryMapError> {
        if region.len == 0 {
            return Ok(());
        }
        let end = region
            .start
            .as_u64()
            .checked_add(region.len)
            .ok_or(MemoryMapError::AddressOverflow)?;
        if end > PhysAddr::MAX_VALID + 1 {
            return Err(MemoryMapError::AddressOverflow);
        }
        if self.len >= MAX_MEMORY_REGIONS {
            return Err(MemoryMapError::CapacityExceeded);
        }
        self.regions[self.len] = region;
        self.len += 1;
        Ok(())
    }

    /// Returns the stored regions as a slice.
    #[inline]
    pub fn regions(&self) -> &[MemoryRegion] {
        &self.regions[..self.len]
    }

    /// Number of stored regions.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no regions are present.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sorts all regions, resolves overlapping ranges so higher-precedence
    /// non-usable regions always override usable RAM, trims usable ranges
    /// inward to 4 KiB page boundaries, and coalesces adjacent regions with
    /// identical kind and NUMA node.
    pub fn normalize(&mut self) -> Result<(), MemoryMapError> {
        if self.len == 0 {
            return Ok(());
        }

        // Collect all interval endpoints on the stack (at most 512 u64s = 4 KiB).
        let mut points = [0u64; MAX_MEMORY_REGIONS * 2];
        let mut point_count = 0usize;
        for r in &self.regions[..self.len] {
            if r.len == 0 {
                continue;
            }
            points[point_count] = r.start.as_u64();
            point_count += 1;
            points[point_count] = r.end_u64();
            point_count += 1;
        }
        if point_count < 2 {
            self.len = 0;
            return Ok(());
        }

        points[..point_count].sort_unstable();
        // Deduplicate sorted boundary points in place.
        let mut unique = 1usize;
        for i in 1..point_count {
            if points[i] != points[unique - 1] {
                points[unique] = points[i];
                unique += 1;
            }
        }

        let mut out = [MemoryRegion::EMPTY; MAX_MEMORY_REGIONS];
        let mut out_len = 0usize;

        for w in 0..(unique - 1) {
            let mut seg_start = points[w];
            let mut seg_end = points[w + 1];
            if seg_start >= seg_end {
                continue;
            }

            let mut winner: Option<(MemoryRegionKind, u16)> = None;
            for r in &self.regions[..self.len] {
                if r.start.as_u64() <= seg_start && r.end_u64() >= seg_end {
                    let take = match winner {
                        None => true,
                        Some((best_kind, _)) => r.kind.precedence() > best_kind.precedence(),
                    };
                    if take {
                        winner = Some((r.kind, r.numa_node));
                    }
                }
            }

            let Some((kind, numa_node)) = winner else {
                continue;
            };

            if kind == MemoryRegionKind::Usable {
                // Trim partial sub-page edges inward so the frame allocator
                // never touches partial frames adjacent to firmware/reserved holes.
                let aligned_start =
                    (seg_start.saturating_add(PAGE_SIZE_4K - 1)) & !(PAGE_SIZE_4K - 1);
                let aligned_end = seg_end & !(PAGE_SIZE_4K - 1);
                if aligned_start >= aligned_end {
                    continue;
                }
                seg_start = aligned_start;
                seg_end = aligned_end;
            }

            let seg_len = seg_end - seg_start;
            if out_len > 0 {
                let prev = &mut out[out_len - 1];
                if prev.end_u64() == seg_start && prev.kind == kind && prev.numa_node == numa_node {
                    prev.len += seg_len;
                    continue;
                }
            }

            if out_len >= MAX_MEMORY_REGIONS {
                return Err(MemoryMapError::CapacityExceeded);
            }
            out[out_len] =
                MemoryRegion::with_numa(PhysAddr::new(seg_start), seg_len, kind, numa_node);
            out_len += 1;
        }

        self.regions = out;
        self.len = out_len;
        Ok(())
    }

    /// Tags regions with NUMA proximity domains derived from ACPI SRAT memory
    /// affinity entries, splitting any region that straddles a NUMA boundary.
    pub fn apply_numa_ranges(
        &mut self,
        numa_ranges: &[(PhysAddr, u64, u16)],
    ) -> Result<(), MemoryMapError> {
        if self.len == 0 || numa_ranges.is_empty() {
            return Ok(());
        }

        let mut out = [MemoryRegion::EMPTY; MAX_MEMORY_REGIONS];
        let mut out_len = 0usize;

        for r in &self.regions[..self.len] {
            // Collect split points inside this region.
            let mut cuts = [0u64; 130];
            let mut cut_len = 2usize;
            cuts[0] = r.start.as_u64();
            cuts[1] = r.end_u64();

            for &(base, len, _) in numa_ranges {
                if len == 0 {
                    continue;
                }
                let ns = base.as_u64();
                let ne = ns.saturating_add(len);
                if ns > r.start.as_u64() && ns < r.end_u64() && cut_len < cuts.len() {
                    cuts[cut_len] = ns;
                    cut_len += 1;
                }
                if ne > r.start.as_u64() && ne < r.end_u64() && cut_len < cuts.len() {
                    cuts[cut_len] = ne;
                    cut_len += 1;
                }
            }
            cuts[..cut_len].sort_unstable();
            let mut unique = 1usize;
            for i in 1..cut_len {
                if cuts[i] != cuts[unique - 1] {
                    cuts[unique] = cuts[i];
                    unique += 1;
                }
            }

            for w in 0..(unique - 1) {
                let s = cuts[w];
                let e = cuts[w + 1];
                if s >= e {
                    continue;
                }
                let mut node = r.numa_node;
                for &(base, len, domain) in numa_ranges {
                    let ns = base.as_u64();
                    let ne = ns.saturating_add(len);
                    if ns <= s && ne >= e {
                        node = domain;
                        break;
                    }
                }
                if out_len > 0 {
                    let prev = &mut out[out_len - 1];
                    if prev.end_u64() == s && prev.kind == r.kind && prev.numa_node == node {
                        prev.len += e - s;
                        continue;
                    }
                }
                if out_len >= MAX_MEMORY_REGIONS {
                    return Err(MemoryMapError::CapacityExceeded);
                }
                out[out_len] = MemoryRegion::with_numa(PhysAddr::new(s), e - s, r.kind, node);
                out_len += 1;
            }
        }

        self.regions = out;
        self.len = out_len;
        Ok(())
    }

    /// Total bytes across all [`MemoryRegionKind::Usable`] regions.
    pub fn usable_bytes(&self) -> u64 {
        self.regions()
            .iter()
            .filter(|r| r.kind == MemoryRegionKind::Usable)
            .fold(0u64, |acc, r| acc.saturating_add(r.len))
    }

    /// Total bytes across all installed RAM regions.
    pub fn total_ram_bytes(&self) -> u64 {
        self.regions()
            .iter()
            .filter(|r| r.kind.is_ram())
            .fold(0u64, |acc, r| acc.saturating_add(r.len))
    }

    /// Highest exclusive physical end address across all regions.
    pub fn max_phys_end(&self) -> u64 {
        self.regions()
            .iter()
            .map(|r| r.end_u64())
            .max()
            .unwrap_or(0)
    }

    /// Iterator over usable regions.
    pub fn usable_regions(&self) -> impl Iterator<Item = MemoryRegion> + '_ {
        self.regions()
            .iter()
            .copied()
            .filter(|r| r.kind == MemoryRegionKind::Usable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_resolves_overlaps_and_coalesces() {
        let mut map = MemoryMap::new();
        // Large usable RAM with an interior reserved hole and adjacent usable tail.
        map.push(MemoryRegion::new(
            PhysAddr::new(0x10_0000),
            0x40_0000,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.push(MemoryRegion::new(
            PhysAddr::new(0x20_0000),
            0x02_0000,
            MemoryRegionKind::Reserved,
        ))
        .unwrap();
        map.push(MemoryRegion::new(
            PhysAddr::new(0x50_0000),
            0x10_0000,
            MemoryRegionKind::Usable,
        ))
        .unwrap();

        map.normalize().unwrap();
        let regs = map.regions();
        assert_eq!(regs.len(), 3);
        assert_eq!(
            regs[0],
            MemoryRegion::new(
                PhysAddr::new(0x10_0000),
                0x10_0000,
                MemoryRegionKind::Usable
            )
        );
        assert_eq!(
            regs[1],
            MemoryRegion::new(
                PhysAddr::new(0x20_0000),
                0x02_0000,
                MemoryRegionKind::Reserved
            )
        );
        assert_eq!(
            regs[2],
            MemoryRegion::new(
                PhysAddr::new(0x22_0000),
                0x3E_0000,
                MemoryRegionKind::Usable
            )
        );
        assert_eq!(map.usable_bytes(), 0x4E_0000);
    }

    #[test]
    fn normalize_trims_subpage_usable_edges() {
        let mut map = MemoryMap::new();
        map.push(MemoryRegion::new(
            PhysAddr::new(0x1001),
            0x3FFE,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.normalize().unwrap();
        assert_eq!(map.regions().len(), 1);
        assert_eq!(map.regions()[0].start, PhysAddr::new(0x2000));
        assert_eq!(map.regions()[0].len, 0x2000);
    }

    #[test]
    fn apply_numa_ranges_splits_crossing_region() {
        let mut map = MemoryMap::new();
        map.push(MemoryRegion::new(
            PhysAddr::new(0),
            0x2000_0000,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        map.normalize().unwrap();
        map.apply_numa_ranges(&[
            (PhysAddr::new(0), 0x1000_0000, 0),
            (PhysAddr::new(0x1000_0000), 0x1000_0000, 1),
        ])
        .unwrap();
        assert_eq!(map.regions().len(), 2);
        assert_eq!(map.regions()[0].numa_node, 0);
        assert_eq!(map.regions()[0].len, 0x1000_0000);
        assert_eq!(map.regions()[1].numa_node, 1);
        assert_eq!(map.regions()[1].start, PhysAddr::new(0x1000_0000));
    }
}
