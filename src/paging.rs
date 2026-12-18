//! x86_64 4-level page tables, hardware flags, optimal hugepage range mapper
//! (1 GiB / 2 MiB / 4 KiB), unmapping, and translation walker.

#![forbid(unsafe_code)]

use crate::addr::{PAGE_SIZE_1G, PAGE_SIZE_2M, PAGE_SIZE_4K, PageSize, PhysAddr, VirtAddr};

/// Bitmask of x86_64 4-level page-table entry flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct PageFlags(u64);

impl PageFlags {
    /// Entry is present in memory.
    pub const PRESENT: Self = Self(1 << 0);
    /// Writes are permitted through this entry.
    pub const WRITABLE: Self = Self(1 << 1);
    /// User-mode (ring 3) access is permitted.
    pub const USER: Self = Self(1 << 2);
    /// Write-through caching (`PWT`).
    pub const WRITE_THROUGH: Self = Self(1 << 3);
    /// Cache disabled (`PCD`, used for MMIO BARs).
    pub const NO_CACHE: Self = Self(1 << 4);
    /// Set by hardware on read/write access.
    pub const ACCESSED: Self = Self(1 << 5);
    /// Set by hardware on write access to a leaf entry.
    pub const DIRTY: Self = Self(1 << 6);
    /// Marks a 1 GiB PDPT leaf or 2 MiB PD leaf (`PS`).
    pub const HUGE_PAGE: Self = Self(1 << 7);
    /// Do not flush on CR3 reload when `CR4.PGE` is enabled.
    pub const GLOBAL: Self = Self(1 << 8);
    /// Instruction fetch disabled (`NXE`, requires `IA32_EFER.NXE = 1`).
    pub const NO_EXECUTE: Self = Self(1 << 63);

    /// Empty flags (`0`).
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Raw flag bits.
    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Constructs flags from raw bits (retaining only valid flag positions).
    #[inline]
    pub const fn from_bits_truncate(bits: u64) -> Self {
        Self(bits & !PageTableEntry::ADDR_MASK)
    }

    /// Bitwise union (`self | other`).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns whether all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Read-execute kernel code preset (`PRESENT | GLOBAL`).
    #[inline]
    pub const fn kernel_code() -> Self {
        Self::PRESENT.union(Self::GLOBAL)
    }

    /// Read-write non-executable kernel data / heap / direct-map preset
    /// (`PRESENT | WRITABLE | GLOBAL | NO_EXECUTE`).
    #[inline]
    pub const fn kernel_data() -> Self {
        Self::PRESENT
            .union(Self::WRITABLE)
            .union(Self::GLOBAL)
            .union(Self::NO_EXECUTE)
    }

    /// Strongly uncacheable MMIO BAR preset (Local APIC, IO-APIC, PCIe ECAM,
    /// NVMe/NIC doorbells).
    #[inline]
    pub const fn mmio_uncacheable() -> Self {
        Self::PRESENT
            .union(Self::WRITABLE)
            .union(Self::WRITE_THROUGH)
            .union(Self::NO_CACHE)
            .union(Self::NO_EXECUTE)
    }
}

/// Single 64-bit entry inside a 512-entry x86_64 page table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct PageTableEntry(u64);

impl PageTableEntry {
    /// Physical address mask (`bits 12..52`).
    pub const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

    /// Empty non-present entry.
    pub const EMPTY: Self = Self(0);

    /// Raw 64-bit value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Returns `true` if the `PRESENT` bit is set.
    #[inline]
    pub const fn is_present(self) -> bool {
        (self.0 & PageFlags::PRESENT.bits()) != 0
    }

    /// Returns `true` if the `HUGE_PAGE` bit is set.
    #[inline]
    pub const fn is_huge(self) -> bool {
        (self.0 & PageFlags::HUGE_PAGE.bits()) != 0
    }

    /// Extracts the flags component.
    #[inline]
    pub const fn flags(self) -> PageFlags {
        PageFlags::from_bits_truncate(self.0)
    }

    /// Extracts the 4 KiB-aligned target physical address.
    #[inline]
    pub const fn addr(self) -> PhysAddr {
        PhysAddr::new_truncate(self.0 & Self::ADDR_MASK)
    }

    /// Encodes a physical address and flags into a [`PageTableEntry`].
    #[inline]
    pub const fn new(addr: PhysAddr, flags: PageFlags) -> Self {
        Self((addr.as_u64() & Self::ADDR_MASK) | (flags.bits() & !Self::ADDR_MASK))
    }

    /// Clears this entry back to non-present zero.
    #[inline]
    pub fn clear(&mut self) {
        self.0 = 0;
    }
}

/// Hardware 4 KiB-aligned 512-entry page table (PML4, PDPT, PD, or PT).
#[derive(Debug, Clone)]
#[repr(C, align(4096))]
pub struct PageTable {
    entries: [PageTableEntry; 512],
}

impl Default for PageTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PageTable {
    /// Creates an all-zero (empty) [`PageTable`].
    pub const fn new() -> Self {
        Self {
            entries: [PageTableEntry::EMPTY; 512],
        }
    }

    /// Clears all 512 entries.
    pub fn zero(&mut self) {
        self.entries.fill(PageTableEntry::EMPTY);
    }

    /// Immutable access to all 512 entries.
    #[inline]
    pub const fn entries(&self) -> &[PageTableEntry; 512] {
        &self.entries
    }

    /// Mutable access to all 512 entries.
    #[inline]
    pub fn entries_mut(&mut self) -> &mut [PageTableEntry; 512] {
        &mut self.entries
    }
}

/// Errors returned by [`PageTableMapper`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapError {
    /// Virtual or physical address is not aligned to the requested [`PageSize`].
    Unaligned,
    /// Target leaf entry is already present.
    AlreadyMapped,
    /// An intermediate table entry is already a larger hugepage leaf.
    ParentEntryHugePage,
    /// Backing table frame allocator returned `None`.
    OutOfFrames,
    /// Virtual address is not mapped.
    NotMapped,
    /// Address arithmetic overflowed or produced a non-canonical address.
    AddressOverflow,
}

/// Summary of pages created by [`PageTableMapper::map_range_optimal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MappedRangeStats {
    /// Number of 1 GiB hugepages mapped.
    pub pages_1g: usize,
    /// Number of 2 MiB hugepages mapped.
    pub pages_2m: usize,
    /// Number of 4 KiB base pages mapped.
    pub pages_4k: usize,
}

/// Abstraction over reading, mutating, and allocating 4 KiB page-table frames.
///
/// On bare metal, implementations translate physical addresses via
/// [`DirectMapOffset`](crate::addr::DirectMapOffset) and draw zeroed frames
/// from [`PhysFrameAllocator`](crate::frame_alloc::PhysFrameAllocator). Host
/// tests implement this trait over an in-memory array or `Vec<PageTable>` with
/// zero `unsafe`.
pub trait PageTableAccess {
    /// Allocates and zeroes a new 4 KiB physical frame for an intermediate page
    /// table.
    fn alloc_zeroed_table(&mut self) -> Option<PhysAddr>;

    /// Returns a shared reference to the [`PageTable`] residing at `phys`.
    fn table(&self, phys: PhysAddr) -> &PageTable;

    /// Returns a mutable reference to the [`PageTable`] residing at `phys`.
    fn table_mut(&mut self, phys: PhysAddr) -> &mut PageTable;
}

/// Stateful 4-level x86_64 page-table mapper rooted at a PML4 physical frame.
#[derive(Debug)]
pub struct PageTableMapper<'a, A: PageTableAccess> {
    root_p4: PhysAddr,
    access: &'a mut A,
}

impl<'a, A: PageTableAccess> PageTableMapper<'a, A> {
    /// Creates a mapper operating on the PML4 table at `root_p4`.
    pub fn new(root_p4: PhysAddr, access: &'a mut A) -> Self {
        assert!(
            root_p4.is_aligned(PAGE_SIZE_4K),
            "PML4 root must be 4 KiB aligned"
        );
        Self { root_p4, access }
    }

    /// Physical address of the root PML4 table (loaded into `CR3`).
    #[inline]
    pub const fn root_phys(&self) -> PhysAddr {
        self.root_p4
    }

    /// Maps a single page of granularity `size` at `virt -> phys` with `flags`.
    pub fn map_page(
        &mut self,
        virt: VirtAddr,
        phys: PhysAddr,
        size: PageSize,
        flags: PageFlags,
    ) -> Result<(), MapError> {
        if !virt.is_page_aligned(size) || !phys.is_page_aligned(size) {
            return Err(MapError::Unaligned);
        }

        let parent_flags = PageFlags::PRESENT.union(PageFlags::WRITABLE).union(
            if flags.contains(PageFlags::USER) {
                PageFlags::USER
            } else {
                PageFlags::empty()
            },
        );

        let p3_phys = self.ensure_next_table(self.root_p4, virt.p4_index(), parent_flags)?;

        if size == PageSize::Size1GiB {
            let p3 = self.access.table_mut(p3_phys);
            let slot = &mut p3.entries_mut()[virt.p3_index()];
            if slot.is_present() {
                return Err(MapError::AlreadyMapped);
            }
            *slot = PageTableEntry::new(
                phys,
                flags.union(PageFlags::PRESENT).union(PageFlags::HUGE_PAGE),
            );
            return Ok(());
        }

        let p2_phys = self.ensure_next_table(p3_phys, virt.p3_index(), parent_flags)?;

        if size == PageSize::Size2MiB {
            let p2 = self.access.table_mut(p2_phys);
            let slot = &mut p2.entries_mut()[virt.p2_index()];
            if slot.is_present() {
                return Err(MapError::AlreadyMapped);
            }
            *slot = PageTableEntry::new(
                phys,
                flags.union(PageFlags::PRESENT).union(PageFlags::HUGE_PAGE),
            );
            return Ok(());
        }

        let p1_phys = self.ensure_next_table(p2_phys, virt.p2_index(), parent_flags)?;
        let p1 = self.access.table_mut(p1_phys);
        let slot = &mut p1.entries_mut()[virt.p1_index()];
        if slot.is_present() {
            return Err(MapError::AlreadyMapped);
        }
        *slot = PageTableEntry::new(
            phys,
            flags
                .difference(PageFlags::HUGE_PAGE)
                .union(PageFlags::PRESENT),
        );
        Ok(())
    }

    /// Maps `[virt_start, virt_start + len)` to `[phys_start, phys_start + len)`
    /// greedily selecting 1 GiB, 2 MiB, and 4 KiB pages for minimal TLB
    /// pressure.
    ///
    /// Set `allow_1g` to `true` only when the CPU advertises `CPUID.80000001H:EDX.Page1GB[bit 26]`.
    pub fn map_range_optimal(
        &mut self,
        virt_start: VirtAddr,
        phys_start: PhysAddr,
        len: u64,
        flags: PageFlags,
        allow_1g: bool,
    ) -> Result<MappedRangeStats, MapError> {
        if !virt_start.is_aligned(PAGE_SIZE_4K)
            || !phys_start.is_aligned(PAGE_SIZE_4K)
            || (len & (PAGE_SIZE_4K - 1)) != 0
        {
            return Err(MapError::Unaligned);
        }

        let mut stats = MappedRangeStats::default();
        let mut virt = virt_start;
        let mut phys = phys_start;
        let mut remaining = len;

        while remaining > 0 {
            let size = if allow_1g
                && remaining >= PAGE_SIZE_1G
                && virt.is_page_aligned(PageSize::Size1GiB)
                && phys.is_page_aligned(PageSize::Size1GiB)
            {
                PageSize::Size1GiB
            } else if remaining >= PAGE_SIZE_2M
                && virt.is_page_aligned(PageSize::Size2MiB)
                && phys.is_page_aligned(PageSize::Size2MiB)
            {
                PageSize::Size2MiB
            } else {
                PageSize::Size4KiB
            };

            self.map_page(virt, phys, size, flags)?;
            match size {
                PageSize::Size1GiB => stats.pages_1g += 1,
                PageSize::Size2MiB => stats.pages_2m += 1,
                PageSize::Size4KiB => stats.pages_4k += 1,
            }

            let step = size.bytes();
            remaining -= step;
            if remaining > 0 {
                virt = virt.checked_add(step).ok_or(MapError::AddressOverflow)?;
                phys = phys.checked_add(step).ok_or(MapError::AddressOverflow)?;
            }
        }

        Ok(stats)
    }

    /// Unmaps the leaf entry covering `virt`, returning its former physical
    /// frame base and page granularity.
    ///
    /// Callers on bare metal must invalidate the TLB entry (`invlpg`) after
    /// unmapping.
    pub fn unmap_page(&mut self, virt: VirtAddr) -> Result<(PhysAddr, PageSize), MapError> {
        let p4_entry = self.access.table(self.root_p4).entries()[virt.p4_index()];
        if !p4_entry.is_present() {
            return Err(MapError::NotMapped);
        }
        let p3_phys = p4_entry.addr();
        let p3_entry = self.access.table(p3_phys).entries()[virt.p3_index()];
        if !p3_entry.is_present() {
            return Err(MapError::NotMapped);
        }
        if p3_entry.is_huge() {
            let phys = p3_entry.addr();
            self.access.table_mut(p3_phys).entries_mut()[virt.p3_index()].clear();
            return Ok((phys, PageSize::Size1GiB));
        }

        let p2_phys = p3_entry.addr();
        let p2_entry = self.access.table(p2_phys).entries()[virt.p2_index()];
        if !p2_entry.is_present() {
            return Err(MapError::NotMapped);
        }
        if p2_entry.is_huge() {
            let phys = p2_entry.addr();
            self.access.table_mut(p2_phys).entries_mut()[virt.p2_index()].clear();
            return Ok((phys, PageSize::Size2MiB));
        }

        let p1_phys = p2_entry.addr();
        let p1_entry = self.access.table(p1_phys).entries()[virt.p1_index()];
        if !p1_entry.is_present() {
            return Err(MapError::NotMapped);
        }
        let phys = p1_entry.addr();
        self.access.table_mut(p1_phys).entries_mut()[virt.p1_index()].clear();
        Ok((phys, PageSize::Size4KiB))
    }

    /// Walks all 4 levels to translate `virt`, returning `(phys, page_size, flags)`
    /// if mapped.
    pub fn translate(&self, virt: VirtAddr) -> Option<(PhysAddr, PageSize, PageFlags)> {
        let p4_entry = self.access.table(self.root_p4).entries()[virt.p4_index()];
        if !p4_entry.is_present() {
            return None;
        }
        let p3_entry = self.access.table(p4_entry.addr()).entries()[virt.p3_index()];
        if !p3_entry.is_present() {
            return None;
        }
        if p3_entry.is_huge() {
            let offset = virt.as_u64() & PageSize::Size1GiB.offset_mask();
            return Some((
                p3_entry.addr().checked_add(offset)?,
                PageSize::Size1GiB,
                p3_entry.flags(),
            ));
        }

        let p2_entry = self.access.table(p3_entry.addr()).entries()[virt.p2_index()];
        if !p2_entry.is_present() {
            return None;
        }
        if p2_entry.is_huge() {
            let offset = virt.as_u64() & PageSize::Size2MiB.offset_mask();
            return Some((
                p2_entry.addr().checked_add(offset)?,
                PageSize::Size2MiB,
                p2_entry.flags(),
            ));
        }

        let p1_entry = self.access.table(p2_entry.addr()).entries()[virt.p1_index()];
        if !p1_entry.is_present() {
            return None;
        }
        Some((
            p1_entry.addr().checked_add(virt.page_offset())?,
            PageSize::Size4KiB,
            p1_entry.flags(),
        ))
    }

    fn ensure_next_table(
        &mut self,
        table_phys: PhysAddr,
        index: usize,
        parent_flags: PageFlags,
    ) -> Result<PhysAddr, MapError> {
        let entry = self.access.table(table_phys).entries()[index];
        if entry.is_present() {
            if entry.is_huge() {
                return Err(MapError::ParentEntryHugePage);
            }
            // Upgrade parent permissions if a child requests WRITABLE or USER.
            let combined = entry.flags().union(parent_flags);
            if combined != entry.flags() {
                self.access.table_mut(table_phys).entries_mut()[index] =
                    PageTableEntry::new(entry.addr(), combined);
            }
            return Ok(entry.addr());
        }

        let next_phys = self
            .access
            .alloc_zeroed_table()
            .ok_or(MapError::OutOfFrames)?;
        self.access.table_mut(table_phys).entries_mut()[index] =
            PageTableEntry::new(next_phys, parent_flags);
        Ok(next_phys)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{boxed::Box, vec::Vec};

    use super::*;

    struct MockPageTables {
        tables: Vec<Box<PageTable>>,
    }

    impl MockPageTables {
        fn new() -> (Self, PhysAddr) {
            let mut this = Self { tables: Vec::new() };
            let root = this.alloc_zeroed_table().unwrap();
            (this, root)
        }
    }

    impl PageTableAccess for MockPageTables {
        fn alloc_zeroed_table(&mut self) -> Option<PhysAddr> {
            let idx = self.tables.len() as u64;
            self.tables.push(Box::new(PageTable::new()));
            Some(PhysAddr::new((idx + 1) * PAGE_SIZE_4K))
        }

        fn table(&self, phys: PhysAddr) -> &PageTable {
            let idx = (phys.as_u64() / PAGE_SIZE_4K - 1) as usize;
            &self.tables[idx]
        }

        fn table_mut(&mut self, phys: PhysAddr) -> &mut PageTable {
            let idx = (phys.as_u64() / PAGE_SIZE_4K - 1) as usize;
            &mut self.tables[idx]
        }
    }

    #[test]
    fn optimal_range_maps_1g_2m_and_4k_pages_and_translates() {
        let (mut mock, root) = MockPageTables::new();
        let mut mapper = PageTableMapper::new(root, &mut mock);

        // Map 1 GiB + 2 MiB + 8 KiB starting at a 1 GiB aligned direct-map base.
        let vbase = VirtAddr::new(0xFFFF_8880_0000_0000);
        let pbase = PhysAddr::ZERO;
        let len = PAGE_SIZE_1G + PAGE_SIZE_2M + 2 * PAGE_SIZE_4K;

        let stats = mapper
            .map_range_optimal(vbase, pbase, len, PageFlags::kernel_data(), true)
            .unwrap();
        assert_eq!(
            stats,
            MappedRangeStats {
                pages_1g: 1,
                pages_2m: 1,
                pages_4k: 2,
            }
        );

        // Probe inside the 1 GiB page.
        let (p, sz, fl) = mapper
            .translate(VirtAddr::new(vbase.as_u64() + 0x1234_5678))
            .unwrap();
        assert_eq!(p, PhysAddr::new(0x1234_5678));
        assert_eq!(sz, PageSize::Size1GiB);
        assert!(fl.contains(PageFlags::NO_EXECUTE));

        // Probe inside the 2 MiB page.
        let (p, sz, _) = mapper
            .translate(VirtAddr::new(vbase.as_u64() + PAGE_SIZE_1G + 0x12_3456))
            .unwrap();
        assert_eq!(p, PhysAddr::new(PAGE_SIZE_1G + 0x12_3456));
        assert_eq!(sz, PageSize::Size2MiB);

        // Probe inside the second 4 KiB page.
        let probe = PAGE_SIZE_1G + PAGE_SIZE_2M + PAGE_SIZE_4K + 0x77;
        let (p, sz, _) = mapper
            .translate(VirtAddr::new(vbase.as_u64() + probe))
            .unwrap();
        assert_eq!(p, PhysAddr::new(probe));
        assert_eq!(sz, PageSize::Size4KiB);

        // Mapping a 4 KiB page inside an existing 1 GiB leaf must fail.
        assert_eq!(
            mapper.map_page(
                VirtAddr::new(vbase.as_u64() + PAGE_SIZE_4K),
                PhysAddr::new(PAGE_SIZE_4K),
                PageSize::Size4KiB,
                PageFlags::kernel_data(),
            ),
            Err(MapError::ParentEntryHugePage)
        );

        // Unmap the 2 MiB page and verify translation returns None.
        let (unmapped_phys, unmapped_sz) = mapper
            .unmap_page(VirtAddr::new(vbase.as_u64() + PAGE_SIZE_1G))
            .unwrap();
        assert_eq!(unmapped_phys, PhysAddr::new(PAGE_SIZE_1G));
        assert_eq!(unmapped_sz, PageSize::Size2MiB);
        assert!(
            mapper
                .translate(VirtAddr::new(vbase.as_u64() + PAGE_SIZE_1G + 0x100))
                .is_none()
        );
    }

    #[test]
    fn mmio_mapping_sets_uncacheable_and_nx() {
        let (mut mock, root) = MockPageTables::new();
        let mut mapper = PageTableMapper::new(root, &mut mock);

        let apic = PhysAddr::new(0xFEE0_0000);
        let virt = VirtAddr::new(0xFFFF_8880_FEE0_0000);
        mapper
            .map_page(
                virt,
                apic,
                PageSize::Size4KiB,
                PageFlags::mmio_uncacheable(),
            )
            .unwrap();

        let (p, sz, flags) = mapper.translate(virt).unwrap();
        assert_eq!(p, apic);
        assert_eq!(sz, PageSize::Size4KiB);
        assert!(flags.contains(PageFlags::NO_CACHE));
        assert!(flags.contains(PageFlags::WRITE_THROUGH));
        assert!(flags.contains(PageFlags::NO_EXECUTE));
        assert!(flags.contains(PageFlags::WRITABLE));
    }
}
