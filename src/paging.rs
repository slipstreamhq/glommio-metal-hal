//! x86_64 4-level page tables, hardware flags, optimal hugepage range mapper
//! (1 GiB / 2 MiB / 4 KiB), unmapping, and translation walker.

#![forbid(unsafe_code)]

use crate::{
    addr::{PAGE_SIZE_1G, PAGE_SIZE_2M, PAGE_SIZE_4K, PageSize, PhysAddr, VirtAddr},
    memory_map::{MemoryMap, MemoryRegionKind},
    pe::PeSection,
};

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

    /// Read-only non-executable kernel rodata/header preset
    /// (`PRESENT | GLOBAL | NO_EXECUTE`).
    #[inline]
    pub const fn kernel_rodata() -> Self {
        Self::PRESENT.union(Self::GLOBAL).union(Self::NO_EXECUTE)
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

    /// Splits any 1 GiB or 2 MiB hugepage covering `virt` down to 4 KiB leaf
    /// entries, preserving exact physical addresses and permission flags.
    ///
    /// Returns the physical address of the level-1 (`PT`) page table containing
    /// `virt`'s 4 KiB entry.
    pub fn ensure_4k_leaf(&mut self, virt: VirtAddr) -> Result<PhysAddr, MapError> {
        let p4_entry = self.access.table(self.root_p4).entries()[virt.p4_index()];
        if !p4_entry.is_present() {
            return Err(MapError::NotMapped);
        }
        let p3_phys = p4_entry.addr();
        let mut p3_entry = self.access.table(p3_phys).entries()[virt.p3_index()];
        if !p3_entry.is_present() {
            return Err(MapError::NotMapped);
        }

        // Split 1 GiB hugepage into 512 x 2 MiB hugepages.
        if p3_entry.is_huge() {
            let base_phys = p3_entry.addr().as_u64();
            let leaf_flags = p3_entry.flags();
            let new_p2_phys = self
                .access
                .alloc_zeroed_table()
                .ok_or(MapError::OutOfFrames)?;
            {
                let p2 = self.access.table_mut(new_p2_phys);
                for (i, slot) in p2.entries_mut().iter_mut().enumerate() {
                    let phys = PhysAddr::new(base_phys + (i as u64) * PAGE_SIZE_2M);
                    *slot = PageTableEntry::new(phys, leaf_flags.union(PageFlags::HUGE_PAGE));
                }
            }
            let parent_flags = PageFlags::PRESENT.union(PageFlags::WRITABLE).union(
                if leaf_flags.contains(PageFlags::USER) {
                    PageFlags::USER
                } else {
                    PageFlags::empty()
                },
            );
            p3_entry = PageTableEntry::new(new_p2_phys, parent_flags);
            self.access.table_mut(p3_phys).entries_mut()[virt.p3_index()] = p3_entry;
        }

        let p2_phys = p3_entry.addr();
        let mut p2_entry = self.access.table(p2_phys).entries()[virt.p2_index()];
        if !p2_entry.is_present() {
            return Err(MapError::NotMapped);
        }

        // Split 2 MiB hugepage into 512 x 4 KiB base pages.
        if p2_entry.is_huge() {
            let base_phys = p2_entry.addr().as_u64();
            let leaf_flags = p2_entry.flags().difference(PageFlags::HUGE_PAGE);
            let new_p1_phys = self
                .access
                .alloc_zeroed_table()
                .ok_or(MapError::OutOfFrames)?;
            {
                let p1 = self.access.table_mut(new_p1_phys);
                for (i, slot) in p1.entries_mut().iter_mut().enumerate() {
                    let phys = PhysAddr::new(base_phys + (i as u64) * PAGE_SIZE_4K);
                    *slot = PageTableEntry::new(phys, leaf_flags);
                }
            }
            let parent_flags = PageFlags::PRESENT.union(PageFlags::WRITABLE).union(
                if leaf_flags.contains(PageFlags::USER) {
                    PageFlags::USER
                } else {
                    PageFlags::empty()
                },
            );
            p2_entry = PageTableEntry::new(new_p1_phys, parent_flags);
            self.access.table_mut(p2_phys).entries_mut()[virt.p2_index()] = p2_entry;
        }

        let p1_phys = p2_entry.addr();
        if !self.access.table(p1_phys).entries()[virt.p1_index()].is_present() {
            return Err(MapError::NotMapped);
        }
        Ok(p1_phys)
    }

    /// Updates the permission flags of the 4 KiB page at `virt`, splitting any
    /// enclosing 1 GiB or 2 MiB hugepage first. Returns the mapped physical frame.
    ///
    /// Callers on live hardware must execute `invlpg(virt)` (or reload `CR3`)
    /// after changing permissions.
    pub fn update_flags_4k(
        &mut self,
        virt: VirtAddr,
        new_flags: PageFlags,
    ) -> Result<PhysAddr, MapError> {
        let p1_phys = self.ensure_4k_leaf(virt)?;
        let slot = &mut self.access.table_mut(p1_phys).entries_mut()[virt.p1_index()];
        let phys = slot.addr();
        *slot = PageTableEntry::new(
            phys,
            new_flags
                .difference(PageFlags::HUGE_PAGE)
                .union(PageFlags::PRESENT),
        );
        Ok(phys)
    }

    /// Unmaps the exact 4 KiB page at `virt`, splitting any enclosing hugepage
    /// first. Ideal for carving 4 KiB stack guard pages or null-pointer guard
    /// pages out of hugepage-mapped RAM.
    ///
    /// Callers on live hardware must execute `invlpg(virt)` (or reload `CR3`)
    /// after unmapping.
    pub fn unmap_4k_splitting(&mut self, virt: VirtAddr) -> Result<PhysAddr, MapError> {
        let p1_phys = self.ensure_4k_leaf(virt)?;
        let slot = &mut self.access.table_mut(p1_phys).entries_mut()[virt.p1_index()];
        let phys = slot.addr();
        slot.clear();
        Ok(phys)
    }

    /// Applies `new_flags` to every 4 KiB page covering `[start, start + len)`,
    /// splitting enclosing hugepages as needed. Returns the number of 4 KiB
    /// pages updated.
    pub fn protect_range_4k(
        &mut self,
        start: VirtAddr,
        len: u64,
        new_flags: PageFlags,
    ) -> Result<usize, MapError> {
        if !start.is_aligned(PAGE_SIZE_4K) || (len & (PAGE_SIZE_4K - 1)) != 0 {
            return Err(MapError::Unaligned);
        }
        let pages = (len / PAGE_SIZE_4K) as usize;
        let mut cur = start;
        for i in 0..pages {
            self.update_flags_4k(cur, new_flags)?;
            if i + 1 < pages {
                cur = cur
                    .checked_add(PAGE_SIZE_4K)
                    .ok_or(MapError::AddressOverflow)?;
            }
        }
        Ok(pages)
    }

    /// Maps `[phys_start, phys_start + len)` identity-mapped (`virt == phys`)
    /// with `flags`, skipping or updating any pages that are already mapped.
    pub fn map_identity_range_idempotent(
        &mut self,
        phys_start: PhysAddr,
        len: u64,
        flags: PageFlags,
        allow_1g: bool,
    ) -> Result<MappedRangeStats, MapError> {
        if !phys_start.is_aligned(PAGE_SIZE_4K) || (len & (PAGE_SIZE_4K - 1)) != 0 {
            return Err(MapError::Unaligned);
        }
        let virt_start = VirtAddr::try_new(phys_start.as_u64()).ok_or(MapError::AddressOverflow)?;
        // Fast path: try optimal hugepage mapping when nothing in the range is mapped yet.
        if self.translate(virt_start).is_none()
            && let Ok(stats) = self.map_range_optimal(virt_start, phys_start, len, flags, allow_1g)
        {
            return Ok(stats);
        }
        // Fallback: map or update page-by-page at 4 KiB granularity cleanly.
        let mut stats = MappedRangeStats::default();
        let mut cur = phys_start.as_u64();
        let end = cur.checked_add(len).ok_or(MapError::AddressOverflow)?;
        while cur < end {
            let v = VirtAddr::try_new(cur).ok_or(MapError::AddressOverflow)?;
            let p = PhysAddr::try_new(cur).ok_or(MapError::AddressOverflow)?;
            if self.translate(v).is_some() {
                self.update_flags_4k(v, flags)?;
            } else {
                self.map_page(v, p, PageSize::Size4KiB, flags)?;
            }
            stats.pages_4k += 1;
            cur += PAGE_SIZE_4K;
        }
        Ok(stats)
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

/// Summary of a hardened 4-level identity page-table hierarchy built by
/// [`build_hardened_identity_tables`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardenedTableReport {
    /// Physical address of the newly built PML4 root (ready for `CR3`).
    pub pml4_phys: PhysAddr,
    /// Number of 4 KiB executable, non-writable (`.text` RX) pages mapped.
    pub wx_code_pages: usize,
    /// Number of 4 KiB read-only, non-executable (`.rdata` + PE headers) pages mapped.
    pub wx_rodata_pages: usize,
    /// Number of 4 KiB read-write, non-executable (`.data`/`.bss`) image pages mapped.
    pub wx_data_pages: usize,
    /// Number of 4 KiB unmapped guard pages carved (including null page `0x0` if previously mapped).
    pub guard_pages_unmapped: usize,
}

/// Optional PE32+ image descriptor passed to [`build_hardened_identity_tables`]
/// to enforce strict W^X permissions on the running UEFI binary.
#[derive(Debug, Clone, Copy)]
pub struct PeImageMap<'a> {
    /// Identity-mapped base address returned by UEFI `LoadedImageProtocol`.
    pub image_base: PhysAddr,
    /// Header byte length (`PeImageInfo::size_of_headers`).
    pub size_of_headers: u32,
    /// Parsed PE32+ sections (`parse_pe_sections`).
    pub sections: &'a [PeSection],
}

/// Builds a fresh 4-level x86_64 identity-mapped PML4 with strict hardware
/// hardening:
///
/// 1. Physical page `0x0000..0x1000` is left **unmapped** (null-pointer guard).
/// 2. All RAM, Bootloader, ACPI, and PersistentMemory regions from `memory_map`
///    are mapped **RW + NX** ([`PageFlags::kernel_data`]) using 1 GiB/2 MiB/4 KiB
///    pages.
/// 3. All `Mmio` regions in `memory_map` and all caller-supplied
///    `extra_mmio_ranges` (Local APIC, IO-APIC, PCIe ECAM, 64-bit PCI BARs) are
///    mapped **RW + NX + PCD + PWT** ([`PageFlags::mmio_uncacheable`]).
/// 4. If `pe_image` is provided, every 4 KiB page of the UEFI image is refined
///    to strict **W^X**: headers & `.rdata` -> `RO + NX`, `.text` -> `RX`,
///    `.data`/`.bss` -> `RW + NX`.
/// 5. Every virtual address in `guard_pages` is unmapped at 4 KiB granularity
///    (splitting hugepages if needed) to form hardware stack guard pages.
pub fn build_hardened_identity_tables<A: PageTableAccess>(
    access: &mut A,
    memory_map: &MemoryMap,
    extra_mmio_ranges: &[(PhysAddr, u64)],
    pe_image: Option<PeImageMap<'_>>,
    guard_pages: &[VirtAddr],
    allow_1g: bool,
) -> Result<HardenedTableReport, MapError> {
    let pml4_phys = access.alloc_zeroed_table().ok_or(MapError::OutOfFrames)?;
    let mut mapper = PageTableMapper::new(pml4_phys, access);

    // 1. Map all firmware memory-map regions (skipping null page 0x0).
    for r in memory_map.regions() {
        let mut start = r.start.as_u64() & !(PAGE_SIZE_4K - 1);
        let end = (r.end_u64().saturating_add(PAGE_SIZE_4K - 1)) & !(PAGE_SIZE_4K - 1);
        if start == 0 {
            start = PAGE_SIZE_4K;
        }
        if end <= start {
            continue;
        }
        let flags = match r.kind {
            MemoryRegionKind::Mmio | MemoryRegionKind::Framebuffer => PageFlags::mmio_uncacheable(),
            MemoryRegionKind::Usable
            | MemoryRegionKind::Bootloader
            | MemoryRegionKind::KernelAndModules
            | MemoryRegionKind::AcpiReclaimable
            | MemoryRegionKind::AcpiNvs
            | MemoryRegionKind::PersistentMemory
            | MemoryRegionKind::Reserved => PageFlags::kernel_data(),
        };
        let phys = PhysAddr::try_new(start).ok_or(MapError::AddressOverflow)?;
        mapper.map_identity_range_idempotent(phys, end - start, flags, allow_1g)?;
    }

    // 2. Map explicit hardware MMIO ranges (Local APIC, ECAM, 64-bit PCI BARs).
    for &(base, len) in extra_mmio_ranges {
        if len == 0 {
            continue;
        }
        let start = base.as_u64() & !(PAGE_SIZE_4K - 1);
        let end = base
            .as_u64()
            .saturating_add(len)
            .saturating_add(PAGE_SIZE_4K - 1)
            & !(PAGE_SIZE_4K - 1);
        if end <= start {
            continue;
        }
        let phys = PhysAddr::try_new(start).ok_or(MapError::AddressOverflow)?;
        mapper.map_identity_range_idempotent(
            phys,
            end - start,
            PageFlags::mmio_uncacheable(),
            allow_1g,
        )?;
    }

    // 3. Enforce PE/COFF W^X on the loaded UEFI image.
    let mut wx_code_pages = 0usize;
    let mut wx_rodata_pages = 0usize;
    let mut wx_data_pages = 0usize;
    if let Some(pe) = pe_image {
        let base = pe.image_base.as_u64();
        let hdr_len =
            (u64::from(pe.size_of_headers).max(1) + PAGE_SIZE_4K - 1) & !(PAGE_SIZE_4K - 1);
        if VirtAddr::try_new(base).is_some() {
            // Ensure headers are mapped even if not covered by a LoaderCode region.
            mapper.map_identity_range_idempotent(
                pe.image_base,
                hdr_len,
                PageFlags::kernel_rodata(),
                false,
            )?;
            wx_rodata_pages += (hdr_len / PAGE_SIZE_4K) as usize;
        }

        for sec in pe.sections {
            let (rva, len) = sec.aligned_rva_range();
            if len == 0 {
                continue;
            }
            let sec_addr = base.checked_add(rva).ok_or(MapError::AddressOverflow)?;
            let sec_phys = PhysAddr::try_new(sec_addr).ok_or(MapError::AddressOverflow)?;
            let flags = sec.page_flags();
            mapper.map_identity_range_idempotent(sec_phys, len, flags, false)?;
            let pages = (len / PAGE_SIZE_4K) as usize;
            if flags == PageFlags::kernel_code() {
                wx_code_pages += pages;
            } else if flags == PageFlags::kernel_rodata() {
                wx_rodata_pages += pages;
            } else {
                wx_data_pages += pages;
            }
        }
    }

    // 4. Carve explicit 4 KiB unmapped stack / sentinel guard pages.
    let mut guard_pages_unmapped = 0usize;
    for &g in guard_pages {
        let aligned = VirtAddr::new_truncate(g.as_u64() & !(PAGE_SIZE_4K - 1));
        if mapper.unmap_4k_splitting(aligned).is_ok() {
            guard_pages_unmapped += 1;
        }
    }
    // Guarantee null page 0x0 is unmapped.
    if mapper.translate(VirtAddr::ZERO).is_some()
        && mapper.unmap_4k_splitting(VirtAddr::ZERO).is_ok()
    {
        guard_pages_unmapped += 1;
    }

    Ok(HardenedTableReport {
        pml4_phys,
        wx_code_pages,
        wx_rodata_pages,
        wx_data_pages,
        guard_pages_unmapped,
    })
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

    #[test]
    fn hugepage_split_preserves_neighbors_and_enforces_wx_and_guard_pages() {
        use crate::{
            memory_map::MemoryRegion,
            pe::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE},
        };

        let (mut mock, _unused) = MockPageTables::new();
        let mut mmap = MemoryMap::new();
        // 0x0..0x800_0000 (128 MiB usable RAM including null page 0x0 to test null-guard carving).
        mmap.push(MemoryRegion::new(
            PhysAddr::ZERO,
            128 * 1024 * 1024,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        mmap.normalize().unwrap();

        // Pretend UEFI loaded our PE image at 0x20_0000 (inside a 2 MiB hugepage!).
        let image_base = PhysAddr::new(0x0020_0000);
        let sections = [
            PeSection {
                name: *b".text\0\0\0",
                virtual_address: 0x1000,
                virtual_size: 0x2000,
                characteristics: IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE,
            },
            PeSection {
                name: *b".rdata\0\0",
                virtual_address: 0x3000,
                virtual_size: 0x1000,
                characteristics: IMAGE_SCN_MEM_READ,
            },
            PeSection {
                name: *b".data\0\0\0",
                virtual_address: 0x4000,
                virtual_size: 0x1000,
                characteristics: IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
            },
        ];
        let guard = VirtAddr::new(0x0040_2000);
        let lapic = PhysAddr::new(0xFEE0_0000);

        let report = build_hardened_identity_tables(
            &mut mock,
            &mmap,
            &[(lapic, PAGE_SIZE_4K)],
            Some(PeImageMap {
                image_base,
                size_of_headers: 0x400,
                sections: &sections,
            }),
            &[guard],
            true,
        )
        .expect("build hardened identity tables");

        assert_eq!(report.wx_code_pages, 2);
        assert_eq!(report.wx_rodata_pages, 2); // 1 header page + 1 .rdata page
        assert_eq!(report.wx_data_pages, 1);
        assert_eq!(report.guard_pages_unmapped, 1);

        let mapper = PageTableMapper::new(report.pml4_phys, &mut mock);
        // 1. Null page 0x0 must be UNMAPPED.
        assert!(mapper.translate(VirtAddr::ZERO).is_none());
        // 2. Page 0x1000 (neighbor of null page) is RW + NX.
        let (_, _, f_low) = mapper.translate(VirtAddr::new(0x1000)).unwrap();
        assert!(f_low.contains(PageFlags::WRITABLE));
        assert!(f_low.contains(PageFlags::NO_EXECUTE));
        // 3. PE header @ 0x20_0000 is RO + NX.
        let (_, sz_hdr, f_hdr) = mapper.translate(VirtAddr::new(0x20_0000)).unwrap();
        assert_eq!(sz_hdr, PageSize::Size4KiB);
        assert!(!f_hdr.contains(PageFlags::WRITABLE));
        assert!(f_hdr.contains(PageFlags::NO_EXECUTE));
        // 4. `.text` @ 0x20_1000 is RX (executable, NOT writable).
        let (_, _, f_text) = mapper.translate(VirtAddr::new(0x20_1000)).unwrap();
        assert!(!f_text.contains(PageFlags::WRITABLE));
        assert!(!f_text.contains(PageFlags::NO_EXECUTE));
        // 5. `.rdata` @ 0x20_3000 is RO + NX.
        let (_, _, f_ro) = mapper.translate(VirtAddr::new(0x20_3000)).unwrap();
        assert!(!f_ro.contains(PageFlags::WRITABLE));
        assert!(f_ro.contains(PageFlags::NO_EXECUTE));
        // 6. `.data` @ 0x20_4000 is RW + NX.
        let (_, _, f_data) = mapper.translate(VirtAddr::new(0x20_4000)).unwrap();
        assert!(f_data.contains(PageFlags::WRITABLE));
        assert!(f_data.contains(PageFlags::NO_EXECUTE));
        // 7. Guard page @ 0x40_2000 is UNMAPPED while its neighbors 0x40_1000 & 0x40_3000 stay mapped!
        assert!(mapper.translate(guard).is_none());
        assert!(mapper.translate(VirtAddr::new(0x40_1000)).is_some());
        assert!(mapper.translate(VirtAddr::new(0x40_3000)).is_some());
        // 8. Local APIC MMIO @ 0xFEE0_0000 is uncacheable + NX.
        let (_, _, f_mmio) = mapper.translate(VirtAddr::new(0xFEE0_0000)).unwrap();
        assert!(f_mmio.contains(PageFlags::NO_CACHE));
        assert!(f_mmio.contains(PageFlags::NO_EXECUTE));
    }
}
