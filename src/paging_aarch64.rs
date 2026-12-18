//! Pure-safe `#![forbid(unsafe_code)]` AArch64 4-level (4 KiB granule, 48-bit
//! VA / `T0SZ = 16`) identity page-table builder with hardware W^X (`AP` +
//! `PXN`/`UXN`), `Device-nGnRnE` MMIO attributes, optimal 1 GiB / 2 MiB / 4 KiB
//! blocks, huge-block splitting, and unmapped stack guard pages.

#![forbid(unsafe_code)]

use crate::{
    addr::{PAGE_SIZE_1G, PAGE_SIZE_2M, PAGE_SIZE_4K, PageSize, PhysAddr, VirtAddr},
    memory_map::{MemoryMap, MemoryRegionKind},
    paging::{
        HardenedTableReport, MapError, MappedRangeStats, PageTableAccess, PageTableEntry,
        PeImageMap,
    },
};

/// `MAIR_EL1` encoding paired with [`Aarch64PageFlags`]:
/// - `AttrIdx 0`: `0xFF` (Normal memory, Inner & Outer Write-Back Non-Transient Read/Write Allocate)
/// - `AttrIdx 1`: `0x00` (`Device-nGnRnE` strongly ordered non-gathering MMIO)
pub const AARCH64_MAIR_VALUE: u64 = 0x0000_0000_0000_00FF;

/// Descriptor validity bit (`bit 0`).
const DESC_VALID: u64 = 1 << 0;
/// Descriptor table (L0/L1/L2) or 4 KiB page (L3) discriminator bit (`bit 1`).
const DESC_TABLE_OR_PAGE: u64 = 1 << 1;
/// 48-bit physical address field in 4 KiB granule descriptors (`bits 47:12`).
const DESC_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_F000;
/// Mask of leaf attribute bits (excluding physical address and low 2 type bits).
const DESC_ATTR_MASK: u64 = !DESC_ADDR_MASK & !0b11;

/// Leaf memory-attribute flags for AArch64 4 KiB granule translation tables
/// (`MAIR_EL1 = AARCH64_MAIR_VALUE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct Aarch64PageFlags(u64);

impl Aarch64PageFlags {
    /// Normal WB-WA cacheable memory (`AttrIndx = 0`).
    pub const ATTR_NORMAL: Self = Self(0 << 2);
    /// `Device-nGnRnE` uncached MMIO (`AttrIndx = 1`).
    pub const ATTR_DEVICE: Self = Self(1 << 2);
    /// EL1 read-write, EL0 no access (`AP[2:1] = 0b00`).
    pub const AP_EL1_RW: Self = Self(0b00 << 6);
    /// EL1 read-only, EL0 no access (`AP[2:1] = 0b10`).
    pub const AP_EL1_RO: Self = Self(0b10 << 6);
    /// Non-shareable (used for `Device-nGnRnE`, which is Outer Shareable by architecture).
    pub const SH_NONE: Self = Self(0b00 << 8);
    /// Inner Shareable (required for SMP-coherent Normal RAM).
    pub const SH_INNER: Self = Self(0b11 << 8);
    /// Access Flag (`AF`, bit 10) pre-set to avoid hardware Access Flag faults.
    pub const ACCESS_FLAG: Self = Self(1 << 10);
    /// Privileged Execute-Never (`PXN`, bit 53).
    pub const PXN: Self = Self(1 << 53);
    /// Unprivileged Execute-Never (`UXN`, bit 54).
    pub const UXN: Self = Self(1 << 54);

    /// Raw leaf attribute bits (without physical address or type bits `[1:0]`).
    #[inline]
    pub const fn bits(self) -> u64 {
        self.0 & DESC_ATTR_MASK
    }

    /// Reconstructs leaf attribute flags from a raw descriptor.
    #[inline]
    pub const fn from_descriptor(raw: u64) -> Self {
        Self(raw & DESC_ATTR_MASK)
    }

    /// Bitwise union (`self | other`).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self((self.0 | other.0) & DESC_ATTR_MASK)
    }

    /// Returns whether all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Strict EL1 Read-Execute kernel code preset (`.text`: RO + Exec, EL0 NX).
    #[inline]
    pub const fn kernel_code() -> Self {
        Self::ATTR_NORMAL
            .union(Self::AP_EL1_RO)
            .union(Self::SH_INNER)
            .union(Self::ACCESS_FLAG)
            .union(Self::UXN)
    }

    /// Strict EL1 Read-Only non-executable kernel rodata/header preset (`.rdata`: RO + PXN + UXN).
    #[inline]
    pub const fn kernel_rodata() -> Self {
        Self::ATTR_NORMAL
            .union(Self::AP_EL1_RO)
            .union(Self::SH_INNER)
            .union(Self::ACCESS_FLAG)
            .union(Self::PXN)
            .union(Self::UXN)
    }

    /// Strict EL1 Read-Write non-executable kernel data / heap / stack preset (RW + PXN + UXN).
    #[inline]
    pub const fn kernel_data() -> Self {
        Self::ATTR_NORMAL
            .union(Self::AP_EL1_RW)
            .union(Self::SH_INNER)
            .union(Self::ACCESS_FLAG)
            .union(Self::PXN)
            .union(Self::UXN)
    }

    /// Strongly ordered `Device-nGnRnE` MMIO preset (GICD, GICR, PL011, PCIe ECAM, PCI BARs).
    #[inline]
    pub const fn mmio_device() -> Self {
        Self::ATTR_DEVICE
            .union(Self::AP_EL1_RW)
            .union(Self::SH_NONE)
            .union(Self::ACCESS_FLAG)
            .union(Self::PXN)
            .union(Self::UXN)
    }
}

#[inline]
const fn table_desc(next_phys: PhysAddr) -> PageTableEntry {
    let raw = (next_phys.as_u64() & DESC_ADDR_MASK) | DESC_VALID | DESC_TABLE_OR_PAGE;
    PageTableEntry::new(
        PhysAddr::new_truncate(raw & PageTableEntry::ADDR_MASK),
        crate::paging::PageFlags::from_bits_truncate(raw),
    )
}

#[inline]
const fn block_desc(phys: PhysAddr, flags: Aarch64PageFlags) -> PageTableEntry {
    let raw = (phys.as_u64() & DESC_ADDR_MASK) | flags.bits() | DESC_VALID;
    PageTableEntry::new(
        PhysAddr::new_truncate(raw & PageTableEntry::ADDR_MASK),
        crate::paging::PageFlags::from_bits_truncate(raw),
    )
}

#[inline]
const fn page_desc(phys: PhysAddr, flags: Aarch64PageFlags) -> PageTableEntry {
    let raw = (phys.as_u64() & DESC_ADDR_MASK) | flags.bits() | DESC_VALID | DESC_TABLE_OR_PAGE;
    PageTableEntry::new(
        PhysAddr::new_truncate(raw & PageTableEntry::ADDR_MASK),
        crate::paging::PageFlags::from_bits_truncate(raw),
    )
}

#[inline]
const fn is_valid(raw: u64) -> bool {
    (raw & DESC_VALID) != 0
}

#[inline]
const fn is_table(raw: u64) -> bool {
    (raw & 0b11) == 0b11
}

#[inline]
const fn is_block(raw: u64) -> bool {
    (raw & 0b11) == 0b01
}

#[inline]
const fn desc_addr(raw: u64) -> PhysAddr {
    PhysAddr::new_truncate(raw & DESC_ADDR_MASK)
}

/// Stateful 4-level AArch64 4 KiB-granule page-table mapper rooted at an L0
/// table frame (`TTBR0_EL1`, `T0SZ = 16`, 48-bit VA).
#[derive(Debug)]
pub struct Aarch64PageTableMapper<'a, A: PageTableAccess> {
    root_l0: PhysAddr,
    access: &'a mut A,
}

impl<'a, A: PageTableAccess> Aarch64PageTableMapper<'a, A> {
    /// Creates a mapper operating on the L0 table at `root_l0`.
    pub fn new(root_l0: PhysAddr, access: &'a mut A) -> Self {
        assert!(
            root_l0.is_aligned(PAGE_SIZE_4K),
            "AArch64 L0 root must be 4 KiB aligned"
        );
        Self { root_l0, access }
    }

    /// Physical address of the root L0 table (loaded into `TTBR0_EL1`).
    #[inline]
    pub const fn root_phys(&self) -> PhysAddr {
        self.root_l0
    }

    /// Maps a single page or block (`1 GiB`, `2 MiB`, or `4 KiB`) at `virt -> phys`.
    pub fn map_page(
        &mut self,
        virt: VirtAddr,
        phys: PhysAddr,
        size: PageSize,
        flags: Aarch64PageFlags,
    ) -> Result<(), MapError> {
        if !virt.is_page_aligned(size) || !phys.is_page_aligned(size) {
            return Err(MapError::Unaligned);
        }

        let l1_phys = self.ensure_next_table(self.root_l0, virt.p4_index())?;

        if size == PageSize::Size1GiB {
            let l1 = self.access.table_mut(l1_phys);
            let slot = &mut l1.entries_mut()[virt.p3_index()];
            if is_valid(slot.raw()) {
                return Err(MapError::AlreadyMapped);
            }
            *slot = block_desc(phys, flags);
            return Ok(());
        }

        let l2_phys = self.ensure_next_table(l1_phys, virt.p3_index())?;

        if size == PageSize::Size2MiB {
            let l2 = self.access.table_mut(l2_phys);
            let slot = &mut l2.entries_mut()[virt.p2_index()];
            if is_valid(slot.raw()) {
                return Err(MapError::AlreadyMapped);
            }
            *slot = block_desc(phys, flags);
            return Ok(());
        }

        let l3_phys = self.ensure_next_table(l2_phys, virt.p2_index())?;
        let l3 = self.access.table_mut(l3_phys);
        let slot = &mut l3.entries_mut()[virt.p1_index()];
        if is_valid(slot.raw()) {
            return Err(MapError::AlreadyMapped);
        }
        *slot = page_desc(phys, flags);
        Ok(())
    }

    /// Maps `[virt_start, virt_start + len)` greedily selecting 1 GiB / 2 MiB
    /// blocks and 4 KiB pages.
    pub fn map_range_optimal(
        &mut self,
        virt_start: VirtAddr,
        phys_start: PhysAddr,
        len: u64,
        flags: Aarch64PageFlags,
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

    /// Splits any enclosing 1 GiB or 2 MiB block covering `virt` down to 4 KiB
    /// L3 page entries, preserving exact physical addresses and attributes.
    pub fn ensure_4k_leaf(&mut self, virt: VirtAddr) -> Result<PhysAddr, MapError> {
        let l0_raw = self.access.table(self.root_l0).entries()[virt.p4_index()].raw();
        if !is_table(l0_raw) {
            return Err(MapError::NotMapped);
        }
        let l1_phys = desc_addr(l0_raw);
        let mut l1_raw = self.access.table(l1_phys).entries()[virt.p3_index()].raw();
        if !is_valid(l1_raw) {
            return Err(MapError::NotMapped);
        }

        if is_block(l1_raw) {
            let base_phys = desc_addr(l1_raw).as_u64();
            let leaf_flags = Aarch64PageFlags::from_descriptor(l1_raw);
            let new_l2_phys = self
                .access
                .alloc_zeroed_table()
                .ok_or(MapError::OutOfFrames)?;
            {
                let l2 = self.access.table_mut(new_l2_phys);
                for (i, slot) in l2.entries_mut().iter_mut().enumerate() {
                    let phys = PhysAddr::new(base_phys + (i as u64) * PAGE_SIZE_2M);
                    *slot = block_desc(phys, leaf_flags);
                }
            }
            let td = table_desc(new_l2_phys);
            self.access.table_mut(l1_phys).entries_mut()[virt.p3_index()] = td;
            l1_raw = td.raw();
        }

        let l2_phys = desc_addr(l1_raw);
        let mut l2_raw = self.access.table(l2_phys).entries()[virt.p2_index()].raw();
        if !is_valid(l2_raw) {
            return Err(MapError::NotMapped);
        }

        if is_block(l2_raw) {
            let base_phys = desc_addr(l2_raw).as_u64();
            let leaf_flags = Aarch64PageFlags::from_descriptor(l2_raw);
            let new_l3_phys = self
                .access
                .alloc_zeroed_table()
                .ok_or(MapError::OutOfFrames)?;
            {
                let l3 = self.access.table_mut(new_l3_phys);
                for (i, slot) in l3.entries_mut().iter_mut().enumerate() {
                    let phys = PhysAddr::new(base_phys + (i as u64) * PAGE_SIZE_4K);
                    *slot = page_desc(phys, leaf_flags);
                }
            }
            let td = table_desc(new_l3_phys);
            self.access.table_mut(l2_phys).entries_mut()[virt.p2_index()] = td;
            l2_raw = td.raw();
        }

        let l3_phys = desc_addr(l2_raw);
        let l3_raw = self.access.table(l3_phys).entries()[virt.p1_index()].raw();
        if !is_table(l3_raw) {
            return Err(MapError::NotMapped);
        }
        Ok(l3_phys)
    }

    /// Updates the leaf flags of the 4 KiB page at `virt`, splitting any
    /// enclosing huge block first.
    pub fn update_flags_4k(
        &mut self,
        virt: VirtAddr,
        new_flags: Aarch64PageFlags,
    ) -> Result<PhysAddr, MapError> {
        let l3_phys = self.ensure_4k_leaf(virt)?;
        let slot = &mut self.access.table_mut(l3_phys).entries_mut()[virt.p1_index()];
        let phys = desc_addr(slot.raw());
        *slot = page_desc(phys, new_flags);
        Ok(phys)
    }

    /// Unmaps the exact 4 KiB page at `virt`, splitting any enclosing huge
    /// block first (used to carve unmapped stack/null guard pages).
    pub fn unmap_4k_splitting(&mut self, virt: VirtAddr) -> Result<PhysAddr, MapError> {
        let l3_phys = self.ensure_4k_leaf(virt)?;
        let slot = &mut self.access.table_mut(l3_phys).entries_mut()[virt.p1_index()];
        let phys = desc_addr(slot.raw());
        slot.clear();
        Ok(phys)
    }

    /// Maps `[phys_start, phys_start + len)` identity-mapped (`virt == phys`)
    /// with `flags`, updating any pages already mapped.
    pub fn map_identity_range_idempotent(
        &mut self,
        phys_start: PhysAddr,
        len: u64,
        flags: Aarch64PageFlags,
        allow_1g: bool,
    ) -> Result<MappedRangeStats, MapError> {
        if !phys_start.is_aligned(PAGE_SIZE_4K) || (len & (PAGE_SIZE_4K - 1)) != 0 {
            return Err(MapError::Unaligned);
        }
        let virt_start = VirtAddr::try_new(phys_start.as_u64()).ok_or(MapError::AddressOverflow)?;
        if self.translate(virt_start).is_none()
            && let Ok(stats) = self.map_range_optimal(virt_start, phys_start, len, flags, allow_1g)
        {
            return Ok(stats);
        }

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

    /// Walks all 4 AArch64 levels to translate `virt`, returning
    /// `(phys, page_size, flags)` if mapped.
    pub fn translate(&self, virt: VirtAddr) -> Option<(PhysAddr, PageSize, Aarch64PageFlags)> {
        let l0_raw = self.access.table(self.root_l0).entries()[virt.p4_index()].raw();
        if !is_table(l0_raw) {
            return None;
        }
        let l1_raw = self.access.table(desc_addr(l0_raw)).entries()[virt.p3_index()].raw();
        if !is_valid(l1_raw) {
            return None;
        }
        if is_block(l1_raw) {
            let offset = virt.as_u64() & PageSize::Size1GiB.offset_mask();
            return Some((
                desc_addr(l1_raw).checked_add(offset)?,
                PageSize::Size1GiB,
                Aarch64PageFlags::from_descriptor(l1_raw),
            ));
        }

        let l2_raw = self.access.table(desc_addr(l1_raw)).entries()[virt.p2_index()].raw();
        if !is_valid(l2_raw) {
            return None;
        }
        if is_block(l2_raw) {
            let offset = virt.as_u64() & PageSize::Size2MiB.offset_mask();
            return Some((
                desc_addr(l2_raw).checked_add(offset)?,
                PageSize::Size2MiB,
                Aarch64PageFlags::from_descriptor(l2_raw),
            ));
        }

        let l3_raw = self.access.table(desc_addr(l2_raw)).entries()[virt.p1_index()].raw();
        if !is_table(l3_raw) {
            return None;
        }
        Some((
            desc_addr(l3_raw).checked_add(virt.page_offset())?,
            PageSize::Size4KiB,
            Aarch64PageFlags::from_descriptor(l3_raw),
        ))
    }

    fn ensure_next_table(
        &mut self,
        table_phys: PhysAddr,
        index: usize,
    ) -> Result<PhysAddr, MapError> {
        let raw = self.access.table(table_phys).entries()[index].raw();
        if is_valid(raw) {
            if is_block(raw) {
                return Err(MapError::ParentEntryHugePage);
            }
            return Ok(desc_addr(raw));
        }
        let next_phys = self
            .access
            .alloc_zeroed_table()
            .ok_or(MapError::OutOfFrames)?;
        self.access.table_mut(table_phys).entries_mut()[index] = table_desc(next_phys);
        Ok(next_phys)
    }
}

/// Builds a fresh 4-level AArch64 identity-mapped L0 (`TTBR0_EL1`, `T0SZ = 16`)
/// hierarchy with strict hardware hardening:
///
/// 1. Physical page `0x0000..0x1000` is left **unmapped** (null-pointer guard).
/// 2. All RAM, Bootloader, ACPI, and PersistentMemory regions from `memory_map`
///    are mapped Normal Inner-Shareable WB-WA **RW + PXN + UXN**.
/// 3. All `Mmio` regions and caller-supplied `extra_mmio_ranges` (PL011 UART,
///    GICD, GICR ranges, PCIe ECAM, 64-bit PCIe BARs) are mapped
///    **`Device-nGnRnE` RW + PXN + UXN**.
/// 4. If `pe_image` is provided, every 4 KiB page of the loaded PE32+ image is
///    refined to strict **W^X**: headers & `.rdata` -> `RO + PXN`,
///    `.text` -> `RO + Exec`, `.data`/`.bss` -> `RW + PXN`.
/// 5. Every address in `guard_pages` is unmapped at 4 KiB granularity to form
///    hardware stack guard pages.
pub fn build_aarch64_hardened_identity_tables<A: PageTableAccess>(
    access: &mut A,
    memory_map: &MemoryMap,
    extra_mmio_ranges: &[(PhysAddr, u64)],
    pe_image: Option<PeImageMap<'_>>,
    guard_pages: &[VirtAddr],
    allow_1g: bool,
) -> Result<HardenedTableReport, MapError> {
    let root_l0 = access.alloc_zeroed_table().ok_or(MapError::OutOfFrames)?;
    let mut mapper = Aarch64PageTableMapper::new(root_l0, access);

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
            MemoryRegionKind::Mmio | MemoryRegionKind::Framebuffer => {
                Aarch64PageFlags::mmio_device()
            }
            MemoryRegionKind::Usable
            | MemoryRegionKind::Bootloader
            | MemoryRegionKind::KernelAndModules
            | MemoryRegionKind::AcpiReclaimable
            | MemoryRegionKind::AcpiNvs
            | MemoryRegionKind::PersistentMemory
            | MemoryRegionKind::Reserved => Aarch64PageFlags::kernel_data(),
        };
        let phys = PhysAddr::try_new(start).ok_or(MapError::AddressOverflow)?;
        mapper.map_identity_range_idempotent(phys, end - start, flags, allow_1g)?;
    }

    // 2. Map explicit hardware MMIO ranges (PL011, GICD, GICR, PCIe ECAM, BARs).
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
            Aarch64PageFlags::mmio_device(),
            allow_1g,
        )?;
    }

    // 3. Enforce strict W^X on PE32+ image sections.
    let mut wx_code_pages = 0usize;
    let mut wx_rodata_pages = 0usize;
    let mut wx_data_pages = 0usize;
    if let Some(pe) = pe_image {
        let base = pe.image_base.as_u64();
        let hdr_len =
            (u64::from(pe.size_of_headers).max(1) + PAGE_SIZE_4K - 1) & !(PAGE_SIZE_4K - 1);
        if VirtAddr::try_new(base).is_some() {
            mapper.map_identity_range_idempotent(
                pe.image_base,
                hdr_len,
                Aarch64PageFlags::kernel_rodata(),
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
            let flags = if sec.is_executable() && !sec.is_writable() {
                Aarch64PageFlags::kernel_code()
            } else if sec.is_writable() {
                Aarch64PageFlags::kernel_data()
            } else {
                Aarch64PageFlags::kernel_rodata()
            };
            mapper.map_identity_range_idempotent(sec_phys, len, flags, false)?;
            let pages = (len / PAGE_SIZE_4K) as usize;
            if flags == Aarch64PageFlags::kernel_code() {
                wx_code_pages += pages;
            } else if flags == Aarch64PageFlags::kernel_rodata() {
                wx_rodata_pages += pages;
            } else {
                wx_data_pages += pages;
            }
        }
    }

    // 4. Carve unmapped 4 KiB stack guard pages and guarantee null page unmapped.
    let mut guard_pages_unmapped = 0usize;
    for &g in guard_pages {
        let aligned = VirtAddr::new_truncate(g.as_u64() & !(PAGE_SIZE_4K - 1));
        if mapper.unmap_4k_splitting(aligned).is_ok() {
            guard_pages_unmapped += 1;
        }
    }
    if mapper.translate(VirtAddr::ZERO).is_some()
        && mapper.unmap_4k_splitting(VirtAddr::ZERO).is_ok()
    {
        guard_pages_unmapped += 1;
    }

    Ok(HardenedTableReport {
        pml4_phys: root_l0,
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
    use crate::{
        memory_map::MemoryRegion,
        paging::PageTable,
        pe::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, PeSection},
    };

    struct MockPageTables {
        tables: Vec<Box<PageTable>>,
    }

    impl MockPageTables {
        fn new() -> Self {
            Self { tables: Vec::new() }
        }
    }

    impl PageTableAccess for MockPageTables {
        fn alloc_zeroed_table(&mut self) -> Option<PhysAddr> {
            let idx = self.tables.len();
            self.tables.push(Box::new(PageTable::new()));
            Some(PhysAddr::new(((idx + 1) as u64) * PAGE_SIZE_4K))
        }

        fn table(&self, phys: PhysAddr) -> &PageTable {
            let idx = (phys.as_u64() / PAGE_SIZE_4K) as usize - 1;
            &self.tables[idx]
        }

        fn table_mut(&mut self, phys: PhysAddr) -> &mut PageTable {
            let idx = (phys.as_u64() / PAGE_SIZE_4K) as usize - 1;
            &mut self.tables[idx]
        }
    }

    #[test]
    fn aarch64_hardened_tables_enforce_wx_device_mmio_and_guard_pages() {
        let mut mock = MockPageTables::new();
        let mut mmap = MemoryMap::new();
        // QEMU virt RAM starting at 1 GiB (0x4000_0000), 64 MiB.
        mmap.push(MemoryRegion::new(
            PhysAddr::new(0x4000_0000),
            64 * 1024 * 1024,
            MemoryRegionKind::Usable,
        ))
        .unwrap();
        mmap.normalize().unwrap();

        let image_base = PhysAddr::new(0x4040_0000);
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
        let pe = PeImageMap {
            image_base,
            size_of_headers: 0x400,
            sections: &sections,
        };
        let guard = VirtAddr::new(0x4100_0000);
        let mmio = [
            (PhysAddr::new(0x0800_0000), 0x1_0000),       // GICD
            (PhysAddr::new(0x080A_0000), 0xF6_0000),      // GICR
            (PhysAddr::new(0x0900_0000), 0x1000),         // PL011
            (PhysAddr::new(0x40_1000_0000), 0x1000_0000), // 256 MiB PCIe ECAM
            (PhysAddr::new(0x80_0000_0000), 0x0040_0000), // 64-bit PCIe BAR
        ];

        let report = build_aarch64_hardened_identity_tables(
            &mut mock,
            &mmap,
            &mmio,
            Some(pe),
            &[guard],
            true,
        )
        .unwrap();

        assert_eq!(report.wx_code_pages, 2);
        assert_eq!(report.wx_rodata_pages, 2); // 1 header + 1 .rdata
        assert_eq!(report.wx_data_pages, 1);
        assert_eq!(report.guard_pages_unmapped, 1);

        let mapper = Aarch64PageTableMapper::new(report.pml4_phys, &mut mock);
        assert!(mapper.translate(VirtAddr::ZERO).is_none());
        assert!(mapper.translate(guard).is_none());

        // .text = RO + Exec (no PXN)
        let (p_text, sz_text, f_text) = mapper.translate(VirtAddr::new(0x4040_1000)).unwrap();
        assert_eq!(p_text, PhysAddr::new(0x4040_1000));
        assert_eq!(sz_text, PageSize::Size4KiB);
        assert_eq!(f_text, Aarch64PageFlags::kernel_code());
        assert!(!f_text.contains(Aarch64PageFlags::PXN));
        assert!(f_text.contains(Aarch64PageFlags::AP_EL1_RO));

        // .rdata = RO + PXN
        let (_, _, f_ro) = mapper.translate(VirtAddr::new(0x4040_3000)).unwrap();
        assert_eq!(f_ro, Aarch64PageFlags::kernel_rodata());
        assert!(f_ro.contains(Aarch64PageFlags::PXN));
        assert!(f_ro.contains(Aarch64PageFlags::AP_EL1_RO));

        // .data = RW + PXN
        let (_, _, f_rw) = mapper.translate(VirtAddr::new(0x4040_4000)).unwrap();
        assert_eq!(f_rw, Aarch64PageFlags::kernel_data());
        assert!(f_rw.contains(Aarch64PageFlags::PXN));

        // High 64-bit PCIe ECAM & BAR = Device-nGnRnE + PXN, mapped via 2 MiB blocks!
        let (p_ecam, sz_ecam, f_ecam) = mapper.translate(VirtAddr::new(0x40_1000_0000)).unwrap();
        assert_eq!(p_ecam, PhysAddr::new(0x40_1000_0000));
        assert_eq!(sz_ecam, PageSize::Size2MiB);
        assert_eq!(f_ecam, Aarch64PageFlags::mmio_device());

        let (p_bar, sz_bar, f_bar) = mapper.translate(VirtAddr::new(0x80_0020_0000)).unwrap();
        assert_eq!(p_bar, PhysAddr::new(0x80_0020_0000));
        assert_eq!(sz_bar, PageSize::Size2MiB);
        assert_eq!(f_bar, Aarch64PageFlags::mmio_device());
    }
}
