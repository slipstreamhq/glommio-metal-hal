//! Physical and virtual address primitives, page sizes, and O(1) direct-map
//! translation.

#![forbid(unsafe_code)]

use core::fmt;

/// Standard 4 KiB base page size in bytes.
pub const PAGE_SIZE_4K: u64 = 4096;

/// 2 MiB hugepage size in bytes.
pub const PAGE_SIZE_2M: u64 = 2 * 1024 * 1024;

/// 1 GiB hugepage size in bytes.
pub const PAGE_SIZE_1G: u64 = 1024 * 1024 * 1024;

/// Supported x86_64 / aarch64 hardware page granularities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PageSize {
    /// 4 KiB base page.
    Size4KiB,
    /// 2 MiB huge page.
    Size2MiB,
    /// 1 GiB huge page.
    Size1GiB,
}

impl PageSize {
    /// Size of this page granularity in bytes.
    #[inline]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Size4KiB => PAGE_SIZE_4K,
            Self::Size2MiB => PAGE_SIZE_2M,
            Self::Size1GiB => PAGE_SIZE_1G,
        }
    }

    /// Number of 4 KiB base frames covered by one page of this size.
    #[inline]
    pub const fn frames_4k(self) -> usize {
        (self.bytes() / PAGE_SIZE_4K) as usize
    }

    /// Alignment mask (`bytes() - 1`).
    #[inline]
    pub const fn offset_mask(self) -> u64 {
        self.bytes() - 1
    }
}

/// Physical memory address (52-bit physical address space on x86_64/aarch64).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct PhysAddr(u64);

impl PhysAddr {
    /// Mask of valid 52-bit physical address bits.
    pub const MAX_VALID: u64 = (1u64 << 52) - 1;

    /// Zero physical address.
    pub const ZERO: Self = Self(0);

    /// Creates a new [`PhysAddr`] if `addr` fits in the 52-bit physical address
    /// space, returning `None` otherwise.
    #[inline]
    pub const fn try_new(addr: u64) -> Option<Self> {
        if addr <= Self::MAX_VALID {
            Some(Self(addr))
        } else {
            None
        }
    }

    /// Creates a [`PhysAddr`], panicking if bits `52..64` are non-zero.
    #[inline]
    pub const fn new(addr: u64) -> Self {
        assert!(
            addr <= Self::MAX_VALID,
            "physical address exceeds 52-bit hardware limit"
        );
        Self(addr)
    }

    /// Truncates bits `52..64` and returns a [`PhysAddr`].
    #[inline]
    pub const fn new_truncate(addr: u64) -> Self {
        Self(addr & Self::MAX_VALID)
    }

    /// Returns the raw `u64` address value.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns whether this address is zero.
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// Returns whether this address is aligned to `align` (which must be a
    /// non-zero power of two).
    #[inline]
    pub const fn is_aligned(self, align: u64) -> bool {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        (self.0 & (align - 1)) == 0
    }

    /// Returns whether this address is aligned to `page_size`.
    #[inline]
    pub const fn is_page_aligned(self, page_size: PageSize) -> bool {
        (self.0 & page_size.offset_mask()) == 0
    }

    /// Aligns this address downward to `align` (must be a power of two).
    #[inline]
    pub const fn align_down(self, align: u64) -> Self {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self(self.0 & !(align - 1))
    }

    /// Aligns this address upward to `align` (must be a power of two), returning
    /// `None` if rounding up overflows the 52-bit physical address space.
    #[inline]
    pub const fn align_up(self, align: u64) -> Option<Self> {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        let mask = align - 1;
        match self.0.checked_add(mask) {
            Some(v) => Self::try_new(v & !mask),
            None => None,
        }
    }

    /// Checked addition of a byte offset, enforcing the 52-bit limit.
    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Self::try_new(v),
            None => None,
        }
    }

    /// Checked subtraction of a byte offset.
    #[inline]
    pub const fn checked_sub(self, offset: u64) -> Option<Self> {
        match self.0.checked_sub(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Returns the 4 KiB physical frame number (`addr / 4096`).
    #[inline]
    pub const fn frame_number(self) -> u64 {
        self.0 >> 12
    }

    /// Constructs a [`PhysAddr`] from a 4 KiB frame number, returning `None`
    /// if it exceeds the 52-bit physical space.
    #[inline]
    pub const fn from_frame_number(frame: u64) -> Option<Self> {
        match frame.checked_shl(12) {
            Some(addr) => Self::try_new(addr),
            None => None,
        }
    }
}

impl fmt::Debug for PhysAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PhysAddr({:#018x})", self.0)
    }
}

impl fmt::LowerHex for PhysAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

/// Canonical virtual memory address (4-level 48-bit paging sign-extended).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct VirtAddr(u64);

impl VirtAddr {
    /// Zero virtual address.
    pub const ZERO: Self = Self(0);

    /// Returns whether `addr` is canonical under 4-level 48-bit paging
    /// (bits `48..64` must all match bit `47`).
    #[inline]
    pub const fn is_canonical(addr: u64) -> bool {
        let top = addr >> 47;
        top == 0 || top == 0x1_FFFF
    }

    /// Creates a canonical [`VirtAddr`], returning `None` if non-canonical.
    #[inline]
    pub const fn try_new(addr: u64) -> Option<Self> {
        if Self::is_canonical(addr) {
            Some(Self(addr))
        } else {
            None
        }
    }

    /// Creates a canonical [`VirtAddr`], panicking if non-canonical.
    #[inline]
    pub const fn new(addr: u64) -> Self {
        assert!(
            Self::is_canonical(addr),
            "virtual address is not canonical for 4-level paging"
        );
        Self(addr)
    }

    /// Sign-extends bit 47 into bits `48..64` to form a canonical [`VirtAddr`].
    #[inline]
    pub const fn new_truncate(addr: u64) -> Self {
        Self(((addr << 16) as i64 >> 16) as u64)
    }

    /// Returns the raw `u64` address value.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns whether this address is zero.
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// Returns whether this address is aligned to `align` (power of two).
    #[inline]
    pub const fn is_aligned(self, align: u64) -> bool {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        (self.0 & (align - 1)) == 0
    }

    /// Returns whether this address is aligned to `page_size`.
    #[inline]
    pub const fn is_page_aligned(self, page_size: PageSize) -> bool {
        (self.0 & page_size.offset_mask()) == 0
    }

    /// Aligns downward to `align` (power of two).
    #[inline]
    pub const fn align_down(self, align: u64) -> Self {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self(self.0 & !(align - 1))
    }

    /// Aligns upward to `align` (power of two), returning `None` on overflow
    /// or non-canonical result.
    #[inline]
    pub const fn align_up(self, align: u64) -> Option<Self> {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        let mask = align - 1;
        match self.0.checked_add(mask) {
            Some(v) => Self::try_new(v & !mask),
            None => None,
        }
    }

    /// Checked addition of a byte offset, verifying the result remains
    /// canonical.
    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Self::try_new(v),
            None => None,
        }
    }

    /// Checked subtraction of a byte offset, verifying the result remains
    /// canonical.
    #[inline]
    pub const fn checked_sub(self, offset: u64) -> Option<Self> {
        match self.0.checked_sub(offset) {
            Some(v) => Self::try_new(v),
            None => None,
        }
    }

    /// 9-bit PML4 (Level 4) index (`bits 39..48`).
    #[inline]
    pub const fn p4_index(self) -> usize {
        ((self.0 >> 39) & 0x1FF) as usize
    }

    /// 9-bit PDPT (Level 3) index (`bits 30..39`).
    #[inline]
    pub const fn p3_index(self) -> usize {
        ((self.0 >> 30) & 0x1FF) as usize
    }

    /// 9-bit PD (Level 2) index (`bits 21..30`).
    #[inline]
    pub const fn p2_index(self) -> usize {
        ((self.0 >> 21) & 0x1FF) as usize
    }

    /// 9-bit PT (Level 1) index (`bits 12..21`).
    #[inline]
    pub const fn p1_index(self) -> usize {
        ((self.0 >> 12) & 0x1FF) as usize
    }

    /// 12-bit offset within a 4 KiB page (`bits 0..12`).
    #[inline]
    pub const fn page_offset(self) -> u64 {
        self.0 & 0xFFF
    }
}

impl fmt::Debug for VirtAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VirtAddr({:#018x})", self.0)
    }
}

impl fmt::LowerHex for VirtAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

/// Linear direct-map offset translating physical addresses to virtual addresses
/// in O(1) (`virt = base + phys`).
///
/// An offset of `0` represents an identity map (`virt == phys`), which is the
/// standard UEFI Boot Services layout and common for single-address-space
/// unikernels. Higher-half kernels typically place `base` at a 1 GiB-aligned
/// canonical upper-half address such as `0xFFFF_8880_0000_0000`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DirectMapOffset {
    base: u64,
    mapped_len: u64,
}

impl DirectMapOffset {
    /// Identity mapping (`virt == phys`) covering `[0, mapped_len)`.
    #[inline]
    pub const fn identity(mapped_len: u64) -> Self {
        assert!(
            mapped_len <= (1u64 << 47),
            "identity map length exceeds lower canonical half"
        );
        Self {
            base: 0,
            mapped_len,
        }
    }

    /// Creates a linear direct map starting at `base` covering physical bytes
    /// `[0, mapped_len)`.
    ///
    /// Returns `None` if `base` is not 4 KiB aligned, non-canonical, or if the
    /// mapped end address overflows or becomes non-canonical.
    #[inline]
    pub const fn try_new(base: u64, mapped_len: u64) -> Option<Self> {
        if (base & (PAGE_SIZE_4K - 1)) != 0 || !VirtAddr::is_canonical(base) {
            return None;
        }
        if mapped_len == 0 {
            return Some(Self { base, mapped_len });
        }
        let Some(last) = base.checked_add(mapped_len - 1) else {
            return None;
        };
        if !VirtAddr::is_canonical(last) {
            return None;
        }
        // Reject ranges crossing the canonical hole between lower and upper half.
        let base_upper = (base >> 47) != 0;
        let last_upper = (last >> 47) != 0;
        if base_upper != last_upper {
            return None;
        }
        Some(Self { base, mapped_len })
    }

    /// Virtual base address of the direct map.
    #[inline]
    pub const fn base(self) -> u64 {
        self.base
    }

    /// Length in bytes covered by this direct map.
    #[inline]
    pub const fn mapped_len(self) -> u64 {
        self.mapped_len
    }

    /// Translates `phys` into its direct-mapped [`VirtAddr`], returning `None`
    /// if `phys` lies outside `[0, mapped_len)`.
    #[inline]
    pub const fn phys_to_virt(self, phys: PhysAddr) -> Option<VirtAddr> {
        if phys.as_u64() >= self.mapped_len {
            return None;
        }
        match self.base.checked_add(phys.as_u64()) {
            Some(v) => VirtAddr::try_new(v),
            None => None,
        }
    }

    /// Translates a direct-mapped [`VirtAddr`] back to its [`PhysAddr`],
    /// returning `None` if `virt` lies outside `[base, base + mapped_len)`.
    #[inline]
    pub const fn virt_to_phys(self, virt: VirtAddr) -> Option<PhysAddr> {
        let Some(offset) = virt.as_u64().checked_sub(self.base) else {
            return None;
        };
        if offset >= self.mapped_len {
            return None;
        }
        PhysAddr::try_new(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phys_addr_alignment_and_frame_roundtrip() {
        let a = PhysAddr::new(0x1234_5678);
        assert_eq!(a.align_down(PAGE_SIZE_4K), PhysAddr::new(0x1234_5000));
        assert_eq!(a.align_up(PAGE_SIZE_4K), Some(PhysAddr::new(0x1234_6000)));
        assert_eq!(a.frame_number(), 0x12345);
        assert_eq!(
            PhysAddr::from_frame_number(0x12345),
            Some(PhysAddr::new(0x1234_5000))
        );
        assert!(PhysAddr::try_new(1u64 << 52).is_none());
        assert!(
            PhysAddr::new(PhysAddr::MAX_VALID)
                .align_up(PAGE_SIZE_4K)
                .is_none()
        );
    }

    #[test]
    fn virt_addr_canonical_and_indices() {
        assert!(VirtAddr::try_new(0x0000_7FFF_FFFF_FFFF).is_some());
        assert!(VirtAddr::try_new(0x0000_8000_0000_0000).is_none());
        assert!(VirtAddr::try_new(0xFFFF_7FFF_FFFF_FFFF).is_none());
        assert!(VirtAddr::try_new(0xFFFF_8000_0000_0000).is_some());

        let v = VirtAddr::new(0xFFFF_8880_4020_1234);
        assert_eq!(v.p4_index(), 273);
        assert_eq!(v.p3_index(), 1);
        assert_eq!(v.p2_index(), 1);
        assert_eq!(v.p1_index(), 1);
        assert_eq!(v.page_offset(), 0x234);
    }

    #[test]
    fn direct_map_roundtrip_and_bounds() {
        let dm = DirectMapOffset::try_new(0xFFFF_8880_0000_0000, 64 * PAGE_SIZE_1G).unwrap();
        let p = PhysAddr::new(0x0000_0001_0020_3000);
        let v = dm.phys_to_virt(p).unwrap();
        assert_eq!(v, VirtAddr::new(0xFFFF_8881_0020_3000));
        assert_eq!(dm.virt_to_phys(v), Some(p));
        assert!(dm.phys_to_virt(PhysAddr::new(64 * PAGE_SIZE_1G)).is_none());
        assert!(
            dm.virt_to_phys(VirtAddr::new(0xFFFF_887F_FFFF_F000))
                .is_none()
        );

        // Rejects crossing the canonical hole.
        assert!(DirectMapOffset::try_new(0x0000_7FFF_FFFF_F000, 2 * PAGE_SIZE_4K).is_none());
    }
}
