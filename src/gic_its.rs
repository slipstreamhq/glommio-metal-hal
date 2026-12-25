//! Pure-safe `#![forbid(unsafe_code)]` ARM GICv3 Interrupt Translation Service
//! (ITS) command encoder and LPI layout definitions.
//!
//! Hardware MMIO command-queue submission lives in `arch::aarch64::GicV3Its`;
//! keeping the command-word bitfields here allows full host-side unit testing
//! on `x86_64` and `aarch64`.

#![forbid(unsafe_code)]

use crate::addr::PhysAddr;

/// First Locality-specific Peripheral Interrupt (LPI) INTID defined by GICv3.
pub const GIC_LPI_BASE: u32 = 8192;

/// Offset of `GITS_TRANSLATER` from the GICv3 ITS base address (PCIe MSI-X
/// message target address = `its_base + GITS_TRANSLATER_OFFSET`).
pub const GITS_TRANSLATER_OFFSET: u64 = 0x1_0040;

/// Maximum number of device IRQ slots mapped to LPIs (`8192..8256`), matching
/// `glommio_metal_runtime::irq::DEVICE_IRQ_SLOTS`.
pub const MAX_ITS_LPI_SLOTS: usize = 64;

/// Returns the physical MSI-X target address (`GITS_TRANSLATER`) for an ITS at `its_base`.
#[inline]
#[must_use]
pub const fn msix_translater_addr(its_base: PhysAddr) -> u64 {
    its_base.as_u64().saturating_add(GITS_TRANSLATER_OFFSET)
}

/// Converts a logical bare-metal device IRQ slot (`0..64`) into its GICv3 LPI
/// INTID (`8192..8256`).
#[inline]
#[must_use]
pub const fn lpi_for_device_slot(slot: u8) -> Option<u32> {
    if (slot as usize) < MAX_ITS_LPI_SLOTS {
        Some(GIC_LPI_BASE + slot as u32)
    } else {
        None
    }
}

/// Converts a GICv3 LPI INTID (`8192..8256`) back into its bare-metal device
/// IRQ slot (`0..64`).
#[inline]
#[must_use]
pub const fn device_slot_for_lpi(intid: u32) -> Option<u8> {
    if intid >= GIC_LPI_BASE && (intid - GIC_LPI_BASE) < MAX_ITS_LPI_SLOTS as u32 {
        Some((intid - GIC_LPI_BASE) as u8)
    } else {
        None
    }
}

/// 32-byte (four 64-bit little-endian words) ARM GICv3 ITS Command Queue entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C, align(32))]
pub struct ItsCommand {
    /// Four 64-bit little-endian command words (`DW0..DW3`).
    pub words: [u64; 4],
}

impl ItsCommand {
    /// Opcode: `SYNC` (`0x05`).
    pub const CMD_SYNC: u64 = 0x05;
    /// Opcode: `MAPD` (`0x08`).
    pub const CMD_MAPD: u64 = 0x08;
    /// Opcode: `MAPC` (`0x09`).
    pub const CMD_MAPC: u64 = 0x09;
    /// Opcode: `MAPTI` (`0x0A`).
    pub const CMD_MAPTI: u64 = 0x0A;
    /// Opcode: `INV` (`0x0C`).
    pub const CMD_INV: u64 = 0x0C;
    /// Opcode: `INVALL` (`0x0D`).
    pub const CMD_INVALL: u64 = 0x0D;

    /// Builds a `MAPD` command mapping `device_id` to a 256-byte-aligned
    /// Interrupt Translation Table at `itt_phys` supporting `2^(size_bits + 1)`
    /// EventIDs.
    #[inline]
    #[must_use]
    pub const fn mapd(device_id: u32, itt_phys: PhysAddr, size_bits: u8, valid: bool) -> Self {
        let dw0 = Self::CMD_MAPD | ((device_id as u64) << 32);
        let dw1 = (size_bits as u64) & 0x1F;
        let itt_field = itt_phys.as_u64() & 0x000F_FFFF_FFFF_FF00;
        let dw2 = itt_field | if valid { 1u64 << 63 } else { 0 };
        Self {
            words: [dw0, dw1, dw2, 0],
        }
    }

    /// Builds a `MAPC` command mapping `collection_id` to `rd_target`
    /// (`GICR` physical address when `GITS_TYPER.PTA == 1`, or `ProcessorNumber << 16`
    /// when `GITS_TYPER.PTA == 0`).
    #[inline]
    #[must_use]
    pub const fn mapc(collection_id: u16, rd_target: u64, valid: bool) -> Self {
        let dw0 = Self::CMD_MAPC;
        let rd_field = rd_target & 0x0007_FFFF_FFFF_0000;
        let dw2 = (collection_id as u64) | rd_field | if valid { 1u64 << 63 } else { 0 };
        Self {
            words: [dw0, 0, dw2, 0],
        }
    }

    /// Builds a `MAPTI` command translating `(device_id, event_id)` into
    /// `lpi_intid` routed to `collection_id`.
    #[inline]
    #[must_use]
    pub const fn mapti(
        device_id: u32,
        event_id: u32,
        lpi_intid: u32,
        collection_id: u16,
    ) -> Self {
        let dw0 = Self::CMD_MAPTI | ((device_id as u64) << 32);
        let dw1 = (event_id as u64) | ((lpi_intid as u64) << 32);
        let dw2 = collection_id as u64;
        Self {
            words: [dw0, dw1, dw2, 0],
        }
    }

    /// Builds an `INV` command invalidating cached LPI configuration for
    /// `(device_id, event_id)`.
    #[inline]
    #[must_use]
    pub const fn inv(device_id: u32, event_id: u32) -> Self {
        let dw0 = Self::CMD_INV | ((device_id as u64) << 32);
        let dw1 = event_id as u64;
        Self {
            words: [dw0, dw1, 0, 0],
        }
    }

    /// Builds an `INVALL` command invalidating all cached LPI configurations
    /// associated with `collection_id`.
    #[inline]
    #[must_use]
    pub const fn invall(collection_id: u16) -> Self {
        Self {
            words: [Self::CMD_INVALL, 0, collection_id as u64, 0],
        }
    }

    /// Builds a `SYNC` barrier command targeting `rd_target`.
    #[inline]
    #[must_use]
    pub const fn sync(rd_target: u64) -> Self {
        let rd_field = rd_target & 0x0007_FFFF_FFFF_0000;
        Self {
            words: [Self::CMD_SYNC, 0, rd_field, 0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_gicv3_its_commands_and_lpi_slot_mapping() {
        let its = PhysAddr::new(0x0808_0000);
        assert_eq!(msix_translater_addr(its), 0x0809_0040);
        assert_eq!(lpi_for_device_slot(0), Some(8192));
        assert_eq!(lpi_for_device_slot(63), Some(8255));
        assert_eq!(lpi_for_device_slot(64), None);
        assert_eq!(device_slot_for_lpi(8192), Some(0));
        assert_eq!(device_slot_for_lpi(8255), Some(63));
        assert_eq!(device_slot_for_lpi(27), None);

        let mapd = ItsCommand::mapd(0x0018, PhysAddr::new(0x4100_0000), 4, true);
        assert_eq!(mapd.words[0], 0x08 | (0x18u64 << 32));
        assert_eq!(mapd.words[1], 4);
        assert_eq!(mapd.words[2], 0x4100_0000 | (1u64 << 63));

        let mapc = ItsCommand::mapc(0, 0x080A_0000, true);
        assert_eq!(mapc.words[0], 0x09);
        assert_eq!(mapc.words[2], 0x080A_0000 | (1u64 << 63));

        let mapti = ItsCommand::mapti(0x0018, 2, 8194, 0);
        assert_eq!(mapti.words[0], 0x0A | (0x18u64 << 32));
        assert_eq!(mapti.words[1], 2 | (8194u64 << 32));
        assert_eq!(mapti.words[2], 0);

        let inv = ItsCommand::inv(0x0018, 2);
        assert_eq!(inv.words[0], 0x0C | (0x18u64 << 32));
        assert_eq!(inv.words[1], 2);

        let sync = ItsCommand::sync(0x080A_0000);
        assert_eq!(sync.words[0], 0x05);
        assert_eq!(sync.words[2], 0x080A_0000);
    }
}
