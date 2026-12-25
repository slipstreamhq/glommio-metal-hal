//! Zero-allocation, checksum-verified pure-Rust ACPI 1.0/2.0+ table parser for
//! RSDP, RSDT/XSDT, MADT (x86 xAPIC/x2APIC/IO-APIC and ARM64 GICC/GICD/GICR),
//! SRAT (NUMA CPU and memory affinity), MCFG (PCIe ECAM regions), SPCR
//! (serial console MMIO), and FADT (ARM64 PSCI conduit flags).

#![forbid(unsafe_code)]

use crate::addr::PhysAddr;

/// Maximum number of logical CPU cores recorded inline in [`MadtInfo`] /
/// [`CpuTopology`].
pub const MAX_CPUS: usize = 256;

/// Maximum number of IO-APIC entries recorded inline in [`MadtInfo`].
pub const MAX_IO_APICS: usize = 16;

/// Maximum number of interrupt source overrides recorded inline in [`MadtInfo`].
pub const MAX_ISO_ENTRIES: usize = 32;

/// Maximum number of ARM64 GIC Redistributor discovery ranges recorded inline
/// in [`MadtInfo`] / [`CpuTopology`].
pub const MAX_GICR_RANGES: usize = 16;

/// Maximum number of ARM64 GIC Interrupt Translation Service (ITS) controllers
/// recorded inline in [`MadtInfo`] / [`CpuTopology`].
pub const MAX_GIC_ITS: usize = 8;

/// Maximum number of ACPI WDAT instruction entries parsed inline.
pub const MAX_WDAT_ENTRIES: usize = 64;

/// Maximum number of ARM SBSA Generic Watchdog blocks parsed from ACPI GTDT.
pub const MAX_SBSA_WATCHDOGS: usize = 4;

/// Packs an ARM64 64-bit `MPIDR_EL1` affinity value (`Aff3[39:32]`,
/// `Aff2[23:16]`, `Aff1[15:8]`, `Aff0[7:0]`) losslessly into the 32-bit
/// `GICR_TYPER.Affinity_Value` / `apic_id` representation.
#[inline]
pub const fn pack_mpidr_u32(mpidr: u64) -> u32 {
    ((((mpidr >> 32) & 0xFF) << 24) | (mpidr & 0x00FF_FFFF)) as u32
}

/// Unpacks a 32-bit packed ARM64 affinity identifier back into the 64-bit
/// `MPIDR_EL1` affinity bits (`Aff3[39:32] | Aff2[23:16] | Aff1[15:8] | Aff0[7:0]`).
#[inline]
pub const fn unpack_mpidr_u32(packed: u32) -> u64 {
    (((packed as u64) & 0xFF00_0000) << 8) | ((packed as u64) & 0x00FF_FFFF)
}

/// Maximum number of NUMA memory affinity ranges recorded inline in [`SratInfo`].
pub const MAX_SRAT_MEM_RANGES: usize = 64;

/// Maximum number of PCIe ECAM regions recorded inline in [`McfgInfo`].
pub const MAX_MCFG_REGIONS: usize = 16;

/// Errors returned while validating or parsing ACPI tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcpiError {
    /// Input slice is shorter than the fixed header or declared table length.
    Truncated,
    /// Table signature did not match the expected 4-byte or 8-byte tag.
    BadSignature,
    /// Byte-sum checksum validation failed.
    BadChecksum,
    /// Declared length field is smaller than the minimum header size.
    InvalidLength,
    /// A variable-length sub-entry had a zero or out-of-bounds length.
    MalformedEntry,
    /// Fixed inline capacity was exceeded while collecting entries.
    CapacityExceeded,
}

/// Validates an ACPI byte-sum checksum (`sum(bytes) mod 256 == 0`).
#[inline]
pub fn verify_checksum(bytes: &[u8]) -> bool {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

/// Parsed ACPI Root System Description Pointer (RSDP v1 or v2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RsdpInfo {
    /// 6-byte OEM identifier.
    pub oem_id: [u8; 6],
    /// ACPI revision (`0` = ACPI 1.0 RSDT only, `>= 2` = ACPI 2.0+ XSDT).
    pub revision: u8,
    /// 32-bit RSDT physical address.
    pub rsdt_addr: PhysAddr,
    /// 64-bit XSDT physical address when `revision >= 2`.
    pub xsdt_addr: Option<PhysAddr>,
}

/// Parses and validates an ACPI 1.0 (20-byte) or ACPI 2.0 (36-byte) RSDP.
pub fn parse_rsdp(bytes: &[u8]) -> Result<RsdpInfo, AcpiError> {
    if bytes.len() < 20 {
        return Err(AcpiError::Truncated);
    }
    if &bytes[0..8] != b"RSD PTR " {
        return Err(AcpiError::BadSignature);
    }
    if !verify_checksum(&bytes[0..20]) {
        return Err(AcpiError::BadChecksum);
    }
    let mut oem_id = [0u8; 6];
    oem_id.copy_from_slice(&bytes[9..15]);
    let revision = bytes[15];
    let rsdt_raw = read_u32_le(bytes, 16).ok_or(AcpiError::Truncated)? as u64;
    let rsdt_addr = PhysAddr::try_new(rsdt_raw).ok_or(AcpiError::MalformedEntry)?;

    let xsdt_addr = if revision >= 2 {
        if bytes.len() < 36 {
            return Err(AcpiError::Truncated);
        }
        let length = read_u32_le(bytes, 20).ok_or(AcpiError::Truncated)? as usize;
        if length < 36 {
            return Err(AcpiError::InvalidLength);
        }
        if length > bytes.len() {
            return Err(AcpiError::Truncated);
        }
        if !verify_checksum(&bytes[..length]) {
            return Err(AcpiError::BadChecksum);
        }
        let xsdt_raw = read_u64_le(bytes, 24).ok_or(AcpiError::Truncated)?;
        Some(PhysAddr::try_new(xsdt_raw).ok_or(AcpiError::MalformedEntry)?)
    } else {
        None
    };

    Ok(RsdpInfo {
        oem_id,
        revision,
        rsdt_addr,
        xsdt_addr,
    })
}

/// Standard 36-byte ACPI System Description Table header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdtHeader {
    /// 4-byte ASCII signature (e.g., `b"XSDT"`, `b"APIC"`, `b"SRAT"`, `b"MCFG"`).
    pub signature: [u8; 4],
    /// Total length of the table in bytes including this 36-byte header.
    pub length: u32,
    /// Table revision.
    pub revision: u8,
    /// 6-byte OEM ID.
    pub oem_id: [u8; 6],
    /// 8-byte OEM table ID.
    pub oem_table_id: [u8; 8],
}

/// Parses and checksum-validates a standard ACPI SDT table slice.
pub fn parse_sdt_header(bytes: &[u8]) -> Result<(SdtHeader, &[u8]), AcpiError> {
    if bytes.len() < 36 {
        return Err(AcpiError::Truncated);
    }
    let length = read_u32_le(bytes, 4).ok_or(AcpiError::Truncated)?;
    let len_usize = length as usize;
    if len_usize < 36 {
        return Err(AcpiError::InvalidLength);
    }
    if len_usize > bytes.len() {
        return Err(AcpiError::Truncated);
    }
    let table = &bytes[..len_usize];
    if !verify_checksum(table) {
        return Err(AcpiError::BadChecksum);
    }
    let mut signature = [0u8; 4];
    signature.copy_from_slice(&table[0..4]);
    let mut oem_id = [0u8; 6];
    oem_id.copy_from_slice(&table[10..16]);
    let mut oem_table_id = [0u8; 8];
    oem_table_id.copy_from_slice(&table[16..24]);

    Ok((
        SdtHeader {
            signature,
            length,
            revision: table[8],
            oem_id,
            oem_table_id,
        },
        table,
    ))
}

/// Parses physical table addresses from an ACPI `RSDT` (32-bit entries) or
/// `XSDT` (64-bit entries) into `out`, returning the number of addresses written.
pub fn parse_root_sdt_entries(bytes: &[u8], out: &mut [PhysAddr]) -> Result<usize, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    let entry_size = match &hdr.signature {
        b"RSDT" => 4usize,
        b"XSDT" => 8usize,
        _ => return Err(AcpiError::BadSignature),
    };
    let payload = &table[36..];
    if payload.len() % entry_size != 0 {
        return Err(AcpiError::MalformedEntry);
    }
    let count = payload.len() / entry_size;
    if count > out.len() {
        return Err(AcpiError::CapacityExceeded);
    }
    for (idx, chunk) in payload.chunks_exact(entry_size).enumerate() {
        let raw = if entry_size == 4 {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64
        } else {
            u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        };
        out[idx] = PhysAddr::try_new(raw).ok_or(AcpiError::MalformedEntry)?;
    }
    Ok(count)
}

/// Processor Local APIC / x2APIC / ARM64 GICC entry discovered in the MADT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MadtCpu {
    /// Hardware APIC / x2APIC identifier (x86_64) or packed 32-bit MPIDR
    /// affinity (`pack_mpidr_u32(mpidr)` on aarch64).
    pub apic_id: u32,
    /// Full 64-bit ARM64 `MPIDR` affinity value (`0` on x86_64).
    pub mpidr: u64,
    /// Optional per-CPU GICv3/v4 Redistributor base address from MADT GICC.
    pub gicr_base_addr: Option<PhysAddr>,
    /// ACPI processor UID.
    pub acpi_uid: u32,
    /// `true` if the CPU is enabled or online-capable.
    pub usable: bool,
    /// `true` if discovered via a Type 9 x2APIC record.
    pub is_x2apic: bool,
    /// `true` if discovered via an ARM64 Type 11 GICC record.
    pub is_gicc: bool,
}

/// ARM64 GICv3/v4 Redistributor (GICR) discovery range from MADT Type 14.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GicRedistributorRange {
    /// Physical MMIO base address of the redistributor range.
    pub base_addr: PhysAddr,
    /// Total length of the discovery range in bytes.
    pub len: u32,
}

/// ARM64 GICv3/v4 Interrupt Translation Service (ITS) descriptor from MADT Type 15 (`0x0F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GicItsInfo {
    /// Hardware ITS identifier.
    pub its_id: u32,
    /// Physical MMIO base address of the ITS frame (`GITS_CTLR` at `+0x0000`).
    pub base_addr: PhysAddr,
}

/// IO-APIC descriptor from the MADT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoApicInfo {
    /// IO-APIC hardware identifier.
    pub id: u8,
    /// Physical MMIO base address.
    pub address: PhysAddr,
    /// Global System Interrupt base.
    pub gsi_base: u32,
}

/// Interrupt Source Override from the MADT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InterruptSourceOverride {
    /// Bus (0 = ISA).
    pub bus: u8,
    /// Legacy IRQ source.
    pub source_irq: u8,
    /// Mapped Global System Interrupt.
    pub gsi: u32,
    /// Polarity and trigger mode flags.
    pub flags: u16,
}

/// Parsed ACPI MADT (`"APIC"`) table.
#[derive(Debug, Clone)]
pub struct MadtInfo {
    /// Physical MMIO base address of the Local APIC (including any Type 5
    /// 64-bit override).
    pub local_apic_addr: PhysAddr,
    /// Whether legacy dual-8259 PICs are installed (`flags & 1 != 0`).
    pub has_legacy_pic: bool,
    /// Optional ARM64 GIC Distributor (GICD) physical MMIO base address (Type 12).
    pub gicd_addr: Option<PhysAddr>,
    /// ARM64 GIC architecture version from MADT GICD (`3` = GICv3, `4` = GICv4).
    pub gic_version: u8,
    cpus: [MadtCpu; MAX_CPUS],
    cpu_count: usize,
    io_apics: [IoApicInfo; MAX_IO_APICS],
    io_apic_count: usize,
    isos: [InterruptSourceOverride; MAX_ISO_ENTRIES],
    iso_count: usize,
    gicr_ranges: [GicRedistributorRange; MAX_GICR_RANGES],
    gicr_range_count: usize,
    gic_its: [GicItsInfo; MAX_GIC_ITS],
    gic_its_count: usize,
}

impl MadtInfo {
    /// All processor entries listed in the MADT.
    pub fn cpus(&self) -> &[MadtCpu] {
        &self.cpus[..self.cpu_count]
    }

    /// All IO-APIC controllers listed in the MADT.
    pub fn io_apics(&self) -> &[IoApicInfo] {
        &self.io_apics[..self.io_apic_count]
    }

    /// All Interrupt Source Overrides listed in the MADT.
    pub fn interrupt_overrides(&self) -> &[InterruptSourceOverride] {
        &self.isos[..self.iso_count]
    }

    /// All ARM64 GIC Redistributor discovery ranges listed in the MADT.
    pub fn gicr_ranges(&self) -> &[GicRedistributorRange] {
        &self.gicr_ranges[..self.gicr_range_count]
    }

    /// All ARM64 GICv3/v4 ITS controllers listed in MADT Type 15 (`0x0F`).
    pub fn gic_its(&self) -> &[GicItsInfo] {
        &self.gic_its[..self.gic_its_count]
    }
}

/// Parses an ACPI MADT (`"APIC"`) table slice.
pub fn parse_madt(bytes: &[u8]) -> Result<MadtInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"APIC" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 44 {
        return Err(AcpiError::InvalidLength);
    }
    let lapic32 = read_u32_le(table, 36).ok_or(AcpiError::Truncated)? as u64;
    let madt_flags = read_u32_le(table, 40).ok_or(AcpiError::Truncated)?;

    let mut info = MadtInfo {
        local_apic_addr: PhysAddr::new(lapic32),
        has_legacy_pic: (madt_flags & 1) != 0,
        gicd_addr: None,
        gic_version: 0,
        cpus: [MadtCpu::default(); MAX_CPUS],
        cpu_count: 0,
        io_apics: [IoApicInfo::default(); MAX_IO_APICS],
        io_apic_count: 0,
        isos: [InterruptSourceOverride::default(); MAX_ISO_ENTRIES],
        iso_count: 0,
        gicr_ranges: [GicRedistributorRange::default(); MAX_GICR_RANGES],
        gicr_range_count: 0,
        gic_its: [GicItsInfo::default(); MAX_GIC_ITS],
        gic_its_count: 0,
    };

    let mut off = 44usize;
    while off < table.len() {
        if off + 2 > table.len() {
            return Err(AcpiError::MalformedEntry);
        }
        let kind = table[off];
        let entry_len = table[off + 1] as usize;
        if entry_len < 2 || off + entry_len > table.len() {
            return Err(AcpiError::MalformedEntry);
        }
        let rec = &table[off..off + entry_len];

        match kind {
            // Processor Local APIC
            0 if rec.len() >= 8 => {
                let acpi_uid = rec[2] as u32;
                let apic_id = rec[3] as u32;
                let flags = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let usable = (flags & 0b11) != 0;
                if info.cpu_count >= MAX_CPUS {
                    return Err(AcpiError::CapacityExceeded);
                }
                info.cpus[info.cpu_count] = MadtCpu {
                    apic_id,
                    mpidr: 0,
                    gicr_base_addr: None,
                    acpi_uid,
                    usable,
                    is_x2apic: false,
                    is_gicc: false,
                };
                info.cpu_count += 1;
            }
            // IO-APIC
            1 if rec.len() >= 12 => {
                let id = rec[2];
                let addr = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)? as u64;
                let gsi_base = read_u32_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                if info.io_apic_count < MAX_IO_APICS {
                    info.io_apics[info.io_apic_count] = IoApicInfo {
                        id,
                        address: PhysAddr::new(addr),
                        gsi_base,
                    };
                    info.io_apic_count += 1;
                }
            }
            // Interrupt Source Override
            2 if rec.len() >= 10 => {
                let bus = rec[2];
                let source_irq = rec[3];
                let gsi = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let flags = read_u16_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                if info.iso_count < MAX_ISO_ENTRIES {
                    info.isos[info.iso_count] = InterruptSourceOverride {
                        bus,
                        source_irq,
                        gsi,
                        flags,
                    };
                    info.iso_count += 1;
                }
            }
            // Local APIC 64-bit address override
            5 if rec.len() >= 12 => {
                let addr64 = read_u64_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                info.local_apic_addr =
                    PhysAddr::try_new(addr64).ok_or(AcpiError::MalformedEntry)?;
            }
            // Processor Local x2APIC
            9 if rec.len() >= 16 => {
                let x2apic_id = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let flags = read_u32_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                let acpi_uid = read_u32_le(rec, 12).ok_or(AcpiError::MalformedEntry)?;
                let usable = (flags & 0b11) != 0;
                if info.cpu_count >= MAX_CPUS {
                    return Err(AcpiError::CapacityExceeded);
                }
                info.cpus[info.cpu_count] = MadtCpu {
                    apic_id: x2apic_id,
                    mpidr: 0,
                    gicr_base_addr: None,
                    acpi_uid,
                    usable,
                    is_x2apic: true,
                    is_gicc: false,
                };
                info.cpu_count += 1;
            }
            // ARM64 GIC CPU Interface (GICC)
            11 if rec.len() >= 76 => {
                let acpi_uid = read_u32_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                let flags = read_u32_le(rec, 12).ok_or(AcpiError::MalformedEntry)?;
                // ACPI 6.5 Table 5.37: bit 0 = Enabled, bit 3 = Online Capable.
                let usable = (flags & 0b1001) != 0;
                let gicr_raw = read_u64_le(rec, 60).ok_or(AcpiError::MalformedEntry)?;
                let gicr_base_addr = if gicr_raw != 0 {
                    Some(PhysAddr::try_new(gicr_raw).ok_or(AcpiError::MalformedEntry)?)
                } else {
                    None
                };
                let mpidr_raw = read_u64_le(rec, 68).ok_or(AcpiError::MalformedEntry)?;
                let mpidr = mpidr_raw & 0x0000_00FF_00FF_FFFF;
                if info.cpu_count >= MAX_CPUS {
                    return Err(AcpiError::CapacityExceeded);
                }
                info.cpus[info.cpu_count] = MadtCpu {
                    apic_id: pack_mpidr_u32(mpidr),
                    mpidr,
                    gicr_base_addr,
                    acpi_uid,
                    usable,
                    is_x2apic: false,
                    is_gicc: true,
                };
                info.cpu_count += 1;
            }
            // ARM64 GIC Distributor (GICD)
            12 if rec.len() >= 24 => {
                let base_raw = read_u64_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                info.gicd_addr =
                    Some(PhysAddr::try_new(base_raw).ok_or(AcpiError::MalformedEntry)?);
                info.gic_version = rec[20];
            }
            // ARM64 GIC Redistributor (GICR) discovery range
            14 if rec.len() >= 16 => {
                let base_raw = read_u64_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let len = read_u32_le(rec, 12).ok_or(AcpiError::MalformedEntry)?;
                if len > 0 && info.gicr_range_count < MAX_GICR_RANGES {
                    info.gicr_ranges[info.gicr_range_count] = GicRedistributorRange {
                        base_addr: PhysAddr::try_new(base_raw).ok_or(AcpiError::MalformedEntry)?,
                        len,
                    };
                    info.gicr_range_count += 1;
                }
            }
            // ARM64 GIC Interrupt Translation Service (ITS, ACPI 6.5 Table 5.42)
            15 if rec.len() >= 20 => {
                let its_id = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let base_raw = read_u64_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                if base_raw != 0 && info.gic_its_count < MAX_GIC_ITS {
                    info.gic_its[info.gic_its_count] = GicItsInfo {
                        its_id,
                        base_addr: PhysAddr::try_new(base_raw).ok_or(AcpiError::MalformedEntry)?,
                    };
                    info.gic_its_count += 1;
                }
            }
            _ => {}
        }
        off += entry_len;
    }

    Ok(info)
}

/// CPU-to-NUMA proximity domain mapping from the SRAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuAffinity {
    /// Hardware APIC or x2APIC identifier.
    pub apic_id: u32,
    /// NUMA proximity domain.
    pub numa_node: u16,
}

/// Memory-to-NUMA proximity domain mapping from the SRAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NumaMemoryRange {
    /// Inclusive physical base address.
    pub base: PhysAddr,
    /// Length in bytes.
    pub len: u64,
    /// NUMA proximity domain.
    pub numa_node: u16,
    /// Whether the range is hot-pluggable.
    pub hot_pluggable: bool,
    /// Whether the range is non-volatile memory.
    pub non_volatile: bool,
}

/// ARM64 GICC CPU-to-NUMA proximity domain mapping from SRAT Type 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GiccAffinity {
    /// ACPI processor UID matching [`MadtCpu::acpi_uid`].
    pub acpi_uid: u32,
    /// NUMA proximity domain.
    pub numa_node: u16,
}

/// Parsed ACPI SRAT (`"SRAT"`) table.
#[derive(Debug, Clone)]
pub struct SratInfo {
    cpu_affinities: [CpuAffinity; MAX_CPUS],
    cpu_count: usize,
    gicc_affinities: [GiccAffinity; MAX_CPUS],
    gicc_count: usize,
    mem_ranges: [NumaMemoryRange; MAX_SRAT_MEM_RANGES],
    mem_count: usize,
}

impl SratInfo {
    /// CPU proximity domain mappings (x86_64 APIC / x2APIC).
    pub fn cpu_affinities(&self) -> &[CpuAffinity] {
        &self.cpu_affinities[..self.cpu_count]
    }

    /// ARM64 GICC proximity domain mappings (by ACPI processor UID).
    pub fn gicc_affinities(&self) -> &[GiccAffinity] {
        &self.gicc_affinities[..self.gicc_count]
    }

    /// Physical memory proximity domain mappings.
    pub fn memory_ranges(&self) -> &[NumaMemoryRange] {
        &self.mem_ranges[..self.mem_count]
    }

    /// Looks up the NUMA node for a given hardware APIC ID (defaulting to `0`).
    pub fn numa_for_apic(&self, apic_id: u32) -> u16 {
        self.cpu_affinities()
            .iter()
            .find(|a| a.apic_id == apic_id)
            .map_or(0, |a| a.numa_node)
    }

    /// Looks up the NUMA node for an ARM64 GICC ACPI processor UID (defaulting to `0`).
    pub fn numa_for_acpi_uid(&self, acpi_uid: u32) -> u16 {
        self.gicc_affinities()
            .iter()
            .find(|a| a.acpi_uid == acpi_uid)
            .map_or(0, |a| a.numa_node)
    }
}

/// Parses an ACPI SRAT (`"SRAT"`) table slice.
pub fn parse_srat(bytes: &[u8]) -> Result<SratInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"SRAT" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 48 {
        return Err(AcpiError::InvalidLength);
    }

    let mut info = SratInfo {
        cpu_affinities: [CpuAffinity::default(); MAX_CPUS],
        cpu_count: 0,
        gicc_affinities: [GiccAffinity::default(); MAX_CPUS],
        gicc_count: 0,
        mem_ranges: [NumaMemoryRange::default(); MAX_SRAT_MEM_RANGES],
        mem_count: 0,
    };

    let mut off = 48usize;
    while off < table.len() {
        if off + 2 > table.len() {
            return Err(AcpiError::MalformedEntry);
        }
        let kind = table[off];
        let entry_len = table[off + 1] as usize;
        if entry_len < 2 || off + entry_len > table.len() {
            return Err(AcpiError::MalformedEntry);
        }
        let rec = &table[off..off + entry_len];

        match kind {
            // Processor Local APIC / SAPIC Affinity
            0 if rec.len() >= 16 => {
                let flags = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                if (flags & 1) != 0 && info.cpu_count < MAX_CPUS {
                    let domain = (rec[2] as u32)
                        | ((rec[9] as u32) << 8)
                        | ((rec[10] as u32) << 16)
                        | ((rec[11] as u32) << 24);
                    let apic_id = rec[3] as u32;
                    info.cpu_affinities[info.cpu_count] = CpuAffinity {
                        apic_id,
                        numa_node: domain as u16,
                    };
                    info.cpu_count += 1;
                }
            }
            // Memory Affinity
            1 if rec.len() >= 40 => {
                let flags = read_u32_le(rec, 28).ok_or(AcpiError::MalformedEntry)?;
                if (flags & 1) != 0 && info.mem_count < MAX_SRAT_MEM_RANGES {
                    let domain = read_u32_le(rec, 2).ok_or(AcpiError::MalformedEntry)?;
                    let base_lo = read_u32_le(rec, 8).ok_or(AcpiError::MalformedEntry)? as u64;
                    let base_hi = read_u32_le(rec, 12).ok_or(AcpiError::MalformedEntry)? as u64;
                    let len_lo = read_u32_le(rec, 16).ok_or(AcpiError::MalformedEntry)? as u64;
                    let len_hi = read_u32_le(rec, 20).ok_or(AcpiError::MalformedEntry)? as u64;
                    let base = PhysAddr::try_new(base_lo | (base_hi << 32))
                        .ok_or(AcpiError::MalformedEntry)?;
                    let len = len_lo | (len_hi << 32);
                    info.mem_ranges[info.mem_count] = NumaMemoryRange {
                        base,
                        len,
                        numa_node: domain as u16,
                        hot_pluggable: (flags & 2) != 0,
                        non_volatile: (flags & 4) != 0,
                    };
                    info.mem_count += 1;
                }
            }
            // Processor Local x2APIC Affinity
            2 if rec.len() >= 24 => {
                let flags = read_u32_le(rec, 12).ok_or(AcpiError::MalformedEntry)?;
                if (flags & 1) != 0 && info.cpu_count < MAX_CPUS {
                    let domain = read_u32_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                    let x2apic_id = read_u32_le(rec, 8).ok_or(AcpiError::MalformedEntry)?;
                    info.cpu_affinities[info.cpu_count] = CpuAffinity {
                        apic_id: x2apic_id,
                        numa_node: domain as u16,
                    };
                    info.cpu_count += 1;
                }
            }
            // ARM64 GICC Affinity (ACPI 6.5 Table 5.56)
            3 if rec.len() >= 18 => {
                let flags = read_u32_le(rec, 10).ok_or(AcpiError::MalformedEntry)?;
                if (flags & 1) != 0 && info.gicc_count < MAX_CPUS {
                    let domain = read_u32_le(rec, 2).ok_or(AcpiError::MalformedEntry)?;
                    let acpi_uid = read_u32_le(rec, 6).ok_or(AcpiError::MalformedEntry)?;
                    info.gicc_affinities[info.gicc_count] = GiccAffinity {
                        acpi_uid,
                        numa_node: domain as u16,
                    };
                    info.gicc_count += 1;
                }
            }
            _ => {}
        }
        off += entry_len;
    }

    Ok(info)
}

/// PCIe Enhanced Configuration Access Mechanism (ECAM) region from MCFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PciEcamRegion {
    /// Physical MMIO base address of the ECAM window.
    pub base_addr: PhysAddr,
    /// PCI segment group number.
    pub segment_group: u16,
    /// Inclusive first PCI bus covered.
    pub start_bus: u8,
    /// Inclusive last PCI bus covered.
    pub end_bus: u8,
}

impl PciEcamRegion {
    /// Total MMIO byte size of this ECAM region (`(end_bus - start_bus + 1) * 1 MiB`).
    #[inline]
    pub const fn byte_len(self) -> u64 {
        let buses = (self.end_bus as u64).saturating_sub(self.start_bus as u64) + 1;
        buses * 1024 * 1024
    }
}

/// Parsed ACPI MCFG (`"MCFG"`) table.
#[derive(Debug, Clone)]
pub struct McfgInfo {
    regions: [PciEcamRegion; MAX_MCFG_REGIONS],
    count: usize,
}

impl McfgInfo {
    /// Discovered PCIe ECAM regions.
    pub fn regions(&self) -> &[PciEcamRegion] {
        &self.regions[..self.count]
    }
}

/// Parses an ACPI MCFG (`"MCFG"`) table slice.
pub fn parse_mcfg(bytes: &[u8]) -> Result<McfgInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"MCFG" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 44 {
        return Err(AcpiError::InvalidLength);
    }
    let payload = &table[44..];
    if payload.len() % 16 != 0 {
        return Err(AcpiError::MalformedEntry);
    }

    let mut info = McfgInfo {
        regions: [PciEcamRegion::default(); MAX_MCFG_REGIONS],
        count: 0,
    };

    for chunk in payload.as_chunks::<16>().0 {
        if info.count >= MAX_MCFG_REGIONS {
            return Err(AcpiError::CapacityExceeded);
        }
        let base_raw = read_u64_le(chunk, 0).ok_or(AcpiError::MalformedEntry)?;
        let segment_group = read_u16_le(chunk, 8).ok_or(AcpiError::MalformedEntry)?;
        let start_bus = chunk[10];
        let end_bus = chunk[11];
        if end_bus < start_bus {
            return Err(AcpiError::MalformedEntry);
        }
        info.regions[info.count] = PciEcamRegion {
            base_addr: PhysAddr::try_new(base_raw).ok_or(AcpiError::MalformedEntry)?,
            segment_group,
            start_bus,
            end_bus,
        };
        info.count += 1;
    }

    Ok(info)
}

/// Parsed ACPI SPCR (`"SPCR"`) serial console descriptor (e.g., ARM64 PL011
/// or 16550 MMIO UART).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpcrInfo {
    /// SPCR interface type (`0x03` = ARM PL011, `0x0D`/`0x0E` = ARM SBSA
    /// Generic UART, `0x00`/`0x01`/`0x12` = 16550-compatible UART).
    pub interface_type: u8,
    /// Generic Address Structure address space ID (`0` = System Memory MMIO,
    /// `1` = System I/O).
    pub address_space_id: u8,
    /// Generic Address Structure register bit width (table byte 41).
    pub reg_bit_width: u8,
    /// Generic Address Structure access size (table byte 43: `0`/`1` = 8-bit,
    /// `2` = 16-bit, `3` = 32-bit, `4` = 64-bit).
    pub reg_access_size: u8,
    /// Physical MMIO base address when `address_space_id == 0` and non-zero.
    pub mmio_base: Option<PhysAddr>,
}

impl SpcrInfo {
    /// Returns `true` if `interface_type` designates an ARM PL011 / SBSA
    /// Generic UART (`0x03`, `0x0D`, `0x0E`, or `0x10`).
    #[inline]
    pub const fn is_pl011(self) -> bool {
        matches!(self.interface_type, 0x03 | 0x0D | 0x0E | 0x10)
    }

    /// Returns the MMIO register access stride in bytes (`1`, `2`, or `4`)
    /// matching Linux `drivers/acpi/spcr.c` (`ACPI_ACCESS_BIT_WIDTH`).
    #[inline]
    pub const fn mmio_reg_stride(self) -> usize {
        match self.reg_access_size {
            2 => 2,
            3 => 4,
            _ => 1,
        }
    }
}

/// Parses an ACPI SPCR (`"SPCR"`) table slice.
pub fn parse_spcr(bytes: &[u8]) -> Result<SpcrInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"SPCR" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 52 {
        return Err(AcpiError::InvalidLength);
    }
    let interface_type = table[36];
    let address_space_id = table[40];
    let reg_bit_width = table[41];
    let reg_access_size = table[43];
    let raw_addr = read_u64_le(table, 44).ok_or(AcpiError::Truncated)?;
    let mmio_base = if address_space_id == 0 && raw_addr != 0 {
        Some(PhysAddr::try_new(raw_addr).ok_or(AcpiError::MalformedEntry)?)
    } else {
        None
    };
    Ok(SpcrInfo {
        interface_type,
        address_space_id,
        reg_bit_width,
        reg_access_size,
        mmio_base,
    })
}

/// ACPI `PM1_STS` bit 8 (`PWRBTN_STS`): latched by firmware/hypervisor (QEMU
/// `system_powerdown`, AWS EC2 Nitro `stop-instances` / `terminate-instances`)
/// when the virtual ACPI power button is pressed. Write `1` to clear (W1C).
pub const ACPI_PM1_STS_PWRBTN: u16 = 1 << 8;

/// ACPI `PM1_EN` bit 8 (`PWRBTN_EN`): enables `PM1_STS.PWRBTN_STS` latching
/// on virtual/hardware power-button press (offset `PM1_EVT_LEN / 2` inside
/// `PM1a_EVT_BLK` / `PM1b_EVT_BLK`).
pub const ACPI_PM1_EN_PWRBTN: u16 = 1 << 8;

/// ACPI `PM1_CNT` bit 0 (`SCI_EN`): indicates the chipset/hypervisor is in
/// ACPI mode (entered by writing `FADT.ACPI_ENABLE` to `FADT.SMI_CMD`).
pub const ACPI_PM1_CNT_SCI_EN: u16 = 1 << 0;

/// ACPI `PM1_CNT` bit 13 (`SLP_EN`): writing `((slp_typ & 0x7) << 10) | SLP_EN`
/// transitions the system into sleep state S5 (soft power-off).
pub const ACPI_PM1_CNT_SLP_EN: u16 = 1 << 13;

/// Power-management I/O register blocks and S5 sleep types extracted from ACPI
/// FADT (`"FACP"`) and DSDT (`"DSDT"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FadtPowerInfo {
    /// I/O port address of `PM1a_EVT_BLK` (`PM1a_STS` is at offset `0`), or `0` if absent.
    pub pm1a_evt_blk: u16,
    /// Optional I/O port address of `PM1b_EVT_BLK`, or `0` if absent.
    pub pm1b_evt_blk: u16,
    /// Byte length of each `PM1_EVT_BLK` (minimum `4`; `PM1_EN` is at offset `pm1_evt_len / 2`).
    pub pm1_evt_len: u8,
    /// I/O port address of `PM1a_CNT_BLK`, or `0` if absent.
    pub pm1a_cnt_blk: u16,
    /// Optional I/O port address of `PM1b_CNT_BLK`, or `0` if absent.
    pub pm1b_cnt_blk: u16,
    /// System Management Interrupt command port (`FADT.SMI_CMD`), or `0` if absent.
    pub smi_cmd: u16,
    /// Byte written to `smi_cmd` to enable ACPI mode (`FADT.ACPI_ENABLE`), or `0` if unused.
    pub acpi_enable: u8,
    /// Physical address of the ACPI DSDT table (`X_DSDT` when non-zero, else 32-bit `DSDT`).
    pub dsdt_addr: Option<PhysAddr>,
    /// S5 `SLP_TYPa` (`0..=7`) parsed from DSDT `\_S5_` package (if discovered).
    pub slp_typa: Option<u8>,
    /// S5 `SLP_TYPb` (`0..=7`) parsed from DSDT `\_S5_` package (if discovered).
    pub slp_typb: Option<u8>,
    /// `true` if FADT `Flags` bit 4 (`PWR_BUTTON`) is `0`, indicating a fixed
    /// hardware power button in `PM1_STS.PWRBTN_STS`.
    pub fixed_power_button: bool,
    /// `true` if FADT `Flags` bit 20 (`HW_REDUCED_ACPI`) is set.
    pub hw_reduced: bool,
}

fn read_gas_io_port(table: &[u8], offset: usize) -> Option<u16> {
    if offset + 12 > table.len() {
        return None;
    }
    let addr_space = table[offset];
    let addr = read_u64_le(table, offset + 4)?;
    // Address Space ID 1 = System I/O; port must fit in 16-bit x86 I/O space.
    if addr_space == 1 && addr != 0 && addr <= u64::from(u16::MAX) {
        Some(addr as u16)
    } else {
        None
    }
}

/// Parses x86/ACPI power-management register addresses (`PM1a`/`PM1b` event
/// and control blocks, DSDT address, and fixed power-button flags) from an
/// ACPI FADT (`"FACP"`).
pub fn parse_fadt_power(bytes: &[u8]) -> Result<FadtPowerInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"FACP" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 116 {
        return Err(AcpiError::InvalidLength);
    }

    let dsdt32 = read_u32_le(table, 40).ok_or(AcpiError::Truncated)?;
    let smi_cmd_32 = read_u32_le(table, 48).ok_or(AcpiError::Truncated)?;
    let acpi_enable = *table.get(52).ok_or(AcpiError::Truncated)?;
    let pm1a_evt_32 = read_u32_le(table, 56).ok_or(AcpiError::Truncated)?;
    let pm1b_evt_32 = read_u32_le(table, 60).ok_or(AcpiError::Truncated)?;
    let pm1a_cnt_32 = read_u32_le(table, 64).ok_or(AcpiError::Truncated)?;
    let pm1b_cnt_32 = read_u32_le(table, 68).ok_or(AcpiError::Truncated)?;
    let pm1_evt_len = (*table.get(88).ok_or(AcpiError::Truncated)?).max(4);
    let flags = read_u32_le(table, 112).ok_or(AcpiError::Truncated)?;

    let x_dsdt = if table.len() >= 148 {
        read_u64_le(table, 140).unwrap_or(0)
    } else {
        0
    };
    let dsdt_raw = if x_dsdt != 0 {
        x_dsdt
    } else {
        u64::from(dsdt32)
    };
    let dsdt_addr = if dsdt_raw != 0 {
        PhysAddr::try_new(dsdt_raw)
    } else {
        None
    };

    let to_u16_port = |v: u32| -> u16 {
        if v <= u32::from(u16::MAX) {
            v as u16
        } else {
            0
        }
    };

    let pm1a_evt_blk = read_gas_io_port(table, 148).unwrap_or_else(|| to_u16_port(pm1a_evt_32));
    let pm1b_evt_blk = read_gas_io_port(table, 160).unwrap_or_else(|| to_u16_port(pm1b_evt_32));
    let pm1a_cnt_blk = read_gas_io_port(table, 172).unwrap_or_else(|| to_u16_port(pm1a_cnt_32));
    let pm1b_cnt_blk = read_gas_io_port(table, 184).unwrap_or_else(|| to_u16_port(pm1b_cnt_32));

    Ok(FadtPowerInfo {
        pm1a_evt_blk,
        pm1b_evt_blk,
        pm1_evt_len,
        pm1a_cnt_blk,
        pm1b_cnt_blk,
        smi_cmd: to_u16_port(smi_cmd_32),
        acpi_enable,
        dsdt_addr,
        slp_typa: None,
        slp_typb: None,
        fixed_power_button: (flags & (1 << 4)) == 0,
        hw_reduced: (flags & (1 << 20)) != 0,
    })
}

fn parse_aml_integer_u8(aml: &[u8], pos: &mut usize) -> Option<u8> {
    let op = *aml.get(*pos)?;
    *pos += 1;
    match op {
        0x00 => Some(0), // ZeroOp
        0x01 => Some(1), // OneOp
        0x0A => {
            // BytePrefix
            let v = *aml.get(*pos)?;
            *pos += 1;
            Some(v)
        }
        0x0B => {
            // WordPrefix
            let lo = *aml.get(*pos)?;
            let _hi = *aml.get(*pos + 1)?;
            *pos += 2;
            Some(lo)
        }
        0x0C => {
            // DWordPrefix
            let b0 = *aml.get(*pos)?;
            let _ = aml.get(*pos + 3)?;
            *pos += 4;
            Some(b0)
        }
        _ => None,
    }
}

/// Parses `(SLP_TYPa, SLP_TYPb)` from the ACPI DSDT `"_S5_"` AML package.
///
/// Works across QEMU Q35 (`SLP_TYPa = 0`), QEMU i440fx (`SLP_TYPa = 5`),
/// AWS EC2 Nitro, and standard PC firmware without a full AML interpreter.
pub fn parse_dsdt_s5_sleep_types(bytes: &[u8]) -> Option<(u8, u8)> {
    let (hdr, table) = parse_sdt_header(bytes).ok()?;
    if &hdr.signature != b"DSDT" || table.len() <= 36 {
        return None;
    }
    let aml = &table[36..];
    for idx in 0..aml.len().saturating_sub(6) {
        if &aml[idx..idx + 4] != b"_S5_" {
            continue;
        }
        // Require NameOp (0x08) immediately before "_S5_" or "\_S5_" (0x08 0x5C).
        let valid_prefix = (idx >= 1 && aml[idx - 1] == 0x08)
            || (idx >= 2 && aml[idx - 2] == 0x08 && aml[idx - 1] == 0x5C);
        if !valid_prefix {
            continue;
        }
        let mut pos = idx + 4;
        if *aml.get(pos)? != 0x12 {
            // PackageOp
            continue;
        }
        pos += 1;
        // AML PkgLength: high 2 bits give the count of following length bytes (0..=3).
        let lead = *aml.get(pos)?;
        let extra_len_bytes = ((lead >> 6) & 0x03) as usize;
        pos = pos.checked_add(1 + extra_len_bytes)?;
        let num_elements = *aml.get(pos)?;
        pos += 1;
        if num_elements == 0 {
            continue;
        }
        let typa = parse_aml_integer_u8(aml, &mut pos)?;
        let typb = if num_elements >= 2 {
            parse_aml_integer_u8(aml, &mut pos).unwrap_or(typa)
        } else {
            typa
        };
        if typa <= 7 && typb <= 7 {
            return Some((typa, typb));
        }
    }
    None
}

/// ARM64 boot architecture flags extracted from ACPI FADT (`"FACP"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FadtArmInfo {
    /// `true` if firmware implements PSCI 0.2+ (`ARM_BOOT_ARCH` bit 0).
    pub psci_compliant: bool,
    /// `true` if PSCI uses `HVC #0` instead of `SMC #0` (`ARM_BOOT_ARCH` bit 1).
    pub psci_use_hvc: bool,
}

/// Parses ARM64 `ARM_BOOT_ARCH` PSCI conduit flags from an ACPI FADT (`"FACP"`).
pub fn parse_fadt_arm(bytes: &[u8]) -> Result<FadtArmInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"FACP" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 131 {
        return Err(AcpiError::InvalidLength);
    }
    let arm_boot_arch = read_u16_le(table, 129).ok_or(AcpiError::Truncated)?;
    Ok(FadtArmInfo {
        psci_compliant: (arm_boot_arch & (1 << 0)) != 0,
        psci_use_hvc: (arm_boot_arch & (1 << 1)) != 0,
    })
}

/// Generic Address Structure (GAS) used in ACPI WDAT action entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WdatGas {
    /// Address space ID (`0` = System Memory MMIO, `1` = System I/O Port).
    pub address_space_id: u8,
    /// Register bit width.
    pub bit_width: u8,
    /// Register bit offset.
    pub bit_offset: u8,
    /// Access size (`1` = byte, `2` = word, `3` = dword, `4` = qword).
    pub access_size: u8,
    /// 64-bit physical MMIO address or I/O port address.
    pub address: u64,
}

/// Single instruction entry inside an ACPI Hardware Watchdog Action Table (`"WDAT"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WdatEntry {
    /// Watchdog action ID (`0x01` = Reset, `0x06` = SetCountdown, `0x09` = SetRunning, `0x0B` = SetStopped, etc.).
    pub action: u8,
    /// Instruction opcode (`0x00` = ReadValue, `0x01` = ReadCountdown, `0x02` = WriteValue, `0x03` = WriteCountdown, bit 7 = PreserveRegister).
    pub instruction: u8,
    /// Target hardware register GAS.
    pub register: WdatGas,
    /// Immediate operand value.
    pub value: u32,
    /// Bitmask applied during read/write operations.
    pub mask: u32,
}

/// Parsed ACPI Hardware Watchdog Action Table (`"WDAT"`).
#[derive(Debug, Clone)]
pub struct WdatInfo {
    /// Watchdog timer tick period in milliseconds.
    pub timer_period_ms: u32,
    /// Maximum countdown value in timer periods.
    pub max_count: u32,
    /// Minimum countdown value in timer periods.
    pub min_count: u32,
    /// WDAT capability flags (`bit 0` = enabled, `bit 7` = stopped in sleep).
    pub flags: u8,
    entries: [WdatEntry; MAX_WDAT_ENTRIES],
    entry_count: usize,
}

impl WdatInfo {
    /// All parsed WDAT instruction entries.
    #[inline]
    pub fn entries(&self) -> &[WdatEntry] {
        &self.entries[..self.entry_count]
    }
}

/// Parses an ACPI Hardware Watchdog Action Table (`"WDAT"`).
pub fn parse_wdat(bytes: &[u8]) -> Result<WdatInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"WDAT" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 72 {
        return Err(AcpiError::InvalidLength);
    }
    let timer_period_ms = read_u32_le(table, 52).ok_or(AcpiError::Truncated)?;
    let max_count = read_u32_le(table, 56).ok_or(AcpiError::Truncated)?;
    let min_count = read_u32_le(table, 60).ok_or(AcpiError::Truncated)?;
    let flags = table[64];
    let num_entries = read_u32_le(table, 68).ok_or(AcpiError::Truncated)? as usize;

    let mut entries = [WdatEntry::default(); MAX_WDAT_ENTRIES];
    let mut entry_count = 0usize;
    let mut off = 72usize;
    for _ in 0..num_entries {
        if off + 32 > table.len() {
            return Err(AcpiError::Truncated);
        }
        if entry_count < MAX_WDAT_ENTRIES {
            let e = &table[off..off + 32];
            entries[entry_count] = WdatEntry {
                action: e[0],
                instruction: e[1],
                register: WdatGas {
                    address_space_id: e[4],
                    bit_width: e[5],
                    bit_offset: e[6],
                    access_size: e[7],
                    address: read_u64_le(e, 8).ok_or(AcpiError::Truncated)?,
                },
                value: read_u32_le(e, 16).ok_or(AcpiError::Truncated)?,
                mask: read_u32_le(e, 20).ok_or(AcpiError::Truncated)?,
            };
            entry_count += 1;
        }
        off += 32;
    }

    Ok(WdatInfo {
        timer_period_ms,
        max_count,
        min_count,
        flags,
        entries,
        entry_count,
    })
}

/// ARM SBSA Generic Watchdog descriptor parsed from ACPI GTDT (`"GTDT"`, platform timer type `1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SbsaWatchdogInfo {
    /// Physical base address of the SBSA Watchdog Refresh Frame (`WRR` at `+0x000`).
    pub refresh_frame: PhysAddr,
    /// Physical base address of the SBSA Watchdog Control Frame (`WCS`/`WOR`/`WCV`).
    pub control_frame: PhysAddr,
    /// Watchdog interrupt GSIV.
    pub gsiv: u32,
    /// SBSA watchdog flags (`bit 0` = edge-triggered, `bit 1` = active-low, `bit 2` = secure).
    pub flags: u32,
}

/// Parsed ARM64 ACPI Generic Timer Description Table (`"GTDT"`).
#[derive(Debug, Clone)]
pub struct GtdtInfo {
    /// EL1 Virtual Timer GSIV (normally PPI 27).
    pub virtual_timer_gsiv: u32,
    watchdogs: [SbsaWatchdogInfo; MAX_SBSA_WATCHDOGS],
    watchdog_count: usize,
}

impl GtdtInfo {
    /// All ARM SBSA Generic Watchdogs discovered in the GTDT platform timer list.
    #[inline]
    pub fn sbsa_watchdogs(&self) -> &[SbsaWatchdogInfo] {
        &self.watchdogs[..self.watchdog_count]
    }
}

/// Parses an ARM64 ACPI Generic Timer Description Table (`"GTDT"`), extracting
/// EL1 virtual timer GSIV and ARM SBSA Generic Watchdog descriptors (Type 1).
pub fn parse_gtdt(bytes: &[u8]) -> Result<GtdtInfo, AcpiError> {
    let (hdr, table) = parse_sdt_header(bytes)?;
    if &hdr.signature != b"GTDT" {
        return Err(AcpiError::BadSignature);
    }
    if table.len() < 96 {
        return Err(AcpiError::InvalidLength);
    }
    let virtual_timer_gsiv = read_u32_le(table, 64).ok_or(AcpiError::Truncated)?;
    let timer_count = read_u32_le(table, 88).ok_or(AcpiError::Truncated)? as usize;
    let timer_offset = read_u32_le(table, 92).ok_or(AcpiError::Truncated)? as usize;

    let mut watchdogs = [SbsaWatchdogInfo::default(); MAX_SBSA_WATCHDOGS];
    let mut watchdog_count = 0usize;

    if timer_count > 0 && timer_offset >= 96 && timer_offset < table.len() {
        let mut off = timer_offset;
        for _ in 0..timer_count {
            if off + 3 > table.len() {
                return Err(AcpiError::MalformedEntry);
            }
            let ptype = table[off];
            let plen = read_u16_le(table, off + 1).ok_or(AcpiError::MalformedEntry)? as usize;
            if plen < 3 || off + plen > table.len() {
                return Err(AcpiError::MalformedEntry);
            }
            if ptype == 1 && plen >= 28 && watchdog_count < MAX_SBSA_WATCHDOGS {
                let rec = &table[off..off + plen];
                let refresh_raw = read_u64_le(rec, 4).ok_or(AcpiError::MalformedEntry)?;
                let control_raw = read_u64_le(rec, 12).ok_or(AcpiError::MalformedEntry)?;
                let gsiv = read_u32_le(rec, 20).ok_or(AcpiError::MalformedEntry)?;
                let flags = read_u32_le(rec, 24).ok_or(AcpiError::MalformedEntry)?;
                if let (Some(refresh_frame), Some(control_frame)) =
                    (PhysAddr::try_new(refresh_raw), PhysAddr::try_new(control_raw))
                {
                    watchdogs[watchdog_count] = SbsaWatchdogInfo {
                        refresh_frame,
                        control_frame,
                        gsiv,
                        flags,
                    };
                    watchdog_count += 1;
                }
            }
            off += plen;
        }
    }

    Ok(GtdtInfo {
        virtual_timer_gsiv,
        watchdogs,
        watchdog_count,
    })
}

/// Normalized descriptor for a single logical CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoreInfo {
    /// Contiguous logical index `0..num_cores` (`0` is always the BSP).
    pub logical_id: u32,
    /// Hardware Local APIC / x2APIC ID (x86_64) or packed 32-bit MPIDR affinity
    /// (`pack_mpidr_u32(mpidr)` on aarch64).
    pub apic_id: u32,
    /// Full 64-bit ARM64 `MPIDR` affinity value (`0` on x86_64).
    pub mpidr: u64,
    /// Optional per-CPU ARM64 GICR physical base address from MADT GICC.
    pub gicr_base_addr: Option<PhysAddr>,
    /// NUMA proximity domain (`0` when SRAT is absent).
    pub numa_node: u16,
    /// `true` for the Bootstrap Processor.
    pub is_bsp: bool,
}

/// Normalized SMP and NUMA CPU topology constructed from MADT and optional SRAT.
#[derive(Debug, Clone)]
pub struct CpuTopology {
    cores: [CoreInfo; MAX_CPUS],
    count: usize,
    local_apic_addr: PhysAddr,
    gicd_addr: Option<PhysAddr>,
    gic_version: u8,
    gicr_ranges: [GicRedistributorRange; MAX_GICR_RANGES],
    gicr_range_count: usize,
    gic_its: [GicItsInfo; MAX_GIC_ITS],
    gic_its_count: usize,
}

impl CpuTopology {
    /// Builds a normalized [`CpuTopology`] from parsed MADT and optional SRAT
    /// tables, placing `bsp_apic_id` at logical core `0`.
    pub fn from_acpi(madt: &MadtInfo, srat: Option<&SratInfo>, bsp_apic_id: u32) -> Self {
        let mut cores = [CoreInfo::default(); MAX_CPUS];
        let mut count = 0usize;

        for cpu in madt.cpus() {
            if !cpu.usable {
                continue;
            }
            // Deduplicate APIC / MPIDR IDs (some firmware lists both LAPIC and x2APIC).
            if cores[..count].iter().any(|c| c.apic_id == cpu.apic_id) {
                continue;
            }
            let numa_node = srat.map_or(0, |s| {
                if cpu.is_gicc {
                    s.numa_for_acpi_uid(cpu.acpi_uid)
                } else {
                    s.numa_for_apic(cpu.apic_id)
                }
            });
            cores[count] = CoreInfo {
                logical_id: 0,
                apic_id: cpu.apic_id,
                mpidr: cpu.mpidr,
                gicr_base_addr: cpu.gicr_base_addr,
                numa_node,
                is_bsp: cpu.apic_id == bsp_apic_id,
            };
            count += 1;
        }

        // Order BSP first, then ascending NUMA node, then ascending APIC / MPIDR ID.
        cores[..count].sort_unstable_by(|a, b| {
            b.is_bsp
                .cmp(&a.is_bsp)
                .then_with(|| a.numa_node.cmp(&b.numa_node))
                .then_with(|| a.apic_id.cmp(&b.apic_id))
        });
        for (idx, c) in cores[..count].iter_mut().enumerate() {
            c.logical_id = idx as u32;
        }

        Self {
            cores,
            count,
            local_apic_addr: madt.local_apic_addr,
            gicd_addr: madt.gicd_addr,
            gic_version: madt.gic_version,
            gicr_ranges: madt.gicr_ranges,
            gicr_range_count: madt.gicr_range_count,
            gic_its: madt.gic_its,
            gic_its_count: madt.gic_its_count,
        }
    }

    /// All usable logical cores (index 0 is the BSP).
    #[inline]
    pub fn cores(&self) -> &[CoreInfo] {
        &self.cores[..self.count]
    }

    /// Total number of usable CPU cores.
    #[inline]
    pub const fn num_cores(&self) -> usize {
        self.count
    }

    /// Physical MMIO base address of the Local APIC (x86_64).
    #[inline]
    pub const fn local_apic_addr(&self) -> PhysAddr {
        self.local_apic_addr
    }

    /// Optional physical MMIO base address of the ARM64 GIC Distributor (GICD).
    #[inline]
    pub const fn gicd_addr(&self) -> Option<PhysAddr> {
        self.gicd_addr
    }

    /// ARM64 GIC version from MADT GICD (`3` = GICv3, `4` = GICv4).
    #[inline]
    pub const fn gic_version(&self) -> u8 {
        self.gic_version
    }

    /// All ARM64 GIC Redistributor discovery ranges from MADT Type 14.
    #[inline]
    pub fn gicr_ranges(&self) -> &[GicRedistributorRange] {
        &self.gicr_ranges[..self.gicr_range_count]
    }

    /// All ARM64 GICv3/v4 ITS controllers from MADT Type 15 (`0x0F`).
    #[inline]
    pub fn gic_its(&self) -> &[GicItsInfo] {
        &self.gic_its[..self.gic_its_count]
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn finalize_sdt(sig: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let total = 36 + body.len();
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(sig);
        buf.extend_from_slice(&(total as u32).to_le_bytes());
        buf.push(2); // revision
        buf.push(0); // checksum placeholder
        buf.extend_from_slice(b"GLOMIO");
        buf.extend_from_slice(b"TESTTBL ");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(b"HAL ");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(body);
        let sum = buf.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        buf[9] = 0u8.wrapping_sub(sum);
        buf
    }

    #[test]
    fn parse_rsdp_v2_and_reject_corrupt_checksum() {
        let mut rsdp = [0u8; 36];
        rsdp[0..8].copy_from_slice(b"RSD PTR ");
        rsdp[9..15].copy_from_slice(b"BOCHS ");
        rsdp[15] = 2;
        rsdp[16..20].copy_from_slice(&0x000E_0000u32.to_le_bytes());
        rsdp[20..24].copy_from_slice(&36u32.to_le_bytes());
        rsdp[24..32].copy_from_slice(&0x0000_0000_0FF0_1000u64.to_le_bytes());
        let sum1 = rsdp[0..20].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        rsdp[8] = 0u8.wrapping_sub(sum1);
        let sum2 = rsdp.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        rsdp[32] = 0u8.wrapping_sub(sum2);

        let parsed = parse_rsdp(&rsdp).unwrap();
        assert_eq!(parsed.revision, 2);
        assert_eq!(parsed.xsdt_addr, Some(PhysAddr::new(0x0FF0_1000)));

        rsdp[25] ^= 0xFF;
        assert_eq!(parse_rsdp(&rsdp), Err(AcpiError::BadChecksum));
    }

    #[test]
    fn parse_madt_srat_mcfg_and_build_topology() {
        // MADT body: LAPIC 0xFEE0_0000 + flags=1 + 2 LAPIC CPUs + 1 disabled + 1 x2APIC + 1 IOAPIC
        let mut madt_body = Vec::new();
        madt_body.extend_from_slice(&0xFEE0_0000u32.to_le_bytes());
        madt_body.extend_from_slice(&1u32.to_le_bytes());
        // CPU APIC 2 (enabled)
        madt_body.extend_from_slice(&[0, 8, 2, 2, 1, 0, 0, 0]);
        // CPU APIC 0 (enabled, BSP)
        madt_body.extend_from_slice(&[0, 8, 0, 0, 1, 0, 0, 0]);
        // CPU APIC 3 (disabled)
        madt_body.extend_from_slice(&[0, 8, 3, 3, 0, 0, 0, 0]);
        // x2APIC ID 300 (online capable)
        let mut x2 = [0u8; 16];
        x2[0] = 9;
        x2[1] = 16;
        x2[4..8].copy_from_slice(&300u32.to_le_bytes());
        x2[8..12].copy_from_slice(&2u32.to_le_bytes());
        x2[12..16].copy_from_slice(&300u32.to_le_bytes());
        madt_body.extend_from_slice(&x2);
        // IO-APIC at 0xFEC0_0000
        let mut ioa = [0u8; 12];
        ioa[0] = 1;
        ioa[1] = 12;
        ioa[2] = 0;
        ioa[4..8].copy_from_slice(&0xFEC0_0000u32.to_le_bytes());
        madt_body.extend_from_slice(&ioa);

        let madt_raw = finalize_sdt(b"APIC", &madt_body);
        let madt = parse_madt(&madt_raw).unwrap();
        assert_eq!(madt.local_apic_addr, PhysAddr::new(0xFEE0_0000));
        assert!(madt.has_legacy_pic);
        assert_eq!(madt.cpus().len(), 4);
        assert_eq!(madt.io_apics().len(), 1);

        // SRAT body: 12 reserved bytes + LAPIC affinity for APIC 2 -> node 1 + x2APIC 300 -> node 1 + mem range
        let mut srat_body = Vec::new();
        srat_body.extend_from_slice(&[0u8; 12]);
        let mut a0 = [0u8; 16];
        a0[0] = 0;
        a0[1] = 16;
        a0[2] = 1; // domain 1
        a0[3] = 2; // apic 2
        a0[4..8].copy_from_slice(&1u32.to_le_bytes());
        srat_body.extend_from_slice(&a0);

        let mut a2 = [0u8; 24];
        a2[0] = 2;
        a2[1] = 24;
        a2[4..8].copy_from_slice(&1u32.to_le_bytes()); // domain 1
        a2[8..12].copy_from_slice(&300u32.to_le_bytes()); // x2apic 300
        a2[12..16].copy_from_slice(&1u32.to_le_bytes());
        srat_body.extend_from_slice(&a2);

        let mut mem = [0u8; 40];
        mem[0] = 1;
        mem[1] = 40;
        mem[2..6].copy_from_slice(&1u32.to_le_bytes());
        mem[8..12].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        mem[16..20].copy_from_slice(&0x2000_0000u32.to_le_bytes());
        mem[28..32].copy_from_slice(&1u32.to_le_bytes());
        srat_body.extend_from_slice(&mem);

        let srat_raw = finalize_sdt(b"SRAT", &srat_body);
        let srat = parse_srat(&srat_raw).unwrap();
        assert_eq!(srat.memory_ranges().len(), 1);
        assert_eq!(srat.memory_ranges()[0].base, PhysAddr::new(0x1000_0000));

        let topo = CpuTopology::from_acpi(&madt, Some(&srat), 0);
        assert_eq!(topo.num_cores(), 3);
        assert_eq!(topo.cores()[0].apic_id, 0);
        assert!(topo.cores()[0].is_bsp);
        assert_eq!(topo.cores()[0].numa_node, 0);
        assert_eq!(topo.cores()[1].apic_id, 2);
        assert_eq!(topo.cores()[1].numa_node, 1);
        assert_eq!(topo.cores()[2].apic_id, 300);
        assert_eq!(topo.cores()[2].numa_node, 1);

        // MCFG table
        let mut mcfg_body = Vec::new();
        mcfg_body.extend_from_slice(&[0u8; 8]); // reserved
        let mut ecam = [0u8; 16];
        ecam[0..8].copy_from_slice(&0xB000_0000u64.to_le_bytes());
        ecam[8..10].copy_from_slice(&0u16.to_le_bytes());
        ecam[10] = 0;
        ecam[11] = 255;
        mcfg_body.extend_from_slice(&ecam);
        let mcfg_raw = finalize_sdt(b"MCFG", &mcfg_body);
        let mcfg = parse_mcfg(&mcfg_raw).unwrap();
        assert_eq!(mcfg.regions().len(), 1);
        assert_eq!(mcfg.regions()[0].base_addr, PhysAddr::new(0xB000_0000));
        assert_eq!(mcfg.regions()[0].byte_len(), 256 * 1024 * 1024);
    }

    #[test]
    fn madt_rejects_zero_length_entry_without_looping() {
        let mut body = Vec::new();
        body.extend_from_slice(&0xFEE0_0000u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&[0, 0, 0, 0]);
        let raw = finalize_sdt(b"APIC", &body);
        assert_eq!(parse_madt(&raw).unwrap_err(), AcpiError::MalformedEntry);
    }

    #[test]
    fn pack_and_unpack_mpidr_round_trip() {
        let mpidr = (0xABu64 << 32) | (0x12u64 << 16) | (0x34u64 << 8) | 0x05;
        let packed = pack_mpidr_u32(mpidr);
        assert_eq!(packed, 0xAB12_3405);
        assert_eq!(unpack_mpidr_u32(packed), mpidr);
    }

    #[test]
    fn parse_arm64_madt_srat_spcr_and_fadt() {
        // MADT body with GICD (Type 12), GICR range (Type 14), and 3 GICC CPUs (Type 11, one disabled).
        let mut madt_body = Vec::new();
        madt_body.extend_from_slice(&0u32.to_le_bytes());
        madt_body.extend_from_slice(&0u32.to_le_bytes());

        // GICD at 0x0800_0000 (GICv3)
        let mut gicd = [0u8; 24];
        gicd[0] = 12;
        gicd[1] = 24;
        gicd[8..16].copy_from_slice(&0x0800_0000u64.to_le_bytes());
        gicd[20] = 3;
        madt_body.extend_from_slice(&gicd);

        // GICR range at 0x080A_0000, len 0xF6_0000
        let mut gicr = [0u8; 16];
        gicr[0] = 14;
        gicr[1] = 16;
        gicr[4..12].copy_from_slice(&0x080A_0000u64.to_le_bytes());
        gicr[12..16].copy_from_slice(&0x00F6_0000u32.to_le_bytes());
        madt_body.extend_from_slice(&gicr);

        // GICC CPU 0 (BSP, MPIDR 0x0, Enabled)
        let mut c0 = [0u8; 80];
        c0[0] = 11;
        c0[1] = 80;
        c0[8..12].copy_from_slice(&0u32.to_le_bytes());
        c0[12..16].copy_from_slice(&1u32.to_le_bytes());
        c0[68..76].copy_from_slice(&0x0000_0000u64.to_le_bytes());
        madt_body.extend_from_slice(&c0);

        // GICC CPU 1 (AP, MPIDR 0x101, Online-Capable bit 3)
        let mut c1 = [0u8; 80];
        c1[0] = 11;
        c1[1] = 80;
        c1[8..12].copy_from_slice(&1u32.to_le_bytes());
        c1[12..16].copy_from_slice(&(1u32 << 3).to_le_bytes());
        c1[60..68].copy_from_slice(&0x080C_0000u64.to_le_bytes());
        c1[68..76].copy_from_slice(&0x0000_0101u64.to_le_bytes());
        madt_body.extend_from_slice(&c1);

        // GICC CPU 2 (disabled)
        let mut c2 = [0u8; 80];
        c2[0] = 11;
        c2[1] = 80;
        c2[8..12].copy_from_slice(&2u32.to_le_bytes());
        c2[12..16].copy_from_slice(&0u32.to_le_bytes());
        c2[68..76].copy_from_slice(&0x0000_0102u64.to_le_bytes());
        madt_body.extend_from_slice(&c2);

        let madt_raw = finalize_sdt(b"APIC", &madt_body);
        let madt = parse_madt(&madt_raw).unwrap();
        assert_eq!(madt.gicd_addr, Some(PhysAddr::new(0x0800_0000)));
        assert_eq!(madt.gic_version, 3);
        assert_eq!(madt.gicr_ranges().len(), 1);
        assert_eq!(madt.gicr_ranges()[0].base_addr, PhysAddr::new(0x080A_0000));
        assert_eq!(madt.gicr_ranges()[0].len, 0x00F6_0000);
        assert_eq!(madt.cpus().len(), 3);

        // SRAT Type 3 GICC affinity mapping ACPI UID 1 -> NUMA node 1
        let mut srat_body = Vec::new();
        srat_body.extend_from_slice(&[0u8; 12]);
        let mut ga = [0u8; 18];
        ga[0] = 3;
        ga[1] = 18;
        ga[2..6].copy_from_slice(&1u32.to_le_bytes());
        ga[6..10].copy_from_slice(&1u32.to_le_bytes());
        ga[10..14].copy_from_slice(&1u32.to_le_bytes());
        srat_body.extend_from_slice(&ga);
        let srat_raw = finalize_sdt(b"SRAT", &srat_body);
        let srat = parse_srat(&srat_raw).unwrap();

        let topo = CpuTopology::from_acpi(&madt, Some(&srat), 0);
        assert_eq!(topo.num_cores(), 2);
        assert_eq!(topo.gicd_addr(), Some(PhysAddr::new(0x0800_0000)));
        assert_eq!(topo.gic_version(), 3);
        assert_eq!(topo.gicr_ranges().len(), 1);
        assert_eq!(topo.cores()[0].mpidr, 0);
        assert!(topo.cores()[0].is_bsp);
        assert_eq!(topo.cores()[0].numa_node, 0);
        assert_eq!(topo.cores()[1].mpidr, 0x101);
        assert_eq!(topo.cores()[1].apic_id, 0x101);
        assert_eq!(
            topo.cores()[1].gicr_base_addr,
            Some(PhysAddr::new(0x080C_0000))
        );
        assert_eq!(topo.cores()[1].numa_node, 1);

        // SPCR table pointing to PL011 at 0x0900_0000
        let mut spcr_body = [0u8; 44];
        spcr_body[0] = 3; // PL011
        spcr_body[4] = 0; // System Memory MMIO
        spcr_body[5] = 32; // Register bit width
        spcr_body[7] = 3; // 32-bit access size
        spcr_body[8..16].copy_from_slice(&0x0900_0000u64.to_le_bytes());
        let spcr_raw = finalize_sdt(b"SPCR", &spcr_body);
        let spcr = parse_spcr(&spcr_raw).unwrap();
        assert_eq!(spcr.interface_type, 3);
        assert!(spcr.is_pl011());
        assert_eq!(spcr.mmio_reg_stride(), 4);
        assert_eq!(spcr.mmio_base, Some(PhysAddr::new(0x0900_0000)));

        // SPCR table pointing to AWS Graviton 16550 MMIO UART at 0x090a_0000
        let mut graviton_spcr = [0u8; 44];
        graviton_spcr[0] = 0x12; // 16550-compatible with GAS
        graviton_spcr[4] = 0; // System Memory MMIO
        graviton_spcr[5] = 8; // Register bit width
        graviton_spcr[7] = 1; // 8-bit byte access size
        graviton_spcr[8..16].copy_from_slice(&0x090A_0000u64.to_le_bytes());
        let graviton_raw = finalize_sdt(b"SPCR", &graviton_spcr);
        let g_spcr = parse_spcr(&graviton_raw).unwrap();
        assert_eq!(g_spcr.interface_type, 0x12);
        assert!(!g_spcr.is_pl011());
        assert_eq!(g_spcr.mmio_reg_stride(), 1);
        assert_eq!(g_spcr.mmio_base, Some(PhysAddr::new(0x090A_0000)));

        // FADT with ARM_BOOT_ARCH = PSCI_COMPLIANT | PSCI_USE_HVC (0b11)
        let mut fadt_body = [0u8; 100];
        // Offset 129 in full table = offset 129 - 36 = 93 in body
        fadt_body[93..95].copy_from_slice(&0b11u16.to_le_bytes());
        let fadt_raw = finalize_sdt(b"FACP", &fadt_body);
        let fadt_arm = parse_fadt_arm(&fadt_raw).unwrap();
        assert!(fadt_arm.psci_compliant);
        assert!(fadt_arm.psci_use_hvc);
    }

    #[test]
    fn parses_fadt_power_and_dsdt_s5_sleep_types() {
        // Build a Rev-2 FADT with PM1a_EVT_BLK = 0x0600, PM1a_CNT_BLK = 0x0604,
        // DSDT = 0x7FFE_0000, fixed power button (flags bit 4 = 0).
        let mut fadt_body = [0u8; 164];
        // Table offset 40 -> body offset 4 (DSDT)
        fadt_body[4..8].copy_from_slice(&0x7FFE_0000u32.to_le_bytes());
        // Table offset 48 -> body offset 12 (SMI_CMD = 0xB2, ACPI_ENABLE = 0x02)
        fadt_body[12..16].copy_from_slice(&0x00B2u32.to_le_bytes());
        fadt_body[16] = 0x02;
        // Table offset 56 -> body offset 20 (PM1a_EVT_BLK)
        fadt_body[20..24].copy_from_slice(&0x0600u32.to_le_bytes());
        // Table offset 64 -> body offset 28 (PM1a_CNT_BLK)
        fadt_body[28..32].copy_from_slice(&0x0604u32.to_le_bytes());
        // Table offset 88 -> body offset 52 (PM1_EVT_LEN = 4)
        fadt_body[52] = 4;
        // Table offset 112 -> body offset 76 (Flags = 0 -> fixed power button)
        fadt_body[76..80].copy_from_slice(&0u32.to_le_bytes());
        // Table offset 140 -> body offset 104 (X_DSDT = 0x1_0000_2000)
        fadt_body[104..112].copy_from_slice(&0x1_0000_2000u64.to_le_bytes());
        // Table offset 172 -> body offset 136 (X_PM1a_CNT_BLK GAS: System I/O 0x0604)
        fadt_body[136] = 1; // System I/O
        fadt_body[140..148].copy_from_slice(&0x0604u64.to_le_bytes());
        let fadt_raw = finalize_sdt(b"FACP", &fadt_body);

        let pwr = parse_fadt_power(&fadt_raw).unwrap();
        assert_eq!(pwr.pm1a_evt_blk, 0x0600);
        assert_eq!(pwr.pm1_evt_len, 4);
        assert_eq!(pwr.pm1a_cnt_blk, 0x0604);
        assert_eq!(pwr.pm1b_evt_blk, 0);
        assert_eq!(pwr.pm1b_cnt_blk, 0);
        assert_eq!(pwr.smi_cmd, 0x00B2);
        assert_eq!(pwr.acpi_enable, 0x02);
        assert_eq!(pwr.dsdt_addr, Some(PhysAddr::new(0x1_0000_2000)));
        assert!(pwr.fixed_power_button);
        assert!(!pwr.hw_reduced);

        // QEMU Q35 style DSDT: Name(\_S5_, Package(4){ Zero, Zero, Zero, Zero })
        let dsdt_q35 = finalize_sdt(
            b"DSDT",
            &[0x08, 0x5C, b'_', b'S', b'5', b'_', 0x12, 0x06, 0x04, 0x00, 0x00, 0x00, 0x00],
        );
        assert_eq!(parse_dsdt_s5_sleep_types(&dsdt_q35), Some((0, 0)));

        // i440fx / AWS Nitro style DSDT: Name(_S5_, Package(4){ 0x05, 0x05, 0, 0 })
        let dsdt_nitro = finalize_sdt(
            b"DSDT",
            &[
                0x10, 0x00, // dummy prefix
                0x08, b'_', b'S', b'5', b'_', 0x12, 0x08, 0x04, 0x0A, 0x05, 0x0A, 0x05, 0x00, 0x00,
            ],
        );
        assert_eq!(parse_dsdt_s5_sleep_types(&dsdt_nitro), Some((5, 5)));
    }

    #[test]
    fn parse_madt_gic_its_wdat_and_gtdt_sbsa_watchdog() {
        let mut madt_body = Vec::new();
        madt_body.extend_from_slice(&0u32.to_le_bytes());
        madt_body.extend_from_slice(&0u32.to_le_bytes());
        let mut its = [0u8; 20];
        its[0] = 15;
        its[1] = 20;
        its[4..8].copy_from_slice(&3u32.to_le_bytes());
        its[8..16].copy_from_slice(&0x0808_0000u64.to_le_bytes());
        madt_body.extend_from_slice(&its);
        let madt = parse_madt(&finalize_sdt(b"APIC", &madt_body)).unwrap();
        assert_eq!(madt.gic_its().len(), 1);
        assert_eq!(madt.gic_its()[0].its_id, 3);
        assert_eq!(madt.gic_its()[0].base_addr, PhysAddr::new(0x0808_0000));

        let mut wdat_body = alloc::vec![0u8; 36 + 32];
        wdat_body[16..20].copy_from_slice(&1000u32.to_le_bytes());
        wdat_body[20..24].copy_from_slice(&600u32.to_le_bytes());
        wdat_body[24..28].copy_from_slice(&1u32.to_le_bytes());
        wdat_body[28] = 0x01;
        wdat_body[32..36].copy_from_slice(&1u32.to_le_bytes());
        wdat_body[36] = 0x01;
        wdat_body[37] = 0x02;
        wdat_body[40] = 0x01;
        wdat_body[43] = 0x02;
        wdat_body[44..52].copy_from_slice(&0x0444u64.to_le_bytes());
        wdat_body[52..56].copy_from_slice(&0x0001u32.to_le_bytes());
        wdat_body[56..60].copy_from_slice(&0xFFFFu32.to_le_bytes());
        let wdat = parse_wdat(&finalize_sdt(b"WDAT", &wdat_body)).unwrap();
        assert_eq!(wdat.timer_period_ms, 1000);
        assert_eq!(wdat.entries().len(), 1);
        assert_eq!(wdat.entries()[0].action, 0x01);
        assert_eq!(wdat.entries()[0].register.address, 0x0444);

        let mut gtdt_body = alloc::vec![0u8; 60 + 28];
        gtdt_body[28..32].copy_from_slice(&27u32.to_le_bytes());
        gtdt_body[52..56].copy_from_slice(&1u32.to_le_bytes());
        gtdt_body[56..60].copy_from_slice(&96u32.to_le_bytes());
        gtdt_body[60] = 1;
        gtdt_body[61..63].copy_from_slice(&28u16.to_le_bytes());
        gtdt_body[64..72].copy_from_slice(&0x090A_0000u64.to_le_bytes());
        gtdt_body[72..80].copy_from_slice(&0x090B_0000u64.to_le_bytes());
        gtdt_body[80..84].copy_from_slice(&48u32.to_le_bytes());
        let gtdt = parse_gtdt(&finalize_sdt(b"GTDT", &gtdt_body)).unwrap();
        assert_eq!(gtdt.virtual_timer_gsiv, 27);
        assert_eq!(gtdt.sbsa_watchdogs().len(), 1);
        assert_eq!(gtdt.sbsa_watchdogs()[0].refresh_frame, PhysAddr::new(0x090A_0000));
        assert_eq!(gtdt.sbsa_watchdogs()[0].control_frame, PhysAddr::new(0x090B_0000));
    }
}
