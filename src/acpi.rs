//! Zero-allocation, checksum-verified pure-Rust ACPI 1.0/2.0 table parser for
//! RSDP, RSDT/XSDT, MADT (SMP cores + xAPIC/x2APIC + IO-APIC), SRAT (NUMA CPU
//! and memory affinity), and MCFG (PCIe ECAM regions).

#![forbid(unsafe_code)]

use crate::addr::PhysAddr;

/// Maximum number of logical CPU cores recorded inline in [`MadtInfo`] /
/// [`CpuTopology`].
pub const MAX_CPUS: usize = 256;

/// Maximum number of IO-APIC entries recorded inline in [`MadtInfo`].
pub const MAX_IO_APICS: usize = 16;

/// Maximum number of interrupt source overrides recorded inline in [`MadtInfo`].
pub const MAX_ISO_ENTRIES: usize = 32;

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

/// Processor Local APIC / x2APIC entry discovered in the MADT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MadtCpu {
    /// Hardware APIC or x2APIC identifier.
    pub apic_id: u32,
    /// ACPI processor UID.
    pub acpi_uid: u32,
    /// `true` if the CPU is enabled or online-capable.
    pub usable: bool,
    /// `true` if discovered via a Type 9 x2APIC record.
    pub is_x2apic: bool,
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
    cpus: [MadtCpu; MAX_CPUS],
    cpu_count: usize,
    io_apics: [IoApicInfo; MAX_IO_APICS],
    io_apic_count: usize,
    isos: [InterruptSourceOverride; MAX_ISO_ENTRIES],
    iso_count: usize,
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
        cpus: [MadtCpu::default(); MAX_CPUS],
        cpu_count: 0,
        io_apics: [IoApicInfo::default(); MAX_IO_APICS],
        io_apic_count: 0,
        isos: [InterruptSourceOverride::default(); MAX_ISO_ENTRIES],
        iso_count: 0,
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
                    acpi_uid,
                    usable,
                    is_x2apic: false,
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
                    acpi_uid,
                    usable,
                    is_x2apic: true,
                };
                info.cpu_count += 1;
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

/// Parsed ACPI SRAT (`"SRAT"`) table.
#[derive(Debug, Clone)]
pub struct SratInfo {
    cpu_affinities: [CpuAffinity; MAX_CPUS],
    cpu_count: usize,
    mem_ranges: [NumaMemoryRange; MAX_SRAT_MEM_RANGES],
    mem_count: usize,
}

impl SratInfo {
    /// CPU proximity domain mappings.
    pub fn cpu_affinities(&self) -> &[CpuAffinity] {
        &self.cpu_affinities[..self.cpu_count]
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

/// Normalized descriptor for a single logical CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoreInfo {
    /// Contiguous logical index `0..num_cores` (`0` is always the BSP).
    pub logical_id: u32,
    /// Hardware Local APIC or x2APIC ID.
    pub apic_id: u32,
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
            // Deduplicate APIC IDs (some firmware lists both LAPIC and x2APIC).
            if cores[..count].iter().any(|c| c.apic_id == cpu.apic_id) {
                continue;
            }
            let numa_node = srat.map_or(0, |s| s.numa_for_apic(cpu.apic_id));
            cores[count] = CoreInfo {
                logical_id: 0,
                apic_id: cpu.apic_id,
                numa_node,
                is_bsp: cpu.apic_id == bsp_apic_id,
            };
            count += 1;
        }

        // Order BSP first, then ascending NUMA node, then ascending APIC ID.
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

    /// Physical MMIO base address of the Local APIC.
    #[inline]
    pub const fn local_apic_addr(&self) -> PhysAddr {
        self.local_apic_addr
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
}
