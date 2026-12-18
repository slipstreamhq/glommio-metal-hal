//! Minimal, zero-dependency UEFI 2.x ABI definitions for pure-Rust bare-metal
//! boot handoff (`GetMemoryMap`, `ExitBootServices`, ACPI RSDP discovery, and
//! [`MemoryType`] conversion).

use core::ffi::c_void;

use crate::{
    addr::{PAGE_SIZE_4K, PhysAddr},
    memory_map::{MemoryMap, MemoryMapError, MemoryRegion, MemoryRegionKind},
};

/// Opaque UEFI handle (`EFI_HANDLE`).
pub type Handle = *mut c_void;

/// UEFI status code (`EFI_STATUS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Status(pub usize);

impl Status {
    /// Operation succeeded (`EFI_SUCCESS`).
    pub const SUCCESS: Self = Self(0);
    /// Supplied buffer was too small (`EFI_BUFFER_TOO_SMALL`).
    pub const BUFFER_TOO_SMALL: Self = Self((1usize << (usize::BITS - 1)) | 5);

    /// Returns `true` if `self == Status::SUCCESS`.
    #[inline]
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }
}

/// 128-bit UEFI GUID (`EFI_GUID`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Guid {
    /// Low 32 bits of time.
    pub data1: u32,
    /// Middle 16 bits of time.
    pub data2: u16,
    /// High 16 bits of time and version.
    pub data3: u16,
    /// Clock sequence and node bytes.
    pub data4: [u8; 8],
}

/// ACPI 2.0+ RSDP configuration table GUID (`8868e871-e4f1-11d3-bc22-0080c73c8881`).
pub const ACPI_20_TABLE_GUID: Guid = Guid {
    data1: 0x8868_e871,
    data2: 0xe4f1,
    data3: 0x11d3,
    data4: [0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81],
};

/// ACPI 1.0 RSDP configuration table GUID (`eb9d2d30-2d88-11d3-9a16-0090273fc14d`).
pub const ACPI_TABLE_GUID: Guid = Guid {
    data1: 0xeb9d_2d30,
    data2: 0x2d88,
    data3: 0x11d3,
    data4: [0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d],
};

/// UEFI `EFI_LOADED_IMAGE_PROTOCOL` GUID (`5b1b31a1-9562-11d2-8e3f-00a0c969723b`).
pub const LOADED_IMAGE_PROTOCOL_GUID: Guid = Guid {
    data1: 0x5b1b_31a1,
    data2: 0x9562,
    data3: 0x11d2,
    data4: [0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

/// Prefix of UEFI `EFI_LOADED_IMAGE_PROTOCOL` (UEFI Specification 2.10 §9.1).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct LoadedImageProtocol {
    /// Protocol revision (`0x1000`).
    pub revision: u32,
    /// Padding on 64-bit targets.
    pub _pad: u32,
    /// Handle of the parent image.
    pub parent_handle: Handle,
    /// Pointer to the UEFI [`SystemTable`].
    pub system_table: *const SystemTable,
    /// Handle of the device from which this image was loaded.
    pub device_handle: Handle,
    /// Device path to the loaded image file.
    pub file_path: *const c_void,
    /// Reserved by UEFI specification.
    pub reserved: *const c_void,
    /// Size of `load_options` in bytes.
    pub load_options_size: u32,
    /// Padding on 64-bit targets.
    pub _pad2: u32,
    /// Optional load options buffer.
    pub load_options: *const c_void,
    /// Base physical/virtual address where UEFI loaded the PE/COFF image.
    pub image_base: *const c_void,
    /// Total loaded image size in bytes.
    pub image_size: u64,
    /// UEFI memory type of loaded image code.
    pub image_code_type: u32,
    /// UEFI memory type of loaded image data.
    pub image_data_type: u32,
}

/// Standard UEFI table header (`EFI_TABLE_HEADER`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct TableHeader {
    /// 64-bit ASCII signature.
    pub signature: u64,
    /// Spec revision.
    pub revision: u32,
    /// Header size in bytes.
    pub header_size: u32,
    /// CRC32 of the entire table.
    pub crc32: u32,
    /// Reserved (zero).
    pub reserved: u32,
}

/// UEFI Configuration Table entry (`EFI_CONFIGURATION_TABLE`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ConfigurationTable {
    /// Vendor table GUID (e.g., [`ACPI_20_TABLE_GUID`]).
    pub vendor_guid: Guid,
    /// Physical pointer to the vendor table.
    pub vendor_table: *const c_void,
}

/// UEFI `EFI_MEMORY_TYPE` numeric codes (UEFI Specification 2.10, §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MemoryType {
    /// Not usable.
    Reserved = 0,
    /// UEFI application code (reclaimable after handoff).
    LoaderCode = 1,
    /// UEFI application data (reclaimable after handoff).
    LoaderData = 2,
    /// Boot Services driver code (usable after `ExitBootServices`).
    BootServicesCode = 3,
    /// Boot Services driver data (usable after `ExitBootServices`).
    BootServicesData = 4,
    /// Runtime Services code (must remain mapped/preserved).
    RuntimeServicesCode = 5,
    /// Runtime Services data (must remain mapped/preserved).
    RuntimeServicesData = 6,
    /// Free conventional RAM.
    Conventional = 7,
    /// Defective RAM.
    Unusable = 8,
    /// Memory holding ACPI tables (usable once parsed).
    AcpiReclaim = 9,
    /// ACPI Non-Volatile Storage.
    AcpiMemoryNvs = 10,
    /// Memory-mapped I/O.
    Mmio = 11,
    /// Memory-mapped I/O port space.
    MmioPortSpace = 12,
    /// Processor-reserved PAL code.
    PalCode = 13,
    /// Persistent memory (NVDIMM).
    PersistentMemory = 14,
}

/// Converts a raw UEFI `EFI_MEMORY_TYPE` (`u32`) into a [`MemoryRegionKind`].
#[inline]
pub const fn uefi_memory_type_to_kind(ty: u32) -> MemoryRegionKind {
    match ty {
        // Conventional RAM plus Boot Services code/data are free after
        // `ExitBootServices`.
        3 | 4 | 7 => MemoryRegionKind::Usable,
        // Keep the running UEFI image's own code/data protected as Bootloader
        // until the runtime explicitly reclaims or relocates it.
        1 | 2 => MemoryRegionKind::Bootloader,
        9 => MemoryRegionKind::AcpiReclaimable,
        10 => MemoryRegionKind::AcpiNvs,
        11 | 12 => MemoryRegionKind::Mmio,
        14 => MemoryRegionKind::PersistentMemory,
        _ => MemoryRegionKind::Reserved,
    }
}

/// UEFI Memory Descriptor (`EFI_MEMORY_DESCRIPTOR`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct MemoryDescriptor {
    /// Raw `EFI_MEMORY_TYPE` value.
    pub ty: u32,
    /// Padding for 8-byte alignment.
    pub pad: u32,
    /// Physical start address (4 KiB aligned).
    pub phys_start: u64,
    /// Virtual start address.
    pub virt_start: u64,
    /// Number of 4 KiB pages.
    pub page_count: u64,
    /// Memory attributes bitmask.
    pub attribute: u64,
}

/// UEFI `EFI_SYSTEM_TABLE` (UEFI 2.x, 64-bit ABI).
#[derive(Debug)]
#[repr(C)]
pub struct SystemTable {
    /// Standard header (`"IBI SYST"`).
    pub hdr: TableHeader,
    /// Firmware vendor UTF-16 string.
    pub firmware_vendor: *const u16,
    /// Firmware revision.
    pub firmware_revision: u32,
    /// Console input handle.
    pub console_in_handle: Handle,
    /// Console input protocol pointer.
    pub con_in: *mut c_void,
    /// Console output handle.
    pub console_out_handle: Handle,
    /// Console output protocol pointer.
    pub con_out: *mut c_void,
    /// Standard error handle.
    pub standard_error_handle: Handle,
    /// Standard error protocol pointer.
    pub std_err: *mut c_void,
    /// Runtime Services table pointer.
    pub runtime_services: *mut c_void,
    /// Boot Services table pointer.
    pub boot_services: *const BootServices,
    /// Number of entries in `configuration_table`.
    pub number_of_table_entries: usize,
    /// Pointer to `number_of_table_entries` [`ConfigurationTable`] entries.
    pub configuration_table: *const ConfigurationTable,
}

/// Function pointer type for `EFI_BOOT_SERVICES.GetMemoryMap`.
pub type GetMemoryMapFn = unsafe extern "efiapi" fn(
    memory_map_size: *mut usize,
    memory_map: *mut u8,
    map_key: *mut usize,
    descriptor_size: *mut usize,
    descriptor_version: *mut u32,
) -> Status;

/// Function pointer type for `EFI_BOOT_SERVICES.HandleProtocol`.
pub type HandleProtocolFn = unsafe extern "efiapi" fn(
    handle: Handle,
    protocol: *const Guid,
    interface: *mut *mut c_void,
) -> Status;

/// Function pointer type for `EFI_BOOT_SERVICES.ExitBootServices`.
pub type ExitBootServicesFn =
    unsafe extern "efiapi" fn(image_handle: Handle, map_key: usize) -> Status;

/// Prefix of `EFI_BOOT_SERVICES` up through `ExitBootServices` (UEFI 2.x 64-bit
/// ABI, verified against UEFI Specification 2.10 §4.4).
#[derive(Debug)]
#[repr(C)]
pub struct BootServices {
    /// Standard header (`"BOOTSERV"`).
    pub hdr: TableHeader,
    // Task Priority Services (2)
    _raise_tpl: usize,
    _restore_tpl: usize,
    // Memory Services (5): AllocatePages, FreePages, GetMemoryMap, AllocatePool, FreePool
    _allocate_pages: usize,
    _free_pages: usize,
    /// `EFI_BOOT_SERVICES.GetMemoryMap` (offset 56 on 64-bit).
    pub get_memory_map: GetMemoryMapFn,
    _allocate_pool: usize,
    _free_pool: usize,
    // Event & Timer Services (6)
    _create_event: usize,
    _set_timer: usize,
    _wait_for_event: usize,
    _signal_event: usize,
    _close_event: usize,
    _check_event: usize,
    // Protocol Handler Services (9)
    _install_protocol_interface: usize,
    _reinstall_protocol_interface: usize,
    _uninstall_protocol_interface: usize,
    /// `EFI_BOOT_SERVICES.HandleProtocol` (offset 152 on 64-bit).
    pub handle_protocol: HandleProtocolFn,
    _reserved: usize,
    _register_protocol_notify: usize,
    _locate_handle: usize,
    _locate_device_path: usize,
    _install_configuration_table: usize,
    // Image Services (5): LoadImage, StartImage, Exit, UnloadImage, ExitBootServices
    _load_image: usize,
    _start_image: usize,
    _exit: usize,
    _unload_image: usize,
    /// `EFI_BOOT_SERVICES.ExitBootServices` (offset 232 on 64-bit).
    pub exit_boot_services: ExitBootServicesFn,
}

impl BootServices {
    /// Queries `EFI_LOADED_IMAGE_PROTOCOL` for `image_handle` and returns the
    /// loaded PE/COFF image's `(base_addr, size_bytes)`.
    ///
    /// Must be called **before** `ExitBootServices`.
    ///
    /// # Safety
    ///
    /// `self` and `image_handle` must be valid UEFI Boot Services pointers.
    pub unsafe fn loaded_image(&self, image_handle: Handle) -> Option<(PhysAddr, u64)> {
        let mut iface: *mut c_void = core::ptr::null_mut();
        // SAFETY: Caller guarantees Boot Services are still active.
        let status = unsafe {
            (self.handle_protocol)(image_handle, &LOADED_IMAGE_PROTOCOL_GUID, &mut iface)
        };
        if !status.is_success() || iface.is_null() {
            return None;
        }
        // SAFETY: Firmware populated `iface` with a valid `LoadedImageProtocol`.
        let li = unsafe { &*(iface as *const LoadedImageProtocol) };
        let base = PhysAddr::try_new(li.image_base as u64)?;
        (li.image_size > 0).then_some((base, li.image_size))
    }
}

impl SystemTable {
    /// Searches the UEFI configuration table for the ACPI 2.0 RSDP (falling
    /// back to ACPI 1.0 if 2.0 is absent).
    ///
    /// # Safety
    ///
    /// `self.configuration_table` must point to `self.number_of_table_entries`
    /// valid [`ConfigurationTable`] entries supplied by UEFI firmware.
    pub unsafe fn find_acpi_rsdp(&self) -> Option<PhysAddr> {
        if self.configuration_table.is_null() || self.number_of_table_entries == 0 {
            return None;
        }
        // SAFETY: Caller guarantees the UEFI configuration table slice is valid.
        let entries = unsafe {
            core::slice::from_raw_parts(self.configuration_table, self.number_of_table_entries)
        };
        let mut acpi1: Option<PhysAddr> = None;
        for entry in entries {
            let addr = entry.vendor_table as u64;
            if entry.vendor_guid == ACPI_20_TABLE_GUID {
                return PhysAddr::try_new(addr);
            }
            if entry.vendor_guid == ACPI_TABLE_GUID && acpi1.is_none() {
                acpi1 = PhysAddr::try_new(addr);
            }
        }
        acpi1
    }
}

/// Converts a raw UEFI memory-map byte buffer returned by `GetMemoryMap` into a
/// normalized [`MemoryMap`].
///
/// `desc_size` may be larger than `size_of::<MemoryDescriptor>()` per the UEFI
/// specification.
pub fn parse_uefi_memory_map(raw: &[u8], desc_size: usize) -> Result<MemoryMap, MemoryMapError> {
    let mut map = MemoryMap::new();
    let min_desc = core::mem::size_of::<MemoryDescriptor>();
    if desc_size < min_desc {
        return Ok(map);
    }

    let mut off = 0usize;
    while off + desc_size <= raw.len() {
        let entry = &raw[off..off + min_desc];
        let ty = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let phys_start = u64::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11], entry[12], entry[13], entry[14], entry[15],
        ]);
        let page_count = u64::from_le_bytes([
            entry[24], entry[25], entry[26], entry[27], entry[28], entry[29], entry[30], entry[31],
        ]);
        let kind = uefi_memory_type_to_kind(ty);
        if page_count > 0
            && let Some(start) = PhysAddr::try_new(phys_start)
            && let Some(len) = page_count.checked_mul(PAGE_SIZE_4K)
        {
            map.push(MemoryRegion::new(start, len, kind))?;
        }
        off += desc_size;
    }

    map.normalize()?;
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_services_offsets_match_uefi_spec_64bit() {
        if core::mem::size_of::<usize>() == 8 {
            assert_eq!(core::mem::offset_of!(BootServices, get_memory_map), 56);
            assert_eq!(core::mem::offset_of!(BootServices, handle_protocol), 152);
            assert_eq!(core::mem::offset_of!(BootServices, exit_boot_services), 232);
            assert_eq!(core::mem::offset_of!(LoadedImageProtocol, image_base), 64);
            assert_eq!(core::mem::offset_of!(LoadedImageProtocol, image_size), 72);
        }
    }

    #[test]
    fn parse_uefi_memory_map_handles_padded_descriptors() {
        // UEFI often pads descriptors to 48 bytes instead of 40.
        let desc_size = 48usize;
        let mut raw = [0u8; 96];

        // Entry 0: Conventional RAM at 0x10_0000, 16 pages
        raw[0..4].copy_from_slice(&(MemoryType::Conventional as u32).to_le_bytes());
        raw[8..16].copy_from_slice(&0x10_0000u64.to_le_bytes());
        raw[24..32].copy_from_slice(&16u64.to_le_bytes());

        // Entry 1: BootServicesData adjacent at 0x11_0000, 16 pages -> coalesces!
        raw[desc_size..desc_size + 4]
            .copy_from_slice(&(MemoryType::BootServicesData as u32).to_le_bytes());
        raw[desc_size + 8..desc_size + 16].copy_from_slice(&0x11_0000u64.to_le_bytes());
        raw[desc_size + 24..desc_size + 32].copy_from_slice(&16u64.to_le_bytes());

        let map = parse_uefi_memory_map(&raw, desc_size).unwrap();
        assert_eq!(map.regions().len(), 1);
        assert_eq!(map.regions()[0].start, PhysAddr::new(0x10_0000));
        assert_eq!(map.regions()[0].len, 32 * PAGE_SIZE_4K);
        assert_eq!(map.regions()[0].kind, MemoryRegionKind::Usable);
    }
}
