//! Pure-safe `#![forbid(unsafe_code)]` PE32+ (UEFI `.efi`) section header parser
//! for deriving strict hardware W^X page permissions (`.text` RX, `.rdata` RO+NX,
//! `.data`/`.bss` RW+NX).

#![forbid(unsafe_code)]

use crate::{addr::PAGE_SIZE_4K, paging::PageFlags};

/// Maximum number of PE/COFF sections decoded into a stack buffer.
pub const MAX_PE_SECTIONS: usize = 32;

/// PE section characteristic: section is executable (`IMAGE_SCN_MEM_EXECUTE`).
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// PE section characteristic: section is readable (`IMAGE_SCN_MEM_READ`).
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
/// PE section characteristic: section is writable (`IMAGE_SCN_MEM_WRITE`).
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Errors returned while parsing an in-memory PE32+ image header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeError {
    /// Image buffer is too small to contain DOS/PE/section headers.
    Truncated,
    /// Missing `"MZ"` DOS signature.
    InvalidDosSignature,
    /// Missing `"PE\0\0"` NT signature.
    InvalidPeSignature,
    /// Optional header magic is not PE32+ (`0x020B`).
    NotPe32Plus,
    /// More sections present than caller's output slice can hold.
    TooManySections,
}

/// Decoded PE32+ section descriptor with page-aligned bounds and W^X flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeSection {
    /// Raw 8-byte section name (zero-padded ASCII, e.g. `b".text\0\0\0"`).
    pub name: [u8; 8],
    /// Relative Virtual Address (offset from `image_base`).
    pub virtual_address: u32,
    /// Loaded virtual size in bytes.
    pub virtual_size: u32,
    /// Raw PE `Characteristics` bitmask.
    pub characteristics: u32,
}

impl PeSection {
    /// Returns the trimmed UTF-8 section name (e.g. `".text"`, `".rdata"`).
    pub fn name_str(&self) -> &str {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(8);
        core::str::from_utf8(&self.name[..len]).unwrap_or("")
    }

    /// Returns whether this section is executable.
    #[inline]
    pub const fn is_executable(self) -> bool {
        (self.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0
    }

    /// Returns whether this section is writable.
    #[inline]
    pub const fn is_writable(self) -> bool {
        (self.characteristics & IMAGE_SCN_MEM_WRITE) != 0
    }

    /// Returns `true` if this section respects W^X (not simultaneously writable
    /// and executable).
    #[inline]
    pub const fn is_wx_clean(self) -> bool {
        !(self.is_writable() && self.is_executable())
    }

    /// Returns the 4 KiB-aligned page range `(rva_start, aligned_len)` covered
    /// by this section relative to `image_base`.
    #[inline]
    pub const fn aligned_rva_range(self) -> (u64, u64) {
        let start = (self.virtual_address as u64) & !(PAGE_SIZE_4K - 1);
        let raw_end = (self.virtual_address as u64).saturating_add(self.virtual_size as u64);
        let aligned_end = (raw_end.saturating_add(PAGE_SIZE_4K - 1)) & !(PAGE_SIZE_4K - 1);
        (start, aligned_end.saturating_sub(start))
    }

    /// Maps this section's characteristics to strict x86_64 kernel [`PageFlags`].
    ///
    /// - Executable & non-writable -> [`PageFlags::kernel_code()`] (`RX`)
    /// - Non-writable & non-executable -> [`PageFlags::kernel_rodata()`] (`RO + NX`)
    /// - Writable (or non-W^X) -> [`PageFlags::kernel_data()`] (`RW + NX`,
    ///   denying execute on writable sections to enforce W^X)
    #[inline]
    pub const fn page_flags(self) -> PageFlags {
        if self.is_executable() && !self.is_writable() {
            PageFlags::kernel_code()
        } else if self.is_writable() {
            PageFlags::kernel_data()
        } else {
            PageFlags::kernel_rodata()
        }
    }
}

/// Summary of parsed PE32+ image headers and section count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeImageInfo {
    /// Size of PE/COFF headers (`SizeOfHeaders`, rounded up to 4 KiB for RO+NX mapping).
    pub size_of_headers: u32,
    /// Total virtual image span (`SizeOfImage`).
    pub size_of_image: u32,
    /// Number of sections written into the caller's output slice.
    pub section_count: usize,
}

/// Deterministic PE32+ binary build fingerprint extracted from COFF/Optional
/// headers (and CodeView `RSDS` debug directory when present) for crash-dump
/// symbolization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PeBuildId {
    /// COFF `TimeDateStamp` field.
    pub timestamp: u32,
    /// Optional header `SizeOfImage`.
    pub size_of_image: u32,
    /// 64-bit FNV-1a fingerprint over the PE/COFF + section header bytes.
    pub header_hash: u64,
    /// Optional 16-byte CodeView `RSDS` PDB GUID when a debug directory is present.
    pub rsds_guid: Option<[u8; 16]>,
    /// CodeView `RSDS` age (`0` when absent).
    pub rsds_age: u32,
}

/// Extracts [`PeBuildId`] from an in-memory PE32+ image slice (safe, zero-alloc).
pub fn parse_pe_build_id(image_bytes: &[u8]) -> Result<PeBuildId, PeError> {
    if image_bytes.len() < 0x40 {
        return Err(PeError::Truncated);
    }
    if &image_bytes[0..2] != b"MZ" {
        return Err(PeError::InvalidDosSignature);
    }
    let pe_off = u32::from_le_bytes([
        image_bytes[0x3C],
        image_bytes[0x3D],
        image_bytes[0x3E],
        image_bytes[0x3F],
    ]) as usize;
    if pe_off.saturating_add(24 + 64) > image_bytes.len() {
        return Err(PeError::Truncated);
    }
    if &image_bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err(PeError::InvalidPeSignature);
    }
    let coff = &image_bytes[pe_off + 4..pe_off + 24];
    let timestamp = u32::from_le_bytes([coff[4], coff[5], coff[6], coff[7]]);
    let opt_hdr_size = u16::from_le_bytes([coff[16], coff[17]]) as usize;
    let opt_off = pe_off + 24;
    if opt_hdr_size < 64 || opt_off.saturating_add(opt_hdr_size) > image_bytes.len() {
        return Err(PeError::Truncated);
    }
    let magic = u16::from_le_bytes([image_bytes[opt_off], image_bytes[opt_off + 1]]);
    if magic != 0x020B {
        return Err(PeError::NotPe32Plus);
    }
    let size_of_image = u32::from_le_bytes([
        image_bytes[opt_off + 56],
        image_bytes[opt_off + 57],
        image_bytes[opt_off + 58],
        image_bytes[opt_off + 59],
    ]);
    let size_of_headers = u32::from_le_bytes([
        image_bytes[opt_off + 60],
        image_bytes[opt_off + 61],
        image_bytes[opt_off + 62],
        image_bytes[opt_off + 63],
    ]) as usize;

    let hash_len = size_of_headers.min(image_bytes.len()).max(opt_off + 64);
    let mut header_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &image_bytes[..hash_len] {
        header_hash ^= u64::from(b);
        header_hash = header_hash.wrapping_mul(0x0100_0000_01b3);
    }

    // Optional PE32+ DataDirectory[6] = IMAGE_DIRECTORY_ENTRY_DEBUG at opt_off + 112 + 6*8 = opt_off + 160.
    let mut rsds_guid = None;
    let mut rsds_age = 0u32;
    if opt_hdr_size >= 168 {
        let dbg_rva = u32::from_le_bytes([
            image_bytes[opt_off + 160],
            image_bytes[opt_off + 161],
            image_bytes[opt_off + 162],
            image_bytes[opt_off + 163],
        ]) as usize;
        let dbg_size = u32::from_le_bytes([
            image_bytes[opt_off + 164],
            image_bytes[opt_off + 165],
            image_bytes[opt_off + 166],
            image_bytes[opt_off + 167],
        ]) as usize;
        if dbg_rva != 0 && dbg_size >= 28 && dbg_rva.saturating_add(28) <= image_bytes.len() {
            let dbg_type = u32::from_le_bytes([
                image_bytes[dbg_rva + 12],
                image_bytes[dbg_rva + 13],
                image_bytes[dbg_rva + 14],
                image_bytes[dbg_rva + 15],
            ]);
            let data_rva = u32::from_le_bytes([
                image_bytes[dbg_rva + 20],
                image_bytes[dbg_rva + 21],
                image_bytes[dbg_rva + 22],
                image_bytes[dbg_rva + 23],
            ]) as usize;
            if dbg_type == 2
                && data_rva.saturating_add(24) <= image_bytes.len()
                && &image_bytes[data_rva..data_rva + 4] == b"RSDS"
            {
                let mut guid = [0u8; 16];
                guid.copy_from_slice(&image_bytes[data_rva + 4..data_rva + 20]);
                rsds_guid = Some(guid);
                rsds_age = u32::from_le_bytes([
                    image_bytes[data_rva + 20],
                    image_bytes[data_rva + 21],
                    image_bytes[data_rva + 22],
                    image_bytes[data_rva + 23],
                ]);
            }
        }
    }

    Ok(PeBuildId {
        timestamp,
        size_of_image,
        header_hash,
        rsds_guid,
        rsds_age,
    })
}

/// Parses an in-memory PE32+ (UEFI `.efi`) image header and populates `out`
/// with its section descriptors.
pub fn parse_pe_sections(
    image_bytes: &[u8],
    out: &mut [PeSection],
) -> Result<PeImageInfo, PeError> {
    if image_bytes.len() < 0x40 {
        return Err(PeError::Truncated);
    }
    if &image_bytes[0..2] != b"MZ" {
        return Err(PeError::InvalidDosSignature);
    }
    let pe_off = u32::from_le_bytes([
        image_bytes[0x3C],
        image_bytes[0x3D],
        image_bytes[0x3E],
        image_bytes[0x3F],
    ]) as usize;

    // Need 4-byte PE signature + 20-byte COFF header + at least 64 bytes of optional header.
    if pe_off.saturating_add(24 + 64) > image_bytes.len() {
        return Err(PeError::Truncated);
    }
    if &image_bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err(PeError::InvalidPeSignature);
    }

    let coff = &image_bytes[pe_off + 4..pe_off + 24];
    let num_sections = u16::from_le_bytes([coff[2], coff[3]]) as usize;
    let opt_hdr_size = u16::from_le_bytes([coff[16], coff[17]]) as usize;

    let opt_off = pe_off + 24;
    if opt_hdr_size < 64 || opt_off.saturating_add(opt_hdr_size) > image_bytes.len() {
        return Err(PeError::Truncated);
    }
    let magic = u16::from_le_bytes([image_bytes[opt_off], image_bytes[opt_off + 1]]);
    if magic != 0x020B {
        return Err(PeError::NotPe32Plus);
    }

    let size_of_image = u32::from_le_bytes([
        image_bytes[opt_off + 56],
        image_bytes[opt_off + 57],
        image_bytes[opt_off + 58],
        image_bytes[opt_off + 59],
    ]);
    let size_of_headers = u32::from_le_bytes([
        image_bytes[opt_off + 60],
        image_bytes[opt_off + 61],
        image_bytes[opt_off + 62],
        image_bytes[opt_off + 63],
    ]);

    if num_sections > out.len() {
        return Err(PeError::TooManySections);
    }

    let sec_table_off = opt_off + opt_hdr_size;
    let sec_table_bytes = num_sections.saturating_mul(40);
    if sec_table_off.saturating_add(sec_table_bytes) > image_bytes.len() {
        return Err(PeError::Truncated);
    }

    for (i, slot) in out.iter_mut().take(num_sections).enumerate() {
        let s = &image_bytes[sec_table_off + i * 40..sec_table_off + (i + 1) * 40];
        let mut name = [0u8; 8];
        name.copy_from_slice(&s[0..8]);
        let virtual_size = u32::from_le_bytes([s[8], s[9], s[10], s[11]]);
        let virtual_address = u32::from_le_bytes([s[12], s[13], s[14], s[15]]);
        let raw_size = u32::from_le_bytes([s[16], s[17], s[18], s[19]]);
        let characteristics = u32::from_le_bytes([s[36], s[37], s[38], s[39]]);
        *slot = PeSection {
            name,
            virtual_address,
            virtual_size: virtual_size.max(raw_size),
            characteristics,
        };
    }

    Ok(PeImageInfo {
        size_of_headers,
        size_of_image,
        section_count: num_sections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_mock_pe32_plus() -> [u8; 512] {
        let mut img = [0u8; 512];
        img[0..2].copy_from_slice(b"MZ");
        img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        // PE\0\0 at 0x80
        img[0x80..0x84].copy_from_slice(b"PE\0\0");
        // COFF: 3 sections, optional header size = 112
        img[0x84 + 2..0x84 + 4].copy_from_slice(&3u16.to_le_bytes());
        img[0x84 + 16..0x84 + 18].copy_from_slice(&112u16.to_le_bytes());

        // Optional header at 0x98
        let opt = 0x98usize;
        img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&0x10_000u32.to_le_bytes()); // SizeOfImage
        img[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders

        // Section table at 0x98 + 112 = 0x108
        let st = opt + 112;
        let sections: [(&[u8; 8], u32, u32, u32); 3] = [
            (
                b".text\0\0\0",
                0x1000,
                0x3200,
                IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE,
            ),
            (b".rdata\0\0", 0x5000, 0x1800, IMAGE_SCN_MEM_READ),
            (
                b".data\0\0\0",
                0x7000,
                0x2400,
                IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
            ),
        ];
        for (i, (name, rva, vsize, ch)) in sections.iter().enumerate() {
            let off = st + i * 40;
            img[off..off + 8].copy_from_slice(*name);
            img[off + 8..off + 12].copy_from_slice(&vsize.to_le_bytes());
            img[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
            img[off + 36..off + 40].copy_from_slice(&ch.to_le_bytes());
        }
        img
    }

    #[test]
    fn parses_pe32_plus_sections_and_derives_strict_wx_flags() {
        let img = build_mock_pe32_plus();
        let mut secs = [PeSection {
            name: [0; 8],
            virtual_address: 0,
            virtual_size: 0,
            characteristics: 0,
        }; MAX_PE_SECTIONS];
        let info = parse_pe_sections(&img, &mut secs).expect("parse PE32+");
        assert_eq!(info.section_count, 3);
        assert_eq!(info.size_of_headers, 0x400);
        assert_eq!(info.size_of_image, 0x10_000);

        assert_eq!(secs[0].name_str(), ".text");
        assert!(secs[0].is_wx_clean());
        assert_eq!(secs[0].page_flags(), PageFlags::kernel_code());
        assert_eq!(secs[0].aligned_rva_range(), (0x1000, 0x4000));

        assert_eq!(secs[1].name_str(), ".rdata");
        assert!(secs[1].is_wx_clean());
        assert_eq!(secs[1].page_flags(), PageFlags::kernel_rodata());
        assert_eq!(secs[1].aligned_rva_range(), (0x5000, 0x2000));

        assert_eq!(secs[2].name_str(), ".data");
        assert!(secs[2].is_wx_clean());
        assert_eq!(secs[2].page_flags(), PageFlags::kernel_data());
        assert_eq!(secs[2].aligned_rva_range(), (0x7000, 0x3000));
    }
}
