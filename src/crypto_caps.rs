//! Pure-safe hardware cryptography feature detection model (`#![forbid(unsafe_code)]`).
//!
//! Decodes `x86_64` `CPUID` (`leaf 1`, `leaf 7`, `XCR0`) and `aarch64`
//! `ID_AA64ISAR0_EL1` feature registers into an architecture-neutral
//! [`CryptoFeatures`] capability set so bare-metal TLS 1.3 and hashing layers
//! can dispatch hardware instructions (`AES-NI`, `PCLMULQDQ`, `AVX2`, `SHA-NI`,
//! ARMv8 `AES`/`PMULL`/`SHA2`) at runtime without breaking UEFI baseline
//! portability.

#![forbid(unsafe_code)]

use core::fmt;

/// Runtime-detected hardware SIMD and cryptography acceleration capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CryptoFeatures {
    /// `x86_64` SSSE3 (`CPUID.01H:ECX[9]`, required for byte-swap shuffles).
    pub ssse3: bool,
    /// `x86_64` SSE4.1 (`CPUID.01H:ECX[19]`).
    pub sse41: bool,
    /// `x86_64` AES-NI (`CPUID.01H:ECX[25]`).
    pub aes_ni: bool,
    /// `x86_64` carry-less multiply PCLMULQDQ (`CPUID.01H:ECX[1]`).
    pub pclmulqdq: bool,
    /// `x86_64` AVX (`CPUID.01H:ECX[28]` with `OSXSAVE` and `XCR0[2:1] == 0b11`).
    pub avx: bool,
    /// `x86_64` AVX2 (`CPUID.07H.0:EBX[5]` with OS AVX state enabled).
    pub avx2: bool,
    /// `x86_64` Intel/AMD SHA-NI (`CPUID.07H.0:EBX[29]`).
    pub sha_ni: bool,
    /// `aarch64` ARMv8 AES (`ID_AA64ISAR0_EL1.AES[7:4] >= 1`).
    pub arm_aes: bool,
    /// `aarch64` ARMv8 PMULL/PMULL2 (`ID_AA64ISAR0_EL1.AES[7:4] >= 2`).
    pub arm_pmull: bool,
    /// `aarch64` ARMv8 SHA-256 (`ID_AA64ISAR0_EL1.SHA2[15:12] >= 1`).
    pub arm_sha2: bool,
}

impl CryptoFeatures {
    /// No hardware crypto extensions detected (pure software fallback).
    pub const NONE: Self = Self {
        ssse3: false,
        sse41: false,
        aes_ni: false,
        pclmulqdq: false,
        avx: false,
        avx2: false,
        sha_ni: false,
        arm_aes: false,
        arm_pmull: false,
        arm_sha2: false,
    };

    /// Decodes `x86_64` hardware crypto features from `CPUID.(EAX=1):ECX`,
    /// `CPUID.(EAX=7,ECX=0):EBX`, and `XCR0` (`XGETBV(0)`).
    ///
    /// `avx` and `avx2` are only reported when both `CPUID.01H:ECX.XSAVE[26]`
    /// and `CPUID.01H:ECX.OSXSAVE[27]` are set and `XCR0[2:1] == 0b11` (SSE +
    /// AVX register state enabled by firmware/kernel).
    #[inline]
    pub const fn from_x86_cpuid(leaf1_ecx: u32, leaf7_ebx: u32, xcr0: u64) -> Self {
        let pclmulqdq = (leaf1_ecx & (1 << 1)) != 0;
        let ssse3 = (leaf1_ecx & (1 << 9)) != 0;
        let sse41 = (leaf1_ecx & (1 << 19)) != 0;
        let aes_ni = (leaf1_ecx & (1 << 25)) != 0;
        let xsave_os = (leaf1_ecx & ((1 << 26) | (1 << 27))) == ((1 << 26) | (1 << 27));
        let avx_state = xsave_os && ((xcr0 & 0b110) == 0b110);
        let avx = avx_state && ((leaf1_ecx & (1 << 28)) != 0);
        let avx2 = avx && ((leaf7_ebx & (1 << 5)) != 0);
        let sha_ni = (leaf7_ebx & (1 << 29)) != 0;
        Self {
            ssse3,
            sse41,
            aes_ni,
            pclmulqdq,
            avx,
            avx2,
            sha_ni,
            arm_aes: false,
            arm_pmull: false,
            arm_sha2: false,
        }
    }

    /// Decodes `aarch64` ARMv8 Crypto Extension features from `ID_AA64ISAR0_EL1`.
    ///
    /// Per Arm ARM D23.2.69:
    /// - `AES` (`bits [7:4]`): `0b0001` = AES, `0b0010` = AES + PMULL/PMULL2.
    /// - `SHA2` (`bits [15:12]`): `0b0001` = SHA256, `0b0010` = SHA256 + SHA512.
    #[inline]
    pub const fn from_aarch64_isar0(isar0: u64) -> Self {
        let aes_field = (isar0 >> 4) & 0xF;
        let sha2_field = (isar0 >> 12) & 0xF;
        Self {
            ssse3: false,
            sse41: false,
            aes_ni: false,
            pclmulqdq: false,
            avx: false,
            avx2: false,
            sha_ni: false,
            arm_aes: aes_field >= 1,
            arm_pmull: aes_field >= 2,
            arm_sha2: sha2_field >= 1,
        }
    }

    /// Returns `true` if full hardware AES-GCM (block cipher + GF(2^128)
    /// carry-less multiply) is available on the active CPU.
    #[inline]
    pub const fn has_hw_aes_gcm(&self) -> bool {
        (self.aes_ni && self.pclmulqdq && self.ssse3) || (self.arm_aes && self.arm_pmull)
    }

    /// Returns `true` if hardware SHA-256 acceleration (`SHA-NI` or ARMv8
    /// `SHA2`) is available on the active CPU.
    #[inline]
    pub const fn has_hw_sha256(&self) -> bool {
        (self.sha_ni && self.sse41 && self.ssse3) || self.arm_sha2
    }

    /// Returns `true` if 256-bit SIMD ChaCha20 (`AVX2`) is available.
    #[inline]
    pub const fn has_avx2(&self) -> bool {
        self.avx2
    }

    /// Returns `true` if any hardware crypto acceleration is enabled.
    #[inline]
    pub const fn any(&self) -> bool {
        self.has_hw_aes_gcm() || self.has_hw_sha256() || self.avx2
    }
}

impl fmt::Display for CryptoFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let x86_any = self.aes_ni || self.pclmulqdq || self.avx2 || self.sha_ni;
        let arm_any = self.arm_aes || self.arm_pmull || self.arm_sha2;
        if !x86_any && !arm_any {
            return f.write_str("soft");
        }
        if x86_any {
            f.write_str("x86_64(")?;
            let mut first = true;
            let mut push = |name: &str| -> fmt::Result {
                if !first {
                    f.write_str("+")?;
                }
                first = false;
                f.write_str(name)
            };
            if self.aes_ni {
                push("aes-ni")?;
            }
            if self.pclmulqdq {
                push("pclmulqdq")?;
            }
            if self.avx2 {
                push("avx2")?;
            }
            if self.sha_ni {
                push("sha-ni")?;
            }
            f.write_str(")")
        } else {
            f.write_str("aarch64(")?;
            let mut first = true;
            let mut push = |name: &str| -> fmt::Result {
                if !first {
                    f.write_str("+")?;
                }
                first = false;
                f.write_str(name)
            };
            if self.arm_aes {
                push("aes")?;
            }
            if self.arm_pmull {
                push("pmull")?;
            }
            if self.arm_sha2 {
                push("sha2")?;
            }
            f.write_str(")")
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;

    use super::*;

    #[test]
    fn x86_cpuid_decoding_gates_avx_on_osxsave_and_xcr0() {
        let ecx_all = (1 << 1) | (1 << 9) | (1 << 19) | (1 << 25) | (1 << 26) | (1 << 28);
        let ebx_all = (1 << 5) | (1 << 29);

        // OSXSAVE not set -> AVX/AVX2 must stay disabled even if CPUID advertises them.
        let no_os = CryptoFeatures::from_x86_cpuid(ecx_all, ebx_all, 0b111);
        assert!(no_os.has_hw_aes_gcm());
        assert!(no_os.has_hw_sha256());
        assert!(!no_os.avx);
        assert!(!no_os.avx2);
        assert_eq!(format!("{no_os}"), "x86_64(aes-ni+pclmulqdq+sha-ni)");

        // OSXSAVE set, XCR0 enables SSE+AVX -> AVX and AVX2 enabled.
        let with_os = CryptoFeatures::from_x86_cpuid(ecx_all | (1 << 27), ebx_all, 0b111);
        assert!(with_os.has_hw_aes_gcm());
        assert!(with_os.has_hw_sha256());
        assert!(with_os.avx);
        assert!(with_os.avx2);
        assert_eq!(format!("{with_os}"), "x86_64(aes-ni+pclmulqdq+avx2+sha-ni)");

        // XCR0 missing AVX bit (only x87+SSE = 0b011) -> AVX/AVX2 gated off.
        let sse_only = CryptoFeatures::from_x86_cpuid(ecx_all | (1 << 27), ebx_all, 0b011);
        assert!(!sse_only.avx);
        assert!(!sse_only.avx2);
        assert!(sse_only.has_hw_aes_gcm());
    }

    #[test]
    fn aarch64_isar0_decoding_handles_aes_pmull_and_sha2() {
        let none = CryptoFeatures::from_aarch64_isar0(0);
        assert!(!none.any());
        assert_eq!(format!("{none}"), "soft");

        let aes_only = CryptoFeatures::from_aarch64_isar0(1 << 4);
        assert!(aes_only.arm_aes);
        assert!(!aes_only.arm_pmull);
        assert!(!aes_only.has_hw_aes_gcm());

        let full = CryptoFeatures::from_aarch64_isar0((2 << 4) | (1 << 12));
        assert!(full.arm_aes);
        assert!(full.arm_pmull);
        assert!(full.arm_sha2);
        assert!(full.has_hw_aes_gcm());
        assert!(full.has_hw_sha256());
        assert_eq!(format!("{full}"), "aarch64(aes+pmull+sha2)");
    }
}
