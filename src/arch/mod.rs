//! Architecture-specific bare-metal hardware primitives.
//!
//! All `unsafe` CPU instructions, MSRs, port I/O, and MMIO register accesses
//! are isolated in this module behind explicit `# Safety` contracts.

#[cfg(target_arch = "x86_64")]
pub mod x86_64;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

/// Architecture-independent spin-loop relaxation hint (`PAUSE` on x86_64,
/// `YIELD` on aarch64).
#[inline(always)]
pub fn cpu_relax() {
    core::hint::spin_loop();
}

/// Detects hardware SIMD and cryptography acceleration extensions on the
/// active CPU (`CPUID`/`XGETBV` on `x86_64`, `ID_AA64ISAR0_EL1` on `aarch64`).
#[inline]
pub fn detect_crypto_features() -> crate::crypto_caps::CryptoFeatures {
    #[cfg(target_arch = "x86_64")]
    {
        x86_64::detect_crypto_features()
    }
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::detect_crypto_features()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        crate::crypto_caps::CryptoFeatures::NONE
    }
}
