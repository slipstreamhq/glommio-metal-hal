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
