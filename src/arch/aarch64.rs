//! Bare-metal `aarch64` hardware primitives: Generic Timer (`CNTVCT_EL0` /
//! `CNTFRQ_EL0`), per-CPU `TPIDR_EL1`, `WFI`/`WFE`/`SEV`, PSCI `CPU_ON`, and
//! PL011 UART.

use core::{arch::asm, fmt, ptr};

use crate::{
    addr::VirtAddr,
    tsc::{TickSource, TscCalibration},
};

/// PSCI 64-bit `CPU_ON` function identifier (`0xC400_0003`).
pub const PSCI_CPU_ON_64: u64 = 0xC400_0003;

/// Reads the virtual counter (`CNTVCT_EL0`).
#[inline(always)]
pub fn cntvct_el0() -> u64 {
    let val: u64;
    // SAFETY: `CNTVCT_EL0` is a read-only architectural counter register.
    unsafe {
        asm!("mrs {}, cntvct_el0", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads the counter frequency in Hz (`CNTFRQ_EL0`).
#[inline(always)]
pub fn cntfrq_el0() -> u64 {
    let val: u64;
    // SAFETY: `CNTFRQ_EL0` is a read-only architectural frequency register.
    unsafe {
        asm!("mrs {}, cntfrq_el0", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Calibrates a [`TscCalibration`] directly from `CNTFRQ_EL0`.
#[inline]
pub fn calibrate_generic_timer() -> Option<TscCalibration> {
    TscCalibration::from_hz(cntfrq_el0())
}

/// Zero-sized [`TickSource`] backed by `CNTVCT_EL0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CntvctSource;

impl TickSource for CntvctSource {
    #[inline(always)]
    fn read_ticks(&self) -> u64 {
        cntvct_el0()
    }
}

/// Reads `TPIDR_EL1` (used to store the pinned [`PerCpuBlock`](crate::per_cpu::PerCpuBlock)
/// pointer on bare-metal aarch64).
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_tpidr_el1() -> usize {
    let val: usize;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, tpidr_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes `TPIDR_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher with a valid pinned
/// [`PerCpuBlock`](crate::per_cpu::PerCpuBlock) pointer.
#[inline(always)]
pub unsafe fn write_tpidr_el1(val: usize) {
    // SAFETY: Caller guarantees EL1+ and valid pinned pointer.
    unsafe {
        asm!("msr tpidr_el1, {}", in(reg) val, options(nomem, nostack, preserves_flags));
    }
}

/// Waits for an interrupt (`WFI`).
#[inline(always)]
pub fn wfi() {
    // SAFETY: `wfi` is an architectural low-power wait hint.
    unsafe { asm!("wfi", options(nomem, nostack, preserves_flags)) }
}

/// Waits for an event (`WFE`).
#[inline(always)]
pub fn wfe() {
    // SAFETY: `wfe` is an architectural low-power wait hint.
    unsafe { asm!("wfe", options(nomem, nostack, preserves_flags)) }
}

/// Broadcasts a wakeup event to cores parked in `WFE` (`SEV`).
#[inline(always)]
pub fn sev() {
    // SAFETY: `sev` is an architectural event broadcast hint.
    unsafe { asm!("sev", options(nomem, nostack, preserves_flags)) }
}

/// Masks IRQs (`DAIFSet #2`).
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn disable_interrupts() {
    // SAFETY: Caller guarantees EL1+.
    unsafe { asm!("msr daifset, #2", options(nomem, nostack)) }
}

/// Unmasks IRQs (`DAIFClr #2`).
///
/// # Safety
///
/// Must execute at EL1 or higher with a valid exception vector table (`VBAR_EL1`).
#[inline(always)]
pub unsafe fn enable_interrupts() {
    // SAFETY: Caller guarantees EL1+ and valid vector table.
    unsafe { asm!("msr daifclr, #2", options(nomem, nostack)) }
}

/// Invokes PSCI `CPU_ON` via `HVC #0` (standard under KVM/QEMU/cloud guests) to
/// start a secondary core at physical `entry_phys`.
///
/// # Safety
///
/// `entry_phys` must point to valid secondary-core bootstrap code and PSCI HVC
/// conduit must be enabled by firmware/hypervisor.
pub unsafe fn psci_cpu_on_hvc(target_mpidr: u64, entry_phys: u64, context_id: u64) -> i64 {
    let ret: i64;
    // SAFETY: Caller guarantees valid PSCI HVC conduit and bootstrap code.
    unsafe {
        asm!(
            "hvc #0",
            inout("x0") PSCI_CPU_ON_64 => ret,
            in("x1") target_mpidr,
            in("x2") entry_phys,
            in("x3") context_id,
            options(nostack),
        );
    }
    ret
}

/// Minimal PL011 MMIO UART driver for bare-metal `aarch64` serial output.
#[derive(Debug, Clone, Copy)]
pub struct Pl011Uart {
    base: *mut u32,
}

impl Pl011Uart {
    const UARTDR: usize = 0x00 / 4;
    const UARTFR: usize = 0x18 / 4;
    const FR_TXFF: u32 = 1 << 5;

    /// Wraps a mapped PL011 MMIO virtual address.
    ///
    /// # Safety
    ///
    /// `mmio_virt` must be mapped as Device MMIO pointing to a PL011 UART.
    #[inline]
    pub const unsafe fn new(mmio_virt: VirtAddr) -> Self {
        Self {
            base: mmio_virt.as_u64() as *mut u32,
        }
    }

    /// Writes one byte to the PL011 transmit FIFO.
    ///
    /// # Safety
    ///
    /// `self.base` must point to an initialized PL011 UART.
    #[inline]
    pub unsafe fn write_byte(&self, byte: u8) {
        // SAFETY: Volatile MMIO reads/writes to UARTFR and UARTDR.
        unsafe {
            while (ptr::read_volatile(self.base.add(Self::UARTFR)) & Self::FR_TXFF) != 0 {
                core::hint::spin_loop();
            }
            ptr::write_volatile(self.base.add(Self::UARTDR), byte as u32);
        }
    }
}

impl fmt::Write for Pl011Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                // SAFETY: `Pl011Uart` is constructed with a valid PL011 MMIO base.
                unsafe { self.write_byte(b'\r') };
            }
            // SAFETY: `Pl011Uart` is constructed with a valid PL011 MMIO base.
            unsafe { self.write_byte(b) };
        }
        Ok(())
    }
}
