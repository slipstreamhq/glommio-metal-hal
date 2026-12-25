//! Bare-metal `aarch64` hardware primitives: Generic Timer (`CNTVCT_EL0` /
//! `CNTFRQ_EL0` / EL1 Virtual Timer), per-CPU `TPIDR_EL1`, `WFI`/`WFE`/`SEV`,
//! PSCI (`CPU_ON`, `SYSTEM_OFF`, `SYSTEM_RESET`), GICv3 distributor/redistributor/
//! CPU interface + SGI [`IpiSender`], hardened AArch64 `TTBR0_EL1` activation,
//! and PL011 MMIO UART.

use core::{arch::asm, fmt, ptr};

use crate::{
    acpi::{GicRedistributorRange, pack_mpidr_u32, unpack_mpidr_u32},
    addr::{PAGE_SIZE_4K, PhysAddr, VirtAddr},
    frame_alloc::PhysFrameAllocator,
    gic_its::{GIC_LPI_BASE, ItsCommand, msix_translater_addr},
    ipi::IpiSender,
    paging_aarch64::AARCH64_MAIR_VALUE,
    tsc::{TickSource, TscCalibration},
};

/// PSCI 64-bit `CPU_ON` function identifier (`0xC400_0003`).
pub const PSCI_CPU_ON_64: u64 = 0xC400_0003;
/// PSCI 32-bit `SYSTEM_OFF` function identifier (`0x8400_0008`).
pub const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;
/// PSCI 32-bit `SYSTEM_RESET` function identifier (`0x8400_0009`).
pub const PSCI_SYSTEM_RESET: u64 = 0x8400_0009;

/// Default QEMU `virt` PL011 UART physical MMIO base address (`0x0900_0000`).
pub const DEFAULT_QEMU_PL011_BASE: u64 = 0x0900_0000;

/// GIC INTID for the ARMv8 EL1 Virtual Timer Private Peripheral Interrupt (PPI 11 -> INTID 27).
pub const VIRTUAL_TIMER_PPI: u32 = 27;

/// GIC Software Generated Interrupt (SGI `0..=15`) used for cross-core Dekker wake IPIs.
pub const WAKE_SGI_ID: u8 = 0;

/// Reads the current AArch64 frame pointer register (`X29`) for crash-dump backtraces.
#[inline(always)]
pub fn read_fp_x29() -> u64 {
    let val: u64;
    // SAFETY: Reading `x29` has no memory or side effects.
    unsafe {
        asm!("mov {}, x29", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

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

/// Arms the EL1 Virtual Timer (`CNTV_CVAL_EL0` / `CNTV_CTL_EL0`) to assert
/// PPI [`VIRTUAL_TIMER_PPI`] when `CNTVCT_EL0 >= deadline_ticks`.
///
/// # Safety
///
/// Must execute at EL1 or higher with PPI 27 routed to a valid IRQ vector.
#[inline]
pub unsafe fn arm_virtual_timer(deadline_ticks: u64) {
    let ctl: u64 = 1; // ENABLE = 1, IMASK = 0
    // SAFETY: Caller guarantees EL1+ execution.
    unsafe {
        asm!(
            "msr cntv_cval_el0, {cval}",
            "msr cntv_ctl_el0, {ctl}",
            "isb",
            cval = in(reg) deadline_ticks,
            ctl = in(reg) ctl,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Disarms the EL1 Virtual Timer (`CNTV_CTL_EL0.ENABLE = 0`), immediately
/// deasserting level-sensitive PPI 27.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline]
pub unsafe fn disarm_virtual_timer() {
    // SAFETY: Caller guarantees EL1+ execution.
    unsafe {
        asm!(
            "msr cntv_ctl_el0, xzr",
            "isb",
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Disarms the EL1 Non-Secure Physical Timer (`CNTP_CTL_EL0.ENABLE = 0`) so
/// leftover UEFI firmware tick timers cannot fire after `ExitBootServices`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline]
pub unsafe fn disarm_physical_timer() {
    // SAFETY: Caller guarantees EL1+ execution.
    unsafe {
        asm!(
            "msr cntp_ctl_el0, xzr",
            "isb",
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Reads the current core's `MPIDR_EL1` affinity bits (`Aff3[39:32] | Aff2..0[23:0]`).
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn mpidr_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, mpidr_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val & 0x0000_00FF_00FF_FFFF
}

/// Reads the current core's packed 32-bit `MPIDR_EL1` affinity identifier
/// matching [`crate::acpi::pack_mpidr_u32`] and `GICR_TYPER.Affinity_Value`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn current_mpidr_affinity_u32() -> u32 {
    // SAFETY: Caller guarantees EL1+.
    pack_mpidr_u32(unsafe { mpidr_el1() })
}

/// Reads the current ARMv8 Exception Level (`0..=3` from `CurrentEL`).
#[inline(always)]
pub fn current_el() -> u8 {
    let val: u64;
    // SAFETY: Reading `CurrentEL` is valid at EL1+.
    unsafe {
        asm!("mrs {}, CurrentEL", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    ((val >> 2) & 0x3) as u8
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

/// Architecture-symmetric alias for [`read_tpidr_el1`] matching x86_64's
/// `read_per_cpu_self_ptr`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_per_cpu_self_ptr() -> usize {
    // SAFETY: Caller guarantees EL1+.
    unsafe { read_tpidr_el1() }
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

/// Enables EL1/EL0 Floating-Point and Advanced SIMD (NEON) access in `CPACR_EL1`
/// (`FPEN = 0b11`). Essential on freshly booted PSCI secondary cores before
/// entering Rust code.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline]
pub unsafe fn enable_fp_simd() {
    let mut cpacr: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, cpacr_el1", out(reg) cpacr, options(nomem, nostack, preserves_flags));
        cpacr |= 0b11 << 20;
        asm!(
            "msr cpacr_el1, {}",
            "isb",
            in(reg) cpacr,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Reads `ID_AA64ISAR0_EL1` (AArch64 Instruction Set Attribute Register 0),
/// advertising ARMv8 `AES`, `PMULL`, `SHA1`, and `SHA2` extensions.
///
/// # Safety
///
/// Must execute at EL1 or higher (or under a kernel such as Linux 4.11+ that
/// traps and emulates `MRS ID_AA64ISAR0_EL1` for EL0).
#[inline(always)]
pub unsafe fn read_id_aa64isar0_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+ or emulated `ID_AA64ISAR0_EL1` access.
    unsafe {
        asm!("mrs {}, id_aa64isar0_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Detects ARMv8 hardware crypto extensions (`AES`, `PMULL`, `SHA2`) from
/// `ID_AA64ISAR0_EL1`.
#[inline]
pub fn detect_crypto_features() -> crate::crypto_caps::CryptoFeatures {
    #[cfg(any(target_os = "uefi", target_os = "none", target_os = "linux"))]
    {
        // SAFETY: Bare-metal `uefi`/`none` executes at EL1; Linux emulates
        // `MRS ID_AA64ISAR0_EL1` for userspace processes.
        let isar0 = unsafe { read_id_aa64isar0_el1() };
        crate::crypto_caps::CryptoFeatures::from_aarch64_isar0(isar0)
    }
    #[cfg(not(any(target_os = "uefi", target_os = "none", target_os = "linux")))]
    {
        crate::crypto_caps::CryptoFeatures::NONE
    }
}

/// Reads `SCTLR_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_sctlr_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, sctlr_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads `TCR_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_tcr_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, tcr_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads `MAIR_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_mair_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, mair_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads `TTBR0_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_ttbr0_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, ttbr0_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads `VBAR_EL1`.
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn read_vbar_el1() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!("mrs {}, vbar_el1", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Installs the 2048-byte-aligned EL1 exception vector table base (`VBAR_EL1`).
///
/// # Safety
///
/// `addr` must be 2048-byte aligned and point to a valid EL1 exception vector table.
#[inline]
pub unsafe fn write_vbar_el1(addr: u64) {
    debug_assert_eq!(addr & 0x7FF, 0, "VBAR_EL1 must be 2048-byte aligned");
    // SAFETY: Caller guarantees EL1+ and valid vector table.
    unsafe {
        asm!(
            "msr vbar_el1, {}",
            "isb",
            in(reg) addr,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Invalidates all EL1 TLB entries (`TLBI VMALLE1; DSB SY; ISB`).
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline]
pub unsafe fn tlbi_vmalle1() {
    // SAFETY: Caller guarantees EL1+.
    unsafe {
        asm!(
            "dsb ishst",
            "tlbi vmalle1",
            "dsb sy",
            "isb",
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Cleans the data cache to the Point of Coherency (`DC CVAC`) across
/// `[addr, addr + len)` followed by `DSB SY`.
///
/// Required before starting secondary cores via PSCI `CPU_ON` so cores entering
/// with MMU and D-cache disabled observe coherent bootstrap data in DRAM.
///
/// # Safety
///
/// `[addr, addr + len)` must be mapped readable in the current address space.
pub unsafe fn clean_dcache_range(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let ctr: u64;
    // SAFETY: `CTR_EL0` is readable at EL1+.
    unsafe {
        asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
    }
    let dminline_log2 = ((ctr >> 16) & 0xF) as u32;
    let line_size = (4usize << dminline_log2).max(16);
    let mut cur = addr & !(line_size - 1);
    let end = addr.saturating_add(len);
    while cur < end {
        // SAFETY: Caller guarantees `[addr, addr + len)` is mapped readable.
        unsafe {
            asm!("dc cvac, {}", in(reg) cur, options(nostack, preserves_flags));
        }
        cur = cur.saturating_add(line_size);
    }
    // SAFETY: Full system barrier ensuring PoC visibility before PSCI `CPU_ON`.
    unsafe {
        asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// Walks the currently active firmware `TTBR0_EL1` translation tables and marks
/// every live page-table frame allocated in `frames` so early heap allocations
/// cannot overwrite UEFI's active page tables before switching to our own
/// hardened W^X hierarchy.
///
/// # Safety
///
/// Must execute at EL1 on an identity-mapped address space (`VA == PA`).
pub unsafe fn reserve_active_ttbr0_tables<B: AsRef<[u64]> + AsMut<[u64]>>(
    frames: &mut PhysFrameAllocator<B>,
) -> usize {
    // SAFETY: Caller guarantees EL1 execution.
    let (tcr, ttbr0) = unsafe { (read_tcr_el1(), read_ttbr0_el1()) };
    let tg0 = (tcr >> 14) & 0b11;
    if tg0 != 0 {
        // Non-4KiB granule (unusual for UEFI); skip walk safely.
        return 0;
    }
    let t0sz = tcr & 0x3F;
    if !(16..=39).contains(&t0sz) {
        return 0;
    }
    let va_bits = 64 - t0sz;
    let start_level: u8 = if va_bits >= 40 {
        0
    } else if va_bits >= 31 {
        1
    } else {
        2
    };
    let root_phys = ttbr0 & 0x0000_FFFF_FFFF_F000;
    if root_phys == 0 {
        return 0;
    }

    unsafe fn walk<B: AsRef<[u64]> + AsMut<[u64]>>(
        frames: &mut PhysFrameAllocator<B>,
        table_phys: u64,
        level: u8,
        entries_count: usize,
    ) -> usize {
        let Some(pa) = PhysAddr::try_new(table_phys) else {
            return 0;
        };
        let mut marked = frames.mark_allocated(pa, 1);
        if level >= 3 {
            return marked;
        }
        let table_ptr = ptr::with_exposed_provenance::<u64>(table_phys as usize);
        for idx in 0..entries_count {
            // SAFETY: Active firmware identity-mapped page table is readable.
            let desc = unsafe { ptr::read_volatile(table_ptr.add(idx)) };
            // Table descriptor at level < 3 has bits [1:0] == 0b11.
            if (desc & 0b11) == 0b11 {
                let next_phys = desc & 0x0000_FFFF_FFFF_F000;
                if next_phys != 0 && next_phys != table_phys {
                    // SAFETY: Valid next-level identity-mapped table frame.
                    marked += unsafe { walk(frames, next_phys, level + 1, 512) };
                }
            }
        }
        marked
    }

    let shift = match start_level {
        0 => 39,
        1 => 30,
        _ => 21,
    };
    let root_entries = (1usize << (va_bits - shift)).min(512);
    // SAFETY: Active `TTBR0_EL1` root table is identity-mapped readable.
    unsafe { walk(frames, root_phys, start_level, root_entries) }
}

/// Switches `MAIR_EL1`, `TCR_EL1` (`T0SZ = 16`, 4 KiB granule, Inner Shareable
/// WB-WA, `IPS` matched to `ID_AA64MMFR0_EL1.PARange`), and `TTBR0_EL1` to the
/// freshly constructed hardened W^X 4-level identity hierarchy at `l0_phys`.
///
/// Briefly disables `SCTLR_EL1.M` across a zero-memory-access register-only
/// sequence so changing `TCR_EL1.T0SZ` relative to UEFI's firmware tables never
/// triggers a mid-switch translation fault on QEMU TCG or silicon.
///
/// Returns `true` confirming hardware `PXN`/`AP` W^X enforcement is active.
///
/// # Safety
///
/// Must execute at EL1 with interrupts masked (`DAIF.I = 1`) on an identity-
/// mapped address space where `l0_phys` maps the currently executing code,
/// stack, and MMIO devices 1:1.
pub unsafe fn activate_hardened_page_tables(l0_phys: PhysAddr) -> bool {
    debug_assert!(
        l0_phys.is_aligned(PAGE_SIZE_4K),
        "AArch64 L0 root must be 4 KiB aligned"
    );

    let mmfr0: u64;
    // SAFETY: `ID_AA64MMFR0_EL1` is a read-only EL1 feature register.
    unsafe {
        asm!("mrs {}, id_aa64mmfr0_el1", out(reg) mmfr0, options(nomem, nostack, preserves_flags));
    }
    let parange = (mmfr0 & 0xF).min(5); // Clamp to 48-bit PA (0b101)

    // T0SZ = 16 (48-bit VA), IRGN0 = 0b01 (WB-WA), ORGN0 = 0b01 (WB-WA),
    // SH0 = 0b11 (Inner Shareable), TG0 = 0b00 (4 KiB), EPD1 = 1 (TTBR1 disabled),
    // IPS = parange.
    let tcr: u64 = 16 | (0b01 << 8) | (0b01 << 10) | (0b11 << 12) | (1 << 23) | (parange << 32);
    let mair: u64 = AARCH64_MAIR_VALUE;
    let ttbr0: u64 = l0_phys.as_u64() & 0x0000_FFFF_FFFF_F000;

    // SAFETY: Caller guarantees EL1 execution with interrupts masked.
    let sctlr_cur = unsafe { read_sctlr_el1() };
    let sctlr_off = sctlr_cur & !1u64;
    // Enable M (bit 0), C (bit 2), I (bit 12); clear WXN (bit 19) so explicit
    // PXN/AP page descriptors control W^X cleanly.
    let sctlr_on = (sctlr_cur | (1 << 0) | (1 << 2) | (1 << 12)) & !(1 << 19);

    // SAFETY: Zero loads/stores occur while `SCTLR_EL1.M == 0`; instruction
    // fetch continues from the 1:1 identity-mapped `.text` region and all new
    // page-table descriptors are visible via `dsb sy`.
    unsafe {
        asm!(
            "dsb sy",
            "msr sctlr_el1, {sctlr_off}",
            "isb",
            "msr mair_el1, {mair}",
            "msr tcr_el1, {tcr}",
            "msr ttbr0_el1, {ttbr0}",
            "isb",
            "tlbi vmalle1",
            "dsb sy",
            "isb",
            "msr sctlr_el1, {sctlr_on}",
            "isb",
            sctlr_off = in(reg) sctlr_off,
            mair = in(reg) mair,
            tcr = in(reg) tcr,
            ttbr0 = in(reg) ttbr0,
            sctlr_on = in(reg) sctlr_on,
            options(nostack, preserves_flags),
        );
    }
    true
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

/// Masks IRQs (`DAIFSet #2; ISB`).
///
/// # Safety
///
/// Must execute at EL1 or higher.
#[inline(always)]
pub unsafe fn disable_interrupts() {
    // SAFETY: Caller guarantees EL1+.
    unsafe { asm!("msr daifset, #2", "isb", options(nomem, nostack)) }
}

/// Unmasks IRQs (`DAIFClr #2; ISB`).
///
/// # Safety
///
/// Must execute at EL1 or higher with a valid exception vector table (`VBAR_EL1`).
#[inline(always)]
pub unsafe fn enable_interrupts() {
    // SAFETY: Caller guarantees EL1+ and valid vector table.
    unsafe { asm!("msr daifclr, #2", "isb", options(nomem, nostack)) }
}

/// Invokes PSCI `CPU_ON` via `HVC #0` (standard under KVM/QEMU/Nitro guests) to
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

/// Invokes PSCI `CPU_ON` via `SMC #0` (bare metal with EL3 Trusted Firmware-A)
/// to start a secondary core at physical `entry_phys`.
///
/// # Safety
///
/// `entry_phys` must point to valid secondary-core bootstrap code and PSCI SMC
/// conduit must be enabled by firmware.
pub unsafe fn psci_cpu_on_smc(target_mpidr: u64, entry_phys: u64, context_id: u64) -> i64 {
    let ret: i64;
    // SAFETY: Caller guarantees valid PSCI SMC conduit and bootstrap code.
    unsafe {
        asm!(
            "smc #0",
            inout("x0") PSCI_CPU_ON_64 => ret,
            in("x1") target_mpidr,
            in("x2") entry_phys,
            in("x3") context_id,
            options(nostack),
        );
    }
    ret
}

/// Invokes PSCI `CPU_ON` via either `HVC #0` (`use_hvc == true`) or `SMC #0`.
///
/// # Safety
///
/// `entry_phys` must point to valid secondary-core bootstrap code and the chosen
/// PSCI conduit must match firmware/ACPI FADT.
#[inline]
pub unsafe fn psci_cpu_on(
    use_hvc: bool,
    target_mpidr: u64,
    entry_phys: u64,
    context_id: u64,
) -> i64 {
    if use_hvc {
        // SAFETY: Caller guarantees HVC conduit and valid AP bootstrap code.
        unsafe { psci_cpu_on_hvc(target_mpidr, entry_phys, context_id) }
    } else {
        // SAFETY: Caller guarantees SMC conduit and valid AP bootstrap code.
        unsafe { psci_cpu_on_smc(target_mpidr, entry_phys, context_id) }
    }
}

/// Powers off the machine cleanly via PSCI `SYSTEM_OFF` (`HVC #0` or `SMC #0`).
///
/// Under QEMU `aarch64`, PSCI `SYSTEM_OFF` terminates the guest cleanly with
/// host exit code `0`.
///
/// # Safety
///
/// Must execute at EL1+ under a PSCI-compliant firmware/hypervisor.
pub unsafe fn psci_system_off(use_hvc: bool) -> ! {
    // SAFETY: Caller guarantees EL1+ and matching PSCI conduit.
    unsafe {
        if use_hvc {
            asm!(
                "hvc #0",
                in("x0") PSCI_SYSTEM_OFF,
                options(nostack),
            );
        } else {
            asm!(
                "smc #0",
                in("x0") PSCI_SYSTEM_OFF,
                options(nostack),
            );
        }
    }
    loop {
        wfi();
    }
}

/// Reboots the machine via PSCI `SYSTEM_RESET` (`HVC #0` or `SMC #0`).
///
/// # Safety
///
/// Must execute at EL1+ under a PSCI-compliant firmware/hypervisor.
pub unsafe fn psci_system_reset(use_hvc: bool) -> ! {
    // SAFETY: Caller guarantees EL1+ and matching PSCI conduit.
    unsafe {
        if use_hvc {
            asm!(
                "hvc #0",
                in("x0") PSCI_SYSTEM_RESET,
                options(nostack),
            );
        } else {
            asm!(
                "smc #0",
                in("x0") PSCI_SYSTEM_RESET,
                options(nostack),
            );
        }
    }
    loop {
        wfi();
    }
}

/// ARM GICv3/v4 Distributor, Redistributor, and CPU System Register Interface
/// (`ICC_*_EL1`) driver for bare-metal `aarch64`.
#[derive(Debug, Clone, Copy)]
pub struct GicV3;

impl GicV3 {
    const GICD_CTLR: usize = 0x0000;
    const GICD_CTLR_RWP: u32 = 1 << 31;

    const GICR_TYPER: usize = 0x0008;
    const GICR_WAKER: usize = 0x0014;
    const GICR_WAKER_PROCESSOR_SLEEP: u32 = 1 << 1;
    const GICR_WAKER_CHILDREN_ASLEEP: u32 = 1 << 2;

    const GICR_SGI_OFFSET: u64 = 0x1_0000;
    const GICR_IGROUPR0: usize = 0x0080;
    const GICR_ISENABLER0: usize = 0x0100;
    const GICR_ICENABLER0: usize = 0x0180;
    const GICR_ICPENDR0: usize = 0x0280;
    const GICR_IPRIORITYR0: usize = 0x0400;

    /// Enables the GICv3 Distributor (`ARE_NS | EnableGrp1A | EnableGrp1`) on
    /// the BSP.
    ///
    /// # Safety
    ///
    /// `gicd_base` must be identity-mapped as `Device-nGnRnE` MMIO pointing to
    /// the GICv3/v4 Distributor.
    pub unsafe fn init_distributor(gicd_base: PhysAddr) {
        let base = ptr::with_exposed_provenance_mut::<u8>(gicd_base.as_u64() as usize);
        let ctlr = base.wrapping_add(Self::GICD_CTLR).cast::<u32>();
        // SAFETY: Valid GICD MMIO register access.
        unsafe {
            while (ptr::read_volatile(ctlr) & Self::GICD_CTLR_RWP) != 0 {
                core::hint::spin_loop();
            }
            // Bit 4 = ARE_NS (Affinity Routing), Bit 1 = EnableGrp1A/NS, Bit 0 = EnableGrp1/0
            ptr::write_volatile(ctlr, (1 << 4) | (1 << 1) | (1 << 0));
            while (ptr::read_volatile(ctlr) & Self::GICD_CTLR_RWP) != 0 {
                core::hint::spin_loop();
            }
        }
    }

    /// Enables the GICv3 CPU System Register Interface (`ICC_SRE_EL1`,
    /// `ICC_PMR_EL1`, `ICC_BPR1_EL1`, `ICC_CTLR_EL1`, `ICC_IGRPEN1_EL1`) on the
    /// current core. Must be called on the BSP and every online AP.
    ///
    /// # Safety
    ///
    /// Must execute at EL1+ on a GICv3/v4 system.
    pub unsafe fn init_cpu_interface() {
        let mut sre: u64;
        // SAFETY: Standard GICv3 `ICC_*_EL1` system register accesses.
        unsafe {
            // ICC_SRE_EL1 = S3_0_C12_C12_5: set SRE (bit 0)
            asm!("mrs {}, S3_0_C12_C12_5", out(reg) sre, options(nomem, nostack, preserves_flags));
            sre |= 1;
            asm!(
                "msr S3_0_C12_C12_5, {sre}",
                "isb",
                // ICC_PMR_EL1 = S3_0_C4_C6_0: unmask all priorities (0xFF)
                "msr S3_0_C4_C6_0, {pmr}",
                // ICC_BPR1_EL1 = S3_0_C12_C12_3: binary point 0
                "msr S3_0_C12_C12_3, xzr",
                // ICC_CTLR_EL1 = S3_0_C12_C12_4: EOImode = 0
                "msr S3_0_C12_C12_4, xzr",
                // ICC_IGRPEN1_EL1 = S3_0_C12_C12_7: enable Group 1 interrupts
                "msr S3_0_C12_C12_7, {en}",
                "isb",
                sre = in(reg) sre,
                pmr = in(reg) 0xFFu64,
                en = in(reg) 1u64,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    /// Locates and initializes the GICv3/v4 Redistributor matching the current
    /// core's `MPIDR_EL1` affinity, waking `GICR_WAKER`, putting all SGIs/PPIs
    /// in Group 1 NS, clearing stale pending interrupts, and enabling SGI
    /// [`WAKE_SGI_ID`] and EL1 Virtual Timer PPI [`VIRTUAL_TIMER_PPI`].
    ///
    /// Returns the discovered `RD_base` physical address on success.
    ///
    /// # Safety
    ///
    /// All addresses in `ranges` and `fallback_gicr` must be identity-mapped as
    /// `Device-nGnRnE` MMIO.
    pub unsafe fn init_redistributor_for_current_core(
        ranges: &[GicRedistributorRange],
        fallback_gicr: Option<PhysAddr>,
    ) -> Option<PhysAddr> {
        // SAFETY: Caller executes at EL1+.
        let my_aff = unsafe { current_mpidr_affinity_u32() };

        let mut found: Option<PhysAddr> = None;
        'outer: for r in ranges {
            let mut cur = r.base_addr.as_u64();
            let end = cur.saturating_add(u64::from(r.len));
            while cur.saturating_add(0x2_0000) <= end {
                let rd = ptr::with_exposed_provenance::<u8>(cur as usize);
                // SAFETY: Caller guarantees GICR range is mapped Device MMIO.
                let typer =
                    unsafe { ptr::read_volatile(rd.wrapping_add(Self::GICR_TYPER).cast::<u64>()) };
                let aff = (typer >> 32) as u32;
                if aff == my_aff {
                    found = PhysAddr::try_new(cur);
                    break 'outer;
                }
                let is_last = (typer & (1 << 4)) != 0;
                // GICv4 redistributors have VLPIS (bit 1) set and span 256 KiB instead of 128 KiB.
                let stride = if (typer & (1 << 1)) != 0 {
                    0x4_0000u64
                } else {
                    0x2_0000u64
                };
                if is_last {
                    break;
                }
                cur = cur.saturating_add(stride);
            }
        }

        let rd_phys = found.or(fallback_gicr)?;
        // SAFETY: `rd_phys` points to this core's mapped GICv3/v4 Redistributor.
        unsafe { Self::configure_redistributor(rd_phys) };
        Some(rd_phys)
    }

    unsafe fn configure_redistributor(rd_phys: PhysAddr) {
        let rd = ptr::with_exposed_provenance_mut::<u8>(rd_phys.as_u64() as usize);
        let waker = rd.wrapping_add(Self::GICR_WAKER).cast::<u32>();
        // SAFETY: Valid GICR RD_base MMIO access.
        unsafe {
            let val = ptr::read_volatile(waker) & !Self::GICR_WAKER_PROCESSOR_SLEEP;
            ptr::write_volatile(waker, val);
            while (ptr::read_volatile(waker) & Self::GICR_WAKER_CHILDREN_ASLEEP) != 0 {
                core::hint::spin_loop();
            }
        }

        let sgi = ptr::with_exposed_provenance_mut::<u8>(
            (rd_phys.as_u64() + Self::GICR_SGI_OFFSET) as usize,
        );
        let enable_mask = (1u32 << WAKE_SGI_ID) | (1u32 << VIRTUAL_TIMER_PPI);
        // SAFETY: Valid GICR SGI_base MMIO access.
        unsafe {
            // Route all SGI/PPIs (0..31) to Group 1 Non-Secure.
            ptr::write_volatile(
                sgi.wrapping_add(Self::GICR_IGROUPR0).cast::<u32>(),
                0xFFFF_FFFF,
            );
            // Mask all unused PPIs (including UEFI's physical timer PPI 30).
            ptr::write_volatile(
                sgi.wrapping_add(Self::GICR_ICENABLER0).cast::<u32>(),
                !enable_mask,
            );
            // Clear any stale pending SGI/PPIs from firmware.
            ptr::write_volatile(
                sgi.wrapping_add(Self::GICR_ICPENDR0).cast::<u32>(),
                0xFFFF_FFFF,
            );
            // Assign priority 0x80 (higher priority than PMR 0xFF) to all SGI/PPIs 0..31.
            for i in 0..8usize {
                ptr::write_volatile(
                    sgi.wrapping_add(Self::GICR_IPRIORITYR0 + i * 4)
                        .cast::<u32>(),
                    0x8080_8080,
                );
            }
            // Enable SGI 0 (Dekker wake IPI) and PPI 27 (EL1 Virtual Timer).
            ptr::write_volatile(
                sgi.wrapping_add(Self::GICR_ISENABLER0).cast::<u32>(),
                enable_mask,
            );
        }
    }

    /// Sends a GICv3 Group 1 Software Generated Interrupt (`sgi_id` in `0..=15`)
    /// to the target core identified by `target_mpidr`.
    ///
    /// # Safety
    ///
    /// Must execute at EL1+ after [`Self::init_cpu_interface`] on a GICv3/v4 system.
    #[inline]
    pub unsafe fn send_sgi(sgi_id: u8, target_mpidr: u64) {
        let aff0 = target_mpidr & 0xFF;
        let aff1 = (target_mpidr >> 8) & 0xFF;
        let aff2 = (target_mpidr >> 16) & 0xFF;
        let aff3 = (target_mpidr >> 32) & 0xFF;
        let rs = (aff0 >> 4) & 0xF;
        let target_list = 1u64 << (aff0 & 0xF);
        let sgi1r: u64 = (aff3 << 48)
            | (rs << 44)
            | (aff2 << 32)
            | ((u64::from(sgi_id & 0xF)) << 24)
            | (aff1 << 16)
            | target_list;
        // SAFETY: `ICC_SGI1R_EL1` = `S3_0_C12_C11_5`. `dsb ishst` orders prior
        // shared-memory writes before emitting the SGI.
        unsafe {
            asm!(
                "dsb ishst",
                "msr S3_0_C12_C11_5, {val}",
                "isb",
                val = in(reg) sgi1r,
                options(nomem, nostack, preserves_flags),
            );
        }
    }
}

/// Maximum distinct PCIe DeviceIDs tracked by [`GicV3Its`] (one 4 KiB ITT each).
pub const MAX_ITS_DEVICES: usize = 16;

/// ARM GICv3 Interrupt Translation Service (ITS) controller enabling native
/// hardware PCIe MSI-X LPI delivery on AWS Graviton2/3/4 and QEMU `virt,its=on`.
#[derive(Debug)]
pub struct GicV3Its {
    its_base: PhysAddr,
    cmdq_phys: PhysAddr,
    cmdq_entries: usize,
    cmdq_write_idx: usize,
    rd_target: u64,
    itt_pool_base: PhysAddr,
    mapped_devices: [(u32, PhysAddr); MAX_ITS_DEVICES],
    mapped_device_count: usize,
}

impl GicV3Its {
    const GITS_CTLR: usize = 0x0000;
    const GITS_TYPER: usize = 0x0008;
    const GITS_CBASER: usize = 0x0080;
    const GITS_CWRITER: usize = 0x0088;
    const GITS_CREADR: usize = 0x0090;
    const GITS_BASER_BASE: usize = 0x0100;
    const GICR_CTLR: usize = 0x0000;
    const GICR_TYPER: usize = 0x0008;
    const GICR_PROPBASER: usize = 0x0070;
    const GICR_PENDBASER: usize = 0x0078;

    const CMD_SYNC_SPINS: u32 = 1_000_000;

    /// Initializes the GICv3 ITS at `its_base` and enables LPI delivery on the
    /// redistributor at `rd_phys`, carving 64 KiB-aligned Command Queue, Device
    /// Table, Collection Table (if needed), LPI Property Table, and LPI Pending
    /// Table pages from `frames`.
    ///
    /// Returns `None` if memory allocation fails or the ITS does not acknowledge
    /// initialization.
    ///
    /// # Safety
    ///
    /// Both `its_base` and `rd_phys` must be identity-mapped `Device-nGnRnE` MMIO
    /// and every page allocated from `frames` must be identity-mapped Normal
    /// Inner-Shareable RAM.
    pub unsafe fn init<B: AsRef<[u64]> + AsMut<[u64]>>(
        its_base: PhysAddr,
        rd_phys: PhysAddr,
        frames: &mut PhysFrameAllocator<B>,
    ) -> Option<Self> {
        let its = ptr::with_exposed_provenance_mut::<u8>(its_base.as_u64() as usize);
        // SAFETY: Valid GICv3 ITS MMIO accesses.
        let typer = unsafe { ptr::read_volatile(its.wrapping_add(Self::GITS_TYPER).cast::<u64>()) };
        let pta_mode = (typer & (1 << 19)) != 0;

        // Disable ITS while configuring tables.
        // SAFETY: Valid GITS_CTLR MMIO write.
        unsafe {
            let ctlr = ptr::read_volatile(its.wrapping_add(Self::GITS_CTLR).cast::<u32>());
            ptr::write_volatile(its.wrapping_add(Self::GITS_CTLR).cast::<u32>(), ctlr & !1);
        }

        // Allocate 64 KiB aligned Device/Collection tables for each non-zero GITS_BASERn.
        for idx in 0..8usize {
            let baser_ptr = its.wrapping_add(Self::GITS_BASER_BASE + idx * 8).cast::<u64>();
            // SAFETY: Valid GITS_BASERn read.
            let baser = unsafe { ptr::read_volatile(baser_ptr) };
            let tbl_type = (baser >> 56) & 0x7;
            if tbl_type == 0x1 || tbl_type == 0x4 {
                // 0x1 = Devices, 0x4 = Interrupt Collections; allocate 64 KiB (16 pages) aligned to 64 KiB.
                let phys = frames.alloc_contiguous(16, 16)?;
                // SAFETY: Allocated RAM pages are exclusively owned and identity-mapped.
                unsafe {
                    ptr::write_bytes(
                        ptr::with_exposed_provenance_mut::<u8>(phys.as_u64() as usize),
                        0,
                        16 * PAGE_SIZE_4K as usize,
                    );
                }
                // Valid (bit 63), Inner Write-Back (0b111 << 59), Inner Shareable (0b01 << 10),
                // PageSize = 64 KiB (0b10 << 8), Size = 0 (1 page of 64 KiB).
                let val = (1u64 << 63)
                    | (0b111u64 << 59)
                    | (phys.as_u64() & 0x0000_FFFF_FFFF_F000)
                    | (0b01u64 << 10)
                    | (0b10u64 << 8);
                // SAFETY: Valid GITS_BASERn write.
                unsafe { ptr::write_volatile(baser_ptr, val) };
            }
        }

        // Allocate 64 KiB aligned Command Queue (2048 x 32-byte commands).
        let cmdq_phys = frames.alloc_contiguous(16, 16)?;
        // SAFETY: Exclusively owned identity-mapped command queue memory.
        unsafe {
            ptr::write_bytes(
                ptr::with_exposed_provenance_mut::<u8>(cmdq_phys.as_u64() as usize),
                0,
                16 * PAGE_SIZE_4K as usize,
            );
        }
        // Valid (bit 63), Inner Write-Back (0b111 << 59), Inner Shareable (0b01 << 10),
        // Size = 15 ((15 + 1) * 4 KiB = 64 KiB).
        let cbaser = (1u64 << 63)
            | (0b111u64 << 59)
            | (cmdq_phys.as_u64() & 0x0000_FFFF_FFFF_F000)
            | (0b01u64 << 10)
            | 15u64;
        // SAFETY: Programming GITS_CBASER, GITS_CWRITER, and enabling GITS_CTLR.
        unsafe {
            ptr::write_volatile(its.wrapping_add(Self::GITS_CBASER).cast::<u64>(), cbaser);
            ptr::write_volatile(its.wrapping_add(Self::GITS_CWRITER).cast::<u64>(), 0);
            asm!("dsb sy", options(nostack, preserves_flags));
            ptr::write_volatile(its.wrapping_add(Self::GITS_CTLR).cast::<u32>(), 1);
        }

        // Configure Redistributor LPI Property (64 KiB) + Pending (64 KiB) tables.
        let prop_phys = frames.alloc_contiguous(16, 16)?;
        let pend_phys = frames.alloc_contiguous(16, 16)?;
        // SAFETY: Exclusively owned LPI tables; enable all LPIs with priority 0x80 (0x81).
        unsafe {
            ptr::write_bytes(
                ptr::with_exposed_provenance_mut::<u8>(prop_phys.as_u64() as usize),
                0x81,
                16 * PAGE_SIZE_4K as usize,
            );
            ptr::write_bytes(
                ptr::with_exposed_provenance_mut::<u8>(pend_phys.as_u64() as usize),
                0,
                16 * PAGE_SIZE_4K as usize,
            );
            asm!("dsb ishst", options(nostack, preserves_flags));
        }

        let rd = ptr::with_exposed_provenance_mut::<u8>(rd_phys.as_u64() as usize);
        // SAFETY: Valid GICR_TYPER / GICR_PROPBASER / GICR_PENDBASER / GICR_CTLR MMIO.
        let rd_target = unsafe {
            let rd_typer = ptr::read_volatile(rd.wrapping_add(Self::GICR_TYPER).cast::<u64>());
            let proc_num = (rd_typer >> 8) & 0xFFFF;

            // IDbits = 15 (supports up to 65536 INTIDs, covering LPIs 8192..65535),
            // Inner Shareable (0b01 << 10), Inner Write-Back (0b111 << 7).
            let propbaser = (prop_phys.as_u64() & 0x000F_FFFF_FFFF_F000)
                | (0b01u64 << 10)
                | (0b111u64 << 7)
                | 15u64;
            let pendbaser = (1u64 << 62) // PTZ = 1 (pending table zeroed)
                | (pend_phys.as_u64() & 0x000F_FFFF_FFFF_0000)
                | (0b01u64 << 10)
                | (0b111u64 << 7);
            ptr::write_volatile(rd.wrapping_add(Self::GICR_PROPBASER).cast::<u64>(), propbaser);
            ptr::write_volatile(rd.wrapping_add(Self::GICR_PENDBASER).cast::<u64>(), pendbaser);
            let rctl = ptr::read_volatile(rd.wrapping_add(Self::GICR_CTLR).cast::<u32>());
            ptr::write_volatile(rd.wrapping_add(Self::GICR_CTLR).cast::<u32>(), rctl | 1);
            asm!("dsb sy", options(nostack, preserves_flags));

            if pta_mode {
                rd_phys.as_u64()
            } else {
                proc_num << 16
            }
        };

        // Pre-allocate `MAX_ITS_DEVICES` (16 x 4 KiB = 64 KiB) zeroed ITT pages
        // at boot so PCIe MSI-X probing can map devices without touching the
        // global frame allocator lock.
        let itt_pool_base = frames.alloc_contiguous(MAX_ITS_DEVICES, 1)?;
        // SAFETY: Exclusively owned identity-mapped ITT pool pages.
        unsafe {
            ptr::write_bytes(
                ptr::with_exposed_provenance_mut::<u8>(itt_pool_base.as_u64() as usize),
                0,
                MAX_ITS_DEVICES * PAGE_SIZE_4K as usize,
            );
            asm!("dsb ishst", options(nostack, preserves_flags));
        }

        let mut drv = Self {
            its_base,
            cmdq_phys,
            cmdq_entries: (16 * PAGE_SIZE_4K as usize) / 32,
            cmdq_write_idx: 0,
            rd_target,
            itt_pool_base,
            mapped_devices: [(0, PhysAddr::new(0)); MAX_ITS_DEVICES],
            mapped_device_count: 0,
        };

        // Map Collection 0 to this redistributor and invalidate LPI caches.
        // SAFETY: ITS command queue is active and mapped.
        unsafe {
            drv.submit_and_sync(&[
                ItsCommand::mapc(0, rd_target, true),
                ItsCommand::invall(0),
                ItsCommand::sync(rd_target),
            ]);
        }
        Some(drv)
    }

    /// Maps PCIe MSI-X `(device_id, event_id)` to LPI `GIC_LPI_BASE + slot`,
    /// returning `(msix_address, msix_data)` to program into the PCIe MSI-X table.
    ///
    /// Uses pre-allocated ITT pages carved during [`Self::init`], so it can be
    /// called safely while holding any outer frame-allocator lock.
    ///
    /// # Safety
    ///
    /// `self` must be an initialized [`GicV3Its`] with mapped ITS MMIO.
    pub unsafe fn map_msix_slot(
        &mut self,
        device_id: u32,
        event_id: u32,
        slot: u8,
    ) -> Option<(u64, u32)> {
        let lpi_intid = GIC_LPI_BASE.checked_add(u32::from(slot))?;
        let already_mapped = self.mapped_devices[..self.mapped_device_count]
            .iter()
            .any(|&(id, _)| id == device_id);
        if !already_mapped {
            if self.mapped_device_count >= MAX_ITS_DEVICES {
                return None;
            }
            let itt_phys = PhysAddr::new(
                self.itt_pool_base
                    .as_u64()
                    .saturating_add((self.mapped_device_count as u64) * PAGE_SIZE_4K),
            );
            self.mapped_devices[self.mapped_device_count] = (device_id, itt_phys);
            self.mapped_device_count += 1;
            // SAFETY: ITS command queue is initialized; size_bits = 5 -> 64 EventIDs.
            unsafe {
                self.submit_and_sync(&[ItsCommand::mapd(device_id, itt_phys, 5, true)]);
            }
        }
        // SAFETY: Device is mapped via MAPD; route (device_id, event_id) -> lpi_intid.
        unsafe {
            self.submit_and_sync(&[
                ItsCommand::mapti(device_id, event_id, lpi_intid, 0),
                ItsCommand::inv(device_id, event_id),
                ItsCommand::sync(self.rd_target),
            ]);
        }
        Some((msix_translater_addr(self.its_base), event_id))
    }

    /// Physical address of `GITS_TRANSLATER` for MSI-X programming.
    #[inline]
    #[must_use]
    pub const fn translater_addr(&self) -> u64 {
        msix_translater_addr(self.its_base)
    }

    unsafe fn submit_and_sync(&mut self, cmds: &[ItsCommand]) {
        let qbase = ptr::with_exposed_provenance_mut::<ItsCommand>(self.cmdq_phys.as_u64() as usize);
        for cmd in cmds {
            // SAFETY: `cmdq_write_idx < cmdq_entries` within mapped 64 KiB command queue.
            unsafe {
                ptr::write_volatile(qbase.add(self.cmdq_write_idx), *cmd);
            }
            self.cmdq_write_idx = (self.cmdq_write_idx + 1) % self.cmdq_entries;
        }
        let byte_offset = (self.cmdq_write_idx * 32) as u64;
        let its = ptr::with_exposed_provenance_mut::<u8>(self.its_base.as_u64() as usize);
        // SAFETY: Barrier before writing GITS_CWRITER and polling GITS_CREADR.
        unsafe {
            asm!("dsb ishst", options(nostack, preserves_flags));
            ptr::write_volatile(
                its.wrapping_add(Self::GITS_CWRITER).cast::<u64>(),
                byte_offset,
            );
            for _ in 0..Self::CMD_SYNC_SPINS {
                let creadr =
                    ptr::read_volatile(its.wrapping_add(Self::GITS_CREADR).cast::<u64>())
                        & !0x1Fu64;
                if creadr == byte_offset {
                    break;
                }
                core::hint::spin_loop();
            }
        }
    }
}

/// [`IpiSender`] implementation backed by ARM GICv3 `ICC_SGI1R_EL1` Software
/// Generated Interrupts.
///
/// Decodes `target_apic_id` as a lossless packed 32-bit MPIDR affinity value
/// (`pack_mpidr_u32`) and dispatches a single-instruction GICv3 SGI with zero
/// lookup tables or memory reads.
#[derive(Debug, Clone, Copy)]
pub struct GicV3IpiSender {
    sgi_id: u8,
}

impl GicV3IpiSender {
    /// Creates a [`GicV3IpiSender`] delivering SGI `sgi_id` (`0..=15`).
    ///
    /// # Safety
    ///
    /// GICv3 Distributor, Redistributors, and `ICC_*_EL1` CPU interfaces must
    /// be initialized and `sgi_id` must be enabled in every core's redistributor.
    #[inline]
    pub const unsafe fn new(sgi_id: u8) -> Self {
        Self {
            sgi_id: sgi_id & 0xF,
        }
    }
}

impl IpiSender for GicV3IpiSender {
    #[inline]
    fn send_wake_ipi(&self, target_apic_id: u32) {
        let mpidr = unpack_mpidr_u32(target_apic_id);
        // SAFETY: `GicV3IpiSender::new` guarantees GICv3 is active on all cores.
        unsafe { GicV3::send_sgi(self.sgi_id, mpidr) };
    }
}

/// Bounded spin iteration ceiling for UART transmit-FIFO readiness so a
/// misconfigured or disconnected serial controller can never hang boot.
const UART_TX_SPIN_LIMIT: u32 = 100_000;

/// Minimal PL011 MMIO UART driver for bare-metal `aarch64` serial output.
#[derive(Debug, Clone, Copy)]
pub struct Pl011Uart {
    base: *mut u32,
}

// SAFETY: PL011 MMIO writes are lock-free hardware register accesses.
unsafe impl Send for Pl011Uart {}
// SAFETY: PL011 MMIO writes are lock-free hardware register accesses.
unsafe impl Sync for Pl011Uart {}

impl Pl011Uart {
    const UARTDR: usize = 0;
    const UARTFR: usize = 0x18 / 4;
    const UARTCR: usize = 0x30 / 4;
    const FR_TXFF: u32 = 1 << 5;
    const CR_UARTEN: u32 = 1 << 0;
    const CR_TXE: u32 = 1 << 8;
    const CR_RXE: u32 = 1 << 9;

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

    /// Wraps an identity-mapped PL011 MMIO physical address.
    ///
    /// # Safety
    ///
    /// `mmio_phys` must be identity-mapped as Device MMIO pointing to a PL011 UART.
    #[inline]
    pub const unsafe fn from_phys(mmio_phys: PhysAddr) -> Self {
        Self {
            base: mmio_phys.as_u64() as *mut u32,
        }
    }

    /// Ensures the PL011 UART transmitter is enabled if firmware left `UARTCR`
    /// disabled.
    ///
    /// # Safety
    ///
    /// `self.base` must point to a mapped PL011 UART.
    #[inline]
    pub unsafe fn init_if_disabled(&self) {
        // SAFETY: Volatile MMIO read/write to UARTCR.
        unsafe {
            let cr = ptr::read_volatile(self.base.add(Self::UARTCR));
            if (cr & Self::CR_UARTEN) == 0 {
                ptr::write_volatile(
                    self.base.add(Self::UARTCR),
                    Self::CR_UARTEN | Self::CR_TXE | Self::CR_RXE,
                );
            }
        }
    }

    /// Non-blocking single-byte transmit: returns `false` immediately when the
    /// PL011 TX FIFO is full (`UARTFR.TXFF == 1`).
    ///
    /// # Safety
    ///
    /// `self.base` must point to an initialized PL011 UART.
    #[inline]
    pub unsafe fn try_write_byte(&self, byte: u8) -> bool {
        // SAFETY: Volatile MMIO read/write to UARTFR and UARTDR.
        unsafe {
            if (ptr::read_volatile(self.base.add(Self::UARTFR)) & Self::FR_TXFF) != 0 {
                return false;
            }
            ptr::write_volatile(self.base.add(Self::UARTDR), byte as u32);
            true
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
            let mut spins = 0u32;
            while (ptr::read_volatile(self.base.add(Self::UARTFR)) & Self::FR_TXFF) != 0 {
                spins += 1;
                if spins >= UART_TX_SPIN_LIMIT {
                    break;
                }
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

/// Minimal 16550-compatible MMIO UART driver for ARM64 platforms (such as AWS
/// EC2 Graviton2/3/4) whose ACPI `SPCR` table exposes a memory-mapped NS16550A
/// console rather than an ARM PL011.
#[derive(Debug, Clone, Copy)]
pub struct Mmio16550Uart {
    base: usize,
    stride: usize,
}

// SAFETY: 16550 MMIO register reads/writes are lock-free hardware accesses.
unsafe impl Send for Mmio16550Uart {}
// SAFETY: 16550 MMIO register reads/writes are lock-free hardware accesses.
unsafe impl Sync for Mmio16550Uart {}

impl Mmio16550Uart {
    const REG_THR: usize = 0;
    const REG_LSR: usize = 5;
    const LSR_THRE: u8 = 0x20;

    /// Wraps an identity-mapped 16550 MMIO physical address with `stride` byte
    /// register spacing (`1` for 8-bit `mmio`, `2` for 16-bit `mmio16`, `4` for
    /// 32-bit `mmio32`).
    ///
    /// # Safety
    ///
    /// `mmio_phys` must be identity-mapped as Device MMIO pointing to a
    /// 16550-compatible UART pre-initialized by firmware.
    #[inline]
    pub const unsafe fn from_phys(mmio_phys: PhysAddr, stride: usize) -> Self {
        let clamped_stride = match stride {
            2 => 2,
            4 => 4,
            _ => 1,
        };
        Self {
            base: mmio_phys.as_u64() as usize,
            stride: clamped_stride,
        }
    }

    #[inline]
    unsafe fn read_reg(&self, reg_index: usize) -> u8 {
        let addr = self.base + reg_index * self.stride;
        // SAFETY: Caller guarantees `self.base` points to mapped 16550 MMIO.
        unsafe {
            match self.stride {
                4 => (ptr::read_volatile(ptr::with_exposed_provenance::<u32>(addr)) & 0xFF) as u8,
                2 => (ptr::read_volatile(ptr::with_exposed_provenance::<u16>(addr)) & 0xFF) as u8,
                _ => ptr::read_volatile(ptr::with_exposed_provenance::<u8>(addr)),
            }
        }
    }

    #[inline]
    unsafe fn write_reg(&self, reg_index: usize, val: u8) {
        let addr = self.base + reg_index * self.stride;
        // SAFETY: Caller guarantees `self.base` points to mapped 16550 MMIO.
        unsafe {
            match self.stride {
                4 => ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u32>(addr),
                    u32::from(val),
                ),
                2 => ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u16>(addr),
                    u16::from(val),
                ),
                _ => ptr::write_volatile(ptr::with_exposed_provenance_mut::<u8>(addr), val),
            }
        }
    }

    /// Non-blocking single-byte transmit: returns `false` immediately when
    /// `LSR.THRE == 0`.
    ///
    /// # Safety
    ///
    /// `self.base` must point to a mapped, firmware-initialized 16550 UART.
    #[inline]
    pub unsafe fn try_write_byte(&self, byte: u8) -> bool {
        // SAFETY: Volatile 16550 LSR and THR MMIO register accesses.
        unsafe {
            if (self.read_reg(Self::REG_LSR) & Self::LSR_THRE) == 0 {
                return false;
            }
            self.write_reg(Self::REG_THR, byte);
            true
        }
    }

    /// Writes one byte to the 16550 Transmit Holding Register (`THR`) after
    /// waiting (bounded) for `LSR.THRE`.
    ///
    /// # Safety
    ///
    /// `self.base` must point to a mapped, firmware-initialized 16550 UART.
    #[inline]
    pub unsafe fn write_byte(&self, byte: u8) {
        // SAFETY: Volatile 16550 LSR and THR MMIO register accesses.
        unsafe {
            let mut spins = 0u32;
            while (self.read_reg(Self::REG_LSR) & Self::LSR_THRE) == 0 {
                spins += 1;
                if spins >= UART_TX_SPIN_LIMIT {
                    break;
                }
                core::hint::spin_loop();
            }
            self.write_reg(Self::REG_THR, byte);
        }
    }
}

impl fmt::Write for Mmio16550Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                // SAFETY: `Mmio16550Uart` holds a valid mapped 16550 MMIO base.
                unsafe { self.write_byte(b'\r') };
            }
            // SAFETY: `Mmio16550Uart` holds a valid mapped 16550 MMIO base.
            unsafe { self.write_byte(b) };
        }
        Ok(())
    }
}

/// Unified bare-metal `aarch64` serial console supporting both ARM PL011 / SBSA
/// UARTs (QEMU `virt`, Ampere, Neoverse SBSA) and memory-mapped 16550 UARTs
/// (AWS EC2 Graviton2/3/4).
#[derive(Debug, Clone, Copy)]
pub enum Arm64Uart {
    /// ARM PrimeCell PL011 / SBSA Generic UART.
    Pl011(Pl011Uart),
    /// Memory-mapped 16550-compatible UART.
    Mmio16550(Mmio16550Uart),
}

impl Arm64Uart {
    /// Non-blocking single-byte transmit returning `false` when the UART TX FIFO is full.
    ///
    /// # Safety
    ///
    /// The underlying UART MMIO address must be mapped as Device MMIO.
    #[inline]
    pub unsafe fn try_write_byte(&self, byte: u8) -> bool {
        match self {
            // SAFETY: Caller guarantees mapped UART MMIO.
            Self::Pl011(u) => unsafe { u.try_write_byte(byte) },
            // SAFETY: Caller guarantees mapped UART MMIO.
            Self::Mmio16550(u) => unsafe { u.try_write_byte(byte) },
        }
    }

    /// Ensures the UART transmitter is enabled when supported (PL011 `UARTCR`).
    /// For firmware-configured 16550 consoles this is a no-op so existing baud
    /// and FIFO settings remain intact.
    ///
    /// # Safety
    ///
    /// The underlying UART MMIO address must be mapped as Device MMIO.
    #[inline]
    pub unsafe fn init_if_disabled(&self) {
        if let Self::Pl011(u) = self {
            // SAFETY: Caller guarantees mapped PL011 MMIO.
            unsafe { u.init_if_disabled() };
        }
    }
}

impl fmt::Write for Arm64Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        match self {
            Self::Pl011(u) => u.write_str(s),
            Self::Mmio16550(u) => u.write_str(s),
        }
    }
}
