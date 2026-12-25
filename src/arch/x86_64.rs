//! Bare-metal `x86_64` hardware primitives: `RDTSC`/`RDTSCP`, `CPUID` TSC
//! discovery, `IA32_GS_BASE`, `CR3`/`INVLPG`, Local APIC (xAPIC MMIO +
//! `IA32_TSC_DEADLINE`), `STI; HLT`, `RDRAND`, COM1 16550 UART, and QEMU
//! `isa-debug-exit`.

use core::{arch::asm, fmt, ptr};

use crate::{
    addr::{PhysAddr, VirtAddr},
    ipi::IpiSender,
    tsc::{TickSource, TscCalibration},
};

/// `IA32_APIC_BASE` MSR address.
pub const MSR_APIC_BASE: u32 = 0x0000_001B;

/// `IA32_TSC_DEADLINE` MSR address.
pub const MSR_TSC_DEADLINE: u32 = 0x0000_06E0;

/// `IA32_GS_BASE` MSR address (backs [`PerCpuBlock`](crate::per_cpu::PerCpuBlock)).
pub const MSR_GS_BASE: u32 = 0xC000_0101;

/// `IA32_KERNEL_GS_BASE` MSR address.
pub const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;

/// `IA32_EFER` Extended Feature Enable Register MSR address.
pub const MSR_EFER: u32 = 0xC000_0080;

/// `IA32_EFER.NXE` (bit 11): enables the page-table No-Execute (`NX`, bit 63) flag.
pub const EFER_NXE: u64 = 1 << 11;

/// `CR0.MP` (bit 1): monitor coprocessor (required alongside `CR0.EM = 0` for SSE).
pub const CR0_MP: u64 = 1 << 1;

/// `CR0.EM` (bit 2): x87/SSE emulation (must be `0` to execute SSE/AES-NI/AVX).
pub const CR0_EM: u64 = 1 << 2;

/// `CR0.TS` (bit 3): task-switched flag (cleared so SIMD never raises `#NM`).
pub const CR0_TS: u64 = 1 << 3;

/// `CR0.WP` (bit 16): enforces page-table read-only protection in Ring 0.
pub const CR0_WP: u64 = 1 << 16;

/// `CR4.PGE` (bit 7): enables Global TLB pages (`PageFlags::GLOBAL`).
pub const CR4_PGE: u64 = 1 << 7;

/// `CR4.OSFXSR` (bit 9): enables SSE/SSE2/SSSE3/SSE4/AES-NI/PCLMULQDQ/SHA-NI.
pub const CR4_OSFXSR: u64 = 1 << 9;

/// `CR4.OSXMMEXCPT` (bit 10): enables unmasked SIMD floating-point exceptions.
pub const CR4_OSXMMEXCPT: u64 = 1 << 10;

/// `CR4.OSXSAVE` (bit 18): enables `XGETBV`/`XSETBV` and `XCR0` AVX state.
pub const CR4_OSXSAVE: u64 = 1 << 18;

/// `XCR0` bit mask enabling x87 (bit 0), SSE/XMM (bit 1), and AVX/YMM (bit 2).
pub const XCR0_SSE_AVX_MASK: u64 = 0b111;

/// Default COM1 16550 UART I/O base port.
pub const COM1_PORT: u16 = 0x03F8;

/// Default QEMU `isa-debug-exit` I/O port (`-device isa-debug-exit,iobase=0xf4,iosize=0x04`).
pub const QEMU_DEBUG_EXIT_PORT: u16 = 0x00F4;

/// Reads the 64-bit monotonic Time Stamp Counter (`RDTSC`).
#[inline(always)]
pub fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: `rdtsc` has no memory side effects and is permitted on x86_64.
    unsafe {
        asm!(
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Serializing read of the 64-bit Time Stamp Counter plus processor `IA32_TSC_AUX`
/// (`RDTSCP`), returning `(ticks, aux)`.
///
/// # Safety
///
/// Requires `CPUID.80000001H:EDX.RDTSCP[bit 27] == 1`.
#[inline(always)]
pub unsafe fn rdtscp() -> (u64, u32) {
    let lo: u32;
    let hi: u32;
    let aux: u32;
    // SAFETY: Caller guarantees CPU supports `RDTSCP`.
    unsafe {
        asm!(
            "rdtscp",
            out("eax") lo,
            out("edx") hi,
            out("ecx") aux,
            options(nomem, nostack, preserves_flags),
        );
    }
    (((hi as u64) << 32) | (lo as u64), aux)
}

/// Zero-sized [`TickSource`] reading `RDTSC` directly.
#[derive(Debug, Clone, Copy, Default)]
pub struct RdtscSource;

impl TickSource for RdtscSource {
    #[inline(always)]
    fn read_ticks(&self) -> u64 {
        rdtsc()
    }
}

/// Wrapper around `core::arch::x86_64::__cpuid` that compiles cleanly on both
/// Rust 1.92 (where `__cpuid` is `unsafe`) and newer toolchains (where it is safe).
#[inline]
#[allow(unused_unsafe)]
fn cpuid(leaf: u32) -> core::arch::x86_64::CpuidResult {
    // SAFETY: `CPUID` is universally supported on x86_64.
    unsafe { core::arch::x86_64::__cpuid(leaf) }
}

/// Wrapper around `core::arch::x86_64::__cpuid_count` for Rust 1.92+ compatibility.
#[inline]
#[allow(unused_unsafe)]
fn cpuid_count(leaf: u32, sub_leaf: u32) -> core::arch::x86_64::CpuidResult {
    // SAFETY: `CPUID` is universally supported on x86_64.
    unsafe { core::arch::x86_64::__cpuid_count(leaf, sub_leaf) }
}

/// Reads Extended Control Register 0 (`XCR0`) via `XGETBV`.
///
/// # Safety
///
/// Requires `CPUID.01H:ECX.XSAVE[26] == 1` and `CPUID.01H:ECX.OSXSAVE[27] == 1`.
#[inline]
pub unsafe fn read_xcr0() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: Caller guarantees CPUID advertises XSAVE + OSXSAVE.
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Writes Extended Control Register 0 (`XCR0`) via `XSETBV`.
///
/// # Safety
///
/// Must execute at CPL 0 with `CR4.OSXSAVE == 1` and a valid supported `XCR0`
/// bitmask (bit 0 = x87 must stay `1`).
#[inline]
pub unsafe fn write_xcr0(val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    // SAFETY: Caller guarantees CPL 0, `CR4.OSXSAVE == 1`, and supported bits.
    unsafe {
        asm!(
            "xsetbv",
            in("ecx") 0u32,
            in("eax") lo,
            in("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Enables SSE/XMM (`CR0.EM=0, CR0.TS=0, CR0.MP=1, CR4.OSFXSR=1, CR4.OSXMMEXCPT=1`)
/// and, when hardware advertises `XSAVE` + `AVX`, enables `CR4.OSXSAVE` and
/// `XCR0[2:0] = 0b111` (x87 + SSE + AVX/AVX2) on the calling CPU core.
///
/// Returns `true` if OS AVX/AVX2 register state (`XCR0[2:1]`) is active.
///
/// # Safety
///
/// Must execute at CPL 0 on x86_64 (on both BSP and every AP core).
pub unsafe fn enable_simd_xsave() -> bool {
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        let cr0 = (read_cr0() & !(CR0_EM | CR0_TS)) | CR0_MP;
        write_cr0(cr0);
        let mut cr4 = read_cr4() | CR4_OSFXSR | CR4_OSXMMEXCPT;
        let leaf1_ecx = cpuid(1).ecx;
        let has_xsave = (leaf1_ecx & (1 << 26)) != 0;
        let has_avx = (leaf1_ecx & (1 << 28)) != 0;
        if has_xsave && has_avx {
            cr4 |= CR4_OSXSAVE;
            write_cr4(cr4);
            let xcr0 = read_xcr0();
            if (xcr0 & XCR0_SSE_AVX_MASK) != XCR0_SSE_AVX_MASK {
                write_xcr0(xcr0 | XCR0_SSE_AVX_MASK);
            }
            true
        } else {
            write_cr4(cr4);
            false
        }
    }
}

/// Detects `x86_64` hardware crypto extensions (`SSSE3`, `SSE4.1`, `AES-NI`,
/// `PCLMULQDQ`, `AVX`, `AVX2`, `SHA-NI`) via `CPUID` and safe `XGETBV`.
pub fn detect_crypto_features() -> crate::crypto_caps::CryptoFeatures {
    let max_leaf = cpuid(0).eax;
    if max_leaf < 1 {
        return crate::crypto_caps::CryptoFeatures::NONE;
    }
    let leaf1_ecx = cpuid(1).ecx;
    let leaf7_ebx = if max_leaf >= 7 {
        cpuid_count(7, 0).ebx
    } else {
        0
    };
    let xsave_os = (leaf1_ecx & ((1 << 26) | (1 << 27))) == ((1 << 26) | (1 << 27));
    let xcr0 = if xsave_os {
        // SAFETY: Both `CPUID.01H:ECX.XSAVE[26]` and `OSXSAVE[27]` are set.
        unsafe { read_xcr0() }
    } else {
        0
    };
    crate::crypto_caps::CryptoFeatures::from_x86_cpuid(leaf1_ecx, leaf7_ebx, xcr0)
}

/// Probes `CPUID` leaves `0x15` and `0x16` to calibrate the TSC frequency
/// without requiring a hardware timer wait.
///
/// Returns `None` on hypervisors or CPUs that do not report crystal or base
/// frequency via `CPUID` (callers should then calibrate against the ACPI PM
/// timer, HPET, or PIT via [`TscCalibration::from_reference_sample`]).
pub fn calibrate_tsc_from_cpuid() -> Option<TscCalibration> {
    let max_leaf = cpuid(0).eax;
    if max_leaf >= 0x15 {
        let res = cpuid(0x15);
        if let Some(cal) = TscCalibration::from_cpuid_15(res.eax, res.ebx, res.ecx) {
            return Some(cal);
        }
    }
    if max_leaf >= 0x16 {
        let res = cpuid(0x16);
        if let Some(cal) = TscCalibration::from_cpuid_16(res.eax) {
            return Some(cal);
        }
    }
    None
}

/// Returns whether `CPUID` advertises the `RDRAND` instruction (`leaf 1, ECX bit 30`).
#[inline]
pub fn has_rdrand() -> bool {
    let res = cpuid(1);
    (res.ecx & (1 << 30)) != 0
}

/// Returns whether `CPUID` advertises 1 GiB hugepages (`leaf 0x8000_0001, EDX bit 26`).
#[inline]
pub fn has_1gib_pages() -> bool {
    let max_ext = cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return false;
    }
    let res = cpuid(0x8000_0001);
    (res.edx & (1 << 26)) != 0
}

/// Returns whether `CPUID` advertises No-Execute (`NX` / `XD`, `leaf 0x8000_0001, EDX bit 20`).
#[inline]
pub fn has_nx() -> bool {
    let max_ext = cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return false;
    }
    let res = cpuid(0x8000_0001);
    (res.edx & (1 << 20)) != 0
}

/// Returns whether `CPUID` advertises invariant TSC (`leaf 0x8000_0007, EDX bit 8`).
#[inline]
pub fn has_invariant_tsc() -> bool {
    let max_ext = cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0007 {
        return false;
    }
    let res = cpuid(0x8000_0007);
    (res.edx & (1 << 8)) != 0
}

/// Returns whether `CPUID` advertises Local APIC TSC-deadline mode
/// (`leaf 1, ECX bit 24`).
#[inline]
pub fn has_tsc_deadline() -> bool {
    let res = cpuid(1);
    (res.ecx & (1 << 24)) != 0
}

/// Returns the initial 8-bit Local APIC ID from `CPUID` leaf `1` (`EBX[31:24]`).
#[inline]
pub fn cpuid_initial_apic_id() -> u32 {
    cpuid(1).ebx >> 24
}

/// Attempts to draw 64 bits of hardware entropy via `RDRAND` (retrying up to
/// 10 times per Intel SDM recommendation). Returns `None` if unsupported or
/// hardware entropy is temporarily unavailable.
pub fn rdrand64() -> Option<u64> {
    if !has_rdrand() {
        return None;
    }
    for _ in 0..10 {
        let mut val: u64 = 0;
        let ok: u8;
        // SAFETY: `has_rdrand()` verified CPU support for `rdrand`.
        unsafe {
            asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
    }
    None
}

/// Reads a 64-bit Model-Specific Register (`RDMSR`).
///
/// # Safety
///
/// Must execute at CPL 0 (ring 0) with a valid `msr` index.
#[inline]
pub unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: Caller guarantees CPL 0 and valid MSR index.
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Writes a 64-bit Model-Specific Register (`WRMSR`).
///
/// # Safety
///
/// Must execute at CPL 0 (ring 0) with a valid `msr` index and value that does
/// not violate CPU invariants.
#[inline]
pub unsafe fn wrmsr(msr: u32, value: u64) {
    let lo = value as u32;
    let hi = (value >> 32) as u32;
    // SAFETY: Caller guarantees CPL 0 and valid MSR index/value.
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

/// Installs `base` into `IA32_GS_BASE` (used to bind a pinned
/// [`PerCpuBlock`](crate::per_cpu::PerCpuBlock) to the current core).
///
/// # Safety
///
/// Must execute at CPL 0; `base` must be canonical and point to a pinned
/// [`PerCpuBlock`](crate::per_cpu::PerCpuBlock) valid for the lifetime of the
/// core.
#[inline]
pub unsafe fn write_gs_base(base: u64) {
    // SAFETY: Caller guarantees CPL 0 and canonical pinned `PerCpuBlock`.
    unsafe { wrmsr(MSR_GS_BASE, base) }
}

/// Reads `IA32_GS_BASE`.
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn read_gs_base() -> u64 {
    // SAFETY: Caller guarantees CPL 0.
    unsafe { rdmsr(MSR_GS_BASE) }
}

/// Reads the self-pointer stored at `%gs:0` (offset 0 of
/// [`PerCpuBlock`](crate::per_cpu::PerCpuBlock)) in a single instruction.
///
/// # Safety
///
/// `IA32_GS_BASE` must point to an initialized, pinned
/// [`PerCpuBlock`](crate::per_cpu::PerCpuBlock) whose `bind_self_ptr()` has
/// already been called.
#[inline(always)]
pub unsafe fn read_per_cpu_self_ptr() -> usize {
    let ptr: usize;
    // SAFETY: Caller guarantees `IA32_GS_BASE` points to a valid `PerCpuBlock`.
    unsafe {
        asm!(
            "mov {}, gs:[0]",
            out(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    ptr
}

/// Reads the physical PML4 root address from `CR3`.
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn read_cr3() -> PhysAddr {
    let val: u64;
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    PhysAddr::new_truncate(val & !0xFFF)
}

/// Loads a new 4-level PML4 root into `CR3`, flushing non-global TLB entries.
///
/// # Safety
///
/// Must execute at CPL 0; `pml4` must be a valid, 4 KiB-aligned PML4 table that
/// maps the currently executing code, stack, and active data identically across
/// the switch.
#[inline]
pub unsafe fn write_cr3(pml4: PhysAddr) {
    debug_assert!(pml4.is_aligned(4096));
    // SAFETY: Caller guarantees valid mapped PML4 root and CPL 0.
    unsafe {
        asm!("mov cr3, {}", in(reg) pml4.as_u64(), options(nostack, preserves_flags));
    }
}

/// Invalidates the TLB entry for virtual address `virt` (`INVLPG`).
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn invlpg(virt: VirtAddr) {
    // SAFETY: Caller guarantees CPL 0; `invlpg` never faults on any address.
    unsafe {
        asm!("invlpg [{}]", in(reg) virt.as_u64(), options(nostack, preserves_flags));
    }
}

/// Reads control register `CR0`.
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn read_cr0() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        asm!("mov {}, cr0", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes control register `CR0`.
///
/// # Safety
///
/// Must execute at CPL 0 with a value that preserves paging/protected-mode invariants.
#[inline]
pub unsafe fn write_cr0(val: u64) {
    // SAFETY: Caller guarantees CPL 0 and valid CR0 flags.
    unsafe {
        asm!("mov cr0, {}", in(reg) val, options(nostack, preserves_flags));
    }
}

/// Reads faulting linear address from `CR2` (valid inside a `#PF` page-fault handler).
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn read_cr2() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        asm!("mov {}, cr2", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Reads control register `CR4`.
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline]
pub unsafe fn read_cr4() -> u64 {
    let val: u64;
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes control register `CR4`.
///
/// # Safety
///
/// Must execute at CPL 0 with valid `CR4` bits supported by the CPU.
#[inline]
pub unsafe fn write_cr4(val: u64) {
    // SAFETY: Caller guarantees CPL 0 and valid CR4 flags.
    unsafe {
        asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags));
    }
}

/// Enables hardware No-Execute (`IA32_EFER.NXE`), Ring-0 Write-Protect
/// (`CR0.WP`), and Global TLB pages (`CR4.PGE`).
///
/// Must be called **before** loading any page table with [`PageFlags::NO_EXECUTE`](crate::paging::PageFlags::NO_EXECUTE)
/// bits set into `CR3`, otherwise hardware raises a reserved-bit `#PF`.
///
/// Returns `true` if `IA32_EFER.NXE` was enabled (CPU supports NX).
///
/// # Safety
///
/// Must execute at CPL 0 on x86_64.
pub unsafe fn enable_nx_and_write_protect() -> bool {
    // SAFETY: Caller guarantees CPL 0.
    unsafe {
        let cr0 = read_cr0();
        if (cr0 & CR0_WP) == 0 {
            write_cr0(cr0 | CR0_WP);
        }
        let cr4 = read_cr4();
        if (cr4 & CR4_PGE) == 0 {
            write_cr4(cr4 | CR4_PGE);
        }
        if has_nx() {
            let efer = rdmsr(MSR_EFER);
            if (efer & EFER_NXE) == 0 {
                wrmsr(MSR_EFER, efer | EFER_NXE);
            }
            true
        } else {
            false
        }
    }
}

/// Enables `CR0.WP`, `CR4.PGE`, and `IA32_EFER.NXE`, then atomically switches
/// `CR3` to `new_pml4`.
///
/// # Safety
///
/// Must execute at CPL 0; `new_pml4` must identity-map the executing `.text`,
/// active stack, and live data identically across the `CR3` switch.
pub unsafe fn activate_hardened_page_tables(new_pml4: PhysAddr) -> bool {
    // SAFETY: Caller guarantees CPL 0 and valid hardened PML4.
    unsafe {
        let nx_ok = enable_nx_and_write_protect();
        write_cr3(new_pml4);
        nx_ok
    }
}

/// Disables maskable interrupts (`CLI`).
///
/// # Safety
///
/// Must execute at CPL 0 (or with sufficient IOPL).
#[inline(always)]
pub unsafe fn disable_interrupts() {
    // SAFETY: Caller guarantees privilege level.
    unsafe { asm!("cli", options(nomem, nostack)) }
}

/// Enables maskable interrupts (`STI`).
///
/// # Safety
///
/// Must execute at CPL 0 with a valid IDT installed.
#[inline(always)]
pub unsafe fn enable_interrupts() {
    // SAFETY: Caller guarantees CPL 0 and valid IDT.
    unsafe { asm!("sti", options(nomem, nostack)) }
}

/// Atomically enables interrupts and halts the core until the next interrupt
/// (`STI; HLT`), preventing the lost-interrupt window between `sti` and `hlt`.
///
/// # Safety
///
/// Must execute at CPL 0 with a valid IDT installed.
#[inline(always)]
pub unsafe fn enable_interrupts_and_halt() {
    // SAFETY: On x86_64, `sti` defers interrupt delivery until after the
    // immediately following `hlt` instruction executes.
    unsafe { asm!("sti; hlt", options(nomem, nostack)) }
}

/// Halts the core until the next unmasked interrupt (`HLT`).
///
/// # Safety
///
/// Must execute at CPL 0.
#[inline(always)]
pub unsafe fn halt() {
    // SAFETY: Caller guarantees CPL 0.
    unsafe { asm!("hlt", options(nomem, nostack)) }
}

/// Reads one byte from x86 I/O port `port` (`IN AL, DX`).
///
/// # Safety
///
/// Must execute at CPL 0 (or with I/O port permission) and target a valid
/// hardware port.
#[inline]
pub unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("in al, dx", out("al") val, in("dx") port, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes one byte to x86 I/O port `port` (`OUT DX, AL`).
///
/// # Safety
///
/// Must execute at CPL 0 and target a valid hardware port.
#[inline]
pub unsafe fn outb(port: u16, val: u8) {
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

/// Reads a 16-bit word from x86 I/O port `port` (`IN AX, DX`).
///
/// # Safety
///
/// Must execute at CPL 0 (or with I/O port permission) and target a valid
/// hardware port.
#[inline]
pub unsafe fn inw(port: u16) -> u16 {
    let val: u16;
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("in ax, dx", out("ax") val, in("dx") port, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes a 16-bit word to x86 I/O port `port` (`OUT DX, AX`).
///
/// # Safety
///
/// Must execute at CPL 0 and target a valid hardware port.
#[inline]
pub unsafe fn outw(port: u16, val: u16) {
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags));
    }
}

/// Reads a 32-bit doubleword from x86 I/O port `port` (`IN EAX, DX`).
///
/// # Safety
///
/// Must execute at CPL 0 (or with I/O port permission) and target a valid
/// hardware port.
#[inline]
pub unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("in eax, dx", out("eax") val, in("dx") port, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Writes a 32-bit doubleword to x86 I/O port `port` (`OUT DX, EAX`).
///
/// # Safety
///
/// Must execute at CPL 0 and target a valid hardware port.
#[inline]
pub unsafe fn outl(port: u16, val: u32) {
    // SAFETY: Caller guarantees privilege and valid hardware I/O port.
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }
}

/// Transitions an x86_64 machine into ACPI soft power-off (`S5`) by writing
/// `((slp_typ & 0x7) << 10) | ACPI_PM1_CNT_SLP_EN` to `PM1a_CNT_BLK` (and
/// optionally `PM1b_CNT_BLK`), then disables interrupts and halts forever.
///
/// # Safety
///
/// Must execute at CPL 0 with valid ACPI FADT `PM1a_CNT_BLK` / `PM1b_CNT_BLK`
/// I/O ports and `\_S5_` sleep type values.
pub unsafe fn acpi_s5_power_off(
    pm1a_cnt_blk: u16,
    pm1b_cnt_blk: u16,
    slp_typa: u8,
    slp_typb: u8,
) -> ! {
    use crate::acpi::ACPI_PM1_CNT_SLP_EN;

    // SAFETY: Caller guarantees CPL 0 and valid FADT PM1 control ports.
    unsafe {
        disable_interrupts();
        if pm1a_cnt_blk != 0 {
            let cmd_a = (u16::from(slp_typa & 0x07) << 10) | ACPI_PM1_CNT_SLP_EN;
            outw(pm1a_cnt_blk, cmd_a);
        }
        if pm1b_cnt_blk != 0 {
            let cmd_b = (u16::from(slp_typb & 0x07) << 10) | ACPI_PM1_CNT_SLP_EN;
            outw(pm1b_cnt_blk, cmd_b);
        }
        loop {
            disable_interrupts();
            halt();
        }
    }
}

/// Exits QEMU cleanly via the `isa-debug-exit` device at port `0xF4`.
///
/// QEMU terminates with process exit status `(code << 1) | 1` (so `code = 0x10`
/// yields exit status `33`). If not running under QEMU with `isa-debug-exit`,
/// disables interrupts and halts forever.
///
/// # Safety
///
/// Must execute at CPL 0 inside QEMU configured with
/// `-device isa-debug-exit,iobase=0xf4,iosize=0x04`.
pub unsafe fn qemu_debug_exit(code: u32) -> ! {
    // SAFETY: Caller guarantees CPL 0 and QEMU debug-exit device at 0xF4.
    unsafe {
        outl(QEMU_DEBUG_EXIT_PORT, code);
        loop {
            disable_interrupts();
            halt();
        }
    }
}

/// Reads the current `RBP` frame pointer register for crash-dump backtraces.
#[inline(always)]
pub fn read_rbp() -> u64 {
    let val: u64;
    // SAFETY: Reading `rbp` has no memory or side effects.
    unsafe {
        asm!("mov {}, rbp", out(reg) val, options(nomem, nostack, preserves_flags));
    }
    val
}

/// Zero-allocation 16550 UART driver (typically COM1 at `0x3F8`) for early
/// bare-metal boot logging and panic output.
#[derive(Debug, Clone, Copy)]
pub struct Serial16550 {
    base_port: u16,
}

impl Serial16550 {
    /// Creates a handle for the 16550 UART at `base_port` (e.g., [`COM1_PORT`]).
    #[inline]
    pub const fn new(base_port: u16) -> Self {
        Self { base_port }
    }

    /// Initializes the UART to 115200 baud, 8N1, FIFO enabled, polling mode.
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 with a 16550-compatible UART at `self.base_port`.
    pub unsafe fn init(&self) {
        let p = self.base_port;
        // SAFETY: Standard 16550 initialization sequence on `base_port..base_port+5`.
        unsafe {
            outb(p + 1, 0x00); // Disable interrupts
            outb(p + 3, 0x80); // Enable DLAB
            outb(p, 0x01); // Divisor low byte (115200 baud)
            outb(p + 1, 0x00); // Divisor high byte
            outb(p + 3, 0x03); // 8 bits, no parity, 1 stop bit
            outb(p + 2, 0xC7); // Enable FIFO, clear, 14-byte threshold
            outb(p + 4, 0x0B); // IRQs enabled, RTS/DSR set
        }
    }

    /// Writes one byte if the transmit holding register is immediately ready
    /// (`LSR.THRE == 1`), returning `false` without spinning when the FIFO is full.
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 after [`Self::init`].
    #[inline]
    pub unsafe fn try_write_byte(&self, byte: u8) -> bool {
        let p = self.base_port;
        // SAFETY: Reading LSR (`p + 5`) and optionally writing THR (`p`).
        unsafe {
            if (inb(p + 5) & 0x20) == 0 {
                return false;
            }
            outb(p, byte);
            true
        }
    }

    /// Spins until the transmit holding register is empty and writes one byte.
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 after [`Self::init`].
    #[inline]
    pub unsafe fn write_byte(&self, byte: u8) {
        let p = self.base_port;
        // SAFETY: Reading LSR (`p + 5`) and writing THR (`p`).
        unsafe {
            while (inb(p + 5) & 0x20) == 0 {
                core::hint::spin_loop();
            }
            outb(p, byte);
        }
    }
}

impl fmt::Write for Serial16550 {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                // SAFETY: `Serial16550` is only formatted in bare-metal CPL 0 code.
                unsafe { self.write_byte(b'\r') };
            }
            // SAFETY: `Serial16550` is only formatted in bare-metal CPL 0 code.
            unsafe { self.write_byte(b) };
        }
        Ok(())
    }
}

/// Memory-mapped Local APIC (xAPIC) controller for EOI, IPIs, SMP AP startup
/// (`INIT-SIPI-SIPI`), and per-core timer arming.
#[derive(Debug, Clone, Copy)]
pub struct LocalApic {
    mmio_base: *mut u32,
}

// SAFETY: Every core accesses its own CPU-local APIC MMIO window at the same
// physical address (`0xFEE0_0000` by default); reads/writes are volatile MMIO.
unsafe impl Send for LocalApic {}
unsafe impl Sync for LocalApic {}

impl LocalApic {
    const REG_ID: usize = 0x020 / 4;
    const REG_EOI: usize = 0x0B0 / 4;
    const REG_SVR: usize = 0x0F0 / 4;
    const REG_ICR_LOW: usize = 0x300 / 4;
    const REG_ICR_HIGH: usize = 0x310 / 4;
    const REG_LVT_TIMER: usize = 0x320 / 4;
    const REG_TIMER_INIT: usize = 0x380 / 4;
    const REG_TIMER_DIV: usize = 0x3E0 / 4;

    /// Wraps an uncacheable virtual address pointing to the Local APIC MMIO page.
    ///
    /// # Safety
    ///
    /// `mmio_virt` must be mapped as uncacheable MMIO (`PageFlags::mmio_uncacheable()`)
    /// pointing to the 4 KiB Local APIC register page (typically `0xFEE0_0000`).
    #[inline]
    pub const unsafe fn new(mmio_virt: VirtAddr) -> Self {
        Self {
            mmio_base: mmio_virt.as_u64() as *mut u32,
        }
    }

    #[inline]
    unsafe fn read_reg(&self, reg_dword_idx: usize) -> u32 {
        // SAFETY: `mmio_base` points to the 4 KiB Local APIC MMIO window.
        unsafe { ptr::read_volatile(self.mmio_base.add(reg_dword_idx)) }
    }

    #[inline]
    unsafe fn write_reg(&self, reg_dword_idx: usize, val: u32) {
        // SAFETY: `mmio_base` points to the 4 KiB Local APIC MMIO window.
        unsafe { ptr::write_volatile(self.mmio_base.add(reg_dword_idx), val) }
    }

    /// Reads the current core's 8-bit xAPIC ID.
    ///
    /// # Safety
    ///
    /// Requires valid mapped xAPIC MMIO base.
    #[inline]
    pub unsafe fn apic_id(&self) -> u32 {
        // SAFETY: Reading APIC ID register (`0x020`).
        unsafe { self.read_reg(Self::REG_ID) >> 24 }
    }

    /// Software-enables the Local APIC with the given `spurious_vector`
    /// (typically `0xFF`).
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 with a valid IDT entry for `spurious_vector`.
    pub unsafe fn enable(&self, spurious_vector: u8) {
        // SAFETY: Writing Spurious Interrupt Vector Register (`0x0F0`), bit 8 = APIC enable.
        unsafe { self.write_reg(Self::REG_SVR, (1 << 8) | (spurious_vector as u32)) };
    }

    /// Signals End-Of-Interrupt (`EOI`) to the Local APIC before returning from
    /// an ISR.
    ///
    /// # Safety
    ///
    /// Must execute inside an active Local APIC interrupt handler.
    #[inline]
    pub unsafe fn eoi(&self) {
        // SAFETY: Writing 0 to EOI register (`0x0B0`).
        unsafe { self.write_reg(Self::REG_EOI, 0) };
    }

    /// Sends a Fixed-delivery IPI (`vector`) to `target_apic_id`.
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 with `target_apic_id` online and IDT configured for
    /// `vector`.
    pub unsafe fn send_fixed_ipi(&self, target_apic_id: u32, vector: u8) {
        // SAFETY: Programming ICR high (`0x310`) then ICR low (`0x300`), waiting
        // for delivery status bit 12 to clear.
        unsafe {
            self.wait_icr_idle();
            self.write_reg(Self::REG_ICR_HIGH, target_apic_id << 24);
            // Delivery mode = Fixed (000), Level = Assert (1 << 14).
            self.write_reg(Self::REG_ICR_LOW, (1 << 14) | (vector as u32));
        }
    }

    /// Sends an `INIT` IPI to `target_apic_id` (step 1 of SMP AP bring-up).
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 during SMP bring-up.
    pub unsafe fn send_init_ipi(&self, target_apic_id: u32) {
        // SAFETY: Programming ICR for INIT assert delivery mode (`0b101 << 8`).
        unsafe {
            self.wait_icr_idle();
            self.write_reg(Self::REG_ICR_HIGH, target_apic_id << 24);
            self.write_reg(Self::REG_ICR_LOW, (0b101 << 8) | (1 << 14));
        }
    }

    /// Sends a `STARTUP` IPI (`SIPI`) to `target_apic_id`, starting execution
    /// at real-mode physical address `(trampoline_page as u64) * 4096`.
    ///
    /// # Safety
    ///
    /// A valid 16-bit SMP startup trampoline must reside at physical page
    /// `trampoline_page * 4096` below 1 MiB.
    pub unsafe fn send_startup_ipi(&self, target_apic_id: u32, trampoline_page: u8) {
        // SAFETY: Programming ICR for Start-Up delivery mode (`0b110 << 8`).
        unsafe {
            self.wait_icr_idle();
            self.write_reg(Self::REG_ICR_HIGH, target_apic_id << 24);
            self.write_reg(Self::REG_ICR_LOW, (0b110 << 8) | (trampoline_page as u32));
        }
    }

    /// Arms the Local APIC timer in one-shot mode (`divide-by-16`).
    ///
    /// # Safety
    ///
    /// Must execute at CPL 0 with an IDT handler installed at `vector`.
    pub unsafe fn arm_oneshot_timer(&self, vector: u8, initial_count: u32) {
        // SAFETY: Configuring Local APIC timer registers.
        unsafe {
            self.write_reg(Self::REG_TIMER_DIV, 0x3); // Divide by 16
            self.write_reg(Self::REG_LVT_TIMER, vector as u32); // One-shot mode (bits 18:17 = 00)
            self.write_reg(Self::REG_TIMER_INIT, initial_count);
        }
    }

    /// Arms the Local APIC timer in TSC-deadline mode (`LVT_TIMER` mode `0b10`)
    /// to fire when `RDTSC >= deadline_ticks`.
    ///
    /// # Safety
    ///
    /// Requires [`has_tsc_deadline()`] == `true`, CPL 0, and a valid IDT entry
    /// at `vector`.
    pub unsafe fn arm_tsc_deadline(&self, vector: u8, deadline_ticks: u64) {
        // SAFETY: Intel SDM requires an `mfence` / serializing instruction
        // between switching LVT timer mode to TSC-deadline and writing
        // `IA32_TSC_DEADLINE`.
        unsafe {
            self.write_reg(Self::REG_LVT_TIMER, (0b10 << 17) | (vector as u32));
            asm!("mfence", options(nostack, preserves_flags));
            wrmsr(MSR_TSC_DEADLINE, deadline_ticks);
        }
    }

    #[inline]
    unsafe fn wait_icr_idle(&self) {
        // SAFETY: Polling ICR Delivery Status bit 12 (`0x300`).
        unsafe {
            while (self.read_reg(Self::REG_ICR_LOW) & (1 << 12)) != 0 {
                core::hint::spin_loop();
            }
        }
    }
}

/// [`IpiSender`] adapter dispatching fixed wake IPIs through a [`LocalApic`].
#[derive(Debug, Clone, Copy)]
pub struct LocalApicIpiSender {
    apic: LocalApic,
    wake_vector: u8,
}

impl LocalApicIpiSender {
    /// Creates a [`LocalApicIpiSender`] delivering `wake_vector` via `apic`.
    ///
    /// # Safety
    ///
    /// `apic` must point to a valid mapped Local APIC and `wake_vector` must
    /// have a registered IDT handler on every target core.
    #[inline]
    pub const unsafe fn new(apic: LocalApic, wake_vector: u8) -> Self {
        Self { apic, wake_vector }
    }
}

impl IpiSender for LocalApicIpiSender {
    #[inline]
    fn send_wake_ipi(&self, target_apic_id: u32) {
        // SAFETY: Upheld by `LocalApicIpiSender::new` construction contract.
        unsafe {
            self.apic.send_fixed_ipi(target_apic_id, self.wake_vector);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdtsc_is_monotonic_on_x86_64_host() {
        let t0 = rdtsc();
        let mut t1 = rdtsc();
        for _ in 0..1000 {
            if t1 > t0 {
                break;
            }
            core::hint::spin_loop();
            t1 = rdtsc();
        }
        assert!(t1 >= t0);
        // Verify CPUID feature queries execute safely in userspace.
        let _ = calibrate_tsc_from_cpuid();
        let _ = has_1gib_pages();
        let _ = has_invariant_tsc();
        let _ = has_tsc_deadline();
        let _ = cpuid_initial_apic_id();
        let caps = detect_crypto_features();
        assert!(!caps.arm_aes);
        assert!(!caps.arm_sha2);
        if has_rdrand() {
            assert!(rdrand64().is_some());
        }
    }
}
