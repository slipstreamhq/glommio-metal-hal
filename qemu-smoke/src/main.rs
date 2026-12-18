//! Live bare-metal x86_64 UEFI smoke binary for `glommio-metal-hal`.
//!
//! Boots under QEMU + OVMF (`-machine q35 -smp 4 -m 256M`), exits UEFI Boot
//! Services, and exercises every Layer-0 HAL subsystem on real bare metal:
//! COM1 UART, UEFI memory map, ACPI RSDP/XSDT/MADT/MCFG, `CpuTopology`,
//! `PhysFrameAllocator` (4 KiB + 2 MiB hugepages), `DirectMapFrameProvider`
//! (including 1 MiB aligned `shardheap`-style segments), 4-level
//! `PageTableMapper`, `ShardHeap` + `RemoteFreeQueue`, `DmaPool`,
//! `IA32_GS_BASE` `PerCpuBlock`, `RDTSC`, and Local APIC MMIO.

#![no_std]
#![no_main]

extern crate alloc;

use alloc::{boxed::Box, collections::BTreeMap, string::String, vec::Vec};
use core::{
    alloc::{Allocator, Layout},
    fmt::Write as _,
    mem::MaybeUninit,
    panic::PanicInfo,
    ptr, slice,
};

use glommio_metal_hal::{
    DirectMapFrameProvider,
    acpi::{
        CpuTopology, McfgInfo, SratInfo, parse_madt, parse_mcfg, parse_root_sdt_entries,
        parse_rsdp, parse_sdt_header, parse_srat,
    },
    addr::{DirectMapOffset, PAGE_SIZE_2M, PAGE_SIZE_4K, PageSize, PhysAddr, VirtAddr},
    arch::x86_64::{
        COM1_PORT, LocalApic, Serial16550, calibrate_tsc_from_cpuid, cpuid_initial_apic_id,
        disable_interrupts, has_1gib_pages, has_invariant_tsc, has_tsc_deadline, qemu_debug_exit,
        rdtsc, read_cr3, read_gs_base, read_per_cpu_self_ptr, write_gs_base,
    },
    frame_alloc::{FrameError, PhysFrameAllocator},
    paging::{PageFlags, PageTableMapper},
    per_cpu::PerCpuBlock,
    slab::{DmaPool, PageProvider, RemoteFreeQueue, ShardHeap, slab_owner_core},
    tsc::TscCalibration,
    uefi_abi::{Handle, Status, SystemTable, parse_uefi_memory_map},
};
use glommio_metal_shardheap::{
    install as install_shardheap, install_clock as install_shardheap_clock,
    shardheap::{Arena, HugePages, LocalHeap, ShardAlloc, StackArena},
    with_frame_provider,
};

#[global_allocator]
static GLOBAL_ALLOC: ShardAlloc = ShardAlloc::new();

/// QEMU `isa-debug-exit` code (`(0x10 << 1) | 1 == 33` -> success).
const EXIT_SUCCESS_CODE: u32 = 0x10;
/// QEMU `isa-debug-exit` code (`(0x11 << 1) | 1 == 35` -> failure).
const EXIT_FAILURE_CODE: u32 = 0x11;

static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];
static mut FRAME_BITMAP: [u64; 2048] = [0u64; 2048]; // up to 512 MiB of usable 4 KiB frames
static BSP_PER_CPU: PerCpuBlock = PerCpuBlock::new(0, 0, 0);
static BSP_REMOTE_FREES: RemoteFreeQueue = RemoteFreeQueue::new(0);

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: Running at CPL 0 after UEFI handoff with COM1 initialized.
    unsafe {
        let _ = writeln!(serial, "GLOMMIO_METAL_HAL_SMOKE_PANIC: {info}");
        qemu_debug_exit(EXIT_FAILURE_CODE);
    }
}

/// Reads an identity-mapped physical byte slice of length `len`.
///
/// # Safety
///
/// `phys..phys+len` must be readable firmware/ACPI memory under the active UEFI
/// identity mapping.
unsafe fn read_phys_slice<'a>(phys: PhysAddr, len: usize) -> &'a [u8] {
    let ptr = ptr::with_exposed_provenance::<u8>(phys.as_u64() as usize);
    // SAFETY: Caller guarantees valid identity-mapped ACPI memory.
    unsafe { slice::from_raw_parts(ptr, len) }
}

/// Reads an entire ACPI SDT table slice by first inspecting its 36-byte header.
///
/// # Safety
///
/// `phys` must point to a valid identity-mapped ACPI SDT table.
unsafe fn read_acpi_table<'a>(phys: PhysAddr) -> &'a [u8] {
    // SAFETY: First 36 bytes contain the SDT header including total length.
    let hdr_bytes = unsafe { read_phys_slice(phys, 36) };
    let total_len =
        u32::from_le_bytes([hdr_bytes[4], hdr_bytes[5], hdr_bytes[6], hdr_bytes[7]]) as usize;
    // SAFETY: ACPI firmware guarantees the table spans `total_len` bytes.
    unsafe { read_phys_slice(phys, total_len) }
}

/// UEFI firmware entry point.
///
/// # Safety
/// Must only be invoked by UEFI firmware with a valid `image_handle` and
/// `system_table`.
#[unsafe(no_mangle)]
pub unsafe extern "efiapi" fn efi_main(
    image_handle: Handle,
    system_table: *const SystemTable,
) -> Status {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: UEFI hands control to `efi_main` at CPL 0 on x86_64.
    unsafe { serial.init() };
    let _ = writeln!(serial, "[hal-smoke] entered efi_main");

    assert!(!system_table.is_null(), "UEFI SystemTable is null");
    // SAFETY: Firmware passes a valid `SystemTable` pointer.
    let st = unsafe { &*system_table };
    assert!(!st.boot_services.is_null(), "UEFI BootServices is null");
    // SAFETY: `boot_services` is valid until `ExitBootServices` succeeds.
    let bs = unsafe { &*st.boot_services };

    // 1. Discover ACPI RSDP before exiting Boot Services.
    // SAFETY: Configuration table is valid during Boot Services.
    let rsdp_phys =
        unsafe { st.find_acpi_rsdp() }.expect("ACPI RSDP not found in UEFI config table");
    let _ = writeln!(serial, "[hal-smoke] ACPI RSDP at {rsdp_phys:?}");

    // 2. Fetch UEFI memory map and exit Boot Services (retrying once if map key changed).
    let (mmap_len, desc_size) = loop {
        let mut map_size = core::mem::size_of_val(unsafe { &*ptr::addr_of!(UEFI_MMAP_BUF) });
        let mut map_key = 0usize;
        let mut desc_size = 0usize;
        let mut desc_version = 0u32;
        let buf_ptr = ptr::addr_of_mut!(UEFI_MMAP_BUF).cast::<u8>();

        // SAFETY: Valid UEFI BootServices pointers and static buffer.
        let status = unsafe {
            (bs.get_memory_map)(
                &mut map_size,
                buf_ptr,
                &mut map_key,
                &mut desc_size,
                &mut desc_version,
            )
        };
        assert!(status.is_success(), "GetMemoryMap failed: {status:?}");

        // SAFETY: Exiting Boot Services with the freshly returned `map_key`.
        let exit_status = unsafe { (bs.exit_boot_services)(image_handle, map_key) };
        if exit_status.is_success() {
            break (map_size, desc_size);
        }
    };

    // Mask interrupts now that we own the bare-metal CPU (UEFI IDT is no longer ours).
    // SAFETY: CPL 0 bare metal.
    unsafe { disable_interrupts() };
    let _ = writeln!(
        serial,
        "[hal-smoke] exited UEFI Boot Services (mmap={mmap_len}B, desc={desc_size}B)"
    );

    // 3. Parse normalized UEFI memory map.
    // SAFETY: `UEFI_MMAP_BUF[..mmap_len]` was written by `GetMemoryMap`.
    let raw_mmap =
        unsafe { slice::from_raw_parts(ptr::addr_of!(UEFI_MMAP_BUF).cast::<u8>(), mmap_len) };
    let memory_map = parse_uefi_memory_map(raw_mmap, desc_size).expect("parse UEFI memory map");
    let _ = writeln!(
        serial,
        "[hal-smoke] MemoryMap: {} regions, {} MiB usable",
        memory_map.len(),
        memory_map.usable_bytes() / (1024 * 1024)
    );
    assert!(
        memory_map.usable_bytes() >= 32 * 1024 * 1024,
        "expected >= 32 MiB usable RAM"
    );

    // 4. Parse real QEMU ACPI tables (RSDP -> XSDT/RSDT -> MADT, optional SRAT, MCFG).
    // SAFETY: RSDP resides in identity-mapped ACPI reclaimable memory.
    let rsdp_bytes = unsafe { read_phys_slice(rsdp_phys, 36) };
    let rsdp = parse_rsdp(rsdp_bytes).expect("parse RSDP");
    let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
    // SAFETY: Root SDT resides in identity-mapped ACPI memory.
    let root_sdt_bytes = unsafe { read_acpi_table(root_sdt_phys) };
    let mut table_addrs = [PhysAddr::ZERO; 64];
    let table_count =
        parse_root_sdt_entries(root_sdt_bytes, &mut table_addrs).expect("parse RSDT/XSDT");
    let _ = writeln!(
        serial,
        "[hal-smoke] ACPI rev={} root={root_sdt_phys:?} ({table_count} tables)",
        rsdp.revision
    );

    let mut madt = None;
    let mut srat: Option<SratInfo> = None;
    let mut mcfg: Option<McfgInfo> = None;
    for &addr in &table_addrs[..table_count] {
        // SAFETY: Each SDT pointer came from validated RSDT/XSDT.
        let raw = unsafe { read_acpi_table(addr) };
        let Ok((hdr, _)) = parse_sdt_header(raw) else {
            continue;
        };
        match &hdr.signature {
            b"APIC" => madt = Some(parse_madt(raw).expect("parse MADT")),
            b"SRAT" => srat = Some(parse_srat(raw).expect("parse SRAT")),
            b"MCFG" => mcfg = Some(parse_mcfg(raw).expect("parse MCFG")),
            _ => {}
        }
    }
    let madt = madt.expect("MADT (APIC) table missing");
    let bsp_apic_id = cpuid_initial_apic_id();
    let topology = CpuTopology::from_acpi(&madt, srat.as_ref(), bsp_apic_id);
    let _ = writeln!(
        serial,
        "[hal-smoke] Topology: {} usable CPUs, BSP APIC={}, LAPIC={:?}, IO-APICs={}, MCFG regions={}",
        topology.num_cores(),
        bsp_apic_id,
        topology.local_apic_addr(),
        madt.io_apics().len(),
        mcfg.as_ref().map_or(0, |m| m.regions().len()),
    );
    assert!(topology.num_cores() >= 1, "expected at least 1 CPU in MADT");

    // Verify reading the real Local APIC MMIO ID register.
    // SAFETY: UEFI identity-maps the Local APIC MMIO page at `local_apic_addr`.
    let lapic = unsafe { LocalApic::new(VirtAddr::new(topology.local_apic_addr().as_u64())) };
    // SAFETY: Reading xAPIC ID register at CPL 0.
    let hw_apic_id = unsafe { lapic.apic_id() };
    assert_eq!(
        hw_apic_id, bsp_apic_id,
        "Local APIC MMIO ID must match CPUID"
    );

    // 5. Exercise PhysFrameAllocator (4 KiB + 2 MiB hugepage + double-free check).
    // SAFETY: Single-threaded BSP startup owns `FRAME_BITMAP` exclusively.
    let bitmap = unsafe { &mut *ptr::addr_of_mut!(FRAME_BITMAP) };
    let mut frames = PhysFrameAllocator::from_memory_map(&memory_map, &mut bitmap[..]);
    let initial_free = frames.free_frames();
    let f0 = frames.alloc_frame().expect("alloc 4 KiB frame");
    let huge = frames.alloc_huge_2mib().expect("alloc 2 MiB hugepage");
    assert!(huge.is_page_aligned(PageSize::Size2MiB));
    frames.dealloc_frame(f0).expect("free 4 KiB frame");
    assert_eq!(frames.dealloc_frame(f0), Err(FrameError::DoubleFree));
    frames
        .dealloc_contiguous(huge, PageSize::Size2MiB.frames_4k())
        .expect("free 2 MiB hugepage");
    assert_eq!(frames.free_frames(), initial_free);
    let _ = writeln!(
        serial,
        "[hal-smoke] PhysFrameAllocator OK ({initial_free} frames tracked, 2 MiB hugepage={huge:?})"
    );

    // 6. Exercise DirectMapFrameProvider: 1 MiB aligned shardheap-style segment +
    //    4-level PageTableMapper + ShardHeap + DmaPool on real physical RAM.
    let direct_map = DirectMapOffset::identity(4 * 1024 * 1024 * 1024);
    // SAFETY: UEFI identity-maps all RAM below 4 GiB writable.
    let mut provider = unsafe { DirectMapFrameProvider::new(&mut frames, direct_map) };

    // 1 MiB aligned zeroed segment (matches `shardheap::os::map_aligned(1 MiB, 1 MiB)`).
    let seg_1m = provider
        .map_aligned_zeroed(1024 * 1024, 1024 * 1024)
        .expect("alloc 1 MiB aligned segment");
    assert_eq!((seg_1m.as_ptr() as usize) & (1024 * 1024 - 1), 0);
    // SAFETY: Active 1 MiB mapping from `map_aligned_zeroed`.
    unsafe { provider.unmap_aligned(seg_1m, 1024 * 1024) };

    // Build a 4-level page-table hierarchy on real physical frames and verify translation.
    let root_p4 = glommio_metal_hal::paging::PageTableAccess::alloc_zeroed_table(&mut provider)
        .expect("alloc PML4");
    {
        let mut mapper = PageTableMapper::new(root_p4, &mut provider);
        let stats = mapper
            .map_range_optimal(
                VirtAddr::new(0xFFFF_8880_0000_0000),
                PhysAddr::ZERO,
                PAGE_SIZE_2M + 2 * PAGE_SIZE_4K,
                PageFlags::kernel_data(),
                has_1gib_pages(),
            )
            .expect("map_range_optimal");
        assert_eq!(stats.pages_2m, 1);
        assert_eq!(stats.pages_4k, 2);
        let (tr_phys, tr_sz, _) = mapper
            .translate(VirtAddr::new(0xFFFF_8880_0020_1234))
            .expect("translate 4 KiB page");
        assert_eq!(tr_phys, PhysAddr::new(0x0020_1234));
        assert_eq!(tr_sz, PageSize::Size4KiB);
    }

    // Exercise ShardHeap + RemoteFreeQueue on real physical RAM.
    let mut heap = ShardHeap::new(0);
    let layout = Layout::from_size_align(128, 64).unwrap();
    let p_local = heap
        .alloc(layout, &BSP_REMOTE_FREES, &mut provider)
        .expect("slab alloc 1");
    let p_remote = heap
        .alloc(layout, &BSP_REMOTE_FREES, &mut provider)
        .expect("slab alloc 2");
    // SAFETY: Both slots came from `heap` (core 0).
    unsafe {
        assert_eq!(slab_owner_core(p_local), 0);
        assert_eq!(slab_owner_core(p_remote), 0);
        ptr::write_bytes(p_local.as_ptr(), 0x5A, 128);
        heap.dealloc_local(p_local);
        BSP_REMOTE_FREES.push_remote_free(p_remote);
    }
    assert_eq!(heap.drain_remote_frees(&BSP_REMOTE_FREES), 1);
    assert_eq!(heap.live_allocations(), 0);

    // Exercise DmaPool on real physical RAM.
    let mut dma_pool = DmaPool::new(provider);
    let mut dma_buf = dma_pool.alloc_zeroed(8192).expect("alloc 8 KiB DMA buffer");
    assert_eq!(dma_buf.page_count(), 2);
    assert!(dma_buf.phys_addr().is_aligned(PAGE_SIZE_4K));
    dma_buf.as_full_slice_mut()[..8].copy_from_slice(b"GLOMMIO!");
    dma_buf.set_len(8);
    assert_eq!(dma_buf.as_slice(), b"GLOMMIO!");
    dma_pool.free(dma_buf);
    let _ = writeln!(serial, "[hal-smoke] Paging + ShardHeap + DmaPool OK");

    // 7. Install PerCpuBlock into IA32_GS_BASE and verify single-instruction `%gs:0` read.
    BSP_PER_CPU.bind_self_ptr();
    let expected_self = (&BSP_PER_CPU as *const PerCpuBlock) as usize;
    // SAFETY: CPL 0, `BSP_PER_CPU` has `'static` pinned address.
    unsafe {
        write_gs_base(expected_self as u64);
        assert_eq!(read_gs_base(), expected_self as u64);
        assert_eq!(read_per_cpu_self_ptr(), expected_self);
    }
    assert_eq!(BSP_PER_CPU.swap_executor_context(0xDEAD_BEEF), 0);
    assert_eq!(BSP_PER_CPU.executor_context(), 0xDEAD_BEEF);

    // 8. Wire `shardheap` into `glommio-metal-hal` (`PhysFrameAllocator` + `%gs:0`
    //    `PerCpuBlock::alloc_shard_ptr` + TSC clock) and exercise `#[global_allocator]`
    //    (`Vec`, `Box`, `String`, `BTreeMap`) plus `LocalHeap`, `with_region`,
    //    `Arena`, `Reap`, and `StackArena` live on bare-metal physical RAM.
    // SAFETY: UEFI identity-maps RAM below 4 GiB writable, `BSP_PER_CPU` is bound
    // in `IA32_GS_BASE`, and execution is single-threaded with interrupts masked.
    unsafe {
        install_shardheap(frames, direct_map, None);
    }
    let cal = calibrate_tsc_from_cpuid()
        .unwrap_or_else(|| TscCalibration::from_hz(2_000_000_000).unwrap());
    assert!(install_shardheap_clock(cal, rdtsc()));

    // 8a. Global `alloc` collections through `#[global_allocator] ShardAlloc`.
    {
        let mut v: Vec<u64> = Vec::new();
        for i in 0..4096u64 {
            v.push(i.wrapping_mul(31));
        }
        assert_eq!(v.len(), 4096);
        assert_eq!(v[4095], 4095 * 31);

        let boxed = Box::new([0xA5u8; 4096]);
        assert_eq!(boxed[0], 0xA5);
        assert_eq!(boxed[4095], 0xA5);

        let mut s = String::from("glommio-metal-hal + ");
        s.push_str("shardheap");
        assert_eq!(s.as_str(), "glommio-metal-hal + shardheap");

        let mut map = BTreeMap::new();
        for k in 0..64u32 {
            map.insert(k, k * k);
        }
        assert_eq!(map.get(&63), Some(&3969));
        assert!(ShardAlloc::stats().allocated_bytes >= 32_768);
    }
    let gs_shard_ptr = BSP_PER_CPU.alloc_shard_ptr();
    assert_ne!(
        gs_shard_ptr, 0,
        "ShardAlloc must record its per-CPU shard pointer in PerCpuBlock"
    );

    // 8b. Explicit `!Send` `LocalHeap`, `Arena`, `Reap`, and `StackArena`.
    {
        let local = LocalHeap::new();
        let mut lv: Vec<u64, &LocalHeap> = Vec::new_in(&local);
        for i in 0..1024u64 {
            lv.push(i + 1);
        }
        assert_eq!(lv.iter().sum::<u64>(), 1024 * 1025 / 2);

        let arena = Arena::new_in(&local);
        let ab = arena
            .allocate(Layout::from_size_align(512, 64).unwrap())
            .expect("Arena alloc");
        assert_eq!(ab.as_ptr().cast::<u8>().addr() % 64, 0);

        let reap = local.reap();
        let rb = reap
            .allocate(Layout::from_size_align(256, 16).unwrap())
            .expect("Reap alloc");
        // SAFETY: allocated from `reap` above.
        unsafe { reap.deallocate(rb.cast(), Layout::from_size_align(256, 16).unwrap()) };

        let mut stack_buf = [MaybeUninit::<u8>::uninit(); 256];
        let stack_arena = StackArena::with_fallback(&mut stack_buf, &local);
        let s_in = stack_arena
            .allocate(Layout::from_size_align(128, 8).unwrap())
            .expect("StackArena in-buffer alloc");
        assert!(stack_arena.contains(s_in.as_ptr().cast()));
        let s_spill = stack_arena
            .allocate(Layout::from_size_align(512, 8).unwrap())
            .expect("StackArena fallback alloc");
        assert!(!stack_arena.contains(s_spill.as_ptr().cast()));
        // SAFETY: allocated from `stack_arena` above.
        unsafe {
            stack_arena.deallocate(s_spill.cast(), Layout::from_size_align(512, 8).unwrap());
            stack_arena.deallocate(s_in.cast(), Layout::from_size_align(128, 8).unwrap());
        }
    }

    // 8c. Fixed DMA-pinnable 4 MiB region via `LocalHeap::with_region`.
    {
        let reg_heap = LocalHeap::with_region(4 << 20, HugePages::Auto)
            .expect("LocalHeap::with_region(4 MiB)");
        let mut dma_vec: Vec<u8, &LocalHeap> = Vec::with_capacity_in(65_536, &reg_heap);
        dma_vec.resize(65_536, 0xCC);
        assert!(reg_heap.in_region(dma_vec.as_ptr()));
        assert_eq!(dma_vec[65_535], 0xCC);
    }

    // 8d. Shared frame pool still serves kernel physical page requests cleanly.
    let shared_frame_ok = with_frame_provider(|p| {
        let (virt, phys) = p.alloc_pages(2).expect("shared frame alloc");
        assert!(phys.is_aligned(PAGE_SIZE_4K));
        // SAFETY: active 2-page allocation from `p`.
        unsafe { p.free_pages(virt, phys, 2) };
        true
    });
    assert_eq!(shared_frame_ok, Some(true));

    ShardAlloc::maintain();
    ShardAlloc::trim();
    let _ = writeln!(
        serial,
        "[hal-smoke] shardheap GlobalAlloc + LocalHeap + Region(4MiB) + Arena + Reap + StackArena OK (gs_shard={gs_shard_ptr:#x})"
    );

    // 9. Verify RDTSC + CR3 + CPUID capabilities.
    let t0 = rdtsc();
    let t1 = rdtsc();
    assert!(t1 >= t0, "RDTSC went backwards");
    // SAFETY: CPL 0 CR3 read.
    let active_cr3 = unsafe { read_cr3() };
    let _ = writeln!(
        serial,
        "[hal-smoke] GS_BASE={expected_self:#x} CR3={active_cr3:?} RDTSC={t1} cpuid_tsc={:?} inv_tsc={} tsc_dl={}",
        calibrate_tsc_from_cpuid().map(|c| c.freq_hz()),
        has_invariant_tsc(),
        has_tsc_deadline()
    );

    let _ = writeln!(serial, "GLOMMIO_METAL_HAL_SMOKE_PASS");
    // SAFETY: Exit QEMU cleanly with status 33 (`(0x10 << 1) | 1`).
    unsafe { qemu_debug_exit(EXIT_SUCCESS_CODE) }
}
