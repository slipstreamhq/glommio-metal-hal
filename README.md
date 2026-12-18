# `glommio-metal-hal`

Pure-Rust `#![no_std]` bare-metal Hardware Abstraction Layer (Layer 0) for thread-per-core Glommio runtimes.

Zero external dependencies. Compiles for `x86_64-unknown-none`, `x86_64-unknown-uefi`, `aarch64-unknown-none`, and Linux/macOS hosts for full unit and stress testing.

## Modules

- **`addr`** (`#![forbid(unsafe_code)]`): `PhysAddr`, `VirtAddr`, `PageSize` (`4 KiB`, `2 MiB`, `1 GiB`), canonical checks, and O(1) `DirectMapOffset` translation.
- **`memory_map`** (`#![forbid(unsafe_code)]`): Fixed-capacity early-boot `MemoryMap` with overlap resolution (non-usable regions take precedence over usable RAM), coalescing, and NUMA range tagging.
- **`frame_alloc`** (`#![forbid(unsafe_code)]`): Bitmap `PhysFrameAllocator` supporting 4 KiB frames, aligned contiguous runs (2 MiB hugepages and DMA descriptor rings), NUMA-local preference, and double-free detection.
- **`paging`** (`#![forbid(unsafe_code)]`): x86_64 4-level page-table flags, `PageTable`, `PageTableMapper` (1 GiB / 2 MiB / 4 KiB optimal range mapping, unmapping, and translation walk) over an abstract `PageTableAccess` trait.
- **`acpi`** (`#![forbid(unsafe_code)]`): Zero-allocation, checksum-verified parser for ACPI 1.0/2.0 RSDP, RSDT/XSDT, MADT (xAPIC + x2APIC + IO-APIC), SRAT (CPU and RAM NUMA affinity), and MCFG (PCIe ECAM regions).
- **`tsc`** (`#![forbid(unsafe_code)]`): Overflow-free 128-bit fixed-point `TscCalibration` (`CPUID 0x15`/`0x16` and reference-sample calibration), `HardwareInstant`, and `CalibratedClock`.
- **`per_cpu`** (`#![forbid(unsafe_code)]`): 64-byte-aligned `PerCpuBlock` with self-pointer at offset 0 (`%gs:0` / `TPIDR_EL1`), `executor_context` slot for `glommio-core`, preemption flag, and wake state.
- **`ipi`** (`#![forbid(unsafe_code)]`): C++20/RC11 Dekker `IpiWakeNotifier` over an `IpiSender` trait, replacing Linux `eventfd` with Local APIC IPIs.
- **`slab`**: Per-core `ShardHeap` (power-of-two slab classes 16 B..2048 B with lock-free cross-core MPSC remote-free Treiber stack) and `DmaPool` / `DmaBuffer`.
- **`boot_info`** (`#![forbid(unsafe_code)]`): Normalized `BootInfo` and `FramebufferInfo`.
- **`uefi_abi`**: Minimal zero-dependency UEFI 2.x ABI definitions (`SystemTable`, `BootServices`, `ConfigurationTable`, `MemoryDescriptor`, `MemoryType`).
- **`arch::x86_64`** & **`arch::aarch64`**: Audited architecture primitives (`rdtsc`/`rdtscp`, CPUID, `GS_BASE`, `CR3`/`INVLPG`, xAPIC/x2APIC, `sti; hlt`, `rdrand`/`rdseed`, COM1 16550 UART, QEMU `isa-debug-exit`, `CNTVCT_EL0`/`CNTFRQ_EL0`, `TPIDR_EL1`, `WFI`/`WFE`/`SEV`, PSCI, PL011 UART).

## `shardheap` Integration (`shardheap-bridge/`)

The companion crate `glommio-metal-shardheap` (in `shardheap-bridge/`, Rust 1.100+) wires [`shardheap`](https://github.com/dahankzter/shardheap) (`LocalHeap`, `LocalHeap::with_region`, `Arena`, `Reap`, `StackArena`, and `#[global_allocator] ShardAlloc`) directly onto `glommio-metal-hal`:

- Page mapping (`map_aligned` / `unmap`) via a spin-locked `PhysFrameAllocator` + `DirectMapOffset` (shared with kernel page tables and DMA pools via `with_frame_provider`).
- Per-CPU shard record slot via `%gs:0` (`IA32_GS_BASE` on `x86_64`) or `TPIDR_EL1` (`aarch64`) inside `PerCpuBlock::alloc_shard_ptr`.
- Lock-free monotonic purge clock via `TscCalibration`.

The core `glommio-metal-hal` crate itself keeps zero external dependencies and MSRV 1.92.

## Verification

```bash
# Host unit & concurrency stress tests
cargo test

# Pure no_std (without alloc) and bare-metal target builds
cargo check --no-default-features
cargo check --target x86_64-unknown-none --no-default-features
cargo check --target x86_64-unknown-none
cargo check --target x86_64-unknown-uefi
cargo check --target aarch64-unknown-none

# Live headless QEMU + OVMF x86_64 UEFI boot smoke test
./scripts/run-qemu-smoke.sh

# Lints and docs
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## License

Dual-licensed under Apache-2.0 OR MIT.
