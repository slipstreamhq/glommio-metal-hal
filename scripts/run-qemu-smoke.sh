#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVMF_BIOS="${OVMF_BIOS:-}"
OVMF_CODE="${OVMF_CODE:-}"
OVMF_VARS="${OVMF_VARS:-}"

if [[ -z "$OVMF_BIOS" && -z "$OVMF_CODE" ]]; then
    for cand in /usr/share/edk2/x64/OVMF.4m.fd /usr/share/ovmf/OVMF.fd /usr/share/OVMF/OVMF.fd; do
        if [[ -f "$cand" ]]; then
            OVMF_BIOS="$cand"
            break
        fi
    done
fi

if [[ -z "$OVMF_BIOS" && -z "$OVMF_CODE" ]]; then
    for cand in /usr/share/edk2/x64/OVMF_CODE.4m.fd /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd; do
        if [[ -f "$cand" ]]; then
            OVMF_CODE="$cand"
            break
        fi
    done
    for cand in /usr/share/edk2/x64/OVMF_VARS.4m.fd /usr/share/OVMF/OVMF_VARS_4M.fd /usr/share/OVMF/OVMF_VARS.fd; do
        if [[ -f "$cand" ]]; then
            OVMF_VARS="$cand"
            break
        fi
    done
fi

if [[ -z "$OVMF_BIOS" && -z "$OVMF_CODE" ]]; then
    echo "error: OVMF firmware not found (set OVMF_BIOS or OVMF_CODE)" >&2
    exit 1
fi

echo "==> Building glommio-metal-smoke for x86_64-unknown-uefi"
cargo build \
    --manifest-path "$ROOT_DIR/qemu-smoke/Cargo.toml" \
    --target x86_64-unknown-uefi

EFI_BIN="$ROOT_DIR/qemu-smoke/target/x86_64-unknown-uefi/debug/glommio-metal-smoke.efi"
ESP_DIR="$(mktemp -d)"
VARS_COPY="$(mktemp)"
LOG_FILE="$(mktemp)"
trap 'rm -rf "$ESP_DIR" "$VARS_COPY" "$LOG_FILE"' EXIT

mkdir -p "$ESP_DIR/EFI/BOOT"
cp "$EFI_BIN" "$ESP_DIR/EFI/BOOT/BOOTX64.EFI"

QEMU_FW_ARGS=()
if [[ -n "$OVMF_BIOS" ]]; then
    QEMU_FW_ARGS=(-bios "$OVMF_BIOS")
else
    QEMU_FW_ARGS=(-drive "if=pflash,unit=0,format=raw,readonly=on,file=$OVMF_CODE")
    if [[ -n "$OVMF_VARS" && -f "$OVMF_VARS" ]]; then
        cp "$OVMF_VARS" "$VARS_COPY"
        QEMU_FW_ARGS+=(-drive "if=pflash,unit=1,format=raw,file=$VARS_COPY")
    fi
fi

QEMU_ACCEL_ARGS=(-cpu qemu64,+rdrand)
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    QEMU_ACCEL_ARGS=(-enable-kvm -cpu host)
fi

echo "==> Booting in QEMU (q35, 4 vCPUs, 256 MiB RAM, OVMF)"
set +e
timeout 20s qemu-system-x86_64 \
    -machine q35 \
    "${QEMU_ACCEL_ARGS[@]}" \
    -smp 4 \
    -m 256M \
    -vga none \
    -display none \
    -monitor none \
    -serial stdio \
    -net none \
    -no-reboot \
    "${QEMU_FW_ARGS[@]}" \
    -drive "if=none,id=esp,format=raw,file=fat:rw:$ESP_DIR" \
    -device virtio-blk-pci,drive=esp,bootindex=1 \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
    </dev/null >"$LOG_FILE" 2>&1
RC=$?
set -e

cat "$LOG_FILE"

if [[ "$RC" -ne 33 ]]; then
    echo "error: QEMU exited with code $RC (expected 33 from isa-debug-exit 0x10)" >&2
    exit 1
fi

if ! grep -q "GLOMMIO_METAL_HAL_SMOKE_PASS" "$LOG_FILE"; then
    echo "error: GLOMMIO_METAL_HAL_SMOKE_PASS marker missing from serial output" >&2
    exit 1
fi

echo "==> QEMU UEFI bare-metal smoke test PASSED!"
