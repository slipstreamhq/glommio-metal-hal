//! Safe, bounds-checked frame-pointer stack unwinder (`RBP` on `x86_64`, `X29`
//! on `aarch64`) for bare-metal panic and CPU exception crash dumps.
//!
//! Enforces 8-byte alignment, strict stack bounds `[stack_lo, stack_hi - 16]`,
//! and strictly increasing frame pointers (`next_fp > cur_fp`) so a corrupted
//! or cyclic stack can never cause an infinite loop or nested page fault inside
//! the crash handler.

use core::fmt;

/// Maximum number of return addresses captured in one crash backtrace.
pub const MAX_BACKTRACE_FRAMES: usize = 16;

/// Captured return-address backtrace (zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BacktraceFrames {
    /// Captured return instruction pointers (innermost frame first).
    pub pcs: [u64; MAX_BACKTRACE_FRAMES],
    /// Number of valid entries in [`Self::pcs`].
    pub len: usize,
}

impl Default for BacktraceFrames {
    fn default() -> Self {
        Self::new()
    }
}

impl BacktraceFrames {
    /// Creates an empty backtrace.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pcs: [0; MAX_BACKTRACE_FRAMES],
            len: 0,
        }
    }

    /// Returns the valid slice of captured return addresses.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.pcs[..self.len]
    }

    /// Formats each captured frame as `#i 0x<pc> (+0x<offset>)` relative to `image_base`.
    pub fn format_relative(&self, image_base: u64, out: &mut impl fmt::Write) -> fmt::Result {
        for (i, &pc) in self.as_slice().iter().enumerate() {
            if image_base != 0 && pc >= image_base {
                writeln!(out, "  #{i:02} {pc:#018x} (+{:#x})", pc - image_base)?;
            } else {
                writeln!(out, "  #{i:02} {pc:#018x}")?;
            }
        }
        Ok(())
    }
}

/// Pure, bounds-checked frame-pointer chain walker parameterized over a
/// `read_u64` memory reader so host tests can exercise valid, truncated,
/// misaligned, and cyclic stacks safely.
///
/// Both `x86_64` (`[rbp] = prev_rbp, [rbp + 8] = ret_rip`) and `aarch64`
/// (`[x29] = prev_x29, [x29 + 8] = ret_lr`) share the identical 16-byte frame
/// record layout.
pub fn walk_frame_chain(
    initial_fp: u64,
    stack_lo: u64,
    stack_hi: u64,
    mut read_u64: impl FnMut(u64) -> Option<u64>,
) -> BacktraceFrames {
    let mut frames = BacktraceFrames::new();
    if stack_hi <= stack_lo || stack_hi - stack_lo < 16 {
        return frames;
    }
    let max_fp = stack_hi - 16;
    let mut fp = initial_fp;

    while frames.len < MAX_BACKTRACE_FRAMES {
        if fp == 0 || (fp & 7) != 0 || fp < stack_lo || fp > max_fp {
            break;
        }
        let Some(next_fp) = read_u64(fp) else {
            break;
        };
        let Some(ret_pc) = read_u64(fp + 8) else {
            break;
        };
        if ret_pc == 0 {
            break;
        }
        frames.pcs[frames.len] = ret_pc;
        frames.len += 1;

        // Require strictly upward progression to defeat stack cycles and wild pointers.
        if next_fp <= fp {
            break;
        }
        fp = next_fp;
    }
    frames
}

/// Walks a live bare-metal stack starting at `initial_fp` bounded strictly to
/// `[stack_lo, stack_hi)`.
///
/// # Safety
///
/// Every 8-byte-aligned address in `[stack_lo, stack_hi)` must be mapped
/// readable in the active address space.
pub unsafe fn capture_stack_backtrace(
    initial_fp: u64,
    stack_lo: u64,
    stack_hi: u64,
) -> BacktraceFrames {
    walk_frame_chain(initial_fp, stack_lo, stack_hi, |addr| {
        let ptr = core::ptr::with_exposed_provenance::<u64>(addr as usize);
        // SAFETY: Caller guarantees `[stack_lo, stack_hi)` is mapped readable
        // and `walk_frame_chain` verified 8-byte alignment and `[stack_lo, stack_hi - 16]`.
        Some(unsafe { core::ptr::read_volatile(ptr) })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_valid_frame_chain_and_stops_on_cycle_or_out_of_bounds() {
        let mut stack = [0u64; 32]; // 256 bytes at synthetic base 0x1_0000
        let base = 0x1_0000u64;
        let top = base + (stack.len() as u64) * 8;

        // Frame 0 at index 2 (base + 16) -> next_fp = base + 48, ret = 0x401000
        stack[2] = base + 48;
        stack[3] = 0x401000;
        // Frame 1 at index 6 (base + 48) -> next_fp = base + 96, ret = 0x402000
        stack[6] = base + 96;
        stack[7] = 0x402000;
        // Frame 2 at index 12 (base + 96) -> cycle back to base + 48!
        stack[12] = base + 48;
        stack[13] = 0x403000;

        let read = |addr: u64| -> Option<u64> {
            let idx = usize::try_from((addr - base) / 8).ok()?;
            stack.get(idx).copied()
        };

        let bt = walk_frame_chain(base + 16, base, top, read);
        assert_eq!(bt.as_slice(), &[0x401000, 0x402000, 0x403000]);

        // Misaligned fp returns empty immediately.
        assert!(walk_frame_chain(base + 19, base, top, read).as_slice().is_empty());
        // Out-of-bounds fp returns empty immediately.
        assert!(walk_frame_chain(base - 8, base, top, read).as_slice().is_empty());
    }
}
