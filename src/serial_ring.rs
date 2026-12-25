//! Pure-safe `#![forbid(unsafe_code)]` non-blocking serial ring buffer.
//!
//! Decouples hot-path bare-metal logging from slow 115200-baud UART TX FIFOs:
//! producers copy bytes into an in-RAM atomic ring in nanoseconds (dropping
//! overflow bytes cleanly via `dropped_bytes` instead of spinning on UART
//! hardware), while an opportunistic reactor/idle hook drains bytes using
//! non-blocking `try_write_byte` whenever the UART TX FIFO has space.

#![forbid(unsafe_code)]

use core::{
    fmt,
    sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
};

/// Default ring buffer capacity (16 KiB).
pub const DEFAULT_SERIAL_RING_CAPACITY: usize = 16 * 1024;

/// Bounded wait ceiling when acquiring the in-RAM producer commit flag so a
/// panic/crash handler can never deadlock even if another core faulted mid-write.
const MAX_PRODUCER_SPINS: u32 = 256;

/// Lock-free / bounded-non-blocking serial console ring buffer (`#![forbid(unsafe_code)]`).
///
/// Capacity `N` should be a power of two (`>= 64`).
pub struct SerialRingBuffer<const N: usize = DEFAULT_SERIAL_RING_CAPACITY> {
    buf: [AtomicU8; N],
    head: AtomicUsize,
    tail: AtomicUsize,
    writer_busy: AtomicBool,
    dropped_bytes: AtomicU64,
}

impl<const N: usize> fmt::Debug for SerialRingBuffer<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SerialRingBuffer")
            .field("capacity", &N)
            .field("buffered", &self.len())
            .field("dropped_bytes", &self.dropped_bytes())
            .finish()
    }
}

impl<const N: usize> Default for SerialRingBuffer<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> SerialRingBuffer<N> {
    /// Creates an empty [`SerialRingBuffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buf: [const { AtomicU8::new(0) }; N],
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            writer_busy: AtomicBool::new(false),
            dropped_bytes: AtomicU64::new(0),
        }
    }

    /// Number of bytes currently buffered awaiting UART drain.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail).min(N)
    }

    /// Returns `true` if no bytes are currently buffered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total bytes dropped due to ring overflow or bounded producer contention.
    #[inline]
    #[must_use]
    pub fn dropped_bytes(&self) -> u64 {
        self.dropped_bytes.load(Ordering::Relaxed)
    }

    /// Appends up to `bytes.len()` bytes into RAM without touching UART hardware.
    ///
    /// Returns the number of bytes enqueued; any excess bytes are counted in
    /// [`Self::dropped_bytes`].
    pub fn push_bytes(&self, bytes: &[u8]) -> usize {
        if bytes.is_empty() || N == 0 {
            return 0;
        }
        let mut acquired = false;
        for _ in 0..MAX_PRODUCER_SPINS {
            if self
                .writer_busy
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                acquired = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !acquired {
            self.dropped_bytes
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return 0;
        }

        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let free = N.saturating_sub(used);
        let take = bytes.len().min(free);
        for (i, &b) in bytes[..take].iter().enumerate() {
            let slot = head.wrapping_add(i) % N;
            self.buf[slot].store(b, Ordering::Relaxed);
        }
        self.head.store(head.wrapping_add(take), Ordering::Release);
        self.writer_busy.store(false, Ordering::Release);

        let dropped = bytes.len().saturating_sub(take);
        if dropped > 0 {
            self.dropped_bytes
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        take
    }

    /// Appends UTF-8 string bytes (expanding `\n` -> `\r\n`) without blocking.
    pub fn push_str(&self, s: &str) -> usize {
        let mut written = 0usize;
        for chunk in s.split_inclusive('\n') {
            if let Some(prefix) = chunk.strip_suffix('\n') {
                written += self.push_bytes(prefix.as_bytes());
                written += self.push_bytes(b"\r\n");
            } else {
                written += self.push_bytes(chunk.as_bytes());
            }
        }
        written
    }

    /// Drains up to `max_bytes` into a non-blocking UART sink `try_write_byte`.
    ///
    /// Stops immediately on the first `false` returned by `try_write_byte` so
    /// the caller never spins on a full UART TX FIFO.
    pub fn drain_to(&self, mut try_write_byte: impl FnMut(u8) -> bool, max_bytes: usize) -> usize {
        if N == 0 || max_bytes == 0 {
            return 0;
        }
        let mut tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let mut drained = 0usize;
        while drained < max_bytes && tail != head {
            let byte = self.buf[tail % N].load(Ordering::Relaxed);
            if !try_write_byte(byte) {
                break;
            }
            tail = tail.wrapping_add(1);
            drained += 1;
        }
        if drained > 0 {
            self.tail.store(tail, Ordering::Release);
        }
        drained
    }

    /// Returns a [`fmt::Write`] adapter pushing formatted output into this ring.
    #[inline]
    pub const fn writer(&self) -> SerialRingWriter<'_, N> {
        SerialRingWriter { ring: self }
    }
}

/// Zero-allocation [`fmt::Write`] handle backed by [`SerialRingBuffer`].
#[derive(Debug)]
pub struct SerialRingWriter<'a, const N: usize = DEFAULT_SERIAL_RING_CAPACITY> {
    ring: &'a SerialRingBuffer<N>,
}

impl<const N: usize> fmt::Write for SerialRingWriter<'_, N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let _ = self.ring.push_str(s);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::fmt::Write as _;

    use super::*;

    #[test]
    fn non_blocking_ring_handles_wraparound_overflow_and_partial_drain() {
        let ring: SerialRingBuffer<16> = SerialRingBuffer::new();
        assert_eq!(ring.push_bytes(b"hello world!"), 12);
        assert_eq!(ring.len(), 12);
        assert_eq!(ring.dropped_bytes(), 0);

        // Overflow drops excess bytes without blocking.
        assert_eq!(ring.push_bytes(b"12345678"), 4);
        assert_eq!(ring.len(), 16);
        assert_eq!(ring.dropped_bytes(), 4);

        // Partial drain stops cleanly when UART FIFO reports full.
        let mut out = Vec::new();
        let drained = ring.drain_to(
            |b| {
                if out.len() < 5 {
                    out.push(b);
                    true
                } else {
                    false
                }
            },
            16,
        );
        assert_eq!(drained, 5);
        assert_eq!(&out, b"hello");

        // Wrap-around push & full drain.
        let _ = write!(ring.writer(), "!\n");
        let drained2 = ring.drain_to(
            |b| {
                out.push(b);
                true
            },
            32,
        );
        assert_eq!(drained2, 14);
        assert_eq!(&out, b"hello world!1234!\r\n");
        assert!(ring.is_empty());
    }
}
