//! Overflow-free 128-bit fixed-point hardware counter calibration (`RDTSC` on
//! x86_64, `CNTVCT_EL0` on aarch64), [`HardwareInstant`], and [`CalibratedClock`].
//!
//! Storing raw counter ticks in [`HardwareInstant`] keeps hot-path deadline
//! comparisons (`now >= deadline`) a single `u64` comparison with zero division
//! or scaling, matching `glommio_core::time::MonotonicInstant`.

#![forbid(unsafe_code)]

use core::time::Duration;

const NANOS_PER_SEC: u128 = 1_000_000_000;

/// Raw monotonic hardware counter timestamp (ticks since boot/reset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct HardwareInstant(u64);

impl HardwareInstant {
    /// Zero tick counter.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw monotonic counter reading.
    #[inline]
    pub const fn from_ticks(ticks: u64) -> Self {
        Self(ticks)
    }

    /// Returns the raw monotonic tick count.
    #[inline]
    pub const fn as_ticks(self) -> u64 {
        self.0
    }

    /// Checked addition of `delta_ticks`.
    #[inline]
    pub const fn checked_add_ticks(self, delta_ticks: u64) -> Option<Self> {
        match self.0.checked_add(delta_ticks) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked subtraction of `delta_ticks`.
    #[inline]
    pub const fn checked_sub_ticks(self, delta_ticks: u64) -> Option<Self> {
        match self.0.checked_sub(delta_ticks) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Tick difference `self - earlier`, or `None` if `earlier > self`.
    #[inline]
    pub const fn checked_ticks_since(self, earlier: Self) -> Option<u64> {
        self.0.checked_sub(earlier.0)
    }

    /// Saturating tick difference `self - earlier`.
    #[inline]
    pub const fn saturating_ticks_since(self, earlier: Self) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}

/// Fixed-point `(ticks * mult) >> shift` calibration converting raw hardware
/// counter ticks to nanoseconds (and back) without runtime 64-bit division.
///
/// Supports counter frequencies from `100 kHz` up to `20 GHz` with sub-nanosecond
/// accuracy and 128-bit intermediate products so multi-decade uptimes never
/// overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TscCalibration {
    freq_hz: u64,
    ns_per_tick_mult: u64,
    ns_per_tick_shift: u32,
}

impl TscCalibration {
    /// Minimum supported hardware counter frequency (100 kHz).
    pub const MIN_FREQ_HZ: u64 = 100_000;
    /// Maximum supported hardware counter frequency (20 GHz).
    pub const MAX_FREQ_HZ: u64 = 20_000_000_000;

    /// Builds a [`TscCalibration`] from a known monotonic counter frequency in Hz.
    ///
    /// Returns `None` if `freq_hz` is outside `[Self::MIN_FREQ_HZ, Self::MAX_FREQ_HZ]`.
    pub const fn from_hz(freq_hz: u64) -> Option<Self> {
        if freq_hz < Self::MIN_FREQ_HZ || freq_hz > Self::MAX_FREQ_HZ {
            return None;
        }
        // Choose the largest shift `<= 62` such that the rounded fixed-point
        // multiplier fits in `u64`, maximizing precision across 100 kHz..20 GHz.
        // Because `ticks: u64` and `mult: u64`, `ticks * mult + (1 << (shift-1))`
        // can never overflow `u128`.
        let denom = freq_hz as u128;
        let mut shift: u32 = 62;
        let mult = loop {
            let num = NANOS_PER_SEC << shift;
            let m = (num + denom / 2) / denom;
            if m <= (u64::MAX as u128) {
                break m;
            }
            if shift == 1 {
                return None;
            }
            shift -= 1;
        };
        if mult == 0 {
            return None;
        }
        Some(Self {
            freq_hz,
            ns_per_tick_mult: mult as u64,
            ns_per_tick_shift: shift,
        })
    }

    /// Computes calibration from Intel/AMD `CPUID` leaf `0x15`
    /// (`eax` = denominator, `ebx` = numerator, `ecx` = crystal clock Hz).
    ///
    /// Returns `None` if any required field is zero or overflows.
    pub const fn from_cpuid_15(
        eax_denom: u32,
        ebx_numer: u32,
        ecx_crystal_hz: u32,
    ) -> Option<Self> {
        if eax_denom == 0 || ebx_numer == 0 || ecx_crystal_hz == 0 {
            return None;
        }
        let hz = (ecx_crystal_hz as u128) * (ebx_numer as u128) / (eax_denom as u128);
        if hz > (u64::MAX as u128) {
            return None;
        }
        Self::from_hz(hz as u64)
    }

    /// Computes calibration from `CPUID` leaf `0x16` base processor frequency
    /// (`eax & 0xFFFF` in MHz) as a fallback when leaf `0x15` omits crystal Hz.
    pub const fn from_cpuid_16(base_mhz: u32) -> Option<Self> {
        let mhz = (base_mhz & 0xFFFF) as u64;
        if mhz == 0 {
            return None;
        }
        match mhz.checked_mul(1_000_000) {
            Some(hz) => Self::from_hz(hz),
            None => None,
        }
    }

    /// Computes calibration from a measured `(delta_ticks, elapsed_ns)` sample
    /// (for example against the ACPI PM timer, HPET, or PIT).
    pub const fn from_reference_sample(delta_ticks: u64, elapsed_ns: u64) -> Option<Self> {
        if delta_ticks == 0 || elapsed_ns == 0 {
            return None;
        }
        let num = (delta_ticks as u128) * NANOS_PER_SEC;
        let denom = elapsed_ns as u128;
        let hz = (num + denom / 2) / denom;
        if hz > (u64::MAX as u128) {
            return None;
        }
        Self::from_hz(hz as u64)
    }

    /// Calibrated counter frequency in Hz.
    #[inline]
    pub const fn freq_hz(self) -> u64 {
        self.freq_hz
    }

    /// Converts a tick delta to nanoseconds using overflow-free 128-bit
    /// fixed-point scaling, saturating at `u64::MAX`.
    #[inline]
    pub const fn ticks_to_nanos(self, ticks: u64) -> u64 {
        let half = 1u128 << (self.ns_per_tick_shift - 1);
        let prod = (ticks as u128) * (self.ns_per_tick_mult as u128) + half;
        let ns = prod >> self.ns_per_tick_shift;
        if ns > (u64::MAX as u128) {
            u64::MAX
        } else {
            ns as u64
        }
    }

    /// Converts a tick delta to milliseconds (suitable for allocator purge
    /// epochs such as `shardheap::os::now_ms`).
    #[inline]
    pub const fn ticks_to_millis(self, ticks: u64) -> u64 {
        self.ticks_to_nanos(ticks) / 1_000_000
    }

    /// Converts a tick delta to a [`Duration`].
    #[inline]
    pub const fn ticks_to_duration(self, ticks: u64) -> Duration {
        let half = 1u128 << (self.ns_per_tick_shift - 1);
        let prod = (ticks as u128) * (self.ns_per_tick_mult as u128) + half;
        let ns = prod >> self.ns_per_tick_shift;
        let secs = (ns / NANOS_PER_SEC) as u64;
        let subsec = (ns % NANOS_PER_SEC) as u32;
        Duration::new(secs, subsec)
    }

    /// Converts a [`Duration`] into hardware counter ticks (rounding up to
    /// ensure timers never fire before the requested duration), returning
    /// `None` on `u64` overflow.
    #[inline]
    pub const fn duration_to_ticks(self, dur: Duration) -> Option<u64> {
        let ns = dur.as_nanos();
        let Some(prod) = ns.checked_mul(self.freq_hz as u128) else {
            return None;
        };
        let ticks = prod.div_ceil(NANOS_PER_SEC);
        if ticks > (u64::MAX as u128) {
            None
        } else {
            Some(ticks as u64)
        }
    }

    /// Computes a deadline [`HardwareInstant`] `dur` after `base`, returning
    /// `None` on overflow.
    #[inline]
    pub const fn deadline_after(
        self,
        base: HardwareInstant,
        dur: Duration,
    ) -> Option<HardwareInstant> {
        let Some(delta) = self.duration_to_ticks(dur) else {
            return None;
        };
        base.checked_add_ticks(delta)
    }
}

/// Raw monotonic tick counter source (`RDTSC`, `CNTVCT_EL0`, or a mock in
/// host tests).
pub trait TickSource {
    /// Reads the current monotonic hardware counter value.
    fn read_ticks(&self) -> u64;
}

/// Monotonic clock pairing a [`TickSource`] with a [`TscCalibration`].
#[derive(Debug, Clone, Copy)]
pub struct CalibratedClock<S: TickSource> {
    source: S,
    calibration: TscCalibration,
    boot_ticks: u64,
}

impl<S: TickSource> CalibratedClock<S> {
    /// Creates a [`CalibratedClock`] anchored at `source.read_ticks()`.
    pub fn new(source: S, calibration: TscCalibration) -> Self {
        let boot_ticks = source.read_ticks();
        Self {
            source,
            calibration,
            boot_ticks,
        }
    }

    /// Returns the underlying [`TscCalibration`].
    #[inline]
    pub const fn calibration(&self) -> TscCalibration {
        self.calibration
    }

    /// Returns the current [`HardwareInstant`].
    #[inline]
    pub fn now(&self) -> HardwareInstant {
        HardwareInstant::from_ticks(self.source.read_ticks())
    }

    /// Elapsed nanoseconds since this clock was initialized.
    #[inline]
    pub fn uptime_nanos(&self) -> u64 {
        let delta = self.source.read_ticks().saturating_sub(self.boot_ticks);
        self.calibration.ticks_to_nanos(delta)
    }

    /// Elapsed milliseconds since this clock was initialized.
    #[inline]
    pub fn uptime_millis(&self) -> u64 {
        let delta = self.source.read_ticks().saturating_sub(self.boot_ticks);
        self.calibration.ticks_to_millis(delta)
    }

    /// Computes `self.now() + dur` in raw hardware ticks.
    #[inline]
    pub fn deadline_from_now(&self, dur: Duration) -> Option<HardwareInstant> {
        self.calibration.deadline_after(self.now(), dur)
    }

    /// Returns elapsed [`Duration`] between `earlier` and `later`.
    #[inline]
    pub fn elapsed_between(&self, earlier: HardwareInstant, later: HardwareInstant) -> Duration {
        self.calibration
            .ticks_to_duration(later.saturating_ticks_since(earlier))
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    struct MockTicks(Cell<u64>);

    impl TickSource for &MockTicks {
        fn read_ticks(&self) -> u64 {
            self.0.get()
        }
    }

    #[test]
    fn cpuid_and_reference_calibration_accuracy() {
        // 24 MHz crystal * 125 / 1 = 3.0 GHz
        let cal = TscCalibration::from_cpuid_15(1, 125, 24_000_000).unwrap();
        assert_eq!(cal.freq_hz(), 3_000_000_000);
        assert_eq!(cal.ticks_to_nanos(3_000_000_000), 1_000_000_000);
        assert_eq!(cal.ticks_to_millis(3_000_000_000), 1_000);
        assert_eq!(
            cal.duration_to_ticks(Duration::from_millis(10)),
            Some(30_000_000)
        );

        // ARM Generic Timer at 24 MHz
        let arm = TscCalibration::from_hz(24_000_000).unwrap();
        assert_eq!(arm.ticks_to_duration(24_000_000), Duration::from_secs(1));
        assert_eq!(arm.duration_to_ticks(Duration::from_nanos(1)), Some(1)); // rounds up

        // Reference sample calibration: 25_000_000 ticks over 10 ms = 2.5 GHz
        let sample = TscCalibration::from_reference_sample(25_000_000, 10_000_000).unwrap();
        assert_eq!(sample.freq_hz(), 2_500_000_000);

        // Leaf 0x16 fallback: 3600 MHz
        let leaf16 = TscCalibration::from_cpuid_16(3600).unwrap();
        assert_eq!(leaf16.freq_hz(), 3_600_000_000);

        // Multi-year uptime must not overflow 128-bit scaling.
        let ten_years_ticks = 3_000_000_000u64 * 86_400 * 365 * 10;
        let dur = cal.ticks_to_duration(ten_years_ticks);
        assert_eq!(dur.as_secs(), 86_400 * 365 * 10);
    }

    #[test]
    fn calibrated_clock_deadlines_and_uptime() {
        let mock = MockTicks(Cell::new(1_000_000));
        let cal = TscCalibration::from_hz(2_000_000_000).unwrap(); // 2 GHz
        let clock = CalibratedClock::new(&mock, cal);

        let dl = clock.deadline_from_now(Duration::from_millis(5)).unwrap();
        assert_eq!(dl.as_ticks(), 1_000_000 + 10_000_000);
        assert!(clock.now() < dl);

        mock.0.set(11_000_000);
        assert!(clock.now() >= dl);
        assert_eq!(clock.uptime_millis(), 5);
    }
}
