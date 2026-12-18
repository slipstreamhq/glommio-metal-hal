//! Bare-metal cross-core wakeups using the C++20/RC11 Dekker protocol over
//! Inter-Processor Interrupts (IPIs), replacing Linux `eventfd`.
//!
//! Mirrors Glommio's `SleepNotifier` memory-ordering contract:
//! - Publishers store their work with `Release`, then call [`IpiWakeNotifier::notify`],
//!   which executes `fence(SeqCst)` before reading and CAS-clearing
//!   `should_notify`. When the target core is awake, `should_notify` stays in
//!   Shared MESI state and zero IPIs are sent.
//! - The owning core calls [`IpiWakeNotifier::sleep_unless_woken`], which sets
//!   `should_notify = true`, executes `fence(SeqCst)`, drains remote queues,
//!   and halts only if `drain() == 0`. `should_notify` is cleared on every exit
//!   path.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicBool, Ordering, fence};

use crate::per_cpu::CachePaddedBool;

/// Hardware IPI transport sending a wake interrupt to `target_apic_id`.
///
/// On bare-metal x86_64 this writes the Local APIC ICR (`Fixed` delivery mode,
/// wake vector); on aarch64 this sends a GICv3 SGI or `SEV`.
pub trait IpiSender {
    /// Sends a wake interrupt to the CPU identified by `target_apic_id`.
    fn send_wake_ipi(&self, target_apic_id: u32);
}

/// Dekker cross-core wake notifier bound to one target core's APIC ID.
#[derive(Debug)]
pub struct IpiWakeNotifier<S: IpiSender> {
    target_apic_id: u32,
    should_notify: CachePaddedBool,
    sender: S,
}

impl<S: IpiSender> IpiWakeNotifier<S> {
    /// Creates a new [`IpiWakeNotifier`] targeting `target_apic_id`.
    pub const fn new(target_apic_id: u32, sender: S) -> Self {
        Self {
            target_apic_id,
            should_notify: CachePaddedBool::new(false),
            sender,
        }
    }

    /// Hardware APIC ID of the core woken by this notifier.
    #[inline]
    pub const fn target_apic_id(&self) -> u32 {
        self.target_apic_id
    }

    /// Reference to the underlying [`IpiSender`].
    #[inline]
    pub const fn sender(&self) -> &S {
        &self.sender
    }

    /// Returns whether the target core is currently armed to receive an IPI.
    #[inline]
    pub fn is_armed(&self) -> bool {
        self.should_notify.inner().load(Ordering::Relaxed)
    }

    /// Wakes the owning core if it is preparing to halt (or always when
    /// `force` is `true`).
    ///
    /// Callers must publish work with `Release` (or lock release) before
    /// calling this method. The `SeqCst` fence pairs symmetrically with the
    /// `SeqCst` fence in [`Self::sleep_unless_woken`].
    #[inline]
    pub fn notify(&self, force: bool) {
        fence(Ordering::SeqCst);
        let flag = self.should_notify.inner();
        let signaled = flag.load(Ordering::Relaxed)
            && flag
                .compare_exchange(true, false, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok();
        if signaled || force {
            self.sender.send_wake_ipi(self.target_apic_id);
        }
    }

    /// Marks the owning core awake so subsequent non-forced notifications emit
    /// zero IPIs.
    #[inline]
    pub fn wake_up(&self) {
        self.should_notify.inner().store(false, Ordering::Relaxed);
    }

    /// Announces that the owning core is about to halt, drains any remote work
    /// published beforehand, and invokes `halt` only when `drain() == 0`.
    ///
    /// Always clears `should_notify` before returning (including on unwinding
    /// paths via a drop guard).
    pub fn sleep_unless_woken<E>(
        &self,
        drain: impl FnOnce() -> usize,
        halt: impl FnOnce() -> Result<(), E>,
    ) -> Result<usize, E> {
        struct WakeGuard<'a>(&'a AtomicBool);
        impl Drop for WakeGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }

        let flag = self.should_notify.inner();
        flag.store(true, Ordering::Relaxed);
        let _guard = WakeGuard(flag);
        fence(Ordering::SeqCst);
        let events = drain();
        if events == 0 {
            halt()?;
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::{Condvar, Mutex};
    use std::thread;

    use super::*;

    struct CondvarIpi {
        signals: AtomicU64,
        lock: Mutex<bool>,
        cv: Condvar,
    }

    impl CondvarIpi {
        fn new() -> Self {
            Self {
                signals: AtomicU64::new(0),
                lock: Mutex::new(false),
                cv: Condvar::new(),
            }
        }

        fn wait_for_ipi(&self) {
            let mut fired = self.lock.lock().unwrap();
            while !*fired {
                fired = self.cv.wait(fired).unwrap();
            }
            *fired = false;
        }
    }

    impl IpiSender for CondvarIpi {
        fn send_wake_ipi(&self, _target_apic_id: u32) {
            self.signals.fetch_add(1, Ordering::Relaxed);
            let mut fired = self.lock.lock().unwrap();
            *fired = true;
            self.cv.notify_one();
        }
    }

    #[test]
    fn awake_core_receives_zero_spurious_ipis() {
        let notifier = IpiWakeNotifier::new(1, CondvarIpi::new());
        for _ in 0..1000 {
            notifier.notify(false);
        }
        assert_eq!(notifier.sender().signals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn dekker_stress_never_loses_a_wake_across_threads() {
        const ROUNDS: usize = 20_000;
        let notifier = Arc::new(IpiWakeNotifier::new(0, CondvarIpi::new()));
        let published = Arc::new(AtomicUsize::new(0));
        let consumed = Arc::new(AtomicUsize::new(0));

        let n2 = Arc::clone(&notifier);
        let p2 = Arc::clone(&published);
        let c2 = Arc::clone(&consumed);

        let producer = thread::spawn(move || {
            for i in 1..=ROUNDS {
                p2.store(i, Ordering::Release);
                n2.notify(false);
                while c2.load(Ordering::Acquire) < i {
                    core::hint::spin_loop();
                }
            }
        });

        let mut seen = 0usize;
        while seen < ROUNDS {
            let _ = notifier.sleep_unless_woken(
                || {
                    let cur = published.load(Ordering::Acquire);
                    if cur > seen {
                        seen = cur;
                        consumed.store(seen, Ordering::Release);
                        1
                    } else {
                        0
                    }
                },
                || -> Result<(), ()> {
                    notifier.sender().wait_for_ipi();
                    Ok(())
                },
            );
        }

        producer.join().unwrap();
        assert_eq!(seen, ROUNDS);
        assert!(!notifier.is_armed());
    }
}
