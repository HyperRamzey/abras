//! Bounded stage channels: the hand-off between decode, DSP and encode.
//!
//! ## Why this exists
//!
//! A render has three workers with very different speeds: a decoder process, one
//! DSP thread, and an encoder process. Read-decode-write on a single thread means
//! the encoder sits idle while the DSP works and the decoder blocks on a full
//! pipe; the file renders at roughly the *sum* of the three costs. Handing blocks
//! through a small bounded queue instead makes the cost the *maximum* of the three,
//! which is what lets a 7.1 object-audio file play to a device in real time at all.
//!
//! Three properties are load-bearing:
//!
//! * **Ordered.** The downmixer is a cascade of recursive all-pass sections whose
//!   state carries from block to block, so the queue is strictly FIFO. Blocks are
//!   never split, duplicated or reordered — the DSP sees the same contiguous
//!   sample sequence it would see with no threads at all. This is the whole reason
//!   parallelism here cannot change the output.
//!
//! * **Bounded.** Capacity is counted in blocks, so peak memory is
//!   `queue_blocks * block * channels * 8` regardless of file length. Unbounded
//!   would let the decoder win a race against a device-paced monitor and park a
//!   whole album in RAM.
//!
//! * **Closeable from any side.** When one stage fails or the user cancels, it
//!   [`Tx::close`]s (or [`Rx::close`]s) and every peer unblocks on its next
//!   `send`/`recv` instead of waiting forever on a pipe nobody is draining.
//!   [`Tx`] also closes on drop, so a panicked stage cannot strand its consumer.
//!
//! Blocking is condvar-based, not polled: a stage that is starved sleeps, so four
//! concurrent files do not burn four cores spinning on an empty queue.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Create a stage channel holding at most `capacity` items.
///
/// A capacity of 0 is clamped to one item: a queue that may hold nothing would
/// park the producer before its first block, so the render could never start.
pub fn stage<T: Send>(capacity: usize) -> (Tx<T>, Rx<T>) {
    let capacity = capacity.max(1);
    let p = Arc::new(Pipe {
        q: Mutex::new(VecDeque::with_capacity(capacity)),
        full: Condvar::new(),
        empty: Condvar::new(),
        capacity: if unbounded_sabotage() {
            usize::MAX
        } else {
            capacity
        },
        closed: AtomicBool::new(false),
    });
    (Tx { p: p.clone() }, Rx { p })
}

struct Pipe<T> {
    q: Mutex<VecDeque<T>>,
    full: Condvar,
    empty: Condvar,
    capacity: usize,
    closed: AtomicBool,
}

impl<T> Pipe<T> {
    fn close(&self) {
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if close_clears_sabotage() {
            q.clear();
        }
        drop(q);
        self.closed.store(true, Ordering::Release);
        self.empty.notify_all();
        self.full.notify_all();
    }
}

/// Producer end of a [`stage`].
pub struct Tx<T> {
    p: Arc<Pipe<T>>,
}

/// Consumer end of a [`stage`].
pub struct Rx<T> {
    p: Arc<Pipe<T>>,
}

impl<T> Tx<T> {
    /// Hand a block downstream, waiting while the queue is full.
    ///
    /// Returns `false` when the channel is closed — the consumer is gone, so the
    /// producer should stop and clean up rather than queue work for nobody.
    pub fn send(&self, item: T) -> bool {
        let lifo = lifo_sabotage();
        let mut q = self.p.q.lock().unwrap_or_else(|e| e.into_inner());
        while q.len() >= self.p.capacity && !self.p.closed.load(Ordering::Acquire) {
            let (next, _) = self
                .p
                .full
                .wait_timeout(q, std::time::Duration::from_millis(500))
                .unwrap_or_else(|e| e.into_inner());
            q = next;
        }
        if self.p.closed.load(Ordering::Acquire) {
            return false;
        }
        if lifo {
            q.push_front(item);
        } else {
            q.push_back(item);
        }
        drop(q);
        self.p.empty.notify_one();
        true
    }

    /// End the stream: the consumer drains what is queued and then sees `None`.
    pub fn close(&self) {
        self.p.close();
    }

    pub fn is_closed(&self) -> bool {
        self.p.closed.load(Ordering::Acquire)
    }

    /// Items currently queued (also readable from the producer side, for a
    /// back-pressure meter in the GUI).
    pub fn backlog(&self) -> usize {
        self.p.q.lock().map(|q| q.len()).unwrap_or(0)
    }
}

impl<T> Drop for Tx<T> {
    fn drop(&mut self) {
        // Covers the early-return and the panic path: nobody can be left waiting
        // on a producer that no longer exists.
        self.p.close();
    }
}

impl<T> Drop for Rx<T> {
    fn drop(&mut self) {
        // A dropped consumer must be as loud as a closed one. Without this a
        // stage that *returns early* (its encoder child died, say) leaves its
        // producer parked in `send` forever with nobody left to read: the
        // 24-bit FLAC route hung exactly here when `flac` refused its options.
        if !rx_drop_sabotage() {
            self.p.close();
        }
    }
}

impl<T> Rx<T> {
    /// Take the next block, waiting while the queue is empty.
    ///
    /// `None` means end of stream: the producer closed and the queue is drained.
    pub fn recv(&self) -> Option<T> {
        let mut q = self.p.q.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(v) = q.pop_front() {
                drop(q);
                self.p.full.notify_one();
                return Some(v);
            }
            if self.p.closed.load(Ordering::Acquire) {
                return None;
            }
            let (next, _) = self
                .p
                .empty
                .wait_timeout(q, std::time::Duration::from_millis(500))
                .unwrap_or_else(|e| e.into_inner());
            q = next;
        }
    }

    /// Abort: producers stop at their next `send`, and any already-queued items
    /// are discarded on the next [`Rx::drain_discard`].
    pub fn close(&self) {
        self.p.close();
    }

    pub fn backlog(&self) -> usize {
        self.p.q.lock().map(|q| q.len()).unwrap_or(0)
    }

    /// Drop everything still queued (used when abandoning a render, so the
    /// encoder cannot be handed samples after the DSP gave up).
    pub fn drain_discard(&self) {
        if let Ok(mut q) = self.p.q.lock() {
            q.clear();
        }
        self.p.full.notify_all();
    }
}

/// Test hook: `ABRAS_SABOTAGE_STAGE_LIFO=1` makes [`Tx::send`] push to the
/// front, so the queue hands blocks back in reverse order. The FIFO tests must
/// go red under it.
fn lifo_sabotage() -> bool {
    #[cfg(test)]
    {
        stage_sabotage("ABRAS_SABOTAGE_STAGE_LIFO")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_STAGE_UNBOUNDED=1` ignores the capacity, so the
/// producer never parks. The boundedness tests must go red under it.
fn unbounded_sabotage() -> bool {
    #[cfg(test)]
    {
        stage_sabotage("ABRAS_SABOTAGE_STAGE_UNBOUNDED")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_STAGE_CLOSE_CLEARS=1` makes [`Pipe::close`] drop
/// whatever is still queued instead of letting the consumer drain it. The
/// close-drains tests must go red under it.
fn close_clears_sabotage() -> bool {
    #[cfg(test)]
    {
        stage_sabotage("ABRAS_SABOTAGE_STAGE_CLOSE_CLEARS")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_STAGE_RX_DROP_NO_CLOSE=1` stops [`Rx`]'s `Drop`
/// from closing, reproducing the stranded-producer hang. The two tests that
/// cover a vanished consumer must go red (by timeout) under it; they wait on the
/// producer's own report instead of joining, so a red run cannot hang.
fn rx_drop_sabotage() -> bool {
    #[cfg(test)]
    {
        stage_sabotage("ABRAS_SABOTAGE_STAGE_RX_DROP_NO_CLOSE")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Every `ABRAS_SABOTAGE_*` switch takes an explicit affirmative only: `1` or
/// `true`. A gate or profiling matrix that exports `0`, `false`, an empty value
/// or any other spelling must not perturb a green run.
#[cfg(test)]
fn stage_sabotage(name: &str) -> bool {
    let value = std::env::var(name).ok();
    sabotage_flag_value(value.as_deref())
}

#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    /// The DSP's state depends on this absolutely: a reordered block is a
    /// different signal, not a slower one. Sabotage
    /// `ABRAS_SABOTAGE_STAGE_LIFO=1` makes `send` push to the front and this
    /// test goes red.
    #[test]
    fn order_is_preserved_end_to_end() {
        let (tx, rx) = stage(4);
        let producer = thread::spawn(move || {
            for i in 0..1000u64 {
                if !tx.send(i) {
                    return false;
                }
            }
            true
        });
        let mut got = Vec::new();
        while let Some(v) = rx.recv() {
            got.push(v);
        }
        assert!(producer.join().unwrap());
        assert_eq!(got.len(), 1000);
        assert_eq!(got[..10], (0..10).collect::<Vec<_>>()[..]);
        assert_eq!(got[999], 999);
        assert_eq!((0..1000).zip(&got).filter(|(a, b)| *a != **b).count(), 0);
    }

    /// The queue bound is what keeps peak memory independent of file length.
    /// Sabotage `ABRAS_SABOTAGE_STAGE_UNBOUNDED=1` ignores the capacity and this
    /// test goes red (`sent` runs to 50).
    #[test]
    fn a_full_queue_blocks_the_producer() {
        let (tx, rx) = stage(2);
        let sent = Arc::new(AtomicUsize::new(0));
        let counter = sent.clone();
        let producer = thread::spawn(move || {
            for i in 0..50 {
                if !tx.send(i) {
                    break;
                }
                counter.fetch_add(1, Ordering::Relaxed);
            }
        });
        // Wait until it has filled the queue and parked. A fixed sleep turns a
        // loaded machine into a false red; the deadline makes the wait bounded
        // and the assertion below still catches a producer that never parks.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while sent.load(Ordering::Relaxed) < 2 && std::time::Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(sent.load(Ordering::Relaxed), 2, "capacity must be honoured");
        assert_eq!(rx.backlog(), 2);
        // Draining must wake it.
        let mut total = 0;
        while rx.recv().is_some() {
            total += 1;
            if total == 50 {
                break;
            }
        }
        producer.join().unwrap();
        assert_eq!(total, 50);
        assert_eq!(sent.load(Ordering::Relaxed), 50);
    }

    #[test]
    fn closing_the_reader_unblocks_a_waiting_writer() {
        let (tx, rx) = stage::<u32>(1);
        assert!(tx.send(1));
        let t = {
            let tx_ref = Tx { p: tx.p.clone() };
            thread::spawn(move || tx_ref.send(2))
        };
        thread::sleep(std::time::Duration::from_millis(40));
        rx.close();
        assert!(!t.join().unwrap(), "a closed channel refuses work");
        assert!(tx.is_closed());
    }

    #[test]
    fn dropping_the_writer_ends_the_reader() {
        let (tx, rx) = stage::<u32>(4);
        drop(tx);
        assert_eq!(rx.recv(), None);
        assert_eq!(rx.recv(), None, "EOF is sticky and idempotent");
    }

    /// A normal close is end-of-stream, not an abort: the consumer still gets
    /// every queued block. Sabotage `ABRAS_SABOTAGE_STAGE_CLOSE_CLEARS=1` drops
    /// the queue on close and this test goes red.
    #[test]
    fn queued_items_survive_a_normal_close() {
        let (tx, rx) = stage(8);
        tx.send(7);
        tx.send(8);
        tx.close();
        assert_eq!(rx.recv(), Some(7));
        assert_eq!(rx.recv(), Some(8));
        assert_eq!(rx.recv(), None);
    }

    #[test]
    fn drain_discard_empties_without_wedging_the_writer() {
        let (tx, rx) = stage(2);
        tx.send(1);
        tx.send(2);
        rx.drain_discard();
        assert_eq!(rx.backlog(), 0);
        rx.close();
        // The parked producer must return, not hang.
        let t = {
            let tx_ref = Tx { p: tx.p.clone() };
            thread::spawn(move || tx_ref.send(3))
        };
        assert!(!t.join().unwrap());
    }

    /// The bug that hung a render: a consumer that *returns early* (its encoder
    /// child died) must wake the producer, not leave it parked forever.
    ///
    /// Sabotage `ABRAS_SABOTAGE_STAGE_RX_DROP_NO_CLOSE=1` disables the close in
    /// `Drop for Rx` and this test goes red by timing out. It waits on the
    /// producer's report rather than joining it, so the red leg cannot hang —
    /// and the timeout message names the bug instead of leaving a stack dump.
    #[test]
    fn dropping_the_consumer_wakes_a_parked_producer() {
        let (tx, rx) = stage::<u32>(1);
        assert!(tx.send(1));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let parked = {
            let tx2 = Tx { p: tx.p.clone() };
            std::thread::spawn(move || {
                // Second send must block (queue full), then be released by the drop.
                let a = tx2.send(2);
                let b = tx2.send(3);
                let _ = done_tx.send((a, b));
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(60));
        drop(rx);
        let (a, b) = done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("a producer must never be stranded by a vanished consumer");
        parked.join().expect("producer thread");
        assert!(!a && !b, "a vanished consumer refuses work");
    }

    /// Same shape as the pipeline, where the encoder thread is the consumer.
    /// Sabotage `ABRAS_SABOTAGE_STAGE_RX_DROP_NO_CLOSE=1` leaves the producer
    /// parked and this test goes red by timing out.
    #[test]
    fn a_consumer_thread_that_errors_out_does_not_strand_the_producer() {
        let (tx, rx) = stage::<Vec<u8>>(2);
        let consumer = std::thread::spawn(move || {
            // Simulate "encoder died": consume one block, then bail with rx dropped.
            let first = rx.recv();
            drop(first);
            Err::<(), _>("encoder died")
        });
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let producer = thread::spawn(move || {
            let mut sent = 0;
            for i in 0..1000usize {
                if !tx.send(vec![i as u8; 4096]) {
                    break;
                }
                sent += 1;
            }
            let _ = done_tx.send(sent);
        });
        let _ = consumer.join();
        // As above: join after the report, never before it, so sabotaging the
        // close makes the test fail instead of hanging.
        let sent = done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("producer must finish, not block on a dead consumer");
        producer.join().expect("producer thread");
        assert!(sent < 1000, "it stopped early: {sent}");
    }

    /// Every sabotage switch takes an explicit affirmative only: a gate or
    /// profiling matrix that exports `=0`, `=false`, `=` or any other spelling
    /// must not perturb a green run.
    #[test]
    fn sabotage_flags_require_an_explicit_affirmative() {
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
        for inert in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("TRUE"),
            Some("yes"),
        ] {
            assert!(!sabotage_flag_value(inert), "{inert:?}");
        }
    }

    /// The shape the render uses: two threads, bounded, no data loss and no
    /// reordering. Each block carries its stream index in the first two bytes,
    /// and the consumer asserts the index equals the number of blocks already
    /// received. The old body summed `b[0]` — order-independent, so it stayed
    /// green under `ABRAS_SABOTAGE_STAGE_LIFO=1` despite its name; a reordered
    /// block now fails at the exact position it arrived in.
    #[test]
    fn pipeline_stages_never_lose_or_reorder_a_block() {
        let (tx, rx) = stage(3);
        let n = 5000usize;
        let producer = thread::spawn(move || {
            for i in 0..n {
                let mut block = vec![0u8; 16];
                block[0] = i as u8;
                block[1] = (i >> 8) as u8;
                assert!(tx.send(block));
            }
        });
        let consumer = thread::spawn(move || {
            let mut count = 0usize;
            while let Some(b) = rx.recv() {
                assert_eq!(b.len(), 16);
                let index = usize::from(b[0]) | (usize::from(b[1]) << 8);
                assert_eq!(index, count, "block {index} arrived at position {count}");
                count += 1;
            }
            count
        });
        producer.join().unwrap();
        let count = consumer.join().unwrap();
        assert_eq!(count, n);
    }
}
