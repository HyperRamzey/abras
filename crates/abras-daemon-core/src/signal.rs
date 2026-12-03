//! SIGINT/SIGTERM -> one shutdown flag.
//!
//! Ledger row 29: the daemon documented graceful shutdown but had no signal
//! handler, so a plain `kill` left the control and PCM sockets behind and
//! killed the process without disconnecting the streams. The handler here only
//! sets a flag; the platform backend's main loop polls it, stops its streams,
//! runs the ordinary teardown (stop and unlink both servers, drop the queue),
//! and returns `Ok`, so the binary exits 0 instead of dying on the default
//! disposition.
//!
//! `ctrlc` 3.x with its default `termination` feature handles SIGINT and
//! SIGTERM on Unix and is already in the workspace lock (it is `abras-cli`'s
//! Ctrl-C handler). `set_handler` may only be called once per process, so
//! [`install`] is idempotent and hands every caller the same flag.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

static FLAG: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// `ABRAS_SABOTAGE_PIPEWIRE_SIGNAL=1`: install a handler that ignores the
/// signal, so the `kill -INT`/`kill -TERM` test never sees the flag and goes
/// red. Test-only: the exercising test is a unit test in this module.
#[cfg(test)]
fn sabotage() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SIGNAL")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Install the process-wide handler (once) and return its flag.
///
/// A second call returns the flag installed by the first; a process that
/// already has a handler from elsewhere gets an error instead of silently
/// replacing it.
pub fn install() -> io::Result<Arc<AtomicBool>> {
    if let Some(flag) = FLAG.get() {
        return Ok(flag.clone());
    }
    let flag = Arc::new(AtomicBool::new(false));
    let target = flag.clone();
    ctrlc::set_handler(move || {
        #[cfg(test)]
        if sabotage() {
            return;
        }
        target.store(true, Ordering::SeqCst);
    })
    .map_err(|error| {
        io::Error::other(format!(
            "could not install the SIGINT/SIGTERM handler: {error}"
        ))
    })?;
    // A concurrent install can win the race; every caller still gets a flag
    // that the one installed handler sets, because `set_handler` succeeded
    // only for the first caller and this cell stores that caller's flag.
    let _ = FLAG.set(flag.clone());
    Ok(FLAG.get().cloned().unwrap_or(flag))
}

/// `true` once a handled signal has arrived. `false` before [`install`].
#[must_use]
pub fn requested() -> bool {
    FLAG.get().is_some_and(|flag| flag.load(Ordering::SeqCst))
}

// The test delivers real `kill -INT`/`-TERM`; Windows has no such command, and
// the `ctrlc` handler there is exercised by the daemon binary instead.
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::{Duration, Instant};

    fn wait_for(flag: &AtomicBool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if flag.load(Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }

    fn signal(name: &str) -> bool {
        Command::new("kill")
            .arg(name)
            .arg(std::process::id().to_string())
            .status()
            .is_ok_and(|status| status.success())
    }

    #[test]
    fn sigint_and_sigterm_set_the_shutdown_flag() {
        let flag = install().expect("the handler installs on a test process");
        // A real signal, delivered to this process, must reach the handler.
        flag.store(false, Ordering::SeqCst);
        assert!(signal("-INT"), "kill -INT could not be run");
        assert!(wait_for(&flag), "SIGINT did not set the shutdown flag");
        assert!(requested());

        flag.store(false, Ordering::SeqCst);
        assert!(signal("-TERM"), "kill -TERM could not be run");
        assert!(wait_for(&flag), "SIGTERM did not set the shutdown flag");

        // Idempotent: a second install returns the same flag.
        let again = install().unwrap();
        assert!(Arc::ptr_eq(&flag, &again));
        flag.store(false, Ordering::SeqCst);
        assert!(!requested());
    }
}
