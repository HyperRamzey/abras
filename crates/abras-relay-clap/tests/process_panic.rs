//! The armed `ABRAS_SABOTAGE_CLAP_PANIC=1` leg, in its own process.
//!
//! The switch is cached once per process (`OnceLock`) and read at the first
//! activation, so this leg cannot share `null_host.rs`: that process exports
//! the switch as `0` before its first activation to prove `=0` stays disarmed.
//! The environment must be set before the plugin is activated.

mod support;

use support::{EventQueue, Harness, PROCESS_ERROR, Ports, entry_deinit, entry_init, host_params};

#[test]
fn a_sabotaged_process_panic_is_contained_at_the_abi_boundary() {
    // Never touch the operator's daemon: a path whose parent does not exist
    // makes every connect fail immediately.
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var(
            "ABRAS_DAEMON_SOCKET",
            "/nonexistent/abras-relay-clap-tests/abras-pipewire.sock",
        );
    }
    // Arm the panic before the first activation; the process-wide cache reads
    // this value once.
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var("ABRAS_SABOTAGE_CLAP_PANIC", "1");
    }

    assert!(entry_init(), "clap_entry.init returned false");
    let harness = Harness::new(Some(host_params()));
    assert!(harness.activate(48_000.0, 1, 512), "activate failed");
    assert!(harness.start_processing());

    let mut ports = Ports::new(512);
    let silent = EventQueue::new(&[]);
    assert_eq!(
        harness.process(&mut ports, 512, &silent),
        PROCESS_ERROR,
        "a panic inside process must be caught at the ABI boundary"
    );
    assert_eq!(
        harness.process(&mut ports, 0, &silent),
        PROCESS_ERROR,
        "a flush after an armed panic must also be contained"
    );

    harness.stop_processing();
    harness.deactivate();
    drop(harness);
    entry_deinit();
}
