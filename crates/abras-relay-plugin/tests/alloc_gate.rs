//! The realtime-path allocation gate: 10,000 blocks of `ShellCore::process`
//! must allocate zero times.
//!
//! Sabotage: `ABRAS_SABOTAGE_PLUGIN_ALLOC=1` allocates one `Vec` per block, so
//! the gate reports 10,000 allocations and this test goes red.

// The mock relay is a Unix-socket server, so this target is Unix-only.
#![cfg(unix)]

mod common;

use std::time::Duration;

use abras_alloc_gate::CountingAllocator;
use abras_relay_plugin::{ShellCore, Status};
use common::{MockConfig, MockRelay, wait_until};

#[global_allocator]
static ALLOCATOR: CountingAllocator = abras_alloc_gate::GLOBAL;

/// Block sizes exercised, cycling: a one-frame host block, a small one, and
/// the full 512 the session was opened with.
fn block_frames(index: usize) -> usize {
    match index % 4 {
        0 => 1,
        1 => 32,
        2 => 512,
        _ => 512,
    }
}

#[test]
fn ten_thousand_process_calls_allocate_nothing() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Live, "{report:?}");

    let mut in_l = [0.0f32; 512];
    let mut in_r = [0.0f32; 512];
    let mut out_l = [0.0f32; 512];
    let mut out_r = [0.0f32; 512];
    for frame in 0..512 {
        in_l[frame] = frame as f32 / 512.0 - 0.5;
        in_r[frame] = 0.25 - frame as f32 / 1024.0;
    }

    let mut expected_frames = 0usize;
    for index in 0..10_000 {
        expected_frames += block_frames(index);
    }

    abras_alloc_gate::arm();
    let mut total_frames = 0usize;
    for index in 0..10_000 {
        let frames = block_frames(index);
        let report = core.process(
            &in_l[..frames],
            &in_r[..frames],
            &mut out_l[..frames],
            &mut out_r[..frames],
        );
        total_frames += report.frames;
    }
    let allocations = abras_alloc_gate::disarm();

    assert_eq!(
        allocations, 0,
        "process allocated {allocations} times across 10,000 blocks"
    );
    assert_eq!(total_frames, expected_frames);
    assert!(
        wait_until(Duration::from_secs(2), || mock.frames() > 0),
        "the core never sent audio, so the live path was not exercised"
    );
}
