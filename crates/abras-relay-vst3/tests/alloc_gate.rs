//! Realtime-path allocation gate: 10,000 `process` calls through the COM
//! interface, with sample-accurate parameter changes present on every block,
//! must allocate zero times.
//!
//! Sabotage: `ABRAS_SABOTAGE_PLUGIN_ALLOC=1` makes the core allocate one `Vec`
//! per block, so this gate goes red.

mod common;

use abras_alloc_gate::CountingAllocator;
use abras_relay_plugin::ShellConfig;
use abras_relay_vst3::{bridge, create_processor};
use common::{BusBuffers, process_data, test_changes, test_queue};
use vst3::{Steinberg::Vst::*, Steinberg::*};

#[global_allocator]
static ALLOCATOR: CountingAllocator = abras_alloc_gate::GLOBAL;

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
    let component = create_processor(ShellConfig::fast("/nonexistent/abras-relay-m6-vst3.sock"))
        .expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    let mut max_block = 0usize;
    for index in 0..10_000 {
        max_block = max_block.max(block_frames(index));
    }

    unsafe {
        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: max_block as int32,
            sampleRate: 48_000.0,
        };
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert_eq!(component.setActive(1), kResultOk);
    }

    let bypass = test_queue(bridge::PARAM_BYPASS, &[(0, 0.0), (16, 1.0), (48, 0.0)]);
    let room = test_queue(bridge::PARAM_ROOM, &[(0, bridge::selector_normalized(2))]);
    let changes = test_changes(vec![bypass, room]);
    let changes_pointer = changes
        .to_com_ptr::<IParameterChanges>()
        .expect("IParameterChanges")
        .as_ptr();

    let mut input = BusBuffers::new(max_block);
    let mut output = BusBuffers::new(max_block);
    for index in 0..max_block {
        input.channels[0][index] = index as f32 / max_block as f32 - 0.5;
        input.channels[1][index] = 0.25 - index as f32 / (2.0 * max_block as f32);
    }

    abras_alloc_gate::arm();
    for index in 0..10_000 {
        let frames = block_frames(index);
        let mut data = unsafe { process_data(frames, &mut input, &mut output, changes_pointer) };
        assert_eq!(unsafe { audio.process(&mut data) }, kResultOk);
    }
    let allocations = abras_alloc_gate::disarm();

    assert_eq!(
        allocations, 0,
        "the VST 3 process path allocated {allocations} times across 10,000 blocks"
    );

    unsafe {
        assert_eq!(component.setActive(0), kResultOk);
    }
}

/// The daemon-less gate above runs a Disconnected core: no ring push and a
/// zero PDC. A live session adds the two remaining realtime paths — the SPSC
/// ring push and the primed `PdcDelay` — which must also allocate nothing.
#[cfg(unix)]
#[test]
fn a_live_session_process_path_allocates_nothing() {
    use common::mock_relay::{MockConfig, MockRelay};

    let mock = MockRelay::start(MockConfig::default());
    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    let max_block = 512usize;
    unsafe {
        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: max_block as int32,
            sampleRate: 48_000.0,
        };
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert!(
            audio.getLatencySamples() > 0,
            "the live mock must negotiate a nonzero PDC"
        );
        assert_eq!(component.setActive(1), kResultOk);
    }

    let bypass = test_queue(bridge::PARAM_BYPASS, &[(0, 0.0), (16, 1.0), (48, 0.0)]);
    let changes = test_changes(vec![bypass]);
    let changes_pointer = changes
        .to_com_ptr::<IParameterChanges>()
        .expect("IParameterChanges")
        .as_ptr();

    let mut input = BusBuffers::new(max_block);
    let mut output = BusBuffers::new(max_block);
    for index in 0..max_block {
        input.channels[0][index] = index as f32 / max_block as f32 - 0.5;
        input.channels[1][index] = 0.25 - index as f32 / (2.0 * max_block as f32);
    }

    abras_alloc_gate::arm();
    for index in 0..2_000 {
        let frames = block_frames(index);
        let mut data = unsafe { process_data(frames, &mut input, &mut output, changes_pointer) };
        assert_eq!(unsafe { audio.process(&mut data) }, kResultOk);
    }
    let allocations = abras_alloc_gate::disarm();

    assert_eq!(
        allocations, 0,
        "the live-session process path allocated {allocations} times across 2,000 blocks"
    );

    unsafe {
        assert_eq!(component.setActive(0), kResultOk);
    }
}
