//! Env-gated panic-containment probe. Ignored by default because the
//! injection switch itself is the perturbation.
//!
//! Green:
//! `ABRAS_SABOTAGE_VST3_PANIC=1 cargo test -p abras-relay-vst3 --test sabotage -- --ignored`
//! Red (the panic must escape the ABI when the boundary is removed):
//! `ABRAS_SABOTAGE_VST3_PANIC=1 ABRAS_SABOTAGE_VST3_NO_CATCH=1 cargo test -p abras-relay-vst3 --test sabotage -- --ignored`

mod common;

use std::ptr;

use abras_relay_plugin::ShellConfig;
use abras_relay_vst3::create_processor;
use common::{BusBuffers, process_data};
use vst3::{Steinberg::Vst::*, Steinberg::*};

#[test]
#[ignore = "env-gated: run with ABRAS_SABOTAGE_VST3_PANIC=1"]
fn a_panicking_process_callback_is_contained() {
    assert_eq!(
        std::env::var("ABRAS_SABOTAGE_VST3_PANIC").as_deref(),
        Ok("1"),
        "run this test with ABRAS_SABOTAGE_VST3_PANIC=1"
    );
    let component = create_processor(ShellConfig::fast("/nonexistent/abras-relay-m6-vst3.sock"))
        .expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    unsafe {
        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: 64,
            sampleRate: 48_000.0,
        };
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert_eq!(component.setActive(1), kResultOk);

        let frames = 64;
        let mut input = BusBuffers::new(frames);
        let mut output = BusBuffers::new(frames);
        input.channels[0].fill(0.5);
        input.channels[1].fill(-0.5);
        let mut data = process_data(frames, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultFalse);
        assert!(output.channels[0].iter().all(|sample| *sample == 0.0));
        assert!(output.channels[1].iter().all(|sample| *sample == 0.0));

        assert_eq!(component.setActive(0), kResultOk);
    }
}
