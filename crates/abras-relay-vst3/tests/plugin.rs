//! Behavioural tests for the VST 3 shell, driven through the same COM
//! interfaces a host calls (no libloading here; `host_smoke.rs` loads the
//! built shared object through the exported symbol).

mod common;

use std::ptr;

use abras_relay_plugin::ShellConfig;
use abras_relay_vst3::{
    CONTROLLER_CID, PROCESSOR_CID, bridge, create_controller, create_processor, plugin_factory,
};
use common::{BusBuffers, MemoryStream, RefusingStream, process_data, test_changes, test_queue};
use vst3::{ComPtr, ComWrapper, Interface, Steinberg::Vst::*, Steinberg::*};

fn fast_config() -> ShellConfig {
    ShellConfig::fast("/nonexistent/abras-relay-m6-vst3.sock")
}

/// Read a fixed `char8` field as a string.
fn cstr(field: &[std::ffi::c_char]) -> String {
    let len = field.iter().take_while(|byte| **byte != 0).count();
    let bytes: Vec<u8> = field[..len].iter().map(|byte| *byte as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Read a fixed `char16` field as a string.
fn wstr(field: &[u16]) -> String {
    let len = field.iter().take_while(|unit| **unit != 0).count();
    String::from_utf16(&field[..len]).expect("UTF-16 class info")
}

unsafe fn setup_and_activate(
    component: &ComPtr<IComponent>,
    audio: &ComPtr<IAudioProcessor>,
    block: i32,
) {
    let mut setup = ProcessSetup {
        processMode: ProcessModes_::kRealtime as int32,
        symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
        maxSamplesPerBlock: block,
        sampleRate: 48_000.0,
    };
    // SAFETY: both calls follow the VST 3 setup/activation contract; every
    // caller runs inside an `unsafe` test block.
    unsafe {
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert_eq!(component.setActive(1), kResultOk);
    }
}

unsafe fn state_json(component: &ComPtr<IComponent>) -> serde_json::Value {
    let stream = ComWrapper::new(MemoryStream::new());
    let pointer = stream.to_com_ptr::<IBStream>().expect("IBStream");
    // SAFETY: `pointer` is a live IBStream for this call.
    unsafe { assert_eq!(component.getState(pointer.as_ptr()), kResultOk) };
    serde_json::from_slice(&stream.bytes()).expect("state JSON")
}

#[test]
fn factory_exposes_the_component_and_controller() {
    let factory = plugin_factory().expect("factory");
    unsafe {
        let mut info = std::mem::zeroed::<PFactoryInfo>();
        assert_eq!(factory.getFactoryInfo(&mut info), kResultOk);
        assert_eq!(factory.countClasses(), 2);

        let mut class = std::mem::zeroed::<PClassInfo>();
        assert_eq!(factory.getClassInfo(0, &mut class), kResultOk);
        assert_eq!(class.cid, PROCESSOR_CID);
        let category = class.category.iter().take_while(|c| **c != 0).count();
        let bytes: Vec<u8> = class.category[..category]
            .iter()
            .map(|c| *c as u8)
            .collect();
        assert_eq!(String::from_utf8_lossy(&bytes), "Audio Module Class");

        let mut class = std::mem::zeroed::<PClassInfo>();
        assert_eq!(factory.getClassInfo(1, &mut class), kResultOk);
        assert_eq!(class.cid, CONTROLLER_CID);

        // Hosts query the newest factory interface they know; the version,
        // vendor and subcategory fields come from `IPluginFactory2`.
        let factory2 = factory.cast::<IPluginFactory2>().expect("IPluginFactory2");
        let mut class = std::mem::zeroed::<PClassInfo2>();
        assert_eq!(factory2.getClassInfo2(0, &mut class), kResultOk);
        assert_eq!(class.cid, PROCESSOR_CID);
        assert_eq!(cstr(&class.category), "Audio Module Class");
        assert_eq!(cstr(&class.name), "ABRAS Relay");
        assert_eq!(cstr(&class.subCategories), "Fx");
        assert_eq!(cstr(&class.vendor), "ABRAS");
        assert_eq!(cstr(&class.version), env!("CARGO_PKG_VERSION"));
        assert_eq!(cstr(&class.sdkVersion), "VST 3.8.0");

        let mut class = std::mem::zeroed::<PClassInfo2>();
        assert_eq!(factory2.getClassInfo2(1, &mut class), kResultOk);
        assert_eq!(class.cid, CONTROLLER_CID);
        assert_eq!(cstr(&class.subCategories), "");
        assert_eq!(cstr(&class.version), env!("CARGO_PKG_VERSION"));

        let factory3 = factory.cast::<IPluginFactory3>().expect("IPluginFactory3");
        let mut class = std::mem::zeroed::<PClassInfoW>();
        assert_eq!(factory3.getClassInfoUnicode(0, &mut class), kResultOk);
        assert_eq!(class.cid, PROCESSOR_CID);
        assert_eq!(wstr(&class.name), "ABRAS Relay");
        assert_eq!(wstr(&class.vendor), "ABRAS");
        assert_eq!(wstr(&class.version), env!("CARGO_PKG_VERSION"));
        assert_eq!(factory3.setHostContext(ptr::null_mut()), kResultOk);
    }
}

#[test]
fn setup_and_process_are_a_dry_monitor_path_without_a_daemon() {
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 512);
        assert_eq!(audio.getLatencySamples(), 0);

        let frames = 512;
        let mut input = BusBuffers::new(frames);
        let mut output = BusBuffers::new(frames);
        for index in 0..frames {
            input.channels[0][index] = index as f32 / frames as f32 - 0.5;
            input.channels[1][index] = 0.25 - index as f32 / (2.0 * frames as f32);
        }
        let mut data = process_data(frames, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert_eq!(output.channels[0], input.channels[0]);
        assert_eq!(output.channels[1], input.channels[1]);

        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn sample_accurate_parameter_changes_reach_the_core_state() {
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 512);

        let bypass = test_queue(bridge::PARAM_BYPASS, &[(0, 1.0)]);
        let meter = test_queue(bridge::PARAM_METER, &[(0, 0.0)]);
        let unknown = test_queue(77, &[(0, 1.0)]);
        let changes = test_changes(vec![bypass, meter, unknown]);

        let frames = 512;
        let mut input = BusBuffers::new(frames);
        let mut output = BusBuffers::new(frames);
        for index in 0..frames {
            input.channels[0][index] = 0.1;
            input.channels[1][index] = -0.1;
        }
        let mut data = process_data(
            frames,
            &mut input,
            &mut output,
            changes.to_com_ptr::<IParameterChanges>().unwrap().as_ptr(),
        );
        assert_eq!(audio.process(&mut data), kResultOk);
        assert_eq!(output.channels[0], input.channels[0]);

        let state = state_json(&component);
        assert_eq!(state["bypass"], serde_json::json!(true));
        assert_eq!(state["meter"], serde_json::json!(false));

        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn mid_block_parameter_changes_do_not_disturb_the_dry_path() {
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 256);
        let room = test_queue(bridge::PARAM_ROOM, &[(128, bridge::selector_normalized(9))]);
        let changes = test_changes(vec![room]);

        let frames = 256;
        let mut input = BusBuffers::new(frames);
        let mut output = BusBuffers::new(frames);
        for index in 0..frames {
            input.channels[0][index] = (index as f32).sin();
            input.channels[1][index] = (index as f32).cos();
        }
        let mut data = process_data(
            frames,
            &mut input,
            &mut output,
            changes.to_com_ptr::<IParameterChanges>().unwrap().as_ptr(),
        );
        assert_eq!(audio.process(&mut data), kResultOk);
        assert_eq!(output.channels[0], input.channels[0]);
        assert_eq!(output.channels[1], input.channels[1]);
        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn silent_input_buses_produce_silence() {
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 128);
        let frames = 128;
        let mut input = BusBuffers::with_silence(frames, 0b11);
        let mut output = BusBuffers::new(frames);
        // Content under a silence flag is undefined; the shell must not use it.
        for index in 0..frames {
            input.channels[0][index] = 1.0;
            input.channels[1][index] = -1.0;
        }
        let mut data = process_data(frames, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert!(output.channels[0].iter().all(|sample| *sample == 0.0));
        assert!(output.channels[1].iter().all(|sample| *sample == 0.0));
        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn component_state_round_trips_through_the_host_stream() {
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 64);
        let bypass = test_queue(bridge::PARAM_BYPASS, &[(0, 1.0)]);
        let changes = test_changes(vec![bypass]);
        let mut input = BusBuffers::new(64);
        let mut output = BusBuffers::new(64);
        let mut data = process_data(
            64,
            &mut input,
            &mut output,
            changes.to_com_ptr::<IParameterChanges>().unwrap().as_ptr(),
        );
        assert_eq!(audio.process(&mut data), kResultOk);
        assert_eq!(component.setActive(0), kResultOk);

        let saved = state_json(&component);
        assert_eq!(saved["bypass"], serde_json::json!(true));

        let restored = create_processor(fast_config()).expect("second processor");
        let restored_audio = restored.cast::<IAudioProcessor>().expect("IAudioProcessor");
        let text = serde_json::to_vec(&saved).unwrap();
        let reader = ComWrapper::new(MemoryStream::from_bytes(&text));
        let pointer = reader.to_com_ptr::<IBStream>().expect("IBStream");
        assert_eq!(restored.setState(pointer.as_ptr()), kResultOk);
        let replayed = state_json(&restored);
        assert_eq!(replayed["bypass"], serde_json::json!(true));
        assert_eq!(replayed["meter"], serde_json::json!(true));

        // Activation replays the pending blob into the live core before the
        // session opens; the state must survive that hand-back.
        setup_and_activate(&restored, &restored_audio, 64);
        let after_activation = state_json(&restored);
        assert_eq!(after_activation["bypass"], serde_json::json!(true));
        assert_eq!(after_activation["meter"], serde_json::json!(true));
        assert_eq!(restored.setActive(0), kResultOk);
    }
}

#[test]
fn controller_publishes_four_parameters_and_display_strings() {
    let controller = create_controller(fast_config()).expect("controller");
    unsafe {
        assert_eq!(controller.getParameterCount(), 4);
        let mut infos = Vec::new();
        for index in 0..4 {
            let mut info = std::mem::zeroed::<ParameterInfo>();
            assert_eq!(controller.getParameterInfo(index, &mut info), kResultOk);
            infos.push(info);
        }
        assert_eq!(infos[0].id, bridge::PARAM_ROOM);
        assert_eq!(infos[1].id, bridge::PARAM_HEAD);
        assert_eq!(infos[0].stepCount, bridge::SELECTOR_STEP_COUNT as i32);
        assert_eq!(infos[2].stepCount, 1);
        assert_eq!(infos[2].defaultNormalizedValue, 1.0);
        assert_eq!(infos[3].defaultNormalizedValue, 0.0);

        let room = bridge::selector_normalized(17);
        assert_eq!(
            controller.setParamNormalized(bridge::PARAM_ROOM, room),
            kResultOk
        );
        assert!((controller.getParamNormalized(bridge::PARAM_ROOM) - room).abs() < 1e-12);
        assert_eq!(
            controller.normalizedParamToPlain(bridge::PARAM_ROOM, room),
            17.0
        );
        assert!((controller.plainParamToNormalized(bridge::PARAM_ROOM, 17.0) - room).abs() < 1e-12);

        let mut text = [0u16; 128];
        assert_eq!(
            controller.getParamStringByValue(bridge::PARAM_BYPASS, 1.0, &mut text),
            kResultOk
        );
        let len = text
            .iter()
            .position(|unit| *unit == 0)
            .unwrap_or(text.len());
        assert_eq!(String::from_utf16(&text[..len]).unwrap(), "On");

        let mut typed = [0u16; 128];
        for (slot, unit) in typed.iter_mut().zip("off".encode_utf16()) {
            *slot = unit;
        }
        let mut normalized = 1.0;
        assert_eq!(
            controller.getParamValueByString(
                bridge::PARAM_BYPASS,
                typed.as_mut_ptr(),
                &mut normalized
            ),
            kResultOk
        );
        assert_eq!(normalized, 0.0);
    }
}

#[test]
fn controller_mirrors_the_component_state() {
    let controller = create_controller(fast_config()).expect("controller");
    let state = br#"{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":false,"bypass":true}"#;
    let stream = ComWrapper::new(MemoryStream::from_bytes(state));
    let pointer = stream.to_com_ptr::<IBStream>().expect("IBStream");
    unsafe {
        assert_eq!(controller.setComponentState(pointer.as_ptr()), kResultOk);
        assert_eq!(controller.getParamNormalized(bridge::PARAM_BYPASS), 1.0);
        assert_eq!(controller.getParamNormalized(bridge::PARAM_METER), 0.0);
    }
}

#[test]
fn a_foreign_state_schema_is_refused() {
    // Sabotage: `ABRAS_SABOTAGE_VST3_STATE_SCHEMA=1` restores the pre-fix
    // acceptance of any blob and this test goes red.
    let controller = create_controller(fast_config()).expect("controller");
    let stream = ComWrapper::new(MemoryStream::from_bytes(
        br#"{"schema":"abras-relay-state/9"}"#,
    ));
    let pointer = stream.to_com_ptr::<IBStream>().expect("IBStream");
    unsafe {
        assert_eq!(controller.setComponentState(pointer.as_ptr()), kResultFalse);
    }
}

#[test]
fn sample64_is_reported_as_unsupported() {
    // Sabotage: `ABRAS_SABOTAGE_VST3_SAMPLE64=1` advertises 64-bit blocks and
    // this test goes red on the second assertion.
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        assert_eq!(
            audio.canProcessSampleSize(SymbolicSampleSizes_::kSample32 as int32),
            kResultOk
        );
        assert_eq!(
            audio.canProcessSampleSize(SymbolicSampleSizes_::kSample64 as int32),
            kNotImplemented
        );
    }
}

#[test]
fn malformed_activation_rates_are_refused() {
    // A rate the DSP cannot use must fail setup instead of starting a session
    // at a saturated rate. Sabotage: `ABRAS_SABOTAGE_VST3_BAD_RATE=1` restores
    // the pre-fix acceptance and this test goes red on the first assertion.
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    for rate in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: 64,
            sampleRate: rate,
        };
        unsafe {
            assert_eq!(
                audio.setupProcessing(&mut setup),
                kInvalidArgument,
                "a {rate} Hz activation rate must be refused"
            );
        };
    }
}

#[test]
fn a_flush_call_processes_nothing() {
    // A bufferless process call renders no audio (there is no block), but it
    // is a legal parameter flush: the host's changes must still land.
    // Sabotage: `ABRAS_SABOTAGE_VST3_FLUSH_PARAMS=1` restores the pre-fix
    // early return and this test goes red on the bypass assertion.
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    unsafe {
        setup_and_activate(&component, &audio, 64);
        let bypass = test_queue(bridge::PARAM_BYPASS, &[(0, 1.0)]);
        let changes = test_changes(vec![bypass]);
        let mut input = BusBuffers::new(0);
        let mut output = BusBuffers::new(0);
        let mut data = process_data(
            0,
            &mut input,
            &mut output,
            changes.to_com_ptr::<IParameterChanges>().unwrap().as_ptr(),
        );
        assert_eq!(audio.process(&mut data), kResultOk);
        let state = state_json(&component);
        assert_eq!(state["bypass"], serde_json::json!(true));
        assert_eq!(state["meter"], serde_json::json!(true));
        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn bus_abi_reports_one_stereo_main_bus_per_direction() {
    // Sabotage: `ABRAS_SABOTAGE_VST3_BUS_ABI=1` answers one bus for every
    // query and this test goes red on the event/wrong-direction assertions.
    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    let input = BusDirections_::kInput as BusDirection;
    let output = BusDirections_::kOutput as BusDirection;
    let audio_type = MediaTypes_::kAudio as MediaType;
    unsafe {
        // Exactly one stereo main bus per direction, and nothing else.
        assert_eq!(component.getBusCount(audio_type, input), 1);
        assert_eq!(component.getBusCount(audio_type, output), 1);
        assert_eq!(
            component.getBusCount(MediaTypes_::kEvent as MediaType, input),
            0
        );
        assert_eq!(component.getBusCount(audio_type, 2), 0);

        for (direction, name) in [(input, "Input"), (output, "Output")] {
            let mut bus = std::mem::zeroed::<BusInfo>();
            assert_eq!(
                component.getBusInfo(audio_type, direction, 0, &mut bus),
                kResultOk
            );
            assert_eq!(bus.mediaType as MediaTypes, MediaTypes_::kAudio);
            assert_eq!(bus.direction as BusDirections, direction as BusDirections);
            assert_eq!(bus.channelCount, 2);
            assert_eq!(bus.busType as BusTypes, BusTypes_::kMain);
            assert_eq!(bus.flags, BusInfo_::BusFlags_::kDefaultActive as uint32);
            assert_eq!(wstr(&bus.name), name);
        }

        // Out of range, wrong media type and a null struct are all refused.
        let mut bus = std::mem::zeroed::<BusInfo>();
        assert_eq!(
            component.getBusInfo(audio_type, input, 1, &mut bus),
            kInvalidArgument
        );
        assert_eq!(
            component.getBusInfo(MediaTypes_::kEvent as MediaType, input, 0, &mut bus),
            kInvalidArgument
        );
        assert_eq!(
            component.getBusInfo(audio_type, input, 0, ptr::null_mut()),
            kInvalidArgument
        );

        // An invalid direction must not touch the host's struct: the reviewed
        // path wrote the audio fields and only then rejected the direction.
        let mut bus = std::mem::zeroed::<BusInfo>();
        bus.channelCount = -7;
        bus.direction = 2;
        bus.name[0] = 0x1234;
        assert_eq!(
            component.getBusInfo(audio_type, 2, 0, &mut bus),
            kInvalidArgument
        );
        assert_eq!(bus.channelCount, -7);
        assert_eq!(bus.direction, 2);
        assert_eq!(bus.name[0], 0x1234);

        // Speaker arrangements: stereo in/out only.
        let mut ins = SpeakerArr::kStereo;
        let mut outs = SpeakerArr::kStereo;
        assert_eq!(
            audio.setBusArrangements(&mut ins, 1, &mut outs, 1),
            kResultTrue
        );
        let mut ins = SpeakerArr::kMono;
        let mut outs = SpeakerArr::kMono;
        assert_eq!(
            audio.setBusArrangements(&mut ins, 1, &mut outs, 1),
            kResultFalse
        );
        assert_eq!(
            audio.setBusArrangements(ptr::null_mut(), 1, ptr::null_mut(), 1),
            kResultFalse
        );
        let mut ins = SpeakerArr::kStereo;
        let mut outs = SpeakerArr::kStereo;
        assert_eq!(
            audio.setBusArrangements(&mut ins, 2, &mut outs, 2),
            kResultFalse
        );

        let mut arrangement: SpeakerArrangement = 0;
        assert_eq!(
            audio.getBusArrangement(input, 0, &mut arrangement),
            kResultOk
        );
        assert_eq!(arrangement, SpeakerArr::kStereo);
        assert_eq!(
            audio.getBusArrangement(output, 0, &mut arrangement),
            kResultOk
        );
        assert_eq!(
            audio.getBusArrangement(input, 1, &mut arrangement),
            kInvalidArgument
        );
        assert_eq!(
            audio.getBusArrangement(2, 0, &mut arrangement),
            kInvalidArgument
        );
        assert_eq!(
            audio.getBusArrangement(input, 0, ptr::null_mut()),
            kInvalidArgument
        );

        // Only the two enumerated buses may be activated.
        assert_eq!(component.activateBus(audio_type, input, 0, 1), kResultOk);
        assert_eq!(component.activateBus(audio_type, output, 0, 0), kResultOk);
        assert_eq!(
            component.activateBus(MediaTypes_::kEvent as MediaType, input, 0, 1),
            kInvalidArgument
        );
        assert_eq!(
            component.activateBus(audio_type, input, 1, 1),
            kInvalidArgument
        );
        assert_eq!(component.activateBus(audio_type, 2, 0, 1), kInvalidArgument);

        assert_eq!(
            component.getRoutingInfo(ptr::null_mut(), ptr::null_mut()),
            kNotImplemented
        );
    }
}

#[test]
fn factory_create_instance_follows_the_com_contract() {
    // Sabotage: `ABRAS_SABOTAGE_VST3_CREATE=1` serves a processor for an
    // unknown class id and this test goes red on the `kNoInterface` assertion.
    let factory = plugin_factory().expect("factory");
    unsafe {
        // Valid class and interface: one reference handed to the host.
        let mut object: *mut std::ffi::c_void = ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                PROCESSOR_CID.as_ptr() as FIDString,
                FUnknown::IID.as_ptr() as FIDString,
                &mut object
            ),
            kResultOk
        );
        assert!(!object.is_null());
        let component: ComPtr<IComponent> =
            ComPtr::from_raw(object as *mut IComponent).expect("processor");
        drop(component);

        let mut object: *mut std::ffi::c_void = ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                CONTROLLER_CID.as_ptr() as FIDString,
                FUnknown::IID.as_ptr() as FIDString,
                &mut object
            ),
            kResultOk
        );
        assert!(!object.is_null());
        let controller: ComPtr<IEditController> =
            ComPtr::from_raw(object as *mut IEditController).expect("controller");
        drop(controller);

        let foreign = vst3::uid(0xDEAD_BEEF, 0xFEED_FACE, 0x0BAD_F00D, 0x0000_0001);

        // An unknown class is "no interface", not a caller error, and the
        // host's slot is nulled.
        let mut object: *mut std::ffi::c_void = std::ptr::dangling_mut::<std::ffi::c_void>();
        assert_eq!(
            factory.createInstance(
                foreign.as_ptr() as FIDString,
                FUnknown::IID.as_ptr() as FIDString,
                &mut object
            ),
            kNoInterface
        );
        assert!(object.is_null(), "a refused class left a stale object");

        // A known class with an unknown interface: `queryInterface` reports
        // `kNoInterface` without writing `obj`, so the shell must zero it.
        let mut object: *mut std::ffi::c_void = std::ptr::dangling_mut::<std::ffi::c_void>();
        assert_eq!(
            factory.createInstance(
                PROCESSOR_CID.as_ptr() as FIDString,
                foreign.as_ptr() as FIDString,
                &mut object
            ),
            kNoInterface
        );
        assert!(object.is_null(), "a refused iid left a stale object");

        // Null arguments stay caller errors.
        let mut object: *mut std::ffi::c_void = ptr::null_mut();
        assert_eq!(
            factory.createInstance(
                ptr::null(),
                FUnknown::IID.as_ptr() as FIDString,
                &mut object
            ),
            kInvalidArgument
        );
        assert_eq!(
            factory.createInstance(
                PROCESSOR_CID.as_ptr() as FIDString,
                ptr::null(),
                &mut object
            ),
            kInvalidArgument
        );
        assert_eq!(
            factory.createInstance(
                PROCESSOR_CID.as_ptr() as FIDString,
                FUnknown::IID.as_ptr() as FIDString,
                ptr::null_mut()
            ),
            kInvalidArgument
        );
    }
}

#[test]
fn state_abi_refuses_bad_streams_and_round_trips_offline_selections() {
    let component = create_processor(fast_config()).expect("processor");
    unsafe {
        assert_eq!(component.getState(ptr::null_mut()), kInvalidArgument);
        assert_eq!(component.setState(ptr::null_mut()), kInvalidArgument);

        // A stream that refuses reads/writes maps to kResultFalse, not a panic
        // or a false success.
        let refusing = ComWrapper::new(RefusingStream);
        let pointer = refusing.to_com_ptr::<IBStream>().expect("IBStream");
        assert_eq!(component.getState(pointer.as_ptr()), kResultFalse);
        assert_eq!(component.setState(pointer.as_ptr()), kResultFalse);

        // A blob larger than the shell's state limit is refused before parsing.
        let oversized = vec![b' '; 64 * 1024 + 1];
        let reader = ComWrapper::new(MemoryStream::from_bytes(&oversized));
        let pointer = reader.to_com_ptr::<IBStream>().expect("IBStream");
        assert_eq!(component.setState(pointer.as_ptr()), kResultFalse);

        // A selector id loaded before the first daemon contact survives through
        // the fallback path, so an offline preset round-trips.
        let text = br#"{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":false,"bypass":true}"#;
        let reader = ComWrapper::new(MemoryStream::from_bytes(text));
        let pointer = reader.to_com_ptr::<IBStream>().expect("IBStream");
        assert_eq!(component.setState(pointer.as_ptr()), kResultOk);
        let saved = state_json(&component);
        assert_eq!(saved["room"], serde_json::json!("studio"));
        assert_eq!(saved["head"], serde_json::json!("synth"));
        assert_eq!(saved["meter"], serde_json::json!(false));
        assert_eq!(saved["bypass"], serde_json::json!(true));
    }
}

#[test]
fn host_state_calls_stay_safe_while_process_runs() {
    // VST 3 keeps `getState`/`setState` legal during Processing (a preset
    // save or load while the transport rolls), so the component state path
    // must never borrow the live core the audio thread owns. This drives
    // `process` on one thread and both state calls on another.
    //
    // Sabotage: `ABRAS_SABOTAGE_VST3_ALIAS=1` restores the pre-fix path that
    // borrows the live core from the host thread and reports `kResultFalse`
    // once `process` has run; the `state_errors` assertion then goes red.
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    let component = create_processor(fast_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");
    let stop = AtomicBool::new(false);
    let state_errors = AtomicU32::new(0);
    unsafe {
        setup_and_activate(&component, &audio, 64);
        std::thread::scope(|scope| {
            let audio = &audio;
            let stop = &stop;
            scope.spawn(move || {
                let frames = 64;
                let mut input = BusBuffers::new(frames);
                let mut output = BusBuffers::new(frames);
                for index in 0..frames {
                    input.channels[0][index] = 0.25;
                    input.channels[1][index] = -0.25;
                }
                while !stop.load(Ordering::Acquire) {
                    let mut data = process_data(frames, &mut input, &mut output, ptr::null_mut());
                    // A healthy block never reports a failure.
                    assert_eq!(audio.process(&mut data), kResultOk);
                }
            });

            for round in 0..200 {
                let bypass = round % 2 == 0;
                let text = format!(
                    r#"{{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":false,"bypass":{bypass}}}"#
                );
                let reader = ComWrapper::new(MemoryStream::from_bytes(text.as_bytes()));
                let pointer = reader.to_com_ptr::<IBStream>().expect("IBStream");
                if component.setState(pointer.as_ptr()) != kResultOk {
                    state_errors.fetch_add(1, Ordering::Relaxed);
                }

                let stream = ComWrapper::new(MemoryStream::new());
                let pointer = stream.to_com_ptr::<IBStream>().expect("IBStream");
                if component.getState(pointer.as_ptr()) != kResultOk {
                    state_errors.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let state: serde_json::Value =
                    serde_json::from_slice(&stream.bytes()).expect("state JSON");
                assert_eq!(state["room"], serde_json::json!("studio"));
                assert_eq!(state["head"], serde_json::json!("synth"));
                assert_eq!(state["meter"], serde_json::json!(false));
            }
            stop.store(true, Ordering::Release);
            assert_eq!(state_errors.load(Ordering::Relaxed), 0);
        });

        // The last loaded blob is what the bank holds, even though the audio
        // thread kept syncing the live core throughout.
        let final_state = state_json(&component);
        assert_eq!(final_state["room"], serde_json::json!("studio"));
        assert_eq!(final_state["head"], serde_json::json!("synth"));
        assert_eq!(final_state["meter"], serde_json::json!(false));
        assert_eq!(component.setActive(0), kResultOk);
    }
}
