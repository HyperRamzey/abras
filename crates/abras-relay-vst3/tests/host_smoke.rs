//! Loads the built `.so` through the exported `GetPluginFactory` symbol and
//! drives it exactly as a host would: factory -> createInstance -> setup ->
//! process. This is the only test that crosses the real dynamic-library
//! boundary; the others link the rlib. It also pins the per-platform entry
//! surface: the entries of the *other* module systems must not resolve.
//!
//! `cargo test` emits the cdylib as a per-unit build artifact, not as a final
//! artifact next to the test binary (nightly cargo keeps each unit's outputs
//! under `<target>/<profile>/build/abras-relay-vst3/<hash>/out/`), so the
//! resolver searches those directories as well as the `cargo build` output.
//! The test fails loudly if no artifact is found; it never skips.

mod common;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;

use abras_relay_vst3::{CONTROLLER_CID, PROCESSOR_CID};
use common::{BusBuffers, process_data};
use vst3::{ComPtr, Interface, Steinberg::Vst::*, Steinberg::*};

type GetPluginFactory = unsafe extern "system" fn() -> *mut IPluginFactory;

/// Module-system entry points the other platforms own. They must not resolve
/// on this target: a hit means another platform's init path was compiled in.
#[cfg(target_os = "linux")]
const FOREIGN_ENTRIES: &[&[u8]] = &[
    b"BundleEntry\0",
    b"BundleExit\0",
    b"InitDll\0",
    b"ExitDll\0",
];
#[cfg(target_os = "windows")]
const FOREIGN_ENTRIES: &[&[u8]] = &[
    b"ModuleEntry\0",
    b"ModuleExit\0",
    b"BundleEntry\0",
    b"BundleExit\0",
];
#[cfg(target_os = "macos")]
const FOREIGN_ENTRIES: &[&[u8]] = &[
    b"ModuleEntry\0",
    b"ModuleExit\0",
    b"InitDll\0",
    b"ExitDll\0",
];

fn cdylib_path() -> PathBuf {
    let name = format!(
        "{}abras_relay_vst3{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        let target = PathBuf::from(target);
        // Cargo resolves a relative CARGO_TARGET_DIR against the workspace
        // root, but the test process runs in the package directory.
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under <workspace>/crates/");
        roots.push(if target.is_absolute() {
            target
        } else {
            workspace.join(target)
        });
    }
    // `cargo test` runs the binary from `<target>/<profile>/...`; the profile
    // directory found on the walk names the target root.
    let mut directory = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from));
    while let Some(current) = directory {
        if current.ends_with("debug") || current.ends_with("release") {
            if let Some(root) = current.parent() {
                roots.push(root.to_path_buf());
            }
            break;
        }
        directory = current.parent().map(PathBuf::from);
    }

    for root in &roots {
        for candidate in artifact_candidates(root, profile, &name) {
            if candidate.exists() {
                return candidate;
            }
        }
    }
    panic!("`{name}` not found; run `cargo build -p abras-relay-vst3` before this test");
}

/// Where the cdylib can land: the final artifact (`cargo build`) and the
/// per-unit build directories `cargo test` emits.
fn artifact_candidates(root: &Path, profile: &str, name: &str) -> Vec<PathBuf> {
    let mut candidates = vec![root.join(profile).join(name), root.join(name)];
    let units = root
        .join(profile)
        .join("build")
        .join("abras-relay-vst3");
    if let Ok(entries) = std::fs::read_dir(&units) {
        for entry in entries.flatten() {
            candidates.push(entry.path().join("out").join(name));
            candidates.push(entry.path().join("out").join("deps").join(name));
        }
    }
    candidates
}

/// Resolve and call this platform's module entry points. Calling them (rather
/// than only looking them up) catches an entry that resolves but traps.
#[cfg(target_os = "linux")]
unsafe fn call_own_entries(library: &libloading::Library) {
    let entry: libloading::Symbol<unsafe extern "system" fn(*mut c_void) -> bool> =
        unsafe { library.get(b"ModuleEntry\0") }.expect("ModuleEntry symbol");
    assert!(unsafe { entry(ptr::null_mut()) });
    let exit: libloading::Symbol<unsafe extern "system" fn() -> bool> =
        unsafe { library.get(b"ModuleExit\0") }.expect("ModuleExit symbol");
    assert!(unsafe { exit() });
}

#[cfg(target_os = "windows")]
unsafe fn call_own_entries(library: &libloading::Library) {
    let init: libloading::Symbol<unsafe extern "system" fn() -> bool> =
        unsafe { library.get(b"InitDll\0") }.expect("InitDll symbol");
    assert!(unsafe { init() });
    let exit: libloading::Symbol<unsafe extern "system" fn() -> bool> =
        unsafe { library.get(b"ExitDll\0") }.expect("ExitDll symbol");
    assert!(unsafe { exit() });
}

#[cfg(target_os = "macos")]
unsafe fn call_own_entries(library: &libloading::Library) {
    let entry: libloading::Symbol<unsafe extern "system" fn(*mut c_void) -> bool> =
        unsafe { library.get(b"BundleEntry\0") }.expect("BundleEntry symbol");
    assert!(unsafe { entry(ptr::null_mut()) });
    let exit: libloading::Symbol<unsafe extern "system" fn() -> bool> =
        unsafe { library.get(b"BundleExit\0") }.expect("BundleExit symbol");
    assert!(unsafe { exit() });
}

fn assert_wrong_platform_entries_absent(library: &libloading::Library) {
    for symbol in FOREIGN_ENTRIES {
        // SAFETY: an absence check only resolves the address; the signature is
        // irrelevant because the lookup must fail.
        let found = unsafe { library.get::<unsafe extern "system" fn() -> bool>(*symbol) };
        assert!(
            found.is_err(),
            "wrong-platform entry point {:?} leaked into this build",
            String::from_utf8_lossy(&symbol[..symbol.len() - 1])
        );
    }
}

#[test]
fn the_exported_factory_creates_a_working_processor() {
    // The factory builds its core with `ShellConfig::from_env`. Point it at a
    // socket that cannot exist so this test stays a dry-path test and never
    // takes over a live daemon session on the developer's machine.
    // SAFETY: this test sets the socket path once before any processor exists,
    // and no other thread in this single-test binary reads that variable.
    unsafe {
        std::env::set_var(
            "ABRAS_DAEMON_SOCKET",
            "/nonexistent/abras-relay-m6-vst3.sock",
        );
    }
    let path = cdylib_path();
    let library = unsafe { libloading::Library::new(&path) }
        .unwrap_or_else(|error| panic!("load {}: {error}", path.display()));

    unsafe {
        call_own_entries(&library);
        assert_wrong_platform_entries_absent(&library);

        let symbol: libloading::Symbol<GetPluginFactory> = library
            .get(b"GetPluginFactory\0")
            .expect("GetPluginFactory symbol");
        let factory: ComPtr<IPluginFactory> = ComPtr::from_raw(symbol()).expect("non-null factory");

        assert_eq!(factory.countClasses(), 2);

        let mut class = std::mem::zeroed::<PClassInfo>();
        assert_eq!(factory.getClassInfo(0, &mut class), kResultOk);
        assert_eq!(class.cid, PROCESSOR_CID);
        let mut class = std::mem::zeroed::<PClassInfo>();
        assert_eq!(factory.getClassInfo(1, &mut class), kResultOk);
        assert_eq!(class.cid, CONTROLLER_CID);

        let mut object: *mut c_void = ptr::null_mut();
        let result = factory.createInstance(
            PROCESSOR_CID.as_ptr() as FIDString,
            FUnknown::IID.as_ptr() as FIDString,
            &mut object,
        );
        assert_eq!(result, kResultOk);
        assert!(!object.is_null());

        let component: ComPtr<IComponent> =
            ComPtr::from_raw(object as *mut IComponent).expect("processor");
        let audio = component
            .cast::<IAudioProcessor>()
            .expect("IAudioProcessor");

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
        for index in 0..frames {
            input.channels[0][index] = 0.25;
            input.channels[1][index] = -0.25;
        }
        let mut data = process_data(frames, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert_eq!(output.channels[0], input.channels[0]);
        assert_eq!(output.channels[1], input.channels[1]);
        assert_eq!(audio.getLatencySamples(), 0);

        assert_eq!(component.setActive(0), kResultOk);
    }
}
