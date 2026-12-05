//! ABRAS Relay — VST 3 shell.
//!
//! This crate is the VST 3 ABI layer over [`abras_relay_plugin::ShellCore`].
//! It implements the three VST 3 classes a host needs (factory, audio
//! component/processor, edit controller) and exports the platform entry
//! points. It contains **no relay logic of its own**: the worker, the SPSC
//! ring, the PDC delay line, the parameter model and the `abras-relay-state/1`
//! schema all live in `abras-relay-plugin`, which the CLAP shell uses too.
//!
//! # What the shell maps
//!
//! - `setupProcessing` opens the relay session (`ShellCore::open_session`) and
//!   freezes the reported `pdc_frames`; `getLatencySamples` returns that value.
//!   VST 3 forbids a latency change while the processor is active, and the core
//!   only publishes a new PDC at activation, so a setup call that arrives while
//!   active is refused with `kResultFalse` instead of borrowing the core
//!   against a running `process`.
//! - `process` forwards the host's stereo mix to the core and emits its dry,
//!   PDC-aligned monitor output. Parameter-change points are applied at their
//!   sample offsets by splitting the block; the path allocates nothing and
//!   takes no locks.
//! - `IComponent::getState`/`setState` are legal while the processor is
//!   active, so they never borrow the live session: a never-opened core parses
//!   the schema, a lock-free parameter bank holds the host-visible values, and
//!   the last `list_sources` snapshot maps selector indices back to ids. The
//!   audio thread syncs the bank into the live core at every block start (and
//!   on a bufferless flush). The controller replays the blob through
//!   `setComponentState`.
//! - The controller publishes the four relay parameters (`Room`, `Head`,
//!   `Meter`, `Bypass`) and their display strings. The room/head selector
//!   range is a fixed 64-step host-format constant (`bridge::SELECTOR_STEP_COUNT`)
//!   because VST 3 parameter lists are static while `list_sources` is runtime.
//!
//! # Output semantics
//!
//! The v2 PCM plane is client-to-daemon only: the daemon renders the audio to
//! its own output device. The plugin's output is therefore the host's dry mix
//! delayed by `pdc_frames`, not a processed return. With no session it is a
//! latency-free direct monitor path.
//!
//! # Safety
//!
//! All `unsafe` is confined to the COM/ABI shim in this crate. Every exported
//! C entry point (`GetPluginFactory`, `ModuleEntry`/`ModuleExit`,
//! `BundleEntry`/`BundleExit`, `InitDll`/`ExitDll`) is wrapped in
//! `catch_unwind`. On the COM side the boundary covers the methods that reach
//! the relay core or a host stream: `terminate`, `Drop`, `setActive`,
//! `setState`, `getState`, `setupProcessing`, `process` and the controller's
//! `setComponentState`. The remaining COM methods only validate pointers, copy
//! fixed fields or return constants, and run without a boundary. A panic
//! inside `ShellCore::process` is contained by the core's own boundary, which
//! falls back to a direct dry copy; the shell's boundary additionally silences
//! the block when a shell-level panic escapes `process_impl`.

// One VST 3 entry family exists per host platform: `ModuleEntry` on Linux,
// `InitDll` on Windows, `BundleEntry` on macOS. On any other `target_os` the
// library would compile without the symbol its host searches for, so fail here
// instead of shipping a bundle that loads and then exposes no entry point.
#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
compile_error!(
    "abras-relay-vst3 supports only linux, windows and macos; \
     this target has no VST 3 module entry point"
);

pub mod bridge;

mod bank;
mod controller;
mod processor;
mod state;
mod stream;

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use abras_relay_plugin::ShellConfig;
use vst3::{Class, ComPtr, ComWrapper, Steinberg::Vst::*, Steinberg::*, uid};

/// VST 3 class id of the audio component (`ABRS`/`RELY`/`PROC`/1).
pub const PROCESSOR_CID: TUID = uid(0x4142_5253, 0x5245_4C59, 0x5052_4F43, 0x0000_0001);
/// VST 3 class id of the edit controller (`ABRS`/`RELY`/`CONT`/2).
pub const CONTROLLER_CID: TUID = uid(0x4142_5253, 0x5245_4C59, 0x434F_4E54, 0x0000_0002);

const PLUGIN_NAME: &str = "ABRAS Relay";
const VENDOR: &str = "ABRAS";
const VENDOR_URL: &str = "https://github.com/HyperRamzey/abras";

/// `ABRAS_SABOTAGE_*` switches, read once at construction, off the audio path.
///
/// The reader exists only in dev/test builds: `cfg(test)` covers this crate's
/// unit tests, and `debug_assertions` covers the integration tests
/// (`tests/*.rs` link the rlib without `cfg(test)`) and a debug pluginval
/// build. The shipped `--release` bundle compiles the stub below instead, so
/// no environment variable can perturb a distributed plugin — in particular
/// `ABRAS_SABOTAGE_VST3_PANIC`/`_NO_CATCH` can no longer crash a host. Run a
/// sabotage leg from a non-release build.
#[cfg(any(test, debug_assertions))]
pub(crate) fn flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Release-build stub: the shipped plugin ignores every `ABRAS_SABOTAGE_*`
/// variable. `debug_assertions` is off under `--release`, so the environment
/// is never read there and the flag names are not retained in the artifact.
#[cfg(not(any(test, debug_assertions)))]
pub(crate) fn flag(_name: &str) -> bool {
    false
}

/// Run one COM body under `catch_unwind`, returning `fallback` on a panic.
pub(crate) fn guard<F>(fallback: tresult, body: F) -> tresult
where
    F: FnOnce() -> tresult,
{
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => fallback,
    }
}

/// Build a fresh plugin factory. `None` only if the COM wrapper cannot expose
/// `IPluginFactory` (a build defect, not a runtime condition).
#[must_use]
pub fn plugin_factory() -> Option<ComPtr<IPluginFactory>> {
    ComWrapper::new(Factory).to_com_ptr::<IPluginFactory>()
}

/// Build a processor with an explicit config. The factory uses
/// [`ShellConfig::from_env`]; this entry exists for embedding and for tests
/// that need a fast or explicit socket path.
#[must_use]
pub fn create_processor(config: ShellConfig) -> Option<ComPtr<IComponent>> {
    ComWrapper::new(processor::Processor::with_config(config)).to_com_ptr::<IComponent>()
}

/// Build a controller with an explicit config (its core never opens a
/// session; the config only supplies timeouts if an editor is added later).
#[must_use]
pub fn create_controller(config: ShellConfig) -> Option<ComPtr<IEditController>> {
    ComWrapper::new(controller::Controller::with_config(config)).to_com_ptr::<IEditController>()
}

struct Factory;

impl Class for Factory {
    // Hosts query the newest interface they know: 3 for Unicode class info,
    // 2 for subcategories/vendor/version, 1 as the floor.
    type Interfaces = (IPluginFactory, IPluginFactory2, IPluginFactory3);
}

/// The SDK version the bindings were generated from, as a NUL-terminated
/// static in the `vst3` crate.
fn sdk_version() -> &'static str {
    // Safety: `SDKVersionString` is a `'static` NUL-terminated C string in the
    // generated bindings.
    unsafe { std::ffi::CStr::from_ptr(SDKVersionString) }
        .to_str()
        .unwrap_or("VST 3")
}

/// Fill the shared class fields of a `PClassInfo2`.
///
/// # Safety
/// `info` must be null or point to a writable `PClassInfo2`.
unsafe fn class_info2(index: int32, info: *mut PClassInfo2) -> tresult {
    if info.is_null() {
        return kInvalidArgument;
    }
    // SAFETY: `info` is non-null (checked above) and points to a writable VST 3
    // info struct owned by the host for this call.
    let info = unsafe { &mut *info };
    info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
    info.classFlags = 0;
    match index {
        0 => {
            info.cid = PROCESSOR_CID;
            stream::copy_cstring("Audio Module Class", &mut info.category);
            stream::copy_cstring(PLUGIN_NAME, &mut info.name);
            stream::copy_cstring("Fx", &mut info.subCategories);
        }
        1 => {
            info.cid = CONTROLLER_CID;
            stream::copy_cstring("Component Controller Class", &mut info.category);
            stream::copy_cstring(PLUGIN_NAME, &mut info.name);
            stream::copy_cstring("", &mut info.subCategories);
        }
        _ => return kInvalidArgument,
    }
    stream::copy_cstring(VENDOR, &mut info.vendor);
    stream::copy_cstring(env!("CARGO_PKG_VERSION"), &mut info.version);
    stream::copy_cstring(sdk_version(), &mut info.sdkVersion);
    kResultOk
}

/// Fill the Unicode variant of the class fields (`PClassInfoW`).
///
/// # Safety
/// `info` must be null or point to a writable `PClassInfoW`.
unsafe fn class_info_w(index: int32, info: *mut PClassInfoW) -> tresult {
    if info.is_null() {
        return kInvalidArgument;
    }
    // SAFETY: `info` is non-null (checked above) and points to a writable VST 3
    // info struct owned by the host for this call.
    let info = unsafe { &mut *info };
    info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
    info.classFlags = 0;
    match index {
        0 => {
            info.cid = PROCESSOR_CID;
            stream::copy_cstring("Audio Module Class", &mut info.category);
            stream::copy_wstring(PLUGIN_NAME, &mut info.name);
            stream::copy_cstring("Fx", &mut info.subCategories);
        }
        1 => {
            info.cid = CONTROLLER_CID;
            stream::copy_cstring("Component Controller Class", &mut info.category);
            stream::copy_wstring(PLUGIN_NAME, &mut info.name);
            stream::copy_cstring("", &mut info.subCategories);
        }
        _ => return kInvalidArgument,
    }
    stream::copy_wstring(VENDOR, &mut info.vendor);
    stream::copy_wstring(env!("CARGO_PKG_VERSION"), &mut info.version);
    stream::copy_wstring(sdk_version(), &mut info.sdkVersion);
    kResultOk
}

impl IPluginFactory2Trait for Factory {
    unsafe fn getClassInfo2(&self, index: int32, info: *mut PClassInfo2) -> tresult {
        // SAFETY: forwarded from this ABI method's caller.
        unsafe { class_info2(index, info) }
    }
}

impl IPluginFactory3Trait for Factory {
    unsafe fn getClassInfoUnicode(&self, index: int32, info: *mut PClassInfoW) -> tresult {
        // SAFETY: forwarded from this ABI method's caller.
        unsafe { class_info_w(index, info) }
    }

    unsafe fn setHostContext(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }
}

impl IPluginFactoryTrait for Factory {
    unsafe fn getFactoryInfo(&self, info: *mut PFactoryInfo) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `info` is non-null (checked above) and points to a writable VST 3
        // info struct owned by the host for this call.
        let info = unsafe { &mut *info };
        stream::copy_cstring(VENDOR, &mut info.vendor);
        stream::copy_cstring(VENDOR_URL, &mut info.url);
        stream::copy_cstring("", &mut info.email);
        info.flags = PFactoryInfo_::FactoryFlags_::kUnicode as int32;
        kResultOk
    }

    unsafe fn countClasses(&self) -> int32 {
        2
    }

    unsafe fn getClassInfo(&self, index: int32, info: *mut PClassInfo) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `info` is non-null (checked above) and points to a writable VST 3
        // info struct owned by the host for this call.
        let info = unsafe { &mut *info };
        info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        match index {
            0 => {
                info.cid = PROCESSOR_CID;
                stream::copy_cstring("Audio Module Class", &mut info.category);
                stream::copy_cstring(PLUGIN_NAME, &mut info.name);
                kResultOk
            }
            1 => {
                info.cid = CONTROLLER_CID;
                stream::copy_cstring("Component Controller Class", &mut info.category);
                stream::copy_cstring(PLUGIN_NAME, &mut info.name);
                kResultOk
            }
            _ => kInvalidArgument,
        }
    }

    unsafe fn createInstance(
        &self,
        cid: FIDString,
        iid: FIDString,
        obj: *mut *mut c_void,
    ) -> tresult {
        if cid.is_null() || iid.is_null() || obj.is_null() {
            return kInvalidArgument;
        }
        // The host reads this slot even when creation fails, and
        // `queryInterface` leaves `obj` untouched when it refuses an iid, so
        // null it before anything can return a failure.
        // SAFETY: `obj` is non-null (checked above) and writable.
        unsafe { *obj = ptr::null_mut() };
        // SAFETY: `cid` is non-null and points to the class id the host passed
        // to `createInstance`.
        let class = unsafe { *(cid as *const TUID) };
        let instance: Option<ComPtr<FUnknown>> = match class {
            PROCESSOR_CID => ComWrapper::new(processor::Processor::new()).to_com_ptr::<FUnknown>(),
            CONTROLLER_CID => {
                ComWrapper::new(controller::Controller::new()).to_com_ptr::<FUnknown>()
            }
            // A class id this factory does not serve is "no interface", not a
            // caller error (VST 3 `IPluginFactory::createInstance`).
            _ => {
                if flag("ABRAS_SABOTAGE_VST3_CREATE") {
                    // Pre-fix leg: an unknown class id was handed a processor
                    // instead of `kNoInterface`.
                    ComWrapper::new(processor::Processor::new()).to_com_ptr::<FUnknown>()
                } else {
                    return kNoInterface;
                }
            }
        };
        let Some(instance) = instance else {
            return kNoInterface;
        };
        let pointer = instance.as_ptr();
        // SAFETY: `pointer` is a live FUnknown owned by `instance`, which stays
        // in scope for the call. `queryInterface` adds the reference the host
        // receives in `obj`; dropping `instance` releases ours.
        unsafe { ((*(*pointer).vtbl).queryInterface)(pointer, iid as *mut TUID, obj) }
    }
}

/// VST 3 factory entry point (all platforms).
#[unsafe(no_mangle)]
pub extern "system" fn GetPluginFactory() -> *mut IPluginFactory {
    match catch_unwind(plugin_factory) {
        Ok(Some(factory)) => factory.into_raw(),
        _ => ptr::null_mut(),
    }
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleEntry(_library_handle: *mut c_void) -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleExit() -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn BundleEntry(_bundle_ref: *mut c_void) -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn BundleExit() -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn InitDll() -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn ExitDll() -> bool {
    catch_unwind(|| true).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::flag;

    /// The reader must be live in test builds (the ABI legs depend on it) and
    /// must accept only the explicit affirmatives, so a gate that exports
    /// every flag as `0` cannot perturb a green run. In `--release` this test
    /// does not exist and [`flag`] is the constant-false stub.
    #[test]
    fn sabotage_flags_are_read_only_in_test_builds_and_need_an_affirmative() {
        const PROBE: &str = "ABRAS_SABOTAGE_VST3_UNIT_PROBE";
        // SAFETY: `PROBE` is unique to this test and no other thread in this
        // binary reads it, so the process environment is not observed racing.
        unsafe { std::env::set_var(PROBE, "1") };
        assert!(flag(PROBE));
        // SAFETY: same as above.
        unsafe { std::env::set_var(PROBE, "true") };
        assert!(flag(PROBE));
        for off in ["0", "false", "", "yes", "true "] {
            // SAFETY: same as above.
            unsafe { std::env::set_var(PROBE, off) };
            assert!(!flag(PROBE), "{off:?} must not enable a sabotage leg");
        }
        // SAFETY: same as above.
        unsafe { std::env::remove_var(PROBE) };
        assert!(!flag(PROBE));
    }

    /// Source-level guard for the release contract: the env reader must keep
    /// its `cfg(any(test, debug_assertions))` gate and the shipped build its
    /// constant-false stub under the inverse gate. The artifact-level proof is
    /// `tests/release_artifact.rs`; this test runs in every `cargo test` and
    /// fails as soon as the gate is dropped, before a release build exists.
    ///
    /// Sabotage: delete the gate line above the reader — this test goes red.
    #[test]
    fn the_sabotage_reader_is_gated_out_of_release_builds() {
        let source = include_str!("lib.rs");
        // The expected snippets also appear in this test; only the production
        // half of the file counts, so a test literal can never mask a removed
        // gate.
        let (production, tests) = source
            .split_once("#[cfg(test)]\nmod tests {")
            .expect("the lib.rs test module marker");
        assert!(tests.contains("fn the_sabotage_reader_is_gated_out_of_release_builds"));

        let gated_reader =
            "#[cfg(any(test, debug_assertions))]\npub(crate) fn flag(name: &str) -> bool {";
        let release_stub =
            "#[cfg(not(any(test, debug_assertions)))]\npub(crate) fn flag(_name: &str) -> bool {";
        assert!(
            production.contains(gated_reader),
            "the env-reading `flag` lost its `cfg(any(test, debug_assertions))` gate; \
             a release VST 3 would then carry ABRAS_SABOTAGE_* readers"
        );
        assert!(
            production.contains(release_stub),
            "the constant-false `flag` stub (release build) is missing or wrongly gated"
        );
    }

    /// The Safety docs must name exactly the COM methods that run inside a
    /// panic boundary here, and nothing broader. The set is derived from the
    /// sources, where a method counts when its body calls `guard` or
    /// `catch_unwind`; the expected list below pins it, so dropping a boundary
    /// or adding one without the docs is red.
    ///
    /// Sabotage: remove a `guard` (e.g. from `setState`) — the derived set no
    /// longer matches and this test goes red; restore the old "guarded as
    /// well" wording — the absence check goes red.
    #[test]
    fn the_panic_boundary_claim_matches_the_guarded_methods() {
        fn guarded(source: &str) -> Vec<&str> {
            let mut found: Vec<&str> = Vec::new();
            let mut current = "";
            for line in source.lines() {
                let trimmed = line.trim_start();
                if let Some(rest) = trimmed
                    .strip_prefix("unsafe fn ")
                    .or_else(|| trimmed.strip_prefix("fn "))
                {
                    current = rest
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .next()
                        .unwrap_or("");
                }
                let is_body = !trimmed.starts_with("//");
                let guards = trimmed.contains("guard(kResultFalse")
                    || trimmed.contains("catch_unwind(AssertUnwindSafe");
                if is_body && guards && !current.is_empty() && !found.contains(&current) {
                    found.push(current);
                }
            }
            found
        }

        let mut methods = guarded(include_str!("processor.rs"));
        methods.extend(guarded(include_str!("controller.rs")));
        methods.sort_unstable();
        assert_eq!(
            methods,
            [
                "drop",
                "getState",
                "process",
                "setActive",
                "setComponentState",
                "setState",
                "setupProcessing",
                "terminate",
            ],
            "the guarded COM method set changed; update the Safety docs and this list"
        );

        let source = include_str!("lib.rs");
        let (production, _) = source
            .split_once("#[cfg(test)]\nmod tests {")
            .expect("the lib.rs test module marker");
        assert!(
            !production.contains("guarded as well"),
            "the Safety docs reinstated the blanket claim that every host-reachable COM body is guarded"
        );
        let (_, safety) = production
            .split_once("//! # Safety")
            .expect("the Safety section");
        let safety = safety.split("//! #").next().unwrap_or(safety);
        for method in methods {
            let token = if method == "drop" {
                "`Drop`".to_owned()
            } else {
                format!("`{method}`")
            };
            assert!(
                safety.contains(&token),
                "the Safety section does not name the guarded method {token}"
            );
        }
    }

    /// Source-level guard for the platform gate: on a `target_os` with no VST 3
    /// entry point the crate must fail to compile rather than ship a library
    /// that loads and exposes nothing. No unsupported target is installed on
    /// this host, so the negative compile is not runnable here; this pins the
    /// gate and its three-platform predicate.
    ///
    /// Sabotage: delete the `compile_error!` block — this test goes red.
    #[test]
    fn unsupported_targets_fail_at_compile_time() {
        let source = include_str!("lib.rs");
        let (production, _) = source
            .split_once("#[cfg(test)]\nmod tests {")
            .expect("the lib.rs test module marker");
        let gate = "#[cfg(not(any(target_os = \"linux\", target_os = \"windows\", \
                    target_os = \"macos\")))]\ncompile_error!(";
        assert!(
            production.contains(gate),
            "the compile-time platform gate is missing or its platform set changed"
        );
    }
}
