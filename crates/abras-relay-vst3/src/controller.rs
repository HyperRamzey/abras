//! The VST 3 edit controller: the four relay parameters, their display
//! strings, and the component-state mirror the host loads presets through.
//!
//! The controller never opens a daemon session and never runs on the audio
//! thread. It owns a `ShellCore` purely as a parameter/state model: the core's
//! `set_param`, `restore`, `param_value` and `selected_room/head` methods all
//! take `&self`, so no interior mutability is needed here. The authoritative
//! state blob is the component's (`IComponent::getState`); `setComponentState`
//! replays it into this model so the host's parameter display matches the
//! loaded preset.

use std::ptr;
use std::slice;

use abras_relay_plugin::{ParamId, ShellConfig, ShellCore};
use vst3::{Class, Steinberg::Vst::*, Steinberg::*};

use crate::{bridge, flag, guard, stream};

const PARAM_NAMES: [&str; 4] = ["Room", "Head", "Meter", "Bypass"];

/// Boolean plain value -> normalized value, matching `bridge::decode`.
fn bool_normalized(plain: ParamValue) -> ParamValue {
    if plain >= 0.5 { 1.0 } else { 0.0 }
}

pub(crate) struct Controller {
    core: ShellCore,
    /// Test-only `ABRAS_SABOTAGE_VST3_STATE_SCHEMA` leg: [`crate::flag`] is a
    /// constant-false stub in a release build.
    sabotage_state_schema: bool,
}

impl Class for Controller {
    type Interfaces = (IEditController,);
}

impl Controller {
    pub(crate) fn new() -> Self {
        Self::with_config(ShellConfig::from_env())
    }

    pub(crate) fn with_config(config: ShellConfig) -> Self {
        Self {
            core: ShellCore::new(config),
            sabotage_state_schema: flag("ABRAS_SABOTAGE_VST3_STATE_SCHEMA"),
        }
    }
}

impl IPluginBaseTrait for Controller {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }

    unsafe fn terminate(&self) -> tresult {
        kResultOk
    }
}

impl IEditControllerTrait for Controller {
    unsafe fn setComponentState(&self, state: *mut IBStream) -> tresult {
        guard(kResultFalse, || {
            if state.is_null() {
                return kInvalidArgument;
            }
            // SAFETY: `state` is non-null and the host guarantees a live
            // IBStream for the duration of this call.
            let Some(json) = (unsafe { stream::read_stream_string(state) }) else {
                return kResultFalse;
            };
            if self.sabotage_state_schema {
                // Pre-fix leg: the blob was accepted without checking its
                // schema tag, so a foreign preset "restored" as a no-op.
                return kResultOk;
            }
            if self.core.restore(&json).is_ok() {
                kResultOk
            } else {
                kResultFalse
            }
        })
    }

    unsafe fn setState(&self, _state: *mut IBStream) -> tresult {
        // Controller-only state: the relay has none. The component blob is the
        // single source of truth and arrives through `setComponentState`.
        kResultOk
    }

    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        if state.is_null() {
            kInvalidArgument
        } else {
            kResultOk
        }
    }

    unsafe fn getParameterCount(&self) -> int32 {
        bridge::PARAM_COUNT
    }

    unsafe fn getParameterInfo(&self, param_index: int32, info: *mut ParameterInfo) -> tresult {
        if info.is_null() || !(0..bridge::PARAM_COUNT).contains(&param_index) {
            return kInvalidArgument;
        }
        let index = param_index as usize;
        // SAFETY: `info` is non-null and points to a writable ParameterInfo.
        let info = unsafe { &mut *info };
        info.id = index as ParamID;
        stream::copy_wstring(PARAM_NAMES[index], &mut info.title);
        stream::copy_wstring(PARAM_NAMES[index], &mut info.shortTitle);
        stream::copy_wstring("", &mut info.units);
        info.stepCount = bridge::step_count(index as u32);
        info.defaultNormalizedValue = match index as u32 {
            bridge::PARAM_METER => 1.0,
            _ => 0.0,
        };
        info.unitId = 0;
        info.flags = ParameterInfo_::ParameterFlags_::kCanAutomate;
        kResultOk
    }

    unsafe fn getParamStringByValue(
        &self,
        id: ParamID,
        value_normalized: ParamValue,
        string: *mut String128,
    ) -> tresult {
        if string.is_null() {
            return kInvalidArgument;
        }
        let Some(display) = bridge::display(id, value_normalized) else {
            return kInvalidArgument;
        };
        // SAFETY: `string` is non-null and points to a writable String128.
        unsafe { stream::copy_wstring(&display, &mut *string) };
        kResultOk
    }

    unsafe fn getParamValueByString(
        &self,
        id: ParamID,
        string: *mut TChar,
        value_normalized: *mut ParamValue,
    ) -> tresult {
        if string.is_null() || value_normalized.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `string` is non-null and NUL-terminated (host contract).
        let len = unsafe { stream::len_wstring(string as *const TChar) };
        // SAFETY: the first `len` TChars were just measured as initialized.
        let Ok(text) =
            String::from_utf16(unsafe { slice::from_raw_parts(string as *const u16, len) })
        else {
            return kInvalidArgument;
        };
        let text = text.trim().to_ascii_lowercase();
        let value = match id {
            bridge::PARAM_ROOM | bridge::PARAM_HEAD => match text.parse::<u32>() {
                Ok(plain) => bridge::selector_normalized(plain),
                Err(_) => return kInvalidArgument,
            },
            bridge::PARAM_METER | bridge::PARAM_BYPASS => match text.as_str() {
                "on" | "1" | "true" => 1.0,
                "off" | "0" | "false" => 0.0,
                _ => return kInvalidArgument,
            },
            _ => return kInvalidArgument,
        };
        // SAFETY: `value_normalized` is non-null and writable.
        unsafe { *value_normalized = value };
        kResultOk
    }

    unsafe fn normalizedParamToPlain(
        &self,
        id: ParamID,
        value_normalized: ParamValue,
    ) -> ParamValue {
        bridge::decode(id, value_normalized).map_or(0.0, |(_, value)| f64::from(value))
    }

    unsafe fn plainParamToNormalized(&self, id: ParamID, plain_value: ParamValue) -> ParamValue {
        if !plain_value.is_finite() {
            return 0.0;
        }
        match id {
            bridge::PARAM_ROOM | bridge::PARAM_HEAD => {
                bridge::selector_normalized(plain_value.max(0.0).round() as u32)
            }
            bridge::PARAM_METER | bridge::PARAM_BYPASS => bool_normalized(plain_value),
            _ => 0.0,
        }
    }

    unsafe fn getParamNormalized(&self, id: ParamID) -> ParamValue {
        let param = match id {
            bridge::PARAM_ROOM => ParamId::Room,
            bridge::PARAM_HEAD => ParamId::Head,
            bridge::PARAM_METER => ParamId::Meter,
            bridge::PARAM_BYPASS => ParamId::Bypass,
            _ => return 0.0,
        };
        bridge::encode(id, self.core.param_value(param)).unwrap_or(0.0)
    }

    unsafe fn setParamNormalized(&self, id: ParamID, value: ParamValue) -> tresult {
        let Some((param, plain)) = bridge::decode(id, value) else {
            return kInvalidArgument;
        };
        self.core.set_param(param, plain);
        kResultOk
    }

    unsafe fn setComponentHandler(&self, _handler: *mut IComponentHandler) -> tresult {
        kResultOk
    }

    unsafe fn createView(&self, _name: FIDString) -> *mut IPlugView {
        ptr::null_mut()
    }
}
