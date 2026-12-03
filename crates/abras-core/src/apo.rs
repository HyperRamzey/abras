//! Equalizer APO `config.txt` generation for the HeSuVi 14-channel set.
//!
//! Equalizer APO is a C++ APO inside `audiodg.exe`; there is no pure-Rust
//! replacement in this scope. The pure-Rust path is to write the text config
//! APO already consumes plus the WAV it convolves.
//!
//! The generated chain follows HeSuVi's **default settings for a 7.1 output
//! device** (speaker positions 0, mix 1.00, LFE 2.00, master 1.00, front-only
//! connection). It is not a universal "proven design": HeSuVi's own template
//! also has 2/6/4-channel `ElseIf` branches, and this exporter emits only the
//! 7.1 branch.
//!
//! 1. `Stage: post-mix` keeps the chain out of the capture stage; the
//!    8-channel guard keeps it off every non-7.1 layout.
//! 2. Before the fan-out, the LFE is low-passed and added to C at +2.00
//!    (HeSuVi `SAVECLFVol` default: center 100, LFE 200).
//! 3. `Copy:` fans the eight 7.1 device channels out to the 14 named virtual
//!    channels (`L0 R1 SL0 ... C1`). APO's Copy filter creates a channel when
//!    the target name does not exist yet, which is what makes this possible.
//! 4. `Channel:` selects those 14 in WAV slot order. `Convolution:` assigns a
//!    multi-channel file to the selected channels in round-robin order, so WAV
//!    channel `n` lands on slot `n`.
//! 5. Each ear is summed into the virtual channels `LVI`/`RVI`; the connection
//!    stage then assigns every device channel, muting the six non-front channels
//!    — C, LFE and the four surrounds (HeSuVi `SAVEConn` front-only defaults).
//! 6. A final `Preamp:` supplies headroom.
//!
//! The guard is `If: outputChannelCount == 8`. The matrix needs the eight 7.1
//! channels; on any other layout APO cannot resolve those Copy sources and
//! treats a missing source as a constant, so the guard makes a non-7.1 device
//! pass through untouched. HeSuVi also guards its 7.1 branch this way, but has
//! separate 2/6/4-channel `ElseIf` branches that this exporter does not emit.
//!
//! APO requires the impulse response's sample rate to equal the device's
//! sample rate or the convolver is not created; [`ApoConfig::hesuvi`] refuses
//! a device rate other than 48 kHz for that reason. The exported file is 24,000
//! samples; a **full-length linear-phase IR** of that length would add half its
//! length — 12,000 samples, 250 ms at 48 kHz
//! ([`crate::hesuvi::HESUVI_LINEAR_PHASE_LATENCY_SAMPLES`]). The measured HRIRs
//! this exporter writes are not such a filter: they carry their own onset,
//! typically a few samples, and the config header states the distinction.
//!
//! LFE-only low-pass caveat: Windows or an AVR may apply bass redirection after
//! Equalizer APO has processed the signal, so `Filter: ON LP Fc 120 Hz` on the
//! LFE channel shapes only the discrete LFE, not redirected bass. APO's own
//! configuration reference recommends applying low-frequency filters to all
//! channels when redirected bass must be covered.

use crate::error::{Error, Result};
use crate::hesuvi::{
    Ear, HESUVI_CHANNELS, HESUVI_LINEAR_PHASE_LATENCY_SAMPLES, HESUVI_PEAK_DBFS,
    HESUVI_RESPONSE_SAMPLES, HESUVI_SAMPLE_RATE_HZ, SLOTS,
};

/// Name of the config file inside the export directory.
pub const APO_CONFIG_FILE: &str = "config.txt";
/// `Device: all` matches every output device (APO's documented special pattern).
pub const APO_DEVICE: &str = "all";
/// HeSuVi's default headroom preamp, in dB.
pub const APO_PREAMP_DB: f64 = -6.0;
/// LFE low-pass corner, in Hz. This exporter's convention (HeSuVi's shipped
/// template uses 111 Hz); 120 Hz is the common LFE crossover.
pub const APO_LFE_LOWPASS_HZ: f64 = 120.0;
/// HeSuVi `SAVECLFVol` default: center 100, LFE 200, so the LFE is added to C
/// at +2.00 before the 14-slot fan-out.
pub const APO_LFE_TO_CENTER: f64 = 2.0;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a shipped
/// binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb an exported config.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// A generated Equalizer APO configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ApoConfig {
    pub device: String,
    pub wav_file: String,
    pub preamp_db: f64,
    pub lfe_lowpass_hz: f64,
}

impl ApoConfig {
    /// The HeSuVi chain for `wav_file`, at a device rate that must equal the
    /// 48 kHz IR rate.
    pub fn hesuvi(wav_file: impl Into<String>, device_rate_hz: u32) -> Result<Self> {
        // SABOTAGE (env-gated, test-only): allow the rate mismatch so the
        // device-rate test can be shown red.
        let allow_mismatch = sabotage_flag("ABRAS_SABOTAGE_APO_RATE");
        if device_rate_hz != HESUVI_SAMPLE_RATE_HZ && !allow_mismatch {
            return Err(Error::msg(format!(
                "APO device rate {device_rate_hz} Hz does not match the \
                 {HESUVI_SAMPLE_RATE_HZ} Hz HeSuVi IR; Equalizer APO refuses to create the \
                 convolver when the rates differ — set the Windows output device to \
                 {HESUVI_SAMPLE_RATE_HZ} Hz"
            )));
        }
        Ok(Self {
            device: APO_DEVICE.to_string(),
            wav_file: wav_file.into(),
            preamp_db: APO_PREAMP_DB,
            lfe_lowpass_hz: APO_LFE_LOWPASS_HZ,
        })
    }

    /// Render the `config.txt` text.
    ///
    /// The slot table is the same one [`crate::hesuvi::SLOTS`] exports the WAV
    /// from, so the `Channel:` order and the round-robin assignment cannot
    /// drift from the sample order. Env-gated sabotages make the tests
    /// discriminate: `ABRAS_SABOTAGE_APO_PERMUTE=1` swaps two slots and
    /// `ABRAS_SABOTAGE_APO_DROP_CONN=1` omits the connection stage.
    pub fn render(&self) -> Result<String> {
        one_line("device", &self.device)?;
        one_line("convolution file", &self.wav_file)?;
        if !self.preamp_db.is_finite() || self.preamp_db > 0.0 {
            return Err(Error::msg(format!(
                "APO preamp must be a finite non-positive dB value, got {}",
                self.preamp_db
            )));
        }
        if !self.lfe_lowpass_hz.is_finite() || self.lfe_lowpass_hz <= 0.0 {
            return Err(Error::msg(format!(
                "APO LFE low-pass must be a positive frequency, got {}",
                self.lfe_lowpass_hz
            )));
        }
        let mut slots = SLOTS;
        if sabotage_flag("ABRAS_SABOTAGE_APO_PERMUTE") {
            slots.swap(2, 3);
        }
        let copy: Vec<String> = slots
            .iter()
            .map(|slot| format!("{}={}", slot.name, slot.source))
            .collect();
        let names: Vec<&str> = slots.iter().map(|slot| slot.name).collect();
        // Each ear is the sum of the slots whose HRIR is for that ear, in slot
        // order — exactly HeSuVi's mix.txt sums.
        let left: Vec<&str> = slots
            .iter()
            .filter(|slot| slot.ear == Ear::Left)
            .map(|slot| slot.name)
            .collect();
        let right: Vec<&str> = slots
            .iter()
            .filter(|slot| slot.ear == Ear::Right)
            .map(|slot| slot.name)
            .collect();
        let mut text = String::new();
        text.push_str(&format!(
            "# abras HeSuVi {HESUVI_CHANNELS}-channel set: {HESUVI_SAMPLE_RATE_HZ} Hz, \
             {HESUVI_RESPONSE_SAMPLES} samples ({:.0} ms) per direction, peak \
             {HESUVI_PEAK_DBFS} dBFS.\n",
            1000.0 * HESUVI_RESPONSE_SAMPLES as f64 / f64::from(HESUVI_SAMPLE_RATE_HZ)
        ));
        text.push_str(
            "# HeSuVi default settings: positions 0, mix 1.00, LFE 2.00, master 1.00, \
             front-only conn.\n",
        );
        text.push_str(&format!(
            "# A full-length linear-phase IR would add {HESUVI_LINEAR_PHASE_LATENCY_SAMPLES} \
             samples (250 ms); these measured HRIRs add only their own onset.\n"
        ));
        text.push_str(&format!("Device: {}\n", self.device));
        // The matrix names eight device channels. On any other layout APO
        // cannot resolve those Copy sources, and a missing source is treated
        // as a constant by the Copy filter; guard the chain instead of
        // injecting DC into virtual channels. HeSuVi also guards its 7.1
        // branch, but has separate 2/6/4-channel ElseIf branches that this
        // exporter does not emit.
        text.push_str(
            "# Needs a 7.1 output device; every other layout passes through untouched.\n",
        );
        text.push_str(
            "# LFE-only low-pass caveat: bass redirected after APO (Windows/AVR) bypasses it.\n",
        );
        text.push_str("If: outputChannelCount == 8\n");
        text.push_str("Stage: post-mix\n");
        // HeSuVi SAVECLFVol default (center 100, LFE 200): the low-passed LFE
        // is added to C before the fan-out, so the combined center is what C0
        // and C1 convolve.
        text.push_str("Channel: LFE\n");
        text.push_str(&format!("Filter: ON LP Fc {} Hz\n", self.lfe_lowpass_hz));
        text.push_str(&format!("Copy: C=C+{:.2}*LFE\n", APO_LFE_TO_CENTER));
        text.push_str("Channel: L R C LFE RL RR SL SR\n");
        text.push_str(&format!("Copy: {}\n", copy.join(" ")));
        text.push_str(&format!("Channel: {}\n", names.join(" ")));
        text.push_str(&format!("Convolution: {}\n", self.wav_file));
        // HeSuVi SAVEConn front-only defaults: L/R receive the virtual ear
        // sums and every other device channel is muted. The names match the
        // `Channel:` line above; APO's reference lists the subwoofer identifier
        // as `LFE` (older HeSuVi-exported profiles spell it `SUB`, an alias).
        text.push_str(&format!(
            "Copy: LVI={} RVI={}\n",
            left.join("+"),
            right.join("+")
        ));
        // SABOTAGE (env-gated, test-only): `=1|true` omits the connection stage
        // so the all-device-channels test and the golden text can be shown red.
        if !sabotage_flag("ABRAS_SABOTAGE_APO_DROP_CONN") {
            text.push_str("Copy: L=LVI R=RVI SL=0.0 SR=0.0 C=0.0 LFE=0.0 RL=0.0 RR=0.0\n");
        }
        // The `Channel:` selection persists; `Channel: all` makes the Preamp
        // cover every output channel after the connection stage.
        text.push_str("Channel: all\n");
        text.push_str(&format!("Preamp: {} dB\n", self.preamp_db));
        text.push_str("EndIf:\n");
        Ok(text)
    }

    /// Render and write `config.txt` at `path`.
    pub fn write(&self, path: &std::path::Path) -> Result<()> {
        std::fs::write(path, self.render()?)?;
        Ok(())
    }
}

/// A config value must be one line and non-empty, or it would inject commands.
fn one_line(field: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::msg(format!("APO {field} must not be empty")));
    }
    if value.contains(['\n', '\r']) {
        return Err(Error::msg(format!(
            "APO {field} contains a line break, which would inject another command"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTED: &str = "\
# abras HeSuVi 14-channel set: 48000 Hz, 24000 samples (500 ms) per direction, peak -2 dBFS.
# HeSuVi default settings: positions 0, mix 1.00, LFE 2.00, master 1.00, front-only conn.
# A full-length linear-phase IR would add 12000 samples (250 ms); these measured HRIRs add only their own onset.
Device: all
# Needs a 7.1 output device; every other layout passes through untouched.
# LFE-only low-pass caveat: bass redirected after APO (Windows/AVR) bypasses it.
If: outputChannelCount == 8
Stage: post-mix
Channel: LFE
Filter: ON LP Fc 120 Hz
Copy: C=C+2.00*LFE
Channel: L R C LFE RL RR SL SR
Copy: L0=L R1=L SL0=SL SR1=SL RL0=RL RR1=RL C0=C R0=R L1=R SR0=SR SL1=SR RR0=RR RL1=RR C1=C
Channel: L0 R1 SL0 SR1 RL0 RR1 C0 R0 L1 SR0 SL1 RR0 RL1 C1
Convolution: hesuvi.wav
Copy: LVI=L0+SL0+RL0+C0+L1+SL1+RL1 RVI=R1+SR1+RR1+R0+SR0+RR0+C1
Copy: L=LVI R=RVI SL=0.0 SR=0.0 C=0.0 LFE=0.0 RL=0.0 RR=0.0
Channel: all
Preamp: -6 dB
EndIf:
";

    #[test]
    fn config_lines_are_exact() {
        let cfg = ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).unwrap();
        assert_eq!(cfg.render().unwrap(), EXPECTED);
    }

    #[test]
    fn conn_stage_assigns_every_device_channel_after_convolution() {
        let cfg = ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).unwrap();
        let text = cfg.render().unwrap();
        let after_conv = text
            .split_once("Convolution:")
            .expect("config must contain a Convolution line")
            .1;
        let assigned: Vec<&str> = after_conv
            .lines()
            .filter_map(|line| line.strip_prefix("Copy: "))
            .flat_map(|line| line.split_whitespace())
            .filter_map(|assignment| assignment.split_once('=').map(|(target, _)| target))
            .collect();
        for channel in ["L", "R", "C", "LFE", "RL", "RR", "SL", "SR"] {
            assert!(
                assigned.contains(&channel),
                "device channel {channel} is not a Copy target after Convolution; got {assigned:?}"
            );
        }
    }

    #[test]
    fn device_rate_must_match_the_ir_rate() {
        assert!(ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).is_ok());
        let err = ApoConfig::hesuvi("hesuvi.wav", 44_100)
            .expect_err("44.1 kHz device with a 48 kHz IR must be refused")
            .to_string();
        assert!(
            err.contains("44100"),
            "error does not name the device rate: {err}"
        );
        assert!(
            err.contains("48000"),
            "error does not name the IR rate: {err}"
        );
    }

    #[test]
    fn injection_and_bad_values_are_refused() {
        let mut cfg = ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).unwrap();
        cfg.wav_file = "a.wav\nPreamp: 6 dB".into();
        assert!(
            cfg.render().is_err(),
            "newline in the convolution path must be refused"
        );
        let mut cfg = ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).unwrap();
        cfg.preamp_db = 3.0;
        assert!(cfg.render().is_err(), "a positive preamp must be refused");
        let mut cfg = ApoConfig::hesuvi("hesuvi.wav", HESUVI_SAMPLE_RATE_HZ).unwrap();
        cfg.lfe_lowpass_hz = 0.0;
        assert!(cfg.render().is_err(), "a zero LFE corner must be refused");
    }

    /// Sabotage switches are affirmative-only: a gate or profiling matrix that
    /// exports every flag as `0`, `false`, or empty must not perturb the exporter.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for on in [Some("1"), Some("true")] {
            assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
        }
        // Exercise the environment path under a name no production switch uses.
        let name = "ABRAS_SABOTAGE_TEST_APO_SEMANTICS";
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "unset must be disabled");
        for off in ["0", "false", ""] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, off) };
            assert!(!sabotage_flag(name), "{off:?} must be disabled");
        }
        for on in ["1", "true"] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, on) };
            assert!(sabotage_flag(name), "{on:?} must be enabled");
        }
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "removed must be disabled");
    }
}
