//! The core crate carries the SPA channel-position ABI as plain `u32`
//! constants so it can build without libspa. This test pins every constant
//! against `pipewire::spa::sys`: if a future libspa release renumbers a
//! position, the Linux backend fails here instead of silently routing, say,
//! the rear pair to the side pair.

use abras_pipewire::mapping::spa as core;

#[test]
fn every_core_spa_position_matches_libspa() {
    use pipewire::spa::sys as pw;

    assert_eq!(
        core::SPA_AUDIO_CHANNEL_UNKNOWN,
        pw::SPA_AUDIO_CHANNEL_UNKNOWN
    );
    assert_eq!(core::SPA_AUDIO_CHANNEL_NA, pw::SPA_AUDIO_CHANNEL_NA);
    assert_eq!(core::SPA_AUDIO_CHANNEL_MONO, pw::SPA_AUDIO_CHANNEL_MONO);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FL, pw::SPA_AUDIO_CHANNEL_FL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FR, pw::SPA_AUDIO_CHANNEL_FR);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FC, pw::SPA_AUDIO_CHANNEL_FC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_LFE, pw::SPA_AUDIO_CHANNEL_LFE);
    assert_eq!(core::SPA_AUDIO_CHANNEL_SL, pw::SPA_AUDIO_CHANNEL_SL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_SR, pw::SPA_AUDIO_CHANNEL_SR);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FLC, pw::SPA_AUDIO_CHANNEL_FLC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FRC, pw::SPA_AUDIO_CHANNEL_FRC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_RC, pw::SPA_AUDIO_CHANNEL_RC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_RL, pw::SPA_AUDIO_CHANNEL_RL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_RR, pw::SPA_AUDIO_CHANNEL_RR);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TC, pw::SPA_AUDIO_CHANNEL_TC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TFL, pw::SPA_AUDIO_CHANNEL_TFL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TFC, pw::SPA_AUDIO_CHANNEL_TFC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TFR, pw::SPA_AUDIO_CHANNEL_TFR);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TRL, pw::SPA_AUDIO_CHANNEL_TRL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TRC, pw::SPA_AUDIO_CHANNEL_TRC);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TRR, pw::SPA_AUDIO_CHANNEL_TRR);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FLW, pw::SPA_AUDIO_CHANNEL_FLW);
    assert_eq!(core::SPA_AUDIO_CHANNEL_FRW, pw::SPA_AUDIO_CHANNEL_FRW);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TSL, pw::SPA_AUDIO_CHANNEL_TSL);
    assert_eq!(core::SPA_AUDIO_CHANNEL_TSR, pw::SPA_AUDIO_CHANNEL_TSR);
}
