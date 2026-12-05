//! Contract tests for the relay shell core against a loopback mock daemon.
//!
//! Each invariant carries the `ABRAS_SABOTAGE_*` switch documented on it; run
//! the suite once plain (green) and once with the switch set (red) to show the
//! test discriminates.

// The mock relay is a Unix-socket server, so this target is Unix-only.
#![cfg(unix)]

mod common;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use abras_relay_plugin::{ParamId, ShellCore, Status};
use abras_relay_protocol::frame::FrameKind;
use common::{MockConfig, MockRelay, wait_until};
use serde_json::Value;

fn live_core(mock: &MockRelay) -> ShellCore {
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Live, "{report:?}");
    core
}

fn selector_targets(mock: &MockRelay, command: &str, target: &str) -> usize {
    mock.stats
        .command_targets(command)
        .iter()
        .filter(|sent| sent.as_str() == target)
        .count()
}

/// The reported latency is the daemon's `pdc_frames` (`pre_roll + latency`),
/// and the dry path is delayed by exactly that many frames.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_LATENCY=1` reports `pdc + 1` while still
/// applying `pdc`, so both assertions go red.
#[test]
fn latency_report_matches_the_open_reply_and_delays_the_dry_path() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = live_core(&mock);
    let expected = mock.config.pdc_frames() as usize;
    assert_eq!(core.latency_frames() as usize, expected);

    let block = 512usize;
    let mut in_l = vec![0.0f32; block];
    let mut in_r = vec![0.0f32; block];
    let mut out_l = vec![0.0f32; block];
    let mut out_r = vec![0.0f32; block];
    let blocks = expected / block + 3;
    let mut impulse_at = None;
    for index in 0..blocks {
        in_l.fill(0.0);
        in_r.fill(0.0);
        if index == 0 {
            in_l[0] = 1.0;
            in_r[0] = 1.0;
        }
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        for frame in 0..block {
            if out_l[frame] == 1.0 && out_r[frame] == 1.0 {
                impulse_at = Some(index * block + frame);
            }
        }
    }
    assert_eq!(
        impulse_at,
        Some(expected),
        "the dry impulse must surface exactly pdc_frames later"
    );

    assert!(
        wait_until(Duration::from_secs(2), || mock.frames() > 0),
        "the core sent no audio to the mock"
    );
}

/// Save/restore round-trips, unknown fields are ignored, and an unknown
/// room/head falls back to the first listed entry with a note.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_STATE=1` omits `room` from the serializer,
/// so the round-trip assertion goes red.
#[test]
fn state_round_trips_and_unknown_ids_fall_back_with_a_note() {
    let mock = MockRelay::start(MockConfig::default());
    let core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.sources().rooms.len() == 2),
        "the worker never fetched list_sources"
    );

    core.set_param(ParamId::Room, 1);
    assert!(
        wait_until(Duration::from_secs(2), || core.selected_room().as_deref()
            == Some("studio")),
        "the room selection never reached the mock: {:?}",
        core.selected_room()
    );

    let json = core.state_json();
    let parsed: Value = serde_json::from_str(&json).expect("state JSON");
    assert_eq!(parsed["schema"], "abras-relay-state/1");
    assert_eq!(parsed["room"], "studio");

    let restored = core.restore(&json).expect("restore own state");
    assert_eq!(restored.room.as_deref(), Some("studio"));
    assert_eq!(restored.head.as_deref(), Some("synth"));
    assert!(restored.notes.is_empty(), "{:?}", restored.notes);

    // Unknown fields are ignored by construction.
    let mut forward = parsed.clone();
    forward["future_field"] = serde_json::json!({"nested": [1, 2, 3]});
    let restored = core
        .restore(&forward.to_string())
        .expect("unknown fields are ignored");
    assert_eq!(restored.room.as_deref(), Some("studio"));

    // An unknown id falls back to the first listed entry and says so.
    let unknown = r#"{"schema":"abras-relay-state/1","room":"no-such-room","head":"nope"}"#;
    let restored = core.restore(unknown).expect("fallback restore");
    assert_eq!(restored.room.as_deref(), Some("anechoic"));
    assert_eq!(restored.head.as_deref(), Some("synth"));
    assert_eq!(restored.notes.len(), 2, "{:?}", restored.notes);
    assert!(restored.notes[0].contains("no-such-room"));
    assert_eq!(core.param_value(ParamId::Room), 0);
}

/// A dropped PCM session is re-opened on the backoff schedule and the core
/// returns to `Live` without a retry storm.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_RECONNECT=1` never re-opens a lost
/// session, so the `Live` wait times out and this test goes red.
#[test]
fn a_dropped_session_reconnects_without_a_retry_storm() {
    let config = MockConfig {
        drop_pcm_after_frames: Some(8),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = live_core(&mock);

    let in_l = vec![0.25f32; 256];
    let in_r = vec![-0.25f32; 256];
    let mut out_l = vec![0.0f32; 256];
    let mut out_r = vec![0.0f32; 256];
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while std::time::Instant::now() < deadline && mock.sessions() < 2 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(2));
    }

    assert!(
        wait_until(Duration::from_secs(2), || mock.sessions() >= 2
            && core.status() == Status::Live),
        "no reconnect: sessions={} status={:?}",
        mock.sessions(),
        core.status()
    );
    assert!(
        core.pcm_attempts() <= 20,
        "reconnect storm: {} pcm_open attempts",
        core.pcm_attempts()
    );
}

/// A second instance gets `session_busy`, stays dry, and retries only on the
/// busy backoff.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_BUSY=1` retries with no delay, so the
/// attempt bound goes red.
#[test]
fn a_busy_daemon_stays_dry_without_a_retry_storm() {
    let config = MockConfig {
        session_busy: true,
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Busy, "{report:?}");
    assert_eq!(core.latency_frames(), 0);

    let in_l = vec![0.5f32; 128];
    let in_r = vec![-0.5f32; 128];
    let mut out_l = vec![0.0f32; 128];
    let mut out_r = vec![0.0f32; 128];
    for _ in 0..100 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        assert_eq!(out_l, in_l, "a busy session must stay dry");
        assert_eq!(out_r, in_r, "a busy session must stay dry");
    }

    // Observe the retry rate for 300 ms; break early once it is clearly a
    // storm so the sabotage leg does not spawn thousands of mock threads.
    let deadline = std::time::Instant::now() + Duration::from_millis(300);
    let mut attempts = 0u64;
    while std::time::Instant::now() < deadline {
        attempts = core.pcm_attempts();
        if attempts > 8 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(core.status(), Status::Busy);
    assert!(
        attempts <= 8,
        "busy retry storm: {attempts} attempts in 300 ms"
    );
    assert!(
        mock.stats
            .busy_replies
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
    );
}

/// The `relay_stats` and `meter` events are parsed into the published
/// snapshots.
#[test]
fn stats_and_meter_events_are_published() {
    let mock = MockRelay::start(MockConfig::default());
    let core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.stats().pdc_frames > 0
            && core.meters().blocks > 0),
        "no event arrived: stats={:?} meters={:?}",
        core.stats(),
        core.meters()
    );
    let stats = core.stats();
    assert_eq!(stats.queued_frames, 1_234);
    assert_eq!(stats.target_frames, 2_304);
    assert_eq!(stats.underrun_frames, 2);
    assert_eq!(stats.overrun_frames, 1);
    assert_eq!(stats.pdc_frames, 3_025);
    assert_eq!(stats.generation, 3);
    let meters = core.meters();
    assert_eq!(meters.blocks, 12);
    assert_eq!(meters.ppm.input_db, [-3.0, -6.0]);
    assert_eq!(meters.pre_tp_lin, [0.5, 0.25]);
}

/// The selector `open_session` applied before `pcm_open` is not sent again by
/// the worker once the session is live: the daemon refuses a latency-changing
/// switch then, so a re-send would publish a spurious refusal.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_LAST_SENT=1` drops the acknowledged-state
/// handoff, so the worker starts empty and re-sends `set_room` while live.
#[test]
fn activation_does_not_re_send_the_selector_once_the_session_is_live() {
    let config = MockConfig {
        refuse_selectors_while_live: true,
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.sources().rooms.len() == 2),
        "the worker never fetched list_sources"
    );
    assert!(
        wait_until(Duration::from_secs(2), || {
            selector_targets(&mock, "set_room", "anechoic") >= 1
        }),
        "the activation never applied the selector"
    );
    // Several worker ticks: a re-send would hit the mock's session rule.
    std::thread::sleep(Duration::from_millis(150));
    let targets = mock.stats.command_targets("set_room");
    assert_eq!(
        targets,
        vec!["anechoic".to_string()],
        "the selector was re-sent while live: {targets:?}"
    );
    assert_eq!(core.status(), Status::Live);
    assert_eq!(
        core.status_text(),
        None,
        "a spurious selector refusal was published: {:?}",
        core.status_text()
    );
}

/// A selector refused while the session was live is retried once the session
/// closes, so the next `pcm_open` binds to the host's selection.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_LAST_SENT=1` records the refusal as applied
/// (the old lifecycle), so the retry after the session closes never happens.
#[test]
fn a_selector_refused_while_live_is_applied_when_the_session_closes() {
    let config = MockConfig {
        refuse_selectors_while_live: true,
        drop_pcm_after_frames: Some(8),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.sources().rooms.len() == 2),
        "the worker never fetched list_sources"
    );

    core.set_param(ParamId::Room, 1);
    assert!(
        wait_until(Duration::from_secs(2), || {
            selector_targets(&mock, "set_room", "studio") >= 1
        }),
        "the live session never saw the selector attempt: {:?}",
        mock.stats.command_targets("set_room")
    );

    // Force the mock's first PCM session to close: the refused selector must
    // be re-sent before the second session opens.
    let in_l = vec![0.25f32; 256];
    let in_r = vec![-0.25f32; 256];
    let mut out_l = vec![0.0f32; 256];
    let mut out_r = vec![0.0f32; 256];
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && mock.sessions() < 2 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        wait_until(Duration::from_secs(3), || mock.sessions() >= 2
            && core.status() == Status::Live),
        "no reconnect: sessions={} status={:?}",
        mock.sessions(),
        core.status()
    );
    assert!(
        wait_until(Duration::from_secs(2), || core.selected_room().as_deref()
            == Some("studio")),
        "the refused selector was never applied: {:?}",
        core.selected_room()
    );
    assert!(
        selector_targets(&mock, "set_room", "studio") >= 2,
        "the selector was not retried after the session closed: {:?}",
        mock.stats.command_targets("set_room")
    );
    core.close_session();
}

/// While a live selector attempt is unanswered (a control thread stalled behind
/// a chain bake), it is remembered as pending and not re-sent every tick.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_LAST_SENT=1` forgets the attempt when the
/// reply times out, so the worker re-sends it until the daemon answers.
#[test]
fn a_live_selector_attempt_is_not_repeated_while_its_reply_is_pending() {
    let config = MockConfig {
        silence_selectors_while_live: true,
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.sources().rooms.len() == 2),
        "the worker never fetched list_sources"
    );

    core.set_param(ParamId::Room, 1);
    assert!(
        wait_until(Duration::from_secs(2), || {
            selector_targets(&mock, "set_room", "studio") >= 1
        }),
        "the live session never saw the selector attempt"
    );
    // More than three 50 ms `io_timeout` windows: the old lifecycle re-sends
    // on every timeout.
    std::thread::sleep(Duration::from_millis(200));
    let attempts = selector_targets(&mock, "set_room", "studio");
    assert_eq!(
        attempts, 1,
        "the selector was re-sent {attempts} times while the session was live"
    );
    core.close_session();
}

/// A `pcm_open` reply whose `pdc_frames` disagrees with
/// `pre_roll_frames + latency_samples` is refused: the reported latency is the
/// only number the host compensates, so a bad sum would misalign the dry path.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_PDC=1` keeps the unchecked read and opens
/// the session with the inconsistent value.
#[test]
fn an_inconsistent_pcm_open_reply_is_refused() {
    let config = MockConfig {
        pdc_override: Some(999),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_ne!(report.status, Status::Live, "{report:?}");
    assert_eq!(report.latency_frames, 0);
    assert!(
        wait_until(Duration::from_secs(1), || {
            mock.stats.pcm_opens.load(Ordering::Relaxed) >= 1
        }),
        "the handshake never reached the mock"
    );
    assert_ne!(core.status(), Status::Live, "{report:?}");
    assert_eq!(core.latency_frames(), 0);
    core.close_session();
}

/// A daemon that reports another relay protocol in `relay_hello` is refused
/// before the PCM plane is touched.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_PROTOCOL=1` skips the version check, so the
/// mismatched daemon is driven and the session goes live.
#[test]
fn a_daemon_speaking_another_relay_protocol_is_refused() {
    let config = MockConfig {
        hello_protocol: Some(3),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Error, "{report:?}");
    assert_eq!(report.latency_frames, 0);
    assert_eq!(
        mock.stats.pcm_opens.load(Ordering::Relaxed),
        0,
        "a daemon speaking another protocol must not be driven"
    );
    core.close_session();
}

/// Dropping a core with an open relay session stops and joins the worker and
/// closes the daemon session: explicit teardown stays idempotent, and a core
/// dropped without one does not leak the relay thread.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_NO_DROP=1` restores the pre-fix behavior —
/// `ShellCore` has no `Drop`, so the `JoinHandle` is detached and the worker,
/// with its relay session and shared state, outlives the core.
#[test]
fn dropping_a_live_core_closes_the_session_and_joins_the_worker() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = ShellCore::new(mock.shell_config());

    // Explicit teardown is idempotent: the second call must not hang or panic.
    assert_eq!(core.open_session(48_000, 512).status, Status::Live);
    core.close_session();
    core.close_session();
    assert_eq!(core.status(), Status::Disconnected);
    assert!(
        wait_until(Duration::from_secs(2), || !mock
            .stats
            .session_live
            .load(Ordering::SeqCst)),
        "the daemon session stayed open after an explicit close"
    );

    // A live session dropped without an explicit teardown must be torn down.
    assert_eq!(core.open_session(48_000, 512).status, Status::Live);
    assert!(
        wait_until(Duration::from_secs(2), || mock
            .stats
            .session_live
            .load(Ordering::SeqCst)),
        "the mock never saw the relay session open"
    );
    let liveness = core.worker_liveness();
    drop(core);
    assert!(
        !liveness.alive(),
        "the worker thread outlived the core: it was detached, not joined"
    );
    assert!(
        wait_until(Duration::from_secs(2), || !mock
            .stats
            .session_live
            .load(Ordering::SeqCst)),
        "the daemon session stayed open after the core was dropped"
    );
}

/// The core does not open a session against a missing daemon and still passes
/// audio through.
#[test]
fn a_missing_daemon_is_reported_and_audio_passes_through() {
    let dir = common::TempDir::new("missing");
    let config = abras_relay_plugin::ShellConfig::fast(dir.path().join("absent.sock"));
    let mut core = ShellCore::new(config);
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Disconnected, "{report:?}");
    let input = [0.125f32; 16];
    let mut out_l = [0.0f32; 16];
    let mut out_r = [0.0f32; 16];
    core.process(&input, &input, &mut out_l, &mut out_r);
    assert_eq!(out_l, input);
    assert_eq!(out_r, input);
    assert_eq!(core.status(), Status::Disconnected);
}

/// §2.7: the PDC is frozen for the activation. A reconnect whose `pcm_open`
/// reports a *larger* PDC cannot be honoured, so the shell stays dry and names
/// `latency_change_requires_reactivate` instead of under-delaying the dry path.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_RECONNECT_PDC=1` accepts the larger PDC
/// and goes Live with a latency the delay line does not apply.
#[test]
fn a_reconnect_reporting_a_larger_pdc_requires_reactivation() {
    let config = MockConfig {
        drop_pcm_after_frames: Some(8),
        second_session_latency: Some(10_000),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = live_core(&mock);
    let fixed = core.latency_frames();
    assert_eq!(fixed, mock.config.pdc_frames());

    let in_l = vec![0.25f32; 256];
    let in_r = vec![-0.25f32; 256];
    let mut out_l = vec![0.0f32; 256];
    let mut out_r = vec![0.0f32; 256];
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && core.status() != Status::Error {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(core.status(), Status::Error, "{:?}", core.status_text());
    let text = core.status_text().unwrap_or_default();
    assert!(
        text.contains("latency_change_requires_reactivate"),
        "the refusal must name the reactivation: {text}"
    );
    assert_eq!(core.latency_frames(), fixed);

    // A terminal refusal is not a reconnect loop and lets no audio through.
    let attempts = core.pcm_attempts();
    let sent = core.sent_frames();
    let settle = Instant::now() + Duration::from_millis(300);
    while Instant::now() < settle {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        core.pcm_attempts(),
        attempts,
        "the larger-PDC refusal was retried"
    );
    assert_eq!(
        core.sent_frames(),
        sent,
        "a refused session still sent audio"
    );
    assert_eq!(core.status(), Status::Error);
    core.close_session();
}

/// A `pcm_open` reply whose `pdc_frames` exceeds the activation's delay line
/// would be clamped, so the host would be told a latency the dry path does not
/// apply. The open is refused by name instead.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_PDC_CAP=1` keeps the pre-fix unchecked
/// read and opens the session with the clamped latency.
#[test]
fn a_pdc_above_the_delay_line_is_refused_at_the_open() {
    let config = MockConfig {
        latency_samples: 20_000,
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Error, "{report:?}");
    assert_eq!(report.latency_frames, 0);
    let text = report.message.clone().unwrap_or_default();
    assert!(text.contains("delay line"), "{text}");
    assert!(
        text.contains("22304") && text.contains("18784"),
        "the refusal must name both the reported and the capacity PDC: {text}"
    );

    // The worker's own attempt is terminal: no retry loop, no audio.
    assert!(
        wait_until(Duration::from_secs(1), || core.pcm_attempts() >= 1),
        "the worker never attempted the handshake"
    );
    let attempts = core.pcm_attempts();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(
        core.pcm_attempts(),
        attempts,
        "the over-capacity refusal was retried"
    );
    assert_eq!(core.status(), Status::Error);
    assert_eq!(core.latency_frames(), 0);
    core.close_session();
}

/// A `pcm_open` refused with `protocol_error` is terminal: the host's latency
/// is frozen for the activation, so retrying cannot change the daemon's
/// answer. The shell stays in Error and stops opening PCM sessions.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_ERROR_MAP=1` restores the pre-fix mapping —
/// the refusal becomes a retried Disconnected, so the attempt bound goes red.
#[test]
fn a_pcm_open_protocol_error_is_terminal() {
    let config = MockConfig {
        pdc_override: Some(999),
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_eq!(report.status, Status::Error, "{report:?}");
    assert_eq!(report.latency_frames, 0);
    let text = report.message.clone().unwrap_or_default();
    assert!(text.contains("inconsistent"), "{text}");

    assert!(
        wait_until(Duration::from_secs(1), || core.pcm_attempts() >= 1),
        "the worker never attempted the handshake"
    );
    let attempts = core.pcm_attempts();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(
        core.pcm_attempts(),
        attempts,
        "the protocol refusal was retried"
    );
    assert_eq!(core.status(), Status::Error, "{:?}", core.status_text());
    assert_eq!(core.latency_frames(), 0);
    core.close_session();
}

/// A meter bank the event does not carry reads the PPM floor (−60 dBFS), never
/// full scale: a daemon that omits `ppm` must not look like a 0 dBFS signal.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT=1` initializes the banks to
/// 0 dBFS (the pre-fix default), so both assertions go red.
#[test]
fn an_unreported_meter_bank_sits_at_the_ppm_floor() {
    use abras_relay_protocol::ppm::PPM_FLOOR_DB;

    let dir = common::TempDir::new("meter-floor");
    let fresh = ShellCore::new(abras_relay_plugin::ShellConfig::fast(
        dir.path().join("absent.sock"),
    ));
    assert_eq!(fresh.meters().ppm.input_db, [PPM_FLOOR_DB; 2]);
    assert_eq!(fresh.meters().ppm.output_db, [PPM_FLOOR_DB; 2]);
    assert_eq!(fresh.meters().ppm.reduction_db, [0.0; 2]);

    // An event that carries everything but `ppm` still publishes its blocks
    // and leaves the banks at the floor.
    let mock = MockRelay::start(MockConfig {
        meter_without_ppm: true,
        ..MockConfig::default()
    });
    let core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.meters().blocks == 12),
        "the meter event never arrived: {:?}",
        core.meters()
    );
    assert_eq!(core.meters().pre_tp_lin, [0.5, 0.25]);
    assert_eq!(core.meters().ppm.input_db, [PPM_FLOOR_DB; 2]);
    assert_eq!(core.meters().ppm.output_db, [PPM_FLOOR_DB; 2]);
}

/// §2.7: a Live session with no `relay_stats` for 1 s is dead even while the
/// PCM socket still accepts audio. The shell must tear the session down; the
/// host then re-connects instead of trusting a silent stats stream.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_STALE=1` keeps the pre-fix behavior (no
/// staleness clock), so the mock never sees a second PCM session.
#[test]
fn a_stats_stream_silent_for_one_second_drops_the_session() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = live_core(&mock);
    assert_eq!(mock.sessions(), 1);
    // Several 10 Hz pushes confirm the stream is live before it is silenced.
    std::thread::sleep(Duration::from_millis(250));
    mock.silence_stats();

    let in_l = vec![0.1f32; 128];
    let in_r = vec![-0.1f32; 128];
    let mut out_l = vec![0.0f32; 128];
    let mut out_r = vec![0.0f32; 128];
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && mock.sessions() < 2 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        mock.sessions() >= 2,
        "the silent session was never torn down: sessions={} status={:?} {:?}",
        mock.sessions(),
        core.status(),
        core.status_text()
    );
    core.close_session();
}

/// §2.2: after a reconnect the shell discards stats/meter events from an older
/// session. The open reply's id is the only authority; a straggler must not
/// overwrite the live session's stats.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_SESSION_FILTER=1` accepts the straggler, so
/// `queued_frames` follows the old session and the test goes red.
#[test]
fn events_from_an_older_session_are_discarded() {
    let mock = MockRelay::start(MockConfig::default());
    let core = live_core(&mock);
    assert!(
        wait_until(Duration::from_secs(2), || core.stats().queued_frames
            == 1_234),
        "the live session's stats never arrived: {:?}",
        core.stats()
    );

    // A straggler from session 5 while session 7 is open.
    mock.set_event_session_id(5);
    mock.set_stats_queued(999);
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(
        core.stats().queued_frames,
        1_234,
        "an event from an older session overwrote the live stats"
    );

    // The live session's events still apply: the filter keys on the id, it
    // does not stop the stream.
    mock.set_event_session_id(7);
    assert!(
        wait_until(Duration::from_secs(2), || core.stats().queued_frames == 999),
        "the live session's event was discarded: {:?}",
        core.stats()
    );
}

/// A daemon that reads `relay_stats` but never acknowledges it leaves the
/// shell without its liveness clock. The shell must not open the PCM plane or
/// reach Live; it retries the handshake instead.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_SUBSCRIBE=1` ignores the failed
/// subscription and opens PCM anyway (the pre-fix behaviour), so `pcm_opens`
/// goes to 1 and the test goes red.
#[test]
fn an_unacknowledged_stats_subscription_keeps_the_shell_dry() {
    let config = MockConfig {
        silence_stats_reply: true,
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    let mut core = ShellCore::new(mock.shell_config());
    let report = core.open_session(48_000, 512);
    assert_ne!(report.status, Status::Live, "{report:?}");
    assert_eq!(
        mock.stats.pcm_opens.load(Ordering::Relaxed),
        0,
        "the PCM plane was opened without a stats subscription"
    );

    // A retry window: every attempt must stop at the subscription again.
    let in_l = vec![0.0f32; 64];
    let in_r = vec![0.0f32; 64];
    let mut out_l = vec![0.0f32; 64];
    let mut out_r = vec![0.0f32; 64];
    let deadline = Instant::now() + Duration::from_millis(800);
    while Instant::now() < deadline {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        mock.stats.pcm_opens.load(Ordering::Relaxed),
        0,
        "a retry opened the PCM plane without a stats subscription"
    );
    assert!(
        mock.stats.hellos.load(Ordering::Relaxed) >= 2,
        "the shell stopped retrying the handshake"
    );
    assert_ne!(core.status(), Status::Live);
    core.close_session();
}

/// A host seek sends one kind=1 frame naming the new timeline base, drops the
/// queued tail, and continues the audio from that position (contract §2.5).
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_FLUSH=1` ignores the seek (the pre-fix
/// worker had no flush call site), so no kind=1 frame arrives and the test goes
/// red.
#[test]
fn a_host_seek_sends_a_flush_and_rebases_the_timeline() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = live_core(&mock);
    let in_l = vec![0.2f32; 128];
    let in_r = vec![-0.2f32; 128];
    let mut out_l = vec![0.0f32; 128];
    let mut out_r = vec![0.0f32; 128];
    for _ in 0..3 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
    }
    assert!(
        wait_until(Duration::from_secs(2), || mock
            .frame_headers()
            .iter()
            .any(|frame| frame.kind == FrameKind::Audio)),
        "no audio frames reached the mock"
    );

    let base = 1_000_000u64;
    core.flush(base);
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut headers = Vec::new();
    let mut flush_at = None;
    while Instant::now() < deadline {
        headers = mock.frame_headers();
        flush_at = headers
            .iter()
            .position(|frame| frame.kind == FrameKind::Flush);
        if flush_at.is_some_and(|at| {
            headers[at + 1..]
                .iter()
                .any(|frame| frame.kind == FrameKind::Audio)
        }) {
            break;
        }
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
        std::thread::sleep(Duration::from_millis(2));
    }
    let flush_at = flush_at.unwrap_or_else(|| panic!("no kind=1 flush frame arrived: {headers:?}"));
    let flush = headers[flush_at];
    assert_eq!(flush.position, base);
    assert_eq!(flush.frames, 0);
    assert_eq!(flush.payload_bytes, 0);

    // Every audio frame after the flush continues from the new base, in order.
    let after: Vec<_> = headers[flush_at + 1..]
        .iter()
        .filter(|frame| frame.kind == FrameKind::Audio)
        .collect();
    assert!(
        !after.is_empty(),
        "no audio after the flush frame: {headers:?}"
    );
    assert_eq!(
        after[0].position, base,
        "the first post-seek audio frame must start at the new base"
    );
    for pair in after.windows(2) {
        assert_eq!(
            pair[1].position,
            pair[0].position + u64::from(pair[0].frames),
            "the post-seek timeline is not contiguous"
        );
    }
}

/// Every audio frame carries the timeline position of its first sample, and an
/// idle keepalive names the next timeline frame (frame.rs).
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_FRAME_POSITION=1` never advances the
/// position, so every frame reports 0 and both assertions go red.
#[test]
fn audio_and_keepalive_positions_follow_the_timeline() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = live_core(&mock);
    let block = 256usize;
    let in_l = vec![0.1f32; block];
    let in_r = vec![-0.1f32; block];
    let mut out_l = vec![0.0f32; block];
    let mut out_r = vec![0.0f32; block];
    for _ in 0..5 {
        core.process(&in_l, &in_r, &mut out_l, &mut out_r);
    }
    assert!(
        wait_until(Duration::from_secs(2), || {
            mock.frame_headers()
                .iter()
                .filter(|frame| frame.kind == FrameKind::Audio)
                .map(|frame| u64::from(frame.frames))
                .sum::<u64>()
                >= (5 * block) as u64
        }),
        "the audio frames never arrived: {:?}",
        mock.frame_headers()
    );
    let audio: Vec<_> = mock
        .frame_headers()
        .into_iter()
        .filter(|frame| frame.kind == FrameKind::Audio)
        .collect();
    // The worker coalesces queued blocks up to its scratch size, so the wire
    // frames need not match host blocks — the timeline must stay contiguous.
    assert_eq!(audio[0].position, 0, "the timeline must start at zero");
    let mut expected = 0u64;
    for frame in &audio {
        assert_eq!(
            frame.position, expected,
            "the audio timeline is not contiguous"
        );
        expected += u64::from(frame.frames);
        assert_eq!(frame.payload_bytes, frame.frames as usize * 2 * 4);
        assert_eq!(frame.sample_rate, 48_000);
    }
    assert_eq!(expected, (5 * block) as u64, "the timeline lost frames");

    // Idle past the fast config's 100 ms keepalive: it names the next frame.
    assert!(
        wait_until(Duration::from_secs(2), || mock
            .frame_headers()
            .iter()
            .any(|frame| frame.kind == FrameKind::Keepalive)),
        "no keepalive arrived while idle"
    );
    let keepalive = mock
        .frame_headers()
        .into_iter()
        .rev()
        .find(|frame| frame.kind == FrameKind::Keepalive)
        .expect("a keepalive was just observed");
    assert_eq!(keepalive.position, 5 * block as u64);
    assert_eq!(keepalive.frames, 0);
    assert_eq!(keepalive.payload_bytes, 0);
}

/// A host block larger than one ABR1 frame is split into protocol-sized frames
/// with a contiguous timeline; no frame exceeds `MAX_FRAME_FRAMES`.
///
/// Sabotage: `ABRAS_SABOTAGE_PLUGIN_FRAME_SPLIT=1` sends the whole block as one
/// frame, which the 28-byte encoder refuses, so no audio frame arrives and the
/// test goes red.
#[test]
fn a_block_larger_than_one_frame_is_split_on_the_wire() {
    let mock = MockRelay::start(MockConfig::default());
    let mut core = ShellCore::new(mock.shell_config());
    let block = 10_000usize;
    let report = core.open_session(48_000, block as u32);
    assert_eq!(report.status, Status::Live, "{report:?}");

    let in_l = vec![0.05f32; block];
    let in_r = vec![-0.05f32; block];
    let mut out_l = vec![0.0f32; block];
    let mut out_r = vec![0.0f32; block];
    core.process(&in_l, &in_r, &mut out_l, &mut out_r);
    assert!(
        wait_until(Duration::from_secs(2), || mock
            .frame_headers()
            .iter()
            .any(|frame| frame.kind == FrameKind::Audio)),
        "no audio frame arrived: {:?} {:?}",
        core.status(),
        core.status_text()
    );
    let audio: Vec<_> = mock
        .frame_headers()
        .into_iter()
        .filter(|frame| frame.kind == FrameKind::Audio)
        .collect();
    let total: usize = audio.iter().map(|frame| frame.frames as usize).sum();
    assert_eq!(total, block, "the split lost or duplicated frames");
    assert!(
        audio.len() >= 2,
        "a {block}-frame block cannot fit one ABR1 frame"
    );
    assert!(
        audio.iter().all(|frame| frame.frames as usize <= 8192),
        "a frame exceeded MAX_FRAME_FRAMES: {audio:?}"
    );
    let mut expected = 0u64;
    for frame in &audio {
        assert_eq!(
            frame.position, expected,
            "the split timeline is not contiguous"
        );
        expected += u64::from(frame.frames);
    }
}
