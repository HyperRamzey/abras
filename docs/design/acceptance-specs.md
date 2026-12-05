# Acceptance specs — HyprEQ / Easy Mode / full Windows support

Tracked, self-contained acceptance criteria for the three operator implementation
specs. The `docs` verifier group requires each `## Implementation spec — ...`
heading below to carry a non-empty `## Acceptance (testable)` block; a missing
heading or an empty block is a hard failure. Every row names the test that
decides it, and tests are cited by symbol because line numbers drift. A missing
fixture or device is a typed failure, never a skip.

The specification summaries are condensed from the operator-supplied spec text
recorded 2026-11-28 (a working record kept outside the repository) and from the
audited Windows relay design (`docs/design/windows-relay-design-2026-12-02.md`).
The criteria are the authority; the summaries exist so this file reads without
the working record.

## Implementation spec — binaural transducer coupling, DTF bridge, HyprEQ port

The pipeline must respect three transducer coupling classes:

- **Open-back — the reference case.** Free-air equivalent coupling (FEC): the
  impedance outside the ear canal equals free air. Enforce DTF normalization
  (`DTF(θ,φ,f) = HRTF(θ,φ,f) / HRTF_DF(f)`) plus the headphone's own FR profile
  so the real pinna is not applied twice.
- **IEM — canal-entrance coupling, two traps.** The sealed canal is a half-wave
  resonator with a +8…+12 dB peak at 7.2–9.2 kHz that can fill the N1 elevation
  notch; mitigate with deep insertion/memory foam plus one narrow parametric
  notch (−5…−7 dB, Q = 6). Factory IEMs also carry a +10 dB 2.8–3.5 kHz
  "foreign pinna" hump; DTF-normalize the SOFA and/or replace the 711/Harman IE
  diffuse target with the subject's own diffuse field.
- **Closed-back.** Cup resonances (e.g. +6.60 dB @ 160 Hz, −2.60 dB @ 455 Hz,
  +2.45 dB @ 1.05 kHz on the measured unit) must be EQ'd out; the concha
  interference node moves with the listener's own concha size (21.0 mm →
  ~4.7–4.8 kHz, not the 5424 Hz artifact notch of the measuring coupler).

The KB5000 bridge normalizes a SOFA to the KB5000_7 diffuse field:
cos(elevation)-weighted DF, ±3.5 dB clamp on the correction ratio, division by
the diffuse field, and identity on the downstream chain (the bridged HRIR times
the KB5000 DF equals the raw HRIR, so no double-pinna lobe survives). The HyprEQ
port adds Fritsch–Carlson PCHIP profile interpolation, ensemble statistics,
regularized `|S|²` inversion, a global QP fit with noise weights, box bounds,
missing-bin anchors and an adaptive knee, and a minimum-phase FIR; the
Regime-2 bake runs before realtime and adds no per-sample stage.

Done criteria: the bridge is an identity on the downstream chain within a stated
bound with the pinna-doubling lobe provably absent (3–5 kHz energy measured
against both alternatives); FEC prior curves match the stated constants
(ClosedBack +1.50 dB @ 7 kHz, OpenBack unity, IEM711 notch placement exposed);
each bridge sabotage (cos(el) weighting, clamp, DF division) turns its contract
red; both CLI modes are covered by contract tests with fixtures and a missing
fixture fails; the realtime path is unchanged (existing kernel/alloc gates).

## Acceptance (testable) — HyprEQ / FEC / DTF bridge

Every row names an existing test and the bound is the assertion inside it; a
missing fixture is a typed failure, never a skip.

| criterion | numeric bound | gate (named test) |
|---|---|---|
| Profile interpolation is Fritsch–Carlson PCHIP | max abs(interp − PCHIP) < 1e-12 at 130/300/700/1500/2100 Hz; differs from piecewise-linear by > 1e-3 at 150 Hz | `hptf_profile_interpolation_is_fritsch_carlson_pchip` (`abras-core/src/hptf.rs`); sabotage `ABRAS_SABOTAGE_PCHIP_LINEAR` |
| Ensemble statistics match the HyprEQ fixture | RMS, median, MAD and upper-variance bins within 1e-12 over 6 curves × 7 bins; default alpha = 1.0 | `ensemble_rms_curve_matches_the_hypr_eq_fixture`, `ensemble_upper_variance_matches_the_hypr_eq_fixture` |
| Closed-back FEC prior | +1.50 dB @ 7 kHz (abs err < 1e-12); exactly 0 dB at 100/2k/16k/24k Hz; monotone rise between | `fec_closed_back_matches_moller_1995_peak` |
| Open-back FEC prior | exactly 0 dB at 20/440/7k/20k Hz; a negative frequency is a typed error | `fec_open_back_is_the_unity_reference` |
| IEM711 notch | −6.00 dB at 8.2 kHz (abs err < 1e-9); abs(response) < 0.05 dB at 2k/16k Hz; spec band 7.2–9.2 kHz, Q = 6, one narrow notch | `fec_iem711_notch_placement_depth_and_validation` |
| FEC uncertainty sigma | ClosedBack 1.5 dB @ 7 kHz (<1e-12), OpenBack 0, IEM711 2.5 dB @ 7 kHz (<1e-12); 0 away from the band | `fec_uncertainty_sigma_peaks_follow_the_coupling_model` |
| sigma_total is root-sum-square | [3,1] + [4,0] + [0,2] → [5.0, sqrt(5)]; mismatched lengths refused | `total_sigma_is_the_root_sum_of_squares` |
| abs(S)^2 regularized inversion | HyprEQ fixture (−4.87, 4.26, 9.7) → 0.177 dB ± 0.005; D = S·G identity < 1e-12; beta=0 → 6.0, beta=inf → 0.0 exactly | `regularize_correction_matches_the_hypr_eq_fixture_and_identity` |
| Global QP fit, unconstrained | matches the closed form < 1e-9 and takes exactly 1 iteration when no box bound is active | `global_fit_unconstrained_matches_the_closed_form_solution` |
| QP noise weights | each bin within 1e-9 of w·r/(w+lambda0); the low-sigma bin exceeds the high-sigma bin by > 5 dB | `global_fit_weights_follow_the_noise_model` |
| QP box bounds / missing bins | clipped bins within 1e-6 of the bound; a NaN (unmeasured) bin stays at its anchor < 1e-9; every bin inside the box | `global_fit_respects_box_bounds_and_leaves_missing_bins_at_the_anchor` |
| Adaptive knee | floor exactly 3.0 dB (<1e-12); a 10 dB comb leaves the floor (>10 dB); knee equals max(3, tail_factor × quantile) < 1e-12 | `adaptive_knee_has_a_3db_floor_and_follows_the_residual_tail` |
| Minimum-phase FIR | late-half energy < 1e-6 of total; peak tap < 16; magnitude error < 1e-6 dB at 375 Hz (0 dB) and 18.75 kHz (−20 dB); non-power-of-two FFT and non-finite scalars are typed errors | `minimum_phase_fir_is_causal_with_the_requested_magnitude`, `minimum_phase_fir_rejects_malformed_requests`, `minimum_phase_fir_rejects_non_finite_synthesis_scalars` |
| KB5000 bridge clamp | ±3.5 dB (`KB5000_BRIDGE_CLAMP_DB`); a +10 dB request lands at 10^(3.5/20) (<1e-9) | `kb5000_bridge_clamps_the_ratio_to_three_point_five_db` (`abras-core/src/sofa.rs`); sabotage `ABRAS_SABOTAGE_DTF_NO_CLAMP` |
| KB5000 DTF division | H/DF = 1 per bin; a target 2.5 dB above DF gives 10^(−2.5/20) (<1e-9); skipping the division doubles the impulse | `kb5000_bridge_divides_out_the_diffuse_field`; sabotage `ABRAS_SABOTAGE_DTF_SKIP_DF_DIVISION` |
| Downstream identity (no double pinna) | bridged × 10^(DF_KB/20) = raw HRIR < 1e-9; the 3–5 kHz pinna-doubling lobe is absent by this identity | `kb5000_bridge_is_the_identity_on_the_downstream_chain` |
| cos(el) diffuse-field weighting | two-direction fixture → DF = 3.0 (+9.5424 dB) < 1e-9; uniform weights would give +11.139 dB (>1 dB apart) | `diffuse_field_weights_directions_by_cos_elevation`; sabotage `ABRAS_SABOTAGE_DTF_NO_COS_WEIGHT` |
| Bridge target validation | empty, repeated, descending and zero-frequency targets refused; one knot is a constant target | `kb5000_bridge_validates_its_target_curve` |
| Bridge report | clamped-entry count and max requested/applied dB; applied ≤ 3.5 dB | `kb5000_bridge_report_counts_the_clamped_entries`, `kb5000_bridge_report_is_quiet_inside_the_clamp` |
| CLI downstream mode | flat target on a +10 dB head: clamp_db 3.5, max requested 10.0, max applied 3.5; an unclamped bridge under sabotage exits 2 and names the ±3.5 dB clamp; missing SOFA / unknown target / missing baseline are typed refusals | `downstream_eq_target_that_clamps_vs_one_that_does_not`, `downstream_eq_refuses_an_unclamped_bridge_under_sabotage`, `downstream_eq_refuses_a_missing_sofa_unknown_target_and_missing_baseline` (`abras-cli/tests/downstream_eq_cli.rs`) |
| Realtime cost | no new per-sample stage: the bake runs before realtime; existing kernel and alloc gates unchanged | `regime2_bake_costs_one_convolution_per_hrir_and_keeps_the_realtime_interface` (`abras-core/src/sofa.rs`; sabotage `ABRAS_SABOTAGE_REGIME2_REDUNDANT_FFT`), relay alloc gates |

## Implementation spec — Easy Mode Master

A guided wizard for users who do not want to understand the DSP knobs: answer a
few questions, click a few buttons, get a ready profile. Requirements:

- **Questionnaire → auto-selection.** Questions cover at least headphone class
  (open-back / closed-back / IEM), content (games / music / movies), existing
  scan vs no scan, room size, and platform; answers map to the FEC prior + DTF
  mode, the room preset / renderer chain (GFDN / FDTD / hybrid), and the HRTF
  source.
- **Best-measurement selection.** Without a scan, run the room-parameter
  estimator and pick the best-matching measurement/preset (default HUTUBS pp52).
  With a scan, the photos path drives the existing scan pipeline end to end.
- **One-click build.** Dispatch the existing pipeline (scan if requested →
  HRTF/bake → room synthesis → install to the daemon/PipeWire), show progress,
  end "ready"; no manual DSP steps on the default path.
- **Transparency.** Every auto-chosen value shows a one-line "why" and stays
  overridable; choices are logged.
- **Reuse, don't fork.** All steps call the existing modules; the chooser
  heuristics get unit tests and a sabotage leg each.

Done criteria: a fresh profile with zero prior knowledge, a handful of questions
and clicks, produces a working profile (render + verify pass); a missing
scan/fixture fails loudly instead of silently defaulting.

## Acceptance (testable) — Easy Mode Master

N = 5 required answers, one named mapping test each; one numeric match
threshold for the no-scan best-measurement path. Each row names an existing
test; a missing scan or fixture is a typed error, never a silent default.

| criterion | numeric bound / rule | gate (named test) |
|---|---|---|
| Q1 headphone class → FEC prior + DTF mode | 3 classes (open-back / closed-back / IEM711); every class carries its FEC and DTF into the bake step | `every_headphone_class_carries_its_fec_and_dtf_into_the_bake_step` (`abras-core/src/easy_mode.rs`) |
| Q2 content + Q4 room → renderer chain | full 3×3 matrix maps to GFDN / FDTD / hybrid | `content_and_room_select_the_renderer_chain_matrix` |
| Q3 scan present → personalized HRTF | an existing capture dir selects the scan/HRTF source and carries its path | `an_existing_scan_capture_dir_selects_the_personalized_hrtf` |
| Q3 scan absent → measured default | HUTUBS pp52 with a one-line why | `without_a_scan_the_default_hutubs_pp52_is_chosen_with_a_why` |
| Q5 platform → install step | platform answer and its entry point carried into the install step | `install_step_carries_the_platform_answer_and_its_entry_point` |
| Best-measurement match threshold | winner's RT60 within a factor 2.0 either direction (`MAX_RT60_RATIO = 2.0`); score = 0.60·RT60 + 0.25·size class + 0.15·content fit; exact ties to the smallest id | `exact_room_and_content_match_is_picked`, `distant_candidates_fail_the_match_threshold` (`abras-core/src/room/estimate.rs`); sabotage `ABRAS_SABOTAGE_MEASUREMENT_THRESHOLD` |
| Best-measurement selection end to end | exact small-room IR → pp52 default; content breaks a tie between otherwise identical candidates; theater-sized film IR → stage preset; an unanalysable IR is a typed `MeasurementUnavailable` | `an_exact_small_room_measurement_selects_the_pp52_default`, `content_breaks_a_tie_between_otherwise_identical_measurements`, `a_theater_sized_film_measurement_selects_the_stage_preset` |
| Loud failures | missing scan dir / missing HUTUBS fixture is a typed error naming the exact path; scan + measured IR is refused as ambiguous; a missing capture dir is refused before any step is built | `a_missing_scan_capture_dir_is_a_loud_error_with_the_path`, `missing_hrtf_fixture_is_a_loud_error_with_the_exact_path`, `a_scan_and_a_measured_ir_are_refused_as_ambiguous`, `a_missing_capture_dir_is_refused_before_any_step_is_built` |
| Sabotage legs | forcing a wrong pick, chain, threshold, distance term, content term, tie-break or room estimate turns its test red | env switches in `easy_mode.rs` / `room/estimate.rs`: `ABRAS_SABOTAGE_EASY_MODE_*`, `ABRAS_SABOTAGE_MEASUREMENT_*`, `ABRAS_SABOTAGE_ESTIMATE_RT60` |

Questionnaire type: `Questionnaire` (`abras-core/src/easy_mode.rs`). Required
answers: `headphone`, `content`, `scan`, `room`, `platform`. Optional
refinements: `listening`, `measured_ir`, `hutubs_dir`, `hptf_target`,
`live_playback`, `pipewire_bin`. The room estimator exists (`estimate_room`,
`abras-core/src/room/estimate.rs`), so the best-measurement path above is
implemented behavior, not a stub.

## Implementation spec — full Windows support

- **HeSuVi-compatible 14-channel WAV export.** Seven directional stereo pairs,
  LFE excluded (handled by routing). Exact HeSuVi channel order, 0-based:
  `0 FL→L, 1 FL→R, 2 SL→L, 3 SL→R, 4 BL→L, 5 BL→R, 6 FC→L, 7 FR→R, 8 FR→L,
  9 SR→R, 10 SR→L, 11 BR→R, 12 BR→L, 13 FC→R`. 48 kHz, 32-bit float only —
  PCM16 is not written and is not claimed. Abras's export convention (not
  HeSuVi's own): 24,000-sample (500 ms) response, 0 pre-roll, peak normalized
  to −2 dBFS, pure-Rust WAV I/O.
- **Equalizer APO config generation.** Abras writes the text `config.txt` APO
  consumes: `Device:`, `Channel:`, `Copy:` matrix, `Convolution: <wav>`,
  `Preamp:`, `Filter:` lines. The IR sample rate must match the device sample
  rate; linear-phase IRs impose latency ≈ half the file length. Writing our own
  APO COM DLL (C++, signing, admin install) is out of scope; generating the
  config + WAV for the existing APO is the pure-Rust path.
- **WASAPI backend.** A pure-Rust Windows daemon path: shared and exclusive
  modes, event-driven and polled, loopback capture, streams that follow the
  default device, device/volume notifications.
- **Relay plugins (VST3 / CLAP).** Shared relay core behind host-gated entry
  points; RT-safe process path, reported latency/PDC, PPM meter, byte-identical
  local transport, host-down dry pass-through. The audit found the relay to be
  a new build rather than a reuse (reported small-buffer, queue-aware transport
  with pre-roll, queue-depth/PDC reporting, rate negotiation, reconnect).

## Acceptance (testable) — full Windows support

Every row names the gate that decides it. Bounds are the assertions inside the
named test unless the row says "host-gated"; a missing fixture or device is a
hard failure, never a skip.

### HeSuVi 14-channel WAV export

| criterion | numeric bound | gate |
|---|---|---|
| Channel order is HeSuVi's | exact 14-slot table, 0..13 = `L0,R1,SL0,SR1,RL0,RR1,C0,R0,L1,SR0,SL1,RR0,RL1,C1`; sources `L,L,SL,SL,RL,RL,C,R,R,SR,SR,RR,RR,C` | `channel_order_is_the_hesuvi_convention` (`abras-core/src/hesuvi.rs`); any edit to `SLOTS` reds it even without the sabotage leg |
| Geometry | 14 ch, 48,000 Hz, 24,000 samples/ch (500 ms), block align 56, 32-bit float format tag 3, `fact` chunk carrying 24,000, file length `56 + 24,000·14·4` bytes | `exported_wav_is_tag3_float_with_fact_chunk`; constants `HESUVI_CHANNELS`, `HESUVI_SAMPLE_RATE_HZ`, `HESUVI_RESPONSE_SAMPLES` |
| Level and alignment | global peak −2.00 dBFS (abs(peak_dB − (−2)) < 1e-5); the impulse stays at sample 0 (no pre-roll, no tail) | `assembly_has_no_pre_roll_and_normalizes_to_minus_two_dbfs` |
| Full measured render | all 14 slots carry the measured pair/ear for their speaker | `measured_sofa_renders_the_full_14_channel_set` |
| Loud refusals | missing SOFA, zero/silent set, non-finite or out-of-f32-range normalization gain are typed errors | `missing_sofa_fails_loudly`, `silent_or_wrong_sized_assembly_is_an_error`, `degenerate_normalization_gain_is_refused`, `a_gain_that_leaves_the_f32_range_is_refused` |
| PCM16 | scoped out, not a silent omission: kode54's converter accepts only format tag 3 / 32-bit float; the exporter never writes PCM16 | contract in `abras-core/src/hesuvi.rs` (module doc) and `abras-cli/src/main.rs` (`--hesuvi-out` help); `exported_wav_is_tag3_float_with_fact_chunk` asserts tag 3 |
| Equalizer APO config | exact `Device` / `Convolution` / `Channel: all` lines; device rate must equal the 48,000 Hz IR rate; injection and bad values refused | `config_lines_are_exact`, `conn_stage_assigns_every_device_channel_after_convolution`, `device_rate_must_match_the_ir_rate`, `injection_and_bad_values_are_refused` (`abras-core/src/apo.rs`) |

### Relay plugins (VST3 / CLAP)

| criterion | numeric bound | gate |
|---|---|---|
| CLAP ABI | factory creates a working processor; the shared v2 plane conforms through the CLAP ABI | `factory_exposes_the_component_and_the_controller`, `the_exported_factory_creates_a_working_processor`, `the_shared_plane_conforms_through_the_clap_abi` |
| VST3 ABI | component and controller exist; four parameters publish display strings; state round-trips through the host stream; the controller mirrors component state | `the_exported_factory_creates_a_working_processor`, `controller_publishes_four_parameters_and_display_strings`, `component_state_round_trips_through_the_host_stream`, `controller_mirrors_the_component_state` (`abras-relay-vst3/tests/{plugin,abi}.rs`) |
| RT safety | 10,000 `process()` calls after activate record 0 allocations; a live session's process path records 0 | `ten_thousand_process_calls_allocate_nothing`, `a_live_session_process_path_allocates_nothing` (`abras-relay-vst3/tests/alloc_gate.rs`, `abras-relay-plugin/tests/alloc_gate.rs`) |
| Latency / PDC | reported latency equals the open reply and delays the dry path by exactly `pdc_frames` | `latency_report_matches_the_open_reply_and_delays_the_dry_path` |
| Meter | PPM Type II falls 24 dB in 2.8 s = 8.571428 dB/s | `ppm_type_ii_falls_24_db_in_2_8_seconds` |
| Transport | a 1 MiB payload crosses byte-identically | `the_local_transport_carries_a_megabyte_byte_identically` (`abras-relay-protocol/src/transport.rs`) |
| Sample-accurate events | a bypass at frame 128 of a 512-frame block applies to exactly the first 128 frames | `mid_block_parameter_changes_do_not_disturb_the_dry_path`, `sample_accurate_parameter_changes_reach_the_core_state` (`abras-relay-clap/tests/live_daemon.rs`) |
| Host down / load | plugin loads with the daemon stopped, passes dry audio and reports disconnected; starting the daemon reaches Live without reloading | `setup_and_process_are_a_dry_monitor_path_without_a_daemon`, `a_missing_daemon_is_reported_and_audio_passes_through` |
| Host tools (host-gated) | `clap-validator validate` → 0 errors at every level; `pluginval --strictness-level 5` → pass | recorded on the Windows host, not an in-repo test |

### WASAPI daemon (Windows host, `ABRAS_REQUIRE_WASAPI=1`)

| criterion | numeric bound | gate |
|---|---|---|
| Loopback hash / null | the equal-rate path is bit-exact through the queue; `--bypass` output is bit-identical to the input | `equal_rate_stream_is_bit_exact_through_the_queue` (`abras-wasapi/src/backend.rs`), `bypass_is_bit_exact` (`abras-wasapi/src/processor.rs`) |
| Loopback tone | 1 kHz captured at ±0.5 dB and ±1 Hz; render callback period within ±1 frame of the requested period | §4.4 runtime gate, host-gated; log recorded with the release evidence |
| Soak | 30 min loopback → render: 0 underruns/overruns after a 10 s warm-up; queue depth within [1, 4] periods; abs(drift_ppm) < 500 | §4.4, host-gated |
| Device switch | default output changed mid-run: `device_generation` increments, audio resumes within 500 ms, no daemon exit, control clients stay connected | §4.4, host-gated |
| Missing device | named refusal; `ABRAS_REQUIRE_WASAPI=1` turns an absent device into a hard failure | `platform_device_refusal_is_named_and_require_wasapi_turns_it_hard` |
