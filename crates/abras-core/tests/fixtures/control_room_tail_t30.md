# `control_room_tail_t30.csv` provenance

Per-band emitted EDC T30 of the ITU-R BS.1116 Control Room late field on the
committed preset calibration (the absorption tables in
`crates/abras-core/src/room.rs`, `RoomPreset::ControlRoom`).

- Measurement identity: `room::tests::rt60_calibration_probe` (the reusable
  `measure_late_tail_edc` helper) — Preview quality, fs 48 kHz, N_FFT 32 768,
  pre-delay 1 ms, 16 384-sample late tail, seed `0x6736_4D45_0000_0001`,
  source at listener + (0.6, 0.4, 0.2) m clamped, MagLS snowman decoder
  (`MagLsDecoder::build(freqs, SnowmanGeom::default(), 2.0, 343.0, true,
  0.35)`), no FDTD layer, no head pose. Each band value is the ISO 3382
  −5…−35 dB regression scaled to 60 dB over that band's zone records.
- Command:
  `cargo test -p abras-core --lib room::tests::rt60_calibration_probe -- --nocapture`
  (multipliers all 1.0, i.e. the committed preset as shipped).
- Evidence: `target/agent-logs/rt60/verify-current-probe.log` (the values
  above) and `target/agent-logs/rt60/candidate-E.log` (the calibration sweep
  entry that produced the same curve; per-band agreement ≤ 0.1 %). The summed
  late-tail EDC RT60 is 0.2474 s on this fixture.
- Cross-check in the contract: the preset's analytic Eyring per-band targets
  (`RoomGeometry::eyring_rt60_bands`) must agree with this measured curve
  within 10 % for 63 Hz–16 kHz. The 31.5 Hz band is excluded because the FDTD
  wave solver owns it and the Eyring estimate runs 16 % long there; the
  measured 31.5 Hz value is kept in the fixture for provenance.
- The offline diffuse-tail generator (`SubbandGfdn`, 32 kHz, 63 Hz–8 kHz
  bank) must realize the measured curve within 10 % per band, measured with
  the same ISO 3382 −5…−35 dB EDC regression this file was measured with.
  `room::decay::analyze_band_ir` is cross-checked wherever the Lundeby
  estimator converges (six of the eight bands, agreeing to < 1e-12 s); it
  returns `DegenerateSlope` on the raw 500 Hz and 8 kHz band IRs because its
  derived ~8 ms block aliases the network's sparse early echo clusters
  (~18 ms round-trip period).

This file is an input to `tests/rt_room_tail_contract.rs`; a missing or
malformed CSV is a hard test failure, never a skip.
