# `plus-golden.sha256` — Plus sample-stream golden baseline

Pins the Plus renderer's output as SHA-256 digests of the **rendered f64 sample
stream** (`report.sha256` from `abras --sha256 --json`), not of the WAV
container: a WAV and a FLAC of one render share the digest, and two runs are
bit-identical iff the digests are equal.

Inputs are not stored here. They are generated on every run by
`scripts/plus_golden_inputs.py` from fixed integer-LCG seeds (documented in that
file), so a clean checkout needs no binary fixtures:

- `input_stereo.wav` — 2 ch, mask `0x3`, 48 kHz, 12000 frames, f32
- `input_7_1.wav` — 8 ch, mask `0x63F`, 48 kHz, 12000 frames, f32

The gate is `scripts/plus-golden.sh`:

```sh
scripts/plus-golden.sh --check --unit-switch   # full gate
scripts/plus-golden.sh --capture               # re-pin (frozen tree only)
```

`--check` renders the matrix twice and requires run1 == run2, compares run1
against this file, and proves that a one-byte input perturbation changes the
`plus-stereo` digest. `--unit-switch` runs
`plus_stereo_path_matches_the_pinned_golden_vector` green, then requires
`ABRAS_SABOTAGE_PLUS_GOLDEN=1` to turn it red. A missing baseline or input
drift is a hard failure, never a skip.

Re-capture only when the Plus render is intentionally changed, at a code
freeze, and say so in the capture commit: the header records the capture time,
binary SHA-256, git HEAD and both input hashes. `--capture` refuses to run with
any `ABRAS_SABOTAGE_*` switch exported.
