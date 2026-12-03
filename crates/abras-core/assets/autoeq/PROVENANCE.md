# Vendored AutoEq target curves

Upstream: https://github.com/jaakkopasanen/AutoEq
Pinned commit: `7ae0f56d53074872b028649617a22bbb4232feb7`
Commit date: 2025-07-20T11:56:36Z
License: MIT, Copyright (c) 2018-2022 Jaakko Pasanen (full text in `LICENSE`).

Every `*.csv` is copied byte-for-byte from `targets/` at the pinned commit and
has a `<name>.csv.json` sidecar naming the upstream path, raw URL, commit,
SHA-256, byte count and license. `hptf_target::TARGET_PRESETS` embeds these
bytes with `include_bytes!`; `vendored_bytes_match_their_recorded_sha256`
recomputes every hash, so an edit to a curve fails the test.

These are the only target curves redistributed with ABRAS. The KB5000_7 curve
is measurement data that is not redistributed; the operator supplies it through
`resolve_kb5000_baseline` (explicit path, `$ABRAS_KB5000_CSV`, XDG data home or
`~/.cache/abras`), and it is never a tracked asset.
