# `modal_init_n4.bin` provenance

The 100 initialization sets shipped with the colorless-FDN authors'
reference implementation (Dal Santo, Prawda, Schlecht & Välimäki, DAFx 2023 /
EURASIP JASMP 2025), packed into one binary so the Table 3 reproduction in
`src/room/fdn/modal.rs` does not depend on a local cache.

- Source: `parameters_init.mat` under each of the authors' 100
  `.../eurasip-plots/loss_test/siso-and-simo-magnitude-loss/test0..test99/`
  directories (`A`, `B`, `C`, `m`, `gain_per_sample`).
- Packer: `make_modal_fixture.py` (cached at
  `~/.cache/abras-papers/fdn/proto/make_modal_fixture.py`), which sorts the
  `test*` directories numerically, requires exactly 100 sets, and checks that
  every set shares the same `m` and `gain_per_sample`.
- Size: 19,240 bytes.
- SHA-256: `ac3986642ebc4c577b56c4d452f7647b8d432129456d0bb0aab4a169e9442c50`.
- Header: `ABMF`, version 1, 100 sets, `n = 4`, `m = [1499, 1889, 2381,
  2999]`, `gamma = 0.9999`.

The shipped artifact's 4-byte magic is `ABMF`; apart from that field the
payload is the authors' packed payload verbatim, and the SHA-256 above pins the
shipped bytes.

Layout (little endian): magic `ABMF`; version `u32`; count `u32`; n `u32`;
per set `W` `n*n` `f64` (strict upper triangle used), `B` `n` `f64`, `C` `n`
`f64`; then `m` `n` `u32`; then gamma `f64`.

`room/fdn/modal.rs`'s fixture tests read this file by default and fail if it
is missing or malformed. Setting `ABRAS_MODAL_FIXTURE_ROOT` to a directory
containing a `modal_init_n4.bin` overrides the in-repo copy; the header test
pins the hash, so an override must be the same artifact.
