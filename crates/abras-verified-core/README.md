# abras-verified-core

A small, dependency-free `no_std` crate holding the integer core of ABRAS's
Goldilocks field arithmetic, plus a Lean 4 proof project generated from it by
[hax](https://github.com/cryspen/hax) (Charon -> Aeneas).

The point is not a Lean model written by hand.  The Lean definitions in
`proofs/lean/AbrasVerifiedCore/Extraction/` are mechanically generated from the
Rust source in `src/lib.rs` by `cargo hax into lean`, and the theorems in
`proofs/lean/AbrasVerifiedCore/Verification/` are stated about *those generated
definitions*.

## Why a separate crate

`abras-core` is a large workspace crate with `Vec`, slices, `f64`, `Complex`,
and platform dependencies.  Charon/Aeneas model a deliberately small subset of
safe Rust; translating the whole crate would be slow, fragile, and mostly
irrelevant to the arithmetic that must be trusted.  This crate isolates the
small integer kernel so the translation is fast and the trusted base is
reviewable.  It has its own `[workspace]` in `Cargo.toml`, so it does not
perturb the root workspace or its `Cargo.lock`.

## Verification-only

This crate is the extraction/proof workspace behind `scripts/lean_gate.sh`; that
gate is its only consumer. It cannot be a member of the root workspace by
design: the root manifest lists it under `[workspace] exclude`
(`Cargo.toml`, the `exclude` array), without which `cargo metadata` reports multiple workspace
roots, and the crate carries its own `[workspace]` table so `cargo hax` sees a
tiny dependency-free input. `publish = false`. No GUI, daemon, CLI or package
path depends on the proof tree; `abras-core` path-depends on this crate only for
the integer kernel in `src/lib.rs`, and `lean_gate.sh` proves that linked kernel
against the Lean theorems.

## Provenance

`src/lib.rs` is copied verbatim from `crates/abras-core/src/ntt.rs` at
repository commit `942fdbc` (2026-11-28).  Only `///` links pointing outside
this crate were removed, and `mod_inv`'s `debug_assert!` guard is omitted (the
one body difference; documented below).  No other function body changed.

The table cites module/function identities rather than `ntt.rs` line numbers:
`ntt.rs` now re-exports this crate's field core, so its line numbers move with
unrelated edits.  The link itself is pinned at runtime by the `fn_addr_eq`
checks in `crates/abras-core/tests/verified_core_link.rs` and
`ntt::tests::butterfly_and_mod_inv_wrapper_are_linked_to_the_verified_core`,
and at source level by `scripts/lean_gate.sh` phase 1.5.

| item | identity | status |
|---|---|---|
| `GOLDILOCKS_P` | `ntt.rs` constant | extracted + value spec |
| `GOLDILOCKS_G` | `ntt.rs` constant | extracted + proved (value, generator) |
| `NTT_KERNEL_QBITS` | `ntt.rs` constant | extracted + value spec (data only) |
| `GOLDILOCKS_W32` | `ntt.rs` constant | extracted + proved (value, formula, primitive root) |
| `mod_add` | `ntt.rs` field op | extracted + proved |
| `mod_sub` | `ntt.rs` field op | extracted + proved |
| `reduce128` | `ntt.rs` field op | extracted + proved |
| `mod_mul` | `ntt.rs` field op | extracted + proved |
| `mod_pow` | `ntt.rs` field op | extracted + proved |
| `mod_inv` | `ntt.rs` field op (debug-guard wrapper local) | extracted + proved |
| `i64_to_field` | `ntt.rs` field op | extracted + proved |
| `field_to_i128` | `ntt.rs` field op | extracted + proved |

`mod_inv` is copied *without* its `debug_assert!(!a.is_multiple_of(P))`
guard.  Debug assertions are compiled out of release builds, Aeneas does not
model the `is_multiple_of` intrinsic, and the precondition `a ≠ 0` is carried
by the Lean specification instead.  `scripts/lean_gate.sh` strips
`debug_assert!` statements from the *production* `ntt.rs` source before the
source-parity comparison, and only for `mod_inv`; the extracted copy must stay
assert-free, and a re-inserted assertion fails parity (covered by a sabotage
case).

Not copied: the `f64` quantization/scale constants, and the `NttPlan` /
`exact_int_convolve` layer (`Vec`/slice-heavy, outside the supported subset).

## What is proved

Let `P = 2^64 - 2^32 + 1 = 18446744069414584321`.

* `mod_add_correct`: for `a, b : u64` with `a < P` and `b < P`, the extracted
  `mod_add a b` returns `r` with `r.val = (a + b) % P` and `r.val < P`.
* `mod_sub_correct`: for `a, b : u64` with `a < P` and `b < P`, the extracted
  `mod_sub a b` returns `r` with `r.val = (a + (P - b)) % P` and `r.val < P`.
* `reduce128_correct`: for any `u128 x`, the extracted `reduce128 x` returns
  `r` with `r.val = x % P` and `r.val < P`.
* `mod_mul_correct`: for any `a, b : u64` (not just canonical ones), the
  extracted `mod_mul a b` returns `r` with `r.val = (a * b) % P` and
  `r.val < P`.
* `mod_pow_correct`: for any `base, exp : u64`, the extracted `mod_pow base
  exp` returns `r` with `r.val = base ^ exp % P` and `r.val < P`.
  `mod_pow_loop_spec` is the underlying loop invariant,
  `acc ≡ acc_0 * base_0 ^ exp_0 (mod P)`, proved with the Aeneas loop rule
  `loop.spec_decr_nat` (measure: the exponent) and discharged through
  `mod_mul_correct`.
* `modAdd_zmod`: the `Nat`-level sum used by the `mod_add` spec equals
  addition in Mathlib's `ZMod P` (the bridge to the algebraic statement).
* `mod_pow_zmod`: the extracted `mod_pow`, viewed in `ZMod P`, is exactly
  `base ^ exp` — the `u64` path and the algebraic model agree.
* `mod_inv_correct`: for any `a : u64`, the extracted `mod_inv a` returns `r`
  with `r.val = a ^ (P - 2) % P` and `r.val < P` (the checked subtraction
  `GOLDILOCKS_P - 2` is stepped with `U64.sub_spec` and cannot underflow).
* `mod_inv_zmod`: the extracted `mod_inv`, viewed in `ZMod P`, is exactly
  `(a : ZMod P) ^ (P - 2)`.
* `mod_inv_zmod_mul_eq_one`: the extracted `mod_inv a` is the multiplicative
  inverse of any nonzero `a`: `(a : ZMod P) * (mod_inv a : ZMod P) = 1`.
  Unconditional — the `Fact P.Prime` instance is discharged by
  `goldilocks_prime`.
* `goldilocks_prime`: `Nat.Prime (2^64 - 2^32 + 1)`, by Proth's criterion
  with witness `7`.  `P - 1 = 2^32 * (2^32 - 1)` and `2^32 > sqrt(P)`, so the
  criterion needs exactly one congruence, `7 ^ ((P-1)/2) = -1 (mod P)`.
  That congruence is checked *in the kernel*: `powModFuel` is a fuel-indexed
  (structurally recursive) square-and-multiply that the kernel can reduce,
  and `powModFuel_half : powModFuel P 64 7 ((P - 1) / 2) 1 = 18446744069414584320`
  is closed by `decide` on 64 fuel steps — no `native_decide`, no `sorry`.
  `prime_dvd_goldilocks_lower` is the order argument: for any prime `r ∣ P`,
  `v = 7 ^ (2^32 - 1)` has `v ^ (2^32) = 1` but `v ^ (2^31) = -1 ≠ 1`, so
  `orderOf v = 2^32`, Fermat gives `2^32 ∣ r - 1`, hence every prime divisor
  of `P` is at least `2^32 + 1`; a composite `P = m * (P/m)` would then force
  `(2^32 + 1)^2 ≤ P`, contradicting `(2^32 + 1)^2 > P`.
  Supporting lemmas (`powModFuel_spec`, `powModFuel_lt`, `zmod_seven_pow_eq`,
  `seven_pow_half_mod`, `seven_pow_half`, `seven_pow_card_sub_one`,
  `eq_of_prime_dvd_prime`) are registered too; the whole evaluator and
  congruence chain is Tier A.
* `i64_to_field_correct`: for every `i64 v`, the extracted `i64_to_field v`
  returns the canonical residue `r` with `r.val < P` and
  `(r.val : ZMod P) = (v.val : ZMod P)`.  No precondition — the function
  handles both signs internally (the negative branch negates in `i128`,
  whose only failure case `i128::MIN` is unreachable from an `i64`, reduces
  the magnitude, and returns `P - mag`, which cannot underflow because
  `mag < P`).
* `field_to_i128_correct`: for a *canonical* element `v < P` (hypothesis
  stated explicitly), the extracted `field_to_i128 v` returns the balanced
  signed representative `r` with `(r.val : ZMod P) = (v.val : ZMod P)` and
  `-(P/2) ≤ r.val ≤ P/2`.  The hypothesis is exactly the function's
  documented input invariant (the one `mod_add`/`mod_mul`/`mod_pow` output
  establishes): the congruence and totality hold for all `u64`, but the
  balanced-range conclusion is false for non-canonical inputs.
* `GOLDILOCKS_G_val`, `GOLDILOCKS_W32_val`, `NTT_KERNEL_QBITS_val`: value
  specs pinning the extracted data constants to the literals recorded in the
  Rust source (`7`, `1753635133440165772`, `28`).
* `GOLDILOCKS_W32_formula`: the `W32` literal equals the derivation the Rust
  docstring documents, `7 ^ ((P - 1) / 2^32) mod P`, recomputed in the
  kernel by `powModFuel` (a closed `decide`, no `native_decide`).
* `GOLDILOCKS_W32_primitive`: in `ZMod P` the `W32` literal has
  multiplicative order exactly `2^32` — it *is* a primitive `2^32`-th root
  of unity, as the Rust docstring claims.  The proof is the same order
  argument as `prime_dvd_goldilocks_lower`: `w ^ 2^32 = 7 ^ (P-1) = 1` and
  `w ^ 2^31 = 7 ^ ((P-1)/2) = -1 ≠ 1`, so `orderOf w = 2^32`.
* `GOLDILOCKS_G_generator`: the extracted `GOLDILOCKS_G` literal really does
  generate `(Z/pZ)^*` — `orderOf (G.val : ZMod P) = P - 1`.  Proved with
  Mathlib's criterion `orderOf_eq_of_pow_and_pow_div_prime`: `7^(P-1) = 1`
  and `7^((P-1)/q) ≠ 1` for every prime `q ∣ P - 1`, i.e. for
  `q ∈ {2, 3, 5, 17, 257, 65537}` (`P - 1 = 2^32 · (3 · 5 · 17 · 257 ·
  65537)`, both factorizations closed by `decide`, `65537` prime by
  `norm_num`'s trial-division certificate).  The `q = 2` witness is the
  Proth certificate; the five odd witnesses are kernel-evaluated
  `powModFuel` residues, all `≠ 1`.
* `NTT_KERNEL_QBITS` is data, not code: no extracted function reads it
  (only `GOLDILOCKS_P` is consumed by the verified kernel), and its only
  consumer is the non-copied quantized-FIR layer, so it cannot affect any
  theorem above.  Its literal is pinned by `NTT_KERNEL_QBITS_val`, so source
  drift fails the gate.

The arithmetic identities these theorems rest on live in
`AbrasVerifiedCore/Spec/` (`GoldilocksModel`, `PowModel`, `AeneasBridge`) and
are Tier A on their own: `mod_pow_step` (one square-and-multiply iteration
preserves the represented value) and `modPow_spec` (the `Nat` model computes
`base ^ exp % P`) both report only `propext` and `Quot.sound`.

The 375 audited theorems (286 Tier A, 89 Tier B) are all registered in
`../../scripts/lean_gate.sh`.

Exact `#print axioms` output (also printed by the gate):

| tier | theorem(s) | axioms |
|---|---|---|
| A | `P_pos`, `powModFuel_lt`, `powModFuel_half` | none |
| A | `P_lt_two64`, `P_lt_two128`, `eq_of_prime_dvd_prime` | `propext` |
| A | `sub_lt_two64`, `sub_lt_self`, `add_lt_two64`, `add_sub_eq`, `sub_sub_eq`, `add_sub_lt`, `sub_sub_lt`, `sub_lt_of_lt`, `modAdd_zmod`, `powModFuel_spec`, `zmod_seven_pow_eq`, `seven_pow_half_mod`, `seven_pow_half`, `seven_pow_card_sub_one` | `propext`, `Quot.sound` |
| B | `GOLDILOCKS_P_val`, `mod_add_correct`, `mod_sub_correct`, `reduce128_correct`, `mod_mul_correct`, `mod_mul_correct_step`, `mod_pow_loop_spec`, `mod_pow_correct`, `mod_pow_zmod`, `mod_inv_correct`, `mod_inv_zmod`, `mod_inv_zmod_mul_eq_one`, `i64_to_field_correct`, `field_to_i128_correct`, `GOLDILOCKS_G_val`, `GOLDILOCKS_W32_val`, `NTT_KERNEL_QBITS_val`, `GOLDILOCKS_W32_formula`, `GOLDILOCKS_W32_primitive`, `neg_one_ne_one_zmod`, `prime_dvd_goldilocks_sub_one`, `seven_pow_div_ne_one`, `GOLDILOCKS_G_generator`, `prime_dvd_goldilocks_lower`, `goldilocks_prime` | `propext`, `Classical.choice`, `Quot.sound` |

Tier B is an explicit allowlist with a written justification per entry,
printed by the gate on each run.  Two distinct sources of `Classical.choice`
are documented there:

* the extraction-framework entries inherit it from Aeneas's `OfNat U64`
  instance used by the generated `U64` literals (`GOLDILOCKS_P`, the
  `0`/`1`/`2` constants, and the `>>>` shift literal in the extracted
  bodies), not from the proofs — bisecting `#print axioms` on literal/cast
  probes showed the same dependency in the generated definitions alone.
  The constant theorems inherit it exactly the same way: `#print axioms` on
  the generated definitions of `GOLDILOCKS_G`, `GOLDILOCKS_W32` and
  `NTT_KERNEL_QBITS` already reports the three axioms, so
  `GOLDILOCKS_G_val`, `GOLDILOCKS_W32_val`, `NTT_KERNEL_QBITS_val` and
  `GOLDILOCKS_W32_formula` add no classical reasoning of their own.
  `GOLDILOCKS_W32_primitive` and `GOLDILOCKS_G_generator` additionally use
  the Mathlib order API (`orderOf_dvd_iff_pow_eq_one`,
  `orderOf_eq_of_pow_and_pow_div_prime`, `Nat.dvd_prime_pow`,
  `ZMod.natCast_eq_zero_iff`), and the helper lemmas
  `neg_one_ne_one_zmod`, `prime_dvd_goldilocks_sub_one` and
  `seven_pow_div_ne_one` inherit it from `ZMod.natCast_eq_zero_iff`, the
  Nat prime API (`Nat.Prime.dvd_mul`, `Nat.Prime.dvd_of_dvd_pow`,
  `Nat.dvd_prime_pow`) and `ZMod.natCast_eq_natCast_iff'` respectively —
  every one of these reports the three axioms at source (probed).
  For `i64_to_field_correct` and `field_to_i128_correct` the dependency is
  established twice over: `#print axioms` on the extracted definitions
  themselves already reports the three axioms, and so does every Aeneas
  scalar rule the proofs step through (`UScalar.div_spec`,
  `UScalar.rem_spec`, `U64.sub_spec`, `I128.sub_spec`, both
  `hcast_inBounds_spec` lemmas, `IScalar.cast_inBounds_spec`,
  `HNeg.hNeg.step`, and the WP bind/mono rules).  The Mathlib facts these
  two proofs consume (`ZMod.natCast_mod`, `ZMod.natCast_self`,
  `Int.cast_sub`, `Int.cast_neg`, `Nat.cast_sub`, `Nat.div_add_mod`,
  `Nat.mod_lt`) are `propext`-only or axiom-free;
* `prime_dvd_goldilocks_lower` and `goldilocks_prime` inherit it from the
  Mathlib API they use (`ZMod.pow_card_sub_one_eq_one`,
  `orderOf_dvd_iff_pow_eq_one`, `Nat.dvd_prime_pow`,
  `Nat.exists_prime_and_dvd`, `ZMod.natCast_eq_zero_iff`), each of which
  reports `propext, Classical.choice, Quot.sound` at source.  The
  computational chain they consume (`powModFuel` and the five congruence
  lemmas) is entirely Tier A, and the closed `decide` proofs introduce no
  axioms at all.

## What is not proved

The integer field kernel in `src/lib.rs` is now fully specified: `mod_add`,
`mod_sub`, `reduce128`, `mod_mul`, `mod_pow`, `mod_inv`, `i64_to_field` and
`field_to_i128` all have machine-checked correctness theorems.  What remains
outside the verified core is the layer that is not copied: the `NttPlan` /
`exact_int_convolve` machinery and the `f64` quantization/scale constants
(`Vec`/slice-heavy, outside the supported Aeneas subset).  Every extracted
data constant carries a value spec (`GOLDILOCKS_P_val`, `GOLDILOCKS_G_val`,
`GOLDILOCKS_W32_val`, `NTT_KERNEL_QBITS_val`), `GOLDILOCKS_W32` also has its
documented derivation (`GOLDILOCKS_W32_formula`) and its
primitive-`2^32`-th-root property (`GOLDILOCKS_W32_primitive`) proved, and
`GOLDILOCKS_G_generator` proves the generator claim: the literal `7` has
multiplicative order `P - 1` in `ZMod P`, so it generates `(Z/pZ)^*`.  No
documented claim about the constants is left unproved.

The modulus itself is no longer a hypothesis anywhere: `goldilocks_prime`
proves `Nat.Prime (2^64 - 2^32 + 1)` in the kernel, and
`mod_inv_zmod_mul_eq_one` is unconditional.  The Proth certificate needs no
trusted computation beyond `decide`-reduction of closed `Nat` numerals; in
particular no `native_decide`.  Mathlib's `norm_num` prime verifier is
trial-division based (its file notes Pratt certificates as a TODO), which is
why the certificate is built by hand here.

### Proof-engineering notes

* **`mod_pow` tail do-block proof terms.**  The last iteration of
  `mod_pow_loop.body` ends in `let exp1 ← lift (exp >>> 1#i32)`.  The
  extraction's `1#i32` literal carries its own generated proof term
  (`mod_pow_loop.body._proof_2`) inside `I32.ofInt`; restating that do-block
  tail inside a `have` re-elaborates `1#i32` with a *different* proof term,
  and the kernel cannot prove the two `IScalar.cMin`/`cMax` propositions equal
  (there is no proof irrelevance across the irreducible instances).  The
  resulting error is a "type mismatch" between types that print identically —
  `set_option pp.all true` exposes the differing proof terms.  The proof
  therefore applies `step*` to the real goal in each branch and never restates
  the tail.

The hand-written development in `lean/` (Lean v4.27.0, 266 theorems,
Mathlib-free) predates this project and models these operations
independently; it is not linked to the extracted code and was left untouched.

## Toolchain pins

| component | pin | resolved |
|---|---|---|
| hax (`cargo-hax`) | 0.5.0 (2026-11-09) | — |
| Charon | `nightly-2026.10.31` | hax-managed |
| Aeneas | `build-2b9e3ea` | `41977a5c4d200838c3db2997e962f2e2d079ab68` |
| Lean | `leanprover/lean4:v4.35.0` | as-is |
| hax-lean | `v0.3.41` | `1d84de68c03bd76457887121853779a52a09e33a` |
| Mathlib | `v4.35.0` | `56a005855ea17e0b0958f73ec801ae140b0a1679` |

`hax.toml` is the pin of record for Charon/Aeneas/Lean/hax-lean;
`proofs/lean/lake-manifest.json` is the pin of record for all Lake packages.
The pins are exactly the ones published in the cargo-hax v0.5.0 release notes,
which state "bump Lean to v4.35.0", "update aeneas to build-2b9e3ea", and
"charon to nightly-2026.10.31".  Upstream Aeneas `main` currently pins Lean
v4.36.0 in `backends/lean/lean-toolchain`; hax pins a fork/build that is still
on v4.35.0, so the proof project follows hax, not upstream `main`.

Toolchain policy: the workspace default remains stable.  There is no root
`rust-toolchain.toml`.  The gate needs only a stable `cargo` plus `cargo-hax`;
Charon's pinned nightly is internal to hax and does not become the repository
toolchain.  This keeps the release build on stable, as intended.  The proof
project is intentionally on Lean v4.35.0 and does not share oleans with
`lean/` (v4.27.0) or import it.

## Reproduce

Prerequisites: `rustup` + a stable cargo, `elan`, and a C toolchain for the
Rust build.

```bash
# once per machine
cargo install cargo-hax --version 0.5.0

# extract and build
cd crates/abras-verified-core
cargo hax tools install        # only if the pinned Charon/Aeneas are not cached
cargo hax into lean
cd proofs/lean
lake update                   # resolves the pins in lake-manifest.json
lake exe cache get            # downloads Mathlib oleans (large, first run only)
lake build

# from the repository root: the gate re-runs the extraction and all checks
./scripts/lean_gate.sh
```

`lake exe cache get` is what makes the first build minutes rather than hours.
The gate performs `lake update` / `lake exe cache get` automatically when the
package directory or Mathlib oleans are absent, both bounded by `timeout`.

Environment caveat observed on 2026-11-29: with this elan Lean v4.35.0
toolchain, `lake exe cache get` hung silently and the underlying
`.lake/packages/mathlib/.lake/build/bin/cache` binary reported
`leantar not found in Lean sysroot`.  The Mathlib oleans were already present
from the shared Aeneas/Mathlib cache, so `lake build` succeeded and the gate
skipped the cache step.  On a fresh machine where the cache cannot be
downloaded, `lake build` will compile Mathlib from source (hours) unless a
toolchain shipping `leantar` is used or the oleans are supplied another way.

## The gate

`scripts/lean_gate.sh` runs five phases:

1. **Forbidden tokens** in `lean/` and `proofs/lean/`: no `sorry`, `admit`,
   `native_decide`, `bv_decide`, `Lean.ofReduceBool`, `Lean.trustCompiler`
   outside comments.
2. **Translation replay**: `cargo hax into lean` from scratch in
   `target/lean-gate/translation`; fails if hax errors, if any of the eleven
   covered functions disappears from `Funs.lean`, or if the regenerated
   extraction is not byte-identical to the committed one.
3. **`lake build`** of the proof project.
4. **Axiom audit**: every public theorem in `Verification/` must be in the
   script's registry, every registry name must exist, and `#print axioms`
   must stay within the Tier A/B limits above.
5. **Optional hand-written gate**: `lean/check_axioms.sh` when
   `ABRAS_LEAN_GATE_HANDWRITTEN=1`.

`--sabotage` proves the gate discriminates: a control lemma must compile, a
false `(1 : Nat) = 2` lemma must be rejected by Lean, and a `sorry` must be
rejected by the token scan, with the scan returning to green after cleanup.

### Joining the workspace gate

CI already has a `lean` job for the hand-written development.  The extracted
gate belongs in a second, heavier job because it needs Rust, hax, and the
Mathlib cache:

```yaml
  lean-extracted:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install elan
        run: |
          curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            -o "$RUNNER_TEMP/elan-init.sh"
          sh "$RUNNER_TEMP/elan-init.sh" -y --default-toolchain none
          echo "$HOME/.elan/bin" >> "$GITHUB_PATH"
      - uses: dtolnay/rust-toolchain@stable
      - name: Install hax
        run: cargo install cargo-hax --version 0.5.0 --locked
      - name: Cache Lake packages
        uses: actions/cache@v4
        with:
          path: crates/abras-verified-core/proofs/lean/.lake
          key: lake-${{ hashFiles('crates/abras-verified-core/proofs/lean/lake-manifest.json') }}
      - name: Lean verification gate
        run: ./scripts/lean_gate.sh
```

The root `Cargo.toml`/`Cargo.lock` are not used by the gate: hax runs on the
standalone crate, whose own `Cargo.toml` declares `[workspace]`.

## Limitations

* Only the safe, integer, ownership-free subset that Charon models.  Floats,
  slices, `Vec`, traits, and concurrency are outside it, which is why the
  crate is a copy rather than the real `abras-core`.
* The gate checks that the translation is reproducible and that the proofs
  check; it does not independently verify Charon/Aeneas/hax or the Lean kernel
  (no `lean4lean`/`nanoda` cross-check).
* No panic-freedom or termination theorem beyond what the Aeneas monadic
  semantics gives the modeled functions.
* `Classical.choice` is allowlisted, not eliminated.  Removing it would
  require changing Aeneas's generated literal instances, not the proofs.
* `AbrasVerifiedCore/Assumptions/FunsExternal.lean` is the user-owned external
  model file.  The covered functions use no externals, so it is currently the
  seeded empty model; re-extraction regenerates the template for comparison
  but never edits the assumptions file.
* The `llbc/` and `.lake/` directories are generated and gitignored; the
  `.lake/packages` directory on the author's machine is a local symlink to a
  shared Aeneas/Mathlib cache and is not part of the repository.
* `lake exe cache get` could not be exercised end-to-end here (the cache
  binary lacks `leantar` in this sysroot); see the caveat under Reproduce.
  The gate's build path itself is verified against the existing Mathlib
  oleans, and the gate skips cache retrieval when they are present.
