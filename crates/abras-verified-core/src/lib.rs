//! Verbatim extraction copy of the integer Goldilocks core from
//! `crates/abras-core/src/ntt.rs` (repository commit `942fdbc`).
//!
//! This crate exists so that Charon + Aeneas (driven by hax) can translate the
//! *actual Rust implementation* of the exact-NTT field arithmetic to Lean 4.
//! The functions below are copied without semantic changes; the only edits are
//! the removal of `///` links that point outside this crate.
//!
//! Provenance of each item, by module and function identity (stable; `ntt.rs`
//! line numbers are not cited because that module now re-exports this crate's
//! field core, so its lines move with unrelated edits):
//!
//! * `GOLDILOCKS_P`, `GOLDILOCKS_G`, `GOLDILOCKS_W32`, `NTT_KERNEL_QBITS`: the
//!   integer constants of `crates/abras-core/src/ntt.rs`, re-exported here.
//! * `mod_add`, `mod_sub`, `reduce128`, `mod_mul`, `mod_pow`, `mod_inv`,
//!   `i64_to_field`, `field_to_i128`: that module's field operations,
//!   re-exported here (`pub use abras_verified_core::{...}`). `ntt.rs::mod_inv`
//!   keeps only the local debug-guarded wrapper. Runtime pin: the `fn_addr_eq`
//!   checks in `tests/verified_core_link.rs` and the in-crate `butterfly` test.
//!
//! `mod_inv` is copied *without* its `debug_assert!(!a.is_multiple_of(P))`
//! guard: debug assertions are compiled out of release builds, Aeneas does
//! not model the `is_multiple_of` intrinsic, and the precondition `a ≠ 0` is
//! carried by the Lean specification instead.  `scripts/lean_gate.sh` strips
//! `debug_assert!` statements from the production source before the
//! source-parity comparison, for `mod_inv` only; a debug assertion in this
//! file still fails parity.
//!
//! Deliberately not copied: the f64 quantization/scale constants and the
//! `NttPlan`/`exact_int_convolve` layer (Vec/slice-heavy).
//!
//! The Lean proof project generated from this crate lives in `proofs/lean/`.
//! `scripts/lean_gate.sh` re-runs the translation and checks the proofs.
//!
//! Wave 13 additions, copied verbatim from their production homes:
//!
//! * `late_bus_seed` (`crates/abras-core/src/room.rs`) — frozen late-bus seed formula.
//! * `synth_len`     (`crates/abras-core/src/plus.rs`) — synthesis-grid length rule.
//! * `butterfly`     (`crates/abras-core/src/ntt.rs`)  — radix-2 stage update.
//!
//! `N_SYNTH` mirrors the production constant `plus.rs::N_SYNTH` so `synth_len`'s
//! body is textually identical in both copies; the parity gate compares the bodies
//! and the constant declaration.

#![no_std]

/// The 64-bit Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;

/// Primitive generator of `(Z / pZ)^*`.
pub const GOLDILOCKS_G: u64 = 7;

/// Primitive `2^32`-th root of unity in `Z / pZ`: `7^((p - 1) / 2^32) mod p`.
pub const GOLDILOCKS_W32: u64 = 1_753_635_133_440_165_772;

/// Fixed-point fractional bits for quantized FIR kernels (`Q28`, scale `2^28`).
pub const NTT_KERNEL_QBITS: u32 = 28;

/// Synthesis-grid length at 48 kHz (`plus.rs::N_SYNTH`), mirrored for `synth_len`.
pub const N_SYNTH: usize = 16_384;

/// Exact modular addition `(a + b) mod p` for canonical `a, b < p`.
#[inline]
pub fn mod_add(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    let p = GOLDILOCKS_P as u128;
    if s >= p { (s - p) as u64 } else { s as u64 }
}

/// Exact modular subtraction `(a - b) mod p` for canonical `a, b < p`.
#[inline]
pub fn mod_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        GOLDILOCKS_P - (b - a)
    }
}

/// Fast exact Goldilocks modular reduction of a 128-bit product `x = a * b` mod `p`.
///
/// Uses the exact identities `2^64 ≡ 2^32 - 1 (mod p)` and `2^96 ≡ -1 (mod p)`:
/// writing `x = lo + mid * 2^64 + hi * 2^96` with `lo < 2^64`, `mid < 2^32`, `hi < 2^32`,
/// we get `x ≡ lo - hi + mid * (2^32 - 1) (mod p)`.
#[inline]
pub fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi_all = (x >> 64) as u64;
    let mid = hi_all & 0xFFFF_FFFF;
    let hi = hi_all >> 32;

    // Step 1: (lo - hi) mod p
    let (mut t, borrow) = lo.overflowing_sub(hi);
    if borrow {
        // Underflow by 2^64 ≡ 2^32 - 1 (mod p) -> subtract (2^32 - 1)
        t = t.wrapping_sub(0xFFFF_FFFF);
    }

    // Step 2: add mid * (2^32 - 1) = (mid << 32) - mid
    let mid_term = (mid << 32) - mid;
    let (mut res, carry) = t.overflowing_add(mid_term);
    if carry {
        // Overflow by 2^64 ≡ 2^32 - 1 (mod p)
        let (r2, carry2) = res.overflowing_add(0xFFFF_FFFF);
        res = if carry2 {
            r2.wrapping_add(0xFFFF_FFFF)
        } else {
            r2
        };
    }

    if res >= GOLDILOCKS_P {
        res -= GOLDILOCKS_P;
    }
    res
}

/// Exact modular multiplication `(a * b) mod p`.
#[inline]
pub fn mod_mul(a: u64, b: u64) -> u64 {
    reduce128((a as u128) * (b as u128))
}

/// Exact modular exponentiation `base^exp mod p` via binary square-and-multiply.
pub fn mod_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    base %= GOLDILOCKS_P;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mod_mul(acc, base);
        }
        base = mod_mul(base, base);
        exp >>= 1;
    }
    acc
}

/// Exact multiplicative inverse `a^(-1) mod p` via Fermat's Little Theorem (`a^(p-2) mod p`).
pub fn mod_inv(a: u64) -> u64 {
    mod_pow(a, GOLDILOCKS_P - 2)
}

/// Map a signed `i64` into its canonical Goldilocks field representative `[0, p - 1]`.
#[inline]
pub fn i64_to_field(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) % GOLDILOCKS_P
    } else {
        let mag = (-(v as i128)) as u64 % GOLDILOCKS_P;
        if mag == 0 { 0 } else { GOLDILOCKS_P - mag }
    }
}

/// Map a canonical Goldilocks field element `[0, p - 1]` back to a balanced signed `i128`
/// in `[-(p-1)/2, +(p-1)/2]`.
#[inline]
pub fn field_to_i128(v: u64) -> i128 {
    let half = GOLDILOCKS_P / 2;
    if v <= half {
        v as i128
    } else {
        (v as i128) - (GOLDILOCKS_P as i128)
    }
}

/// One speaker's late-bus render seed, in frozen bus order.
///
/// Verbatim copy of `crates/abras-core/src/room.rs` `late_bus_seed` (wave 13):
/// the frozen formula `0x6736_4D45_0000_0001 + slot * 0x9E37_79B9` (wrapping u64).
#[inline]
pub fn late_bus_seed(slot: u64) -> u64 {
    const BASE: u64 = 0x6736_4D45_0000_0001;
    const STRIDE: u64 = 0x9E37_79B9;
    BASE.wrapping_add(slot * STRIDE)
}

/// Synthesis-grid length for a room/anechoic bank: a room bank doubles its IR
/// length into the grid; an anechoic bank uses `N_SYNTH * scale`.
///
/// Verbatim copy of `crates/abras-core/src/plus.rs` `synth_len` (wave 13).
/// The maximum is written as an explicit comparison because the pinned
/// Aeneas CoreModels (`hax-lean v0.3.41`) has no `Ord.max` field; the form is
/// bit-identical (`max a b = if a >= b then a else b`).
#[inline]
pub fn synth_len(n_ir: usize, has_room: bool, scale: usize) -> usize {
    if has_room {
        let doubled = n_ir * 2;
        let floor = N_SYNTH * scale;
        if doubled >= floor { doubled } else { floor }
    } else {
        N_SYNTH * scale
    }
}

/// Radix-2 Cooley-Tukey butterfly over the Goldilocks field: `(u + w*v, u - w*v)`.
///
/// Verbatim copy of `crates/abras-core/src/ntt.rs` `butterfly` (wave 13).
#[inline]
pub fn butterfly(u: u64, v: u64, w: u64) -> (u64, u64) {
    let t = mod_mul(v, w);
    (mod_add(u, t), mod_sub(u, t))
}
