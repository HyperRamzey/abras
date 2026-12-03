//! Runtime link check: the field names `abras_core::ntt` exposes are the items
//! of the Lean-verified `abras_verified_core` crate, not local copies.
//!
//! `fn_addr_eq` compares runtime addresses, which is meaningful only in a build
//! without identical-code folding: the test suite runs debug.  The source
//! surface check in `scripts/lean_gate.sh` phase 1.5 is the primary gate; this
//! test is the runtime-identity evidence next to it.
//!
//! The local `shadow_mod_add` is the test's own discriminator: it has the same
//! signature and body as the verified item and must still compare unequal, so
//! the comparator is shown not to return `true` vacuously.

use std::ptr::fn_addr_eq;

fn shadow_mod_add(a: u64, b: u64) -> u64 {
    abras_verified_core::mod_add(a, b)
}

#[test]
fn constants_are_the_verified_values() {
    assert_eq!(
        abras_core::ntt::GOLDILOCKS_P,
        abras_verified_core::GOLDILOCKS_P
    );
    assert_eq!(
        abras_core::ntt::GOLDILOCKS_G,
        abras_verified_core::GOLDILOCKS_G
    );
    assert_eq!(
        abras_core::ntt::GOLDILOCKS_W32,
        abras_verified_core::GOLDILOCKS_W32
    );
    assert_eq!(
        abras_core::ntt::NTT_KERNEL_QBITS,
        abras_verified_core::NTT_KERNEL_QBITS
    );
}

#[test]
fn field_ops_are_the_verified_items() {
    assert!(fn_addr_eq(
        abras_core::ntt::mod_add as fn(u64, u64) -> u64,
        abras_verified_core::mod_add as fn(u64, u64) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::mod_sub as fn(u64, u64) -> u64,
        abras_verified_core::mod_sub as fn(u64, u64) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::reduce128 as fn(u128) -> u64,
        abras_verified_core::reduce128 as fn(u128) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::mod_mul as fn(u64, u64) -> u64,
        abras_verified_core::mod_mul as fn(u64, u64) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::mod_pow as fn(u64, u64) -> u64,
        abras_verified_core::mod_pow as fn(u64, u64) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::i64_to_field as fn(i64) -> u64,
        abras_verified_core::i64_to_field as fn(i64) -> u64
    ));
    assert!(fn_addr_eq(
        abras_core::ntt::field_to_i128 as fn(u64) -> i128,
        abras_verified_core::field_to_i128 as fn(u64) -> i128
    ));
}

#[test]
fn mod_inv_is_the_debug_guard_wrapper() {
    assert!(
        !fn_addr_eq(
            abras_core::ntt::mod_inv as fn(u64) -> u64,
            abras_verified_core::mod_inv as fn(u64) -> u64
        ),
        "ntt::mod_inv must stay the local debug-guard wrapper, not an alias"
    );
    assert_eq!(abras_core::ntt::mod_inv(7), abras_verified_core::mod_inv(7));
}

#[test]
fn the_shadow_discriminates_identity() {
    assert!(
        !fn_addr_eq(
            shadow_mod_add as fn(u64, u64) -> u64,
            abras_verified_core::mod_add as fn(u64, u64) -> u64
        ),
        "a same-bodied local wrapper must not compare equal to the verified item"
    );
    assert!(fn_addr_eq(
        shadow_mod_add as fn(u64, u64) -> u64,
        shadow_mod_add as fn(u64, u64) -> u64
    ));
}
