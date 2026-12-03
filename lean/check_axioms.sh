#!/usr/bin/env bash
# check_axioms.sh — the purity gate for the Abras Lean development.
#
# Four checks, all of which must pass:
#   1. no forbidden source token occurs in code (comments are stripped first,
#      because the module headers legitimately *name* the forbidden tokens in
#      prose);
#   2. `lake build` succeeds;
#   3. theorem coverage: every public `theorem`/`lemma` declared in the
#      sources appears in the EXPECTED registry below, and every EXPECTED
#      name is declared in the sources.  This is the port of HyprEQ's
#      `scripts/lean-verify.sh` coverage invariant: the audit may not silently
#      omit a shipped theorem, and the registry may not name a theorem that
#      does not exist;
#   4. `#print axioms` for every EXPECTED theorem prints only `propext` and
#      `Quot.sound` — never `Classical.choice`, `sorryAx`,
#      `Lean.ofReduceBool` or `Lean.trustCompiler`.
#
# The audit probe is generated from the EXPECTED registry, so the registry is
# the single source of truth: a declaration missing from it fails check 3
# before any axiom line is printed.
#
# Private declarations: enumeration anchors on `theorem `/`lemma ` at column 0
# (optionally preceded on the same line by `@[...]` attributes), exactly the
# `^theorem ` anchor HyprEQ uses.  `private theorem`/`private lemma` and
# `protected theorem` lines do not match and are therefore outside the audit;
# Lean mangles private names, so `#print axioms` cannot address them by source
# name.  The sources currently contain no private or protected declarations.
#
# Every command is bounded with coreutils `timeout`.
# Exit status is 0 only if all four checks pass.

set -uo pipefail
cd "$(dirname "$0")"

fail=0
probe="_axiom_check.lean"
out="_axiom_check.out"
expected_file="_axiom_expected.txt"
trap 'rm -f "$probe" "$out" "$expected_file"' EXIT

echo "== 1/4  forbidden source tokens (block and line comments stripped) =="
if ! python3 - <<'PY'
import pathlib
import re
import sys

TOKENS = [
    ("sorry",             r"\bsorry\b"),
    ("admit",             r"\badmit\b"),
    ("native_decide",     r"\bnative_decide\b"),
    ("bv_decide",         r"\bbv_decide\b"),
    ("Lean.ofReduceBool", r"\bLean\.ofReduceBool\b"),
    ("Lean.trustCompiler",r"\bLean\.trustCompiler\b"),
    ("Classical.choice",  r"\bClassical\.choice\b"),
]


def strip_comments(src: str) -> str:
    """Remove nested /- ... -/ blocks and -- line comments, keeping newlines."""
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if src.startswith("/-", i):
            depth += 1
            i += 2
            while i < n and depth:
                if src.startswith("/-", i):
                    depth += 1
                    i += 2
                elif src.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


files = sorted(pathlib.Path("Abras").glob("*.lean")) + [pathlib.Path("Abras.lean")]
bad = False
for path in files:
    code = strip_comments(path.read_text(encoding="utf-8"))
    for lineno, line in enumerate(code.splitlines(), 1):
        for name, pattern in TOKENS:
            if re.search(pattern, line):
                print(f"FORBIDDEN {name}: {path}:{lineno}: {line.strip()}")
                bad = True
if bad:
    print("result: FAIL (forbidden token in code)")
    sys.exit(1)
print(f"result: OK ({len(files)} files, no forbidden token outside comments)")
PY
then
  fail=1
fi

echo
echo "== 2/4  lake build =="
if timeout 600 lake build; then
  echo "result: OK (lake build exit 0)"
else
  echo "result: FAIL (lake build failed)"
  fail=1
fi

echo
echo "== 3/4  theorem coverage (sources vs EXPECTED registry) =="
if ! python3 - "$expected_file" "$probe" <<'PY'
import collections
import pathlib
import re
import sys

# The EXPECTED registry.  Every public theorem/lemma declared in the sources
# must appear here, and every name here must be a real declaration.  The
# #print axioms probe is generated from this list.
EXPECTED = [
    "Abras.BlackwellFp4.all_range",
    "Abras.BlackwellFp4.base13_gemm_identity",
    "Abras.BlackwellFp4.base13_product_identity",
    "Abras.BlackwellFp4.encodeD_mem",
    "Abras.BlackwellFp4.encodeD_reconstruct",
    "Abras.BlackwellFp4.encodeD_unique",
    "Abras.BlackwellFp4.fp8_product_identity",
    "Abras.BlackwellFp4.fp8_split_exists",
    "Abras.BlackwellFp4.isD_residue_injective",
    "Abras.BlackwellFp4.remToD_correct",
    "Abras.BlackwellFp4.remToD_mem",
    "Abras.BlackwellFp4.remToD_mem_getD",
    "Abras.BlackwellFp4.remToD_residues",
    "Abras.Burst3d.K_cube",
    "Abras.Burst3d.K_mul_w",
    "Abras.Burst3d.K_skew",
    "Abras.Burst3d.K_skew_all",
    "Abras.Burst3d.K_sq",
    "Abras.Burst3d.K_ww_zero",
    "Abras.Burst3d.R_as_addM",
    "Abras.Burst3d.R_gram_conditional",
    "Abras.Burst3d.R_mul_w",
    "Abras.Burst3d.R_sub_transpose",
    "Abras.Burst3d.R_zero",
    "Abras.Burst3d.delta_comm",
    "Abras.Burst3d.gram_scalar",
    "Abras.Burst3d.log_roundtrip",
    "Abras.Burst3d.log_roundtrip_w0",
    "Abras.Burst3d.log_roundtrip_w1",
    "Abras.Burst3d.log_roundtrip_w2",
    "Abras.Burst3d.mul_addM_addM",
    "Abras.Burst3d.mul_add_left",
    "Abras.Burst3d.mul_add_right",
    "Abras.Burst3d.mul_idM_idM",
    "Abras.Burst3d.mul_idM_left",
    "Abras.Burst3d.mul_idM_right",
    "Abras.Burst3d.mul_smul_left",
    "Abras.Burst3d.mul_smul_right",
    "Abras.Burst3d.mul_smul_smul",
    "Abras.Burst3d.nat3_cases",
    "Abras.Burst3d.transpose_R_as_addM",
    "Abras.Burst3d.ww_K_zero",
    "Abras.Burst3d.ww_ww",
    "Abras.Crt.M_eq",
    "Abras.Crt.M_lt_two128",
    "Abras.Crt.M_pos",
    "Abras.Crt.add_mod_right_cancel",
    "Abras.Crt.all_range",
    "Abras.Crt.cross_dvd_check",
    "Abras.Crt.cross_dvd_of_ne",
    "Abras.Crt.crtTerm_mod",
    "Abras.Crt.crtX_spec",
    "Abras.Crt.crt_exists",
    "Abras.Crt.crt_unique",
    "Abras.Crt.crt_unique_le",
    "Abras.Crt.dvd_sub_of_mod_eq",
    "Abras.Crt.foldl_add_congr",
    "Abras.Crt.foldl_add_mod",
    "Abras.Crt.foldl_coprime",
    "Abras.Crt.foldl_mul_dvd",
    "Abras.Crt.foldl_mul_eq",
    "Abras.Crt.foldl_range_ite",
    "Abras.Crt.getD_eq_getElem",
    "Abras.Crt.inv_check",
    "Abras.Crt.inv_check_of_lt",
    "Abras.Crt.mAt_dvd_M_check",
    "Abras.Crt.mAt_dvd_M_of_lt",
    "Abras.Crt.mAt_eq_getElem",
    "Abras.Crt.mAt_mem",
    "Abras.Crt.mAt_pos_check",
    "Abras.Crt.mAt_pos_of_lt",
    "Abras.Crt.moduli_length",
    "Abras.Crt.moduli_pairwise",
    "Abras.Dng.base4_field0",
    "Abras.Dng.base4_field1",
    "Abras.Dng.base4_field2",
    "Abras.Dng.base4_field3",
    "Abras.Dng.div4_mul4_add_mod4",
    "Abras.Dng.drop_of_length_eq",
    "Abras.Dng.drop_padRow",
    "Abras.Dng.pack16_be_byte_bounds",
    "Abras.Dng.pack16_be_roundtrip",
    "Abras.Dng.pack16_be_roundtrip_unbounded",
    "Abras.Dng.pack16_le_byte_bounds",
    "Abras.Dng.pack16_le_roundtrip",
    "Abras.Dng.pack16_le_roundtrip_unbounded",
    "Abras.Dng.packFrame_eq_flatMap",
    "Abras.Dng.packFrame_length",
    "Abras.Dng.packGroup_length",
    "Abras.Dng.packRow_eq_flatMap",
    "Abras.Dng.packRow_length",
    "Abras.Dng.padRow_length",
    "Abras.Dng.raw10_frame_byte_bounds",
    "Abras.Dng.raw10_frame_roundtrip",
    "Abras.Dng.raw10_group_byte_bounds",
    "Abras.Dng.raw10_group_bytes_of_bounds",
    "Abras.Dng.raw10_group_layout",
    "Abras.Dng.raw10_group_lsb_fields",
    "Abras.Dng.raw10_group_roundtrip",
    "Abras.Dng.raw10_group_roundtrip_append",
    "Abras.Dng.raw10_group_unpack_bounds",
    "Abras.Dng.raw10_row_byte_bounds",
    "Abras.Dng.raw10_row_roundtrip",
    "Abras.Dng.raw10_row_roundtrip_unbounded",
    "Abras.Dng.raw10_unpack_ignores_padding",
    "Abras.Dng.take_of_length_eq",
    "Abras.Dng.take_packRow",
    "Abras.Dng.unpack16_be_bounds",
    "Abras.Dng.unpack16_le_bounds",
    "Abras.Dng.unpackGroup_cons",
    "Abras.Dng.unpackGroup_packed",
    "Abras.Fdn.fdn_gram",
    "Abras.Fdn.hadamard_gram",
    "Abras.Fdn.hadamard_transpose_mul",
    "Abras.Fdn.householder_gram",
    "Abras.Fdn.householder_symmetric",
    "Abras.Fdn.vRaw_norm_sq",
    "Abras.Goldilocks.K_eq",
    "Abras.Goldilocks.P_eq",
    "Abras.Goldilocks.P_gt_two63",
    "Abras.Goldilocks.P_lt_two128",
    "Abras.Goldilocks.P_lt_two64",
    "Abras.Goldilocks.P_pos",
    "Abras.Goldilocks.butterfly_inverse_fst",
    "Abras.Goldilocks.butterfly_inverse_snd",
    "Abras.Goldilocks.butterfly_inverse_snd_aux",
    "Abras.Goldilocks.fieldToI128_i64ToField",
    "Abras.Goldilocks.fieldToI128_range",
    "Abras.Goldilocks.hiAllOf_lt",
    "Abras.Goldilocks.hiOf_lt",
    "Abras.Goldilocks.i64ToField_lt",
    "Abras.Goldilocks.inv2_lt",
    "Abras.Goldilocks.inv2_mul_two",
    "Abras.Goldilocks.key_aux",
    "Abras.Goldilocks.loOf_lt",
    "Abras.Goldilocks.meq_mod",
    "Abras.Goldilocks.midOf_lt",
    "Abras.Goldilocks.mid_mul_K_lt",
    "Abras.Goldilocks.modAdd_lt",
    "Abras.Goldilocks.modAdd_spec",
    "Abras.Goldilocks.modMul_lt",
    "Abras.Goldilocks.modMul_one",
    "Abras.Goldilocks.modMul_spec",
    "Abras.Goldilocks.modSub_lt",
    "Abras.Goldilocks.modSub_spec",
    "Abras.Goldilocks.mul_lt_two128",
    "Abras.Goldilocks.ntt2_roundtrip",
    "Abras.Goldilocks.reduce128_spec",
    "Abras.Goldilocks.reduce_key_identity",
    "Abras.Goldilocks.resOf_lt",
    "Abras.Goldilocks.resOf_meq_s",
    "Abras.Goldilocks.sOf_lt",
    "Abras.Goldilocks.sOf_meq",
    "Abras.Goldilocks.sOf_mod",
    "Abras.Goldilocks.tOf_lt",
    "Abras.Goldilocks.two128_eq",
    "Abras.Goldilocks.two64_eq",
    "Abras.Goldilocks.two96_eq",
    "Abras.Goldilocks.two_mul_inv2_mod",
    "Abras.Hoa.LegEq.mul_ofNat_divNat",
    "Abras.Hoa.fact_table",
    "Abras.Hoa.frac_at_minus_one_num",
    "Abras.Hoa.frac_at_one_num",
    "Abras.Hoa.hoa_acn_index_inj",
    "Abras.Hoa.hoa_acn_index_injective",
    "Abras.Hoa.hoa_acn_index_range",
    "Abras.Hoa.hoa_acn_index_range_mem",
    "Abras.Hoa.hoa_acn_pairs_length",
    "Abras.Hoa.hoa_channel_count",
    "Abras.Hoa.hoa_order7_channels",
    "Abras.Hoa.int_mul_two",
    "Abras.Hoa.int_sub_mul",
    "Abras.Hoa.legLoop_at_minus_one",
    "Abras.Hoa.legLoop_at_one",
    "Abras.Hoa.legLoop_recurrence",
    "Abras.Hoa.legLoop_recurrence_fails_at_two",
    "Abras.Hoa.legLoop_recurrence_iff",
    "Abras.Hoa.legLoop_succ_succ",
    "Abras.Hoa.legLoop_two_two",
    "Abras.Hoa.leg_succ_succ",
    "Abras.Hoa.legendre_at_minus_one",
    "Abras.Hoa.legendre_at_one",
    "Abras.Hoa.legendre_recurrence",
    "Abras.Hoa.neg_one_pow_succ",
    "Abras.Hoa.neg_one_pow_succ_succ",
    "Abras.Hoa.taper_energy_identity",
    "Abras.Hoa.taper_foldl_scaled",
    "Abras.Hoa.taper_scaled_energy",
    "Abras.Hoa.taper_unit_energy_eq",
    "Abras.Kulisch.Acc.add_exact",
    "Abras.Kulisch.Acc.add_neg_length",
    "Abras.Kulisch.Acc.add_pos_length",
    "Abras.Kulisch.B_eq",
    "Abras.Kulisch.B_pos",
    "Abras.Kulisch.bitpos_range",
    "Abras.Kulisch.fp64_term_fits",
    "Abras.Kulisch.kulisch_single_add_exact",
    "Abras.Kulisch.length_addAt",
    "Abras.Kulisch.length_addCarry",
    "Abras.Kulisch.length_zeros",
    "Abras.Kulisch.limbVal_addAt",
    "Abras.Kulisch.limbVal_addCarry",
    "Abras.Kulisch.limbVal_zeros",
    "Abras.Kulisch.scaled_mant",
    "Abras.Limiter.adaa2_delta_passband",
    "Abras.Limiter.adaa2_div_guard",
    "Abras.Limiter.adaa2_div_guard_cur",
    "Abras.Limiter.adaa2_div_guard_prev",
    "Abras.Limiter.adaa2_passband",
    "Abras.Limiter.adaa2_passband_delta_zero",
    "Abras.Limiter.ceiling_in_range",
    "Abras.Limiter.gain_bounds",
    "Abras.Limiter.gain_full_weight",
    "Abras.Limiter.gain_num_le",
    "Abras.Limiter.gain_zero_weight",
    "Abras.Limiter.iabs_nonneg",
    "Abras.Limiter.iabs_zero",
    "Abras.Limiter.limiter_output_bound",
    "Abras.Limiter.limiter_output_cross",
    "Abras.MEq.add",
    "Abras.MEq.mul",
    "Abras.Stn.fuzzy_masks_unity",
    "Abras.Stn.fuzzy_masks_zero_denom",
    "Abras.Stn.maskTriple_sum",
    "Abras.Stn.noiseTriple_sum",
    "Abras.Stn.stn_masks_nonneg_residual",
    "Abras.Stn.stn_masks_unity",
    "Abras.Stn.stn_masks_unity_full",
    "Abras.Upmix.ambient_rescale_conservation",
    "Abras.Upmix.conj_conj",
    "Abras.Upmix.conj_mul",
    "Abras.Upmix.conj_neg",
    "Abras.Upmix.cross_eq",
    "Abras.Upmix.cross_neg",
    "Abras.Upmix.dot_eq_re_mul_conj",
    "Abras.Upmix.dot_neg_left",
    "Abras.Upmix.mul_assoc",
    "Abras.Upmix.mul_comm",
    "Abras.Upmix.mul_neg_left",
    "Abras.Upmix.normSq_add",
    "Abras.Upmix.normSq_conj",
    "Abras.Upmix.normSq_conj_mul",
    "Abras.Upmix.normSq_mul",
    "Abras.Upmix.normSq_neg",
    "Abras.Upmix.normSq_neg_mul",
    "Abras.Upmix.normSq_rotMinus",
    "Abras.Upmix.normSq_rotPlus",
    "Abras.Upmix.normSq_scale",
    "Abras.Upmix.parseval_specific",
    "Abras.Upmix.parseval_unit",
    "Abras.Upmix.primary_energy",
    "Abras.Upmix.rescale_energy",
    "Abras.Upmix.v2_ip_zero",
    "Abras.Upmix.v2_norm",
    "Abras.Upmix.zero_branch_energy",
    "Abras.cancel_add_mod",
    "Abras.meq_refl",
    "Abras.meq_symm",
    "Abras.meq_trans",
    "Abras.mod_add_mul_left",
    "Abras.mod_add_mul_right",
    "Abras.mod_add_mul_right'",
    "Abras.mod_add_self_left",
    "Abras.mod_add_self_right",
    "Abras.mul_lt_mul_left_of_pos",
    "Abras.two_pow_lt_two_pow",
]


def strip_comments(src: str) -> str:
    """Remove nested /- ... -/ blocks and -- line comments, keeping newlines."""
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if src.startswith("/-", i):
            depth += 1
            i += 2
            while i < n and depth:
                if src.startswith("/-", i):
                    depth += 1
                    i += 2
                elif src.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)*(theorem|lemma)\s+(\S+)")
NS = re.compile(r"^namespace\s+(\S+)\s*$")
SEC = re.compile(r"^section(?:\s+(\S+))?\s*$")
END = re.compile(r"^end(?:\s+(\S+))?\s*$")

files = sorted(pathlib.Path("Abras").glob("*.lean"))
umbrella = pathlib.Path("Abras.lean")
if umbrella.exists():
    files.append(umbrella)

found = []
for path in files:
    stack = []  # (kind, name); kind is "ns" or "sec"
    code = strip_comments(path.read_text(encoding="utf-8"))
    for line in code.splitlines():
        m = NS.match(line)
        if m:
            stack.append(("ns", m.group(1)))
            continue
        m = SEC.match(line)
        if m:
            stack.append(("sec", m.group(1)))
            continue
        m = END.match(line)
        if m:
            name = m.group(1)
            if not stack:
                continue
            if name is None or stack[-1][1] == name:
                stack.pop()
            continue
        m = DECL.match(line)
        if m:
            ns = [n for kind, n in stack if kind == "ns" and n]
            found.append(".".join(ns + [m.group(2)]))

found_set = set(found)
expected_set = set(EXPECTED)
dups_found = sorted(n for n, c in collections.Counter(found).items() if c > 1)
dups_expected = sorted(n for n, c in collections.Counter(EXPECTED).items() if c > 1)
missing = sorted(found_set - expected_set)
stale = sorted(expected_set - found_set)

bad = False
if dups_found:
    print("DUPLICATE declaration(s) in the sources:")
    for n in dups_found:
        print("  " + n)
    bad = True
if dups_expected:
    print("DUPLICATE EXPECTED entr(ies):")
    for n in dups_expected:
        print("  " + n)
    bad = True
if missing:
    print("UNCOVERED theorem(s) declared in the sources but absent from EXPECTED:")
    for n in missing:
        print("  " + n)
    bad = True
if stale:
    print("STALE EXPECTED name(s) with no declaration in the sources:")
    for n in stale:
        print("  " + n)
    bad = True
if bad:
    print("result: FAIL (coverage gap)")
    sys.exit(1)

expected_sorted = sorted(expected_set)
pathlib.Path(sys.argv[1]).write_text("\n".join(expected_sorted) + "\n", encoding="utf-8")
probe = ["import Abras", ""]
probe += [f"#print axioms {n}" for n in expected_sorted]
pathlib.Path(sys.argv[2]).write_text("\n".join(probe) + "\n", encoding="utf-8")
print(f"result: OK ({len(expected_sorted)} public theorem(s); sources match EXPECTED exactly)")
PY
then
  fail=1
fi

echo
echo "== 4/4  #print axioms for every EXPECTED theorem =="
if [ "$fail" -ne 0 ]; then
  echo "result: SKIPPED (an earlier check failed)"
else
  if ! timeout 300 lake env lean "$probe" > "$out" 2>&1; then
    cat "$out"
    echo "result: FAIL (axiom probe did not elaborate)"
    fail=1
  else
    if ! python3 - "$out" "$expected_file" <<'PY'
import re
import sys

with open(sys.argv[2], encoding="utf-8") as fh:
    expected = [ln.strip() for ln in fh if ln.strip()]
expected_set = set(expected)

FORBIDDEN = {"Classical.choice", "sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}
ALLOWED = {"propext", "Quot.sound"}

# Greedy name group: theorem names may themselves contain an apostrophe
# (`mod_add_mul_right'`), which Lean prints as `'...'' depends on axioms: ...`.
line_re = re.compile(
    r"^'(.*)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$"
)

seen = {}
bad_lines = []
dups = []
with open(sys.argv[1], encoding="utf-8") as fh:
    for raw in fh:
        line = raw.strip()
        if not line:
            continue
        m = line_re.match(line)
        if not m:
            bad_lines.append(line)
            continue
        name = m.group(1)
        if name in seen:
            dups.append(name)
        ax = m.group(2)
        axioms = [] if ax is None else [a.strip() for a in ax.split(",") if a.strip()]
        seen[name] = axioms
        print(line)

bad = False
if bad_lines:
    print("UNEXPECTED audit output:")
    for line in bad_lines:
        print("  " + line)
    bad = True
if dups:
    print("DUPLICATE audit line(s): " + ", ".join(sorted(set(dups))))
    bad = True
missing = [n for n in expected if n not in seen]
unexpected = sorted(set(seen) - expected_set)
if missing:
    print("MISSING axiom lines for: " + ", ".join(missing))
    bad = True
if unexpected:
    print("UNEXPECTED audited theorem(s): " + ", ".join(unexpected))
    bad = True
for name, axioms in seen.items():
    for ax in axioms:
        if ax in FORBIDDEN:
            print(f"FORBIDDEN axiom {ax} on {name}")
            bad = True
        elif ax not in ALLOWED:
            print(f"UNEXPECTED axiom {ax} on {name}")
            bad = True

if bad:
    print("result: FAIL (axiom check)")
    sys.exit(1)
all_ax = sorted({a for xs in seen.values() for a in xs})
print(f"result: OK ({len(seen)} theorem(s) checked; "
      f"axioms limited to {all_ax or ['none']})")
PY
    then
      fail=1
    fi
  fi
fi

echo
if [ "$fail" -eq 0 ]; then
  echo "PURITY GATE: PASS"
else
  echo "PURITY GATE: FAIL"
fi
exit "$fail"
