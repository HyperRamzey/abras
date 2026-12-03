# bridge_api — ABI declaration mirror

This crate is **not** a fork of, nor derived from the source of, Omniphony's
`bridge_api` crate. It is a declaration-only mirror of the published 0.6.0
application binary interface, written so the abras host can load the harletty
decoder bridges (`libharletty_{dolby,dts,iamf}_bridge.so`) that are installed
by the `harletty-bridge` package.

## Why the package name and version are `bridge_api` 0.6.0

`abi_stable` identifies a root module by the package name and version compiled
into it. A host whose declaration crate is named anything else is refused with
`mismatched package` before any layout check runs. The name and version are
therefore **ABI keys**, not a claim of authorship and not a fork: `publish =
false` keeps this crate out of any registry, and the directory is part of the
private abras workspace only.

## Provenance

- Upstream project: `https://github.com/mgth/Omniphony`
- Upstream commit reported by the installed 0.9.0 plugins:
  `353e135fa01e181bea36d83099a5951fd5c34180`
- Transcribed from the machine-generated ABI description:
  `omniphony-renderer/bridge_api/abi-baseline.txt` at that commit
  (SHA-256 `c17db6cc9e1164a6eabd6198244977bb84e4e8cd29f90797815d94d5a0523e7d`,
  717 lines)
- The baseline is vendored verbatim at
  [`abi-baseline.txt`](abi-baseline.txt) (same SHA-256, 717 lines, 21_703
  bytes); `tests/abi_layout.rs` pins its presence and anchor lines
- Upstream `bridge_api` version at that commit: `0.6.0`

The transcriber read only the generated baseline (type sizes, alignments,
field order, function signatures), not the GPL implementation source. No
decoder logic and no upstream comments are copied; the comments here describe
the host's use of each declaration.

## Licence

The declarations in this crate are AGPL-3.0-only, like the rest of abras. `abi_stable`
itself is MIT/Apache-2.0. The bridge libraries this crate describes are
GPL-3.0-or-later and are loaded at runtime from the system; they are not part
of abras.
