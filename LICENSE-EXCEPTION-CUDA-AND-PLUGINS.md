# Additional permissions under GNU AGPL version 3, section 7

This file states additional permissions under section 7 of the GNU Affero
General Public License, version 3. It is incorporated by reference into
`LICENSE` and is also distributed as this separate file for clarity.

ABRAS is licensed under the GNU Affero General Public License, version 3
(AGPL-3.0-only). As additional permissions under section 7 of that license,
and subject to the limitations below:

## 1. NVIDIA CUDA Toolkit

You may compile, link, and distribute ABRAS (including `abras-cuda` and its
kernels) against the NVIDIA CUDA Toolkit, and distribute the resulting
binaries, without the NVIDIA CUDA Toolkit or its components being treated as
part of the covered work or as subject to the AGPL, provided that:

- you do not redistribute NVIDIA CUDA Toolkit components themselves except as
  NVIDIA's own license permits;
- you comply with NVIDIA's license terms for the toolkit; and
- the ABRAS source remains available under the AGPL as the AGPL requires.

This permission covers the act of linking and the combined distribution of
ABRAS binaries with a user-installed CUDA runtime. It does not grant any
rights in the CUDA Toolkit.

## 2. DAW and plugin hosts

You may load ABRAS as a plugin into a third-party digital audio workstation or
other plugin host through the VST3, CLAP, or PipeWire boundary, and distribute
ABRAS in that form, without the host application being treated as a derivative
work of ABRAS or as subject to the AGPL solely because it loads or
communicates with the ABRAS plugin through that boundary.

This permission covers the plugin boundary only. It does not cover a
proprietary application or GUI that incorporates ABRAS code, links ABRAS
statically or through a private ABI, or bundles ABRAS as an integrated
component. Those uses remain subject to the AGPL, or require a commercial
license under `LICENSE-COMMERCIAL.md`.

## 3. Limitations

These additional permissions are limited to the acts stated above. They do
not:

- reduce, restrict, or replace any right granted by the AGPL, including the
  copyleft and source-availability obligations;
- grant rights to any third-party component listed in `NOTICE`;
- grant trademark rights;
- permit distribution of NVIDIA CUDA Toolkit components, Omniphony/harletty
  plugins, or dataset files under terms other than their own licenses.

If a use is not covered by this section, the AGPL applies in full.
