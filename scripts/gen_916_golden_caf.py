#!/usr/bin/env python3
"""Generate the deterministic 16-channel BS.2051 9.1.6 e2e fixture.

The original orender 16-ch CAF (`/tmp/abras-916-test/sample.916.caf`) was lost
with a reboot and is not recoverable: the installed orender 0.7.0 has no signal
generator (`render`, `generate-vbap`, `check-bridges` only), and the Omniphony
repository ships exactly one demo asset, `omniphony-renderer/assets/demo/
spatial-demo.wav` (12-ch 7.1.4, 2.5 s) — not a 16-ch 9.1.6 source. This script
regenerates an equivalent host fixture deterministically.

The signal is integer/LCG based on purpose: no libm, no clock, no RNG state, so
the CAF bytes are bit-identical on every platform and Python version. The
content is a per-channel impulse train (distinct period and offset, so any
channel swap changes the multichannel data) plus a per-channel LCG noise floor
at 2^-10 amplitude.

Channel order (the yaml order, matching mask 0x3ed63f / 4118079):

    FL FR FC LFE FWL FWR SL SR BL BR TFL TFR TSL TSR TBL TBR

Usage:
    python3 scripts/gen_916_golden_caf.py                  # default host path
    python3 scripts/gen_916_golden_caf.py --out PATH
    python3 scripts/gen_916_golden_caf.py --frames 48000   # 1.0 s

The pinned digest lives in
`crates/abras-cli/tests/fixtures/e2e-916-golden.sha256`; the test that consumes
it is `crates/abras-cli/tests/e2e_916_golden.rs`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

RATE = 48_000
CHANNELS = 16
DEFAULT_FRAMES = 96_000  # 2.0 s
DEFAULT_OUT = (
    Path(os.environ.get("HOME", "~")).expanduser()
    / ".cache/abras-papers/validation/9.1.6/sample.916.caf"
)

# Per-channel impulse amplitude. LFE is present but quieter, as a real bed.
AMPLITUDE = [0.30] * CHANNELS
AMPLITUDE[3] = 0.10  # LFE


def lcg_noise(channel: int, frames: int) -> list[float]:
    """A per-channel uniform noise floor, exact IEEE double arithmetic."""
    state = (0x9E37_79B9 ^ (channel * 0x85EB_CA6B)) & 0xFFFF_FFFF
    out = [0.0] * frames
    for n in range(frames):
        state = (state * 1_664_525 + 1_013_904_223) & 0xFFFF_FFFF
        # 24-bit uniform in [0, 1), then centred and scaled by 2^-10.
        out[n] = ((state >> 8) / 16_777_216.0 - 0.5) * (2.0**-10)
    return out


def channel_signal(channel: int, frames: int) -> list[float]:
    period = 97 + 8 * channel
    offset = (5 * channel) % period
    amplitude = AMPLITUDE[channel]
    noise = lcg_noise(channel, frames)
    out = [0.0] * frames
    for n in range(frames):
        impulse = amplitude if n % period == offset else 0.0
        out[n] = impulse + noise[n]
    return out


def write_caf(path: Path, frames: int) -> str:
    """Write a CAF v1 LPCM f32 file; return its SHA-256 hex digest."""
    channels = [channel_signal(c, frames) for c in range(CHANNELS)]

    payload = bytearray(frames * CHANNELS * 4)
    view = memoryview(payload)
    for n in range(frames):
        base = n * CHANNELS * 4
        for c in range(CHANNELS):
            struct.pack_into("<f", view, base + c * 4, channels[c][n])

    header = bytearray()
    header += b"caff"
    header += struct.pack(">HH", 1, 0)  # version 1, flags 0
    header += b"desc"
    header += struct.pack(">q", 32)
    header += struct.pack(">d", float(RATE))
    header += b"lpcm"
    # 0x1 = kCAFLinearPCMFormatFlagIsFloat, 0x2 = IsLittleEndian. CAF LPCM is
    # big-endian by default, so the little-endian flag is mandatory here.
    header += struct.pack(">I", 0x3)
    header += struct.pack(">I", CHANNELS * 4)  # bytes per packet (= per frame)
    header += struct.pack(">I", 1)  # frames per packet
    header += struct.pack(">I", CHANNELS)
    header += struct.pack(">I", 32)  # bits per channel
    header += b"data"
    header += struct.pack(">q", len(payload))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(payload)
    return hashlib.sha256(bytes(header) + bytes(payload)).hexdigest()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    args = parser.parse_args(argv)

    if args.frames <= 0:
        parser.error("--frames must be positive")
    digest = write_caf(args.out, args.frames)
    size = args.out.stat().st_size
    print(f"path    {args.out}")
    print(f"sha256  {digest}")
    print(f"bytes   {size}")
    print(
        f"format  {CHANNELS} ch, {RATE} Hz, f32le, {args.frames} frames "
        f"({args.frames / RATE:.3f} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
