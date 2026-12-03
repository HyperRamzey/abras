#!/usr/bin/env python3
"""Generate the deterministic ABRAS Plus golden input fixtures.

Both fixtures are reproducible from this file alone: a fixed integer LCG maps
into [-0.25, 0.25) with no libm, no RNG, no clock and no platform-dependent
rounding, so the samples are bit-identical on every platform and Python build.
Every channel uses its own seed; the seeds are part of the golden contract and
must not change without re-capturing the baseline with `scripts/plus-golden.sh
--capture`.

The fixtures are:
  input_stereo.wav  2 ch, mask 0x3,  48 kHz, 12000 frames (0.25 s), f32
  input_7_1.wav     8 ch, mask 0x63F (FL FR FC LFE BL BR SL SR), same shape

Usage: python3 -I plus_golden_inputs.py <out-dir>
"""
import os
import struct
import sys

RATE = 48000
FRAMES = 12000  # 0.25 s
AMPLITUDE = 0.25

KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = bytes.fromhex("0300000000001000800000aa00389b71")
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

STEREO_SEEDS = (0x5EED_0001, 0x5EED_0002)
SEVEN_ONE_SEEDS = tuple(0x5EED_0010 + ch for ch in range(8))


def lcg_samples(seed: int, count: int) -> list[float]:
    x = seed & 0xFFFFFFFF
    out = []
    for _ in range(count):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out.append((x / 2147483648.0 - 1.0) * AMPLITUDE)
    return out


def write_float_wav(path: str, channels: int, mask: int,
                    per_channel: list[list[float]]) -> None:
    assert len(per_channel) == channels
    assert all(len(ch) == FRAMES for ch in per_channel)
    block_align = channels * 4
    fmt = struct.pack(
        "<HHIIHHHHI",
        WAVE_FORMAT_EXTENSIBLE,
        channels,
        RATE,
        RATE * block_align,
        block_align,
        32,
        22,
        32,
        mask,
    ) + KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
    assert len(fmt) == 40, len(fmt)
    interleaved = [0.0] * (FRAMES * channels)
    for c, samples in enumerate(per_channel):
        interleaved[c::channels] = samples
    data = struct.pack("<%df" % len(interleaved), *interleaved)
    fact = struct.pack("<I", FRAMES)
    chunks = (
        b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", len(fact)) + fact
        + b"data" + struct.pack("<I", len(data)) + data
    )
    riff = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    with open(path, "wb") as f:
        f.write(riff)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: plus_golden_inputs.py <out-dir>", file=sys.stderr)
        return 2
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    stereo = [lcg_samples(seed, FRAMES) for seed in STEREO_SEEDS]
    write_float_wav(os.path.join(out_dir, "input_stereo.wav"), 2, 0x3, stereo)

    seven_one = [lcg_samples(seed, FRAMES) for seed in SEVEN_ONE_SEEDS]
    write_float_wav(os.path.join(out_dir, "input_7_1.wav"), 8, 0x63F, seven_one)

    for name in ("input_stereo.wav", "input_7_1.wav"):
        print(os.path.join(out_dir, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
