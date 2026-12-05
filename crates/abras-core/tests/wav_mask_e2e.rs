//! End-to-end WAV mask contract for the bridge beds.
//!
//! Premise: the only renderer mode is Plus (binaural), so
//! `pipeline::render_file` always emits a stereo destination. The multichannel
//! file that carries a `dwChannelMask` is the bed `WavWriter` output itself, so
//! the end-to-end contract has two halves:
//!
//! 1. The bed header the CLI writes is exactly what external readers see:
//!    `read_info` reports the declared mask, and ffprobe names the layout the
//!    mask implies. The 7.1.4 bed declares `0x2d63f` (ascending) and must probe
//!    as `7.1.4`; the exact BS.2051 9.1.6 bed declares `Some(0)` (its yaml order
//!    is not ascending) and must probe as unknown, never as a count-based
//!    layout guess.
//! 2. The rendered stereo destination must not inherit the bed's mask: it is a
//!    classic 2-channel file with no mask field (`None`).
//!
//! `ABRAS_SABOTAGE_E2E_BED_MASK=1` writes the two beds with swapped masks
//! (`0` for 7.1.4, the non-ascending `0x3ed63f` for the exact bed), so the
//! read/probe assertions go red.
//!
//! ffmpeg is required to render; `ABRAS_REQUIRE_FFMPEG_TESTS=1` turns a missing
//! toolchain into a failure instead of a skip (the core render-test contract).

use abras_core::mask::{Slot, Speaker};
use abras_core::pcm::BitDepth;
use abras_core::probe::{self, probe_audio};
use abras_core::stages::{OrderV2, OutFormat, RenderCfg};
use abras_core::wav::{WavWriter, read_info};
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("abras-wav-mask-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Affirmative-only, matching the workspace's sabotage convention.
fn bed_mask_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_E2E_BED_MASK").ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Write a 32-bit float bed with the mask `BedWavSink` writes, interleaved with
/// per-channel values that differ (so a plane swap would be visible).
fn write_bed(path: &Path, channels: u16, mask: Option<u32>, frames: usize) {
    let mut w =
        WavWriter::create(path, 48_000, channels, 32, true, mask).expect("create the bed WAV");
    let mut pcm = Vec::with_capacity(frames * usize::from(channels) * 4);
    for frame in 0..frames {
        for ch in 0..usize::from(channels) {
            let value = ((frame + ch) % 61) as f32 / 61.0 - 0.5;
            pcm.extend_from_slice(&value.to_le_bytes());
        }
    }
    w.write(&pcm).expect("write the bed samples");
    w.finish().expect("finish the bed WAV");
}

fn order_from_slots(slots: &[usize]) -> Vec<Speaker> {
    slots
        .iter()
        .map(|&slot| Slot::ALL_22[slot].speaker())
        .collect()
}

/// Render `src` to `dst` exactly as `bridge_render_one` does: the bed's own
/// order is passed as `order_v2`, never inferred from the WAV mask.
fn render(src: &Path, dst: &Path, order: Vec<Speaker>) {
    let tools = probe::Tools::discover();
    let caps = probe::probe_caps(&tools);
    let mut cfg = RenderCfg::with_defaults();
    cfg.out.format = OutFormat::Wav;
    cfg.out.depth = BitDepth::F32;
    cfg.limiter.enable = false;
    cfg.order_v2 = Some(OrderV2::new(order));
    let opts = abras_core::pipeline::RenderOpts::new(&tools, &caps);
    abras_core::pipeline::render_file(src, dst, &cfg, &opts)
        .expect("render the bed through ffmpeg");
}

#[test]
fn bridge_bed_masks_are_what_ffprobe_and_read_info_see() {
    let tools = probe::Tools::discover();
    if !tools.is_usable() {
        if matches!(
            std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
            Ok("1") | Ok("true")
        ) {
            panic!(
                "ffmpeg is required but Tools::discover found none ({})",
                tools.describe()
            );
        }
        eprintln!(
            "skipping: no ffmpeg on PATH ({}); set ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this a failure",
            tools.describe()
        );
        return;
    }

    // 7.1.4: slots [0,1,2,3,4,5,9,10,12,14,15,17] -> 0x2d63f, ascending.
    // Exact BS.2051 9.1.6: slots [0,1,2,3,18,19,9,10,4,5,12,14,20,21,15,17],
    // non-ascending, so its bed header is Some(0).
    let slots_714 = [0usize, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17];
    let slots_916 = [0usize, 1, 2, 3, 18, 19, 9, 10, 4, 5, 12, 14, 20, 21, 15, 17];
    let (mask_714, mask_916) = if bed_mask_sabotage() {
        (Some(0), Some(0x3ed63f))
    } else {
        (Some(0x2d63f), Some(0))
    };

    let src_714 = tmp("714-src.wav");
    write_bed(&src_714, 12, mask_714, 4800);
    let (info, _) = read_info(&src_714).expect("parse the 7.1.4 bed");
    assert_eq!(info.channels, 12);
    assert_eq!(
        info.mask,
        Some(0x2d63f),
        "the 7.1.4 bed header must declare the ascending mask"
    );
    let probed = probe_audio(&tools, &src_714, 0).expect("probe the 7.1.4 bed");
    eprintln!(
        "MEASURED 7.1.4 bed: mask={:?} ffprobe_layout={:?}",
        info.mask, probed.layout
    );
    assert_eq!(probed.channels, 12);
    assert_eq!(
        probed.layout.as_deref(),
        Some("7.1.4"),
        "ffprobe must resolve the declared mask to the 7.1.4 layout"
    );

    let src_916 = tmp("916-src.wav");
    write_bed(&src_916, 16, mask_916, 4800);
    let (info, _) = read_info(&src_916).expect("parse the exact 9.1.6 bed");
    assert_eq!(info.channels, 16);
    assert_eq!(
        info.mask,
        Some(0),
        "the non-ascending exact 9.1.6 bed must declare no mask"
    );
    let probed = probe_audio(&tools, &src_916, 0).expect("probe the exact 9.1.6 bed");
    eprintln!(
        "MEASURED 9.1.6 bed: mask={:?} ffprobe_layout={:?}",
        info.mask, probed.layout
    );
    assert_eq!(probed.channels, 16);
    assert_eq!(
        probed.layout, None,
        "a zero mask must probe as unknown, not as a count-based layout"
    );

    // The ordinary render of each bed is a stereo binaural file: the multichannel
    // mask must not survive onto a 2-channel destination.
    let dst_714 = tmp("714-dst.wav");
    render(&src_714, &dst_714, order_from_slots(&slots_714));
    let (info, _) = read_info(&dst_714).expect("parse the 7.1.4 render");
    eprintln!(
        "MEASURED 7.1.4 dst: channels={} bits={} float={} mask={:?}",
        info.channels, info.bits, info.float, info.mask
    );
    assert_eq!(
        (info.channels, info.bits, info.float),
        (2, 32, true),
        "the Plus renderer emits a 32-bit float stereo destination"
    );
    assert_eq!(
        info.mask, None,
        "the stereo destination must not inherit the bed's 12-channel mask"
    );

    let dst_916 = tmp("916-dst.wav");
    render(&src_916, &dst_916, order_from_slots(&slots_916));
    let (info, _) = read_info(&dst_916).expect("parse the exact 9.1.6 render");
    eprintln!(
        "MEASURED 9.1.6 dst: channels={} bits={} float={} mask={:?}",
        info.channels, info.bits, info.float, info.mask
    );
    assert_eq!((info.channels, info.bits, info.float), (2, 32, true));
    assert_eq!(
        info.mask, None,
        "the stereo destination must not carry a zero-or-WFX mask either"
    );

    std::fs::remove_file(&src_714).ok();
    std::fs::remove_file(&src_916).ok();
    std::fs::remove_file(&dst_714).ok();
    std::fs::remove_file(&dst_916).ok();
}
