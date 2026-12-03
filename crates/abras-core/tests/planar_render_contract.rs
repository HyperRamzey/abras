//! Independent verification of the README's planar-render claims, written
//! against the public entry points only: `pipeline::render_file` with a
//! `SampleTap`, `upmix::Upmixer`, and `plus::Renderer`. Nothing here calls a
//! crate-internal test helper, and no source file is edited.
//!
//! Claims under test (README, "9.1.6 16-bed router / planar render path"):
//! 1. every upmix mode renders through the plus renderer, and the planar modes
//!    present the 7.1.4 (`0x2d63f`) and 9.1.6 (`0x3f6ff`) beds;
//! 2. the 9.1.6 wide-pan send reaches `FLC`/`FRC` and the plus renderer renders
//!    those slots;
//! 3. the legacy upmix path is `to_bits()`-identical on 20,000 frames + flush.
//!
//! Run:
//! `cargo test --release -p abras-core --test planar_render_contract -- --ignored --nocapture --test-threads=1`
//!
//! Each assertion has an env-gated sabotage that must turn its test red (the
//! default path is byte-identical, no source edit):
//! `ABRAS_SABOTAGE_PLANAR_MASK=1`, `ABRAS_SABOTAGE_WIDE_PAN=1`,
//! `ABRAS_SABOTAGE_FLC_MASK=1`, `ABRAS_SABOTAGE_LEGACY_MAP=1`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use abras_core::dsp::{CH_FLC, CH_FRC, MASK_7_1, MASK_7_1_4, MASK_9_1_6, SLOTS};
use abras_core::mask::Slot;
use abras_core::pipeline::{RenderOpts, Report, SampleTap, render_file};
use abras_core::plus::{PlusCfg, Renderer, RendererMode};
use abras_core::probe::{Tools, probe_caps};
use abras_core::stages::{OutFormat, RenderCfg};
use abras_core::upmix::{UpmixLayout, UpmixMode, Upmixer};

const SR: u32 = 48_000;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a run.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
fn sabotage(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

fn workdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("abras-planar-verify-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("temp workdir");
    d
}

/// One second of two uncorrelated tones: 440 Hz left, 997 Hz right. The side
/// content is what a wide-pan send needs to have anything to route.
fn tone_stereo_wav(path: &Path, seconds: f64) {
    let n = (SR as f64 * seconds) as usize;
    let mut pcm = vec![0u8; n * 2 * 4];
    for i in 0..n {
        let t = i as f64 / SR as f64;
        let l = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
        let r = 0.4 * (2.0 * std::f64::consts::PI * 997.0 * t).sin();
        for (c, v) in [l, r].into_iter().enumerate() {
            let q = (v * (1i64 << 31) as f64).clamp(-2147483648.0, 2147483647.0) as i32;
            let off = (i * 2 + c) * 4;
            pcm[off..off + 4].copy_from_slice(&q.to_le_bytes());
        }
    }
    abras_core::wav::write_pcm_s32(path, SR, 2, &pcm).expect("write stereo wav");
}

/// The public `SampleTap` sees exactly what the renderer is handed: `planar` is
/// the renderer input array, `l`/`r` the stereo output. Accumulating both makes
/// this a bed-mask probe and an output probe at once.
#[derive(Default)]
struct SlotProbe {
    energy: Mutex<[f64; SLOTS]>,
    present: Mutex<[bool; SLOTS]>,
    out_l: Mutex<Vec<f64>>,
    out_r: Mutex<Vec<f64>>,
}

impl SlotProbe {
    /// WFX mask of the slots the renderer was actually handed.
    fn mask(&self) -> u32 {
        let present = self.present.lock().expect("probe present");
        present
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p)
            .fold(0u32, |m, (s, _)| m | (1u32 << s))
    }

    fn present_count(&self) -> usize {
        self.present
            .lock()
            .expect("probe present")
            .iter()
            .filter(|&&p| p)
            .count()
    }

    fn present_slots(&self) -> Vec<usize> {
        let present = self.present.lock().expect("probe present");
        present
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p)
            .map(|(s, _)| s)
            .collect()
    }

    fn energy(&self) -> [f64; SLOTS] {
        *self.energy.lock().expect("probe energy")
    }

    fn output(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.out_l.lock().expect("probe out_l").clone(),
            self.out_r.lock().expect("probe out_r").clone(),
        )
    }
}

impl SampleTap for SlotProbe {
    fn tap(&self, planar: &[Option<&[f64]>; SLOTS], l: &[f64], r: &[f64], _n: usize) {
        {
            let mut energy = self.energy.lock().expect("probe energy");
            let mut present = self.present.lock().expect("probe present");
            for (s, slot) in planar.iter().enumerate() {
                if let Some(v) = slot {
                    present[s] = true;
                    energy[s] += v.iter().map(|x| x * x).sum::<f64>();
                }
            }
        }
        self.out_l.lock().expect("probe out_l").extend_from_slice(l);
        self.out_r.lock().expect("probe out_r").extend_from_slice(r);
    }
}

fn rms(l: &[f64], r: &[f64]) -> f64 {
    let n = l.len() + r.len();
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = l.iter().chain(r.iter()).map(|v| v * v).sum();
    (sum / n as f64).sqrt()
}

fn slot_rms(energy: &[f64; SLOTS], slot: Slot, frames: usize) -> f64 {
    if frames == 0 {
        return 0.0;
    }
    (energy[slot.index()] / frames as f64).sqrt()
}

fn render_with_tap(cfg: &RenderCfg, input: &Path, tag: &str) -> (Arc<SlotProbe>, Report) {
    let tools = Tools::discover();
    assert!(
        tools.is_usable(),
        "these measurements need ffmpeg on PATH (Tools::discover found none)"
    );
    let caps = probe_caps(&tools);
    let probe = Arc::new(SlotProbe::default());
    let mut opts = RenderOpts::new(&tools, &caps);
    opts.tap = Some(probe.clone());
    let dst = workdir(tag).join("render.out");
    let report = render_file(input, &dst, cfg, &opts).expect("planar render failed");
    assert!(!dst.exists(), "{tag}: OutFormat::Null wrote an output file");
    (probe, report)
}

#[test]
#[ignore = "release measurement: renders through ffmpeg, run with --ignored"]
fn every_upmix_mode_renders_the_claimed_bed_mask() {
    // Slot order is WFX bit order, which is the renderer slot order; assert it
    // once instead of trusting the crate comment.
    for (i, slot) in Slot::ALL_18.iter().enumerate() {
        assert_eq!(slot.index(), i, "slot order moved at {slot:?}");
    }

    let dir = workdir("masks");
    let wav = dir.join("stereo.wav");
    tone_stereo_wav(&wav, 1.0);

    let cases = [
        (
            "legacy-714",
            UpmixMode::Legacy,
            UpmixLayout::Surround714,
            MASK_7_1,
            8usize,
        ),
        (
            "legacy-916",
            UpmixMode::Legacy,
            UpmixLayout::Surround916,
            MASK_7_1,
            8usize,
        ),
        (
            "exact-714",
            UpmixMode::ExactItu,
            UpmixLayout::Surround714,
            MASK_7_1_4,
            12usize,
        ),
        (
            "exact-916",
            UpmixMode::ExactItu,
            UpmixLayout::Surround916,
            MASK_9_1_6,
            16usize,
        ),
        (
            "immersive-714",
            UpmixMode::Immersive3d,
            UpmixLayout::Surround714,
            MASK_7_1_4,
            12usize,
        ),
        (
            "immersive-916",
            UpmixMode::Immersive3d,
            UpmixLayout::Surround916,
            MASK_9_1_6,
            16usize,
        ),
    ];

    for (tag, mode, layout, want_mask, want_slots) in cases {
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.limiter.enable = false;
        cfg.unmask.enable = false;
        cfg.out.format = OutFormat::Null;
        cfg.upmix.enable = true;
        cfg.upmix.mode = mode;
        cfg.upmix.layout = layout;
        if sabotage("ABRAS_SABOTAGE_PLANAR_MASK") {
            // Pretend the upmix stage is not wired: the tap must then see the
            // raw stereo input, and the bed-mask assertion has to fail.
            cfg.upmix.enable = false;
        }
        let (probe, report) = render_with_tap(&cfg, &wav, tag);
        let got_mask = probe.mask();
        assert_eq!(
            got_mask,
            want_mask,
            "{tag}: renderer fed mask 0x{got_mask:05x}, want 0x{want_mask:05x} (slots {:?})",
            probe.present_slots()
        );
        assert_eq!(
            probe.present_count(),
            want_slots,
            "{tag}: {} slots presented, want {want_slots}",
            probe.present_count()
        );
        assert_eq!(
            got_mask.count_ones() as usize,
            want_slots,
            "{tag}: mask popcount and slot count disagree"
        );
        assert!(
            report.frames >= SR as u64,
            "{tag}: only {} output frames",
            report.frames
        );
        let (l, r) = probe.output();
        assert!(
            l.iter().chain(r.iter()).all(|v| v.is_finite()),
            "{tag}: non-finite output"
        );
        let out_rms = rms(&l, &r);
        assert!(
            out_rms > 1e-4,
            "{tag}: plus render is silent (rms {out_rms:e})"
        );
        println!(
            "{tag}: mode {mode:?} layout {layout:?} -> mask 0x{got_mask:05x} slots {want_slots} \
             frames {} out_rms {out_rms:.6e}",
            report.frames
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
#[ignore = "release measurement: renders through ffmpeg, run with --ignored"]
fn wide_pan_reaches_flc_frc_and_the_renderer_renders_them() {
    let dir = workdir("wide");
    let wav = dir.join("stereo.wav");
    tone_stereo_wav(&wav, 1.0);

    let render = |wide_pan: f64, tag: &str| {
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.limiter.enable = false;
        cfg.unmask.enable = false;
        cfg.out.format = OutFormat::Null;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Surround916;
        cfg.upmix.wide_pan = wide_pan;
        if sabotage("ABRAS_SABOTAGE_WIDE_PAN") && wide_pan > 0.0 {
            // The send that is supposed to move is disabled; FLC/FRC must go
            // silent and the reach assertion has to fail.
            cfg.upmix.wide_pan = 0.0;
        }
        render_with_tap(&cfg, &wav, tag)
    };

    let (narrow, narrow_report) = render(0.0, "wide-off");
    let (wide, wide_report) = render(0.6, "wide-on");

    for (tag, probe) in [("wide_pan=0.0", &narrow), ("wide_pan=0.6", &wide)] {
        assert_eq!(
            probe.mask(),
            MASK_9_1_6,
            "{tag}: 9.1.6 bed mask moved (slots {:?})",
            probe.present_slots()
        );
    }

    let frames = narrow_report.frames.min(wide_report.frames) as usize;
    let e_narrow = narrow.energy();
    let e_wide = wide.energy();
    let flc_narrow = slot_rms(&e_narrow, Slot::Flc, frames);
    let frc_narrow = slot_rms(&e_narrow, Slot::Frc, frames);
    let flc_wide = slot_rms(&e_wide, Slot::Flc, frames);
    let frc_wide = slot_rms(&e_wide, Slot::Frc, frames);
    let total_narrow: f64 = e_narrow.iter().sum::<f64>() / frames as f64;
    let total_wide: f64 = e_wide.iter().sum::<f64>() / frames as f64;

    println!(
        "wide-pan FLC rms {flc_narrow:.6e} -> {flc_wide:.6e}, FRC rms {frc_narrow:.6e} -> \
         {frc_wide:.6e} (bed energy {total_narrow:.6e} -> {total_wide:.6e}, {frames} frames)"
    );

    assert!(
        flc_narrow < 1e-9 * total_narrow.sqrt().max(1e-30),
        "wide_pan=0.0 must leave FLC silent (rms {flc_narrow:e})"
    );
    assert!(
        frc_narrow < 1e-9 * total_narrow.sqrt().max(1e-30),
        "wide_pan=0.0 must leave FRC silent (rms {frc_narrow:e})"
    );
    assert!(
        flc_wide > 1e-3,
        "wide_pan=0.6 did not reach FLC (rms {flc_wide:e})"
    );
    assert!(
        frc_wide > 1e-3,
        "wide_pan=0.6 did not reach FRC (rms {frc_wide:e})"
    );

    // The wide send must change what the renderer emits, not just the beds.
    let (narrow_l, narrow_r) = narrow.output();
    let (wide_l, wide_r) = wide.output();
    assert_eq!(narrow_l.len(), wide_l.len(), "render lengths diverged");
    let diff: Vec<f64> = narrow_l
        .iter()
        .zip(&wide_l)
        .chain(narrow_r.iter().zip(&wide_r))
        .map(|(a, b)| a - b)
        .collect();
    let diff_rms = (diff.iter().map(|v| v * v).sum::<f64>() / diff.len().max(1) as f64).sqrt();
    println!("wide-pan binaural difference rms {diff_rms:.6e}");
    assert!(
        diff_rms > 1e-4,
        "wide_pan changed nothing in the binaural output (diff rms {diff_rms:e})"
    );

    // Component proof: the plus renderer itself renders FLC and FRC, and its
    // mask decides that. A slot absent from the mask is ignored silently.
    let n = 4096usize;
    let tone: Vec<f64> = (0..n)
        .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / SR as f64).sin())
        .collect();
    let zero = vec![0.0f64; n];
    for (slot, bit) in [(Slot::Flc, CH_FLC), (Slot::Frc, CH_FRC)] {
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[slot.index()] = Some(&tone);
        let mask = if sabotage("ABRAS_SABOTAGE_FLC_MASK") {
            MASK_9_1_6 & !bit
        } else {
            MASK_9_1_6
        };
        let mut ren = Renderer::new(RendererMode::Plus, PlusCfg::default(), mask, SR);
        let mut l = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        ren.process(&refs, &mut l, &mut r, n);
        let single_rms = rms(&l, &r);
        println!("{slot:?}-only render (mask 0x{mask:05x}) rms {single_rms:.6e}");
        assert!(
            single_rms > 1e-4,
            "{slot:?} did not reach the plus renderer (rms {single_rms:e}, mask 0x{mask:05x})"
        );

        let mut refs_zero: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs_zero[slot.index()] = Some(&zero);
        let mut ren_zero = Renderer::new(RendererMode::Plus, PlusCfg::default(), mask, SR);
        let mut lz = vec![0.0f64; n];
        let mut rz = vec![0.0f64; n];
        ren_zero.process(&refs_zero, &mut lz, &mut rz, n);
        assert!(rms(&lz, &rz) < 1e-12, "{slot:?}: silence produced output");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
#[ignore = "release measurement: 20k frames through both upmix paths, run with --ignored"]
fn legacy_upmix_is_to_bits_identical_on_20k_frames_plus_flush() {
    let n = 20_000usize;
    let left: Vec<f64> = (0..n)
        .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / SR as f64).sin())
        .collect();
    let right: Vec<f64> = (0..n)
        .map(|i| 0.4 * (2.0 * std::f64::consts::PI * 997.0 * i as f64 / SR as f64).sin())
        .collect();

    let mut cfg = RenderCfg::with_defaults();
    cfg.upmix.enable = true;
    cfg.upmix.mode = UpmixMode::Legacy;
    let up_cfg = cfg.upmix.clone();

    let mut old_up = Upmixer::new(up_cfg.clone(), SR);
    let mut new_up = Upmixer::new(up_cfg, SR);
    assert_eq!(new_up.out_channels(), 8, "legacy engine must emit 7.1");

    let mut old_ren = Renderer::new(RendererMode::Plus, PlusCfg::default(), MASK_7_1, SR);
    let mut new_ren = Renderer::new(RendererMode::Plus, PlusCfg::default(), MASK_7_1, SR);

    let legacy_slots = [
        Slot::Fl,
        Slot::Fr,
        Slot::Fc,
        Slot::Lfe,
        Slot::Bl,
        Slot::Br,
        Slot::Sl,
        Slot::Sr,
    ];
    let mut new_slots: Vec<usize> = legacy_slots.iter().map(|s| s.index()).collect();
    if sabotage("ABRAS_SABOTAGE_LEGACY_MAP") {
        // Mis-route the new path's front pair; the to_bits comparison must fail.
        new_slots.swap(0, 1);
    }

    let mut old_l: Vec<f64> = Vec::new();
    let mut old_r: Vec<f64> = Vec::new();
    let mut new_l: Vec<f64> = Vec::new();
    let mut new_r: Vec<f64> = Vec::new();
    let chunks = [13usize, 1, 256, 997, 7, 1024];
    let mut pos = 0usize;
    let mut ci = 0usize;
    let mut old_beds: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
    let mut new_beds: Vec<Vec<f64>> = (0..8).map(|_| Vec::new()).collect();

    while pos < n {
        let step = chunks[ci % chunks.len()].min(n - pos);
        for v in &mut old_beds {
            v.clear();
        }
        for v in &mut new_beds {
            v.clear();
        }
        old_up.process(
            &left[pos..pos + step],
            &right[pos..pos + step],
            &mut old_beds,
        );
        new_up.process_planar(
            &left[pos..pos + step],
            &right[pos..pos + step],
            &mut new_beds,
        );
        let m = old_beds[0].len();
        assert_eq!(m, new_beds[0].len(), "engine latency diverged");
        if m > 0 {
            let mut refs_old: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ch, slot) in legacy_slots.iter().enumerate() {
                refs_old[slot.index()] = Some(&old_beds[ch][..m]);
            }
            let mut refs_new: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ch, &slot) in new_slots.iter().enumerate() {
                refs_new[slot] = Some(&new_beds[ch][..m]);
            }
            let mut bl = vec![0.0f64; m];
            let mut br = vec![0.0f64; m];
            old_ren.process(&refs_old, &mut bl, &mut br, m);
            old_l.extend_from_slice(&bl);
            old_r.extend_from_slice(&br);
            let mut cl = vec![0.0f64; m];
            let mut cr = vec![0.0f64; m];
            new_ren.process(&refs_new, &mut cl, &mut cr, m);
            new_l.extend_from_slice(&cl);
            new_r.extend_from_slice(&cr);
        }
        pos += step;
        ci += 1;
    }

    for v in &mut old_beds {
        v.clear();
    }
    for v in &mut new_beds {
        v.clear();
    }
    old_up.flush(&mut old_beds);
    new_up.flush_planar(&mut new_beds);
    let m = old_beds[0].len();
    assert_eq!(m, new_beds[0].len(), "flush latency diverged");
    if m > 0 {
        let mut refs_old: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        for (ch, slot) in legacy_slots.iter().enumerate() {
            refs_old[slot.index()] = Some(&old_beds[ch][..m]);
        }
        let mut refs_new: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        for (ch, &slot) in new_slots.iter().enumerate() {
            refs_new[slot] = Some(&new_beds[ch][..m]);
        }
        let mut bl = vec![0.0f64; m];
        let mut br = vec![0.0f64; m];
        old_ren.process(&refs_old, &mut bl, &mut br, m);
        old_l.extend_from_slice(&bl);
        old_r.extend_from_slice(&br);
        let mut cl = vec![0.0f64; m];
        let mut cr = vec![0.0f64; m];
        new_ren.process(&refs_new, &mut cl, &mut cr, m);
        new_l.extend_from_slice(&cl);
        new_r.extend_from_slice(&cr);
    }

    assert_eq!(old_l.len(), new_l.len(), "output lengths diverged");
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f64;
    for (a, b) in old_l.iter().zip(&new_l).chain(old_r.iter().zip(&new_r)) {
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            max_abs = max_abs.max((a - b).abs());
        }
    }
    println!(
        "legacy identity: {} left + {} right samples, {mismatches} to_bits mismatches, \
         max |diff| {max_abs:e}, flush tail {m} frames",
        old_l.len(),
        old_r.len()
    );
    assert_eq!(
        mismatches, 0,
        "legacy planar path differs from process(): {mismatches} samples"
    );
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the contract.
#[test]
fn sabotage_switches_require_an_explicit_affirmative() {
    for on in [Some("1"), Some("true")] {
        assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some(" 1"),
    ] {
        assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
    }
}
