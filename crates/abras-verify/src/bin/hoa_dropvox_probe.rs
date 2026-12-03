//! `hoa_dropvox_probe` — failing-first measurement of the 2.0 -> order-7 HOA
//! DropVox path and the Exact-ITU bed path, through the public API only.
//!
//! This is the independent before-baseline for the two reported bugs:
//! 1. a steady hard-panned tone collapsing to the center in the HOA upmix
//!    (`stn_assist: true` vs `false`), measured as `10 log10(E_Y / E_W)` on
//!    the ACN output channels 1 (Y) and 0 (W) after `latency_samples()`;
//! 2. the ambient encoder truncating the low SH orders, measured as the
//!    per-order energy share of `hoa_encode_bin(..).ambient` for `l = 0..=7`
//!    plus the primary's order-1 direction;
//! 3. the same collapse in the Exact-ITU bed at 7.1.4 and 9.1.6, measured as
//!    the FC energy share of the front pair for hard-left and centered input.
//!
//! Output is CSV lines with a self-describing header; parameters are echoed
//! in `#` comment lines. No repository state is written.
//!
//! Usage: `hoa_dropvox_probe [--seconds S] [--freq HZ] [--sr HZ]`

use abras_core::fft::Complex;
use abras_core::upmix::{
    HoaUpmixCfg, HoaUpmixer, UpmixCfg, UpmixLayout, UpmixMode, Upmixer, hoa_encode_bin,
};

const DEFAULT_SR: u32 = 48_000;
const DEFAULT_FREQ_HZ: f64 = 1_000.0;
const DEFAULT_SECONDS: f64 = 2.0;
const CENTER_EXTRACT: f64 = 0.8;

struct Args {
    sample_rate: u32,
    freq_hz: f64,
    seconds: f64,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SR,
            freq_hz: DEFAULT_FREQ_HZ,
            seconds: DEFAULT_SECONDS,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--sr" => {
                a.sample_rate = val()?.parse().map_err(|_| "--sr must be an integer")?;
                if a.sample_rate < 8_000 {
                    return Err("--sr must be >= 8000".into());
                }
            }
            "--freq" => {
                a.freq_hz = val()?.parse().map_err(|_| "--freq must be a number")?;
                if a.freq_hz.is_nan() || a.freq_hz <= 0.0 || a.freq_hz >= 0.5 * a.sample_rate as f64
                {
                    return Err("--freq must be in (0, sr/2)".into());
                }
            }
            "--seconds" => {
                a.seconds = val()?.parse().map_err(|_| "--seconds must be a number")?;
                if a.seconds.is_nan() || a.seconds <= 0.0 {
                    return Err("--seconds must be positive".into());
                }
            }
            "-h" | "--help" => {
                return Err("usage: hoa_dropvox_probe [--sr HZ] [--freq HZ] [--seconds S]".into());
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(a)
}

fn sine(n: usize, freq: f64, sample_rate: u32) -> Vec<f64> {
    (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64).sin())
        .collect()
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

fn db10(num: f64, den: f64) -> f64 {
    if num > 0.0 && den > 0.0 {
        10.0 * (num / den).log10()
    } else {
        f64::NAN
    }
}

/// Run one 2.0 -> HOA case and print E_Y/E_W after discarding the latency.
fn hoa_case(a: &Args, label: &str, hard_left: bool, stn_assist: bool) {
    let n = (a.seconds * a.sample_rate as f64).round() as usize;
    let left = sine(n, a.freq_hz, a.sample_rate);
    let right = if hard_left {
        vec![0.0; n]
    } else {
        left.clone()
    };
    let cfg = HoaUpmixCfg {
        center_extract: CENTER_EXTRACT,
        stn_assist,
    };
    let mut up = HoaUpmixer::new(cfg, a.sample_rate);
    let mut out: Vec<Vec<f64>> = (0..up.out_channels())
        .map(|_| Vec::with_capacity(n + up.latency_samples()))
        .collect();
    let chunk = 4096;
    let mut i = 0;
    while i < n {
        let j = (i + chunk).min(n);
        up.process_planar(&left[i..j], &right[i..j], &mut out);
        i = j;
    }
    up.flush_planar(&mut out);
    let lat = up.latency_samples().min(out[0].len());
    let e_w = energy(&out[0][lat..]);
    let e_y = energy(&out[1][lat..]);
    println!(
        "hoa,{label},stn_assist={stn_assist},latency={lat},n={n},E_W={e_w:.6e},E_Y={e_y:.6e},\
         Y_over_W_db={:.4}",
        db10(e_y, e_w)
    );
}

/// Energy share of SH order `l` in an ACN vector (`l` occupies `l^2..=(l+1)^2-1`).
fn order_of(acn: usize) -> usize {
    let mut l = 0;
    while (l + 1) * (l + 1) <= acn {
        l += 1;
    }
    l
}

/// Encoder-side ambient structure for one controlled bin.
fn ambient_case() {
    // Hard-left primary, nonzero residual: p_l dominates, p_r = 0, and both
    // residual channels carry energy so the ambient seed is non-degenerate.
    let p_l = Complex::from_polar(1.0, 0.3);
    let p_r = Complex::ZERO;
    let a_l = Complex::from_polar(0.1, -0.7);
    let a_r = Complex::from_polar(0.1, 1.1);
    let bin = hoa_encode_bin(p_l, p_r, a_l, a_r, CENTER_EXTRACT, 0.0);

    let mut order_e = [0.0_f64; 8];
    let mut total = 0.0_f64;
    for (acn, c) in bin.ambient.iter().enumerate() {
        let e = c.norm_sq();
        total += e;
        order_e[order_of(acn)] += e;
    }
    for (l, e) in order_e.iter().enumerate() {
        println!(
            "ambient_order,l={l},energy={e:.6e},share={:.6e},share_db={:.4}",
            if total > 0.0 { e / total } else { f64::NAN },
            db10(*e, total)
        );
    }
    println!(
        "ambient_total,energy={total:.6e},W_share={:.6e},W_share_db={:.4},orders_0_1_share={:.6e}",
        if total > 0.0 {
            bin.ambient[0].norm_sq() / total
        } else {
            f64::NAN
        },
        db10(bin.ambient[0].norm_sq(), total),
        if total > 0.0 {
            (bin.ambient[0].norm_sq()
                + bin.ambient[1].norm_sq()
                + bin.ambient[2].norm_sq()
                + bin.ambient[3].norm_sq())
                / total
        } else {
            f64::NAN
        }
    );

    // Primary order-1 direction: rotate by -arg(W) so the shared complex factor
    // drops out, then read ACN 1 (Y) and ACN 3 (X).
    let phase = bin.primary[0].arg();
    let (sin_p, cos_p) = phase.sin_cos();
    let rotate =
        |z: Complex| Complex::new(z.re * cos_p + z.im * sin_p, z.im * cos_p - z.re * sin_p);
    let y = rotate(bin.primary[1]).re;
    let x = rotate(bin.primary[3]).re;
    println!(
        "primary,az_order1_deg={:.4},az_encoder_deg={:.4},Y={y:.6e},X={x:.6e},W={:.6e}",
        y.atan2(x).to_degrees(),
        bin.az_rad.to_degrees(),
        bin.primary[0].norm()
    );
}

/// One Exact-ITU bed case: FC energy share of the front pair after latency.
fn bed_case(a: &Args, layout: UpmixLayout, hard_left: bool) {
    let n = (a.seconds * a.sample_rate as f64).round() as usize;
    let left = sine(n, a.freq_hz, a.sample_rate);
    let right = if hard_left {
        vec![0.0; n]
    } else {
        left.clone()
    };
    let cfg = UpmixCfg {
        enable: true,
        center_extract: CENTER_EXTRACT,
        mode: UpmixMode::ExactItu,
        layout,
        stn_assist: true,
        ..UpmixCfg::default()
    };
    let mut up = Upmixer::new(cfg, a.sample_rate);
    let mut out: Vec<Vec<f64>> = (0..up.out_channels())
        .map(|_| Vec::with_capacity(n + up.latency_samples()))
        .collect();
    let chunk = 4096;
    let mut i = 0;
    while i < n {
        let j = (i + chunk).min(n);
        up.process_planar(&left[i..j], &right[i..j], &mut out);
        i = j;
    }
    up.flush_planar(&mut out);
    let lat = up.latency_samples().min(out[0].len());
    let e_fl = energy(&out[0][lat..]);
    let e_fc = energy(&out[2][lat..]);
    let label = match layout {
        UpmixLayout::Surround714 => "714",
        UpmixLayout::Surround916 => "916",
        UpmixLayout::Hoa7 => "hoa7",
    };
    println!(
        "bed,{label},hard_left={hard_left},stn_assist=true,latency={lat},E_FL={e_fl:.6e},\
         E_FC={e_fc:.6e},FC_share={:.6e},FC_over_FL_db={:.4}",
        if e_fl + e_fc > 0.0 {
            e_fc / (e_fl + e_fc)
        } else {
            f64::NAN
        },
        db10(e_fc, e_fl)
    );
}

fn main() -> Result<(), String> {
    let a = parse_args()?;
    println!(
        "# hoa_dropvox_probe sr={} freq_hz={} seconds={} center_extract={CENTER_EXTRACT}",
        a.sample_rate, a.freq_hz, a.seconds
    );
    println!("# row,case,stn_assist,latency,n,E_W,E_Y,Y_over_W_db");
    hoa_case(&a, "hard_left", true, false);
    hoa_case(&a, "hard_left", true, true);
    hoa_case(&a, "centered", false, false);
    hoa_case(&a, "centered", false, true);

    println!("# ambient per-order share of hoa_encode_bin(hard-left primary, residual 0.1)");
    ambient_case();

    println!("# bed,layout,hard_left,stn_assist,latency,E_FL,E_FC,FC_share,FC_over_FL_db");
    bed_case(&a, UpmixLayout::Surround714, true);
    bed_case(&a, UpmixLayout::Surround714, false);
    bed_case(&a, UpmixLayout::Surround916, true);
    bed_case(&a, UpmixLayout::Surround916, false);
    Ok(())
}
