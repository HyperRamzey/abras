//! Print the per-speaker gains the object panner produces for one direction.
//!
//! Directions are given in the panner's internal convention (0 = front,
//! `+` = left, counter-clockwise) unless `--from-adm` or `--from-polar` names a
//! bridge OAMD position, in which case the declared bridge convention is
//! converted first:
//!
//! * `--from-adm X,Y,Z` — ADM Cartesian (`x` right, `y` front, `z` up), what
//!   the installed harletty/Omniphony plugins declare.
//! * `--from-polar AZ,EL,DIST` — bridge polar (`0` = front, `-90` = left,
//!   `+90` = right).
//!
//! `--size` takes the OAMD size triple (`X,Y,Z`, collapsed to its largest
//! extent) or a plain `0..=1` scalar.

use std::process::ExitCode;

use abras_pan::{
    LAYOUT_714, LAYOUT_916, LAYOUT_916_WFX, Layout, adm_cartesian_to_direction,
    bridge_polar_to_direction, gain_db_to_linear, oamd_size_scalar, pan,
};

const USAGE: &str = "\
usage: pan_probe [--layout 7.1.4|9.1.6|9.1.6-wfx] [--az DEG] [--el DEG]
                 [--size S | --size X,Y,Z] [--gain-db DB]
                 [--from-adm X,Y,Z | --from-polar AZ,EL,DIST]

  --layout     virtual array: 9.1.6 is the exact orender/BS.2051 set,
               9.1.6-wfx is the WFX upmixer set (default 9.1.6)
  --az, --el   direction in the panner's internal convention:
               0 = front, + = left (counter-clockwise), degrees
  --size       OAMD object size; a triple is collapsed to its largest extent
  --gain-db    OAMD object gain in dB, applied to the unit-energy gains
  --from-adm   ADM Cartesian OAMD position (x right, y front, z up)
  --from-polar bridge polar OAMD position (0 front, -90 left, +90 right)

The per-speaker table shows linear gains and dB; `energy` is sum(g^2).";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("pan_probe: {message}");
            eprintln!();
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut layout_name = "9.1.6".to_owned();
    let mut azimuth = 0.0_f64;
    let mut elevation = 0.0_f64;
    let mut size = 0.0_f64;
    let mut gain_db = 0.0_f64;
    let mut from_adm: Option<[f64; 3]> = None;
    let mut from_polar: Option<[f64; 3]> = None;
    let mut direction_source = "internal".to_owned();

    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--layout" => layout_name = take(&args, &mut index)?.to_owned(),
            "--az" => azimuth = parse_number(take(&args, &mut index)?, "--az")?,
            "--el" => elevation = parse_number(take(&args, &mut index)?, "--el")?,
            "--size" => {
                let raw = take(&args, &mut index)?;
                size = if raw.contains(',') {
                    oamd_size_scalar(parse_triple(raw, "--size")?)
                } else {
                    parse_number(raw, "--size")?
                };
            }
            "--gain-db" => gain_db = parse_number(take(&args, &mut index)?, "--gain-db")?,
            "--from-adm" => from_adm = Some(parse_triple(take(&args, &mut index)?, "--from-adm")?),
            "--from-polar" => {
                from_polar = Some(parse_triple(take(&args, &mut index)?, "--from-polar")?)
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }

    if from_adm.is_some() && from_polar.is_some() {
        return Err("--from-adm and --from-polar are alternatives".to_owned());
    }
    if let Some(position) = from_adm {
        let (converted_azimuth, converted_elevation) = adm_cartesian_to_direction(position);
        azimuth = converted_azimuth;
        elevation = converted_elevation;
        direction_source = format!(
            "from ADM Cartesian [{}, {}, {}]",
            position[0], position[1], position[2]
        );
    }
    if let Some(position) = from_polar {
        let (converted_azimuth, converted_elevation) = bridge_polar_to_direction(position);
        azimuth = converted_azimuth;
        elevation = converted_elevation;
        direction_source = format!(
            "from bridge polar [az {}, el {}, dist {}]",
            position[0], position[1], position[2]
        );
    }

    let layout: &Layout = match layout_name.as_str() {
        "714" | "7.1.4" => &LAYOUT_714,
        "916" | "9.1.6" => &LAYOUT_916,
        "916-wfx" | "9.1.6-wfx" => &LAYOUT_916_WFX,
        other => {
            return Err(format!(
                "unknown layout {other:?} (7.1.4, 9.1.6 or 9.1.6-wfx)"
            ));
        }
    };

    let mut gains = pan(layout, azimuth, elevation, size);
    let gain = gain_db_to_linear(gain_db);
    if gain.is_finite() {
        for value in &mut gains {
            *value *= gain;
        }
    }

    println!(
        "layout {} ({} speakers)  az {azimuth:.1} deg el {elevation:.1} deg \
         (internal: 0 = front, + = left; {direction_source})  size {size:.2}  gain {gain_db:+.1} dB",
        layout.name,
        layout.speakers.len()
    );
    for (speaker, value) in layout.speakers.iter().zip(&gains) {
        let db = if *value > 1e-12 {
            format!("{:>8.2} dB", 20.0 * value.log10())
        } else {
            "    -inf dB".to_owned()
        };
        println!(
            "  {:<4} slot {:>2}  az {:>7.1}  el {:>5.1}  gain {value:.6}  {db}{}",
            speaker.name,
            speaker.slot,
            speaker.azimuth_deg,
            speaker.elevation_deg,
            if speaker.pannable {
                ""
            } else {
                "  (not pannable)"
            }
        );
    }
    let energy: f64 = gains.iter().map(|value| value * value).sum();
    let active = gains.iter().filter(|value| value.abs() > 1e-9).count();
    println!("energy {energy:.15}  active(>1e-9) {active}");
    Ok(())
}

fn take<'a>(args: &'a [String], index: &mut usize) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("{} needs a value", args[*index - 1]))
}

fn parse_number(raw: &str, what: &str) -> Result<f64, String> {
    raw.parse()
        .map_err(|_| format!("{what} must be a number, got {raw:?}"))
}

fn parse_triple(raw: &str, what: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("{what} must be three comma-separated numbers"));
    }
    Ok([
        parse_number(parts[0], what)?,
        parse_number(parts[1], what)?,
        parse_number(parts[2], what)?,
    ])
}
