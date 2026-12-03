//! PPM Type II display ballistics for the relay wire's meter events.
//!
//! The return law is IEC 60268-10 Type II / EBU Tech 3205-E §3.10: from +12 to
//! −12, 24 dB in 2.8 s (8.571428 dB/s). Beyond the standard, this display adds
//! an independent 1.5 s peak hold and a −60 dB rest; Tech 3205 specifies
//! neither, and both are display choices. The fall is driven by the
//! *wall-clock* interval between display frames, not by the audio block
//! length, so a meter reads the same at any event rate.
//!
//! Neither shipped shell imports this module: the daemon meters with
//! `abras-core::meter::PpmFollower` (which carries its own `MeterOptions`
//! knobs) and sends the values in `relay_stats`/meter events, while the
//! follower here is exercised only by `tests/wire_v2.rs`. The two carry the
//! same state and update, but no test in this tree compares them numerically,
//! so an edit to either must be mirrored in the other. The independent fall
//! table in the tests below pins the relay side against values computed outside
//! this crate.

/// PPM Type II fall rate: 24 dB in 2.8 s.
pub const PPM_TYPE_II_DB_PER_S: f64 = 24.0 / 2.8;

/// Time constant of an exponential fall with the same initial slope.
pub const PPM_TYPE_II_TAU_S: f64 = 8.685_889_638_065_035 / PPM_TYPE_II_DB_PER_S;

/// Peak-hold time, seconds.
pub const PPM_HOLD_S: f64 = 1.5;

/// Resting level, dB.
pub const PPM_FLOOR_DB: f64 = -60.0;

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, `"no"`, whitespace — leaves
/// the invariant on.
#[cfg(any(test, debug_assertions))]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_PPM_RATE=1`: replace the Type II return rate with the
/// Type I law's 20 dB in 1.7 s, so
/// `the_type_ii_fall_matches_an_independently_computed_table` goes red.
#[cfg(any(test, debug_assertions))]
fn ppm_rate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_PPM_RATE").ok().as_deref())
    })
}

/// Release twin: the shipped protocol applies the Type II law and the switch
/// name above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn ppm_rate_sabotage() -> bool {
    false
}

/// The fall rate the follower actually applies.
fn fall_rate_db_per_s() -> f64 {
    if ppm_rate_sabotage() {
        20.0 / 1.7
    } else {
        PPM_TYPE_II_DB_PER_S
    }
}

/// One ballistic needle: instant attack, linear-in-dB fall at the PPM Type II
/// rate, with an independent peak hold.
#[derive(Clone, Copy, Debug)]
pub struct PpmFollower {
    db: f64,
    hold_db: f64,
    hold_left_s: f64,
    floor_db: f64,
}

impl PpmFollower {
    #[must_use]
    pub fn new(floor_db: f64) -> Self {
        Self {
            db: floor_db,
            hold_db: floor_db,
            hold_left_s: 0.0,
            floor_db,
        }
    }

    /// Feed one frame's block maximum in dB with the wall-clock time since the
    /// previous frame: `display = max(input, display - rate * dt)`.
    pub fn update_db(&mut self, input_db: f64, dt_s: f64) {
        let dt = if dt_s.is_finite() { dt_s.max(0.0) } else { 0.0 };
        let fall = self.db - fall_rate_db_per_s() * dt;
        self.db = if input_db > fall { input_db } else { fall };
        self.db = self.db.max(self.floor_db);

        if input_db >= self.hold_db {
            self.hold_db = input_db;
            self.hold_left_s = PPM_HOLD_S;
        } else if self.hold_left_s > 0.0 {
            self.hold_left_s -= dt;
        } else {
            let fall = self.hold_db - fall_rate_db_per_s() * dt;
            self.hold_db = if input_db > fall { input_db } else { fall };
        }
        self.hold_db = self.hold_db.max(self.floor_db).max(self.db);
    }

    /// Linear-peak convenience: a block maximum in the amplitude domain.
    pub fn update_linear(&mut self, input_lin: f32, dt_s: f64) {
        let db = if input_lin.is_finite() && input_lin > 0.0 {
            20.0 * f64::from(input_lin).log10()
        } else {
            f64::NEG_INFINITY
        };
        self.update_db(db, dt_s);
    }

    #[must_use]
    pub fn db(&self) -> f64 {
        self.db
    }

    #[must_use]
    pub fn hold_db(&self) -> f64 {
        self.hold_db
    }

    pub fn reset(&mut self) {
        self.db = self.floor_db;
        self.hold_db = self.floor_db;
        self.hold_left_s = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fall_is_24_db_in_2_8_seconds() {
        let mut f = PpmFollower::new(PPM_FLOOR_DB);
        f.update_db(0.0, 0.0);
        assert_eq!(f.db(), 0.0);
        // No new peak: after 2.8 s the bar is exactly 24 dB lower.
        f.update_db(f64::NEG_INFINITY, 2.8);
        assert!((f.db() - -24.0).abs() < 1e-9, "got {}", f.db());
        // The hold expires after 1.5 s and then falls at the same rate.
        f.update_db(f64::NEG_INFINITY, PPM_HOLD_S);
        assert!((f.hold_db() - -PPM_TYPE_II_DB_PER_S * PPM_HOLD_S).abs() < 1e-9);
    }

    /// The independent table: the fall values the Type II return law produces,
    /// computed from 24 dB / 2.8 s outside this crate (EBU Tech 3205-E §3.10:
    /// +12 to −12 in 2.8 s). Sabotage: `ABRAS_SABOTAGE_PPM_RATE=1` swaps in the
    /// Type I rate and every row goes red.
    #[test]
    fn the_type_ii_fall_matches_an_independently_computed_table() {
        assert!((PPM_TYPE_II_DB_PER_S * 2.8 - 24.0).abs() < 1e-12);
        assert!((PPM_TYPE_II_TAU_S - 1.013_353_791_107_587_4).abs() < 1e-12);
        for (dt, expected) in [
            (0.5, -4.285_714_285_714_286),
            (1.0, -8.571_428_571_428_571),
            (1.5, -12.857_142_857_142_858),
            (2.0, -17.142_857_142_857_142),
            (2.8, -23.999_999_999_999_996),
        ] {
            let mut f = PpmFollower::new(PPM_FLOOR_DB);
            f.update_db(0.0, 0.0);
            f.update_db(f64::NEG_INFINITY, dt);
            assert!(
                (f.db() - expected).abs() < 1e-9,
                "dt {dt}: {} != {expected}",
                f.db()
            );
        }
    }

    /// `ABRAS_SABOTAGE_*` switches are affirmative only.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "{value:?} must not enable a sabotage switch"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "{value:?} must enable a sabotage switch"
            );
        }
    }

    #[test]
    fn the_floor_is_exact_and_reset_restores_it() {
        let mut f = PpmFollower::new(PPM_FLOOR_DB);
        f.update_db(f64::NEG_INFINITY, 1e9);
        assert_eq!(f.db(), PPM_FLOOR_DB);
        f.update_db(0.0, 0.0);
        f.reset();
        assert_eq!(f.db(), PPM_FLOOR_DB);
        assert_eq!(f.hold_db(), PPM_FLOOR_DB);
    }
}
