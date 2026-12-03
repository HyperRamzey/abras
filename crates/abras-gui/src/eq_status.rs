//! Green/red + online/offline status and the rig-consistency gate for the EQ
//! page's catalogue-built measurement ensembles.
//!
//! The ensemble is built from the raw measurement files a catalogue entry
//! publishes, never from an arbitrary path. Every measurement carries the rig
//! identity the bake needs — `fixture` and `setup` from the catalogue
//! (`name_index.tsv` for AutoEq, the database origin for Squiglink) plus the
//! ear and reseating for multi-file exports. [`gate`] refuses to build an
//! ensemble that mixes rigs, and its typed [`RigRefusal`] names both sides of
//! the mismatch instead of silently averaging across fixtures.
//!
//! Every row that can enter the bake is rendered with two independent states:
//! **green/red** (included or excluded/missing) and **online/offline** (the
//! source file is available or not). Green requires both inclusion and an
//! available source ([`ItemStatus`]).
//!
//! Sabotage: `ABRAS_SABOTAGE_EQ_ENSEMBLE_SOURCE=1` bypasses [`gate`], so the
//! mixed-rig refusal test goes red without editing the source. Like every
//! `gui_sabotage` switch it is read once and cached per process, so the leg is
//! exercised by exporting the variable before the test process starts — never
//! by mutating the environment inside a test.

use super::net;
use crate::ipc::gui_sabotage;

/// The env-gated perturbation that disables the rig gate.
pub const SABOTAGE_SOURCE: &str = "ABRAS_SABOTAGE_EQ_ENSEMBLE_SOURCE";

/// The identity of one measurement rig: the fixture and the setup/publisher
/// that operated it. Ear and reseating are deliberately *not* part of the key —
/// several seatings on one rig are exactly what an ensemble is.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RigKey {
    /// The fixture (`GRAS 45BC-10`, `711`, or the Squiglink database host).
    pub fixture: String,
    /// The setup/publisher that operated the fixture (`oratory1990`,
    /// `crinacle`, or the Squiglink host).
    pub setup: String,
}

impl RigKey {
    /// Build a rig key from its two parts.
    pub fn new(fixture: impl Into<String>, setup: impl Into<String>) -> Self {
        Self {
            fixture: fixture.into(),
            setup: setup.into(),
        }
    }

    /// A display label naming both halves.
    pub fn label(&self) -> String {
        format!("{} @ {}", self.fixture.trim(), self.setup.trim())
    }
}

/// A typed refusal to build an ensemble from the selected catalogue files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigRefusal {
    /// Nothing was selected, or the selection published no raw measurement.
    NoMeasurements,
    /// A selected measurement carries no fixture/setup identity, so sameness
    /// cannot be verified.
    UnknownRig { item: String },
    /// The selection mixes different headphone models.
    ModelMismatch {
        first: String,
        first_model: String,
        other: String,
        other_model: String,
    },
    /// The selection mixes measurements taken on different rigs.
    MixedRigs {
        first: String,
        first_rig: String,
        other: String,
        other_rig: String,
    },
}

impl std::fmt::Display for RigRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoMeasurements => write!(
                f,
                "refusing the ensemble: the selection publishes no raw measurement file"
            ),
            Self::UnknownRig { item } => write!(
                f,
                "refusing the ensemble: `{item}` has no fixture/setup identity in the catalogue, \
                 so the rig cannot be verified"
            ),
            Self::ModelMismatch {
                first,
                first_model,
                other,
                other_model,
            } => write!(
                f,
                "refusing the ensemble: `{first}` is `{first_model}` but `{other}` is \
                 `{other_model}`; an ensemble covers one model"
            ),
            Self::MixedRigs {
                first,
                first_rig,
                other,
                other_rig,
            } => write!(
                f,
                "refusing the ensemble: `{first}` was measured on `{first_rig}` but `{other}` \
                 was measured on `{other_rig}` — measurements taken on different rigs cannot be \
                 mixed"
            ),
        }
    }
}

impl std::error::Error for RigRefusal {}

fn sabotage_source() -> bool {
    gui_sabotage(SABOTAGE_SOURCE)
}

/// The rig key of one measurement, or `None` when the catalogue has no fixture
/// identity for it. The setup falls back to the source name when a source did
/// not record one, so a fixture string can never match across publishers by
/// accident.
pub fn rig_of(item: &net::MeasurementRef) -> Option<RigKey> {
    let fixture = item.fixture_id()?;
    let setup = item.setup.trim();
    let setup = if setup.is_empty() {
        item.source.trim()
    } else {
        setup
    };
    Some(RigKey::new(fixture, setup))
}

/// Enforce that every selected measurement was taken on one rig for one model.
///
/// The ear and reseating may differ freely (that is the ensemble); the model,
/// fixture and setup may not. An unverifiable rig is refused rather than
/// assumed equal. Under [`SABOTAGE_SOURCE`] the gate returns the first rig
/// without checking, which is the perturbation the refusal test catches.
pub fn gate(items: &[net::MeasurementRef]) -> Result<RigKey, RigRefusal> {
    let Some(first) = items.first() else {
        return Err(RigRefusal::NoMeasurements);
    };
    let first_rig = rig_of(first).ok_or_else(|| RigRefusal::UnknownRig {
        item: first.label(),
    })?;
    if sabotage_source() {
        return Ok(first_rig);
    }
    for item in &items[1..] {
        if !item.model.eq_ignore_ascii_case(&first.model) {
            return Err(RigRefusal::ModelMismatch {
                first: first.label(),
                first_model: first.model.clone(),
                other: item.label(),
                other_model: item.model.clone(),
            });
        }
        let rig = rig_of(item).ok_or_else(|| RigRefusal::UnknownRig { item: item.label() })?;
        if rig != first_rig {
            return Err(RigRefusal::MixedRigs {
                first: first.label(),
                first_rig: first_rig.label(),
                other: item.label(),
                other_rig: rig.label(),
            });
        }
    }
    Ok(first_rig)
}

/// Which colour a status row shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusColor {
    /// Included and the source is available.
    Green,
    /// Excluded, missing, or the source is unavailable.
    Red,
}

/// Whether the source file behind a row is available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Available (published in the catalogue, or fetched successfully).
    Online,
    /// Missing or the last fetch failed.
    Offline,
}

/// The two-axis status of one line item: colour and reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemStatus {
    pub color: StatusColor,
    pub reach: Reach,
}

impl ItemStatus {
    /// Green only when the row is included *and* its source is available; every
    /// other combination is red, with the reach axis still saying whether the
    /// source itself is online.
    pub fn new(included: bool, online: bool) -> Self {
        Self {
            color: if included && online {
                StatusColor::Green
            } else {
                StatusColor::Red
            },
            reach: if online {
                Reach::Online
            } else {
                Reach::Offline
            },
        }
    }

    /// The literal words the UI shows beside the colour.
    pub fn words(self) -> (&'static str, &'static str) {
        let color = match self.color {
            StatusColor::Green => "green",
            StatusColor::Red => "red",
        };
        let reach = match self.reach {
            Reach::Online => "online",
            Reach::Offline => "offline",
        };
        (color, reach)
    }
}

/// One row of the bake-status table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementStatus {
    /// The measurement row label.
    pub label: String,
    /// Whether the row is selected for the bake.
    pub included: bool,
    /// Whether its source file is available.
    pub online: bool,
    /// Why, in one line (fetch path, or the typed failure).
    pub detail: String,
}

impl MeasurementStatus {
    /// The two-axis status of this row.
    pub fn status(&self) -> ItemStatus {
        ItemStatus::new(self.included, self.online)
    }
}

/// Every catalogue-listed measurement of a selection, included and online
/// before any fetch is attempted.
pub fn listed_statuses(items: &[net::MeasurementRef]) -> Vec<MeasurementStatus> {
    items
        .iter()
        .map(|item| MeasurementStatus {
            label: item.label(),
            included: true,
            online: true,
            detail: format!(
                "{} · published in the catalogue; not fetched yet",
                item.kind.label()
            ),
        })
        .collect()
}

/// The outcome of building an ensemble from a catalogue selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchedSelection {
    /// The rig every file was verified against.
    pub rig: RigKey,
    /// One text per successfully fetched file, routed by [`SelectionText::kind`].
    pub texts: Vec<SelectionText>,
    /// One status row per selected file, including the offline failures.
    pub statuses: Vec<MeasurementStatus>,
}

/// One fetched measurement file handed to the ensemble parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionText {
    /// The catalogue row label (also the ensemble member source).
    pub label: String,
    /// The file body.
    pub text: String,
    /// Which parser accepts it.
    pub kind: net::MeasurementKind,
}

/// Gate the selection, fetch every file, and return the texts plus a status row
/// per file. A missing or offline file becomes a red/offline row and does not
/// abort the remaining fetches; a rig mismatch is the typed [`RigRefusal`] and
/// nothing is fetched.
pub fn fetch_selection_with(
    transport: &dyn net::Transport,
    items: &[net::MeasurementRef],
    root: &std::path::Path,
) -> Result<FetchedSelection, RigRefusal> {
    let rig = gate(items)?;
    let mut texts = Vec::new();
    let mut statuses = Vec::new();
    for item in items {
        match net::download_measurement_with(transport, item, root) {
            Ok(fetched) => {
                statuses.push(MeasurementStatus {
                    label: item.label(),
                    included: true,
                    online: true,
                    detail: format!(
                        "{} · fetched {}",
                        item.kind.label(),
                        fetched.record.path.display()
                    ),
                });
                texts.push(SelectionText {
                    label: item.label(),
                    text: fetched.text,
                    kind: item.kind,
                });
            }
            Err(error) => statuses.push(MeasurementStatus {
                label: item.label(),
                included: true,
                online: false,
                detail: format!("{} · {error}", item.kind.label()),
            }),
        }
    }
    Ok(FetchedSelection {
        rig,
        texts,
        statuses,
    })
}

/// Whether a selection can form an ensemble, and the label the catalogue row
/// shows. `possible` is true only for at least two files on one known rig.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Availability {
    pub possible: bool,
    pub label: String,
}

/// Classify a model's published measurement files for the catalogue row.
pub fn availability(items: &[net::MeasurementRef]) -> Availability {
    match gate(items) {
        Err(refusal) => Availability {
            possible: false,
            label: format!("ensemble blocked: {refusal}"),
        },
        Ok(rig) if items.len() < 2 => Availability {
            possible: false,
            label: format!("single measurement on {} — no ensemble spread", rig.label()),
        },
        Ok(rig) => Availability {
            possible: true,
            label: format!(
                "ensemble possible ({} files on {})",
                items.len(),
                rig.label()
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes the gate tests. The sabotage switch is cached on first read
    /// per process, so no test mutates the environment; the lock keeps the
    /// gate's first read deterministic under the parallel harness.
    static GATE_LOCK: Mutex<()> = Mutex::new(());

    fn item(
        model: &str,
        fixture: &str,
        setup: &str,
        ear: net::MeasurementEar,
    ) -> net::MeasurementRef {
        net::MeasurementRef {
            source: setup.to_string(),
            setup: setup.to_string(),
            fixture: fixture.to_string(),
            model: model.to_string(),
            form: None,
            ear,
            reseat: None,
            kind: net::MeasurementKind::SquiglinkText,
            url: format!("https://{setup}/data/{model} {}.txt", ear.label()),
            cache_rel: format!("squiglink/{setup}/{model}.txt"),
            source_ref: String::new(),
        }
    }

    #[test]
    fn green_requires_both_inclusion_and_an_available_source() {
        let included_online = ItemStatus::new(true, true);
        assert_eq!(included_online.color, StatusColor::Green);
        assert_eq!(included_online.reach, Reach::Online);
        assert_eq!(included_online.words(), ("green", "online"));

        let included_offline = ItemStatus::new(true, false);
        assert_eq!(included_offline.color, StatusColor::Red);
        assert_eq!(included_offline.reach, Reach::Offline);
        assert_eq!(included_offline.words(), ("red", "offline"));

        let excluded_online = ItemStatus::new(false, true);
        assert_eq!(excluded_online.color, StatusColor::Red);
        assert_eq!(excluded_online.reach, Reach::Online);
        assert_eq!(excluded_online.words(), ("red", "online"));

        let excluded_offline = ItemStatus::new(false, false);
        assert_eq!(excluded_offline.color, StatusColor::Red);
        assert_eq!(excluded_offline.reach, Reach::Offline);
    }

    /// Sabotage leg: `ABRAS_SABOTAGE_EQ_ENSEMBLE_SOURCE=1` makes [`gate`]
    /// return the first rig without checking, so this refusal goes red. The
    /// switch is cached on the first read of the process, so the leg is run by
    /// exporting the variable before the test binary starts; setting it here
    /// would be invisible to an already-cached read and would race the other
    /// tests in this process.
    #[test]
    fn a_mixed_rig_selection_is_refused_naming_both_sides() {
        let _lock = GATE_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let left = item(
            "Sennheiser HD 600",
            "GRAS 45BC-10",
            "oratory1990",
            net::MeasurementEar::Left,
        );
        let right = item(
            "Sennheiser HD 600",
            "711",
            "crinacle",
            net::MeasurementEar::Right,
        );
        let refusal = gate(&[left, right]).expect_err(
            "different rigs must be refused; SABOTAGE \
             ABRAS_SABOTAGE_EQ_ENSEMBLE_SOURCE=1 bypasses the gate and turns this leg red",
        );
        let message = refusal.to_string();
        assert!(matches!(refusal, RigRefusal::MixedRigs { .. }));
        assert!(message.contains("GRAS 45BC-10"), "{message}");
        assert!(message.contains("711"), "{message}");
        assert!(message.contains("oratory1990"), "{message}");
        assert!(message.contains("crinacle"), "{message}");
        assert!(message.contains("different rigs"), "{message}");
        assert!(message.contains("refusing the ensemble"), "{message}");
    }

    #[test]
    fn ears_and_reseatings_on_one_rig_are_one_ensemble() {
        let _lock = GATE_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut left = item(
            "B27",
            "crinacle.squig.link",
            "crinacle.squig.link",
            net::MeasurementEar::Left,
        );
        left.reseat = Some(1);
        let mut right = item(
            "B27",
            "crinacle.squig.link",
            "crinacle.squig.link",
            net::MeasurementEar::Right,
        );
        right.reseat = Some(2);
        let rig = gate(&[left, right]).expect("one rig, two seatings");
        assert_eq!(rig.label(), "crinacle.squig.link @ crinacle.squig.link");
        let availability = availability(&[
            item(
                "B27",
                "crinacle.squig.link",
                "crinacle.squig.link",
                net::MeasurementEar::Left,
            ),
            item(
                "B27",
                "crinacle.squig.link",
                "crinacle.squig.link",
                net::MeasurementEar::Right,
            ),
        ]);
        assert!(availability.possible, "{}", availability.label);
        assert!(
            availability.label.contains("ensemble possible"),
            "{}",
            availability.label
        );
        assert!(
            availability.label.contains("2 files"),
            "{}",
            availability.label
        );
    }

    #[test]
    fn an_unknown_rig_is_refused_rather_than_assumed() {
        let _lock = GATE_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let unknown = item("B27", "", "crinacle.squig.link", net::MeasurementEar::Left);
        let refusal = gate(&[unknown]).expect_err("an empty rig must be refused");
        assert!(matches!(refusal, RigRefusal::UnknownRig { .. }));
        assert!(refusal.to_string().contains("no fixture/setup identity"));
        assert!(
            !availability(&[item("B27", "", "x", net::MeasurementEar::Left)]).possible,
            "an unverifiable rig cannot form an ensemble"
        );
    }

    #[test]
    fn different_models_are_refused() {
        let _lock = GATE_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let first = item("B27", "rig", "db", net::MeasurementEar::Left);
        let other = item("B2", "rig", "db", net::MeasurementEar::Right);
        let refusal = gate(&[first, other]).expect_err("different models must be refused");
        assert!(matches!(refusal, RigRefusal::ModelMismatch { .. }));
        assert!(refusal.to_string().contains("one model"));
    }

    #[test]
    fn a_single_measurement_is_listed_as_no_ensemble() {
        let _lock = GATE_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let only = item(
            "Sennheiser HD 600",
            "GRAS 45BC-10",
            "oratory1990",
            net::MeasurementEar::Unspecified,
        );
        let availability = availability(&[only]);
        assert!(!availability.possible);
        assert!(availability.label.contains("single measurement"));
        assert!(availability.label.contains("GRAS 45BC-10"));
    }

    /// End-to-end at the data layer: the selection's published files are
    /// fetched, gated, parsed and accumulated into one `MultiEnsemble` with the
    /// ear/reseating grouping the ensemble panel shows.
    #[test]
    fn ensemble_from_selection_fetches_parses_and_accumulates() {
        use abras_core::hptf::ensemble::{
            EnsembleChannel, EnsembleMode, MultiEnsemble, parse_squiglink_tsv,
        };
        struct FixtureTransport;
        impl net::Transport for FixtureTransport {
            fn get(&self, url: &str, _max_time_s: u64) -> Result<Vec<u8>, net::NetError> {
                if url.ends_with("L.txt") || url.ends_with("R.txt") {
                    Ok(b"20.00\t-1.0\n1000.00\t0.0\n20000.00\t-2.0\n".to_vec())
                } else {
                    Err(net::NetError::Http {
                        status: 404,
                        url: url.to_string(),
                    })
                }
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "abras-eq-status-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the scratch dir");
        let mut left = item(
            "B27",
            "crinacle.squig.link",
            "crinacle.squig.link",
            net::MeasurementEar::Left,
        );
        left.url = "https://crinacle.squig.link/data/B27 L.txt".to_string();
        left.cache_rel = "squiglink/crinacle.squig.link/B27 L.txt".to_string();
        let mut right = item(
            "B27",
            "crinacle.squig.link",
            "crinacle.squig.link",
            net::MeasurementEar::Right,
        );
        right.url = "https://crinacle.squig.link/data/B27 R.txt".to_string();
        right.cache_rel = "squiglink/crinacle.squig.link/B27 R.txt".to_string();
        let mut missing = item(
            "B27",
            "crinacle.squig.link",
            "crinacle.squig.link",
            net::MeasurementEar::Left,
        );
        missing.url = "https://crinacle.squig.link/data/B27 L2.txt".to_string();
        missing.cache_rel = "squiglink/crinacle.squig.link/B27 L2.txt".to_string();
        missing.reseat = Some(2);

        let fetched = fetch_selection_with(&FixtureTransport, &[left, right, missing], &dir)
            .expect("one rig is allowed");
        assert_eq!(fetched.texts.len(), 2, "two files fetched, one offline");
        assert_eq!(fetched.statuses.len(), 3);
        let offline: Vec<_> = fetched
            .statuses
            .iter()
            .filter(|status| !status.online)
            .collect();
        assert_eq!(offline.len(), 1);
        assert_eq!(offline[0].status().color, StatusColor::Red);
        assert_eq!(offline[0].status().reach, Reach::Offline);
        assert!(offline[0].detail.contains("404"), "{}", offline[0].detail);
        assert!(
            offline[0].detail.contains("Squiglink measurement text"),
            "an offline row still names the format it needs: {}",
            offline[0].detail
        );

        let mut ensemble = MultiEnsemble::new();
        for text in &fetched.texts {
            let parsed = parse_squiglink_tsv(&text.text).expect("fixture parses");
            let channel = if text.label.ends_with(" L") {
                EnsembleChannel::Left
            } else {
                EnsembleChannel::Right
            };
            ensemble.push_file(&text.label, channel, parsed);
        }
        let stats = ensemble
            .analyze(
                &[20.0, 100.0, 1_000.0, 10_000.0, 20_000.0],
                None,
                EnsembleMode::Rms,
            )
            .expect("two same-rig files analyze");
        assert_eq!(ensemble.file_count(), 2);
        assert_eq!(stats.overall.count, 2);
        assert_eq!(stats.per_channel.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn listed_rows_start_included_and_online() {
        let rows = listed_statuses(&[item("B27", "rig", "db", net::MeasurementEar::Left)]);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].included);
        assert!(rows[0].online);
        assert_eq!(rows[0].status().color, StatusColor::Green);
        assert!(
            rows[0].detail.contains("Squiglink measurement text"),
            "the row names the format its file needs: {}",
            rows[0].detail
        );
    }
}
