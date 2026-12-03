//! `curl`-backed network helpers for the HP TF tab.
//!
//! This crate ships no TLS stack and no HTTP client: every request is a
//! `curl` child process, the same external-tool pattern the export stages use
//! for ffmpeg. [`probe_curl`] reports whether the binary is on `PATH`; every
//! request function returns a typed [`NetError`] and never substitutes a
//! built-in default. All calls block, so the UI runs them on worker threads
//! (`AutoEqBrowser` and `HpftUi` in `hptf_ui`).
//!
//! The transport is a trait ([`Transport`]) with one real implementation
//! ([`CurlTransport`]); tests use an in-memory implementation, so index
//! parsing, caching, URL construction and every error path are exercised
//! without a network.
//!
//! Two catalogues are served:
//!
//! - **AutoEq**: the GitHub API's contents listing enumerates every
//!   `results/<source>` directory; each source's recursive tree lists the
//!   published models as `<form factor>/<model>/<model> ParametricEQ.txt`
//!   (plus the sibling `<model>.csv` `frequency,raw` export). The repository's
//!   *root* tree is truncated by GitHub, so only the per-source tree endpoint
//!   is used. Listings are cached under `$XDG_CACHE_HOME/abras/autoeq/index`
//!   with a fetch timestamp; when a refresh fails the cached listing is
//!   returned with the typed failure attached, never as a silent empty list.
//!   Every downloaded file is written atomically beside a `<file>.source.json`
//!   sidecar naming the source directory, tree path, raw URL, repository and
//!   ref, the tree `sha` the listing was fetched at, the fetch time, the
//!   SHA-256 of the bytes and the license.
//! - **HUTUBS**: sofacoustics.org serves one measured SOFA per subject, named
//!   `ppN_HRIRs_measured.sofa` (unpadded for subjects 1–9, two digits from 10
//!   up; verified against the directory listing on 2026-12-03). A download is
//!   checked for the HDF5 magic, parsed, and its `ListenerShortName`
//!   normalized and compared before it is published, so a truncated or HTML
//!   response can never be saved as a SOFA.

use crate::ipc::gui_sabotage;
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

/// GitHub API root for the AutoEq repository.
const AUTOEQ_API: &str = "https://api.github.com/repos/jaakkopasanen/AutoEq";
/// Raw-file root for AutoEq's `master` branch.
const AUTOEQ_RAW: &str = "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master";
/// Repository slug recorded in every download's metadata sidecar.
const AUTOEQ_REPO: &str = "jaakkopasanen/AutoEq";
/// The branch the raw URLs and metadata name.
pub const AUTOEQ_REF: &str = "master";
/// AutoEq's license, as published in the repository's `LICENSE`.
pub const AUTOEQ_LICENSE: &str = "MIT, Copyright (c) 2018-2022 Jaakko Pasanen";
/// sofacoustics.org directory holding the HUTUBS measured SOFA files.
const HUTUBS_BASE: &str = "https://sofacoustics.org/data/database/hutubs";
/// HUTUBS numbers its measured subjects `pp1`..=`pp96` (Brinkmann et al. 2019;
/// the `abras_core::hrtf_dataset` module documents the same count). The
/// published file names are unpadded for 1–9 (`pp8_HRIRs_measured.sofa`) and
/// two digits from 10 up (`pp52_HRIRs_measured.sofa`); [`hutubs_stem`] emits
/// that spelling.
pub const HUTUBS_SUBJECT_RANGE: std::ops::RangeInclusive<u32> = 1..=96;
/// The eight magic bytes of an HDF5 container, which every SOFA file starts with.
const HDF5_MAGIC: &[u8] = b"\x89HDF\r\n\x1a\n";
/// Deadline for the catalogue listings and raw text downloads.
const CATALOG_TIMEOUT_S: u64 = 60;
/// Deadline for one measured SOFA (about 1.7 MB on sofacoustics.org).
const SOFA_TIMEOUT_S: u64 = 120;
/// Cache key of the `results/` source listing.
const SOURCES_KEY: &str = "sources";

/// A typed failure of one `curl` request or of the data it returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetError {
    /// No `curl` binary on `PATH`.
    CurlMissing,
    /// curl could not resolve the host or open a connection (exit 6/7, or no
    /// HTTP status was reported).
    Offline(String),
    /// curl hit `--max-time`.
    Timeout { url: String },
    /// GitHub answered 403/429 with a rate-limit message. The unauthenticated
    /// API allows 60 requests per hour; a cached index is served instead when
    /// one exists.
    RateLimited { url: String },
    /// The server answered with a non-2xx status.
    Http { status: u16, url: String },
    /// curl exited non-zero for any other reason.
    Curl { code: i32, message: String },
    /// A local filesystem operation failed.
    Io(String),
    /// The response was not the JSON or SOFA the caller required.
    Data(String),
}

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CurlMissing => write!(
                f,
                "curl is not installed on PATH: the AutoEq catalogue and the HUTUBS download \
                 need it (this app has no built-in HTTP client)"
            ),
            Self::Offline(detail) => write!(f, "network unavailable: {detail}"),
            Self::Timeout { url } => write!(f, "request timed out: {url}"),
            Self::RateLimited { url } => write!(
                f,
                "GitHub API rate limit exceeded (unauthenticated requests allow 60 per hour); \
                 showing the cached index when one exists — {url}"
            ),
            Self::Http { status, url } => write!(f, "HTTP {status} for {url}"),
            Self::Curl { code, message } => write!(f, "curl exited {code}: {message}"),
            Self::Io(message) => write!(f, "file I/O failed: {message}"),
            Self::Data(message) => write!(f, "unexpected response: {message}"),
        }
    }
}

impl std::error::Error for NetError {}

/// One HTTP GET, abstracted so the parsers, cache and download paths can be
/// tested without spawning a process. The real implementation is
/// [`CurlTransport`]; the UI only ever constructs that one.
pub trait Transport {
    /// Fetch `url` and return its body. `max_time_s` is the `curl --max-time`
    /// deadline in the real implementation and is ignored by fixtures.
    fn get(&self, url: &str, max_time_s: u64) -> Result<Vec<u8>, NetError>;
}

/// The real transport: one `curl` child process per request.
#[derive(Clone, Copy, Debug, Default)]
pub struct CurlTransport;

impl Transport for CurlTransport {
    fn get(&self, url: &str, max_time_s: u64) -> Result<Vec<u8>, NetError> {
        http_get(url, max_time_s)
    }
}

/// A fetched listing together with when it was fetched and, when a refresh
/// failed, the typed failure that made the cached copy the answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Listing<T> {
    pub value: T,
    /// Unix seconds when the network fetch that produced `value` succeeded.
    pub fetched_at_unix: u64,
    /// `Some(typed error)` when `value` came from the cache because the
    /// refresh failed. The UI labels this; it is never a silent fallback.
    pub stale: Option<String>,
}

impl<T> Listing<T> {
    /// Age of the listing in seconds, saturating at zero.
    pub fn age_s(&self, now_unix: u64) -> u64 {
        now_unix.saturating_sub(self.fetched_at_unix)
    }
}

/// Probe `curl` on `PATH`. Returns its first `--version` line, or the typed
/// reason it cannot be used.
pub fn probe_curl() -> Result<String, NetError> {
    let output = match Command::new("curl").arg("--version").output() {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(NetError::CurlMissing);
        }
        Err(error) => return Err(NetError::Io(format!("spawn curl: {error}"))),
    };
    if !output.status.success() {
        return Err(NetError::Curl {
            code: output.status.code().unwrap_or(-1),
            message: stderr_snippet(&output.stderr),
        });
    }
    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .unwrap_or("curl")
        .trim()
        .to_string();
    Ok(if line.is_empty() {
        "curl".to_string()
    } else {
        line
    })
}

/// The AutoEq sources: every directory under the repository's `results/`.
///
/// A source is a publisher (oratory1990, Innerfidelity, …); its tree holds the
/// model directories with the `ParametricEQ.txt` and `.csv` files. The list is
/// always read from the API, never hardcoded.
pub fn load_sources(now_unix: u64) -> Result<Listing<Vec<String>>, NetError> {
    load_sources_with(&CurlTransport, &index_cache_dir(), now_unix)
}

/// [`load_sources`] with an explicit transport and cache root (tests).
pub fn load_sources_with(
    transport: &dyn Transport,
    cache_root: &Path,
    now_unix: u64,
) -> Result<Listing<Vec<String>>, NetError> {
    match transport
        .get(&sources_url(), CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            let value = parse_sources_json(&bytes)?;
            Ok((bytes, value))
        }) {
        Ok((bytes, value)) => {
            // The cache is auxiliary: a read-only cache directory must not turn
            // a successful fetch into a failure.
            let _ = cache_write(cache_root, SOURCES_KEY, &bytes, now_unix);
            Ok(Listing {
                value,
                fetched_at_unix: now_unix,
                stale: None,
            })
        }
        Err(error) => match cache_read(cache_root, SOURCES_KEY) {
            Some((bytes, fetched_at_unix)) => match parse_sources_json(&bytes) {
                Ok(value) => Ok(Listing {
                    value,
                    fetched_at_unix,
                    stale: Some(error.to_string()),
                }),
                Err(_) => Err(error),
            },
            None => Err(error),
        },
    }
}

/// One AutoEq source's model listing, cached with the same stale-labelled
/// fallback as [`load_sources`].
pub fn load_tree(source: &str, now_unix: u64) -> Result<Listing<TreeListing>, NetError> {
    load_tree_with(&CurlTransport, &index_cache_dir(), source, now_unix)
}

/// [`load_tree`] with an explicit transport and cache root (tests).
pub fn load_tree_with(
    transport: &dyn Transport,
    cache_root: &Path,
    source: &str,
    now_unix: u64,
) -> Result<Listing<TreeListing>, NetError> {
    validate_source(source)?;
    let key = tree_cache_key(source);
    let fetched = transport
        .get(&tree_url(source), CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            let listing = parse_tree_json(source, &bytes)?;
            if listing.truncated {
                return Err(NetError::Data(format!(
                    "GitHub truncated the `results/{source}` tree; the model list would be \
                     incomplete"
                )));
            }
            Ok((bytes, listing))
        });
    match fetched {
        Ok((bytes, value)) => {
            let _ = cache_write(cache_root, &key, &bytes, now_unix);
            Ok(Listing {
                value,
                fetched_at_unix: now_unix,
                stale: None,
            })
        }
        Err(error) => match cache_read(cache_root, &key) {
            Some((bytes, fetched_at_unix)) => match parse_tree_json(source, &bytes) {
                Ok(value) if !value.truncated => Ok(Listing {
                    value,
                    fetched_at_unix,
                    stale: Some(error.to_string()),
                }),
                _ => Err(error),
            },
            None => Err(error),
        },
    }
}

/// One AutoEq source's raw measurement files, cached with the same
/// stale-labelled fallback as [`load_tree`]. The tree lists the published
/// `data/<form>/<model>.csv` files; `name_index.tsv` supplies each measurement's
/// `rig`. A missing rig index is not fatal — the entries stay listed but their
/// fixture identity is empty, which the ensemble gate refuses rather than
/// guessing a rig.
pub fn load_measurements(
    source: &str,
    now_unix: u64,
) -> Result<Listing<MeasurementListing>, NetError> {
    load_measurements_with(&CurlTransport, &index_cache_dir(), source, now_unix)
}

/// [`load_measurements`] with an explicit transport and cache root (tests).
pub fn load_measurements_with(
    transport: &dyn Transport,
    cache_root: &Path,
    source: &str,
    now_unix: u64,
) -> Result<Listing<MeasurementListing>, NetError> {
    validate_source(source)?;
    let tree_key = format!("measurements-tree-{}", encode_segment(source));
    let index_key = format!("measurements-index-{}", encode_segment(source));

    let tree_fetch = transport
        .get(&measurement_tree_url(source), CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            let tree = parse_measurement_tree_json(&bytes)?;
            if tree.truncated {
                return Err(NetError::Data(format!(
                    "GitHub truncated the `measurements/{source}/data` tree; the raw measurement \
                     list would be incomplete"
                )));
            }
            Ok((bytes, tree))
        });
    let (tree, tree_stale) = match tree_fetch {
        Ok((bytes, tree)) => {
            let _ = cache_write(cache_root, &tree_key, &bytes, now_unix);
            (tree, None)
        }
        Err(error) => match cache_read(cache_root, &tree_key) {
            Some((bytes, _)) => match parse_measurement_tree_json(&bytes) {
                Ok(tree) if !tree.truncated => (tree, Some(error.to_string())),
                _ => return Err(error),
            },
            None => return Err(error),
        },
    };

    let index_fetch = transport
        .get(&name_index_url(source), CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            let rows = parse_name_index_tsv(&bytes)?;
            Ok((bytes, rows))
        });
    let (rows, index_note) = match index_fetch {
        Ok((bytes, rows)) => {
            let _ = cache_write(cache_root, &index_key, &bytes, now_unix);
            (rows, None)
        }
        Err(error) => match cache_read(cache_root, &index_key) {
            Some((bytes, _)) => match parse_name_index_tsv(&bytes) {
                Ok(rows) => (rows, Some(format!("rig index cached: {error}"))),
                Err(_) => (Vec::new(), Some(format!("no rig index: {error}"))),
            },
            None => (Vec::new(), Some(format!("no rig index: {error}"))),
        },
    };

    let entries = join_measurement_index(source, &rows, &tree);
    let stale = match (tree_stale, &index_note) {
        (Some(tree), Some(index)) => Some(format!("{tree}; {index}")),
        (Some(tree), None) => Some(tree),
        (None, Some(index)) => Some(index.clone()),
        (None, None) => None,
    };
    Ok(Listing {
        value: MeasurementListing {
            entries,
            source_ref: tree.source_ref,
            truncated: tree.truncated,
            index_note,
        },
        fetched_at_unix: now_unix,
        stale,
    })
}

/// Parse one AutoEq `measurements/<source>/name_index.tsv`.
///
/// The verified header (2026-12-03) is
/// `url<TAB>source_name<TAB>name<TAB>form<TAB>rig`; rows whose `form` is
/// `ignore` are not measurements. The `rig` value is the fixture identity the
/// ensemble gate needs, and duplicate rows (the same measurement indexed under
/// two download URLs) are kept here and collapsed by [`join_measurement_index`].
pub fn parse_name_index_tsv(bytes: &[u8]) -> Result<Vec<NameIndexRow>, NetError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| NetError::Data("name_index.tsv is not UTF-8 text".to_string()))?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| NetError::Data("name_index.tsv is empty".to_string()))?;
    let columns: Vec<&str> = header.split('\t').map(str::trim).collect();
    let column = |name: &str| {
        columns
            .iter()
            .position(|column| column.eq_ignore_ascii_case(name))
    };
    let name_col = column("name")
        .ok_or_else(|| NetError::Data("name_index.tsv has no `name` column".to_string()))?;
    let form_col = column("form");
    let rig_col = column("rig");
    let source_col = column("source_name");
    let mut rows = Vec::new();
    for line in lines {
        let cells: Vec<&str> = line.split('\t').collect();
        let get = |index: Option<usize>| index.and_then(|index| cells.get(index)).copied();
        let name = get(Some(name_col)).unwrap_or("").trim();
        let form = get(form_col).unwrap_or("").trim();
        if name.is_empty() || form.eq_ignore_ascii_case("ignore") {
            continue;
        }
        rows.push(NameIndexRow {
            name: name.to_string(),
            form: form.to_string(),
            rig: get(rig_col).unwrap_or("").trim().to_string(),
            source_name: get(source_col).unwrap_or("").trim().to_string(),
        });
    }
    Ok(rows)
}

/// A `measurements/<source>/data` tree listing: the published CSV files and
/// the tree object SHA they were fetched at.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeasurementTree {
    /// `<form>/<model>.csv` paths, sorted.
    pub csv_paths: Vec<String>,
    /// The tree object SHA.
    pub source_ref: String,
    /// GitHub's `truncated` flag.
    pub truncated: bool,
}

/// Parse the `measurements/<source>/data` Git tree JSON (paths are relative to
/// `data/`, as the per-source results tree endpoint is).
pub fn parse_measurement_tree_json(bytes: &[u8]) -> Result<MeasurementTree, NetError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| NetError::Data(format!("measurement tree is not JSON: {error}")))?;
    let tree = value
        .get("tree")
        .and_then(|tree| tree.as_array())
        .ok_or_else(|| NetError::Data("measurement tree JSON has no `tree` array".to_string()))?;
    let truncated = value
        .get("truncated")
        .and_then(|flag| flag.as_bool())
        .unwrap_or(false);
    let source_ref = value
        .get("sha")
        .and_then(|sha| sha.as_str())
        .filter(|sha| !sha.is_empty())
        .ok_or_else(|| {
            NetError::Data("measurement tree carries no `sha` for the source commit".to_string())
        })?
        .to_string();
    let mut csv_paths = Vec::new();
    for entry in tree {
        if entry.get("type").and_then(|kind| kind.as_str()) != Some("blob") {
            continue;
        }
        let Some(path) = entry.get("path").and_then(|path| path.as_str()) else {
            continue;
        };
        if path.ends_with(".csv") && path.split('/').count() == 2 {
            csv_paths.push(path.to_string());
        }
    }
    csv_paths.sort();
    csv_paths.dedup();
    Ok(MeasurementTree {
        csv_paths,
        source_ref,
        truncated,
    })
}

/// Join `name_index.tsv` rows to the published CSV paths. A row without a form
/// directory is matched to the unique `<any-form>/<name>.csv`; a row with no
/// published CSV is dropped (the index lists some measurements AutoEq did not
/// redistribute). Duplicate rows collapse to one entry, preferring a non-empty
/// rig.
pub fn join_measurement_index(
    source: &str,
    rows: &[NameIndexRow],
    tree: &MeasurementTree,
) -> Vec<MeasurementEntry> {
    let published: std::collections::BTreeSet<&str> =
        tree.csv_paths.iter().map(String::as_str).collect();
    let mut entries: std::collections::BTreeMap<String, MeasurementEntry> =
        std::collections::BTreeMap::new();
    for row in rows {
        if row.name.trim().is_empty() {
            continue;
        }
        let path = if row.form.trim().is_empty() {
            let suffix = format!("/{}.csv", row.name);
            tree.csv_paths
                .iter()
                .find(|path| path.ends_with(&suffix))
                .cloned()
        } else {
            let path = format!("{}/{}.csv", row.form.trim(), row.name);
            published.contains(path.as_str()).then_some(path)
        };
        let Some(tree_path) = path else {
            continue;
        };
        let form = tree_path
            .split_once('/')
            .map(|(form, _)| form.to_string())
            .unwrap_or_default();
        let entry = MeasurementEntry {
            source: source.to_string(),
            name: row.name.trim().to_string(),
            form,
            rig: row.rig.trim().to_string(),
            tree_path: tree_path.clone(),
            source_ref: tree.source_ref.clone(),
        };
        match entries.get(&tree_path) {
            Some(existing) if !existing.rig.trim().is_empty() => {}
            _ => {
                entries.insert(tree_path, entry);
            }
        }
    }
    let mut entries: Vec<MeasurementEntry> = entries.into_values().collect();
    entries.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.tree_path.cmp(&b.tree_path))
    });
    entries
}

/// One Squiglink database's `phone_book.json` and `config.js`, cached with the
/// same stale-labelled fallback as [`load_sources`].
pub fn load_squiglink_catalogue(
    base: &str,
    now_unix: u64,
) -> Result<Listing<SquiglinkCatalogue>, NetError> {
    load_squiglink_catalogue_with(&CurlTransport, &index_cache_dir(), base, now_unix)
}

/// [`load_squiglink_catalogue`] with an explicit transport and cache root.
pub fn load_squiglink_catalogue_with(
    transport: &dyn Transport,
    cache_root: &Path,
    base: &str,
    now_unix: u64,
) -> Result<Listing<SquiglinkCatalogue>, NetError> {
    let base = normalize_squiglink_base(base)?;
    let mut notes = Vec::new();
    let config = match transport
        .get(&format!("{base}/config.js"), CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            std::str::from_utf8(&bytes)
                .map(parse_squiglink_config)
                .map_err(|_| NetError::Data("config.js is not UTF-8 text".to_string()))
        }) {
        Ok(config) => config,
        Err(error) => {
            notes.push(format!(
                "config.js unavailable, using the data/ default: {error}"
            ));
            SquiglinkConfig::default()
        }
    };
    let key = format!(
        "squiglink-{}",
        base.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            })
            .collect::<String>()
    );
    let phone_url = format!(
        "{base}/{}/phone_book.json",
        config.dir.trim_end_matches('/')
    );
    let fetch = transport
        .get(&phone_url, CATALOG_TIMEOUT_S)
        .and_then(|bytes| {
            let models = parse_squiglink_phone_book(&bytes)?;
            Ok((bytes, models))
        });
    let (models, stale_fetch) = match fetch {
        Ok((bytes, models)) => {
            let _ = cache_write(cache_root, &key, &bytes, now_unix);
            (models, None)
        }
        Err(error) => match cache_read(cache_root, &key) {
            Some((bytes, _)) => match parse_squiglink_phone_book(&bytes) {
                Ok(models) => (models, Some(error.to_string())),
                Err(_) => return Err(error),
            },
            None => return Err(error),
        },
    };
    if let Some(error) = stale_fetch {
        notes.push(error);
    }
    Ok(Listing {
        value: SquiglinkCatalogue {
            base,
            config,
            models,
        },
        fetched_at_unix: now_unix,
        stale: (!notes.is_empty()).then(|| notes.join("; ")),
    })
}

/// Normalize a Squiglink database origin: HTTPS only (the transport refuses
/// other schemes), no whitespace, no trailing slash.
pub fn normalize_squiglink_base(base: &str) -> Result<String, NetError> {
    let trimmed = base.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("https://").ok_or_else(|| {
        NetError::Data("a Squiglink database must be an https:// origin".to_string())
    })?;
    if rest.is_empty()
        || rest.chars().any(|c| c.is_whitespace() || c.is_control())
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
    {
        return Err(NetError::Data(format!(
            "`{base}` is not a plain https origin"
        )));
    }
    Ok(trimmed.to_string())
}

/// Parse the frontend's `config.js`: `DIR`, `default_channels` and
/// `num_samples`. The parser reads the literals after each named assignment;
/// unrelated settings and comments are ignored, and any unreadable setting
/// keeps its default.
pub fn parse_squiglink_config(text: &str) -> SquiglinkConfig {
    let mut config = SquiglinkConfig::default();
    if let Some(value) = js_assignment(text, "DIR")
        && let Some(dir) = js_string_literal(value)
        && let Some(dir) = normalize_measurement_dir(&dir)
    {
        config.dir = dir;
    }
    if let Some(value) = js_assignment(text, "default_channels") {
        let channels = js_array_strings(value);
        if !channels.is_empty() {
            config.channels = channels;
        }
    }
    if let Some(value) = js_assignment(text, "num_samples") {
        config.num_samples = js_unsigned(value);
    }
    config
}

/// Parse `phone_book.json`. Brands carry a `name` and optional `suffix`;
/// each phone is either a bare name or an object with `name`/`file` (string or
/// array) and an optional `suffix` array. Every file becomes one selectable
/// model; the frontend appends ` L.txt` / ` R.txt` (and `1..n` samples) to the
/// file stem.
pub fn parse_squiglink_phone_book(bytes: &[u8]) -> Result<Vec<SquiglinkModel>, NetError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| NetError::Data(format!("phone_book.json is not JSON: {error}")))?;
    let brands = value
        .as_array()
        .ok_or_else(|| NetError::Data("phone_book.json is not a JSON array".to_string()))?;
    let mut models = Vec::new();
    for brand in brands {
        let brand_name = brand
            .get("name")
            .and_then(|name| name.as_str())
            .unwrap_or("")
            .trim();
        let brand_suffix = brand
            .get("suffix")
            .and_then(|suffix| suffix.as_str())
            .unwrap_or("")
            .trim();
        let brand_label = match (brand_name, brand_suffix) {
            ("", "") => continue,
            (name, "") => name.to_string(),
            ("", suffix) => suffix.to_string(),
            (name, suffix) => format!("{name} {suffix}"),
        };
        let Some(phones) = brand.get("phones").and_then(|phones| phones.as_array()) else {
            continue;
        };
        for phone in phones {
            let (names, files, suffixes) = match phone {
                serde_json::Value::String(name) => {
                    (vec![name.clone()], vec![name.clone()], Vec::new())
                }
                serde_json::Value::Object(_) => {
                    let names = string_or_array(phone.get("name"));
                    let files = {
                        let files = string_or_array(phone.get("file"));
                        if files.is_empty() {
                            names.clone()
                        } else {
                            files
                        }
                    };
                    let suffixes = string_or_array(phone.get("suffix"));
                    (names, files, suffixes)
                }
                _ => continue,
            };
            for (index, file) in files.iter().enumerate() {
                let file = file.trim();
                if file.is_empty() {
                    continue;
                }
                let base_name = names
                    .get(index)
                    .or_else(|| names.first())
                    .map(|name| name.trim())
                    .filter(|name| !name.is_empty())
                    .unwrap_or(file);
                let suffix = suffixes
                    .get(index)
                    .map(|suffix| suffix.trim())
                    .unwrap_or("");
                let name = if suffix.is_empty() {
                    base_name.to_string()
                } else {
                    format!("{base_name} {suffix}")
                };
                models.push(SquiglinkModel {
                    brand: brand_label.clone(),
                    name,
                    file: file.to_string(),
                });
            }
        }
    }
    models.sort_by(|a, b| {
        a.brand
            .to_lowercase()
            .cmp(&b.brand.to_lowercase())
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
            .then_with(|| a.file.cmp(&b.file))
    });
    models.dedup_by(|a, b| a.brand == b.brand && a.name == b.name && a.file == b.file);
    if models.is_empty() {
        return Err(NetError::Data(
            "phone_book.json carried no models".to_string(),
        ));
    }
    Ok(models)
}

/// The raw URL of one Squiglink measurement file.
pub fn squiglink_url(base: &str, dir: &str, name: &str) -> String {
    let mut url = base.trim_end_matches('/').to_string();
    for segment in dir.split('/').filter(|segment| !segment.is_empty()) {
        url.push('/');
        url.push_str(&encode_segment(segment));
    }
    url.push('/');
    url.push_str(&encode_segment(name));
    url
}

/// The measurement file name for one ear and reseating: `B27 L.txt`,
/// `B27 L2.txt`, or `B27.txt` when the source names no ear.
pub fn squiglink_file_name(file: &str, ear: MeasurementEar, reseat: Option<u32>) -> String {
    let stem = file.trim();
    match (ear.token(), reseat) {
        (Some(token), Some(sample)) => format!("{stem} {token}{sample}.txt"),
        (Some(token), None) => format!("{stem} {token}.txt"),
        (None, Some(sample)) => format!("{stem} {sample}.txt"),
        (None, None) => format!("{stem}.txt"),
    }
}

fn normalize_measurement_dir(dir: &str) -> Option<String> {
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return Some("data/".to_string());
    }
    if trimmed.starts_with('/')
        || trimmed
            .split('/')
            .any(|segment| segment == ".." || segment == ".")
        || trimmed.contains('\\')
    {
        return None;
    }
    Some(format!("{}/", trimmed.trim_end_matches('/')))
}

fn string_or_array(value: Option<&serde_json::Value>) -> Vec<String> {
    match value {
        Some(serde_json::Value::String(text)) => vec![text.clone()],
        Some(serde_json::Value::Array(values)) => values
            .iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// The literal after a JavaScript `name =` assignment, if present. Only an
/// exact identifier match counts, so `default_channels` is not read as
/// `channels`.
fn js_assignment<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let mut start = 0;
    while let Some(offset) = text[start..].find(key) {
        let at = start + offset;
        let before_ok = text[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        // A commented-out assignment must not win over the live one.
        let line_start = text[..at].rfind('\n').map_or(0, |line| line + 1);
        let commented = text[line_start..at].contains("//");
        let after = text[at + key.len()..].trim_start();
        if before_ok
            && !commented
            && let Some(rest) = after.strip_prefix('=')
            && !rest.starts_with('=')
        {
            return Some(rest.trim_start());
        }
        start = at + key.len();
    }
    None
}

fn js_string_literal(value: &str) -> Option<String> {
    let quote = value.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &value[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

fn js_array_strings(value: &str) -> Vec<String> {
    let mut strings = Vec::new();
    let mut rest = value;
    while let Some(open) = rest.find(['"', '\'']) {
        let quote = rest.as_bytes()[open] as char;
        let after = &rest[open + 1..];
        let Some(close) = after.find(quote) else {
            break;
        };
        strings.push(after[..close].to_string());
        rest = &after[close + 1..];
        if rest.trim_start().starts_with(']') {
            break;
        }
    }
    strings
}

fn js_unsigned(value: &str) -> Option<u32> {
    let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok().filter(|number: &u32| *number > 0)
}

/// One model directory: the source publisher, the form factor, the model name
/// and the two files the repository publishes for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    /// `results/<source>` directory name.
    pub source: String,
    /// The form-factor directory (`over-ear`, `in-ear`, `GRAS 43AG-7 over-ear`, …).
    pub form_factor: String,
    /// The model directory name, which is also the file stem of both downloads.
    pub model: String,
    /// `<form factor>/<model>`.
    pub dir: String,
    /// `<dir>/<model> ParametricEQ.txt` (some older trees use `<dir>/ParametricEQ.txt`).
    pub eq_path: String,
    /// The sibling `<dir>/<model>.csv` `frequency,raw` export, when published.
    pub csv_path: Option<String>,
    /// The Git tree object SHA GitHub reported for `results/<source>` when the
    /// listing was fetched; the commit the downloads are pinned to.
    pub source_ref: String,
}

impl ModelEntry {
    /// The row label: model first, form factor second.
    pub fn display(&self) -> String {
        format!("{} · {}", self.model, self.form_factor)
    }

    /// A stable identity for selection/collection across source switches.
    pub fn key(&self) -> String {
        format!("{}\u{1}{}", self.source, self.eq_path)
    }

    /// The tree-relative path of the requested file.
    pub fn rel_path(&self, kind: DownloadKind) -> Result<&str, NetError> {
        match kind {
            DownloadKind::Eq => Ok(&self.eq_path),
            DownloadKind::Csv => self.csv_path.as_deref().ok_or_else(|| {
                NetError::Data(format!(
                    "`{}` publishes no `.csv` in this source",
                    self.display()
                ))
            }),
        }
    }

    /// The raw URL of the requested file.
    pub fn url(&self, kind: DownloadKind) -> Result<String, NetError> {
        let path = self.rel_path(kind)?;
        Ok(match kind {
            DownloadKind::Eq => eq_url(&self.source, path),
            DownloadKind::Csv => csv_url(&self.source, path),
        })
    }
}

/// One AutoEq source's model listing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TreeListing {
    /// One entry per published `ParametricEQ.txt`, sorted by model name.
    pub entries: Vec<ModelEntry>,
    /// GitHub's `truncated` flag; the fetch refuses a truncated listing.
    pub truncated: bool,
}

/// The two files downloaded per model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownloadKind {
    /// The AutoEq parametric EQ preset.
    Eq,
    /// The `frequency,raw` measurement export for the ensemble parser.
    Csv,
}

impl DownloadKind {
    /// The file kind as shown in the UI and recorded in metadata.
    pub fn label(self) -> &'static str {
        match self {
            Self::Eq => "ParametricEQ.txt",
            Self::Csv => "CSV",
        }
    }
}

/// Which parser accepts one raw measurement file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasurementKind {
    /// AutoEq's `measurements/**/frequency,raw` CSV.
    AutoEqCsv,
    /// Squiglink's headerless measurement text (`B27 L.txt`).
    SquiglinkText,
}

impl MeasurementKind {
    /// The format label the status rows and sidecar use.
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoEqCsv => "AutoEq measurement CSV",
            Self::SquiglinkText => "Squiglink measurement text",
        }
    }
}

/// The ear one measurement file describes. AutoEq publishes one unnamed
/// measurement per model; Squiglink names the ear in every file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasurementEar {
    /// Left ear (`L` / `Left` token).
    Left,
    /// Right ear (`R` / `Right` token).
    Right,
    /// No ear token (AutoEq's one file per model, or an unnamed export).
    Unspecified,
}

impl MeasurementEar {
    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
            Self::Unspecified => "Unspecified",
        }
    }

    /// The `L`/`R` token Squiglink puts in a file name.
    pub fn token(self) -> Option<&'static str> {
        match self {
            Self::Left => Some("L"),
            Self::Right => Some("R"),
            Self::Unspecified => None,
        }
    }

    /// Classify a `name_index.tsv` form/ear-ish token, or `None`.
    pub fn from_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "l" | "left" => Some(Self::Left),
            "r" | "right" => Some(Self::Right),
            _ => None,
        }
    }
}

/// One raw measurement file a catalogue model publishes, with the identity a
/// bake needs: the rig (`fixture` + `setup`), the ear and the reseating.
///
/// AutoEq's `measurements/<source>/name_index.tsv` carries the `rig` column;
/// the source directory is the setup. Squiglink publishes no rig string — the
/// database itself is one measurer's setup, so its host is the fixture and
/// `setup` records `squiglink` beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementRef {
    /// Publisher or database display name (`oratory1990`, `crinacle.squig.link`).
    pub source: String,
    /// The setup identity: the AutoEq source directory, or the Squiglink host.
    pub setup: String,
    /// The fixture identity from the catalogue (`GRAS 45BC-10`, `711`, host).
    /// Empty when the catalogue carries no rig for this measurement.
    pub fixture: String,
    /// Model name as published.
    pub model: String,
    /// AutoEq form-factor directory (`over-ear`, `in-ear`); `None` for Squiglink.
    pub form: Option<String>,
    /// Ear, when the source names it.
    pub ear: MeasurementEar,
    /// Reseating/sample number (`L1` → 1); `None` for a single export.
    pub reseat: Option<u32>,
    /// The parser this file needs.
    pub kind: MeasurementKind,
    /// Raw download URL.
    pub url: String,
    /// Destination relative to the AutoEq cache root.
    pub cache_rel: String,
    /// The tree SHA the AutoEq listing was fetched at (empty for Squiglink).
    pub source_ref: String,
}

impl MeasurementRef {
    /// A row label naming the model, source, rig, ear and reseating.
    pub fn label(&self) -> String {
        let mut label = format!("{} · {}", self.model, self.source);
        if !self.fixture.trim().is_empty() {
            label.push_str(&format!(" · {}", self.fixture.trim()));
        }
        // The final token is `L`, `R`, `L1`, `R2` … so the ensemble panel's
        // channel classifier (`EnsembleChannel::from_name`) groups the rows.
        match (self.ear, self.reseat) {
            (MeasurementEar::Unspecified, _) => {}
            (ear, Some(reseat)) => label.push_str(&format!(
                " · {}{reseat}",
                ear.token().unwrap_or(ear.label())
            )),
            (ear, None) => label.push_str(&format!(" · {}", ear.token().unwrap_or(ear.label()))),
        }
        label
    }

    /// The non-empty fixture string, or `None`.
    pub fn fixture_id(&self) -> Option<&str> {
        let fixture = self.fixture.trim();
        (!fixture.is_empty()).then_some(fixture)
    }
}

/// One row of AutoEq's `measurements/<source>/name_index.tsv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameIndexRow {
    /// The measurement's display name (also the file stem in `data/`).
    pub name: String,
    /// Form factor directory (`over-ear`, `in-ear`, `earbud`), or `ignore`.
    pub form: String,
    /// The `rig` column: the fixture the source measured on.
    pub rig: String,
    /// The source's own file name (`source_name`), informational.
    pub source_name: String,
}

/// One AutoEq source's raw measurement files, joined from the `data/` tree
/// listing and the `name_index.tsv` rig metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeasurementListing {
    /// One entry per published `<form>/<model>.csv` with a non-ignore index row.
    pub entries: Vec<MeasurementEntry>,
    /// The tree object SHA the listing was fetched at.
    pub source_ref: String,
    /// GitHub's `truncated` flag; a truncated listing is refused by the loader.
    pub truncated: bool,
    /// Why the rig index is missing or stale, when it is.
    pub index_note: Option<String>,
}

impl MeasurementListing {
    /// The entry whose model matches `name` case-insensitively, if any.
    pub fn for_model(&self, name: &str) -> Option<&MeasurementEntry> {
        let wanted = name.trim().to_lowercase();
        self.entries
            .iter()
            .find(|entry| entry.name.trim().to_lowercase() == wanted)
    }

    /// Every raw measurement ref published for `name`.
    pub fn refs_for_model(&self, name: &str) -> Vec<MeasurementRef> {
        self.for_model(name)
            .map(MeasurementEntry::refs)
            .unwrap_or_default()
    }
}

/// One published raw measurement file of an AutoEq source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementEntry {
    /// `measurements/<source>` directory name.
    pub source: String,
    /// Model name from `name_index.tsv`.
    pub name: String,
    /// Form factor directory.
    pub form: String,
    /// The `rig` column (empty when unknown).
    pub rig: String,
    /// `<form>/<name>.csv` inside `measurements/<source>/data`.
    pub tree_path: String,
    /// The `data/` tree object SHA.
    pub source_ref: String,
}

impl MeasurementEntry {
    /// The one measurement ref this AutoEq entry publishes.
    pub fn refs(&self) -> Vec<MeasurementRef> {
        vec![MeasurementRef {
            source: self.source.clone(),
            setup: self.source.clone(),
            fixture: self.rig.clone(),
            model: self.name.clone(),
            form: Some(self.form.clone()),
            ear: MeasurementEar::Unspecified,
            reseat: None,
            kind: MeasurementKind::AutoEqCsv,
            url: measurement_url(&self.source, &self.tree_path),
            cache_rel: format!("measurements/{}/data/{}", self.source, self.tree_path),
            source_ref: self.source_ref.clone(),
        }]
    }
}

/// One model in a Squiglink database's `phone_book.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquiglinkModel {
    /// Brand display name (including its `suffix`, when published).
    pub brand: String,
    /// Model display name (name plus variant suffix, when published).
    pub name: String,
    /// The file stem the per-ear/per-sample files are built from.
    pub file: String,
}

impl SquiglinkModel {
    /// A stable selection key across catalogue reloads.
    pub fn key(&self) -> String {
        format!("{}\u{1}{}\u{1}{}", self.brand, self.name, self.file)
    }

    /// Row label: brand, model, file stem.
    pub fn display(&self) -> String {
        format!("{} {}", self.brand, self.name)
    }
}

/// The Squiglink frontend settings that decide where measurements live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquiglinkConfig {
    /// Measurement directory relative to the database origin (`data/`).
    pub dir: String,
    /// Channel tokens (`L`, `R`).
    pub channels: Vec<String>,
    /// Samples per channel; `None` means one unnamed export per ear.
    pub num_samples: Option<u32>,
}

impl Default for SquiglinkConfig {
    fn default() -> Self {
        Self {
            dir: "data/".to_string(),
            channels: vec!["L".to_string(), "R".to_string()],
            num_samples: None,
        }
    }
}

/// One Squiglink database: its origin, frontend config and published models.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquiglinkCatalogue {
    /// Normalized origin (`https://crinacle.squig.link`, no trailing slash).
    pub base: String,
    /// `config.js` settings.
    pub config: SquiglinkConfig,
    /// Every model in `phone_book.json`.
    pub models: Vec<SquiglinkModel>,
}

impl SquiglinkCatalogue {
    /// The host of the database origin, the fixture identity Squiglink can
    /// offer (the database is one measurer's setup; the frontend publishes no
    /// separate rig string).
    pub fn host(&self) -> String {
        self.base
            .split_once("://")
            .map_or(self.base.as_str(), |(_, rest)| rest)
            .split('/')
            .next()
            .unwrap_or(&self.base)
            .to_string()
    }

    /// Every per-ear/per-sample measurement ref for one model. The names
    /// follow the official frontend's `DIR` + `<file> <channel><sample>.txt`
    /// layout (`B27 L.txt`; multiple seatings `B27 L1.txt` … `B27 L3.txt`).
    pub fn refs_for(&self, model: &SquiglinkModel) -> Vec<MeasurementRef> {
        let host = self.host();
        let mut refs = Vec::new();
        let samples: Vec<Option<u32>> = match self.config.num_samples {
            Some(count) if count > 0 => (1..=count).map(Some).collect(),
            _ => vec![None],
        };
        for channel in &self.config.channels {
            let ear = MeasurementEar::from_token(channel).unwrap_or(MeasurementEar::Unspecified);
            for sample in &samples {
                let name = squiglink_file_name(&model.file, ear, *sample);
                let url = squiglink_url(&self.base, &self.config.dir, &name);
                let cache_rel = format!("squiglink/{host}/{name}");
                refs.push(MeasurementRef {
                    source: host.clone(),
                    setup: host.clone(),
                    fixture: host.clone(),
                    model: model.display(),
                    form: None,
                    ear,
                    reseat: *sample,
                    kind: MeasurementKind::SquiglinkText,
                    url,
                    cache_rel,
                    source_ref: String::new(),
                });
            }
        }
        refs.sort_by(|a, b| {
            let ear = |ear: MeasurementEar| match ear {
                MeasurementEar::Left => 0,
                MeasurementEar::Right => 1,
                MeasurementEar::Unspecified => 2,
            };
            ear(a.ear)
                .cmp(&ear(b.ear))
                .then_with(|| a.reseat.cmp(&b.reseat))
        });
        refs
    }
}

/// One file that was downloaded, with the provenance recorded beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadRecord {
    pub kind: DownloadKind,
    pub source: String,
    /// `<form factor>/<model>/<file>` inside the source tree.
    pub tree_path: String,
    pub url: String,
    /// The tool's repository and ref (`jaakkopasanen/AutoEq`, `master`) are
    /// constants; this is the tree object SHA for `results/<source>`.
    pub source_ref: String,
    /// When the bytes were fetched, in Unix seconds.
    pub fetched_at_unix: u64,
    pub sha256: String,
    pub path: PathBuf,
}

/// The outcome of downloading a selection: saved files and per-file failures.
/// A failure never aborts the batch; it is reported instead.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DownloadBatch {
    pub records: Vec<DownloadRecord>,
    pub errors: Vec<String>,
}

/// Parse the GitHub contents JSON for `results/`: keep the directories,
/// sorted and unique. A file entry (`INDEX.md`) is not a source.
pub fn parse_sources_json(bytes: &[u8]) -> Result<Vec<String>, NetError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| NetError::Data(format!("source listing is not JSON: {error}")))?;
    let array = value
        .as_array()
        .ok_or_else(|| NetError::Data("source listing is not a JSON array".to_string()))?;
    let mut names = Vec::new();
    for entry in array {
        if entry.get("type").and_then(|kind| kind.as_str()) != Some("dir") {
            continue;
        }
        if let Some(name) = entry.get("name").and_then(|name| name.as_str())
            && !name.is_empty()
        {
            names.push(name.to_string());
        }
    }
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Err(NetError::Data(
            "the results listing carried no source directories".to_string(),
        ));
    }
    Ok(names)
}

/// Parse a Git tree JSON: every blob ending in `ParametricEQ.txt` becomes a
/// [`ModelEntry`], with the sibling `.csv` recorded when the tree lists it and
/// the tree object `sha` recorded as the download pin.
pub fn parse_tree_json(source: &str, bytes: &[u8]) -> Result<TreeListing, NetError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| NetError::Data(format!("tree is not JSON: {error}")))?;
    let tree = value
        .get("tree")
        .and_then(|tree| tree.as_array())
        .ok_or_else(|| NetError::Data("tree JSON has no `tree` array".to_string()))?;
    let truncated = value
        .get("truncated")
        .and_then(|flag| flag.as_bool())
        .unwrap_or(false);
    let source_ref = value
        .get("sha")
        .and_then(|sha| sha.as_str())
        .filter(|sha| !sha.is_empty())
        .ok_or_else(|| {
            NetError::Data("tree JSON carries no `sha` for the source commit".to_string())
        })?
        .to_string();
    let mut blobs: Vec<&str> = Vec::new();
    for entry in tree {
        if entry.get("type").and_then(|kind| kind.as_str()) != Some("blob") {
            continue;
        }
        if let Some(path) = entry.get("path").and_then(|path| path.as_str()) {
            blobs.push(path);
        }
    }
    let blob_set: std::collections::BTreeSet<&str> = blobs.iter().copied().collect();
    let mut entries = Vec::new();
    for path in &blobs {
        if !path.ends_with("ParametricEQ.txt") {
            continue;
        }
        let Some((dir, _file)) = path.rsplit_once('/') else {
            continue;
        };
        let Some((form_factor, rest)) = dir.split_once('/') else {
            continue;
        };
        let Some(model) = rest.rsplit('/').next().filter(|name| !name.is_empty()) else {
            continue;
        };
        if form_factor.is_empty() {
            continue;
        }
        let csv_path = format!("{dir}/{model}.csv");
        let csv_path = blob_set.contains(csv_path.as_str()).then_some(csv_path);
        entries.push(ModelEntry {
            source: source.to_string(),
            form_factor: form_factor.to_string(),
            model: model.to_string(),
            dir: dir.to_string(),
            eq_path: (*path).to_string(),
            csv_path,
            source_ref: source_ref.clone(),
        });
    }
    entries.sort_by(|a, b| {
        a.model
            .to_lowercase()
            .cmp(&b.model.to_lowercase())
            .then_with(|| a.eq_path.cmp(&b.eq_path))
    });
    Ok(TreeListing { entries, truncated })
}

/// Search a listing: case-insensitive, whitespace-tokenized, all tokens must
/// occur across the model, form factor and source. An empty query matches
/// every entry.
pub fn search_models(entries: &[ModelEntry], query: &str) -> Vec<usize> {
    let tokens: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    // Both switches make matching case-sensitive, so every lowercase query
    // stops matching; the second one exists so the HyprEQ coverage test has a
    // matching-specific perturbation.
    let case_sensitive = gui_sabotage("ABRAS_SABOTAGE_MODEL_SEARCH_CASE")
        || gui_sabotage("ABRAS_SABOTAGE_AUTOEQ_MODEL_MATCH");
    entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            if tokens.is_empty() {
                return true;
            }
            let haystack = format!("{} {} {}", entry.model, entry.form_factor, entry.source);
            let haystack = if case_sensitive {
                haystack
            } else {
                haystack.to_lowercase()
            };
            tokens.iter().all(|token| haystack.contains(token))
        })
        .map(|(index, _)| index)
        .collect()
}

/// The raw download URL for one file of one source. Every path segment is
/// percent-encoded, so model names with spaces and parentheses work:
/// `Apple AirPods (1st generation)` becomes
/// `Apple%20AirPods%20%281st%20generation%29`.
pub fn file_url(source: &str, tree_path: &str) -> String {
    let encoded: Vec<String> = tree_path.split('/').map(encode_segment).collect();
    format!(
        "{AUTOEQ_RAW}/results/{}/{}",
        encode_segment(source),
        encoded.join("/")
    )
}

/// The raw URL of one `ParametricEQ.txt`.
pub fn eq_url(source: &str, tree_path: &str) -> String {
    file_url(source, tree_path)
}

/// The raw URL of one source's `.csv` export.
pub fn csv_url(source: &str, tree_path: &str) -> String {
    file_url(source, tree_path)
}

/// The GitHub tree URL listing one source's raw `measurements/<source>/data`
/// files. Paths in the response are relative to `data/`, like the results tree.
pub fn measurement_tree_url(source: &str) -> String {
    format!(
        "{AUTOEQ_API}/git/trees/master:measurements/{}/data?recursive=1",
        encode_segment(source)
    )
}

/// The raw URL of one source's `measurements/<source>/name_index.tsv` (the
/// per-measurement rig metadata).
pub fn name_index_url(source: &str) -> String {
    format!(
        "{AUTOEQ_RAW}/measurements/{}/name_index.tsv",
        encode_segment(source)
    )
}

/// The raw URL of one file under `measurements/<source>/data`. The tree
/// endpoint's paths are relative to `data/`, and the published file lives one
/// level below the source directory (verified against
/// `raw.githubusercontent.com/.../measurements/oratory1990/data/over-ear/...`).
pub fn measurement_url(source: &str, tree_path: &str) -> String {
    let encoded: Vec<String> = tree_path.split('/').map(encode_segment).collect();
    format!(
        "{AUTOEQ_RAW}/measurements/{}/data/{}",
        encode_segment(source),
        encoded.join("/")
    )
}

/// The source's GitHub README (provenance and terms of use).
pub fn source_readme_url(source: &str) -> String {
    format!(
        "https://github.com/{AUTOEQ_REPO}/tree/{AUTOEQ_REF}/results/{}",
        encode_segment(source)
    )
}

/// The attribution line the panel shows and the metadata sidecar repeats.
pub fn credits_line(source: &str) -> String {
    format!(
        "Data & credits: measurements via AutoEq ({AUTOEQ_LICENSE}); source: {source}; see {}",
        source_readme_url(source)
    )
}

/// The destination of one AutoEq download under `root`, mirroring
/// `results/<source>/<tree path>`. Refuses absolute paths and `.`/`..`
/// segments so a tree listing can never escape the cache directory.
pub fn download_path(
    root: &Path,
    entry: &ModelEntry,
    kind: DownloadKind,
) -> Result<PathBuf, NetError> {
    validate_source(&entry.source)?;
    let relative = match kind {
        DownloadKind::Eq => entry.eq_path.as_str(),
        DownloadKind::Csv => entry.csv_path.as_deref().ok_or_else(|| {
            NetError::Data(format!(
                "`{}` publishes no `.csv` in this source",
                entry.display()
            ))
        })?,
    };
    validate_download_path(relative, kind)?;
    Ok(root.join("results").join(&entry.source).join(relative))
}

/// Download one file, validate it and write its provenance sidecar.
///
/// `ABRAS_SABOTAGE_HPTF_DL_SWALLOW_ERROR=1` turns a failure into a fabricated
/// `Ok` record, which makes the typed-error test go red.
pub fn download_one_with(
    transport: &dyn Transport,
    entry: &ModelEntry,
    kind: DownloadKind,
    root: &Path,
) -> Result<DownloadRecord, NetError> {
    let outcome = download_one_inner(transport, entry, kind, root);
    if outcome.is_err() && gui_sabotage("ABRAS_SABOTAGE_HPTF_DL_SWALLOW_ERROR") {
        return Ok(DownloadRecord {
            kind,
            source: entry.source.clone(),
            tree_path: entry.rel_path(kind).unwrap_or_default().to_string(),
            url: entry.url(kind).unwrap_or_default(),
            source_ref: entry.source_ref.clone(),
            fetched_at_unix: now_unix(),
            sha256: String::new(),
            path: download_path(root, entry, kind).unwrap_or_default(),
        });
    }
    outcome
}

fn download_one_inner(
    transport: &dyn Transport,
    entry: &ModelEntry,
    kind: DownloadKind,
    root: &Path,
) -> Result<DownloadRecord, NetError> {
    let url = entry.url(kind)?;
    let tree_path = entry.rel_path(kind)?.to_string();
    let dest = download_path(root, entry, kind)?;
    let bytes = transport.get(&url, CATALOG_TIMEOUT_S)?;
    if bytes.is_empty() {
        return Err(NetError::Data(format!("{url} returned an empty body")));
    }
    if kind == DownloadKind::Eq && std::str::from_utf8(&bytes).is_err() {
        return Err(NetError::Data(format!("{url} is not UTF-8 text")));
    }
    let sha256 = sha256_hex(&bytes);
    write_atomic(&dest, &bytes)?;
    let record = DownloadRecord {
        kind,
        source: entry.source.clone(),
        tree_path,
        url,
        source_ref: entry.source_ref.clone(),
        fetched_at_unix: now_unix(),
        sha256,
        path: dest,
    };
    if let Err(error) = write_metadata(&record) {
        // Never leave a file whose provenance could not be recorded.
        let _ = std::fs::remove_file(&record.path);
        return Err(error);
    }
    Ok(record)
}

/// Download both files of every entry. Failures are collected per file and
/// never abort the remaining downloads.
pub fn download_batch(entries: &[ModelEntry], root: &Path) -> DownloadBatch {
    download_batch_with(&CurlTransport, entries, root)
}

/// [`download_batch`] with an explicit transport (tests).
pub fn download_batch_with(
    transport: &dyn Transport,
    entries: &[ModelEntry],
    root: &Path,
) -> DownloadBatch {
    let mut batch = DownloadBatch::default();
    for entry in entries {
        for kind in [DownloadKind::Eq, DownloadKind::Csv] {
            if kind == DownloadKind::Csv && entry.csv_path.is_none() {
                continue;
            }
            match download_one_with(transport, entry, kind, root) {
                Ok(record) => batch.records.push(record),
                Err(error) => {
                    batch
                        .errors
                        .push(format!("{} [{}]: {error}", entry.display(), kind.label()))
                }
            }
        }
    }
    batch
}

/// One fetched raw measurement: the text to parse and the provenance record
/// written beside the cached bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchedMeasurement {
    /// The saved file and its metadata.
    pub record: MeasurementRecord,
    /// The file body, UTF-8 checked.
    pub text: String,
}

/// One raw measurement file saved under the cache with its rig identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementRecord {
    pub label: String,
    pub url: String,
    pub path: PathBuf,
    pub sha256: String,
    /// The format (parser) this file is written for.
    pub kind: MeasurementKind,
    /// Fixture identity (`name_index.tsv` `rig`, or the Squiglink host).
    pub fixture: String,
    /// Setup identity (AutoEq source directory, or the Squiglink host).
    pub setup: String,
    pub ear: MeasurementEar,
    pub reseat: Option<u32>,
    pub fetched_at_unix: u64,
    /// The tree SHA of the listing the URL was built from (empty for Squiglink).
    pub source_ref: String,
}

/// Fetch one catalogue measurement, check it is UTF-8 text, write it atomically
/// under `root`, and record the format plus fixture/setup/ear/reseat in its
/// `.source.json` sidecar. The bytes are written before the sidecar; a sidecar
/// failure removes the file rather than leaving an unprovenanced measurement.
pub fn download_measurement_with(
    transport: &dyn Transport,
    item: &MeasurementRef,
    root: &Path,
) -> Result<FetchedMeasurement, NetError> {
    validate_measurement_path(&item.cache_rel)?;
    let bytes = transport.get(&item.url, CATALOG_TIMEOUT_S)?;
    if bytes.is_empty() {
        return Err(NetError::Data(format!(
            "{} returned an empty body",
            item.url
        )));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| NetError::Data(format!("{} is not UTF-8 text", item.url)))?
        .to_string();
    let dest = root.join(&item.cache_rel);
    let sha256 = sha256_hex(&bytes);
    let record = MeasurementRecord {
        label: item.label(),
        url: item.url.clone(),
        path: dest.clone(),
        sha256,
        kind: item.kind,
        fixture: item.fixture.clone(),
        setup: item.setup.clone(),
        ear: item.ear,
        reseat: item.reseat,
        fetched_at_unix: now_unix(),
        source_ref: item.source_ref.clone(),
    };
    write_atomic(&dest, &bytes)?;
    if let Err(error) = write_measurement_metadata(&record) {
        let _ = std::fs::remove_file(&dest);
        return Err(error);
    }
    Ok(FetchedMeasurement { record, text })
}

fn validate_measurement_path(path: &str) -> Result<(), NetError> {
    let invalid = path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..");
    if invalid {
        return Err(NetError::Data(format!(
            "`{path}` is not a relative measurement cache path"
        )));
    }
    Ok(())
}

/// Download one HUTUBS measured SOFA into `dir` and verify it before saving.
///
/// The file is written beside its destination and renamed only after the HDF5
/// magic, [`abras_core::sofa::read_sofa_file`] and the normalized
/// `ListenerShortName` all check out. An existing destination is never
/// overwritten: the operator deletes or moves it first, or confirms the
/// explicit overwrite through [`download_hutubs_sofa_overwrite`].
pub fn download_hutubs_sofa(subject: &str, dir: &Path) -> Result<PathBuf, NetError> {
    download_hutubs_sofa_with(&CurlTransport, subject, dir)
}

/// [`download_hutubs_sofa`] after the operator explicitly confirmed replacing
/// an existing measured SOFA (the GUI's overwrite modal).
pub fn download_hutubs_sofa_overwrite(subject: &str, dir: &Path) -> Result<PathBuf, NetError> {
    download_hutubs_sofa_with_decision(&CurlTransport, subject, dir, HutubsOverwrite::Replace)
}

/// [`download_hutubs_sofa`] with an explicit transport (tests).
pub fn download_hutubs_sofa_with(
    transport: &dyn Transport,
    subject: &str,
    dir: &Path,
) -> Result<PathBuf, NetError> {
    download_hutubs_sofa_with_decision(transport, subject, dir, HutubsOverwrite::Refuse)
}

/// The file [`download_hutubs_sofa`] writes for one HUTUBS subject:
/// `<dir>/<published stem>_HRIRs_measured_uncompressed.sofa`. The published
/// stem is unpadded for subjects 1–9 (`pp8`), two digits from 10 up (`pp52`).
pub fn hutubs_sofa_dest(subject: &str, dir: &Path) -> Result<PathBuf, NetError> {
    let id = parse_pp_id(subject).ok_or_else(|| {
        NetError::Data(format!(
            "`{subject}` is not a HUTUBS subject id in pp1..=pp96"
        ))
    })?;
    let stem = hutubs_stem(&id).unwrap_or_else(|| id.clone());
    Ok(dir.join(format!("{stem}_HRIRs_measured_uncompressed.sofa")))
}

/// Whether a HUTUBS measured-SOFA download may replace an existing file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HutubsOverwrite {
    /// Refuse an existing destination (the default for every caller).
    Refuse,
    /// Replace the existing file and its sidecar, but only after the new
    /// bytes passed every check.
    Replace,
}

/// [`download_hutubs_sofa_with`] with the operator's explicit overwrite
/// decision.
///
/// With [`HutubsOverwrite::Replace`] the old bytes are preserved beside the
/// destination (a same-directory hard link, or a copy when linking is not
/// supported) until the new SOFA is installed and its sidecar written; any
/// failure restores the old file. Without it an existing destination refuses
/// before the transport is called, and the existing file and sidecar are
/// never touched.
pub fn download_hutubs_sofa_with_decision(
    transport: &dyn Transport,
    subject: &str,
    dir: &Path,
    overwrite: HutubsOverwrite,
) -> Result<PathBuf, NetError> {
    let id = parse_pp_id(subject).ok_or_else(|| {
        NetError::Data(format!(
            "`{subject}` is not a HUTUBS subject id in pp1..=pp96"
        ))
    })?;
    std::fs::create_dir_all(dir)
        .map_err(|error| NetError::Io(format!("create {}: {error}", dir.display())))?;
    let dest = hutubs_sofa_dest(&id, dir)?;
    // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_HUTUBS_OVERWRITE_IGNORE=1`
    // drops the operator's explicit decision and refuses instead, so the
    // overwrite test goes red.
    let overwrite = if gui_sabotage("ABRAS_SABOTAGE_HUTUBS_OVERWRITE_IGNORE") {
        HutubsOverwrite::Refuse
    } else {
        overwrite
    };
    if dest.exists() && overwrite == HutubsOverwrite::Refuse {
        return Err(existing_sofa_refusal(&dest));
    }
    let bytes = transport.get(&hutubs_url(&id), SOFA_TIMEOUT_S)?;
    if !bytes.starts_with(HDF5_MAGIC) {
        return Err(NetError::Data(format!(
            "the downloaded `{id}` file is not an HDF5/SOFA container (magic bytes missing)"
        )));
    }
    let tmp = part_path(&dest)?;
    if let Err(error) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(NetError::Io(format!("write {}: {error}", tmp.display())));
    }
    let parsed = match abras_core::sofa::read_sofa_file(&tmp) {
        Ok(parsed) => parsed,
        Err(error) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(NetError::Data(format!(
                "the downloaded `{id}` SOFA cannot be parsed: {error}"
            )));
        }
    };
    let listener = parsed.metadata.listener_short_name.trim();
    if parse_pp_id(listener).as_deref() != Some(id.as_str()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(NetError::Data(format!(
            "the downloaded `{id}` SOFA carries ListenerShortName `{listener}`; refusing to \
             save it under `{id}`"
        )));
    }
    let sha256 = sha256_hex(&bytes);
    install_hutubs_sofa(&tmp, &dest, &id, &sha256, overwrite)?;
    Ok(dest)
}

/// The typed refusal for an existing measured SOFA.
fn existing_sofa_refusal(dest: &Path) -> NetError {
    NetError::Data(format!(
        "`{}` already exists; refusing to overwrite a measured SOFA without an explicit \
         decision",
        dest.display()
    ))
}

/// Install the validated bytes in `tmp` over `dest` and record the sidecar.
///
/// With [`HutubsOverwrite::Replace`] the old bytes are kept under a hidden
/// sibling name until the sidecar write succeeds, so a failed install puts
/// them back; the sidecar is itself written atomically, so the old one is
/// never destroyed before the new one is complete. Without a previous file a
/// sidecar failure removes the just-written SOFA, as before.
fn install_hutubs_sofa(
    tmp: &Path,
    dest: &Path,
    id: &str,
    sha256: &str,
    overwrite: HutubsOverwrite,
) -> Result<(), NetError> {
    let replaced = dest.exists();
    if replaced && overwrite == HutubsOverwrite::Refuse {
        let _ = std::fs::remove_file(tmp);
        return Err(existing_sofa_refusal(dest));
    }
    let backup = if replaced {
        match preserve_old_file(dest) {
            Ok(backup) => Some(backup),
            Err(error) => {
                let _ = std::fs::remove_file(tmp);
                return Err(error);
            }
        }
    } else {
        None
    };
    if let Err(error) = publish(tmp, dest) {
        if let Some(backup) = &backup {
            let _ = std::fs::remove_file(backup);
        }
        return Err(error);
    }
    if let Err(error) = write_hutubs_metadata(dest, id, sha256, now_unix()) {
        match &backup {
            // The old sidecar was never replaced; put the old SOFA back.
            Some(backup) => {
                let _ = std::fs::rename(backup, dest);
            }
            None => {
                let _ = std::fs::remove_file(dest);
            }
        }
        return Err(error);
    }
    if let Some(backup) = &backup {
        let _ = std::fs::remove_file(backup);
    }
    Ok(())
}

/// Preserve the bytes of an existing file under a hidden sibling name. A hard
/// link is O(1) and keeps the destination populated until the rename; a
/// filesystem without links falls back to a byte copy.
fn preserve_old_file(dest: &Path) -> Result<PathBuf, NetError> {
    let backup = backup_path(dest)?;
    if std::fs::hard_link(dest, &backup).is_ok() {
        return Ok(backup);
    }
    match std::fs::copy(dest, &backup) {
        Ok(_) => Ok(backup),
        Err(error) => {
            let _ = std::fs::remove_file(&backup);
            Err(NetError::Io(format!("back up {}: {error}", dest.display())))
        }
    }
}

/// A unique, not-yet-existing sibling name for a preserved file.
fn backup_path(dest: &Path) -> Result<PathBuf, NetError> {
    let name = dest
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| NetError::Io(format!("{} has no file name", dest.display())))?;
    for _ in 0..8 {
        let candidate = dest.with_file_name(format!(
            ".{name}.backup-{}-{}",
            std::process::id(),
            next_id()
        ));
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(NetError::Io(format!(
        "could not reserve a backup name beside {}",
        dest.display()
    )))
}

/// The sofacoustics.org URL for one HUTUBS measured SOFA. `id` is normalized
/// by [`parse_pp_id`]; the published file name is unpadded for subjects 1–9.
pub fn hutubs_url(id: &str) -> String {
    let stem = hutubs_stem(id).unwrap_or_else(|| id.trim().to_string());
    format!("{HUTUBS_BASE}/{stem}_HRIRs_measured.sofa")
}

/// The published file stem for a HUTUBS subject: `pp8`, `pp52`, `pp96`.
/// Returns `None` when `id` is not in the catalogue.
pub fn hutubs_stem(id: &str) -> Option<String> {
    let normalized = parse_pp_id(id)?;
    let number: u32 = normalized[2..].parse().ok()?;
    Some(format!("pp{number}"))
}

/// Normalize a HUTUBS subject id to `ppNN` (`pp8` → `pp08`), or `None` when it
/// is not a catalog number. Accepts the file-name prefix (`pp52_HRIRs_…`) and
/// a bare `ListenerShortName` (`pp52`); the caller trims first.
pub fn parse_pp_id(text: &str) -> Option<String> {
    let rest = text.trim().strip_prefix("pp")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let number: u32 = digits.parse().ok()?;
    HUTUBS_SUBJECT_RANGE
        .contains(&number)
        .then(|| format!("pp{number:02}"))
}

/// The SHA-256 of `bytes` as lowercase hexadecimal.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// A short human age for a cache timestamp: `just now`, `N min`, `N h`,
/// `N days`.
pub fn human_age_s(seconds: u64) -> String {
    if seconds < 120 {
        "just now".to_string()
    } else if seconds < 7_200 {
        format!("{} min", seconds / 60)
    } else if seconds < 172_800 {
        format!("{} h", seconds / 3_600)
    } else {
        format!("{} days", seconds / 86_400)
    }
}

/// The current Unix time in seconds (0 if the clock predates the epoch).
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Default dataset directory for downloaded HUTUBS subsets:
/// `$XDG_DATA_HOME/abras/hutubs`, or `~/.local/share/abras/hutubs` when
/// `XDG_DATA_HOME` is unset or relative.
pub fn default_hutubs_dir() -> PathBuf {
    data_home(
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
    .join("abras")
    .join("hutubs")
}

/// Session cache for downloaded AutoEq files:
/// `$XDG_CACHE_HOME/abras/autoeq`, or `~/.cache/abras/autoeq`.
pub fn autoeq_cache_dir() -> PathBuf {
    cache_home(
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
    .join("abras")
    .join("autoeq")
}

/// The index cache (`sources` and per-source trees):
/// `$XDG_CACHE_HOME/abras/autoeq/index`.
pub fn index_cache_dir() -> PathBuf {
    autoeq_cache_dir().join("index")
}

/// `$XDG_DATA_HOME`, falling back to `<home>/.local/share`. A relative
/// `XDG_DATA_HOME` is invalid under the XDG spec and is ignored.
pub fn data_home(xdg: Option<&OsStr>, home: Option<&OsStr>) -> PathBuf {
    xdg_base(xdg, home, ".local/share")
}

/// `$XDG_CACHE_HOME`, falling back to `<home>/.cache`; same relative-path rule.
pub fn cache_home(xdg: Option<&OsStr>, home: Option<&OsStr>) -> PathBuf {
    xdg_base(xdg, home, ".cache")
}

fn xdg_base(xdg: Option<&OsStr>, home: Option<&OsStr>, fallback: &str) -> PathBuf {
    xdg.map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| home.map(|home| PathBuf::from(home).join(fallback)))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn sources_url() -> String {
    format!("{AUTOEQ_API}/contents/results")
}

fn tree_url(source: &str) -> String {
    format!(
        "{AUTOEQ_API}/git/trees/master:results/{}?recursive=1",
        encode_segment(source)
    )
}

fn tree_cache_key(source: &str) -> String {
    format!("tree-{}", encode_segment(source))
}

fn validate_source(source: &str) -> Result<(), NetError> {
    if source.is_empty() || source == "." || source == ".." || source.contains('/') {
        return Err(NetError::Data(format!(
            "`{source}` is not an AutoEq source name"
        )));
    }
    Ok(())
}

fn validate_download_path(path: &str, kind: DownloadKind) -> Result<(), NetError> {
    let invalid_segment = path
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..");
    let suffix_ok = match kind {
        DownloadKind::Eq => path.ends_with("ParametricEQ.txt"),
        DownloadKind::Csv => path.ends_with(".csv"),
    };
    if path.is_empty() || path.starts_with('/') || invalid_segment || !suffix_ok {
        return Err(NetError::Data(format!(
            "`{path}` is not a relative {} path",
            kind.label()
        )));
    }
    Ok(())
}

/// Percent-encode one URL path segment (RFC 3986 unreserved characters stay
/// literal). `+` is encoded too: these are paths, not query strings.
fn encode_segment(segment: &str) -> String {
    if gui_sabotage("ABRAS_SABOTAGE_HPTF_URL_NO_ENCODE")
        || gui_sabotage("ABRAS_SABOTAGE_AUTOEQ_URL_ENCODE")
    {
        return segment.to_string();
    }
    let mut encoded = String::with_capacity(segment.len());
    for &byte in segment.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(char::from(byte));
            }
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

fn cache_write(root: &Path, key: &str, bytes: &[u8], now_unix: u64) -> Result<(), NetError> {
    let data = root.join(format!("{key}.json"));
    let stamp = root.join(format!("{key}.stamp"));
    write_atomic(&data, bytes)?;
    write_atomic(&stamp, now_unix.to_string().as_bytes())
}

fn cache_read(root: &Path, key: &str) -> Option<(Vec<u8>, u64)> {
    let bytes = std::fs::read(root.join(format!("{key}.json"))).ok()?;
    let stamp = std::fs::read_to_string(root.join(format!("{key}.stamp"))).ok()?;
    let fetched_at_unix = stamp.trim().parse().ok()?;
    Some((bytes, fetched_at_unix))
}

fn http_get(url: &str, max_time_s: u64) -> Result<Vec<u8>, NetError> {
    let scratch = Scratch::new()?;
    let body = scratch.file();
    run_curl(url, &body, max_time_s)?;
    std::fs::read(&body).map_err(|error| NetError::Io(format!("read {}: {error}", body.display())))
}

/// Run curl for `url` into `output`; the HTTP status is written to stdout and
/// checked here, so every failure is typed before the body is read.
fn run_curl(url: &str, output: &Path, max_time_s: u64) -> Result<(), NetError> {
    let deadline = max_time_s.to_string();
    let result = Command::new("curl")
        .args([
            "-sS",
            "-L",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-time",
            &deadline,
            "--write-out",
            "%{http_code}",
            "--output",
        ])
        .arg(output)
        .arg(url)
        .output();
    let process = match result {
        Ok(process) => process,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(NetError::CurlMissing);
        }
        Err(error) => return Err(NetError::Io(format!("spawn curl: {error}"))),
    };
    let status: u16 = String::from_utf8_lossy(&process.stdout)
        .trim()
        .parse()
        .unwrap_or(0);
    if !process.status.success() {
        let code = process.status.code().unwrap_or(-1);
        let message = stderr_snippet(&process.stderr);
        return match code {
            6 | 7 => Err(NetError::Offline(message)),
            28 => Err(NetError::Timeout {
                url: url.to_string(),
            }),
            _ => Err(NetError::Curl { code, message }),
        };
    }
    if status == 0 {
        let detail = stderr_snippet(&process.stderr);
        return Err(NetError::Offline(if detail.is_empty() {
            "curl reported no HTTP status".to_string()
        } else {
            detail
        }));
    }
    if !(200..300).contains(&status) {
        // GitHub reports its unauthenticated quota as 403 (or 429) with a JSON
        // message; keep that distinct from a plain authorization failure.
        let body = std::fs::read(output).unwrap_or_default();
        let snippet = String::from_utf8_lossy(&body).to_ascii_lowercase();
        let rate_limited = matches!(status, 403 | 429)
            && (snippet.contains("rate limit")
                || snippet.contains("rate_limit")
                || snippet.contains("secondary rate"));
        if rate_limited {
            return Err(NetError::RateLimited {
                url: url.to_string(),
            });
        }
        return Err(NetError::Http {
            status,
            url: url.to_string(),
        });
    }
    Ok(())
}

/// Write `bytes` to `dest` through a freshly created sibling and a rename, so
/// a reader never sees a partial file.
fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<(), NetError> {
    if let Some(parent) = dest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| NetError::Io(format!("create {}: {error}", parent.display())))?;
    }
    let tmp = part_path(dest)?;
    if let Err(error) = std::fs::write(&tmp, bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(NetError::Io(format!("write {}: {error}", tmp.display())));
    }
    publish(&tmp, dest)
}

/// Record the provenance beside a downloaded file as `<file>.source.json`:
/// the source directory, tree path, raw URL, repository and ref, the source
/// tree SHA, the fetch time, the SHA-256 of the bytes and the license line.
fn write_metadata(record: &DownloadRecord) -> Result<(), NetError> {
    let name = record
        .path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| NetError::Io(format!("{} has no file name", record.path.display())))?;
    let meta = record.path.with_file_name(format!("{name}.source.json"));
    let doc = serde_json::json!({
        "repo": AUTOEQ_REPO,
        "ref": AUTOEQ_REF,
        "source": &record.source,
        "source_ref": &record.source_ref,
        "tree_path": &record.tree_path,
        "kind": record.kind.label(),
        "url": &record.url,
        "sha256": &record.sha256,
        "fetched_at_unix": record.fetched_at_unix,
        "license": AUTOEQ_LICENSE,
    });
    write_json(&meta, &doc)
}

/// Record the provenance of one raw measurement beside it, including the
/// format (`format`, the parser the bytes are written for) and the rig identity
/// (`fixture`, `setup`, `ear`, `reseat`) the ensemble gate enforces.
fn write_measurement_metadata(record: &MeasurementRecord) -> Result<(), NetError> {
    let name = record
        .path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| NetError::Io(format!("{} has no file name", record.path.display())))?;
    let meta = record.path.with_file_name(format!("{name}.source.json"));
    let doc = serde_json::json!({
        "dataset": "abras-measurement",
        "repo": AUTOEQ_REPO,
        "ref": AUTOEQ_REF,
        "url": &record.url,
        "source_ref": &record.source_ref,
        "format": record.kind.label(),
        "fixture": &record.fixture,
        "setup": &record.setup,
        "ear": record.ear.label(),
        "reseat": record.reseat,
        "sha256": &record.sha256,
        "fetched_at_unix": record.fetched_at_unix,
        "license": AUTOEQ_LICENSE,
    });
    write_json(&meta, &doc)
}

/// Record the provenance of one downloaded measured SOFA beside it.
fn write_hutubs_metadata(
    dest: &Path,
    id: &str,
    sha256: &str,
    fetched_at_unix: u64,
) -> Result<(), NetError> {
    let name = dest
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| NetError::Io(format!("{} has no file name", dest.display())))?;
    let meta = dest.with_file_name(format!("{name}.source.json"));
    let doc = serde_json::json!({
        "dataset": "HUTUBS",
        "subject": id,
        "url": hutubs_url(id),
        "sha256": sha256,
        "fetched_at_unix": fetched_at_unix,
        "license": "CC BY 4.0 (HUTUBS, Brinkmann et al. 2019)",
    });
    write_json(&meta, &doc)
}

fn write_json(path: &Path, doc: &serde_json::Value) -> Result<(), NetError> {
    let body = serde_json::to_vec_pretty(doc)
        .map_err(|error| NetError::Data(format!("provenance is not JSON: {error}")))?;
    write_atomic(path, &body)
}

fn publish(tmp: &Path, dest: &Path) -> Result<(), NetError> {
    std::fs::rename(tmp, dest).map_err(|error| {
        let _ = std::fs::remove_file(tmp);
        NetError::Io(format!(
            "rename {} -> {}: {error}",
            tmp.display(),
            dest.display()
        ))
    })
}

/// A unique, freshly created sibling of `dest` for an atomic write.
fn part_path(dest: &Path) -> Result<PathBuf, NetError> {
    let name = dest
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| NetError::Io(format!("{} has no file name", dest.display())))?;
    for _ in 0..8 {
        let candidate =
            dest.with_file_name(format!(".{name}.part-{}-{}", std::process::id(), next_id()));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(NetError::Io(format!(
                    "create {}: {error}",
                    candidate.display()
                )));
            }
        }
    }
    Err(NetError::Io(format!(
        "could not create a temporary file beside {}",
        dest.display()
    )))
}

/// A private scratch directory for one in-memory fetch, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self, NetError> {
        for _ in 0..8 {
            let dir = std::env::temp_dir().join(format!(
                "abras-net-{}-{}",
                std::process::id(),
                next_id()
            ));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(NetError::Io(format!("create {}: {error}", dir.display())));
                }
            }
        }
        Err(NetError::Io(
            "could not create a scratch directory".to_string(),
        ))
    }

    fn file(&self) -> PathBuf {
        self.0.join("body")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn next_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn stderr_snippet(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("curl failed");
    line.chars().take(300).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The complete source listing fetched from the GitHub API on 2026-12-03:
    /// 23 publisher directories plus `INDEX.md`.
    const REAL_SOURCES: &str = r#"[
        {"name": "INDEX.md", "type": "file"},
        {"name": "Auriculares Argentina", "type": "dir"},
        {"name": "Bakkwatan", "type": "dir"},
        {"name": "DHRME", "type": "dir"},
        {"name": "Fahryst", "type": "dir"},
        {"name": "Filk", "type": "dir"},
        {"name": "Harpo", "type": "dir"},
        {"name": "Headphone.com Legacy", "type": "dir"},
        {"name": "Hi End Portable", "type": "dir"},
        {"name": "HypetheSonics", "type": "dir"},
        {"name": "Innerfidelity", "type": "dir"},
        {"name": "Jaytiss", "type": "dir"},
        {"name": "Kazi", "type": "dir"},
        {"name": "Kuulokenurkka", "type": "dir"},
        {"name": "Regan Cipher", "type": "dir"},
        {"name": "RikudouGoku", "type": "dir"},
        {"name": "Rtings", "type": "dir"},
        {"name": "Super Review", "type": "dir"},
        {"name": "Ted's Squig Hoard", "type": "dir"},
        {"name": "ToneDeafMonk", "type": "dir"},
        {"name": "crinacle", "type": "dir"},
        {"name": "freeryder05", "type": "dir"},
        {"name": "kr0mka", "type": "dir"},
        {"name": "oratory1990", "type": "dir"}
    ]"#;

    const SOURCES: &str = r#"[
        {"name": "INDEX.md", "type": "file"},
        {"name": "oratory1990", "type": "dir"},
        {"name": "Headphone.com Legacy", "type": "dir"},
        {"name": "oratory1990", "type": "dir"}
    ]"#;

    const TREE: &str = r#"{
        "sha": "abc",
        "truncated": false,
        "tree": [
            {"path": "over-ear/Sennheiser HD 600", "type": "tree"},
            {"path": "over-ear/Sennheiser HD 600/Sennheiser HD 600 ParametricEQ.txt", "type": "blob", "size": 478},
            {"path": "over-ear/Sennheiser HD 600/Sennheiser HD 600.csv", "type": "blob", "size": 512},
            {"path": "in-ear/Apple AirPods (1st generation)/ParametricEQ.txt", "type": "blob", "size": 512}
        ]
    }"#;

    /// The HyprEQ-basis models under the exact source trees fetched live on
    /// 2026-12-03 (`git/trees/master:results/<source>?recursive=1`, HTTP 200),
    /// each pinned to the tree `sha` that response carried. Every fixture
    /// keeps the real siblings too, so a query must select among them: the
    /// JBL ANC variant, the DT 770 32-ohm Limited Edition, the HD 598 CS.
    const TREE_FILK: &str = r#"{"sha": "834773532afc87c7aa8d5f6cde7ea33a045e28df", "truncated": false, "tree": [
        {"path": "over-ear/JBL Live 770NC (ANC on)/JBL Live 770NC (ANC on) ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/JBL Live 770NC (ANC on)/JBL Live 770NC (ANC on).csv", "type": "blob"},
        {"path": "over-ear/JBL Live 770NC (passive)/JBL Live 770NC (passive) ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/JBL Live 770NC (passive)/JBL Live 770NC (passive).csv", "type": "blob"},
        {"path": "over-ear/Logitech G733 LIGHTSPEED/Logitech G733 LIGHTSPEED ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/Logitech G733 LIGHTSPEED/Logitech G733 LIGHTSPEED.csv", "type": "blob"}
    ]}"#;

    /// crinacle publishes the 80-ohm preset with **no** sibling `.csv`; the
    /// fixture keeps that absence so the batch must skip the CSV rather than
    /// invent one.
    const TREE_CRINACLE: &str = r#"{"sha": "a547f7849e3f7691ec13c95a39fde9de3daf62ce", "truncated": false, "tree": [
        {"path": "GRAS 43AG-7 over-ear/Beyerdynamic DT 770 Pro (80 Ohm)/Beyerdynamic DT 770 Pro (80 Ohm) ParametricEQ.txt", "type": "blob"}
    ]}"#;

    const TREE_KUULOKENURKKA: &str = r#"{"sha": "6eae1ca0782cbcb81c2e0bd611eec794aa9fe09e", "truncated": false, "tree": [
        {"path": "over-ear/Beyerdynamic DT 770 Pro (32 ohm Limited Edition, pleather earpads)/Beyerdynamic DT 770 Pro (32 ohm Limited Edition, pleather earpads) ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/Beyerdynamic DT 770 Pro (32 ohm Limited Edition, pleather earpads)/Beyerdynamic DT 770 Pro (32 ohm Limited Edition, pleather earpads).csv", "type": "blob"},
        {"path": "over-ear/Beyerdynamic DT 770 Pro (80 Ohm)/Beyerdynamic DT 770 Pro (80 Ohm) ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/Beyerdynamic DT 770 Pro (80 Ohm)/Beyerdynamic DT 770 Pro (80 Ohm).csv", "type": "blob"},
        {"path": "over-ear/FiiO FT1 Pro/FiiO FT1 Pro ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/FiiO FT1 Pro/FiiO FT1 Pro.csv", "type": "blob"}
    ]}"#;

    const TREE_RTINGS: &str = r#"{"sha": "f85e8bc2b5db1d3c8148180da70e9bc6ff85ea26", "truncated": false, "tree": [
        {"path": "Bruel & Kjaer 5128 over-ear/Beyerdynamic DT 770 Pro/Beyerdynamic DT 770 Pro ParametricEQ.txt", "type": "blob"},
        {"path": "Bruel & Kjaer 5128 over-ear/Beyerdynamic DT 770 Pro/Beyerdynamic DT 770 Pro.csv", "type": "blob"},
        {"path": "HMS II.3 over-ear/Sennheiser HD 598 CS/Sennheiser HD 598 CS ParametricEQ.txt", "type": "blob"},
        {"path": "HMS II.3 over-ear/Sennheiser HD 598 CS/Sennheiser HD 598 CS.csv", "type": "blob"},
        {"path": "HMS II.3 over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt", "type": "blob"},
        {"path": "HMS II.3 over-ear/Sennheiser HD 598/Sennheiser HD 598.csv", "type": "blob"}
    ]}"#;

    const TREE_INNERFIDELITY: &str = r#"{"sha": "51f423ccfb9d00ebc03acb00881d803aa2f4b659", "truncated": false, "tree": [
        {"path": "over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/Sennheiser HD 598/Sennheiser HD 598.csv", "type": "blob"}
    ]}"#;

    const TREE_ORATORY: &str = r#"{"sha": "1bc9aa922646121b09b1fc92035d9b161304a7bb", "truncated": false, "tree": [
        {"path": "over-ear/FiiO FT1 Pro/FiiO FT1 Pro ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/FiiO FT1 Pro/FiiO FT1 Pro.csv", "type": "blob"},
        {"path": "over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt", "type": "blob"},
        {"path": "over-ear/Sennheiser HD 598/Sennheiser HD 598.csv", "type": "blob"}
    ]}"#;

    /// A transport backed by a closure: every test supplies exactly the bytes
    /// (or the typed error) the requested URL would return.
    struct FnTransport<F>(F);

    impl<F> Transport for FnTransport<F>
    where
        F: Fn(&str) -> Result<Vec<u8>, NetError>,
    {
        fn get(&self, url: &str, _max_time_s: u64) -> Result<Vec<u8>, NetError> {
            (self.0)(url)
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "abras-net-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create the scratch directory");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn entries() -> Vec<ModelEntry> {
        parse_tree_json("oratory1990", TREE.as_bytes())
            .expect("parse the fixture tree")
            .entries
    }

    fn hd600() -> ModelEntry {
        entries()
            .into_iter()
            .find(|entry| entry.model == "Sennheiser HD 600")
            .expect("the fixture has the HD 600")
    }

    #[test]
    fn sources_keep_only_directories_sorted_and_unique() {
        let sources = parse_sources_json(SOURCES.as_bytes()).expect("parse the fixture");
        assert_eq!(sources, ["Headphone.com Legacy", "oratory1990"]);
        assert!(parse_sources_json(b"[]").is_err());
        assert!(parse_sources_json(b"not json").is_err());
        assert!(parse_sources_json(br#"{"name": "x"}"#).is_err());
    }

    #[test]
    fn the_real_source_index_lists_every_publisher() {
        let sources = parse_sources_json(REAL_SOURCES.as_bytes()).expect("parse the fixture");
        assert_eq!(sources.len(), 23, "the verified results/ directory count");
        for required in ["Filk", "Kuulokenurkka", "crinacle", "oratory1990", "Rtings"] {
            assert!(
                sources.iter().any(|name| name.as_str() == required),
                "{required}"
            );
        }
    }

    #[test]
    fn tree_json_keeps_only_parametriceq_blobs() {
        let listing = parse_tree_json("oratory1990", TREE.as_bytes()).expect("parse the fixture");
        assert!(!listing.truncated);
        assert_eq!(listing.entries.len(), 2);
        // Sorted by model name: Apple AirPods first, Sennheiser HD 600 second.
        let airpods = &listing.entries[0];
        assert_eq!(airpods.model, "Apple AirPods (1st generation)");
        assert_eq!(airpods.form_factor, "in-ear");
        assert_eq!(
            airpods.csv_path, None,
            "the fixture publishes no csv for it"
        );
        let hd600 = &listing.entries[1];
        assert_eq!(hd600.source, "oratory1990");
        assert_eq!(hd600.form_factor, "over-ear");
        assert_eq!(hd600.model, "Sennheiser HD 600");
        assert_eq!(hd600.dir, "over-ear/Sennheiser HD 600");
        assert_eq!(
            hd600.csv_path.as_deref(),
            Some("over-ear/Sennheiser HD 600/Sennheiser HD 600.csv")
        );
        assert_eq!(hd600.source_ref, "abc", "the tree sha pins the downloads");
        assert!(parse_tree_json("x", br#"{"truncated": true}"#).is_err());
        assert!(
            parse_tree_json("x", br#"{"tree": []}"#).is_err(),
            "a tree with no sha cannot pin a download and must be refused"
        );
    }

    #[test]
    fn tree_json_reports_truncation() {
        let bytes = br#"{"sha": "abc", "truncated": true, "tree": []}"#;
        assert!(parse_tree_json("x", bytes).expect("parse").truncated);
    }

    #[test]
    fn hypr_eq_models_resolve_under_the_verified_directories() {
        let cases = [
            (
                "Filk",
                TREE_FILK,
                "over-ear",
                "JBL Live 770NC (passive)",
                true,
            ),
            (
                "crinacle",
                TREE_CRINACLE,
                "GRAS 43AG-7 over-ear",
                "Beyerdynamic DT 770 Pro (80 Ohm)",
                false,
            ),
            (
                "Kuulokenurkka",
                TREE_KUULOKENURKKA,
                "over-ear",
                "Beyerdynamic DT 770 Pro (80 Ohm)",
                true,
            ),
            (
                "Kuulokenurkka",
                TREE_KUULOKENURKKA,
                "over-ear",
                "FiiO FT1 Pro",
                true,
            ),
            (
                "Rtings",
                TREE_RTINGS,
                "Bruel & Kjaer 5128 over-ear",
                "Beyerdynamic DT 770 Pro",
                true,
            ),
            (
                "oratory1990",
                TREE_ORATORY,
                "over-ear",
                "FiiO FT1 Pro",
                true,
            ),
            (
                "Filk",
                TREE_FILK,
                "over-ear",
                "Logitech G733 LIGHTSPEED",
                true,
            ),
            (
                "Rtings",
                TREE_RTINGS,
                "HMS II.3 over-ear",
                "Sennheiser HD 598",
                true,
            ),
            (
                "Innerfidelity",
                TREE_INNERFIDELITY,
                "over-ear",
                "Sennheiser HD 598",
                true,
            ),
            (
                "oratory1990",
                TREE_ORATORY,
                "over-ear",
                "Sennheiser HD 598",
                true,
            ),
        ];
        for (source, tree, form_factor, model, has_csv) in cases {
            let listing = parse_tree_json(source, tree.as_bytes()).expect("parse the tree");
            let entry = listing
                .entries
                .iter()
                .find(|entry| entry.model == model)
                .unwrap_or_else(|| panic!("{model} must resolve under {source}"));
            assert_eq!(entry.source, source);
            assert_eq!(entry.form_factor, form_factor);
            assert_eq!(entry.dir, format!("{form_factor}/{model}"));
            assert!(
                entry
                    .eq_path
                    .ends_with(&format!("{model} ParametricEQ.txt"))
            );
            assert_eq!(
                entry.csv_path.is_some(),
                has_csv,
                "{source} `{model}` csv presence"
            );
            assert_eq!(entry.source_ref.len(), 40, "{source} tree sha");
        }
    }

    /// The HyprEQ five-model basis, found through the panel's own search.
    ///
    /// `ABRAS_SABOTAGE_AUTOEQ_MODEL_MATCH=1` makes the search case-sensitive,
    /// so the lowercase queries below stop finding their rows.
    #[test]
    fn hypr_eq_coverage_is_findable_through_the_browser_search() {
        let cases = [
            (
                "Filk",
                TREE_FILK,
                "jbl live 770nc passive",
                "over-ear/JBL Live 770NC (passive)/JBL Live 770NC (passive) ParametricEQ.txt",
            ),
            (
                "Filk",
                TREE_FILK,
                "logitech g733 lightspeed",
                "over-ear/Logitech G733 LIGHTSPEED/Logitech G733 LIGHTSPEED ParametricEQ.txt",
            ),
            (
                "crinacle",
                TREE_CRINACLE,
                "beyerdynamic dt 770 pro 80 ohm",
                "GRAS 43AG-7 over-ear/Beyerdynamic DT 770 Pro (80 Ohm)/Beyerdynamic DT 770 Pro \
                 (80 Ohm) ParametricEQ.txt",
            ),
            (
                "Kuulokenurkka",
                TREE_KUULOKENURKKA,
                "beyerdynamic dt 770 pro 80 ohm",
                "over-ear/Beyerdynamic DT 770 Pro (80 Ohm)/Beyerdynamic DT 770 Pro (80 Ohm) \
                 ParametricEQ.txt",
            ),
            (
                "Rtings",
                TREE_RTINGS,
                "beyerdynamic dt 770 pro",
                "Bruel & Kjaer 5128 over-ear/Beyerdynamic DT 770 Pro/Beyerdynamic DT 770 Pro \
                 ParametricEQ.txt",
            ),
            (
                "oratory1990",
                TREE_ORATORY,
                "fiio ft1 pro",
                "over-ear/FiiO FT1 Pro/FiiO FT1 Pro ParametricEQ.txt",
            ),
            (
                "Kuulokenurkka",
                TREE_KUULOKENURKKA,
                "fiio ft1 pro",
                "over-ear/FiiO FT1 Pro/FiiO FT1 Pro ParametricEQ.txt",
            ),
            (
                "Rtings",
                TREE_RTINGS,
                "sennheiser hd 598",
                "HMS II.3 over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt",
            ),
            (
                "Innerfidelity",
                TREE_INNERFIDELITY,
                "sennheiser hd 598",
                "over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt",
            ),
            (
                "oratory1990",
                TREE_ORATORY,
                "sennheiser hd 598",
                "over-ear/Sennheiser HD 598/Sennheiser HD 598 ParametricEQ.txt",
            ),
        ];
        for (source, tree, query, expected) in cases {
            let listing = parse_tree_json(source, tree.as_bytes()).expect("parse the tree");
            let hits = search_models(&listing.entries, query);
            let paths: Vec<&str> = hits
                .iter()
                .map(|&index| listing.entries[index].eq_path.as_str())
                .collect();
            assert!(
                paths.contains(&expected),
                "{source}: `{query}` must find `{expected}`; got {paths:?}"
            );
        }
        // The 80-ohm query must not drag in the 32-ohm Limited Edition, and
        // the HD 598 query may list the CS but must not substitute it.
        let kuulokenurkka =
            parse_tree_json("Kuulokenurkka", TREE_KUULOKENURKKA.as_bytes()).expect("parse");
        let hits = search_models(&kuulokenurkka.entries, "beyerdynamic dt 770 pro 80 ohm");
        assert!(
            !hits.iter().any(|&index| {
                kuulokenurkka.entries[index]
                    .model
                    .contains("32 ohm Limited Edition")
            }),
            "the 80-ohm query matched the 32-ohm variant"
        );
        let rtings = parse_tree_json("Rtings", TREE_RTINGS.as_bytes()).expect("parse");
        let hits = search_models(&rtings.entries, "sennheiser hd 598");
        assert!(
            hits.iter()
                .any(|&index| rtings.entries[index].model == "Sennheiser HD 598"),
            "the exact HD 598 row must be among the matches"
        );
    }

    #[test]
    fn model_search_is_tokenized_and_case_insensitive() {
        let entries = entries();
        assert_eq!(search_models(&entries, "").len(), 2);
        assert_eq!(search_models(&entries, "hd 600"), vec![1]);
        assert_eq!(search_models(&entries, "SENNHEISER"), vec![1]);
        assert_eq!(search_models(&entries, "airpods (1st"), vec![0]);
        assert_eq!(search_models(&entries, "oratory1990 hd"), vec![1]);
        assert!(search_models(&entries, "no such model").is_empty());
        // Sabotage: ABRAS_SABOTAGE_MODEL_SEARCH_CASE=1 makes the search
        // case-sensitive, so the lowercase queries above stop matching.
    }

    #[test]
    fn eq_and_csv_urls_percent_encode_spaces_and_parentheses() {
        let path = "in-ear/Apple AirPods (1st generation)/Apple AirPods (1st generation) \
                    ParametricEQ.txt";
        assert_eq!(
            eq_url("oratory1990", path),
            "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/oratory1990/\
             in-ear/Apple%20AirPods%20%281st%20generation%29/\
             Apple%20AirPods%20%281st%20generation%29%20ParametricEQ.txt"
        );
        assert_eq!(
            eq_url("Headphone.com Legacy", "over-ear/HD 600/ParametricEQ.txt"),
            "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/\
             Headphone.com%20Legacy/over-ear/HD%20600/ParametricEQ.txt"
        );
        let hd600 = hd600();
        assert!(
            hd600
                .url(DownloadKind::Csv)
                .expect("the fixture publishes a csv")
                .ends_with("Sennheiser%20HD%20600.csv")
        );
        // Sabotage: ABRAS_SABOTAGE_HPTF_URL_NO_ENCODE=1 (or the older
        // ABRAS_SABOTAGE_AUTOEQ_URL_ENCODE) leaves the spaces raw.
    }

    #[test]
    fn a_failed_refresh_falls_back_to_a_labelled_cache() {
        let dir = TempDir::new("cache");
        let now = 1_000_000u64;
        let online = FnTransport(|url: &str| {
            assert!(url.contains("contents/results"), "{url}");
            Ok(SOURCES.as_bytes().to_vec())
        });
        let fresh = load_sources_with(&online, dir.path(), now).expect("fresh fetch");
        assert_eq!(fresh.value, ["Headphone.com Legacy", "oratory1990"]);
        assert!(fresh.stale.is_none());

        let offline = FnTransport(|_: &str| Err(NetError::Offline("no route".to_string())));
        let stale = load_sources_with(&offline, dir.path(), now + 3_600)
            .expect("the cache must answer when the refresh fails");
        assert_eq!(stale.value, fresh.value);
        assert_eq!(stale.fetched_at_unix, now);
        assert_eq!(stale.age_s(now + 3_600), 3_600);
        assert!(
            stale
                .stale
                .as_deref()
                .is_some_and(|reason| reason.contains("no route")),
            "{:?}",
            stale.stale
        );
        assert!(stale.stale.is_some());
    }

    #[test]
    fn a_failed_refresh_without_a_cache_is_a_typed_error() {
        let dir = TempDir::new("no-cache");
        let offline = FnTransport(|_: &str| Err(NetError::Offline("no route".to_string())));
        let error = load_sources_with(&offline, dir.path(), 1).expect_err("no cache to serve");
        assert!(matches!(error, NetError::Offline(_)));

        let limited = FnTransport(|_: &str| {
            Err(NetError::RateLimited {
                url: "https://api.github.com/x".to_string(),
            })
        });
        let error = load_sources_with(&limited, dir.path(), 1).expect_err("no cache to serve");
        assert!(matches!(error, NetError::RateLimited { .. }));
        assert!(error.to_string().to_lowercase().contains("rate limit"));
    }

    #[test]
    fn a_tree_fetch_is_cached_and_a_failed_refresh_is_labelled() {
        let dir = TempDir::new("tree-cache");
        let now = 2_000_000u64;
        let online = FnTransport(|url: &str| {
            assert!(
                url.contains("git/trees/master:results/oratory1990"),
                "{url}"
            );
            Ok(TREE.as_bytes().to_vec())
        });
        let fresh =
            load_tree_with(&online, dir.path(), "oratory1990", now).expect("fresh tree fetch");
        assert_eq!(fresh.value.entries.len(), 2);
        assert!(fresh.stale.is_none());

        let offline = FnTransport(|_: &str| Err(NetError::Offline("down".to_string())));
        let stale = load_tree_with(&offline, dir.path(), "oratory1990", now + 60)
            .expect("the cached tree must answer");
        assert_eq!(stale.value.entries, fresh.value.entries);
        assert!(stale.stale.is_some());
    }

    #[test]
    fn a_download_writes_the_bytes_a_sidecar_and_the_source_label() {
        let dir = TempDir::new("download");
        let entry = hd600();
        let preset = b"Preamp: -6.0 dB\nFilter 1: ON PK Fc 100 Hz Gain 3.0 dB Q 1.0\n";
        let transport = FnTransport(|url: &str| {
            if url.ends_with("ParametricEQ.txt") {
                Ok(preset.to_vec())
            } else {
                Ok(b"frequency,raw\n20,-1.0\n20000,1.0\n".to_vec())
            }
        });
        let record = download_one_with(&transport, &entry, DownloadKind::Eq, dir.path())
            .expect("the preset downloads");
        assert_eq!(record.sha256, sha256_hex(preset));
        assert_eq!(std::fs::read(&record.path).expect("read"), preset);
        assert!(record.path.ends_with(
            "results/oratory1990/over-ear/Sennheiser HD 600/Sennheiser HD 600 ParametricEQ.txt"
        ));
        assert_eq!(
            record.tree_path,
            "over-ear/Sennheiser HD 600/Sennheiser HD 600 ParametricEQ.txt"
        );
        assert_eq!(record.source_ref, "abc");
        assert!(record.fetched_at_unix > 0);
        let sidecar = record.path.with_file_name(format!(
            "{}.source.json",
            record.path.file_name().unwrap().to_string_lossy()
        ));
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read the sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(meta["repo"], "jaakkopasanen/AutoEq");
        assert_eq!(meta["ref"], "master");
        assert_eq!(meta["source"], "oratory1990");
        assert_eq!(meta["source_ref"], "abc");
        assert_eq!(meta["tree_path"], record.tree_path);
        assert_eq!(meta["kind"], "ParametricEQ.txt");
        assert_eq!(meta["url"], record.url);
        assert_eq!(meta["sha256"], sha256_hex(preset));
        assert_eq!(meta["fetched_at_unix"], record.fetched_at_unix);
        assert_eq!(meta["license"], AUTOEQ_LICENSE);

        let csv = download_one_with(&transport, &entry, DownloadKind::Csv, dir.path())
            .expect("the csv downloads");
        assert!(csv.path.ends_with("Sennheiser HD 600.csv"));
    }

    #[test]
    fn a_failed_download_is_a_typed_error_and_writes_nothing() {
        let dir = TempDir::new("download-fail");
        let entry = hd600();
        let transport = FnTransport(|_: &str| Err(NetError::Offline("no route".to_string())));
        let error = download_one_with(&transport, &entry, DownloadKind::Eq, dir.path())
            .expect_err("an offline download must be an error");
        assert!(matches!(error, NetError::Offline(_)));
        let dest = download_path(dir.path(), &entry, DownloadKind::Eq).expect("a valid path");
        assert!(!dest.exists(), "a refused download writes no file");
        // Sabotage: ABRAS_SABOTAGE_HPTF_DL_SWALLOW_ERROR=1 turns this error
        // into a fabricated record, so the `expect_err` above panics.
    }

    #[test]
    fn a_download_batch_reports_per_file_failures_without_aborting() {
        let dir = TempDir::new("batch");
        let entries = entries();
        let transport = FnTransport(|url: &str| {
            if url.contains("Apple") {
                Err(NetError::Http {
                    status: 404,
                    url: url.to_string(),
                })
            } else {
                Ok(b"frequency,raw\n20,-1.0\n20000,1.0\n".to_vec())
            }
        });
        let batch = download_batch_with(&transport, &entries, dir.path());
        assert_eq!(batch.records.len(), 2, "both files of the HD 600");
        assert_eq!(
            batch.errors.len(),
            1,
            "the AirPods publish only the preset, and it failed"
        );
        assert!(batch.errors.iter().all(|error| error.contains("HTTP 404")));
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn credits_name_autoeq_the_source_and_the_readme() {
        assert_eq!(
            credits_line("oratory1990"),
            "Data & credits: measurements via AutoEq (MIT, Copyright (c) 2018-2022 Jaakko \
             Pasanen); source: oratory1990; see \
             https://github.com/jaakkopasanen/AutoEq/tree/master/results/oratory1990"
        );
        assert!(credits_line("Headphone.com Legacy").contains("results/Headphone.com%20Legacy"));
    }

    #[test]
    fn hutubs_ids_normalize_and_stay_inside_the_catalog() {
        assert_eq!(
            parse_pp_id("pp52_HRIRs_measured.sofa").as_deref(),
            Some("pp52")
        );
        assert_eq!(
            parse_pp_id("pp8_HRIRs_measured.sofa").as_deref(),
            Some("pp08")
        );
        assert_eq!(parse_pp_id("  pp01  ").as_deref(), Some("pp01"));
        assert_eq!(parse_pp_id("pp96").as_deref(), Some("pp96"));
        assert_eq!(parse_pp_id("pp99"), None);
        assert_eq!(parse_pp_id("pp00"), None);
        assert_eq!(parse_pp_id("sofa-S1"), None);
        assert_eq!(parse_pp_id("pp"), None);
        assert_eq!(parse_pp_id("PP52"), None);
    }

    #[test]
    fn hutubs_urls_use_the_published_unpadded_names_below_ten() {
        assert_eq!(
            hutubs_url("pp52"),
            "https://sofacoustics.org/data/database/hutubs/pp52_HRIRs_measured.sofa"
        );
        assert_eq!(
            hutubs_url("pp08"),
            "https://sofacoustics.org/data/database/hutubs/pp8_HRIRs_measured.sofa"
        );
        assert_eq!(
            hutubs_url("pp8"),
            "https://sofacoustics.org/data/database/hutubs/pp8_HRIRs_measured.sofa"
        );
        assert_eq!(hutubs_stem("pp08").as_deref(), Some("pp8"));
        assert_eq!(hutubs_stem("pp96").as_deref(), Some("pp96"));
        assert_eq!(hutubs_stem("pp97"), None);
        // Verified on 2026-12-03: pp8 and pp96 answer HTTP 200; pp97 is 404.
    }

    #[test]
    fn a_hutubs_download_rejects_non_hdf5_bytes() {
        let dir = TempDir::new("sofa-magic");
        let transport = FnTransport(|_: &str| Ok(b"<html>not a sofa</html>".to_vec()));
        let error = download_hutubs_sofa_with(&transport, "pp52", dir.path())
            .expect_err("the magic check must refuse");
        assert!(error.to_string().contains("HDF5"), "{error}");
        assert!(
            !dir.path()
                .join("pp52_HRIRs_measured_uncompressed.sofa")
                .exists()
        );
    }

    #[test]
    fn a_hutubs_download_never_overwrites_an_existing_file() {
        let dir = TempDir::new("sofa-exists");
        let existing = dir.path().join("pp8_HRIRs_measured_uncompressed.sofa");
        let sidecar = dir
            .path()
            .join("pp8_HRIRs_measured_uncompressed.sofa.source.json");
        std::fs::write(&existing, b"the operator's file").expect("write the existing file");
        std::fs::write(&sidecar, b"{\"sha256\":\"old\"}").expect("write the old sidecar");
        let transport = FnTransport(|_: &str| -> Result<Vec<u8>, NetError> {
            panic!("the transport must not be called when the destination exists")
        });
        let error = download_hutubs_sofa_with(&transport, "pp08", dir.path())
            .expect_err("an existing file is never overwritten");
        assert!(
            error.to_string().contains("refusing to overwrite"),
            "{error}"
        );
        assert_eq!(
            std::fs::read(&existing).expect("read"),
            b"the operator's file"
        );
        assert_eq!(
            std::fs::read(&sidecar).expect("read the old sidecar"),
            b"{\"sha256\":\"old\"}"
        );
    }

    #[test]
    fn hutubs_destinations_use_the_unpadded_published_stem() {
        let dir = Path::new("/hutubs");
        assert_eq!(
            hutubs_sofa_dest("pp8", dir).expect("pp8 is a catalog id"),
            PathBuf::from("/hutubs/pp8_HRIRs_measured_uncompressed.sofa")
        );
        assert_eq!(
            hutubs_sofa_dest("pp52", dir).expect("pp52 is a catalog id"),
            PathBuf::from("/hutubs/pp52_HRIRs_measured_uncompressed.sofa")
        );
        assert!(hutubs_sofa_dest("pp99", dir).is_err());
        assert!(hutubs_sofa_dest("sofa-S1", dir).is_err());
    }

    /// Encode one minimal measured SOFA for `listener` so the download checks
    /// (HDF5 magic, parser, `ListenerShortName`) pass.
    fn measured_sofa_bytes(listener: &str) -> Vec<u8> {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata {
                listener_short_name: listener.to_string(),
                ..SofaMetadata::default()
            },
            m: 2,
            r: 2,
            n: 3,
            sampling_rate_hz: 48_000.0,
            ir: (0..12).map(f64::from).collect(),
            delay_samples: vec![0.0; 4],
            source_position: vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        abras_core::sofa::write_sofa_bytes(&sofa).expect("encode the SOFA fixture")
    }

    /// The operator's explicit overwrite decision replaces both the SOFA and
    /// its sidecar with the validated bytes, and leaves no backup litter.
    /// The sabotage leg `ABRAS_SABOTAGE_HUTUBS_OVERWRITE_IGNORE=1` forces the
    /// refuse path, so this test goes red.
    #[test]
    fn a_confirmed_hutubs_overwrite_replaces_the_file_and_sidecar() {
        let dir = TempDir::new("sofa-overwrite");
        let dest = dir.path().join("pp52_HRIRs_measured_uncompressed.sofa");
        let sidecar = dir
            .path()
            .join("pp52_HRIRs_measured_uncompressed.sofa.source.json");
        std::fs::write(&dest, b"the operator's file").expect("write the existing file");
        std::fs::write(&sidecar, b"{\"sha256\":\"old\"}").expect("write the old sidecar");
        let bytes = measured_sofa_bytes("pp52");
        let sha = sha256_hex(&bytes);
        let delivered = bytes.clone();
        let transport = FnTransport(move |_: &str| Ok(delivered.clone()));
        let path = download_hutubs_sofa_with_decision(
            &transport,
            "pp52",
            dir.path(),
            HutubsOverwrite::Replace,
        )
        .expect("the explicit overwrite replaces the file");
        assert_eq!(path, dest);
        assert_eq!(std::fs::read(&dest).expect("read the new sofa"), bytes);
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read the new sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(meta["dataset"], "HUTUBS");
        assert_eq!(meta["subject"], "pp52");
        assert_eq!(meta["sha256"], sha);
        let leftovers: Vec<String> = std::fs::read_dir(dir.path())
            .expect("list the destination directory")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".backup-") || name.contains(".part-"))
            .collect();
        assert!(leftovers.is_empty(), "scratch files left: {leftovers:?}");
    }

    /// A failed overwrite validation happens before the old pair is touched:
    /// the operator's SOFA and sidecar stay byte-identical.
    #[test]
    fn a_hutubs_overwrite_with_non_hdf5_bytes_keeps_the_old_pair() {
        let dir = TempDir::new("sofa-overwrite-bad");
        let dest = dir.path().join("pp52_HRIRs_measured_uncompressed.sofa");
        let sidecar = dir
            .path()
            .join("pp52_HRIRs_measured_uncompressed.sofa.source.json");
        std::fs::write(&dest, b"the operator's file").expect("write the existing file");
        std::fs::write(&sidecar, b"{\"sha256\":\"old\"}").expect("write the old sidecar");
        let transport = FnTransport(|_: &str| Ok(b"<html>not a sofa</html>".to_vec()));
        let error = download_hutubs_sofa_with_decision(
            &transport,
            "pp52",
            dir.path(),
            HutubsOverwrite::Replace,
        )
        .expect_err("the magic check must refuse");
        assert!(error.to_string().contains("HDF5"), "{error}");
        assert_eq!(std::fs::read(&dest).expect("read"), b"the operator's file");
        assert_eq!(
            std::fs::read(&sidecar).expect("read the old sidecar"),
            b"{\"sha256\":\"old\"}"
        );
    }

    /// A SOFA whose `ListenerShortName` names another subject is refused even
    /// under an overwrite decision; the old pair survives.
    #[test]
    fn a_hutubs_overwrite_with_the_wrong_listener_keeps_the_old_pair() {
        let dir = TempDir::new("sofa-overwrite-listener");
        let dest = dir.path().join("pp52_HRIRs_measured_uncompressed.sofa");
        let sidecar = dir
            .path()
            .join("pp52_HRIRs_measured_uncompressed.sofa.source.json");
        std::fs::write(&dest, b"the operator's file").expect("write the existing file");
        std::fs::write(&sidecar, b"{\"sha256\":\"old\"}").expect("write the old sidecar");
        let bytes = measured_sofa_bytes("pp61");
        let transport = FnTransport(move |_: &str| Ok(bytes.clone()));
        let error = download_hutubs_sofa_with_decision(
            &transport,
            "pp52",
            dir.path(),
            HutubsOverwrite::Replace,
        )
        .expect_err("the listener check must refuse");
        assert!(error.to_string().contains("ListenerShortName"), "{error}");
        assert_eq!(std::fs::read(&dest).expect("read"), b"the operator's file");
        assert_eq!(
            std::fs::read(&sidecar).expect("read the old sidecar"),
            b"{\"sha256\":\"old\"}"
        );
    }

    /// An overwrite decision with no existing destination behaves exactly
    /// like a first download (nothing to preserve, sidecar written).
    #[test]
    fn a_hutubs_overwrite_without_an_existing_file_succeeds_normally() {
        let dir = TempDir::new("sofa-overwrite-missing");
        let bytes = measured_sofa_bytes("pp52");
        let sha = sha256_hex(&bytes);
        let transport = FnTransport(move |_: &str| Ok(bytes.clone()));
        let path = download_hutubs_sofa_with_decision(
            &transport,
            "pp52",
            dir.path(),
            HutubsOverwrite::Replace,
        )
        .expect("a free destination downloads normally");
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                path.with_file_name("pp52_HRIRs_measured_uncompressed.sofa.source.json"),
            )
            .expect("read the sidecar"),
        )
        .expect("the sidecar is JSON");
        assert_eq!(meta["sha256"], sha);
    }

    #[test]
    fn a_hutubs_download_accepts_a_listener_name_without_the_pad() {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
        let dir = TempDir::new("sofa-ok");
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata {
                listener_short_name: "pp8".to_string(),
                ..SofaMetadata::default()
            },
            m: 2,
            r: 2,
            n: 3,
            sampling_rate_hz: 48_000.0,
            ir: (0..12).map(f64::from).collect(),
            delay_samples: vec![0.0; 4],
            source_position: vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        let bytes = abras_core::sofa::write_sofa_bytes(&sofa).expect("encode the fixture");
        let expected_sha = sha256_hex(&bytes);
        let transport = FnTransport(move |_: &str| Ok(bytes.clone()));
        let path = download_hutubs_sofa_with(&transport, "pp08", dir.path())
            .expect("the listener name normalizes to pp08");
        assert_eq!(
            path.file_name().and_then(OsStr::to_str),
            Some("pp8_HRIRs_measured_uncompressed.sofa"),
            "the published stem is unpadded"
        );
        assert!(path.is_file());
        let sidecar = path.with_file_name("pp8_HRIRs_measured_uncompressed.sofa.source.json");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read the sofa sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(meta["dataset"], "HUTUBS");
        assert_eq!(meta["subject"], "pp08");
        assert_eq!(meta["url"], hutubs_url("pp08"));
        assert_eq!(meta["sha256"], expected_sha);
        assert!(meta["fetched_at_unix"].as_u64().unwrap() > 0);
    }

    #[test]
    fn download_paths_stay_inside_the_results_tree() {
        let entry = hd600();
        let good = download_path(Path::new("/cache"), &entry, DownloadKind::Eq)
            .expect("a relative tree path is accepted");
        assert!(good.ends_with(
            "results/oratory1990/over-ear/Sennheiser HD 600/Sennheiser HD 600 ParametricEQ.txt"
        ));
        for (source, path, kind) in [
            (
                "oratory1990",
                "../outside/ParametricEQ.txt",
                DownloadKind::Eq,
            ),
            (
                "oratory1990",
                "/absolute/ParametricEQ.txt",
                DownloadKind::Eq,
            ),
            (
                "oratory1990",
                "over-ear//ParametricEQ.txt",
                DownloadKind::Eq,
            ),
            ("../source", "over-ear/ParametricEQ.txt", DownloadKind::Eq),
            ("oratory1990", "over-ear/README.md", DownloadKind::Eq),
            ("oratory1990", "over-ear/model.csv", DownloadKind::Eq),
        ] {
            let mut broken = entry.clone();
            broken.source = source.to_string();
            broken.eq_path = path.to_string();
            assert!(
                download_path(Path::new("/cache"), &broken, kind).is_err(),
                "`{path}` (source `{source}`) must be refused"
            );
        }
    }

    #[test]
    fn xdg_homes_ignore_relative_values() {
        let home = OsStr::new("/home/operator");
        assert_eq!(
            data_home(Some(OsStr::new("relative")), Some(home)),
            PathBuf::from("/home/operator/.local/share")
        );
        assert_eq!(
            data_home(Some(OsStr::new("/data")), Some(home)),
            PathBuf::from("/data")
        );
        assert_eq!(data_home(None, None), PathBuf::from("."));
        assert_eq!(
            cache_home(None, Some(home)),
            PathBuf::from("/home/operator/.cache")
        );
        assert_eq!(
            default_hutubs_dir().file_name().and_then(OsStr::to_str),
            Some("hutubs")
        );
        assert_eq!(
            autoeq_cache_dir().file_name().and_then(OsStr::to_str),
            Some("autoeq")
        );
        assert_eq!(
            index_cache_dir().file_name().and_then(OsStr::to_str),
            Some("index")
        );
    }

    #[test]
    fn human_ages_are_short_and_monotone() {
        assert_eq!(human_age_s(0), "just now");
        assert_eq!(human_age_s(119), "just now");
        assert_eq!(human_age_s(120), "2 min");
        assert_eq!(human_age_s(3_600), "60 min");
        assert_eq!(human_age_s(7_200), "2 h");
        assert_eq!(human_age_s(172_800), "2 days");
    }

    /// A real `measurements/oratory1990/name_index.tsv` excerpt (fetched
    /// 2026-12-03): the header and `rig` column are exactly what AutoEq
    /// publishes. Duplicate rows index the same measurement under two download
    /// URLs; `ignore` rows are not measurements.
    const NAME_INDEX: &str = "url\tsource_name\tname\tform\trig\n\
https://example.invalid/a.pdf\t1More Quad Driver\t1MORE Quad Driver\tin-ear\tGRAS 43AC\n\
https://example.invalid/b.pdf\t1More Quad Driver\t1MORE Quad Driver\tin-ear\tGRAS 43AC\n\
https://example.invalid/c.pdf\tSennheiser HD 600\tSennheiser HD 600\tover-ear\tGRAS 45BC-10\n\
https://example.invalid/d.pdf\tIgnored\tIgnored Model\tignore\tGRAS 43AC\n\
https://example.invalid/e.pdf\tNot Published\tNot Published Model\tover-ear\tGRAS 43AC\n";

    /// The verified `measurements/<source>/data` tree shape: paths are relative
    /// to `data/` and only `*.csv` blobs count.
    const MEASUREMENT_TREE: &str = r#"{
        "sha": "measurement-tree-sha",
        "truncated": false,
        "tree": [
            {"path": "over-ear/Sennheiser HD 600.csv", "type": "blob"},
            {"path": "in-ear/1MORE Quad Driver.csv", "type": "blob"},
            {"path": "over-ear", "type": "tree"}
        ]
    }"#;

    #[test]
    fn the_name_index_carries_the_rig_and_drops_ignore_rows() {
        let rows = parse_name_index_tsv(NAME_INDEX.as_bytes()).expect("parse the fixture");
        assert_eq!(rows.len(), 4, "the ignore row is not a measurement");
        assert!(rows.iter().all(|row| row.name != "Ignored Model"));
        let hd600 = rows
            .iter()
            .find(|row| row.name == "Sennheiser HD 600")
            .expect("the fixture has the HD 600");
        assert_eq!(hd600.rig, "GRAS 45BC-10");
        assert_eq!(hd600.form, "over-ear");
        assert!(parse_name_index_tsv(b"no name column\nx\ty").is_err());
    }

    #[test]
    fn the_measurement_tree_and_index_join_to_rigged_entries() {
        let rows = parse_name_index_tsv(NAME_INDEX.as_bytes()).expect("parse the index");
        let tree = parse_measurement_tree_json(MEASUREMENT_TREE.as_bytes()).expect("parse tree");
        assert_eq!(tree.source_ref, "measurement-tree-sha");
        assert_eq!(tree.csv_paths.len(), 2);
        let entries = join_measurement_index("oratory1990", &rows, &tree);
        assert_eq!(entries.len(), 2, "one entry per published CSV");
        let hd600 = entries
            .iter()
            .find(|entry| entry.name == "Sennheiser HD 600")
            .expect("HD 600 published");
        assert_eq!(hd600.rig, "GRAS 45BC-10");
        assert_eq!(hd600.tree_path, "over-ear/Sennheiser HD 600.csv");
        let refs = hd600.refs();
        assert_eq!(refs.len(), 1);
        assert_eq!(
            refs[0].url,
            "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/measurements/\
             oratory1990/data/over-ear/Sennheiser%20HD%20600.csv"
        );
        assert_eq!(refs[0].fixture, "GRAS 45BC-10");
        assert_eq!(refs[0].setup, "oratory1990");
        assert_eq!(
            refs[0].cache_rel,
            "measurements/oratory1990/data/over-ear/Sennheiser HD 600.csv"
        );
        // Duplicate index rows collapse to one entry, not two.
        assert_eq!(
            entries
                .iter()
                .filter(|entry| entry.name == "1MORE Quad Driver")
                .count(),
            1
        );
    }

    #[test]
    fn load_measurements_reads_the_tree_and_the_rig_index() {
        let cache = TempDir::new("measurements-load");
        let transport = FnTransport(|url: &str| {
            if url == measurement_tree_url("oratory1990") {
                Ok(MEASUREMENT_TREE.as_bytes().to_vec())
            } else if url == name_index_url("oratory1990") {
                Ok(NAME_INDEX.as_bytes().to_vec())
            } else {
                Err(NetError::Http {
                    status: 404,
                    url: url.to_string(),
                })
            }
        });
        let listing = load_measurements_with(&transport, cache.path(), "oratory1990", 1_000)
            .expect("the fixture routes answer");
        assert_eq!(listing.value.entries.len(), 2);
        assert_eq!(listing.value.source_ref, "measurement-tree-sha");
        assert!(listing.stale.is_none());
        assert!(listing.value.index_note.is_none());

        // Second call with a dead transport must serve the cached listing and
        // label it stale, never an empty list.
        let dead = FnTransport(|url: &str| Err(NetError::Offline(format!("no route to {url}"))));
        let stale = load_measurements_with(&dead, cache.path(), "oratory1990", 2_000)
            .expect("the cache answers");
        assert_eq!(stale.value.entries.len(), 2);
        assert!(
            stale
                .stale
                .as_deref()
                .unwrap_or_default()
                .contains("network unavailable")
        );
    }

    #[test]
    fn a_missing_rig_index_leaves_the_measurements_unknown_not_guessed() {
        let cache = TempDir::new("measurements-no-index");
        let transport = FnTransport(|url: &str| {
            if url == measurement_tree_url("oratory1990") {
                Ok(MEASUREMENT_TREE.as_bytes().to_vec())
            } else {
                Err(NetError::Http {
                    status: 404,
                    url: url.to_string(),
                })
            }
        });
        let listing = load_measurements_with(&transport, cache.path(), "oratory1990", 1_000)
            .expect("the tree alone is a listing");
        assert!(listing.value.entries.is_empty());
        assert!(
            listing
                .value
                .index_note
                .as_deref()
                .unwrap_or_default()
                .contains("no rig index")
        );
    }

    /// A real `squiglink/lab` `config.js` (fetched 2026-12-03), plus the
    /// multi-sample setting the headphone configs use.
    const SQUIGLINK_CONFIG: &str = r#"// Configuration options
const init_phones = ["BKF"],            // Optional. Which graphs to display
      DIR = "data/",                                // Directory where graph files are stored
      default_channels = ["L","R"],                 // Which channels to display
      default_normalization = "dB",                 // Default normalization
      num_samples = 3,                              // Headphone configs: samples per channel
      max_channel_imbalance = 5;
"#;

    /// A `phone_book.json` excerpt in the documented shape: string phones,
    /// object phones with file arrays and suffixes, and a brand suffix.
    const SQUIGLINK_BOOK: &str = r#"[
      {"name": "Demo", "phones": [
        {"name": ["Variations"], "file": ["Combo Variant 1", "Combo Variant 2"],
         "suffix": ["var1", "var2"]},
        "B27"
      ]},
      {"name": "Elysian", "suffix": "Acoustic Labs", "phones": ["Artemis"]}
    ]"#;

    #[test]
    fn the_squiglink_config_reads_the_data_dir_channels_and_samples() {
        let config = parse_squiglink_config(SQUIGLINK_CONFIG);
        assert_eq!(config.dir, "data/");
        assert_eq!(config.channels, ["L", "R"]);
        assert_eq!(config.num_samples, Some(3));
        // A comment mentioning another directory must not win; defaults hold.
        let empty = parse_squiglink_config("// DIR = \"elsewhere/\"\n");
        assert_eq!(empty, SquiglinkConfig::default());
    }

    #[test]
    fn the_phone_book_parses_strings_objects_variants_and_brand_suffixes() {
        let models = parse_squiglink_phone_book(SQUIGLINK_BOOK.as_bytes())
            .expect("parse the documented phone_book shape");
        assert_eq!(models.len(), 4);
        let display: Vec<String> = models.iter().map(SquiglinkModel::display).collect();
        assert!(
            display.iter().any(|s| s == "Demo Variations var1"),
            "{display:?}"
        );
        assert!(
            display.iter().any(|s| s == "Demo Variations var2"),
            "{display:?}"
        );
        assert!(display.iter().any(|s| s == "Demo B27"), "{display:?}");
        assert!(
            display.iter().any(|s| s == "Elysian Acoustic Labs Artemis"),
            "{display:?}"
        );
        assert!(parse_squiglink_phone_book(b"{}").is_err());
        assert!(parse_squiglink_phone_book(b"[]").is_err());
    }

    #[test]
    fn squiglink_urls_follow_the_published_ear_and_reseating_names() {
        assert_eq!(
            squiglink_file_name("B27", MeasurementEar::Left, None),
            "B27 L.txt"
        );
        assert_eq!(
            squiglink_file_name("B27", MeasurementEar::Right, Some(2)),
            "B27 R2.txt"
        );
        assert_eq!(
            squiglink_file_name("B27", MeasurementEar::Unspecified, None),
            "B27.txt"
        );
        assert_eq!(
            squiglink_url("https://crinacle.squig.link", "data/", "B27 L1.txt"),
            "https://crinacle.squig.link/data/B27%20L1.txt"
        );
        let catalogue = SquiglinkCatalogue {
            base: "https://crinacle.squig.link".to_string(),
            config: SquiglinkConfig {
                num_samples: Some(2),
                ..SquiglinkConfig::default()
            },
            models: vec![SquiglinkModel {
                brand: "Demo".to_string(),
                name: "B27".to_string(),
                file: "B27".to_string(),
            }],
        };
        let refs = catalogue.refs_for(&catalogue.models[0]);
        assert_eq!(refs.len(), 4, "two ears × two reseatings");
        assert_eq!(refs[0].fixture, "crinacle.squig.link");
        assert_eq!(refs[0].reseat, Some(1));
        assert!(refs[0].label().ends_with("L1"), "{}", refs[0].label());
        assert_eq!(
            refs[3].cache_rel,
            "squiglink/crinacle.squig.link/B27 R2.txt"
        );
    }

    #[test]
    fn load_squiglink_catalogue_reads_config_and_phone_book() {
        let cache = TempDir::new("squiglink-catalogue");
        let transport = FnTransport(|url: &str| {
            if url == "https://demo.squig.link/config.js" {
                Ok(SQUIGLINK_CONFIG.as_bytes().to_vec())
            } else if url == "https://demo.squig.link/data/phone_book.json" {
                Ok(SQUIGLINK_BOOK.as_bytes().to_vec())
            } else {
                Err(NetError::Http {
                    status: 404,
                    url: url.to_string(),
                })
            }
        });
        let listing = load_squiglink_catalogue_with(
            &transport,
            cache.path(),
            "https://demo.squig.link/",
            1_000,
        )
        .expect("the fixture routes answer");
        assert_eq!(listing.value.base, "https://demo.squig.link");
        assert_eq!(listing.value.host(), "demo.squig.link");
        assert_eq!(listing.value.models.len(), 4);
        assert_eq!(listing.value.config.num_samples, Some(3));
        assert!(listing.stale.is_none());
    }

    #[test]
    fn a_measurement_download_writes_the_bytes_and_a_rig_sidecar() {
        let cache = TempDir::new("measurement-download");
        let transport = FnTransport(|url: &str| {
            assert!(url.contains("Sennheiser%20HD%20600.csv"), "{url}");
            Ok(b"frequency,raw\n20.00,-1.0\n20000.00,0.0\n".to_vec())
        });
        let rows = parse_name_index_tsv(NAME_INDEX.as_bytes()).expect("parse the index");
        let tree = parse_measurement_tree_json(MEASUREMENT_TREE.as_bytes()).expect("parse tree");
        let entry = join_measurement_index("oratory1990", &rows, &tree)
            .into_iter()
            .find(|entry| entry.name == "Sennheiser HD 600")
            .expect("HD 600 published");
        let fetched = download_measurement_with(&transport, &entry.refs()[0], cache.path())
            .expect("the fixture fetch succeeds");
        assert!(fetched.text.starts_with("frequency,raw"));
        assert!(fetched.record.path.exists());
        let sidecar = fetched.record.path.with_file_name(format!(
            "{}.source.json",
            fetched
                .record
                .path
                .file_name()
                .and_then(OsStr::to_str)
                .expect("file name")
        ));
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read the sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(meta["fixture"], "GRAS 45BC-10");
        assert_eq!(meta["setup"], "oratory1990");
        assert_eq!(meta["format"], "AutoEq measurement CSV");
        assert_eq!(meta["ear"], "Unspecified");
        assert_eq!(meta["reseat"], serde_json::Value::Null);
        assert_eq!(meta["source_ref"], "measurement-tree-sha");
        assert_eq!(meta["sha256"], fetched.record.sha256);
    }
}
