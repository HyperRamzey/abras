//! Blind ABX trials, exact binomial statistics, and a signed trial log.
//!
//! An ABX trial presents one of two renderings, A or B, labelled only "X", and
//! the listener answers whether X is the A or the B. The identity is drawn per
//! trial, so a run of correct answers is evidence of discrimination and the
//! probability of a score at least that good under chance (p = 1/2 per trial)
//! is the exact one-tailed binomial tail
//!
//! ```text
//! p(k, n) = sum_{i=k}^{n} C(n, i) / 2^n.
//! ```
//!
//! [`one_tailed_p`] evaluates that sum with exact integer arithmetic for
//! `n <= MAX_TRIALS` (the `u128` range), so the pinned test values are the
//! exact rationals rounded once to `f64`. Above that range the same series is
//! evaluated by a downward recurrence, which is accurate to a few ulp.
//!
//! Each answered trial is recorded with the side of the answer (`+1` for "X is
//! A", `-1` for "X is B") and whether it was correct: the signed score record a
//! sign test consumes. [`TrialLog`] serialises the entries as TSV with a
//! SHA-256 hash chain. Any edit to a recorded trial, its running p-value, the
//! planned count or the seed breaks [`TrialLog::from_text`], so a p-value
//! cannot be edited after the fact without the log refusing to load.
//!
//! # Trust model
//!
//! The hash chain is tamper-evidence, not proof. It establishes that the rows
//! are internally consistent and were not edited after the fact, and the plan
//! row's domain-separated commitment shows that the seed — and therefore every
//! blind coin — was fixed before the first trial, relative to when that
//! commitment was published. Without a trusted timestamp or an external
//! signature over the file, however, the log cannot prove liveness to a third
//! party: it does not establish that a listener actually heard these trials at
//! the claimed time or place. The "signed" in the UI names this hash chain, not
//! a key-based signature.
//!
//! [`AbxSession`] owns the blind draw and the trial state. An optional
//! [`EarlyStop`] guard schedules interim looks; each look multiplies the
//! reported p-value by the number of analyses taken so far (Bonferroni over
//! the peeks), so a session that stops the moment it reaches significance
//! cannot claim the uncorrected p-value.
//!
//! # Sabotage
//!
//! `ABRAS_SABOTAGE_ABX=1` inverts every *reported* p-value (`p -> 1 - p`) in a
//! **test build**. The pinned hand-computed session test then fails, which is
//! how the gate proves the reported statistic is live rather than a constant:
//!
//! ```text
//! ABRAS_SABOTAGE_ABX=1 cargo test -p abras-core --lib abx::tests
//! ```
//!
//! [`sabotage_active`] is compiled to `false` outside `cfg(test)`, so a shipped
//! library ignores the variable and cannot report an inverted p-value.

use std::fmt;
use std::path::Path;

use sha2::{Digest, Sha256};

/// Largest supported planned trial count.
///
/// The exact tail sum is accumulated in `u128`, and `2^n` must fit it, so the
/// hard ceiling is 127. ABX sessions are tens of trials; the limit is a
/// documented contract, not a silently degraded path.
pub const MAX_TRIALS: usize = 127;

/// Test-only sabotage switch: `1` or `true` inverts reported p-values.
pub const SABOTAGE_ABX: &str = "ABRAS_SABOTAGE_ABX";

/// `true` only for an explicit affirmative (`1` or `true`), so a gate or
/// profiling matrix that exports every flag as `0`/`false` cannot perturb a
/// green run. Pure over the value, so the semantics are testable without
/// mutating the process environment shared by concurrent tests.
pub fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `true` when [`SABOTAGE_ABX`] is set to an explicit affirmative.
///
/// Test-only: the reader is read once and is absent from production builds
/// (see the stub below), so a stray environment variable cannot invert the
/// p-value a shipped binary reports.
#[cfg(test)]
pub fn sabotage_active() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_value(std::env::var(SABOTAGE_ABX).ok().as_deref()))
}

/// Production stub: [`SABOTAGE_ABX`] is ignored outside `cfg(test)`.
#[cfg(not(test))]
pub fn sabotage_active() -> bool {
    false
}

/// Apply the sabotage inversion `p -> 1 - p` when `forced`.
///
/// Every reported p-value goes through this one function, so the switch cannot
/// miss a reporting path.
pub fn reported_p(p: f64, forced: bool) -> f64 {
    if forced { 1.0 - p } else { p }
}

fn report_p(p: f64) -> f64 {
    reported_p(p, sabotage_active())
}

/// Which rendering a trial presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    A,
    B,
}

impl Variant {
    pub fn label(self) -> &'static str {
        match self {
            Variant::A => "A",
            Variant::B => "B",
        }
    }

    pub fn other(self) -> Self {
        match self {
            Variant::A => Variant::B,
            Variant::B => Variant::A,
        }
    }

    fn from_label(label: &str) -> Option<Self> {
        match label {
            "A" => Some(Variant::A),
            "B" => Some(Variant::B),
            _ => None,
        }
    }
}

/// The listener's answer to "is X the A or the B?".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Response {
    A,
    B,
}

impl Response {
    pub fn label(self) -> &'static str {
        match self {
            Response::A => "A",
            Response::B => "B",
        }
    }

    /// The signed record of the answer: `+1` for "X is A", `-1` for "X is B".
    pub fn sign(self) -> i8 {
        match self {
            Response::A => 1,
            Response::B => -1,
        }
    }

    pub fn as_variant(self) -> Variant {
        match self {
            Response::A => Variant::A,
            Response::B => Variant::B,
        }
    }

    fn from_label(label: &str) -> Option<Self> {
        match label {
            "A" => Some(Response::A),
            "B" => Some(Response::B),
            _ => None,
        }
    }
}

/// One answered trial, exactly as it is logged.
#[derive(Clone, Debug, PartialEq)]
pub struct Trial {
    /// 1-based trial number.
    pub index: usize,
    /// The hidden identity of X, revealed only after the answer.
    pub x_is: Variant,
    pub response: Response,
    pub correct: bool,
    /// `+1` when the answer was "X is A", `-1` when it was "X is B".
    pub sign: i8,
    /// Exact one-tailed p-value over the trials answered so far (after the
    /// sabotage switch).
    pub p_value: f64,
}

impl Trial {
    fn new(index: usize, x_is: Variant, response: Response, p_value: f64) -> Self {
        Self {
            index,
            x_is,
            response,
            correct: x_is == response.as_variant(),
            sign: response.sign(),
            p_value,
        }
    }
}

/// Pre-scheduled interim looks for the early-stopping guard.
///
/// A look is taken after every `checkpoint_every` trials, starting at
/// `min_trials`. The look at trial `n` may stop the session when
/// `p(n) * looks <= alpha`, where `looks` counts the analyses taken so far
/// (Bonferroni over optional stopping).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarlyStop {
    pub min_trials: usize,
    pub checkpoint_every: usize,
    pub alpha: f64,
}

/// One ABX run's immutable plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbxConfig {
    /// Planned number of trials, `1..=MAX_TRIALS`.
    pub trials: usize,
    /// Seed for the per-trial fair coin that picks whether X is A or B.
    pub seed: u64,
    /// Optional early-stopping guard.
    pub early_stop: Option<EarlyStop>,
}

impl Default for AbxConfig {
    fn default() -> Self {
        Self {
            trials: 12,
            seed: 0x0AB5_2026,
            early_stop: None,
        }
    }
}

/// Domain separator for [`commitment`].
///
/// The TSV log's chain head hashes the plan line, which also contains the
/// seed; prefixing a distinct versioned label keeps the pre-session commitment
/// from ever colliding with that chain value.
const COMMITMENT_DOMAIN: &[u8] = b"abras/abx/commitment/v1";

/// SHA-256 commitment to a session's blind draw, safe to publish before the
/// first trial.
///
/// The digest is domain-separated and binds the seed (which [`AbxSession`]
/// expands into the per-trial coin flips) and the planned trial count.
/// Publishing it at session start and revealing the seed only after the final
/// answer lets the subject verify afterwards that the flips were fixed in
/// advance, without being able to replay them during the run. The same digest
/// is written into the TSV plan row, so a verifier can recompute it from the
/// seed the finished log reveals.
pub fn commitment(seed: u64, trials: usize) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(COMMITMENT_DOMAIN);
    hasher.update(seed.to_le_bytes());
    hasher.update((trials as u64).to_le_bytes());
    hasher.finalize().into()
}

/// Lowercase hex form of [`commitment`], the form the UI publishes.
pub fn commitment_hex(seed: u64, trials: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in commitment(seed, trials) {
        write!(out, "{byte:02x}").expect("writing to a String cannot fail");
    }
    out
}

impl AbxConfig {
    /// Reject a plan that cannot be run or whose guard is ill-formed.
    pub fn validate(&self) -> Result<(), AbxError> {
        if self.trials == 0 {
            return Err(AbxError::ZeroTrials);
        }
        if self.trials > MAX_TRIALS {
            return Err(AbxError::TooManyTrials {
                trials: self.trials,
                max: MAX_TRIALS,
            });
        }
        if let Some(es) = self.early_stop {
            if es.min_trials == 0 || es.min_trials > self.trials {
                return Err(AbxError::InvalidEarlyStop(
                    "min_trials must be in 1..=trials",
                ));
            }
            if es.checkpoint_every == 0 {
                return Err(AbxError::InvalidEarlyStop(
                    "checkpoint_every must be at least 1",
                ));
            }
            if !(es.alpha > 0.0 && es.alpha < 1.0) {
                return Err(AbxError::InvalidEarlyStop("alpha must be in (0, 1)"));
            }
        }
        Ok(())
    }
}

/// A configuration, session, or log failure.
#[derive(Clone, Debug, PartialEq)]
pub enum AbxError {
    ZeroTrials,
    TooManyTrials { trials: usize, max: usize },
    InvalidEarlyStop(&'static str),
    SessionFinished,
    TrialAlreadyPending,
    NoTrialPending,
    LogParse(String),
    LogChainMismatch { trial: usize },
    LogIo(String),
}

impl fmt::Display for AbxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AbxError::ZeroTrials => write!(f, "an ABX session needs at least one trial"),
            AbxError::TooManyTrials { trials, max } => {
                write!(
                    f,
                    "{trials} trials exceeds the exact-statistics limit of {max}"
                )
            }
            AbxError::InvalidEarlyStop(why) => write!(f, "invalid early-stop guard: {why}"),
            AbxError::SessionFinished => write!(f, "the ABX session is finished"),
            AbxError::TrialAlreadyPending => {
                write!(f, "answer the pending ABX trial before starting the next")
            }
            AbxError::NoTrialPending => write!(f, "no ABX trial is waiting for an answer"),
            AbxError::LogParse(why) => write!(f, "unreadable ABX log: {why}"),
            AbxError::LogChainMismatch { trial } => {
                write!(
                    f,
                    "ABX log hash chain broke at trial {trial}: the log was edited"
                )
            }
            AbxError::LogIo(why) => write!(f, "ABX log I/O failed: {why}"),
        }
    }
}

impl std::error::Error for AbxError {}

/// Exact one-tailed binomial p-value `P(X >= k)` for `X ~ Binomial(n, 1/2)`.
///
/// `n == 0` and `k == 0` are the no-evidence case and return `1.0`. `k > n` is
/// clamped to `n`. For `n <= 127` the numerator is the exact integer tail
/// (the `u128` range) divided once by the exactly representable `2^n`; above
/// 127 the terms are accumulated downward in `f64`.
pub fn one_tailed_p(k: usize, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let k = k.min(n);
    if k == 0 {
        return 1.0;
    }
    if n <= MAX_TRIALS {
        let mut tail: u128 = 0;
        for i in k..=n {
            tail += binomial(n, i);
        }
        tail as f64 / 2.0_f64.powi(n as i32)
    } else {
        // term_i = C(n, i)/2^n, walked upward from i = n with
        // C(n, i) = C(n, i+1) * (i+1) / (n-i).
        let mut term = 2.0_f64.powi(-(n as i32));
        let mut sum = term;
        for i in (k..n).rev() {
            term *= (i as f64 + 1.0) / ((n - i) as f64);
            sum += term;
        }
        sum.min(1.0)
    }
}

/// `C(n, k)` in `u128`; exact for `n <= 127`.
fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    let mut c: u128 = 1;
    for i in 0..k {
        // C(n, i+1) = C(n, i) * (n-i) / (i+1); the division is exact.
        c = c * (n - i) as u128 / (i + 1) as u128;
    }
    c
}

/// Replay the pre-scheduled early-stopping looks over a trial sequence.
///
/// `p_at(n)` returns the running p-value after trial `n` (1-based), or `None`
/// when that trial has not been answered. Returns the number of looks taken
/// and whether one of them met `alpha` before the planned end. The final
/// planned trial is the report, not an early stop, so it is not a look.
fn replay_early_stop(config: &AbxConfig, p_at: impl Fn(usize) -> Option<f64>) -> (usize, bool) {
    let Some(es) = config.early_stop else {
        return (0, false);
    };
    let mut looks = 0usize;
    for n in 1..config.trials {
        if n < es.min_trials || (n - es.min_trials) % es.checkpoint_every != 0 {
            continue;
        }
        let Some(p) = p_at(n) else {
            break;
        };
        looks += 1;
        if (p * looks as f64).min(1.0) <= es.alpha {
            return (looks, true);
        }
    }
    (looks, false)
}

/// Number of analyses a Bonferroni correction must cover: the interim looks
/// plus the final report when the session ran to its planned end.
fn analyses_for(
    config: &AbxConfig,
    completed: usize,
    p_at: impl Fn(usize) -> Option<f64>,
) -> usize {
    let (looks, early) = replay_early_stop(config, p_at);
    if completed == config.trials && !early {
        looks + 1
    } else {
        looks.max(1)
    }
}

/// A run's final numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbxSummary {
    pub planned: usize,
    pub completed: usize,
    pub correct: usize,
    pub p_value: f64,
    pub adjusted_p_value: f64,
    pub early_stopped: bool,
}

impl AbxSummary {
    /// Whether the run reached `alpha` after the multiple-look correction.
    pub fn significant(&self, alpha: f64) -> bool {
        self.adjusted_p_value <= alpha
    }
}

/// SplitMix64: a tiny deterministic stream for the per-trial fair coin.
///
/// The blind draw must be reproducible from the logged seed, so it cannot use
/// a wall-clock or OS entropy source at trial time.
struct CoinRng(u64);

impl CoinRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn coin(&mut self) -> Variant {
        if self.next_u64() & 1 == 0 {
            Variant::A
        } else {
            Variant::B
        }
    }
}

/// One blind ABX run.
pub struct AbxSession {
    config: AbxConfig,
    rng: CoinRng,
    trials: Vec<Trial>,
    pending: Option<Variant>,
}

impl AbxSession {
    pub fn new(config: AbxConfig) -> Result<Self, AbxError> {
        config.validate()?;
        Ok(Self {
            config,
            rng: CoinRng::new(config.seed),
            trials: Vec::new(),
            pending: None,
        })
    }

    pub fn config(&self) -> AbxConfig {
        self.config
    }

    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }

    pub fn completed(&self) -> usize {
        self.trials.len()
    }

    pub fn remaining(&self) -> usize {
        self.config.trials.saturating_sub(self.trials.len())
    }

    /// The hidden identity of the trial awaiting an answer, if any. The GUI
    /// must use this only to drive playback, never to render a label.
    pub fn pending_variant(&self) -> Option<Variant> {
        self.pending
    }

    pub fn correct(&self) -> usize {
        self.trials.iter().filter(|t| t.correct).count()
    }

    pub fn incorrect(&self) -> usize {
        self.completed() - self.correct()
    }

    /// Number of interim looks taken so far.
    pub fn looks(&self) -> usize {
        replay_early_stop(&self.config, |n| self.trials.get(n - 1).map(|t| t.p_value)).0
    }

    /// Whether an interim look ended the session before its planned end.
    pub fn stopped_early(&self) -> bool {
        replay_early_stop(&self.config, |n| self.trials.get(n - 1).map(|t| t.p_value)).1
    }

    pub fn is_finished(&self) -> bool {
        self.stopped_early() || self.completed() == self.config.trials
    }

    /// Running exact one-tailed p-value after the last answer (`1.0` before
    /// the first), after the sabotage switch.
    pub fn p_value(&self) -> f64 {
        self.trials.last().map_or(1.0, |t| t.p_value)
    }

    /// Number of analyses the adjusted p-value corrects for.
    pub fn analyses(&self) -> usize {
        analyses_for(&self.config, self.completed(), |n| {
            self.trials.get(n - 1).map(|t| t.p_value)
        })
    }

    /// `p * analyses`, capped at 1.
    pub fn adjusted_p_value(&self) -> f64 {
        (self.p_value() * self.analyses() as f64).min(1.0)
    }

    /// Start the next trial and return the hidden identity X actually is.
    ///
    /// The return value drives playback; it is not a label to display. The
    /// identity stays hidden until [`answer`](Self::answer) records the
    /// response.
    pub fn begin_trial(&mut self) -> Result<Variant, AbxError> {
        if self.is_finished() {
            return Err(AbxError::SessionFinished);
        }
        if self.pending.is_some() {
            return Err(AbxError::TrialAlreadyPending);
        }
        let x_is = self.rng.coin();
        self.pending = Some(x_is);
        Ok(x_is)
    }

    /// Answer the pending trial, append it to the log, and return it.
    pub fn answer(&mut self, response: Response) -> Result<&Trial, AbxError> {
        let x_is = self.pending.take().ok_or(AbxError::NoTrialPending)?;
        let index = self.completed() + 1;
        let correct = self.correct() + usize::from(x_is == response.as_variant());
        let p_value = report_p(one_tailed_p(correct, index));
        self.trials.push(Trial::new(index, x_is, response, p_value));
        Ok(self.trials.last().expect("just pushed"))
    }

    /// Final or running numbers.
    pub fn summary(&self) -> AbxSummary {
        AbxSummary {
            planned: self.config.trials,
            completed: self.completed(),
            correct: self.correct(),
            p_value: self.p_value(),
            adjusted_p_value: self.adjusted_p_value(),
            early_stopped: self.stopped_early(),
        }
    }

    /// Snapshot the session as a persistable, hash-chained log.
    pub fn log(&self) -> TrialLog {
        TrialLog::from_session(self)
    }
}

const LOG_MAGIC: &str = "abras-abx-log v1";
const LOG_COLUMNS: &str = "trial\tx_is\tresponse\tcorrect\tsign\tp\tchain";

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn chain_head(meta_line: &str) -> String {
    sha256_hex(&format!("{LOG_MAGIC}\n{meta_line}\n"))
}

fn chain_next(previous: &str, base: &str) -> String {
    sha256_hex(&format!("{previous}\n{base}"))
}

fn meta_line(config: &AbxConfig) -> String {
    let (early, min, every, alpha) = match config.early_stop {
        Some(es) => (1u8, es.min_trials, es.checkpoint_every, es.alpha),
        None => (0u8, 0usize, 1usize, 0.05f64),
    };
    format!(
        "# planned={} seed={} early={early} min={min} every={every} alpha={alpha} commitment={}",
        config.trials,
        config.seed,
        commitment_hex(config.seed, config.trials)
    )
}

fn parse_meta(line: &str) -> Result<AbxConfig, AbxError> {
    let mut planned = None;
    let mut seed = None;
    let mut early = None;
    let mut min = None;
    let mut every = None;
    let mut alpha = None;
    let mut commitment = None;
    for token in line.trim_start_matches('#').split_whitespace() {
        let Some((key, value)) = token.split_once('=') else {
            return Err(AbxError::LogParse(format!(
                "metadata token `{token}` is not key=value"
            )));
        };
        match key {
            "planned" => planned = value.parse().ok(),
            "seed" => seed = value.parse().ok(),
            "early" => early = value.parse::<u8>().ok(),
            "min" => min = value.parse().ok(),
            "every" => every = value.parse().ok(),
            "alpha" => alpha = value.parse().ok(),
            "commitment" => commitment = Some(value),
            _ => return Err(AbxError::LogParse(format!("unknown metadata key `{key}`"))),
        }
    }
    let early = early.ok_or_else(|| AbxError::LogParse("missing `early`".into()))?;
    let config = AbxConfig {
        trials: planned.ok_or_else(|| AbxError::LogParse("missing `planned`".into()))?,
        seed: seed.ok_or_else(|| AbxError::LogParse("missing `seed`".into()))?,
        early_stop: if early == 0 {
            None
        } else {
            Some(EarlyStop {
                min_trials: min.ok_or_else(|| AbxError::LogParse("missing `min`".into()))?,
                checkpoint_every: every
                    .ok_or_else(|| AbxError::LogParse("missing `every`".into()))?,
                alpha: alpha.ok_or_else(|| AbxError::LogParse("missing `alpha`".into()))?,
            })
        },
    };
    config
        .validate()
        .map_err(|e| AbxError::LogParse(e.to_string()))?;
    let commitment = commitment
        .ok_or_else(|| AbxError::LogParse("missing `commitment` in the plan row".into()))?;
    let expected = commitment_hex(config.seed, config.trials);
    if commitment != expected.as_str() {
        return Err(AbxError::LogParse(format!(
            "the plan row's commitment does not match its seed and trial count \
             (expected {expected})"
        )));
    }
    Ok(config)
}

/// A run's signed trial records and the plan they were produced under.
///
/// The text form is TSV with a SHA-256 chain. The plan row — the first row
/// after the magic — carries the domain-separated `commitment=` digest of its
/// seed and planned count, and the chain head hashes that row; each trial row
/// then hashes the previous chain value and its first six fields.
/// [`from_text`](Self::from_text) recomputes the plan commitment, recomputes
/// the chain, checks each row's `correct`/`sign` against its recorded identity
/// and answer, and refuses to load an edited log. The chain is
/// tamper-evidence, not a third-party proof of liveness (see the module's
/// trust model).
#[derive(Clone, Debug, PartialEq)]
pub struct TrialLog {
    pub config: AbxConfig,
    pub trials: Vec<Trial>,
}

impl TrialLog {
    pub fn from_session(session: &AbxSession) -> Self {
        Self {
            config: session.config,
            trials: session.trials.clone(),
        }
    }

    pub fn completed(&self) -> usize {
        self.trials.len()
    }

    pub fn correct(&self) -> usize {
        self.trials.iter().filter(|t| t.correct).count()
    }

    pub fn p_value(&self) -> f64 {
        self.trials.last().map_or(1.0, |t| t.p_value)
    }

    pub fn looks(&self) -> usize {
        replay_early_stop(&self.config, |n| self.trials.get(n - 1).map(|t| t.p_value)).0
    }

    pub fn early_stopped(&self) -> bool {
        replay_early_stop(&self.config, |n| self.trials.get(n - 1).map(|t| t.p_value)).1
    }

    pub fn analyses(&self) -> usize {
        analyses_for(&self.config, self.completed(), |n| {
            self.trials.get(n - 1).map(|t| t.p_value)
        })
    }

    pub fn adjusted_p_value(&self) -> f64 {
        (self.p_value() * self.analyses() as f64).min(1.0)
    }

    pub fn summary(&self) -> AbxSummary {
        AbxSummary {
            planned: self.config.trials,
            completed: self.completed(),
            correct: self.correct(),
            p_value: self.p_value(),
            adjusted_p_value: self.adjusted_p_value(),
            early_stopped: self.early_stopped(),
        }
    }

    /// Serialise the plan, a human-readable score line, and the chained rows.
    pub fn to_text(&self) -> String {
        let meta = meta_line(&self.config);
        let mut chain = chain_head(&meta);
        let mut out = String::new();
        out.push_str("# ");
        out.push_str(LOG_MAGIC);
        out.push('\n');
        out.push_str(&meta);
        out.push('\n');
        out.push_str(&format!(
            "# score={}/{} p={} adjusted_p={} looks={}\n",
            self.correct(),
            self.completed(),
            self.p_value(),
            self.adjusted_p_value(),
            self.looks()
        ));
        out.push_str(LOG_COLUMNS);
        out.push('\n');
        for trial in &self.trials {
            let base = format!(
                "{}\t{}\t{}\t{}\t{:+}\t{}",
                trial.index,
                trial.x_is.label(),
                trial.response.label(),
                trial.correct,
                trial.sign,
                trial.p_value
            );
            let next = chain_next(&chain, &base);
            out.push_str(&base);
            out.push('\t');
            out.push_str(&next);
            out.push('\n');
            chain = next;
        }
        out
    }

    /// Parse and verify a log produced by [`to_text`](Self::to_text).
    pub fn from_text(text: &str) -> Result<Self, AbxError> {
        let mut lines = text.lines();
        let magic = lines
            .next()
            .ok_or_else(|| AbxError::LogParse("empty file".into()))?
            .trim_end();
        let expected_magic = format!("# {LOG_MAGIC}");
        if magic != expected_magic {
            return Err(AbxError::LogParse(format!(
                "expected `{expected_magic}`, got `{magic}`"
            )));
        }
        let meta = lines
            .next()
            .ok_or_else(|| AbxError::LogParse("missing plan line".into()))?;
        let config = parse_meta(meta)?;
        let mut chain = chain_head(meta);

        let mut line = lines
            .next()
            .ok_or_else(|| AbxError::LogParse("missing score line and column header".into()))?;
        if line.starts_with("# score=") {
            line = lines
                .next()
                .ok_or_else(|| AbxError::LogParse("missing column header".into()))?;
        }
        if line != LOG_COLUMNS {
            return Err(AbxError::LogParse(format!(
                "missing column header, got `{line}`"
            )));
        }

        let mut trials = Vec::new();
        for (row, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() != 7 {
                return Err(AbxError::LogParse(format!(
                    "row {}: expected 7 fields, got {}",
                    row + 1,
                    fields.len()
                )));
            }
            let index: usize = fields[0].parse().map_err(|_| {
                AbxError::LogParse(format!("row {}: bad trial number `{}`", row + 1, fields[0]))
            })?;
            let x_is = Variant::from_label(fields[1]).ok_or_else(|| {
                AbxError::LogParse(format!("row {}: bad X identity `{}`", row + 1, fields[1]))
            })?;
            let response = Response::from_label(fields[2]).ok_or_else(|| {
                AbxError::LogParse(format!("row {}: bad answer `{}`", row + 1, fields[2]))
            })?;
            let correct: bool = fields[3].parse().map_err(|_| {
                AbxError::LogParse(format!("row {}: bad correctness `{}`", row + 1, fields[3]))
            })?;
            let sign: i8 = fields[4].parse().map_err(|_| {
                AbxError::LogParse(format!("row {}: bad sign `{}`", row + 1, fields[4]))
            })?;
            let p_value: f64 = fields[5].parse().map_err(|_| {
                AbxError::LogParse(format!("row {}: bad p-value `{}`", row + 1, fields[5]))
            })?;

            let base = fields[..6].join("\t");
            let expected = chain_next(&chain, &base);
            if expected != fields[6] {
                return Err(AbxError::LogChainMismatch { trial: index });
            }
            if index != trials.len() + 1 {
                return Err(AbxError::LogParse(format!(
                    "row {}: trial number {index} is out of order",
                    row + 1
                )));
            }
            let want_correct = x_is == response.as_variant();
            if correct != want_correct {
                return Err(AbxError::LogParse(format!(
                    "row {}: `correct={correct}` contradicts X was {x_is:?} answered {response:?}",
                    row + 1
                )));
            }
            if sign != response.sign() {
                return Err(AbxError::LogParse(format!(
                    "row {}: sign {sign:+} contradicts the recorded answer",
                    row + 1
                )));
            }
            chain = expected;
            trials.push(Trial {
                index,
                x_is,
                response,
                correct,
                sign,
                p_value,
            });
        }
        Ok(Self { config, trials })
    }

    /// Write the chained text, creating the parent directory if needed.
    pub fn write(&self, path: &Path) -> Result<(), AbxError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| AbxError::LogIo(format!("create {}: {e}", parent.display())))?;
        }
        std::fs::write(path, self.to_text())
            .map_err(|e| AbxError::LogIo(format!("{}: {e}", path.display())))
    }

    /// Read and verify a log written by [`write`](Self::write).
    pub fn read(path: &Path) -> Result<Self, AbxError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| AbxError::LogIo(format!("{}: {e}", path.display())))?;
        Self::from_text(&text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(config: AbxConfig) -> AbxSession {
        AbxSession::new(config).expect("valid ABX config")
    }

    fn answer_truth(session: &mut AbxSession) {
        let truth = session.begin_trial().expect("trial available");
        let response = match truth {
            Variant::A => Response::A,
            Variant::B => Response::B,
        };
        session.answer(response).expect("answer accepted");
    }

    /// Hand-computed exact tails: 1/1024, 11/1024, 56/1024, 638/1024, 1,
    /// 79/4096, 1/2, 1/128 and 21700/2^20. Every value is a dyadic rational
    /// and therefore exactly representable in `f64`.
    #[test]
    fn one_tailed_p_matches_the_hand_computed_exact_tails() {
        let cases = [
            (10usize, 10usize, 1.0 / 1024.0),
            (9, 10, 11.0 / 1024.0),
            (8, 10, 56.0 / 1024.0),
            (5, 10, 638.0 / 1024.0),
            (0, 10, 1.0),
            (10, 12, 79.0 / 4096.0),
            (3, 5, 0.5),
            (1, 1, 0.5),
            (7, 7, 1.0 / 128.0),
            (15, 20, 21_700.0 / 1_048_576.0),
        ];
        for (k, n, want) in cases {
            assert_eq!(one_tailed_p(k, n), want, "p({k}, {n})");
        }
    }

    /// The reported value is the exact tail, not a re-derived approximation.
    ///
    /// Sabotage target: with `ABRAS_SABOTAGE_ABX=1` the reported p is
    /// `1 - 1/1024` and this test fails, proving the statistic is live.
    #[test]
    fn session_reports_the_hand_computed_p_value_on_a_perfect_score() {
        let mut run = session(AbxConfig {
            trials: 10,
            seed: 7,
            early_stop: None,
        });
        for _ in 0..10 {
            answer_truth(&mut run);
        }
        assert!(run.is_finished());
        assert_eq!(run.completed(), 10);
        assert_eq!(run.correct(), 10);
        assert_eq!(run.p_value(), 0.0009765625);
        assert_eq!(run.adjusted_p_value(), 0.0009765625);
    }

    /// The sabotage helper is exactly the `p -> 1 - p` inversion, and the flag
    /// accepts only an explicit affirmative.
    #[test]
    fn sabotage_inverts_only_when_explicitly_enabled() {
        assert_eq!(reported_p(0.25, false), 0.25);
        assert_eq!(reported_p(0.25, true), 0.75);
        assert_eq!(reported_p(0.0, true), 1.0);
        assert!(!sabotage_flag_value(None));
        assert!(!sabotage_flag_value(Some("")));
        assert!(!sabotage_flag_value(Some("0")));
        assert!(!sabotage_flag_value(Some("false")));
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
    }

    /// The pre-session commitment is a stable, domain-separated digest of the
    /// seed and the planned count. The pinned vector comes from an independent
    /// Python `hashlib` implementation of the same construction
    /// (`sha256(b"abras/abx/commitment/v1" + seed_le64 + trials_le64)`), so a
    /// change to the domain, field order, or width is caught.
    #[test]
    fn commitment_binds_the_seed_and_the_planned_trials() {
        let want = "5386476cead155119787d6e22347896c48dbcf7564f4ddc4c5e67bf68e13235e";
        assert_eq!(commitment_hex(0x0AB5_2026, 12), want);
        assert_eq!(commitment(0x0AB5_2026, 12), commitment(0x0AB5_2026, 12));
        assert_ne!(
            commitment(0x0AB5_2027, 12),
            commitment(0x0AB5_2026, 12),
            "the commitment must bind the seed"
        );
        assert_ne!(
            commitment(0x0AB5_2026, 13),
            commitment(0x0AB5_2026, 12),
            "the commitment must bind the planned trial count"
        );
    }

    /// Same seed -> same blind sequence; the coin is fair across a run.
    #[test]
    fn the_blind_draw_is_reproducible_and_mixed() {
        let config = AbxConfig {
            trials: 64,
            seed: 0x5EED_1234,
            early_stop: None,
        };
        let mut a = session(config);
        let mut b = session(config);
        let mut a_count = 0usize;
        for _ in 0..64 {
            let va = a.begin_trial().unwrap();
            let vb = b.begin_trial().unwrap();
            assert_eq!(va, vb, "the same seed must replay the same sequence");
            if va == Variant::A {
                a_count += 1;
            }
            a.answer(Response::A).unwrap();
            b.answer(Response::A).unwrap();
        }
        assert!(
            (16..48).contains(&a_count),
            "coin is lopsided: {a_count}/64 A"
        );
    }

    /// A trial must be begun before it is answered, answered before the next,
    /// and nothing can start after the planned end.
    #[test]
    fn trial_transitions_are_enforced() {
        let mut run = session(AbxConfig {
            trials: 2,
            seed: 1,
            early_stop: None,
        });
        assert_eq!(run.answer(Response::A), Err(AbxError::NoTrialPending));
        run.begin_trial().unwrap();
        assert_eq!(run.begin_trial(), Err(AbxError::TrialAlreadyPending));
        run.answer(Response::A).unwrap();
        run.begin_trial().unwrap();
        run.answer(Response::B).unwrap();
        assert!(run.is_finished());
        assert_eq!(run.begin_trial(), Err(AbxError::SessionFinished));
    }

    /// The guard's first scheduled look is not enough on its own
    /// (`p(4/4) = 1/16 = 0.0625 > 0.05`); the second look at 8/8 is
    /// (`p(8/8) * 2 = 2/256 = 0.0078125 <= 0.05`).
    #[test]
    fn early_stop_guard_corrects_for_the_number_of_looks() {
        let mut run = session(AbxConfig {
            trials: 12,
            seed: 3,
            early_stop: Some(EarlyStop {
                min_trials: 4,
                checkpoint_every: 4,
                alpha: 0.05,
            }),
        });
        for _ in 0..4 {
            answer_truth(&mut run);
        }
        assert_eq!(run.p_value(), 0.0625);
        assert_eq!(run.looks(), 1);
        assert_eq!(run.adjusted_p_value(), 0.0625);
        assert!(!run.stopped_early());
        assert!(!run.is_finished());

        for _ in 0..4 {
            answer_truth(&mut run);
        }
        assert_eq!(run.p_value(), 0.00390625);
        assert_eq!(run.looks(), 2);
        assert_eq!(run.adjusted_p_value(), 0.0078125);
        assert!(run.stopped_early());
        assert!(run.is_finished());
        assert_eq!(run.begin_trial(), Err(AbxError::SessionFinished));
        assert_eq!(run.analyses(), 2);
    }

    /// Without a guard there are no interim looks, and a completed run has
    /// exactly one analysis, so the adjusted p is the plain p.
    #[test]
    fn early_stop_is_opt_in_and_a_completed_run_has_one_analysis() {
        let mut run = session(AbxConfig {
            trials: 6,
            seed: 11,
            early_stop: None,
        });
        for _ in 0..6 {
            answer_truth(&mut run);
        }
        assert_eq!(run.looks(), 0);
        assert!(!run.stopped_early());
        assert_eq!(run.analyses(), 1);
        assert_eq!(run.adjusted_p_value(), 1.0 / 64.0);
        assert!(run.summary().significant(0.05));
    }

    /// A completed run with a guard that never fired still pays for the final
    /// look: analyses = interim looks + 1.
    #[test]
    fn a_completed_guarded_run_counts_the_final_look_too() {
        let mut run = session(AbxConfig {
            trials: 8,
            seed: 13,
            early_stop: Some(EarlyStop {
                min_trials: 4,
                checkpoint_every: 4,
                alpha: 0.01,
            }),
        });
        for _ in 0..8 {
            // Answer the opposite of the truth so the guard never fires.
            let truth = run.begin_trial().unwrap();
            run.answer(match truth {
                Variant::A => Response::B,
                Variant::B => Response::A,
            })
            .unwrap();
        }
        assert_eq!(run.correct(), 0);
        assert!(!run.stopped_early());
        assert_eq!(run.looks(), 1);
        assert_eq!(run.analyses(), 2);
        assert_eq!(run.p_value(), 1.0);
        assert_eq!(run.adjusted_p_value(), 1.0);
    }

    #[test]
    fn config_validation_rejects_unrunnable_plans() {
        assert_eq!(
            AbxConfig {
                trials: 0,
                ..AbxConfig::default()
            }
            .validate(),
            Err(AbxError::ZeroTrials)
        );
        assert!(matches!(
            AbxConfig {
                trials: MAX_TRIALS + 1,
                ..AbxConfig::default()
            }
            .validate(),
            Err(AbxError::TooManyTrials { .. })
        ));
        for early_stop in [
            EarlyStop {
                min_trials: 0,
                checkpoint_every: 1,
                alpha: 0.05,
            },
            EarlyStop {
                min_trials: 5,
                checkpoint_every: 1,
                alpha: 0.05,
            },
            EarlyStop {
                min_trials: 1,
                checkpoint_every: 0,
                alpha: 0.05,
            },
            EarlyStop {
                min_trials: 1,
                checkpoint_every: 1,
                alpha: 0.0,
            },
            EarlyStop {
                min_trials: 1,
                checkpoint_every: 1,
                alpha: 1.0,
            },
        ] {
            assert!(
                matches!(
                    AbxConfig {
                        trials: 4,
                        seed: 1,
                        early_stop: Some(early_stop),
                    }
                    .validate(),
                    Err(AbxError::InvalidEarlyStop(_))
                ),
                "guard {early_stop:?} must be rejected"
            );
        }
    }

    /// A log round-trips through text and carries both signs of the answer.
    #[test]
    fn signed_log_round_trips_and_keeps_both_signs() {
        let mut run = session(AbxConfig {
            trials: 6,
            seed: 21,
            early_stop: None,
        });
        for i in 0..6 {
            let truth = run.begin_trial().unwrap();
            // Alternate a correct answer and a fixed A answer.
            let response = if i % 2 == 0 {
                match truth {
                    Variant::A => Response::A,
                    Variant::B => Response::B,
                }
            } else {
                Response::A
            };
            run.answer(response).unwrap();
        }
        let log = run.log();
        let text = log.to_text();
        assert!(text.contains("\t+1\t"), "an A answer must record +1");
        assert!(text.contains("\t-1\t"), "a B answer must record -1");
        let back = TrialLog::from_text(&text).expect("untouched log verifies");
        assert_eq!(back, log);
        assert_eq!(back.correct(), run.correct());
        assert_eq!(back.p_value(), run.p_value());
    }

    /// Editing any recorded field breaks the chain instead of loading a
    /// different p-value.
    #[test]
    fn a_tampered_entry_breaks_the_hash_chain() {
        let mut run = session(AbxConfig {
            trials: 4,
            seed: 5,
            early_stop: None,
        });
        for _ in 0..4 {
            answer_truth(&mut run);
        }
        let text = run.log().to_text();
        for tampered in [
            text.replacen("\ttrue\t", "\tfalse\t", 1),
            text.replacen("\tA\t", "\tB\t", 1),
        ] {
            assert_ne!(tampered, text, "the tamper pattern must hit the log");
            assert!(
                matches!(
                    TrialLog::from_text(&tampered),
                    Err(AbxError::LogChainMismatch { .. })
                ),
                "an edited trial row must not load"
            );
        }
        // Editing the plan row is caught earlier, by the commitment check: the
        // plan count changed but the digest still covers the old one.
        let tampered = text.replacen("planned=4", "planned=5", 1);
        assert_ne!(tampered, text, "the tamper pattern must hit the log");
        assert!(
            matches!(TrialLog::from_text(&tampered), Err(AbxError::LogParse(_))),
            "an edited plan row must not load"
        );
    }

    /// The plan row is the first row after the magic and carries the
    /// domain-separated commitment, so a verifier can recompute it from the
    /// seed the finished log reveals. The check runs even with no trial rows,
    /// which is the only case where the commitment is the sole guard.
    #[test]
    fn the_plan_row_carries_the_commitment_that_from_text_checks() {
        let config = AbxConfig {
            trials: 3,
            seed: 42,
            early_stop: None,
        };
        let text = TrialLog {
            config,
            trials: Vec::new(),
        }
        .to_text();
        let plan = text.lines().nth(1).expect("plan row");
        assert!(
            plan.starts_with("# planned=3 seed=42 "),
            "plan row: {plan:?}"
        );
        let commitment = commitment_hex(config.seed, config.trials);
        assert!(
            plan.contains(&format!("commitment={commitment}")),
            "the plan row must carry the commitment: {plan:?}"
        );
        assert_eq!(
            TrialLog::from_text(&text).expect("untouched log").config,
            config
        );

        // Swap in the commitment of a different seed. With no trial rows, no
        // chain entry can catch this, so only the recomputation can.
        let tampered = text.replacen(
            &commitment,
            &commitment_hex(config.seed + 1, config.trials),
            1,
        );
        assert_ne!(tampered, text);
        assert!(matches!(
            TrialLog::from_text(&tampered),
            Err(AbxError::LogParse(_))
        ));
    }

    /// The p-value field itself is covered by the chain.
    #[test]
    fn editing_a_running_p_value_is_detected() {
        let mut run = session(AbxConfig {
            trials: 2,
            seed: 9,
            early_stop: None,
        });
        answer_truth(&mut run);
        answer_truth(&mut run);
        let log = run.log();
        let text = log.to_text();
        // The perfect 2/2 score ends at p = 1/4.
        let tampered = text.replacen("\t0.25\t", "\t0.5\t", 1);
        assert_ne!(tampered, text);
        assert!(matches!(
            TrialLog::from_text(&tampered),
            Err(AbxError::LogChainMismatch { .. })
        ));
    }

    #[test]
    fn a_log_written_to_disk_reads_back_verified() {
        let mut run = session(AbxConfig {
            trials: 5,
            seed: 17,
            early_stop: None,
        });
        for _ in 0..5 {
            answer_truth(&mut run);
        }
        let log = run.log();
        let dir =
            std::env::temp_dir().join(format!("abras-abx-log-{}-{}", std::process::id(), line!()));
        let path = dir.join("run.tsv");
        log.write(&path).expect("log writes");
        let back = TrialLog::read(&path).expect("log reads and verifies");
        assert_eq!(back, log);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A missing plan line or column header is a parse error, never a silent
    /// empty run.
    #[test]
    fn malformed_logs_are_rejected() {
        assert!(matches!(
            TrialLog::from_text(""),
            Err(AbxError::LogParse(_))
        ));
        assert!(matches!(
            TrialLog::from_text("# something-else\n"),
            Err(AbxError::LogParse(_))
        ));
        assert!(matches!(
            TrialLog::from_text(
                "# abras-abx-log v1\n# planned=4 seed=1 early=0 min=0 every=1 alpha=0.05\n"
            ),
            Err(AbxError::LogParse(_))
        ));
    }

    /// The summary threshold uses the corrected p-value.
    #[test]
    fn summary_significance_uses_the_adjusted_p_value() {
        let mut run = session(AbxConfig {
            trials: 12,
            seed: 23,
            early_stop: Some(EarlyStop {
                min_trials: 6,
                checkpoint_every: 6,
                alpha: 0.05,
            }),
        });
        for _ in 0..6 {
            answer_truth(&mut run);
        }
        let summary = run.summary();
        assert_eq!(summary.correct, 6);
        assert_eq!(summary.p_value, 1.0 / 64.0);
        assert_eq!(summary.adjusted_p_value, 1.0 / 64.0);
        assert!(summary.significant(0.05));
        assert!(!summary.significant(0.01));
    }
}
