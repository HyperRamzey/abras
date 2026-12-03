# Patent-Clean Mastering & Spatial Enhancement Suite for `abras`

This document describes the patent-clean replacement suite implemented inside `abras` (`abras-core`, `abras-cli`, and `abras-gui`) for a five-plugin mastering & spatialization chain, verified under the repository's deterministic IEEE-754 `f64`, zero-external-crate, zero-FMA contract and `/AGENTS.md` engineering discipline.

---

## 1. Patent Landscape & Clean-Room Design Boundaries

| Commercial Reference | Public Patent Status | Clean-Room Boundary Enforced in `abras` |
| --- | --- | --- |
| **Commercial bass-enhancement plugin** | Original bass-enhancement patent (`US5930373A`, Shashoua et al.) is **expired** (2017-04-04). The DTS family (`US9712916B2`, `US9236842B2`, `CN104012001B`, `JP6177798B2`) is **active**, but its independent claims require harmonics generated from available headroom by clipping peaks with a gain greater than the headroom; VBE uses a Chebyshev bank on an envelope-normalised carrier and has none of those elements, so that family is not read. The VBE family is **active** and splits by jurisdiction: the EP member `EP3613219B1` and CN member `CN110832881B` carry **result-only** claim 1 (a multichannel harmonic signal whose per-channel loudness and per-pair ILD substantially match the low band, summed with the high band) that `VbeStereo` reads (**BLOCKED for EP and CN distribution**), while the US member `US11102577B2` was narrowed during prosecution to a reference-signal / loudness-gain / ILD-gain-adjustment method that `VbeStereo` does not implement (**CLEAR in the US**). | Two separate implementations. `enhance.rs` (the STN/phase-vocoder path) uses independent per-channel Fierro–Välimäki Fuzzy STN decomposition + Mu–Gan–Tan phase-vocoder harmonic synthesis + Moliner–Rämö–Välimäki existing-harmonic awareness + Oo–Gan–Hawksford `FEXP1` transient NLD, and does not implement the commercial product's stereo cross-coupled virtual bass or speaker-excursion distortion models. `vbe.rs` is a separate RBass-class stereo VBE (`VbeStereo` holds one independent `Vbe` per channel, `vbe.rs:787-793`); it is a clean-room implementation of the expired `US5930373A` signal flow whose independent per-channel processing is the module that reads the active EP/CN result claims — see §1.1. |
| **Commercial dynamic/spectral EQ** | Actively patented (`WO2019119028A1`, `AU2018387454B2`, priority Dec 2017) on proprietary filterbank/spectral-division dynamics. | Implements the open ISO-standardized human auditory loudness model (**Moore, Glasberg, Varathanathan & Schlittenlacher 2016**, **ISO 532-2:2017 / ISO 532-3:2023**) with 75-band `roex` ERB excitation, binaural inhibition, and zero-padded causal minimum-phase cepstral FIR realization (`crate::fft::minimum_phase_spectrum` + `half_kaiser_tail_apply`). |
| **Commercial upmixer** | Proprietary neural dialogue isolation and licensed ISOSTEM heritage (alongside the upmix patent thickets of several large vendors). | Implements published pure-math Primary–Ambient Extraction (**He, Tan & Gan IEEE/ACM TASLP 2014/2015** PCA + ASE with the residual `a = x - p`), a documented abras quadrature-ambient variant (the analytic APES circle minimisation of **Lu, Liang & Shi 2023** is not implemented; see §3.4), and **Kraft & Zölzer DAFx-15/16** mutually-prime Schroeder all-pass decorrelators. |
| **Commercial crosstalk-cancellation (XTC) reference** | The Princeton / Choueiri family `US9167344B2` / `EP2612437B1` (plus active JP/CN/KR members) is **active**; `PCT/US2011/050181` and its `WO2012036912A1` publication are ceased; `US3236949A` (Atal & Schroeder) is **expired** (1983-02-22). | `xtc.rs` builds the basic 2×2 transaural inversion on the expired `US3236949A` and on classical Tikhonov/SVD published work, and implements no BACCH SU-XTC/FDRP formula. **WATCHLIST, no literal claim-1 read:** claim 1 requires the frequency-dependent regularization parameter to be calculated from information from the *inverted* transfer matrix and the cancellation filters to be flat at the *loudspeaker input*; `xtc.rs` calculates its Tikhonov `beta` from the singular values of `C` before inversion (`xtc.rs:1126-1137`) and flattens the combined response at the *ears* (`equalize_ipsilateral`, `xtc.rs:1221-1240`). Residual claim-construction / doctrine-of-equivalents risk; counsel should confirm before US/EP distribution. |
| **Commercial intensity processor** | Actively patented (`US11079418B2`, `EP3271736B1`, `JP6655269B2`; `WO2016146265A1` is ceased) on spatio-temporal extended frequency transforms. | Two paths. The shared **Fierro & Välimäki (JAES 2023 / arXiv 2022)** dual-resolution Enhanced Fuzzy STN front-end (`crate::stn` + `enhance.rs`) applies bounded upward soft-knee perceptual contrast strictly to `Sines + Transients` while leaving the `Noise` residual untouched. The INTENSITY-style path is `retinex.rs`: a sample-by-sample 24-band ERB RBJ biquad bank with one-pole envelope followers (`retinex.rs:427-475`) and 1-D per-band envelope smoothing across adjacent bands (`retinex.rs:679-700`). It is **CLEAR on claim 1**: `US11079418B2` requires transform frames, a frequency transform, sinusoidal time-frequency matrices and frequency-axis smoothing of those matrices; Retinex has no transform frame, no FFT, no sinusoidal basis and no time-frequency matrix ("no FFT, no block buffering", `retinex.rs:5-8`). Naming INTENSITY 2 as a behavioural reference is not infringement; the claim-level read is what matters. |
| **Commercial true-peak limiters** | The reference category is standard ITU-R BS.1770 true-peak brickwall limiting; the reviewed products have no major public software patents (proprietary closed-source tuning). | Retains `abras`'s bit-exact default `Transparent` limiter and adds opt-in `Punchy` mode combining **Parker, Zavalishin & Le Bivic (DAFx-2016)** Residual ADAA2 `C^2` soft-knee clipping, **Luff (2022)** 2-stage cascaded boxcar `C^1` lookahead smoothing, and **Giannoulis, Massberg & Reiss (JAES 2012)** log-domain smooth branching release. |
| **Bundled headphone target curves (AutoEq)** | Data, not a claimed method: the five vendored CSVs are `(frequency, level)` tables from published Harman and diffuse-field research. No ledger family claims a stored target table, and the nearest family, Soundtheory `US11158341B2`, is **CLEAR** on claim 1: it requires target-magnitude basis functions `W(f)`, constrained basis functions `V(f)` and a matching criterion, none of which a knot table implements (§1.2). | `hptf_target.rs` embeds the five AutoEq CSVs byte-for-byte (upstream licence and attribution in `assets/autoeq/PROVENANCE.md`, commit `7ae0f56d…`, per-file SHA-256 sidecars) and evaluates them as PCHIP knots in `log10(f)` (`evaluate_target`, `hptf_target.rs:710-729`) for the Regime-2 HpTF bake; it performs no basis-function fit, no matching criterion and no filter adaptation. KB5000_7 is not redistributed. |

Patent status in this table is an external legal claim; it is not verified by anything in this repository. Every patent identifier cited in the tree is tracked in the ledger below, and `scripts/check-patents.sh` fails the release when a cited identifier has no ledger row.

### 1.1 Status ledger (machine-checked, sweep date 2026-12-04)

Status values are exactly `BLOCKED`, `CLEAR` or `WATCHLIST`. **BLOCKED** means an active independent claim is likely read by shipped code and that code must not be distributed in the named jurisdiction without a licence or a code change. **CLEAR** means no literal claim-1 read, or the record has no enforceable term (expired or ceased). **WATCHLIST** means no literal claim-1 read but residual claim-construction / doctrine-of-equivalents risk for counsel to confirm. Claim 1 only.

<!-- patent-ledger:begin -->
| Identifier | Status | Basis |
| --- | --- | --- |
| `US3236949A` | CLEAR | Atal & Schroeder; expired 1983-02-22 (17-year term). Basic 2×2 transaural inversion cited by `xtc.rs`. |
| `US5930373A` | CLEAR | Shashoua & Glotter; expired 2017-04-04. `vbe.rs` is a clean-room implementation of this signal flow. |
| `US9712916B2` | CLEAR | DTS; active to 2032-12-19. Claim 1 requires harmonics from available headroom by clipping peaks with a gain greater than the headroom; VBE uses a Chebyshev bank. |
| `US9236842B2` | CLEAR | DTS parent; active. Adds early-reflection / speaker-size EQ / level-adjuster elements to the headroom-based harmonics; none implemented. |
| `CN104012001B` | CLEAR | DTS CN member; active. Same headroom-based claim family; not read. |
| `JP6177798B2` | CLEAR | DTS JP member; active. Same headroom-based claim family; not read. |
| `EP2798737B1` | CLEAR | DTS EP member; not in force. |
| `US11102577B2` | CLEAR | US VBE-family member; active to 2038-07-23. Narrowed to a reference-signal / loudness-gain / ILD-gain-adjustment method; `VbeStereo` derives neither a reference signal nor an ILD gain. |
| `EP3613219B1` | BLOCKED | EP VBE-family member; active to 2038-07-23. Result-only claim 1 (per-channel loudness and per-pair ILD match) is read by `VbeStereo` (`vbe.rs:787-793`). Do not distribute VBE in EP. |
| `CN110832881B` | BLOCKED | CN VBE-family member; active to 2038-07-23. Same result-only claim 1, read by `VbeStereo`. Do not distribute VBE in CN. |
| `JP6968376B2` | CLEAR | JP VBE-family member; expired for fees, no enforceable term. |
| `WO2019021276A1` | CLEAR | VBE-family PCT publication; ceased, no enforceable term. |
| `US11079418B2` | CLEAR | Zynaptiq; active to 2038-11-06. Claim 1 requires transform frames, a frequency transform, sinusoidal time-frequency matrices and frequency-axis smoothing of those matrices; `retinex.rs` is a time-domain IIR bank. |
| `EP3271736B1` | CLEAR | Zynaptiq EP member; same claim family, same no-transform analysis. |
| `JP6655269B2` | CLEAR | Zynaptiq JP member; same claim family, same no-transform analysis. |
| `WO2016146265A1` | CLEAR | Zynaptiq PCT publication; ceased, no enforceable term. |
| `US11158341B2` | CLEAR | Soundtheory; active to 2038-12-12. Claim 1 requires target-magnitude basis functions `W(f)`, constrained basis functions `V(f)` and a matching criterion; `unmask.rs` computes a Moore-2016 gain curve and its own minimum-phase cepstral FIR. |
| `AU2018387454B2` | CLEAR | Soundtheory AU member; same claim family, same no-basis-function analysis. |
| `WO2019119028A1` | CLEAR | Soundtheory PCT publication; ceased, no enforceable term. |
| `US9167344B2` | WATCHLIST | Princeton; active. No literal claim-1 read: `beta` comes from the singular values of `C` before inversion, and `equalize_ipsilateral` flattens at the ears, not at the loudspeaker input. Residual claim-construction / DOE risk. |
| `EP2612437B1` | WATCHLIST | Princeton EP member; active to 2031-09-01. Same no-literal-read analysis; counsel to confirm. |
| `JP5993373B2` | WATCHLIST | Princeton JP member; active. National claim text not individually fetched; same family element. |
| `CN103222187B` | WATCHLIST | Princeton CN member; active. National claim text not individually fetched; same family element. |
| `KR101768260B1` | WATCHLIST | Princeton KR member; active. National claim text not individually fetched; same family element. |
| `PCT/US2011/050181` | CLEAR | Princeton PCT application; ceased, no enforceable term. Published as `WO2012036912A1`. |
| `WO2012036912A1` | CLEAR | Publication of `PCT/US2011/050181`; ceased, no enforceable term. |
<!-- patent-ledger:end -->

### 1.2 Bundled target curves (AutoEq data assets)

`crates/abras-core/assets/autoeq/` carries five target curves under the upstream licence recorded in `assets/autoeq/PROVENANCE.md`, copied byte-for-byte from `jaakkopasanen/AutoEq` at commit `7ae0f56d53074872b028649617a22bbb4232feb7` (2025-07-20T11:56:36Z). Every `*.csv` has a `.csv.json` sidecar recording the upstream path, raw URL, commit, SHA-256 and byte count; `vendored_bytes_match_their_recorded_sha256` (`hptf_target.rs:1777-1806`) recomputes every hash, so an edited curve fails the test. `TARGET_PRESETS` embeds the bytes with `include_bytes!` (`hptf_target.rs:846-889`, presets `:903-1102`), and `evaluate_target` PCHIP-interpolates the baseline in `log10(f)` before adding the recipe's shelf/tilt deviation (`hptf_target.rs:710-729`). These are the only redistributed curves: the KB5000_7 curve is operator-supplied measurement data and is never a tracked asset (`assets/autoeq/PROVENANCE.md`).

| Asset | Published research it derives from | Role in `hptf_target` |
| --- | --- | --- |
| `harman-over-ear-2018.csv` | Harman over-ear target: the 2013 loudspeaker-equalisation + listener-adjustment method (Olive, Welti & McMullin, AES 135th Convention, Paper 8994), revised in 2018 over 249 listeners with Sennheiser HD518 headphones (Olive, Welti & Khonsaripour, AES 144th Convention, Paper 9919) | baseline of `harman-2018` and `autoeq:harman-over-ear-2018` |
| `harman-over-ear-2018-without-bass.csv` | the same 2018 curve with the bass shelf removed (AutoEq `_wo_bass` variant), the open-back reference | baseline of `autoeq:harman-over-ear-2018-without-bass` |
| `harman-in-ear-2019.csv` | Harman in-ear 2019 (AutoEq `2019v2`): the 2017 in-ear target (Olive, Welti & Khonsaripour, AES 142nd Convention, Paper 9778) with the high frequencies smoothed in the Harman / Listen Inc. collaboration (Listen Inc., 2019) | baseline of `autoeq:harman-in-ear-2019` |
| `diffuse-field-5128.csv` | the B&K Type 5128 HATS diffuse-field response supplied by B&K (AutoEq commit `ab7293672e`, "5128 DF from the source"); a B&K-supplied 5128 DF response is the DF reference in Olive, AES 157th Convention (2024) | baseline of `autoeq:diffuse-field-5128` |
| `diffuse-field-gras-kemar.csv` | the diffuse-field HRTF of a GRAS KEMAR (AutoEq commit `a0d3b5be2d`, 2023-05-02, one of "three new diffuse field targets"); the G.R.A.S. KEMAR Type 45BM diffuse-field HRTF is characterised in Snæiderø, Jacobsen & Buchholz (DTU, 2011) | baseline of `autoeq:diffuse-field-gras-kemar` |

**Claim-1 read.** A target curve is a table of frequency/level knots — measurement or preference data, not a method. Of the families in §1.1, only Soundtheory `US11158341B2` has a claim 1 about a target magnitude response: it requires the target to be a weighted sum of basis functions `W(f)`, a constrained target `H_c(f) = g^T V(f)`, a matching criterion, and filtering of the input. The assets and `hptf_target.rs` implement none of those steps: the CSV is stored and PCHIP-interpolated, and no basis-function fit, matching criterion or adaptive filter is computed from it. The VBE/DTS, Zynaptiq, Princeton XTC and expired Atal/Shashoua families claim signal-processing methods with no target-table element. All five assets are therefore **CLEAR on claim 1**.

This is a claim-1 assessment against the families already in this document, not a clearance search of any vendor's target-curve portfolio and not legal advice; see §1.3. Copyright and attribution for the vendored bytes are recorded in `assets/autoeq/LICENSE` and `PROVENANCE.md`.

### 1.3 Limitations

This document is a **claim-1** sweep of the patent identifiers cited in this tree plus the family members that change the answer, dated **2026-12-04**. It is **not** a freedom-to-operate opinion, not a validity opinion, and **not legal advice**. It does not analyse dependent claims, prosecution history, doctrine of equivalents, invalidity, inequitable conduct, ownership, or licensing. It does not cover the head-tracking/HRTF portfolio, the generic upmix patent thicket, or room-acoustics patents; the AutoEq target-curve assets in §1.2 are assessed only against the families in §1.1, not against any vendor's target-curve portfolio. Patent status is an external legal claim: Google Patents' legal-status field is itself an assumption, not a legal conclusion; national registers, annual-fee dockets, `EP3613219B1` validation states and `CN110832881B` annual-fee status were not verified. National claim texts beyond the fetched independent claims were not individually reviewed. Counsel should verify before any public or commercial release.

AGPLv3 §11 grants only claims owned or controlled by the contributor, so it grants nothing under the third-party families above; the ABRAS commercial licence likewise grants no third-party patent rights, and open-source distribution is not a statutory defence. The only reliable paths are a licence, a jurisdiction-specific statutory exemption, or removing/gating the practising code. The current blockers are the EP and CN VBE result claims (`EP3613219B1`, `CN110832881B`); the XTC family is a watchlist item, not a current blocker.

All new stages are **strictly opt-in (`enable: false` by default)**, and `LimiterStyle::Transparent` remains the default so existing stock renders stay 100% bit-exact (`enhance.rs:124,197`, `unmask.rs:156`, `upmix.rs:234`, `limiter.rs:494`).

### 1.4 Gate evidence (2026-12-04)

Measured on HEAD `b37ebe29` with the worktree's staged BEM fixture swap
(`D icosphere_r0875_s3.ply` / `A icosphere_r0875_s4.ply`); raw logs under
`target/agent-logs/post-migration/`. Commands and exit codes:

```sh
scripts/check-licenses.sh   # exit 0
scripts/check-patents.sh    # exit 0
```

Licence gate (source mode):

```
WORKSPACE root members=16
WORKSPACE abras-verified-core members=1
SPDX_POLICY=manifest-only (0/247 per-file headers; cargo metadata is authoritative)
SCANNED=577 MIT_HITS=66 MIT_ALLOWED=66 MIT_FAIL=0
FAIL=0
RESULT: PASS
```

The 17 workspace members all resolve to `AGPL-3.0-only`; all 66 hits in the stale-licence
scan are allowlisted third-party attributions (AutoEq, Colorless-FDN, YuNet/HFHPE Android
files, working records), with `MIT_FAIL=0`.

Patent gate:

```
PATENTS GATE root=... doc=docs/PATENT_CLEAN_MASTERING_SUITE.md files=584 scanned=578
LEDGER rows=26 blocked=2 clear=19 watchlist=5 malformed=0
CITED=70 UNIQUE=20 MISSING=0
FAIL=0
RESULT: PASS
```

The 26 ledger rows are the 2 `BLOCKED` VBE members, 19 `CLEAR` rows, and the 5
`WATCHLIST` Princeton XTC family members in §1.1. A rerun at 18:52Z, after further
worktree edits, reproduced both results: the patent log was byte-identical and the
licence log differed only in one `README.md` allowlist line number.

After the migration commit `6ffb193` landed the four kernels and their dispatch (net +10
tracked files, 584 -> 594), the same two gates were re-run with this section in place:

```
licences: SCANNED=587 MIT_HITS=66 MIT_ALLOWED=66 MIT_FAIL=0  FAIL=0  RESULT: PASS
patents:  files=594 scanned=588  LEDGER rows=26 (2 blocked / 19 clear / 5 watchlist, 0 malformed)
          CITED=70 UNIQUE=20 MISSING=0  FAIL=0  RESULT: PASS
```

File counts are point-in-time and move with concurrent staging; the 26-row ledger
breakdown, the 70/20/0 citation counts, and the zero-FAIL result are the invariants.

Kernel re-check for this sweep: `fft_dit_f64.cu`, `hoa_bed_decode.cu`,
`hoa_bed_encode.cu` and `pan_mix.cu` name only generic operations -- radix-2 DIT FFT,
order-7 ACN/N3D HOA bed matrix MACs, and object/gain accumulation. None names a vendor
codec, product or patented method; the host keeps the `pan_object` gain law, the FFT
twiddles and all HOA weights, and the kernels replay ordered IEEE accumulation only. No
new patent identifier is cited, so no ledger row or watchlist note is added.

---

## 2. Pipeline Architecture & Shared-STN Synergy

```text
Input PCM (2.0 or 5.1/7.1)
  │
  ├─► [Optional] 2.0 → 7.1 PAE Upmixer (`upmix.rs`, stereo inputs only)
  │       He PCA+ASE + abras quadrature ambient + Kraft–Zölzer 4-ch all-pass + LR4 LFE
  │
  ├─► ABRAS Reference / ABRAS+ Binaural Downmix (`dsp.rs` / `plus.rs`) ──► Stereo f64
  │
  ├─► [Optional] Shared-STN Enhancer (`stn.rs` + `enhance.rs`)
  │       Single dual-resolution Fuzzy STN pass per channel → (Sines, Transients, Noise)
  │         • Virtual Bass: N=8192*s phase-vocoder harmonic synth on Sines + FEXP1 NLD on Transients
  │         • Micro-Detail: soft-knee upward contrast + 2.5 kHz presence shelf on Sines + Transients
  │         • Noise residual passes untouched → bit-exact null (< 1e-12) at zero drive
  │
  ├─► [Optional] Moore 2016 / ISO 532-2 Perceptual Unmasking EQ (`unmask.rs`)
  │       75-band ERB roex + binaural inhibition → minimum-phase cepstral FIR (zero-padded OLA)
  │
  └─► DC Block (opt) → Gain Trim → Brickwall True-Peak Limiter (`limiter.rs`: Transparent | Punchy + ADAA2)
```

---

## 3. DSP Implementations & Exact Mathematical Specifications

### 3.1 Shared Dual-Resolution Enhanced Fuzzy STN (`crates/abras-core/src/stn.rs`)
Based on **Driedger, Müller & Disch (ISMIR 2014)** and **Fierro & Välimäki (JAES 2023 / arXiv 2022)**:

- **Two cascaded 75%-overlap `sqrt(0.5 * periodic_hann)` COLA STFT stages** (`sr_scale = next_pow2(ceil(fs / 48000))`):
  - **Stage 1 (Tonal)**: `N_1 = 8192 * sr_scale`, `H_1 = N_1 / 4`, horizontal median `~200 ms`, vertical median `~500 Hz`. Extracts `x_s` and exact sample-aligned residual `x_res = x_delayed - x_s`.
  - **Stage 2 (Transient)**: `N_2 = 512 * sr_scale`, `H_2 = N_2 / 4`, horizontal median `~25 ms`, vertical median `~1000 Hz`. Extracts `x_t` from `x_res` and defines `x_n = x_res_delayed - x_t`.
- **Squared-sine fuzzy membership**, per-stage thresholds via `with_stage_thresholds` (Stage 1 `beta = (0.7, 0.8)`, Stage 2 `beta = (0.75, 0.85)`, enforcing `beta_L >= 0.5`):
  - `S_s = sin^2((pi/2) * clamp((r_s - beta_L) / (beta_U - beta_L), 0, 1))`, `S_t = sin^2(...)`, `S_n = 1 - S_s - S_t >= 0`.
  - Guarantees `S_s + S_t + S_n == 1.0` at every bin and exact time-domain null `|x_s + x_t + x_n - x_aligned| < 1e-12` across arbitrary chunk boundaries.
- **Exact causal latency**: Each stage has `total_latency = N + h_half * H - 1` (accounting for both `N - H + h_half * H` STFT/median delay and `H - 1` hop buffering).

### 3.2 Zero-IMD Psychoacoustic Virtual Bass + STN Micro-Detail (`crates/abras-core/src/enhance.rs`)
- **Tonal Virtual Bass** (Moliner, Rämö & Välimäki DAFx-2020 + Mu, Gan & Tan ICASSP 2012/2013):
  - Operates strictly on `x_s` at `N = 8192 * sr_scale` (`5.86 Hz` bin spacing at 48 kHz — resolving bass semitones down to 30 Hz).
  - Unwraps instantaneous frequency `omega_0(k)` via hop-to-hop phase differences, projects harmonics `h in {2, 3, 4}` with normalized timbre-matched weights `w_h = exp(-harmonic_decay * (h - 2))`.
  - **Existing-harmonic awareness**: when harmonic bin `kh` is already a local spectral peak above `-22 dB` relative to target, boosts its existing main lobe in-phase; otherwise synthesizes the missing harmonic directly at exact fractional frequency `omega_h = h * omega_0` with continuous hop-to-hop phase propagation into `w[i]^2` COLA OLA.
  - Design targets on a two-tone bass chord (`55.0 Hz A1 + 73.42 Hz D2`, Oo–Gan–Hawksford JAES 2011): `~-7.4 dB` harmonic generation with `~-69 dB` IMD-to-harmonics (**> 70 dB cleaner** than naive `FEXP1` waveshaping). The current test gates a weaker set — harmonic above `-18 dB`, more than `20 dB` cleaner than naive `FEXP1`, STN IMD below `-25 dB` (`enhance.rs:1115-1170`); the tighter targets are not yet gated/measured.
- **Transient Virtual Bass**: Sub-bass LR4 low-pass (`cutoff_hz`) → Oo–Gan–Hawksford `FEXP1` asymmetric NLD (`0.75 * odd + 0.25 * HWR`) → LR4 band-pass (`cutoff_hz .. 4 * cutoff_hz`), applied strictly to `x_t` so kick drums gain punch without polluting bass sustain or noise floor.
- **STN Micro-Detail & Presence Enhancer**: Dual-envelope (`15/120 ms` tonal, `2/45 ms` transient) soft-knee upward contrast multiplier (`upward_detail_gain`) gated below `-60 dBFS` and smoothly tapering to unity at `0 dBFS`, shaped by a 1st-order `2.5 kHz` presence shelf (`presence_tilt_db`) on the lifted delta only. `x_n` is never boosted.

### 3.3 Auditory-Model Perceptual Unmasking Dynamic EQ (`crates/abras-core/src/unmask.rs`)
Based on **Moore, Glasberg, Varathanathan & Schlittenlacher (Trends in Hearing 2016; JASA 2018; ISO 532-2:2017 / ISO 532-3:2023)**:

- **Outer + middle ear transfer** interpolated in log-frequency from ISO 532-2 Tables A.1 & A.2.
- **75-band ERB-rate cochlear filterbank** (`1.75 ..= 38.75 Cam`, `0.5 Cam` spacing) using level-dependent asymmetric `roex(p_l, p_u)` skirts (`p_l = p_51 - 0.35 * (p_51 / p_51_1k) * (L_in - 51)`).
- **Specific loudness & Moore 2016 binaural inhibition**:
  - `C = 0.0631`, Gaussian ERB smoothing `W(g) = exp(-(0.08 g)^2)` with equivalent $\sigma = 1/(0.08\sqrt{2}) = 8.8388$ Cam and support $\pm 18$ Cam (`MOORE_2016_INHIB_SIGMA_CAM`, `unmask.rs:102`), `p = 1.5978`:
    `INHIB_ipsi = 2 / (1 + sech(N'_contra_sm / N'_ipsi_sm)^1.5978)`, `N'_ipsi_inh = N'_ipsi / INHIB_ipsi`.
  - Yields exact `1.500x` diotic-to-monaural summation (gated, `unmask.rs:1485-1540`); the `1.008 sone` value on a 1 kHz 40 dB SPL diotic reference is a design target — the current gate asserts `1.0 ± 0.05` sone (`unmask.rs:1485-1540`).
- **Dual temporal integration** (short-term `22 ms` attack / `30 ms` release, long-term `99 ms` / `751 ms`; the 2016 model's `50 ms` / `2000 ms` releases are restored only under `ABRAS_SABOTAGE_UNMASK_LEGACY_TAU`) compared against an equal-information pink-noise ERB reference (tilted by `brighten` `±3 dB`), with audibility gating (`E_self / (E_self + 25 * E_THRQ)`), spread-masking excess recovery, and loudness-neutral zero-mean clamping to `±max_gain_db`.
- **Causal minimum-phase FIR realization**: Zero-padded linear-convolution OLA (`W = 1024 * s`, `H = 256 * s`, `N_fft = 2048 * s`) using analysis-only `0.25 * (1 - cos(2*pi*i/W))` (design target `COLA error = 2.22e-16`; the code only states the window sums to `1.000000`, `unmask.rs:961`, and no test pins the error), `crate::fft::minimum_phase_spectrum`, and `half_kaiser_tail_apply` (`<= W` causal taps). Latency = `W - H = 768 * s` (`16 ms` at 48 kHz).

### 3.4 Phase-Coherent 2.0 → 7.1 PAE Upmixer (`crates/abras-core/src/upmix.rs`)
Based on **He, Tan & Gan (IEEE/ACM TASLP 2014/2015)**, the analytic APES solution (**Lu, Liang & Shi 2023**, not implemented — deviation documented below), and **Kraft & Zölzer (DAFx-15/16)**:

- **2×2 Hermitian covariance eigendecomposition** (`150 ms` exponential smoothing + 5-bin triangular spectral smoothing) with Wishart-debiased squared ASE primary fraction `p_frac = ((lam1 - lam2) / lam1)^2`.
- **abras quadrature ambient variant** (documented deviation; not a form published by He or in the analytic APES solution): rotates the correlated residual along `v_1` into opposite quadrature (`+j` on L, `-j` on R) and renormalizes ambient power to exact `E_in - E_p` (strict Parseval energy conservation, measured relative drift < 1e-12). He's ASE residual `a = x - p` is implemented separately (`pae_decompose_bin_exact`) and is what the exact-ITU modes use; the analytic APES circle minimisation (`AS.m`, Lu, Liang & Shi 2023) is not implemented — it needs the panning coefficient `k`. The variant is kept because `Legacy` is bit-exact with previous releases and `Immersive3d`'s decorrelation tree depends on the phase-independent ambient.
- **Equal-power front triad (`FL / FC / FR`)**: azimuth centerness `2 * a * b * max(cos(phi), 0)` locks mono vocals to `FC` with `< -35 dB` rear leakage while routing diffuse uncorrelated stereo (`> 60%`) to surrounds.
- **Kraft–Zölzer 4-channel Schroeder all-pass decorrelators** (`SL / SR / BL / BR`): 4 mutually-prime delay cascades (`[29,67,131,227]`, `[37,79,149,251]`, `[43,89,167,277]`, `[53,103,191,307]` scaled by `fs/48000`), exact unit magnitude design target `|H(e^{jω})| = 1.0 ± 4.44e-16` (the current gates assert branch flatness within `±0.25 dB`, `upmix.rs:4476-4512`, and decorrelator energy within `1.5%`, `upmix.rs:3295-3330` — the tighter target is not yet gated), pairwise mono-fed `|ICC| < 0.06` design target (the current gate asserts `< 0.10`, `upmix.rs:3295-3330`), plus optional causal LR4 LFE crossover.
- Output matches `MASK_7_1` native channel order `[FL, FR, FC, LFE, BL, BR, SL, SR]`, feeding directly into `ABRAS` / `ABRAS+`.

### 3.5 "Punchy" Limiter Upgrade (`crates/abras-core/src/limiter.rs`)
- **Residual ADAA2 `C^2` Soft-Knee Clipper** (Parker, Zavalishin & Le Bivic DAFx-2016):
  - Soft-knee polynomial/rational saturator `f(x)` that is **identically linear (`f(x) = x`) for `|x| <= t0`** (`0.000 dB` passband droop, `< 1e-12` error!) and `C^2`-smooth above `t0` approaching asymptotic ceiling `c_lim + 1.0 dB`.
  - Computes `y[n] = x[n - 1] + adaa2(r(x))` where `r(x) = f(x) - x` is the residual nonlinearity (`r(x) == 0` in the linear passband), avoiding catastrophic cancellation on small signals while suppressing high-frequency aliasing by a `> 15 dB` design target over naive clipping (the current gate asserts `> 12 dB`, `limiter.rs:3114`, and the implementation doc-comment claims `> 13 dB`, `limiter.rs:263`; `> 15 dB` is not yet gated) (adds exactly 1 sample of latency).
- **Luff 2-Stage Cascaded Boxcar Lookahead Smoother** (Geraint Luff 2022, depth-2 ratios):
  - Two moving-average stages whose orders split the ramp 0.5822419 / 0.4177581: `split = round(ramp*0.5822419)`, stage lengths `split + 1` and `ramp - split + 1` (impulse-response support `ramp + 1`), applied to the **squared** sliding lookahead minimum `min_{m in [j..=j+ramp]} sched[m]` (including pre-roll feeds from `j_signed = -ramp`) and square-rooted (`sqrt(box2(box1(g^2)))`), producing a `C^1` parabolic S-curve with zero true-peak overshoot on sample 0 through end-of-file.
- **Giannoulis, Massberg & Reiss (JAES 2012) Log-Domain Smooth Branching**: Slow-stage attack/release smoothing runs in the log-gain domain in `Punchy` mode for constant dB/s musical release.

### 3.6 Wannamaker (1992) & Levinson–Durbin Psychoacoustic Noise Shaping (`crates/abras-core/src/pcm.rs`)
- `--dither wannamaker` runs an in-app 9-tap error-feedback psychoacoustic quantizer (`PcmQuantizer` / `Grid24`) with TPDF dither at 16-bit and 24-bit output depths (Wannamaker F-weighted taps at 44.1/48 kHz; Levinson–Durbin ISO-226 minimum-phase taps at 88.2–384 kHz), lowering the 1–5 kHz noise floor by $> 15\text{–}20\text{ dB}$ vs. flat TPDF.

### 3.7 Non-Intrusive Klippel (2006) & King–Agerkvist (JAES 2018) Transducer Assessment (`crates/abras-core/src/transducer.rs`)
- `--assess none|headphone-dynamic|headphone-planar|studio-monitor` feeds the post-limiter output stream through a 4×-substepped electro-mechanical-thermal ODE ($Bl(x)$, $K_{ms}(x)$, $L_e(x)$ reluctance, 5-pole viscoelastic creep, and voice-coil $\Delta T$) and reports excursion (% $X_{\max}$), thermal rise, $Bl$ compression, and estimated nonlinear THD% without modifying a single output sample.

---

## 4. Verification & `/AGENTS.md` Sabotage Proofs

All invariants are verified by deterministic unit tests and `abras-verify --require-all` (0 failures, 0 skips, 0 FMA instructions across both `abras-verify` and `abras`). Reproducible `ABRAS_SABOTAGE_*` switches exist in five of the six modules below (`stn.rs` is the exception; see the note after the table):

| Module / Invariant | Verification Test |
| --- | --- |
| **STN Perfect Reconstruction** | `stn_perfect_reconstruction_null_across_arbitrary_chunks` (`< 1e-12`) |
| **Zero-IMD Virtual Bass** | `virtual_bass_beats_naive_nld_on_two_tone_imd_by_over_20_db` |
| **STN Micro-Detail Noise Immunity** | `micro_detail_lifts_quiet_tonal_content_without_boosting_noise_floor` |
| **Moore 2016 Binaural Inhibition** | `moore_2016_sone_calibration_and_binaural_inhibition_exact` |
| **PAE Center Lock & Decorrelation** | `center_mono_vocal_locks_to_fc_with_negligible_rear_leakage`, `kraft_zolzer_allpass_decorrelators_are_unit_magnitude_and_uncorrelated` |
| **ADAA2 Aliasing Suppression & Hard Ceiling** | `adaa2_clipper_zero_passband_error_and_aliasing_suppression`, `punchy_limiter_holds_hard_true_peak_ceiling_and_shaves_transients` |
| **Wannamaker Noise Shaping** | `abras-verify --group mastering` (`1-5 kHz floor drop >= 15/18/20 dB`) |

Sabotage magnitudes are not claimed here: the named tests above are the gates. Five of the six modules carry reproducible env-gated `ABRAS_SABOTAGE_*` legs, each documented against a test in its module:

- `enhance.rs:50,64,77,90` — `ABRAS_SABOTAGE_ENH_VBS_DRY_DELAY_OFF_BY_ONE`, `ABRAS_SABOTAGE_ENH_TONAL_SYNTH_SINGLE_WINDOW`, `ABRAS_SABOTAGE_ENH_EXISTING_BOOST_INVERTED`, `ABRAS_SABOTAGE_ENH_TRANSIENT_VBS_OFF`.
- `unmask.rs:985,990,991,992,1105` — `ABRAS_SABOTAGE_UNMASK_LEGACY_TAU`, `ABRAS_SABOTAGE_UNMASK_BIAS_UNIFORM`, `ABRAS_SABOTAGE_UNMASK_NO_BRIGHTEN`, `ABRAS_SABOTAGE_GULLFOSS`, `ABRAS_SABOTAGE_UNMASK_FLUSH_SHORT`.
- `upmix.rs:540,2710,2972,2993,3008,3024,3040` — `ABRAS_SABOTAGE_UPMIX_PAE_SPLIT`, `ABRAS_SABOTAGE_UPMIX_HOA_DECODE`, `ABRAS_SABOTAGE_LFE_WIDE_FEED`, `ABRAS_SABOTAGE_UPMIX_RAGGED_INPUT`, `ABRAS_SABOTAGE_UPMIX_BED_RAGGED`, `ABRAS_SABOTAGE_UPMIX_LEGACY_GUARD`, `ABRAS_SABOTAGE_UPMIX_SUMMARY_LAYOUT`.
- `limiter.rs:91,98,104,111,773,785` — `ABRAS_SABOTAGE_LIMITER_NO_GUARD`, `ABRAS_SABOTAGE_LIMITER_NO_RAMP`, `ABRAS_SABOTAGE_LIMITER_UNLINKED`, `ABRAS_SABOTAGE_LIMITER_RESTART_WINDOW`, `ABRAS_SABOTAGE_LIMITER_FIRST_FRAME`, `ABRAS_SABOTAGE_LIMITER_RAGGED_SILENT`.
- `pcm.rs:149,156,162,169,176,184` — `ABRAS_SABOTAGE_WANNAMAKER_LOW_RATE_FIXED`, `ABRAS_SABOTAGE_PCM_HP_OFF`, `ABRAS_SABOTAGE_PCM_NO_ROUND`, `ABRAS_SABOTAGE_PCM_PAD_TAIL`, `ABRAS_SABOTAGE_PCM_RESEED`, `ABRAS_SABOTAGE_PCM_WIRE_NAMES`.

`stn.rs` has no sabotage leg; its perfect-reconstruction test is the gate.

---

## 5. CLI Usage Examples

```bash
# Full patent-clean mastering + spatial chain on a stereo source into ABRAS+ Studio binaural:
abras input_stereo.flac \
  --plus-profile studio \
  --upmix --upmix-center 0.85 --upmix-surround 0.90 --upmix-rear 0.75 \
  --vbass --vbass-cutoff 100 --vbass-amount 0.45 --vbass-punch 0.60 \
  --detail --detail-intensity 0.35 --detail-tilt 2.0 \
  --unmask --unmask-recover 0.35 --unmask-tame 0.35 --unmask-max-db 4.5 \
  --limit-style punchy --limit-clip-db 2.0 --ceiling -1.0 \
  --depth s16 --dither wannamaker --assess studio-monitor

# Verify bit-exact default path (all new stages off, Transparent limiter):
abras input_7_1.flac --dry-run
```

`--mode plus` is a hidden legacy alias (`plus` is the default and only accepted renderer; `abras --help` does not list it), so the canonical command above omits it. `abras` takes one or more input files; `-o/--out-dir <DIR>` writes mirrored outputs under a directory instead of beside each input, and a second bare path is another input, not an output.

