//! Feedback-delay-network design and differentiable training.
//!
//! # Sources
//!
//! * G. Dal Santo, K. Prawda, S. J. Schlecht, and V. Välimäki,
//!   "Differentiable feedback delay network for colorless reverberation,"
//!   *Proc. 26th Int. Conf. Digital Audio Effects (DAFx23)*, Copenhagen, 2023,
//!   pp. 244–251.
//! * G. Dal Santo, K. Prawda, S. J. Schlecht, and V. Välimäki, "Optimizing
//!   tiny colorless feedback delay networks," *EURASIP J. Audio Speech Music
//!   Process.* **2025**, 13, DOI 10.1186/s13636-025-00401-w (arXiv:2402.11216,
//!   first posted 2024).
//! * O. Das, G. Dal Santo, S. J. Schlecht, V. Välimäki, and Z. Cvetković,
//!   "Differentiable grouped feedback delay networks for learning coupled
//!   volume acoustics," arXiv:2508.06686 (accepted, IEEE TASLP 2026).
//!
//! The authors' reference implementation (`github.com/gdalsanto/diff-fdn-colorless`)
//! was consulted for details the papers state ambiguously: the frequency grid,
//! the exact loss normalization, the parameter initialization, and the
//! average-energy normalization applied before training.
//!
//! # Offline vs realtime
//!
//! The grouped FDN in [`gfdn`] and the differentiable FDN in [`diff`] are
//! offline IR/transfer generators: each `ir`/`impulse_response` call synthesizes
//! a complete power-of-two response from the current parameters, and neither
//! type carries per-sample streaming state or a `tick`. A realtime,
//! parameter-varying late tail is driven by `ScatteringFdn::tick` (`room.rs`)
//! or by convolving a pre-rendered IR (NUPOLA); see
//! `docs/handoffs/rt-room-design-2026-11-29.md` §3.2 and gap 6.

pub mod diff;
pub mod gfdn;
mod linalg;
pub mod modal;
pub mod subband;
pub mod train;
