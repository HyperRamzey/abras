# `hutubs_antrhopometric_measures.csv` provenance

The official anthropometric measures of the HUTUBS HRTF database (96 listener
rows, 38 columns; the upstream filename typo "Antrhopometric" is preserved so
the vendored copy is traceable to the publisher's archive), vendored so that
`tests/anthropometry_contract.rs` does not depend on a local cache.

- Source of record: `Antrhopometric measures/AntrhopometricMeasures.csv`
  inside `Antrhopometric measures.zip`, TU Berlin DepositOnce,
  DOI [10.14279/depositonce-8487](https://doi.org/10.14279/depositonce-8487),
  <https://depositonce.tu-berlin.de/handle/11303/9429>. The capture machine
  fetched the same bytes from the SOFA database mirror,
  <https://sofacoustics.org/data/database/hutubs/>.
- Size: 22,936 bytes; 97 lines (header + 96 subjects).
- SHA-256: `2222b357a8739513bad5b12364b971b34de8efc1869fbcb17dcd3e782d977d2e`.
- Zip SHA-256 (publisher archive): `f784b4304a04c6c4e0faff2122cc00e8521de76e3793f730a5c9ef1623fbac87`.
  Verified 2026-11-30: the CSV streamed from the publisher zip hashes to the
  same digest as this file (`unzip -p ... | sha256sum`).
- Header: `SubjectID,x1,...,x9,x12,x14,x16,x17,L_d1..L_d10,L_theta1,L_theta2,R_d1..R_d10,R_theta1,R_theta2`.
- License: **CC BY 4.0**. The database's official documentation
  (`Documentation.pdf` in the DepositOnce record) states: "The data is
  provided under the free culture CC BY license that grants unlimited access
  for everyone. The license can be viewed under
  <https://creativecommons.org/licenses/by/4.0/>." The DepositOnce record page
  carries the CC BY 4.0 license mark. Attribution: Brinkmann, Dinakaran,
  Pelzer, Wohlgemuth, Seipel, Voss, Grosche & Weinzierl (2019), "The HUTUBS
  head-related transfer function (HRTF) database", TU Berlin; see also
  Brinkmann et al., "A Cross-validated database of measured and simulated
  HRTFs including 3D head meshes and anthropometric features", J. Audio Eng.
  Soc. 67(9), 2019, doi [10.17743/jaes.2019.0024](https://doi.org/10.17743/jaes.2019.0024).

`anthropometry_contract.rs` reads this file by default (repo-relative via
`CARGO_MANIFEST_DIR`). Setting `ABRAS_HUTUBS_CSV` overrides the path; the
contract panics if the fixture is missing — it must fail, never skip.
