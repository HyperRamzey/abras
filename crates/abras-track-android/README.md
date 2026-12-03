# abras-track-android

Android head-tracking capture app for the abras pipeline. The phone captures camera frames,
meters the face-ROI luma and drives a manual three-mode auto-exposure loop, then streams pose
records (and, with Mode B enabled, raw luma) to the PC over TCP. The phone is the TCP client;
expose a host-side listener to it with `adb reverse tcp:4242 tcp:4242` (pose) and
`adb reverse tcp:4243 tcp:4243` (Mode B). The pose receiver lives in `abras-core`
(`tracking.rs`) and parses the Mode A frames only; the Mode B raw-Y stream (port 4243, opt-in)
has no in-tree Rust consumer yet — see the Mode B section.

**Phase 3 is implemented behind an opt-in profile gate.** With `pose.enabled=true`, both
model assets present and the ONNX Runtime AAR on the classpath, the pose source is
`ModelPoseEstimator`: YuNet face detection on the Y plane, HFHPE ViT-T yaw/pitch/roll with
von Mises kappa, the 1-euro filter on SO(3) plus per-axis translation, and the six-DoF
OpenTrack record. The YuNet detector (MIT) is vendored in `app/src/main/assets/models/`;
the HFHPE head weights are not redistributable and are provisioned by
`scripts/fetch-android-models.sh`. Any missing piece (gate off, asset absent, runtime
absent, invalid session) logs the reason and falls back to `IdentityPoseEstimator` (zero
pose, confidence 1.0), so camera, AE and both transports keep running exactly as in
Phase 2.

## Wire protocol

All numbers are little-endian. Poses use the OpenTrack units: `x, y, z` in centimetres,
`yaw, pitch, roll` in degrees, six IEEE-754 binary64 values (48 bytes).

### Mode A - pose over TCP (versioned frames)

The app's pose stream is TCP, one frame per record:

| version byte | payload                                                         | total |
|--------------|-----------------------------------------------------------------|-------|
| `0x01`       | 48-byte OpenTrack pose                                          | 49    |
| `0x02`       | 48-byte pose + one f64 confidence                               | 57    |

The 48-byte body is byte-identical to the OpenTrack UDP datagram, so a receiver that already
decodes UDP can decode a `0x01` record by skipping the first byte. `report_confidence` in the
profile selects 0x02 vs 0x01 (default true).

### UDP (OpenTrack compatibility)

The `abras-core` receiver also accepts OpenTrack-native datagrams; those carry **no version
byte**, and the datagram size disambiguates: raw 48 bytes (confidence 1.0) or raw 56 bytes
(48-byte pose + f64 confidence). The Android app itself sends TCP only.

### Mode B - raw Y over TCP (opt-in)

Disabled by default (`mode_b.enabled=false`, port 4243). One-way, no ack. Each record is a
20-byte header followed by exactly `width * height` Y bytes:

```
magic        u32 LE   = 0x424D4241   (bytes 'A','B','M','B')
width        u16 LE
height       u16 LE
frame_id     u32 LE
timestamp_ns u64 LE
Y plane      width * height bytes, row-major, no padding, no UV
```

The sender uses a dedicated thread and a two-record queue: when the socket cannot keep up,
the oldest queued frame is dropped and counted, keeping latency bounded instead of growing a
backlog. The drop counter (`ModeBSender.kt:36`, `ModeBSenderTest.kt:36-49`) also includes
records lost to a failed socket write, not just queue overflow. Both TCP paths share
`TcpTransport`: lazy connect, `TCP_NODELAY`, and a bounded
exponential reconnect (first retry 250 ms, doubling, capped at 2 s; the schedule resets on a
successful connect and on Stop/Start). The backoff never sleeps: a due retry performs a
blocking `Socket.connect` with a 1 s timeout on the writer thread, so a reconnect can hold
the next record for up to about a second. The 2 s cap bounds the wait between attempt
starts, not total recovery time.

There is no Mode B consumer in `crates/`: `abras-core/src/tracking.rs` parses only the
OpenTrack pose frames, and all Mode B code and tests live in this crate —
`ModeB.kt`/`ModeBTest.kt` for the wire format and `ModeBSender.kt`/`ModeBSenderTest.kt`
for the sender. A host-side reader of the 4243 stream must implement the 20-byte header
and the `width * height` Y plane itself.

## Device profile (config-driven)

Every device-, camera- and sensor-specific choice is data in a JSON profile; the code ships
only generic defaults (logical camera `"0"` with fallback `"1"`, 640x480, 30 fps, focus fixed
at 0.5 m). Profile resolution order at startup:

1. intent extra `com.abras.track.PROFILE_PATH` (absolute path, explicit opt-in),
2. `filesDir/profile.json` (saved; seeded from the shipped asset on first run),
3. `assets/default-profile.json` (generic default).

Saves are write-then-rename, so a crash mid-save cannot truncate the active profile. Profiles
cover `camera`, `stream` (640x480 or 960x720), `ae`, `focus`, `roi`, `server`, `mode_b` and
`pose`.
A physical camera id or alternate package is device-specific and only honored when a profile
names it; `assets/example-fold5-profile.json` is an example of that (physical id `56`,
alternate package `com.samsung.android.ruler`) and is never selected unless loaded explicitly.

## Auto-exposure (three modes)

`CONTROL_AE_MODE_OFF` closed loop over the face-ROI luma mean. ISO and exposure time move
together on a normalized logarithmic level inside the active mode row, damped by a
first-order lag (`damping_tau_s`, default 0.5 s) so a scene change cannot produce a one-frame
exposure jump.

| mode   | ISO        | exposure (ns)      | frame duration | target Y |
|--------|------------|--------------------|----------------|----------|
| BRIGHT | 100-800    | 1,000,000-8,000,000   | 33.33 ms | 120 |
| DUSK   | 200-3200   | 4,000,000-30,000,000  | 33.33 ms | 110 |
| DARK   | 800-12800  | 10,000,000-90,000,000 | 100 ms   | 100 |

Mode changes use hysteresis (`bright_threshold_y=150`, `dark_threshold_y=60`,
`hysteresis_y=8`) and carry the normalized level across rows so `ISO * exposure` stays
continuous. Exposure is capped at `frame_duration - 2 ms` readout margin.

## Focus and lighting

- **AF fixed at start**: `CONTROL_AF_MODE_OFF` with an explicit `LENS_FOCUS_DISTANCE`
  (diopters; default `2.0` = 0.5 m, `0` = infinity), applied on every repeating request
  when `focus.lock_af_at_start` is true (default). There is no mid-stream focus hunt.
- **No screen fill-light**: the app never changes screen brightness, never draws a white
  fill frame, and never fires the torch. The display is only kept awake
  (`FLAG_KEEP_SCREEN_ON`). Capture relies on ambient light; exposure is handled entirely by
  the manual AE loop above.

## Pose pipeline (Phase 3, opt-in)

`pose.enabled=false` (the generic default) keeps the Phase 2 identity source. When enabled,
`PoseEstimatorFactory` opens the two assets and requires ONNX Runtime; any failure is logged
and the identity source is used, so a missing model can never take down the camera, AE or
transport path.

Frame flow:

1. `CameraController` copies the packed Y plane when `PoseEstimator.needsLuma` is true.
2. `YuNetDetector` letterboxes the Y plane into `[1,3,H,W]` (0..255, replicated gray),
   decodes `cls/obj/bbox/kps` at strides 8/16/32 with the exact OpenCV `FaceDetectorYN`
   formulas, and applies greedy NMS.
3. `ModelPoseEstimator` keeps the highest-scoring face inside the ROI expanded by
   `pose.roi_expand` whose box is at least `pose.min_face_px` wide.
4. `HfhpePoseHead` crops face box + `head_margin`, applies the model card's 5% square
   expansion, resizes to `pose_input_px`, feeds RGB center05, and decodes
   `cos_sin [1,6]` / `kappa [1,3]` to yaw/pitch/roll. Confidence is the mean von Mises
   `kappa / (kappa + 10)`.
5. Translation is relative to the first accepted detection, computed from the face-box width
   and the configured focal. `PoseSmoother` runs the 1-euro filter on SO(3) plus one scalar
   filter per translation axis; a gap longer than 0.5 s resets the neutral pose and filter.
6. The result uses the same 0x01/0x02 record, with confidence `face score * head confidence`.

The axis signs (`pose.yaw_sign`, `pose.pitch_sign`, `pose.roll_sign`) map the model's
camera-view angles to the OpenTrack wire convention (positive yaw = turn right, positive x =
right, positive y = up, positive z = toward the camera).

### Model assets

The ONNX Runtime dependency is declared in `app/build.gradle.kts`:

```kotlin
implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
```

`ReflectiveOrtModelRunner` binds `ai.onnxruntime.*` by reflection, so the JVM unit tests
(where the Android native library cannot load) fall back cleanly instead of failing class
initialization. Without the AAR, the factory reports a `ModelUnavailableException` whose
message names that exact line.

The YuNet detector is MIT and vendored at
`app/src/main/assets/models/face_detection_yunet_2026may.onnx` with `LICENSE-yunet` beside
it. The HFHPE head weights are **not** redistributable (DINOv3-derived teacher) and are
ignored by `.gitignore`; provision both assets (and verify the pins) with:

```sh
scripts/fetch-android-models.sh          # fetch missing or invalid files
scripts/fetch-android-models.sh --check  # verify only
```

`app/src/main/assets/models/README.md` records the exact upstream URLs, SHA-256 pins,
licenses and the verified ONNX tensor contracts.

## Build and test

Requirements: JDK 17 or newer (the gate is validated on 27.0.1.1), Android SDK with
platform 36 (`local.properties` `sdk.dir` or `ANDROID_HOME`), Gradle wrapper 9.9.3
(downloaded on first run), Android Gradle Plugin 9.5.3, Kotlin 2.5.0.
The HFHPE weights are not redistributable, so a fresh checkout must be provisioned once:

```sh
cd crates/abras-track-android
../../scripts/fetch-android-models.sh   # or: scripts/fetch-android-models.sh from the repo root

# unit tests (JVM, no device/emulator needed)
./gradlew :app:testDebugUnitTest

# same, forcing every task to re-execute (full rebuild + re-run)
./gradlew :app:testDebugUnitTest --rerun-tasks

# debug APK
./gradlew :app:assembleDebug
# -> app/build/outputs/apk/debug/app-debug.apk
```

Measured on 2026-12-05 after the Android 16 toolchain migration and the transport
write-deadline fix (AGP 9.5.3, Gradle 9.9.3, Kotlin 2.5.0, JDK 27.0.1.1,
compileSdk/targetSdk 36, minSdk 26):

- `./gradlew :app:testDebugUnitTest --rerun-tasks :app:lintDebug
  :app:compileDebugAndroidTestKotlin :app:assembleDebug`: **BUILD SUCCESSFUL** in 30 s,
  58/58 actionable tasks executed, exit 0
  (log: `target/agent-logs/android/wave2-transport-deadline-2026-12-05.log`).
- Tests: **161 tests in 22 classes, 0 failures, 0 errors, 0 skipped** (parsed from
  `app/build/test-results/testDebugUnitTest/TEST-*.xml`), including the Mode-B sender (3)
  and TCP reconnect schedule (8: reconnect/gating plus the slow-link write deadline and
  aborted-record framing tests).
- Lint: **0 errors, 14 warnings** (this run's log; no lint finding mentions
  `TcpTransport.kt`). Kotlin warnings: 2 pre-existing (`ModelRunner.kt:184/185`); the
  Kotlin 2.5 unused-return-value checker's 6 new warnings were fixed.
- APK: `app/build/outputs/apk/debug/app-debug.apk`, 96,017,390 bytes, 30 zip entries,
  sha256 `76ce1fa7a83b07cb13ca05f63a49fc5367eb6595f4dfc7e19a64c85a4dbb55fd`; badging reports
  `platformBuildVersionName='16' platformBuildVersionCode='36' compileSdkVersion='36'
  targetSdkVersion:'36'`.
- Sabotage legs re-proven red on the new toolchain and reverted byte-identically (Mode-B
  overflow drop; TCP write-failure gate; a single-shot chunk reddens the slow-link test; a
  non-terminating write timeout reddens the aborted-record framing test).

_(Historical — superseded by the 2026-12-05 block above; the counts and sizes below are the
2026-12-04 record.)_

Measured on 2026-12-04 on the Phase 3 tree with both models provisioned and
`onnxruntime-android:1.20.0` on the classpath:

- `:app:testDebugUnitTest --rerun-tasks`: **BUILD SUCCESSFUL**, 25/25 tasks executed,
  **131 tests in 17 classes, 0 failures, 0 errors, 0 skipped**
  (log: `target/agent-logs/android/phase3-final-tests-2.log`; the pre-change tree measured
  128 tests in 16 classes on 2026-12-04, and `Phase3ProvisioningTest` adds three).
- `:app:assembleDebug`: **BUILD SUCCESSFUL**; APK `app-debug.apk`, 95,949,209 bytes,
  30 zip entries (log: `target/agent-logs/android/phase3-assemble-3.log`). The jump from
  975,501 bytes is the ORT AAR: it packages four ABIs (~73 MB of `.so` files). The APK
  contains `assets/models/{face_detection_yunet_2026may.onnx,hfhpe_vitt_ypr_kappa_128.onnx}`
  and `lib/{arm64-v8a,armeabi-v7a,x86,x86_64}/libonnxruntime{,4j_jni}.so`. A production
  build would use ABI splits or `abiFilters` to ship one architecture. An APK built with
  the fetched HFHPE weights bundles a non-redistributable model; do not redistribute it.
- `scripts/fetch-android-models.sh`: installed all three files with pinned SHA-256
  (log: `target/agent-logs/android/fetch-models-2026-12-04.log`); `--check` is a
  verify-only pass.

The suite was also run once with seven deliberate perturbations (1-euro tau formula,
letterbox aspect choice, strict NMS comparison, YuNet cell row/col, HFHPE `atan2` operand
order, quaternion-vs-Euler smoothing, detector score selection). Each perturbation turned
at least one named test red; the numbers above are from the reverted tree
(log: `target/agent-logs/release/a2-android-phase3-sabotage.log`). The provisioning test
is red under the same rule: renaming `face_detection_yunet_2026may.onnx` made
`Phase3ProvisioningTest` report **3 tests, 2 failed** (log:
`target/agent-logs/android/phase3-asset-missing-sabotage.log`).

**What the JVM suite cannot verify:** the ORT Android native library does not load on a
desktop JVM, so `testDebugUnitTest` proves the AAR's `ai.onnxruntime` classes are on the
classpath, the real model bytes open through the factory with the profile's asset names,
and `ReflectiveOrtModelRunner` falls back cleanly when they are absent. Actual YuNet/HFHPE
inference requires a device; the emulator instrumentation below now covers it, while the
camera path and the seven perturbation results from 2026-12-03 remain device-only.

### Phase 3 verification run (2026-12-04)

Exact commands and measured results on the SM-A307FN (Android 16 / SDK 36, arm64-v8a) with
both models provisioned. Logs are under `target/agent-logs/android/`.

- `./gradlew :app:testDebugUnitTest --rerun-tasks`: **BUILD SUCCESSFUL**, 25 tasks
  executed, **141 tests in 18 classes, 0 failures, 0 errors, 0 skipped**
  (log: `phase3-verify-tests-final-2026-12-04.log`; the pre-`TcpTransportProtocolTest`
  tree measured 131 tests in 17 classes in the same pass).
- `./gradlew :app:testDebugUnitTest --tests com.abras.track.core.Phase3ProvisioningTest --rerun-tasks`:
  **BUILD SUCCESSFUL**, **3/3** (log: `phase3-verify-provisioning-2026-12-04.log`).
- `scripts/fetch-android-models.sh --check`: **PASS** for YuNet (SHA-256 `ebafce4e…`,
  229,738 bytes), HFHPE (`6dc06f19…`, 22,559,426 bytes) and `LICENSE-yunet`
  (`c83b8120…`).
- `./gradlew :app:installDebug`: **BUILD SUCCESSFUL**, installed `com.abras.track` 0.1.0.
- Pulling `/data/app/…/base.apk` and hashing it: the installed APK is byte-identical to the
  local `app-debug.apk` (SHA-256
  `f07bc41fde0e3548f2798b6465baaef581ef2d28dd357689e503b7bee37ea2f5`,
  95,949,209 bytes). Both bundled models hash to the pins above, and
  `lib/{arm64-v8a,armeabi-v7a,x86,x86_64}/libonnxruntime{,4j_jni}.so` are present.
- `adb reverse tcp:4242 tcp:4242`, then `adb reverse --list`: `UsbFfs tcp:4242 tcp:4242`;
  a host listener bound per the procedure above makes `ss -ltn 'sport = :4242'` report
  `LISTEN 127.0.0.1:4242`. A device-side `echo TUNNEL_OK | nc 127.0.0.1 4242` reached the
  listener (`ACCEPT`, then `0x54` — `T` is not a pose version byte), which proves the
  device-loopback-to-host topology end-to-end.
- `./gradlew :app:lintDebug :app:assembleRelease` (2026-12-04): **BUILD SUCCESSFUL**;
  `app/build/outputs/apk/release/app-release-unsigned.apk`, 95,583,420 bytes
  (log: `phase3-verify-gate-2026-12-04.log`). Lint re-measured on 2026-12-05:
  **0 errors, 14 warnings** (log: `android-phase3-lint-2026-12-05.log`).

`TcpTransportProtocolTest` (`app/src/test/java/com/abras/track/`) is the JVM wire contract
between `TcpTransport` and `abras-core/src/tracking.rs` (`TrackingReceiver::poll_tcp` +
`parse_sample`). It drives a real loopback socket through both frame versions and asserts
the host's acceptance rules: finite and plausible values (`|x| <= 1e6`, non-zero
`|x| >= 1e-9`), v2 confidence finite and inside `[0, 1]`, an unknown version byte rejects
and clears the stream, a partial tail is retained until completed, a wrong payload length
is rejected, and EOF discards a partial tail without counting a rejection. Ten tests;
forcing `FrameCodec` to `BIG_ENDIAN` turned 4 of the 10 red, and the tree was reverted
before the final run.

Reconnect contract (2026-12-04): `ReconnectBackoff`
(`app/src/main/java/com/abras/track/core/ReconnectBackoff.kt`) is the shared schedule for
both TCP paths. `ReconnectBackoffTest` (4 tests) pins 250 ms -> 500 ms -> 1 s -> 2 s -> 2 s
and the reset; `TcpTransportReconnectTest` (4 tests) injects the clock against a refused
loopback port and proves that sends inside the window open no socket, the due retry connects
and delivers the exact frame, and Stop/Start attempts immediately. Removing the cap turned 4
of the then-7 red on 2026-12-04 (the reconnect class had 3 tests at that date); the tree was
reverted. At that date the suite measured
**148 tests in 20 classes**, 0 failures (log: `android-reconnect-gate-2026-12-04.log`);
lint re-measured on 2026-12-05: **0 errors, 14 warnings** (log:
`android-phase3-lint-2026-12-05.log`).

Lint warnings that matter (not failures): `[Aligned16KB]` reports
`arm64-v8a/libonnxruntime4j_jni.so` from `onnxruntime-android:1.20.0` as not 16 KB aligned
(this A30s uses 4 KB pages, so it runs today; a 16 KB-page device or a Play submission
would need a newer ORT AAR — lint lists 1.32.0 as available); `[MissingApplicationIcon]`;
`[SetTextI18n]` on the three hard-coded button labels; `[LockedOrientationActivity]` and
`[DiscouragedApi]` for the portrait-only manifest (Android 16 ignores fixed orientation);
`[DataExtractionRules]` for the deprecated `android:allowBackup` (Android 12+ wants
`dataExtractionRules`); the remainder are SDK/dependency update notices. The Kotlin
compiler also emits two platform-nullability warnings at `ModelRunner.kt:184-185` (values
from reflection passed into `Any` constructor parameters); neither is an error.

### Known limits (2026-12-05)

- **Transport write deadline floor: 64 KiB/s.** `TcpTransport.send` writes a record in
  `WRITE_CHUNK_BYTES` (64 KiB) chunks and re-arms the no-progress deadline
  (`WRITE_TIMEOUT_MS`, 1 s) after each completed chunk
  (`app/src/main/java/com/abras/track/TcpTransport.kt:60-84,205-217`), so a link must sustain
  64 KiB/s to carry a record without a drop. A 1280x720 Mode B record (921,620 bytes) takes
  about 1.4 s at 64 KiB per 100 ms and arrives intact
  (`aSlowButProgressingLinkDeliversALargeModeBRecord`); a dead peer still aborts within 1 s,
  the old connection ends with a strict prefix, and the next attempt reconnects behind the
  250 ms -> 2 s backoff (`anAbortedRecordLeavesAPrefixAndTheReconnectStartsWithACleanFrame`).
  There is no record-size cap: the allowed time grows with progress, so raising the floor
  means raising `WRITE_CHUNK_BYTES` or `WRITE_TIMEOUT_MS`.

### On-device Phase 3 contract (2026-12-04, emulator)

The SM-A307FN was `RUNNING_LOCKED` with a secure keyguard for the entire window
(`dumpsys user`: `State: RUNNING_LOCKED`; `dumpsys trust`: `trustState=UNTRUSTED, deviceLocked=1`), so
`CaptureActivity` cannot start before the first unlock; the lock was not bypassed. The
device-only inference leg was therefore run on the second attached device, an unlocked
x86_64 Android 15 (SDK 35) emulator at `127.0.0.1:16480` (`State: RUNNING_UNLOCKED`; it
reports model SM-A528B).

`app/src/androidTest/java/com/abras/track/PosePipelineInstrumentation.kt` is a plain
framework `Instrumentation` (no androidx.test dependency) with six checks. Exact commands:

```sh
cd crates/abras-track-android
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
adb -s 127.0.0.1:16480 install -r -t app/build/outputs/apk/debug/app-debug.apk
adb -s 127.0.0.1:16480 install -r -t \
  app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb -s 127.0.0.1:16480 shell am instrument -w -r \
  com.abras.track.test/com.abras.track.PosePipelineInstrumentation
```

`./gradlew :app:connectedAndroidTest` runs the same instrumentation and exits 0, but
Gradle's JUnit XML reports 0 tests by design (a plain framework `Instrumentation` emits no
JUnit events); read that path green from exit 0 plus `adb logcat -s abras-posetest`
`DONE checks=6 failed=0`.

Measured (log: `target/agent-logs/android/pose-instrumentation-final-2026-12-04.log`):
**`checks=6`, `failed=0`, `failures=[]`, `INSTRUMENTATION_CODE: -1`** (RESULT_OK). The
bundle reports `model_assets_present=pass`, `onnxruntime_classes_resolve=pass`,
`yunet_native_inference=pass` (12 outputs: `bbox_8/16/32`, `cls_8/16/32`, `kps_8/16/32`,
`obj_8/16/32`; `yunet_faces=0` on the flat-gray probe frame, as expected),
`yunet_output_contract=pass`, `hfhpe_native_inference=pass` (`cos_sin [1,6]`,
`kappa [1,3]`, `kappa_mean=7.3236823`), and `factory_builds_the_phase3_pipeline=pass`
(`factory_record_emitted=false`: the probe frame contains no face, so a null record is the
correct result, not a pose).

Sabotage: expecting `kappa [1,4]` and adding a bogus `cls_4` YuNet head turned exactly
those two checks red — `failed=2`, with the failure text quoting the real `kappa shape
[1, 3]` and the 12 real output names (log:
`target/agent-logs/android/pose-instrumentation-sabotage-2026-12-04.log`). The tree was
reverted and the green run above is from the reverted APK (test APK SHA-256
`8fb340e2…`, 56,836 bytes; app APK 96,028,019 bytes).

This proves on a real Android runtime that the ORT AAR's native library loads, both shipped
ONNX graphs open and execute with their documented output shapes, and
`PoseEstimatorFactory` builds `ModelPoseEstimator` from the APK's own assets with no
fallback. The camera path and the TCP pose stream still need an unlocked phone (or any
unlocked device with a camera) and the manual procedure below.

A custom `Instrumentation` must call `start()` from `onCreate(arguments)`: the framework
calls `onCreate` but never `start`, and only `start()` spawns the `Instr:` thread that
invokes `onStart()`. Without it the process sits in the main looper with `mFinished=false`
and emits no output — the failure mode observed on the first attempt.

This directory is a Gradle project, not a Cargo crate: `cargo metadata --no-deps` at the
repo root lists 16 workspace members and does not include `abras-track-android`. Gradle output
goes to `build/` and `.gradle/` (git-ignored).

## On-device verification

This is the only leg of the Phase 3 pipeline the JVM suite cannot cover. The ONNX Runtime
Android native library does not load on a desktop JVM, so `testDebugUnitTest` proves the AAR
classes, the profile's asset names and the factory fallback, but not inference or the camera
path. Run the checks below with the phone attached over USB debugging (host tools: `adb`,
`jq`, `python3`).

The app is the TCP client (`TcpTransport` connects out), so the host must listen and the
device loopback must be reversed into it — `adb reverse`, not `adb forward`:

```sh
cd crates/abras-track-android
adb devices                       # the phone must be listed as "device"
./gradlew :app:installDebug

jq '.pose.enabled = true' app/src/main/assets/default-profile.json > /tmp/pose-profile.json
adb shell mkdir -p /sdcard/Android/data/com.abras.track/files
adb push /tmp/pose-profile.json /sdcard/Android/data/com.abras.track/files/pose-profile.json

adb reverse tcp:4242 tcp:4242
python3 - <<'PY'
import socket, struct
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 4242)); srv.listen(1)
conn, _ = srv.accept()
while True:
    version = conn.recv(1)
    if not version:
        break
    size = 56 if version[0] == 0x02 else 48
    body = b""
    while len(body) < size:
        chunk = conn.recv(size - len(body))
        if not chunk:
            raise SystemExit
        body += chunk
    values = struct.unpack("<7d" if size == 56 else "<6d", body)
    conf = f" conf={values[6]:.3f}" if size == 56 else ""
    print(" ".join(f"{v:+.2f}" for v in values[:6]) + conf, flush=True)
PY
```

Leave the listener running in one terminal, then launch the activity with the explicit
profile path in another:

```sh
adb shell am start -n com.abras.track/.CaptureActivity \
  -e com.abras.track.PROFILE_PATH /sdcard/Android/data/com.abras.track/files/pose-profile.json
adb logcat -s abras-capture
```

Expect, with a face inside the ROI and reasonable light:

- the status line reads `pose: models` and then keeps updating
  `frames … y … <mode> iso … exp …`: the camera and the manual AE loop keep running while
  pose records are sent;
- the listener prints one line per `0x02` record (`x y z yaw pitch roll conf`), with
  `conf` = face score × mean von Mises `kappa / (kappa + 10)`; expect it above 0.5 for a
  frontal, well-lit face;
- `adb logcat -s abras-capture` shows `loaded profile from …`.

Fallback check — a missing model must not stop the camera. Point the profile at a name that
is not in the APK, relaunch, and expect the identity source plus a logged reason:

```sh
jq '.pose.enabled = true | .pose.detector_model = "models/absent.onnx"' \
  app/src/main/assets/default-profile.json > /tmp/pose-profile-missing.json
adb push /tmp/pose-profile-missing.json /sdcard/Android/data/com.abras.track/files/pose-profile.json
adb shell am start -n com.abras.track/.CaptureActivity \
  -e com.abras.track.PROFILE_PATH /sdcard/Android/data/com.abras.track/files/pose-profile.json
adb logcat -s abras-capture
# pose: identity (pose models unavailable (FileNotFoundException: models/absent.onnx))
```

In both cases the `frames … iso … exp …` status line keeps updating; only the pose source
changes. The status text is also logged under the `abras-capture` tag.

## Layout

```
app/src/main/java/com/abras/track/
  CaptureActivity.kt      UI, permissions, profile loading, frame fan-out
  CameraController.kt     Camera2 YUV_420_888 capture, AE/focus request keys
  ModeBSender.kt          two-slot raw-Y sender thread with drop counting
  TcpTransport.kt         lazy-connect TCP writer, bounded 250 ms -> 2 s reconnect
  core/                   JVM-testable logic (no Android imports)
    DeviceProfile.kt      JSON profile model + validation
    ProfileStore.kt       atomic load/save
    ReconnectBackoff.kt   bounded 250 ms -> 2 s TCP reconnect schedule
    CameraSelection.kt    physical/logical/fallback id order
    AeController.kt       three-mode log-domain AE with hysteresis and carry
    RoiMath.kt            normalized ROI -> pixels, stride-aware mean Y
    Framing.kt            Mode A codec (version byte + 48/56 bytes)
    ModeB.kt              Mode B header codec
    PoseEstimator.kt      pose-source interface + Phase 2 identity stub
    Quat.kt               quaternion + Euler conversion (Z-Y-X, PC convention)
    OneEuroFilter.kt      scalar 1-euro filter + SO(3) PoseSmoother
    LumaFrame.kt          luma sampling/letterbox + YuNet/HFHPE input tensors
    Nms.kt               IoU + greedy suppression
    ModelRunner.kt        model-agnostic runner + reflective ORT binding
    YuNet.kt              face detector + OpenCV-exact postprocess
    Hfhpe.kt              pose head + von Mises confidence
    ModelPoseEstimator.kt detector -> head -> 1-euro -> record + factory/fallback
app/src/test/java/com/abras/track/core/
  AeControllerTest, CameraSelectionTest, DeviceProfileTest, FramingTest,
  HfhpeTest, LetterboxTest, ModeBTest, ModelPoseEstimatorTest, NmsTest,
  OneEuroFilterTest, Phase3ProvisioningTest, PoseEstimatorTest, PoseSmootherTest,
  ProfileStoreTest, QuatTest, ReconnectBackoffTest, RoiMathTest, YuNetTest
app/src/test/java/com/abras/track/
  TcpTransportProtocolTest    TcpTransport <-> tracking.rs TCP wire contract
  TcpTransportReconnectTest   injected-clock 250 ms -> 2 s reconnect schedule
  ModeBSenderTest             two-slot queue overflow + drop counting
app/src/androidTest/java/com/abras/track/
  PosePipelineInstrumentation.kt  framework-only on-device Phase 3 contract (6 checks)
app/src/main/assets/
  default-profile.json        generic default (matches code defaults)
  example-fold5-profile.json  opt-in device example, not a default
  models/README.md            model sources, licenses, tensor contracts
  models/face_detection_yunet_2026may.onnx  vendored YuNet detector (MIT)
  models/LICENSE-yunet        YuNet MIT licence text
  models/hfhpe_vitt_ypr_kappa_128.onnx      fetched locally, not committed
```
