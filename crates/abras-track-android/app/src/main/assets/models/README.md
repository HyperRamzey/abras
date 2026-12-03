# Phase 3 pose models

The Phase 3 pipeline runs only when `pose.enabled=true` in the device profile, both `.onnx`
files below are present in this directory, and ONNX Runtime is on the build classpath. Any
missing piece makes `PoseEstimatorFactory` log the reason and use `IdentityPoseEstimator`,
so the camera, AE and transport paths keep working exactly as in Phase 2.

`onnxruntime-android:1.20.0` is declared in `app/build.gradle.kts`:

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
```

`ReflectiveOrtModelRunner` binds `ai.onnxruntime.*` by reflection; the AAR packages the
native libraries (`arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`) and loads them through its
own static initializer. The runner was written against the stable ORT Java surface
(`OrtEnvironment.getEnvironment`, `createSession(byte[], SessionOptions)`,
`OnnxTensor.createTensor`, `OrtSession.run`); any 1.16+ Android AAR exposes it.

Provision both model files (and the YuNet licence) with:

```sh
scripts/fetch-android-models.sh          # fetch missing or invalid files
scripts/fetch-android-models.sh --check  # verify only; exit 2 on a missing/invalid file
```

The YuNet detector is MIT and vendored in this directory. The HFHPE head weights are not
redistributable and are ignored by `crates/abras-track-android/.gitignore`; the script
installs them into this directory for local builds only.

## 1. Face detector: YuNet (MIT)

- File name expected by `pose.detector_model`:
  `models/face_detection_yunet_2026may.onnx`
- Vendored: yes. 229,738 bytes, SHA-256
  `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`.
- Source: `opencv/opencv_zoo`, `models/face_detection_yunet/face_detection_yunet_2026may.onnx`.
  `raw.githubusercontent.com` serves the **Git LFS pointer** (131 bytes, SHA-256
  `87c2bc1b...`), so the provisioning script downloads from
  `media.githubusercontent.com/media/...`; the size and SHA-256 pins reject a pointer.
  Hugging Face `opencv/face_detection_yunet` does not mirror the 2026may export (its `main`
  branch lists 2023mar only, and `resolve/main/face_detection_yunet_2026may.onnx` returns
  404), so opencv_zoo is the source of record.
- License: MIT, `LICENSE-yunet` in this directory (copied from the same opencv_zoo
  directory; Copyright (c) 2020 Shiqi Yu). Model source:
  `ShiqiYu/libfacedetection.train` (`tasks/task1/onnx/yunet.onnx`).
- Verified ONNX contract (onnx 1.23.2): input `input [1,3,height,width]` with dynamic H/W;
  outputs `cls_8/16/32 [1,anchors,1]`, `obj_8/16/32 [1,anchors,1]`,
  `bbox_8/16/32 [1,anchors,4]`, `kps_8/16/32 [1,anchors,10]`; opset 11 / IR 6.
  `YuNet.kt` / `YuNetPostprocess` implement the OpenCV `FaceDetectorYN` formulas:
  `score = sqrt(cls*obj)`, `cx = (col + bbox[0]) * stride`, `w = exp(bbox[2]) * stride`,
  five landmarks, greedy NMS.

## 2. Pose head: HFHPE ViT-T ypr+kappa 128 (code MIT, weights not redistributable)

- File name expected by `pose.pose_model`:
  `models/hfhpe_vitt_ypr_kappa_128.onnx`
- Not vendored. Provisioned by `scripts/fetch-android-models.sh`; ignored by git.
- Source: `PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation`, release tag `weights`,
  asset `vitt_distill_128_ypr_unified_v19_r180_lr2e4.tar.gz`.
  65,045,029 bytes, SHA-256
  `90cc25f0977b2066481477ae1493bc8dd6e23a99fdb56523914650276a38dca6`.
- Archive member:
  `vitt_distill_128_ypr_unified_v19_r180_lr2e4/hfhpe_vitt_ypr_kappa_1x3x128x128.onnx`
  (22,559,426 bytes, SHA-256
  `6dc06f19d1cc89a2a72e8663bc246eeb5aaa4888dce914695794d79af00ceb66`). The archive does
  **not** contain a file literally named `hfhpe_vitt_ypr_kappa_128.onnx`; the script
  installs the fixed-shape member under the shorter name the profile key expects. The
  archive also carries the dynamic `..._Nx3x128x128.onnx` export, which the app does not
  need.
- License: repository code MIT (Copyright (c) 2026 Katsuya Hyodo). The weights are **not**
  bundled or redistributed by that repository; the ViT-T student was initialized from
  DEIMv2 ImageNet weights (Apache-2.0) and the teacher is DINOv3 (DINOv3 License). Check
  the derived-work terms before redistributing a trained ONNX file. This repository does
  not commit it, and an APK built with it locally bundles the weight file: do not
  redistribute that APK.
- Verified ONNX contract (onnx 1.23.2): input `images [1,3,128,128]`; outputs
  `cos_sin [1,6]` (`[cos_yaw, sin_yaw, cos_pitch, sin_pitch, cos_roll, sin_roll]`) and
  `kappa [1,3]`; opset 17 / IR 8. `angle_deg = degrees(atan2(sin, cos))`. The fixed
  1x3x128x128 export matches `pose_input_px=128`; set 64 for the 64 px archive. Crop
  contract: face box + `pose.head_margin` per side, then +5% per side, square to the
  longer side, resize to `pose_input_px`.

If a model cannot be redistributed, keep it out of git. `assets/models/*.onnx` must not be
committed when their license forbids redistribution; only
`face_detection_yunet_2026may.onnx` and `LICENSE-yunet` belong in git here.
