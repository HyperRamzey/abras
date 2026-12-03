package com.abras.track

import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import android.util.Log
import com.abras.track.core.FaceDetection
import com.abras.track.core.FloatTensor
import com.abras.track.core.HfhpeConfig
import com.abras.track.core.HfhpePoseHead
import com.abras.track.core.LumaFrame
import com.abras.track.core.ModelInput
import com.abras.track.core.ModelPoseEstimator
import com.abras.track.core.PoseConfig
import com.abras.track.core.PoseEstimatorFactory
import com.abras.track.core.PoseInput
import com.abras.track.core.ReflectiveOrtModelRunner
import com.abras.track.core.YuNetConfig
import com.abras.track.core.YuNetDetector

/**
 * On-device Phase 3 contract. The JVM suite cannot load the ONNX Runtime Android native
 * library, so this instrumentation is the leg that proves, on a real device or emulator:
 *
 * 1. the AAR's native library loads (`ai.onnxruntime.*` resolves and a session opens);
 * 2. both shipped ONNX graphs open and run real inference with the documented output
 *    shapes (`YuNet`: 12 cls/obj/bbox/kps heads; `HFHPE`: `cos_sin [1,6]`, `kappa [1,3]`);
 * 3. `PoseEstimatorFactory` builds `ModelPoseEstimator` from the APK's own assets with no
 *    fallback message, and one full frame pass either finds no face (null record) or returns
 *    a finite pose/confidence.
 *
 * The test APK deliberately has no androidx.test dependency: this is a plain framework
 * `Instrumentation` so a fresh checkout needs nothing beyond the app's existing AAR. Run it
 * with the phone/emulator attached (filter by serial when more than one device is online):
 *
 * ```sh
 * ./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
 * adb -s <serial> install -r -t app/build/outputs/apk/debug/app-debug.apk
 * adb -s <serial> install -r -t \
 *   app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
 * adb -s <serial> shell am instrument -w -r \
 *   com.abras.track.test/com.abras.track.PosePipelineInstrumentation
 * ```
 *
 * The result bundle carries `checks`, `failed`, a `failures` list and per-check values
 * (`yunet_faces`, `yunet_outputs`, `kappa_mean`, `factory_record_emitted`); every check also
 * logs under the `abras-posetest` tag. `failed=0` is green.
 */
class PosePipelineInstrumentation : Instrumentation() {

    /**
     * The system calls [onCreate] on the app's main thread but never calls [start]: a plain
     * framework runner must call it itself, which spawns the `Instr:` thread that invokes
     * [onStart]. Without this call the process sits in the main looper forever with
     * `mFinished=false` and no test output.
     */
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        start()
    }

    override fun onStart() {
        Log.i(TAG, "onStart entered")
        val results = Bundle()
        val failures = ArrayList<String>()
        var checks = 0

        fun check(name: String, block: () -> Unit) {
            checks++
            try {
                block()
                Log.i(TAG, "PASS $name")
                results.putString(name, "pass")
            } catch (t: Throwable) {
                failures.add("$name: ${t.javaClass.simpleName}: ${t.message}")
                Log.e(TAG, "FAIL $name", t)
                results.putString(name, "fail: ${t.javaClass.simpleName}: ${t.message}")
            }
        }

        fun readAsset(path: String): ByteArray =
            targetContext.assets.open(path).use { it.readBytes() }

        // A flat mid-gray frame exercises preprocessing, inference and postprocessing without
        // asserting that a face exists in any particular camera scene. False positives are
        // fine as long as every reported box/score/landmark is finite; real inference is the
        // contract, not a detection count.
        val frame = LumaFrame(WIDTH, HEIGHT, ByteArray(WIDTH * HEIGHT) { FLAT_LUMA.toByte() })
        var yunetRunner: ReflectiveOrtModelRunner? = null
        var hfhpeRunner: ReflectiveOrtModelRunner? = null
        try {
            check("model_assets_present") {
                for (path in listOf(YUNET_ASSET, HFHPE_ASSET)) {
                    val bytes = readAsset(path)
                    require(bytes.size >= MIN_MODEL_BYTES) { "$path is ${bytes.size} bytes" }
                }
            }

            check("onnxruntime_classes_resolve") {
                Class.forName("ai.onnxruntime.OrtEnvironment")
                Class.forName("ai.onnxruntime.OnnxTensor")
            }

            check("yunet_native_inference") {
                val runner = ReflectiveOrtModelRunner.fromBytes(readAsset(YUNET_ASSET))
                yunetRunner = runner
                require(runner.inputNames.isNotEmpty()) { "YuNet exposes no input" }
                val detector = YuNetDetector(
                    runner,
                    YuNetConfig(inputWidth = DETECTOR_INPUT, inputHeight = DETECTOR_INPUT),
                )
                val faces = detector.detect(frame)
                faces.forEach { face ->
                    require(face.width.isFinite() && face.height.isFinite()) {
                        "non-finite face box"
                    }
                    require(face.centerX.isFinite() && face.centerY.isFinite()) {
                        "non-finite face centre"
                    }
                    require(face.score.isFinite() && face.score in 0.0..1.0) {
                        "bad face score ${face.score}"
                    }
                    require(face.landmarks.all { it.isFinite() }) {
                        "non-finite face landmark"
                    }
                }
                results.putInt("yunet_faces", faces.size)
                results.putString("yunet_outputs", runner.outputNames.sorted().joinToString(","))
            }

            check("yunet_output_contract") {
                val runner = yunetRunner ?: error("YuNet runner was not opened")
                require(runner.outputNames.containsAll(EXPECTED_YUNET_OUTPUTS)) {
                    "outputs ${runner.outputNames}"
                }
            }

            check("hfhpe_native_inference") {
                val runner = ReflectiveOrtModelRunner.fromBytes(readAsset(HFHPE_ASSET))
                hfhpeRunner = runner
                require(runner.inputNames.isNotEmpty()) { "HFHPE exposes no input" }
                // A centred synthetic face box: the documented crop contract, no detector.
                val face = FaceDetection(
                    left = 260.0,
                    top = 180.0,
                    width = 120.0,
                    height = 120.0,
                    score = 0.9,
                )
                val input = ModelInput.hfhpeInput(frame, face, HFHPE_INPUT, 0.25, 0.05)
                val outputs = runner.run(
                    runner.inputNames.first(),
                    FloatTensor(
                        longArrayOf(1, 3, HFHPE_INPUT.toLong(), HFHPE_INPUT.toLong()),
                        input,
                    ),
                )
                val cosSin = outputs["cos_sin"] ?: error("missing cos_sin; got ${outputs.keys}")
                val kappa = outputs["kappa"] ?: error("missing kappa; got ${outputs.keys}")
                require(cosSin.shape.contentEquals(longArrayOf(1, 6))) {
                    "cos_sin shape ${cosSin.shape.contentToString()}"
                }
                require(kappa.shape.contentEquals(longArrayOf(1, 3))) {
                    "kappa shape ${kappa.shape.contentToString()}"
                }
                require(cosSin.data.all { it.isFinite() }) { "non-finite cos_sin" }
                require(kappa.data.all { it.isFinite() }) { "non-finite kappa" }
                results.putFloat("kappa_mean", kappa.data.average().toFloat())

                // The wrapper must decode without throwing; a flat crop may legitimately
                // yield a degenerate biternion, in which case decode returns null.
                val head = HfhpePoseHead(runner, HfhpeConfig(inputSize = HFHPE_INPUT))
                head.estimate(frame, face)?.let { pose ->
                    require(pose.yawDeg.isFinite() && pose.pitchDeg.isFinite()) {
                        "non-finite yaw/pitch"
                    }
                    require(pose.rollDeg.isFinite()) { "non-finite roll" }
                    require(pose.confidence in 0.0..1.0) {
                        "confidence ${pose.confidence}"
                    }
                }
            }

            check("factory_builds_the_phase3_pipeline") {
                val messages = ArrayList<String>()
                val estimator = PoseEstimatorFactory.build(
                    config = PoseConfig(enabled = true),
                    openModel = { path -> readAsset(path) },
                    onFallback = { messages.add(it) },
                )
                try {
                    require(estimator is ModelPoseEstimator) { "factory fell back: $messages" }
                    require(messages.isEmpty()) { "unexpected fallback: $messages" }
                    val record = estimator.estimate(
                        PoseInput(0L, FLAT_LUMA.toDouble(), null, frame),
                    )
                    record?.let {
                        require(it.pose.xCm.isFinite() && it.pose.yCm.isFinite()) {
                            "non-finite translation"
                        }
                        require(it.pose.zCm.isFinite()) { "non-finite z" }
                        require(it.pose.yawDeg.isFinite() && it.pose.pitchDeg.isFinite()) {
                            "non-finite rotation"
                        }
                        require(it.pose.rollDeg.isFinite()) { "non-finite roll" }
                        require(it.confidence in 0.0..1.0) { "confidence ${it.confidence}" }
                    }
                    results.putBoolean("factory_record_emitted", record != null)
                } finally {
                    estimator.close()
                }
            }
        } finally {
            runCatching { yunetRunner?.close() }
            runCatching { hfhpeRunner?.close() }
        }

        results.putInt("checks", checks)
        results.putInt("failed", failures.size)
        results.putStringArrayList("failures", failures)
        Log.i(TAG, "DONE checks=$checks failed=${failures.size}")
        finish(if (failures.isEmpty()) Activity.RESULT_OK else Activity.RESULT_CANCELED, results)
    }

    private companion object {
        const val TAG = "abras-posetest"
        const val WIDTH = 640
        const val HEIGHT = 480
        const val FLAT_LUMA = 128 // 0..255 luma; Byte is signed, so convert at use.
        const val DETECTOR_INPUT = 320
        const val HFHPE_INPUT = 128
        const val MIN_MODEL_BYTES = 100_000
        const val YUNET_ASSET = "models/face_detection_yunet_2026may.onnx"
        const val HFHPE_ASSET = "models/hfhpe_vitt_ypr_kappa_128.onnx"
        val EXPECTED_YUNET_OUTPUTS = listOf(
            "cls_8", "cls_16", "cls_32",
            "obj_8", "obj_16", "obj_32",
            "bbox_8", "bbox_16", "bbox_32",
            "kps_8", "kps_16", "kps_32",
        )
    }
}
