package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Provisioning contract for the Phase 3 pose pipeline.
 *
 * These tests read the real `app/src/main/assets/models/` tree, not a synthetic fixture, so
 * they exercise the same bytes the APK serves. The asset names come from [PoseConfig]'s
 * defaults, which are the contract `pose.detector_model` / `pose.pose_model` resolve to.
 *
 * A missing or truncated model turns them red with the exact path to fetch; that is the
 * same condition `PoseEstimatorFactory` reports from `onFallback` on a device.
 *
 * The YuNet detector is MIT and vendored with this repository; the HFHPE head weights are
 * not redistributable and are provisioned by `scripts/fetch-android-models.sh`, which must
 * be run once on a fresh checkout.
 */
class Phase3ProvisioningTest {

    @Test
    fun onnxRuntimeAarIsOnTheUnitTestClasspath() {
        assertNotNull(
            "onnxruntime-android AAR missing: expected ai/onnxruntime/OrtEnvironment.class " +
                "on the unit-test classpath (declared in app/build.gradle.kts)",
            javaClass.classLoader!!.getResource("ai/onnxruntime/OrtEnvironment.class"),
        )
    }

    @Test
    fun defaultProfileModelAssetsExistAndAreRealOnnxFiles() {
        val config = PoseConfig()
        val assets = assetsDir()
        assertModelFile(File(assets, config.detectorModel), "YuNet detector", 100_000)
        assertModelFile(File(assets, config.poseModel), "HFHPE pose head", 1_000_000)
    }

    @Test
    fun factoryBuildsThePhase3PipelineFromTheRealAssetBytes() {
        val config = PoseConfig(enabled = true)
        val assets = assetsDir()
        val messages = ArrayList<String>()
        val opened = ArrayList<ByteArray>()
        val estimator = PoseEstimatorFactory.build(
            config = config,
            openModel = { path -> File(assets, path).readBytes() },
            runnerFactory = { bytes ->
                opened.add(bytes)
                object : ModelRunner {
                    override val inputNames = listOf("input")
                    override val outputNames = emptyList<String>()
                    override fun run(inputName: String, input: FloatTensor) =
                        emptyMap<String, FloatTensor>()
                }
            },
            onFallback = { messages.add(it) },
        )
        assertTrue("factory fell back instead of building: $messages", estimator is ModelPoseEstimator)
        assertEquals("one runner per model", 2, opened.size)
        assertModelBytes("YuNet detector", opened[0], 100_000)
        assertModelBytes("HFHPE pose head", opened[1], 1_000_000)
        assertEquals("factory must not report a fallback", 0, messages.size)
    }

    private fun assertModelFile(file: File, label: String, minBytes: Long) {
        assertTrue(
            "$label missing at ${file.absolutePath}; run scripts/fetch-android-models.sh",
            file.isFile,
        )
        assertModelBytes(label, file.readBytes(), minBytes)
    }

    private fun assertModelBytes(label: String, bytes: ByteArray, minBytes: Long) {
        assertTrue(
            "$label is ${bytes.size} bytes; expected at least $minBytes",
            bytes.size >= minBytes,
        )
        val head = String(bytes.copyOfRange(0, minOf(64, bytes.size)), Charsets.US_ASCII)
        assertTrue(
            "$label looks like a Git LFS pointer, not an ONNX graph: ${head.take(48)}",
            !head.startsWith("version https://git-lfs"),
        )
    }

    /** The assets root, resolved from the Gradle unit-test working directory. */
    private fun assetsDir(): File {
        val relative = listOf(
            "src/main/assets", // working dir = app/
            "app/src/main/assets", // working dir = crate root
            "crates/abras-track-android/app/src/main/assets", // working dir = repo root
        )
        val start = File(System.getProperty("user.dir") ?: ".").absoluteFile
        var dir: File? = start
        while (dir != null) {
            for (candidate in relative) {
                val assets = File(dir, candidate)
                if (File(assets, "models").isDirectory) return assets
            }
            dir = dir.parentFile
        }
        throw AssertionError("cannot locate app/src/main/assets above ${start.absolutePath}")
    }
}
