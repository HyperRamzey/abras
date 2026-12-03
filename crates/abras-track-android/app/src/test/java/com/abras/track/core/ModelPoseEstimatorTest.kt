package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.FileNotFoundException
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import kotlin.math.ln

class ModelPoseEstimatorTest {

    private val frame = LumaFrame(640, 480, ByteArray(640 * 480) { 128.toByte() })

    /** A square face box of [width] centred on (cx, cy) in source pixels. */
    private fun face(cx: Double, cy: Double, width: Double = 100.0, score: Double = 0.9) =
        FaceDetection(cx - width / 2.0, cy - width / 2.0, width, width, score)

    private fun head(yaw: Double = 0.0, pitch: Double = 0.0, roll: Double = 0.0, kappa: Double = 10.0) =
        HeadPose(yaw, pitch, roll, kappa, kappa, kappa)

    /** Cutoffs near the Nyquist rate make the filter settle in one sample, for exact geometry. */
    private val fast = PoseConfig(
        enabled = true,
        minCutoffHz = 1000.0,
        beta = 0.0,
        derivativeCutoffHz = 1000.0,
    )

    private class FakeDetector(var faces: List<FaceDetection>) : FaceDetector {
        var failure: Exception? = null
        var calls = 0
        var closed = false
        var closeCalls = 0

        override fun detect(frame: LumaFrame): List<FaceDetection> {
            calls++
            failure?.let { throw it }
            return faces
        }

        override fun close() {
            closed = true
            closeCalls++
        }
    }

    private class FakeHead(var pose: HeadPose?) : PoseHead {
        var failure: Exception? = null
        var closed = false
        var closeCalls = 0

        override fun estimate(frame: LumaFrame, face: FaceDetection): HeadPose? {
            failure?.let { throw it }
            return pose
        }

        override fun close() {
            closed = true
            closeCalls++
        }
    }

    /** Blocks inside detect() until the test releases it, holding an estimate in flight. */
    private class BlockingDetector(var faces: List<FaceDetection>) : FaceDetector {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)

        @Volatile
        var closed = false

        override fun detect(frame: LumaFrame): List<FaceDetection> {
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            return faces
        }

        override fun close() {
            closed = true
        }
    }

    private fun estimator(
        detector: FaceDetector,
        head: PoseHead,
        config: PoseConfig = PoseConfig(enabled = true),
        roi: RoiConfig = RoiConfig(),
    ) = ModelPoseEstimator(detector, head, config, roi)

    private fun input(timestampNs: Long) = PoseInput(timestampNs, 128.0, null, frame)

    private val frameNs = 33_333_333L

    @Test
    fun firstSampleSetsTheNeutralPoseAndPassesTheAngles() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val head = FakeHead(head(10.0, 5.0, -3.0))
        val record = estimator(detector, head).estimate(input(0))!!
        assertEquals(0.0, record.pose.xCm, 0.0)
        assertEquals(0.0, record.pose.yCm, 0.0)
        assertEquals(0.0, record.pose.zCm, 0.0)
        assertEquals(10.0, record.pose.yawDeg, 1e-6)
        assertEquals(5.0, record.pose.pitchDeg, 1e-6)
        assertEquals(-3.0, record.pose.rollDeg, 1e-6)
        // 0.9 * mean(10/(10+10)) = 0.45.
        assertEquals(0.45, record.confidence, 1e-12)
    }

    @Test
    fun translationFollowsOpenTrackSigns() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head()), fast)
        est.estimate(input(0))!!
        // The face moved 10 px to the image right and 10 px up.
        detector.faces = listOf(face(330.0, 230.0))
        val record = est.estimate(input(frameNs))!!
        // x = -(dx * face_width_m / face_width_px) * 100 cm = -10 * 0.15 / 100 * 100.
        assertEquals(-1.5, record.pose.xCm, 0.02)
        assertEquals(1.5, record.pose.yCm, 0.02)
        assertEquals(0.0, record.pose.zCm, 1e-9)
    }

    @Test
    fun leaningInMakesZPositive() {
        val detector = FakeDetector(listOf(face(320.0, 240.0, width = 100.0)))
        val est = estimator(detector, FakeHead(head()), fast)
        est.estimate(input(0))!!
        detector.faces = listOf(face(320.0, 240.0, width = 110.0))
        val record = est.estimate(input(frameNs))!!
        // f * 0.15 * (1/100 - 1/110) = 0.07558 m.
        assertEquals(7.55, record.pose.zCm, 0.05)
        assertEquals(0.0, record.pose.xCm, 1e-9)
        assertEquals(0.0, record.pose.yCm, 1e-9)
    }

    @Test
    fun yawStepIsSmoothed() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val head = FakeHead(head(0.0))
        val est = estimator(detector, head)
        est.estimate(input(0))!!
        head.pose = head(20.0)
        val record = est.estimate(input(frameNs))!!
        assertTrue("yaw ${record.pose.yawDeg} should be inside (0, 20)", record.pose.yawDeg > 0.0 && record.pose.yawDeg < 20.0)
    }

    @Test
    fun signConfigFlipsTheModelAngles() {
        val config = PoseConfig(enabled = true, yawSign = -1.0, pitchSign = -1.0, rollSign = -1.0)
        val est = estimator(
            FakeDetector(listOf(face(320.0, 240.0))),
            FakeHead(head(10.0, 5.0, -3.0)),
            config,
        )
        val record = est.estimate(input(0))!!
        assertEquals(-10.0, record.pose.yawDeg, 1e-6)
        assertEquals(-5.0, record.pose.pitchDeg, 1e-6)
        assertEquals(3.0, record.pose.rollDeg, 1e-6)
    }

    @Test
    fun missingLumaOrFaceReturnsNull() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head()))
        assertNull(est.estimate(PoseInput(0, 128.0, null)))
        assertEquals(0, detector.calls)

        detector.faces = emptyList()
        assertNull(est.estimate(input(0)))
    }

    @Test
    fun smallAndOutOfRoiFacesAreRejected() {
        val detector = FakeDetector(listOf(face(320.0, 240.0, width = 10.0)))
        val est = estimator(detector, FakeHead(head()))
        assertNull(est.estimate(input(0)))

        detector.faces = listOf(face(60.0, 240.0))
        assertNull(est.estimate(input(frameNs)))

        // The ROI expanded by 0.25 covers x in [0.2, 0.8] * 640 = [128, 512].
        detector.faces = listOf(face(127.0, 240.0))
        assertNull(est.estimate(input(2 * frameNs)))
        detector.faces = listOf(face(129.0, 240.0))
        assertNotNull(est.estimate(input(3 * frameNs)))
    }

    @Test
    fun detectorAndHeadFailuresReturnNullAndAreRecorded() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val head = FakeHead(head())
        val est = estimator(detector, head)
        detector.failure = RuntimeException("detector boom")
        assertNull(est.estimate(input(0)))
        assertEquals("detector boom", est.lastError!!.message)

        detector.failure = null
        head.failure = IllegalStateException("head boom")
        assertNull(est.estimate(input(frameNs)))
        assertEquals("head boom", est.lastError!!.message)

        head.failure = null
        head.pose = null
        assertNull(est.estimate(input(2 * frameNs)))
    }

    @Test
    fun highestScoringCandidateWins() {
        val detector = FakeDetector(
            listOf(face(300.0, 240.0, score = 0.7), face(340.0, 240.0, score = 0.95)),
        )
        val est = estimator(detector, FakeHead(head()))
        val record = est.estimate(input(0))!!
        assertEquals(0.95 * 0.5, record.confidence, 1e-12)
        // The accepted face defines the neutral, so it is the stronger one at (340, 240).
        assertEquals(0.0, record.pose.xCm, 0.0)
    }

    @Test
    fun recenterForgetsNeutralAndFilter() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head()), fast)
        est.estimate(input(0))!!
        detector.faces = listOf(face(330.0, 240.0))
        assertEquals(-1.5, est.estimate(input(frameNs))!!.pose.xCm, 0.02)

        est.recenter()
        assertEquals(0.0, est.estimate(input(2 * frameNs))!!.pose.xCm, 1e-9)
        detector.faces = listOf(face(340.0, 240.0))
        assertEquals(-1.5, est.estimate(input(3 * frameNs))!!.pose.xCm, 0.02)
    }

    @Test
    fun reacquisitionGapResetsNeutralAndFilter() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head(5.0)), fast)
        est.estimate(input(0))!!
        detector.faces = listOf(face(330.0, 240.0))
        assertEquals(-1.5, est.estimate(input(frameNs))!!.pose.xCm, 0.02)

        // More than 0.5 s later the head may have moved: the new face is the neutral.
        detector.faces = listOf(face(400.0, 240.0))
        assertEquals(0.0, est.estimate(input(2_000_000_000L))!!.pose.xCm, 0.0)

        // A gap below the threshold does not reset, so the move is still relative.
        val est2 = estimator(detector, FakeHead(head()), fast)
        detector.faces = listOf(face(320.0, 240.0))
        est2.estimate(input(0))!!
        detector.faces = listOf(face(330.0, 240.0))
        assertEquals(-1.5, est2.estimate(input(400_000_000L))!!.pose.xCm, 0.02)
    }

    @Test
    fun closeIsIdempotentAndReleasesBothModelsExactlyOnce() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val head = FakeHead(head())
        val est = estimator(detector, head)
        assertNotNull(est.estimate(input(0)))
        est.close()
        est.close()
        assertTrue("detector not closed", detector.closed)
        assertTrue("head not closed", head.closed)
        assertEquals("detector closed more than once", 1, detector.closeCalls)
        assertEquals("head closed more than once", 1, head.closeCalls)
    }

    @Test
    fun estimateAfterCloseReturnsNullWithoutRunningTheModels() {
        val detector = FakeDetector(listOf(face(320.0, 240.0)))
        val head = FakeHead(head())
        val est = estimator(detector, head)
        est.close()
        assertNull(est.estimate(input(0)))
        assertEquals("detector must not run after close", 0, detector.calls)
    }

    @Test
    fun closeWaitsForTheInFlightEstimateBeforeReleasingTheModels() {
        val detector = BlockingDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head()))
        val pool = Executors.newFixedThreadPool(2)
        try {
            val result = pool.submit(Callable { est.estimate(input(0)) })
            assertTrue("detector did not start", detector.entered.await(2, TimeUnit.SECONDS))
            val closing = pool.submit(Runnable { est.close() })

            val finishedEarly = try {
                closing.get(200, TimeUnit.MILLISECONDS)
                true
            } catch (_: TimeoutException) {
                false
            }
            assertFalse("close() must wait for the in-flight estimate", finishedEarly)
            assertFalse("detector must not close under a running estimate", detector.closed)

            detector.release.countDown()
            assertNotNull("the admitted estimate completes normally", result.get(2, TimeUnit.SECONDS))
            closing.get(2, TimeUnit.SECONDS)
            assertTrue(detector.closed)
            assertNull("no model work after close", est.estimate(input(frameNs)))
        } finally {
            detector.release.countDown()
            pool.shutdownNow()
        }
    }

    @Test
    fun recenterWaitsForTheInFlightEstimateInsteadOfResettingUnderIt() {
        val detector = BlockingDetector(listOf(face(320.0, 240.0)))
        val est = estimator(detector, FakeHead(head()), fast)
        val pool = Executors.newFixedThreadPool(2)
        try {
            val result = pool.submit(Callable { est.estimate(input(0)) })
            assertTrue("detector did not start", detector.entered.await(2, TimeUnit.SECONDS))
            val recentering = pool.submit(Runnable { est.recenter() })

            val finishedEarly = try {
                recentering.get(200, TimeUnit.MILLISECONDS)
                true
            } catch (_: TimeoutException) {
                false
            }
            assertFalse("recenter() must wait for the in-flight estimate", finishedEarly)

            detector.release.countDown()
            assertNotNull(result.get(2, TimeUnit.SECONDS))
            recentering.get(2, TimeUnit.SECONDS)
            // The reset happened after that sample, so the next face centre is the neutral.
            detector.faces = listOf(face(330.0, 240.0))
            assertEquals(0.0, est.estimate(input(frameNs))!!.pose.xCm, 1e-9)
        } finally {
            detector.release.countDown()
            pool.shutdownNow()
        }
    }

    @Test
    fun focalLengthMatchesTheFieldOfView() {
        // 320 / tan(30 deg)
        assertEquals(554.2562584220408, ModelPoseEstimator.focalPx(640, 60.0), 1e-9)
        assertEquals(0.0, ModelPoseEstimator.focalPx(0, 60.0), 0.0)
    }

    // ------------------------------------------------------------------ factory

    @Test
    fun disabledPoseConfigReturnsIdentityWithoutOpeningModels() {
        val estimator = PoseEstimatorFactory.build(
            config = PoseConfig(),
            openModel = { error("must not open a model when pose is disabled") },
        )
        assertTrue(estimator is IdentityPoseEstimator)
    }

    @Test
    fun missingModelAssetFallsBackToIdentity() {
        val messages = ArrayList<String>()
        val estimator = PoseEstimatorFactory.build(
            config = PoseConfig(enabled = true),
            openModel = { throw FileNotFoundException("no such asset") },
            onFallback = { messages.add(it) },
        )
        assertTrue(estimator is IdentityPoseEstimator)
        assertEquals(1, messages.size)
        assertTrue(messages[0], messages[0].contains("FileNotFoundException"))
        assertTrue(messages[0], messages[0].contains("no such asset"))
    }

    @Test
    fun missingRuntimeFallsBackToIdentity() {
        val messages = ArrayList<String>()
        val estimator = PoseEstimatorFactory.build(
            config = PoseConfig(enabled = true),
            openModel = { ByteArray(8) },
            runnerFactory = { throw ModelUnavailableException("no ONNX Runtime") },
            onFallback = { messages.add(it) },
        )
        assertTrue(estimator is IdentityPoseEstimator)
        assertTrue(messages.single(), messages.single().contains("ModelUnavailableException"))
    }

    @Test
    fun firstRunnerIsClosedWhenTheSecondFails() {
        var firstClosed = false
        val first = object : ModelRunner {
            override val inputNames = listOf("input")
            override val outputNames = emptyList<String>()
            override fun run(inputName: String, input: FloatTensor) = emptyMap<String, FloatTensor>()
            override fun close() {
                firstClosed = true
            }
        }
        var calls = 0
        val estimator = PoseEstimatorFactory.build(
            config = PoseConfig(enabled = true),
            openModel = { ByteArray(4) },
            runnerFactory = {
                calls++
                if (calls == 1) first else throw ModelUnavailableException("second model failed")
            },
        )
        assertTrue(estimator is IdentityPoseEstimator)
        assertTrue("the already-open detector runner must be closed", firstClosed)
    }

    @Test
    fun factoryBuildsTheWholePipelineWithASyntheticRuntime() {
        val runners = ArrayList<SyntheticPoseRunner>()
        val estimator = PoseEstimatorFactory.build(
            config = PoseConfig(enabled = true),
            openModel = { ByteArray(8) },
            runnerFactory = { SyntheticPoseRunner().also { runners.add(it) } },
        )
        assertTrue(estimator is ModelPoseEstimator)
        assertEquals(2, runners.size)
        assertTrue(estimator.needsLuma)

        val record = estimator.estimate(input(0))
        assertNotNull(record)
        assertEquals(0.0, record!!.pose.yawDeg, 1e-6)
        assertEquals(0.0, record.pose.xCm, 0.0)
        assertEquals(0.0, record.pose.yCm, 0.0)
        assertEquals(0.0, record.pose.zCm, 0.0)
        // Detection score 0.9 * HFHPE confidence mean(20/(20+10)) = 0.6.
        assertEquals(0.6, record.confidence, 1e-6)

        (estimator as ModelPoseEstimator).close()
        assertTrue(runners.all { it.closed })
    }

    /**
     * A stand-in for the two ONNX graphs: a 320 px input decodes to one centred face (YuNet
     * contract), a 128 px input decodes to a zero rotation (HFHPE contract).
     */
    private class SyntheticPoseRunner : ModelRunner {
        override val inputNames: List<String> = listOf("input")
        override val outputNames: List<String> =
            listOf("cls_8", "obj_8", "bbox_8", "kps_8", "cls_16", "obj_16", "bbox_16", "kps_16",
                "cls_32", "obj_32", "bbox_32", "kps_32", "cos_sin", "kappa")
        var closed = false

        override fun run(inputName: String, input: FloatTensor): Map<String, FloatTensor> {
            val side = input.shape[2]
            return if (side == 320L) yuNetOutputs() else hfhpeOutputs()
        }

        private fun yuNetOutputs(): Map<String, FloatTensor> {
            val arrays = LinkedHashMap<String, FloatArray>()
            for (stride in YuNetPostprocess.STRIDES) {
                val cells = (320 / stride) * (320 / stride)
                arrays["cls_$stride"] = FloatArray(cells)
                arrays["obj_$stride"] = FloatArray(cells)
                arrays["bbox_$stride"] = FloatArray(cells * 4)
                arrays["kps_$stride"] = FloatArray(cells * 10)
            }
            // Stride 32, cell (row 4, col 4), offset 1.0: model (160, 160), 50x50.
            val cols = 320 / 32
            val index = 4 * cols + 4
            arrays["cls_32"]!![index] = 0.81f
            arrays["obj_32"]!![index] = 1f
            val logSide = ln(50.0 / 32.0).toFloat()
            arrays["bbox_32"]!![index * 4] = 1f
            arrays["bbox_32"]!![index * 4 + 1] = 1f
            arrays["bbox_32"]!![index * 4 + 2] = logSide
            arrays["bbox_32"]!![index * 4 + 3] = logSide
            return arrays.mapValues { (_, data) ->
                FloatTensor(longArrayOf(1, data.size.toLong()), data)
            }
        }

        private fun hfhpeOutputs(): Map<String, FloatTensor> = mapOf(
            "cos_sin" to FloatTensor(
                longArrayOf(1, 6),
                floatArrayOf(1f, 0f, 1f, 0f, 1f, 0f),
            ),
            "kappa" to FloatTensor(longArrayOf(1, 3), floatArrayOf(20f, 20f, 20f)),
        )

        override fun close() {
            closed = true
        }
    }
}
