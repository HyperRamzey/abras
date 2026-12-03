package com.abras.track.core

import kotlin.math.tan

/**
 * Phase 3 pose source: YuNet face detection -> HFHPE head pose -> 1-euro smoothing ->
 * OpenTrack six-DoF record.
 *
 * Frame flow:
 * 1. the detector runs on the whole luma frame (letterboxed into its input);
 * 2. the highest-scoring face whose center lies inside the profile ROI expanded by
 *    [PoseConfig.roiExpand] and whose box is at least [PoseConfig.minFacePx] wide is kept;
 * 3. HFHPE regresses yaw/pitch/roll and von Mises kappa from the face crop;
 * 4. translation is relative to the first accepted detection (the neutral pose), from the
 *    face-box width and the configured focal: `z = f * face_width_m / box_width_px`;
 *    `x` is the subject's right, `y` is up, `z` is toward the camera (OpenTrack signs);
 * 5. [PoseSmoother] filters the rotation in quaternion space and the translation per
 *    channel, with the sample's timestamp delta.
 *
 * Failure policy: a missing frame, no face, or a model error returns null (no record), so
 * the PC receiver's Active/Hold/Decay staging handles the gap; it does not emit a zero
 * pose. "Models absent" is a construction-time condition handled by
 * [PoseEstimatorFactory], which returns [IdentityPoseEstimator]. Re-acquisition after more
 * than [REACQUIRE_GAP_S] resets the filter and the neutral pose, because the head may have
 * moved while untracked.
 *
 * Threading: [estimate], [recenter] and [close] share one monitor. A close waits for an
 * in-flight estimate before releasing the runners, so the ORT sessions are never closed
 * under a running inference; recenter likewise cannot reset the filter under a sample.
 */
class ModelPoseEstimator(
    private val detector: FaceDetector,
    private val head: PoseHead,
    private val config: PoseConfig,
    private val roi: RoiConfig = RoiConfig(),
) : PoseEstimator {

    override val needsLuma: Boolean get() = true

    private val smoother = PoseSmoother(
        minCutoffHz = config.minCutoffHz,
        beta = config.beta,
        derivativeCutoffHz = config.derivativeCutoffHz,
    )
    private var lastTimestampNs: Long? = null
    private var neutral: Neutral? = null

    /** Last detector/head failure, for diagnostics; cleared by [recenter]. */
    var lastError: Throwable? = null
        private set

    /** Set by [close]; [estimate] refuses all work afterwards. */
    @Volatile
    private var closed = false

    private data class Neutral(
        val centerX: Double,
        val centerY: Double,
        val distanceM: Double,
    )

    override fun estimate(input: PoseInput): PoseRecord? = synchronized(this) {
        estimateLocked(input)
    }

    private fun estimateLocked(input: PoseInput): PoseRecord? {
        if (closed) return null
        val frame = input.luma ?: return null
        val faces = try {
            detector.detect(frame)
        } catch (e: Exception) {
            lastError = e
            return null
        }
        val face = selectFace(faces, frame) ?: return null
        val headPose = try {
            head.estimate(frame, face)
        } catch (e: Exception) {
            lastError = e
            return null
        } ?: return null

        val previousNs = lastTimestampNs
        var dtSeconds = if (previousNs == null) {
            NOMINAL_DT_S
        } else {
            (input.timestampNs - previousNs) / 1e9
        }
        if (!dtSeconds.isFinite() || dtSeconds <= 0.0) dtSeconds = MIN_DT_S
        if (dtSeconds > REACQUIRE_GAP_S) {
            // The head may have moved while untracked: start a fresh neutral and filter.
            smoother.reset()
            neutral = null
            dtSeconds = NOMINAL_DT_S
        }
        dtSeconds = dtSeconds.coerceIn(MIN_DT_S, MAX_DT_S)
        lastTimestampNs = input.timestampNs

        val focalPx = focalPx(frame.width, config.horizontalFovDeg)
        val distanceM = focalPx * config.faceWidthM / face.width
        val origin = neutral ?: Neutral(
            centerX = face.centerX,
            centerY = face.centerY,
            distanceM = distanceM,
        ).also { neutral = it }

        // Image x grows to the viewer's right = the subject's left, and image y grows down.
        // OpenTrack x is the subject's right and y is up; z is toward the camera (the face
        // box grows as the subject leans in, i.e. distance shrinks -> z becomes positive).
        val xCm = -((face.centerX - origin.centerX) * distanceM / focalPx) * 100.0
        val yCm = -((face.centerY - origin.centerY) * distanceM / focalPx) * 100.0
        val zCm = (origin.distanceM - distanceM) * 100.0

        val raw = Pose(
            xCm = xCm,
            yCm = yCm,
            zCm = zCm,
            yawDeg = config.yawSign * headPose.yawDeg,
            pitchDeg = config.pitchSign * headPose.pitchDeg,
            rollDeg = config.rollSign * headPose.rollDeg,
        )
        val confidence = (face.score * headPose.confidence).coerceIn(0.0, 1.0)
        return PoseRecord(smoother.update(raw, confidence, dtSeconds), confidence)
    }

    /** Forget the neutral pose and filter state (call when streaming starts). */
    @Synchronized
    fun recenter() {
        neutral = null
        lastTimestampNs = null
        smoother.reset()
        lastError = null
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        try {
            detector.close()
        } catch (_: Exception) {
        }
        try {
            head.close()
        } catch (_: Exception) {
        }
    }

    private fun selectFace(faces: List<FaceDetection>, frame: LumaFrame): FaceDetection? {
        if (faces.isEmpty()) return null
        val roiWidth = roi.right - roi.left
        val roiHeight = roi.bottom - roi.top
        val expand = config.roiExpand
        val left = (roi.left - expand * roiWidth).coerceIn(0.0, 1.0)
        val right = (roi.right + expand * roiWidth).coerceIn(0.0, 1.0)
        val top = (roi.top - expand * roiHeight).coerceIn(0.0, 1.0)
        val bottom = (roi.bottom + expand * roiHeight).coerceIn(0.0, 1.0)
        val candidates = faces.filter { face ->
            if (face.width < config.minFacePx) return@filter false
            val cx = face.centerX / frame.width
            val cy = face.centerY / frame.height
            cx in left..right && cy in top..bottom
        }
        return candidates.maxWithOrNull(
            compareBy<FaceDetection> { it.score }.thenBy { it.area },
        )
    }

    companion object {
        const val NOMINAL_DT_S: Double = 1.0 / 30.0
        const val MIN_DT_S: Double = 1.0e-3
        const val MAX_DT_S: Double = 0.25
        const val REACQUIRE_GAP_S: Double = 0.5

        /** Focal length in pixels for a horizontal field of view, at a given frame width. */
        fun focalPx(frameWidth: Int, horizontalFovDeg: Double): Double =
            (frameWidth / 2.0) / tan(Math.toRadians(horizontalFovDeg) / 2.0)
    }
}

/**
 * Builds the Phase 3 estimator or falls back to [IdentityPoseEstimator].
 *
 * The model bytes come from [openModel] (assets in the app, a byte array in tests), and the
 * inference runtime from [runnerFactory] (ONNX Runtime by reflection in the app). Any
 * missing asset, absent runtime, or invalid session is reported through [onFallback] and
 * yields the Phase 2 identity source, so the camera/AE/transport path always runs.
 */
object PoseEstimatorFactory {

    fun build(
        config: PoseConfig,
        openModel: (String) -> ByteArray,
        roi: RoiConfig = RoiConfig(),
        runnerFactory: (ByteArray) -> ModelRunner = { ReflectiveOrtModelRunner.fromBytes(it) },
        onFallback: (String) -> Unit = {},
    ): PoseEstimator {
        if (!config.enabled) return IdentityPoseEstimator()

        var detectorRunner: ModelRunner? = null
        var headRunner: ModelRunner? = null
        fun fallback(error: Throwable): PoseEstimator {
            try {
                detectorRunner?.close()
            } catch (_: Exception) {
            }
            try {
                headRunner?.close()
            } catch (_: Exception) {
            }
            onFallback("pose models unavailable (${error.javaClass.simpleName}: ${error.message})")
            return IdentityPoseEstimator()
        }

        return try {
            val detector = runnerFactory(openModel(config.detectorModel))
            detectorRunner = detector
            val pose = runnerFactory(openModel(config.poseModel))
            headRunner = pose
            ModelPoseEstimator(
                detector = YuNetDetector(
                    runner = detector,
                    config = YuNetConfig(
                        inputWidth = config.detectorInputPx,
                        inputHeight = config.detectorInputPx,
                        scoreThreshold = config.scoreThreshold,
                        nmsThreshold = config.nmsThreshold,
                    ),
                ),
                head = HfhpePoseHead(
                    runner = pose,
                    config = HfhpeConfig(
                        inputSize = config.poseInputPx,
                        headMargin = config.headMargin,
                    ),
                ),
                config = config,
                roi = roi,
            )
        } catch (e: Exception) {
            fallback(e)
        } catch (e: LinkageError) {
            fallback(e)
        }
    }
}
