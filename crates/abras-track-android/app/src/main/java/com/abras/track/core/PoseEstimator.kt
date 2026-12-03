package com.abras.track.core

/**
 * Per-frame input for a pose estimator. [faceRoi] is null until the Phase 3 detector runs;
 * [luma] is the packed Y plane when the estimator needs pixels (the camera copies it only
 * when [PoseEstimator.needsLuma] or Mode B is on).
 */
data class PoseInput(
    val timestampNs: Long,
    val yMean: Double,
    val faceRoi: PixelRect?,
    val luma: LumaFrame? = null,
)

/**
 * Pose source boundary. Phase 2 ships [IdentityPoseEstimator] so the app runs end to end and
 * the transport can be validated; Phase 3 swaps in [ModelPoseEstimator] (YuNet + HFHPE +
 * 1-euro filter) without touching the camera, AE or transport code.
 */
interface PoseEstimator {
    /** True when [estimate] needs [PoseInput.luma]; the camera then copies the Y plane. */
    val needsLuma: Boolean get() = false

    fun estimate(input: PoseInput): PoseRecord?

    /**
     * Release model/runtime resources. The identity source inherits this no-op; the Phase 3
     * [ModelPoseEstimator] closes its two runners. Calls must be idempotent, and no model
     * work may run after close.
     */
    fun close() {}
}

/**
 * The Activity teardown path. `CaptureActivity.onDestroy` is not JVM-testable (the app has
 * no Robolectric dependency), so the close-on-destroy statement lives here, where a plain
 * unit test can prove the teardown releases the estimator.
 */
object PoseEstimatorLifecycle {
    fun onDestroy(estimator: PoseEstimator) {
        estimator.close()
    }
}

/** Stub/identity: always the zero pose at full confidence. */
class IdentityPoseEstimator : PoseEstimator {
    override fun estimate(input: PoseInput): PoseRecord = PoseRecord(Pose.ZERO, 1.0)
}
