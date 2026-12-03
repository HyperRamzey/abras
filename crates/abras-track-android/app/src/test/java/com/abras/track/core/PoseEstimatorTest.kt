package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Test

class PoseEstimatorTest {

    private class CloseCountingEstimator : PoseEstimator {
        var closes = 0

        override fun estimate(input: PoseInput): PoseRecord = PoseRecord(Pose.ZERO, 1.0)

        override fun close() {
            closes++
        }
    }

    @Test
    fun identityEstimatorEmitsTheZeroPoseAtFullConfidence() {
        val record = IdentityPoseEstimator().estimate(
            PoseInput(timestampNs = 123L, yMean = 80.0, faceRoi = null),
        )
        assertEquals(Pose.ZERO, record.pose)
        assertEquals(1.0, record.confidence, 0.0)
    }

    @Test
    fun onDestroyTeardownClosesTheEstimator() {
        val estimator = CloseCountingEstimator()
        PoseEstimatorLifecycle.onDestroy(estimator)
        assertEquals("onDestroy must release the estimator", 1, estimator.closes)
    }
}
