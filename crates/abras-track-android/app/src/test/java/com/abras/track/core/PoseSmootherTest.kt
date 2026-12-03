package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class PoseSmootherTest {

    private val dt = 1.0 / 30.0

    @Test
    fun firstSampleIsPassthrough() {
        val smoother = PoseSmoother()
        val input = Pose(1.0, 2.0, 3.0, 10.0, 5.0, -3.0)
        val out = smoother.update(input, 1.0, dt)
        assertEquals(input.xCm, out.xCm, 0.0)
        assertEquals(input.yCm, out.yCm, 0.0)
        assertEquals(input.zCm, out.zCm, 0.0)
        // The orientation goes through the quaternion and back, so it round-trips to ~1e-12.
        assertEquals(input.yawDeg, out.yawDeg, 1e-9)
        assertEquals(input.pitchDeg, out.pitchDeg, 1e-9)
        assertEquals(input.rollDeg, out.rollDeg, 1e-9)
    }

    @Test
    fun constantPoseConvergesAndStays() {
        val smoother = PoseSmoother()
        val input = Pose(1.0, 2.0, 3.0, 20.0, -10.0, 15.0)
        var out = input
        repeat(200) { out = smoother.update(input, 1.0, dt) }
        assertEquals(1.0, out.xCm, 1e-9)
        assertEquals(2.0, out.yCm, 1e-9)
        assertEquals(3.0, out.zCm, 1e-9)
        assertEquals(20.0, out.yawDeg, 1e-6)
        assertEquals(-10.0, out.pitchDeg, 1e-6)
        assertEquals(15.0, out.rollDeg, 1e-6)
        assertEquals(0.0, smoother.lastAngularSpeedRadS, 1e-6)
    }

    @Test
    fun yawStepIsSmoothedNotJumped() {
        val smoother = PoseSmoother()
        smoother.update(Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, dt)
        val out = smoother.update(Pose(0.0, 0.0, 0.0, 20.0, 0.0, 0.0), 1.0, dt)
        assertTrue("yaw ${out.yawDeg} should be between 0 and 20", out.yawDeg > 0.0 && out.yawDeg < 20.0)
        assertTrue(smoother.lastCutoffHz > 0.0)
    }

    @Test
    fun wrapAcrossPlusMinus180StaysContinuous() {
        val smoother = PoseSmoother()
        smoother.update(Pose(0.0, 0.0, 0.0, 179.0, 0.0, 0.0), 1.0, dt)
        val out = smoother.update(Pose(0.0, 0.0, 0.0, -179.0, 0.0, 0.0), 1.0, dt)
        // A per-Euler filter would dive toward 0; the quaternion filter stays near the seam.
        assertTrue("yaw ${out.yawDeg} crossed the seam", abs(out.yawDeg) > 178.0)
    }

    @Test
    fun lowConfidenceTightensTheCutoff() {
        val confident = PoseSmoother()
        val unsure = PoseSmoother()
        confident.update(Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, dt)
        unsure.update(Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, dt)
        val confidentOut = confident.update(Pose(0.0, 0.0, 0.0, 20.0, 0.0, 0.0), 1.0, dt)
        val unsureOut = unsure.update(Pose(0.0, 0.0, 0.0, 20.0, 0.0, 0.0), 0.05, dt)
        assertTrue(
            "low confidence should move less: confident=${confidentOut.yawDeg} unsure=${unsureOut.yawDeg}",
            unsureOut.yawDeg < confidentOut.yawDeg,
        )
    }

    @Test
    fun resetMakesTheNextSampleAPassthrough() {
        val smoother = PoseSmoother()
        smoother.update(Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, dt)
        smoother.update(Pose(0.0, 0.0, 0.0, 40.0, 0.0, 0.0), 1.0, dt)
        smoother.reset()
        val out = smoother.update(Pose(0.0, 0.0, 0.0, 30.0, 0.0, 0.0), 1.0, dt)
        assertEquals(30.0, out.yawDeg, 1e-9)
    }

    @Test
    fun rejectsNonPositiveDt() {
        val smoother = PoseSmoother()
        assertThrows(IllegalArgumentException::class.java) {
            smoother.update(Pose.ZERO, 1.0, 0.0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            PoseSmoother(minCutoffHz = 0.0)
        }
    }
}
