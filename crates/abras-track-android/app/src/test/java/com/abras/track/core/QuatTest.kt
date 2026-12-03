package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sqrt

class QuatTest {

    @Test
    fun yaw90IsTheExpectedQuaternion() {
        val q = Quat.fromYawPitchRollDeg(90.0, 0.0, 0.0)
        val h = sqrt(0.5)
        assertEquals(h, q.w, 1e-12)
        assertEquals(0.0, q.x, 1e-12)
        assertEquals(0.0, q.y, 1e-12)
        assertEquals(h, q.z, 1e-12)
        assertEquals(1.0, q.norm(), 1e-12)
    }

    @Test
    fun eulerRoundTripsForTypicalAngles() {
        val cases = listOf(
            EulerDeg(10.0, 5.0, -3.0),
            EulerDeg(-170.0, -20.0, 60.0),
            EulerDeg(179.0, 30.0, 120.0),
            EulerDeg(0.0, 0.0, 0.0),
            EulerDeg(45.0, -45.0, 0.0),
        )
        for (case in cases) {
            val back = Quat.fromEuler(case).toEulerDeg()
            assertAngleEquals("yaw for $case", case.yawDeg, back.yawDeg)
            assertEquals("pitch for $case", case.pitchDeg, back.pitchDeg, 1e-9)
            assertAngleEquals("roll for $case", case.rollDeg, back.rollDeg)
        }
    }

    @Test
    fun compositionMatchesYawThenRoll() {
        val composed = Quat.fromYawPitchRollDeg(30.0, 0.0, 0.0) *
            Quat.fromYawPitchRollDeg(0.0, 0.0, 20.0)
        val direct = Quat.fromYawPitchRollDeg(30.0, 0.0, 20.0)
        assertTrue("composition differs by ${composed.angleTo(direct)} rad", composed.angleTo(direct) < 1e-12)
    }

    @Test
    fun expOfLogReturnsTheSameRotation() {
        val cases = listOf(
            Quat.fromYawPitchRollDeg(10.0, 5.0, -3.0),
            Quat.fromYawPitchRollDeg(-120.0, 40.0, 80.0),
            Quat.fromYawPitchRollDeg(179.0, -30.0, -170.0),
        )
        for (q in cases) {
            val back = Quat.exp(q.log())
            // q and -q are the same rotation, so compare geodesically.
            assertTrue("exp(log(q)) differs by ${back.angleTo(q)} rad", back.angleTo(q) < 1e-9)
        }
    }

    @Test
    fun angleToIsTheGeodesicAngle() {
        val identity = Quat.IDENTITY
        val yaw90 = Quat.fromYawPitchRollDeg(90.0, 0.0, 0.0)
        assertEquals(PI / 2.0, identity.angleTo(yaw90), 1e-12)
        val yaw180 = Quat.fromYawPitchRollDeg(180.0, 0.0, 0.0)
        assertEquals(PI, identity.angleTo(yaw180), 1e-12)
        // A 2 degree step across the +/-180 seam, not a 358 degree one.
        val plus179 = Quat.fromYawPitchRollDeg(179.0, 0.0, 0.0)
        val minus179 = Quat.fromYawPitchRollDeg(-179.0, 0.0, 0.0)
        assertEquals(Math.toRadians(2.0), plus179.angleTo(minus179), 1e-12)
    }

    @Test
    fun gimbalPitchAt90GaugesYawToZero() {
        val euler = Quat.fromYawPitchRollDeg(40.0, 90.0, 10.0).toEulerDeg()
        assertEquals(0.0, euler.yawDeg, 0.0)
        assertEquals(90.0, abs(euler.pitchDeg), 1e-9)
    }

    @Test
    fun normalizationHandlesNonUnitAndZeroQuaternions() {
        assertEquals(Quat.IDENTITY, Quat(2.0, 0.0, 0.0, 0.0).normalized())
        assertEquals(Quat.IDENTITY, Quat(0.0, 0.0, 0.0, 0.0).normalized())
        assertEquals(Quat.IDENTITY, Quat.IDENTITY.normalized())
        val q = Quat(0.5, 0.5, 0.5, 0.5).normalized()
        assertEquals(1.0, q.norm(), 1e-12)
    }

    /** Angle difference in degrees on (-180, 180], so +179 and -179 compare as 2 degrees. */
    private fun assertAngleEquals(message: String, expected: Double, actual: Double) {
        val diff = ((expected - actual + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
        assertTrue("$message: expected $expected, got $actual (diff $diff)", abs(diff) < 1e-9)
    }
}
