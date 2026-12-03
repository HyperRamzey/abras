package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class AeControllerTest {

    @Test
    fun initialOutputIsTheMidpointOfTheInitialRow() {
        val out = AeController(AeConfig()).initialOutput()
        assertEquals(AeMode.DUSK, out.mode)
        assertEquals(0.5, out.level, 0.0)
        assertEquals(800, out.iso) // 200 * sqrt(16)
        assertEquals(10_954_451.0, out.exposureNs.toDouble(), 2.0) // 4 ms * sqrt(7.5)
        assertEquals(33_333_333L, out.frameDurationNs)
    }

    @Test
    fun oneFrameMovesOnlyAFractionOfTheDesiredStep() {
        val ae = AeController(AeConfig())
        val out = ae.update(100.0, 1.0 / 30.0)
        // y = 100 is inside the DUSK band and below its 110 target, so the level rises.
        val desiredStep = 0.5 * kotlin.math.ln(110.0 / 100.0)
        val alpha = 1.0 - kotlin.math.exp(-(1.0 / 30.0) / 0.5)
        assertEquals(0.5 + alpha * desiredStep, out.level, 1e-12)
        // A one-frame jump to the desired level would be >10x larger than what we allow here.
        assertTrue("level moved too far in one frame", out.level - 0.5 < desiredStep / 4.0)
    }

    @Test
    fun oneTimeConstantStepMovesAboutSixtyThreePercent() {
        val ae = AeController(AeConfig())
        val out = ae.update(100.0, 0.5) // dt == damping tau
        assertEquals(0.530123762, out.level, 1e-9)
    }

    @Test
    fun modeThresholdsUseHysteresis() {
        val c = AeConfig()
        // DUSK -> BRIGHT needs bright + h = 158.
        assertEquals(AeMode.DUSK, selectAeMode(c, 157.0, AeMode.DUSK))
        assertEquals(AeMode.BRIGHT, selectAeMode(c, 158.0, AeMode.DUSK))
        // BRIGHT stays BRIGHT down to bright - h = 142.
        assertEquals(AeMode.BRIGHT, selectAeMode(c, 142.0, AeMode.BRIGHT))
        assertEquals(AeMode.DUSK, selectAeMode(c, 141.0, AeMode.BRIGHT))
        // DUSK -> DARK needs dark - h = 52.
        assertEquals(AeMode.DUSK, selectAeMode(c, 53.0, AeMode.DUSK))
        assertEquals(AeMode.DARK, selectAeMode(c, 52.0, AeMode.DUSK))
        // DARK stays DARK up to dark + h = 68.
        assertEquals(AeMode.DARK, selectAeMode(c, 68.0, AeMode.DARK))
        assertEquals(AeMode.DUSK, selectAeMode(c, 69.0, AeMode.DARK))
        // Far thresholds jump rows directly.
        assertEquals(AeMode.DARK, selectAeMode(c, 52.0, AeMode.BRIGHT))
        assertEquals(AeMode.BRIGHT, selectAeMode(c, 158.0, AeMode.DARK))
    }

    @Test
    fun modeSwitchKeepsTheExposureFactorContinuous() {
        val ae = AeController(AeConfig(), initialMode = AeMode.BRIGHT, initialLevel = 0.8)
        val before = ae.initialOutput()
        val beforeFactor = before.iso.toDouble() * before.exposureNs.toDouble()
        val after = ae.update(100.0, 1.0 / 30.0) // DUSK band: BRIGHT exits below 142
        assertEquals(AeMode.DUSK, after.mode)
        val ratio = after.iso.toDouble() * after.exposureNs.toDouble() / beforeFactor
        // Without the carry this ratio is ~13.2: the same normalized level means a
        // completely different absolute exposure in another row.
        assertTrue("exposure factor jumped by x$ratio across the mode switch",
            ratio in 0.98..1.02)
    }

    @Test
    fun modeSwitchClampsWhenTheTargetRowCannotReachTheFactor() {
        val config = AeConfig()
        val ae = AeController(config, initialMode = AeMode.DUSK, initialLevel = 0.7)
        val after = ae.update(200.0, 1.0 / 30.0) // BRIGHT band
        assertEquals(AeMode.BRIGHT, after.mode)
        val maxBrightFactor = 800.0 * 8_000_000.0
        assertTrue("carried factor exceeds the row ceiling",
            after.iso.toDouble() * after.exposureNs.toDouble() <= maxBrightFactor * 1.02)
        assertTrue(after.level >= 0.9) // clamped to the top of the BRIGHT row
    }

    @Test
    fun darkSceneSaturatesAtTheRowMaximum() {
        val ae = AeController(AeConfig(), initialMode = AeMode.DARK, initialLevel = 0.0)
        var out = ae.initialOutput()
        repeat(600) { out = ae.update(20.0, 0.1) }
        assertEquals(AeMode.DARK, out.mode)
        assertEquals(1.0, out.level, 1e-9)
        assertEquals(12_800, out.iso)
        assertEquals(90_000_000L, out.exposureNs)
        assertEquals(100_000_000L, out.frameDurationNs) // 10 fps in the dark row
    }

    @Test
    fun brightSceneSaturatesAtTheRowMinimum() {
        val ae = AeController(AeConfig(), initialMode = AeMode.BRIGHT, initialLevel = 1.0)
        var out = ae.initialOutput()
        repeat(600) { out = ae.update(220.0, 1.0 / 30.0) }
        assertEquals(AeMode.BRIGHT, out.mode)
        assertEquals(0.0, out.level, 1e-9)
        assertEquals(100, out.iso)
        assertEquals(1_000_000L, out.exposureNs)
        assertEquals(33_333_333L, out.frameDurationNs)
    }

    @Test
    fun outputStaysInsideTheActiveRow() {
        val config = AeConfig()
        val ae = AeController(config)
        val out = ae.update(255.0, 1.0 / 30.0) // saturating bright frame
        assertEquals(AeMode.BRIGHT, out.mode)
        val row = config.bright
        assertTrue(out.iso in row.isoMin..row.isoMax)
        assertTrue(out.exposureNs in row.exposureMinNs..row.exposureCapNs())
        assertEquals(row.frameDurationNs, out.frameDurationNs)
    }

    @Test
    fun nonPositiveDtOrNonFiniteSeedIsRejected() {
        val ae = AeController(AeConfig())
        assertThrows(IllegalArgumentException::class.java) { ae.update(100.0, 0.0) }
        assertThrows(IllegalArgumentException::class.java) { ae.update(100.0, -0.1) }
        assertThrows(IllegalArgumentException::class.java) {
            AeController(AeConfig(), initialLevel = Double.NaN)
        }
    }
}
