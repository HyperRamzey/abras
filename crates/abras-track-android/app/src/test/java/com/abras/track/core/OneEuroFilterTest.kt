package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt

class OneEuroFilterTest {

    private val dt = 1.0 / 30.0

    @Test
    fun alphaMatchesTheCasiezFormula() {
        // 1 / (1 + tau/dt) with tau = 1/(2*pi*cutoff), cutoff 1 Hz, dt 1/30.
        assertEquals(0.17317071954915414, OneEuroFilter.alpha(1.0, dt), 1e-15)
        // Higher cutoff -> larger alpha (less smoothing).
        assertTrue(OneEuroFilter.alpha(2.0, dt) > OneEuroFilter.alpha(1.0, dt))
        // Longer step -> larger alpha.
        assertTrue(OneEuroFilter.alpha(1.0, 2 * dt) > OneEuroFilter.alpha(1.0, dt))
    }

    @Test
    fun firstSampleInitializesInsteadOfRampingFromZero() {
        val filter = OneEuroFilter(minCutoffHz = 0.5, beta = 0.0)
        assertEquals(42.0, filter.filter(42.0, dt), 0.0)
        assertEquals(0.0, filter.lastDerivative, 0.0)
        assertEquals(0.5, filter.lastCutoffHz, 1e-15)
    }

    @Test
    fun constantSignalStaysPut() {
        val filter = OneEuroFilter(minCutoffHz = 0.8, beta = 0.04)
        var out = 0.0
        repeat(60) { out = filter.filter(7.5, dt) }
        assertEquals(7.5, out, 1e-12)
        assertEquals(0.0, filter.lastDerivative, 1e-12)
        assertEquals(0.8, filter.lastCutoffHz, 1e-12)
    }

    @Test
    fun stepResponseIsMonotoneAndMatchesFirstOrderLowpass() {
        val filter = OneEuroFilter(minCutoffHz = 0.5, beta = 0.0)
        filter.filter(0.0, dt)
        val samples = DoubleArray(30) { filter.filter(1.0, dt) }
        for (i in 1 until samples.size) {
            assertTrue("not monotone at $i: ${samples[i - 1]} -> ${samples[i]}", samples[i] >= samples[i - 1])
        }
        // (1 - alpha)^30 with alpha(0.5 Hz, 1/30 s) = 0.09479305.
        val expected = 1.0 - Math.pow(1.0 - 0.09479305012366403, 30.0)
        assertEquals(expected, samples.last(), 1e-12)
        assertTrue(samples.last() < 1.0)
    }

    @Test
    fun betaSpeedsUpTheStepResponse() {
        val slow = OneEuroFilter(minCutoffHz = 0.5, beta = 0.0)
        val fast = OneEuroFilter(minCutoffHz = 0.5, beta = 1.0)
        slow.filter(0.0, dt)
        fast.filter(0.0, dt)
        var slowOut = 0.0
        var fastOut = 0.0
        repeat(5) {
            slowOut = slow.filter(1.0, dt)
            fastOut = fast.filter(1.0, dt)
        }
        assertTrue("beta did not speed up the step: slow=$slowOut fast=$fastOut", fastOut > slowOut)
        assertTrue(fast.lastCutoffHz > slow.lastCutoffHz)
    }

    @Test
    fun stationaryJitterIsReduced() {
        val filter = OneEuroFilter(minCutoffHz = 1.0, beta = 0.007)
        val input = DoubleArray(120) { 10.0 + if (it % 2 == 0) 1.0 else -1.0 }
        val output = DoubleArray(input.size)
        for (i in input.indices) output[i] = filter.filter(input[i], dt)
        val inputRms = rms(input.copyOfRange(10, input.size), 10.0)
        val outputRms = rms(output.copyOfRange(10, output.size), 10.0)
        assertTrue(
            "jitter not reduced: input=$inputRms output=$outputRms",
            outputRms < inputRms / 3.0,
        )
    }

    @Test
    fun speedAdaptiveCutoffShrinksTheRampLag() {
        val slow = OneEuroFilter(minCutoffHz = 0.8, beta = 0.0)
        val fast = OneEuroFilter(minCutoffHz = 0.8, beta = 0.5)
        val slopePerSample = 100.0 * dt // 100 units/s
        var slowOut = 0.0
        var fastOut = 0.0
        for (i in 0 until 120) {
            val value = i * slopePerSample
            slowOut = slow.filter(value, dt)
            fastOut = fast.filter(value, dt)
        }
        val raw = 119 * slopePerSample
        val slowLag = abs(raw - slowOut)
        val fastLag = abs(raw - fastOut)
        assertTrue("beta did not reduce ramp lag: slow=$slowLag fast=$fastLag", fastLag < slowLag)
        assertTrue(fast.lastCutoffHz > slow.lastCutoffHz)
    }

    @Test
    fun rejectsInvalidInputs() {
        assertThrows(IllegalArgumentException::class.java) {
            OneEuroFilter(minCutoffHz = 0.0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            OneEuroFilter(beta = -0.1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            OneEuroFilter(derivativeCutoffHz = 0.0)
        }
        val filter = OneEuroFilter()
        assertThrows(IllegalArgumentException::class.java) { filter.filter(1.0, 0.0) }
        assertThrows(IllegalArgumentException::class.java) { filter.filter(Double.NaN, dt) }
    }

    private fun rms(values: DoubleArray, mean: Double): Double {
        var sum = 0.0
        for (v in values) {
            val d = v - mean
            sum += d * d
        }
        return sqrt(sum / values.size)
    }
}
