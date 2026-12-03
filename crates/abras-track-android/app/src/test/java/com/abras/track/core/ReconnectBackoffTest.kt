package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/**
 * The reconnect schedule contract: 250 ms, doubling, capped at 2 s, reset on success or on an
 * explicit stream stop. The relay/GUI lanes use the same 250 ms -> 2 s window, so a phone
 * that loses the `adb reverse` link recovers as fast as the host-side clients do.
 */
class ReconnectBackoffTest {

    @Test
    fun defaultScheduleStartsAt250MsDoublesAndCapsAtTwoSeconds() {
        val backoff = ReconnectBackoff()
        assertEquals(250_000_000L, backoff.nextDelayNs())
        assertEquals(500_000_000L, backoff.nextDelayNs())
        assertEquals(1_000_000_000L, backoff.nextDelayNs())
        assertEquals(2_000_000_000L, backoff.nextDelayNs())
        // The cap holds no matter how long the outage lasts.
        assertEquals(2_000_000_000L, backoff.nextDelayNs())
        assertEquals(2_000_000_000L, backoff.nextDelayNs())
    }

    @Test
    fun resetRestartsTheScheduleAtTheBaseDelay() {
        val backoff = ReconnectBackoff()
        repeat(4) { backoff.nextDelayNs() }
        assertEquals(ReconnectBackoff.DEFAULT_MAX_DELAY_NS, backoff.currentDelayNs)

        backoff.reset()
        assertEquals(ReconnectBackoff.DEFAULT_BASE_DELAY_NS, backoff.currentDelayNs)
        assertEquals(250_000_000L, backoff.nextDelayNs())
    }

    @Test
    fun aCustomCapBindsWithoutOverflow() {
        val backoff = ReconnectBackoff(baseDelayNs = 100_000_000L, maxDelayNs = 300_000_000L)
        assertEquals(100_000_000L, backoff.nextDelayNs())
        assertEquals(200_000_000L, backoff.nextDelayNs())
        assertEquals(300_000_000L, backoff.nextDelayNs())
        assertEquals(300_000_000L, backoff.nextDelayNs())
    }

    @Test
    fun invalidConfigurationsAreRejected() {
        assertThrows(IllegalArgumentException::class.java) {
            ReconnectBackoff(baseDelayNs = 0L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ReconnectBackoff(baseDelayNs = -1L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ReconnectBackoff(baseDelayNs = 2L, maxDelayNs = 1L)
        }
    }
}
