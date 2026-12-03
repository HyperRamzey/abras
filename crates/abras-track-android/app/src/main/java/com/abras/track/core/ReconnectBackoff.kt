package com.abras.track.core

/**
 * Bounded exponential backoff for the phone's TCP client.
 *
 * The policy mirrors the host-side reconnection convention already used by the relay and the
 * GUI: the first failed connect schedules the next attempt 250 ms later, each further
 * consecutive failure doubles the wait, and the wait is capped at 2 s. A successful connect
 * calls [reset], so a later drop starts again at 250 ms instead of inheriting the old
 * schedule, and an explicit stream Stop/Start also resets it so a restart attempts
 * immediately.
 *
 * The sequence is deterministic (no jitter): the camera thread must never block, and a
 * deterministic schedule is what the JVM tests pin. [nextDelayNs] answers "how long to wait
 * after this failure?" and advances the schedule; the caller owns the clock.
 */
class ReconnectBackoff(
    val baseDelayNs: Long = DEFAULT_BASE_DELAY_NS,
    val maxDelayNs: Long = DEFAULT_MAX_DELAY_NS,
) {
    init {
        require(baseDelayNs > 0) { "base delay must be positive, got $baseDelayNs" }
        require(maxDelayNs >= baseDelayNs) {
            "max delay $maxDelayNs must be >= base delay $baseDelayNs"
        }
    }

    /** The wait [nextDelayNs] will return next; exposed for diagnostics. */
    var currentDelayNs: Long = baseDelayNs
        private set

    /**
     * Return the wait for the failure that just happened and advance the schedule.
     * The value is either [currentDelayNs] or capped at [maxDelayNs].
     */
    fun nextDelayNs(): Long {
        val delay = currentDelayNs
        currentDelayNs = if (delay > maxDelayNs / 2) maxDelayNs else delay * 2
        return delay
    }

    /** A connect succeeded or the stream was stopped: restart at [baseDelayNs]. */
    fun reset() {
        currentDelayNs = baseDelayNs
    }

    companion object {
        /** 250 ms: the relay/GUI reconnect convention's first retry. */
        const val DEFAULT_BASE_DELAY_NS: Long = 250_000_000L

        /** 2 s cap: live again within 2 s of the link returning. */
        const val DEFAULT_MAX_DELAY_NS: Long = 2_000_000_000L
    }
}
