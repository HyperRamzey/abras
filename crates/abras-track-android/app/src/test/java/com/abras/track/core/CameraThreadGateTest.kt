package com.abras.track.core

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class CameraThreadGateTest {

    @Test
    fun aSecondPipelineIsRefusedWhileTheOldThreadDrains() {
        val gate = CameraThreadGate()
        val release = CountDownLatch(1)
        val old = Thread { release.await(5, TimeUnit.SECONDS) }.apply { start() }
        try {
            assertTrue("the first session starts", gate.begin(old))
            assertTrue(gate.isDraining())

            assertFalse(
                "a restart must be refused while the old thread is alive",
                gate.begin(Thread.currentThread()),
            )
            assertTrue("the refused start must not replace the old thread", gate.current() === old)
        } finally {
            release.countDown()
            old.join(2_000)
        }

        gate.end(old)
        assertFalse("the gate clears once the old thread has exited", gate.isDraining())
        assertTrue("a new session starts after the drain", gate.begin(Thread.currentThread()))
    }

    @Test
    fun aDeadThreadDoesNotBlockTheNextStart() {
        val gate = CameraThreadGate()
        val dead = Thread { }.apply { start() }
        dead.join(2_000)

        assertTrue(gate.begin(dead))
        assertTrue("a dead thread must not refuse the next session", gate.begin(Thread.currentThread()))
    }

    @Test
    fun endFromAnotherThreadDoesNotClearALiveOrForeignThread() {
        val gate = CameraThreadGate()
        val release = CountDownLatch(1)
        val old = Thread { release.await(5, TimeUnit.SECONDS) }.apply { start() }
        try {
            assertTrue(gate.begin(old))
            gate.end(Thread.currentThread())
            assertTrue("a foreign end must not clear the slot", gate.current() === old)
            gate.end(old)
            assertTrue("an end for a live thread must not clear it", gate.current() === old)
        } finally {
            release.countDown()
            old.join(2_000)
        }
        gate.end(old)
        assertTrue(gate.current() == null)
    }
}
