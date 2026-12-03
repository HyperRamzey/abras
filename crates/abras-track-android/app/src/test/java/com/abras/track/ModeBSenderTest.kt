package com.abras.track

import com.abras.track.core.Endpoint
import org.junit.Assert.assertEquals
import org.junit.Test
import java.net.InetAddress
import java.net.ServerSocket

/**
 * Queue accounting of [ModeBSender]. The two-record queue is private, but every record it
 * loses must be visible in [ModeBSender.droppedCount] - the value `CaptureActivity` prints
 * as `modeB drops`, and the contract in the class KDoc.
 */
class ModeBSenderTest {

    @Test
    fun offersUpToCapacityAreNotCountedAsDrops() {
        val sender = ModeBSender(Endpoint("127.0.0.1", 4242))
        sender.offer(byteArrayOf(1))
        sender.offer(byteArrayOf(2))
        assertEquals(0L, sender.droppedCount)
    }

    @Test
    fun anOfferIntoAFullQueueDropsTheOldestAndCountsIt() {
        val sender = ModeBSender(Endpoint("127.0.0.1", 4242))
        sender.offer(byteArrayOf(1))
        sender.offer(byteArrayOf(2))
        sender.offer(byteArrayOf(3))
        assertEquals("one overflow drop", 1L, sender.droppedCount)
        sender.offer(byteArrayOf(4))
        assertEquals("two overflow drops", 2L, sender.droppedCount)
    }

    @Test
    fun aRecordThatCannotBeSentIsCounted() {
        val sender = ModeBSender(Endpoint("127.0.0.1", freePort()), warn = {})
        try {
            sender.start()
            sender.offer(byteArrayOf(1))
            val deadline = System.nanoTime() + 2_000_000_000L
            while (sender.droppedCount == 0L && System.nanoTime() < deadline) {
                Thread.sleep(5)
            }
            assertEquals(1L, sender.droppedCount)
        } finally {
            sender.stop()
        }
    }

    /** A port with no listener: the sender's connect is refused, so the send fails. */
    private fun freePort(): Int =
        ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }
}
