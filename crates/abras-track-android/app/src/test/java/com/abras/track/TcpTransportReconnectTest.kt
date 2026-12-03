package com.abras.track

import com.abras.track.core.Endpoint
import com.abras.track.core.FrameCodec
import com.abras.track.core.ModeB
import com.abras.track.core.Pose
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Reconnect behavior of [TcpTransport] against a refused loopback port and a server that
 * appears on the schedule's first due retry. The clock is injected, so the tests pin the
 * exact 250 ms -> 2 s sequence without sleeping, and `connectionAttempts` separates a real
 * `Socket.connect` from a send that was merely gated by the backoff.
 *
 * A successful connect calls `ReconnectBackoff.reset()`. An explicit `close()` is terminal:
 * it aborts an in-flight write or connect and the instance never reconnects; Stop/Start
 * builds a new transport, whose first send attempts immediately.
 *
 * The write deadline is a no-progress deadline: it re-arms after each completed chunk, so a
 * slow but progressing link delivers a whole large record while a dead peer still aborts
 * within the timeout. An aborted record ends its connection with a strict prefix, never to be
 * continued on the next connection.
 */
class TcpTransportReconnectTest {

    private val frame = FrameCodec.encodePose(Pose.ZERO)
    private val loopback: InetAddress = InetAddress.getByName("127.0.0.1")

    @Test
    fun consecutiveFailuresFollowThe250MsTo2sSchedule() {
        val port = freePort()
        var now = 0L
        val warnings = ArrayList<String>()
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            nowNs = { now },
            warn = { message -> warnings.add(message) },
        )
        try {
            // Each entry is the instant of one real connect attempt: 0, then +250 ms, then
            // +500 ms, +1 s, +2 s, +2 s (capped).
            val attemptTimes = longArrayOf(
                0L,
                250_000_000L,
                750_000_000L,
                1_750_000_000L,
                3_750_000_000L,
                5_750_000_000L,
            )
            for ((index, at) in attemptTimes.withIndex()) {
                now = at
                assertFalse("send at $at ns", transport.send(frame))
                assertEquals("attempt at $at ns", index + 1L, transport.connectionAttempts)

                if (index + 1 < attemptTimes.size) {
                    // One nanosecond before the next gate: gated, not attempted.
                    now = attemptTimes[index + 1] - 1
                    assertFalse(transport.send(frame))
                    assertEquals(
                        "early attempt before ${attemptTimes[index + 1]} ns",
                        index + 1L,
                        transport.connectionAttempts,
                    )
                }
            }
            assertEquals(attemptTimes.size, warnings.size)
            assertTrue(warnings.first().startsWith("connect "))
            assertTrue(warnings.first().contains("failed"))
        } finally {
            transport.close()
        }
    }

    @Test
    fun aDueRetryConnectsAndDeliversTheFrame() {
        val port = freePort()
        var now = 0L
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            nowNs = { now },
            warn = {},
        )
        try {
            assertFalse(transport.send(frame)) // refused: attempt 1, next gate at 250 ms
            assertEquals(1, transport.connectionAttempts)

            now = 250_000_000L
            listeningServer(port).use { server ->
                assertTrue(transport.send(frame)) // attempt 2 succeeds
                assertEquals(2, transport.connectionAttempts)

                server.accept().use { client ->
                    client.soTimeout = 5_000
                    assertArrayEquals(
                        frame,
                        client.getInputStream().readExactly(frame.size),
                    )
                }
            }
        } finally {
            transport.close()
        }
    }

    @Test
    fun explicitCloseIsTerminalAndDoesNotReconnect() {
        val port = freePort()
        var now = 0L
        val transport = TcpTransport(Endpoint("127.0.0.1", port), nowNs = { now }, warn = {})
        try {
            assertFalse(transport.send(frame))
            assertEquals(1, transport.connectionAttempts)

            transport.close()
            // Well past every gate: a closed session must not come back.
            now = 10_000_000_000L
            assertFalse("a closed transport must not reconnect", transport.send(frame))
            assertEquals(1, transport.connectionAttempts)
        } finally {
            transport.close()
        }
    }

    @Test
    fun closeDoesNotWaitForAStalledWriteAndTerminatesIt() {
        val port = freePort()
        val server = smallBufferServer(port)
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            warn = {},
            writeTimeoutMs = 10_000L,
        )
        val writers = Executors.newSingleThreadExecutor()
        var client: Socket? = null
        try {
            val send = writers.submit<Boolean> { transport.send(ByteArray(8 * 1024 * 1024)) }
            client = server.accept()
            // Wait until the record starts arriving, then let the peer window fill.
            val deadline = System.nanoTime() + 2_000_000_000L
            while (client.getInputStream().available() == 0 && System.nanoTime() < deadline) {
                Thread.sleep(5)
            }
            Thread.sleep(200)

            // The old implementation held the transport monitor across the write, so this
            // get() timed out instead of returning; the 10 s write timeout keeps that
            // failure distinct from the watchdog path.
            val closers = Executors.newSingleThreadExecutor()
            try {
                closers.submit { transport.close() }.get(2, TimeUnit.SECONDS)
            } finally {
                closers.shutdownNow()
            }

            assertFalse(
                "close() must abort the stalled record",
                send.get(2, TimeUnit.SECONDS),
            )
        } finally {
            client?.close()
            server.close()
            writers.shutdownNow()
            transport.close()
        }
    }

    @Test
    fun aStalledWriteIsDroppedAfterTheWriteDeadline() {
        val port = freePort()
        val server = smallBufferServer(port)
        var now = 0L
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            nowNs = { now },
            warn = {},
            writeTimeoutMs = 200L,
        )
        var client: Socket? = null
        try {
            val startedNs = System.nanoTime()
            assertFalse(
                "a record whose write stalls must be dropped",
                transport.send(ByteArray(4 * 1024 * 1024)),
            )
            val elapsedMs = (System.nanoTime() - startedNs) / 1_000_000
            assertTrue("send blocked for $elapsedMs ms", elapsedMs < 4_000)
            assertEquals(1, transport.connectionAttempts)

            // The dropped write gates the next attempt like any other failure.
            client = server.accept()
            assertFalse(transport.send(frame))
            assertEquals(1, transport.connectionAttempts)

            // At the due instant the transport really tries again.
            now = 250_000_000L
            transport.send(frame)
            assertEquals(2, transport.connectionAttempts)
        } finally {
            client?.close()
            server.close()
            transport.close()
        }
    }

    @Test
    fun aWriteFailureDropsTheSocketAndGatesTheNextAttempt() {
        val port = freePort()
        var now = 0L
        val warnings = ArrayList<String>()
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            nowNs = { now },
            warn = { message -> warnings.add(message) },
        )
        val server = listeningServer(port)
        try {
            assertTrue("initial connect", transport.send(frame))
            assertEquals(1, transport.connectionAttempts)

            // Reset the peer: close the accepted socket with SO_LINGER 0, which sends RST.
            val client = server.accept()
            client.setSoLinger(true, 0)
            client.close()
            server.close()
            Thread.sleep(5) // let the RST reach the loopback socket

            // The first write after the RST may still land in the send buffer; a large
            // payload and a bounded retry make the failure deterministic.
            val large = ByteArray(64 * 1024)
            var writes = 0
            while (writes < 5 && warnings.none { it.startsWith("write to ") }) {
                transport.send(large)
                writes++
            }
            assertTrue(
                "expected a write failure, warnings=$warnings",
                warnings.any { it.startsWith("write to ") },
            )

            // The write failure dropped the socket and gated the next connect 250 ms out.
            val afterFailure = transport.connectionAttempts
            assertFalse(transport.send(frame))
            assertEquals(
                "a send inside the backoff window must not connect",
                afterFailure,
                transport.connectionAttempts,
            )

            // At the due instant a real connect is attempted; the listener is gone.
            now = 250_000_000L
            assertFalse(transport.send(frame))
            assertEquals(afterFailure + 1, transport.connectionAttempts)
        } finally {
            try {
                server.close()
            } catch (_: Exception) {
            }
            transport.close()
        }
    }

    @Test
    fun aSlowButProgressingLinkDeliversALargeModeBRecord() {
        // 1280x720 Mode B record = 20-byte header + 921,600-byte Y plane. The peer drains
        // 64 KiB every 100 ms (655 KiB/s), so the record needs about 1.4 s and outlives one
        // 1 s deadline. A single write armed for the whole record was cut off mid-record;
        // the no-progress deadline re-arms on each completed chunk instead.
        val port = freePort()
        val server = smallBufferServer(port)
        val record = modeBRecord(1280, 720, frameId = 1)
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            warn = {},
            writeTimeoutMs = 1_000L,
        )
        val pool = Executors.newFixedThreadPool(2)
        try {
            val drain = pool.submit<ByteArray> {
                server.accept().use { client ->
                    client.soTimeout = 20_000
                    drainAtRate(client.getInputStream(), record.size)
                }
            }
            val startedNs = System.nanoTime()
            val sent = pool.submit<Boolean> { transport.send(record) }
                .get(20, TimeUnit.SECONDS)
            val elapsedMs = (System.nanoTime() - startedNs) / 1_000_000
            val received = drain.get(20, TimeUnit.SECONDS)

            assertTrue(
                "a slow but progressing link must deliver the record instead of aborting " +
                    "mid-record (elapsed ${elapsedMs} ms, received " +
                    "${received.size}/${record.size} bytes)",
                sent,
            )
            assertTrue(
                "the fixture must outlast the 1 s deadline, measured ${elapsedMs} ms",
                elapsedMs > 1_100,
            )
            assertEquals(record.size, received.size)
            assertArrayEquals(record, received)
        } finally {
            transport.close()
            server.close()
            pool.shutdownNow()
        }
    }

    @Test
    fun anAbortedRecordLeavesAPrefixAndTheReconnectStartsWithACleanFrame() {
        // The host parser resynchronizes only at a connection boundary (tracking.rs discards a
        // partial tail at EOF). A record aborted by the deadline must therefore end its
        // connection with a strict prefix, and the first bytes of the next connection must be
        // the next record - never the aborted record's tail.
        val port = freePort()
        val server = smallBufferServer(port)
        var now = 0L
        val aborted = modeBRecord(1280, 720, frameId = 1)
        val next = modeBRecord(16, 16, frameId = 2)
        val transport = TcpTransport(
            Endpoint("127.0.0.1", port),
            nowNs = { now },
            warn = {},
            writeTimeoutMs = 300L,
        )
        val pool = Executors.newFixedThreadPool(2)
        try {
            val firstAccept = pool.submit<Socket> {
                server.accept().also { it.soTimeout = 5_000 }
            }
            val dropped = pool.submit<Boolean> { transport.send(aborted) }
                .get(10, TimeUnit.SECONDS)
            assertFalse("a record that makes no progress must be dropped", dropped)
            assertEquals(1, transport.connectionAttempts)

            val conn1 = firstAccept.get(5, TimeUnit.SECONDS)
            val prefix = readUntilEof(conn1.getInputStream())
            assertTrue(
                "conn-1 must receive the start of the aborted record",
                prefix.isNotEmpty(),
            )
            assertTrue(
                "conn-1 received ${prefix.size}/${aborted.size} bytes; a full record cannot " +
                    "pass a 4 KiB receive window before the 300 ms deadline",
                prefix.size < aborted.size,
            )
            assertArrayEquals(
                "the bytes before the abort must be a clean prefix of the record",
                aborted.copyOf(prefix.size),
                prefix,
            )

            // A dropped write gates the next attempt like any other failure: due at 250 ms.
            now = 250_000_000L
            val secondAccept = pool.submit<Socket> {
                server.accept().also { it.soTimeout = 5_000 }
            }
            assertTrue(
                "the record after the reconnect must be delivered",
                pool.submit<Boolean> { transport.send(next) }.get(10, TimeUnit.SECONDS),
            )
            assertEquals(2, transport.connectionAttempts)

            val conn2 = secondAccept.get(5, TimeUnit.SECONDS)
            val receivedFrame = conn2.getInputStream().readExactly(next.size)
            assertArrayEquals(next, receivedFrame)

            // Exactly one full frame: the header decodes, its declared payload matches the
            // bytes that arrived, and nothing follows on this connection.
            val header = requireNotNull(ModeB.decodeHeader(receivedFrame)) {
                "conn-2 must start with a Mode B header"
            }
            assertEquals(16, header.width)
            assertEquals(16, header.height)
            assertEquals(2, header.frameId)
            assertEquals(receivedFrame.size, ModeB.recordBytes(header))
            transport.close()
            assertEquals(
                "no bytes may follow the single record",
                -1,
                conn2.getInputStream().read(),
            )
        } finally {
            transport.close()
            server.close()
            pool.shutdownNow()
        }
    }

    // ------------------------------------------------------------------ helpers

    private fun freePort(): Int = ServerSocket(0, 1, loopback).use { it.localPort }

    private fun listeningServer(port: Int): ServerSocket = ServerSocket().apply {
        reuseAddress = true
        bind(InetSocketAddress(loopback, port), 1)
        soTimeout = 5_000
    }

    /**
     * A listener whose accepted sockets inherit a tiny receive buffer, so a large record
     * blocks the writer almost immediately instead of filling a loopback window.
     */
    private fun smallBufferServer(port: Int): ServerSocket = ServerSocket().apply {
        reuseAddress = true
        receiveBufferSize = 4096
        bind(InetSocketAddress(loopback, port), 1)
        soTimeout = 5_000
    }

    private fun InputStream.readExactly(count: Int): ByteArray {
        val out = ByteArray(count)
        var offset = 0
        while (offset < count) {
            val read = read(out, offset, count - offset)
            check(read >= 0) { "connection closed after $offset/$count bytes" }
            offset += read
        }
        return out
    }

    /** Drain a connection to EOF, returning every byte the peer delivered before it closed. */
    private fun readUntilEof(input: InputStream): ByteArray {
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(RATE_CHUNK_BYTES)
        while (true) {
            val read = input.read(buffer)
            if (read < 0) break
            out.write(buffer, 0, read)
        }
        return out.toByteArray()
    }

    /**
     * Read [expected] bytes at 64 KiB per 100 ms, like a healthy host on a slow link. Reads
     * return whatever the forced 4 KiB receive window holds, so the budget is a token bucket
     * over the total (`allowed = elapsed * rate`), not one sleep per read.
     */
    private fun drainAtRate(input: InputStream, expected: Int): ByteArray {
        val out = ByteArray(expected)
        var got = 0
        val startNs = System.nanoTime()
        while (got < expected) {
            val read = input.read(out, got, minOf(RATE_CHUNK_BYTES, expected - got))
            if (read < 0) break
            got += read
            val allowed = (System.nanoTime() - startNs) / 1e9 * RATE_BYTES_PER_SECOND
            if (got > allowed) {
                val sleepMs = ((got - allowed) / RATE_BYTES_PER_SECOND * 1_000.0).toLong() + 1
                Thread.sleep(sleepMs)
            }
        }
        return out.copyOf(got)
    }

    /** One deterministic Mode B record: 20-byte header plus a `width * height` Y plane. */
    private fun modeBRecord(width: Int, height: Int, frameId: Int): ByteArray {
        val plane = ByteArray(width * height) { index -> (index % 251).toByte() }
        return ModeB.encode(
            frameId = frameId,
            timestampNs = 1_000_000_000L + frameId,
            width = width,
            height = height,
            yPlane = plane,
        )
    }

    private companion object {
        /** 64 KiB per 100 ms: slow enough to outlast a 1 s deadline on a 1280x720 record. */
        const val RATE_CHUNK_BYTES = 64 * 1024
        const val RATE_BYTES_PER_SECOND = 655_360.0
    }
}
