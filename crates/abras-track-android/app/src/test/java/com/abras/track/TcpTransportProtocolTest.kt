package com.abras.track

import com.abras.track.core.Endpoint
import com.abras.track.core.FrameCodec
import com.abras.track.core.Pose
import com.abras.track.core.PoseRecord
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/**
 * Wire conformance between [TcpTransport] (the phone, TCP client) and the host receiver in
 * `crates/abras-core/src/tracking.rs` (`TrackingReceiver::poll_tcp` + `parse_sample`).
 *
 * Direction: the phone writes pose frames; the host only reads them. A record is one version
 * byte plus a payload:
 *
 * - `0x01` + 48 bytes: six little-endian f64 in OpenTrack order, `x, y, z` (cm) then
 *   `yaw, pitch, roll` (deg).
 * - `0x02` + 56 bytes: the same 48 bytes followed by one little-endian f64 confidence.
 *
 * There is no quaternion and no timestamp on the wire: the host converts the Euler angles to
 * its internal SO(3) state and stamps each accepted sample with the caller's monotonic
 * nanoseconds (`update_sample(sample, now_ns)`).
 *
 * [HostFramer] mirrors the host parser and its fixed-buffer state machine line for line: an
 * unknown version byte rejects and clears the stream, a partial frame stays buffered until
 * the rest arrives, a short/oversized payload is rejected, values must be finite and
 * plausible (`|x| <= 1e6`, non-zero `|x| >= 1e-9`), and a v2 confidence must be finite and
 * inside `[0, 1]`. The Rust side's own `tcp_receiver_reads_both_frame_versions` test drives
 * the same bytes through the real parser.
 */
class TcpTransportProtocolTest {

    private val pose = Pose(11.0, -22.0, 33.5, 1.25, -0.5, 2.75)
    private val poseB = Pose(1.5, -2.25, 300.0, 10.0, -20.0, 45.5)
    private val poseC = Pose(-4.0, 5.0, 6.0, -1.0, 2.0, -3.0)

    @Test
    fun tcpTransportSendsTheVersion1FrameTheHostParses() {
        withHost { host ->
            val transport = TcpTransport(Endpoint("127.0.0.1", host.port))
            try {
                // CaptureActivity's path: FrameCodec.encode(record, reportConfidence=false).
                assertTrue(transport.send(FrameCodec.encode(PoseRecord(pose, 1.0), false)))
                host.accept().use { client ->
                    val frame = client.getInputStream()
                        .readExactly(1 + FrameCodec.POSE_BYTES)
                    assertEquals(FrameCodec.VERSION_POSE, frame[0].toInt() and 0xFF)

                    val framer = HostFramer()
                    framer.feed(frame)
                    assertEquals(1, framer.accepted)
                    assertEquals(0, framer.rejected)
                    assertEquals(0, framer.pending)
                    val sample = framer.samples.single()
                    assertPoseEquals(pose, sample.values)
                    assertEquals(1.0, sample.confidence, 0.0)
                }
            } finally {
                transport.close()
            }
        }
    }

    @Test
    fun tcpTransportSendsTheVersion2FrameWithConfidence() {
        withHost { host ->
            val transport = TcpTransport(Endpoint("127.0.0.1", host.port))
            try {
                assertTrue(transport.send(FrameCodec.encode(PoseRecord(pose, 0.875), true)))
                host.accept().use { client ->
                    val frame = client.getInputStream()
                        .readExactly(1 + FrameCodec.CONFIDENCE_BYTES)
                    assertEquals(FrameCodec.VERSION_POSE_CONFIDENCE, frame[0].toInt() and 0xFF)
                    // The 48-byte payload stays byte-identical to the v1 record.
                    assertArrayEquals(
                        FrameCodec.encodePose(pose).copyOfRange(1, 1 + FrameCodec.POSE_BYTES),
                        frame.copyOfRange(1, 1 + FrameCodec.POSE_BYTES),
                    )

                    val framer = HostFramer()
                    framer.feed(frame)
                    assertEquals(1, framer.accepted)
                    assertEquals(0, framer.rejected)
                    val sample = framer.samples.single()
                    assertPoseEquals(pose, sample.values)
                    assertEquals(0.875, sample.confidence, 0.0)
                }
            } finally {
                transport.close()
            }
        }
    }

    @Test
    fun oneConnectionCarriesBackToBackRecordsInArrivalOrder() {
        withHost { host ->
            val transport = TcpTransport(Endpoint("127.0.0.1", host.port))
            try {
                val frames = listOf(
                    FrameCodec.encode(PoseRecord(pose, 1.0), false),
                    FrameCodec.encode(PoseRecord(poseB, 0.5), true),
                    FrameCodec.encode(PoseRecord(poseC, 1.0), false),
                )
                frames.forEach { assertTrue(transport.send(it)) }

                host.accept().use { client ->
                    val burst = client.getInputStream()
                        .readExactly(frames.sumOf { it.size })
                    val framer = HostFramer()
                    framer.feed(burst)
                    assertEquals(3, framer.accepted)
                    assertEquals(0, framer.rejected)
                    assertEquals(0, framer.pending)
                    assertEquals(listOf(11.0, 1.5, -4.0), framer.samples.map { it.values[0] })
                    assertEquals(
                        listOf(1.0, 0.5, 1.0),
                        framer.samples.map { it.confidence },
                    )
                }
            } finally {
                transport.close()
            }
        }
    }

    @Test
    fun partialTailIsRetainedUntilTheRestArrives() {
        // tracking.rs: `if self.frame_len < total { break }` — a mid-frame read is not a
        // rejection and must not be parsed early.
        val frame = FrameCodec.encode(PoseRecord(pose, 0.25), true)
        val framer = HostFramer()
        framer.feed(frame.copyOfRange(0, 20))
        assertEquals(0, framer.accepted)
        assertEquals(0, framer.rejected)
        assertEquals(20, framer.pending)

        framer.feed(frame.copyOfRange(20, frame.size))
        assertEquals(1, framer.accepted)
        assertEquals(0, framer.rejected)
        assertEquals(0, framer.pending)
        assertEquals(0.25, framer.samples.single().confidence, 0.0)
    }

    @Test
    fun unknownVersionByteRejectsAndClearsTheStream() {
        val framer = HostFramer()
        // Garbage version, then a perfectly valid frame in the same read: the host cannot
        // resynchronize, so it drops the buffered bytes and counts one rejection.
        framer.feed(byteArrayOf(0x03) + FrameCodec.encode(PoseRecord(pose, 1.0), false))
        assertEquals(0, framer.accepted)
        assertEquals(1, framer.rejected)
        assertEquals(0, framer.pending)
    }

    @Test
    fun nonFinitePayloadIsRejected() {
        val framer = HostFramer()
        framer.feed(version1(doubleArrayOf(1.0, 2.0, 3.0, Double.NaN, 0.0, 0.0)))
        framer.feed(version1(doubleArrayOf(Double.POSITIVE_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0)))
        framer.feed(version1(doubleArrayOf(0.0, 0.0, 0.0, 0.0, Double.NEGATIVE_INFINITY, 0.0)))
        assertEquals(0, framer.accepted)
        assertEquals(3, framer.rejected)
    }

    @Test
    fun implausibleMagnitudesAreRejectedAndZeroIsAccepted() {
        val framer = HostFramer()
        // Translation limit 1e6 cm (10 km), rotation limit 1e6 deg.
        framer.feed(version1(doubleArrayOf(1.0e7, 0.0, 0.0, 0.0, 0.0, 0.0)))
        framer.feed(version1(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 1.0e7, 0.0)))
        // A non-zero value below 1e-9 is where an ordinary big-endian packet lands.
        framer.feed(version1(doubleArrayOf(1.0e-12, 0.0, 0.0, 0.0, 0.0, 0.0)))
        assertEquals(0, framer.accepted)
        assertEquals(3, framer.rejected)

        // Exact zero is legitimate (a centred, level head).
        framer.feed(version1(DoubleArray(6)))
        assertEquals(1, framer.accepted)
        assertEquals(3, framer.rejected)
    }

    @Test
    fun confidenceMustBeFiniteAndInsideTheUnitInterval() {
        val framer = HostFramer()
        framer.feed(version2(pose, 0.0)) // inclusive lower bound
        framer.feed(version2(pose, 1.0)) // inclusive upper bound
        framer.feed(version2(pose, 1.0000001))
        framer.feed(version2(pose, -0.001))
        framer.feed(version2(pose, Double.NaN))
        assertEquals(2, framer.accepted)
        assertEquals(3, framer.rejected)
    }

    @Test
    fun wrongPayloadLengthIsRejectedByTheHostParser() {
        val parser = HostFramer()
        assertNull(parser.parseSample(ByteArray(0)))
        assertNull(parser.parseSample(ByteArray(47)))
        assertNull(parser.parseSample(ByteArray(49)))
        assertNull(parser.parseSample(ByteArray(55)))
        assertEquals(6, parser.parseSample(ByteArray(48))!!.values.size)
        assertNotNull(parser.parseSample(ByteArray(56)))
    }

    @Test
    fun truncatedFrameAtConnectionCloseIsDiscardedNotCountedAsRejected() {
        // tracking.rs: EOF sets frame_len = 0 without note_rejected; the tail is dropped.
        val frame = FrameCodec.encode(PoseRecord(pose, 1.0), false)
        val framer = HostFramer()
        framer.feed(frame.copyOf(10))
        assertEquals(10, framer.pending)
        framer.discardPartialTailAtEof()
        assertEquals(0, framer.pending)
        assertEquals(0, framer.accepted)
        assertEquals(0, framer.rejected)
    }

    // ------------------------------------------------------------------ helpers

    private inline fun withHost(block: (FakeHost) -> Unit) {
        FakeHost().use(block)
    }

    private fun assertPoseEquals(expected: Pose, actual: DoubleArray) {
        assertEquals(6, actual.size)
        assertEquals(expected.xCm, actual[0], 0.0)
        assertEquals(expected.yCm, actual[1], 0.0)
        assertEquals(expected.zCm, actual[2], 0.0)
        assertEquals(expected.yawDeg, actual[3], 0.0)
        assertEquals(expected.pitchDeg, actual[4], 0.0)
        assertEquals(expected.rollDeg, actual[5], 0.0)
    }

    /** 48-byte OpenTrack payload, little-endian, in wire order. */
    private fun payload(values: DoubleArray): ByteArray {
        require(values.size == 6) { "an OpenTrack payload is six f64" }
        val buf = ByteBuffer.allocate(FrameCodec.POSE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach { buf.putDouble(it) }
        return buf.array()
    }

    private fun version1(values: DoubleArray): ByteArray =
        byteArrayOf(FrameCodec.VERSION_POSE.toByte()) + payload(values)

    private fun version2(pose: Pose, confidence: Double): ByteArray {
        val values = doubleArrayOf(
            pose.xCm, pose.yCm, pose.zCm, pose.yawDeg, pose.pitchDeg, pose.rollDeg,
        )
        val body = ByteBuffer.allocate(FrameCodec.CONFIDENCE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        body.put(payload(values))
        body.putDouble(confidence)
        return byteArrayOf(FrameCodec.VERSION_POSE_CONFIDENCE.toByte()) + body.array()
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

    /** One-shot TCP listener standing in for the host's `TrackingReceiver` TCP socket. */
    private class FakeHost : AutoCloseable {
        private val server = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))

        init {
            server.soTimeout = 5_000
        }

        val port: Int = server.localPort

        fun accept(): Socket = server.accept().also { it.soTimeout = 5_000 }

        override fun close() {
            server.close()
        }
    }

    /**
     * JVM mirror of `tracking.rs::poll_tcp`'s frame buffer plus `parse_sample`'s validation.
     * Not production code: it exists so the Kotlin encoder is checked against the host's
     * documented acceptance rules without a Rust toolchain in the Gradle test.
     */
    private class HostFramer {
        data class Sample(val values: DoubleArray, val confidence: Double)

        private var buffer = ByteArray(0)
        val samples = ArrayList<Sample>()

        var accepted = 0
            private set
        var rejected = 0
            private set

        val pending: Int get() = buffer.size

        fun feed(bytes: ByteArray) {
            buffer += bytes
            while (buffer.isNotEmpty()) {
                val payloadBytes = when (buffer[0].toInt() and 0xFF) {
                    VERSION_POSE -> POSE_BYTES
                    VERSION_POSE_CONFIDENCE -> CONFIDENCE_BYTES
                    else -> {
                        // Unknown version: the stream cannot be resynchronized.
                        rejected++
                        buffer = ByteArray(0)
                        return
                    }
                }
                val total = 1 + payloadBytes
                if (buffer.size < total) return // retain the partial tail
                val sample = parseSample(buffer.copyOfRange(1, total))
                if (sample == null) rejected++ else {
                    accepted++
                    samples.add(sample)
                }
                buffer = buffer.copyOfRange(total, buffer.size)
            }
        }

        /** EOF handling: `frame_len = 0`, and the partial tail is not a rejection. */
        fun discardPartialTailAtEof() {
            buffer = ByteArray(0)
        }

        fun parseSample(payload: ByteArray): Sample? {
            if (payload.size != POSE_BYTES && payload.size != CONFIDENCE_BYTES) return null
            val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
            val values = DoubleArray(6) { buf.double }
            if (values.any { !it.isFinite() }) return null
            for ((index, value) in values.withIndex()) {
                val limit = if (index < 3) MAX_TRANSLATION_CM else MAX_ROTATION_DEG
                if (value != 0.0 && abs(value) < MIN_NONZERO_MAGNITUDE) return null
                if (abs(value) > limit) return null
            }
            val confidence = if (payload.size == CONFIDENCE_BYTES) buf.double else 1.0
            if (!confidence.isFinite() || confidence < 0.0 || confidence > 1.0) return null
            return Sample(values, confidence)
        }

        private companion object {
            const val VERSION_POSE = 0x01
            const val VERSION_POSE_CONFIDENCE = 0x02
            const val POSE_BYTES = 48
            const val CONFIDENCE_BYTES = 56
            const val MIN_NONZERO_MAGNITUDE = 1.0e-9
            const val MAX_TRANSLATION_CM = 1.0e6
            const val MAX_ROTATION_DEG = 1.0e6
        }
    }
}
