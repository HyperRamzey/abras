package com.abras.track.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class FramingTest {

    private val pose = Pose(1.5, -2.25, 300.0, 10.0, -20.0, 45.5)

    @Test
    fun poseRecordIsOneVersionBytePlus48LittleEndianDoubles() {
        val bytes = FrameCodec.encodePose(pose)
        assertEquals(1 + FrameCodec.POSE_BYTES, bytes.size)
        assertEquals(49, bytes.size)
        assertEquals(0x01, bytes[0].toInt() and 0xFF)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.position(1)
        assertEquals(1.5, buf.double, 0.0)
        assertEquals(-2.25, buf.double, 0.0)
        assertEquals(300.0, buf.double, 0.0)
        assertEquals(10.0, buf.double, 0.0)
        assertEquals(-20.0, buf.double, 0.0)
        assertEquals(45.5, buf.double, 0.0)
    }

    @Test
    fun doublesAreLittleEndianOnTheWire() {
        // 1.0 as IEEE-754 double is 3F F0 00 00 00 00 00 00; little-endian reverses it.
        val bytes = FrameCodec.encodePose(Pose(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        val expected = byteArrayOf(
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0.toByte(), 0x3F,
        )
        assertArrayEquals(expected, bytes.copyOfRange(1, 9))
    }

    @Test
    fun confidenceRecordAppendsALittleEndianF64() {
        val bytes = FrameCodec.encodePose(pose, 0.875)
        assertEquals(1 + FrameCodec.CONFIDENCE_BYTES, bytes.size)
        assertEquals(57, bytes.size)
        assertEquals(0x02, bytes[0].toInt() and 0xFF)
        // The 48-byte payload is byte-identical to the plain record.
        assertArrayEquals(
            FrameCodec.encodePose(pose).copyOfRange(1, 49),
            bytes.copyOfRange(1, 49),
        )
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.position(49)
        assertEquals(0.875, buf.double, 0.0)
    }

    @Test
    fun encodeHonoursTheReportConfidenceFlag() {
        val record = PoseRecord(pose, 0.5)
        assertArrayEquals(FrameCodec.encodePose(pose), FrameCodec.encode(record, false))
        assertArrayEquals(FrameCodec.encodePose(pose, 0.5), FrameCodec.encode(record, true))
    }

    @Test
    fun decodeRoundTripsBothVersions() {
        val plain = FrameCodec.decode(FrameCodec.encodePose(pose))!!
        assertEquals(1, plain.version)
        assertEquals(pose, plain.record.pose)
        assertEquals(1.0, plain.record.confidence, 0.0)

        val withConfidence = FrameCodec.decode(FrameCodec.encodePose(pose, 0.875))!!
        assertEquals(2, withConfidence.version)
        assertEquals(pose, withConfidence.record.pose)
        assertEquals(0.875, withConfidence.record.confidence, 0.0)
    }

    @Test
    fun decodeRejectsMalformedFrames() {
        assertNull(FrameCodec.decode(ByteArray(0)))
        // Raw 48-byte payload without the version byte is not a TCP record.
        assertNull(FrameCodec.decode(FrameCodec.encodePose(pose).copyOf(48)))
        // Version 1 with an extra byte.
        assertNull(FrameCodec.decode(FrameCodec.encodePose(pose) + 0))
        // Unknown version.
        assertNull(FrameCodec.decode(byteArrayOf(0x03) + ByteArray(48)))
        // Version 2 truncated to a bare pose payload.
        assertNull(FrameCodec.decode(byteArrayOf(0x02) + ByteArray(48)))
        // Version 1 with a confidence-sized payload.
        assertNull(FrameCodec.decode(byteArrayOf(0x01) + ByteArray(56)))
    }

    @Test
    fun decodeAcceptsAnyConfidenceValue() {
        val decoded = FrameCodec.decode(FrameCodec.encodePose(pose, Double.NaN))!!
        assertTrue(decoded.record.confidence.isNaN())
    }
}
