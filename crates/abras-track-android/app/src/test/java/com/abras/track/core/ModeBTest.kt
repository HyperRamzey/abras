package com.abras.track.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ModeBTest {

    @Test
    fun headerIsTwentyLittleEndianBytes() {
        val w = 640
        val h = 480
        val frameId = 0x01020304
        val timestampNs = 0x0102030405060708L
        val y = ByteArray(w * h) { 7 }

        val record = ModeB.encode(frameId, timestampNs, w, h, y)
        assertEquals(ModeB.HEADER_BYTES + w * h, record.size)

        // magic 'A','B','M','B'
        assertEquals('A'.code.toByte(), record[0])
        assertEquals('B'.code.toByte(), record[1])
        assertEquals('M'.code.toByte(), record[2])
        assertEquals('B'.code.toByte(), record[3])

        // width 640 = 0x0280, height 480 = 0x01E0, little-endian.
        assertEquals(0x80.toByte(), record[4])
        assertEquals(0x02.toByte(), record[5])
        assertEquals(0xE0.toByte(), record[6])
        assertEquals(0x01.toByte(), record[7])

        // frame id 0x01020304 little-endian.
        assertEquals(0x04.toByte(), record[8])
        assertEquals(0x03.toByte(), record[9])
        assertEquals(0x02.toByte(), record[10])
        assertEquals(0x01.toByte(), record[11])

        // timestamp 0x0102030405060708 little-endian.
        val tsBytes = byteArrayOf(0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01)
        assertArrayEquals(tsBytes, record.copyOfRange(12, 20))

        assertArrayEquals(y, record.copyOfRange(ModeB.HEADER_BYTES, record.size))
    }

    @Test
    fun headerRoundTrips() {
        val w = 960
        val h = 720
        val record = ModeB.encode(99, 123_456_789L, w, h, ByteArray(w * h))
        val header = ModeB.decodeHeader(record)!!
        assertEquals(w, header.width)
        assertEquals(h, header.height)
        assertEquals(99, header.frameId)
        assertEquals(123_456_789L, header.timestampNs)
        assertEquals(w * h, header.frameBytes)
        assertEquals(ModeB.HEADER_BYTES + w * h, ModeB.recordBytes(header))
    }

    @Test
    fun decodeHeaderRejectsBadInput() {
        assertNull(ModeB.decodeHeader(ByteArray(19)))
        // Right length, wrong magic.
        assertNull(ModeB.decodeHeader(ByteArray(20)))
        // Right magic, zero width.
        val zeroWidth = byteArrayOf(
            'A'.code.toByte(), 'B'.code.toByte(), 'M'.code.toByte(), 'B'.code.toByte(),
            0, 0, 0xE0.toByte(), 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
        assertNull(ModeB.decodeHeader(zeroWidth))
    }

    /**
     * The release magic pins the exact bytes: `0x424D4241` = 'A','B','M','B'.
     * Sabotage `ABRAS_SABOTAGE_MODEB_OLD_MAGIC=1|true` restores the pre-rename
     * magic, so this test goes red.
     */
    @Test
    fun encodeWritesTheReleaseMagic() {
        val record = ModeB.encode(0, 0L, 1, 1, ByteArray(1))
        assertEquals(0x424D4241, ModeB.MAGIC)
        assertEquals(0x41.toByte(), record[0])
        assertEquals(0x42.toByte(), record[1])
        assertEquals(0x4D.toByte(), record[2])
        assertEquals(0x42.toByte(), record[3])
        assertEquals(
            0x424D4241,
            ByteBuffer.wrap(record, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int,
        )
    }

    /**
     * The pre-rename magic (`0x424D3647`, bytes 0x47 0x36 0x4D 0x42) must not
     * decode. Sabotage `ABRAS_SABOTAGE_MODEB_OLD_MAGIC=1|true` restores
     * compatibility with it, so this test goes red.
     */
    @Test
    fun decodeHeaderRejectsThePreRenameMagic() {
        val preRename = byteArrayOf(
            0x47.toByte(), 0x36.toByte(), 0x4D.toByte(), 0x42.toByte(),
            0x80.toByte(), 0x02, 0xE0.toByte(), 0x01,
            0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        assertNull(ModeB.decodeHeader(preRename))
    }

    /** The switch is affirmative-only: `0`/`false`/empty/unset must not enable it. */
    @Test
    fun sabotageSwitchRequiresAnExplicitAffirmative() {
        for (on in listOf("1", "true")) {
            assertTrue("$on must enable the leg", ModeB.preRenameMagicEnabled(on))
        }
        for (off in listOf(null, "", "0", "false", "no", " 1")) {
            assertFalse("$off must disable the leg", ModeB.preRenameMagicEnabled(off))
        }
    }

    @Test
    fun encodeRejectsWrongPayloadSizeAndOversizedDimensions() {
        assertThrows(IllegalArgumentException::class.java) {
            ModeB.encode(0, 0L, 640, 480, ByteArray(10))
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModeB.encode(0, 0L, 70_000, 480, ByteArray(0))
        }
    }
}
