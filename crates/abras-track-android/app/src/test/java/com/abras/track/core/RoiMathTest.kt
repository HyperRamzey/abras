package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.nio.ByteBuffer

class RoiMathTest {

    @Test
    fun defaultRoiMapsToTheCenterBox() {
        val rect = RoiMath.toPixels(RoiConfig(), 640, 480)
        assertEquals(PixelRect(192, 120, 448, 360), rect)
        assertEquals(256, rect.width)
        assertEquals(240, rect.height)
    }

    @Test
    fun pixelRectIsClampedIntoTheFrame() {
        assertEquals(
            PixelRect(0, 0, 960, 720),
            RoiMath.toPixels(RoiConfig(0.0, 0.0, 1.0, 1.0), 960, 720),
        )
        // A sliver at the bottom-right corner rounds to the last pixel, never past the frame.
        assertEquals(
            PixelRect(639, 479, 640, 480),
            RoiMath.toPixels(RoiConfig(0.999, 0.999, 1.0, 1.0), 640, 480),
        )
    }

    @Test
    fun sanitizeClampsOutOfRangeAndFallsBackOnGarbage() {
        assertEquals(RoiConfig(0.0, 0.0, 1.0, 1.0), RoiMath.sanitize(-1.0, -0.5, 2.0, 3.0))
        assertEquals(RoiConfig(), RoiMath.sanitize(Double.NaN, 0.2, 0.6, 0.8))
        assertEquals(RoiConfig(), RoiMath.sanitize(0.0, Double.POSITIVE_INFINITY, 0.6, 0.8))
        assertEquals(RoiConfig(), RoiMath.sanitize(0.6, 0.2, 0.4, 0.8)) // inverted
        assertEquals(RoiConfig(), RoiMath.sanitize(0.5, 0.5, 0.5, 0.8)) // zero width
    }

    @Test
    fun meanYUsesRowStrideAndPixelStride() {
        val width = 8
        val height = 4
        val rowStride = 20 // 8 pixels at pixelStride 2 plus 4 bytes of padding
        val pixelStride = 2
        val plane = ByteArray(rowStride * height)
        for (row in 0 until height) {
            for (col in 0 until width) {
                plane[row * rowStride + col * pixelStride] = (row * 10 + col).toByte()
            }
        }
        val rect = PixelRect(2, 1, 6, 3)
        // Rows 1..2, cols 2..5: 12,13,14,15 and 22,23,24,25 -> 148 / 8 = 18.5.
        assertEquals(18.5, RoiMath.meanY(plane, rowStride, pixelStride, rect), 1e-12)
        assertEquals(
            18.5,
            RoiMath.meanY(ByteBuffer.wrap(plane), rowStride, pixelStride, rect),
            1e-12,
        )
    }

    @Test
    fun meanYTreatsBytesAsUnsigned() {
        val plane = ByteArray(16) { 0xFF.toByte() }
        assertEquals(255.0, RoiMath.meanY(plane, 4, 1, PixelRect(0, 0, 4, 4)), 0.0)
    }

    @Test
    fun meanYRejectsBuffersThatCannotHoldTheRect() {
        assertThrows(IllegalArgumentException::class.java) {
            RoiMath.meanY(ByteArray(10), 8, 1, PixelRect(0, 0, 8, 2))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RoiMath.meanY(ByteBuffer.allocate(10), 8, 1, PixelRect(0, 0, 8, 2))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RoiMath.meanY(ByteArray(64), 0, 1, PixelRect(0, 0, 4, 4))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RoiMath.meanY(ByteArray(64), 8, 0, PixelRect(0, 0, 4, 4))
        }
    }

    @Test
    fun pixelRectRejectsEmptyOrNegativeRects() {
        assertThrows(IllegalArgumentException::class.java) { PixelRect(5, 0, 5, 10) }
        assertThrows(IllegalArgumentException::class.java) { PixelRect(0, 5, 10, 5) }
        assertThrows(IllegalArgumentException::class.java) { PixelRect(-1, 0, 2, 2) }
    }
}
