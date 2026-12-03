package com.abras.track.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class LetterboxTest {

    @Test
    fun fourByThreeSourcePadsTopAndBottom() {
        val lb = Letterbox(srcWidth = 640, srcHeight = 480, dstWidth = 320, dstHeight = 320)
        assertEquals(0.5, lb.scale, 0.0)
        assertEquals(0.0, lb.padX, 0.0)
        assertEquals(40.0, lb.padY, 0.0)
        // Model-input centre maps to the source centre.
        assertEquals(320.0, lb.toSourceX(160.0), 0.0)
        assertEquals(240.0, lb.toSourceY(160.0), 0.0)
        assertEquals(320.0, lb.toSourceLength(160.0), 0.0)
        // Destination pixel 0 is in the top padding.
        assertEquals(-79.5, lb.sampleY(0.0), 0.0)
        assertEquals(0.5, lb.sampleX(0.0), 0.0)
    }

    @Test
    fun sixteenByNineSourcePadsTopAndBottom() {
        val lb = Letterbox(srcWidth = 1280, srcHeight = 720, dstWidth = 320, dstHeight = 320)
        assertEquals(0.25, lb.scale, 0.0)
        assertEquals(0.0, lb.padX, 0.0)
        assertEquals(70.0, lb.padY, 0.0)
        // The first content row (dst 70) is a bilinear mix of source rows 1 and 2.
        assertEquals(1.5, lb.sampleY(70.0), 0.0)
    }

    @Test
    fun portraitSourcePadsLeftAndRight() {
        val lb = Letterbox(srcWidth = 480, srcHeight = 640, dstWidth = 320, dstHeight = 320)
        assertEquals(0.5, lb.scale, 0.0)
        assertEquals(40.0, lb.padX, 0.0)
        assertEquals(0.0, lb.padY, 0.0)
        assertEquals(240.0, lb.toSourceX(160.0), 0.0)
        assertEquals(320.0, lb.toSourceY(160.0), 0.0)
    }

    @Test
    fun rejectsNonPositiveSizes() {
        assertThrows(IllegalArgumentException::class.java) {
            Letterbox(srcWidth = 0, srcHeight = 480, dstWidth = 320, dstHeight = 320)
        }
        assertThrows(IllegalArgumentException::class.java) {
            Letterbox(srcWidth = 640, srcHeight = 480, dstWidth = 0, dstHeight = 320)
        }
    }

    @Test
    fun bilinearSamplingUsesPixelCentres() {
        val frame = LumaFrame(2, 1, byteArrayOf(0, 100))
        // 0.5 is halfway between the centres of pixels 0 and 1.
        assertEquals(50.0, frame.sampleBilinear(0.5, 0.0, clampToEdge = false), 1e-12)
        assertEquals(0.0, frame.sampleBilinear(0.0, 0.0, clampToEdge = false), 0.0)
        assertEquals(100.0, frame.sampleBilinear(1.0, 0.0, clampToEdge = false), 0.0)
    }

    @Test
    fun outOfSourceIsBlackUnlessClamped() {
        val frame = LumaFrame(2, 1, byteArrayOf(20, 100))
        assertEquals(0.0, frame.sampleBilinear(-3.0, 0.0, clampToEdge = false), 0.0)
        assertEquals(0.0, frame.sampleBilinear(2.5, 0.0, clampToEdge = false), 0.0)
        assertEquals(20.0, frame.sampleBilinear(-3.0, 0.0, clampToEdge = true), 0.0)
        assertEquals(100.0, frame.sampleBilinear(9.0, 2.0, clampToEdge = true), 0.0)
        // Non-finite coordinates never index the buffer.
        assertEquals(0.0, frame.sampleBilinear(Double.NaN, 0.0, clampToEdge = true), 0.0)
    }

    @Test
    fun yuNetInputIsLetterboxedAndReplicatedToThreePlanes() {
        // 2x2 -> 4x2 at scale 1 leaves one black column on each side.
        val frame = LumaFrame(2, 2, byteArrayOf(10, 20, 30, 40))
        val lb = Letterbox(srcWidth = 2, srcHeight = 2, dstWidth = 4, dstHeight = 2)
        assertEquals(1.0, lb.scale, 0.0)
        assertEquals(1.0, lb.padX, 0.0)
        assertEquals(0.0, lb.padY, 0.0)
        val input = ModelInput.yuNetInput(frame, lb)
        assertEquals(3 * 4 * 2, input.size)
        val expected = floatArrayOf(0f, 10f, 20f, 0f, 0f, 30f, 40f, 0f)
        val plane = 4 * 2
        assertArrayEquals(expected, input.copyOfRange(0, plane), 0f)
        assertArrayEquals(expected, input.copyOfRange(plane, 2 * plane), 0f)
        assertArrayEquals(expected, input.copyOfRange(2 * plane, 3 * plane), 0f)
    }

    @Test
    fun hfhpeInputIsCentre05() {
        val white = LumaFrame(2, 2, ByteArray(4) { 255.toByte() })
        val black = LumaFrame(2, 2, ByteArray(4))
        val face = FaceDetection(left = 0.5, top = 0.5, width = 1.0, height = 1.0, score = 0.9)
        val whiteInput = ModelInput.hfhpeInput(white, face, size = 4, headMargin = 0.0, squareMargin = 0.0)
        val blackInput = ModelInput.hfhpeInput(black, face, size = 4, headMargin = 0.0, squareMargin = 0.0)
        assertEquals(3 * 4 * 4, whiteInput.size)
        for (v in whiteInput) assertEquals(1.0f, v, 0f)
        for (v in blackInput) assertEquals(-1.0f, v, 0f)
    }

    @Test
    fun hfhpeCropGeometryFollowsTheModelCard() {
        // Luma = x, so a horizontal sample reads its source x directly.
        val width = 100
        val frame = LumaFrame(width, width, ByteArray(width * width) { (it % width).toByte() })
        val face = FaceDetection(left = 40.0, top = 40.0, width = 20.0, height = 20.0, score = 0.9)
        val input = ModelInput.hfhpeInput(frame, face, size = 2, headMargin = 0.0, squareMargin = 0.0)
        // side 20, step 10, centres 50 +/- 5 -> source x 45 and 55.
        val expected45 = (45.0 / 127.5 - 1.0).toFloat()
        val expected55 = (55.0 / 127.5 - 1.0).toFloat()
        assertArrayEquals(floatArrayOf(expected45, expected55, expected45, expected55),
            input.copyOfRange(0, 4), 1e-7f)
    }

    @Test
    fun hfhpeBorderReplicatesTheEdgePixel() {
        // A 1x1 frame cannot supply the crop, so every sample must be the clamped edge pixel.
        val frame = LumaFrame(1, 1, byteArrayOf(102))
        val face = FaceDetection(left = 0.0, top = 0.0, width = 1.0, height = 1.0, score = 0.9)
        val input = ModelInput.hfhpeInput(frame, face, size = 3, headMargin = 0.25, squareMargin = 0.05)
        for (v in input) assertEquals(-0.2f, v, 1e-7f)
    }

    @Test
    fun hfhpeRejectsDegenerateCropAndBadMargins() {
        val frame = LumaFrame(2, 2, ByteArray(4))
        val face = FaceDetection(left = 0.0, top = 0.0, width = 1.0, height = 1.0, score = 0.9)
        assertThrows(IllegalArgumentException::class.java) {
            ModelInput.hfhpeInput(frame, face, size = 0, headMargin = 0.0, squareMargin = 0.0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModelInput.hfhpeInput(frame, face, size = 2, headMargin = -0.1, squareMargin = 0.0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModelInput.hfhpeInput(frame, face, size = 2, headMargin = 0.0, squareMargin = Double.NaN)
        }
    }
}
