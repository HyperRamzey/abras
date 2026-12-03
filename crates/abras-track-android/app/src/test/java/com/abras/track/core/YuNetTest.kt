package com.abras.track.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class YuNetTest {

    /** All twelve output tensors for a 320x320 input, zeroed, ready for one cell to be set. */
    private fun synth(
        fill: (MutableMap<String, FloatArray>) -> Unit = {},
    ): Map<String, FloatTensor> {
        val arrays = LinkedHashMap<String, FloatArray>()
        for (stride in YuNetPostprocess.STRIDES) {
            val cells = (320 / stride) * (320 / stride)
            arrays["cls_$stride"] = FloatArray(cells)
            arrays["obj_$stride"] = FloatArray(cells)
            arrays["bbox_$stride"] = FloatArray(cells * 4)
            arrays["kps_$stride"] = FloatArray(cells * 10)
        }
        fill(arrays)
        return arrays.mapValues { (_, data) ->
            FloatTensor(longArrayOf(1, data.size.toLong()), data)
        }
    }

    private fun setDetection(
        arrays: Map<String, FloatArray>,
        stride: Int,
        row: Int,
        col: Int,
        score: Float,
        bbox: FloatArray,
    ) {
        val cols = 320 / stride
        val index = row * cols + col
        arrays["cls_$stride"]!![index] = score * score
        arrays["obj_$stride"]!![index] = 1f
        System.arraycopy(bbox, 0, arrays["bbox_$stride"]!!, index * 4, 4)
    }

    private val letterbox = Letterbox(640, 480, 320, 320)

    @Test
    fun singleStride32DetectionMapsBackThroughTheLetterbox() {
        // Cell (row 2, col 3) with offsets 0.5: cx=112, cy=80, w=h=32 in model pixels.
        val outputs = synth { setDetection(it, 32, 2, 3, 0.9f, floatArrayOf(0.5f, 0.5f, 0f, 0f)) }
        val faces = YuNetPostprocess.decode(outputs, YuNetConfig(), letterbox)
        assertEquals(1, faces.size)
        val face = faces[0]
        // scale 0.5, padY 40: (96, 64) model -> (192, 48) source; width 32 -> 64.
        assertEquals(192.0, face.left, 1e-9)
        assertEquals(48.0, face.top, 1e-9)
        assertEquals(64.0, face.width, 1e-9)
        assertEquals(64.0, face.height, 1e-9)
        assertEquals(0.9, face.score, 1e-6)
        // Landmarks: (0 + col) * stride, (0 + row) * stride -> the same model point.
        assertEquals(192.0, face.landmarks[0], 1e-9)
        assertEquals(48.0, face.landmarks[1], 1e-9)
        assertEquals(224.0, face.centerX, 1e-9)
        assertEquals(80.0, face.centerY, 1e-9)
    }

    @Test
    fun duplicateAcrossStridesIsSuppressedByNms() {
        val outputs = synth { arrays ->
            // Both decode to cx=288, cy=128, 32x32 in model pixels.
            setDetection(arrays, 32, 4, 9, 0.9f, floatArrayOf(0f, 0f, 0f, 0f))
            setDetection(arrays, 16, 8, 18, 0.8f, floatArrayOf(0f, 0f, ln2, ln2))
        }
        val faces = YuNetPostprocess.decode(outputs, YuNetConfig(), letterbox)
        assertEquals(1, faces.size)
        assertEquals(0.9, faces[0].score, 1e-6)
        // The surviving box is (model 272, 112, 32x32) -> source (544, 144, 64x64); the
        // stride-16 duplicate decoded to exactly the same box and was suppressed.
        assertEquals(544.0, faces[0].left, 1e-9)
        assertEquals(144.0, faces[0].top, 1e-9)
        assertEquals(64.0, faces[0].width, 1e-9)
        assertEquals(64.0, faces[0].height, 1e-9)
    }

    @Test
    fun scoreThresholdFiltersWeakCells() {
        // cls 0.25, obj 1 -> score 0.5.
        val outputs = synth { setDetection(it, 32, 2, 3, 0.5f, floatArrayOf(0.5f, 0.5f, 0f, 0f)) }
        assertTrue(YuNetPostprocess.decode(outputs, YuNetConfig(), letterbox).isEmpty())
        val relaxed = YuNetConfig(scoreThreshold = 0.4)
        assertEquals(1, YuNetPostprocess.decode(outputs, relaxed, letterbox).size)
    }

    @Test
    fun zeroSizeBoxIsSkipped() {
        // exp(-1000) is 0, so the decoded width/height is zero.
        val outputs = synth {
            setDetection(it, 32, 2, 3, 0.9f, floatArrayOf(0.5f, 0.5f, -1000f, -1000f))
        }
        assertTrue(YuNetPostprocess.decode(outputs, YuNetConfig(), letterbox).isEmpty())
    }

    @Test
    fun kpsLandmarksAreDecodedAsFivePairs() {
        val outputs = synth { arrays ->
            setDetection(arrays, 32, 2, 3, 0.9f, floatArrayOf(0.5f, 0.5f, 0f, 0f))
            // Landmark 0 at (0.5, 0.25) in the stride-32 cell (row 2, col 3); the rest at zero.
            val cell = 2 * (320 / 32) + 3
            arrays["kps_32"]!![cell * 10] = 0.5f
            arrays["kps_32"]!![cell * 10 + 1] = 0.25f
        }
        val face = YuNetPostprocess.decode(outputs, YuNetConfig(), letterbox).single()
        assertEquals(10, face.landmarks.size)
        // Landmark 0: (0.5 + 3) * 32 = 112 model x -> 224 source; (0.25 + 2) * 32 = 72 -> 64.
        assertEquals(224.0, face.landmarks[0], 1e-9)
        assertEquals(64.0, face.landmarks[1], 1e-9)
        // Landmark 1 is the zero offset: (3 * 32, 2 * 32) -> (192, 48).
        assertEquals(192.0, face.landmarks[2], 1e-9)
        assertEquals(48.0, face.landmarks[3], 1e-9)
    }

    @Test
    fun missingOrMisSizedOutputThrows() {
        val missing = synth().filterKeys { it != "cls_8" }
        assertThrows(IllegalArgumentException::class.java) {
            YuNetPostprocess.decode(missing, YuNetConfig(), letterbox)
        }
        val short = synth().toMutableMap()
        short["cls_8"] = FloatTensor(longArrayOf(1), floatArrayOf(0f))
        assertThrows(IllegalArgumentException::class.java) {
            YuNetPostprocess.decode(short, YuNetConfig(), letterbox)
        }
    }

    @Test
    fun configRejectsNonStrideAlignedInput() {
        assertThrows(IllegalArgumentException::class.java) { YuNetConfig(inputWidth = 100) }
        assertThrows(IllegalArgumentException::class.java) { YuNetConfig(inputHeight = 30) }
        assertThrows(IllegalArgumentException::class.java) { YuNetConfig(scoreThreshold = 1.5) }
        assertThrows(IllegalArgumentException::class.java) { YuNetConfig(nmsThreshold = -0.1) }
        assertThrows(IllegalArgumentException::class.java) { YuNetConfig(topK = -1) }
    }

    private class RecordingRunner(
        private val outputs: Map<String, FloatTensor>,
    ) : ModelRunner {
        override val inputNames: List<String> = listOf("input")
        override val outputNames: List<String> = outputs.keys.toList()
        var lastShape: LongArray? = null
        var lastData: FloatArray? = null
        var closed = false

        override fun run(inputName: String, input: FloatTensor): Map<String, FloatTensor> {
            assertEquals("input", inputName)
            lastShape = input.shape
            lastData = input.data
            return outputs
        }

        override fun close() {
            closed = true
        }
    }

    @Test
    fun detectorFeedsTheDocumentedTensorAndReturnsTheDecodedFaces() {
        val outputs = synth { setDetection(it, 32, 2, 3, 0.9f, floatArrayOf(0.5f, 0.5f, 0f, 0f)) }
        val runner = RecordingRunner(outputs)
        val detector = YuNetDetector(runner)
        val frame = LumaFrame(640, 480, ByteArray(640 * 480) { 128.toByte() })
        val faces = detector.detect(frame)
        assertEquals(1, faces.size)
        assertArrayEquals(longArrayOf(1, 3, 320, 320), runner.lastShape!!)
        val data = runner.lastData!!
        assertEquals(3 * 320 * 320, data.size)
        assertTrue("letterboxed luma was not fed", data.any { it == 128f })
        assertTrue("the padding must be black", data.any { it == 0f })
        detector.close()
        assertTrue(runner.closed)
    }

    private companion object {
        val ln2: Float = kotlin.math.ln(2.0).toFloat()
    }
}
