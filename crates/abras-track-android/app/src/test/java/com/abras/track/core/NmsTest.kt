package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class NmsTest {

    private fun box(left: Double, top: Double, width: Double = 10.0, height: Double = 10.0) =
        BoxD(left, top, width, height)

    @Test
    fun iouIsOneForIdenticalBoxesAndZeroForDisjointOnes() {
        val a = box(0.0, 0.0)
        assertEquals(1.0, Nms.iou(a, a), 0.0)
        assertEquals(0.0, Nms.iou(a, box(10.0, 0.0)), 0.0)
        assertEquals(0.0, Nms.iou(a, box(0.0, 10.0)), 0.0)
    }

    @Test
    fun iouOfHalfOverlapIsOneThird() {
        // 10x10 boxes offset by 5: intersection 50, union 200 - 50 = 150.
        assertEquals(1.0 / 3.0, Nms.iou(box(0.0, 0.0), box(5.0, 0.0)), 1e-15)
    }

    @Test
    fun iouOfPartialTwoDimensionalOverlap() {
        // Intersection 5x5 = 25, union 200 - 25 = 175.
        assertEquals(25.0 / 175.0, Nms.iou(box(0.0, 0.0), box(5.0, 5.0)), 1e-15)
    }

    @Test
    fun highestScoreWinsAndDuplicatesAreSuppressed() {
        val boxes = listOf(box(0.0, 0.0), box(0.0, 0.0))
        val kept = Nms.suppress(boxes, doubleArrayOf(0.8, 0.9), threshold = 0.3)
        assertEquals(listOf(1), kept)
    }

    @Test
    fun equalScoresKeepTheLowerIndexFirst() {
        val boxes = listOf(box(0.0, 0.0), box(0.0, 0.0), box(50.0, 50.0))
        val kept = Nms.suppress(boxes, doubleArrayOf(0.7, 0.7, 0.7), threshold = 0.3)
        assertEquals(listOf(0, 2), kept)
    }

    @Test
    fun resultsAreSortedByDescendingScore() {
        val boxes = listOf(box(0.0, 0.0), box(50.0, 0.0), box(100.0, 0.0))
        val kept = Nms.suppress(boxes, doubleArrayOf(0.5, 0.9, 0.7), threshold = 0.3)
        assertEquals(listOf(1, 2, 0), kept)
    }

    @Test
    fun suppressionIsStrictlyGreaterThanTheThreshold() {
        // IoU is exactly 1/3: threshold 1/3 must keep both boxes.
        val boxes = listOf(box(0.0, 0.0), box(5.0, 0.0))
        assertEquals(listOf(0, 1), Nms.suppress(boxes, doubleArrayOf(0.9, 0.8), 1.0 / 3.0))
        assertEquals(listOf(0), Nms.suppress(boxes, doubleArrayOf(0.9, 0.8), 1.0 / 3.0 - 1e-12))
    }

    @Test
    fun thresholdOneKeepsEverything() {
        val boxes = listOf(box(0.0, 0.0), box(0.0, 0.0))
        assertEquals(listOf(0, 1), Nms.suppress(boxes, doubleArrayOf(0.9, 0.8), 1.0))
    }

    @Test
    fun topKLimitsTheKeptBoxesAfterSuppression() {
        val boxes = listOf(box(0.0, 0.0), box(50.0, 0.0), box(100.0, 0.0))
        val scores = doubleArrayOf(0.5, 0.9, 0.7)
        assertEquals(listOf(1, 2), Nms.suppress(boxes, scores, 0.3, topK = 2))
        assertEquals(listOf(1), Nms.suppress(boxes, scores, 0.3, topK = 1))
        assertEquals(listOf(1, 2, 0), Nms.suppress(boxes, scores, 0.3, topK = 0))
    }

    @Test
    fun mismatchedInputsAndBadThresholdsAreRejected() {
        assertThrows(IllegalArgumentException::class.java) {
            Nms.suppress(listOf(box(0.0, 0.0)), doubleArrayOf(), 0.3)
        }
        assertThrows(IllegalArgumentException::class.java) {
            Nms.suppress(emptyList(), doubleArrayOf(), -0.1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            Nms.suppress(emptyList(), doubleArrayOf(), Double.NaN)
        }
    }
}
