package com.abras.track.core

import kotlin.math.max
import kotlin.math.min

/** Axis-aligned box in continuous pixel coordinates, right/bottom exclusive. */
data class BoxD(val left: Double, val top: Double, val width: Double, val height: Double) {
    val right: Double get() = left + width
    val bottom: Double get() = top + height
    val area: Double get() = max(0.0, width) * max(0.0, height)
}

/** Greedy intersection-over-union suppression, deterministic on equal scores. */
object Nms {

    fun iou(a: BoxD, b: BoxD): Double {
        val x0 = max(a.left, b.left)
        val y0 = max(a.top, b.top)
        val x1 = min(a.right, b.right)
        val y1 = min(a.bottom, b.bottom)
        val intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        val union = a.area + b.area - intersection
        return if (union > 0.0) intersection / union else 0.0
    }

    /**
     * Indices of the boxes to keep, sorted by descending score (ties by ascending index).
     * A box is suppressed when its IoU with an already-kept, higher-scoring box is
     * strictly greater than [threshold]. [topK] <= 0 keeps every surviving box.
     */
    fun suppress(
        boxes: List<BoxD>,
        scores: DoubleArray,
        threshold: Double,
        topK: Int = 0,
    ): List<Int> {
        require(boxes.size == scores.size) {
            "boxes ${boxes.size} and scores ${scores.size} must match"
        }
        require(threshold.isFinite() && threshold >= 0.0) { "bad IoU threshold $threshold" }
        val order = boxes.indices.sortedWith(
            compareByDescending<Int> { scores[it] }.thenBy { it },
        )
        val kept = ArrayList<Int>(order.size)
        for (index in order) {
            if (topK > 0 && kept.size >= topK) break
            var suppressed = false
            for (keptIndex in kept) {
                if (iou(boxes[index], boxes[keptIndex]) > threshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) kept.add(index)
        }
        return kept
    }
}
