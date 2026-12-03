package com.abras.track.core

import java.nio.ByteBuffer
import kotlin.math.roundToInt

/** Integer pixel rectangle, right/bottom exclusive. */
data class PixelRect(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    init {
        require(right > left && bottom > top) { "empty rect $this" }
        require(left >= 0 && top >= 0) { "negative origin $this" }
    }

    val width: Int get() = right - left
    val height: Int get() = bottom - top
}

/**
 * Face-ROI math shared by the AE meter.
 *
 * A detector (Phase 3) supplies a normalized rect; this slice uses [RoiConfig]'s fallback box.
 * [sanitize] clamps a rect into the frame and falls back to the default box if the input is
 * degenerate or non-finite, so a bad detector output can never produce an empty or
 * out-of-bounds metering region.
 */
object RoiMath {
    /**
     * Raw detector output goes through here before it becomes a [RoiConfig]: fractions are
     * clamped into [0, 1], and non-finite or degenerate boxes fall back to the generic default.
     * (A [RoiConfig] cannot hold such values itself, so this is the boundary for detector data.)
     */
    fun sanitize(left: Double, top: Double, right: Double, bottom: Double): RoiConfig {
        val l = finiteInUnit(left) ?: return RoiConfig()
        val t = finiteInUnit(top) ?: return RoiConfig()
        val r = finiteInUnit(right) ?: return RoiConfig()
        val b = finiteInUnit(bottom) ?: return RoiConfig()
        if (r <= l || b <= t) return RoiConfig()
        return RoiConfig(l, t, r, b)
    }

    fun sanitize(rect: RoiConfig): RoiConfig =
        sanitize(rect.left, rect.top, rect.right, rect.bottom)

    fun toPixels(rect: RoiConfig, width: Int, height: Int): PixelRect {
        require(width > 0 && height > 0)
        val safe = sanitize(rect)
        val left = (safe.left * width).roundToInt().coerceIn(0, width - 1)
        val top = (safe.top * height).roundToInt().coerceIn(0, height - 1)
        val right = (safe.right * width).roundToInt().coerceIn(left + 1, width)
        val bottom = (safe.bottom * height).roundToInt().coerceIn(top + 1, height)
        return PixelRect(left, top, right, bottom)
    }

    /** Mean of the 8-bit Y plane over [rect]; row and pixel stride come from the Image plane. */
    fun meanY(plane: ByteArray, rowStride: Int, pixelStride: Int, rect: PixelRect): Double {
        require(rowStride > 0 && pixelStride > 0) { "strides must be positive" }
        val last = (rect.bottom - 1) * rowStride + (rect.right - 1) * pixelStride
        require(last < plane.size) {
            "Y plane ${plane.size} bytes cannot hold rect $rect with rowStride $rowStride, " +
                "pixelStride $pixelStride (needs ${last + 1})"
        }
        var sum = 0L
        for (row in rect.top until rect.bottom) {
            val base = row * rowStride
            var col = rect.left
            while (col < rect.right) {
                sum += (plane[base + col * pixelStride].toInt() and 0xFF).toLong()
                col++
            }
        }
        return sum.toDouble() / (rect.width.toLong() * rect.height.toLong()).toDouble()
    }

    /** Same as the ByteArray overload, for the `ImageReader` plane buffer. */
    fun meanY(plane: ByteBuffer, rowStride: Int, pixelStride: Int, rect: PixelRect): Double {
        require(rowStride > 0 && pixelStride > 0) { "strides must be positive" }
        val last = (rect.bottom - 1) * rowStride + (rect.right - 1) * pixelStride
        require(last < plane.capacity()) {
            "Y plane ${plane.capacity()} bytes cannot hold rect $rect with rowStride " +
                "$rowStride, pixelStride $pixelStride (needs ${last + 1})"
        }
        var sum = 0L
        for (row in rect.top until rect.bottom) {
            val base = row * rowStride
            var col = rect.left
            while (col < rect.right) {
                sum += (plane.get(base + col * pixelStride).toInt() and 0xFF).toLong()
                col++
            }
        }
        return sum.toDouble() / (rect.width.toLong() * rect.height.toLong()).toDouble()
    }

    private fun finiteInUnit(value: Double): Double? =
        if (!value.isFinite()) null else value.coerceIn(0.0, 1.0)
}
