package com.abras.track.core

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * One packed 8-bit luma frame: `width * height` bytes, row-major, no padding.
 * This is the Y plane the camera already copies for Mode B and for the Phase 3 detector.
 */
class LumaFrame(val width: Int, val height: Int, val data: ByteArray) {
    init {
        require(width > 0 && height > 0) { "frame size must be positive, got ${width}x$height" }
        require(data.size == width * height) {
            "Y plane has ${data.size} bytes, expected ${width * height} for ${width}x$height"
        }
    }

    /**
     * Bilinear sample at continuous coordinates where integer positions are pixel centers.
     * With [clampToEdge] false, coordinates outside `[0, width-1] x [0, height-1]` return 0
     * (the black letterbox padding); with true, the nearest edge pixel is replicated, which
     * is the HFHPE crop contract at the image border.
     */
    fun sampleBilinear(x: Double, y: Double, clampToEdge: Boolean): Double {
        if (!x.isFinite() || !y.isFinite()) return 0.0
        if (!clampToEdge &&
            (x < 0.0 || y < 0.0 || x > width - 1.0 || y > height - 1.0)
        ) {
            return 0.0
        }
        val cx = x.coerceIn(0.0, (width - 1).toDouble())
        val cy = y.coerceIn(0.0, (height - 1).toDouble())
        val x0 = floor(cx).toInt().coerceIn(0, width - 1)
        val y0 = floor(cy).toInt().coerceIn(0, height - 1)
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = cx - x0
        val fy = cy - y0
        val p00 = (data[y0 * width + x0].toInt() and 0xFF).toDouble()
        val p10 = (data[y0 * width + x1].toInt() and 0xFF).toDouble()
        val p01 = (data[y1 * width + x0].toInt() and 0xFF).toDouble()
        val p11 = (data[y1 * width + x1].toInt() and 0xFF).toDouble()
        val top = p00 + fx * (p10 - p00)
        val bottom = p01 + fx * (p11 - p01)
        return top + fy * (bottom - top)
    }
}

/**
 * Aspect-preserving letterbox from a source frame into a square (or rectangular) model
 * input. The image is centered; the padding is black.
 *
 * [toSourceX]/[toSourceY] map continuous model-input coordinates (the units YuNet's decoder
 * emits) back to source pixels; [sampleX]/[sampleY] map destination pixel centers for
 * rasterization. Keeping both is deliberate: a box edge and a pixel center are not the same
 * point once the scale is not 1.
 */
class Letterbox(
    val srcWidth: Int,
    val srcHeight: Int,
    val dstWidth: Int,
    val dstHeight: Int,
) {
    init {
        require(srcWidth > 0 && srcHeight > 0) { "bad source size ${srcWidth}x$srcHeight" }
        require(dstWidth > 0 && dstHeight > 0) { "bad destination size ${dstWidth}x$dstHeight" }
    }

    val scale: Double =
        min(dstWidth.toDouble() / srcWidth, dstHeight.toDouble() / srcHeight)
    val padX: Double = (dstWidth - srcWidth * scale) / 2.0
    val padY: Double = (dstHeight - srcHeight * scale) / 2.0

    fun toSourceX(dstX: Double): Double = (dstX - padX) / scale
    fun toSourceY(dstY: Double): Double = (dstY - padY) / scale

    /** Destination pixel-center coordinate to a continuous source coordinate. */
    fun sampleX(dstX: Double): Double = (dstX + 0.5 - padX) / scale - 0.5
    fun sampleY(dstY: Double): Double = (dstY + 0.5 - padY) / scale - 0.5

    fun toSourceLength(dstLength: Double): Double = dstLength / scale
}

/**
 * Model-input preprocessing for the two documented tensor contracts.
 *
 * Both models are fed the camera's luma plane replicated to three channels: the Android
 * pipeline is Y-only by design (Mode B sends exactly this plane), so the detector runs on
 * grayscale content. YuNet was trained on BGR `0..255` (OpenCV `blobFromImage` defaults);
 * HFHPE is RGB with center05 `x / 127.5 - 1`. Channel order is irrelevant for a replicated
 * gray plane and is kept at the documented layout.
 */
object ModelInput {

    /** YuNet input `[1, 3, dstH, dstW]`, values `0..255`, letterboxed with black padding. */
    fun yuNetInput(frame: LumaFrame, letterbox: Letterbox): FloatArray {
        val w = letterbox.dstWidth
        val h = letterbox.dstHeight
        val plane = w * h
        val out = FloatArray(3 * plane)
        for (dy in 0 until h) {
            val sy = letterbox.sampleY(dy.toDouble())
            val row = dy * w
            for (dx in 0 until w) {
                val sx = letterbox.sampleX(dx.toDouble())
                val v = frame.sampleBilinear(sx, sy, clampToEdge = false).toFloat()
                out[row + dx] = v
                out[plane + row + dx] = v
                out[2 * plane + row + dx] = v
            }
        }
        return out
    }

    /**
     * HFHPE input `[1, 3, size, size]`, RGB center05.
     *
     * Crop contract from the model card: the detected head box is expanded per side by
     * [headMargin] (a face detector's box is tighter than the whole-head box HFHPE was
     * trained on), then by [squareMargin] (5% per side in the contract), squared to the
     * longer side, centered on the box center, resized to `size x size`, border pixels
     * replicated outside the frame.
     */
    fun hfhpeInput(
        frame: LumaFrame,
        face: FaceDetection,
        size: Int,
        headMargin: Double,
        squareMargin: Double,
    ): FloatArray {
        require(size > 0) { "input size must be positive" }
        require(headMargin >= 0.0 && squareMargin >= 0.0) { "margins must be non-negative" }
        val width = face.width * (1.0 + 2.0 * headMargin)
        val height = face.height * (1.0 + 2.0 * headMargin)
        val side = max(width, height) * (1.0 + 2.0 * squareMargin)
        require(side > 0.0 && side.isFinite()) { "degenerate crop for face $face" }
        val cx = face.centerX
        val cy = face.centerY
        val plane = size * size
        val out = FloatArray(3 * plane)
        val step = side / size
        for (dy in 0 until size) {
            val sy = cy + (dy + 0.5 - size / 2.0) * step
            val row = dy * size
            for (dx in 0 until size) {
                val sx = cx + (dx + 0.5 - size / 2.0) * step
                val v = frame.sampleBilinear(sx, sy, clampToEdge = true)
                val normalized = (v / 127.5 - 1.0).toFloat()
                out[row + dx] = normalized
                out[plane + row + dx] = normalized
                out[2 * plane + row + dx] = normalized
            }
        }
        return out
    }
}
