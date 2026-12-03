package com.abras.track.core

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * One detected face in source-frame pixels. [landmarks] holds the five YuNet landmarks as
 * `x0, y0, x1, y1, ...` (right eye, left eye, nose tip, right mouth corner, left mouth
 * corner), also in source pixels.
 */
data class FaceDetection(
    val left: Double,
    val top: Double,
    val width: Double,
    val height: Double,
    val score: Double,
    val landmarks: DoubleArray = DoubleArray(10),
) {
    init {
        require(width.isFinite() && height.isFinite() && width > 0.0 && height > 0.0) {
            "invalid face box ${width}x$height"
        }
        require(score.isFinite()) { "invalid face score $score" }
        require(landmarks.size == 10) { "expected 5 landmarks, got ${landmarks.size / 2}" }
    }

    val centerX: Double get() = left + width / 2.0
    val centerY: Double get() = top + height / 2.0
    val area: Double get() = width * height
}

/** Face detector boundary; the Phase 3 pipeline only needs boxes and scores. */
interface FaceDetector : AutoCloseable {
    fun detect(frame: LumaFrame): List<FaceDetection>
    override fun close() {}
}

data class YuNetConfig(
    /** Model input side; must be a multiple of the largest stride (32). */
    val inputWidth: Int = 320,
    val inputHeight: Int = 320,
    val scoreThreshold: Double = 0.6,
    val nmsThreshold: Double = 0.3,
    val topK: Int = 50,
) {
    init {
        require(inputWidth > 0 && inputHeight > 0 && inputWidth % 32 == 0 && inputHeight % 32 == 0) {
            "YuNet input ${inputWidth}x$inputHeight must be positive multiples of 32"
        }
        require(scoreThreshold.isFinite() && scoreThreshold in 0.0..1.0) {
            "bad score threshold $scoreThreshold"
        }
        require(nmsThreshold.isFinite() && nmsThreshold in 0.0..1.0) {
            "bad NMS threshold $nmsThreshold"
        }
        require(topK >= 0) { "topK must be >= 0, got $topK" }
    }
}

/**
 * YuNet face detector over a [ModelRunner].
 *
 * Preprocessing letterboxes the Y frame into the model input (the model is trained on BGR
 * `0..255`; the replicated luma plane is passed as the documented 3-channel input).
 * Postprocessing mirrors OpenCV `FaceDetectorYN` exactly: `score = sqrt(cls * obj)`,
 * `cx = (col + bbox[0]) * stride`, `w = exp(bbox[2]) * stride`, landmarks
 * `(kps[2k] + col) * stride`, then greedy NMS.
 */
class YuNetDetector(
    private val runner: ModelRunner,
    val config: YuNetConfig = YuNetConfig(),
) : FaceDetector {

    private val inputName: String = runner.inputNames.firstOrNull()
        ?: throw ModelRunException("YuNet model exposes no input")

    override fun detect(frame: LumaFrame): List<FaceDetection> {
        val letterbox = Letterbox(
            srcWidth = frame.width,
            srcHeight = frame.height,
            dstWidth = config.inputWidth,
            dstHeight = config.inputHeight,
        )
        val input = ModelInput.yuNetInput(frame, letterbox)
        val outputs = runner.run(
            inputName,
            FloatTensor(
                longArrayOf(1, 3, config.inputHeight.toLong(), config.inputWidth.toLong()),
                input,
            ),
        )
        return YuNetPostprocess.decode(outputs, config, letterbox)
    }

    override fun close() = runner.close()
}

/** Pure YuNet postprocessing, testable with synthetic tensors. */
object YuNetPostprocess {

    val STRIDES = intArrayOf(8, 16, 32)

    fun decode(
        outputs: Map<String, FloatTensor>,
        config: YuNetConfig,
        letterbox: Letterbox,
    ): List<FaceDetection> {
        val faces = ArrayList<FaceDetection>()
        for (stride in STRIDES) {
            val cols = config.inputWidth / stride
            val rows = config.inputHeight / stride
            val cells = rows * cols
            val cls = tensor(outputs, "cls_$stride", cells)
            val obj = tensor(outputs, "obj_$stride", cells)
            val bbox = tensor(outputs, "bbox_$stride", cells * 4)
            val kps = tensor(outputs, "kps_$stride", cells * 10)
            for (row in 0 until rows) {
                for (col in 0 until cols) {
                    val index = row * cols + col
                    val clsScore = cls[index].toDouble().coerceIn(0.0, 1.0)
                    val objScore = obj[index].toDouble().coerceIn(0.0, 1.0)
                    val score = sqrt(clsScore * objScore)
                    if (!score.isFinite() || score < config.scoreThreshold) continue

                    val cx = (col + bbox[index * 4].toDouble()) * stride
                    val cy = (row + bbox[index * 4 + 1].toDouble()) * stride
                    val width = exp(bbox[index * 4 + 2].toDouble()) * stride
                    val height = exp(bbox[index * 4 + 3].toDouble()) * stride
                    if (!cx.isFinite() || !cy.isFinite() || !width.isFinite() ||
                        !height.isFinite() || width <= 0.0 || height <= 0.0
                    ) {
                        continue
                    }

                    val landmarks = DoubleArray(10)
                    for (landmark in 0 until 5) {
                        landmarks[2 * landmark] = letterbox.toSourceX(
                            (kps[index * 10 + 2 * landmark].toDouble() + col) * stride,
                        )
                        landmarks[2 * landmark + 1] = letterbox.toSourceY(
                            (kps[index * 10 + 2 * landmark + 1].toDouble() + row) * stride,
                        )
                    }
                    val left = letterbox.toSourceX(cx - width / 2.0)
                    val top = letterbox.toSourceY(cy - height / 2.0)
                    faces.add(
                        FaceDetection(
                            left = left,
                            top = top,
                            width = letterbox.toSourceLength(width),
                            height = letterbox.toSourceLength(height),
                            score = score,
                            landmarks = landmarks,
                        ),
                    )
                }
            }
        }
        if (faces.isEmpty()) return emptyList()
        val boxes = faces.map { BoxD(it.left, it.top, it.width, it.height) }
        val scores = faces.map { it.score }.toDoubleArray()
        val keep = Nms.suppress(boxes, scores, config.nmsThreshold, config.topK)
        return keep.map { faces[it] }
    }

    private fun tensor(
        outputs: Map<String, FloatTensor>,
        name: String,
        expected: Int,
    ): FloatArray {
        val found = outputs[name]
            ?: throw IllegalArgumentException("YuNet output '$name' missing (got ${outputs.keys})")
        require(found.data.size == expected) {
            "YuNet output '$name' has ${found.data.size} values, expected $expected"
        }
        return found.data
    }
}
