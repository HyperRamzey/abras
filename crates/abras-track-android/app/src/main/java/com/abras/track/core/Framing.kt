package com.abras.track.core

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pose in OpenTrack units: x/y/z in centimetres, yaw/pitch/roll in degrees.
 * This is exactly the six little-endian f64 values of the 48-byte UDP payload.
 */
data class Pose(
    val xCm: Double,
    val yCm: Double,
    val zCm: Double,
    val yawDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
) {
    companion object {
        val ZERO = Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }
}

/** One pose sample plus the model confidence that goes into the v2 confidence field. */
data class PoseRecord(val pose: Pose, val confidence: Double)

/** Decoded TCP record: the version byte tells whether a confidence field was present. */
data class DecodedPose(val record: PoseRecord, val version: Int)

/**
 * TCP framing shared with the PC side: one version byte followed by the payload.
 *
 * - `0x01` + 48 bytes: the raw OpenTrack payload (six little-endian f64).
 * - `0x02` + 56 bytes: the 48-byte payload followed by one little-endian f64 confidence.
 *
 * The 48-byte payload is byte-identical to the existing UDP datagram, so a receiver that
 * already decodes UDP can decode the 0x01 record by skipping the first byte.
 */
object FrameCodec {
    const val VERSION_POSE: Int = 0x01
    const val VERSION_POSE_CONFIDENCE: Int = 0x02
    const val POSE_BYTES: Int = 48
    const val CONFIDENCE_BYTES: Int = 56

    fun encodePose(pose: Pose): ByteArray {
        val out = ByteBuffer.allocate(1 + POSE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        out.put(VERSION_POSE.toByte())
        putPose(out, pose)
        return out.array()
    }

    fun encodePose(pose: Pose, confidence: Double): ByteArray {
        val out = ByteBuffer.allocate(1 + CONFIDENCE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        out.put(VERSION_POSE_CONFIDENCE.toByte())
        putPose(out, pose)
        out.putDouble(confidence)
        return out.array()
    }

    fun encode(record: PoseRecord, reportConfidence: Boolean): ByteArray =
        if (reportConfidence) encodePose(record.pose, record.confidence)
        else encodePose(record.pose)

    /** Returns null for an unknown version, a wrong length, or a frame shorter than a record. */
    fun decode(frame: ByteArray): DecodedPose? {
        if (frame.size < 1 + POSE_BYTES) return null
        val version = frame[0].toInt() and 0xFF
        val buf = ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN)
        buf.position(1)
        return when (version) {
            VERSION_POSE -> {
                if (frame.size != 1 + POSE_BYTES) null
                else DecodedPose(PoseRecord(readPose(buf), 1.0), version)
            }
            VERSION_POSE_CONFIDENCE -> {
                if (frame.size != 1 + CONFIDENCE_BYTES) null
                else {
                    val pose = readPose(buf)
                    DecodedPose(PoseRecord(pose, buf.double), version)
                }
            }
            else -> null
        }
    }

    private fun putPose(buf: ByteBuffer, pose: Pose) {
        buf.putDouble(pose.xCm)
        buf.putDouble(pose.yCm)
        buf.putDouble(pose.zCm)
        buf.putDouble(pose.yawDeg)
        buf.putDouble(pose.pitchDeg)
        buf.putDouble(pose.rollDeg)
    }

    private fun readPose(buf: ByteBuffer): Pose = Pose(
        xCm = buf.double,
        yCm = buf.double,
        zCm = buf.double,
        yawDeg = buf.double,
        pitchDeg = buf.double,
        rollDeg = buf.double,
    )
}
