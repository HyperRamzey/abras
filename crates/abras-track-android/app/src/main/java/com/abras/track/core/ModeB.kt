package com.abras.track.core

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Parsed Mode B header. [frameBytes] is the Y payload size that must follow the header. */
data class ModeBHeader(
    val width: Int,
    val height: Int,
    val frameId: Int,
    val timestampNs: Long,
) {
    val frameBytes: Int get() = width * height
}

/**
 * Mode B raw-Y stream framing (the wire contract; no host-side implementation exists in-tree):
 *
 * ```
 * magic        u32 LE   = 0x424D4241  (bytes 'A','B','M','B')
 * width        u16 LE
 * height       u16 LE
 * frame_id     u32 LE
 * timestamp_ns u64 LE
 * Y plane      width * height bytes, row-major, no padding, no UV
 * ```
 *
 * The header is 20 bytes. The stream is one-way (phone -> PC); there is no ack.
 */
object ModeB {
    /** Bytes 'A','B','M','B' read as a little-endian u32. */
    const val MAGIC: Int = 0x424D4241
    const val HEADER_BYTES: Int = 20

    /**
     * The pre-rename magic (`0x424D3647`). It is never written or accepted
     * unless the test-only sabotage switch below is an explicit affirmative.
     */
    private const val PRE_RENAME_MAGIC: Int = 0x424D3647

    /**
     * Sabotage predicate (test-only): only the exact strings `1` and `true`
     * restore the pre-rename magic. `0`, `false`, empty, or any other value
     * keeps the release magic, so a gate or profiling matrix that exports every
     * sabotage flag as `0` cannot perturb the wire format.
     */
    internal fun preRenameMagicEnabled(value: String?): Boolean =
        value == "1" || value == "true"

    /** The sabotage switch, read once per process (like the Rust legs). */
    private val preRenameMagic: Boolean by lazy {
        preRenameMagicEnabled(System.getenv("ABRAS_SABOTAGE_MODEB_OLD_MAGIC"))
    }

    /** The magic this process writes and accepts. */
    private fun magic(): Int = if (preRenameMagic) PRE_RENAME_MAGIC else MAGIC

    fun encode(
        frameId: Int,
        timestampNs: Long,
        width: Int,
        height: Int,
        yPlane: ByteArray,
    ): ByteArray {
        require(width in 1..0xFFFF && height in 1..0xFFFF) {
            "Mode B dimensions must fit u16, got ${width}x$height"
        }
        require(yPlane.size == width * height) {
            "Mode B Y plane is ${yPlane.size} bytes, expected ${width * height}"
        }
        val out = ByteBuffer.allocate(HEADER_BYTES + yPlane.size).order(ByteOrder.LITTLE_ENDIAN)
        out.putInt(magic())
        out.putShort(width.toShort())
        out.putShort(height.toShort())
        out.putInt(frameId)
        out.putLong(timestampNs)
        out.put(yPlane)
        return out.array()
    }

    /** Returns null for a short buffer or a wrong magic; does not require the payload yet. */
    fun decodeHeader(bytes: ByteArray): ModeBHeader? {
        if (bytes.size < HEADER_BYTES) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.int != magic()) return null
        val width = buf.short.toInt() and 0xFFFF
        val height = buf.short.toInt() and 0xFFFF
        if (width == 0 || height == 0) return null
        val frameId = buf.int
        val timestampNs = buf.long
        return ModeBHeader(width, height, frameId, timestampNs)
    }

    /** Total bytes of one full Mode B record (header + Y plane). */
    fun recordBytes(header: ModeBHeader): Int = HEADER_BYTES + header.frameBytes
}
