package com.abras.track

import android.util.Log
import com.abras.track.core.Endpoint
import com.abras.track.core.ReconnectBackoff
import java.io.IOException
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit

/**
 * Minimal blocking TCP client for the pose stream, with lazy connect and a bounded
 * exponential reconnect.
 *
 * One writer thread per instance (the camera thread for pose records, the Mode B sender thread
 * for frames). Locking rule: [lock] guards connection state and the backoff schedule only; a
 * blocking `connect` or `write` never runs while the lock is held. [close] therefore always
 * runs without waiting for a writer: it closes the socket (and any connect in progress), which
 * aborts a stalled write on the writer thread instead of blocking the caller (the UI thread on
 * Stop). A closed transport is terminal and never reconnects; a new streaming session
 * constructs a new instance, whose first send attempts immediately.
 *
 * A write that makes no progress for [writeTimeoutMs] is dropped: records are written in
 * [WRITE_CHUNK_BYTES] chunks and the deadline re-arms after every completed chunk, so a slow
 * but progressing link delivers a whole large record while a dead peer still aborts a chunk
 * within the timeout. The watchdog closes the socket, the record is reported as unsent, and
 * the reconnect schedule is armed. This bounds how long a stalled link can hold the writer
 * thread (and therefore the camera thread or the Mode B queue) while the host is alive but
 * not reading.
 *
 * A failed connect or write drops the socket; the next send after the current
 * [ReconnectBackoff] delay (250 ms, doubling to a 2 s cap) reconnects. A successful connect
 * resets the schedule.
 *
 * The PC side is reached through `adb reverse tcp:4242 tcp:4242` (the app is the client,
 * so the device loopback port is reversed into the host listener).
 */
class TcpTransport(
    private val endpoint: Endpoint,
    private val nowNs: () -> Long = System::nanoTime,
    private val backoff: ReconnectBackoff = ReconnectBackoff(),
    private val warn: (String) -> Unit = { Log.w(TAG, it) },
    /** Drop a chunk whose write makes no progress for this long (0 disables the watchdog). */
    private val writeTimeoutMs: Long = WRITE_TIMEOUT_MS,
) {
    private val lock = Any()
    private var socket: Socket? = null
    private var stream: OutputStream? = null
    private var pending: Socket? = null
    private var nextAttemptNs = 0L
    private var closed = false

    /** TCP connect attempts since construction; diagnostics and the JVM schedule tests. */
    var connectionAttempts: Long = 0L
        private set

    fun send(bytes: ByteArray): Boolean {
        val out = writeTarget() ?: return false
        var watchdog = armWriteTimeout(out)
        return try {
            // Chunk the record and re-arm the deadline after each completed chunk: the timeout
            // bounds a stall, not the total time a large record spends on a slow link.
            var offset = 0
            while (offset < bytes.size) {
                val count = minOf(WRITE_CHUNK_BYTES, bytes.size - offset)
                out.write(bytes, offset, count)
                offset += count
                watchdog?.cancel(false)
                watchdog = if (offset < bytes.size) armWriteTimeout(out) else null
            }
            out.flush()
            true
        } catch (e: IOException) {
            writeFailed("write to $endpoint failed: ${e.message}")
            false
        } finally {
            watchdog?.cancel(false)
        }
    }

    /** The stream for this record, connecting when the backoff gate is due. Never under I/O. */
    private fun writeTarget(): OutputStream? {
        synchronized(lock) {
            if (closed) return null
            stream?.let { return it }
            if (pending != null || nowNs() < nextAttemptNs) return null
        }
        return open()
    }

    private fun open(): OutputStream? {
        val s = Socket()
        synchronized(lock) {
            if (closed || stream != null || pending != null || nowNs() < nextAttemptNs) {
                closeQuietly(s)
                return null
            }
            connectionAttempts++
            pending = s
        }
        return try {
            s.tcpNoDelay = true
            s.connect(InetSocketAddress(endpoint.host, endpoint.port), CONNECT_TIMEOUT_MS)
            val out = s.getOutputStream()
            synchronized(lock) {
                pending = null
                if (closed) {
                    closeQuietly(s)
                    null
                } else {
                    socket = s
                    stream = out
                    backoff.reset()
                    nextAttemptNs = 0L
                    out
                }
            }
        } catch (e: IOException) {
            synchronized(lock) {
                if (pending === s) pending = null
                if (!closed) scheduleReconnectLocked("connect $endpoint failed: ${e.message}")
            }
            closeQuietly(s)
            null
        }
    }

    /** Close the socket and gate the next attempt behind the current backoff delay. */
    private fun writeFailed(message: String) {
        synchronized(lock) {
            if (closed) return // close() already tore the session down; no reconnect
            scheduleReconnectLocked(message)
        }
    }

    private fun scheduleReconnectLocked(message: String) {
        // State first, warning last: a throwing warn sink must not leave the socket open.
        closeSocketLocked()
        nextAttemptNs = nowNs() + backoff.nextDelayNs()
        warn(message)
    }

    /**
     * Abort [out] if it is still the current stream after the deadline. Armed once per chunk
     * and cancelled as each chunk completes, so the deadline measures progress. The writer's
     * IOException handler arms the reconnect schedule, so the delay advances exactly once.
     */
    private fun armWriteTimeout(out: OutputStream): ScheduledFuture<*>? {
        if (writeTimeoutMs <= 0L) return null
        return WATCHDOG.schedule(
            {
                synchronized(lock) {
                    if (!closed && stream === out) {
                        closeSocketLocked()
                        warn(
                            "write to $endpoint made no progress in $writeTimeoutMs ms; " +
                                "dropping the connection",
                        )
                    }
                }
            },
            writeTimeoutMs,
            TimeUnit.MILLISECONDS,
        )
    }

    /** Drop the connection. Terminal: the instance never reconnects after this call. */
    fun close() {
        synchronized(lock) {
            closed = true
            closeSocketLocked()
            pending?.let { closeQuietly(it) }
            pending = null
            nextAttemptNs = 0L
            backoff.reset()
        }
    }

    private fun closeSocketLocked() {
        try {
            stream?.close()
        } catch (_: IOException) {
        }
        try {
            socket?.close()
        } catch (_: IOException) {
        }
        stream = null
        socket = null
    }

    private fun closeQuietly(socket: Socket) {
        try {
            socket.close()
        } catch (_: IOException) {
        }
    }

    companion object {
        internal const val TAG = "abras-net"
        private const val CONNECT_TIMEOUT_MS = 1000
        internal const val WRITE_TIMEOUT_MS = 1_000L

        /**
         * Progress granularity for a record write: the deadline re-arms after every completed
         * chunk, so this and [WRITE_TIMEOUT_MS] bound the slowest sustainable drain rate
         * (chunk / timeout = 64 KiB/s with the defaults).
         */
        internal const val WRITE_CHUNK_BYTES = 64 * 1024

        /** One daemon thread for every transport's write deadline; tasks are tiny. */
        private val WATCHDOG = ScheduledThreadPoolExecutor(1) { task ->
            Thread(task, "abras-net-timeout").apply { isDaemon = true }
        }.apply { removeOnCancelPolicy = true }
    }
}
