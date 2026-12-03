package com.abras.track

import android.util.Log
import com.abras.track.core.Endpoint
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Sends Mode B raw-Y records from a dedicated thread so a slow socket never stalls the camera
 * thread. The queue holds two records; when the socket cannot keep up, the oldest queued frame
 * is dropped and counted, keeping latency bounded instead of growing the backlog.
 */
class ModeBSender(
    endpoint: Endpoint,
    warn: (String) -> Unit = { Log.w(TcpTransport.TAG, it) },
) {
    private val queue = ArrayBlockingQueue<ByteArray>(2)
    private val transport = TcpTransport(endpoint, warn = warn)
    private val dropped = AtomicLong()

    @Volatile
    private var running = false
    private var thread: Thread? = null

    fun start() {
        if (running) return
        running = true
        thread = Thread {
            while (running || queue.isNotEmpty()) {
                val bytes = try {
                    queue.poll(POLL_MS, TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    null
                } ?: continue
                if (!transport.send(bytes)) dropped.incrementAndGet()
            }
            transport.close()
        }.apply {
            name = "abras-modeb"
            isDaemon = true
            start()
        }
    }

    fun offer(record: ByteArray) {
        if (queue.offer(record)) return
        // Queue full: drop the oldest queued record so latency stays bounded, and count it.
        queue.poll()
        dropped.incrementAndGet()
        // With one producer the freed slot accepts `record`; keep the guard for a lost race.
        if (!queue.offer(record)) dropped.incrementAndGet()
    }

    fun stop() {
        running = false
        thread?.join(1500)
        thread = null
        transport.close()
    }

    /** Records lost to queue overflow or socket failure since construction. */
    val droppedCount: Long get() = dropped.get()

    companion object {
        private const val POLL_MS = 100L
    }
}
