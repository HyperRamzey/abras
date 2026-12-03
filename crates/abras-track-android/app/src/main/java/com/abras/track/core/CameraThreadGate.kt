package com.abras.track.core

/**
 * Start/stop gate for the camera `HandlerThread`.
 *
 * `stop()` posts a teardown message and then drains the thread with `quitSafely()`, so the
 * thread can still deliver queued frames after `stop()` returns. A restart that started a
 * second pipeline while the old thread was draining would run two camera sessions through the
 * same frame listener (duplicate records, `frame_id` restarting at zero). This gate keeps the
 * old thread recorded until it has actually exited; a start is refused while it is alive.
 *
 * Pure JVM state so the invariant can be unit-tested without an Android runtime.
 */
class CameraThreadGate {

    private var thread: Thread? = null

    /** True while the recorded camera thread has not exited yet. */
    @Synchronized
    fun isDraining(): Boolean = thread?.isAlive == true

    /**
     * Record [thread] as the active camera thread. Returns false, recording nothing, when a
     * previous thread is still alive; the caller must not start a second pipeline then.
     */
    @Synchronized
    fun begin(thread: Thread): Boolean {
        val old = this.thread
        if (old != null && old.isAlive) return false
        this.thread = thread
        return true
    }

    /** Clear the slot for [thread] only once that thread has exited. */
    @Synchronized
    fun end(thread: Thread?) {
        if (this.thread === thread && (thread == null || !thread.isAlive)) {
            this.thread = null
        }
    }

    /** The recorded thread, live or dead; diagnostics and tests. */
    @Synchronized
    fun current(): Thread? = thread
}
