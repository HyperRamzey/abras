package com.abras.track

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import com.abras.track.core.AeController
import com.abras.track.core.AeOutput
import com.abras.track.core.CameraSelection
import com.abras.track.core.CameraThreadGate
import com.abras.track.core.DeviceProfile
import com.abras.track.core.RoiMath
import java.util.concurrent.Executor

/** One delivered frame: the metered luma, the AE decision applied next, and optional raw Y. */
data class FrameResult(
    val frameId: Int,
    val timestampNs: Long,
    val yMean: Double,
    val ae: AeOutput,
    val width: Int,
    val height: Int,
    /**
     * Y plane (width * height, row-major, no padding) when Mode B is enabled or the pose
     * pipeline needs luma, else null.
     */
    val yPlane: ByteArray?,
)

/**
 * Camera2 capture core.
 *
 * - `YUV_420_888` [ImageReader] with `maxImages = 3`, `acquireLatestImage()` only.
 * - `CONTROL_AE_MODE_OFF`: ISO, exposure time and frame duration are driven by [AeController]
 *   from the face-ROI luma mean of each frame.
 * - `CONTROL_AF_MODE_OFF` + `LENS_FOCUS_DISTANCE` when the profile locks focus.
 * - Camera id comes from [CameraSelection], never from a hardcoded device value.
 *
 * Everything runs on one private [HandlerThread]; frames are delivered there and the activity
 * only does transport writes and a throttled UI update.
 */
class CameraController(
    private val context: Context,
    private val profile: DeviceProfile,
    private val previewSurface: Surface,
    private val listener: Listener,
    /** Copy the packed Y plane even when Mode B is off (the Phase 3 detector needs it). */
    private val copyLuma: Boolean = false,
    /**
     * Shared across controller instances: a replacement controller must see the previous
     * session's thread while it drains, or a restart runs two camera pipelines at once.
     */
    private val gate: CameraThreadGate = CameraThreadGate(),
) {
    interface Listener {
        fun onCameraOpened(cameraId: String)
        fun onFrame(frame: FrameResult)
        fun onError(message: String, error: Throwable?)
    }

    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private val ae = AeController(profile.ae)
    private var lastTimestampNs = 0L
    private var frameId = 0

    @Volatile
    private var stopping = false

    /** UI-thread only: makes a repeated stop (onPause + surfaceDestroyed) a no-op. */
    private var stopped = false

    /**
     * Start the camera pipeline. Returns false without touching the camera when the previous
     * session's thread is still draining: a second pipeline would deliver a second frame
     * stream through the same listener.
     */
    fun start(): Boolean {
        if (gate.isDraining()) {
            Log.w(TAG, "previous camera thread is still draining; refusing a second pipeline")
            return false
        }
        stopping = false
        stopped = false
        val t = HandlerThread("abras-camera").also { it.start() }
        if (!gate.begin(t)) {
            t.quitSafely()
            return false
        }
        thread = t
        val h = Handler(t.looper)
        handler = h
        h.post { openCamera() }
        return true
    }

    fun stop() {
        if (stopped) return
        stopped = true
        stopping = true
        handler?.post { closeInternal() }
        val t = thread
        t?.quitSafely()
        // quitSafely drains the messages already queued (pending frames and closeInternal)
        // before the looper exits. Join so the caller's next step - closing the pose
        // estimator and the TCP transports in stopStreaming() - cannot overlap an in-flight
        // estimate()/send() on this thread. The bound covers the transport's 1 s connect
        // timeout inside a frame.
        if (t != null) {
            try {
                t.join(STOP_JOIN_TIMEOUT_MS)
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            if (t.isAlive) {
                Log.w(TAG, "camera thread still draining after $STOP_JOIN_TIMEOUT_MS ms")
            }
        }
        gate.end(t)
        // Keep the reference while the old thread drains: start() must refuse a restart, not
        // null the state under a live thread and let a second pipeline begin.
        if (!gate.isDraining()) {
            thread = null
            handler = null
        }
    }

    private fun openCamera() {
        if (stopping) return
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val available = try {
            manager.cameraIdList.toList()
        } catch (e: CameraAccessException) {
            listener.onError("cannot enumerate cameras", e)
            return
        }
        val id = CameraSelection.choose(profile.camera, available)
        if (id == null) {
            listener.onError("no camera exposed (ids=$available)", null)
            return
        }
        Log.i(TAG, "opening camera id=$id (available=$available, profile=${profile.name})")
        try {
            manager.openCamera(id, deviceCallback, handler)
        } catch (e: CameraAccessException) {
            listener.onError("openCamera($id) failed", e)
        } catch (e: IllegalArgumentException) {
            listener.onError("camera id $id was rejected by the service", e)
        } catch (e: SecurityException) {
            listener.onError("CAMERA permission missing", e)
        }
    }

    @Suppress("DEPRECATION")
    private fun createReaderAndSession() {
        val device = device ?: return
        val stream = profile.stream
        val r = ImageReader.newInstance(stream.width, stream.height, ImageFormat.YUV_420_888, 3)
        r.setOnImageAvailableListener({ onImageAvailable(it) }, handler)
        reader = r
        val surfaces = listOf(previewSurface, r.surface)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val executor = Executor { command -> handler?.post(command) }
                val outputs = surfaces.map { OutputConfiguration(it) }
                val config = SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    outputs,
                    executor,
                    sessionCallback,
                )
                device.createCaptureSession(config)
            } else {
                device.createCaptureSession(surfaces, sessionCallback, handler)
            }
        } catch (e: CameraAccessException) {
            listener.onError("createCaptureSession failed", e)
        }
    }

    private fun onImageAvailable(r: ImageReader) {
        val image = r.acquireLatestImage() ?: return
        try {
            if (image.format != ImageFormat.YUV_420_888) {
                listener.onError("unexpected image format ${image.format}", null)
                return
            }
            val plane = image.planes[0]
            val rect = RoiMath.toPixels(profile.roi, image.width, image.height)
            val yMean = RoiMath.meanY(plane.buffer, plane.rowStride, plane.pixelStride, rect)
            val timestampNs = image.timestamp
            val dt = if (lastTimestampNs == 0L) {
                NOMINAL_DT_S
            } else {
                ((timestampNs - lastTimestampNs).coerceAtLeast(1_000_000L) / 1e9)
                    .coerceAtMost(1.0)
            }
            lastTimestampNs = timestampNs
            val output = ae.update(yMean, dt)
            val yPlane = if (copyLuma || profile.modeB.enabled) copyY(image) else null
            listener.onFrame(
                FrameResult(frameId++, timestampNs, yMean, output, image.width, image.height, yPlane),
            )
            submit(output)
        } catch (t: Throwable) {
            listener.onError("frame processing failed", t)
        } finally {
            image.close()
        }
    }

    private fun submit(output: AeOutput) {
        val s = session ?: return
        try {
            s.setRepeatingRequest(buildRequest(output), null, handler)
        } catch (e: CameraAccessException) {
            listener.onError("setRepeatingRequest failed", e)
        }
    }

    private fun buildRequest(output: AeOutput): CaptureRequest {
        val device = device ?: error("no camera device")
        val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        builder.addTarget(previewSurface)
        reader?.surface?.let { builder.addTarget(it) }
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, output.iso)
        builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, output.exposureNs)
        builder.set(CaptureRequest.SENSOR_FRAME_DURATION, output.frameDurationNs)
        if (profile.focus.lockAfAtStart) {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, profile.focus.fixedDiopter)
        }
        builder.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
        return builder.build()
    }

    /** Copy the Y plane out of the Image, honouring row/pixel stride padding. */
    private fun copyY(image: Image): ByteArray {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val w = image.width
        val h = image.height
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val out = ByteArray(w * h)
        if (pixelStride == 1 && rowStride == w) {
            buffer.get(out, 0, w * h)
            return out
        }
        for (row in 0 until h) {
            val base = row * rowStride
            if (pixelStride == 1) {
                buffer.position(base)
                buffer.get(out, row * w, w)
            } else {
                for (col in 0 until w) {
                    out[row * w + col] = buffer.get(base + col * pixelStride)
                }
            }
        }
        return out
    }

    private fun closeInternal() {
        try {
            session?.stopRepeating()
        } catch (_: Exception) {
        }
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
        try {
            device?.close()
        } catch (_: Exception) {
        }
        device = null
        try {
            reader?.close()
        } catch (_: Exception) {
        }
        reader = null
    }

    private val deviceCallback = object : CameraDevice.StateCallback() {
        override fun onOpened(camera: CameraDevice) {
            if (stopping) {
                camera.close()
                return
            }
            device = camera
            listener.onCameraOpened(camera.id)
            createReaderAndSession()
        }

        override fun onDisconnected(camera: CameraDevice) {
            camera.close()
            device = null
            listener.onError("camera ${camera.id} disconnected", null)
        }

        override fun onError(camera: CameraDevice, error: Int) {
            camera.close()
            device = null
            listener.onError("camera ${camera.id} error $error", null)
        }
    }

    private val sessionCallback = object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(session: CameraCaptureSession) {
            if (stopping) return
            this@CameraController.session = session
            submit(ae.initialOutput())
        }

        override fun onConfigureFailed(session: CameraCaptureSession) {
            listener.onError("capture session configuration failed", null)
        }
    }

    companion object {
        private const val TAG = "abras-camera"
        private const val NOMINAL_DT_S = 1.0 / 30.0

        /** Upper bound on the stop() drain join; typical drain is one frame of inference. */
        private const val STOP_JOIN_TIMEOUT_MS = 2_000L
    }
}
