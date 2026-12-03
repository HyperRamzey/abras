package com.abras.track

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import com.abras.track.core.CameraThreadGate
import com.abras.track.core.DeviceProfile
import com.abras.track.core.Endpoint
import com.abras.track.core.FrameCodec
import com.abras.track.core.LumaFrame
import com.abras.track.core.ModeB
import com.abras.track.core.ModelPoseEstimator
import com.abras.track.core.PoseEstimator
import com.abras.track.core.PoseEstimatorFactory
import com.abras.track.core.PoseEstimatorLifecycle
import com.abras.track.core.PoseInput
import com.abras.track.core.ProfileStore
import com.abras.track.core.ServerConfig
import java.io.File
import java.util.Locale

/**
 * Capture activity.
 *
 * Loads a device profile (intent extra, then the saved profile in `filesDir`, then the shipped
 * generic default), previews the camera, meters the face-ROI luma for manual AE, and streams
 * pose records to the configured TCP endpoint. With `pose.enabled` and both model assets plus
 * ONNX Runtime present, [PoseEstimatorFactory] builds the Phase 3 YuNet + HFHPE + 1-euro
 * pipeline; otherwise the Phase 2 identity source keeps camera, AE and transport running.
 */
class CaptureActivity : Activity() {
    private lateinit var profile: DeviceProfile
    private lateinit var profileFile: File
    private lateinit var surfaceView: SurfaceView
    private lateinit var statusView: TextView
    private lateinit var addressEdit: EditText
    private lateinit var startButton: Button
    private lateinit var stopButton: Button

    private lateinit var poseEstimator: PoseEstimator
    private val ui = Handler(Looper.getMainLooper())
    private var camera: CameraController? = null
    private var poseTransport: TcpTransport? = null
    private var modeBSender: ModeBSender? = null

    /** Survives controller replacement so a restart cannot race the draining old thread. */
    private val cameraGate = CameraThreadGate()
    private var wanted = false
    private var surfaceReady = false
    private var frameCount = 0L
    private var lastUiNs = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        profileFile = File(filesDir, ProfileStore.FILE_NAME)
        profile = loadProfile()
        buildUi()
        poseEstimator = PoseEstimatorFactory.build(
            config = profile.pose,
            openModel = { path -> assets.open(path).use { it.readBytes() } },
            roi = profile.roi,
            onFallback = { reason ->
                Log.w(TAG, reason)
                status("pose: identity ($reason)")
            },
        )
        status(
            "profile: ${profile.name}\nfile: ${profileFile.absolutePath}\n" +
                "pose: ${if (poseEstimator.needsLuma) "models" else "identity"}",
        )
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA)
        }
    }

    override fun onPause() {
        stopStreaming()
        super.onPause()
    }

    override fun onDestroy() {
        stopStreaming()
        PoseEstimatorLifecycle.onDestroy(poseEstimator)
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_CAMERA) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            if (wanted) startStreaming()
        } else {
            wanted = false
            status("CAMERA permission denied; nothing can be streamed")
        }
    }

    // ---------------------------------------------------------------- profile

    private fun loadProfile(): DeviceProfile {
        val explicit = intent?.getStringExtra(EXTRA_PROFILE_PATH)
        if (explicit != null) {
            val loaded = ProfileStore.loadOrNull(File(explicit))
            if (loaded != null) {
                Log.i(TAG, "loaded profile from $explicit")
                return loaded
            }
            Log.w(TAG, "profile at $explicit is missing or invalid; falling back")
        }
        val stored = ProfileStore.loadOrNull(profileFile)
        if (stored != null) return stored

        // First run: seed the saved profile from the shipped generic default asset.
        val seeded = try {
            assets.open(ASSET_DEFAULT_PROFILE).bufferedReader().use { reader ->
                DeviceProfile.fromJsonString(reader.readText())
            }
        } catch (e: Exception) {
            Log.w(TAG, "bundled default profile unreadable, using code defaults", e)
            DeviceProfile.default()
        }
        ProfileStore.save(profileFile, seeded)
        return seeded
    }

    private fun saveProfile() {
        val address = addressEdit.text.toString().trim()
        val updated = try {
            profile.copy(server = ServerConfig(address, profile.server.reportConfidence))
        } catch (e: IllegalArgumentException) {
            status("invalid address: ${e.message}")
            return
        }
        try {
            ProfileStore.save(profileFile, updated)
            profile = updated
            status("profile saved to ${profileFile.absolutePath}")
        } catch (e: Exception) {
            status("save failed: ${e.message}")
        }
    }

    // ------------------------------------------------------------------- UI

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
        }

        surfaceView = SurfaceView(this)
        surfaceView.holder.addCallback(surfaceCallback)
        root.addView(surfaceView, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))

        statusView = TextView(this).apply {
            setTextColor(Color.WHITE)
            setBackgroundColor(0xCC000000.toInt())
            textSize = 12f
            setPadding(24, 12, 24, 12)
        }
        root.addView(statusView, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val addressRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        addressEdit = EditText(this).apply {
            setText(profile.server.address)
            hint = "tcp://127.0.0.1:4242"
            setSingleLine()
        }
        addressRow.addView(addressEdit, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        val saveButton = Button(this).apply { text = "Save" }
        saveButton.setOnClickListener { saveProfile() }
        addressRow.addView(saveButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        root.addView(addressRow)

        val buttonRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        startButton = Button(this).apply { text = "Start" }
        startButton.setOnClickListener { startStreaming() }
        stopButton = Button(this).apply { text = "Stop"; isEnabled = false }
        stopButton.setOnClickListener { stopStreaming() }
        buttonRow.addView(startButton, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        buttonRow.addView(stopButton, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        root.addView(buttonRow)

        setContentView(root)
    }

    private val surfaceCallback = object : SurfaceHolder.Callback {
        override fun surfaceCreated(holder: SurfaceHolder) {
            surfaceReady = true
            if (wanted) startStreaming()
        }

        override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) = Unit

        override fun surfaceDestroyed(holder: SurfaceHolder) {
            surfaceReady = false
            stopStreaming()
        }
    }

    // ------------------------------------------------------------ streaming

    private fun startStreaming() {
        if (camera != null) return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            wanted = true
            status("waiting for CAMERA permission")
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA)
            return
        }
        if (!surfaceReady) {
            wanted = true
            status("waiting for the preview surface")
            return
        }
        wanted = false

        val server = try {
            Endpoint.parse(profile.server.address)
        } catch (e: IllegalArgumentException) {
            status("invalid server address: ${e.message}")
            return
        }
        poseTransport = TcpTransport(server)

        modeBSender = if (profile.modeB.enabled) {
            try {
                ModeBSender(Endpoint.parse(profile.modeB.address)).also { it.start() }
            } catch (e: IllegalArgumentException) {
                status("invalid Mode B address: ${e.message}")
                poseTransport?.close()
                poseTransport = null
                return
            }
        } else {
            null
        }

        (poseEstimator as? ModelPoseEstimator)?.recenter()
        val controller = CameraController(
            this,
            profile,
            surfaceView.holder.surface,
            frameListener,
            copyLuma = poseEstimator.needsLuma,
            gate = cameraGate,
        )
        if (!controller.start()) {
            // The previous session's thread is still draining. Running a second camera
            // pipeline would deliver a second frame stream through the same listener.
            poseTransport?.close()
            poseTransport = null
            modeBSender?.stop()
            modeBSender = null
            startButton.isEnabled = true
            stopButton.isEnabled = false
            status("previous camera session is still shutting down; press Start again")
            return
        }
        camera = controller
        startButton.isEnabled = false
        stopButton.isEnabled = true
        status(
            "starting camera (profile ${profile.name}, " +
                "pose ${if (poseEstimator.needsLuma) "models" else "identity"})",
        )
    }

    private fun stopStreaming() {
        wanted = false
        camera?.stop()
        camera = null
        poseTransport?.close()
        poseTransport = null
        modeBSender?.stop()
        modeBSender = null
        startButton.isEnabled = true
        stopButton.isEnabled = false
    }

    private val frameListener = object : CameraController.Listener {
        override fun onCameraOpened(cameraId: String) {
            status("camera $cameraId open")
        }

        override fun onFrame(frame: FrameResult) {
            frameCount++
            val luma = frame.yPlane?.let { LumaFrame(frame.width, frame.height, it) }
            val record = poseEstimator.estimate(
                PoseInput(frame.timestampNs, frame.yMean, null, luma),
            )
            if (record != null) {
                poseTransport?.send(FrameCodec.encode(record, profile.server.reportConfidence))
            }
            frame.yPlane?.let { y ->
                modeBSender?.offer(
                    ModeB.encode(frame.frameId, frame.timestampNs, frame.width, frame.height, y),
                )
            }

            val now = System.nanoTime()
            if (now - lastUiNs >= UI_PERIOD_NS) {
                lastUiNs = now
                val count = frameCount
                val ae = frame.ae
                val dropped = modeBSender?.droppedCount ?: 0L
                status(
                    String.format(
                        Locale.US,
                        "frames %d  y %.1f  %s iso %d  exp %.2f ms  %dx%d%s",
                        count,
                        frame.yMean,
                        ae.mode,
                        ae.iso,
                        ae.exposureNs / 1e6,
                        frame.width,
                        frame.height,
                        if (dropped > 0) "  modeB drops $dropped" else "",
                    ),
                )
            }
        }

        override fun onError(message: String, error: Throwable?) {
            Log.e(TAG, message, error)
            status("error: $message" + (error?.message?.let { " ($it)" } ?: ""))
        }
    }

    private fun status(text: String) {
        Log.i(TAG, text)
        ui.post { statusView.text = text }
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        // A new profile path only takes effect on the next launch, like the spec's startup load.
        Log.i(TAG, "new intent received; restart the app to load a different profile")
    }

    companion object {
        private const val TAG = "abras-capture"
        private const val REQUEST_CAMERA = 1
        private const val UI_PERIOD_NS = 250_000_000L
        private const val ASSET_DEFAULT_PROFILE = "default-profile.json"

        /** Absolute path of a JSON profile to load at startup instead of the saved one. */
        const val EXTRA_PROFILE_PATH = "com.abras.track.PROFILE_PATH"
    }
}
