package com.abras.track.core

import org.json.JSONObject

/**
 * Device profile: every device-, camera- and sensor-specific choice lives here.
 *
 * The built-in defaults are generic on purpose (standard logical camera 0, 640x480, 30 fps,
 * 0.5 m fixed focus). A profile that names a physical camera id or an alternate package is
 * device-specific and is loaded from a file; the app never hardcodes such a value.
 */
data class DeviceProfile(
    val name: String = "generic-default",
    val camera: CameraConfig = CameraConfig(),
    val stream: StreamSize = StreamSize(),
    val ae: AeConfig = AeConfig(),
    val focus: FocusConfig = FocusConfig(),
    val roi: RoiConfig = RoiConfig(),
    val server: ServerConfig = ServerConfig(),
    val modeB: ModeBConfig = ModeBConfig(),
    val pose: PoseConfig = PoseConfig(),
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("name", name)
        put("camera", camera.toJson())
        put("stream", stream.toJson())
        put("ae", ae.toJson())
        put("focus", focus.toJson())
        put("roi", roi.toJson())
        put("server", server.toJson())
        put("mode_b", modeB.toJson())
        put("pose", pose.toJson())
    }

    fun toJsonString(pretty: Boolean = true): String =
        if (pretty) toJson().toString(2) else toJson().toString()

    companion object {
        fun default(): DeviceProfile = DeviceProfile()

        fun fromJson(json: JSONObject): DeviceProfile = DeviceProfile(
            name = json.optString("name", "generic-default"),
            camera = CameraConfig.fromJson(json.optJSONObject("camera") ?: JSONObject()),
            stream = StreamSize.fromJson(json.optJSONObject("stream") ?: JSONObject()),
            ae = AeConfig.fromJson(json.optJSONObject("ae") ?: JSONObject()),
            focus = FocusConfig.fromJson(json.optJSONObject("focus") ?: JSONObject()),
            roi = RoiConfig.fromJson(json.optJSONObject("roi") ?: JSONObject()),
            server = ServerConfig.fromJson(json.optJSONObject("server") ?: JSONObject()),
            modeB = ModeBConfig.fromJson(json.optJSONObject("mode_b") ?: JSONObject()),
            pose = PoseConfig.fromJson(json.optJSONObject("pose") ?: JSONObject()),
        )

        fun fromJsonString(text: String): DeviceProfile = fromJson(JSONObject(text))
    }
}

/** How the camera is chosen from the ids the CameraManager exposes. */
enum class CameraStrategy { LOGICAL, PHYSICAL_ID }

/**
 * Camera selection.
 *
 * Default: standard logical camera [logicalId] with [fallbackLogicalId] as the fallback.
 * [physicalCameraId] is honored only when [strategy] is [CameraStrategy.PHYSICAL_ID]; hidden
 * physical ids are device-specific and may still be rejected by the platform camera service.
 * [alternatePackage] is a documentation-only escape hatch: the applicationId must be rebuilt
 * with that package name for the platform to consider it; a config file cannot change it.
 */
data class CameraConfig(
    val strategy: CameraStrategy = CameraStrategy.LOGICAL,
    val logicalId: String = "0",
    val fallbackLogicalId: String = "1",
    val physicalCameraId: String? = null,
    val alternatePackage: String? = null,
) {
    init {
        require(logicalId.isNotBlank()) { "camera.logical_id must not be blank" }
        require(fallbackLogicalId.isNotBlank()) { "camera.fallback_logical_id must not be blank" }
        require(strategy != CameraStrategy.PHYSICAL_ID || !physicalCameraId.isNullOrBlank()) {
            "camera.strategy=physical_id requires camera.physical_camera_id"
        }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("strategy", if (strategy == CameraStrategy.PHYSICAL_ID) "physical_id" else "logical")
        put("logical_id", logicalId)
        put("fallback_logical_id", fallbackLogicalId)
        put("physical_camera_id", physicalCameraId ?: JSONObject.NULL)
        put("alternate_package", alternatePackage ?: JSONObject.NULL)
    }

    companion object {
        fun fromJson(json: JSONObject): CameraConfig {
            val strategy = when (val s = json.optString("strategy", "logical")) {
                "logical" -> CameraStrategy.LOGICAL
                "physical_id" -> CameraStrategy.PHYSICAL_ID
                else -> throw IllegalArgumentException("unknown camera.strategy: $s")
            }
            return CameraConfig(
                strategy = strategy,
                logicalId = json.optString("logical_id", "0"),
                fallbackLogicalId = json.optString("fallback_logical_id", "1"),
                physicalCameraId = json.stringOrNull("physical_camera_id"),
                alternatePackage = json.stringOrNull("alternate_package"),
            )
        }
    }
}

/** Stream size. The two options in the spec: 640x480 (default) and 960x720. */
data class StreamSize(val width: Int = 640, val height: Int = 480) {
    init {
        require(width > 0 && height > 0) { "stream size must be positive, got ${width}x$height" }
        require(isSupported(width, height)) {
            "unsupported stream size ${width}x$height (options: 640x480, 960x720)"
        }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("width", width)
        put("height", height)
    }

    companion object {
        fun isSupported(width: Int, height: Int): Boolean =
            (width == 640 && height == 480) || (width == 960 && height == 720)

        fun fromJson(json: JSONObject): StreamSize = StreamSize(
            width = json.optInt("width", 640),
            height = json.optInt("height", 480),
        )
    }
}

/** One AE mode row: ISO range, exposure-time range, frame duration and target luma. */
data class AeModeConfig(
    val isoMin: Int,
    val isoMax: Int,
    val exposureMinNs: Long,
    val exposureMaxNs: Long,
    val frameDurationNs: Long,
    val targetY: Double,
) {
    init {
        require(isoMin > 0 && isoMax >= isoMin) { "invalid ISO range $isoMin..$isoMax" }
        require(exposureMinNs > 0 && exposureMaxNs >= exposureMinNs) {
            "invalid exposure range $exposureMinNs..$exposureMaxNs ns"
        }
        require(frameDurationNs >= exposureMinNs + READOUT_MARGIN_NS) {
            "frame duration $frameDurationNs ns leaves no readout margin over the minimum exposure"
        }
        require(targetY > 0.0) { "target_y must be positive" }
    }

    /** Longest exposure that still leaves [READOUT_MARGIN_NS] inside the frame duration. */
    fun exposureCapNs(): Long =
        minOf(exposureMaxNs, frameDurationNs - READOUT_MARGIN_NS).coerceAtLeast(exposureMinNs)

    fun toJson(): JSONObject = JSONObject().apply {
        put("iso_min", isoMin)
        put("iso_max", isoMax)
        put("exposure_min_ns", exposureMinNs)
        put("exposure_max_ns", exposureMaxNs)
        put("frame_duration_ns", frameDurationNs)
        put("target_y", targetY)
    }

    companion object {
        const val READOUT_MARGIN_NS = 2_000_000L

        /** Per-field defaults from [defaults], so a profile may override a single row field. */
        fun fromJson(json: JSONObject, defaults: AeModeConfig): AeModeConfig = AeModeConfig(
            isoMin = json.optInt("iso_min", defaults.isoMin),
            isoMax = json.optInt("iso_max", defaults.isoMax),
            exposureMinNs = json.optLong("exposure_min_ns", defaults.exposureMinNs),
            exposureMaxNs = json.optLong("exposure_max_ns", defaults.exposureMaxNs),
            frameDurationNs = json.optLong("frame_duration_ns", defaults.frameDurationNs),
            targetY = json.optDouble("target_y", defaults.targetY),
        )
    }
}

/**
 * Three-mode AE table plus the mode-switch thresholds (with hysteresis) and the damping time
 * constant. The controller moves ISO and exposure together, logarithmically, inside the active
 * mode's ranges.
 */
data class AeConfig(
    val bright: AeModeConfig = AeModeConfig(
        isoMin = 100, isoMax = 800,
        exposureMinNs = 1_000_000, exposureMaxNs = 8_000_000,
        frameDurationNs = 33_333_333, targetY = 120.0,
    ),
    val dusk: AeModeConfig = AeModeConfig(
        isoMin = 200, isoMax = 3_200,
        exposureMinNs = 4_000_000, exposureMaxNs = 30_000_000,
        frameDurationNs = 33_333_333, targetY = 110.0,
    ),
    val dark: AeModeConfig = AeModeConfig(
        isoMin = 800, isoMax = 12_800,
        exposureMinNs = 10_000_000, exposureMaxNs = 90_000_000,
        frameDurationNs = 100_000_000, targetY = 100.0,
    ),
    val brightThresholdY: Double = 150.0,
    val darkThresholdY: Double = 60.0,
    val hysteresisY: Double = 8.0,
    val dampingTauS: Double = 0.5,
) {
    init {
        require(darkThresholdY + hysteresisY < brightThresholdY - hysteresisY) {
            "AE thresholds overlap: dark $darkThresholdY + h $hysteresisY >= bright " +
                "$brightThresholdY - h $hysteresisY"
        }
        require(dampingTauS > 0.0) { "damping_tau_s must be positive" }
    }

    fun modeConfig(mode: AeMode): AeModeConfig = when (mode) {
        AeMode.BRIGHT -> bright
        AeMode.DUSK -> dusk
        AeMode.DARK -> dark
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("bright", bright.toJson())
        put("dusk", dusk.toJson())
        put("dark", dark.toJson())
        put("bright_threshold_y", brightThresholdY)
        put("dark_threshold_y", darkThresholdY)
        put("hysteresis_y", hysteresisY)
        put("damping_tau_s", dampingTauS)
    }

    companion object {
        fun fromJson(json: JSONObject): AeConfig {
            val defaults = AeConfig()
            return AeConfig(
                bright = AeModeConfig.fromJson(json.optJSONObject("bright") ?: JSONObject(),
                    defaults.bright),
                dusk = AeModeConfig.fromJson(json.optJSONObject("dusk") ?: JSONObject(),
                    defaults.dusk),
                dark = AeModeConfig.fromJson(json.optJSONObject("dark") ?: JSONObject(),
                    defaults.dark),
                brightThresholdY = json.optDouble("bright_threshold_y", defaults.brightThresholdY),
                darkThresholdY = json.optDouble("dark_threshold_y", defaults.darkThresholdY),
                hysteresisY = json.optDouble("hysteresis_y", defaults.hysteresisY),
                dampingTauS = json.optDouble("damping_tau_s", defaults.dampingTauS),
            )
        }
    }
}

/** Fixed focus expressed in diopters (1 / distance in metres); optionally locked at start. */
data class FocusConfig(
    val fixedDiopter: Float = 2.0f,
    val lockAfAtStart: Boolean = true,
) {
    init {
        // 0 diopters is infinity, matching Camera2's LENS_FOCUS_DISTANCE convention.
        require(fixedDiopter >= 0.0f) { "focus.fixed_diopter must be non-negative" }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("fixed_diopter", fixedDiopter.toDouble())
        put("lock_af_at_start", lockAfAtStart)
    }

    companion object {
        fun fromJson(json: JSONObject): FocusConfig {
            val defaults = FocusConfig()
            return FocusConfig(
                fixedDiopter = json.optDouble("fixed_diopter", defaults.fixedDiopter.toDouble())
                    .toFloat(),
                lockAfAtStart = json.optBoolean("lock_af_at_start", defaults.lockAfAtStart),
            )
        }
    }
}

/** TCP endpoint for pose records (Mode A) or the raw-Y stream (Mode B). */
data class ServerConfig(
    val address: String = "tcp://127.0.0.1:4242",
    val reportConfidence: Boolean = true,
) {
    init {
        Endpoint.parse(address)
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("address", address)
        put("report_confidence", reportConfidence)
    }

    companion object {
        fun fromJson(json: JSONObject): ServerConfig {
            val defaults = ServerConfig()
            return ServerConfig(
                address = json.optString("address", defaults.address),
                reportConfidence = json.optBoolean("report_confidence", defaults.reportConfidence),
            )
        }
    }
}

/** Mode B raw-Y stream endpoint. Disabled by default; the PC side opts in. */
data class ModeBConfig(
    val enabled: Boolean = false,
    val address: String = "tcp://127.0.0.1:4243",
) {
    init {
        Endpoint.parse(address)
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("enabled", enabled)
        put("address", address)
    }

    companion object {
        fun fromJson(json: JSONObject): ModeBConfig {
            val defaults = ModeBConfig()
            return ModeBConfig(
                enabled = json.optBoolean("enabled", defaults.enabled),
                address = json.optString("address", defaults.address),
            )
        }
    }
}

/**
 * Phase 3 pose pipeline. Disabled by default: the HFHPE weights are operator-supplied and
 * not redistributable (see `assets/models/README.md`), so a generic install runs the
 * Phase 2 [IdentityPoseEstimator]. The ONNX Runtime AAR itself is a normal build
 * dependency; `pose.enabled` remains the runtime gate.
 *
 * [detectorModel] and [poseModel] are asset paths. [detectorInputPx] must be a multiple of
 * 32 (the YuNet stride divisor). Translation is relative to the first accepted detection:
 * [horizontalFovDeg] and [faceWidthM] turn the face-box width into metres, and the axis
 * signs are pinned here because the OpenTrack wire convention (positive yaw = turn right,
 * positive x = right, positive y = up) is not the model's camera-view convention.
 */
data class PoseConfig(
    val enabled: Boolean = false,
    val detectorModel: String = "models/face_detection_yunet_2026may.onnx",
    val poseModel: String = "models/hfhpe_vitt_ypr_kappa_128.onnx",
    val detectorInputPx: Int = 320,
    /** HFHPE input side: 128 for `hfhpe_vitt_ypr_kappa_128`, 64 for the 64 px export. */
    val poseInputPx: Int = 128,
    val scoreThreshold: Double = 0.6,
    val nmsThreshold: Double = 0.3,
    val minFacePx: Double = 40.0,
    val roiExpand: Double = 0.25,
    val headMargin: Double = 0.25,
    val horizontalFovDeg: Double = 60.0,
    val faceWidthM: Double = 0.15,
    val minCutoffHz: Double = 0.8,
    val beta: Double = 0.04,
    val derivativeCutoffHz: Double = 1.0,
    val yawSign: Double = 1.0,
    val pitchSign: Double = 1.0,
    val rollSign: Double = 1.0,
) {
    init {
        require(detectorModel.isNotBlank()) { "pose.detector_model must not be blank" }
        require(poseModel.isNotBlank()) { "pose.pose_model must not be blank" }
        require(detectorInputPx > 0 && detectorInputPx % 32 == 0) {
            "pose.detector_input_px must be a positive multiple of 32, got $detectorInputPx"
        }
        require(poseInputPx > 0 && poseInputPx % 16 == 0) {
            "pose.pose_input_px must be a positive multiple of 16, got $poseInputPx"
        }
        require(scoreThreshold.isFinite() && scoreThreshold in 0.0..1.0) {
            "pose.score_threshold must be in [0, 1]"
        }
        require(nmsThreshold.isFinite() && nmsThreshold in 0.0..1.0) {
            "pose.nms_threshold must be in [0, 1]"
        }
        require(minFacePx.isFinite() && minFacePx > 0.0) { "pose.min_face_px must be > 0" }
        require(roiExpand.isFinite() && roiExpand in 0.0..1.0) {
            "pose.roi_expand must be in [0, 1]"
        }
        require(headMargin.isFinite() && headMargin >= 0.0) {
            "pose.head_margin must be >= 0"
        }
        require(horizontalFovDeg.isFinite() && horizontalFovDeg > 0.0 && horizontalFovDeg < 180.0) {
            "pose.horizontal_fov_deg must be in (0, 180)"
        }
        require(faceWidthM.isFinite() && faceWidthM > 0.0) { "pose.face_width_m must be > 0" }
        require(minCutoffHz.isFinite() && minCutoffHz > 0.0) {
            "pose.min_cutoff_hz must be > 0"
        }
        require(beta.isFinite() && beta >= 0.0) { "pose.beta must be >= 0" }
        require(derivativeCutoffHz.isFinite() && derivativeCutoffHz > 0.0) {
            "pose.derivative_cutoff_hz must be > 0"
        }
        require(yawSign == 1.0 || yawSign == -1.0) { "pose.yaw_sign must be +1 or -1" }
        require(pitchSign == 1.0 || pitchSign == -1.0) { "pose.pitch_sign must be +1 or -1" }
        require(rollSign == 1.0 || rollSign == -1.0) { "pose.roll_sign must be +1 or -1" }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("enabled", enabled)
        put("detector_model", detectorModel)
        put("pose_model", poseModel)
        put("detector_input_px", detectorInputPx)
        put("pose_input_px", poseInputPx)
        put("score_threshold", scoreThreshold)
        put("nms_threshold", nmsThreshold)
        put("min_face_px", minFacePx)
        put("roi_expand", roiExpand)
        put("head_margin", headMargin)
        put("horizontal_fov_deg", horizontalFovDeg)
        put("face_width_m", faceWidthM)
        put("min_cutoff_hz", minCutoffHz)
        put("beta", beta)
        put("derivative_cutoff_hz", derivativeCutoffHz)
        put("yaw_sign", yawSign)
        put("pitch_sign", pitchSign)
        put("roll_sign", rollSign)
    }

    companion object {
        fun fromJson(json: JSONObject): PoseConfig {
            val defaults = PoseConfig()
            return PoseConfig(
                enabled = json.optBoolean("enabled", defaults.enabled),
                detectorModel = json.optString("detector_model", defaults.detectorModel),
                poseModel = json.optString("pose_model", defaults.poseModel),
                detectorInputPx = json.optInt("detector_input_px", defaults.detectorInputPx),
                poseInputPx = json.optInt("pose_input_px", defaults.poseInputPx),
                scoreThreshold = json.optDouble("score_threshold", defaults.scoreThreshold),
                nmsThreshold = json.optDouble("nms_threshold", defaults.nmsThreshold),
                minFacePx = json.optDouble("min_face_px", defaults.minFacePx),
                roiExpand = json.optDouble("roi_expand", defaults.roiExpand),
                headMargin = json.optDouble("head_margin", defaults.headMargin),
                horizontalFovDeg = json.optDouble(
                    "horizontal_fov_deg",
                    defaults.horizontalFovDeg,
                ),
                faceWidthM = json.optDouble("face_width_m", defaults.faceWidthM),
                minCutoffHz = json.optDouble("min_cutoff_hz", defaults.minCutoffHz),
                beta = json.optDouble("beta", defaults.beta),
                derivativeCutoffHz = json.optDouble(
                    "derivative_cutoff_hz",
                    defaults.derivativeCutoffHz,
                ),
                yawSign = json.optDouble("yaw_sign", defaults.yawSign),
                pitchSign = json.optDouble("pitch_sign", defaults.pitchSign),
                rollSign = json.optDouble("roll_sign", defaults.rollSign),
            )
        }
    }
}

/**
 * Normalized fallback ROI used for the AE metering when no face detector supplies one.
 * Coordinates are fractions of the frame, (0,0) top-left.
 */
data class RoiConfig(
    val left: Double = 0.30,
    val top: Double = 0.25,
    val right: Double = 0.70,
    val bottom: Double = 0.75,
) {
    init {
        require(left in 0.0..1.0 && top in 0.0..1.0 && right in 0.0..1.0 && bottom in 0.0..1.0) {
            "roi fractions must be in [0, 1]"
        }
        require(right > left && bottom > top) { "roi must have positive width and height" }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("left", left)
        put("top", top)
        put("right", right)
        put("bottom", bottom)
    }

    companion object {
        fun fromJson(json: JSONObject): RoiConfig {
            val defaults = RoiConfig()
            return RoiConfig(
                left = json.optDouble("left", defaults.left),
                top = json.optDouble("top", defaults.top),
                right = json.optDouble("right", defaults.right),
                bottom = json.optDouble("bottom", defaults.bottom),
            )
        }
    }
}

/** Parsed `tcp://host:port` endpoint. */
data class Endpoint(val host: String, val port: Int) {
    companion object {
        fun parse(address: String): Endpoint {
            require(address.startsWith("tcp://")) { "address must start with tcp://: $address" }
            val rest = address.removePrefix("tcp://")
            val sep = rest.lastIndexOf(':')
            require(sep > 0) { "address must be tcp://host:port: $address" }
            val host = rest.substring(0, sep)
            val port = rest.substring(sep + 1).toIntOrNull()
                ?: throw IllegalArgumentException("bad port in $address")
            require(host.isNotBlank()) { "empty host in $address" }
            require(port in 1..65535) { "port out of range in $address" }
            return Endpoint(host, port)
        }
    }
}

/** `optString` that maps a missing key or a JSON null to Kotlin null (never the string "null"). */
internal fun JSONObject.stringOrNull(key: String): String? =
    if (!has(key) || isNull(key)) null else getString(key)
