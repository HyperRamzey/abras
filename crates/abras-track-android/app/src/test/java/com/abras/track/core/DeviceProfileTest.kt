package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class DeviceProfileTest {

    @Test
    fun defaultProfileIsGeneric() {
        val p = DeviceProfile.default()
        assertEquals("generic-default", p.name)

        assertEquals(CameraStrategy.LOGICAL, p.camera.strategy)
        assertEquals("0", p.camera.logicalId)
        assertEquals("1", p.camera.fallbackLogicalId)
        assertNull(p.camera.physicalCameraId)
        assertNull(p.camera.alternatePackage)

        assertEquals(640, p.stream.width)
        assertEquals(480, p.stream.height)

        assertEquals(100, p.ae.bright.isoMin)
        assertEquals(800, p.ae.bright.isoMax)
        assertEquals(8_000_000L, p.ae.bright.exposureCapNs())
        assertEquals(30_000_000L, p.ae.dusk.exposureCapNs())
        assertEquals(90_000_000L, p.ae.dark.exposureCapNs())
        assertEquals(120.0, p.ae.bright.targetY, 0.0)
        assertEquals(110.0, p.ae.dusk.targetY, 0.0)
        assertEquals(100.0, p.ae.dark.targetY, 0.0)
        assertEquals(150.0, p.ae.brightThresholdY, 0.0)
        assertEquals(60.0, p.ae.darkThresholdY, 0.0)
        assertEquals(8.0, p.ae.hysteresisY, 0.0)
        assertEquals(0.5, p.ae.dampingTauS, 0.0)

        assertEquals(2.0f, p.focus.fixedDiopter, 0.0f)
        assertTrue(p.focus.lockAfAtStart)

        assertEquals(0.30, p.roi.left, 0.0)
        assertEquals(0.25, p.roi.top, 0.0)
        assertEquals(0.70, p.roi.right, 0.0)
        assertEquals(0.75, p.roi.bottom, 0.0)

        assertEquals("tcp://127.0.0.1:4242", p.server.address)
        assertTrue(p.server.reportConfidence)

        assertFalse(p.modeB.enabled)
        assertEquals("tcp://127.0.0.1:4243", p.modeB.address)

        // Phase 3 is opt-in: models are operator-supplied assets, not shipped weights.
        assertFalse(p.pose.enabled)
        assertEquals("models/face_detection_yunet_2026may.onnx", p.pose.detectorModel)
        assertEquals("models/hfhpe_vitt_ypr_kappa_128.onnx", p.pose.poseModel)
        assertEquals(320, p.pose.detectorInputPx)
        assertEquals(128, p.pose.poseInputPx)
        assertEquals(0.6, p.pose.scoreThreshold, 0.0)
        assertEquals(0.3, p.pose.nmsThreshold, 0.0)
        assertEquals(40.0, p.pose.minFacePx, 0.0)
        assertEquals(0.25, p.pose.roiExpand, 0.0)
        assertEquals(0.25, p.pose.headMargin, 0.0)
        assertEquals(60.0, p.pose.horizontalFovDeg, 0.0)
        assertEquals(0.15, p.pose.faceWidthM, 0.0)
        assertEquals(0.8, p.pose.minCutoffHz, 0.0)
        assertEquals(0.04, p.pose.beta, 0.0)
        assertEquals(1.0, p.pose.derivativeCutoffHz, 0.0)
        assertEquals(1.0, p.pose.yawSign, 0.0)
        assertEquals(1.0, p.pose.pitchSign, 0.0)
        assertEquals(1.0, p.pose.rollSign, 0.0)
    }

    @Test
    fun emptyJsonYieldsTheCodeDefaults() {
        assertEquals(DeviceProfile.default(), DeviceProfile.fromJsonString("{}"))
    }

    @Test
    fun roundTripPreservesEveryField() {
        val profile = DeviceProfile(
            name = "custom",
            camera = CameraConfig(
                strategy = CameraStrategy.PHYSICAL_ID,
                logicalId = "0",
                fallbackLogicalId = "1",
                physicalCameraId = "7",
                alternatePackage = "com.example.alternate",
            ),
            stream = StreamSize(960, 720),
            ae = AeConfig(
                brightThresholdY = 170.0,
                darkThresholdY = 40.0,
                hysteresisY = 5.0,
                dampingTauS = 0.25,
            ),
            focus = FocusConfig(fixedDiopter = 1.5f, lockAfAtStart = false),
            roi = RoiConfig(0.1, 0.2, 0.6, 0.9),
            server = ServerConfig("tcp://192.168.1.5:5555", reportConfidence = false),
            modeB = ModeBConfig(enabled = true, address = "tcp://192.168.1.5:5556"),
            pose = PoseConfig(
                enabled = true,
                detectorModel = "models/custom-yunet.onnx",
                poseModel = "models/custom-hfhpe.onnx",
                detectorInputPx = 416,
                poseInputPx = 64,
                scoreThreshold = 0.7,
                nmsThreshold = 0.4,
                minFacePx = 48.0,
                roiExpand = 0.1,
                headMargin = 0.2,
                horizontalFovDeg = 70.0,
                faceWidthM = 0.14,
                minCutoffHz = 1.2,
                beta = 0.05,
                derivativeCutoffHz = 1.5,
                yawSign = -1.0,
                pitchSign = -1.0,
                rollSign = 1.0,
            ),
        )
        val back = DeviceProfile.fromJsonString(profile.toJsonString())
        assertEquals(profile, back)
        assertEquals(profile, DeviceProfile.fromJsonString(profile.toJsonString(pretty = false)))
    }

    @Test
    fun partialAeRowKeepsTheOtherFieldsAtTheirDefaults() {
        val profile = DeviceProfile.fromJsonString("""{"ae":{"dusk":{"iso_max":1600}}}""")
        assertEquals(1600, profile.ae.dusk.isoMax)
        assertEquals(200, profile.ae.dusk.isoMin)
        assertEquals(4_000_000L, profile.ae.dusk.exposureMinNs)
        assertEquals(110.0, profile.ae.dusk.targetY, 0.0)
        assertEquals(DeviceProfile.default().ae.bright, profile.ae.bright)
    }

    @Test
    fun malformedProfilesAreRejected() {
        // Unsupported stream size: the spec allows exactly 640x480 and 960x720.
        assertThrows(IllegalArgumentException::class.java) {
            DeviceProfile.fromJsonString("""{"stream":{"width":1280,"height":720}}""")
        }
        // Unknown camera strategy.
        assertThrows(IllegalArgumentException::class.java) {
            DeviceProfile.fromJsonString("""{"camera":{"strategy":"magic"}}""")
        }
        // Physical strategy without a physical id.
        assertThrows(IllegalArgumentException::class.java) {
            CameraConfig(strategy = CameraStrategy.PHYSICAL_ID)
        }
        // Endpoint without the scheme, and port out of range.
        assertThrows(IllegalArgumentException::class.java) { ServerConfig("127.0.0.1:4242") }
        assertThrows(IllegalArgumentException::class.java) { ServerConfig("tcp://127.0.0.1:0") }
        // Zero damping tau would divide by zero.
        assertThrows(IllegalArgumentException::class.java) { AeConfig(dampingTauS = 0.0) }
        // Overlapping AE thresholds: 40 + 8 >= 60 - 8.
        assertThrows(IllegalArgumentException::class.java) { AeConfig(brightThresholdY = 70.0) }
        // Inverted ROI.
        assertThrows(IllegalArgumentException::class.java) { RoiConfig(right = 0.2) }
        // Frame duration too short for the minimum exposure plus readout margin.
        assertThrows(IllegalArgumentException::class.java) {
            AeModeConfig(
                isoMin = 100, isoMax = 800,
                exposureMinNs = 1_000_000, exposureMaxNs = 8_000_000,
                frameDurationNs = 2_500_000, targetY = 120.0,
            )
        }
        // Negative diopters are invalid (0 is infinity, allowed).
        assertThrows(IllegalArgumentException::class.java) { FocusConfig(fixedDiopter = -1.0f) }

        // Phase 3 pose parameters: YuNet needs a multiple of 32, HFHPE a multiple of 16.
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(detectorInputPx = 100) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(poseInputPx = 12) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(scoreThreshold = 1.5) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(nmsThreshold = -0.1) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(minFacePx = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(roiExpand = 1.5) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(headMargin = -0.1) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(horizontalFovDeg = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(faceWidthM = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(minCutoffHz = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(beta = -1.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(derivativeCutoffHz = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(yawSign = 0.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(pitchSign = 2.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(rollSign = -2.0) }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(detectorModel = " ") }
        assertThrows(IllegalArgumentException::class.java) { PoseConfig(poseModel = "") }
        assertThrows(IllegalArgumentException::class.java) {
            DeviceProfile.fromJsonString("""{"pose":{"detector_input_px":100}}""")
        }
    }

    @Test
    fun endpointParsesHostAndPort() {
        val e = Endpoint.parse("tcp://127.0.0.1:4242")
        assertEquals("127.0.0.1", e.host)
        assertEquals(4242, e.port)
    }

    @Test
    fun endpointRejectsBadAddresses() {
        val bad = listOf(
            "127.0.0.1:4242",
            "tcp://127.0.0.1",
            "tcp://127.0.0.1:0",
            "tcp://127.0.0.1:70000",
            "tcp://:4242",
            "tcp://127.0.0.1:abc",
        )
        for (address in bad) {
            assertThrows("accepted bad endpoint $address", IllegalArgumentException::class.java) {
                Endpoint.parse(address)
            }
        }
    }

    @Test
    fun shippedDefaultAssetMatchesTheCodeDefaults() {
        // Gradle runs unit tests with the module directory as the working directory.
        val file = File("src/main/assets/default-profile.json")
        assertTrue("shipped default asset missing: ${file.absolutePath}", file.isFile)
        assertEquals(DeviceProfile.default(), DeviceProfile.fromJsonString(file.readText()))
    }

    @Test
    fun shippedExampleProfileIsDeviceSpecificAndOptIn() {
        val file = File("src/main/assets/example-fold5-profile.json")
        assertTrue("shipped example asset missing: ${file.absolutePath}", file.isFile)
        val example = DeviceProfile.fromJsonString(file.readText())
        assertEquals("example-fold5-outer", example.name)
        assertEquals(CameraStrategy.PHYSICAL_ID, example.camera.strategy)
        assertEquals("56", example.camera.physicalCameraId)
        assertEquals("com.samsung.android.ruler", example.camera.alternatePackage)
        // The example must never be what a generic install runs with.
        assertFalse(example == DeviceProfile.default())
        assertEquals(CameraStrategy.LOGICAL, DeviceProfile.default().camera.strategy)
    }
}
