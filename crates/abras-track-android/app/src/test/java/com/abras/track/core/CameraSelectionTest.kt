package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class CameraSelectionTest {

    @Test
    fun logicalDefaultPrefersZeroThenOne() {
        assertEquals("0", CameraSelection.choose(CameraConfig(), listOf("0", "1")))
        assertEquals("1", CameraSelection.choose(CameraConfig(), listOf("1")))
    }

    @Test
    fun fallsBackToTheFirstExposedCamera() {
        assertEquals("2", CameraSelection.choose(CameraConfig(), listOf("2", "3")))
        assertNull(CameraSelection.choose(CameraConfig(), emptyList()))
    }

    @Test
    fun physicalIdIsUsedOnlyWhenThePlatformExposesIt() {
        val physical = CameraConfig(
            strategy = CameraStrategy.PHYSICAL_ID,
            physicalCameraId = "56",
        )
        assertEquals("56", CameraSelection.choose(physical, listOf("0", "56")))
        // Hidden physical ids usually do not appear in cameraIdList; the logical fallback wins.
        assertEquals("0", CameraSelection.choose(physical, listOf("0", "1")))
    }

    @Test
    fun physicalStrategyWithoutAnIdIsRejectedAtConstruction() {
        assertThrows(IllegalArgumentException::class.java) {
            CameraConfig(strategy = CameraStrategy.PHYSICAL_ID)
        }
    }
}
