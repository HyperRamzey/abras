package com.abras.track.core

/**
 * Camera id selection, kept pure so it is JVM-testable.
 *
 * Order:
 * 1. the configured physical id, but only when the strategy names it *and* the platform
 *    actually exposes it (hidden ids may be rejected by the camera service anyway);
 * 2. the configured logical id (generic default `"0"`);
 * 3. the configured fallback id (generic default `"1"`);
 * 4. the first id the platform exposes, or null when there is no camera at all.
 */
object CameraSelection {
    fun choose(config: CameraConfig, available: List<String>): String? {
        if (config.strategy == CameraStrategy.PHYSICAL_ID) {
            val physical = config.physicalCameraId
            if (physical != null && available.contains(physical)) return physical
        }
        if (available.contains(config.logicalId)) return config.logicalId
        if (available.contains(config.fallbackLogicalId)) return config.fallbackLogicalId
        return available.firstOrNull()
    }
}
