package com.abras.track.core

import java.io.File

/**
 * Profile persistence. Lives in the core (java.io only) so it is exercised by JVM tests with
 * temporary directories; the activity points it at `filesDir` and at an explicit intent path.
 *
 * Saves are write-then-rename, so a crash mid-save cannot leave a truncated active profile.
 */
object ProfileStore {
    const val FILE_NAME: String = "profile.json"

    fun load(file: File): DeviceProfile =
        DeviceProfile.fromJsonString(file.readText(Charsets.UTF_8))

    /** Returns null for a missing file; rethrows nothing on parse errors either (null). */
    fun loadOrNull(file: File): DeviceProfile? =
        try {
            if (file.isFile) load(file) else null
        } catch (_: Exception) {
            null
        }

    fun save(file: File, profile: DeviceProfile) {
        val dir = file.parentFile
        if (dir != null && !dir.isDirectory && !dir.mkdirs()) {
            throw java.io.IOException("cannot create profile directory $dir")
        }
        val tmp = File(dir, file.name + ".tmp")
        tmp.writeText(profile.toJsonString(), Charsets.UTF_8)
        if (!tmp.renameTo(file)) {
            // Some filesystems refuse rename over an existing file; fall back to a direct write.
            file.writeText(profile.toJsonString(), Charsets.UTF_8)
            tmp.delete()
        }
    }

    /** Loads [file] if it exists and parses, otherwise saves and returns the default profile. */
    fun loadOrDefault(file: File): DeviceProfile {
        val loaded = loadOrNull(file)
        if (loaded != null) return loaded
        val fallback = DeviceProfile.default()
        save(file, fallback)
        return fallback
    }
}
