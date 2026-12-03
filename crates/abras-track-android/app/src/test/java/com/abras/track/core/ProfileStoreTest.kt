package com.abras.track.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ProfileStoreTest {

    @get:Rule
    val tmp = TemporaryFolder()

    private fun custom(name: String = "saved"): DeviceProfile =
        DeviceProfile.default().copy(
            name = name,
            server = ServerConfig("tcp://10.0.0.2:5555", reportConfidence = false),
        )

    @Test
    fun saveThenLoadRoundTrips() {
        val file = File(tmp.root, "sub/profile.json")
        val profile = custom()
        ProfileStore.save(file, profile)
        assertTrue("save must create the file", file.isFile)
        assertEquals(profile, ProfileStore.load(file))
        assertFalse("no temporary file may be left behind",
            File(file.parentFile, "${file.name}.tmp").exists())
    }

    @Test
    fun loadOrDefaultWritesTheDefaultOnFirstRun() {
        val file = File(tmp.root, "profile.json")
        assertEquals(DeviceProfile.default(), ProfileStore.loadOrDefault(file))
        assertTrue("first run must persist the default", file.isFile)
        assertEquals(DeviceProfile.default(), ProfileStore.load(file))
    }

    @Test
    fun loadOrDefaultKeepsAnExistingProfile() {
        val file = File(tmp.root, "profile.json")
        val profile = custom("kept")
        ProfileStore.save(file, profile)
        assertEquals(profile, ProfileStore.loadOrDefault(file))
    }

    @Test
    fun loadOrNullIsNullForMissingAndMalformedFiles() {
        assertNull(ProfileStore.loadOrNull(File(tmp.root, "absent.json")))

        val notJson = File(tmp.root, "not-json.json")
        notJson.writeText("{ this is not json")
        assertNull(ProfileStore.loadOrNull(notJson))

        val invalidProfile = File(tmp.root, "invalid-profile.json")
        invalidProfile.writeText("""{"stream":{"width":1,"height":1}}""")
        assertNull(ProfileStore.loadOrNull(invalidProfile))
    }

    @Test
    fun saveOverwritesAnExistingProfile() {
        val file = File(tmp.root, "profile.json")
        ProfileStore.save(file, custom("first"))
        ProfileStore.save(file, custom("second"))
        assertEquals("second", ProfileStore.load(file).name)
    }
}
