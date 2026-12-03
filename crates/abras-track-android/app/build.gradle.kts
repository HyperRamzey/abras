plugins {
    id("com.android.application")
}

android {
    namespace = "com.abras.track"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.abras.track"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        // Framework-only on-device contract (no androidx.test APK dependency):
        //   adb shell am instrument -w -r \
        //     com.abras.track.test/com.abras.track.PosePipelineInstrumentation
        testInstrumentationRunner = "com.abras.track.PosePipelineInstrumentation"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests.isIncludeAndroidResources = false
    }
}

dependencies {
    // Phase 3 pose inference. The AAR packages the Android native libraries;
    // core/ModelRunner.kt binds ai.onnxruntime.* by reflection, so the JVM unit tests
    // still fall back cleanly when the native library cannot load.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
