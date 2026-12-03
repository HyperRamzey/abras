buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        // AGP 9.x built-in Kotlin accepts any KGP >= 2.2.10; AGP 9.5 otherwise
        // brings KGP 2.2.10. Pin the latest stable Kotlin compiler instead.
        // https://developer.android.com/build/migrate-to-built-in-kotlin#kgp-version
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.5.0")
    }
}

plugins {
    id("com.android.application") version "9.5.3" apply false
}
