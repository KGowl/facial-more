plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// A fixed signing key (from CI secrets) lets a new build install over the old one.
val keystoreFile: String? = System.getenv("FM_KEYSTORE_FILE")

android {
    namespace = "com.facialmore.capture"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.facialmore.capture"
        minSdk = 26
        targetSdk = 35
        versionCode = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()
        versionName = "0.1." + (System.getenv("GITHUB_RUN_NUMBER") ?: "0")
    }

    signingConfigs {
        if (keystoreFile != null) {
            create("shared") {
                storeFile = file(keystoreFile)
                storePassword = System.getenv("FM_KEYSTORE_PASSWORD")
                keyAlias = "facialmore"
                keyPassword = System.getenv("FM_KEYSTORE_PASSWORD")
            }
        }
    }

    buildTypes {
        debug {
            if (keystoreFile != null) {
                signingConfig = signingConfigs.getByName("shared")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    androidResources {
        noCompress += "task"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.camera:camera-core:1.4.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("com.google.mediapipe:tasks-vision:0.10.20")
}
