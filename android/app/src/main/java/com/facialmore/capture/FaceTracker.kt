package com.facialmore.capture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Build
import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapExtractor
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.tan

/**
 * Runs MediaPipe Face Landmarker on camera frames and sends each result as an FMP FACE message:
 * 52 blendshape scores, 478 landmarks (as approximate metric face-local vertices) and the head pose.
 */
class FaceTracker(private val context: Context, private val server: StreamServer) : ImageAnalysis.Analyzer {
    @Volatile
    var meshEnabled = true

    /** Send a crop around the mouth with every frame (for PC-side tongue tracking). */
    @Volatile
    var imageEnabled = true

    @Volatile
    var onStats: (Double, Boolean) -> Unit = { _, _ -> }

    private var landmarker: FaceLandmarker? = null
    private var failed = false
    private var lastTimestampMs = 0L
    private var analyzeErrorLogged = false

    @Volatile
    private var names: List<String> = emptyList()

    private var seq = 0
    private var statsStart = 0.0
    private var statsFrames = 0

    fun hello(): ByteArray {
        val info = JSONObject()
        info.put("device", Build.MODEL)
        info.put("platform", "android")
        info.put("os", Build.VERSION.RELEASE)
        info.put("tracker", "mediapipe-face-landmarker")
        info.put("blendshape_names", JSONArray(names))
        info.put("vertex_count", LANDMARKS)
        return Fmp.frame(Fmp.HELLO, info.toString().toByteArray(Charsets.UTF_8))
    }

    private fun create(delegate: Delegate): FaceLandmarker {
        val base = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .setDelegate(delegate)
            .build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setOutputFaceBlendshapes(true)
            .setOutputFacialTransformationMatrixes(true)
            .setResultListener { result: FaceLandmarkerResult, input: MPImage -> onResult(result, input) }
            .setErrorListener { e: RuntimeException -> appLog("mediapipe error: ${e.message}") }
            .build()
        return FaceLandmarker.createFromOptions(context, options)
    }

    /** Created on the analyzer thread: the GPU delegate must be used from the thread that created it. */
    private fun ensureLandmarker(): FaceLandmarker? {
        landmarker?.let { return it }
        if (failed) return null
        for (delegate in listOf(Delegate.GPU, Delegate.CPU)) {
            try {
                val lm = create(delegate)
                landmarker = lm
                appLog("face landmarker ready (${delegate.name})")
                return lm
            } catch (e: Exception) {
                appLog("face landmarker init failed on ${delegate.name}: ${e.message}")
            }
        }
        failed = true
        return null
    }

    override fun analyze(image: ImageProxy) {
        try {
            val lm = ensureLandmarker() ?: return
            val bitmap = yuvToBitmap(image)
            // Rotate to upright here so landmarks, crops and the pose all share one image space.
            val rotation = image.imageInfo.rotationDegrees
            val upright = if (rotation == 0) bitmap else {
                val m = Matrix()
                m.postRotate(rotation.toFloat())
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true)
            }
            var ts = SystemClock.elapsedRealtime()
            if (ts <= lastTimestampMs) ts = lastTimestampMs + 1
            lastTimestampMs = ts
            lm.detectAsync(BitmapImageBuilder(upright).build(), ts)
        } catch (e: Exception) {
            if (!analyzeErrorLogged) {
                analyzeErrorLogged = true
                appLog("analyze failed: ${e.javaClass.simpleName}: ${e.message}")
            }
        } finally {
            image.close()
        }
    }

    private var yBytes = ByteArray(0)
    private var uBytes = ByteArray(0)
    private var vBytes = ByteArray(0)
    private var argb = IntArray(0)

    private fun readPlane(buffer: ByteBuffer, into: ByteArray): ByteArray {
        val n = buffer.remaining()
        val out = if (into.size >= n) into else ByteArray(n)
        buffer.get(out, 0, n)
        return out
    }

    /**
     * YUV_420_888 -> ARGB, honouring each plane's row and pixel stride.
     * CameraX's built-in RGBA output gave correct brightness but striped, wrong colours on the
     * Galaxy S23 front camera, so the conversion is done here.
     */
    private fun yuvToBitmap(image: ImageProxy): Bitmap {
        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        yBytes = readPlane(yPlane.buffer, yBytes)
        uBytes = readPlane(uPlane.buffer, uBytes)
        vBytes = readPlane(vPlane.buffer, vBytes)
        if (argb.size != w * h) argb = IntArray(w * h)
        val y = yBytes
        val u = uBytes
        val v = vBytes
        val out = argb
        val yRow = yPlane.rowStride
        val yPix = yPlane.pixelStride
        val cRow = uPlane.rowStride
        val cPix = uPlane.pixelStride
        var o = 0
        for (j in 0 until h) {
            val yOff = j * yRow
            val cOff = (j shr 1) * cRow
            for (i in 0 until w) {
                val lum = y[yOff + i * yPix].toInt() and 0xFF
                val ci = cOff + (i shr 1) * cPix
                val cb = (u[ci].toInt() and 0xFF) - 128
                val cr = (v[ci].toInt() and 0xFF) - 128
                var r = lum + ((359 * cr) shr 8)
                var g = lum - ((88 * cb + 183 * cr) shr 8)
                var b = lum + ((454 * cb) shr 8)
                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255
                out[o++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun onResult(result: FaceLandmarkerResult, input: MPImage) {
        // The timestamp given to detectAsync is the capture time on the app clock.
        val t = result.timestampMs() / 1000.0
        val faces = result.faceLandmarks()
        val tracked = faces.isNotEmpty()
        reportStats(t, tracked)
        if (!tracked) {
            send(false, IDENTITY, FloatArray(0), FloatArray(0), t)
            return
        }
        val landmarks = faces[0]

        var blend = FloatArray(0)
        val blendshapes = result.faceBlendshapes()
        if (blendshapes.isPresent && blendshapes.get().isNotEmpty()) {
            val categories = blendshapes.get()[0]
            if (names.size != categories.size) {
                names = categories.map { it.categoryName() }
                server.broadcast(hello(), false)
                appLog("blendshapes: ${names.size}, landmarks: ${landmarks.size}")
            }
            blend = FloatArray(categories.size) { categories[it].score() }
        }

        // Head pose: canonical face -> camera, column-major, centimetres.
        var pose: FloatArray? = null
        val matrices = result.facialTransformationMatrixes()
        if (matrices.isPresent && matrices.get().isNotEmpty() && matrices.get()[0].size == 16) {
            pose = matrices.get()[0]
        }

        val head = IDENTITY.copyOf()
        var tx = 0f
        var ty = 0f
        var tz = -40f
        if (pose != null) {
            System.arraycopy(pose, 0, head, 0, 16)
            tx = pose[12]; ty = pose[13]; tz = pose[14]
            head[12] = tx * CM; head[13] = ty * CM; head[14] = tz * CM
        }

        var vertices = FloatArray(0)
        if (meshEnabled) {
            // Landmarks are normalized image coordinates. Put them back into the camera space
            // MediaPipe's own geometry uses (63 degree vertical field of view), then into the
            // face-local frame with the inverse head pose. The result is approximate, in metres.
            val aspect = input.width.toFloat() / input.height.toFloat()
            val depth = -tz
            val ky = FOV_SCALE * depth
            val kx = ky * aspect
            vertices = FloatArray(landmarks.size * 3)
            for (i in landmarks.indices) {
                val p = landmarks[i]
                val dx = (p.x() - 0.5f) * kx - tx
                val dy = -(p.y() - 0.5f) * ky - ty
                val dz = (-depth - p.z() * kx) - tz
                vertices[i * 3] = (head[0] * dx + head[1] * dy + head[2] * dz) * CM
                vertices[i * 3 + 1] = (head[4] * dx + head[5] * dy + head[6] * dz) * CM
                vertices[i * 3 + 2] = (head[8] * dx + head[9] * dy + head[10] * dz) * CM
            }
        }
        if (imageEnabled) {
            try {
                sendMouthCrop(input, landmarks, t)
            } catch (e: Exception) {
                if (!cropErrorLogged) {
                    cropErrorLogged = true
                    appLog("mouth crop failed: ${e.javaClass.simpleName}: ${e.message}")
                }
            }
        }
        send(true, head, blend, vertices, t)
    }

    private var cropErrorLogged = false
    private val cropPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /**
     * Square crop around the mouth, rotated so the mouth corners are level, sent as a JPEG.
     * It reaches below the lips because that is where a stuck-out tongue goes.
     */
    private fun sendMouthCrop(
        input: MPImage,
        landmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>,
        timestamp: Double,
    ) {
        if (landmarks.size <= 291) return
        val src = BitmapExtractor.extract(input)
        val w = src.width.toFloat()
        val h = src.height.toFloat()
        var ax = landmarks[61].x() * w
        var ay = landmarks[61].y() * h
        var bx = landmarks[291].x() * w
        var by = landmarks[291].y() * h
        if (ax > bx) {
            val sx = ax; ax = bx; bx = sx
            val sy = ay; ay = by; by = sy
        }
        val mouthWidth = hypot(bx - ax, by - ay)
        val faceHeight = hypot(
            (landmarks[152].x() - landmarks[10].x()) * w,
            (landmarks[152].y() - landmarks[10].y()) * h,
        )
        val size = max(2.2f * mouthWidth, 0.5f * faceHeight)
        if (size < 8f) return
        val roll = atan2(by - ay, bx - ax)
        // centre between the corners, pushed "down" (along the rotated face axis) by 15 %
        val cx = (ax + bx) / 2f - kotlin.math.sin(roll) * 0.15f * size
        val cy = (ay + by) / 2f + kotlin.math.cos(roll) * 0.15f * size

        val m = Matrix()
        m.postTranslate(-cx, -cy)
        m.postRotate(Math.toDegrees(-roll.toDouble()).toFloat())
        m.postScale(CROP / size, CROP / size)
        m.postTranslate(CROP / 2f, CROP / 2f)

        val crop = Bitmap.createBitmap(CROP, CROP, Bitmap.Config.ARGB_8888)
        Canvas(crop).drawBitmap(src, m, cropPaint)
        val jpeg = ByteArrayOutputStream(8192)
        crop.compress(Bitmap.CompressFormat.JPEG, 85, jpeg)
        crop.recycle()

        val pts = FloatArray(INNER_LIPS.size * 2)
        for (i in INNER_LIPS.indices) {
            pts[i * 2] = landmarks[INNER_LIPS[i]].x() * w
            pts[i * 2 + 1] = landmarks[INNER_LIPS[i]].y() * h
        }
        m.mapPoints(pts)

        val b = ByteBuffer.allocate(8 + 16 + pts.size * 4 + jpeg.size()).order(ByteOrder.LITTLE_ENDIAN)
        b.put(1.toByte())                      // codec: JPEG
        b.put(1.toByte())                      // kind: mouth
        b.putShort(CROP.toShort())
        b.putShort(CROP.toShort())
        b.put(INNER_LIPS.size.toByte())
        b.put(0.toByte())
        b.putFloat(cx / w); b.putFloat(cy / w); b.putFloat(size / w); b.putFloat(roll)
        for (v in pts) b.putFloat(v / CROP)
        b.put(jpeg.toByteArray())
        server.broadcast(Fmp.frame(Fmp.IMAGE, b.array(), seq, timestamp), true)
    }

    private fun send(tracked: Boolean, head: FloatArray, blend: FloatArray, vertices: FloatArray, timestamp: Double) {
        val b = ByteBuffer.allocate(4 + 4 * (67 + blend.size + vertices.size)).order(ByteOrder.LITTLE_ENDIAN)
        b.put((if (tracked) 1 else 0).toByte())
        b.put(blend.size.toByte())
        b.putShort((vertices.size / 3).toShort())
        for (v in head) b.putFloat(v)
        for (v in IDENTITY) b.putFloat(v)   // left eye: not provided by this tracker
        for (v in IDENTITY) b.putFloat(v)   // right eye
        repeat(3) { b.putFloat(0f) }        // lookAt
        for (v in IDENTITY) b.putFloat(v)   // camera: the head pose is already camera-relative
        for (v in blend) b.putFloat(v)
        for (v in vertices) b.putFloat(v)
        server.broadcast(Fmp.frame(Fmp.FACE, b.array(), seq, timestamp), true)
        seq++
    }

    private fun reportStats(t: Double, tracked: Boolean) {
        statsFrames++
        if (statsStart == 0.0) {
            statsStart = t
            statsFrames = 0
            return
        }
        val span = t - statsStart
        if (span >= 0.5) {
            onStats(statsFrames / span, tracked)
            statsStart = t
            statsFrames = 0
        }
    }

    companion object {
        const val LANDMARKS = 478
        const val CROP = 96
        val INNER_LIPS = intArrayOf(78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
        const val CM = 0.01f
        val FOV_SCALE = (2.0 * tan(Math.toRadians(63.0 / 2.0))).toFloat()
        val IDENTITY = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
    }
}
