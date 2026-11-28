package com.facialmore.capture

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.util.Size
import android.view.Gravity
import android.view.WindowManager
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var addressView: TextView
    private lateinit var statusView: TextView
    private lateinit var logView: TextView
    private lateinit var logScroll: ScrollView
    private lateinit var preview: PreviewView
    private lateinit var meshBox: CheckBox

    private val server = StreamServer()
    private lateinit var tracker: FaceTracker
    private lateinit var analysisExecutor: ExecutorService
    private val logLines = ArrayDeque<String>()

    private var fps = 0.0
    private var tracked = false
    private var clients = 0

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else appLog("camera permission denied")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        buildUi()

        analysisExecutor = Executors.newSingleThreadExecutor()
        tracker = FaceTracker(applicationContext, server)

        AppLog.sink = { message ->
            server.broadcast(Fmp.frame(Fmp.LOG, message.toByteArray(Charsets.UTF_8)), false)
            runOnUiThread { addLog(message) }
        }
        server.preamble = { listOf(tracker.hello()) }
        server.onClientCount = { n -> runOnUiThread { clients = n; refreshStatus() } }
        server.onConfig = { config ->
            if (config.has("image")) tracker.imageEnabled = config.optBoolean("image", true)
            if (config.has("mesh")) {
                val mesh = config.optBoolean("mesh", true)
                runOnUiThread { meshBox.isChecked = mesh }
            }
        }
        tracker.onStats = { f, t -> runOnUiThread { fps = f; tracked = t; refreshStatus() } }

        appLog("Facial More starting")
        server.start()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        addressView.text = "${wifiAddress() ?: "Wi-Fi 없음"} : ${Fmp.PORT}"
    }

    override fun onDestroy() {
        super.onDestroy()
        AppLog.sink = null
        server.stop()
        analysisExecutor.shutdown()
    }

    private fun buildUi() {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this)
        root.orientation = LinearLayout.VERTICAL
        root.setPadding(pad, pad, pad, pad)
        root.setBackgroundColor(Color.rgb(18, 20, 24))
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(pad + bars.left, pad + bars.top, pad + bars.right, pad + bars.bottom)
            insets
        }

        val title = TextView(this)
        title.text = "Facial More"
        title.textSize = 22f
        title.setTypeface(Typeface.DEFAULT_BOLD)
        title.setTextColor(Color.WHITE)
        root.addView(title)

        val hint = TextView(this)
        hint.text = "PC에서 접속할 주소"
        hint.textSize = 12f
        hint.setTextColor(Color.GRAY)
        hint.setPadding(0, pad / 2, 0, 0)
        root.addView(hint)

        addressView = TextView(this)
        addressView.textSize = 20f
        addressView.typeface = Typeface.MONOSPACE
        addressView.setTextColor(Color.WHITE)
        root.addView(addressView)

        statusView = TextView(this)
        statusView.textSize = 14f
        statusView.setTextColor(Color.LTGRAY)
        statusView.setPadding(0, pad / 2, 0, pad / 2)
        root.addView(statusView)

        meshBox = CheckBox(this)
        meshBox.text = "랜드마크 전송 (478개)"
        meshBox.setTextColor(Color.LTGRAY)
        meshBox.isChecked = true
        meshBox.setOnCheckedChangeListener { _, checked -> tracker.meshEnabled = checked }
        root.addView(meshBox)

        preview = PreviewView(this)
        preview.scaleType = PreviewView.ScaleType.FIT_CENTER
        root.addView(preview, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 3f))

        logView = TextView(this)
        logView.textSize = 11f
        logView.typeface = Typeface.MONOSPACE
        logView.setTextColor(Color.GRAY)
        logView.gravity = Gravity.BOTTOM
        logScroll = ScrollView(this)
        logScroll.addView(logView)
        root.addView(logScroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))

        setContentView(root)
        refreshStatus()
    }

    private fun refreshStatus() {
        statusView.text = "${if (tracked) "추적 중" else "얼굴 없음"}   ${"%.0f".format(fps)} fps   PC ${clients}대"
        statusView.setTextColor(if (tracked) Color.rgb(110, 220, 130) else Color.rgb(240, 170, 80))
    }

    private fun addLog(message: String) {
        logLines.addLast(message)
        while (logLines.size > 200) logLines.removeFirst()
        logView.text = logLines.joinToString("\n")
        logScroll.post { logScroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                val previewUseCase = Preview.Builder().build()
                previewUseCase.setSurfaceProvider(preview.surfaceProvider)

                val selector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                    )
                    .build()
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(selector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor, tracker)

                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, previewUseCase, analysis)
                val res = analysis.resolutionInfo?.resolution
                appLog("camera started: ${res?.width}x${res?.height}")
            } catch (e: Exception) {
                appLog("camera start failed: ${e.javaClass.simpleName}: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** IPv4 address on the local network, preferring the Wi-Fi interface. */
    private fun wifiAddress(): String? {
        var fallback: String? = null
        try {
            val interfaces = NetworkInterface.getNetworkInterfaces() ?: return null
            for (nif in interfaces) {
                if (!nif.isUp || nif.isLoopback) continue
                for (addr in nif.inetAddresses) {
                    if (addr is Inet4Address && addr.isSiteLocalAddress) {
                        if (nif.name.startsWith("wlan")) return addr.hostAddress
                        if (fallback == null) fallback = addr.hostAddress
                    }
                }
            }
        } catch (_: Exception) {
        }
        return fallback
    }
}
