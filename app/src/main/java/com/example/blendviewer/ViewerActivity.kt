package com.example.blendviewer

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.widget.Toast
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import java.io.File

class ViewerActivity : Activity() {

    private lateinit var glView: GLSurfaceView
    private lateinit var status: TextView
    private lateinit var spinner: ProgressBar
    private lateinit var materialsButton: Button
    private lateinit var poseButton: Button
    private lateinit var exportButton: Button
    private var blendPath: String? = null
    private var materialVisible: BooleanArray? = null
    private var pendingFormat = ""
    @Volatile private var exporting = false
    private var poseOn = false
    private lateinit var materialsPanel: ScrollView
    private lateinit var materialsText: TextView
    private lateinit var materialsList: LinearLayout
    private val renderer = MeshRenderer()

    private var lastX = 0f
    private var lastY = 0f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        title = intent.getStringExtra(EXTRA_TITLE) ?: "3D view"
        val path = intent.getStringExtra(EXTRA_PATH)
        blendPath = path
        val pad = (12 * resources.displayMetrics.density).toInt()

        glView = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(MsaaConfigChooser { renderer.multisampled = it })
            preserveEGLContextOnPause = true
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        }
        status = TextView(this).apply {
            setTextColor(Color.WHITE)
            setShadowLayer(4f, 0f, 0f, Color.BLACK)
            textSize = 13f
            setPadding(pad, pad, pad, pad)
            text = "Loading model…"
        }
        spinner = ProgressBar(this)
        materialsText = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 12f
            setTextIsSelectable(true)
            setPadding(pad, pad, pad, pad)
        }
        materialsList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(materialsText)
        }
        materialsPanel = ScrollView(this).apply {
            setBackgroundColor(Color.argb(200, 20, 20, 22))
            visibility = View.GONE
            addView(materialsList)
        }
        materialsButton = Button(this).apply {
            text = "Materials"
            visibility = View.GONE
            setOnClickListener {
                val show = materialsPanel.visibility != View.VISIBLE
                materialsPanel.visibility = if (show) View.VISIBLE else View.GONE
                text = if (show) "Close" else "Materials"
            }
        }

        poseButton = Button(this).apply {
            visibility = View.GONE
            setOnClickListener {
                poseOn = !poseOn
                text = if (poseOn) "Rest pose" else "Saved pose"
                renderer.setUsePose(poseOn)
                glView.requestRender()
            }
        }

        val shineLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setShadowLayer(4f, 0f, 0f, Color.BLACK)
            textSize = 12f
            text = "Shine"
        }
        val shine = SeekBar(this).apply {
            max = 200
            progress = 100
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    renderer.shineScale = value / 100f
                    glView.requestRender()
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        val shineRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(pad, 0, pad, 0)
            addView(shineLabel)
            addView(shine, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        }

        exportButton = Button(this).apply {
            text = "Export"
            visibility = View.GONE
            setOnClickListener { chooseFormat() }
        }

        val root = FrameLayout(this).apply {
            fitsSystemWindows = true
            addView(glView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(status, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.TOP))
            addView(spinner, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.CENTER))
            addView(materialsPanel, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT).apply {
                bottomMargin = (64 * resources.displayMetrics.density).toInt()
            })
            addView(materialsButton, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.END).apply {
                setMargins(pad, pad, pad, pad)
            })
            addView(poseButton, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.START).apply {
                setMargins(pad, pad, pad, pad)
            })
            addView(exportButton, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                setMargins(pad, pad, pad, pad)
            })
            addView(shineRow, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM).apply {
                bottomMargin = (72 * resources.displayMetrics.density).toInt()
            })
        }
        setContentView(root)
        setUpTouch()

        if (path == null) {
            showError("No file was given.")
            return
        }
        Thread {
            val result = runCatching { BlendFile.open(File(path)).use { SceneLoader.load(it, cacheDir) } }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                spinner.visibility = View.GONE
                result.fold(onSuccess = { show(it) }, onFailure = {
                    showError(if (it is OutOfMemoryError) "This model is too big for this phone's memory." else it.message ?: it.javaClass.simpleName)
                })
            }
        }.start()
    }

    private fun show(scene: SceneMesh) {
        if (scene.indexCount == 0) {
            showError("No mesh geometry could be found in this file." +
                if (scene.notes.isNotEmpty()) "\n" + scene.notes.joinToString("\n") else "")
            return
        }
        val tris = scene.indexCount / 3
        val sb = StringBuilder()
        sb.append(scene.objectCount).append(if (scene.objectCount == 1) " object · " else " objects · ")
            .append(String.format("%,d", tris)).append(" triangles · ")
            .append(scene.texturedCount).append(if (scene.texturedCount == 1) " texture\n" else " textures\n")
        sb.append("Drag to rotate · pinch to zoom · two fingers to pan · double-tap to reset")
        for (n in scene.notes) sb.append('\n').append(n)
        status.text = sb
        materialsText.text = "Untick a material to hide it. Texture chosen for each material, " +
            "then the other images it uses with their scores."
        val matTris = IntArray(scene.materials.size)
        for (b in scene.batches) if (b.material in matTris.indices) matTris[b.material] += b.count / 3
        val visible = BooleanArray(scene.materials.size) { !scene.materials[it].hidden }
        materialVisible = visible
        renderer.setVisibility(visible)
        val pad = (12 * resources.displayMetrics.density).toInt()
        for ((i, m) in scene.materials.withIndex()) {
            if (matTris[i] == 0) continue
            val c = m.color
            materialsList.addView(CheckBox(this).apply {
                text = "${m.name}  (${String.format("%,d", matTris[i])} triangles)"
                setTextColor(Color.rgb((c[0] * 255).toInt().coerceIn(90, 255), (c[1] * 255).toInt().coerceIn(90, 255), (c[2] * 255).toInt().coerceIn(90, 255)))
                textSize = 14f
                isChecked = visible[i]
                setPadding(pad / 2, pad / 2, pad, 0)
                setOnCheckedChangeListener { _, checked ->
                    visible[i] = checked
                    renderer.setVisibility(visible.copyOf())
                    glView.requestRender()
                }
            })
            materialsList.addView(TextView(this).apply {
                setTextColor(Color.rgb(200, 200, 200))
                textSize = 11f
                setTextIsSelectable(true)
                setPadding(pad * 3, 0, pad, pad)
                text = m.info.substringAfter('\n', "").trimEnd().ifEmpty { m.info }
            })
        }
        materialsButton.visibility = View.VISIBLE
        exportButton.visibility = View.VISIBLE
        if (scene.posedVertices != null) {
            // Blender shows the saved pose by default.
            poseOn = true
            renderer.setUsePose(true)
            poseButton.text = "Rest pose"
            poseButton.visibility = View.VISIBLE
        }
        glView.queueEvent { renderer.setScene(scene) }
        glView.requestRender()
    }

    private fun showError(message: String) {
        spinner.visibility = View.GONE
        status.text = "Couldn't show this model:\n$message"
    }

    private fun setUpTouch() {
        val scale = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                if (detector.scaleFactor > 0f) renderer.zoom(1f / detector.scaleFactor)
                glView.requestRender()
                return true
            }
        })
        val taps = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                renderer.resetCamera()
                glView.requestRender()
                return true
            }
        })

        glView.setOnTouchListener { v, e ->
            scale.onTouchEvent(e)
            taps.onTouchEvent(e)

            // Centroid of the pointers that are still down.
            val skip = if (e.actionMasked == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
            var sx = 0f
            var sy = 0f
            var n = 0
            for (i in 0 until e.pointerCount) {
                if (i == skip) continue
                sx += e.getX(i); sy += e.getY(i); n++
            }
            if (n == 0) return@setOnTouchListener true
            val cx = sx / n
            val cy = sy / n

            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN, MotionEvent.ACTION_POINTER_UP -> {
                    lastX = cx; lastY = cy
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = cx - lastX
                    val dy = cy - lastY
                    lastX = cx; lastY = cy
                    if (e.pointerCount == 1) renderer.orbit(dx, dy) else renderer.pan(dx, dy)
                    glView.requestRender()
                }
                MotionEvent.ACTION_UP -> v.performClick()
            }
            true
        }
    }

    private fun baseName(): String =
        (title?.toString() ?: "model").substringBeforeLast('.').ifBlank { "model" }

    private fun chooseFormat() {
        if (exporting) {
            Toast.makeText(this, "An export is already running.", Toast.LENGTH_SHORT).show()
            return
        }
        val options = arrayOf(
            "GLB (glTF) — one file, opens in most 3D apps",
            "PMX for MikuMikuDance — zip with textures",
        )
        AlertDialog.Builder(this)
            .setTitle("Export what's shown")
            .setItems(options) { _, which ->
                pendingFormat = if (which == 0) "glb" else "pmx"
                val (mime, name) = if (which == 0) "model/gltf-binary" to "${baseName()}.glb"
                else "application/zip" to "${baseName()}_pmx.zip"
                val intent = Intent(Intent.ACTION_CREATE_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE)
                    .setType(mime)
                    .putExtra(Intent.EXTRA_TITLE, name)
                @Suppress("DEPRECATION")
                startActivityForResult(intent, REQUEST_EXPORT)
            }
            .show()
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_EXPORT && resultCode == RESULT_OK) data?.data?.let { export(it, pendingFormat) }
    }

    private fun export(uri: Uri, format: String) {
        val path = blendPath ?: return
        val visible = materialVisible?.copyOf()
        val pose = poseOn
        val name = baseName()
        exporting = true
        exportButton.isEnabled = false
        exportButton.text = "Exporting…"
        Toast.makeText(this, "Exporting… this can take a minute for big models.", Toast.LENGTH_LONG).show()
        Thread {
            val result = runCatching {
                // Reload so textures are available on the CPU (the view already sent them to the GPU).
                val scene = BlendFile.open(File(path)).use { SceneLoader.load(it, cacheDir, withSkin = true) }
                val vis = visible?.takeIf { it.size == scene.materials.size }
                val out = contentResolver.openOutputStream(uri) ?: throw IllegalStateException("Couldn't write the file.")
                out.use {
                    if (format == "glb") ModelExporter.writeGlb(scene, pose, vis, name, it, cacheDir)
                    else ModelExporter.writePmxZip(scene, pose, vis, name, it)
                }
                scene.materials.forEach { m -> m.texture?.recycle(); m.texture = null }
            }
            runOnUiThread {
                exporting = false
                if (isDestroyed) return@runOnUiThread
                exportButton.isEnabled = true
                exportButton.text = "Export"
                result.fold(
                    onSuccess = { Toast.makeText(this, "Exported.", Toast.LENGTH_LONG).show() },
                    onFailure = {
                        val msg = if (it is OutOfMemoryError) "not enough memory" else it.message ?: it.javaClass.simpleName
                        Toast.makeText(this, "Export failed: $msg", Toast.LENGTH_LONG).show()
                    },
                )
            }
        }.start()
    }

    override fun onPause() {
        super.onPause()
        glView.onPause()
    }

    override fun onResume() {
        super.onResume()
        glView.onResume()
    }

    companion object {
        const val EXTRA_PATH = "path"
        const val EXTRA_TITLE = "title"
        private const val REQUEST_EXPORT = 7
    }
}

/** Picks a 4x multisampled config (smooth edges), falling back to plainer ones. */
private class MsaaConfigChooser(private val onChosen: (Boolean) -> Unit) : GLSurfaceView.EGLConfigChooser {
    override fun chooseConfig(egl: javax.microedition.khronos.egl.EGL10, display: javax.microedition.khronos.egl.EGLDisplay):
        javax.microedition.khronos.egl.EGLConfig {
        val es3 = 0x40 // EGL_OPENGL_ES3_BIT_KHR
        val attempts = listOf(
            Triple(4, 24, es3), Triple(0, 24, es3), Triple(0, 16, es3), Triple(0, 16, 4),
        )
        for ((samples, depth, renderable) in attempts) {
            val a = ArrayList<Int>()
            a += listOf(
                javax.microedition.khronos.egl.EGL10.EGL_RED_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_GREEN_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_BLUE_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_DEPTH_SIZE, depth,
                javax.microedition.khronos.egl.EGL10.EGL_RENDERABLE_TYPE, renderable,
            )
            if (samples > 0) a += listOf(
                javax.microedition.khronos.egl.EGL10.EGL_SAMPLE_BUFFERS, 1,
                javax.microedition.khronos.egl.EGL10.EGL_SAMPLES, samples,
            )
            a += javax.microedition.khronos.egl.EGL10.EGL_NONE
            val configs = arrayOfNulls<javax.microedition.khronos.egl.EGLConfig>(1)
            val num = IntArray(1)
            if (egl.eglChooseConfig(display, a.toIntArray(), configs, 1, num) && num[0] > 0) {
                val c = configs[0]
                if (c != null) {
                    onChosen(samples > 0)
                    return c
                }
            }
        }
        throw IllegalArgumentException("No suitable OpenGL ES configuration on this device.")
    }
}
