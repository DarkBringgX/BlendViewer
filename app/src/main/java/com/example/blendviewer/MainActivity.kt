package com.example.blendviewer

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView

class MainActivity : Activity() {

    private lateinit var preview: ImageView
    private lateinit var infoText: TextView
    private lateinit var spinner: ProgressBar
    private lateinit var viewButton: Button

    private var currentPath: String? = null
    private var currentName: String = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (16 * resources.displayMetrics.density).toInt()

        val openButton = Button(this).apply {
            text = "Open .blend file"
            setOnClickListener { pickFile() }
        }
        viewButton = Button(this).apply {
            text = "View in 3D"
            visibility = View.GONE
            setOnClickListener { open3D() }
        }
        spinner = ProgressBar(this).apply { visibility = View.GONE }
        preview = ImageView(this).apply {
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            visibility = View.GONE
        }
        infoText = TextView(this).apply {
            textSize = 15f
            setTextIsSelectable(true)
            text = "Pick a .blend file to see its preview image, Blender version, " +
                "the objects, meshes and materials inside it, and a 3D view of the model."
        }

        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            addView(openButton)
            addView(viewButton)
            addView(spinner)
            addView(preview, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply {
                topMargin = pad
            })
            addView(infoText, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply {
                topMargin = pad
            })
        }
        setContentView(ScrollView(this).apply {
            fitsSystemWindows = true
            addView(column)
        })

        if (savedInstanceState == null) handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent?.action == Intent.ACTION_VIEW) intent.data?.let { load(it) }
    }

    private fun pickFile() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE)
            .setType("*/*") // Android doesn't know a MIME type for .blend
        @Suppress("DEPRECATION")
        startActivityForResult(intent, REQUEST_OPEN)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_OPEN && resultCode == RESULT_OK) data?.data?.let { load(it) }
    }

    private fun open3D() {
        val path = currentPath ?: return
        startActivity(
            Intent(this, ViewerActivity::class.java)
                .putExtra(ViewerActivity.EXTRA_PATH, path)
                .putExtra(ViewerActivity.EXTRA_TITLE, currentName)
        )
    }

    private fun load(uri: Uri) {
        val name = displayName(uri)
        spinner.visibility = View.VISIBLE
        preview.visibility = View.GONE
        viewButton.visibility = View.GONE
        currentPath = null
        infoText.text = "Reading $name…"

        Thread {
            val result = runCatching {
                val (file, compression) = BlendFile.copyToCache(this@MainActivity, uri)
                val info = BlendFile.open(file).use { BlendSummary.read(it, compression) }
                file.path to info
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                spinner.visibility = View.GONE
                result.fold(
                    onSuccess = { (path, info) ->
                        currentPath = path
                        currentName = name
                        show(name, info)
                    },
                    onFailure = { infoText.text = "Couldn't read $name:\n${it.message ?: it.javaClass.simpleName}" },
                )
            }
        }.start()
    }

    private fun show(fileName: String, info: BlendInfo) {
        val pixels = info.thumbnailArgb
        if (pixels != null) {
            val bmp = Bitmap.createBitmap(pixels, info.thumbnailWidth, info.thumbnailHeight, Bitmap.Config.ARGB_8888)
            preview.setImageBitmap(bmp)
            preview.visibility = View.VISIBLE
        }
        viewButton.visibility = if (info.meshObjectCount > 0) View.VISIBLE else View.GONE

        val sb = StringBuilder()
        sb.append(fileName).append("\n\n")
        sb.append("Saved with Blender ").append(info.blenderVersion).append('\n')
        sb.append("Compression: ").append(info.compression).append('\n')
        sb.append(if (info.pointerSize == 8) "64-bit" else "32-bit")
            .append(", ").append(if (info.littleEndian) "little-endian" else "big-endian")
            .append(", ").append(info.blockCount).append(" blocks\n")
        sb.append("Mesh objects: ").append(info.meshObjectCount).append('\n')
        if (pixels == null) sb.append("No preview image was saved in this file.\n")

        if (info.datablocks.isEmpty()) sb.append("\nNo named data found.")
        for ((category, names) in info.datablocks) {
            sb.append("\n").append(category).append(" (").append(names.size).append(")\n")
            for (n in names) sb.append("  • ").append(n).append('\n')
        }
        infoText.text = sb
    }

    private fun displayName(uri: Uri): String {
        try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0)?.let { return it }
            }
        } catch (e: Exception) {
            // Fall through to the path.
        }
        return uri.lastPathSegment ?: "file"
    }

    companion object {
        private const val REQUEST_OPEN = 1
    }
}
