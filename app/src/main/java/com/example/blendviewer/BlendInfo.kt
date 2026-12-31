package com.example.blendviewer

import java.nio.ByteBuffer

/** What we show on the main screen. */
class BlendInfo(
    val blenderVersion: String,
    val pointerSize: Int,
    val littleEndian: Boolean,
    val compression: String,
    val blockCount: Int,
    val thumbnailWidth: Int,
    val thumbnailHeight: Int,
    val thumbnailArgb: IntArray?,
    /** Category name ("Objects", "Meshes", ...) -> datablock names. */
    val datablocks: Map<String, List<String>>,
    val meshObjectCount: Int,
)

object BlendSummary {

    /** ID block codes we list, in display order. Others (screens, window manager...) are hidden. */
    private val CATEGORIES = linkedMapOf(
        "SC" to "Scenes",
        "OB" to "Objects",
        "GR" to "Collections",
        "ME" to "Meshes",
        "CU" to "Curves / Text objects",
        "CV" to "Curves (hair)",
        "MB" to "Metaballs",
        "PT" to "Point clouds",
        "VO" to "Volumes",
        "AR" to "Armatures",
        "LT" to "Lattices",
        "GD" to "Grease Pencil (legacy)",
        "GP" to "Grease Pencil",
        "CA" to "Cameras",
        "LA" to "Lights",
        "LP" to "Light probes",
        "SK" to "Speakers",
        "MA" to "Materials",
        "TE" to "Textures",
        "IM" to "Images",
        "WO" to "Worlds",
        "NT" to "Node groups",
        "AC" to "Actions",
        "KE" to "Shape keys",
        "PA" to "Particle settings",
        "TX" to "Texts",
        "VF" to "Fonts",
        "SO" to "Sounds",
        "MC" to "Movie clips",
        "BR" to "Brushes",
        "LI" to "Linked libraries",
    )

    private const val MAX_THUMB_BYTES = 16L * 1024 * 1024

    fun read(bf: BlendFile, compression: String): BlendInfo {
        val testCode = BlendFile.codeOf("TEST")
        var thumb: Triple<Int, Int, IntArray>? = null
        val grouped = HashMap<String, MutableList<String>>()
        var meshObjects = 0

        for (i in 0 until bf.blockCount) {
            val c = bf.code(i)
            if (c == testCode) {
                if (thumb == null && bf.length(i) in 8..MAX_THUMB_BYTES) {
                    thumb = decodeThumbnail(bf.read(i))
                }
                continue
            }
            if (c and 0xFFFF != 0) continue // ID blocks have 2-letter codes
            val code = String(charArrayOf(((c ushr 24) and 0xFF).toChar(), ((c ushr 16) and 0xFF).toChar()))
            if (code !in CATEGORIES) continue
            val v = bf.view(i, 4096) ?: continue
            val raw = v.sub("id")?.str("name") ?: continue
            if (raw.isEmpty()) continue
            val name = if (raw.startsWith(code)) raw.substring(2) else raw
            grouped.getOrPut(code) { ArrayList() }.add(name)
            if (code == "OB" && v.int("type") == 1) meshObjects++
        }

        val datablocks = LinkedHashMap<String, List<String>>()
        for ((code, label) in CATEGORIES) {
            grouped[code]?.let { datablocks[label] = it.sortedBy { n -> n.lowercase() } }
        }

        return BlendInfo(
            blenderVersion = bf.version,
            pointerSize = bf.pointerSize,
            littleEndian = bf.littleEndian,
            compression = compression,
            blockCount = bf.blockCount,
            thumbnailWidth = thumb?.first ?: 0,
            thumbnailHeight = thumb?.second ?: 0,
            thumbnailArgb = thumb?.third,
            datablocks = datablocks,
            meshObjectCount = meshObjects,
        )
    }

    /** TEST block: int width, int height, then RGBA bytes stored bottom row first. */
    private fun decodeThumbnail(b: ByteBuffer): Triple<Int, Int, IntArray>? {
        if (b.limit() < 8) return null
        val w = b.getInt(0)
        val h = b.getInt(4)
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return null
        if (b.limit() < 8L + w.toLong() * h * 4) return null
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val src = 8 + (h - 1 - y) * w * 4
            for (x in 0 until w) {
                val p = src + x * 4
                val red = b.get(p).toInt() and 0xFF
                val green = b.get(p + 1).toInt() and 0xFF
                val blue = b.get(p + 2).toInt() and 0xFF
                val alpha = b.get(p + 3).toInt() and 0xFF
                px[y * w + x] = (alpha shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }
        return Triple(w, h, px)
    }
}
