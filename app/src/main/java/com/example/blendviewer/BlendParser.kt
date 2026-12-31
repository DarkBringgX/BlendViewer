package com.example.blendviewer

import com.github.luben.zstd.ZstdInputStream
import java.io.BufferedInputStream
import java.io.EOFException
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPInputStream

/** What we could read out of a .blend file. */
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
)

/**
 * Minimal reader for Blender's .blend format.
 *
 * A .blend file is a header followed by "blocks". Each block has a 4-byte code
 * and a length. We stream through the file and keep only:
 *  - TEST: the embedded preview thumbnail
 *  - DNA1: the "SDNA" schema that describes every struct in the file
 *  - ID blocks (2-letter codes like OB, ME, MA): the start of each, to read its name
 * Everything else is skipped, so even very large files use little memory.
 */
object BlendParser {

    /** ID block codes we show, in display order. Others (screens, window manager...) are hidden. */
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

    private const val ID_PREFIX_BYTES = 1024
    private const val MAX_THUMB_BYTES = 16 * 1024 * 1024

    fun parse(input: InputStream): BlendInfo {
        val buffered = BufferedInputStream(input, 1 shl 16)
        buffered.mark(16)
        val magic = ByteArray(4)
        val got = readUpTo(buffered, magic)
        buffered.reset()

        val isGzip = got >= 2 && magic[0] == 0x1F.toByte() && magic[1] == 0x8B.toByte()
        val isZstd = got >= 4 && magic[0] == 0x28.toByte() && magic[1] == 0xB5.toByte() &&
            magic[2] == 0x2F.toByte() && magic[3] == 0xFD.toByte()

        val (stream, compression) = when {
            isGzip -> BufferedInputStream(GZIPInputStream(buffered, 1 shl 16), 1 shl 16) to "gzip"
            isZstd -> BufferedInputStream(ZstdInputStream(buffered), 1 shl 16) to "Zstandard"
            else -> buffered to "none"
        }
        return stream.use { parseRaw(Reader(it), compression) }
    }

    private fun parseRaw(r: Reader, compression: String): BlendInfo {
        if (String(r.bytes(7), Charsets.US_ASCII) != "BLENDER") {
            throw IOException("This is not a .blend file (no BLENDER header).")
        }

        val ptrSize: Int
        val little: Boolean
        val version: String
        val largeBHead: Boolean

        val c = (r.bytes(1)[0].toInt() and 0xFF).toChar()
        if (c == '_' || c == '-') {
            // Classic header, e.g. "BLENDER-v405": pointer size, endianness, version.
            ptrSize = if (c == '_') 4 else 8
            little = (r.bytes(1)[0].toInt() and 0xFF).toChar() == 'v'
            val v = String(r.bytes(3), Charsets.US_ASCII)
            version = "${v[0]}.${v.substring(1).toInt()}"
            largeBHead = false
        } else if (c.isDigit()) {
            // Blender 5.0+ header, e.g. "BLENDER17-01v0500".
            val rest = String(r.bytes(9), Charsets.US_ASCII) // "7-01v0500"
            val headerSize = "$c${rest[0]}".toInt()
            val format = rest.substring(2, 4)
            if (format != "01") throw IOException("Unsupported .blend file format version $format.")
            little = rest[4] == 'v'
            val v = rest.substring(5, 9)
            version = "${v.substring(0, 2).toInt()}.${v.substring(2, 4).toInt()}"
            ptrSize = 8
            largeBHead = true
            if (headerSize > 17) r.skip((headerSize - 17).toLong())
        } else {
            throw IOException("Unrecognized .blend header.")
        }
        r.littleEndian = little

        var dna: ByteArray? = null
        var thumbData: ByteArray? = null
        val idBlocks = ArrayList<Pair<String, ByteArray>>()
        var blockCount = 0

        try {
            while (true) {
                val codeBytes = r.bytes(4)
                val len: Long
                if (largeBHead) {
                    r.int32()            // SDNA index
                    r.int64()            // old memory address
                    len = r.int64()
                    r.int64()            // element count
                } else {
                    len = r.int32().toLong() and 0xFFFFFFFFL
                    r.skip(ptrSize.toLong()) // old memory address
                    r.int32()            // SDNA index
                    r.int32()            // element count
                }
                blockCount++

                val isIdCode = codeBytes[2] == 0.toByte() && codeBytes[3] == 0.toByte()
                val code = if (isIdCode) String(codeBytes, 0, 2, Charsets.US_ASCII)
                else String(codeBytes, Charsets.US_ASCII)

                when {
                    code == "ENDB" -> break
                    code == "DNA1" -> dna = r.bytes(len.toInt())
                    code == "TEST" && len in 8..MAX_THUMB_BYTES -> thumbData = r.bytes(len.toInt())
                    isIdCode && code in CATEGORIES -> {
                        val keep = minOf(len, ID_PREFIX_BYTES.toLong()).toInt()
                        idBlocks.add(code to r.bytes(keep))
                        r.skip(len - keep)
                    }
                    else -> r.skip(len)
                }
            }
        } catch (e: EOFException) {
            if (dna == null) throw IOException("The file ended early. It may be truncated or damaged.")
        }

        // Use the file's own schema to find where the name lives inside each datablock.
        val nameField = dna?.let { runCatching { Sdna.parse(it, little, ptrSize).idNameField() }.getOrNull() }

        val grouped = HashMap<String, MutableList<String>>()
        if (nameField != null) {
            val (offset, size) = nameField
            for ((code, bytes) in idBlocks) {
                val raw = readCString(bytes, offset, size) ?: continue
                // Names are stored with their type prefix, e.g. "OBCube".
                val name = if (raw.startsWith(code)) raw.substring(2) else raw
                grouped.getOrPut(code) { ArrayList() }.add(name)
            }
        }
        val datablocks = LinkedHashMap<String, List<String>>()
        for ((code, label) in CATEGORIES) {
            grouped[code]?.let { datablocks[label] = it.sortedBy { n -> n.lowercase() } }
        }

        val thumb = thumbData?.let { decodeThumbnail(it, little) }

        return BlendInfo(
            blenderVersion = version,
            pointerSize = ptrSize,
            littleEndian = little,
            compression = compression,
            blockCount = blockCount,
            thumbnailWidth = thumb?.first ?: 0,
            thumbnailHeight = thumb?.second ?: 0,
            thumbnailArgb = thumb?.third,
            datablocks = datablocks,
        )
    }

    /** TEST block: int width, int height, then RGBA bytes stored bottom row first. */
    private fun decodeThumbnail(d: ByteArray, little: Boolean): Triple<Int, Int, IntArray>? {
        val bb = ByteBuffer.wrap(d).order(if (little) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN)
        val w = bb.int
        val h = bb.int
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return null
        if (d.size < 8L + w.toLong() * h * 4) return null
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val src = 8 + (h - 1 - y) * w * 4 // flip vertically
            for (x in 0 until w) {
                val p = src + x * 4
                val red = d[p].toInt() and 0xFF
                val green = d[p + 1].toInt() and 0xFF
                val blue = d[p + 2].toInt() and 0xFF
                val alpha = d[p + 3].toInt() and 0xFF
                px[y * w + x] = (alpha shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }
        return Triple(w, h, px)
    }

    private fun readCString(b: ByteArray, offset: Int, maxLen: Int): String? {
        if (offset >= b.size) return null
        val end = minOf(b.size, offset + maxLen)
        var i = offset
        while (i < end && b[i] != 0.toByte()) i++
        if (i == offset) return null
        return String(b, offset, i - offset, Charsets.UTF_8)
    }

    private fun readUpTo(ins: InputStream, b: ByteArray): Int {
        var n = 0
        while (n < b.size) {
            val r = ins.read(b, n, b.size - n)
            if (r < 0) break
            n += r
        }
        return n
    }
}

/** Blender's struct schema ("SDNA"), stored in the DNA1 block. */
private class Sdna(
    private val names: List<String>,
    private val types: List<String>,
    private val typeLengths: IntArray,
    private val structs: List<IntArray>, // [typeIndex, fieldCount, (fieldType, fieldName)*]
    private val ptrSize: Int,
) {
    /** Byte offset and size of the `name` field inside the ID struct. */
    fun idNameField(): Pair<Int, Int>? {
        val s = structs.firstOrNull { types[it[0]] == "ID" } ?: return null
        var offset = 0
        for (f in 0 until s[1]) {
            val type = s[2 + f * 2]
            val name = names[s[3 + f * 2]]
            val size = fieldSize(type, name)
            if (name.trimStart('*').substringBefore('[') == "name") return offset to size
            offset += size
        }
        return null
    }

    private fun fieldSize(typeIndex: Int, name: String): Int {
        val isPointer = name.startsWith("*") || name.startsWith("(*")
        var count = 1
        var i = name.indexOf('[')
        while (i >= 0) {
            val j = name.indexOf(']', i)
            count *= name.substring(i + 1, j).toInt()
            i = name.indexOf('[', j)
        }
        return (if (isPointer) ptrSize else typeLengths[typeIndex]) * count
    }

    companion object {
        fun parse(data: ByteArray, little: Boolean, ptrSize: Int): Sdna {
            val bb = ByteBuffer.wrap(data).order(if (little) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN)

            fun expect(tag: String) {
                val t = String(data, bb.position(), 4, Charsets.US_ASCII)
                if (t != tag) throw IOException("Bad SDNA: expected $tag, found $t")
                bb.position(bb.position() + 4)
            }
            fun align4() = bb.position((bb.position() + 3) and 3.inv())
            fun strings(n: Int): List<String> {
                val out = ArrayList<String>(n)
                repeat(n) {
                    val start = bb.position()
                    var end = start
                    while (data[end] != 0.toByte()) end++
                    out.add(String(data, start, end - start, Charsets.US_ASCII))
                    bb.position(end + 1)
                }
                return out
            }
            fun u16() = bb.short.toInt() and 0xFFFF

            expect("SDNA")
            expect("NAME")
            val names = strings(bb.int)
            align4()
            expect("TYPE")
            val types = strings(bb.int)
            align4()
            expect("TLEN")
            val lengths = IntArray(types.size) { u16() }
            align4()
            expect("STRC")
            val structCount = bb.int
            val structs = List(structCount) {
                val type = u16()
                val fields = u16()
                IntArray(2 + fields * 2).also { a ->
                    a[0] = type
                    a[1] = fields
                    for (k in 0 until fields * 2) a[2 + k] = u16()
                }
            }
            return Sdna(names, types, lengths, structs, ptrSize)
        }
    }
}

/** Small endian-aware stream reader. */
private class Reader(private val ins: InputStream) {
    var littleEndian = true
    private val scratch = ByteArray(8)

    fun bytes(n: Int): ByteArray = ByteArray(n).also { readFully(it, n) }

    fun int32(): Int {
        readFully(scratch, 4)
        return ByteBuffer.wrap(scratch, 0, 4).order(order()).int
    }

    fun int64(): Long {
        readFully(scratch, 8)
        return ByteBuffer.wrap(scratch, 0, 8).order(order()).long
    }

    fun skip(n: Long) {
        var left = n
        while (left > 0) {
            val s = ins.skip(left)
            if (s > 0) {
                left -= s
            } else {
                if (ins.read() < 0) throw EOFException()
                left--
            }
        }
    }

    private fun order() = if (littleEndian) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN

    private fun readFully(b: ByteArray, len: Int) {
        var n = 0
        while (n < len) {
            val r = ins.read(b, n, len - n)
            if (r < 0) throw EOFException()
            n += r
        }
    }
}
