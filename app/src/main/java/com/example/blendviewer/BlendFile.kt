package com.example.blendviewer

import android.content.Context
import android.net.Uri
import com.github.luben.zstd.ZstdInputStream
import java.io.BufferedInputStream
import java.io.Closeable
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPInputStream

/**
 * Random-access reader for an (uncompressed) .blend file.
 *
 * Opening indexes every block header (code, struct type, old memory address,
 * size, file offset) and parses the SDNA schema. Block contents are only read
 * when asked for, so large files don't need to fit in memory.
 */
class BlendFile private constructor(
    private val raf: RandomAccessFile,
    val version: String,
    val pointerSize: Int,
    val littleEndian: Boolean,
) : Closeable {

    val order: ByteOrder = if (littleEndian) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN
    val fileLength: Long get() = raf.length()
    private val channel = raf.channel

    var blockCount = 0
        private set
    private var codes = IntArray(4096)
    private var sdnaIndex = IntArray(4096)
    private var addresses = LongArray(4096)
    private var lengths = LongArray(4096)
    private var offsets = LongArray(4096)
    private var owners = IntArray(4096)
    private val byAddress = HashMap<Long, Int>()
    /** Addresses used by more than one block (Blender reuses memory between IDs). */
    private val duplicates = HashMap<Long, MutableList<Int>>()
    private var currentOwner = -1
    /** ID block whose data pointer lookups should prefer; -1 for none. */
    private var scopeOwner = -1

    lateinit var sdna: Sdna
        private set

    private fun add(code: Int, sdnaNr: Int, old: Long, len: Long, offset: Long) {
        if (blockCount == codes.size) {
            val n = codes.size * 2
            codes = codes.copyOf(n)
            sdnaIndex = sdnaIndex.copyOf(n)
            addresses = addresses.copyOf(n)
            lengths = lengths.copyOf(n)
            offsets = offsets.copyOf(n)
            owners = owners.copyOf(n)
        }
        // Data blocks belong to the most recent ID block (2-letter code) before them.
        if (code and 0xFFFF == 0 && code != 0) currentOwner = blockCount
        codes[blockCount] = code
        sdnaIndex[blockCount] = sdnaNr
        addresses[blockCount] = old
        lengths[blockCount] = len
        offsets[blockCount] = offset
        owners[blockCount] = currentOwner
        if (old != 0L) {
            val prev = byAddress[old]
            if (prev == null) {
                byAddress[old] = blockCount
            } else {
                duplicates.getOrPut(old) { mutableListOf(prev) }.add(blockCount)
            }
        }
        blockCount++
    }

    fun code(i: Int) = codes[i]
    fun address(i: Int) = addresses[i]
    fun length(i: Int) = lengths[i]
    fun blockAt(address: Long): Int {
        if (address == 0L) return -1
        if (scopeOwner >= 0) {
            duplicates[address]?.let { list ->
                list.firstOrNull { owners[it] == scopeOwner }?.let { return it }
            }
        }
        return byAddress[address] ?: -1
    }

    /**
     * Runs [f] with pointer lookups resolved inside the ID that owns the block at
     * [address], the way Blender itself resolves them when loading a file.
     */
    fun <T> inOwnerOf(address: Long, f: () -> T): T {
        val i = blockAt(address)
        val prev = scopeOwner
        if (i >= 0) scopeOwner = if (owners[i] >= 0) owners[i] else i
        try {
            return f()
        } finally {
            scopeOwner = prev
        }
    }
    fun structOf(i: Int): StructDef? = if (i < 0) null else sdna.structs.getOrNull(sdnaIndex[i])

    fun blocksWithCode(code: String): List<Int> {
        val c = codeOf(code)
        return (0 until blockCount).filter { codes[it] == c }
    }

    /** Reads up to [maxBytes] of block [i]. The buffer uses the file's byte order. */
    fun read(i: Int, maxBytes: Long = Long.MAX_VALUE): ByteBuffer {
        val n = minOf(lengths[i], maxBytes)
        if (n > Int.MAX_VALUE) throw IOException("Block too large to read.")
        val buf = ByteBuffer.allocate(n.toInt()).order(order)
        var pos = offsets[i]
        while (buf.hasRemaining()) {
            val r = channel.read(buf, pos)
            if (r < 0) throw EOFException("The file ended early. It may be truncated.")
            pos += r
        }
        buf.flip()
        return buf
    }

    fun view(i: Int, maxBytes: Long = Long.MAX_VALUE): SView? {
        if (i < 0) return null
        val def = structOf(i) ?: return null
        return SView(this, def, read(i, maxBytes), 0)
    }

    fun viewAt(address: Long): SView? = view(blockAt(address))

    /** Walks a Blender ListBase (first/last) of blocks linked by next pointers. */
    fun listItems(list: SView?): List<SView> = listWithAddresses(list).map { it.second }

    /** Like [listItems], but also returns each item's old memory address. */
    fun listWithAddresses(list: SView?): List<Pair<Long, SView>> {
        val out = ArrayList<Pair<Long, SView>>()
        var addr = list?.ptr("first") ?: 0L
        val seen = HashSet<Long>()
        while (addr != 0L && seen.add(addr)) {
            val v = viewAt(addr) ?: break
            out.add(addr to v)
            addr = v.ptr("next")
        }
        return out
    }

    fun pointerArray(address: Long, n: Int): LongArray {
        val i = blockAt(address)
        if (i < 0 || n <= 0) return LongArray(0)
        val count = minOf(n.toLong(), lengths[i] / pointerSize).toInt()
        val b = read(i, count.toLong() * pointerSize)
        return LongArray(count) {
            if (pointerSize == 4) b.getInt(it * 4).toLong() and 0xFFFFFFFFL else b.getLong(it * 8)
        }
    }

    fun byteArray(address: Long, n: Int): ByteArray? {
        val i = blockAt(address)
        if (i < 0 || n <= 0) return null
        val count = minOf(n.toLong(), lengths[i]).toInt()
        val b = read(i, count.toLong())
        return ByteArray(count).also { b.get(it) }
    }

    fun floatArray(address: Long, n: Int): FloatArray? {
        val i = blockAt(address)
        if (i < 0 || n <= 0 || lengths[i] < n * 4L) return null
        val out = FloatArray(n)
        read(i, n * 4L).asFloatBuffer().get(out)
        return out
    }

    fun intArray(address: Long, n: Int): IntArray? {
        val i = blockAt(address)
        if (i < 0 || n <= 0 || lengths[i] < n * 4L) return null
        val out = IntArray(n)
        read(i, n * 4L).asIntBuffer().get(out)
        return out
    }

    /** Reads [comps] floats of [field] from each of [n] structs stored in one block. */
    fun structFieldFloats(address: Long, n: Int, field: String, comps: Int): FloatArray? {
        val i = blockAt(address)
        if (i < 0 || n <= 0) return null
        val def = structOf(i) ?: return null
        val f = def.fields[field] ?: return null
        val stride = def.size
        if (stride <= 0 || lengths[i] < n.toLong() * stride) return null
        val b = read(i, n.toLong() * stride)
        val out = FloatArray(n * comps)
        for (k in 0 until n) for (c in 0 until comps) {
            out[k * comps + c] = b.getFloat(k * stride + f.offset + c * 4)
        }
        return out
    }

    /** Reads an integer [field] (1, 2 or 4 bytes) from each of [n] structs stored in one block. */
    fun structFieldInts(address: Long, n: Int, field: String): IntArray? {
        val i = blockAt(address)
        if (i < 0 || n <= 0) return null
        val def = structOf(i) ?: return null
        val f = def.fields[field] ?: return null
        val stride = def.size
        if (stride <= 0 || lengths[i] < n.toLong() * stride) return null
        val b = read(i, n.toLong() * stride)
        val es = f.size / maxOf(1, f.count)
        return IntArray(n) {
            val p = it * stride + f.offset
            when (es) {
                1 -> b.get(p).toInt() and 0xFF
                2 -> b.getShort(p).toInt()
                else -> b.getInt(p)
            }
        }
    }

    override fun close() = raf.close()

    companion object {
        private val ENDB = codeOf("ENDB")
        private val DNA1 = codeOf("DNA1")

        fun codeOf(s: String): Int {
            var c = 0
            for (k in 0 until 4) {
                val ch = if (k < s.length) s[k].code and 0xFF else 0
                c = (c shl 8) or ch
            }
            return c
        }

        /**
         * Copies the picked file into the app's cache, decompressing gzip or
         * Zstandard files, so it can be read with random access.
         * Returns the cached file and the compression that was used.
         */
        fun copyToCache(context: Context, uri: Uri): Pair<File, String> {
            val out = File(context.cacheDir, "current.blend")
            val tmp = File(context.cacheDir, "current.blend.part")
            val raw = context.contentResolver.openInputStream(uri)
                ?: throw IOException("Couldn't open the file.")
            var kind = "none"
            BufferedInputStream(raw, 1 shl 16).use { b ->
                b.mark(16)
                val m = ByteArray(4)
                val got = readUpTo(b, m)
                b.reset()
                val isGzip = got >= 2 && m[0] == 0x1F.toByte() && m[1] == 0x8B.toByte()
                val isZstd = got >= 4 && m[0] == 0x28.toByte() && m[1] == 0xB5.toByte() &&
                    m[2] == 0x2F.toByte() && m[3] == 0xFD.toByte()
                val src: InputStream = when {
                    isGzip -> { kind = "gzip"; GZIPInputStream(b, 1 shl 16) }
                    isZstd -> { kind = "Zstandard"; ZstdInputStream(b) }
                    else -> b
                }
                FileOutputStream(tmp).use { src.copyTo(it, 1 shl 16) }
            }
            out.delete()
            if (!tmp.renameTo(out)) throw IOException("Couldn't prepare the file.")
            return out to kind
        }

        fun open(file: File): BlendFile {
            BufferedInputStream(FileInputStream(file), 1 shl 16).use { input ->
                val r = StreamReader(input)
                if (String(r.bytes(7), Charsets.US_ASCII) != "BLENDER") {
                    throw IOException("This is not a .blend file (no BLENDER header).")
                }
                val ptrSize: Int
                val little: Boolean
                val version: String
                val large: Boolean
                var headerLen: Long
                val c = (r.bytes(1)[0].toInt() and 0xFF).toChar()
                if (c == '_' || c == '-') {
                    ptrSize = if (c == '_') 4 else 8
                    little = (r.bytes(1)[0].toInt() and 0xFF).toChar() == 'v'
                    val v = String(r.bytes(3), Charsets.US_ASCII)
                    version = "${v[0]}.${v.substring(1).toInt()}"
                    large = false
                    headerLen = 12
                } else if (c.isDigit()) {
                    // Blender 5.0+ header, e.g. "BLENDER17-01v0500".
                    val rest = String(r.bytes(9), Charsets.US_ASCII)
                    val size = "$c${rest[0]}".toInt()
                    val format = rest.substring(2, 4)
                    if (format != "01") throw IOException("Unsupported .blend format version $format.")
                    little = rest[4] == 'v'
                    val v = rest.substring(5, 9)
                    version = "${v.substring(0, 2).toInt()}.${v.substring(2, 4).toInt()}"
                    ptrSize = 8
                    large = true
                    headerLen = 17
                    if (size > 17) {
                        r.skip((size - 17).toLong())
                        headerLen = size.toLong()
                    }
                } else {
                    throw IOException("Unrecognized .blend header.")
                }
                r.littleEndian = little

                val bf = BlendFile(RandomAccessFile(file, "r"), version, ptrSize, little)
                val bheadSize = if (large) 32 else 16 + ptrSize
                var pos = headerLen
                var dnaBlock = -1
                try {
                    while (true) {
                        val cb = r.bytes(4)
                        val code = ((cb[0].toInt() and 0xFF) shl 24) or ((cb[1].toInt() and 0xFF) shl 16) or
                            ((cb[2].toInt() and 0xFF) shl 8) or (cb[3].toInt() and 0xFF)
                        val sdnaNr: Int
                        val old: Long
                        val len: Long
                        if (large) {
                            sdnaNr = r.int32()
                            old = r.int64()
                            len = r.int64()
                            r.int64()
                        } else {
                            len = r.int32().toLong() and 0xFFFFFFFFL
                            old = if (ptrSize == 4) r.int32().toLong() and 0xFFFFFFFFL else r.int64()
                            sdnaNr = r.int32()
                            r.int32()
                        }
                        pos += bheadSize
                        if (code == ENDB) break
                        if (code == DNA1) dnaBlock = bf.blockCount
                        bf.add(code, sdnaNr, old, len, pos)
                        r.skip(len)
                        pos += len
                    }
                } catch (e: EOFException) {
                    // Truncated file: use what we have.
                }
                if (dnaBlock < 0) {
                    bf.close()
                    throw IOException("Couldn't find the file's data layout. It may be damaged.")
                }
                try {
                    bf.sdna = Sdna.parse(bf.read(dnaBlock), ptrSize)
                } catch (e: Exception) {
                    bf.close()
                    throw e
                }
                return bf
            }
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
}

class Field(val name: String, val type: String, val offset: Int, val size: Int, val isPointer: Boolean, val count: Int)

class StructDef(val name: String, val size: Int, val fields: Map<String, Field>)

/** Blender's struct schema, stored in the DNA1 block. */
class Sdna(val structs: List<StructDef>) {
    val byName: Map<String, StructDef> = structs.associateBy { it.name }

    companion object {
        fun parse(bb: ByteBuffer, ptrSize: Int): Sdna {
            val data = bb.array()
            bb.position(0)
            fun tag(t: String) {
                val s = String(data, bb.position(), 4, Charsets.US_ASCII)
                if (s != t) throw IOException("Bad file layout: expected $t, found $s")
                bb.position(bb.position() + 4)
            }
            fun align4() {
                bb.position((bb.position() + 3) and 3.inv())
            }
            fun strings(n: Int): List<String> {
                val out = ArrayList<String>(n)
                var p = bb.position()
                repeat(n) {
                    var e = p
                    while (data[e] != 0.toByte()) e++
                    out.add(String(data, p, e - p, Charsets.US_ASCII))
                    p = e + 1
                }
                bb.position(p)
                return out
            }
            fun u16() = bb.short.toInt() and 0xFFFF

            tag("SDNA")
            tag("NAME")
            val names = strings(bb.int)
            align4()
            tag("TYPE")
            val types = strings(bb.int)
            align4()
            tag("TLEN")
            val lens = IntArray(types.size) { u16() }
            align4()
            tag("STRC")
            val count = bb.int
            val structs = ArrayList<StructDef>(count)
            repeat(count) {
                val typeIdx = u16()
                val nf = u16()
                val fields = LinkedHashMap<String, Field>()
                var off = 0
                repeat(nf) {
                    val t = u16()
                    val raw = names[u16()]
                    val isPtr = raw.startsWith("*") || raw.startsWith("(*")
                    val cnt = arrayCount(raw)
                    val size = (if (isPtr) ptrSize else lens[t]) * cnt
                    val bare = raw.replace("(", "").replace(")", "").trimStart('*').substringBefore('[')
                    if (!fields.containsKey(bare)) fields[bare] = Field(bare, types[t], off, size, isPtr, cnt)
                    off += size
                }
                structs.add(StructDef(types[typeIdx], lens[typeIdx], fields))
            }
            return Sdna(structs)
        }

        private fun arrayCount(name: String): Int {
            var count = 1
            var i = name.indexOf('[')
            while (i >= 0) {
                val j = name.indexOf(']', i)
                if (j < 0) break
                count *= name.substring(i + 1, j).toIntOrNull() ?: 1
                i = name.indexOf('[', j)
            }
            return count
        }
    }
}

/** A typed view of one struct inside a block's bytes. Missing fields read as 0. */
class SView(val bf: BlendFile, val def: StructDef, val buf: ByteBuffer, val base: Int) {

    fun has(name: String) = def.fields.containsKey(name)

    private fun pos(f: Field, i: Int): Int {
        val es = f.size / maxOf(1, f.count)
        val p = base + f.offset + i * es
        return if (i < 0 || i >= f.count || p < 0 || p + es > buf.limit()) -1 else p
    }

    fun long(name: String, i: Int = 0): Long {
        val f = def.fields[name] ?: return 0
        val p = pos(f, i)
        if (p < 0) return 0
        if (f.isPointer) {
            return if (bf.pointerSize == 4) buf.getInt(p).toLong() and 0xFFFFFFFFL else buf.getLong(p)
        }
        val es = f.size / maxOf(1, f.count)
        return when (f.type) {
            "float" -> buf.getFloat(p).toLong()
            "double" -> buf.getDouble(p).toLong()
            else -> when (es) {
                1 -> buf.get(p).toLong() and 0xFF
                2 -> buf.getShort(p).toLong()
                4 -> buf.getInt(p).toLong()
                8 -> buf.getLong(p)
                else -> 0
            }
        }
    }

    fun int(name: String, i: Int = 0): Int = long(name, i).toInt()

    fun ptr(name: String, i: Int = 0): Long = long(name, i)

    fun float(name: String, i: Int = 0): Float {
        val f = def.fields[name] ?: return 0f
        val p = pos(f, i)
        if (p < 0) return 0f
        return when (f.type) {
            "float" -> buf.getFloat(p)
            "double" -> buf.getDouble(p).toFloat()
            else -> long(name, i).toFloat()
        }
    }

    fun floats(name: String, n: Int) = FloatArray(n) { float(name, it) }

    fun intOf(vararg names: String): Int = names.firstOrNull { has(it) }?.let { int(it) } ?: 0

    fun ptrOf(vararg names: String): Long = names.firstOrNull { has(it) }?.let { ptr(it) } ?: 0L

    fun sub(name: String): SView? {
        val f = def.fields[name] ?: return null
        if (f.isPointer) return null
        val d = bf.sdna.byName[f.type] ?: return null
        return SView(bf, d, buf, base + f.offset)
    }

    fun str(name: String): String? {
        val f = def.fields[name] ?: return null
        val start = base + f.offset
        val end = minOf(start + f.size, buf.limit())
        if (start >= end) return null
        var e = start
        while (e < end && buf.get(e) != 0.toByte()) e++
        val bytes = ByteArray(e - start)
        for (k in bytes.indices) bytes[k] = buf.get(start + k)
        return String(bytes, Charsets.UTF_8)
    }
}

/** Small endian-aware stream reader used while indexing. */
private class StreamReader(private val ins: InputStream) {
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
