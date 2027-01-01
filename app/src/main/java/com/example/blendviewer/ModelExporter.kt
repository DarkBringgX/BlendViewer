package com.example.blendviewer

import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Writes what the viewer shows (visible materials, current pose, baked / generated
 * textures) as GLB (binary glTF 2.0) or as a PMX model for MikuMikuDance in a zip.
 * Geometry is static: no bones or morphs are exported.
 */
object ModelExporter {

    private const val F = SceneMesh.FLOATS_PER_VERTEX

    /** What gets exported, in output order. */
    private class Prepared(
        val data: FloatArray,
        val mats: List<Int>,
        /** Per exported material: triangles as triples of new vertex indices. */
        val tris: List<IntArray>,
        /** New vertex index -> original vertex index. */
        val verts: IntArray,
        /** New vertex index -> texture coordinates (already adjusted for eyes). */
        val uvs: FloatArray,
        /** Per exported material: texture to write (or null), and whether it needs alpha. */
        val textures: List<Bitmap?>,
        val alpha: List<Boolean>,
    )

    private fun prepare(scene: SceneMesh, usePose: Boolean, visible: BooleanArray?): Prepared {
        val data = if (usePose) scene.posedVertices ?: scene.vertices else scene.vertices
        val byMat = LinkedHashMap<Int, ArrayList<Int>>()
        for (b in scene.batches) {
            val m = scene.materials.getOrNull(b.material) ?: continue
            val show = if (visible != null && b.material in visible.indices) visible[b.material] else !m.hidden
            if (!show) continue
            val list = byMat.getOrPut(b.material) { ArrayList() }
            for (k in b.first until b.first + b.count) list.add(scene.indices[k])
        }
        val mats = byMat.keys.toList()

        val newIndex = IntArray(scene.vertexCount) { -1 }
        val vertMat = IntArray(scene.vertexCount) { -1 }
        val order = ArrayList<Int>()
        val tris = mats.map { mi ->
            val src = byMat[mi]!!
            IntArray(src.size) { k ->
                val v = src[k]
                if (newIndex[v] < 0) {
                    newIndex[v] = order.size
                    order.add(v)
                    vertMat[v] = mi
                }
                newIndex[v]
            }
        }
        val verts = order.toIntArray()

        val uvs = FloatArray(verts.size * 2)
        for ((k, v) in verts.withIndex()) {
            var u = data[v * F + 6]
            var w = data[v * F + 7]
            val m = scene.materials[vertMat[v]]
            if (m.eyeShader) {
                // Eye-plane coordinates (1 = iris edge) -> generated iris texture (iris radius 0.25).
                u = (u * 0.25f + 0.5f).coerceIn(0f, 1f)
                w = (w * 0.25f + 0.5f).coerceIn(0f, 1f)
            }
            uvs[k * 2] = u
            uvs[k * 2 + 1] = w
        }

        val textures = ArrayList<Bitmap?>()
        val alpha = ArrayList<Boolean>()
        for (mi in mats) {
            val m = scene.materials[mi]
            val tex = m.texture?.takeIf { !it.isRecycled }
            when {
                m.eyeShader -> { textures.add(irisTexture(m)); alpha.add(false) }
                tex == null -> { textures.add(null); alpha.add(false) }
                m.maskMode -> { textures.add(maskTexture(m, tex)); alpha.add(true) }
                else -> { textures.add(tex); alpha.add(m.alphaClip) }
            }
        }
        return Prepared(data, mats, tris, verts, uvs, textures, alpha)
    }

    /** Hair and similar: tint color, with the mask channel as alpha. */
    private fun maskTexture(m: SceneMaterial, src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val px = IntArray(w * h)
        src.getPixels(px, 0, w, 0, 0, w, h)
        fun ch(p: Int, c: Int) = when (c) {
            0 -> (p shr 16) and 0xFF
            1 -> (p shr 8) and 0xFF
            2 -> p and 0xFF
            else -> p ushr 24
        }
        for (i in px.indices) {
            val p = px[i]
            val a = ch(p, m.maskChannel)
            val occ = 0.55f + 0.45f * ch(p, m.occlusionChannel) / 255f
            val r = (m.color[0] * occ * 255f).toInt().coerceIn(0, 255)
            val g = (m.color[1] * occ * 255f).toInt().coerceIn(0, 255)
            val b = (m.color[2] * occ * 255f).toInt().coerceIn(0, 255)
            px[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPremultiplied(false)
            setPixels(px, 0, w, 0, 0, w, h)
        }
    }

    /** The viewer's procedural eye as a texture: sclera, iris (radius 0.25) and pupil. */
    private fun irisTexture(m: SceneMaterial): Bitmap {
        val n = 512
        val px = IntArray(n * n)
        val aa = 1.5f / (0.25f * n)
        fun smooth(e0: Float, e1: Float, x: Float): Float {
            val t = ((x - e0) / (e1 - e0)).coerceIn(0f, 1f)
            return t * t * (3 - 2 * t)
        }
        for (y in 0 until n) for (x in 0 until n) {
            val a = ((x + 0.5f) / n - 0.5f) / 0.25f
            val b = ((y + 0.5f) / n - 0.5f) / 0.25f
            val r = sqrt(a * a + b * b)
            val iris = 1f - smooth(1f - aa, 1f + aa, r)
            val pupil = 1f - smooth(m.pupilRatio - aa, m.pupilRatio + aa, r)
            val bright = (0.6f + 0.75f * smooth(m.pupilRatio, 0.9f, r)) * (1f - 0.55f * smooth(0.78f, 1f, r))
            val c = FloatArray(3) { k ->
                var v = m.color[k] + (m.irisColor[k] * bright - m.color[k]) * iris
                v += (0.015f - v) * pupil
                v
            }
            px[y * n + x] = (0xFF shl 24) or ((c[0] * 255).toInt().coerceIn(0, 255) shl 16) or
                ((c[1] * 255).toInt().coerceIn(0, 255) shl 8) or (c[2] * 255).toInt().coerceIn(0, 255)
        }
        return Bitmap.createBitmap(px, n, n, Bitmap.Config.ARGB_8888)
    }

    private fun encode(bmp: Bitmap, png: Boolean): ByteArray {
        val bos = ByteArrayOutputStream()
        bmp.compress(if (png) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG, 92, bos)
        return bos.toByteArray()
    }

    private fun toLinear(c: Float): Double {
        val v = c.coerceIn(0f, 1f).toDouble()
        return if (v <= 0.04045) v / 12.92 else ((v + 0.055) / 1.055).pow(2.4)
    }

    // ------------------------------------------------------------------ GLB

    fun writeGlb(scene: SceneMesh, usePose: Boolean, visible: BooleanArray?, name: String, out: OutputStream, tmpDir: File) {
        val p = prepare(scene, usePose, visible)
        val n = p.verts.size
        val tmp = File(tmpDir, "export.bin")
        val views = JSONArray()
        var offset = 0L

        BufferedOutputStream(FileOutputStream(tmp), 1 shl 16).use { bin ->
            fun pad() {
                while (offset % 4 != 0L) { bin.write(0); offset++ }
            }
            fun view(len: Long, target: Int?): Int {
                val v = JSONObject().put("buffer", 0).put("byteOffset", offset).put("byteLength", len)
                if (target != null) v.put("target", target)
                views.put(v)
                return views.length() - 1
            }
            val buf = ByteBuffer.allocate(1 shl 16).order(ByteOrder.LITTLE_ENDIAN)
            fun flush() {
                bin.write(buf.array(), 0, buf.position())
                offset += buf.position()
                buf.clear()
            }
            fun putF(f: Float) { if (buf.remaining() < 4) flush(); buf.putFloat(f) }
            fun putI(i: Int) { if (buf.remaining() < 4) flush(); buf.putInt(i) }

            // Positions and normals: Blender Z-up -> glTF Y-up (x, z, -y).
            val min = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
            val max = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
            val posView = view(n * 12L, 34962)
            for (v in p.verts) {
                val o = v * F
                val xyz = floatArrayOf(p.data[o], p.data[o + 2], -p.data[o + 1])
                for (k in 0 until 3) {
                    putF(xyz[k])
                    if (xyz[k] < min[k]) min[k] = xyz[k]
                    if (xyz[k] > max[k]) max[k] = xyz[k]
                }
            }
            flush()
            val nrmView = view(n * 12L, 34962)
            for (v in p.verts) {
                val o = v * F
                putF(p.data[o + 3]); putF(p.data[o + 5]); putF(-p.data[o + 4])
            }
            flush()
            val uvView = view(n * 8L, 34962)
            for (k in 0 until n) {
                putF(p.uvs[k * 2]); putF(1f - p.uvs[k * 2 + 1])
            }
            flush()
            val totalIdx = p.tris.sumOf { it.size }
            val idxView = view(totalIdx * 4L, 34963)
            for (t in p.tris) for (i in t) putI(i)
            flush()

            val accessors = JSONArray()
            accessors.put(JSONObject().put("bufferView", posView).put("componentType", 5126).put("count", n).put("type", "VEC3")
                .put("min", JSONArray(min.map { it.toDouble() })).put("max", JSONArray(max.map { it.toDouble() })))
            accessors.put(JSONObject().put("bufferView", nrmView).put("componentType", 5126).put("count", n).put("type", "VEC3"))
            accessors.put(JSONObject().put("bufferView", uvView).put("componentType", 5126).put("count", n).put("type", "VEC2"))

            val images = JSONArray()
            val textures = JSONArray()
            val materials = JSONArray()
            val primitives = JSONArray()
            var idxOffset = 0L
            for ((k, mi) in p.mats.withIndex()) {
                val m = scene.materials[mi]
                val tex = p.textures[k]
                val mat = JSONObject().put("name", m.name).put("doubleSided", true)
                val pbr = JSONObject().put("metallicFactor", 0).put("roughnessFactor", m.roughness.toDouble())
                if (tex != null) {
                    pad()
                    val bytes = encode(tex, p.alpha[k])
                    val iv = view(bytes.size.toLong(), null)
                    bin.write(bytes)
                    offset += bytes.size
                    images.put(JSONObject().put("bufferView", iv).put("mimeType", if (p.alpha[k]) "image/png" else "image/jpeg"))
                    textures.put(JSONObject().put("sampler", 0).put("source", images.length() - 1))
                    pbr.put("baseColorTexture", JSONObject().put("index", textures.length() - 1))
                } else {
                    pbr.put("baseColorFactor", JSONArray(listOf(toLinear(m.color[0]), toLinear(m.color[1]), toLinear(m.color[2]), 1.0)))
                }
                mat.put("pbrMetallicRoughness", pbr)
                if (p.alpha[k]) mat.put("alphaMode", "MASK").put("alphaCutoff", 0.4)
                materials.put(mat)

                accessors.put(JSONObject().put("bufferView", idxView).put("byteOffset", idxOffset)
                    .put("componentType", 5125).put("count", p.tris[k].size).put("type", "SCALAR"))
                idxOffset += p.tris[k].size * 4L
                primitives.put(JSONObject()
                    .put("attributes", JSONObject().put("POSITION", 0).put("NORMAL", 1).put("TEXCOORD_0", 2))
                    .put("indices", accessors.length() - 1)
                    .put("material", materials.length() - 1))
            }
            pad()

            val json = JSONObject()
                .put("asset", JSONObject().put("version", "2.0").put("generator", "Blend Viewer"))
                .put("scene", 0)
                .put("scenes", JSONArray().put(JSONObject().put("nodes", JSONArray().put(0))))
                .put("nodes", JSONArray().put(JSONObject().put("mesh", 0).put("name", name)))
                .put("meshes", JSONArray().put(JSONObject().put("name", name).put("primitives", primitives)))
                .put("accessors", accessors)
                .put("bufferViews", views)
                .put("buffers", JSONArray().put(JSONObject().put("byteLength", offset)))
                .put("materials", materials)
            if (images.length() > 0) {
                json.put("images", images).put("textures", textures)
                json.put("samplers", JSONArray().put(JSONObject().put("magFilter", 9729).put("minFilter", 9987)
                    .put("wrapS", 10497).put("wrapT", 10497)))
            }
            jsonText = json.toString()
        }

        var jsonBytes = jsonText.toByteArray(Charsets.UTF_8)
        val padLen = (4 - jsonBytes.size % 4) % 4
        if (padLen > 0) jsonBytes = jsonBytes + ByteArray(padLen) { ' '.code.toByte() }
        val binLen = tmp.length()
        val total = 12 + 8 + jsonBytes.size + 8 + binLen

        val o = BufferedOutputStream(out, 1 shl 16)
        val hdr = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN)
        hdr.putInt(0x46546C67).putInt(2).putInt(total.toInt())
        hdr.putInt(jsonBytes.size).putInt(0x4E4F534A)
        o.write(hdr.array(), 0, 20)
        o.write(jsonBytes)
        val binHdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putInt(binLen.toInt()).putInt(0x004E4942)
        o.write(binHdr.array())
        FileInputStream(tmp).use { it.copyTo(o, 1 shl 16) }
        o.flush()
        tmp.delete()
    }

    private var jsonText = ""

    // ------------------------------------------------------------------ PMX

    /** Little-endian writer for PMX. */
    private class LE(private val out: OutputStream) {
        private val b = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        fun byte(v: Int) = out.write(v)
        fun short(v: Int) { b.clear(); b.putShort(v.toShort()); out.write(b.array(), 0, 2) }
        fun int(v: Int) { b.clear(); b.putInt(v); out.write(b.array(), 0, 4) }
        fun float(v: Float) { b.clear(); b.putFloat(v); out.write(b.array(), 0, 4) }
        fun text(s: String) {
            val bytes = s.toByteArray(Charsets.UTF_16LE)
            int(bytes.size)
            out.write(bytes)
        }
    }

    /** PMX 2.0 model + textures in a zip. Blender meters -> MMD units (x 12.5). */
    fun writePmxZip(scene: SceneMesh, usePose: Boolean, visible: BooleanArray?, name: String, out: OutputStream) {
        val p = prepare(scene, usePose, visible)
        val scale = 12.5f
        val zip = ZipOutputStream(BufferedOutputStream(out, 1 shl 16))
        val folder = name.replace(Regex("[^A-Za-z0-9 _.-]"), "_").ifEmpty { "model" }

        // Texture files.
        val texPaths = ArrayList<String>()
        val texIndexOfMat = IntArray(p.mats.size) { -1 }
        for ((k, mi) in p.mats.withIndex()) {
            val tex = p.textures[k] ?: continue
            val png = p.alpha[k]
            val safe = scene.materials[mi].name.replace(Regex("[^A-Za-z0-9_.-]"), "_").take(40)
            val path = "tex/%02d_%s.%s".format(k, safe, if (png) "png" else "jpg")
            zip.putNextEntry(ZipEntry("$folder/$path"))
            zip.write(encode(tex, png))
            zip.closeEntry()
            texIndexOfMat[k] = texPaths.size
            texPaths.add(path)
        }

        zip.putNextEntry(ZipEntry("$folder/$folder.pmx"))
        val w = LE(zip)
        w.byte('P'.code); w.byte('M'.code); w.byte('X'.code); w.byte(' '.code)
        w.float(2.0f)
        w.byte(8)
        w.byte(0) // UTF-16LE text
        w.byte(0) // no additional UVs
        w.byte(4) // vertex index size
        w.byte(2) // texture index size
        w.byte(2) // material index size
        w.byte(2) // bone index size
        w.byte(2) // morph index size
        w.byte(2) // rigid body index size
        w.text(name); w.text(name)
        w.text("Exported by Blend Viewer"); w.text("Exported by Blend Viewer")

        // Vertices: Blender (x, y, z) -> MMD (x, z, y), one root bone.
        w.int(p.verts.size)
        for ((k, v) in p.verts.withIndex()) {
            val o = v * F
            w.float(p.data[o] * scale); w.float(p.data[o + 2] * scale); w.float(p.data[o + 1] * scale)
            w.float(p.data[o + 3]); w.float(p.data[o + 5]); w.float(p.data[o + 4])
            w.float(p.uvs[k * 2]); w.float(1f - p.uvs[k * 2 + 1])
            w.byte(0) // BDEF1
            w.short(0)
            w.float(1f) // edge scale
        }

        // Faces, grouped by material. Axis swap flips handedness, so flip winding too.
        w.int(p.tris.sumOf { it.size })
        for (t in p.tris) {
            var i = 0
            while (i + 2 < t.size) {
                w.int(t[i]); w.int(t[i + 2]); w.int(t[i + 1])
                i += 3
            }
        }

        w.int(texPaths.size)
        for (t in texPaths) w.text(t)

        w.int(p.mats.size)
        for ((k, mi) in p.mats.withIndex()) {
            val m = scene.materials[mi]
            val textured = texIndexOfMat[k] >= 0
            val c = if (textured) floatArrayOf(1f, 1f, 1f) else m.color
            w.text(m.name); w.text(m.name)
            w.float(c[0]); w.float(c[1]); w.float(c[2]); w.float(1f) // diffuse
            w.float(0.1f); w.float(0.1f); w.float(0.1f) // specular
            w.float(5f) // specular strength
            w.float(c[0] * 0.5f); w.float(c[1] * 0.5f); w.float(c[2] * 0.5f) // ambient
            w.byte(0x01 or 0x02 or 0x04 or 0x08) // double-sided, shadows
            w.float(0f); w.float(0f); w.float(0f); w.float(1f) // edge color
            w.float(1f) // edge size
            w.short(texIndexOfMat[k])
            w.short(-1) // sphere texture
            w.byte(0) // sphere mode
            w.byte(0) // individual toon
            w.short(-1) // toon texture
            w.text("")
            w.int(p.tris[k].size)
        }

        // One root bone so MMD can load and move the model.
        w.int(1)
        w.text("センター"); w.text("center")
        w.float(0f); w.float(0f); w.float(0f)
        w.short(-1) // parent
        w.int(0) // layer
        w.short(0x0002 or 0x0004 or 0x0008 or 0x0010) // rotate, move, visible, operable
        w.float(0f); w.float(scale); w.float(0f) // tail offset

        w.int(0) // morphs

        w.int(2) // display frames
        w.text("Root"); w.text("Root"); w.byte(1); w.int(1); w.byte(0); w.short(0)
        w.text("表情"); w.text("Exp"); w.byte(1); w.int(0)

        w.int(0) // rigid bodies
        w.int(0) // joints
        zip.closeEntry()
        zip.finish()
        zip.flush()
    }
}
