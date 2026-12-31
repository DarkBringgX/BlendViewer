package com.example.blendviewer

import android.graphics.Color
import android.opengl.Matrix
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** All visible meshes, already in world space, ready to upload to the GPU. */
class SceneMesh(
    /** 9 floats per vertex: position xyz, normal xyz, color rgb. */
    val vertices: FloatArray,
    val vertexCount: Int,
    val indices: IntArray,
    val indexCount: Int,
    val min: FloatArray,
    val max: FloatArray,
    val objectCount: Int,
    val notes: List<String>,
)

/**
 * Extracts mesh geometry from a .blend file.
 *
 * Supports Blender 2.8–3.x meshes (MVert / MLoop / MPoly layers) and
 * Blender 4.x+ meshes (generic "position" / ".corner_vert" attributes and
 * face offset arrays). Modifiers, shape keys and armature poses are not applied.
 */
object SceneLoader {

    private const val OB_MESH = 1
    private const val CD_MVERT = 0
    private const val CD_MPOLY = 25
    private const val CD_MLOOP = 26

    private const val BASE_HIDDEN = 1 shl 8
    private const val LAYER_COLLECTION_EXCLUDE = 1 shl 4
    private const val LAYER_COLLECTION_HIDE = 1 shl 7
    private const val COLLECTION_HIDE_VIEWPORT = 1 shl 0
    private const val OB_HIDE_VIEWPORT = 1 shl 0

    private const val MAX_TRIANGLES = 6_000_000

    private val DEFAULT_COLOR = floatArrayOf(0.75f, 0.75f, 0.75f)

    fun load(bf: BlendFile): SceneMesh {
        val notes = ArrayList<String>()
        val allObjects = bf.blocksWithCode("OB").map { bf.address(it) }

        fun meshObjects(addresses: Collection<Long>): List<SView> = addresses.mapNotNull { a ->
            bf.viewAt(a)?.takeIf { it.int("type") == OB_MESH && !isHidden(it) }
        }

        val visible = visibleObjects(bf)
        var obs = if (visible != null) meshObjects(allObjects.filter { it in visible }) else emptyList()
        if (obs.isEmpty()) {
            obs = meshObjects(allObjects)
            if (visible != null && obs.isNotEmpty()) notes.add("Couldn't work out which objects are visible, so all meshes are shown.")
        }

        val out = Builder()
        var shown = 0
        var failed = 0
        for (ob in obs) {
            try {
                val me = bf.viewAt(ob.ptr("data")) ?: continue
                val mesh = readMesh(bf, me)
                if (mesh == null) {
                    failed++
                    continue
                }
                val colors = materialColors(bf, ob, me)
                val m = worldMatrix(bf, ob, 0)
                val complete = appendObject(mesh, m, colors, out)
                shown++
                if (!complete) {
                    notes.add("The model is very large, so only part of it is shown.")
                    break
                }
            } catch (e: OutOfMemoryError) {
                notes.add("Ran out of memory, so only part of the model is shown.")
                break
            } catch (e: Exception) {
                failed++
            }
        }
        if (failed > 0) notes.add("$failed mesh object(s) couldn't be read.")

        return SceneMesh(out.v, out.vc, out.idx, out.ic, out.min, out.max, shown, notes)
    }

    // ---------------------------------------------------------------- visibility

    private fun isHidden(ob: SView): Boolean {
        val flag = if (ob.has("visibility_flag")) ob.int("visibility_flag") else ob.int("restrictflag")
        return flag and OB_HIDE_VIEWPORT != 0
    }

    /** Objects in the current scene's view layer that aren't hidden or excluded. */
    private fun visibleObjects(bf: BlendFile): Set<Long>? {
        return try {
            val glob = bf.blocksWithCode("GLOB").firstOrNull()?.let { bf.view(it) }
            var sceneAddr = glob?.ptr("curscene") ?: 0L
            if (bf.blockAt(sceneAddr) < 0) {
                sceneAddr = bf.blocksWithCode("SC").firstOrNull()?.let { bf.address(it) } ?: 0L
            }
            val scene = bf.viewAt(sceneAddr) ?: return null
            val layer = bf.listItems(scene.sub("view_layers")).firstOrNull() ?: return null

            val hidden = HashSet<Long>()
            for (base in bf.listItems(layer.sub("object_bases"))) {
                if (base.int("flag") and BASE_HIDDEN != 0) hidden.add(base.ptr("object"))
            }

            val result = HashSet<Long>()
            val seen = HashSet<Long>()
            fun walk(lc: SView) {
                if (lc.int("flag") and (LAYER_COLLECTION_EXCLUDE or LAYER_COLLECTION_HIDE) != 0) return
                val collAddr = lc.ptr("collection")
                if (!seen.add(collAddr)) return
                val coll = bf.viewAt(collAddr)
                if (coll != null) {
                    if (coll.int("flag") and COLLECTION_HIDE_VIEWPORT != 0) return
                    for (co in bf.listItems(coll.sub("gobject"))) result.add(co.ptr("ob"))
                }
                for (child in bf.listItems(lc.sub("layer_collections"))) walk(child)
            }
            val master = bf.listItems(layer.sub("layer_collections")).firstOrNull() ?: return null
            walk(master)
            result.removeAll(hidden)
            result
        } catch (e: Exception) {
            null
        }
    }

    // ---------------------------------------------------------------- mesh data

    private class RawMesh(
        val positions: FloatArray,
        val faceStart: IntArray,
        val faceSize: IntArray,
        val corners: IntArray,
        val faceMat: IntArray?,
    )

    private class Layer(val type: Int, val name: String, val data: Long)

    private fun layers(bf: BlendFile, cd: SView?): List<Layer> {
        if (cd == null) return emptyList()
        val n = cd.int("totlayer")
        val i = bf.blockAt(cd.ptr("layers"))
        if (i < 0 || n <= 0) return emptyList()
        val def = bf.structOf(i) ?: return emptyList()
        val buf = bf.read(i)
        val out = ArrayList<Layer>()
        for (k in 0 until n) {
            if ((k + 1) * def.size > buf.limit()) break
            val v = SView(bf, def, buf, k * def.size)
            out.add(Layer(v.int("type"), v.str("name") ?: "", v.ptr("data")))
        }
        return out
    }

    private fun readMesh(bf: BlendFile, me: SView): RawMesh? {
        val nv = me.intOf("totvert", "verts_num")
        val nl = me.intOf("totloop", "corners_num")
        val np = me.intOf("totpoly", "faces_num")
        if (nv <= 0 || nl <= 0 || np <= 0) return null

        val vl = layers(bf, me.sub("vdata"))
        val ll = layers(bf, me.sub("ldata"))
        val pl = layers(bf, me.sub("pdata"))

        val positions = vl.firstOrNull { it.name == "position" }?.let { bf.floatArray(it.data, nv * 3) }
            ?: bf.structFieldFloats(vl.firstOrNull { it.type == CD_MVERT }?.data ?: me.ptrOf("mvert"), nv, "co", 3)
            ?: return null

        val corners = ll.firstOrNull { it.name == ".corner_vert" }?.let { bf.intArray(it.data, nl) }
            ?: bf.structFieldInts(ll.firstOrNull { it.type == CD_MLOOP }?.data ?: me.ptrOf("mloop"), nl, "v")
            ?: return null

        val faceStart: IntArray
        val faceSize: IntArray
        var faceMat: IntArray? = null

        val offsetsAddr = me.ptrOf("poly_offset_indices", "face_offset_indices")
        val offsets = if (offsetsAddr != 0L) bf.intArray(offsetsAddr, np + 1) else null
        if (offsets != null) {
            faceStart = IntArray(np) { offsets[it] }
            faceSize = IntArray(np) { offsets[it + 1] - offsets[it] }
        } else {
            val mp = pl.firstOrNull { it.type == CD_MPOLY }?.data ?: me.ptrOf("mpoly")
            faceStart = bf.structFieldInts(mp, np, "loopstart") ?: return null
            faceSize = bf.structFieldInts(mp, np, "totloop") ?: return null
            faceMat = bf.structFieldInts(mp, np, "mat_nr")
        }
        pl.firstOrNull { it.name == "material_index" }?.let { bf.intArray(it.data, np) }?.let { faceMat = it }

        return RawMesh(positions, faceStart, faceSize, corners, faceMat)
    }

    // ---------------------------------------------------------------- materials

    private fun materialColors(bf: BlendFile, ob: SView, me: SView): List<FloatArray> {
        val totcol = me.int("totcol")
        if (totcol <= 0) return emptyList()
        val meshMats = bf.pointerArray(me.ptr("mat"), totcol)
        val obMats = bf.pointerArray(ob.ptr("mat"), ob.int("totcol"))
        val matBits = bf.byteArray(ob.ptr("matbits"), ob.int("totcol"))
        return List(totcol) { k ->
            val useObject = matBits != null && k < matBits.size && matBits[k] != 0.toByte() && k < obMats.size
            val addr = if (useObject) obMats[k] else meshMats.getOrElse(k) { 0L }
            materialColor(bf.viewAt(addr))
        }
    }

    private fun materialColor(mat: SView?): FloatArray {
        if (mat == null) return DEFAULT_COLOR
        val r = mat.float("r")
        val g = mat.float("g")
        val b = mat.float("b")
        val isDefault = abs(r - 0.8f) < 0.01f && abs(g - 0.8f) < 0.01f && abs(b - 0.8f) < 0.01f
        if (!isDefault && (r + g + b) > 0.02f) return floatArrayOf(r, g, b)
        // Viewport color left at Blender's default: give each material its own soft color
        // so different parts of the model are easy to tell apart.
        val name = mat.sub("id")?.str("name") ?: return DEFAULT_COLOR
        val hue = ((name.hashCode().toLong() and 0xFFFFFFFFL) % 360).toFloat()
        val c = Color.HSVToColor(floatArrayOf(hue, 0.30f, 0.88f))
        return floatArrayOf(Color.red(c) / 255f, Color.green(c) / 255f, Color.blue(c) / 255f)
    }

    // ---------------------------------------------------------------- transforms

    private fun identity() = FloatArray(16).also { Matrix.setIdentityM(it, 0) }

    private fun mul(a: FloatArray, b: FloatArray): FloatArray {
        val r = FloatArray(16)
        Matrix.multiplyMM(r, 0, a, 0, b, 0)
        return r
    }

    private fun worldMatrix(bf: BlendFile, ob: SView, depth: Int): FloatArray {
        for (name in arrayOf("obmat", "object_to_world")) {
            if (ob.has(name)) {
                val m = ob.floats(name, 16)
                if (m[15] != 0f && m.all { it.isFinite() }) return m
            }
        }
        val local = localMatrix(ob)
        val parent = ob.ptr("parent")
        if (parent != 0L && depth < 32) {
            val pv = bf.viewAt(parent)
            if (pv != null) {
                val pinv = if (ob.has("parentinv")) ob.floats("parentinv", 16) else identity()
                val pinvOk = pinv[15] != 0f
                return mul(mul(worldMatrix(bf, pv, depth + 1), if (pinvOk) pinv else identity()), local)
            }
        }
        return local
    }

    private fun localMatrix(ob: SView): FloatArray {
        val loc = FloatArray(3) { ob.float("loc", it) + ob.float("dloc", it) }
        val ds = FloatArray(3) { ob.float("dscale", it) }
        val dsValid = ds.any { it != 0f }
        val size = FloatArray(3) { ob.float("size", it) * (if (dsValid) ds[it] else 1f) }

        val rot: FloatArray = when (val mode = ob.int("rotmode")) {
            0 -> quatMatrix(ob.float("quat", 0), ob.float("quat", 1), ob.float("quat", 2), ob.float("quat", 3))
            -1 -> {
                val ax = ob.float("rotAxis", 0)
                val ay = ob.float("rotAxis", 1)
                val az = ob.float("rotAxis", 2)
                val len = sqrt(ax * ax + ay * ay + az * az)
                val angle = ob.float("rotAngle")
                if (len < 1e-8f) identity() else {
                    val s = sin(angle / 2) / len
                    quatMatrix(cos(angle / 2), ax * s, ay * s, az * s)
                }
            }
            else -> {
                val order = arrayOf("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX").getOrElse(mode - 1) { "XYZ" }
                val e = FloatArray(3) { ob.float("rot", it) + ob.float("drot", it) }
                var r = identity()
                for (axis in order) {
                    r = when (axis) {
                        'X' -> mul(rotX(e[0]), r)
                        'Y' -> mul(rotY(e[1]), r)
                        else -> mul(rotZ(e[2]), r)
                    }
                }
                r
            }
        }

        val t = identity()
        t[12] = loc[0]; t[13] = loc[1]; t[14] = loc[2]
        val s = identity()
        s[0] = size[0]; s[5] = size[1]; s[10] = size[2]
        return mul(mul(t, rot), s)
    }

    private fun rotX(a: Float) = identity().also { val c = cos(a); val s = sin(a); it[5] = c; it[6] = s; it[9] = -s; it[10] = c }
    private fun rotY(a: Float) = identity().also { val c = cos(a); val s = sin(a); it[0] = c; it[2] = -s; it[8] = s; it[10] = c }
    private fun rotZ(a: Float) = identity().also { val c = cos(a); val s = sin(a); it[0] = c; it[1] = s; it[4] = -s; it[5] = c }

    private fun quatMatrix(w0: Float, x0: Float, y0: Float, z0: Float): FloatArray {
        val len = sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0)
        if (len < 1e-8f) return identity()
        val w = w0 / len; val x = x0 / len; val y = y0 / len; val z = z0 / len
        val m = identity()
        m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y + w * z); m[2] = 2 * (x * z - w * y)
        m[4] = 2 * (x * y - w * z); m[5] = 1 - 2 * (x * x + z * z); m[6] = 2 * (y * z + w * x)
        m[8] = 2 * (x * z + w * y); m[9] = 2 * (y * z - w * x); m[10] = 1 - 2 * (x * x + y * y)
        return m
    }

    // ---------------------------------------------------------------- building

    private class Builder {
        var v = FloatArray(9 * 65536)
        var vc = 0
        var idx = IntArray(3 * 65536)
        var ic = 0
        val min = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
        val max = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)

        fun addVertex(x: Float, y: Float, z: Float, c: FloatArray): Int {
            if ((vc + 1) * 9 > v.size) v = v.copyOf(v.size * 2)
            val p = vc * 9
            v[p] = x; v[p + 1] = y; v[p + 2] = z
            v[p + 3] = 0f; v[p + 4] = 0f; v[p + 5] = 0f
            v[p + 6] = c[0]; v[p + 7] = c[1]; v[p + 8] = c[2]
            if (x < min[0]) min[0] = x; if (y < min[1]) min[1] = y; if (z < min[2]) min[2] = z
            if (x > max[0]) max[0] = x; if (y > max[1]) max[1] = y; if (z > max[2]) max[2] = z
            return vc++
        }

        fun addNormal(i: Int, nx: Float, ny: Float, nz: Float) {
            val p = i * 9 + 3
            v[p] += nx; v[p + 1] += ny; v[p + 2] += nz
        }

        fun addTriangle(a: Int, b: Int, c: Int) {
            if (ic + 3 > idx.size) idx = idx.copyOf(idx.size * 2)
            idx[ic] = a; idx[ic + 1] = b; idx[ic + 2] = c
            ic += 3
        }

        fun normalize(from: Int) {
            for (i in from until vc) {
                val p = i * 9 + 3
                val l = sqrt(v[p] * v[p] + v[p + 1] * v[p + 1] + v[p + 2] * v[p + 2])
                if (l > 1e-20f) {
                    v[p] /= l; v[p + 1] /= l; v[p + 2] /= l
                } else {
                    v[p] = 0f; v[p + 1] = 0f; v[p + 2] = 1f
                }
            }
        }
    }

    /** Returns false if the triangle limit was reached. */
    private fun appendObject(mesh: RawMesh, m: FloatArray, colors: List<FloatArray>, out: Builder): Boolean {
        val pos = mesh.positions
        val nv = pos.size / 3
        val wp = FloatArray(nv * 3)
        for (i in 0 until nv) {
            val x = pos[i * 3]; val y = pos[i * 3 + 1]; val z = pos[i * 3 + 2]
            wp[i * 3] = m[0] * x + m[4] * y + m[8] * z + m[12]
            wp[i * 3 + 1] = m[1] * x + m[5] * y + m[9] * z + m[13]
            wp[i * 3 + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
        }

        val faceMat = mesh.faceMat
        fun matOf(f: Int): Int {
            if (faceMat == null || f >= faceMat.size) return 0
            val mi = faceMat[f]
            return if (mi < 0 || mi >= colors.size) 0 else mi
        }
        val usedMats = (0 until mesh.faceStart.size).map { matOf(it) }.distinct().sorted()

        val first = out.vc
        val remap = IntArray(nv)
        val corners = mesh.corners
        var complete = true

        for (mat in usedMats) {
            remap.fill(-1)
            val color = colors.getOrNull(mat) ?: DEFAULT_COLOR
            fun map(vi: Int): Int {
                var o = remap[vi]
                if (o < 0) {
                    o = out.addVertex(wp[vi * 3], wp[vi * 3 + 1], wp[vi * 3 + 2], color)
                    remap[vi] = o
                }
                return o
            }
            for (f in mesh.faceStart.indices) {
                if (matOf(f) != mat) continue
                val s = mesh.faceStart[f]
                val n = mesh.faceSize[f]
                if (n < 3 || s < 0 || s + n > corners.size) continue
                val v0 = corners[s]
                if (v0 < 0 || v0 >= nv) continue
                for (k in 1 until n - 1) {
                    val v1 = corners[s + k]
                    val v2 = corners[s + k + 1]
                    if (v1 < 0 || v1 >= nv || v2 < 0 || v2 >= nv) continue
                    val ax = wp[v1 * 3] - wp[v0 * 3]
                    val ay = wp[v1 * 3 + 1] - wp[v0 * 3 + 1]
                    val az = wp[v1 * 3 + 2] - wp[v0 * 3 + 2]
                    val bx = wp[v2 * 3] - wp[v0 * 3]
                    val by = wp[v2 * 3 + 1] - wp[v0 * 3 + 1]
                    val bz = wp[v2 * 3 + 2] - wp[v0 * 3 + 2]
                    val nx = ay * bz - az * by
                    val ny = az * bx - ax * bz
                    val nz = ax * by - ay * bx
                    val a = map(v0)
                    val b = map(v1)
                    val c = map(v2)
                    out.addNormal(a, nx, ny, nz)
                    out.addNormal(b, nx, ny, nz)
                    out.addNormal(c, nx, ny, nz)
                    out.addTriangle(a, b, c)
                    if (out.ic / 3 >= MAX_TRIANGLES) {
                        complete = false
                        break
                    }
                }
                if (!complete) break
            }
            if (!complete) break
        }
        out.normalize(first)
        return complete
    }
}
