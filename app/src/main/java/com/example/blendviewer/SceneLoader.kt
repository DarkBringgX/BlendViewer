package com.example.blendviewer

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import java.io.FileOutputStream
import android.graphics.Color
import android.opengl.Matrix
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** A material as the viewer draws it: a flat color, optionally with an image texture. */
class SceneMaterial(
    val name: String,
    val color: FloatArray,
    /** Decoded texture; the renderer uploads it and then releases it. */
    @Volatile var texture: Bitmap?,
    val alphaClip: Boolean,
    /** The texture is a mask (e.g. hair ATOS): draw [color], use the red channel as alpha. */
    val maskMode: Boolean = false,
    /** See-through surface (glass, cornea): not drawn, so it doesn't hide what's behind it. */
    var hidden: Boolean = false,
    /** Mask mode: which texture channel (0=R..3=A) is coverage, and which is occlusion. */
    var maskChannel: Int = 0,
    var occlusionChannel: Int = 2,
    /** 0 = mirror-like, 1 = fully matte. Controls the size and strength of highlights. */
    var roughness: Float = 0.5f,
    /** Sclera: draw a round iris and pupil from the eye-plane coordinates stored in its UVs. */
    var eyeShader: Boolean = false,
    var irisColor: FloatArray = floatArrayOf(0.30f, 0.20f, 0.12f),
    var pupilRatio: Float = 0.42f,
    /** Human-readable summary of how the texture was chosen (shown in the Materials panel). */
    var info: String = "",
)

/** An armature bone; [parent] is an index into the bone list or -1. */
class SceneBone(
    val name: String,
    val parent: Int,
    val restHead: FloatArray,
    val restTail: FloatArray,
    val poseHead: FloatArray,
    val poseTail: FloatArray,
)

/** A run of triangles in the index buffer that share one material. */
class DrawBatch(val first: Int, val count: Int, val material: Int)

/** All visible meshes, already in world space, ready to upload to the GPU. */
class SceneMesh(
    /** 8 floats per vertex: position xyz, normal xyz, uv. */
    val vertices: FloatArray,
    val vertexCount: Int,
    val indices: IntArray,
    val indexCount: Int,
    val min: FloatArray,
    val max: FloatArray,
    val objectCount: Int,
    val materials: List<SceneMaterial>,
    val batches: List<DrawBatch>,
    val texturedCount: Int,
    val notes: List<String>,
    /** Same layout as [vertices], with the armature's saved pose applied; null if no pose. */
    val posedVertices: FloatArray? = null,
    /** Armature bones (world space, Blender axes). Only filled when loading for export. */
    val bones: List<SceneBone> = emptyList(),
    /** Per vertex: 4 bone indices (-1 = none) and 4 weights. Only filled when loading for export. */
    val vertBones: IntArray? = null,
    val vertWeights: FloatArray? = null,
) {
    companion object {
        const val FLOATS_PER_VERTEX = 8
    }
}

/**
 * Extracts mesh geometry, UVs and textures from a .blend file.
 *
 * Supports Blender 2.8–3.x meshes (MVert / MLoop / MPoly / MLoopUV layers) and
 * Blender 4.x+ meshes (generic attributes and face offset arrays). Textures must
 * be packed in the file. Modifiers, shape keys and armature poses are not applied.
 */
object SceneLoader {

    private const val OB_MESH = 1
    private const val OB_ARMATURE = 25
    private const val PARBONE = 7
    private const val CD_MDEFORMVERT = 2
    private const val CD_MVERT = 0
    private const val CD_MLOOPUV = 16
    private const val CD_MPOLY = 25
    private const val CD_MLOOP = 26
    private const val CD_PROP_FLOAT2 = 49

    private const val BASE_HIDDEN = 1 shl 8
    private const val LAYER_COLLECTION_EXCLUDE = 1 shl 4
    private const val LAYER_COLLECTION_HIDE = 1 shl 7
    private const val COLLECTION_HIDE_VIEWPORT = 1 shl 0
    private const val OB_HIDE_VIEWPORT = 1 shl 0

    private const val MAX_TRIANGLES = 6_000_000
    private const val MAX_TEXTURE_SIZE = 2048

    private val DEFAULT_COLOR = floatArrayOf(0.75f, 0.75f, 0.75f)

    /** Name fragments that suggest a non-color map (normal, masks, roughness...). */
    private val BAD = arrayOf(
        "normal", "nrm", "_n.", "_nm", "rough", "metal", "spec", "_ao", "occlusion", "height", "disp",
        "bump", "mask", "msk", "opacity", "emis", "orm", "_r.", "_m.", "gloss", "atos", "octd", "srm",
        "detail", "cavity", "curv", "sss", "translucen", "thick", "flow", "_id", "noise",
    )

    /** Name fragments that suggest a color (albedo) map. */
    private val GOOD = arrayOf(
        "base", "diff", "albedo", "color", "colour", "_col", "_d.", "_bc", "_c.", "albd", "albm", "alba", "_alb",
    )

    private val PASS_NODES = setOf("NodeReroute", "ShaderNodeMath", "ShaderNodeInvert", "ShaderNodeMapRange", "ShaderNodeClamp", "ShaderNodeValToRGB")

    private val SEE_THROUGH_NODES = setOf(
        "ShaderNodeBsdfGlass", "ShaderNodeBsdfTransparent", "ShaderNodeBsdfRefraction", "ShaderNodeVolumePrincipled",
    )

    private val SEE_THROUGH_WORDS = arrayOf("glass", "cornea", "tearline", "tear_line", "eye_occlusion", "eyeocclusion")

    private val HAIR_WORDS = arrayOf("hair", "lash", "brow", "beard", "fur")

    private val TINT_GOOD = arrayOf("color", "colour", "tint", "albedo", "base", "hair", "diffuse", "iris", "skin", "eye")
    private val TINT_BAD = arrayOf("spec", "sss", "subsurface", "emission", "sheen", "rim", "translucen", "normal", "coat", "fresnel", "shadow")

    private class Candidate(val image: Long, val name: String, val target: String, val score: Int)

    /** [withSkin]: also collect bones and per-vertex weights (for export). */
    fun load(bf: BlendFile, cacheDir: File? = null, withSkin: Boolean = false): SceneMesh =
        Loader(bf, cacheDir, withSkin).run()

    private class SkinResult(val posed: FloatArray?, val boneIdx: IntArray?, val boneW: FloatArray?)

    private class Loader(val bf: BlendFile, cacheRoot: File?, val withSkin: Boolean) {
        val bones = ArrayList<SceneBone>()
        val armBoneMaps = HashMap<Long, Map<String, Int>>()

        /** Folder for baked textures of this particular file, or null. */
        val bakeDir: File? = cacheRoot?.let { root ->
            try {
                var h = 17L
                for (i in 0 until minOf(bf.blockCount, 4000)) h = h * 31 + bf.address(i) + bf.length(i)
                val key = "v${bf.version}_${bf.blockCount}_${bf.fileLength}_${java.lang.Long.toHexString(h)}"
                val all = File(root, "bakes")
                val dir = File(all, key)
                dir.mkdirs()
                dir.setLastModified(System.currentTimeMillis())
                // Keep the three most recently opened files' bakes.
                all.listFiles()?.sortedByDescending { it.lastModified() }?.drop(3)?.forEach { it.deleteRecursively() }
                dir
            } catch (e: Exception) {
                null
            }
        }

        val notes = ArrayList<String>()
        val materials = ArrayList<SceneMaterial>()
        val materialIndex = HashMap<Long, Int>()
        val imageCache = HashMap<Long, Bitmap?>()
        val imageStatus = HashMap<Long, String>()
        val missingImages = LinkedHashSet<String>()
        val unsupportedImages = LinkedHashSet<String>()
        var ddsImages = 0
        val batches = ArrayList<DrawBatch>()

        fun run(): SceneMesh {
            val allObjects = bf.blocksWithCode("OB").map { bf.address(it) }

            fun meshObjects(addresses: Collection<Long>): List<Pair<Long, SView>> = addresses.mapNotNull { a ->
                bf.viewAt(a)?.takeIf { it.int("type") == OB_MESH && !isHidden(it) }?.let { a to it }
            }

            val visible = visibleObjects(bf)
            var obs = if (visible != null) meshObjects(allObjects.filter { it in visible }) else emptyList()
            if (obs.isEmpty()) {
                obs = meshObjects(allObjects)
                if (visible != null && obs.isNotEmpty()) {
                    notes.add("Couldn't work out which objects are visible, so all meshes are shown.")
                }
            }

            val out = Builder(withSkin)
            var shown = 0
            var failed = 0
            var noUv = 0
            var anyPose = false
            for ((obAddr, ob) in obs) {
                try {
                    val meAddr = ob.ptr("data")
                    val me = bf.viewAt(meAddr) ?: continue
                    val mesh = bf.inOwnerOf(meAddr) { readMesh(bf, me) }
                    if (mesh == null) {
                        failed++
                        continue
                    }
                    if (mesh.uv == null) noUv++
                    val slots = materialSlots(ob, obAddr, me, meAddr).map { material(it) }
                        .ifEmpty { listOf(material(0L)) }
                    val m = worldMatrix(bf, ob, 0)
                    val skin = try {
                        skinObject(ob, obAddr, me, meAddr, mesh, m)
                    } catch (e: Exception) {
                        null
                    }
                    if (skin?.posed != null) anyPose = true
                    val complete = appendObject(mesh, m, slots, out, batches, skin?.posed, skin?.boneIdx, skin?.boneW)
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
            try {
                prepareEyes(out)
            } catch (e: Exception) {
                // Purely cosmetic; ignore.
            }
            if (failed > 0) notes.add("$failed mesh object(s) couldn't be read.")
            if (noUv > 0) notes.add("$noUv mesh object(s) have no readable UV map.")
            if (missingImages.isNotEmpty()) {
                notes.add("${missingImages.size} texture(s) aren't packed inside the .blend file, so they can't be shown. " +
                    "In Blender, use File › External Data › Pack Resources, then save.")
            }
            if (ddsImages > 0) notes.add("$ddsImages texture(s) are DDS files, which this app can't read yet.")
            val otherUnsupported = unsupportedImages.size - ddsImages
            if (otherUnsupported > 0) notes.add("$otherUnsupported texture(s) use an image format this app can't read.")

            val textured = materials.count { it.texture != null }
            return SceneMesh(
                out.v, out.vc, out.idx, out.ic, out.min, out.max, shown,
                materials, batches, textured, notes,
                if (anyPose) out.p else null,
                bones,
                if (withSkin) out.bi else null,
                if (withSkin) out.bw else null,
            )
        }

        /**
         * Eye rigs often draw the iris on the sclera ball with a shader (or hide it behind the
         * ball's transparent front), which we can't run. Instead the sclera's UVs are replaced
         * by coordinates on a plane facing out of the eye (1.0 = iris edge), and the fragment
         * shader draws a smooth round iris and pupil from them.
         */
        fun prepareEyes(out: Builder) {
            val scleraMats = materials.indices.filter { "sclera" in materials[it].name.lowercase() }.toSet()
            if (scleraMats.isEmpty()) return
            val irisMats = materials.indices.filter { "iris" in materials[it].name.lowercase() }.toSet()
            val f = SceneMesh.FLOATS_PER_VERTEX
            val v = out.v
            val idx = out.idx

            fun points(mats: Set<Int>): List<FloatArray> {
                val pts = ArrayList<FloatArray>()
                for (bt in batches) if (bt.material in mats) {
                    for (k in bt.first until bt.first + bt.count) {
                        val vi = idx[k]
                        pts.add(floatArrayOf(v[vi * f], v[vi * f + 1], v[vi * f + 2]))
                    }
                }
                return pts
            }
            fun mean(pts: List<FloatArray>) = FloatArray(3) { c -> (pts.sumOf { it[c].toDouble() } / pts.size).toFloat() }
            fun len(x: Float, y: Float, z: Float) = sqrt(x * x + y * y + z * z)

            val scleraPts = points(scleraMats)
            if (scleraPts.isEmpty()) return
            val irisPts = if (irisMats.isEmpty()) emptyList() else points(irisMats)

            val midX = scleraPts.sumOf { it[0].toDouble() }.toFloat() / scleraPts.size
            class Eye(val c: FloatArray, val d: FloatArray, val e1: FloatArray, val e2: FloatArray, val irisR: Float, val r: Float)
            val eyes = HashMap<Boolean, Eye>()
            for (side in listOf(true, false)) {
                val sp = scleraPts.filter { (it[0] < midX) == side }
                if (sp.isEmpty()) continue
                val c = mean(sp)
                val radius = sp.map { len(it[0] - c[0], it[1] - c[1], it[2] - c[2]) }.average().toFloat()
                var d = floatArrayOf(0f, -1f, 0f) // the face points -Y in Blender's front view
                var irisR = radius * 0.48f
                val ip = irisPts.filter { (it[0] < midX) == side }
                if (ip.isNotEmpty()) {
                    val ci = mean(ip)
                    val l = len(ci[0] - c[0], ci[1] - c[1], ci[2] - c[2])
                    if (l > radius * 0.05f) d = floatArrayOf((ci[0] - c[0]) / l, (ci[1] - c[1]) / l, (ci[2] - c[2]) / l)
                    var r = 0f
                    for (p in ip) {
                        val rx = p[0] - c[0]; val ry = p[1] - c[1]; val rz = p[2] - c[2]
                        val al = rx * d[0] + ry * d[1] + rz * d[2]
                        r = maxOf(r, len(rx - al * d[0], ry - al * d[1], rz - al * d[2]))
                    }
                    if (r > radius * 0.2f && r < radius * 0.8f) irisR = r
                }
                // Two axes across the eye's front plane.
                val h = if (abs(d[2]) < 0.9f) floatArrayOf(0f, 0f, 1f) else floatArrayOf(1f, 0f, 0f)
                var e1 = floatArrayOf(d[1] * h[2] - d[2] * h[1], d[2] * h[0] - d[0] * h[2], d[0] * h[1] - d[1] * h[0])
                val l1 = len(e1[0], e1[1], e1[2])
                e1 = floatArrayOf(e1[0] / l1, e1[1] / l1, e1[2] / l1)
                val e2 = floatArrayOf(d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0])
                eyes[side] = Eye(c, d, e1, e2, irisR, radius)
            }
            if (eyes.isEmpty()) return

            // Untextured layers wrapped tightly around the eyeballs (wet layer, cornea,
            // occlusion) are transparent in Blender; drawn solid they hide the eye.
            for ((mi, m) in materials.withIndex()) {
                if (m.hidden || m.texture != null || mi in scleraMats || mi in irisMats) continue
                val pts = points(setOf(mi))
                if (pts.isEmpty()) continue
                val near = pts.count { p ->
                    eyes.values.any { e -> len(p[0] - e.c[0], p[1] - e.c[1], p[2] - e.c[2]) < e.r * 1.6f }
                }
                if (near >= pts.size * 0.9) {
                    m.hidden = true
                    m.info += "\n    (layer around the eye: treated as see-through, not drawn)"
                }
            }

            val irisColor = irisMats.firstOrNull()?.let { materials[it].color } ?: floatArrayOf(0.30f, 0.20f, 0.12f)
            for (mi in scleraMats) {
                val m = materials[mi]
                m.eyeShader = true
                m.irisColor = irisColor
                m.roughness = 0.12f
                m.info += "\n    (round iris and pupil drawn on the front of the eyeball)"
            }

            for (bt in batches) if (bt.material in scleraMats) {
                for (k in bt.first until bt.first + bt.count) {
                    val vi = idx[k]
                    val p = vi * f
                    val x = v[p]; val y = v[p + 1]; val z = v[p + 2]
                    val eye = eyes[x < midX] ?: eyes.values.first()
                    val rx = x - eye.c[0]; val ry = y - eye.c[1]; val rz = z - eye.c[2]
                    val al = rx * eye.d[0] + ry * eye.d[1] + rz * eye.d[2]
                    val px = rx - al * eye.d[0]; val py = ry - al * eye.d[1]; val pz = rz - al * eye.d[2]
                    var a = (px * eye.e1[0] + py * eye.e1[1] + pz * eye.e1[2]) / eye.irisR
                    var b = (px * eye.e2[0] + py * eye.e2[1] + pz * eye.e2[2]) / eye.irisR
                    if (al < 0f) {
                        // Back of the ball: push it far outside the iris.
                        val pl = len(px, py, pz)
                        if (pl < 1e-6f) { a = 99f; b = 0f } else {
                            val scale = (2f * eye.r - pl) / pl
                            a *= scale; b *= scale
                        }
                    }
                    v[p + 6] = a; v[p + 7] = b
                    out.p[p + 6] = a; out.p[p + 7] = b
                }
            }
        }

        // ------------------------------------------------------------ armature pose

        private fun xform(m: FloatArray, v: FloatArray) = floatArrayOf(
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14],
        )

        /** Registers all bones of an armature object (parents first); returns name -> bone index. */
        fun armatureBones(armAddr: Long): Map<String, Int> {
            armBoneMaps[armAddr]?.let { return it }
            val map = HashMap<String, Int>()
            armBoneMaps[armAddr] = map
            val arm = bf.viewAt(armAddr) ?: return map
            val armWorld = worldMatrix(bf, arm, 0)
            val poseHT = bf.inOwnerOf(armAddr) {
                val pose = bf.viewAt(arm.ptr("pose"))
                bf.listItems(pose?.sub("chanbase")).associate {
                    (it.str("name") ?: "") to Pair(it.floats("pose_head", 3), it.floats("pose_tail", 3))
                }
            }
            val armData = arm.ptr("data")
            bf.inOwnerOf(armData) {
                fun walk(list: SView?, parent: Int, depth: Int) {
                    if (depth > 64) return
                    for (bone in bf.listItems(list)) {
                        val name = bone.str("name") ?: ""
                        val rh = xform(armWorld, bone.floats("arm_head", 3))
                        val rt = xform(armWorld, bone.floats("arm_tail", 3))
                        val pht = poseHT[name]
                        val ph = pht?.first?.let { xform(armWorld, it) } ?: rh
                        val pt = pht?.second?.let { xform(armWorld, it) } ?: rt
                        bones.add(SceneBone(name, parent, rh, rt, ph, pt))
                        val idx = bones.size - 1
                        if (!map.containsKey(name)) map[name] = idx
                        walk(bone.sub("childbase"), idx, depth + 1)
                    }
                }
                walk(bf.viewAt(armData)?.sub("bonebase"), -1, 0)
            }
            return map
        }

        /**
         * Armature deformation for a mesh object: positions with the saved pose (null if the
         * pose doesn't move it) and, when [withSkin], up to 4 bone weights per vertex.
         */
        fun skinObject(ob: SView, obAddr: Long, me: SView, meAddr: Long, mesh: RawMesh, meshWorld: FloatArray): SkinResult? {
            val nv = mesh.positions.size / 3
            val par = ob.ptr("parent")
            val parOb = if (par != 0L) bf.viewAt(par) else null

            // Parented straight to a bone (earrings, accessories): follow that bone fully.
            if (withSkin && parOb != null && parOb.int("type") == OB_ARMATURE && ob.int("partype") == PARBONE) {
                val bi = armatureBones(par)[ob.str("parsubstr") ?: ""]
                if (bi != null) {
                    val idx = IntArray(nv * 4) { -1 }
                    val w = FloatArray(nv * 4)
                    for (k in 0 until nv) { idx[k * 4] = bi; w[k * 4] = 1f }
                    return SkinResult(null, idx, w)
                }
            }

            var armAddr = bf.inOwnerOf(obAddr) {
                bf.listItems(ob.sub("modifiers")).firstOrNull {
                    it.def.name == "ArmatureModifierData" && (it.int("mode") and 1) != 0 && it.ptr("object") != 0L
                }?.ptr("object") ?: 0L
            }
            if (armAddr == 0L && parOb != null && parOb.int("type") == OB_ARMATURE) armAddr = par
            if (armAddr == 0L) return null
            val arm = bf.viewAt(armAddr) ?: return null

            val poseMats = bf.inOwnerOf(armAddr) {
                val pose = bf.viewAt(arm.ptr("pose"))
                bf.listItems(pose?.sub("chanbase")).associate { (it.str("name") ?: "") to it.floats("pose_mat", 16) }
            }
            val armData = arm.ptr("data")
            val restMats = HashMap<String, FloatArray>()
            bf.inOwnerOf(armData) {
                fun walk(list: SView?, depth: Int) {
                    if (depth > 64) return
                    for (bone in bf.listItems(list)) {
                        restMats[bone.str("name") ?: ""] = bone.floats("arm_mat", 16)
                        walk(bone.sub("childbase"), depth + 1)
                    }
                }
                walk(bf.viewAt(armData)?.sub("bonebase"), 0)
            }

            val groupNames = bf.inOwnerOf(meAddr) { bf.listItems(me.sub("vertex_group_names")).map { it.str("name") ?: "" } }
                .ifEmpty { bf.inOwnerOf(obAddr) { bf.listItems(ob.sub("defbase")).map { it.str("name") ?: "" } } }
            if (groupNames.isEmpty()) return null

            val armWorld = worldMatrix(bf, arm, 0)
            val armInv = FloatArray(16)
            if (!Matrix.invertM(armInv, 0, armWorld, 0)) return null
            val toArm = mul(armInv, meshWorld)
            val groupMats = Array(groupNames.size) { g ->
                val pm = poseMats[groupNames[g]]
                val rm = restMats[groupNames[g]]
                if (pm == null || rm == null) null else {
                    val ri = FloatArray(16)
                    if (!Matrix.invertM(ri, 0, rm, 0)) null else mul(armWorld, mul(pm, mul(ri, toArm)))
                }
            }

            val dv = bf.inOwnerOf(meAddr) { readDeformVerts(me, nv) } ?: return null
            val (offs, groups, weights) = dv
            val pos = mesh.positions

            // Saved pose.
            var posedOut: FloatArray? = null
            if (groupMats.any { it != null }) {
                val out = FloatArray(nv * 3)
                var maxDelta = 0f
                for (k in 0 until nv) {
                    val x = pos[k * 3]; val y = pos[k * 3 + 1]; val z = pos[k * 3 + 2]
                    val rx = meshWorld[0] * x + meshWorld[4] * y + meshWorld[8] * z + meshWorld[12]
                    val ry = meshWorld[1] * x + meshWorld[5] * y + meshWorld[9] * z + meshWorld[13]
                    val rz = meshWorld[2] * x + meshWorld[6] * y + meshWorld[10] * z + meshWorld[14]
                    var sx = 0f; var sy = 0f; var sz = 0f; var sw = 0f
                    for (t in offs[k] until offs[k + 1]) {
                        val w = weights[t]
                        if (w <= 0f) continue
                        val mm = groupMats.getOrNull(groups[t]) ?: continue
                        sx += w * (mm[0] * x + mm[4] * y + mm[8] * z + mm[12])
                        sy += w * (mm[1] * x + mm[5] * y + mm[9] * z + mm[13])
                        sz += w * (mm[2] * x + mm[6] * y + mm[10] * z + mm[14])
                        sw += w
                    }
                    if (sw > 1e-6f) {
                        out[k * 3] = sx / sw; out[k * 3 + 1] = sy / sw; out[k * 3 + 2] = sz / sw
                    } else {
                        out[k * 3] = rx; out[k * 3 + 1] = ry; out[k * 3 + 2] = rz
                    }
                    maxDelta = maxOf(maxDelta, abs(out[k * 3] - rx), abs(out[k * 3 + 1] - ry), abs(out[k * 3 + 2] - rz))
                }
                if (maxDelta > 1e-4f) posedOut = out
            }

            // Bone weights: the 4 strongest bone groups per vertex, normalized.
            var idxOut: IntArray? = null
            var wOut: FloatArray? = null
            if (withSkin) {
                val boneMap = armatureBones(armAddr)
                val groupBone = IntArray(groupNames.size) { boneMap[groupNames[it]] ?: -1 }
                val bi = IntArray(nv * 4) { -1 }
                val bw = FloatArray(nv * 4)
                for (k in 0 until nv) {
                    for (t in offs[k] until offs[k + 1]) {
                        val g = groups[t]
                        val w = weights[t]
                        if (w <= 0f || g !in groupBone.indices || groupBone[g] < 0) continue
                        val b = groupBone[g]
                        // Same bone listed twice: add up.
                        var slot = -1
                        for (q in 0 until 4) if (bi[k * 4 + q] == b) slot = q
                        if (slot >= 0) { bw[k * 4 + slot] += w; continue }
                        // Otherwise take an empty slot or replace the weakest.
                        var weakest = 0
                        for (q in 1 until 4) if (bw[k * 4 + q] < bw[k * 4 + weakest]) weakest = q
                        if (bi[k * 4 + weakest] < 0 || bw[k * 4 + weakest] < w) {
                            bi[k * 4 + weakest] = b
                            bw[k * 4 + weakest] = w
                        }
                    }
                    var sum = 0f
                    for (q in 0 until 4) if (bi[k * 4 + q] >= 0) sum += bw[k * 4 + q]
                    if (sum > 1e-6f) for (q in 0 until 4) bw[k * 4 + q] /= sum
                }
                idxOut = bi
                wOut = bw
            }
            if (posedOut == null && idxOut == null) return null
            return SkinResult(posedOut, idxOut, wOut)
        }

        /** Vertex group weights: per-vertex offsets into parallel group/weight arrays. */
        fun readDeformVerts(me: SView, nv: Int): Triple<IntArray, IntArray, FloatArray>? {
            val vl = layers(bf, me.sub("vdata"))
            val addr = vl.firstOrNull { it.type == CD_MDEFORMVERT }?.data ?: me.ptrOf("dvert")
            val i = bf.blockAt(addr)
            if (i < 0) return null
            val def = bf.structOf(i) ?: return null
            if (!def.fields.containsKey("dw") || bf.length(i) < nv.toLong() * def.size) return null
            val buf = bf.read(i, nv.toLong() * def.size)
            val offs = IntArray(nv + 1)
            var groups = IntArray(nv * 2)
            var weights = FloatArray(nv * 2)
            var count = 0
            for (k in 0 until nv) {
                offs[k] = count
                val dvv = SView(bf, def, buf, k * def.size)
                val dw = dvv.ptr("dw")
                val tot = dvv.int("totweight")
                if (dw == 0L || tot !in 1..64) continue
                val j = bf.blockAt(dw)
                if (j < 0) continue
                val wd = bf.structOf(j)
                val stride = wd?.size?.takeIf { it > 0 } ?: 8
                val fo = wd?.fields?.get("def_nr")?.offset ?: 0
                val wo = wd?.fields?.get("weight")?.offset ?: 4
                val b = bf.read(j, tot.toLong() * stride)
                for (t in 0 until tot) {
                    if ((t + 1) * stride > b.limit()) break
                    if (count == groups.size) {
                        groups = groups.copyOf(groups.size * 2)
                        weights = weights.copyOf(weights.size * 2)
                    }
                    groups[count] = b.getInt(t * stride + fo)
                    weights[count] = b.getFloat(t * stride + wo)
                    count++
                }
            }
            offs[nv] = count
            return Triple(offs, groups, weights)
        }

        // ------------------------------------------------------------ materials

        fun material(addr: Long): Int = materialIndex.getOrPut(addr) {
            materials.add(bf.inOwnerOf(addr) { resolveMaterial(addr) })
            materials.size - 1
        }

        fun materialSlots(ob: SView, obAddr: Long, me: SView, meAddr: Long): List<Long> {
            val totcol = me.int("totcol")
            if (totcol <= 0) return emptyList()
            val meshMats = bf.inOwnerOf(meAddr) { bf.pointerArray(me.ptr("mat"), totcol) }
            val obMats = bf.inOwnerOf(obAddr) { bf.pointerArray(ob.ptr("mat"), ob.int("totcol")) }
            val matBits = bf.inOwnerOf(obAddr) { bf.byteArray(ob.ptr("matbits"), ob.int("totcol")) }
            return List(totcol) { k ->
                val useObject = matBits != null && k < matBits.size && matBits[k] != 0.toByte() && k < obMats.size
                if (useObject) obMats[k] else meshMats.getOrElse(k) { 0L }
            }
        }

        fun resolveMaterial(addr: Long): SceneMaterial {
            val mat = bf.viewAt(addr) ?: return SceneMaterial("default", DEFAULT_COLOR, null, false, info = "default (no material)")
            val name = (mat.sub("id")?.str("name") ?: "MAmaterial").removePrefix("MA")

            var viewportColor: FloatArray? = null
            var defaultColor: FloatArray? = null
            var tint: FloatArray? = null
            val vr = mat.float("r")
            val vg = mat.float("g")
            val vb = mat.float("b")
            val viewportIsDefault = abs(vr - 0.8f) < 0.01f && abs(vg - 0.8f) < 0.01f && abs(vb - 0.8f) < 0.01f
            if (!viewportIsDefault && vr + vg + vb > 0.02f) viewportColor = floatArrayOf(vr, vg, vb)

            var alphaLinked = false
            var seeThrough = false
            var baseSock: Pair<Long, SView>? = null
            var alphaSock: Pair<Long, SView>? = null
            var baseFromImage = false
            var baseLinked = false
            var traceChannel = -1
            var roughSock: Pair<Long, SView>? = null
            var roughLinked = false
            val treeAddr = mat.ptr("nodetree")
            val candidates = ArrayList<Candidate>()
            val tree = if (mat.int("use_nodes") != 0) bf.viewAt(mat.ptr("nodetree")) else null
            if (tree != null) {
                val nodes = bf.listWithAddresses(tree.sub("nodes"))
                val links = bf.listItems(tree.sub("links"))
                val byAddr = nodes.toMap()
                val upstream = HashSet<Long>()
                val shader = nodes.firstOrNull { idname(it.second).startsWith("ShaderNodeBsdfPrincipled") }?.second
                    ?: nodes.firstOrNull { idname(it.second) == "ShaderNodeBsdfDiffuse" }?.second
                    ?: nodes.firstOrNull { idname(it.second) == "ShaderNodeEmission" }?.second
                if (shader != null) {
                    val sockets = bf.listWithAddresses(shader.sub("inputs"))
                    val base = sockets.firstOrNull { it.second.str("name") == "Base Color" }
                        ?: sockets.firstOrNull { it.second.str("name") == "Color" }
                    baseSock = base
                    if (base != null) {
                        val link = links.firstOrNull { it.ptr("tosock") == base.first }
                        if (link != null) {
                            baseLinked = true
                            baseFromImage = byAddr[link.ptr("fromnode")]?.let { idname(it) == "ShaderNodeTexImage" } == true
                            upstream.addAll(nodesUpstream(link.ptr("fromnode"), links))
                            tint = findTint(upstream, byAddr, links)
                        } else {
                            defaultColor = socketColor(base.second)
                        }
                    }
                    val alpha = sockets.firstOrNull { it.second.str("name") == "Alpha" }
                    if (alpha != null) {
                        alphaSock = alpha
                        alphaLinked = links.any { it.ptr("tosock") == alpha.first }
                        traceChannel = traceAlphaChannel(alpha.first, byAddr, links)
                        if (!alphaLinked) socketFloat(alpha.second)?.let { if (it < 0.5f) seeThrough = true }
                    }
                    val rough = sockets.firstOrNull { it.second.str("name") == "Roughness" }
                    if (rough != null) {
                        roughSock = rough
                        roughLinked = links.any { it.ptr("tosock") == rough.first }
                    }
                    val transmission = sockets.firstOrNull {
                        val n = it.second.str("name")
                        n == "Transmission" || n == "Transmission Weight"
                    }
                    if (transmission != null && links.none { it.ptr("tosock") == transmission.first }) {
                        socketFloat(transmission.second)?.let { if (it >= 0.5f) seeThrough = true }
                    }
                }

                // Every image texture node is a candidate; score them by name, by the
                // socket they feed, and by whether they lead into Base Color.
                for ((nodeAddr, node) in nodes) {
                    if (idname(node) != "ShaderNodeTexImage") continue
                    val img = node.ptr("id")
                    if (img == 0L) continue
                    val imageName = (bf.viewAt(img)?.sub("id")?.str("name") ?: "IM?").removePrefix("IM")
                    val target = links.firstOrNull { it.ptr("fromnode") == nodeAddr }?.let { l ->
                        val toNode = byAddr[l.ptr("tonode")]
                        val sock = toNode?.let { tn ->
                            bf.listWithAddresses(tn.sub("inputs")).firstOrNull { it.first == l.ptr("tosock") }?.second?.str("name")
                        }
                        sock ?: ""
                    } ?: ""
                    var score = nameScore(imageName.lowercase() + " " + (node.str("name") ?: "").lowercase())
                    val t = target.lowercase()
                    if (GOOD.any { it.trim('_', '.') in t } || "base" in t || "color" in t) score += 6
                    if (BAD.any { it.trim('_', '.').length > 2 && it.trim('_', '.') in t }) score -= 6
                    if (nodeAddr in upstream) score += 4
                    candidates.add(Candidate(img, imageName, target, score))
                }
            }

            val best = candidates.maxByOrNull { it.score }?.takeIf { it.score > -5 }
            var guessedHair = false
            val lname = name.lowercase()
            if (best != null && best.score < 0 && tint == null &&
                (HAIR_WORDS.any { it in lname } || HAIR_WORDS.any { it in best.name.lowercase() })
            ) {
                tint = floatArrayOf(0.030f, 0.018f, 0.012f) // dark brown (linear)
                guessedHair = true
            }
            // No real color map, only a mask (like SF6 hair "ATOS"): color comes from a tint.
            val maskMode = best != null && best.score < 0 && tint != null
            val blend = mat.int("blend_method")
            val alphaClip = maskMode || alphaLinked || (mat.has("blend_method") && blend != 0)
            // Base Color goes through other nodes (masks, tints, mixes): bake the result.
            // Bakes are saved in the app cache so the same file opens quickly next time.
            var bakeNote = ""
            var baked: Bitmap? = null
            val bs = baseSock
            if (!maskMode && tree != null && bs != null && baseLinked && !baseFromImage && candidates.isNotEmpty()) {
                val cacheFile = bakeDir?.let { File(it, java.lang.Long.toHexString(addr) + if (alphaLinked) ".png" else ".jpg") }
                if (cacheFile != null && cacheFile.exists()) {
                    baked = try {
                        BitmapFactory.decodeFile(cacheFile.path, BitmapFactory.Options().apply {
                            inPremultiplied = false
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                        })
                    } catch (e: Throwable) {
                        null
                    }
                    if (baked != null) bakeNote = "baked texture loaded from cache (${baked.width}×${baked.height})"
                }
                if (baked == null) {
                    try {
                        val baker = NodeBaker(bf) { decodeForBake(it) }
                        val asock = if (alphaLinked) alphaSock else null
                        baked = baker.bake(treeAddr, tree, bs.first, bs.second, asock?.first ?: 0L, asock?.second, MAX_TEXTURE_SIZE)
                        if (baked != null) {
                            bakeNote = "baked from ${baker.nodeCount} shader nodes (${baked.width}×${baked.height})"
                            if (cacheFile != null) try {
                                FileOutputStream(cacheFile).use {
                                    baked.compress(if (alphaLinked) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG, 93, it)
                                }
                            } catch (e: Exception) {
                                cacheFile.delete()
                            }
                        }
                    } catch (e: Throwable) {
                        bakeNote = "couldn't bake shader: ${e.javaClass.simpleName}"
                    }
                }
            }

            // Roughness: the socket's value, or the average of whatever feeds it.
            var roughness = if (maskMode) 0.45f else 0.5f
            val rs = roughSock
            if (tree != null && rs != null) {
                val roughFile = bakeDir?.let { File(it, java.lang.Long.toHexString(addr) + ".rough") }
                val cached = try { roughFile?.takeIf { it.exists() }?.readText()?.trim()?.toFloatOrNull() } catch (e: Exception) { null }
                if (cached != null) {
                    roughness = cached
                } else {
                    val r = if (roughLinked) {
                        try {
                            NodeBaker(bf) { decodeForBake(it) }.averageFloat(treeAddr, tree, rs.first, rs.second)
                        } catch (e: Throwable) {
                            null
                        }
                    } else socketFloat(rs.second)
                    if (r != null && r.isFinite()) {
                        roughness = r.coerceIn(0f, 1f)
                        try { roughFile?.writeText(roughness.toString()) } catch (e: Exception) { }
                    }
                }
            }
            val texture = baked ?: best?.let { loadImage(it.image) }
            val lname2 = name.lowercase()
            if (best == null && SEE_THROUGH_WORDS.any { it in lname2 }) seeThrough = true
            if (tree != null && best == null && nodesOfTree(tree).any { idname(it) in SEE_THROUGH_NODES }) seeThrough = true
            // Nothing usable from Base Color: try the material's name (eye materials often say
            // "Iris (Dark Brown)", "Sclera"), then any color node in the whole shader.
            var source = ""
            var color: FloatArray? = null
            if (best == null && tint == null && defaultColor == null) {
                color = colorFromName(lname2)
                if (color != null) source = " (from material name)"
                if (color == null && tree != null) {
                    val nodes = bf.listWithAddresses(tree.sub("nodes"))
                    val found = ArrayList<Pair<Float, FloatArray>>()
                    collectTints(nodes.map { it.first }.toSet(), nodes.toMap(), bf.listItems(tree.sub("links")), 0f, 0, found)
                    found.maxByOrNull { it.first }?.takeIf { it.first > -2f }?.let {
                        color = toSrgb(it.second)
                        source = " (color node in shader)"
                    }
                }
            }
            if (color == null) {
                val linearColor = tint ?: defaultColor ?: viewportColor
                color = linearColor?.let { toSrgb(it) }
            }
            val finalColor = color ?: pastel(name)

            val info = StringBuilder()
            info.append(name).append(" → ")
            if (best == null) info.append("no texture") else info.append(best.name).append(" (").append(imageStatus[best.image] ?: "?").append(")")
            for (c in candidates.sortedByDescending { it.score }) {
                if (c === best) continue
                info.append("\n    · ").append(c.name)
                if (c.target.isNotEmpty()) info.append(" → ").append(c.target)
                info.append("  [").append(c.score).append("]")
            }
            if (best != null && best.target.isNotEmpty()) info.append("\n    (chosen image feeds: ").append(best.target).append(")")
            if (bakeNote.isNotEmpty()) info.append("\n    (").append(bakeNote).append(")")
            if (maskMode) info.append("\n    (used as a mask with the tint color)")
            if (seeThrough) info.append("\n    (see-through: not drawn)")
            info.append("\n    color: ").append(finalColor.joinToString(", ") { "%.2f".format(it) })
            info.append(if (source.isNotEmpty()) source else if (guessedHair) " (no tint found: default hair color)" else if (tint != null) " (tint from nodes)" else if (defaultColor != null) " (Base Color)" else if (viewportColor != null) " (viewport)" else " (auto)")
            var maskChannel = 0
            var occChannel = 2
            if (maskMode && texture != null) {
                maskChannel = if (traceChannel >= 0) traceChannel else guessCoverageChannel(texture)
                occChannel = if (maskChannel == 2) 1 else 2
                info.append("\n    (hair coverage from ").append("RGBA"[maskChannel])
                    .append(if (traceChannel >= 0) " channel, linked to Alpha)" else " channel, guessed from the image)")
            }
            info.append("\n    roughness: ").append("%.2f".format(roughness))
            return SceneMaterial(
                name, finalColor, texture, alphaClip, maskMode, seeThrough, maskChannel, occChannel,
                roughness = roughness, info = info.toString(),
            )
        }

        fun idname(node: SView) = node.str("idname") ?: ""

        /** All node addresses that feed into [start], directly or indirectly. */
        fun nodesUpstream(start: Long, links: List<SView>): Set<Long> {
            val queue = ArrayDeque<Long>()
            val seen = HashSet<Long>()
            queue.add(start)
            while (queue.isNotEmpty() && seen.size < 512) {
                val a = queue.removeFirst()
                if (!seen.add(a)) continue
                for (l in links) if (l.ptr("tonode") == a) queue.add(l.ptr("fromnode"))
            }
            return seen
        }

        /** Screen (sRGB) color suggested by words in a material name, for eyes. */
        fun colorFromName(n: String): FloatArray? {
            if ("sclera" in n || "eyewhite" in n || "eye_white" in n) return floatArrayOf(0.88f, 0.85f, 0.82f)
            val isEye = "iris" in n || "eye" in n || "pupil" in n
            if (!isEye) return null
            return when {
                "dark brown" in n || "darkbrown" in n -> floatArrayOf(0.22f, 0.13f, 0.07f)
                "hazel" in n -> floatArrayOf(0.45f, 0.33f, 0.16f)
                "amber" in n -> floatArrayOf(0.62f, 0.42f, 0.14f)
                "brown" in n -> floatArrayOf(0.36f, 0.22f, 0.11f)
                "blue" in n -> floatArrayOf(0.25f, 0.45f, 0.70f)
                "green" in n -> floatArrayOf(0.30f, 0.50f, 0.30f)
                "grey" in n || "gray" in n -> floatArrayOf(0.50f, 0.54f, 0.58f)
                "black" in n -> floatArrayOf(0.08f, 0.06f, 0.05f)
                "red" in n -> floatArrayOf(0.60f, 0.12f, 0.10f)
                "pupil" in n -> floatArrayOf(0.03f, 0.03f, 0.03f)
                "iris" in n -> floatArrayOf(0.30f, 0.20f, 0.12f)
                else -> null
            }
        }

        fun nodesOfTree(tree: SView): List<SView> = bf.listItems(tree.sub("nodes"))

        /** The number stored on a float socket, if it is one. */
        fun socketFloat(sock: SView): Float? {
            val dv = bf.viewAt(sock.ptr("default_value")) ?: return null
            if (dv.def.name != "bNodeSocketValueFloat") return null
            return dv.float("value")
        }

        /** The color value stored on a socket, if it's a color socket. */
        fun socketColor(sock: SView): FloatArray? {
            val dv = bf.viewAt(sock.ptr("default_value")) ?: return null
            if (dv.def.name != "bNodeSocketValueRGBA") return null
            return dv.floats("value", 3)
        }

        /**
         * Looks for the color that tints a material: an RGB node or an unconnected color
         * input on the nodes feeding Base Color (e.g. a "Hair Color" group input).
         */
        fun findTint(upstream: Set<Long>, byAddr: Map<Long, SView>, links: List<SView>): FloatArray? {
            val found = ArrayList<Pair<Float, FloatArray>>()
            collectTints(upstream, byAddr, links, 0f, 0, found)
            val best = found.maxByOrNull { it.first } ?: return null
            return if (best.first > -2f) best.second else null
        }

        /**
         * Scores color candidates on [nodes]: RGB nodes and unconnected color inputs.
         * Opens node groups (up to 3 levels) because game-model shaders often keep
         * their tint colors inside a group.
         */
        fun collectTints(
            nodes: Set<Long>,
            byAddr: Map<Long, SView>,
            links: List<SView>,
            bonus: Float,
            depth: Int,
            out: MutableList<Pair<Float, FloatArray>>,
        ) {
            val linked = links.map { it.ptr("tosock") }.toHashSet()
            for (a in nodes) {
                val node = byAddr[a] ?: continue
                val id = idname(node)
                if (id == "ShaderNodeRGB") {
                    val o = bf.listItems(node.sub("outputs")).firstOrNull() ?: continue
                    val c = socketColor(o) ?: continue
                    val label = ((node.str("label") ?: "") + " " + (node.str("name") ?: "")).lowercase()
                    var score = 8f + bonus + saturation(c) * 4f
                    if (TINT_GOOD.any { it in label }) score += 5f
                    if (TINT_BAD.any { it in label }) score -= 10f
                    out.add(score to c)
                    continue
                }
                for ((sa, sock) in bf.listWithAddresses(node.sub("inputs"))) {
                    if (sa in linked) continue
                    val c = socketColor(sock) ?: continue
                    val n = (sock.str("name") ?: "").lowercase()
                    var score = bonus + saturation(c) * 4f
                    if (TINT_GOOD.any { it in n }) score += 5f
                    if (TINT_BAD.any { it in n }) score -= 10f
                    if (saturation(c) < 0.03f) score -= 3f
                    out.add(score to c)
                }
                if ((id == "ShaderNodeGroup" || id == "ShaderNodeCustomGroup") && depth < 3) {
                    val treeAddr = node.ptr("id")
                    if (treeAddr != 0L) {
                        bf.inOwnerOf(treeAddr) {
                            val tree = bf.viewAt(treeAddr)
                            if (tree != null) {
                                val inner = bf.listWithAddresses(tree.sub("nodes"))
                                val innerLinks = bf.listItems(tree.sub("links"))
                                collectTints(inner.map { it.first }.toSet(), inner.toMap(), innerLinks, bonus - 1f, depth + 1, out)
                            }
                        }
                    }
                }
            }
        }

        fun saturation(c: FloatArray): Float = maxOf(c[0], c[1], c[2]) - minOf(c[0], c[1], c[2])

        /** Blender stores colors as linear values; the screen expects sRGB. */
        fun toSrgb(c: FloatArray) = FloatArray(3) { i ->
            val v = c[i].coerceIn(0f, 1f)
            if (v <= 0.0031308f) v * 12.92f else (1.055f * Math.pow(v.toDouble(), 1 / 2.4).toFloat() - 0.055f)
        }

        fun nameScore(label: String): Int {
            var score = 0
            for (bad in BAD) if (bad in label) score -= 10
            for (good in GOOD) if (good in label) score += 5
            return score
        }

        /**
         * Follows the link into a shader's Alpha input back to an image channel:
         * an Image Texture's Alpha output (3) or a Separate Color output (0..2).
         */
        fun traceAlphaChannel(alphaSockAddr: Long, byAddr: Map<Long, SView>, links: List<SView>): Int {
            var link = links.firstOrNull { it.ptr("tosock") == alphaSockAddr } ?: return -1
            repeat(12) {
                val node = byAddr[link.ptr("fromnode")] ?: return -1
                val id = idname(node)
                val outs = bf.listWithAddresses(node.sub("outputs"))
                val outIdx = outs.indexOfFirst { it.first == link.ptr("fromsock") }
                when {
                    id == "ShaderNodeTexImage" -> return if (outIdx == 1) 3 else -1
                    id.startsWith("ShaderNodeSeparate") -> return if (outIdx in 0..2) outIdx else -1
                    id in PASS_NODES -> {
                        val ins = bf.listWithAddresses(node.sub("inputs"))
                        val next = ins.firstNotNullOfOrNull { s -> links.firstOrNull { it.ptr("tosock") == s.first } } ?: return -1
                        link = next
                    }
                    else -> return -1
                }
            }
            return -1
        }

        /** The channel that looks most like a coverage mask: the one with the most empty pixels. */
        fun guessCoverageChannel(bmp: Bitmap): Int {
            val low = IntArray(4)
            var total = 0
            val stepX = maxOf(1, bmp.width / 96)
            val stepY = maxOf(1, bmp.height / 96)
            var y = 0
            while (y < bmp.height) {
                var x = 0
                while (x < bmp.width) {
                    val p = bmp.getPixel(x, y)
                    if ((p shr 16) and 0xFF < 40) low[0]++
                    if ((p shr 8) and 0xFF < 40) low[1]++
                    if (p and 0xFF < 40) low[2]++
                    if ((p ushr 24) < 40) low[3]++
                    total++
                    x += stepX
                }
                y += stepY
            }
            val best = (0..3).maxByOrNull { low[it] } ?: 0
            return if (low[best] > total * 0.05) best else 0
        }

        /** Full-resolution pixels of a packed image, for the shader baker. */
        fun decodeForBake(addr: Long): DecodedImage? = try {
            bf.inOwnerOf(addr) {
                val im = bf.viewAt(addr) ?: return@inOwnerOf null
                var pfAddr = bf.listItems(im.sub("packedfiles")).firstOrNull()?.ptr("packedfile") ?: 0L
                if (pfAddr == 0L) pfAddr = im.ptr("packedfile")
                val pf = bf.viewAt(pfAddr) ?: return@inOwnerOf null
                val bytes = bf.byteArray(pf.ptr("data"), pf.int("size")) ?: return@inOwnerOf null
                val bmp = TextureDecoder.decode(bytes, MAX_TEXTURE_SIZE) ?: return@inOwnerOf null
                val px = IntArray(bmp.width * bmp.height)
                bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                val cs = (im.sub("colorspace_settings")?.str("name") ?: "").lowercase()
                val linear = "non-color" in cs || "raw" in cs || "linear" in cs || "data" in cs
                val d = DecodedImage(bmp.width, bmp.height, px, linear)
                bmp.recycle()
                d
            }
        } catch (e: Throwable) {
            null
        }

        fun loadImage(addr: Long): Bitmap? {
            if (imageCache.containsKey(addr)) return imageCache[addr]
            val result = try {
                bf.inOwnerOf(addr) { decodeImage(addr) }
            } catch (e: OutOfMemoryError) {
                null
            } catch (e: Exception) {
                null
            }
            imageCache[addr] = result
            if (result != null) imageStatus[addr] = "${result.width}×${result.height}"
            else if (!imageStatus.containsKey(addr)) imageStatus[addr] = "couldn't load"
            return result
        }

        fun decodeImage(addr: Long): Bitmap? {
            val im = bf.viewAt(addr) ?: return null
            val name = (im.sub("id")?.str("name") ?: "IMimage").removePrefix("IM")
            var pfAddr = bf.listItems(im.sub("packedfiles")).firstOrNull()?.ptr("packedfile") ?: 0L
            if (pfAddr == 0L) pfAddr = im.ptr("packedfile")
            val pf = bf.viewAt(pfAddr)
            if (pf == null) {
                missingImages.add(name)
                imageStatus[addr] = "not packed"
                return null
            }
            val bytes = bf.byteArray(pf.ptr("data"), pf.int("size"))
            if (bytes == null) {
                missingImages.add(name)
                imageStatus[addr] = "not packed"
                return null
            }
            val bmp = TextureDecoder.decode(bytes, MAX_TEXTURE_SIZE)
            if (bmp == null) {
                val dds = TextureDecoder.isDds(bytes)
                if (unsupportedImages.add(name) && dds) ddsImages++
                imageStatus[addr] = if (dds) "DDS, not supported" else "unsupported format"
            }
            return bmp
        }

        fun pastel(name: String): FloatArray {
            val hue = ((name.hashCode().toLong() and 0xFFFFFFFFL) % 360).toFloat()
            val c = Color.HSVToColor(floatArrayOf(hue, 0.30f, 0.88f))
            return floatArrayOf(Color.red(c) / 255f, Color.green(c) / 255f, Color.blue(c) / 255f)
        }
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
            return bf.inOwnerOf(sceneAddr) { sceneVisibility(bf, scene) }
        } catch (e: Exception) {
            null
        }
    }

    private fun sceneVisibility(bf: BlendFile, scene: SView): Set<Long>? {
        run {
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
                    bf.inOwnerOf(collAddr) {
                        for (co in bf.listItems(coll.sub("gobject"))) result.add(co.ptr("ob"))
                    }
                }
                for (child in bf.listItems(lc.sub("layer_collections"))) walk(child)
            }
            val master = bf.listItems(layer.sub("layer_collections")).firstOrNull() ?: return null
            walk(master)
            result.removeAll(hidden)
            return result
        }
    }

    // ---------------------------------------------------------------- mesh data

    private class RawMesh(
        val positions: FloatArray,
        val faceStart: IntArray,
        val faceSize: IntArray,
        val corners: IntArray,
        val faceMat: IntArray?,
        /** Two floats per face corner, or null if the mesh has no UV map. */
        val uv: FloatArray?,
    )

    private class Layer(val type: Int, val name: String, val data: Long, val activeRnd: Int)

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
            out.add(Layer(v.int("type"), v.str("name") ?: "", v.ptr("data"), v.int("active_rnd")))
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

        // Active (render) UV map: legacy MLoopUV layers, or generic 2D float attributes.
        fun pick(list: List<Layer>) = list.getOrElse(list[0].activeRnd) { list[0] }
        val legacyUv = ll.filter { it.type == CD_MLOOPUV }
        val genericUv = ll.filter { it.type == CD_PROP_FLOAT2 && !it.name.startsWith(".") }
        val uv = (if (legacyUv.isNotEmpty()) bf.structFieldFloats(pick(legacyUv).data, nl, "uv", 2) else null)
            ?: (if (genericUv.isNotEmpty()) bf.floatArray(pick(genericUv).data, nl * 2) else null)

        return RawMesh(positions, faceStart, faceSize, corners, faceMat, uv)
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

    private class Builder(val withSkin: Boolean) {
        /** Per vertex: 4 bone indices and 4 weights (only when [withSkin]). */
        var bi = IntArray(if (withSkin) 4 * 65536 else 0)
        var bw = FloatArray(if (withSkin) 4 * 65536 else 0)
        var v = FloatArray(SceneMesh.FLOATS_PER_VERTEX * 65536)
        /** Posed copy of [v] (same layout). */
        var p = FloatArray(SceneMesh.FLOATS_PER_VERTEX * 65536)
        var vc = 0
        var idx = IntArray(3 * 65536)
        var ic = 0
        val min = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
        val max = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)

        fun addVertex(
            rest: FloatArray, rn: FloatArray, posed: FloatArray, pn: FloatArray, i: Int, u: Float, w: Float,
            skinIdx: IntArray?, skinW: FloatArray?,
        ): Int {
            if (withSkin) {
                if ((vc + 1) * 4 > bi.size) {
                    bi = bi.copyOf(bi.size * 2)
                    bw = bw.copyOf(bw.size * 2)
                }
                for (q in 0 until 4) {
                    bi[vc * 4 + q] = if (skinIdx != null) skinIdx[i * 4 + q] else -1
                    bw[vc * 4 + q] = if (skinW != null) skinW[i * 4 + q] else 0f
                }
            }
            val f = SceneMesh.FLOATS_PER_VERTEX
            if ((vc + 1) * f > v.size) {
                v = v.copyOf(v.size * 2)
                p = p.copyOf(p.size * 2)
            }
            val o = vc * f
            val x = rest[i * 3]; val y = rest[i * 3 + 1]; val z = rest[i * 3 + 2]
            v[o] = x; v[o + 1] = y; v[o + 2] = z
            v[o + 3] = rn[i * 3]; v[o + 4] = rn[i * 3 + 1]; v[o + 5] = rn[i * 3 + 2]
            v[o + 6] = u; v[o + 7] = w
            p[o] = posed[i * 3]; p[o + 1] = posed[i * 3 + 1]; p[o + 2] = posed[i * 3 + 2]
            p[o + 3] = pn[i * 3]; p[o + 4] = pn[i * 3 + 1]; p[o + 5] = pn[i * 3 + 2]
            p[o + 6] = u; p[o + 7] = w
            if (x < min[0]) min[0] = x; if (y < min[1]) min[1] = y; if (z < min[2]) min[2] = z
            if (x > max[0]) max[0] = x; if (y > max[1]) max[1] = y; if (z > max[2]) max[2] = z
            return vc++
        }

        fun addTriangle(a: Int, b: Int, c: Int) {
            if (ic + 3 > idx.size) idx = idx.copyOf(idx.size * 2)
            idx[ic] = a; idx[ic + 1] = b; idx[ic + 2] = c
            ic += 3
        }
    }

    /** Returns false if the triangle limit was reached. */
    private fun appendObject(
        mesh: RawMesh,
        m: FloatArray,
        slots: List<Int>,
        out: Builder,
        batches: MutableList<DrawBatch>,
        posed: FloatArray?,
        skinIdx: IntArray?,
        skinW: FloatArray?,
    ): Boolean {
        val pos = mesh.positions
        val nv = pos.size / 3
        val corners = mesh.corners
        val uv = mesh.uv

        // World-space positions.
        val wp = FloatArray(nv * 3)
        for (i in 0 until nv) {
            val x = pos[i * 3]; val y = pos[i * 3 + 1]; val z = pos[i * 3 + 2]
            wp[i * 3] = m[0] * x + m[4] * y + m[8] * z + m[12]
            wp[i * 3 + 1] = m[1] * x + m[5] * y + m[9] * z + m[13]
            wp[i * 3 + 2] = m[2] * x + m[6] * y + m[10] * z + m[14]
        }

        fun faceValid(f: Int): Boolean {
            val s = mesh.faceStart[f]
            val n = mesh.faceSize[f]
            if (n < 3 || s < 0 || s + n > corners.size) return false
            for (k in 0 until n) {
                val vi = corners[s + k]
                if (vi < 0 || vi >= nv) return false
            }
            return true
        }

        // Smooth vertex normals from area-weighted face normals.
        fun normals(w: FloatArray): FloatArray {
            val vn = FloatArray(nv * 3)
            for (f in mesh.faceStart.indices) {
                if (!faceValid(f)) continue
                val s = mesh.faceStart[f]
                val v0 = corners[s]
                for (k in 1 until mesh.faceSize[f] - 1) {
                    val v1 = corners[s + k]
                    val v2 = corners[s + k + 1]
                    val ax = w[v1 * 3] - w[v0 * 3]
                    val ay = w[v1 * 3 + 1] - w[v0 * 3 + 1]
                    val az = w[v1 * 3 + 2] - w[v0 * 3 + 2]
                    val bx = w[v2 * 3] - w[v0 * 3]
                    val by = w[v2 * 3 + 1] - w[v0 * 3 + 1]
                    val bz = w[v2 * 3 + 2] - w[v0 * 3 + 2]
                    val nx = ay * bz - az * by
                    val ny = az * bx - ax * bz
                    val nz = ax * by - ay * bx
                    for (vi in intArrayOf(v0, v1, v2)) {
                        vn[vi * 3] += nx; vn[vi * 3 + 1] += ny; vn[vi * 3 + 2] += nz
                    }
                }
            }
            for (i in 0 until nv) {
                val l = sqrt(vn[i * 3] * vn[i * 3] + vn[i * 3 + 1] * vn[i * 3 + 1] + vn[i * 3 + 2] * vn[i * 3 + 2])
                if (l > 1e-20f) {
                    vn[i * 3] /= l; vn[i * 3 + 1] /= l; vn[i * 3 + 2] /= l
                } else {
                    vn[i * 3 + 2] = 1f
                }
            }
            return vn
        }
        val vn = normals(wp)
        val pp = posed ?: wp
        val pn = if (posed != null) normals(posed) else vn

        val faceMat = mesh.faceMat
        fun slotOf(f: Int): Int {
            if (faceMat == null || f >= faceMat.size) return 0
            val mi = faceMat[f]
            return if (mi < 0 || mi >= slots.size) 0 else mi
        }
        val usedSlots = mesh.faceStart.indices.map { slotOf(it) }.distinct().sorted()

        for (slot in usedSlots) {
            val start = out.ic
            var complete = true
            for (f in mesh.faceStart.indices) {
                if (slotOf(f) != slot || !faceValid(f)) continue
                val s = mesh.faceStart[f]
                val n = mesh.faceSize[f]
                // One output vertex per face corner, so UV seams stay sharp.
                val base = out.vc
                for (k in 0 until n) {
                    val c = s + k
                    val vi = corners[c]
                    val u = if (uv != null && c * 2 + 1 < uv.size) uv[c * 2] else 0f
                    val w = if (uv != null && c * 2 + 1 < uv.size) uv[c * 2 + 1] else 0f
                    out.addVertex(wp, vn, pp, pn, vi, u, w, skinIdx, skinW)
                }
                for (k in 1 until n - 1) out.addTriangle(base, base + k, base + k + 1)
                if (out.ic / 3 >= MAX_TRIANGLES) {
                    complete = false
                    break
                }
            }
            if (out.ic > start) batches.add(DrawBatch(start, out.ic - start, slots[slot]))
            if (!complete) return false
        }
        return true
    }
}
