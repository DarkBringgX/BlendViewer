package com.example.blendviewer

import android.graphics.Bitmap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/** A decoded image: non-premultiplied ARGB pixels, top row first. */
class DecodedImage(val w: Int, val h: Int, val px: IntArray, val linear: Boolean)

/**
 * Bakes the color that feeds a material's Base Color into a texture by evaluating
 * the shader node graph once per texel. Supports the nodes game-model shaders use to
 * tint textures with masks: Image Texture, Separate/Combine Color, Mix / MixRGB,
 * Math, Invert, Gamma, Bright/Contrast, Color Ramp, RGB, Value, Reroute and node
 * groups. Unknown nodes pass their first input through.
 */
class NodeBaker(
    private val bf: BlendFile,
    private val decodeImage: (Long) -> DecodedImage?,
) {

    // ------------------------------------------------------------------ plan

    private sealed class In {
        /** [isColor]: value is a color/vector, not a single float. */
        class Const(val v: FloatArray, val isColor: Boolean) : In()
        class Link(val node: Int, val out: Int, val isColor: Boolean) : In()
    }

    private enum class Kind { IMAGE, SEPARATE, COMBINE, MIX, MATH, INVERT, GAMMA, BRIGHT_CONTRAST, RAMP, PASS }

    private class PNode(
        val kind: Kind,
        val inputs: List<In>,
        val outCount: Int,
        val intParam: Int = 0,
        val intParam2: Int = 0,
        val flag: Boolean = false,
        val ramp: FloatArray? = null, // pos, r, g, b, a per stop
    )

    private val nodes = ArrayList<PNode>()
    private val images = ArrayList<DecodedImage>()
    private val imageIndex = HashMap<Long, Int>()
    var nodeCount = 0
        private set

    private class Ctx(
        val treeAddr: Long,
        val nodeByAddr: Map<Long, SView>,
        val linkByToSock: Map<Long, SView>,
        val groupInputs: List<In>,
        val depth: Int,
    ) {
        val memo = HashMap<Long, Int>()
    }

    private fun idname(n: SView) = n.str("idname") ?: ""

    private fun makeCtx(treeAddr: Long, tree: SView, groupInputs: List<In>, depth: Int): Ctx {
        val ns = bf.listWithAddresses(tree.sub("nodes"))
        val links = bf.listItems(tree.sub("links"))
        val byTo = HashMap<Long, SView>()
        for (l in links) {
            // Muted links (flag NODE_LINK_MUTED = 1 << 4) don't carry values.
            if (l.int("flag") and (1 shl 4) != 0) continue
            byTo[l.ptr("tosock")] = l
        }
        return Ctx(treeAddr, ns.toMap(), byTo, groupInputs, depth)
    }

    /** Value flowing into input socket [sockAddr] / [sock] of a node in [ctx]. */
    private fun resolveInput(ctx: Ctx, sockAddr: Long, sock: SView): In {
        val link = ctx.linkByToSock[sockAddr]
        if (link != null) return resolveOutput(ctx, link.ptr("fromnode"), link.ptr("fromsock"))
        return constOf(sock)
    }

    private fun constOf(sock: SView): In {
        val dv = bf.viewAt(sock.ptr("default_value"))
        val type = sock.int("type")
        if (dv != null) {
            when (dv.def.name) {
                "bNodeSocketValueRGBA" -> return In.Const(dv.floats("value", 4), true)
                "bNodeSocketValueVector" -> {
                    val v = dv.floats("value", 3)
                    return In.Const(floatArrayOf(v[0], v[1], v[2], 1f), true)
                }
                "bNodeSocketValueFloat" -> return fconst(dv.float("value"))
                "bNodeSocketValueInt" -> return fconst(dv.int("value").toFloat())
                "bNodeSocketValueBoolean" -> return fconst(if (dv.int("value") != 0) 1f else 0f)
            }
        }
        return if (type == 2) In.Const(floatArrayOf(0f, 0f, 0f, 1f), true) else fconst(0f)
    }

    private fun fconst(f: Float) = In.Const(floatArrayOf(f, f, f, 1f), false)

    private fun sockets(node: SView, which: String) = bf.listWithAddresses(node.sub(which))

    private fun isColorSocket(s: SView?): Boolean {
        val t = s?.int("type") ?: 0
        return t == 1 || t == 2
    }

    private fun resolveOutput(ctx: Ctx, nodeAddr: Long, outSockAddr: Long): In {
        val node = ctx.nodeByAddr[nodeAddr] ?: return fconst(0f)
        val outs = sockets(node, "outputs")
        val outIdx = outs.indexOfFirst { it.first == outSockAddr }.coerceAtLeast(0)
        val outSock = outs.getOrNull(outIdx)?.second
        val outIsColor = isColorSocket(outSock)
        val id = idname(node)

        when (id) {
            "NodeReroute" -> {
                val inp = sockets(node, "inputs").firstOrNull() ?: return fconst(0f)
                return resolveInput(ctx, inp.first, inp.second)
            }
            "ShaderNodeRGB" -> {
                val c = outSock?.let { constOf(it) } ?: fconst(0f)
                return if (c is In.Const) In.Const(c.v, true) else c
            }
            "ShaderNodeValue" -> return outSock?.let { constOf(it) } ?: fconst(0f)
            "NodeGroupInput" -> return ctx.groupInputs.getOrElse(outIdx) { fconst(0f) }
            "ShaderNodeGroup", "ShaderNodeCustomGroup" -> {
                if (ctx.depth >= 6) return fconst(0f)
                val treeAddr = node.ptr("id")
                val ins = sockets(node, "inputs").map { resolveInput(ctx, it.first, it.second) }
                return bf.inOwnerOf(treeAddr) {
                    val tree = bf.viewAt(treeAddr) ?: return@inOwnerOf fconst(0f)
                    val inner = makeCtx(treeAddr, tree, ins, ctx.depth + 1)
                    val outNode = inner.nodeByAddr.values.firstOrNull { idname(it) == "NodeGroupOutput" && it.int("flag") and 2 != 0 }
                        ?: inner.nodeByAddr.values.firstOrNull { idname(it) == "NodeGroupOutput" }
                        ?: return@inOwnerOf fconst(0f)
                    val target = sockets(outNode, "inputs").getOrNull(outIdx) ?: return@inOwnerOf fconst(0f)
                    resolveInput(inner, target.first, target.second)
                }
            }
        }

        val existing = ctx.memo[nodeAddr]
        if (existing != null) return In.Link(existing, outIdx, outIsColor)
        if (nodes.size > 600) return fconst(0f)

        val ins = sockets(node, "inputs")
        fun input(i: Int): In = ins.getOrNull(i)?.let { resolveInput(ctx, it.first, it.second) } ?: fconst(0f)
        fun inputById(vararg ids: String): In {
            for (want in ids) {
                val s = ins.firstOrNull { it.second.str("identifier") == want } ?: continue
                return resolveInput(ctx, s.first, s.second)
            }
            return fconst(0f)
        }
        fun storage(): SView? = bf.viewAt(node.ptr("storage"))

        val p: PNode = when (id) {
            "ShaderNodeTexImage" -> {
                val img = node.ptr("id")
                val idx = imageIndex.getOrPut(img) {
                    val d = decodeImage(img)
                    if (d == null) -1 else { images.add(d); images.size - 1 }
                }
                if (idx < 0) return if (outIdx == 1) fconst(1f) else In.Const(floatArrayOf(0.8f, 0.8f, 0.8f, 1f), true)
                PNode(Kind.IMAGE, emptyList(), 2, intParam = idx)
            }
            "ShaderNodeSeparateColor", "ShaderNodeSeparateRGB", "ShaderNodeSeparateXYZ" ->
                PNode(Kind.SEPARATE, listOf(input(0)), 3)
            "ShaderNodeCombineColor", "ShaderNodeCombineRGB", "ShaderNodeCombineXYZ" ->
                PNode(Kind.COMBINE, listOf(input(0), input(1), input(2)), 1)
            "ShaderNodeMixRGB" ->
                PNode(Kind.MIX, listOf(input(0), input(1), input(2)), 1,
                    intParam = node.int("custom1"), intParam2 = 2, flag = node.int("custom2") and 2 != 0)
            "ShaderNodeMix" -> {
                val st = storage()
                val dataType = st?.int("data_type") ?: 2
                val blend = st?.int("blend_type") ?: 0
                val clamp = (st?.int("clamp_result") ?: 0) != 0
                val fac = if (dataType == 1 && (st?.int("factor_mode") ?: 0) != 0) inputById("Factor_Vector") else inputById("Factor_Float", "Factor")
                val (a, b) = when (dataType) {
                    0 -> inputById("A_Float") to inputById("B_Float")
                    1 -> inputById("A_Vector") to inputById("B_Vector")
                    else -> inputById("A_Color") to inputById("B_Color")
                }
                PNode(Kind.MIX, listOf(fac, a, b), 3, intParam = if (dataType == 2) blend else 0, intParam2 = dataType, flag = clamp)
            }
            "ShaderNodeMath" ->
                PNode(Kind.MATH, listOf(input(0), input(1), input(2)), 1,
                    intParam = node.int("custom1"), flag = node.int("custom2") and 1 != 0)
            "ShaderNodeInvert" -> PNode(Kind.INVERT, listOf(input(0), input(1)), 1)
            "ShaderNodeGamma" -> PNode(Kind.GAMMA, listOf(input(0), input(1)), 1)
            "ShaderNodeBrightContrast" -> PNode(Kind.BRIGHT_CONTRAST, listOf(input(0), input(1), input(2)), 1)
            "ShaderNodeValToRGB" -> {
                val st = storage()
                val stops = ArrayList<Float>()
                if (st != null) {
                    val tot = st.int("tot").coerceIn(0, 32)
                    val f = st.def.fields["data"]
                    val cb = f?.let { bf.sdna.byName[it.type] }
                    if (f != null && cb != null) {
                        for (k in 0 until tot) {
                            val e = SView(bf, cb, st.buf, st.base + f.offset + k * cb.size)
                            stops.add(e.float("pos")); stops.add(e.float("r")); stops.add(e.float("g"))
                            stops.add(e.float("b")); stops.add(e.float("a"))
                        }
                    }
                }
                PNode(Kind.RAMP, listOf(input(0)), 2, intParam = st?.int("ipotype") ?: 0, ramp = stops.toFloatArray())
            }
            else -> {
                // Unknown: pass the first linked (else first) input through.
                val linked = ins.firstOrNull { ctx.linkByToSock.containsKey(it.first) } ?: ins.firstOrNull()
                val v = linked?.let { resolveInput(ctx, it.first, it.second) } ?: fconst(0f)
                return v
            }
        }
        nodes.add(p)
        val index = nodes.size - 1
        ctx.memo[nodeAddr] = index
        return In.Link(index, outIdx, outIsColor)
    }

    // ------------------------------------------------------------------ evaluation

    private class Runner(val plan: List<PNode>, val images: List<DecodedImage>) {
        val outs = Array(plan.size) { i -> Array(max(1, plan[i].outCount)) { FloatArray(4) } }
        val stamp = IntArray(plan.size) { -1 }
        var cur = 0
        var u = 0f
        var v = 0f

        fun read(inp: In): FloatArray = when (inp) {
            is In.Const -> inp.v
            is In.Link -> {
                eval(inp.node)
                outs[inp.node][min(inp.out, outs[inp.node].size - 1)]
            }
        }

        fun readF(inp: In): Float {
            val a = read(inp)
            val isColor = when (inp) {
                is In.Const -> inp.isColor
                is In.Link -> inp.isColor
            }
            return if (isColor) 0.2126f * a[0] + 0.7152f * a[1] + 0.0722f * a[2] else a[0]
        }

        fun eval(i: Int) {
            if (stamp[i] == cur) return
            stamp[i] = cur
            val n = plan[i]
            val o = outs[i]
            when (n.kind) {
                Kind.IMAGE -> {
                    val img = images[n.intParam]
                    val x = min((u * img.w).toInt(), img.w - 1).coerceAtLeast(0)
                    val y = min((v * img.h).toInt(), img.h - 1).coerceAtLeast(0)
                    val p = img.px[y * img.w + x]
                    val r = (p shr 16) and 0xFF
                    val g = (p shr 8) and 0xFF
                    val b = p and 0xFF
                    val c = o[0]
                    if (img.linear) {
                        c[0] = r / 255f; c[1] = g / 255f; c[2] = b / 255f
                    } else {
                        c[0] = SRGB_TO_LINEAR[r]; c[1] = SRGB_TO_LINEAR[g]; c[2] = SRGB_TO_LINEAR[b]
                    }
                    c[3] = 1f
                    val a = (p ushr 24) / 255f
                    o[1][0] = a; o[1][1] = a; o[1][2] = a; o[1][3] = 1f
                }
                Kind.SEPARATE -> {
                    val c = read(n.inputs[0])
                    for (k in 0 until 3) { val f = c[k]; o[k][0] = f; o[k][1] = f; o[k][2] = f; o[k][3] = 1f }
                }
                Kind.COMBINE -> {
                    o[0][0] = readF(n.inputs[0]); o[0][1] = readF(n.inputs[1]); o[0][2] = readF(n.inputs[2]); o[0][3] = 1f
                }
                Kind.MIX -> {
                    val t = readF(n.inputs[0]).coerceIn(0f, 1f)
                    val a = read(n.inputs[1])
                    val b = read(n.inputs[2])
                    val r = o[0]
                    if (n.intParam2 == 0) {
                        val fa = readF(n.inputs[1]); val fb = readF(n.inputs[2])
                        val f = fa + t * (fb - fa)
                        r[0] = f; r[1] = f; r[2] = f; r[3] = 1f
                    } else {
                        for (k in 0 until 3) r[k] = blend(n.intParam, t, a[k], b[k])
                        r[3] = 1f
                        if (n.flag) for (k in 0 until 3) r[k] = r[k].coerceIn(0f, 1f)
                    }
                    // ShaderNodeMix has three result sockets (float, vector, color): fill all.
                    for (k in 1 until o.size) r.copyInto(o[k])
                }
                Kind.MATH -> {
                    val a = readF(n.inputs[0]); val b = readF(n.inputs[1]); val c = readF(n.inputs[2])
                    var f = when (n.intParam) {
                        0 -> a + b
                        1 -> a - b
                        2 -> a * b
                        3 -> if (b != 0f) a / b else 0f
                        10 -> if (a >= 0f) a.pow(b) else 0f
                        12 -> min(a, b)
                        13 -> max(a, b)
                        15 -> if (a < b) 1f else 0f
                        16 -> if (a > b) 1f else 0f
                        18 -> abs(a)
                        else -> if (n.intParam >= 19) a * b + c else a
                    }
                    if (n.flag) f = f.coerceIn(0f, 1f)
                    o[0][0] = f; o[0][1] = f; o[0][2] = f; o[0][3] = 1f
                }
                Kind.INVERT -> {
                    val t = readF(n.inputs[0]); val c = read(n.inputs[1])
                    for (k in 0 until 3) o[0][k] = c[k] + t * ((1f - c[k]) - c[k])
                    o[0][3] = 1f
                }
                Kind.GAMMA -> {
                    val c = read(n.inputs[0]); val g = readF(n.inputs[1])
                    for (k in 0 until 3) o[0][k] = if (c[k] > 0f) c[k].pow(g) else c[k]
                    o[0][3] = 1f
                }
                Kind.BRIGHT_CONTRAST -> {
                    val c = read(n.inputs[0]); val br = readF(n.inputs[1]); val ct = readF(n.inputs[2])
                    val a = 1f + ct
                    val b = br - ct * 0.5f
                    for (k in 0 until 3) o[0][k] = max(a * c[k] + b, 0f)
                    o[0][3] = 1f
                }
                Kind.RAMP -> {
                    val t = readF(n.inputs[0])
                    val s = n.ramp ?: FloatArray(0)
                    val count = s.size / 5
                    val res = o[0]
                    if (count == 0) {
                        res[0] = t; res[1] = t; res[2] = t; res[3] = 1f
                    } else {
                        // Stops may not be sorted.
                        var lo = -1; var hi = -1
                        for (k in 0 until count) {
                            val pos = s[k * 5]
                            if (pos <= t && (lo < 0 || pos > s[lo * 5])) lo = k
                            if (pos >= t && (hi < 0 || pos < s[hi * 5])) hi = k
                        }
                        if (lo < 0) lo = hi
                        if (hi < 0) hi = lo
                        val pl = s[lo * 5]; val ph = s[hi * 5]
                        val f = if (n.intParam == 1 || ph <= pl) 0f else (t - pl) / (ph - pl)
                        for (k in 0 until 4) res[k] = s[lo * 5 + 1 + k] + f * (s[hi * 5 + 1 + k] - s[lo * 5 + 1 + k])
                    }
                    val a = res[3]
                    o[1][0] = a; o[1][1] = a; o[1][2] = a; o[1][3] = 1f
                }
                Kind.PASS -> {
                    read(n.inputs[0]).copyInto(o[0])
                }
            }
        }

        private fun blend(mode: Int, t: Float, a: Float, b: Float): Float {
            val s = 1f - t
            return when (mode) {
                1 -> a + t * b
                2 -> a * (s + t * b)
                3 -> a - t * b
                4 -> 1f - (s + t * (1f - b)) * (1f - a)
                5 -> if (b != 0f) s * a + t * a / b else a
                6 -> s * a + t * abs(a - b)
                7 -> s * a + t * min(a, b)
                8 -> s * a + t * max(a, b)
                9 -> if (a < 0.5f) a * (s + 2f * t * b) else 1f - (s + 2f * t * (1f - b)) * (1f - a)
                16 -> s * a + t * ((1f - a) * b * a + a * (1f - (1f - b) * (1f - a)))
                17 -> a + t * (2f * b - 1f)
                else -> a + t * (b - a)
            }
        }
    }

    /**
     * Bakes the value reaching [rootSockAddr] (an input of the shader node) in [tree].
     * Returns null if no image is involved, so baking wouldn't add anything.
     */
    fun bake(
        treeAddr: Long,
        tree: SView,
        rootSockAddr: Long,
        rootSock: SView,
        alphaSockAddr: Long,
        alphaSock: SView?,
        maxSize: Int,
    ): Bitmap? {
        val ctx = makeCtx(treeAddr, tree, emptyList(), 0)
        val root = resolveInput(ctx, rootSockAddr, rootSock)
        val alphaRoot = alphaSock?.let { resolveInput(ctx, alphaSockAddr, it) }
        nodeCount = nodes.size
        if (images.isEmpty() || root !is In.Link) return null

        val w = min(images.maxOf { it.w }, maxSize)
        val h = min(images.maxOf { it.h }, maxSize)
        val out = IntArray(w * h)
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 8)
        val pool = Executors.newFixedThreadPool(threads)
        val plan = nodes.toList()
        val imgs = images.toList()
        val rowsPer = (h + threads - 1) / threads
        for (t in 0 until threads) {
            val y0 = t * rowsPer
            val y1 = min(h, y0 + rowsPer)
            if (y0 >= y1) continue
            pool.execute {
                val r = Runner(plan, imgs)
                var id = 0
                for (y in y0 until y1) {
                    r.v = (y + 0.5f) / h
                    for (x in 0 until w) {
                        r.u = (x + 0.5f) / w
                        r.cur = ++id
                        val c = r.read(root)
                        val cr = LINEAR_TO_SRGB[(c[0].coerceIn(0f, 1f) * 4095f).toInt()]
                        val cg = LINEAR_TO_SRGB[(c[1].coerceIn(0f, 1f) * 4095f).toInt()]
                        val cb = LINEAR_TO_SRGB[(c[2].coerceIn(0f, 1f) * 4095f).toInt()]
                        val ca = if (alphaRoot == null) 255 else (r.readF(alphaRoot).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                        out[y * w + x] = (ca shl 24) or (cr shl 16) or (cg shl 8) or cb
                    }
                }
            }
        }
        pool.shutdown()
        pool.awaitTermination(5, TimeUnit.MINUTES)
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPremultiplied(false)
            setPixels(out, 0, w, 0, 0, w, h)
        }
    }

    /** Average of the value reaching [sockAddr] over the texture, as a single number. */
    fun averageFloat(treeAddr: Long, tree: SView, sockAddr: Long, sock: SView, grid: Int = 48): Float? {
        val ctx = makeCtx(treeAddr, tree, emptyList(), 0)
        val root = resolveInput(ctx, sockAddr, sock)
        if (root is In.Const) return if (root.isColor) (root.v[0] + root.v[1] + root.v[2]) / 3f else root.v[0]
        val r = Runner(nodes.toList(), images.toList())
        var sum = 0.0
        var id = 0
        for (y in 0 until grid) for (x in 0 until grid) {
            r.u = (x + 0.5f) / grid
            r.v = (y + 0.5f) / grid
            r.cur = ++id
            sum += r.readF(root)
        }
        return (sum / (grid * grid)).toFloat()
    }

    companion object {
        private val SRGB_TO_LINEAR = FloatArray(256) { i ->
            val c = i / 255f
            if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)
        }
        private val LINEAR_TO_SRGB = IntArray(4096) { i ->
            val v = i / 4095f
            val s = if (v <= 0.0031308f) v * 12.92f else 1.055f * v.pow(1f / 2.4f) - 0.055f
            (s * 255f + 0.5f).toInt().coerceIn(0, 255)
        }
    }
}
