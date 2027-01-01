package com.example.blendviewer

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/** Draws a [SceneMesh] with a simple orbit camera. Blender's Z axis points up. */
class MeshRenderer : GLSurfaceView.Renderer {

    private val lock = Any()

    // Camera state (guarded by lock).
    private var yaw = DEFAULT_YAW
    private var pitch = DEFAULT_PITCH
    private var distance = 5f
    private var radius = 1f
    private val target = FloatArray(3)
    private var viewHeight = 1
    private var aspect = 1f

    private var scene: SceneMesh? = null
    private var uploaded = false

    // GL state (GL thread only).
    private var program = 0
    private var uMvp = 0
    private var uView = 0
    private var uColor = 0
    private var uHasTex = 0
    private var uAlphaClip = 0
    private var uTex = 0
    private var textures = IntArray(0)
    private var drawScene: SceneMesh? = null
    @Volatile private var visibility: BooleanArray? = null

    /** Which materials to draw (index = material). Null draws all that aren't hidden. */
    fun setVisibility(v: BooleanArray) {
        visibility = v
    }
    private var vbo = 0
    private var ibo = 0
    private var indexCount = 0
    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)

    fun setScene(s: SceneMesh) = synchronized(lock) {
        scene = s
        uploaded = false
        fit(s)
    }

    fun resetCamera() = synchronized(lock) { scene?.let { fit(it) } }

    private fun fit(s: SceneMesh) {
        if (s.vertexCount == 0) return
        for (k in 0 until 3) target[k] = (s.min[k] + s.max[k]) / 2
        val dx = s.max[0] - s.min[0]
        val dy = s.max[1] - s.min[1]
        val dz = s.max[2] - s.min[2]
        radius = maxOf(sqrt(dx * dx + dy * dy + dz * dz) / 2, 1e-4f)
        distance = radius / sin(Math.toRadians(FOV / 2.0).toFloat()) * 1.05f
        yaw = DEFAULT_YAW
        pitch = DEFAULT_PITCH
    }

    fun orbit(dxPx: Float, dyPx: Float) = synchronized(lock) {
        yaw -= dxPx * 0.3f
        pitch = (pitch + dyPx * 0.3f).coerceIn(-89f, 89f)
    }

    fun zoom(factor: Float) = synchronized(lock) {
        distance = (distance * factor).coerceIn(radius * 0.02f, radius * 50f)
    }

    fun pan(dxPx: Float, dyPx: Float) = synchronized(lock) {
        val scale = 2f * distance * tan(Math.toRadians(FOV / 2.0).toFloat()) / maxOf(1, viewHeight)
        val y = Math.toRadians(yaw.toDouble()).toFloat()
        val p = Math.toRadians(pitch.toDouble()).toFloat()
        // Right vector is horizontal; up vector is perpendicular to view and right.
        val rx = -sin(y); val ry = cos(y)
        val fx = -cos(p) * cos(y); val fy = -cos(p) * sin(y); val fz = -sin(p)
        val ux = ry * fz; val uy = -rx * fz; val uz = rx * fy - ry * fx
        target[0] += -rx * dxPx * scale + ux * dyPx * scale
        target[1] += -ry * dxPx * scale + uy * dyPx * scale
        target[2] += uz * dyPx * scale
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.24f, 0.24f, 0.26f, 1f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        program = buildProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        uMvp = GLES30.glGetUniformLocation(program, "uMvp")
        uView = GLES30.glGetUniformLocation(program, "uView")
        uColor = GLES30.glGetUniformLocation(program, "uColor")
        uHasTex = GLES30.glGetUniformLocation(program, "uHasTex")
        uAlphaClip = GLES30.glGetUniformLocation(program, "uAlphaClip")
        uTex = GLES30.glGetUniformLocation(program, "uTex")
        textures = IntArray(0)
        vbo = 0
        ibo = 0
        indexCount = 0
        synchronized(lock) { uploaded = false }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, width, height)
        synchronized(lock) {
            viewHeight = height
            aspect = width.toFloat() / maxOf(1, height)
        }
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        var toUpload: SceneMesh? = null
        val eye = FloatArray(3)
        val tgt = FloatArray(3)
        var near = 0.01f
        var far = 100f
        var asp = 1f
        synchronized(lock) {
            if (!uploaded && scene != null) {
                toUpload = scene
                uploaded = true
            }
            val y = Math.toRadians(yaw.toDouble())
            val p = Math.toRadians(pitch.toDouble())
            eye[0] = target[0] + distance * (cos(p) * cos(y)).toFloat()
            eye[1] = target[1] + distance * (cos(p) * sin(y)).toFloat()
            eye[2] = target[2] + distance * sin(p).toFloat()
            target.copyInto(tgt)
            near = maxOf(distance - radius * 2f, distance * 0.01f, radius * 0.001f)
            far = distance + radius * 4f
            asp = aspect
        }
        toUpload?.let { upload(it) }
        if (indexCount == 0) return

        Matrix.setLookAtM(view, 0, eye[0], eye[1], eye[2], tgt[0], tgt[1], tgt[2], 0f, 0f, 1f)
        Matrix.perspectiveM(proj, 0, FOV, asp, near, far)
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        GLES30.glUniformMatrix4fv(uView, 1, false, view, 0)
        GLES30.glUniform1i(uTex, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        val stride = SceneMesh.FLOATS_PER_VERTEX * 4
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, stride, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, stride, 12)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, stride, 24)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo)

        val s = drawScene ?: return
        for (b in s.batches) {
            val mat = s.materials.getOrNull(b.material)
            val vis = visibility
            if (vis != null && b.material in vis.indices) {
                if (!vis[b.material]) continue
            } else if (mat?.hidden == true) continue
            val c = mat?.color ?: floatArrayOf(0.75f, 0.75f, 0.75f)
            GLES30.glUniform3f(uColor, c[0], c[1], c[2])
            val tex = textures.getOrElse(b.material) { 0 }
            val mode = when {
                tex == 0 -> 0f
                mat?.maskMode == true -> 2f
                else -> 1f
            }
            GLES30.glUniform1f(uHasTex, mode)
            GLES30.glUniform1f(uAlphaClip, if (tex != 0 && mat?.alphaClip == true) 1f else 0f)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex)
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, b.count, GLES30.GL_UNSIGNED_INT, b.first * 4)
        }
    }

    private fun upload(s: SceneMesh) {
        if (vbo != 0) GLES30.glDeleteBuffers(2, intArrayOf(vbo, ibo), 0)
        if (textures.isNotEmpty()) GLES30.glDeleteTextures(textures.size, textures, 0)
        textures = IntArray(0)
        indexCount = 0
        drawScene = s
        if (s.vertexCount == 0 || s.indexCount == 0) return
        val ids = IntArray(2)
        GLES30.glGenBuffers(2, ids, 0)
        vbo = ids[0]
        ibo = ids[1]

        val fpv = SceneMesh.FLOATS_PER_VERTEX
        val vBytes = s.vertexCount * fpv * 4
        val vb = ByteBuffer.allocateDirect(vBytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
        vb.put(s.vertices, 0, s.vertexCount * fpv).position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, vBytes, vb, GLES30.GL_STATIC_DRAW)

        val iBytes = s.indexCount * 4
        val ib = ByteBuffer.allocateDirect(iBytes).order(ByteOrder.nativeOrder()).asIntBuffer()
        ib.put(s.indices, 0, s.indexCount).position(0)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo)
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, iBytes, ib, GLES30.GL_STATIC_DRAW)

        indexCount = s.indexCount

        // Textures: upload once, then free the decoded bitmaps.
        textures = IntArray(s.materials.size)
        for ((i, mat) in s.materials.withIndex()) {
            val bmp = mat.texture ?: continue
            if (bmp.isRecycled) continue
            val id = IntArray(1)
            GLES30.glGenTextures(1, id, 0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, id[0])
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_REPEAT)
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_REPEAT)
            try {
                // Upload the raw (not premultiplied) RGBA bytes.
                val px = ByteBuffer.allocateDirect(bmp.byteCount).order(ByteOrder.nativeOrder())
                bmp.copyPixelsToBuffer(px)
                px.position(0)
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
                GLES30.glTexImage2D(
                    GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA, bmp.width, bmp.height, 0,
                    GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, px,
                )
                GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
                textures[i] = id[0]
            } catch (e: Exception) {
                GLES30.glDeleteTextures(1, id, 0)
            }
            mat.texture = null
            bmp.recycle()
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
    }

    private fun buildProgram(vs: String, fs: String): Int {
        fun compile(type: Int, src: String): Int {
            val sh = GLES30.glCreateShader(type)
            GLES30.glShaderSource(sh, src)
            GLES30.glCompileShader(sh)
            val ok = IntArray(1)
            GLES30.glGetShaderiv(sh, GLES30.GL_COMPILE_STATUS, ok, 0)
            if (ok[0] == 0) throw RuntimeException("Shader error: " + GLES30.glGetShaderInfoLog(sh))
            return sh
        }
        val p = GLES30.glCreateProgram()
        GLES30.glAttachShader(p, compile(GLES30.GL_VERTEX_SHADER, vs))
        GLES30.glAttachShader(p, compile(GLES30.GL_FRAGMENT_SHADER, fs))
        GLES30.glBindAttribLocation(p, 0, "aPos")
        GLES30.glBindAttribLocation(p, 1, "aNormal")
        GLES30.glBindAttribLocation(p, 2, "aUv")
        GLES30.glLinkProgram(p)
        val ok = IntArray(1)
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) throw RuntimeException("Program error: " + GLES30.glGetProgramInfoLog(p))
        return p
    }

    companion object {
        private const val FOV = 40f
        private const val DEFAULT_YAW = -70f // looking from the front (-Y), slightly to the side
        private const val DEFAULT_PITCH = 12f

        private const val VERTEX_SHADER = """#version 300 es
uniform mat4 uMvp;
uniform mat4 uView;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
out vec3 vNormal;
out vec2 vUv;
void main() {
    gl_Position = uMvp * vec4(aPos, 1.0);
    vNormal = mat3(uView) * aNormal;
    vUv = aUv;
}
"""

        // Blender's UV origin is bottom-left; Android bitmaps start at the top row.
        private const val FRAGMENT_SHADER = """#version 300 es
precision mediump float;
uniform vec3 uColor;
uniform float uHasTex;
uniform float uAlphaClip;
uniform sampler2D uTex;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;
void main() {
    vec4 base = vec4(uColor, 1.0);
    if (uHasTex > 1.5) {
        // Mask texture (e.g. ATOS): red = coverage, blue = occlusion; color from the tint.
        vec4 m = texture(uTex, vec2(vUv.x, 1.0 - vUv.y));
        if (m.r < 0.4) discard;
        base = vec4(uColor * (0.45 + 0.55 * m.b), 1.0);
    } else if (uHasTex > 0.5) {
        base = texture(uTex, vec2(vUv.x, 1.0 - vUv.y));
        if (uAlphaClip > 0.5 && base.a < 0.4) discard;
    }
    vec3 n = normalize(vNormal);
    vec3 key = normalize(vec3(0.35, 0.55, 1.0));
    float diffuse = abs(dot(n, key));
    float rim = abs(n.z);
    float light = 0.32 + 0.58 * diffuse + 0.12 * rim;
    fragColor = vec4(base.rgb * light, 1.0);
}
"""
    }
}
