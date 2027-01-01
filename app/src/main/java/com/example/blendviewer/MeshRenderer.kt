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
    private var uMaskSel = 0
    private var uOccSel = 0
    private var uUp = 0
    private var uA2C = 0
    private var uRough = 0
    private var uEye = 0
    private var uIris = 0
    private var uPupil = 0

    /** User's shine setting: multiplies highlight strength (0 = none, 1 = default, 2 = double). */
    @Volatile var shineScale = 1f
    private var uShine = 0

    @Volatile private var usePose = false
    @Volatile private var poseDirty = false

    /** Switches between the rest pose and the armature's saved pose. */
    fun setUsePose(on: Boolean) {
        usePose = on
        poseDirty = true
    }

    /** Set by the EGL config chooser: true if the surface has 4x multisampling. */
    @Volatile var multisampled = false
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
        uMaskSel = GLES30.glGetUniformLocation(program, "uMaskSel")
        uOccSel = GLES30.glGetUniformLocation(program, "uOccSel")
        uUp = GLES30.glGetUniformLocation(program, "uUp")
        uA2C = GLES30.glGetUniformLocation(program, "uA2C")
        uRough = GLES30.glGetUniformLocation(program, "uRough")
        uEye = GLES30.glGetUniformLocation(program, "uEye")
        uIris = GLES30.glGetUniformLocation(program, "uIris")
        uPupil = GLES30.glGetUniformLocation(program, "uPupil")
        uShine = GLES30.glGetUniformLocation(program, "uShine")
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
        if (poseDirty) {
            poseDirty = false
            drawScene?.let { sc ->
                val data = if (usePose) sc.posedVertices ?: sc.vertices else sc.vertices
                uploadVertices(sc, data)
            }
        }

        Matrix.setLookAtM(view, 0, eye[0], eye[1], eye[2], tgt[0], tgt[1], tgt[2], 0f, 0f, 1f)
        Matrix.perspectiveM(proj, 0, FOV, asp, near, far)
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        GLES30.glUniformMatrix4fv(uView, 1, false, view, 0)
        // World up (Blender +Z) in view space, for sky/ground ambient light.
        GLES30.glUniform3f(uUp, view[8], view[9], view[10])
        GLES30.glUniform1i(uTex, 0)
        GLES30.glUniform1f(uShine, shineScale)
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
            val mc = mat?.maskChannel ?: 0
            val oc = mat?.occlusionChannel ?: 2
            GLES30.glUniform4f(uMaskSel, if (mc == 0) 1f else 0f, if (mc == 1) 1f else 0f, if (mc == 2) 1f else 0f, if (mc == 3) 1f else 0f)
            GLES30.glUniform4f(uOccSel, if (oc == 0) 1f else 0f, if (oc == 1) 1f else 0f, if (oc == 2) 1f else 0f, if (oc == 3) 1f else 0f)
            // Soft strand edges: alpha-to-coverage for cut-out materials when multisampling is on.
            val soft = multisampled && (mode == 2f || (mode == 1f && mat?.alphaClip == true))
            GLES30.glUniform1f(uA2C, if (soft) 1f else 0f)
            GLES30.glUniform1f(uRough, mat?.roughness ?: 0.5f)
            GLES30.glUniform1f(uEye, if (mat?.eyeShader == true) 1f else 0f)
            val ic = mat?.irisColor ?: floatArrayOf(0.3f, 0.2f, 0.12f)
            GLES30.glUniform3f(uIris, ic[0], ic[1], ic[2])
            GLES30.glUniform1f(uPupil, mat?.pupilRatio ?: 0.42f)
            if (soft) GLES30.glEnable(GLES30.GL_SAMPLE_ALPHA_TO_COVERAGE) else GLES30.glDisable(GLES30.GL_SAMPLE_ALPHA_TO_COVERAGE)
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

        uploadVertices(s, if (usePose) s.posedVertices ?: s.vertices else s.vertices)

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

    private fun uploadVertices(s: SceneMesh, data: FloatArray) {
        val fpv = SceneMesh.FLOATS_PER_VERTEX
        val vBytes = s.vertexCount * fpv * 4
        val vb = ByteBuffer.allocateDirect(vBytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
        vb.put(data, 0, s.vertexCount * fpv).position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, vBytes, vb, GLES30.GL_STATIC_DRAW)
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
out vec3 vViewPos;
void main() {
    gl_Position = uMvp * vec4(aPos, 1.0);
    vNormal = mat3(uView) * aNormal;
    vViewPos = (uView * vec4(aPos, 1.0)).xyz;
    vUv = aUv;
}
"""

        // Lighting is done in linear space (like Blender) with a warm key light, a cool fill
        // light, sky/ground ambient, a soft highlight and a faint rim, all relative to the view.
        // Blender's UV origin is bottom-left; Android bitmaps start at the top row.
        private const val FRAGMENT_SHADER = """#version 300 es
precision mediump float;
uniform vec3 uColor;
uniform float uHasTex;
uniform float uAlphaClip;
uniform sampler2D uTex;
uniform vec4 uMaskSel;
uniform vec4 uOccSel;
uniform vec3 uUp;
uniform float uA2C;
uniform float uRough;
uniform float uEye;
uniform vec3 uIris;
uniform float uPupil;
uniform float uShine;
in vec3 vNormal;
in vec2 vUv;
in vec3 vViewPos;
out vec4 fragColor;

void main() {
    vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
    vec3 base = uColor;
    float alpha = 1.0;
    float occ = 1.0;
    if (uHasTex > 1.5) {
        vec4 m = texture(uTex, uv);
        alpha = dot(m, uMaskSel);
        occ = 0.55 + 0.45 * dot(m, uOccSel);
    } else if (uHasTex > 0.5) {
        vec4 t = texture(uTex, uv);
        base = t.rgb;
        if (uAlphaClip > 0.5) alpha = t.a;
    }
    if (uEye > 0.5) {
        // Round iris and pupil from eye-plane coordinates (1.0 = iris edge), anti-aliased.
        float r = length(vUv);
        float w = max(fwidth(r) * 1.2, 0.01);
        float iris = 1.0 - smoothstep(1.0 - w, 1.0 + w, r);
        float pupil = 1.0 - smoothstep(uPupil - w, uPupil + w, r);
        vec3 ic = uIris * mix(0.6, 1.35, smoothstep(uPupil, 0.9, r));
        ic *= 1.0 - 0.55 * smoothstep(0.78, 1.0, r); // darker limbal ring
        base = mix(base, ic, iris);
        base = mix(base, vec3(0.015), pupil);
    }
    if (uA2C > 0.5) {
        if (alpha < 0.04) discard;
        alpha = clamp((alpha - 0.2) / 0.5, 0.0, 1.0);
    } else {
        if (alpha < 0.35) discard;
        alpha = 1.0;
    }

    vec3 albedo = pow(base, vec3(2.2)) * occ;
    vec3 V = normalize(-vViewPos);
    vec3 n = normalize(vNormal);
    if (dot(n, V) < 0.0) n = -n; // light back faces as if they faced us

    vec3 key = normalize(vec3(0.45, 0.6, 0.75));
    vec3 fill = normalize(vec3(-0.65, -0.15, 0.55));
    float dk = max(dot(n, key), 0.0);
    float df = max(dot(n, fill), 0.0);
    float hemi = dot(n, normalize(uUp)) * 0.5 + 0.5;
    vec3 ambient = mix(vec3(0.07, 0.065, 0.065), vec3(0.20, 0.21, 0.24), hemi);
    vec3 light = ambient + vec3(1.0, 0.96, 0.90) * dk * 0.95 + vec3(0.50, 0.56, 0.68) * df * 0.35;

    vec3 h = normalize(key + V);
    // Softer response than before: game roughness maps often read glossier than they look.
    float rough = clamp(uRough * 0.6 + 0.35, 0.0, 1.0);
    float shininess = mix(90.0, 6.0, rough);
    float strength = (0.02 + 0.22 * (1.0 - rough) * (1.0 - rough)) * uShine;
    float spec = pow(max(dot(n, h), 0.0), shininess) * strength * occ;
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.12;

    vec3 col = albedo * light + vec3(spec) + vec3(0.55, 0.6, 0.7) * rim;
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), alpha);
}
"""
    }
}
