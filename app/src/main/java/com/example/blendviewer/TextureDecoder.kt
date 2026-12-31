package com.example.blendviewer

import android.graphics.Bitmap
import android.graphics.BitmapFactory

/** Decodes texture files packed inside a .blend file into Bitmaps no larger than [maxSize]. */
object TextureDecoder {

    /** Returns null if the format isn't supported. */
    fun decode(bytes: ByteArray, maxSize: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth > 0 && bounds.outHeight > 0) {
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxSize) sample *= 2
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inPremultiplied = false // keep color where alpha is 0
            }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)?.let { bmp ->
                if (bmp.config == Bitmap.Config.ARGB_8888) return bmp
                val copy = bmp.copy(Bitmap.Config.ARGB_8888, false)
                bmp.recycle()
                if (copy != null) return copy
            }
        }
        return try {
            decodeTga(bytes, maxSize)
        } catch (e: Exception) {
            null
        }
    }

    fun isDds(bytes: ByteArray) = bytes.size >= 4 &&
        bytes[0] == 'D'.code.toByte() && bytes[1] == 'D'.code.toByte() &&
        bytes[2] == 'S'.code.toByte() && bytes[3] == ' '.code.toByte()

    /** Truevision TGA: uncompressed or RLE, 8-bit grey, 24-bit or 32-bit color. */
    private fun decodeTga(b: ByteArray, maxSize: Int): Bitmap? {
        if (b.size < 18) return null
        fun u8(i: Int) = b[i].toInt() and 0xFF
        fun u16(i: Int) = u8(i) or (u8(i + 1) shl 8)

        val idLen = u8(0)
        val colorMapType = u8(1)
        val type = u8(2)
        if (colorMapType != 0 || type !in intArrayOf(2, 3, 10, 11)) return null
        val w = u16(12)
        val h = u16(14)
        val bpp = u8(16)
        val desc = u8(17)
        if (w <= 0 || h <= 0) return null
        val grey = type == 3 || type == 11
        if (grey && bpp != 8) return null
        if (!grey && bpp != 24 && bpp != 32) return null
        val bytesPP = bpp / 8
        val topDown = desc and 0x20 != 0
        val rle = type >= 9

        var step = 1
        while (maxOf(w, h) / step > maxSize) step *= 2
        val ow = (w + step - 1) / step
        val oh = (h + step - 1) / step
        val out = IntArray(ow * oh)
        var maxAlpha = 0

        var p = 18 + idLen
        val total = w * h

        fun readPixel(): Int {
            if (p + bytesPP > b.size) throw IndexOutOfBoundsException()
            val argb = when (bytesPP) {
                1 -> { val g = u8(p); (0xFF shl 24) or (g shl 16) or (g shl 8) or g }
                3 -> (0xFF shl 24) or (u8(p + 2) shl 16) or (u8(p + 1) shl 8) or u8(p)
                else -> (u8(p + 3) shl 24) or (u8(p + 2) shl 16) or (u8(p + 1) shl 8) or u8(p)
            }
            p += bytesPP
            return argb
        }

        fun put(i: Int, argb: Int) {
            val x = i % w
            val row = i / w
            val y = if (topDown) row else h - 1 - row
            if (x % step == 0 && y % step == 0) {
                out[(y / step) * ow + x / step] = argb
                val a = argb ushr 24
                if (a > maxAlpha) maxAlpha = a
            }
        }

        var i = 0
        while (i < total && p < b.size) {
            if (rle) {
                val hdr = u8(p++)
                val count = (hdr and 0x7F) + 1
                if (hdr and 0x80 != 0) {
                    val px = readPixel()
                    repeat(count) { if (i < total) put(i++, px) }
                } else {
                    repeat(count) { if (i < total) put(i++, readPixel()) }
                }
            } else {
                put(i++, readPixel())
            }
        }

        // Some 32-bit TGAs leave the alpha channel empty: treat them as opaque.
        if (maxAlpha == 0) for (k in out.indices) out[k] = out[k] or (0xFF shl 24)
        return Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888).apply {
            setPremultiplied(false)
            setPixels(out, 0, ow, 0, 0, ow, oh)
        }
    }
}
