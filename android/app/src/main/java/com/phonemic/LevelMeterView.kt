package com.phonemic

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.max

/** A row of lamps like the signal meter on a radio. */
class LevelMeterView @JvmOverloads constructor(
    context: Context,
    attributes: AttributeSet? = null,
) : View(context, attributes) {

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val off = ContextCompat.getColor(context, R.color.pad)
    private val green = ContextCompat.getColor(context, R.color.green)
    private val yellow = ContextCompat.getColor(context, R.color.yellow)
    private val red = ContextCompat.getColor(context, R.color.red)
    private var shown = 0f

    fun show(level: Float) {
        // Jumps up at once and falls back gently, so short peaks can be seen.
        val next = max(level, shown - FALL)
        if (next == shown) return
        shown = next
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val step = width.toFloat() / LAMPS
        val gap = step * 0.22f
        val radius = height * 0.2f
        val lit = (shown * LAMPS + 0.5f).toInt()
        for (lamp in 0 until LAMPS) {
            paint.color = when {
                lamp >= lit -> off
                lamp >= LAMPS * 0.92f -> red
                lamp >= LAMPS * 0.78f -> yellow
                else -> green
            }
            val left = lamp * step + gap / 2
            canvas.drawRoundRect(
                left, 0f, left + step - gap, height.toFloat(), radius, radius, paint,
            )
        }
    }

    private companion object {
        const val LAMPS = 28
        const val FALL = 0.07f
    }
}
