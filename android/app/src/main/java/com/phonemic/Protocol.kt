package com.phonemic

import java.net.InetAddress
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Wire format shared with the PC app (pc/phonemic/protocol.py). */
object Protocol {
    const val VERSION = 1
    const val AUDIO_PORT = 50005
    const val CONTROL_PORT = 50006
    const val SAMPLE_RATE = 48_000

    /** 10 ms. At 972 bytes a packet also fits in one Wi-Fi frame without being split. */
    const val FRAME_SAMPLES = 480
    const val HEADER_BYTES = 12

    const val USB_HOST = "127.0.0.1"

    /** Over `adb reverse` the PC appears as this phone's own loopback address. */
    fun isUsb(address: InetAddress): Boolean = address.isLoopbackAddress

    /** Header (big-endian), then 16-bit little-endian PCM. */
    fun writePacket(
        into: ByteBuffer,
        session: Int,
        sequence: Int,
        samples: ShortArray,
        count: Int,
        silent: Boolean,
    ) {
        into.order(ByteOrder.BIG_ENDIAN)
        into.put('P'.code.toByte()).put('M'.code.toByte())
        into.put(VERSION.toByte()).put(0)
        into.putInt(session).putInt(sequence)
        into.order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) into.putShort(if (silent) 0 else samples[i])
    }
}

enum class Switch(val key: String) {
    CLEAN("clean"),
    XBOX("xbox"),
    DEMON("demon"),
    LAG("lag"),
    RADIO("radio"),
    MUTE("mute"),
}

data class SoundSlot(val slot: Int, val name: String, val ready: Boolean)
