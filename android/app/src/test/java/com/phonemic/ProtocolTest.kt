package com.phonemic

import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Test

/** The expected bytes are also checked by pc/tests/test_audio.py, so both sides agree. */
class ProtocolTest {

    private val samples = shortArrayOf(0, 1, -1, 256, 32767, -32768)

    private fun packet(silent: Boolean): String {
        val buffer = ByteBuffer.allocate(64)
        Protocol.writePacket(
            buffer, 0x89ABCDEF.toInt(), 0x01020304, samples, samples.size, silent,
        )
        return buffer.array().take(buffer.position()).joinToString("") { "%02x".format(it) }
    }

    @Test
    fun packetMatchesThePcApp() {
        assertEquals("504d010089abcdef0102030400000100ffff0001ff7f0080", packet(silent = false))
    }

    @Test
    fun mutedPacketHoldsOnlyZeros() {
        assertEquals("504d010089abcdef01020304000000000000000000000000", packet(silent = true))
    }
}
