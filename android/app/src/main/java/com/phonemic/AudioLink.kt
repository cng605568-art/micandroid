package com.phonemic

import java.io.Closeable
import java.io.IOException
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.ByteBuffer

/** Carries microphone packets to the PC. [send] is only called by the audio thread. */
abstract class AudioLink(private val session: Int) : Closeable {
    private var sequence = 0
    protected val buffer: ByteBuffer =
        ByteBuffer.allocate(2 + Protocol.HEADER_BYTES + Protocol.FRAME_SAMPLES * 2)

    fun send(samples: ShortArray, count: Int, silent: Boolean) {
        buffer.clear()
        buffer.position(2)
        Protocol.writePacket(buffer, session, sequence++, samples, count, silent)
        transmit(buffer.array(), 2, buffer.position() - 2)
    }

    protected abstract fun transmit(bytes: ByteArray, offset: Int, length: Int)

    companion object {
        /** Wi-Fi uses UDP. `adb reverse` can only carry TCP, so USB uses that. */
        @Throws(IOException::class)
        fun open(address: InetAddress, session: Int): AudioLink =
            if (Protocol.isUsb(address)) TcpAudioLink(address, session)
            else UdpAudioLink(address, session)
    }
}

private class UdpAudioLink(private val address: InetAddress, session: Int) : AudioLink(session) {
    private val socket = DatagramSocket().apply {
        trafficClass = VOICE_PRIORITY
    }

    override fun transmit(bytes: ByteArray, offset: Int, length: Int) {
        try {
            socket.send(DatagramPacket(bytes, offset, length, address, Protocol.AUDIO_PORT))
        } catch (_: IOException) {
            // Wi-Fi is briefly gone. The PC hides the gap, or the control channel reconnects.
        }
    }

    override fun close() = socket.close()

    private companion object {
        /** "Expedited forwarding": routers and Wi-Fi radios send it ahead of downloads. */
        const val VOICE_PRIORITY = 0xB8
    }
}

private class TcpAudioLink(address: InetAddress, session: Int) : AudioLink(session) {
    private val socket = Socket().apply {
        tcpNoDelay = true
        sendBufferSize = 8 * 1024
        connect(InetSocketAddress(address, Protocol.AUDIO_PORT), 2_000)
    }
    private val output: OutputStream = socket.getOutputStream()

    @Volatile
    private var broken = false

    override fun transmit(bytes: ByteArray, offset: Int, length: Int) {
        if (broken) return
        // The two bytes left free in front of the packet hold its length.
        bytes[offset - 2] = (length shr 8).toByte()
        bytes[offset - 1] = length.toByte()
        try {
            output.write(bytes, offset - 2, length + 2)
        } catch (_: IOException) {
            broken = true
        }
    }

    override fun close() = socket.close()
}
