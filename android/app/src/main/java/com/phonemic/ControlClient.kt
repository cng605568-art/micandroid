package com.phonemic

import android.os.Build
import android.os.SystemClock
import java.io.BufferedReader
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.UnknownHostException
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import org.json.JSONException
import org.json.JSONObject

/** What the PC reports. [current] is false while a switch we sent is still on its way. */
class RemoteState(val on: Set<Switch>, val sounds: List<SoundSlot>, val current: Boolean)

/**
 * Keeps one JSON-lines TCP connection to the PC and reconnects until [stop].
 * All callbacks arrive on this client's own threads.
 */
class ControlClient(private val host: String, private val listener: Listener) {

    interface Listener {
        fun isMuted(): Boolean
        fun onConnecting(problem: Problem?)

        @Throws(IOException::class)
        fun onConnected(address: InetAddress, session: Int, state: RemoteState)
        fun onState(state: RemoteState)
        fun onPing(milliseconds: Int)
        fun onDisconnected()
    }

    private class Refused(val problem: Problem) : IOException()

    private class Connection(val socket: Socket) {
        val outbox = LinkedBlockingQueue<JSONObject>()
        val lastId = AtomicInteger()
    }

    @Volatile
    private var running = true

    @Volatile
    private var connection: Connection? = null

    private val worker = thread(name = "control", start = false) { keepConnected() }

    fun start() = worker.start()

    fun stop() {
        running = false
        connection?.socket?.closeQuietly()
        worker.interrupt()
    }

    fun set(switch: Switch, on: Boolean) {
        val target = connection ?: return
        target.outbox.put(
            JSONObject()
                .put("type", "set")
                .put("id", target.lastId.incrementAndGet())
                .put("name", switch.key)
                .put("on", on)
        )
    }

    fun play(slot: Int) {
        connection?.outbox?.put(JSONObject().put("type", "play").put("slot", slot))
    }

    fun stopSounds() {
        connection?.outbox?.put(JSONObject().put("type", "stop"))
    }

    private fun keepConnected() {
        var problem: Problem? = null
        while (running) {
            listener.onConnecting(problem)
            problem = try {
                converse()
                null
            } catch (refused: Refused) {
                refused.problem
            } catch (_: UnknownHostException) {
                Problem.BAD_ADDRESS
            } catch (_: IOException) {
                Problem.UNREACHABLE
            } catch (_: JSONException) {
                Problem.VERSION
            }
            if (!running) return
            listener.onConnecting(problem)
            try {
                Thread.sleep(RETRY_MS)
            } catch (_: InterruptedException) {
                return
            }
        }
    }

    /** Runs one connection from hello to hang-up. */
    private fun converse() {
        val address = InetAddress.getByName(host)
        val socket = Socket()
        val link = Connection(socket)
        connection = link
        var welcomed = false
        var writer: Thread? = null
        try {
            if (!running) return
            socket.tcpNoDelay = true
            socket.connect(InetSocketAddress(address, Protocol.CONTROL_PORT), CONNECT_TIMEOUT_MS)
            socket.soTimeout = READ_TIMEOUT_MS
            link.write(
                JSONObject()
                    .put("type", "hello")
                    .put("version", Protocol.VERSION)
                    .put("device", Build.MODEL)
                    .put("mute", listener.isMuted())
            )
            val reader: BufferedReader = socket.getInputStream().bufferedReader()
            while (true) {
                val line = reader.readLine() ?: break
                val message = JSONObject(line)
                when (message.optString("type")) {
                    "welcome" -> {
                        listener.onConnected(
                            address,
                            message.getLong("session").toInt(),
                            parseState(message, link),
                        )
                        welcomed = true
                        writer = thread(name = "control-writer") { link.writeLoop() }
                    }

                    "state" -> listener.onState(parseState(message, link))
                    "pong" -> listener.onPing(
                        (SystemClock.elapsedRealtime() - message.getLong("t")).toInt()
                    )

                    "error" -> throw Refused(
                        if (message.optString("reason") == "busy") Problem.BUSY
                        else Problem.VERSION
                    )
                }
            }
            // Over USB, adb accepts the connection even when no PC app is behind it.
            if (!welcomed) throw IOException("closed before welcome")
        } catch (failure: IOException) {
            if (!welcomed) throw failure
            // An established connection dropped: just reconnect, no error to show yet.
        } finally {
            connection = null
            socket.closeQuietly()
            writer?.interrupt()
            listener.onDisconnected()
        }
    }

    private fun Connection.write(message: JSONObject) {
        val output = socket.getOutputStream()
        output.write((message.toString() + "\n").toByteArray())
        output.flush()
    }

    private fun Connection.writeLoop() {
        try {
            var nextPing = 0L
            while (!socket.isClosed) {
                val now = SystemClock.elapsedRealtime()
                if (now >= nextPing) {
                    write(JSONObject().put("type", "ping").put("t", now))
                    nextPing = now + PING_MS
                }
                val wait = nextPing - SystemClock.elapsedRealtime()
                outbox.poll(maxOf(1L, wait), TimeUnit.MILLISECONDS)?.let { write(it) }
            }
        } catch (_: IOException) {
            socket.closeQuietly()
        } catch (_: InterruptedException) {
            // The connection ended.
        }
    }

    private fun parseState(message: JSONObject, link: Connection): RemoteState {
        val switches = message.getJSONObject("switches")
        val sounds = message.getJSONArray("sounds")
        return RemoteState(
            on = Switch.entries.filterTo(mutableSetOf()) { switches.optBoolean(it.key) },
            sounds = List(sounds.length()) { index ->
                val sound = sounds.getJSONObject(index)
                SoundSlot(
                    sound.getInt("slot"),
                    sound.optString("name"),
                    sound.optBoolean("ready"),
                )
            },
            current = message.optInt("ack") >= link.lastId.get(),
        )
    }

    private fun Socket.closeQuietly() {
        try {
            close()
        } catch (_: IOException) {
            // Already gone.
        }
    }

    private companion object {
        const val CONNECT_TIMEOUT_MS = 2_500
        const val READ_TIMEOUT_MS = 4_000
        const val PING_MS = 1_000L
        const val RETRY_MS = 1_000L
    }
}
