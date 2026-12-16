package com.phonemic

import kotlinx.coroutines.flow.MutableStateFlow

enum class Link { OFF, CONNECTING, CONNECTED }

enum class Problem { BAD_ADDRESS, UNREACHABLE, BUSY, VERSION, MICROPHONE }

data class StreamState(
    val link: Link = Link.OFF,
    val host: String = "",
    val usb: Boolean = false,
    val pingMs: Int? = null,
    val problem: Problem? = null,
    val on: Set<Switch> = emptySet(),
    val sounds: List<SoundSlot> = emptyList(),
)

sealed interface Command {
    data class Set(val switch: Switch, val on: Boolean) : Command
    data class Play(val slot: Int) : Command
    data object StopSounds : Command
}

/**
 * Connects the screen and the service, which live in the same process but come
 * and go independently. The service writes the flows; the screen sends commands.
 */
object StreamHub {
    val state = MutableStateFlow(StreamState())

    /** Microphone level from 0 to 1, about 20 times a second. */
    val level = MutableStateFlow(0f)

    @Volatile
    var receiver: ((Command) -> Unit)? = null

    fun send(command: Command) {
        receiver?.invoke(command)
    }
}
