package com.phonemic

import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.NoiseSuppressor
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import java.net.InetAddress
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlinx.coroutines.flow.update

/**
 * Records the microphone and streams it to the PC. It is a foreground service
 * holding a wake lock, so it carries on with the screen locked.
 */
class MicStreamService : Service(), ControlClient.Listener {

    @Volatile
    private var recording = false

    @Volatile
    private var muted = false

    /** Clean mic also uses the phone's own noise reduction, the one for calls. */
    @Volatile
    private var clean = false

    @Volatile
    private var audioLink: AudioLink? = null

    private var recorderThread: Thread? = null
    private var client: ControlClient? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var lastNotice: String? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> begin(intent.getStringExtra(EXTRA_HOST).orEmpty())
            ACTION_MUTE -> if (client != null) command(Command.Set(Switch.MUTE, !muted))
            ACTION_STOP -> stopSelf()
        }
        if (client == null) stopSelf()
        return START_NOT_STICKY
    }

    private fun begin(host: String) {
        StreamHub.state.update { it.copy(host = host, link = Link.CONNECTING, problem = null) }
        createChannel()
        try {
            ServiceCompat.startForeground(
                this,
                NOTICE_ID,
                buildNotice(getString(R.string.notice_connecting, host)),
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                } else {
                    0
                },
            )
        } catch (failure: RuntimeException) {
            // The microphone permission was taken away, or Android blocked the start.
            Log.w(TAG, "Could not enter the foreground", failure)
            StreamHub.state.update { it.copy(link = Link.OFF, problem = Problem.MICROPHONE) }
            return
        }

        if (client != null) return // A double tap on Connect.
        holdLocks()
        recording = true
        recorderThread = thread(name = "microphone") { record() }
        StreamHub.receiver = ::command
        client = ControlClient(host, this).also { it.start() }
    }

    override fun onDestroy() {
        StreamHub.receiver = null
        recording = false
        client?.stop()
        client = null
        audioLink?.close()
        audioLink = null
        recorderThread?.join(500)
        recorderThread = null
        wakeLock?.let { if (it.isHeld) it.release() }
        wifiLock?.let { if (it.isHeld) it.release() }
        StreamHub.level.value = 0f
        StreamHub.state.update { StreamState(host = it.host, problem = it.problem) }
        super.onDestroy()
    }

    @SuppressLint("WakelockTimeout") // Held exactly as long as the user keeps streaming.
    private fun holdLocks() {
        if (wakeLock == null) {
            wakeLock = getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "PhoneMic:stream")
                .apply {
                    setReferenceCounted(false)
                    acquire()
                }
        }
        if (wifiLock == null) {
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                @Suppress("DEPRECATION")
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = (applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager)
                .createWifiLock(mode, "PhoneMic:stream")
                .apply {
                    setReferenceCounted(false)
                    acquire()
                }
        }
    }

    // -- Commands from the screen and the notification ---------------------------

    private fun command(command: Command) {
        when (command) {
            is Command.Set -> {
                // Mute takes effect here at once, even if the PC cannot be reached.
                if (command.switch == Switch.MUTE) muted = command.on
                if (command.switch == Switch.CLEAN) clean = command.on
                StreamHub.state.update {
                    it.copy(on = if (command.on) it.on + command.switch else it.on - command.switch)
                }
                client?.set(command.switch, command.on)
                refreshNotice()
            }

            is Command.Play -> client?.play(command.slot)
            Command.StopSounds -> client?.stopSounds()
        }
    }

    // -- Connection events -------------------------------------------------------

    override fun isMuted(): Boolean = muted

    override fun onConnecting(problem: Problem?) {
        StreamHub.state.update {
            it.copy(link = Link.CONNECTING, problem = problem ?: it.problem, pingMs = null)
        }
        refreshNotice()
    }

    override fun onConnected(address: InetAddress, session: Int, state: RemoteState) {
        audioLink = AudioLink.open(address, session)
        StreamHub.state.update {
            it.copy(link = Link.CONNECTED, usb = Protocol.isUsb(address), problem = null)
        }
        onState(state)
    }

    override fun onState(state: RemoteState) {
        if (state.current) {
            muted = Switch.MUTE in state.on
            clean = Switch.CLEAN in state.on
        }
        StreamHub.state.update {
            it.copy(on = if (state.current) state.on else it.on, sounds = state.sounds)
        }
        refreshNotice()
    }

    override fun onPing(milliseconds: Int) {
        StreamHub.state.update { it.copy(pingMs = milliseconds) }
    }

    override fun onDisconnected() {
        audioLink?.close()
        audioLink = null
        // Effects live on the PC. Only mute is kept while it is out of reach.
        StreamHub.state.update { it.copy(on = it.on.intersect(setOf(Switch.MUTE))) }
    }

    // -- Microphone --------------------------------------------------------------

    private fun record() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val frame = ShortArray(Protocol.FRAME_SAMPLES)
        while (recording) {
            val forCalls = clean
            val recorder = openRecorder(forCalls)
            if (recorder == null) {
                StreamHub.state.update { it.copy(problem = Problem.MICROPHONE) }
                pause()
                continue
            }
            val suppressor = if (forCalls) suppressNoise(recorder) else null
            try {
                recorder.startRecording()
                StreamHub.state.update {
                    if (it.problem == Problem.MICROPHONE) it.copy(problem = null) else it
                }
                pump(recorder, frame, forCalls)
            } catch (failure: IllegalStateException) {
                Log.w(TAG, "Recording stopped", failure)
            } finally {
                suppressor?.release()
                recorder.release()
            }
            // Clean mic was switched: open the other source without a pause.
            if (recording && clean == forCalls) pause()
        }
    }

    private fun suppressNoise(recorder: AudioRecord): NoiseSuppressor? {
        if (!NoiseSuppressor.isAvailable()) return null
        return NoiseSuppressor.create(recorder.audioSessionId)?.also { it.enabled = true }
    }

    /** Streams until the service stops, recording fails, or Clean mic is switched. */
    private fun pump(recorder: AudioRecord, frame: ShortArray, forCalls: Boolean) {
        var peak = 0
        var frames = 0
        while (recording && clean == forCalls) {
            val count = recorder.read(frame, 0, frame.size)
            if (count < 0) {
                Log.w(TAG, "AudioRecord error $count")
                return
            }
            if (count == 0) continue
            val silent = muted
            audioLink?.send(frame, count, silent)

            if (!silent) for (i in 0 until count) peak = max(peak, abs(frame[i].toInt()))
            if (++frames == LEVEL_EVERY) {
                StreamHub.level.value = meter(peak)
                peak = 0
                frames = 0
            }
        }
    }

    @SuppressLint("MissingPermission") // begin() fails first when it is missing.
    private fun openRecorder(forCalls: Boolean): AudioRecord? {
        val smallest = AudioRecord.getMinBufferSize(
            Protocol.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (smallest <= 0) return null
        val bytes = max(smallest, Protocol.FRAME_SAMPLES * 2 * 2)
        // VOICE_COMMUNICATION uses every microphone on the phone to pick out the
        // nearest voice. VOICE_RECOGNITION skips all that and has the least delay.
        val sources = intArrayOf(
            if (forCalls) MediaRecorder.AudioSource.VOICE_COMMUNICATION
            else MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC,
        )
        for (source in sources) {
            val recorder = try {
                AudioRecord(
                    source,
                    Protocol.SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bytes,
                )
            } catch (failure: IllegalArgumentException) {
                Log.w(TAG, "Audio source $source refused", failure)
                continue
            }
            if (recorder.state == AudioRecord.STATE_INITIALIZED) return recorder
            recorder.release()
        }
        return null
    }

    private fun pause() {
        try {
            Thread.sleep(500)
        } catch (_: InterruptedException) {
            // Stopping; the loop checks `recording`.
        }
    }

    /** Maps a 16-bit peak to 0..1 over the top 60 dB. */
    private fun meter(peak: Int): Float =
        if (peak == 0) 0f
        else (1f + 20f * log10(peak / 32768f) / 60f).coerceIn(0f, 1f)

    // -- Notification ------------------------------------------------------------

    private fun createChannel() {
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(
                CHANNEL,
                getString(R.string.notice_channel),
                NotificationManager.IMPORTANCE_LOW,
            )
        )
    }

    @Synchronized
    private fun refreshNotice() {
        val state = StreamHub.state.value
        val text = when {
            state.link != Link.CONNECTED -> getString(R.string.notice_connecting, state.host)
            muted -> getString(R.string.notice_muted)
            state.usb -> getString(R.string.notice_live_usb)
            else -> getString(R.string.notice_live, state.host)
        }
        // Mute changes the button too, so it is part of what counts as a change.
        val key = "$text|$muted"
        if (key == lastNotice || !recording) return
        lastNotice = key
        getSystemService(NotificationManager::class.java).notify(NOTICE_ID, buildNotice(text))
    }

    private fun buildNotice(text: String): Notification {
        val open = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_notice)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(text)
            .setContentIntent(open)
            .setOngoing(true)
            .setSilent(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .addAction(0, getString(if (muted) R.string.unmute else R.string.mute), act(ACTION_MUTE))
            .addAction(0, getString(R.string.disconnect), act(ACTION_STOP))
            .build()
    }

    private fun act(action: String): PendingIntent = PendingIntent.getService(
        this,
        0,
        Intent(this, MicStreamService::class.java).setAction(action),
        PendingIntent.FLAG_IMMUTABLE,
    )

    companion object {
        private const val TAG = "MicStreamService"
        private const val CHANNEL = "stream"
        private const val NOTICE_ID = 1
        private const val LEVEL_EVERY = 5
        private const val ACTION_START = "com.phonemic.START"
        private const val ACTION_STOP = "com.phonemic.STOP"
        private const val ACTION_MUTE = "com.phonemic.MUTE"
        private const val EXTRA_HOST = "host"

        fun start(context: Context, host: String) {
            ContextCompat.startForegroundService(
                context,
                Intent(context, MicStreamService::class.java)
                    .setAction(ACTION_START)
                    .putExtra(EXTRA_HOST, host),
            )
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, MicStreamService::class.java))
        }
    }
}
