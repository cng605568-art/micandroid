package com.phonemic

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.inputmethod.EditorInfo
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.ColorRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import com.phonemic.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var screen: ActivityMainBinding
    private lateinit var settings: SharedPreferences
    private lateinit var soundPads: List<MaterialButton>

    /** Set when the microphone permission was refused, until the next try. */
    private var microphoneRefused = false

    private val askPermissions =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            microphoneRefused = !hasMicrophone()
            if (microphoneRefused) render(StreamHub.state.value) else startStreaming()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            SystemBarStyle.dark(Color.TRANSPARENT),
            SystemBarStyle.dark(Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        screen = ActivityMainBinding.inflate(layoutInflater)
        setContentView(screen.root)
        settings = getSharedPreferences("settings", MODE_PRIVATE)

        ViewCompat.setOnApplyWindowInsetsListener(screen.root) { _, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            screen.root.updatePadding(left = bars.left, top = bars.top, right = bars.right)
            screen.bottomBar.updatePadding(
                bottom = bars.bottom + resources.getDimensionPixelSize(R.dimen.bar_padding)
            )
            WindowInsetsCompat.CONSUMED
        }

        setUpConnection()
        setUpPads()

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch { StreamHub.state.collect(::render) }
                launch { StreamHub.level.collect(screen.meter::show) }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (microphoneRefused && hasMicrophone()) microphoneRefused = false
        render(StreamHub.state.value) // The battery setting may have changed meanwhile.
    }

    override fun onStop() {
        super.onStop()
        // Leaving the app while holding the talk button counts as letting go.
        if (Switch.RADIO in StreamHub.state.value.on) set(Switch.RADIO, false)
    }

    // -- Connection --------------------------------------------------------------

    private fun setUpConnection() {
        screen.address.setText(settings.getString(KEY_ADDRESS, ""))
        screen.address.setOnEditorActionListener { _, action, _ ->
            if (action == EditorInfo.IME_ACTION_GO) connect()
            action == EditorInfo.IME_ACTION_GO
        }
        screen.usb.setOnClickListener { screen.address.setText(Protocol.USB_HOST) }
        screen.connect.setOnClickListener {
            if (StreamHub.state.value.link == Link.OFF) connect() else MicStreamService.stop(this)
        }
        screen.allowBackground.setOnClickListener { askToIgnoreBatterySaver() }
    }

    private fun connect() {
        val address = screen.address.text.toString().trim()
        if (address.isEmpty()) {
            screen.address.requestFocus()
            screen.message.setText(R.string.message_no_address)
            return
        }
        settings.edit { putString(KEY_ADDRESS, address) }
        hideKeyboard()

        val missing = buildList {
            if (!hasMicrophone()) add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                !has(Manifest.permission.POST_NOTIFICATIONS) &&
                !settings.getBoolean(KEY_ASKED_NOTICES, false)
            ) {
                add(Manifest.permission.POST_NOTIFICATIONS)
                settings.edit { putBoolean(KEY_ASKED_NOTICES, true) }
            }
        }
        when {
            missing.isEmpty() -> startStreaming()
            microphoneRefused && !shouldShowRequestPermissionRationale(
                Manifest.permission.RECORD_AUDIO
            ) -> openAppSettings() // Android no longer shows the question.
            else -> askPermissions.launch(missing.toTypedArray())
        }
    }

    private fun startStreaming() {
        MicStreamService.start(this, screen.address.text.toString().trim())
    }

    private fun hideKeyboard() {
        screen.address.clearFocus()
        WindowCompat.getInsetsController(window, screen.address).hide(WindowInsetsCompat.Type.ime())
    }

    private fun has(permission: String): Boolean =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    private fun hasMicrophone(): Boolean = has(Manifest.permission.RECORD_AUDIO)

    private fun openAppSettings() {
        startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, appUri()))
    }

    private fun ignoresBatterySaver(): Boolean =
        getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)

    @SuppressLint("BatteryLife") // A live microphone is exactly what the exemption is for.
    private fun askToIgnoreBatterySaver() {
        startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, appUri()))
    }

    private fun appUri(): Uri = Uri.fromParts("package", packageName, null)

    // -- Pads --------------------------------------------------------------------

    @SuppressLint("ClickableViewAccessibility") // Hold-to-talk needs press and release.
    private fun setUpPads() {
        val toggles = mapOf(
            screen.clean to Switch.CLEAN,
            screen.xbox to Switch.XBOX,
            screen.demon to Switch.DEMON,
            screen.lag to Switch.LAG,
            screen.mute to Switch.MUTE,
        )
        for ((pad, switch) in toggles) {
            pad.setOnClickListener { set(switch, switch !in StreamHub.state.value.on) }
        }

        screen.radio.setOnTouchListener { pad, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    pad.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
                    pad.isPressed = true
                    set(Switch.RADIO, true)
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    pad.isPressed = false
                    set(Switch.RADIO, false)
                }
            }
            true
        }

        soundPads = with(screen) { listOf(sound1, sound2, sound3, sound4, sound5, sound6) }
        soundPads.forEachIndexed { index, pad ->
            pad.setOnClickListener { StreamHub.send(Command.Play(index + 1)) }
            pad.setOnLongClickListener {
                StreamHub.send(Command.StopSounds)
                true
            }
        }
    }

    private fun set(switch: Switch, on: Boolean) = StreamHub.send(Command.Set(switch, on))

    // -- Drawing -----------------------------------------------------------------

    private fun render(state: StreamState) {
        val running = state.link != Link.OFF
        val connected = state.link == Link.CONNECTED
        val muted = Switch.MUTE in state.on

        screen.badge.setText(
            when (state.link) {
                Link.OFF -> R.string.badge_off
                Link.CONNECTING -> R.string.badge_connecting
                Link.CONNECTED -> R.string.badge_connected
            }
        )
        screen.badge.backgroundTintList = tint(
            when (state.link) {
                Link.OFF -> R.color.panel
                Link.CONNECTING -> R.color.yellow
                Link.CONNECTED -> R.color.green
            }
        )
        screen.badge.setTextColor(color(if (running) R.color.ink else R.color.faded))

        screen.address.isEnabled = !running
        screen.usb.isEnabled = !running
        screen.connect.setText(if (running) R.string.disconnect else R.string.connect)
        paint(screen.connect, !running, R.color.bone)
        screen.message.text = message(state)
        screen.allowBackground.isVisible = running && !ignoresBatterySaver()

        light(screen.clean, Switch.CLEAN, R.color.cyan, state, connected)
        light(screen.xbox, Switch.XBOX, R.color.green, state, connected)
        light(screen.demon, Switch.DEMON, R.color.violet, state, connected)
        light(screen.lag, Switch.LAG, R.color.yellow, state, connected)
        light(screen.radio, Switch.RADIO, R.color.orange, state, connected)

        screen.mute.setText(if (muted) R.string.muted else R.string.mute)
        screen.mute.isEnabled = running
        screen.mute.alpha = if (running) 1f else DIMMED
        paint(screen.mute, muted, R.color.red, R.color.white)

        soundPads.forEachIndexed { index, pad ->
            val sound = state.sounds.getOrNull(index)
            pad.text = sound?.name?.ifEmpty { null } ?: getString(R.string.empty_pad)
            pad.isEnabled = connected && !muted && sound?.ready == true
            pad.alpha = if (pad.isEnabled) 1f else DIMMED
        }
    }

    private fun message(state: StreamState): String = when {
        microphoneRefused -> getString(R.string.message_no_microphone)
        state.problem == Problem.MICROPHONE -> getString(R.string.message_microphone_failed)
        state.problem == Problem.BAD_ADDRESS -> getString(R.string.message_bad_address)
        state.problem == Problem.BUSY -> getString(R.string.message_busy)
        state.problem == Problem.VERSION -> getString(R.string.message_version)
        state.problem == Problem.UNREACHABLE -> getString(
            if (state.host == Protocol.USB_HOST) R.string.message_unreachable_usb
            else R.string.message_unreachable
        )

        state.link == Link.OFF -> getString(R.string.message_off)
        state.link == Link.CONNECTING -> getString(R.string.message_connecting)
        else -> {
            val path = getString(if (state.usb) R.string.over_usb else R.string.over_wifi)
            state.pingMs?.let { getString(R.string.message_live_ping, path, it) }
                ?: getString(R.string.message_live, path)
        }
    }

    private fun light(
        pad: MaterialButton,
        switch: Switch,
        @ColorRes lamp: Int,
        state: StreamState,
        enabled: Boolean,
    ) {
        pad.isEnabled = enabled
        pad.alpha = if (enabled) 1f else DIMMED
        pad.isActivated = switch in state.on
        paint(pad, switch in state.on, lamp)
    }

    private fun paint(
        pad: MaterialButton,
        lit: Boolean,
        @ColorRes lamp: Int,
        @ColorRes text: Int = R.color.ink,
    ) {
        pad.backgroundTintList = tint(if (lit) lamp else R.color.pad)
        pad.setTextColor(color(if (lit) text else R.color.bone))
    }

    private fun color(@ColorRes id: Int): Int = ContextCompat.getColor(this, id)

    private fun tint(@ColorRes id: Int): ColorStateList = ColorStateList.valueOf(color(id))

    private companion object {
        const val KEY_ADDRESS = "address"
        const val KEY_ASKED_NOTICES = "asked_notices"
        const val DIMMED = 0.45f
    }
}
