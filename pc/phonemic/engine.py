"""Mixer and audio output."""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass

import numpy as np

from . import synth
from .deepfilter import DeepFilter
from .dsp import CLOSE_ONLY, WHOLE_ROOM, VoiceChain, db_to_gain, soft_limit
from .jitter import JitterBuffer
from .protocol import FRAME_SAMPLES, SAMPLE_RATE

log = logging.getLogger(__name__)

try:
    import sounddevice as sd

    AUDIO_ERROR = ""
except OSError as exc:  # PortAudio missing
    sd = None
    AUDIO_ERROR = str(exc)


class Voice:
    """One playing sound."""

    __slots__ = ("key", "samples", "at", "gain", "fading")

    def __init__(self, key, samples: np.ndarray, gain: float):
        self.key = key
        self.samples = samples
        self.at = 0
        self.gain = gain
        self.fading = False


class Mixer:
    """Turns buffered mic audio, effects and sounds into output blocks.

    `render` runs on the audio thread. Everything else may be called from any
    thread; the lock is only ever held for a few list operations.
    """

    def __init__(self, noise_remover: DeepFilter | None = None) -> None:
        self.mic = JitterBuffer(target_ms=30, max_ms=75)
        self.active: frozenset[str] = frozenset()
        self.muted = False
        self.mic_gain = 1.0
        self.sound_gain = db_to_gain(-6.0)
        self.monitor_voice = False
        self.mic_level = 0.0
        self.output_level = 0.0
        self.noise_remover = noise_remover
        self._chain = VoiceChain(noise_remover)
        self._squelch = synth.squelch()
        self._test_voice: np.ndarray | None = None
        self._test_at: int | None = None
        self._voices: list[Voice] = []
        self._lock = threading.Lock()
        self._mute_gain = 1.0

    # -- controls --------------------------------------------------------------

    def set_active(self, effects: frozenset[str]) -> None:
        if "clean" in effects and self.noise_remover is not None:
            self.noise_remover.start()  # loads once, the first time it is needed
        self.active = effects

    def set_close_only(self, on: bool) -> None:
        """Whether Clean mic ignores everyone who is not right at the phone."""
        self._chain.clean.reach = CLOSE_ONLY if on else WHOLE_ROOM

    @property
    def deep_filter_on(self) -> bool:
        """True while DeepFilterNet is cleaning the microphone."""
        return "clean" in self.active and self._chain.clean.helped

    def play(self, key, samples: np.ndarray) -> None:
        voice = Voice(key, samples, 1.0)
        with self._lock:
            for old in self._voices:
                if old.key == key:
                    old.fading = True
            self._voices.append(voice)

    def play_squelch(self) -> None:
        self.play("squelch", self._squelch)

    def play_test_voice(self) -> None:
        if self._test_voice is None:
            self._test_voice = synth.test_voice()
        self._test_at = 0

    def stop_sounds(self) -> None:
        self._test_at = None
        with self._lock:
            for voice in self._voices:
                voice.fading = True

    @property
    def playing(self) -> set:
        with self._lock:
            return {v.key for v in self._voices if not v.fading}

    # -- audio thread ----------------------------------------------------------

    def _mix_sounds(self, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        with self._lock:
            voices = list(self._voices)
        finished = []
        for voice in voices:
            chunk = voice.samples[voice.at : voice.at + count]
            size = len(chunk)
            if voice.fading:
                out[:size] += chunk * np.linspace(1.0, 0.0, count, dtype=np.float32)[:size]
            else:
                out[:size] += chunk
            voice.at += size
            if voice.fading or voice.at >= len(voice.samples):
                finished.append(voice)
        if finished:
            with self._lock:
                self._voices = [v for v in self._voices if v not in finished]
        return out

    def _take_test_voice(self, count: int) -> np.ndarray | None:
        at, samples = self._test_at, self._test_voice
        if at is None or samples is None:
            return None
        chunk = samples[at : at + count]
        self._test_at = at + count if at + count < len(samples) else None
        return np.pad(chunk, (0, count - len(chunk)))

    def render(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (what listeners hear, what the local monitor hears)."""
        mic = self.mic.read(count) * np.float32(self.mic_gain)
        self.mic_level = float(np.max(np.abs(mic))) if count else 0.0

        test = self._take_test_voice(count)
        source = mic if test is None else mic + test
        voice = self._chain.process(source, self.active)
        sounds = self._mix_sounds(count) * np.float32(self.sound_gain)

        # Mute is a kill switch: it silences the mic and the soundboard.
        goal = 0.0 if self.muted else 1.0
        if self._mute_gain != goal:
            gate = np.linspace(self._mute_gain, goal, count, dtype=np.float32)
            self._mute_gain = goal
        else:
            gate = np.float32(goal)

        out = soft_limit((voice + sounds) * gate)
        self.output_level = float(np.max(np.abs(out))) if count else 0.0
        if self.monitor_voice or test is not None:
            monitor = out
        else:
            monitor = soft_limit(sounds * gate)
        return out, monitor


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    channels: int
    api: str


class AudioOutput:
    """The main output stream plus an optional one for the streamer's own ears."""

    def __init__(self, mixer: Mixer):
        self.mixer = mixer
        self.error = ""
        self.monitor_error = ""
        self.device: Device | None = None
        self.monitor: Device | None = None
        self.glitches = 0
        self._main = None
        self._second = None
        self._monitor_buffer = JitterBuffer(target_ms=30, max_ms=75)

    # -- devices ---------------------------------------------------------------

    @staticmethod
    def list_devices() -> list[Device]:
        """Output devices, without the copies Windows lists once per audio API."""
        if sd is None:
            return []
        try:
            apis = sd.query_hostapis()
            devices = sd.query_devices()
        except sd.PortAudioError as exc:
            log.warning("Could not list audio devices: %s", exc)
            return []
        order = ["Windows WASAPI", "Windows DirectSound", "MME"]
        for wanted in order + [api["name"] for api in apis if api["name"] not in order]:
            found, seen = [], set()
            for index, info in enumerate(devices):
                api = apis[info["hostapi"]]["name"]
                if api != wanted or info["max_output_channels"] < 1 or info["name"] in seen:
                    continue
                seen.add(info["name"])
                found.append(Device(index, info["name"], info["max_output_channels"], api))
            if found:
                return found
        return []

    @staticmethod
    def find_cable(devices: list[Device]) -> Device | None:
        for device in devices:
            if "cable input" in device.name.lower():
                return device
        for device in devices:
            if "vb-audio" in device.name.lower():
                return device
        return None

    def rescan(self) -> list[Device]:
        """PortAudio only sees new devices after a restart, so restart it."""
        self.close()
        if sd is not None:
            sd._terminate()
            sd._initialize()
        return self.list_devices()

    # -- streams ---------------------------------------------------------------

    def _open(self, device: Device, callback):
        channels = min(2, device.channels)
        extra = None
        if sys.platform == "win32" and "WASAPI" in device.api:
            # Lets Windows convert if the cable is set to 44.1 kHz.
            extra = sd.WasapiSettings(auto_convert=True)
        stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            device=device.index,
            channels=channels,
            dtype="float32",
            latency="low",
            extra_settings=extra,
            callback=callback,
        )
        stream.start()
        return stream

    def _main_callback(self, outdata, frames, _time, status) -> None:
        if status:
            self.glitches += 1
        try:
            out, monitor = self.mixer.render(frames)
        except Exception:
            log.exception("Audio processing failed")
            outdata.fill(0)
            return
        outdata[:] = out[:, None]
        if self._second is not None:
            self._monitor_buffer.write(monitor)

    def _monitor_callback(self, outdata, frames, _time, _status) -> None:
        outdata[:] = self._monitor_buffer.read(frames)[:, None]

    @staticmethod
    def _shut(stream) -> None:
        if stream is None:
            return
        try:
            stream.close()
        except sd.PortAudioError as exc:
            log.warning("Closing an audio stream failed: %s", exc)

    def select(self, device: Device | None) -> None:
        self._shut(self._main)
        self._main = None
        self.device = device
        self.error = ""
        self.mixer.mic.clear()
        if device is None:
            return
        try:
            self._main = self._open(device, self._main_callback)
        except (sd.PortAudioError, ValueError) as exc:
            self.error = str(exc)
            log.warning("Could not open %s: %s", device.name, exc)

    def select_monitor(self, device: Device | None) -> None:
        second, self._second = self._second, None
        self._shut(second)
        self.monitor = device
        self.monitor_error = ""
        self._monitor_buffer.clear()
        if device is None:
            return
        try:
            self._second = self._open(device, self._monitor_callback)
        except (sd.PortAudioError, ValueError) as exc:
            self.monitor_error = str(exc)
            log.warning("Could not open monitor %s: %s", device.name, exc)

    @property
    def running(self) -> bool:
        stream = self._main
        return stream is not None and stream.active

    @property
    def latency_ms(self) -> float:
        stream = self._main
        return stream.latency * 1000.0 if stream is not None else 0.0

    def close(self) -> None:
        second, self._second = self._second, None
        self._shut(second)
        self._shut(self._main)
        self._main = None
