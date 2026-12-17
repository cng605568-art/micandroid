"""Real-time voice effects.

Every effect processes float32 mono blocks of any length, keeps its state
between blocks, and is switched on and off with a one-block crossfade so
toggling never clicks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.special import exp1

from .protocol import SAMPLE_RATE


class Filter:
    """A Butterworth filter that remembers its state from block to block."""

    def __init__(self, order: int, cutoff, kind: str):
        self._sos = butter(order, cutoff, btype=kind, fs=SAMPLE_RATE, output="sos")
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((self._sos.shape[0], 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y, self._state = sosfilt(self._sos, x, zi=self._state)
        return y


class Effect:
    def __init__(self) -> None:
        self._mix = 0.0

    def run(self, x: np.ndarray, enabled: bool) -> np.ndarray:
        target = 1.0 if enabled else 0.0
        if self._mix == 0.0 and not enabled:
            return x
        if self._mix == 0.0:
            self.reset()
        wet = self.process(x)
        if self._mix == target:
            return wet
        ramp = np.linspace(self._mix, target, len(x), dtype=np.float32)
        self._mix = target
        return x + (wet - x) * ramp

    def reset(self) -> None:
        raise NotImplementedError

    def process(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class CleanMic(Effect):
    """Removes background noise, then levels and brightens the voice.

    Works on 30 ms windows every 10 ms, which delays the voice by 20 ms.

    1. Noise removal: learns the noise in every frequency band, also while you
       talk (Gerkmann and Hendriks, 2012), and turns each band down by how much
       of it is noise (log-spectral amplitude estimator, Ephraim and Malah).
    2. Gate: between words, and for sounds far quieter than your own voice such
       as a TV across the room, the rest is faded down as well.
    3. Voice polish: cuts rumble and boxiness, adds clarity, evens out the level.

    It keeps learning the noise while it is switched off, so it is effective
    from the first word after switching it on.
    """

    HOP = 480
    SIZE = 1440
    BAND_FLOOR = 10 ** (-26 / 20)  # quietest a single band can get
    GATE_FLOOR = 10 ** (-30 / 20)  # on top of that, when nobody speaks
    BELOW_VOICE_DB = 10.0  # quieter than your usual level by this much: not you
    KEEP_OPEN_DB = 9.0  # once open, the gate tolerates this much less
    NO_PITCH_LIMIT = 0.25  # gate opening for sounds without a voice pitch
    PITCH_MEMORY = (22, 34)  # frames after a pitch when that limit starts and is full
    TARGET_DB = -16.0
    MAX_BOOST_DB = 20.0

    def __init__(self) -> None:
        super().__init__()
        frequencies = np.fft.rfftfreq(self.SIZE, 1 / SAMPLE_RATE)
        # Hann split over analysis and synthesis; at a third of overlap it sums to 1.5.
        hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.SIZE) / self.SIZE)
        self._window = np.sqrt(hann)
        self._tone = self._tone_curve(frequencies)
        self._voice_bins = (frequencies >= 200) & (frequencies <= 10_000)
        self._pitch_bins = (frequencies >= 60) & (frequencies <= 1500)
        echo = np.fft.irfft(np.abs(np.fft.rfft(self._window, 2 * self.SIZE)) ** 2)
        self._window_echo = (echo / echo[0])[: self.SIZE // 2]
        self._noise = np.full(len(frequencies), 1e-6)
        self._present = np.full(len(frequencies), 0.5)
        self._learned = 0
        self._recent = np.zeros(self.SIZE)
        self._waiting = np.zeros(0)
        self.reset()

    @staticmethod
    def _tone_curve(f: np.ndarray) -> np.ndarray:
        octaves = np.log2(np.maximum(f, 1.0))

        def bell(centre: float, gain_db: float, width: float) -> np.ndarray:
            return gain_db * np.exp(-0.5 * ((octaves - np.log2(centre)) / width) ** 2)

        db = bell(320, -2.5, 0.7) + bell(4500, 3.5, 0.8) + bell(11000, 1.5, 0.6)
        rumble = 1.0 / np.sqrt(1.0 + (80.0 / np.maximum(f, 1.0)) ** 8)
        return 10 ** (db / 20) * rumble

    def reset(self) -> None:
        self._tail = np.zeros(self.SIZE)
        self._ready = np.zeros(0)
        self._clean_power = np.zeros_like(self._noise)
        self._gate = 0.0
        self._hold = 0
        self._since_pitch = self.PITCH_MEMORY[1]
        self._voice_db = -38.0
        self._heard = 0
        self._boost_db = 0.0
        self._squeeze_db = 0.0
        self._gain = 1.0

    def run(self, x: np.ndarray, enabled: bool) -> np.ndarray:
        if self._mix == 0.0 and not enabled:
            for frame in self._frames(x):
                self._learn(np.abs(np.fft.rfft(frame * self._window)) ** 2)
            return x
        return super().run(x, enabled)

    def _frames(self, x: np.ndarray):
        """Cut the input into overlapping windows, whatever the block size."""
        waiting = np.concatenate((self._waiting, x))
        while len(waiting) >= self.HOP:
            self._recent = np.concatenate((self._recent[self.HOP :], waiting[: self.HOP]))
            waiting = waiting[self.HOP :]
            yield self._recent
        self._waiting = waiting

    def _learn(self, power: np.ndarray) -> None:
        """Follow the noise level of each band, ignoring bands that hold speech."""
        self._learned += 1
        if self._learned <= 8:
            share = 1.0 / self._learned
            self._noise += share * (power - self._noise)
            np.maximum(self._noise, 1e-9, out=self._noise)
            return
        ratio = np.minimum(power / self._noise, 200.0)
        # Probability of speech, assuming speech stands 15 dB above the noise.
        odds = np.exp(np.minimum(0.96935 * ratio, 200.0)) / 32.62
        present = odds / (1.0 + odds)
        self._present += 0.1 * (present - self._present)
        # A band that claims speech for a second without a break is louder noise.
        present = np.where(self._present > 0.99, np.minimum(present, 0.99), present)
        guess = present * self._noise + (1.0 - present) * power
        self._noise += 0.2 * (guess - self._noise)
        np.maximum(self._noise, 1e-9, out=self._noise)

    def _denoise(self, spectrum: np.ndarray) -> np.ndarray:
        power = np.abs(spectrum) ** 2
        self._learn(power)
        ratio = np.minimum(power / self._noise, 1000.0)
        prior = 0.97 * self._clean_power / self._noise + 0.03 * np.maximum(ratio - 1.0, 0.0)
        prior = np.maximum(prior, 10 ** (-25 / 10))
        wiener = prior / (1.0 + prior)
        gain = wiener * np.exp(0.5 * exp1(np.maximum(wiener * ratio, 1e-3)))
        gain = np.clip(gain, 0.0, 1.0)
        self._clean_power = gain * gain * power
        return np.maximum(gain, self.BAND_FLOOR)

    def _has_pitch(self, power: np.ndarray) -> bool:
        """True if the sound repeats 75 to 400 times a second, as a voice does."""
        repeat = np.fft.irfft(power * self._pitch_bins, self.SIZE)
        low, high = SAMPLE_RATE // 400, SAMPLE_RATE // 75
        score = repeat[low:high] / (repeat[0] + 1e-12) / self._window_echo[low:high]
        return float(np.max(score)) > 0.45

    def _open_gate(self, power: np.ndarray, gain: np.ndarray) -> float:
        """How far to open for this window: 1 for your voice, 0 for background."""
        bins = self._voice_bins
        voice = float(np.sum((gain[bins] ** 2) * power[bins]))
        noise = float(np.sum(self._noise[bins]))
        level_db = 10 * np.log10(voice * 2 / (self.SIZE * self.SIZE * 0.5) + 1e-12)
        clarity_db = 10 * np.log10(voice / noise + 1e-12)

        clear = float(np.clip((clarity_db + 3.0) / 6.0, 0.0, 1.0))
        margin = self.BELOW_VOICE_DB + (self.KEEP_OPEN_DB if self._gate > 0.5 else 0.0)
        near = float(np.clip((level_db - self._voice_db + margin) / 6.0 + 1.0, 0.0, 1.0))
        wanted = min(clear, near)
        # Faint leftovers of a click can look regular too, hence the first check.
        if wanted > 0.2 and self._has_pitch(gain * gain * power):
            self._since_pitch = 0
            self._follow_voice(level_db)
        self._voice_db = max(-60.0, self._voice_db - 0.003)  # 0.3 dB a second

        if wanted > 0.5:
            self._hold = 12
        elif self._hold:
            self._hold -= 1
            wanted = max(wanted, self._gate)

        start, full = self.PITCH_MEMORY
        fade = np.clip((self._since_pitch - start) / (full - start), 0.0, 1.0)
        wanted = min(wanted, 1.0 - fade * (1.0 - self.NO_PITCH_LIMIT))
        self._since_pitch = min(self._since_pitch + 1, full)

        speed = 0.7 if wanted > self._gate else 0.2
        self._gate += speed * (wanted - self._gate)
        if self._gate > 0.6 and level_db > self._voice_db - 12.0:
            self._level_voice(level_db)
        return self._gate

    def _follow_voice(self, level_db: float) -> None:
        """Learn how loud you usually are. Quick at first, then in small steps, so
        one shout does not make your normal voice count as background."""
        self._heard += 1
        step = 0.5 if self._heard < 150 else 0.06
        if level_db > self._voice_db:
            self._voice_db += step
        elif self._gate > 0.5:
            self._voice_db -= step / 8

    def _level_voice(self, level_db: float) -> None:
        """Slow boost to a steady loudness plus a quicker squeeze of loud words."""
        wish = np.clip(self.TARGET_DB - level_db, -6.0, self.MAX_BOOST_DB)
        self._boost_db += (0.05 if wish < self._boost_db else 0.012) * (wish - self._boost_db)
        over = level_db + self._boost_db - (self.TARGET_DB + 2.0)
        squeeze = -max(0.0, over) * 0.65
        self._squeeze_db += (0.5 if squeeze < self._squeeze_db else 0.1) * (
            squeeze - self._squeeze_db
        )

    def process(self, x: np.ndarray) -> np.ndarray:
        pieces = [self._ready]
        for frame in self._frames(x):
            spectrum = np.fft.rfft(frame * self._window)
            gain = self._denoise(spectrum)
            gate = self._open_gate(np.abs(spectrum) ** 2, gain)
            floor = self.GATE_FLOOR
            loudness = 10 ** ((self._boost_db + self._squeeze_db) / 20)
            total = (floor + (1.0 - floor) * gate * gate) * loudness

            voice = np.fft.irfft(spectrum * gain * self._tone, self.SIZE)
            self._tail += voice * self._window / 1.5
            ramp = np.linspace(self._gain, total, self.HOP, endpoint=False)
            self._gain = total
            pieces.append(self._tail[: self.HOP] * ramp)
            self._tail = np.concatenate((self._tail[self.HOP :], np.zeros(self.HOP)))
        ready = np.concatenate(pieces)
        if len(ready) < len(x):  # only when blocks are not a multiple of 10 ms
            ready = np.concatenate((np.zeros(len(x) - len(ready)), ready))
        self._ready = ready[len(x) :]
        return soft_limit(ready[: len(x)].astype(np.float32))


class XboxMic(Effect):
    """2009 headset: phone-line bandwidth, 8 kHz, few bits, brutally overdriven."""

    HOLD = SAMPLE_RATE // 8000
    LEVELS = 12.0

    def __init__(self) -> None:
        super().__init__()
        self._band = Filter(2, (280, 3400), "bandpass")
        self._smooth = Filter(2, 5200, "lowpass")
        self.reset()

    def reset(self) -> None:
        self._band.reset()
        self._smooth.reset()
        self._held = 0.0
        self._count = 0
        self._envelope = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        y = self._band(x)

        # A gate keeps the huge gain from turning room noise into a constant roar.
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        previous = self._envelope
        self._envelope = max(peak, previous * 0.86)
        gate = np.clip(
            (np.linspace(previous, self._envelope, len(y)) - 0.004) / 0.012, 0.0, 1.0
        )
        y = np.tanh(y * 22.0) * gate

        # Sample-and-hold down to 8 kHz, carrying the held value across blocks.
        index = np.arange(len(y)) + self._count
        source = index - index % self.HOLD - self._count
        held = np.where(source >= 0, y[np.maximum(source, 0)], self._held)
        if len(held):
            self._held = float(held[-1])
        self._count = (self._count + len(y)) % self.HOLD

        crushed = np.round(held * self.LEVELS) / self.LEVELS
        return (self._smooth(crushed) * 0.5).astype(np.float32)


class PitchShifter:
    """Time-domain pitch shifter with two overlapping read heads.

    Each head reads the recent past at `ratio` speed, so it slowly falls
    behind. Before it falls too far it fades out and jumps forward while the
    other head carries the sound. The landing spot is chosen by correlation so
    both heads are in phase, which avoids the usual warble. Delay stays
    between about 1 and 25 ms.
    """

    GRAIN = 1920  # 40 ms
    MATCH = 384
    SEARCH = 620  # covers one period of an 80 Hz voice
    NEAREST = 32

    def __init__(self, ratio: float):
        if not 0.4 <= ratio < 1.0:
            raise ValueError("ratio must be in [0.4, 1.0)")
        self.ratio = ratio
        self._fall = 1.0 - ratio
        self._window = np.sin(np.pi * (np.arange(self.GRAIN) + 0.5) / self.GRAIN) ** 2
        self._keep = int(
            self.NEAREST + self.SEARCH + self._fall * self.GRAIN + self.MATCH + 8
        )
        self.reset()

    def reset(self) -> None:
        self._past = np.zeros(self._keep)
        half = self.GRAIN // 2
        self._age = [0, half]
        self._delay = [float(self.NEAREST), float(self.NEAREST)]

    def _landing(self, history: np.ndarray, now: int, other_delay: float) -> float:
        """Delay at which the past looks most like what the other head is reading."""
        m, s = self.MATCH, self.SEARCH
        reference_end = now - int(round(other_delay))
        reference = history[reference_end - m : reference_end]
        newest = now - self.NEAREST
        region = history[newest - s - m : newest]
        score = np.correlate(region, reference, mode="valid")
        energy = np.concatenate(([0.0], np.cumsum(region * region)))
        energy = np.sqrt(energy[m:] - energy[:-m] + 1e-6)
        best = int(np.argmax(score / energy))
        return float(self.NEAREST + s - best)

    def process(self, x: np.ndarray) -> np.ndarray:
        history = np.concatenate((self._past, x))
        base = len(self._past)
        out = np.zeros(len(x))
        done = 0
        while done < len(x):
            for head in (0, 1):
                if self._age[head] >= self.GRAIN:
                    other = 1 - head
                    reading = self._delay[other] + self._fall * self._age[other]
                    self._age[head] = 0
                    self._delay[head] = self._landing(history, base + done, reading)
            step = min(len(x) - done, *(self.GRAIN - age for age in self._age))
            steps = np.arange(step)
            for head in (0, 1):
                age = self._age[head]
                position = (
                    base + done + steps
                    - self._delay[head]
                    - self._fall * (age + steps)
                )
                whole = position.astype(np.int64)
                part = position - whole
                value = history[whole] * (1.0 - part) + history[whole + 1] * part
                out[done : done + step] += value * self._window[age : age + step]
                self._age[head] = age + step
            done += step
        self._past = history[-self._keep :]
        return out


class Demon(Effect):
    """Two voices below the speaker, thickened with saturation."""

    def __init__(self) -> None:
        super().__init__()
        self._low = PitchShifter(0.66)
        self._sub = PitchShifter(0.5)
        self._rumble = Filter(2, 420, "lowpass")
        self._dark = Filter(2, 5500, "lowpass")
        self.reset()

    def reset(self) -> None:
        self._low.reset()
        self._sub.reset()
        self._rumble.reset()
        self._dark.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        y = 0.85 * self._low.process(x) + 0.55 * self._sub.process(x)
        y += 0.5 * self._rumble(y)
        return (np.tanh(self._dark(y) * 1.5) * 0.8).astype(np.float32)


class WifiLag(Effect):
    """Pretends the packets are fighting for a fast-food hotspot."""

    MEMORY = SAMPLE_RATE // 5
    EDGE = 72

    def __init__(self, seed: int | None = None):
        super().__init__()
        self._random = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self._past = np.zeros(self.MEMORY, dtype=np.float32)
        self._mode = "clear"
        self._left = self._ms(120, 350)
        self._loop = np.zeros(1, dtype=np.float32)
        self._at = 0

    def _ms(self, low: float, high: float) -> int:
        return int(self._random.uniform(low, high) * SAMPLE_RATE / 1000)

    def _next(self, recent: np.ndarray) -> None:
        roll = self._random.random()
        if self._mode != "clear" and roll < 0.6:
            self._mode, self._left = "clear", self._ms(140, 700)
        elif roll < 0.8:
            length = self._ms(35, 95)
            loop = recent[-length:].copy()
            edge = np.linspace(0.0, 1.0, self.EDGE, dtype=np.float32)
            loop[: self.EDGE] *= edge
            loop[-self.EDGE :] *= edge[::-1]
            self._loop, self._at = loop, 0
            self._mode = "stutter"
            self._left = length * int(self._random.integers(3, 7))
        else:
            self._mode, self._left = "dropped", self._ms(70, 320)

    def process(self, x: np.ndarray) -> np.ndarray:
        timeline = np.concatenate((self._past, x))
        out = x.copy()
        done = 0
        while done < len(x):
            if self._left <= 0:
                self._next(timeline[: self.MEMORY + done])
            step = min(self._left, len(x) - done)
            if self._mode == "dropped":
                out[done : done + step] = 0.0
            elif self._mode == "stutter":
                index = (self._at + np.arange(step)) % len(self._loop)
                out[done : done + step] = self._loop[index]
                self._at += step
            self._left -= step
            done += step
        self._past = timeline[-self.MEMORY :]
        return out


class WalkieTalkie(Effect):
    """300-3000 Hz radio channel with a hot transmitter and a little static."""

    def __init__(self) -> None:
        super().__init__()
        self._band = Filter(4, (300, 3000), "bandpass")
        self._static = Filter(2, (900, 2800), "bandpass")
        self._random = np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        self._band.reset()
        self._static.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        hiss = self._static(self._random.standard_normal(len(x))) * 0.012
        voice = np.tanh(self._band(x) * 5.0) * 0.55
        return (voice + hiss).astype(np.float32)


class VoiceChain:
    """All effects in a fixed order: cleaning first, the bad network last."""

    def __init__(self) -> None:
        self._clean = CleanMic()
        self._demon = Demon()
        self._xbox = XboxMic()
        self._radio = WalkieTalkie()
        self._lag = WifiLag()

    def process(self, x: np.ndarray, active) -> np.ndarray:
        x = self._clean.run(x, "clean" in active)
        x = self._demon.run(x, "demon" in active)
        x = self._xbox.run(x, "xbox" in active)
        x = self._radio.run(x, "radio" in active)
        return self._lag.run(x, "lag" in active)


def soft_limit(x: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Leaves normal levels alone and bends peaks so they never pass 1.0."""
    size = np.abs(x)
    if not len(x) or float(size.max()) <= knee:
        return x
    room = 1.0 - knee
    bent = np.sign(x) * (knee + room * np.tanh((size - knee) / room))
    return np.where(size > knee, bent, x).astype(np.float32)


def db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))
