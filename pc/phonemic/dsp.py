"""Real-time voice effects.

Every effect processes float32 mono blocks of any length, keeps its state
between blocks, and is switched on and off with a one-block crossfade so
toggling never clicks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.special import exp1

from .protocol import SAMPLE_RATE


class Filter:
    """A Butterworth filter that remembers its state from block to block."""

    def __init__(self, order: int, cutoff, kind: str, then: tuple[list[float], ...] = ()):
        """`then` adds more second-order sections after the Butterworth filter."""
        self._sos = butter(order, cutoff, btype=kind, fs=SAMPLE_RATE, output="sos")
        if then:
            self._sos = np.vstack((self._sos, then))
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


def _peaking(frequency: float, gain_db: float, q: float) -> list[float]:
    """One EQ bell as a filter section (Robert Bristow-Johnson's cookbook)."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * frequency / SAMPLE_RATE
    alpha = np.sin(w) / (2 * q)
    b0, b1, b2 = 1 + alpha * a, -2 * np.cos(w), 1 - alpha * a
    a0, a1, a2 = 1 + alpha / a, -2 * np.cos(w), 1 - alpha / a
    return [b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]


@dataclass(frozen=True)
class Reach:
    """How far away a voice may be before Clean mic takes it for background."""

    below_voice_db: float  # quieter than your usual level by this much: not you
    keep_open_db: float  # once open, the gate tolerates this much less
    up_db: float  # how fast your usual level follows louder speech, per 10 ms
    down_db: float  # ... and quieter speech
    idle_db: float  # ... and how fast it sinks while nobody speaks
    target_db: float  # where your usual level should end up
    max_boost_db: float


# Hears you from across the room. The level follows you within a second or so.
WHOLE_ROOM = Reach(18.0, 9.0, 0.3, 0.12, 0.003, -18.0, 38.0)
# Ignores everybody who is clearly quieter than you, so stay near the phone.
CLOSE_ONLY = Reach(10.0, 9.0, 0.06, 0.0075, 0.0005, -15.0, 20.0)


class CleanMic(Effect):
    """Removes background noise, then levels and brightens the voice.

    The noise is removed by DeepFilterNet when it is available (`helper`). When
    it is missing, still loading, or late because the PC is busy, a built-in
    method takes over: it learns the noise in every frequency band, also while
    you talk (Gerkmann and Hendriks, 2012), and turns each band down by how much
    of it is noise (log-spectral amplitude estimator, Ephraim and Malah). Both
    delay the voice by 20 ms, so they can trade places unnoticed.

    Either way, a gate then fades down what is left between words, such as a TV
    across the room, and the voice is freed of rumble, made clearer, and kept at
    an even level.
    """

    HOP = 480
    SIZE = 1440
    BAND_FLOOR = 10 ** (-26 / 20)  # quietest a single band can get
    GATE_FLOOR = 10 ** (-30 / 20)  # on top of that, when nobody speaks
    HELPED_GATE_FLOOR = 10 ** (-18 / 20)  # gentler, as little noise is left
    FAINTEST_VOICE_DB = -64.0  # about what is left of a voice three metres away
    PATIENCE = 50  # frames without you before a quieter voice may be you
    AWAY_DB = 0.5  # how fast to open up for it, per frame
    NO_PITCH_LIMIT = 0.25  # gate opening for sounds without a voice pitch
    PITCH_MEMORY = (22, 34)  # frames after a pitch when that limit starts and is full
    WARM_UP = 20  # good blocks in a row before the helper takes over

    def __init__(self, helper=None) -> None:
        super().__init__()
        self._helper = helper
        self.reach = WHOLE_ROOM
        frequencies = np.fft.rfftfreq(self.SIZE, 1 / SAMPLE_RATE)
        # Hann split over analysis and synthesis; at a third of overlap it sums to 1.5.
        hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.SIZE) / self.SIZE)
        self._window = np.sqrt(hann)
        self._glide = np.linspace(1.0, 0.0, self.HOP) ** 2
        self._tone = self._tone_curve(frequencies)
        self._voice_bins = (frequencies >= 200) & (frequencies <= 10_000)
        self._pitch_bins = (frequencies >= 60) & (frequencies <= 1500)
        echo = np.fft.irfft(np.abs(np.fft.rfft(self._window, 2 * self.SIZE)) ** 2)
        self._window_echo = (echo / echo[0])[: self.SIZE // 2]

        # The same tone as _tone_curve, for the helper's output.
        bells = (_peaking(320, -2.5, 0.9), _peaking(4500, 3.5, 0.8), _peaking(11000, 1.5, 1.0))
        self._equalizer = Filter(4, 80, "highpass", then=bells)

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
        self._since_you = 0
        self._voice_db = -38.0
        self._heard = 0
        self._boost_db = 0.0
        self._squeeze_db = 0.0
        self._gain = 1.0
        self._warm = 0
        self._last = 0.0  # the helper's newest sample
        self._helped_recent = np.zeros(self.SIZE)

    @property
    def helped(self) -> bool:
        """True while DeepFilterNet does the work."""
        return self._warm >= self.WARM_UP

    def run(self, x: np.ndarray, enabled: bool) -> np.ndarray:
        if self._mix == 0.0 and not enabled:
            # Keep learning the noise, to be effective from the first word.
            for _hop in self._hops(x):
                self._learn(np.abs(np.fft.rfft(self._recent * self._window)) ** 2)
            return x
        return super().run(x, enabled)

    def _hops(self, x: np.ndarray):
        """Cut the input into 10 ms pieces, whatever the block size."""
        waiting = np.concatenate((self._waiting, x))
        while len(waiting) >= self.HOP:
            hop, waiting = waiting[: self.HOP], waiting[self.HOP :]
            self._recent = np.concatenate((self._recent[self.HOP :], hop))
            yield hop
        self._waiting = waiting

    # -- built-in noise removal ------------------------------------------------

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

    def _denoise(self, power: np.ndarray) -> np.ndarray:
        ratio = np.minimum(power / self._noise, 1000.0)
        prior = 0.97 * self._clean_power / self._noise + 0.03 * np.maximum(ratio - 1.0, 0.0)
        prior = np.maximum(prior, 10 ** (-25 / 10))
        wiener = prior / (1.0 + prior)
        gain = wiener * np.exp(0.5 * exp1(np.maximum(wiener * ratio, 1e-3)))
        gain = np.clip(gain, 0.0, 1.0)
        self._clean_power = gain * gain * power
        return np.maximum(gain, self.BAND_FLOOR)

    # -- gate and level --------------------------------------------------------

    def _loudness_db(self, power: np.ndarray) -> float:
        voice = float(np.sum(power[self._voice_bins]))
        return 10 * np.log10(voice * 2 / (self.SIZE * self.SIZE * 0.5) + 1e-12)

    def _has_pitch(self, power: np.ndarray) -> bool:
        """True if the sound repeats 75 to 400 times a second, as a voice does."""
        repeat = np.fft.irfft(power * self._pitch_bins, self.SIZE)
        low, high = SAMPLE_RATE // 400, SAMPLE_RATE // 75
        score = repeat[low:high] / (repeat[0] + 1e-12) / self._window_echo[low:high]
        return float(np.max(score)) > 0.45

    def _open_gate(
        self, power: np.ndarray, level_db: float, clear: float, pitch_only: bool
    ) -> None:
        """How far to open for this window: 1 for your voice, 0 for background."""
        reach = self.reach
        margin = reach.below_voice_db + (reach.keep_open_db if self._gate > 0.5 else 0.0)
        near = float(np.clip((level_db - self._voice_db + margin) / 6.0 + 1.0, 0.0, 1.0))
        wanted = min(clear, near)
        # Faint leftovers of a click can look regular too, hence the first checks.
        self._since_you = min(self._since_you + 1, 1000)
        audible = clear > 0.2 and level_db > self.FAINTEST_VOICE_DB
        if audible and wanted > 0.2 and self._has_pitch(power):
            self._since_pitch = 0
            self._since_you = 0
            self._follow_voice(level_db)
        elif audible and reach is WHOLE_ROOM and self._since_you > self.PATIENCE:
            # Only a quieter voice for a while: you moved away, so open up for it.
            if self._has_pitch(power):
                self._voice_db -= self.AWAY_DB
        self._voice_db = max(-66.0, self._voice_db - reach.idle_db)

        if wanted > 0.5:
            self._hold = 12
        elif self._hold:
            self._hold -= 1
            wanted = max(wanted, self._gate)
        if pitch_only:
            # Clicks, rattles and typing only get through while you are speaking.
            start, full = self.PITCH_MEMORY
            fade = np.clip((self._since_pitch - start) / (full - start), 0.0, 1.0)
            wanted = min(wanted, 1.0 - fade * (1.0 - self.NO_PITCH_LIMIT))
        self._since_pitch = min(self._since_pitch + 1, self.PITCH_MEMORY[1])

        speed = 0.7 if wanted > self._gate else 0.2
        self._gate += speed * (wanted - self._gate)
        if self._gate > 0.6:
            self._level_voice(level_db)

    def _follow_voice(self, level_db: float) -> None:
        """Learn how loud you usually are. Quick at first, then in small steps, so
        one shout does not make your normal voice count as background."""
        self._heard += 1
        new = self._heard < 150
        if level_db > self._voice_db:
            self._voice_db += 0.5 if new else self.reach.up_db
        elif self._gate > 0.5:
            self._voice_db -= 0.0625 if new else self.reach.down_db
            if self.reach is WHOLE_ROOM:  # far quieter than usual: catch up
                self._voice_db -= 0.06 * max(0.0, self._voice_db - level_db - 19.0)

    def _level_voice(self, level_db: float) -> None:
        """Boost to a steady loudness, plus a quicker squeeze of loud words.

        The boost goes by your usual level and not by the current sound, so it
        can follow quickly without pumping up every soft syllable.
        """
        target = self.reach.target_db
        wish = np.clip(target - self._voice_db, -10.0, self.reach.max_boost_db)
        self._boost_db += 0.08 * (wish - self._boost_db)
        squeeze = -0.65 * max(0.0, level_db + self._boost_db - target - 2.0)
        self._squeeze_db += (0.5 if squeeze < self._squeeze_db else 0.1) * (
            squeeze - self._squeeze_db
        )

    def _volume(self, floor: float) -> np.ndarray:
        """Gate and level as a smooth curve over one hop."""
        total = (floor + (1.0 - floor) * self._gate**2) * 10 ** (
            (self._boost_db + self._squeeze_db) / 20
        )
        curve = np.linspace(self._gain, total, self.HOP, endpoint=False)
        self._gain = total
        return curve

    # -- one hop -------------------------------------------------------------------

    def _built_in(self, spectrum: np.ndarray, power: np.ndarray, in_charge: bool) -> np.ndarray:
        gain = self._denoise(power)
        self._tail += (
            np.fft.irfft(spectrum * gain * self._tone, self.SIZE) * self._window / 1.5
        )
        out = self._tail[: self.HOP].copy()
        self._tail = np.concatenate((self._tail[self.HOP :], np.zeros(self.HOP)))
        if in_charge:
            kept = gain * gain * power
            noise = float(np.sum(self._noise[self._voice_bins]))
            clarity_db = 10 * np.log10(float(np.sum(kept[self._voice_bins])) / noise + 1e-12)
            clear = float(np.clip((clarity_db + 3.0) / 6.0, 0.0, 1.0))
            self._open_gate(kept, self._loudness_db(kept), clear, pitch_only=True)
        return out

    def _from_helper(self, cleaned: np.ndarray, in_charge: bool) -> np.ndarray:
        out = self._equalizer(cleaned)
        self._helped_recent = np.concatenate((self._helped_recent[self.HOP :], out))
        if in_charge:
            power = np.abs(np.fft.rfft(self._helped_recent * self._window)) ** 2
            # The window reacts late to a first word, the newest 10 ms do not.
            newest_db = 20 * np.log10(float(np.sqrt(np.mean(out**2))) + 1e-6)
            level_db = max(self._loudness_db(power), newest_db)
            clear = float(np.clip((level_db + 78.0) / 6.0, 0.0, 1.0))
            self._open_gate(power, level_db, clear, pitch_only=False)
        return out

    def _clean_hop(self, hop: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(self._recent * self._window)
        power = np.abs(spectrum) ** 2
        self._learn(power)

        # The built-in method always runs along, so it can step in at any moment.
        cleaned = self._helper.process(hop) if self._helper is not None else None
        was_helped = self.helped
        self._warm = min(self._warm + 1, self.WARM_UP) if cleaned is not None else 0
        basic = self._built_in(spectrum, power, in_charge=not self.helped)
        if cleaned is None:
            if was_helped:
                # Nothing left to fade from, so glide over the step instead.
                basic += (self._last - basic[0]) * self._glide
            return basic * self._volume(self.GATE_FLOOR)
        out = self._from_helper(cleaned, in_charge=self.helped)
        if not self.helped:
            return basic * self._volume(self.GATE_FLOOR)
        if not was_helped:
            fade = np.linspace(0.0, 1.0, self.HOP)
            out = out * fade + basic * (1.0 - fade)
        self._last = out[-1]
        return out * self._volume(self.HELPED_GATE_FLOOR)

    def process(self, x: np.ndarray) -> np.ndarray:
        ready = np.concatenate([self._ready] + [self._clean_hop(hop) for hop in self._hops(x)])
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

    def __init__(self, helper=None) -> None:
        self.clean = CleanMic(helper)
        self._demon = Demon()
        self._xbox = XboxMic()
        self._radio = WalkieTalkie()
        self._lag = WifiLag()

    def process(self, x: np.ndarray, active) -> np.ndarray:
        x = self.clean.run(x, "clean" in active)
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
