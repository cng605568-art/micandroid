"""Real-time voice effects.

Every effect processes float32 mono blocks of any length, keeps its state
between blocks, and is switched on and off with a one-block crossfade so
toggling never clicks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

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
    """All effects in a fixed order: pitch, headset, radio, then the bad network."""

    def __init__(self) -> None:
        self._demon = Demon()
        self._xbox = XboxMic()
        self._radio = WalkieTalkie()
        self._lag = WifiLag()

    def process(self, x: np.ndarray, active) -> np.ndarray:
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
