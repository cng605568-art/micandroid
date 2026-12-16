"""Thread-safe ring buffer that absorbs network jitter and clock drift."""

from __future__ import annotations

import threading

import numpy as np

from .protocol import SAMPLE_RATE

CROSSFADE = 240  # 5 ms
CUSHION_STEP_MS = 10
CUSHION_MAX_MS = 20
CALM_SECONDS = 15
NUDGE = 2  # samples gained or shed per 10 ms read: about 0.4 %, not audible


class JitterBuffer:
    """Holds about `target_ms` of audio between a producer and a consumer.

    * Output stays silent until `target_ms` is queued, then plays.
    * Above `max_ms` the oldest audio is dropped back down to the target. The
      cut is crossfaded, so it does not click.
    * Every time it runs dry the target grows by 10 ms (20 ms at most), and it
      shrinks back after 15 calm seconds. Good Wi-Fi and USB stay at `target_ms`.
    * In between, reads are stretched or squeezed by a hair to follow the
      difference between the phone's and the PC's clock. That keeps the hard
      drop for real network bursts only.
    """

    def __init__(
        self,
        target_ms: float = 30,
        max_ms: float = 75,
        rate: int = SAMPLE_RATE,
        capacity_ms: float = 1000,
    ):
        self.rate = rate
        self.target = self._base = int(rate * target_ms / 1000)
        self.limit = int(rate * max_ms / 1000)
        self._size = int(rate * capacity_ms / 1000)
        self._data = np.zeros(self._size, dtype=np.float32)
        self._read = 0
        self._fill = 0
        self._lock = threading.Lock()
        self._playing = False
        self._average = float(self.target)
        self._fade_in = True
        self._calm = 0
        self.underruns = 0
        self.dropped_samples = 0

    # -- internal, lock held -------------------------------------------------

    def _peek(self, offset: int, count: int) -> np.ndarray:
        start = (self._read + offset) % self._size
        end = start + count
        if end <= self._size:
            return self._data[start:end].copy()
        return np.concatenate((self._data[start:], self._data[: end - self._size]))

    def _poke(self, offset: int, samples: np.ndarray) -> None:
        start = (self._read + offset) % self._size
        first = min(len(samples), self._size - start)
        self._data[start : start + first] = samples[:first]
        if first < len(samples):
            self._data[: len(samples) - first] = samples[first:]

    def _discard(self, count: int) -> None:
        self._read = (self._read + count) % self._size
        self._fill -= count

    def _trim(self) -> None:
        excess = self._fill - self.target
        fade = min(CROSSFADE, self.target)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        blend = self._peek(0, fade) * (1.0 - ramp) + self._peek(excess, fade) * ramp
        self._discard(excess)
        self._poke(0, blend)
        self.dropped_samples += excess
        self._average = float(self.target)

    def _grow(self) -> None:
        most = min(self._base + self._ms(CUSHION_MAX_MS), self.limit)
        self.target = min(self.target + self._ms(CUSHION_STEP_MS), max(self._base, most))
        self._calm = 0

    def _relax(self, count: int) -> None:
        self._calm += count
        if self.target > self._base and self._calm >= CALM_SECONDS * self.rate:
            self.target = max(self._base, self.target - self._ms(CUSHION_STEP_MS))
            self._calm = 0

    def _ms(self, milliseconds: float) -> int:
        return int(self.rate * milliseconds / 1000)

    # -- public --------------------------------------------------------------

    def write(self, samples: np.ndarray) -> None:
        samples = samples[-(self._size - 1) :]
        with self._lock:
            overflow = self._fill + len(samples) - self._size
            if overflow > 0:
                self._discard(overflow)
                self.dropped_samples += overflow
            self._poke(self._fill, samples)
            self._fill += len(samples)
            if self._fill > self.limit:
                self._trim()

    def read(self, count: int) -> np.ndarray:
        with self._lock:
            if not self._playing:
                if self._fill < max(self.target, count):
                    return np.zeros(count, dtype=np.float32)
                self._playing = True
                self._fade_in = True
                self._average = float(self._fill)

            self._average += 0.02 * (self._fill - self._average)
            take = count
            margin = self.target * 0.1
            if self._average > self.target + margin:
                take = count + NUDGE
            elif self._average < self.target - margin:
                take = count - NUDGE

            if self._fill < take or take < 2:
                take = count
            if self._fill < count:
                # Ran dry. Fade out what is left and wait for the target again.
                out = np.zeros(count, dtype=np.float32)
                left = self._fill
                if left:
                    out[:left] = self._peek(0, left) * np.linspace(
                        1.0, 0.0, left, dtype=np.float32
                    )
                    self._discard(left)
                self._playing = False
                self.underruns += 1
                self._grow()
                return out

            chunk = self._peek(0, take)
            self._discard(take)
            self._relax(count)

        if take != count:
            positions = np.arange(count) * (take / count)
            chunk = np.interp(positions, np.arange(take), chunk).astype(np.float32)
        if self._fade_in:
            fade = min(CROSSFADE, count)
            chunk[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            self._fade_in = False
        return chunk

    def clear(self) -> None:
        with self._lock:
            self._read = 0
            self._fill = 0
            self._playing = False
            self._calm = 0
            self.target = self._base
            self._average = float(self.target)

    @property
    def fill_ms(self) -> float:
        return self._fill * 1000.0 / self.rate


class PacketSequencer:
    """Puts numbered packets into a JitterBuffer and hides short gaps.

    Late or repeated packets are ignored. Up to `MAX_CONCEAL` lost packets in a
    row are replaced by a fading copy of the last good one, which keeps the
    timing right and is much less audible than a hole.
    """

    MAX_CONCEAL = 4

    def __init__(self, buffer: JitterBuffer):
        self.buffer = buffer
        self.received = 0
        self.lost = 0
        self._last_seq: int | None = None
        self._last: np.ndarray | None = None

    def push(self, seq: int, samples: np.ndarray) -> bool:
        if self._last_seq is not None:
            step = (seq - self._last_seq) & 0xFFFFFFFF
            if step == 0 or step > 0x7FFFFFFF:
                return False
            gap = step - 1
            if gap:
                self.lost += gap
                if gap <= self.MAX_CONCEAL and self._last is not None:
                    gain = 0.7
                    for _ in range(gap):
                        self.buffer.write(self._last * np.float32(gain))
                        gain *= 0.5
        self._last_seq = seq
        self._last = samples
        self.received += 1
        self.buffer.write(samples)
        return True

    @property
    def loss_percent(self) -> float:
        total = self.received + self.lost
        return 100.0 * self.lost / total if total else 0.0
