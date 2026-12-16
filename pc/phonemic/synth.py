"""Generated sounds: two starter memes, the radio squelch and a test voice."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from .protocol import SAMPLE_RATE as SR


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(SR * seconds)) / SR


def _saw(frequency: np.ndarray) -> np.ndarray:
    """Band-limited enough for this: a saw from a phase ramp, corner smoothed."""
    step = frequency / SR
    phase = np.cumsum(step) % 1.0
    wave = 2.0 * phase - 1.0
    near_start = phase < step
    t = phase[near_start] / step[near_start]
    wave[near_start] -= 2 * t - t * t - 1
    near_end = phase > 1 - step
    t = (phase[near_end] - 1) / step[near_end]
    wave[near_end] -= t * t + 2 * t + 1
    return wave


def _normal(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    return (x / max(1e-9, float(np.max(np.abs(x)))) * peak).astype(np.float32)


def air_horn() -> np.ndarray:
    """Three short blasts and one long one."""
    pieces = []
    for length, gap in ((0.13, 0.05), (0.13, 0.05), (0.13, 0.05), (0.85, 0.0)):
        t = _time(length)
        bend = 1.0 - 0.05 * np.exp(-t / 0.02)
        if length > 0.5:
            bend *= 1.0 - 0.10 * np.clip((t - 0.55) / 0.3, 0, 1) ** 2
        tone = sum(
            _saw(np.full_like(t, 466.2) * ratio * bend) for ratio in (1.0, 1.007, 1.19, 1.5)
        )
        envelope = np.minimum(1.0, t / 0.008) * np.minimum(1.0, (length - t) / 0.02)
        pieces += [np.tanh(tone * 0.9) * envelope, np.zeros(int(SR * gap))]
    sos = butter(2, (350, 7000), btype="bandpass", fs=SR, output="sos")
    return _normal(sosfilt(sos, np.concatenate(pieces)))


def bass_boom() -> np.ndarray:
    """A deep dramatic hit with a long tail."""
    t = _time(1.9)
    pitch = 44 + 95 * np.exp(-t / 0.045)
    body = np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / 0.55)
    noise = np.random.default_rng(7).standard_normal(len(t))
    thud = sosfilt(butter(2, 700, fs=SR, output="sos"), noise) * np.exp(-t / 0.05)
    boom = np.tanh(body * 2.6 + thud * 1.4)
    for delay, gain in ((0.061, 0.34), (0.113, 0.24), (0.187, 0.17), (0.293, 0.11)):
        shift = int(SR * delay)
        boom[shift:] += gain * boom[:-shift]
    return _normal(boom * np.minimum(1.0, (1.9 - t) / 0.2))


def squelch() -> np.ndarray:
    """The "kssht" of a radio when the talk button is released."""
    t = _time(0.23)
    noise = np.random.default_rng(3).standard_normal(len(t))
    burst = sosfilt(butter(3, (700, 3000), btype="bandpass", fs=SR, output="sos"), noise)
    burst *= np.minimum(1.0, t / 0.003) * np.where(t < 0.13, 1.0, np.exp(-(t - 0.13) / 0.018))
    tone = np.sin(2 * np.pi * 1320 * t) * np.exp(-t / 0.03)
    return _normal(np.tanh(burst * 2.2) + 0.5 * tone, 0.42)


def test_voice() -> np.ndarray:
    """A robot saying five vowels, for trying effects with no phone connected."""
    vowels = (
        (730, 1090, 2440),
        (530, 1840, 2480),
        (300, 2250, 3000),
        (570, 840, 2410),
        (320, 870, 2240),
    )
    pieces = []
    for number, formants in enumerate(vowels):
        t = _time(0.42)
        pitch = 128 + 14 * np.sin(2 * np.pi * (0.8 * t + number * 0.21)) - 18 * t
        source = _saw(pitch) + 0.02 * np.random.default_rng(number).standard_normal(len(t))
        voice = np.zeros_like(t)
        for centre, width, gain in zip(formants, (90, 110, 170), (1.0, 0.6, 0.3)):
            r = np.exp(-np.pi * width / SR)
            a = (1.0, -2 * r * np.cos(2 * np.pi * centre / SR), r * r)
            voice += gain * lfilter((1 - r,), a, source)
        voice *= np.minimum(1.0, t / 0.03) * np.minimum(1.0, (0.42 - t) / 0.06)
        pieces += [voice / np.max(np.abs(voice)), np.zeros(int(SR * 0.05))]
    return _normal(np.concatenate(pieces), 0.5)
