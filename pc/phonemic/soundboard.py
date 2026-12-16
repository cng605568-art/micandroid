"""Loads the external ./sounds folder into six soundboard slots."""

from __future__ import annotations

import logging
import re
import threading
import warnings
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import synth
from .protocol import SAMPLE_RATE, SLOTS

log = logging.getLogger(__name__)

# "3 - Bruh.wav" goes to slot 3. "2009.wav" is just a name, not slot 2.
NUMBERED = re.compile(r"^([1-9])(?!\d)[\s._-]*(.*)$")
MAX_SECONDS = 120


@dataclass(frozen=True)
class Sound:
    slot: int
    name: str
    path: Path
    samples: np.ndarray | None
    error: str = ""


def load_wav(path: Path) -> np.ndarray:
    """Read any ordinary WAV and return 48 kHz mono float32."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, data = wavfile.read(path)
    if data.size == 0:
        raise ValueError("the file has no audio in it")
    if data.ndim == 2:
        frames = data[: rate * MAX_SECONDS]
    else:
        frames = data[: rate * MAX_SECONDS, None]
    if frames.dtype == np.uint8:
        audio = (frames.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(frames.dtype, np.integer):
        audio = frames.astype(np.float32) / float(np.iinfo(frames.dtype).max)
    else:
        audio = np.nan_to_num(frames.astype(np.float32))
    mono = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        common = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // common, rate // common)
    return np.clip(mono, -1.0, 1.0).astype(np.float32)


def assign_slots(paths: list[Path]) -> dict[int, tuple[str, Path]]:
    """Numbered files take their own slot; the rest fill the gaps by name."""
    slots: dict[int, tuple[str, Path]] = {}
    others: list[tuple[str, Path]] = []
    for path in sorted(paths, key=lambda p: p.name.lower()):
        match = NUMBERED.match(path.stem)
        if match and int(match[1]) <= SLOTS and int(match[1]) not in slots:
            slots[int(match[1])] = (match[2].strip() or path.stem, path)
        else:
            others.append((path.stem, path))
    free = (slot for slot in range(1, SLOTS + 1) if slot not in slots)
    for slot, item in zip(list(free), others):
        slots[slot] = item
    return slots


def create_default_sounds(folder: Path) -> None:
    for name, make in (("1 - Air horn", synth.air_horn), ("2 - Bass boom", synth.bass_boom)):
        pcm = (make() * 32767).astype("<i2")
        wavfile.write(folder / f"{name}.wav", SAMPLE_RATE, pcm)


class Soundboard:
    def __init__(self, folder: Path):
        self.folder = folder
        self.sounds: dict[int, Sound] = {}
        self._cache: dict[Path, tuple[tuple, np.ndarray | None, str]] = {}
        self._signature: tuple | None = None
        self._lock = threading.Lock()

    def prepare(self, create_defaults: bool) -> bool:
        """Make the folder, with two starter sounds if asked. True if created."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            if create_defaults and not self._files():
                create_default_sounds(self.folder)
                return True
        except OSError as exc:
            log.warning("Could not prepare %s: %s", self.folder, exc)
        return False

    def _files(self) -> list[Path]:
        try:
            return [p for p in self.folder.iterdir() if p.suffix.lower() == ".wav"]
        except OSError:
            return []

    def refresh(self) -> bool:
        """Reload whatever changed on disk. Returns True if anything did."""
        with self._lock:
            stamps = {}
            for path in self._files():
                try:
                    stat = path.stat()
                except OSError:
                    continue
                stamps[path] = (stat.st_mtime_ns, stat.st_size)
            signature = tuple(sorted((str(p), s) for p, s in stamps.items()))
            if signature == self._signature:
                return False

            sounds = {}
            cache = {}
            for slot, (name, path) in assign_slots(list(stamps)).items():
                cached = self._cache.get(path)
                if cached is None or cached[0] != stamps[path]:
                    try:
                        cached = (stamps[path], load_wav(path), "")
                    except Exception as exc:  # any broken file must not stop the app
                        log.warning("Could not load %s: %s", path, exc)
                        cached = (stamps[path], None, str(exc) or type(exc).__name__)
                cache[path] = cached
                sounds[slot] = Sound(slot, name, path, cached[1], cached[2])
            self._cache = cache
            self.sounds = sounds
            self._signature = signature
            return True

    def describe(self) -> list[dict]:
        """What the phone needs to label its six buttons."""
        sounds = self.sounds
        return [
            {
                "slot": slot,
                "name": sounds[slot].name if slot in sounds else "",
                "ready": slot in sounds and sounds[slot].samples is not None,
            }
            for slot in range(1, SLOTS + 1)
        ]
