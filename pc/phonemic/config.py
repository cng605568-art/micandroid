"""Settings saved to config.json beside the app."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    "output_device": "",
    "monitor_device": "",
    "monitor_voice": False,
    "clean_mic": False,
    "close_only": False,
    "mic_gain_db": 0.0,
    "sound_gain_db": -6.0,
    "default_sounds_created": False,
}


class Config:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()  # the phone can change settings too
        self._data = dict(DEFAULTS)
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("Ignoring unreadable %s: %s", path, exc)
            return
        if isinstance(loaded, dict):
            for key, default in DEFAULTS.items():
                value = loaded.get(key, default)
                if isinstance(default, bool):
                    ok = isinstance(value, bool)
                elif isinstance(default, float):
                    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
                else:
                    ok = isinstance(value, type(default))
                if ok:
                    self._data[key] = float(value) if isinstance(default, float) else value

    def __getitem__(self, key: str):
        return self._data[key]

    def set(self, key: str, value) -> None:
        if key not in DEFAULTS:
            raise KeyError(key)
        if self._data[key] == value:
            return
        self._data[key] = value
        self.save()

    def save(self) -> None:
        """Write through a temporary file so a crash cannot leave half a config."""
        temp = self.path.with_suffix(".json.tmp")
        with self._lock:
            try:
                temp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
                os.replace(temp, self.path)
            except OSError as exc:
                log.warning("Could not save %s: %s", self.path, exc)
