"""Single source of truth for switches and sounds.

The window, the phone and the audio engine all go through here, so a toggle on
one side always shows up on the other.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from .config import Config
from .engine import Mixer
from .protocol import EFFECTS, SWITCHES
from .soundboard import Soundboard

log = logging.getLogger(__name__)


class Controller:
    def __init__(self, config: Config, mixer: Mixer, board: Soundboard):
        self.config = config
        self.mixer = mixer
        self.board = board
        self._switches = dict.fromkeys(SWITCHES, False)
        self._switches["clean"] = config["clean_mic"]
        mixer.set_active(self._active())
        self._lock = threading.RLock()
        self._listeners: list[Callable[[], None]] = []
        self._stop = threading.Event()

    def start(self) -> None:
        first_time = not self.config["default_sounds_created"]
        self.board.prepare(create_defaults=first_time)
        if first_time:
            self.config.set("default_sounds_created", True)
        self.board.refresh()
        threading.Thread(target=self._watch_sounds, name="sounds", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _watch_sounds(self) -> None:
        while not self._stop.wait(1.5):
            try:
                if self.board.refresh():
                    self._notify()
            except Exception:
                log.exception("Checking the sounds folder failed")

    # -- state -------------------------------------------------------------------

    def subscribe(self, listener: Callable[[], None]) -> None:
        """`listener` is called, on any thread, after every change."""
        self._listeners.append(listener)

    def _notify(self) -> None:
        for listener in list(self._listeners):
            listener()

    def switches(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._switches)

    def _active(self) -> frozenset[str]:
        return frozenset(effect for effect in EFFECTS if self._switches[effect])

    def set(self, name: str, on: bool) -> None:
        if name not in SWITCHES:
            log.warning("Unknown switch %r", name)
            return
        with self._lock:
            was = self._switches[name]
            if was == on:
                return
            self._switches[name] = on
            self.mixer.set_active(self._active())
            self.mixer.muted = self._switches["mute"]
            muted = self._switches["mute"]
        if name == "radio" and not on and not muted:
            self.mixer.play_squelch()
        if name == "clean":
            self.config.set("clean_mic", on)  # a setting, unlike the troll effects
        if name == "mute" and on:
            self.mixer.stop_sounds()
        self._notify()

    def toggle(self, name: str) -> None:
        self.set(name, not self.switches()[name])

    def play(self, slot: int) -> None:
        sound = self.board.sounds.get(slot)
        if sound is None or sound.samples is None or self.switches()["mute"]:
            return
        self.mixer.play(slot, sound.samples)

    def stop_sounds(self) -> None:
        self.mixer.stop_sounds()
