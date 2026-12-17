"""Runs DeepFilterNet (https://github.com/Rikorose/DeepFilterNet) in real time.

The library is an ordinary LADSPA audio plugin, called here through ctypes. It
runs on a thread of its own: if the PC stalls, the plugin waits for itself,
and the audio output must never wait with it.
"""

from __future__ import annotations

import ctypes
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .paths import bundled_dir
from .protocol import SAMPLE_RATE

log = logging.getLogger(__name__)

LIBRARY = "deep_filter_ladspa.dll" if sys.platform == "win32" else "libdeep_filter_ladspa.so"
HOP = 480

_Float = ctypes.POINTER(ctypes.c_float)
_Handle = ctypes.c_void_p


class _Descriptor(ctypes.Structure):
    """LADSPA_Descriptor from ladspa.h."""


_Descriptor._fields_ = [
    ("UniqueID", ctypes.c_ulong),
    ("Label", ctypes.c_char_p),
    ("Properties", ctypes.c_int),
    ("Name", ctypes.c_char_p),
    ("Maker", ctypes.c_char_p),
    ("Copyright", ctypes.c_char_p),
    ("PortCount", ctypes.c_ulong),
    ("PortDescriptors", ctypes.c_void_p),
    ("PortNames", ctypes.POINTER(ctypes.c_char_p)),
    ("PortRangeHints", ctypes.c_void_p),
    ("ImplementationData", ctypes.c_void_p),
    ("instantiate", ctypes.CFUNCTYPE(_Handle, ctypes.POINTER(_Descriptor), ctypes.c_ulong)),
    ("connect_port", ctypes.CFUNCTYPE(None, _Handle, ctypes.c_ulong, _Float)),
    ("activate", ctypes.CFUNCTYPE(None, _Handle)),
    ("run", ctypes.CFUNCTYPE(None, _Handle, ctypes.c_ulong)),
    ("run_adding", ctypes.c_void_p),
    ("set_run_adding_gain", ctypes.c_void_p),
    ("deactivate", ctypes.CFUNCTYPE(None, _Handle)),
    ("cleanup", ctypes.CFUNCTYPE(None, _Handle)),
]

SETTINGS = {
    "Attenuation Limit (dB)": 100.0,  # no limit
    "Min processing threshold (dB)": -15.0,  # keeps words that are nearly buried in noise
    "Max ERB processing threshold (dB)": 30.0,
    "Max DF processing threshold (dB)": 20.0,
    "Min Processing Buffer (frames)": 0.0,
    "Post Filter Beta": 0.0,
}


def library_path() -> Path:
    return bundled_dir() / "deepfilter" / LIBRARY


class Plugin:
    """The bare plugin: 480 samples in, 480 cleaned samples out, 20 ms later."""

    def __init__(self, path: Path):
        os.environ.setdefault("RUST_LOG", "off")  # it would report every loud peak
        library = ctypes.CDLL(str(path))
        find = library.ladspa_descriptor
        find.restype = ctypes.POINTER(_Descriptor)
        find.argtypes = [ctypes.c_ulong]
        pointer = find(0)
        if not pointer:
            raise OSError("no plugin in the library")
        self._plugin = pointer.contents
        names = [self._plugin.PortNames[i].decode() for i in range(self._plugin.PortCount)]
        if names[:2] != ["Audio In", "Audio Out"] or not set(names[2:]) <= set(SETTINGS):
            raise OSError(f"unexpected plugin ports: {names}")

        self._handle = self._plugin.instantiate(pointer, SAMPLE_RATE)
        if not self._handle:
            raise OSError("the plugin did not start")
        # The plugin keeps these addresses, so the arrays must live as long as it does.
        self._input = np.zeros(HOP, np.float32)
        self._output = np.zeros(HOP, np.float32)
        self._settings = np.array([SETTINGS[name] for name in names[2:]], np.float32)
        for port, address in enumerate(
            [self._input.ctypes.data, self._output.ctypes.data]
            + [self._settings[i:].ctypes.data for i in range(len(self._settings))]
        ):
            self._plugin.connect_port(self._handle, port, ctypes.cast(address, _Float))
        if self._plugin.activate:
            self._plugin.activate(self._handle)

    def run(self, block: np.ndarray) -> np.ndarray:
        self._input[:] = block
        self._plugin.run(self._handle, HOP)
        return self._output.copy()


class _Link:
    """One running plugin as the audio thread sees it."""

    def __init__(self) -> None:
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.outbox: queue.SimpleQueue = queue.SimpleQueue()
        self.waiting = 0  # blocks sent but not answered yet
        self.misses = 0


class DeepFilter:
    """Feeds the plugin from the audio thread without ever making it wait long.

    `process` gives None when there is no result in time, and the caller falls
    back to something simpler. When the PC was too busy, the plugin is replaced
    by a fresh copy after a short rest, because a late plugin stays late.
    """

    PATIENCE = 0.004  # seconds the audio thread may wait; a block lasts 0.010
    MAX_WAITING = 5  # blocks; beyond that the thread is stuck, so stop feeding it
    MAX_MISSES = 100  # in a row: one second without an answer
    MAX_EXTRA_DELAY = 2  # blocks of delay to accept before starting fresh
    MAX_RESTARTS = 40  # each one leaves a tiny idle thread behind

    def __init__(self, path: Path | None = None, make=Plugin, rest: float = 1.0):
        self._path = path or library_path()
        self._make = make
        self._rest = rest
        self._link: _Link | None = None
        self._started = False
        self.restarts = 0
        self.state = "idle" if self._path.is_file() else "missing"

    def start(self) -> None:
        """Load it in the background. Does nothing the second time."""
        if self.state == "missing" or self._started:
            return
        self._started = True
        self.state = "loading"
        threading.Thread(target=self._work, name="deepfilter", daemon=True).start()

    def _fail(self, reason: str) -> None:
        self._link = None
        self.state = "failed"
        log.warning("DeepFilterNet stopped: %s. Using the built-in noise removal.", reason)

    def _work(self) -> None:
        try:
            began = time.perf_counter()
            # The very first blocks are slow, and the plugin would stay late
            # after that. Spend them on a copy that is thrown away.
            rehearsal = self._make(self._path)
            for _ in range(8):
                rehearsal.run(np.zeros(HOP, np.float32))
            log.info("DeepFilterNet loaded in %.1f s", time.perf_counter() - began)
            rest = self._rest
            while True:
                plugin = self._make(self._path)
                self._link = link = _Link()
                self.state = "ready"
                lasted = self._serve(plugin, link)
                if self._link is not link:
                    return  # `process` gave up on it
                self._link = None
                self.state = "resting"
                self.restarts += 1
                if self.restarts > self.MAX_RESTARTS:
                    self._fail("this PC is too busy for it")
                    return
                rest = self._rest if lasted > 60 else min(60 * self._rest, rest * 2)
                log.info("DeepFilterNet fell behind. Starting it again in %.0f s.", rest)
                time.sleep(rest)
        except Exception as exc:
            log.debug("DeepFilterNet", exc_info=True)
            self._fail(str(exc) or type(exc).__name__)

    def _serve(self, plugin, link: _Link) -> float:
        """Answer blocks until the plugin is too late. Returns how long that took."""
        began = time.perf_counter()
        extra_delay = calm = 0
        while True:
            block = link.inbox.get()
            at = time.perf_counter()
            link.outbox.put(plugin.run(block))
            now = time.perf_counter()
            # The plugin adds a block of delay whenever it was late, and takes
            # one away after ten quiet seconds. Keep the same count here.
            if now - at >= HOP / SAMPLE_RATE:
                extra_delay, calm = extra_delay + 1, 0
                if extra_delay > self.MAX_EXTRA_DELAY:
                    return now - began
            else:
                calm += 1
                if calm > 1000 and extra_delay:
                    extra_delay, calm = extra_delay - 1, 0

    def process(self, block: np.ndarray) -> np.ndarray | None:
        """Clean one block of 480 samples. Called by the audio thread."""
        link = self._link
        if link is None:
            return None
        if link.waiting < self.MAX_WAITING:
            link.inbox.put(np.array(block, np.float32))
            link.waiting += 1
        deadline = time.perf_counter() + self.PATIENCE
        result = None
        while link.waiting:  # older answers are skipped, so the delay never grows
            try:
                result = link.outbox.get(timeout=max(0.0, deadline - time.perf_counter()))
            except queue.Empty:
                link.misses += 1
                if link.misses >= self.MAX_MISSES:
                    self._fail("it stopped answering")
                return None
            link.waiting -= 1
        link.misses = 0
        return result
