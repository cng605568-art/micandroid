"""Speaks the Android app's protocol, for tests and for trying the PC app alone.

    python tests/fake_phone.py 127.0.0.1 --seconds 20 [--usb]
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonemic.protocol import (  # noqa: E402
    AUDIO_PORT,
    CONTROL_PORT,
    FRAME_SAMPLES,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    build_packet,
)


class FakePhone:
    def __init__(
        self,
        host: str = "127.0.0.1",
        control_port: int = CONTROL_PORT,
        audio_port: int = AUDIO_PORT,
        usb: bool = False,
        mute: bool = False,
        device: str = "Test phone",
    ):
        self.messages: list[dict] = []
        self.state: dict = {}
        self._new = threading.Condition()
        self._seq = 0
        self.control = socket.create_connection((host, control_port), timeout=3)
        self.send(type="hello", version=PROTOCOL_VERSION, device=device, mute=mute)
        threading.Thread(target=self._read, daemon=True).start()
        self.welcome = self.wait(lambda m: m["type"] in ("welcome", "error"))
        self.session = self.welcome.get("session", 0)
        if usb:
            self._audio = socket.create_connection((host, audio_port), timeout=3)
            self._emit = lambda p: self._audio.sendall(struct.pack(">H", len(p)) + p)
        else:
            self._audio = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._emit = lambda p: self._audio.sendto(p, (host, audio_port))

    def send(self, **message) -> None:
        self.control.sendall(json.dumps(message).encode() + b"\n")

    def _read(self) -> None:
        try:
            for line in self.control.makefile("rb"):
                message = json.loads(line)
                with self._new:
                    self.messages.append(message)
                    if "switches" in message:
                        self.state = message
                    self._new.notify_all()
        except (OSError, ValueError):
            pass

    def wait(self, matches, timeout: float = 3) -> dict:
        deadline = time.monotonic() + timeout
        with self._new:
            while True:
                for message in self.messages:
                    if matches(message):
                        return message
                left = deadline - time.monotonic()
                if left <= 0 or not self._new.wait(left):
                    raise TimeoutError(f"no matching message in {self.messages}")

    def audio(self, samples: np.ndarray, skip: int = 0) -> None:
        self._seq += skip
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        self._emit(build_packet(self.session, self._seq, pcm))
        self._seq += 1

    def close(self) -> None:
        self.control.shutdown(socket.SHUT_RDWR)
        self.control.close()
        self._audio.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("host", nargs="?", default="127.0.0.1")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--usb", action="store_true")
    options = parser.parse_args()

    from phonemic.synth import test_voice

    phone = FakePhone(options.host, usb=options.usb)
    print(phone.welcome)
    voice = np.tile(test_voice(), int(options.seconds / 2) + 1)
    start = time.perf_counter()
    for number in range(int(options.seconds * SAMPLE_RATE / FRAME_SAMPLES)):
        phone.audio(voice[number * FRAME_SAMPLES : (number + 1) * FRAME_SAMPLES])
        if number % 100 == 0:
            phone.send(type="ping", t=number)
        time.sleep(max(0.0, start + (number + 1) * 0.01 - time.perf_counter()))
    phone.close()


if __name__ == "__main__":
    main()
