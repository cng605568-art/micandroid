"""Wire format shared with the Android app (see docs in the repo README).

Control channel (TCP 50006): one JSON object per line, UTF-8.
Audio (UDP 50005, or TCP 50005 over USB): 12-byte header, then 16-bit
little-endian mono PCM at 48 kHz.
"""

from __future__ import annotations

import struct

import numpy as np

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 480  # 10 ms
AUDIO_PORT = 50005
CONTROL_PORT = 50006
PROTOCOL_VERSION = 1

# magic "PM", version, flags, session id, sequence number (all big-endian)
HEADER = struct.Struct(">2sBBII")
MAGIC = b"PM"
MAX_SAMPLES = 1920  # 40 ms, far above what the app sends
MAX_PACKET = HEADER.size + MAX_SAMPLES * 2

EFFECTS = ("clean", "xbox", "demon", "lag", "radio")
SWITCHES = EFFECTS + ("mute",)
SLOTS = 6


def build_packet(session: int, seq: int, pcm: bytes) -> bytes:
    return HEADER.pack(MAGIC, PROTOCOL_VERSION, 0, session, seq & 0xFFFFFFFF) + pcm


def parse_packet(data: bytes) -> tuple[int, int, np.ndarray] | None:
    """Return (session, seq, float32 samples), or None if this is not our packet."""
    size = len(data) - HEADER.size
    if size <= 0 or size % 2 or size > MAX_SAMPLES * 2:
        return None
    magic, version, _flags, session, seq = HEADER.unpack_from(data)
    if magic != MAGIC or version != PROTOCOL_VERSION:
        return None
    pcm = np.frombuffer(data, dtype="<i2", offset=HEADER.size)
    return session, seq, pcm.astype(np.float32) / 32768.0
