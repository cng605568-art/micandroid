"""Network side: control channel, UDP audio, and TCP audio for USB mode."""

from __future__ import annotations

import json
import logging
import secrets
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .controller import Controller
from .jitter import JitterBuffer, PacketSequencer
from .protocol import (
    AUDIO_PORT,
    CONTROL_PORT,
    MAX_PACKET,
    PROTOCOL_VERSION,
    SLOTS,
    SWITCHES,
    parse_packet,
)

log = logging.getLogger(__name__)

IDLE_TIMEOUT = 4.0  # the phone pings every second
MAX_LINE = 4096


def local_addresses() -> list[str]:
    """This PC's IPv4 addresses, the one used for the local network first."""
    found: list[str] = []
    # Connecting a UDP socket sends nothing. It only asks which route is used.
    for probe in ("192.168.1.1", "8.8.8.8"):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect((probe, 9))
                found.append(s.getsockname()[0])
            except OSError:
                pass
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    usable = [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254.", "0."))]

    def rank(address: str) -> int:
        if address.startswith("192.168."):
            # VirtualBox and VMware host-only networks usually end in .1
            return 1 if address.endswith(".1") else 0
        if address.startswith("10."):
            return 2
        return 3

    default = usable[0] if usable else None
    return sorted(usable, key=lambda a: (rank(a), a != default))


def _listen(kind: int, host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, kind)
    try:
        if sys.platform == "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif kind == socket.SOCK_STREAM:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        if kind == socket.SOCK_STREAM:
            s.listen(4)
    except OSError:
        s.close()
        raise
    return s


@dataclass
class Status:
    connected: bool = False
    device: str = ""
    address: str = ""
    via_usb: bool = False


class Session:
    def __init__(self, sock: socket.socket, address: str, buffer: JitterBuffer):
        self.sock = sock
        self.address = address
        self.id = secrets.randbits(32)
        self.sequencer = PacketSequencer(buffer)
        self.device = "Phone"
        self.acknowledged = 0
        self.last_audio = 0.0
        self._send_lock = threading.Lock()

    @property
    def via_usb(self) -> bool:
        return self.address.startswith("127.")

    def send(self, build: Callable[[], dict]) -> None:
        """Build and send under one lock, so an older state never goes out last."""
        with self._send_lock:
            data = json.dumps(build(), separators=(",", ":")).encode() + b"\n"
            self.sock.sendall(data)

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class PhoneServer:
    """Serves one phone at a time."""

    def __init__(
        self,
        controller: Controller,
        audio_port: int = AUDIO_PORT,
        control_port: int = CONTROL_PORT,
    ):
        self.controller = controller
        self.audio_port = audio_port
        self.control_port = control_port
        self.error = ""
        self._session: Session | None = None
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []
        self._running = False
        controller.subscribe(self._push_state)

    # -- lifecycle ---------------------------------------------------------------

    def start(self) -> None:
        """Open the ports. On failure `error` is set, and start() can be called again.

        Windows lends ports above 49152 to any program, so a port can be taken
        for a moment without this app being open twice.
        """
        self.error = ""
        jobs = (
            (socket.SOCK_STREAM, "0.0.0.0", self.control_port, self._accept_control),
            (socket.SOCK_DGRAM, "0.0.0.0", self.audio_port, self._receive_udp),
            # `adb reverse` can only carry TCP and always arrives from this PC.
            (socket.SOCK_STREAM, "127.0.0.1", self.audio_port, self._accept_usb_audio),
        )
        self._running = True
        opened = []
        for kind, host, port, job in jobs:
            try:
                opened.append((_listen(kind, host, port), job))
            except OSError as exc:
                log.error("Port %d: %s", port, exc)
                if isinstance(exc, PermissionError):
                    # WinError 10013: Hyper-V, WSL or Docker reserved a block of ports.
                    self.error = f"Windows has reserved port {port}. Restart the PC."
                else:
                    self.error = f"Port {port} is already in use. Is this app open twice?"
                for sock, _ in opened:
                    sock.close()
                self._running = False
                return
        self._sockets = [sock for sock, _ in opened]
        for sock, job in opened:
            threading.Thread(target=job, args=(sock,), name=job.__name__, daemon=True).start()

    def stop(self) -> None:
        self._running = False
        for sock in self._sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)  # wakes a thread blocked on it
            except OSError:
                pass
            sock.close()
        session = self._session
        if session is not None:
            session.close()

    # -- info for the window -------------------------------------------------------

    @property
    def status(self) -> Status:
        session = self._session
        if session is None:
            return Status()
        return Status(True, session.device, session.address, session.via_usb)

    @property
    def loss_percent(self) -> float:
        session = self._session
        return session.sequencer.loss_percent if session else 0.0

    @property
    def receiving(self) -> bool:
        session = self._session
        return session is not None and time.monotonic() - session.last_audio < 0.5

    # -- control channel -----------------------------------------------------------

    def _accept_control(self, listener: socket.socket) -> None:
        while self._running:
            try:
                sock, (address, _port) = listener.accept()
            except OSError:
                if self._running:
                    time.sleep(0.2)
                    continue
                return
            threading.Thread(
                target=self._serve_phone, args=(sock, address), name="phone", daemon=True
            ).start()

    def _claim(self, session: Session) -> bool:
        """Take the single phone slot. The same address may replace itself."""
        with self._lock:
            current = self._session
            if current is not None and current.address != session.address:
                return False
            self._session = session
        if current is not None:
            current.close()
            self.controller.set("radio", False)
        self.controller.mixer.mic.clear()
        return True

    def _serve_phone(self, sock: socket.socket, address: str) -> None:
        session = Session(sock, address, self.controller.mixer.mic)
        claimed = False
        try:
            sock.settimeout(IDLE_TIMEOUT)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for message in self._messages(sock):
                if claimed:
                    self._handle(session, message)
                    continue
                if message.get("type") != "hello":
                    return
                if message.get("version") != PROTOCOL_VERSION:
                    session.send(lambda: {"type": "error", "reason": "version"})
                    return
                session.device = str(message.get("device") or "Phone")[:40]
                claimed = self._claim(session)
                if not claimed:
                    session.send(lambda: {"type": "error", "reason": "busy"})
                    return
                # Muting is fail-safe: a phone that is muted keeps the PC muted.
                if message.get("mute") is True:
                    self.controller.set("mute", True)
                log.info("%s connected from %s", session.device, address)
                session.send(
                    lambda: {"type": "welcome", "session": session.id, **self._state(session)}
                )
        except (OSError, ValueError) as exc:
            log.info("Connection from %s ended: %s", address, exc)
        finally:
            session.close()
            if claimed:
                self._release(session)

    def _release(self, session: Session) -> None:
        with self._lock:
            if self._session is not session:
                return
            self._session = None
        self.controller.mixer.mic.clear()
        # A held talk button must not stay stuck when the phone disappears.
        self.controller.set("radio", False)

    def _messages(self, sock: socket.socket):
        pending = b""
        while True:
            data = sock.recv(4096)
            if not data:
                return
            pending += data
            *lines, pending = pending.split(b"\n")
            if len(pending) > MAX_LINE:
                raise ValueError("message too long")
            for line in lines:
                if line.strip():
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError("message is not an object")
                    yield message

    def _handle(self, session: Session, message: dict) -> None:
        kind = message.get("type")
        if kind == "ping":
            session.send(lambda: {"type": "pong", "t": message.get("t", 0)})
        elif kind == "set":
            name, on = message.get("name"), message.get("on")
            number = message.get("id")
            if isinstance(number, int):
                session.acknowledged = number
            if name in SWITCHES and isinstance(on, bool):
                if self.controller.switches()[name] == on:
                    self._push_state()  # still confirm it
                else:
                    self.controller.set(name, on)
        elif kind == "play":
            slot = message.get("slot")
            if isinstance(slot, int) and 1 <= slot <= SLOTS:
                self.controller.play(slot)
        elif kind == "stop":
            self.controller.stop_sounds()

    def _state(self, session: Session) -> dict:
        return {
            "switches": self.controller.switches(),
            "sounds": self.controller.board.describe(),
            "ack": session.acknowledged,
        }

    def _push_state(self) -> None:
        session = self._session
        if session is None:
            return
        try:
            session.send(lambda: {"type": "state", **self._state(session)})
        except OSError:
            session.close()

    # -- audio -----------------------------------------------------------------------

    def _accept_audio(self, data: bytes) -> None:
        packet = parse_packet(data)
        session = self._session
        if packet is None or session is None or packet[0] != session.id:
            return
        session.last_audio = time.monotonic()
        session.sequencer.push(packet[1], packet[2])

    def _receive_udp(self, sock: socket.socket) -> None:
        while self._running:
            try:
                data = sock.recv(MAX_PACKET + 1)
            except OSError as exc:
                # Windows reports a closed remote port or an oversized packet here.
                if not self._running:
                    return
                log.debug("UDP receive: %s", exc)
                time.sleep(0.005)
                continue
            self._accept_audio(data)

    def _accept_usb_audio(self, listener: socket.socket) -> None:
        while self._running:
            try:
                sock, _ = listener.accept()
            except OSError:
                if self._running:
                    time.sleep(0.2)
                    continue
                return
            threading.Thread(
                target=self._receive_usb_audio, args=(sock,), name="usb-audio", daemon=True
            ).start()

    def _receive_usb_audio(self, sock: socket.socket) -> None:
        """Each packet is the UDP packet with its length (uint16) in front."""
        with sock, sock.makefile("rb") as stream:
            sock.settimeout(IDLE_TIMEOUT)
            try:
                while self._running:
                    head = stream.read(2)
                    if len(head) < 2:
                        return
                    (size,) = struct.unpack(">H", head)
                    if size > MAX_PACKET:
                        return
                    data = stream.read(size)
                    if len(data) < size:
                        return
                    self._accept_audio(data)
            except OSError as exc:
                log.info("USB audio ended: %s", exc)
