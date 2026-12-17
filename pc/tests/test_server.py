import socket
import time

import numpy as np
import pytest
from fake_phone import FakePhone

from phonemic.config import Config
from phonemic.controller import Controller
from phonemic.engine import Mixer
from phonemic.server import PhoneServer
from phonemic.soundboard import Soundboard


def free_port() -> int:
    """A port that is free for both TCP and UDP."""
    while True:
        with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
            tcp.bind(("0.0.0.0", 0))
            port = tcp.getsockname()[1]
            try:
                udp.bind(("0.0.0.0", port))
            except OSError:
                continue
            return port


def eventually(check, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("did not happen in time")


@pytest.fixture
def server(tmp_path):
    controller = Controller(
        Config(tmp_path / "config.json"), Mixer(), Soundboard(tmp_path / "sounds")
    )
    controller.start()
    server = PhoneServer(controller, audio_port=free_port(), control_port=free_port())
    server.start()
    assert not server.error
    yield server
    server.stop()
    controller.stop()


def connect(server, **options) -> FakePhone:
    return FakePhone(control_port=server.control_port, audio_port=server.audio_port, **options)


def test_welcome_lists_sounds_and_switches(server):
    phone = connect(server)
    assert phone.welcome["type"] == "welcome"
    assert [s["name"] for s in phone.welcome["sounds"]][:3] == ["Air horn", "Bass boom", ""]
    assert phone.welcome["switches"].keys() == {"clean", "xbox", "demon", "lag", "radio", "mute"}
    assert not any(phone.welcome["switches"].values())
    assert server.status.device == "Test phone"


def test_switches_sync_both_ways(server):
    phone = connect(server)
    phone.send(type="set", id=1, name="demon", on=True)
    eventually(lambda: phone.state.get("ack") == 1 and phone.state["switches"]["demon"])
    assert "demon" in server.controller.mixer.active
    server.controller.set("lag", True)
    eventually(lambda: phone.state["switches"]["lag"])


def test_clean_mic_is_remembered(server):
    phone = connect(server)
    phone.send(type="set", id=1, name="clean", on=True)
    # The phone is told only after the setting is on disk.
    eventually(lambda: phone.state.get("ack") == 1 and phone.state["switches"]["clean"])
    old = server.controller
    again = Controller(Config(old.config.path), Mixer(), old.board)
    assert again.switches()["clean"] and "clean" in again.mixer.active


def test_repeated_switch_is_still_acknowledged(server):
    phone = connect(server)
    phone.send(type="set", id=5, name="xbox", on=False)
    eventually(lambda: phone.state.get("ack") == 5)


def test_radio_release_plays_squelch(server):
    phone = connect(server)
    phone.send(type="set", id=1, name="radio", on=True)
    eventually(lambda: "radio" in server.controller.mixer.active)
    assert server.controller.mixer.playing == set()
    phone.send(type="set", id=2, name="radio", on=False)
    eventually(lambda: server.controller.mixer.playing == {"squelch"})


def test_sound_button(server):
    phone = connect(server)
    phone.send(type="play", slot=2)
    eventually(lambda: server.controller.mixer.playing == {2})
    phone.send(type="set", id=1, name="mute", on=True)
    eventually(lambda: server.controller.mixer.playing == set())
    phone.send(type="play", slot=1)
    phone.send(type="ping", t=9)
    phone.wait(lambda m: m["type"] == "pong" and m["t"] == 9)
    assert server.controller.mixer.playing == set()


@pytest.mark.parametrize("usb", [False, True])
def test_audio_arrives(server, usb):
    phone = connect(server, usb=usb)
    for _ in range(5):
        phone.audio(np.full(480, 0.25))
    mic = server.controller.mixer.mic
    eventually(lambda: mic.fill_ms >= 50)
    assert mic.read(480)[-1] == pytest.approx(0.25, abs=0.001)
    assert server.receiving and server.loss_percent == 0


def test_audio_with_the_wrong_session_is_ignored(server):
    phone = connect(server)
    phone.session ^= 1
    phone.audio(np.ones(480))
    time.sleep(0.1)
    assert server.controller.mixer.mic.fill_ms == 0


def test_losing_the_phone_releases_the_radio(server):
    phone = connect(server)
    phone.send(type="set", id=1, name="radio", on=True)
    eventually(lambda: "radio" in server.controller.mixer.active)
    phone.close()
    eventually(lambda: not server.status.connected)
    eventually(lambda: "radio" not in server.controller.mixer.active)


def test_reconnect_replaces_the_old_session_and_keeps_mute(server):
    connect(server)
    again = connect(server, mute=True)
    assert again.welcome["switches"]["mute"] is True
    again.send(type="ping", t=1)
    again.wait(lambda m: m["type"] == "pong")
    assert server.status.connected


def test_second_phone_is_told_the_pc_is_busy(server):
    connect(server)
    server._session.address = "192.168.1.50"
    other = connect(server)
    assert other.welcome == {"type": "error", "reason": "busy"}


@pytest.mark.parametrize("junk", [b"GET / HTTP/1.1\r\n\r\n", b"[]\n", b"\xff\n", b"a" * 9000])
def test_junk_connections_do_no_harm(server, junk):
    with socket.create_connection(("127.0.0.1", server.control_port)) as s:
        s.sendall(junk)
        s.settimeout(3)
        try:
            assert s.recv(100) == b""
        except ConnectionResetError:
            pass
    assert not server.status.connected
    assert connect(server).welcome["type"] == "welcome"


def test_port_in_use_is_explained(server):
    second = PhoneServer(server.controller, server.audio_port, server.control_port)
    second.start()
    assert "already in use" in second.error
    server.stop()

    def retry():
        second.start()
        return not second.error

    eventually(retry)
    assert connect(second).welcome["type"] == "welcome"
    second.stop()


def test_reserved_port_is_explained(server, monkeypatch):
    def refuse(*_):
        raise PermissionError(10013, "forbidden")

    monkeypatch.setattr("phonemic.server._listen", refuse)
    blocked = PhoneServer(server.controller, 50005, 50006)
    blocked.start()
    assert blocked.error.startswith("Windows has reserved port")


def test_config_survives_a_restart_and_bad_files(tmp_path):
    path = tmp_path / "config.json"
    Config(path).set("output_device", "CABLE Input (VB-Audio Virtual Cable)")
    assert Config(path)["output_device"].startswith("CABLE Input")
    path.write_text('{"mic_gain_db": "loud", "output_device": 3')
    assert Config(path)["mic_gain_db"] == 0.0
    path.write_text('{"mic_gain_db": "loud", "sound_gain_db": -3}')
    assert Config(path)["mic_gain_db"] == 0.0
    assert Config(path)["sound_gain_db"] == -3.0
