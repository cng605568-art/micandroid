import threading
import time

import numpy as np
import pytest
from test_audio import LAST_PAUSE, SR, _last_voice, _level, _voice_with_pauses, blocks

from phonemic import deepfilter
from phonemic.deepfilter import DeepFilter
from phonemic.dsp import CleanMic

BLOCK = np.full(480, 0.25, np.float32)


@pytest.fixture
def library(tmp_path):
    path = tmp_path / "library"
    path.write_bytes(b"")
    return path


class Halver:
    """Stands in for the plugin. `trouble` can make single runs misbehave."""

    made = 0

    def __init__(self, _path, trouble=None):
        type(self).made += 1
        self.trouble = trouble
        self.runs = 0

    def run(self, block):
        self.runs += 1
        if self.trouble:
            self.trouble(self)
        return block * 0.5


def wait_for(helper, state, timeout=5):
    deadline = time.monotonic() + timeout
    while helper.state != state:
        assert time.monotonic() < deadline, f"still {helper.state}, expected {state}"
        time.sleep(0.005)


def test_without_the_library_it_stays_out_of_the_way(tmp_path):
    helper = DeepFilter(tmp_path / "nothing")
    helper.start()
    assert helper.state == "missing"
    assert helper.process(BLOCK) is None


def test_answers_every_block(library):
    helper = DeepFilter(library, make=Halver)
    assert helper.process(BLOCK) is None
    helper.start()
    wait_for(helper, "ready")
    answers = [helper.process(BLOCK) for _ in range(50)]
    assert sum(a is not None for a in answers) > 40
    assert all(np.allclose(a, 0.125) for a in answers if a is not None)


def test_a_broken_library_is_not_fatal(library):
    def broken(_path):
        raise OSError("not a library")

    helper = DeepFilter(library, make=broken)
    helper.start()
    wait_for(helper, "failed")
    assert helper.process(BLOCK) is None


def test_a_late_plugin_is_replaced_by_a_fresh_one(library):
    busy = threading.Event()

    def stall(_plugin):
        if busy.is_set():
            time.sleep(0.02)

    helper = DeepFilter(library, make=lambda p: Halver(p, stall), rest=0.01)
    helper.start()
    wait_for(helper, "ready")
    busy.set()
    slowest = 0.0
    while helper.restarts == 0:
        began = time.perf_counter()
        helper.process(BLOCK)
        slowest = max(slowest, time.perf_counter() - began)
        time.sleep(0.005)
    assert slowest < 0.05
    busy.clear()
    wait_for(helper, "ready")
    assert any(helper.process(BLOCK) is not None for _ in range(50))


def test_answers_never_fall_behind(library):
    """After one slow block, the next answer must be for the newest input."""
    helper = DeepFilter(
        library, make=lambda p: Halver(p, lambda s: time.sleep(0.009 if s.runs == 5 else 0))
    )
    helper.start()
    wait_for(helper, "ready")
    for number in range(1, 40):
        answer = helper.process(np.full(480, number, np.float32))
        if answer is not None:
            assert answer[0] == number / 2
        time.sleep(0.01)


def test_a_hanging_plugin_is_set_aside_until_it_answers(library):
    forever = threading.Event()

    def hang(plugin):
        if plugin.runs > 10:
            forever.wait()

    helper = DeepFilter(library, make=lambda p: Halver(p, hang), rest=0.01)
    helper.start()
    wait_for(helper, "ready")
    for _ in range(helper.MAX_MISSES + 20):
        helper.process(BLOCK)
    assert helper.state == "resting"
    assert helper.process(BLOCK) is None
    forever.set()
    wait_for(helper, "ready")
    assert any(helper.process(BLOCK) is not None for _ in range(50))


class Switchable:
    """A helper with a perfect 20 ms delay that can be switched off."""

    def __init__(self):
        self.past = [np.zeros(480, np.float32)] * 2
        self.on = True

    def process(self, block):
        self.past.append(block)
        answer = self.past.pop(0)
        return answer if self.on else None


def test_handing_over_is_seamless():
    helper = Switchable()
    clean = CleanMic(helper)
    plain = CleanMic(helper)
    voice = _voice_with_pauses()
    out = []
    charge = []
    for number, block in enumerate(blocks(voice)):
        helper.on = number % 120 < 80
        out.append(clean.run(block, True))
        charge.append(clean.helped)
    assert 0.3 < np.mean(charge) < 0.7
    out = np.concatenate(out)
    helper.on = False
    alone = np.concatenate([plain.run(b, True) for b in blocks(voice)])
    largest = np.max(np.abs(np.diff(alone)))
    assert np.max(np.abs(np.diff(out))) < 2 * largest
    assert _level(_last_voice(out)) == pytest.approx(_level(_last_voice(alone)), abs=4)


@pytest.mark.skipif(
    not deepfilter.library_path().is_file(), reason="run get_deepfilter.py first"
)
def test_the_real_library_beats_typing_and_noise():
    helper = DeepFilter()
    helper.start()
    wait_for(helper, "ready", timeout=60)
    voice = _voice_with_pauses()
    random = np.random.default_rng(4)
    noisy = voice + random.standard_normal(len(voice)).astype(np.float32) * 0.02
    for at in range(0, len(voice) - 700, 7300):
        noisy[at : at + 700] += (
            random.standard_normal(700) * np.exp(-np.arange(700) / 150) * 0.2
        ).astype(np.float32)
    clean = CleanMic(helper)
    out, helped = [], 0
    start = time.perf_counter()
    for number, block in enumerate(blocks(noisy)):
        out.append(clean.run(block, True))
        helped += clean.helped
        time.sleep(max(0.0, start + (number + 1) * 0.01 - time.perf_counter()))
    out = np.concatenate(out)
    assert helped > len(noisy) / 480 / 2
    assert _level(out[LAST_PAUSE]) < _level(noisy[LAST_PAUSE]) - 25
    assert len(out) / SR > 13
