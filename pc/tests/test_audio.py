import numpy as np
import pytest
from scipy.io import wavfile

from phonemic import dsp, synth
from phonemic.engine import Mixer
from phonemic.jitter import JitterBuffer, PacketSequencer
from phonemic.protocol import EFFECTS, build_packet, parse_packet
from phonemic.soundboard import Soundboard, assign_slots, load_wav

SR = 48000


def sine(frequency: float, seconds: float, gain: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (gain * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def loudest_frequency(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / SR)[spectrum.argmax()])


def blocks(x: np.ndarray, size: int = 480):
    return (x[i : i + size] for i in range(0, len(x) - size + 1, size))


# -- packets ---------------------------------------------------------------------


def test_packet_round_trip():
    pcm = (sine(440, 0.01) * 32767).astype("<i2")
    session, seq, samples = parse_packet(build_packet(0xDEADBEEF, 7, pcm.tobytes()))
    assert (session, seq, len(samples)) == (0xDEADBEEF, 7, 480)
    assert np.allclose(samples * 32768, pcm)


def test_packet_matches_the_phone_app():
    """Same bytes as android/app/src/test/java/com/phonemic/ProtocolTest.kt."""
    packet = bytes.fromhex("504d010089abcdef0102030400000100ffff0001ff7f0080")
    session, seq, samples = parse_packet(packet)
    assert (session, seq) == (0x89ABCDEF, 0x01020304)
    assert (samples * 32768).tolist() == [0, 1, -1, 256, 32767, -32768]


@pytest.mark.parametrize("junk", [b"", b"PM", b"x" * 500, build_packet(1, 1, b"\0" * 9999)])
def test_junk_packets_are_ignored(junk):
    assert parse_packet(junk) is None


# -- jitter buffer -----------------------------------------------------------------


def test_buffer_waits_for_target_then_plays():
    buffer = JitterBuffer()
    buffer.write(np.ones(960, np.float32))
    assert not buffer.read(480).any()
    buffer.write(np.ones(480, np.float32))
    assert buffer.read(480)[-1] == 1.0


def test_buffer_never_stays_above_the_limit():
    buffer = JitterBuffer(target_ms=30, max_ms=75)
    for _ in range(50):
        buffer.write(np.ones(480, np.float32))
        assert buffer.fill_ms <= 75
    assert buffer.dropped_samples > 0


def test_trim_does_not_click():
    buffer = JitterBuffer()
    for chunk in blocks(sine(200, 0.2)):
        buffer.write(chunk)
    out = np.concatenate([buffer.read(480) for _ in range(3)])
    assert np.max(np.abs(np.diff(out[300:1400]))) < 0.05


@pytest.mark.parametrize("drift", [-300e-6, 300e-6])
def test_clock_drift_is_absorbed_without_drops(drift):
    """Ten minutes with a phone clock 300 ppm off, far worse than real ones."""
    buffer = JitterBuffer()
    chunk = np.ones(480, np.float32)
    owed = 0.0
    fills = []
    for step in range(60_000):
        owed += 1 + drift
        while owed >= 1:
            buffer.write(chunk)
            owed -= 1
        buffer.read(480)
        fills.append(buffer.fill_ms)
    assert buffer.underruns == 0
    assert buffer.dropped_samples == 0
    assert 5 < min(fills[100:]) and max(fills[100:]) < 60


def test_buffer_grows_after_running_dry_and_relaxes_again():
    buffer = JitterBuffer(target_ms=30, max_ms=75)
    chunk = np.ones(480, np.float32)

    def feed(count):
        for _ in range(count):
            buffer.write(chunk)

    for expected in (40, 50, 50):
        feed(6)
        while buffer.read(480).any():
            pass
        assert buffer.target == expected * 48
    feed(6)
    for _ in range(3200):  # 32 calm seconds
        buffer.write(chunk)
        buffer.read(480)
    assert buffer.target == 30 * 48
    assert buffer.underruns == 3


def test_lost_packets_keep_timing_and_old_ones_are_ignored():
    buffer = JitterBuffer()
    packets = PacketSequencer(buffer)
    chunk = np.ones(480, np.float32)
    assert packets.push(0xFFFFFFFE, chunk)
    assert packets.push(1, chunk)  # 0xFFFFFFFF and 0 went missing, across the wrap
    assert not packets.push(0, chunk)
    assert packets.lost == 2
    assert buffer.fill_ms == 40


# -- effects -------------------------------------------------------------------------


@pytest.mark.parametrize("ratio", [0.66, 0.5])
def test_pitch_shift_is_accurate_and_steady(ratio):
    shifter = dsp.PitchShifter(ratio)
    out = np.concatenate([shifter.process(b) for b in blocks(sine(200, 2))])[9600:]
    assert loudest_frequency(out) == pytest.approx(200 * ratio, rel=0.02)
    levels = [np.sqrt(np.mean(b**2)) for b in blocks(out, 1920)]
    assert np.std(levels) / np.mean(levels) < 0.1


def test_radio_passes_only_the_voice_band():
    def gain(frequency):
        radio = dsp.WalkieTalkie()
        radio._band.reset()
        x = sine(frequency, 0.5, 0.05)
        y = np.concatenate([radio._band(b) for b in blocks(x)])[4800:]
        return 20 * np.log10(np.std(y) / np.std(x[4800:]))

    assert gain(1000) > -1
    assert gain(300) == pytest.approx(-3, abs=0.5)
    assert gain(3000) == pytest.approx(-3, abs=0.5)
    assert gain(100) < -30 and gain(9000) < -30


def _clean(x: np.ndarray, size: int = 480) -> np.ndarray:
    effect = dsp.CleanMic()
    return np.concatenate([effect.run(b, True) for b in blocks(x, size)])


def _level(x: np.ndarray) -> float:
    return 20 * np.log10(np.std(x) + 1e-9)


def _voice_with_pauses() -> np.ndarray:
    """Four rounds of 2.3 s of voice and 1 s of silence, at an ordinary mic level."""
    one = np.concatenate((synth.test_voice() * 0.4, np.zeros(SR, np.float32)))
    return np.tile(one, 4).astype(np.float32)


LAST_PAUSE = slice(-int(0.5 * SR), None)


def _last_voice(x: np.ndarray) -> np.ndarray:
    return x[-int(3.2 * SR) : -int(1.1 * SR)]


def test_clean_mic_removes_steady_noise_and_keeps_the_voice():
    noise = np.random.default_rng(2).standard_normal(len(_voice_with_pauses())) * 0.02
    noisy = (_voice_with_pauses() + noise).astype(np.float32)
    clean = _clean(noisy)
    before = _level(_last_voice(noisy)) - _level(noisy[LAST_PAUSE])
    after = _level(_last_voice(clean)) - _level(clean[LAST_PAUSE])
    assert after > before + 25
    assert _level(_last_voice(clean)) > _level(_last_voice(noisy)) - 3


def test_clean_mic_turns_down_typing_between_words():
    voice = _voice_with_pauses()
    random = np.random.default_rng(3)
    noisy = voice.copy()
    for at in range(0, len(voice) - 700, 7300):
        noisy[at : at + 700] += (
            random.standard_normal(700) * np.exp(-np.arange(700) / 150) * 0.2
        ).astype(np.float32)
    assert _level(_clean(noisy)[LAST_PAUSE]) < _level(noisy[LAST_PAUSE]) - 10


def test_clean_mic_lifts_a_quiet_voice():
    quiet = _voice_with_pauses() * np.float32(0.1)
    assert _level(_last_voice(_clean(quiet))) > _level(_last_voice(quiet)) + 8


@pytest.mark.parametrize("before", [1.0, 4.0])
def test_clean_mic_still_hears_you_after_stepping_back(before):
    """From 10 cm to about a metre, the second time straight after shouting."""
    round_ = _voice_with_pauses()[: int(3.35 * SR)]
    near, far = round_ * np.float32(before), round_ * np.float32(0.08)
    out = _clean(np.clip(np.concatenate((near, near, far, far)), -1, 1))
    heard_near, heard_far = _level(out[: int(2 * SR)]), _level(out[-int(3.2 * SR) : -int(1.1 * SR)])
    assert heard_far > -26
    assert heard_far > heard_near - 6


def test_close_only_ignores_the_quieter_voice():
    round_ = _voice_with_pauses()[: int(3.35 * SR)]
    signal = np.concatenate((round_, round_, round_ * np.float32(0.08)))
    levels = {}
    for reach in (dsp.WHOLE_ROOM, dsp.CLOSE_ONLY):
        effect = dsp.CleanMic()
        effect.reach = reach
        out = np.concatenate([effect.run(b, True) for b in blocks(signal)])
        levels[reach] = _level(out[-int(3.2 * SR) : -int(1.1 * SR)])
    assert levels[dsp.CLOSE_ONLY] < levels[dsp.WHOLE_ROOM] - 20


def test_clean_mic_does_not_depend_on_block_size():
    voice = _voice_with_pauses()[: SR * 2]
    settled = slice(960, None)  # the first block fades in
    assert np.allclose(_clean(voice, 480)[settled], _clean(voice, 960)[settled], atol=1e-6)
    odd = _clean(voice, 333)
    assert np.isfinite(odd).all() and _level(odd) == pytest.approx(
        _level(_clean(voice)), abs=1.5
    )


def test_lag_drops_and_repeats_audio():
    lag = dsp.WifiLag(seed=1)
    x = sine(300, 10)
    y = np.concatenate([lag.run(b, True) for b in blocks(x)])
    silent = np.mean([not b.any() for b in blocks(y)])
    changed = np.mean([not np.array_equal(a, b) for a, b in zip(blocks(x), blocks(y))])
    assert 0.05 < silent < 0.6
    assert silent + 0.05 < changed < 0.9


@pytest.mark.parametrize("name", EFFECTS)
def test_effects_stay_in_range_and_switch_without_clicks(name):
    chain = dsp.VoiceChain()
    voice = synth.test_voice()
    out = []
    for number, block in enumerate(blocks(voice)):
        out.append(chain.process(block, {name} if 20 < number < 150 else set()))
    out = np.concatenate(out)
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0
    assert len(out) == len(voice) // 480 * 480
    assert np.array_equal(out[:9600], voice[:9600])
    assert np.array_equal(out[-4800:], voice[len(out) - 4800 : len(out)])


def test_limiter_leaves_speech_alone_and_caps_peaks():
    quiet = sine(200, 0.1, 0.7)
    assert dsp.soft_limit(quiet) is quiet
    assert np.abs(dsp.soft_limit(sine(200, 0.1, 5.0))).max() <= 1.0


# -- mixer ------------------------------------------------------------------------------


def test_mute_silences_everything():
    mixer = Mixer()
    mixer.play(1, sine(400, 5))
    assert mixer.render(480)[0].any()
    mixer.muted = True
    mixer.render(480)  # one block to fade
    for _ in range(10):
        mixer.mic.write(np.ones(480, np.float32))
        out, monitor = mixer.render(480)
        assert not out.any() and not monitor.any()


def test_monitor_hears_sounds_but_not_the_voice_by_default():
    mixer = Mixer()
    for _ in range(4):
        mixer.mic.write(np.full(480, 0.5, np.float32))
    out, monitor = mixer.render(480)
    assert out.any() and not monitor.any()
    mixer.play(1, sine(400, 1))
    assert mixer.render(480)[1].any()


def test_playing_again_restarts_instead_of_stacking():
    mixer = Mixer()
    for _ in range(5):
        mixer.play(1, sine(400, 5))
    mixer.render(480)
    assert len(mixer._voices) == 1
    mixer.stop_sounds()
    mixer.render(480)
    assert mixer.playing == set()


# -- sounds folder -------------------------------------------------------------------------


def test_default_sounds_are_made_once(tmp_path):
    board = Soundboard(tmp_path / "sounds")
    assert board.prepare(create_defaults=True)
    board.refresh()
    assert [board.sounds[s].name for s in (1, 2)] == ["Air horn", "Bass boom"]
    assert all(s.samples is not None for s in board.sounds.values())
    assert not board.prepare(create_defaults=True)
    assert not board.refresh()


def test_slots(tmp_path):
    names = ["zebra", "3 - Bruh", "2009 intro", "1_Horn", "7 - Seven"]
    slots = assign_slots([tmp_path / f"{n}.wav" for n in names])
    assert {k: v[0] for k, v in slots.items()} == {
        1: "Horn",
        2: "2009 intro",
        3: "Bruh",
        4: "7 - Seven",
        5: "zebra",
    }


@pytest.mark.parametrize("kind", [np.uint8, np.int16, np.int32, np.float32])
def test_any_wav_becomes_48k_mono(tmp_path, kind):
    t = np.arange(22050) / 44100
    wave = 0.5 * np.sin(2 * np.pi * 440 * t)
    if kind is np.uint8:
        data = (wave * 127 + 128).astype(kind)
    elif kind is np.float32:
        data = wave.astype(kind)
    else:
        data = (wave * np.iinfo(kind).max).astype(kind)
    path = tmp_path / "a.wav"
    wavfile.write(path, 44100, np.column_stack((data, data)))
    sound = load_wav(path)
    assert sound.dtype == np.float32 and len(sound) == 24000
    assert loudest_frequency(sound) == pytest.approx(440, abs=3)
    assert np.abs(sound).max() == pytest.approx(0.5, abs=0.03)


def test_broken_wav_is_reported_not_fatal(tmp_path):
    (tmp_path / "1 - Broken.wav").write_bytes(b"this is an mp3 in disguise")
    board = Soundboard(tmp_path)
    board.refresh()
    assert board.sounds[1].samples is None and board.sounds[1].error
    assert board.describe()[0] == {"slot": 1, "name": "Broken", "ready": False}
