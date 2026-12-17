import os, re, subprocess, sys, threading, time
sys.path.insert(0, "pc")
import pathlib, tempfile
import numpy as np
from phonemic.config import Config
from phonemic.controller import Controller
from phonemic.engine import Mixer
from phonemic.server import PhoneServer
from phonemic.soundboard import Soundboard

os.makedirs("shots", exist_ok=True)
def adb(*a, binary=False):
    r = subprocess.run(["adb", *a], capture_output=True, timeout=60)
    return r.stdout if binary else (r.stdout + r.stderr).decode(errors="replace")
def shot(n): open(f"shots/{n}.png", "wb").write(adb("exec-out", "screencap", "-p", binary=True))
def bounds():
    for _ in range(8):
        adb("shell", "uiautomator", "dump", "/sdcard/u.xml")
        x = adb("shell", "cat", "/sdcard/u.xml")
        m = {i: tuple(map(int, b)) for i, *b in re.findall(r'resource-id="com\.phonemic:id/(\w+)"[^>]*?bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', x)}
        if "connect" in m: return m
        time.sleep(2)
    print(x[:3000]); raise SystemExit("no ui")
fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name, extra, flush=True)
    if not ok: fails.append(name)
def until(f, t=12):
    end = time.time() + t
    while time.time() < end:
        if f(): return True
        time.sleep(.05)
    return False

tmp = pathlib.Path(tempfile.mkdtemp())
ctl = Controller(Config(tmp / "c.json"), Mixer(), Soundboard(tmp / "sounds")); ctl.start()
srv = PhoneServer(ctl); srv.start(); assert not srv.error, srv.error
heard = []
def pump():
    t = time.perf_counter()
    while True:
        out, _ = ctl.mixer.render(480); heard.append(out)
        t += .01; time.sleep(max(0, t - time.perf_counter()))
threading.Thread(target=pump, daemon=True).start()
def last(sec): return np.concatenate(heard[-int(sec * 100):])
def freq(x):
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))); return np.fft.rfftfreq(len(x), 1/48000)[s.argmax()]
def rate(sec):
    s = srv._session.sequencer; a = s.received; time.sleep(sec); return (s.received - a) / sec

for p in ("RECORD_AUDIO", "POST_NOTIFICATIONS"): adb("shell", "pm", "grant", "com.phonemic", f"android.permission.{p}")
print(adb("shell", "am", "start", "-W", "-n", "com.phonemic/.MainActivity"))
time.sleep(4); shot("1-off"); b = bounds(); print(b)
def tap(i): x0, y0, x1, y1 = b[i]; adb("shell", "input", "tap", str((x0+x1)//2), str((y0+y1)//2))
tap("address"); time.sleep(1); adb("shell", "input", "text", "10.0.2.2"); time.sleep(1); shot("2-typed")
tap("connect"); check("wifi connects", until(lambda: srv.status.connected), srv.status)
time.sleep(2); shot("3-connected")
adb("shell", "dumpsys", "deviceidle", "whitelist", "+com.phonemic"); adb("shell", "input", "keyevent", "3"); time.sleep(1)
adb("shell", "am", "start", "-n", "com.phonemic/.MainActivity"); time.sleep(2); b = {**b, **bounds()}
def source():
    d = adb("shell", "dumpsys", "audio"); m = re.findall(r"session:\d+ -- source client=(\w+)", d) or re.findall(r"src:(\w+)", d)
    return m[-3:]
r = rate(4); check("100 packets a second", 97 < r < 103, f"{r:.1f}/s"); x = last(2); check("tone heard", abs(freq(x) - 600) < 2, f"rms {x.std():.4f}"); print("source", source())
tap("clean"); check("clean on", until(lambda: "clean" in ctl.mixer.active)); check("clean saved", ctl.config["clean_mic"])
time.sleep(3); r = rate(5); check("packets with clean", 97 < r < 103, f"{r:.1f}/s"); src = source(); check("call noise reduction source", any("COMMUNICATION" in q for q in src), src); shot("4-clean")
print("steady tone treated as noise: rms", last(1).std())
for n in ("xbox", "demon", "lag"):
    tap(n); check(n + " on with clean", until(lambda: n in ctl.mixer.active)); tap(n); check(n + " off", until(lambda: n not in ctl.mixer.active))
for i in range(6): tap("clean"); time.sleep(.4)
time.sleep(2); check("still on after 6 quick taps", "clean" in ctl.mixer.active); r = rate(3); check("packets after quick taps", 97 < r < 103, f"{r:.1f}/s")
tap("clean"); check("clean off", until(lambda: "clean" not in ctl.mixer.active)); time.sleep(3); src = source(); check("back to fast source", any("RECOGNITION" in q for q in src), src)
x = last(1.5); check("tone back", abs(freq(x) - 600) < 2 and x.std() > .2, f"rms {x.std():.4f}")
ctl.set("clean", True); time.sleep(1.5); src = source(); check("PC button switches the phone too", any("COMMUNICATION" in q for q in src), src)
tap("mute"); check("mute", until(lambda: ctl.mixer.muted)); time.sleep(.5); check("silent", not last(.3).any()); tap("mute")
tap("connect"); check("disconnect", until(lambda: not srv.status.connected)); tap("connect"); check("clean kept after reconnect", until(lambda: srv.status.connected) and "clean" in ctl.mixer.active); time.sleep(2); shot("5-reconnected"); src = source(); check("source after reconnect", any("COMMUNICATION" in q for q in src), src)
crash = adb("logcat", "-d", "-b", "crash"); check("no crash", "com.phonemic" not in crash, crash[-1500:] if "com.phonemic" in crash else "")
print(adb("shell", "logcat -d -s MicStreamService:* | tail -20"))
print("FAILED:", fails); sys.exit(bool(fails))
