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
time.sleep(4); shot("1-off"); b = bounds(); print(b); print("hostmic", adb("emu", "avd", "hostmicon"))
def tap(i): x0, y0, x1, y1 = b[i]; adb("shell", "input", "tap", str((x0+x1)//2), str((y0+y1)//2))
tap("address"); time.sleep(1); adb("shell", "input", "text", "10.0.2.2"); time.sleep(1); shot("2-typed")
tap("connect"); check("wifi connects", until(lambda: srv.status.connected), srv.status)
time.sleep(3); shot("3-connected-battery")
adb("shell", "dumpsys", "deviceidle", "whitelist", "+com.phonemic"); adb("shell", "input", "keyevent", "3"); time.sleep(1)
adb("shell", "am", "start", "-n", "com.phonemic/.MainActivity"); time.sleep(2); b = {**b, **bounds()}
r = rate(5); check("100 packets a second", 97 < r < 103, f"{r:.1f}/s lost {srv.loss_percent:.2f}% via_usb {srv.status.via_usb}")
x = last(2); check("tone heard", x.std() > .003, f"rms {x.std():.4f} freq {freq(x):.0f}")
x = last(4).astype(float); w = 2*np.pi*600/48000
e = x[2:] - 2*np.cos(w)*x[1:-1] + x[:-2]; print("CLEAN rms", x.std(), "residual rms", e.std(), "jumps", int((np.abs(e) > .02).sum()), "underruns", ctl.mixer.mic.underruns, "dropped", ctl.mixer.mic.dropped_samples)
tap("demon"); time.sleep(3); print("DEMON freq", freq(last(1.5))); tap("demon"); time.sleep(1)
for n in ("xbox", "demon", "lag"):
    tap(n); check(n + " on", until(lambda: n in ctl.mixer.active)); 
time.sleep(1); shot("4-effects")
for n in ("xbox", "demon", "lag"):
    tap(n); check(n + " off", until(lambda: n not in ctl.mixer.active))
tap("sound1"); check("sound plays", until(lambda: 1 in ctl.mixer.playing, 3))
x0, y0, x1, y1 = b["radio"]; c = [str((x0+x1)//2), str((y0+y1)//2)]
p = subprocess.Popen(["adb", "shell", "input", "swipe", *c, *c, "2500"])
check("radio while held", until(lambda: "radio" in ctl.mixer.active, 5)); time.sleep(.6); shot("5-radio")
check("squelch on release", until(lambda: "squelch" in ctl.mixer.playing, 6) and "radio" not in ctl.mixer.active); p.wait()
ctl.set("demon", True); time.sleep(1.5); shot("6-pc-side-toggle"); ctl.set("demon", False)
tap("mute"); check("mute reaches pc", until(lambda: ctl.mixer.muted)); time.sleep(1); shot("7-muted")
check("silent", not last(.5).any()); check("mute sends zeros", not srv._session.sequencer._last.any())
tap("mute"); check("unmute", until(lambda: not ctl.mixer.muted))
adb("shell", "cmd", "statusbar", "expand-notifications"); time.sleep(2); shot("8-notification"); adb("shell", "cmd", "statusbar", "collapse"); time.sleep(1)
adb("shell", "input", "keyevent", "223"); time.sleep(20)
print(adb("shell", "dumpsys power | grep -iE 'mWakefulness=|PhoneMic'"))
r = rate(10); check("screen locked", 97 < r < 103, f"{r:.1f}/s lost {srv.loss_percent:.2f}%")
x = last(2); print("locked rms", x.std(), "freq", freq(x))
adb("shell", "input", "keyevent", "224"); adb("shell", "wm", "dismiss-keyguard"); time.sleep(2)
sess = srv._session.id; srv.stop(); time.sleep(6); shot("9-pc-closed")
srv = PhoneServer(ctl); srv.start(); check("restart ok", not srv.error, srv.error)
check("reconnects by itself", until(lambda: srv.status.connected, 20) and srv._session.id != sess); t0 = time.time(); until(lambda: srv._session.sequencer.received); print("first audio after %.2f s rms" % (time.time() - t0)); r = rate(3); check("audio after reconnect", 95 < r < 105, r)
tap("connect"); check("disconnect", until(lambda: not srv.status.connected)); time.sleep(1.5)
svc = adb("shell", "dumpsys", "activity", "services", "com.phonemic"); check("service gone", "MicStreamService" not in svc)
tap("usb"); tap("connect"); time.sleep(6); shot("10-usb-not-ready"); check("no false usb connect", not srv.status.connected)
from phonemic import usb
print(usb.enable()); check("usb connects", until(lambda: srv.status.connected, 15) and srv.status.via_usb, srv.status); time.sleep(2)
r = rate(5); check("usb packets", 97 < r < 103, f"{r:.1f}/s lost {srv.loss_percent:.2f}%"); shot("11-usb")
x = last(2); print("usb rms", x.std(), "freq", freq(x), "underruns", ctl.mixer.mic.underruns, "dropped", ctl.mixer.mic.dropped_samples)
crash = adb("logcat", "-d", "-b", "crash"); check("no crash", "com.phonemic" not in crash, crash[-1500:] if "com.phonemic" in crash else "")
print("FAILED:", fails); sys.exit(bool(fails))
