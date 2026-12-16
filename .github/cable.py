import sys, threading, time, os
sys.path[:0] = ["tests", "."]
import numpy as np, sounddevice as sd
from fake_phone import FakePhone
from PIL import ImageGrab
os.makedirs("shots", exist_ok=True)
apis = sd.query_hostapis()
devs = [(i, apis[d["hostapi"]]["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] and "cable output" in d["name"].lower()]
devs.sort(key=lambda d: "WASAPI" not in d[1])
print("capture", devs, flush=True)
rec, stamps = [], []
def cb(x, n, t, s): stamps.append(time.perf_counter()); rec.append(x[:, 0].copy())
for i, api in devs:
    try:
        st = sd.InputStream(samplerate=48000, blocksize=480, device=i, channels=2, dtype="float32", latency="low", callback=cb, extra_settings=sd.WasapiSettings(auto_convert=True) if "WASAPI" in api else None); st.start()
        print("CABLE recording through", api, "latency", st.latency); break
    except sd.PortAudioError as e: print(api, e)
ph = FakePhone("127.0.0.1"); t = np.arange(480 * 1400) / 48000
tone = 0.3 * np.sin(2 * np.pi * 600 * t); bursts = []
start = time.perf_counter()
for i in range(1400):
    if i % 100 == 0: ph.send(type="ping", t=i)
    if i == 400: ImageGrab.grab().save("shots/live.png")
    if i == 500: ph.send(type="set", id=1, name="demon", on=True)
    if i == 700: ph.send(type="set", id=2, name="demon", on=False)
    silent = 800 <= i and (i - 800) % 60 >= 10
    if i >= 800 and (i - 800) % 60 == 0: bursts.append(time.perf_counter())
    ph.audio(np.zeros(480) if silent else tone[i*480:(i+1)*480])
    while time.perf_counter() < start + (i + 1) * .01: time.sleep(.0005)
time.sleep(.5); st.stop()
x = np.concatenate(rec); base = stamps[0] - .01
def at(sec): k = int((start + sec - base) * 48000); return x[k:k + 72000]
def freq(y): s = np.abs(np.fft.rfft(y * np.hanning(len(y)))); return np.fft.rfftfreq(len(y), 1/48000)[s.argmax()]
y = at(2.5); w = 2*np.pi*600/48000; e = y[2:] - 2*np.cos(w)*y[1:-1] + y[:-2]
print("CABLE plain freq", freq(y), "rms", y.std(), "jumps", int((abs(e) > .02).sum()))
print("CABLE demon freq", freq(at(5.4)))
# sample-accurate onset: position in the stream mapped to arrival time of its block
on = np.abs(x) > .1; lat = []
for b in bursts:
    for j, s in enumerate(stamps):
        if s > b and on[j*480:(j+1)*480].any(): lat.append((s - b) * 1000); break
print("CABLE latency ms send->recorded", [round(v) for v in lat], "median", np.median(lat))
ph.close()
# --- VB-Cable alone: same stream settings, no Phone Mic involved
import subprocess
subprocess.run(["taskkill", "/im", "PhoneMicPC.exe", "/f"], capture_output=True); time.sleep(2)
out = [i for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] and d["name"].lower().startswith("cable input") and "WASAPI" in apis[d["hostapi"]]["name"]][0]
def measure(tag):
    rec.clear(); stamps.clear(); sent = []; n = [0]
    wave = (0.3 * np.sin(2 * np.pi * 600 * np.arange(480) / 48000)).astype("f4")
    def play(o, k, tm, s):
        n[0] += 1; o.fill(0)
        if n[0] > 100 and n[0] % 60 < 3:
            if n[0] % 60 == 0: sent.append(time.perf_counter())
            o[:] = wave[:, None]
    i = [i for i, a in devs if "WASAPI" in a][0]
    a = sd.InputStream(samplerate=48000, blocksize=480, device=i, channels=2, dtype="float32", latency="low", callback=cb, extra_settings=sd.WasapiSettings(auto_convert=True))
    b = sd.OutputStream(samplerate=48000, blocksize=480, device=out, channels=2, dtype="float32", latency="low", callback=play, extra_settings=sd.WasapiSettings(auto_convert=True))
    a.start(); b.start(); time.sleep(8); b.stop(); a.stop(); a.close(); b.close()
    lat = []
    for q in sent:
        for s, r in zip(stamps, rec):
            if s > q and (abs(r) > .1).any(): lat.append((s - q) * 1000); break
    print("CABLE", tag, "median", np.median(lat), [round(v) for v in lat][:12])
measure("alone, default settings")
k = subprocess.run(r'reg query "HKLM\SYSTEM\CurrentControlSet\Services\VBAudioVACMME" /s', shell=True, capture_output=True, text=True).stdout
print("CABLE registry", k[:1500])
