import sys, threading, time, os, subprocess, multiprocessing as mp
sys.path[:0] = ["tests", "."]
def burn(stop):
    while not stop.is_set():
        for _ in range(20000): pass
def main():
    import numpy as np, sounddevice as sd
    from fake_phone import FakePhone
    from phonemic.synth import test_voice
    from PIL import ImageGrab
    os.makedirs("shots", exist_ok=True)
    apis = sd.query_hostapis()
    dev = [i for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] and "cable output" in d["name"].lower() and "WASAPI" in apis[d["hostapi"]]["name"]][0]
    rec = []
    st = sd.InputStream(samplerate=48000, blocksize=480, device=dev, channels=2, dtype="float32", latency="low", callback=lambda x, n, t, s: rec.append(x[:, 0].copy()), extra_settings=sd.WasapiSettings(auto_convert=True)); st.start()
    one = np.concatenate((test_voice() * .4, np.zeros(48000, "f4")))
    secs = 60; voice = np.tile(one, int(secs * 48000 / len(one)) + 1)[:secs * 48000]
    r = np.random.default_rng(0); x = voice + r.standard_normal(len(voice)) * .02
    for at in range(0, len(x) - 700, 7300): x[at:at+700] += r.standard_normal(700) * np.exp(-np.arange(700) / 150) * .2
    ph = FakePhone("127.0.0.1"); start = time.perf_counter(); marks = {}; stop = mp.Event(); hogs = []
    def cpu():
        o = subprocess.run(["powershell", "-c", "Get-Process PhoneMicPC | Sort WS -Desc | Select -First 1 | % { \"$($_.CPU) $([int]($_.WS/1MB)) $($_.PriorityClass)\" }"], capture_output=True, text=True).stdout.split(); return o
    res = {}
    def later(k): threading.Thread(target=lambda: res.__setitem__(k, (time.perf_counter(), cpu())), daemon=True).start()
    for i in range(secs * 100):
        if i % 100 == 0: ph.send(type="ping", t=i)
        if i == 1500: ph.send(type="set", id=1, name="clean", on=True); marks["on"] = len(rec)
        if i == 2000: later("a")
        if i == 2400: threading.Thread(target=lambda: ImageGrab.grab().save("shots/clean.png"), daemon=True).start()
        if i == 3300: later("b")
        if i == 2600:
            import ctypes; u = ctypes.windll.user32; u.FindWindowW.restype = ctypes.c_void_p; w = u.FindWindowW(None, "Phone Mic PC"); u.ShowWindow(ctypes.c_void_p(w), 6); print("CABLE minimized", bool(u.IsIconic(ctypes.c_void_p(w))), flush=True); marks["min"] = len(rec)
        if i == 3500:
            marks["load"] = len(rec)
            hogs = [mp.Process(target=burn, args=(stop,), daemon=True) for _ in range(2 * mp.cpu_count())]
            threading.Thread(target=lambda: [h.start() for h in hogs], daemon=True).start()
        if i == 5000: marks["end"] = len(rec)
        ph.audio(x[i*480:(i+1)*480])
        while time.perf_counter() < start + (i + 1) * .01: time.sleep(.0005)
    stop.set(); st.stop(); y = np.concatenate(rec)
    def pauses(a, b):
        z = y[a*480:b*480]; e = np.array([np.std(z[i:i+4800]) for i in range(0, len(z) - 4800, 4800)]); return 20*np.log10(np.quantile(e, .12) + 1e-9), 20*np.log10(np.quantile(e, .7) + 1e-9)
    for name, a, b in (("clean off", 200, marks["on"]), ("clean on", marks["on"] + 400, marks["min"]), ("clean on, minimized", marks["min"] + 50, marks["load"]), ("clean on, CPU full", marks["load"] + 300, marks["end"])):
        p, v = pauses(a, b); print(f"CABLE {name}: pauses {p:.0f} dBFS, voice {v:.0f} dBFS, gap {v-p:.0f} dB")
    (t0, a), (t1, b) = res["a"], res["b"]; print("CABLE app cpu %.0f%% of one core, %s MB, priority %s, cores %d" % ((float(b[0]) - float(a[0])) / (t1 - t0) * 100, b[1], b[2], mp.cpu_count()))
    ph.close()
if __name__ == "__main__": main()
