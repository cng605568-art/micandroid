import sys, time, ctypes, subprocess
sys.path[:0] = ["."]
def one(mode):
    import numpy as np
    from phonemic import realtime, deepfilter
    from phonemic.dsp import CleanMic
    real = realtime.prepare
    if mode != "all": realtime.prepare = lambda: None
    if mode == "timer": ctypes.windll.winmm.timeBeginPeriod(1)
    if mode == "priority":
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x80)
    T = []
    class P(deepfilter.Plugin):
        def run(self, b): t = time.perf_counter(); r = super().run(b); T.append((time.perf_counter() - t) * 1e3); return r
    h = deepfilter.DeepFilter(make=P); h.start()
    while h.state not in ("ready", "failed"): time.sleep(.005)
    c = CleanMic(h); rng = np.random.default_rng(0); n = 0; helped = 0; gaps = []; T.clear(); t0 = time.perf_counter()
    for i in range(800):
        c.run((rng.standard_normal(480) * .02).astype("f4"), True); helped += c.helped
        a = time.perf_counter(); time.sleep(max(0, t0 + (i + 1) * .01 - a))
    s = time.perf_counter(); time.sleep(.002); nap = (time.perf_counter() - s) * 1e3
    k = ctypes.windll.kernel32; s = time.perf_counter(); [k.Sleep(2) for _ in range(20)]; sleep2 = (time.perf_counter() - s) * 50
    T = np.array(T); print(f"TIMER {mode:8} helped {helped / 8:.0f}% restarts {h.restarts} | answers mean {T.mean():.1f} p99 {np.quantile(T, .99):.1f} max {T.max():.1f} ms, first {np.round(T[:6], 1)} | Sleep(2) really takes {sleep2:.1f} ms", flush=True)
if len(sys.argv) > 1: one(sys.argv[1])
else:
    for r in range(2):
        for m in ("none", "timer", "priority", "all"): subprocess.run([sys.executable, __file__, m])
