import sys, time
sys.path[:0] = ["."]
import numpy as np
from phonemic import realtime
from phonemic.deepfilter import Plugin, library_path
def go(tag):
    p = Plugin(library_path()); T = []; t0 = time.perf_counter()
    for i in range(500):
        t = time.perf_counter(); p.run(np.zeros(480, "f4")); T.append((time.perf_counter() - t) * 1e3)
        while time.perf_counter() < t0 + (i + 1) * .01: pass
    T = np.array(T[50:]); print(f"TIMER {tag}: answer time mean {T.mean():.1f} ms, worst {T.max():.1f} ms, late {np.mean(T >= 10) * 100:.0f}%")
go("without prepare"); realtime.prepare(); go("with prepare")
