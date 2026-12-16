"""Phone Mic PC: entry point.

Run from source:  python main.py
Check a build:    PhoneMicPC.exe --selftest result.txt
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
import traceback
from pathlib import Path


def _set_up_logging() -> None:
    from phonemic.paths import base_dir

    handlers: list[logging.Handler] = []
    if sys.stderr is not None:  # there is no console in the windowed exe
        handlers.append(logging.StreamHandler())
    try:
        handlers.append(
            logging.handlers.RotatingFileHandler(
                base_dir() / "phonemic.log", maxBytes=200_000, backupCount=1, encoding="utf-8"
            )
        )
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers or [logging.NullHandler()],
    )


def _sharp_on_windows() -> None:
    """Finer timers and quick thread switching keep the 10 ms audio blocks on time."""
    sys.setswitchinterval(0.001)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)


def build(**ports):
    import customtkinter as ctk

    from phonemic.config import Config
    from phonemic.controller import Controller
    from phonemic.engine import AudioOutput, Mixer
    from phonemic.gui import Window
    from phonemic.paths import base_dir
    from phonemic.server import PhoneServer
    from phonemic.soundboard import Soundboard

    ctk.set_appearance_mode("dark")
    folder = base_dir()
    config = Config(folder / "config.json")
    controller = Controller(config, Mixer(), Soundboard(folder / "sounds"))
    controller.start()
    server = PhoneServer(controller, **ports)
    server.start()
    return Window(config, controller, AudioOutput(controller.mixer), server)


def selftest(report: Path) -> int:
    """Open the real window for a moment and push audio through every effect."""
    try:
        import numpy as np

        from phonemic.engine import AUDIO_ERROR
        from phonemic.protocol import EFFECTS

        window = build(audio_port=0, control_port=0)  # any free ports
        if AUDIO_ERROR:
            raise RuntimeError(AUDIO_ERROR)
        if window.server.error:
            raise RuntimeError(window.server.error)
        if len(window.controller.board.sounds) < 2:
            raise RuntimeError("the starter sounds were not created")
        window.output.close()  # render by hand below, not from the sound card
        window.mixer.play_test_voice()
        for name in EFFECTS:
            window.controller.set(name, True)
        window.controller.play(1)
        loudest = max(float(np.max(np.abs(window.mixer.render(480)[0]))) for _ in range(100))
        if not 0.05 < loudest <= 1.0:
            raise RuntimeError(f"unexpected output level {loudest}")
        window.after(2500, window.shutdown)
        window.mainloop()
        report.write_text(f"ok, peak {loudest:.2f}\n", encoding="utf-8")
        return 0
    except Exception:
        report.write_text(traceback.format_exc(), encoding="utf-8")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="PhoneMicPC")
    parser.add_argument("--selftest", metavar="REPORT", type=Path)
    options = parser.parse_args()
    _set_up_logging()
    _sharp_on_windows()
    if options.selftest:
        return selftest(options.selftest)
    build().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
