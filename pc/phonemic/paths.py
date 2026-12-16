"""Where the app keeps its external files.

Both `config.json` and `sounds/` live next to PhoneMicPC.exe when the app is
frozen, or next to main.py when it runs as a script, so they can be edited or
swapped without rebuilding.
"""

from __future__ import annotations

import sys
from pathlib import Path


def base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundled_dir() -> Path:
    """Read-only files packed inside the exe (the window icon)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", base_dir()))
    return Path(__file__).resolve().parent.parent
