"""USB mode: asks adb to forward the phone's ports 50005 and 50006 to this PC."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .paths import base_dir
from .protocol import AUDIO_PORT, CONTROL_PORT

ADB_URL = "https://developer.android.com/tools/releases/platform-tools"


def find_adb() -> str | None:
    name = "adb.exe" if sys.platform == "win32" else "adb"
    places = [base_dir() / "platform-tools" / name, base_dir() / name]
    for variable in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(variable):
            places.append(Path(os.environ[variable]) / "platform-tools" / name)
    if os.environ.get("LOCALAPPDATA"):
        places.append(
            Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk" / "platform-tools" / name
        )
    for place in places:
        if place.is_file():
            return str(place)
    return shutil.which("adb")


def enable() -> tuple[bool, str]:
    """Run `adb reverse` for both ports. Returns (worked, message to show)."""
    adb = find_adb()
    if adb is None:
        return False, (
            "adb was not found. Download Android platform-tools and unzip the "
            "platform-tools folder next to this app."
        )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    for port in (AUDIO_PORT, CONTROL_PORT):
        try:
            result = subprocess.run(
                [adb, "reverse", f"tcp:{port}", f"tcp:{port}"],
                capture_output=True,
                text=True,
                timeout=20,
                creationflags=flags,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"adb could not run: {exc}"
        if result.returncode:
            detail = (result.stderr or result.stdout).strip().lower()
            if "unauthorized" in detail:
                return False, "Unlock the phone and allow USB debugging, then try again."
            if "no devices" in detail or "not found" in detail:
                return False, "No phone found. Plug it in and turn on USB debugging."
            if "more than one" in detail:
                return False, "More than one Android device is plugged in. Leave just one."
            return False, detail.splitlines()[-1] if detail else "adb failed."
    return True, "USB is ready. On the phone, tap USB and then Connect."
