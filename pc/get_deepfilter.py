"""Downloads DeepFilterNet, the AI noise remover used by Clean mic.

    python get_deepfilter.py

It comes from the project's own GitHub release and is checked against a fixed
SHA-256, so a build can never pick up a different file. The app also works
without it; Clean mic then uses its simpler built-in noise removal.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

from phonemic.deepfilter import LIBRARY, library_path

RELEASE = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/"
FILES = {
    "deep_filter_ladspa.dll": (
        "deep_filter_ladspa-0.5.6-x86_64-pc-windows-msvc.dll",
        "f97e34275eb884b6076a96d261683d2a43c6b2d97ddf9e346bc06f7c8057eb04",
    ),
    "libdeep_filter_ladspa.so": (
        "libdeep_filter_ladspa-0.5.6-x86_64-unknown-linux-gnu.so",
        "2ca3205c2911d389604a826a240e745597d50252b5cab81c8248252b335e2236",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> int:
    if LIBRARY not in FILES:
        print("DeepFilterNet has no ready-made library for this system.")
        return 1
    name, expected = FILES[LIBRARY]
    target = library_path()
    if target.is_file() and digest(target) == expected:
        print(f"Already here: {target}")
        return 0
    target.parent.mkdir(exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(1, 4):
        try:
            print(f"Downloading {RELEASE}{name}")
            urllib.request.urlretrieve(RELEASE + name, part)
            break
        except OSError as exc:
            print(f"Attempt {attempt} failed: {exc}")
            if attempt == 3:
                return 1
            time.sleep(5)
    if digest(part) != expected:
        part.unlink()
        print("The download does not match the expected checksum. It was deleted.")
        return 1
    part.replace(target)
    print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
