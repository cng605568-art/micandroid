# PyInstaller recipe. Same result as:
#   pyinstaller --onefile --windowed --collect-all customtkinter --name PhoneMicPC main.py
# plus the icon and DeepFilterNet. Build with:
#   python get_deepfilter.py
#   pyinstaller --noconfirm PhoneMicPC.spec

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = collect_all("customtkinter")
datas += [("assets/icon.ico", "assets"), ("licenses", "licenses")]

library = "deep_filter_ladspa.dll" if sys.platform == "win32" else "libdeep_filter_ladspa.so"
if not Path("deepfilter", library).is_file():
    raise SystemExit("DeepFilterNet is missing. Run: python get_deepfilter.py")
binaries += [(f"deepfilter/{library}", "deepfilter")]

a = Analysis(
    ["main.py"],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["matplotlib", "pytest", "IPython", "pandas"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="PhoneMicPC",
    icon="assets/icon.ico",
    console=False,
    upx=False,
)
