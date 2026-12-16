# PyInstaller recipe. Same result as:
#   pyinstaller --onefile --windowed --collect-all customtkinter --name PhoneMicPC main.py
# plus the icon. Build with:  pyinstaller --noconfirm PhoneMicPC.spec

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = collect_all("customtkinter")
datas += [("assets/icon.ico", "assets")]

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
