import base64, io, pathlib, sys
from PIL import Image
for f in sorted(pathlib.Path(sys.argv[1]).glob("*.png")):
    try:
        im = Image.open(f).convert("RGB")
    except Exception as e:
        print("bad", f, e); continue
    if im.height > im.width: im.thumbnail((480, 1100))
    else: im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    d = base64.b64encode(b.getvalue()).decode()
    print("IMG-START", f.stem)
    for i in range(0, len(d), 4000): print("IMG", d[i:i+4000])
    print("IMG-END")
