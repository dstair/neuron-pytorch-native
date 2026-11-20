# grid.py OUT.jpg ROWLABEL=png,png,png ...: rows of thumbnails
import sys
from PIL import Image
out, rows = sys.argv[1], sys.argv[2:]
rows = [r.split(",") for r in rows]
w, h = 448, 256
W = Image.new("RGB", (w * max(map(len, rows)), h * len(rows)))
for y, row in enumerate(rows):
    for x, p in enumerate(row):
        W.paste(Image.open(p).convert("RGB").resize((w, h)), (x * w, y * h))
W.save(out, quality=85)
