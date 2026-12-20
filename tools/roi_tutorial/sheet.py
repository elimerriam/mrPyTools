"""A contact sheet of a scene's sample frames, for looking at them:

    python3 sheet.py OUT scene [columns [first [count]]]
"""
import glob, os, sys
from PIL import Image, ImageDraw
out, name = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 3
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
count = int(sys.argv[5]) if len(sys.argv) > 5 else 9
files = sorted(glob.glob(os.path.join(out, "samples", name + "_*.jpg")))[first:first + count]
w, h = 640, 360
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
for k, f in enumerate(files):
    im = Image.open(f).resize((w, h), Image.LANCZOS)
    ImageDraw.Draw(im).text((8, 6), os.path.basename(f)[-9:-4], fill=(255, 255, 0))
    sheet.paste(im, ((k % cols) * w, (k // cols) * h))
path = os.path.join(out, f"sheet_{name}_{first}.jpg")
sheet.save(path, quality=85)
print(path, len(files))
