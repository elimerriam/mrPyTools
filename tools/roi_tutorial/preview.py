"""Join the scenes' previews into one film to look at before the HyperFrames render:

    python3 preview.py OUT FILE.mp4

OUT: where run.py wrote. The previews are the plates with the words drawn by PIL (words.py) at
the places the HTML puts them: a draft of the render, not the render."""
import json
import os
import subprocess
import sys


def main(out, target):
    order = json.load(open(os.path.join(out, "tracks", "order.json")))
    listing = os.path.join(out, "preview", "list.txt")
    with open(listing, "w") as f:
        for name in order:
            f.write("file '%s.mp4'\n" % name)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-an",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", target], check=True)
    print(target, "%.1f MB" % (os.path.getsize(target) / 1e6))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
