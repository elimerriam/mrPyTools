"""The fonts the words are laid out with: Inter and JetBrains Mono, as HyperFrames bundles them
(woff2, SIL Open Font License), made into TrueType files that PIL reads.

    python3 fonts.py NODE_MODULES/hyperframes [FOLDER]

NODE_MODULES/hyperframes: an installed HyperFrames package (``npm install hyperframes`` puts it
in ./node_modules/hyperframes); FOLDER: where the .ttf files go (default: fonts/ beside this
file, which git ignores). Needs fontTools and brotli (``pip install fonttools brotli``)."""
import glob
import os
import sys


def main(package, folder):
    from fontTools.ttLib import TTFont
    os.makedirs(folder, exist_ok=True)
    for name in ("Inter-400", "Inter-700", "JetBrainsMono-400", "JetBrainsMono-700"):
        found = glob.glob(os.path.join(package, "**", name + ".woff2"), recursive=True)
        if not found:
            raise SystemExit(f"{name}.woff2 is not in {package}")
        font = TTFont(found[0])
        font.flavor = None
        font.save(os.path.join(folder, name + ".ttf"))
        print(os.path.join(folder, name + ".ttf"))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "fonts"))
