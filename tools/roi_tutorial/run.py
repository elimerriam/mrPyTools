"""Play the tutorial's scenes and write their plates, previews and tracks.

    xvfb-run -a python3 -I -B run.py OUT scene [scene ...]     (or: all)

The scenes before the last one asked for that are not asked for are played without drawing
(they leave their ROIs). OUT/tracks/order.json lists the scenes in the tutorial's order."""
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import world as W  # noqa: E402
from stage import Stage  # noqa: E402
from director import Director  # noqa: E402
import scenes0  # noqa: E402
import scenes1  # noqa: E402
import scenes2  # noqa: E402

ORDER = ["c00_title"] + scenes1.ORDER + ["c08_part2"] + scenes2.ORDER + ["c14_end"]
SCENES = {**scenes0.SCENES, **scenes1.SCENES, **scenes2.SCENES}
META = {**scenes0.META, **scenes1.META, **scenes2.META}


def main(out, wanted):
    if wanted == ["all"]:
        wanted = ORDER
    last = max(ORDER.index(n) for n in wanted)
    t0 = time.time()
    cache = os.environ.get("ROI_TUTORIAL_CACHE", os.path.join(tempfile.gettempdir(), "roitut_cache"))
    world = W.World(tempfile.mkdtemp(prefix="roitut"), cache=cache)
    v = world.open()
    st = Stage(v)
    st.world = world
    print("world and stage: %.1f s" % (time.time() - t0), flush=True)
    os.makedirs(os.path.join(out, "tracks"), exist_ok=True)
    with open(os.path.join(out, "tracks", "order.json"), "w") as f:
        json.dump(ORDER, f)
    facts = None
    for name in ORDER[:last + 1]:
        t0 = time.time()
        m = dict(META[name])
        if name in scenes2.ORDER:               # part 2's words carry numbers measured here
            facts = facts or scenes2.facts(st)
            m["steps"] = [s.format(**facts) for s in m["steps"]]
        d = Director(st, name, out, m["title"], m["steps"], kicker=m["kicker"], record=name in wanted,
                     kind=m.get("kind", "steps"))
        d.note = "base: " + str(W.view_get(v, "baseName"))
        SCENES[name](d)
        d.read(0.5)
        while d.n % 3:                          # (a length in tenths of a second: the scenes' starts are exact)
            d.wait(1 / 30)
        track = d.close()
        print("%s: %s, %.1f s of video, %.1f s to make" % (
            name, "recorded" if track else "replayed", d.n / 30.0, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
