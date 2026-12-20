"""Write the HyperFrames project from the scenes' tracks.

    python3 build_html.py OUT PROJECT

OUT: where run.py wrote (tracks/, plates/); PROJECT: the HyperFrames project folder -- gets
index.html, compositions/<scene>.html and assets/plates/<scene>.mp4. index.html mounts the
scenes one after the other; each scene file is one composition: a full-frame plate (a <video>:
the image area as the program drew it, the pointer, the keys, the menu items) and the scene's
words in HTML -- a kicker, a title and numbered steps, each line at the place words.py laid it
out (wrapped with the fonts' own widths, so the preview drawn here and the render agree) --
lit in turn by the scene's GSAP timeline, whose clock starts at 0 when the scene does. Edit
the words in scenes*.py and build again, or in a scene's file itself."""
import html
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # (python3 -I leaves the script's folder out)

import paint  # noqa: E402
import words  # noqa: E402

GROUND, INK, MUTED, ACCENT = "#121419", "#eef0f4", "#969ca8", "#ffcc33"
ASCENT = 0.96875            # Inter's ascender, in ems: a line's top is its baseline less this (line-height 1.21)
FADE = 0.3                  # seconds: a step's change (words.FADE)


def top(baseline, size):
    return round(baseline - ASCENT * size, 1)


def num(x):
    return ("%.3f" % x).rstrip("0").rstrip(".")


def check_glyphs(text):
    """Every character must be in the fonts HyperFrames bundles (Latin only)."""
    path = paint._font_file(400, False)
    missing = sorted({c for c in text if c != " " and not paint._has(path, c)})
    if missing:
        raise SystemExit("not in the bundled Inter: %r (in %r)" % (missing, text))


STYLE = """    #root {
      position: absolute;
      inset: 0;
      font-family: Inter, sans-serif;
      color: %(ink)s;
    }
    [data-composition-id="%(sid)s"] .plate {
      position: absolute;
      left: 0;
      top: 0;
      width: 1920px;
      height: 1080px;
      object-fit: contain;
    }
    [data-composition-id="%(sid)s"] .words {
      position: absolute;
      left: 0;
      top: 0;
      width: 1920px;
      height: 1080px;
    }
    [data-composition-id="%(sid)s"] .kicker,
    [data-composition-id="%(sid)s"] .title,
    [data-composition-id="%(sid)s"] .line {
      position: absolute;
      left: %(col)dpx;
      white-space: nowrap;
      line-height: 1.21;
    }
    [data-composition-id="%(sid)s"] .kicker {
      font-size: %(kicker)dpx;
      font-weight: 700;
      color: %(accent)s;
      opacity: 0.9;
    }
    [data-composition-id="%(sid)s"] .title {
      font-size: %(title)dpx;
      font-weight: 700;
    }
    [data-composition-id="%(sid)s"] .line {
      left: %(text)dpx;
      font-size: %(line)dpx;
      opacity: %(lineink)s;
    }
"""

BADGE = """    [data-composition-id="%(sid)s"] .badge {
      position: absolute;
      left: %(col)dpx;
      width: %(badge)dpx;
      height: %(badge)dpx;
      border: 2px solid %(muted)s;
      border-radius: 50%%;
      color: %(muted)s;
      font-size: 21px;
      font-weight: 700;
      line-height: %(badgeline)dpx;
      text-align: center;
    }
"""


def scene_file(t):
    """A scene's composition file (compositions/<name>.html): everything inside <template>."""
    sid = t["name"].split("_")[0]
    dur = t["duration"]
    card = t.get("kind") == "card"
    lay = (words.layout_card if card else words.layout)(t["kicker"], t["title"], t["steps"])
    ksize = words.KICKER_SIZE + (1 if card else 0)
    tsize = words.CARD_TITLE_SIZE if card else words.TITLE_SIZE
    lsize = words.CARD_TEXT_SIZE if card else words.STEP_SIZE
    names = dict(sid=sid, ink=INK, muted=MUTED, accent=ACCENT, col=paint.COLUMN_X, kicker=ksize, title=tsize,
                 text=paint.COLUMN_X if card else paint.COLUMN_X + words.TEXT_X, line=lsize,
                 lineink=num(words.CARD_TEXT_INK) if card else "1", badge=words.BADGE, badgeline=words.BADGE - 4)
    out = ["<!-- %s: written by tools/roi_tutorial/build_html.py -->" % t["name"], "<template>", "  <style>",
           (STYLE % names).rstrip("\n")]
    if not card:
        out.append((BADGE % names).rstrip("\n"))
    out += ["  </style>",
            '  <div id="root" data-composition-id="%s" data-width="1920" data-height="1080">' % sid,
            '    <video id="%s-plate" class="clip plate" data-start="0" data-duration="%s" data-track-index="0" '
            'src="assets/plates/%s.mp4" muted playsinline></video>' % (sid, num(dur), t["name"]),
            '    <div id="%s-words" class="words">' % sid]
    js = ['    tl.fromTo("#%s-words", { opacity: 0 }, { opacity: 1, duration: %s, ease: "none" }, 0);'
          % (sid, num(words.SCENE_FADE))]
    text, y = lay["kicker"]
    check_glyphs(text)
    out.append('      <div class="kicker" style="top: %spx">%s</div>' % (num(top(y, ksize)), html.escape(text)))
    for line, y in lay["title"]:
        check_glyphs(line)
        out.append('      <div class="title" style="top: %spx">%s</div>' % (num(top(y, tsize)), html.escape(line)))
    if card:
        for block in lay["lines"]:
            for line, y in block:
                check_glyphs(line)
                out.append('      <div class="line" style="top: %spx">%s</div>' % (num(top(y, lsize)), html.escape(line)))
    else:
        times = sorted((k, tm) for tm, k in t["step_times"])
        when = dict(times)
        for s in lay["steps"]:
            n = s["n"]
            out.append('      <div id="%s-step%d" class="step">' % (sid, n))
            out.append('        <div id="%s-badge%d" class="badge" style="top: %spx">%d</div>' % (sid, n, num(s["top"]), n))
            for line, y in s["lines"]:
                check_glyphs(line)
                out.append('        <div class="line" style="top: %spx">%s</div>' % (num(top(y, lsize)), html.escape(line)))
            out.append("      </div>")
            on = when[n]
            later = [tm for k, tm in times if k > n]
            js.append('    tl.fromTo("#%s-step%d", { opacity: %s }, { opacity: 1, duration: %s, ease: "none" }, %s);'
                      % (sid, n, num(words.UPCOMING), num(FADE), num(on)))
            js.append('    tl.fromTo("#%s-badge%d", OFF, { ...ON, duration: %s, ease: "none" }, %s);'
                      % (sid, n, num(FADE), num(on)))
            if later:
                js.append('    tl.to("#%s-step%d", { opacity: %s, duration: %s, ease: "none" }, %s);'
                          % (sid, n, num(words.DONE), num(FADE), num(min(later))))
                js.append('    tl.to("#%s-badge%d", { ...OFF, duration: %s, ease: "none" }, %s);'
                          % (sid, n, num(FADE), num(min(later))))
    js.append('    tl.to("#%s-words", { opacity: 0, duration: %s, ease: "none" }, %s);'
              % (sid, num(words.SCENE_FADE), num(dur - words.SCENE_FADE)))
    out += ["    </div>", "  </div>", "  <script>", "    const tl = gsap.timeline({ paused: true });"]
    if not card:
        out += ["    // a step's number: a ring while it waits and once it is done, filled while it is the current one",
                '    const OFF = { backgroundColor: "rgba(255, 204, 51, 0)", borderColor: "%s", color: "%s" };' % (MUTED, MUTED),
                '    const ON = { backgroundColor: "rgba(255, 204, 51, 1)", borderColor: "%s", color: "#141414" };' % ACCENT]
    out += js + ['    window.__timelines["%s"] = tl;' % sid, "  </script>", "</template>", ""]
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <title>Regions of interest in mrPyTools</title>
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      /* Written by tools/roi_tutorial/build_html.py. The scenes are in compositions/. */
      * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
      }
      html,
      body {
        margin: 0;
        width: 1920px;
        height: 1080px;
        overflow: hidden;
        background: %(ground)s;
      }
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="%(total)s"
      data-width="1920"
      data-height="1080"
    >
%(hosts)s
    </div>
    <script>
      window.__timelines = window.__timelines || {};
      window.__timelines["main"] = gsap.timeline({ paused: true });
    </script>
  </body>
</html>
"""

HOST = """      <div
        id="%(sid)s"
        data-composition-id="%(sid)s"
        data-composition-src="compositions/%(name)s.html"
        data-start="%(start)s"
        data-duration="%(dur)s"
        data-track-index="1"
        data-width="1920"
        data-height="1080"
      ></div>"""


def main(out, project):
    order = json.load(open(os.path.join(out, "tracks", "order.json")))
    tracks = [json.load(open(os.path.join(out, "tracks", n + ".json"))) for n in order]
    for sub in (("assets", "plates"), ("compositions",)):
        os.makedirs(os.path.join(project, *sub), exist_ok=True)
    hosts, start = [], 0.0
    for t in tracks:
        sid = t["name"].split("_")[0]
        with open(os.path.join(project, "compositions", t["name"] + ".html"), "w", encoding="utf-8") as f:
            f.write(scene_file(t))
        hosts.append(HOST % dict(sid=sid, name=t["name"], start=num(start), dur=num(t["duration"])))
        shutil.copyfile(os.path.join(out, "plates", t["name"] + ".mp4"),
                        os.path.join(project, "assets", "plates", t["name"] + ".mp4"))
        start += t["duration"]
    with open(os.path.join(project, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE % dict(ground=GROUND, total=num(start), hosts="\n".join(hosts)))
    print("index.html: %d scenes, %s s (%d:%02d)" % (len(tracks), num(start), start // 60, start % 60))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
