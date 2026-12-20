"""Drawing for the plates (PIL): fonts, text, the pointer's shapes, keycaps, the frame's layout.

A plate is what a scene shows apart from its words: the image area as the program drew it, the
status bar's text, the pointer, the keys pressed, the menu item chosen. The words -- the chapter
and its steps -- are HTML in the HyperFrames compositions (and drawn here for the preview)."""
import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
#: Inter-400/700.ttf and JetBrainsMono-400/700.ttf, the fonts HyperFrames renders the words with
#: (fonts.py makes them from a HyperFrames install); without them matplotlib's DejaVu is used and
#: the words' widths differ from the render's
FONT_DIR = os.environ.get("ROI_TUTORIAL_FONTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))

# the look
BG = (18, 20, 25)
INK, MUTED, FAINT = (238, 240, 244), (150, 156, 168), (86, 92, 104)
ACCENT = (255, 204, 51)
CARD_EDGE = (52, 57, 68)
BAR_BG, BAR_INK, BAR_EDGE = (233, 233, 235), (28, 28, 30), (200, 200, 204)

# the layout: the image area (as many points as the program's canvas has), its status bar
# below, the chosen menu item above; the words' column to the right
CANVAS = (1120, 840)
CANVAS_XY = (64, 132)
BAR_H = 46
CHIP_Y = 72
COLUMN_X, COLUMN_W = 1256, 600
KEYS_Y = 930


def _font_file(weight, mono):
    name = ("JetBrainsMono-%d.ttf" if mono else "Inter-%d.ttf") % (700 if weight >= 600 else 400)
    path = os.path.join(FONT_DIR, name)
    if os.path.exists(path):
        return path
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return os.path.join(d, ("DejaVuSansMono" if mono else "DejaVuSans") + ("-Bold" if weight >= 600 else "") + ".ttf")


def _symbol_file(weight):
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return os.path.join(d, "DejaVuSans" + ("-Bold" if weight >= 600 else "") + ".ttf")


_FONTS, _CMAPS = {}, {}


def font(size, weight=400, mono=False, symbol=False):
    key = (size, weight >= 600, mono, symbol)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(_symbol_file(weight) if symbol else _font_file(weight, mono), size)
    return _FONTS[key]


def _has(path, ch):
    if path not in _CMAPS:
        from fontTools.ttLib import TTFont
        _CMAPS[path] = set(TTFont(path).getBestCmap())
    return ord(ch) in _CMAPS[path]


def _runs(s, weight, mono):
    """``s`` in runs of (text, symbol?): the characters the text font lacks go to the symbol font."""
    path = _font_file(weight, mono)
    out = []
    for ch in s:
        sym = not _has(path, ch) and ch != " "
        if out and out[-1][1] == sym:
            out[-1][0] += ch
        else:
            out.append([ch, sym])
    return out


def text_width(s, size, weight=400, mono=False):
    return sum(font(size, weight, mono, sym).getlength(t) for t, sym in _runs(s, weight, mono))


def draw_text(d, xy, s, size, fill=INK, weight=400, mono=False, anchor="l"):
    """Draw ``s`` with its baseline's left end (or middle 'm', or right end 'r') at ``xy``."""
    x, y = xy
    w = text_width(s, size, weight, mono)
    if anchor == "m":
        x -= w / 2
    elif anchor == "r":
        x -= w
    for t, sym in _runs(s, weight, mono):
        f = font(size, weight, mono, sym)
        d.text((x, y), t, font=f, fill=fill, anchor="ls")
        x += f.getlength(t)
    return w


def wrap(s, size, width, weight=400, mono=False):
    """``s`` in lines no wider than ``width`` pixels."""
    lines, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if cur and text_width(trial, size, weight, mono) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def ellipsize(s, size, width, weight=400):
    if text_width(s, size, weight) <= width:
        return s
    while s and text_width(s + "…", size, weight) > width:
        s = s[:-1]
    return s.rstrip() + "…"


# -- the pointer -------------------------------------------------------------------------------------
CURSOR_SCALE = 1.3          # (larger than the system's: it must be seen in a video)


def _sprite(draw_fn, size=40, ss=4):
    im = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), ss)
    out = int(round(size * CURSOR_SCALE))
    return im.resize((out, out), Image.LANCZOS)


def _arrow(d, s):
    pts = [(4, 3), (4, 30), (11, 24), (16, 35), (21, 33), (16, 22), (25, 22)]
    d.polygon([(x * s, y * s) for x, y in pts], fill=(20, 20, 20, 255), outline=(255, 255, 255, 255), width=int(1.6 * s))


def _cross(d, s):
    c = 20 * s
    for w, col in ((5 * s, (255, 255, 255, 235)), (2 * s, (15, 15, 15, 255))):
        d.line([(c, 4 * s), (c, 16 * s)], fill=col, width=w)
        d.line([(c, 24 * s), (c, 36 * s)], fill=col, width=w)
        d.line([(4 * s, c), (16 * s, c)], fill=col, width=w)
        d.line([(24 * s, c), (36 * s, c)], fill=col, width=w)


def _hand(closed):
    def f(d, s):
        white, black = (255, 255, 255, 255), (20, 20, 20, 255)
        palm = [9 * s, 17 * s, 31 * s, 35 * s]
        fingers = [(9, 9 if not closed else 15), (14.5, 5 if not closed else 13), (20, 6 if not closed else 13),
                   (25.5, 9 if not closed else 15)]
        for x, top in fingers:
            d.rounded_rectangle([x * s, top * s, (x + 5) * s, 26 * s], radius=int(2.5 * s), fill=white, outline=black,
                                width=int(1.4 * s))
        d.rounded_rectangle([3.5 * s, (17 if not closed else 19) * s, 10 * s, 29 * s], radius=int(2.5 * s), fill=white,
                            outline=black, width=int(1.4 * s))
        d.rounded_rectangle(palm, radius=int(6 * s), fill=white, outline=black, width=int(1.4 * s))
        d.rectangle([10.4 * s, 18.4 * s, 29.6 * s, 27 * s], fill=white)
    return f


def _move(d, s):
    c = 20 * s
    for w, col in ((6 * s, (255, 255, 255, 240)), (int(2.6 * s), (15, 15, 15, 255))):
        d.line([(c, 6 * s), (c, 34 * s)], fill=col, width=w)
        d.line([(6 * s, c), (34 * s, c)], fill=col, width=w)
    for (ax, ay), (bx, by), (cx, cy) in (((20, 2), (15, 9), (25, 9)), ((20, 38), (15, 31), (25, 31)),
                                         ((2, 20), (9, 15), (9, 25)), ((38, 20), (31, 15), (31, 25))):
        d.polygon([(ax * s, ay * s), (bx * s, by * s), (cx * s, cy * s)], fill=(15, 15, 15, 255),
                  outline=(255, 255, 255, 255), width=int(1.0 * s))


#: name -> (sprite, the hot spot's offset in it)
CURSORS = {"arrow": (_sprite(_arrow), (4, 3)), "cross": (_sprite(_cross), (20, 20)),
           "open": (_sprite(_hand(False)), (20, 20)), "closed": (_sprite(_hand(True)), (20, 22)),
           "move": (_sprite(_move), (20, 20))}


def paste_cursor(im, name, xy):
    sprite, (hx, hy) = CURSORS.get(name, CURSORS["arrow"])
    im.paste(sprite, (int(round(xy[0] - hx * CURSOR_SCALE)), int(round(xy[1] - hy * CURSOR_SCALE))), sprite)


# -- small parts --------------------------------------------------------------------------------------
def keycap(d, x, y, label, size=30, pad=18, h=58, lit=1.0):
    """A key's cap with its left edge at x and its top at y; returns its width."""
    w = max(h, int(text_width(label, size, 700) + 2 * pad))
    a = int(255 * lit)
    d.rounded_rectangle([x, y + 4, x + w, y + h + 4], radius=12, fill=(8, 9, 12, a))
    d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=(46, 50, 60, a), outline=(110, 116, 130, a), width=2)
    draw_text(d, (x + w / 2, y + h / 2 + size * 0.36), label, size, fill=(245, 246, 248, a), weight=700, anchor="m")
    return w


def chip(d, x, y, parts, size=24, checked=None, lit=1.0):
    """A menu path as a pill: its parts with chevrons between; ``checked``: a tick before the last."""
    a = int(255 * lit)
    pad, gap, h = 18, 14, 44
    widths = [text_width(p, size, 600) for p in parts]
    sep = text_width("›", size, 400)
    tick = 30 if checked is not None else 0
    w = int(sum(widths) + (len(parts) - 1) * (sep + 2 * gap) + 2 * pad + tick)
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=(40, 44, 54, a), outline=(92, 98, 112, a), width=2)
    cx = x + pad
    for k, (p, pw) in enumerate(zip(parts, widths)):
        last = k == len(parts) - 1
        if last and checked is not None:
            if checked:
                d.line([(cx + 4, y + 23), (cx + 11, y + 30), (cx + 22, y + 15)], fill=ACCENT + (a,), width=4, joint="curve")
            else:
                d.rounded_rectangle([cx + 3, y + 13, cx + 21, y + 31], radius=4, outline=(150, 156, 168, a), width=2)
            cx += tick
        draw_text(d, (cx, y + h / 2 + size * 0.36), p, size, fill=(ACCENT if last else (214, 218, 226)) + (a,), weight=600)
        cx += pw
        if not last:
            draw_text(d, (cx + gap, y + h / 2 + size * 0.36), "›", size, fill=(120, 126, 140, a))
            cx += sep + 2 * gap
    return w


class Plate:
    """The frame's still parts, and :meth:`compose`: a frame from the image area's pixels and
    what the window says."""

    def __init__(self, label="mrLoadRet · image area"):
        base = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(base)
        x, y = CANVAS_XY
        cw, ch = CANVAS
        shadow = Image.new("L", (W, H), 0)
        ImageDraw.Draw(shadow).rounded_rectangle([x - 6, y + 6, x + cw + 6, y + ch + BAR_H + 22], radius=14, fill=150)
        shadow = shadow.filter(ImageFilter.GaussianBlur(18))
        base.paste(Image.new("RGB", (W, H), (4, 5, 7)), (0, 0), shadow)
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([x - 2, y - 2, x + cw + 1, y + ch + BAR_H + 1], radius=6, fill=BAR_BG, outline=CARD_EDGE, width=2)
        d.rectangle([x, y + ch, x + cw - 1, y + ch + BAR_H - 1], fill=BAR_BG)
        d.line([(x, y + ch), (x + cw - 1, y + ch)], fill=BAR_EDGE, width=1)
        self.base = base
        self.label = label

    def compose(self, canvas, pointer=None, cursor="arrow", status="", count="", chips=(), keys=(), press=0.0,
                note=""):
        """``canvas``: the image area's pixels (any size: resized to CANVAS); ``pointer``: its
        place in the canvas' points, or None; ``chips``: [(parts, checked, lit)]; ``keys``:
        [(label, lit)]; ``press``: 0-1, the flash of a button's press."""
        im = self.base.copy()
        x, y = CANVAS_XY
        cw, ch = CANVAS
        c = canvas if isinstance(canvas, Image.Image) else Image.fromarray(canvas)
        if c.size != CANVAS:
            c = c.resize(CANVAS, Image.LANCZOS)
        im.paste(c, (x, y))
        d = ImageDraw.Draw(im, "RGBA")
        # the status bar: the tool's hint (cut where the bar ends, as the window cuts it), the count
        room = cw - 28
        if count:
            wc = text_width(count, 20, 600)
            draw_text(d, (x + cw - 14, y + ch + 30), count, 20, fill=BAR_INK, weight=600, anchor="r")
            d.line([(x + cw - 28 - wc, y + ch + 10), (x + cw - 28 - wc, y + ch + BAR_H - 10)], fill=BAR_EDGE, width=1)
            room -= wc + 30
        if status:
            draw_text(d, (x + 14, y + ch + 30), ellipsize(status, 20, room), 20, fill=BAR_INK)
        # above: the menu item chosen
        cx = x
        for parts, checked, lit in chips:
            cx += chip(d, cx, CHIP_Y, parts, checked=checked, lit=lit) + 14
        if not chips and self.label:
            draw_text(d, (x, CHIP_Y + 31), self.label, 22, fill=FAINT)
        if note:
            draw_text(d, (x + cw, CHIP_Y + 31), note, 22, fill=FAINT, anchor="r")
        # the keys pressed
        kx = COLUMN_X
        for label, lit in keys:
            kx += keycap(d, kx, KEYS_Y, label, lit=lit) + 12
        if pointer is not None:
            px, py = x + pointer[0], y + pointer[1]
            if press > 0:
                r = 16 + 10 * (1 - press)
                d.ellipse([px - r, py - r, px + r, py + r], outline=(255, 255, 255, int(200 * press)), width=3)
            if -30 < pointer[0] < cw + 30 and -30 < pointer[1] < ch + 30:
                paste_cursor(im, cursor, (px, py))
        return im


if __name__ == "__main__":
    import sys
    p = Plate()
    canvas = Image.new("RGB", CANVAS, (179, 179, 179))
    im = p.compose(canvas, pointer=(300, 200), cursor="cross", status="New ROI: Click the polygon corners; Return, a double-click or a right-click finishes, Esc cancels; drag a corner to move it or an edge to add one, Backspace removes one",
                   count="8712 pixels inside (F hides the tint)", chips=[(("ROI", "Create", "Polygon"), None, 1.0), (("ROI", "Draw Around Other ROIs"), True, 1.0)],
                   keys=[("Return", 1.0), ("Backspace", 1.0), ("←", 1.0), ("⇧", 1.0), ("⌘", 1.0), ("]", 1.0)], press=0.6)
    for k, name in enumerate(CURSORS):
        paste_cursor(im, name, (CANVAS_XY[0] + 420 + 70 * k, CANVAS_XY[1] + 300))
    im.save(sys.argv[1])


# -- cards: panels of text laid over the frame -------------------------------------------------------
CARD_BG, CARD_EDGE2 = (22, 24, 30, 242), (96, 102, 118, 255)
CODE_INK, CODE_DIM, CODE_KEY = (232, 234, 240), (150, 156, 170), (255, 204, 51)


def new_card(w, h, radius=14):
    """An empty card (RGBA, w x h) and its drawing context."""
    im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=CARD_BG, outline=CARD_EDGE2, width=2)
    return im, d


def table_card(rows, title=None, size=22, key_w=None, pad=22, line=None, width=None, lit=()):
    """A card of rows [(key, value, note)] in a fixed-width font -- a struct's fields, lines of
    code: ``key`` in the accent colour, ``value`` bright, ``note`` dim; a row whose key is None
    carries on the value column; ``lit``: the rows (numbers) drawn with a bar beside them."""
    line = line or int(size * 1.5)
    kw = key_w or max((text_width(k, size, 400, mono=True) for k, _, _ in rows if k), default=0) + 22
    vw = max(text_width(v, size, 400, mono=True) + (text_width("  " + n, size - 3, 400) if n else 0)
             for _, v, n in rows)
    w = width or int(2 * pad + kw + vw + 6)
    top = pad + (line + 6 if title else 0)
    h = top + len(rows) * line + pad - 6
    im, d = new_card(w, h)
    if title:
        draw_text(d, (pad, pad + size * 0.8), title, size - 3, fill=CODE_DIM, weight=700)
    for k, (key, value, note) in enumerate(rows):
        y = top + k * line + size * 0.9
        if k in lit:
            d.rounded_rectangle([8, y - size * 0.95, 13, y + size * 0.35], radius=2, fill=ACCENT + (255,))
        if key:
            draw_text(d, (pad, y), key, size, fill=CODE_KEY, mono=True)
        x = pad + kw
        x += draw_text(d, (x, y), value, size, fill=CODE_INK, mono=True)
        if note:
            draw_text(d, (x + 14, y), note, size - 3, fill=CODE_DIM)
    return im
