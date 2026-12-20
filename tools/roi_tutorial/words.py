"""A scene's words -- the part's kicker, the scene's title, its numbered steps -- laid out once
(wrapped with the fonts' own widths, every line's place fixed), so that the HyperFrames
composition (HTML: explicit line breaks, absolute places) and the preview (drawn here) agree."""
from PIL import ImageDraw

import paint
from paint import ACCENT, COLUMN_W, COLUMN_X, INK, MUTED

KICKER_Y, KICKER_SIZE = 160, 21
TITLE_Y, TITLE_SIZE, TITLE_LINE = 222, 44, 54
STEP_SIZE, STEP_LINE, STEP_GAP = 26, 35, 20
BADGE, TEXT_X = 34, 52                      # the step's number badge; where its text begins (from the column's left)
WRAP = COLUMN_W - TEXT_X - 24               # (slack: the browser's widths may differ by a pixel or two)
UPCOMING, CURRENT, DONE = 0.32, 1.0, 0.6    # a step's opacity before, while and after it is the current one
FADE = 0.3                                  # seconds
SCENE_FADE = 0.35                           # seconds: the words come in at a scene's start, go at its end


def layout(kicker, title, steps):
    """{'kicker': (text, baseline y), 'title': [(line, baseline y)], 'steps': [{'n', 'top',
    'lines': [(line, baseline y)]}], 'bottom'}: places in the frame's pixels."""
    t_lines = paint.wrap(title, TITLE_SIZE, COLUMN_W - 10, weight=700)
    width = COLUMN_W - 10                   # (a title of several lines: as even as they can be)
    while len(t_lines) > 1 and width > 200:
        width -= 12
        even = paint.wrap(title, TITLE_SIZE, width, weight=700)
        if len(even) > len(t_lines):
            break
        t_lines = even
    out = {"kicker": (kicker, KICKER_Y), "title": [(ln, TITLE_Y + k * TITLE_LINE) for k, ln in enumerate(t_lines)],
           "steps": []}
    y = TITLE_Y + (len(t_lines) - 1) * TITLE_LINE + 58
    for n, s in enumerate(steps, start=1):
        lines = paint.wrap(s, STEP_SIZE, WRAP)
        width = WRAP                            # (no line of one short word at a step's end)
        while len(lines) > 1 and len(lines[-1]) < 13 and width > WRAP - 150:
            width -= 10
            again = paint.wrap(s, STEP_SIZE, width)
            if len(again) > len(lines):
                break
            lines = again
        out["steps"].append({"n": n, "top": y, "lines": [(ln, y + 26 + k * STEP_LINE) for k, ln in enumerate(lines)]})
        y += len(lines) * STEP_LINE + STEP_GAP
    out["bottom"] = y
    return out


def step_opacity(k, t, times):
    """The opacity of step ``k`` (1-based) at time ``t`` of the scene: ``times`` {step: when it
    becomes the current one} (seconds); the next step's time ends it."""
    start = times.get(k)
    later = [times[j] for j in times if j > k]
    end = min(later) if later else None
    if start is None or t < start:
        return UPCOMING
    if end is not None and t >= end:
        return DONE if t >= end + FADE else CURRENT + (DONE - CURRENT) * (t - end) / FADE
    return CURRENT if t >= start + FADE else UPCOMING + (CURRENT - UPCOMING) * (t - start) / FADE


def _mix(color, o, bg=paint.BG):
    return tuple(int(round(b + (c - b) * o)) for c, b in zip(color, bg))


def draw(im, lay, t, times, f=1.0):
    """Draw the words of a scene at time ``t`` (the preview); ``f``: 0-1, the scene's fade (in at
    its start, out at its end)."""
    if f <= 0:
        return
    d = ImageDraw.Draw(im)
    text, y = lay["kicker"]
    paint.draw_text(d, (COLUMN_X, y), text, KICKER_SIZE, fill=_mix(ACCENT, 0.9 * f), weight=700)
    for line, y in lay["title"]:
        paint.draw_text(d, (COLUMN_X, y), line, TITLE_SIZE, fill=_mix(INK, f), weight=700)
    for s in lay["steps"]:
        o = step_opacity(s["n"], t, times)
        current = o > 0.8
        o *= f
        cx, cy = COLUMN_X + BADGE / 2, s["top"] + BADGE / 2
        if current:
            d.ellipse([cx - BADGE / 2, cy - BADGE / 2, cx + BADGE / 2, cy + BADGE / 2], fill=_mix(ACCENT, o))
            paint.draw_text(d, (cx, cy + 8), str(s["n"]), 21, fill=(20, 20, 20), weight=700, anchor="m")
        else:
            d.ellipse([cx - BADGE / 2, cy - BADGE / 2, cx + BADGE / 2, cy + BADGE / 2], outline=_mix(MUTED, o), width=2)
            paint.draw_text(d, (cx, cy + 8), str(s["n"]), 21, fill=_mix(MUTED, o), weight=700, anchor="m")
        for line, y in s["lines"]:
            paint.draw_text(d, (COLUMN_X + TEXT_X, y), line, STEP_SIZE, fill=_mix(INK, o))


# -- a card: a title and a few lines (the tutorial's opening, the second part's, its end) --------------
CARD_KICKER_Y, CARD_TITLE_Y, CARD_TITLE_SIZE, CARD_TITLE_LINE = 372, 452, 64, 76
CARD_TEXT_SIZE, CARD_TEXT_LINE, CARD_TEXT_GAP, CARD_TEXT_INK = 28, 40, 22, 0.74


def layout_card(kicker, title, lines):
    """{'kicker': (text, baseline y), 'title': [(line, baseline y)], 'lines': [[(line, baseline y)]],
    'bottom'}: a card's words, in the frame's pixels."""
    t_lines = paint.wrap(title, CARD_TITLE_SIZE, COLUMN_W, weight=700)
    out = {"kicker": (kicker, CARD_KICKER_Y),
           "title": [(ln, CARD_TITLE_Y + k * CARD_TITLE_LINE) for k, ln in enumerate(t_lines)], "lines": []}
    y = CARD_TITLE_Y + (len(t_lines) - 1) * CARD_TITLE_LINE + 78
    for text in lines:
        wrapped = paint.wrap(text, CARD_TEXT_SIZE, COLUMN_W - 20)
        width = COLUMN_W - 20
        while len(wrapped) > 1 and len(wrapped[-1]) < 13 and width > COLUMN_W - 170:
            width -= 10
            again = paint.wrap(text, CARD_TEXT_SIZE, width)
            if len(again) > len(wrapped):
                break
            wrapped = again
        out["lines"].append([(ln, y + k * CARD_TEXT_LINE) for k, ln in enumerate(wrapped)])
        y += len(wrapped) * CARD_TEXT_LINE + CARD_TEXT_GAP
    out["bottom"] = y
    return out


def draw_card(im, lay, f=1.0):
    """Draw a card's words (the preview); ``f``: 0-1, the scene's fade."""
    if f <= 0:
        return
    d = ImageDraw.Draw(im)
    text, y = lay["kicker"]
    paint.draw_text(d, (COLUMN_X, y), text, KICKER_SIZE + 1, fill=_mix(ACCENT, 0.9 * f), weight=700)
    for line, y in lay["title"]:
        paint.draw_text(d, (COLUMN_X, y), line, CARD_TITLE_SIZE, fill=_mix(INK, f), weight=700)
    for block in lay["lines"]:
        for line, y in block:
            paint.draw_text(d, (COLUMN_X, y), line, CARD_TEXT_SIZE, fill=_mix(INK, CARD_TEXT_INK * f))
