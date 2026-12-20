"""The director: a scene's actions -- the pointer gliding, clicks, drags, keys, menu items --
sent to the stage frame by frame; each frame's plate goes to ffmpeg, and the scene's words
(its title and steps with their times), keys and menu items go into a track file from which the
HyperFrames composition and the preview are written."""
import json
import os
import subprocess

import numpy as np
from PIL import Image

import paint
import words
from paint import FPS

FADE = 0.3            # seconds: a plate comes from the ground and goes back to it
READ_RATE, READ_BASE = 3.2, 0.7     # a step stays the current one for its words / READ_RATE + READ_BASE seconds


def minjerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


class Director:
    def __init__(self, stage, name, out_dir, title, steps, kicker="", label="mrLoadRet · image area",
                 samples_every=1.5, record=True, kind="steps"):
        """``record=False``: the same events go to the stage, frame for frame, and nothing is
        drawn or written (a scene replayed to set the next one's stage). ``kind``: 'steps' (a
        title and numbered steps that light up in turn) or 'card' (a title and lines)."""
        self.record = record
        self.st, self.name, self.out, self.kind = stage, name, out_dir, kind
        self.title, self.steps, self.kicker = title, list(steps), kicker
        self.words = (words.layout_card if kind == "card" else words.layout)(kicker, title, steps)
        assert self.words["bottom"] <= paint.H - 50, (name, self.words["bottom"])        # (the words fit the frame)
        self.plate = paint.Plate(label)
        self.n = 0                                  # frames written
        self.step_times = []                        # (frame, step number)
        self.keys = []                              # [first frame, last frame, label]
        self.chips = []                             # [first frame, last frame or None, parts, checked]
        self.press_at = -100
        self.note = ""
        self.pointer_shown = True
        self.frozen = None                          # a still shown in place of the canvas
        self.caption = None                         # a text in place of the status bar's (with a still)
        self.cards = {}                             # pictures laid over the frame: key -> [image, place, from, frames, way]
        self._fade = None                           # [the canvas before, first frame, frames]: a cross-fade
        self._shown = None                          # the canvas as last drawn
        self._canvas = None
        self._dirty = True
        self.samples_every = int(round(samples_every * FPS))
        if not record:
            return
        os.makedirs(os.path.join(out_dir, "plates"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "tracks"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "preview"), exist_ok=True)
        import glob
        for old in glob.glob(os.path.join(out_dir, "samples", name + "_*.jpg")):
            os.remove(old)
        self.plate_path = os.path.join(out_dir, "plates", name + ".mp4")
        self._plate = self._encoder(self.plate_path, "medium", 17)
        self._preview = self._encoder(os.path.join(out_dir, "preview", name + ".mp4"), "veryfast", 18)
        self._ground = Image.new("RGB", (paint.W, paint.H), paint.BG)
        self._nf = max(1, int(round(FADE * FPS)))   # the frames of the fades in and out
        self._late = []                             # the newest frames, held back: the last ones fade out
        self._sent = 0

    @staticmethod
    def _encoder(path, preset, crf):
        return subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{paint.W}x{paint.H}",
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-g", str(FPS),                     # (a keyframe a second: HyperFrames seeks the footage frame by frame)
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def _send(self, im, out=1.0):
        """Frame number ``_sent`` goes to the two files: the plate (fading from the ground at the
        scene's start, to it at its end: ``out`` 1 -> 0) and the preview (the plate with the words)."""
        i = self._sent
        a = min(1.0, (i + 1) / self._nf, out)
        if a < 1.0:
            im = Image.blend(self._ground, im, a)
        self._plate.stdin.write(im.tobytes())
        t = i / FPS
        fade = min(1.0, t / words.SCENE_FADE, out)
        if self.kind == "card":
            words.draw_card(im, self.words, fade)
        else:
            words.draw(im, self.words, t, {k: f / FPS for f, k in self.step_times}, fade)
        self._preview.stdin.write(im.tobytes())
        if i % self.samples_every == self.samples_every // 2:
            im.resize((960, 540), Image.LANCZOS).save(
                os.path.join(self.out, "samples", f"{self.name}_{i:05d}.jpg"), quality=88)
        self._sent += 1

    # -- time -------------------------------------------------------------------------------------------
    @property
    def t(self):
        return self.n / FPS

    def dirty(self):
        self._dirty = True

    def _frame(self):
        st = self.st
        if not self.record:
            self.n += 1
            return
        if self.frozen is not None:
            canvas = self.frozen
        else:
            if self._dirty or self._canvas is None:
                self._canvas = Image.fromarray(st.frame()).resize(paint.CANVAS, Image.LANCZOS)
                self._dirty = False
            canvas = self._canvas
        n = self.n
        self._shown = canvas
        if self._fade is not None:
            before, first, frames = self._fade
            a = (n - first + 1) / frames
            if a < 1.0 and before is not None:
                canvas = Image.blend(before, canvas, a)
            else:
                self._fade = None
        keys = []
        for a, b, label in self.keys:
            if a <= n <= b:
                keys.append((label, 1.0 if n < b - 6 else max(0.0, (b - n) / 6.0)))
        chips = []
        for a, b, parts, checked in self.chips:
            if a <= n and (b is None or n <= b):
                fade_in = min(1.0, (n - a + 1) / 5.0)
                lit = fade_in if b is None or n < b - 8 else max(0.0, (b - n) / 8.0)
                chips.append((parts, checked, lit))
        press = max(0.0, 1.0 - (n - self.press_at) / 7.0) if n >= self.press_at else 0.0
        im = self.plate.compose(canvas, pointer=st.pos if self.pointer_shown else None, cursor=st.cursor,
                                status=st.hint if self.caption is None else self.caption,
                                count=st.count_text if self.caption is None else "", chips=chips, keys=keys,
                                press=press, note=self.note)
        for key in list(self.cards):
            picture, place, first, frames, way = self.cards[key]
            a = min(1.0, (n - first + 1) / frames)
            if way < 0:
                a = 1.0 - a
                if a <= 0:
                    del self.cards[key]
                    continue
            if a < 1.0:
                picture = picture.copy()
                picture.putalpha(picture.getchannel("A").point(lambda v, a=a: int(v * a)))
            im.paste(picture, (int(place[0]), int(place[1] + (1.0 - a) * 14)), picture)
        self._late.append(im)
        if len(self._late) > self._nf:
            self._send(self._late.pop(0))
        self.n += 1

    def wait(self, seconds):
        for _ in range(max(1, int(round(seconds * FPS)))):
            self._frame()

    # -- words ------------------------------------------------------------------------------------------
    def step(self, k):
        """From now on step ``k`` (1-based) of the scene's list is the current one (once the step
        before it has been on long enough to be read)."""
        self.read()
        self.step_times.append((self.n, int(k)))

    def read(self, more=0.0):
        """Wait until the current step has been on long enough to be read: READ_RATE words a
        second and READ_BASE seconds (and ``more``)."""
        if self.step_times and self.kind == "steps":
            first, k = self.step_times[-1]
            left = len(self.steps[k - 1].split()) / READ_RATE + READ_BASE + more - (self.n - first) / FPS
            if left > 0:
                self.wait(left)

    def menu(self, *parts, checked=None, hold=None):
        """The menu item chosen: a pill above the image (until the next one, or for ``hold`` s)."""
        for c in self.chips:
            if c[1] is None:
                c[1] = self.n + 8
        self.chips.append([self.n, None if hold is None else self.n + int(round(hold * FPS)), list(parts), checked])

    def menu_off(self):
        for c in self.chips:
            if c[1] is None:
                c[1] = self.n + 8

    def show_key(self, label, hold=1.0):
        assert self.words["bottom"] <= paint.KEYS_Y - 10, self.name       # (the words end above the keys' row)
        self.keys = [k for k in self.keys if k[1] >= self.n]
        self.keys.append([self.n, self.n + int(round(hold * FPS)), label])

    # -- the pointer --------------------------------------------------------------------------------------
    def glide(self, pos, seconds=None, speed=900.0):
        """The pointer goes to the canvas' point ``pos`` (a move each frame, the buttons as held)."""
        x0, y0 = self.st.pos
        x1, y1 = float(pos[0]), float(pos[1])
        dist = float(np.hypot(x1 - x0, y1 - y0))
        if seconds is None:
            seconds = min(1.4, max(0.28, 0.22 + dist / speed))
        n = max(2, int(round(seconds * FPS)))
        for i in range(1, n + 1):
            u = minjerk(i / n)
            self.st.move((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u))
            self._dirty = True
            self._frame()

    def to(self, x, y, seconds=None):
        """... to the image's point (x = column, y = row)."""
        self.glide(self.st.xy(x, y), seconds)

    def path(self, points, seconds):
        """The pointer along image points at a steady pace (a trace, a stroke)."""
        pts = [self.st.xy(*p) for p in points]
        seg = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
        total = float(sum(seg)) or 1.0
        n = max(2, int(round(seconds * FPS)))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        for i in range(1, n + 1):
            s = total * i / n
            k = min(len(seg) - 1, int(np.searchsorted(cum, s, side="right") - 1))
            u = 0.0 if seg[k] == 0 else (s - cum[k]) / seg[k]
            self.st.move((pts[k][0] + (pts[k + 1][0] - pts[k][0]) * u, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * u))
            self._dirty = True
            self._frame()

    def press(self, button=None, double=False):
        from stage import LEFT as L
        self.press_at = self.n
        self.st.press(button or L, double=double)
        self._dirty = True
        self.wait(2 / FPS)

    def release(self, button=None):
        from stage import LEFT as L
        self.st.release(button or L)
        self._dirty = True
        self.wait(2 / FPS)

    def click(self, x=None, y=None, seconds=None, pause=0.18, button=None):
        if x is not None:
            self.to(x, y, seconds)
            self.wait(0.08)
        self.press(button)
        self.release(button)
        self.wait(pause)

    def drag(self, x0, y0, x1, y1, seconds=None, hold=0.2):
        self.to(x0, y0)
        self.wait(0.12)
        self.press()
        self.wait(hold)
        self.to(x1, y1, seconds)
        self.wait(0.12)
        self.release()

    def key(self, name, label, hold=1.0, pause=0.35):
        self.show_key(label, hold)
        self.wait(0.1)
        self.st.key(name)
        self._dirty = True
        self.wait(pause)

    # -- stills and cards -----------------------------------------------------------------------------------
    def show(self, image, seconds=0.5):
        """A still (the canvas' size) in place of the image area, cross-faded in; None: the
        program's image area again."""
        self._fade = [self._shown, self.n, max(1, int(round(seconds * FPS)))]
        self.frozen = image
        self._dirty = True

    def card(self, key, picture, place, seconds=0.4):
        """A picture (RGBA) laid over the frame at ``place`` (the frame's pixels), fading in."""
        self.cards[key] = [picture, place, self.n, max(1, int(round(seconds * FPS))), 1]

    def card_off(self, key, seconds=0.3):
        if key in self.cards:
            c = self.cards[key]
            self.cards[key] = [c[0], c[1], self.n, max(1, int(round(seconds * FPS))), -1]

    # -- zooming and moving the image ---------------------------------------------------------------------
    def pinch(self, factor, seconds=1.0, label="pinch"):
        """A pinch on the trackpad: the image zooms by ``factor`` about the pointer."""
        n = max(2, int(round(seconds * FPS)))
        per = factor ** (1.0 / n) - 1.0
        if label:
            self.show_key(label, seconds + 0.5)
        for _ in range(n):
            self.st.pinch(per)
            self._dirty = True
            self._frame()

    def scroll(self, dx, dy, seconds=1.0, label="two-finger scroll", command=False):
        """A scroll gesture of (dx, dy) pixels in all: it moves the zoomed image (with Command: zooms)."""
        n = max(2, int(round(seconds * FPS)))
        if label:
            self.show_key(label, seconds + 0.5)
        self.st.wheel(pixels=(0, 0), phase="ScrollBegin", command=command)
        done = [0.0, 0.0]
        for i in range(1, n + 1):
            u = minjerk(i / n)
            step = (int(round(dx * u - done[0])), int(round(dy * u - done[1])))
            done[0] += step[0]
            done[1] += step[1]
            if step != (0, 0):
                self.st.wheel(pixels=step, phase="ScrollUpdate", command=command)
            self._dirty = True
            self._frame()
        self.st.wheel(pixels=(0, 0), phase="ScrollEnd", command=command)

    # -- the end ------------------------------------------------------------------------------------------
    def close(self, extra=None):
        """End the scene's files -- the plate (its last frames fading to the ground, as its first
        ones came from it), the preview, the samples -- and write its track."""
        if not self.record:
            return None
        k = len(self._late)
        for j, im in enumerate(self._late):
            self._send(im, out=(k - j) / (k + 1.0))
        self._late = []
        for p in (self._plate, self._preview):
            p.stdin.close()
            p.wait()
        n = self.n
        track = {"name": self.name, "kind": self.kind, "kicker": self.kicker, "title": self.title,
                 "steps": self.steps, "frames": n, "duration": n / FPS,
                 "step_times": [[f / FPS, k] for f, k in self.step_times]}
        if extra:
            track.update(extra)
        with open(os.path.join(self.out, "tracks", self.name + ".json"), "w") as f:
            json.dump(track, f, indent=1)
        return track
