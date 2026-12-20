"""The diagrams of part 2, drawn (PIL) from the program's own numbers: the images' sforms, the
ROI's coordinates before and after ROI > Convert, the voxels the program's resampling keeps.
The head behind them is the schematic one of phantom.py, cut where the pictures say. Each
function gives the picture's stages -- stills of the image area's size, one built on the other."""
import numpy as np
from PIL import Image, ImageDraw

import paint
import phantom as P

CW, CH = paint.CANVAS
SS = 2                                      # drawn twice the size, then made smaller: smooth lines
#: what the tissues look like behind a diagram: air, scalp, skull, fluid, grey matter, white matter
TISSUE = np.array([(15, 17, 22), (52, 54, 62), (31, 33, 41), (24, 26, 34), (86, 90, 102), (138, 142, 154)], np.uint8)
VOL, ANA, EPI, ROI = (236, 239, 246), (96, 200, 255), (255, 168, 64), (255, 204, 51)
INNER, OUTER = (120, 184, 255), (255, 142, 176)


class Sheet:
    """A drawing of the image area's size, in its points (drawn SS times larger)."""

    def __init__(self, background=None):
        self.im = background.copy() if background is not None else Image.new("RGB", (CW * SS, CH * SS), (20, 22, 28))
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def copy(self):
        return Sheet(self.im)

    def line(self, pts, fill, width=1.0):
        self.d.line([(x * SS, y * SS) for x, y in pts], fill=fill, width=max(1, int(round(width * SS))), joint="curve")

    def polygon(self, pts, fill=None, outline=None, width=1.0):
        q = [(x * SS, y * SS) for x, y in pts]
        if fill is not None:
            self.d.polygon(q, fill=fill)
        if outline is not None:
            self.d.line(q + [q[0]], fill=outline, width=max(1, int(round(width * SS))), joint="curve")

    def dot(self, x, y, r, fill, outline=None, width=1.0):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=fill, outline=outline,
                       width=max(1, int(round(width * SS))))

    def text(self, x, y, s, size=20, fill=paint.INK, weight=400, mono=False, anchor="l", halo=True):
        if halo:                                # a dark edge: text over a picture
            for dx in (-1.5, 0, 1.5):
                for dy in (-1.5, 0, 1.5):
                    if dx or dy:
                        paint.draw_text(self.d, ((x + dx) * SS, (y + dy) * SS), s, int(size * SS), fill=(14, 16, 20, 210),
                                        weight=weight, mono=mono, anchor=anchor)
        return paint.draw_text(self.d, (x * SS, y * SS), s, int(size * SS), fill=fill, weight=weight, mono=mono,
                               anchor=anchor) / SS

    def label(self, x, y, s, size=20, fill=paint.INK, weight=700, anchor="l"):
        """Text on a dark plate of its own (over a busy picture)."""
        w = paint.text_width(s, int(size * SS), weight) / SS
        left = x - (w / 2 if anchor == "m" else w if anchor == "r" else 0)
        self.box(left - 10, y - size * 0.95 - 4, left + w + 10, y + size * 0.38 + 4, radius=7, fill=(18, 20, 26, 226),
                 outline=(70, 76, 90, 255), width=1.0)
        return self.text(x, y, s, size, fill=fill, weight=weight, anchor=anchor, halo=False)

    def box(self, x0, y0, x1, y1, radius=10, fill=(22, 24, 30, 236), outline=(96, 102, 118, 255), width=1.5):
        self.d.rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], radius=radius * SS, fill=fill, outline=outline,
                                 width=max(1, int(round(width * SS))))

    def arrow(self, a, b, fill, width=2.0, head=9.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = (b - a) / max(1e-9, np.hypot(*(b - a)))
        n = np.array([-u[1], u[0]])
        self.line([tuple(a), tuple(b - u * head * 0.8)], fill, width)
        self.polygon([tuple(b), tuple(b - u * head + n * head * 0.5), tuple(b - u * head - n * head * 0.5)], fill=fill)

    def done(self):
        return self.im.resize((CW, CH), Image.LANCZOS)


class Plane:
    """A cut of the head at height ``z0`` (mm, frame A), seen from above: x to the right, y up;
    ``centre`` (x, y) at the picture's middle, ``ppm`` points a millimetre."""

    def __init__(self, z0, centre, ppm):
        self.z0, self.ppm = float(z0), float(ppm)
        self.x0 = centre[0] - CW / 2 / ppm
        self.y1 = centre[1] + CH / 2 / ppm

    def xy(self, x, y):
        return (float(x) - self.x0) * self.ppm, (self.y1 - float(y)) * self.ppm

    def background(self):
        xs = self.x0 + (np.arange(CW) + 0.5) / self.ppm
        ys = self.y1 - (np.arange(CH) + 0.5) / self.ppm
        X, Y = np.meshgrid(xs, ys)
        t = P.tissue(np.stack([X, Y, np.full(X.shape, self.z0)], axis=-1).reshape(-1, 3)).reshape(CH, CW)
        return Image.fromarray(TISSUE[t]).resize((CW * SS, CH * SS), Image.BILINEAR)

    # a grid's voxels in this plane: ``vox2mm`` takes 0-based voxel indices to mm
    def _rows(self, vox2mm):
        inv = np.linalg.inv(np.asarray(vox2mm, float))
        return [(inv[a, :2], inv[a, 2] * self.z0 + inv[a, 3]) for a in range(3)]      # index a = g . (x, y) + c

    def lattice(self, sheet, vox2mm, fill, width=1.0):
        """The grid's voxel boundaries (those of its first two indices) across the picture."""
        corners = [(self.x0, self.y1), (self.x0 + CW / self.ppm, self.y1), (self.x0, self.y1 - CH / self.ppm),
                   (self.x0 + CW / self.ppm, self.y1 - CH / self.ppm)]
        far = np.hypot(CW, CH) / self.ppm
        mid = np.array([self.x0 + CW / 2 / self.ppm, self.y1 - CH / 2 / self.ppm])
        for g, c in self._rows(vox2mm)[:2]:
            vals = [g @ np.array(q) + c for q in corners]
            t = np.array([-g[1], g[0]]) / np.hypot(*g)
            for b in np.arange(np.floor(min(vals)) - 0.5, np.ceil(max(vals)) + 1.0):
                p0 = mid + g * (b - c - g @ mid) / (g @ g)       # the boundary's point nearest the picture's middle
                sheet.line([self.xy(*(p0 - far * t)), self.xy(*(p0 + far * t))], fill, width)

    def cell(self, vox2mm, i, j):
        """The corners (the picture's points) of the voxel with 0-based indices (i, j) in this plane."""
        (gi, ci), (gj, cj) = self._rows(vox2mm)[:2]
        A = np.array([gi, gj])
        out = []
        for di, dj in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            q = np.linalg.solve(A, np.array([i + di - ci, j + dj - cj]))
            out.append(self.xy(*q))
        return out

    def index(self, vox2mm, x, y):
        """The 1-based voxel indices of the grid at the plane's point (x, y)."""
        q = np.linalg.inv(np.asarray(vox2mm, float)) @ np.array([x, y, self.z0, 1.0])
        return tuple(int(v) for v in np.floor(q[:3] + 0.5) + 1)


def _legend(sheet, items, x=22, y=22):
    w = 30 + max(paint.text_width(t, 19) for _, t in items) + 64
    sheet.box(x, y, x + w, y + 20 + 30 * len(items))
    for k, (color, text) in enumerate(items):
        yy = y + 26 + 30 * k
        sheet.line([(x + 18, yy), (x + 54, yy)], color + (255,), 3)
        sheet.text(x + 66, yy + 7, text, 19, halo=False)


# ---------------------------------------------------------------------------------------------------
# every image has its own grid
# ---------------------------------------------------------------------------------------------------
def grids(world, coords, slice_k):
    """Stages: [the volume's grid and the ROI's voxels, + the anatomy's grid, + the scan's, + one
    point's indices in the three, + how one grid's indices become another's]; and the facts
    {'volume': (i, j, k), 'anatomy': ..., 'epi': ...}: that point's 1-based indices."""
    sf = world.sform
    z0 = float(sf["volume"][2, 2] * (slice_k - 1) + sf["volume"][2, 3])
    sel = coords[:, coords[2] == slice_k]
    mm = sel[:2] - 1.0 + sf["volume"][:2, 3:4]            # (the volume's grid: 1 mm, along the axes)
    centre = (float(mm[0].mean()) + 2.0, float(mm[1].mean()) + 1.0)
    pl = Plane(z0, centre, 17.0)
    base = Sheet(pl.background())
    pl.lattice(base, sf["volume"], VOL + (30,), 0.6)
    for x, y in zip(sel[0], sel[1]):
        base.polygon(pl.cell(sf["volume"], x - 1, y - 1), fill=ROI + (235,))
    s1 = base.copy()
    _legend(s1, [(VOL, "volume · 1 mm"), (ROI, "V1's voxels in slice %d" % slice_k)])
    s2 = base.copy()
    pl.lattice(s2, sf["anatomy"], ANA + (150,), 1.4)
    s3 = s2.copy()
    pl.lattice(s3, sf["epi"], EPI + (175,), 1.6)
    _legend(s2, [(VOL, "volume · 1 mm"), (ANA, "anatomy · 2.5 mm"), (ROI, "V1's voxels in slice %d" % slice_k)])
    items = [(VOL, "volume · 1 mm"), (ANA, "anatomy · 2.5 mm"), (EPI, "epi, the scan · 3 mm"),
             (ROI, "V1's voxels in slice %d" % slice_k)]
    s4 = s3.copy()
    _legend(s3, items)
    # one voxel of the ROI, about the middle of its run, and the three voxels that hold its centre
    k = int(np.argsort(sel[0])[len(sel[0]) // 2])
    px, py = float(mm[0][k]), float(mm[1][k])
    facts = {}
    for name, color, w in (("epi", EPI, 3.0), ("anatomy", ANA, 3.0), ("volume", VOL, 2.5)):
        idx = pl.index(sf[name], px, py)
        facts[name] = idx
        s4.polygon(pl.cell(sf[name], idx[0] - 1, idx[1] - 1), outline=color + (255,), width=w)
    cx, cy = pl.xy(px, py)
    s4.dot(cx, cy, 4.5, (20, 22, 28, 255), outline=(255, 255, 255, 255), width=1.5)
    _legend(s4, items)
    # the point's card: beside it, away from the ROI's run
    left = cx - 400 > 30
    bx, by = (cx - 400 if left else cx + 70), max(170, min(CH - 330, cy - 235))
    s4.box(bx, by, bx + 330, by + 172)
    s4.text(bx + 18, by + 34, "one point of cortex, three addresses", 18, fill=paint.MUTED, halo=False)
    for n, (name, color) in enumerate((("volume", VOL), ("anatomy", ANA), ("epi", EPI))):
        yy = by + 72 + 36 * n
        s4.text(bx + 18, yy, name, 22, fill=color, weight=700, halo=False)
        s4.text(bx + 312, yy, "%4d %4d %4d" % facts[name], 22, mono=True, anchor="r", halo=False)
    s4.line([(bx + (330 if left else 0), by + 120), (cx + (-8 if left else 8), cy)], (255, 255, 255, 170), 1.2)
    s5 = s4.copy()
    w, h = 760, 132
    x0, y0 = (CW - w) / 2, CH - h - 22
    s5.box(x0, y0, x0 + w, y0 + h)
    s5.text(x0 + 24, y0 + 44, "mm  =  sform · S · index", 24, mono=True, halo=False)
    s5.text(x0 + w - 24, y0 + 44, "every aligned image (sform_code 1)", 18, fill=paint.MUTED, anchor="r", halo=False)
    s5.text(x0 + 24, y0 + 84, "base2roi  =  inv(roi.xform · S) · base.sform · S", 24, mono=True, fill=ROI, halo=False)
    s5.text(x0 + 24, y0 + 114, "S takes one off each index: voxels are counted from 1, the matrices count from 0",
            17, fill=paint.MUTED, halo=False)
    return [s.done() for s in (s1, s2, s3, s4, s5)], facts


# ---------------------------------------------------------------------------------------------------
# a flat map's pixel is a line through the cortex
# ---------------------------------------------------------------------------------------------------
def depth(world, before, after, row=102, slice_k=89):
    """Stages: [the cortex in the volume's grid, + the flat map's pixels as lines through it,
    + the voxels drawing took (``before``: the ROI's coordinates), + those the projection through
    depth added (``after``)]. The cut is the volume's slice ``slice_k``, in which the lines of the
    flat map's row ``row`` (0-based) lie."""
    from world import FLAT_SHAPE
    sf = world.sform["volume"]
    z0 = float(sf[2, 2] * (slice_k - 1) + sf[2, 3])
    theta, phi = world.patch_grid(*FLAT_SHAPE)
    th, ph = theta[row], phi[row]
    inner, outer = P.sheet(th, ph, 0.0), P.sheet(th, ph, 1.0)                   # mm, a point a pixel
    assert np.all(np.abs(np.concatenate([inner[:, 2], outer[:, 2]]) - z0) < 0.5), "the lines leave the slice"
    sel = before[:, before[2] == slice_k]
    cols = np.arange(FLAT_SHAPE[1])
    mid = (inner + outer) / 2
    xs = sel[0] - 1.0 + sf[0, 3]
    ys = sel[1] - 1.0 + sf[1, 3]
    c0 = int(np.argmin(np.abs(cols - 108)))                                     # (about the middle of the map)
    pl = Plane(z0, (float(mid[c0, 0]), float(mid[c0, 1])), 44.0)
    base = Sheet(pl.background())
    pl.lattice(base, sf, VOL + (78,), 0.9)
    s1 = base.copy()
    u = (outer[c0] - inner[c0])[:2]
    u = u / np.hypot(*u)
    for text, at in (("white matter", inner[c0][:2] - 2.4 * u), ("grey matter", mid[c0][:2]),
                     ("fluid", outer[c0][:2] + 1.5 * u)):
        x, y = pl.xy(*at)
        s1.label(x, y + 8, text, 21, fill=(226, 229, 238), anchor="m")
    s1.label(26, CH - 26, "the squares: the volume's voxels, 1 mm", 19, fill=paint.MUTED, weight=400)

    def inside(p):
        x, y = pl.xy(p[0], p[1])
        return -40 < x < CW + 40 and -40 < y < CH + 40
    shown = [c for c in cols if inside(mid[c])]
    s2 = base.copy()
    for c in shown:
        s2.line([pl.xy(*inner[c][:2]), pl.xy(*outer[c][:2])], (255, 255, 255, 120), 1.1)
    s2.line([pl.xy(*inner[c][:2]) for c in shown], INNER + (255,), 2.6)
    s2.line([pl.xy(*outer[c][:2]) for c in shown], OUTER + (255,), 2.6)
    a, b = shown[len(shown) // 5], shown[(4 * len(shown)) // 5]
    x, y = pl.xy(*(inner[a][:2] - 0.75 * u))
    s2.label(x, y + 7, "depth 0 · the white-matter boundary", 20, fill=INNER, anchor="m")
    x, y = pl.xy(*(outer[b][:2] + 0.75 * u))
    s2.label(x, y + 7, "depth 1 · the pial surface", 20, fill=OUTER, anchor="m")
    s3 = s2.copy()
    s4 = s2.copy()
    s2.label(26, CH - 26, "one line for each pixel of the flat map's row %d" % (row + 1), 19, fill=paint.MUTED, weight=400)

    def voxels(sheet, coords, fill, outline, width):
        s = coords[:, coords[2] == slice_k]
        for x, y in zip(s[0], s[1]):
            sheet.polygon(pl.cell(sf, x - 1, y - 1), fill=fill, outline=outline, width=width)
        return s.shape[1]
    voxels(s3, before, ROI + (70,), ROI + (255,), 2.0)
    for c in shown:
        s3.dot(*pl.xy(*mid[c][:2]), 2.6, ROI + (255,))
    s3.label(26, CH - 26, "drawn at depth 0.5: one voxel deep, %d voxels in all" % before.shape[1], 19, fill=ROI)
    voxels(s4, after, ROI + (58,), ROI + (150,), 1.2)
    voxels(s4, before, ROI + (60,), ROI + (255,), 2.0)
    s4.label(26, CH - 26, "projected through depth: %d voxels in all" % after.shape[1], 19, fill=ROI)
    return [s.done() for s in (s1, s2, s3, s4)]


# ---------------------------------------------------------------------------------------------------
# shown on another grid
# ---------------------------------------------------------------------------------------------------
def counts(coords, xform, input_vox, output_vox):
    """What xformROIcoords counts (render/rois.py xform_roi_coords, the same steps): {(i, j, k):
    how many of the ROI's sample points fell in that voxel of the new grid}, and how many points
    a voxel of the ROI is given along each axis."""
    from mrpytools.mlab import mcolon, mround
    coords = np.asarray(coords, float)
    iv, ov = np.ravel(np.asarray(input_vox, float)), np.ravel(np.asarray(output_vox, float))
    samp = np.ceil(iv / ov) * 4
    samp = 2 * np.floor(samp / 2) + 1
    offs = [mcolon(-.5 + 1 / (2 * s), 1 / s, .5 - 1 / (2 * s)).ravel() for s in samp]
    out = {}
    for xo in offs[0]:
        for yo in offs[1]:
            for zo in offs[2]:
                t = coords.copy()
                t[0] += xo
                t[1] += yo
                t[2] += zo
                sub = mround((np.asarray(xform, float) @ t)[:3]).astype(int)
                u, n = np.unique(sub, axis=1, return_counts=True)
                for q, m in zip(u.T, n):
                    out[tuple(q)] = out.get(tuple(q), 0) + int(m)
    return out, tuple(int(s) for s in samp)


def resample(coords, roi2base, roi_vox, base_vox, kept):
    """Stages: [the ROI's voxels lying in one slice of the coarser grid, + a voxel's lattice of
    points, + what each new voxel caught, + the ones kept]; facts {'slice', 'touched', 'kept',
    'points'}. ``kept``: the program's answer (get_roi_base_coords), 4 x M."""
    caught, samp = counts(coords, roi2base, roi_vox, base_vox)
    kept = {tuple(int(q) for q in c) for c in np.asarray(kept)[:3].T}
    assert kept <= set(caught)
    worst = min(caught[q] for q in kept)
    assert all(n <= worst for q, n in caught.items() if q not in kept), "not the best-covered voxels"
    full = float(np.prod(samp) * np.prod(base_vox) / np.prod(roi_vox))          # points that fill a new voxel
    ks = [q[2] for q in kept]
    k0 = max(set(ks), key=ks.count)
    here = {q: n for q, n in caught.items() if q[2] == k0}
    ii, jj = [q[0] for q in here], [q[1] for q in here]
    # a window of the slice, WI x WJ voxels: the one that holds the most of what was touched
    WI, WJ = 12, 8
    best = None
    for a in range(min(ii) - 1, max(max(ii) - WI + 2, min(ii)) + 1):
        for b in range(min(jj) - 1, max(max(jj) - WJ + 2, min(jj)) + 1):
            n = sum((2 if q in kept else 1) for q in here if a <= q[0] < a + WI and b <= q[1] < b + WJ)
            if best is None or n > best[0]:
                best = (n, a, b)
    i0, j0 = best[1], best[2]
    i1, j1 = i0 + WI - 1, j0 + WJ - 1
    here = {q: n for q, n in here.items() if i0 <= q[0] <= i1 and j0 <= q[1] <= j1}
    cell = min((CW - 80) / (i1 - i0 + 1), (CH - 150) / (j1 - j0 + 1))
    ox = (CW - cell * (i1 - i0 + 1)) / 2
    oy = 60 + (CH - 150 - cell * (j1 - j0 + 1)) / 2

    def at(i, j):                               # the new grid's index (i, j) -> the picture: i right, j up
        return ox + (i - i0 + 0.5) * cell, oy + (j1 - j + 0.5) * cell

    def frame():
        s = Sheet()
        for i in range(i0, i1 + 2):
            x = ox + (i - i0) * cell
            s.line([(x, oy), (x, oy + (j1 - j0 + 1) * cell)], EPI + (120,), 1.2)
        for j in range(j0, j1 + 2):
            y = oy + (j - j0) * cell
            s.line([(ox, y), (ox + (i1 - i0 + 1) * cell, y)], EPI + (120,), 1.2)
        return s
    t = np.asarray(roi2base, float) @ np.asarray(coords, float)
    lying = ((np.abs(t[2] - k0) <= 0.5) & (t[0] > i0 - 0.5) & (t[0] < i1 + 0.5) & (t[1] > j0 - 0.5)
             & (t[1] < j1 + 0.5))
    half = 0.5 * np.asarray(roi2base, float)[:2, :2]                             # a voxel's half sides, in the new grid

    def small(s, color):
        for x, y in zip(t[0][lying], t[1][lying]):
            c = np.array([x, y])
            pts = [c + half @ np.array(q) for q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            s.polygon([at(*p) for p in pts], outline=color, width=0.9)
    s1 = frame()
    small(s1, ROI + (200,))
    s1.text(ox, 42, "the scan's grid: part of slice %d" % k0, 22, fill=EPI, weight=700, halo=False)
    s1.text(ox + (i1 - i0 + 1) * cell, 42, "the ROI's own voxels that lie in it", 22, fill=ROI, weight=700,
            anchor="r", halo=False)
    # one voxel's points: one that lies across a boundary of the new grid
    idx = np.nonzero(lying)[0]
    frac = np.abs((t[:2, idx] - np.floor(t[:2, idx])) - 0.5).max(axis=0)
    pick = idx[int(np.argmin(np.abs(frac - 0.0)))]
    s2 = frame()
    small(s2, ROI + (90,))
    from mrpytools.mlab import mcolon
    off = mcolon(-.5 + 1 / (2 * samp[0]), 1 / samp[0], .5 - 1 / (2 * samp[0])).ravel()
    big = 190.0 / (cell / 3)                     # the picked voxel, drawn 190 points wide beside itself
    c = t[:2, pick]
    px, py = at(*c)
    bx = px + (230 if px < CW / 2 else -230)
    by = max(230, min(CH - 290, py + (150 if py < CH / 2 else -150)))
    s2.dot(px, py, cell / 4, None, outline=(255, 255, 255, 255), width=1.6)
    s2.line([(px, py), (bx, by)], (255, 255, 255, 110), 1.0)
    R = cell / 3 * big / 2 * 1.55
    s2.dot(bx, by, R, (20, 22, 28, 250), outline=(255, 255, 255, 220), width=1.6)

    def zoomed(p):                              # a point of the new grid, in the magnified picture
        x, y = at(*p)
        return bx + (x - px) * big, by + (y - py) * big
    for b in (np.floor(c[0]) + 0.5, np.floor(c[0]) - 0.5, np.floor(c[0]) + 1.5):   # the new grid's boundaries there
        a0, a1 = zoomed((b, c[1] - 1)), zoomed((b, c[1] + 1))
        if abs(a0[0] - bx) < R * 0.98:
            hh = np.sqrt(max(0.0, R * R - (a0[0] - bx) ** 2))
            s2.line([(a0[0], by - hh), (a0[0], by + hh)], EPI + (230,), 1.8)
    for b in (np.floor(c[1]) + 0.5, np.floor(c[1]) - 0.5, np.floor(c[1]) + 1.5):
        a0 = zoomed((c[0], b))
        if abs(a0[1] - by) < R * 0.98:
            hh = np.sqrt(max(0.0, R * R - (a0[1] - by) ** 2))
            s2.line([(bx - hh, a0[1]), (bx + hh, a0[1])], EPI + (230,), 1.8)
    s2.polygon([zoomed(c + half @ np.array(q)) for q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], outline=ROI + (255,), width=2.0)
    palette = [(255, 204, 51), (120, 220, 160), (170, 160, 255), (255, 140, 140)]
    seen = {}
    for a in off:
        for b in off:
            p = c + 2 * half @ np.array([a, b])
            key = (int(np.floor(p[0] + 0.5)), int(np.floor(p[1] + 0.5)))
            color = seen.setdefault(key, palette[len(seen) % len(palette)])
            s2.dot(*zoomed(p), 5.0, color + (255,))
    s2.label(bx, by + R + 34, "%d × %d × %d points in each voxel" % samp, 21, anchor="m")
    s2.label(bx, by + R + 70, "the colour: the scan's voxel each lands in", 19, fill=paint.MUTED, weight=400, anchor="m")
    s2.text(ox, 42, "the scan's grid: part of slice %d" % k0, 22, fill=EPI, weight=700, halo=False)

    def shaded(s, mark):
        for (i, j, _), n in here.items():
            x, y = at(i, j)
            share = n / full
            s.polygon([(x - cell / 2, y - cell / 2), (x + cell / 2, y - cell / 2), (x + cell / 2, y + cell / 2),
                       (x - cell / 2, y + cell / 2)], fill=EPI + (int(40 + 200 * min(1.0, share)),))
        small(s, ROI + (70,))
        for (i, j, k), n in here.items():
            x, y = at(i, j)
            is_kept = (i, j, k) in kept
            if mark and is_kept:
                s.polygon([(x - cell / 2 + 2, y - cell / 2 + 2), (x + cell / 2 - 2, y - cell / 2 + 2),
                           (x + cell / 2 - 2, y + cell / 2 - 2), (x - cell / 2 + 2, y + cell / 2 - 2)],
                          outline=(255, 255, 255, 255), width=3.0)
            share = 100.0 * n / full
            s.text(x, y + 8, "100" if share > 99.95 else "%.1f" % share, 22, weight=700, mono=True, anchor="m",
                   fill=(255, 255, 255) if (not mark or is_kept) else (176, 160, 136), halo=False)
    s3 = frame()
    shaded(s3, False)
    s3.text(ox, 42, "how full the ROI's points leave each voxel of the scan, in percent", 22, fill=EPI, weight=700,
            halo=False)
    s4 = frame()
    shaded(s4, True)
    n_kept = sum(1 for q in here if q in kept)
    s4.text(ox, 42, "kept: the fullest", 22, fill=(255, 255, 255), weight=700, halo=False)
    s4.text(ox + (i1 - i0 + 1) * cell, 42, "%d of the %d voxels touched here" % (n_kept, len(here)), 22,
            fill=paint.MUTED, anchor="r", halo=False)
    facts = {"slice": k0, "touched": len(caught), "kept": len(kept), "points": samp, "least": worst / full}
    return [s.done() for s in (s1, s2, s3, s4)], facts


# ---------------------------------------------------------------------------------------------------
# to remember
# ---------------------------------------------------------------------------------------------------
def keys_sheet():
    """The keys and menu items of part 1, as a table."""
    s = Sheet()
    rows = [("Polygon, line", "drag a corner · drag an edge: a new corner · Backspace"),
            ("", "arrow keys: 1 screen pixel · with Shift: 10 · Return applies"),
            ("Closed outline", "click the first corner · drag inside: all of it moves"),
            ("Freehand", "ROI > Create > Freehand · trace, let go, then edit"),
            ("Brush", "[  ]  size · Alt (Option): unpaint · Backspace: the last stroke"),
            ("", "ROI > Subtract > Brush: the eraser"),
            ("Tint", "F hides and shows it · the status bar counts the pixels"),
            ("Zoom", "pinch · Command-scroll · wheel · View > Zoom to Fit"),
            ("Pan", "two-finger scroll · Space-drag · middle button"),
            ("Neighbours", "ROI > Draw Around Other ROIs"),
            ("Surface", "M picks a point up, a click puts it down · Alt-click fills"),
            ("On a Mac", "Backspace is the delete key · Alt is Option")]
    s.text(44, 70, "Keys and menus", 34, weight=700, halo=False)
    y = 124
    for key, what in rows:
        if key:
            y += 11
            s.line([(44, y - 34), (CW - 44, y - 34)], (255, 255, 255, 28), 1.0)
            s.text(44, y, key, 25, fill=paint.ACCENT, weight=700, halo=False)
        assert 280 + paint.text_width(what, 25) <= CW - 30, what
        s.text(280, y, what, 25, halo=False)
        y += 47
    assert y - 47 <= CH - 24, y                 # (the last row is on the sheet)
    return s.done()
