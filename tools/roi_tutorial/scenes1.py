"""Part 1 of the tutorial -- drawing: one function a scene. Each takes the director (its stage
is the program's window on the synthetic session, the flat map shown) and plays the scene: the
menu items, clicks, drags and keys a user would give. The scenes run in order: each leaves its
ROI behind for the next (V1, V2d, V2v, V3v, V3d on the flat map; one more on the surface)."""
import numpy as np

from world import World

B = World.border                      # the row of an area border of the made-up map at a column

PART = "PART 1 · DRAWING"

META = {
    "s01_polygon": dict(
        kicker=PART + " · 1 / 7", title="Polygon: every corner is a handle",
        steps=["ROI > Create > Polygon: name the ROI, then click the corners",
               "Drag a corner to move it",
               "Drag an edge to pull a new corner out of it",
               "Backspace (delete, on a Mac) removes the corner under the pointer",
               "The tint is what Return will take, the status bar counts it; F hides it",
               "Return applies the outline to the ROI"]),
    "s02_zoom": dict(
        kicker=PART + " · 2 / 7", title="Zoom and pan, also in the middle of a drawing",
        steps=["Pinch to zoom about the pointer (or scroll with Command held, or turn a mouse's wheel)",
               "A two-finger scroll moves the zoomed image",
               "So does a drag with Space held, or with the middle button",
               "View > Zoom to Fit shows the whole image again; the outline is still there"]),
    "s03_move": dict(
        kicker=PART + " · 3 / 7", title="Close the outline, move all of it",
        steps=["A click on the first corner closes the outline",
               "Drag inside a closed outline: all of it moves",
               "The arrow keys nudge it by one screen pixel; with Shift, by ten",
               "With the pointer on a corner, the arrows move that corner alone",
               "Return applies it"]),
    "s04_freehand": dict(
        kicker=PART + " · 4 / 7", title="Freehand: trace it, then edit it",
        steps=["ROI > Create > Freehand: hold the button and trace the outline",
               "Let go: the outline closes, with a corner wherever the trace bends",
               "From here it is a polygon: drag, add or remove corners",
               "Return applies it"]),
    "s05_brush": dict(
        kicker=PART + " · 5 / 7", title="Brush and eraser",
        steps=["ROI > Add > Brush: paint with the button held",
               "] and [ change the brush's size",
               "With Alt (Option, on a Mac) or Command held, the brush unpaints",
               "Backspace takes back the last stroke; Return applies what is painted",
               "ROI > Subtract > Brush is the eraser: it takes voxels out of the ROI"]),
    "s07_surface": dict(
        kicker=PART + " · 7 / 7", title="On a surface: M picks up a point",
        steps=["On a surface the polygon's corners are vertices: click around the area, the boundary follows the mesh",
               "M picks up the boundary point nearest the pointer",
               "It goes with the pointer, and the surface can still be turned; a click puts it down",
               "Alt-click (Option, on a Mac) or Command-click inside the boundary fills it"]),
    "s06_around": dict(
        kicker=PART + " · 6 / 7", title="Draw around the other ROIs",
        steps=["Tick ROI > Draw Around Other ROIs",
               "Now draw generously, right across the neighbour",
               "The tint leaves out what the other ROIs shown already hold; the count says how much",
               "Return: the new ROI ends exactly where its neighbour begins"]),
}


def s01_polygon(d):
    st = d.st
    d.wait(1.0)
    d.step(1)
    d.menu("ROI", "Create", "Polygon")
    st.start("polygon", 1, create=True, name="V1", color="white")
    d.dirty()
    d.wait(0.9)
    for x, y in [(6, 77.5), (84, 74), (140, 59), (196, 55), (197, 111), (150, 105), (6, 110)]:
        d.click(x, y)
    tool = st.w._tool
    assert len(tool._pts) == 7
    d.wait(0.7)
    d.step(2)
    d.wait(0.6)
    d.drag(150, 105, 150, 115)
    assert len(tool._pts) == 7 and np.allclose(tool._pts[5], (150, 115), atol=0.3), tool._pts
    d.wait(0.8)
    d.step(3)
    d.wait(0.6)
    d.drag(78, 112.5, 78, 118)                 # (the bottom edge, between its corners at 150 and 6)
    assert len(tool._pts) == 8, tool._pts
    d.wait(0.8)
    d.step(4)
    d.to(140, 59)
    d.wait(0.6)
    assert tool.hot_corner == 2
    d.key("backspace", "Backspace", pause=0.9)
    assert len(tool._pts) == 7, tool._pts
    d.wait(0.5)
    d.step(5)
    d.to(6, 110)                               # (on a corner the outline does not run on to the pointer)
    d.wait(1.3)
    d.key("f", "F", pause=1.1)
    assert "shows" in st.count_text
    d.key("f", "F", pause=0.9)
    assert "hides" in st.count_text
    d.step(6)
    d.wait(0.6)
    st.memo["V1_pixels"] = int(st.w._fill_count)        # (part 2 says how many pixels the outline took)
    d.key("enter", "Return", pause=0.6)
    _made(st, "V1")
    d.menu_off()
    d.glide(st.xy(120, 150), 0.7)
    d.wait(1.6)


def s02_zoom(d):
    st = d.st
    d.wait(0.8)
    d.menu("ROI", "Create", "Polygon")
    st.start("polygon", 1, create=True, name="V2d", color="magenta")
    d.dirty()
    d.wait(0.7)
    d.to(30, 66)
    d.wait(0.3)
    d.step(1)
    d.wait(0.4)
    d.pinch(2.5, 1.5)
    assert abs(st.iv.zoom - 2.5) < 0.01
    d.wait(0.8)
    d.click(26, 54)
    d.click(24, 75.2)
    d.click(84, 72)
    d.wait(0.4)
    d.step(2)
    d.wait(0.4)
    d.scroll(-1177, 0, 1.7)
    d.wait(0.5)
    d.click(194, 53)
    d.wait(0.3)
    d.step(3)
    d.wait(0.4)
    d.show_key("Space", 2.2)
    d.wait(0.25)
    st.space(True)
    d.dirty()
    d.glide((560, 300), 0.5)
    d.wait(0.2)
    d.press()
    d.glide((560, 590), 0.9)
    d.wait(0.15)
    d.release()
    st.space(False)
    d.dirty()
    d.wait(0.5)
    d.click(192, 19)
    d.wait(0.4)
    d.step(4)
    d.menu("View", "Zoom to Fit")
    d.wait(0.5)
    st.zoom(None)
    d.dirty()
    d.wait(1.0)
    assert st.iv.zoom == 1.0
    d.click(120, 37)
    d.click(60, 48.5)
    assert len(st.w._tool._pts) == 7
    d.wait(0.4)
    d.key("enter", "Return", pause=0.6)
    _made(st, "V2d")
    d.menu_off()
    d.glide(st.xy(120, 150), 0.7)
    d.wait(1.5)


def s03_move(d):
    st = d.st
    d.wait(0.8)
    d.menu("ROI", "Create", "Polygon")
    st.start("polygon", 1, create=True, name="V2v", color="magenta")
    d.dirty()
    d.wait(0.6)
    px = 1.0 / st.iv.pixels_per_unit()[0]      # a screen pixel, in the image's pixels (the arrow keys' step)
    right = [(8, 112), (78, 119.7), (150, 116.7), (195, 113), (195, 148.5), (120, 149), (60, 143.5), (10, 133)]
    off = (7, -6)                              # (clicked this far from where they belong ...
    clicked = [(x + off[0], y + off[1] - (20 * px if k == 6 else 0)) for k, (x, y) in enumerate(right)]
    for x, y in clicked:                       #  ... and one corner twenty screen pixels too high)
        d.click(x, y, pause=0.1)
    tool = st.w._tool
    d.wait(0.3)
    d.step(1)
    d.to(*clicked[0])
    d.wait(0.5)
    d.press()
    d.release()
    assert tool._closed and len(tool._pts) == 8
    d.wait(0.9)
    d.step(2)
    d.to(104, 126)
    d.wait(0.5)
    assert tool.hot_inside
    d.press()
    d.wait(0.2)
    d.to(98, 130, 0.9)                         # (6 to the left, 4 down: (1, -2) is left to do)
    d.wait(0.15)
    d.release()
    assert np.allclose(tool._pts[0], (9, 110), atol=0.2), tool._pts[0]
    d.wait(0.8)
    d.step(3)
    d.wait(0.5)
    d.key("shift+down", "Shift ↓", hold=0.9, pause=0.9)        # ten screen pixels: 2.2 of the image's
    for _ in range(5):                                         # five times one: 1.1
        d.key("left", "←", hold=0.5, pause=0.32)
    assert np.allclose(tool._pts[0], right[0], atol=0.3), tool._pts[0]
    d.step(4)
    d.to(*tool._pts[6])
    d.wait(0.6)
    assert tool.hot_corner == 6
    before = [tuple(q) for q in tool._pts]
    d.key("shift+down", "Shift ↓", hold=0.9, pause=0.8)
    d.key("shift+down", "Shift ↓", hold=0.9, pause=0.8)
    moved = [k for k, (q, r) in enumerate(zip(before, tool._pts)) if not np.allclose(q, r)]
    assert moved == [6] and np.allclose(tool._pts[6], right[6], atol=0.3), (moved, tool._pts[6])
    d.wait(0.5)
    d.step(5)
    d.wait(0.4)
    d.key("enter", "Return", pause=0.6)
    _made(st, "V2v")
    d.menu_off()
    d.glide(st.xy(120, 80), 0.7)
    d.wait(1.5)


def _made(st, name):
    """The scene's ROI exists and holds voxels."""
    from mrpytools.core.view import view_get
    r = view_get(st.v, "roiNum", name)
    assert r and np.asarray(view_get(st.v, "roiCoords", int(r))).shape[1] > 100, name
    assert st.w._tool is None


def _smooth(points, per=6):
    """A curve through ``points`` (Catmull-Rom), ``per`` points a span."""
    p = np.asarray(points, float)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for k in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[k - 1], p[k], p[k + 1], p[k + 2]
        for t in np.arange(per) / per:
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2])
    return [tuple(q) for q in out]


def s04_freehand(d):
    st = d.st
    d.wait(0.8)
    d.step(1)
    d.menu("ROI", "Create", "Freehand")
    st.start("freehand", 1, create=True, name="V3v", color="black")
    d.dirty()
    d.wait(0.8)
    # (it runs past the map's right end, and leaves out the map's lower right: the brush's work)
    trace = _smooth([(12, 136), (38, 142.5), (60, 146.5), (90, 149.5), (120, 151), (160, 150.6), (188, 150.4),
                     (199, 151.5), (200, 156), (192, 159), (182, 158.5), (160, 160), (140, 168), (128, 178),
                     (112, 178.5), (95, 174), (75, 168), (55, 160), (35, 150), (20, 142), (13, 138)])
    d.to(*trace[0])
    d.wait(0.4)
    d.press()
    d.path(trace, 5.2)
    d.wait(0.5)
    d.step(2)
    d.wait(0.3)
    d.release()
    assert st.w._tool._closed and len(st.w._tool._pts) > 8
    d.wait(1.6)
    d.step(3)
    pts = np.asarray(st.w._tool._pts, float)   # the corners the trace became
    k = int(np.argmin(np.hypot(pts[:, 0] - 128, pts[:, 1] - 178)))
    d.drag(pts[k][0], pts[k][1], pts[k][0] + 3, pts[k][1] + 2.5)
    st.memo["V3v"] = np.asarray(st.w._tool._pts, float)     # (the brush scene adds what it left out)
    d.wait(0.9)
    d.step(4)
    d.wait(0.4)
    d.key("enter", "Return", pause=0.6)
    _made(st, "V3v")
    d.menu_off()
    d.glide(st.xy(120, 100), 0.7)
    d.wait(1.5)


def _stroke(d, points, seconds, alt=False):
    st = d.st
    d.to(*points[0])
    d.wait(0.2)
    if alt:
        d.show_key("Alt / Option", seconds + 0.9)
        st.mods[0] = True
        d.wait(0.3)
    d.press()
    d.path(points, seconds)
    d.release()
    if alt:
        d.wait(0.2)
        st.mods[0] = False


def _voxels(st, name):
    from mrpytools.core.view import view_get
    return int(np.asarray(view_get(st.v, "roiCoords", int(view_get(st.v, "roiNum", name)))).shape[1])


def overlay_on_flat(st):
    """The flat map's pixels that show the made-up map (those whose place at the middle of the
    cortex lies in a voxel of the scan that has a value): rows x columns, bool."""
    import phantom as P
    from world import FLAT_SHAPE
    w = st.world
    theta, phi = w.patch_grid(*FLAT_SHAPE)
    mm = P.sheet(theta, phi, 0.5)
    q = np.linalg.inv(w.sform["epi"])
    ijk = np.rint(mm @ q[:3, :3].T + q[:3, 3]).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(w.angle.shape)), axis=-1)
    out = np.zeros(FLAT_SHAPE, dtype=bool)
    out[ok] = np.isfinite(w.angle[ijk[ok][:, 0], ijk[ok][:, 1], ijk[ok][:, 2]])
    return out


def _inside(shape, corners):
    """The pixels (rows x columns) inside the polygon ``corners`` (image x, y; centres at whole numbers)."""
    from PIL import Image, ImageDraw
    im = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x) - 1.0, float(y) - 1.0) for x, y in corners], fill=1)
    return np.asarray(im, dtype=bool)


def s05_brush(d):
    st = d.st
    # what the freehand outline left out of the map at its lower right: its middle line, left to right
    overlay = overlay_on_flat(st)
    missing = overlay & ~_inside(overlay.shape, st.memo["V3v"])
    yy, xx = np.mgrid[1:overlay.shape[0] + 1, 1:overlay.shape[1] + 1]
    missing &= (xx > 138) & (xx < 186) & (yy > 152)
    cols = [x for x in range(139, 186) if missing[:, x - 1].sum() >= 4]
    mid = np.array([[x, yy[:, x - 1][missing[:, x - 1]].mean()] for x in cols])
    mid[:, 1] = np.convolve(np.pad(mid[:, 1], 3, mode="edge"), np.ones(7) / 7, mode="valid")
    line = [tuple(q) for q in mid[2:-2:3]]
    cx, cy = mid[len(mid) // 2]
    d.wait(0.7)
    d.to(cx, cy)
    d.wait(0.3)
    d.pinch(2.4, 1.2)
    x0, y0 = st.pos                            # bring the place to the middle of the view
    d.scroll(560 - x0, 400 - y0, 1.0)
    d.wait(0.5)
    d.step(1)
    d.menu("ROI", "Add", "Brush")
    st.start("brush", 1)
    d.dirty()
    d.wait(0.9)
    _stroke(d, line, 1.5)
    d.wait(0.6)
    d.step(2)
    d.wait(0.3)
    for _ in range(3):
        d.key("]", "]", hold=0.6, pause=0.42)
    assert st.w._tool.radius == 4.0
    d.wait(0.3)
    end = np.array(line[-1])
    spill = [tuple(end + np.array([4.0, 2.5]) * k) for k in range(1, 5)]       # (on, past the map's edge)
    _stroke(d, line + spill, 2.2)
    d.wait(0.6)
    d.step(3)
    far = tuple(np.array(spill[-1]) + (2.0, 1.25))
    n_painted = int(st.w._fill_count)
    _stroke(d, [far] + spill[:0:-1], 1.3, alt=True)                              # (back along it)
    assert int(st.w._fill_count) < n_painted and len(st.w._tool._strokes) == 3
    d.wait(0.6)
    d.step(4)
    a = np.array(line[len(line) // 2])
    n_painted = int(st.w._fill_count)
    _stroke(d, [tuple(a + np.array([-2.4, 2.6]) * k) for k in range(1, 5)], 0.9)
    assert int(st.w._fill_count) > n_painted
    d.wait(0.4)
    d.key("backspace", "Backspace", pause=1.0)
    assert int(st.w._fill_count) == n_painted and len(st.w._tool._strokes) == 3
    n_before = _voxels(st, "V3v")
    d.key("enter", "Return", pause=1.1)
    assert _voxels(st, "V3v") > n_before
    d.step(5)
    d.menu("ROI", "Subtract", "Brush")
    st.start("brush", 0)
    d.dirty()
    d.wait(0.6)
    d.key("[", "[", hold=0.6, pause=0.42)
    assert st.w._tool.radius == 3.0 and st.w._tool.sgn == 0
    _stroke(d, [(197, 147.5), (197.5, 151), (197.5, 155), (196, 159.5)], 1.2)
    d.wait(0.5)
    n_before = _voxels(st, "V3v")
    d.key("enter", "Return", pause=1.0)
    assert _voxels(st, "V3v") < n_before
    d.menu("View", "Zoom to Fit")
    d.wait(0.4)
    st.zoom(None)
    d.dirty()
    d.wait(0.5)
    d.menu_off()
    d.glide(st.xy(120, 100), 0.7)
    d.wait(1.5)


def s06_around(d):
    st = d.st
    d.wait(0.8)
    d.step(1)
    d.menu("ROI", "Draw Around Other ROIs", checked=True)
    st.w._set_keep_out(True)
    d.wait(1.6)
    d.step(2)
    d.menu("ROI", "Create", "Polygon")
    st.start("polygon", 1, create=True, name="V3d", color="black")
    d.dirty()
    d.wait(0.6)
    for x, y in [(27, 60), (60, 56), (120, 45), (172, 31), (171, 18), (147, 6), (124, 4.5), (104, 8), (80, 16),
                 (62, 20), (33, 23), (13, 40), (26, 52)]:
        d.click(x, y, pause=0.08)
    d.wait(0.4)
    d.step(3)
    d.to(26, 52)                               # on a corner (the outline does not run on to the pointer)
    assert "of other ROIs left out" in st.count_text, st.count_text
    d.wait(2.6)
    d.step(4)
    d.wait(0.3)
    d.key("enter", "Return", pause=0.6)
    _made(st, "V3d")
    from mrpytools.core.view import view_get
    both = ({tuple(c) for c in np.asarray(view_get(st.v, "roiCoords", int(view_get(st.v, "roiNum", "V3d"))))[:3].T}
            & {tuple(c) for c in np.asarray(view_get(st.v, "roiCoords", int(view_get(st.v, "roiNum", "V2d"))))[:3].T})
    assert not both, len(both)                 # no voxel is in both
    d.menu_off()
    d.glide(st.xy(120, 110), 0.7)
    d.wait(2.0)


def s07_surface(d):
    from mrpytools.core.view import view_get, view_set
    st = d.st
    d.wait(0.6)
    d.menu("Base: surface")                    # (the window's Base popup)
    st.base("surface")
    st.face_surface()
    d.note = "base: surface"
    d.dirty()
    d.glide(st.vertex_xy(46, 54), 0.5)
    d.wait(1.6)                                # the ROIs drawn on the flat map are here too
    d.menu("ROI", "Show", "Hide")              # ... and are put away: the surface is easier to read
    st.show_rois("hide")
    d.dirty()
    d.wait(1.1)
    d.step(1)
    d.menu("ROI", "Create", "Polygon")
    st.start("polygon", 1, create=True, name="patch", color="cyan")
    tool = st.w._tool
    assert tool.descriptor == "surface polygon"
    d.dirty()
    d.wait(0.7)
    around = [(22, 40), (17, 62), (24, 86), (40, 92), (58, 74), (55, 48), (40, 35)]
    for r, c in around:
        d.glide(st.vertex_xy(r, c))
        d.wait(0.1)
        d.press()
        d.release()
        d.wait(0.15)
    assert len(tool.vertices) == 7
    d.wait(0.5)
    d.step(2)
    d.glide(st.vertex_xy(42, 89))              # near the fourth point
    d.wait(0.5)
    d.show_key("M", 1.0)
    d.wait(0.1)
    st.key("m")
    assert tool.held_vertex == 3
    d.dirty()
    d.wait(0.7)
    d.step(3)
    d.glide(st.vertex_xy(48, 98), 0.9)
    d.wait(0.5)
    d.press_at = d.n                           # a drag turns the surface: the point carried stays on its
    x0, y0 = st.pos                            # vertex meanwhile (moves with a button down go to the camera)
    for k in range(1, 31):
        st.turn(azimuth=0.5, elevation=-0.2)
        u = k / 30.0
        st.pos = (x0 - 110.0 * u * u * (3 - 2 * u), y0 + 26.0 * u)
        d.dirty()
        d.wait(1 / 30)
    d.wait(0.3)
    st.move(st.pos)                            # the button let go: the point follows the pointer again
    d.dirty()
    d.wait(0.4)
    d.glide(st.vertex_xy(50, 101), 0.6)
    d.wait(0.2)
    d.press()                                  # the click puts it down
    d.release()
    assert tool.held_vertex is None and len(tool.vertices) == 7
    d.wait(0.9)
    d.step(4)
    d.glide(st.vertex_xy(38, 62))
    d.wait(0.3)
    d.show_key("Alt / Option", 1.3)
    st.mods[0] = True
    d.wait(0.35)
    d.press()
    d.release()
    st.mods[0] = False
    _made(st, "patch")
    d.menu("ROI", "Show", "Selected")
    st.show_rois("selected")
    d.dirty()
    d.wait(0.6)
    d.glide((980, 720), 0.6)
    d.wait(1.8)
    # back to the flat map, as the next part finds it: the five areas, V1 the current ROI
    view_set(st.v, "deleteROI", view_get(st.v, "roiNum", "patch"))       # (ROI > Remove > Selected ROI(s))
    st.base("flat")
    st.show_rois("all perimeter")
    st.w._set_keep_out(False)
    st.select_roi("V1")
    d.note = "base: flat"


ORDER = ["s01_polygon", "s02_zoom", "s03_move", "s04_freehand", "s05_brush", "s06_around", "s07_surface"]
SCENES = {name: globals()[name] for name in ORDER}
