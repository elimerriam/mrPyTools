"""Surfaces under the mouse and what the main window draws over its displays, without Qt.

* Picking a surface vertex under the mouse (``mlrGetMouseCoords`` for surfaces uses ``select3d``:
  the vertex closest to where the pointer ray hits the surface): given the vertices projected to
  the screen (and a depth per vertex) the front-most triangle that contains the pointer is found
  and its vertex nearest to the pointer is returned (:func:`pick_vertex`; gui/sceneview.py picks
  every pickable mesh of a scene with it).
* What the main window draws over a surface display, as plot/scene3d.py items for the scene of
  gui/mainscene.py ``surface_scene`` (its ``extra_items``): an interrogator's marks
  (:func:`surface_mark_items`, searchForVoxel's dot: MATLAB's ``plot3`` over the patch) and the
  surface ROI tool's feedback (:func:`surface_preview_items`).
* Polylines over a 2-D image -- the surface contours on a volume slice (render/surfcontours.py,
  gui/multiaxis.py ``Panel2D.contours``) -- placed as the ROI lines are and batched by colour, one
  line visual each (:func:`polyline_batches`).
"""

from __future__ import annotations

import numpy as np

__all__ = ["pick_vertex", "surface_mark_items", "surface_preview_items", "polyline_batches",
           "MARK_TAG", "PREVIEW_TAG"]

#: tags of the items: an interrogator's marks; the ROI tool's paths and clicked vertices
MARK_TAG = "mark"
PREVIEW_TAG = "roiPreview"


def pick_vertex(screen_xy, tris, point, depth=None, front_is_min=True):
    """``screen_xy`` (N, 2) projected vertices, ``tris`` (F, 3) 0-based, ``point`` (x, y) in the same
    units, ``depth`` (N,) optional (the front-most hit wins; smaller = nearer when
    ``front_is_min``). Returns the vertex index, or None when the pointer is not over the surface."""
    sxy = np.asarray(screen_xy, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    px, py = float(point[0]), float(point[1])
    a, b, c = sxy[tris[:, 0]], sxy[tris[:, 1]], sxy[tris[:, 2]]
    # bounding-box prefilter
    lo_x = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    hi_x = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    lo_y = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])
    hi_y = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])
    cand = np.flatnonzero((lo_x <= px) & (px <= hi_x) & (lo_y <= py) & (py <= hi_y))
    if cand.size == 0:
        return None
    a, b, c = a[cand], b[cand], c[cand]
    # barycentric coordinates
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / d
    with np.errstate(invalid="ignore"):
        l3 = 1 - l1 - l2
    eps = 1e-9
    with np.errstate(invalid="ignore"):
        inside = ok & (l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)
    hit = cand[inside]
    if hit.size == 0:
        return None
    if depth is not None:
        dz = np.asarray(depth, dtype=float)[tris[hit]].mean(axis=1)
        hit = hit[np.argmin(dz) if front_is_min else np.argmax(dz)]
    else:
        hit = hit[0]
    tri = tris[int(hit)]
    dist = np.hypot(sxy[tri, 0] - px, sxy[tri, 1] - py)
    return int(tri[int(np.argmin(dist))])


# ----------------------------------------------------------------------------------------------
# what the main window draws over a surface display (scene items)
# ----------------------------------------------------------------------------------------------
def surface_mark_items(vertices, marks, tag=MARK_TAG) -> list:
    """An interrogator's marks (plot/mainimage.py ImageMarks) on the displayed surface whose
    vertices (n x 3, the data coordinates of the scene's surface: viewGet 'baseSurface' vtcs)
    are ``vertices``: one plot/scene3d.py Points at the marked vertices (``marks.vertices``,
    0-based; numbers past the surface left out), in the marks' colour and size, depth-tested --
    the far side of the brain hides them, as MATLAB's plot3 point -- and drawn half their size
    nearer the viewer (``toward_viewer``) so that the surface around the vertex does not cut
    them. ``[]`` when there is nothing to mark (no marks, or only 2-D ``points``)."""
    from ..plot.scene3d import Points
    if marks is None:
        return []
    vt = np.asarray(vertices, dtype=float)
    marked = getattr(marks, "vertices", None)
    marked = () if marked is None else np.ravel(np.asarray(marked, dtype=np.int64))
    idx = [int(k) for k in marked if 0 <= int(k) < len(vt)]
    if not idx:
        return []
    size = float(marks.size)
    color = tuple(float(c) for c in np.ravel(marks.color)[:3])
    return [Points(vt[idx], color=color, size=size, on_top=False, toward_viewer=size / 2,
                   tag=tag)]


def surface_preview_items(vertices, paths, marks=(), color=(1.0, 1.0, 1.0), tag=PREVIEW_TAG,
                          width=2.0, size=8.0) -> list:
    """The surface ROI tool's feedback (the polygon tool on a surface: roi/tools.py 'surface
    polygon') as plot/scene3d.py items over the surface whose vertices are ``vertices``: each of
    ``paths`` (vertex number lists, 0-based: the shortest paths between the clicked vertices) a
    line strip ``width`` pixels wide, and ``marks`` (the clicked vertices) dots ``size`` pixels
    wide, in ``color``, drawn on top of everything (MATLAB draws the clicked line over the patch).
    Paths of fewer than two vertices are left out; ``[]`` when there is nothing to show."""
    from ..plot.scene3d import Lines, Points
    vt = np.asarray(vertices, dtype=float)
    color = tuple(float(c) for c in np.ravel(color)[:3])
    items = []
    for path in paths or ():
        p = np.asarray(path, dtype=np.int64).ravel()
        if len(p) >= 2:
            items.append(Lines(vt[p], color=color, width=float(width), connect="strip",
                               tag=tag, on_top=True))
    m = np.asarray(list(marks or ()), dtype=np.int64).ravel()
    if len(m):
        items.append(Points(vt[m], color=color, size=float(size), on_top=True,
                            tag=tag + ":vertices"))
    return items


# ----------------------------------------------------------------------------------------------
# polylines over a 2-D image
# ----------------------------------------------------------------------------------------------
def polyline_batches(polylines, sx=1.0, sy=1.0) -> list:
    """Polylines drawn over a 2-D image, batched by colour so that each colour is one line
    visual: ``polylines`` ``[(xy, rgb)]`` -- ``xy`` k x 2 in the image's axes units (x = column,
    y = row, pixel centres at integers: render/surfcontours.py's surface contours, MATLAB's
    ``line(c(:,1), c(:,2))`` over the image) -- placed as the ROI lines are, ``((x - 0.5) * sx,
    (y - 0.5) * sy)`` (sx, sy: a pixel's width and height on the screen). Returns ``[(pos,
    connect, rgb)]`` in the order the colours first appear: ``pos`` n x 2 float32, ``connect``
    n booleans (True joins point i to point i + 1, False ends a polyline: vispy's Line
    ``connect`` array). Polylines with fewer than two points are left out."""
    groups = {}
    for xy, rgb in polylines or ():
        c = np.asarray(xy, dtype=float)
        if c.ndim != 2 or c.shape[1] < 2 or len(c) < 2:
            continue
        key = tuple(float(x) for x in np.ravel(rgb)[:3])
        groups.setdefault(key, []).append(c[:, :2])
    out = []
    for rgb, parts in groups.items():
        pos = np.vstack(parts)
        pos = np.column_stack([(pos[:, 0] - 0.5) * float(sx), (pos[:, 1] - 0.5) * float(sy)])
        connect = np.ones(len(pos), dtype=bool)
        ends = np.cumsum([len(p) for p in parts]) - 1
        connect[ends] = False
        out.append((pos.astype(np.float32), connect, rgb))
    return out
