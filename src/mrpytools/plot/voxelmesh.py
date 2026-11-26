"""The voxel geometry of GLM_v2's renderIn3D (``Plugin/GLM_v2/renderIn3D.m``): cubes and cube
edges drawn around voxels, as MATLAB computes them, in numpy.

renderIn3D draws no isosurface: an ROI is the outline of its voxels -- 'Perimeter' (the cube
edges that belong to one voxel only), 'Grid' (every cube edge once) or 'Opaque' (the cube faces
not shared by two voxels) -- and an overlay is one cube per voxel with the voxel's colour and
transparency, a face shared by two cubes drawn once (twice removed when everything is opaque).
The voxels are scan voxels (flat-map voxels on a flat base); the corners are then mapped into the
base's coordinates (``convert2baseCoords``: ``base2scan \\ [x; y; z; 1]``), so a cube becomes a
parallelepiped of the base.

* :func:`cube_edges` -- the edges around voxels, MATLAB's ``gridCoords`` (``unique(..,'rows')``)
  and ``uniqueEdgeCoords`` (``setdiff`` of the edges seen more than once);
* :func:`make_cube_faces` -- ``makeCubeFaces``: the six faces of each cube, duplicates removed,
  with per-face colours and alphas;
* :func:`convert_to_base` -- ``convert2baseCoords``;
* :func:`unique_rows` / :func:`once_rows` -- MATLAB's ``unique(A,'rows')`` (sorted rows and the
  first occurrence of each, R2013a and later) and the rows that occur exactly once (``setdiff(A,
  A(doubleIndices,:),'rows')``);
* :func:`quad_mesh`, :func:`segment_points` -- quads and edges as a scene's mesh and lines;
* :func:`quad_areas`, :func:`quad_normals`, :func:`voxel_face_owners`, :func:`outward_normals`,
  :func:`enclosed_volume` -- for checks: the area of a set of quads and the volume a closed set
  of voxel faces encloses (MATLAB's corner order is not consistently outward: the voxel a face
  belongs to orients it).

Coordinates are MATLAB's: 1-based voxel coordinates, x = the first array index. Every function
returns new arrays.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CUBE_EDGES", "CUBE_X", "CUBE_Y", "CUBE_Z", "ALPHA_ROUND_UP", "unique_rows",
           "once_rows", "cube_edges", "make_cube_faces", "convert_to_base", "quad_mesh",
           "segment_points", "quad_edges", "quad_areas", "quad_normals", "enclosed_volume",
           "voxel_face_owners", "outward_normals"]

#: renderIn3D's cubeEdgesCoords = [edgeX edgeY edgeZ]: the 12 edges of a cube around a voxel,
#: as offsets [x1 x2 y1 y2 z1 z2] from its centre.
CUBE_EDGES = np.column_stack([
    np.array([[-.5, -.5], [-.5, -.5], [-.5, -.5], [-.5, -.5], [-.5, .5], [-.5, .5], [-.5, .5],
              [-.5, .5], [.5, .5], [.5, .5], [.5, .5], [.5, .5]]),
    np.array([[-.5, .5], [-.5, .5], [-.5, -.5], [.5, .5], [-.5, -.5], [-.5, -.5], [.5, .5],
              [.5, .5], [-.5, .5], [-.5, .5], [-.5, -.5], [.5, .5]]),
    np.array([[-.5, -.5], [.5, .5], [-.5, .5], [-.5, .5], [-.5, -.5], [.5, .5], [.5, .5],
              [-.5, -.5], [-.5, -.5], [.5, .5], [-.5, .5], [-.5, .5]])])
CUBE_EDGES.flags.writeable = False

#: makeCubeFaces' cubeX / cubeY / cubeZ (transposed: one row per face, its 4 corners): faces 1-2
#: are y = -/+.5, 3-4 x = -/+.5, 5-6 z = -/+.5.
CUBE_X = np.array([[-.5, -.5, .5, .5], [-.5, -.5, .5, .5], [-.5, -.5, -.5, -.5], [.5, .5, .5, .5],
                   [-.5, .5, .5, -.5], [-.5, .5, .5, -.5]])
CUBE_Y = np.array([[-.5, -.5, -.5, -.5], [.5, .5, .5, .5], [-.5, .5, .5, -.5], [-.5, .5, .5, -.5],
                   [-.5, -.5, .5, .5], [-.5, -.5, .5, .5]])
CUBE_Z = np.array([[-.5, .5, .5, -.5], [-.5, .5, .5, -.5], [-.5, -.5, .5, .5], [-.5, -.5, .5, .5],
                   [-.5, -.5, -.5, -.5], [.5, .5, .5, .5]])
for _a in (CUBE_X, CUBE_Y, CUBE_Z):
    _a.flags.writeable = False
del _a

#: makeCubeFaces: "round any alpha value >.985 to 1, because of a bug in the display".
ALPHA_ROUND_UP = 0.985


# ----------------------------------------------------------------------------------------------
# MATLAB's row-set functions
# ----------------------------------------------------------------------------------------------
def _groups(a):
    """The rows of ``a`` sorted (lexicographically, column 1 first; stable) and where each group
    of equal rows starts: ``(order, starts, counts)``."""
    a = np.asarray(a)
    n = a.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    order = np.lexsort(a.T[::-1]) if a.shape[1] else np.arange(n)
    s = a[order]
    new = np.ones(n, dtype=bool)
    if n > 1:
        np.any(s[1:] != s[:-1], axis=1, out=new[1:])
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, n))
    return order, starts, counts


def unique_rows(a):
    """``[C, ia] = unique(A, 'rows')``: the distinct rows sorted, and the (0-based) index of the
    first occurrence of each (MATLAB R2013a and later; before, the last)."""
    a = np.asarray(a)
    order, starts, _ = _groups(a)
    idx = order[starts]
    return a[idx], idx


def once_rows(a):
    """The rows that occur exactly once in ``a``, sorted, and their (0-based) indices: what
    renderIn3D computes as ``setdiff(A, A(setdiff(1:n, ia), :), 'rows')`` -- every row seen
    twice or more is in the second set, so all its copies go."""
    a = np.asarray(a)
    order, starts, counts = _groups(a)
    idx = order[starts[counts == 1]]
    return a[idx], idx


# ----------------------------------------------------------------------------------------------
# convert2baseCoords
# ----------------------------------------------------------------------------------------------
def convert_to_base(points, base2scan=None) -> np.ndarray:
    """``convert2baseCoords``: n x 3 scan coordinates to base coordinates, ``base2scan \\ [x; y;
    z; 1]`` (a linear solve, as MATLAB's mldivide; in blocks of points, so that the homogeneous
    4 x n copies stay small). ``base2scan`` None: the identity (renderIn3D on a flat base). A
    new n x 3 array."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if base2scan is None or p.shape[0] == 0:
        return p.copy()
    m = np.asarray(base2scan, dtype=float)
    out = np.empty_like(p)
    block = 1 << 18
    for s in range(0, p.shape[0], block):
        q = p[s:s + block]
        h = np.vstack([q.T, np.ones((1, q.shape[0]))])
        out[s:s + block] = np.linalg.solve(m, h)[:3].T
    return out


# ----------------------------------------------------------------------------------------------
# edges and faces around voxels
# ----------------------------------------------------------------------------------------------
def _coords3(voxel_coords) -> np.ndarray:
    c = np.asarray(voxel_coords, dtype=float)
    if c.size == 0:
        return np.zeros((3, 0))
    if c.ndim != 2 or c.shape[0] < 3:
        raise ValueError(f"voxel coordinates: 3 x n (x; y; z), got shape {c.shape}")
    return c[:3]


def _row_dtype(c):
    """The dtype the edge and face rows are built in: float32 when the voxel coordinates are
    integers below 2^22 -- their corners (integers +- 0.5) are then exact in float32, so the
    rows sort and compare exactly as in float64, in half the memory (renderIn3D's overlay cubes:
    the 12-column face rows and their sorted copies are most of makeCubeFaces' memory) --
    float64 otherwise."""
    if c.size and np.all(np.isfinite(c)) and np.all(c == np.round(c)) and \
            float(np.max(np.abs(c))) < 2.0 ** 22:
        return np.float32
    return np.float64


def cube_edges(voxel_coords):
    """The edges of the cubes around the voxels ``voxel_coords`` (3 x n, MATLAB's roiCoords), as
    renderIn3D builds an ROI's 'Grid' and 'Perimeter': ``(grid, perimeter)``, each m x 6 rows
    ``[x1 x2 y1 y2 z1 z2]`` sorted as MATLAB's unique/setdiff return them -- every edge once
    (``gridCoords``), and the edges that belong to one voxel only (``uniqueEdgeCoords``: an edge
    shared by two or more voxels -- the inside of a flat side, a concave corner -- is left out).
    Voxel coordinates, not yet in the base's."""
    c = _coords3(voxel_coords)
    n = c.shape[1]
    if n == 0:
        return np.zeros((0, 6)), np.zeros((0, 6))
    dt = _row_dtype(c)
    centre = c[[0, 0, 1, 1, 2, 2]].T.astype(dt)              # n x 6: x x y y z z
    edges = (centre[:, None, :] + CUBE_EDGES[None, :, :].astype(dt)).reshape(12 * n, 6)
    del centre
    grid, _ = unique_rows(edges)
    perimeter, _ = once_rows(edges)
    return grid.astype(float), perimeter.astype(float)


def make_cube_faces(voxel_coords, color_data=None, alpha_data=None, opaque=False,
                    base2scan=None):
    """renderIn3D's ``makeCubeFaces(voxelCoords, colorData, alphaData, opaque, base2scan)``.

    The six faces of a cube around each voxel (3 x n coordinates), faces of the cubes in voxel
    order (faces 1-6 of the first voxel, ...); a face two cubes share is drawn once -- the first
    occurrence (MATLAB's ``unique(..,'rows')``), which renderIn3D's ordering by alpha makes the
    cube with the lower alpha -- or, with ``opaque``, not at all (only the outside of the union
    of the cubes remains). Faces come out sorted as MATLAB's unique/setdiff sort their rows.
    ``color_data`` (n x 3, one colour per voxel) and ``alpha_data`` (n) follow their faces;
    alphas above 0.985 become 1 ("because of a bug in the display"); without alphas every face
    has alpha 1. The corners are then mapped to base coordinates (:func:`convert_to_base`).

    Returns ``(corners, colors, alphas)``: corners m x 4 x 3 (the face's corners in MATLAB's
    order), colors m x 3 (None without ``color_data``), alphas m."""
    c = _coords3(voxel_coords)
    n = c.shape[1]
    if n == 0:
        return (np.zeros((0, 4, 3)), None if color_data is None else np.zeros((0, 3)),
                np.zeros(0))
    # faces as MATLAB's rows [x1..x4 y1..y4 z1..z4], voxel-major (6 rows per voxel); exact in
    # float32 for integer voxel coordinates (_row_dtype)
    dt = _row_dtype(c)
    rows = np.empty((6 * n, 12), dtype=dt)
    for k, (axis, cube) in enumerate(((0, CUBE_X), (1, CUBE_Y), (2, CUBE_Z))):
        rows[:, 4 * k:4 * k + 4] = (c[axis].astype(dt)[:, None, None]
                                    + cube.astype(dt)[None]).reshape(6 * n, 4)
    if opaque:
        kept, idx = once_rows(rows)
    else:
        kept, idx = unique_rows(rows)
    del rows
    voxel = idx // 6
    colors = None
    if color_data is not None:
        colors = np.asarray(color_data, dtype=float).reshape(n, -1)[voxel].copy()
    if alpha_data is not None:
        alphas = np.asarray(alpha_data, dtype=float).ravel()[voxel].copy()
        alphas[alphas > ALPHA_ROUND_UP] = 1.0
    else:
        alphas = np.ones(len(idx))
    corners = np.stack([kept[:, 0:4], kept[:, 4:8], kept[:, 8:12]], axis=2).astype(float)
    del kept
    if base2scan is not None and len(corners):
        corners = convert_to_base(corners.reshape(-1, 3), base2scan).reshape(-1, 4, 3)
    return corners, colors, alphas


def voxel_face_owners(voxel_coords, corners_voxel) -> np.ndarray:
    """For axis-aligned voxel faces given in *voxel* coordinates (m x 4 x 3, e.g. what
    :func:`make_cube_faces` returns without base2scan), the centre of the voxel of the set
    ``voxel_coords`` (3 x n, integer coordinates) the face belongs to (m x 3): the one on its
    side of the face. NaN for a face with voxels of the set on both sides or on neither (not a
    face of the outside of the set)."""
    c = np.rint(_coords3(voxel_coords)).astype(np.int64)
    f = np.asarray(corners_voxel, dtype=float).reshape(-1, 4, 3)
    out = np.full((len(f), 3), np.nan)
    if not len(f) or not c.shape[1]:
        return out
    centre = f.mean(axis=1)
    axis = np.argmin(np.ptp(f, axis=1), axis=1)            # the axis the face is normal to
    step = np.zeros((len(f), 3))
    step[np.arange(len(f)), axis] = 0.5
    lo, hi = c.min(axis=1) - 1, c.max(axis=1) + 1
    dims = hi - lo + 1

    def key(p):
        q = np.rint(p).astype(np.int64) - lo
        ok = np.all((q >= 0) & (q < dims), axis=1)
        k = np.where(ok, q[:, 0] + dims[0] * (q[:, 1] + dims[1] * q[:, 2]), -1)
        return k, ok
    inside = key(c.T)[0]
    kb, okb = key(centre - step)
    ka, oka = key(centre + step)
    below = okb & np.isin(kb, inside)
    above = oka & np.isin(ka, inside)
    one = below != above
    out[one & below] = (centre - step)[one & below]
    out[one & above] = (centre + step)[one & above]
    return out


def outward_normals(corners, inside_points) -> np.ndarray:
    """Unit normals of planar quads (m x 4 x 3) turned to point away from ``inside_points`` (m x
    3: a point on the inner side of each quad, e.g. the centre of the voxel that owns it, in the
    same coordinates). A NaN inside point gives a zero normal."""
    n = quad_normals(corners)
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    d = q.mean(axis=1) - np.asarray(inside_points, dtype=float).reshape(-1, 3)
    s = np.sign(np.einsum("ij,ij->i", n, np.nan_to_num(d)))
    s[np.isnan(d).any(axis=1)] = 0.0
    return n * s[:, None]


# ----------------------------------------------------------------------------------------------
# as scene items
# ----------------------------------------------------------------------------------------------
def quad_mesh(corners):
    """Quads (m x 4 x 3) as a triangle mesh: ``(vertices 4m x 3, faces 2m x 3)``, 0-based, each
    quad its own four vertices (so a colour per vertex is a colour per face, as MATLAB's
    ``'FaceColor','flat'``), split into (0, 1, 2) and (0, 2, 3)."""
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    m = len(q)
    base = 4 * np.arange(m, dtype=np.int64)[:, None]
    faces = np.concatenate([base + np.array([0, 1, 2]), base + np.array([0, 2, 3])], axis=1)
    return q.reshape(4 * m, 3).copy(), faces.reshape(2 * m, 3)


def segment_points(edges6, base2scan=None) -> np.ndarray:
    """Edges as MATLAB's rows ``[x1 x2 y1 y2 z1 z2]`` (voxel coordinates) to the 2m x 3 points of
    line segments (point pairs) in base coordinates."""
    e = np.asarray(edges6, dtype=float).reshape(-1, 6)
    pts = np.empty((2 * len(e), 3))
    pts[0::2] = e[:, [0, 2, 4]]
    pts[1::2] = e[:, [1, 3, 5]]
    return convert_to_base(pts, base2scan) if base2scan is not None else pts


def quad_edges(corners) -> np.ndarray:
    """The four edges of each quad (m x 4 x 3) as 8m x 3 segment points (a patch's EdgeColor)."""
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    nxt = np.roll(q, -1, axis=1)
    return np.stack([q, nxt], axis=2).reshape(-1, 3)


# ----------------------------------------------------------------------------------------------
# measures (for checks)
# ----------------------------------------------------------------------------------------------
def quad_normals(corners) -> np.ndarray:
    """Unit normals of planar quads (m x 4 x 3): the cross product of the diagonals, in the
    corners' winding (MATLAB's corner order is not consistently outward)."""
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)


def quad_areas(corners) -> np.ndarray:
    """Areas of planar quads (m x 4 x 3): half the norm of the diagonals' cross product."""
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    return 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)


def enclosed_volume(corners, outward) -> float:
    """The volume enclosed by a closed set of planar quads (m x 4 x 3) with outward unit normals
    ``outward`` (m x 3): the divergence theorem, ``sum(centroid . n * area) / 3``."""
    q = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    n = np.asarray(outward, dtype=float).reshape(-1, 3)
    if not len(q):
        return 0.0
    return float(np.sum(np.einsum("ij,ij->i", q.mean(axis=1), n) * quad_areas(q)) / 3.0)
