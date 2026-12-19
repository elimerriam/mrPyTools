"""``Analysis/calcDist.m``: distances along the cortical surface between points picked on a flat
base -- Plots > Calculate Distance > Calculate Distance (segments) (calcDistMenuItemSeg_Callback,
mrLoadRetGUI.m:2749).

calcDist rebuilds the surface at the current cortical depth from the flat's inner and outer
surfaces (baseCoordMap: inner + depth*(outer - inner), in base voxels via
xformSurfaceWorld2Array), snaps each point to its nearest vertex (assignToNearest) and measures
along the mesh edges with Dijkstra (find3DNeighbourDists scaled by the base's voxel size, in mm),
as mrFlatMesh's helpers do -- flatmesh/mesh.py ports them bit for bit (the dijkstra MEX's
mxGetEps() start included). The straight-line distance comes with it. Methods: 'segments' (1-2,
2-3, ...), 'pairs' (1-2, 3-4, ...) and 'roi' (every point from the first).

In the GUI, MATLAB's ``getpts`` becomes ``mlr.ui.get_points``: a point-picking mode on the main
image (click to add a point -- one per click, wherever it is: a path may come back to a point --,
double-click to finish, Backspace removes a point, Esc cancels; a point can also be dragged before
the picking finishes: roi/tools.py, "Editing"), whose points map to base coordinates exactly as
calcDist maps getpts' --
``cursliceBaseCoords(round(y), round(x), :)``. MATLAB prints the distances in the command window;
here they go to the log and an information dialog (docs/differences.md).
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get, view_set
from ..io.matfile import is_empty
from ..mlab import mround

__all__ = ["METHODS", "calc_dist", "points_to_base_coords", "surface_mesh", "calc_dist_command",
           "PROMPT"]

METHODS = ("segments", "pairs", "roi")
PROMPT = ("(calcDist) Draw line segments for which you want to compute the distance of. Click "
          "to add a point. Double-click to end making line segments")


def points_to_base_coords(base_coords, points, *, warn=None):
    """calcDist's mapping of getpts' points to base coordinates: ``lineInd =
    sub2ind(size(baseX), round(yi), round(xi))`` into ``cursliceBaseCoords`` (rows x cols x 3:
    on a flat, refreshMLRDisplay stores the mean over the cortical depths shown).
    ``points`` is n x 2 (x = column, y = row, axes units). Returns n x 3 base
    coordinates, or None (after a warning) when a point is off the image -- MATLAB's sub2ind
    errors -- or off the flat patch, where the coordinates are 0 and MATLAB measures from the
    surface vertex nearest the volume's corner."""
    warn = warn or mlr.warn
    bc = np.asarray(base_coords, dtype=float)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    cols = mround(pts[:, 0])
    rows = mround(pts[:, 1])
    out = np.zeros((pts.shape[0], 3))
    for i, (r, c) in enumerate(zip(rows, cols)):
        if not (1 <= r <= bc.shape[0] and 1 <= c <= bc.shape[1]):
            warn(f"(calcDist) Point {i + 1} ({pts[i, 0]:g}, {pts[i, 1]:g}) is outside the image")
            return None
        xyz = bc[int(r) - 1, int(c) - 1, :3]
        if np.all(xyz == 0) or np.any(np.isnan(xyz)):
            warn(f"(calcDist) Point {i + 1} ({pts[i, 0]:g}, {pts[i, 1]:g}) is outside the flat "
                 "patch")
            return None
        out[i] = xyz
    return out


def _surface_dir(v, cm):
    """The directory of the flat's surfaces: baseCoordMap.path, or -- when the inner surface is
    not there (a session moved to another computer) -- the folder the user points to (as
    mrLoadRetGUI's Flat Viewer callback asks; it is then remembered as the base's
    baseCoordMapPath). None if the user cancels (MATLAB's warning follows)."""
    path = str(cm.path) if "path" in cm and not is_empty(cm.path) else ""
    inner = str(cm.innerCoordsFileName)
    if os.path.isfile(os.path.join(path, _with_off(inner))):
        return path
    from ..core.prefs import get_pref
    chosen = mlr.ui.get_directory("Find anatomy folder from which this flat was created",
                                  get_pref("volumeDirectory") or path)
    if chosen and os.path.isfile(os.path.join(chosen, _with_off(inner))):
        view_set(v, "baseCoordMapPath", chosen)
        return chosen
    return path


def _with_off(name):
    return name if name.lower().endswith(".off") else os.path.splitext(name)[0] + ".off"


def surface_mesh(inner, outer, cortical_depth, *, disp=None):
    """calcDist's mesh: vertices ``inner + depth*(outer - inner)`` (both in array coordinates),
    the inner surface's triangles, ``unique(vertices,'rows')``, findUniqueFaceIndexList and
    findConnectionMatrix. Returns ``(unique_vertices, faces, connection_matrix)`` (0-based)."""
    from ..flatmesh import mesh as M
    vin = np.asarray(inner.vtcs, dtype=float)
    vout = np.asarray(outer.vtcs, dtype=float)
    vertices = vin + cortical_depth * (vout - vin)
    tris = np.asarray(inner.tris, dtype=np.int64) - 1
    unique_vertices, _, unique_to_verts = M.unique_rows(vertices)
    faces = M.find_unique_face_index_list(unique_to_verts, tris, disp or M._no_disp)
    conn = M.find_connection_matrix(unique_vertices.shape[0], faces)
    return unique_vertices, faces, conn


def calc_dist(v, method="pairs", coords=None, *, matlab_roi_euclidean=False,
              matlab_far_points=False, disp=None):
    """``[dijkstraDistance, euclideanDistance] = calcDist(view, method, [coords])``: distances
    between points on the current flat base's surface. ``coords``: n x 3 base coordinates;
    without them the points are picked on the main image (``mlr.ui.get_points``, MATLAB's
    getpts) and mapped through cursliceBaseCoords. Returns ``(dijkstra, euclidean)`` as 1-D
    arrays in mm -- 'segments': one per consecutive pair; 'pairs': one per pair (1-2, 3-4; an
    odd last point is ignored); 'roi': every point from the first -- or None when nothing was
    computed: not a flat base, picking cancelled, a point off the image or the patch, a
    surface file missing (each after MATLAB's warning, where it has one).

    The surface is rebuilt at the mean of the current cortical depth range; each point goes to
    its nearest vertex; the Dijkstra distance runs along the mesh edges, scaled by the base's
    voxel size (``baseHdr.pixdim(2:4)``), from the start vertex's mxGetEps(); the euclidean
    distance is ``norm(diff(coords).*scaleFactor)``.

    MATLAB's quirks, fixed here (docs/differences.md): 'roi' euclidean distances ignore the voxel
    size (calcDist.m says so itself; ``matlab_roi_euclidean=True`` reproduces it); the warning
    about a point far from the surface tests the whole vector of squared distances (``if
    (distances>1)``: only when every point is far) and prints the squared distance -- here each
    point more than 1 voxel from its vertex is reported with its distance
    (``matlab_far_points=True`` reproduces MATLAB's message). ``disp``: where messages go
    (default ``mlr.disp``).

    'segments' or 'pairs' with fewer than two points return empty arrays without loading the
    surfaces. After picking, the window repaints (MATLAB's ``drawnow``: the picked line shows),
    and the wait cursor is up while the surfaces load and Dijkstra runs."""
    disp = disp or mlr.disp
    method = str(method).lower()
    cortical_depth = float(np.mean(np.asarray(view_get(v, "corticalDepth"), dtype=float)))
    cm = view_get(v, "baseCoordMap")
    base_hdr = view_get(v, "basehdr")
    if cm is None or is_empty(cm):
        mlr.warn("(calcDist) You cannot use this function unless you are viewing a flatpatch "
                 "with a baseCoordMap")
        return None

    if coords is None:
        base_coords = view_get(v, "cursliceBaseCoords")
        if is_empty(base_coords):
            mlr.warn("Load base anatomy before drawing an ROI")
            return None
        disp(PROMPT)
        if method == "roi":
            disp("(calcDist) ROI method not implemented")        # (MATLAB then errors)
            return None
        pts = mlr.ui.get_points(v, PROMPT)
        if pts is None or len(pts) == 0:
            return None
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        if method == "pairs" and pts.shape[0] % 2:
            pts = pts[:-1]                                       # an odd last point is dropped
        mlr.ui.drawnow()                     # MATLAB's drawnow: the picked line shows meanwhile
        coords = points_to_base_coords(base_coords, pts)
        if coords is None:
            return None
    coords = np.atleast_2d(np.asarray(coords, dtype=float))[:, :3]
    if method == "pairs" and coords.shape[0] % 2:
        coords = coords[:-1]                                     # (MATLAB errors)
    if method in ("segments", "pairs") and coords.shape[0] < 2:
        return np.zeros(0), np.zeros(0)      # nothing to measure (MATLAB loads the surfaces first)

    disp("(calcDist) Computing distance")
    surf_dir = _surface_dir(v, cm)                               # (may ask for the folder)
    with mlr.ui.wait_cursor():               # two hemisphere surfaces, the mesh, Dijkstra
        return _distances(method, coords, cm, base_hdr, surf_dir, cortical_depth, disp,
                          matlab_roi_euclidean, matlab_far_points)


def _distances(method, coords, cm, base_hdr, surf_dir, cortical_depth, disp,
               matlab_roi_euclidean, matlab_far_points):
    """calcDist from loading the surfaces on (see :func:`calc_dist`)."""
    from ..flatmesh import mesh as M
    from ..flatmesh.geodesic import dijkstra_to
    from ..io.surface import load_surf_off, xform_surface_world2array
    surfs = []
    for field in ("innerCoordsFileName", "outerCoordsFileName"):
        name = str(cm[field])
        disp(f"Loading {name}")
        surf = load_surf_off(os.path.join(surf_dir, name))
        if surf is None:
            mlr.warn(f"(calcDist) Could not find surface file {os.path.join(surf_dir, name)}")
            return None
        surfs.append(xform_surface_world2array(surf, base_hdr))
    vertices, faces, conn = surface_mesh(surfs[0], surfs[1], cortical_depth)

    nearest, dist_sq = M.assign_to_nearest(vertices, coords)
    for i, d2 in enumerate(dist_sq):
        if matlab_far_points:
            if np.all(dist_sq > 1):                              # if (distances>1)
                disp("(calcDist) Point %i is %f from the nearest surface vertex" % (i + 1, d2))
        elif d2 > 1:
            disp("(calcDist) Point %i is %f voxels from the nearest surface vertex"
                 % (i + 1, np.sqrt(d2)))

    scale = np.ravel(np.asarray(base_hdr.pixdim, dtype=float))[1:4]
    D = M.find_3d_neighbour_dists(conn, vertices, scale)
    if method == "segments":
        pairs = [(p, p + 1) for p in range(len(nearest) - 1)]
    elif method == "pairs":
        pairs = [(p, p + 1) for p in range(0, len(nearest) - 1, 2)]
    elif method == "roi":
        dist = dijkstra_to(D, nearest[0], nearest)
        diff = coords - coords[0]
        if not matlab_roi_euclidean:
            diff = diff * scale
        return dist[nearest], np.sqrt(np.sum(diff ** 2, axis=1))
    else:                                    # MATLAB computes mesh.dist and returns nothing
        return np.zeros(0), np.zeros(0)
    dijkstra_d = np.zeros(len(pairs))
    euclidean_d = np.zeros(len(pairs))
    for k, (a, b) in enumerate(pairs):
        dist = dijkstra_to(D, nearest[a], [nearest[b]])
        dijkstra_d[k] = dist[nearest[b]]
        euclidean_d[k] = np.linalg.norm((coords[b] - coords[a]) * scale)
    return dijkstra_d, euclidean_d


def _column(values):
    return "\n".join("   %.4f" % x for x in values)


def calc_dist_command(v):
    """Plots > Calculate Distance > Calculate Distance (segments) (calcDistMenuItemSeg_Callback):
    pick the points on the main image, then calcDist(v, 'segments'); the distances go to the log
    (MATLAB's command-window lines) and to an information dialog, with any warning about a point
    far from the surface. Returns calc_dist's result (None if nothing was computed).

    MATLAB first tests ``if ~exist('dijkstra') == 3`` to warn that the mrGray tools are needed;
    that is always false (``~exist(...)`` is 0 or 1), so it never warns -- and dijkstra is part
    of the port anyway."""
    messages = []

    def disp(msg):
        messages.append(str(msg))
        mlr.disp(msg)
    out = calc_dist(v, "segments", disp=disp)
    if out is None:
        return None
    d, e = out
    if len(d) == 1:
        lines = ["Dijkstra Distance betwen pts A and B on surface: %2.4f mm" % d[0],
                 "Euclidian 3D distance betwen pts A and B: %2.4f mm" % e[0]]
    elif len(d) > 1:
        lines = ["Dijkstra Distance between successive pairs of points on surface (in mm):",
                 _column(d),
                 "Euclidian 3D distance betwen successive pairs of points (in mm):",
                 _column(e)]
    else:
        mlr.warn("(calcDist) Pick at least two points to measure a distance")
        return out
    for line in lines:
        mlr.disp(line)
    far = [m for m in messages if "from the nearest surface vertex" in m]
    mlr.ui.info_dialog("\n".join(lines + far), title="Calculate Distance")
    mlr.refresh_display(view_get(v, "viewNum"))
    return out
