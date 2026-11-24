"""SurfRelax surfaces: the OFF binary and VFF formats, and importing them as a base anatomy.

Ports ``File/loadSurfOFF.m``, ``File/loadVFF.m``, ``File/importSurfaceOFF.m`` and the two header
transforms they need (``mlrXFormFromHeader``'s array2world/world2array, from
``xformSurfaceWorld2Array.m``).

A surface base is a pair of surfaces -- inner (white matter) and outer (pial/gray) -- plus a
curvature value per vertex and the volume anatomy they were built from. The vertices in an .off
file are in SurfRelax "world" coordinates, offset by the origin stored in the anatomy's NIfTI
header, so they have to be shifted into array (voxel) coordinates before use.
"""

from __future__ import annotations

import os
import re

import numpy as np

from ..core.mlr import mlr
from ..io.matfile import MatStruct, is_empty

__all__ = ["load_surf_off", "load_vff", "array2world", "world2array",
           "xform_surface_world2array", "combine_surfaces", "surf_viewer_params",
           "import_surface_off"]


def _with_ext(path, ext):
    """MATLAB ``sprintf('%s.off', stripext(path))``: force the extension."""
    root, _ = os.path.splitext(os.fspath(path))
    return root + ext


# ----------------------------------------------------------------------------- loadSurfOFF.m
def load_surf_off(surffile, load_only_header: bool = False):
    """``surf = loadSurfOFF(surffile,<loadOnlyHeader>)``: read an OFF BINARY surface.

    Returns a :class:`MatStruct` with ``filename``, ``Nvtcs``, ``Ntris``, ``Nedges``,
    ``vtcs`` (Nvtcs x 3) and ``tris`` (Ntris x 3, **1-based** as in MATLAB; the file stores them
    0-based). A ``#PATCH`` header (a flattened patch of a parent surface) additionally gives
    ``parentSurfaceName``, ``nParent``, ``nPatch`` and ``patch2parent``. Returns None if the file
    is missing, as MATLAB does.

    The coordinates are SurfRelax *world* coordinates -- run
    :func:`xform_surface_world2array` to get voxel indices.
    """
    surffile = _with_ext(surffile, ".off")
    if not os.path.isfile(surffile):
        mlr.disp(f"(loadSurfOFF) Could not find surface file {surffile}")
        return None

    surf = MatStruct()
    surf.filename = surffile
    with open(surffile, "rb") as f:
        line = _readline(f)
        if line != "OFF BINARY":
            if line == "#PATCH":
                surf.parentSurfaceName = _scan(_readline(f), r"#parent_surface=(\S+)")[0]
                surf.nParent = np.asarray(
                    [float(x) for x in _scan(_readline(f), r"#parent_dimensions=(\d+) (\d+) (\d+)")]
                ).reshape(-1, 1)
                surf.nPatch = np.asarray(
                    [float(x) for x in _scan(_readline(f), r"#patch_dimensions=(\d+) (\d+) (\d+)")]
                ).reshape(-1, 1)
                _readline(f)                                   # the parent vertex indexes tag
                n = int(np.ravel(surf.nPatch)[0])
                pairs = np.empty((n, 2), dtype=float)
                for i in range(n):
                    vals = _scan(_readline(f), r"#(\d+)\s+(\d+)")
                    if len(vals) != 2:
                        raise ValueError(f"(loadSurfOFF) Error reading file {surffile}")
                    pairs[i] = [float(vals[0]), float(vals[1])]
                surf.patch2parent = pairs + 1                  # matlab 1-offset
                while line != "OFF BINARY":
                    line = _readline(f)
            else:
                mlr.warn("WARNING!! Magic number (OFF BINARY) not found - this file may not be "
                         "in the correct format!")

        info = np.frombuffer(f.read(12), dtype=">i4")
        if info.size != 3:
            raise ValueError(f"(loadSurfOFF) Error reading file {surffile}")
        surf.Nvtcs, surf.Ntris, surf.Nedges = (float(x) for x in info)
        n_vtcs, n_tris = int(info[0]), int(info[1])
        if load_only_header:
            return surf

        vtcs = np.frombuffer(f.read(n_vtcs * 3 * 4), dtype=">f4")
        if vtcs.size != n_vtcs * 3:
            raise ValueError(f"(loadSurfOFF) Error reading file {surffile}")
        tris = np.frombuffer(f.read(n_tris * 5 * 4), dtype=">i4")
        if tris.size != n_tris * 5:
            raise ValueError(f"(loadSurfOFF) Error reading file {surffile}")

    # MATLAB reshapes column-major into (3, Nvtcs) / (5, Ntris) and transposes
    surf.vtcs = np.asarray(vtcs, dtype=float).reshape(n_vtcs, 3)
    tris = np.asarray(tris, dtype=float).reshape(n_tris, 5)
    # column 0 is the vertices per face (3), column 4 the colours per face (0)
    surf.tris = tris[:, 1:4] + 1                               # 1-offset for matlab
    return surf


def _readline(f) -> str:
    """MATLAB ``fgetl``: one line, newline stripped."""
    out = bytearray()
    while True:
        ch = f.read(1)
        if not ch or ch == b"\n":
            break
        out += ch
    return out.decode("latin-1").rstrip("\r")


def _scan(line, pattern):
    m = re.match(pattern, line)
    return list(m.groups()) if m else []


# --------------------------------------------------------------------------------- loadVFF.m
def load_vff(filename, load_only_header: bool = False):
    """``[data,hdr] = loadVFF(filename)``: Jonas Larsson's VFF volume format.

    mrTools uses it for the per-vertex curvature, as a 1 x nVertices "volume". Returns
    ``(data, hdr)`` with ``data`` a 1-D array (MATLAB returns a row vector) or None if the file
    is missing. 16-bit files carry a scale and offset, which are applied.
    """
    filename = _with_ext(filename, ".vff")
    if not os.path.isfile(filename):
        mlr.disp(f"(loadVFF) Could not open {filename}")
        return None, None

    hdr = MatStruct(byteorder="b")
    with open(filename, "rb") as f:
        while True:
            line = _readline(f)
            if not line:
                break
            if len(line) == 1 and ord(line) == 12:             # form feed ends the header
                break
            for pat, fn in ((r"size=(\d+) (\d+) (\d+);", "size"),
                            (r"aspect=(\S+) (\S+) (\S+);", "aspect")):
                g = _scan(line, pat)
                if len(g) == 3:
                    a = [float(x) for x in g]
                    hdr[fn] = np.asarray([a[1], a[0], a[2]])   # MATLAB swaps the first two
            g = _scan(line, r"value=(\d+) (\S+);")
            if len(g) == 2:
                hdr.offset, hdr.scale = float(g[0]), float(g[1])
            g = _scan(line, r"bits=(\d+);")
            if len(g) == 1:
                hdr.bits = float(g[0])
                hdr.bytes = float(g[0]) / 8
            g = _scan(line, r"byte_order=(\S+)")
            if len(g) == 1:
                hdr.byteorder = "l" if g[0] == "little_endian;" else "b"
        if load_only_header:
            return None, hdr

        f.seek(0)
        while True:                                            # skip past the form feed again
            line = _readline(f)
            if len(line) == 1 and ord(line) == 12:
                break
            if not line and f.tell() >= os.path.getsize(filename):
                raise ValueError(f"(loadVFF) No data marker in {filename}")
        bits = int(np.ravel(hdr.bits)[0])
        dt = np.dtype(f"u{bits // 8}").newbyteorder(">" if hdr.byteorder == "b" else "<")
        n = int(np.prod(np.ravel(hdr["size"])))
        data = np.frombuffer(f.read(n * dt.itemsize), dtype=dt).astype(float)

    if bits == 16:
        data = (data - (2 ** 16 - 1 - float(np.ravel(hdr.offset)[0]))) * float(np.ravel(hdr.scale)[0])
    return data, hdr


# --------------------------------------------------------- mlrXFormFromHeader / xformSurface
def array2world(hdr):
    """``array2world(hdr)``: SurfRelax world = voxel * pixdim - origin, origin in pixdim(6:8).

    MATLAB: ``xform(1:3,1:3) = diag(hdr.pixdim(2:4)); xform(1:3,4) = -hdr.pixdim(6:8) - 1``
    (the -1 is MATLAB's 1-based voxel indexing).
    """
    pixdim = np.ravel(np.asarray(hdr.pixdim, dtype=float))
    xform = np.eye(4)
    xform[:3, :3] = np.diag(pixdim[1:4])
    xform[:3, 3] = -pixdim[5:8] - 1
    return xform


def world2array(hdr):
    """``mlrXFormFromHeader(hdr,'world2array')``: the inverse of :func:`array2world`."""
    return np.linalg.inv(array2world(hdr))


def xform_surface_world2array(surf, hdr):
    """``surf = xformSurfaceWorld2Array(surf,hdr)``: world coordinates -> 1-based voxel indices.

    Keeps the untouched coordinates in ``originalVtcs``, so calling it twice is harmless (as in
    MATLAB)."""
    xform = world2array(hdr)
    mlr.disp("(xformSurfaceWorld2Array) Shifting surface %s coordinates by [%0.1f %0.1f %0.1f]"
             % (surf.get("filename"), xform[0, 3], xform[1, 3], xform[2, 3]))
    if "originalVtcs" in surf and not is_empty(surf.originalVtcs):
        vtcs = np.asarray(surf.originalVtcs, dtype=float)
    else:
        vtcs = np.asarray(surf.vtcs, dtype=float)
        surf.originalVtcs = vtcs
    homogeneous = np.concatenate([vtcs, np.ones((vtcs.shape[0], 1))], axis=1)
    surf.vtcs = (xform @ homogeneous.T)[:3].T
    return surf


def combine_surfaces(surf1, surf2):
    """``combineSurfaces``: concatenate two hemispheres, shifting the second one's triangles."""
    out = MatStruct()
    out.filename = f"{surf1.filename}_{surf2.filename}"
    out.Nvtcs = float(surf1.Nvtcs) + float(surf2.Nvtcs)
    out.Ntris = float(surf1.Ntris) + float(surf2.Ntris)
    out.Nedges = 0.0
    out.vtcs = np.concatenate([np.asarray(surf1.vtcs), np.asarray(surf2.vtcs)], axis=0)
    out.tris = np.concatenate([np.asarray(surf1.tris),
                               np.asarray(surf2.tris) + float(surf1.Nvtcs)], axis=0)
    return out


# ------------------------------------------------------------------------- mrSurfViewer defaults
def surf_viewer_params(filename, path=None):
    """The file set mrSurfViewer would offer for a surface, without its GUI.

    Given either hemisphere's WM or GM surface it pairs them by the WM/GM naming convention,
    finds the matching ``*Curv.vff`` (the one whose vertex count matches) and the volume anatomy
    in the same directory. Returns a :class:`MatStruct` with ``path``, ``innerSurface``,
    ``innerCoords``, ``outerSurface``, ``outerCoords``, ``curv`` and ``anatomy`` -- the fields
    importSurfaceOFF wants. Override any of them before calling
    :func:`import_surface_off` (mrSurfViewer lets the user pick, e.g. an inflated surface as
    ``outerSurface`` with the pial as ``outerCoords``).
    """
    filename = os.fspath(filename)
    if path is None:
        path, filename = os.path.split(os.path.abspath(filename))
        path = path or "."
    stem = _with_ext(filename, "")
    if "WM" in stem:
        inner, outer = stem + ".off", stem.replace("WM", "GM") + ".off"
    elif "GM" in stem:
        inner, outer = stem.replace("GM", "WM") + ".off", stem + ".off"
    else:
        inner, outer = stem + ".off", stem + ".off"

    p = MatStruct()
    p.path = path
    p.innerSurface = inner
    p.innerCoords = inner
    p.outerSurface = outer if os.path.isfile(os.path.join(path, outer)) else inner
    p.outerCoords = "Same as surface"
    p.curv = _find_curv(path, inner)
    p.anatomy = _find_anatomy(path)
    return p


def _find_curv(path, inner):
    """mrSurfViewer: the .vff in the directory whose length matches the surface's vertex count."""
    surf = load_surf_off(os.path.join(path, inner), load_only_header=True)
    n_vtcs = None if surf is None else int(np.ravel(surf.Nvtcs)[0])
    candidates = sorted(f for f in os.listdir(path) if f.lower().endswith(".vff"))
    stem = _with_ext(inner, "")
    named = [f for f in candidates if f.startswith(stem.rsplit("_", 1)[0])]
    for f in named + candidates:
        _, hdr = load_vff(os.path.join(path, f), load_only_header=True)
        if hdr is not None and n_vtcs is not None and \
                int(np.prod(np.ravel(hdr["size"]))) == n_vtcs:
            return f
    if candidates:
        return candidates[0]
    mlr.warn("(mrSurfViewer) Could not find a matching .vff curvature file")
    return ""


def _find_anatomy(path):
    """mrSurfViewer: guess the 3D anatomy (any .hdr/.nii in the surface directory)."""
    for ext in (".hdr", ".nii"):
        hits = sorted(f for f in os.listdir(path) if f.lower().endswith(ext))
        if hits:
            return hits[0]
    return ""


# -------------------------------------------------------------------------- importSurfaceOFF.m
def import_surface_off(path_str, both_hemi: bool = False, params=None):
    """``base = importSurfaceOFF(pathStr, bothHemiFlag)``: a surface base from .off files.

    ``path_str`` is a surface file (its partner, curvature and anatomy are found the way
    mrSurfViewer would) or, with ``params``, an explicit :class:`MatStruct` of file names as
    returned by :func:`surf_viewer_params`. With ``both_hemi`` the matching 'left'/'right' files
    are loaded and concatenated.

    Returns the base: ``hdr``, ``name``, ``permutationMatrix``, ``range``/``clip`` [-1.5 1.5],
    ``vol2mag``/``vol2tal`` from the anatomy's .mat, ``data`` (1 x nVertices x 1 curvature),
    ``type`` 2 and the ``coordMap`` that the renderer and ROI code use.
    """
    from ..core.xforms import get_permutation_matrix
    from ..io.mlrimage import read_nifti_header

    if params is None:
        params = surf_viewer_params(path_str)
    filepath = params.path
    filename = _with_ext(params.outerSurface if params.outerCoords == "Same as surface"
                         else params.outerCoords, "")
    if isinstance(path_str, str) and params is not None and path_str:
        filename = _with_ext(os.path.basename(path_str), "") or filename

    base = MatStruct()
    base.hdr = read_nifti_header(os.path.join(filepath, params.anatomy))
    if base.hdr is None:
        mlr.warn(f"(importSurfaceOFF) Could not load anatomy file: {params.anatomy}")
        return None
    base.name = filename
    base.permutationMatrix = get_permutation_matrix(base.hdr)
    base.range = np.array([[-1.5, 1.5]])
    base.clip = np.array([[-1.5, 1.5]])

    anat_mat = _with_ext(os.path.join(filepath, params.anatomy), ".mat")
    base.vol2tal = _base_field(anat_mat, "vol2tal")
    base.vol2mag = _base_field(anat_mat, "vol2mag")

    def _load(name):
        return load_surf_off(os.path.join(filepath, name))

    if both_hemi:
        params2 = _other_hemisphere(params)
        if params2 is None:
            mlr.warn("(importSurfaceOFF) Could not work out the other hemisphere's files")
            return None
        curv1 = load_vff(os.path.join(filepath, params.curv))[0]
        curv2 = load_vff(os.path.join(params2.path, params2.curv))[0]
        curv = np.concatenate([np.ravel(curv1), np.ravel(curv2)])
        inner_surface = combine_surfaces(_load(params.innerSurface),
                                         _load(params2.innerSurface))
        outer_surface = combine_surfaces(_load(params.outerSurface),
                                         _load(params2.outerSurface))
        inner = inner_surface if params.innerCoords == "Same as surface" else \
            combine_surfaces(_load(params.innerCoords), _load(params2.innerCoords))
        outer = outer_surface if params.outerCoords == "Same as surface" else \
            combine_surfaces(_load(params.outerCoords), _load(params2.outerCoords))
    else:
        curv = np.ravel(load_vff(os.path.join(filepath, params.curv))[0])
        inner_surface = _load(params.innerSurface)
        outer_surface = _load(params.outerSurface)
        inner = inner_surface if params.innerCoords == "Same as surface" else \
            _load(params.innerCoords)
        outer = outer_surface if params.outerCoords == "Same as surface" else \
            _load(params.outerCoords)
    base.data = np.asarray(curv, dtype=float).reshape(1, -1, 1)

    for surf in (inner_surface, outer_surface, inner, outer):
        xform_surface_world2array(surf, base.hdr)

    cm = MatStruct()
    cm.path = filepath
    cm.innerSurfaceFileName = params.innerSurface
    cm.innerCoordsFileName = params.innerCoords
    cm.outerSurfaceFileName = params.outerSurface
    cm.outerCoordsFileName = params.outerCoords
    cm.curvFileName = params.curv
    cm.anatFileName = params.anatomy
    cm.innerCoords = np.asarray(inner.vtcs, dtype=float).reshape(1, -1, 1, 3)
    cm.innerVtcs = np.asarray(inner_surface.vtcs, dtype=float)
    cm.tris = np.asarray(inner_surface.tris, dtype=float)
    cm.outer = params.outerSurface
    cm.outerCoords = np.asarray(outer.vtcs, dtype=float).reshape(1, -1, 1, 3)
    cm.outerVtcs = np.asarray(outer_surface.vtcs, dtype=float)
    cm.coords = cm.innerCoords
    dim = np.ravel(np.asarray(base.hdr.dim, dtype=float))
    cm.dims = np.asarray([dim[2], dim[1], dim[3]]).reshape(1, 3)   # hdr.dim([3 2 4])
    base.coordMap = cm
    base.type = 2.0
    return base


def _base_field(mat_filename, fieldname):
    """getBaseField: a field of the ``base`` struct stored beside the volume anatomy."""
    if not os.path.isfile(mat_filename):
        return None
    from ..io.matfile import loadmat
    d = loadmat(mat_filename)
    b = d.get("base")
    if b is None or fieldname not in b:
        return None
    return b[fieldname]


def _other_hemisphere(params):
    """importSurfaceOFF's left<->right swap for the bothHemiFlag case."""
    inner = params.innerSurface
    low = inner.lower()
    if "left" in low:
        swap = lambda s: s[:low.index("left")] + "right" + s[low.index("left") + 4:]  # noqa: E731
    elif "right" in low:
        swap = lambda s: s[:low.index("right")] + "left" + s[low.index("right") + 5:]  # noqa: E731
    else:
        return None
    other = params.copy(deep=False)
    for f in ("innerSurface", "innerCoords", "outerSurface", "outerCoords", "curv"):
        if f in other and isinstance(other[f], str) and other[f] != "Same as surface":
            other[f] = swap(other[f])
    return other
