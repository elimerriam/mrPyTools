"""mlrExportOFF (mrLoadRet/File/mlrExportOFF.m): an OFF surface -- the struct loadSurfOFF returns,
or an .off file -- written as a Wavefront .obj or an .stl text file, for 3-D printing and
rendering programs. File > Base anatomy > Export surface (edit/baseanatomy.py) writes the surface
base this way with the colours on screen.

MATLAB's file formats, exactly:

* .obj: a line ``v x y z`` per vertex -- with ``x`` mirrored as ``256 - x`` ("otherwise the
  surfaces seem to flip": the 256 is fixed, whatever the volume's size) -- followed by the
  vertex's grey level (``v x y z g``) or its red, green and blue (``v x y z r g b``) when colours
  are given, numbers as '%f' writes them (6 decimals); then ``f i j k`` per triangle, its
  1-based vertex numbers. No normals, no header.
* .stl (ASCII): ``solid <name>``, then per triangle ``facet normal nx ny nz`` -- the unit
  normal ``cross(v2-v1, v3-v2)/norm`` (NaN for a degenerate triangle) --, ``    outer loop``,
  three ``        vertex x y z`` (not mirrored), ``    endloop``, ``endfacet``; ``endsolid
  <name>``, <name> the file's name without its extensions. STL holds no colours: they are
  ignored with MATLAB's message.

A file name without an extension gets '.obj'; one with another extension is refused (MATLAB's
message, no file). Colours are an n x 1 (grey) or n x 3 (RGB) matrix in 0-1, one row per vertex,
or a .vff file of grey values; others are ignored with MATLAB's messages. What differs from
MATLAB (docs/differences.md, "File and Edit menu items"): the colours are checked before the
file is opened -- MATLAB opens (and so empties) it first and returns without closing it when a
.vff file is missing or empty, leaving an empty file --, and colours with two columns are
ignored with the message for a wrong colour size (MATLAB checks the size of the colours' third
dimension where it means the second, so n x 2 colours pass and writing them fails after the file
is opened; n x 1 x 3 colours pass too and, as there, write the first channel as grey).
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import getext, setext, stripext
from ..io.matfile import MatStruct, is_empty
from ..mlab import sprintf_i

__all__ = ["mlr_export_off", "obj_text", "stl_text"]


def _f(x: float) -> str:
    """MATLAB's ``sprintf('%f', x)``: 6 decimals; NaN, Inf, -Inf as MATLAB writes them."""
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%f" % x


def _rows_f(a) -> list:
    """Each row of ``a`` as its numbers in '%f', separated by spaces."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return []
    if np.all(np.isfinite(a)):
        fmt = " ".join(["%f"] * a.shape[1])
        return [fmt % tuple(row) for row in a.tolist()]
    return [" ".join(_f(x) for x in row) for row in a.tolist()]


def _int_rows(t) -> list:
    """Each row of triangle indices as '%i' writes them (whole numbers as integers)."""
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return []
    if np.all(t == np.trunc(t)) and np.all(np.abs(t) < 2 ** 53):
        return ["%d %d %d" % tuple(row) for row in t.astype(np.int64).tolist()]
    return [" ".join(sprintf_i(x) for x in row) for row in t.tolist()]


def obj_text(vtcs, tris, vertex_colors=None) -> str:
    """writeOBJ's text: the ``v`` lines (x mirrored as 256 - x; with the grey level or the RGB of
    ``vertex_colors`` when given, by MATLAB's rule: one value per vertex when the colours' second
    dimension is 1, else the first three columns of the colours folded to two dimensions), then
    the ``f`` lines."""
    vtcs = np.array(vtcs, dtype=float).reshape(-1, 3) if np.size(vtcs) else np.zeros((0, 3))
    vtcs[:, 0] = 256 - vtcs[:, 0]
    lines = []
    if vertex_colors is not None:
        c = np.asarray(vertex_colors, dtype=float)
        dims = c.shape + (1,) * (3 - c.ndim) if c.ndim < 3 else c.shape
        folded = c.reshape(c.shape[0], -1, order="F") if c.ndim >= 1 else c.reshape(1, 1)
        if dims[1] == 1:
            cols = np.column_stack([vtcs, folded[:, :1]])
        else:
            cols = np.column_stack([vtcs, folded[:, :3]])
        lines.extend("v " + r for r in _rows_f(cols))
    else:
        lines.extend("v " + r for r in _rows_f(vtcs))
    tris = np.asarray(tris, dtype=float).reshape(-1, 3) if np.size(tris) else np.zeros((0, 3))
    lines.extend("f " + r for r in _int_rows(tris))
    return "".join(line + "\n" for line in lines)


def stl_text(vtcs, tris, surface_name: str) -> str:
    """writeSTL's text: ``solid <name>``, a facet per triangle with its unit normal
    ``cross(v2-v1, v3-v2) / norm(...)`` and its three vertices (not mirrored), ``endsolid
    <name>``."""
    vtcs = np.asarray(vtcs, dtype=float).reshape(-1, 3) if np.size(vtcs) else np.zeros((0, 3))
    tris = np.asarray(tris, dtype=float).reshape(-1, 3) if np.size(tris) else np.zeros((0, 3))
    out = [f"solid {surface_name}\n"]
    if len(tris):
        idx = tris.astype(np.int64) - 1
        v1, v2, v3 = vtcs[idx[:, 0]], vtcs[idx[:, 1]], vtcs[idx[:, 2]]
        a, b = v2 - v1, v3 - v2
        n = np.column_stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],      # cross.m's order
                             a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                             a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]])
        with np.errstate(invalid="ignore", divide="ignore"):
            n = n / np.sqrt(np.sum(n * n, axis=1))[:, None]
        for nn, p1, p2, p3 in zip(_rows_f(n), _rows_f(v1), _rows_f(v2), _rows_f(v3)):
            out.append(f"facet normal {nn}\n    outer loop\n        vertex {p1}\n"
                       f"        vertex {p2}\n        vertex {p3}\n    endloop\nendfacet\n")
    out.append(f"endsolid {surface_name}\n")
    return "".join(out)


def mlr_export_off(filename, off, vertex_colors=None):
    """``mlrExportOFF(filename, off, <vertexColors>)``: write the surface ``off`` (a MatStruct
    with ``vtcs`` n x 3 and ``tris`` m x 3, 1-based -- viewGet 'baseSurface', loadSurfOFF -- or
    the name of an .off file) to ``filename``, a Wavefront .obj (with the vertex colours, n x 1
    grey or n x 3 RGB in 0-1, or a .vff file of grey values) or an .stl file. Returns the path
    written, or None after MATLAB's message (``mlr.disp``) when nothing is written: no such
    surface file, not a surface, an unknown extension, a missing or empty .vff file."""
    from .surface import load_surf_off, load_vff
    filename = os.fspath(filename)
    if isinstance(off, str):
        if not os.path.isfile(off):
            mlr.disp(f"(mlrExportOFF) OFF surface file {off} not found")
            return None
        off = load_surf_off(off)
        if off is None:
            return None
    if not isinstance(off, MatStruct) or "vtcs" not in off or "tris" not in off:
        mlr.disp("(mlrExportOFF) Passed in structure is not a off returned by loadSurfOFF")
        return None
    filetype = getext(filename).lower()
    if not filetype:
        filetype = "obj"
        filename = setext(filename, filetype)
    surface_name = stripext(os.path.splitext(os.path.basename(filename))[0])
    if filetype not in ("obj", "stl"):
        mlr.disp(f"(mlrExportOFF) Unrecognized file format {filetype}. Should be stl or obj")
        return None
    n_vtcs = int(np.shape(off.vtcs)[0]) if np.size(off.vtcs) else 0
    colors = None if is_empty(vertex_colors) else vertex_colors
    if colors is not None:
        if isinstance(colors, str):
            if os.path.isfile(colors):
                data, _ = load_vff(colors)
                if data is None or np.size(data) == 0:
                    return None                      # (MATLAB: an empty file is left)
                colors = np.asarray(data, dtype=float).reshape(-1, 1)
            else:
                mlr.disp(f"(mlrExportOFF) {colors} is not a vff file")
                return None
        colors = np.asarray(colors, dtype=float)
        if colors.ndim < 2:
            colors = colors.reshape(-1, 1) if colors.ndim == 1 else colors.reshape(1, 1)
        if filetype == "stl":
            mlr.disp("(mlrExportOFF) STL format cannot handle vertex colors. Ignoring")
            colors = np.zeros((0, 0))
        if colors.shape[0] != n_vtcs:
            mlr.disp("(mlrExportOFF) Vertex colors must have one entry for every vertex. Ignoring")
            colors = np.zeros((0, 0))
        third = colors.shape[2] if colors.ndim >= 3 else 1
        folded_cols = int(np.prod(colors.shape[1:])) if colors.ndim >= 2 else 1
        if third not in (1, 3) or (colors.size and colors.shape[1] != 1 and folded_cols < 3):
            # (MATLAB tests size(vertexColors,3); colours of two columns pass it and fail later)
            mlr.disp("(mlrExportOFF) Vertex colors must be a grayscale color a r,g,b triplet. "
                     "Ignoring")
            colors = np.zeros((0, 0))
        if colors.size == 0:
            colors = None
    if filetype == "stl":
        text = stl_text(off.vtcs, off.tris, surface_name)
    else:
        text = obj_text(off.vtcs, off.tris, colors)
    from .writeguard import check_write
    check_write(filename)               # (inside a read-only session's folder: refused)
    try:
        with open(filename, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    except OSError:
        mlr.disp(f"(mlrExportOFF) Could not open output file {filename}")
        return None
    return filename
