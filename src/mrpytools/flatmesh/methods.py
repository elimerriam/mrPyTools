"""makeFlat's flattening methods: a registry of functions that flatten the cut patch.

makeFlat cuts the same circular patch whatever the method (mrFlatMesh's cut: the vertices within
the geodesic radius of the clicked point, flatten.py :func:`~.flatten.cut_patch_mfm`) and hands
it, as a :class:`~.patch.Patch`, to the method chosen in its dialog. A method is a function
``f(patch, *, disp, progress, cancelled) -> xy`` returning the flat coordinates (n x 2, mm) of
the patch's vertices; :data:`FLATTEN_METHODS` maps the names offered in the dialog to
:class:`FlattenMethod` entries (the function, the suffix added to the patch's file name so that a
new method never overwrites a MATLAB-made patch, and the dialog's help). makeFlat
(analysis/makeflat.py) then orients the result as mrFlatMesh's flat of the same patch, writes it
in writePatchOFF's format and -- when its dialog's measureDistortion box is ticked, or baseValues
is a distortion map -- measures its distortion (:mod:`.distortion`).

* ``mrFlatMesh``: MATLAB's -- the perimeter pinned to a circle of the radius, each inside vertex
  a distance-weighted mean of its neighbours (:func:`~.flatten.solve_patch_mfm`); byte for byte
  the patch MATLAB writes.
* ``conformal``: least-squares conformal maps with a free boundary (:mod:`.conformal`; Lévy et
  al. 2002), scaled to the patch's 3-D area; a fold that the discrete map can leave in a tangle
  of tiny triangles is repaired locally (:func:`~.conformal.untangle`).
* ``distance-preserving``: mris_flatten's objective -- the distortion of the geodesic distances
  between each vertex and its neighbours within 7 mm -- minimised natively from the conformal
  map, with no triangle ever turned over (:mod:`.distance`, :mod:`.geodesic`).

Adding FreeSurfer's mris_flatten later is one more registration: a function that writes the patch
(``patch.vertices``, ``patch.faces``) as a FreeSurfer patch file, runs the program and reads the
flat coordinates back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .patch import Patch, fold_count

__all__ = ["FlattenMethod", "FLATTEN_METHODS", "register_flatten_method", "patch_from_cut",
           "flatten_mrflatmesh", "flatten_conformal", "flatten_distance_preserving"]


@dataclass(frozen=True)
class FlattenMethod:
    """A flattening method: ``function(patch, *, disp, progress, cancelled) -> xy`` (n x 2, mm),
    the ``suffix`` makeFlat adds to the patch's file name ('' keeps MATLAB's name) and the
    ``help`` line of makeFlat's dialog."""
    name: str
    function: Callable
    suffix: str = ""
    help: str = ""

    def __call__(self, patch, **kwargs):
        return self.function(patch, **kwargs)


#: makeFlat's flattenMethod popup, in order (the first is the default)
FLATTEN_METHODS: dict[str, FlattenMethod] = {}


def register_flatten_method(name, function, *, suffix="", help=""):
    """Add (or replace) a flattening method; it appears in makeFlat's flattenMethod popup."""
    FLATTEN_METHODS[name] = FlattenMethod(name=name, function=function, suffix=suffix, help=help)
    return FLATTEN_METHODS[name]


def patch_from_cut(cut, reference=None) -> Patch:
    """The :class:`~.patch.Patch` of mrFlatMesh's cut (:class:`~.flatten.CutPatch`): the
    sub-mesh's vertices in mm (voxel coordinates times the voxel size), its triangles
    consistently oriented -- counterclockwise in ``reference`` (mrFlatMesh's flat of it), if
    given --, its ordered perimeter and connection matrix."""
    unfold = cut.unfold
    vertices = np.asarray(unfold.vertices, dtype=float) * np.ravel(cut.scale_factor)[:3]
    return Patch.from_mesh(vertices, unfold.faces, boundary=cut.perim_sub, conn=unfold.conn,
                           cut=cut, reference=reference)


def _quiet(*args):
    pass


def flatten_mrflatmesh(patch, *, disp=None, progress=None, cancelled=None, rtol=None):
    """mrFlatMesh (flattenSurfaceMFM's Step 3) on the patch's cut; the summary is kept in
    ``patch.cache['mrFlatMesh']``."""
    from .flatten import RTOL, solve_patch_mfm
    if patch.cut is None:
        raise ValueError("(mrFlatMesh) the patch has no mrFlatMesh cut")
    summary = solve_patch_mfm(patch.cut, disp=disp, cancelled=cancelled, progress=progress,
                              rtol=RTOL if rtol is None else rtol)
    patch.cache["mrFlatMesh"] = summary
    return summary.locs2d


def flatten_conformal(patch, *, disp=None, progress=None, cancelled=None):
    """Least-squares conformal map of the patch (free boundary, 3-D area), folds repaired.
    Kept in ``patch.cache['conformal']`` (the distance-preserving method starts from it)."""
    from .conformal import lscm, untangle
    disp = disp or _quiet
    if "conformal" in patch.cache:
        return patch.cache["conformal"].copy()
    if progress is not None:
        progress(0.0, "Conformal map")
    xy, info = lscm(patch.vertices, patch.faces, boundary=patch.boundary, conn=patch.conn,
                    ordering_coords=patch.ordering_coords())
    if cancelled is not None and cancelled():
        from ..core.jobs import Cancelled
        raise Cancelled()
    held = np.zeros(patch.n, dtype=bool)
    held[patch.boundary] = True
    xy, before, after, moved = untangle(xy, patch.vertices, patch.faces, held=held)
    if before:
        disp("(conformal) %d triangles came out turned over; re-embedded %d vertices around them "
             "(%d left)" % (before, moved, after))
    if info["degenerate"]:
        disp("(conformal) %d triangles of zero area left out of the conformal energy"
             % info["degenerate"])
    patch.cache["conformal"] = xy
    if progress is not None:
        progress(1.0, "Conformal map")
    return xy.copy()


def flatten_distance_preserving(patch, *, disp=None, progress=None, cancelled=None, **options):
    """mris_flatten's objective minimised natively (:func:`.distance.distance_preserving_map`)
    from the conformal map (or, if that kept a fold, a mean-value Tutte embedding), with the
    patch's geodesic neighbour pairs (:meth:`.patch.Patch.neighbour_pairs`) -- which this method
    needs whatever makeFlat's measureDistortion box says; cached on the patch, so the distortion
    readout, when asked for, reuses them."""
    from .conformal import tutte_embedding
    from .distance import distance_preserving_map
    disp = disp or _quiet
    report = progress or (lambda f, t: None)
    init = flatten_conformal(patch, disp=disp, cancelled=cancelled,
                             progress=lambda f, t: report(0.05 * f, t))
    if fold_count(init, patch.faces):
        disp("(distance-preserving) the conformal map has folds: starting from a mean-value "
             "Tutte embedding")
        init = tutte_embedding(patch.vertices, patch.faces, patch.boundary)
    pairs = patch.neighbour_pairs(cancelled=cancelled,
                                  progress=lambda f, t: report(0.05 + 0.25 * f, t))
    disp("(distance-preserving) %s" % pairs.describe())
    res = distance_preserving_map(patch.vertices, patch.faces, init, pairs, conn=patch.conn,
                                  ordering_coords=patch.ordering_coords(), cancelled=cancelled,
                                  progress=lambda f, t: report(0.3 + 0.7 * f, t), disp=disp,
                                  **options)
    patch.cache["distance-preserving"] = res
    return res.xy


register_flatten_method(
    "mrFlatMesh", flatten_mrflatmesh,
    help="MATLAB's: the rim pinned to a circle of the radius, the inside a weighted mean of its "
         "neighbours (distorts most near the rim)")
register_flatten_method(
    "conformal", flatten_conformal, suffix="_conformal",
    help="least-squares conformal map with a free rim: angles kept, areas change (sulci and "
         "the rim of large patches shrink); seconds")
register_flatten_method(
    "distance-preserving", flatten_distance_preserving, suffix="_distance",
    help="keeps the distances between each point and its neighbours within 7 mm as measured "
         "along the cortex (FreeSurfer mris_flatten's objective); about 10 s for 15k vertices, a "
         "minute for 40k")
