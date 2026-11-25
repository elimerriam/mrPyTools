"""Flattening a patch of a cortical surface, as mrTools' makeFlat does it, and two other ways.

Ports mrUtilities/surfUtils/flattenSurfaceMFM.m (:mod:`.flatten`: the circular cut and
mrFlatMesh's flattening) and the mrVista helpers in mrUtilities/mrFlatMesh, including the MEX files
dijkstra.cpp and assignToNearest.c (:mod:`.mesh`), with a small sparse matrix and BiCGSTAB in
place of MATLAB's sparse backslash (:mod:`.sparse`; scipy is not used). analysis/makeflat.py
(makeFlat.m) is the caller.

Beyond MATLAB, makeFlat can flatten the same cut patch (:mod:`.patch`) by any method of the
registry in :mod:`.methods` -- mrFlatMesh, a conformal map (:mod:`.conformal`, least-squares
conformal maps) or a distance-preserving map (:mod:`.distance`, mris_flatten's objective with
geodesic neighbour distances from :mod:`.geodesic`) -- and, when asked to, measures the
distortion of the flat (:mod:`.distortion`). The sparse systems those need are factored by
:mod:`.cholesky`.
"""

from .flatten import (CutPatch, FlatMeshSummary, cut_patch_mfm, flatten_surface_mfm,
                      solve_flat_positions, solve_patch_mfm)
from .mesh import (Mesh, assign_to_nearest, dijkstra, find_3d_neighbour_dists,
                   find_connection_matrix, unique_rows)
from .sparse import CSRMatrix, SolveInfo, bicgstab

__all__ = ["FlatMeshSummary", "CutPatch", "flatten_surface_mfm", "cut_patch_mfm",
           "solve_patch_mfm", "solve_flat_positions", "Mesh", "assign_to_nearest", "dijkstra",
           "find_3d_neighbour_dists", "find_connection_matrix", "unique_rows", "CSRMatrix",
           "SolveInfo", "bicgstab"]
