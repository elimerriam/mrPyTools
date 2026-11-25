"""mrFlatMesh: flattening a patch of a cortical surface, as mrTools' makeFlat does it.

Ports mrUtilities/surfUtils/flattenSurfaceMFM.m (:mod:`.flatten`) and the mrVista helpers in
mrUtilities/mrFlatMesh, including the MEX files dijkstra.cpp and assignToNearest.c (:mod:`.mesh`),
with a small sparse matrix and BiCGSTAB in place of MATLAB's sparse backslash (:mod:`.sparse`;
scipy is not used). analysis/makeflat.py (makeFlat.m) is the caller.
"""

from .flatten import FlatMeshSummary, flatten_surface_mfm, solve_flat_positions
from .mesh import (Mesh, assign_to_nearest, dijkstra, find_3d_neighbour_dists,
                   find_connection_matrix, unique_rows)
from .sparse import CSRMatrix, SolveInfo, bicgstab

__all__ = ["FlatMeshSummary", "flatten_surface_mfm", "solve_flat_positions", "Mesh",
           "assign_to_nearest", "dijkstra", "find_3d_neighbour_dists", "find_connection_matrix",
           "unique_rows", "CSRMatrix", "SolveInfo", "bicgstab"]
