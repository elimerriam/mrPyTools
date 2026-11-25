"""flattenSurfaceMFM.m: cut a patch out of a cortical surface and flatten it (Floater/Tutte).

mrTools' makeFlat calls this with the mid-depth surface (halfway between the white matter and the
grey matter surfaces, in voxel coordinates of the volume anatomy), the start point and radius the
user chose, and the voxel size. The patch is the part of the surface within ``perimDist`` mm of
the start node (geodesic distance along the mesh edges); its perimeter is pinned to a circle of
that radius and every internal node is placed at a weighted mean of its neighbours, which is the
sparse linear system ``X = (speye(size(N)) - N) \\ (P * X_zero)``.

What the port changes (docs/differences.md, "makeFlat and mrFlatMesh"): MATLAB's backslash is
replaced by BiCGSTAB (flatmesh/sparse.py), iterated to a relative residual of 1e-14
(:data:`RTOL`) and refined to the rounding floor, where it agrees with a dense direct solve to
~2e-13 mm and the float32 coordinates written to the patch file come out as MATLAB's (measured
on the reference flats, tests/test_flatmesh.py); everything that decides which vertices and
triangles make the patch, and in which order, is computed with MATLAB's operations in MATLAB's
order. The steps whose results makeFlat never reads are left out: the curvature blur
(``mesh.uniqueCols``), the distance-map image (makeMeshImage/griddata) and the area-error map;
``adjustSpacing`` is off in mrTools (spacingMethod 'None') and not ported.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..mlab import mround
from . import mesh as M
from .sparse import CSRMatrix, bicgstab

__all__ = ["FlatMeshSummary", "CutPatch", "flatten_surface_mfm", "cut_patch_mfm",
           "solve_patch_mfm", "solve_flat_positions", "RTOL", "RTOL_WARN"]

#: the relative residual the position equation is solved to (BiCGSTAB)
RTOL = 1e-14
#: above this final relative residual flattenSurfaceMFM says the solve did not converge
RTOL_WARN = 1e-12


@dataclass
class FlatMeshSummary:
    """flattenSurfaceMFM's ``unfoldMeshSummary`` (indices 0-based):

    * ``startCoords``, ``scaleFactor``: as given;
    * ``uniqueVertices``, ``uniqueFaceIndexList``, ``connectionMatrix``: the patch (sub-mesh);
      its vertices are ``insideNodes`` of the whole surface, in that order;
    * ``internalNodes``, ``orderedUniquePerimeterPoints``: patch vertices off / on the perimeter;
    * ``locs2d``: the flat (x, y) of each patch vertex;
    * ``insideNodes``: indices into the whole surface's unique vertices; ``vertsToUnique``
      maps those to the input vertices (MATLAB's ``ia``), ``UniqueToVerts`` back (``ic``) -- so
      the patch's vertices in the input surface are ``vertsToUnique[insideNodes]``;
    * ``startNode``: the unique vertex nearest to startCoords; ``solve``: the solver's
      :class:`~mrpytools.flatmesh.sparse.SolveInfo` for x and y."""
    startCoords: np.ndarray
    connectionMatrix: CSRMatrix
    uniqueVertices: np.ndarray
    uniqueFaceIndexList: np.ndarray
    internalNodes: np.ndarray
    orderedUniquePerimeterPoints: np.ndarray
    scaleFactor: np.ndarray
    locs2d: np.ndarray
    insideNodes: np.ndarray
    UniqueToVerts: np.ndarray
    vertsToUnique: np.ndarray
    startNode: int = -1
    solve: list = field(default_factory=list)

    @property
    def patch2parent(self) -> np.ndarray:
        """The input-surface vertex of each patch vertex, 0-based (makeFlat's
        ``vertsToUnique(insideNodes)``)."""
        return self.vertsToUnique[self.insideNodes]


def _fmt_d(x) -> str:
    """MATLAB's %d: integers as such, other values in %e notation."""
    x = float(x)
    return "%d" % x if x == int(x) else "%e" % x


def solve_flat_positions(n_mat, p_mat, x_zero, *, rtol=RTOL, cancelled=None, progress=None):
    """The heart of flattenSurfaceMFM: ``X = (speye(size(N)) - N) \\ (P * X_zero)`` for the two
    columns of X_zero, by :func:`~mrpytools.flatmesh.sparse.bicgstab`. Returns ``(X, infos)``."""
    rows = n_mat.row_of_entry()
    diag = rows == n_mat.indices
    if diag.any():                      # (N has no diagonal from a triangle mesh; be general)
        a_vals = -n_mat.data.astype(float)
        a_vals[diag] += 1.0
        a = n_mat.with_data(a_vals)
        missing = np.setdiff1d(np.arange(n_mat.shape[0]), rows[diag])

        def matvec(x):
            y = a.matvec(x)
            y[missing] += x[missing]
            return y
    else:
        def matvec(x):
            return x - n_mat.matvec(x)
    b = p_mat.matvec(x_zero)
    out = np.zeros((n_mat.shape[0], x_zero.shape[1]))
    infos = []
    for j in range(x_zero.shape[1]):
        if progress is not None:
            progress(j / x_zero.shape[1], "Solving position equation")
        x, info = bicgstab(matvec, b[:, j], rtol=rtol, cancelled=cancelled)
        out[:, j] = x
        infos.append(info)
    return out, infos


def flatten_surface_mfm(vertices, face_index_list, start_coords, perim_dist,
                        scale_factor_from_mesh=None, *, disp=None, cancelled=None, progress=None,
                        rtol=RTOL) -> FlatMeshSummary:
    """``unfoldMeshSummary = flattenSurfaceMFM(mesh, startCoords, perimDist, scaleFactorFromMesh)``.

    ``vertices`` (n x 3, ``mesh.vertices``) and ``face_index_list`` (F x 3, **0-based**,
    ``mesh.faceIndexList``) describe the surface; ``start_coords`` is a point in the vertices'
    coordinates, ``perim_dist`` the radius in mm and ``scale_factor_from_mesh`` the voxel size (mm
    per unit of the coordinates; default 1). ``disp(msg)`` gets MATLAB's messages,
    ``progress(fraction, text)`` the stage reached, ``cancelled()`` is polled between stages and
    inside the long loops. Returns a :class:`FlatMeshSummary`.

    The circular cut (:func:`cut_patch_mfm`, Steps 1-2) and the flattening of the patch it cuts
    (:func:`solve_patch_mfm`, Step 3) are separate functions so that makeFlat's other
    flattening methods (flatmesh/methods.py) start from the same cut; run one after the other
    they are this function, message for message and bit for bit."""
    cut = cut_patch_mfm(vertices, face_index_list, start_coords, perim_dist,
                        scale_factor_from_mesh, disp=disp, cancelled=cancelled,
                        progress=progress)
    return solve_patch_mfm(cut, disp=disp, cancelled=cancelled, progress=progress, rtol=rtol)


@dataclass
class CutPatch:
    """flattenSurfaceMFM's state after the cut (Steps 1-2): what Step 3 flattens. ``unfold`` is
    the sub-mesh (:class:`~.mesh.Mesh`, voxel coordinates), ``perim_sub`` its ordered perimeter;
    the other fields go into the :class:`FlatMeshSummary`."""
    start_coords: np.ndarray
    scale_factor: np.ndarray
    perim_dist: float
    unfold: M.Mesh
    perim_sub: np.ndarray
    inside_nodes: np.ndarray
    unique_to_verts: np.ndarray
    verts_to_unique: np.ndarray
    start_node: int


def cut_patch_mfm(vertices, face_index_list, start_coords, perim_dist,
                  scale_factor_from_mesh=None, *, disp=None, cancelled=None,
                  progress=None) -> CutPatch:
    """flattenSurfaceMFM's Steps 1 and 2: the unique vertices and faces of the surface, the
    distances from the start node (Dijkstra), the perimeter at ``perim_dist``, the flood fill
    inside it and the sub-mesh to unfold. Arguments as :func:`flatten_surface_mfm`; returns a
    :class:`CutPatch`."""
    disp = disp or M._no_disp
    report = progress or (lambda fraction, text: None)
    check = cancelled

    start_coords = np.ravel(np.asarray(start_coords, dtype=float))
    if start_coords.size != 3:
        raise ValueError("Error: you must enter 3 start coords")
    disp("****** mrFlatMesh %s *****" % time.strftime("%d-%b-%Y %H:%M:%S"))
    if scale_factor_from_mesh is None:
        scale_factor_from_mesh = [1.0, 1.0, 1.0]
    scale_factor = np.ravel(np.asarray(scale_factor_from_mesh, dtype=float))
    disp("Scale factor %.03f,%.03f,%.03f" % tuple(scale_factor))

    # -- Step 1: the mesh: unique vertices, faces, connection matrix ----------------------------
    report(0.0, "Finding connection matrix")
    unique_vertices, verts_to_unique, unique_to_verts = M.unique_rows(
        np.asarray(vertices, dtype=float))
    faces = M.find_unique_face_index_list(unique_to_verts, face_index_list, disp)
    disp("Finding connection matrix.")
    conn = M.find_connection_matrix(unique_vertices.shape[0], faces)
    mesh = M.Mesh(vertices=unique_vertices, faces=faces, conn=conn)
    # (MATLAB blurs the curvature, mesh.uniqueCols, here: makeFlat never reads it)
    disp("%d connections found" % unique_vertices.shape[0])      # MATLAB prints length(conMat)
    M._check(check)

    disp("Checking group perimeter.")
    edge_list, _ = M.find_group_perimeter(mesh, np.arange(mesh.n), disp)
    if edge_list.size:
        disp("(flattenSurfaceMFM) ERROR - initial mesh is not closed!")
        disp("(flattenSurfaceMFM) If this happens within the region to be flattened, this may "
             "cause a problem")
        disp("(flattenSurfaceMFM) But otherwise, your flat surface may be ok. The following is a "
             "list of the coordinates in the 3D canonical volume from which the problem seems to "
             "be occurring")
        for node in edge_list.ravel(order="F"):
            disp("(flattenSurfaceMFM) (X,Y,Z): (%d, %d, %d)"
                 % tuple(int(c) for c in mround(unique_vertices[node])))
    else:
        disp("Initial mesh is closed.")

    disp("Finding closest mesh point.")
    start_node, sn_dist = M.assign_to_nearest(unique_vertices, start_coords)
    start_node, sn_dist = int(start_node[0]), float(sn_dist[0])
    disp("Start node %d selected at %s voxel units from input coords."
         % (start_node + 1, _fmt_d(np.sqrt(sn_dist))))
    if np.sqrt(sn_dist) > 15:
        disp("** Warning: mesh node far from start coord. Expect trouble.")

    # -- distances from the start node ------------------------------------------------------------
    disp("Finding distances from start node")
    report(0.1, "Finding distances from the start node")
    d_mat = M.find_3d_neighbour_dists(conn, unique_vertices, scale_factor)
    disp("Mean inter-node distance: %.03f" % (float(d_mat.data.sum()) / max(d_mat.nnz, 1)))
    mesh.dist = M.dijkstra(d_mat, start_node)
    M._check(check)

    # -- perimeter and inside nodes ------------------------------------------------------------
    report(0.3, "Defining the perimeter")
    disp("Perimeter minimum distance=%s" % _fmt_d(perim_dist))
    disp("Using threshold to find perimeter(s).")
    disp("Defining perimeters.")
    perimeter_edges, euler = M.find_legal_perimeters(mesh, perim_dist, disp, check)
    disp("Euler number for this set=%s" % ("" if euler is None else euler))
    disp("%d unique perimeter points found." % np.unique(perimeter_edges).size)
    perimeters, _, biggest = M.order_mesh_perimeter_points_all(mesh.n, perimeter_edges, disp)
    ordered_perimeter = perimeters[biggest]

    # the flood fill from the start node may not cross the biggest perimeter
    disp("Doing flood fill.")
    flood, _ = M.flood_fill_find_perim(mesh, float(np.max(mesh.dist[ordered_perimeter])),
                                       start_node, blocked=ordered_perimeter, disp=disp,
                                       cancelled=check)
    inside_nodes = np.concatenate([flood, ordered_perimeter])
    perimeter_edges, euler = M.find_group_perimeter(mesh, inside_nodes, disp)
    disp("Euler condition=%s" % ("" if euler is None else euler))
    M._check(check)

    # -- Step 2: the sub-mesh to unfold -----------------------------------------------------------
    unfold, n_faces = M.mfm_build_sub_mesh(mesh, perimeter_edges, inside_nodes,
                                           ordered_perimeter, disp)
    perim_sub = unfold.extra["orderedUniquePerimeterPoints"]
    return CutPatch(start_coords=start_coords, scale_factor=scale_factor,
                    perim_dist=float(perim_dist), unfold=unfold, perim_sub=perim_sub,
                    inside_nodes=inside_nodes, unique_to_verts=unique_to_verts,
                    verts_to_unique=verts_to_unique, start_node=start_node)


def solve_patch_mfm(cut: CutPatch, *, disp=None, cancelled=None, progress=None,
                    rtol=RTOL) -> FlatMeshSummary:
    """flattenSurfaceMFM's Step 3, mrFlatMesh proper: the perimeter of the cut patch pinned on
    the circle of radius perimDist (assignPerimeterPositions), every other vertex the weighted
    mean of its neighbours (``X = (speye(size(N)) - N) \\ (P * X_zero)``). Returns the
    :class:`FlatMeshSummary`."""
    disp = disp or M._no_disp
    report = progress or (lambda fraction, text: None)
    check = cancelled
    unfold, perim_sub = cut.unfold, cut.perim_sub
    scale_factor, perim_dist = cut.scale_factor, cut.perim_dist

    # -- Step 3: unfold ------------------------------------------------------------------------
    report(0.5, "Solving position equation")
    internal = M.find_np_connection(unfold.n, perim_sub)
    dist_sq = M.find_3d_neighbour_dists(unfold.conn, unfold.vertices, scale_factor)
    full_scaled = M.scale_connection_matrix_to_dist(dist_sq.with_data(np.sqrt(dist_sq.data)))
    n_mat = full_scaled.submatrix(internal, internal)
    p_mat = full_scaled.submatrix(internal, perim_sub)
    x_zero = M.assign_perimeter_positions(perim_dist, unfold.vertices, perim_sub)
    disp("Solving position equation.")
    x, infos = solve_flat_positions(
        n_mat, p_mat, x_zero, rtol=rtol, cancelled=check,
        progress=lambda f, t: report(0.5 + 0.45 * f, t))
    for axis, info in zip("xy", infos):
        disp("(flattenSurfaceMFM) %s: BiCGSTAB %d iterations, relative residual %.2e"
             % (axis, info.iterations, info.relres))
        if info.relres > max(rtol, RTOL_WARN):
            disp("(flattenSurfaceMFM) Warning: the position equation did not converge (relative "
                 "residual %.2e)" % info.relres)

    unfolded2d = np.zeros((unfold.n, 3))
    unfolded2d[internal, :2] = x
    unfolded2d[perim_sub, :2] = x_zero
    disp("Calculating face area distortions")
    area_2d = M.find_face_area(unfolded2d, unfold.faces)
    zero_area = np.flatnonzero(area_2d == 0)
    if zero_area.size:
        disp("".join("Zero 2D area (nodes): %.0f" % (k + 1) for k in zero_area))
    report(1.0, "Flattened")
    disp("****** End mrFlatMesh  %s *****" % time.strftime("%d-%b-%Y %H:%M:%S"))

    return FlatMeshSummary(
        startCoords=cut.start_coords, connectionMatrix=unfold.conn,
        uniqueVertices=unfold.vertices, uniqueFaceIndexList=unfold.faces,
        internalNodes=internal, orderedUniquePerimeterPoints=perim_sub,
        scaleFactor=scale_factor, locs2d=unfolded2d[:, :2].copy(), insideNodes=cut.inside_nodes,
        UniqueToVerts=cut.unique_to_verts, vertsToUnique=cut.verts_to_unique,
        startNode=cut.start_node, solve=infos)
