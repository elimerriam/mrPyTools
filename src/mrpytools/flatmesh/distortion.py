"""How much a flat map distorts the patch: areal, angular and metric distortion per vertex.

For a flat layout ``xy`` of a patch (3-D ``vertices`` in mm, consistently oriented ``faces``):

* **areal**: ``log2`` of the ratio of flat to 3-D area around each vertex (a third of each
  triangle's area, summed), normalised so that the whole patch has ratio 1 -- 0 where areas are
  kept in proportion, +1 where they are doubled, -1 halved. A uniform scaling of the map changes
  nothing (``area_ratio`` reports the patch's total flat / 3-D area).
* **angular** (conformal distortion): for each triangle the singular values s1 >= s2 of the
  Jacobian of the affine map from the 3-D triangle to the flat one; ``log2(s1/s2)`` is 0 for a
  triangle mapped to a similar one and 1 where it is stretched twice as much one way as the
  other. Averaged to the vertices weighted by the triangles' 3-D areas.
* **metric**: for each neighbour pair (:mod:`.geodesic`: the mesh edges and geodesic
  neighbours within a few mm) the relative error ``|flat distance - 3-D geodesic| / geodesic``;
  each vertex gets the mean over its pairs. A pair whose geodesic bends round the patch's edge
  (a notch of the cut) counts only if the flat distance is longer: the straight flat line is
  legitimately shorter there, even in an isometric map. Measured on the map as written, in mm: a
  map at the wrong overall scale (mrFlatMesh's circle) has metric distortion even where its
  areal and angular distortion are 0.
* **folds**: triangles turned over (signed area of the wrong sign).

:meth:`Distortion.summary` gives the median and 95th percentile of |areal|, angular and metric
over the vertices -- the numbers makeFlat reports and stores in the flat base
(``coordMap.distortion``) when its measureDistortion box is ticked or baseValues is a distortion
map. (The distortion *maps* as a flat's background image are io/flat.py's, without the metric.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .patch import face_areas, signed_areas

__all__ = ["Distortion", "compute_distortion", "triangle_singular_values"]


def triangle_singular_values(vertices, faces, xy):
    """The singular values ``(s1, s2)`` (s1 >= |s2|; s2 negative for a triangle turned over) of
    the Jacobian of each triangle's affine map from 3-D (its own plane) to the flat layout."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    u = np.asarray(xy, dtype=float)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    l1 = np.linalg.norm(e1, axis=1)
    nrm = np.cross(e1, e2)
    a2 = np.linalg.norm(nrm, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x2 = np.sum(e1 * e2, axis=1) / l1               # the triangle in its plane:
        y2 = a2 / l1                                    # (0,0), (l1,0), (x2,y2)
        d1 = u[f[:, 1]] - u[f[:, 0]]
        d2 = u[f[:, 2]] - u[f[:, 0]]
        # J [l1 x2; 0 y2] = [d1 d2]  ->  J = [d1 d2] [1/l1 -x2/(l1 y2); 0 1/y2]
        j11 = d1[:, 0] / l1
        j21 = d1[:, 1] / l1
        j12 = (d2[:, 0] - j11 * x2) / y2
        j22 = (d2[:, 1] - j21 * x2) / y2
    # 2x2 singular values: Q +- R with E,F,G,H the conformal/anticonformal parts
    e = (j11 + j22) / 2
    ff = (j11 - j22) / 2
    g = (j21 + j12) / 2
    h = (j21 - j12) / 2
    qq = np.hypot(e, h)
    rr = np.hypot(ff, g)
    return qq + rr, qq - rr


@dataclass
class Distortion:
    """Per-vertex ``areal``, ``angular`` and ``metric`` distortion (NaN for vertices in no
    triangle, or without pairs), ``folds``, ``area_ratio`` (flat / 3-D area of the patch) and
    the overall mean relative error of the neighbour distances (``metric_mean``)."""
    areal: np.ndarray
    angular: np.ndarray
    metric: np.ndarray | None
    folds: int
    area_ratio: float
    metric_mean: float
    n_pairs: int = 0

    def summary(self) -> dict:
        """Median and 95th percentile over the vertices of |areal|, angular and metric
        distortion, plus folds, area ratio and the mean metric error (a flat dict of floats)."""
        def stats(x):
            x = np.asarray(x, dtype=float)
            x = x[np.isfinite(x)]
            if not x.size:
                return float("nan"), float("nan")
            return float(np.median(x)), float(np.percentile(x, 95))
        out = {}
        for name, values in (("areal", np.abs(self.areal)), ("angular", self.angular),
                             ("metric", self.metric if self.metric is not None else [])):
            out[name + "Median"], out[name + "95"] = stats(values)
        out["metricMean"] = float(self.metric_mean)
        out["folds"] = float(self.folds)
        out["areaRatio"] = float(self.area_ratio)
        out["nPairs"] = float(self.n_pairs)
        return out

    def line(self, method, seconds=None) -> str:
        """The one-line summary makeFlat says for a flat."""
        s = self.summary()
        text = ("%s: |areal| %.2f/%.2f, angular %.2f/%.2f (log2, median/95%%), metric "
                "%.1f%%/%.1f%%, %d folds" % (method, s["arealMedian"], s["areal95"],
                                              s["angularMedian"], s["angular95"],
                                              100 * s["metricMedian"], 100 * s["metric95"],
                                              self.folds))
        if abs(self.area_ratio - 1) > 0.005:
            text += ", flat/3-D area %.2f" % self.area_ratio
        if seconds is not None:
            text += ", %.1f s" % seconds
        return text


def compute_distortion(vertices, faces, xy, pairs=None) -> Distortion:
    """The distortion of the layout ``xy`` (n x 2, mm) of the patch ``vertices`` (n x 3, mm)
    with consistently oriented ``faces``; ``pairs`` (:class:`~.geodesic.NeighbourPairs`) for the
    metric distortion (None: no metric)."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    u = np.asarray(xy, dtype=float)
    n = v.shape[0]
    a3 = face_areas(v, f)
    a2 = signed_areas(u, f)
    if a2.sum() < 0:                    # a mirrored layout: measure it as its mirror image
        a2 = -a2
        u = u * np.array([1.0, -1.0])
    folds = int(np.sum(a2 <= 0))
    tot3, tot2 = a3.sum(), a2.sum()
    v3 = np.bincount(f.ravel(), weights=np.repeat(a3 / 3, 3), minlength=n)
    v2 = np.bincount(f.ravel(), weights=np.repeat(a2 / 3, 3), minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (v2 / tot2) / (v3 / tot3)
        areal = np.where((v3 > 0) & (ratio > 0), np.log2(np.where(ratio > 0, ratio, 1.0)),
                         np.nan)
        areal[(v3 > 0) & ~(ratio > 0)] = -np.inf          # a vertex whose triangles turned over
    s1, s2 = triangle_singular_values(v, f, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        tri_ang = np.log2(s1 / np.abs(s2))
    tri_ang[~np.isfinite(tri_ang)] = np.inf
    wsum = np.bincount(f.ravel(), weights=np.repeat(a3, 3), minlength=n)
    finite = np.isfinite(tri_ang)
    acc = np.bincount(f.ravel(), weights=np.repeat(np.where(finite, tri_ang, 0) * a3, 3),
                      minlength=n)
    bad = np.bincount(f.ravel(), weights=np.repeat((~finite).astype(float), 3), minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        angular = np.where(wsum > 0, acc / wsum, np.nan)
    angular[bad > 0] = np.inf
    metric, mean_rel, n_pairs = None, float("nan"), 0
    if pairs is not None and len(pairs):
        rel = np.abs(pairs.relative_errors(u))
        cnt = np.bincount(pairs.i, minlength=n) + np.bincount(pairs.j, minlength=n)
        tot = np.bincount(pairs.i, weights=rel, minlength=n) + \
            np.bincount(pairs.j, weights=rel, minlength=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            metric = np.where(cnt > 0, tot / cnt, np.nan)
        mean_rel = float(rel.mean())
        n_pairs = len(pairs)
    return Distortion(areal=areal, angular=angular, metric=metric, folds=folds,
                      area_ratio=float(tot2 / tot3) if tot3 > 0 else float("nan"),
                      metric_mean=mean_rel, n_pairs=n_pairs)
