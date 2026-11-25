"""Distance-preserving flattening: the metric term of FreeSurfer's mris_flatten, minimised natively.

Fischl, Sereno & Dale (1999), "Cortical surface-based analysis II: inflation, flattening, and a
surface-based coordinate system", NeuroImage 9:195-207, flatten a cut patch by minimising the
distortion of the distances between each vertex and its neighbours within a few mm, measured
along the folded surface, with a term that only punishes triangles turned over. Here:

    E(X) = 1/P sum_pairs ((|x_i - x_j| - d_ij) / d_ij)^2  +  mu/T sum_triangles b(A2/A3)

* the pairs and their geodesic distances ``d_ij`` are :func:`.geodesic.neighbour_pairs` (every
  mesh edge plus up to 12 neighbours per 1 mm band out to 7 mm, mris_flatten's defaults); each
  pair counts by its *relative* error (weights 1/d^2), so that a 7 mm pair does not outweigh an
  edge 50 times over -- the readout's metric distortion is the same relative error. A pair whose
  geodesic bends round a notch of the patch's edge counts only when it comes out longer (an
  isometric map makes it shorter), so that a developable patch has zero energy;
* ``b`` is a barrier on each triangle's flat/3-D area ratio s, zero above s_hat = 0.3 and
  rising to infinity at s = 0: ``b(s) = -(s - s_hat)^2 log(s / s_hat)`` (twice differentiable at
  s_hat; the clamped log barrier of Li et al. 2020, "Incremental potential contact", ACM TOG
  39(4):49), weight mu = 10. It plays the part of mris_flatten's negative-area term and leaves
  the minimiser alone wherever no triangle is squeezed to less than 30% of its area, and no
  triangle can turn over: every step is limited to 90% of the step at which the first triangle
  would (:func:`.patch.flip_time`, exact) and the line search rejects steps that do not lower E.
  (A weaker barrier -- mu = 1, s_hat = 0.1 -- let the stress squeeze some triangles of a 75 mm
  patch to 1e-11 of their area, after which every step was limited by them and the minimisation
  crawled: 600 iterations reached 6 times the energy this setting reaches in 375.) A free
  boundary: no vertex is held.

The minimisation starts from the conformal map (:mod:`.conformal`, scaled to the 3-D area) and
runs L-BFGS (Nocedal 1980) preconditioned with a weighted graph Laplacian of the mesh. Why not
stress majorisation (SMACOF; de Leeuw 1977, Gansner, Koren & North 2004)? A SMACOF step *is*
a gradient step preconditioned with the Laplacian of the pair weights, L_w, with unit length; but
L_w couples every vertex to its neighbours out to 7 mm, so its sparse factor fills in ~100 times
more than the mesh's, and solving with it at every step by conjugate gradients costs tens of
products. The mesh Laplacian -- its edge weights chosen so that it matches L_w on smooth
displacements -- factors in a fraction of a second (:mod:`.cholesky`) and is applied in tens of
milliseconds, and L-BFGS corrects for the rest of the curvature (the barrier, the long pairs)
from its history. The monotone decrease and the positivity of every triangle are kept, as a
majorisation would keep the first; the minimiser is the same.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .cholesky import SparseCholesky
from .patch import fold_count, flip_time, place_unused, signed_areas
from .sparse import CSRMatrix

__all__ = ["StressResult", "stress_energy", "distance_preserving_map", "S_HAT", "MU"]

#: the barrier acts on triangles whose flat area is below this fraction of their 3-D area
S_HAT = 0.3
#: the barrier's weight (per triangle, against the mean squared relative error per pair)
MU = 10.0


@dataclass
class StressResult:
    """What :func:`distance_preserving_map` did: the layout ``xy``, the energy at the start and
    the end, the iterations, why it stopped, the seconds it took and the energy's history."""
    xy: np.ndarray
    energy0: float
    energy: float
    iterations: int
    reason: str
    seconds: float
    history: list = field(default_factory=list)


class _Energy:
    """The objective (:func:`stress_energy`) with everything that does not depend on X
    precomputed."""

    def __init__(self, n, faces, area3, i, j, d, mu=MU, s_hat=S_HAT, bent=None):
        self.n = n
        self.f = np.asarray(faces, dtype=np.int64)
        self.a3 = np.asarray(area3, dtype=float)
        self.i, self.j, self.d = i, j, d
        self.bent = np.zeros(d.size, dtype=bool) if bent is None else np.asarray(bent, bool)
        self.w = 1.0 / (d * d * max(d.size, 1))          # mean of squared relative errors
        self.mu_t = mu / max(self.f.shape[0], 1)
        self.s_hat = s_hat
        good = self.a3 > 0
        self.f, self.a3 = self.f[good], self.a3[good]

    def __call__(self, x, grad=True):
        i, j, f = self.i, self.j, self.f
        diff = x[i] - x[j]
        r = np.sqrt(np.sum(diff * diff, axis=1))
        e = r - self.d
        if self.bent.any():               # a geodesic round the patch's edge may come out shorter
            e = np.where(self.bent, np.maximum(e, 0.0), e)
        energy = float(np.sum(self.w * e * e))
        p = x[f]
        d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area2 = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        s = area2 / self.a3
        if np.any(s <= 0):
            return (np.inf, None) if grad else np.inf
        act = s < self.s_hat
        if act.any():
            sa = s[act]
            dd = sa - self.s_hat
            lg = np.log(sa / self.s_hat)
            energy += self.mu_t * float(np.sum(-dd * dd * lg))
        if not grad:
            return energy
        g = np.zeros_like(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            coef = np.where(r > 0, 2 * self.w * e / r, 0.0)
        gp = coef[:, None] * diff
        for k in range(2):
            g[:, k] = np.bincount(i, weights=gp[:, k], minlength=self.n) - \
                np.bincount(j, weights=gp[:, k], minlength=self.n)
        if act.any():
            db = -2 * dd * lg - dd * dd / sa                 # d b / d s
            c = self.mu_t * db / self.a3[act]                # d E / d area2
            fa = f[act]
            q = p[act]
            # d area2 / d x_k = 0.5 * perp(x_{k+2} - x_{k+1}) (rotated by -90 degrees)
            for k in range(3):
                a_, b_ = q[:, (k + 1) % 3], q[:, (k + 2) % 3]
                gx = 0.5 * (a_[:, 1] - b_[:, 1]) * c
                gy = 0.5 * (b_[:, 0] - a_[:, 0]) * c
                g[:, 0] += np.bincount(fa[:, k], weights=gx, minlength=self.n)
                g[:, 1] += np.bincount(fa[:, k], weights=gy, minlength=self.n)
        return energy, g


def stress_energy(xy, faces, area3, pairs, *, mu=MU, s_hat=S_HAT):
    """The objective at the layout ``xy``: (energy, gradient); energy inf if a triangle has
    turned over."""
    xy = np.asarray(xy, dtype=float)
    return _Energy(xy.shape[0], faces, area3, pairs.i, pairs.j, pairs.d, mu, s_hat,
                   pairs.bent)(xy)


def _preconditioner(n, faces, vertices, pairs):
    """The mesh's graph Laplacian with edge weights that make it match the Gauss-Newton
    Hessian of the pair term on smooth displacements: each pair contributes ``w d^2`` to its two
    vertices, spread over their edges in proportion to the edges' squared lengths. A small
    multiple of the diagonal makes it positive definite (the energy is invariant to
    translations)."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1),
                  axis=0)
    a, b = e[:, 0], e[:, 1]
    l2 = np.sum((vertices[a] - vertices[b]) ** 2, axis=1)
    per_pair = np.full(len(pairs), 1.0 / max(len(pairs), 1))          # w d^2 = 1/P
    load = np.bincount(pairs.i, weights=per_pair, minlength=n) + \
        np.bincount(pairs.j, weights=per_pair, minlength=n)
    s = np.bincount(a, weights=l2, minlength=n) + np.bincount(b, weights=l2, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(s > 0, load / s, 0.0)
    c = 2.0 * (k[a] + k[b]) / 2
    diag = np.bincount(a, weights=c, minlength=n) + np.bincount(b, weights=c, minlength=n)
    reg = 1e-6 * max(float(diag[diag > 0].mean()) if np.any(diag > 0) else 1.0, 1e-300)
    rows = np.concatenate([a, b, np.arange(n)])
    cols = np.concatenate([b, a, np.arange(n)])
    vals = np.concatenate([-c, -c, diag + reg])
    return CSRMatrix.from_coo(rows, cols, vals, (n, n))


def distance_preserving_map(vertices, faces, init, pairs, *, conn=None, ordering_coords=None,
                            mu=MU, s_hat=S_HAT, max_iter=1000, ftol=1e-5, memory=10,
                            cancelled=None, progress=None, disp=None):
    """Minimise :func:`stress_energy` from the layout ``init`` (n x 2, mm; every triangle
    positive) for the patch ``vertices`` (n x 3, mm) with consistently oriented ``faces`` and
    the neighbour ``pairs``. Stops when the energy has gone down by less than ``ftol`` (relative)
    over 10 iterations, after ``max_iter`` iterations, or when no step lowers it.
    ``cancelled()`` is polled at every iteration (raises :class:`mrpytools.core.jobs.Cancelled`),
    ``progress(fraction, text)`` gets reports. Returns a :class:`StressResult`."""
    t0 = time.monotonic()
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = v.shape[0]
    used = np.zeros(n, dtype=bool)
    used[f.ravel()] = True
    a3 = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    x = np.array(init, dtype=float)
    if fold_count(x, f):
        raise ValueError("(distance_preserving_map) the starting layout has triangles turned "
                         "over")
    if signed_areas(x, f).sum() < 0:
        raise ValueError("(distance_preserving_map) the starting layout is mirrored")
    energy_fn = _Energy(n, f, a3, pairs.i, pairs.j, pairs.d, mu, s_hat, pairs.bent)
    # (triangles of zero 3-D area are not in the barrier; they cannot be measured)
    p_mat = _preconditioner(n, f, v, pairs)
    coords = v if ordering_coords is None else np.asarray(ordering_coords, dtype=float)
    chol = SparseCholesky(p_mat, coords, leaf_size=256)
    energy, g = energy_fn(x)
    energy0 = energy
    hist = deque(maxlen=memory)
    gamma = 1.0
    history = [energy]
    reason = "max_iter"
    stalls = 0
    it = 0
    for it in range(1, max_iter + 1):
        if cancelled is not None and cancelled():
            from ..core.jobs import Cancelled
            raise Cancelled()
        # L-BFGS two-loop recursion, H0 = gamma * P^-1
        q = g.copy()
        alphas = []
        for s_k, y_k, rho in reversed(hist):
            a_k = rho * float(np.sum(s_k * q))
            q -= a_k * y_k
            alphas.append(a_k)
        r = gamma * chol.solve(q)
        for (s_k, y_k, rho), a_k in zip(hist, reversed(alphas)):
            b_k = rho * float(np.sum(y_k * r))
            r += (a_k - b_k) * s_k
        step = -r
        slope = float(np.sum(g * step))
        if not slope < 0:
            hist.clear()
            step = -gamma * chol.solve(g)
            slope = float(np.sum(g * step))
            if not slope < 0:
                reason = "no descent direction"
                break
        t_flip = flip_time(x, step, f)
        t = min(1.0, 0.9 * t_flip)
        accepted = False
        for _ in range(40):
            x_new = x + t * step
            e_new, g_new = energy_fn(x_new)
            if e_new <= energy + 1e-4 * t * slope:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            if hist:
                hist.clear()
                continue
            reason = "line search failed"
            break
        s_k = x_new - x
        y_k = g_new - g
        sy = float(np.sum(s_k * y_k))
        if sy > 1e-12 * float(np.linalg.norm(s_k) * np.linalg.norm(y_k)):
            hist.append((s_k, y_k, 1.0 / sy))
            ps = np.column_stack([p_mat.matvec(s_k[:, 0]), p_mat.matvec(s_k[:, 1])])
            gamma = float(np.sum(s_k * ps)) / sy
        x, g = x_new, g_new
        drop = energy - e_new
        energy = e_new
        history.append(energy)
        if progress is not None:
            progress(min(it / max_iter, 1.0), "Minimising distance distortion")
        if len(history) > 10 and history[-11] - energy <= ftol * history[-11]:
            reason = "converged"
            break
        stalls = stalls + 1 if drop <= 0 else 0
        if stalls >= 5:
            reason = "stalled"
            break
    x = place_unused(x, used, conn)
    if disp is not None:
        disp("(distance-preserving) energy %.4g -> %.4g in %d iterations (%s), %.1f s"
             % (energy0, energy, it, reason, time.monotonic() - t0))
    return StressResult(xy=x, energy0=float(energy0), energy=float(energy), iterations=it,
                        reason=reason, seconds=time.monotonic() - t0, history=history)
