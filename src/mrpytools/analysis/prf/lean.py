"""The lean objective of pRFFit's nonlinear fits: one evaluation of fit.py's objective (the
optimizers' -corr for 'nelder-mead' / 'nelder-mead-bnd', the residual vector for
'levenberg-marquardt') computed with far less work than getModelResidual's
(:func:`fit.get_model_residual`), which stays the reference: the prefit, getModelResponse,
every number a fit reports (its r2, r, modelResponse, rfModel, canonicalModel -- computed by
getModelResidual at the parameters the optimizer returns), the interrogator and its live
figure use it. The numbers reported for given parameters do not change; the objective's values
differ at rounding level, which can move the optimizer's path and so a fit's ends within the
optimizer's tolerance ("What may differ", below).

One evaluation, for one parameter vector, runs the model's own formula -- models.Model's
pieces: :meth:`~.models.Model.surround_std`, ``n_alloc``, ``hrf_first``, ``combine``,
``junk`` -- with:

* **separable Gaussian RFs**: on a stimulus grid where x varies along one axis only and y
  along the other (checked exactly, once per operator; either orientation), the RF
  ``exp(-((X-x)^2/d + (Y-y)^2/d))`` is ``gx (x) gy`` with ``gx = exp(-((xs-x)^2)/d)``,
  ``gy = exp(-((ys-y)^2)/d)``, ``d = 2*s^2`` (gaussian_rf's per-axis terms; another grid: the
  full formula). A parameter that is not finite, or ``d`` not positive and finite (s = 0, an
  underflow): getModelResidual for that evaluation (MATLAB's NaN propagation, NaN*0 in the
  products). A model whose RF is not a separable Gaussian (models.Model.separable_rf False:
  the port's pRF_elliptical) has its RF built by its own models.Model.rf -- the function
  getModelResidual calls -- at the coordinates of the kept pixels (below), where every width
  it divides by (models.Model.rf_widths) gives a positive, finite ``2*sd^2`` (so that no pixel,
  dropped ones included, is NaN), else getModelResidual;
* **the pixels that are zero in every frame dropped** (models.StimOperator.pruned, per run;
  made at the first use and kept on the operator -- in a worker process memory-mapped from the
  files the driver writes with the operator's arrays, which make them without keeping them):
  the RF evaluated on the kept pixels only, rounded to single for a single
  operator as StimOperator.response rounds it. Double frames: the centre's and the surround's
  rows in one matrix product (one pass over the C-ordered frames). Single frames: one product
  per RF on Fortran-ordered frames -- StimOperator.response's dot product per frame: measured
  with OpenBLAS (143 x 192 pixels, a disc of 58 %), the two-row product was not faster (335-399
  against 307 us) and rounded twice as much (median 2.1e-7 against 1.0e-7 relative), and
  C-ordered frames made each frame's sum an axpy over the pixels that rounded 12 times as much
  (1.2e-6); where no pixel is dropped the products are then StimOperator.response's bit for
  bit (the same matrix and call; the separable RF rounds to the same singles but at a rare
  pixel where its double value lies next to a rounding boundary);
* **the linear steps after the products as matrices** per run, built by pushing unit impulses
  (one batch) through the existing functions in the order getModelResidual and the model apply
  them (the model's before / after -- convolveModelResponseWithHRF with the fit's HRF:
  fitParams' canonical one, or with hrfType 'GLMsingle library' the library kernel the
  objective is made for (:func:`objective`'s ``hrf``) --, the junk frames dropped --, then
  applyConcatFiltering or the mean removed): one matrix filter o drop o conv for the models
  that convolve after their nonlinearity (gaussian, gaussian-css, gaussian-diffs,
  gaussian-divs, gaussian-elliptical, and divNorm-neural, whose division of its two drives comes
  before the HRF); the convolution per drive and filter o drop after the
  nonlinearity for
  pRF_DoG_CSS and pRF_divNorm; for gaussian-hdr (its HRF fitted) the HRF and the convolution at
  each evaluation, filter o drop folded. A run whose model would be resampled (its length not
  the run's) or whose hipass filter's length is not the series' (applyConcatFiltering's
  message): no lean path for that fit;
* **scaleAndOffset and corr in closed form** -- the centred two-regressor formulas (slope
  ``sxy/sxx``, offset ``mean(t) - slope*mean(m)``; ``-corr(m, t)``, which the positive scaling
  does not change) -- only where they provably agree with scaleAndOffset (pinv) and corr to
  rounding; elsewhere getModelResidual for that evaluation. Derivation (``m`` the model, ``t``
  the series, ``T`` frames, ``tc = t - mean(t)``; ``[m 1]``'s singular values ``s_max >=
  s_min`` from its 2 x 2 Gram matrix; pinv's tolerance ``tol = max(T,2)*eps(s_max)``). pinv's
  SVD (LAPACK gesdd) of the tall ``[m 1]`` is a Householder QR first, backward stable column
  by column, then the 2 x 2 triangle's SVD to high relative accuracy: its fitted values and
  residual are accurate to ``O(eps*||t||)`` whatever the columns' scales, its slope to
  ``O(eps*||t||/||m - mean(m)||)`` -- checked against exact rational arithmetic for models of
  1e-9 to 1e13 times sqrt(T), series with mean 0 and 100: residual within 4.4e-16, slope
  within 2e-14 relative. So:

  - a model with a NaN or Inf: scaleAndOffset returns it unscaled and the residual is the
    series; corr is NaN -- getModelResidual;
  - **pinv's rank cut**: pinv drops a column whose singular value is under ``tol``, and its
    solution changes discontinuously there. The model's column -- a model norm tiny against
    sqrt(T), an RF far off the stimulus -- leaves a slope of rounding noise: within a factor
    :data:`MARGIN` of the cut (``s_min <= MARGIN*tol``) -- getModelResidual. The constant's
    column -- a model huge against sqrt(T), e.g. gaussian-css with a large exponent -- leaves
    no offset: that changes nothing beyond rounding where the series is centred (its mean
    rounding against its spread: nelder-mead's scaled series, a betaEachScan run's series; the
    offset is then rounding-level either way), but for a series that is not
    ('levenberg-marquardt''s, uncentred) within MARGIN of the cut -- getModelResidual;
  - **the slope clipped at 0** (``max(beta(1),0)``): the scaled model is then a constant and
    -corr 0/0 up to rounding (NaN, or ~1e-17: tests/test_prf_fit_reference.py, ROUNDING_CORR).
    pinv's slope is ``r*||tc||/||m - mean(m)||`` (``r = corr(m, t)``) within
    ``~eps*||t||/||m - mean(m)||``: its sign is certain where ``r > rho = MARGIN*max(T,2)*eps*
    (||t||/||tc||)*kappa``, ``kappa = s_max/s_min`` where the model's singular value is the
    smaller one (insurance near the tiny-model cut, against a normwise-stable SVD), else 1.
    ``r > rho``: closed form; ``r <= rho`` (a negative slope, or an uncertain one) --
    getModelResidual. With ``r > rho`` the existing -corr of the scaled model ``slope*m +
    offset`` is ``-r`` to rounding: centring removes the offset, the positive slope cancels in
    the correlation, and the offset is rounding-level (the model is demeaned per run, the
    nelder-mead series centred);
  - **betaEachScan** (a slope and offset per run, scaleAndOffset per run on the run's centred
    series): each run's conditions as above with its own ``T_i``, except that a run's slope
    clipped at 0 is computed in closed form too -- where ``|r_i| > rho_i`` pinv's sign is
    certain, and the clipped run is the constant offset ``mean(t_i) - slope_i*mean(m_i)`` of
    the unclipped regression, as scaleAndOffset keeps it --; ``|r_i| <= rho_i`` --
    getModelResidual. Every run clipped (a constant scaled model) -- getModelResidual. The
    nelder-mead objective is then -corr of the concatenated scaled runs with the whole series:
    where that scaled model's centred norm is ``<= MARGIN*max(T,2)*eps*||t||`` (constant up to
    rounding) -- getModelResidual;
  - corr's ``|r| > 1`` clipping (a rounding excess, at most a few ulps of 1) is applied as
    corr applies it;
  - 'levenberg-marquardt''s residual vector is ``t - (slope*m + offset)`` (per run with
    betaEachScan), the conditions as above.
* **subnormal stimulus products**: a nonzero product under ``tiny*K*smax`` (``tiny`` the
  smallest normal number of the products' precision, ``K`` the kept pixels, ``smax`` the
  largest stimulus value: a narrow RF whose tail meets the bar) carries subnormal rounding that
  the two computations do not share (the reference test's subnormal-only prefit rows). Where
  any occurs, the run's model is computed again with them set to 0: if that changes it by more
  than the products' rounding (``eps`` of their precision times the model's largest value: a
  nonlinearity that lifts them, gaussian-css with a small exponent) -- getModelResidual.

Every overflow or invalid operation of this arithmetic (a very narrow or far-off RF's factors,
the products of a css or DoG power that overflowed) is quiet, as in the existing functions
(gaussian_rf, convolveModelResponseWithHRF), and ends in a value that is checked:
getModelResidual then, with its own warnings as before. A fit whose evaluations are left to
getModelResidual :data:`GIVE_UP_AFTER` times in a row takes it directly for the rest of the fit.

**What may differ.** In double (a double operator: 'levenberg-marquardt') the lean value equals
getModelResidual's to rounding (tests/test_prf_lean.py: <= 1e-12, -corr absolute, the residual
vector relative to its norm): -corr measured up to 2e-14; the residual vector within ~5 eps of
the series' norm (measured 1.2e-15) -- relative to its own norm, as the tests compare it, up to
5e-14 at their noise, up to 1.4e-12 for a near-perfect fit (a residual 1/2000 of the series'
norm). In single precision -- MATLAB's, which the nelder-mead fits keep -- the products over
the kept pixels are the same dot products in another blocking, so they differ from
StimOperator.response's at single-precision rounding (about 1e-7 of their scale, the same order
as the port's known difference from MATLAB; without dropped pixels they are equal); everything
after the products is the double computation above, to rounding. The optimizers take another
path where a comparison between two objective values is decided by that rounding, so a fit's
ends -- its params and with them r2, polarAngle, eccentricity, std -- differ within the
optimizer's tolerances: in single precision with dropped pixels (an aperture) almost every
nelder-mead end moves (1 of 84 equal in the benchmark of 2026-12-03; for pRF_gaussian by ~1e-4
of the parameters), without them most stay (78 of 84: the closed form still rounds
differently); along flat directions of a model the series hardly determines (gaussian-divs,
divNorm's constants, pRF_DoG_CSS under 'levenberg-marquardt') the parameters can move a lot --
by factors -- at nearly the same r2 (within ~1e-3 on synthetic voxels); for a nelder-mead fit
driven far off the screen, r2 can turn 0 (a constant scaled model: fit._constant_scaled; NaN or
finite with ``matlab=True``) or positive; 'levenberg-marquardt''s finite-difference
Jacobian magnifies any rounding difference by 1/sqrt(eps), so its ends differ at its
tolerances.

**Per-fit constants** (the matrices, a fixed-HRF model's HRF, the run layout) are kept on the
StimOperator (``op._lean``, one operator per scan; in a worker process one for the whole scan),
keyed by a fingerprint of every input they depend on -- the model, rfType, fitParams' HRF
fields, the concatInfo after pRFFit's own changes (every field: arrays by their type and bytes,
cells, structs and struct arrays element by element), framePeriod, stimT, applyFiltering,
betaEachScan, the algorithm, matlab, the literal power and the precision --, at most
:data:`CACHE_ENTRIES` of them: a stale entry is never used. Within a fingerprint's entry each
HRF has its own constants -- fitParams' canonical HRF, and with hrfType 'GLMsingle library'
(2026-12-03) each library kernel the fit uses, keyed by the library's identity (its file's
SHA-256), the kernel's index and its values: a library fit uses its prefit's HRF and, for the
re-check after the fit (fit.py), all 20, which therefore never evict one another (about 1.5 MB
per HRF for the models that convolve after their nonlinearity on the user's 8-run concatenation
of 1,244 frames, twice that for pRF_DoG_CSS and pRF_divNorm: 30-60 MB per fingerprint for the
20). A value of a type the fingerprint cannot take exactly (not a number, string, array, cell,
struct or struct array): no lean path for that fit. The operator's pruned frames and the
separable grid are the operator's own (once per operator).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from ...io.matfile import MatStruct, MatStructArray
from . import models as M
from .hrf import get_canonical_hrf

__all__ = ["objective", "fingerprint", "evaluate_hrfs", "MARGIN", "CACHE_ENTRIES",
           "GIVE_UP_AFTER", "lean_drives"]

_EPS = float(np.finfo(float).eps)
_TINY = {np.dtype(np.float32): float(np.finfo(np.float32).tiny),
         np.dtype(np.float64): float(np.finfo(np.float64).tiny)}

#: The safety factor of the closed-form conditions (module docstring): the rank cut and the
#: slope's sign kept at MARGIN times the bound of pinv's rounding.
MARGIN = 2.0 ** 10

#: How many fits' constants one operator keeps (least recently used dropped first): fits of
#: different fingerprints (module docstring) -- each with the constants of every HRF it used
#: (fitParams' canonical; with hrfType 'GLMsingle library' up to the library's 20 kernels).
CACHE_ENTRIES = 4

#: After this many evaluations in a row left to getModelResidual, a fit stops trying the lean
#: evaluation: the rest of its evaluations are getModelResidual's, called directly (the same
#: values: what an evaluation left to it returns anyway). A fit where every evaluation falls
#: back -- betaEachScan with a run whose stimulus is blank (its model 0), a series the model
#: never fits -- would otherwise pay for both (15-20 % slower than getModelResidual alone;
#: with this, ~2 % over 300 evaluations). 30: on 168 synthetic fits (every model and
#: algorithm, some voxels at the aperture's edge), 13 gave up, and after it 2263 evaluations
#: would have fallen back and 112 been lean (10: 15 fits, 2556 and 718; 100: 9, 1437 and 0).
GIVE_UP_AFTER = 30

_KNOWN_RF = ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
             "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical", "divNorm-neural")

_NM = ("nelder-mead", "nelder-mead-bnd")


# ----------------------------------------------------------------------------------------------
# what a fit's constants depend on
# ----------------------------------------------------------------------------------------------
class _NoFingerprint(Exception):
    """A value :func:`_key` cannot fingerprint exactly: no lean path for that fit."""


def _key(v):
    """A hashable, exact fingerprint of a fitParams value: arrays by shape, type and bytes,
    cells, structs and struct arrays element by element (recursively), numbers by their bits
    (NaN equals NaN here). Any other type raises :class:`_NoFingerprint` -- a repr could leave
    out what tells two values apart (a struct array's elements, an array's middle)."""
    if v is None:
        return None
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return ("O", v.shape, tuple(_key(x) for x in v.ravel(order="F")))
        if v.dtype.hasobject or isinstance(v, np.ma.MaskedArray):
            raise _NoFingerprint(type(v).__name__)   # (object fields; a mask the bytes omit)
        # (a subclass by its name: np.matrix multiplies otherwise)
        sub = "" if type(v) is np.ndarray else type(v).__name__
        return ("A", sub, v.shape, _dtype_key(v.dtype), np.ascontiguousarray(v).tobytes())
    if isinstance(v, (MatStruct, dict)):
        return ("S", tuple((_key(k), _key(x)) for k, x in v.items()))
    if isinstance(v, MatStructArray):
        return ("SA", v.shape, tuple(v.fieldnames), tuple(_key(e) for e in v))
    if isinstance(v, (list, tuple)):
        return ("L", tuple(_key(x) for x in v))
    if isinstance(v, np.generic):
        if v.dtype.hasobject:
            raise _NoFingerprint(type(v).__name__)
        return ("G", _dtype_key(v.dtype), v.tobytes())  # (numpy scalars: their type and bits)
    if isinstance(v, bool):
        return ("B", v)
    if isinstance(v, int):
        return ("I", int(v))
    if isinstance(v, float):
        return ("F", float(v).hex())
    if isinstance(v, complex):
        return ("C", v.real.hex(), v.imag.hex())
    if isinstance(v, str):
        return ("T", str(v))
    if isinstance(v, bytes):
        return ("Y", bytes(v))
    raise _NoFingerprint(type(v).__name__)


def _dtype_key(dt):
    """A dtype exactly: its type string, a record's fields too."""
    return dt.str if dt.fields is None else (dt.str, str(dt.descr))


_FP_FIELDS = ("rfType", "timelag", "tau", "exponent", "diffOfGamma", "amplitudeRatio",
              "timelag2", "tau2", "exponent2", "canonicalFunction", "canonicalParams",
              "framePeriod", "stimT", "applyFiltering", "betaEachScan", "algorithm")


def _fingerprint(fp, model, algorithm, matlab, literal_power, op, n_params):
    """The fit's key in the operator's cache, or None where an input has a type :func:`_key`
    cannot fingerprint exactly (no lean path for that fit)."""
    try:
        return (model.name, str(algorithm), bool(matlab), _key(literal_power), bool(op.double),
                int(n_params), tuple(_key(fp.get(n)) for n in _FP_FIELDS),
                _key(fp.get("concatInfo")))
    except _NoFingerprint:
        return None


def fingerprint(fp, op, model, algorithm, *, matlab=False, literal_power=None):
    """The fit's fingerprint (module docstring, "Per-fit constants"; None: no lean path for the
    fit), for :func:`objective`'s ``base_key``: a fit that makes one objective per HRF (fit.py
    with hrfType 'GLMsingle library') computes it once."""
    return _fingerprint(fp, model, str(algorithm).lower(), matlab, literal_power, op,
                        int(np.size(fp.initParams)))


# ----------------------------------------------------------------------------------------------
# the operator's own: the separable grid and the pruned frames
# ----------------------------------------------------------------------------------------------
def _grid(X, Y):
    """The separable grid of the RF coordinates: (axis-0 coordinates, axis-1 coordinates,
    whether axis 0 is x) or None (not separable, checked exactly)."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or X.shape != Y.shape or X.size == 0:
        return None
    if np.array_equal(X, np.broadcast_to(X[:, :1], X.shape)) and \
            np.array_equal(Y, np.broadcast_to(Y[:1, :], Y.shape)):
        return (np.ascontiguousarray(X[:, 0]), np.ascontiguousarray(Y[0, :]), True)
    if np.array_equal(X, np.broadcast_to(X[:1, :], X.shape)) and \
            np.array_equal(Y, np.broadcast_to(Y[:, :1], Y.shape)):
        return (np.ascontiguousarray(Y[:, 0]), np.ascontiguousarray(X[0, :]), False)
    return None


class _Pruned:
    """Run i's pruned frames for the lean products: the kept pixels' axis indices (ia, ib; the
    pixels sorted by ib, so the axis-1 factor of a separable RF is ``np.repeat`` of it with
    ``counts``), the frames (kept pixels x frames), the subnormal threshold, the group of runs
    sharing the kept pixels, whether every pixel is kept (the RF as an outer product)."""

    __slots__ = ("ia", "ib", "counts", "mat", "thr", "group", "full", "keep", "f32")


def _operator_info(op, X, Y):
    """The operator's lean information (made once per operator, kept in ``op._lean``): the grid
    of ``X``, ``Y`` (fp.stimX / stimY: the operator's first run's x, y) and per run the pruned
    frames. None when the RF grid does not fit the frames (StimOperator.response's error)."""
    info = op._lean.get("operator")
    if info is not None and info[0] is X and info[1] is Y:
        return info[2]
    shape = np.shape(X)
    if len(shape) != 2:
        return None
    n0, n1 = int(shape[0]), int(shape[1])
    runs = []
    groups = []
    for i in range(1, len(op) + 1):
        keep, mat = op.pruned(i)
        if op.matrix(i).shape[0] != n0 * n1:
            return None
        pr = _Pruned()
        keep = np.asarray(keep)
        pr.keep = keep
        pr.ia = (keep % n0).astype(np.intp)
        pr.ib = (keep // n0).astype(np.intp)
        pr.counts = np.bincount(pr.ib, minlength=n1) if keep.size else np.zeros(n1, np.intp)
        if keep.size and np.any(np.diff(pr.ib) < 0):
            return None                     # (pruned() keeps the pixels in their order)
        pr.mat = mat
        pr.full = keep.size == n0 * n1
        pr.f32 = mat.dtype == np.float32
        smax = float(np.max(np.abs(mat))) if mat.size else 0.0
        pr.thr = _TINY[np.dtype(mat.dtype)] * keep.size * smax if np.isfinite(smax) else 0.0
        pr.group = None
        for g, other in enumerate(groups):
            if other.f32 == pr.f32 and other.keep.size == keep.size and \
                    np.array_equal(other.keep, keep):
                pr.group = g
                break
        if pr.group is None:
            pr.group = len(groups)
            groups.append(pr)
        runs.append(pr)
    info = SimpleNamespace(grid=_grid(X, Y), runs=runs, n_groups=len(groups), n0=n0, n1=n1,
                           kept_xy={})
    op._lean["operator"] = (X, Y, info)
    return info


# ----------------------------------------------------------------------------------------------
# a fit's constants
# ----------------------------------------------------------------------------------------------
class _Run:
    __slots__ = ("i", "n_stim", "n_eff", "n_vols", "start", "stop", "kind", "mats", "ts0", "ts1")


def _build(fp, op, model, matlab, hrf=None):
    """The constants of one fit (None: no lean path for it -- a resampled model, a hipass
    filter of another length, anything getModelResidual would stop at). ``hrf``: the fit's HRF
    (a struct with an ``hrf`` row: a GLMsingle library kernel) -- None: fitParams' canonical
    HRF (getCanonicalHRF), or for a model that fits its HRF (gaussian-hdr) none."""
    ci = fp.concatInfo
    n_runs = int(M._scalar(ci.n))
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    if n_runs < 1 or rt.shape[0] < n_runs or n_runs > len(op):
        return None
    stim_t = np.asarray(fp.stimT, dtype=float).ravel()
    sample_rate = M.median(np.diff(stim_t))
    if hrf is not None and model.hrf_fitted:
        return None                         # (pRFFit refuses this combination before)
    if hrf is None and not model.hrf_fitted:
        # the fixed HRF: getCanonicalHRF(p.canonical, stimDeltaT), p.canonical from fitParams
        p0 = model.get_fit_params(fp, np.asarray(fp.initParams, dtype=float).ravel())
        hrf = get_canonical_hrf(p0.canonical, sample_rate)
    if hrf is not None and (np.size(hrf.hrf) == 0 or not np.all(np.isfinite(hrf.hrf))):
        return None
    apply_filtering = "applyFiltering" in fp and _true(fp.applyFiltering)
    runs = []
    start = 0
    for i in range(1, n_runs + 1):
        r = _Run()
        r.i = i
        r.n_stim = op.n_frames(i)
        n = model.n_alloc(fp, i, op, matlab)
        r.n_eff = r.n_stim if n is None else max(r.n_stim, int(n))
        r.n_vols = int(rt[i - 1, 1] - rt[i - 1, 0] + 1)
        r.ts0, r.ts1 = int(rt[i - 1, 0]) - 1, int(rt[i - 1, 1])
        eye = np.eye(r.n_eff)
        dropped = model.drop_junk(fp, eye, i, matlab)
        if dropped.shape[1] != r.n_vols:
            return None                     # getModelResidual resamples this run's model
        if apply_filtering:
            hp = M._cell_item(M._get(ci, "hipassfilter"), i)
            if hp is not None and np.size(hp) and np.size(hp) != r.n_vols:
                return None                 # applyConcatFiltering's mismatch message
            def filt(x, i=i):
                return M.apply_concat_filtering(x, ci, i)
        else:
            def filt(x):
                return x - np.mean(x, axis=1, keepdims=True)
        if model.hrf_fitted:
            r.kind = "H"
            r.mats = (np.ascontiguousarray(filt(dropped)),)
        elif model.hrf_first:
            r.kind = "C"
            r.mats = (np.ascontiguousarray(model.before(eye, hrf)),
                      np.ascontiguousarray(filt(model.after(fp, eye, hrf, i, matlab))))
        else:
            r.kind = "L"
            r.mats = (np.ascontiguousarray(filt(model.after(fp, eye, hrf, i, matlab))),)
        if not all(np.all(np.isfinite(a)) for a in r.mats):
            return None
        r.start, r.stop = start, start + r.n_vols
        start = r.stop
        runs.append(r)
    return SimpleNamespace(runs=runs, T=start, sample_rate=sample_rate,
                           h=None if hrf is None else np.asarray(hrf.hrf, dtype=float).ravel())


def _true(x) -> bool:
    """MATLAB's ``if x`` (fit.py's): false for empty; true when every element is nonzero."""
    if x is None:
        return False
    if isinstance(x, str):
        return len(x) > 0 and all(c != "\0" for c in x)
    a = np.asarray(x)
    if a.size == 0:
        return False
    if a.dtype == object:
        return all(_true(v) for v in a.ravel())
    return bool(np.all(a != 0))


_UNSET = object()


def _fit_constants(fp, op, model, algorithm, matlab, literal_power, n_params, hrf=None,
                   base_key=_UNSET):
    """The fit's constants from the operator's cache, or made (and kept: at most
    CACHE_ENTRIES fingerprints, each with the constants of every HRF used); None where the fit
    has no lean path (its inputs not fingerprinted exactly, or :func:`_build`'s). ``hrf``: None
    (fitParams' canonical HRF) or (key, struct) -- a GLMsingle library kernel and what
    identifies it; ``base_key``: the fit's fingerprint when the caller has it (:func:`fingerprint`;
    None: no lean path)."""
    key = _fingerprint(fp, model, algorithm, matlab, literal_power, op, n_params) \
        if base_key is _UNSET else base_key
    if key is None:
        return None
    cache = op._lean.setdefault("fits", OrderedDict())
    hkey = None if hrf is None else hrf[0]
    entry = cache.get(key)
    if entry is not None:
        cache.move_to_end(key)
        if hkey in entry:
            return entry[hkey]
    const = _build(fp, op, model, matlab, None if hrf is None else hrf[1])
    if entry is None:
        entry = cache[key] = {}
        while len(cache) > CACHE_ENTRIES:
            cache.popitem(last=False)
    entry[hkey] = const
    return const


# ----------------------------------------------------------------------------------------------
# the objective
# ----------------------------------------------------------------------------------------------
def objective(fp, op, model, algorithm, series, fallback, *, matlab=False, literal_power=None,
              hrf=None, base_key=_UNSET):
    """The lean objective for pRFFit's optimizers (``fun(prm, ts, fparams)``, as fit.py's
    objective), or None when this fit has no lean path. ``fp``: the fit's fitParams (after
    setFitParams, with pRFFit's concatInfo); ``op``: the StimOperator the fit's evaluations use
    (fit._Ctx.stim_operator); ``model``: the models.Model; ``series``: the series the optimizer
    passes (nelder-mead's scaled series, levenberg-marquardt's); ``fallback``: getModelResidual's
    residual, ``fallback(prm, ts, fparams)``, taken wherever the closed form does not provably
    agree (module docstring) -- with the same HRF; ``matlab``, ``literal_power``: the call's (the
    model's combine). ``hrf``: None -- fitParams' canonical HRF, as before 2026-12-03 -- or
    (key, struct): a GLMsingle library kernel (hrflibrary.library_hrf at the stimulus' time
    step) and an exact key of it (the library's SHA-256, its index, its values), whose constants
    get their own entry beside the fit's other HRFs'. ``base_key``: the fit's fingerprint
    (:func:`fingerprint`) when the caller made it already."""
    algorithm = str(algorithm).lower()
    if algorithm not in _NM and algorithm != "levenberg-marquardt":
        return None
    if str(fp.get("rfType")) not in _KNOWN_RF or not isinstance(op, M.StimOperator):
        return None
    try:
        info = _operator_info(op, fp.stimX, fp.stimY)
        if info is None:
            return None
        n_params = int(np.size(fp.initParams))
        const = _fit_constants(fp, op, model, algorithm, matlab, literal_power, n_params,
                               hrf=hrf, base_key=base_key)
    except Exception:  # noqa: BLE001 -- getModelResidual then runs (and stops) as before
        return None
    if const is None:
        return None
    obj = _Objective(fp, op, model, algorithm, info, const, fallback, matlab, literal_power,
                     n_params)
    if not obj.set_series(series):
        return None
    return obj


class _Objective:
    """One fit's lean objective (module docstring); counts its lean evaluations and the ones
    it left to getModelResidual (``n_lean``, ``n_fallback``: together every evaluation);
    ``gave_up``: the evaluation after which it took getModelResidual directly
    (:data:`GIVE_UP_AFTER` fallbacks in a row), None while it tries the lean one."""

    __name__ = "objective"                       # (fminsearch names the function it calls)

    def __init__(self, fp, op, model, algorithm, info, const, fallback, matlab, literal_power,
                 n_params):
        self.fp = fp
        self.op = op
        self.model = model
        self.nm = algorithm in _NM
        self.beta = _true(fp.get("betaEachScan"))
        self.info = info
        self.const = const
        self.fallback = fallback
        self.matlab = bool(matlab)
        self.literal_power = literal_power
        self.n_params = n_params
        # the products' precision: the rounding the subnormal check allows (model_time_course)
        self.eps_products = float(np.finfo(np.float32).eps) if any(
            pr.f32 for pr in info.runs) else _EPS
        self.n_lean = 0
        self.n_fallback = 0
        self.gave_up = None
        self._in_a_row = 0
        self._ts = None
        self._ok = False

    def restart(self):
        """Forget the evaluations so far: the counts and the give-up state start again.
        pRFFit evaluates a model's start candidates (pRF_elliptical's shape grid,
        fit._best_start) with this objective, then restarts it, so that its counts are the
        optimizer's evaluations (together its funcCount)."""
        self.n_lean = 0
        self.n_fallback = 0
        self.gave_up = None
        self._in_a_row = 0

    # -- the series ----------------------------------------------------------------------------
    def set_series(self, ts) -> bool:
        """The series' statistics (the optimizers pass the same series at every evaluation);
        False when it does not fit the model (getModelResidual then stops, as before)."""
        self._ts = ts
        self._ok = False
        t = np.asarray(ts, dtype=float).ravel()
        T = self.const.T
        if t.size != T or not np.all(np.isfinite(t)):
            return False
        s = SimpleNamespace()
        s.t = t
        s.tbar = np.sum(t) / T
        s.tc = t - s.tbar
        syy = float(s.tc @ s.tc)
        if not syy > 0:
            return False
        s.sqrt_syy = math.sqrt(syy)
        s.tt = float(t @ t)
        s.ratio = math.sqrt(s.tt) / s.sqrt_syy
        s.centred = _centred(s.tbar, T, s.sqrt_syy)
        s.runs = []
        if self.beta:
            for r in self.const.runs:
                ti = t[r.ts0:r.ts1]
                if ti.size != r.n_vols:
                    return False
                ti = ti - np.mean(ti)
                tbar = np.sum(ti) / ti.size
                tci = ti - tbar
                syy_i = float(tci @ tci)
                if not syy_i > 0:
                    return False
                s.runs.append((ti, tci, tbar, math.sqrt(syy_i),
                               math.sqrt(float(ti @ ti) / syy_i),
                               _centred(tbar, ti.size, math.sqrt(syy_i))))
        self.s = s
        self._ok = True
        return True

    # -- one evaluation ------------------------------------------------------------------------
    def __call__(self, prm, ts, fparams):
        if self.gave_up is None:
            if ts is not self._ts:
                self.set_series(ts)
            val = self.evaluate(prm) if self._ok else None
            if val is not None:
                self.n_lean += 1
                self._in_a_row = 0
                return val
            self._in_a_row += 1
            if self._in_a_row >= GIVE_UP_AFTER:
                # (the rest of this fit: getModelResidual directly -- what it got anyway)
                self.gave_up = self.n_lean + self.n_fallback + 1
        self.n_fallback += 1
        return self.fallback(prm, ts, fparams)

    def evaluate(self, prm):
        """The lean value at ``prm``, or None where getModelResidual must be taken. Its
        floating-point exceptions are quiet (module docstring): where one matters, the value
        is not finite and None is returned."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            m = self.model_time_course(prm)
            if m is None:
                return None
            return self._close(m)

    def params(self, P):
        """The model's ``p`` for one parameter vector (getFitParams' fields; no HRF)."""
        p = SimpleNamespace(x=float(P[0]), y=float(P[1]), std=float(P[2]))
        self.model.fields(p, lambda k: float(P[k]))
        return p

    def drives(self, P, p):
        """The stimulus products of every run (nRF x frames, double): the centre's row and the
        surround's; None where getModelResidual must be taken (module docstring)."""
        stds = [p.std]
        s2 = self.model.surround_std(p)
        if s2 is not None:
            stds.append(float(np.asarray(s2, dtype=float)))
        if not self.model.separable_rf:
            return self._drives_rf(p, stds)
        x, y = p.x, p.y
        info = self.info
        g = info.grid
        facs = []
        for s in stds:
            d = 2 * (s * s)                 # (gaussian_rf's 2*(s^2); s*s: no OverflowError)
            if not (d > 0 and math.isfinite(d)):
                return None
            if g is not None:
                c0, c1, x0 = g
                u0, u1 = (x, y) if x0 else (y, x)
                facs.append((np.exp(-(((c0 - u0) ** 2) / d)), np.exp(-(((c1 - u1) ** 2) / d))))
            else:
                full = M.gaussian_rf(self.fp.stimX, self.fp.stimY, x, y, s)
                if not np.all(np.isfinite(full)):
                    return None
                facs.append(np.ravel(full, order="F"))
        rows_by_group = [None] * info.n_groups
        out = []
        for pr in info.runs:
            rows = rows_by_group[pr.group]
            if rows is None:
                if g is not None:
                    if pr.full:
                        rows = [np.multiply.outer(f1, f0).ravel() for f0, f1 in facs]
                    else:
                        # f0[ia] * f1[ib], the kept pixels sorted by ib
                        rows = [np.take(f0, pr.ia) * np.repeat(f1, pr.counts) for f0, f1 in facs]
                else:
                    rows = [f[pr.keep] for f in facs]
                rows = np.stack(rows) if len(rows) > 1 else rows[0][None, :]
                if pr.f32:
                    rows = rows.astype(np.float32)
                rows_by_group[pr.group] = rows
            if pr.f32 and rows.shape[0] > 1:
                # single: one product per RF, StimOperator.response's (a dot product per frame;
                # bit for bit its products where no pixel is dropped)
                out.append(np.asarray(np.concatenate([rows[k:k + 1] @ pr.mat
                                                      for k in range(rows.shape[0])]),
                                      dtype=float))
            else:
                out.append(np.asarray(rows @ pr.mat, dtype=float))
        return out

    def _drives_rf(self, p, stds):
        """:meth:`drives` for a model whose RF is not a separable Gaussian (``separable_rf``
        False: pRF_elliptical): the centre's RF by the model's own :meth:`~.models.Model.rf` --
        the function getModelResidual calls -- evaluated at the coordinates of the pixels each
        run group keeps (made once per operator), a surround's by gaussian_rf there (as
        models.Model.get_model_response builds it), rounded to single for single frames, times
        the pruned frames as :meth:`drives` does. Taken only where every Gaussian width the RFs
        divide by (:meth:`~.models.Model.rf_widths`, the surround's std) gives a ``2*sd^2`` that
        is positive and finite: the RF then has no NaN at any pixel -- a NaN at a dropped pixel
        would make getModelResidual's products NaN (MATLAB's NaN*0), which the kept pixels
        cannot show -- and a NaN or Inf among the kept pixels' values leaves the evaluation to
        getModelResidual too. (Measured 2026-12-03, 143 x 192 pixels, a disc of 58 %: 11-16 %
        faster per voxel than the RF on the full grid with the kept pixels taken; the same
        without dropped pixels.)"""
        widths = [float(np.asarray(w, dtype=float)) for w in self.model.rf_widths(p)] + stds[1:]
        for s in widths:
            d = 2 * (s * s)
            if not (d > 0 and math.isfinite(d)):
                return None
        info = self.info
        rows_by_group = [None] * info.n_groups
        out = []
        for pr in info.runs:
            rows = rows_by_group[pr.group]
            if rows is None:
                xk, yk = self._kept_xy(pr)
                rs = [self.model.rf(SimpleNamespace(stimX=xk, stimY=yk), p)]
                for s in stds[1:]:
                    rs.append(M.gaussian_rf(xk, yk, p.x, p.y, s))
                if not all(np.all(np.isfinite(r)) for r in rs):
                    return None
                rows = np.stack(rs) if len(rs) > 1 else np.asarray(rs[0])[None, :]
                if pr.f32:
                    rows = rows.astype(np.float32)
                rows_by_group[pr.group] = rows
            if pr.f32 and rows.shape[0] > 1:
                out.append(np.asarray(np.concatenate([rows[k:k + 1] @ pr.mat
                                                      for k in range(rows.shape[0])]),
                                      dtype=float))
            else:
                out.append(np.asarray(rows @ pr.mat, dtype=float))
        return out

    def _kept_xy(self, pr):
        """The stimulus coordinates (fp.stimX / stimY) of run group ``pr``'s kept pixels, in
        their order (MATLAB's column-major pixel order): made once per operator."""
        xy = self.info.kept_xy.get(pr.group)
        if xy is None:
            X = np.ravel(np.asarray(self.fp.stimX, dtype=float), order="F")
            Y = np.ravel(np.asarray(self.fp.stimY, dtype=float), order="F")
            xy = (np.ascontiguousarray(X[pr.keep]), np.ascontiguousarray(Y[pr.keep]))
            self.info.kept_xy[pr.group] = xy
        return xy

    def model_time_course(self, prm):
        """The model time course (getModelResidual's modelResponse before scaleAndOffset),
        1-D, or None where getModelResidual must be taken."""
        P = np.asarray(prm, dtype=float).ravel()
        if P.size != self.n_params or not np.isfinite(P).all():
            return None
        p = self.params(P)
        drives = self.drives(P, p)
        if drives is None:
            return None
        return self._course(P, p, drives)

    def _course(self, P, p, drives):
        """:meth:`model_time_course` from the stimulus products ``drives`` (:meth:`drives` at
        ``P``; the same for every HRF of a fit: :func:`evaluate_hrfs`)."""
        h = self.const.h
        if self.model.hrf_fitted:
            c = self.model.canonical(self.fp, lambda k: float(P[k]), False)
            h = np.asarray(get_canonical_hrf(c, self.const.sample_rate).hrf, dtype=float).ravel()
            if h.size == 0 or not np.all(np.isfinite(h)):
                return None
        pieces = []
        dev = 0.0
        for r, pr, dr in zip(self.const.runs, self.info.runs, drives):
            piece = self._piece(r, dr, p, h)
            if not np.isfinite(piece).all():
                return None                 # a NaN or Inf model: scaleAndOffset leaves it
            if pr.thr > 0:
                # products under tiny*K*smax carry subnormal rounding, which the two
                # computations do not share: they must not change the model beyond rounding
                a = np.abs(dr)
                small = (a < pr.thr) & (a > 0)
                if small.any():
                    piece0 = self._piece(r, np.where(small, 0.0, dr), p, h)
                    if not np.isfinite(piece0).all():
                        return None
                    dev = max(dev, float(np.max(np.abs(piece - piece0))))
            pieces.append(piece)
        m = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
        if dev and not dev <= self.eps_products * float(np.max(np.abs(m))):
            return None
        return m

    def _piece(self, r, dr, p, h):
        """Run ``r``'s part of the model from its stimulus products ``dr``: the model's
        combine between the linear steps (as matrices; gaussian-hdr's convolution with this
        evaluation's HRF ``h``)."""
        model = self.model
        if r.n_eff > dr.shape[1]:
            dr = np.concatenate([dr, np.zeros((dr.shape[0], r.n_eff - dr.shape[1]))], axis=1)
        if r.kind == "L":
            v = model.combine(self.fp, [dr[k:k + 1] for k in range(dr.shape[0])], p,
                              self.matlab, self.literal_power)
            return v[0] @ r.mats[0]
        if r.kind == "C":
            dc = dr @ r.mats[0]
            v = model.combine(self.fp, [dc[k:k + 1] for k in range(dc.shape[0])], p,
                              self.matlab, self.literal_power)
            return v[0] @ r.mats[1]
        v = model.combine(self.fp, [dr], p, self.matlab, self.literal_power)[0]
        return np.convolve(v, h)[:r.n_eff] @ r.mats[0]

    # -- scaleAndOffset and corr in closed form -------------------------------------------------
    def _close(self, m):
        s = self.s
        T = m.size
        if not self.beta:
            fit = _regress(m, s.tc, T, s.centred)
            if fit is None:
                return None
            mbar, sxx, sxy, kappa = fit
            r = sxy / math.sqrt(sxx) / s.sqrt_syy
            if not r > MARGIN * max(T, 2) * _EPS * kappa * s.ratio:
                return None                 # a slope clipped at 0, or its sign uncertain
            if self.nm:
                return -(1.0 if r > 1 else r)
            b1 = sxy / sxx
            return s.t - (m * b1 + (s.tbar - b1 * mbar))
        scaled = []
        rising = False
        for r_, (ti, tci, tbar, sqrt_syy, ratio, centred) in zip(self.const.runs, s.runs):
            mi = m[r_.start:r_.stop]
            Ti = mi.size
            fit = _regress(mi, tci, Ti, centred)
            if fit is None:
                return None
            mbar, sxx, sxy, kappa = fit
            r = sxy / math.sqrt(sxx) / sqrt_syy
            if not abs(r) > MARGIN * max(Ti, 2) * _EPS * kappa * ratio:
                return None                 # the run's slope: pinv's sign uncertain
            b1 = sxy / sxx
            b0 = tbar - b1 * mbar
            rising = rising or b1 > 0
            scaled.append(mi * (b1 if b1 > 0 else 0.0) + b0)
        if not rising:
            return None                     # every run clipped: a constant scaled model
        if not self.nm:
            return np.concatenate([ti - ms for (ti, *_rest), ms in zip(s.runs, scaled)])
        ms = scaled[0] if len(scaled) == 1 else np.concatenate(scaled)
        mbar = ms.sum() / T
        mc = ms - mbar
        sxx = float(mc @ mc)
        rho = MARGIN * max(T, 2) * _EPS
        if not (sxx > rho * rho * s.tt and math.isfinite(sxx)):
            return None                     # the scaled model constant up to rounding
        r = float(mc @ s.tc) / math.sqrt(sxx) / s.sqrt_syy
        if abs(r) > 1:
            r = r / abs(r)
        return -r


def evaluate_hrfs(objs, prm) -> list:
    """The lean value of each objective in ``objs`` at ``prm`` -- objectives of one fit (its
    operator, model, series and parameters) that differ only in their HRF (fit.py's re-check
    with the GLMsingle library: the 20 kernels at the fitted parameters) --, the stimulus
    products computed once and shared: each value is the one its own evaluation would give
    (:meth:`_Objective.evaluate`), None where it leaves the evaluation to getModelResidual.
    The objectives' counts are not changed."""
    if not objs:
        return []
    first = objs[0]
    P = np.asarray(prm, dtype=float).ravel()
    out = [None] * len(objs)
    if P.size != first.n_params or not np.isfinite(P).all():
        return out
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p = first.params(P)
        drives = first.drives(P, p)
        if drives is None:
            return out
        for j, obj in enumerate(objs):
            if not obj._ok or obj.info is not first.info or obj.model is not first.model:
                continue
            m = obj._course(P, p, drives)
            out[j] = None if m is None else obj._close(m)
    return out


def _centred(tbar, T, sqrt_syy) -> bool:
    """A series whose mean is rounding against its variation (nelder-mead's scaled series, a
    betaEachScan run's): scaleAndOffset's offset is then rounding-level, so pinv dropping the
    constant (a model huge against sqrt(T)) changes nothing beyond rounding."""
    return abs(tbar) * math.sqrt(T) <= MARGIN * max(T, 2) * _EPS * sqrt_syy


def _regress(m, tc, T, centred):
    """The centred regression of ``tc`` on ``[m 1]``: (mean(m), sxx, sxy, kappa), or None
    where the model is constant, not finite or within MARGIN of a rank cut of pinv's that
    would change the result. ``kappa``: the ratio of the singular values where the model's is
    the smaller one (1 where the constant's is): the slope's sign test (module docstring)."""
    mbar = m.sum() / T
    mc = m - mbar
    sxx = float(mc @ mc)
    if not (sxx > 0 and math.isfinite(sxx)):
        return None
    sxy = float(mc @ tc)
    mm = float(m @ m)
    sm = mbar * T
    # (no Python ** here: it raises on overflow where numpy gives Inf)
    lam = 0.5 * (mm + T) + math.hypot(0.5 * (mm - T), sm)
    s_max = math.sqrt(lam)
    s_min = math.sqrt(T * sxx / lam)
    cut = s_min > MARGIN * max(T, 2) * math.ulp(s_max)
    if mm < T:
        # the model's singular value is the smaller one: dropped at the cut (an RF far off
        # the stimulus), the slope then rounding noise
        return (mbar, sxx, sxy, s_max / s_min) if cut else None
    # the constant's is: dropped at the cut (a model huge against sqrt(T)), the offset then 0 --
    # the same to rounding where the series is centred, else not
    return (mbar, sxx, sxy, 1.0) if (cut or centred) else None


def lean_drives(obj, prm):
    """The stimulus products one lean evaluation of ``obj`` (an objective made by
    :func:`objective`) computes at ``prm``: a list of nRF x frames arrays per run (the
    padding to the model's frames not applied), or None. For tests."""
    P = np.asarray(prm, dtype=float).ravel()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return obj.drives(P, obj.params(P))
