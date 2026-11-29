"""GLM_v2's roiBaseOverlayPlot interrogator (Plugin/GLM_v2/interrogatorFunctions/
roiBaseOverlayPlot.m, rs and jb 2010): "plot the distribution of current overlay values against
current base anatomy values; uses a box plot if the base anatomy only has two values (0 and 1)".

For each visible ROI a new figure 'ROI anatomy: <roi>' (MATLAB's ``figure``): the current
overlays -- masked by their clips (maskOverlay) and resampled into the base's space
(getBaseSpaceOverlay) -- at the ROI's base voxels, each against the base anatomy's values and
against every later overlay, as a lower-triangle grid of panels (row j-2, column i-1 for overlay
i against column j; the base is column n+1):

* against a base that takes at most two values in the ROI (a vein mask: 0 tissue, 1 veins) a
  notched box plot of the overlay in the 'Veins' and 'Tissue' voxels, titled '<roi> (<n>
  voxels, <%> % veins)' (n: MATLAB's, the tissue voxels), the groups' mean and range under it
  (meanAndRange);
* otherwise a scatter plot, titled '<n>/<N> voxels r=<r> (p=<p>) y=<a>*x+<b>' -- Pearson's r
  with its two-sided p (corrcoef) and the least-squares line, drawn in red when p < .05.

Deviations (docs/differences.md, "GLM_v2 interrogators"):

* **The p-values: a modified t-test** (Clifford, Richardson & Hemon 1989; Dutilleul 1993).
  The overlays are scan-resolution maps interpolated into the base (3 mm scan voxels on a 1 mm
  base: each scan value fills ~27 base voxels) and both images are spatially smooth, so the base
  voxels are not independent observations: MATLAB's corrcoef counts every base voxel, and in
  null simulations (two independent smooth overlays, or an overlay and an independent smooth
  anatomy) 52-89% of its p-values fall below .05. Here every scatter panel tests r with
  t = r*sqrt((n_eff-2)/(1-r^2)) on n_eff-2 degrees of freedom, n_eff = 1 + 1/Var(r), Var(r)
  computed on the samples the panel correlates from both images' spatial autocorrelation:
  each overlay's autocorrelation is estimated at scan resolution from its values at the scan
  voxels the samples are made of (:func:`scan_correlation`: pooled by exact distance, corrected
  for the mean, cut at the first distance where it is no longer positive) and carried to the
  samples through the interpolation weights (:func:`interp_stencil`); the other image enters
  with its values (Var(r | the other image), :func:`conditional_variance`: its own spatial
  structure, e.g. a smooth anatomy, counts as it is). Two overlays: the mean of the two
  conditional variances. The title gives ``[n=<n_eff>]``. Simulated
  (tools/roibaseoverlay_null_simulation.py, docs/differences.md): 3.0-5.2% of null p-values below
  .05 and 0.1-1.3% below .01 for overlays of FWHM 0-2 scan voxels and anatomies of FWHM 0-8 base
  voxels, with linear or nearest interpolation, where MATLAB's are 52-89% (4.8% only against an
  anatomy of independent voxels), and the power that of the test with the true autocorrelation.
* **The notches** (median +- 1.57 IQR/sqrt(n): a location statistic) use the location-type
  effective n of the group's samples under the same overlay autocorrelation,
  n_g * mean variance / variance of the mean (:func:`location_neff`): they cover the median
  91-95% of the time (91% for independent samples), MATLAB's 7-28%.
* ``meanAndRange`` (roiBaseOverlayPlot.m:129,132) does not exist anywhere in mrTools, so MATLAB
  errors whenever it draws a box plot: here it is written as its name and use say
  (:func:`mean_and_range`: ``[string, mean]``, the string printed and put under the box plot).
* Only volume bases: on a flat map MATLAB indexes the flat image with volume coordinates (wrong
  values, or an index error), and getBaseSpaceOverlay is not implemented for surfaces -- both
  raise here, with that reason.
* An ROI with no voxel in the base is skipped (MATLAB plots the previous ROI's voxels under its
  name, or errors for the first ROI); with no visible ROI MATLAB errors ('rois' undefined): a
  warning here.
* The overlays are sampled at the ROI's base voxels only -- the values MATLAB's full
  getBaseSpaceOverlay gives there, without the base-sized arrays (183 MB per overlay on a 0.7 mm
  anatomy).

``matlab=True`` gives MATLAB's p-values (n = the base voxels) and notches (n = the group's base
voxels).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import is_empty
from .figure import BLACK, RED, FigureSpec, Panel, Trace
from .glmv2_interrogators import mask_overlay, overlay_list

__all__ = ["roi_base_overlay_plot", "mean_and_range", "pearson", "box_stats", "base_space_values",
           "Stencil", "stencil_from_points", "interp_stencil", "SampleBox", "Correlation",
           "scan_correlation", "sample_variances", "conditional_variance", "modified_n",
           "location_neff", "SCATTER_COLOR", "BOX_COLOR", "MAX_LAG"]

SCATTER_COLOR = (0.0, 0.447, 0.741)      # MATLAB's first ColorOrder colour (scatter's default)
BOX_COLOR = (0.0, 0.0, 1.0)              # boxplot's boxes
BOX_HALF_WIDTH = 0.25                    # boxplot's 'Widths' 0.5
#: the largest lag (scan voxels, per axis) of an overlay's estimated autocorrelation
MAX_LAG = 6


def mean_and_range(values):
    """``[string, m] = meanAndRange(values)`` -- the function roiBaseOverlayPlot.m:129,132 calls
    and mrTools does not have: ``m`` the mean of the values and ``string`` their mean and range,
    '<mean> [<min> <max>]' with %.3g (MATLAB's ``fprintf`` before the call ends with a tab and no
    new line: the string ends the printed line). NaN for no value."""
    x = np.asarray(values, dtype=float).ravel()
    if x.size == 0:
        return "NaN [NaN NaN]", float("nan")
    m = float(np.mean(x))
    text = "%s [%s %s]" % tuple(mlab.sprintf_g(t, 3) for t in (m, float(x.min()), float(x.max())))
    return text, m


def pearson(x, y, n=None):
    """``[rho, p] = corrcoef([x y])`` for two vectors: Pearson's r and its two-sided p-value,
    ``2*tcdf(-|t|, n-2)`` with ``t = r*sqrt((n-2)/(1-r^2))``. ``n`` the number of independent
    observations the test assumes (default: the number of pairs, as corrcoef; the modified
    t-test's n_eff, not necessarily whole). NaN for n <= 2."""
    from ..specfun import t_upper_tail
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if n is None:
        n = x.size
    if x.size < 2:
        return float("nan"), float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = float(np.sum(xc * yc) / math.sqrt(float(np.sum(xc * xc)) * float(np.sum(yc * yc))))
    r = max(-1.0, min(1.0, r)) if np.isfinite(r) else r
    if not n > 2 or not np.isfinite(r):
        return r, float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * math.sqrt((n - 2) / (1 - r * r)) if abs(r) < 1 else math.copysign(math.inf, r)
    return r, float(2 * t_upper_tail(t, n - 2))


@dataclass
class BoxStats:
    """What boxplot draws for one group: the quartiles (prctile 25, 50, 75), the whisker ends
    (the most extreme values within 1.5 IQR of the box), the outliers beyond them, and the
    notch (median +- 1.57 IQR / sqrt(n))."""
    q1: float
    median: float
    q3: float
    lower: float
    upper: float
    outliers: np.ndarray
    notch_lo: float
    notch_hi: float
    n: int


def box_stats(values, n=None) -> BoxStats:
    """boxplot's numbers for ``values`` ('Whisker' 1.5, 'notch' 'on'); ``n`` the notch's number
    of observations (default: the number of values)."""
    x = np.sort(np.asarray(values, dtype=float).ravel())
    q1, med, q3 = (float(mlab.prctile(x, p)) for p in (25, 50, 75))
    iqr = q3 - q1
    inside = x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]
    lower = float(inside.min()) if inside.size else q1
    upper = float(inside.max()) if inside.size else q3
    out = x[(x < lower) | (x > upper)]
    nn = x.size if n is None else n
    half = 1.57 * iqr / math.sqrt(nn) if nn > 0 else float("nan")
    return BoxStats(q1, med, q3, lower, upper, out, med - half, med + half, int(x.size))


def _box_traces(pos, s: BoxStats) -> list:
    """The lines of one notched box at x = ``pos``: the box (blue), the median (red), the
    whiskers and their caps (black), the outliers (red +)."""
    w = BOX_HALF_WIDTH
    xs = [pos - w, pos - w, pos - w / 2, pos - w, pos - w, pos + w, pos + w, pos + w / 2, pos + w,
          pos + w, pos - w]
    ys = [s.q1, s.notch_lo, s.median, s.notch_hi, s.q3, s.q3, s.notch_hi, s.median, s.notch_lo,
          s.q1, s.q1]
    nan = np.nan
    wx = [pos, pos, nan, pos, pos, nan, pos - w / 2, pos + w / 2, nan, pos - w / 2, pos + w / 2]
    wy = [s.q3, s.upper, nan, s.q1, s.lower, nan, s.upper, s.upper, nan, s.lower, s.lower]
    traces = [Trace(np.array(xs), np.array(ys), "line", BOX_COLOR),
              Trace(np.array([pos - w / 2, pos + w / 2]), np.array([s.median, s.median]), "line",
                    RED),
              Trace(np.array(wx), np.array(wy), "line", BLACK)]
    if s.outliers.size:
        traces.append(Trace(np.full(s.outliers.size, float(pos)), s.outliers, "points", RED,
                            symbol="+"))
    return traces


def _identity_volume_base(v, base2scan) -> bool:
    """getBaseSpaceOverlay skips the resampling for a volume base in the scan's own space."""
    return bool(np.all(np.abs(base2scan - np.eye(4)) < 1e-6) and int(view_get(v, "basetype")) == 0)


def base_space_values(v, overlay_volume, scan, base_num, base_coords, interp_method=None):
    """getBaseSpaceOverlay's values at some base voxels (``base_coords`` 3 x n, 1-based): the
    overlay (scan-sized) at ``base2scan`` times them -- the transform rounded to 1e-7, interp3
    with the interpMethod preference and NaN outside the overlay, as getNewSpaceOverlay -- or,
    when base2scan is the identity on a volume base, the overlay's own values (MATLAB skips the
    resampling). These are the values MATLAB's whole base-sized resampling holds at those voxels:
    a voxel inside the overlay lies in a base slice that is resampled, and one outside gets NaN
    either way."""
    from ..render.basespace import interp_method_or_default
    from ..render.imgproc import interp3
    method = interp_method_or_default(interp_method)
    vol = np.asarray(overlay_volume, dtype=float)
    vol = vol.reshape(vol.shape + (1,) * (3 - vol.ndim))
    c = np.asarray(base_coords, dtype=float)[:3]
    base2scan = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
    if _identity_volume_base(v, base2scan):
        idx = c.astype(np.int64) - 1
        ok = np.all((idx >= 0) & (idx < np.array(vol.shape)[:, None]), axis=0)
        out = np.full(c.shape[1], np.nan)
        out[ok] = vol[idx[0, ok], idx[1, ok], idx[2, ok]]
        return out
    xform = mlab.mround(base2scan / 1e-7) * 1e-7
    oc = xform @ np.vstack([c, np.ones(c.shape[1])])
    return np.asarray(interp3(vol, oc[1], oc[0], oc[2], method, np.nan), dtype=float)


# ==============================================================================================
# the statistics: the interpolation stencil, an overlay's autocorrelation, the modified t-test
# ==============================================================================================
#: interp3's corners in its loop order (rows, then columns, then pages; render/imgproc.py)
_SLOTS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64)


@dataclass(eq=False)
class Stencil:
    """How interp3 makes each sample from the scan's voxels (getNewSpaceOverlay's resampling):
    sample i is ``sum_s w[i, s] * overlay(corner[i] + offsets()[s])`` -- trilinear on the eight
    voxels around its scan coordinates (k = 8 columns of ``w``, in interp3's order; a corner of
    weight 0 is one interp3 ignores), or the nearest voxel (k = 1; also for a volume base in the
    scan's own space, which getBaseSpaceOverlay does not resample). ``corner``: n x 3 0-based scan
    subscripts of the first corner; ``span``: 1 per axis, 0 where the scan has a single voxel
    (interp3 reads it as both corners); ``dims``: the scan's; ``inside``: False for the samples
    outside the scan (NaN in the overlay: no weight)."""
    corner: np.ndarray
    w: np.ndarray
    span: tuple
    dims: tuple
    inside: np.ndarray

    @property
    def n(self) -> int:
        return int(self.w.shape[0])

    def offsets(self) -> np.ndarray:
        """The corners' offsets from ``corner`` (k x 3)."""
        if self.w.shape[1] == 1:
            return np.zeros((1, 3), dtype=np.int64)
        return _SLOTS * np.asarray(self.span, dtype=np.int64)

    def subset(self, keep) -> "Stencil":
        """The stencil of the samples ``keep`` (a boolean mask or indices)."""
        return Stencil(self.corner[keep], self.w[keep], self.span, self.dims, self.inside[keep])


def stencil_from_points(q, dims, method="linear") -> Stencil:
    """The :class:`Stencil` of samples at scan coordinates ``q`` (3 x n, 1-based) in a scan of
    ``dims``, as render/imgproc.py interp3 weighs them ('linear' or 'nearest')."""
    q = np.asarray(q, dtype=float)[:3]
    dims = tuple(int(d) for d in np.ravel(dims)[:3]) + (1,) * max(0, 3 - np.size(dims))
    n = q.shape[1]
    d = np.array(dims, dtype=float)[:, None]
    inside = np.all((q >= 1) & (q <= d), axis=0) if n else np.zeros(0, dtype=bool)
    m = str(method).lower().lstrip("*")
    if m == "nearest":
        g = np.clip(np.floor(np.where(inside, q, 1.0) + 0.5), 1, d).astype(np.int64) - 1
        corner = np.ascontiguousarray(np.where(inside, g, 0).T)
        return Stencil(corner, inside.astype(float)[:, None], (0, 0, 0), dims, inside)
    if m not in ("linear", "trilinear"):
        raise NotImplementedError(f"interp3 method {method!r}")
    qq = np.where(inside, q, 1.0)
    lo = np.empty((3, n), dtype=np.int64)
    t = np.empty((3, n))
    for a in range(3):
        la = np.clip(np.floor(qq[a]), 1, dims[a] - 1) if dims[a] > 1 else np.ones(n)
        lo[a] = la.astype(np.int64)
        t[a] = qq[a] - la
    w = np.empty((n, 8))
    for s, (i, j, k) in enumerate(_SLOTS):
        wr = t[0] if i else 1 - t[0]
        wc = t[1] if j else 1 - t[1]
        wp = t[2] if k else 1 - t[2]
        w[:, s] = wr * wc * wp
    w[~inside] = 0.0
    corner = np.ascontiguousarray(np.where(inside, lo - 1, 0).T)
    span = tuple(1 if dims[a] > 1 else 0 for a in range(3))
    return Stencil(corner, w, span, dims, inside)


def interp_stencil(v, scan, base_num, base_coords, interp_method=None) -> Stencil:
    """The :class:`Stencil` with which :func:`base_space_values` makes the overlay's values at
    ``base_coords`` (3 x n base voxels) from the scan's voxels: the same transform (base2scan
    rounded to 1e-7) and interp3 weights; one voxel each for 'nearest' and for a volume base in
    the scan's own space."""
    from ..render.basespace import interp_method_or_default
    method = interp_method_or_default(interp_method)
    c = np.asarray(base_coords, dtype=float)[:3]
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan))][:3]
    base2scan = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
    if _identity_volume_base(v, base2scan):
        return stencil_from_points(np.floor(c), dims, "nearest")
    xform = mlab.mround(base2scan / 1e-7) * 1e-7
    oc = (xform @ np.vstack([c, np.ones(c.shape[1])]))[:3]
    return stencil_from_points(oc, dims, method)


class SampleBox:
    """The box of scan voxels the samples of a :class:`Stencil` are made of: ``lo`` (its first
    voxel, 0-based), ``shape``, ``used`` (the voxels some sample takes with a nonzero weight) and
    each sample's corners as indices into the box (column-major). :meth:`accumulate` is ``W'z``:
    a value per sample spread back onto the scan voxels with the interpolation weights."""

    def __init__(self, st: Stencil):
        self.stencil = st
        off = st.offsets()
        k = off.shape[0]
        lo = np.full(3, np.iinfo(np.int64).max, dtype=np.int64)
        hi = np.full(3, -1, dtype=np.int64)
        for s in range(k):
            use = st.w[:, s] > 0
            if use.any():
                p = st.corner[use] + off[s]
                lo = np.minimum(lo, p.min(axis=0))
                hi = np.maximum(hi, p.max(axis=0))
        if np.any(hi < 0):                               # no sample with a weight
            lo = np.zeros(3, dtype=np.int64)
            hi = np.zeros(3, dtype=np.int64)
        self.lo = lo
        self.shape = tuple(int(x) for x in hi - lo + 1)
        sh = np.array(self.shape, dtype=np.int64)
        self.size = int(np.prod(sh))
        self.lin = np.empty((st.n, k), dtype=np.int64)
        used = np.zeros(self.size, dtype=bool)
        for s in range(k):
            p = np.clip(st.corner - lo + off[s], 0, sh - 1)
            self.lin[:, s] = p[:, 0] + sh[0] * (p[:, 1] + sh[1] * p[:, 2])
            used[self.lin[st.w[:, s] > 0, s]] = True
        self.used = used.reshape(self.shape, order="F")
        self._ones = None

    def accumulate(self, z) -> np.ndarray:
        """``W'z`` on the box (z: one value per sample)."""
        z = np.asarray(z, dtype=float)
        out = np.zeros(self.size)
        w = self.stencil.w
        for s in range(w.shape[1]):
            out += np.bincount(self.lin[:, s], weights=w[:, s] * z, minlength=self.size)
        return out.reshape(self.shape, order="F")

    def column_sums(self) -> np.ndarray:
        """``W'1``: how much of each scan voxel the samples hold together."""
        if self._ones is None:
            self._ones = self.accumulate(np.ones(self.stencil.n))
        return self._ones

    def values(self, volume) -> np.ndarray:
        """The box's part of a scan-sized volume."""
        vol = np.asarray(volume)
        vol = vol.reshape(vol.shape + (1,) * (3 - vol.ndim))
        lo, sh = self.lo, self.shape
        return np.asarray(vol[lo[0]:lo[0] + sh[0], lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]],
                          dtype=float)


def _autocorr(f, lags):
    """``A[d] = sum_a f(a) f(a+d)`` for every lag ``|d_i| <= lags[i]`` of a 3-D array (zero
    outside it), lag 0 at the centre of the (2L+1)^3 result: through the FFT of ``f`` padded by
    the lags, which keeps them from wrapping around."""
    shape = [int(s) + int(lag) for s, lag in zip(f.shape, lags)]
    F = np.fft.rfftn(f, s=shape, axes=(0, 1, 2))
    a = np.fft.irfftn(F * np.conj(F), s=shape, axes=(0, 1, 2))
    ix = [np.arange(-lag, lag + 1) % s for s, lag in zip(shape, lags)]
    return a[np.ix_(*ix)]


@dataclass(eq=False)
class Correlation:
    """An overlay's spatial autocorrelation at scan resolution: ``table[L + d]`` the correlation
    of two voxels ``d`` apart (|d_i| <= lags[i]; 0 beyond), 1 at lag 0."""
    table: np.ndarray
    lags: tuple

    def at(self, offsets) -> np.ndarray:
        """The correlations at integer offsets (k x 3): 0 beyond the table."""
        o = np.asarray(offsets, dtype=np.int64) + np.asarray(self.lags, dtype=np.int64)
        ok = np.all((o >= 0) & (o < np.array(self.table.shape)), axis=1)
        out = np.zeros(o.shape[0])
        out[ok] = self.table[o[ok, 0], o[ok, 1], o[ok, 2]]
        return out

    def quad(self, x) -> float:
        """``x' R x`` for ``x`` on a box of scan voxels (R: the correlations between them)."""
        lags = tuple(min(int(lag), s - 1) for lag, s in zip(self.lags, x.shape))
        L = np.asarray(self.lags)
        sub = self.table[tuple(slice(int(L[a]) - lags[a], int(L[a]) + lags[a] + 1)
                               for a in range(3))]
        return float(np.sum(sub * _autocorr(np.asarray(x, dtype=float), lags)))


def scan_correlation(volume, box: SampleBox, voxel_size, max_lag=MAX_LAG) -> Correlation:
    """An overlay's autocorrelation estimated at scan resolution from its values at the scan
    voxels the samples are made of (``box.used``; ``volume`` scan-sized), the correlogram of
    Dutilleul's test: the products of the deviations from their mean summed per lag (up to
    ``max_lag`` voxels per axis), pooled by distance (mm, ``voxel_size``: every lag at the same
    distance in one class), and cut at the first class whose correlation is no longer positive.
    The mean taken out lowers every product by about the variance of the mean; it is put back,
    estimated from the pairs farther apart than the cut -- whose true correlation is taken to be
    0 -- when there are at least as many of them as voxels (bias correction of the correlogram,
    a few iterations as the cut moves)."""
    used = box.used
    m = int(used.sum())
    lags = tuple(min(int(max_lag), s - 1) for s in box.shape)
    table = np.zeros(tuple(2 * lag + 1 for lag in lags))
    table[lags] = 1.0
    if m < 2:
        return Correlation(table, lags)
    vals = box.values(volume)
    f = np.where(used, vals - float(np.mean(vals[used])), 0.0)
    if not np.any(f):
        return Correlation(table, lags)
    A = _autocorr(f, lags)
    N = np.rint(_autocorr(used.astype(float), lags))
    off = np.stack(np.meshgrid(*[np.arange(-lag, lag + 1) for lag in lags], indexing="ij"), -1)
    vs = np.ravel(np.asarray(voxel_size, dtype=float))[:3]
    d2 = np.sum((off * vs) ** 2, axis=-1)
    keys, inv = np.unique(np.round(d2 / max(float(np.min(vs * vs)), 1e-12), 6),
                          return_inverse=True)
    inv = inv.reshape(d2.shape)
    nk = np.bincount(inv.ravel(), weights=N.ravel(), minlength=keys.size)
    ak = np.bincount(inv.ravel(), weights=A.ravel(), minlength=keys.size)
    ck = np.where(nk > 0, ak / np.maximum(nk, 1.0), 0.0)        # classes sorted by distance
    c0 = ck[0]
    cbar, cut = 0.0, None
    for _ in range(8):
        new_cut = keys.size
        for k in range(1, keys.size):
            if nk[k] == 0 or ck[k] + cbar <= 0:
                new_cut = k
                break
        near = float(np.sum(nk[:new_cut]))
        far = float(m) * m - near
        cb = max(float(np.sum(ak[:new_cut])) / far, 0.0) if far >= m else 0.0
        if new_cut == cut and abs(cb - cbar) <= 1e-12 * abs(c0):
            break
        cut, cbar = new_cut, cb
    rho = np.zeros(keys.size)
    rho[:cut] = (ck[:cut] + cbar) / (c0 + cbar)
    return Correlation(rho[inv], lags)


def sample_variances(st: Stencil, corr: Correlation) -> np.ndarray:
    """Each sample's variance relative to the overlay's (``w_i' R w_i``): smaller between the
    scan voxels' centres, where linear interpolation averages several of them."""
    off = st.offsets()
    rc = corr.at((off[None, :, :] - off[:, None, :]).reshape(-1, 3)).reshape(len(off), len(off))
    return np.einsum("ns,st,nt->n", st.w, rc, st.w)


def conditional_variance(box: SampleBox, corr: Correlation, z, q=None) -> float:
    """Var(r | z): the variance of the correlation between the interpolated overlay whose
    autocorrelation is ``corr`` and fixed values ``z`` at the same samples (the other image),
    ``(W'z)' R (W'z) / ((sum_i q_i - s'Rs/n) * z'z)`` with z centred, s = W'1 and q the samples'
    variances: the variance of sum x_i z_i given z over the expected sum of squares of the
    centred overlay. In expectation over z it is Dutilleul's
    tr(B Sx B Sz) / (tr(B Sx) tr(B Sz)). NaN when it is undefined (a constant z or overlay)."""
    z = np.asarray(z, dtype=float).ravel()
    n = z.size
    zc = z - z.mean()
    zz = float(zc @ zc)
    if q is None:
        q = sample_variances(box.stencil, corr)
    den = (float(np.sum(q)) - corr.quad(box.column_sums()) / n) * zz
    num = corr.quad(box.accumulate(zc))
    if not (den > 0) or not np.isfinite(num):
        return float("nan")
    return num / den


def modified_n(box: SampleBox, x, y, corr_x=None, corr_y=None) -> float:
    """The modified t-test's effective number of observations, ``1 + 1/Var(r)``, of the
    correlation between ``x`` and ``y`` at the samples of ``box``: ``corr_y`` (``corr_x``) the
    autocorrelation of the overlay that ``y`` (``x``) is, None for an image taken as it is (the
    anatomy). With both, the mean of the two conditional variances."""
    variances = []
    if corr_y is not None:
        variances.append(conditional_variance(box, corr_y, x))
    if corr_x is not None:
        variances.append(conditional_variance(box, corr_x, y))
    if not variances:
        return float(np.asarray(x).size)
    var = float(np.mean(variances))
    return 1.0 + 1.0 / var if var > 0 else float("nan")


def location_neff(box: SampleBox, corr: Correlation, select, q=None) -> float:
    """The effective number of observations of a location statistic (a mean; the notch's
    median) over the samples ``select`` (a boolean mask), the overlay's autocorrelation ``corr``:
    n_g times the samples' mean variance over the variance of their mean,
    ``n_g * sum q_g / (s_g' R s_g)`` with s_g = W_g'1. Independent samples: n_g; samples that
    copy m scan voxels evenly: m."""
    sel = np.asarray(select, dtype=bool)
    ng = int(sel.sum())
    if ng == 0:
        return 0.0
    if q is None:
        q = sample_variances(box.stencil, corr)
    var_mean = corr.quad(box.accumulate(sel.astype(float)))
    if not (var_mean > 0):
        return float(ng)
    return ng * float(np.sum(q[sel])) / var_mean


# ==============================================================================================
# the interrogator
# ==============================================================================================
def _roi_base_coords(v, roi_num, base_num):
    """roiBaseOverlayPlot.m:61-68: ``xformROIcoords(roi.coords, inv(base2roi), roi.voxelSize,
    baseVoxelSize)`` (not rounded, but xformROIcoords' coordinates are whole voxels), those
    outside the base removed. 3 x n."""
    from ..render.rois import xform_roi_coords
    roi = view_get(v, "roi", roi_num)
    base2roi = view_get(v, "base2roi", roi_num, base_num)
    if is_empty(roi.coords) or is_empty(base2roi):
        return np.zeros((3, 0))
    coords = xform_roi_coords(roi.coords, np.linalg.inv(np.asarray(base2roi, dtype=float)),
                              roi.voxelSize, view_get(v, "baseVoxelSize", base_num))
    if coords is None or coords.size == 0:
        return np.zeros((3, 0))
    coords = np.asarray(coords, dtype=float)[:3]
    dims = np.array([int(d) for d in np.ravel(view_get(v, "baseDims", base_num))][:3]
                    + [1] * max(0, 3 - np.size(view_get(v, "baseDims", base_num))), dtype=float)
    ok = np.all((coords >= 1) & (coords <= dims[:3, None]), axis=0)
    return coords[:, ok]


@dataclass(eq=False)
class _PanelStats:
    """What the modified tests of one ROI's panels need: the samples' stencil, the overlays at
    scan resolution, the scan's voxel size."""
    stencil: Stencil
    volumes: list
    voxel_size: np.ndarray


def roi_base_overlay_plot(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False,
                          matlab=False, show=True):
    """roiBaseOverlayPlot.m (see the module docstring). Shows one new figure per visible ROI and
    returns None (``show=False``: returns the list of FigureSpecs, nothing shown); None after
    MATLAB's warning when no ROI is loaded. The click itself does not matter."""
    if not int(view_get(v, "numberofROIs") or 0):
        mlr.warn("(roiBaseOverlayPlot) Please load at least one ROI")
        return None
    base_num = view_get(v, "currentBase")
    base_type = int(view_get(v, "baseType", base_num))
    if base_type == 1:
        raise NotImplementedError(
            "(roiBaseOverlayPlot) only for volume bases: on a flat map MATLAB indexes the flat "
            "image with volume coordinates (wrong values or an index error)")
    if base_type >= 2:
        raise NotImplementedError("(roiBaseOverlayPlot) only for volume bases "
                                  "(getBaseSpaceOverlay) This function is not implemented for "
                                  "surfaces")
    base_data = np.asarray(view_get(v, "baseData", base_num))
    base_name = str(view_get(v, "baseName", base_num))
    overlays = overlay_list(overlay_num)
    n_ov = len(overlays)
    if not n_ov:
        raise ValueError("(roiBaseOverlayPlot) no overlay to plot")
    mask, data = mask_overlay(v, overlays, scan)
    data = np.where(mask, data, np.nan)                        # overlayData(~mask) = NaN
    names = [str(view_get(v, "overlayName", o)) for o in overlays]
    roi_list = [int(r) for r in np.ravel(view_get(v, "visibleRois"))] \
        if not is_empty(view_get(v, "visibleRois")) else []
    if not roi_list:
        mlr.warn("(roiBaseOverlayPlot) No visible ROI")
        return None
    voxel_size = np.ravel(np.asarray(view_get(v, "scanVoxelSize", scan), dtype=float))[:3]
    specs = []
    for r in roi_list:
        rname = str(view_get(v, "roiName", r))
        coords = _roi_base_coords(v, r, base_num)
        if coords.shape[1] == 0:
            mlr.disp(f"(roiBaseOverlayPlot) ROI {rname} has no voxel in the base anatomy")
            continue
        idx = coords.astype(np.int64) - 1
        base_vals = base_data[idx[0], idx[1], idx[2]].astype(float)
        ov_vals = [base_space_values(v, data[:, :, :, k], scan, base_num, coords)
                   for k in range(n_ov)]
        stats = None if matlab else _PanelStats(
            interp_stencil(v, scan, base_num, coords), [data[:, :, :, k] for k in range(n_ov)],
            voxel_size)
        panels = []
        for i in range(n_ov):
            for j in range(i + 1, n_ov + 1):
                panels.append(_pair_panel(rname, coords, ov_vals, base_vals, names, base_name,
                                          i, j, n_ov, stats))
        spec = FigureSpec(f"ROI anatomy: {rname}", n_ov, n_ov, panels)
        specs.append(spec)
        if show:
            mlr.ui.show_figure(spec, new=True)       # MATLAB's figure('name', ...)
    return None if show else specs


def _pair_panel(rname, coords, ov_vals, base_vals, names, base_name, i, j, n_ov, stats):
    """One panel: overlay i (0-based) against overlay j, or against the base when j == n_ov.
    ``stats``: what the modified tests need (None: MATLAB's n)."""
    y_all = ov_vals[i]
    y_name = names[i][:40]
    if j == n_ov:
        x_all, x_name = base_vals, base_name
    else:
        x_all, x_name = ov_vals[j], names[j]
    x_name = x_name[:50]
    keep = ~np.isnan(y_all) & ~np.isnan(x_all)
    yd, xd = y_all[keep], x_all[keep]
    row, col = j - 1, i                        # subplot(n, n, (j-2)*n + i) with 1-based i, j
    n_total = coords.shape[1]
    box = corr_y = None
    if stats is not None and keep.any():
        box = SampleBox(stats.stencil.subset(keep))
        corr_y = scan_correlation(stats.volumes[i], box, stats.voxel_size)
    if np.unique(xd).size < 3 and j == n_ov:
        return _box_panel(rname, yd, xd, row, col, box, corr_y)
    n_eff = None
    if box is not None:
        corr_x = scan_correlation(stats.volumes[j], box, stats.voxel_size) if j < n_ov else None
        n_eff = modified_n(box, xd, yd, corr_x, corr_y)
    r, p = pearson(xd, yd, n_eff)
    X = np.column_stack([np.ones(xd.size), xd])
    with np.errstate(invalid="ignore"):
        try:
            coef = np.linalg.solve(X.T @ X, X.T @ yd)
        except np.linalg.LinAlgError:
            coef = np.array([np.nan, np.nan])
    traces = [Trace(xd, yd, "points", SCATTER_COLOR, symbol="o")]
    ylim = None
    if p < .05 and xd.size:
        lo, hi = float(xd.min()), float(xd.max())
        traces.append(Trace(np.array([lo, hi]), coef[0] + coef[1] * np.array([lo, hi]), "line",
                            RED))
        pad = 0.05 * (float(yd.max()) - float(yd.min()) or 1.0)
        ylim = (float(yd.min()) - pad, float(yd.max()) + pad)    # set(ylim): the line adds none
    title = "%d/%d voxels r=%.2f (p=%.3f) y=%.3f*x+%.3f" % (yd.size, n_total, r, p, coef[1],
                                                           coef[0])
    if n_eff is not None:
        title += " [n=%.0f]" % n_eff if np.isfinite(n_eff) else " [n=NaN]"
    return Panel(row, col, title=title, xlabel=x_name, ylabel=y_name, traces=traces, ylim=ylim,
                 tag=f"{i + 1},{j + 1}")


def _box_panel(rname, yd, xd, row, col, box, corr):
    """roiBaseOverlayPlot.m:99-134: the box plot of the overlay in the 'Veins' (the larger base
    value; 1 when there is one value) and 'Tissue' (the smaller; 0) voxels. ``box`` and ``corr``
    (None: MATLAB's n) give the notches' location-type effective n. The title is MATLAB's,
    whose voxel count is the tissue voxels' (:123; MATLAB draws it before meanAndRange stops it
    at :129)."""
    values = np.unique(xd)
    if values.size == 1:
        vein_value, tissue_value = 1.0, 0.0
    else:
        vein_value, tissue_value = float(values.max()), float(values.min())
    vein = xd == vein_value
    tissue = xd == tissue_value
    n_all = yd.size
    traces = []
    if vein.any() and tissue.any():
        q = sample_variances(box.stencil, corr) if box is not None else None
        for pos, sel in ((1, vein), (2, tissue)):        # 'grouporder', {'Veins','Tissue'}
            n_eff = None if box is None else location_neff(box, corr, sel, q)
            traces += _box_traces(pos, box_stats(yd[sel], n_eff))
    n_vein, n_tissue = int(vein.sum()), int(tissue.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = n_vein / n_all * 100 if n_all else float("nan")
    title = "%s (%d voxels, %.2f %% veins)" % (rname, n_tissue, pct)
    mlr.disp(rname)
    s_vein, _ = mean_and_range(yd[vein])
    s_tissue, _ = mean_and_range(yd[tissue])
    mlr.disp(f"Veins: {n_vein}/{n_all} voxels\t{s_vein}")
    mlr.disp(f"Tissue: {n_tissue}/{n_all} voxels\t{s_tissue}")
    return Panel(row, col, title=title, xlabel=f"Veins: {s_vein}\nTissue: {s_tissue}",
                 traces=traces, xlim=(0.5, 2.5), xticks=[1, 2], xticklabels=["Veins", "Tissue"],
                 tag="box")
