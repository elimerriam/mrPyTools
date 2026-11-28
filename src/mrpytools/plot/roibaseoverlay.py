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
  voxels, <%> % veins)', the groups' mean and range under it (meanAndRange);
* otherwise a scatter plot, titled '<n>/<N> voxels r=<r> (p=<p>) y=<a>*x+<b>' -- Pearson's r
  with its two-sided p (corrcoef) and the least-squares line, drawn in red when p < .05.

Deviations (docs/differences.md, "GLM_v2 interrogators"):

* **The n of the statistics.** The overlays are scan-resolution maps interpolated into the
  base (3 mm scan voxels on a 1 mm base: each scan value fills ~27 base voxels), so the base
  voxels' overlay values are not independent observations. MATLAB counts every base voxel: for
  two overlays against each other the correlation test's p is then far too small (in a null
  simulation -- two independent white-noise overlays, linear interpolation -- 71% of p-values
  were below .05), and so are the box plot's notches (median +- 1.57 IQR/sqrt(n): they covered
  the median 34% of the time). Here those two use the effective number of observations of the
  interpolated samples, ``n_eff = trace(C)^2 / trace(C^2)`` with C = W*W' and W their
  interpolation weights on the scan's voxels (:func:`effective_n`: the number of scan voxels for
  nearest-neighbour samples that share them evenly; 159 for the 4096 linearly interpolated
  samples of 216 scan voxels): 4.3% below .05, notches covering the median 82% (90% with
  'nearest'). An overlay against the base anatomy keeps MATLAB's n -- the anatomy's voxels are
  the observations, and for an anatomy whose voxels are independent that test is exact (3.9%
  below .05 in the same simulation); r, the line's coefficients and the counts in the titles are
  unchanged. ``matlab=True`` uses the base voxels' n everywhere, as MATLAB.
* ``meanAndRange`` (roiBaseOverlayPlot.m:129,132) does not exist anywhere in mrTools, so MATLAB
  errors whenever it draws a box plot: here it is written as its name and use say
  (:func:`mean_and_range`: ``[string, mean]``, the string printed and put under the box plot).
* The box plot's title gives the ROI's number of voxels where MATLAB prints the number of tissue
  voxels in that place ('(<nTissue> voxels, <%> % veins)': read as the total, it contradicts the
  percentage): ``matlab=True`` prints MATLAB's.
* Only volume bases: on a flat map MATLAB indexes the flat image with volume coordinates (wrong
  values, or an index error), and getBaseSpaceOverlay is not implemented for surfaces -- both
  raise here, with that reason.
* An ROI with no voxel in the base is skipped (MATLAB plots the previous ROI's voxels under its
  name, or errors for the first ROI); with no visible ROI MATLAB errors ('rois' undefined): a
  warning here.
* The overlays are sampled at the ROI's base voxels only -- the values MATLAB's full
  getBaseSpaceOverlay gives there, without the base-sized arrays (183 MB per overlay on a 0.7 mm
  anatomy).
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
from .glmv2_interrogators import _tick_labels, mask_overlay, overlay_list

__all__ = ["roi_base_overlay_plot", "mean_and_range", "pearson", "box_stats", "base_space_values",
           "interp_weights", "effective_n", "SCATTER_COLOR", "BOX_COLOR"]

SCATTER_COLOR = (0.0, 0.447, 0.741)      # MATLAB's first ColorOrder colour (scatter's default)
BOX_COLOR = (0.0, 0.0, 1.0)              # boxplot's boxes
BOX_HALF_WIDTH = 0.25                    # boxplot's 'Widths' 0.5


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
    observations the test assumes (default: the number of pairs, as corrcoef). NaN for n < 3."""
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
    if np.all(np.abs(base2scan - np.eye(4)) < 1e-6) and int(view_get(v, "basetype")) == 0:
        idx = c.astype(np.int64) - 1
        ok = np.all((idx >= 0) & (idx < np.array(vol.shape)[:, None]), axis=0)
        out = np.full(c.shape[1], np.nan)
        out[ok] = vol[idx[0, ok], idx[1, ok], idx[2, ok]]
        return out
    xform = mlab.mround(base2scan / 1e-7) * 1e-7
    oc = xform @ np.vstack([c, np.ones(c.shape[1])])
    return np.asarray(interp3(vol, oc[1], oc[0], oc[2], method, np.nan), dtype=float)


def interp_weights(v, scan, base_num, base_coords, interp_method=None):
    """The weights with which :func:`base_space_values` (interp3) makes each sample from the
    scan's voxels: ``(rows, cols, vals)`` -- sample index (0-based, into ``base_coords``' columns),
    scan voxel (0-based column-major index) and weight; trilinear on the eight voxels around the
    point (the corners of zero weight left out, as interp3), or one voxel for 'nearest' and for a
    base in the scan's space. Samples outside the scan have no weight."""
    from ..render.basespace import interp_method_or_default
    method = interp_method_or_default(interp_method).lower().lstrip("*")
    c = np.asarray(base_coords, dtype=float)[:3]
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan))][:3]
    dims += [1] * (3 - len(dims))
    base2scan = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
    if np.all(np.abs(base2scan - np.eye(4)) < 1e-6) and int(view_get(v, "basetype")) == 0:
        oc, method = c, "nearest"
    else:
        xform = mlab.mround(base2scan / 1e-7) * 1e-7
        oc = (xform @ np.vstack([c, np.ones(c.shape[1])]))[:3]
    n = oc.shape[1]
    inside = np.all((oc >= 1) & (oc <= np.array(dims, dtype=float)[:, None]), axis=0)
    idx = np.flatnonzero(inside)
    q = oc[:, inside]

    def linear_index(i, j, k):
        return (i - 1) + dims[0] * ((j - 1) + dims[1] * (k - 1))
    if method == "nearest":
        g = np.clip(np.floor(q + 0.5).astype(np.int64), 1, np.array(dims)[:, None])
        return idx, linear_index(g[0], g[1], g[2]), np.ones(idx.size)
    lo = [np.clip(np.floor(q[a]).astype(np.int64), 1, max(dims[a] - 1, 1)) for a in range(3)]
    hi = [np.minimum(lo[a] + 1, dims[a]) for a in range(3)]
    t = [q[a] - lo[a] for a in range(3)]
    rows, cols, vals = [], [], []
    for i, wi in ((lo[0], 1 - t[0]), (hi[0], t[0])):
        for j, wj in ((lo[1], 1 - t[1]), (hi[1], t[1])):
            for k, wk in ((lo[2], 1 - t[2]), (hi[2], t[2])):
                w = wi * wj * wk
                keep = w > 0
                rows.append(idx[keep])
                cols.append(linear_index(i[keep], j[keep], k[keep]))
                vals.append(w[keep])
    del n
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def effective_n(weights, select=None) -> float:
    """The effective number of independent observations in samples made from independent
    scan-voxel values with the interpolation ``weights`` (:func:`interp_weights`; ``select`` a
    boolean mask of the samples kept): ``trace(C)^2 / trace(C^2)`` for C = W*W' -- what the null
    variance of a correlation between two such sample sets (1/n_eff), and of their mean,
    counts. n samples that each copy one of m scan voxels, m/n of them each, give m."""
    rows, cols, vals = weights
    if select is not None:
        keep = np.asarray(select, dtype=bool)[rows]
        rows, cols, vals = rows[keep], cols[keep], vals[keep]
    if vals.size == 0:
        return 0.0
    tr_c = float(np.sum(vals * vals))
    # trace(C^2) = ||W'W||_F^2: the products of each sample's weights, summed per voxel pair
    order = np.argsort(rows, kind="stable")
    rows, cols, vals = rows[order], cols[order], vals[order]
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    counts = np.diff(np.r_[starts, rows.size])
    pa, pb, pw = [], [], []
    for c in np.unique(counts):
        sel = starts[counts == c]
        block = sel[:, None] + np.arange(c)[None, :]            # samples with c weights
        cc, vv = cols[block], vals[block]
        pa.append(np.repeat(cc, c, axis=1).ravel())
        pb.append(np.tile(cc, (1, c)).ravel())
        pw.append((vv[:, :, None] * vv[:, None, :]).ravel())
    a, b, w = np.concatenate(pa), np.concatenate(pb), np.concatenate(pw)
    _, inv = np.unique(np.stack([a, b]), axis=1, return_inverse=True)
    g = np.bincount(np.ravel(inv), weights=w)
    return tr_c * tr_c / float(np.sum(g * g))


def _roi_base_coords(v, roi_num, base_num):
    """roiBaseOverlayPlot.m:226-233: ``xformROIcoords(roi.coords, inv(base2roi), roi.voxelSize,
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
        weights = None if matlab else interp_weights(v, scan, base_num, coords)
        panels = []
        for i in range(n_ov):
            for j in range(i + 1, n_ov + 1):
                panels.append(_pair_panel(rname, coords, ov_vals, base_vals, names, base_name,
                                          i, j, n_ov, weights))
        spec = FigureSpec(f"ROI anatomy: {rname}", n_ov, n_ov, panels)
        specs.append(spec)
        if show:
            mlr.ui.show_figure(spec, new=True)       # MATLAB's figure('name', ...)
    return None if show else specs


def _pair_panel(rname, coords, ov_vals, base_vals, names, base_name, i, j, n_ov, weights):
    """One panel: overlay i (0-based) against overlay j, or against the base when j == n_ov.
    ``weights``: the samples' interpolation weights (None: MATLAB's n)."""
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
    if np.unique(xd).size < 3 and j == n_ov:
        return _box_panel(rname, yd, xd, keep, row, col, weights)
    # two overlays: the effective n of their interpolated samples; the base: its voxels
    n_eff = effective_n(weights, keep) if (weights is not None and j < n_ov) else None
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
        title += " [n=%.0f]" % n_eff
    return Panel(row, col, title=title, xlabel=x_name, ylabel=y_name, traces=traces, ylim=ylim,
                 tag=f"{i + 1},{j + 1}")


def _box_panel(rname, yd, xd, keep, row, col, weights):
    """roiBaseOverlayPlot.m:264-299: the box plot of the overlay in the 'Veins' (the larger base
    value; 1 when there is one value) and 'Tissue' (the smaller; 0) voxels. ``keep``: the ROI
    voxels the values are of; ``weights`` (None: MATLAB's n) gives the notches' effective n."""
    values = np.unique(xd)
    if values.size == 1:
        vein_value, tissue_value = 1.0, 0.0
    else:
        vein_value, tissue_value = float(values.max()), float(values.min())
    vein = xd == vein_value
    tissue = xd == tissue_value
    n_all = yd.size
    traces = []
    kept = np.flatnonzero(keep)
    if vein.any() and tissue.any():
        for pos, sel in ((1, vein), (2, tissue)):        # 'grouporder', {'Veins','Tissue'}
            n_eff = None
            if weights is not None:
                mask = np.zeros(keep.size, dtype=bool)
                mask[kept[sel]] = True
                n_eff = effective_n(weights, mask)
            traces += _box_traces(pos, box_stats(yd[sel], n_eff))
    n_vein, n_tissue = int(vein.sum()), int(tissue.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = n_vein / n_all * 100 if n_all else float("nan")
    title = "%s (%d voxels, %.2f %% veins)" % (rname, n_all if weights is not None else n_tissue,
                                               pct)
    mlr.disp(rname)
    s_vein, _ = mean_and_range(yd[vein])
    s_tissue, _ = mean_and_range(yd[tissue])
    mlr.disp(f"Veins: {n_vein}/{n_all} voxels\t{s_vein}")
    mlr.disp(f"Tissue: {n_tissue}/{n_all} voxels\t{s_tissue}")
    p = Panel(row, col, title=title, xlabel=f"Veins: {s_vein}\nTissue: {s_tissue}",
              traces=traces, xlim=(0.5, 2.5), xticks=[1, 2], tag="box")
    _tick_labels(p, ["Veins", "Tissue"])
    return p
