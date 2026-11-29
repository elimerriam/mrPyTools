#!/usr/bin/env python3
"""Null simulations of roiBaseOverlayPlot's statistics (plot/roibaseoverlay.py): the false-positive
rates of the scatter panels' correlation p-values -- MATLAB's (corrcoef: n = the base voxels),
the trace formula of the first port (n_eff = trace(C)^2/trace(C^2), C = W W': white noise at scan
resolution, overlays only) and the modified t-test (the port's default: Var(r) from both images'
spatial autocorrelation, Clifford, Richardson & Hemon 1989; Dutilleul 1993) -- and the coverage of
the box plot's notches (median +- 1.57 IQR/sqrt(n)).

The geometry: a scan of M^3 voxels, base voxels 1/ratio of a scan voxel apart (3 mm on 1 mm with
the default ratio 3) placed as an oblique-free resampling places them (offsets 1/(2 ratio),
3/(2 ratio), ...), the ROI the whole cube of base voxels inside the scan ('cube'), a ball of a
third of its width ('sphere') or four base slices ('slab'); the samples made from the scan with
the port's own stencil (stencil_from_points: interp3's weights, 'linear' or 'nearest'). The
images: overlays at scan resolution, white noise smoothed by a Gaussian of FWHM ``fwhm`` scan
voxels (the kernel's FWHM, normalised to unit variance; smoothed on a padded grid, so stationary),
interpolated to the samples; an anatomy at base resolution, white noise smoothed by a Gaussian of
FWHM ``anat_fwhm`` base voxels. Independent images (no correlation) unless ``effect``: then a
correlation of about ``effect`` (overlays: Y = a X + sqrt(1-a^2) Y' at scan resolution; the
anatomy: a times the standardised interpolated overlay plus sqrt(1-a^2) times the standardised
anatomy) for the power.

Cases:
* 'overlays': two overlays (FWHM ``fwhm`` and ``fwhm2``) against each other;
* 'anatomy': an overlay against the anatomy;
* 'notch': the coverage of the population median (0) by the notch of all the ROI's samples of
  one overlay -- MATLAB's n, the trace formula, the location-type n of white scan noise
  (n sum||w_i||^2 / ||W'1||^2) and the port's location_neff with the estimated autocorrelation.

Each method also with the true autocorrelation ('oracle': what estimating it costs). Reproducible:
numpy's default_rng(seed). ~10-30 s per 1000 runs of a condition.

usage:
    python tools/roibaseoverlay_null_simulation.py [--runs N] [--seed S] [--only i,j,...]

prints one block per condition (the list CONDITIONS; --only picks some by number, so that each
call stays short). tests/test_glmv2_interrogators.py runs ``simulate`` with fewer runs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_HERE, "..", "src", "mrpytools")):
    sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from mrpytools.plot import roibaseoverlay as RB          # noqa: E402
from mrpytools.specfun import t_upper_tail               # noqa: E402

#: (case, interp, fwhm, fwhm2, anat_fwhm, roi, M) of the full run (docs/differences.md)
CONDITIONS = [
    ("overlays", "linear", 0.0, None, 0.0, "cube", 6),
    ("overlays", "linear", 1.0, None, 0.0, "cube", 6),
    ("overlays", "linear", 1.5, None, 0.0, "cube", 6),
    ("overlays", "linear", 2.0, None, 0.0, "cube", 6),
    ("overlays", "nearest", 0.0, None, 0.0, "cube", 6),
    ("overlays", "nearest", 1.5, None, 0.0, "cube", 6),
    ("overlays", "linear", 1.0, None, 0.0, "sphere", 8),
    ("overlays", "linear", 2.0, None, 0.0, "sphere", 8),
    ("overlays", "linear", 1.5, 0.0, 0.0, "slab", 8),
    ("anatomy", "linear", 1.5, None, 0.0, "cube", 6),
    ("anatomy", "linear", 1.5, None, 2.0, "cube", 6),
    ("anatomy", "linear", 1.5, None, 4.0, "cube", 6),
    ("anatomy", "linear", 1.5, None, 8.0, "cube", 6),
    ("anatomy", "linear", 1.0, None, 2.0, "cube", 6),
    ("anatomy", "linear", 2.0, None, 4.0, "sphere", 8),
    ("anatomy", "nearest", 1.0, None, 2.0, "cube", 6),
    ("notch", "linear", 0.0, None, 0.0, "cube", 6),
    ("notch", "linear", 1.0, None, 0.0, "cube", 6),
    ("notch", "linear", 1.5, None, 0.0, "cube", 6),
    ("notch", "linear", 2.0, None, 0.0, "cube", 6),
    ("notch", "nearest", 0.0, None, 0.0, "cube", 6),
    ("notch", "linear", 1.5, None, 0.0, "sphere", 8),
]


def gaussian_kernel(fwhm):
    """A Gaussian of FWHM ``fwhm`` (voxels) normalised to a sum of squares of 1 (white noise
    smoothed by it keeps unit variance); [1] for 0."""
    if fwhm <= 0:
        return np.array([1.0])
    s = fwhm / (2 * np.sqrt(2 * np.log(2)))
    r = int(np.ceil(4 * s))
    u = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (u / s) ** 2)
    return k / np.sqrt(np.sum(k * k))


def smooth_fields(shape, fwhm, count, rng):
    """``count`` independent fields of ``shape``: white noise smoothed separably by
    gaussian_kernel(fwhm), computed on a padded grid (no edge effect). shape + (count,)."""
    k = gaussian_kernel(fwhm)
    r = (len(k) - 1) // 2
    f = rng.standard_normal(tuple(s + 2 * r for s in shape) + (count,))
    for ax in range(3):
        n = f.shape[ax] - 2 * r
        out = 0
        for j, kj in enumerate(k):
            sl = [slice(None)] * f.ndim
            sl[ax] = slice(j, j + n)
            out = out + kj * f[tuple(sl)]
        f = out
    return f


def true_correlation(fwhm, lags):
    """The exact autocorrelation of smooth_fields' fields at integer lags (a Correlation)."""
    k = gaussian_kernel(fwhm)
    full = np.correlate(k, k, mode="full")
    r = (len(full) - 1) // 2
    t = [np.array([full[r + d] if abs(d) <= r else 0.0 for d in range(-lag, lag + 1)])
         for lag in lags]
    return RB.Correlation(t[0][:, None, None] * t[1][None, :, None] * t[2][None, None, :],
                          tuple(lags))


def geometry(M=6, ratio=3, roi="cube", interp="linear"):
    """The samples: (stencil, base subscripts 3 x n (0-based, on the NB^3 base grid), NB)."""
    nb = (M - 1) * ratio
    q1 = 1 + 1 / (2 * ratio) + np.arange(nb) / ratio
    sub = np.stack(np.meshgrid(*[np.arange(nb)] * 3, indexing="ij"), 0).reshape(3, -1)
    if roi == "sphere":
        keep = np.sum((sub - (nb - 1) / 2) ** 2, axis=0) <= (nb / 3) ** 2
    elif roi == "slab":
        keep = (sub[2] >= nb // 2 - 2) & (sub[2] <= nb // 2 + 1)
    else:
        keep = np.ones(sub.shape[1], dtype=bool)
    sub = sub[:, keep]
    st = RB.stencil_from_points(q1[sub], (M, M, M), interp)
    return st, sub, nb


def _interpolate(st, fields):
    """The samples of scan-sized fields (M x M x M x count) through the stencil: n x count."""
    dims = st.dims
    flat = fields.reshape(-1, fields.shape[-1], order="F")
    off = st.offsets()
    out = 0
    for s in range(off.shape[0]):
        c = st.corner + off[s]
        lin = c[:, 0] + dims[0] * (c[:, 1] + dims[1] * c[:, 2])
        out = out + st.w[:, s:s + 1] * flat[lin]
    return out


def _pvalue(r, n_eff):
    n_eff = np.asarray(n_eff, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt((n_eff - 2) / (1 - r * r))
        p = 2 * np.asarray(t_upper_tail(np.abs(t), n_eff - 2), dtype=float)
    return np.where(n_eff > 2, p, np.nan)


def trace_neff(st):
    """The first port's n_eff, trace(C)^2/trace(C^2) with C = W W' (= ||W'W||_F)."""
    off = st.offsets()
    n = st.n
    m = int(np.prod(st.dims))
    dims = st.dims
    lin = np.stack([(st.corner + off[s])[:, 0] + dims[0] * ((st.corner + off[s])[:, 1]
                    + dims[1] * (st.corner + off[s])[:, 2]) for s in range(off.shape[0])], 1)
    W = np.zeros((n, m))
    np.add.at(W, (np.repeat(np.arange(n), off.shape[0]), lin.ravel()), st.w.ravel())
    G = W.T @ W
    return float(np.trace(G) ** 2 / np.sum(G * G))


def simulate(case="overlays", interp="linear", fwhm=1.5, fwhm2=None, anat_fwhm=0.0, roi="cube",
             M=6, ratio=3, runs=1000, seed=0, effect=0.0, oracle=True):
    """One condition: a dict with ``n`` (samples), ``m`` (scan voxels), ``rates`` {method: (rate
    of p < .05, rate of p < .01)} or, for 'notch', ``coverage`` {method: rate}, and the median
    n_eff of the modified test ('new') and of the oracle."""
    st, sub, nb = geometry(M, ratio, roi, interp)
    box = RB.SampleBox(st)
    n, m = st.n, int(box.used.sum())
    vs = (1.0, 1.0, 1.0)
    f1 = float(fwhm)
    f2 = f1 if fwhm2 is None else float(fwhm2)
    lags = tuple(min(RB.MAX_LAG, s - 1) for s in box.shape)
    true1, true2 = true_correlation(f1, lags), true_correlation(f2, lags)
    q1, q2 = RB.sample_variances(st, true1), RB.sample_variances(st, true2)
    rng = np.random.default_rng(seed)
    chunk = 100
    out = {"n": n, "m": m, "case": case}
    rs, ne_new, ne_or = [], [], []
    cover = {k: [] for k in ("matlab", "trace", "white", "new", "oracle")}
    ne_trace = trace_neff(st)
    white = RB.Correlation(np.ones((1, 1, 1)), (0, 0, 0))
    q_white = RB.sample_variances(st, white)
    lin_base = sub[0] + nb * (sub[1] + nb * sub[2])
    for c in range(-(-runs // chunk)):
        count = min(chunk, runs - c * chunk)
        X = smooth_fields((M, M, M), f1, count, rng)
        x = _interpolate(st, X)
        if case == "overlays":
            Y = smooth_fields((M, M, M), f2, count, rng)
            if effect:
                Y = effect * X + np.sqrt(1 - effect ** 2) * Y
            y = _interpolate(st, Y)
        elif case == "anatomy":
            y = smooth_fields((nb, nb, nb), anat_fwhm, count, rng).reshape(-1, count,
                                                                         order="F")[lin_base]
            if effect:
                xs = (x - x.mean(0)) / x.std(0)
                y = effect * xs + np.sqrt(1 - effect ** 2) * (y - y.mean(0)) / y.std(0)
        for j in range(count):
            xj = x[:, j]
            if case == "notch":
                med = np.median(xj)
                q25, q75 = np.percentile(xj, [25, 75])
                corr = RB.scan_correlation(X[..., j], box, vs)
                sel = np.ones(n, dtype=bool)
                for name, ne in (("matlab", n), ("trace", ne_trace),
                                 ("white", RB.location_neff(box, white, sel, q_white)),
                                 ("new", RB.location_neff(box, corr, sel)),
                                 ("oracle", RB.location_neff(box, true1, sel, q1))):
                    cover[name].append(abs(med) <= 1.57 * (q75 - q25) / np.sqrt(ne))
                continue
            yj = y[:, j]
            xc, yc = xj - xj.mean(), yj - yj.mean()
            rs.append(float(xc @ yc / np.sqrt((xc @ xc) * (yc @ yc))))
            cx = RB.scan_correlation(X[..., j], box, vs)
            if case == "overlays":
                cy = RB.scan_correlation(Y[..., j], box, vs)
                ne_new.append(RB.modified_n(box, yj, xj, cy, cx))
                if oracle:
                    v1 = RB.conditional_variance(box, true1, yj, q1)
                    v2 = RB.conditional_variance(box, true2, xj, q2)
                    ne_or.append(1 + 2 / (v1 + v2))
            else:
                ne_new.append(RB.modified_n(box, yj, xj, None, cx))
                if oracle:
                    ne_or.append(1 + 1 / RB.conditional_variance(box, true1, yj, q1))
    if case == "notch":
        out["coverage"] = {k: float(np.mean(v)) for k, v in cover.items()}
        return out
    r = np.array(rs)
    methods = [("matlab", np.full(r.size, float(n))), ("new", np.array(ne_new))]
    if case == "overlays":
        methods.insert(1, ("trace", np.full(r.size, ne_trace)))
    if oracle:
        methods.append(("oracle", np.array(ne_or)))
    out["rates"] = {}
    for name, ne in methods:
        p = _pvalue(r, ne)
        out["rates"][name] = (float(np.nanmean(p < .05)), float(np.nanmean(p < .01)))
    out["median_neff"] = {"new": float(np.median(ne_new))}
    if oracle:
        out["median_neff"]["oracle"] = float(np.median(ne_or))
    out["var_r_neff"] = float(1 + 1 / np.var(r))
    return out


def _describe(cond):
    case, interp, f1, f2, fa, roi, M = cond
    what = {"overlays": f"two overlays, FWHM {f1:g}" + ("" if f2 is None else f" and {f2:g}"),
            "anatomy": f"overlay FWHM {f1:g} vs anatomy FWHM {fa:g}",
            "notch": f"notch, overlay FWHM {f1:g}"}[case]
    return f"{what}; {interp}, {roi} (M={M})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--only", default="")
    ap.add_argument("--effect", type=float, default=0.0)
    a = ap.parse_args(argv)
    picks = [int(s) for s in a.only.split(",") if s.strip()] or range(len(CONDITIONS))
    for i in picks:
        cond = CONDITIONS[i]
        case, interp, f1, f2, fa, roi, M = cond
        t0 = time.time()
        res = simulate(case, interp, f1, f2, fa, roi, M, runs=a.runs, seed=a.seed + i,
                       effect=a.effect)
        print(f"[{i}] {_describe(cond)}: n={res['n']} samples, m={res['m']} scan voxels"
              + (f", effect {a.effect:g}" if a.effect else ""))
        if case == "notch":
            print("     coverage: " + ", ".join(f"{k} {v:.3f}"
                                                 for k, v in res["coverage"].items()))
        else:
            print("     P(p<.05), P(p<.01): " + "; ".join(
                f"{k} {v[0]:.3f} {v[1]:.3f}" for k, v in res["rates"].items()))
            print("     median n_eff: " + ", ".join(f"{k} {v:.1f}"
                                                    for k, v in res["median_neff"].items())
                  + f"; 1 + 1/var(r) {res['var_r_neff']:.1f}")
        print(f"     ({time.time() - t0:.0f} s, {a.runs} runs)")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
