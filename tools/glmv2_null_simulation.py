#!/usr/bin/env python3
"""Null simulation of GLM_v2's T- and F-tests on a concatenation: the false-positive rates of
analysis/glmv2's getGlmStatistics with MATLAB's degrees of freedom (``rdf_mode='matlab'``:
n - p - 1, s2 = RSS/(n - p - 1), the covariance s2 (X'X)^-1) and with the effective ones (the
port's default: the noise white before the runs' preprocessing, s2 = RSS/trace(RV), the OLS
sandwich covariance, Satterthwaite's rdf), on the 7T session's own design and preprocessing.

The design: the session's Concatenation scan 1 (10 runs of 168 frames, TR 1.5 s), its stimulus
volumes (location_x_orientation, 4 conditions) and its concatInfo (runTransition, each run's
high-pass filter); two models -- the canonical HRF (hrfDoubleGamma's defaults, 4 EVs) and a
deconvolution (hrfDeconvolution, 25 s: 17 lags per EV, 68 columns) -- with highpassDesign, as
MATLAB's glmAnalysis builds them (make_design_matrix with ``fix_detrend=False``: the designs the
documented rates were made with, before the port's design was detrended like the data,
2026-12-06; the effective degrees of freedom model the noise for any design). The data: for
every voxel and run, white noise
around a baseline of 1000 (sd 1), put through what concatTSeries did to each run -- the
filterType of concatInfo with the port's validated code (analysis/signalproc.py: the slope
removed and the run's filter applied, eventRelatedHighpass) -- then divided by the run's mean
(percentSignal) and concatenated; no signal. The tests (two-sided T, F):

* canonical: T for the contrasts eye(4), [1 -1 0 0], [1 1 -1 -1]; F for eye(4) and
  [1 -1 0 0; 0 0 1 -1];
* deconvolution, 'Add' on lag 5 (componentsToTest e5: the response 6 s after the onset): T for
  [1 0 0 0] and [1 -1 0 0];
* deconvolution, 'Or' on all 17 lags (MATLAB's default for a deconvolution): the contrasts
  [1 0 0 0] and [1 -1 0 0] become 17-row F-tests; F for eye(4) (68 rows) and
  [1 -1 0 0; 0 0 1 -1] (34 rows).

Reported per test and mode: the fraction of voxels with p < .05, .01, .001 (binomial standard
errors sqrt(a(1-a)/N) in the header), and mean(s2)/sigma^2 (sigma^2 = 0.01: the noise in
percent of the baseline) -- MATLAB's s2 is biased low by trace(RV)/(n - p - 1).

Reproducible: numpy's default_rng seeded with [seed, model, chunk] (the same noise for both
modes; chunks of 5000 voxels, so N is rounded up to a multiple of 5000). Read-only for the
session (loadScan / getStimvol read it; nothing is written). About 1.5 s per 5000 voxels for
the three models and both modes; ~250 MB of memory.

usage:
    python tools/glmv2_null_simulation.py [--session <7T event-related session>] [--voxels N]
           [--seed S] [--models canonical,deconvolution]

Defaults: --voxels 200000 --seed 20261128, --session the folder the environment variable
MRPY_TEST_ER_SESSION names, else tests/local_data_paths.json's entry of that name (where the tests
find the 7T event-related session: tests/_example_data.py; without either --session must be
given).
tests/test_glmv2_statistics.py runs ``simulate`` with 20000 voxels (needs the session).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_HERE, "..", "src", "mrpytools")):
    sys.path.insert(0, os.path.join(_HERE, "..", "src"))

#: --session's default: where the tests find the 7T event-related session (local_data_path);
#: without it --session must be given
SESSION_ENV = "MRPY_TEST_ER_SESSION"


def local_data_path(name):
    """The folder the environment variable ``name`` names, else the entry ``name`` of
    tests/local_data_paths.json (not in git: this computer's list of where the data sets are,
    tests/_example_data.py) -- ``~`` expanded; None when neither gives one."""
    p = os.environ.get(name)
    if not p:
        try:
            with open(os.path.join(_HERE, "..", "tests", "local_data_paths.json"),
                      encoding="utf-8") as f:
                p = json.load(f).get(name)
        except (OSError, ValueError, AttributeError):
            p = None
    return os.path.expanduser(str(p)) if p else None

VARNAME = "location_x_orientation"
ALPHAS = (0.05, 0.01, 0.001)
CHUNK = 5000
BASELINE = 1000.0
SIGMA2_PERCENT = (100.0 / BASELINE) ** 2       # the noise variance in percent signal change
MODES = ("matlab", "effective")


def load_concatenation(session_dir):
    """loadScan(view, 1, 'Concatenation', 0) and getStimvol for the session's variable: the d
    the designs are built from (read-only)."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.analysis.stimvol import get_stimvol
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.io.matfile import MatStruct
    open_session(session_dir)
    try:
        disp, warn = mlr.disp, mlr.warn
        mlr.disp = lambda m: None
        mlr.warn = lambda m: None
        try:
            v = new_view()
            g = view_get(v, "groupNum", "Concatenation")
            d = load_scan(v, 1, g, 0)
            d = get_stimvol(d, MatStruct(varname=VARNAME, taskNum=1.0, segmentNum=1.0,
                                         stimDuration=float(np.ravel(d.tr)[0])))
        finally:
            mlr.disp, mlr.warn = disp, warn
    finally:
        close_session()
    return d


def _cells(c):
    if c is None:
        return []
    if isinstance(c, np.ndarray) and c.dtype == object:
        return list(c.ravel(order="F"))
    if isinstance(c, (list, tuple)):
        return list(c)
    return [c]


def models(d):
    """The three (name, design d, [(params, test names)]) configurations."""
    from mrpytools.analysis.glmv2 import hrf_deconvolution, hrf_double_gamma, make_design_matrix
    from mrpytools.io.matfile import MatStruct
    tr = float(np.ravel(d.tr)[0])
    sp = MatStruct(acquisitionDelay=tr / 2, highpassDesign=1.0, estimationSupersampling=1.0)
    out = {}
    _, hrf = hrf_double_gamma(None, tr, tr / 2, True)
    dc = d.copy(deep=False)
    dc.hrf = hrf
    dc = make_design_matrix(dc, MatStruct(scanParams=[sp]), 0, 1, warn=lambda m: None,
                            fix_detrend=False)
    contrasts = np.vstack([np.eye(4), [[1.0, -1, 0, 0], [1, 1, -1, -1]]])
    restrictions = [np.eye(4), np.array([[1.0, -1, 0, 0], [0, 0, 1, -1]])]
    out["canonical"] = (dc, [(MatStruct(contrasts=contrasts, computeTtests=1.0,
                                        numberContrasts=6.0, restrictions=restrictions),
                              ["T EV1", "T EV2", "T EV3", "T EV4", "T EV1-EV2",
                               "T EV1+EV2-EV3-EV4", "F eye(4)", "F 2 rows"])])
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=25.0), tr, None, True)
    dd = d.copy(deep=False)
    dd.hrf = hrf
    dd = make_design_matrix(dd, MatStruct(scanParams=[sp]), 0, 1, warn=lambda m: None,
                            fix_detrend=False)
    n_lags = hrf.shape[1]
    lag5 = np.zeros((1, n_lags))
    lag5[0, 4] = 1.0
    c2 = np.array([[1.0, 0, 0, 0], [1, -1, 0, 0]])
    out["deconvolution"] = (dd, [
        (MatStruct(contrasts=c2, computeTtests=1.0, numberContrasts=2.0,
                   componentsCombination="Add", componentsToTest=lag5),
         ["T lag5 EV1", "T lag5 EV1-EV2"]),
        (MatStruct(contrasts=c2, computeTtests=1.0, numberContrasts=2.0,
                   componentsCombination="Or", componentsToTest=np.ones((1, n_lags)),
                   restrictions=restrictions),
         [f"F {n_lags} lags EV1", f"F {n_lags} lags EV1-EV2", f"F {4 * n_lags} rows eye(4)",
          f"F {2 * n_lags} rows 2x2"])])
    return out


def null_data(d, n_voxels, rng):
    """n_voxels null time series as concatTSeries made them (voxels x 1 x 1 x frames)."""
    from mrpytools.analysis.signalproc import apply_hipass, event_related_detrend
    ci = d.concatInfo
    runs = np.atleast_2d(np.asarray(ci.runTransition, dtype=float)).astype(int)
    filters = [np.asarray(f, dtype=float).ravel(order="F") for f in _cells(ci.get("hipassfilter"))]
    kind = str(ci.get("filterType") or ("Detrend and highpass" if filters else "None")).lower()
    data = np.empty((n_voxels, 1, 1, int(runs[-1, 1])))
    for r in range(runs.shape[0]):
        a, b = runs[r, 0] - 1, runs[r, 1]
        raw = BASELINE + rng.standard_normal((n_voxels, b - a))
        if kind == "detrend and highpass":
            raw = apply_hipass(raw, filters[r])
        elif kind == "detrend only":
            raw = event_related_detrend(raw.T).T
        data[:, 0, 0, a:b] = raw / raw.mean(axis=1, keepdims=True)
    return data


def simulate(d, n_voxels=200000, seed=20261128, which=("canonical", "deconvolution"),
             progress=None):
    """The rejection counts: {model: {'tests': [names], 'n': N, mode: {'reject': array (tests x
    alphas) of fractions, 's2': mean(s2)/sigma^2, 'rdf': d.rdf, 'traceRV': ...}}}."""
    from mrpytools.analysis.glmv2 import get_glm_statistics
    configs = models(d)
    n_chunks = int(math.ceil(n_voxels / CHUNK))
    results = {}
    for m_index, name in enumerate(("canonical", "deconvolution")):
        if name not in which:
            continue
        dm, sets = configs[name]
        names = [t for _, ts in sets for t in ts]
        acc = {mode: dict(count=np.zeros((len(names), len(ALPHAS))), s2=0.0) for mode in MODES}
        info = {}
        for chunk in range(n_chunks):
            rng = np.random.default_rng([seed, m_index, chunk])
            data = null_data(d, CHUNK, rng)
            dd = dm.copy(deep=False)
            dd.data = data
            dd.volumes = np.arange(1, data.shape[3] + 1, dtype=float).reshape(1, -1)
            dd.emptyEVcomponents = None
            for mode in MODES:
                col = 0
                for k, (params, tests) in enumerate(sets):
                    o, out = get_glm_statistics(dd, params, 0, "double", 1, warn=lambda m: None,
                                                rdf_mode=mode)
                    p = np.asarray(out.parametricP, dtype=float).reshape(CHUNK, -1)
                    for j in range(p.shape[1]):
                        acc[mode]["count"][col + j] += [np.sum(p[:, j] < a) for a in ALPHAS]
                    col += p.shape[1]
                    if k == 0:
                        acc[mode]["s2"] += float(np.mean(o.s2))
                        nm = o.get("noiseModel") if "noiseModel" in o else None
                        info[mode] = dict(rdf=float(o.rdf), p=int(dd.scm.shape[1]),
                                          traceRV=float(nm.traceRV) if nm is not None else None)
            del data, dd
            if progress is not None:
                progress(name, chunk + 1, n_chunks)
        n = n_chunks * CHUNK
        results[name] = dict(tests=names, n=n)
        for mode in MODES:
            results[name][mode] = dict(reject=acc[mode]["count"] / n,
                                       s2=acc[mode]["s2"] / n_chunks / SIGMA2_PERCENT,
                                       **info[mode])
    return results


def report(results, seconds=None) -> str:
    lines = []
    for name, r in results.items():
        n = r["n"]
        se = ", ".join(f"{a:g}: {math.sqrt(a * (1 - a) / n):.5f}" for a in ALPHAS)
        lines.append(f"{name}: {n} null voxels (binomial s.e. {se})")
        for mode in MODES:
            m = r[mode]
            extra = f", trace(RV) {m['traceRV']:.1f}" if m.get("traceRV") is not None else ""
            lines.append(f"  {mode:9s}: rdf {m['rdf']:.1f} (n - p - 1 = "
                         f"{1680 - m['p'] - 1}){extra}, mean(s2)/sigma^2 {m['s2']:.4f}")
        lines.append(f"  {'test':24s} " + " ".join(f"{'matlab ' + format(a, 'g'):>13s}"
                                                    for a in ALPHAS)
                     + " " + " ".join(f"{'effective ' + format(a, 'g'):>15s}" for a in ALPHAS))
        for k, t in enumerate(r["tests"]):
            lines.append(f"  {t:24s} " + " ".join(f"{r['matlab']['reject'][k, j]:13.5f}"
                                                  for j in range(len(ALPHAS)))
                         + " " + " ".join(f"{r['effective']['reject'][k, j]:15.5f}"
                                          for j in range(len(ALPHAS))))
    if seconds is not None:
        lines.append(f"({seconds:.0f} s)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", default=local_data_path(SESSION_ENV),
                    help="the 7T event-related session's folder (read only; default: the folder "
                         "the environment variable %s or tests/local_data_paths.json names, else "
                         "required)" % SESSION_ENV)
    ap.add_argument("--voxels", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--models", default="canonical,deconvolution")
    args = ap.parse_args(argv)
    if not args.session:
        ap.error("--session: the session folder (or set %s, or give it in "
                 "tests/local_data_paths.json)" % SESSION_ENV)
    t0 = time.time()
    d = load_concatenation(os.path.expanduser(args.session))
    res = simulate(d, args.voxels, args.seed, tuple(args.models.split(",")),
                   progress=lambda name, k, n: print(f"  {name}: chunk {k}/{n}",
                                                     file=sys.stderr) if k % 10 == 0 else None)
    print(report(res, time.time() - t0))


if __name__ == "__main__":
    main()
