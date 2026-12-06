#!/usr/bin/env python3
"""The bias of a model not detrended like the data -- docs/differences.md "The model detrended
like the data" (2026-12-06): the numbers there are this tool's output.

concatTSeries removes each run's linear trend from the data before its high-pass filter ('Detrend
and highpass', 'Detrend only'), and projectOutMeanVector detrends what it projects; MATLAB's
makescm / makeglm rebuild the model with the filter and the projection only. On noise-free
concatenations -- so that only the model differs -- this compares the estimates of MATLAB's model
(``fix_detrend=False``) with the truth, which the port's model (the default) recovers to rounding
(checked on every design: the tool stops otherwise).

The concatenation: 4 runs x 160 frames, TR 1.5 s, cutoff 0.01 Hz (concatTSeries' defaults), each
run processed as concatTSeries processes it (analysis/signalproc.py: eventRelatedDetrend, the
run's hipass filter; projectOutMeanVector's detrend and unit vector -- a random walk detrended and
demeaned -- when a projection is simulated; the division by the run's mean), each run's baseline
set so that the percent-signal conversion divides every run by the same mean (B = 1000; the
port's estimates are then exactly 100/B times the truth). Three conditions with canonical
responses (gampdf(t,6,1) - gampdf(t,16,1)/6 at tr/2 + k tr, 17 frames = 25 s, peaks 1, 0.8 and 0.6
% of the baseline); an event every 8-16 frames (12-24 s), conditions drawn at random, in three
layouts: 'spread' to the run's end, 'tail' stopping 12 frames (18 s) before it, 'early' every 6-10
frames in the first two thirds of the run and none after. Models: eventRelated (makescm with
applyFiltering, getr2; responses of 17 frames) and eventRelatedGlm (makeglm with the canonical
hrfDiffGamma, the data made from its own unfiltered columns; betas).

Reported per model, filterType and layout: MATLAB's response peaks against the true ones (mean,
range, 5th-95th percentile, %), the tilt of the error (a line fitted over the response's frames:
its rise from the first frame to the last, % of the peak; eventRelated), the misfit (1 - r2 of
MATLAB's model on the noise-free data, %); with --projection also pRF's rule (the detrend before
the filter only: pRFFit.m:953-985 applyConcatFiltering) for 'Detrend and highpass' and 'None'.

usage:
    python tools/model_detrend_simulation.py [--designs 200] [--seed 1] [--projection]

tests/test_model_detrend.py runs ``simulate`` on a few designs. About 0.05 s per design and model.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_HERE, "..", "src", "mrpytools")):
    sys.path.insert(0, os.path.join(_HERE, "..", "src"))

TR, CUTOFF, N_RUNS, N, HDRLEN, B = 1.5, 0.01, 4, 160, 17, 1000.0
PEAKS = (1.0, 0.8, 0.6)
LAYOUTS = ("spread", "tail", "early")
FILTERS = ("Detrend and highpass", "Detrend only")


def true_responses():
    """The three conditions' responses (percent of the baseline), conditions x HDRLEN."""
    from mrpytools.analysis.glm import gampdf
    t = TR / 2 + TR * np.arange(HDRLEN)
    shape = gampdf(t, 6.0, 1.0) - gampdf(t, 16.0, 1.0) / 6.0
    return np.vstack([shape / shape.max() * p for p in PEAKS])


def design(rng, layout):
    """Each condition's events, 1-based frames of the concatenation."""
    events = [[] for _ in PEAKS]
    for r in range(N_RUNS):
        onsets = []
        if layout in ("spread", "tail"):
            x, last = int(rng.integers(1, 9)), N if layout == "spread" else N - 12
            while x <= last:
                onsets.append(x)
                x += int(rng.integers(8, 17))
        else:
            x = int(rng.integers(1, 5))
            while x <= int(N * 2 / 3):
                onsets.append(x)
                x += int(rng.integers(6, 11))
        for o, c in zip(onsets, rng.integers(0, len(PEAKS), len(onsets))):
            events[c].append(o + r * N)
    return [np.asarray(e, dtype=float) for e in events]


def concat_info(filter_type, projection_rng=None):
    from mrpytools.analysis.signalproc import event_related_detrend, hipass_filter
    from mrpytools.io.matfile import MatStruct
    from mrpytools.mlab import cell_row
    ends = N * np.arange(1, N_RUNS + 1)
    ci = MatStruct(runTransition=np.column_stack([ends - N + 1, ends]).astype(float),
                   filterType=filter_type)
    if filter_type == "Detrend and highpass":
        ci.hipassfilter = cell_row([hipass_filter(N, TR, CUTOFF).reshape(1, -1)] * N_RUNS)
    if projection_rng is not None:
        units = []
        for _ in range(N_RUNS):
            u = event_related_detrend(np.cumsum(projection_rng.standard_normal(N)), demean=True)
            units.append(MatStruct(sourceName="source",
                                   sourceMeanVector=(u / np.linalg.norm(u)).reshape(1, -1)))
        ci.projection = cell_row(units)
    return ci


def _cell(c, i):
    return None if c is None else np.ravel(c, order="F")[i]


def _process(run, ci, r, percent=True):
    """concatTSeries' processing of run r (frames x columns)."""
    from mrpytools.analysis.signalproc import event_related_detrend
    y = np.asarray(run, dtype=float)
    if str(ci.filterType).lower() in ("detrend and highpass", "detrend only"):
        y = event_related_detrend(y)
    if "hipassfilter" in ci:
        f = np.ravel(_cell(ci.hipassfilter, r))
        y = np.real(np.fft.ifft(np.fft.fft(y, axis=0) * f[:, None], axis=0))
    if "projection" in ci:
        u = np.ravel(_cell(ci.projection, r).sourceMeanVector)
        y = event_related_detrend(y)
        y = y - np.outer(u, u @ y)
    return y / y.mean(axis=0) if percent else y


def _data(signal, ci):
    """Noise-free data (1 x 1 x 1 x frames) whose runs the percent conversion divides by B."""
    runs = []
    for r in range(N_RUNS):
        s = signal[r * N:(r + 1) * N, None]
        base = B - _process(s, ci, r, percent=False).mean()
        runs.append(_process(base + s, ci, r))
    return np.vstack(runs).reshape(1, 1, 1, -1)


def _prf_rule_design(stimvol, ci):
    """pRFFit's applyConcatFiltering on makescm's unfiltered columns: the detrend (filterType
    with 'detrend' in it), the filter, the projection, the mean removed -- no projection detrend."""
    from mrpytools.analysis.eventrelated import make_scm
    from mrpytools.analysis.signalproc import event_related_detrend
    from mrpytools.io.matfile import MatStruct
    d = MatStruct(stimvol=stimvol, concatInfo=ci, dim=np.array([[1.0, 1, 1, N * N_RUNS]]))
    raw = make_scm(d, HDRLEN, False).scm
    out = []
    for r in range(N_RUNS):
        m = raw[r * N:(r + 1) * N]
        if "detrend" in str(ci.filterType).lower():
            m = event_related_detrend(m)
        if "hipassfilter" in ci:
            f = np.ravel(_cell(ci.hipassfilter, r))
            m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
        if "projection" in ci:
            u = np.ravel(_cell(ci.projection, r).sourceMeanVector)
            m = m - np.outer(u, u @ m)
        out.append(m - m.mean(axis=0))
    return np.vstack(out)


def simulate(n_designs=200, seed=1, *, models=("eventRelated", "eventRelatedGlm"),
             filters=FILTERS, layouts=LAYOUTS, projection=False):
    """Returns {(model, filterType, layout): {'matlab': peaks' relative errors (array), 'tilt',
    'misfit', 'port' (the port's largest error, relative), and with ``projection`` 'prf'}}."""
    from mrpytools.analysis.eventrelated import get_r2, make_scm, stimconv
    from mrpytools.analysis.glm import hrf_diff_gamma, make_glm
    from mrpytools.io.matfile import MatStruct
    truth_h = true_responses()
    hrf = hrf_diff_gamma(TR, MatStruct(x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0.0))
    betas = np.asarray(PEAKS)
    out = {}
    for model in models:
        for filter_type in filters:
            for layout in layouts:
                rng = np.random.default_rng([seed, LAYOUTS.index(layout)])
                res = {"matlab": [], "tilt": [], "misfit": [], "port": 0.0, "prf": []}
                for k in range(n_designs):
                    sv = design(rng, layout)
                    if any(e.size == 0 for e in sv):
                        continue
                    ci = concat_info(filter_type,
                                     np.random.default_rng([seed, 99, k]) if projection else None)
                    if model == "eventRelated":
                        signal = np.zeros(N * N_RUNS)
                        for r in range(N_RUNS):
                            for c, v in enumerate(sv):
                                arr = np.zeros(N)
                                w = v[(v > r * N) & (v <= (r + 1) * N)] - r * N
                                arr[(w - 1).astype(int)] = 1
                                signal[r * N:(r + 1) * N] += stimconv(arr, HDRLEN) @ \
                                    (truth_h[c] * B / 100)
                        truth = truth_h
                    else:
                        cols = []
                        for r in range(N_RUNS):
                            dr = MatStruct(stimvol=[v[(v > r * N) & (v <= (r + 1) * N)] - r * N
                                                    for v in sv],
                                           dim=np.array([[1.0, 1, 1, N]]), supersampling=1.0)
                            cols.append(make_glm(dr, hrf, fix_detrend=False).scm)
                        signal = np.vstack(cols) @ (betas * B / 100)
                        truth = betas[:, None]
                    d = MatStruct(stimvol=sv, concatInfo=ci, data=_data(signal, ci),
                                  dim=np.array([[1.0, 1, 1, N * N_RUNS]]), supersampling=1.0,
                                  volumes=np.arange(1, N * N_RUNS + 1, dtype=float))
                    est = {}
                    for fix in (True, False):
                        dd = d.copy(deep=False)
                        dd = make_scm(dd, HDRLEN, True, fix_detrend=fix) \
                            if model == "eventRelated" else make_glm(dd, hrf, fix_detrend=fix)
                        g = get_r2(dd, verbose=False)
                        est[fix] = np.asarray(g.ehdr)[0, 0, 0]
                        if not fix:
                            res["misfit"].append(1 - float(np.asarray(g.r2)[0, 0, 0]))
                    port = np.abs(est[True] - truth).max() / np.abs(truth).max()
                    if port > 1e-8:
                        raise AssertionError(f"the port's estimates miss the truth by {port:.2e}")
                    res["port"] = max(res["port"], port)
                    res["matlab"] += list(est[False].max(axis=1) / truth.max(axis=1) - 1)
                    if model == "eventRelated":
                        err = (est[False] - truth) / truth.max(axis=1, keepdims=True)
                        res["tilt"] += [np.polyfit(np.arange(HDRLEN), e, 1)[0] * (HDRLEN - 1)
                                        for e in err]
                        if projection:
                            x = d.data.ravel()
                            x = 100 * (x - x.mean()) / x.mean()
                            b = np.linalg.lstsq(_prf_rule_design(sv, ci), x, rcond=None)[0]
                            res["prf"] += list(b.reshape(len(PEAKS), HDRLEN).max(axis=1)
                                               / truth.max(axis=1) - 1)
                out[(model, filter_type, layout)] = {k: (np.asarray(v) if isinstance(v, list)
                                                         else v) for k, v in res.items()}
    return out


def _stats(x):
    x = 100 * np.asarray(x, dtype=float)
    return (f"{x.mean():+.2f} % ({x.min():+.1f} to {x.max():+.1f}; 5-95 % "
            f"{np.percentile(x, 5):+.1f} to {np.percentile(x, 95):+.1f})")


def report(results) -> str:
    lines = []
    for (model, filter_type, layout), r in results.items():
        line = (f"{model:15s} {filter_type:20s} {layout:6s} MATLAB {_stats(r['matlab'])}"
                f"; misfit {100 * r['misfit'].mean():.2f} % (max {100 * r['misfit'].max():.2f} %)")
        if r["tilt"].size:
            line += f"; tilt {100 * r['tilt'].mean():+.1f} %"
        if r["prf"].size:
            line += f"; pRF's rule {_stats(r['prf'])}"
        line += f"; the port's largest error {r['port']:.1e} (n = {r['matlab'].size})"
        lines.append(line)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--designs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--projection", action="store_true",
                    help="with a projected mean vector: 'Detrend and highpass' and 'None', "
                         "eventRelated, pRF's rule as well")
    args = ap.parse_args(argv)
    if args.projection:
        res = simulate(args.designs, args.seed, models=("eventRelated",),
                       filters=("Detrend and highpass", "None"), layouts=("spread", "tail"),
                       projection=True)
    else:
        res = simulate(args.designs, args.seed)
    print(report(res))


if __name__ == "__main__":
    main()
