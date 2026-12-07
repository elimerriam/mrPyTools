"""Tests for analysis/glmv2/analysis.py -- GLM_v2's glmAnalysis as prepare / compute / install,
its registration (Analysis > GLM analysis (v2)) and GLM_v2's View/Modify Params & Recompute -- on
synthetic sessions in tmp (tests/_session_factory.py): two scans of 4 x 5 x 3 voxels and 60
frames (after a junk frame) with stimvol stimfiles, the responses to two conditions in two voxels,
and their concatenation (concatTSeries: detrended, high-pass filtered, percent signal).

* Known answers: the installed estimates, r2, s2, contrasts, T, F and p are the least-squares
  answers computed here independently (lstsq on the percent-signal series, Student's t and F
  tails), in the box, NaN outside; the overlays' names, colormaps, ranges, clips and alpha
  overlays as glmAnalysis.m builds them; d's fields.
* The analysis volumes: a subset box, loaded and visible ROIs (several batches of loads) give the
  whole-volume values on their voxels.
* The stages: a single call, the stages run separately (compute in a thread with mlr and the view
  swapped out) and run_stages install the same analysis bit for bit; Cancel after the first
  block leaves view and session unchanged; refused options are refused before anything is read.
* The statistics switch (``matlab``) -- to the dialogs and every switch of the core, both ways --,
  its record (kept by Recompute) and the record's version (Recompute's warning for a 'corrected'
  without one, Merge's for analyses computed another way), the percentSignal warning, merging
  with a saved analysis (and
  the refusal to merge into a file another function made: eventRelatedGlm's recomputed),
  Recompute (also of an erAnal, which becomes a GLM_v2 analysis as in MATLAB with GLM_v2), the
  crash fixes (statistic ranges pooled over boxes that differ, all-NaN estimates) and the menu
  entries.
Nothing here touches the example data (the 7T session is in test_glmv2_analysis_reference.py).
"""

import contextlib
import copy
import importlib.util
import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import specfun
from mrpytools.analysis import eventrelated as ER
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.glmv2 import analysis as GA
from mrpytools.analysis.glmv2 import rois as GR
from mrpytools.analysis.glmv2.adjust import transform_statistic
from mrpytools.analysis.glmv2.dialogs import glm_analysis_gui
from mrpytools.core import prefs
from mrpytools.core.jobs import Cancelled, never_cancelled
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.validate import isroi
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile
from mrpytools.io import tseries as TSIO
from mrpytools.io.matfile import MatStruct, as_list
from mrpytools.mlab import cell_row, hot, jet
from mrpytools.plugins import registry as R

DIMS = (4, 5, 3)
NF, JUNK, TR = 60, 1, 1.5
ONSETS_A = np.array([3.0, 13.0, 23.0, 33.0, 43.0])
ONSETS_B = np.array([8.0, 18.0, 28.0, 38.0, 48.0])
VOX_A, VOX_B = (1, 2, 1), (2, 3, 2)          # 0-based voxels responding to A and to B


# =============================================================================== sessions
class _Ses:
    def __init__(self, v, root, data):
        self.v, self.root, self.data = v, root, data


def _cells(*items):
    c = np.empty((1, len(items)), dtype=object)
    for k, x in enumerate(items):
        c[0, k] = x
    return c


def _write_stimfile(root, name, onsets=(ONSETS_A, ONSETS_B), names=("A", "B")):
    etc = os.path.join(root, "Etc")
    os.makedirs(etc, exist_ok=True)
    matfile.savemat(os.path.join(etc, name),
                    {"stimvol": _cells(*[np.asarray(o, dtype=float).reshape(1, -1)
                                         for o in onsets]),
                     "stimNames": _cells(*names)})


def _series(rng, k):
    """A scan: baseline 1000 (+ a slope per voxel), noise, a response to A in VOX_A and to B in
    VOX_B; one junk frame far off."""
    d = 1000.0 + rng.standard_normal(DIMS + (NF + JUNK,)) * 2.0
    d += 0.02 * np.arange(NF + JUNK) * rng.random(DIMS)[..., None]
    resp = np.array([0.0, 1.0, 4.0, 6.0, 5.0, 3.0, 1.0, 0.3])     # (peaks ~5 s after onset)
    for onsets, vox, amp in ((ONSETS_A, VOX_A, 3.0 + k), (ONSETS_B, VOX_B, 2.0)):
        for on in onsets:
            for lag, r in enumerate(resp):
                t = int(on) - JUNK - 1 + lag         # (the stimfile counts the junk frames)
                if t < NF:
                    d[vox + (JUNK + t,)] += amp * r
    d[..., :JUNK] += 300.0
    return d.astype(np.float32)


@pytest.fixture
def ses(tmp_path, monkeypatch):
    """Group Raw: two scans with their stimfiles. The view is on Raw, scan 1."""
    rng = np.random.default_rng(7)
    root = str(tmp_path / "s")
    data = [_series(rng, 0), _series(rng, 1)]
    v = make_session(root, data, junk=JUNK, tr=TR, monkeypatch=monkeypatch)
    _write_stimfile(root, "stim1.mat")
    _write_stimfile(root, "stim2.mat")
    for s, name in ((1, "stim1.mat"), (2, "stim2.mat")):
        view_set(v, "curScan", s)
        view_set(v, "stimfilename", name)
    view_set(v, "curScan", 1)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    yield _Ses(v, root, data)
    close_session()


@pytest.fixture
def cses(ses):
    """``ses`` with group Concatenation: the two scans concatenated with concatTSeries' defaults
    (their hipass filters in concatInfo). The view is back on Raw."""
    v = ses.v
    concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
    view_set(v, "curGroup", 1)
    assert view_get(v, "groupNames") == ["Raw", "Concatenation"]
    return ses


def _params(v, group="Raw", scans=None, **fields):
    """glmAnalysisGUI's defaults (two EVs A and B, contrasts eye(2), FDR on), then ``fields``."""
    p = glm_analysis_gui(v, default_params=True, group_name=group, scan_list=scans)
    assert p is not None
    for k, val in fields.items():
        p[k] = val
    return p


def _with_ftests(p, *restrictions, names=None):
    p.restrictions = np.empty((len(restrictions), 1), dtype=object)
    p.fTestNames = np.empty((len(restrictions), 1), dtype=object)
    for k, r in enumerate(restrictions):
        p.restrictions[k, 0] = np.atleast_2d(np.asarray(r, dtype=float))
        p.fTestNames[k, 0] = (names or [f"F{k + 1}" for k in range(len(restrictions))])[k]
    p.numberFtests = float(len(restrictions))
    return p


def _set_scan_params(p, scan, **fields):
    sps = list(p.scanParams.ravel(order="F"))
    sp = sps[scan - 1].copy(deep=False)
    for k, val in fields.items():
        sp[k] = val
    sps[scan - 1] = sp
    p.scanParams = cell_row(sps)
    return p


def _overlays(v):
    return {o.name: o for o in as_list(view_get(v, "analysis").overlays)}


def _scan_roi(v, voxels, name, color="red"):
    c = np.array([[float(p[i]) for p in voxels] for i in range(3)] + [[1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.asarray(view_get(v, "scanVoxelSize"),
                                                             float).reshape(1, 3),
                           xform=np.asarray(view_get(v, "scanXform"), float), coords=c,
                           color=color, sformCode=1.0))[1]


def _registry_problems():
    """check_registry() -- less glmPlot's while plot/glmplot.py (another port) is not there."""
    problems = R.check_registry()
    if importlib.util.find_spec("mrpytools.plot.glmplot") is None:
        problems = [p for p in problems if "mrpytools.plot.glmplot" not in p]
    return problems


# =========================================================================== known answers
def _ols(data, scm):
    """The least-squares answer for one scan, computed independently: the percent-signal series
    (100 (y - mean)/mean, junk frames dropped), lstsq with the zero-mean design."""
    y = np.asarray(data, dtype=float)[..., JUNK:]
    flat = y.reshape(-1, y.shape[3], order="F")              # voxels in MATLAB's order
    m = flat.mean(axis=1, keepdims=True)
    ts = (100 * (flat - m) / m).T                              # frames x voxels
    b, *_ = np.linalg.lstsq(scm, ts, rcond=None)
    res = ts - scm @ b
    rss = (res ** 2).sum(axis=0)
    tss = (ts ** 2).sum(axis=0)
    n, p = scm.shape
    return dict(b=b, rss=rss, r2=1 - rss / tss, s2=rss / (n - p - 1), rdf=n - p - 1,
                inv=np.linalg.inv(scm.T @ scm))


def _vol(x):
    return np.asarray(x, dtype=float).reshape(DIMS, order="F")


def test_known_answers_on_the_whole_volume(ses):
    """Two contrasts and an F-test of both EVs, the statistics output, FDR and FWE: every
    installed number is the least-squares answer; the overlays are glmAnalysis.m's."""
    v = ses.v
    p = _with_ftests(_params(v, outputStatistic=1.0, fweAdjustment=1.0, fweMethod="Hommel"),
                     np.eye(2), names=["any"])
    out = GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    assert R.check_analysis_struct(a) == []
    assert out is not None and out.mrpytoolsStatistics == "corrected"
    assert (a.name, a.type, a.function, a.guiFunction, a.groupName) == \
        ("GLM", "glmAnalStats", "glmAnalysis", "glmAnalysisGUI", "Raw")
    ov = _overlays(v)
    names = [o.name for o in as_list(a.overlays)]
    assert names == ["r2", "A", "B", "T (A)", "T (B)", "F (any)", "P [T (A)]", "P [T (B)]",
                     "P [F (any)]", "FDR-adjusted P [T (A)]", "FDR-adjusted P [T (B)]",
                     "FDR-adjusted P [F (any)]", "FWE-adjusted P [T (A)]",
                     "FWE-adjusted P [T (B)]", "FWE-adjusted P [F (any)]"]
    for scan in (1, 2):
        d = a.d[0, scan - 1]
        want = _ols(ses.data[scan - 1], np.asarray(d.scm))
        rdf = want["rdf"]
        assert float(d.rdf) == rdf and "noiseModel" not in d        # not a concatenation
        for ev in range(2):
            np.testing.assert_allclose(d.ehdr[:, :, :, ev, 0], _vol(want["b"][ev]),
                                       rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(ov["AB"[ev]].data[0, scan - 1], _vol(want["b"][ev]),
                                       rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(d.s2, _vol(want["s2"]), rtol=1e-9)
        np.testing.assert_allclose(ov["r2"].data[0, scan - 1], _vol(want["r2"]), rtol=1e-9,
                                   atol=1e-12)
        p_raw = []
        for ev in range(2):
            t = want["b"][ev] / np.sqrt(want["s2"] * want["inv"][ev, ev])
            np.testing.assert_allclose(ov["T (" + "AB"[ev] + ")"].data[0, scan - 1],
                                       _vol(np.abs(t)), rtol=1e-8)
            pt = np.maximum(2 * np.asarray(specfun.t_upper_tail(np.abs(t), rdf)), 1e-16)
            p_raw.append(_vol(pt))
            np.testing.assert_allclose(ov["P [T (" + "AB"[ev] + ")]"].data[0, scan - 1],
                                       _vol(pt), rtol=1e-8, atol=1e-15)
        b = want["b"]
        f = np.einsum("iv,ij,jv->v", b, np.linalg.inv(want["inv"]), b) / 2 / want["s2"]
        np.testing.assert_allclose(ov["F (any)"].data[0, scan - 1], _vol(f), rtol=1e-8)
        pf = np.maximum(np.asarray(specfun.fcdf(f, 2, rdf, "upper")), 1e-16)
        p_raw.append(_vol(pf))
        np.testing.assert_allclose(ov["P [F (any)]"].data[0, scan - 1], _vol(pf), rtol=1e-8,
                                   atol=1e-15)
        # the adjustments are the core's on this scan's whole p maps (tested in the core's tests)
        _, fdr, fwe = transform_statistic(np.stack(p_raw, axis=3), "double", a.params)
        for k, t in enumerate(("T (A)", "T (B)", "F (any)")):
            np.testing.assert_allclose(ov[f"FDR-adjusted P [{t}]"].data[0, scan - 1],
                                       fdr[..., k], rtol=1e-8, atol=1e-14)
            np.testing.assert_allclose(ov[f"FWE-adjusted P [{t}]"].data[0, scan - 1],
                                       fwe[..., k], rtol=1e-8, atol=1e-14)
    # the response voxels stand out
    assert ov["P [T (A)]"].data[0, 0][VOX_A] < 1e-8 and ov["P [T (B)]"].data[0, 0][VOX_B] < 1e-6


def test_overlay_fields_as_glmanalysis_builds_them(ses):
    v = ses.v
    p = _with_ftests(_params(v, outputStatistic=1.0, fweAdjustment=1.0, fweMethod="Hommel",
                             alphaContrastOverlay="FWE"), np.eye(2), names=["any"])
    GA.glm_analysis(v, p, save=False)
    ov = _overlays(v)
    r2 = ov["r2"]
    assert r2.colormapType == "setRangeToMax" and np.array_equal(r2.colormap, hot(312)[-256:])
    assert np.array_equal(r2.range, [[0.0, 1.0]]) and np.array_equal(r2.clip, [[0.0, 1.0]])
    for o in ov.values():
        assert o.function == "glmAnalysis" and o.interrogator == "glmPlot"
        assert o.groupName == "Raw" and o.reconcileFunction == "defaultReconcileParams"
        assert o.mergeFunction == "defaultMergeParams" and float(o.alpha) == 1.0
        assert [float(sp.scanNum) for sp in o.params.ravel()] == [1.0, 2.0]
    # the contrast estimates: jet, range +-95th percentile of |beta|, clip [min max], their
    # alpha overlay the FWE-adjusted P of their T-test with exponent -1 (P values)
    vals = np.concatenate([np.ravel(ov[n].data[0, s]) for n in "AB" for s in (0, 1)])
    srt = np.sort(np.abs(vals))
    p95 = srt[int(np.floor(srt.size * .95 + .5)) - 1]
    for n in "AB":
        o = ov[n]
        assert np.array_equal(o.colormap, jet(256)) and o.colormapType == "normal"
        assert np.array_equal(o.range, [[-p95, p95]])
        assert np.array_equal(o.clip, [[vals.min(), vals.max()]])
        assert o.alphaOverlay == f"FWE-adjusted P [T ({n})]" and o.alphaOverlayExponent == -1
    stat = np.concatenate([np.ravel(ov[f"T ({n})"].data[0, s]) for n in "AB" for s in (0, 1)])
    for n in "AB":
        assert np.array_equal(ov[f"T ({n})"].range, [[-stat.max(), stat.max()]])
        assert np.array_equal(ov[f"T ({n})"].clip, ov[f"T ({n})"].range)
    f = np.concatenate([np.ravel(ov["F (any)"].data[0, s]) for s in (0, 1)])
    assert np.array_equal(ov["F (any)"].range, [[f.min(), f.max()]])
    assert np.array_equal(ov["F (any)"].colormap, hot(312)[-256:])
    from mrpytools.core.colormaps import stats_color_map
    for name in ("P [T (A)]", "FDR-adjusted P [F (any)]"):
        assert np.array_equal(ov[name].colormap, stats_color_map(256))
        assert np.array_equal(ov[name].range, [[0.0, 1.0]])
        assert np.array_equal(ov[name].clip, [[0.0, 0.05]])
        assert ov[name].alphaOverlay == "" and ov[name].alphaOverlayExponent == 1


@pytest.mark.parametrize("output", ["Z value", "-log10(P) value"])
def test_z_and_log10_outputs(ses, output):
    v = ses.v
    p = _params(v, testOutput=output, alphaContrastOverlay="Uncorrected",
                statisticalThreshold=0.01)
    GA.glm_analysis(v, p, save=False)
    ov = _overlays(v)
    top = float(np.asarray(specfun.norminv(1 - 1e-16)))
    if output == "Z value":
        name, rng, clip = "Z [T (A)]", [0.0, top], [float(np.asarray(specfun.norminv(0.99))), top]
    else:
        name, rng, clip = "-log10(P) [T (A)]", [0.0, 16.0], [2.0, 16.0]
    o = ov[name]
    np.testing.assert_allclose(o.range, [rng], rtol=1e-15)
    np.testing.assert_allclose(o.clip, [clip], rtol=1e-15)
    assert np.array_equal(o.colormap, hot(312)[-256:])
    fdr = "FDR-adjusted " + name if output == "Z value" else "-log10(FDR-adjusted P) [T (A)]"
    assert fdr in ov
    # the alpha overlay of a contrast: its uncorrected test, exponent .5 (Z and -log10(P))
    assert ov["A"].alphaOverlay == name and ov["A"].alphaOverlayExponent == .5


def test_estimates_as_overlays_and_d(ses):
    """outputEstimatesAsOverlays: one overlay per EV (and component), the full d volumes; d's
    fields as glmAnalysis keeps them. (A one-EV contrast is named as its EV: installed after the
    estimate of that name it replaces it, as viewSet newOverlay does in MATLAB -- hence another
    contrast here.)"""
    v = ses.v
    p = _params(v, outputEstimatesAsOverlays=1.0, contrasts=np.array([[1.0, -1.0]]),
                numberContrasts=1.0)
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    names = [o.name for o in as_list(a.overlays)]
    assert names == ["r2", "A", "B", "A VS B", "P [T (A VS B)]", "FDR-adjusted P [T (A VS B)]"]
    d = a.d[0, 0]
    assert np.array_equal(as_list(a.overlays)[1].data[0, 0], d.ehdr[:, :, :, 0, 0])
    assert "stimfile" not in d and "paramInfo" not in d.varname
    assert [list(np.ravel(x)) for x in d.stimvol.ravel()] == [list(ONSETS_A - JUNK),
                                                               list(ONSETS_B - JUNK)]
    np.testing.assert_array_equal(d.dim, [[4, 5, 3, NF]])
    assert d.actualhrf.shape[1] == 1 and np.array_equal(d.hrf, d.actualhrf)  # (no supersampling)
    assert float(d.acquisitionDelay) == TR / 2 and list(d.EVnames) == ["A", "B"]
    assert np.array_equal(d.contrasts, [[1.0, -1.0]]) and "restrictions" not in d
    assert d.ehdr.shape == DIMS + (2, 1) and d.s2.shape == DIMS
    assert a.d.shape == (1, 2) and a.params.hrfParams.get("maxModelHrf") is not None
    est = as_list(a.overlays)[1]
    assert np.array_equal(est.colormap, jet(256)) and np.isnan(est.data[0, 0]).sum() == 0
    both = np.concatenate([np.ravel(a.d[0, s].ehdr) for s in (0, 1)])
    assert np.array_equal(est.clip, [[both.min(), both.max()]])


def test_one_ev_contrasts_replace_the_estimates_of_their_name(ses):
    v = ses.v
    GA.glm_analysis(v, _params(v, outputEstimatesAsOverlays=1.0), save=False)
    a = view_get(v, "analysis")
    o = as_list(a.overlays)
    assert [x.name for x in o][:3] == ["r2", "A", "B"] and len(o) == 7
    assert np.array_equal(o[1].colormap, jet(256)) and o[1].alphaOverlay == \
        "FDR-adjusted P [T (A)]"                         # the contrast, at the estimate's place


def test_glmanal_type_without_tests_and_deconvolution(ses):
    v = ses.v
    p = _params(v, computeTtests=0.0)
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    assert a.type == "glmAnal" and [o.name for o in as_list(a.overlays)] == ["r2", "A", "B"]
    assert R.check_analysis_struct(a) == []
    p = _with_ftests(_params(v, hrfModel="hrfDeconvolution",
                             hrfParams=MatStruct(hdrlenS=6.0, description="Deconvolution"),
                             contrasts=np.zeros((0, 0)), numberContrasts=0.0,
                             componentsToTest=np.ones((1, 4))),
                     np.eye(2), names=["all"])
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    assert a.type == "deconvAnal" and R.check_analysis_struct(a) == []
    assert a.d[0, 0].ehdr.shape == DIMS + (2, 4)               # 6 s at 1.5 s: 4 components
    assert [o.name for o in as_list(a.overlays)][:2] == ["r2", "P [F (all)]"]


# =========================================================================== analysis volumes
def _run_values(v, p):
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    return a, _overlays(v)


def test_subset_box_is_the_whole_volume_in_the_box(ses):
    v = ses.v
    _, whole = _run_values(v, _params(v))
    p = _params(v, analysisVolume="Subset box")
    p = _set_scan_params(p, 1, subsetBox="[2 4;2 4;1 2]")
    p = _set_scan_params(p, 2, subsetBox="[1 4;3 5]")           # (no Z: the scan's slices)
    a, box = _run_values(v, p)
    assert a.d[0, 0].ehdr.dtype == np.float64
    for scan, (xs, ys, zs) in ((1, (slice(1, 4), slice(1, 4), slice(0, 2))),
                               (2, (slice(0, 4), slice(2, 5), slice(0, 3)))):
        for name in ("r2", "A", "P [T (B)]"):
            got, want = box[name].data[0, scan - 1], whole[name].data[0, scan - 1]
            inside = np.zeros(DIMS, dtype=bool)
            inside[xs, ys, zs] = True
            assert np.isnan(got[~inside]).all(), name
            if name.startswith("P"):
                continue                     # (FDR over the box: other p maps; uncorrected below)
            np.testing.assert_allclose(got[inside], want[inside], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(box["P [T (A)]"].data[0, scan - 1][xs, ys, zs],
                                   whole["P [T (A)]"].data[0, scan - 1][xs, ys, zs], rtol=1e-11)
        assert np.isnan(a.d[0, scan - 1].ehdr[~inside]).all()


def test_scans_with_different_boxes_pool_their_statistic_ranges(ses):
    """Crash fix: with outputStatistic glmAnalysis.m:798-832 puts the scans' statistics side by
    side (cell2mat), which errors when their boxes differ in x or z; here the T overlays' range
    (and clip) is +- the largest |T| of both scans' boxes, the F overlay's [min max] of both."""
    v = ses.v
    p = _with_ftests(_params(v, analysisVolume="Subset box", outputStatistic=1.0), np.eye(2),
                     names=["any"])
    p = _set_scan_params(p, 1, subsetBox="[1 4;1 5;1 2]")
    p = _set_scan_params(p, 2, subsetBox="[2 4;2 5;1 3]")        # (x and z differ)
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    ov = _overlays(v)
    assert np.isnan(ov["T (A)"].data[0, 0][:, :, 2]).all()        # (outside scan 1's box)
    assert np.isnan(ov["T (A)"].data[0, 1][0]).all()              # (outside scan 2's box)
    t = np.concatenate([np.ravel(ov[f"T ({n})"].data[0, s]) for n in "AB" for s in (0, 1)])
    biggest = np.nanmax(np.abs(t))
    assert biggest > np.nanmax(np.abs(np.concatenate(
        [np.ravel(ov[f"T ({n})"].data[0, 0]) for n in "AB"]))) or biggest > np.nanmax(np.abs(
            np.concatenate([np.ravel(ov[f"T ({n})"].data[0, 1]) for n in "AB"])))
    for n in "AB":
        assert np.array_equal(ov[f"T ({n})"].range, [[-biggest, biggest]])
        assert np.array_equal(ov[f"T ({n})"].clip, [[-biggest, biggest]])
    f = np.concatenate([np.ravel(ov["F (any)"].data[0, s]) for s in (0, 1)])
    assert np.array_equal(ov["F (any)"].range, [[np.nanmin(f), np.nanmax(f)]])
    assert a.d[0, 0].ehdr.shape == DIMS + (2, 1) and a.d[0, 1].ehdr.shape == DIMS + (2, 1)


def test_estimates_without_any_value_get_range_and_clip_0_0(tmp_path, monkeypatch):
    """Crash fix: glmAnalysis.m:722-733 / 757-770 take the 95th percentile of the estimates'
    |values| by indexing the sorted values -- element 0 when there is none: boxes that hold only
    voxels without signal (zeros: the percent conversion gives NaN) error in MATLAB; here the
    estimate and contrast overlays (all NaN) get range and clip [0 0]."""
    rng = np.random.default_rng(3)
    data = [_series(rng, 0), _series(rng, 1)]
    for d in data:
        d[:3, :, 0, :] = 0.0                                     # (no signal in slice 1, x 1-3)
    root = str(tmp_path / "s")
    v = make_session(root, data, junk=JUNK, tr=TR, monkeypatch=monkeypatch)
    try:
        for s, name in ((1, "stim1.mat"), (2, "stim2.mat")):
            _write_stimfile(root, name)
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", name)
        monkeypatch.setattr(mlr, "disp", lambda m: None)
        p = _params(v, analysisVolume="Subset box", outputEstimatesAsOverlays=1.0,
                    contrasts=np.array([[1.0, -1.0]]), numberContrasts=1.0)
        for s in (1, 2):
            p = _set_scan_params(p, s, subsetBox="[1 3;1 5;1 1]")
        GA.glm_analysis(v, p, save=False)
        ov = _overlays(v)
        for name in ("A", "B", "A VS B"):
            assert all(np.isnan(ov[name].data[0, s]).all() for s in (0, 1)), name
            assert np.array_equal(ov[name].range, [[0.0, 0.0]]), name
            assert np.array_equal(ov[name].clip, [[0.0, 0.0]]), name
    finally:
        close_session()


def test_a_box_two_voxels_wide_is_computed_in_single_precision(ses, headless_ui):
    """MATLAB quirk kept: getNumSlicesAtATime switches to single precision when it would do two
    rows at a time -- also when the box is two voxels wide in x and fits (numRowsAtATime is
    then dims(1) = 2) --, and glmAnalysis keeps that precision for the later scans."""
    v = ses.v
    mlr.disp = headless_ui.disp
    p = _set_scan_params(_params(v, analysisVolume="Subset box"), 1, subsetBox="[2 3;1 5;1 3]")
    GA.glm_analysis(v, p, save=False)
    a = view_get(v, "analysis")
    assert a.d[0, 0].ehdr.dtype == np.float32 and a.d[0, 1].ehdr.dtype == np.float32
    assert any("Switching to single precision" in m for m in headless_ui.messages)


@pytest.mark.parametrize("small_blocks", [False, True])
def test_roi_volumes_are_the_whole_volume_on_their_voxels(ses, small_blocks):
    """'Loaded ROI(s)' (two ROIs) and 'Visible ROI(s)' (the current one, showROIs 'selected'):
    their voxels' values are the whole volume's, NaN elsewhere; with a small maxBlocksize the
    box is read in several loads and batches."""
    v = ses.v
    _, whole = _run_values(v, _params(v))
    # (each ROI box at least 3 voxels wide in x: two would switch to single precision)
    rois = {"r1": [(1, 1, 1), (2, 3, 2), (3, 2, 2)], "r2": [(4, 5, 3), (2, 4, 3)]}
    view_set(v, "newROI", _scan_roi(v, rois["r1"], "r1"))
    view_set(v, "newROI", _scan_roi(v, rois["r2"], "r2", "blue"))
    if small_blocks:
        prefs.set_pref("maxBlocksize", 8 * NF * 20)       # one slice of the box, 20 voxels a batch
    for volume, names in (("Loaded ROI(s)", ("r1", "r2")), ("Visible ROI(s)", ("r1",))):
        view_set(v, "showROIs", "selected")
        view_set(v, "currentROI", 1)
        a, roi = _run_values(v, _params(v, analysisVolume=volume))
        mask = np.zeros(DIMS, dtype=bool)
        for n in names:
            for x, y, z in rois[n]:
                mask[x - 1, y - 1, z - 1] = True
        for scan in (1, 2):
            for name in ("r2", "A", "B", "P [T (A)]"):
                got, want = roi[name].data[0, scan - 1], whole[name].data[0, scan - 1]
                assert np.isnan(got[~mask]).all(), (volume, name)
                np.testing.assert_allclose(got[mask], want[mask], rtol=1e-11, atol=1e-14)
            np.testing.assert_allclose(a.d[0, scan - 1].s2[mask],
                                       view_get(v, "analysis").d[0, scan - 1].s2[mask])


def test_roi_batches_follow_glmanalysis(ses):
    """The batches of loads of glmAnalysis.m:220-236 (with its counting quirk) for an ROI box
    of 3 slices read one slice a load."""
    v = ses.v
    view_set(v, "newROI", _scan_roi(v, [(1, 1, 1), (4, 5, 3), (2, 2, 2)], "r"))
    prefs.set_pref("maxBlocksize", 8 * NF * 4 * 5)          # one slice of the box per load
    job = GA.prepare_glm_analysis(v, _params(v, analysisVolume="Loaded ROI(s)"), save=False)
    s = job.scans[0]
    assert s.loads == [(1, 1), (2, 2), (3, 3)] and s.roi
    assert sum(len(b) for b in s.batches) == 3 and [b[0] for b in s.batches][0] == 0
    np.testing.assert_array_equal(s.box, [[1, 4], [1, 5], [1, 3]])
    assert int(s.used_voxels.sum()) == 3


# ============================================================================ the three stages
def _snapshot(v):
    return {k: copy.deepcopy(v.s[k]) for k in v.s.fieldnames}


def _restore(v, snap):
    for k in list(v.s.fieldnames):
        if k not in snap:
            delattr(v.s, k)
    for k, val in snap.items():
        v.s[k] = copy.deepcopy(val)


def _capture(v, run):
    said, progress = [], []
    mlr.warn = lambda m: said.append(("warn", m))
    mlr.disp = lambda m: said.append(("disp", m))
    out = run(lambda text, fraction: progress.append((text, fraction)))
    return {"out": copy.deepcopy(out), "group": view_get(v, "curGroup"),
            "analyses": copy.deepcopy(list(v.s.analyses or [])),
            "said": sorted(said, key=repr), "progress": progress}


def _compare(v, runs):
    """Each run from the same view state; all captures the same (test_jobs._same, bit for bit;
    the function-handle placeholders of the HRF dialog's paramInfo compared by what they hold)."""
    from test_jobs import _same
    from mrpytools.io.matfile import MatOpaque
    snap = _snapshot(v)
    caps = []
    for run in runs:
        _restore(v, snap)
        caps.append(_capture(v, run))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MatOpaque, "__eq__", lambda a, b: type(a) is type(b) and repr(a) == repr(b),
                   raising=False)
        for i, c in enumerate(caps[1:], start=2):
            _same(caps[0], c, f"run {i}")
    return caps


@contextlib.contextmanager
def _swapped_out():
    """test_jobs' _mlr_swapped_out, and the names through which this analysis' modules reach mlr
    or the view replaced by test_jobs._Forbidden."""
    from test_jobs import _Forbidden, _mlr_swapped_out
    from mrpytools.analysis import stimvol as SV
    from mrpytools.analysis.glmv2 import design as GD, statistics as GS
    with _mlr_swapped_out(), pytest.MonkeyPatch.context() as mp:
        for mod in (GA, GR, GS, GD, SV, ER, TSIO):
            for name in ("mlr", "view_get", "view_set", "get_pref", "load_scan", "load_tseries"):
                if hasattr(mod, name):
                    mp.setattr(mod, name, _Forbidden(f"{mod.__name__}.{name}"))
        yield


@pytest.mark.parametrize("volume", ["Whole volume", "Loaded ROI(s)"])
def test_stages_install_what_the_single_call_installs(cses, volume):
    """On the concatenation (the noise model, the design's filters), in several blocks: the
    driver, the stages with compute in a thread with mlr and the view swapped out, and
    run_stages install the same analysis, return the same params and say the same, bit for bit
    (dates aside)."""
    from test_jobs import _in_thread
    v = cses.v
    view_set(v, "newROI", _scan_roi(v, [(1, 2, 1), (2, 3, 2), (4, 5, 3)], "r"))
    prefs.set_pref("maxBlocksize", 8 * NF * 2 * 20)          # 1 slice a block
    params = _with_ftests(_params(v, "Concatenation", analysisVolume=volume, outputStatistic=1.0,
                                  outputEstimatesAsOverlays=1.0), [[1, -1]], names=["diff"])

    def staged(pr):
        job = GA.prepare_glm_analysis(v, params.copy(deep=False), save=False)
        with _swapped_out():
            result = _in_thread(GA.compute_glm_analysis, job, lambda f, t: pr(t, f),
                                never_cancelled)
        job.messages.replay()
        return GA.install_glm_analysis(v, result)
    at = R.analysis_type("glmAnalysis")
    caps = _compare(v, [
        lambda pr: GA.glm_analysis(v, params.copy(deep=False), save=False, progress=pr),
        staged,
        lambda pr: at.run_stages(v, params.copy(deep=False), save=False,
                                 progress=lambda f, t: pr(t, f))])
    a = caps[0]["analyses"][-1]
    assert a.d[0, 0].get("noiseModel") is not None and caps[0]["group"] == 2
    if volume == "Whole volume":
        assert [f for _, f in caps[0]["progress"]] == [1 / 3, 2 / 3, 1.0]
    assert R.check_analysis_struct(a) == []


def test_cancel_after_the_first_block_changes_nothing(ses):
    v = ses.v
    prefs.set_pref("maxBlocksize", 8 * NF * 20)              # 1 slice a block
    snap = _snapshot(v)
    job = GA.prepare_glm_analysis(v, _params(v), save=True)
    from test_jobs import _same
    _same(_snapshot(v), snap)                                # prepare changed nothing
    assert [s.loads for s in job.scans] == [[(1, 1), (2, 2), (3, 3)]] * 2
    reported = []
    with pytest.raises(Cancelled):
        GA.compute_glm_analysis(job, lambda f, t: reported.append(f), lambda: bool(reported))
    assert reported == [pytest.approx(1 / 6)]                # the first block ran, no other
    _same(_snapshot(v), snap)
    assert not os.path.exists(os.path.join(ses.root, "Raw", "glmAnalStats"))


@pytest.mark.parametrize("field,value,what", [
    ("permutationTests", 1.0, "permutation tests"),
    ("permutationFweAdjustment", 1.0, "permutation tests"),
    ("bootstrapTests", 1.0, "bootstrap tests"),
    ("bootstrapFweAdjustment", 1.0, "bootstrap-based FWE"),
    ("bootstrapIntervals", 1.0, "bootstrap confidence intervals"),
    ("TFCE", 1.0, "TFCE"),
    ("covCorrection", 1.0, "covCorrection"),
    ("spatialSmoothing", 2.0, "spatial smoothing"),
    ("nonLinearityCorrection", 1.0, "nonLinearityCorrection"),
    ("hrfModel", "hrfFslFlobs", "hrfFslFlobs")])
def test_options_not_ported_are_refused_before_anything_is_read(ses, monkeypatch, field, value,
                                                                what):
    v = ses.v
    p = _params(v, **{field: value})
    monkeypatch.setattr(TSIO, "read_tseries",
                        lambda *a, **k: pytest.fail("a time series was read"))
    snap = _snapshot(v)
    with pytest.raises(NotImplementedError, match=what):
        GA.glm_analysis(v, p, save=False)
    from test_jobs import _same
    _same(_snapshot(v), snap)


def test_nonlinearity_correction_is_ignored_for_models_without_maximum(ses):
    """MATLAB saturates only for a model that reports maxModelHrf (hrfDoubleGamma)."""
    v = ses.v
    p = _params(v, nonLinearityCorrection=1.0, hrfModel="hrfBoxcar",
                hrfParams=MatStruct(delayS=1.5, durationS=4.5, description="Boxcar"))
    GA.glm_analysis(v, p, save=False)
    assert view_get(v, "analysis").d[0, 0].hrf.shape == (4, 1)


def test_no_stim_volumes_gives_up_and_changes_nothing(ses, headless_ui):
    """A stimfile without any condition (getStimvol's {}): "No stim volumes found", nothing
    computed or installed."""
    v = ses.v
    p = _params(v)
    _write_stimfile(ses.root, "stim2.mat", onsets=(), names=())
    snap = _snapshot(v)
    mlr.warn = headless_ui.warn
    with pytest.warns(UserWarning, match="No stim volumes found"):
        assert GA.glm_analysis(v, p, save=False) is None
    assert headless_ui.warnings[-1] == "No stim volumes found"
    from test_jobs import _same
    _same(_snapshot(v), snap)


def test_or_mode_on_two_components(ses):
    """hrfDoubleGamma with its derivative, 'Or' on both components: the contrasts are F-tests,
    no contrast-estimate overlay, the "T" statistic overlays the T with the F-test's p (MATLAB:
    sqrt(F), matlab=True) -- the P overlays the same in both modes (a scan that is not a
    concatenation has MATLAB's degrees of freedom)."""
    v = ses.v
    hrf = MatStruct(description="Double Gamma Function", x=6.0, y=16.0, z=6.0,
                    includeDerivative=1.0, displayHRF=0.0)
    p = _params(v, hrfParams=hrf, componentsToTest=np.ones((1, 2)), componentsCombination="Or",
                outputStatistic=1.0, alphaContrastOverlay="Uncorrected")
    runs = []
    for matlab in (False, True):
        GA.glm_analysis(v, p.copy(deep=False), save=False, matlab=matlab)
        runs.append(_overlays(v))
        a = view_get(v, "analysis")
        assert a.d[0, 0].ehdr.shape == DIMS + (2, 2)
    assert list(runs[0]) == ["r2", "T (A)", "T (B)", "P [T (A)]", "P [T (B)]",
                             "FDR-adjusted P [T (A)]", "FDR-adjusted P [T (B)]"]
    t_eq, sqrt_f = runs[0]["T (A)"].data[0, 0], runs[1]["T (A)"].data[0, 0]
    assert not np.allclose(t_eq, sqrt_f)
    np.testing.assert_allclose(runs[0]["P [T (A)]"].data[0, 0], runs[1]["P [T (A)]"].data[0, 0],
                               rtol=1e-12)
    # the T equivalent's two-sided p is the F-test's p
    rdf = float(view_get(v, "analysis").d[0, 0].rdf)
    p_t = np.maximum(2 * np.asarray(specfun.t_upper_tail(t_eq, rdf)), 1e-16)
    np.testing.assert_allclose(p_t, runs[0]["P [T (A)]"].data[0, 0], rtol=1e-9)


def test_memory_question_is_asked_in_prepare(ses, monkeypatch, headless_ui):
    """A block needing more than maxBlocksize: getGlmStatistics' question, asked once before
    computing; No gives up."""
    v = ses.v
    prefs.set_pref("maxBlocksize", 8 * NF * 20 * 3 // 2)       # the data fit, not the arrays
    asked = []
    monkeypatch.setattr(headless_ui, "ask_question",
                        lambda q, choices, default=None: asked.append(q) or "No")
    assert GA.glm_analysis(v, _params(v), save=False) is None
    assert len(asked) == 1 and asked[0].startswith("(getGlmStatistics) This analysis requires")
    assert view_get(v, "numberofAnalyses") in (0, None)
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, choices, default=None: "Yes")
    assert GA.glm_analysis(v, _params(v), save=False) is not None


def test_single_precision(ses):
    v = ses.v
    prefs.set_pref("defaultPrecision", "single")
    GA.glm_analysis(v, _params(v, outputStatistic=1.0), save=False)
    a = view_get(v, "analysis")
    assert a.d[0, 0].ehdr.dtype == np.float32 and a.d[0, 0].s2.dtype == np.float32
    for o in as_list(a.overlays):
        assert o.data[0, 0].dtype == np.float32, o.name
    assert _overlays(v)["P [T (A)]"].clip.dtype == np.float32      # makeOverlay's precision


# ============================================================================ statistics switch
def test_matlab_switch_and_its_record(cses):
    """On a concatenation the default statistics use the effective degrees of freedom, MATLAB's
    (matlab=True) n - p - 1, and the default design is detrended like the data (concatTSeries'
    defaults detrended the runs: docs/differences.md "The model detrended like the data"), so
    the estimates and r2 differ too -- with MATLAB's design and the default statistics they
    are MATLAB's; the record says which, and a record given in the params is replaced."""
    v = cses.v
    p = _with_ftests(_params(v, "Concatenation", outputStatistic=1.0), np.eye(2))
    p.mrpytoolsStatistics = "matlab"                           # a stale record
    out = GA.glm_analysis(v, p.copy(deep=False), save=False)
    a1 = view_get(v, "analysis")
    o1 = _overlays(v)
    assert out.mrpytoolsStatistics == "corrected" == a1.params.mrpytoolsStatistics
    assert not GA.is_matlab_statistics(a1.params)
    d1 = a1.d[0, 0]
    n, k = np.asarray(d1.scm).shape
    assert float(d1.rdf) != n - k - 1 and float(d1.noiseModel.rdfMatlab) == n - k - 1
    out = GA.glm_analysis(v, p.copy(deep=False), save=False, matlab=True)
    a2 = view_get(v, "analysis")
    o2 = _overlays(v)
    assert out.mrpytoolsStatistics == "matlab" and GA.is_matlab_statistics(a2.params)
    d2 = a2.d[0, 0]
    assert float(d2.rdf) == n - k - 1 and "noiseModel" not in d2
    # the designs: MATLAB's makeDesignMatrix (filter only) and the detrended one
    assert np.abs(np.asarray(d1.scm) - np.asarray(d2.scm)).max() > 1e-4
    assert not np.allclose(d1.ehdr, d2.ehdr, equal_nan=True)
    for name in ("r2", "A", "B"):
        assert not np.allclose(o1[name].data[0, 0], o2[name].data[0, 0], equal_nan=True), name
    assert not np.allclose(o1["T (A)"].data[0, 0], o2["T (A)"].data[0, 0], equal_nan=True)
    # MATLAB's design with the default statistics: MATLAB's estimates and r2 again, bit for bit
    real = GA.statistics_switches
    try:
        GA.statistics_switches = lambda matlab=False: dict(real(matlab), fix_detrend=False)
        GA.glm_analysis(v, p.copy(deep=False), save=False)
    finally:
        GA.statistics_switches = real
    a3, o3 = view_get(v, "analysis"), _overlays(v)
    assert np.array_equal(a3.d[0, 0].scm, d2.scm) and "noiseModel" in a3.d[0, 0]
    assert np.array_equal(a3.d[0, 0].ehdr, d2.ehdr, equal_nan=True)
    for name in ("r2", "A", "B"):
        assert np.array_equal(o3[name].data[0, 0], o2[name].data[0, 0], equal_nan=True)
    assert GA.statistics_switches(True)["rdf_mode"] == "matlab"
    assert GA.statistics_switches(True)["fix_detrend"] is False
    assert GA.statistics_switches(False) == {
        "rdf_mode": "effective", "or_t_statistic": "equivalent", "multistage_step_up": "adjusted",
        "fix_run_spill": True, "fix_detrend": True, "fix_contingent_popups": True,
        "fix_contrast_ste_order": True}


def test_a_concatenation_whose_percent_signal_is_unknown_is_said(cses, headless_ui):
    """The effective degrees of freedom need concatTSeries' percentSignal (the scan's .mat file):
    when it cannot be read, a warning -- the port took 1 silently -- and concatTSeries' default
    1; MATLAB's statistics (matlab=True) and a scan that is not a concatenation read nothing."""
    v = cses.v
    mlr.warn = headless_ui.warn
    job = GA.prepare_glm_analysis(v, _params(v, "Concatenation"), save=False)
    model = job.scans[0].noise_model
    assert model is not None and headless_ui.warnings == []
    path = os.path.splitext(view_get(v, "tseriesPathStr", 1, 2))[0] + ".mat"
    mat = matfile.loadmat(path)
    params = mat["params"].copy(deep=False)
    params.rmfield("percentSignal")
    mat["params"] = params
    matfile.savemat(path, mat)                                 # (the session is in tmp)
    with pytest.warns(UserWarning, match="percentSignal"):
        job = GA.prepare_glm_analysis(v, _params(v, "Concatenation"), save=False)
    assert headless_ui.warnings[-1].startswith("(glmAnalysis) The concatTSeries parameters of "
                                               "scan 1 are not known: its .mat file holds no "
                                               "params.percentSignal")
    assert job.scans[0].noise_model is not None
    assert job.scans[0].noise_model.percent_signal == model.percent_signal    # (1 again)
    n = len(headless_ui.warnings)
    GA.prepare_glm_analysis(v, _params(v, "Concatenation"), save=False, matlab=True)
    GA.prepare_glm_analysis(v, _params(v, "Raw"), save=False)
    assert len(headless_ui.warnings) == n


@pytest.mark.parametrize("matlab", [False, True])
def test_the_switch_reaches_the_dialogs_and_the_core(cses, monkeypatch, matlab):
    """On a concatenation through the dialogs (defaultParams): the default passes every fix to
    the dialogs (mrParamsDefault's contingent popups) and to every switch of the core the driver
    calls, matlab=True MATLAB's arithmetic to all of them."""
    from mrpytools.analysis.glmv2 import adjust as GJ, design as GD, dialogs as D, \
        statistics as GS
    seen = {}
    for mod, name, keys in ((D, "glm_analysis_gui", ("fix_contingent_popups",)),
                            (GD, "make_design_matrix", ("fix_run_spill", "fix_detrend")),
                            (GS, "get_glm_statistics", ("or_t_statistic", "rdf_mode")),
                            (GJ, "transform_statistic", ("multistage_step_up",))):
        real = getattr(mod, name)

        def spy(*a, _real=real, _name=name, _keys=keys, **k):
            seen[_name] = {key: k.get(key) for key in _keys}
            return _real(*a, **k)
        monkeypatch.setattr(mod, name, spy)
    v = cses.v
    view_set(v, "curGroup", 2)                                  # (the dialogs' group)
    out = GA.glm_analysis(v, None, default_params=True, save=False, matlab=matlab)
    assert out is not None and out.groupName == "Concatenation"
    assert out.mrpytoolsStatistics == ("matlab" if matlab else "corrected")
    if matlab:
        want = {"glm_analysis_gui": {"fix_contingent_popups": False},
                "make_design_matrix": {"fix_run_spill": False, "fix_detrend": False},
                "get_glm_statistics": {"or_t_statistic": "sqrtF", "rdf_mode": "matlab"},
                "transform_statistic": {"multistage_step_up": "matlab"}}
    else:
        want = {"glm_analysis_gui": {"fix_contingent_popups": True},
                "make_design_matrix": {"fix_run_spill": True, "fix_detrend": True},
                "get_glm_statistics": {"or_t_statistic": "equivalent", "rdf_mode": "effective"},
                "transform_statistic": {"multistage_step_up": "adjusted"}}
    assert seen == want


# ============================================================================ saving and merging
def test_saved_and_merged_with_the_analysis_of_the_same_name(ses):
    """Scan 1, then scan 2 under the same name: saveAnalysis merges (overwritePolicy's default
    answer), the view and the file hold both scans."""
    v = ses.v
    GA.glm_analysis(v, _params(v, scans=[1]))
    path = os.path.join(ses.root, "Raw", "glmAnalStats", "GLM.mat")
    assert os.path.isfile(path)
    first = matfile.loadmat(path)["GLM"]
    assert first.d.ravel()[0] is not None
    GA.glm_analysis(v, _params(v, scans=[2]))
    a = view_get(v, "analysis")
    r2 = _overlays(v)["r2"]
    assert r2.data[0, 0] is not None and r2.data[0, 1] is not None
    assert a.d[0, 0] is not None and a.d[0, 1] is not None
    saved = matfile.loadmat(path)["GLM"]
    assert [x is not None and np.size(x) > 0 for x in saved.d.ravel()] == [True, True]
    assert np.array_equal(np.ravel(saved.params.scanNum), [2.0, 1.0])     # merged: new first
    assert view_get(v, "numberofAnalyses") == 1


# ======================================================================= scripts' values
def test_lists_set_after_the_dialogs_are_saved_as_matlab_matrices(ses, headless_ui):
    """The scripts' pattern -- glm_analysis(..., just_get_params=True), then values put on the
    params as Python lists, which skip the dialogs -- computes and saves MATLAB's forms: the
    contrasts a 2-D double matrix, the restrictions an n x 1 cell of 2-D double matrices,
    componentsToTest a row, the scan's stimToEVmatrix a matrix (before 2026-12-06: cells, which
    glmPlot, Recompute and MATLAB could not use); numberContrasts / numberFtests made to fit,
    with a warning each. Reloaded, glmPlot draws the contrasts and Recompute (no GUI: the
    dialogs answer with the saved params) gives the same analysis."""
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.plot.glmplot import glm_plot
    v = ses.v
    mlr.warn = headless_ui.warn
    p = GA.glm_analysis(v, {"saveName": "GLM_script"}, just_get_params=True,
                        default_params=True, scan_list=[1])
    assert p.saveName == "GLM_script" and p.numberFtests == 0 and p.numberContrasts == 2
    p.contrasts = [[1, 0], [-1, 1], [1, 1]]
    p.restrictions = [[[1, -1], [1, 1]]]
    p.fTestNames = ["any"]
    p.componentsToTest = [1]
    p.scanParams[0, 0].stimToEVmatrix = [[1, 0], [0, 1]]
    n = len(headless_ui.warnings)
    with pytest.warns(UserWarning):
        GA.glm_analysis(v, p)                                   # (saved, into the tmp session)
    assert headless_ui.warnings[n:] == [
        "(glmAnalysis) params.numberContrasts was 2: set to 3, the rows of params.contrasts "
        "(what the analysis computes; a Recompute starts from it)",
        "(glmAnalysis) params.numberFtests was 0: set to 1, the matrices of params.restrictions "
        "(what the analysis computes; a Recompute starts from it)"]
    path = os.path.join(ses.root, "Raw", "glmAnalStats", "GLM_script.mat")
    saved = matfile.loadmat(path)["GLM_script"]
    sp = saved.params
    assert isinstance(sp.contrasts, np.ndarray) and sp.contrasts.dtype == np.float64
    np.testing.assert_array_equal(sp.contrasts, [[1, 0], [-1, 1], [1, 1]])
    assert sp.restrictions.dtype == object and sp.restrictions.shape == (1, 1)
    assert sp.restrictions[0, 0].dtype == np.float64
    np.testing.assert_array_equal(sp.restrictions[0, 0], [[1, -1], [1, 1]])
    assert np.asarray(sp.componentsToTest).dtype == np.float64
    stim_to_ev = sp.scanParams[0, 0].stimToEVmatrix
    assert stim_to_ev.dtype == np.float64 and stim_to_ev.shape == (2, 2)
    assert (sp.numberContrasts, sp.numberFtests, sp.computeTtests) == (3.0, 1.0, 1.0)
    assert list(np.ravel(sp.fTestNames)) == ["any"]
    d = saved.d[0, 0]
    assert d.contrasts.dtype == np.float64 and d.restrictions[0, 0].dtype == np.float64
    # reloaded: glmPlot draws the contrasts (it raised on the cell), Recompute keeps the analysis
    view_set(v, "deleteAnalysis", 1)
    load_analysis(v, path)
    gp = glm_plot(v, 1, 1, *[c + 1 for c in VOX_A], roi=[], show=False)
    from mrpytools.analysis.glmv2.design import make_contrast_names
    assert gp.contrast_names == make_contrast_names(np.array([[1.0, 0], [-1, 1], [1, 1]]),
                                                    ["A", "B"]) and len(gp.contrast_names) == 3
    before = copy.deepcopy(view_get(v, "analysis"))
    n = len(headless_ui.warnings)
    out = GA.recompute_glm_analysis(v, before, save=False)
    assert out.saveName == "GLM_script" and headless_ui.warnings[n:] == [
        "(getGlmTestParamsGUI) Contrasts are not pairwise orthogonal."]     # (MATLAB's)
    after = view_get(v, "analysis")
    assert after.name == "GLM_script"
    assert [o.name for o in as_list(after.overlays)] == [o.name for o in as_list(before.overlays)]
    for o1, o2 in zip(as_list(before.overlays), as_list(after.overlays)):
        assert np.array_equal(o1.data[0, 0], o2.data[0, 0], equal_nan=True), o1.name


def test_cells_tuples_and_arrays_give_the_same_analysis(ses):
    """The forms a script's values may come in -- lists, tuples, numpy arrays, a 2-D array alone
    as the one F-test, the cell a list became once saved (the files of the old port), a dict in
    scanParams -- all give the matrices an array gives; text, ragged rows and arrays of three
    dimensions are refused before anything is read or installed."""
    v = ses.v
    base = _params(v, scans=[1])

    def run(**fields):
        p = base.copy(deep=False)
        for k, val in fields.items():
            p[k] = val
        GA.glm_analysis(v, p, save=False)
        a = view_get(v, "analysis")
        return a.params, _overlays(v)

    want_p, want = run(contrasts=np.array([[1.0, 0.0], [-1.0, 1.0]]),
                       restrictions=_with_ftests(MatStruct(), [[1, -1], [1, 1]]).restrictions,
                       fTestNames=["F1"])
    variants = [
        dict(contrasts=[[1, 0], [-1, 1]], restrictions=[[[1, -1], [1, 1]]]),
        dict(contrasts=((1, 0), (-1, 1)), restrictions=(np.array([[1, -1], [1, 1]]),)),
        dict(contrasts=[np.array([1, 0]), np.array([[-1, 1]])],
             restrictions=np.array([[1.0, -1.0], [1.0, 1.0]])),                 # one F-test
        dict(contrasts=cell_row([np.array([[1.0, 0.0]], dtype=object),
                                 np.array([[-1.0, 1.0]], dtype=object)]),          # a saved list
             restrictions=cell_row([cell_row([cell_row([1.0, -1.0]), cell_row([1.0, 1.0])])]))]
    for fields in variants:
        got_p, got = run(fTestNames=["F1"], **fields)
        np.testing.assert_array_equal(got_p.contrasts, want_p.contrasts)
        assert got_p.restrictions.shape == (1, 1)
        np.testing.assert_array_equal(got_p.restrictions[0, 0], want_p.restrictions[0, 0])
        assert list(got) == list(want)
        for name in want:
            assert np.array_equal(got[name].data[0, 0], want[name].data[0, 0], equal_nan=True)
    # a dict in scanParams, its stimToEVmatrix as rows
    p = base.copy(deep=False)
    sp = dict(base.scanParams[0, 0].items())
    sp["stimToEVmatrix"] = [[1, 0], [0, 1]]
    p.scanParams = cell_row([sp, None])
    GA.glm_analysis(v, p, save=False)
    got = view_get(v, "analysis").params.scanParams[0, 0]
    assert isinstance(got, MatStruct) and got.stimToEVmatrix.dtype == np.float64
    # refused before anything is read or installed
    def state():
        return (view_get(v, "numberofAnalyses"), list(view_get(v, "analysisNames")),
                view_get(v, "curGroup"))

    before = state()
    read = TSIO.read_tseries
    TSIO.read_tseries = lambda *a, **k: pytest.fail("a time series was read")
    try:
        for fields, text in (
                (dict(contrasts=[[1, 0], [1]]), "params.contrasts has rows of different lengths"),
                (dict(contrasts="all"), "params.contrasts is text"),
                (dict(contrasts=[["1", "0"]]), "params.contrasts holds text"),
                (dict(contrasts=np.zeros((2, 2, 2))), "params.contrasts has 3 dimensions"),
                (dict(restrictions=[[[1, -1], [1]]]),
                 r"F-test 1's restriction matrix \(params.restrictions\[0\]\) has rows of "
                 r"different"),
                (dict(restrictions="any"), "params.restrictions is text"),
                (dict(componentsToTest=[[1], [1, 0]]), "params.componentsToTest has rows")):
            p = base.copy(deep=False)
            for k, val in fields.items():
                p[k] = val
            with pytest.raises(ValueError, match=text):
                GA.glm_analysis(v, p, save=False)
            assert state() == before
        p = base.copy(deep=False)
        sp = base.scanParams[0, 0].copy(deep=False)
        sp.stimToEVmatrix = [[1, 0], [0]]
        p.scanParams = cell_row([sp, None])
        with pytest.raises(ValueError, match=r"params.scanParams\{1\}.stimToEVmatrix has rows "):
            GA.glm_analysis(v, p, save=False)
        assert state() == before
    finally:
        TSIO.read_tseries = read
    # a restriction of the wrong width says how F-tests are written
    p = base.copy(deep=False)
    p.restrictions, p.fTestNames = [1, -1], ["a", "b"]           # two 1 x 1 F-tests
    with pytest.raises(ValueError, match=r"one restriction matrix per F-test: one F-test of the "
                                         r"rows \[1, -1, 0\] and \[0, 1, -1\] is"):
        GA.glm_analysis(v, p, save=False)


def test_an_analysis_saved_with_cells_recomputes_with_its_matrices(ses, headless_ui, tmp_path):
    """An analysis the port saved before 2026-12-06 from a script's lists holds cells where
    MATLAB has matrices (contrasts a 1 x n cell of rows, restrictions a cell in a cell): View/
    Modify Params & Recompute reads them as the matrices -- its contrasts were replaced by eye()
    and its F-test dropped without a word -- and the recomputed analysis holds matrices."""
    v = ses.v
    mlr.warn = headless_ui.warn
    p = _with_ftests(_params(v, scans=[1], contrasts=np.array([[1.0, 0.0], [-1.0, 1.0]])),
                     [[1, -1], [1, 1]], names=["F1"])
    GA.glm_analysis(v, p, save=False)
    want = {k: np.asarray(o.data[0, 0]) for k, o in _overlays(v).items()}
    old = copy.deepcopy(view_get(v, "analysis"))
    path = str(tmp_path / "lists.mat")                          # (lists saved: MATLAB cells)
    matfile.savemat(path, {"x": MatStruct(contrasts=[[1, 0], [-1, 1]],
                                          restrictions=[[[1, -1], [1, 1]]])})
    cells = matfile.loadmat(path)["x"]
    assert cells.contrasts.dtype == object and cells.restrictions[0, 0].dtype == object
    old.params.contrasts, old.params.restrictions = cells.contrasts, cells.restrictions
    n = len(headless_ui.warnings)
    out = GA.recompute_glm_analysis(v, old, save=False)
    assert not [w for w in headless_ui.warnings[n:] if "replaced by" in w or "Discarding" in w]
    np.testing.assert_array_equal(out.contrasts, [[1, 0], [-1, 1]])
    assert out.restrictions.shape == (1, 1) and out.restrictions[0, 0].dtype == np.float64
    got = _overlays(v)
    assert list(got) == list(want)
    for k in want:
        assert np.array_equal(np.asarray(got[k].data[0, 0]), want[k], equal_nan=True), k


def test_fewer_f_test_names_than_f_tests_are_made_up(ses, headless_ui):
    """fTestNames of another number than the F-tests (MATLAB errors naming the overlays, after
    the computation): the statistics dialog's names, with a warning, in both modes."""
    v = ses.v
    mlr.warn = headless_ui.warn
    for matlab in (False, True):
        p = _params(v, scans=[1])
        p.restrictions, p.numberFtests = [np.eye(2), [[1, -1]]], 2.0
        p.fTestNames = ["only one"]
        with pytest.warns(UserWarning, match="params.fTestNames has 1 name for 2 F-tests: they "
                                             "are named fTest 1, fTest 2"):
            GA.glm_analysis(v, p, save=False, matlab=matlab)
        names = [o.name for o in as_list(view_get(v, "analysis").overlays)]
        assert "P [F (fTest 1)]" in names and "P [F (fTest 2)]" in names


def test_stale_counts_follow_the_matrices_with_the_default_statistics(ses, headless_ui):
    """numberContrasts and numberFtests -- the dialogs' counts, which MATLAB's glmAnalysis
    ignores -- made to describe what is computed (a warning for each value changed; matlab=True
    stores them as given); computeTtests, which glmAnalysis reads, is kept, with a warning when
    it is 0 with contrasts (their tests are not computed: a script adding contrasts to a design
    made without them)."""
    v = ses.v
    mlr.warn = headless_ui.warn
    p = _params(v, scans=[1])
    p.numberContrasts = 5.0
    with pytest.warns(UserWarning, match="params.numberContrasts was 5: set to 2, the rows of "
                                         "params.contrasts"):
        out = GA.glm_analysis(v, p, save=False)
    assert out.numberContrasts == 2.0
    p = _params(v, scans=[1])
    p.numberContrasts = 5.0
    n = len(headless_ui.warnings)
    assert GA.glm_analysis(v, p, save=False, matlab=True).numberContrasts == 5.0
    assert headless_ui.warnings[n:] == []
    p = _params(v, scans=[1])
    p.computeTtests = 0.0
    n = len(headless_ui.warnings)
    with pytest.warns(UserWarning, match=r"params.computeTtests is 0: the contrasts are not "
                                         r"tested .* set params.computeTtests = 1 to test them"):
        out = GA.glm_analysis(v, p, save=False)
    assert out.computeTtests == 0.0 and "P [T (A)]" not in _overlays(v) and "A" in _overlays(v)
    assert len(headless_ui.warnings) == n + 1
    n = len(headless_ui.warnings)
    out = GA.glm_analysis(v, p, save=False, matlab=True)                # (MATLAB's silence)
    assert out.computeTtests == 0.0 and headless_ui.warnings[n:] == []
    # no contrasts and no F-test, computeTtests 0: nothing said (the dialogs' own values)
    p = _params(v, scans=[1])
    p.contrasts, p.numberContrasts, p.computeTtests = None, 0.0, 0.0
    n = len(headless_ui.warnings)
    GA.glm_analysis(v, p, save=False)
    assert headless_ui.warnings[n:] == []


def test_a_rank_deficient_restriction_matrix_is_refused(ses, headless_ui):
    """FIX (the user's decision, 2026-12-06): getGlmStatistics takes an F-test's numerator
    degrees of freedom as its restriction matrix's rows; rows that are not independent -- [1 0;
    0 1; 1 1] has 3 rows, rank 2 -- give mdf 3 and an F 2/3 of the rank-2 test's (the
    quadratic form is the same), a larger p. Refused before anything is read, naming the F-test
    and its rank; a matrix without a non-zero row too. matlab=True: MATLAB's computation, said in
    a warning (once). Independent rows that are not orthogonal (which the dialog refuses) are
    computed."""
    v = ses.v
    mlr.warn = headless_ui.warn
    base = _params(v, scans=[1], contrasts=None, numberContrasts=0.0, computeTtests=0.0,
                   outputStatistic=1.0)

    def f_test(r, matlab=False, name="f"):
        p = _with_ftests(base.copy(deep=False), r, names=[name])
        GA.glm_analysis(v, p, save=False, matlab=matlab)
        a = view_get(v, "analysis")
        o = _overlays(v)
        return (np.asarray(o[f"F ({name})"].data[0, 0], float), float(np.ravel(a.d[0, 0].mdf)[0]),
                np.asarray(o[f"P [F ({name})]"].data[0, 0], float))

    deficient = [[1, 0], [0, 1], [1, 1]]
    read = TSIO.read_tseries
    TSIO.read_tseries = lambda *a, **k: pytest.fail("a time series was read")
    try:
        with pytest.raises(ValueError) as e:
            f_test(deficient, name="deficient")
        assert str(e.value).startswith(
            "(glmAnalysis) F-test 1 ('deficient'): its restriction matrix has 3 rows but rank 2 "
            "-- 1 of its rows is a combination of the others. getGlmStatistics counts the rows "
            "as the F-test's numerator degrees of freedom (3, where the test has 2), which gives "
            "a smaller F and a larger p. Keep 2 linearly independent rows")
        assert str(e.value).endswith("Nothing was computed; glm_analysis(..., matlab=True) "
                                     "computes it as MATLAB does")
        with pytest.raises(ValueError, match=r"has 2 rows but rank 1 -- 1 of its rows is a "):
            f_test([[1, -1], [0, 0], [-1, 1]])                # (the zero row is dropped first)
        with pytest.raises(ValueError, match=r"F-test 1 \('f'\): its restriction matrix has no "
                                             r"non-zero row"):
            f_test(np.zeros((1, 2)))
    finally:
        TSIO.read_tseries = read
    assert view_get(v, "numberofAnalyses") == 0
    # MATLAB's computation: mdf 3, F two thirds of the full-rank test's, p larger
    f2, mdf2, p2 = f_test(np.eye(2), matlab=True)
    n = len(headless_ui.warnings)
    with pytest.warns(UserWarning, match="has 3 rows but rank 2"):
        f3, mdf3, p3 = f_test(deficient, matlab=True, name="deficient")
    assert len(headless_ui.warnings) == n + 1 and \
        headless_ui.warnings[-1].endswith(": computed as MATLAB computes it (matlab=True)")
    assert (mdf2, mdf3) == (2.0, 3.0)
    np.testing.assert_allclose(f3, f2 * 2 / 3, rtol=1e-12)
    assert np.all(p3 >= p2)
    # independent but not orthogonal rows: computed, the same F as eye(2) (the same hypothesis)
    f_other, mdf_other, _ = f_test([[1, 0], [1, 1]])
    f_eye, _, _ = f_test(np.eye(2))
    assert mdf_other == 2.0
    np.testing.assert_allclose(f_other, f_eye, rtol=1e-10)


# ======================================================================= the analysis' name
def test_a_save_name_given_is_kept(ses):
    """FIX (the user's decision, 2026-12-06): a saveName given to the dialogs is kept -- MATLAB's
    glmAnalysisGUI (glmAnalysis' matlab=True) replaces it by the view's current analysis' name:
    '' without one, 'er' with an erAnal current (the GLM would replace it in the view)."""
    v = ses.v
    assert GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True,
                           default_params=True).saveName == "myGLM"
    assert GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True, default_params=True,
                           matlab=True).saveName == ""
    er = ER.default_eventrelated_params(v, "Raw", scan_list=[1], hdrlen=6.0, save_name="er")
    ER.event_related(v, er, save=False)
    p = GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True, default_params=True,
                        scan_list=[1])
    assert p.saveName == "myGLM"
    GA.glm_analysis(v, p, save=False)
    assert view_get(v, "analysisNames") == ["er", "myGLM"]              # the erAnal stays
    assert GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True, default_params=True,
                           matlab=True).saveName == "myGLM"     # (myGLM is current now)
    view_set(v, "curAnalysis", 1)
    assert GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True, default_params=True,
                           matlab=True).saveName == "er"
    # no name given: 'GLM' (MATLAB's default) in both modes
    for matlab in (False, True):
        assert GA.glm_analysis(v, None, just_get_params=True, default_params=True,
                               matlab=matlab).saveName == "GLM"


@pytest.mark.parametrize("name,why", [
    ("", "it is empty"), (None, "it is empty"), ("my GLM", "it is not a MATLAB variable name"),
    ("1st", "it is not a MATLAB variable name"), ("GLM.v2", "it is not a MATLAB variable name"),
    ("../GLM", "it is not a MATLAB variable name"), ("end", "it is a MATLAB keyword"),
    ("x" * 64, "it has 64 characters"), (3.0, "it is not text (float)")])
def test_a_name_the_analysis_cannot_be_saved_under_is_refused_first(ses, monkeypatch, name, why):
    """An empty name or one that is not a MATLAB variable name: refused before anything is read
    (MATLAB computes the whole analysis, then saveAnalysis fails on the name), in both modes,
    with save=False too (the view would hold an analysis it cannot save)."""
    v = ses.v
    p = _params(v, scans=[1])
    p.saveName = name
    snap = _snapshot(v)
    from test_jobs import _same
    with monkeypatch.context() as m:
        m.setattr(TSIO, "read_tseries", lambda *a, **k: pytest.fail("a time series was read"))
        for matlab in (False, True):
            with pytest.raises(ValueError) as e:
                GA.glm_analysis(v, p, save=False, matlab=matlab)
            assert str(e.value).startswith(f"(glmAnalysis) The analysis cannot be saved under "
                                           f"the name {name!r} (params.saveName): {why} -- the "
                                           "analysis is saved as <group>/<type>/<saveName>.mat")
            assert str(e.value).endswith("Nothing was computed")
            _same(_snapshot(v), snap)
    assert not os.path.exists(os.path.join(ses.root, "Raw", "glmAnalStats"))
    for good in ("GLM", "glm_2", "a" * 63, "GLM_script"):
        p.saveName = good
        assert GA.glm_analysis(v, p, save=False) is not None


def test_matlab_replacement_of_a_given_name_is_refused_before_computing(ses, monkeypatch):
    """matlab=True keeps MATLAB's replacement: in a view without an analysis the name given to
    the dialogs becomes '' -- MATLAB's failure, said before the computation, with the way out."""
    v = ses.v
    p = GA.glm_analysis(v, {"saveName": "myGLM"}, just_get_params=True, default_params=True,
                        scan_list=[1], matlab=True)
    assert p.saveName == ""
    monkeypatch.setattr(TSIO, "read_tseries",
                        lambda *a, **k: pytest.fail("a time series was read"))
    with pytest.raises(ValueError, match=r"saved under the name '' \(params.saveName\): it is "
                                         r"empty .* \(with matlab=True a saveName given to the "
                                         r"dialogs is replaced by the view's current analysis' "
                                         r"name"):
        GA.glm_analysis(v, p, matlab=True)
    assert view_get(v, "numberofAnalyses") == 0


# =============================================================================== Recompute
def test_recompute_reruns_the_glm_analysis_with_its_params(ses):
    """Without a GUI glmAnalysisGUI answers with the analysis' params: the same analysis."""
    v = ses.v
    GA.glm_analysis(v, _with_ftests(_params(v, outputStatistic=1.0), np.eye(2)), save=False)
    before = copy.deepcopy(view_get(v, "analysis"))
    out = R.recompute_analysis(v)
    assert out.analysis_type is R.analysis_type("glmAnalysis")
    assert R.recompute_done(out) == "GLM analysis (v2) done"
    after = view_get(v, "analysis")
    assert [o.name for o in as_list(after.overlays)] == [o.name for o in as_list(before.overlays)]
    for o1, o2 in zip(as_list(before.overlays), as_list(after.overlays)):
        for s in (0, 1):
            assert np.array_equal(o1.data[0, s], o2.data[0, s], equal_nan=True), o1.name
    assert os.path.isfile(os.path.join(ses.root, "Raw", "glmAnalStats", "GLM.mat"))


@pytest.mark.parametrize("matlab", [False, True])
def test_recompute_keeps_the_statistics_the_analysis_records(cses, monkeypatch, matlab):
    """View/Modify Params & Recompute recomputes an analysis with the statistics it records -- the
    dialogs' too -- and saves that record (the port switched every analysis to the default
    statistics, and Merge then kept scans computed both ways under one record); an analysis
    without the record (made by MATLAB) is recomputed with the default statistics."""
    from mrpytools.analysis.glmv2 import dialogs as D
    v = cses.v
    p = _with_ftests(_params(v, "Concatenation", outputStatistic=1.0), np.eye(2))
    GA.glm_analysis(v, p, save=False, matlab=matlab)
    before = copy.deepcopy(view_get(v, "analysis"))
    record = "matlab" if matlab else "corrected"
    assert before.params.mrpytoolsStatistics == record
    seen, seen_matlab = [], []
    real_gui = D.glm_analysis_gui
    monkeypatch.setattr(D, "glm_analysis_gui",
                        lambda *a, **k: seen.append(k["fix_contingent_popups"])
                        or seen_matlab.append(k.get("matlab")) or real_gui(*a, **k))
    out = R.recompute_analysis(v)                               # (saves, into the tmp session)
    assert out.result.mrpytoolsStatistics == record and seen == [not matlab]
    assert seen_matlab == [matlab]                  # (Show Design and getStimvol: the record's)
    after = view_get(v, "analysis")
    assert after.params.mrpytoolsStatistics == record
    d = after.d[0, 0]
    n, k = np.asarray(d.scm).shape
    assert ("noiseModel" in d) is (not matlab) and (float(d.rdf) == n - k - 1) is matlab
    for o1, o2 in zip(as_list(before.overlays), as_list(after.overlays)):
        assert np.array_equal(o1.data[0, 0], o2.data[0, 0], equal_nan=True), o1.name
    path = os.path.join(cses.root, "Concatenation", "glmAnalStats", "GLM.mat")
    assert matfile.loadmat(path)["GLM"].params.mrpytoolsStatistics == record
    # an analysis MATLAB made (no record): the default statistics; save=False writes nothing
    made_by_matlab = copy.deepcopy(after)
    made_by_matlab.params.rmfield(GA.STATISTICS_FIELD)
    stamp = os.stat(path).st_mtime_ns
    out = GA.recompute_glm_analysis(v, made_by_matlab, save=False)
    assert out.mrpytoolsStatistics == "corrected" and seen[-1] is True
    assert "noiseModel" in view_get(v, "analysis").d[0, 0]
    assert os.stat(path).st_mtime_ns == stamp


@pytest.mark.parametrize("matlab", [False, True])
def test_the_record_has_a_version(ses, matlab):
    """Every analysis that records its statistics also records the record's version
    (mrpytoolsStatisticsVersion 2 since 2026-12-06, when 'corrected' came to include the model
    detrend), 'matlab' too; a version given in the params is replaced, as the record is."""
    from mrpytools.analysis.glm import event_related_glm
    v = ses.v
    p = _params(v, scans=[1])
    p.mrpytoolsStatisticsVersion = 1.0                          # a stale version
    out = GA.glm_analysis(v, p, save=False, matlab=matlab)
    assert out.mrpytoolsStatisticsVersion == 2.0 == GA.STATISTICS_VERSION
    er = ER.default_eventrelated_params(v, "Raw", scan_list=[1], hdrlen=6.0, save_name="er")
    er.mrpytoolsStatisticsVersion = 1.0
    ER.event_related(v, er, save=False, matlab=matlab)
    a = view_get(v, "analysis")
    assert a.params.mrpytoolsStatisticsVersion == 2.0
    g = event_related_glm(v, just_get_params=True, default_params=True, scan_list=[1])
    event_related_glm(v, g, save=False, verbose=False, matlab=matlab)
    a = view_get(v, "analysis")
    assert a.params.mrpytoolsStatisticsVersion == 2.0
    assert a.params.mrpytoolsStatistics == ("matlab" if matlab else "corrected")
    assert ER.statistics_record_of(a.params) == ("matlab" if matlab else "corrected", 2)


def test_recompute_of_a_corrected_record_without_version_says_it_detrends_now(
        cses, monkeypatch, headless_ui):
    """A GLM_v2 analysis recorded 'corrected' before 2026-12-06 (no mrpytoolsStatisticsVersion)
    was computed with MATLAB's undetrended design; Recompute applies the current default -- the
    design detrended like the data -- and says so before computing, naming the scans whose
    design changes (a concatenation detrended by concatTSeries, highpassDesign on) and how to
    keep MATLAB's model; the analysis is then recorded with the version. A versioned record,
    or a scan the detrend does not change (not a concatenation), gets no warning."""
    v = cses.v
    mlr.warn = headless_ui.warn
    GA.glm_analysis(v, _params(v, "Concatenation"), save=False)
    old = copy.deepcopy(view_get(v, "analysis"))
    old.params.rmfield(GA.STATISTICS_VERSION_FIELD)            # as before 2026-12-06
    calls = []
    real = GA.glm_analysis
    monkeypatch.setattr(GA, "glm_analysis", lambda *a, **k: calls.append(
        len(headless_ui.warnings)) or real(*a, **k))
    with pytest.warns(UserWarning, match="detrended like the data"):
        out = GA.recompute_glm_analysis(v, old, save=False)
    text = headless_ui.warnings[-1]
    assert calls == [len(headless_ui.warnings)]                 # said before computing
    assert text.startswith("(glmAnalysis) GLM records the statistics 'corrected' without a "
                           "version")
    assert "changes the design of scan 1" in text and "matlab=True" in text
    assert out.mrpytoolsStatistics == "corrected" and out.mrpytoolsStatisticsVersion == 2.0
    # a versioned record: no warning
    n = len(headless_ui.warnings)
    GA.recompute_glm_analysis(v, view_get(v, "analysis"), save=False)
    assert len(headless_ui.warnings) == n
    # not a concatenation: the detrend changes nothing, nothing said
    view_set(v, "curGroup", 1)
    GA.glm_analysis(v, _params(v, "Raw", scans=[1]), save=False)
    raw = copy.deepcopy(view_get(v, "analysis"))
    raw.params.rmfield(GA.STATISTICS_VERSION_FIELD)
    GA.recompute_glm_analysis(v, raw, save=False)
    assert len(headless_ui.warnings) == n


def test_merging_analyses_computed_another_way_warns(ses, headless_ui):
    """saveAnalysis' Merge joins the saved analysis' scans and the new ones under the new
    record; when the two were computed another way -- a 'corrected' saved before 2026-12-06
    (no version), or an erAnal MATLAB made (no record) merged with the port's -- a warning names
    both records and the saved scans that keep the other computation."""
    v = ses.v
    mlr.warn = headless_ui.warn
    GA.glm_analysis(v, _params(v, scans=[1]))                  # saved, into the tmp session
    path = os.path.join(ses.root, "Raw", "glmAnalStats", "GLM.mat")
    mat = matfile.loadmat(path)
    a = mat["GLM"].copy(deep=False)
    a.params = a.params.copy(deep=False)
    a.params.rmfield(GA.STATISTICS_VERSION_FIELD)
    mat["GLM"] = a
    matfile.savemat(path, mat)
    with pytest.warns(UserWarning, match="Merging into the saved analysis"):
        GA.glm_analysis(v, _params(v, scans=[2]))
    text = headless_ui.warnings[-1]
    assert "'corrected' without a version" in text and "'corrected', version 2" in text
    assert "(scan 1)" in text
    merged = matfile.loadmat(path)["GLM"]
    assert merged.params.mrpytoolsStatisticsVersion == 2.0     # (the new record)
    # the same computation (scan 1 again, over the merged file): nothing said
    n = len(headless_ui.warnings)
    GA.glm_analysis(v, _params(v, scans=[1]))
    assert len(headless_ui.warnings) == n
    # an erAnal MATLAB made (no record) merged with the port's
    er = ER.default_eventrelated_params(v, "Raw", scan_list=[1], hdrlen=6.0, save_name="er")
    ER.event_related(v, er)
    er_path = os.path.join(ses.root, "Raw", "erAnal", "er.mat")
    mat = matfile.loadmat(er_path)
    a = mat["er"].copy(deep=False)
    a.params = a.params.copy(deep=False)
    a.params.rmfield(GA.STATISTICS_FIELD)
    a.params.rmfield(GA.STATISTICS_VERSION_FIELD)
    mat["er"] = a
    matfile.savemat(er_path, mat)
    er2 = ER.default_eventrelated_params(v, "Raw", scan_list=[2], hdrlen=6.0, save_name="er")
    with pytest.warns(UserWarning, match="Merging into the saved analysis"):
        ER.event_related(v, er2)
    text = headless_ui.warnings[-1]
    assert "no mrpytoolsStatistics record" in text and "'corrected', version 2" in text
    # MATLAB's statistics merged into an analysis MATLAB made: computed alike, nothing said
    n = len(headless_ui.warnings)
    mat["er"] = a
    matfile.savemat(er_path, mat)
    ER.event_related(v, er2.copy(deep=False), matlab=True)
    assert len(headless_ui.warnings) == n


def test_recompute_hands_the_runner_on(ses, monkeypatch):
    v = ses.v
    GA.glm_analysis(v, _params(v), save=False)
    calls = []
    monkeypatch.setattr(GA, "glm_analysis", lambda v, p, **k: calls.append(k) or "job")
    out = R.recompute_analysis(v, runner="the runner")
    assert out.result == "job" and calls == [{"runner": "the runner", "save": True,
                                              "matlab": False}]


def test_recompute_of_an_eranal_makes_a_glm_v2_analysis(ses):
    """GLM_v2's recomputeAnalysisCallback maps eventRelatedGUI to glmAnalysisGUI / glmAnalysis:
    the erAnal's params become an hrfDeconvolution GLM (convertOldGlmParams), named as the
    erAnal (Recompute starts from the analysis' own name; MATLAB's glmAnalysisGUI takes the
    current analysis' name, the same one from the menu) -- it replaces it, as in MATLAB with
    GLM_v2."""
    v = ses.v
    er = ER.default_eventrelated_params(v, "Raw", scan_list=[1, 2], hdrlen=6.0, save_name="er")
    ER.event_related(v, er, save=False)
    assert view_get(v, "analysisType") == "erAnal"
    assert R.recompute_type_of(view_get(v, "analysis")).name == "glmAnalysis"
    assert R.analysis_type_of(view_get(v, "analysis")).name == "eventRelated"
    out = R.recompute_analysis(v)
    assert out.analysis_type.name == "glmAnalysis"
    a = view_get(v, "analysis")
    assert (a.name, a.type, a.function, a.guiFunction) == \
        ("er", "deconvAnal", "glmAnalysis", "glmAnalysisGUI")
    assert view_get(v, "numberofAnalyses") == 1 and R.check_analysis_struct(a) == []
    assert a.params.hrfModel == "hrfDeconvolution"


@pytest.mark.parametrize("matlab", [False, True])
def test_recompute_of_an_eranal_keeps_the_model_it_records(cses, matlab):
    """An erAnal of the concatenation (concatTSeries' defaults: detrended) computed with the
    port's model -- detrended like the data -- or with MATLAB's (``matlab=True``) records which
    (params.mrpytoolsStatistics, docs/differences.md "The model detrended like the data");
    GLM_v2's Recompute, which makes it an hrfDeconvolution GLM, reads the record: its design is
    the erAnal's own (makescm's and makeDesignMatrix's deconvolution designs agree), detrended
    exactly when the erAnal's was, and the record is kept."""
    v = cses.v
    record = "matlab" if matlab else "corrected"
    er = ER.default_eventrelated_params(v, "Concatenation", scan_list=[1], hdrlen=6.0,
                                        save_name="er")
    ER.event_related(v, er, save=False, matlab=matlab)
    a = view_get(v, "analysis")
    assert a.params.mrpytoolsStatistics == record
    er_scm = np.asarray(a.d[0, 0].scm)
    other = ER.default_eventrelated_params(v, "Concatenation", scan_list=[1], hdrlen=6.0,
                                           save_name="other")
    ER.event_related(v, other, save=False, matlab=not matlab)
    assert np.abs(np.asarray(view_get(v, "analysis").d[0, 0].scm) - er_scm).max() > 1e-4
    view_set(v, "deleteAnalysis", view_get(v, "analysisNum", "other"))
    view_set(v, "curAnalysis", view_get(v, "analysisNum", "er"))
    out = R.recompute_analysis(v)                           # (saves, into the tmp session)
    assert out.analysis_type.name == "glmAnalysis"
    b = view_get(v, "analysis")
    assert b.type == "deconvAnal" and b.params.mrpytoolsStatistics == record
    assert GA.is_matlab_statistics(b.params) is matlab
    # (GLM_v2's deconvolution takes its dialog's 25 s, 17 lags per EV: the erAnal's 4 lags are
    # its first 4 columns of each EV, each lag's column made on its own)
    scm = np.asarray(b.d[0, 0].scm)
    assert scm.shape[1] == 2 * 17
    np.testing.assert_allclose(scm[:, [0, 1, 2, 3, 17, 18, 19, 20]], er_scm, rtol=0, atol=1e-12)


def test_an_eventrelatedglm_analysis_recomputed_is_not_merged_into_its_file(ses, monkeypatch,
                                                                            headless_ui):
    """GLM_v2 recomputes eventRelatedGlm's r2-only 'glmAnal' (name and type 'glmAnal' when no
    test is asked for, glmAnalysisGUI.m:40): saved, it would merge into eventRelatedGlm's file
    -- MATLAB merges by type and group (saveAnalysis.m:78), so its scans of the other model stay
    there under function glmAnalysis. FIX: Merge failed, the file unchanged, the GLM_v2 analysis
    installed unsaved; fix_function_mismatch=False shows MATLAB's mixed file."""
    from mrpytools.analysis.glm import event_related_glm
    from mrpytools.analysis.glmv2 import dialogs as D
    from mrpytools.edit import filesave as FS
    v = ses.v
    event_related_glm(v, default_params=True, verbose=False)        # (saved, into tmp)
    old = view_get(v, "analysis")
    assert (old.name, old.type, old.function) == ("glmAnal", "glmAnal", "eventRelatedGlm")
    path = os.path.join(ses.root, "Raw", "glmAnal", "glmAnal.mat")
    before = open(path, "rb").read()
    real_gui = D.glm_analysis_gui

    def no_tests_scan_1(*a, **k):                    # (the user asks for no test, scan 1)
        p = real_gui(*a, **k)
        p.computeTtests, p.scanNum = 0.0, 1.0
        return p
    monkeypatch.setattr(D, "glm_analysis_gui", no_tests_scan_1)
    mlr.warn = headless_ui.warn
    with pytest.warns(UserWarning, match="Merge failed"):
        out = R.recompute_analysis(v)
    a = view_get(v, "analysis")
    assert out.analysis_type.name == "glmAnalysis" and view_get(v, "numberofAnalyses") == 1
    assert (a.name, a.type, a.function) == ("glmAnal", "glmAnal", "glmAnalysis")
    assert open(path, "rb").read() == before                        # not merged
    assert headless_ui.warnings[-1].startswith("(saveAnalysis) Merge failed: glmAnal.mat")
    assert "made by eventRelatedGlm" in headless_ui.warnings[-1] and \
        "made by glmAnalysis" in headless_ui.warnings[-1]
    # MATLAB's merge: scan 1 GLM_v2's, scan 2 still eventRelatedGlm's d, under glmAnalysis
    assert FS.save_analysis(v, method="Merge", fix_function_mismatch=False) == path
    mixed = matfile.loadmat(path)["glmAnal"]
    assert mixed.function == "glmAnalysis"
    assert "nHrfComponents" in mixed.d[0, 0] and "nHrfComponents" not in mixed.d[0, 1]


def test_recompute_of_a_cancelled_dialog(ses, monkeypatch, headless_ui):
    v = ses.v
    GA.glm_analysis(v, _params(v), save=False)
    from mrpytools.analysis.glmv2 import dialogs as D
    monkeypatch.setattr(D, "glm_analysis_gui", lambda *a, **k: None)
    mlr.disp = headless_ui.disp
    out = R.recompute_analysis(v)
    assert out.result is None and headless_ui.messages[-1] == "(glmAnalysis) Analysis cancelled"


def test_recompute_keeps_the_analysis_own_name(ses):
    """View/Modify Params & Recompute starts the dialogs from the analysis' own name
    (recompute_glm_analysis passes it; MATLAB's glmAnalysisGUI takes the view's current
    analysis' name -- from the menu, the one recomputed): a script recomputing an analysis that
    is not the current one keeps its name, also when its params hold another saveName or none;
    an analysis recording MATLAB's statistics gets MATLAB's rule (the current analysis' name)."""
    v = ses.v
    for name in ("first", "second"):
        p = _params(v, scans=[1])
        p.saveName = name
        GA.glm_analysis(v, p, save=False)
    assert view_get(v, "analysisName") == "second"
    first = copy.deepcopy(view_get(v, "analysis", view_get(v, "analysisNum", "first")))
    assert GA.recompute_glm_analysis(v, first, save=False).saveName == "first"
    assert view_get(v, "analysisNames") == ["first", "second"]
    first.params.saveName = "stale"
    assert GA.recompute_glm_analysis(v, first, save=False).saveName == "first"
    first.params.rmfield("saveName")
    assert GA.recompute_glm_analysis(v, first, save=False).saveName == "first"
    # MATLAB's statistics recorded: MATLAB's rule (the current analysis' name)
    p = _params(v, scans=[1])
    p.saveName = "third"
    GA.glm_analysis(v, p, save=False, matlab=True)
    third = copy.deepcopy(view_get(v, "analysis"))
    view_set(v, "curAnalysis", view_get(v, "analysisNum", "second"))
    assert GA.recompute_glm_analysis(v, third, save=False).saveName == "second"
    view_set(v, "curAnalysis", view_get(v, "analysisNum", "third"))
    assert GA.recompute_glm_analysis(v, third, save=False).saveName == "third"


# ============================================================================== registration
def test_the_registration_and_the_menu_entries():
    at = R.analysis_type("glmAnalysis")
    assert at.types == ("glmAnalStats", "glmAnal", "deconvAnal")
    assert (at.label, at.title, at.gui_function, at.default_interrogator, at.background) == \
        ("GLM analysis (v2)", "GLM analysis (v2)", "glmAnalysisGUI", "glmPlot", True)
    assert at.recomputes == ("eventRelatedGUI", "eventRelatedGlmGUI")
    assert R.resolve(at.run) is GA.glm_analysis
    assert R.resolve(at.recompute) is GA.recompute_glm_analysis
    for stage in ("prepare", "compute", "install"):
        assert R.resolve(getattr(at, stage)) is getattr(GA, f"{stage}_glm_analysis")
    assert R.INTERROGATORS.ref("glmPlot") == "mrpytools.plot.glmplot:glm_plot"
    # both GLM items, enabled, next to each other (GLM_v2 relabels mrLoadRet's in MATLAB)
    rows = R.menu_outline(R.menu_description())
    assert (0, "item", "GLM Analysis", True, "") in rows
    i = rows.index((0, "item", "GLM Analysis", True, ""))
    assert rows[i + 1] == (0, "item", "GLM analysis (v2)", True, "")
    assert R.entry_by_path("/Analysis/GLM analysis (v2)") is at
    assert R.entry_by_path("/Analysis/GLM Analysis").name == "eventRelatedGlm"
    # 'glmAnal' is shared with eventRelatedGlm: the guiFunction tells them apart
    assert R.analysis_by_type("glmAnal").name == "eventRelatedGlm"
    assert R.analysis_type_of(MatStruct(type="glmAnal", guiFunction="glmAnalysisGUI")) is at
    for gui in ("eventRelatedGUI", "eventRelatedGlmGUI", "glmAnalysisGUI"):
        assert R.recompute_type_of(MatStruct(type="x", guiFunction=gui)) is at
    assert R.recompute_type_of(MatStruct(type="corAnal", guiFunction="corAnalGUI")).name == \
        "corAnal"
    assert _registry_problems() == []


def test_recomputes_is_one_registration_per_gui_function():
    with pytest.raises(ValueError, match="already taken over by 'glmAnalysis'"):
        R.register_analysis(R.AnalysisType(name="x", type="x", label="X", run="m:f",
                                           recomputes=("eventRelatedGUI",)))
    with pytest.raises(ValueError, match="its own guiFunction"):
        R.AnalysisType(name="x", type="x", label="X", run="m:f", gui_function="xGUI",
                       recomputes=("xGUI",))
    with pytest.raises(ValueError, match="guiFunction names"):
        R.AnalysisType(name="x", type="x", label="X", run="m:f", recomputes=("not a name",))
