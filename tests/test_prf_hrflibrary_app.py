"""The port's own HRF option 'GLMsingle library' on the application side of pRF (v2): pRFGUI's
row hrfType (analysis/prf/gui.py), the driver -- the worker processes, d.hrfIndex and
d.hrfLibrary, the overlay hrfIndex, the refusals, the save note, Continue (analysis/prf/driver.py)
-- and saveAnalysis' Merge (merge.py), pRFPlot (plot/prfplot.py) -- on the mini session cut from
the 7T retinotopy session (test_prf_driver.py make_mini_session: 12 voxels of Raw scan 1 in
tmp_path; the real session is only read). The fitting core (hrflibrary.py, fit.py) has its own
tests (test_prf_hrflibrary.py). With the canonical HRF everything stays as it was: with the
source before the library given in MRPY_PRF_SOURCE_BEFORE,
test_differential_canonical_against_the_source_before runs the old driver and pRFPlot in another
process on the same session and compares everything (and test_prf_elliptical_app.py's
differential test its seventeen runs)."""

import os
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import hrflibrary as HL
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, as_list, loadmat
from test_prf_driver import (_add_roi, _assert_same_struct, _continue_params, _spy_spawn,
                             _timeless, grid_session, make_mini_session, quick_params)
from test_prf_elliptical_app import _assert_same, without_record

LIB = "GLMsingle library"
LM = "levenberg-marquardt"
ELL = "gaussian-elliptical"
#: the overlays of a library analysis of a model without overlays of its own, in order
NAMES = ["r2", "polarAngle", "eccentricity", "rfHalfWidth", "hrfIndex"]
#: ... of 'gaussian-elliptical' (4 + 3 + 1)
ELL_NAMES = ["r2", "polarAngle", "eccentricity", "rfHalfWidth", "sigmaRatio", "theta",
             "radialDeviation", "hrfIndex"]
SAVE_NOTE = D.LIBRARY_SAVE_NOTE % "(pRF)"
#: the mini session's scan (make_mini_session's box)
DIMS = (3, 2, 2)
FOUR = [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]]


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def _overlays(a) -> dict:
    return {o.name: np.asarray(o.data[0, 0], dtype=float) for o in as_list(a.overlays)}


def _run(v, params, n_workers=1, save=False):
    """pRF on the view: (d, the view's analysis, messages said, warnings)."""
    said, warns = [], []
    mlr.disp, mlr.warn = said.append, warns.append
    try:
        d = D.pRF(v, params, n_workers=n_workers, save=save)
    finally:
        del mlr.disp, mlr.warn
    return d, view_get(v, "analysis"), said, warns


def _lin(d):
    return [int(i) for i in np.ravel(d.linearCoords).astype(int) - 1]


def _voxel_of(d, k):
    lin = _lin(d)[k]
    return lin % DIMS[0] + 1, (lin // DIMS[0]) % DIMS[1] + 1, lin // (DIMS[0] * DIMS[1]) + 1


def _assert_hrf_index(a, d):
    """d.hrfIndex: one per voxel of d, a whole number from 1 to 20 at every voxel with a fit;
    the hrfIndex overlay equals it at every voxel of d and is NaN at every other voxel."""
    hrf = np.asarray(d.hrfIndex, dtype=float)
    assert hrf.shape == (1, len(_lin(d)))
    ok = np.isfinite(hrf.ravel())
    assert ok.any()
    assert np.all((hrf.ravel()[ok] >= 1) & (hrf.ravel()[ok] <= HL.LIBRARY_SIZE))
    assert np.all(hrf.ravel()[ok] == np.round(hrf.ravel()[ok]))
    # (no fit, no HRF: the voxels whose params are NaN)
    assert np.array_equal(~ok, np.all(np.isnan(np.asarray(d.params, dtype=float)), axis=0))
    flat = _overlays(a)["hrfIndex"].ravel(order="F")
    np.testing.assert_array_equal(flat[_lin(d)], hrf.ravel())
    rest = np.ones(flat.size, bool)
    rest[_lin(d)] = False
    assert np.all(np.isnan(flat[rest]))


def _assert_hrf_library(d):
    """d.hrfLibrary reproduces the kernels: GLMsingle's getcanonicalhrflibrary with duration and
    TR the stimulus' time step (pRFFit's stimDeltaT), its file's SHA-256 -- hrflibrary's
    prf_library at that step, bit for bit."""
    rec = d.hrfLibrary
    assert list(rec.keys()) == ["source", "sha256", "duration", "tr", "time", "hrfs"]
    dt = M.median(np.diff(np.ravel(np.asarray(d.stimT, dtype=float))))
    assert rec.source == "GLMsingle getcanonicalhrflibrary" and rec.sha256 == HL.TSV_SHA256
    assert rec.duration == rec.tr == dt and 1.4 < dt < 1.6
    np.testing.assert_array_equal(rec.hrfs, HL.prf_library(dt))
    np.testing.assert_array_equal(rec.hrfs, HL.getcanonicalhrflibrary(rec.duration, rec.tr))
    np.testing.assert_array_equal(rec.time, HL.library_time(dt).reshape(1, -1))
    assert rec.hrfs.shape == (HL.LIBRARY_SIZE, rec.time.size)


# ----------------------------------------------------------------------------------------------
# pRFGUI
# ----------------------------------------------------------------------------------------------
def test_hrf_type_row(tmp_path, prf_session_dir, monkeypatch):
    """pRFGUI's port-only row hrfType: a popup of 'canonical' (the default) and 'GLMsingle
    library' in pRFFit's rows, just before the HDR's timelag (after dispStimScan with a view,
    after timeShiftStimulus without); its help (no '=': the reference test compares the
    'key=value' options) names GLMsingle (Prince et al. 2022) and the Natural Scenes Dataset
    (Allen et al. 2022), the choice per voxel by the prefit and a re-check, the HDR rows it
    leaves unused, gaussian-hdr. Chosen in the dialog it reaches params.pRFFit (with MATLAB's
    rows: it is kept with the analysis, unlike numWorkers); pRFFitParamsOnly (the interrogator's
    dialog) has it; the read-only display shows it in its place -- 'canonical' for params without
    the field, as MATLAB makes them."""
    assert G.HRF_TYPES == ["canonical", "GLMsingle library"] == list(HL.HRF_TYPES)
    # (2026-12-04: mrPyTools' nestedStart too, after quickPrefit -- tests/test_prf_nested_start.py;
    # 2026-12-16: crossvalFolds and crossvalFullFit after crossval -- tests/test_prf_cv_app.py)
    assert G.PORT_ONLY_FIT_ROWS == ("nestedStart", "hrfType", "crossvalFolds",
                                    "crossvalFullFit") and G.PORT_ONLY_ROWS == ("numWorkers",)
    row = G.hrf_type_row()
    assert row == ["hrfType", G.HRF_TYPES, G.HRF_TYPE_HELP] and "=" not in row[2]
    for words in ("mrPyTools' own", "Prince et al. 2022", "Natural Scenes Dataset",
                  "Allen et al. 2022", "20 HRFs", "prefit", "checked again after the fit",
                  "hrfIndex", "timelag, tau, exponent, diffOfGamma", "unused", "gaussian-hdr",
                  "MATLAB's pRFPlot and Continue", "GLMsingle's order",
                  "peak 3.4 to 6.5 s after its onset with frames of 1.5 s"):
        assert words in G.HRF_TYPE_HELP, words
    # (the peaks of the kernels the fit uses, each HRF's response to one stimulus frame: at
    # 1.5 s -- and at the 7T session's 1.49997 s -- 3.4 to 6.5 s, non-decreasing in hrfIndex)
    for dt in (1.5, 1.49997):
        peaks = HL._conv2_ones(HL.base_library(), HL._boxcar(dt)).argmax(axis=1) * 0.1
        assert peaks[0] == pytest.approx(3.4) and peaks[-1] == pytest.approx(6.5)
        assert np.all(np.diff(peaks) >= 0)
    names = [r[0] for r in G.fit_params_info(None)]
    assert names.index("hrfType") == names.index("timelag") - 1 == \
        names.index("timeShiftStimulus") + 1
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    names = [r[0] for r in G.fit_params_info(v)]
    assert names == list(G.FIT_PARAM_NAMES)
    assert names.index("hrfType") == names.index("timelag") - 1 == names.index("dispStimScan") + 1
    assert G.MATLAB_FIT_PARAM_NAMES == tuple(n for n in names
                                             if n not in ("nestedStart", "hrfType",
                                                          "crossvalFolds", "crossvalFullFit"))
    p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
    assert p.pRFFit.hrfType == "canonical" and "hrfType" not in p
    keys = list(p.pRFFit.keys())
    assert keys.index("hrfType") == keys.index("timelag") - 1
    shown = [(r[0], r[1]) for r in G.disp_params_info(p)]
    names = [n for n, _ in shown]
    assert ("hrfType", "canonical") in shown and names.index("hrfType") == \
        names.index("timelag") - 1
    # params without hrfType (MATLAB's analyses): shown as 'canonical' before timelag
    old = p.copy(deep=False)
    old.pRFFit = p.pRFFit.copy(deep=False)
    old.pRFFit.rmfield("hrfType")
    shown_old = [(r[0], r[1]) for r in G.disp_params_info(old)]
    assert shown_old == shown
    asked = []

    def dialog(title, info, defaults=None, **kw):
        asked.append([r[0] for r in info])
        return {"hrfType": LIB, "algorithm": LM}

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    p = G.pRFGUI(v=v)
    assert p.pRFFit.hrfType == LIB and p.pRFFit.algorithm == LM
    assert "hrfType" in [r[0] for r in G.disp_params_info(p)]
    f = G.pRFGUI(v=v, pRFFitParamsOnly=1)
    assert f.hrfType == LIB and "hrfType" in asked[-1] and "groupName" not in asked[-1]


# ----------------------------------------------------------------------------------------------
# the overlay
# ----------------------------------------------------------------------------------------------
def test_overlay_spec():
    """A library analysis' fifth overlay hrfIndex, after the model's own (an elliptical one
    has 4 + 3 + 1): range and clip [1 20], MATLAB's summer(256) -- a sequential map no other pRF
    overlay uses --, colormapType 'normal', the four's fields (interrogator pRFPlot, merge
    function pRFMergeParams). The canonical HRF adds none."""
    ovs = D.prf_overlays("Raw", 2, "03-Dec-2026 12:00:00", extra=("hrfIndex",))
    assert [o.name for o in ovs] == NAMES
    o = ovs[4]
    assert list(o.keys()) == list(ovs[0].keys())
    assert o.interrogator == "pRFPlot" and o.mergeFunction == "pRFMergeParams"
    assert o.function == "pRF" and o.reconcileFunction == "defaultReconcileParams"
    assert np.array_equal(o.range, [[1.0, 20.0]]) and np.array_equal(o.clip, [[1.0, 20.0]])
    assert o.colormapType == "normal" and o.colormap.shape == (256, 3)
    r = np.arange(256) / 255
    np.testing.assert_array_equal(o.colormap, np.column_stack([r, 0.5 + r / 2,
                                                               np.full(256, 0.4)]))
    for other in ovs[:4]:
        assert not np.array_equal(other.colormap, o.colormap)
    assert D.HRF_INDEX_OVERLAY == "hrfIndex" and D.HRF_INDEX_SPEC[:2] == ((1.0, 20.0),
                                                                          (1.0, 20.0))
    for name in M.MODEL_FILES.values():
        model = M.model_by_name(name)
        assert D.overlay_names(model) == D.overlay_names(model, "canonical") == \
            D.OVERLAY_NAMES + tuple(model.extra_overlays)
        assert D.overlay_names(model, LIB) == D.overlay_names(model) + ("hrfIndex",)
    assert D.overlay_names("pRF_elliptical", LIB) == tuple(ELL_NAMES)
    assert D.overlay_names("pRF_gaussian", LIB) == tuple(NAMES)


# ----------------------------------------------------------------------------------------------
# the driver
# ----------------------------------------------------------------------------------------------
def test_library_analysis_and_workers(tmp_path, prf_session_dir, monkeypatch):
    """pRF with hrfType 'GLMsingle library' ('gaussian', levenberg-marquardt, the quick prefit)
    on the mini session's 12 voxels: five overlays in order -- pRF.m's four, then hrfIndex --,
    agreeing with the registration; d as for the canonical HRF plus hrfIndex (each voxel's HRF,
    1 to 20, equal to the overlay at every voxel) and hrfLibrary (the kernels, as
    hrflibrary.prf_library gives them at the stimulus' time step); the canonical model is the
    first voxel's kernel at the frame period; the voxels' HRFs differ. Two worker processes --
    which get the option with fitTypeParams and memory-map the joint prefit -- give exactly
    what one gives: d, every overlay, every message and warning (none: not saved)."""
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins.registry import check_analysis_struct
    pRFv2.register()
    spawned = _spy_spawn(monkeypatch)
    runs = []
    for nw in (1, 2):
        v = make_mini_session(str(tmp_path / f"s{nw}"), prf_session_dir, scans=(1,))
        runs.append(_run(v, quick_params(v, [1], algorithm=LM, hrfType=LIB), n_workers=nw))
        frame_period = float(np.ravel(view_get(v, "framePeriod", 1))[0])
        close_session()
        S.clear_stim_cache()
    assert spawned == [2]
    d, a, said, warns = runs[0]
    assert check_analysis_struct(a) == []
    assert [o.name for o in as_list(a.overlays)] == NAMES
    assert a.params.pRFFit.hrfType == LIB
    assert list(d.keys()) == ["ver", "linearCoords", "params", "stim", "stimX", "stimY",
                              "stimT", "concatInfo", "paramsInfo", "r", "canonicalModel",
                              "hrfIndex", "hrfLibrary", "mrpytoolsProvenance", "r2"]
    assert d.params.shape == (3, 12)
    _assert_hrf_index(a, d)
    _assert_hrf_library(d)
    assert np.unique(d.hrfIndex).size > 3                   # (each voxel's own HRF)
    np.testing.assert_array_equal(d.r2, _overlays(a)["r2"])
    hw = _overlays(a)["rfHalfWidth"].ravel(order="F")[_lin(d)]
    np.testing.assert_array_equal(hw, d.params[2])
    # the canonical model: getModelResponse of the first voxel (valid) with its HRF -- its
    # response function at the stimulus' time step (1.49997 s) sampled at the frame period
    dt = M.median(np.diff(np.ravel(np.asarray(d.stimT, dtype=float))))
    kernel = HL.library_hrf(dt, int(d.hrfIndex[0, 0]), frame_period)
    _assert_same_struct(d.canonicalModel, kernel)
    assert warns == []
    assert any(s.startswith("(pRF) Computing gaussian fits using levenberg-marquardt")
               for s in said)
    d2, a2, said2, warns2 = runs[1]
    for f in ("params", "r", "linearCoords", "r2", "hrfIndex"):
        np.testing.assert_array_equal(d[f], d2[f], err_msg=f)
    _assert_same_struct(d.canonicalModel, d2.canonicalModel)
    _assert_same_struct(d.hrfLibrary, d2.hrfLibrary)
    for o1, o2 in zip(as_list(a.overlays), as_list(a2.overlays)):
        assert o1.name == o2.name
        np.testing.assert_array_equal(o1.data[0, 0], o2.data[0, 0], err_msg=o1.name)
    assert _timeless(said) == _timeless(said2) and warns == warns2


def test_elliptical_library_analysis(tmp_path, prf_session_dir):
    """'gaussian-elliptical' with the library (levenberg-marquardt, 4 voxels): eight overlays --
    the four, the model's three, then hrfIndex --, d.hrfIndex equal to the overlay; the run says
    the model's noise warning and no save note (not saved)."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", FOUR)
    params = quick_params(v, [1], rfType=ELL, algorithm=LM, hrfType=LIB)
    params.restrict = "ROI: four"
    d, a, _said, warns = _run(v, params)
    assert [o.name for o in as_list(a.overlays)] == ELL_NAMES
    assert d.params.shape == (5, 4)
    _assert_hrf_index(a, d)
    _assert_hrf_library(d)
    assert warns == [D.ELLIPTICAL_NOISE_WARNING % "(pRF)"]


#: the canonical search's own lines (pRF.m's), in which canonIdx shows
_SEARCH = ("(pRF) Attempting to obtain canonical", "(pRF) Using valid voxel",
           "(pRF) Current voxel invalid", "(pRF) Valid voxel found")


def _searched(tmp_path, monkeypatch, name, hrf, nan_voxels, matlab):
    """pRF on grid_session's 12 voxels (blocks of 5: monkeypatched by the caller) with
    ``nan_voxels`` holding a NaN: (d, canonIdx after each block, the voxels the canonical search
    read alone from the file, its lines, every message, the warnings)."""
    v, said, warns = grid_session(tmp_path / name, monkeypatch, nan_voxels=nan_voxels)
    params = quick_params(v, [1], verbose=1.0, algorithm=LM, hrfType=hrf)
    states, reads = [], []
    real_canonical, real_read = D._canonical, D.read_voxels

    def canonical(*a, **k):
        out = real_canonical(*a, **k)
        states.append(a[2]["canonIdx"])
        return out

    def read(path, x, y, z):
        if len(x) == 1:                     # (the canonical search's; a block reads several)
            reads.append((int(x[0]), int(y[0]), int(z[0])))
        return real_read(path, x, y, z)

    try:
        with monkeypatch.context() as m:
            m.setattr(D, "_canonical", canonical)
            m.setattr(D, "read_voxels", read)
            d = D.pRF(v, params, n_workers=1, save=False, matlab=matlab)
    finally:
        del mlr.disp                        # (grid_session's; its mlr.warn is monkeypatched)
        close_session()
        S.clear_stim_cache()
    lines = [s.strip() for s in said if s.strip().startswith(_SEARCH)]
    return d, states, reads, lines, list(said), list(warns)


def _kernel_at_frame_period(d, voxel):
    """The library kernel of the voxel (0-based in d's order) as canonicalModel keeps it: its
    response function at the stimulus' time step, sampled at the frame period (1.5 s here)."""
    dt = M.median(np.diff(np.ravel(np.asarray(d.stimT, dtype=float))))
    return HL.library_hrf(dt, int(d.hrfIndex[0, voxel]), 1.5)


@pytest.mark.parametrize("matlab", [False, True])
def test_canonical_search_with_the_library(tmp_path, monkeypatch, matlab):
    """The canonical model after each block with the library (driver._canonical): a voxel
    without a finite hrfIndex -- no fit (a NaN in its time series), or not fitted yet -- gives
    none, without a pRFFit call or a message, and the search stops at the first voxel not fitted
    yet. On grid_session's 12 voxels in blocks of 5, matlab off and on (MATLAB's first-voxel
    params and its canonIdx one past the voxel found):
    (a) the first block's first and third voxels (loadROITSeries' order) with a NaN: canonIdx
    after each block, and every line of the search, as a canonical run's -- the first fitted
    voxel found --; no 'failed' message, no warning; d.canonicalModel the kernel of the voxel
    canonIdx names (before, matlab=True stopped the run: MATLAB's unguarded loop called pRFFit
    with the first voxel's missing hrfIndex);
    (b) every voxel of the first block with a NaN: the search after it stops at the second
    block's first voxel -- nothing read from the file for a voxel not fitted yet, no 'failed'
    message, no warning --, which the next block's search uses: d.canonicalModel the first
    fitted voxel's kernel, canonIdx on it (before: every later voxel read and said 'failed',
    canonIdx run to the end, a warning, d.canonicalModel the last block's)."""
    monkeypatch.setattr(D, "BLOCK_SIZE", 5)
    first = [(1, 1, 1), (2, 1, 1)]                  # (sorted: the block's first and third)
    can = _searched(tmp_path, monkeypatch, "can", "canonical", first, matlab)
    lib = _searched(tmp_path, monkeypatch, "lib", LIB, first, matlab)
    d, states, _reads, lines, said, warns = lib
    assert states == can[1] and lines == can[3]
    assert states == ([3, 5, 5] if matlab else [2, 2, 2])
    assert any("Valid voxel found" in s for s in lines)
    assert not any("canonical model of voxel" in s for s in said)
    assert warns == [] and can[5] == []
    assert np.isnan(d.hrfIndex[0, 0]) and np.isnan(d.hrfIndex[0, 2])
    _assert_same_struct(d.canonicalModel, _kernel_at_frame_period(d, states[-1] - 1))
    # (b) the first block without a fit
    block = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (1, 2, 1), (2, 2, 1)]
    d, states, reads, lines, said, warns = _searched(tmp_path, monkeypatch, "lib5", LIB, block,
                                                     matlab)
    fitted = np.flatnonzero(np.isfinite(d.hrfIndex.ravel()))
    assert fitted[0] == 5 and states == [6, 6, 6]
    assert not any("canonical model of voxel" in s for s in said) and warns == []
    assert lines[0].startswith("(pRF) Attempting to obtain canonical from voxel [1 1 1]")
    assert lines[1].startswith("(pRF) Current voxel invalid [1 1 1]")
    x, y, z = _voxel_of(d, 5)
    assert lines[2:] == ["(pRF) Attempting to obtain canonical from voxel [%i %i %i]." % (x, y, z),
                         "(pRF) Using valid voxel: [%i %i %i]." % (x, y, z)] * 2
    # (read alone from the file: only the voxel found, after the third block -- outside it)
    assert reads == [(x, y, z)]
    _assert_same_struct(d.canonicalModel, _kernel_at_frame_period(d, 5))


def test_saved_and_continued(tmp_path, prf_session_dir):
    """A first library run on a ROI saves pRF.mat (in the copy) with the five overlays, its d's
    hrfIndex and hrfLibrary and the params' hrfType; Continue on the other voxels (pRFGUI's: the
    analysis' params, restrict None, the voxels computed; two worker processes) fits them with
    the library too and saveAnalysis' Merge joins them: the merged d's hrfIndex follows its
    linearCoords as params and r do -- the new voxels', then the file's --, the merged hrfIndex
    overlay holds every voxel's (the new run's where it has one, the file's elsewhere) and equals
    the merged d.hrfIndex; the file holds the merged analysis. Each run says the save note
    once."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", FOUR)
    params = quick_params(v, [1], algorithm=LM, hrfType=LIB)
    params.restrict = "ROI: part"
    d1, a1, _said, warns = _run(v, params, save=True)
    assert warns == [SAVE_NOTE] and d1.params.shape == (3, 4)
    path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
    saved = loadmat(path)["pRF"]
    assert [o.name for o in as_list(saved.overlays)] == NAMES
    old = _overlays(a1)
    for name, data in _overlays(saved).items():
        np.testing.assert_array_equal(data, old[name], err_msg=name)
    sd = saved.d[0, 0]
    np.testing.assert_array_equal(sd.hrfIndex, d1.hrfIndex)
    _assert_same_struct(sd.hrfLibrary, d1.hrfLibrary)
    assert saved.params.pRFFit.hrfType == LIB
    # Continue: prepare, compute, install (to see the new run's values before the merge)
    warns = []
    mlr.warn = warns.append
    job = D.prepare_prf(v, _continue_params(v), n_workers=2)
    assert warns == [SAVE_NOTE] and job.scans[0].x.size == 8
    result = D.compute_prf(job, lambda f=None, t=None: None, lambda: False)
    sres = result.scans[1]
    assert sorted(sres["vals"]) == sorted(NAMES)
    d2 = D.install_prf(v, result)
    assert d2.params.shape == (3, 8)
    np.testing.assert_array_equal(d2.hrfIndex.ravel(), sres["vals"]["hrfIndex"])
    merged = view_get(v, "analysis")
    assert [o.name for o in as_list(merged.overlays)] == NAMES
    md = merged.d[0, 0]
    assert sorted(_lin(md)) == list(range(12)) and md.params.shape == (3, 12)
    # (d.hrfIndex joined as params: the new voxels', then the file's voxels the new run did not
    # compute, each with its own HRF)
    by_voxel = dict(zip(_lin(d2), d2.hrfIndex.ravel()))
    by_voxel.update(dict(zip(_lin(d1), d1.hrfIndex.ravel())))
    assert _lin(md) == _lin(d2) + sorted(_lin(d1))
    np.testing.assert_array_equal(md.hrfIndex.ravel(), [by_voxel[i] for i in _lin(md)])
    np.testing.assert_array_equal(md.params[:, :8], d2.params)
    _assert_same_struct(md.hrfLibrary, d2.hrfLibrary)
    _assert_hrf_index(merged, md)
    xi, yi, zi = (sres[c].astype(int) - 1 for c in ("x", "y", "z"))
    new = np.full(DIMS, np.nan)
    new[xi, yi, zi] = sres["vals"]["hrfIndex"]
    got = _overlays(merged)["hrfIndex"]
    np.testing.assert_array_equal(got, np.where(np.isnan(new), old["hrfIndex"], new))
    saved = loadmat(path)["pRF"]
    np.testing.assert_array_equal(saved.d[0, 0].hrfIndex, md.hrfIndex)
    np.testing.assert_array_equal(_overlays(saved)["hrfIndex"], got)


def _spy_stim(monkeypatch):
    """Record the stimulus' preparations (stimulus.get_stim, which prepare calls per scan)."""
    calls = []
    real = S.get_stim

    def get_stim(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(S, "get_stim", get_stim)
    return calls


def test_one_analysis_one_hrf_setting(tmp_path, prf_session_dir, monkeypatch):
    """A library analysis continued with hrfType 'canonical', or a canonical one with the
    library, is refused before anything is prepared or computed (no stimulus drawn), saying why;
    the file unchanged. An analysis without hrfType (as MATLAB makes them) is a canonical one:
    continued with no hrfType or 'canonical' it runs, with the library it is refused. The view's
    analysis and its file holding different HRF settings: refused. saveAnalysis' Merge of a
    library analysis into a file holding a canonical one refuses (pRFMergeParams' HRFMismatch,
    said), the file unchanged."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    warns = []
    mlr.warn = warns.append
    stims = _spy_stim(monkeypatch)

    def first(name, **fit):
        p = quick_params(v, [1], prefitOnly=1.0, **fit)
        p.restrict = "ROI: part"
        p.saveName = name
        if fit.get("hrfType") is None:
            p.pRFFit.rmfield("hrfType")
        assert D.pRF(v, p, n_workers=1) is not None
        return os.path.join(root, "Raw", "pRFAnal", name + ".mat")

    def refused(hrf):
        cont = _continue_params(v)
        cont.pRFFit = cont.pRFFit.copy(deep=False)
        cont.pRFFit.hrfType = hrf
        warns.clear()
        stims.clear()
        assert D.pRF(v, cont, n_workers=1) is None
        assert stims == [] and len(warns) == 1
        return warns[0]

    lib_path = first("pRFlib", hrfType=LIB)
    before = open(lib_path, "rb").read()
    text = refused("canonical")
    assert text == ("(pRF) Analysis 'pRFlib' cannot be continued with these settings: its voxels "
                    "were fitted with hrfType 'GLMsingle library' and these settings have "
                    "hrfType 'canonical' -- one analysis holds the fits of one HRF setting. "
                    "Nothing was computed.")
    assert open(lib_path, "rb").read() == before
    can_path = first("pRFcan", hrfType="canonical")
    can_before = open(can_path, "rb").read()
    assert "fitted with hrfType 'canonical' and these settings have hrfType 'GLMsingle " \
           "library'" in refused(LIB)
    # without hrfType: the canonical HRF
    first("pRFmat", hrfType=None)
    assert "hrfType" not in view_get(v, "analysis").params.pRFFit
    assert "fitted with hrfType 'canonical'" in refused(LIB)
    for hrf in (None, "canonical"):
        cont = _continue_params(v, restrict="ROI: part")
        cont.computedVoxels = None
        if hrf is not None:
            cont.pRFFit = cont.pRFFit.copy(deep=False)
            cont.pRFFit.hrfType = hrf
        warns.clear()
        assert D.prepare_prf(v, cont, n_workers=1, save=False) is not None and warns == []
    # the view's 'pRFcan' replaced by a library analysis of that name (not saved): the view and
    # the file disagree
    g = quick_params(v, [1], prefitOnly=1.0, hrfType=LIB)
    g.restrict = "ROI: part"
    g.saveName = "pRFcan"
    D.pRF(v, g, n_workers=1, save=False)
    cont = _continue_params(v)
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None and len(warns) == 1
    assert warns[0].startswith("(pRF) Analysis 'pRFcan' cannot be continued: its file ")
    assert "holds fits made with hrfType 'canonical', the analysis in the view holds fits made " \
           "with hrfType 'GLMsingle library'" in warns[0]
    # saveAnalysis' Merge of that library analysis into the canonical file
    warns.clear()
    assert save_analysis(v, "pRFcan", method="Merge") is None
    assert len(warns) == 1 and warns[0] == (
        "(pRFMergeParams) Not merged: the analysis in the file holds fits made with hrfType "
        "'canonical', this analysis fits made with hrfType 'GLMsingle library' -- one analysis "
        "cannot hold the fits of two HRF settings. The file is unchanged; the new analysis stays "
        "in the view (File > Analysis > Save can save it under another name).")
    assert open(can_path, "rb").read() == can_before and open(lib_path, "rb").read() == before
    assert [o.name for o in as_list(view_get(v, "analysis").overlays)] == NAMES


def test_refusals_before_anything_is_computed(tmp_path, prf_session_dir, monkeypatch):
    """rfType 'gaussian-hdr' -- which fits its own HRF -- with the library, and an hrfType that
    is neither value, are refused by prepare before the stimulus is prepared or anything
    computed (fit.check_hrf_type's text, as '(pRF) ...', 'Nothing was computed.'): pRF returns
    None and installs nothing. 'gaussian-hdr' with the canonical HRF runs."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "one", [[2, 1, 1]])
    warns = []
    mlr.warn = warns.append
    stims = _spy_stim(monkeypatch)

    def params(**fit):
        p = quick_params(v, [1], **fit)
        p.restrict = "ROI: one"
        return p

    hdr = ("(pRF) rfType 'gaussian-hdr' fits its own HRF (its timelag and tau): it cannot be "
           "combined with hrfType 'GLMsingle library' (use hrfType 'canonical', or another "
           "rfType). Nothing was computed.")
    assert hdr == "(pRF) " + (F.LIBRARY_REFUSAL % "gaussian-hdr")[len("(pRFFit) "):] + \
        ". Nothing was computed."
    for fit, want in (({"rfType": "gaussian-hdr", "hrfType": LIB}, hdr),
                      ({"hrfType": "foo"}, "(pRF) hrfType must be 'canonical' or 'GLMsingle "
                                           "library', not 'foo'. Nothing was computed.")):
        warns.clear()
        assert D.prepare_prf(v, params(**fit), n_workers=1) is None
        assert warns == [want] and stims == []
        warns.clear()
        assert D.pRF(v, params(**fit), n_workers=1) is None
        assert warns == [want] and stims == [] and view_get(v, "analysis") is None
    assert D.prepare_prf(v, params(rfType="gaussian-hdr"), n_workers=1, save=False) is not None
    assert stims == [1]


def test_the_save_note(tmp_path, prf_session_dir):
    """Said once per run, at the end of prepare (mlr.warn: the GUI's status bar and command
    window), when a run with the library saves its analysis: MATLAB's pRFPlot and Continue would
    compute the voxels with pRFv2's canonical gamma HRF, without an error; MATLAB loads the
    analysis and shows its overlays. Not without saving, not for the canonical HRF, not for the
    port's own models -- 'gaussian-elliptical' and the port's 'gaussian-DoG-CSS', whose own
    notes say that MATLAB cannot use the analysis at all --, but for MATLAB's divNorm model of
    'gaussian-DoG-CSS' (matlab=True). A whole run: once -- no worker and no install says it
    again."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "one", [[2, 1, 1]])
    warns = []
    mlr.warn = warns.append

    def prepared(save=True, matlab=False, **fit):
        warns.clear()
        p = quick_params(v, [1], **fit)
        p.restrict = "ROI: one"
        assert D.prepare_prf(v, p, save=save, n_workers=1, matlab=matlab) is not None
        return list(warns)

    # (pRFv2's divNorm -- also 'gaussian-DoG-CSS' with matlab=True -- with the library: its poles'
    # warning too, last, naming what is fitted: tests/test_prf_divnorm_neural.py)
    def poles(rf):
        why = D.hrf_undershoot(quick_params(v, [1], hrfType=LIB))
        return [D.DIVNORM_UNDERSHOOT_WARNING % ("(pRF)", D.divnorm_model_text(rf), why)]

    for rf in ("gaussian", "gaussian-css", "gaussian-diffs", "gaussian-divs", "divNorm"):
        under = poles(rf) if rf == "divNorm" else []
        assert prepared(rfType=rf, hrfType=LIB) == [SAVE_NOTE] + under, rf
        assert prepared(save=False, rfType=rf, hrfType=LIB) == under, rf
        assert prepared(rfType=rf) == [], rf
    assert prepared(hrfType=LIB, prefitOnly=1.0) == [SAVE_NOTE]
    assert prepared(rfType=ELL, hrfType=LIB) == [D.ELLIPTICAL_SAVE_NOTE % "(pRF)",
                                                 D.ELLIPTICAL_NOISE_WARNING % "(pRF)"]
    dog = M.DOG_CSS_WARNING % "(pRF)" + M.DOG_CSS_SAVE_NOTE
    assert prepared(rfType="gaussian-DoG-CSS", hrfType=LIB) == [dog]
    assert prepared(rfType="gaussian-DoG-CSS", hrfType=LIB, matlab=True) == \
        [SAVE_NOTE] + poles("gaussian-DoG-CSS")
    for words in ("hrfType 'GLMsingle library' is mrPyTools' own HRF option",
                  "MATLAB's pRFPlot (a voxel's figure)", "canonical gamma HRF",
                  "each voxel's library HRF (d.hrfIndex)", "Continue would fit the new voxels",
                  "without an error", "MATLAB loads the analysis and shows its overlays"):
        assert words in SAVE_NOTE, words
    warns.clear()
    p = quick_params(v, [1], hrfType=LIB, verbose=1.0, algorithm=LM)
    p.restrict = "ROI: one"
    d = D.pRF(v, p, n_workers=1)
    assert d.hrfIndex.shape == (1, 1) and warns == [SAVE_NOTE]


# ----------------------------------------------------------------------------------------------
# saveAnalysis' Merge (pRFMergeParams)
# ----------------------------------------------------------------------------------------------
def _d(lin, hrf=None):
    d = MatStruct()
    d.linearCoords = np.asarray(lin, dtype=float).reshape(1, -1)
    d.params = np.vstack([np.asarray(lin, dtype=float)] * 3)
    d.paramsInfo = MatStruct(paramNames=mlab.cell_row(["x", "y", "rfWidth"]))
    d.r = np.asarray(lin, dtype=float).reshape(-1, 1) / 10
    if hrf is not None:
        d.hrfIndex = np.asarray(hrf, dtype=float).reshape(1, -1)
        d.hrfLibrary = MatStruct(source="GLMsingle getcanonicalhrflibrary", n=float(len(lin)))
    return d


def _p(hrf="canonical"):
    fit = MatStruct(rfType="gaussian")
    if hrf is not None:
        fit.hrfType = hrf
    return MatStruct(scanNum=np.array([[1.0]]), tseriesFile=mlab.cell_row(["run01.nii"]),
                     pRFFit=fit)


def test_merge_params_hrf_index():
    """pRFMergeParams joins d.hrfIndex as params and r: the new voxels' (in the new d's order),
    then the old voxels the new run did not compute (sorted, MATLAB's setdiff) -- NaN for the
    voxels of a d without hrfIndex; the other fields (hrfLibrary) the new d's. Canonical d's get
    no hrfIndex. Fits of two HRF settings refuse (HRFMismatch, a ModelMismatch); params without
    hrfType are canonical ones; an analysis without fits mixes nothing."""
    old = _d([5, 2, 9], [3, 7, 11])
    new = _d([9, 1], [4, 6])
    _p_m, d_m = MG.pRFMergeParams("Raw", _p(LIB), _p(LIB), mlab.cell_row([old]),
                                  mlab.cell_row([new]))
    md = d_m[0, 0]
    assert list(np.ravel(md.linearCoords)) == [9, 1, 2, 5]
    assert list(np.ravel(md.hrfIndex)) == [4, 6, 7, 3]
    assert list(np.ravel(md.params[0])) == [9, 1, 2, 5]
    assert md.hrfLibrary.n == 2.0 and md.hrfIndex.shape == (1, 4)
    # a d without hrfIndex: NaN for its voxels
    _p_m, d_m = MG.pRFMergeParams("Raw", _p(LIB), _p(LIB), mlab.cell_row([_d([5, 2])]),
                                  mlab.cell_row([new]))
    assert np.array_equal(np.ravel(d_m[0, 0].hrfIndex), [4, 6, np.nan, np.nan], equal_nan=True)
    # canonical: as before, no hrfIndex
    _p_m, d_m = MG.pRFMergeParams("Raw", _p(None), _p("canonical"), mlab.cell_row([_d([5, 2])]),
                                  mlab.cell_row([_d([9, 1])]))
    assert "hrfIndex" not in d_m[0, 0] and list(np.ravel(d_m[0, 0].linearCoords)) == [9, 1, 2, 5]
    for old_p, new_p in ((_p("canonical"), _p(LIB)), (_p(None), _p(LIB)), (_p(LIB), _p(None))):
        with pytest.raises(MG.HRFMismatch, match="two HRF settings") as err:
            MG.pRFMergeParams("Raw", old_p, new_p, mlab.cell_row([_d([5, 2])]),
                              mlab.cell_row([_d([9, 1], [4, 6])]))
        assert isinstance(err.value, MG.ModelMismatch)
    # no fits in the file: nothing mixed
    MG.pRFMergeParams("Raw", _p("canonical"), _p(LIB), mlab.cell_row([None]),
                      mlab.cell_row([_d([9, 1], [4, 6])]))
    assert MG.analysis_hrf_type(_p(None)) == MG.analysis_hrf_type(MatStruct()) == "canonical"
    assert MG.analysis_hrf_type(_p(LIB)) == LIB and MG.analysis_hrf_type(_p("x")) == "'x'"


# ----------------------------------------------------------------------------------------------
# pRFPlot
# ----------------------------------------------------------------------------------------------
def test_prf_plot_of_a_library_voxel(tmp_path, prf_session_dir, monkeypatch):
    """pRFPlot on a stored voxel of a library analysis: the model curve is pRFFit's
    getModelResponse with the voxel's d.hrfIndex (bit for bit; not the canonical HRF's) -- the
    fit's own HRF: that model correlates with the time series as d.r says, the next HRF's does
    not --, the HRF panel draws that kernel (its response function at the stimulus' time step
    sampled at the frame period, as MATLAB's panel samples the canonical gamma) titled 'HRF k of
    20 (GLMsingle)'; a canonical analysis keeps MATLAB's 'lag: 1.00 tau: 0.60'. Without a finite
    hrfIndex (d's and the overlay's) it says why and draws nothing. A voxel the analysis did not
    fit gets its hrfIndex overlay from the fit now (pRFFit's interrogator); Shift's refit with
    hrfType 'canonical' sets it NaN there, with the library its new index -- d unchanged."""
    from mrpytools.plot import prfplot as PP
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", FOUR)
    params = quick_params(v, [1], algorithm=LM, hrfType=LIB)
    params.restrict = "ROI: four"
    d, a, _said, _warns = _run(v, params)
    frame_period = float(np.ravel(view_get(v, "framePeriod", 1))[0])
    for k in range(4):
        x, y, z = _voxel_of(d, k)
        spec = PP.prf_plot(v, 1, 1, x, y, z, [], show=False)
        hk = int(d.hrfIndex[0, k])
        m = F.pRFFit(v, 1, x, y, z, stim=d.stim, getModelResponse=1,
                     params=d.params[:, k].reshape(1, -1), concatInfo=d.concatInfo,
                     fitTypeParams=a.params.pRFFit, paramsInfo=d.paramsInfo, hrfIndex=hk)
        np.testing.assert_array_equal(spec.panels[0].traces[2].y, np.ravel(m.modelResponse))
        # (d.hrfIndex is the voxel's own fit's HRF: with it the model correlates with the time
        # series as the fit's d.r says; with the next HRF it does not)
        r = M.corr(np.ravel(m.tSeries), np.ravel(m.modelResponse))
        assert abs(r - d.r[k, 0]) < 1e-12
        other = F.pRFFit(v, 1, x, y, z, stim=d.stim, getModelResponse=1,
                         params=d.params[:, k].reshape(1, -1), concatInfo=d.concatInfo,
                         fitTypeParams=a.params.pRFFit, paramsInfo=d.paramsInfo,
                         hrfIndex=hk % 20 + 1)
        assert abs(M.corr(np.ravel(other.tSeries), np.ravel(other.modelResponse))
                   - d.r[k, 0]) > 1e-6
        hrf_panel = spec.panels[2]
        assert hrf_panel.title == "HRF %i of 20 (GLMsingle)" % hk
        # (the kernel the fit used -- at the stimulus' time step -- sampled at the frame period)
        dt = M.median(np.diff(np.ravel(np.asarray(d.stimT, dtype=float))))
        kernel = HL.library_hrf(dt, hk, frame_period)
        np.testing.assert_array_equal(hrf_panel.traces[0].x, np.ravel(kernel.time))
        np.testing.assert_array_equal(hrf_panel.traces[0].y, np.ravel(kernel.hrf))
    canon = a.params.pRFFit.copy(deep=False)
    canon.hrfType = "canonical"
    m0 = F.pRFFit(v, 1, x, y, z, stim=d.stim, getModelResponse=1,
                  params=d.params[:, 3].reshape(1, -1), concatInfo=d.concatInfo,
                  fitTypeParams=canon, paramsInfo=d.paramsInfo)
    assert not np.allclose(np.ravel(m0.modelResponse), spec.panels[0].traces[2].y)
    # no hrfIndex for the voxel (d's removed, the overlay's NaN): said, nothing drawn
    said = []
    monkeypatch.setattr(mlr, "disp", said.append)
    a_nohrf = view_get(v, "analysis")
    dd = a_nohrf.d[0, 0]
    keep = dd.hrfIndex
    dd.rmfield("hrfIndex")
    hrf_ov = np.array(view_get(v, "overlayData", 1, 5))
    gone = hrf_ov.copy()
    gone[x - 1, y - 1, z - 1] = np.nan
    view_set(v, "overlayDataReplace", gone, "hrfIndex")
    assert PP.prf_plot(v, 1, 1, x, y, z, [], show=False) is None
    assert any("has no hrfIndex" in s and "GLMsingle library cannot be computed" in s
               for s in said)
    # only the overlay's (d without hrfIndex): it is used
    view_set(v, "overlayDataReplace", hrf_ov, "hrfIndex")
    assert PP.prf_plot(v, 1, 1, x, y, z, [], show=False).panels[2].title == \
        "HRF %i of 20 (GLMsingle)" % int(keep[0, 3])
    dd.hrfIndex = keep
    monkeypatch.undo()
    # a voxel the analysis did not fit: fitted now, its hrfIndex into the overlay
    before = {n: np.array(view_get(v, "overlayData", 1, i)) for i, n in enumerate(NAMES, 1)}
    assert np.isnan(before["hrfIndex"][2, 1, 1])
    assert PP.prf_plot(v, 1, 1, 3, 2, 2, [], show=False) is None
    after = {n: np.array(view_get(v, "overlayData", 1, i)) for i, n in enumerate(NAMES, 1)}
    fit = F.pRFFit(v, 1, 1, 3, 2, 2, [], fitTypeParams=view_get(v, "analysis").params.pRFFit)
    assert 1 <= fit.hrfIndex <= 20
    assert after["hrfIndex"][2, 1, 1] == fit.hrfIndex
    assert after["r2"][2, 1, 1] == fit.r2
    mask = np.ones(DIMS, bool)
    mask[2, 1, 1] = False
    for n in NAMES:
        np.testing.assert_array_equal(after[n][mask], before[n][mask], err_msg=n)
    # Shift: the dialog's hrfType decides (canonical: NaN; the library: the new index)
    for hrf in ("canonical", LIB):
        def ask(v_, hrf=hrf, **k):
            f = view_get(v, "analysis").params.pRFFit.copy(deep=False)
            f.hrfType = hrf
            return f
        monkeypatch.setattr(F, "_ask_fit_type_params", ask)
        x, y, z = _voxel_of(d, 0)
        assert PP.prf_plot(v, 1, 1, x, y, z, [], shift_down=True, show=False) is None
        value = np.array(view_get(v, "overlayData", 1, 5))[x - 1, y - 1, z - 1]
        if hrf == "canonical":
            assert np.isnan(value)
        else:
            assert 1 <= value <= 20 and value == round(value)
    np.testing.assert_array_equal(view_get(v, "analysis").d[0, 0].hrfIndex, d.hrfIndex)
    # a canonical analysis: MATLAB's HRF title
    g = quick_params(v, [1], prefitOnly=1.0)
    g.restrict = "ROI: four"
    g.saveName = "g"
    D.pRF(v, g, n_workers=1, save=False)
    dg = view_get(v, "analysis").d[0, 0]
    assert "hrfIndex" not in dg
    spec = PP.prf_plot(v, 1, 1, *_voxel_of(dg, 0), [], show=False)
    assert spec.panels[2].title == "lag: 1.00 tau: 0.60"


# ----------------------------------------------------------------------------------------------
# the canonical HRF unchanged: the differential test against the source before the library
# ----------------------------------------------------------------------------------------------
#: the src folder of a copy of mrPyTools from before the GLMsingle HRF library (2026-12-03), for
#: test_differential_canonical_against_the_source_before (which skips without it)
SOURCE_BEFORE = os.environ.get("MRPY_PRF_SOURCE_BEFORE")

#: the runs, one code for both sources -- exec'd by the old source's process and by this one:
#: ``run_all(runs)`` -> [(d, the view's analysis, messages, warnings, pRFPlot figures)] for runs
#: (root, params, workers, save, cont, voxels): ``cont`` continues the previous run's analysis in
#: its view (pRFGUI's 'Continue existing analysis?'; ``params`` unused), else a new view on the
#: session opened again; ``voxels`` are stored voxels pRFPlot draws afterwards (each figure's
#: panels as titles, traces, images and limits). The pRFv2 plugin is registered first, as the GUI
#: does (saveAnalysis' Merge needs pRFMergeParams).
_RUNS = r'''
def run_all(runs):
    import numpy as np
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.plot import prfplot as PP
    from mrpytools.plugins import pRFv2
    pRFv2.register()

    def figure(spec):
        if spec is None:
            return None
        from mrpytools.plot import figure as FIG
        out = []
        for p in spec.panels:
            image = None if p.image is None else np.asarray(p.image.data)
            if image is not None and hasattr(FIG, "panel_ydir") and FIG.panel_ydir(p) == "normal":
                # (the image as drawn, its top row first: since 2026-12-09 pRFPlot draws its RF
                # and stimulus panels unflipped with ydir 'normal', the source before flipped with
                # ydir 'reverse' -- the same picture on the screen)
                image = image[::-1]
            out.append((p.title, [(np.asarray(t.x), np.asarray(t.y)) for t in p.traces], image,
                        p.xlim, p.ylim))
        return out

    out = []
    v = None
    for k, (root, params, nw, save, cont, voxels) in enumerate(runs):
        if cont:
            a = view_get(v, "analysis")
            params = a.params.copy(deep=False)
            params.restrict = "None"
            params.mergeAnalysis = True
            params.computedVoxels = np.empty((1, 1), dtype=object)
            params.computedVoxels[0, 0] = a.d[0, 0].linearCoords
        else:
            S.clear_stim_cache()
            open_session(root)
            v = new_view()
        said, warns = [], []
        mlr.disp, mlr.warn = said.append, warns.append
        try:
            d = D.pRF(v, params, n_workers=nw, save=save)
            figures = [figure(PP.prf_plot(v, 1, 1, x, y, z, [], show=False))
                       for x, y, z in voxels]
        finally:
            del mlr.disp, mlr.warn
        out.append((d, view_get(v, "analysis"), said, warns, figures))
        if k + 1 == len(runs) or not runs[k + 1][4]:
            close_session()
    return out
'''

#: the old source's runs, in a process of their own (argv: the configuration's pickle, the
#: results' pickle). It checks that it imported the source it was given and that this source is
#: one from before the GLMsingle HRF library -- no hrflibrary module --: pointed at the current
#: src, the test would compare the code with itself and pass whatever the code does.
_CHILD = r"""
import importlib.util, os, pickle, sys
cfg = pickle.load(open(sys.argv[1], "rb"))
import mrpytools
here = os.path.realpath(mrpytools.__file__)
assert here.startswith(os.path.realpath(cfg["src"]) + os.sep), here
assert importlib.util.find_spec("mrpytools.analysis.prf.hrflibrary") is None, (
    "MRPY_PRF_SOURCE_BEFORE is not a source before the GLMsingle HRF library: " + here)
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import HeadlessUI
mlr.install_ui(HeadlessUI())
exec(cfg["code"])
pickle.dump(run_all(cfg["runs"]), open(sys.argv[2], "wb"))
"""


@pytest.mark.skipif(not SOURCE_BEFORE, reason="MRPY_PRF_SOURCE_BEFORE (the src folder of the "
                    "code before the GLMsingle HRF library) not set")
def test_differential_canonical_against_the_source_before(tmp_path, prf_session_dir,
                                                          monkeypatch):
    """With the canonical HRF -- hrfType 'canonical', as pRFGUI now gives it, or no hrfType at
    all, as MATLAB's analyses and old scripts have it -- the driver and pRFPlot are what they
    were before the GLMsingle library (MRPY_PRF_SOURCE_BEFORE: its src -- the old process checks
    that it imported that source and that it has no hrflibrary module), in a process of its own,
    and this one, on copies of the same mini session (12 voxels of Raw scans 1 and 2), the
    quick prefit: 'gaussian' with levenberg-marquardt (no hrfType, one worker, saved: pRF.mat)
    and with nelder-mead (8 voxels, 'canonical', two workers); 'gaussian-elliptical' (when the
    old source has it) with levenberg-marquardt (4 voxels, 'canonical', saved: pRFell.mat);
    'gaussian-hdr' with nelder-mead-bnd (4 voxels, no hrfType); 'gaussian-css' with
    levenberg-marquardt (4 voxels, 'canonical'); 'divNorm' prefit only (no hrfType);
    'gaussian-diffs' with levenberg-marquardt on 4 voxels ('canonical', saved: pRFdiffs.mat) and
    its Continue (the other 8 voxels, two workers, saveAnalysis' Merge); after each, pRFPlot's
    figure of stored voxels. Compared: the returned d, the view's analysis (its params and every
    overlay), every message and warning in its place (the times, the process counts and the
    session's folder normalized), the figures (titles, traces, images, limits) and the saved
    files -- all the same but the dates."""
    src = os.path.realpath(SOURCE_BEFORE)
    assert os.path.isfile(os.path.join(src, "mrpytools", "analysis", "prf", "driver.py")), src
    # (MATLAB's stimulus grid in this process, as the source before 2026-12-08 has it: since then
    # the reader puts x / y at the drawn pixels' centres by default -- stimulus.py, "Coordinates")
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    with open(os.path.join(src, "mrpytools", "analysis", "prf", "models.py")) as f:
        old_has_ellipse = "gaussian-elliptical" in f.read()
    new_root, old_root = str(tmp_path / "new"), str(tmp_path / "old")
    make_mini_session(new_root, prf_session_dir, scans=(1, 2))
    close_session()
    shutil.copytree(new_root, old_root)

    def some(params, n):
        """The voxels 1..n (linear) only: the rest as a continued analysis' computed voxels."""
        params.computedVoxels = np.empty((1, 1), dtype=object)
        params.computedVoxels[0, 0] = np.arange(n + 1, 13, dtype=float).reshape(1, -1)
        return params

    def named(params, name):
        params.saveName = name
        return params

    def bare(params):
        """No hrfType: as MATLAB's analyses and old scripts."""
        params.pRFFit.rmfield("hrfType")
        return params

    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    open_session(new_root)
    v = new_view()

    def q(**fit):
        p = quick_params(v, [1], **fit)
        assert p.pRFFit.hrfType == "canonical"
        return p

    first4 = [(1, 1, 1), (2, 1, 1)]
    configs = [                                      # (params, workers, save, continue, voxels)
        (bare(q(algorithm=LM)), 1, True, False, [(2, 1, 1), (3, 2, 2)]),
        (some(q(), 8), 2, False, False, [(1, 2, 1)]),
        (some(bare(q(rfType="gaussian-hdr", algorithm="nelder-mead-bnd")), 4), 1, False, False,
         first4),
        (some(q(rfType="gaussian-css", algorithm=LM), 4), 1, False, False, first4),
        (bare(q(rfType="divNorm", prefitOnly=1.0)), 1, False, False, [(3, 1, 2)]),
        (named(some(q(rfType="gaussian-diffs", algorithm=LM), 4), "pRFdiffs"), 1, True, False,
         first4),
        (None, 2, True, True, [(1, 1, 1), (3, 2, 2)]),          # its Continue: Merge
    ]
    if old_has_ellipse:
        configs.insert(2, (named(some(q(rfType=ELL, algorithm=LM), 4), "pRFell"), 1, True,
                           False, first4))
    close_session()
    cfg = tmp_path / "cfg.pkl"
    res = tmp_path / "old.pkl"
    with open(cfg, "wb") as f:
        pickle.dump({"src": src, "code": _RUNS, "runs": [(old_root,) + c for c in configs]}, f)
    env = dict(os.environ, PYTHONPATH=src, PYTHONDONTWRITEBYTECODE="1")
    # (the old process first, then this one's runs: never more than two worker processes)
    child = subprocess.run([sys.executable, "-c", _CHILD, str(cfg), str(res)], env=env,
                           cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=170)
    assert child.returncode == 0, child.stdout.decode(errors="replace")[-3000:]
    with open(res, "rb") as f:
        old = pickle.load(f)
    spawned = _spy_spawn(monkeypatch)
    runs = {}
    exec(_RUNS, runs)
    new = runs["run_all"]([(new_root,) + c for c in configs])
    assert spawned == [2, 2]                         # (the two runs with two workers)

    def norm(lines, root):
        # (saveAnalysis' 'Saving <file>...done', said since 2026-12-07, left out: the source
        # before does not say it)
        return [s.replace(root, "<root>") for s in _timeless(lines)
                if not (s.startswith("Saving ") and s.endswith("...done"))]

    assert len(new) == len(old) == len(configs)
    for k, ((d1, a1, s1, w1, f1), (d0, a0, s0, w0, f0)) in enumerate(zip(new, old)):
        _assert_same(d1, d0, f"run {k}: d")
        _assert_same(without_record(a1), a0, f"run {k}: analysis")
        assert "hrfIndex" not in d1 and "hrfLibrary" not in d1
        assert "hrfIndex" not in [o.name for o in as_list(a1.overlays)]
        assert norm(s1, new_root) == norm(s0, old_root), k
        assert [w.replace(new_root, "<root>") for w in w1] == \
            [w.replace(old_root, "<root>") for w in w0], k
        _assert_same(f1, f0, f"run {k}: pRFPlot")
        assert f1 and all(fig is not None for fig in f1), k
    # (what the runs were meant to be: the Continue merged into the file's 4 voxels)
    cont = new[-1]
    assert cont[0].params.shape[1] == 8 and cont[3] == []
    assert sorted(np.ravel(cont[1].d[0, 0].linearCoords)) == list(range(1, 13))
    assert [fig[2][0] for fig in cont[4]] == ["lag: 1.00 tau: 0.60"] * 2
    saved = [("Raw", "pRF.mat"), ("Raw", "pRFdiffs.mat")] + (
        [("Raw", "pRFell.mat")] if old_has_ellipse else [])
    for group, name in saved:
        _assert_same(without_record(loadmat(os.path.join(new_root, group, "pRFAnal", name))),
                     loadmat(os.path.join(old_root, group, "pRFAnal", name)), name)
