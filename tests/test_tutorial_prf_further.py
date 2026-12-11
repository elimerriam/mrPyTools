"""docs/tutorials/07_prf.md, "Going further" (tests/test_tutorial_prf.py: its core path and "The
fitted parameters"), against the code it describes, on the same session (tests/_tutorial_prf.py),
with the core path's state made the fastest faithful way -- the stimfiles linked as `mrpytools
set-stimfile` links them, the concatenation with its dialog's defaults, the ROI `visual` drawn on
slice 9 through the window's Qt-free code, the pRF analysis `pRF` with the dialog's defaults (2
processes) -- once for the module (:func:`state`):

* the ROI from tutorial 6's coherence (its script and output; the voxels it holds: exactly the
  responding ones; run again, the file kept and said so) and the fit from a script, without the
  pRF plugin (the analysis it saves; its fits of the voxels it shares with `pRF` are `pRF`'s, bit
  for bit: the same data, settings and prefit; run again -- in a process without the plugin, as a
  second script is -- it merges into its file, the save's question answered with its default);
* the speed figures quoted against the benchmark's record (validation/out, when present);
* the other models: the rfType table against pRFGUI's list and the models' parameters; the
  nested start's 'auto' and nested points as the tutorial says; the elliptical model fitted to
  the ROI as the tutorial says -- the noise's elongation of circular pRFs it quotes, against the
  truth (circles) -- and its controls: the noise-free fits return circles, and an ellipse
  elongated obliquely is nearly a larger circle to this stimulus where one along or across the
  radius is not (the best circles fitted to the ellipses' noise-free predictions);
* the HRF library on the ROI: the overlay, the HRFs it chooses for the responding voxels, r2
  against the canonical fit's, the memory figures, pRFPlot's HRF title;
* continuing the analysis after slice 10 is added to the ROI: the dialog answered as the tutorial
  says, the messages it quotes, the merged analysis (the old fits kept, the new voxels added).
"""

import glob
import json
import math
import os
import re

import numpy as np
import pytest

import _tutorial_prf as P
import test_tutorials as T
from _tutorial_data import RetinotopySubject
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set

WORKERS = 2


@pytest.fixture(autouse=True)
def _mlr_reset_afterwards():
    yield
    mlr.reset()


def _quiet(*_a, **_k):
    pass


def _view_on_roi(folder, analysis=None):
    """The session open; a view with the mean of MotionComp scan 1 as base (step 3's), on the
    Concatenation group, the ROI `visual` loaded (and an analysis of its pRFAnal folder)."""
    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.roi.ops import load_roi
    open_session(folder)
    v = new_view()
    view_set(v, "curGroup", "MotionComp")
    view_set(v, "curScan", 1)
    assert use_current_scan(v) is not None
    view_set(v, "curGroup", "Concatenation")
    load_roi(v, ["visual"])
    if analysis:
        load_analysis(v, f"pRFAnal/{analysis}.mat")
    return v


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    """Tutorial 6's session and tutorial 7's core path (the module docstring)."""
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.analysis.prf.driver import pRF
    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.setstimfile import set_stimfile
    from mrpytools.roi import commands as RC
    from mrpytools.roi.ops import new_roi
    mh = P.ModuleHome(tmp_path_factory.mktemp("prf7further"))
    try:
        with use_ui(HeadlessUI()), P.registry_kept():
            P.register_prf_plugin()
            subject, folder = P.built_session(mh.home)
            assert set_stimfile(folder, association=[1, 2, 3, 4], out=_quiet) is not None
            open_session(folder)
            v = new_view()
            view_set(v, "curGroup", "MotionComp")
            concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
            close_session()
            open_session(folder)
            v = new_view()
            view_set(v, "curGroup", "MotionComp")
            view_set(v, "curScan", 1)
            assert use_current_scan(v) is not None
            view_set(v, "curGroup", "Concatenation")
            assert new_roi(v, name="visual", color="magenta") == 1
            P.draw_regions(v, P.SLICE, P.REGIONS)
            RC.cmd_save_rois(v, "selected")
            params = pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
            params.pRFFit.verbose = 0.0
            assert pRF(v, params, n_workers=WORKERS) is not None
            close_session()
        yield {"subject": subject, "folder": folder, "home": mh.home}
    finally:
        mh.close()


@pytest.fixture(scope="module")
def nf_subject():
    return RetinotopySubject(noise=0.0)


def _fits(folder, name):
    """(analysis, d, overlays) of the Concatenation group's pRF analysis ``name``."""
    v = _view_on_roi(folder, name)
    try:
        a, d = view_get(v, "analysis"), view_get(v, "d", 1)
        ov = {n: np.asarray(view_get(v, "overlayData", 1, view_get(v, "overlayNum", n)), float)
              for n in view_get(v, "overlayNames")}
        return a, d, ov
    finally:
        close_session()


def _by_voxel(d):
    """{(x, y, z) 0-based: column of d.params}."""
    vox = P.analysis_voxels(d)
    params = np.asarray(d.params, float)
    return {key: params[:, k] for k, key in enumerate(zip(*(c.tolist() for c in vox)))}


# ----------------------------------------------------------------------------------------------
# an ROI from the coherence, and the fit from a script
# ----------------------------------------------------------------------------------------------
def test_coherent_roi_and_the_fit_script(state, capsys, headless_ui):
    """The coherence ROI's script and its output (the voxels: the 288 responding ones, nothing
    else -- each average passes 0.3 at some voxels without a response, never both); run again,
    the file is kept (save_roi's own question answered No, its default) and the script says so.
    The fit script, without the pRF plugin (the processes from the preference the dialog sets: 2):
    the analysis it saves, its fits of step 3's voxels equal to the analysis `pRF`'s; run again
    in a process without the plugin (the merge function taken out of the registry again), it asks
    "pRFcoherent.mat already exists" and merges (the answer's default), the fits the same; the
    params' layout the tutorial describes."""
    from mrpytools.core import prefs
    from mrpytools.io.matfile import loadmat
    from mrpytools.plugins import registry
    flat = P.flat()
    subject, folder = state["subject"], state["folder"]
    roi_path = os.path.join(folder, "ROIs", "coherent.mat")
    capsys.readouterr()
    T._exec_block(P.PRF, P.block("new_roi(v, name=\"coherent\""))
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == ["ROI coherent: 288 voxels, saved in ROIs/coherent.mat"]
    assert "`ROI coherent: 288 voxels, saved in ROIs/coherent.mat`" in flat
    roi = loadmat(roi_path)["coherent"]
    got = {tuple(int(c) - 1 for c in col[:3]) for col in np.asarray(roi.coords, float).T}
    assert got == {tuple(t) for t in subject.voxels.tolist()}
    assert "the 288 responding voxels of all four slices, and no other" in flat
    with open(roi_path, "rb") as f:
        saved = f.read()
    T._exec_block(P.PRF, P.block("new_roi(v, name=\"coherent\""))
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == ["ROIs/coherent.mat exists already and was kept: give the ROI another "
                       "name to save it"]
    with open(roi_path, "rb") as f:
        assert f.read() == saved
    asked = headless_ui.calls_to("ask_question")
    assert asked and asked[-1].args[0].endswith("coherent already exists. Overwrite?") and \
        asked[-1].args[2] == "No"
    assert "Run again, it keeps the existing file and says so" in flat
    # the fit script (the dialog's numWorkers default: the session's preference, else all
    # cores), as a script runs it: the pRF plugin not loaded
    code, _n = P.block("params.saveName = \"pRFcoherent\"")
    assert "load_plugins" not in code and "plugins" not in code
    prefs.set_pref("pRFNumWorkers", float(WORKERS), save=False)
    path = os.path.join(folder, "Concatenation", "pRFAnal", "pRFcoherent.mat")
    said = {}
    for run in (1, 2):
        registry.FUNCTIONS.pop("pRFMergeParams", None)          # (a process of its own)
        assert not registry.has_function("pRFMergeParams")
        n, n_dialogs = len(headless_ui.messages), len(headless_ui.calls_to("params_dialog"))
        T._exec_block(P.PRF, P.block("params.saveName = \"pRFcoherent\""))
        said[run] = [m.strip("\n") for m in headless_ui.messages[n:]]
        assert "(pRF) Computing gaussian fits using nelder-mead for 288 voxels" in said[run]
        assert any(re.fullmatch(r"\(pRF\) This computer has .*; fitting with up to %d processes"
                                % WORKERS, m) for m in said[run])
        assert not any(m.startswith("Voxel ") for m in said[run])         # (verbose 0)
        assert os.path.isfile(path) and f"Saving {path}...done" in said[run]
        assert registry.has_function("pRFMergeParams")          # (the driver registered it)
        dialogs = [c.args[0] for c in headless_ui.calls_to("params_dialog")[n_dialogs:]]
        if run == 1:
            assert "(saveAnalysis) Merging with old analysis" not in said[run] and dialogs == []
            _a, d, ov = _fits(folder, "pRFcoherent")
            coherent = _by_voxel(d)
        else:
            assert "(saveAnalysis) Merging with old analysis" in said[run]
            assert dialogs == ["pRFcoherent.mat already exists"]
    assert "A second run with the same saveName merges its fits into the file" in flat
    assert '"(saveAnalysis) Merging with old analysis"' in flat
    _a, d2, _ov2 = _fits(folder, "pRFcoherent")
    merged = _by_voxel(d2)
    assert len(coherent) == len(merged) == 288
    assert all(np.array_equal(merged[k], coherent[k]) for k in coherent)
    assert "`Concatenation/pRFAnal/pRFcoherent.mat`" in flat
    _a0, d0, _ov0 = _fits(folder, "pRF")
    first = _by_voxel(d0)
    shared = set(coherent) & set(first)
    assert len(shared) == 72
    assert all(np.array_equal(coherent[k], first[k]) for k in shared)
    assert np.nanmin(ov["r2"][subject.responding]) > 0.3
    # the params' layout
    from mrpytools.analysis.prf.driver import pRF
    open_session(folder)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        params = pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
    finally:
        close_session()
    assert {"groupName", "saveName", "restrict", "numWorkers", "pRFFit"} <= set(params.keys())
    assert {"rfType", "algorithm", "verbose"} <= set(params.pRFFit.keys())
    assert "rfType" not in params and "numWorkers" not in params.pRFFit


# ----------------------------------------------------------------------------------------------
# speed
# ----------------------------------------------------------------------------------------------
def test_speed_figures():
    """The benchmark's figures the tutorial quotes (tools/prf_bench.py's record of 2026-12-03 on
    the lab's Mac, validation/out: skipped where the record is not here): the lean objective's
    ms per voxel with 1 and 20 processes, and its speed-up over the existing objective (MATLAB's
    way), rounded as quoted."""
    flat = P.flat()
    assert "(tools/prf_bench.py, its record of 2026-12-03)" in flat
    assert "45 ms per voxel with one process and 8 ms with 20" in flat
    q = re.search(r"in the benchmark ([\d.]+) to ([\d.]+) times faster than MATLAB's way per voxel "
                  r"with one process, ([\d.]+) to ([\d.]+) times with 20", flat)
    assert q
    quoted = [float(x) for x in q.groups()]
    files = sorted(glob.glob(os.path.join(T.REPO, "validation", "out",
                                          "prf_bench_*_20261203-203925.json")))
    if not files:
        pytest.skip("the benchmark's record (validation/out/prf_bench_*_20261203-203925.json) is "
                    "not here")
    with open(files[0]) as f:
        record = json.load(f)
    assert record["machine"]["cpu"] == "Apple M1 Ultra" and record["machine"]["cpu_count"] == 20
    assert record["args"]["frames"] == 108 and record["args"]["rftype"] == "gaussian"
    ms = {(r["workers"], r["objective"], r["aperture"]): r["ms_per_voxel_wall"]
          for r in record["runs"]}
    assert round(ms[1, "lean", "full"]) == 45 and round(ms[20, "lean", "full"]) == 8
    one = [ms[1, "existing", a] / ms[1, "lean", a] for a in ("full", "disc")]
    many = [ms[20, "existing", a] / ms[20, "lean", a] for a in ("full", "disc")]
    assert [round(min(one), 1), round(max(one), 1), round(min(many), 1), round(max(many), 1)] == \
        quoted == [2.2, 2.7, 1.4, 1.6]


# ----------------------------------------------------------------------------------------------
# other models
# ----------------------------------------------------------------------------------------------
def test_other_models_table_and_nested_start():
    """The rfType table lists pRFGUI's choices in its order, each model's parameters by their
    names; the nested start's 'auto' as the tutorial says (divNorm-neural only; not the
    elliptical model); the nested points it names (gaussian-DoG-CSS at surround amplitude 0 and
    exponent 1)."""
    from mrpytools.analysis.prf import fit as FIT
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf import models as M
    from mrpytools.io.matfile import MatStruct
    text = P.text()
    part = text.split("### Other pRF models", 1)[1].split("\n### ", 1)[0]
    rows = re.findall(r"(?m)^\| ([\w-]+) \| (.*) \|$", part)
    assert [r[0] for r in rows if r[0] != "rfType"] == list(G.RF_TYPES)
    described = dict(rows)
    # each model's own parameters named (x and y are every model's; divNorm-neural's are
    # divNorm's, which its row refers to)
    for rf_type in G.RF_TYPES:
        if rf_type == "divNorm-neural":
            assert "divNorm with the division before the HRF" in described[rf_type]
            continue
        extra = [n for n in M.get_model(rf_type).param_names[2:]
                 if not (n == "rfWidth" and rf_type != "gaussian"
                         and rf_type != "gaussian-elliptical")]
        if rf_type == "gaussian-hdr":
            extra = [n for n in extra if n not in ("timelag", "tau")]
            assert "timelag and tau fitted" in described[rf_type]
        for name in extra:
            assert name in described[rf_type], (rf_type, name)

    def wanted(rf_type, algorithm, setting="auto"):
        return FIT.nested_start_wanted(MatStruct(rfType=rf_type, algorithm=algorithm,
                                                 nestedStart=setting, prefitOnly=0.0))
    assert wanted("divNorm-neural", "levenberg-marquardt")
    assert wanted("divNorm-neural", "nelder-mead-bnd")
    assert not wanted("divNorm-neural", "nelder-mead")
    assert not any(wanted(t, "levenberg-marquardt") for t in G.MATLAB_RF_TYPES)
    assert not any(wanted("gaussian-elliptical", a) for a in ("levenberg-marquardt",
                                                               "nelder-mead-bnd"))
    assert wanted("gaussian-css", "nelder-mead", "on")
    flat = P.flat()
    assert "auto, the default, turns it on for divNorm-neural only (with levenberg-marquardt or " \
           "nelder-mead-bnd); MATLAB's models are fitted as MATLAB fits them, and " \
           "gaussian-elliptical without it" in flat
    for rf_type in G.RF_TYPES[1:]:
        assert M.get_model(rf_type).nests_gaussian, rf_type
    dog = M.get_model("gaussian-DoG-CSS")
    names = list(dog.param_names)
    point = dog.nested_params(np.array([1.0, 2.0, 0.5]), np.array([0, 0, 1, 4, 1, 0.3, 0.7]))
    assert point[names.index("surroundAmplitude")] == 0 and point[names.index("exponent")] == 1
    css = M.get_model("gaussian-css")
    point = css.nested_params(np.array([1.0, 2.0, 0.5]), np.array([0, 0, 1, 0.5]))
    assert point[-1] == 1
    assert "gaussian-css at exponent 1, gaussian-DoG-CSS at surround amplitude 0 and exponent 1" \
        in flat


def test_elliptical_model_on_the_roi(state, nf_subject):
    """gaussian-elliptical with nelder-mead-bnd on the ROI under the saveName the tutorial gives:
    seven overlays; for the 72 responding voxels -- circles in truth -- the sigmaRatio quoted
    (median, the tenth above 5) and r2 at most the quoted gain above the Gaussian's, never below it
    by more than 1e-3. Its controls, with the analyses' own fits: on the runs without noise the
    elliptical fits return the circles; an ellipse of sigmaRatio 2 (the circle's area) at 45 deg to
    the radius predicts nearly the time course of the best circle, where one along or across the
    radius differs more -- the medians and the ratios quoted."""
    from mrpytools.analysis.prf.driver import pRF
    flat = P.flat()
    subject, folder = state["subject"], state["folder"]
    v = _view_on_roi(folder, "pRF")
    try:
        params = pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
        params.saveName = "pRFelliptical"
        params.pRFFit.rfType = "gaussian-elliptical"
        params.pRFFit.algorithm = "nelder-mead-bnd"
        params.pRFFit.verbose = 0.0
        assert pRF(v, params, n_workers=WORKERS) is not None
    finally:
        close_session()
    a, d, ov = _fits(folder, "pRFelliptical")
    assert [o.name for o in a.overlays] == ["r2", "polarAngle", "eccentricity", "rfHalfWidth",
                                           "sigmaRatio", "theta", "radialDeviation"]
    a0, d0, ov0 = _fits(folder, "pRF")
    resp = subject.responding & np.isfinite(ov["r2"])
    assert resp.sum() == 72
    ratio = ov["sigmaRatio"][resp]
    gain = ov["r2"][resp] - ov0["r2"][resp]
    q = re.search(r"the fitted sigmaRatio of its 72 responding voxels is ([\d.]+) in the median "
                  r"and more than (\d+) in a tenth of them, while their r2 rose by at most "
                  r"([\d.]+) over the Gaussian's", flat)
    assert q
    assert round(float(np.median(ratio)), 1) == float(q.group(1))
    assert np.quantile(ratio, 0.9) > float(q.group(2))
    assert gain.max() <= float(q.group(3)) < gain.max() + 0.001 and gain.min() > -1e-3
    assert "`pRFelliptical`" in flat
    # the controls: the responding voxels' noise-free series, as the concatenation processes them
    vox_all = P.analysis_voxels(d)
    truth, has = P.truth_of(nf_subject, vox_all)
    vox = tuple(c[has] for c in vox_all)
    truth = truth[has]
    series = P.processed(nf_subject.runs, vox)
    elliptical = P.AnalysisFit(a, d)
    p_nf, r2_nf = elliptical.fit(series)
    assert np.abs(p_nf[:, 3] - 1).max() < 5e-4 and r2_nf.min() > 1 - 5e-7
    assert "Without noise the elliptical fits return the circles (sigmaRatio 1.000, r2 " \
           "1.000000)" in flat
    circle = P.AnalysisFit(a0, d0)
    medians = {}
    for name, turn in (("along", 0.0), ("oblique", math.pi / 4), ("across", math.pi / 2)):
        predictions = []
        for (x, y, sigma), s in zip(truth, series):
            theta = (math.atan2(y, x) + turn + math.pi / 2) % math.pi - math.pi / 2
            predictions.append(elliptical.model_response(
                [x, y, sigma / math.sqrt(2), 2.0, theta], s))
        _p, r2_circle = circle.fit(np.array(predictions))
        medians[name] = float(np.median(1 - r2_circle))
    q = re.search(r"\(1 − r² of ([\d.]+) in the median\), where one along or across the radius "
                  r"differs (\d+) to (\d+) times more \(([\d.]+) and ([\d.]+)\)", flat)
    assert q
    oblique, low, high, along, across = (float(x) for x in q.groups())
    assert oblique == round(medians["oblique"], 4)
    assert along == round(medians["along"], 3) and across == round(medians["across"], 4)
    ratios = sorted(medians[k] / medians["oblique"] for k in ("along", "across"))
    assert (low, high) == (round(ratios[0]), round(ratios[1]))
    print("\nprf elliptical: sigmaRatio median %.2f q90 %.2f max %.2f; r2 gain %.4f to %.4f; "
          "noise-free R %.5f-%.5f, r2 >= %.8f; best circles 1-r2: along %.5f oblique %.5f across "
          "%.5f" % (np.median(ratio), np.quantile(ratio, 0.9), ratio.max(), gain.min(),
                    gain.max(), p_nf[:, 3].min(), p_nf[:, 3].max(), r2_nf.min(),
                    medians["along"], medians["oblique"], medians["across"]))


# ----------------------------------------------------------------------------------------------
# the HRF library
# ----------------------------------------------------------------------------------------------
def test_hrf_library_on_the_roi(state):
    """hrfType 'GLMsingle library' on the ROI under the saveName the tutorial gives: the overlay
    hrfIndex (fifth); the responding voxels' HRFs (7 or 8 only, as quoted) and their r2 within
    0.01 of the canonical fit's; the voxels without a response spread over the library; pRFPlot's
    HRF title; the memory figures."""
    from mrpytools.analysis.prf.driver import pRF
    from mrpytools.analysis.prf.hrflibrary import LIBRARY_SIZE
    from mrpytools.plot.prfplot import HRF_TITLE, prf_plot
    flat = P.flat()
    subject, folder = state["subject"], state["folder"]
    v = _view_on_roi(folder, "pRF")
    try:
        params = pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
        params.saveName = "pRFlibrary"
        params.pRFFit.hrfType = "GLMsingle library"
        params.pRFFit.verbose = 0.0
        assert pRF(v, params, n_workers=WORKERS) is not None
    finally:
        close_session()
    assert "under the saveName `pRFlibrary`" in flat
    a, d, ov = _fits(folder, "pRFlibrary")
    assert [o.name for o in a.overlays][4:] == ["hrfIndex"] and LIBRARY_SIZE == 20
    _a0, _d0, ov0 = _fits(folder, "pRF")
    resp = subject.responding & np.isfinite(ov["r2"])
    roi = np.isfinite(ov0["r2"])
    hrf = ov["hrfIndex"]
    assert set(np.unique(hrf[resp]).tolist()) == {7.0, 8.0}
    assert len(np.unique(hrf[roi & ~subject.responding & np.isfinite(hrf)])) > 8
    assert np.abs(ov["r2"][resp] - ov0["r2"][resp]).max() < 0.01
    assert "chose its HRF 7 or 8 for every responding voxel of the ROI, with r2 within 0.01 of " \
           "the canonical fit's" in flat
    # voxels whose r2 is 0 (here, of this run; never NaN: fit._constant_scaled): voxels without a
    # response whose fit ended where the prediction is flat -- a pRF outside the stimulus' disc (a
    # few of its widths beyond its edge) or narrower than a pixel of the stimulus image ("If
    # something goes wrong")
    from mrpytools.io.matfile import loadmat
    stimulus = loadmat(os.path.join(folder, "Etc", "261204_stim01.mat"))["stimulus"]
    edge = float(stimulus.maxRadius)
    pixel = float(np.diff(np.asarray(d.stimX, float)[:2, 0])[0])
    vox = P.analysis_voxels(d)
    params = np.asarray(d.params, float)
    r2_all = np.array([ov["r2"][tuple(c[k] for c in vox)] for k in range(params.shape[1])])
    assert not np.isnan(r2_all).any()
    for k in np.flatnonzero(~(r2_all > 0)):
        assert not subject.responding[tuple(c[k] for c in vox)]
        assert P.flat_prediction(params[:3, k], edge, pixel), params[:3, k]
    assert "a pRF outside the stimulus or smaller than a pixel of the stimulus image" in flat
    assert "the model explains nothing, and the threshold on r2 hides them" in flat
    v = _view_on_roi(folder, "pRFlibrary")
    try:
        spec = prf_plot(v, 1, 1, *P.VOXEL, show=False)
    finally:
        close_session()
    k = int(hrf[tuple(c - 1 for c in P.VOXEL)])
    assert spec.panels[2].title == HRF_TITLE % (k, 20) and HRF_TITLE == "HRF %i of %i (GLMsingle)"
    assert '("HRF k of 20 (GLMsingle)")' in flat
    assert round(7623 * 20 * 640 * 4 / 1e6) == 390 and round(7623 * 20 * 1244 * 4 / 1e9, 2) == 0.76
    assert "390 MB for the example's 640 frames (7623 pRFs × 20 HRFs × 640 frames × 4 bytes) " \
           "and 0.76 GB for a concatenation of 1244 frames" in flat


# ----------------------------------------------------------------------------------------------
# continuing an analysis
# ----------------------------------------------------------------------------------------------
def test_continue_after_adding_slice_10(state, headless_ui):
    """Slice 10 added to the ROI on the Averages group's co (ROI > Add > Polygon around each
    coloured region -- the responding voxels of slice 10 --, saved), then on the Concatenation
    group Analysis > pRF Analysis (v2) with the analysis shown: 'Continue existing analysis?'
    answered as the tutorial says, then nothing else asked; the messages quoted; the merged
    analysis holds the old 128 voxels' fits unchanged and the 128 new ones."""
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf.driver import pRF
    from mrpytools.core import prefs
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.roi import commands as RC
    flat = P.flat()
    subject, folder = state["subject"], state["folder"]
    _a0, d0, _ov0 = _fits(folder, "pRF")
    before = _by_voxel(d0)
    prefs.set_pref("pRFNumWorkers", float(WORKERS), save=False)
    P.register_prf_plugin()
    v = _view_on_roi(folder)
    try:
        view_set(v, "curGroup", "Averages")
        load_analysis(v, "corAnal/corAnal.mat")
        co = np.asarray(view_get(v, "overlayData", 1, view_get(v, "overlayNum", "co")), float)
        P.draw_regions(v, P.SLICE_ADDED, P.REGIONS)
        RC.cmd_save_rois(v, "selected")
        view_set(v, "curGroup", "Concatenation")
        load_analysis(v, "pRFAnal/pRF.mat")
        dialogs = P.Dialogs(headless_ui, [(G.CONTINUE_TITLE, {"continueAnalysis": 1.0,
                                                               "continueWhich": "pRF",
                                                               "restrict": "ROI: visual"})])
        n = len(headless_ui.messages)
        assert pRF(v) is not None
        dialogs.done()
    finally:
        close_session()
    z = P.SLICE_ADDED - 1
    coloured = {(int(i), int(j), z) for i, j in zip(*np.nonzero(np.nan_to_num(co[:, :, z]) >= 0.3))}
    responding = {t for t in map(tuple, subject.voxels.tolist()) if t[2] == z}
    # (the polygons go round every coloured voxel: the responding ones, and a voxel without a
    # response that passed 0.3 by chance next to a block, tutorial 6's step 5)
    assert responding <= coloured <= P.region_voxels([P.SLICE_ADDED], P.REGIONS)
    assert "choose the **Averages** group, where co shows the coloured regions (step 3)" in flat
    info = dialogs.seen[0][1]
    assert [row[0] for row in info] == ["continueAnalysis", "continueWhich", "restrict"]
    said = [m.strip("\n") for m in headless_ui.messages[n:]]
    for line in ("(pRF) Dropping 128 voxels that have been already computed",
                 "(pRF) Computing gaussian fits using nelder-mead for 128 voxels",
                 "(saveAnalysis) Merging with old analysis"):
        assert line in said, line
    assert '"(pRF) Dropping 128 voxels that have been already computed"' in flat
    assert '"(saveAnalysis) Merging with old analysis"' in flat
    _a, d, _ov = _fits(folder, "pRF")
    after = _by_voxel(d)
    assert len(after) == 256 and "256 voxels in the example" in flat
    assert all(np.array_equal(after[k], before[k]) for k in before)
    assert set(after) - set(before) == P.region_voxels([P.SLICE_ADDED], P.REGIONS)
