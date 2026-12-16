"""The port's own rfType 'gaussian-elliptical' on the application side of pRF (v2): the driver's
overlays and messages (analysis/prf/driver.py), Continue and saveAnalysis' Merge (merge.py),
pRFGUI's rfType list (analysis/prf/gui.py) and pRFPlot (plot/prfplot.py) -- on the mini session
cut from the 7T retinotopy session (test_prf_driver.py make_mini_session: a few voxels of Raw
scan 1 in tmp_path; the real session is only read). The fitting core (models.py pRF_elliptical,
fit.py) has its own tests (test_prf_elliptical.py). Existing rfTypes keep their four overlays and
values (test_existing_rftypes_keep_their_four_overlays; and, with the source before the
elliptical model -- or before the GLMsingle HRF library -- given in MRPY_PRF_SOURCE_BEFORE,
test_differential_against_the_source_before: the old driver in another process on the same
session, everything compared)."""

import os
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, loadmat
from test_prf_driver import (_add_roi, _assert_same_struct, _continue_params, _spy_spawn,
                             _timeless, make_mini_session, quick_params)

ELL = "gaussian-elliptical"
LM = "levenberg-marquardt"
#: the overlays of a 'gaussian-elliptical' analysis, in order
NAMES = ["r2", "polarAngle", "eccentricity", "rfHalfWidth", "sigmaRatio", "theta",
         "radialDeviation"]
NOISE_WARNING = D.ELLIPTICAL_NOISE_WARNING % "(pRF)"
SAVE_NOTE = D.ELLIPTICAL_SAVE_NOTE % "(pRF)"
#: the mini session's scan (make_mini_session's box)
DIMS = (3, 2, 2)


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def _ellipse():
    return M.model_by_name("pRF_elliptical")


def _overlays(a) -> dict:
    return {o.name: np.asarray(o.data[0, 0], dtype=float) for o in as_list(a.overlays)}


def _assert_model_values(a, d):
    """At every voxel of the analysis' d: polarAngle and eccentricity cart2pol of its centre,
    rfHalfWidth and the model's own overlays the model's overlay_values of its parameters -- bit
    for bit --; NaN at every other voxel (r2, the fit's, is not computed again here)."""
    ov = _overlays(a)
    lin = np.ravel(d.linearCoords).astype(int) - 1
    P = np.asarray(d.params, dtype=float)
    want = {name: np.full(len(lin), np.nan) for name in NAMES[1:]}
    for k in range(len(lin)):
        pa, ecc = M.cart2pol(P[0, k], P[1, k])
        want["polarAngle"][k], want["eccentricity"][k] = pa, ecc
        for name, value in _ellipse().overlay_values(P[:, k], pa).items():
            want[name][k] = value
    for name in NAMES[1:]:
        flat = ov[name].ravel(order="F")
        np.testing.assert_array_equal(flat[lin], want[name], err_msg=name)
        rest = np.ones(flat.size, bool)
        rest[lin] = False
        assert np.all(np.isnan(flat[rest])), name
    # (rfHalfWidth the equal-area SD rfWidth*sqrt(sigmaRatio); theta and radialDeviation in
    # degrees, NaN for a circle)
    np.testing.assert_allclose(ov["rfHalfWidth"].ravel(order="F")[lin], P[2] * np.sqrt(P[3]),
                               rtol=1e-15)
    np.testing.assert_array_equal(ov["sigmaRatio"].ravel(order="F")[lin], P[3])
    theta = ov["theta"].ravel(order="F")[lin]
    assert np.all((theta[P[3] > 1] >= -90) & (theta[P[3] > 1] < 90))
    assert np.all(np.isnan(theta[P[3] == 1]))


def _run(v, params, n_workers=1, save=False):
    """pRF on the view: (d, the view's analysis, messages said, warnings)."""
    said, warns = [], []
    mlr.disp, mlr.warn = said.append, warns.append
    try:
        d = D.pRF(v, params, n_workers=n_workers, save=save)
    finally:
        del mlr.disp, mlr.warn
    return d, view_get(v, "analysis"), said, warns


# ----------------------------------------------------------------------------------------------
# the overlays
# ----------------------------------------------------------------------------------------------
def test_overlay_specs():
    """A model's own overlays follow pRF.m's four, with the four's fields, interrogator pRFPlot
    and merge function pRFMergeParams: sigmaRatio [1 4], clip [1 inf], cool(256); theta and
    radialDeviation (degrees) [-90 90], hsv(256) -- an axial angle: -90 and 90 the same
    orientation, the same colour. Only pRF_elliptical has any; every model's own overlay has its
    display settings; the model files' overlay_values is params[2], the fit's std pRF.m stores."""
    ovs = D.prf_overlays("Raw", 2, "03-Dec-2026 12:00:00", extra=_ellipse().extra_overlays)
    assert [o.name for o in ovs] == NAMES
    assert all(list(o.keys()) == list(ovs[0].keys()) for o in ovs)
    assert all(o.interrogator == "pRFPlot" and o.mergeFunction == "pRFMergeParams"
               and o.function == "pRF" and o.reconcileFunction == "defaultReconcileParams"
               and o.groupName == "Raw" and o.data.shape == (1, 2) for o in ovs)
    sr, th, rd = ovs[4:]
    assert np.array_equal(sr.range, [[1.0, 4.0]]) and np.array_equal(sr.clip, [[1.0, np.inf]])
    assert np.array_equal(sr.colormap, mlab.cool(256)) and sr.colormapType == "normal"
    for o in (th, rd):
        assert np.array_equal(o.range, [[-90.0, 90.0]]) and np.array_equal(o.clip,
                                                                            [[-90.0, 90.0]])
        assert np.array_equal(o.colormap, mlab.hsv(256)) and o.colormapType == "normal"
    # pRF.m's four as they were (test_prf_driver.py test_overlays_as_matlab)
    four = D.prf_overlays("Raw", 2, "03-Dec-2026 12:00:00")
    for a, b in zip(four, ovs[:4]):
        _assert_same_struct(a, b)
    assert D.overlay_names("pRF_elliptical") == tuple(NAMES)
    for name in M.MODEL_FILES.values():
        model = M.model_by_name(name)
        assert all(n in D.EXTRA_OVERLAY_SPECS for n in model.extra_overlays)
        if name != "pRF_elliptical":
            assert D.overlay_names(model) == D.OVERLAY_NAMES
    for name in ("pRF_DoG_CSS", "pRF_divNorm"):
        assert D.overlay_names(name) == D.OVERLAY_NAMES
    with pytest.raises(ValueError, match="EXTRA_OVERLAY_SPECS"):
        D.prf_overlays("Raw", 1, "", extra=("noSuchOverlay",))
    rng = np.random.default_rng(3)
    for name in ("pRF_gaussian", "pRF_gaussianhdr", "pRF_css", "pRF_diffGaussian",
                 "pRF_divGaussian", "pRF_DoG_CSS", "pRF_divNorm"):
        model = M.model_by_name(name)
        p = rng.normal(size=len(model.param_names))
        fp = MatStruct(rfType="x", timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0.0,
                       amplitudeRatio=None, timelag2=None, tau2=None, exponent2=None)
        assert model.overlay_values(p, 0.3) == {"rfHalfWidth": model.get_fit_params(fp, p).std}


# ----------------------------------------------------------------------------------------------
# the driver
# ----------------------------------------------------------------------------------------------
def test_elliptical_analysis_and_workers(tmp_path, prf_session_dir, monkeypatch):
    """pRF with 'gaussian-elliptical' (levenberg-marquardt, quick prefit) on the mini session's
    12 voxels: the analysis has seven overlays in order -- pRF.m's four, then sigmaRatio, theta,
    radialDeviation --, agreeing with the registration; every voxel's values are the model's
    overlay_values of its d.params (rfHalfWidth the equal-area SD); d as for the other rfTypes,
    with the five parameters. Two worker processes give exactly what one gives: d, every overlay,
    every message and warning (the noise warning -- levenberg-marquardt fits too --, no save
    note: not saved)."""
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins.registry import check_analysis_struct
    pRFv2.register()
    spawned = _spy_spawn(monkeypatch)
    runs = []
    for nw in (1, 2):
        v = make_mini_session(str(tmp_path / f"s{nw}"), prf_session_dir, scans=(1,))
        runs.append(_run(v, quick_params(v, [1], rfType=ELL, algorithm=LM), n_workers=nw))
        close_session()
        S.clear_stim_cache()
    assert spawned == [2]
    d, a, said, warns = runs[0]
    assert check_analysis_struct(a) == []
    assert [o.name for o in as_list(a.overlays)] == NAMES
    assert list(d.keys()) == ["ver", "linearCoords", "params", "stim", "stimX", "stimY",
                              "stimT", "concatInfo", "paramsInfo", "r", "canonicalModel",
                              "mrpytoolsProvenance", "r2"]
    assert d.params.shape == (5, 12)
    assert [str(s) for s in M.param_names(d.paramsInfo.paramNames)] == [
        "x", "y", "rfWidth", "sigmaRatio", "theta"]
    _assert_model_values(a, d)
    np.testing.assert_array_equal(d.r2, _overlays(a)["r2"])
    assert np.any(d.params[3] > 1.05)                       # (shapes were fitted, not circles)
    assert warns == [NOISE_WARNING]
    d2, a2, said2, warns2 = runs[1]
    for f in ("params", "r", "linearCoords", "r2"):
        np.testing.assert_array_equal(d[f], d2[f], err_msg=f)
    _assert_same_struct(d.canonicalModel, d2.canonicalModel)
    for o1, o2 in zip(as_list(a.overlays), as_list(a2.overlays)):
        assert o1.name == o2.name
        np.testing.assert_array_equal(o1.data[0, 0], o2.data[0, 0], err_msg=o1.name)
    assert _timeless(said) == _timeless(said2) and warns == warns2


def test_continue_merges_the_model_overlays(tmp_path, prf_session_dir):
    """A first run on a ROI saves pRF.mat (in the copy) with the seven overlays; Continue on the
    other voxels (pRFGUI's: the old params, restrict None, the voxels computed) fits them with
    the same model and saveAnalysis' Merge joins every overlay -- the model's own as the four:
    the new run's value where it has one, the file's elsewhere --; the merged d's voxels all
    carry the model's values; the file holds the merged analysis. Each run says the save note
    and then the noise warning, once each (levenberg-marquardt fits too)."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    params = quick_params(v, [1], rfType=ELL, algorithm=LM)
    params.restrict = "ROI: part"
    d1, a1, _said, warns = _run(v, params, save=True)
    assert warns == [SAVE_NOTE, NOISE_WARNING] and d1.params.shape == (5, 4)
    path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
    saved = loadmat(path)["pRF"]
    assert [o.name for o in as_list(saved.overlays)] == NAMES
    old = _overlays(a1)
    for name, data in _overlays(saved).items():
        np.testing.assert_array_equal(data, old[name], err_msg=name)
    # Continue: prepare, compute, install (to see the new run's values before the merge)
    warns = []
    mlr.warn = warns.append
    job = D.prepare_prf(v, _continue_params(v), n_workers=1)
    assert warns == [SAVE_NOTE, NOISE_WARNING] and job.scans[0].model == "pRF_elliptical"
    result = D.compute_prf(job, lambda f=None, t=None: None, lambda: False)
    sres = result.scans[1]
    assert sorted(sres["vals"]) == sorted(NAMES) and sres["x"].size == 8
    d2 = D.install_prf(v, result)
    assert d2.params.shape == (5, 8)
    assert not set(np.ravel(d2.linearCoords)) & set(np.ravel(d1.linearCoords))
    merged = view_get(v, "analysis")
    assert [o.name for o in as_list(merged.overlays)] == NAMES
    xi, yi, zi = (sres[c].astype(int) - 1 for c in ("x", "y", "z"))
    got = _overlays(merged)
    for name in NAMES:
        new = np.full(DIMS, np.nan)
        new[xi, yi, zi] = sres["vals"][name]
        np.testing.assert_array_equal(got[name], np.where(np.isnan(new), old[name], new),
                                      err_msg=name)
    md = merged.d[0, 0]
    assert sorted(np.ravel(md.linearCoords)) == list(range(1, 13)) and md.params.shape == (5, 12)
    _assert_model_values(merged, md)
    saved = loadmat(path)["pRF"]
    assert [o.name for o in as_list(saved.overlays)] == NAMES
    for name, data in _overlays(saved).items():
        np.testing.assert_array_equal(data, got[name], err_msg=name)
    np.testing.assert_array_equal(saved.d[0, 0].params, md.params)


def test_one_analysis_never_mixes_models(tmp_path, prf_session_dir):
    """Continuing a 'gaussian' analysis with rfType 'gaussian-elliptical', or an elliptical one
    with 'gaussian', is refused before anything is computed, saying why; saveAnalysis' Merge of a
    'gaussian' analysis into a file holding an elliptical one refuses (pRFMergeParams'
    ModelMismatch, said) -- the files unchanged, the view's analysis keeping its own overlays."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    warns = []
    mlr.warn = warns.append
    params = quick_params(v, [1], prefitOnly=1.0)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
    before = open(path, "rb").read()
    cont = _continue_params(v)
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.rfType = ELL
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
    assert "pRF_gaussian.m (rfType 'gaussian')" in warns[0] and "pRF_elliptical.m" in warns[0]
    assert open(path, "rb").read() == before
    # an elliptical analysis, continued with 'gaussian'
    ell = quick_params(v, [1], rfType=ELL, prefitOnly=1.0)
    ell.restrict = "ROI: part"
    ell.saveName = "pRFell"
    D.pRF(v, ell, n_workers=1)
    assert [o.name for o in as_list(view_get(v, "analysis").overlays)] == NAMES
    ell_path = os.path.join(root, "Raw", "pRFAnal", "pRFell.mat")
    ell_before = open(ell_path, "rb").read()
    cont = _continue_params(v)
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.rfType = "gaussian"
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
    assert "pRF_elliptical.m (rfType 'gaussian-elliptical')" in warns[0]
    assert "pRF_gaussian.m" in warns[0]
    # saveAnalysis' Merge of a 'gaussian' analysis 'pRFell' into the elliptical file
    g = quick_params(v, [1], prefitOnly=1.0)
    g.saveName = "pRFell"
    D.pRF(v, g, n_workers=1, save=False)
    warns.clear()
    assert save_analysis(v, "pRFell", method="Merge") is None
    assert len(warns) == 1 and warns[0].startswith("(pRFMergeParams) Not merged")
    assert "pRF_elliptical.m" in warns[0] and "pRF_gaussian.m" in warns[0]
    assert open(ell_path, "rb").read() == ell_before and open(path, "rb").read() == before
    assert [o.name for o in as_list(view_get(v, "analysis").overlays)] == list(D.OVERLAY_NAMES)


def test_the_two_messages(tmp_path, prf_session_dir):
    """Said once per run, at the end of prepare (mlr.warn: the GUI's status bar and command
    window): the save note when the run saves its analysis (MATLAB's pRFPlot and Continue cannot
    use it; MATLAB loads it and shows its overlays), then -- last, the one the status bar keeps
    -- the noise warning whenever 'gaussian-elliptical' fits, with every algorithm (not for a
    prefit-only run, whose fits are circles); nothing for the other rfTypes. The noise warning
    recommends no algorithm (needles come with noise under each of them: docs/differences.md)
    and names the simulation tool; it ends with the floor sentence (ELLIPTICAL_FLOOR_SENTENCE),
    the only part that names algorithms: levenberg-marquardt and nelder-mead-bnd keep the minor
    SD at one stimulus pixel or more by default, the constraint dialog can lower that minimum,
    nelder-mead ignores constraints. A whole run: each once -- no worker and no install says
    them again."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "one", [[2, 1, 1]])
    warns = []
    mlr.warn = warns.append

    def prepared(save=True, **fit):
        warns.clear()
        p = quick_params(v, [1], **fit)
        p.restrict = "ROI: one"
        assert D.prepare_prf(v, p, save=save, n_workers=1) is not None
        return list(warns)

    for alg in ("nelder-mead", LM, "nelder-mead-bnd"):        # (pRFGUI's default: nelder-mead)
        assert prepared(rfType=ELL, algorithm=alg) == [SAVE_NOTE, NOISE_WARNING], alg
        assert prepared(save=False, rfType=ELL, algorithm=alg) == [NOISE_WARNING], alg
    assert prepared(rfType=ELL, prefitOnly=1.0) == [SAVE_NOTE]
    assert prepared(save=False, rfType=ELL, prefitOnly=1.0) == []
    for rf in G.MATLAB_RF_TYPES:
        assert not {NOISE_WARNING, SAVE_NOTE} & set(prepared(rfType=rf)), rf
    for words in ("MATLAB's pRFPlot (a voxel's figure) and its Continue cannot use the analysis",
                  "pRF_divNorm", "MATLAB loads it and shows its overlays"):
        assert words in SAVE_NOTE, words
    assert "neither fit nor read" not in SAVE_NOTE
    for words in ("noise elongates fitted pRFs, with every algorithm", "needles",
                  "tools/prf_elliptical_recovery.py"):
        assert words in NOISE_WARNING, words
    floor = D.ELLIPTICAL_FLOOR_SENTENCE
    assert floor and NOISE_WARNING.endswith(". " + floor) and not floor.endswith(".")
    assert D.ELLIPTICAL_NOISE_WARNING.endswith(floor)
    for algorithm in ("levenberg-marquardt", "nelder-mead"):
        assert algorithm not in NOISE_WARNING[:-len(floor)], algorithm
    for words in ("levenberg-marquardt and nelder-mead-bnd keep the minor SD at one stimulus "
                  "pixel or more", "the constraint dialog can lower that minimum",
                  "nelder-mead ignores constraints"):
        assert words in floor, words
    warns.clear()
    p = quick_params(v, [1], rfType=ELL, verbose=1.0)
    p.restrict = "ROI: one"
    d = D.pRF(v, p, n_workers=1)
    assert d.params.shape == (5, 1)
    assert warns.count(NOISE_WARNING) == 1 and warns.count(SAVE_NOTE) == 1
    assert warns.index(SAVE_NOTE) < warns.index(NOISE_WARNING)


# ----------------------------------------------------------------------------------------------
# pRFGUI
# ----------------------------------------------------------------------------------------------
def test_prf_gui_lists_the_elliptical_rftype(tmp_path, prf_session_dir, monkeypatch):
    """pRFGUI's rfType popup: MATLAB's seven choices in its order, then 'gaussian-elliptical'
    (models.RF_TYPES' order; the port's 'divNorm-neural' follows it:
    tests/test_prf_divnorm_neural.py); the default stays 'gaussian'; the row's help says what the
    extra choice is -- Conv_PRF_6's parameterisation (Silson et al. 2018, corrected), in degrees;
    no claim that its theta is AFNI's on a screen (validation/afni_prf6_check.sh compares AFNI's
    images, not screens); noise
    elongates the fits with every algorithm, the threshold from the simulation tool; no
    algorithm recommended -- with no '=' (the reference test compares the 'key=value'
    options); chosen in the dialog it reaches params.pRFFit."""
    n = len(G.MATLAB_RF_TYPES)
    assert G.RF_TYPES[n] == ELL and G.RF_TYPES[:n] == G.MATLAB_RF_TYPES
    assert G.RF_TYPES == list(M.RF_TYPES)
    row = [r for r in G.fit_params_info(None) if r[0] == "rfType"][0]
    assert row[1] == G.RF_TYPES and row[1][0] == "gaussian"
    assert (" " + G.ELLIPTICAL_HELP + " ") in row[2] and "=" not in row[2]
    for words in ("mrPyTools' own", "Conv_PRF_6's parameterisation (Silson et al. 2018, "
                  "corrected), in degrees", "rfWidth", "sigmaRatio", "theta", "every algorithm",
                  "needles", "tools/prf_elliptical_recovery.py", "cannot use the analysis"):
        assert words in G.ELLIPTICAL_HELP, words
    for words in ("AFNI", "levenberg-marquardt", "neither fit nor read"):
        assert words not in G.ELLIPTICAL_HELP, words
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    assert G.pRFGUI(v=v, defaultParams=1, scanList=[1]).pRFFit.rfType == "gaussian"
    monkeypatch.setattr(mlr.ui, "params_dialog",
                        lambda title, info, defaults=None, **kw: {"rfType": ELL,
                                                                 "algorithm": LM})
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    p = G.pRFGUI(v=v)
    assert p.pRFFit.rfType == ELL and p.pRFFit.algorithm == LM


# ----------------------------------------------------------------------------------------------
# pRFPlot
# ----------------------------------------------------------------------------------------------
def _f2(x):
    return "NaN" if np.isnan(x) else "%0.2f" % x


def _voxel_of(d, k):
    lin = int(np.ravel(d.linearCoords)[k]) - 1
    return lin % DIMS[0] + 1, (lin // DIMS[0]) % DIMS[1] + 1, lin // (DIMS[0] * DIMS[1]) + 1


def _roi_voxels(v, name, r2, minr2):
    """The linear indices (0-based) of the ROI's voxels in the order pRFPlotROI draws them: its
    coordinates, those with r2 above minr2, sorted by r2 (stable)."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    coords, _ = get_roi_coordinates(v, name)
    lin = ((coords[0] - 1) + DIMS[0] * (coords[1] - 1) + DIMS[0] * DIMS[1] * (coords[2] - 1)
           ).astype(np.int64)
    r2f = np.asarray(r2, dtype=float).ravel(order="F")
    lin = lin[r2f[lin] > minr2]
    return [int(i) for i in lin[np.argsort(r2f[lin], kind="stable")]]


def _assert_centre(ov, i, cx, cy):
    """(cx, cy) is voxel i's centre from its overlays, as pRFPlotROI computes it."""
    ecc, pa = ov["eccentricity"].ravel(order="F"), ov["polarAngle"].ravel(order="F")
    assert (ecc[i] * np.cos(pa[i]), ecc[i] * np.sin(pa[i])) == (cx, cy), i


def _assert_ellipse(trace, cx, cy, major, minor, theta):
    """The trace is the ellipse of semi-axes major (along theta) and minor around (cx, cy), at
    plotCircle's 629 points."""
    u = (trace.x - cx) * np.cos(theta) + (trace.y - cy) * np.sin(theta)
    w = -(trace.x - cx) * np.sin(theta) + (trace.y - cy) * np.cos(theta)
    assert len(trace.x) == 629
    np.testing.assert_allclose((u / major) ** 2 + (w / minor) ** 2, 1.0, rtol=1e-9)
    np.testing.assert_allclose(np.max(np.abs(u)), major, rtol=1e-4)


def test_prf_plot_of_an_elliptical_voxel(tmp_path, prf_session_dir):
    """pRFPlot on a voxel of an elliptical analysis: MATLAB's title line with the voxel's
    sigmaRatio and theta (degrees, from their overlays) after rfHalfWidth; the RF panel the
    model's RF at the voxel's parameters -- elliptical_rf, bit for bit; pRFPlotROI draws each
    voxel's 1-SD ellipse at its centre, from its overlays -- at the install d.params' shape,
    rfWidth*sigmaRatio along theta and rfWidth across --, and a 'gaussian' analysis keeps
    MATLAB's title and circles of rfHalfWidth."""
    from mrpytools.plot import prfplot as PP
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    params = quick_params(v, [1], rfType=ELL, algorithm=LM)
    params.restrict = "ROI: four"
    assert _run(v, params)[3] == [NOISE_WARNING]
    a = view_get(v, "analysis")
    d = a.d[0, 0]
    ov = _overlays(a)
    P = np.asarray(d.params, dtype=float)
    k = int(np.argmax(P[3]))                                 # (the most elongated)
    assert P[3, k] > 1.05
    x, y, z = _voxel_of(d, k)
    spec = PP.prf_plot(v, 1, 1, x, y, z, [], show=False)
    r2, pa, ecc, hw, sr, th = (float(ov[n][x - 1, y - 1, z - 1]) for n in NAMES[:6])
    want = ("[%i %i %i] r^2=%0.2f polarAngle=%0.2f eccentricity=%0.2f rfHalfWidth=%0.2f "
            "sigmaRatio=%s theta=%s gaussian-elliptical [x=%0.2f y=%0.2f]" % (
                x, y, z, r2, float(PP.r2d(pa)), ecc, hw, _f2(sr), _f2(th), ecc * np.cos(pa),
                ecc * np.sin(pa)))
    assert spec.panels[0].title.split("\n")[0] == want
    assert th == _ellipse().overlay_values(P[:, k], pa)["theta"]
    rf = M.elliptical_rf(d.stimX, d.stimY, *P[:, k])
    # (the RF right side up with the stimulus' y as labels: unflipped, ydir 'normal' -- MATLAB's
    # flipud(rfModel') in axis ij with matlab=True: tests/test_prf_gui_logic.py)
    np.testing.assert_array_equal(spec.panels[1].image.data, rf.T)
    assert spec.panels[1].ydir == "normal"
    gauss = M.gaussian_rf(d.stimX, d.stimY, P[0, k], P[1, k], P[2, k])
    assert not np.allclose(rf, gauss)
    # pRFPlotROI: one ellipse per voxel with an r2 above the cutoff (0), at its centre dot, in
    # pRFPlotROI's order (by r2)
    roi = [view_get(v, "roi", view_get(v, "roiNum", "four"))]
    data = [view_get(v, "overlayData", 1, i) for i in (1, 2, 3, 4)]
    roi_spec = PP.prf_plot_roi_spec(v, roi, d, a, data[0], data[2], data[1], data[3], 0.0)
    shapes, dots = roi_spec.panels[0].traces, roi_spec.panels[1].traces
    lin = list(np.ravel(d.linearCoords).astype(int) - 1)
    order = _roi_voxels(v, "four", data[0], 0.0)
    assert len(shapes) == len(dots) == len(order) == int(np.sum(
        ov["r2"].ravel(order="F")[lin] > 0.0)) >= 2
    for i, shape, dot in zip(order, shapes, dots):
        _assert_centre(ov, i, dot.x[0], dot.y[0])
        s, ratio, theta = P[2:5, lin.index(i)]
        _assert_ellipse(shape, dot.x[0], dot.y[0], s * ratio, s, theta)
    # a 'gaussian' analysis: MATLAB's title, circles of rfHalfWidth
    g = quick_params(v, [1], prefitOnly=1.0)
    g.restrict = "ROI: four"
    g.saveName = "g"
    D.pRF(v, g, n_workers=1, save=False)
    a = view_get(v, "analysis")
    d = a.d[0, 0]
    ov = _overlays(a)
    x, y, z = _voxel_of(d, 0)
    title = PP.prf_plot(v, 1, 1, x, y, z, [], show=False).panels[0].title.split("\n")[0]
    assert "sigmaRatio" not in title and " rfHalfWidth=%0.2f gaussian [x=" % float(
        ov["rfHalfWidth"][x - 1, y - 1, z - 1]) in title
    data = [view_get(v, "overlayData", 1, i) for i in (1, 2, 3, 4)]
    roi_spec = PP.prf_plot_roi_spec(v, roi, d, a, data[0], data[2], data[1], data[3], 0.0)
    hw = ov["rfHalfWidth"].ravel(order="F")
    order = _roi_voxels(v, "four", data[0], 0.0)
    assert len(order) == len(roi_spec.panels[0].traces) > 0
    for i, shape, dot in zip(order, roi_spec.panels[0].traces, roi_spec.panels[1].traces):
        _assert_centre(ov, i, dot.x[0], dot.y[0])
        np.testing.assert_allclose(np.hypot(shape.x - dot.x[0], shape.y - dot.y[0]), hw[i],
                                   rtol=1e-12)


def test_prf_plot_fits_a_voxel_now_with_its_shape(tmp_path, prf_session_dir):
    """A voxel the elliptical analysis did not fit: pRFPlot fits it now (pRFFit's interrogator,
    the analysis' model) and every overlay gets its value there -- r2, polarAngle and
    eccentricity the fit's, rfHalfWidth (the equal-area SD, not the fit's minor SD), sigmaRatio,
    theta and radialDeviation the model's overlay_values of its parameters --, every other voxel
    unchanged; pRFPlotROI then draws its ellipse from those overlays, as every voxel's."""
    from mrpytools.analysis.prf.fit import pRFFit
    from mrpytools.plot import prfplot as PP
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "one", [[1, 1, 1]])
    params = quick_params(v, [1], rfType=ELL, algorithm=LM)
    params.restrict = "ROI: one"
    assert _run(v, params)[3] == [NOISE_WARNING]
    before = {n: np.array(view_get(v, "overlayData", 1, k)) for k, n in enumerate(NAMES, 1)}
    assert np.isnan(before["r2"][2, 1, 1])
    assert PP.prf_plot(v, 1, 1, 3, 2, 2, [], show=False) is None
    after = {n: np.array(view_get(v, "overlayData", 1, k)) for k, n in enumerate(NAMES, 1)}
    fit = pRFFit(v, 1, 1, 3, 2, 2, [], fitTypeParams=view_get(v, "analysis").params.pRFFit)
    pa = float(np.ravel(fit.polarAngle)[0])
    want = {"r2": fit.r2, "polarAngle": pa, "eccentricity": fit.eccentricity}
    want.update(_ellipse().overlay_values(np.ravel(fit.params), pa))
    mask = np.ones(DIMS, bool)
    mask[2, 1, 1] = False
    for n in NAMES:
        assert np.array_equal(after[n][2, 1, 1], float(np.ravel(want[n])[0]), equal_nan=True), n
        np.testing.assert_array_equal(after[n][mask], before[n][mask], err_msg=n)
    p = np.ravel(fit.params)
    assert p[3] != 1 and after["rfHalfWidth"][2, 1, 1] != float(np.ravel(fit.std)[0])
    # pRFPlotROI: both ellipses from the overlays -- the voxel in d with d.params' shape, the one
    # fitted now with its fit's
    _add_roi(v, "two", [[1, 1, 1], [3, 2, 2]])
    a = view_get(v, "analysis")
    d = a.d[0, 0]
    data = [view_get(v, "overlayData", 1, i) for i in (1, 2, 3, 4)]
    roi = [view_get(v, "roi", view_get(v, "roiNum", "two"))]
    roi_spec = PP.prf_plot_roi_spec(v, roi, d, a, data[0], data[2], data[1], data[3], -1.0)
    now = 2 + 1 * 3 + 1 * 6                                 # (3 2 2), 0-based linear index
    order = _roi_voxels(v, "two", data[0], -1.0)
    assert sorted(order) == [0, now] and len(roi_spec.panels[0].traces) == 2
    for i, shape, dot in zip(order, roi_spec.panels[0].traces, roi_spec.panels[1].traces):
        _assert_centre(after, i, dot.x[0], dot.y[0])
        q = np.ravel(d.params[:, 0]) if i == 0 else _ellipse().canonical_params(p)
        _assert_ellipse(shape, dot.x[0], dot.y[0], q[2] * q[3], q[2], q[4])


def _same_orientation(a, b, tol):
    """Two axial angles (radians) within ``tol`` of each other modulo pi."""
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2) <= tol


def test_prf_plot_roi_takes_the_shape_from_the_overlays(tmp_path, prf_session_dir, monkeypatch,
                                                        headless_ui):
    """pRFPlotROI's ellipses come from the interrogated scan's overlays alone -- semi-axes
    rfHalfWidth*sqrt(sigmaRatio) along theta and rfHalfWidth/sqrt(sigmaRatio) --, which at the
    install equal d.params' rfWidth*sigmaRatio, rfWidth and theta (to rounding); so a voxel
    fitted again with Shift, whose values go into the overlays only while d keeps the old fit,
    shows its new values: refitted with rfType 'gaussian' (sigmaRatio and theta NaN there) the
    circle of its new rfHalfWidth, a new shape its new ellipse (and the voxel's title the new
    shape). The overlays are pRFPlot's scan's, not the view's current scan's (here scan 2, which
    the analysis did not fit); an analysis whose model has no shape gets no ellipses."""
    from mrpytools.analysis.prf import fit as F
    from mrpytools.plot import prfplot as PP
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1, 2))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    params = quick_params(v, [1], rfType=ELL, algorithm=LM)
    params.restrict = "ROI: four"
    assert _run(v, params)[3] == [NOISE_WARNING]
    a = view_get(v, "analysis")
    d = a.d[0, 0]
    P = np.array(d.params, dtype=float)
    lin = [int(i) for i in np.ravel(d.linearCoords).astype(int) - 1]
    hw = _overlays(a)["rfHalfWidth"].ravel(order="F")
    assert PP._Ellipses.of(v, 1, M.model_by_name("pRF_gaussian")) is None
    # (scan 2, which the analysis did not fit: NaN overlays, circles at most)
    ell2 = PP._Ellipses.of(v, 2, _ellipse())
    assert ell2 is None or all(ell2.axes(i, 1.0) == (1.0, 1.0, 0.0) for i in lin)
    # at the install: the overlays' axes are d.params' shape
    ell = PP._Ellipses.of(v, 1, _ellipse())
    for k, i in enumerate(lin):
        major, minor, theta = ell.axes(i, hw[i])
        s, ratio, th = P[2:5, k]
        np.testing.assert_allclose([major, minor], [s * ratio, s], rtol=1e-13, err_msg=str(k))
        assert _same_orientation(theta, th, 1e-13) if ratio > 1 else theta == 0.0, k
    # Shift on the most elongated voxel, the parameters asked again with rfType 'gaussian'
    k = int(np.argmax(P[3]))
    assert P[3, k] > 1.05
    asked = []

    def ask(v_, **k):
        asked.append(1)
        fit = a.params.pRFFit.copy(deep=False)
        fit.rfType = "gaussian"
        return fit
    monkeypatch.setattr(F, "_ask_fit_type_params", ask)
    assert PP.prf_plot(v, 1, 1, *_voxel_of(d, k), [], shift_down=True, show=False) is None
    assert asked == [1]
    over = {n: np.array(view_get(v, "overlayData", 1, j), dtype=float).ravel(order="F")
            for j, n in enumerate(NAMES, 1)}
    assert np.isnan(over["sigmaRatio"][lin[k]]) and np.isnan(over["theta"][lin[k]])
    assert over["rfHalfWidth"][lin[k]] != hw[lin[k]]
    assert np.array_equal(view_get(v, "analysis").d[0, 0].params, P)   # (d keeps the old fit)
    # another stored voxel given a new shape in its overlays, as Shift with the elliptical
    # model would
    j = (k + 1) % len(lin)
    new = {"rfHalfWidth": 1.2, "sigmaRatio": 2.5, "theta": 30.0}
    for name, value in new.items():
        data = np.array(view_get(v, "overlayData", 1, NAMES.index(name) + 1), dtype=float)
        data[np.unravel_index(lin[j], DIMS, order="F")] = value
        view_set(v, "overlayDataReplace", data, name)
    # pRFPlot on that voxel with the ROI (pRFPlotROI shown), the view's current scan 2
    view_set(v, "curScan", 2)
    PP._ROI_STATE.clear()
    roi = [view_get(v, "roi", view_get(v, "roiNum", "four"))]
    spec = PP.prf_plot(v, 1, 1, *_voxel_of(d, j), roi)
    assert "sigmaRatio=2.50 theta=30.00" in spec.panels[0].title
    shown = [h.spec for h in headless_ui.figures if h.name == PP.ROI_WINDOW]
    assert len(shown) == 1
    shapes, dots = shown[0].panels[0].traces, shown[0].panels[1].traces
    over = {n: np.array(view_get(v, "overlayData", 1, i), dtype=float)
            for i, n in enumerate(NAMES, 1)}
    order = _roi_voxels(v, "four", over["r2"], PP._num(view_get(v, "overlayMin", "r2"), 0.0))
    assert sorted(order) == sorted(lin) and len(shapes) == len(dots) == len(order)
    hw_now = over["rfHalfWidth"].ravel(order="F")
    for i, shape, dot in zip(order, shapes, dots):
        _assert_centre(over, i, dot.x[0], dot.y[0])
        kk = lin.index(i)
        if kk == k:                                     # (refitted with 'gaussian': a circle)
            np.testing.assert_allclose(np.hypot(shape.x - dot.x[0], shape.y - dot.y[0]),
                                       hw_now[i], rtol=1e-12)
        elif kk == j:                                   # (the new shape, not d.params')
            root = np.sqrt(2.5)
            _assert_ellipse(shape, dot.x[0], dot.y[0], 1.2 * root, 1.2 / root, np.deg2rad(30.0))
            assert abs(1.2 * root - P[2, kk] * P[3, kk]) > 1e-3
        else:
            _assert_ellipse(shape, dot.x[0], dot.y[0], P[2, kk] * P[3, kk], P[2, kk], P[4, kk])


# ----------------------------------------------------------------------------------------------
# existing rfTypes unchanged
# ----------------------------------------------------------------------------------------------
def test_existing_rftypes_keep_their_four_overlays(tmp_path, prf_session_dir):
    """Every rfType of MATLAB's pRFGUI keeps pRF.m's four overlays, rfHalfWidth the fit's std --
    params[2], bit for bit -- (the prefit-only fit, and 'gaussian' fitted with
    levenberg-marquardt); none of the elliptical model's messages."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    warns = []
    mlr.warn = warns.append
    runs = [(rf, {"prefitOnly": 1.0}) for rf in G.MATLAB_RF_TYPES] + [("gaussian",
                                                                       {"algorithm": LM})]
    for rf, fit in runs:
        p = quick_params(v, [1], rfType=rf, **fit)
        p.restrict = "ROI: four"
        d = D.pRF(v, p, n_workers=1, save=False)
        a = view_get(v, "analysis")
        assert [o.name for o in as_list(a.overlays)] == list(D.OVERLAY_NAMES), rf
        lin = np.ravel(d.linearCoords).astype(int) - 1
        hw = _overlays(a)["rfHalfWidth"].ravel(order="F")[lin]
        np.testing.assert_array_equal(hw, np.asarray(d.params, dtype=float)[2], err_msg=rf)
    assert not {NOISE_WARNING, SAVE_NOTE} & set(warns)


#: the src folder of a copy of mrPyTools from before 'gaussian-elliptical' (2026-12-03) -- or
#: from before the GLMsingle HRF library (2026-12-03, later) --, for
#: test_differential_against_the_source_before (which skips without it)
SOURCE_BEFORE = os.environ.get("MRPY_PRF_SOURCE_BEFORE")

#: the differential test's runs, one code for both sources -- exec'd by the old source's process
#: and by this one: ``run_all(runs)`` -> [(d, the view's analysis, messages, warnings)] for runs
#: (root, params, workers, save, matlab, cont): ``cont`` continues the previous run's analysis
#: in its view (pRFGUI's 'Continue existing analysis?': the analysis' params, restrict None,
#: mergeAnalysis, its voxels as computedVoxels; ``params`` unused), else a new view on the
#: session opened again. The pRFv2 plugin is registered first, as the GUI does: saveAnalysis'
#: Merge needs its merge function (pRFMergeParams).
_RUNS = r'''
def run_all(runs):
    import numpy as np
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    out = []
    v = None
    for k, (root, params, nw, save, matlab, cont) in enumerate(runs):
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
            d = D.pRF(v, params, n_workers=nw, save=save, matlab=matlab)
        finally:
            del mlr.disp, mlr.warn
        out.append((d, view_get(v, "analysis"), said, warns))
        if k + 1 == len(runs) or not runs[k + 1][5]:
            close_session()
    return out
'''

#: the old driver's runs, in a process of their own (argv: the configuration's pickle, the
#: results' pickle). It checks that it imported the source it was given and that this source is
#: one from before 'gaussian-elliptical' -- or from before the GLMsingle HRF library (2026-12-03,
#: which left the driver and every existing value as they were: these runs compare them, the
#: canonical HRF throughout) --: pointed at the current src, the test would compare the code with
#: itself and pass whatever the code does.
_CHILD = r"""
import importlib.util, os, pickle, sys
cfg = pickle.load(open(sys.argv[1], "rb"))
import mrpytools
here = os.path.realpath(mrpytools.__file__)
assert here.startswith(os.path.realpath(cfg["src"]) + os.sep), here
from mrpytools.analysis.prf import models as M
before_ellipse = "gaussian-elliptical" not in M.RF_TYPES and not hasattr(M, "elliptical_rf")
before_library = importlib.util.find_spec("mrpytools.analysis.prf.hrflibrary") is None
assert before_ellipse or before_library, (
    "MRPY_PRF_SOURCE_BEFORE is not the source before 'gaussian-elliptical' or before the "
    "GLMsingle HRF library: " + here)
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import HeadlessUI
mlr.install_ui(HeadlessUI())
exec(cfg["code"])
pickle.dump(run_all(cfg["runs"]), open(sys.argv[2], "wb"))
"""


def _assert_same(a, b, where="", skip=("date",)):
    """``a`` and ``b`` equal throughout -- structs (their fields in order), struct arrays,
    cells, arrays (dtype, shape, values; NaN equal NaN), numbers, strings -- but the fields named
    in ``skip`` (the dates of the analysis and its overlays: when each run was prepared)."""
    if isinstance(a, MatStruct):
        assert isinstance(b, MatStruct) and list(a.keys()) == list(b.keys()), where
        for k in a.keys():
            if k not in skip:
                _assert_same(a[k], b[k], f"{where}.{k}", skip)
    elif isinstance(a, dict):                                   # (loadmat's variables)
        assert isinstance(b, dict) and sorted(a) == sorted(b), where
        for k in a:
            _assert_same(a[k], b[k], f"{where}[{k!r}]", skip)
    elif isinstance(a, MatStructArray):
        assert isinstance(b, MatStructArray) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(as_list(a), as_list(b))):
            _assert_same(x, y, f"{where}({i + 1})", skip)
    elif isinstance(a, np.ndarray) and a.dtype == object:
        assert isinstance(b, np.ndarray) and b.dtype == object and a.shape == b.shape, where
        for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
            _assert_same(x, y, f"{where}{{{i + 1}}}", skip)
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, where
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), where
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{where}[{i}]", skip)
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), where
    else:
        assert type(a) is type(b) and a == b, (where, a, b)


def without_record(x):
    """An analysis, a returned d -- or loadmat's variables -- without the provenance records
    (core/provenance.py: each scan's d.mrpytoolsProvenance since 2026-12-16; a params record
    from 2026-12-15): what a comparison with a source from before the record, or with MATLAB's
    analyses, takes."""
    from mrpytools.core.provenance import without_records
    return without_records(x)


@pytest.mark.skipif(not SOURCE_BEFORE, reason="MRPY_PRF_SOURCE_BEFORE (the src folder of the "
                    "code before 'gaussian-elliptical' or before the GLMsingle library) not set")
def test_differential_against_the_source_before(tmp_path, prf_session_dir, monkeypatch):
    """The driver as it was before 'gaussian-elliptical' (MRPY_PRF_SOURCE_BEFORE: its src -- the
    old process checks that it imported that source and that it has no 'gaussian-elliptical';
    or, since the GLMsingle HRF library of 2026-12-03, a source before that library, which it
    checks as well: these runs, all with the canonical HRF, then show the driver and its values
    unchanged by it), in a process of its own, and this one, on copies of the same mini session
    (12 voxels of Raw
    scans 1 and 2, and their concatenation by concatTSeries' defaults), seventeen runs, the quick
    prefit unless said: on Raw scan 1 'gaussian' with nelder-mead (saved: pRF.mat), with
    levenberg-marquardt (two workers), with nelder-mead-bnd (verbose) and with nelder-mead-bnd
    and the full prefit; 'gaussian-hdr' with levenberg-marquardt (one worker; and on 8 voxels,
    two workers); 'gaussian-css' with nelder-mead; 'gaussian-diffs' and 'gaussian-divs' (verbose)
    with levenberg-marquardt; 'gaussian-DoG-CSS' prefit only (saved: pRFdog.mat), prefit only
    with matlab=True (MATLAB's divNorm), and with levenberg-marquardt; 'divNorm' with
    levenberg-marquardt; 'gaussian-css' with levenberg-marquardt on 4 voxels (saved: pRFcss.mat)
    and its Continue (pRFGUI's: the other 8 voxels, two workers, saveAnalysis' Merge into
    pRFcss.mat); on the concatenation 'gaussian' with levenberg-marquardt (saved) and
    'gaussian-DoG-CSS' with levenberg-marquardt. Compared: the returned d, the view's analysis
    (its params and every overlay: data, ranges, clips, colormaps, ...), every message and
    warning in its place (the times, the process counts and the session's folder normalized)
    and the four saved files -- all the same but the dates (when each run was prepared)."""
    src = os.path.realpath(SOURCE_BEFORE)
    assert os.path.isfile(os.path.join(src, "mrpytools", "analysis", "prf", "driver.py")), src
    assert ELL in M.RF_TYPES                         # (this process: the source with the model)
    # (MATLAB's stimulus grid in this process, as the source before 2026-12-08 has it: since then
    # the reader puts x / y at the drawn pixels' centres by default -- stimulus.py, "Coordinates")
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    from mrpytools.analysis.concat import concat_tseries
    new_root, old_root = str(tmp_path / "new"), str(tmp_path / "old")
    v = make_mini_session(new_root, prf_session_dir, scans=(1, 2))
    cp = concat_tseries(v, just_get_params=True, default_params=True, scan_list=[1, 2])
    concat_tseries(v, cp)
    close_session()
    shutil.copytree(new_root, old_root)
    # (the voxels a run fits, without a ROI -- the old process opens the session with none: the
    # rest dropped as a continued analysis' computed voxels)
    def some(params, n):
        params.computedVoxels = np.empty((1, 1), dtype=object)
        params.computedVoxels[0, 0] = np.arange(n + 1, 13, dtype=float).reshape(1, -1)
        return params

    def named(params, name):
        params.saveName = name
        return params

    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    open_session(new_root)
    v = new_view()
    groups = {g: int(view_get(v, "groupNum", g)) for g in ("Raw", str(cp.newGroupName))}

    def in_group(group, **fit):
        view_set(v, "curGroup", groups[group])
        params = quick_params(v, [1], **fit)
        assert params.groupName == group
        return params
    q = lambda **fit: in_group("Raw", **fit)                     # noqa: E731
    cq = lambda **fit: in_group(str(cp.newGroupName), **fit)     # noqa: E731
    configs = [                                      # (params, workers, save, matlab, continue)
        (q(), 1, True, False, False),                                 # gaussian, nelder-mead
        (q(algorithm=LM), 2, False, False, False),                    # two workers
        (some(q(algorithm="nelder-mead-bnd", verbose=1.0), 4), 1, False, False, False),
        (some(q(rfType="gaussian-hdr", algorithm=LM), 4), 1, False, False, False),
        (some(q(rfType="gaussian-css"), 4), 1, False, False, False),
        (some(q(rfType="gaussian-diffs", algorithm=LM), 4), 1, False, False, False),
        (some(q(rfType="gaussian-divs", algorithm=LM, verbose=1.0), 4), 1, False, False, False),
        (named(q(rfType="gaussian-DoG-CSS", prefitOnly=1.0), "pRFdog"), 1, True, False, False),
        (q(rfType="gaussian-DoG-CSS", prefitOnly=1.0), 1, False, True, False),   # divNorm
        (some(q(rfType="gaussian-DoG-CSS", algorithm=LM), 2), 1, False, False, False),
        (some(q(rfType="divNorm", algorithm=LM), 2), 1, False, False, False),
        (some(q(algorithm="nelder-mead-bnd", quickPrefit=0.0), 4), 1, False, False, False),
        (some(q(rfType="gaussian-hdr", algorithm=LM), 8), 2, False, False, False),
        (named(some(q(rfType="gaussian-css", algorithm=LM), 4), "pRFcss"), 1, True, False, False),
        (None, 2, True, False, True),                                 # its Continue: Merge
        (cq(algorithm=LM), 1, True, False, False),                    # the concatenation
        (some(cq(rfType="gaussian-DoG-CSS", algorithm=LM), 2), 1, False, False, False),
    ]
    close_session()
    cfg = tmp_path / "cfg.pkl"
    res = tmp_path / "old.pkl"
    with open(cfg, "wb") as f:
        pickle.dump({"src": src, "code": _RUNS,
                     "runs": [(old_root,) + c for c in configs]}, f)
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
    assert spawned == [2, 2, 2]                      # (the three runs with two workers)

    def norm(lines, root):
        # (saveAnalysis' 'Saving <file>...done', said since 2026-12-07, left out: the source
        # before does not say it)
        return [s.replace(root, "<root>") for s in _timeless(lines)
                if not (s.startswith("Saving ") and s.endswith("...done"))]

    assert len(new) == len(old) == len(configs) == 17
    for k, ((d1, a1, s1, w1), (d0, a0, s0, w0)) in enumerate(zip(new, old)):
        _assert_same(without_record(d1), d0, f"run {k}: d")
        _assert_same(without_record(a1), a0, f"run {k}: analysis")
        assert [o.name for o in as_list(a1.overlays)] == list(D.OVERLAY_NAMES)
        assert norm(s1, new_root) == norm(s0, old_root), k
        assert [w.replace(new_root, "<root>") for w in w1] == \
            [w.replace(old_root, "<root>") for w in w0], k
    # (what the runs were meant to be: the Continue merged into the file's 4 voxels -- the view's
    # analysis and the file --, the concatenation's two runs)
    assert new[14][0].params.shape[1] == 8 and new[14][3] == []
    merged = loadmat(os.path.join(new_root, "Raw", "pRFAnal", "pRFcss.mat"))["pRFcss"]
    for a in (new[14][1], merged):
        assert sorted(np.ravel(a.d[0, 0].linearCoords)) == list(range(1, 13))
    assert int(np.ravel(new[15][0].concatInfo.n)[0]) == 2 and new[15][0].params.shape[1] == 12
    for group, name in (("Raw", "pRF.mat"), ("Raw", "pRFdog.mat"), ("Raw", "pRFcss.mat"),
                        (str(cp.newGroupName), "pRF.mat")):
        _assert_same(without_record(loadmat(os.path.join(new_root, group, "pRFAnal", name))),
                     loadmat(os.path.join(old_root, group, "pRFAnal", name)), name)
