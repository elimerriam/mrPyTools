"""Tests for analysis/coranal.py (the corAnal driver) on the synthetic session of test_interrogators."""

import os

import numpy as np
import pytest

from mrpytools.analysis.coranal import cor_anal, default_coranal_params
from mrpytools.analysis.reconcile import coranal_reconcile_params
from mrpytools.analysis.signalproc import compute_coranal
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile

from test_interrogators import DIMS, JUNK, NCYC, NFR, sess  # noqa: F401


@pytest.fixture
def fresh(sess, monkeypatch):  # noqa: F811
    """The session without its prefabricated analysis (so corAnal creates the first one)."""
    v, data = sess
    v.s.analyses = []
    v.s.curAnalysis = None
    v.s.loadedAnalyses = []
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    return v, data


def _params(recompute=1.0, ncycles=NCYC, detrend="Linear", trig="Cosine"):
    p = default_coranal_params("Raw")
    p.recompute = np.array([[recompute]])
    p.ncycles = np.array([[float(ncycles)]])
    p.detrend = np.array([[detrend]], dtype=object)
    p.trigonometricFunction = np.array([[trig]], dtype=object)
    return p


def test_cor_anal_computes_installs_and_saves(fresh):
    v, data = fresh
    progress = []
    params = cor_anal(v, _params(), progress=lambda t, f: progress.append(f))
    assert params.groupName == "Raw" and progress[-1] == 1.0 and len(progress) == DIMS[2]
    assert view_get(v, "analysisName") == "corAnal" and view_get(v, "overlayNames") == ["co", "amp", "ph"]
    a = view_get(v, "analysis")
    assert a.type == "corAnal" and a.overlayInterpFunction == "corAnalInterp" and a.guiFunction == "corAnalGUI"
    from mrpytools.plugins.registry import analysis_type_of, check_analysis_struct
    assert analysis_type_of(a).name == "corAnal" and check_analysis_struct(a) == []
    co, amp, ph = (view_get(v, "overlay", i) for i in (1, 2, 3))
    assert co.interrogator == "corAnalPlot" and co.groupName == "Raw"
    np.testing.assert_allclose(co.range, [[0, 1]]); np.testing.assert_allclose(ph.range, [[0, 2 * np.pi]])
    assert co.colormap.shape == (256, 3) and amp.colormap.shape == (256, 3)
    # the numbers: the voxel with the planted 2 % cosine of phase 0.7
    c, am, p = (np.asarray(o.data[0, 0]) for o in (co, amp, ph))
    assert c.shape == DIMS and am.shape == DIMS
    assert am[1, 2, 1] == pytest.approx(2.0, abs=0.05) and p[1, 2, 1] == pytest.approx(0.7, abs=0.15)
    assert am[2, 2, 1] == pytest.approx(1.0, abs=0.15) and p[2, 2, 1] == pytest.approx(0.2, abs=0.3)
    # identical to computing that voxel directly (x fastest voxel order, junk frames removed)
    ts = data[1, 2, 1, JUNK:JUNK + NFR].astype(float)
    ec, ea, ep, _ = compute_coranal(ts, NCYC, "Linear", "Divide by mean", "Cosine")
    assert (c[1, 2, 1], am[1, 2, 1], p[1, 2, 1]) == pytest.approx((float(ec), ea, ep), abs=1e-6)
    assert amp.range[0, 0] == pytest.approx(np.nanmin(am)) and amp.range[0, 1] == pytest.approx(np.nanmax(am))
    # saved
    path = os.path.join(view_get(v, "datadir"), "corAnal", "corAnal.mat")
    saved = matfile.loadmat(path)["corAnal"]
    assert saved.name == "corAnal" and [o.name for o in matfile.as_list(saved.overlays)] == ["co", "amp", "ph"]


def test_second_run_keeps_unrecomputed_scans(fresh):
    v, _ = fresh
    cor_anal(v, _params())
    first = np.asarray(view_get(v, "overlay", 2).data[0, 0]).copy()
    p2 = cor_anal(v, _params(recompute=0.0, ncycles=0))               # nothing recomputed: merge keeps the old
    np.testing.assert_allclose(np.asarray(view_get(v, "overlay", 2).data[0, 0]), first)
    assert np.ravel(p2.recompute)[0] == 1 and np.ravel(p2.ncycles)[0] == NCYC          # old params carried over
    assert str(np.ravel(p2.trigonometricFunction)[0]) == "Cosine"                         # (MATLAB loses this)
    n_analyses = view_get(v, "numberofAnalyses")
    cor_anal(v, _params(trig="Sine", detrend="Highpass"))
    assert view_get(v, "numberofAnalyses") == n_analyses                                  # same name: replaced
    ph = np.asarray(view_get(v, "overlay", 3).data[0, 0])
    assert ph[1, 2, 1] == pytest.approx((0.7 - np.pi / 2) % (2 * np.pi), abs=0.15)         # sine phase = cos phase - pi/2


def test_zero_cycles_skips_the_scan_and_dialog_hook(fresh, monkeypatch):
    v, _ = fresh
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    cor_anal(v, _params(ncycles=0))
    assert any("ncycles set to 0" in w for w in warned)
    assert np.all(np.isnan(np.asarray(view_get(v, "overlay", 1).data[0, 0])))
    # no params: the dialog hook decides; None cancels
    monkeypatch.setattr(mlr, "coranal_dialog", lambda group, seed: None)
    assert cor_anal(v) is None
    seen = []
    monkeypatch.setattr(mlr, "coranal_dialog", lambda group, seed: seen.append(group) or _params(ncycles=NCYC))
    cor_anal(v)
    assert seen == ["Raw"] and np.nanmax(np.asarray(view_get(v, "overlay", 2).data[0, 0])) > 1
    assert cor_anal(v, just_get_params=True, default_params=True).recompute.sum() == 0     # no compute
    monkeypatch.setattr(mlr, "coranal_dialog", None)
    p = cor_anal(v, just_get_params=True)                                                  # no GUI: reconciled old params
    assert np.ravel(p.ncycles)[0] == NCYC


@pytest.mark.session
def test_recompute_reproduces_the_stored_coranal(session_dir, monkeypatch):
    """PLAN Phase 6 acceptance: recomputing the Retinotopy scans with the stored parameters gives the
    stored co/amp/ph (co is single precision in MATLAB: <= 1e-6; amp/ph <= 1e-9)."""
    from mrpytools.analysis.coranal import _skeleton, compute_correlation_analysis
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        names = [g.name for g in matfile.as_list(mlr.groups)]
        path = os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat")
        if "Retinotopy" not in names or not os.path.isfile(path):
            pytest.skip("no Retinotopy corAnal in this session")
        from mrpytools.io import session as session_io
        old = session_io.load_analysis_file(path)
        g = names.index("Retinotopy") + 1
        v = new_view()
        view_set(v, "curGroup", g)
        params, _ = coranal_reconcile_params("Retinotopy", old.params)
        n = int(np.size(params.recompute))
        reports = []
        for scan in range(1, n + 1):
            if not os.path.isfile(view_get(v, "tseriesPathStr", scan, g)):
                pytest.skip(f"time series of scan {scan} not available")
            p = params.copy(deep=False)
            p.recompute = np.array([[1.0 if s == scan else 0.0 for s in range(1, n + 1)]])
            co, amp, ph = (_skeleton(k, n) for k in ("co", "amp", "ph"))
            compute_correlation_analysis(v, p, co, amp, ph)
            for new, name, tol in ((co, "co", 1e-6), (amp, "amp", 1e-9), (ph, "ph", 1e-9)):
                stored = next(o for o in matfile.as_list(old.overlays) if o.name == name)
                want = np.asarray(matfile.as_list(stored.data)[scan - 1], dtype=float)
                got = np.asarray(new.data[0, scan - 1], dtype=float)
                assert got.shape == want.shape
                both = ~(np.isnan(got) | np.isnan(want))
                assert np.array_equal(np.isnan(got), np.isnan(want)), f"{name} scan {scan}: NaN patterns differ"
                err = float(np.max(np.abs(got[both] - want[both]))) if both.any() else 0.0
                reports.append(f"scan {scan} {name}: max |diff| = {err:.3g}")
                assert err <= tol, "; ".join(reports)
        print("\n" + "\n".join(reports))
    finally:
        mlr.reset()
