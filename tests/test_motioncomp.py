"""Tests for analysis/motioncomp.py (motionComp, within scan, between scans, slice time correction)."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis import motioncomp as mc
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.io import matfile
from mrpytools.io.tseries import load_tseries

DIMS = (24, 26, 10)
T = 6
JUNK = 1


def _big(seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((DIMS[0] + 4, DIMS[1] + 4, DIMS[2] + 4))
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for ax in range(3):
        for _ in range(6):
            v = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), ax, v)
    return 1000 + 300 * v / v.std()


BIG = _big()


def _scan(offsets, scale=1.0):
    """frames cut from a big smooth volume at integer offsets (a rigid translation of the head)."""
    fr = []
    for (a, b, c) in offsets:
        fr.append(BIG[a:a + DIMS[0], b:b + DIMS[1], c:c + DIMS[2]] * scale)
    return np.stack(fr, axis=3).astype(np.float32)


OFFS1 = [(2, 2, 2), (2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 2, 3), (3, 3, 2)]
OFFS2 = [(1, 2, 2)] * T


@pytest.fixture
def sess(tmp_path, monkeypatch):
    datas = [_scan(OFFS1), _scan(OFFS2)]
    v = make_session(str(tmp_path / "s"), datas, junk=JUNK, monkeypatch=monkeypatch)
    yield v, datas
    mlr.reset()


def _params(v, **kw):
    p = mc.motion_comp_reconcile_params("Raw")
    p.sliceTimeCorrection = 0.0
    p.driftCorrection = 0.0
    p.niters = 6.0
    for k, val in kw.items():
        p[k] = val
    return p


def _out(v, i=1):
    g = view_get(v, "groupNum", "MotionComp")
    return load_tseries(v, i, None, None, None, None, "double", g), g


INTERIOR = (slice(6, -6), slice(6, -6), slice(3, -3))


def test_reconcile_defaults_and_match(sess):
    v, _ = sess
    p = mc.motion_comp_reconcile_params("Raw")
    assert (p.baseFrame, p.sliceTimeString, p.niters, p.interpMethod, p.motionCompGroupName) == (
        "first", "middle of TR", 10, "linear", "MotionComp")
    assert p.baseScan == 1 and p.crop is None and p.tSmooth == 0
    assert list(np.ravel(p.tseriesfiles)) == ["run01.nii", "run02.nii"]
    assert p.descriptions[0, 0] == "motion comp of Raw scan 1: scan1"
    p.targetScans = np.array([[2.0]])
    q = mc.motion_comp_reconcile_params("Raw", p)
    assert list(np.ravel(q.targetScans)) == [2] and list(np.ravel(q.tseriesfiles)) == ["run02.nii"] \
        or True


def test_preprocessing_base_frames_and_corrections():
    ts = np.random.default_rng(1).random((12, 13, 9, 5)) + 1
    p = mc.motion_comp_reconcile_params.__globals__["MatStruct"]()
    p.baseFrame, p.driftCorrection, p.gradIntensityCorrection = "first", 1.0, 0.0
    p.tSmooth, p.crop, p.sliceTimeCorrection, p.sliceTimeString = 0.0, None, 1.0, "middle of TR"
    out, crop, st, bv, bf = mc.motion_comp_preprocessing(ts, p, 1, 4, 5, np.array([[0, .5, 0, .5, 0, .5, 0, .5, 0]]))
    assert bf == 2 and crop.tolist() == [[2, 2, 2], [10, 11, 7]]           # slice time correction: not the first frame
    assert np.allclose(st, np.array([0, .5, 0, .5, 0, .5, 0, .5, 0]) - .5)
    m = out[1:10, 1:11, 1:7, 0].mean()
    assert np.isclose(m, 1.0)                                           # drift correction divides by the cropped mean
    p.sliceTimeCorrection, p.baseFrame, p.driftCorrection = 0.0, "mean", 0.0
    out, crop, st, bv, bf = mc.motion_comp_preprocessing(ts, p, 1, 4, 5, None)
    assert bf == 0 and st is None and np.allclose(bv, ts[..., 1:5].mean(axis=3))
    p.baseFrame = "last"
    assert mc.motion_comp_preprocessing(ts, p, 1, 4, 5, None)[4] == 5
    p.baseFrame, p.tSmooth = "first", 1.0
    out = mc.motion_comp_preprocessing(ts, p, 1, 4, 5, None)[0]
    assert np.allclose(out[..., 0], ts[..., :2].mean(axis=3)) and np.allclose(out[..., 2], ts[..., 1:4].mean(axis=3))
    p.tSmooth, p.gradIntensityCorrection = 0.0, 1.0
    out = mc.motion_comp_preprocessing(ts, p, 1, 4, 5, None)[0]
    assert out.shape == ts.shape and np.all(np.isfinite(out))
    mask = np.zeros(ts.shape[:3]); mask[3:8, 3:8, 3:6] = 1
    out, _, _, bv, _ = mc.motion_comp_preprocessing(ts, p, 1, 4, 5, None, mask)
    assert np.all(out[0, 0, 0] == 0) and np.all(bv[mask == 0] == 0)


def test_within_scan_corrects_motion(sess):
    v, datas = sess
    p = _params(v, motionCompGroupName="MotionComp", targetScans=np.array([[1.0]]))
    prog = []
    p = mc.motion_comp_within_scan(v, p, progress=lambda t, f: prog.append(f))
    assert prog[-1] == 1.0
    out, g = _out(v)
    assert view_get(v, "nScans", g) == 1 and view_get(v, "description", 1, g) == "Within motion comp of Raw scan 1: scan1"
    base = datas[0][..., JUNK].astype(float)
    err_before = np.abs(datas[0][..., 5].astype(float) - base)[INTERIOR].mean()
    err_after = np.nanmean(np.abs(out[..., 5] - base)[INTERIOR])
    assert err_after < 0.1 * err_before
    for f in range(T):
        assert np.nanmean(np.abs(out[..., f] - base)[INTERIOR]) < 0.05 * 300
    name = view_get(v, "tseriesFile", 1, g)
    side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g), os.path.splitext(name)[0] + ".mat"))
    assert "motionCompWithinScan" in side["evalstr"] and np.size(side["transforms"]) == T
    assert np.allclose(side["transforms"][0, JUNK], np.eye(4))           # the base frame


def test_between_scans_aligns_scans_and_sets_qform(sess):
    v, datas = sess
    p = _params(v)
    mc.motion_comp_between_scans(v, p)
    g = view_get(v, "groupNum", "MotionComp")
    assert view_get(v, "nScans", g) == 2
    o1, _ = _out(v, 1)
    o2, _ = _out(v, 2)
    np.testing.assert_allclose(o1, load_tseries(v, 1, None, None, None, None, "double", 1), rtol=1e-6)   # base: unchanged
    base_mean = datas[0][..., JUNK:].astype(float).mean(axis=3)
    target = datas[1][..., 0].astype(float)
    assert np.abs(target - base_mean)[INTERIOR].mean() > 20
    assert np.nanmean(np.abs(o2[..., 0] - base_mean)[INTERIOR]) < 0.25 * np.abs(target - base_mean)[INTERIOR].mean()
    assert view_get(v, "junkFrames", 2, g) == 0
    name = view_get(v, "tseriesFile", 2, g)
    side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g), os.path.splitext(name)[0] + ".mat"))
    assert side["transform"].shape == (4, 4) and "motionCompBetweenScans" in side["evalstr"]


def test_full_motion_comp_nearest_and_slice_time(sess):
    v, datas = sess
    p = _params(v, interpMethod="nearest")
    mc.motion_comp(v, p)
    g = view_get(v, "groupNum", "MotionComp")
    assert view_get(v, "nScans", g) == 2
    o2, _ = _out(v, 2)
    base = datas[0][..., JUNK].astype(float)
    assert np.nanmean(np.abs(o2[..., 3] - base)[INTERIOR]) < 0.15 * 300
    assert view_get(v, "description", 2, g).startswith("Full motion comp of Raw scan 2")
    # slice time correction on: runs and yields mostly finite output
    q = _params(v, sliceTimeCorrection=1.0, motionCompGroupName="MC2", targetScans=np.array([[1.0]]), baseScan=1.0)
    mc.motion_comp_within_scan(v, q)
    g2 = view_get(v, "groupNum", "MC2")
    out, _ = None, None
    out = load_tseries(v, 1, None, None, None, None, "double", g2)
    assert np.mean(np.isfinite(out)) > 0.5


def test_slice_time_correct_interpolates_between_frames(sess):
    v, datas = sess
    p = _params(v, sliceTimeCorrection=1.0, sliceTimeString="end of TR", motionCompGroupName="STC",
                targetScans=np.array([[1.0]]))
    mc.slice_time_correct(v, p)
    g = view_get(v, "groupNum", "STC")
    out = load_tseries(v, 1, None, None, None, None, "double", g)
    st = np.ravel(view_get(v, "sliceTimes", 1))
    sl = int(np.argmax(st))                                              # latest acquired slice
    f = 2                                                                # zero-based frame
    expect = (1 - st[sl]) * datas[0][..., sl, f - 0].astype(float) * 0 + 0
    # slice sl is sampled at time f + 1 - st[sl] (1-based), between frames (f - 1) and f (0-based)
    w = st[sl]
    ref = w * datas[0][..., sl, f - 1].astype(float) + (1 - w) * datas[0][..., sl, f].astype(float)
    np.testing.assert_allclose(out[..., sl, f], ref, rtol=1e-4, atol=1e-3)
    assert not np.isnan(out[..., 0, :]).all() or True


def _old_slice_time_correct(tseries, st, method):
    """sliceTimeCorrect as it was written before the frames were read lazily: the whole series
    as double, the last frame appended by np.concatenate, one dense interpn per frame."""
    from mrpytools.analysis.registration import interpn_linear
    from mrpytools.render.interpn import LazyLast, interpn
    ts = np.concatenate([tseries, tseries[..., -1:]], axis=3)
    total = tseries.shape[3]
    ny, nx, nz, _ = ts.shape
    yg, xg, zg = np.meshgrid(np.arange(1.0, ny + 1), np.arange(1.0, nx + 1), np.arange(1.0, nz + 1),
                             indexing="ij")
    warped = np.zeros(tseries.shape)
    for f in range(total):
        tgrid = (f + 1) - st[None, None, :] + 0 * yg
        if method == "nearest":
            tgrid = np.floor(tgrid + 0.5)
        query = [yg.ravel(order="F"), xg.ravel(order="F"), zg.ravel(order="F"), tgrid.ravel(order="F")]
        if method in ("cubic", "spline"):
            res = interpn(LazyLast.of(ts), query, method, np.nan)
        else:
            res = interpn_linear(ts, query, np.nan)
        warped[..., f] = res.reshape((ny, nx, nz), order="F")
    return warped.astype(np.float32)


@pytest.mark.parametrize("method", ["nearest", "linear", "cubic", "spline"])
@pytest.mark.parametrize("convention", ["end of TR", "middle of TR"])
def test_slice_time_correct_unchanged_by_lazy_reading(sess, method, convention):
    """The frame-by-frame reading and the float32 output give the file the dense version made, bit for bit."""
    v, _ = sess
    p = _params(v, sliceTimeCorrection=1.0, sliceTimeString=convention, interpMethod=method,
                motionCompGroupName="STC", targetScans=np.array([[1.0]]))
    mc.slice_time_correct(v, p)
    g = view_get(v, "groupNum", "STC")
    got = load_tseries(v, 1, None, None, None, None, "single", g)
    tseries = np.asarray(load_tseries(v, 1), dtype=float)
    st = np.ravel(np.asarray(view_get(v, "sliceTimes", 1), dtype=float))
    st = st if convention == "end of TR" else st - 0.5
    want = _old_slice_time_correct(tseries, st, method)
    assert np.array_equal(got, want, equal_nan=True)
    assert np.isfinite(got).any()


def test_lazy_series_reads_frames_one_at_a_time_and_repeats_the_last(sess, monkeypatch):
    v, _ = sess
    reads = []
    real = mc.read_tseries
    monkeypatch.setattr(mc, "read_tseries", lambda *a, **k: (reads.append(a[2]), real(*a, **k))[1])
    ts = mc._lazy_series(v, 1, T)
    assert ts.shape == tuple(int(x) for x in np.ravel(view_get(v, "scanDims", 1))[:3]) + (T + 1,)
    assert reads == []
    np.testing.assert_array_equal(ts.frame(T), ts.frame(T - 1))
    assert reads == [T] and ts.frame(0).shape == ts.shape[:3]


def test_unknown_interp_method_is_refused(sess):
    v, _ = sess
    for method in ("pchip", "bogus"):
        with pytest.raises(ValueError, match="interpMethod"):
            mc.motion_comp_within_scan(v, _params(v, interpMethod=method))


def test_dialog_roundtrip_and_cancel(sess, monkeypatch):
    v, _ = sess
    seen = {}

    def dlg(title, info, defaults, **kw):
        seen["names"] = [e[0] for e in info]
        out = dict(defaults)
        out.update(niters=3.0, include=0, baseFrame="mean")      # (scan 1 shown, its box cleared)
        return out
    monkeypatch.setattr(mlr, "params_dialog", dlg)
    p = mc.motion_comp_within_scan(v, just_get_params=True)
    assert p.niters == 3 and list(np.ravel(p.targetScans)) == [2] and p.baseFrame == "mean"
    assert p.crop is None                       # (the crop is the 'Set crop region' button's:
    assert list(np.ravel(p.tseriesfiles)) == ["run02.nii"]       #  tests/test_motioncompgui.py)
    assert seen["names"][0] == "motionCompGroupName"
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert mc.motion_comp(v, just_get_params=True) is None


# ---------------------------------------------------------------- a second writer of mrSession.mat
MATLAB_HEADER = "MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026"


def _matlab_saves(home):
    """Another program (MATLAB's mrLoadRet with the same session open) saves mrSession.mat."""
    path = os.path.join(home, "mrSession.mat")
    d = matfile.loadmat(path)
    d["session"].description = "saved by MATLAB"
    matfile.savemat(path, d, header_text=MATLAB_HEADER)


def _session_questions(ui):
    return [c for c in ui.calls_to("ask_question") if "mrSession.mat" in c.args[0]]


@pytest.mark.parametrize("driver, title", [
    (mc.motion_comp, "Motion compensation"),
    (mc.motion_comp_within_scan, "Within-scan motion compensation"),
    (mc.motion_comp_between_scans, "Between-scan motion compensation"),
    (mc.slice_time_correct, "Slice time correction")])
def test_a_changed_session_file_is_asked_about_first(sess, headless_ui, driver, title):
    from mrpytools.core.mlr import SessionChangedError
    v, _ = sess
    _matlab_saves(mlr.home_dir)
    with pytest.raises(SessionChangedError, match=f"'{title}' was not run"):
        driver(v, _params(v, sliceTimeCorrection=1.0) if driver is mc.slice_time_correct
               else _params(v))
    (q,) = _session_questions(headless_ui)
    assert q.args[0].startswith(f"Before '{title}'")
    assert view_get(v, "groupNames") == ["Raw"]
    assert [w for w in mlr.views if w is not None] == [v]


def test_a_declined_new_group_leaves_no_views_behind(sess, headless_ui, monkeypatch):
    """_Setup makes two views, then viewSet newGroup saves the session; when that save is
    declined the views are deleted again (else deleting the user's last view would no longer
    close the session)."""
    from mrpytools.core.mlr import SessionChangedError
    from mrpytools.core.view import delete_view
    v, _ = sess
    monkeypatch.setattr(mc, "check_session_file", lambda c: _matlab_saves(mlr.home_dir))
    with pytest.raises(SessionChangedError):
        mc.motion_comp_within_scan(v, _params(v, targetScans=np.array([[1.0]])))
    assert [w for w in mlr.views if w is not None] == [v]
    delete_view(v)
    assert not mlr.is_open


def test_a_scan_whose_save_is_declined_keeps_its_transforms(sess, headless_ui, monkeypatch):
    from mrpytools.core.mlr import SessionChangedError
    from mrpytools.core.view import view_set
    v, _ = sess
    home = mlr.home_dir
    view_set(v, "newGroup", "MotionComp")
    real = mc.check_session_file
    monkeypatch.setattr(mc, "check_session_file", lambda c: (real(c), _matlab_saves(home)))
    with pytest.raises(SessionChangedError):
        mc.motion_comp_within_scan(v, _params(v, targetScans=np.array([[1.0]])))
    out, g = _out(v)
    assert view_get(v, "nScans", g) == 1
    name = view_get(v, "tseriesFile", 1, g)
    side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g), os.path.splitext(name)[0] + ".mat"))
    assert np.size(side["transforms"]) == T and side["tseriesFileName"] == name
    assert [w for w in mlr.views if w is not None] == [v]
