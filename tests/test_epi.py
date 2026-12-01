"""Tests for Plots > Display EPI Images (plot/epi.py, mlrDisplayEPI.m): the composed images (hist
clipping, scaling, montage, titles) recomputed independently, the dialog's rows and the
display-all rules, warping, the cache, reading on demand, movies and closing -- for a passed-in
volume, a NIfTI file, a synthetic session and (read-only) the example 7T session. The MATLAB
comparison is tests/test_spikes_reference.py (suite 'spikes')."""

import math
import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr, open_session, close_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import epi as E
from mrpytools.plugins import registry as R


# ==============================================================================================
# independent recomputations
# ==============================================================================================
def _hist_by_comparison(y, n):
    """hist(y, n) counted with comparisons: bin k holds (xx(k), xx(k+1)], the first bin also
    the minimum (no double lies strictly between x and x + eps(x), so this is hist.m's
    eps-shifted histc); the edges linspace's, ``lo + ((0:n)*(hi - lo))/n`` -- MATLAB R2025b's
    hist (mlab.hist_edges: the user's mralign_check run of 2026-12-01)."""
    y = np.ravel(y)
    y = y[~np.isnan(y)]
    lo, hi = y.min(), y.max()
    if lo == hi:
        lo, hi = lo - math.floor(n / 2) - 0.5, hi + math.ceil(n / 2) - 0.5
    w = (hi - lo) / n
    xx = np.array([lo + (k * (hi - lo)) / n for k in range(n + 1)])
    xx[0], xx[-1] = lo, hi
    cnt = np.zeros(n, dtype=int)
    for v in y:
        k = 0
        while k < n - 1 and v > xx[k + 1]:
            k += 1
        cnt[k] += 1
    return cnt, xx[:-1] + w / 2


def _expected_epi(img):
    """mlrDisplayEPIDispImage's clipping and scaling, step by step."""
    img = np.array(img, dtype=float)
    cnt, val = _hist_by_comparison(img, 100)
    good = np.flatnonzero(cnt > img.size / 1000)
    lo, hi = (val[good.min()], val[good.max()]) if good.size else (0.0, 0.0)
    img[img < lo] = lo
    img[img > hi] = hi
    if hi - lo > 0:
        img = 255 * (img - lo) / (hi - lo)
    return img


def _montage(planes):
    n = planes.shape[2]
    m = int(math.ceil(math.sqrt(n)))
    h, w = planes.shape[:2]
    out = np.zeros((h * m, w * m))
    for k in range(n):
        i, j = divmod(k, m)
        out[i * h:(i + 1) * h, j * w:(j + 1) * w] = planes[:, :, k]
    return out


@pytest.fixture
def vol():
    """10 x 8 x 5 slices x 7 frames of integers (many on hist's bin edges), a few NaNs and two
    outliers that the clipping removes."""
    rng = np.random.default_rng(11)
    v = np.round(rng.normal(500, 60, (10, 8, 5, 7)))
    v[0, 0, :, :] = np.nan
    v[3, 4, 2, 1] = 5000.0
    v[5, 5, 1, 3] = -3000.0
    return v


# ==============================================================================================
# the pieces
# ==============================================================================================
def test_hist_counts_are_matlab_hist():
    """( ] bins: a value on an interior edge counts in the bin below; the minimum in the first
    bin; a constant vector gets unit bins around its value; NaNs are not counted."""
    cnt, centres = E.hist_counts(np.arange(11.0), 10)
    np.testing.assert_array_equal(cnt, [2, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(centres, np.arange(0.5, 10, 1.0))
    cnt, centres = E.hist_counts(np.array([3.0, 3.0, np.nan]), 4)
    np.testing.assert_array_equal(cnt, [0, 0, 2, 0])
    np.testing.assert_array_equal(centres, [1.0, 2.0, 3.0, 4.0])
    cnt, _ = E.hist_counts(np.full(3, np.nan), 5)
    np.testing.assert_array_equal(cnt, np.zeros(5))
    rng = np.random.default_rng(0)
    for y in (np.round(rng.normal(0, 30, 400)), rng.random(300), np.arange(-7.0, 93.0)):
        got = E.hist_counts(y, 100)
        want = _hist_by_comparison(y, 100)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])


def test_clip_scale_and_montage(vol):
    img = vol[:, :, 2, 1]
    out, lo, hi = E.epi_clip(img)
    np.testing.assert_array_equal(out, _expected_epi(img))
    assert np.isnan(out[0, 0]) and np.nanmax(out) == 255.0 and np.nanmin(out) == 0.0
    flat, lo, hi = E.epi_clip(np.full((3, 3), 7.0))
    assert lo == hi == 7.0 and np.all(flat == 7.0)               # nothing to scale
    nothing, lo, hi = E.epi_clip(np.full((2, 2), np.nan))
    assert lo == hi == 0.0 and np.all(np.isnan(nothing))
    planes = np.arange(2 * 3 * 5, dtype=float).reshape(2, 3, 5)
    np.testing.assert_array_equal(E.montage(planes), _montage(planes))
    assert E.montage(planes).shape == (6, 9) and np.all(E.montage(planes)[4:, 3:] == 0)
    assert E.matlab_squeeze(np.zeros((4, 1, 1, 6))).shape == (4, 6)
    assert E.matlab_squeeze(np.zeros((1, 1, 5))).shape == (5, 1)
    assert E.matlab_squeeze(np.zeros((1, 3))).shape == (1, 3)


def test_image_cache_is_bounded_by_count_and_memory():
    c = E.ImageCache(n=3, max_bytes=10 * 8)
    for k in range(4):
        c.add(k, np.full(2, float(k)))
    assert len(c) == 3 and c.find(0) is None and c.find(1)[0] == 1.0
    c.add(9, np.zeros(4))                  # 32 bytes: 2 and 3 go first (1 was used last)
    assert c.find(2) is None and c.find(1) is not None and c.nbytes <= 80
    c.add("big", np.zeros(11))             # larger than the bound: not kept
    assert "big" not in c
    with pytest.raises(ValueError):
        c.find(1)[0] = 5.0                 # kept read-only
    c.clear()
    assert len(c) == 0 and c.nbytes == 0


def test_nifti_header_text_keeps_matlabs_percent_i():
    hdr = MatStruct(dim=np.array([[4.0], [64], [64], [30], [100], [1], [1], [1]]),
                    pixdim=np.array([[1.0], [2.5], [2.5], [3.0], [1.5], [0], [0], [0]]),
                    qform44=np.diag([2.5, 2.5, 3.0, 1.0]), sform44=np.eye(4), qform_code=1.0,
                    sform_code=0.0)
    lines = E.nifti_header_text(hdr).split("\n")
    assert lines[0] == "dim:64 64 30 100 "
    assert lines[1] == "pixdim:2.500000e+00 2.500000e+00 3 1.500000e+00 "
    assert lines[2] == "++++++++++++++++++++++++++ qform ++++++++++++++++++++++++++"
    assert lines[3] == "2.500000\t0.000000\t0.000000\t0.000000"
    assert lines[7] == "qformCode: 1" and lines[-1] == "sformCode: 0"


def test_deselect_rules():
    p = dict(displayAllScans=1, displayAllSlices=1, displayAllFrames=1)
    assert E.deselect("slice", p)["displayAllSlices"] == 0
    assert E.deselect("allExceptSlice", p) == dict(p, displayAllScans=0, displayAllFrames=0)
    assert E.deselect("allExceptFrame", p) == dict(p, displayAllScans=0, displayAllSlices=0)
    assert E.deselect("allExceptScan", p) == dict(p, displayAllFrames=0, displayAllSlices=0)
    assert E.deselect("frame", p)["displayAllFrames"] == 0
    assert E.deselect("scan", p)["displayAllScans"] == 0
    assert "displayAllScans" not in E.deselect("allExceptSlice", {"displayAllSlices": 1})


# ==============================================================================================
# a passed-in volume
# ==============================================================================================
def test_volume_display(vol, headless_ui):
    """mlrDisplayEPI(data): the dialog (scanNum not editable, no scan rows), the first image in
    the named window 'mlrDisplayEPI', the composed numbers for one image, all slices and all
    frames, and the titles."""
    d = E.mlr_display_epi(vol)
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args[0] == "Displaying passed in volume" and call.kwargs["modal"] is False
    names = [r[0] for r in d.params_info()]
    assert names == ["scanNum", "sliceNum", "sliceNumMovie", "displayAllSlices", "frameNum",
                     "frameNumMovie", "displayAllFrames"]
    assert d.params == {"scanNum": 1.0, "sliceNum": 1.0, "sliceNumMovie": 0,
                        "displayAllSlices": 0, "frameNum": 1.0, "frameNumMovie": 0,
                        "displayAllFrames": 0}
    h = headless_ui.figures[-1]
    assert h.name == "mlrDisplayEPI" and h is d.handle
    panel = h.spec.panels[0]
    assert panel.image.direct and panel.image.cmap == "gray" and panel.equal and panel.axis_off
    np.testing.assert_array_equal(panel.image.data, _expected_epi(vol[:, :, 0, 0]))
    assert panel.title == "Scan: 1 slice 1/5 frame 1/7"
    d.dialog_callback(dict(d.params, sliceNum=3.0, frameNum=4.0))
    np.testing.assert_array_equal(h.spec.panels[0].image.data, _expected_epi(vol[:, :, 2, 3]))
    assert h.spec.panels[0].title == "Scan: 1 slice 3/5 frame 4/7"
    d.dialog_callback(dict(d.params, displayAllSlices=1, frameNum=2.0))
    np.testing.assert_array_equal(h.spec.panels[0].image.data,
                                  _montage(_expected_epi(vol[:, :, :, 1])))
    assert h.spec.panels[0].title == "Scan: 1 slice 1:5 frame 2/7"
    d.dialog_callback(dict(d.params, displayAllFrames=1))       # unticks displayAllSlices
    assert d.params["displayAllSlices"] == 0
    np.testing.assert_array_equal(h.spec.panels[0].image.data,
                                  _montage(_expected_epi(vol[:, :, 2, :])))
    assert h.spec.panels[0].title == "Scan: 1 slice 3/5 frame 2/7"
    d.dialog_callback(dict(d.params, frameNum=5.0))           # a frame unticks displayAllFrames
    assert d.params["displayAllFrames"] == 0
    # values beyond the scan are clamped (the dialog's maximum is the largest scan's)
    img, title = d.compose(dict(d.params, sliceNum=9.0, frameNum=99.0))
    assert title == "Scan: 1 slice 5/5 frame 7/7"
    d.close()
    assert h.closed and d.closed and len(d.cache) == 0


def test_only_short_scans_offer_all_frames():
    d = E.mlr_display_epi(np.zeros((2, 2, 1, 500)), show=False)
    assert "displayAllFrames" not in [r[0] for r in d.params_info()]
    assert "displayAllFrames" not in d.params
    img, title = d.compose(d.params)
    assert title == "Scan: 1 slice 1/1 frame 1/500"
    assert "displayAllFrames" in E.mlr_display_epi(np.zeros((2, 2, 1, 499)), show=False).params


def test_bad_arguments(tmp_path, headless_ui):
    assert E.mlr_display_epi(str(tmp_path / "nothing.nii")) is None
    assert headless_ui.messages[-1] == ("(mlrDisplayEPI) Could not open file %s"
                                        % str(tmp_path / "nothing.hdr"))
    assert E.mlr_display_epi({"not": "data"}) is None
    assert headless_ui.messages[-1] == ("(mlrDisplayEPI) First argument must be a valid view, "
                                        "filename, or data")


def test_file_display_and_header(tmp_path, vol, headless_ui):
    """mlrDisplayEPI(filename): read slice by slice from the file (also a .nii, which MATLAB's
    setext(v,'hdr') turns away), the 'Display nifti header' button in a text window."""
    pd = np.ones((8, 1))
    pd[1:5, 0] = (2.5, 2.5, 3.0, 1.5)
    h = MatStruct(pixdim=pd, qform44=np.diag([2.5, 2.5, 3.0, 1.0]), qform_code=1.0,
                  sform44=np.diag([2.5, 2.5, 3.0, 1.0]), sform_code=1.0)
    path = str(tmp_path / "epi.nii")
    nifti.write_nifti(path, vol.astype(np.float32), h, "float32")
    d = E.mlr_display_epi(path)
    assert d.params_info()[-1][0] == "displayNifitHdr"
    np.testing.assert_array_equal(d.handle.spec.panels[0].image.data,
                                  _expected_epi(vol[:, :, 0, 0].astype(np.float32)))
    text = d.show_header()
    call = headless_ui.calls_to("text_window")[-1]
    assert call.args[0] == text and call.kwargs["title"] == "Nifti header: epi.nii"
    assert text.split("\n")[1].startswith("pixdim:2.500000e+00 2.500000e+00 3 1.500000e+00")
    read = []
    real = d.src.read
    d.src.read = lambda *a: read.append(a) or real(*a)
    d.dialog_callback(dict(d.params, displayAllSlices=1, frameNum=6.0))
    assert read == [(1, (1, 5), (6, 6))]                   # one frame of every slice, no more
    d.close()


# ==============================================================================================
# a view
# ==============================================================================================
def _session(root, datas, monkeypatch, translations=None, junk=0):
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for i, dat in enumerate(datas, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = (2.0, 2.0, 3.0)
        pd[4, 0] = 1.5
        q = np.diag([2.0, 2.0, 3.0, 1.0])
        s = q.copy()
        if translations is not None:
            s[:3, 3] = translations[i - 1]
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=s,
                      sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{i:02d}.nii"), np.asarray(dat, np.float32), h,
                          "float32")
    with monkeypatch.context() as m:
        m.setattr(mlr, "warn", lambda msg: None)
        sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
        gp.update(description=[f"scan{i}" for i in range(1, len(datas) + 1)],
                  junkFrames=[junk] * len(datas), nFrames=[d.shape[3] - junk for d in datas])
        mr_init(sp, gp, home_dir=root)
    open_session(root)
    return new_view()


@pytest.fixture
def three_scans(tmp_path, monkeypatch, vol):
    """Three scans: 10 x 8 x 5 x 7, 10 x 8 x 4 x 9 and 6 x 8 x 5 x 7 (a smaller image), the
    second shifted by 2 mm in x (scan2scan not the identity)."""
    rng = np.random.default_rng(5)
    d2 = np.round(rng.normal(300, 40, (10, 8, 4, 9)))
    d3 = np.round(rng.normal(800, 90, (6, 8, 5, 7)))
    v = _session(str(tmp_path / "s"), [vol, d2, d3], monkeypatch,
                 translations=[(0, 0, 0), (2.0, 0, 0), (0, 0, 0)])
    yield v, [vol.astype(np.float32).astype(float), d2, d3]
    mlr.reset()


def test_view_display_rows_and_scans(three_scans, headless_ui):
    """mlrDisplayEPI(v): the scan rows (number, description, movie, all scans), slices up to
    the largest scan, the warp rows (a scan2scan is not the identity); scanDescription follows
    scanNum; all scans side by side, a smaller one padded with NaN."""
    v, datas = three_scans
    d = E.mlr_display_epi(v)
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "EPI images for Raw"
    names = [r[0] for r in d.params_info()]
    assert names == ["scanNum", "scanDescription", "scanNumMovie", "displayAllScans",
                     "sliceNum", "sliceNumMovie", "displayAllSlices", "frameNum",
                     "frameNumMovie", "displayAllFrames", "warp", "warpBaseScan"]
    rows = {r[0]: r for r in d.params_info()}
    assert "minmax=[1 3]" in rows["scanNum"] and "minmax=[1 5]" in rows["sliceNum"]
    assert "minmax=[1 9]" in rows["frameNum"] and "contingent=warp" in rows["warpBaseScan"]
    assert d.params["scanDescription"] == "scan1"
    d.dialog_callback(dict(d.params, scanNum=2.0, sliceNum=4.0, frameNum=9.0))
    assert d.params["scanDescription"] == "scan2"
    panel = d.handle.spec.panels[0]
    np.testing.assert_array_equal(panel.image.data, _expected_epi(datas[1][:, :, 3, 8]))
    assert panel.title == "Scan: 2 slice 4/4 frame 9/9"
    d.dialog_callback(dict(d.params, displayAllScans=1, sliceNum=2.0, frameNum=3.0))
    planes = np.full((10, 8, 3), np.nan)
    planes[:, :, 0] = datas[0][:, :, 1, 2]
    planes[:, :, 1] = datas[1][:, :, 1, 2]
    planes[:6, :, 2] = datas[2][:, :, 1, 2]
    np.testing.assert_array_equal(d.handle.spec.panels[0].image.data,
                                  _montage(_expected_epi(planes)))
    # frame 8 exists only in scan 2: the others' planes are left out (scan 1's as NaN)
    img, _ = d.compose(dict(d.params, displayAllScans=1, sliceNum=1.0, frameNum=8.0, scanNum=2.0))
    assert img.shape == (20, 16)
    d.close()


def test_warping_preview(three_scans, headless_ui):
    """warp: the frame's volume warped with swapXY * scan2scan * swapXY (warpAffine3 works in
    yx) into the warp base scan's dimensions, NaN outside, mrGetPref('interpMethod'); all
    slices of the base scan; an identity scan2scan reads the scan as it is."""
    from mrpytools.analysis.registration import warp_affine3
    v, datas = three_scans
    d = E.mlr_display_epi(v)
    p = dict(d.params, scanNum=2.0, sliceNum=3.0, frameNum=5.0, warp=1, warpBaseScan=1.0)
    d.dialog_callback(p)
    swap = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    m = view_get(v, "scan2scan", 1, 1, 2, 1)
    assert not np.array_equal(m, np.eye(4))
    warped = warp_affine3(datas[1][:, :, :, 4], swap @ m @ swap, np.nan, 0, "nearest",
                          (10, 8, 5))
    np.testing.assert_array_equal(d.handle.spec.panels[0].image.data,
                                  _expected_epi(warped[:, :, 2]))
    assert headless_ui.messages[-1] == ("Warping scan 2 to match scan 1 with transformation "
                                        "using nearest")
    assert headless_ui.messages[-5] == "[%0.2f %0.2f %0.2f %0.2f]" % tuple((swap @ m @ swap)[0])
    d.dialog_callback(dict(d.params, displayAllSlices=1))
    np.testing.assert_array_equal(d.handle.spec.panels[0].image.data,
                                  _montage(_expected_epi(warped)))      # 5 slices: scan 1's
    d.dialog_callback(dict(d.params, scanNum=3.0, displayAllSlices=0))  # identity: unwarped
    np.testing.assert_array_equal(d.handle.spec.panels[0].image.data,
                                  _expected_epi(datas[2][:, :, 2, 4]))
    d.close()


def test_cache_and_reading_on_demand(three_scans):
    """A composed image comes from the cache the second time; every read is of the slices and
    frames shown, never the whole series."""
    v, _ = three_scans
    d = E.mlr_display_epi(v, show=False)
    reads = []
    real = d.src._read
    d.src._read = lambda scan, sl, fr: reads.append((scan, sl, fr)) or real(scan, sl, fr)
    p = dict(d.params, sliceNum=2.0, frameNum=3.0)
    first = d.compose(p)
    second = d.compose(p)
    assert reads == [(1, [2, 2], [3, 3])] and np.array_equal(first[0], second[0], equal_nan=True)
    d.compose(dict(p, displayAllFrames=1))
    d.compose(dict(p, displayAllSlices=1))
    assert reads[1:] == [(1, [2, 2], [1, 7]), (1, [1, 5], [3, 3])]
    assert len(d.cache) == 3


def test_movies_stop(three_scans, headless_ui):
    """Animate: round and round from the current value, drawing with drawnow; stopped by
    pressing the button again, by an edit, by closing the window or the dialog."""
    v, _ = three_scans
    d = E.mlr_display_epi(v)
    titles = []
    seen = {"n": 0}

    def pause(t, stop_after=6, action=None):
        seen["n"] += 1
        titles.append(d.handle.spec.panels[0].title if d.handle else None)
        if seen["n"] >= stop_after:
            (action or (lambda: setattr(d, "stop_animating", True)))()
    d.pause = pause
    d.animate("sliceNum", dict(d.params, sliceNum=4.0))
    assert [t.split(" frame")[0] for t in titles] == ["Scan: 1 slice %i/5" % k
                                                      for k in (4, 5, 1, 2, 3, 4)]
    assert not d.animating and d.params["sliceNum"] == 4.0      # (the last one drawn)
    assert any(c.kwargs.get("drawnow") for c in headless_ui.calls_to("figure_update"))
    # a press while it runs stops it (the dialog's button processes events during drawnow)
    titles.clear()
    seen["n"] = 0
    d.pause = lambda t: (pause(t, stop_after=2, action=lambda: d.animate("frameNum")))
    d.animate("frameNum", d.params)
    assert len(titles) == 2 and not d.animating
    # an edit in the dialog stops it
    seen["n"] = 0
    d.pause = lambda t: pause(t, stop_after=3, action=lambda: d.dialog_callback(
        dict(d.params, frameNum=1.0)))
    d.animate("scanNum", d.params)
    assert seen["n"] == 3 and d.params["frameNum"] == 1.0
    # closing the window stops it; the next edit opens the window again
    seen["n"] = 0
    d.pause = lambda t: pause(t, stop_after=2, action=lambda: d.handle.close())
    d.animate("frameNum", d.params)
    assert seen["n"] == 2 and d.handle is None
    d.dialog_callback(dict(d.params, sliceNum=2.0))
    assert d.handle is not None and not d.handle.closed
    # an Animate button pressed after the window was closed opens it again and runs the movie
    # (MATLAB's figure(fignum) re-creates the window)
    d.handle.close()
    assert d.handle is None
    seen["n"] = 0
    titles.clear()
    d.pause = lambda t: pause(t, stop_after=3)
    d.animate("frameNum", d.params)
    assert seen["n"] == 3 and len(titles) == 3 and None not in titles
    assert d.handle is not None and not d.handle.closed and headless_ui.figures[-1] is d.handle
    # closing the dialog (OK) stops it and closes the window
    seen["n"] = 0
    d.pause = lambda t: pause(t, stop_after=2, action=d.close)
    d.animate("frameNum", d.params)
    assert seen["n"] == 2 and d.closed and d.handle is None
    assert d.animate("frameNum", d.params) is None and d.draw(d.params) is False


def test_a_view_opened_by_the_display_is_deleted_on_close(three_scans):
    v, _ = three_scans
    d = E.mlr_display_epi(None)
    own = d.view
    assert own is not v and own.view_num == 2 and mlr.views[1] is own
    d.close()
    assert mlr.views[1] is None and mlr.views[0] is v
    d = E.mlr_display_epi(v, group_num=1)
    d.close()
    assert mlr.views[0] is v


def test_one_display_at_a_time(three_scans, vol, headless_ui):
    """MATLAB keeps one mlrDisplayEPI (a global; a second call takes over the first's dialog):
    a second display closes the first, its window and its movie."""
    v, _ = three_scans
    first = E.mlr_display_epi(v)
    h1 = first.handle
    second = E.mlr_display_epi(vol)
    assert first.closed and h1.closed and not second.closed
    assert headless_ui.figures[-1] is second.handle and second.handle.name == "mlrDisplayEPI"
    second.close()


def test_a_missing_file_leaves_no_dialog(three_scans, headless_ui):
    v, _ = three_scans
    os.remove(view_get(v, "tseriesPathStr", 1, 1))
    with pytest.raises(FileNotFoundError):
        E.mlr_display_epi(v)
    assert E._OPEN_DISPLAY is None and not headless_ui.figures


def test_menu_item(three_scans, headless_ui):
    v, _ = three_scans
    entry = R.menu_entry("plotsDisplayEPIImages")
    assert entry.concurrent and not entry.background and entry.title == "Display EPI images"
    d = entry.call(v)
    assert isinstance(d, E.EpiDisplay) and entry.done_text(d) is None
    assert headless_ui.figures[-1].name == "mlrDisplayEPI"
    d.close()


def test_the_7t_session(er_session_dir):
    """Raw scan 1 of the 7T session (int16 on disk, integer values on hist's bin edges): one
    image, all slices of a frame -- read slice range by slice range, not the series."""
    from mrpytools.io.tseries import read_tseries
    close_session()
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", 1)
        d = E.mlr_display_epi(v, show=False)
        assert d.src.n_frames[0] == 168 and d.offers_all_frames
        path = view_get(v, "tseriesPathStr", 1, 1)
        img, title = d.compose(dict(d.params, scanNum=1.0, sliceNum=26.0, frameNum=1.0))
        raw = read_tseries(path, 26, 1, nslices=52, nframes=168)
        np.testing.assert_array_equal(img, _expected_epi(raw))
        assert title == "Scan: 1 slice 26/52 frame 1/168"
        img, title = d.compose(dict(d.params, displayAllSlices=1, frameNum=100.0))
        vol = read_tseries(path, None, 100, nframes=168)
        np.testing.assert_array_equal(img, _montage(_expected_epi(vol)))
        assert img.shape == (120 * 8, 120 * 8) and title == "Scan: 1 slice 1:52 frame 100/168"
        d.close()
    finally:
        close_session()
