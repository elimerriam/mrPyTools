"""Tests for GLM_v2's interrogators (plot/glmv2_interrogators.py, plot/roibaseoverlay.py,
plot/hdrsinglevalue.py, plot/roiconfidence.py): synthetic sessions (tests/_session_factory.py)
whose every statistic is computed again here, independently, from the data the session was made
of; MATLAB's quirks and the data errors fixed on purpose (each with its ``matlab=True`` switch);
and the example sessions, read only."""

import math
import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import mlab
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay, isroi
from mrpytools.core.view import view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.mlab import cell_row
from mrpytools.plot import glmv2_interrogators as G

DIMS = (6, 5, 4)
NFR, JUNK = 10, 2
ANAT = (9, 8, 10)
ANAT_SFORM = np.array([[1.5, 0, 0, -1.0], [0, 1.5, 0, 0.5], [0, 0, 1.5, -2.0], [0, 0, 0, 1]])
TAL = np.array([[1.0, 0.0, 0.0, -20.0], [0.0, 0.9, 0.1, 15.0], [0.0, 0.0, 1.1, -7.0],
                [0, 0, 0, 1]])
BALL = [(2, 2, 2), (3, 2, 2), (2, 3, 2), (3, 3, 2), (2, 2, 3), (3, 3, 3), (4, 3, 3)]
SINGLE = [(5, 4, 3)]
OTHER = [(1, 1, 1), (1, 2, 1), (2, 1, 1), (5, 4, 3)]


def _to_cell(items):
    return cell_row(items)


def _scan_roi(v, voxels, name, color="red"):
    """An ROI in the scan's own voxels (the scan's xform): getROICoordinates gives ``voxels``."""
    c = np.array([[float(p[i]) for p in voxels] for i in range(3)] + [[1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.asarray(view_get(v, "scanVoxelSize"),
                                                             float).reshape(1, 3),
                           xform=np.asarray(view_get(v, "scanXform"), float), coords=c,
                           color=color, sformCode=1.0))[1]


def _series(rng, offset):
    """Two scans' time series: a baseline that differs from voxel to voxel (so that the tSNR
    differs too), noise whose size differs as well, and junk frames that are far off (they must
    be dropped)."""
    base = 100 + 40 * rng.random(DIMS)
    noise = 1 + 4 * rng.random(DIMS)
    d = base[..., None] + noise[..., None] * rng.standard_normal(DIMS + (NFR + JUNK,)) + offset
    d[..., :JUNK] += 500
    return d.astype(np.float32)


@pytest.fixture
def ses(tmp_path, monkeypatch):
    """Two scans (6 x 5 x 4, 10 frames after 2 junk frames); base 1 the first scan itself, base 2
    an anatomy (1.5 mm, another origin) with a Talairach transform; an analysis with overlays co
    (clip 0.25-1), amp and ph on both scans; three ROIs in scan voxels."""
    rng = np.random.default_rng(5)
    root = tmp_path / "s"
    raw = [_series(rng, 0.0), _series(rng, 30.0)]
    v = make_session(str(root), raw, junk=JUNK, monkeypatch=monkeypatch)
    del mlr.warn
    adir = root / "Anatomy"
    adir.mkdir()
    pd = np.ones((8, 1))
    pd[1:4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=ANAT_SFORM, qform_code=1.0,
                  sform44=ANAT_SFORM, sform_code=1.0)
    nifti.write_nifti(str(adir / "anat.nii"), rng.uniform(0, 1000, ANAT).astype(np.float32), h,
                      "float32")
    load_anat(v, "run01.nii", str(root / "Raw" / "TSeries"))
    load_anat(v, "anat.nii", str(adir))
    view_set(v, "baseVol2mag", np.eye(4), 2)
    view_set(v, "baseVol2tal", TAL, 2)
    data = {}
    for name, lo, hi in (("co", 0.0, 1.0), ("amp", 0.0, 10.0), ("ph", 0.0, 2 * np.pi)):
        data[name] = [rng.uniform(lo, hi, DIMS) for _ in range(2)]
    data["co"][0][1, 1, 1] = np.nan                       # (2,2,2) has no value
    clips = {"co": [0.25, 1.0], "amp": [0.0, 10.0], "ph": [0.0, 2 * np.pi]}
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([[lo, hi]]),
        clip=np.array([clips[n]]), data=_to_cell(data[n])))[1]
        for n, lo, hi in (("co", 0.0, 1.0), ("amp", 0.0, 10.0), ("ph", 0.0, 2 * np.pi))])
    an = isanalysis(MatStruct(name="test", groupName="Raw", type="dummy", overlays=ovs,
                              curOverlay=1.0, params=MatStruct(), d=_to_cell([None, None])))[1]
    view_set(v, "newAnalysis", an)
    view_set(v, "newROI", _scan_roi(v, BALL, "ball", "red"))
    view_set(v, "newROI", _scan_roi(v, SINGLE, "single", "green"))
    view_set(v, "newROI", _scan_roi(v, OTHER, "other", "blue"))
    view_set(v, "showROIs", "all")
    view_set(v, "clipAcrossOverlays", 0)
    view_set(v, "curBase", 1)
    yield v, data, [np.asarray(r, dtype=float)[..., JUNK:] for r in raw]
    mlr.reset()


def _roi(v, name):
    return view_get(v, "roi", view_get(v, "roiNum", name))


def _vox(voxels):
    return [tuple(int(c) for c in p) for p in voxels]


# ==============================================================================================
# the shared pieces
# ==============================================================================================
def test_num2str_row_is_matlabs():
    assert G.num2str_row([81, 133, 37]) == "81  133   37"
    assert G.num2str_row([-5, 10]) == "-5   10"           # a sign column: %5d
    assert G.num2str_row([-20, -85, 3]) == "-20  -85    3"
    assert G.num2str_row([0, 0, 0]) == "0  0  0"
    assert G.num2str_row([1.5, 2.0]) == "1.5  2"


def test_nanstd_is_the_statistics_toolboxs():
    x = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, np.nan]])
    np.testing.assert_allclose(G.nanstd(x, axis=1), [np.std([1, 2], ddof=1), 0.0])
    assert np.isnan(G.nanstd(np.array([np.nan, np.nan])))
    np.testing.assert_allclose(G.nanstd(x, axis=0), [np.std([1, 3], ddof=1), 0.0, np.nan])


def test_mask_overlay_is_maskoverlay_over_the_scan(ses):
    v, data, _ = ses
    mask, vals = G.mask_overlay(v, [1, 3], 1)
    assert mask.shape == DIMS + (2,) and vals.shape == DIMS + (2,)
    co, ph = data["co"][0], data["ph"][0]
    np.testing.assert_array_equal(vals[..., 0], co)
    np.testing.assert_array_equal(mask[..., 0], (co >= 0.25) & (co <= 1.0))   # NaN: false
    np.testing.assert_array_equal(mask[..., 1], np.ones(DIMS, bool))
    view_set(v, "clipAcrossOverlays", 1)                  # every mask the intersection
    mask, _ = G.mask_overlay(v, [3], 1)                   # (co's NaN masks nothing there)
    np.testing.assert_array_equal(mask[..., 0], ((co >= 0.25) & (co <= 1.0)) | np.isnan(co))


def test_select_in_list_follows_selectinlist(ses, monkeypatch):
    v, _, _ = ses
    seen = []

    def answer(title, items, pre=None, **kw):
        seen.append((title, list(items), list(pre or [])))
        return answers.pop(0)
    monkeypatch.setattr(mlr.ui, "select_from_list", answer)
    answers = [[2], [4], None, []]
    view_set(v, "currentROI", 3)
    assert G.select_in_list(v, "rois") == [2]
    title, items, pre = seen[-1]
    assert title == "Choose ROIs" and items == ["ball", "single", "other", "All"]
    assert pre == [3]                                       # the current ROI ticked
    assert G.select_in_list(v, "rois", "Pick", []) == [1, 2, 3]    # 'All'
    assert seen[-1][2] == []                                # given empty: nothing ticked
    assert G.select_in_list(v, "rois", None, [1, 0]) is None        # cancelled
    assert seen[-1][2] == []                                # a 0 among them: nothing ticked
    assert G.select_in_list(v, "scans", None, [1, 2]) == []        # OK with nothing chosen
    assert seen[-1][1] == ["1:scan1 (run01.nii)", "2:scan2 (run02.nii)", "All"]
    assert seen[-1][2] == [1, 2]


def test_get_rois_box_and_load_scan_rois(ses):
    v, _, raw = ses
    box, which, margin, coords = G.get_rois_box(v, [1], 0, [1, 2])
    np.testing.assert_array_equal(box, [[2, 5], [2, 4], [2, 3]])
    assert which.shape == (4, 3, 2, 2) and not margin.any()
    assert sorted(_vox(coords[0].T)) == sorted(BALL) and _vox(coords[1].T) == SINGLE
    box1, _, margin1, _ = G.get_rois_box(v, [1], 1, [2])
    np.testing.assert_array_equal(box1, [[4, 6], [3, 5], [2, 4]])       # clipped to the scan
    assert margin1.sum() == 3 * 3 * 3 - 1
    d, idx, rc = G.load_scan_rois(v, [1, 2], [1, 2])
    assert d.data.shape == (len(BALL) + 1, 1, 1, 2 * NFR)
    for i, vox in enumerate((BALL, SINGLE)):
        got = d.data[idx[i] - 1, 0, 0, :]
        want = np.array([np.concatenate([raw[0][x - 1, y - 1, z - 1],
                                         raw[1][x - 1, y - 1, z - 1]])
                         for x, y, z in _vox(rc[i].T)])
        np.testing.assert_allclose(got, want, rtol=1e-6)
        assert sorted(_vox(rc[i].T)) == sorted(vox)
    # the box's voxels in MATLAB's (column-major) order
    order = [x - 1 + 6 * (y - 1) + 30 * (z - 1) for x, y, z in _vox(rc[0].T)]
    assert order == sorted(order)


def test_load_scan_rois_drops_voxels_with_a_nan(ses, headless_ui):
    v, _, raw = ses
    path = view_get(v, "tseriesPathStr", 1)              # (the synthetic session, in tmp_path)
    d0, h = nifti.read_nifti(path)
    d1 = np.array(d0, dtype=np.float32)
    d1[2, 2, 1, JUNK + 3] = np.nan                      # voxel (3,3,2) of the ball, one frame
    nifti.write_nifti(path, d1, h, "float32")
    d, idx, rc = G.load_scan_rois(v, [1], [1, 2])
    assert "(loadScanRois) removing undefined time-series" in headless_ui.warnings
    assert d.data.shape[0] == len(BALL) and (3, 3, 2) not in _vox(rc[0].T)
    assert len(idx[0]) == len(BALL) - 1 and _vox(rc[1].T) == SINGLE
    np.testing.assert_allclose(d.data[idx[1] - 1, 0, 0, :], raw[0][4, 3, 2][None], rtol=1e-6)


# ==============================================================================================
# dummy
# ==============================================================================================
def test_dummy_prints_the_fraction_below_005_and_keeps_its_arguments(ses, headless_ui):
    v, data, _ = ses
    view_set(v, "curScan", 2)
    called = []
    rep = G.dummy(v, 1, 2, 3, 3, 2, [], keyboard=called.append, show=False)
    co = data["co"][1]
    want = np.count_nonzero(co < .05) / np.count_nonzero(~np.isnan(co))
    assert rep.values["co"] == pytest.approx(want)
    assert rep.text == f"test: co: values less than .05: {mlab.num2str(want)}\n"
    assert called and called[0]["scanNum"] == 2 and called[0]["x"] == 3
    assert G.DUMMY_LAST["overlay"].name == "co"
    # MATLAB reads scan 1's values whatever the scan
    rep = G.dummy(v, 1, 2, 3, 3, 2, [], matlab=True, show=False)
    co1 = data["co"][0]
    assert rep.values["co"] == pytest.approx(np.count_nonzero(co1 < .05)
                                             / np.count_nonzero(~np.isnan(co1)))
    # shown: a text window; several overlays: a line each (MATLAB errors)
    assert G.dummy(v, [1, 2], 2, 3, 3, 2, []) is None
    (call,) = headless_ui.calls_to("text_window")
    assert call.args[0].count("values less than .05") == 2


# ==============================================================================================
# roiHistogram
# ==============================================================================================
def _matlab_hist(values, nbins=50):
    """hist(y, n) computed independently: n equal bins from min to max, a value on an inner
    edge in the bin below, the minimum in the first."""
    values = np.asarray(values, float)
    lo, hi = values.min(), values.max()
    width = (hi - lo) / nbins
    edges = lo + width * np.arange(nbins + 1)
    edges[-1] = hi
    counts = np.zeros(nbins, int)
    for x in values:
        k = int(np.searchsorted(edges[1:-1], x, side="left"))   # ( ] bins
        counts[k] += 1
    return counts, edges[:-1] + width / 2


def test_roi_histogram_of_the_clicked_roi(ses):
    v, data, _ = ses
    spec = G.roi_histogram(v, 1, 1, 2, 2, 2, [_roi(v, "ball")])
    assert spec.name == "roiHistogram" and (spec.nrows, spec.ncols) == (1, 1)
    (p,) = spec.panels
    co = data["co"][0]
    vals = [co[x - 1, y - 1, z - 1] for x, y, z in sorted(BALL, key=lambda t: (t[0], t[1], t[2]))]
    kept = [x for x in vals if not np.isnan(x) and 0.25 <= x <= 1.0]
    assert p.title == f"ball ({len(kept)}/{len(BALL)} voxels)"
    counts, centers = _matlab_hist(kept)
    np.testing.assert_array_equal(p.traces[0].y, counts)
    np.testing.assert_allclose(p.traces[0].x, centers)
    assert p.traces[0].style == "bars" and p.xlabel == "co" and p.ylabel == "Number of voxels"


def test_roi_histogram_outside_the_rois_uses_the_visible_ones(ses, headless_ui):
    v, data, _ = ses
    view_set(v, "curOverlay", 2)
    view_set(v, "showROIs", "selected")
    view_set(v, "currentROI", [1, 2])
    spec = G.roi_histogram(v, 2, 1, 6, 5, 4, [])
    (p,) = spec.panels
    assert "Voxel outside an ROI, using all visible ROIs" in headless_ui.messages
    union = set(BALL) | set(SINGLE)
    amp = data["amp"][0]
    assert p.title == f"All ROIs ({len(union)}/{len(union)} voxels)"
    np.testing.assert_array_equal(p.traces[0].y,
                                  _matlab_hist([amp[x - 1, y - 1, z - 1] for x, y, z in union])[0])
    # MATLAB takes every loaded ROI
    spec = G.roi_histogram(v, 2, 1, 6, 5, 4, [], matlab=True)
    allv = union | set(OTHER)
    assert spec.panels[0].title == f"All ROIs ({len(allv)}/{len(allv)} voxels)"
    assert view_get(v, "roiNames") == ["ball", "single", "other"]     # nothing added to the view


def test_roi_histogram_phase_axis_and_refusals(ses, headless_ui):
    v, _, _ = ses
    spec = G.roi_histogram(v, 3, 1, 2, 2, 2, [_roi(v, "ball"), _roi(v, "single")])
    assert spec.ncols == 2
    assert spec.panels[0].xlim == (0.0, 2 * np.pi) and len(spec.panels[0].xticks) == 5
    assert spec.panels[1].title == "single (1/1 voxels)"
    assert G.roi_histogram(v, [1, 2], 1, 2, 2, 2, []) is None
    assert "(roiHistogram) Not implemented for several overlays" in headless_ui.warnings
    view_set(v, "showROIs", "hide")
    spec = G.roi_histogram(v, 1, 1, 2, 2, 2, [])                      # an empty window
    assert spec.panels == [] and "(roiHistogram) No ROI currently loaded." in headless_ui.warnings


def test_roi_histogram_union_of_rois_in_different_frames(ses):
    """ROIs drawn on different bases: MATLAB's union of their stored coordinates mixes frames;
    here the union of their scan voxels."""
    v, data, _ = ses
    anat2scan = np.asarray(view_get(v, "base2scan", 1, None, 2), float)
    centre = np.round(np.linalg.solve(anat2scan, np.array([3.0, 3.0, 3.0, 1.0])))
    block = np.array([[centre[0] + i, centre[1] + j, centre[2] + k, 1.0]
                      for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]).T
    roi = isroi(MatStruct(name="onAnat", voxelSize=np.array([[1.5, 1.5, 1.5]]),
                          xform=np.asarray(view_get(v, "baseXform", 2), float),
                          coords=block, color="red", sformCode=1.0))[1]
    view_set(v, "newROI", roi)
    view_set(v, "showROIs", "selected")
    view_set(v, "currentROI", [2, 4])
    spec = G.roi_histogram(v, 2, 1, 6, 5, 4, [])
    want = G.roi_scan_coords(v, 4, 1)
    assert want is not None and want.shape[1] >= 4
    n = len(set(SINGLE) | set(_vox(want.T)))
    assert spec.panels[0].title == f"All ROIs ({n}/{n} voxels)"
    # MATLAB's union of the stored coordinates, in the first ROI's (the scan's) frame
    spec = G.roi_histogram(v, 2, 1, 6, 5, 4, [], matlab=True)
    assert spec.panels[0].title != f"All ROIs ({n}/{n} voxels)"


# ==============================================================================================
# findMaxRoi
# ==============================================================================================
def test_find_max_roi_numbers_and_coordinates(ses):
    v, data, _ = ses
    view_set(v, "curBase", 2)
    rep = G.find_max_roi(v, 1, 1, 2, 2, 2, [_roi(v, "ball")], show=False)
    co = data["co"][0]
    vox = sorted(BALL)
    vals = np.array([co[x - 1, y - 1, z - 1] for x, y, z in vox])
    vals = np.where((vals >= 0.25) & (vals <= 1.0), vals, np.nan)      # the mask
    got = rep.values[("co", "ball")]
    ok = ~np.isnan(vals)
    assert got["n"] == ok.sum() and got["total"] == len(BALL)
    assert got["max"] == np.nanmax(vals) and got["min"] == np.nanmin(vals)
    assert tuple(got["maxScan"]) == vox[int(np.nanargmax(vals))]
    w = vals[ok]
    com = np.round(np.sum(np.array(vox)[ok] * (w / w.sum())[:, None], axis=0))
    np.testing.assert_array_equal(got["comScan"], com)
    b2s = np.asarray(view_get(v, "base2scan", 1, None, 2), float)
    bmax = np.linalg.inv(b2s) @ np.append(got["maxScan"], 1)
    np.testing.assert_allclose(got["maxBase"], bmax[:3])
    b2t = np.asarray(view_get(v, "base2tal", 2), float)
    np.testing.assert_array_equal(got["maxTal"], np.round(b2t @ bmax)[:3])
    assert got["mean"] == pytest.approx(np.mean(w))
    assert got["std"] == pytest.approx(np.std(w, ddof=1))
    assert got["rms"] == pytest.approx(np.sqrt(np.mean(w ** 2)))
    # MATLAB's Talairach coordinates: scan2tal applied to the base coordinates
    rep = G.find_max_roi(v, 1, 1, 2, 2, 2, [_roi(v, "ball")], matlab=True, show=False)
    s2t = b2t @ np.linalg.inv(b2s)
    np.testing.assert_array_equal(rep.values[("co", "ball")]["maxTal"], np.round(s2t @ bmax)[:3])
    assert not np.allclose(s2t @ bmax, b2t @ bmax, atol=5)            # tens of mm apart
    lines = rep.text.splitlines()
    assert lines[0] == "Overlay: co"
    assert lines[1] == f"\tROI ball({ok.sum()}/{len(BALL)} scan voxels)"
    assert lines[2] == f"\t\tmax value :{mlab.num2str(np.nanmax(vals))}"
    assert lines[3] == "\t\tmax scan coordinates :" + G.num2str_row(got["maxScan"])


def test_find_max_roi_shows_text_and_needs_an_roi(ses, headless_ui):
    v, _, _ = ses
    assert G.find_max_roi(v, 1, 1, 2, 2, 2, []) is None
    assert "(findMaxRoi) Please click in an ROI" in headless_ui.warnings
    assert G.find_max_roi(v, [1, 3], 1, 2, 2, 2, [_roi(v, "single")]) is None
    (call,) = headless_ui.calls_to("text_window")
    text = call.args[0]
    assert "Overlay: co" in text and "Overlay: ph" in text
    assert "Talairach" not in text                         # base 1 has no Talairach transform


# ==============================================================================================
# computeTemporalSNR / computeImageSNR
# ==============================================================================================
def _tsnr(rows):
    rows = np.asarray(rows, float)
    m, s = rows.mean(axis=1), rows.std(axis=1, ddof=1)
    return rows.mean(), s.mean(), (m / s).mean(), np.std(m / s, ddof=1)


def test_compute_temporal_snr_from_the_data(ses):
    v, data, raw = ses
    view_set(v, "curOverlay", 2)                          # amp: masks nothing
    rep = G.compute_temporal_snr(v, 2, 1, 1, 1, 1, [], roi_list=[1, 3], scan_list=[1, 2],
                                 show=False)
    for name, vox in (("ball", BALL), ("other", OTHER)):
        got = rep.values[name]
        assert got["nValues"] == got["nVoxels"] == len(vox)
        for k in range(2):
            want = _tsnr([raw[k][x - 1, y - 1, z - 1] for x, y, z in vox])
            np.testing.assert_allclose(got["scans"][k], want, rtol=1e-6)
        avg = [0.5 * (got["scans"][0][j] + got["scans"][1][j]) for j in range(4)]  # equal lengths
        np.testing.assert_allclose(got["average"], avg)
    assert "\nROI ball(7/7 scan voxels)\n" in rep.text
    assert "\t  Scan 1:\t" in rep.text and "Average across scans (weighted by scan length)" \
        in rep.text


def test_compute_temporal_snr_masks_with_the_overlay(ses):
    v, data, raw = ses
    rep = G.compute_temporal_snr(v, 1, 1, 1, 1, 1, [], roi_list=[1], scan_list=[1], show=False)
    co = data["co"][0]
    kept = [p for p in BALL if 0.25 <= co[p[0] - 1, p[1] - 1, p[2] - 1] <= 1.0]
    got = rep.values["ball"]
    assert got["nValues"] == len(kept) and got["nVoxels"] == len(BALL)
    np.testing.assert_allclose(got["scans"][0], _tsnr([raw[0][x - 1, y - 1, z - 1]
                                                       for x, y, z in kept]), rtol=1e-6)
    assert got["average"] is None                       # one scan: no average


def test_compute_temporal_snr_dialogs(ses, monkeypatch, headless_ui):
    """ROIs, then scans; a cancelled scan list goes back to the ROIs and asks the scans again
    (MATLAB then goes on with no scan and crashes)."""
    v, _, _ = ses
    answers = [[1], None, [1], [2]]
    asked = []

    def answer(title, items, pre=None, **kw):
        asked.append(title)
        return answers.pop(0)
    monkeypatch.setattr(mlr.ui, "select_from_list", answer)
    assert G.compute_temporal_snr(v, [], 1, 1, 1, 1, []) is None
    assert asked == ["Select ROI(s)", "Choose Scans", "Select ROI(s)", "Choose Scans"]
    (call,) = headless_ui.calls_to("text_window")
    assert "Scan 2:" in call.args[0] and "Scan 1:" not in call.args[0]
    asked.clear()
    answers[:] = [None]
    assert G.compute_temporal_snr(v, [], 1, 1, 1, 1, []) is None and asked == ["Select ROI(s)"]


def test_compute_image_snr_from_the_data(ses):
    v, data, raw = ses
    rep = G.compute_image_snr(v, 2, 1, 1, 1, 1, [], white=3, grey=1, scan_list=[1, 2],
                              show=False)
    for k in range(2):
        w = np.array([raw[k][x - 1, y - 1, z - 1] for x, y, z in OTHER])
        g = np.array([raw[k][x - 1, y - 1, z - 1] for x, y, z in BALL])
        sw, sg = w.std(axis=0, ddof=1), g.std(axis=0, ddof=1)
        snr = g.mean(axis=0) / sw
        want = (w.mean(), sw.mean(), g.mean(), sg.mean(), snr.mean(), np.std(snr, ddof=1))
        np.testing.assert_allclose(rep.values["scans"][k], want, rtol=1e-6)
    assert rep.values["white"] == {"name": "other", "nValues": 4, "nVoxels": 4}
    assert "ROI White Matter: other(4/4 scan voxels)" in rep.text
    # one voxel: the spatial standard deviation is 0 (MATLAB's would be over time)
    rep = G.compute_image_snr(v, 2, 1, 1, 1, 1, [], white=2, grey=1, scan_list=[1], show=False)
    assert rep.values["scans"][0][1] == 0.0 and math.isinf(rep.values["scans"][0][4])


def test_compute_image_snr_dialogs(ses, monkeypatch, headless_ui):
    v, _, _ = ses
    answers = [[1, 2], [3], None, [3], [1], None, [1], [1]]
    asked = []

    def answer(title, items, pre=None, **kw):
        asked.append(title)
        return answers.pop(0)
    monkeypatch.setattr(mlr.ui, "select_from_list", answer)
    assert G.compute_image_snr(v, [], 1, 1, 1, 1, []) is None
    assert asked == ["Select White Matter ROI", "Select White Matter ROI",
                     "Select Grey Matter ROI", "Select White Matter ROI", "Select Grey Matter ROI",
                     "Choose Scans", "Select Grey Matter ROI", "Choose Scans"]
    assert "(computeImageSNR) Please select only one ROI" in headless_ui.warnings
    (call,) = headless_ui.calls_to("text_window")
    assert "ROI White Matter: other" in call.args[0] and "Scan 1:" in call.args[0]


# ==============================================================================================
# roiBaseOverlayPlot
# ==============================================================================================
from mrpytools.plot import roibaseoverlay as RB          # noqa: E402
from mrpytools.render.basespace import get_base_space_overlay   # noqa: E402
from mrpytools.specfun import tcdf                       # noqa: E402


def _matlab_prctile(x, p):
    """prctile(x, p), the 'exact' method, computed independently: the sorted values stand for
    the percentiles 100*(0.5:1:n-0.5)/n; linear in between, the extremes beyond."""
    x = np.sort(np.asarray(x, float))
    n = x.size
    pos = 100 * (np.arange(n) + 0.5) / n
    return float(np.interp(p, pos, x))


def _expected_pairs(v, scan, base, roi_num, overlay):
    """The base voxels of the ROI (as roiBaseOverlayPlot transforms them) and the overlay values
    there from the port's full getBaseSpaceOverlay (a different path from the sampling)."""
    coords = RB._roi_base_coords(v, roi_num, base)
    full, _ = get_base_space_overlay(v, overlay, scan, base)
    idx = coords.astype(int) - 1
    return coords, np.asarray(full)[idx[0], idx[1], idx[2]]


def _dense_n_eff(v, scan, base, coords):
    """The effective n of interpolated samples computed independently: the weights of every
    sample on every scan voxel (W, dense: the tent function for linear interpolation, the
    voxel at round-half-up for nearest -- the interpMethod preference), C = W W',
    trace(C)^2/trace(C^2)."""
    from mrpytools.core.prefs import get_pref
    b2s = np.asarray(view_get(v, "base2scan", scan, None, base), float)
    b2s = np.round(b2s / 1e-7) * 1e-7
    q = (b2s @ np.vstack([coords, np.ones(coords.shape[1])]))[:3]
    grid = np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in DIMS], indexing="ij"),
                    axis=-1).reshape(-1, 3)
    if str(get_pref("interpMethod")) == "nearest":
        W = np.all(np.floor(q.T[:, None, :] + 0.5) == grid[None, :, :], axis=2).astype(float)
    else:
        W = np.prod(np.clip(1 - np.abs(q.T[:, None, :] - grid[None, :, :]), 0, None), axis=2)
    C = W @ W.T
    return np.trace(C) ** 2 / np.sum(C * C)


def test_roi_base_overlay_against_the_base(ses, headless_ui):
    """An overlay against the base anatomy: Pearson's r with MATLAB's n (the base voxels)."""
    v, data, _ = ses
    view_set(v, "curBase", 2)
    view_set(v, "curOverlay", 2)
    view_set(v, "showROIs", "selected")
    view_set(v, "currentROI", 1)
    specs = RB.roi_base_overlay_plot(v, 2, 1, 2, 2, 2, [], show=False)
    (spec,) = specs
    assert spec.name == "ROI anatomy: ball" and (spec.nrows, spec.ncols) == (1, 1)
    (p,) = spec.panels
    coords, ov = _expected_pairs(v, 1, 2, 1, data["amp"][0])
    base = np.asarray(view_get(v, "baseData", 2), float)
    idx = coords.astype(int) - 1
    bv = base[idx[0], idx[1], idx[2]]
    keep = ~np.isnan(ov) & ~np.isnan(bv)
    xd, yd = bv[keep], ov[keep]
    np.testing.assert_allclose(p.traces[0].x, xd)
    np.testing.assert_allclose(p.traces[0].y, yd)
    r = np.corrcoef(xd, yd)[0, 1]
    n = keep.sum()
    t = r * math.sqrt((n - 2) / (1 - r * r))
    slope, icept = np.polyfit(xd, yd, 1)
    want = "%d/%d voxels r=%.2f (p=%.3f) y=%.3f*x+%.3f" % (n, coords.shape[1], r,
                                                         2 * tcdf(-abs(t), n - 2), slope, icept)
    assert p.title == want
    assert p.xlabel == view_get(v, "baseName", 2) and p.ylabel == "amp"
    (spec,) = RB.roi_base_overlay_plot(v, 2, 1, 2, 2, 2, [], matlab=True, show=False)
    assert spec.panels[0].title == want                   # the same as MATLAB's
    # shown: a new figure per ROI
    assert RB.roi_base_overlay_plot(v, 2, 1, 2, 2, 2, []) is None
    assert headless_ui.calls_to("show_figure")[-1].kwargs["new"] is True


def test_roi_base_overlay_pairs_of_overlays_and_their_n(ses):
    """Two overlays against each other: the test's n is the effective number of observations of
    the interpolated samples (MATLAB: every base voxel)."""
    v, data, _ = ses
    view_set(v, "curBase", 2)
    view_set(v, "showROIs", "selected")
    view_set(v, "currentROI", 1)
    (spec,) = RB.roi_base_overlay_plot(v, [2, 3], 1, 2, 2, 2, [], show=False)
    assert (spec.nrows, spec.ncols) == (2, 2)
    cells = sorted((p.row, p.col, p.tag) for p in spec.panels)
    # subplot(2,2,(j-2)*2+i): amp-ph at 1, amp-base at 3, ph-base at 4
    assert cells == [(0, 0, "1,2"), (1, 0, "1,3"), (1, 1, "2,3")]
    p12 = spec.panel("1,2")
    assert p12.xlabel == "ph" and p12.ylabel == "amp"
    coords, amp = _expected_pairs(v, 1, 2, 1, data["amp"][0])
    _, ph = _expected_pairs(v, 1, 2, 1, data["ph"][0])
    keep = ~np.isnan(amp) & ~np.isnan(ph)
    n_eff = _dense_n_eff(v, 1, 2, coords[:, keep])
    assert 1 < n_eff < keep.sum() / 2                     # ~3.6 base voxels per scan voxel
    r = np.corrcoef(ph[keep], amp[keep])[0, 1]
    t = r * math.sqrt((n_eff - 2) / (1 - r * r))
    slope, icept = np.polyfit(ph[keep], amp[keep], 1)
    assert p12.title == "%d/%d voxels r=%.2f (p=%.3f) y=%.3f*x+%.3f [n=%.0f]" % (
        keep.sum(), coords.shape[1], r, 2 * tcdf(-abs(t), n_eff - 2), slope, icept, n_eff)
    w = RB.interp_weights(v, 1, 2, coords)
    assert RB.effective_n(w, keep) == pytest.approx(n_eff, rel=1e-9)
    from mrpytools.core.prefs import set_pref
    set_pref("interpMethod", "linear")                    # the tent weights
    w = RB.interp_weights(v, 1, 2, coords)
    assert RB.effective_n(w, keep) == pytest.approx(_dense_n_eff(v, 1, 2, coords[:, keep]),
                                                    rel=1e-9)
    set_pref("interpMethod", "nearest")
    (spec,) = RB.roi_base_overlay_plot(v, [2, 3], 1, 2, 2, 2, [], matlab=True, show=False)
    t = r * math.sqrt((keep.sum() - 2) / (1 - r * r))
    assert spec.panel("1,2").title.endswith("(p=%.3f) y=%.3f*x+%.3f" % (
        2 * tcdf(-abs(t), keep.sum() - 2), slope, icept))


def test_effective_n_of_samples_sharing_voxels():
    """n samples copying m voxels evenly: n_eff = m; one sample per voxel: n."""
    rows = np.arange(12)
    w = (rows, rows // 3, np.ones(12))                   # 4 voxels, 3 copies each
    assert RB.effective_n(w) == pytest.approx(4.0)
    assert RB.effective_n((rows, rows, np.ones(12))) == pytest.approx(12.0)
    assert RB.effective_n(w, rows < 6) == pytest.approx(2.0)


def test_roi_base_overlay_box_plot_of_a_vein_mask(ses, headless_ui):
    v, data, _ = ses
    root = view_get(v, "homeDir")
    rng = np.random.default_rng(2)
    veins = (rng.random(ANAT) < 0.3).astype(np.float32)
    pd = np.ones((8, 1))
    pd[1:4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=ANAT_SFORM, qform_code=1.0,
                  sform44=ANAT_SFORM, sform_code=1.0)
    nifti.write_nifti(os.path.join(root, "Anatomy", "veins.nii"), veins, h, "float32")
    load_anat(v, "veins.nii", os.path.join(root, "Anatomy"))
    base = int(view_get(v, "currentBase"))
    view_set(v, "showROIs", "selected")
    view_set(v, "currentROI", 1)
    (spec,) = RB.roi_base_overlay_plot(v, 2, 1, 2, 2, 2, [], show=False)
    (p,) = spec.panels
    coords, ov = _expected_pairs(v, 1, base, 1, data["amp"][0])
    idx = coords.astype(int) - 1
    bv = veins[idx[0], idx[1], idx[2]].astype(float)
    keep = ~np.isnan(ov)
    yv, yt = ov[keep][bv[keep] == 1], ov[keep][bv[keep] == 0]
    n_all = keep.sum()
    assert p.title == "ball (%d voxels, %.2f %% veins)" % (n_all, yv.size / n_all * 100)
    s_v = "%s [%s %s]" % tuple(mlab.sprintf_g(t, 3) for t in (yv.mean(), yv.min(), yv.max()))
    s_t = "%s [%s %s]" % tuple(mlab.sprintf_g(t, 3) for t in (yt.mean(), yt.min(), yt.max()))
    assert p.xlabel == f"Veins: {s_v}\nTissue: {s_t}"
    box = p.traces[0]                                     # the Veins box at x = 1
    q1, med, q3 = (_matlab_prctile(yv, q) for q in (25, 50, 75))
    cv = coords[:, keep][:, bv[keep] == 1]
    notch = 1.57 * (q3 - q1) / math.sqrt(_dense_n_eff(v, 1, base, cv))
    np.testing.assert_allclose(box.y, [q1, med - notch, med, med + notch, q3, q3, med + notch,
                                       med, med - notch, q1, q1])
    assert "Veins: %d/%d voxels\t%s" % (yv.size, n_all, s_v) in headless_ui.messages
    # MATLAB: the notch with every base voxel, the title with the tissue voxels' number
    (spec,) = RB.roi_base_overlay_plot(v, 2, 1, 2, 2, 2, [], matlab=True, show=False)
    assert spec.panels[0].title.startswith("ball (%d voxels" % yt.size)
    notch = 1.57 * (q3 - q1) / math.sqrt(yv.size)
    np.testing.assert_allclose(spec.panels[0].traces[0].y[1], med - notch)


def test_roi_base_overlay_refusals(ses, headless_ui):
    v, _, _ = ses
    for r in (3, 2, 1):
        view_set(v, "deleteROI", r)
    assert RB.roi_base_overlay_plot(v, 1, 1, 1, 1, 1, []) is None
    assert "(roiBaseOverlayPlot) Please load at least one ROI" in headless_ui.warnings


def test_mean_and_range_and_pearson():
    s, m = RB.mean_and_range([1.0, 2.0, 6.0])
    assert s == "3 [1 6]" and m == 3.0
    r, p = RB.pearson([1, 2, 3, 4], [1, 2, 3, 5])
    assert r == pytest.approx(np.corrcoef([1, 2, 3, 4], [1, 2, 3, 5])[0, 1])
    t = r * math.sqrt(2 / (1 - r * r))
    assert p == pytest.approx(2 * tcdf(-t, 2))
    assert math.isnan(RB.pearson([1, 2], [3, 4])[1])


# ==============================================================================================
# getOverlayFromGlmAnalysis
# ==============================================================================================
from mrpytools.plot import hdrsinglevalue as H          # noqa: E402

NC, NS = 3, 5


def _glm_d(rng, nan_voxel=(1, 1, 1)):
    """An analysis' d in MATLAB's layout: ehdr x y z conditions samples, stimvol, scm,
    stimNames."""
    ehdr = rng.normal(0, 1, DIMS + (NC, NS)).astype(np.float32)
    ehdr[nan_voxel] = np.nan
    stimvol = [np.array([[1.0, 4.0, 8.0]]), np.array([[2.0, 6.0]]), np.array([[3.0, 9.0, 10.0]])]
    return MatStruct(ehdr=ehdr, stimvol=_to_cell(stimvol), scm=np.zeros((NFR, NC * NS)),
                     stimNames=_to_cell(["left", "right", "both"]), nhdr=float(NC),
                     hdrlen=float(NS), tr=1.5)


@pytest.fixture
def glm(ses):
    v, data, raw = ses
    rng = np.random.default_rng(9)
    ds = [_glm_d(rng), _glm_d(rng, (2, 3, 1))]
    an = view_get(v, "analysis")
    an2 = an.copy(deep=False)
    an2.d = _to_cell(ds)
    an2.name = "glmTest"
    an2.type = "erAnal"
    view_set(v, "newAnalysis", isanalysis(an2)[1])
    return v, ds, raw


def test_eval_sample_range():
    np.testing.assert_array_equal(H.eval_sample_range("1:5"), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(H.eval_sample_range("[2 4:2:8, 9]"), [2, 4, 6, 8, 9])
    with pytest.raises(ValueError):
        H.eval_sample_range("mean(1:3)")


def test_average_and_max_overlays(glm, headless_ui):
    v, ds, _ = glm
    names = H.get_overlay_from_glm_analysis(v, params={"valueType": "average",
                                                       "sampleRange": "2:4"}, scan_list=[1, 2])
    assert names == ["average(left)", "average(right)", "average(both)"]
    want = [np.mean(d.ehdr[..., 1:4], axis=4) for d in ds]
    lo = min(np.nanmin(w) for w in want)
    hi = max(np.nanmax(w) for w in want)
    for i, n in enumerate(names):
        o = view_get(v, "overlayNum", n)
        for s in (1, 2):
            np.testing.assert_allclose(view_get(v, "overlayData", s, o), want[s - 1][..., i],
                                       rtol=1e-6)
        np.testing.assert_allclose(view_get(v, "overlayRange", o), [[lo, hi]], rtol=1e-6)
        np.testing.assert_allclose(view_get(v, "overlayClip", o), [[lo, hi]], rtol=1e-6)
        ov = view_get(v, "overlay", o)
        assert ov.type == "beta" and ov.function == "hdrSingleValue"
        np.testing.assert_array_equal(np.ravel(ov.params.sampleRange), [2, 3, 4])
    # MATLAB: the range of scan 1 only
    H.get_overlay_from_glm_analysis(v, params={"valueType": "max", "sampleRange": "1:5"},
                                    scan_list=[1, 2], matlab=True)
    want = [np.fmax.reduce(d.ehdr, axis=4) for d in ds]
    o = view_get(v, "overlayNum", "max(right)")
    np.testing.assert_allclose(view_get(v, "overlayData", 2, o), want[1][..., 1], rtol=1e-6)
    np.testing.assert_allclose(view_get(v, "overlayRange", o),
                               [[np.nanmin(want[0]), np.nanmax(want[0])]], rtol=1e-6)


def test_dot_product_overlay(glm):
    v, ds, _ = glm
    H.get_overlay_from_glm_analysis(v, params={"valueType": "dotProduct", "sampleRange": "1:5"},
                                    scan_list=[2])
    d = ds[1]
    for i, name in enumerate(("left", "right", "both")):
        got = view_get(v, "overlayData", 2, view_get(v, "overlayNum", f"dotProduct({name})"))
        for x in range(DIMS[0]):
            for y in range(DIMS[1]):
                for z in range(DIMS[2]):
                    e = d.ehdr[x, y, z].astype(float)
                    if np.isnan(e).any():
                        assert np.isnan(got[x, y, z])
                        continue
                    m = e.mean(axis=0)
                    assert got[x, y, z] == pytest.approx(e[i] @ m / np.linalg.norm(m) ** 2,
                                                         rel=1e-9)
    other = view_get(v, "overlayData", 1, view_get(v, "overlayNum", "dotProduct(left)"))
    assert other is None or np.all(np.isnan(other))      # scan 1 not chosen


def test_er2beta_overlay_fits_the_scaled_mean_response(glm):
    v, ds, raw = glm
    H.get_overlay_from_glm_analysis(v, params={"valueType": "er2beta", "sampleRange": "1:4"},
                                    scan_list=[1])
    d = ds[0]
    design = np.zeros((NFR, NC))
    for i, sv in enumerate([[1, 4, 8], [2, 6], [3, 9, 10]]):
        design[np.array(sv) - 1, i] = 1
    for x, y, z in [(0, 0, 0), (2, 3, 1), (5, 4, 3), (1, 1, 1)]:
        got = [view_get(v, "overlayData", 1, view_get(v, "overlayNum", f"er2beta({n})"))[x, y, z]
               for n in ("left", "right", "both")]
        e = d.ehdr[x, y, z].astype(float)
        if np.isnan(e).any():
            assert np.all(np.isnan(got))
            continue
        r = e[:, :4].mean(axis=0)
        X = np.column_stack([np.convolve(design[:, i], r)[:NFR] for i in range(NC)])
        ts = raw[0][x, y, z]                              # (junk frames already dropped)
        want = np.linalg.pinv(X) @ (ts - ts.mean())
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)


def test_hdr_single_value_dialogs_and_refusals(glm, monkeypatch, headless_ui):
    v, ds, _ = glm
    asked = []

    def pick(title, items, pre=None, **kw):
        asked.append((title, list(items), list(pre or [])))
        return [2]
    monkeypatch.setattr(mlr.ui, "select_from_list", pick)
    seen = []

    def dialog(title, info, defaults=None, **kw):
        seen.append((title, info))
        return {"valueType": "delay", "sampleRange": "1:5"}
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert H.get_overlay_from_glm_analysis(v, 1, 1, 1, 1, 1, []) is None
    assert asked[0][0] == "Select scans to include" and asked[0][2] == [1]
    assert seen[0][0] == "HDR to single value parameters"
    assert seen[0][1][1][1] == "1:%d" % NS                 # sampleRange '1:<samples>'
    assert "(hdrSingleValue) Value type 'delay' is not yet implemented" in headless_ui.warnings
    view_set(v, "curAnalysis", 1)                 # d holds no scan: nothing to choose from
    assert H.get_overlay_from_glm_analysis(v, params={"valueType": "average"}) is None
    an = view_get(v, "analysis").copy(deep=False)
    an.rmfield("d")
    an.name = "noD"
    view_set(v, "newAnalysis", isanalysis(an)[1])
    assert H.get_overlay_from_glm_analysis(v, params={"valueType": "average"}) is None
    assert "(eventRelatedPlot) No Event-Related analysis" in headless_ui.messages


def test_hdr_single_value_runs_in_the_background(glm):
    """With the GUI's job runner the work is handed over as a task (prepare in the GUI thread,
    compute in a worker, install back in the GUI thread)."""
    v, ds, _ = glm

    class Runner:
        def submit(self, task):
            self.task = task
            return "started"
    runner = Runner()
    out = H.get_overlay_from_glm_analysis(v, params={"valueType": "average", "sampleRange": "1"},
                                          scan_list=[1], runner=runner)
    assert out == "started" and runner.task.name == "getOverlayFromGlmAnalysis"
    result = runner.task.compute(runner.task.job, lambda f, t=None: None, lambda: False)
    names = runner.task.install(v, result)
    assert names[0] == "average(left)"


# ==============================================================================================
# getMaxRoiHrf
# ==============================================================================================
def _double_gamma(dt=0.05, x=6.0, y=16.0, z=6.0):
    """hrfDoubleGamma's model HRF (getModelHrf) computed independently: t = 0:dt:max(3y, 20),
    gampdf(t,x,1) - gampdf(t,y,1)/z, normalised to a sum of 1 (dt = 0.05: no downsampling)."""
    t = np.arange(0, max(3 * y, 20) + dt / 2, dt)

    def gampdf(t, a):
        out = np.zeros_like(t)
        pos = t > 0
        out[pos] = np.exp((a - 1) * np.log(t[pos]) - t[pos] - math.lgamma(a))
        return out
    h = gampdf(t, x) - gampdf(t, y) / z
    return h / h.sum()


def _install_glm(v, kind, ehdr, params):
    an = view_get(v, "analysis").copy(deep=False)
    an.d = _to_cell([MatStruct(ehdr=ehdr, tr=1.5, stimNames=_to_cell(["a", "b"])),
                     MatStruct(ehdr=ehdr, tr=1.5, stimNames=_to_cell(["a", "b"]))])
    an.name, an.type, an.params = f"an_{kind}", kind, params
    view_set(v, "newAnalysis", isanalysis(an)[1])


def test_get_max_roi_hrf_of_a_canonical_glm(ses, headless_ui):
    v, _, _ = ses
    rng = np.random.default_rng(4)
    ehdr = rng.normal(0, 1, DIMS + (2, 1))
    ehdr[2, 2, 1] = np.nan                                  # (3,3,2) of the ball: ignored
    _install_glm(v, "glmAnalStats", ehdr, MatStruct(
        hrfModel="hrfDoubleGamma", hrfParams=MatStruct(x=6.0, y=16.0, z=6.0,
                                                       includeDerivative=0.0)))
    rep = G.get_max_roi_hrf(v, 1, 1, 4, 3, 3, [_roi(v, "ball")], show=False)
    h = _double_gamma()
    for label, vox in (("voxel", [(4, 3, 3)]), ("ball", BALL)):
        b = np.nanmean(np.array([ehdr[x - 1, y - 1, z - 1, :, 0] for x, y, z in vox]), axis=0)
        resp = h[:, None] * b[None, :]
        got = rep.values[label]
        np.testing.assert_allclose(got["response"], resp, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(got["max"], resp.max(axis=0), rtol=1e-10)
        np.testing.assert_allclose(got["latencyMax"], 0.05 * resp.argmax(axis=0))
        np.testing.assert_allclose(got["latencyMin"], 0.05 * resp.argmin(axis=0))
    assert rep.text.startswith("\nVoxel 4 3 3:\n\t\t\tMax Hrf:")
    assert "\nRoi ball:\n" in rep.text
    assert rep.spec.panels[0].traces[0].x[0] == 0.0         # the first sample at time 0
    # MATLAB: one sample late
    rep2 = G.get_max_roi_hrf(v, 1, 1, 4, 3, 3, [_roi(v, "ball")], matlab=True, show=False)
    np.testing.assert_allclose(rep2.values["ball"]["latencyMax"],
                               rep.values["ball"]["latencyMax"] + 0.05)
    assert rep2.spec.panels[0].traces[0].x[0] == 0.05
    # shown: a text window and a new figure
    assert G.get_max_roi_hrf(v, 1, 1, 4, 3, 3, [_roi(v, "ball")]) is None
    assert headless_ui.calls_to("show_figure")[-1].kwargs["new"] is True
    assert headless_ui.calls_to("text_window")


def test_get_max_roi_hrf_of_a_deconvolution(ses):
    """An erAnal (params with applyFiltering: hrfDeconvolution, no hrfParams) errors in MATLAB;
    here its betas are the response, at getEstimates' times tr/2 + tr*(0:n-1)."""
    v, _, _ = ses
    rng = np.random.default_rng(6)
    ehdr = rng.normal(0, 1, DIMS + (2, 7))
    _install_glm(v, "erAnal", ehdr, MatStruct(applyFiltering=1.0))
    rep = G.get_max_roi_hrf(v, 1, 1, 2, 2, 2, [_roi(v, "single")], show=False)
    b = ehdr[4, 3, 2]                                       # (5,4,3): conditions x samples
    got = rep.values["single"]
    np.testing.assert_allclose(got["response"], b.T)
    np.testing.assert_allclose(got["latencyMax"], 0.75 + 1.5 * b.argmax(axis=1))
    with pytest.raises(KeyError, match="hrfParams"):
        G.get_max_roi_hrf(v, 1, 1, 2, 2, 2, [_roi(v, "single")], matlab=True, show=False)


def test_get_max_roi_hrf_refusals(ses, headless_ui):
    v, _, _ = ses
    assert G.get_max_roi_hrf(v, 1, 1, 2, 2, 2, []) is None
    assert "(findMaxRoi) Please click in an ROI" in headless_ui.warnings
    assert G.get_max_roi_hrf(v, 1, 1, 2, 2, 2, [_roi(v, "ball")]) is None   # type 'dummy'
    assert "(glmPlot) Wrong type of analysis (dummy)" in headless_ui.messages


# ==============================================================================================
# roisConfidenceInterval and plotConfidenceIntervals
# ==============================================================================================
from mrpytools.plot import roiconfidence as RC           # noqa: E402

CI_DIMS = (4, 4, 3)
CI_T = 72
CI_STIM = [[3, 15, 27, 39, 51, 63], [9, 21, 33, 45, 57, 69]]      # 6 events each, 6 TRs apart


def test_event_numbers():
    np.testing.assert_array_equal(RC.event_numbers(40), np.arange(4, 41, 4))
    np.testing.assert_array_equal(RC.event_numbers(12), np.arange(2, 13))
    np.testing.assert_array_equal(RC.event_numbers(2), [2])          # (MATLAB: none, then errors)
    with pytest.raises(ValueError):
        RC.event_numbers(1)


def test_bootstrap_with_one_combination_is_matlabs():
    """k = N (< 20): one combination, every resample its own; the pooled-deviation interval is
    then exactly MATLAB's percentile interval."""
    rng = np.random.default_rng(1)
    ehdr = rng.normal(0, 1, (8, 2, 3, 2))
    a = RC.bootstrap_runs(ehdr, [8], 1000, np.inf, .05, np.random.default_rng(5))
    b = RC.bootstrap_runs(ehdr, [8], 1000, np.inf, .05, np.random.default_rng(5), matlab=True)
    for x, y in zip(a[:4], b[:4]):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a[0][..., 0], ehdr.mean(axis=0))
    assert a[4] == [1] and a[5] == [1000]


def test_bootstrap_intervals_are_not_degenerate():
    """20 or more events: MATLAB draws 1000 combinations with one resample each, so every
    interval is empty; the pooled deviations give the bootstrap interval of a mean of k values,
    about 2*1.96*sigma*sqrt((k-1)/k)/sqrt(k) wide."""
    rng = np.random.default_rng(2)
    sigma = 2.0
    ehdr = rng.normal(0, sigma, (40, 1, 1, 1))
    runs = RC.event_numbers(40)
    act, bm, lo, up, nc, nb = RC.bootstrap_runs(ehdr, runs, 1000, np.inf, .05,
                                                np.random.default_rng(3))
    assert nc == [1000] * len(runs) and nb == [1] * len(runs)
    width = (lo + up)[0, 0, 0]
    sd = ehdr[:, 0, 0, 0].std(ddof=0)
    want = 2 * 1.96 * sd / np.sqrt(runs)
    np.testing.assert_allclose(width, want, rtol=0.2)
    assert width[-1] < 0.5 * width[0]                     # narrower with more events
    _, _, lo_m, up_m, _, _ = RC.bootstrap_runs(ehdr, runs, 1000, np.inf, .05,
                                               np.random.default_rng(3), matlab=True)
    np.testing.assert_array_equal(lo_m + up_m, 0.0)


def test_bootstrap_uses_the_combinations():
    """MATLAB takes the first k events for every combination; here each combination's events --
    with every combination enumerated (N < 20) their mean is the mean of all N events."""
    ehdr = np.arange(10, dtype=float).reshape(10, 1, 1, 1) ** 2
    act, *_ = RC.bootstrap_runs(ehdr, [3, 10], 1000, np.inf, .05, np.random.default_rng(0))
    np.testing.assert_allclose(act[0, 0, 0], [ehdr.mean(), ehdr.mean()])
    act_m, *_ = RC.bootstrap_runs(ehdr, [3, 10], 1000, np.inf, .05, np.random.default_rng(0),
                                  matlab=True)
    np.testing.assert_allclose(act_m[0, 0, 0], [ehdr[:3].mean(), ehdr.mean()])


def _ci_session(root, monkeypatch):
    """A single scan of 72 frames whose voxels respond to two event types (6 events each);
    two ROIs; an erAnal-like analysis (2 TRs of response); getStimvol gives the events.
    Returns (view, data)."""
    rng = np.random.default_rng(12)
    resp = {0: np.array([2.0, 1.0]), 1: np.array([-1.0, 0.5])}
    t = np.zeros((2, CI_T))
    for c, vols in enumerate(CI_STIM):
        for v0 in vols:
            t[c, v0 - 1:v0 + 1] += resp[c]
    data = 100 + rng.normal(0, 0.5, CI_DIMS + (CI_T,))
    data += (1 + rng.random(CI_DIMS))[..., None] * (t[0] + t[1])
    v = make_session(str(root), [data.astype(np.float32)], junk=0, monkeypatch=monkeypatch)
    del mlr.warn
    view_set(v, "newROI", _scan_roi(v, [(1, 1, 1), (2, 1, 1), (2, 2, 1)], "r1"))
    view_set(v, "newROI", _scan_roi(v, [(3, 3, 2), (4, 4, 3)], "r2"))
    params = MatStruct(groupName="Raw", applyFiltering=0.0, scanNum=np.array([[1.0]]),
                       scanParams=_to_cell([MatStruct(hdrlen=3.0, preprocess="",
                                                      description="ci")]),
                       tseriesFile=_to_cell(["run01.nii"]), inplaceConcat=0.0)
    an = isanalysis(MatStruct(name="erAnal", groupName="Raw", type="erAnal",
                              overlays=MatStructArray([isoverlay(MatStruct(
                                  groupName="Raw", name="r2", params=MatStruct(),
                                  range=np.array([[0.0, 1.0]]), clip=np.array([[0.0, 1.0]]),
                                  data=_to_cell([np.zeros(CI_DIMS)])))[1]]),
                              curOverlay=1.0, params=params, d=_to_cell([None])))[1]
    view_set(v, "newAnalysis", an)

    def fake_stimvol(d, scan_params):
        d = d.copy(deep=False)
        d.stimvol = [np.array([vols], dtype=float) for vols in CI_STIM]
        d.stimNames = ["A", "B"]
        d.stimDurations = [np.ones((1, len(vols))) for vols in CI_STIM]
        d.designSupersampling = 1.0
        return d
    monkeypatch.setattr(RC, "_get_stimvol", fake_stimvol)
    return v, np.asarray(data, dtype=np.float32).astype(float)


@pytest.fixture
def ci_ses(tmp_path, monkeypatch):
    yield _ci_session(tmp_path / "ci", monkeypatch)
    mlr.reset()


def _single_event_estimates(series, n_lags=2):
    """The single-trial deconvolution computed independently: one 2-TR FIR per event (types in
    order), fitted by least squares to the percent signal change."""
    events = [v0 for vols in CI_STIM for v0 in vols]
    X = np.zeros((CI_T, len(events) * n_lags))
    for e, v0 in enumerate(events):
        for lag in range(n_lags):
            if v0 - 1 + lag < CI_T:
                X[v0 - 1 + lag, e * n_lags + lag] = 1.0
    y = 100 * (series - series.mean()) / series.mean()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b.reshape(len(events), n_lags)


BOOT = {"analysisType": "Deconvolution", "analysisParams": "From current Analysis",
        "bootstrapType": "Single-trial Estimates", "roiAveraging": "beforeFittingGLM",
        "totalNRand": 200.0, "confidenceLevel": 0.95, "whichROIs": "Loaded ROIs"}


def test_rois_confidence_interval_deconvolution(ci_ses, headless_ui):
    v, data = ci_ses
    plots = RC.rois_confidence_interval(v, bootstrap_params=BOOT, seed=4)
    (p,) = plots
    runs = RC.event_numbers(6)
    assert p.actual.shape == (2, 2, len(runs), 2)          # types x TRs x runs x ROIs
    for r, vox in enumerate(([(1, 1, 1), (2, 1, 1), (2, 2, 1)], [(3, 3, 2), (4, 4, 3)])):
        series = np.mean([data[x - 1, y - 1, z - 1] for x, y, z in vox], axis=0)
        est = _single_event_estimates(series)              # events x lags
        for t in range(2):
            want = est[6 * t:6 * t + 6].mean(axis=0)       # every combination: all 6 events
            np.testing.assert_allclose(p.actual[t, :, -1, r], want, rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(p.actual[t, :, 0, r], want, rtol=1e-6, atol=1e-8)
    assert np.all(p.lower >= 0) and np.all(p.upper >= 0) and np.all(p.lower + p.upper > 0)
    # the figure: ROIs as rows, the numbers of events as columns, the types along x
    spec = p.spec()
    assert (spec.nrows, spec.ncols) == (2, len(runs))
    assert spec.name == "RoisConfidenceInterval - scan1 - Deconvolution - Single Response " \
                        "Estimates Bootstrapping"
    assert spec.panels[0].title == "2 events" and spec.panels[0].ylabel == "r1\n(3 voxels)"
    assert p.axes_labels[1] == ["Component 0.75", "Component 2.25"]   # (MATLAB's mat2cell errors)
    assert headless_ui.calls_to("show_figure") and headless_ui.calls_to("params_dialog")


def test_plot_confidence_intervals_controls(ci_ses, tmp_path, monkeypatch):
    v, _ = ci_ses
    (p,) = RC.rois_confidence_interval(v, bootstrap_params=BOOT, seed=4)
    assert p.order == [0, 1, 2, 3]
    p.choose_y(0)                                          # the types as rows
    assert p.order[3] == 0 and sorted(p.order) == [0, 1, 2, 3]
    spec = p.spec()
    assert spec.nrows == 2 and spec.panels[0].ylabel == "1: A"
    p.callback({**p._last, "plotType": "CI Curves"})
    spec = p.spec()
    widths = spec.panels[0].traces[0].y
    o = p.order
    np.testing.assert_allclose(widths, (p.lower + p.upper).transpose(o)[:, 0, 0, 0])
    saved = tmp_path / "ci.mat"
    monkeypatch.setattr(mlr.ui, "put_file", lambda *a, **k: str(saved))
    assert p.save_data() == str(saved)
    from mrpytools.io.matfile import loadmat
    m = loadmat(str(saved))
    np.testing.assert_allclose(m["actualValue"], p.actual)


def test_rois_confidence_interval_refusals(ci_ses, headless_ui):
    v, _ = ci_ses
    with pytest.raises(NotImplementedError, match="Residuals"):
        RC.rois_confidence_interval(v, bootstrap_params={**BOOT, "bootstrapType": "Residuals"})
    an = view_get(v, "analysis").copy(deep=False)
    an.params = an.params.copy(deep=False)
    an.params.scanParams = _to_cell([MatStruct(hdrlen=3.0, preprocess="", inplaceConcat=1.0)])
    an.name = "erAnal2"
    view_set(v, "newAnalysis", an)
    assert RC.rois_confidence_interval(v, bootstrap_params=BOOT) is None
    assert "'inplaceConcat' is not supported, Please redefine parameters" in headless_ui.warnings


def test_rois_confidence_interval_glm(ci_ses):
    """The GLM path, which errors in MATLAB (params.scanNum, testParams, then stimCell2Mat with
    the durations left grouped by type): a one-TR boxcar HRF, so each event's regressor is its
    onset volume (demeaned, as makeDesignMatrix makes it)."""
    v, data = ci_ses
    ap = MatStruct(groupName="Raw", hrfModel="hrfBoxcar",
                   hrfParams=MatStruct(description="Boxcar", delayS=0.0, durationS=1.5),
                   scanNum=np.array([[1.0]]), covCorrection=0.0, contrasts=None,
                   restrictions=None, tTestSide="Both",
                   scanParams=_to_cell([MatStruct(preprocess="", acquisitionDelay=0.75,
                                                  stimDurationMode="Set value")]))
    boot = {**BOOT, "analysisType": "GLM"}
    (p,) = RC.rois_confidence_interval(v, bootstrap_params=boot, analysis_params=ap, seed=3)
    assert p.actual.shape == (2, 1, len(RC.event_numbers(6)), 2)
    events = [v0 for vols in CI_STIM for v0 in vols]
    X = np.zeros((CI_T, len(events)))
    for e, v0 in enumerate(events):
        X[v0 - 1, e] = 1.0
    X -= X.mean(axis=0)
    series = np.mean([data[x - 1, y - 1, z - 1] for x, y, z in [(1, 1, 1), (2, 1, 1), (2, 2, 1)]],
                     axis=0)
    y = 100 * (series - series.mean()) / series.mean()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(p.actual[0, 0, -1, 0], b[:6].mean(), rtol=1e-6)
    np.testing.assert_allclose(p.actual[1, 0, -1, 0], b[6:].mean(), rtol=1e-6)
    spec = p.spec()                                      # 'Estimate Histograms': bars
    assert spec.panels[0].traces[0].style == "bars"
    with pytest.raises(Exception, match="not compatible"):
        RC.rois_confidence_interval(v, bootstrap_params=boot, analysis_params=ap, matlab=True)


# ==============================================================================================
# the example sessions (read only)
# ==============================================================================================
@pytest.fixture
def example(session_dir, monkeypatch):
    """The example session as the window opens it: Averages, its corAnal, lV1, the left flat."""
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import close_session, open_session
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    yield v
    close_session()


@pytest.mark.session
def test_example_roi_histogram_find_max_and_tsnr(example):
    """lV1 and the co overlay (its clip), against counts and values computed here from the
    overlay, getROICoordinates and loadROITSeries."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.io.tseries import load_roi_tseries
    v = example
    assert view_get(v, "groupName") == "Averages" and view_get(v, "roiNames") == ["lV1"]
    co = np.asarray(view_get(v, "overlayData", 1, 1), float)
    clip = np.ravel(view_get(v, "overlayClip", 1))
    coords, _ = get_roi_coordinates(v, 1, 1)
    idx = coords.astype(int) - 1
    vals = co[idx[0], idx[1], idx[2]]
    ok = (vals >= clip[0]) & (vals <= clip[1])
    spec = G.roi_histogram(v, 1, 1, 0, 0, 0, [view_get(v, "roi", 1)])
    assert spec.panels[0].title == f"lV1 ({ok.sum()}/{coords.shape[1]} voxels)"
    np.testing.assert_array_equal(spec.panels[0].traces[0].y, _matlab_hist(vals[ok])[0])
    view_set(v, "curBase", 5)                             # the volume base (the scan's mean)
    rep = G.find_max_roi(v, 1, 1, 0, 0, 0, [view_get(v, "roi", 1)], show=False)
    got = rep.values[("co", "lV1")]
    assert got["n"] == ok.sum() and got["max"] == vals[ok].max() and got["min"] == vals[ok].min()
    assert got["mean"] == pytest.approx(vals[ok].mean(), rel=1e-12)
    b2s = np.asarray(view_get(v, "base2scan", 1, None, 5), float)
    np.testing.assert_allclose(b2s @ np.append(got["maxBase"], 1), np.append(got["maxScan"], 1),
                               atol=1e-9)
    rep = G.compute_temporal_snr(v, 1, 1, 0, 0, 0, [], roi_list=[1], scan_list=[1], show=False)
    roi = load_roi_tseries(v, 1, 1)
    ts = np.asarray(roi.tSeries, float)[:, int(view_get(v, "junkFrames", 1)):]
    sc = np.asarray(roi.scanCoords).astype(int) - 1
    keep = (co[sc[0], sc[1], sc[2]] >= clip[0]) & (co[sc[0], sc[1], sc[2]] <= clip[1])
    np.testing.assert_allclose(rep.values["lV1"]["scans"][0], _tsnr(ts[keep]), rtol=1e-9)


@pytest.mark.session
def test_example_roi_base_overlay(example):
    """On the volume base (the scan's mean image: one scan voxel per base voxel, so n_eff is the
    number of voxels); on the flat base it refuses."""
    v = example
    with pytest.raises(NotImplementedError, match="volume bases"):
        RB.roi_base_overlay_plot(v, 1, 1, 0, 0, 0, [], show=False)
    view_set(v, "curBase", 5)
    (spec,) = RB.roi_base_overlay_plot(v, [1, 3], 1, 0, 0, 0, [], show=False)
    p12, p13 = spec.panel("1,2"), spec.panel("1,3")
    n = int(p12.title.split("/")[0])
    assert p12.title.endswith(" [n=%d]" % n)              # base voxels = scan voxels
    assert "[n=" not in p13.title and p13.xlabel == "tseries-180216-092303"


@pytest.mark.session
def test_7t_temporal_and_image_snr(er_session_dir):
    """Two ROI files of the 7T session (lMT: 178 scan voxels, rMT_oriActivation: 126) on Raw
    scans 1 and 2, against loadROITSeries."""
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.io.tseries import load_roi_tseries
    from mrpytools.roi.ops import load_roi
    open_session(er_session_dir)
    try:
        from mrpytools.core.view import new_view
        v = new_view()
        for f in ("lMT", "rMT_oriActivation"):
            load_roi(v, [os.path.join(er_session_dir, "ROIs", f + ".mat")])
        rep = G.compute_temporal_snr(v, [], 1, 0, 0, 0, [], roi_list=[1, 2], scan_list=[1, 2],
                                     show=False)
        for r, name in ((1, "lMT"), (2, "rMT_oriActivation")):
            want = [_tsnr(np.asarray(load_roi_tseries(v, r, s).tSeries, float)) for s in (1, 2)]
            got = rep.values[name]
            np.testing.assert_allclose(got["scans"], want, rtol=1e-9)
            np.testing.assert_allclose(got["average"], np.mean(want, axis=0), rtol=1e-9)
        rep = G.compute_image_snr(v, [], 1, 0, 0, 0, [], white=2, grey=1, scan_list=[1],
                                  show=False)
        w = np.asarray(load_roi_tseries(v, 2, 1).tSeries, float)
        g = np.asarray(load_roi_tseries(v, 1, 1).tSeries, float)
        snr = g.mean(axis=0) / w.std(axis=0, ddof=1)
        np.testing.assert_allclose(rep.values["scans"][0][4:], [snr.mean(), np.std(snr, ddof=1)],
                                   rtol=1e-9)
    finally:
        close_session()


# ==============================================================================================
# the background interrogators' compute stages use no mlr, view or preference
# ==============================================================================================
import contextlib                                         # noqa: E402

from mrpytools.core.ui import UserInterface              # noqa: E402


class _RaisingUI(UserInterface):
    def _record(self, name, *args, **kwargs):
        raise AssertionError(f"compute used mlr.ui.{name}")


class _Forbidden:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise AssertionError(f"compute used {self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"compute called {self._name}")


@contextlib.contextmanager
def _without_mlr():
    """mlr's session, groups and views gone, a UI that fails on any call, and the names through
    which these modules reach mlr, the view and the preferences replaced by _Forbidden."""
    import mrpytools.analysis.eventrelated as ER
    import mrpytools.analysis.glmv2.design as GD
    import mrpytools.analysis.glmv2.statistics as GS
    import mrpytools.core.prefs as PR
    saved = (mlr.home_dir, mlr.session, mlr.groups, mlr.views)
    with pytest.MonkeyPatch.context() as mp:
        for mod in (H, RC, ER, GD, GS):
            for name in ("mlr", "view_get", "view_set", "get_pref"):
                if hasattr(mod, name):
                    mp.setattr(mod, name, _Forbidden(f"{mod.__name__}.{name}"))
        mp.setattr(PR, "get_pref", _Forbidden("prefs.get_pref"))
        previous = mlr.install_ui(_RaisingUI())
        mlr.home_dir = mlr.session = mlr.groups = None
        mlr.views = []
        try:
            yield
        finally:
            mlr.home_dir, mlr.session, mlr.groups, mlr.views = saved
            mlr.install_ui(previous)


class _Keep:
    def submit(self, task):
        self.task = task
        return "started"


def test_background_compute_stages_use_no_mlr(glm, tmp_path, monkeypatch):
    v, ds, _ = glm
    runner = _Keep()
    H.get_overlay_from_glm_analysis(v, params={"valueType": "er2beta", "sampleRange": "1:4"},
                                    scan_list=[1], runner=runner)
    task = runner.task
    with _without_mlr():
        result = task.compute(task.job, lambda f, t=None: None, lambda: False)
    assert task.install(v, result)[0] == "er2beta(left)"
    v2, _ = _ci_session(tmp_path / "second", monkeypatch)      # (now the session open)
    RC.rois_confidence_interval(v2, bootstrap_params=BOOT, seed=1, runner=runner)
    task = runner.task
    with _without_mlr():
        result = task.compute(task.job, lambda f, t=None: None, lambda: False)
    (p,) = task.install(v2, result)
    assert p.actual.shape[0] == 2
