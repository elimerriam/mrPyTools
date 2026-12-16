"""Tests for Concatenate's projectOutMeanVector (analysis/projection.py, analysis/concat.py),
mrDispOverlay (analysis/dispoverlay.py) and projectOutMeanVectorPlot (plot/projectionplot.py).

The arithmetic is checked against literal transcriptions of the MATLAB code below
(eventRelatedDetrend.m; projectOutMeanVector.m:136-201 with its write-back), on synthetic
sessions made in tmp_path (a known global component added to every voxel), end to end through
concatTSeries; GLM_v2's noise model of the preprocessing is checked against what concatTSeries
wrote. The example session is only read (projectOutMeanVector with a tSeries passed saves
nothing)."""

import os

import numpy as np
import pytest

from mrpytools.analysis import concat as C
from mrpytools.analysis import projection as P
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.dispoverlay import mr_disp_overlay
from mrpytools.analysis.signalproc import apply_hipass, event_related_detrend, hipass_filter
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.validate import isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, is_empty
from mrpytools.io.session import load_analysis_file
from mrpytools.io.tseries import load_tseries
from mrpytools.mlab import cell_items, cell_row, hot, mcolon, nanmean
from mrpytools.plot.projectionplot import get_r2_timecourse, project_out_mean_vector_plot

DIMS = (4, 5, 3)
TR = 1.5
JUNK = 1


# ------------------------------------------------------------------ literal MATLAB transcriptions
def ml_detrend(data, demean=0):
    """eventRelatedDetrend.m (no dispfig), statement by statement: a row is made a column; A =
    [(0:1/(n-1):1)' ones(n,1)]; regcoef = ((A'*A)^-1)*A'*data; the fit, or its slope part,
    removed."""
    data = np.array(data, dtype=float)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[0] == 1:                              # if (size(data,1)) == 1, data = data'
        data = data.T
    n = data.shape[0]
    A = np.column_stack([np.ravel(mcolon(0, 1 / (n - 1), 1)), np.ones(n)])
    regcoef = np.linalg.inv(A.T @ A) @ A.T @ data
    if demean:
        return data - A @ regcoef
    return data - np.outer(A[:, 0], regcoef[0, :])


def ml_project(source_ts, target_ts, frame_nums, tseries=None, all_voxels=False,
               scan_coords=None):
    """projectOutMeanVector.m:136-201 statement by statement (1-based frame lists), with the
    write-back into tSeries as MATLAB does it (an ROI's frame k of a run from column k)."""
    source_ts = np.atleast_2d(np.asarray(source_ts, dtype=float))
    if source_ts.shape[0] > 1:                                   # :137-141
        mvaf = nanmean(source_ts, axis=0)
    else:
        mvaf = source_ts[0]
    T = np.array(target_ts, dtype=float)
    n = T.shape[0]
    pm = np.zeros((n, len(frame_nums)))
    r = np.zeros_like(pm)
    recon = np.zeros_like(pm)
    smv = []
    out = None if tseries is None else np.array(tseries, dtype=float)
    for i, fr in enumerate(frame_nums):
        idx = np.asarray(fr) - 1
        mv = mvaf[idx]                                           # :153
        mv = ml_detrend(mv.reshape(-1, 1), 1).T[0]               # eventRelatedDetrend(mv',1)'
        mv = mv / np.linalg.norm(mv)                             # :159
        T[:, idx] = ml_detrend(T[:, idx].T).T                    # :164
        pm[:, i] = T[:, idx] @ mv                                # :165
        with np.errstate(invalid="ignore", divide="ignore"):
            r[:, i] = pm[:, i] / np.sqrt(np.sum(ml_detrend(T[:, idx].T, 1).T ** 2, axis=1))
            T[:, idx] = T[:, idx] - np.outer(pm[:, i], mv)       # :180
            recon[:, i] = pm[:, i] / np.sqrt(np.sum(ml_detrend(T[:, idx].T, 1).T ** 2, axis=1))
        if out is not None:                                      # :187-198
            if all_voxels:
                out[:, :, :, idx] = T[:, idx].reshape(out.shape[:3] + (len(idx),), order="F")
            else:
                x, y, s = (np.asarray(scan_coords[k], dtype=int) - 1 for k in range(3))
                for frame_num in range(len(idx)):
                    out[x, y, s, idx[frame_num]] = T[:, frame_num]
        smv.append(mv)
    return dict(tSeries=T, projectionMagnitude=pm, r=r, reconProjectionMagnitude=recon,
                sourceMeanVector=np.vstack(smv), out=out)


def _flat(data):
    """A 4-D series as voxels x frames, MATLAB's linear order."""
    return np.reshape(np.asarray(data, dtype=float), (-1, data.shape[3]), order="F")


# --------------------------------------------------------------------------- synthetic sessions
def _session(root, datas, junk=JUNK, translations=None, monkeypatch=None):
    """make_session (tests/_session_factory.py) with each scan's own number of frames."""
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    pix = (2.0, 2.0, 3.0)
    for i, d in enumerate(datas, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = pix
        pd[4, 0] = TR
        q = np.diag([*pix, 1.0])
        s = q.copy()
        if translations is not None:
            s[:3, 3] = translations[i - 1]
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=s,
                      sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{i:02d}.nii"), np.asarray(d, dtype=np.float32),
                          h, "float32")
    if monkeypatch is not None:
        monkeypatch.setattr(mlr, "warn", lambda m: None)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    n = len(datas)
    gp.update(description=[f"scan{i}" for i in range(1, n + 1)], junkFrames=[junk] * n,
              nFrames=[d.shape[3] - junk for d in datas])
    mr_init(sp, gp, home_dir=root)
    open_session(root)
    return new_view()


def _scan_roi(v, voxels, name, color="red", scan=1):
    """An ROI drawn in the scan's own voxels: getROICoordinates gives ``voxels`` back."""
    c = np.array([[float(p[i]) for p in voxels] for i in range(3)] + [[1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.asarray(view_get(v, "scanVoxelSize", scan),
                                                             float).reshape(1, 3),
                           xform=np.asarray(view_get(v, "scanXform", scan), float), coords=c,
                           color=color, sformCode=1.0))[1]


GLOBAL = None


def _datas(lengths=(21, 25), seed=4, amplitude=6.0):
    """Scans with a global component (one series, a different weight in each voxel) on noise
    and a baseline that differs between voxels."""
    rng = np.random.default_rng(seed)
    out, comps = [], []
    for k, t in enumerate(lengths):
        g = rng.standard_normal(t)
        w = 0.5 + rng.random(DIMS)
        base = 100 + 10 * k + 20 * rng.random(DIMS)
        out.append((base[..., None] + amplitude * w[..., None] * g
                    + rng.standard_normal(DIMS + (t,))).astype(np.float32))
        comps.append(g)
    return out, comps


@pytest.fixture
def sess(tmp_path, monkeypatch):
    datas, comps = _datas()
    v = _session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    view_set(v, "newROI", _scan_roi(v, [(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 2)], "src"))
    view_set(v, "newROI", _scan_roi(v, [(4, 5, 3), (3, 5, 3), (1, 4, 2)], "tgt", "blue"))
    view_set(v, "newROI", _scan_roi(v, [(2, 2, 1), (1, 3, 3)], "extra", "green"))
    yield v, datas, comps
    mlr.reset()


def _data(datas, k, junk=JUNK):
    return np.asarray(datas[k][..., junk:], dtype=float)


# ------------------------------------------------------------------------------- the arithmetic
def test_event_related_detrend_matches_both_forms():
    """signalproc.event_related_detrend is eventRelatedDetrend with and without its second
    argument (projectOutMeanVector uses both: the slope only for the target, the whole fit for
    the mean vector and the norms)."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((37, 6)) + np.arange(37)[:, None] * 0.3 + 5
    for demean in (0, 1):
        np.testing.assert_allclose(event_related_detrend(x, bool(demean)), ml_detrend(x, demean),
                                   rtol=0, atol=1e-12)
    keep = event_related_detrend(x)                  # the mean kept, the slope gone
    assert not np.allclose(keep.mean(axis=0), 0)
    np.testing.assert_allclose(event_related_detrend(keep, True), event_related_detrend(x, True),
                               atol=1e-12)


@pytest.mark.parametrize("segments", [[(0, 39)], [(0, 9), (10, 19), (20, 29), (30, 39)]])
def test_project_out_matches_the_transcription(segments):
    rng = np.random.default_rng(2)
    t = 40
    g = rng.standard_normal(t)
    src = g + 0.3 * rng.standard_normal((7, t))
    src[2, 5] = np.nan                                      # nanmean ignores it
    tgt = 50 + np.outer(rng.random(9) + 0.5, g) + rng.standard_normal((9, t)) \
        + np.arange(t) * 0.05
    frames = [np.arange(a, b + 1) + 1 for a, b in segments]
    want = ml_project(src, tgt, frames)
    got_ts = tgt.copy()
    got = P.project_out(nanmean(src, axis=0), got_ts, segments)
    for k in ("projectionMagnitude", "r", "reconProjectionMagnitude", "sourceMeanVector"):
        np.testing.assert_allclose(got[k], want[k], rtol=1e-10, atol=1e-12, err_msg=k)
    np.testing.assert_allclose(got_ts, want["tSeries"], rtol=1e-12, atol=1e-10)
    # what the numbers mean: r is each voxel's correlation with the source's mean, the
    # projection leaves nothing along u, u is a detrended, demeaned unit vector
    for i, (a, b) in enumerate(segments):
        u = got["sourceMeanVector"][i]
        assert abs(np.linalg.norm(u) - 1) < 1e-12 and abs(u.sum()) < 1e-10
        assert abs(u @ np.arange(b - a + 1)) < 1e-9
        m = nanmean(src, axis=0)[a:b + 1]
        for vox in range(3):
            rr = np.corrcoef(event_related_detrend(tgt[vox, a:b + 1]), m)[0, 1]
            # (corrcoef demeans but does not detrend the mean: detrend both)
            rr = np.corrcoef(event_related_detrend(tgt[vox, a:b + 1], True),
                             event_related_detrend(m, True))[0, 1]
            assert got["r"][vox, i] == pytest.approx(rr, abs=1e-10)
        assert np.max(np.abs(got_ts[:, a:b + 1] @ u)) < 1e-9


def test_matrix_mode_is_matlabs_example():
    """projectOutMeanVector([], noise, signal) (its help's example): no view, the matrices as
    ROIs without coordinates, all frames one segment, the projected series in the ROI."""
    rng = np.random.default_rng(3)
    noise = rng.random((1, 1000))
    signal = noise + rng.random((50, 1000))
    p, ts = P.project_out_mean_vector(None, noise, signal)
    assert ts is None and p.name == "target" and p.sourceName == "source" and p.n == 50
    assert "linearCoords" not in p and is_empty(p.scanCoords)
    want = ml_project(noise, signal, [np.arange(1, 1001)])
    for k in ("projectionMagnitude", "r", "reconProjectionMagnitude", "sourceMeanVector",
              "tSeries"):
        np.testing.assert_allclose(p[k], want[k], rtol=1e-10, atol=1e-10, err_msg=k)
    assert p.notes == "target data passed into function projectOutMeanVector"
    # a several-voxel source: its nanmean
    src = noise + 0.1 * rng.random((5, 1000))
    p2, _ = P.project_out_mean_vector(None, src, signal)
    np.testing.assert_allclose(p2.sourceMeanVector,
                               ml_project(src, signal, [np.arange(1, 1001)])["sourceMeanVector"],
                               rtol=1e-10, atol=1e-12)


def test_unequal_runs_and_matlab_error():
    """Runs of different lengths: MATLAB's sourceMeanVector(i,:) = meanVector fails at the
    second; the port keeps a row per run in a cell."""
    rng = np.random.default_rng(5)
    mean = rng.standard_normal(30)
    tgt = rng.standard_normal((4, 30)) + 10
    out = P.project_out(mean, tgt.copy(), [(0, 11), (12, 29)])
    smv = out["sourceMeanVector"]
    assert smv.dtype == object and [c.shape for c in cell_items(smv)] == [(1, 12), (1, 18)]
    with pytest.raises(ValueError, match="1-by-12 and the size of the right side is 1-by-18"):
        P.project_out(mean, tgt.copy(), [(0, 11), (12, 29)], matlab=True)


def test_source_mean_with_a_nan_or_nothing_left_raises():
    """Not in MATLAB: a segment whose source mean has a NaN (every source voxel NaN in a frame:
    nanmean of NaNs) or nothing left once detrended and demeaned (a constant or straight-line
    mean: 0/0) would make every target voxel of the segment NaN; SourceMeanError names the
    source and the segment before anything is projected. matlab=True: MATLAB's NaN."""
    rng = np.random.default_rng(12)
    mean = rng.standard_normal(30)
    tgt = rng.standard_normal((4, 30)) + 10
    bad = mean.copy()
    bad[17] = np.nan                                            # in the second run
    ts = tgt.copy()
    with pytest.raises(P.SourceMeanError, match=r"of the source, src, is NaN in 1 of the 15 "
                                                r"frames of run 2 of 2 \(frames 16-30\) of scan "
                                                r"Raw:3: no voxel of the source has data"):
        P.project_out(bad, ts, [(0, 14), (15, 29)], source_name="src", where="scan Raw:3")
    np.testing.assert_array_equal(ts, tgt)                      # nothing projected, not run 1
    out = P.project_out(bad, ts, [(0, 14), (15, 29)], matlab=True)
    assert np.all(np.isnan(ts[:, 15:])) and np.all(np.isfinite(ts[:, :15]))
    assert np.all(np.isnan(out["r"][:, 1])) and np.all(np.isfinite(out["r"][:, 0]))
    # a constant, a straight line, zeros: no component to project out
    for flat in (np.full(30, 100.0), 3 + 0.5 * np.arange(30.0), np.zeros(30)):
        with pytest.raises(P.SourceMeanError, match=r"constant, or a straight line, over the 30 "
                                                    r"frames of frames 1-30: nothing of it is left"):
            P.project_out(flat, tgt.copy(), [(0, 29)])
    # float32 data with a small variance are far from the threshold
    small = (100 + 1e-4 * rng.standard_normal(30)).astype(np.float32).astype(float)
    P.project_out(small, tgt.copy(), [(0, 29)])
    # an isolated NaN in one source voxel is ignored by nanmean (MATLAB's too)
    src = mean + 0.1 * rng.standard_normal((3, 30))
    src[1, 4] = np.nan
    P.project_out(nanmean(src, axis=0), tgt.copy(), [(0, 29)])


def test_source_without_data_in_the_passed_series(sess):
    v, datas, _ = sess
    data = _data(datas, 0)
    src = _coords(v, "src")
    xs, ys, ss = (src[k].astype(int) - 1 for k in range(3))
    data[xs[0], ys[0], ss[0], :] = np.nan                       # one voxel: ignored (nanmean)
    P.project_out_mean_vector(v, "src", "tgt", data, scan=1, group=1)
    data[xs, ys, ss, :] = np.nan                                # every voxel of the source
    with pytest.raises(P.SourceMeanError, match=r"source, src, is NaN in 20 of the 20 frames of "
                                                r"scan Raw:1: no voxel"):
        P.project_out_mean_vector(v, "src", "tgt", data, scan=1, group=1)
    with pytest.raises(P.SourceMeanError, match="20 frames of my data:"):
        P.project_out_mean_vector(v, "src", "tgt", data, scan=1, group=1, data_name="my data")
    # MATLAB: the target's voxels NaN, silently
    _, out = P.project_out_mean_vector(v, "src", "tgt", data, scan=1, group=1, matlab=True)
    tgt = _coords(v, "tgt")
    assert np.all(np.isnan(out[tuple(tgt[k].astype(int) - 1 for k in range(3))]))
    # a concatenation's run: named in the error
    ci = MatStruct(n=2.0, runTransition=np.array([[1.0, 10.0], [11.0, 20.0]]))
    data2 = _data(datas, 0)
    data2[xs, ys, ss, 12] = np.nan
    with pytest.raises(P.SourceMeanError, match=r"NaN in 1 of the 10 frames of run 2 of 2 "
                                                r"\(frames 11-20\) of scan Raw:1"):
        P.project_out_mean_vector(v, "src", None, data2, scan=1, group=1, concat_info=ci,
                                  n_frames=20)


# ------------------------------------------------------------------------- with a view and ROIs
def _coords(v, name):
    from mrpytools.core.roi_coords import get_roi_coordinates
    c, _ = get_roi_coordinates(v, view_get(v, "roiNum", name), 1, 1)
    return c


def test_whole_scan_with_passed_tseries(sess):
    v, datas, _ = sess
    data = _data(datas, 0)
    p, out = P.project_out_mean_vector(v, None, None, data, scan=1, group=1)
    assert p.name == P.ALL_VOXELS_TARGET and p.sourceName == P.ALL_VOXELS_SOURCE
    assert p.tSeries is None and out.shape == data.shape
    nf = data.shape[3]
    want = ml_project(_flat(data), _flat(data), [np.arange(1, nf + 1)], data, all_voxels=True)
    np.testing.assert_allclose(out, want["out"], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(p.r, want["r"], rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(np.ravel(p.linearCoords), np.arange(1, data[..., 0].size + 1))
    assert p.linearCoords.shape == (data[..., 0].size, 1)
    assert p.notes == "All voxels in scan Raw:1" and p.sformCode == 1
    np.testing.assert_array_equal(data, _data(datas, 0))         # the input is not changed
    # nargout=1: the target's series in the ROI, no data back
    p1, out1 = P.project_out_mean_vector(v, None, None, data, scan=1, group=1, nargout=1)
    assert out1 is None
    np.testing.assert_allclose(p1.tSeries, want["tSeries"], rtol=1e-10, atol=1e-9)


def test_rois_by_name_number_and_combination(sess):
    v, datas, _ = sess
    data = _data(datas, 0)
    nf = data.shape[3]
    frames = [np.arange(1, nf + 1)]
    src, tgt = _coords(v, "src"), _coords(v, "tgt")

    def series(c):
        x, y, s = (c[k].astype(int) - 1 for k in range(3))
        return data[x, y, s, :]

    # source ROI by name, target ROI by number
    p, out = P.project_out_mean_vector(v, "src", 2.0, data, scan=1, group=1)
    want = ml_project(series(src), series(tgt), frames, data, scan_coords=tgt)
    assert p.name == "tgt" and p.sourceName == "src"
    np.testing.assert_allclose(out, want["out"], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(p.r, want["r"], rtol=1e-9)
    lin = np.ravel_multi_index(tuple(tgt[k].astype(int) - 1 for k in range(3)), DIMS,
                               order="F") + 1
    np.testing.assert_array_equal(np.ravel(p.linearCoords), lin)
    # only the target's voxels changed
    changed = np.any(out != data, axis=3)
    assert changed.sum() == tgt.shape[1]
    # a list of ROIs: combined (union in the first's frame), named after them in number order
    p2, _ = P.project_out_mean_vector(v, ["extra", "src"], None, data, scan=1, group=1)
    assert p2.sourceName == "Combination_of_src_extra"
    union = np.unique(np.hstack([src, _coords(v, "extra")]).T, axis=0).T
    want2 = ml_project(series(union), _flat(data), frames)
    np.testing.assert_allclose(p2.r, want2["r"], rtol=1e-9, atol=1e-12)
    # a cell (object array) of names and numbers, the params struct form
    pp = MatStruct(sourceROI=cell_row(["src", 3.0]), targetROI=cell_row(["tgt"]))
    p3, _ = P.project_out_mean_vector(v, pp, None, data, scan=1, group=1)
    assert p3.sourceName == "Combination_of_src_extra" and p3.name == "tgt"


def test_roi_target_of_a_concatenation_write_back(sess):
    """A concatenation's runs projected separately (concatInfo.runTransition); an ROI target
    written back frame by frame. MATLAB (projectOutMeanVector.m:193-196) copies the k-th frame
    of each run from column k -- the first run's: matlab=True."""
    v, datas, _ = sess
    data = np.concatenate([_data(datas, 0)[..., :20], _data(datas, 1)[..., :20]], axis=3)
    ci = MatStruct(n=2.0, runTransition=np.array([[1.0, 20.0], [21.0, 40.0]]))
    tgt = _coords(v, "tgt")
    x, y, s = (tgt[k].astype(int) - 1 for k in range(3))
    frames = [np.arange(1, 21), np.arange(21, 41)]
    want = ml_project(_flat(data), data[x, y, s, :], frames, data, scan_coords=tgt)
    p, out = P.project_out_mean_vector(v, None, "tgt", data, scan=1, group=1, concat_info=ci,
                                       n_frames=40, matlab=True)
    np.testing.assert_allclose(out, want["out"], rtol=1e-10, atol=1e-9)    # MATLAB's frames
    pf, outf = P.project_out_mean_vector(v, None, "tgt", data, scan=1, group=1, concat_info=ci,
                                         n_frames=40)
    np.testing.assert_allclose(outf[x, y, s, :], want["tSeries"], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(outf[x, y, s, :20], out[x, y, s, :20])      # the first run agrees
    assert not np.allclose(outf[x, y, s, 20:], out[x, y, s, 20:])          # not the second
    np.testing.assert_allclose(out[x, y, s, 20:], want["tSeries"][:, :20], rtol=1e-10, atol=1e-9)
    assert pf.r.shape == (tgt.shape[1], 2) and pf.sourceMeanVector.shape == (2, 20)


def test_remove_junk_and_frames_from_the_view(sess):
    """Read from the scan (no tSeries): loadTSeries' every frame, junk ones too; frames 1 to
    nFrames are projected unless removeJunk, which takes the frames after the junk ones and
    returns only those."""
    v, datas, _ = sess
    raw = np.asarray(datas[0], dtype=float)
    nf = raw.shape[3] - JUNK
    p, _ = P.project_out_mean_vector(v, "src", "tgt", scan=1, group=1, nargout=1)
    tgt, src = _coords(v, "tgt"), _coords(v, "src")
    x, y, s = (tgt[k].astype(int) - 1 for k in range(3))
    xs, ys, ss = (src[k].astype(int) - 1 for k in range(3))
    want = ml_project(raw[xs, ys, ss, :], raw[x, y, s, :], [np.arange(1, nf + 1)])
    np.testing.assert_allclose(p.tSeries, want["tSeries"], rtol=1e-10, atol=1e-9)
    assert p.tSeries.shape[1] == raw.shape[3]                   # (the last frame unprojected)
    pj, _ = P.project_out_mean_vector(v, "src", "tgt", scan=1, group=1, nargout=1,
                                      remove_junk=True)
    want_j = ml_project(raw[xs, ys, ss, :], raw[x, y, s, :], [np.arange(JUNK + 1, nf + JUNK + 1)])
    np.testing.assert_allclose(pj.tSeries, want_j["tSeries"][:, JUNK:], rtol=1e-10, atol=1e-9)
    assert pj.tSeries.shape[1] == nf
    # with a tSeries passed and removeJunk: the data returned without the junk frames
    _, out = P.project_out_mean_vector(v, None, None, raw, scan=1, group=1, remove_junk=True)
    assert out.shape[3] == nf


def test_errors_and_messages(sess, headless_ui):
    v, datas, _ = sess
    data = _data(datas, 0)
    p, ts = P.project_out_mean_vector(v, MatStruct(sourceROI=None), None, data)
    assert ts is None and "(projectOutMeanVector) Passed in params structure is not valid" in \
        headless_ui.messages
    with pytest.raises(RuntimeError, match="No valid ROIs found"):
        P.project_out_mean_vector(v, "nope", None, data, scan=1, group=1)
    assert "(projectOutMeanVector) Could not find ROI nope. Ignoring." in headless_ui.messages
    with pytest.raises(RuntimeError, match="No valid ROIs found"):
        P.project_out_mean_vector(v, 9.0, None, data, scan=1, group=1)
    # an ROI wholly outside the scan
    view_set(v, "newROI", _scan_roi(v, [(40, 40, 40)], "far"))
    with pytest.raises(ValueError, match="The source ROI far has no voxels in scan Raw:1"):
        P.project_out_mean_vector(v, "far", None, data, scan=1, group=1)
    with pytest.raises(ValueError, match="target ROI far has no voxels"):
        P.check_rois(v, MatStruct(sourceROI=None, targetROI=cell_row(["far"])), 1, 1)
    P.check_rois(v, MatStruct(sourceROI=None, targetROI=None), 1, 1)
    # a time series matrix as target with a view: no linearCoords (MATLAB fails), and no voxels
    # to write back into a passed tSeries
    mat = _flat(data)[:3]
    pm_, _ = P.project_out_mean_vector(v, None, mat, None, scan=1, group=1, nargout=1)
    assert pm_.linearCoords is None
    with pytest.raises(ValueError, match="no voxels to write back"):
        P.project_out_mean_vector(v, None, mat, data, scan=1, group=1)


def test_an_roi_not_loaded_is_loaded_from_the_roi_folder(sess):
    from mrpytools.io.session import save_roi_file
    v, datas, _ = sess
    roi = _scan_roi(v, [(1, 2, 3), (2, 2, 3)], "onDisk")
    save_roi_file(roi, view_get(v, "roiDir"))
    assert view_get(v, "roiNum", "onDisk") is None
    p, _ = P.project_out_mean_vector(v, "onDisk", "tgt", _data(datas, 0), scan=1, group=1)
    assert p.sourceName == "onDisk" and view_get(v, "roiNum", "onDisk") == 4    # (loadROI)


def test_params_dialog(sess, headless_ui, monkeypatch):
    """projectOutMeanVectorParams: two lists, 'Whole scan' first, nothing ticked; Cancel or
    nothing ticked in either ends; 'Whole scan' wins over ROIs ticked with it."""
    v, _, _ = sess
    answers = []
    monkeypatch.setattr(headless_ui, "select_from_list",
                        lambda title, items, pre=None, **k: (answers.append((title, list(items),
                                                                             list(pre or []))),
                                                             replies.pop(0))[1])
    replies = [[2, 4], [1, 3]]
    p = P.project_out_mean_vector_params(v)
    assert answers[0] == (P.SOURCE_TITLE, ["Whole scan", "src", "tgt", "extra"], [])
    assert answers[1][0] == P.TARGET_TITLE
    assert list(np.ravel(p.sourceROI)) == ["src", "extra"] and p.targetROI is None
    for replies in ([None], [[]], [[2], None], [[2], []]):
        assert P.project_out_mean_vector_params(v) is None
    d = P.project_out_mean_vector_params(v, True)
    assert d.sourceROI is None and d.targetROI is None


# ------------------------------------------------------------------------- concatTSeries, whole
def _manual_concat(datas, filter_type, percent, project):
    """concatTSeries' processing of each scan, by the validated filter code and the
    transcription above: (data per scan, mean vector per scan)."""
    outs, vectors = [], []
    for d in datas:
        x = np.asarray(d[..., JUNK:], dtype=float)
        n = x.shape[3]
        f = _flat(x)
        if filter_type == "Detrend and highpass":
            f = apply_hipass(f, hipass_filter(n, TR, 0.01))
        x = f.reshape(x.shape, order="F")
        if project is not None:
            want = project(x)
            x = want["out"]
            vectors.append(want["sourceMeanVector"])
        if percent:
            x = x / x.mean(axis=3, keepdims=True)
        outs.append(x)
    return outs, vectors


def _concat_params(v, **changes):
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.projectOutMeanVector = 1
    for k, val in changes.items():
        p[k] = val
    return p


def _read_concat(v, group="Concatenation", scan=1):
    g = view_get(v, "groupNum", group)
    return load_tseries(v, scan, None, None, None, None, "double", g), g


def test_concat_whole_scan_projection_end_to_end(sess):
    v, datas, comps = sess
    p = _concat_params(v)
    assert p.projectOutMeanVectorParams.sourceROI is None       # defaultParams: whole scans
    concat_tseries(v, p)
    cat, g = _read_concat(v)

    def proj(x):
        return ml_project(_flat(x), _flat(x), [np.arange(1, x.shape[3] + 1)], x, all_voxels=True)
    outs, vectors = _manual_concat(datas, "Detrend and highpass", True, proj)
    np.testing.assert_allclose(cat, np.concatenate(outs, axis=3), rtol=2e-6, atol=2e-6)
    ci = view_get(v, "concatInfo", 1, g)
    assert list(ci.fieldnames)[-3:] == ["filterType", "projection", "runTransition"]
    projs = cell_items(ci.projection)
    assert len(projs) == 2 and all(pr.fieldnames == ["sourceName", "sourceMeanVector"]
                                   for pr in projs)
    for pr, u, n in zip(projs, vectors, (20, 24)):
        assert pr.sourceName == "allVoxels_source"
        assert np.shape(pr.sourceMeanVector) == (1, n)              # a row per run
        np.testing.assert_allclose(pr.sourceMeanVector, u, rtol=1e-8, atol=1e-10)
    # the global component is gone: every voxel's correlation with it is ~0 afterwards
    for k, (a, b) in enumerate(np.asarray(ci.runTransition, dtype=int)):
        seg = _flat(cat[..., a - 1:b])
        gk = event_related_detrend(comps[k][JUNK:], True)
        before = _flat(np.asarray(datas[k][..., JUNK:], dtype=float))
        r_before = np.corrcoef(np.vstack([before, gk]))[-1, :-1]
        r_after = np.corrcoef(np.vstack([seg, gk]))[-1, :-1]
        assert np.median(np.abs(r_before)) > 0.8 and np.max(np.abs(r_after)) < 0.2
    # the params kept with the scan
    saved = matfile.loadmat(os.path.splitext(view_get(v, "tseriesPath", 1, g))[0] + ".mat")
    assert saved["params"].projectOutMeanVector == 1
    assert saved["params"].projectOutMeanVectorParams.sourceROI is None


def test_projection_analysis_saved_and_overlays(sess, headless_ui):
    v, datas, _ = sess
    p = _concat_params(v, projectOutMeanVectorParams=MatStruct(sourceROI=cell_row(["src"]),
                                                               targetROI=None))
    concat_tseries(v, p)
    g = view_get(v, "groupNum", "Concatenation")
    path = os.path.join(mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")
    a = matfile.loadmat(path)["projectionAnal"]
    assert a.name == a.type == "projectionAnal" and a.function == "" and a.guiFunction == ""
    assert a.groupName == "Concatenation" and a.reconcileFunction == "defaultReconcileParams"
    names = [o.name for o in a.overlays]
    assert names == ["r1", "r2", "mean_r"] and a.curOverlay == 1
    cmap = np.vstack([np.flipud(np.fliplr(hot(128))), hot(128)])
    for o in a.overlays:
        assert o.colormapType == "setRangeToMaxAroundZero"
        assert o.interrogator == "projectOutMeanVectorPlot" and o.function == ""
        np.testing.assert_array_equal(o.range, [[-1, 1]])
        np.testing.assert_array_equal(o.clip, [[0.1, -0.1]])
        np.testing.assert_allclose(o.colormap, cmap)
        assert o.params.scanNum == 1 and o.alpha == 1
    d = cell_items(a.d)
    assert len(d) == 1
    runs = cell_items(d[0])
    assert [r.fieldnames for r in runs] == [["sourceName", "sourceMeanVector",
                                             "reconProjectionMagnitude", "linearCoords"]] * 2
    # r of each run is the correlation of each voxel (after the filter) with the source's mean
    src = _coords(v, "src")
    xs, ys, ss = (src[k].astype(int) - 1 for k in range(3))
    datas_f, _ = _manual_concat(datas, "Detrend and highpass", False, None)
    for k, (o, run) in enumerate(zip(list(a.overlays)[:2], runs)):
        x = datas_f[k]
        want = ml_project(x[xs, ys, ss, :], _flat(x), [np.arange(1, x.shape[3] + 1)])
        r = np.asarray(cell_items(o.data)[0])
        np.testing.assert_allclose(_flat(r[..., None])[:, 0], want["r"][:, 0], rtol=1e-7,
                                   atol=1e-9)
        np.testing.assert_allclose(np.ravel(run.reconProjectionMagnitude),
                                   want["reconProjectionMagnitude"][:, 0], rtol=1e-7)
        assert run.sourceName == "src"
    mean_r = np.asarray(cell_items(list(a.overlays)[2].data)[0])
    r1, r2 = (np.asarray(cell_items(o.data)[0]) for o in list(a.overlays)[:2])
    np.testing.assert_allclose(mean_r, r1 / 2 + r2 / 2)            # meanOverlay + overlay/n
    # projectionAnal was not loaded in the view, so it is not now either (MATLAB reloads only)
    assert "projectionAnal" not in (view_get(v, "analysisNames") or [])
    assert view_get(v, "curGroup") == 1


def test_single_scan_overlay_is_r_and_roi_target_zero_elsewhere(sess):
    v, datas, _ = sess
    p = _concat_params(v, scanList=np.array([[2.0]]),
                       projectOutMeanVectorParams=MatStruct(sourceROI=None,
                                                            targetROI=cell_row(["tgt"])))
    concat_tseries(v, p)
    a = load_analysis_file(os.path.join(mlr.home_dir, "Concatenation", "projectionAnal",
                                        "projectionAnal.mat"))
    assert [o.name for o in a.overlays] == ["r"]
    r = np.asarray(cell_items(list(a.overlays)[0].data)[0])
    tgt = _coords(v, "tgt")
    inside = np.zeros(DIMS, bool)
    inside[tuple(tgt[k].astype(int) - 1 for k in range(3))] = True
    assert np.all(r[~inside] == 0) and np.all(r[inside] != 0)


def test_reloaded_where_already_loaded_and_merged_on_a_second_concatenation(sess, headless_ui):
    """concatTSeries.m:466-476: a projectionAnal loaded in the concatenation group of the view
    is deleted and loaded again; a second concatenation into the group finds the file and
    saveAnalysis asks (overwritePolicy 'Ask': Merge, the dialog's default without a GUI)."""
    v, datas, _ = sess
    concat_tseries(v, _concat_params(v))
    g = view_get(v, "groupNum", "Concatenation")
    view_set(v, "curGroup", g)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(
        mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")))
    old = view_get(v, "analysis")
    view_set(v, "curGroup", 1)
    concat_tseries(v, _concat_params(v, scanList=np.array([[2.0]])))
    assert view_get(v, "curGroup") == 1                              # back on the view's group
    view_set(v, "curGroup", g)
    new = view_get(v, "analysis", view_get(v, "analysisNum", "projectionAnal"))
    assert new is not old and view_get(v, "analysisNames") == ["projectionAnal"]
    # merged: scan 1's r1 r2 mean_r and scan 2's r
    names = [o.name for o in new.overlays]
    assert set(names) == {"r", "r1", "r2", "mean_r"}
    by = {o.name: cell_items(o.data) for o in new.overlays}
    assert by["r"][1] is not None and by["r1"][0] is not None
    d = cell_items(new.d)
    assert len(cell_items(d[0])) == 2 and len(cell_items(d[1])) == 1
    assert any("Reloading with current analysis" in m for m in headless_ui.messages)
    assert any(c.args[0] == "projectionAnal.mat already exists"
               for c in headless_ui.calls_to("params_dialog"))


def test_a_failed_concatenation_reconciles_the_analyses_of_the_views_on_its_group(sess,
                                                                                 monkeypatch):
    """A concatenation into a group a view shows with projectionAnal loaded fails half-way: the
    new scan had given that analysis a slot (newScan reconciles the views on the group); taking
    the scan out reconciles them again -- the overlays and d one scan long, as before."""
    v, datas, _ = sess
    concat_tseries(v, _concat_params(v))
    g = view_get(v, "groupNum", "Concatenation")
    view_set(v, "curGroup", g)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(
        mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")))

    def shapes():
        a = view_get(v, "analysis")
        return [np.shape(o.data) for o in a.overlays] + [np.shape(a.d)]
    assert set(shapes()) == {(1, 1)}
    view_set(v, "curGroup", 1)
    p = _concat_params(v)                            # Raw's scans into Concatenation again
    view_set(v, "curGroup", g)

    def fail(*a, **k):
        raise MemoryError("(test) no memory for run 2")
    monkeypatch.setattr(C, "append_tseries", fail)
    with pytest.raises(MemoryError):
        concat_tseries(v, p)
    assert view_get(v, "nScans", g) == 1 and set(shapes()) == {(1, 1)}
    assert all(cell_items(o.data)[0] is not None for o in view_get(v, "analysis").overlays)


def test_dialogs_and_cancel(sess, headless_ui, monkeypatch):
    """The checkbox row, then the two lists; Cancel in either list ends the command with nothing
    written (no group)."""
    v, _, _ = sess
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d,
                        projectOutMeanVector=1))

    def lists(seq, shown=None):
        """the scans' selectInList ('Select Scans') answers scans 1 and 2; the ROI lists answer
        in turn from ``seq`` (or are noted in ``shown``)"""
        def select(title, items, pre=None, **k):
            if title == "Select Scans":
                return [1, 2]
            if shown is not None:
                return shown.append(title)
            return seq.pop(0)
        monkeypatch.setattr(headless_ui, "select_from_list", select)
    for replies in ([None], [[1], None]):
        lists(list(replies))
        assert concat_tseries(v) is None
    assert view_get(v, "groupNames") == ["Raw"]
    lists([[2], [3]])
    p = concat_tseries(v, just_get_params=True)
    assert list(np.ravel(p.projectOutMeanVectorParams.sourceROI)) == ["src"]
    assert list(np.ravel(p.projectOutMeanVectorParams.targetROI)) == ["tgt"]
    # without the checkbox no ROI list is shown
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d))
    shown = []
    lists([], shown)
    q = concat_tseries(v, just_get_params=True)
    assert not shown and q.projectOutMeanVector == 0 and "projectOutMeanVectorParams" not in q


def test_roi_without_voxels_stops_before_anything_is_written(sess):
    v, _, _ = sess
    view_set(v, "newROI", _scan_roi(v, [(40, 40, 40)], "far"))
    p = _concat_params(v, projectOutMeanVectorParams=MatStruct(sourceROI=cell_row(["far"]),
                                                               targetROI=None))
    with pytest.raises(ValueError, match="source ROI far has no voxels"):
        concat_tseries(v, p)
    assert view_get(v, "groupNames") == ["Raw"]


def test_missing_projection_params_are_refused(sess, headless_ui):
    """A script that sets only the checkbox: MATLAB fails on the missing field
    (concatTSeries.m:327) after it has made the new group; here a clear error naming the field
    before anything is written (no group, no question about mrSession.mat). A struct without
    sourceROI or targetROI likewise; [] -- None -- is MATLAB's whole scan out of the whole
    scan."""
    v, datas, _ = sess
    p = concat_tseries(v, just_get_params=True, default_params=True)
    p.rmfield("projectOutMeanVectorParams")
    p.projectOutMeanVector = 1
    with pytest.raises(ValueError, match="params has no field projectOutMeanVectorParams"):
        concat_tseries(v, p)
    p.projectOutMeanVectorParams = MatStruct(sourceROI=cell_row(["src"]))
    with pytest.raises(ValueError, match="projectOutMeanVectorParams has no field targetROI"):
        concat_tseries(v, p)
    assert view_get(v, "groupNames") == ["Raw"]
    assert not [c for c in headless_ui.calls_to("ask_question") if "mrSession.mat" in c.args[0]]
    assert not os.path.exists(os.path.join(mlr.home_dir, "Concatenation"))
    # without the checkbox the field is not needed
    p.projectOutMeanVector = 0
    p.rmfield("projectOutMeanVectorParams")
    p.newGroupName = "Plain"
    concat_tseries(v, p)
    assert "projection" not in view_get(v, "concatInfo", 1, view_get(v, "groupNum", "Plain"))
    # [] (None): projectOutMeanVector(view, [], [], data) -- the whole scan out of the whole scan
    p.projectOutMeanVector = 1
    p.projectOutMeanVectorParams = None
    p.newGroupName = "Empty"
    concat_tseries(v, p)
    ci = view_get(v, "concatInfo", 1, view_get(v, "groupNum", "Empty"))
    assert cell_items(ci.projection)[0].sourceName == "allVoxels_source"


def test_warped_scans_take_the_rois_voxels_in_the_warp_base_scan(tmp_path, monkeypatch):
    """Scan 2's sform is shifted by one voxel: warped onto scan 1, its data are in scan 1's
    grid, where the target ROI's voxels are (fixed); MATLAB takes them in scan 2's own grid
    (matlab=True), one voxel off. Both checked against the transcription at the base grid's
    voxels: the shift is a whole voxel, so the linear warp is exact -- scan 2's voxel x at scan
    1's x+1, NaN at x = 1."""
    datas, _ = _datas((21, 21), seed=7)
    v = _session(str(tmp_path / "s"), datas, translations=[(0, 0, 0), (2.0, 0, 0)],
                 monkeypatch=monkeypatch)
    try:
        view_set(v, "newROI", _scan_roi(v, [(2, 2, 2), (3, 3, 2)], "tgt"))
        base = dict(filterType="None", percentSignal=0, warp=1, warpBaseScan=1.0,
                    warpInterpMethod="linear",
                    projectOutMeanVectorParams=MatStruct(sourceROI=None,
                                                         targetROI=cell_row(["tgt"])))
        concat_tseries(v, _concat_params(v, newGroupName="Fixed", **base))
        concat_tseries(v, _concat_params(v, newGroupName="Matlab", **base), matlab=True)
        fx, gf = _read_concat(v, "Fixed")
        mt, gm = _read_concat(v, "Matlab")
        lin_f = cell_items(matfile.loadmat(os.path.join(
            mlr.home_dir, "Fixed", "projectionAnal", "projectionAnal.mat"))
            ["projectionAnal"].d)[0]
        lin_m = cell_items(matfile.loadmat(os.path.join(
            mlr.home_dir, "Matlab", "projectionAnal", "projectionAnal.mat"))
            ["projectionAnal"].d)[0]
        lf = [np.ravel(r.linearCoords).astype(int) for r in cell_items(lin_f)]
        lm = [np.ravel(r.linearCoords).astype(int) for r in cell_items(lin_m)]
        assert np.array_equal(lf[0], lf[1]) and np.array_equal(lf[0], lm[0])
        assert not np.array_equal(lm[0], lm[1])                    # scan 2's own grid
        nf = 20
        # scan 2 warped onto scan 1's grid, written out: its voxel x at x+1, NaN at x = 1
        warped = np.full(DIMS + (nf,), np.nan)
        warped[1:] = _data(datas, 1)[:-1]
        tgt = _coords(v, "tgt")
        own = tgt - np.array([[1.0], [0.0], [0.0]])                # tgt in scan 2's own grid

        def projected(coords):
            x, y, s = (coords[k].astype(int) - 1 for k in range(3))
            return ml_project(_flat(warped), warped[x, y, s, :], [np.arange(1, nf + 1)], warped,
                              scan_coords=coords)["out"]
        np.testing.assert_allclose(fx[..., nf:], projected(tgt), rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(mt[..., nf:], projected(own), rtol=1e-6, atol=1e-4)
        # the voxels of the target projected, the others as warped (NaN outside scan 2)
        lin = np.ravel_multi_index(tuple(tgt[k].astype(int) - 1 for k in range(3)), DIMS,
                                   order="F") + 1
        np.testing.assert_array_equal(lf[1], np.sort(lin))
        changed = np.flatnonzero(_flat(~((fx[..., nf:] == warped) | np.isnan(warped)))
                                 .any(axis=1)) + 1
        assert set(changed) == set(lin)
        np.testing.assert_array_equal(np.isnan(fx[0, ..., nf:]), True)
        # run 1, not warped, is the same both ways
        np.testing.assert_array_equal(fx[..., :nf], mt[..., :nf])
    finally:
        mlr.reset()


def test_a_warped_source_outside_the_scan_stops_and_the_scan_is_taken_out(tmp_path, monkeypatch,
                                                                         headless_ui):
    """A source ROI in the margin that scan 2, warped onto scan 1's grid, does not cover: its
    voxels are NaN there, so its mean is NaN in every frame and the projection would make every
    target voxel of the run NaN, silently. Fixed: SourceMeanError before run 2 is written, and
    the unfinished concatenation (run 1, saved in mrSession.mat) taken out again -- with the
    group W the command made, empty again (the user's decision of 2026-11-30). MATLAB takes
    the ROI in scan 2's own grid, where it has no voxel, and fails (matlab=True: the ROI check,
    before anything is written)."""
    datas, _ = _datas((21, 21), seed=7)
    v = _session(str(tmp_path / "s"), datas, translations=[(0, 0, 0), (2.0, 0, 0)],
                 monkeypatch=monkeypatch)
    try:
        del mlr.warn                                    # (_session silenced it for mrInit)
        view_set(v, "newROI", _scan_roi(v, [(1, 2, 2), (1, 3, 2)], "edge"))
        appended = []
        real = C.append_tseries
        monkeypatch.setattr(C, "append_tseries",
                            lambda *a, **k: (appended.append(1), real(*a, **k))[1])
        base = dict(filterType="None", percentSignal=0, warp=1, warpBaseScan=1.0,
                    warpInterpMethod="linear",
                    projectOutMeanVectorParams=MatStruct(sourceROI=cell_row(["edge"]),
                                                         targetROI=None))
        with pytest.raises(P.SourceMeanError, match=r"source, edge, is NaN in 20 of the 20 "
                                                    r"frames of scan Raw:2 warped onto scan 1 "
                                                    r"\(run 2 of the new concatenation\)"):
            concat_tseries(v, _concat_params(v, newGroupName="W", **base))
        assert not appended                              # nothing of run 2 written
        assert view_get(v, "groupNum", "W") is None
        assert not os.path.exists(os.path.join(mlr.home_dir, "W"))
        disk = matfile.loadmat(os.path.join(mlr.home_dir, "mrSession.mat"))
        from mrpytools.io.matfile import as_list
        assert "W" not in [x.name for x in as_list(disk["groups"])]
        (w,) = [w for w in headless_ui.warnings if "stopped with an error" in w]
        assert "unfinished scan was taken out again" in w and "and the group W it had made " \
            "was removed again; mrSession.mat saved without them" in w
        assert len([x for x in mlr.views if x is not None]) == 1
        with pytest.raises(ValueError, match="source ROI edge has no voxels in scan Raw:2"):
            concat_tseries(v, _concat_params(v, newGroupName="WM", **base), matlab=True)
        assert view_get(v, "groupNum", "WM") is None
    finally:
        mlr.reset()


def test_concatenation_of_a_concatenation(sess, headless_ui, tmp_path, monkeypatch):
    """A scan that is itself a concatenation: projected as one run, as it is filtered (fixed);
    MATLAB projects each of its runs and then fails making the overlays (r has a column per
    run), before concatInfo is saved (matlab=True). With an ROI target MATLAB also writes each
    run back into the series (projectOutMeanVector.m:193-196) -- run 2's target voxels get run
    1's projected frames -- and writes that series (concatTSeries.m:385) before it fails."""
    v, datas, _ = sess
    first = concat_tseries(v, _concat_params(v, projectOutMeanVector=0, filterType="None"))
    assert first is not None
    g = view_get(v, "groupNum", "Concatenation")
    view_set(v, "curGroup", g)                     # (default params: the current group's scans)
    p = concat_tseries(v, just_get_params=True, default_params=True)
    assert p.groupName == "Concatenation" and np.ravel(p.scanList).tolist() == [1.0]
    p.newGroupName = "Twice"
    p.projectOutMeanVector = 1
    concat_tseries(v, p)
    gt = view_get(v, "groupNum", "Twice")
    ci = view_get(v, "concatInfo", 1, gt)
    pr = cell_items(ci.projection)
    assert len(pr) == 1 and np.shape(pr[0].sourceMeanVector) == (1, 44)
    p.newGroupName = "TwiceMatlab"
    # (runs of 20 and 24 frames: MATLAB fails already at sourceMeanVector(2,:), :199)
    with pytest.raises(ValueError, match="1-by-20 and the size of the right side is 1-by-24"):
        concat_tseries(v, p, matlab=True)
    assert any("Projecting out separately for each of the 2" in m for m in headless_ui.messages)
    # runs of equal lengths (scan 1 twice): MATLAB gets to the overlays and fails there
    view_set(v, "curGroup", 1)
    concat_tseries(v, _concat_params(v, projectOutMeanVector=0, filterType="None",
                                     scanList=np.array([[1.0, 1.0]]),
                                     tseriesFile=cell_row(["run01.nii", "run01.nii"]),
                                     newGroupName="Equal"))
    view_set(v, "curGroup", view_get(v, "groupNum", "Equal"))
    q = concat_tseries(v, just_get_params=True, default_params=True)
    q.newGroupName = "EqualMatlab"
    q.projectOutMeanVector = 1
    with pytest.raises(ValueError, match="different number of elements"):
        concat_tseries(v, q, matlab=True)
    gm = view_get(v, "groupNum", "EqualMatlab")
    assert view_get(v, "nScans", gm) == 1                          # the time series written,
    assert view_get(v, "concatInfo", 1, gm) is None                # but no concatInfo (MATLAB)
    q.newGroupName = "EqualFixed"
    concat_tseries(v, q)
    gf = view_get(v, "groupNum", "EqualFixed")
    assert np.shape(cell_items(view_get(v, "concatInfo", 1, gf).projection)[0]
                    .sourceMeanVector) == (1, 40)
    # an ROI target, on a concatenation of two different runs of 20 frames (scan 1 twice would
    # give two equal runs, whose projections agree whichever column is written back)
    mlr.reset()
    datas2, _ = _datas((21, 21), seed=6)
    w = _session(str(tmp_path / "eq"), datas2, monkeypatch=monkeypatch)
    view_set(w, "newROI", _scan_roi(w, [(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 2)], "src"))
    view_set(w, "newROI", _scan_roi(w, [(4, 5, 3), (3, 5, 3), (1, 4, 2)], "tgt", "blue"))
    concat_tseries(w, _concat_params(w, projectOutMeanVector=0, filterType="None",
                                     percentSignal=0))
    view_set(w, "curGroup", view_get(w, "groupNum", "Concatenation"))
    r = concat_tseries(w, just_get_params=True, default_params=True)
    for key, val in dict(projectOutMeanVector=1, filterType="None", percentSignal=0,
                         newGroupName="RoiMatlab",
                         projectOutMeanVectorParams=MatStruct(sourceROI=cell_row(["src"]),
                                                              targetROI=cell_row(["tgt"]))).items():
        r[key] = val
    with pytest.raises(ValueError, match="different number of elements"):
        concat_tseries(w, r, matlab=True)
    source, _ = _read_concat(w, "Concatenation")                   # its two runs, as written
    src, tgt = _coords(w, "src"), _coords(w, "tgt")
    xs, ys, ss = (src[k].astype(int) - 1 for k in range(3))
    x, y, s = (tgt[k].astype(int) - 1 for k in range(3))
    got, gr = _read_concat(w, "RoiMatlab")
    assert view_get(w, "concatInfo", 1, gr) is None               # (MATLAB: no concatInfo)
    np.testing.assert_array_equal(got[x, y, s, 20:], got[x, y, s, :20])   # run 1's frames twice
    want = ml_project(source[xs, ys, ss, :], source[x, y, s, :],
                      [np.arange(1, 21), np.arange(21, 41)], source, scan_coords=tgt)
    np.testing.assert_allclose(got, want["out"], rtol=1e-6, atol=1e-4)
    # fixed: the scan one run of 40 frames, the transcription with one segment
    r.newGroupName = "RoiFixed"
    concat_tseries(w, r)
    fixed, gx = _read_concat(w, "RoiFixed")
    one = ml_project(source[xs, ys, ss, :], source[x, y, s, :], [np.arange(1, 41)], source,
                     scan_coords=tgt)
    np.testing.assert_allclose(fixed, one["out"], rtol=1e-6, atol=1e-4)
    assert not np.allclose(fixed[x, y, s, 20:], fixed[x, y, s, :20])
    pr = cell_items(view_get(w, "concatInfo", 1, gx).projection)
    assert len(pr) == 1
    np.testing.assert_allclose(pr[0].sourceMeanVector, one["sourceMeanVector"], rtol=1e-6,
                               atol=1e-9)


# ----------------------------------------------------- GLM_v2's noise model of the preprocessing
@pytest.mark.parametrize("filter_type, lost", [("Detrend and highpass", 1), ("Detrend only", 1),
                                               ("None", 2)])
def test_glmv2_noise_model_is_what_concat_did(sess, filter_type, lost):
    """preprocessing_noise_model reads concatInfo.projection{r}.sourceMeanVector (a row of the
    run's length) and models detrend-then-remove-u on top of the filter: applied to a voxel's
    input series it gives exactly what concatTSeries wrote (percentSignal off: linear; the data
    are written as float32). The projection takes one degree of freedom per run after a filter
    that detrends, two after 'None' (its own detrend removes the slope, which nothing had)."""
    from mrpytools.analysis.glmv2 import preprocessing_noise_model
    v, datas, _ = sess
    concat_tseries(v, _concat_params(v, filterType=filter_type, percentSignal=0))
    cat, g = _read_concat(v)
    ci = view_get(v, "concatInfo", 1, g)
    model = preprocessing_noise_model(ci, percent_signal=False)
    assert model.projection
    for r, (a, b) in enumerate(np.asarray(ci.runTransition, dtype=int)):
        raw = _flat(np.asarray(datas[r][..., JUNK:], dtype=float))
        want = raw @ model.operators[r].T
        got = _flat(cat[..., a - 1:b])
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * np.abs(want).max())
    # ...and the projection is in it: without it the operator differs
    ci2 = MatStruct(**{k: ci[k] for k in ci.fieldnames if k != "projection"})
    m2 = preprocessing_noise_model(ci2, percent_signal=False)
    assert not np.allclose(m2.operators[0], model.operators[0])
    # the degrees of freedom the projection takes per run (the rank of K, over the run's frames)
    for k1, k2 in zip(model.operators, m2.operators):
        assert np.linalg.matrix_rank(k1) == np.linalg.matrix_rank(k2) - lost


@pytest.mark.parametrize("filter_type, lost", [("None", 2), ("Detrend only", 1)])
def test_glmv2_noise_model_and_the_voxels_outside_an_roi_target(sess, filter_type, lost):
    """An ROI target: the model -- every voxel projected, concatInfo does not say which were --
    is exact for the target's voxels; the others lost only what the filter took (with 'None'
    nothing: concatTSeries wrote them as they were), so for them the model is conservative by
    the degrees of freedom the projection takes: two per run after 'None', one after a filter
    that detrends."""
    from mrpytools.analysis.glmv2 import preprocessing_noise_model
    v, datas, _ = sess
    concat_tseries(v, _concat_params(v, filterType=filter_type, percentSignal=0,
                                     projectOutMeanVectorParams=MatStruct(
                                         sourceROI=None, targetROI=cell_row(["tgt"]))))
    cat, g = _read_concat(v)
    ci = view_get(v, "concatInfo", 1, g)
    model = preprocessing_noise_model(ci, percent_signal=False)
    ci2 = MatStruct(**{k: ci[k] for k in ci.fieldnames if k != "projection"})
    unprojected = preprocessing_noise_model(ci2, percent_signal=False)
    tgt = _coords(v, "tgt")
    inside = np.zeros(DIMS, bool)
    inside[tuple(tgt[k].astype(int) - 1 for k in range(3))] = True
    inside = inside.reshape(-1, order="F")                     # (MATLAB's linear order)
    for r, (a, b) in enumerate(np.asarray(ci.runTransition, dtype=int)):
        raw = _flat(np.asarray(datas[r][..., JUNK:], dtype=float))
        got = _flat(cat[..., a - 1:b])
        k, k0 = model.operators[r], unprojected.operators[r]
        np.testing.assert_allclose(got[inside], raw[inside] @ k.T, rtol=0,
                                   atol=2e-5 * np.abs(raw).max())
        np.testing.assert_allclose(got[~inside], raw[~inside] @ k0.T, rtol=0,
                                   atol=2e-5 * np.abs(raw).max())
        if filter_type == "None":
            np.testing.assert_array_equal(got[~inside], raw[~inside].astype(np.float32))
        m = b - a + 1
        assert np.linalg.matrix_rank(k0) == np.linalg.matrix_rank(k) + lost
        assert np.linalg.matrix_rank(k) == m - 2


# ----------------------------------------------------------------- the interrogator
@pytest.fixture
def projected(sess):
    v, datas, comps = sess
    p = _concat_params(v, projectOutMeanVectorParams=MatStruct(sourceROI=cell_row(["src"]),
                                                               targetROI=cell_row(["tgt"])))
    concat_tseries(v, p)
    g = view_get(v, "groupNum", "Concatenation")
    view_set(v, "curGroup", g)
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(
        mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")))
    return v, g


def _voxel_series(v, scan, x, y, s, frames=None):
    ts = np.ravel(load_tseries(v, scan, s, frames, x, y))
    ts = ts - ts.mean()
    return ts / np.linalg.norm(ts)


def test_interrogator_run_overlays(projected, headless_ui):
    v, g = projected
    a = view_get(v, "analysis")
    runs = cell_items(cell_items(a.d)[0])
    tgt = np.asarray(_coords_in(v, "tgt", g))
    x, y, s = (int(c) for c in tgt[:, 0])
    ci = view_get(v, "concatInfo", 1, g)
    rt = np.asarray(ci.runTransition, dtype=int)
    for k in (1, 2):
        view_set(v, "curOverlay", k)
        spec = project_out_mean_vector_plot(v, k, 1, x, y, s)
        assert spec.name == "projectOutMeanVectorPlot" and (spec.nrows, spec.ncols) == (2, 3)
        p1, p2 = spec.panels
        assert p1.colspan == 3 and p1.legend and p1.xlabel == "Time (TR)"
        ts = _voxel_series(v, 1, x, y, s, [rt[k - 1, 0], rt[k - 1, 1]])
        u = np.ravel(runs[k - 1].sourceMeanVector)
        lin = np.ravel_multi_index((x - 1, y - 1, s - 1), DIMS, order="F") + 1
        idx = int(np.flatnonzero(np.ravel(runs[0].linearCoords) == lin)[0])
        rm = float(np.ravel(runs[k - 1].reconProjectionMagnitude)[idx])
        np.testing.assert_allclose(p1.traces[0].y, ts)
        np.testing.assert_allclose(p1.traces[1].y, u * rm)
        orig = ts + rm * u
        np.testing.assert_allclose(p1.traces[2].y, orig / np.linalg.norm(orig))
        assert [t.label for t in p1.traces] == [f"tSeries (Scan {k})",
                                                f"Projection vector (Scan {k})",
                                                f"tSeries before projection (Scan {k})"]
        # 'k.-', 'r.-', 'g.-': MATLAB's line-spec colours
        assert [tuple(t.color) for t in p1.traces] == [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        assert all(t.style == "linepoints" for t in p1.traces + p2.traces)
        r = np.asarray(cell_items(list(a.overlays)[k - 1].data)[0])[x - 1, y - 1, s - 1]
        assert p1.title == (f"(Scan {k}) Voxel: [{x} {y} {s}] r: {r:0.3f} Projection ROI: src\n"
                            f"Magnitude of component left in projection direction: "
                            f"{ts @ u:f}")
        np.testing.assert_allclose(p2.traces[0].y, np.abs(np.fft.fft(ts)))
        assert p2.xlim == (0.0, ts.size / 2) and len(p2.traces) == 3
        assert p2.xlabel == "Frequency (Fourier component number)"


def _coords_in(v, name, group):
    from mrpytools.core.roi_coords import get_roi_coordinates
    return get_roi_coordinates(v, view_get(v, "roiNum", name), 1, group)[0]


def test_interrogator_voxel_outside_the_target_and_mean(projected, headless_ui):
    """A voxel outside the target: nothing projected there, so the plain vector and two
    legends. 'mean_r' over runs of different lengths: no figure, a message (MATLAB fails)."""
    v, g = projected
    view_set(v, "curOverlay", 1)
    spec = project_out_mean_vector_plot(v, 1, 1, 1, 1, 1)
    p1 = spec.panels[0]
    assert len(p1.traces) == 2 and p1.traces[1].label == "Projection vector (Scan 1)"
    assert "r: 0.000" in p1.title and len(spec.panels[1].traces) == 2
    view_set(v, "curOverlay", 3)
    assert view_get(v, "overlayName") == "mean_r"
    assert project_out_mean_vector_plot(v, 3, 1, 1, 1, 1) is None
    assert any("differ in length" in m for m in headless_ui.messages)
    with pytest.raises(ValueError, match="1-by-20 and the size of the right side is 1-by-24"):
        project_out_mean_vector_plot(v, 3, 1, 1, 1, 1, matlab=True)


def test_interrogator_early_returns_and_another_analysis(projected, headless_ui):
    v, g = projected
    assert project_out_mean_vector_plot(v, 1, 2, 1, 1, 1) is None      # no scan 2
    assert "(projectOutMeanVectorPlot) projectionAnal not for scan 2" in headless_ui.messages
    view_set(v, "overlayName", "other")
    assert project_out_mean_vector_plot(v, 1, 1, 1, 1, 1) is None
    assert "(projectOutMeanVectorPlot) Unknown overlay name other" in headless_ui.messages
    view_set(v, "overlayName", "r1")
    # a second analysis in the group: MATLAB's || fails (matlab=True); fixed: drawn
    from mrpytools.edit.objects import new_analysis
    new_analysis(v, "other")
    view_set(v, "curAnalysis", view_get(v, "analysisNum", "projectionAnal"))
    assert project_out_mean_vector_plot(v, 1, 1, 1, 1, 1) is not None
    with pytest.raises(ValueError, match=r"\(\|\|\)"):
        project_out_mean_vector_plot(v, 1, 1, 1, 1, 1, matlab=True)


def test_interrogator_overlay_of_a_run_the_scan_does_not_have(tmp_path, monkeypatch, headless_ui):
    """Two concatenations merged into one projectionAnal -- scans 1-3 (r1 r2 r3 mean_r) and
    scans 1-2 (r1 r2 mean_r) --: r3 clicked in the two-run scan. MATLAB reads run 3's frames from
    that scan's concatInfo (projectOutMeanVectorPlot.m:38) before it checks that the overlay has
    data for the scan (:53), and fails; fixed: the check first, with MATLAB's message."""
    datas, _ = _datas((21, 21, 21), seed=3)
    v = _session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    try:
        concat_tseries(v, _concat_params(v))
        concat_tseries(v, _concat_params(v, scanList=np.array([[1.0, 2.0]])))     # (Merge)
        g = view_get(v, "groupNum", "Concatenation")
        view_set(v, "curGroup", g)
        view_set(v, "newAnalysis", load_analysis_file(os.path.join(
            mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")))
        names = view_get(v, "overlayNames")
        o = names.index("r3") + 1
        view_set(v, "curOverlay", o)
        view_set(v, "curScan", 2)
        assert project_out_mean_vector_plot(v, o, 2, 1, 1, 1) is None
        assert headless_ui.messages[-1] == \
            "(projectOutMeanVectorPlot) Overlay does not exist for scan 2"
        with pytest.raises(IndexError, match="Index in position 1 exceeds array bounds. Index "
                                             "must not exceed 2."):
            project_out_mean_vector_plot(v, o, 2, 1, 1, 1, matlab=True)
        view_set(v, "curScan", 1)                        # the three-run scan: drawn
        spec = project_out_mean_vector_plot(v, o, 1, 1, 1, 1)
        assert spec.panels[0].traces[0].label == "tSeries (Scan 3)"
        # r2 in the two-run scan: drawn
        view_set(v, "curOverlay", names.index("r2") + 1)
        assert project_out_mean_vector_plot(v, 2, 2, 1, 1, 1) is not None
    finally:
        mlr.reset()


def test_interrogator_event_related_row(tmp_path, monkeypatch, headless_ui):
    """'mean_r' with an erAnal loaded: the third row, getr2timecourse of the series, the series
    before the projection and the projection vector with that analysis' design."""
    datas, _ = _datas((24, 24), seed=9)
    v = _session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    try:
        concat_tseries(v, _concat_params(v))
        g = view_get(v, "groupNum", "Concatenation")
        view_set(v, "curGroup", g)
        view_set(v, "newAnalysis", load_analysis_file(os.path.join(
            mlr.home_dir, "Concatenation", "projectionAnal", "projectionAnal.mat")))
        n = 46
        hdrlen, nhdr = 4, 2
        scm = np.zeros((n, nhdr * hdrlen))
        for c, onsets in enumerate(([3, 15, 27, 39], [9, 21, 33])):
            for o in onsets:
                for lag in range(hdrlen):
                    if o + lag < n:
                        scm[o + lag, c * hdrlen + lag] = 1
        er = MatStruct(name="erAnal", type="erAnal", groupName="Concatenation",
                       function="eventRelated", reconcileFunction="defaultReconcileParams",
                       params=MatStruct(scanNum=1.0), overlays=None,
                       d=cell_row([MatStruct(scm=scm, nhdr=float(nhdr), hdrlen=float(hdrlen),
                                             tr=TR)]))
        view_set(v, "newAnalysis", er)
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "projectionAnal"))
        view_set(v, "curOverlay", 3)
        spec = project_out_mean_vector_plot(v, 3, 1, 2, 2, 2)
        assert (spec.nrows, spec.ncols) == (3, 3) and len(spec.panels) == 5
        p3 = spec.panels[2:]
        assert [p.title for p in p3] == ["tSeries", "Original", "Projection tSeries"]
        assert p3[0].ylabel == "Normalized Signal change.\n*NOT* percent signal change"
        assert p3[1].xlabel == "Time (sec)"
        assert all(len(p.traces) == nhdr for p in p3)
        np.testing.assert_allclose(p3[0].traces[0].x, [0.75, 2.25, 3.75, 5.25])
        assert p3[0].xlim == (0.0, 5.25 + 0.75)
        # the responses are getr2timecourse's (getr2 on each series in percent of its mean)
        runs = cell_items(cell_items(view_get(v, "analysis").d)[0])
        ts = np.concatenate([_voxel_series(v, 1, 2, 2, 2, [1, 23]),
                             _voxel_series(v, 1, 2, 2, 2, [24, 46])])
        er_out = get_r2_timecourse(np.vstack([ts, ts, ts]) + 1, nhdr, hdrlen, scm, TR)
        np.testing.assert_allclose(p3[0].traces[0].y, er_out.ehdr[0, 0], rtol=1e-10)
        np.testing.assert_allclose(p3[0].traces[1].err, er_out.ehdrste[0, 1], rtol=1e-10)
        x = np.vstack([ts]) + 1
        xx = (x - x.mean(axis=1, keepdims=True)) / x.mean(axis=1, keepdims=True) * 100
        e = np.linalg.pinv(scm) @ xx[0]
        np.testing.assert_allclose(er_out.ehdr[0].reshape(-1), e, rtol=1e-8, atol=1e-10)
        assert len(runs) == 2
    finally:
        mlr.reset()


# ------------------------------------------------------------------------------- mrDispOverlay
def test_mr_disp_overlay_new_analysis_defaults_and_save(sess):
    v, _, _ = sess
    rng = np.random.default_rng(11)
    m1, m2 = rng.standard_normal(DIMS), rng.standard_normal(DIMS) + 3
    view_set(v, "curGroup", 1)
    w, a = mr_disp_overlay([m1, m2], 2, 1, v, overlayNames=["first"], saveName="myAnal")
    assert w is v and a.name == "myAnal" and a.type == "mrDispOverlayAnal"
    # the missing names: the first name (fixBadChars'd) numbered, as MATLAB's
    assert [o.name for o in a.overlays] == ["first", "first2"]
    o = list(a.overlays)[0]
    lo, hi = min(m1.min(), m2.min()), max(m1.max(), m2.max())
    np.testing.assert_allclose(o.range, [[lo, hi]])
    np.testing.assert_allclose(o.clip, [[lo, hi]])
    np.testing.assert_allclose(o.colormap, hot(312)[-256:])
    assert o.colormapType == "setRangeToMax" and o.interrogator == "timecoursePlot"
    assert o.params.scanNum == 2 and cell_items(o.data)[0] is None
    np.testing.assert_allclose(cell_items(o.data)[1], m1)
    assert view_get(v, "curScan") == 2
    saved = matfile.loadmat(os.path.join(mlr.home_dir, "Raw", "mrDispOverlayAnal",
                                         "myAnal.mat"))["myAnal"]
    assert [x.name for x in saved.overlays] == ["first", "first2"]
    # into the current analysis: the overlay joins it, saveName renames and saves it
    mr_disp_overlay(m1 * 2, 1, 1, v, overlayName="third")
    assert view_get(v, "overlayNames") == ["first", "first2", "third"]


def test_mr_disp_overlay_scans_view_and_analysis_struct(sess, headless_ui):
    v, _, _ = sess
    m = np.ones(DIMS)
    # one map for several scans; a new view, deleted after saving
    w, a = mr_disp_overlay(m, [1, 2], "Raw", None, saveName="both", analName="both")
    assert w is None and [o.name for o in a.overlays] == ["mrDispOverlay"]
    o = list(a.overlays)[0]
    np.testing.assert_array_equal(o.params.scanNum, [[1, 2]])
    assert all(x is not None for x in cell_items(o.data))
    assert "(mrDispOverlay) Only 1 overlay passed in. Installing that overlay for scan 2" in \
        headless_ui.messages
    # two maps for three scans: nothing installed
    w2, a2 = mr_disp_overlay([m, m], [1, 2, 2], 1, v)
    assert a2 is None and "(mrDispOverlay) Only 2 overlays found for 3 scans" in \
        headless_ui.messages
    # an analysis struct passed in: MATLAB never sets interrogatorFound (mrDispOverlay.m:168-176),
    # so the overlay gets 'timecoursePlot' even where the analysis' overlay of that name has
    # another -- kept; fix_interrogator=True lends that overlay's interrogator
    anal = MatStruct(name="erA", type="erAnal", groupName="Raw", reconcileFunction=
                     "defaultReconcileParams", params=MatStruct(scanNum=1.0),
                     overlays=None)
    w3 = new_view()
    view_set(w3, "curGroup", 1)
    _, a3 = mr_disp_overlay(m, 1, anal, w3, overlayName="r2")
    assert list(a3.overlays)[-1].interrogator == "timecoursePlot"
    view_set(w3, "interrogator", "eventRelatedPlot")
    a3 = view_get(w3, "analysis")
    assert list(a3.overlays)[-1].interrogator == "eventRelatedPlot"
    _, a4 = mr_disp_overlay(m * 3, 1, a3, w3, overlayName="r2", fix_interrogator=True)
    assert list(a4.overlays)[-1].interrogator == "eventRelatedPlot"
    _, a5 = mr_disp_overlay(m * 4, 1, view_get(w3, "analysis"), w3, overlayName="r2")
    assert list(a5.overlays)[-1].interrogator == "timecoursePlot"         # MATLAB's, the default
    # the interrogator option wins either way
    _, a6 = mr_disp_overlay(m * 5, 1, view_get(w3, "analysis"), w3, overlayName="r2",
                            interrogator="glmPlot", fix_interrogator=True)
    assert list(a6.overlays)[-1].interrogator == "glmPlot"
    with pytest.raises(TypeError, match="unknown option"):
        mr_disp_overlay(m, 1, 1, v, colormaptype="x")
    with pytest.raises(ValueError, match="one scan only"):
        mr_disp_overlay(m, [1, 2], 1, new_view(), d=MatStruct(x=1.0))


# ------------------------------------------------------------- the example session, read only
def test_reference_text_of_a_char_matrix():
    """tests/test_projection_reference.py's _text: a char matrix (MATLAB's several-row char
    array, rows space padded) is a line per row -- it recursed forever on one."""
    from test_projection_reference import _text
    m = np.array([list("ab "), list("cde")], dtype="<U1")
    assert _text(m) == "ab\ncde"
    assert _text(cell_row(["x", m])) == "x\nab\ncde"
    assert _text(np.array(["one", "two"])) == "one\ntwo"
    assert _text(None) == "" and _text("t") == "t" and _text(np.zeros((0, 0))) == ""
    assert _text(3.0) == "3.0"


@pytest.mark.session
def test_example_session_lv1_read_only(session_dir):
    """lV1 (mrLastView.mat) as the source on the example session's Averages scan 1, a subset
    of its frames passed in (nothing is saved): the whole volume projected, the transcription's
    numbers."""
    from mrpytools.io.matfile import as_list
    open_session(session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", "Averages")
        lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
        view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
        g = view_get(v, "curGroup")
        data = np.asarray(load_tseries(v, 1, None, [1, 24], None, None, "single", g),
                          dtype=np.float32)
        p, out = P.project_out_mean_vector(v, "lV1", None, data, scan=1, group=g,
                                           n_frames=24)
        assert p.sourceName == "lV1" and out.shape == data.shape
        c = _coords_in(v, "lV1", g)
        x, y, s = (c[k].astype(int) - 1 for k in range(3))
        sub = np.asarray(data[x, y, s, :], dtype=float)
        mv = event_related_detrend(nanmean(sub, axis=0), True)
        mv /= np.linalg.norm(mv)
        np.testing.assert_allclose(np.ravel(p.sourceMeanVector), mv, rtol=1e-9, atol=1e-12)
        # a few voxels against the transcription
        flat = _flat(data[..., :])
        pick = np.linspace(0, flat.shape[0] - 1, 50).astype(int)
        want = ml_project(sub, flat[pick], [np.arange(1, 25)])
        np.testing.assert_allclose(p.r[pick], want["r"], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(_flat(out)[pick], want["tSeries"], rtol=1e-9, atol=1e-6)
    finally:
        mlr.reset()
