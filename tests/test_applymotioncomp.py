"""Tests for analysis/applymotioncomp.py: Analysis > Motion Compensation > Apply MotionComp Transforms
(GLM_v2's applyMotionCompTransform).

Synthetic sessions only (tests/_session_factory.py, in tmp): Raw with four scans -- 1 and 2 the
'first echo', 3 and 4 the 'second' -- and a MotionComp group whose two scans carry transforms and
motion compensation params in the .mat file beside them, as motionComp saves them. The new scans
are compared bit for bit with a literal transcription of MATLAB's loop (the whole time series
warped frame by frame with the ported warpAffine3 / warpAffineInterp3, then single()), and the
file compute writes byte for byte with saveNewTSeries' (io/nifti.py write_nifti of that array).
The new scan's qform and sform are the motion-compensated scan's (MATLAB's: the motion
compensation's baseScan in the target group, ``matlab_header=True``). What is written where, on
success, Cancel, a full disk and failures half-way through install, is checked too. On the 7T
session (read only) MATLAB's own motion compensation is the reference: its transforms applied to
the Raw scan they were estimated on give its MotionComp scan, bit for bit but for one value
(frame 118 of scan 3) one float32 step away."""

import errno
import os
import queue
import threading
import time

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis import applymotioncomp as AMC
from mrpytools.analysis import registration as REG
from mrpytools.core.jobs import JobRunner
from mrpytools.core.mlr import SessionChangedError, close_session, mlr, open_session
from mrpytools.core.view import delete_view, new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io import nifti
from mrpytools.io import tseries as TS
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.io.tseries import load_tseries, read_tseries, save_new_tseries
from mrpytools.mlab import cell_items, cell_row
from mrpytools.plugins import registry as R

DIMS = (16, 18, 10)
T = 5
SHIFT_A = (4.0, -3.0, 2.0)          # Raw scan 1's sform translation (the others: none)


def _vol(dx, dy, dz, kind):
    X, Y, Z = np.meshgrid(np.arange(1.0, DIMS[0] + 1), np.arange(1.0, DIMS[1] + 1),
                          np.arange(1.0, DIMS[2] + 1), indexing="ij")
    return (1000 + 200 * np.sin((X + dx) / 4) * np.cos((Y + dy) / 5)
            + 150 * np.sin((Z + dz) / 3 + (X + dx) / 7) + 60 * kind * np.cos((Y + dy) / 3))


def _scan(kind):
    return np.stack([_vol(0.3 * f, -0.2 * f, 0.1 * f, kind) + 20 * f for f in range(1, T + 1)],
                    axis=3).astype(np.float32)


def _transforms(seed, n=T):
    out = []
    for f in range(n):
        th = 0.01 * (f + seed)
        out.append(np.array([[np.cos(th), -np.sin(th), 0, 0.4 * f - 0.1 * seed],
                             [np.sin(th), np.cos(th), 0, -0.3 * f],
                             [0, 0, 1, 0.2 * f], [0, 0, 0, 1.0]]))
    return out


def _motion_params(**kw):
    p = MatStruct(baseFrame="first", baseScan=1.0, crop=None, driftCorrection=0.0,
                  groupName="Raw", interpMethod="linear", motionCompGroupName="MotionComp",
                  niters=10.0, robust=0.0, sliceTimeCorrection=0.0,
                  sliceTimeString="middle of TR", tSmooth=0.0)
    for k, val in kw.items():
        p[k] = val
    return p


def add_motion_comp_scans(v, sources, transforms, params, group="MotionComp", sidecar=None,
                          base_header=None):
    """A group of 'motion-compensated' scans (copies of the Raw scans ``sources``) with
    motionComp's .mat file beside each: evalstr, params, transforms, tseriesFileName. Each keeps
    its source's qform and sform, as motionCompWithinScan's scans do -- or, with
    ``base_header``, takes those of that Raw scan, as motionComp gives its scans the base
    scan's."""
    if is_empty(view_get(v, "groupNum", group)):
        view_set(v, "newGroup", group)
    vm = new_view()
    try:
        view_set(vm, "curGroup", group)
        for src, tr, mp in zip(sources, transforms, params):
            sp = view_get(v, "scanParams", src, 1)
            sp.fileName = None
            sp.description = f"Full motion comp of Raw scan {src}: x"
            if base_header is not None:
                nifti.set_qform(sp.niftiHdr, view_get(v, "scanQform", base_header, 1))
                nifti.set_sform(sp.niftiHdr, view_get(v, "scanSform", base_header, 1))
            data = load_tseries(v, src, None, None, None, None, "double", 1)
            _, name = save_new_tseries(vm, data, sp, sp.niftiHdr)
            content = {"evalstr": "view = newView('Volume'); view = motionComp(view,params);",
                       "params": mp, "transforms": cell_row(list(tr)), "tseriesFileName": name}
            if sidecar is not None:
                content = sidecar(content)
            matfile.savemat(os.path.join(view_get(vm, "tseriesdir"),
                                         os.path.splitext(name)[0] + ".mat"), content)
    finally:
        delete_view(vm)


@pytest.fixture
def sess(tmp_path, headless_ui):
    """Raw: scans 1-2 (echo 1) and 3-4 (echo 2); MotionComp: scans 1 and 2 made from Raw 2 and
    Raw 2 (so that their sform is the targets'), with transforms. The view is on Raw."""
    datas = [_scan(0), _scan(0.5), _scan(1), _scan(1.5)]
    v = make_session(str(tmp_path / "s"), datas, junk=0,
                     translations=[SHIFT_A, (0, 0, 0), (0, 0, 0), (0, 0, 0)])
    add_motion_comp_scans(v, [2, 2], [_transforms(1), _transforms(2)],
                          [_motion_params(), _motion_params()])
    view_set(v, "curGroup", 1)
    headless_ui.calls.clear()
    yield v, datas
    close_session()


def _params(**kw):
    p = MatStruct(motionCorrectedGroupName="MotionComp", targetsGroupName="Raw",
                  destinationGroupName="Applied", motionCorrectedScanList=np.array([[1.0, 2.0]]),
                  targetScanList=np.array([[3.0, 4.0]]))
    for k, val in kw.items():
        p[k] = val
    return p


def matlab_warps(v, target, transforms, motion):
    """applyMotionCompTransform.m:140-186 transcribed: the whole time series, warped frame by
    frame (warpAffine3 or, with slice-time correction, warpAffineInterp3), then single()."""
    tseries = load_tseries(v, target, None, None, None, None, "double", 1)
    total = tseries.shape[3]
    warped = np.zeros(tseries.shape)
    stc = bool(motion.sliceTimeCorrection)
    if stc:
        st = np.ravel(view_get(v, "sliceTimes", target, 1))
        new = {"end of TR": st - 1, "middle of TR": st - 0.5,
               "beginning of TR": st}[motion.sliceTimeString]
    for frame in range(1, total + 1):
        if stc and motion.interpMethod == "nearest":
            warped[..., frame - 1] = interpn_nearest_transcription(tseries, frame,
                                                                   transforms[frame - 1], new)
        elif stc:
            warped[..., frame - 1] = REG.warp_affine_interp3(tseries, frame,
                                                             transforms[frame - 1], new, np.nan,
                                                             motion.interpMethod)
        else:
            warped[..., frame - 1] = REG.warp_affine3(tseries[..., frame - 1],
                                                      transforms[frame - 1], np.nan, 0,
                                                      motion.interpMethod)
    return warped.astype(np.float32)


def interpn_nearest_transcription(tseries, frame, A, st):
    """warpAffineInterp3.m with method 'nearest', voxel by voxel: the replicated first/last
    frame, then interpn's nearest sample (rounding half up) or NaN outside [1, n]."""
    ts = np.asarray(tseries, float)
    ny, nx, nz, nt = ts.shape
    if nt > 1 and frame == 1 and np.any(st > 0):
        ts = np.concatenate([ts[..., :1], ts], axis=3)
        frame = 2
    if ts.shape[3] > 1 and frame == ts.shape[3] and np.any(st < 0):
        ts = np.concatenate([ts, ts[..., -1:]], axis=3)
    n = ts.shape
    out = np.full((ny, nx, nz), np.nan)
    for i in range(ny):
        for j in range(nx):
            for k in range(nz):
                x, y, z = (A[:3] @ np.array([j + 1.0, i + 1.0, k + 1.0, 1.0]))
                q = (y, x, z, frame - st[k])
                if all(1 <= c <= m for c, m in zip(q, n)):
                    idx = tuple(int(np.floor(c + 0.5)) - 1 for c in q)
                    out[i, j, k] = ts[idx]
    return out


def _new_scans(v, group="Applied"):
    g = view_get(v, "groupNum", group)
    return g, int(view_get(v, "nScans", g))


def _tseries_files(v, group):
    g = view_get(v, "groupNum", group)
    return [] if is_empty(g) else sorted(os.listdir(view_get(v, "tseriesdir", g)))


def _record_temp_folders(monkeypatch):
    """The temporary folders compute makes (tempfile.mkdtemp's results, in order)."""
    folders = []
    real = AMC.tempfile.mkdtemp
    monkeypatch.setattr(AMC.tempfile, "mkdtemp",
                        lambda **k: folders.append(real(**k)) or folders[-1])
    return folders


# ==============================================================================================
# the windowed warpAffineInterp3
# ==============================================================================================
@pytest.mark.parametrize("frame", [1, 2, 4, 6])
@pytest.mark.parametrize("st", [np.linspace(0, 0.9, 7) - 0.5, np.linspace(0, 0.9, 7),
                                np.linspace(0, 0.9, 7) - 1, np.zeros(7), np.full(7, -0.5)])
def test_windowed_interpolation_is_registrations(frame, st):
    """warp_affine_interp3_frames reads two or three frames and gives
    registration.warp_affine_interp3 on the whole series bit for bit (with the replicated first
    and last frames)."""
    rng = np.random.default_rng(frame)
    ts = rng.random((9, 8, 7, 6)) * 100
    A = np.array([[0.999, -0.03, 0.01, 0.6], [0.03, 0.999, 0.0, -0.4], [0.0, 0.0, 1.0, 0.3],
                  [0, 0, 0, 1.0]])
    reads = []

    def frames(a, b):
        reads.append((a, b))
        return ts[..., a - 1:b]
    got = AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan)
    want = REG.warp_affine_interp3(ts, frame, A, st, np.nan, "linear")
    assert np.array_equal(got, want, equal_nan=True)
    assert len(reads) == 1 and reads[0][1] - reads[0][0] <= 2
    near = AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan,
                                          "nearest")
    assert np.array_equal(near, interpn_nearest_transcription(ts, frame, A, st), equal_nan=True)
    with pytest.raises(NotImplementedError):
        AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan, "pchip")


@pytest.mark.parametrize("method", ["cubic", "spline"])
@pytest.mark.parametrize("frame,st", [(3, np.linspace(-0.5, 0.4, 7)), (1, np.linspace(0.1, 0.9, 7)),
                                      (6, np.linspace(-0.9, -0.1, 7)), (4, np.zeros(7))])
def test_cubic_and_spline_interpolation_are_registrations(method, frame, st):
    """'cubic' and 'spline' go through the frame adapter: registration.warp_affine_interp3 on the
    whole series bit for bit, each frame read one at a time, a cubic only the frames it needs."""
    rng = np.random.default_rng(frame + 10)
    ts = rng.random((9, 8, 7, 6)) * 100
    A = np.array([[0.999, -0.03, 0.01, 0.6], [0.03, 0.999, 0.0, -0.4], [0.0, 0.0, 1.0, 0.3],
                  [0, 0, 0, 1.0]])
    reads = []

    def frames(a, b):
        reads.append((a, b))
        return ts[..., a - 1:b]
    got = AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan, method)
    want = REG.warp_affine_interp3(ts, frame, A, st, np.nan, method)
    assert np.array_equal(got, want, equal_nan=True)
    assert all(a == b for a, b in reads)                         # one frame at a time
    if method == "cubic":
        assert len(reads) <= 4 + 1
    else:
        assert {a for a, _ in reads} == set(range(1, 7)) and len(reads) <= 7   # (a repeated end frame twice)


# ==============================================================================================
# the command
# ==============================================================================================
def test_apply_to_the_second_echo(sess, headless_ui):
    v, datas = sess
    out = AMC.apply_motion_comp_transform(v, _params())
    assert out is not None and out.destinationGroupName == "Applied"
    assert view_get(v, "groupNames") == ["Raw", "MotionComp", "Applied"]
    assert view_get(v, "curGroup") == 1 and len([x for x in mlr.views if x is not None]) == 1
    g, n = _new_scans(v)
    assert n == 2
    for k, (target, seed) in enumerate(((3, 1), (4, 2)), start=1):
        got = load_tseries(v, k, None, None, None, None, "single", g)
        want = matlab_warps(v, target, _transforms(seed), _motion_params())
        np.testing.assert_array_equal(got, want)
        assert np.isnan(got).any() and np.isfinite(got).sum() > 0.5 * got.size
        sp = view_get(v, "scanParams", k, g)
        assert sp.description == f"Full Motion compensation of Raw scan {target}: scan{target}"
        assert cell_items(sp.originalFileName) == [f"run{target:02d}.nii"]
        assert cell_items(sp.originalGroupName) == ["Raw"]
        assert (sp.junkFrames, sp.nFrames, sp.totalFrames) == (0, T, T)
        # the qform and sform of the motion-compensated scan (here Raw 2's, as for a scan of
        # motionCompWithinScan), not those of the motion compensation's base scan Raw 1
        np.testing.assert_array_equal(view_get(v, "scanSform", k, g), view_get(v, "scanSform", k, 2))
        np.testing.assert_array_equal(view_get(v, "scanQform", k, g), view_get(v, "scanQform", k, 2))
        assert not np.array_equal(view_get(v, "scanSform", k, g), view_get(v, "scanSform", 1, 1))
        # the .mat file beside it, as MATLAB saves it
        name = view_get(v, "tseriesFile", k, g)
        assert name.endswith(".img")                       # (the niftiFileExtension default)
        side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g),
                                            os.path.splitext(name)[0] + ".mat"))
        assert list(side) == ["evalstr", "params", "transforms", "tseriesFileName"]
        assert side["evalstr"] == ("thisView = newView('Volume'); thisView = "
                                   "applyMotionCompTransform(thisView,params);")
        assert side["tseriesFileName"] == name and side["params"].targetsGroupName == "Raw"
        for t, w in zip(cell_items(side["transforms"]), _transforms(seed)):
            np.testing.assert_array_equal(t, w)
    # what the session file says
    l = matfile.loadmat(os.path.join(view_get(v, "homeDir"), "mrSession.mat"))
    assert [x.name for x in l["groups"]] == ["Raw", "MotionComp", "Applied"]
    assert headless_ui.warnings == []
    # the log says that MATLAB would give them Raw 1's
    assert sum("MATLAB gives it those of Raw scan 1" in m for m in headless_ui.messages) == 2


def test_the_header_of_the_new_scan(tmp_path, headless_ui):
    """The new scan's qform and sform are those of the motion-compensated scan, the frame its
    transforms warp into. For motionComp's scans -- which carry the base scan's -- that is
    MATLAB's choice, the base scan's in the target group, when the target group's scans
    correspond; for motionCompWithinScan's, which keep their own, MATLAB gives the new scan the
    base scan's: here 5.4 mm away from the data (``matlab_header=True`` reproduces it)."""
    # Raw 1 and 3: run 1 (echoes 1 and 2), shifted; Raw 2 and 4: run 2, not
    shift = [SHIFT_A, (0, 0, 0), SHIFT_A, (0, 0, 0)]
    v = make_session(str(tmp_path / "s"), [_scan(0), _scan(0.5), _scan(1), _scan(1.5)], junk=0,
                     translations=shift)
    try:
        within = lambda c: dict(c, evalstr="view = newView('Volume'); "     # noqa: E731
                                "view = motionCompWithinScan(view,params);")
        # MotionComp 1: motionCompWithinScan of Raw 2 (its own header; params.baseScan 1)
        add_motion_comp_scans(v, [2], [_transforms(1)], [_motion_params()], sidecar=within)
        # MotionComp 2, 3: motionComp of Raw 1 and Raw 2 with base scan 1 (Raw 1's header)
        add_motion_comp_scans(v, [1, 2], [_transforms(2), _transforms(3)],
                              [_motion_params(), _motion_params()], base_header=1)
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1, 2, 3],
                                                   targetScanList=[4, 3, 4]))
        # MotionComp 3 (Raw 1's sform) and Raw 4 (unshifted): skipped, in MATLAB too
        assert headless_ui.warnings == ["applyMotionCompTransform not implemented for scans "
                                        "with different sforms, skipping..."]
        g, n = _new_scans(v)
        assert n == 2
        raw = [view_get(v, "scanSform", s, 1) for s in (1, 2, 3, 4)]
        # within-scan: the data are in Raw 4's (= MotionComp 1's = Raw 2's) frame
        np.testing.assert_array_equal(view_get(v, "scanSform", 1, g), raw[3])
        np.testing.assert_array_equal(view_get(v, "scanQform", 1, g), view_get(v, "scanQform", 1, 2))
        # motionComp: Raw 1's header, MATLAB's choice too
        np.testing.assert_array_equal(view_get(v, "scanSform", 2, g), raw[0])
        assert any("MATLAB gives it those of Raw scan 1" in m and "5.39 mm" in m
                   for m in headless_ui.messages)
        # MATLAB's choice: Raw 1's for both -- 5.4 mm off for the within-scan one
        headless_ui.calls.clear()
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1, 2],
                                                   targetScanList=[4, 3],
                                                   destinationGroupName="MATLAB"),
                                        matlab_header=True)
        gm, _ = _new_scans(v, "MATLAB")
        for k in (1, 2):
            np.testing.assert_array_equal(view_get(v, "scanSform", k, gm), raw[0])
        np.testing.assert_array_equal(load_tseries(v, 1, None, None, None, None, "single", gm),
                                      load_tseries(v, 1, None, None, None, None, "single", g))
        assert not any("MATLAB gives" in m for m in headless_ui.messages)
    finally:
        close_session()


@pytest.mark.parametrize("convention", ["middle of TR", "end of TR", "beginning of TR"])
@pytest.mark.parametrize("interp", ["linear", "nearest"])
def test_slice_time_correction(tmp_path, headless_ui, convention, interp):
    datas = [_scan(0), _scan(1)]
    v = make_session(str(tmp_path / "s"), datas, junk=0)
    try:
        mp = _motion_params(sliceTimeCorrection=1.0, sliceTimeString=convention,
                            interpMethod=interp)
        add_motion_comp_scans(v, [1], [_transforms(3)], [mp])
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1],
                                                   targetScanList=[2],
                                                   destinationGroupName="MotionComp"))
        g, n = _new_scans(v, "MotionComp")
        assert n == 2
        got = load_tseries(v, 2, None, None, None, None, "single", g)
        np.testing.assert_array_equal(got, matlab_warps(v, 2, _transforms(3), mp))
    finally:
        close_session()


@pytest.mark.parametrize("interp", ["cubic", "spline"])
@pytest.mark.parametrize("stc", [0.0, 1.0])
def test_cubic_and_spline_through_the_command(tmp_path, headless_ui, interp, stc):
    v = make_session(str(tmp_path / "s"), [_scan(0), _scan(1)], junk=0)
    try:
        mp = _motion_params(sliceTimeCorrection=stc, interpMethod=interp)
        add_motion_comp_scans(v, [1], [_transforms(6)], [mp])
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1],
                                                   targetScanList=[2]))
        g, _ = _new_scans(v)
        np.testing.assert_array_equal(load_tseries(v, 1, None, None, None, None, "single", g),
                                      matlab_warps(v, 2, _transforms(6), mp))
    finally:
        close_session()


def test_nearest_without_slice_time_correction(tmp_path, headless_ui):
    v = make_session(str(tmp_path / "s"), [_scan(0), _scan(1)], junk=0)
    try:
        mp = _motion_params(interpMethod="nearest")
        add_motion_comp_scans(v, [1], [_transforms(4)], [mp])
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1],
                                                   targetScanList=[2]))
        g, _ = _new_scans(v)
        np.testing.assert_array_equal(load_tseries(v, 1, None, None, None, None, "single", g),
                                      matlab_warps(v, 2, _transforms(4), mp))
    finally:
        close_session()


def test_targets_with_junk_frames(tmp_path, headless_ui):
    """Junk frames are warped too (MATLAB loads and warps every frame; the transforms number
    totalFrames); the new scan keeps the target's junkFrames and nFrames."""
    v = make_session(str(tmp_path / "s"), [_scan(0), _scan(1)], junk=2)
    try:
        assert (view_get(v, "junkFrames", 2, 1), view_get(v, "nFrames", 2, 1)) == (2, T - 2)
        mp = _motion_params(sliceTimeCorrection=1.0, sliceTimeString="end of TR")
        add_motion_comp_scans(v, [1], [_transforms(5)], [mp])
        AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1],
                                                   targetScanList=[2]))
        g, _ = _new_scans(v)
        sp = view_get(v, "scanParams", 1, g)
        assert (sp.junkFrames, sp.nFrames, sp.totalFrames) == (2, T - 2, T)
        np.testing.assert_array_equal(load_tseries(v, 1, None, None, None, None, "single", g),
                                      matlab_warps(v, 2, _transforms(5), mp))
        # transforms for nFrames only: skipped
        add_motion_comp_scans(v, [1], [_transforms(5, n=T - 2)], [mp])
        assert AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[2],
                                                          targetScanList=[2])) is None
        assert headless_ui.warnings[-1].startswith("(applyMotionCompTransform) Number of frames")
    finally:
        close_session()


def test_skipped_pairs(sess, headless_ui):
    """MATLAB's three warnings (no transforms, a different number of frames, different sforms)
    and mrPyTools' fourth (no motion compensation params: MATLAB fails on params.baseScan)."""
    v, _ = sess
    add_motion_comp_scans(v, [2], [_transforms(5, n=T - 1)], [_motion_params()])        # MC 3
    add_motion_comp_scans(v, [2], [_transforms(5)], [MatStruct(motionCorrectedGroupName="x")])
    params = _params(motionCorrectedGroupName="MotionComp",
                     motionCorrectedScanList=[3, 1, 4, 2], targetScanList=[3, 1, 4, 4])
    params2 = _params(motionCorrectedGroupName="Raw", motionCorrectedScanList=[1],
                      targetScanList=[3])
    assert AMC.apply_motion_comp_transform(v, params2) is None
    assert headless_ui.warnings == ["(applyMotionCompTransform) Scan 1 in group Raw does not "
                                    "contain motion parameter estimates, skipping..."]
    headless_ui.calls.clear()
    out = AMC.apply_motion_comp_transform(v, params)
    assert headless_ui.warnings == [
        "(applyMotionCompTransform) Number of frames in motion-corrected and target scans do "
        "not match, skipping...",
        "applyMotionCompTransform not implemented for scans with different sforms, skipping...",
        "(applyMotionCompTransform) Scan 4 in group MotionComp has no motion compensation "
        "parameters (params.baseScan, sliceTimeCorrection, interpMethod), skipping..."]
    g, n = _new_scans(v)
    assert out is not None and n == 1
    assert cell_items(view_get(v, "scanParams", 1, g).originalFileName) == ["run04.nii"]
    np.testing.assert_array_equal(load_tseries(v, 1, None, None, None, None, "single", g),
                                  matlab_warps(v, 4, _transforms(2), _motion_params()))


def test_what_matlab_meets_half_way_is_refused_first(sess, headless_ui, monkeypatch):
    v, _ = sess
    files = sorted(os.listdir(view_get(v, "tseriesdir", 2)))
    for bad, match, header in (
            (_motion_params(interpMethod="pchip"), "only 'nearest', 'linear', 'cubic'", False),
            (_motion_params(sliceTimeCorrection=1.0, sliceTimeString="noon"),
             "Invalid slice times", False),
            (_motion_params(baseScan=7.0), "base scan 7", True)):
        add_motion_comp_scans(v, [2], [_transforms(6)], [bad])
        n = int(view_get(v, "nScans", 2))
        with pytest.raises((NotImplementedError, ValueError), match=match):
            AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1, n],
                                                       targetScanList=[3, 4]),
                                            matlab_header=header)
        assert view_get(v, "groupNames") == ["Raw", "MotionComp"]      # nothing was written
    # (only the three motion-compensated scans added here: .hdr, .img and .mat each)
    assert len(os.listdir(view_get(v, "tseriesdir", 2))) == len(files) + 3 * 3
    # the base scan is not needed for the motion-compensated scan's header
    job = AMC.prepare_apply_motion_comp_transform(v, _params(motionCorrectedScanList=[n],
                                                             targetScanList=[3]))
    assert len(job.scans) == 1
    with pytest.raises(ValueError, match="must be identical"):
        AMC.apply_motion_comp_transform(v, _params(targetScanList=[3]))
    with pytest.raises(ValueError, match="no scan 9"):
        AMC.apply_motion_comp_transform(v, _params(targetScanList=[3, 9]))
    with pytest.raises(ValueError, match="no group 'Nope'"):
        AMC.apply_motion_comp_transform(v, _params(targetsGroupName="Nope"))
    real = AMC.get_pref
    monkeypatch.setattr(AMC, "get_pref", lambda name: ".nii.gz" if name == "niftiFileExtension"
                        else real(name))
    with pytest.raises(ValueError, match="zipped"):
        AMC.apply_motion_comp_transform(v, _params())
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"]


def test_the_dialogs(sess, headless_ui, monkeypatch):
    v, _ = sess
    asked = []

    def dialog(title, info, defaults=None, **k):
        asked.append((title, info))
        return {"motionCorrectedGroupName": "MotionComp", "targetsGroupName": "Raw",
                "destinationGroupName": "MotionComp"}
    answers = [[1, 2], [3], [3, 4]]
    lists = []

    def select(title, items, pre=None, **k):
        lists.append((title, items, pre))
        return answers.pop(0)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", select)
    params = AMC.apply_motion_comp_transform(v, just_get_params=True)
    title, info = asked[0]
    assert title == "applyMotionCompTransform parameters"
    assert [r[0] for r in info] == ["motionCorrectedGroupName", "targetsGroupName",
                                    "destinationGroupName"]
    assert info[0][1] == ["Raw", "MotionComp"] and info[1][1] == ["Raw", "MotionComp"]
    # the motion-compensated group changed: every scan of MotionComp preselected; the targets
    # asked again after a warning when their number differs
    assert lists[0] == ("Select Motion-compensated scans",
                        ["1:Full motion comp of Raw scan 2: x (%s)" % view_get(v, "tseriesFile",
                                                                              1, 2),
                         "2:Full motion comp of Raw scan 2: x (%s)" % view_get(v, "tseriesFile",
                                                                              2, 2),
                         "All"], [1, 2])
    assert lists[1][0] == "Select target scans" and lists[1][2] == [1, 2, 3, 4]
    assert lists[2][2] == [3]
    assert headless_ui.warnings == ["(applyMotionCompTransform) the number of motion-compensated "
                                    "and target scans must be identical"]
    assert list(params.keys()) == ["motionCorrectedGroupName", "targetsGroupName",
                                   "destinationGroupName", "motionCorrectedScanList",
                                   "targetScanList", "paramInfo"]
    np.testing.assert_array_equal(params.targetScanList, [[3, 4]])
    pi = cell_items(params.paramInfo)
    assert [cell_items(r)[0] for r in pi] == ["motionCorrectedGroupName", "targetsGroupName",
                                              "destinationGroupName"]
    assert cell_items(cell_items(pi[0])[1]) == ["Raw", "MotionComp"]
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"]          # (only the params)
    # Cancel in the group dialog: MATLAB's mrMsgBox (verbose 'No': disp)
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert AMC.apply_motion_comp_transform(v) is None
    assert headless_ui.messages[-1] == "motion compensation cancelled"


class _Lists:
    """``mlr.ui.select_from_list`` answering in turn: scan numbers (OK), 'cancel', 'none' (OK
    with nothing chosen) or 'window' (the window's close button), each noted as QtUI notes it;
    records (title, items, preselected). Runs out -- an IndexError -- rather than loop."""

    def __init__(self, monkeypatch, *answers):
        from mrpytools.core import paramsinfo as P
        self._P = P
        self.answers = list(answers)
        self.seen = []
        monkeypatch.setattr(mlr.ui, "select_from_list", self)

    def __call__(self, title, items, preselected=None, *, default=None):
        P = self._P
        self.seen.append((title, list(items), list(preselected or [])))
        a = self.answers.pop(0)
        if isinstance(a, str):
            P.note_dialog_end({"cancel": P.DIALOG_CANCEL, "none": P.DIALOG_OK,
                               "window": P.DIALOG_CLOSED}[a])
            return None
        P.note_dialog_end(P.DIALOG_OK)
        return list(a)


class _Groups:
    """The group dialog answering in turn (a dict of the three groups, or None: Cancel);
    records each paramsInfo."""

    def __init__(self, monkeypatch, *answers):
        self.answers = list(answers)
        self.infos = []
        monkeypatch.setattr(mlr.ui, "params_dialog", self)

    def __call__(self, title, info, defaults=None, **k):
        self.infos.append(info)
        return self.answers.pop(0)


def test_the_dialogs_go_back_as_matlabs(sess, headless_ui, monkeypatch):
    """applyMotionCompTransform.m:63-95: Cancel -- or OK with nothing chosen -- in the
    motion-compensated list goes back to the group dialog, preset with the groups just chosen
    (mrParamsCopyFields at every pass, :98) and keeping the motion-compensated scans when their
    group stays; in the target list it goes back to the motion-compensated list (the break leaves
    only the inner loop), preset with the scans chosen last; nothing is cancelled meanwhile."""
    v, _ = sess
    groups = {"motionCorrectedGroupName": "MotionComp", "targetsGroupName": "Raw",
              "destinationGroupName": "MotionComp"}
    dlg = _Groups(monkeypatch, groups, groups, groups)
    lists = _Lists(monkeypatch, "cancel", "none", [2],          # MC list: back, back, [2]
                   "cancel",                                    # targets: back to the MC list
                   [1, 2], "none",                              # MC [1, 2]; targets: back
                   [1, 2], [3], [3, 4])                         # MC; targets: warning, [3, 4]
    params = AMC.apply_motion_comp_transform(v, just_get_params=True)
    assert not lists.answers and not dlg.answers                # every answer used, in order
    titles = [s[0] for s in lists.seen]
    assert titles == ["Select Motion-compensated scans"] * 3 + ["Select target scans"] + \
        ["Select Motion-compensated scans", "Select target scans"] + \
        ["Select Motion-compensated scans"] + ["Select target scans"] * 2
    assert [s[2] for s in lists.seen] == [[1, 2], [1, 2], [1, 2],   # MotionComp's scans
                                          [1, 2, 3, 4],             # every target of Raw
                                          [2],                      # the last choice
                                          [1, 2, 3, 4], [1, 2], [1, 2, 3, 4], [3]]
    # the group dialog at its 2nd and 3rd pass: the groups chosen at the 1st on top
    assert [info[0][1][0] for info in dlg.infos] == ["Raw", "MotionComp", "MotionComp"]
    assert [info[2][1][0] for info in dlg.infos] == ["Raw", "MotionComp", "MotionComp"]
    np.testing.assert_array_equal(params.motionCorrectedScanList, [[1, 2]])
    np.testing.assert_array_equal(params.targetScanList, [[3, 4]])
    assert (params.motionCorrectedGroupName, params.destinationGroupName) == ("MotionComp",
                                                                           "MotionComp")
    assert headless_ui.warnings == ["(applyMotionCompTransform) the number of motion-compensated "
                                    "and target scans must be identical"]
    assert "motion compensation cancelled" not in headless_ui.messages


@pytest.mark.parametrize("answers", [("window",), ([1, 2], "window"), ([1, 2], "cancel", "window")],
                         ids=["motion-compensated list", "target list", "after going back"])
def test_the_close_button_cancels(sess, headless_ui, monkeypatch, answers):
    """applyMotionCompTransform.m:66-68, 81-83: closing a scan list's window (buttondlg's 0 x 1)
    cancels -- mrMsgBox('motion compensation cancelled'), no params."""
    v, _ = sess
    groups = {"motionCorrectedGroupName": "MotionComp", "targetsGroupName": "Raw",
              "destinationGroupName": "MotionComp"}
    _Groups(monkeypatch, groups)
    lists = _Lists(monkeypatch, *answers)
    assert AMC.apply_motion_comp_transform(v, just_get_params=True) is None
    assert not lists.answers and len(lists.seen) == len(answers)
    assert headless_ui.messages[-1] == "motion compensation cancelled"


def test_without_a_gui_a_scan_list_cancels(sess, headless_ui):
    """Without a GUI the lists answer nothing: the command is cancelled at the first list
    (MATLAB's way back to the group dialog would ask the same for ever)."""
    v, _ = sess
    assert AMC.apply_motion_comp_transform(v, just_get_params=True) is None
    assert len(headless_ui.calls_to("select_from_list")) == 1
    assert len(headless_ui.calls_to("params_dialog")) == 1
    assert headless_ui.messages[-1] == "motion compensation cancelled"


def test_defaults_without_a_dialog(sess, headless_ui):
    """applyMotionCompTransform.m:17-39: the first group for the motion-compensated scans and
    the destination, the current group for the targets, all their scans."""
    v, _ = sess
    view_set(v, "curGroup", 2)
    p = AMC.apply_motion_comp_transform(v, MatStruct(motionCorrectedGroupName="MotionComp"),
                                        just_get_params=True, ask=False)
    assert (p.targetsGroupName, p.destinationGroupName) == ("MotionComp", "Raw")
    np.testing.assert_array_equal(p.motionCorrectedScanList, [[1, 2]])
    np.testing.assert_array_equal(p.targetScanList, [[1, 2]])
    p = AMC.apply_motion_comp_transform(v, MatStruct(), just_get_params=True, ask=False)
    assert p.motionCorrectedGroupName == "Raw"
    np.testing.assert_array_equal(p.motionCorrectedScanList, [[1, 2, 3, 4]])


# ==============================================================================================
# three stages: compute without mlr, the job runner, Cancel
# ==============================================================================================
class _Forbidden:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise AssertionError(f"compute used {self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"compute called {self._name}")


def test_compute_touches_neither_mlr_nor_the_view(sess, monkeypatch, headless_ui, tmp_path):
    """compute writes each scan's final NIfTI file into the temporary folder -- byte for byte
    what saveNewTSeries writes for MATLAB's warped array -- and install moves them into TSeries
    without reading them."""
    v, _ = sess
    job = AMC.prepare_apply_motion_comp_transform(v, _params())
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"]         # prepare changes nothing
    box = {}
    with monkeypatch.context() as mp:
        for name in ("mlr", "view_get", "view_set", "get_pref", "new_view", "save_new_tseries"):
            mp.setattr(AMC, name, _Forbidden(name))
        t = threading.Thread(target=lambda: box.setdefault(
            "result", AMC.compute_apply_motion_comp_transform(job, lambda f, t: None,
                                                              lambda: False)))
        t.start()
        t.join(60)
    result = box["result"]
    assert os.path.isdir(result.folder) and len(result.files) == 2
    assert [os.path.basename(f) for f in result.files] == ["scan1.img", "scan2.img"]
    assert sorted(os.listdir(result.folder)) == ["scan1.hdr", "scan1.img", "scan2.hdr",
                                                 "scan2.img"]
    for s, path, seed in zip(job.scans, result.files, (1, 2)):
        want = matlab_warps(v, s.target_scan, _transforms(seed), _motion_params())
        np.testing.assert_array_equal(nifti.read_nifti(path, prec="single")[0], want)
        ref = str(tmp_path / f"ref{seed}.img")
        nifti.write_nifti(ref, want, s.scan_params.niftiHdr, "float32")   # saveNewTSeries'
        for ext in (".hdr", ".img"):
            assert open(os.path.splitext(path)[0] + ext, "rb").read() == \
                open(os.path.splitext(ref)[0] + ext, "rb").read()
    sizes = {s.target_scan: s.nbytes() for s in job.scans}
    assert sizes[3] == os.path.getsize(result.files[0]) + 352
    loads = []
    monkeypatch.setattr(AMC, "read_tseries", lambda *a, **k: loads.append(a))
    monkeypatch.setattr(nifti, "read_nifti", lambda *a, **k: loads.append(a))
    AMC.install_apply_motion_comp_transform(v, result)
    assert loads == []                                     # (install reads no time series)
    assert not os.path.exists(result.folder) and _new_scans(v)[1] == 2


def test_the_new_files_go_as_their_scans_are_saved(sess, monkeypatch, headless_ui):
    """Each temporary file leaves the temporary folder when its scan is saved: renamed into
    TSeries -- or, across file systems, copied and removed."""
    v, _ = sess
    real = AMC._save_sidecar
    for across in (False, True):
        if across:
            def exdev(src, dst):
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            monkeypatch.setattr(TS, "_rename", exdev)
        folders = _record_temp_folders(monkeypatch)
        seen = []

        def sidecar(*a, _seen=seen, _folders=folders):
            _seen.append(sorted(os.listdir(_folders[-1])))
            return real(*a)
        monkeypatch.setattr(AMC, "_save_sidecar", sidecar)
        destination = "Copied" if across else "Applied"
        AMC.apply_motion_comp_transform(v, _params(destinationGroupName=destination))
        assert seen == [["scan2.hdr", "scan2.img"], []]
        assert not os.path.exists(folders[-1])
        g, n = _new_scans(v, destination)
        assert n == 2
        np.testing.assert_array_equal(load_tseries(v, 2, None, None, None, None, "single", g),
                                      matlab_warps(v, 4, _transforms(2), _motion_params()))
        assert len(_tseries_files(v, destination)) == 2 * 3        # .hdr, .img, .mat


class _Loop:
    def __init__(self):
        self.q = queue.Queue()

    def post(self, fn):
        self.q.put(fn)

    def run_until(self, done, timeout=30):
        deadline = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < deadline, "the job did not end"
            try:
                self.q.get(timeout=0.05)()
            except queue.Empty:
                pass


def test_background_job_and_cancel(sess, monkeypatch, headless_ui):
    v, _ = sess
    loop, states = _Loop(), []
    runner = JobRunner(loop.post, on_state=lambda task, state, msg: states.append((state, msg)),
                       min_interval=0)
    job = AMC.apply_motion_comp_transform(v, _params(), runner=runner)
    assert runner.busy and job.task.title == "Apply motion compensation transforms"
    loop.run_until(lambda: not runner.busy)
    assert states[-1] == ("finished", "Apply motion compensation transforms done")
    assert _new_scans(v)[1] == 2 and not os.path.exists(job.result.folder)
    # Cancel after the first frame: nothing installed, the temporary files gone
    started, release = threading.Event(), threading.Event()
    real = AMC.warp_affine3

    def slow(*a, **k):
        started.set()
        assert release.wait(10)
        return real(*a, **k)
    monkeypatch.setattr(AMC, "warp_affine3", slow)
    folders = _record_temp_folders(monkeypatch)
    states.clear()
    job = AMC.apply_motion_comp_transform(v, _params(destinationGroupName="Other"), runner=runner)
    assert started.wait(10)
    runner.cancel()
    release.set()
    loop.run_until(lambda: not runner.busy)
    assert job.outcome == "cancelled" and states[-1][0] == "cancelled"
    assert view_get(v, "groupNames") == ["Raw", "MotionComp", "Applied"]
    assert folders and not os.path.exists(folders[0])


def test_a_dropped_result_removes_its_files(sess, headless_ui):
    """A job cancelled after compute had finished is never installed: its temporary folder goes
    with the result."""
    v, _ = sess
    job = AMC.prepare_apply_motion_comp_transform(v, _params())
    result = AMC.compute_apply_motion_comp_transform(job, lambda f, t: None, lambda: False)
    folder = result.folder
    assert os.path.isdir(folder)
    del result
    import gc
    gc.collect()
    assert not os.path.exists(folder)


# ==============================================================================================
# data safety: the disks, a full disk, failures half-way through install
# ==============================================================================================
class _Usage:
    def __init__(self, free):
        self.total, self.used, self.free = 10 * free + 1, 0, free


def test_the_disks_are_checked_first(sess, monkeypatch, headless_ui):
    """prepare refuses -- a warning, nothing written, no temporary folder -- when a disk lacks
    room for the new files: the temporary folder's, and the destination's if it is another."""
    v, _ = sess
    job = AMC.prepare_apply_motion_comp_transform(v, _params())
    need = sum(s.nbytes() for s in job.scans) + AMC.SPACE_MARGIN
    assert need == 2 * (16 * 18 * 10 * 5 * 4 + 352) + 64 * 2**20
    asked = []
    folders = _record_temp_folders(monkeypatch)
    free = {}

    def usage(folder):
        asked.append(folder)
        return _Usage(free.get(folder, need))
    monkeypatch.setattr(AMC.shutil, "disk_usage", usage)
    temp, home = job.temp_dir, view_get(v, "homeDir")
    # one disk: room for the files once (install renames them)
    assert AMC.prepare_apply_motion_comp_transform(v, _params()) is not None
    assert asked == [temp]
    free[temp] = need - 1
    assert AMC.apply_motion_comp_transform(v, _params()) is None
    assert headless_ui.warnings[-1].startswith(
        "(applyMotionCompTransform) Not enough free disk space for the 2 new scans: they need "
        "67 MB in " + temp + " (the temporary folder, on the destination's disk), and 67 MB are "
        "free. Nothing was written.")
    # two disks: room on each; the destination group does not exist yet: its session folder
    monkeypatch.setattr(AMC, "_device", lambda folder: 1 if folder == temp else 2)
    free[temp] = need
    asked.clear()
    assert AMC.prepare_apply_motion_comp_transform(v, _params()) is not None
    assert asked == [temp, home]
    free[home] = need - 1
    assert AMC.apply_motion_comp_transform(v, _params()) is None
    assert f"in {home} (the destination's folder)" in headless_ui.warnings[-1]
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"] and folders == []


def test_a_full_disk_fails_the_job_cleanly(sess, monkeypatch, headless_ui):
    """A write that fails (a full disk: ENOSPC from an ordinary write, not a memory map's
    SIGBUS) fails the job: the error reported, the temporary folder removed, nothing in the
    session."""
    v, _ = sess
    calls = []
    real = nifti.NiftiFrameWriter.write

    def write(self, frames):
        calls.append(1)
        if len(calls) == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, frames)
    monkeypatch.setattr(nifti.NiftiFrameWriter, "write", write)
    folders = _record_temp_folders(monkeypatch)
    loop, states = _Loop(), []
    runner = JobRunner(loop.post, on_state=lambda task, state, msg: states.append(state),
                       min_interval=0)
    job = AMC.apply_motion_comp_transform(v, _params(), runner=runner)
    loop.run_until(lambda: not runner.busy)
    assert job.outcome == "failed" and states[-1] == "failed"
    assert isinstance(job.error, OSError) and job.error.errno == errno.ENOSPC
    assert len(headless_ui.errors) == 1
    headless_ui.errors.clear()
    assert not os.path.exists(folders[0])
    assert view_get(v, "groupNames") == ["Raw", "MotionComp"]
    # without a runner the error is raised
    calls.clear()
    with pytest.raises(OSError, match="No space left"):
        AMC.apply_motion_comp_transform(v, _params())
    assert not os.path.exists(folders[1]) and view_get(v, "groupNames") == ["Raw", "MotionComp"]


def test_install_fails_at_the_second_scan(sess, monkeypatch, headless_ui):
    """The scans before stay installed (file, scan, .mat file, mrSession.mat); the failing one
    leaves no file in TSeries; the temporary folder goes; the error is raised."""
    v, _ = sess
    home = view_get(v, "homeDir")
    # the move of the second file fails
    real_rename = TS._rename
    renames = []

    def rename(src, dst):
        renames.append(dst)
        if len(renames) == 3:                          # scan 2's .hdr (.hdr, .img per scan)
            raise OSError(errno.EIO, "Input/output error")
        return real_rename(src, dst)
    monkeypatch.setattr(TS, "_rename", rename)
    folders = _record_temp_folders(monkeypatch)
    with pytest.raises(OSError, match="Input/output error"):
        AMC.apply_motion_comp_transform(v, _params())
    g, n = _new_scans(v)
    assert n == 1 and len(_tseries_files(v, "Applied")) == 3
    assert not os.path.exists(folders[0])
    saved = matfile.loadmat(os.path.join(home, "mrSession.mat"))
    assert len(as_list(as_list(saved["groups"])[2].scanParams)) == 1
    monkeypatch.setattr(TS, "_rename", real_rename)
    # viewSet newScan fails for the second scan before adding it: its moved file is removed
    real_set = TS.view_set
    news = []

    def view_set_(w, param, *a):
        if param == "newScan":
            news.append(1)
            if len(news) == 2:
                raise RuntimeError("newScan failed")
        return real_set(w, param, *a)
    monkeypatch.setattr(TS, "view_set", view_set_)
    folders = _record_temp_folders(monkeypatch)
    with pytest.raises(RuntimeError, match="newScan failed"):
        AMC.apply_motion_comp_transform(v, _params(destinationGroupName="Second"))
    g, n = _new_scans(v, "Second")
    assert n == 1 and len(_tseries_files(v, "Second")) == 3
    assert not os.path.exists(folders[0])


def test_a_declined_session_save_keeps_the_added_scan(sess, monkeypatch, headless_ui):
    """mrSession.mat changed by another program after the first scan: the second scan's save
    asks (no GUI: Cancel) -- SessionChangedError. That scan was added: it keeps its file and gets
    its .mat file; the session file stays the other program's; the temporary folder goes."""
    from test_session_guard import _matlab_saves
    v, _ = sess
    home = view_get(v, "homeDir")
    folders = _record_temp_folders(monkeypatch)
    real = AMC._save_sidecar
    sidecars = []

    def sidecar(view_dest, name, params, transforms):
        real(view_dest, name, params, transforms)
        sidecars.append(name)
        if len(sidecars) == 1:
            box["theirs"] = _matlab_saves(home, scan="theirs.nii")
    box = {}
    monkeypatch.setattr(AMC, "_save_sidecar", sidecar)
    with pytest.raises(SessionChangedError):
        AMC.apply_motion_comp_transform(v, _params())
    g, n = _new_scans(v)
    assert n == 2 and len(sidecars) == 2                  # (added in memory, not saved)
    files = _tseries_files(v, "Applied")
    assert len(files) == 2 * 3
    assert sidecars[1] == view_get(v, "tseriesFile", 2, g)
    side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g),
                                        os.path.splitext(sidecars[1])[0] + ".mat"))
    assert side["tseriesFileName"] == sidecars[1]
    for t, w in zip(cell_items(side["transforms"]), _transforms(2)):
        np.testing.assert_array_equal(t, w)
    import hashlib
    assert hashlib.sha256(open(os.path.join(home, "mrSession.mat"), "rb").read()).hexdigest() \
        == box["theirs"]
    assert mlr.unsaved_change is not None
    assert not os.path.exists(folders[0])


def test_the_menu_item(monkeypatch):
    e = R.menu_entry("applyMotionCompTransform")
    assert e.background and R.entry_enabled(e) and not e.concurrent
    assert e.run == "mrpytools.analysis.applymotioncomp:apply_motion_comp_transform"
    assert R.check_registry() == []


# ==============================================================================================
# the 7T session (read only): MATLAB's motion compensation is the reference
# ==============================================================================================
@pytest.mark.session
def test_7t_motioncomp_transforms_give_matlabs_motioncomp_scan(er_session_dir, headless_ui,
                                                               monkeypatch):
    """The 7T session's MotionComp scans are MATLAB's motionComp (no slice-time correction,
    linear): each is its Raw scan warped by the transforms beside it. Applied to that Raw scan
    they give the MotionComp scan's frames bit for bit -- frames 1-3 written by compute into a
    temporary folder; frames 110-125 warped as compute warps them: all equal but one value of
    frame 118 one float32 step away (our double lies exactly halfway between two float32
    values; over all 168 frames of scans 1, 3 and 10 that is the only one of 377 million). prepare
    reads MATLAB's files; nothing is installed."""
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(er_session_dir)
    try:
        v = new_view()
        params = _params(targetsGroupName="Raw", destinationGroupName="MotionComp",
                         motionCorrectedScanList=[3], targetScanList=[3])
        job = AMC.prepare_apply_motion_comp_transform(v, params)
        s = job.scans[0]
        assert s.total_frames == 168 and len(s.transforms) == 168 and s.slice_times is None
        assert s.interp_method == "linear" and s.dims == (120, 120, 52)
        mc_group = view_get(v, "groupNum", "MotionComp")
        mc = view_get(v, "tseriesPathStr", 3, mc_group)
        raw1 = view_get(v, "scanParams", 1, view_get(v, "groupNum", "Raw"))
        assert s.scan_params.description.startswith("Full Motion compensation of Raw scan 3: ")
        # MATLAB's motionComp gave its scans the base scan's sform: the same either way (the
        # qforms differ by ~1e-20, a quaternion's float32 round trip: no log line)
        np.testing.assert_array_equal(s.scan_params.niftiHdr.sform44, raw1.niftiHdr.sform44)
        np.testing.assert_array_equal(s.scan_params.niftiHdr.sform44,
                                      view_get(v, "scanSform", 3, mc_group))
        assert not any("MATLAB gives" in m for m in headless_ui.messages)
        frames = AMC._Frames(s.path, job.precision, s.dims, s.total_frames)
        differ = 0
        for f in range(110, 126):
            got = AMC._warp_frame(s, frames, f).astype(np.float32)
            want = np.asarray(read_tseries(mc, None, f, None, None, "single", nframes=168))
            want = want.reshape(s.dims)
            assert np.array_equal(np.isnan(got), np.isnan(want)), f
            fin = np.isfinite(want)
            np.testing.assert_array_max_ulp(got[fin], want[fin], maxulp=1)
            differ += int((got[fin] != want[fin]).sum())
        assert differ <= 1
        s.total_frames = 3                                 # three frames, into a temporary file
        result = AMC.compute_apply_motion_comp_transform(job, lambda f, t: None, lambda: False)
        try:
            got = nifti.read_nifti(result.files[0], prec="single")[0]
            want = read_tseries(mc, None, [1, 3], None, None, "single", nframes=168)
            assert np.array_equal(got, want, equal_nan=True)
        finally:
            result.cleanup()
    finally:
        close_session()
