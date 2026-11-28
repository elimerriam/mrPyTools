"""Tests for analysis/applymotioncomp.py: Analysis > Motion Compensation > Apply MotionComp Transforms
(GLM_v2's applyMotionCompTransform).

Synthetic sessions only (tests/_session_factory.py, in tmp): Raw with four scans -- 1 and 2 the
'first echo', 3 and 4 the 'second' -- and a MotionComp group whose two scans carry transforms and
motion compensation params in the .mat file beside them, as motionComp saves them. The new scans
are compared bit for bit with a literal transcription of MATLAB's loop (the whole time series
warped frame by frame with the ported warpAffine3 / warpAffineInterp3, then single()). On the 7T
session (read only) MATLAB's own motion compensation is the reference: its transforms applied to
the Raw scan they were estimated on give its MotionComp scan, bit for bit."""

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
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import delete_view, new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, is_empty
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


def add_motion_comp_scans(v, sources, transforms, params, group="MotionComp", sidecar=None):
    """A group of 'motion-compensated' scans (copies of the Raw scans ``sources``) with
    motionComp's .mat file beside each: evalstr, params, transforms, tseriesFileName."""
    if is_empty(view_get(v, "groupNum", group)):
        view_set(v, "newGroup", group)
    vm = new_view()
    try:
        view_set(vm, "curGroup", group)
        for src, tr, mp in zip(sources, transforms, params):
            sp = view_get(v, "scanParams", src, 1)
            sp.fileName = None
            sp.description = f"Full motion comp of Raw scan {src}: x"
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
        AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan, "cubic")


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
        # the qform and sform of the motion compensation's base scan (Raw 1), not the target's
        np.testing.assert_array_equal(view_get(v, "scanSform", k, g), view_get(v, "scanSform", 1, 1))
        np.testing.assert_array_equal(view_get(v, "scanQform", k, g), view_get(v, "scanQform", 1, 1))
        assert not np.array_equal(view_get(v, "scanSform", k, g), view_get(v, "scanSform", 3, 1))
        # the .mat file beside it, as MATLAB saves it
        name = view_get(v, "tseriesFile", k, g)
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


def test_what_matlab_meets_half_way_is_refused_first(sess, headless_ui):
    v, _ = sess
    files = sorted(os.listdir(view_get(v, "tseriesdir", 2)))
    for bad, match in ((_motion_params(interpMethod="cubic"), "only 'nearest' and 'linear'"),
                       (_motion_params(sliceTimeCorrection=1.0, sliceTimeString="noon"),
                        "Invalid slice times"),
                       (_motion_params(baseScan=7.0), "base scan 7")):
        add_motion_comp_scans(v, [2], [_transforms(6)], [bad])
        n = int(view_get(v, "nScans", 2))
        with pytest.raises((NotImplementedError, ValueError), match=match):
            AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[1, n],
                                                       targetScanList=[3, 4]))
        assert view_get(v, "groupNames") == ["Raw", "MotionComp"]      # nothing was written
    # (only the three motion-compensated scans added here: .hdr, .img and .mat each)
    assert len(os.listdir(view_get(v, "tseriesdir", 2))) == len(files) + 3 * 3
    with pytest.raises(ValueError, match="must be identical"):
        AMC.apply_motion_comp_transform(v, _params(targetScanList=[3]))
    with pytest.raises(ValueError, match="no scan 9"):
        AMC.apply_motion_comp_transform(v, _params(targetScanList=[3, 9]))
    with pytest.raises(ValueError, match="no group 'Nope'"):
        AMC.apply_motion_comp_transform(v, _params(targetsGroupName="Nope"))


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
    # cancelled: in the group dialog, in a scan list -- MATLAB's mrMsgBox (verbose 'No': disp)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: None)
    assert AMC.apply_motion_comp_transform(v) is None
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert AMC.apply_motion_comp_transform(v) is None
    assert headless_ui.messages[-2:] == ["motion compensation cancelled"] * 2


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


def test_compute_touches_neither_mlr_nor_the_view(sess, monkeypatch, headless_ui):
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
    np.testing.assert_array_equal(np.load(result.files[0]),
                                  matlab_warps(v, 3, _transforms(1), _motion_params()))
    AMC.install_apply_motion_comp_transform(v, result)
    assert not os.path.exists(result.folder) and _new_scans(v)[1] == 2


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
    folders = []
    real_mkdtemp = AMC.tempfile.mkdtemp
    monkeypatch.setattr(AMC.tempfile, "mkdtemp",
                        lambda **k: folders.append(real_mkdtemp(**k)) or folders[-1])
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
    they give the MotionComp scan's frames bit for bit. prepare reads MATLAB's files; compute
    writes only into a temporary folder (three frames); nothing is installed."""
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
        raw1 = view_get(v, "scanParams", 1, view_get(v, "groupNum", "Raw"))
        assert s.scan_params.description.startswith("Full Motion compensation of Raw scan 3: ")
        np.testing.assert_array_equal(s.scan_params.niftiHdr.sform44, raw1.niftiHdr.sform44)
        s.total_frames = 3                                 # three frames, into a temporary file
        result = AMC.compute_apply_motion_comp_transform(job, lambda f, t: None, lambda: False)
        try:
            got = np.load(result.files[0])
            mc = view_get(v, "tseriesPathStr", 3, view_get(v, "groupNum", "MotionComp"))
            want = read_tseries(mc, None, [1, 3], None, None, "single", nframes=168)
            assert np.array_equal(got, want, equal_nan=True)
        finally:
            result.cleanup()
    finally:
        close_session()
