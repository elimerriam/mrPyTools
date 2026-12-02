"""analysis/prf/driver.py (pRF.m) and merge.py (pRFMergeParams.m): the driver on a mini session
cut from the 7T retinotopy session (a few voxels of Raw scans 1-2 with their stimfiles, built in
tmp_path: the real session is only read) and on synthetic sessions; the process pool against one
process, Cancel, continue + merge, the voxel restriction, the overlays."""

import glob
import multiprocessing
import os
import shutil
import signal
import tempfile

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.jobs import Cancelled
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, loadmat

STIMS = {1: "240228_stim04.mat", 2: "240228_stim05.mat", 3: "240228_stim06.mat",
         5: "240228_stim09.mat"}
#: voxels of V1 with signal (the pRFNext analysis' r2 > 0.7 around them), 3 x 2 x 2
BOX = ((67, 69), (19, 20), (15, 16))


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def make_mini_session(root, prf_session_dir, scans=(1, 2), box=BOX):
    """A session in ``root`` with the voxels ``box`` of the 7T session's Raw ``scans`` (their
    headers' transforms) and the scans' stimfiles copied into Etc. Returns a view on Raw."""
    from mrpytools.core.mrinit import mr_init
    os.makedirs(os.path.join(root, "Raw", "TSeries"))
    os.makedirs(os.path.join(root, "Etc"))
    for k, s in enumerate(scans, 1):
        src = os.path.join(prf_session_dir, "Raw", "TSeries", "Reg%02d.nii" % s)
        data, hdr = nifti.read_nifti(src, [list(box[0]), list(box[1]), list(box[2]), None],
                                     "single")
        h = MatStruct(pixdim=hdr.pixdim, xyzt_units=hdr.xyzt_units, qform44=hdr.qform44,
                      qform_code=hdr.qform_code, sform44=hdr.sform44, sform_code=hdr.sform_code)
        nifti.write_nifti(os.path.join(root, "Raw", "TSeries", "run%02d.nii" % k),
                          np.asarray(data, np.float32), h, "float32")
        shutil.copyfile(os.path.join(prf_session_dir, "Etc", STIMS[s]),
                        os.path.join(root, "Etc", STIMS[s]))
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    n = len(scans)
    gp.update(description=["scan%d" % s for s in scans], junkFrames=[0] * n,
              nFrames=[int(data.shape[3])] * n)
    warn = mlr.warn
    mlr.warn = lambda m: None
    try:
        mr_init(sp, gp, home_dir=root)
    finally:
        mlr.warn = warn
    open_session(root)
    v = new_view()
    for k, s in enumerate(scans, 1):
        view_set(v, "stimFileName", STIMS[s], k)
    return v


def quick_params(v, scans, **fit):
    """pRFGUI's defaults for ``scans`` with a quick prefit, quiet; the HRF rows MATLAB's
    dialog leaves [] while diffOfGamma is off filled in (analysis/prf/fit.py's models need
    them: see the report)."""
    from mrpytools.analysis.prf.gui import pRFGUI
    params = pRFGUI(v=v, defaultParams=1, scanList=list(scans))
    params.pRFFit.quickPrefit = 1.0
    params.pRFFit.verbose = 0.0
    for k, val in (("amplitudeRatio", 0.3), ("timelag2", 2.0), ("tau2", 1.2),
                   ("exponent2", 6.0)):
        if params.pRFFit[k] is None:
            params.pRFFit[k] = val
    for k, val in fit.items():
        params.pRFFit[k] = val
    return params


# ----------------------------------------------------------------------------------------------
# small pieces
# ----------------------------------------------------------------------------------------------
def test_overlays_as_matlab():
    """pRF.m's overlays: names, ranges, clips, colormaps (hot(312)'s last 256 rows, hsv, copper,
    pink), colormapTypes, interrogator and merge function."""
    from mrpytools import mlab
    ovs = D.prf_overlays("Raw", 3, "01-Dec-2026 12:00:00")
    assert [o.name for o in ovs] == ["r2", "polarAngle", "eccentricity", "rfHalfWidth"]
    assert np.array_equal(ovs[0].colormap, mlab.hot(312)[-256:])
    assert np.array_equal(ovs[1].colormap, mlab.hsv(256))
    assert np.array_equal(ovs[2].colormap, mlab.copper(256))
    assert np.array_equal(ovs[3].colormap, mlab.pink(256))
    assert [o.colormapType for o in ovs] == ["setRangeToMax", "normal", "normal", "normal"]
    assert np.array_equal(ovs[1].range, [[-np.pi, np.pi]]) and np.array_equal(ovs[1].clip,
                                                                               [[-np.pi, np.pi]])
    assert np.array_equal(ovs[2].range, [[0, 15]]) and np.array_equal(ovs[2].clip, [[0, np.inf]])
    assert all(o.interrogator == "pRFPlot" and o.mergeFunction == "pRFMergeParams"
               and o.function == "pRF" and o.data.shape == (1, 3) for o in ovs)
    assert list(ovs[0].keys())[:4] == ["name", "groupName", "function", "reconcileFunction"]


def test_loadroitseries_order_and_read_voxels(tmp_path):
    """A block's voxels come back sorted by x, then y, then z (getROICoordinates' unique rows);
    read_voxels gives loadTSeries' values for them, reading only those voxels."""
    order = D.loadroitseries_order([3, 1, 2, 1], [1, 2, 1, 1], [1, 1, 1, 2])
    assert list(order) == [3, 1, 2, 0] or list(order) == [1, 3, 2, 0]
    x = np.array([3, 1, 2, 1]); y = np.array([1, 2, 1, 1]); z = np.array([1, 1, 1, 2])
    srt = sorted(zip(x, y, z))
    assert [tuple(t) for t in zip(x[order], y[order], z[order])] == srt
    data = np.random.default_rng(0).normal(size=(4, 3, 2, 7)).astype(np.float32)
    path = str(tmp_path / "ts.nii")
    nifti.write_nifti(path, data, MatStruct(), "float32")
    got = D.read_voxels(path, [1, 4, 2], [3, 1, 2], [2, 1, 2])
    full, _ = nifti.read_nifti(path)
    want = np.stack([full[0, 2, 1], full[3, 0, 0], full[1, 1, 1]])
    assert got.dtype == np.float64 and np.array_equal(got, want)


def test_check_prf_params_and_crossval_warning(tmp_path, prf_session_dir, headless_ui):
    """checkPRFparams adds stimImageDiffTolerance 5; crossval is ignored with a warning that
    says why (only pRFv2's split runner reads it)."""
    p = MatStruct(pRFFit=MatStruct(rfType="gaussian"))
    assert D.check_prf_params(p).pRFFit.stimImageDiffTolerance == 5.0
    assert "stimImageDiffTolerance" not in p.pRFFit
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    params = quick_params(v, [1], crossval=True)
    job = D.prepare_prf(v, params, save=False, n_workers=1)
    assert job is not None
    assert any("crossval is ignored" in w and "pRFSplit" in w for w in headless_ui.warnings)


def test_voxel_restriction(tmp_path, prf_session_dir):
    """getVoxelRestriction: 'None' (every voxel, x fastest), 'ROI: <name>' (its voxels, sorted
    by x, y, z), computedVoxels dropped (then in linear order); no voxels -> nothing to do."""
    from mrpytools.roi.ops import new_roi
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    p = MatStruct(groupName="Raw", restrict="None")
    x, y, z = D.get_voxel_restriction(v, p, 1)
    assert x.size == 12 and list(x[:4]) == [1, 2, 3, 1] and list(y[:4]) == [1, 1, 1, 2]
    p.computedVoxels = np.empty((1, 1), dtype=object)
    p.computedVoxels[0, 0] = np.array([[1.0, 2.0, 12.0]])
    msgs = []
    x, y, z = D.get_voxel_restriction(v, p, 1, disp=msgs.append)
    assert x.size == 9 and "Dropping 3 voxels that have been already computed" in msgs[-1]
    lin = (x - 1) + 3 * (y - 1) + 6 * (z - 1) + 1
    assert list(lin) == [3, 4, 5, 6, 7, 8, 9, 10, 11]
    _add_roi(v, "half", [[2, 1, 1], [1, 1, 1], [3, 2, 2]])
    x, y, z = D.get_voxel_restriction(v, MatStruct(groupName="Raw", restrict="ROI: half"), 1)
    assert list(zip(x, y, z)) == [(1, 1, 1), (2, 1, 1), (3, 2, 2)]
    x, _, _ = D.get_voxel_restriction(v, MatStruct(groupName="Raw", restrict="ROI: nosuch"), 1)
    assert x.size == 0
    params = quick_params(v, [1])
    params.restrict = "ROI: nosuch"
    msgs.clear()
    assert D.prepare_prf(v, params, save=False, disp=msgs.append) is None
    assert "(pRF) No voxels to analyze with current restriction" in msgs


def _add_roi(v, name, coords):
    """A ROI in the scan's own coordinates (its xform the scan's)."""
    roi = MatStruct()
    roi.name = name
    roi.voxelSize = view_get(v, "scanVoxelSize", 1)
    roi.xform = view_get(v, "scanSform", 1)
    roi.coords = np.vstack([np.asarray(coords, dtype=float).T, np.ones((1, len(coords)))])
    roi.color = "yellow"
    view_set(v, "newROI", roi)


#: base voxel -> scan voxel of the synthetic bases below
_BASE_T = np.array([[2.0, 0, 0, -1.0], [0, 2.0, 0, 0.5], [0, 0, 1.0, 0.25], [0, 0, 0, 1.0]])


def add_restriction_bases(v):
    """A surface base of 40 vertices and a 5 x 4 flat base (and a volume base) on scan 1 of a
    synthetic session: inner and outer coordinates whose scan coordinates (base2scan) spread
    over the scan and a little beyond it, the outer ones up to 1.5 voxels away from the inner."""
    from mrpytools.core.validate import isbase
    dims = np.asarray(view_get(v, "scanDims", 1), dtype=float).ravel()[:3]
    sform = np.asarray(view_get(v, "scanSform", 1), dtype=float) @ _BASE_T
    pd = np.ones((8, 1))
    hdr = MatStruct(sform44=sform, qform44=sform.copy(), sform_code=1.0, qform_code=1.0,
                    pixdim=pd)
    rng = np.random.default_rng(5)
    to_base = np.linalg.inv(_BASE_T)

    def coords(n):
        s_in = rng.uniform(0.0, dims + 1.0, size=(n, 3))
        s_out = s_in + rng.uniform(-1.5, 1.5, size=(n, 3))
        back = [(to_base @ np.vstack([s.T, np.ones((1, n))]))[:3].T for s in (s_in, s_out)]
        return back[0], back[1]

    inner, outer = coords(40)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="in.off",
                   innerCoordsFileName="in.off", outerSurfaceFileName="out.off",
                   outerCoordsFileName="out.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner.reshape(1, 40, 1, 3, order="F"),
                   outerCoords=outer.reshape(1, 40, 1, 3, order="F"), innerVtcs=inner,
                   outerVtcs=outer, tris=np.zeros((0, 3)),
                   coords=inner.reshape(1, 40, 1, 3, order="F"),
                   dims=np.array([[30.0, 30.0, 30.0]]))
    surf = MatStruct(data=np.zeros((1, 40)), hdr=hdr, name="surf", permutationMatrix=np.eye(3),
                     coordMap=cm, type=2.0)
    fi, fo = coords(20)
    cm = MatStruct(path="/nonexistent", flatFileName="f.off", innerCoordsFileName="i.off",
                   outerCoordsFileName="o.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=fi.reshape(5, 4, 1, 3, order="F"),
                   outerCoords=fo.reshape(5, 4, 1, 3, order="F"),
                   coords=fi.reshape(5, 4, 1, 3, order="F"),
                   dims=np.array([[30.0, 30.0, 30.0]]))
    flat = MatStruct(data=np.zeros((5, 4)), hdr=hdr, name="flat", permutationMatrix=np.eye(3),
                     coordMap=cm, type=1.0)
    vol = MatStruct(data=np.zeros((4, 4, 4)), hdr=hdr, name="vol", permutationMatrix=np.eye(3),
                    type=0.0)
    for b in (vol, surf, flat):
        view_set(v, "newBase", isbase(b)[1])


def get_voxel_restriction_transcription(v, params, scan):
    """pRF.m's getVoxelRestriction, its 'Base: ' branch statement by statement (pRF.m:354-410):
    the bases (all of type 1 or 2 for 'ALL'), for each its coordinates at corticalDepth =
    0:0.1:1 -- a flat's reshape(baseCoords,prod(size(base.data)),3)' -- in scan coordinates
    (base2scan, round), mrSub2ind against scanDims (NaN outside), NaNs out, unique, ind2sub."""
    from mrpytools import mlab
    base_name = params.restrict[6:]
    if base_name == "ALL":
        base_nums = [i for i in range(1, int(view_get(v, "numBase")) + 1)
                     if view_get(v, "baseType", i) in (1, 2)]
    else:
        base_nums = [int(view_get(v, "baseNum", base_name))]
    scan_coords = np.zeros((4, 0))
    for base_num in base_nums:
        base = view_get(v, "base", base_num)
        if int(base.type) in (1, 2):
            for depth in mlab.mcolon(0, 0.1, 1).ravel():
                cm = base.coordMap
                if int(base.type) == 1:
                    bc = cm.innerCoords + depth * (cm.outerCoords - cm.innerCoords)
                    bc = np.reshape(bc, (int(np.prod(np.shape(base.data))), 3), order="F").T
                else:
                    bc = (cm.innerVtcs + depth * (cm.outerVtcs - cm.innerVtcs)).T
                bc = np.vstack([bc, np.ones((1, bc.shape[1]))])
                b2s = view_get(v, "base2scan", scan, params.groupName, base_num)
                scan_coords = np.hstack([scan_coords, mlab.mround(b2s @ bc)])
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan, params.groupName))[:3]]
    lin = []
    for x, y, z in scan_coords[:3].T:
        if 1 <= x <= dims[0] and 1 <= y <= dims[1] and 1 <= z <= dims[2]:
            lin.append((x - 1) + dims[0] * (y - 1) + dims[0] * dims[1] * (z - 1) + 1)
    lin = np.unique(np.array(lin))
    k = lin.astype(int) - 1
    return (k % dims[0] + 1.0, (k // dims[0]) % dims[1] + 1.0, k // (dims[0] * dims[1]) + 1.0)


def test_voxel_restriction_on_bases(tmp_path, monkeypatch):
    """getVoxelRestriction's 'Base: <name>' and 'Base: ALL' on a surface and a flat base: the
    voxels the bases cover at the cortical depths 0:0.1:1, as the transcription of pRF.m finds
    them (unique, in linear order); 'ALL' takes every flat and surface base (not the volume);
    a base that is not loaded -- MATLAB indexes the empty scanCoords and stops -- finds none,
    with MATLAB's message; computedVoxels are dropped after."""
    from _session_factory import make_session
    v = make_session(str(tmp_path / "b"), [np.zeros((6, 5, 4, 8), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    add_restriction_bases(v)
    found = {}
    for restrict in ("Base: surf", "Base: flat", "Base: ALL"):
        p = MatStruct(groupName="Raw", restrict=restrict)
        got = D.get_voxel_restriction(v, p, 1)
        want = get_voxel_restriction_transcription(v, p, 1)
        for g, w in zip(got, want):
            assert np.array_equal(g, w), restrict
        found[restrict] = set(zip(*got))
        assert 5 < len(found[restrict]) < 120, restrict
    assert found["Base: ALL"] == found["Base: surf"] | found["Base: flat"]
    # the depths between inner and outer add voxels that neither end reaches
    from mrpytools import mlab
    surf_num = view_get(v, "baseNum", "surf")
    surf = view_get(v, "base", surf_num)
    b2s = np.asarray(view_get(v, "base2scan", 1, "Raw", surf_num), dtype=float)
    ends = set()
    for vt in (surf.coordMap.innerVtcs, surf.coordMap.outerVtcs):
        sc = mlab.mround(b2s[:3, :3] @ vt.T + b2s[:3, 3:])
        ends |= {tuple(c) for c in sc.T if np.all((c >= 1) & (c <= [6, 5, 4]))}
    assert found["Base: surf"] > ends
    msgs = []
    x, _, _ = D.get_voxel_restriction(v, MatStruct(groupName="Raw", restrict="Base: nosuch"), 1,
                                      disp=msgs.append)
    assert x.size == 0 and msgs == ["(pRF) Could not find base to restrict to: Base: nosuch"]
    p = MatStruct(groupName="Raw", restrict="Base: flat")
    x, y, z = D.get_voxel_restriction(v, p, 1)
    lin = (x - 1) + 6 * (y - 1) + 30 * (z - 1) + 1
    p.computedVoxels = np.empty((1, 1), dtype=object)
    p.computedVoxels[0, 0] = lin[:3].reshape(1, -1)
    x2, _, _ = D.get_voxel_restriction(v, p, 1, disp=msgs.append)
    assert x2.size == x.size - 3 and msgs[-1] == ("(pRF) Dropping 3 voxels that have been "
                                                  "already computed")


# ----------------------------------------------------------------------------------------------
# the driver on the mini session
# ----------------------------------------------------------------------------------------------
def test_driver_on_mini_session(tmp_path, prf_session_dir):
    """pRF on 12 voxels of Raw scan 1 (one process): the analysis struct (MATLAB's fields,
    agreeing with the registration), the four overlays at the voxels, d (ver, linearCoords in
    loadROITSeries' order, params, stim, stimX/Y/T, concatInfo, paramsInfo, r, canonicalModel),
    saved into the mini session's Raw/pRFAnal/pRF.mat; the returned d with its r2."""
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins.registry import check_analysis_struct
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    params = quick_params(v, [1])
    d = D.pRF(v, params, n_workers=1)
    a = view_get(v, "analysis")
    assert check_analysis_struct(a) == []
    assert a.name == "pRF" and a.type == "pRFAnal" and a.guiFunction == "pRFGUI"
    assert list(d.keys()) == ["ver", "linearCoords", "params", "stim", "stimX", "stimY",
                              "stimT", "concatInfo", "paramsInfo", "r", "canonicalModel", "r2"]
    assert d.ver == 1.0 and d.params.shape == (3, 12) and d.r.shape == (12, 1)
    assert list(d.linearCoords.ravel()) == [1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12]
    assert d.concatInfo.isConcat is False and d.canonicalModel is not None
    assert len(d.stim) == 1 and d.stim[0].im.shape == (192, 108, 168)
    r2 = a.overlays[0].data[0, 0]
    assert r2.shape == (3, 2, 2)
    lin = d.linearCoords.ravel().astype(int) - 1
    vals = r2.ravel(order="F")[lin]
    # (a fit whose best scaling is negative has a constant model: scaleAndOffset clamps the
    # beta at 0, and r2 = corr^2 is NaN -- MATLAB's nelder-mead result too)
    assert np.isfinite(vals).sum() >= 6 and np.all((vals[np.isfinite(vals)] >= 0)
                                                    & (vals[np.isfinite(vals)] <= 1))
    assert np.array_equal(d.r2, r2, equal_nan=True)
    assert a.overlays[0].params[0, 0].scanNum == 1.0
    saved = loadmat(os.path.join(root, "Raw", "pRFAnal", "pRF.mat"))
    assert saved["pRF"].type == "pRFAnal" and saved["pRF"].d[0, 0].params.shape == (3, 12)


def test_pool_gives_the_same_numbers(tmp_path, prf_session_dir, monkeypatch):
    """The fits in 2 and 3 worker processes ('spawn', started once for the scan's three blocks
    of 5 voxels, three tasks a block) against one process: every overlay value, d's params, r
    and linearCoords equal, and the same messages (but the timings)."""
    monkeypatch.setattr(D, "BLOCK_SIZE", 5)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 2)
    results = []
    for nw in (1, 2, 3):
        v = make_mini_session(str(tmp_path / f"s{nw}"), prf_session_dir, scans=(1,))
        params = quick_params(v, [1])
        msgs = []
        mlr.disp = msgs.append
        d = D.pRF(v, params, n_workers=nw, save=False)
        del mlr.disp
        results.append((d, view_get(v, "analysis"), msgs))
        close_session()
    (d1, a1, m1) = results[0]

    def plain(m):
        return [s for s in m if "took" not in s and "processor" not in s and "%" not in s]
    for d2, a2, m2 in results[1:]:
        for f in ("params", "r", "linearCoords"):
            assert np.array_equal(d1[f], d2[f], equal_nan=True), f
        for o1, o2 in zip(a1.overlays, a2.overlays):
            assert np.array_equal(o1.data[0, 0], o2.data[0, 0], equal_nan=True), o1.name
        assert plain(m1) == plain(m2)
    assert multiprocessing.active_children() == []


def _temp_folders():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "mrpy_prf_*")))


def test_cancel_terminates_the_pool(tmp_path, prf_session_dir):
    """Cancel while the workers fit: the processes are terminated (none left), Cancelled raised,
    the job's temporary files removed; compute returns nothing to install."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    params = quick_params(v, [1])
    job = D.prepare_prf(v, params, save=False, n_workers=2)
    before = _temp_folders()
    state = {"children": 0}

    def cancelled():
        alive = len(multiprocessing.active_children())
        state["children"] = max(state["children"], alive)
        return alive > 0                              # (Cancel once the processes run)

    with pytest.raises(Cancelled):
        D.compute_prf(job, lambda f=None, t=None: None, cancelled)
    assert state["children"] >= 1
    assert multiprocessing.active_children() == []
    assert _temp_folders() <= before


def test_cancel_during_the_prefit_and_before_the_pool(tmp_path, prf_session_dir, monkeypatch):
    """Cancel while pRFFit's first call computes the prefit (its progress callback, every 256
    grid points, polls Cancel): the prefit stops at the next batch; Cancel just after it: no
    process is started."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    job = D.prepare_prf(v, quick_params(v, [1], quickPrefit=0.0), save=False, n_workers=2)
    calls = []

    def progress(fraction=None, text=None):
        calls.append(text)

    def cancelled():
        return any("prefit" in str(c) for c in calls)

    with pytest.raises(Cancelled):
        D.compute_prf(job, progress, cancelled)
    assert sum("prefit" in str(c) for c in calls) == 1      # (7623 grid points: 30 batches)
    # the quick prefit (one batch) ends, then Cancel: before the pool would start
    job = D.prepare_prf(v, quick_params(v, [1]), save=False, n_workers=2)
    calls.clear()

    def no_pool(*a, **k):
        raise AssertionError("the pool started after Cancel")
    monkeypatch.setattr(D, "FitPool", no_pool)
    with pytest.raises(Cancelled):
        D.compute_prf(job, progress, cancelled)
    assert calls and multiprocessing.active_children() == []


def test_dead_worker_is_an_error(tmp_path, prf_session_dir, monkeypatch):
    """A worker process that dies (killed, out of memory) ends the run with an error -- no hang
    --, the other processes terminated, the temporary files removed, nothing to install."""
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    job = D.prepare_prf(v, quick_params(v, [1]), save=False, n_workers=2)
    before = _temp_folders()
    killed = []

    def cancelled():
        if not killed:
            for p in multiprocessing.active_children():
                os.kill(p.pid, signal.SIGKILL)
                killed.append(p.pid)
                break
        return False

    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        D.compute_prf(job, lambda f=None, t=None: None, cancelled)
    assert killed and multiprocessing.active_children() == []
    assert _temp_folders() <= before


class _NoUI(HeadlessUI):
    """An interface every call of which fails the test: compute must not use mlr.ui (the call is
    also kept, in case the code that made it catches the error)."""

    used: list = []

    def _record(self, name, *args, **kwargs):
        self.used.append(name)
        raise AssertionError(f"compute called mlr.ui.{name}")


def test_compute_never_uses_the_ui(tmp_path, prf_session_dir, monkeypatch, headless_ui):
    """The constraint dialog (defaultConstraints off with 'levenberg-marquardt') is asked in
    prepare, on the GUI thread; compute -- every pRFFit call, the first one too, gets prepare's
    paramsInfo, and dispFit is forced off -- never calls mlr.ui (here an interface that fails
    the test), and the fits keep the constraints asked."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    params = quick_params(v, [1], algorithm="levenberg-marquardt", defaultConstraints=0.0,
                          dispFit=1.0)
    asked = []

    def dialog(title, info, defaults=None, **kw):
        asked.append(title)
        vals = {r[0]: r[1] for r in info}
        vals.update(minx=-2.0, maxx=2.0)
        return vals

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    job = D.prepare_prf(v, params, save=False, n_workers=1)
    assert asked == ["Set parameter constraints"]
    info = job.scans[0].params_info
    assert np.ravel(info.minParams)[0] == -2.0 and np.ravel(info.maxParams)[0] == 2.0
    assert any(m.startswith("(pRFFit) Parameter x [min:-2.000000 max:2.000000]")
               for m in headless_ui.messages)
    no_ui = _NoUI()
    no_ui.used = []
    previous = mlr.install_ui(no_ui)
    try:
        result = D.compute_prf(job, lambda f=None, t=None: None, lambda: False)
    finally:
        mlr.install_ui(previous)
    assert no_ui.used == []
    d = result.scans[1]["d"]
    assert d.canonicalModel is not None
    assert np.array_equal(d.paramsInfo.minParams, info.minParams)
    x = d.params[0][np.isfinite(d.params[0])]
    assert x.size and np.all((x >= -2.0) & (x <= 2.0))
    assert not any("Parameter x" in m for _, m in job.messages.items)   # (said in prepare only)


def test_worker_messages(tmp_path, monkeypatch):
    """In 2 worker processes: pRFFit's NaN message names the group (a worker's call has no view to
    ask: the driver passes it), and the scan-length warning every call gives (the stimulus here
    has 2 frames more than the scan) is said once."""
    stim = make_bar_stim()
    n = stim.im.shape[2]
    data = (100 + np.random.default_rng(1).normal(size=(3, 1, 1, n))).astype(np.float32)
    data[2, 0, 0, 5] = np.nan
    from _session_factory import make_session
    v = make_session(str(tmp_path / "syn"), [data], junk=0, tr=1.5, monkeypatch=monkeypatch)
    longer = stim.copy(deep=False)
    longer.im = np.concatenate([stim.im, np.zeros(stim.im.shape[:2] + (2,), np.float32)], axis=2)
    longer.t = (np.arange(n + 2) * 1.5 + 1 / 60).reshape(1, -1)
    monkeypatch.setattr(S, "get_stim", lambda *a, **k: [longer])
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    params = quick_params(v, [1], verbose=1.0, prefitOnly=1.0)
    msgs, warns = [], []
    mlr.disp, mlr.warn = msgs.append, warns.append
    D.pRF(v, params, n_workers=2, save=False)
    nan = [m for m in msgs if m.startswith("(pRFFit) Nan found in tSeries")]
    assert nan == ["(pRFFit) Nan found in tSeries for voxel [3 1 1] in scan Raw:1. "
                   "Abandoning fit"]
    length = [w for w in warns if w.startswith("(pRFFit) Data length of")]
    assert length == ["(pRFFit) Data length of %i for scan 1 (concatNum:1) does not match "
                      "stimfile length %i" % (n, n + 2)]


def test_read_only_window_refuses_the_analysis(tmp_path, prf_session_dir, headless_ui):
    """A window opened read-only (--read-only): pRF refuses before any dialog (the status bar
    says why), nothing is computed or written; prepare refuses too; justGetParams and
    save=False (which write nothing) run."""
    import types
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    headless_ui.window = types.SimpleNamespace(read_only=True)
    n_calls = len(headless_ui.calls)
    assert D.pRF(v) is None
    assert headless_ui.warnings[-1] == D.READ_ONLY_MESSAGE
    assert [c.name for c in headless_ui.calls[n_calls:]] == ["warn"]
    params = quick_params(v, [1])
    assert D.pRF(v, params) is None and D.prepare_prf(v, params) is None
    assert view_get(v, "analysisNames") in (None, [])
    assert not os.path.exists(os.path.join(root, "Raw", "pRFAnal"))
    assert D.pRF(v, justGetParams=1, defaultParams=1, scanList=[1]).pRFFit.rfType == "gaussian"
    d = D.pRF(v, params, n_workers=1, save=False)
    assert d is not None and not os.path.exists(os.path.join(root, "Raw", "pRFAnal"))


def test_elapsed_text_as_mlr_disp_elapsed_time():
    """mlrDispElapsedTime's text: the hours, minutes and seconds that are not 0, then the
    milliseconds, each floored."""
    assert D.elapsed_text(65.23) == "1 min 5 sec 230 ms"
    assert D.elapsed_text(0.5) == "500 ms"
    assert D.elapsed_text(3600) == "1 hours 0 ms"
    assert D.elapsed_text(3725.0019) == "1 hours 2 min 5 sec 1 ms"
    assert D.elapsed_text(59.9999) == "59 sec 999 ms"


def test_first_fit_concat_info_junk_frames(tmp_path, monkeypatch):
    """pRFFit's concatInfo of a scan that is no concatenation: its junkFrames are the analysed
    scan's (MATLAB's viewGet(v,'junkFrames') reads the view's current scan's: matlab=True)."""
    from _session_factory import make_session
    data = np.zeros((2, 1, 1, 10), np.float32)
    v = make_session(str(tmp_path / "j"), [data, data], junk=0, monkeypatch=monkeypatch)
    sp = view_get(v, "scanParams", 2, 1).copy(deep=False)
    sp.junkFrames = 3.0
    view_set(v, "scanParams", sp, 2, 1)
    view_set(v, "curScan", 1)
    assert int(np.ravel(D.first_fit_concat_info(v, 2, 1).junkFrames)[0]) == 3
    assert int(np.ravel(D.first_fit_concat_info(v, 2, 1, matlab=True).junkFrames)[0]) == 0


def test_continue_and_merge(tmp_path, prf_session_dir):
    """A first run on a ROI (saved), then 'continue' as pRFGUI sets it up -- the old params, a
    new restriction, mergeAnalysis and the voxels computed -- fits only the other voxels and
    saveAnalysis merges (pRFMergeParams): the file then holds every voxel once."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    params = quick_params(v, [1])
    params.restrict = "ROI: part"
    d1 = D.pRF(v, params, n_workers=1)
    assert d1.params.shape == (3, 4)
    a = view_get(v, "analysis")
    cont = a.params.copy(deep=False)
    cont.restrict = "None"
    cont.mergeAnalysis = True
    cont.computedVoxels = np.empty((1, 1), dtype=object)
    cont.computedVoxels[0, 0] = d1.linearCoords
    d2 = D.pRF(v, cont, n_workers=1)
    # MATLAB's d is the new analysis' (before saveAnalysis merged): the 8 other voxels
    assert d2.params.shape[1] == 8
    assert not set(d2.linearCoords.ravel()) & set(d1.linearCoords.ravel())
    # the view's analysis is the merged one (saveAnalysis' Merge replaces it)
    merged = view_get(v, "analysis")
    lin = merged.d[0, 0].linearCoords.ravel()
    assert sorted(lin) == list(range(1, 13))
    assert np.array_equal(lin[:8], d2.linearCoords.ravel())
    saved = loadmat(os.path.join(root, "Raw", "pRFAnal", "pRF.mat"))["pRF"]
    assert sorted(saved.d[0, 0].linearCoords.ravel()) == list(range(1, 13))
    r2 = saved.overlays[0].data[0, 0]
    merged_r2 = merged.overlays[0].data[0, 0]
    assert np.array_equal(r2, merged_r2, equal_nan=True)
    first_r2 = np.asarray(d1.r2).ravel(order="F")
    for i in d1.linearCoords.ravel().astype(int) - 1:    # the first run's voxels kept
        assert np.array_equal(r2.ravel(order="F")[i], first_r2[i], equal_nan=True)
    assert mlr.disp is not None


def test_merge_params_unit():
    """pRFMergeParams on its own: overlay cells (old values fill the new NaNs; a scan only the
    old one has comes over) and the analysis' d (new voxels first, then the old voxels the new
    run did not compute, in sorted order)."""
    old = np.full((2, 2, 1), np.nan)
    old[0, 0, 0] = 1.0
    old[1, 1, 0] = 2.0
    new = np.full((2, 2, 1), np.nan)
    new[1, 1, 0] = 5.0
    op = np.empty((1, 2), dtype=object)
    op[0, 0], op[0, 1] = MatStruct(scanNum=1.0), MatStruct(scanNum=2.0)
    npar = np.empty((1, 2), dtype=object)
    npar[0, 0], npar[0, 1] = MatStruct(scanNum=1.0), None
    od = np.empty((1, 2), dtype=object)
    od[0, 0], od[0, 1] = old, np.ones((2, 2, 1))
    nd = np.empty((1, 2), dtype=object)
    nd[0, 0], nd[0, 1] = new, None
    mp, md = MG.pRFMergeParams("Raw", op, npar, od, nd)
    assert md[0, 0][0, 0, 0] == 1.0 and md[0, 0][1, 1, 0] == 5.0
    assert mp[0, 1].scanNum == 2.0 and np.array_equal(md[0, 1], np.ones((2, 2, 1)))
    # the analysis' d
    dold = MatStruct(linearCoords=np.array([[5.0, 3.0, 9.0]]),
                     params=np.array([[50.0, 30.0, 90.0]]), r=np.array([[0.5], [0.3], [0.9]]))
    dnew = MatStruct(linearCoords=np.array([[3.0, 7.0]]), params=np.array([[31.0, 71.0]]),
                     r=np.array([[0.31], [0.71]]), stim=["new"])
    pold = MatStruct(scanNum=np.array([[1.0, 2.0]]), tseriesFile=np.array([["a", "b"]], object))
    pnew = MatStruct(scanNum=np.array([[1.0]]), tseriesFile=np.array([["a"]], object))
    od = np.empty((1, 2), dtype=object)
    od[0, 0], od[0, 1] = dold, MatStruct(linearCoords=np.array([[1.0]]))
    nd = np.empty((1, 1), dtype=object)
    nd[0, 0] = dnew
    mp, md = MG.pRFMergeParams("Raw", pold, pnew, od, nd)
    assert np.array_equal(mp.scanNum, [[1.0, 2.0]]) and list(mp.tseriesFile.ravel()) == ["a", "b"]
    m1 = md[0, 0]
    assert np.array_equal(m1.linearCoords, [[3.0, 7.0, 5.0, 9.0]])
    assert np.array_equal(m1.params, [[31.0, 71.0, 50.0, 90.0]])
    assert np.array_equal(m1.r.ravel(), [0.31, 0.71, 0.5, 0.9]) and m1.stim == ["new"]
    assert md[0, 1].linearCoords.ravel()[0] == 1.0


# ----------------------------------------------------------------------------------------------
# a synthetic session: parameter recovery through the whole driver
# ----------------------------------------------------------------------------------------------
def make_bar_stim(tr=1.5):
    """Bars 3 degrees wide sweeping right, up, left and down over a 21 x 21 grid of 1-degree
    pixels, with 6 blank frames after each sweep: a stim struct (x, y, t, im single)."""
    g = np.arange(-10.0, 11.0)
    x, y = np.meshgrid(g, g, indexing="ij")
    frames = []
    for axis, direction in ((0, 1), (1, 1), (0, -1), (1, -1)):
        for c in g[::direction]:
            coord = x if axis == 0 else y
            frames.append((np.abs(coord - c) <= 1.5).astype(np.float32))
        frames += [np.zeros_like(x, dtype=np.float32)] * 6
    im = np.stack(frames, axis=2)
    return MatStruct(x=x, y=y, t=(np.arange(im.shape[2]) * tr + 1 / 60).reshape(1, -1), im=im)


def test_synthetic_session_recovers_the_rf(tmp_path, monkeypatch):
    """A synthetic stimulus (bars sweeping in x and y on a 21 x 21 grid of 1-degree pixels) and
    voxels made from Gaussian RFs convolved with pRFFit's canonical HRF: pRF (nelder-mead after
    the prefit) recovers each RF's centre to within half a degree."""
    from mrpytools.analysis.prf.hrf import get_canonical_hrf
    stim = make_bar_stim()
    xs, ys = stim.x, stim.y
    centres = [(-3.0, 2.0, 1.5), (4.0, -1.0, 2.0)]
    tr = 1.5
    hrf_p = MatStruct(lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0, offset=0.0,
                      diffOfGamma=0.0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2,
                      exponent2=6.0, offset2=0.0)
    hrf = get_canonical_hrf(hrf_p, tr)
    n = stim.im.shape[2]
    series = []
    for cx, cy, sd in centres:
        rf = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sd ** 2))
        resp = np.tensordot(rf, stim.im.astype(float), axes=([0, 1], [0, 1]))
        resp = np.convolve(resp, np.ravel(hrf.hrf))[:n]
        series.append(100 + 2 * resp / resp.max())
    data = np.zeros((2, 1, 1, n), dtype=np.float32)
    data[0, 0, 0] = series[0]
    data[1, 0, 0] = series[1]
    from _session_factory import make_session
    v = make_session(str(tmp_path / "syn"), [data], junk=0, tr=tr, monkeypatch=monkeypatch)
    monkeypatch.setattr(S, "get_stim", lambda *a, **k: [stim])
    params = quick_params(v, [1], quickPrefit=0.0)
    d = D.pRF(v, params, n_workers=1, save=False)
    for k, (cx, cy, _sd) in enumerate(centres):
        i = list(d.linearCoords.ravel()).index(k + 1)
        assert abs(d.params[0, i] - cx) < 0.5 and abs(d.params[1, i] - cy) < 0.5, d.params[:, i]


def test_dialog_defaults_run_as_given(tmp_path, prf_session_dir):
    """pRFGUI's defaults passed on as they are -- the HRF rows contingent on diffOfGamma are []
    -- must fit (MATLAB's models copy the [] into p.canonical)."""
    from mrpytools.analysis.prf.gui import pRFGUI
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    params = pRFGUI(v=v, defaultParams=1, scanList=[1])
    params.pRFFit.quickPrefit = 1.0
    params.pRFFit.verbose = 0.0
    assert params.pRFFit.amplitudeRatio is None
    d = D.pRF(v, params, n_workers=1, save=False)
    assert d is not None and d.params.shape == (3, 12)


# ----------------------------------------------------------------------------------------------
# which model: 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m (the user's decision of 2026-12-02), and an
# analysis keeps the model its voxels were fitted with (continue, pRFPlot, merge)
# ----------------------------------------------------------------------------------------------
DOG = "gaussian-DoG-CSS"
DOG_NAMES = ["x", "y", "rfWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
             "exponent"]
DIVNORM_NAMES = ["x", "y", "centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
                 "actConst", "divConst"]


def dog_session(tmp_path, monkeypatch, n_vox=4):
    """A synthetic session (tmp_path) of ``n_vox`` voxels in a row, made from Gaussian RFs
    convolved with pRFFit's canonical HRF, the bar stimulus (make_bar_stim) as every scan's.
    Returns (view, warnings said, messages said): mlr.warn / mlr.disp recorded."""
    from _session_factory import make_session
    from mrpytools.analysis.prf.hrf import get_canonical_hrf
    stim = make_bar_stim()
    hrf = get_canonical_hrf(MatStruct(lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0,
                                      offset=0.0, diffOfGamma=0.0), 1.5)
    n = stim.im.shape[2]
    data = np.zeros((n_vox, 1, 1, n), dtype=np.float32)
    for k in range(n_vox):
        cx, cy = -4.0 + 2.5 * k, 3.0 - 2.0 * k
        rf = np.exp(-((stim.x - cx) ** 2 + (stim.y - cy) ** 2) / (2 * 1.5 ** 2))
        resp = np.tensordot(rf, stim.im.astype(float), axes=([0, 1], [0, 1]))
        resp = np.convolve(resp, np.ravel(hrf.hrf))[:n]
        data[k, 0, 0] = 100 + 2 * resp / resp.max()
    v = make_session(str(tmp_path / "dog"), [data], junk=0, tr=1.5, monkeypatch=monkeypatch)
    monkeypatch.setattr(S, "get_stim", lambda *a, **k: [stim])
    warns, said = [], []
    mlr.warn, mlr.disp = warns.append, said.append
    return v, warns, said


def _cell(values):
    c = np.empty((1, 1), dtype=object)
    c[0, 0] = values
    return c


def _continue_params(v, restrict="None"):
    """What pRFGUI's 'Continue existing analysis?' returns for the view's analysis."""
    a = view_get(v, "analysis")
    cont = a.params.copy(deep=False)
    cont.restrict = restrict
    cont.mergeAnalysis = True
    cont.computedVoxels = _cell(a.d[0, 0].linearCoords)
    return cont


def matlab_made_dog_css(v, monkeypatch, coords=((1, 1, 1), (2, 1, 1))):
    """An analysis as MATLAB's pRFv2 makes it with rfType 'gaussian-DoG-CSS': divNorm fits
    (its prfModel's catch-all; models.DOG_CSS_MODEL = 'pRF_divNorm' is that dispatch), on the
    ROI 'part', saved as Raw/pRFAnal/pRF.mat. Returns its d."""
    from mrpytools.analysis.prf import models as M
    _add_roi(v, "part", [list(c) for c in coords])
    params = quick_params(v, [1], rfType=DOG, prefitOnly=1.0)
    params.restrict = "ROI: part"
    monkeypatch.setattr(M, "DOG_CSS_MODEL", "pRF_divNorm")
    try:
        d = D.pRF(v, params, n_workers=1)
    finally:
        monkeypatch.setattr(M, "DOG_CSS_MODEL", "pRF_DoG_CSS")
    assert d.params.shape == (8, len(coords))
    assert [str(s) for s in d.paramsInfo.paramNames] == DIVNORM_NAMES
    return d


def _spy_spawn(monkeypatch):
    """Record each worker pool the driver starts (the processes' number): a list."""
    spawned = []
    real = D._spawn_executor

    def spawn(n, static_file):
        spawned.append(n)
        return real(n, static_file)

    monkeypatch.setattr(D, "_spawn_executor", spawn)
    return spawned


def test_dog_css_fits_its_own_model(tmp_path, monkeypatch):
    """pRF with 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m -- seven parameters, its paramsInfo, the
    overlays from its centre (polarAngle, eccentricity) and centre width (rfHalfWidth) -- and
    says models.DOG_CSS_WARNING once per run (with DOG_CSS_SAVE_NOTE when the run saves: MATLAB's
    pRFPlot and Continue cannot use the analysis), also with two worker processes -- one voxel a
    task, so that they start: said once, in prepare, never by a worker; the workers fit the
    model the job names (a module switch set in the GUI process does not reach them, the job's
    model does); matlab=True fits MATLAB's divNorm and says nothing."""
    from mrpytools.analysis.prf import models as M
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    params = quick_params(v, [1], rfType=DOG, prefitOnly=1.0)
    d = D.pRF(v, params, n_workers=1, save=False)
    assert d.params.shape == (7, 4) and [str(s) for s in d.paramsInfo.paramNames] == DOG_NAMES
    assert warns.count(M.DOG_CSS_WARNING % "(pRF)") == 1 and len(warns) == 1
    a = view_get(v, "analysis")
    r2, pa, ecc, hw = (np.asarray(o.data[0, 0]).ravel(order="F") for o in a.overlays)
    lin = d.linearCoords.ravel().astype(int) - 1
    np.testing.assert_allclose(hw[lin], d.params[2], rtol=0)
    np.testing.assert_allclose(ecc[lin], np.hypot(d.params[0], d.params[1]), rtol=1e-15)
    np.testing.assert_allclose(pa[lin], np.arctan2(d.params[1], d.params[0]), rtol=1e-15)
    assert np.all(r2[lin] > 0.5)
    assert d.canonicalModel is not None
    # a run that saves: the warning says what MATLAB cannot do with that analysis
    warns.clear()
    D.pRF(v, params, n_workers=1)
    assert warns == [M.DOG_CSS_WARNING % "(pRF)" + M.DOG_CSS_SAVE_NOTE]
    assert "MATLAB's pRFPlot and its Continue cannot use the analysis this run saves" in warns[0]
    warns.clear()
    d_m = D.pRF(v, params, n_workers=1, save=False, matlab=True)
    assert d_m.params.shape == (8, 4) and warns == []
    # two worker processes (one voxel a task: four tasks, so the processes start)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    spawned = _spy_spawn(monkeypatch)
    d_2 = D.pRF(v, params, n_workers=2, save=False)
    assert spawned == [2]
    assert warns == [M.DOG_CSS_WARNING % "(pRF)"]          # (prepare's; no worker's)
    np.testing.assert_array_equal(d_2.params, d.params)
    # ... the switch set here: the job's model (divNorm) is fitted there too
    monkeypatch.setattr(M, "DOG_CSS_MODEL", "pRF_divNorm")
    warns.clear()
    d_w = D.pRF(v, params, n_workers=2, save=False)
    assert spawned == [2, 2] and d_w.params.shape == (8, 4) and warns == []
    np.testing.assert_array_equal(d_w.params, d_m.params)


def test_workers_get_the_precision_and_the_power(tmp_path, monkeypatch):
    """The worker processes fit as the computing thread does under the GUI process' module
    switches -- the job gives them the choices as values: fit.MATLAB_LM_SINGLE (MATLAB's
    single-precision 'levenberg-marquardt') and models.DOG_CSS_LITERAL_POWER (pRF_DoG_CSS's power
    as its file writes it, NaN where MATLAB's is complex). Two workers (one voxel a task: the
    processes start) give one worker's numbers, and the switches change the numbers (else the
    comparison would prove nothing)."""
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    spawned = _spy_spawn(monkeypatch)

    def run(params, nw):
        d = D.pRF(v, params, n_workers=nw, save=False)
        return np.asarray(d.params), np.asarray(view_get(v, "analysis").overlays[0].data[0, 0])

    lm = quick_params(v, [1], algorithm="levenberg-marquardt")
    double, _ = run(lm, 1)
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    single1, r2_1 = run(lm, 1)
    single2, r2_2 = run(lm, 2)
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", False)
    assert spawned == [2]
    np.testing.assert_array_equal(single1, single2)
    np.testing.assert_array_equal(r2_1, r2_2)
    assert not np.array_equal(single1, double)
    # pRF_DoG_CSS with a difference-of-gammas HRF: the literal power's models are NaN.
    # (nelder-mead-bnd: 'levenberg-marquardt' stops on one of these voxels with lsqnonlin's
    # "Square root error in trdog/quad1d" -- MATLAB's too -- when a parameter sits exactly on a
    # bound: reported to the main session)
    dog = quick_params(v, [1], rfType=DOG, diffOfGamma=1.0, algorithm="nelder-mead-bnd")
    signed, r2_s = run(dog, 1)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", True)
    literal1, r2_l1 = run(dog, 1)
    literal2, r2_l2 = run(dog, 2)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", False)
    assert spawned == [2, 2]
    np.testing.assert_array_equal(literal1, literal2)
    np.testing.assert_array_equal(r2_l1, r2_l2)
    assert not np.array_equal(literal1, signed, equal_nan=True)
    lin = np.arange(4)
    assert np.all(r2_s.ravel()[lin] > 0.5) and not np.any(r2_l1.ravel()[lin] > 0.5)


def test_dog_css_lm_from_a_parameter_on_its_bound(tmp_path, monkeypatch):
    """'gaussian-DoG-CSS' with a difference-of-gammas HRF fitted with 'levenberg-marquardt': a
    voxel whose surroundWidth sits exactly on its bound 0 with a step pointing out of it reaches
    quad1d with b = 0 -- MATLAB's sign(0) stops lsqnonlin there ("Square root error in
    trdog/quad1d", the whole run with it: optim.MATLAB_QUAD1D / matlab=True); the port takes the
    reflected step, and every voxel is fitted."""
    from mrpytools.analysis.prf import optim as O
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    calls = []
    real = O._quad1d

    def spy(x, ss, delta, matlab=None):
        calls.append(float(ss @ x))
        return real(x, ss, delta, matlab)
    monkeypatch.setattr(O, "_quad1d", spy)
    lm = quick_params(v, [1], rfType=DOG, diffOfGamma=1.0, algorithm="levenberg-marquardt")
    d = D.pRF(v, lm, n_workers=1, save=False)
    r2 = np.asarray(view_get(v, "analysis").overlays[0].data[0, 0]).ravel()[np.arange(4)]
    assert 0.0 in calls                                    # (the b = 0 case was reached)
    assert np.all(np.isfinite(np.asarray(d.params))) and np.all(r2 > 0.5)
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    with pytest.raises(ArithmeticError, match="trdog/quad1d"):
        D.pRF(v, lm, n_workers=1, save=False)


def test_continue_a_matlab_made_dog_css_analysis(tmp_path, monkeypatch):
    """Continuing an analysis MATLAB made with 'gaussian-DoG-CSS' (divNorm fits) fits the new
    voxels with divNorm too -- saying why, without the pRF_DoG_CSS warning -- and the merge
    joins them: the file holds every voxel, all divNorm (eight parameters)."""
    from mrpytools.analysis.prf import models as M
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    d1 = matlab_made_dog_css(v, monkeypatch)
    warns.clear()
    d2 = D.pRF(v, _continue_params(v), n_workers=1)
    assert d2.params.shape == (8, 2) and [str(s) for s in d2.paramsInfo.paramNames] == DIVNORM_NAMES
    said = [w for w in warns if w.startswith("(pRF) Continuing analysis 'pRF'")]
    assert len(said) == 1 and "pRF_divNorm.m" in said[0] and "pRF_DoG_CSS.m" in said[0]
    assert "MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'" in said[0]
    assert M.DOG_CSS_WARNING % "(pRF)" not in warns
    merged = view_get(v, "analysis")
    assert merged.d[0, 0].params.shape == (8, 4)
    assert sorted(merged.d[0, 0].linearCoords.ravel()) == [1, 2, 3, 4]
    saved = loadmat(os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat"))["pRF"]
    assert saved.d[0, 0].params.shape == (8, 4)
    assert not set(d2.linearCoords.ravel()) & set(d1.linearCoords.ravel())
    # the analysis is found in its file when the view does not hold it
    view_set(v, "deleteAnalysis", view_get(v, "analysisNum", "pRF"))
    a = D.analysis_to_continue(v, _continue_params_of(saved), 1)
    assert a is not None and D.continue_models(a) == {1: "pRF_divNorm"}


def _continue_params_of(a):
    p = a.params.copy(deep=False)
    p.mergeAnalysis = True
    return p


def test_continue_refuses_another_rftypes_model(tmp_path, monkeypatch):
    """A continued analysis whose voxels hold another rfType's model than the settings can fit
    (a script's params) is refused before anything is computed, saying why; the file stays."""
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    params = quick_params(v, [1], prefitOnly=1.0)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    before = open(path, "rb").read()
    cont = _continue_params(v)
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.rfType = "gaussian-css"
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
    assert "pRF_gaussian.m (rfType 'gaussian')" in warns[0] and "pRF_css.m" in warns[0]
    assert open(path, "rb").read() == before


def test_prf_plot_computes_the_analysis_model(tmp_path, monkeypatch):
    """pRFPlot on an analysis MATLAB made with 'gaussian-DoG-CSS' computes its stored voxels'
    model with divNorm (what d.paramsInfo names), saying so once per analysis, and fits a voxel
    the analysis did not fit with divNorm too; on an analysis the port made it computes
    pRF_DoG_CSS (no message: the rfType's own)."""
    from mrpytools.analysis.prf import fit as F
    from mrpytools.plot import prfplot as P
    v, warns, said = dog_session(tmp_path, monkeypatch)
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    matlab_made_dog_css(v, monkeypatch)
    P._MODEL_SAID.clear()
    calls = []
    real = F.pRFFit

    def spy(*a, **k):
        calls.append(k.get("model"))
        return real(*a, **k)

    monkeypatch.setattr(F, "pRFFit", spy)
    said.clear()
    spec = P.prf_plot(v, 1, 1, 1, 1, 1, [], show=False)
    assert spec is not None and calls == ["pRF_divNorm"]
    note = [s for s in said if s.startswith("(pRFPlot) The voxels of analysis 'pRF'")]
    assert len(note) == 1 and "pRF_divNorm.m" in note[0]
    # the model trace is divNorm's for the voxel's eight parameters
    d = view_get(v, "d", 1)
    k = list(d.linearCoords.ravel()).index(1)
    m = real(v, 1, 1, 1, 1, stim=d.stim, getModelResponse=1, params=d.params[:, k],
             concatInfo=d.concatInfo, fitTypeParams=view_get(v, "analysis").params.pRFFit,
             paramsInfo=d.paramsInfo, model="pRF_divNorm", disp=lambda s: None)
    np.testing.assert_array_equal(spec.panels[0].traces[2].y, np.ravel(m.modelResponse))
    P.prf_plot(v, 1, 1, 2, 1, 1, [], show=False)
    assert len([s for s in said if s.startswith("(pRFPlot) The voxels")]) == 1
    # a voxel the analysis did not fit: fitted now with the analysis' model (its values go to
    # the overlays by overlayDataReplace, which -- as MATLAB's -- refuses a one-slice scan's 2-D
    # overlay: not checked here)
    calls.clear()
    assert P.prf_plot(v, 1, 1, 3, 1, 1, [], show=False) is None
    assert calls == ["pRF_divNorm"]
    # an analysis the port made: pRF_DoG_CSS, no message
    params = quick_params(v, [1], rfType=DOG, prefitOnly=1.0)
    params.saveName = "pRFdog"
    D.pRF(v, params, n_workers=1, save=False)
    calls.clear()
    said.clear()
    P.prf_plot(v, 1, 1, 1, 1, 1, [], show=False)
    assert calls == ["pRF_DoG_CSS"] and not [s for s in said if "were fitted with" in s]
    # what it named is a registered memo cache: closing the session empties it
    from mrpytools.core import memo
    assert memo.registered()["plot.prfplot.model_said"] is P._MODEL_SAID
    assert len(P._MODEL_SAID) == 1
    close_session()
    assert len(P._MODEL_SAID) == 0


def test_merge_refuses_two_models(tmp_path, monkeypatch):
    """saveAnalysis' Merge of a pRF_DoG_CSS analysis into a file holding MATLAB's divNorm fits of
    the same rfType: pRFMergeParams refuses (ModelMismatch, a filesave.MergeRefused) and
    saveAnalysis reports it as its other refusals -- the message, naming both models, said;
    None returned, nothing written, nothing raised; pRFMergeParams alone: two models refused,
    one model merged."""
    from mrpytools.edit.filesave import MergeRefused, save_analysis
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    matlab_made_dog_css(v, monkeypatch)
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    before = open(path, "rb").read()
    params = quick_params(v, [1], rfType=DOG, prefitOnly=1.0)
    d = D.pRF(v, params, n_workers=1, save=False)                    # (installed: 'pRF')
    assert d.params.shape == (7, 4)
    warns.clear()
    assert save_analysis(v, "pRF", method="Merge") is None
    assert len(warns) == 1
    text = warns[0]
    assert text.startswith("(pRFMergeParams) Not merged")
    assert "pRF_divNorm.m" in text and "pRF_DoG_CSS.m" in text and "file is unchanged" in text
    assert "MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'" in text
    assert open(path, "rb").read() == before
    assert view_get(v, "analysis").d[0, 0].params.shape == (7, 4)        # (kept in the view)
    assert issubclass(MG.ModelMismatch, MergeRefused)
    # pRFMergeParams on its own
    p_old = MatStruct(scanNum=np.array([[1.0]]), tseriesFile=np.array([["a"]], object),
                      pRFFit=MatStruct(rfType=DOG))
    d_dn = MatStruct(linearCoords=np.array([[1.0, 2.0]]), params=np.zeros((8, 2)),
                     paramsInfo=MatStruct(paramNames=np.array(DIVNORM_NAMES, object)[None]),
                     r=np.zeros((2, 1)))
    d_dog = MatStruct(linearCoords=np.array([[3.0]]), params=np.zeros((7, 1)),
                      paramsInfo=MatStruct(paramNames=np.array(DOG_NAMES, object)[None]),
                      r=np.zeros((1, 1)))
    with pytest.raises(MG.ModelMismatch):
        MG.pRFMergeParams("Raw", p_old, p_old, _cell(d_dn), _cell(d_dog))
    # (no paramsInfo: the parameter counts tell)
    with pytest.raises(MG.ModelMismatch):
        MG.pRFMergeParams("Raw", p_old, p_old, _cell(MatStruct(linearCoords=d_dn.linearCoords,
                                                               params=d_dn.params, r=d_dn.r)),
                          _cell(MatStruct(linearCoords=d_dog.linearCoords, params=d_dog.params,
                                          r=d_dog.r)))
    d_dn2 = d_dn.copy(deep=False)
    d_dn2.linearCoords = np.array([[3.0]])
    d_dn2.params = np.ones((8, 1))
    d_dn2.r = np.ones((1, 1))
    _mp, md = MG.pRFMergeParams("Raw", p_old, p_old, _cell(d_dn), _cell(d_dn2))
    assert md[0, 0].params.shape == (8, 3)
    # another rfType's model, on another scan: refused as well (one analysis, one model)
    p_g = MatStruct(scanNum=np.array([[2.0]]), tseriesFile=np.array([["b"]], object),
                    pRFFit=MatStruct(rfType="gaussian"))
    old2 = np.empty((1, 2), dtype=object)
    old2[0, 1] = MatStruct(linearCoords=np.array([[1.0]]), params=np.zeros((3, 1)),
                           r=np.zeros((1, 1)))
    with pytest.raises(MG.ModelMismatch, match="pRF_gaussian.m"):
        MG.pRFMergeParams("Raw", p_g, p_old, old2, _cell(d_dn))
    # every pair is compared: a scan that names neither its model nor its parameters does not
    # hide a difference between two others
    vague = MatStruct(linearCoords=np.array([[4.0]]), paramsInfo=MatStruct())
    three = np.empty((1, 3), dtype=object)
    three[0, 0], three[0, 1], three[0, 2] = vague, d_dn, d_dog
    assert MG.first_mismatch(MG.fits_of("x", p_old, three)) is not None


def _count_calls(monkeypatch, module, name):
    """Count the calls of ``module.name`` (still calling it): a list of 1s."""
    calls = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_continue_refuses_when_the_view_and_the_file_disagree(tmp_path, monkeypatch):
    """The view holds a pRF_DoG_CSS analysis 'pRF' that was not saved; its file holds MATLAB's
    divNorm fits. Continuing it in a run that saves -- whose Merge joins the file's analysis,
    not the view's -- is refused before anything is read, asked or computed, naming both; the
    file stays. Without saving (no merge) the view's analysis is continued, with its model.
    analysis_to_continue: the file's when the run saves, else the view's."""
    from mrpytools.plugins import pRFv2
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    pRFv2.register()
    matlab_made_dog_css(v, monkeypatch)                         # (file and view: divNorm)
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    before = open(path, "rb").read()
    params = quick_params(v, [1], rfType=DOG, prefitOnly=1.0)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1, save=False)                   # the view's 'pRF': DoG-CSS
    cont = _continue_params(v)
    assert D.continue_models(D.analysis_to_continue(v, cont, 1)) == {1: "pRF_divNorm"}
    assert D.continue_models(D.analysis_to_continue(v, cont, 1, save=False)) == \
        {1: "pRF_DoG_CSS"}
    stims = _count_calls(monkeypatch, S, "get_stim")
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(warns) == 1 and warns[0].startswith("(pRF) Analysis 'pRF' cannot be continued:")
    assert "pRF_DoG_CSS.m" in warns[0] and "pRF_divNorm.m" in warns[0]
    assert "the analysis in the view" in warns[0] and path in warns[0]
    assert "Nothing was computed" in warns[0]
    assert stims == [] and open(path, "rb").read() == before
    # no save, no merge: the view's analysis is continued
    warns.clear()
    d = D.pRF(v, cont, n_workers=1, save=False)
    assert d.params.shape == (7, 2) and open(path, "rb").read() == before


def test_continue_refuses_other_parameters(tmp_path, monkeypatch):
    """gaussian-hdr fitted without diffOfGamma (five parameters), continued with it switched on
    (eight): refused in prepare, before any voxel is fitted -- saveAnalysis' Merge would refuse
    afterwards (MATLAB's horzcat of 5 and 8 rows stops) --, the file unchanged; with the same
    settings it is continued and merged. An analysis whose scans already hold two parameter
    sets is refused before anything is read or asked."""
    from mrpytools.io import session as session_io
    from mrpytools.plugins import pRFv2
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    pRFv2.register()
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    params = quick_params(v, [1], rfType="gaussian-hdr", prefitOnly=1.0)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    before = open(path, "rb").read()
    cont = _continue_params(v)
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.diffOfGamma = 1.0
    pools = _count_calls(monkeypatch, D, "FitPool")
    warns.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
    assert "x y rfWidth timelag tau)" in warns[0]
    assert "x y rfWidth timelag tau amp2 timelag2 tau2)" in warns[0]
    assert pools == [] and open(path, "rb").read() == before
    d = D.pRF(v, _continue_params(v), n_workers=1)
    assert d.params.shape == (5, 2) and view_get(v, "analysis").d[0, 0].params.shape == (5, 4)
    # two parameter sets in one analysis (a second scan's d of eight rows): refused at once
    a = session_io.load_analysis_file(path)
    d1 = a.d[0, 0]
    d2 = d1.copy(deep=False)
    d2.params = np.zeros((8, np.asarray(d1.params).shape[1]))
    info = d1.paramsInfo.copy(deep=False)
    info.paramNames = np.array(["x", "y", "rfWidth", "timelag", "tau", "amp2", "timelag2",
                                "tau2"], dtype=object)[None]
    d2.paramsInfo = info
    two = np.empty((1, 2), dtype=object)
    two[0, 0], two[0, 1] = d1, d2
    a.d = two
    session_io.save_analysis_file(a, path)
    view_set(v, "deleteAnalysis", view_get(v, "analysisNum", "pRF"))
    stims = _count_calls(monkeypatch, S, "get_stim")
    warns.clear()
    assert D.pRF(v, _continue_params_of(a), n_workers=1) is None
    assert len(warns) == 1 and warns[0].startswith("(pRF) Analysis 'pRF' cannot be continued:")
    assert "scan 1: x y rfWidth timelag tau)" in warns[0] and "scan 2: x y rfWidth" in warns[0]
    assert stims == []


def test_install_reports_a_refused_merge(tmp_path, monkeypatch):
    """A merge pRFMergeParams refuses at install -- the file got another model's fits after
    prepare had checked it (another window's run) -- is said, saves nothing and raises nothing:
    the new analysis is installed in the view and d returned."""
    from mrpytools.io import session as session_io
    from mrpytools.plugins import pRFv2
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    pRFv2.register()
    matlab_made_dog_css(v, monkeypatch)
    job = D.prepare_prf(v, _continue_params(v), n_workers=1)
    assert job is not None and job.scans[0].model == "pRF_divNorm"
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    a = session_io.load_analysis_file(path)
    d0 = a.d[0, 0].copy(deep=False)
    d0.params = np.zeros((7, np.asarray(d0.params).shape[1]))
    info = d0.paramsInfo.copy(deep=False)
    info.paramNames = np.array(DOG_NAMES, dtype=object)[None]
    d0.paramsInfo = info
    a.d = _cell(d0)
    session_io.save_analysis_file(a, path)
    before = open(path, "rb").read()
    result = D.compute_prf(job, lambda f=None, t=None: None, lambda: False)
    warns.clear()
    d = D.install_prf(v, result)
    assert d is not None and d.params.shape == (8, 2)
    assert [w for w in warns if w.startswith("(pRFMergeParams) Not merged")]
    assert open(path, "rb").read() == before
    assert view_get(v, "analysis").d[0, 0].params.shape == (8, 2)
