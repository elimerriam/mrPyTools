"""analysis/prf/driver.py (pRF.m) and merge.py (pRFMergeParams.m): the driver on a mini session
cut from the 7T retinotopy session (a few voxels of Raw scans 1-2 with their stimfiles, built in
tmp_path: the real session is only read) and on synthetic sessions; the process pool against one
process, Cancel, continue + merge, the voxel restriction, the overlays; the worker processes'
number (core/cpus.py, the dialog's numWorkers), their BLAS threads, the next block read ahead."""

import glob
import multiprocessing
import os
import re
import shutil
import signal
import tempfile
import time

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.jobs import Cancelled, check_cancelled
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, loadmat

from _example_data import linked_stimfile

# (the scans' stimfiles: those the 7T session's mrSession.mat links them to -- make_mini_session)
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
    stims = {s: linked_stimfile(prf_session_dir, s, "Raw") for s in scans}
    for k, s in enumerate(scans, 1):
        src = os.path.join(prf_session_dir, "Raw", "TSeries", "Reg%02d.nii" % s)
        data, hdr = nifti.read_nifti(src, [list(box[0]), list(box[1]), list(box[2]), None],
                                     "single")
        h = MatStruct(pixdim=hdr.pixdim, xyzt_units=hdr.xyzt_units, qform44=hdr.qform44,
                      qform_code=hdr.qform_code, sform44=hdr.sform44, sform_code=hdr.sform_code)
        nifti.write_nifti(os.path.join(root, "Raw", "TSeries", "run%02d.nii" % k),
                          np.asarray(data, np.float32), h, "float32")
        shutil.copyfile(stims[s], os.path.join(root, "Etc", os.path.basename(stims[s])))
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    n = len(scans)
    gp.update(description=["scan%d" % s for s in scans], junkFrames=[0] * n,
              nFrames=[int(data.shape[3])] * n)
    warn = mlr.warn
    mlr.warn = lambda m: None
    try:
        # (no-GUI: mrReadme's question takes its default under whatever interface is installed)
        from mrpytools.core.ui import HeadlessUI, use_ui
        with use_ui(HeadlessUI()):
            mr_init(sp, gp, home_dir=root)
    finally:
        mlr.warn = warn
    open_session(root)
    v = new_view()
    for k, s in enumerate(scans, 1):
        view_set(v, "stimFileName", os.path.basename(stims[s]), k)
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


def test_check_prf_params_and_crossval_on_a_single_scan(tmp_path, prf_session_dir, headless_ui):
    """checkPRFparams adds stimImageDiffTolerance 5; crossval -- the cross-validated mode since
    2026-12-16 (MATLAB's pRF ignores the box) -- on a scan that is not a concatenation of runs is
    refused before anything is computed, saying why (tests/test_prf_cv_app.py has the mode)."""
    p = MatStruct(pRFFit=MatStruct(rfType="gaussian"))
    assert D.check_prf_params(p).pRFFit.stimImageDiffTolerance == 5.0
    assert "stimImageDiffTolerance" not in p.pRFFit
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    params = quick_params(v, [1], crossval=True)
    assert D.prepare_prf(v, params, save=False, n_workers=1) is None
    assert headless_ui.warnings[-1] == (
        "(pRF) crossval: scan Raw:1 is not a concatenation of runs -- the cross-validation holds "
        "out whole runs of a concatenation (Analysis > Concatenate Time Series). Nothing was "
        "computed.")
    assert not any("crossval is ignored" in w for w in headless_ui.warnings)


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
                              "stimT", "concatInfo", "paramsInfo", "r", "canonicalModel",
                              "mrpytoolsProvenance", "r2"]
    assert d.ver == 1.0 and d.params.shape == (3, 12) and d.r.shape == (12, 1)
    assert list(d.linearCoords.ravel()) == [1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12]
    assert d.concatInfo.isConcat is False and d.canonicalModel is not None
    assert len(d.stim) == 1 and d.stim[0].im.shape == (192, 108, 168)
    r2 = a.overlays[0].data[0, 0]
    assert r2.shape == (3, 2, 2)
    lin = d.linearCoords.ravel().astype(int) - 1
    vals = r2.ravel(order="F")[lin]
    # (11 of these 12 voxels' fits -- the default, unbounded nelder-mead -- end 100-260 deg off
    # the screen, as MATLAB's do (HANDOFF, session 12 part 7): there the model is ~1e-14, and
    # whether scaleAndOffset's pinv keeps it -- r2 finite -- or drops it -- a constant model,
    # r2 = corr^2 NaN -- is decided by rounding (a perturbation of 1e-9 of the series moves the
    # count of finite r2 between 7 and 10; the lean objective, 2026-12-03, moved one). So: every
    # r2 finite and within [0, 1], or NaN at a fit far off the screen (test_prf_reference.py's
    # _far rule, > 30 deg); every fit has parameters.)
    p = np.asarray(d.params, dtype=float)
    far = np.hypot(p[0], p[1]) > 30.0
    fin = np.isfinite(vals)
    assert np.all(np.isfinite(p))
    assert np.all(fin | far), (vals, np.hypot(p[0], p[1]))
    assert np.all((vals[fin] >= 0) & (vals[fin] <= 1))
    assert np.array_equal(d.r2, r2, equal_nan=True)
    assert a.overlays[0].params[0, 0].scanNum == 1.0
    saved = loadmat(os.path.join(root, "Raw", "pRFAnal", "pRF.mat"))
    assert saved["pRF"].type == "pRFAnal" and saved["pRF"].d[0, 0].params.shape == (3, 12)


def test_pool_gives_the_same_numbers(tmp_path, prf_session_dir, monkeypatch):
    """The fits in 2 and 3 worker processes ('spawn', started once for the scan's three blocks
    of 5 voxels, three tasks a block, the next block queued before a block is collected)
    against one process: every overlay value, d's params, r and linearCoords equal, and the
    same messages in the same places (the timings and the process counts normalized:
    _timeless)."""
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
    for d2, a2, m2 in results[1:]:
        for f in ("params", "r", "linearCoords"):
            assert np.array_equal(d1[f], d2[f], equal_nan=True), f
        for o1, o2 in zip(a1.overlays, a2.overlays):
            assert np.array_equal(o1.data[0, 0], o2.data[0, 0], equal_nan=True), o1.name
        assert _timeless(m1) == _timeless(m2)
    assert sum("<t>" in s for s in _timeless(m1)) == 6       # (3 blocks' took, 2 '% done', total)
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


def test_second_run_merges_without_the_plugin(tmp_path, monkeypatch, headless_ui):
    """A script that runs pRF twice with the same saveName and never loads the pRFv2 plugin
    (2026-12-08, found by tutorial 7): the first run's install registers the analysis' merge
    function, which nothing had registered (driver.ensure_merge_function, the plugin's own
    reference), and saves; the second, on other voxels, finds the file and merges into it -- as
    in the window, where the plugin registered pRFMergeParams, and in MATLAB, where it is on the
    path -- instead of stopping after its computation with "(saveAnalysis) Merge function
    pRFMergeParams is not available, so the old and new analyses cannot be merged. Save analysis
    aborted.": the file holds both runs' voxels, their fits as each run made them. A function
    registered under the name already is kept."""
    from mrpytools.plugins import pRFv2, registry
    registry.FUNCTIONS.pop(D.MERGE_FUNCTION, None)     # (conftest restores the registry after)
    assert not registry.has_function(D.MERGE_FUNCTION)
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    _add_roi(v, "first", [[1, 1, 1], [2, 1, 1]])
    _add_roi(v, "second", [[3, 1, 1], [4, 1, 1]])
    runs = []
    for roi in ("first", "second"):
        params = quick_params(v, [1])
        params.restrict = "ROI: " + roi
        runs.append(D.pRF(v, params, n_workers=1))
        assert registry.has_function(D.MERGE_FUNCTION)
        assert registry.FUNCTIONS.ref(D.MERGE_FUNCTION) == D.MERGE_FUNCTION_REF
    assert not [w for w in warns if "Merge function" in w or "aborted" in w], warns
    path = os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat")
    saved = loadmat(path)["pRF"].d[0, 0]
    lin = np.ravel(saved.linearCoords)
    assert sorted(lin) == [1.0, 2.0, 3.0, 4.0]
    for d in runs:
        for k, voxel in enumerate(np.ravel(d.linearCoords)):
            j = list(lin).index(voxel)
            np.testing.assert_array_equal(np.asarray(saved.params)[:, j], d.params[:, k])
    # the plugin's registration is the same function; one registered under the name is kept
    pRFv2.register()
    assert registry.FUNCTIONS.ref(D.MERGE_FUNCTION) == D.MERGE_FUNCTION_REF
    mine = lambda *a: a                                 # noqa: E731
    registry.register_function(D.MERGE_FUNCTION, mine, replace=True)
    assert D.ensure_merge_function() is False and registry.FUNCTIONS.ref(D.MERGE_FUNCTION) is mine
    registry.FUNCTIONS.pop(D.MERGE_FUNCTION)
    assert D.ensure_merge_function() is True and D.ensure_merge_function() is False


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
    # (the reader's struct by default: x / y at the pixel centres, which it says -- what a
    # continued analysis' d.stim tells the driver: signature.Continuation.grid)
    stim[S.COORDINATES_FIELD] = S.PIXEL_CENTRES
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
    real = P._spawn_executor

    def spawn(n, static_file, *a, **k):
        spawned.append(n)
        return real(n, static_file, *a, **k)

    monkeypatch.setattr(P, "_spawn_executor", spawn)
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
    comparison would prove nothing). (Here the values equal the switches, which the scan's
    snapshot carries as well: that the values themselves reach every fit -- also where the
    switches say otherwise -- is test_prf_pool.py's test_explicit_choices_reach_every_fit.)"""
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


def test_quad1d_switch_reaches_the_worker_processes(tmp_path, monkeypatch):
    """optim.MATLAB_QUAD1D set alone (without matlab=True) is a module switch of this process: the
    scan's static data (pool.FitStatic) carry its value to the worker processes, which set it for
    themselves, so that the 'gaussian-DoG-CSS' levenberg-marquardt fit reaching quad1d's sign(0)
    case (test_dog_css_lm_from_a_parameter_on_its_bound) stops with MATLAB's error in two worker
    processes (one voxel a task: they start) as in one -- before 2026-12-15 the processes, which
    import optim afresh, took the port's reflected step and fitted every voxel. With the switch
    off both fit every voxel, with the same numbers."""
    from mrpytools.analysis.prf import optim as O
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    spawned = _spy_spawn(monkeypatch)
    lm = quick_params(v, [1], rfType=DOG, diffOfGamma=1.0, algorithm="levenberg-marquardt")
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    for nw in (1, 2):
        with pytest.raises(ArithmeticError, match="trdog/quad1d"):
            D.pRF(v, lm, n_workers=nw, save=False)
    assert spawned == [2] and multiprocessing.active_children() == []
    monkeypatch.setattr(O, "MATLAB_QUAD1D", False)
    one, two = (D.pRF(v, lm, n_workers=nw, save=False) for nw in (1, 2))
    assert spawned == [2, 2]
    assert np.all(np.isfinite(np.asarray(one.params)))
    np.testing.assert_array_equal(one.params, two.params)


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


# ----------------------------------------------------------------------------------------------
# the worker processes: how many (this computer's cores, the dialog's numWorkers), their BLAS
# threads, and the next block queued before a block is collected (no wait at each block's end)
# ----------------------------------------------------------------------------------------------
def test_cpu_info(monkeypatch):
    """core/cpus.py: the text ('16 cores (12 performance, 4 efficiency)', '4 cores', '1 core',
    '4 cores usable of 8'); this computer's info found once; nothing found -- every way failing
    -- is 1 usable core and None, never an error; on macOS the two kinds of core come from
    sysctl (its command when ctypes fails), elsewhere they are not asked; on Linux the cgroup's
    CPU quota caps the usable cores (test_cgroup_cpu_quota). The platform is replaced where
    core/cpus.py reads it (cpus._platform), never in sys."""
    import sys
    from mrpytools.core import cpus
    C = cpus.CpuInfo
    assert C(16, 16, 12, 4).text == "16 cores (12 performance, 4 efficiency)"
    assert C(4, 4).text == "4 cores" and C(1, 1).text == "1 core" and C(2).text == "2 cores"
    assert C(4, 8).text == "4 cores usable of 8"
    assert C(8, 8, 8, None).text == "8 cores"             # (one kind of core named: no split)
    platform = sys.platform
    assert cpus._platform() == platform
    cpus.cpu_info.cache_clear()
    try:
        info = cpus.cpu_info()
        assert info.usable >= 1 and cpus.cpu_info() is info
        assert info.usable == cpus.usable_cpus()

        def fail(*a, **k):
            raise OSError("not here")
        monkeypatch.setattr(os, "process_cpu_count", fail, raising=False)
        monkeypatch.setattr(os, "sched_getaffinity", fail, raising=False)
        monkeypatch.setattr(os, "cpu_count", fail)
        monkeypatch.setattr(cpus, "_platform", lambda: "darwin")
        monkeypatch.setattr(cpus, "_sysctl_ctypes", fail)
        monkeypatch.setattr(cpus, "_sysctl_command", fail)
        cpus.cpu_info.cache_clear()
        assert cpus.cpu_info() == C(1, None, None, None)
        assert sys.platform == platform                     # (sys itself untouched)
        values = {"hw.perflevel0.physicalcpu": 12, "hw.perflevel1.physicalcpu": 4}
        monkeypatch.setattr(cpus, "_sysctl_command", values.get)
        monkeypatch.setattr(os, "cpu_count", lambda: 16)
        monkeypatch.setattr(os, "process_cpu_count", lambda: 16, raising=False)
        cpus.cpu_info.cache_clear()
        assert cpus.cpu_info().text == "16 cores (12 performance, 4 efficiency)"
        monkeypatch.setattr(cpus, "_platform", lambda: "linux")      # (sysctl not asked)
        monkeypatch.setattr(cpus, "_cgroup_cpu_limit", lambda: None)
        cpus.cpu_info.cache_clear()
        assert cpus.cpu_info() == C(16, 16, None, None)
        monkeypatch.setattr(cpus, "_cgroup_cpu_limit", lambda: 3)     # (a container's limit)
        cpus.cpu_info.cache_clear()
        assert cpus.cpu_info() == C(3, 16, None, None)
        assert cpus.cpu_info().text == "3 cores usable of 16"
        monkeypatch.setattr(cpus, "_cgroup_cpu_limit", fail)          # (never raises)
        assert cpus.usable_cpus() == 16
    finally:
        cpus.cpu_info.cache_clear()


def test_cgroup_cpu_quota(tmp_path, monkeypatch):
    """Linux: the usable cores at most the cgroup's CPU quota, rounded up -- cgroup v2's
    cpu.max ('quota period'; 'max': none) of this process' cgroup (/proc/self/cgroup) and of
    its parents, cgroup v1's cpu.cfs_quota_us / cpu.cfs_period_us (-1: none) of the cpu
    controller's, also at the file system's root (what a container sees of its own) -- the
    smallest; nothing there, a malformed file, no /proc, another system: no limit, never an
    error (a cgroup tree made in tmp_path)."""
    from mrpytools.core import cpus
    root = tmp_path / "cgroup"
    proc = tmp_path / "self_cgroup"
    monkeypatch.setattr(cpus, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(cpus, "_PROC_CGROUP", str(proc))
    monkeypatch.setattr(cpus, "_platform", lambda: "linux")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8, raising=False)

    def write(rel, text):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    assert cpus._cgroup_cpu_limit() is None and cpus.usable_cpus() == 8     # (nothing there)
    proc.write_text("0::/user.slice/job\n")
    write("cpu.max", "max 100000\n")
    write("user.slice/job/cpu.max", "max 100000\n")
    assert cpus._cgroup_cpu_limit() is None and cpus.usable_cpus() == 8
    write("user.slice/job/cpu.max", "250000 100000\n")                     # 2.5 CPUs: 3
    assert cpus._cgroup_cpu_limit() == 3 and cpus.usable_cpus() == 3
    write("user.slice/cpu.max", "150000 100000\n")                          # a parent's 1.5: 2
    assert cpus._cgroup_cpu_limit() == 2
    write("user.slice/cpu.max", "20000 100000\n")                           # 0.2: at least 1
    assert cpus.usable_cpus() == 1
    write("user.slice/cpu.max", "garbage")
    assert cpus._cgroup_cpu_limit() == 3                                     # (none from it)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2, raising=False)
    assert cpus.usable_cpus() == 2                                           # (fewer: kept)
    shutil.rmtree(root)
    proc.write_text("12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n")
    write("cpu,cpuacct/cpu.cfs_quota_us", "-1\n")
    write("cpu,cpuacct/cpu.cfs_period_us", "100000\n")
    assert cpus._cgroup_cpu_limit() is None
    write("cpu,cpuacct/cpu.cfs_quota_us", "400000\n")
    assert cpus._cgroup_cpu_limit() == 4
    write("cpu/docker/abc/cpu.cfs_quota_us", "100000\n")
    write("cpu/docker/abc/cpu.cfs_period_us", "50000\n")
    assert cpus._cgroup_cpu_limit() == 2
    proc.unlink()                                                            # (the roots alone)
    assert cpus._cgroup_cpu_limit() == 4
    monkeypatch.setattr(cpus, "_platform", lambda: "darwin")
    assert cpus._cgroup_cpu_limit() is None


def test_worker_count(monkeypatch):
    """The workers: pRF's n_workers, else the params' numWorkers (a positive number), else the
    preference pRFNumWorkers (a positive number, rounded), else every usable core -- no cap (the
    old 8 is gone); said as '(pRF) This computer has ...; fitting with up to N processes' (a
    scan starts at most one per task of its first block), '... with 1 process' for one."""
    from mrpytools.core import cpus
    from mrpytools.core.prefs import set_pref
    monkeypatch.setattr(cpus, "cpu_info", lambda: cpus.CpuInfo(16, 16, 12, 4))
    assert D.default_workers() == 16 and not hasattr(D, "MAX_WORKERS")
    for pref, want in ((3.0, 3), ("5", 5), (2.6, 3), (np.array([[7.0]]), 7), (0.0, 16),
                       (-2.0, 16), (np.nan, 16), ("many", 16), (np.zeros((0, 0)), 16)):
        set_pref("pRFNumWorkers", pref)
        assert D.default_workers() == want, pref
    set_pref("pRFNumWorkers", 6.0)
    p = MatStruct(numWorkers=2.0)
    assert D._worker_count(p) == 2 and D._worker_count(p, 4) == 4 and D._worker_count(p, 0) == 1
    assert D._worker_count(MatStruct()) == 6 and D._worker_count(MatStruct(numWorkers=0.0)) == 6
    assert D._workers_text(16) == ("(pRF) This computer has 16 cores (12 performance, 4 "
                                   "efficiency); fitting with up to 16 processes")
    assert D._workers_text(2).endswith("; fitting with up to 2 processes")
    assert D._workers_text(1).endswith("; fitting with 1 process")


def grid_session(tmp_path, monkeypatch, dims=(3, 2, 2), nan_voxels=(), n_scans=1):
    """A synthetic session (tmp_path) of ``dims`` voxels, each made from a Gaussian RF (their
    centres along a line) convolved with pRFFit's canonical HRF, with a little noise; the voxels
    ``nan_voxels`` (1-based x, y, z) hold a NaN in one frame (their fits fail); the bar stimulus
    (make_bar_stim) is every scan's. Returns (view, messages said, warnings): mlr.disp and
    mlr.warn recorded."""
    from _session_factory import make_session
    from mrpytools.analysis.prf.hrf import get_canonical_hrf
    stim = make_bar_stim()
    hrf = get_canonical_hrf(MatStruct(lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0,
                                      offset=0.0, diffOfGamma=0.0), 1.5)
    n = stim.im.shape[2]
    data = np.zeros(tuple(dims) + (n,), dtype=np.float32)
    rng = np.random.default_rng(3)
    for k, (z, y, x) in enumerate(np.ndindex(dims[2], dims[1], dims[0])):
        cx, cy = -6.0 + 1.1 * k, 5.0 - 0.9 * k
        rf = np.exp(-((stim.x - cx) ** 2 + (stim.y - cy) ** 2) / (2 * 1.5 ** 2))
        resp = np.tensordot(rf, stim.im.astype(float), axes=([0, 1], [0, 1]))
        resp = np.convolve(resp, np.ravel(hrf.hrf))[:n]
        data[x, y, z] = 100 + 2 * resp / resp.max() + rng.normal(0, 0.05, n)
    for x, y, z in nan_voxels:
        data[x - 1, y - 1, z - 1, 5] = np.nan
    v = make_session(str(tmp_path / "grid"), [data] * n_scans, junk=0, tr=1.5,
                     monkeypatch=monkeypatch)
    monkeypatch.setattr(S, "get_stim", lambda *a, **k: [stim])
    said, warns = [], []
    mlr.disp, mlr.warn = said.append, warns.append
    return v, said, warns


def _row_names(params):
    from mrpytools import mlab
    return [D._row_name(r) for r in mlab.as_cell_items(params.paramInfo)]


def test_num_workers_sets_the_processes_and_is_not_kept(tmp_path, monkeypatch):
    """The dialog's numWorkers (mrPyTools' own top-level row) is the number of processes --
    pRF's n_workers wins over it; without it the preference pRFNumWorkers --, said once per run
    (two scans here) just before MATLAB's first '(pRF) Scan ... running on %i processor(s)';
    the analysis -- the view's and pRF.mat's -- keeps neither the field nor its paramInfo row:
    MATLAB's params as they were (MATLAB's pRF and pRFPlot read them as their own)."""
    from mrpytools.core import cpus
    from mrpytools.core.prefs import set_pref
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    monkeypatch.setattr(cpus, "cpu_info", lambda: cpus.CpuInfo(4, 4))
    monkeypatch.setattr(D, "CHUNK_VOXELS", 3)
    v, said, _warns = grid_session(tmp_path, monkeypatch, n_scans=2)
    params = quick_params(v, [1, 2], prefitOnly=1.0)
    assert params.numWorkers == 4.0 and _row_names(params)[-1] == "numWorkers"
    params.numWorkers = 2.0
    spawned = _spy_spawn(monkeypatch)
    D.pRF(v, params)
    assert spawned == [2, 2]
    lines = [s for s in said if s.startswith("(pRF) This computer") or "processor(s)" in s]
    assert lines == ["(pRF) This computer has 4 cores; fitting with up to 2 processes",
                     "(pRF) Scan Raw:1 (restrict None) running on 2 processor(s)",
                     "(pRF) Scan Raw:2 (restrict None) running on 2 processor(s)"]
    k = said.index(lines[0])
    assert said[k + 1] == "=" * 60 and said[k + 2] == lines[1]
    saved = loadmat(os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", "pRF.mat"))["pRF"]
    for p in (view_get(v, "analysis").params, saved.params):
        assert "numWorkers" not in p
        assert _row_names(p) == ["groupName", "saveName", "restrict"]
        assert list(p.keys())[:6] == ["groupName", "saveName", "restrict", "paramInfo",
                                      "scanNum", "pRFFit"]
    assert params.numWorkers == 2.0 and _row_names(params)[-1] == "numWorkers"  # (untouched)
    # n_workers wins over numWorkers; neither: the preference; prepare's params lack the field
    assert D.prepare_prf(v, params, save=False, n_workers=3).n_workers == 3
    job = D.prepare_prf(v, params, save=False)
    assert job.n_workers == 2 and "numWorkers" not in job.params
    assert _row_names(job.params) == ["groupName", "saveName", "restrict"]
    set_pref("pRFNumWorkers", 3.0)
    params.rmfield("numWorkers")
    assert D.prepare_prf(v, params, save=False).n_workers == 3
    # 'up to': a scan starts at most one process per task of its first block (two here);
    # MATLAB's line keeps the number asked for
    monkeypatch.setattr(D, "CHUNK_VOXELS", 6)
    spawned.clear()
    said.clear()
    D.pRF(v, params, n_workers=3, save=False)
    assert spawned == [2, 2]
    assert [s for s in said if s.startswith("(pRF) This computer") or "processor(s)" in s] == [
        "(pRF) This computer has 4 cores; fitting with up to 3 processes",
        "(pRF) Scan Raw:1 (restrict None) running on 3 processor(s)",
        "(pRF) Scan Raw:2 (restrict None) running on 3 processor(s)"]


def _scan_pool_input(tmp_path, monkeypatch):
    """What FitPool gets for the grid session's scan (12 voxels, one voxel a task, prefit only)
    in a one-process driver run: ``(static, tasks)``."""
    v, _said, _warns = grid_session(tmp_path, monkeypatch)
    got = {"tasks": []}
    real_init, real_submit = D.FitPool.__init__, D.FitPool.submit

    def init(self, static, *a, **k):
        got["static"] = static
        real_init(self, static, *a, **k)

    def submit(self, tasks, **k):
        got["tasks"] += list(tasks)
        return real_submit(self, tasks, **k)

    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    monkeypatch.setattr(D.FitPool, "__init__", init)
    monkeypatch.setattr(D.FitPool, "submit", submit)
    try:
        D.pRF(v, quick_params(v, [1], prefitOnly=1.0), n_workers=1, save=False)
    finally:
        monkeypatch.setattr(D.FitPool, "__init__", real_init)
        monkeypatch.setattr(D.FitPool, "submit", real_submit)
    assert len(got["tasks"]) == 12
    return got["static"], got["tasks"]


def _assert_same_fits(a, b):
    """Two lists of pool.fit_task results (per task: the voxels' VoxelFits, the messages)
    equal."""
    assert len(a) == len(b)
    for (ra, ma), (rb, mb) in zip(a, b):
        assert ma == mb and len(ra) == len(rb)
        for x, y in zip(ra, rb):
            assert (x is None) == (y is None)
            for u, w in zip(x or (), y or ()):
                assert (u is None) == (w is None)
                if u is not None:
                    np.testing.assert_array_equal(u, w)


def test_workers_blas_threads(tmp_path, monkeypatch):
    """FitPool's processes set BLAS_THREAD_VARIABLES to blas_threads themselves -- core/cpus.py
    worker_start, their initializer, before numpy is imported there: numpy had not been loaded
    when it began (cpus.worker_state, run through the executor) -- 1 by default (the processes
    are the parallelism), 2 when asked, and with 0 the variables as the processes inherit them
    from this one; this process' environment is never touched: not while the processes start
    (each start seen by a spy), not while they fit, not afterwards. The fits as one process'."""
    from multiprocessing import context as mp_context
    from mrpytools.core import cpus
    static, tasks = _scan_pool_input(tmp_path, monkeypatch)
    names = cpus.BLAS_THREAD_VARIABLES
    assert D.BLAS_THREAD_VARIABLES is names
    assert names == ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    for k in names[1:]:
        monkeypatch.delenv(k, raising=False)
    before = {k: os.environ.get(k) for k in names}

    def env():
        return {k: os.environ.get(k) for k in names}
    at_start = []
    real_start = mp_context.SpawnProcess.start

    def start(self):
        at_start.append(env())
        return real_start(self)
    monkeypatch.setattr(mp_context.SpawnProcess, "start", start)

    def workers(**kw):
        at_start.clear()
        seen = []
        with D.FitPool(static, 2, None, **kw) as pool:
            got = pool.run(tasks[:4], cancelled=lambda: False,       # (both processes start)
                           on_done=lambda k, res: seen.append(env()))
            futures = [pool.executor.submit(cpus.worker_state) for _ in range(8)]
            states = [f.result() for f in futures]
            assert len(multiprocessing.active_children()) == 2
        assert len(at_start) == 2 and at_start == [before] * 2
        assert seen == [before] * 4 and env() == before
        _assert_same_fits(got, [P.fit_task(static, t) for t in tasks[:4]])
        assert all(s["numpy_loaded_at_start"] is False for s in states), states
        return [s["env"] for s in states]

    assert workers() == [{k: "1" for k in names}] * 8
    assert workers(blas_threads=2) == [{k: "2" for k in names}] * 8
    assert workers(blas_threads=0) == [before] * 8
    assert cpus.NUMPY_LOADED_AT_START is None               # (this process is no such worker)
    assert multiprocessing.active_children() == []


def test_fit_pool_raises_the_first_failed_task_at_once():
    """A batch some of whose tasks failed while an earlier batch was collected (kept in its
    ``failed``, here task 2 and then task 0): its collect raises the first of them in task order
    (task 0's) at once -- not the error of a task that fails meanwhile (task 3's), and without
    waiting for its other tasks (task 1 never ends) --, then ends the processes; the earlier
    batch gave its results first. (Futures set by hand -- the order of events is the test's --
    in a pool of one process given an executor of its own.)"""
    import concurrent.futures as cf

    class Executor:                         # (what collect and close ask of an executor)
        _processes: dict = {}

        def __init__(self):
            self.shutdowns = []

        def shutdown(self, wait=True, cancel_futures=False):
            self.shutdowns.append(cancel_futures)

    pool = D.FitPool({}, 1)
    executor = pool.executor = Executor()

    def batch(n, on_done=None):
        b = P._Batch([None] * n, on_done, local=False)
        futures = [cf.Future() for _ in range(n)]
        for k, f in enumerate(futures):
            b.index[f] = k
            b.pending.add(f)
        pool._open.append(b)
        return b, futures

    def first_done(k, res):                 # (b1's first result in: task 0 of b2 fails)
        if k == 0:
            f2[0].set_exception(TypeError("task 0"))
            f1[1].set_result(([None], []))
    b1, f1 = batch(2, first_done)
    b2, f2 = batch(4)
    f2[2].set_exception(KeyError("task 2"))
    f1[0].set_result(([None], []))
    assert pool.collect(b1, cancelled=lambda: False) == [([None], [])] * 2
    assert [b2.index[f] for f in b2.failed] == [2, 0] and executor.shutdowns == []
    f2[3].set_exception(ValueError("task 3"))
    polls = []

    def cancelled():                        # (a pool that waited: Cancelled, not a hang)
        polls.append(1)
        return len(polls) > 20
    with pytest.raises(TypeError, match="task 0"):
        pool.collect(b2, cancelled=cancelled)
    assert polls == [] and not f2[1].done()
    assert pool.executor is None and executor.shutdowns == [True]


def test_fit_pool_batches(tmp_path, monkeypatch):
    """FitPool.submit queues a batch and returns at once, collect waits for it (run: both):
    two batches queued, then collected, give what one process gives, in task order, every
    on_done called once in this thread; a worker's error in a later batch's task -- come back
    before the earlier batch is collected -- is raised by its own batch's collect (as it
    begins: test_fit_pool_raises_the_first_failed_task_at_once), not before (the earlier batch
    gives its results), then the processes terminated; an error in the batch collected is
    raised at once; one worker: the tasks fitted when collected."""
    import concurrent.futures as cf
    import threading
    static, tasks = _scan_pool_input(tmp_path, monkeypatch)
    one = [P.fit_task(static, t) for t in tasks]
    ended = []
    me = threading.get_ident()

    def note(batch):
        return lambda k, res: ended.append((batch, k, threading.get_ident() == me))

    with D.FitPool(static, 2, None) as pool:
        b1 = pool.submit(tasks[:7], on_done=note(1))
        b2 = pool.submit(tasks[7:], on_done=note(2))
        r1 = pool.collect(b1, cancelled=lambda: False)
        r2 = pool.collect(b2, cancelled=lambda: False)
    _assert_same_fits(r1 + r2, one)
    assert sorted(ended) == [(1, k, True) for k in range(7)] + [(2, k, True) for k in range(5)]
    bad = tasks[0][:4] + (None,)                 # (no time series: the worker's call fails)
    with D.FitPool(static, 2, None) as pool:
        b1 = pool.submit(tasks[:4])
        b2 = pool.submit([bad] + tasks[4:6])
        cf.wait(list(b2.pending), timeout=120, return_when=cf.FIRST_EXCEPTION)
        # (b1's collect takes every future that has ended in: b2's error waits in b2)
        _assert_same_fits(pool.collect(b1, cancelled=lambda: False), one[:4])
        assert len(b2.failed) == 1 and pool.executor is not None
        with pytest.raises(TypeError):
            pool.collect(b2, cancelled=lambda: False)
        assert pool.executor is None and pool.folder is None
        assert multiprocessing.active_children() == []
    with D.FitPool(static, 2, None) as pool:
        with pytest.raises(TypeError):
            pool.run([bad] + tasks[:3], cancelled=lambda: False)
        assert pool.executor is None and multiprocessing.active_children() == []
    with D.FitPool(static, 1) as local:
        b = local.submit(tasks[:2])
        assert b.local and b.results == [None, None]
        _assert_same_fits(local.collect(b, cancelled=lambda: False), one[:2])


#: an elapsed time as driver.elapsed_text (mlrDispElapsedTime) writes it
_ELAPSED = re.compile(r"(\d+ hours )?(\d+ min )?(\d+ sec )?\d+ ms")


def _timeless(lines):
    """The messages with what tells the time or the number of processes normalized, every
    message kept in its place: each elapsed time '<t>'; a dispHeader line around a text (60
    columns of '=' with the text centred, or the text between two lines of 60 '=' when it is
    too long -- which of them, and the padding, follow the length of the times in it) as
    '== <text> =='; the numbers of '(pRF) Scan ... running on %i processor(s)' and '(pRF) This
    computer has ...; fitting with ...' as '<n>'."""
    out = []
    for s in lines:
        m = re.fullmatch(r"={60}\n(.*)\n={60}", s, flags=re.S)
        text = m.group(1) if m else None
        m = re.fullmatch(r"(=*) (.+) (=+)", s, flags=re.S)
        if text is None and m and len(s) == 60 and len(m.group(3)) - len(m.group(1)) in (0, 1):
            text = m.group(2)
        if text is not None:
            s = "== %s ==" % text
        s = _ELAPSED.sub("<t>", s)
        s = re.sub(r"running on \d+ processor\(s\)", "running on <n> processor(s)", s)
        s = re.sub(r"; fitting with (\d+ process|up to \d+ processes)$", "; fitting with <n>", s)
        out.append(s)
    return out


def test_timeless_normalizes_in_place():
    """_timeless (the read-ahead's and the pool's message comparisons) keeps every message in
    its place: the times, both forms of a header around them and the process counts
    normalized, nothing else."""
    took = D._header("(pRF) 9.1%% done in %s (Estimated time remaining: %s)" % (
        D.elapsed_text(0.0123), D.elapsed_text(3725.5)))
    short = D._header("(pRF) 9.1%% done in %s (Estimated time remaining: %s)" % (
        D.elapsed_text(0.001), D.elapsed_text(0.002)))
    assert "\n" in took and "\n" not in short and len(short) == 60
    lines = [took, short, "=" * 60, "(pRF) Fitting 12 voxels took 1 min 5 sec 230 ms.",
             "(pRF) Scan Raw:1 (restrict None) running on 3 processor(s)",
             "(pRF) This computer has 4 cores; fitting with up to 3 processes",
             "(pRF) This computer has 4 cores; fitting with 1 process", "Voxel  6/12: r2=0.99"]
    assert _timeless(lines) == [
        "== (pRF) 9.1% done in <t> (Estimated time remaining: <t>) ==",
        "== (pRF) 9.1% done in <t> (Estimated time remaining: <t>) ==", "=" * 60,
        "(pRF) Fitting 12 voxels took <t>.",
        "(pRF) Scan Raw:1 (restrict None) running on <n> processor(s)",
        "(pRF) This computer has 4 cores; fitting with <n>",
        "(pRF) This computer has 4 cores; fitting with <n>", "Voxel  6/12: r2=0.99"]


def _assert_same_struct(a, b):
    assert isinstance(a, MatStruct) and isinstance(b, MatStruct)
    assert list(a.keys()) == list(b.keys())
    for k in a.keys():
        if isinstance(a[k], MatStruct):
            _assert_same_struct(a[k], b[k])
        else:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def _sequential_fit_blocks(fits, pool, run):
    """driver._fit_blocks as it was before the read-ahead (2026-12-02), statement by statement
    (the scan's state in driver._ScanFits, the run's in driver._Run since 2026-12-15): each block
    sorted in place, read, fitted (FitPool.run: the pool waits at the block's end), its results
    and messages, its canonical model -- the reference of the order of everything that shows."""
    job, sj, msgs, static, state = run.job, fits.sj, fits.say, fits.static, run.state
    x, y, z, n, t0, cancelled = fits.x, fits.y, fits.z, fits.n, fits.t0, run.cancelled
    vals, raw_params, r, lin_all = fits.vals, fits.raw_params, fits.r, fits.lin_all
    canonical = None
    for block_start in range(0, n, D.BLOCK_SIZE):
        check_cancelled(cancelled)
        block_end = min(block_start + D.BLOCK_SIZE, n)
        order = D.loadroitseries_order(x[block_start:block_end], y[block_start:block_end],
                                       z[block_start:block_end])
        x[block_start:block_end] = x[block_start:block_end][order]
        y[block_start:block_end] = y[block_start:block_end][order]
        z[block_start:block_end] = z[block_start:block_end][order]
        bx, by, bz = x[block_start:block_end], y[block_start:block_end], \
            z[block_start:block_end]
        ts = D.read_voxels(sj.tseries_path, bx, by, bz)
        nan_vox = np.isnan(ts).any(axis=1)
        if nan_vox.any():
            msgs.disp("(loadROITSeries) %s %s:%i has %i/%i (%0.2f%%) voxels with NaNs in "
                      "timeseries" % ("ROI", job.group_name, sj.scan, int(nan_vox.sum()),
                                      ts.shape[0], 100 * nan_vox.sum() / ts.shape[0]))
        lin_all.append(D._mr_sub2ind(sj.scan_dims, bx, by, bz))
        if block_start != 0:
            el = time.time() - t0
            msgs.disp(D._header("(pRF) %0.1f%% done in %s (Estimated time remaining: %s)" % (
                100 * (block_start + 1) / n, D.elapsed_text(el),
                D.elapsed_text(el * n / (block_start + 1) - el))))
        idx = np.arange(block_start, block_end)
        tasks = []
        for c in range(0, idx.size, D.CHUNK_VOXELS):
            sel = slice(c, min(c + D.CHUNK_VOXELS, idx.size))
            tasks.append((idx[sel], bx[sel], by[sel], bz[sel], ts[sel]))
        results = pool.run(tasks, cancelled=cancelled)
        for task, (res, task_msgs) in zip(tasks, results):
            for kind, m in task_msgs:
                (msgs.warn if kind == "warn" else msgs.disp)(m)
            for i, one in zip(task[0], res):
                if one is None:
                    continue
                vals["r2"][i], vals["polarAngle"][i], vals["eccentricity"][i], \
                    vals["rfHalfWidth"][i], p, rr = one[:6]
                raw_params[:, i] = p[:fits.n_params]
                r[i, :] = rr[:fits.n_runs]
        msgs.disp(D._header())
        msgs.disp("(pRF) Fitting %i voxels took %s." % (n, D.elapsed_text(time.time() - t0)))
        msgs.disp(D._header())
        block_ts = {int(i): ts[k] for k, i in enumerate(idx)}

        def ts_of(i, block_ts=block_ts, path=sj.tseries_path):
            if i in block_ts:
                return np.asarray(block_ts[i], dtype=float).reshape(-1, 1)
            return D.read_voxels(path, x[i:i + 1], y[i:i + 1], z[i:i + 1]).reshape(-1, 1)

        canonical = D._canonical(job, sj, state, x, y, z, raw_params, ts_of, static, msgs)
    return canonical


def test_read_ahead_changes_nothing(tmp_path, monkeypatch):
    """The next block queued before a block is collected (blocks of 5, 5 and 2 voxels, two
    voxels a task): one and 3 worker processes give exactly what the block loop before the
    read-ahead gave (its transcription, one process) -- every value of d (params, r,
    linearCoords, the canonical model), every overlay, every message in its place (the times
    and the process counts normalized: _timeless) and every warning --, also when the
    canonical search after the first block, all of whose voxels fail (a NaN in each time
    series), runs into the second block: it reads that block's voxels in their order before
    sorting (x, y, z, the time series), which the read-ahead must leave so until the block's
    turn; and with voxels holding a NaN in the blocks read ahead (the second's and the
    third's), whose loadROITSeries messages come at their block's turn -- after the block
    before it has been collected, its canonical model found --, not when it is read."""
    monkeypatch.setattr(D, "BLOCK_SIZE", 5)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 2)
    first_block = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (1, 2, 1), (2, 2, 1)]
    later = [(2, 1, 2), (3, 2, 2)]              # (voxels 8 and 12: the second and third block)
    v, said, warns = grid_session(tmp_path, monkeypatch, nan_voxels=first_block + later)
    params = quick_params(v, [1], verbose=1.0)
    runs = []
    real = D._fit_blocks
    for loop, nw in ((_sequential_fit_blocks, 1), (real, 1), (real, 3)):
        monkeypatch.setattr(D, "_fit_blocks", loop)
        said.clear()
        warns.clear()
        d = D.pRF(v, params, n_workers=nw, save=False)
        overlays = [np.array(o.data[0, 0]) for o in view_get(v, "analysis").overlays]
        runs.append((d, overlays, list(said), list(warns)))
    d0, o0, s0, w0 = runs[0]
    for d, o, s, w in runs[1:]:
        for f in ("params", "r", "linearCoords"):
            np.testing.assert_array_equal(d0[f], d[f], err_msg=f)
        _assert_same_struct(d0.canonicalModel, d.canonicalModel)
        for a, b in zip(o0, o):
            np.testing.assert_array_equal(a, b)
        assert _timeless(s) == _timeless(s0) and w == w0
    # (the normalized lines: each block's 'took', the two '% done', the total; the counts)
    assert sum("<t>" in m for m in _timeless(s0)) == 6
    assert sum("<n>" in m for m in _timeless(s0)) == 2
    # each block in loadROITSeries' order; the first block's fits failed, and the later blocks'
    # voxels with a NaN -- (2 1 2) third of the second block, (3 2 2) last --, no others
    lin = d0.linearCoords.ravel()
    assert list(lin) == [1, 4, 2, 5, 3, 7, 10, 8, 9, 6, 11, 12]
    failed = np.all(np.isnan(d0.params), axis=0)
    assert list(np.flatnonzero(failed)) == [0, 1, 2, 3, 4, 7, 11]
    assert np.all(np.isfinite(d0.params[:, ~failed]))
    # the canonical search after the first block ran on into the second, before its turn: voxel
    # 7 of 12 is (1 1 2) there (sorted, (1 2 2)); the second and third blocks' NaN messages at
    # their turns: after the block before them was collected and its canonical search ended
    text = "\n".join(s0)
    assert "Current voxel invalid [1 1 1]" in text and "Valid voxel found: [1 1 2]!" in text
    assert d0.canonicalModel is not None
    nan_said = [k for k, m in enumerate(s0) if m.startswith("(loadROITSeries)")]
    assert [s0[k].split(" has ")[1] for k in nan_said] == [
        "5/5 (100.00%) voxels with NaNs in timeseries",
        "1/5 (20.00%) voxels with NaNs in timeseries",
        "1/2 (50.00%) voxels with NaNs in timeseries"]
    took = [k for k, m in enumerate(s0) if m.startswith("(pRF) Fitting 12 voxels took")]
    found = [k for k, m in enumerate(s0) if "Valid voxel found" in m or "Using valid" in m]
    assert took[0] < found[0] < nan_said[1] < took[1] < found[1] < nan_said[2] < took[2]


def test_read_ahead_keeps_two_blocks(tmp_path, monkeypatch):
    """At most two blocks' time series in memory: when a block is read ahead, the time series
    of the blocks before the one being fitted are gone (their memory's owner freed) -- in 2
    worker processes and in one."""
    import gc
    import weakref
    monkeypatch.setattr(D, "BLOCK_SIZE", 4)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 2)
    v, _said, _warns = grid_session(tmp_path, monkeypatch)            # (3 blocks of 4)
    real = D.read_voxels
    owners, alive = [], []

    def read(path, x, y, z):
        out = real(path, x, y, z)
        if len(x) > 1:                      # (a block; the canonical search reads one voxel)
            gc.collect()
            alive.append(sum(o() is not None for o in owners))
            owners.append(weakref.ref(out if out.base is None else out.base))
        return out

    monkeypatch.setattr(D, "read_voxels", read)
    params = quick_params(v, [1], prefitOnly=1.0)
    for nw in (2, 1):
        owners.clear()
        alive.clear()
        D.pRF(v, params, n_workers=nw, save=False)
        assert alive == [0, 1, 1], nw


def _spy_submits(monkeypatch):
    """Record the tasks of each batch FitPool.submit queues (their number): a list."""
    submits = []
    real = D.FitPool.submit

    def submit(self, tasks, **kw):
        submits.append(len(tasks))
        return real(self, tasks, **kw)

    monkeypatch.setattr(D.FitPool, "submit", submit)
    return submits


#: pool.fit_task itself (_hold_fits replaces the module's name in this process)
_FIT_TASK = P.fit_task


def _held_fit(static, task):
    """(Run in a worker process, which imports this module to unpickle it: a test's stand-in
    for pool.fit_task, the worker function FitPool submits by default -- _hold_fits.) Leaves the
    file '<first voxel>_<process id>' in $MRPY_TEST_HELD_FITS -- this process is in this task --
    and holds the task until the file 'go' is there (20 s at most), then fits: a fit going on for
    as long as a test needs to Cancel it or kill its process."""
    folder = os.environ["MRPY_TEST_HELD_FITS"]
    open(os.path.join(folder, "%i_%i" % (int(task[0][0]), os.getpid())), "w").close()
    end = time.time() + 20
    while time.time() < end and not os.path.exists(os.path.join(folder, "go")):
        time.sleep(0.01)
    return _FIT_TASK(static, task)


def _hold_fits(tmp_path, monkeypatch):
    """The worker processes' tasks held as they begin (_held_fit, for the pools started from
    now on). Returns a function: the (first voxel, process id) of each task a worker has
    begun."""
    folder = tmp_path / "held"
    folder.mkdir()
    monkeypatch.setenv("MRPY_TEST_HELD_FITS", str(folder))
    monkeypatch.setattr(P, "fit_task", _held_fit)

    def begun():
        return sorted(tuple(int(s) for s in name.split("_"))
                      for name in os.listdir(folder) if "_" in name)
    return begun


def test_cancel_while_the_next_block_is_queued(tmp_path, monkeypatch):
    """Cancel while a worker is in a task of the first block (held there: _held_fit) and the
    second block is queued: Cancelled at once -- the first block's results never taken in --,
    the processes terminated, the temporary files removed; compute returns nothing to
    install."""
    monkeypatch.setattr(D, "BLOCK_SIZE", 5)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    v, _said, _warns = grid_session(tmp_path, monkeypatch)
    job = D.prepare_prf(v, quick_params(v, [1]), save=False, n_workers=2)
    submits = _spy_submits(monkeypatch)
    begun = _hold_fits(tmp_path, monkeypatch)
    before = _temp_folders()
    seen = {}

    def cancelled():
        fits = begun()
        if len(submits) < 2 or not fits:
            return False
        seen.setdefault("fits", fits)
        seen.setdefault("children", sorted(p.pid for p in multiprocessing.active_children()))
        seen.setdefault("collected", any("took" in m for _, m in job.messages.items))
        return True

    with pytest.raises(Cancelled):
        D.compute_prf(job, lambda f=None, t=None: None, cancelled)
    assert submits == [5, 5] and seen["collected"] is False and len(seen["children"]) == 2
    # (a task of the first block -- voxels 0 to 4 -- in one of the pool's two processes)
    assert seen["fits"] and all(i < 5 and pid in seen["children"] for i, pid in seen["fits"])
    assert multiprocessing.active_children() == []
    assert _temp_folders() <= before


def test_dead_worker_while_the_next_block_is_queued(tmp_path, monkeypatch):
    """A worker process killed while it is in a task of the first block (held there:
    _held_fit) and the second block is queued: the run ends with the error (no hang), the
    first block's results never taken in, the other process terminated, the temporary files
    removed, nothing to install."""
    monkeypatch.setattr(D, "BLOCK_SIZE", 5)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    v, _said, _warns = grid_session(tmp_path, monkeypatch)
    job = D.prepare_prf(v, quick_params(v, [1]), save=False, n_workers=2)
    submits = _spy_submits(monkeypatch)
    begun = _hold_fits(tmp_path, monkeypatch)
    before = _temp_folders()
    killed = []

    def cancelled():
        fits = begun()
        if len(submits) >= 2 and fits and not killed:
            os.kill(fits[0][1], signal.SIGKILL)
            killed.append(fits[0])
        return False

    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        D.compute_prf(job, lambda f=None, t=None: None, cancelled)
    assert killed and killed[0][0] < 5 and submits == [5, 5]
    assert not any("took" in m for _, m in job.messages.items)
    assert multiprocessing.active_children() == []
    assert _temp_folders() <= before
