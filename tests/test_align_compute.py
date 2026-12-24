"""align/compute.py (computeAlignment as AlignmentRun, checkAlignment, Show Mosaic's data, the
joint histogram) and analysis/registration.py est_motion3's mask: synthetic pairs with a known
rigid transform, the question protocol, Stop, the padding, the masks, Reverse Contrast, the
failures; est_motion3 bit for bit against its previous implementation and MATLAB's mask
handling; one coarse run on the real pair (read only) when the data are there. The comparisons
with MATLAB's own runs are tests/test_align_reference.py. Last section: the rigid-body motion
estimated in millimetres for voxels that are not cubes (est_motion3's ``voxel_size``,
AlignmentRun's ``matlab`` switch) -- a noise-free volume, head phantoms with a known answer,
cubes bit for bit, ``matlab=True`` against the transcription of estMotion3.m."""

import glob
import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools.align import compute as C
from mrpytools.align import numerics as nm
from mrpytools.align.state import new_state
from mrpytools.analysis import registration as R


# ----------------------------------------------------------------------------------------------
# a synthetic pair
# ----------------------------------------------------------------------------------------------
def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def brain(shape, seed=0, noise=4.0):
    """two tissue classes in a head-shaped region, a dark background, noise everywhere"""
    rng = np.random.default_rng(seed)
    pattern = _blur(rng.random(shape), 3)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < 0.8
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    return np.abs(_blur(v, 1) + noise * rng.normal(size=shape))


def rigid(angle_deg, trans, axis=2):
    th = np.deg2rad(angle_deg)
    M = np.eye(4)
    i, j = [a for a in range(3) if a != axis]
    M[i, i], M[i, j], M[j, i], M[j, j] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    T = np.eye(4)
    T[:3, 3] = trans
    return T @ M


def make_pair(seed=0, vshape=(64, 68, 56), ishape=(44, 48, 36), angle=4.0, trans=(2.0, -1.5, 1.2)):
    vol = brain(vshape, seed)
    centre = np.eye(4)
    centre[:3, 3] = (np.array(vshape) - np.array(ishape)) / 2
    truth = rigid(angle, trans) @ centre
    inpl = nm.interp_volume(vol, truth, ishape)
    inpl[np.isnan(inpl)] = 0
    rng = np.random.default_rng(seed + 100)
    inpl = np.abs(inpl + 2.0 * rng.normal(size=ishape))
    return vol, inpl, truth, centre


def make_state(vol, inpl, xform, vvs=(1.0, 1.0, 1.0), ivs=(1.0, 1.0, 1.0)):
    st = new_state()
    st.volume = vol
    st.inplanes = inpl
    if vol is not None:
        st.vol_size = vol.shape
    if inpl is not None:
        st.inplane_size = inpl.shape
    st.volume_voxel_size = np.array(vvs, dtype=float)
    st.inplane_voxel_size = np.array(ivs, dtype=float)
    st.xform = np.array(xform, dtype=float)
    return st


@pytest.fixture(scope="module")
def pair():
    return make_pair()


def drive(run, answers=None, on_event=None):
    """Step a run to its end; answers: {key: choice} (default: the default button)."""
    events = []
    while True:
        ev = run.step()
        events.append(ev)
        if on_event is not None:
            on_event(ev)
        if ev[0] == "question":
            run.answer((answers or {}).get(ev[1], ev[4]))
        elif ev[0] == "done":
            return events


def corner_error(a, b, size):
    """The largest distance between where two xforms put the source's corners (voxels)."""
    corners = np.array([[x, y, z, 1] for x in (0, size[0] - 1) for y in (0, size[1] - 1)
                        for z in (0, size[2] - 1)], dtype=float).T
    return float(np.max(np.linalg.norm((np.asarray(a) @ corners - np.asarray(b) @ corners)[:3],
                                       axis=0)))


# ----------------------------------------------------------------------------------------------
# est_motion3: the mask argument, bit for bit with the previous implementation
# ----------------------------------------------------------------------------------------------
def est_motion3_previous(vol1, vol2, rot_flag=True, robust_flag=False, crop=None, CB=None,
                         SC=None):
    """est_motion3 as it was before the mask (2026-11-30), whole derivative volumes."""
    shape = vol1.shape
    if crop is None or np.size(crop) == 0:
        crop = np.array([[1, 1, 1], list(shape)], dtype=float)
    crop = np.array(crop, dtype=float)
    fx, fy, fz, ft = R.compute_derivatives3(vol1, vol2)
    crop[0] = np.maximum(crop[0] - 2, [1, 1, 1])
    crop[1] = np.minimum(crop[1] - 2, np.array(shape) - 4)
    iy = np.arange(int(crop[0, 0]), int(crop[1, 0]) + 1, 2) - 1
    ix = np.arange(int(crop[0, 1]), int(crop[1, 1]) + 1, 2) - 1
    iz = np.arange(int(crop[0, 2]), int(crop[1, 2]) + 1, 2) - 1
    sel = np.ix_(iy, ix, iz)
    fx, fy, fz, ft = fx[sel], fy[sel], fz[sel], ft[sel]
    yg, xg, zg = (a.astype(float) for a in np.meshgrid(iy + 3, ix + 3, iz + 3, indexing="ij"))
    good = ~(np.isnan(fx) | np.isnan(fy) | np.isnan(fz) | np.isnan(ft))
    idx = np.flatnonzero(good.ravel(order="F"))
    fxv, fyv, fzv, ftv = (a.ravel(order="F")[idx] for a in (fx, fy, fz, ft))
    xv, yv, zv = (a.ravel(order="F")[idx] for a in (xg, yg, zg))
    if rot_flag:
        A = np.column_stack([fxv, fyv, fzv, fzv * yv - fyv * zv, fxv * zv - fzv * xv,
                             fyv * xv - fxv * yv])
    else:
        A = np.column_stack([xv * fxv, yv * fxv, zv * fxv, fxv, xv * fyv, yv * fyv, zv * fyv,
                             fyv, xv * fzv, yv * fzv, zv * fzv, fzv])
    b = -ftv
    p = R.robust_mest(A, b, CB, SC)[0] if robust_flag else np.linalg.lstsq(A, b, rcond=None)[0]
    if rot_flag:
        M = np.eye(4)
        M[:3, :3] = R.quat_r2mat(R.quat_rot(p[3:6]))
        M[:3, 3] = p[:3]
        return M
    return np.array([[1 + p[0], p[1], p[2], p[3]], [p[4], 1 + p[5], p[6], p[7]],
                     [p[8], p[9], 1 + p[10], p[11]], [0, 0, 0, 1.0]])


def test_est_motion3_bit_identical_to_previous():
    rng = np.random.default_rng(1)
    for shape in ((20, 22, 17), (16, 16, 9), (12, 13, 40)):
        base = brain(shape, int(rng.integers(100)))
        v2 = R.warp_affine3(base, rigid(1.5, (0.3, -0.2, 0.4)), np.nan)
        for crop in (None, [[3, 4, 2], [shape[0] - 2, shape[1] - 3, shape[2] - 1]]):
            for rot in (True, False):
                for rob in (False, True):
                    want = est_motion3_previous(base, v2, rot, rob, crop, 2.5, 2)
                    got = R.est_motion3(base, v2, rot, rob, False, crop, 2.5, 2)
                    np.testing.assert_array_equal(got, want)


def test_est_motion3_mask_as_matlab():
    """MATLAB: mask = mask(3:end-2, 3:end-2, 3:end-2); fxVol(~mask) = NaN; ... -- whole
    arrays, then the crop and the subsampling."""
    shape = (22, 24, 18)
    base = brain(shape, 3)
    v2 = R.warp_affine3(base, rigid(2.0, (0.5, 0.2, -0.3)), np.nan)
    rng = np.random.default_rng(2)
    mask = rng.random(shape) > 0.3
    for rob in (False, True):
        got, w = R.est_motion3(base, v2, True, rob, False, None, 2.5, 2, mask, return_weights=True)
        fx, fy, fz, ft = R.compute_derivatives3(base, v2)
        m = mask[2:-2, 2:-2, 2:-2]
        for a in (fx, fy, fz, ft):
            a[~m] = np.nan
        # what est_motion3_previous does after the derivatives, with the NaN put in
        want = _solve_like_previous(fx, fy, fz, ft, shape, rob)
        np.testing.assert_array_equal(got, want)
        if rob:
            assert w.shape == (9, 10, 7) and np.all((w >= 0) & (w <= 1))
            assert np.count_nonzero(w) > 0
        else:
            assert w is None
    # a mask of all ones is no mask; None and an empty array are no mask
    np.testing.assert_array_equal(R.est_motion3(base, v2, True, True, False, None, 2.5, 2,
                                                np.ones(shape, bool)),
                                  R.est_motion3(base, v2, True, True, False, None, 2.5, 2, None))
    np.testing.assert_array_equal(R.est_motion3(base, v2, True, True, False, None, 2.5, 2,
                                                np.zeros(0)),
                                  R.est_motion3(base, v2, True, True, False, None, 2.5, 2))
    with pytest.raises(ValueError):
        R.est_motion3(base, v2, mask=np.ones((5, 5, 5), bool))


def _solve_like_previous(fx, fy, fz, ft, shape, robust):
    iy = np.arange(1, shape[0] - 4 + 1, 2) - 1
    ix = np.arange(1, shape[1] - 4 + 1, 2) - 1
    iz = np.arange(1, shape[2] - 4 + 1, 2) - 1
    sel = np.ix_(iy, ix, iz)
    fx, fy, fz, ft = fx[sel], fy[sel], fz[sel], ft[sel]
    yg, xg, zg = (a.astype(float) for a in np.meshgrid(iy + 3, ix + 3, iz + 3, indexing="ij"))
    good = ~(np.isnan(fx) | np.isnan(fy) | np.isnan(fz) | np.isnan(ft))
    idx = np.flatnonzero(good.ravel(order="F"))
    fxv, fyv, fzv, ftv = (a.ravel(order="F")[idx] for a in (fx, fy, fz, ft))
    xv, yv, zv = (a.ravel(order="F")[idx] for a in (xg, yg, zg))
    A = np.column_stack([fxv, fyv, fzv, fzv * yv - fyv * zv, fxv * zv - fzv * xv,
                         fyv * xv - fxv * yv])
    p = R.robust_mest(A, -ftv, 2.5, 2)[0] if robust else np.linalg.lstsq(A, -ftv, rcond=None)[0]
    M = np.eye(4)
    M[:3, :3] = R.quat_r2mat(R.quat_rot(p[3:6]))
    M[:3, 3] = p[:3]
    return M


def est_motion3_literal(vol1, vol2, rot_flag, robust_flag, phase_flag, crop, CB, SC, mask=None):
    """estMotion3.m line for line on whole arrays, complex values kept as MATLAB keeps them:
    ``exp(j*vol)`` with the phase flag, computeDerivatives3's convolutions of the complex
    volumes (registration.compute_derivatives3 casts them to real, as the port did before), the
    mask, the crop, ``pts = find(...)``, A and b, ``[real(A); imag(A)]`` and ``[real(b);
    imag(b)]``, robustMest (``w(1:end/2) + i*w(end/2+1:end)``) or ``A\\b``. Returns (M, w3d)."""
    vol1, vol2 = np.asarray(vol1), np.asarray(vol2)
    if phase_flag:
        vol1, vol2 = np.exp(1j * vol1), np.exp(1j * vol2)
    F, D, cv = R._FILTER, R._DFILTER, R.conv_valid

    def one(v):
        dz = cv(cv(cv(v, D, 2), F, 1), F, 0)
        t = cv(v, F, 2)
        dx = cv(cv(t, D, 1), F, 0)
        dy = cv(cv(t, F, 1), D, 0)
        blur = cv(cv(t, F, 1), F, 0)
        return dx, dy, dz, blur
    dx1, dy1, dz1, b1 = one(vol1)
    dx2, dy2, dz2, b2 = one(vol2)
    fx, fy, fz, ft = (dx1 + dx2) / 2, (dy1 + dy2) / 2, (dz1 + dz2) / 2, b2 - b1
    if mask is not None:
        m = np.asarray(mask, bool)[2:-2, 2:-2, 2:-2]
        for a in (fx, fy, fz, ft):
            a[~m] = np.nan
    shape = vol1.shape
    crop = np.array([[1, 1, 1], list(shape)] if crop is None else crop, dtype=float)
    crop[0] = np.maximum(crop[0] - 2, [1, 1, 1])
    crop[1] = np.minimum(crop[1] - 2, np.array(shape) - 4)
    yg, xg, zg = np.meshgrid(np.arange(1, shape[0] + 1.0), np.arange(1, shape[1] + 1.0),
                             np.arange(1, shape[2] + 1.0), indexing="ij")
    xg, yg, zg = (g[2:-2, 2:-2, 2:-2] for g in (xg, yg, zg))
    sel = np.ix_(*[np.arange(int(crop[0, d]), int(crop[1, d]) + 1, 2) - 1 for d in range(3)])
    fx, fy, fz, ft, xg, yg, zg = (a[sel] for a in (fx, fy, fz, ft, xg, yg, zg))
    dims = fx.shape
    pts = np.flatnonzero((~np.isnan(fx) & ~np.isnan(fy) & ~np.isnan(fz)
                          & ~np.isnan(ft)).ravel(order="F"))
    fx, fy, fz, ft, x, y, z = (a.ravel(order="F")[pts] for a in (fx, fy, fz, ft, xg, yg, zg))
    if rot_flag:
        A = np.column_stack([fx, fy, fz, fz * y - fy * z, fx * z - fz * x, fy * x - fx * y])
    else:
        A = np.column_stack([x * fx, y * fx, z * fx, fx, x * fy, y * fy, z * fy, fy,
                             x * fz, y * fz, z * fz, fz])
    b = -ft
    complex_flag = np.iscomplexobj(A) or np.iscomplexobj(b)
    if complex_flag:
        A = np.vstack([A.real, A.imag])
        b = np.concatenate([b.real, b.imag])
    w3d = None
    if robust_flag:
        p, w = R.robust_mest(A, b, CB, SC)
        if complex_flag:
            w = w[:len(w) // 2] + 1j * w[len(w) // 2:]
        w3d = np.zeros(int(np.prod(dims)), dtype=w.dtype)
        w3d[pts] = w
        w3d = w3d.reshape(dims, order="F")
    else:
        p = np.linalg.lstsq(A, b, rcond=None)[0]
    if rot_flag:
        M = np.eye(4)
        M[:3, :3] = R.quat_r2mat(R.quat_rot(p[3:6]))
        M[:3, 3] = p[:3]
    else:
        M = np.array([[1 + p[0], p[1], p[2], p[3]], [p[4], 1 + p[5], p[6], p[7]],
                      [p[8], p[9], 1 + p[10], p[11]], [0, 0, 0, 1.0]])
    return M, w3d


def test_est_motion3_phase_flag_is_complex():
    """phaseFlag: MATLAB estimates on exp(1i*vol) with complex derivatives (the previous port
    cast them to real: cos(vol), which recovers a shift about as well -- so the comparison is
    with the complex whole-array transcription, bit for bit), rigid and affine, least squares
    and robust (the weights' complex form too), with a crop and a mask; a complex volume
    without the phase flag goes the same way. A shift of a phase volume is recovered."""
    shape = (24, 26, 20)
    rng = np.random.default_rng(4)
    phase = 2 * np.pi * _blur(rng.random(shape), 2) * 6
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.25, 0.2]
    v1 = R.warp_affine3(phase, T, np.nan)
    v2 = R.warp_affine3(phase, np.linalg.inv(T), np.nan)
    mask = rng.random(shape) > 0.2
    crop = [[4, 4, 4], [20, 22, 16]]
    for rot in (True, False):
        for robust in (False, True):
            for cr, m in ((crop, None), (None, mask), (crop, mask)):
                got, gw = R.est_motion3(v1, v2, rot, robust, True, cr, 2.5, 2, m,
                                        return_weights=True)
                want, ww = est_motion3_literal(v1, v2, rot, robust, True, cr, 2.5, 2, m)
                label = f"rot {rot} robust {robust} crop {cr is not None} mask {m is not None}"
                np.testing.assert_array_equal(got, want, err_msg=label)
                if robust:
                    assert np.iscomplexobj(gw) and np.any(gw.imag != 0), label
                    np.testing.assert_array_equal(gw, ww, err_msg=label)
                else:
                    assert gw is None
    # the cast to real (cos of the phases) is not what MATLAB computes
    cast = est_motion3_literal(np.cos(v1), np.cos(v2), True, False, False, crop, 2.5, 2)[0]
    assert not np.array_equal(cast, R.est_motion3(v1, v2, True, False, True, crop, 2.5, 2))
    # complex volumes without the phase flag
    c1 = np.exp(1j * v1) * (1 + 0.1 * v1)
    c2 = np.exp(1j * v2) * (1 + 0.1 * v2)
    for robust in (False, True):
        np.testing.assert_array_equal(R.est_motion3(c1, c2, True, robust, False, crop, 2.5, 2),
                                      est_motion3_literal(c1, c2, True, robust, False, crop, 2.5,
                                                          2)[0])
    # estMotion3.m's own test: vol1 = warpAffine3(in, A), vol2 = warpAffine3(in, inv(A)) give
    # about A*A (warpAffine3's and estMotion3's coordinates: x the column)
    M = R.est_motion3(v1, v2, True, False, True, crop)
    np.testing.assert_allclose(M[:3, 3], [0.6, -0.5, 0.4], atol=0.05)
    np.testing.assert_allclose(M[:3, :3], np.eye(3), atol=0.01)


def test_robust_mest_lean():
    rng = np.random.default_rng(5)
    for t in range(10):
        m, n = int(rng.integers(50, 3000)), int(rng.choice([6, 12]))
        A = rng.normal(size=(m, n)) * rng.uniform(0.1, 100, size=n)
        b = A @ rng.normal(size=n) + 0.01 * rng.normal(size=m)
        out = rng.random(m) < 0.15
        b[out] += 5 * rng.normal(size=out.sum())
        p1, w1 = R.robust_mest(A, b, 2.5, 2)
        p2, w2 = R._robust_mest_lean(A, b, 2.5, 2)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(w1, w2)


def test_robust_mest_blockwise(monkeypatch):
    """Systems of more than BLOCKWISE_ROWS equations: the blockwise QR gives pinv's solution to
    rounding."""
    rng = np.random.default_rng(6)
    m = 20000
    A = rng.normal(size=(m, 6)) * np.array([1, 1, 1, 100, 100, 100])
    b = A @ rng.normal(size=6) + 0.01 * rng.normal(size=m)
    out = rng.random(m) < 0.15
    b[out] += 5 * rng.normal(size=out.sum())
    p1, w1 = R._robust_mest_lean(A, b, 2.5, 2)
    monkeypatch.setattr(R, "BLOCKWISE_ROWS", 1000)
    p2, w2 = R._robust_mest_lean(A, b, 2.5, 2)
    np.testing.assert_allclose(p2, p1, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(w2, w1, atol=1e-10)


def test_robust_mest_zero_spread_fails_clearly():
    A = np.zeros((100, 6))
    A[:10] = np.random.default_rng(7).normal(size=(10, 6))
    b = np.zeros(100)
    b[:10] = 1.0
    with pytest.raises(np.linalg.LinAlgError, match="median absolute deviation is 0"):
        R._robust_mest_lean(A, b, 2.5, 2)


# ----------------------------------------------------------------------------------------------
# AlignmentRun: a whole run
# ----------------------------------------------------------------------------------------------
def test_run_recovers_a_rigid_transform(pair):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    refreshed = []
    st.refresh_hook = lambda s: refreshed.append(np.array(s.xform))
    run = C.AlignmentRun(st, "fine")
    shown = []

    def check(ev):
        if ev[0] == "display":
            shown.append(ev[1])
            assert ev[1] is st.xform and st.currently_computing_alignment
    events = drive(run, on_event=check)
    assert events[-1][0] == "done"
    assert corner_error(st.xform, truth, inpl.shape) < 0.05
    np.testing.assert_array_equal(events[-1][1], st.xform)
    # the events in MATLAB's order: the message boxes, the wait bar, the steps
    kinds = [e[0] for e in events]
    assert events[0] == ("message", "disp", C._WAIT_IC)
    assert kinds[1:3] == ["progress", "progress"] and events[1][1] == 0.0
    assert events[2][1] == 1 / 200
    assert kinds.count("display") == run.iterations == len(shown) >= 2
    assert ("progress", None, "") in events
    assert events[-2] == ("message", "disp", C._WAIT_IC)
    assert run.messages == [("disp", C._WAIT_IC), ("disp", C._WAIT_IC)]
    assert run.maxdisp <= C.MINDISP
    # the state as computeAlignment leaves it
    np.testing.assert_array_equal(st.old_xform, start)
    np.testing.assert_array_equal(st.old_gui_translation, [0, 0, 0])
    assert st.gui.trans == ["0", "0", "0"] and st.gui.rot == ["0", "0", "0"]
    np.testing.assert_array_equal(st.gui_xform, np.eye(4))
    np.testing.assert_array_equal(st.xform_ic_correction, st.xform)
    assert st.corrected_volume.shape == inpl.shape == st.corrected_inplanes.shape
    assert st.reversed_contrast == 0 and st.xform_is_rigid_body
    assert not st.currently_computing_alignment and not st.stop_computing_alignment
    assert len(refreshed) == 1                              # refreshAlignDisplay at the end
    # the next step after 'done' says 'done' again
    assert run.step() == ("done", events[-1][1])


def test_run_starts_from_the_manual_alignment(pair):
    """xform = guiXform * xform: the fields' rotation / translation are part of the start; at the
    end they are 0 and guiXform the identity; the displayed steps keep guiXform * xform equal
    to the estimate."""
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.gui.set_values("trans", [1.5, 0, -0.5])
    st.gui.set_values("rot", [0, 0, 2])
    st.gui_xform = C._get_gui_xform(st)
    gui0 = st.gui_xform.copy()
    composed0 = st.composed_xform
    displays = []
    drive(C.AlignmentRun(st, "fine"),
          on_event=lambda ev: displays.append(gui0 @ ev[1]) if ev[0] == "display" else None)
    assert corner_error(st.xform, truth, inpl.shape) < 0.05
    np.testing.assert_array_equal(st.old_gui_translation, [1.5, 0, -0.5])
    np.testing.assert_array_equal(st.old_gui_rotation, [0, 0, 2])
    np.testing.assert_array_equal(st.gui_xform, np.eye(4))
    assert corner_error(displays[-1], st.xform, inpl.shape) < 1e-9
    assert corner_error(composed0, truth, inpl.shape) > 1


def test_gui_xform_copy_matches_manual():
    try:
        from mrpytools.align import manual
    except Exception:                      # (the menus' module, another part of the port)
        pytest.skip("align/manual.py not importable")
    st = new_state()
    st.inplane_size = (40, 50, 30)
    st.xform = rigid(10, (3, 4, 5))
    for tr, ro in (([1, 2, 3], [4, 5, 6]), (["abc", "", "2.5"], ["-7", "1e1", "NaN"])):
        st.gui.trans = [str(v) for v in tr]
        st.gui.rot = [str(v) for v in ro]
        np.testing.assert_array_equal(C._get_gui_xform(st), manual.get_gui_xform(st))


# ----------------------------------------------------------------------------------------------
# the questions, Stop, the refusals
# ----------------------------------------------------------------------------------------------
def test_refusals(pair):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.currently_computing_alignment = True
    events = drive(C.AlignmentRun(st))
    assert events == [("message", "warn", "(computeAlignment) An alignment is already being "
                                          "computed"), ("done", None)]
    st = make_state(vol, None, start)
    events = drive(C.AlignmentRun(st))
    assert events[0] == ("message", "warn", "(computeAlignment) Load source and destination "
                                            "volumes before computing alignment")
    st = make_state(vol, inpl, start)
    st.xform = None
    events = drive(C.AlignmentRun(st))
    assert events[0][2] == ("(computeAlignment) Initialize aligment or load a previously saved "
                            "alignment before computing.")
    assert events[-1] == ("done", None)
    with pytest.raises(ValueError):
        C.AlignmentRun(make_state(vol, inpl, start), "medium").step()


def test_rigid_after_nonrigid_question(pair):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.xform_is_rigid_body = False
    run = C.AlignmentRun(st)
    ev = run.step()
    assert ev == ("question", "rigid_after_nonrigid",
                  "Non-rigid body has previously been performed and current xform might include "
                  "non-rigid body transformations. Are you sure you want to continue ?",
                  ("Yes", "No"), "No")
    assert C.QUESTION_TITLES[ev[1]] == "Rigid body after non-rigid body"
    with pytest.raises(RuntimeError):
        run.step()                                          # not answered
    run.answer("No")
    assert run.step() == ("done", None)
    np.testing.assert_array_equal(st.xform, start)
    assert st.old_xform is None and not st.currently_computing_alignment
    with pytest.raises(RuntimeError):
        run.answer("Yes")                                   # no question waiting
    # 'Yes' (or a closed dialog: anything but 'No') goes on
    st.n_iter = 2
    events = drive(C.AlignmentRun(st), answers={"rigid_after_nonrigid": ""})
    assert any(e[0] == "display" for e in events) and st.xform_is_rigid_body


def test_max_iterations_question(pair):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.n_iter = 1
    asked = []
    run = C.AlignmentRun(st)
    while True:
        ev = run.step()
        if ev[0] == "question":
            asked.append(ev)
            # 'Yes' starts another round of NIter iterations -- asked again after each round,
            # converged or not (MATLAB's niter == maxIter test): 'Yes' three times, then 'No'
            run.answer("Yes" if len(asked) <= 3 else "No")
        elif ev[0] == "done":
            break
    q = asked[0]
    assert q[1] == "max_iterations"
    assert q[2] == "Maximum number of iterations (1) reached.\nContinue Iterating?"
    assert C.QUESTION_TITLES["max_iterations"] == "WARNING"
    assert len(asked) == 4 and run.iterations == 4
    assert corner_error(st.xform, truth, inpl.shape) < 0.1
    # 'No' stops and keeps what was computed (saveNewXform stays 'Yes')
    st = make_state(vol, inpl, start)
    st.n_iter = 1
    events = drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    assert not np.array_equal(st.xform, start)
    np.testing.assert_array_equal(st.old_xform, start)


def test_abnormal_displacement_question(pair, monkeypatch):
    vol, inpl, truth, start = pair
    calls = []

    def fake(vol1, vol2, *args):
        calls.append(1)
        M = np.eye(4)
        if len(calls) == 1:
            M[0, 0] = 2.2                                   # maxdisp |48 - 2.2*48| = 57.6 > 50
        return M
    monkeypatch.setattr(C, "est_motion3", fake)
    st = make_state(vol, inpl, start)
    run = C.AlignmentRun(st)
    events = drive(run, answers={"abnormal_displacement": "No"})
    q = [e for e in events if e[0] == "question"][0]
    assert q[2] == ("The estimated displacement seems abnormally large (57.6mm). If problem "
                    "persists, try Ignoring zero voxels or switching off Robust alignment. Do you "
                    "want to continue iterating? ")
    np.testing.assert_array_equal(st.xform, start)          # 'No': the old xform back
    assert st.old_xform is None and len(calls) == 1
    calls.clear()
    st = make_state(vol, inpl, start)
    events = drive(C.AlignmentRun(st), answers={"abnormal_displacement": "Yes"})
    assert len(calls) == 2                                  # one more iteration, then converged
    # xform = xform * (permuteM * M * permuteM): estMotion3's x (the column) is mrAlign's y
    M1 = np.eye(4)
    M1[0, 0] = 2.2
    np.testing.assert_allclose(st.xform, start @ _swap(M1))
    assert _swap(M1)[1, 1] == 2.2


def _swap(M):
    return C.PERMUTE_M @ M @ C.PERMUTE_M


def test_stop_and_keep_question(pair):
    vol, inpl, truth, start = pair
    for keep in ("Yes", "No"):
        st = make_state(vol, inpl, start)
        n = [0]

        def press_stop(ev):
            if ev[0] == "progress" and ev[1]:
                n[0] += 1
                if n[0] == 2:                               # during the second iteration
                    st.stop_computing_alignment = True
        run = C.AlignmentRun(st)
        events = drive(run, answers={"keep_xform": keep}, on_event=press_stop)
        q = [e for e in events if e[0] == "question"]
        assert [e[1] for e in q] == ["keep_xform"]
        assert q[0][2] == "Do you want to keep the newly computed xform ?"
        assert run.iterations == 2 and not st.stop_computing_alignment
        if keep == "Yes":
            assert not np.array_equal(st.xform, start) and st.corrected_volume is not None
        else:
            np.testing.assert_array_equal(st.xform, start)
            assert st.corrected_volume is None


def test_compute_alignment_synchronous(pair, headless_ui):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.n_iter = 1
    asked, shown, said, bar = [], [], [], []
    out = C.compute_alignment(st, "fine", ask=lambda *q: asked.append(q) or "No",
                              progress=lambda f, t: bar.append(f),
                              on_display=shown.append, on_message=lambda k, t: said.append(k))
    assert [q[0] for q in asked] == ["max_iterations"]
    assert asked[0][2:] == (("Yes", "No"), "No")
    assert len(shown) == 1 and said == ["disp", "disp"] and bar[:2] == [0.0, 1.0]
    np.testing.assert_array_equal(out, st.xform)
    # defaults: the default button, mlr.warn / mlr.disp
    st = make_state(vol, inpl, start)
    st.currently_computing_alignment = True
    with pytest.warns(UserWarning):
        assert C.compute_alignment(st) is None
    assert headless_ui.warnings == ["(computeAlignment) An alignment is already being computed"]


# ----------------------------------------------------------------------------------------------
# failures
# ----------------------------------------------------------------------------------------------
def test_ic_failure_aborts(pair, monkeypatch):
    vol, inpl, truth, start = pair
    real = nm.intensity_contrast_correction
    calls = []

    def flaky(v, crop=None, *a, **k):
        calls.append(1)
        if len(calls) == 2:                                 # the first one in the loop
            raise ValueError("The cropped volume is empty")
        return real(v, crop, *a, **k)
    monkeypatch.setattr(nm, "intensity_contrast_correction", flaky)
    st = make_state(vol, inpl, start)
    events = drive(C.AlignmentRun(st))
    warn = [e for e in events if e[0] == "message" and e[1] == "warn"]
    assert warn == [("message", "warn", "A problem has occurred during intensity/contrast "
                                        "correction. The cropped volume is empty. Aborting ...")]
    np.testing.assert_array_equal(st.xform, start)
    assert events[-1][0] == "done" and np.array_equal(events[-1][1], start)
    assert not st.currently_computing_alignment


def test_error_midway_restores_the_state(pair, monkeypatch):
    """MATLAB leaves currentlyComputingAlignment set (every later run refuses) and a displayed
    step in ALIGN.xform; here the state is as before the run and step() re-raises."""
    vol, inpl, truth, start = pair
    real = R.est_motion3
    calls = []

    def failing(*a):
        calls.append(1)
        if len(calls) == 3:
            raise MemoryError("out of memory")
        return real(*a)
    monkeypatch.setattr(C, "est_motion3", failing)
    st = make_state(vol, inpl, start)
    run = C.AlignmentRun(st)
    with pytest.raises(MemoryError):
        drive(run)
    np.testing.assert_array_equal(st.xform, start)
    assert not st.currently_computing_alignment and run.finished
    assert run.step() == ("done", None)
    # abandoning a run half way (close) also puts the state back
    st = make_state(vol, inpl, start)
    run = C.AlignmentRun(st)
    while run.step()[0] != "display":
        pass
    assert not np.array_equal(st.xform, start) and st.currently_computing_alignment
    run.close()
    np.testing.assert_array_equal(st.xform, start)
    assert not st.currently_computing_alignment


def test_final_correction_failure_keeps_the_alignment(pair, monkeypatch):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.n_iter = 1
    run = C.AlignmentRun(st)
    real = nm.intensity_contrast_correction
    state = {"fail": False}

    def maybe(v, crop=None, *a, **k):
        if state["fail"]:
            raise ValueError("boom")
        return real(v, crop, *a, **k)
    monkeypatch.setattr(nm, "intensity_contrast_correction", maybe)

    def on_event(ev):
        if ev[0] == "question":
            state["fail"] = True
    events = drive(run, answers={"max_iterations": "No"}, on_event=on_event)
    assert not np.array_equal(st.xform, start)
    assert st.corrected_volume is None and st.corrected_inplanes is None
    np.testing.assert_array_equal(st.gui_xform, np.eye(4))
    assert any(e[0] == "message" and e[1] == "warn" and "boom" in e[2] for e in events)


def _manual_state(pair):
    """The pair's state with a manual rotation and translation in the fields (guiXform made
    from them), one iteration a round."""
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.gui.set_values("trans", [1.5, 0, -0.5])
    st.gui.set_values("rot", [0, 0, 2])
    st.gui_xform = C._get_gui_xform(st)
    st.n_iter = 1
    return st


@pytest.fixture(scope="module")
def manual_run(pair):
    """A complete run from the manual alignment (answered 'No' at 'Maximum number of
    iterations'): what the state holds at its end."""
    st = _manual_state(pair)
    events = drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    return dict(xform=st.xform.copy(), gui_xform=st.gui_xform.copy(),
                composed=st.composed_xform.copy(), events=events)


def test_final_phase_shows_the_alignment_once(pair, manual_run):
    """The fields' manual rotation / translation are part of the new xform: from the end of the
    iterations on, guiXform * xform is the new alignment at every event the run returns -- a
    redraw during the final resampling never applies the manual transform twice (MATLAB resets
    the fields and guiXform only after it: 2.5 voxels off here meanwhile)."""
    vol, inpl, truth, start = pair
    st = _manual_state(pair)
    seen = []

    def watch(ev):
        if ev[0] == "question" or seen:
            seen.append((ev, st.composed_xform.copy(), list(st.gui.trans), list(st.gui.rot)))
    events = drive(C.AlignmentRun(st), answers={"max_iterations": "No"}, on_event=watch)
    assert [e[:1] if e[0] in ("display", "done") else e for e in events] == \
        [e[:1] if e[0] in ("display", "done") else e for e in manual_run["events"]]
    np.testing.assert_array_equal(st.xform, manual_run["xform"])
    after = seen[1:]                                # the events after the question was answered
    assert [ev[0] for ev, *_ in after] == ["message", "done"]
    assert after[0][0] == ("message", "disp", C._WAIT_IC)
    for ev, composed, trans, rot in after:
        np.testing.assert_array_equal(composed, manual_run["composed"])
        assert trans == ["0", "0", "0"] and rot == ["0", "0", "0"]
    # the manual transform applied twice would be far off
    twice = C._get_gui_xform(_manual_state(pair)) @ manual_run["xform"]
    assert corner_error(twice, manual_run["composed"], inpl.shape) > 2


def test_close_in_the_final_phase_keeps_the_alignment(pair, manual_run):
    """close() at the final 'Please wait: interpolating slices...' (the second one): the new
    alignment is complete and stays -- fields at 0, guiXform recomputed, oldXform and the old
    fields for Undo --; the corrected volumes are not made; no refresh (the window is gone);
    step() says 'done' with the new xform."""
    vol, inpl, truth, start = pair
    st = _manual_state(pair)
    st.corrected_volume = np.zeros(3)               # (left by an earlier alignment)
    st.corrected_inplanes = np.zeros(3)
    refreshed = []
    st.refresh_hook = lambda s: refreshed.append(1)
    run = C.AlignmentRun(st)
    waits = 0
    while True:
        ev = run.step()
        if ev[0] == "question":
            run.answer("No")
        elif ev == ("message", "disp", C._WAIT_IC):
            waits += 1
            if waits == 2:
                run.close()
                break
        assert ev[0] != "done"
    np.testing.assert_array_equal(st.xform, manual_run["xform"])
    np.testing.assert_array_equal(st.gui_xform, manual_run["gui_xform"])
    np.testing.assert_array_equal(st.composed_xform, manual_run["composed"])
    assert st.gui.trans == ["0", "0", "0"] and st.gui.rot == ["0", "0", "0"]
    np.testing.assert_array_equal(st.old_xform, start)
    np.testing.assert_array_equal(st.old_gui_translation, [1.5, 0, -0.5])
    np.testing.assert_array_equal(st.old_gui_rotation, [0, 0, 2])
    assert st.corrected_volume is None and st.corrected_inplanes is None
    assert st.xform_is_rigid_body and not st.currently_computing_alignment
    assert refreshed == [] and run.finished
    done = run.step()
    assert done[0] == "done"
    np.testing.assert_array_equal(done[1], st.xform)
    # close() while it iterates still puts everything back (test_error_midway_restores_the_state)


def test_final_resampling_failure_keeps_the_alignment(pair, manual_run, monkeypatch):
    """interpVolume failing at the end (out of memory, say): a warning, the alignment kept as a
    complete run leaves it, no corrected volumes, the run ends normally (MATLAB stops with the
    manual transform applied twice and its flag cleared)."""
    vol, inpl, truth, start = pair
    real = nm.interp_volume
    calls = []

    def failing(*a, **k):
        calls.append(1)
        if len(calls) == 2:                         # 1 iteration, then the final resampling
            raise MemoryError("out of memory")
        return real(*a, **k)
    monkeypatch.setattr(nm, "interp_volume", failing)
    st = _manual_state(pair)
    refreshed = []
    st.refresh_hook = lambda s: refreshed.append(1)
    events = drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    assert len(calls) == 2
    assert events[-3:-1] == [("message", "disp", C._WAIT_IC),
                             ("message", "warn", "(computeAlignment) The volume could not be "
                                                 "corrected at the new alignment (out of memory); "
                                                 "the alignment is kept, Check Alignment will "
                                                 "recompute it.")]
    np.testing.assert_array_equal(events[-1][1], manual_run["xform"])
    np.testing.assert_array_equal(st.xform, manual_run["xform"])
    np.testing.assert_array_equal(st.composed_xform, manual_run["composed"])
    assert st.gui.trans == ["0", "0", "0"] and st.gui.rot == ["0", "0", "0"]
    assert st.corrected_volume is None and st.corrected_inplanes is None
    np.testing.assert_array_equal(st.xform_ic_correction, st.xform)
    assert st.reversed_contrast == 0 and refreshed == [1]
    assert not st.currently_computing_alignment


def test_no_iterations_asked_runs_one(pair):
    """NIter 0: MATLAB's niter == 0 clause runs one iteration and asks nothing (1 == 0 is
    false); its wait bar gets 1/0 -- here a full bar."""
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.n_iter = 0
    run = C.AlignmentRun(st)
    events = drive(run)
    assert run.iterations == 1
    assert [e for e in events if e[0] == "progress"] == [
        ("progress", 0.0, "Computing alignment..."), ("progress", 1.0, "Computing alignment..."),
        ("progress", None, "")]
    assert not any(e[0] == "question" for e in events)
    assert not np.array_equal(st.xform, start) and events[-1][0] == "done"


# ----------------------------------------------------------------------------------------------
# what reaches estMotion3: masks, padding, reverse contrast, coarse reduction
# ----------------------------------------------------------------------------------------------
class Spy:
    def __init__(self):
        self.calls = []

    def __call__(self, vol1, vol2, rot, robust, phase, crop, cb, sc, mask=None):
        self.calls.append(dict(vol1=np.array(vol1), vol2=np.array(vol2), rot=rot, robust=robust,
                               phase=phase, crop=None if crop is None else np.array(crop),
                               cb=cb, sc=sc, mask=None if mask is None else np.array(mask)))
        return R.est_motion3(vol1, vol2, rot, robust, phase, crop, cb, sc, mask)


def test_masks_and_arguments(pair, monkeypatch):
    vol, inpl, truth, start = pair
    spy = Spy()
    monkeypatch.setattr(C, "est_motion3", spy)
    inz = inpl.copy()
    inz[:3] = 0                                             # zero voxels in the source
    inz[5, 6, 7] = np.nan
    st = make_state(vol, inz, start)
    st.n_iter = 1
    drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    c = spy.calls[0]
    assert (c["rot"], c["robust"], c["phase"], c["cb"], c["sc"]) == (True, True, False, 2.5, 2)
    assert c["crop"] is None
    np.testing.assert_array_equal(c["vol1"], nm.intensity_contrast_correction(inz, None,
                                                                              disp=print))
    vi = nm.interp_volume(vol, start, inz.shape)
    np.testing.assert_array_equal(c["mask"], (vi != 0) & ~np.isnan(vi) & (inz != 0)
                                  & ~np.isnan(inz))
    np.testing.assert_array_equal(c["vol2"], nm.intensity_contrast_correction(vi, None,
                                                                              disp=print))
    # Ignore Zero Voxels off: no mask; the options reach estMotion3
    spy.calls.clear()
    st = make_state(vol, inz, start)
    st.n_iter, st.ignore_zero_voxels, st.robust_alignment = 1, False, False
    st.rigid_body_alignment = False
    drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    c = spy.calls[0]
    assert c["mask"] is None and (c["rot"], c["robust"]) == (False, False)
    assert not st.xform_is_rigid_body


def test_padding_few_slices(monkeypatch):
    vol, inpl, truth, start = make_pair(seed=1, ishape=(44, 48, 10))
    spy = Spy()
    monkeypatch.setattr(C, "est_motion3", spy)
    st = make_state(vol, inpl, start)
    st.crop = np.array([[5, 6, 2], [40, 42, 9]])
    st.n_iter = 2
    run = C.AlignmentRun(st)
    events = drive(run, answers={"max_iterations": "No"})
    assert ("message", "disp", "Only 10 slices. Padding by replicating first and last slice.") \
        in events
    c = spy.calls[0]
    assert c["vol1"].shape == (44, 48, 14) and c["mask"].shape == (44, 48, 14)
    np.testing.assert_array_equal(c["vol1"][:, :, 0], c["vol1"][:, :, 2])
    np.testing.assert_array_equal(c["vol1"][:, :, 1], c["vol1"][:, :, 2])
    np.testing.assert_array_equal(c["vol1"][:, :, 13], c["vol1"][:, :, 11])
    np.testing.assert_array_equal(c["crop"], [[5, 6, 4], [40, 42, 11]])
    assert st.corrected_inplanes.shape == (44, 48, 14) == st.corrected_volume.shape
    # maxdisp from the unpadded size
    M = _swap(R.est_motion3(spy.calls[-1]["vol1"], spy.calls[-1]["vol2"], True, True, False,
                            spy.calls[-1]["crop"], 2.5, 2, spy.calls[-1]["mask"]))
    size = np.array([44, 48, 10.0])
    want = np.linalg.norm(size - M[:3, :3] @ size) + np.linalg.norm(M[:3, 3])
    assert abs(run.maxdisp - want) < 1e-9


def test_reverse_contrast(pair, monkeypatch):
    vol, inpl, truth, start = pair
    spy = Spy()
    monkeypatch.setattr(C, "est_motion3", spy)
    st = make_state(vol, inpl, start, ivs=(0.7, 0.7, 0.7))
    st.reverse_contrast_alignment = True
    st.n_iter = 1
    drive(C.AlignmentRun(st), answers={"max_iterations": "No"})
    c = spy.calls[0]
    assert c["phase"] is True
    icc = nm.intensity_contrast_correction(inpl, None, disp=print)
    np.testing.assert_array_equal(c["vol1"], -(icc * (np.pi / 4)))      # minEPIFineVoxelSize .5
    vi = nm.interp_volume(vol, start, inpl.shape)
    np.testing.assert_array_equal(c["vol2"],
                                  nm.intensity_contrast_correction(vi, None, disp=print)
                                  * (np.pi / 4))
    assert st.reversed_contrast == 1
    assert np.nanmax(np.abs(st.corrected_volume)) <= np.pi + 1e-12


def test_coarse_resolution(pair):
    """Coarse: both volumes reduced to the 3 mm minimum (factor 3 at 1 mm), the xform in the
    reduced spaces and back; the result close to the truth."""
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    run = C.AlignmentRun(st, "coarse")
    events = drive(run)
    said = [e[2] for e in events if e[0] == "message"]
    assert said[:4] == ["Please wait: Volume voxel size is [1;1;1]. Reducing to [3;3;3]...",
                        C._WAIT_IC,
                        "Please wait: Inplanes voxel size is [1;1;1]. Reducing to [3;3;3]...",
                        "Please wait: Mask voxel size is [1;1;1]. Reducing to [3;3;3]..."]
    assert corner_error(st.xform, truth, inpl.shape) < 2.0     # (3 mm voxels)
    # the reduced source's grid (44x48x36 / 3), its 12 slices padded to 16
    assert st.corrected_volume.shape == (15, 16, 16)
    # the minimum voxel sizes per resolution and contrast
    st = make_state(vol, inpl, start, vvs=(2.5, 2.5, 2.5), ivs=(2.5, 2.5, 2.5))
    st.reverse_contrast_alignment = True                    # EPI coarse minimum 2: no reduction
    st.n_iter = 1
    events = drive(C.AlignmentRun(st, "coarse"), answers={"max_iterations": "No"})
    assert not any("Reducing" in e[2] for e in events if e[0] == "message")


# ----------------------------------------------------------------------------------------------
# checkAlignment, Show Mosaic, the joint histogram
# ----------------------------------------------------------------------------------------------
def test_check_alignment(pair):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, truth)
    said = []
    inp0, vol0, mos0 = C.check_alignment(st, 0, disp=said.append)
    assert inp0 is st.inplanes and st.corrected_volume is None
    np.testing.assert_array_equal(vol0, nm.interp_volume(vol, truth, inpl.shape))
    np.testing.assert_array_equal(mos0, nm.image_mosaic(vol0, inp0))
    assert said == [C._WAIT_IC]
    inp1, vol1, mos1 = C.check_alignment(st, 1, disp=said.append)
    np.testing.assert_array_equal(inp1, nm.intensity_contrast_correction(inpl, None, disp=print))
    np.testing.assert_array_equal(vol1, nm.intensity_contrast_correction(vol0, None, disp=print))
    assert st.corrected_inplanes is inp1 and st.corrected_volume is vol1
    assert st.reversed_contrast == 0
    np.testing.assert_array_equal(st.xform_ic_correction, st.composed_xform)
    inp2, vol2, mos2 = C.check_alignment(st, 2, disp=said.append)
    np.testing.assert_array_equal(inp2, -inp1 * (np.pi / 4))
    np.testing.assert_array_equal(vol2, vol1 * (np.pi / 4))
    assert st.reversed_contrast == 1
    # the source reduced (0.25 mm voxels: minFineVoxelSize .5 -> factor 2), the crop divided
    st = make_state(vol, inpl, truth, ivs=(0.25, 0.25, 0.25))
    st.crop = np.array([[4, 4, 4], [40, 44, 33]])
    inp, v, m = C.check_alignment(st, 1, disp=said.append)
    assert inp.shape == (22, 24, 18) == v.shape


def test_mosaic_data(pair, monkeypatch, headless_ui):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, start)
    st.n_iter = 1
    C.compute_alignment(st, ask=lambda *q: "No", on_message=lambda k, t: None)
    monkeypatch.setattr(C, "check_alignment", lambda *a, **k: pytest.fail("recomputed"))
    inp, mos, v, corr = C.mosaic_data(st)
    assert inp is st.corrected_inplanes and v is st.corrected_volume and corr == 1
    np.testing.assert_array_equal(mos, nm.image_mosaic(v, inp))
    monkeypatch.undo()
    # the alignment changed since: recomputed with reversedContrast + 1
    st.gui.set_values("trans", [1, 0, 0])
    st.gui_xform = C._get_gui_xform(st)
    inp, mos, v, corr = C.mosaic_data(st, disp=lambda t: None)
    np.testing.assert_array_equal(st.xform_ic_correction, st.composed_xform)
    assert corr == 1 and inp.shape == inpl.shape
    # the two warnings
    st2 = make_state(vol, None, start)
    assert C.mosaic_data(st2) is None
    st3 = make_state(vol, inpl, start)
    st3.xform = None
    assert C.mosaic_data(st3) is None
    assert headless_ui.warnings == [
        "(mrAlignGUI) Load Volume and Load Inplanes before checking alignment.",
        "(mrAlignGUI) Load, Initialize, or Compute the alignment before checking it."]


def test_joint_histogram(pair, headless_ui):
    vol, inpl, truth, start = pair
    st = make_state(vol, inpl, truth)
    st.gui.set_values("trans", [2, 0, 0])
    st.gui_xform = C._get_gui_xform(st)
    h = C.joint_histogram(st, disp=lambda t: None)
    want = np.flipud(nm.hist2(inpl, nm.interp_volume(vol, st.composed_xform, inpl.shape))[0])
    np.testing.assert_array_equal(h, want)
    hm = C.joint_histogram(st, matlab_xform=True, disp=lambda t: None)
    np.testing.assert_array_equal(
        hm, np.flipud(nm.hist2(inpl, nm.interp_volume(vol, truth, inpl.shape))[0]))
    assert not np.array_equal(h, hm)
    assert C.joint_histogram(make_state(None, inpl, truth)) is None
    assert headless_ui.warnings == [
        "(mrAlignGUI) Load Volume and Load Inplanes before checking alignment."]


# ----------------------------------------------------------------------------------------------
# the real pair (read only): a coarse run
# ----------------------------------------------------------------------------------------------
def _real_paths():
    """The example session's Anatomy/anat01_mr_0050.nii and the example subject's canonical
    volume (its surfRelax folder's *_mprage_pp.img): MRPY_TEST_SESSION, MRPY_TEST_SURFRELAX
    (tests/_example_data.py)."""
    session = _example_data.data_path("MRPY_TEST_SESSION")
    surf = _example_data.data_path("MRPY_TEST_SURFRELAX")
    src = os.path.join(session, "Anatomy", "anat01_mr_0050.nii") if session else ""
    dst = sorted(glob.glob(os.path.join(glob.escape(surf), "*_mprage_pp.img"))) if surf else []
    if not (os.path.isfile(src) and len(dst) == 1):
        pytest.skip("the real pair (the example session's anat01_mr_0050.nii, the example "
                    "subject's *_mprage_pp.img) is not available (MRPY_TEST_SESSION, "
                    "MRPY_TEST_SURFRELAX: tests/_example_data.py)")
    return src, dst[0]


def load_real_state(src, dst):
    """What mrAlignLoadVol and loadInplaneMenuItem_Callback put into ALIGN (nothing written),
    initialised from the qforms (initializeFromQformMenuItem_Callback)."""
    from mrpytools.io.nifti import read_nifti
    st = new_state(read_only=True)
    v, hv = read_nifti(dst)
    i, hi = read_nifti(src)
    st.volume, st.volume_hdr, st.inplanes, st.inplane_hdr = v, hv, i, hi
    st.vol_size, st.inplane_size = v.shape, i.shape
    st.volume_voxel_size = np.ravel(hv.pixdim)[1:4].astype(float)
    st.inplane_voxel_size = np.ravel(hi.pixdim)[1:4].astype(float)
    st.xform = np.linalg.solve(np.asarray(hv.qform44, float), np.asarray(hi.qform44, float))
    return st, hv, hi


def test_real_pair_coarse():
    src, dst = _real_paths()
    st, hv, hi = load_real_state(src, dst)
    run = C.AlignmentRun(st, "coarse")
    events = drive(run)
    assert run.iterations < 30 and run.maxdisp <= C.MINDISP
    # the session's own alignment (the source's sform, made by MATLAB's mrAlign): the coarse
    # estimate puts the source's corners within a few mm of where it puts them
    stored = np.linalg.solve(np.asarray(hv.sform44, float), np.asarray(hi.sform44, float))
    assert corner_error(st.xform, stored, st.inplanes.shape) < 6
    assert corner_error(st.xform, stored, st.inplanes.shape) < \
        corner_error(run.state.old_xform, stored, st.inplanes.shape)
    assert [e[2][:30] for e in events if e[0] == "message"][:2] == [
        "Please wait: Volume voxel size", "Please wait: interpolating sli"]


# ----------------------------------------------------------------------------------------------
# the rigid-body motion in millimetres: voxels that are not cubes (est_motion3's voxel_size,
# AlignmentRun's matlab switch)
# ----------------------------------------------------------------------------------------------
def test_voxel_size_scale():
    """The sizes relative to the smallest; None for cubes, also to a header's single precision."""
    assert R.voxel_size_scale([2, 2, 2]) is None
    assert R.voxel_size_scale([0.7, 0.699999988079071, 0.7]) is None
    assert R.voxel_size_scale([-1.5, 1.5, 1.5]) is None                  # (the signs are dropped)
    assert R.voxel_size_scale(np.array([[1.0], [1.0], [1 + 0.5e-5]])) is None
    np.testing.assert_array_equal(R.voxel_size_scale([2.5, 2.5, 3.0]), [1, 1, 1.2])
    np.testing.assert_array_equal(R.voxel_size_scale([4.5, -1.5, 1.5]), [3, 1, 1])
    np.testing.assert_allclose(R.voxel_size_scale([1, 1, 1 + 2e-5]), [1, 1, 1 + 2e-5], rtol=0,
                               atol=1e-15)
    for bad in ([1, 1], [1, 1, 1, 1], [0, 1, 1], [np.nan, 1, 1], [np.inf, 1, 1], None, "abc"):
        with pytest.raises(ValueError, match="voxel sizes"):
            R.voxel_size_scale(bad)


def test_est_motion3_voxel_size_of_cubes_changes_nothing():
    """Cubes -- equal sizes, also to a header's single precision -- give MATLAB's estimate bit
    for bit whatever the options (the weights too); so does any voxel size without the rotation
    flag: an affine motion is the same fit in voxels and in millimetres."""
    shape = (20, 22, 17)
    base = brain(shape, 11)
    v2 = R.warp_affine3(base, rigid(1.5, (0.3, -0.2, 0.4)), np.nan)
    mask = np.random.default_rng(12).random(shape) > 0.2
    crop = [[3, 4, 2], [18, 19, 16]]
    cubes = ((0.7, 0.7, 0.7), (0.699999988079071, 0.7, 0.7), np.array([[3.0], [3.0], [3.0]]))
    for rot in (True, False):
        for robust in (False, True):
            for phase in (False, True):
                a, b = (base * (np.pi / 70), v2 * (np.pi / 70)) if phase else (base, v2)
                want, ww = R.est_motion3(a, b, rot, robust, phase, crop, 2.5, 2, mask,
                                         return_weights=True)
                for vs in cubes + (() if rot else ((2.5, 2.5, 3.0), (1.5, 1.5, 4.5))):
                    got, gw = R.est_motion3(a, b, rot, robust, phase, crop, 2.5, 2, mask,
                                            return_weights=True, voxel_size=vs)
                    label = f"rot {rot} robust {robust} phase {phase} sizes {np.ravel(vs)}"
                    np.testing.assert_array_equal(got, want, err_msg=label)
                    if robust:
                        np.testing.assert_array_equal(gw, ww, err_msg=label)
                    else:
                        assert gw is None
    # sizes that cannot be used are refused where they would be used
    with pytest.raises(ValueError, match="voxel sizes"):
        R.est_motion3(base, v2, True, voxel_size=(0, 1, 1))
    np.testing.assert_array_equal(R.est_motion3(base, v2, False, voxel_size=(0, 1, 1)),
                                  R.est_motion3(base, v2, False))


def est_motion3_in_mm(vol1, vol2, robust_flag, phase_flag, crop, CB, SC, mask, sizes):
    """A rigid-body step written out in millimetres on whole arrays, independently of
    est_motion3's own code: estMotion3's derivatives (complex with the phase flag), each divided
    by its voxel size; the positions of estMotion3's points -- every second voxel of the crop
    -- in mm; the equations ``F . t + w . (P x F) = -ft`` (numpy's cross product), the real
    parts over the imaginary ones; least squares or robustMest; the motion ``[R t]`` in mm taken
    back to voxel coordinates by matrix products. ``sizes``: mm along y, x, z, used as they are
    (est_motion3 divides them by the smallest)."""
    vol1, vol2 = np.asarray(vol1), np.asarray(vol2)
    if phase_flag:
        vol1, vol2 = np.exp(1j * vol1), np.exp(1j * vol2)
    F, D, cv = R._FILTER, R._DFILTER, R.conv_valid

    def one(v):
        t = cv(v, F, 2)
        return (cv(cv(t, D, 1), F, 0), cv(cv(t, F, 1), D, 0), cv(cv(cv(v, D, 2), F, 1), F, 0),
                cv(cv(t, F, 1), F, 0))
    (dx1, dy1, dz1, b1), (dx2, dy2, dz2, b2) = one(vol1), one(vol2)
    f = np.stack([(dx1 + dx2) / 2, (dy1 + dy2) / 2, (dz1 + dz2) / 2], axis=-1)     # x, y, z
    ft = b2 - b1
    use = ~(np.isnan(f).any(axis=-1) | np.isnan(ft))
    if mask is not None:
        use &= np.asarray(mask, bool)[2:-2, 2:-2, 2:-2]
    shape = np.array(vol1.shape)
    crop = np.array([[1, 1, 1], shape] if crop is None else crop, dtype=float)
    lo = np.maximum(crop[0] - 2, 1).astype(int)
    hi = np.minimum(crop[1] - 2, shape - 4).astype(int)
    grid = np.zeros(use.shape, bool)
    grid[lo[0] - 1:hi[0]:2, lo[1] - 1:hi[1]:2, lo[2] - 1:hi[2]:2] = True
    iy, ix, iz = np.nonzero(use & grid)
    sy, sx, sz = (float(s) for s in sizes)
    s = np.array([sx, sy, sz])
    P = np.column_stack([ix + 3.0, iy + 3.0, iz + 3.0]) * s          # the points, in mm
    Fm = f[iy, ix, iz] / s                                           # the derivatives, per mm
    A = np.column_stack([Fm, np.cross(P, Fm)])
    b = -ft[iy, ix, iz]
    if np.iscomplexobj(A):
        A, b = np.vstack([A.real, A.imag]), np.concatenate([b.real, b.imag])
    p = R.robust_mest(A, b, CB, SC)[0] if robust_flag else np.linalg.lstsq(A, b, rcond=None)[0]
    T = np.eye(4)
    T[:3, :3] = R.quat_r2mat(R.quat_rot(p[3:6]))
    T[:3, 3] = p[:3]
    S = np.diag([sx, sy, sz, 1.0])
    return np.linalg.solve(S, T @ S)


def test_est_motion3_voxel_size_against_the_equations_written_out():
    """est_motion3 with voxel sizes against the rigid-body equations written out in millimetres
    (est_motion3_in_mm): least squares and robust, the phase flag, a crop, a mask -- and it is
    another estimate than MATLAB's."""
    shape = (20, 22, 17)
    base = brain(shape, 21)
    v2 = R.warp_affine3(base, rigid(1.5, (0.3, -0.2, 0.4)), np.nan)
    mask = np.random.default_rng(22).random(shape) > 0.2
    crop = [[3, 4, 2], [18, 19, 16]]
    for sizes in ((2.5, 2.5, 3.0), (1.5, 1.5, 4.5), (0.9, 2.0, 0.43)):
        for robust in (False, True):
            for phase in (False, True):
                a, b = (base * (np.pi / 70), v2 * (np.pi / 70)) if phase else (base, v2)
                for cr, m in ((None, None), (crop, None), (None, mask), (crop, mask)):
                    label = (f"sizes {sizes} robust {robust} phase {phase} crop {cr is not None} "
                             f"mask {m is not None}")
                    got = R.est_motion3(a, b, True, robust, phase, cr, 2.5, 2, m,
                                        voxel_size=sizes)
                    want = est_motion3_in_mm(a, b, robust, phase, cr, 2.5, 2, m, sizes)
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9, err_msg=label)
                    voxels = R.est_motion3(a, b, True, robust, phase, cr, 2.5, 2, m)
                    assert np.abs(got - voxels).max() > 1e-4, label


MM_SHAPE = (26, 30, 16)              # (y, x, z)
MM_SIZES = (2.0, 2.5, 5.0)           # mm along y, x, z


def _smooth_volume(xform, seed=31):
    """A smooth function of position (a dozen Gaussian blobs, 7 to 14 mm wide) sampled without
    interpolation on MM_SHAPE voxels of MM_SIZES mm: ``vol(y, x, z) = f(S * xform * [x; y; z;
    1])`` at estMotion3's 1-based voxel coordinates, ``S = diag([sx sy sz 1])``."""
    rng = np.random.default_rng(seed)
    sy, sx, sz = MM_SIZES
    box = np.array([sx * MM_SHAPE[1], sy * MM_SHAPE[0], sz * MM_SHAPE[2]])
    centres = rng.uniform(0.15 * box, 0.85 * box, (12, 3))
    widths = rng.uniform(7.0, 14.0, 12)
    heights = rng.uniform(0.5, 1.5, 12) * rng.choice([-1.0, 1.0], 12)
    Y, X, Z = np.meshgrid(*[np.arange(1.0, n + 1) for n in MM_SHAPE], indexing="ij")
    Q = np.stack([X, Y, Z, np.ones_like(X)], axis=-1) @ np.asarray(xform, dtype=float).T
    P = Q[..., :3] * np.array([sx, sy, sz])
    out = np.zeros(MM_SHAPE)
    for c, w, h in zip(centres, widths, heights):
        out += h * np.exp(-np.sum((P - c) ** 2, axis=-1) / (2 * w ** 2))
    return out


def _iterate_est_motion3(steps, **kw):
    """computeAlignment's loop on the smooth volume, without noise or interpolation: ``vol1``
    the volume after a rigid-body motion in mm (2, -1.5 and 1 degrees about its centre, then
    1.5, -1 and 2 mm), ``vol2`` the volume at the alignment so far, ``xform = xform * M``.
    Returns the alignment, the true one (the motion in voxel coordinates, ``S \\ T * S``), the
    last step and ``S``."""
    sy, sx, sz = MM_SIZES
    S = np.diag([sx, sy, sz, 1.0])
    centre = np.array([sx * (MM_SHAPE[1] + 1), sy * (MM_SHAPE[0] + 1), sz * (MM_SHAPE[2] + 1)]) / 2
    to, back = np.eye(4), np.eye(4)
    to[:3, 3], back[:3, 3] = -centre, centre
    T = rigid(0, (1.5, -1.0, 2.0)) @ back @ rigid(2.0, (0, 0, 0), axis=0) \
        @ rigid(-1.5, (0, 0, 0), axis=1) @ rigid(1.0, (0, 0, 0), axis=2) @ to
    true = np.linalg.solve(S, T @ S)
    vol1 = _smooth_volume(true)
    xform, M = np.eye(4), np.eye(4)
    for _ in range(steps):
        M = R.est_motion3(vol1, _smooth_volume(xform), True, False, False, None, 2.5, 2, **kw)
        xform = xform @ M
    return xform, true, M, S


def _mm_corner_distance(a, b):
    """Voxels between where two xforms put MM_SHAPE's corners (estMotion3's coordinates)."""
    c = np.array([[x, y, z, 1.0] for x in (1, MM_SHAPE[1]) for y in (1, MM_SHAPE[0])
                  for z in (1, MM_SHAPE[2])]).T
    return float(np.linalg.norm(((np.asarray(a) - np.asarray(b)) @ c)[:3], axis=0).max())


def test_est_motion3_voxel_size_estimates_a_rigid_motion_in_mm():
    """Without noise or interpolation: a smooth function of position sampled on voxels of 2.5 x
    2 x 5 mm, before and after a rigid-body motion. With the voxel sizes the iterated estimate
    converges to that motion itself (measured 3e-15 voxel at the corners after 10 steps), a
    rotation and a translation in mm to rounding. Without them -- MATLAB's estMotion3 -- it
    converges too, after one step, but to the best rotation of the voxel coordinates: 0.62 voxel
    from the motion at the corners, and no rigid body in mm."""
    xform, true, last, S = _iterate_est_motion3(10, voxel_size=MM_SIZES)
    assert _mm_corner_distance(xform, true) < 1e-9
    np.testing.assert_allclose(last, np.eye(4), rtol=0, atol=1e-9)
    in_mm = S @ xform @ np.linalg.inv(S)
    np.testing.assert_allclose(in_mm[:3, :3].T @ in_mm[:3, :3], np.eye(3), rtol=0, atol=1e-12)
    assert np.linalg.det(in_mm[:3, :3]) > 0
    # the same voxels in other units, or the sizes as a column: the same numbers
    first = _iterate_est_motion3(1, voxel_size=MM_SIZES)[0]
    np.testing.assert_array_equal(_iterate_est_motion3(1, voxel_size=(20.0, 25.0, 50.0))[0],
                                  first)
    np.testing.assert_array_equal(
        _iterate_est_motion3(1, voxel_size=np.array(MM_SIZES)[:, None])[0], first)
    # MATLAB's estimate: a rotation and a translation of the voxel coordinates
    voxels, _, last, _ = _iterate_est_motion3(10)
    np.testing.assert_allclose(last, np.eye(4), rtol=0, atol=1e-9)          # (converged)
    np.testing.assert_allclose(voxels[:3, :3].T @ voxels[:3, :3], np.eye(3), rtol=0, atol=1e-12)
    assert _mm_corner_distance(voxels, true) > 0.3
    in_mm = S @ voxels @ np.linalg.inv(S)
    assert np.abs(in_mm[:3, :3].T @ in_mm[:3, :3] - np.eye(3)).max() > 0.01


def _phantom_runs(svox, sshape, seed=1, reverse=False, **kw):
    """Compute Coarse Alignment, then Compute Alignment, from the headers, on the head-like
    phantom of tests/test_align_external.py: a source of ``svox`` mm voxels cut out of a 1.5 mm
    destination after a rigid-body motion of the head that the headers do not know (3, -2 and
    2.5 degrees, 3, -4 and 3.5 mm: 10 to 14 mm at the source's corners). ``reverse``: the
    source's contrast inverted and Reverse Contrast on. ``kw``: AlignmentRun's keywords. Returns
    the state, the two runs, the mm between the alignment and the true one at the source's
    corners, and how far the alignment is from a rigid body in mm (align/external.py
    ``alignment_frames``)."""
    import test_align_external as X
    from mrpytools.align import external as E
    st, true, G = X.phantom_case(svox=svox, sshape=sshape, seed=seed, invert=reverse)
    st.display_alignment_steps = False
    st.reverse_contrast_alignment = reverse
    runs = []
    for resolution in ("coarse", "fine"):
        runs.append(C.AlignmentRun(st, resolution, **kw))
        drive(runs[-1])
    return (st, runs, X.corner_error(st.xform, true, st.inplanes.shape, G),
            E.alignment_frames(st).misfit)


THICK = dict(svox=(1.5, 1.5, 4.5), sshape=(96, 96, 16))            # a thick-slice inplane anatomy
FEW_SLICES = dict(svox=(1.5, 1.5, 4.5), sshape=(96, 96, 12))       # ... of 12 slices: padded
RUN_VOXELS = dict(svox=(2.5, 2.5, 3.0), sshape=(64, 64, 24), seed=8)     # a run aligned directly
ALL_DIFFERENT = dict(svox=(3.0, 2.0, 2.5), sshape=(54, 80, 30))    # which size is which dimension's


def _millimetres_notice(sizes, reduced=False):
    return ("(computeAlignment) The source's voxels are not cubes (" + sizes + " mm"
            + (" after the reduction" if reduced else "") + "): the rigid-body motion is "
            "estimated in millimetres. MATLAB's mrAlign estimates it in voxels, which is not a "
            "rigid-body motion with such voxels (in a script, matlab=True reproduces MATLAB).")


def _notices(run):
    return [text for _kind, text in run.messages if "rigid-body motion is estimated" in text]


@pytest.mark.parametrize("case, near, far, sheared, coarse, fine", [
    (THICK, 0.4, 2.0, 0.5, "3 x 3 x 4.5", "1.5 x 1.5 x 4.5"),
    (FEW_SLICES, 0.4, 2.0, 0.5, "3 x 3 x 4.5", "1.5 x 1.5 x 4.5"),
    (RUN_VOXELS, 0.6, 1.0, 0.8, "5 x 5 x 3", "2.5 x 2.5 x 3"),
    (ALL_DIFFERENT, 0.7, 1.5, 0.8, "3 x 4 x 5", "3 x 2 x 2.5")])
def test_run_on_voxels_that_are_not_cubes_is_a_rigid_motion_in_mm(case, near, far, sheared,
                                                                 coarse, fine):
    """A source whose voxels are not cubes, a known rigid-body motion: the runs end within a few
    tenths of a millimetre of it at the source's corners (measured: 0.09 mm with 1.5 x 1.5 x 4.5
    mm voxels and 0.02 mm with only 12 such slices, which computeAlignment pads; 0.19 mm with
    2.5 x 2.5 x 3 mm; 0.37 mm with 3 x 2 x 2.5 mm; a source of 2.5 mm cubes ends at 0.1 to 0.3
    mm) and the alignment is a rigid-body transformation in mm, as the headers' was; each run
    says once that it estimates in millimetres, with the sizes of the voxels it estimates on
    (mrReduceVolume reduces each dimension by its own factor). The 3 x 2 x 2.5 mm source says
    which size belongs to which dimension: with the first two taken the other way round the same
    runs end 12 mm away. With matlab=True -- MATLAB's estimate in voxels -- the runs end
    millimetres away (measured 3.5, 3.4, 1.8 and 2.8 mm) at an alignment that is no rigid body
    in mm (0.8, 0.9, 1.5 and 1.2 mm at the corners)."""
    st, runs, err, misfit = _phantom_runs(**case)
    assert err < near, err
    assert misfit < 1e-6, misfit
    assert st.xform_is_rigid_body
    assert _notices(runs[0]) == [_millimetres_notice(coarse, True)]
    assert _notices(runs[1]) == [_millimetres_notice(fine)]
    assert ("disp", _millimetres_notice(fine)) in runs[1].messages
    np.testing.assert_array_equal(runs[0].voxel_size, [float(v) for v in coarse.split(" x ")])
    np.testing.assert_array_equal(runs[1].voxel_size, case["svox"])
    assert not runs[0].matlab and not runs[1].matlab
    padded = ("disp", "Only 12 slices. Padding by replicating first and last slice.")
    assert all((padded in r.messages) == (case is FEW_SLICES) for r in runs)
    stm, runsm, errm, misfitm = _phantom_runs(matlab=True, **case)
    assert errm > far and misfitm > sheared, (errm, misfitm)
    assert stm.xform_is_rigid_body                  # (computeAlignment's flag: the option chosen)
    assert [r.voxel_size for r in runsm] == [None, None] and runsm[0].matlab
    assert _notices(runsm[0]) == _notices(runsm[1]) == []


def test_reverse_contrast_run_on_voxels_that_are_not_cubes():
    """Reverse Contrast (the phase flag: complex derivatives) with voxels that are not cubes -- a
    run aligned directly to the anatomy: the default ends within 0.9 mm of the true alignment
    (measured 0.43; MATLAB's estimate 1.04) and is a rigid body in mm, where matlab=True is
    not (1.0 mm at the corners)."""
    case = dict(svox=(2.5, 2.5, 3.0), sshape=(64, 64, 24), reverse=True)
    st, runs, err, misfit = _phantom_runs(**case)
    assert err < 0.9 and misfit < 1e-6, (err, misfit)
    assert st.reversed_contrast == 1
    assert _notices(runs[1]) == [_millimetres_notice("2.5 x 2.5 x 3")]
    stm, runsm, errm, misfitm = _phantom_runs(matlab=True, **case)
    assert misfitm > 0.6 and _notices(runsm[1]) == [], (errm, misfitm)


def test_matlab_true_is_matlabs_estmotion3(monkeypatch):
    """matlab=True: every step is estMotion3 called with MATLAB's nine arguments -- a stand-in
    that takes no others and computes with the whole-array transcription of estMotion3.m gives
    the same alignment bit for bit --, and nothing is said: the port as it was before
    2026-12-23, when it followed MATLAB here. (Measured then on this pair, on the computer the
    change was made on: 1.098 mm from the true alignment, 1.065 mm off a rigid body -- and the
    same after it with matlab=True; the bounds below leave room for another LAPACK.) The
    default on the same pair: 0.52 mm, a rigid body. MATLAB_VOXEL_RIGID does what matlab=True
    does for every run that does not say."""
    case = dict(svox=(2.5, 2.5, 3.0), sshape=(64, 64, 24), seed=1)
    st, runs, err, misfit = _phantom_runs(matlab=True, **case)
    assert err > 0.7 and misfit > 0.7, (err, misfit)
    assert _notices(runs[0]) == _notices(runs[1]) == []
    std, runsd, errd, misfitd = _phantom_runs(**case)
    assert errd < 0.8 and misfitd < 1e-6, (errd, misfitd)

    def nine(vol1, vol2, rot, robust, phase, crop, cb, sc, mask):
        return est_motion3_literal(vol1, vol2, rot, robust, phase, crop, cb, sc, mask)[0]
    monkeypatch.setattr(C, "est_motion3", nine)
    st2, runs2, _, _ = _phantom_runs(matlab=True, **case)
    np.testing.assert_array_equal(st2.xform, st.xform)
    assert [r.iterations for r in runs2] == [r.iterations for r in runs]
    # the module's switch: for every run that does not say
    monkeypatch.setattr(C, "MATLAB_VOXEL_RIGID", True)
    st3, runs3, _, _ = _phantom_runs(**case)
    np.testing.assert_array_equal(st3.xform, st.xform)
    assert runs3[0].matlab and C.AlignmentRun(st3, matlab=False).matlab is False
    monkeypatch.setattr(C, "MATLAB_VOXEL_RIGID", False)
    assert C.AlignmentRun(st3).matlab is False and C.AlignmentRun(st3, matlab=1).matlab is True


def test_cubic_voxels_run_as_before(monkeypatch):
    """Cubes: nothing changes. The default run and matlab=True are the same alignment bit for
    bit, with the same messages; every estMotion3 call has MATLAB's nine arguments (the Spy
    takes no others) -- the call the port made before the change (measured then and now: 0.287
    mm from the true alignment). Voxel sizes that differ in a header's single precision are
    cubes too."""
    cubes = dict(svox=(2.5, 2.5, 2.5), sshape=(64, 64, 28))
    st, runs, err, misfit = _phantom_runs(**cubes)
    stm, runsm, _, _ = _phantom_runs(matlab=True, **cubes)
    np.testing.assert_array_equal(st.xform, stm.xform)
    assert [r.messages for r in runs] == [r.messages for r in runsm]
    assert [r.voxel_size for r in runs] == [None, None]
    assert _notices(runs[0]) == _notices(runs[1]) == []
    assert err < 0.6 and misfit < 1e-6, (err, misfit)
    spy = Spy()
    monkeypatch.setattr(C, "est_motion3", spy)
    sts, runss, _, _ = _phantom_runs(**cubes)
    np.testing.assert_array_equal(sts.xform, st.xform)
    assert len(spy.calls) == sum(r.iterations for r in runss) > 2
    vol, inpl, truth, start = make_pair()
    single = make_state(vol, inpl, start, ivs=(0.699999988079071, 0.7, 0.7))
    single.n_iter = 1
    run = C.AlignmentRun(single)
    drive(run, answers={"max_iterations": "No"})
    assert run.voxel_size is None and _notices(run) == []


def test_voxel_sizes_reach_estmotion3_only_for_a_rigid_body_motion(pair, monkeypatch):
    """What reaches estMotion3: the sizes of the voxels it works on (the source's times the
    reduction factors) when they are not cubes and Rigid-body Alignment is on; nothing more --
    MATLAB's call -- without Rigid-body Alignment, when the reduction leaves cubes, with
    matlab=True, and for a source whose voxel sizes cannot be used (which is said)."""
    vol, inpl, truth, start = pair
    sizes, phases = [], []

    def em(*a, **kw):
        assert set(kw) <= {"voxel_size"} and len(a) == 9
        sizes.append(None if "voxel_size" not in kw else np.array(kw["voxel_size"], float))
        phases.append(a[4])
        return R.est_motion3(*a, **kw)
    monkeypatch.setattr(C, "est_motion3", em)

    def one(resolution="fine", ivs=(1.0, 1.0, 2.0), matlab=None, **options):
        del sizes[:], phases[:]
        st = make_state(vol, inpl, start, ivs=ivs)
        st.n_iter = 1
        for name, value in options.items():
            setattr(st, name, value)
        run = C.AlignmentRun(st, resolution, matlab=matlab)
        run.events = drive(run, answers={"max_iterations": "No"})
        assert len(sizes) == 1
        return st, run, sizes[0]

    st, run, got = one()
    np.testing.assert_array_equal(got, [1, 1, 2])
    np.testing.assert_array_equal(run.voxel_size, [1, 1, 2])
    assert _notices(run) == [_millimetres_notice("1 x 1 x 2")] and st.xform_is_rigid_body
    assert run.messages == [("disp", C._WAIT_IC), ("disp", _millimetres_notice("1 x 1 x 2")),
                            ("disp", C._WAIT_IC)]
    # the notice comes once the wait bar is open, before the step it is about is shown
    kinds = [e[0] for e in run.events]
    at = run.events.index(("message", "disp", _millimetres_notice("1 x 1 x 2")))
    assert kinds.index("progress") < at < kinds.index("display")
    # Reverse Contrast (the phase flag): the sizes all the same
    st, run, got = one(reverse_contrast_alignment=True)
    np.testing.assert_array_equal(got, [1, 1, 2])
    assert phases == [True] and _notices(run) == [_millimetres_notice("1 x 1 x 2")]
    # sizes that differ beyond num2str's five digits are printed with more
    st, run, got = one(ivs=(2.0, 2.0, 2.00003))
    np.testing.assert_array_equal(got, [2, 2, 2.00003])
    assert _notices(run) == [_millimetres_notice("2 x 2 x 2.00003")]
    # coarse: each dimension reduced by its own factor (3 mm at least: 3, 3 and 2)
    st, run, got = one("coarse")
    np.testing.assert_array_equal(got, [3, 3, 4])
    assert _notices(run) == [_millimetres_notice("3 x 3 x 4", True)]
    # ... which can leave cubes: 2 x 2 x 4 mm reduced by 2, 2 and 1
    st, run, got = one("coarse", ivs=(2.0, 2.0, 4.0))
    assert got is None and run.voxel_size is None and _notices(run) == []
    st, run, got = one("fine", ivs=(2.0, 2.0, 4.0))
    np.testing.assert_array_equal(got, [2, 2, 4])
    # without Rigid-body Alignment: MATLAB's call (an affine motion needs no voxel size)
    st, run, got = one(rigid_body_alignment=False)
    assert got is None and run.voxel_size is None and _notices(run) == []
    assert not st.xform_is_rigid_body
    # matlab=True, also through compute_alignment
    st, run, got = one(matlab=True)
    assert got is None and run.voxel_size is None and _notices(run) == []
    del sizes[:]
    st = make_state(vol, inpl, start, ivs=(1.0, 1.0, 2.0))
    st.n_iter = 1
    said = []
    C.compute_alignment(st, "fine", ask=lambda *q: "No", on_message=lambda k, t: said.append(t),
                        matlab=True)
    assert sizes == [None] and not any("millimetres" in t for t in said)
    del sizes[:]
    st = make_state(vol, inpl, start, ivs=(1.0, 1.0, 2.0))
    st.n_iter = 1
    C.compute_alignment(st, "fine", ask=lambda *q: "No", on_message=lambda k, t: said.append(t))
    np.testing.assert_array_equal(sizes[0], [1, 1, 2])
    assert said.count(_millimetres_notice("1 x 1 x 2")) == 1
    # a source without usable voxel sizes: estimated in voxels, and said
    for ivs, what in (((np.nan, 1.0, 2.0), "NaN x 1 x 2"), (None, "none")):
        st, run, got = one(ivs=ivs) if ivs is not None else one(inplane_voxel_size=None)
        assert got is None and run.voxel_size is None
        assert _notices(run) == [
            "(computeAlignment) The source's voxel sizes (" + what + ") cannot be used: the "
            "rigid-body motion is estimated in voxels, as MATLAB's mrAlign estimates it -- a "
            "rigid-body motion in millimetres only if the voxels are cubes."]
    # the helper: the sizes used, None for cubes, the text for sizes that cannot be used
    np.testing.assert_array_equal(
        C._estimation_voxel_size([1.5, 1.5, 4.5], np.eye(4))[0], [1.5, 1.5, 4.5])
    assert C._estimation_voxel_size([2, 2, 4], np.diag([2, 2, 1, 1.0])) == (None, None)
    got, text = C._estimation_voxel_size([1, 1, 1], np.diag([4, 3, 3, 1.0]))
    np.testing.assert_array_equal(got, [4, 3, 3])
    assert text is None
    assert C._estimation_voxel_size([0, 1, 1], np.eye(4)) == (None, "0 x 1 x 1")
    assert C._estimation_voxel_size([1, 1], np.eye(4)) == (None, "1 x 1")
    assert C._estimation_voxel_size(None, np.eye(4)) == (None, "none")


def test_voxels_pair_tool(tmp_path, capsys):
    """tools/mralign_voxels_pair.py, which writes the synthetic pair MATLAB's side of this check
    runs on (suite 'mralignvoxels', tests/test_align_voxels_reference.py): the two files, the
    numbers it prints (the default within 0.4 mm of the true alignment and rigid; matlab=True
    millimetres away and not), MATLAB's command with the folder; a state loaded from the files
    is the one made from the pair in memory; an existing folder is refused."""
    import importlib.util
    import re
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                        "mralign_voxels_pair.py")
    spec = importlib.util.spec_from_file_location("mralign_voxels_pair", path)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    folder = tmp_path / "pair"
    assert P.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert sorted(os.listdir(folder)) == ["destination.nii", "source.nii"]
    numbers = dict(re.findall(r"^  (default|matlab=True) [^:]*: ([\d.]+, [\d.]+)$", out, re.M))
    err, misfit = (float(v) for v in numbers["default"].split(", "))
    assert err < 0.4 and misfit == 0.0
    err, misfit = (float(v) for v in numbers["matlab=True"].split(", "))
    assert err > 2.0 and misfit > 0.5
    assert (f"mralign_check('{folder / 'destination.nii'}', '{folder / 'source.nii'}', 200, "
            f"'{os.path.basename(P.REFERENCE)}')") in out
    pair = P.make_pair()
    held, made = P.load_state(str(folder)), P.state_of(pair)
    np.testing.assert_array_equal(held.volume, made.volume)
    np.testing.assert_array_equal(held.inplanes, made.inplanes)
    np.testing.assert_array_equal(held.volume_voxel_size, [1.5, 1.5, 1.5])
    np.testing.assert_array_equal(held.inplane_voxel_size, [1.5, 1.5, 4.5])
    np.testing.assert_allclose(held.xform, made.xform, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(held.inplane_hdr.qform44, float), pair["H_s"], rtol=0,
                               atol=1e-12)
    assert P.distances(made, pair["true"], pair) == (0.0, pytest.approx(0, abs=1e-9))
    assert P.distances(made, made.xform, pair)[0] > 10          # (the headers' alignment)
    with pytest.raises(SystemExit):
        P.main([str(folder)])
    assert sorted(os.listdir(folder)) == ["destination.nii", "source.nii"]
    assert P.matlab_result(str(tmp_path / "none.mat")) is None
