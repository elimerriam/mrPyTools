"""align/compute.py (computeAlignment as AlignmentRun, checkAlignment, Show Mosaic's data, the
joint histogram) and analysis/registration.py est_motion3's mask: synthetic pairs with a known
rigid transform, the question protocol, Stop, the padding, the masks, Reverse Contrast, the
failures; est_motion3 bit for bit against its previous implementation and MATLAB's mask
handling; one coarse run on the real pair (read only) when the data are there. The comparisons
with MATLAB's own runs are tests/test_align_reference.py."""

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
