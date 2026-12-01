"""Image registration helpers (``mrUtilities/ImageProcessing``): ``warpAffine3`` and, further down, the
motion estimation functions. Images are 3-D arrays indexed (row = y, column = x, slice = z) as in
MATLAB; coordinates are 1-based."""

from __future__ import annotations

import numpy as np

from ..render.imgproc import interp3
from ..render.interpn import LazyLast, interpn as interpn_smooth, normalize_method

__all__ = ["warp_affine3", "add_border3"]


def add_border3(im, B):
    """``addBorder(im, B, B, 3)``: a border of ``B`` pixels round a 2-D image, repeating its edge
    pixels. MATLAB's code fills only the rows and columns beside the image, so the four
    ``B x B`` corners stay 0 (kept: warpAffine3's border depends on it)."""
    im = np.asarray(im)
    B = int(B)
    sy, sx = im.shape
    out = np.zeros((sy + 2 * B, sx + 2 * B), dtype=np.result_type(im.dtype, np.float64))
    out[B:B + sy, B:B + sx] = im
    out[B:B + sy, :B] = im[:, :1]
    out[B:B + sy, B + sx:] = im[:, -1:]
    out[:B, B:B + sx] = im[:1, :]
    out[B + sy:, B:B + sx] = im[-1:, :]
    return out


def warp_affine3(inp, A, bad_val=0.0, B=0, method="linear", out_size=None):
    """``result = warpAffine3(in, A, badVal, B, method, outSize)``: for every output voxel
    (x, y, z) the input is sampled at ``A * [x y z 1]'`` (A is 3x4 or 4x4; x = column, y = row).
    Points outside the input get ``bad_val``. ``method``: 'nearest', 'linear' (the
    ``myCinterp3`` MEX: trilinear on [1, n], see below), 'cubic' (cubic convolution) or 'spline'
    (not-a-knot), the last three through interp3 (render/imgproc.py, render/interpn.py).
    ``B``: border of ``B`` voxels that replicates the edge voxels (``addBorder`` method 3, whose
    corners stay 0; the first and last slice repeated ``B`` times), so that points up to ``B``
    voxels outside the input are interpolated too -- with a border every method, 'linear'
    included, is interp3's (no myCinterp3).

    'linear' as myCinterp3.c: a point exactly on the last column, row or slice of the input
    moves in by 1e-8 before it is interpolated (so that the C code never reads past the volume),
    so its value takes 1e-8 of its neighbour's -- with it a warped concatenation's data come out
    as MATLAB's to the bit (tests/test_projection_reference.py), without it 7e-8 off at the
    edges. Two differences (docs/differences.md, 'warpAffine3'): in a dimension of size 1 that
    move puts every point outside, so MATLAB returns a single-slice volume as all ``badVal``;
    the port interpolates it. And MATLAB's sum takes all eight neighbours, so a NaN neighbour of
    weight 0 (an exact voxel shift beside NaN) makes the value NaN; here it is left out (as
    interp3, render/imgproc.py). 'cubic' and 'spline' need two voxels at least in every
    dimension (interp3 errors on fewer: ValueError)."""
    inp = np.asarray(inp)
    if inp.ndim == 2:
        inp = inp[:, :, None]
    A = np.asarray(A, dtype=float)
    if A.shape[0] > 3:
        A = A[:3]
    method = normalize_method(method)
    ny, nx, nz = (int(x) for x in (out_size if out_size is not None else inp.shape)[:3])
    # meshgrid(1:Nx, 1:Ny, 1:Nz) flattened column-major: y fastest, then x, then z
    xg, yg, zg = np.meshgrid(np.arange(1, nx + 1, dtype=float), np.arange(1, ny + 1, dtype=float),
                             np.arange(1, nz + 1, dtype=float))
    coords = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"), np.ones(xg.size)])
    w = A @ coords
    if B:
        B = int(B)
        # a border by replicating the edge voxels, slice by slice, then the first and last slices
        inb = np.stack([add_border3(inp[:, :, k], B) for k in range(inp.shape[2])], axis=2)
        padded = np.concatenate([np.repeat(inb[:, :, :1], B, axis=2), inb,
                                 np.repeat(inb[:, :, -1:], B, axis=2)], axis=2)
        # interp3(xB,yB,zB,in,...) with xB = 1-B:size(in,2)-B: the padded volume on the grid
        # that starts at 1-B, i.e. the default grid at the coordinates shifted by B
        out = interp3(padded, w[0] + B, w[1] + B, w[2] + B, method, bad_val)
        return out.reshape((ny, nx, nz), order="F")
    if method == "linear":
        # myCinterp3.c: if (xM == size2R) xM=xM-0.00000001; (yM: size1R, zM: nslice) -- not in
        # a dimension of size 1, where MATLAB's move leaves no point inside
        for axis, n in ((0, inp.shape[1]), (1, inp.shape[0]), (2, inp.shape[2])):
            if n > 1:
                w[axis][w[axis] == n] -= 0.00000001
    if np.iscomplexobj(inp) and method in ("nearest", "linear"):
        re = interp3(inp.real.astype(float), w[0], w[1], w[2], method, bad_val)
        im = interp3(inp.imag.astype(float), w[0], w[1], w[2], method, bad_val)
        out = re + 1j * im
    elif np.iscomplexobj(inp):
        out = interp3(inp.astype(complex, copy=False), w[0], w[1], w[2], method, bad_val)
    else:
        out = interp3(inp.astype(float, copy=False), w[0], w[1], w[2], method, bad_val)
    return out.reshape((ny, nx, nz), order="F")


# ==============================================================================================
# motion estimation (mrUtilities/ImageProcessing: estMotion3, estMotionIter3, estMotionInterp3, ...)
# ==============================================================================================
_FILTER = np.array([0.03504, 0.24878, 0.43234, 0.24878, 0.03504])
_DFILTER = np.array([0.10689, 0.28461, 0.0, -0.28461, -0.10689])

__all__ += ["conv_valid", "compute_derivatives3", "robust_mest", "quat_rot", "quat_r2mat", "sqrtm_real",
            "est_motion3", "est_motion_iter3", "interpn_linear", "interpn_nearest", "warp_affine_interp3", "est_motion_interp3",
            "est_fil_int_grad"]


def conv_valid(a, k, axis):
    """``conv`` along ``axis`` with shape 'valid' (true convolution: the kernel is flipped)."""
    k = np.asarray(k, dtype=float)
    m = len(k)
    n = a.shape[axis]
    out = 0
    for j in range(m):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(m - 1 - j, n - j)
        out = out + k[j] * a[tuple(sl)]
    return out


def compute_derivatives3(in1, in2):
    """``[fx,fy,fz,ft] = computeDerivatives3(in1,in2,'valid')``: smoothed spatial derivatives (mean of the two
    volumes) and the temporal difference. Arrays are (y, x, z); the outputs are 4 voxels smaller in each
    dimension. fx is the derivative along dim 2 (x = column), fy along dim 1."""
    def one(v):
        v = np.asarray(v, dtype=float)
        dz = conv_valid(conv_valid(conv_valid(v, _DFILTER, 2), _FILTER, 1), _FILTER, 0)
        t = conv_valid(v, _FILTER, 2)
        dx = conv_valid(conv_valid(t, _DFILTER, 1), _FILTER, 0)
        dy = conv_valid(conv_valid(t, _FILTER, 1), _DFILTER, 0)
        blur = conv_valid(conv_valid(t, _FILTER, 1), _FILTER, 0)
        return dx, dy, dz, blur
    dx1, dy1, dz1, b1 = one(in1)
    dx2, dy2, dz2, b2 = one(in2)
    return (dx1 + dx2) / 2, (dy1 + dy2) / 2, (dz1 + dz2) / 2, b2 - b1


def robust_mest(A, b, CB=None, SC=None):
    """``[p, w] = robustMest(A, b, CB, SC)``: iteratively reweighted least squares with Tukey's biweight."""
    CB = 4.685 if CB is None or np.size(CB) == 0 else CB
    SC = 1.4826 if SC is None or np.size(SC) == 0 else SC
    ne, ni = A.shape
    maxiter = 100
    eps = np.finfo(float).eps
    eant, eact = np.inf, [1e20]
    w = np.ones(ne)
    r = w.copy()
    niter = 1
    pact = np.zeros(ni)
    rcond = max(A.shape) * eps
    want = w
    pant = pact
    while eant > eact[niter - 1] and niter < maxiter and eact[niter - 1] > eps:
        niter += 1
        eant = eact[niter - 2]
        pant = pact
        want = w
        if niter > 2:
            sigma = SC * np.median(np.abs(r - np.median(r)))
            r = r / sigma
            w = (1 - np.abs(r / CB) ** 2) * (np.abs(r) <= CB)
        Aw = A * w[:, None]
        bw = (b - A @ pant) * w
        pact = pant + np.linalg.pinv(Aw, rcond=rcond) @ bw
        r = b - A @ pact
        eact.append(float(np.sum((w * np.abs(r)) ** 2) / np.sum(w ** 2)))
    if eact[niter - 1] > eant:
        return pant, want
    return pact, w


def quat_rot(w):
    """``quatrot``: rotation vector -> unit quaternion."""
    w = np.asarray(w, dtype=float).ravel()
    th = np.linalg.norm(w)
    if th == 0:
        return np.r_[1.0, 0 * w]
    return np.r_[np.cos(th / 2), np.sin(th / 2) * w / th]


def quat_r2mat(q):
    """``quatR2mat``: quaternion -> 3x3 rotation matrix."""
    q1, q2, q3, q4 = q
    return np.array([
        [q1**2 + q2**2 - q3**2 - q4**2, 2 * (q2 * q3 - q1 * q4), 2 * (q2 * q4 + q1 * q3)],
        [2 * (q2 * q3 + q1 * q4), q1**2 - q2**2 + q3**2 - q4**2, 2 * (q3 * q4 - q1 * q2)],
        [2 * (q2 * q4 - q1 * q3), 2 * (q3 * q4 + q1 * q2), q1**2 - q2**2 - q3**2 + q4**2]])


def sqrtm_real(M):
    """``real(sqrtm(M))`` (principal square root) by the Denman-Beavers iteration, which also handles the
    defective matrices (pure translations) that eigendecomposition cannot."""
    M = np.asarray(M, dtype=float)
    Y, Z = M.copy(), np.eye(M.shape[0])
    for _ in range(100):
        Yn = 0.5 * (Y + np.linalg.inv(Z))
        Zn = 0.5 * (Z + np.linalg.inv(Y))
        done = np.max(np.abs(Yn - Y)) < 1e-15
        Y, Z = Yn, Zn
        if done:
            break
    return np.real(Y)


def est_motion3(vol1, vol2, rot_flag=True, robust_flag=False, phase_flag=False, crop=None, CB=None, SC=None):
    """``M = estMotion3(vol1, vol2, rotFlag, robustFlag, phaseFlag, crop, CB, SC)``: one Gauss-Newton step
    of the gradient-based rigid (``rot_flag``) or affine motion estimate between two volumes (y, x, z).
    ``crop`` = [[y0 x0 z0], [y1 x1 z1]] (1-based, inclusive)."""
    vol1, vol2 = np.asarray(vol1), np.asarray(vol2)
    shape = vol1.shape
    if crop is None or np.size(crop) == 0:
        crop = np.array([[1, 1, 1], list(shape)], dtype=float)
    crop = np.array(crop, dtype=float)
    if phase_flag:
        vol1, vol2 = np.exp(1j * vol1), np.exp(1j * vol2)
    fx, fy, fz, ft = compute_derivatives3(vol1, vol2)
    ninvalid = 2
    crop[0] = np.maximum(crop[0] - ninvalid, [1, 1, 1])
    crop[1] = np.minimum(crop[1] - ninvalid, np.array(shape) - 2 * ninvalid)
    iy = np.arange(int(crop[0, 0]), int(crop[1, 0]) + 1, 2) - 1
    ix = np.arange(int(crop[0, 1]), int(crop[1, 1]) + 1, 2) - 1
    iz = np.arange(int(crop[0, 2]), int(crop[1, 2]) + 1, 2) - 1
    sel = np.ix_(iy, ix, iz)
    fx, fy, fz, ft = fx[sel], fy[sel], fz[sel], ft[sel]
    ygrid, xgrid, zgrid = (a.astype(float) for a in np.meshgrid(iy + 3, ix + 3, iz + 3, indexing="ij"))
    good = ~(np.isnan(fx) | np.isnan(fy) | np.isnan(fz) | np.isnan(ft))
    # MATLAB find() / pts(:) order is column-major, irrelevant for the least squares but kept
    sel_idx = np.flatnonzero(good.ravel(order="F"))
    fxv, fyv, fzv, ftv = (a.ravel(order="F")[sel_idx] for a in (fx, fy, fz, ft))
    xv, yv, zv = (a.ravel(order="F")[sel_idx] for a in (xgrid, ygrid, zgrid))
    if rot_flag:
        A = np.column_stack([fxv, fyv, fzv, fzv * yv - fyv * zv, fxv * zv - fzv * xv, fyv * xv - fxv * yv])
    else:
        A = np.column_stack([xv * fxv, yv * fxv, zv * fxv, fxv, xv * fyv, yv * fyv, zv * fyv, fyv,
                             xv * fzv, yv * fzv, zv * fzv, fzv])
    b = -ftv
    complex_flag = np.iscomplexobj(A) or np.iscomplexobj(b)
    if complex_flag:
        A = np.vstack([A.real, A.imag])
        b = np.concatenate([b.real, b.imag])
    if robust_flag:
        p, _ = robust_mest(A, b, CB, SC)
    else:
        p = np.linalg.lstsq(A, b, rcond=None)[0]
    if rot_flag:
        M = np.eye(4)
        M[:3, :3] = quat_r2mat(quat_rot(p[3:6]))
        M[:3, 3] = p[:3]
        return M
    return np.array([[1 + p[0], p[1], p[2], p[3]], [p[4], 1 + p[5], p[6], p[7]],
                     [p[8], p[9], 1 + p[10], p[11]], [0, 0, 0, 1.0]])


def est_motion_iter3(vol1, vol2, num_iters=3, Minitial=None, rot_flag=True, robust_flag=False, phase_flag=False,
                     crop=None, CB=None, SC=None):
    """``M = estMotionIter3(vol1, vol2, numIters, Minitial, rotFlag, robustFlag, phaseFlag, crop)``: iterate
    :func:`est_motion3`, warping both volumes half way (by sqrtm(M) and sqrtm(inv(M)))."""
    vol1 = np.asarray(vol1)
    if crop is None or np.size(crop) == 0:
        crop = np.array([[2, 2, 2], np.array(vol1.shape) - 2], dtype=float)
    M = np.eye(4) if Minitial is None else np.array(Minitial, dtype=float)
    for _ in range(int(num_iters)):
        mhalf2 = sqrtm_real(M)
        mhalf1 = sqrtm_real(np.linalg.inv(M))
        w1 = warp_affine3(vol1, mhalf1)
        w2 = warp_affine3(vol2, mhalf2, 0, 0, "linear", vol1.shape)
        M = est_motion3(w1, w2, rot_flag, robust_flag, phase_flag, crop, CB, SC) @ M
    return M


def interpn_linear(V, coords, extrap=np.nan):
    """``interpn(V, y, x, z, t, 'linear', extrap)`` on the default grid (1-based): multilinear interpolation of
    the n-D array ``V`` at ``coords`` (one array of query positions per dimension); points outside [1, size]
    in any dimension get ``extrap``. ``V`` may be a :class:`~mrpytools.render.interpn.LazyLast` (a time series
    read a frame at a time): only the frames the queries reach are read, as floats, and the arithmetic is the
    same."""
    lazy = isinstance(V, LazyLast)
    if not lazy:
        V = np.asarray(V, dtype=float)
    q = [np.asarray(c, dtype=float).ravel() for c in coords]
    out = np.full(q[0].shape, extrap, dtype=float)
    inside = np.ones(q[0].shape, dtype=bool)
    for d, c in enumerate(q):
        inside &= (c >= 1) & (c <= V.shape[d])
    if not inside.any():
        return out
    lo, w = [], []
    for d, c in enumerate(q):
        c = c[inside]
        n = V.shape[d]
        i0 = np.minimum(np.floor(c).astype(np.int64), max(n - 1, 1))
        i0 = np.maximum(i0, 1)
        lo.append(i0)
        w.append(c - i0)
    nd = len(q)
    if lazy:
        need = np.unique(np.concatenate([lo[-1], np.minimum(lo[-1] + 1, V.shape[-1])])) - 1
        block = np.stack([V.frame(j).astype(float) for j in need], axis=-1)
    acc = np.zeros(inside.sum())
    for corner in range(2 ** nd):
        weight = np.ones(acc.shape)
        idx = []
        for d in range(nd):
            bit = (corner >> d) & 1
            weight = weight * (w[d] if bit else 1 - w[d])
            idx.append(np.minimum(lo[d] + bit, V.shape[d]) - 1)
        nz = weight != 0
        if nz.any():
            if lazy:
                vals = block[tuple(i[nz] for i in idx[:-1]) + (np.searchsorted(need, idx[-1][nz]),)]
            else:
                vals = V[tuple(i[nz] for i in idx)]
            acc[nz] += weight[nz] * vals
    out[inside] = acc
    return out


def interpn_nearest(V, coords, extrap=np.nan):
    """``interpn(V, y, x, z, t, 'nearest', extrap)`` on the default grid: each query takes the sample nearest to
    it in every dimension (``floor(q + 0.5)``: ties go up, as interp3's nearest); points outside [1, size] get
    ``extrap``. ``V`` may be a :class:`~mrpytools.render.interpn.LazyLast`."""
    lazy = isinstance(V, LazyLast)
    if not lazy:
        V = np.asarray(V)
    q = [np.asarray(c, dtype=float).ravel() for c in coords]
    out = np.full(q[0].shape, extrap, dtype=float)
    inside = np.ones(q[0].shape, dtype=bool)
    for d, c in enumerate(q):
        inside &= (c >= 1) & (c <= V.shape[d])
    if not inside.any():
        return out
    idx = [np.clip(np.floor(c[inside] + 0.5).astype(np.int64), 1, V.shape[d]) - 1 for d, c in enumerate(q)]
    if lazy:
        need = np.unique(idx[-1])
        block = np.stack([V.frame(j) for j in need], axis=-1)
        out[inside] = block[tuple(idx[:-1]) + (np.searchsorted(need, idx[-1]),)]
    else:
        out[inside] = V[tuple(idx)]
    return out


def warp_affine_interp3(tseries, frame, A, slice_times=None, bad_val=0.0, method="linear"):
    """``warpAffineInterp3(tseries, frame, A, sliceTimes, badVal, method)``: warp one frame of a 4-D time
    series by the transform ``A`` while interpolating in time to correct for slice timing (each slice is
    sampled at ``frame - sliceTimes(slice)``). ``interpn`` of the 4-D series: 'nearest', 'linear'
    (multilinear), 'cubic' (cubic convolution in all four dimensions, time too) or 'spline' (not-a-knot
    spline in all four: its time slopes depend on every frame). The series is read frame by frame as floats
    (never converted whole; the repeated first/last frame of warpAffineInterp3.m:37-47 is not copied):
    'cubic' reads the frames around the ones asked for, 'spline' all of them (a few multiplies each, more
    than one frame's worth of memory only for the spatial arrays: 2**3 times a volume)."""
    method = normalize_method(method)
    ts = tseries if hasattr(tseries, "shape") and hasattr(tseries, "__getitem__") else np.asarray(tseries)
    nz = ts.shape[2]
    st = np.zeros(nz) if slice_times is None or np.size(slice_times) == 0 else np.ravel(np.asarray(slice_times, dtype=float))
    A = np.asarray(A, dtype=float)
    if A.shape[0] > 3:
        A = A[:3]
    nt0 = ts.shape[3]
    index_map = list(range(nt0))
    if nt0 > 1 and frame == 1 and np.any(st > 0):
        index_map = [0] + index_map                               # tseries(:,:,:,2:end+1) = tseries(:,:,:,1:end)
        frame = 2
    if nt0 > 1 and frame == len(index_map) and np.any(st < 0):
        index_map = index_map + [index_map[-1]]                   # the last frame once more
    ny, nx, nz = (int(s) for s in ts.shape[:3])
    yg, xg, zg = np.meshgrid(np.arange(1, ny + 1.0), np.arange(1, nx + 1.0), np.arange(1, nz + 1.0), indexing="ij")
    coords = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"), np.ones(xg.size)])
    w = A @ coords
    tgrid = (frame - st[None, None, :]) * np.ones((ny, nx, nz))
    series = LazyLast.of(ts, index_map)
    q = [w[1], w[0], w[2], tgrid.ravel(order="F")]
    if method == "linear":
        res = interpn_linear(series, q, bad_val)
    elif method == "nearest":
        res = interpn_nearest(series, q, bad_val)
    else:
        res = interpn_smooth(series, q, method, bad_val)
    return res.reshape((ny, nx, nz), order="F")


def est_motion_interp3(tseries1, tseries2, frame1, frame2, num_iters=3, Minitial=None, slice_times=None,
                       rot_flag=True, robust_flag=False, phase_flag=False, crop=None, CB=None, SC=None):
    """``M = estMotionInterp3(...)``: as :func:`est_motion_iter3` but with slice-timing interpolation between the
    frames of 4-D time series (``frame1`` of ``tseries1`` against ``frame2`` of ``tseries2``)."""
    t1, t2 = np.asarray(tseries1), np.asarray(tseries2)
    if t1.ndim == 3:
        t1 = t1[..., None]
    if t2.ndim == 3:
        t2 = t2[..., None]
    shape = t1.shape[:3]
    if slice_times is None or np.size(slice_times) == 0:
        slice_times = np.zeros(shape[2])
    if crop is None or np.size(crop) == 0:
        crop = np.array([[2, 2, 2], np.array(shape) - 2], dtype=float)
    M = np.eye(4) if Minitial is None else np.array(Minitial, dtype=float)
    for _ in range(int(num_iters)):
        mhalf2 = sqrtm_real(M)
        mhalf1 = sqrtm_real(np.linalg.inv(M))
        v1 = warp_affine3(t1[..., 0], mhalf1) if t1.shape[3] == 1 else warp_affine_interp3(t1, frame1, mhalf1, slice_times)
        v2 = warp_affine3(t2[..., 0], mhalf2) if t2.shape[3] == 1 else warp_affine_interp3(t2, frame2, mhalf2, slice_times)
        M = est_motion3(v1, v2, rot_flag, robust_flag, phase_flag, crop, CB, SC) @ M
    return M


def est_fil_int_grad(vol, pbyp=False, lpf=None):
    """``[Int, Noise] = estFilIntGrad(vol, PbyPflag, lpf)``: low-pass 'intensity' and local noise variance
    estimates of a volume (y, x, z) used to correct intensity gradients."""
    vol = np.asarray(vol, dtype=float)
    if lpf is None:
        k = np.array([1, 4, 6, 4, 1]) / 16.0
        lpf = np.convolve(k, k)
    lpf = np.asarray(lpf, dtype=float)
    lpfz = np.array([1.0]) if pbyp else lpf
    B = (len(lpf) - 1) // 2

    def border(v):                                        # addBorder(slice, B, B, 2): mirror without the edge row
        return np.stack([_add_border2(v[:, :, k], B) for k in range(v.shape[2])], axis=2)
    volb = border(vol)
    intensity = _conv_xyz_sep(volb, lpf, lpf, lpfz)
    intb = border(intensity)
    noise = _conv_xyz_sep((volb - intb) ** 2, lpf, lpf, lpfz)
    return intensity, noise


def _add_border2(im, B):
    """addBorder method 2: reflect (excluding the edge pixel) by ``B`` pixels on every side."""
    return np.pad(im, B, mode="reflect")


def _conv_xyz_sep(vol, xf, yf, zf):
    """``convXYZsep(vol, xf, yf, zf, 'repeat', 'valid')``: separable convolution; the z-direction is padded by
    repeating the first/last slice's filtered result."""
    bz = (len(zf) - 1) // 2
    xy = conv_valid(conv_valid(vol, xf, 1), yf, 0)                   # conv2sep: rowfilt along x, colfilt along y
    if bz:
        xy = np.concatenate([np.repeat(xy[:, :, :1], bz, axis=2), xy, np.repeat(xy[:, :, -1:], bz, axis=2)], axis=2)
    return conv_valid(xy, zf, 2)
