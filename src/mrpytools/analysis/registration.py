"""Image registration helpers (``mrUtilities/ImageProcessing``): ``warpAffine3`` and, further down, the
motion estimation functions. Images are 3-D arrays indexed (row = y, column = x, slice = z) as in
MATLAB; coordinates are 1-based."""

from __future__ import annotations

import numpy as np

from ..render.imgproc import interp3
# interpn 'linear' and 'nearest' live in render/interpn.py (with the 'cubic' / 'spline' engine,
# whose 'spline' of data with NaN or Inf falls back to interpn_linear); imported here for this
# module's callers, which have always found them here
from ..render.interpn import (LazyLast, interpn as interpn_smooth, interpn_linear, interpn_nearest,
                              nonfinite_kind, normalize_method, series_fallback,
                              spline_nan_fallback, warn_spline_nan)

__all__ = ["warp_affine3", "add_border3", "warp_series_method"]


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


def warp_affine3(inp, A, bad_val=0.0, B=0, method="linear", out_size=None, *, matlab=None,
                 warn=None):
    """``result = warpAffine3(in, A, badVal, B, method, outSize)``: for every output voxel
    (x, y, z) the input is sampled at ``A * [x y z 1]'`` (A is 3x4 or 4x4; x = column, y = row).
    Points outside the input get ``bad_val``. ``method``: 'nearest', 'linear' (the
    ``myCinterp3`` MEX: trilinear on [1, n], see below), 'cubic' (cubic convolution) or 'spline'
    (not-a-knot), the last three through interp3 (render/imgproc.py, render/interpn.py; ``matlab``
    is interp3's switch for MATLAB's NaN rules).
    ``B``: border of ``B`` voxels that replicates the edge voxels (``addBorder`` method 3, whose
    corners stay 0; the first and last slice repeated ``B`` times), so that points up to ``B``
    voxels outside the input are interpolated too -- with a border every method, 'linear'
    included, is interp3's (no myCinterp3) on MATLAB's grid ``1-B .. n+B``: the warped
    coordinates are compared with that grid and 'nearest' rounds them as they are (shifting them
    by B first would round 6.499999999999999 + 2 up to 8.5: MATLAB took the voxel at 6).

    'linear' as myCinterp3.c: a point exactly on the last column, row or slice of the input
    moves in by 1e-8 before it is interpolated (so that the C code never reads past the volume),
    so its value takes 1e-8 of its neighbour's -- with it a warped concatenation's data come out
    as MATLAB's to the bit (tests/test_projection_reference.py), without it 7e-8 off at the
    edges. Two differences (docs/differences.md, 'warpAffine3'): in a dimension of size 1 that
    move puts every point outside, so MATLAB returns a single-slice volume as all ``badVal``;
    the port interpolates it. And MATLAB's sum takes all eight neighbours, so a NaN neighbour of
    weight 0 (an exact voxel shift beside NaN) makes the value NaN; here it is left out (as
    interp3, render/imgproc.py). A NaN warped coordinate (a NaN transform) gives NaN, as interp3
    (myCinterp3 would cast the NaN to an index). 'cubic' and 'spline' need two voxels at least
    in every dimension (interp3 errors on fewer: ValueError).

    'spline' of a volume that holds a NaN or an Inf (the port's rule, render/interpn.py): this
    function's own 'linear' instead -- the volume interpMethod 'linear' gives, bit for bit:
    myCinterp3's arithmetic with its 1e-8 edge move, with a border interp3's -- and one warning
    through ``warn`` (None: ``mlr.warn``; a compute stage passes its ``job.messages.warn``) naming
    what the volume holds (NaN, Inf, or NaN and Inf). Its own, not interp3's 'linear': a run asked
    for 'spline' then gives what the same run asked for 'linear' gives, and MATLAB's 'linear' warp
    to the bit; interp3's would differ from both by 1e-8 of a neighbour on the last column, row
    and slice. Outside the input ``bad_val``, as always (a warp's interp3 always has an extrapval).
    ``matlab=True`` (or ``render.interpn.MATLAB_SPLINE_NAN``): MATLAB's spline, which drops every
    slice holding a NaN and is NaN everywhere inside when the slices it keeps hold an Inf.

    Complex data: 'linear' (and 'nearest') interpolate the real and imaginary parts apart, as
    MATLAB's myCinterp3 branch does, and join them as MATLAB's ``resultReal + j*resultImag`` --
    an infinite imaginary part leaves the real part its value (MATLAB's ``j*Inf`` is ``0 + Inf
    j``; numpy's ``1j * Inf`` would be ``NaN + Inf j``), finite and NaN values bit for bit numpy's
    ``re + 1j*im`` (:func:`_join_parts`)."""
    inp = np.asarray(inp)
    if inp.ndim == 2:
        inp = inp[:, :, None]
    A = np.asarray(A, dtype=float)
    if A.shape[0] > 3:
        A = A[:3]
    method = normalize_method(method)
    if method == "spline":
        # the grid interp3 would make the spline on: the input, or the input with its border
        # (the border repeats edge voxels and adds zeros: non-finite exactly when the input is)
        grid = tuple(int(s) + 2 * int(B) for s in inp.shape) if B else inp.shape
        if spline_nan_fallback(method, inp, matlab, grid):
            warn_spline_nan("warpAffine3", "slice", warn, nonfinite_kind(inp))
            method = "linear"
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
        return _warp_border(padded, w, B, bad_val, method, matlab).reshape((ny, nx, nz), order="F")
    if method == "linear":
        # myCinterp3.c: if (xM == size2R) xM=xM-0.00000001; (yM: size1R, zM: nslice) -- not in
        # a dimension of size 1, where MATLAB's move leaves no point inside
        for axis, n in ((0, inp.shape[1]), (1, inp.shape[0]), (2, inp.shape[2])):
            if n > 1:
                w[axis][w[axis] == n] -= 0.00000001
    if np.iscomplexobj(inp) and method in ("nearest", "linear"):
        re = interp3(inp.real.astype(float), w[0], w[1], w[2], method, bad_val)
        im = interp3(inp.imag.astype(float), w[0], w[1], w[2], method, bad_val)
        out = _join_parts(re, im)
    elif np.iscomplexobj(inp):
        out = interp3(inp.astype(complex, copy=False), w[0], w[1], w[2], method, bad_val, matlab=matlab)
    else:
        out = interp3(inp.astype(float, copy=False), w[0], w[1], w[2], method, bad_val, matlab=matlab)
    return out.reshape((ny, nx, nz), order="F")


def _join_parts(re, im):
    """warpAffine3's ``result = resultReal + j*resultImag`` (its complex 'linear'): numpy's
    ``re + 1j * im`` -- bit for bit, signed zeros included -- except where ``im`` is infinite:
    there numpy's ``1j * Inf`` (``0 * Inf``) makes the real part NaN, while MATLAB does not
    multiply the zero real part of a pure imaginary number (its ``1 + 1i*Inf`` is ``1 + Inf i``),
    so the real part is ``re + 0``. A NaN ``im`` makes the real part NaN as before (numpy's
    arithmetic)."""
    with np.errstate(invalid="ignore"):
        out = re + 1j * im
    inf = np.isinf(im)
    if inf.any():
        out.real[inf] = re[inf] + 0.0
    return out


def _warp_border(padded, w, B, bad_val, method, matlab):
    """warpAffine3's ``interp3(xB, yB, zB, in, wx, wy, wz, method, badVal)`` on the bordered volume,
    whose grid is ``1-B .. n+B`` in every dimension: a point is outside when a coordinate is
    below ``1-B`` or above ``n+B`` (badVal), else NaN when one is NaN; 'nearest' takes the voxel
    ``floor(q + 0.5)`` of the unshifted coordinate (exact; ties up), the other methods interp3 of
    the padded volume at the coordinates shifted by B (rounding of 1e-16)."""
    sizes = (padded.shape[1], padded.shape[0], padded.shape[2])      # x, y, z of the padded grid
    out_dtype = np.result_type(padded.dtype, np.float64)
    out = np.full(w.shape[1], bad_val, dtype=out_dtype)
    nanq = np.zeros(w.shape[1], dtype=bool)
    outside = np.zeros(w.shape[1], dtype=bool)
    for c, n in zip(w, sizes):
        nanq |= np.isnan(c)
        with np.errstate(invalid="ignore"):
            outside |= (c < 1 - B) | (c > n - B)
    out[nanq & ~outside] = np.nan
    inside = ~(nanq | outside)
    if not inside.any():
        return out
    x, y, z = (c[inside] for c in w)
    if method == "nearest":
        # index into the padded volume: floor(q + 0.5) - (1 - B), 0-based
        r = np.floor(y + 0.5).astype(np.int64) + B - 1
        c = np.floor(x + 0.5).astype(np.int64) + B - 1
        p = np.floor(z + 0.5).astype(np.int64) + B - 1
        out[inside] = padded[r, c, p]
        return out
    out[inside] = interp3(padded, x + B, y + B, z + B, method, bad_val, matlab=matlab)
    return out


# ==============================================================================================
# motion estimation (mrUtilities/ImageProcessing: estMotion3, estMotionIter3, estMotionInterp3, ...)
# ==============================================================================================
_FILTER = np.array([0.03504, 0.24878, 0.43234, 0.24878, 0.03504])
_DFILTER = np.array([0.10689, 0.28461, 0.0, -0.28461, -0.10689])

__all__ += ["conv_valid", "compute_derivatives3", "robust_mest", "quat_rot", "quat_r2mat", "sqrtm_real",
            "est_motion3", "voxel_size_scale", "VOXEL_SIZE_TOLERANCE", "est_motion_iter3", "interpn_linear",
            "interpn_nearest", "warp_affine_interp3", "est_motion_interp3", "est_fil_int_grad"]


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


def _conv_valid_at(a, k, axis, pos):
    """:func:`conv_valid` along ``axis`` evaluated only at the output positions ``pos`` (a slice
    of the 'valid' output's indices): the same additions in the same order, so bit-identical to
    that part of the whole result."""
    k = np.asarray(k, dtype=float)
    m = len(k)
    out = 0
    for j in range(m):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(pos.start + m - 1 - j, pos.stop + m - 1 - j, pos.step)
        out = out + k[j] * a[tuple(sl)]
    return out


def _derivatives3_chunks(vol1, vol2, iy, ix, iz, phase_flag=False, chunk_slices=8):
    """``[fx,fy,fz,ft] = computeDerivatives3(vol1, vol2, 'valid')`` at the positions ``iy`` x
    ``ix`` x ``iz`` only (0-based indices into the 'valid' arrays, each an arithmetic sequence of
    step 2, as estMotion3 subsamples them), a few of the ``iz`` at a time: yields ``(c0, c1, fx,
    fy, fz, ft)`` for ``iz[c0:c1]``, Fortran-ordered. The same convolutions in the same order as
    :func:`compute_derivatives3` on the whole volumes, so bit-identical to its values there. With
    ``phase_flag`` the volumes are ``exp(1i*vol)`` and the derivatives complex, as MATLAB's
    (compute_derivatives3 casts complex input to real)."""
    def as_slice(idx):
        return slice(int(idx[0]), int(idx[-1]) + 1, 2 if len(idx) > 1 else 1)

    if len(iy) == 0 or len(ix) == 0 or len(iz) == 0:
        return
    ysl, xsl = as_slice(iy), as_slice(ix)
    cplx = bool(phase_flag) or np.iscomplexobj(vol1) or np.iscomplexobj(vol2)

    def one(slab, zsl):
        if phase_flag:
            v = np.exp(1j * np.asarray(slab, dtype=float))
        elif cplx:
            v = np.asarray(slab, dtype=complex)
        else:
            v = np.asarray(slab, dtype=float)
        dz = _conv_valid_at(_conv_valid_at(_conv_valid_at(v, _DFILTER, 2, zsl), _FILTER, 1, xsl),
                            _FILTER, 0, ysl)
        t = _conv_valid_at(v, _FILTER, 2, zsl)
        dx = _conv_valid_at(_conv_valid_at(t, _DFILTER, 1, xsl), _FILTER, 0, ysl)
        tf = _conv_valid_at(t, _FILTER, 1, xsl)
        dy = _conv_valid_at(tf, _DFILTER, 0, ysl)
        blur = _conv_valid_at(tf, _FILTER, 0, ysl)
        return dx, dy, dz, blur

    for c0 in range(0, len(iz), chunk_slices):
        kz = iz[c0:c0 + chunk_slices]
        lo, hi = int(kz[0]), int(kz[-1]) + len(_FILTER)       # the input slices kz .. kz+4
        zsl = slice(0, int(kz[-1]) - lo + 1, 2 if len(kz) > 1 else 1)
        dx1, dy1, dz1, b1 = one(vol1[:, :, lo:hi], zsl)
        dx2, dy2, dz2, b2 = one(vol2[:, :, lo:hi], zsl)
        yield (c0, c0 + len(kz), np.asfortranarray((dx1 + dx2) / 2),
               np.asfortranarray((dy1 + dy2) / 2), np.asfortranarray((dz1 + dz2) / 2),
               np.asfortranarray(b2 - b1))


#: est_motion3's systems with more equations than this are solved blockwise (_weighted_step)
BLOCKWISE_ROWS = 1_000_000


def _weighted_step(A, w, b, pant, rcond):
    """robust_mest's weighted least-squares step ``pinv(A.*w) * ((b - A*pant).*w)``.

    Up to :data:`BLOCKWISE_ROWS` equations: ``np.linalg.pinv(Aw, rcond=rcond) @ bw`` with numpy's
    pinv operations in numpy's order (the same numbers as robust_mest), holding less at a time --
    ``Aw`` is let go once its SVD is made, ``u`` once the result's factor is formed. More
    equations (mrAlign's fine alignment of a high-resolution source: 2.7 million): the same
    pseudo-inverse solution from a blockwise QR of ``[Aw bw]`` (TSQR, 200 000 rows at a time) --
    ``Aw = Q*R``, ``pinv(Aw)*bw = pinv(R)*(Q'*bw)``, R's SVD with pinv's cutoff ``rcond*max(s)`` --
    which agrees to rounding (~1e-14 relative) and needs no m x n copy of the system (numpy's SVD
    of the whole matrix holds four)."""
    m = A.shape[0]
    if m > BLOCKWISE_ROWS and not np.iscomplexobj(A) and A.shape[1] > 0:
        return _weighted_step_blockwise(A, w, b, pant, rcond)
    Aw = A * w[:, None]
    bw = (b - A @ pant) * w
    if Aw.shape[0] == 0 or Aw.shape[1] == 0 or np.iscomplexobj(Aw):
        return np.linalg.pinv(Aw, rcond=rcond) @ bw
    u, s, vt = np.linalg.svd(Aw, full_matrices=False)
    del Aw
    rc = np.asarray(rcond)
    cutoff = rc[..., np.newaxis] * np.amax(s, axis=-1, keepdims=True)
    large = s > cutoff
    s = np.divide(1, s, where=large, out=s)
    s[~large] = 0
    t = np.multiply(s[..., np.newaxis], np.transpose(u))
    del u
    res = np.matmul(np.transpose(vt), t)
    del t
    return res @ bw


def _weighted_step_blockwise(A, w, b, pant, rcond, block=200_000):
    """:func:`_weighted_step` for a tall system, by a blockwise QR (see there)."""
    m, n = A.shape
    tri = []
    for i in range(0, m, block):
        Ai = A[i:i + block]
        wi = w[i:i + block]
        aug = np.empty((Ai.shape[0], n + 1))
        aug[:, :n] = Ai * wi[:, None]
        aug[:, n] = (b[i:i + block] - Ai @ pant) * wi
        tri.append(np.linalg.qr(aug, mode="r"))
    R_aug = np.linalg.qr(np.vstack(tri), mode="r")
    R = R_aug[:n, :n]
    c = R_aug[:n, n]                                # Q' * bw
    u, s, vt = np.linalg.svd(R)
    cutoff = np.asarray(rcond) * np.amax(s)
    large = s > cutoff
    sinv = np.zeros_like(s)
    sinv[large] = 1 / s[large]
    return vt.T @ (sinv * (u.T @ c))


def _robust_mest_lean(A, b, CB=None, SC=None):
    """:func:`robust_mest` with its least-squares step as :func:`_weighted_step`: up to
    :data:`BLOCKWISE_ROWS` equations the same numbers (tests/test_align_compute.py compares the
    two bit for bit) with a few hundred MB less held for large systems; beyond, the blockwise
    solution (the same to rounding). (robust_mest itself is left as it was: motion compensation
    calls it.)"""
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
            with np.errstate(divide="ignore", invalid="ignore"):
                r = r / sigma
                w = (1 - np.abs(r / CB) ** 2) * (np.abs(r) <= CB)
            if not np.all(np.isfinite(w)):
                # MATLAB: r/sigma with sigma = 0 makes NaN weights and svd errors on them
                raise np.linalg.LinAlgError(
                    "robustMest: the residuals' median absolute deviation is 0 (more than half "
                    "of the equations are fitted exactly), the robust weights are NaN")
        pact = pant + _weighted_step(A, w, b, pant, rcond)
        r = b - A @ pact
        with np.errstate(invalid="ignore", divide="ignore"):
            eact.append(float(np.sum((w * np.abs(r)) ** 2) / np.sum(w ** 2)))
    if eact[niter - 1] > eant:
        return pant, want
    return pact, w


def _rows_up(a, src, dst, n, block=65536):
    """``a[dst:dst+n] = a[src:src+n]`` in place, for ``dst <= src`` (est_motion3's imaginary
    rows moved up behind the real ones): a block of rows at a time from the top -- a block never
    overwrites a row not yet copied, and numpy copies a block that overlaps its own source
    through a temporary of the block's size."""
    if src == dst or n == 0:
        return
    for i in range(0, n, block):
        j = min(i + block, n)
        a[dst + i:dst + j] = a[src + i:src + j]


#: voxel sizes that agree to this relative tolerance are equal for :func:`voxel_size_scale` (the sizes a
#: header stores in single precision can differ in their last digits: 0.7 and 0.699999988)
VOXEL_SIZE_TOLERANCE = 1e-5


def voxel_size_scale(voxel_size):
    """The three voxel sizes divided by the smallest of them (the scales :func:`est_motion3` puts into its
    rigid-body equations), or None when the voxels are cubes: the three sizes equal to
    :data:`VOXEL_SIZE_TOLERANCE`, for which the estimate in voxels is a rigid-body motion already. The signs
    are dropped (a header may store a negative size). Raises ValueError for anything but three finite
    numbers that are not 0."""
    try:
        vs = np.abs(np.asarray(voxel_size, dtype=float).ravel())
    except (TypeError, ValueError):
        vs = np.zeros(0)
    if vs.size != 3 or not np.all(np.isfinite(vs)) or np.any(vs <= 0):
        raise ValueError(f"estMotion3: voxel sizes {voxel_size!r} (three numbers, finite and not 0)")
    smallest = vs.min()
    if vs.max() - smallest <= VOXEL_SIZE_TOLERANCE * smallest:
        return None
    return vs / smallest


def est_motion3(vol1, vol2, rot_flag=True, robust_flag=False, phase_flag=False, crop=None, CB=None, SC=None,
                mask=None, return_weights=False, voxel_size=None):
    """``[M, w] = estMotion3(vol1, vol2, rotFlag, robustFlag, phaseFlag, crop, CB, SC, mask)``: one Gauss-Newton
    step of the gradient-based rigid (``rot_flag``) or affine motion estimate between two volumes (y, x, z).
    ``crop`` = [[y0 x0 z0], [y1 x1 z1]] (1-based, inclusive).

    ``mask`` (MATLAB's ninth argument; mrAlign's Ignore Zero Voxels): an array of the volumes' size whose
    false (0) voxels take no part -- MATLAB cuts it to the 'valid' derivatives' size (``mask(3:end-2,
    3:end-2, 3:end-2)``) and sets the derivatives there to NaN, which leaves those voxels out. None or empty:
    no mask (as before). ``phase_flag``: the volumes are phases, the estimate made on ``exp(1i*vol)``.

    ``voxel_size`` (no MATLAB counterpart; mrAlign's Compute Alignment passes it): the voxels' sizes along the
    volumes' three dimensions, in the arrays' order -- so along y, x and z. MATLAB's estMotion3 knows no
    voxel size: its rigid-body motion is a rotation and a translation *of voxel coordinates* (the rotation
    columns of its equations are built from the voxel indices), which is a rigid-body motion of the head only
    when the voxels are cubes; with other voxels it is the nearest thing a rotation of indices can do, a shear
    in millimetres. With ``voxel_size`` and ``rot_flag`` the same equations are written in units of length:
    each derivative divided by its voxel size (a derivative per unit of length), each coordinate multiplied
    by it. A displacement ``D = t + w x P`` of the point ``P = s*X`` moves it by ``D/s`` voxels, so the
    constraint ``f . (D/s) + ft = 0`` is ``F . t + w . (P x F) + ft = 0`` with ``F = f/s`` -- MATLAB's columns
    with ``F`` for ``f`` and ``P`` for ``X``. The rotation and translation solved for are then a rigid-body
    motion ``[R t]`` in units of length, and ``M = S \\ [R t; 0 0 0 1] * S`` (``S = diag([sx sy sz 1])``) is
    that motion in voxel coordinates: the caller composes ``M`` exactly as before. The sizes enter only
    relative to the smallest (:func:`voxel_size_scale`), so cubes -- and None -- give MATLAB's estimate bit
    for bit (every scale is exactly 1 and the equations are the same statements), and the same voxels in
    other units give the same ``M`` (to rounding: the ratios of the sizes are what enters). Without
    ``rot_flag`` the argument changes nothing: an affine motion in voxels is an affine motion in millimetres,
    and the least-squares fit is the same one.

    The derivatives are computed only at the voxels the estimate uses (every second one inside the crop),
    each with the arithmetic of :func:`compute_derivatives3` on the whole volumes -- the result is
    bit-identical, and a 320 x 320 x 224 pair needs ~150 MB instead of ~2 GB of temporaries. With complex
    derivatives (the phase flag) the real and imaginary parts of the equations are written into one real
    array in MATLAB's ``[real(A); imag(A)]`` order, bit for bit what stacking a complex A gives, without
    the complex copy (half the system's memory: ~260 MB less on mrAlign's fine run of a 0.7 mm source).

    Returns ``M`` (4x4); with ``return_weights`` ``(M, w)``, ``w`` MATLAB's second output: the robust
    estimator's weights on the subsampled grid (``w3d = zeros(dimsS); w3d(pts) = w``), None without
    ``robust_flag`` (MATLAB's [])."""
    vol1, vol2 = np.asarray(vol1), np.asarray(vol2)
    shape = vol1.shape
    if crop is None or np.size(crop) == 0:
        crop = np.array([[1, 1, 1], list(shape)], dtype=float)
    crop = np.array(crop, dtype=float)
    ninvalid = 2
    crop[0] = np.maximum(crop[0] - ninvalid, [1, 1, 1])
    crop[1] = np.minimum(crop[1] - ninvalid, np.array(shape) - 2 * ninvalid)
    iy = np.arange(int(crop[0, 0]), int(crop[1, 0]) + 1, 2) - 1
    ix = np.arange(int(crop[0, 1]), int(crop[1, 1]) + 1, 2) - 1
    iz = np.arange(int(crop[0, 2]), int(crop[1, 2]) + 1, 2) - 1
    m = None
    if mask is not None and np.size(mask) > 0:
        # mask = mask(3:end-2, 3:end-2, 3:end-2): the 'valid' derivatives' size
        m = np.asarray(mask)
        m = m[ninvalid:m.shape[0] - ninvalid, ninvalid:m.shape[1] - ninvalid, ninvalid:m.shape[2] - ninvalid]
        if m.shape != tuple(s - 2 * ninvalid for s in shape):
            raise ValueError("estMotion3: the mask must have the volumes' size")
    # The equations, slab of subsampled slices after slab: the points of a slab are a block of the
    # column-major order (z varies slowest), so the rows come in MATLAB's order -- pts = find(...)
    # over the subsampled, cropped grid --, each row computed as from the whole arrays.
    dims_s = (len(iy), len(ix), len(iz))
    ny_s, nx_s = dims_s[0], dims_s[1]
    per_slice = ny_s * nx_s
    cplx = bool(phase_flag) or np.iscomplexobj(vol1) or np.iscomplexobj(vol2)
    ncol = 6 if rot_flag else 12
    nmax = int(np.prod(dims_s))
    # The voxel sizes of a rigid-body estimate, relative to the smallest: None for cubes (and without
    # voxel_size) -- MATLAB's equations, the statements below as they were.
    scale = voxel_size_scale(voxel_size) if rot_flag and voxel_size is not None else None
    if scale is not None:
        sy, sx, sz = (float(s) for s in scale)       # (the arrays are y, x, z)
    # Complex derivatives (the phase flag, complex volumes): MATLAB solves A = [real(A); imag(A)],
    # b = [real(b); imag(b)]. The two parts go straight into one real array -- the real parts of
    # the rows from row 0, the imaginary parts from row nmax, moved up behind the real ones at the
    # end -- with no complex copy of the system (each part of a product of a complex derivative
    # and a real coordinate is that part times the coordinate, as MATLAB computes it).
    A = np.empty((2 * nmax if cplx else nmax, ncol))   # (untouched rows cost nothing)
    b = np.empty(A.shape[0])
    sel_parts = []
    n = 0
    for c0, c1, fx, fy, fz, ft in _derivatives3_chunks(vol1, vol2, iy, ix, iz, phase_flag):
        if m is not None:
            # fxVol(~mask) = NaN; fyVol(~mask) = NaN; ... (at the points used)
            off = ~m[np.ix_(iy, ix, iz[c0:c1])].astype(bool)
            for a in (fx, fy, fz, ft):
                a[off] = np.nan
        good = ~(np.isnan(fx) | np.isnan(fy) | np.isnan(fz) | np.isnan(ft))
        sel = np.flatnonzero(good.ravel(order="F"))          # column-major within the slab
        k = sel.size
        if k == 0:
            continue
        # xgrid(pts), ygrid(pts), zgrid(pts): meshgrid's whole numbers, from the indices
        yv = (iy[sel % ny_s] + 3).astype(float)
        xv = (ix[(sel // ny_s) % nx_s] + 3).astype(float)
        zv = (iz[c0 + sel // per_slice] + 3).astype(float)
        fxv, fyv, fzv, ftv = (a.ravel(order="F")[sel] for a in (fx, fy, fz, ft))
        if cplx:
            parts = ((fxv.real, fyv.real, fzv.real, ftv.real, n),
                     (fxv.imag, fyv.imag, fzv.imag, ftv.imag, nmax + n))
        else:
            parts = ((fxv, fyv, fzv, ftv, n),)
        if scale is not None:
            # the positions in units of length (the smallest voxel's size)
            xv *= sx
            yv *= sy
            zv *= sz
        for gx, gy, gz, gt, r0 in parts:
            rows = A[r0:r0 + k]
            if rot_flag:
                if scale is not None:
                    # the derivatives per unit of length
                    gx, gy, gz = gx / sx, gy / sy, gz / sz
                rows[:, 0] = gx
                rows[:, 1] = gy
                rows[:, 2] = gz
                rows[:, 3] = gz * yv - gy * zv
                rows[:, 4] = gx * zv - gz * xv
                rows[:, 5] = gy * xv - gx * yv
            else:
                for c, col in enumerate((xv * gx, yv * gx, zv * gx, gx, xv * gy, yv * gy,
                                         zv * gy, gy, xv * gz, yv * gz, zv * gz, gz)):
                    rows[:, c] = col
            b[r0:r0 + k] = -gt
        del fxv, fyv, fzv, ftv, parts
        if return_weights:
            sel_parts.append(sel + c0 * per_slice)
        n += k
    if cplx:
        _rows_up(A, nmax, n, n)
        _rows_up(b, nmax, n, n)
        A = A[:2 * n]
        b = b[:2 * n]
    else:
        A = A[:n]
        b = b[:n]
    sel_idx = np.concatenate(sel_parts) if sel_parts else np.zeros(0, dtype=np.int64)
    complex_flag = cplx
    w3d = None
    if robust_flag:
        p, w = _robust_mest_lean(A, b, CB, SC)
        if return_weights:
            if complex_flag:
                # rearrange the weights and return them in complex form
                half = len(w) // 2
                w = w[:half] + 1j * w[half:]
            # w3d = zeros(dimsS); w3d(pts) = w (pts: column-major indices)
            flat = np.zeros(int(np.prod(dims_s)), dtype=w.dtype)
            flat[sel_idx] = w
            w3d = flat.reshape(dims_s, order="F")
    else:
        p = np.linalg.lstsq(A, b, rcond=None)[0]
    if rot_flag:
        M = np.eye(4)
        M[:3, :3] = quat_r2mat(quat_rot(p[3:6]))
        M[:3, 3] = p[:3]
        if scale is not None:
            # [R t] is the motion in units of length: S \ [R t; 0 0 0 1] * S in voxel coordinates
            s = np.array([sx, sy, sz])
            M[:3, :3] = M[:3, :3] * s[None, :] / s[:, None]
            M[:3, 3] = M[:3, 3] / s
    else:
        M = np.array([[1 + p[0], p[1], p[2], p[3]], [p[4], 1 + p[5], p[6], p[7]],
                      [p[8], p[9], 1 + p[10], p[11]], [0, 0, 0, 1.0]])
    return (M, w3d) if return_weights else M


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


def warp_affine_interp3(tseries, frame, A, slice_times=None, bad_val=0.0, method="linear", *, matlab=None,
                        warn=None):
    """``warpAffineInterp3(tseries, frame, A, sliceTimes, badVal, method)``: warp one frame of a 4-D time
    series by the transform ``A`` while interpolating in time to correct for slice timing (each slice is
    sampled at ``frame - sliceTimes(slice)``). ``interpn`` of the 4-D series: 'nearest', 'linear'
    (multilinear: :func:`interpn_linear`), 'cubic' (cubic convolution in all four dimensions, time too;
    'linear' in all four when a dimension has two samples, as MATLAB) or 'spline' (not-a-knot spline in all
    four: its time slopes depend on every frame). The series is read frame by frame as floats (never
    converted whole; the repeated first/last frame of warpAffineInterp3.m:37-47 is not copied): 'cubic'
    reads the frames around the ones asked for, 'spline' the frames whose slope coefficients matter (all of
    them for a short series; a few multiplies each, more than one frame's worth of memory only for the
    spatial arrays: 2**3 times a volume). ``tseries`` may be a :class:`~mrpytools.render.interpn.LazyLast`
    (or any array-like indexed ``[..., frame]``). 'spline' is decided on the whole series (the port's rule,
    render/interpn.py): when any frame holds a NaN or an Inf, this function's 'linear' instead --
    :func:`interpn_linear` of the same series, which reads the two frames around each slice's time -- and
    one warning through ``warn`` (None: ``mlr.warn``; a compute stage passes its ``job.messages.warn``)
    naming what the frames hold. Each frame is checked once (the frames the spline reads as it reads them,
    the others in one pass) and a LazyLast given remembers it: a caller that warps every frame of a series
    passes the same LazyLast each time -- and decides 'linear' once, before its loop, with
    :func:`warp_series_method`. ``matlab``: MATLAB's NaN rules (render/interpn.py): 'cubic' counts a NaN of
    weight 0, and a 'spline' leaves every frame that holds a NaN anywhere out of the time spline and is NaN
    everywhere inside when a frame it keeps holds an Inf (the same check)."""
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
        res = interpn_smooth(series, q, method, bad_val, matlab=matlab, warn=warn,
                             caller="warpAffineInterp3")
    return res.reshape((ny, nx, nz), order="F")


def warp_series_method(series, method, *, in_time=False, warn=None, matlab=None):
    """The interpolation method for warping every frame of the time series ``series`` (a 4-D array,
    or a :class:`~mrpytools.render.interpn.LazyLast`) one frame at a time -- each frame's volume
    with :func:`warp_affine3` (``in_time`` False) or the series with :func:`warp_affine_interp3`
    (``in_time`` True: slice-time interpolation): ``method``, but 'linear' when it is 'spline' and
    any frame of the series holds a NaN or an Inf -- the rule for a series (render/interpn.py
    :func:`~mrpytools.render.interpn.series_fallback`, 2026-12-02): a scan is never part spline,
    part linear --, said once, naming warpAffine3 (whose spline would drop the slices of a frame
    holding a NaN) or warpAffineInterp3 (the frames), through ``warn`` (None: ``mlr.warn``).
    ``matlab`` (None: ``render.interpn.MATLAB_SPLINE_NAN``): MATLAB's rule asked for --
    ``method`` unchanged, every warp then MATLAB's. Reads each frame once when ``method`` is
    'spline'; a LazyLast remembers what it found, so warp_affine_interp3 given the same LazyLast
    frame after frame reads nothing more to decide. Other methods: ``method``, nothing read."""
    grid = tuple(series.shape) if in_time else tuple(series.shape[:3])
    what = series_fallback(method, series, matlab, grid)
    if not what:
        return method
    warn_spline_nan("warpAffineInterp3" if in_time else "warpAffine3",
                    "frame" if in_time else "slice", warn, what)
    return "linear"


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
