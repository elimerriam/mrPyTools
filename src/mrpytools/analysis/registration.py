"""Image registration helpers (``mrUtilities/ImageProcessing``): ``warpAffine3`` and, further down, the
motion estimation functions. Images are 3-D arrays indexed (row = y, column = x, slice = z) as in
MATLAB; coordinates are 1-based."""

from __future__ import annotations

import numpy as np

from ..render.imgproc import interp3

__all__ = ["warp_affine3"]


def warp_affine3(inp, A, bad_val=0.0, B=0, method="linear", out_size=None):
    """``result = warpAffine3(in, A, badVal, B, method, outSize)``: for every output voxel
    (x, y, z) the input is sampled at ``A * [x y z 1]'`` (A is 3x4 or 4x4; x = column, y = row).
    Points outside the input get ``bad_val``. ``method``: 'nearest' or 'linear' (the
    ``myCinterp3`` MEX: trilinear on [1, n]); 'cubic'/'spline' are not ported. ``B`` (border
    padding for cubic/spline) must be 0."""
    inp = np.asarray(inp)
    if inp.ndim == 2:
        inp = inp[:, :, None]
    A = np.asarray(A, dtype=float)
    if A.shape[0] > 3:
        A = A[:3]
    if B:
        raise NotImplementedError("warp_affine3: border padding (B > 0) is not ported")
    if method not in ("nearest", "linear"):
        raise NotImplementedError(f"warp_affine3: interpolation method {method!r} is not ported "
                                  "(use 'nearest' or 'linear')")
    ny, nx, nz = (int(x) for x in (out_size if out_size is not None else inp.shape)[:3])
    # meshgrid(1:Nx, 1:Ny, 1:Nz) flattened column-major: y fastest, then x, then z
    xg, yg, zg = np.meshgrid(np.arange(1, nx + 1, dtype=float), np.arange(1, ny + 1, dtype=float),
                             np.arange(1, nz + 1, dtype=float))
    coords = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"), np.ones(xg.size)])
    w = A @ coords
    if np.iscomplexobj(inp):
        re = interp3(inp.real.astype(float), w[0], w[1], w[2], method, bad_val)
        im = interp3(inp.imag.astype(float), w[0], w[1], w[2], method, bad_val)
        out = re + 1j * im
    else:
        out = interp3(inp.astype(float, copy=False), w[0], w[1], w[2], method, bad_val)
    return out.reshape((ny, nx, nz), order="F")
